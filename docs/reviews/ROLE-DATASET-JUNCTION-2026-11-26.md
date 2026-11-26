# Стык добытчика R2 со входом стадии sft_roles — реализация и проверка

- Дата: 2026-11-26.
- Ячейка: codewhale (implementation), task `offer-29`.
- Статус: **PARTIAL** — стык реализован и проверен на синтетических фикстурах
  сессий; прогон на живом каталоге сессий в этой ячейке невозможен (входов нет).
- Границы записи: `tools/**`, `docs/reviews/**` (ADR-176).

## Короткий ответ

Дыра, из-за которой роль R2 не попадала во вход стадии, закрыта кодом.
`tools/collect_role_datasets.py` теперь умеет брать R2 не из мёртвого журнала
режимов, а из реальных пар «реплика → вызов» через `tools/mine_r2_pairs.py`
(принятый добытчик из вердикта SWARM-2017097 §8). Это и есть «стык добытчика
и слоя раскладки»: mined-пары → `r2/train.jsonl` снапшота.

Проверено прогоном (не по отчёту): смешанный снапшот `r2,r9` собирается,
`collect_role_datasets --verify` → OK, числа карточки сходятся с `wc -l`.
Зелёные: 14 тестов `test_collect_role_datasets.py` + 12 `test_mine_r2_pairs.py`
+ 20 `test_build_role_sft.py`.

## Что реализовано

`tools/collect_role_datasets.py`:

- новый флаг `--r2-sessions <dir>` — переключает роль R2 на `mine_r2_pairs`;
- `--r2-refusal-min` (по умолчанию 50, H15 §5 A5) и `--r2-replica-char-limit`
  (500, A4) прокидываются в добытчик;
- mined-пары раскладываются в `r2/train.jsonl` и `r2/golden.jsonl`, синтетические
  null-мутации — отдельным файлом `r2/golden_refusal.jsonl` (в golden не попадают);
- строгая валидация отказного сплита (`_refusal_violations`): `role=R2`,
  `split=golden`, `meta.synthetic=true`, `expected` явно `null`, нет дублей id,
  нет пересечений с train/golden по id, нет секретов и домашних путей в meta;
- провенанс: `manifest.r2_miner_card` (mined-карточка + счётчики), у роли
  `card.sources.r2_source = mine_r2_pairs|build_role_sft`, в лицензии R2
  добавлен журнал сессий (`SESSION_LICENSE`);
- `builder_card.records` оставлен только для ролей, собранных `build_role_sft`
  (в смешанном прогоне `r2,r9` — только `{"r9": …}`), а не для mined-R2.

`tools/tests/test_collect_role_datasets.py`:

- `test_r2_mined_from_sessions` — mined-only прогон: A4 (дословные реплики,
  источник `~…`, без синтетики в golden), A5 (отказный сплит только синтетика
  с null-эталоном), `--verify` OK;
- `test_r2_mined_alongside_built_roles` — смешанный `r2,r9`: оба провенанса,
  `builder_card.records == {"r9"}`, `r2_miner_card` есть, `--verify` OK.

## Фактические прогоны

| Прогон | Команда | Наблюдение |
|---|---|---|
| mined-only | `--roles r2 --r2-sessions <fixture> --r2-refusal-min 50 --golden-frac 0.10` (400 позитивов + 20 отказов) | pairs=420, train=381, golden=39, golden_refusal=50, golden_positives=37, golden_real_refusals=2, real_refusals=20; tokens_train≈106 917; `verify OK` |
| mixed | `--roles r2,r9 --r2-sessions <fixture> --n-r9 40` (200+10) | r2=190train/20golden + golden_refusal=20; r9=20train/0golden; builder_card.records=`{"r9":20}`; mix=210; `verify OK` |
| тесты | `pytest tools/tests/test_collect_role_datasets.py` | 14 passed |
| тесты | `pytest tools/tests/test_mine_r2_pairs.py tools/tests/test_build_role_sft.py` | 32 passed |

Детерминизм сохраняется: повторный прогон с тем же `--seed` даёт те же хеши
(контракт добытчика не менялся).

## Ограничения этой ячейки (не дефекты кода, а контур)

- Живых входов нет: `~/.arch-harness/sessions` — 0 файлов, `~/gb10-shared` —
  отсутствует, `mode-ledger.jsonl` — не найден. Замер архитектора
  (pairs=26 671 на 2 516 файлах) в этой песочнице не воспроизводим: `$HOME`
  подменён пустым tmpfs (SWARM-2017097 §6).
- `git` в песочнице не работает (gitdir указывает на отсутствующий
  `~/axiom/.git/worktrees/…`), финальный коммит контур делает сам.
- `spine` CLI отсутствует, системный `pytest` отсутствует (использован venv
  `/tmp/pytest-venv`); приёмочный гейт `spine gate .` не прогонялся и не
  заявляется пройденным.
- Поэтому живой замер и `git`-связанная роль R4 (offer-20) в этой ячейке
  не выполнялись — это требует хоста с реальными входами.

## Доска роя (структурированные записи для публикации архитектором)

```yaml
- type: finding
  id: R2-JUNCTION-F1
  title: "Стык добытчика R2 со входом стадии реализован: --r2-sessions"
  summary: "collect_role_datasets.py принимает --r2-sessions и собирает R2 из mine_r2_pairs (mined-пары → r2/train.jsonl + r2/golden_refusal.jsonl A5); проверено прогоном, verify OK."
  severity: resolved
  evidence: "docs/reviews/ROLE-DATASET-JUNCTION-2026-11-26.md; tools/collect_role_datasets.py"
  boundaries: ["tools/**", "docs/reviews/**"]
- type: finding
  id: R2-JUNCTION-F2
  title: "R4 (offer-20) и живой замер R2 невыполнимы в песочнице"
  summary: "~/.arch-harness/sessions пуст, gitdir не смонтирован, spine/gb10-shared отсутствуют; нужен хост с реальными входами либо контракт ячейки «живых входов нет»."
  severity: medium
  evidence: "docs/reviews/ROLE-DATASET-JUNCTION-2026-11-26.md#ограничения-этой-ячейки"
  boundaries: ["docs/reviews/**"]
- type: question
  id: R2-JUNCTION-Q1
  title: "Живой замер R2 (26 671 пар) куда фиксировать снапшотом?"
  summary: "Архитектор измерил train=24 184/golden=2 487 на живых сессиях; для воспроизводимости нужен запиненный снапшот сессий (sha256 каталога) в карточке mine_r2_pairs, иначе каждая сборка зависит от роста журналов."
  evidence: "docs/reviews/ROLE-DATASET-JUNCTION-2026-11-26.md; tools/mine_r2_pairs.py"
  boundaries: ["docs/reviews/**"]
- type: practice
  id: R2-JUNCTION-P1
  title: "Строгая валидация отказного сплита отдельно от golden"
  summary: "golden_refusal проверяется тем же классом страхов, что и train/golden (роль, сплит, synthetic, явный null, дубли, пересечения, секреты, пути), а не пишется «как есть» из производителя."
  evidence: "tools/collect_role_datasets.py::_refusal_violations"
  boundaries: ["tools/**"]
- type: adopt
  id: R2-JUNCTION-A1
  practice: R2-JUNCTION-P1
  summary: "Применено в collect_role_datasets.py: golden_refusal валидируется _refusal_violations перед записью и при --verify."
```

Новый `practice`/`adopt` предлагается по факту повторного приёма «строгой
валидации сплитов»; остальные находки — расширение существующих правил.
