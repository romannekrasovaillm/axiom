# Дельта: acceptance-purity
- Route: Standard (обратимая правки декларативного реестра и карточек модели; ADR-079)
- Created: 2026-11-26
- Владелец: архитектор. Основание: инцидент приёмки `hr-20261126-081347-01-2017097` — все 14 ячеек роя получили `accept: FAIL` из-за долга кейса, а не из-за своей работы; приёмка при этом дописывала `evidence/facts/S-036.jsonl` внутри своего же окна.

## Проблема

Полный гейт кейса как приёмка ячейки не отличает долг кейса от регрессии задачи (на 2026-11-26: 452 находки fitness, из них 359 — `C-054` в машиностроенных каталогах и 25 — маркеры-заглушки в старых спеках), а правило `C-050` при исполнении пишет историю вердиктов в `evidence/`, то есть гейт мутирует проверяемое дерево. Дополнительно `trace_check` был красным из-за трёх сущностей, на которые ссылается спайн, но которых нет в модели (`AD-15`, `ADR-070`, `ADR-077`).

## ADDED

- `docs/adr/ADR-079-priyomka-handoff-yacheyki-delta-skoup-chistye.md` — решение: приёмка задачи — дельта-скоуп от baseline пакета; стражи гейта без побочных записей; долг кейса не исключается из правил, а не наследуется задачей; пустая дельта в границах = задача не выполнена.
- `model/AD-15-chelovek-ne-vybiraet-model-vybor-delaet-politika-roli.md` — карточка инварианта AD-15 (Binds/Prevents/Rule, `unverifiable` с причиной: механический страж ставится вместе с провайдером `kind="pocket"`).
- `model/ADR-070-roli-pocket-modeli-v-archspine.md` — карточка ADR-070 (роли pocket-модели, запрет роутера и inline-детектора).
- `model/ADR-077-integraciya-pocket-modeli-provayder.md` — карточка ADR-077 (каскад local-first, shadow-фаза, абляции по ролям).

## MODIFIED

- `C-050` (`command_succeeds`): `python3 tools/check_claims.py --evaluate --fail-on fail` → `… --no-history`. Причина: `command_succeeds` не имеет права писать в репозиторий; история вердиктов S-036 остаётся за сенсорным вызовом. Вердикт правила не меняется (классы pass/fail/unverified те же).
- Правило `C-054` **не изменено**: попытка исключить `.arch/**` была откатана — `overrides` отключает правило целиком (проверено: `[override:active] C-054 — правило отключено`), а приватностный страж кейса ослаблять нельзя. Разделение долга и задачи решается скоупом приёмки (ADR-079 п. 1), а не исключением путей.
- `.arch-handoff/{SPEC.md,ARCHITECTURE.md,MANIFEST.json}`: `~/axiom/` вместо абсолютного домашнего пути (регрессия после `handoff_create`; пакет — артефакт, который уходит внешнему агенту). Пины `MANIFEST.control_plane` пересчитаны.
- `.arch-handoff/CONSTRAINTS.yaml` синхронизирован с корневым (иначе `registry_diverged`).

## REMOVED

- Ничего: правила не удаляются, `C-048` сохранён как решение об удалении с override.

## Осталось (следующие дельты)

- **Приёмка ячейки в профиле харнесса** — заменить `accept_cmd` с `spine gate .` на `spine control check . --changed-since <baseline>` + `spine_lint`/`trace_check`/`model_validate` (ADR-079 п.1). Правит человек/CLI: `arch-harness.toml` защищён (ADR-169, AC-5), архитектору недоступен.
- **`handoff_create` пишет абсолютные пути** в `sources` пакета — генератор обязан отдавать `~/` или относительные пути; иначе каждая сборка пакета регрессирует `C-054`. Владелец: контур Spine (ADR-079 Consequences).
- Долг кейса, не относящийся к задачам и оставленный как есть: `.scratch/**` (43 файла с абсолютными путями — черновики решения), `.arch-handoff.stale-moe-063-20261122/**` (6 файлов — архивный пакет), `docs/datasets/*/manifest.json` (4), `reports/discovery/constraints.md` (3), `docs/specs/ROLES-IN-ARCHSPINE.ru.md` (1), 25 маркеров-заглушек в старых спеках и машинных журналах (`docs/adr/ADR-066`, `docs/specs/PIPELINE-V6.ru.md`, `.arch/lessons`, `.scratch`).
- `assumption_unmeasurable` (adr_drift, severity warn): 41 находка по 54 допущениям ADR — долг уровня warn, решения не блокирует.

## План отката

`git revert` коммита дельты: правки — декларативный реестр, три карточки модели, ADR и текст пакета; миграции данных нет. Признаки: `spine trace check .` снова красный на `AD-15`/`ADR-070`/`ADR-077`; `registry_diverged`; `C-054` снова ловит `.arch/**`. Откат безопасен: удаляются только новые карточки и записи `overrides`.

## Критерии приёмки

- [x] `spine model validate .` — PASS (88 сущностей, 0 находок).
- [x] `spine trace check .` — PASS (error: 0).
- [x] `python3 tools/check_constraints_meta.py` — PASS (нарушений 0; `AD-15` в таблице стражей как `[PENDING-EVIDENCE]`).
- [x] `python3 tools/check_handoff_ruleset.py` — PASS (пакет = рабочий ruleset, sha256 совпал).
- [x] `spine gate .` — `delta_guard`, `control_plane`, `spine_lint`, `trace_check`, `model_validate`, `model_drift`, `adr_drift`, `secrets`, `arch_drift` — PASS; `fitness` остаётся красным **только** на перечисленном выше долге кейса (не на правилах, введённых этой дельтой): 359 приватностных находок в машинных каталогах и 25 маркеров-заглушек в старых спеках и прозе.
- [ ] Приёмка ячейки переведена на дельта-скоуп (владелец: человек/CLI профиля харнесса) — без этого пункт 1 ADR-079 остаётся заявленным, но не действующим для роя.
