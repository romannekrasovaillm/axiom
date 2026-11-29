# Дельта: w2-stage-journals
- Route: Critical (significant_nfr + architecture exception: изменение тел команд правил C-066/C-071; решение — ADR-087, пакет A3 — архитектору)
- Created: 2026-11-29
- Владелец: архитектор. Основание: комната решений `run-c45f1e3d811ea540` — gap «гейт не пройден: fitness»; после текстовой гигиены 29.11 единственная не-known-red причина красного `gate:fitness` — 14 прогонов под `evidence/runs/` без `journal.json` (C-066, C-071: `run-no-journal` ×14).

## Проблема

Стражи C-066 (heartbeat, терминальный статус, кэп памяти) и C-071 (XLA-окружение в журнале) введены ADR-074, но продюсер журнала есть только в претрейне. Приёмка (`tools/eval_roles.py`) и RLVR (`tools/run_rl_roles.py`) — стадии, ради которых существует ролевой пайп, — журналов не пишут; их прогоны 28–29.11 сравнивались между собой без пина окружения (AD-11), а «живой или завис» диагностировался по `nvidia-smi` (AD-13). Фабрикация журналов задним числом запрещена (AD-4/AD-11); исключение машиностроенных каталогов из правил запрещено ADR-079 §3.

## ADDED

- `docs/adr/ADR-087-zhurnaly-stadiy-za-predelami-pretreyna-eval.md` — решение: каждый производитель прогона под `evidence/runs/` пишет `journal.json` (XLA-блок из факта окружения, heartbeat, терминальный статус); прогоны до продюсера закрываются списком заморозки `tools/run_journal_legacy.txt` с обязательным итоговым артефактом по каждой записи.
- `tools/run_journal_legacy.txt` — появляется из offer-57 (W2-1): 14 каталогов, обоснование, артефакт по каждой записи.
- Тесты продюсера и расширенные selftest чекеров — из offer-57 (`tools/tests/**`).

## MODIFIED

- Применяется при влитии offer-57 (архитектор), не раньше — иначе команда правила ссылается на несуществующий флаг:
  - `C-066` (`command_succeeds`): `python3 tools/check_run_heartbeat.py --selftest && … --runs-dir evidence/runs … --quiet` → в конец рабочей команды добавляется `--legacy tools/run_journal_legacy.txt`. Классы находок, severity, selftest — без изменений (selftest расширяется тремя сценариями заморозки).
  - `C-071` (`command_succeeds`): `python3 tools/check_run_env_pin.py --selftest && python3 tools/check_run_env_pin.py --runs-dir evidence/runs --quiet` → добавляется `--legacy tools/run_journal_legacy.txt`. Аналогично.
- `CONSTRAINTS.yaml` — только две команды выше; `.arch-handoff/CONSTRAINTS.yaml` синхронизируется при следующем `handoff_create` (иначе `registry_diverged`).

## REMOVED

- Ничего: правила не удаляются и не ослабляются. `.arch/**` остаётся в предмете C-007/C-054 (ADR-079 §3); C-056/C-057 остаются known-red P-7b (ADR-058); C-069 и `rule_weakened` ×3 — решения за владельцем (пакет A3 в отчёте архитектора 29.11), в эту дельту не входят.

## Осталось (следующие дельты)

- **Merge-дисциплина C-069:** 13 merge 28–29.11 в `feat/pocket-3day` без трейлеров `Reviewed-by: spine-arch reviewer` / `Verdict: PASS` — ратификация и перенос точки заморозки `8fca29a3` требуют ADR и подписи владельца (исключение из дисциплины, не ремонт).
- **`rule_weakened` ×3** (C-057 переименована, правило аренды удалено по ADR-072, команда C-050 изменена по ADR-079) — снимаются слиянием `feat/pocket-3day` → `main` с трейлерами Reviewed-by/Verdict, не `overrides` (в spine 0.8.8 override отключает правило целиком — ADR-079).
- **Продюсеры прочих стадий** (decode-bench, генераторы данных под `evidence/runs/`) — по факту появления, тем же механизмом.

## План отката

1. Убрать `--legacy tools/run_journal_legacy.txt` из команд C-066/C-071 в `CONSTRAINTS.yaml` (один коммит) — чекеры возвращаются к строгому режиму.
2. Флаг продюсера `--no-journal` отключает запись без удаления кода.
3. Удаление `tools/run_journal_legacy.txt` возвращает 14 прогонов в красное состояние (истинное). Данных и весов дельта не трогает.

## Критерии приёмки

- offer-57 влит: `pytest tools/tests -q` зелёный; на stub-прогоне `eval_roles` `journal.json` проходит `check_run_heartbeat` и `check_run_env_pin`.
- `spine control check . --constraints CONSTRAINTS.yaml`: C-066 и C-071 — PASS с `--legacy`; без `--legacy` — FAIL на тех же 14 каталогах (список не подменяет проверку). Факт — `evidence/facts/w2-journal-check-2026-11-29.json` (AS-1, AS-2 ADR-087).
- Ни один из 14 каталогов не получил `journal.json` после даты завершения (проверка по mtime против итогового артефакта).
- ADR-087: статус Accepted после проверки архитектором; рубрика `adr_quality` ≥ 3,5.
