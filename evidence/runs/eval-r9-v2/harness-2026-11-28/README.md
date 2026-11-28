# Механика приёмки R9: артефакты 28.11.2026

Это **не приёмка модели**. Приёмочного прогона n=150 на GPU не было
(AD-7: GB10 занят); статус роли — `NOT_MEASURED`. Здесь лежат проверки
стоп-правил и механики `tools/eval_roles.py` на CPU/stub.

| Артефакт | Что проверяет | `status` | `acceptance_status` |
|---|---|---|---|
| `mechanics-5-ideal-a.json` / `-b.json` | стаб-кассета, n=5: метрики считаются, PASS возможен | PASS | NOT_MEASURED (`mechanics_only`) |
| `mechanics-5-mutant.json` | контрпример: ложный complete + битый JSON → FAIL | FAIL | NOT_MEASURED |
| `stop-server-down.json` | сервер недоступен: 0 запросов, NOT_MEASURED | NOT_MEASURED | NOT_MEASURED |
| `stop-n5-diagnostic.json` | живой CPU-фикстур-сервер, n=5 < 150: числа есть, вердикта нет | NOT_MEASURED | NOT_MEASURED |

Детерминизм: `mechanics-5-ideal-a` и `-b` побайтно совпадают без
`generated_at`; sha256 канонического JSON —
`941b5eae55347d7a315f012702a97af42eb12d0bc7158fa483f10a0fa8e27450`.

Фикстуры — `../fixtures/` (синтетика, `meta.mechanics_only=true`, не golden).
Каноническая приёмка — `../run-acceptance-r9-150.sh` на cc-gpu; разбор —
`docs/reviews/ACCEPT-R9-HARNESS-2026-11-28.ru.md`.
