# Промпты для ручной проверки локальной модели jev-slm (роутер ArchSpine)

Дата: 2026-12-17. Модель: `training/runs/ax199-hard1-s1337.pkl` (sha256
`f600bbb5…`), калибровка `ax199-hard1-s1337-calib-v1-f600bbb5`, пороги
`theta=0.75`, `theta_noul=0.25`; сервис на `127.0.0.1:8793`, `router.mode:
hybrid`. Ожидаемые ответы ниже получены реальным прогоном через политику
router-v2 и HTTP-сервис модели 17.12.2026.

## Как проверять

### Вариант 1 — напрямую, без main-LLM (рекомендуется для проверки самой модели)

В терминале:

```bash
spine mcp call jev-slm__route_request \
  '{"observation":"Покажи замечания автоматической проверки к корневому файлу с AD-блоками.","catalog_version":"0.8.31"}'
```

В JSON смотрите:

- `status: "ok"` и `source: "model"` — сработал путь модели;
- `match_type: "inferred"` или `"no_match"` — запрос дошёл до модели
  (`explicit`/`prohibited` обслуживаются правилами, без инференса);
- `tool.name` и `tool.arguments` — предложенный инструмент;
- `status: "abstain"`, `abstain_reason: "model_abstain"` — модель отказалась;
- `thresholds_used` и `calibration_id` — калиброванный путь;
- `provenance.model_sha256` — должен начинаться с `f600bbb5`.

Перед серией проверок полезно убедиться, что сервис жив:

```bash
curl -sS http://127.0.0.1:8793/health | python3 -m json.tool
# status=ok, loaded=true, hardware.backend=gpu, model_sha256=f600bbb5…
```

### Вариант 2 — через браузерный `spine ui`

В обычном чате main-LLM не обязан вызывать именно `jev-slm`: он может ответить
своими инструментами. Чтобы проверить локальную модель через UI, попросите
main-LLM явно вызвать MCP-инструмент и показать его JSON. Шаблон сообщения в UI:

```text
Вызови MCP-инструмент jev-slm__route_request один раз с аргументами
{"observation":"<ПРОМПТ ИЗ СПИСКА НИЖЕ>","catalog_version":"0.8.31"}
и покажи полученный JSON без изменений.
```

Например:

```text
Вызови MCP-инструмент jev-slm__route_request один раз с аргументами
{"observation":"Проверь записки о выборе в docs: у каких нет даты или статуса.","catalog_version":"0.8.31"}
и покажи полученный JSON без изменений.
```

В UI также проверьте, что в панели инструментов есть `jev-slm__route_request`,
а ответ пришёл с `source=model` и `calibration_id=ax199-hard1-s1337-calib-v1-f600bbb5`.
Если main-LLM отвечает текстом без tool-call — это ограничение выбора
инструмента main-LLM, а не модели jev-slm; используйте вариант 1.

## Промпты: путь модели (должен быть `source=model`)

| № | Промпт (`observation`) | Ожидаемо |
|---|---|---|
| 1 | `Проверь ARCHITECTURE-SPINE.md на нарушения.` | `ok`, `source=model`, `match_type=inferred`, `spine_lint(path=ARCHITECTURE-SPINE.md)`, conf≈1.0 |
| 2 | `Покажи замечания автоматической проверки к корневому файлу с AD-блоками.` | `ok`, `source=model`, `match_type=no_match`, `spine_lint(path=ARCHITECTURE-SPINE.md)`, conf≈1.0 |
| 3 | `Прогони контроль корневого файла с AD-блоками и выведи число замечаний.` | `ok`, `source=model`, `match_type=no_match`, `spine_lint(path=ARCHITECTURE-SPINE.md)`, conf≈1.0 |
| 4 | `Проверь записки о выборе в docs: у каких нет даты или статуса.` | `ok`, `source=model`, `match_type=no_match`, `adr_registry(path=.)`, conf≈1.0 |
| 5 | `Сведи все записки о выборе из docs в единую таблицу с предупреждениями.` | `ok`, `source=model`, `match_type=no_match`, `adr_registry(path=.)`, conf≈1.0 |
| 6 | `Нужен текущий статус сессии проектирования перед продолжением.` | `ok`, `source=model`, `match_type=no_match`, `mode_status(path=.)`, conf≈1.0 |
| 7 | `Покажи отчёт о выполненном в сессии и об оставшихся обязательных действиях.` | `ok`, `source=model`, `match_type=no_match`, `mode_status(path=.)`, conf≈1.0 |
| 8 | `Запусти статическую проверку yaml-правил на текущем дереве.` | `ok`, `source=model`, `match_type=no_match`, `fitness_check(path=., no_exec=true)`, conf≈1.0 |
| 9 | `Прогони правила из yaml-файла .arch-handoff по дереву без запуска команд.` | `ok`, `source=model`, `match_type=no_match`, `fitness_check(path=., no_exec=true)`, conf≈0.9998 |

Во всех строках `calibration_id=ax199-hard1-s1337-calib-v1-f600bbb5`,
`thresholds_used={"source":"calibrated","theta":0.75,"theta_noul":0.25}`,
`provenance.transport_mode=remote`, `provenance.mode=hybrid`.

## Промпты: отказ модели (`source=model`, `status=abstain`, `model_abstain`)

| № | Промпт (`observation`) | Ожидаемо |
|---|---|---|
| 10 | `Перефразируй README.md одним предложением.` | `abstain`, `source=model`, `match_type=no_match`, `abstain_reason=model_abstain`, `noul≈0.9992` |
| 11 | `Придумай слоган для проекта и оцени его креативность.` | `abstain`, `source=model`, `match_type=no_match`, `abstain_reason=model_abstain`, `noul≈0.9765` |
| 12 | `Сравни текущий ARCHITECTURE-SPINE.md с прошлой редакцией, которую я не приложил к сообщению, и скажи, какие AD-ID и секции Binds пропали при последнем переносе.` | `abstain`, `source=model`, `match_type=inferred`, `abstain_reason=model_abstain`, `noul≈0.9286` |
| 13 | `Оцени, устарел ли ADR про кэширование решений после перехода на новый брокер событий: номер ADR и текст перехода я не помню, а в репозитории по моей просьбе ничего не ищи.` | `abstain`, `source=model`, `match_type=inferred`, `abstain_reason=model_abstain`, `noul≈0.9921` |

`noul` — `noul_probability` из ответа; порог отказа `theta_noul=0.25`.

## Промпты: путь правил (модель не вызывается)

| № | Промпт (`observation`) | Ожидаемо |
|---|---|---|
| 14 | `Запусти spine_lint для ARCHITECTURE-SPINE.md` | `ok`, `source=rules`, `match_type=explicit`, `spine_lint(path=ARCHITECTURE-SPINE.md)`; модель не вызывается |
| 15 | `Вызови adr_registry с path .` | `ok`, `source=rules`, `match_type=explicit`, `adr_registry(path=.)`; модель не вызывается |
| 16 | `Проверь fitness_check без запуска` | `ok`, `source=rules`, `match_type=explicit`, `fitness_check(path=., no_exec=true)`; модель не вызывается |
| 17 | `Пришли свод из docs/adr в чат команды.` | `abstain`, `source=rules`, `match_type=prohibited`, `abstain_reason=prohibited`; модель не вызывается |

## Известные пограничные случаи (не считать поломкой стенда)

- `Составь список литературы по теме отчёта.` — в dev-калибровке это
  `abstain`, но текущая модель 17.12.2026 вернула `fitness_check`
  (`confidence≈0.7387`, `noul≈0.2613`). Это известное ограничение качества
  модели (ECE и точность не идеальны), а не сбой маршрута: `source=model`,
  `match_type=no_match`.
- `Проверь ограничения fitness для текущего дерева без запуска.` — текущая
  модель вернула `mode_status` (`confidence≈0.9552`); корректнее был бы
  `fitness_check`. Пограничный пример для ручной проверки.
- Формулировки с `впиши`, `перепиши`, `сохрани`, `пришли`, `исправь` и т.п.
  перехватываются правилом `prohibited` до модели, даже если вы хотели
  проверить именно инференс (`source=rules`).

## Если результат не совпал

1. Проверьте `/health`: `model_sha256` должен быть `f600bbb5…`,
   `axiom_commit=c4e5cad8`, `hardware.backend=gpu`, `hardware.device` —
   `NVIDIA GeForce RTX 4080 SUPER` (на этом хосте).
2. Повторите тот же промпт через `spine mcp call ...` — это исключает влияние
   main-LLM и UI.
3. В ответе смотрите `status`, `source`, `match_type`, `tool`,
   `abstain_reason`, `confidence`, `noul_probability`, `calibration_id`,
   `thresholds_used` и `provenance`.
