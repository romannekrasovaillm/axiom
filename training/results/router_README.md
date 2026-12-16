# Гибрид-роутер АрхСпайна — прод-контур (ADR-021 / AD-20)

Реализация: `packages/archspine-router/` (правила, политика v2, адаптер модели,
каталог, журнал, CLI/HTTP), `configs/router.yaml`, `specs/mcp/route_request.tool.json`,
регистрация `route_request` в `packages/mcp-server` (профиль `router`).

## Запуск

```bash
# CLI (режим rules по умолчанию; модель не загружается, <= 50 мс)
PYTHONPATH=packages/archspine-router/src python3 -m archspine_router route \
  --observation "Проверь ARCHITECTURE-SPINE.md на нарушения" --json

# HTTP только на loopback (без внешней сети)
PYTHONPATH=packages/archspine-router/src python3 -m archspine_router serve \
  --host 127.0.0.1 --port 8787 --config configs/router.yaml

# MCP: профиль router (нужен --stub-model или --model-artifact по правилам сервера)
PYTHONPATH=packages/mcp-server/src python3 -m mcp_server --profile router --stub-model
```

Проверка: `pytest tests/test_router_policy.py tests/test_router_rules_golden.py
tests/test_router_contract.py tests/test_router_model_adapter.py -q` (в песочнице без
pytest те же файлы запускаются напрямую `python3 tests/test_router_*.py`).

## Режимы и откат флагом

- `router.mode: rules` (значение по умолчанию в `configs/router.yaml`) — правила
  отвечают прямой локальной проверкой; **модель не загружается и не вызывается**
  (`test_rules_mode_never_calls_model`). `inferred` → инструмент правила,
  `no_match` → `abstain`; `prohibited` → `abstain` без модели.
- `router.mode: hybrid` — `prohibited` по-прежнему отказ без модели
  (`test_prohibited_never_calls_model`); `explicit`/r4/r9 → правила;
  `inferred`/`no_match` → модель, ответ валидируется закрытым каталогом
  `grammar-mcp-0.8.31.json` (неизвестный инструмент / невалидный JSON / пустой вывод →
  `abstain`; таймаут → `unavailable`).
- **Гейт D7:** `hybrid` разрешён только при
  `training/results/router_gate_3seed.json#/passed == 1`; иначе старт с `mode: hybrid`
  отклоняется (`test_hybrid_requires_gate`). Файла гейта в репозитории нет, пока
  трёхсидовый гейт не выполнен.
- **Откат:** переключить `router.mode: rules` в конфиге и перезапустить сервис
  (без передеплоя). Путь правил остаётся прямой локальной проверкой без MCP.
  Проверка: `tests/test_router_policy.py::test_rollback_flag_restores_rules`.
- Для тестового гибрида конфиг может задать `router.gate_path` (путь к JSON гейта);
  в прод-конфиге ключ отсутствует — используется
  `training/results/router_gate_3seed.json`.

## Журнал

Каждая маршрутизация пишет jsonl в `log_path` из `configs/router.yaml`
(по умолчанию **`training/results/router_requests.jsonl`**; для CLI можно
переопределить `--log-path`, отключить — `--no-log`). Текст запроса в журнал НЕ
попадает — только `request_sha256`; поля записи: `ts, request_sha256, mode,
match_type, source, status, tool, latency_ms, policy_version, model_sha256`.

## Конфиг

`configs/router.yaml`: `router.mode: rules`, `router.policy_version: router-v2`,
`model.{path, sha256, axiom_path, axiom_commit: c4e5cad8, timeout_ms, max_new_tokens}`,
`budgets.{rules_max_ms: 50, model_p95_max_ms: 3000}`, `log_path`.
Валидируется при старте; неизвестные ключи — `ConfigError` (exit 2).

Модель: путь `training/runs/ax199-abstain-s1337-t6.pkl` (вне git, AD-7), код
`/home/roman/axiom` (`net/` на `c4e5cad8`), загрузка ленивая, генерация через
`net.infer.generate_fast`, readout `logprob` (`noul_probability` по логитам первого
токена «вызов vs отказ», `confidence`/`margin` по короткому списку кандидатов).

> Примечание об окружении: артефакт `.pkl` и внешний `/home/roman/axiom` в этом
> worktree не смонтированы. Поэтому `training/results/router_pin_check.json` фиксирует
> `mismatches = 0` по пину `model.axiom_commit == c4e5cad8`, но
> `verified_against_tree = false`; `sha256` артефакта в `configs/router.yaml` записан
> по дескриптору пути артефакта — после монтирования артефакта пересчитать:
> `python3 scripts/router_pin_check.py --write-sha256`. Модельный путь в
> `router_latency.json` измерен с мок-адаптером (`model.measured = false`),
> реальный smoke-тест помечен `slow` и пропускается без артефакта.

## Отчёты и воспроизведение

- `training/results/router_rules_golden.json` — `bench_ok = 67/67`
  (`python3 training/eval_archspine_bench.py --rules-baseline`) и вектор `ok`
  совпадает с `training/results/rules_carveout.json` (146/146); генерируется
  `python3 scripts/router_rules_golden.py`.
- `training/results/router_latency.json` — p50/p95 правил и модельного маршрута
  на 24 промптах (`python3 scripts/router_latency.py`).
- `training/results/router_pin_check.json` — пин `axiom_commit = c4e5cad8`,
  `mismatches = 0` (`python3 scripts/router_pin_check.py`).
- `training/results/router_gate_3seed.json` — условие включения `hybrid` (AS-5/D7),
  появится после трёхсидового гейта ckpt1658.

## Два интерпретатора (16.12, проверено тестами)

- Адаптер модели (`archspine_router.model`) требует JAX/ml_dtypes — работает только в `/home/roman/venv-axiom-0112cpu-py312` (в системном python — NumPy 1.x, `numpy.core.multiarray failed to import`).
- Контракт инструмента (`tests/test_router_contract.py`) требует `jsonschema` — системный python.
- Следствие для прода: in-process гибрид в интерпретаторе MCP-сервера невозможен. Модель — отдельный локальный сервис (axiom venv, HTTP 127.0.0.1), MCP-сторона зовёт его по HTTP только в mode=hybrid; путь правил — in-process, чистый python. До появления HTTP-транспорта mode=hybrid в MCP-сервере даёт `unavailable` (fail-safe), а не ложный ответ.
- Запуск тестов: `venv-axiom-0112cpu-py312/bin/python -m pytest tests/test_router_policy.py tests/test_router_model_adapter.py` и `python3 -m pytest tests/test_router_contract.py`. Тайминговые утверждения пропускаются при load > числа ядер; бюджеты подтверждает `scripts/router_latency.py` в тихое окно.
- Бюджеты: `rules_max_ms` (in-process, 50) и `cli_cold_start_max_ms` (запуск CLI-процесса, 200) — раздельно.
