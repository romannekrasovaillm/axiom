# archspine-router — гибрид-роутер АрхСпайна

Реализация ADR-021 / AD-20: инструмент `route_request` и пакет прод-контура
роутера запроса в вызов инструмента закрытого каталога либо в отказ.

Стек: Python 3.11+ stdlib (конфиг, каталог, правила, политика, журнал, CLI/HTTP);
путь модели лениво импортирует внешний Axiom (`net.infer.generate_fast`, JAX CPU),
артефакт `.pkl` вне git (AD-7).

## Состав

- `rules.py` — порт детерминированных правил `r2_rule` / `r4_rule` / `r9_rule`
  (плюс `dns_rule`) из `training/rules_baseline.py` с публикацией `match_type`
  (`prohibited | explicit | inferred | no_match`) без эталонных меток.
- `policy.py` — политика v2: `prohibited` → `abstain` без вызова модели;
  `explicit` / r4 / r9 → правила; `inferred` / `no_match` → модель (в `hybrid`);
  ответ модели валидируется закрытым каталогом, иначе `abstain`.
- `model.py` — ленивая загрузка `.pkl`, генерация через `net.infer.generate_fast`,
  readout: `noul_probability` по логитам первого токена ответа (префикс вызова
  против префикса отказа), `confidence`/`margin` по короткому списку кандидатов;
  таймаут/ошибка → `unavailable`.
- `catalog.py` — загрузка и валидация `grammar-mcp-0.8.31.json`.
- `log.py` — jsonl-журнал без текста запроса (только `sha256`), с полями
  `mode/match_type/source/status/tool/latency_ms/policy_version/model_sha256`.
- `service.py` — CLI `route` и HTTP на `127.0.0.1` (без внешней сети).

## Запуск

```bash
PYTHONPATH=packages/archspine-router/src python3 -m archspine_router route \
  --observation "Проверь ARCHITECTURE-SPINE.md на нарушения" --json

PYTHONPATH=packages/archspine-router/src python3 -m archspine_router serve \
  --host 127.0.0.1 --port 8787 --config configs/router.yaml
```

Конфиг по умолчанию — `configs/router.yaml` (`router.mode: rules`). При старте
конфиг валидируется: неизвестные ключи — ошибка (`ConfigError`, exit 2).

## Откат флагом

`router.mode: rules` — откат без передеплоя: модель не загружается и не вызывается;
путь правил остаётся прямой локальной проверкой. Режим `hybrid` разрешён только при
`training/results/router_gate_3seed.json#/passed == 1` (гейт D7 ADR-021);
иначе старт с `mode: hybrid` отклоняется. Проверка отката:
`tests/test_router_policy.py::test_rollback_flag_restores_rules`.

## Журнал

Путь задан `log_path` в `configs/router.yaml` (по умолчанию
`training/results/router_requests.jsonl`). Каждая запись — jsonl с `ts`,
`request_sha256` (sha256 текста запроса вместо самого текста), `mode`,
`match_type`, `source`, `status`, `tool`, `latency_ms`, `policy_version`,
`model_sha256`. Текст наблюдения и истории в журнал не попадает.

## Модель и пин

Артефакт модели вне git (AD-7): путь, `sha256`, `axiom_path`, `axiom_commit`
(`c4e5cad8`), `timeout_ms`, `max_new_tokens` заданы в `configs/router.yaml`.
Модель грузится лениво только в ветке `inferred`/`no_match` при `mode: hybrid`;
таймаут/недоступность дают `status: unavailable`, правила продолжают работать.
Отчёты: `training/results/router_README.md`, `router_rules_golden.json`,
`router_latency.json`, `router_pin_check.json`.
