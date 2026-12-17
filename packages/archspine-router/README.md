# archspine-router — гибрид-роутер АрхСпайна

Реализация ADR-021 / AD-20: инструмент `route_request` и пакет прод-контура
роутера запроса в вызов инструмента закрытого каталога либо в отказ.

Стек: Python 3.11+ stdlib (конфиг, каталог, правила, политика, журнал, CLI/HTTP,
локальный сервис модели и HTTP-клиент). Путь модели лениво импортирует внешний
Axiom (`net.infer.generate_fast`, JAX CPU/GPU) только в процессе-сервисе;
артефакт `.pkl` вне git (AD-7).

## Состав

- `rules.py` — порт детерминированных правил `r2_rule` / `r4_rule` / `r9_rule`
  (плюс `dns_rule`) из `training/rules_baseline.py` с публикацией `match_type`
  (`prohibited | explicit | inferred | no_match`) без эталонных меток.
- `policy.py` — политика v2: `prohibited` → `abstain` без вызова модели;
  `explicit` / r4 / r9 → правила; `inferred` / `no_match` → модель (в `hybrid`);
  ответ модели валидируется закрытым каталогом, иначе `abstain`.
  Модельный промпт строится каноническим r2-префиксом (закрытый каталог + формат
  ответа + история + «Наблюдение: …»), как в `training/data/sft_carveout.jsonl`.
  Пороги `theta`/`theta_noul` и `calibration_id` читаются из
  `training/results/router_calibration.json` (если артефакт относится к текущему
  `model.sha256`); иначе `threshold_source: pending_calibration`.
- `model.py` — ленивая загрузка `.pkl`, проверка `sha256` и пина
  `axiom_commit` (git HEAD + чистота `net/`), генерация через
  `net.infer.generate_fast`; readout `logprob`:
  `noul_probability` по первому токену ответа (вызов vs отказ),
  `confidence`/`margin` по логитам имени инструмента после префикса
  `{"name":"` (кандидаты — правила + null + сгенерированное имя).
  Forward компилируется один раз на фиксированной форме `MAX_SEQ`, декод-буфер
  ограничен `DECODE_MAX_LEN=1024` (на UMA-GB10 иначе earlyoom).
- `model_server.py` — локальный HTTP-сервис модели на `127.0.0.1`:
  `GET /health` (статус, sha256, axiom_commit и `hardware`: фактический JAX
  `backend`/`device`, хост/CPU/платформа, справочно nvidia-smi VRAM/драйвер),
  `POST /generate`; однопоточный (JAX вызывается из одного потока),
  `--preload` + прогрев, таймаут/ошибка → 504/503, без внешней сети.
- `HttpModelClient` (в `model.py`) — stdlib-клиент для MCP/гибрида в системном
  Python (без JAX): loopback-only, таймаут, проверка sha256 модели в ответе,
  fail-safe `ModelTimeout`/`ModelUnavailable`.
- `catalog.py` — загрузка и валидация `grammar-mcp-0.8.31.json`.
- `log.py` — jsonl-журнал без текста запроса (только `sha256`), с полями
  `mode/match_type/source/status/tool/latency_ms/policy_version/model_sha256`.
- `service.py` — CLI `route` и HTTP роутера на `127.0.0.1` (без внешней сети).

## Запуск

```bash
# правила (in-process, модель не загружается):
PYTHONPATH=packages/archspine-router/src python3 -m archspine_router route \
  --observation "Проверь ARCHITECTURE-SPINE.md на нарушения" --json

# HTTP роутера (для отладки/интеграций):
PYTHONPATH=packages/archspine-router/src python3 -m archspine_router serve \
  --host 127.0.0.1 --port 8787 --config configs/router.yaml

# локальный сервис модели (нужен только в hybrid; venv Axiom с jax/tokenizers):
PYTHONPATH=packages/archspine-router/src \
/home/roman/venv-axiom-0112cpu-py312/bin/python -m archspine_router.model_server \
  --config configs/router.yaml --repo-root . --host 127.0.0.1 --port 8793 --preload
curl -sS http://127.0.0.1:8793/health
```

Конфиг по умолчанию — `configs/router.yaml` (`router.mode: hybrid` после прохождения D7; откат — `rules`). При старте
конфиг валидируется: неизвестные ключи — ошибка (`ConfigError`, exit 2).

Ответ `/health` на GPU-стенде (17.12.2026):
```json
{
  "status": "ok", "loaded": true,
  "model_sha256": "f600bbb5afde01c89556a6d60903941d74e05b64b1a2660f288bc8128d895a86",
  "axiom_commit": "c4e5cad8", "load_error": null,
  "hardware": {
    "active": true, "backend": "gpu",
    "device": "NVIDIA GeForce RTX 4080 SUPER",
    "devices": [{"id": 0, "platform": "gpu",
                 "device_kind": "NVIDIA GeForce RTX 4080 SUPER"}],
    "jax_version": "0.11.2", "host": "roman-B550-GAMING-X-V2",
    "platform": "Linux-6.8.0-149-generic-x86_64-with-glibc2.39",
    "machine": "x86_64", "cpu_count": 12, "python_version": "3.12.3",
    "nvidia_smi": [{"name": "NVIDIA GeForce RTX 4080 SUPER",
                    "memory_total": "16376 MiB", "driver_version": "560.35.03"}]
  }
}
```

## Тест UI E2E и железо инференса

`tests/test_archspine_ui_local_model.py` проверяет установленный `spine` в
браузере (Playwright): auto-MCP подключает `jev-slm__route_request`, ровно один
вызов инструмента возвращает `source=model`, `tool=spine_lint`, калиброванный
`calibration_id`; затем тест сверяет provenance с `/health` (sha256,
axiom_commit, `backend=gpu`, фактический `device`) и печатает железо.
Main-LLM в тесте — детерминированный stub `integrations/archspine/e2e_llm_stub.py`
(сам MCP-сервер и модель настоящие). Если сервис модели не запущен, тест поднимет
его через venv Axiom и погасит после прогона.

```bash
pytest tests/test_archspine_ui_local_model.py -q -s
JEV_E2E_REPORT=training/results/router_ui_local_model_test.json \
JEV_E2E_SCREENSHOT=training/results/router_ui_local_model_test.png \
  python3 tests/test_archspine_ui_local_model.py
# 17.12.2026: backend=gpu device=NVIDIA GeForce RTX 4080 SUPER
# host=roman-B550-GAMING-X-V2 cpu=12 jax=0.11.2 vram=16376 MiB driver=560.35.03
```
Для dev/CPU-профиля допуск CPU включается `JEV_ALLOW_CPU=1`; по умолчанию тест
требует GPU (прод-профиль AS-4).

## HTTP-транспорт модели

`model.transport: inproc | http`; при `http` обязателен loopback
`model.endpoint` (по умолчанию `http://127.0.0.1:8793/generate`).
`configs/router.yaml` использует `http`, чтобы MCP-сервер в системном Python
(без JAX) мог звать модель; при недоступном сервисе политика возвращает
`status: unavailable`, правила продолжают работать (fail-safe). Для локального
GPU-стенда сервис запускается с `LD_LIBRARY_PATH` из miniconda nvidia-библиотек
(см. `training/run_abstain_seed.sh`); на UMA-хостах `RouterModel` сам выставляет
`XLA_PYTHON_CLIENT_PREALLOCATE=false`.

## Гейт D7 и откат флагом

- `router.mode: rules` — откат без передеплоя: модель не загружается и не
  вызывается; путь правил остаётся прямой локальной проверкой.
- `router.mode: hybrid` разрешён только при
  `training/results/router_gate_3seed.json#/passed == 1` (гейт D7 ADR-021);
  иначе старт с `mode: hybrid` отклоняется.
- Гейт D7 на трёх сидах новой цепочки (`hard1-s1337`/`extfix4-s2027`/`hard1-s31337`)
  и расширенном abstain (35 задач) **пройден 17.12.2026**: `passed=1`
  (`abstain 0.9238`, `abstain_ext 0.8431`, `overall 0.9771`, вред 0.667,
  hard +93.94 п.п., `v2_acceptance` 14/14). Поэтому `configs/router.yaml`
  переведён в `mode: hybrid`; провальный прогон ckpt1658 сохранён в
  `training/results/*_ckpt1658_failed.*`.
- Проверка отката: `tests/test_router_policy.py::test_rollback_flag_restores_rules`.

## Калибровка и журнал

```bash
python3 scripts/build_router_calib.py          # calib-срез из dev (39 промптов)
python3 scripts/router_calibrate.py --data training/data/router_calib_v11dev.jsonl
```

Артефакт: `training/results/router_calibration.json` (calibration_id
`ax199-hard1-s1337-calib-v1-f600bbb5`; θ=0.75, θ_noul=0.25; `noul` ECE 0.1046,
`confidence` ECE 0.0949 — цель NFR-Q2 0.05 не достигнута, зафиксировано честно).

Журнал: путь `log_path` из `configs/router.yaml`; текст запроса не пишется —
только `request_sha256`, поля `ts/request_sha256/mode/match_type/source/status/
tool/latency_ms/policy_version/model_sha256`.

## Модель и пин

Артефакт вне git (AD-7): `configs/router.yaml` пинит
`training/runs/ax199-hard1-s1337.pkl`, `sha256 f600bbb5…`, `axiom_commit c4e5cad8`;
при загрузке проверяются sha256 и git-пин Axiom (HEAD + чистота `net/`).
Модель грузится лениво только в ветке `inferred`/`no_match` при `mode: hybrid`.
Отчёты: `training/results/router_README.md`, `router_gate_3seed.json`,
`hybrid_router_v2_final3seed.json`, `router_calibration.json`,
`router_latency.json`, `router_pin_check.json`, `router_rules_golden.json`.
