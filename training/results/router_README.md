# Гибрид-роутер АрхСпайна — прод-контур (ADR-021 / AD-20)

Реализация: `packages/archspine-router/` (правила, политика v2, адаптер модели,
локальный HTTP-сервис модели, каталог, журнал, CLI/HTTP), `configs/router.yaml`,
`specs/mcp/route_request.tool.json`, регистрация `route_request` в
`packages/mcp-server` (профиль `router`).

## Текущее состояние (2026-12-16)

- `configs/router.yaml`: `router.mode: rules` — **hybrid выключен**.
- Трёхсидовый гейт D7 выполнен на ckpt1658 (`training/results/router_gate_3seed.json`):
  **`passed = 0`**. Провалены проверки abstain:
  `abstain` (35 задач = carve-out 18 + расширенный eval_ext 17) — hybrid **0.6667**
  при пороге ≥ 0.80; `abstain_ext` (17) — **0.3137** при пороге ≥ 0.80.
  Остальные проверки D7 пройдены: общий carve-out 131 — hybrid **0.9822**
  (rules 0.6336, model 0.8321), вред **0**, трудный срез +92.9 п.п. [84.8; 99.0],
  `v2_acceptance` met=true (14/14 срезов), 3 сида.
- Причина провала: на расширенном abstain (missing_data / out_of_catalog /
  contradictory) модель почти не отказывается: по сидам 3/17, 0/17, 2/17
  (среднее 0.098), гибрид v2 маршрутизирует 12 из 17 к модели (правила дают
  верный отказ только 5/17 и `no_match` 2/17) и получает 0.3137. Классические
  abstain-срезы carve-out (plain+hard) гибрид проходит 18/18.
- Откат/безопасность: `router.mode: rules`; `prohibited` никогда не вызывает
  модель; ответ модели валидируется закрытым каталогом; модель недоступна/таймаут
  → `status: unavailable` (правила продолжают работать); журнал без текста запроса.

## D7: команды и артефакты

```bash
# три сида ckpt1658 + расширенный abstain (17 промптов) в срезах
python3 training/hybrid_router_score.py --policy v2 --final-3seed \
  --out-json training/results/hybrid_router_v2_final3seed.json \
  --out-report training/results/hybrid_router_v2_final3seed_report.md
python3 training/router_gate_3seed.py   # exit 3, passed=0
```

- `training/results/hybrid_router_v2_final3seed.json` / `_report.md` — скоринг
  3 сидов, 4000-парный bootstrap, seed 1337.
- `training/results/rules_abstain_ext.json` — ответы правил (с `match_type`) на
  `training/data/abstain_eval_ext.jsonl` (`rules_baseline.py --slices abstain_ext`).
- Предсказания модели на расширенном abstain:
  `training/runs/ax199-final-s{1337,2027,31337}-abstain-ext-prefill-thinkeval.json`
  (eval на GB10 со снимком Axiom `c4e5cad8`; симметрично carve-out prefill):
  точность модели 3/17, 0/17, 2/17.
- Срез `abstain` в скоринге = 35 задач (18 carve-out plain+hard + 17 eval_ext);
  `overall` остаётся carve-out 131. Гейт требует `abstain` ≥ 0.80 на ≥ 30 и
  `abstain_ext` ≥ 0.80 — правило усилено относительно старого n=18, не ослаблено.
- Артефакт модели роутера: `training/runs/ax199-final-s1337.pkl`
  `sha256 ba6f11149d038017b1c2a0a6ee3e439af02165ddfc1ca96d7901178d5c9d9ece`,
  `axiom_commit c4e5cad8`; `scripts/router_pin_check.py` → mismatches=0.

## Модель как локальный HTTP-сервис (ADR-021 D6, поправка)

```bash
# в venv Axiom (jax/tokenizers), только loopback:
PYTHONPATH=packages/archspine-router/src \
/home/roman/venv-axiom-0112cpu-py312/bin/python -m archspine_router.model_server \
  --config configs/router.yaml --repo-root . --host 127.0.0.1 --port 8793 --preload
curl -sS http://127.0.0.1:8793/health
# GET /health → status=ok, loaded=true, model_sha256=ba6f1114…
# POST /generate {prompt,candidates,max_new_tokens,timeout_ms}
#   → {text,noul_probability,probabilities,confidence,margin,logits_source,
#      elapsed_ms,model_sha256,axiom_commit}; таймаут 504, ошибка/недоступность 503.
```

- `configs/router.yaml`: `model.transport: http`, `model.endpoint:
  http://127.0.0.1:8793/generate`, `timeout_ms: 3000`, `max_new_tokens: 128`.
  MCP-сервер (`python3 -m mcp_server --profile router`) в системном Python зовёт
  модель только по HTTP; `router.mode: rules` модель не загружает и не вызывает.
- Сервис однопоточный (JAX вызывается из одного потока), `--preload` компилирует
  forward/декод; при загрузке проверяются sha256 артефакта и git-пин Axiom
  (HEAD + чистота `net/`); внешней сети нет.
- `RouterModel` компилирует forward фиксированной формы `MAX_SEQ=640` (jit) и
  ограничивает декод-буфер `DECODE_MAX_LEN=1024`; на UMA-GB10 выставлен
  `XLA_PYTHON_CLIENT_PREALLOCATE=false` (иначе JAX преаллоцирует ~75 % памяти и
  earlyoom убивает сервис).
- Политика строит для модели канонический r2-промпт (закрытый каталог + формат +
  история + «Наблюдение: …»), а readout считает `confidence`/`margin` по логитам
  имени инструмента после `{"name":"` (первый токен ответа различает только
  вызов/отказ). Без этого MCP-путь был бы out-of-distribution относительно
  обучения и калибровки.

## Калибровка readout/порогов

```bash
python3 scripts/build_router_calib.py    # dev v1/v1.1 r2_call минус train/carve-out/ext → 39
python3 scripts/router_calibrate.py --data training/data/router_calib_v11dev.jsonl \
  --out training/results/router_calibration.json --report training/results/router_calibration.md
```

- `training/results/router_calibration.json`: `calibration_id
  ax199-final-s1337-calib-v1-ba6f1114`; срез dev (n=39: 32 call, 7 abstain);
  точность модели 0.9487, abstain precision 1.000 / recall 0.714.
- `noul_probability`: ECE **0.0522**, Brier 0.0511; `confidence`: ECE **0.0510**,
  Brier 0.0511 — немного выше цели NFR-Q2 (ECE ≤ 0.05), зафиксировано без подгонки.
- Выбраны θ=**0.5** (confidence) и θ_noul=**0.5** (noul) по сетке F1; политика
  читает их из артефакта (при совпадении `model.sha256`) и отдаёт
  `threshold_source: calibrated`, иначе `pending_calibration`.
- Замер калибровки на GB10 (HTTP-сервис, реальный артефакт, jitted forward):
  p50 **952.0 мс**, p95 **1009.3 мс**, max 1013.3 мс (n=39,
  `max_new_tokens=128`; таймаут замера 30 с). Официальный замер
  `scripts/router_latency.py` на GB10 (24 промпта): правила p50 1.981 / p95
  2.743 мс; модель p50 **967.9** / p95 **1018.2** мс, статусы ok=20,
  abstain=4, unavailable=0 (`training/results/router_latency_gb10.json`). Бюджет
  ADR-021 AS-4 p95 ≤ 3000 мс на GB10-GPU выполняется; локальный CPU-профиль —
  нет (см. ниже).

## Латентность и NFR

```bash
# при поднятом локальном сервисе модели (порт 8793):
python3 scripts/router_latency.py
python3 scripts/router_pin_check.py
```

- `training/results/router_latency.json` — реальные правила (in-process) и
  реальный путь модели через настроенный транспорт (без мок-адаптера):
  фиксируются host/loadavg, статусы, таймауты, p50/p95, бюджеты; если сервис
  недоступен — `measured=false` и `error`, мок-числа не подставляются.
- Целевой стенд RTX 4080 (реальный артефакт, HTTP-сервис, loadavg 12.8,
  `scripts/router_latency.py`): правила p50 3.969 / p95 **5.638** мс (≤50);
  модель p50 **640.4** / p95 **716.5** мс (≤3000), статусы ok=20, abstain=4,
  unavailable=0; калибровочный срез n=39: p50 731.9 / p95 1352.5 мс.
- GB10 (`router_latency_gb10.json`): правила p95 2.743 мс; модель p50 967.9 /
  p95 1018.2 мс; калибровка n=39: p50 952.0 / p95 1009.3 мс.
- Модель на CPU: пошаговый декод (`generate_fast`) memory-bound (~0.4–0.5
  с/токен на загруженном локальном CPU, один запрос ~88 с) — CPU-профиль
  бюджета 3 с не выполняется; рабочий профиль — GPU (RTX 4080 / GB10) с
  `LD_LIBRARY_PATH` из miniconda nvidia-библиотек. Честные числа и хосты — в
  `router_latency.json` / `router_latency_gb10.json`.
- Стабильность сервиса (`training/results/router_service_stability.md`):
  100 последовательных HTTP-вызовов, 0 ошибок; p50 513.6 / p95 835.8 / p99
  942.4 мс (max 955.3, loadavg 16.3); клиентский таймаут 50 мс → `ModelTimeout`
  за 51.1 мс; политика с timeout_ms=50 → `status=unavailable, reason=model_timeout`
  за 127.6 мс; после таймаута сервис отвечает на следующий запрос (очередь
  однопоточного сервера).
- `docs/spec/nfr.md`: добавлены цели/факты по route_request; ECE 0.0522 слегка
  выше цели 0.05, p95 модели на CPU — открытый разрыв (гейт D7 уже провален по
  abstain, hybrid выключен).

## E2E с ArchSpine (MCP route_request)

- MCP-сервер профиля `router` поднимается без `--stub-model`/`--model-artifact`
  (модель роутера живёт в `configs/router.yaml` + HTTP-сервисе):
  `PYTHONPATH=packages/mcp-server/src:packages/archspine-router/src python3 -m mcp_server --profile router --repo-root /home/roman/jev-slm --transport stdio`
- `integrations/archspine/mcp_router.json` — фрагмент `mcp.json`
  (`mcpServers.jev-slm`, `python3 -m mcp_server --profile router`).
- Проверено на установленном `spine 0.8.33`:
  `spine mcp list` видит `jev-slm__route_request`;
  `spine mcp call jev-slm__route_request '{"observation":"Проверь ARCHITECTURE-SPINE.md на нарушения","catalog_version":"0.8.31"}'`
  возвращает валидированный `{"status":"ok","source":"rules","tool":{"name":"spine_lint",...}}`
  с provenance (`calibration_id`, `thresholds_used`, `model_sha256`, `axiom_commit`).
- Браузерный `spine ui`: в установленной 0.8.33 браузерная сессия не подключает
  внешние MCP-инструменты (только TUI). Контракт интеграции и минимальная правка
  — worktree `/home/roman/.archspine-worktrees/jev-slm-webui-mcp-20261216`
  (ветка `jev-slm/e2e-webui-mcp`, см. `integrations/archspine/README.md`):
  при `mcp.connect_on_start=true` инструменты `server__tool` регистрируются в
  реестре агента и добавляются в eager-набор ленивого профиля. E2E-проба с
  локальным stub-провайдером `integrations/archspine/e2e_llm_stub.py` приведена
  в `integrations/archspine/README.md`.

## Два интерпретатора

- Адаптер модели (`archspine_router.model.RouterModel`) требует JAX/ml_dtypes —
  работает только в `/home/roman/venv-axiom-0112cpu-py312` (в системном python —
  NumPy 1.x, `numpy.core.multiarray failed to import`).
- MCP-сервер и политика — системный python; транспорт модели — HTTP
  (`HttpModelClient`, stdlib, loopback-only).
- Тесты: `python3 -m pytest tests/test_router_policy.py tests/test_router_contract.py
  tests/test_router_model_http.py tests/test_router_model_adapter.py
  tests/test_router_rules_golden.py -q`; slow smoke реального pkl — в venv Axiom.
