# Гибрид-роутер АрхСпайна — прод-контур (ADR-021 / AD-20)

Реализация: `packages/archspine-router/` (правила, политика v2, адаптер модели,
локальный HTTP-сервис модели, каталог, журнал, CLI/HTTP), `configs/router.yaml`,
`specs/mcp/route_request.tool.json`, регистрация `route_request` в
`packages/mcp-server` (профиль `router`).

## Текущее состояние (17.12.2026)

- `configs/router.yaml`: **`router.mode: hybrid`** — гейт D7 пройден на новой
  цепочке данных/модели; откат — флаг `router.mode: rules` (без передеплоя,
  тест `test_rollback_flag_restores_rules`).
- Трёхсидовый гейт D7 (`training/results/router_gate_3seed.json`, 17.12.2026):
  **`passed = 1`**. Сиды: `ax199-hard1-s1337`, `ax199-extfix4-s2027`,
  `ax199-hard1-s31337`. Пройдено: `abstain` (35 = carve-out 18 + eval_ext 17) —
  **0.9238** ≥0.80; `abstain_ext` (17) — **0.8431** ≥0.80; `overall` 131 hybrid
  **0.9771** [0.9542; 0.9924] (rules 0.6336, model 0.8193), вред **0.667** ≤2,
  трудный срез +**93.94** п.п. [86.87; 98.99], `v2_acceptance` met=true (14/14),
  3 сида. Провальный прогон ckpt1658 сохранён в
  `training/results/router_gate_3seed_ckpt1658_failed.json` и
  `hybrid_router_v2_final3seed_ckpt1658_failed.*`.
- Продуктовая модель: `training/runs/ax199-hard1-s1337.pkl` sha256
  `f600bbb5afde01c89556a6d60903941d74e05b64b1a2660f288bc8128d895a86`,
  `axiom_commit c4e5cad8`; цепочка SFT от ckpt1658 + synthetic abstain-данные
  (`abstain_ext_train` 228, `abstain_ext_train_v2` 972, `abstain_hard_replay` 822;
  near-dup guard <0.80 к eval_ext/carveout, без eval-промптов). Подробности и
  отрицательные результаты — `training/results/router_candidate_abstain_progress.md`.
- Откат/безопасность: `prohibited` никогда не вызывает модель; ответ модели
  валидируется закрытым каталогом; модель недоступна/таймаут → `status:
  unavailable` (правила продолжают работать); журнал без текста запроса.
- Открытые разрывы: ECE калибровки нового артефакта 0.1046/0.0949 (dev) и
  0.1042/0.1144 (holdout) выше цели NFR-Q2 ≤0.05; CPU-профиль (~88 с/запрос) не
  проходит AS-4. Браузерный `spine ui` E2E на hybrid-проде и новом артефакте
  пройден 17.12.2026 (`router_e2e_archspine_latest.md` и автотест
  `tests/test_archspine_ui_local_model.py`); main-LLM в E2E — stub, MCP+модель
  настоящие.

## D7: команды и артефакты

```bash
# финальный 3-seed скоринг (новые сиды) + гейт D7
python3 training/hybrid_router_score.py --policy v2 \
  --model training/runs/ax199-hard1-s1337-prefill-thinkeval.json \
  --model training/runs/ax199-extfix4-s2027-prefill-thinkeval.json \
  --model training/runs/ax199-hard1-s31337-prefill-thinkeval.json \
  --out-json training/results/hybrid_router_v2_final3seed.json \
  --out-report training/results/hybrid_router_v2_final3seed_report.md
python3 training/router_gate_3seed.py --score-json training/results/hybrid_router_v2_final3seed.json \
  --out training/results/router_gate_3seed.json   # exit 0, passed=1
```

- `training/results/hybrid_router_v2_final3seed.json` / `_report.md` — скоринг
  3 сидов, 4000-парный bootstrap, seed 1337; `pooled`/`slices` содержат
  `abstain_ext`, `abstain` (35), `hard` (33), `overall` (131).
- `training/results/rules_abstain_ext.json` — ответы правил (с `match_type`) на
  `training/data/abstain_eval_ext.jsonl`.
- Предсказания выбранных сидов:
  `training/runs/ax199-hard1-s1337-prefill-thinkeval.json` (+ `-abstain-ext-…`),
  `training/runs/ax199-extfix4-s2027-prefill-thinkeval.json` (+ ext),
  `training/runs/ax199-hard1-s31337-prefill-thinkeval.json` (+ ext).
- Срез `abstain` = 35 задач (18 carve-out plain+hard + 17 eval_ext); `overall`
  остаётся carve-out 131. Гейт требует `abstain` ≥0.80 на ≥30 и `abstain_ext`
  ≥0.80 — правило не ослаблено.
- Артефакт модели роутера: `training/runs/ax199-hard1-s1337.pkl`
  `sha256 f600bbb5afde01c89556a6d60903941d74e05b64b1a2660f288bc8128d895a86`,
  `axiom_commit c4e5cad8`; `scripts/router_pin_check.py` → mismatches=0.
- `training/results/router_candidate_abstain_progress.md` — история цепочки
  кандидатов (s1337: ext hybrid 0.4706→0.5882→0.7647→0.8824→0.9412; hard replay
  16/17), включая отрицательный результат `hard1-s2027` (ext 0.5294).

## Модель как локальный HTTP-сервис (ADR-021 D6, поправка)

```bash
# в venv Axiom (jax/tokenizers), только loopback:
PYTHONPATH=packages/archspine-router/src \
/home/roman/venv-axiom-0112cpu-py312/bin/python -m archspine_router.model_server \
  --config configs/router.yaml --repo-root . --host 127.0.0.1 --port 8793 --preload
curl -sS http://127.0.0.1:8793/health
# GET /health → status=ok, loaded=true, model_sha256=f600bbb5…,
#   hardware={active:true, backend:"gpu", device:"NVIDIA GeForce RTX 4080 SUPER",
#   devices:[{id:0,platform:"gpu",device_kind:"NVIDIA GeForce RTX 4080 SUPER"}],
#   jax_version:"0.11.2", host, platform, machine:"x86_64", cpu_count:12,
#   nvidia_smi:[{name, memory_total:"16376 MiB", driver_version:"560.35.03"}]}
# POST /generate {prompt,candidates,max_new_tokens,timeout_ms}
#   → {text,noul_probability,probabilities,confidence,margin,logits_source,
#      elapsed_ms,model_sha256,axiom_commit}; таймаут 504, ошибка/недоступность 503.
```

- `configs/router.yaml`: `model.transport: http`, `model.endpoint:
  http://127.0.0.1:8793/generate`, `timeout_ms: 3000`, `max_new_tokens: 128`.
  MCP-сервер (`python3 -m mcp_server --profile router`) в системном Python зовёт
  модель только по HTTP; в `router.mode: hybrid` inferred/no_match идут в модель, а `router.mode: rules` модель не загружает и не вызывает.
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
python3 scripts/router_calibrate.py --data training/data/router_holdout_v1test.jsonl \
  --out training/results/router_calibration_holdout.json --report training/results/router_calibration_holdout.md
```

- `training/results/router_calibration.json`: `calibration_id
  ax199-hard1-s1337-calib-v1-f600bbb5`; dev n=39 (32 call, 7 abstain), точность
  0.8974, abstain precision 1.000 / recall 0.4286; `noul` ECE **0.1046**, Brier
  0.0894; `confidence` ECE **0.0949**, Brier 0.0760; θ=**0.75**, θ_noul=**0.25**
  (выбор F1 на dev).
- Holdout (n=47: 37 call, 10 abstain): accuracy 0.8723, abstain precision 0.75 /
  recall 0.60; ECE `noul` **0.1042**, `confidence` **0.1144**; латентность HTTP
  p50 736.9 / p95 1003.5 мс. Цель NFR-Q2 ECE ≤0.05 **не достигнута** на новом
  артефакте — зафиксировано без подгонки; isotonic-проверка на n=39 не дала
  ≤0.05 и в политику не внедрялась.
- Политика читает пороги из артефакта только при совпадении `model.sha256` и
  отдаёт `threshold_source: calibrated`, иначе `pending_calibration`.

## Латентность и NFR

```bash
# при поднятом локальном сервисе модели (порт 8793):
python3 scripts/router_latency.py
python3 scripts/router_pin_check.py
```

- `training/results/router_latency.json` — реальные правила (in-process, принудительно
  `mode=rules`) и реальный путь модели через настроенный транспорт (без мок-адаптера);
  фиксируются host/loadavg, статусы, таймауты, p50/p95, бюджеты.
- Новый прод-артефакт `ax199-hard1-s1337` (RTX 4080, HTTP-сервис, loadavg 3.54,
  `scripts/router_latency.py`, 24 промпта): правила p50 **2.83** / p95 **4.658** мс
  (≤50); модель p50 **452.608** / p95 **469.661** мс (≤3000); статусы ok=23,
  abstain=1, unavailable=0; `within_budget=true`.
- Калибровочные замеры по HTTP: dev n=39 p50 479.0 / p95 537.4 мс; holdout n=47
  p50 736.9 / p95 1003.5 мс.
- Модель на CPU: пошаговый декод (`generate_fast`) memory-bound (~0.4–0.5
  с/токен, ~88 с/запрос) — CPU-профиль бюджета 3 с не выполняется; рабочий
  профиль — GPU (RTX 4080 / GB10) с `LD_LIBRARY_PATH` из miniconda nvidia-библиотек.
- Стабильность сервиса (`training/results/router_service_stability.md`, новый
  артефакт, `scripts/router_stress.py`): 100 последовательных HTTP-вызовов,
  0 ошибок; p50 306.4 / p95 316.1 / p99 335.6 мс (max 370.4); клиентский таймаут
  50 мс → `ModelTimeout` за 50.7 мс; политика с timeout_ms=50 →
  `status=unavailable, reason=model_timeout` за 67.4 мс; после таймаута сервис
  отвечает на следующий запрос.
- `docs/spec/nfr.md`: NFR-R1/R2/R5 обновлены; NFR-R6 (ECE) — открытый разрыв,
  CPU-профиль — открытый разрыв.

## E2E с ArchSpine (MCP route_request)

- MCP-сервер профиля `router` поднимается без `--stub-model`/`--model-artifact`
  (модель роутера живёт в `configs/router.yaml` + HTTP-сервисе):
  `PYTHONPATH=packages/mcp-server/src:packages/archspine-router/src python3 -m mcp_server --profile router --repo-root /home/roman/jev-slm --transport stdio`
- `integrations/archspine/mcp_router.json` — фрагмент `mcp.json`
  (`mcpServers.jev-slm`, `python3 -m mcp_server --profile router`).
- Интеграция в **последнюю версию АрхСпайна** (`release/0.8.34`, коммит
  `fa01a64b`, установлена в `/home/roman/.local/bin/spine` и
  `/home/roman/.cargo/bin/spine` — оба `spine` в PATH обновлены 17.12.2026,
  sha256 `beb40df0…`, бэкапы старого бинаря рядом): в 0.8.34+ есть auto-MCP в WebUI/TUI
  (`AgentSession::with_mcp_auto`), поэтому патч `0a5775ea` для 0.8.33/0.8.31
  больше не нужен. В `~/.arch-harness/mcp.json` добавлен `jev-slm`,
  в `~/.config/arch-harness/config.toml` — `[mcp] connect_on_start=true`
  (бэкапы `*.bak-20261217-0334`); `open-design` помечен disabled из-за
  таймаута 60 с.
- Проверено установленным latest `spine`:
  `spine mcp list --offline` видит `jev-slm`;
  `spine mcp call jev-slm__route_request '{"observation":"Проверь ARCHITECTURE-SPINE.md на нарушения","catalog_version":"0.8.31"}'`
  возвращает (17.12, prod hybrid + реальный сервис, ~6.6 с)
  `{"status":"ok","source":"model","match_type":"inferred","tool":{"name":"spine_lint",...}}`
  с provenance (`mode=hybrid`, `transport_mode=remote`, `model_sha256=f600bbb5…`,
  `calibration_id=ax199-hard1-s1337-calib-v1-f600bbb5`, `thresholds_used={0.75,0.25,calibrated}`).
  Браузерный WebUI E2E последней версии (auto-MCP, реальный сервис, stub
  main-LLM): `training/results/router_e2e_archspine_latest.md` (скриншот
  `router_e2e_archspine_latest.png`, сессия
  `router_e2e_archspine_latest_session.jsonl`; в журнале
  `mcp_connected` с `tools:["jev-slm__route_request"]`); старый E2E с патчем —
  `router_e2e_archspine.md`.
- Браузерный `spine ui` (latest, auto-MCP): автотест
  `tests/test_archspine_ui_local_model.py` (Playwright) проверяет UI, ровно один
  вызов `jev-slm__route_request`, `source=model`, `tool=spine_lint`,
  калиброванный `calibration_id`, provenance и фактическое железо инференса из
  `/health` (`hardware.backend/device`, хост/CPU/платформа, nvidia-smi).
  Прогон 17.12.2026: `backend=gpu`, `NVIDIA GeForce RTX 4080 SUPER`,
  `host=roman-B550-GAMING-X-V2`, CPU 12, JAX 0.11.2, VRAM 16376 MiB, драйвер
  560.35.03; ответ инструмента 533.889 мс, событий сессии 28, ошибок страницы 0
  (`training/results/router_ui_local_model_test.md`, `.json`,
  `_session.jsonl`, `.png`). Main-LLM в E2E — stub, MCP-сервер и модель
  настоящие. Для CPU-разработки — `JEV_ALLOW_CPU=1`.

## Два интерпретатора

- Адаптер модели (`archspine_router.model.RouterModel`) требует JAX/ml_dtypes —
  работает только в `/home/roman/venv-axiom-0112cpu-py312` (в системном python —
  NumPy 1.x, `numpy.core.multiarray failed to import`).
- MCP-сервер и политика — системный python; транспорт модели — HTTP
  (`HttpModelClient`, stdlib, loopback-only).
- Тесты: `python3 -m pytest tests/test_router_policy.py tests/test_router_contract.py
  tests/test_router_model_http.py tests/test_router_model_adapter.py
  tests/test_router_rules_golden.py tests/test_archspine_ui_local_model.py -q`;
  slow smoke реального pkl — в venv Axiom. UI-тест требует установленный `spine`,
  Playwright/Chrome и запущенный (или поднимаемый тестом) сервис модели.
