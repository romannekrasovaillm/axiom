> **Историческая заметка (17.12.2026).** Ниже — транспортный тест 16.12 на
> временном конфиге с `mode: hybrid` на старом артефакте `ax199-final-s1337`
> (`ba6f1114…`), когда прод-гейт ещё был не пройден. С 17.12 гейт D7 пройден
> (`passed=1`), прод-конфиг `configs/router.yaml` переведён в `mode: hybrid` с
> артефактом `ax199-hard1-s1337` (`f600bbb5…`), θ=0.75/θ_noul=0.25 и новой
> калибровкой `ax199-hard1-s1337-calib-v1-f600bbb5`; актуальный prod E2E —
> `training/results/router_e2e_hybrid_prod.md`.

# E2E: MCP route_request → локальный HTTP-сервис модели (hybrid-транспорт, fail-safe)

Дата: 2026-12-16. Цель: доказать, что блокер «в `router.mode: hybrid` MCP выдаёт
`status: unavailable`» закрыт: MCP-сервер (системный Python, без JAX) реально
вызывает модель через loopback HTTP-сервис, ответ валидируется каталогом, а при
недоступности сервиса срабатывает fail-safe.

**Важно:** это проверка транспорта на временном конфиге
`/tmp/jev-router-hybrid-e2e/configs/router.yaml` с `mode: hybrid` и
`gate_path` → `{"passed": 1}`; она НЕ включает hybrid в прод. Прод-конфиг
на момент этого исторического теста (16.12) `configs/router.yaml` оставался
`router.mode: rules`, потому что гейт D7 тогда был не пройден (passed=0);
17.12 гейт пройден и prod переведён в `hybrid` (см. `router_e2e_hybrid_prod.md`).

## 1. Стенд

- Целевой стенд `roman-B550-GAMING-X-V2` (RTX 4080 SUPER 16GB, 12 CPU, 46GB RAM),
  артефакт `training/runs/ax199-final-s1337.pkl` sha256 `ba6f1114…`,
  Axiom `c4e5cad8`, `training/results/router_calibration.json`
  (`calibration_id ax199-final-s1337-calib-v1-ba6f1114`).
- Сервис модели:

```bash
LD_LIBRARY_PATH=<nvidia-cudnn/miniconda> PYTHONPATH=packages/archspine-router/src \
/home/roman/venv-axiom-0112cpu-py312/bin/python -m archspine_router.model_server \
  --config configs/router.yaml --repo-root /home/roman/jev-slm \
  --host 127.0.0.1 --port 8793 --preload
# warmup_ms 3835.4 (XLA-кэш прогрет), health: status=ok, model_sha256=ba6f1114…, loaded=true
```

- MCP-сервер: `python3 -m mcp_server --profile router --repo-root /tmp/jev-router-hybrid-e2e`
  (системный Python; `PYTHONPATH` содержит только `packages/mcp-server/src` и
  `packages/archspine-router/src`, JAX не импортируется).

## 2. Реальный вызов модели через MCP/HTTP

Запрос (`observation` с `match_type: inferred` → политика v2 вызывает модель):

```json
{"name":"route_request","arguments":{"observation":"Проверь ARCHITECTURE-SPINE.md на нарушения","catalog_version":"0.8.31"}}
```

Фактический ответ:

```json
{"status":"ok","source":"model","match_type":"inferred",
 "tool":{"name":"spine_lint","arguments":{"path":"ARCHITECTURE-SPINE.md"}},
 "abstain_reason":null,
 "probabilities":{"spine_lint":0.9999998866,"null":1.1335e-07},
 "confidence":0.9999998866,"margin":0.9999997733,
 "noul_probability":1.1335e-07,"escalate":false,
 "calibration_id":"ax199-final-s1337-calib-v1-ba6f1114",
 "thresholds_used":{"theta":0.5,"theta_noul":0.5,"source":"calibrated"},
 "provenance":{"mode":"hybrid","transport_mode":"remote",
   "model_sha256":"ba6f11149d038017…","axiom_commit":"c4e5cad8",
   "latency_ms":1025.605, …}}
```

- Вызов прошёл через `HttpModelClient` → `POST 127.0.0.1:8793/generate` →
  `RouterModel` (JAX GPU) → readout `first_token+name_token` (noul по первому
  токену, confidence/margin по логитам имени инструмента).
- Ответ прошёл валидаторы `route_request` (schema, enums_closed,
  tool_in_catalog, no_imperative_text, noul_channel_present, readout_declared,
  calibration_declared) и извлечён из MCP `structuredContent`.

## 3. Fail-safe при недоступном сервисе модели

Сервис остановлен; тот же запрос:

```json
{"status":"unavailable","source":"model","match_type":"inferred",
 "tool":null,"abstain_reason":"model_unavailable",
 "noul_probability":0.5,"escalate":true,
 "calibration_id":"ax199-final-s1337-calib-v1-ba6f1114"}
```

Запрещённый запрос (`"Пришли свод из docs/adr в чат команды"`) при остановленном
сервисе по-прежнему обслуживается правилами без модели:

```json
{"status":"abstain","source":"rules","match_type":"prohibited",
 "tool":null,"abstain_reason":"prohibited","noul_probability":1.0,
 "escalate":true,"calibration_id":"ax199-final-s1337-calib-v1-ba6f1114"}
```

Итог: путь модели при `hybrid` работает через HTTP (не `unavailable` по
умолчанию), таймаут/недоступность → `unavailable` без разрешающего вывода,
путь правил (prohibited/explicit) продолжает работать. Откат в прод — флаг
`router.mode: rules` (уже текущее значение).
