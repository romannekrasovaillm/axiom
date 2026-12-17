# Автотест UI: локальная модель jev-slm в ArchSpine + железо инференса

Дата: 2026-12-17. Тест: `tests/test_archspine_ui_local_model.py`
(Playwright, установленный `/home/roman/.local/bin/spine` — release/0.8.34
`fa01a64b`, sha256 `beb40df0…`, `--version` печатает `spine 0.8.33`).
Запуск:

```bash
JEV_E2E_REPORT=training/results/router_ui_local_model_test.json \
JEV_E2E_SCREENSHOT=training/results/router_ui_local_model_test.png \
  python3 tests/test_archspine_ui_local_model.py
# эквивалентно pytest tests/test_archspine_ui_local_model.py -q -s
```

## Что проверено в браузере

Стенд: `spine ui` с `[mcp] connect_on_start=true` и `servers_file` только с
`jev-slm`; main-LLM — детерминированный stub
`integrations/archspine/e2e_llm_stub.py` (НЕ модель jev-slm; MCP-сервер
`jev-slm` и HTTP-сервис модели на `127.0.0.1:8793` настоящие, `router.mode:
hybrid`). Браузер открыл URL с токеном, ввёл в «Задача архитектору»:
«Проверь ARCHITECTURE-SPINE.md на нарушения», нажал отправку.

- `mcp_connected`: сервер `jev-slm`, инструменты `["jev-slm__route_request"]`;
- вызовов `jev-slm__route_request`: **1** (без дублирования);
- результат инструмента: `status=ok`, `source=model`, `match_type=inferred`,
  `tool={"name":"spine_lint","arguments":{"path":"ARCHITECTURE-SPINE.md"}}`,
  `calibration_id=ax199-hard1-s1337-calib-v1-f600bbb5`,
  `thresholds_used={"source":"calibrated","theta":0.75,"theta_noul":0.25}`;
- provenance: `transport_mode=remote`, `model_id=ax199-hard1-s1337`,
  `model_sha256=f600bbb5***` (АрхСпайн маскирует sha в журнале),
  `axiom_commit=c4e5cad8`, `latency_ms=533.889`;
- ошибок страницы (`pageerror`): **0**; событий в журнале сессии: 28;
- UI показывает «Собрал факты» и ответ с `spine_lint` /
  `calibration_id` (`router_ui_local_model_test.png`).

## Железо инференса (из `GET /health`)

`health` сервиса модели на момент прогона: `status=ok`, `loaded=true`,
`load_error=null`, `model_sha256=f600bbb5afde01c89556a6d60903941d74e05b64b1a2660f288bc8128d895a86`,
`axiom_commit=c4e5cad8`. Поле `hardware`:

```json
{
  "active": true,
  "backend": "gpu",
  "device": "NVIDIA GeForce RTX 4080 SUPER",
  "devices": [
    {"id": 0, "platform": "gpu", "device_kind": "NVIDIA GeForce RTX 4080 SUPER"}
  ],
  "jax_version": "0.11.2",
  "host": "roman-B550-GAMING-X-V2",
  "platform": "Linux-6.8.0-149-generic-x86_64-with-glibc2.39",
  "machine": "x86_64",
  "cpu_count": 12,
  "python_version": "3.12.3",
  "nvidia_smi": [
    {
      "name": "NVIDIA GeForce RTX 4080 SUPER",
      "memory_total": "16376 MiB",
      "driver_version": "560.35.03"
    }
  ]
}
```

Сводка: `backend=gpu device=NVIDIA GeForce RTX 4080 SUPER
host=roman-B550-GAMING-X-V2 cpu=12 jax=0.11.2 vram=16376 MiB
driver=560.35.03`. Тест по умолчанию требует `backend=gpu` (прод-профиль
AS-4); для CPU-разработки — `JEV_ALLOW_CPU=1`. `RouterModel.hardware()` не
импортирует JAX до `load()`; до загрузки возвращает `active=false`,
`backend=null`, но паспорт хоста.

## Evidence

- `training/results/router_ui_local_model_test.json` — отчёт теста;
- `training/results/router_ui_local_model_test_session.jsonl` — журнал сессии
  ArchSpine (28 событий, `mcp_connected`, assistant с 1 tool_call, tool-результат);
- `training/results/router_ui_local_model_test.png` — скриншот UI;
- `training/results/router_e2e_archspine_latest.*` — предыдущий ручной E2E
  (548 мс; на момент того прогона `/health` ещё не отдавал `hardware`).

## Ограничения

Main-LLM в браузерном E2E — локальный stub; проверяемый компонент
(`jev-slm__route_request` + MCP-сервер + HTTP-сервис + модель) настоящий.
Бинарь `spine` обновлён в обоих местах PATH (`~/.local/bin/spine` и
`~/.cargo/bin/spine`), старые копии сохранены с суффиксом
`spine.bak-20261217-pre-latest`; уже запущенные процессы `spine` подхватят
новый бинарь только после перезапуска.
