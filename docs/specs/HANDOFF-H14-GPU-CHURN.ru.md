# H14 — один GPU-прогон на загрузку (host-gpu-churn)

- Повод: анализ Reviewer (`.arch-review/GB10-CRASH-ANALYSIS.md`, d54de2d3): падения коррелируют с числом GPU-прогонов в загрузке, а не с флагами. Первый прогон после загрузки выжил 4/4, второй-третий — 1/4. Гипотеза: деградация драйверных memdesc-дескрипторов от повторных init/teardown.
- Правило: **один GPU-прогон на загрузку**; перед каждым длинным прогоном — reboot; после прогона GPU в этой загрузке не запускать.
- Границы записи: `tools/host_health_report.py`, `tools/check_host_health.py`, `tools/tests/test_host_health_report.py`, `tools/tests/test_check_host_health.py`

## 1. Отчёт host-health

Добавить поля:

```json
"boot_started_at": "2026-11-24T23:00:51-03:00",
"gpu_runs_since_boot": 0,
"gpu_touched_since_boot": false
```

`boot_started_at` — из последней загрузки (`journalctl --list-boots`, последняя строка). `gpu_runs_since_boot` — число каталогов в `--runs-dir` (по умолчанию `~/gb10-shared/runs`), у которых `journal.json` читается, `backend.platform == "gpu"` и `started_at >= boot_started_at`. `gpu_touched_since_boot = gpu_runs_since_boot > 0`. Отсутствие journal у старых каталогов не считается прогоном.

## 2. Валидатор

Новый класс `host-gpu-churn`: если `gpu_runs_since_boot > 0` — FAIL с указанием числа и правила «reboot перед длинным прогоном». 0 — PASS. Если поле отсутствует — `host-health-unverifiable` (fail-closed).

Мутанты selftest (≥2 новых): 0 прогонов → PASS; 1 прогон → host-gpu-churn; `boot_started_at` сброшен (прогоны до него) → PASS.

## 3. Тесты

- отчёт с `gpu_runs_since_boot=0` → PASS;
- отчёт с `=1` → `host-gpu-churn`;
- отсутствие поля → `host-health-unverifiable`;
- коллектор: фикстура runs-dir с journal до/после boot_started_at → считает только после;
- старые прогоны без journal игнорируются.

## 4. Приёмка

```bash
python3 -m pytest tools/tests/test_host_health_report.py tools/tests/test_check_host_health.py -q
python3 tools/check_host_health.py --selftest    # ≥17/17
```

Финальный git-коммит обязателен.
