# H8 — host-health гейт перед прогоном на GB10 (находка из двух падений 24.11)

- Повод: два жёстких отказа GB10 под прогоном (12:27:38 и 13:11:04 — в журнале загрузки **нет** `systemd-shutdown`, то есть это не штатная перезагрузка), третья загрузка 13:37:21–13:37:46 — штатная (2 записи shutdown). Ни одно правило кейса этого не видело: `pretrain_run` проверял только «чужие compute-процессы» (AD-7/C-040), но не здоровье узла.
- Границы записи: `tools/check_host_health.py`, `tools/host_health_report.py`, `tools/tests/test_check_host_health.py`, `tools/tests/test_host_health_report.py`
- Запрещено: менять `pretrain_run.py`, схему прогона, `.locks`-механику; сеть не использовать

## 1. Отчёт host-health (схема `axiom-host-health/1`)

Пишется **на узле** коллектором `tools/host_health_report.py` в `evidence/host-health/<run-ref>.json` и коммитится до запуска:

```json
{
  "schema": "axiom-host-health/1",
  "generated_at": "2026-11-24T13:55:00+03:00",
  "host": "spark-44c3",
  "run_ref": "axiom-slice-s1",
  "boots": [{"index": -2, "start": "2026-11-24T13:00:00-03:00",
             "end": "2026-11-24T13:11:04-03:00", "clean_shutdown": false}],
  "current_uptime_min": 12,
  "mem_available_gib": 86,
  "mem_cap_gib": 40,
  "aer_correctable_delta": 0,
  "xid_count": 0,
  "thermal_ok": true,
  "mem_guardian_mode": "normal"
}
```

Коллектор: `journalctl --list-boots` (индекс/начало/конец), для каждой загрузки — наличие `systemd-shutdown` в `journalctl -b <idx>`; `/proc/meminfo`; `dmesg`/`journalctl -k` на `Xid|NVRM.*error|MCE|thermal.*critical|Out of memory`; `~/experiments/mem_guardian.log` (последняя строка `OK` → normal); AER-correctable — опционально (`--aer-count` или 0 при отсутствии доступа). Нет `journalctl`/не Linux — отказ с кодом 2, не «пустой отчёт».

## 2. Валидатор `tools/check_host_health.py`

CLI: `--dir evidence/host-health` (по умолчанию), `--max-age-hours 24`, `--headroom-gib 10`, `--selftest`, `--quiet`, `--json`.

Проверки (классы находок):

| класс | условие |
|---|---|
| `host-health-missing` | каталог пуст / нет ни одного отчёта |
| `host-health-unverifiable` | схема/поля/даты не читаются, `generated_at` в будущем |
| `host-health-stale` | отчёт старше `--max-age-hours` |
| `host-hard-reset` | любая загрузка в окне с `clean_shutdown=false` (жёсткий отказ) |
| `host-short-boot` | загрузка короче 5 минут |
| `host-xid` | `xid_count > 0` |
| `host-thermal` | `thermal_ok != true` |
| `host-memory` | `mem_available_gib < mem_cap_gib + headroom` |
| `host-guardian-degraded` | `mem_guardian_mode != "normal"` |
| `host-aer-growth` | `aer_correctable_delta > 0` |

Договор: 0 — PASS, 1 — FAIL, 2 — ошибка входа. `--selftest` — не меньше 8 мутантов, печатает `killed/total` (формат читает `tools/properties/mutate.py`).

## 3. Тесты

`tools/tests/test_check_host_health.py` — здоровый отчёт PASS; каждый мутант краснеет; пустой каталог, стale, будущая дата, битая схема, короткая загрузка, hard reset, Xid, память, guardian, AER.

`tools/tests/test_host_health_report.py` — парсеры на текстовых фикстурах: `journalctl --list-boots` → boots; наличие `systemd-shutdown` → `clean_shutdown`; `MemAvailable` → GiB; dmesg-строки → Xid/thermal/OOM; лог guardian → mode. Никаких вызовов journalctl из тестов.

## 4. Приёмка

```bash
python3 -m pytest tools/tests/test_check_host_health.py tools/tests/test_host_health_report.py -q
python3 tools/check_host_health.py --selftest        # ≥8/8
python3 tools/check_host_health.py --dir evidence/host-health --quiet
```

Финальный git-коммит обязателен.
