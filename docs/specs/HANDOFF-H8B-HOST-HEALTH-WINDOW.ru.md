# H8b — окно и семантика host-health (после первого живого отчёта)

- Повод: первый живой отчёт `evidence/host-health/axiom-slice-20261124.json` показал две ошибки валидатора:
  1) в находки попадает загрузка **-3**, начавшаяся 22.11 (за пределами окна `--max-age-hours`), — правило краснело бы вечно;
  2) `host-short-boot` срабатывает на **штатную** короткую загрузку (`clean_shutdown=true`, 25 с) — это шум, а не дефект.
- Границы записи: `tools/check_host_health.py`, `tools/tests/test_check_host_health.py`
- Запрещено: менять схему отчёта, `host_health_report.py`, пороги классов кроме описанных

## Изменения

1. Окно: `host-hard-reset` и `host-short-boot` рассматривают только загрузки, чей `end` не старше `generated_at - max_age_hours`. Загрузки вне окна — не находка (и не PASS-подтверждение: они просто не участвуют).
2. `host-short-boot`: находка только если `clean_shutdown == false` **и** длительность < 5 мин. Штатная перезагрузка любой длительности — не находка.
3. `--selftest`: сохранить ≥13 мутантов; добавить мутанта «короткая загрузка с clean_shutdown=true → PASS» и «старая аварийная загрузка вне окна → PASS».
4. Тесты: старый hard reset вне окна не краснеет; короткая чистая загрузка не краснеет; короткая грязная — краснеет; существующие 62 теста не ломаются.

## Приёмка

```bash
python3 -m pytest tools/tests/test_check_host_health.py tools/tests/test_host_health_report.py -q
python3 tools/check_host_health.py --selftest          # ≥13/13
python3 tools/check_host_health.py --dir evidence/host-health --quiet
```

На текущем отчёте ожидается: две находки `host-hard-reset` (12:27:38 и 13:11:04), `host-short-boot` — нет. Финальный git-коммит обязателен.
