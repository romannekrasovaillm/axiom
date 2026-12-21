# Возобновление looped-ноги рецепта nGPT/looped на spark-44c3 (2026-12-21)

Статус: `generated_fact` о факте возобновления; срез — 2026-12-21 ~05:40 UTC (08:40 local).

## Что было до возобновления

- 2026-12-20 15:58:59 −03 нода остановлена штатно: `looped-unit.service` и `looped-watchdog.service` остановлены и disabled (`reports/r5-training-stopped.md`); STOP-файл в run-dir удалён, хост перезагружен (uptime 23:39 на момент проверки).
- `axiom-r5-watchdog.service` (transient) после остановки не существует и НЕ включался — по решению владельца из `reports/r5-training-stopped.md` (P0-дефекты пакета R5).

## Что сделано

- `systemctl --user enable --now looped-unit.service looped-watchdog.service` на spark-44c3.
- `looped-unit.service`: `active (running)`, `enabled`; PID 220944, JAX `compile/restore_from_path` от checkpoint `step-00001840`, дальше шаги.
- `looped-watchdog.service`: `active (running)`, `enabled`.
- `axiom-r5-watchdog.service`: `inactive (dead)` — не включался.
- `heartbeat.json`: `status: running`, `phase: step`, `step 1841…1847` с 04:37Z по 05:36Z; `step_seconds ≈ 428 с` (как до остановки), `tokens_seen` растёт.
- `metrics.jsonl`: 120 → 127 строк; шаг 1841 (re-run после resume с 1840) … 1847; loss 2.8788 на 1847 (до остановки 2.9196 на 1847 — совпадает в пределах шума пересчёта шагов 1841–1847).

## Семантика resume

Checkpoint был на steps-00001840, поэтому после `--resume` прогон пересчитывает шаги 1841…1847 (они уже были посчитаны до остановки, но не чекпоинтились) и продолжает до `LEG_STEPS` (стартовый шаг 1730 + 765 = 2495). Это штатное поведение `pretrain_run.py --resume`.

## Что дальше (не сделано этим ходом)

- Возобновление R5-ноги (watchdog 1900 → R5) — отдельное решение владельца после проверки исправленного пакета R5 (P0-дефекты в `reports/r5-training-status.md`).
- Пункт «что забыли усилить и взять из PROMPT_Looped_Axiom_Recall_AttnRes_R5_GB10.md и Dory1.0» разобран отдельно в ответе; постоянного артефакта пока нет.
