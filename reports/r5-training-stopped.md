# Обучение остановлено до утра

- Фактическая остановка: **2026-12-20 15:58:59 -03:00** (18:58:59 UTC), `spark-44c3`.
- **До утра** обучение и R5-автозапуски не возобновляются; расписание автоматического включения не создавалось.
- `looped-unit.service`: `inactive`, `disabled`.
- `looped-watchdog.service`: `inactive`, `disabled`.
- `axiom-r5-watchdog.service`: `inactive`, `not-found` — временный unit после stop исчез, поэтому не перезапустится.
- `looped-resume.timer`: был `active/enabled`, теперь **`inactive/disabled`**; `looped-resume.service`: `inactive` (`static`, сам по расписанию больше не вызывается).
- Локальные R5 preflight/generation/parity-процессы: **0**. Удалённые training/watchdog-процессы: **0**.
- GPU после остановки: **0%**, 18.68 W. Остался только нетренировочный голосовой процесс PID 2387 с 1158 MiB.

## Последний целый checkpoint

`spark-44c3:/home/roman/gb10-shared/runs/pretrain-199m-domain-48k-looped/checkpoints/step-00001840`

- cursor: шаг **1840**, `tokens_total=482344960`.
- `meta.json`, `params/commit_success.txt`, `opt_state/commit_success.txt` присутствуют.
- params tree hash prefix: `12aa8c2c`; optimizer hash prefix: `fc3877e4`.
- Полный CPU restore/forward/gradient parity этого checkpoint ранее завершился PASS; после остановки никаких вычислений над ним не выполнялось.
- Шага 1900 не было, R5-обучение не запускалось.

## Продолжение утром

Вручную, когда тишина больше не нужна:

```bash
ssh spark-44c3 'systemctl --user enable --now looped-unit.service looped-watchdog.service'
```

R5-watchdog этой командой не включается. Его запуск оставить отдельным решением после завершения проверки исправленного пакета; прежний watchdog содержал описанные P0-дефекты.

Проверка тишины: `bash reports/r5-quiet-verify.sh`.
