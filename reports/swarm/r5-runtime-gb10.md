# Axiom R5 / Looped / Recall / AttnRes — фактический runtime на DGX Spark

**Режим:** read-only; процессы, юниты, файлы и чекпойнты не изменялись, обучение не запускалось и не останавливалось.
**Хост:** `spark-44c3` (`10.55.0.2`, hostname подтверждён), пользователь `roman`.
**Окно наблюдения:** 2026-12-20 13:57:49–13:59:43 -03:00 = 16:57:49–16:59:43 UTC.
**Главный факт:** R5 ещё **не обучается**. Активен watchdog R5, который ждёт `keep/step-00001900`; GPU занят продолжающейся Looped-ногой на шаге 1830.

Сокращения путей ниже:
- `R5=/home/roman/gb10-shared/runs/axiom-looped-r5`
- `LEG=/home/roman/gb10-shared/runs/pretrain-199m-domain-48k-looped`

## Timestamp / processes / GPU

На 2026-12-20T13:57:57-03:00 (`systemctl --user show`, `ps`):
- `axiom-r5-watchdog.service`: active/running, **PID 98001**, с 11:36:38 -03; `/usr/bin/bash /home/roman/gb10-shared/runs/axiom-looped-r5/watch_r5.sh`; transient unit `/run/user/1000/systemd/transient/axiom-r5-watchdog.service`.
- `looped-unit.service`: active/running, **PID 2390**, с 02:00:40 -03; `/home/roman/venv-axiom-0112/bin/python tools/pretrain_run.py ... --total-steps 2495 --resume --out /home/roman/gb10-shared/runs/pretrain-199m-domain-48k-looped`.
- `looped-watchdog.service`: active/running, **PID 2383**, с 02:00:40 -03; `/home/roman/axiom-looped/tools/looped_watchdog.sh`.
- Отдельного R5 train/PID нет. `tmux list-sessions`/`list-panes`: `/tmp/tmux-1000/default (No such file or directory)` — tmux-запусков нет.

`nvidia-smi` 2026-12-20T13:58:00-03:00: NVIDIA GB10, driver 580.173.02, CUDA 13.0; **GPU 96%, 88 °C, 55.09 W**. Compute apps: **PID 2390 = 8783 MiB**, postоронний voice PID 2387 = 1158 MiB. Это подтверждает активную Looped-нагрузку, не R5.

## Training runtime

### R5
- Run/control dir: `/home/roman/gb10-shared/runs/axiom-looped-r5`. План: ждать Looped до 1900, затем остановить ногу и запустить профили A/B и train A/B/A+ (`R5/PLAN:3-10`; `R5/watch_r5.sh:12-20,34-45`).
- Watchdog ждёт именно `/home/roman/gb10-shared/runs/pretrain-199m-domain-48k-looped/keep/step-00001900`, опрос 600 с (`R5/watch_r5.sh:11-16`). `R5/watcher.log:1` содержит только старт 2026-12-20T14:36:38Z; `DONE`, `FAIL`, `EVAL_FAIL` отсутствуют.
- Будущий output `/home/roman/axiom-r5/runs/axiom-looped-r5` отсутствует; symlink к нему будет создан только после остановки ноги (`R5/watch_r5.sh:20-22`). Поэтому R5 step/loss/speed/ETA и R5-checkpoint пока **отсутствуют**, а не равны нулю.
- Конфиг B действительно содержит Recall/AttnRes: `/home/roman/axiom-r5/net/config-r5-B-mix.json:114-125` — смесь loops, `inference_loops=2`, `recall_alpha=0.5`, `cross_loop_attnres=true`; контроль A: `/home/roman/axiom-r5/net/config-r5-A-k1.json:114-123` — k=1, `recall_alpha=0.0`, `cross_loop_attnres=false`.

### Активная Looped-нога (не R5)
- Run dir: `/home/roman/gb10-shared/runs/pretrain-199m-domain-48k-looped`.
- `LEG/journal.json:10-22`: `status=running`, run_ref `pretrain-199m-domain-48k-looped`, started `2026-12-20T05:00:42.520892+00:00`, пути metrics/checkpoints внутри LEG.
- Свежий `LEG/heartbeat.json:1`: **PID 2390, phase=step, step=1830, status=running, ts=2026-12-20T16:59:13.025682+00:00**; mtime 13:59:13 -03.
- Последняя завершённая метрика `LEG/metrics.jsonl:103`: **step 1830, loss 2.9942712784, lr 0.00020254372794, 429.3809 s/step, 610.5162 tok/s**, tokens_seen 479723520.
- Расчёт по последним 10 записям (`metrics.jsonl:94-103`, `jq`): **430.7628 s/step, 608.6140 tok/s**. При сохранении темпа ETA появления шага 1900 ≈ **2026-12-20T22:21:32-03:00** (2026-12-21T01:21:32Z); обнаружение watchdog добавляет до 10 минут, затем stop/sleep по `watch_r5.sh:12-20`. Это ETA триггера, не длительность R5.
- Последний watchdog-sample `LEG/watchdog.log:72`: step 1829, loss 2.9177, **ema20=2.9526**, base10=2.9847, cpt_ref=2.9185, loops20=[1,2,3,4], 609.93 tok/s.

## Checkpoints / errors

**Последний завершённый checkpoint Looped:** `/home/roman/gb10-shared/runs/pretrain-199m-domain-48k-looped/checkpoints/step-00001830` (mtime 2026-12-20T13:55:49-03:00).
- `LEG/checkpoints/cursor.json:2-9`: step=1830, path=`step-00001830`, tokens_total=479723520.
- `.../step-00001830/meta.json:2-7`: step=1830, Orbax, bf16/kahan.
- `.../step-00001830/params/commit_success.txt:1` и `.../opt_state/commit_success.txt:1`: оба commit successful. Это доказательство завершённой записи; restore-тест не выполнялся по read-only условию.
- На диске сейчас step-00001810/1820/1830. `LEG/keep` ещё отсутствует — это ожидаемо до 1900: `/home/roman/axiom-looped/tools/looped_watchdog.sh:71` копирует в keep только 1900/2100/2300.

**R5 checkpoints:** новых нет. Назначенная исходная точка R5 — `/home/roman/gb10-shared/checkpoints/axiom-40m/step-00001221` (`R5/watch_r5.sh:8`); её `meta.json:2-7` и оба `commit_success.txt:1` подтверждают завершённый Orbax checkpoint, но это **base**, не результат R5.

**Ошибки/предупреждения:**
- Текущих R5 FAIL/Traceback не найдено: `R5/watcher.log:1` только ожидание; маркеров ошибок нет. `journalctl --user -u axiom-r5-watchdog` содержит только Started 11:36:38.
- В текущем journal Looped с 02:00 фильтр error/fail/traceback/exception/OOM не дал фатальных записей. В append-log есть **исторические** отказы до текущего запуска: `LEG/pretrain.log:3,6,9,12,53` (host-health, отсутствующий conftest, GPU-churn). Текущий running подтверждён свежим heartbeat после reboot/resume (`LEG/resume.log:1`).
- Текущие предупреждения: непинned XLA determinism (`LEG/pretrain.log:56,66`), Orbax sharding restore (`:59,69`), donated buffers (`:61-63,71-73`). Ранние `ema20=nan` в `LEG/watchdog.log:1-6` относятся к прогреву; последний ema20 конечный (`:72`).

## Prompt file

`PROMPT_Looped_Axiom_Recall_AttnRes_R5_GB10.md` **не найден** в exact root/Desktop/Documents/Downloads и в существующих проверенных деревьях `/home/roman/{axiom-looped,axiom-r5,axiom-rc,axiom-mirror,archspine-axiom-test,jev-slm,axiom,archspine-src,archspine-target,arch-ml-src,docs_backup,claude_backup}` и `/home/roman/gb10-shared/{runs,checkpoints}`. `locate` недоступен; это не exhaustive-проверка каждой ФС хоста. Фактические аналоги задания на хосте: `/home/roman/gb10-shared/runs/axiom-looped-r5/PLAN:1-13`, `reproduce.sh:1-30`, `watch_r5.sh:1-47`.

**Рекомендация:** не запускать вторую нагрузку; следующий контроль — после появления `LEG/keep/step-00001900`, затем проверить, что watchdog корректно остановил Looped и создал R5 output/первый metrics. Автоматический R5 watchdog уже настроен на это.
