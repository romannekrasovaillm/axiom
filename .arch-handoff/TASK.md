# Задача для кодового харнесса

Создать операционный скрипт ops/diag-45500.sh — диагностика сдвига loss на шаге 45 500 (ADR-060, поправка 2026-11-14).

НАЗНАЧЕНИЕ. Скрипт запускается вручную/через cron на стенде GB10 за ~18 ч до шага 45 500 и работает как сторож-триггер: дожидается шага, штатно останавливает обучение, делает forward-only оценку чекпоинта на двух фиксированных регионах потока W, пишет отчёт и ГАРАНТИРОВАННО поднимает обучение обратно.

ТОЧНЫЕ КОНСТАНТЫ (не менять):
- RUN=/home/roman/gb10-shared/runs/axiom-long-pretrain-20261023/long-jax2-ab14050
- ORCH=/home/roman/axiom-run/overnight/long_jax2_ab_full.sh
- DIAG=/home/roman/axiom-run/diag-45500
- REPO=/home/roman/axiom; PY=/home/roman/venv-axiom-0112/bin/python
- EVAL=$REPO/tools/eval_checkpoint.py
- DOMAIN=/home/roman/gb10-shared/runs/axiom-demo-20261022/domain_eval_v3_clean_ids.npy
- PRE=$DIAG/pre.bin (4 194 304 байта), POST=$DIAG/post.bin (4 194 304 байта) — уже существуют, скрипт их только проверяет.
- TARGET_STEP=45500
- PRE_THRESHOLD=4.365

АЛГОРИТМ:
1. set -uo pipefail (не -e: ошибки обрабатываются явно), весь вывод в $DIAG/driver.log через exec >>.
2. Режим --dry-run: печатать планируемые действия и выйти 0, ничего не трогая.
3. Ждать, пока step из $RUN/pretrain/pinned/cursor.json >= TARGET_STEP (опрос 120 с; JSON читать питоном, при ошибке считать 0). Логировать каждые ~10 опросов.
4. Создать STOP-файл $RUN/pretrain/STOP. Ждать до 30 мин, пока исчезнут процессы, матчащие "tools/pretrain_run.py" и "long_jax2_ab_full.sh" (pgrep -f, исключая сам скрипт/pgrep). Если через 30 мин живы — ERROR, ПЕРЕЙТИ к шагу 8 (перезапуск), exit 2.
5. Найти чекпоинт: в $RUN/pretrain/pinned каталоги step-*, выбрать наименьший с номером >= TARGET_STEP; проверить наличие params/. Если нет — ERROR, шаг 8, exit 3.
6. Сделать страховочную копию хардлинками: cp -al "$CKPT" /home/roman/gb10-shared/diag-ckpts/step-<номер> (если каталога ещё нет).
7. Две оценки (последовательно, каждая с таймаутом 1800 с):
   env XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 \
     $PY $EVAL --ckpt step$N=$CKPT --domain-ids $DOMAIN --w-shard $PRE \
     --seq 2048 --max-tokens 1048576 --chunk-size 32 --out $DIAG/pre.json
   и то же с $POST --out $DIAG/post.json.
   Затем вычислить решение: взять loss источника w_holdout из pre.json и post.json (схема axiom-eval-checkpoint/1: entries[].w_holdout.loss). Если pre_loss <= 4.365 — verdict "no_global_degradation"; иначе "degradation_suspect". Записать $DIAG/summary.json: {ckpt, pre_loss, post_loss, delta, verdict, threshold, ts}. Ошибку парсинга/отсутствие файла логировать как verdict "inconclusive", не падать.
8. ГАРАНТИРОВАННЫЙ перезапуск: trap на EXIT/INT/TERM — удалить STOP-файл; если процессы обучения не найдены, запустить: cd /home/roman/axiom && setsid nohup env XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.96 JAX_COMPILATION_CACHE_DIR=/home/roman/.cache/jax_cc_0112 TF_GPU_ALLOCATOR=cuda_malloc_async AXIOM_KDA_SOLVE=jax AXIOM_MLA_DENSE_FLASH=0 AXIOM_KDA_CC_IMPL=jax AXIOM_GRAD_CKPT_POLICY=per_layer_block AXIOM_MASTER_DTYPE=bf16 AXIOM_MASTER_COMP=kahan AXIOM_MLA_BWD_BF16=1 AXIOM_CE_BF16=1 AXIOM_COMPUTE_DTYPE=bf16 AXIOM_MLA_PERSIST=1 AXIOM_MTP_KDA_IMPL=campaign AXIOM_GEMM_FP8=1 AXIOM_MOE_BWD=fused XLA_FLAGS=--xla_gpu_autotune_level=1 bash "$ORCH" >> $DIAG/restart.log 2>&1 &. Проверить через 60 с, что процесс появился, и залогировать.
9. Никаких rm -rf, никаких git-операций, никаких изменений в $REPO.

КРИТЕРИИ ПРИЁМКИ:
- bash -n проходит; shellcheck -S warning без ошибок, если shellcheck доступен.
- ./ops/diag-45500.sh --dry-run печатает план и не создаёт/не удаляет ни одного файла.
- grep: нет "rm -rf", нет "git " (кроме комментариев), нет безусловного exit до перезапуска.
- В скрипте есть trap на EXIT, INT, TERM с перезапуском.
- Пути и константы совпадают с ТЗ.
Добавить модульный тест tools/tests/test_diag_45500.py: проверка синтаксиса, наличия trap, отсутствия rm -rf, корректного парсинга summary при фикстурах pre/post (функция должна быть вынесена так, чтобы её можно было импортировать, либо тест проверяет скрипт текстово + запускает --dry-run в temp-каталоге).

## Границы (scope)

Машинный контракт границ — `MANIFEST.json.scope` (хэш `scope_hash`); изменение вне границ ловится гейтом, а не обсуждается постфактум.

- **Можно писать:** `ops/**`, `tools/tests/test_diag_45500.py`
- **Нельзя писать (сильнее allow):** `net/**`, `tools/pretrain_run.py`, `docs/**`, `model/`, `ARCHITECTURE-SPINE.md`, `CONSTRAINTS.yaml`
- **Можно запускать:** `ops/**`, `python3`, `bash`, `git status`, `git diff`
- **Сеть:** сети нет (детерминированный узел)

## План отката

Откат: `git reset --hard 4664d981` (baseline — последний коммит до работы исполнителя; вся его работа приходит одним коммитом поверх).
Сигналы отката: провал fitness-гейта (`arch-ml control check`), непустой `conflicts_with_prior_decisions`, статус `blocked`.
Владелец решения об откате — solution-архитектор; исполнитель откат не выполняет и не маскирует проблему обходным редизайном.
Обратимость: полная — единая точка изменений, коммит исполнителя.

## Финализация (обязательно)

Результат забирается из git, поэтому перед финальным ответом зафиксируй работу коммитом:

```bash
git add -A -- . ':!.arch-handoff'
git commit -m "<кратко: что реализовано>"
git status --short   # пусто, кроме .arch-handoff/
```

- Коммитится код и тесты; служебный каталог `.arch-handoff/` в коммит не входит.
- Работа без коммита считается невыполненной: оркестратор увидит её только через git log.

### Самопроверка через MCP (маршрут Standard/Critical — обязательна)

Перед финальным коммитом вызови через MCP-сервер `arch-spine` (подключён per-run, `.arch-handoff/mcp.json`) ровно эти проверки и добейся `passed=true`:

- `fitness_check` — `{"repo": "<корень прогона>"}`;
- `scope_check` — `{"repo": "<корень прогона>"}`.

Их вызовы пишутся в MCP-журнал прогона (`.arch-handoff/mcp-journal.jsonl`) — это evidence «исполнитель проверял себя». Отсутствие записей = непроверенное, а не проверенное: на приёмке такой прогон не засчитывается (INCOMPLETE). `handoff_status` показывает обязательные проверки маршрута, `contract_validate` — пройдёт ли контракт результата.

## Контракт результата

Финальный ответ обязан завершаться JSON-объектом (после него — ни символа); тот же JSON запиши файлом `.arch-handoff/result.json` (файл переживает обрыв вывода):

Схема объекта: `{"status": "complete|partial|blocked", "assumptions": [], "open_questions": [], "conflicts_with_prior_decisions": []}`

- `status`: `complete` — выполнено полностью; `partial` — частично; `blocked` — заблокировано.
- `assumptions`: допущения, принятые при реализации.
- `open_questions`: вопросы к архитектору.
- `conflicts_with_prior_decisions`: расхождения с принятыми ранее решениями (ADR, spine).

Архитектурный контекст — `ARCHITECTURE.md`, ограничения — `CONSTRAINTS.yaml`, рубрика приёмки — `RUBRIC.yaml` (при наличии).

## Чеклист перед финальным ответом

- [ ] `SPEC.md` (контракты интерфейсов: входы/выходы, структуры данных, границы ошибок, критерии верификации) заполнен архитектором — сверь реализацию с ним; расхождения фиксируй в `conflicts_with_prior_decisions`, а не молчаливым отступлением.
