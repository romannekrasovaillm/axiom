# Задача для кодового харнесса

Создать ops/diag-transition-46500.sh — оценка на переходе W→Q (шаг 46 500) по решению владельца (вариант 2).

КОНТЕКСТ. Предыдущая диагностика (44 100 vs 46 233) дала рост loss на обоих регионах W (+0,27 pre, +0,20 post), вердикт degradation_suspect. Нужна вторая точка на переходе 46 500, чтобы решить по тренду. Прежний сторож использовал STOP+ожидание выхода оркестратора — это дало цикл 1-шаговых сегментов (оркестратор считает 1 шаг прогрессом). Здесь механизм другой: STOP ставится, чтобы (а) тренер завершил шаг и (б) страж (cron guard-ab.sh, */5) НЕ перезапускал обучение во время оценки; затем оркестратор убивается TERM, и STOP держится до конца оценки.

КОНСТАНТЫ:
- RUN=/home/roman/gb10-shared/runs/axiom-long-pretrain-20261023/long-jax2-ab14050
- ORCH=/home/roman/axiom-run/overnight/long_jax2_ab_full.sh
- DIAG=/home/roman/axiom-run/diag-transition-46500
- REPO=/home/roman/axiom; PY=/home/roman/venv-axiom-0112/bin/python
- EVAL=$REPO/tools/eval_checkpoint.py
- DOMAIN=/home/roman/gb10-shared/runs/axiom-demo-20261022/domain_eval_v3_clean_ids.npy
- PRE=/home/roman/axiom-run/diag-45500/pre.bin, POST=/home/roman/axiom-run/diag-45500/post.bin (существуют, 4 194 304 байта)
- BASE_CKPT=/home/roman/gb10-shared/diag-ckpts/step-00044100
- TARGET_STEP=46500
- Порог тренда: если pre_loss(46500) − pre_loss(44100) > 0.32 → "degrades_further"; 0.22..0.32 → "stable"; < 0.22 → "improving" (базовый дельта 0.269 из diag-45500-result.md).

АЛГОРИТМ (set -uo pipefail, exec >> $DIAG/driver.log):
1. --dry-run: напечатать план, выйти 0, ничего не трогать.
2. Ждать, пока step из $RUN/pretrain/pinned/cursor.json >= 46500 (опрос 120 с); затем найти в $RUN/pretrain/pinned каталог step-* с номером в [46500, 46600] и params/. Ждать до появления (тот же цикл).
3. Создать $RUN/pretrain/STOP. Ждать до 300 с, пока исчезнут процессы "^/home/roman/venv-axiom-0112/bin/python tools/pretrain_run.py".
4. pkill -TERM -f "^bash /home/roman/axiom-run/overnight/long_jax2_ab_full[.]sh"; ждать до 120 с, пока не останется процессов long_jax2_ab_full.sh и pretrain_run.py. STOP НЕ удалять.
5. Проверить, что GPU свободен: nvidia-smi --query-compute-apps=pid --format=csv,noheader пуст (до 120 с, опрос 5 с). Если занят — залогировать WARN и продолжить (не блокировать оценку навсегда).
6. Страховочная копия чекпоинта: cp -al в /home/roman/gb10-shared/diag-ckpts/step-<номер>, если каталога нет.
7. Две оценки, каждая timeout 1500 с, последовательно:
   env XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 \
     $PY $EVAL --ckpt c44100=$BASE_CKPT --ckpt c$N=$CKPT --domain-ids $DOMAIN \
     --w-shard $PRE --seq 2048 --max-tokens 524288 --chunk-size 32 --out $DIAG/pre.json
   и то же с $POST --out $DIAG/post.json.
   Важно: запускать с </dev/null и не держать лишних наследников (прошлый прогон подвисал после записи JSON); после каждого вызова — залогировать rc и наличие файла.
8. summary.json: {ckpt, pre_base, pre_new, delta_pre, post_base, post_new, delta_post, verdict, ts}; разбор — helper ops/diag_45500_summary.py (переиспользовать, поддержать оба имени чекпоинтов). verdict по delta_pre: >0.32 degrades_further, 0.22..0.32 stable, <0.22 improving; ошибка разбора — inconclusive.
9. ГАРАНТИРОВАННЫЙ перезапуск в trap EXIT/INT/TERM (идемпотентно): удалить STOP; если процессы обучения не найдены — setsid nohup bash "$ORCH" >> $DIAG/restart.log 2>&1 </dev/null &; через 60 с проверить наличие процесса и залогировать.
10. В конце (после перезапуска) создать $DIAG/done. Никаких rm -rf, git-операций и изменений в $REPO.

КРИТЕРИИ ПРИЁМКИ:
- bash -n OK; tests: tools/tests/test_diag_transition.py (синтаксис, наличие trap, отсутствие rm -rf/git, STOP держится во время eval — проверить текстово, что rm STOP есть только в trap, порядок шагов, разбор summary на фикстурах).
- --dry-run ничего не создаёт.
- pkill-шаблоны с якорем ^ и [.] (не убить собственный shell).
- Скрипт не удаляет STOP до завершения обеих оценок.

## Границы (scope)

Машинный контракт границ — `MANIFEST.json.scope` (хэш `scope_hash`); изменение вне границ ловится гейтом, а не обсуждается постфактум.

- **Можно писать:** `ops/**`, `tools/tests/test_diag_transition.py`
- **Нельзя писать (сильнее allow):** `net/**`, `tools/pretrain_run.py`, `docs/**`, `model/`, `ARCHITECTURE-SPINE.md`, `CONSTRAINTS.yaml`
- **Можно запускать:** `ops/**`, `python3`, `bash`
- **Сеть:** сети нет (детерминированный узел)

## План отката

Откат: `git reset --hard b5855e18` (baseline — последний коммит до работы исполнителя; вся его работа приходит одним коммитом поверх).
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
