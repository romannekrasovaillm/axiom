# Задача для кодового харнесса

# Быстрый декод в RL-адаптере: generate_fast вместо forward-на-токен

## Зачем (измерено)

`env/jaxlm_adapter.py` генерирует через `net.infer.generate` и `_generate_no_repeat`
— оба на каждом токене прогоняют полный `model.forward` по выросшей последовательности
(~3 с/токен). Эпизод RL допускает до **16 384** токенов
(`tools/rollout_harness.py:56`, `DEFAULT_MAX_ROLLOUT_TOKENS`) и до 256 ходов: одна
задача — часы. Калибровка среды (C-056) на 20 публичных задачах по этой причине
невыполнима по времени.

В main уже есть stateful-декод `net.infer.generate_fast` (ADR-061 стадии A/A2):
14,4 мс/токен на GB10, ~200× быстрее. Нужно провести адаптер через него.

## Что сделать

### 1. `net/infer.py` — хук запрета токенов в быстром пути

Добавить в `generate_fast` необязательный параметр:

```python
ban_fn: Callable[[list[int]], Iterable[int]] | None = None
```

- вызывается на каждом шаге с текущим префиксом `ids` (промпт + уже сгенерированное);
- возвращённые id маскируются в логитах **до** выбора токена: `-inf` для greedy,
  обнуление вероятности для сэмплирования (как в `env/jaxlm_adapter._generate_no_repeat`);
- `ban_fn=None` — поведение побитово прежнее (это критично: на нём держатся
  существующие тесты).

### 2. `env/jaxlm_adapter.py` — быстрый путь

`generate_ids` (и `_generate_no_repeat`) перевести на `generate_fast`:

- при `no_repeat_ngram >= 2` передавать `ban_fn = lambda ids: _banned_next_tokens(ids, n, vocab)`;
- при `no_repeat_ngram == 0` — `ban_fn=None`;
- `max_len = len(prompt_ids) + max_new_tokens` (кэш k/v фиксированной формы);
- `compile_cache_dir` — тот же дефолт, что у `generate_fast`;
- семантика seed/EOS/жадности сохраняется: `temperature=0` → argmax, `>0` → сэмплирование
  с top-p, EOS завершает генерацию.

`_generate_no_repeat` оставить как тонкую обёртку над тем же `generate_fast`
(дублирующий forward-цикл удалить или пометить legacy), чтобы правило no-repeat
жило в одном месте.

**Объявить в docstring:** быстрый путь пиннится на non-FP8 (`decode_no_fp8`, ADR-061),
поэтому политика роллаута больше не зависит от `AXIOM_GEMM_FP8`. Это осознанное
изменение численного режима генерации; логируется в `policy_version` адаптера
(добавить суффикс режима, например `...-nofp8`), чтобы отчёт калибровки называл
предмет замера.

### 3. Тесты

`env/tests/test_jaxlm_adapter.py` (и/или новый файл):

- **эквивалентность без запрета**: на tiny-конфиге, CPU fp32, greedy —
  `generate_fast` и `net.infer.generate` дают **токен-в-токен** одинаковую
  последовательность;
- **эквивалентность с no-repeat**: `generate_fast(ban_fn=_banned_next_tokens)` и
  прежний `_generate_no_repeat` — токен-в-токен на tiny-конфиге;
- **поведение при `ban_fn=None`**: совпадает с `generate_fast` без хука (побитово);
- **скорость (GPU-нога, `skipif`)**: 256 токенов на l3-full — не медленнее
  `0,05 с/токен` и не менее чем в 20× быстрее старого пути на том же прогоне.

## Инварианты

- `generate` (медленный) не трогать — он остаётся эталоном.
- Обучающий путь (`net/model.py`, `net/train_loop.py`, `net/kda.py`, `net/mla.py`,
  `net/moe.py`, `net/config.json`) — read-only.
- Детерминизм: один и тот же `(params, prompt, seed, temperature, top_p, ban_fn)`
  даёт одну и ту же последовательность.
- Зависимости не добавлять.
- Память GB10: тесты — с `XLA_PYTHON_CLIENT_MEM_FRACTION=0.3`,
  `XLA_PYTHON_CLIENT_PREALLOCATE=false`; при занятом GPU остановиться.
- На узле харнесса CUDA нет: GPU-ноги пропустятся, приёмку на GB10 выполнит архитектор.

## Критерий готовности

- CPU-тесты `env/tests/test_jaxlm_adapter.py` зелёные; существующие тесты адаптера
  не регрессируют.
- `python -m py_compile net/infer.py env/jaxlm_adapter.py` — OK.
- Финальный `git commit` с `ADR-061` в сообщении.

## План отката

`git revert <commit>`: изменения локальны (`generate_fast` — новый необязательный
параметр, адаптер — выбор пути); обучение и структура весов не затрагиваются.

## Границы (scope)

Машинный контракт границ — `MANIFEST.json.scope` (хэш `scope_hash`); изменение вне границ ловится гейтом, а не обсуждается постфактум.

- **Можно писать:** `net/infer.py`, `env/jaxlm_adapter.py`, `env/tests/**`, `net/tests/**`
- **Нельзя писать (сильнее allow):** `model/`, `ARCHITECTURE-SPINE.md`, `CONSTRAINTS.yaml`
- **Можно запускать:** `python`, `python3`, `pytest`, `nvidia-smi`
- **Сеть:** сети нет (детерминированный узел)

## План отката

Откат: `git reset --hard c0541aed` (baseline — последний коммит до работы исполнителя; вся его работа приходит одним коммитом поверх).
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
