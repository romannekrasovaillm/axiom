# Задача для кодового харнесса

# SFT: чанковый маскированный CE (устранить 3× замедление и OOM)

## Измерено на GB10 (19.11.2026)

20 шагов SFT от `step-00044100`, `seq-len 8192`, grad-checkpointing:

| seq | с/шаг | мс/токен |
|---|---:|---:|
| 8 192 | 61,3 | **7,5** |
| 16 384 | 129,9 | **7,9** |
| претрейн (для сравнения) | 46,3 при 16K | **2,8** |

При `XLA_PYTHON_CLIENT_MEM_FRACTION=0.3` шаг падает с OOM при попытке выделить
**29,39 ГиБ**. Причина одна: `net/data.masked_cross_entropy` принимает **полные логиты**
`(B, T, vocab)` — при T=8192 и vocab=160 000 это ~5,2 ГБ fp32 на шаг плюс backward.
Претрейн этого не делает: `model.compute_loss` идёт через `_chunked_cross_entropy`
по `ce_chunk_tokens` (1024), материализуя логиты только чанком.

## Что сделать

1. `net/data.py`: новая функция

```python
def masked_chunked_cross_entropy(hidden, labels, mask, embedding, chunk_tokens):
    """sum(CE*mask)/sum(mask), логиты материализуются чанком по chunk_tokens."""
```

- вход — `hidden (B,T,D)` от `model.forward(..., emit_logits=False, return_hidden=True)`;
- внутри — те же операции, что у `model._chunked_cross_entropy` (эталон: `net/model.py`),
  плюс взвешивание маской; никаких `(B,T,vocab)` целиком;
- свёртка ровно `sum(CE*mask)/sum(mask)` (ADR-062), `sum(mask)==0` — ошибка.

2. `tools/run_sft_smoke.py`: лосс считать этим путём —
   `forward(..., emit_logits=False, return_hidden=True)` + `masked_chunked_cross_entropy`
   с `ce_chunk_tokens` из конфига (по умолчанию 1024). Полные логиты в SFT-цикле
   не материализовать вообще.

3. `masked_cross_entropy` **оставить** (референс для тестов), пометив, что она не
   для цикла: на ней держится эквивалентность.

4. Тест эквивалентности: на tiny-конфиге и фиксированном батче
   `masked_chunked_cross_entropy(...)` и `masked_cross_entropy(full_logits, ...)`
   совпадают с точностью ≤1e-6 (fp32); при двух разных `chunk_tokens` результат
   не зависит от размера чанка.

## Инварианты

- `model.py`, `train_loop.py`, `kda/mla/moe/config` — read-only.
- Значение лосса не меняется по смыслу: та же свёртка, только без материализации.
- Зависимости не добавлять.

## Критерий готовности

- CPU-тесты (эквивалентность + существующие 30) зелёные.
- На GB10: 20 шагов при `seq-len 8192` — **≤35 с/шаг (≤4,3 мс/токен)** и без OOM
  при `XLA_PYTHON_CLIENT_MEM_FRACTION=0.3`; журнал несёт `loss_first/loss_last`,
  `mask_ratio`, `base_tree_hash`.
- Финальный `git commit` с `ADR-062`.

## Границы (scope)

Машинный контракт границ — `MANIFEST.json.scope` (хэш `scope_hash`); изменение вне границ ловится гейтом, а не обсуждается постфактум.

- **Можно писать:** `net/data.py`, `tools/run_sft_smoke.py`, `net/tests/**`, `tools/tests/**`
- **Нельзя писать (сильнее allow):** `model/`, `ARCHITECTURE-SPINE.md`, `CONSTRAINTS.yaml`
- **Можно запускать:** `python`, `python3`, `pytest`
- **Сеть:** сети нет (детерминированный узел)

## План отката

Откат: `git reset --hard 4cef042b` (baseline — последний коммит до работы исполнителя; вся его работа приходит одним коммитом поверх).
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
