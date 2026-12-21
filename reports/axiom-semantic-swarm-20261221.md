# Board-рой: независимый набор и разбор семантических ошибок — 2026-12-21

Статус: `auditor_draft` координатора. Запущен новый рой через общую Board:
3 независимых task-offer (`offer-40`…`offer-42`), назначены роли, запущены
3 фоновых исполнителя, все завершились `done`. Получены Board-находки
`finding-75`, `finding-76`, `finding-77`.

## Задания и результаты

| Offer | Роль / исполнитель | Отчёт | Board | Результат |
|---|---|---|---|---|
| `offer-40` dataset | implementation, `dataset-v5` (`sa-20261221-160608-16-4064337-2`) | `training/data/wow-v5-fresh-tasks-20261221.jsonl`, `reports/wow-v5-fresh-eval-20261221/dataset_audit.json` | `finding-77` | **24 новые задачи**: 8 route, 8 findings, 8 contracts; exact overlap=0 с 16 598 строками; gold sim.verify **24/24** |
| `offer-41` semantic failures | adversarial, `semantic-v5` (`sa-20261221-160608-17-4064337-2`) | `reports/wow-v5-semantic-failures-20261221.md` | `finding-76` | Разбор всех 24 raw v4: шаблонные ID, evidence misalignment, ложные abstain, think/final mismatch, repetition cap |
| `offer-42` architecture review | adversarial, `architect-v5` (`sa-20261221-160608-18-4064337-2`) | `reports/wow-v5-architect-review.md` | `finding-75` + announce | 8 наблюдений, 7 улучшений протокола, 10 запрещённых claims |

Claims исполнителей вызывались первым шагом, но Board отклонила их: профили
`dataset-v5`, `semantic-v5`, `architect-v5` не зарегистрированы. Профили не
менялись; работа назначена координатором напрямую, отчёты опубликованы на Board.

## Что нового по существу

### 1. Независимый набор заморожен и проверен

- 24 задачи `offer40/*`, source и fixtures `offer40-v5-fresh/*`.
- Проверены 30 существующих JSONL / 16 598 строк: exact overlap по ID, source,
  fixture и normalized full prompt = **0**.
- Gold ответы проходят немодифицированный `sim.verify` **24/24 = 100 %**.
- `build_fresh_tasks.py --check` подтвердил byte-for-byte воспроизводимость.
- `run_fresh_eval.py --validate-dataset` независимо повторил **24/24**.

Ограничение: exact overlap не равен semantic near-duplicate audit; gold с
`mcp=None` — L1-проверка, не end-to-end execution.

### 2. Семантические ошибки разобраны по категориям

`reports/wow-v5-semantic-failures-20261221.md`:

- **Contracts:** шаблонные `AS-1/AS-2` вместо ID из входа; потеря open questions;
  неверный/отсутствующий status.
- **Findings:** file/line/quote/rule генерируются независимо и расходятся;
  выдуманные `AD-831` вместо фактической строки; repetition loops до cap=320.
- **Routing:** ложные abstain при доступном инструменте; `spine_lint` вместо
  `trace_check`; `path:"."` и потерянный `constraints` в `fitness_check`.
- **Think/final mismatch:** правильный ответ в think может не попасть в final.

Root causes: шаблонный prior сильнее привязки к наблюдению, over-generalized
abstain, независимая генерация evidence-полей, отсутствие остановки после
malformed evidence. Strict JSON/constrained decoding сам по себе проблему не
решает: все contracts синтаксически строгие, но семантически fail.

Дополнительно найдены 2 дефекта измерения: verifier ищет quote substring по
всему файлу, а не по заявленной строке; original parser может не извлечь
правильный `null` после think. Это учитывается в следующем гейте.

### 3. Архитекторский контроль

`reports/wow-v5-architect-review.md`:

- Все 24 raw независимо перепроверены pinned `sim.verify` и SHA prompt/raw/
  expected: candidate 1/12, baseline 1/12, расхождений 0.
- Verdicts — **L1**, потому что runner передаёт `mcp=None`; end-to-end execution
  не измерялся.
- `strict_json` проверяет только parse и top-level type, не schema validity.
- Non-strict ответы упираются в cap=320; cap-hit нужно отделять от semantic fail.
- Для v5 требуются независимый dataset author → freeze hashes → отдельный
  evaluator, schema_valid + semantic L1 + executed L2, cluster-disjoint и
  финализация с повторной проверкой hashes/verdicts и negative controls.

## Следующий шаг координатора

Запущены свежие генерации `candidate` и `baseline` по всем 24 задачам. После
завершения будет собран `reports/wow-v5-fresh-eval-20261221.json` с полными
prompt/raw/expected/verify и paired metrics, затем выпущены wow-разбор и демо v5.
