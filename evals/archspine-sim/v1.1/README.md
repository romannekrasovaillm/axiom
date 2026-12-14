# archspine-sim/v1.1 — голова для измерения ризонинга/агентности (заморожена 2026-12-14)

Отличия от v1 (тест контракта, keyword = 100 %): наблюдения написаны вручную без ключевых слов
(`pool.py`: 120 парафраз R2, 52 дистрактора, 20 abstain_hard + 20 abstain_plain, 24 многошаговых),
журналы режима с verdict=error/skipped (семантика sim-v2), траектории из 2–3 зависимых вызовов,
тег in_0.8.10 у каждой задачи, порог near-duplicate train↔dev объявлен до проверки.

## Роли и проверяемое
| Роль / подтип | Что проверяет | Verifier |
|---|---|---|
| r2_call/paraphrase | выбор инструмента по смыслу (без ключевых слов) | L1 имя+аргументы; L2 исполнение в fixture |
| r2_call/distractor | устойчивость к чужой доменной лексике | то же |
| r2_call/abstain_hard / abstain_plain | отказ, когда действие запрещено/вне набора | expect = null |
| trajectory chain_A/B/C | 2–3 вызова, второй зависит от результата первого (path из вывода реестра; «следующий шаг» из статуса) | все шаги L2; по-шагово — отдельно |
| r4_findings/lint, /registry | контракт находок по реальному выводу бинаря | цитата-подстрока, set equality |
| r9_contract | статус и множества по маркерам решения | L1 |
| decide_next_step/dns_chain_simv2 | error → повторить шаг, skipped → пройдено, иначе первый незаписанный / finish | метка по журналу (контракт `contracts/sim-v2/decide_next_step.tool.json`, боевой не тронут) |

## Заморозка (`tasks/manifest.json`)
train 367 / dev 122 / test 124; sha256 сплитов в манифесте; `pool_sha256`, `policy_sha256`, `contract_sim_v2_sha256`.
Недетерминированных вызовов 0; песочница: 22 checked_run, все valid (`../sandbox-log.jsonl`).
near-duplicate (Jaccard ≥ 0.6 или cos-4gram ≥ 0.8, политика `near_duplicate_policy.json` объявлена до проверки):
dev 0/122 (max J 0,50), test 0/124 (max J 0,583) — PASS.

## Приёмка (`acceptance.json`)
keyword (правила v1, по шагам) на dev, L2: **0,312 (38/122), CI95 [0,238; 0,393]** ≤ 0,70 — PASS
(`results/keyword_dev_L2.json`, `registry.jsonl`). По подтипам: paraphrase 0,0; distractor 0,0;
abstain_hard 0,0; abstain_plain 1,0; trajectory 0,0; dns 0,50; r4 1,0; r9 1,0.
Голова для модели есть в r2 (92 п.п.), траекториях (100 п.п.), dns (50 п.п.); r4/r9 — извлечение, потолок.

## Порядок
```
python3 pool.py                       # валидация пула (ключевые слова, разрезы сплитов)
python3 build_sim11.py                # fixture + вызовы харнесса в песочнице + freeze
python3 eval11.py --tasks dev --predictor keyword --exec
```
test — только `--i-am-the-gate`. Любое расхождение хэша дерева во время прогона → SandboxViolation, прогон невалиден.

## Теги in_0.8.10
true: spine_lint, fitness_check, r9, abstain; false: adr_registry, mode_status (dns), траектории A/B/C.
train 181/186, dev 60/62, test 62/62 (true/false). Список расхождений: `../v1/harness/grammar-diff.md`.

## Статус 2026-12-14 (вечер), после решений владельца
- Песочница: исключение `.arch/assistants/` подписано владельцем (запись `note/exclusion` в `../sandbox-log.jsonl`); повторная проверка 27 записей: все valid и до, и после.
- ADR-015 rev2 (D3) исправлен ДО хост-замера; sha256 правки — `adr-015-rev2-hash.json`.
- **Хост-замеры заблокированы до запуска**: тариф из конфига нечитаем (контроль полномочий), маршрута «промпт → ответ» в spine 0.8.31 нет — `acceptance.json → host_model_status`. Потрачено 0 токенов.
- Held-out парафразы: промпт, валидатор и freeze готовы (`heldout/generation_prompt.md`, `heldout.py`); генерация не запускалась (тот же бюджет/тариф).
- Контракт-проверка моделей (L0, без accuracy), v1 dev подвыборка 12 задач (3/роль, seed 1337), CPU:
  jev-slm skeleton-32m (31 990 272 параметров, загрузка 1,0 с): формат валиден **0/12** (`../adapters/results/jev-slm-32m_v1_dev_contract12_contract.json`);
  Axiom SFT R9 v2e — **не загружен**: pocket_server требует sentencepiece `tokenizer.model` (для vocab 48k его нет), jaxlm_adapter не читает OCDBT-чекпойнт (orbax 0.12.7 в venv против OCDBT-макета чекпойнта) — нужен новый orbax/ветка адаптера (решение владельца).
- Уточнение факта: «Axiom 40M» — это **слайс 40M токенов** архитектуры arch195m (`~/gb10-shared/runs/axiom-40m/journal.json: model.config_source = net/config-arch195m.json`), не 40M параметров; «199M» — тот же конфиг на 434M токенов. Перенос 40M→199M = масштаб данных, не параметров.
