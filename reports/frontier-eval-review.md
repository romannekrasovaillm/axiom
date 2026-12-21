# Offer-46 — проверка research cascade v7

## О документе

Проверены `research_cascade.py` (SHA-256-prefix `ff8d5bf5`) и `run_research_cascade.py` (`685cb42d`) в `reports/wow-v7-research-cascade-20261221/`. Предмет: non-gold selection, уровни, leakage/bias, attempts и baseline. Выполнены AST/изолированные unit-проверки и negative controls через реальный `protocol.py`; GPU и полный inference не запускались, эмпирический выигрыш не подтверждался. Первый `swarm_board_claim(from="frontier-eval-reviewer", task="frontier-eval-review")` отклонён: «Инструмент недоступен в профиле». После сохранения отчёта `swarm_board_publish` с topic=`finding` и evidence=`file:reports/frontier-eval-review.md` также отклонён тем же профилем; Board не изменён, требуется публикация родительским агентом с доступом rw=swarm.

## Резюме

**Вердикт: ДОРАБОТАТЬ.** Прямого использования `expected`, `target`, `original_sim_verify`, `semantic_l1` в функциях selection не найдено; poison-control не меняет выбор. Уровни агрегируются корректно, L2 честно остаётся `NOT_MEASURED`. Внутренняя v7-пара использует один checkpoint/config/tokenizer и baseline только с `k=1`.

Запуск блокирует отсутствующий config; публикацию результатов дополнительно блокируют три дефекта: premature stop на семантически неверных ответах; ошибочный приоритет non-null над decode hygiene; сравнение v7 с другими checkpoint из v6 под видом эффекта elastic depth. Дополнительно искажены compute-метрики attempts и resume/finalize принимает устаревшие записи.

## Матрица находок

### F-00 — P0: актуальный config path не существует

**Секция:** запуск / preflight. `run_research_cascade.py:49,60,90-106,123-126`.

**C-10:** для snapshot `685cb42d` checkpoint `step-00001910` и tokenizer существуют, но `/home/roman/axiom-looped/net/config-pretrain-199m-48k-looped.json` отсутствует для обоих MODELS. `preflight` проверяет только checkpoint/tokenizer; `run_model` затем читает config и получает `FileNotFoundError` до inference. Прежний `/home/roman/axiom-r5/docs/looped-leg-config-from-spark.json` существует.

**Правка (владелец: runtime/eval-runner; немедленно):** восстановить проверенный config, соответствующий checkpoint; preflight должен fail-closed проверять `config.is_file()`, JSON load и совместимость с checkpoint до загрузки модели. Прогнать минимальный preflight/run smoke после правки.

### F-01 — P1: `stop_good` преждевременно останавливает cascade

**Секция:** selection без gold / bias. `research_cascade.py:37-40,79-90`; `run_research_cascade.py:186-211`.

`grounding_ok` даёт `True` на пустом наборе gates, а gates пустых findings/contract IDs вакуумны. Поэтому schema-valid, но `semantic_l1=False` останавливает генерацию на `k=1`; более глубокие попытки не создаются. Это смещает результат к мелкой глубине и занижает потенциально достижимый эффект cascade.

**C-02, реальный protocol + актуальные задачи:**
- route `{"name":"not_in_grammar","arguments":{}}`: `json=True schema=True L1=False checks={} stop_good=True`;
- findings `[]`: `L1=False quote_at_declared_line=True stop_good=True`;
- contracts с пустыми assumptions/questions/conflicts: `L1=False contract_ids=True stop_good=True`.

При этом все 16 findings tasks ожидают непустой список, все 16 contracts — непустой assumptions. Для route не проверяется принадлежность имени grammar.

**Правка (владелец: eval-protocol; до GPU-прогона):** добавить non-gold role-specific non-vacuity и grammar/argument gates; включить эти три negative controls в selftest. Если надёжного non-gold сигнала нет, генерировать все `(1,2,4)` для исследовательской оценки и отдельно публиковать selected и oracle-attainable результат; не называть `stop_good` семантическим качеством.

### F-02 — P1: non-null опережает hygiene и compute

**Секция:** selection / attempts. `research_cascade.py:53-70`.

Комментарий обещает предпочтение non-null только «at equal hygiene», но tuple ставит `non_null` перед `clean` и `-k`. **C-03:** повторяющийся non-null route с `k=4` выбран вместо чистого `null` с `k=1` (`chosen=4`), хотя `repetition_loop=True`. Это также смещает abstention route в пользу любого non-null. Для tie-break заявлены generated tokens, фактически используется `-len(raw)` — символы, не токены.

**Правка (владелец: eval-protocol; до прогона):** hygiene должна предшествовать non-null; non-null не должен перекрывать repetition/cap. Передавать фактический `generated_tokens` в score либо исправить спецификацию на character length. Добавить регрессионный C-03.

### F-03 — P1: baseline comparison смешивает модели и размеры выборок

**Секция:** baseline comparison. `run_research_cascade.py:43-67,305-342`.

Текущие checkpoint paths candidate/baseline — оба `step-00001910` (labels при этом устарели и содержат `step1880`); v6 candidate — `deep1665-soup3-1463-tokDS`, v6 baseline — `ax199-hard1-s1337`. Поэтому `v7_minus_v6_*` и `v6_single_pass_vs_v7_elastic` не идентифицируют эффект глубины: в дельту входит замена модели. Комментарий `same checkpoints` неверен; `execution.baseline_single_pass` указывает на v6, хотя фактический ablation baseline уже есть в v7.

**C-05:** synthetic no-write finalize с четырьмя полными v7 records вернул `status=complete`, `paired.n=4` и одновременно дельту против v6 `n_expected=48`; проверки cohort/dataset/checkpoint отсутствуют. Сами четыре paired count корректно суммируются в `n=4`.

**Правка (владелец: eval-runner; до публикации):** эффект elastic depth выводить только из `paired_v7` (`candidate` против v7 `baseline`, один актуальный checkpoint path, baseline k=1). v6 оставить лишь как historical cross-model context без causal delta либо удалить. Для любого delta fail-closed проверять dataset SHA, exact task IDs/n, status и совместимость checkpoint. Указать v7 baseline artifact в `execution`.

### F-04 — P2: стоимость и cap attempts учитываются несогласованно

**Секция:** attempts / compute. `run_research_cascade.py:202-205,230-255`; `research_cascade.py:1-5`.

**C-06:** итоговый `wall_s=sum(all attempts)`, но `generated_tokens` и `generation_cap_hit` берутся только из selected attempt. Candidate с тремя декодированиями получает полную wall time, но не полный token budget; cap в отброшенной попытке исчезает из агрегатов. При этом cap заявлен в selection hygiene, но в `selection_score/stop_good` вообще не передаётся.

**Правка (владелец: eval-runner; до прогона):** раздельно сохранять `selected_generated_tokens`, `total_generated_tokens=sum`, `any_generation_cap_hit` и per-attempt значения; агрегаты compute строить из total/any. Cap либо реально включить в non-gold hygiene, либо убрать из описания selection.

### F-05 — P1: resume/finalize не доказывают свежесть attempts

**Секция:** attempts / provenance / leakage guard. `run_research_cascade.py:166-176,271-302,335-359`.

Resume проверяет только наличие final verify/raw; attempts-файл, raw всех k, dataset/prompt/settings/checkpoint/code hashes не проверяются. Finalize считает комплектность лишь по task IDs/n. После смены selection, depths или checkpoint старый record может попасть в `complete` и paired comparison.

**C-09, наблюдение во время review:** runner последовательно сменился `f8b396d8` → `e839a96f` → `685cb42d`: paths step-00001880 заменены на step-00001910, затем config заменён на отсутствующий путь; labels остались `looped-step1880-*`, resume-условие не изменилось. Это подтверждает stale-resume риск и неверный model label.

**Правка (владелец: eval-runner; до повторного запуска):** единый run manifest с SHA runner/protocol/dataset/config/checkpoint/tokenizer/settings; resume только при совпадении manifest и наличии/SHA всех attempts. Finalize fail-closed при mismatch; label формировать из фактического checkpoint basename/SHA. Также assert-ить `dataset_sha256` и fixture tree против audit: сейчас **C-07** hash совпадает, но кода такого assert нет.

## Подтверждённые проверки

- **C-00 PASS:** актуальные вызовы `evaluate_response(raw, task, ...)` передают prompt и fixture root (`run_research_cascade.py:197-227`).
- **C-01 PASS:** одновременное отравление `semantic_l1`, `original_sim_verify`, `original_sim_verdict` не меняет `select_attempt` и `stop_good`; чтение этих полей в selection отсутствует. Это подтверждает отсутствие прямого gold-flow, но не качество proxy.
- **C-04 PASS:** synthetic levels: JSON 2/2, schema 1/2, semantic 1/2; L2 `rate=null`, `coverage_rate=0`, `NOT_MEASURED` (`run_research_cascade.py:35,279,304`).
- **C-08 PASS:** v7 candidate/baseline имеют одинаковые checkpoint/config/tokenizer; depths задаются как `(1,)` для baseline и `(1,2,4)` для candidate (`run_research_cascade.py:43-67,186`).
- **C-07 PASS с ограничением:** dataset SHA совпадает с audit; exact overlap по ID/full prompt/fixture/source/payload = 0. Audit прямо не исключает semantic near-duplicates (`dataset_audit.json:141-143`), поэтому полное отсутствие training leakage не подтверждено.

## Рекомендации и выводы

До запуска закрыть F-00–F-05, затем выполнить negative controls и небольшой fresh paired smoke; после полного прогона независимо сверить raw, per-k attempts, total compute и exact task cohort. Публиковать только внутренний v7 ablation как оценку elastic depth; v6 не использовать как однофакторный baseline. Текущий код не готов к выводу «v7 elastic лучше single-pass».

## Источники

Локальные первичные источники: два проверяемых runner-файла; `reports/wow-v6-fresh-eval-20261221/protocol.py:119-170,272-370`; `run_fresh_eval.py:469-560`; `dataset_audit.json:141-143`; `reports/wow-v6-fresh-eval-20261221.json:103-235`. Внешние факты не использовались.
