# Под ключ для ArchSpine: adversarial-аудит цепочки «улучшить обучение → финальная модель»

Дата: 2026-12-16. Роль: `web-scout` (adversarial). Снимок: HEAD `60606e1` (ветка `arch/swarm-web-scout-18f19c5415c34128-2534625-4`).
Запрос владельца: «запусти рой и улучши обучение чтобы получить под ключ модель для ArchSpine».
Метод: только чтение репозитория и арифметика/статические проверки; GPU и доска не менялись, запись только в `reports/swarm/`.
Воспроизводимая проверка: `python3 reports/swarm/turnkey-training-check.py` (все утверждения ниже проверяются скриптом; на этом снимке — `OK`).

## 0. Краткий вердикт: CONCERNS (5 находок)

Обучение идёт (претрейн 199M на GB10; SFT-линия TUNE-5c на 4080), но цепочка «улучшение → под ключ модель для ArchSpine» сейчас **не замкнута**:

1. **T1 (критично). Финальная цепочка SFT на ckpt1658 стартует на устаревшем базовом рецепте из-за рассинхрона ключей state-файла и watcher.** `watch_spark_then_sft.sh` читает `extra_for_final` и `lr_schedule_for_final`, а в `ax199_abstain_final.json` лежит `recipe_extra_for_final: []` и нет `lr_schedule_for_final`; вердикт STOP от 09:25Z устарел после репликации TUNE-5c (3/3 пары, 19:09Z, вердикт TUNE). Итог: финальные 3 сида получат `EXTRA=""` и `const` LR вместо проверенного `cosine + abstain v4 + r4_extra` (−19.1 п.п. carve-out, потеря abstain 16.7/18 → лотерея).
2. **T2 (высоко). Обучение невоспроизводимо из чистого дерева и не защищено от подмены версий данных.** Файлы `abstain_train_clean.jsonl`, `r4_extra_clean.jsonl`, `r4_extra_clean_v1.jsonl` игнорируются `training/.gitignore:4` и отсутствуют в worktree; дефолты генераторов не совпадают с манифестами (`build_abstain.py` 70/кат. против `n_per_cat: 40`; `build_r4_extra.py` пишет `r4_extra.jsonl`, а не потребляемый `r4_extra_clean.jsonl`); `ax_sft.py:147-154` не сверяет sha256/число строк с манифестом (инцидент v1→v2, 3872 вместо 3572 строк, уже был). Скрипт `chain_after_repl.sh` из ADR-019:232 в дереве отсутствует.
3. **T3 (критично для «под ключ»). У 199M-модели (arch195m, JAX) нет контракта поставки и рантайма.** `ax_sft.py:304-308` сохраняет только `pickle` `.pkl` без `manifest.json`/sha256/`current.yaml` (нарушение `docs/spec/component-model.md:58,63`). `training/serve.py:2,18,23,96-104` обслуживает только PyTorch-32M `.pt`; упоминаний `.pkl`/`arch195`/`ax199`/`prefill` в нём нет. `ArtifactBackend` (`packages/mcp-server/.../artifact.py:75-79`) всегда кидает `ModelUnavailable` — адаптера весов нет; `slm.api.openai_compat` из `integrations/gigacode/README.md:16` отсутствует как модуль. Архитектура arch195m (KDA+MLA+LatentMoE+AttnRes) не реализована в контуре поставки (`packages/slm/src/slm/model.py` — только GQA+SwiGLU; `docs/spec/component-model.md:11,19` выносит MoE вне v1), а `docs/spec/stack-tradeoffs.md:30,51,57-59` прямо говорит: JAX — исследовательский трек, сервинг JAX-модели нарушает AD-17. Без решения по контуру поставки «под ключ» невозможно.
4. **T4 (высоко). Приёмка «под ключ» не измеряется на целевом бенчмарке ArchSpine.** `docs/plans/archspine_bench.json` (67 задач, 6 типов чекеров) нигде не исполняется: ссылки на него только в генераторе/аналитике `docs/plans/{build_archspine_bench,build_masked_j,j_volume_analysis}.py`; раннера и результатов нет. Все текущие числа — по carve-out 131 строка (90 уникальных промптов, 6 уникальных lint-промптов), а вехи M1–M3 из `docs/plans/OWN-MODEL-PLAN-20261214.md:12-22` не замерены.
5. **T5 (средне). Рецепт TUNE-6 несёт известные дыры генератора r4 и неопределённость протокола оценки.** В carve-out 2 задачи содержат `rule: dup_ad_id`, а генератор v2 (`training/build_r4_extra.py:68`, `augment2.py:62`) умеет только `duplicate_id`; `r4_lint_rich` оставляет `task["fixture"]=None` (непригодно как eval). При этом канонический guard r4 измеряется под prefill, где lint даёт 0/10, а no-prefill — 4/10 (`training/results/r4_lint_analysis.md`); без решения «какой режим у сервинга» вердикт TUNE-6 снова будет протокол-зависимым.

---

## 1. T1 — финальная цепочка ckpt1658 идёт на устаревшем рецепте (критично)

### Факты

* `training/watch_spark_then_sft.sh:10`: `STATE=training/results/ax199_abstain_final.json`.
* `training/watch_spark_then_sft.sh:34,36`: читает ключи `extra_for_final` и `lr_schedule_for_final`.
* `training/results/ax199_abstain_final.json:2-8`:
  * `decided_at: 2026-12-15T09:25Z`,
  * `verdict: "STOP"`,
  * `recipe_extra_for_final: []` (ключ **другой**; `extra_for_final` отсутствует),
  * `lr_schedule_for_final` отсутствует,
  * `next`: «цепочка ckpt1570 ... идёт на базовом рецепте (THINK_MIX 0.5, без abstain)».
* `run_abstain_seed.sh:14-18`: при `EXTRA=""` (установлена пустой строкой из watcher) `--extra-data` не передаётся; при `LR_SCHED=""` не передаётся `--lr-schedule`, и `ax_sft.py:271` берёт default `const`.
* Watcher запускает `run_one "$s" ax199-final "$EXTRA"` и `run_one "$s" ax199-ctrl ""` (`:48-49`), т.е. **и рецепт, и контроль получают одинаковый базовый const-рецепт без extras** — сравнение «рецепт против контроля» вырождается в «база против базы».
* Устаревание: коммит/файл `ax199_abstain_final.json` относится к 09:25Z; свод репликации TUNE-5c обновлён `2026-12-15T19:09:47+00:00` (`training/results/replicate_t5c_summary.md:3-5`): **READY, 3/3 пары**, вердикт **TUNE**, не пройден только `r4 6.0/16 < 8` (`:38-44,192-194`).
* Что теряется (числа из свода, prefill-протокол):
  * carve-out: рецепт `113.7/131 = 0.868` против контроля `88.7/131 = 0.677`, Δ **+19.1 п.п. [+13.5; +24.9]** (`replicate_t5c_summary.md:44`);
  * abstain: `16.7/18 = 0.926` против `6.7/18 = 0.370`, Δ **+55.6 п.п. [+37.0; +72.2]** (`:38`);
  * tool-call: `76.0/82` против `62.7/82`, Δ `+16.3 [+9.8; +23.2]` (`:41`).
* Const-LR база известна «лотереей»: abstain `0/18, 0/18, 13/18`, r9 `15/0`, r4 `9/2`, soup 0,656 < среднего 0,692 (`docs/adr/ADR-019-...md:205-210,219-222`).
* Дополнительно: комментарий watcher `:2` всё ещё говорит «горизонт усечён 1658→1570… ckpt1658», а state `next` — про `ckpt1570`; фактический `FINAL` — `step-00001658` (`:8`).

### Почему это блокирует «улучшить обучение → под ключ»

Если pretrain финиширует и watcher сработает до исправления, финальная модель будет обучена **не** тем рецептом, который дал +19.1 п.п. и решил проблему abstain, а старым базовым const-рецептом; при этом watcher отчитается «парным контролем», хотя контроля фактически не будет (оба запуска одинаковы, кроме `PREFIX`). Владелец получит модель, где abstain снова лотерея сида, и «под ключ» придётся перезапускать.

### Что сделать (до старта SFT на ckpt1658)

1. Привести ключи к одному контракту: либо в watcher читать `recipe_extra_for_final`, либо переименовать ключ в state; добавить `lr_schedule_for_final: "cosine"` (и явно зафиксировать `verdict`/`recipe` после TUNE-6).
2. Если TUNE-6 (`post_repl.sh`, s1337, `abstain v4 + r4_extra v2`, 3872 строки) пройдёт GO — прописать в state `recipe_extra_for_final: ["abstain_train_clean.jsonl","r4_extra_clean.jsonl"]`, `think_mix_for_final: 0.5`, `lr_schedule_for_final: "cosine"` и заморозить версии файлов (v1/v2 явно); если TUNE-6 не GO — опубликовать решение владельца, какую ветку (TUNE-5c v1 vs база) катим, а не молчаливый fallback на `const`.
3. Добавить в watcher fail-fast проверку: `EXTRA` непустой и `LRS=cosine` при `verdict in {GO,TUNE}`; печатать resolved-рецепт и sha256 extras в лог.
4. Убрать stale-комментарий `:2` и `next` про `ckpt1570`, чтобы не путать финальный горизонт 1658.

## 2. T2 — невоспроизводимость данных и отсутствие проверки манифеста (высоко)

### Факты

* `training/.gitignore:4` (`data/*.jsonl`) игнорирует новые файлы; в этом worktree их нет:
  `training/data/abstain_train_clean.jsonl` — нет, `r4_extra_clean.jsonl` — нет, `r4_extra_clean_v1.jsonl` — нет
  (при этом манифесты `manifest_abstain.json`, `manifest_r4_extra.json`, `manifest_clean.json` — есть и отслеживаются).
* Потребление без проверки: `training/ax_sft.py:147-154` (`read_rows`) просто открывает `training/data/<file>` и парсит JSONL; слов `sha256`/`manifest` в функции нет. `training/run_abstain_seed.sh:14-15` передаёт в `--extra-data` имена без версии (`r4_extra_clean.jsonl`), `training/replicate3.sh:7,10` и `training/post_repl.sh:6` — то же.
* Генераторы не воспроизводят манифест дефолтами:
  * `training/build_abstain.py:176` default `--n-per-cat 70`; манифест `training/data/manifest_abstain.json:35` фиксирует `n_per_cat: 40`, `n_total: 604`. Арифметика дефолта: `24 (real) + 7×70 + 4×75 (twins) = 814 ≠ 604`.
  * `training/build_r4_extra.py:100-103` аргументы по умолчанию `--n-lint 120, --n-registry 120, --n-lint-rich 300`; манифест `manifest_r4_extra.json:5-10`: `n_total 431`, `lint 11`, `registry 120`, `lint_rich 300`; в ADR-019:248 воспроизводимость достигается только явными флагами `--n-lint 11 --n-registry 120 --n-lint-rich 300 --seed 20261216`, но в манифесте нет поля `argv/command`.
  * Имена: `build_abstain.py:260` пишет `abstain_train.jsonl`, `build_r4_extra.py:122` — `r4_extra.jsonl`, `clean_split.py:47-53` — `*_clean.jsonl`; манифест `manifest_r4_extra.json:14` даёт sha `4b01852d…` (raw), а потребляемый `r4_extra_clean.jsonl` в `manifest_clean.json` имеет sha `fa372065…`; v1 (131 строка, sha `39e3d418…` по ADR-019:230) отдельного манифеста не имеет и текущим генератором не воспроизводится.
* Инцидент уже был: s31337-t5c обучился на 3872 строках (r4_extra v2 = 431) вместо 3572 (v1 = 131), потому что `r4_extra_clean.jsonl` перезаписали поверх до старта; NaN, eval 0/131 (`docs/adr/ADR-019-...md:224-231`). Защита от NaN добавлена, **защиты от подмены данных/версии нет**.
* `chain_after_repl.sh` упомянут в ADR-019:232 как звено TUNE-5c v1 для третьего сида, но `training/chain_after_repl.sh` в дереве отсутствует (как и per-seed `training/results/ax199_abstain_s31337-t5cv1.json`).
* `training/results/replicate_t5c_summary.md:48-50` фиксирует OOD-протокол prefill и дубли carve-out; уникальных промптов 90, а не 131/87.

### Что сделать

1. Зафиксировать версии extras как отдельные файлы (`*_v1.jsonl`, `*_v2.jsonl`) и передавать в `--extra-data` явные версии; в манифестах писать `argv`, `sha256`, `n_total`, `n_null`, `version` и `source_commit`.
2. В `ax_sft.py::read_rows` (и в `watch_spark_then_sft.sh`) валидировать sha256/row-count против манифеста до старта обучения; при расхождении — стоп. Это дешёвая страховка от повтора инцидента 3872≠3572.
3. Опубликовать одну воспроизводимую команду сборки extras (явные флаги) или добавить `training/build_extras.sh` с sha-проверкой; вернуть/закоммитить `chain_after_repl.sh` или удалить ссылку из ADR.
4. Если политика AD-7 (данные вне git) сохраняется — в артефакт «под ключ» должен входить tarball/чек-лист с sha256 этих файлов на хосте, иначе чистый checkout не воспроизводит TUNE-5c/TUNE-6.

## 3. T3 — у 199M-модели нет контура поставки и сервинга (критично для «под ключ»)

### Факты

* **Артефакт без манифеста.** `training/ax_sft.py:304-309` сохраняет `pickle.dump(... .pkl)` и JSON с параметрами запуска (`ckpt, epochs, lr, seed, bs, max_seq, extra_data, think_mix, lr_schedule`). Нет `sha256` весов, `tokenizer_sha256`, `config_sha256`, `data_manifest_sha256[]`, `stack.uv.lock_sha256`, нет `manifest.json`/`current.yaml`. Требование: `docs/spec/component-model.md:58` («Артефакт без манифеста не существует») и `:63` (sha256 весов, `current.yaml`, откат). `ARTIFACT_BACKEND` требует ровно эти поля (`packages/mcp-server/src/mcp_server/backends/artifact.py:19-25,42-55`) — для `.pkl` их взять неоткуда.
* **Сервинг только для 32M PyTorch.** `training/serve.py:2,18,23,96-105`: импортирует `torch` и `sft as SFT` (PyTorch-скелет 32M), грузит `SFT.load_base()` и `training/runs/<run>.pt`, объявляет модель `jev-slm-32m-sft-...`. Поиск по `serve.py`: нет `pkl`, `arch195`, `ax199`, `prefill`. В `packages/**`, `integrations/**`, `deploy/**` нет ссылок на `ax199`/`arch195`/`ax_sft` (проверено скриптом).
* **MCP/OpenAI-адаптер пуст.** `packages/mcp-server/src/mcp_server/backends/artifact.py:69-79` честно кидает `ModelUnavailable("адаптер артефакта ... не подключён")`; `packages/slm/src/slm/api/` (на который ссылается `integrations/gigacode/README.md:16` как `python -m slm.api.openai_compat`) отсутствует; в `packages/slm/src/slm/` только `config.py, model.py, registry.py, tokenizer.py, train.py`.
* **Архитектурный конфликт стека.** arch195m — JAX-модель из `/home/roman/axiom` (`ax_sft.py:2,22,27-31,40-43`: `config-arch195m.json`, `jax 0.11.2`), KDA+MLA+LatentMoE+AttnRes (ADR-019 заголовок). В контуре поставки PyTorch-модель — GQA+SwiGLU (`packages/slm/src/slm/model.py:3,282,336`), MoE вне области v1 (`docs/spec/component-model.md:11`), тип `pre-RMSNorm + RoPE + GQA + SwiGLU` (`:19`). `docs/spec/stack-tradeoffs.md:30,51,57-59`: JAX — исследовательский трек; сервинг JAX-модели требует своего сервера или экспорта и нарушает AD-17; «мост между контурами — данные, рецепт и золотые логиты; никаких рантайм-артефактов между стеками».
* **Протокол оценки не отражён в сервинге.** Канонический замер идёт с prefill `'<think>\n\n</think>\n'` (`training/eval_abstain_seed.sh:11-13`, `ax_eval.py:46-47`), а "turnkey" сервинг такого параметра не имеет; без него поведение другое: s2027-t5c 0.840 против 0.908, r4 10/16 против 6/16 (ADR-019:246); на уникальных промптах no-prefill Δ +6.3 п.п. [-1.1; +13.7] против prefill +14.1 [+8.1; +20.4] (`replicate_t5c_summary.md:65-66`). Кроме того, `training/serve.py:58-82` не умеет SSE-стриминг/tool_calls, тогда как сценарий A требует SSE, `tool_calls`, `usage` и ошибки 4xx/5xx (`docs/spec/gigacode-integration.md:27-31,85`).

### Что сделать (нужно решение владельца/архитектора)

1. Выбрать контур поставки для «под ключ»:
   * **(A)** отдельный JAX-сервер для arch195m (`net.infer.generate_fast`) + явное исключение AD-17 (ADR) + OpenAI-совместимая обёртка (SSE/tool_calls/usage/лимиты) и prefill-паритет с eval;
   * **(B)** перенос/экспорт arch195m в PyTorch-контур `packages/slm` — но для KDA/MLA/MoE/AttnRes в `slm` нет реализации и нет конвертера весов (stack-tradeoffs:57-59); это отдельный крупный проект;
   * **(C)** «под ключ» модель — из PyTorch-семейства `packages/slm` (не arch195m), а 199M-линия остаётся исследовательской.
2. Для выбранного пути выпустить `manifest.json` артефакта (`weights_sha256`, `tokenizer_sha256`, `config_sha256`, `data_manifest_sha256[]`, `stack.uv.lock_sha256`, `base.license`, `model_id`, `checkpoint_date`, `data_mix_id`, `decoding`, `prompt_template_version`, `prefill`), эталонный `current.yaml` и инструкцию запуска/отката.
3. Реализовать адаптер `ArtifactBackend.generate`/отдельный сервер (сейчас всегда `ModelUnavailable`) и прогнать smoke: `/v1/models`, `/v1/chat/completions` (SSE+tool_calls+usage), ошибки 413/503, проверка `max_seq_len`, детерминизм greedy.
4. Если сервинг/приёмка остаются под prefill — зашить prefill в серверный шаблон и тест паритета «серверный ответ = ax_eval на тех же pkl»; если нет — переоценить TUNE-5c/TUNE-6 без prefill и принять решение по serve-skew (NFR-013).

## 4. T4 — «под ключ» принимается не по целевому бенчмарку ArchSpine (высоко)

### Факты

* `docs/plans/archspine_bench.json` содержит `meta.n=67` (`A gate_triage 5, B rule_explain 12, C model_show 12, D cli_pick 8, E impact 10, F significance 10, G code_locate 10`) и 6 типов чекеров (`set_match 15, fields_match 12, json_fields_and_set 12, exact_field 10, file_line 10, run_and_compare 8`).
* Поиск по всем `.py/.sh` репозитория: `archspine_bench` встречается только в `docs/plans/build_masked_j.py`, `docs/plans/build_archspine_bench.py`, `docs/plans/j_volume_analysis.py` — **нет ни раннера, ни результатов** (в `training/`, `evals/`, `packages/`, `scripts/`).
* `docs/plans/ARCHSPINE-MODEL-20261213.md:44-50` называет 67 задач бенчмарком с автоматической проверкой; `docs/plans/OWN-MODEL-PLAN-20261214.md:12-22` фиксирует вехи M0–M3 и пороги (F accuracy ≥0.85, ноль ошибок Critical→Fast, D ≥0.75; M2 id ≥0.80, выдуманных ≤0.03, E Jaccard ≥0.6; M3 recall ≥0.75 и т.д.). Ни одна из этих метрик сейчас не измерена.
* Единственная текущая приёмка SFT — carve-out: 131 строка = 100 r2 + 16 r4 + 15 r9 (`sft_carveout.jsonl`), но уникальных id 119, уникальных нормализованных промптов **90**, а по lint — 10 строк / **6 уникальных** промптов (подтверждено пересчётом; `replicate_t5c_summary.md:50,204`). Это не те 67 задач ArchSpine и не репрезентативная выборка по семьям A–G.

### Что сделать

1. Написать раннер `training/eval_archspine_bench.py` (или аналог) с prompt-адаптером под 7 семейств и 6 типов чекеров; прогнать финальную модель и baseline (правила / 32M / LoRA, если есть) с per-item JSON и sha256 ответов.
2. Приёмку «под ключ» сформулировать в терминах M1–M3 на бенчмарке + carve-out (уникальные промпты, оба протокола) + smoke сервинга; зафиксировать протокол до прогона.
3. Дубли carve-out (131→90 уникальных) учитывать в отчётах: для значимых выводов считать по уникальным промптам; n=90 всё равно мал — доверять CI.

## 5. T5 — TUNE-6: известные дыры в r4-генераторе и протоколе (средне)

### Факты

* В carve-out 2 задачи (021/lint, 032/lint по `training/results/r4_lint_analysis.md`) содержат в lint-JSON `rule: dup_ad_id`; в обучающих генераторах `training/augment2.py:62` и `training/build_r4_extra.py:68` встречается только `duplicate_id`; `dup_ad_id` в них отсутствует (проверено скриптом).
* `r4_lint_rich` в `training/build_r4_extra.py` (строка с `"task": {... "fixture": None}`) оставляет `fixture=None`; `sim.verify_r4` (`evals/archspine-sim/v1/sim.py:34-36,117-118`) упадёт с `TypeError` при попытке использовать `r4_extra` как eval-набор (пока это только train-данные).
* `r4_lint_analysis.md` §3: под prefill lint `0/10`, под no-prefill `4/10`; «prefill убивает lint полностью … для lint нужен think-режим». Канонический guard r4 (`≥8/16`) считается под prefill (`ADR-019:201-202`, watcher `PREFILL=1`). TUNE-6 (`post_repl.sh:6`, 3872 строки, r4_extra v2) стартует именно в этом конфликте: даже при улучшении lint-навыка prefill-метрика может оставить r4 < 8 и снова дать TUNE, хотя no-prefill будет выше.
* В `watch_spark_then_sft.sh:45` оценка финальных сидов жёстко `PREFILL=1`, т.е. если сервинг будет без prefill (естественный режим), финальная приёмка и прод не совпадут.

### Что сделать

1. До запуска TUNE-6 (если ещё не поздно) добавить в `r4_lint_rich` вариант `dup_ad_id` (и, желательно, `task.fixture` с excerpt или пометку, что eval-путь не поддерживается), иначе 2/10 lint-задач остаются вне обучающего распределения.
2. Зафиксировать один режим для вердикта и для сервинга. Если прод без prefill — пересчитать guard'ы TUNE-6 без prefill и явно указать это в ADR; если прод с prefill — принять, что r4-lint под prefill слаб, и не гонять TUNE-6 ради lint под prefill (или оценивать r4 в think-режиме отдельно, как рекомендует r4_lint_analysis §5.2).
3. Не менять пороги post hoc; при TUNE-6 фиксировать оба числа (prefill/no-prefill) и уникальные промпты.

---

## 6. Числовая проверка (сводка)

| Утверждение | Значение | Источник/проверка |
|---|---|---|
| TUNE-5c carve-out prefill, среднее 3 сидов | `(108+119+114)/3 = 113.67/131 = 0.868` | `replicate_t5c_summary.md:27-32` |
| TUNE-5c control prefill, среднее | `(91+88+87)/3 = 88.67/131 = 0.677` | там же `:27-32` |
| Δ carve-out | `+19.1 п.п. [+13.5; +24.9]` | `:44` |
| TUNE-5c abstain, среднее | `(15+18+17)/3 = 16.67/18 = 0.926`; control `(12+2+6)/3=6.67/18=0.370` | `:38` |
| r4_findings, среднее | `6.0/16 = 0.375 < 8/16` → TUNE | `:42,194` |
| carve-out уникальные | 131 строк → 119 уник. id → 90 уник. нормализованных промптов; lint 10 строк → 6 промптов | пересчёт + `:50,204` |
| Watcher state keys | `recipe_extra_for_final` в JSON vs `extra_for_final` в скрипте; `lr_schedule_for_final` нет | `watch_spark_then_sft.sh:34,36`; `ax199_abstain_final.json:4` |
| build_abstain дефолт vs манифест | `7×70+24+4×75=814` против `604` (`n_per_cat 40`) | `build_abstain.py:176`; `manifest_abstain.json:14,35` |
| r4_extra v2 | manifest raw sha `4b01852d…` (431) vs clean sha `fa372065…` (431); v1 131 sha `39e3d418…` без манифеста | `manifest_r4_extra.json:14`; `manifest_clean.json`; ADR-019:230 |
| bench 67 | 7 семейств, 6 типов чекеров, 0 раннеров/результатов | `docs/plans/archspine_bench.json`; grep |

## 7. Ограничения

* GPU/GB10/4080 и `/home/roman/axiom`, `/home/roman/gb10-shared` из песочницы недоступны (см. q-13); поэтому проверены только файлы worktree и числа в артефактах. Реальные прогоны не запускались.
* Статус претрейна на 1658 и наличие ckpt на хосте не проверялись; утверждения о watcher — статические (по скрипту и state-файлу).
* Некоторые файлы (`training/runs/*.json` per-task, `training/data/*clean*.jsonl` для extras) gitignored и в worktree отсутствуют — это само по себе находка T2; числа TUNE-5c взяты из закоммиченного свода `replicate_t5c_summary.md/json`.

## 8. Проверка

```bash
python3 reports/swarm/turnkey-training-check.py
# ожидается: OK: ... / exit 0 на снимке HEAD 60606e1
```

Скрипт проверяет: рассинхрон ключей watcher/state; устаревание вердикта и числа свода TUNE-5c; отсутствие data-файлов и несовпадение дефолтов генераторов/манифестов; отсутствие sha-проверки в `ax_sft.read_rows`; отсутствие `.pkl`/архитектуры arch195m в сервинге и наличие `ModelUnavailable` в artifact backend; отсутствие модуля `slm.api`; bench-ссылки без раннера; счётчики carve-out (131/119/90, lint 10/6, `dup_ad_id` ×2); `fixture=None` в `r4_lint_rich`.
