# Под ключ для ArchSpine: adversarial-аудит цепочки «улучшить обучение → финальная модель»

Дата: 2026-12-16. Роль: `web-scout` (adversarial). Снимок: HEAD `61c4e9c` (повторная проверка ADR-177; первичный аудит был на `60606e1`).
Запрос владельца: «запусти рой и улучши обучение чтобы получить под ключ модель для ArchSpine».
Метод: только чтение репозитория, арифметика/статические проверки и fail-fast тесты валидатора на временных каталогах; GPU и доска не менялись, запись только в `reports/swarm/`.
Воспроизводимая проверка: `python3 reports/swarm/turnkey-training-check.py` (все утверждения ниже проверяются скриптом; на этом снимке — `OK`, exit 0).
Повторная проверка ADR-177: находка finding-42 (T1) **закрыта** — контракт рецепта watcher ↔ STATE исправлен и проверен; T2–T4 закрыты частично, T5 без изменений.

## 0. Краткий вердикт повторной проверки: finding-42 закрыт; остаются 4 темы (T2–T4 частично, T5 открыта)

1. **T1 / finding-42 — ЗАКРЫТ (ADR-177).** Единый контракт ключей STATE ↔ watcher реализован: `recipe_extra_for_final` (legacy `extra_for_final` поддержан), обязательные `lr_schedule_for_final ∈ {const,cosine}` и `think_mix_for_final`; `final_recipe_check.py --require-files` даёт fail-fast exit 4 (STOP, нет LR, пустой extra без `recipe_is_base`, нет файла данных); молчаливый fallback на const/пустой extra убран. STATE обновлён решением архитектора A3 (ADR-019 Am.57): TUNE-6 — `abstain_train_clean.jsonl` + `r4_extra_clean.jsonl` (v2), `cosine`, `think_mix 0.5`; старый STOP — в history; горизонт/комментарии — ckpt1658. Детали и остаточные замечания — §1.
2. **T2 / finding-43 — частично закрыто.** Дефолты генераторов теперь воспроизводят манифесты (`build_abstain --n-per-cat 40` → 604; `build_r4_extra --n-lint 11 --n-registry 120 --n-lint-rich 300` → 431), `read_rows` делегирует в `training/data_manifest_guard.py` и падает до обучения при sha256/row-count mismatch (`AXIOM_STRICT_MANIFEST=1`), отпечатки `data_files` пишутся в run-JSON. Остаётся: extras по-прежнему gitignored и отсутствуют в worktree (`--require-files` в чистом дереве = exit 4), версии/argv в манифестах не зафиксированы, `chain_after_repl.sh` отсутствует.
3. **T3 / finding-44 — частично закрыто.** `ax_sft.py` после `.pkl` пишет `<out>.pkl.manifest.json` (`training/artifact_manifest.py`: `model_id`, `weights_sha256`, `checkpoint_date`, `data_mix_id`, `tokenizer_sha256`, `config_sha256`, `data_manifest_sha256[]`, `data_files`, `base`, `stack`, `eval_after`). Контур поставки 199M не выбран: `serve.py` — только PyTorch-32M `.pt`, `ArtifactBackend` всегда `ModelUnavailable`, `slm.api.openai_compat` отсутствует, JAX-сервинг нарушает AD-17.
4. **T4 / finding-45 — частично закрыто.** Раннер `training/eval_archspine_bench.py` написан и прогнан: gold-selftest 67/67, rules-baseline 57/67 = 0.8507 (M1 PASS, M2 FAIL из-за E 0/10, M3(A) PASS). Приёмка финальной модели на bench не проведена; дефекты самого bench (G-префикс 10/10, C `min_match=2` при `|related|<2` у 7/12, E `affected[:15]` 10/10) остаются (finding-50).
5. **T5 / finding-46 — без изменений.** В carve-out 2 задачи с `dup_ad_id`, генераторы умеют только `duplicate_id`; `r4_lint_rich` оставляет `fixture=None`; prefill-протокол даёт lint 0/10 против 4/10 без prefill, а watcher считает финал под `PREFILL=1`.

---

## 1. T1 (finding-42) — ЗАКРЫТ повторной проверкой (ADR-177, HEAD 61c4e9c)

### Что исправлено (проверено скриптом и запуском валидатора)

* `training/results/ax199_abstain_final.json` (`decided_at: 2026-12-16T05:45Z`) — единый контракт ключей: `verdict: "TUNE"`, `recipe_extra_for_final: ["abstain_train_clean.jsonl","r4_extra_clean.jsonl"]`, `lr_schedule_for_final: "cosine"`, `think_mix_for_final: 0.5`; старая запись STOP (`2026-12-15T09:25Z`, пустой extra, `ckpt1570`) сохранена в `history`; `next` переписан на ckpt1658.
* `training/watch_spark_then_sft.sh`:
  * комментарий про горизонт 1658 (1570 убран), `FINAL="$RUN_DIR/checkpoints/step-00001658"`;
  * перед стартом SFT: `python3 training/final_recipe_check.py --require-files "$STATE" training/data`; при ошибке — `log ...; exit 4` (fail-fast, без молчаливого отката на const/пустой extra);
  * `EXTRA/LRS/TMIX` читаются из вывода валидатора (`sed`), старые выражения `d.get('extra_for_final')` / `d.get('lr_schedule_for_final')` удалены;
  * `run_one` передаёт `CKPT="$FINAL" EXTRA="$ex" PREFIX="$pre" THINK_MIX="$TMIX" LR_SCHED="$LRS"`; контроль: `run_one "$s" ax199-ctrl "" ...` — тот же cosine/think_mix, без extra.
* `training/final_recipe_check.py` (новый, stdlib): fail-fast — отсутствие/невалидность `lr_schedule_for_final` (≠ `const|cosine`), отсутствие `think_mix_for_final`, `verdict=STOP`, пустой extra без явного `recipe_is_base=true`, отсутствие файла данных при `--require-files`; legacy-ключ `extra_for_final` поддержан. На текущем STATE без `--require-files`: `EXTRA=abstain_train_clean.jsonl,r4_extra_clean.jsonl`, `LRS=cosine`, `TMIX=0.5`, exit 0.
* Решение по рецепту: ADR-019 «Обновление 2026-12-16 05:45 UTC — финальный рецепт ckpt1658: стек TUNE-6 (решение архитектора, A3)» — TUNE-6 (cosine + abstain v4 + `r4_extra_clean.jsonl` v2, 431; n_train 3872), TUNE-5c v1 → history/superseded; `r4_extra_v3` отклонён (кандидат TUNE-7).
* Тесты: `training/test_final_recipe_and_manifest.py` — 7/7 PASS локальным runner'ом (включая `test_final_state_contract_and_watcher` и все fail-fast кейсы `final_recipe_check`).

### Остаточные замечания (не блокируют закрытие finding-42)

1. `state.next` всё ещё называет `r4_extra_clean_v1.jsonl`, тогда как `recipe_extra_for_final` — v2 `r4_extra_clean.jsonl` (документный дрейф; watcher читает только `recipe_extra_for_final`). Поправить при следующей правке state.
2. В worktree нет per-seed артефакта TUNE-6 (`training/results/ax199_abstain_s1337-t6.json`; `training/runs/` gitignored): числа решения A3 (carve-out 0.908 = 119/131, r4 15/16) подтверждены записью ADR/state, но не закоммиченным прогоном — сверить на хосте / закоммитить.
3. В чистом worktree `--require-files` ожидаемо падает (exit 4: нет `abstain_train_clean.jsonl`/`r4_extra_clean.jsonl`, см. §2); watcher должен запускаться там, где файлы данных есть — это и есть fail-fast, а не регресс.

### Проверка закрытия

```bash
python3 reports/swarm/turnkey-training-check.py   # exit 0, секция T1: 36 OK + 2 WARN
python3 training/final_recipe_check.py \
  training/results/ax199_abstain_final.json training/data   # EXTRA=... LRS=cosine TMIX=0.5, exit 0
```

## 2. T2 (finding-43) — частично закрыто: манифест-гвард и дефолты генераторов, но extras вне git

### Что исправлено (проверено скриптом)

* `training/build_abstain.py:177`: дефолт `--n-per-cat 40` = `manifest_abstain.json` (`n_per_cat 40`, `n_total 604`; `24 + 7×40 + 4×75 = 604`).
* `training/build_r4_extra.py:90-92`: дефолты `--n-lint 11 --n-registry 120 --n-lint-rich 300` = `manifest_r4_extra.json` (`by_kind {lint 11, registry 120, lint_rich 300}`, 431, sha `4b01852d…`).
* `training/ax_sft.py::read_rows` → `training/data_manifest_guard.py`: сверяет sha256 и число строк с `manifest_clean.json` / `manifest_extra_files.json`, падает `RuntimeError manifest sha256/row-count mismatch` ДО обучения; `AXIOM_STRICT_MANIFEST=1` запрещает файлы без записи в манифесте; отпечатки `data_files` пишутся в run-JSON (`res["data_files"]`).
* `manifest_clean.json` содержит extras: `abstain_train_clean.jsonl` (604, sha `89dd9334…`), `r4_extra_clean.jsonl` (431, sha `fa372065…`); raw vs clean sha различаются (`4b01852d` vs `fa372065`).

### Что остаётся

* Файлы `abstain_train_clean.jsonl`, `r4_extra_clean.jsonl`, `r4_extra_clean_v1.jsonl` игнорируются `training/.gitignore:4` (`data/*.jsonl`) и в worktree отсутствуют: `final_recipe_check.py --require-files` в чистом дереве ожидаемо даёт exit 4; на хосте watcher обязан найти эти файлы до старта SFT. Манифесты `manifest_abstain.json`, `manifest_r4_extra.json`, `manifest_clean.json` отслеживаются.
* `run_abstain_seed.sh`, `replicate3.sh`, `post_repl.sh` по-прежнему передают в `--extra-data` имена без явной версии (`r4_extra_clean.jsonl`); в манифестах нет `argv`/`command`/`source_commit`; v1 (131, sha `39e3d418…`) отдельного манифеста не имеет.
* `chain_after_repl.sh` упомянут в ADR-019:232 как звено TUNE-5c v1 для третьего сида, но `training/chain_after_repl.sh` в дереве отсутствует (как и per-seed `ax199_abstain_s31337-t5cv1.json`).
* Инцидент 3872 vs 3572 (r4_extra v1→v2 поверх, NaN, eval 0/131) документирован в ADR-019:224-231; NaN-гард и manifest-guard закрывают повтор, но версии файлов по-прежнему не заморожены.
* `training/results/replicate_t5c_summary.md:48-50` фиксирует OOD-протокол prefill и дубли carve-out; уникальных промптов 90, а не 131/87.

### Что сделать

1. Хранить extras воспроизводимо: версионированные файлы в git/архиве с sha256 либо `manifest_extra_files.json` с `argv`, `n`, `sha256`, `version`, `source_commit`.
2. Передавать в `--extra-data` явные версии (`*_v1.jsonl`/`*_v2.jsonl`) и заморозить v1/v2.
3. Опубликовать одну воспроизводимую команду сборки extras (`build_extras.sh` с sha-проверкой) и вернуть/закоммитить `chain_after_repl.sh` или удалить ссылку из ADR.
4. Если политика AD-7 (данные вне git) сохраняется — в артефакт «под ключ» должен входить tarball/чек-лист с sha256 этих файлов на хосте.

## 3. T3 (finding-44) — частично закрыто: манифест артефакта есть, контура поставки/сервинга 199M нет

### Что исправлено (проверено скриптом)

* `training/artifact_manifest.py` (новый, stdlib) + `training/ax_sft.py:314-324`: после `pickle.dump` пишется `<out>.pkl.manifest.json` с обязательными `model_id`, `weights_sha256`, `checkpoint_date`, `data_mix_id`, `tokenizer_sha256` и дополнительными `config_sha256`, `data_manifest_sha256[]`, `data_files`, `base`, `stack`, `eval_after`; `REQUIRED_MANIFEST_FIELDS` совпадают с `packages/mcp-server/src/mcp_server/backends/artifact.py:17`.
* Остаточный риск: ошибка записи манифеста в `ax_sft.py` ловится и логируется `WARNING` (`artifact_manifest_error`), `.pkl` при этом остаётся без манифеста — стоит сделать запись обязательной.

### Что остаётся (критично для «под ключ»)

* **Сервинг только для 32M PyTorch.** `training/serve.py:18,96-97,104`: `torch`, `SFT.load_base()`, `training/runs/<run>.pt`, модель `jev-slm-32m-sft-...`; нет `pkl`/`arch195`/`ax199`/`prefill`. В `packages/`, `integrations/`, `deploy/`, `scripts/` ссылок на `ax199`/`arch195`/`ax_sft` нет (проверено скриптом).
* **MCP/OpenAI-адаптер пуст.** `packages/mcp-server/src/mcp_server/backends/artifact.py:75-79` всегда кидает `ModelUnavailable`; `packages/slm/src/slm/api/` (`slm.api.openai_compat` из `integrations/gigacode/README.md:16`) отсутствует.
* **Архитектурный конфликт стека.** arch195m — JAX-модель (KDA+MLA+LatentMoE+AttnRes; `ax_sft.py:28,32,43` — `/home/roman/axiom/net/config-arch195m.json`, внешний токенизатор `/home/roman/gb10-shared/tokenizer-v4-48k/tokenizer.json`). Контур поставки `packages/slm` — GQA+SwiGLU (`model.py:3,336`), MoE вне v1 (`component-model.md:11,19`); `stack-tradeoffs.md:51,57-59`: JAX — исследовательский трек, сервинг JAX-модели нарушает AD-17, мост между стеками — только данные/рецепт/логиты.
* **Протокол.** Канонический eval идёт с prefill (`eval_abstain_seed.sh:13`, `PARG=(--prefill $'<think>\n\n</think>\n')`), у сервинга prefill-параметра нет; `serve.py` не умеет SSE/tool_calls/usage.

### Что сделать (нужно решение владельца/архитектора)

1. Выбрать контур поставки для «под ключ»:
   * **(A)** отдельный JAX-сервер для arch195m + явное исключение AD-17 (ADR) + OpenAI-совместимая обёртка (SSE/tool_calls/usage/лимиты) и prefill-паритет с eval;
   * **(B)** перенос/экспорт arch195m в PyTorch-контур `packages/slm` (нет реализации KDA/MLA/MoE/AttnRes и конвертера весов — отдельный крупный проект);
   * **(C)** «под ключ» модель — из PyTorch-семейства `packages/slm` (не arch195m), а 199M-линия остаётся исследовательской.
2. Для выбранного пути выпустить `manifest.json`/`current.yaml` (`stack.uv.lock_sha256`, `base.license`, `decoding`, `prompt_template_version`, `prefill`), реализовать адаптер `ArtifactBackend.generate`/сервер и прогнать smoke: `/v1/models`, `/v1/chat/completions` (SSE+tool_calls+usage), ошибки 413/503, `max_seq_len`, greedy-детерминизм.
3. Зашить prefill в серверный шаблон и тест паритета «серверный ответ = ax_eval на тех же pkl» либо переоценить TUNE-5c/TUNE-6 без prefill (serve-skew, NFR-013).

## 4. T4 (finding-45/50) — частично закрыто: раннер и базовый замер есть, приёмка модели не проведена

### Что исправлено (проверено скриптом)

* Новый раннер `training/eval_archspine_bench.py` (7 семейств, 6 чекеров, per-item JSON+sha256, режимы `--predictions/--serve-url/--rules-baseline/--gold-selftest/--execute-commands`) и тест `training/test_archspine_bench.py`.
* Результаты в `training/results/`:
  * `archspine_bench_gold_selftest` — **67/67 = 1.0000**;
  * `archspine_bench_rules_baseline` (spine CLI, без ML) — **57/67 = 0.8507** (A 5/5, B 12/12, C 12/12, D 8/8, E 0/10, F 10/10, G 10/10); вехи: **M1 PASS**, **M2 FAIL** (id_acc 0.7727, E Jaccard 0.2206), **M3(A) PASS**.
* `docs/plans/archspine_bench.json`: 67 задач, 7 семейств (A5 B12 C12 D8 E10 F10 G10), 6 типов чекеров (`set_match 15, fields_match 12, json_fields_and_set 12, exact_field 10, file_line 10, run_and_compare 8`). Ссылки на bench: 3 файла `docs/plans/` + `training/eval_archspine_bench.py` + `training/test_archspine_bench.py`.

### Что остаётся

* Приёмка финальной SFT-модели (и 32M-поставки) на 67 задачах не проведена; M2 не пройден даже rules-baseline.
* Дефекты самого bench (finding-50, вне границ `training/**`): G-01..G-10 `expected.file` с префиксом `docs/plans/` (10/10; без префикса файлы существуют), C `min_match=2` при `|related|<2` у 7/12 (C-01,03,04,06,07,09,11), E `expected.affected` обрезан до 15 при 68 фактических (10/10; J=15/68=0.2206 → 0/10). Раннер нормализует G/C, E не подгоняет.
* Единственная текущая приёмка SFT — carve-out 131 строка = 100 r2 + 16 r4 + 15 r9, уникальных id 119, нормализованных промптов 90, lint 10 строк / 6 уникальных промптов (`replicate_t5c_summary.md:50,204`). Это не 67 задач ArchSpine и не репрезентативная выборка A–G; n=90 мал — доверять CI.

### Что сделать

1. Решить по дефектам bench (expected=full affected / recall@15 / top-k; G и C в генераторе), не меняя пороги post hoc.
2. Прогнать финальную модель на bench (M1–M3) и carve-out (уникальные промпты, оба протокола) с per-item JSON и sha256; зафиксировать протокол до прогона.

## 5. T5 (finding-46) — TUNE-6: известные дыры в r4-генераторе и протоколе (средне; без изменений)

Повторная проверка 2026-12-16: TUNE-6 (`r4_extra_clean.jsonl` v2) уже выбран финальным рецептом (ADR-019 Am.57, §1), но перечисленные ниже дыры генератора r4 и протокола оценки не закрыты.

### Факты

* В carve-out 2 задачи (021/lint, 032/lint по `training/results/r4_lint_analysis.md`) содержат в lint-JSON `rule: dup_ad_id`; в обучающих генераторах `training/augment2.py:62` и `training/build_r4_extra.py:68` встречается только `duplicate_id`; `dup_ad_id` в них отсутствует (проверено скриптом).
* `r4_lint_rich` в `training/build_r4_extra.py` (строка с `"task": {... "fixture": None}`) оставляет `fixture=None`; `sim.verify_r4` (`evals/archspine-sim/v1/sim.py:34-36,117-118`) упадёт с `TypeError` при попытке использовать `r4_extra` как eval-набор (пока это только train-данные).
* `r4_lint_analysis.md` §3: под prefill lint `0/10`, под no-prefill `4/10`; «prefill убивает lint полностью … для lint нужен think-режим». Канонический guard r4 (`≥8/16`) считается под prefill (`ADR-019:201-202`, watcher `PREFILL=1`). TUNE-6 (`post_repl.sh:6`, 3872 строки, r4_extra v2) стартует именно в этом конфликте: даже при улучшении lint-навыка prefill-метрика может оставить r4 < 8 и снова дать TUNE, хотя no-prefill будет выше.
* В `watch_spark_then_sft.sh:52` оценка финальных сидов жёстко `PREFILL=1`, т.е. если сервинг будет без prefill (естественный режим), финальная приёмка и прод не совпадут.

### Что сделать

1. До следующего прогона (TUNE-7/v3) добавить в `r4_lint_rich` вариант `dup_ad_id` (и, желательно, `task.fixture` с excerpt или пометку, что eval-путь не поддерживается), иначе 2/10 lint-задач остаются вне обучающего распределения.
2. Зафиксировать один режим для вердикта и для сервинга. Если прод без prefill — пересчитать guard'ы без prefill и явно указать это в ADR; если прод с prefill — принять, что r4-lint под prefill слаб, и оценивать r4 в think-режиме отдельно (r4_lint_analysis §5.2).
3. Не менять пороги post hoc; на финальной репликации TUNE-6 (ckpt1658) фиксировать оба числа (prefill/no-prefill) и уникальные промпты.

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
| Контракт рецепта (finding-42, ЗАКРЫТ) | STATE: `recipe_extra_for_final` (abstain v4 + r4_extra v2), `lr_schedule_for_final=cosine`, `think_mix_for_final=0.5`, `verdict=TUNE`; watcher: `final_recipe_check.py --require-files`, fail-fast exit 4, без fallback | `ax199_abstain_final.json`; `watch_spark_then_sft.sh`; `final_recipe_check.py` |
| TUNE-6 (решение A3) | заявлено carve-out 0.908 (119/131), r4 15/16 на s1337; per-seed артефакт в worktree отсутствует (WARN) | ADR-019 Am.57; `ax199_abstain_final.json` |
| build_abstain дефолт vs манифест | исправлено: `24+7×40+4×75=604` = `n_total 604` (`n_per_cat 40`) | `build_abstain.py:177`; `manifest_abstain.json` |
| build_r4_extra дефолты | исправлено: 11/120/300 = `by_kind` манифеста, 431, sha `4b01852d…` | `build_r4_extra.py:90-92`; `manifest_r4_extra.json` |
| r4_extra v2 | manifest raw sha `4b01852d…` (431) vs clean sha `fa372065…` (431); v1 131 sha `39e3d418…` без манифеста | `manifest_r4_extra.json`; `manifest_clean.json`; ADR-019:230 |
| bench 67 | 7 семейств, 6 чекеров; раннер есть: gold 67/67, rules 57/67=0.8507 (M1 PASS, M2 FAIL, M3(A) PASS); дефекты bench G10/C7/E10 | `training/results/archspine_bench_*.{json,md}`; `docs/plans/archspine_bench.json` |

## 7. Ограничения

* GPU/GB10/4080 и `/home/roman/axiom`, `/home/roman/gb10-shared` из песочницы недоступны (см. q-13); поэтому проверены только файлы worktree и числа в артефактах. Реальные прогоны не запускались.
* Статус претрейна на 1658 и наличие ckpt на хосте не проверялись; утверждения о watcher — статические (по скрипту и state-файлу).
* Некоторые файлы (`training/runs/*.json` per-task, `training/data/*clean*.jsonl` для extras) gitignored и в worktree отсутствуют — это T2 и остаточное замечание §1: числа TUNE-5c взяты из закоммиченного свода `replicate_t5c_summary.md/json`, а числа TUNE-6 s1337 (0.908/15-16) — из записи ADR/state, per-seed артефакт в worktree не найден и требует сверки на хосте.

## 8. Проверка

```bash
python3 reports/swarm/turnkey-training-check.py
# ожидается: 2 WARN (state.next v1; нет per-seed TUNE-6 артефакта) / OK: finding-42 закрыт ... / exit 0 на снимке HEAD 61c4e9c
```

Скрипт проверяет: закрытие finding-42 (STATE-контракт TUNE-6 v2, cosine, think_mix 0.5; watcher вызывает `final_recipe_check.py --require-files` и fail-fast exit 4 без старого fallback; матрица fail-fast валидатора на временных файлах; ADR Am.57; числа свода TUNE-5c); T2 (дефолты генераторов = манифесты, `data_manifest_guard` sha/row-count fail-fast, отсутствие extras в worktree, `chain_after_repl.sh`); T3 (манифест артефакта есть, сервинг 32M `.pt`, `ModelUnavailable`, нет `slm.api`, arch195m вне контура поставки); T4 (раннер bench, gold 67/67, rules 57/67, M1/M2/M3, дефекты bench G10/C7/E10, счётчики carve-out 131/119/90, lint 10/6); T5 (`dup_ad_id` ×2, `fixture=None`, протокол prefill/no-prefill, TUNE-6).
