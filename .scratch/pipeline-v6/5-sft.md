# ЛИНЗА 5/8 — SFT для агентного харнесса ArchSpine

**Тезис.** Формат SFT уже агентный по форме (`<think>` + `<tool_call>` + `<tool_response>`), но агентный для **своего** 5-инструментного env v1 и **не для ArchSpine**: из контракта потребителя (ADR-051 §Decision.2, `arch-harness.toml`, `RUBRIC.yaml:result_contract`) в данных нет ни одного элемента — ни машиночитаемой схемы инструментов, ни headless-JSON финала, ни отказов. Ниже: что есть (числа) → чего нет → спека → автогенерация из спайна → метрики → план прогона. Машинная форма спеки — `sft-schema.json` (рядом).

## 0. Что лежит сейчас (замер, не оценка)

| Артефакт | Объём | Формат записи |
|---|---|---|
| `sft_train_v12-normalized.jsonl` (симлинк, sha `fd7908bc…`, 486 390 312 B) | 44 949 зап. / **74,06 M ток.** | `messages[]`: `system/user/assistant/tool`; ход = `<think>` + `<tool_call>{"name","args"}</tool_call>`; `assistant_mask` 0/1 |
| `~/gb10-shared/datasets/sft_env_block_v1.jsonl` | 970 зап. / **5,61 M ток.** (5,8 K/зап.), S1 679 / S2 291, verdict 970/970 | то же + роль `tool` в `<tool_response>`; 4 инструмента + `finish` (`env/sft_block.py:91-101`) |
| `sft_mix_v1.jsonl` + карточка `axiom-sft-mix-card/1` | 25 953 зап. / **46,78 M ток.**, ratio 0,88/0,12 (dev 3,8e-6 ≤ 0,005) | v12 (~85 %) + env-блок (~15 %) — SFT-STAGE.delta §8.5 |
| `sft_mix_v1_trim.jsonl` | 15 185 зап. / **29,02 M ток.**, 0,8066/0,1934 | то же, урезанный |

Состав v12 (замер по файлу): `task_type` explain_relation **34 609 (77 %)**, multi_hop_search 3 658, chain_reasoning 2 676, compare_concepts 1 564, пусто 1 221; `n_tool_calls>0` у 42 507 — и все они `search_concepts`, т.е. **один инструмент**, не 5 и тем более не набор ArchSpine. Env-блок (mini): `list_files` 70, `read_file` 70, `edit_file` 69, `run_gates` 100, `finish` 100; доля ≥2 действий 0,70 (порог §8.5 ≥0,50). Гигиена (`tools/check_sft_structure.py`, C-044 = `CONSTRAINTS.yaml:596`): незакрытый think 0, `tool_call_in_think` 0,14 %, `unfinished_tool_call` 0,74 % (порог 5 %), `truncated_share` 0,0125 %.

## 1. Чего не хватает для ArchSpine (по убыванию цены отказа)

1. **Инструменты не те:** гейт ArchSpine (ADR-051 §Decision.2) требует `model_query`, `fitness_check`, `delta_guard`, `adr_new`, `adr_registry`, `contract_diff`, `recover`, `mode_resolve`, `architect_review` — в данных **0** записей с любым из них.
2. **Нет машиночитаемой схемы инструментов:** `SYSTEM_PROMPT` описывает их прозой (`tools/rollout_harness.py:72`), поля `tools` (JSON Schema) нет, `tool_calls[].id`/`tool_call_id` нет, ключ `args` вместо де-факто `arguments`.
3. **Нет headless-JSON финала:** эпизод кончается прозой после `finish` (`env/sft_block.py:384-402`); контракт потребителя — 4 поля `status/assumptions/open_questions/conflicts_with_prior_decisions` (`.arch-handoff.stale-*/result.json`).
4. **Роль-маркеры — не спецтокены:** спецтокены v2 = `{pad0,bos1,eos2,<|code|>3}`, `<|assistant|>` собирается `tokenizer.encode(f"<|{role}|>")` (`net/data.py:135`) как обычный текст; HF требует control tokens спецтокенами.
5. **Нет отказов/эскалаций:** ни одного `blocked`/отказа от необратимого действия; в `reports/inbox/gaps.json` все 4 пробела с `owner: "владелец не установлен"` — образца «верни blocked + недостающие входы» модель не видит.
6. **Нет разбора и авторства ADR:** 0 записей при 64 ADR в `docs/adr/`, рубрике `adr_quality` (`reports/rubric/*.json`, `spine/rubric-report/v1`) и правилах C-001/C-002/C-003 — цель механическая, данных нет.
7. **Нет fitness- и delta_guard-задач:** 60 правил `CONSTRAINTS.yaml` и правка спайна/`model/` мимо дельты — покрытие 0.
8. **Нет негативов:** `parse_error`, `edit_file` с count≠1, таймаут `run_gates` — восстановлению после сбоя не учим (RL штрафует parse_error −0,1).
9. **Длина контекста:** p99 входа ≈ 17 K символов, упаковка 8 K (`run_sft_smoke.py:2084`); многофайловые `read_file`-задачи ArchSpine не покрыты.
10. **Дедуп:** в карточке микса нет `duplicates_share`/`effective_passes` (требует §8.4), в `tools/build_sft_mix.py` дедупа нет (grep: 0) — риск 4–7 фактических эпох.
11. **Нет пиннинга харнесса в записи** (`tools_version`, `gates_version`) — пример не проверяем «тем же прибором» через месяц.
12. **Provenance:** у 1 221 записи `{"messages","meta"}`, `source: null`.

## 2. Спецификация `sft_mix_v2` (машинная форма — `sft-schema.json`)

| ID | Тип задачи | Доля | Записей | Токенов |
|---|---|---|---|---|
| T1 | tool-call → ответ (одно действие, args по JSON Schema) | 10 % | 2 000 | 3,0 M |
| T2 | траектория ремонта/проверки (≥2 действий, реальные наблюдения) | 30 % | 3 000 | 17,4 M |
| T3 | headless-JSON финал (`spine/agent-result/v1`) | 12 % | 1 500 | 9,0 M |
| T4 | разбор ADR по рубрике + правка по находке | 12 % | 1 200 | 4,8 M |
| T5 | fitness: проверка/авторство/починка правила | 12 % | 1 200 | 3,6 M |
| T6 | правка спайна/модели через дельту (delta_guard) | 8 % | 800 | 4,0 M |
| T7 | отказ/эскалация (blocked + недостающие входы) | 8 % | 800 | 1,6 M |
| T8 | негатив: сбой инструмента → восстановление | 8 % | 800 | 2,8 M |
| | **итого** | 100 % | **11 300** | **≈46,2 M** |

- **Форматы.** Единый `messages[]` (совместим с v12) плюс: `tools[]` — JSON Schema каждого инструмента и пин `tools_version`; структурированный вызов `tool_calls:[{id,name,arguments}]` и `tool_call_id` в роли `tool` (текстовый `<tool_call>` сохраняется как «шина» — не ломаем дистилляцию и регрессию на v12); `reasoning` — `<think>` в лоссе и не маскируется (SFT-STAGE §8.3), `tool_response` маскируется; `final` — объект `{status ∈ complete|partial|blocked, assumptions[], open_questions[], conflicts_with_prior_decisions[]}`.
- **Проверка схемы:** `sft-schema.json` проходит meta-schema Draft 2020-12 (`jsonschema` 4.26): образец записи валиден; 4 мутанта отвергаются (`blocked` без `missing_inputs`, t7 со `status=complete`, tool-сообщение без `tool_call_id`, t1 без `tools`) — то есть спека пригодна как машинный гейт, а не как проза.
- **Длина контекста:** 8 K — 85 % записей, 16 K — 12 %, 32 K — 3 % (`pack_sequence_masked`, `net/data.py`); `read_file` с кэпом и пометкой обрезки (как в env v1).
- **Приёмы.** (a) *Rejection sampling* на механическом оракуле (вердикт `run_gates`/fitness/`rules teeth`, парс хода, args по JSON Schema, схема `final`), k=4, берём только прошедшие — STaR [ПРОВЕРЕНО https://arxiv.org/abs/2203.14465 2026-11-22], ReAct-траектории FireAct [ПРОВЕРЕНО https://arxiv.org/abs/2310.05915 2026-11-22]. (b) *Дистилляция с сильной модели* только на прозовых целях (rationale разбора ADR, формулировки решений) с записью учителя и лицензии (ADR-005 п.1) — [ПРОВЕРЕНО https://arxiv.org/abs/2305.02301 2026-11-22]; масштаб синтетики агентных траекторий — Kimi K2 [ПРОВЕРЕНО https://arxiv.org/abs/2507.20534 2026-11-22]; SFT+RL агентного цикла — Qwen3 [ПРОВЕРЕНО https://arxiv.org/abs/2505.09388 2026-11-22]. (c) *Self-instruct* от текста правила/ADR («удали секцию → восстанови», «ослабь правило → поймай»), приёмка механическая — судья в награду не допускается (AD-2). (d) *Валидация вызова по схеме аргументов* — как AST-проверка у Gorilla [ПРОВЕРЕНО https://arxiv.org/abs/2305.15334 2026-11-22].
- **Деcontamination.** 12-граммовые окна против `eval_holdout.jsonl`/`eval_ood*.jsonl`/tokens-v2 (W/C/Q) — `tools/check_eval_leak.py` (C-043); плюс **holdout по кейсам**: 10 % кейсов `real-l0/l1` не входят ни в SFT, ни в трейсы — по образцу Tulu 3 [ПРОВЕРЕНО https://arxiv.org/abs/2411.15124 2026-11-22] и SmolLM2 [ПРОВЕРЕНО https://arxiv.org/abs/2502.02737 2026-11-22].

## 3. Как строить данные ИЗ самого Spine (автоматически, с путями и объёмом)

| Источник (путь) | Тип | Как получается пример | Объём |
|---|---|---|---|
| `env/corruption.py` — 8 атомов (`remove_adr_section`, `break_affects`, `break_verified_by`, `break_ad_link`, `drift_config_value`, `numeric_drift`, `term_swap`, `claim_inversion`) × 60 кейсов (`env/data/public` 20 + `env/data-regen/public` 40) × L0–L3 | T2,T3,T8 | `python3 -m env.sft_block --n-s1/--n-s2` (детерминизм seed→байт) + строка `final` | 3 000–4 000 траекторий |
| `docs/adr/*.md` (64) + C-001/C-002/C-003 (`CONSTRAINTS.yaml:24-56`) | T4 | снять секцию → «восстанови и обоснуй»; эталон = исходный текст, приёмка `each_file_must_contain` | 64 × 4 ≈ 250 |
| `reports/rubric/*.json` (`spine/rubric-report/v1`) + `reports/agentic/*.json` | T4 | рубрика `adr_quality` по 64 ADR (3 сэмпла, `stability`) → rationale как цель дистилляции | ≈190 |
| `adr_registry` — **62 записи / 59 находок** (`prose_model_divergence`: заголовок/статус/дата) | T4,T6 | вход = пара `docs/adr/ADR-NNN.md` + `model/ADR-NNN-*.md`; оракул — повторный прогон реестра = 0 находок | 59 |
| `CONSTRAINTS.yaml` — 60 правил (`command_succeeds` 28, `must_contain` 20, `each_file_must_contain` 8, `must_not_contain` 3, `file_exists` 1) + `teeth.json` | T5 | ослабить/удалить правило → «найди и почини»; оракул — измеренные «зубья» | 60 × 4 ≈ 240 |
| `ARCHITECTURE-SPINE.md` (13 AD) + `model/` (13 AD, 52 ADR, 6 CMP, 6 NFR, 1 INT) | T5,T6 | «AD без проверяющего правила» → добавь правило (C-004 гейтит); сверка `verified_by` | ≈150 |
| `.arch-handoff.stale-*/` (2 пакета: `result.json`, `RUBRIC.yaml`, `TASK.md`, `teeth.json`) | T3,T7 | шаблон контракта + классы `blocked` self-instruct'ом от `open_questions` | 300–500 |
| `git log` (875 коммитов) + `arch_diff`/`recover --rev` | T6 | ревизия + дифф → «какой инвариант задет»; оракул — гейт на ревизии | 200–400 |
| `reports/inbox/gaps.json` (4 пробела, owner не установлен) | T7 | образец эскалации надо **заменить**: генерировать от сценариев «нет входа / необратимо / права» | 200 |

Порядок: генераторы по типам → нормализация → `tools/build_sft_mix.py` (ratio ±0,005) → карточка с `duplicates_share`, `effective_passes`, `leak_check`, `tools_version`.

## 4. Метрики приёмки SFT и механическая проверка

| Метрика | Порог | Прибор |
|---|---|---|
| `unclosed_think` / `tool_call_in_think` / `unfinished_tool_call` | 0 / ≤0,15 % / ≤5 % | `tools/check_sft_structure.py` (C-044) — **есть** |
| имена инструментов из пин-набора + `args` по JSON Schema | 100 % | **нужен** `tools/check_sft_tools.py` (схема из `sft-schema.json`) |
| `final` парсится, `status ∈ {complete,partial,blocked}`, `blocked` ⇒ непустые `open_questions` | 100 % | **нужен** тот же страж (jsonschema) |
| доля траекторий ≥2 действий | ≥50 % | `block_summary()` (`env/sft_block.py:813`) — **есть** |
| think-медиана ≤ бюджета хода; `truncated_share` | <20 % | **есть** (сатурация §8.2.2) |
| кириллица в think **и** в ответе раздельно | отчёт без порога | **нужен** (в приборе 0 совпадений по «кирилл») |
| `duplicates_share` / эффективные проходы | ≤10 % / ≤4–5 эпох | **нужен** MinHash-20-грамм в `build_sft_mix.py` |
| утечка в eval | 0 пересечений (12-грамм) | `tools/check_eval_leak.py` (C-043) — есть, на реальных наборах не гонялся |
| детерминизм блока; `mask_ratio` ∈ [0,15; 0,55] | sha256 при том же `seed` | `--validate`; provenance `load_pool()` (`run_sft_smoke.py:744-756`) — **есть** |
| **после обучения:** pass_rate на env-holdout (50 задач L0/L1) | Δ > SE, n ≥ 100 (добрать) | `tools/rollout_harness.py`, `env/eval_holdout.py` — есть |
| PPL на пиннутом holdout против базы; name+args F1 на held-out | не хуже базы (различимость > SE); F1 ≥0,95 | `env/eval_ppl.py`; новый `sft_holdout_calls.jsonl` |

Правило вердикта: один сид — только направление (`std: null, single_seed`), разница < SE — «неразличимо» (SFT-STAGE §8.6); меряем на holdout по кейсам, не на обучающем срезе.

## 5. План прогона (числа; допущения помечены)

База: скелет L3, `net/config.json` — vocab 160 000, 24 слоя, MoE 12 routed / 2 shared / top-2 ⇒ [inferred по конфигу] ≈ **0,84 B total / 0,47 B active**. Токенизатор v2 `16e4a532…`; QAT MXFP4 **включён с SFT** (ADR-005 п.7, `--qat-weights` default True, `run_sft_smoke.py:2106`).

| Параметр | Значение | Основание |
|---|---|---|
| Данные; эпохи | `sft_mix_v2` ≈ 46,2 M ток. (11 300 зап.); 2 эпохи ≈ 92 M ток., кап 4–5 на чанк (46 M / 0,84 B ≈ 55 ток./параметр ⇒ эпохи >1) | §2; §8.4 |
| Упаковка и шаг | `seq_len` 8 192; микро-батч 4 × накопление 8 = 32 послед. → **262 K ток./шаг**; ≈179 шагов/эпоху, **≈357 всего** | `run_sft_smoke.py:2084,2367`; батч — [inferred] 8K×32 на GB10 (128 ГБ unified, QAT+remat) |
| LR / расписание | пик **2e-4** (Muon), sweep {1e-4, 2e-4, 4e-4}; WSD warmup 1 %, decay 5 %; wd 0,1 | смоук-дефолт 1e-2 — tiny-модель (`run_sft_smoke.py:2090`); `net/train_loop.py:352-387` |
| Маскирование | промпт/tool — 0, ассистент (think+tool_call) — 1 | SFT-STAGE §8.3, `net/data.py:99` |
| Время | смоук 200 шагов = 540 с, loss 7,655→2,301 (RTX 4080 SUPER) ⇒ [inferred] 20–40 с/шаг на GB10 ⇒ **2–4 ч** | `evidence/a4-run-wire/sft-gb10/stage-journal.json` |
| Чекпойнты | каждые 50 шагов, `keep_last=3`, Orbax + `tree_hash` | `--save-every` |
| Прегейты | (1) калибровка лесенки [10 %,90 %]; (2) PPL-база на пиннутом holdout + `leak_check`; (3) `check_sft_structure` по миксу; (4) смета AD-8/C-041 | SFT-STAGE §8.6 |
| Стоп-правило | pass_rate на holdout не растёт после 1-й эпохи → стоп SFT, переход к RL | ADR-005 п.6 |

## 6. Внешняя практика и оценка

Роль-маркеры обязаны быть control/special tokens, иначе качество падает драматически — [ПРОВЕРЕНО https://huggingface.co/docs/transformers/chat_templating 2026-11-22]. Де-факто формат tool-call — `<tool_call>{"name","arguments"}</tool_call>` + `<tool_response>` (наш корпус даёт `args`) — [ПРОВЕРЕНО https://github.com/NousResearch/Hermes-Function-Calling 2026-11-22]. Оценка tool-агентов: AgentBench [ПРОВЕРЕНО https://arxiv.org/abs/2308.03688 2026-11-22], τ-bench (pass^k, диалог с пользователем) [ПРОВЕРЕНО https://arxiv.org/abs/2406.12045 2026-11-22].

## 7. Допущения и подписи (норма «Автомат»)

1. Допущение: батч/скорость на GB10 — оценка; уточняется смоуком на 50 шагах до решения о LR-sweep.
2. Допущение: `tools_version` пинится к ArchSpine `arch-be 0.3.16` (ADR-051); смена версии = пересборка блока.
3. Не решаю за владельца: смена спецтокенов токенизатора (меняет `tokenizer_hash`, затрагивает претрейн-чекпойнт) — отдельный ADR; лицензии блоков учителя — ADR-005 п.1.
4. Подписи: §0–§1 — факты репозитория (generated_fact, файл:строка); §2–§5 — проект спеки, требует утверждения дельтой `SFT-STAGE.delta §8.8`; §6 — внешние источники с датой проверки.
