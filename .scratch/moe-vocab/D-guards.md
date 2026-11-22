# D — стражи, тесты и гейты: что придётся менять и как принять

Лиза D (research), аудиторский черновик. Ревизия: HEAD `272ddca6`, рабочее дерево чистое.

## 0. Главный вывод

1. **В `CONSTRAINTS.yaml` нет ни одного правила про эти числа.** `arch-be control check . --no-exec`
   (60 правил, 15549 файлов) → 0 содержательных нарушений; ни `vocab_size`, ни `moe_*`, ни `latent_dim`,
   ни `expert_intermediate`, ни `actual_param_count`/`active_params_per_token`, ни `param_budget`,
   ни `layer_composition` не встречаются ни в glob, ни в pattern, ни в command. Числовые правила гейта
   (C-046/C-048) пиннят tok/s, а не размер модели.
2. **Числа держат пять независимых носителей**: `net/config.json`; дефолты dataclass `net/config.py`;
   pytest `net/tests/**` + `tools/tests/**`; `model/claims.yaml` (4 config_binding → C-049);
   константы в `tools/` и `evidence/` (не под стражем).
3. **Гейт не исполняет `net/tests/**` вообще.** `pytest` в CONSTRAINTS встречается один раз — строка 829,
   `tools/tests/test_eval_checkpoint.py`. Критерии приёмки 1–11 живут в pytest и запускаются кодовым
   харнессом, а не fitness-гейтом. Значит «зелёный гейт» после смены конфигурации ничего не доказывает.
4. **Гейт-движок этот ruleset не разбирает полностью**: 60 warn `unknown_rule_field` (`scope`/`kind`/`infra`),
   нативный `fitness_check` падает (`unknown variant case`, LSN-7fa64063) — гонять только CLI. Baseline уже
   красный в двух узлах (§3): без `--baseline`-ratchet любая правка унаследует чужой красный.

## 1. Таблица: правило → файл:строка → что проверяет → сломается ли

| # | Носитель/правило | файл:строка | проверяет | vocab | эксперты |
|---|---|---|---|---|---|
| 1 | конфиг-носитель | `net/config.json:2` (`vocab_size`), `:103` (`tokenizer_vocab`), `:104` (`tokenizer_hash`) | объявление; `tokenizer_vocab` никем не сверяется с `vocab_size` — дубль | править + новый BPE-хеш | нет |
| 2 | конфиг-носитель | `net/config.json:21-26` (`moe_latent_dim`, `num_routed`, `num_shared`, `top_k`, `expert_intermediate`, `shared_intermediate`) | объявление MoE | нет | править |
| 3 | конфиг-носитель | `net/config.json:83` `actual_param_count`, `:84-87` `param_budget`, `:88` `active_params_per_token` | пины счётчиков | да | да |
| 4 | конфиг-носитель | `net/config.json:90-93` `layer_composition`, `:95-101` `moe_composition` | метаданные: читаются тестами и `net/config.py` (ключ `dense-standard`), истина — `num_*` | нет | `routed/shared/top_k/latent_dim` да |
| 5 | дефолты схемы | `net/config.py:102, 207-211` | вторая копия всех чисел; `ModelConfig()` в тестах = дефолты, а не файл | да | да |
| 6 | `validate_config` | `net/config.py:381-423` | структурные инварианты: `tail%4`, `k<=n`, `latent>0`, `heads*dim==hidden` | **не проверяет** | «мягко» (только знаки) |
| 7 | критерий 1 | `net/tests/test_01_param_count.py:27-31` | `900e6 <= total <= 1.2e9` **и** `vocab==160_000` | ломается при vocab >283 937 или <88 624 | ломается при ≥+10 routed или ei>683 (§2) |
| 8 | критерий 1 | `test_01_param_count.py:33-49` | 18 KDA / 6 MLA / 3:1 и `(dense, moe) == (1, 23)` | нет | только при смене `num_layers` |
| 9 | критерий 1 | `test_01_param_count.py:50-57` | `actual_param_count==param_count()`, `vocab_size==160_000`, `layer_composition=={"kda":18,"mla":6,"ratio":"3:1"}`, `moe_composition.dense/latent_moe`, полоса бюджета | да | да |
| 10 | критерий 1 | `test_01_param_count.py:60-73` | `active == data["active_params_per_token"]`, `250e6 <= active < total`, `active < total - vocab*hidden` | да (правая граница) | да (активные растут) |
| 11 | критерий 1 | `test_01_param_count.py:76-81` | `embedding == vocab*hidden`, `>200e6` | да | нет |
| 12 | критерий 11 | `net/tests/test_11_routing.py:44-46`; `:23-40,49-51` | `active == config` (да/да); детерминизм роутинга по `routing_seed` (нет/нет) | да | да |
| 13 | критерий 9 | `net/tests/test_09_tokenizer.py:41,46-47`; `:70` | ровно 160 000 и `len(_id_to_bytes)`; хеш == `500f80237b3bd0fb` — **PRE-EXISTING RED** (в конфиге v2 `16e4a532…`, ADR-004 амендмент 05.10) | да | нет |
| 14 | критерий 24 | `net/tests/test_24_grad_checkpoint.py:205-206` | `vocab==160_000` перед замером темперала (логиты `T×vocab`, порог 50 GiB) | да, порог памяти чувствителен | нет |
| 15 | критерий 28 | `net/tests/test_28_dense_standard.py:120-123`; `:147-155,266-320` | пилот: счётчики == config (да/да); dense-нога: `vocab==160000`, `layer_composition["dense-standard"]==12`, мусорная декларация — ошибка, не фолбэк (да/нет) | да | да |
| 16 | критерий 12 | `net/tests/test_12_qb.py:25,42,61` | балансировка через `k/n` — производные, не константы | нет | b: поймает смену семантики |
| 17 | проза/изолированные зонды | `test_17_indexer_shortcut.py:152-153,201`; `test_55_moe_dispatch.py:662-663`; `net/moe.py:147` | комментарии «moe_top_k = 2», своя cfg `768/384/12` — не ассерты, конфиг не читают | нет | c: декоративно |
| 18 | SFT-пресет | `tools/tests/test_sft_preset_l3.py:125,128-133,146-156` | `(12,2,2)`, `(18,6,24)`; **точное тождество** `total == declared - (Δvocab)*hidden`, `active == 502399236` | да | да |
| 19 | SFT-пресет | `test_sft_preset_l3.py:175-177,344`; `:195` | `declared_vocab/param/active` в отчёте, «160000 → 1024»; `known - file == {"dense_standard_layers"}` — **PRE-EXISTING RED** (`mla_flash_bwd_tile` есть в схеме, нет в конфиге) | да | да |
| 20 | лестница | `tools/tests/test_model_ladder.py:258-272` | `params_estimate == live count` (rung читает `net/config.json`) | да | да → обязательна правка `net/model_ladder.py:301` (`1_009_632_913`) |
| 21 | ноги A/B | `tools/tests/test_config_dense124m.py:56,95-96`; `test_config_arch124m.py:60-73,82-83` | свой `vocab==160000`, `tokenizer_hash` — дословная копия пилота, свои счётчики | да (3 файла) | нет |
| 22 | реестр утверждений | `model/claims.yaml:50-58` (CL-002), `:67-75` (CL-003), `:229` (binding `moe_top_k=2`), `:246` (binding `vocab_size=160000`) | anchor + `declared_equals_actual` + `subject_match:[config_sha256]` | да | да (`top_k`; `routed/shared` не заведены) |
| 23 | реестр утверждений | `model/claims.yaml:221-228`, источник `net/model.py:7` | якорь CL-012 = проза «(12 routed + 2 shared, top-2 dispatch…)» | нет | b: текст-якорь, менять вместе |
| 24 | датчики | `tools/sensors/runtime_config.py:102-103`; `tools/sensors/param_count.py:41,71-72`; `model/sensors.yaml:25,67` | факт против декларации; расхождение идёт в `note`, не в fail | да | да |
| 25 | страж C-049 | `tools/check_claims.py --verify --mode config-bindings` | 4 привязки: `num_kda_layers`, `num_mla_layers`, `moe_top_k`, `vocab_size` (сейчас PASS) | **да** | `top_k` да; `routed/shared/latent/ei` не покрыты |
| 26 | стражи C-035/C-047 | `tools/check_declarative_context.py:79-88`; `tools/adr_config_map.yaml` | 8 механик AD-9 и 8 соответствий ADR-009↔config (`swa_window`, `mla_top_k`, latent/head/index_dim, `num_layers`, kda/mla слои) | нет | нет (кроме смены `num_layers`) |
| 27 | страж C-037 | `tools/check_handoff_ruleset.py:106-122` | sha256 `CONSTRAINTS.yaml` == `.arch-handoff/CONSTRAINTS.yaml` (сейчас идентичны) | — | — |
| 28 | стражи A4 | C-038 `tools/a4_manifest.py --verify`; C-055 `check_manifest_v2.py --selftest`; `env/schemas.py:258-270` | `model_weights_sha256`, `dataset_sha256`, `stage_set v1`, `workspace_sha256`, `constraints_sha256` | **да** | да |
| 29 | хардкоды без стража | `tools/sensors/mfu_campaign_miss.py:37` (`N_ACTIVE = 502_399_236`); `evidence/kpi-pins.json:163,167` («N_active → 3.014 GFLOP/токен») | числитель MFU 6·N·D — конвенция всех MFU/roofline-выводов; C-046 сверяет только порог tok/s | да | да |
| 30 | спека/девиации | `net/config.json:109` («~0.47B … 0.9-1.2B»), `docs/specs/MODEL-L3-SKELETON.md:21` | проза; ни одно правило её не сверяет | да | да |

## 2. Чувствительность (оценка по формам, не прогон)

`embedding = vocab×1536` один раз (tie, `test_01:79-80`) ⇒ неэмбеддинговая часть `1 009 632 913 − 245 760 000 = 763 872 913`;
запас до верхней границы `190 367 087`.
- **vocab**: полоса бюджета держит `vocab ∈ [88 624; 283 937]` — это единственная механическая граница роста словаря.
- **+1 routed-эксперт** = 23 слоя × (3·768·384 + router 1536+1) ≈ **20,4M** ⇒ максимум +9 (12→21); 12→16 (+81,5M) проходит, 12→24 (+244M) — нет.
- **expert_intermediate** routed-путь 635 904/ед., +shared-путь 211 968/ед. ⇒ `ei ≤ 683` (только routed) или `≤ 608` (оба поля); активные при этом растут на 317 952/ед.
- **latent_dim** ≈ 388 608/ед. по total, 123 648/ед. по active ⇒ 768→~1250 предел.
- **moe_top_k 2→4**: total не меняется, active +40,7M; ломает семантику CL-012 (binding 2) и ратифицированный `docs/specs/MODEL-L3-SKELETON.md:21`.

## 3. Классы правил

**(a) править вместе с ADR** (правка «в один коммит», иначе гейт красный законно):
`net/config.json:2,21-26,83-88,90-101,103-104`; `net/config.py:102,207-211`; `net/config-dense124m.json` + `net/config-arch124m.json` (vocab/`tokenizer_hash`); `net/model_ladder.py:301`;
`model/claims.yaml` CL-002/003/012/013 (+ 4 binding); `net/tests/test_01_param_count.py:50-73`, `test_09:41,46-47`, `test_24:206`, `test_28:120-123,149`;
`tools/tests/test_sft_preset_l3.py:125,146-156`; `test_config_dense124m.py:56,95-96`; `test_config_arch124m.py:65,82-83`; `model/sensors.yaml:25` (список фактов); строка `deviations` в `net/config.json:109` и §1 `MODEL-L3-SKELETON.md`.

**(b) остаются и ловят регресс** (не трогать, они и есть приёмка): `test_01:27-31` (полоса бюджета), `test_01:60-73` (равенство счётчика и `active<total-emb`), `test_01:76-81`, `test_11:23-40` (детерминизм роутинга), `test_12` (k/n), `test_28:266-320` (несовпадающая декларация = ошибка), `test_sft_preset_l3:146-156` (тождество «единственная дельта — vocab»), `test_model_ladder:258-272`, `test_config_*` (счётчики), `tools/sensors/param_count.py`, C-049/C-037/C-038/C-055.

**(c) ложные / декоративные / холостые**: `net/tests/test_17:152-153,201` (проза), `net/tests/test_55:662-663` (своя cfg, конфиг не читает), `net/moe.py:147` (проза без якоря), `net/config.json:103` `tokenizer_vocab` (дубль без сверки с `vocab_size`), `net/config.json:90-93` `layer_composition` (метаданные: истина — `num_*_layers`, дубль держится лишь литералом `test_01:53`), C-035/C-047 (числа модели вне их области), `tools/sensors/mfu_campaign_miss.py:37` и `evidence/kpi-pins.json:163,167` (хардкод без стража — тихо устареют, а от них зависит C-046/C-048), `tools/sensors/*` расхождение → `note`, не fail.

**Baseline red (2 узла, до правки)**: `net/tests/test_09_tokenizer.py:70` (`tokenizer_hash` v2 vs старый пин) и `tools/tests/test_sft_preset_l3.py:195` (`mla_flash_bwd_tile`). Их надо либо починить, либо зафиксировать как baseline-долг — иначе регресс от смены конфигурации неотличим от наследства.

## 4. Команды до и после

**До (снято сейчас, HEAD чистый)**: `arch-be control check . --no-exec` → 60 правил, 0 содержательных нарушений, 60 warn `unknown_rule_field`, 25 `command_untrusted`, 3 «требуется GB10» (C-040, C-042, C-059); `check_claims --verify` OK; `--mode config-bindings` PASS (4/4); `--evaluate` — 17 UNVERIFIED (факты S-001/S-002 с чужим `config_sha256`; он же **дописывает** `evidence/facts/S-036.jsonl` — гонять с `--out-dir` во временный каталог); `check_adr_config_consistency --quiet` PASS (8/8); `check_declarative_context` PASS; `a4_manifest --verify` PASS.
`pytest` (venv `/home/roman/venv-axiom-0112cpu-py312`, jax 0.11.2 CPU): `test_01` 6 passed; `test_09`+`test_28` 23 passed / 1 failed (см. §3); `tools/tests/test_sft_preset_l3.py -k p1` 3 passed / 1 failed; `tools/tests/test_model_ladder.py -k ml5` 5 passed.

**После (порядок обязателен)**: 1) `arch-be control check . --no-exec` — сравнить с снимком «до»; 2) точечные стражи:
`python3 tools/check_claims.py --verify --root .` и `--verify --mode config-bindings --root .`, `tools/check_adr_config_consistency.py --quiet` (+ `--map tools/adr_config_map_a032.yaml`), `tools/check_declarative_context.py`, `tools/check_handoff_ruleset.py` (если правится CONSTRAINTS), `tools/check_constraints_meta.py`;
3) `pytest net/tests/test_01_param_count.py net/tests/test_09_tokenizer.py net/tests/test_11_routing.py net/tests/test_12_qb.py net/tests/test_24_grad_checkpoint.py net/tests/test_28_dense_standard.py tools/tests/test_sft_preset_l3.py tools/tests/test_model_ladder.py tools/tests/test_config_dense124m.py tools/tests/test_config_arch124m.py` — с `--baseline`-ratchet по двум известным красным;
4) сенсоры: `python3 -m tools.sensors.runtime_config`, `-m tools.sensors.param_count` (перезапись `evidence/facts/S-001,S-002`), затем `check_claims --evaluate` — CL-002/003/010-013 должны стать `pass`, не `unverified`;
5) полный гейт с исполнением: `arch-be control check .` (C-042 требует CUDA-стенд, C-040/C-059 — GB10).

## 5. Evidence: что станет недействительно

| артефакт | почему | что делать |
|---|---|---|
| `evidence/a4-skeleton-run-manifest.json` (`model_weights_sha256`, `stages`, `pipeline_complete`) | новые формы ⇒ новые веса | пересобрать прогоном 5 стадий; C-038/C-055 красные до этого |
| `evidence/a5-drift-report-20260929.json` | сверяет A4↔A5 по хешу весов и вердиктам | новый отчёт A5 после нового A4 |
| `evidence/facts/S-001.jsonl`, `S-002.jsonl` | `subject.config_sha256` сменится | перегнать сенсоры (§4.4) |
| `evidence/sft-smoke-20261022/stage-journal.json`, `evidence/kda-wyut/*`, MFU-отчёты | числа `params_active/params_total`, GFLOP/токен | пересчитать `N_ACTIVE` в `tools/sensors/mfu_campaign_miss.py:37` и `evidence/kpi-pins.json:163,167` |
| `evidence/budget/*.json` (AD-8, C-041) | 6·N·D и часы меняются | новая смета **до** прогона |
| `env/data/public/*` (40 task-workspace) и `evidence/a4-run-wire/**` | копии `net/config.json` с зашитыми числами | регенерация пула + прогон A4 (сейчас сверки с кейсом нет — слепое пятно) |
| verdict-манифесты среды | `env/schemas.py:258-270`: `workspace_sha256`, `constraints_sha256` | перевыпуск после правки |

## 6. Гейты A0–A5 для смены конфигурации (в кейсе объявлены A3/A4/A5, `CASE-PASSPORT.ru.md:44-46`; A0–A2 по смыслу)

| гейт | что доказывается до реализации | механический критерий | кто/что подписывает |
|---|---|---|---|
| A0 значимость | масштаб: правка `vocab`/`param_budget`/`active` >10 % или новый BPE — критический маршрут | `significance_score` + триггеры необратимости | архитектор (расчёт), владелец — если бюджет/класс |
| A1 решение | развилки закрыты: vocab, число/размер экспертов, `top_k`; обратимость названа | ADR по шаблону: C-001/C-002/C-003 (секции), `spine_lint`, C-004/C-005/C-006 | архитектор |
| A2 стражи согласованы | правила умеют проверять **новые** числа, старые не ослаблены | `check_claims --mode config-bindings` PASS на новых binding; `check_constraints_meta`; `check_handoff_ruleset` (root==пакет); `check_adr_config_consistency` PASS; `check_claim_verify-properties` — новые/изменённые правила сопоставлены шаблонам | архитектор, вердикт механический |
| A3 пакет решения | человек принял цену (переобучение эмбеддинга/перетокенизация корпуса) | `docs/DECISION-PACKAGE.json`: новый `expiry`, бюджет, отклонённые альтернативы; C-008 | **владелец** |
| A4 conformance | новый конфиг реально обучается и проходит конвейер | `a4_manifest --verify` + `check_manifest_v2 --selftest` + полный stage_set и смета AD-8 (C-038/C-041/C-055) | механика, человек не подписывает |
| A5 drift | повторный прогон по манифесту даёт тот же вердикт | побитовое совпадение весов/вердиктов/ids (XLA deterministic on) + `check_claims --evaluate` без fail и без unverified на CL-002/003 | механика |

## 7. Допущения и подписи

- `[ДОПУЩЕНИЕ]` vocab растёт (до 283 937 по бюджету); падение ниже 88 624 тоже ломает `test_01:27-31`.
- `[ДОПУЩЕНИЕ]` смена vocab = новый BPE + перетокенизация корпуса (ADR-004): иначе id расходятся с params, а `tokenizer_hash`/`tokenizer_vocab` остаются старыми.
- `[ДОПУЩЕНИЕ]` `moe_top_k` остаётся 2; иначе переписываются CL-012, `net/moe.py:147`, `MODEL-L3-SKELETON.md:21` и три теста MoE.
- Оценки §2 — арифметика по формам `net/moe.py:99-113`, не прогон; точное значение даёт `pytest test_01` (CPU, 2 с).
- Подписи одним списком: владелец — A0 (если бюджет/класс), A3; архитектор — A1, A2; механика — A4, A5. Цепочка режима design (`skill_search`…`readiness`) субагентом не пройдена: артефакт — исследование, ADR и `rubric_run` собирает родитель; файлов вне `.scratch/moe-vocab/` не менял, коммитов нет.
