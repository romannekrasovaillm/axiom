# RLVR-SMOKE-2026-11-28 — CPU-проверки RLVR ролей и боевая команда для GB10

- Дата: 2026-11-28
- Исполнитель: hm-impl-1, offer-45 (границы ADR-176: `tools/**`, `docs/reviews/**`, `evidence/facts/**`, `evidence/runs/**`)
- Решения: ADR-085 (алгоритмика RLVR по референсу Tinker), ADR-084 (одна совместная стадия, гейт входа, бюджет), ADR-083 (`chat-v1`), AD-2/C-039, AD-7, AD-8/C-041, AD-11
- Предмет: `tools/run_rl_roles.py`, `tools/tests/test_run_rl_roles.py`, `tools/gen_rollouts.py`, `tools/run_rl_smoke.py`, `tools/check_reward_isolation.py`
- GPU: **не запускался** — на GB10 идёт SFT `sft-r9-v2d` (AD-7); все проверки ниже выполнены на CPU
- Вердикт: **36/36 тестов RLVR зелёные; `check_reward_isolation` PASS; два smoke-журнала по схеме `axiom-rl-roles-journal/2`; стоп-правило и отсутствие std/KL-члена лосса подтверждены кодом, тестами и живым 20-шаговым smoke; точная команда алгоритмического слоя и смета готовы.** Живой прогон блокирован AD-7, каноническим каталогом сметы и отсутствием носителя шага оптимизатора (см. §6).

Файл миссии `.arch/swarm/MISSION-2026-11-28.md` в этом чекауте отсутствует; задание взято из `.arch-handoff/TASK.md` (текст совпадает с сообщением миссии). Это зафиксировано как процессная находка F-6.

---

## 1. Тесты RLVR на CPU

### 1.1. Основной набор

Окружение: системный `python3` 3.12.3 без `pytest`; корень чекаута смонтирован read-only, поэтому тестовый venv создан в `/tmp/rlvr-venv` (инструментальная зона, не артефакт кейса). Установлены только `pytest` и `pyyaml`.

```bash
python -m pytest tools/tests/test_run_rl_roles.py -q
# 36 passed, 1 warning in 0.29s
# полный лог (pytest + guard + sha256): evidence/runs/rlvr-smoke-2026-11-28/test-run.log
```

Имена (36):

```text
test_defaults_match_adr085
test_journal_schema_constant
test_group_advantages_mean_centered
test_group_advantages_empty
test_group_advantages_no_std_division
test_stop_reason_eos
test_stop_reason_max_tokens
test_stop_reason_parse_error
test_stop_reason_timeout
test_reward_r9_match
test_reward_r9_wrong_status_capped
test_reward_r9_false_complete_penalty
test_reward_r9_invented_step_penalty
test_reward_r4_valid_item
test_reward_r4_bad_quote_penalty
test_reward_r2_allowlist_call
test_reward_r2_forbidden_call
test_reward_r2_null_when_forbidden
test_constant_group_detection
test_min_viable_group_thresholds
test_seeded_order_deterministic
test_attempt_seed_deterministic_and_stable
test_sanitize_path_relative_and_home
test_load_prompts_filters_roles_and_requires_oracle
test_advantage_mean_centered_without_std
test_constant_group_dropped_and_resampled
test_grade_then_clamp_on_max_tokens
test_clamped_share_counter
test_temperature_non_one_with_beta_rejected
test_clipped_ratio_at_rho_three
test_kl_in_advantages_not_in_loss
test_viable_share_two_of_eight
test_journal_schema_and_no_home_paths
test_golden_inline_eval_and_stop_rule
test_stop_rule_thresholds
test_journal_written_on_absence
```

### 1.2. Смежные RLVR-тесты (не входят в критерий 36)

```bash
python -m pytest tools/tests/test_run_rl_roles.py \
  tools/tests/test_gen_rollouts.py tools/tests/test_rollout_harness.py \
  tools/tests/test_check_reward_isolation.py -q
# 94 passed, 1 failed in 79.16s
```

Единственный красный — `test_check_reward_isolation.py::test_case_dir_scan_is_tracked_only_and_fast` (`tools/tests/test_check_reward_isolation.py:194-202`). Причина не в коде RLVR: тест требует, чтобы рабочий каталог был git-репозиторием, а `.git` этого чекаута указывает на отсутствующий `gitdir`; страж честно уходит в `SCAN-FALLBACK-FILESYSTEM` и сканирует дерево дольше 5 секунд. Это среда чекаута, а не регресс (см. F-6). Итог смежного прогона: 94 зелёных (36 основного набора + 12 генератора кассеты + 22 rollout harness + 24 стража) и 1 красный по среде.

### 1.3. Страж изоляции награды

```bash
python3 tools/check_reward_isolation.py --root .
# Итог: PASS — награда считается из артефактов, судья вне контура
# Нарушения (0); предупреждение [SCAN-FALLBACK-FILESYSTEM]; exit 0
```

Контур награды: `env/__init__.py`, `env/reward.py`, `env/run.py`, `env/util.py`, `env/verifier.py`; импорт-зависимостей вне пакета нет. LLM-судья и внешние API в пути награды отсутствуют. Предупреждение об откате — то же отсутствие git, что и в 1.2.

---

## 2. Smoke на stub/CPU

Синтетические фикстуры (не данные обучения, не доказательство качества роли): `evidence/runs/rlvr-smoke-2026-11-28/make_fixtures.py` → `fixtures/{train,golden,rollouts}.jsonl`. 3 train-записи R9, 4 golden, 10 записей кассеты; в каждой группе есть верный и неверный статус, поэтому дисперсия награды непустая. В двух неверных роллаутах по два токена имеют ρ = e^{0.3} = 1.35 — вне клипа `1 ± 0.2`, поэтому `clip_frac` = 4/8 = 0,5, а не ноль. Пути — только относительные/`~/…`.

`tools/run_rl_smoke.py` — это другая стадия (`rl_base_scheme`, журнал `rl-stage-journal/v1`, `tools/run_rl_smoke.py:124`), а не журнал ролей; схему `axiom-rl-roles-journal/2` пишет `tools/run_rl_roles.py`. Поэтому smoke ролей выполнен на `run_rl_roles.py` с CPU-кассетой; `run_rl_smoke.py --help` проверен, его живой прогон требует GPU-чекпойнт и Orbax (на CPU падает на `sharding=None`, `evidence/facts/role-model-v1-2026-11-28.json#/merges_2026_11_28/runtime_smoke`).

### 2.1. Малый smoke (2 шага, группа 2)

```bash
python3 tools/run_rl_roles.py \
  --train evidence/runs/rlvr-smoke-2026-11-28/fixtures/train.jsonl \
  --golden evidence/runs/rlvr-smoke-2026-11-28/fixtures/golden.jsonl \
  --rollouts evidence/runs/rlvr-smoke-2026-11-28/fixtures/rollouts.jsonl \
  --role r9 --group-size 2 --prompts-per-step 2 --steps 2 \
  --temperature 1.0 --beta 0 --loss-fn clipped_is --clip-ratio 0.2 \
  --drop-constant-groups on --eval-every 1 --eval-n 50 --seed 1337 \
  --sft-checkpoint "~/gb10-shared/checkpoints/sft-checkpoints-v2c-archive/sft_step_4000" \
  --sft-tree-hash "smoke-fixture" --tokenizer-hash "smoke-fixture" \
  --budget-gpu-hours 1.5 \
  --out evidence/runs/rlvr-smoke-2026-11-28/smoke-small
# [rl-roles] status=ok steps=2 constant_group_share=0.0 viable_share=1.0 clip_frac=0.5
```

Журнал: `evidence/runs/rlvr-smoke-2026-11-28/smoke-small/stage-journal.json`.

### 2.2. Smoke стоп-правила (20 шагов, группа 2)

```bash
python3 tools/run_rl_roles.py \
  --train evidence/runs/rlvr-smoke-2026-11-28/fixtures/train.jsonl \
  --golden evidence/runs/rlvr-smoke-2026-11-28/fixtures/golden.jsonl \
  --rollouts evidence/runs/rlvr-smoke-2026-11-28/fixtures/rollouts.jsonl \
  --role r9 --group-size 2 --prompts-per-step 1 --steps 20 \
  --temperature 1.0 --beta 0 --loss-fn clipped_is --clip-ratio 0.2 \
  --drop-constant-groups on --eval-every 10 --eval-n 50 --seed 1337 \
  --sft-checkpoint "~/gb10-shared/checkpoints/sft-checkpoints-v2c-archive/sft_step_4000" \
  --sft-tree-hash "smoke-fixture" --tokenizer-hash "smoke-fixture" \
  --budget-gpu-hours 1.5 \
  --out evidence/runs/rlvr-smoke-2026-11-28/smoke-stop
# [rl-roles] status=stopped_no_delta steps=20 constant_group_share=0.0 viable_share=1.0 clip_frac=0.5
```

Журнал: `evidence/runs/rlvr-smoke-2026-11-28/smoke-stop/stage-journal.json`. Это живая проверка стоп-правила: golden до/после одинаков (тот же источник ответов), дельта 0, после 20 шагов статус `stopped_no_delta`.

### 2.3. Соответствие схеме `axiom-rl-roles-journal/2`

Схема объявлена в ADR-085 §9 (`docs/adr/ADR-085-…:61`) и в коде (`tools/run_rl_roles.py:77`). Проверены все названные поля:

| Поле | small | stop | Комментарий |
|---|---|---|---|
| `schema` | `axiom-rl-roles-journal/2` | `axiom-rl-roles-journal/2` | точное совпадение |
| `pre_rl_gate` | `contract_shape=1.0`, `reward_std=1.0`, `overflow_p95=0.018311`, `decode_toks=120.0`, `passed=true` | те же | пороги 0,9 / 0,2 / 1,0 / 90 записаны в `thresholds` |
| `constant_group_share` | 0.0 | 0.0 | константных групп нет |
| `clamped_share` | 0.0 | 0.0 | обрезки/таймаута нет |
| `viable_share` | 1.0 | 1.0 | все финальные группы жизнеспособны |
| `clip_frac` | 0.5 | 0.5 | 4 из 8 токенов (два неверных роллаута × 2 токена) с ρ = 1.35 вне коридора |
| `kl_sample_train_mean` | 0.14535714 | 0.14189394 | диагностический per-token KL; **не** член лосса (β=0) |
| `tokenizer` | `{"source":"--tokenizer-hash","hash":"smoke-fixture"}` | то же | в боевой команде — sha256 реального `tokenizer.model` |
| `sft_checkpoint` | `{"path":"~/gb10-shared/checkpoints/sft-checkpoints-v2c-archive/sft_step_4000","tree_hash":"smoke-fixture"}` | то же | в боевой команде — `tree_hash` из журнала SFT |
| `seed` | 1337 | 1337 | пиннинг AD-11 |
| `stop_rule` | `decision=not_applicable` (2 < 20), `delta=0.0` | `decision=stop`, `status=stopped_no_delta`, `delta=0.0`, `golden_history=[(10,1.0),(20,1.0)]` | ADR-085 §10 |
| `reward_mean_first/last`, `golden_before/after/history`, `budget`, `status`, `rollouts_total` | присутствуют | присутствуют | тест `test_journal_schema_and_no_home_paths` перечисляет обязательные поля |

Гигиена путей C-054: регулярное выражение `/home/[A-Za-z0-9_.-]+/` по сериализованному журналу даёт **0 совпадений**; `inputs.train`, `inputs.golden`, `inputs.rollouts` — относительные, `sft_checkpoint.path` — `~/…`. Тест `test_journal_schema_and_no_home_paths` (`tools/tests/test_run_rl_roles.py:543-600`) проверяет это же и падает на абсолютном домашнем пути.

Отдельно проверено: журнал пишется и при отсутствии входа — `status=absent`, `error` с относительным путём (`test_journal_written_on_absence`, `tools/tests/test_run_rl_roles.py:632`).

Машинная сводка проверки схемы: `evidence/runs/rlvr-smoke-2026-11-28/schema-check.json` — оба журнала `fields_ok=true`, `home_path_hits=[]`, `pre_rl_gate_passed=true`, `stop_rule_decision` = `not_applicable` / `stop`; sha256 журналов зафиксированы. Карточка фикстур: `evidence/runs/rlvr-smoke-2026-11-28/fixtures/card.json`.

---

## 3. Проверка ADR-085 по коду и тестам

| Пункт ADR-085 | Код | Тест | Вердикт |
|---|---|---|---|
| §1 преимущество `r_i − mean(r)`, без std | `group_advantages`, `tools/run_rl_roles.py:238-248`: только `mean = sum/len` и `value - mean` | `test_advantage_mean_centered_without_std` (`:327`): `[1,1,0,0] → [0.5,0.5,−0.5,−0.5]`, не `[1,1,−1,−1]` | **PASS** |
| §1 запрет деления на std | По всему файлу нет `/ std`, `math.sqrt`, `statistics`; `reward_std` — доля неконстантных групп для гейта (`:1064`), не нормировка преимущества | `test_group_advantages_no_std_division` (`:152`), `test_advantage_mean_centered_without_std` | **PASS** |
| §2 фильтр константных групп + пересэмплирование | `is_constant_group` (`:251`), `collect_group` с `max_group_resamples`; константная группа не идёт в батч | `test_constant_group_dropped_and_resampled` (`:349`), `test_constant_group_detection` (`:261`) | **PASS** |
| §3 grade-then-clamp | `grade_content` (`:363-388`): оценка всегда, затем `min(r,0)` при `max_tokens`/`timeout` | `test_grade_then_clamp_on_max_tokens` (`:388`), `test_clamped_share_counter` (`:406`) | **PASS** |
| §4 T=1, конфликт с β>0 | Дефолт `1.0` (`:1500`); при `T≠1 и β>0` — отказ на старте (`:1455-1460`) | `test_temperature_non_one_with_beta_rejected` (`:431`), `test_defaults_match_adr085` (`:125`) | **PASS** |
| §5 клиппированное отношение ε=0,2 | `ratio_objective` (`:400-410`), `compute_rollout_loss` (`:472-503`), `clip_ratio=0.2`; `stable_reinforce` отсутствует, `importance_sampling` — только диагностика | `test_clipped_ratio_at_rho_three` (`:448`) | **PASS** |
| §6 KL в преимуществах, не в лоссе | `kl_adjusted_token_advantages` (`:442-460`): `a_t = a + β·(avg_kl − kl_t)`; сигнатура `compute_rollout_loss` не знает `beta`/`kl` (`:472-479`) | `test_kl_in_advantages_not_in_loss` (`:475`) проверяет значения и сигнатуры | **PASS** |
| §7 группа 8, промптов 4, шагов 20…50 | Дефолты `group_size=8`, `prompts_per_step=4`, `steps=20` (`:1486-1492`) | `test_defaults_match_adr085` (`:125`) | **PASS** |
| §8 MinViableGroup `ceil(K/2)` | `min_valid_rollouts` (`:263`), `is_viable_group` (`:269`) | `test_min_viable_group_thresholds` (`:267`), `test_viable_share_two_of_eight` (`:500`) | **PASS** |
| §9 журнал `axiom-rl-roles-journal/2` | `JOURNAL_SCHEMA` (`:77`), `build_journal` (`:1155-1295`) | `test_journal_schema_and_no_home_paths` (`:543`), `test_journal_schema_constant` (`:140`) | **PASS** |
| §10 стоп-правило после 20 шагов | `golden_stop_rule` (`:957-1005`), `STOP_RULE_STEPS=20` (`:103`); применяется в `run_stage` (`:1418-1422`) | `test_golden_inline_eval_and_stop_rule` (`:602`), `test_stop_rule_thresholds` (`:618`) | **PASS** |

Итог: **std-нормировки нет; отдельного KL-члена лосса нет; KL при β>0 входит в преимущества; стоп-правило 20 шагов работает и на тестах, и на живом CPU-smoke (2.2).**

---

## 4. Точная боевая команда для GB10

### 4.1. Выбор чекпойнта (факты, не пожелания)

| Кандидат | `json_valid` без маски | Гейт ADR-084 §2 | Решение |
|---|---|---|---|
| `sft_step_1600` (v2b, `tree_hash 8331840f`) | 0/10 (`evidence/facts/r9-v2b-eval-2026-11-28.json`) | **FAIL**: `contract_shape=0` → `gate_failed` | не запускать как обучение: сожжёт бюджет без градиента |
| `sft_step_4000` (v2c, `~/gb10-shared/checkpoints/sft-checkpoints-v2c-archive/sft_step_4000`) | 27/30 = 0,9 (`evidence/facts/r9-v2c-eval-2026-11-28.json`) | **PASS** с запасом (порог 0,2; форма 0,9) | **основной вход RLVR** |
| `sft-r9-v2d` (compact, seq 512) | идёт обучение; в чекауте нет журнала/пина v2d, финального чекпойнта нет | не измерен | **не готов**: `run_rl_roles.py` не имеет `--render compact-v1`, поэтому компактный чекпойнт нельзя честно соединить с исходными промптами. Нужен либо `--render`, либо компактный golden (finding F-2) |

Миссия называет `sft_step_1600` (v2b) как ориентир. Честный вывод: на нём гейт входа **не проходит** (0/10), поэтому боевая команда ниже использует фактический гейт-прошедший v2c `sft_step_4000`; замена на v2d возможна только после появления его журнала и поддержки compact-render. Порог гейта не подкручивается.

**Граница носителя (важно).** `tools/run_rl_roles.py` — алгоритмический слой: он потребляет кассету роллаутов, считает преимущества, клиппированный лосс и метрики, пишет журнал, но **не применяет шаг оптимизатора и не пишет RL-чекпойнт** (в файле нет `optimizer`/`update`/`ckpt`-пути, только `--sft-checkpoint` как пин). Генератор кассеты `tools/gen_rollouts.py` закрывает половину разрыва ROLLOUT-GEN; вторая половина — носитель шага в `net/` — всё ещё вне стадии (ADR-085 §«Результат реализации», `evidence/facts/role-model-v1-2026-11-28.json#/rlvr_stage_gap`). Поэтому команда §4.3 — **точная команда алгоритмического слоя и генерации кассеты**, а не полное обучение; без носителя шага она даёт измеренные лоссы/метрики на кассете и не меняет веса. Это finding F-7.

### 4.2. Предусловия (все обязательны)

```bash
# 1) GPU свободен (AD-7): обучение v2d завершено, чужих env.pocket_server нет
nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader
pgrep -af 'env.pocket_server' || true

# 2) Ветка фасада знает --decode-guard/--prompt-format
python -m env.pocket_server --help | grep -E 'decode-guard|prompt-format'

# 3) Журнал SFT несёт checkpoint.tree_hash и tokenizer.hash
SHARED="$HOME/gb10-shared"
SFT_JOURNAL="$HOME/axiom-feat/evidence/runs/axiom-sft-r9-v2c/stage-journal.json"
python3 -c 'import json,sys; j=json.load(open(sys.argv[1])); print(j["checkpoint"]["tree_hash"]); print(j["tokenizer"]["hash"] if "tokenizer" in j else j.get("tokenizer_hash"))' "$SFT_JOURNAL"

# 4) Токенизатор совпадает с пином журнала
TOK="$SHARED/datasets/axiom-slice-v1/tokenizer/tokenizer.model"
sha256sum "$TOK"
```

Если `checkpoint.tree_hash` или `tokenizer.hash` в журнале SFT отсутствуют — прогон не стартует (fail-closed, ADR-084 §2). Если `sha256(tokenizer.model)` не равен пину — тоже стоп.

### 4.3. Команда (один GPU-процесс, порт 8099)

```bash
cd "$HOME/axiom-eval"                 # чекаут основной линии (RLVR-RUN §2)
export SHARED="$HOME/gb10-shared"
export CKPT="$SHARED/checkpoints/sft-checkpoints-v2c-archive/sft_step_4000"
export TOK="$SHARED/datasets/axiom-slice-v1/tokenizer/tokenizer.model"
export TRAIN="$SHARED/datasets/roles/roles-v1-s1337/r9/train.jsonl"
export GOLDEN="$SHARED/datasets/roles/roles-v1-s1337/r9/golden.jsonl"
export OUT="evidence/runs/rl-roles-r9-2026-11-28"
export SFT_JOURNAL="$HOME/axiom-feat/evidence/runs/axiom-sft-r9-v2c/stage-journal.json"
export TREE_HASH="$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["checkpoint"]["tree_hash"])' "$SFT_JOURNAL")"
export TOK_HASH="$(sha256sum "$TOK" | cut -d' ' -f1)"

export XLA_PYTHON_CLIENT_MEM_FRACTION=0.32
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_FLAGS="--xla_gpu_autotune_level=0"
export JAX_COMPILATION_CACHE_DIR="$SHARED/jax-compile-cache"

# 1) Фасад: chat-v1, грамматика структуры, семантика свободна (ADR-084 §3a)
~/venv-axiom-0112/bin/python -m env.pocket_server \
  --config-path net/config-arch195m.json \
  --ckpt "$CKPT" \
  --tokenizer-dir "$(dirname "$TOK")" \
  --host 127.0.0.1 --port 8099 --max-len 8192 --seed 1337 \
  --prompt-format tokens --decode-guard r9 --no-repeat-ngram 4 --role-max-tokens 256

# 2) Гейт входа (ADR-084 §2): 8 промптов × группа 8, пороги не подкручиваются
python tools/gen_rollouts.py --gate-only \
  --base-url http://127.0.0.1:8099/v1 --model axiom-arch-slice \
  --prompts "$TRAIN" --role r9 --num-prompts 8 --group-size 8 \
  --temperature 1.0 --max-len 8192 --seed 1337

# 3) Кассета: 80 train-промптов × 8 = 640 роллаутов
python tools/gen_rollouts.py \
  --base-url http://127.0.0.1:8099/v1 --model axiom-arch-slice \
  --prompts "$TRAIN" --role r9 --num-prompts 80 --group-size 8 \
  --temperature 1.0 --max-new-tokens 256 --max-len 8192 --seed 1337 \
  --out "$OUT/rollouts.jsonl" --resume

# 4) Golden-кассета: 50 промптов × 1 (n = min(50, 314)) — тот же файл, --resume
python tools/gen_rollouts.py \
  --base-url http://127.0.0.1:8099/v1 --model axiom-arch-slice \
  --prompts "$GOLDEN" --role r9 --num-prompts 50 --group-size 1 \
  --temperature 0.0 --max-new-tokens 256 --max-len 8192 --seed 1337 \
  --out "$OUT/rollouts.jsonl" --resume

# 5) Стадия RLVR: 20 шагов × 4 промпта × группа 8, T=1, β=0, clipped_is
python tools/run_rl_roles.py \
  --train "$TRAIN" --golden "$GOLDEN" --rollouts "$OUT/rollouts.jsonl" \
  --role r9 --group-size 8 --prompts-per-step 4 --steps 20 \
  --temperature 1.0 --beta 0 --loss-fn clipped_is --clip-ratio 0.2 \
  --drop-constant-groups on --max-group-resamples 3 \
  --eval-every 10 --eval-n 50 --max-len 8192 --seed 1337 \
  --sft-checkpoint "$CKPT" --sft-tree-hash "$TREE_HASH" \
  --tokenizer-hash "$TOK_HASH" --budget-gpu-hours 2.0 \
  --out "$OUT"

# 6) Приёмка RL-чекпойнта (после стадии; n≥150 для R9, ADR-084 §5)
python tools/eval_roles.py \
  --base-url http://127.0.0.1:8099/v1 --model axiom-arch-slice \
  --golden "$GOLDEN" --roles r9 --n 150 --seed 1337 \
  --out "$OUT/acceptance.json"
```

Пояснения к флагам:

- `--tokenizer` есть у фасада и `run_rl_smoke.py` (offer-41); `run_rl_roles.py` пинит токенизатор полем `--tokenizer-hash` — в журнал идёт `tokenizer{source,hash}`, в боевой команде это sha256 реального `tokenizer.model`.
- `--beta 0` — KL выключен на первом прогоне (ADR-085 §6). Диагностический `kl_sample_train_mean` при этом всё равно считается по logprobs и пишется в журнал.
- `--max-len 8192` стоит и на фасаде, и в `gen_rollouts`, и в `run_rl_roles`: гейт `overflow_p95` и сервер считают один и тот же предел контекста (ADR-084 §2, `net/config.json`).
- `--eval-n 50` даёт ровно `min(50, |golden|)`: в коде `evaluate_golden` берёт `golden[:min(limit, len(golden))]` (`tools/run_rl_roles.py:914`). При golden 314 это 50.
- Golden-кассета генерируется с `temperature 0` и `group-size 1`: эвал детерминированный, лишние сэмплы не нужны.
- `--resume` дописывает golden-записи в тот же jsonl; читатель кассеты адресует записи по `(prompt_id, attempt, sample_index)`, конфликтов между train и golden нет.
- Для `--role mix` нужны R2-записи в снапшоте и R4 golden ≥ 17 (лучше 150): сейчас R2 в `roles-v1-s1337` отсутствует, R4 golden 11. Поэтому основная команда — `--role r9`; mix-вариант станет исполним после стыка R2 (offer-19) и расширения R4 golden (offer-20). Это не «урезание» ADR-084, а честная готовность данных.

### 4.4. Оценка роллаутов и GPU-минут

| Компонент | Вызовов модели | Основание |
|---|---:|---|
| train-кассета | 640 | 20 шагов × 4 промпта × группа 8 |
| пересэмплирование константных групп | +30 % ожидаемо, до +300 % (2 560) | `--max-group-resamples 3` |
| golden-кассета | 50 | `min(50, 314)` |
| гейт-проба | 64 | 8 промптов × 8 |
| **итого** | **≈ 946 ожидаемо; 2 674 худший** | |

Латентность (измеренная, не «целевая»): `evidence/runs/eval-r9-v2/acceptance-50.json#/latency` — `call_seconds` median **10,697 с**, p95 **12,684 с**, 95,73 ток/с; v2c-факт — 6–21 с/запрос (`evidence/facts/r9-v2c-eval-2026-11-28.json`); рабочая точка после компактной грамматики — 4–5 с/ответ.

- 946 × 4 с ≈ **63 мин**; 946 × 10,7 с ≈ **169 мин**;
- загрузка/компиляция фасада ≈ 3 мин; шаг оптимизатора 20 × 4 × 8 × ~160 ток. ≈ 102 тыс. ток. при 3–5 тыс. ток/с ≈ 20–34 с (<1 %);
- диапазон **1,1–2,9 GPU-ч**, смета **2,0 GPU-ч** (150 GPU-мин), лимит в команде `--budget-gpu-hours 2.0`.

Смета как артефакт: `evidence/facts/rl-roles-budget-2026-11-28.json` (схема `budget-estimate/v1`, `run_ref=rl-roles-2026-11-28`). Валидатор `tools/check_budget_gate.py::validate_estimate` даёт **0 ошибок** (PASS), лог — `evidence/runs/rlvr-smoke-2026-11-28/budget-check.log`. Канонический путь `evidence/budget/rl-roles-2026-11-28.json` **не записан**: каталог `evidence/budget/` вне границ ADR-176 и смонтирован read-only. Архитектору нужно перенести/утвердить файл в канонический каталог до старта, иначе C-041/AD-8 блокирует прогон (F-1).

---

## 5. Что прошло и что нет

| Критерий | Статус | Доказательство |
|---|---|---|
| 36+ тестов RLVR зелёные | **PASS** | 36 passed, имена §1.1 |
| `check_reward_isolation` PASS | **PASS** | exit 0, 0 нарушений, 5 файлов контура |
| smoke-журнал по схеме `axiom-rl-roles-journal/2` | **PASS** | два журнала, все поля §2.3, 0 домашних путей |
| стоп-правило ADR-085 | **PASS** | код `:957-1005`, тесты `:602/:618`, живой `stopped_no_delta` на 20 шагах |
| нет std-нормировки | **PASS** | код `:238-248`, тест `:327` |
| нет KL-члена лосса | **PASS** | сигнатура `compute_rollout_loss` без `beta/kl`, тест `:475` |
| точная GPU-команда | **PASS** | §4.3, чекпойнт v2c и пины из журнала |
| бюджет до запуска | **PARTIAL** | артефакт есть в `evidence/facts/`; канонический `evidence/budget/` недоступен (F-1) |
| без GPU-прогона | **PASS** | GPU не вызывался; AD-7 соблюдён |
| реальное обновление весов | **BLOCKED** | в `run_rl_roles.py` нет шага оптимизатора/записи чекпойнта; нужен носитель `net/` (F-7) |
| коммит | **BLOCKED** | `.git` указывает на отсутствующий gitdir, `spine` CLI в среде нет (F-6) |

---

## 6. Находки и блокеры

**F-1 (blocker, AD-8/C-041): канонический каталог сметы недоступен.**
`evidence/budget/` не входит в границы ADR-176 этого пакета и смонтирован read-only (`touch` → «Файловая система доступна только для чтения»). Смета записана в `evidence/facts/rl-roles-budget-2026-11-28.json`. Живой прогон не должен стартовать, пока файл не появится в `evidence/budget/rl-roles-2026-11-28.json` с утверждением архитектора. Это процессный блокер, не дефект кода.

**F-2 (major, готовность носителя): v2d compact несовместим с `run_rl_roles.py`.**
`run_rl_roles.py` собирает промпт через `eval_roles.request_messages` и не имеет `--render compact-v1`; чекпойнт v2d обучен на компактном входе. Соединять его с исходными промптами — значит мерить не тот вход. Нужен либо флаг render в RLVR-стадии (и в `gen_rollouts`), либо компактный golden. До этого фактический вход RLVR — v2c `sft_step_4000`.

**F-3 (major, провенанс бюджета в журнале): путь сметы захардкожен.**
`BUDGET_PLAN = "evidence/budget/axiom-rl-roles-v1.json"` (`tools/run_rl_roles.py:111`); `budget_block` читает только этот файл. С `--budget-gpu-hours 2.0` журнал запишет `budget.plan = evidence/budget/axiom-rl-roles-v1.json` (старая смета 1,5 ч), хотя новая смета — `rl-roles-2026-11-28`. Предложение: флаг `--budget-plan` или `run_ref` в смете; правку не делал, чтобы не менять поведение вне задачи.

**F-4 (major, приёмка mix): golden-эвал берёт первые N записей глобально, не по роли.**
`evaluate_golden` (`tools/run_rl_roles.py:914`) делает `golden[:min(limit, len(golden))]`. При `--role mix` и golden, где сначала идут 314 R9-записей, `--eval-n 50` измерит только R9; R4/R2 в `golden_before/after` не попадут. Для ADR-084 §5 (приёмка каждой роли отдельно) нужен per-role сэмплинг. До правки mix-прогон не даёт полной картины; основная команда §4.3 — `--role r9`.

**F-5 (major, fail-open пинов): журнал допускает `null` в пинах.**
`tokenizer_block` возвращает `hash=None`, если в `net/config.json` нет `tokenizer_hash` (`tools/run_rl_roles.py:1135-1148`); `sft_checkpoint.tree_hash` — просто `args.sft_tree_hash` (`:1243-1246`). Живой прогон обязан передать оба флага; инструмент сам не отказывает при их отсутствии. Боевая команда §4.3 передаёт `TREE_HASH` и `TOK_HASH` явно. Предложение: fail-closed для `--preflight-gate on` при пустых пинах.

**F-6 (process, среда чекаута): миссия, git и `spine` отсутствуют.**
Файл `.arch/swarm/MISSION-2026-11-28.md` в чекауте отсутствует; `.git` содержит `gitdir: …/axiom/.git/worktrees/…`, а каталога `~/axiom` нет; `spine` CLI не установлен. Поэтому `git commit`, `spine control check` и приёмка из TASK.md в этой среде невыполнимы. Артефакты отчёта и evidence записаны в разрешённые пути; коммит должен выполнить оркестратор/архитектор в живом чекауте. Это же объясняет единственный красный смежный тест §1.2 и предупреждение `SCAN-FALLBACK-FILESYSTEM` в §1.3.

**F-7 (blocker, носитель шага): `run_rl_roles.py` не обучает.**
Инструмент считает преимущества, клиппированный лосс и метрики по кассете, но не содержит шага оптимизатора и не пишет RL-чекпойнт (grep по `optimizer`/`update`/`ckpt` даёт только пин `--sft-checkpoint`). Следовательно, команда §4.3 не является полным RLVR-обучением: она проверяет алгоритмику и журнал на реальной кассете, но веса не меняет. Для живой стадии нужен носитель шага в `net/` (вторая половина ROLLOUT-GEN); без него «дельта golden» после прогона будет нулевой по построению, а не по качеству алгоритма. Это уже зафиксировано в ADR-085 §«Результат реализации» и `evidence/facts/role-model-v1-2026-11-28.json#/rlvr_stage_gap`; finding нужен, чтобы боевой запуск не выдал себя за обучение.

---

## 7. Board-записи

MCP `swarm_board_*` в этой сессии не экспонирован; записи оформлены файлом `docs/reviews/RLVR-SMOKE-2026-11-28.board.jsonl` в формате доски (как в предыдущих пакетах): `announce` о результате и `finding` F-1…F-7. Канал доски — файл в общем чекауте; при появлении MCP-доски записи переносятся без изменения содержания.

---

## 8. Ссылки

- `tools/run_rl_roles.py` (1565 строк), `tools/tests/test_run_rl_roles.py` (638 строк, 36 тестов)
- `tools/gen_rollouts.py` (1017 строк) — генератор кассеты «модель → jsonl», `--gate-only`
- `tools/run_rl_smoke.py` — стадия `rl_base_scheme` (`rl-stage-journal/v1`), не путать с журналом ролей; `--tokenizer` из offer-41
- `tools/check_reward_isolation.py` — страж AD-2/C-039
- `docs/adr/ADR-085-…:61` — схема журнала; `docs/adr/ADR-084-…` — гейт и бюджет
- `docs/specs/RLVR-RUN.ru.md` — порядок команд, предусловия, стоп-правила
- `evidence/runs/rlvr-smoke-2026-11-28/` — фикстуры, два журнала, скрипт воспроизведения, `schema-check.json` (sha256 журналов и проверка полей), `test-run.log`, `budget-check.log`, `artifacts.json` (манифест со sha256 всех артефактов пакета)
- `evidence/facts/rl-roles-budget-2026-11-28.json` — смета до запуска
- `evidence/runs/eval-r9-v2/acceptance-50.json#/latency` — измеренная латентность для сметы
- `evidence/facts/r9-v2b-eval-2026-11-28.json`, `evidence/facts/r9-v2c-eval-2026-11-28.json` — выбор чекпойнта

---

## 9. Итог

- RLVR-алгоритмика ADR-085 реализована и проверена: 36 тестов, живой CPU-smoke, стоп-правило, отсутствие std-нормировки и KL-члена лосса.
- Журнал `axiom-rl-roles-journal/2` содержит все затребованные поля; абсолютных домашних путей нет.
- Боевая команда готова для алгоритмического слоя и генерации кассеты: чекпойнт v2c `sft_step_4000`, 20 шагов × 4 промпта × группа 8, T=1, β=0, clipped_is, clip 0,2, eval-every 10, n=min(50,|golden|). Миссионный `sft_step_1600` (v2b) честно отбракован гейтом 0/10, v2d — ещё не готов и требует compact-render.
- **Полное обучение пока невозможно:** у стадии нет шага оптимизатора/записи RL-чекпойнта (F-7); команда измеряет лоссы на кассете, но не меняет веса.
- Смета 2,0 GPU-ч (≈946 вызовов модели, 1,1–2,9 ч диапазон) лежит в `evidence/facts/`; канонический `evidence/budget/` требует действия архитектора.
- GPU не запускался: AD-7 соблюдён. Живой прогон — после освобождения GB10, переноса сметы, носителя шага и (для mix) готовности R2/R4-данных.
