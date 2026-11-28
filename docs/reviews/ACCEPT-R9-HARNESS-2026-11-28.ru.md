# Приёмка R9 на n ≥ 150: каноническая команда, стоп-правила и честный NOT_MEASURED (28.11.2026)

- Статус: **NOT_MEASURED** — приёмочного артефакта R9 на n = 150 нет; GPU-прогон не исполнялся (AD-7: GB10 занят/недоступен). Инструмент приведён к стоп-правилам, механика проверена на CPU/stub.
- Решения: `ADR-080` (снапшот `roles-v1-s1337`, пин golden), `ADR-082` §5–§6 (порядок ролей, пороги), `AD-2` (механический вердикт), `AD-11` (бэкенд/точность/детерминизм/пути запиннены).
- Изменён: `tools/eval_roles.py`; тесты — `tools/tests/test_eval_roles.py`, `tools/tests/test_eval_roles_render.py`.
- Артефакты: `evidence/runs/eval-r9-v2/MANIFEST.json`, `evidence/runs/eval-r9-v2/harness-2026-11-28/`, `evidence/runs/eval-r9-v2/fixtures/`, `evidence/runs/eval-r9-v2/run-acceptance-r9-150.sh`.
- **Пороги не менялись**: `json_valid ≥ 0,95`, `schema_valid ≥ 0,95`, `status_match = 1,0`, `false_complete = 0`, `invented_step_refs = 0`; латентность — TTFT ≤ 2 000 мс, ≥ 130 ток/с, вызов ≤ таймаута.

## 1. Почему статус NOT_MEASURED, а не FAIL по части

До этой правки `eval_roles.py` выносил `PASS/FAIL` на любом объёме и на любых отказах: n = 50 и n = 20 считались «вердиктом», а прогон из 50 мгновенных 503 — «измеренной латентностью». Это противоречит `ADR-082` §6 и `AD-2`: вердикт на неполном объёме — не вердикт.

Правило теперь механическое:

- приёмочный объём — `n ≥ 150` (`--min-n 150`, по умолчанию); меньше — только `--diagnostic`, и такой прогон **никогда** не получает PASS/FAIL;
- сервер не поднялся (`/health` не отвечает) — `NOT_MEASURED`, запросы не отправляются;
- модель не загрузилась (503 на прогреве) — `NOT_MEASURED`, запросы не отправляются;
- измерено меньше 150 валидных ответов (ошибки/таймауты) — `NOT_MEASURED`;
- нет полного набора пинов AD-11 — `NOT_MEASURED`;
- sha256 golden не совпал с ожидаемым — `NOT_MEASURED`;
- исчерпан общий лимит `--max-runtime` (AD-8) — `NOT_MEASURED`.

Старые артефакты `acceptance-50.json`, `acceptance-20-guard5.json`, `acceptance-50-guard.json` остаются на диске как исторические, но **в вердикт не входят** (таблица §8, машинно — `MANIFEST.json`).

## 2. Что изменено в `tools/eval_roles.py`

| Было | Стало |
|---|---|
| `verdict: PASS/FAIL` на любом n | `status` и `acceptance_status` ∈ `PASS/FAIL/NOT_MEASURED`; `verdict` — зеркало `status` для совместимости |
| n = 50/20 давали FAIL | n < 150 → `NOT_MEASURED`, причина `n_below_acceptance_volume` |
| 50 × 503 давали FAIL, а `latency.passed=true` | отказы не считаются латентностью; все ошибки → `all_requests_failed` / `measured_n_below_acceptance_volume` |
| нет проверки сервера | `GET /health` + прогрев `max_tokens=1` (фасад грузит модель лениво; прогрев отделяет загрузку/компиляцию от TTFT) |
| нет пинов окружения | `pins`: backend, precision, determinism, seed, ckpt+`tree_hash`, tokenizer, config, sha256 golden, sha256 кода; расхождение с env — стоп |
| нет лимита стоимости | `--max-runtime` (AD-8): исчерпание — `NOT_MEASURED`, без «частичного PASS» |
| отчёт без причины | `stop_rules[]` (код + факт) и `not_measured_reasons[]` |

Коды возврата: `0` — PASS, `1` — FAIL, `2` — ошибка входа, `3` — NOT_MEASURED (в т.ч. недоступный сервер и объём ниже приёмочного).

В отчёте появились: `scope` (`role_acceptance | mechanics_only | keyword_baseline`), `acceptance_eligible`, `n_requested`, `n_min`, `requested_roles`, `health` (сырой `/health` + прогрев), `pins`, у ролей — `measured_n` и `status`.

## 3. Каноническая команда приёмки n = 150

Полный исполняемый скрипт: `evidence/runs/eval-r9-v2/run-acceptance-r9-150.sh` (`bash -n` — OK; на GPU не запускался). Он делает префлайт, поднимает фасад, греет модель и запускает эвал; артефакт — `acceptance-r9-150.json`, статус — `STATUS.txt`.

### 3.1. Пины окружения (до `import jax`)

```bash
export NET_JAX_BACKEND=gpu
export JAX_PLATFORMS=cuda
export JAX_DEFAULT_MATMUL_PRECISION=highest
export AXIOM_COMPUTE_DTYPE=fp32
export XLA_FLAGS="${XLA_FLAGS:+$XLA_FLAGS }--xla_gpu_deterministic_ops"
```

Префлайт (обязателен, иначе `NOT_MEASURED`):

```bash
python3 tools/check_gb10_single_load.py          # AD-7: одна нагрузка
python3 tools/check_precision_pinning.py --profile gate --python "$PY" --case-dir "$REPO"
```

### 3.2. Сервер

Инкумбент — v2c `sft_step_4000` (27/30 на зонде, `evidence/facts/r9-v2c-eval-2026-11-28.json`); чекпойнт и `tree_hash` берутся из stage-journal, не из памяти.

```bash
cd "$REPO"
TREE=$(python3 -c 'import json,sys; print((json.load(open(sys.argv[1]))["checkpoint"] or {}).get("tree_hash",""))' "$JOURNAL")

python3 -m env.pocket_server \
    --config-path net/config-arch195m.json \
    --ckpt "$CKPT" \
    --tokenizer-dir "$TOKENIZER_DIR" \
    --host 127.0.0.1 --port 8099 \
    --seed 1337 --max-len 8192 \
    --prompt-format tokens \
    --decode-guard r9 \
    --role-max-tokens 1024 \
    --no-repeat-ngram 0
```

Критично: запуск **только** как `python3 -m env.pocket_server` (не скриптом `env/pocket_server.py`). Именно отсутствие `-m` дало 50 × 503 в `acceptance-50-guard.json`: `net` не импортировался.

### 3.3. Эвал

```bash
python3 tools/eval_roles.py \
    --base-url http://127.0.0.1:8099/v1 \
    --model axiom-arch-slice \
    --golden "$GOLDEN" \
    --roles r9 \
    --n 150 --min-n 150 \
    --timeout 90 --max-runtime 2100 \
    --render none --seed 1337 \
    --backend gpu --precision highest \
    --determinism xla_gpu_deterministic_ops \
    --ckpt "$CKPT" --ckpt-tree-hash "$TREE" \
    --tokenizer "$TOKENIZER_DIR/tokenizer.model" \
    --config net/config-arch195m.json \
    --server-prompt-format tokens --decode-guard r9 \
    --role-max-tokens 1024 --no-repeat-ngram 0 \
    --expect-golden-sha256 abc3675d90f306557dd84959bad12c5e404250f229fc1d480f414d94cc14f6c2 \
    --health-timeout 5 --warmup-timeout 420 \
    --out evidence/runs/eval-r9-v2/acceptance-2026-11-28/acceptance-r9-150.json
```

Значения по умолчанию в скрипте: `CKPT=~/gb10-shared/checkpoints/sft-checkpoints-v2c-archive/sft_step_4000`, `JOURNAL=~/axiom-feat/evidence/runs/axiom-sft-r9-v2c/stage-journal.json` (fallback: `~/gb10-shared/runs/axiom-sft-r9-v2c/stage-journal.json`), `GOLDEN=~/gb10-shared/datasets/roles/roles-v1-s1337/r9/golden.jsonl` (314 записей, берутся первые 150), `TOKENIZER_DIR=~/gb10-shared/datasets/axiom-slice-v1/tokenizer`.

## 4. Пины AD-11 (записываются в отчёт машинно)

| Пин | Значение | Чем подтверждается |
|---|---|---|
| Бэкенд | `NET_JAX_BACKEND=gpu`, `JAX_PLATFORMS=cuda` | env + `check_precision_pinning --profile gate`; расхождение env с `--backend` — стоп |
| Точность | `JAX_DEFAULT_MATMUL_PRECISION=highest`, `AXIOM_COMPUTE_DTYPE=fp32` | тот же страж: политика `highest` и CUDA-устройство |
| Детерминизм | `XLA_FLAGS=--xla_gpu_deterministic_ops` | env до `import jax` + страж ADR-013 |
| Seed | `1337` (запрос и сервер) | `x-axiom-seed`/`x_axiom_seed`; расхождение — `seed_mismatch` |
| Раскладка | `chat-v1`, `--prompt-format tokens` (BOS + EOS-разделители) | пин `server_prompt_format`; иначе `environment_pins_incomplete` |
| Декод | greedy (`temperature=0`), `--decode-guard r9`, `--role-max-tokens 1024`, `--no-repeat-ngram 0`, request `max_tokens=1024` | пины в отчёте |
| Модель | `net/config-arch195m.json` sha256 `e520b4f96127c8c4ec5e22485a29bfe9790f06ee37cd591d636e3ce6aaf97649` | пин `config` |
| Чекпойнт | `sft-checkpoints-v2c-archive/sft_step_4000` + `tree_hash` из journal | пин `checkpoint`; пусто → стоп |
| Токенизатор | `tokenizer.model` (sha256 `03277bf1…` по фактам) | пин `tokenizer` |
| Golden | `roles-v1-s1337/r9/golden.jsonl`, sha256 `abc3675d90f306557dd84959bad12c5e404250f229fc1d480f414d94cc14f6c2` | `--expect-golden-sha256`; несовпадение — стоп |
| Код | `tools/eval_roles.py` sha256 `8befe40effb890ca524e092f30de80fae14bc9dcd5a0d5e59dbf0817dd31e97d`; `env/pocket_server.py` sha256 `fbfa601489f768c9f27bc358f976c7357658ce98e753f50f8607f5773d1fa348` | `pins.code_sha256` |
| Таймауты | 90 с/запрос, 2100 с на прогон, 420 с прогрев (суммарно ≤ 0,7 GPU-ч) | `pins.timeout_seconds`, `max_runtime_seconds` |

Остаточный разрыв, названный честно: `/health` этой ревизии не отдаёт бэкенд/точность/`tree_hash`, поэтому пины — операторские + проверка `check_precision_pinning.py` в том же окружении. Вердикт без строки пинов не выносится, но «сервер сам подтвердил чекпойнт» эта ревизия не обеспечивает; для этого нужен `/health` с идентичностью (ADR-083 §5) — отдельная работа, не подмена пинов.

## 5. Стоп-правила (машинные коды)

| Код | Условие | Что делает эвал |
|---|---|---|
| `golden_sha256_mismatch` | sha256 golden ≠ `--expect-golden-sha256` | `NOT_MEASURED`, запросы не шлёт |
| `environment_pins_incomplete` | нет backend/precision/determinism/ckpt/tree_hash/tokenizer/tokens/guard роли | `NOT_MEASURED`, запросы не шлёт |
| `environment_pin_mismatch` | env (`NET_JAX_BACKEND`, `JAX_PLATFORMS`, `JAX_DEFAULT_MATMUL_PRECISION`, `XLA_FLAGS`) расходится с флагами | `NOT_MEASURED` |
| `n_below_acceptance_volume` | `--n < --min-n` | `NOT_MEASURED` (без `--diagnostic` — запросы не шлёт) |
| `golden_below_acceptance_volume` | в golden меньше `--min-n` записей роли | `NOT_MEASURED` |
| `server_unavailable` | `/health` не отвечает | `NOT_MEASURED`, 0 запросов |
| `model_not_loaded` | прогрев вернул 503/ошибку | `NOT_MEASURED`, 0 измеряемых запросов |
| `all_requests_failed` | все ответы — ошибки | `NOT_MEASURED` (не FAIL) |
| `measured_n_below_acceptance_volume` | валидных ответов < 150 | `NOT_MEASURED` |
| `seed_mismatch` | сервер вернул другой seed | `NOT_MEASURED` |
| `runtime_budget_exceeded` | исчерпан `--max-runtime` | `NOT_MEASURED` (AD-8) |

`--diagnostic` разрешает справочный прогон ниже объёма/без пинов: числа пишутся, но `acceptance_status` остаётся `NOT_MEASURED`, причина `diagnostic_requested` видна в отчёте.

Понижение самого `--min-n` ниже 150 без `--diagnostic` — ошибка входа (код 2, отчёт не пишется): объём приёмки нельзя «уменьшить» флагом.

## 6. Что считается PASS / FAIL / NOT_MEASURED

- **PASS** — только при `scope=role_acceptance`, `--min-n ≥ 150` (по умолчанию 150; понижение без `--diagnostic` запрещено), `measured_n ≥ 150`, `errors = 0`, полных пинах и всех порогах R9 + латентности одновременно.
- **FAIL** — приёмочный объём и пины выполнены, но хотя бы один порог не достигнут. Пороги не подкручиваются; FAIL публикуется как есть.
- **NOT_MEASURED** — любое из стоп-правил §5, а также `mechanics_only` (stub) и `keyword_baseline` (R2 без модели). Это не «мягкий PASS» и не «частичный FAIL»: вердикта нет.
- Отдельно: при `--decode-guard r9` `json_valid = 1,0` — свойство грамматики, а не качества. Семантику измеряет только `status_match` (оговорка ADR-082 Consequences/Negative).

## 7. Ожидаемые числа на n = 150 (прогноз, не вердикт)

Источник — инкумбент v2c (`sft_step_4000`): 27/30 `json_valid` и `status_match` на первых 30 golden без грамматики; guard r9 на первых 5 — 5/5 (`evidence/facts/r9-v2c-eval-2026-11-28.json`).

R9 не делит golden на «позитивы» и `null`, в отличие от R2: порог `status_match = 1,0` применяется ко всем 150 записям. «Порог по позитивам» (`positives_n`, `null_precision`, >2 SE) — отдельная метрика R2 (offer-34); здесь она не меняется и не подменяет R9.

| Метрика | Ожидание | Порог | Ожидаемый вклад |
|---|---|---|---|
| `json_valid` | 1,0 (грамматика), если guard не дедлочит | ≥ 0,95 | pass структуры; **не** свидетельство качества |
| `schema_valid` | 1,0 | ≥ 0,95 | pass структуры |
| `status_match` | ≈ 0,90 (27/30; Wilson 95 % ≈ [0,74; 0,97]) | **= 1,0** | **FAIL** (для 1,0 нужно 150/150) |
| `false_complete` | 0 | = 0 | ожидается pass; иначе FAIL |
| `invented_step_refs` | 0 | = 0 | ожидается pass |
| TTFT median | 6–21 с/запрос (v2c без guard) | ≤ 2 000 мс | **FAIL** |
| ток/с median | ≈ 95 (v2b n=50) / 13,35 (guard + no-repeat 5, дедлок) | ≥ 130 | **FAIL** |

Итог: **ожидается FAIL по `status_match` и латентности**, с публикацией числа независимо от ожидания. Если guard уйдёт в whitespace-цикл/дедлок и часть запросов упрётся в таймаут 90 с — измеренных ответов станет <150, и статус будет **NOT_MEASURED** (это не FAIL модели, а отказ декодера; разбор — отдельно). `--no-repeat-ngram 0` выбран сознательно: дедлок наблюдался при no-repeat 5 (`acceptance-20-guard5.json`).

Бюджет: `evidence/budget/axiom-eval-r9-v2b.json` — 0,7 GPU-ч. Скрипт ограничивает прогон 2100 с (0,58 ч) + прогрев ≤ 420 с (0,12 ч) = ≤ 0,7 ч. Если лимит исчерпан до 150 ответов — `NOT_MEASURED` и разбор; тихо поднимать лимит нельзя (AD-8), вопрос о бюджете — архитектору до повторного запуска.

## 8. Недействительные прогоны: что не входит в вердикт и почему

Машинно: `evidence/runs/eval-r9-v2/MANIFEST.json`. Файлы не удалены — это исторические артефакты.

| Файл | n | Ошибок | Записанный verdict | Почему не в вердикте |
|---|---|---|---|---|
| `acceptance-50.json` | 50 | 0 | FAIL | n = 50 < 150: диагностика без грамматики; 0/50 — справочное число, не приёмочный объём |
| `acceptance-20-guard5.json` | 20 | 0 | FAIL | n = 20 < 150 **и** guard + `--no-repeat-ngram 5` дал whitespace-цикл/дедлок (median 38,4 с, 13,35 ток/с) — диагностика дефекта декода |
| `acceptance-50-guard.json` | 50 | **50** | FAIL | 50/50 — 503 `model_not_loaded`: фасад запущен без `-m env.pocket_server`; `latency.passed=true` — артефакт подсчёта мгновенных отказов (исправлено в `eval_roles`) |
| `~/gb10-shared/runs/axiom-eval-r9-v2b/eval-r9-150.json` | 72 | — | — | остановлен на 72/150; частичная агрегация не опубликована; основание остановки позже признано ошибочным |
| `evidence/sft-v1-2026-11-26/eval-roles-r9-50.json` | 50 | — | — | v1-чекпойнт, раскладка до `chat-v1`; историческая диагностика |
| `evidence/facts/r9-v2c-eval-2026-11-28.json#/results` | 30 | — | — | зонд 27/30, `max_tokens=384`, без полной приёмки; источник ожиданий, не вердикт |

## 9. CPU/stub-проверка механики (исполнена, GPU не нужен)

Фикстуры — синтетика с `meta.mechanics_only=true` (`evidence/runs/eval-r9-v2/fixtures/README.md`), **не golden**; в вердикт не входят (ADR-080 §2, AD-12).

| Прогон | Команда (сокращённо) | `status` | `acceptance_status` | Числа |
|---|---|---|---|---|
| `harness-2026-11-28/mechanics-5-ideal-a.json` | `--stub-responses responses-ideal-5 --n 5` | PASS | NOT_MEASURED (`mechanics_only`) | R9 1,0/1,0/1,0; n=5; latency pass |
| `mechanics-5-mutant.json` | `--stub-responses responses-mutant-5 --n 5` | FAIL | NOT_MEASURED | `json_valid 0,8`, `status_match 0,6`, `false_complete 1` — метрика различает |
| `stop-server-down.json` | живой `--base-url http://127.0.0.1:9/v1 --n 150 --min-n 150` | NOT_MEASURED | NOT_MEASURED | причина `server_unavailable`, n=0, запросы не отправлялись |
| `stop-n5-diagnostic.json` | живой CPU-фикстур-сервер, `--diagnostic --n 5 --min-n 150` | NOT_MEASURED | NOT_MEASURED | n=5: `json_valid 1,0`, `status_match 0,2`; причины `n_below…`, `golden_below…`, `diagnostic_requested` |

Детерминизм харнесса: два прогона `mechanics-5-ideal` с одинаковым входом дают побайтно одинаковый отчёт без `generated_at`; sha256 канонического JSON — `941b5eae55347d7a315f012702a97af42eb12d0bc7158fa483f10a0fa8e27450`.

Тесты: `pytest tools/tests/test_eval_roles.py tools/tests/test_eval_roles_render.py -q` → **38 passed**. Полный `tools/tests` в этой среде не собирается (`test_a4_*` требуют git-репозиторий, `test_bf16_*`/`test_eval_checkpoint` — numpy); это ограничение среды, не регрессия изменённых файлов.

## 10. Что не сделано и что блокирует

1. **GPU-прогон n = 150 не исполнен.** AD-7: GB10 занят/недоступен; второй нагрузки не поднимали. Команда для cc-gpu готова — `run-acceptance-r9-150.sh`; после освобождения она даёт `acceptance-r9-150.json` и `STATUS.txt`.
2. **Коммит в этом окружении невозможен.** `.git` рабочего дерева указывает на отсутствующий gitdir (`…/axiom/.git/worktrees/swarm-cw-impl-…`); `git status` падает с «не является репозиторием». Изменения лежат в разрешённых путях (`tools/**`, `docs/reviews/**`, `evidence/facts/**`, `evidence/runs/**`); коммит должен сделать владелец чекаута/харнесс. Это процессный блокер, а не дефект кода; фиксируется честно.
3. **`/health` не отдаёт идентичность чекпойнта** (ADR-083 §5): пины чекпойнта — операторские + сверка с stage-journal в скрипте. Для машинного подтверждения нужен расширенный `/health` — отдельная задача, вне границ этой.
4. **Пороги не менялись** — ни один; `--min-n` — объём приёмки, а не порог качества, и понижается только с `--diagnostic` (вердикта не даёт).

## 11. Воспроизведение CPU-механики

```bash
cd "$REPO"   # корень чекаута с tools/eval_roles.py
python3 tools/eval_roles.py \
  --golden evidence/runs/eval-r9-v2/fixtures/r9-mechanics-5.jsonl \
  --roles r9 --n 5 \
  --stub-responses evidence/runs/eval-r9-v2/fixtures/responses-ideal-5.jsonl \
  --out evidence/runs/eval-r9-v2/harness-2026-11-28/mechanics-5-ideal-a.json   # PASS (механика)

python3 tools/eval_roles.py \
  --golden evidence/runs/eval-r9-v2/fixtures/r9-mechanics-5.jsonl \
  --roles r9 --n 5 \
  --stub-responses evidence/runs/eval-r9-v2/fixtures/responses-mutant-5.jsonl \
  --out evidence/runs/eval-r9-v2/harness-2026-11-28/mechanics-5-mutant.json      # FAIL (механика)

python3 tools/eval_roles.py \
  --golden evidence/runs/eval-r9-v2/fixtures/r9-mechanics-150.jsonl \
  --roles r9 --n 150 --min-n 150 \
  --base-url http://127.0.0.1:9/v1 \
  --backend gpu --precision highest --determinism xla_gpu_deterministic_ops \
  --ckpt /models/sft_step_1600 --ckpt-tree-hash 8331840f \
  --tokenizer /models/tokenizer.model --decode-guard r9 \
  --out evidence/runs/eval-r9-v2/harness-2026-11-28/stop-server-down.json        # exit 3, NOT_MEASURED
```

## 12. Откат

Изменения аддитивны: новые поля отчёта, новые стоп-правила, новые CLI-флаги. Откат — вернуть `tools/eval_roles.py` и тесты предыдущей ревизии; артефакты `evidence/runs/eval-r9-v2/**` можно удалить, они не участвуют в обучении. Обученные чекпойнты не затронуты; данных не пересобирали; пороги не меняли.
