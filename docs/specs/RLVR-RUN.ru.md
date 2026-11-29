# RLVR-RUN — как исполнять RLVR ролей (порядок команд, гейты, стоп-правила)

- Статус: Proposed, исполняется после слияния ROLLOUT-GEN и освобождения GPU (AD-7)
- Основание: ADR-084 (форма стадии, гейт входа), ADR-085 (алгоритмика), ADR-082 §5, ADR-083 (`chat-v1`), ADR-078 (`sft_roles`), AD-7/AD-8
- Предмет: последовательность команд и критерии остановки. Числа не «уточняются на ходу»: пороги — из ADR-084 §2 и ADR-085 §2–9

## 1. Предусловия (все обязательны)

| Условие | Проверка | Провал |
|---|---|---|
| GPU свободен (AD-7) | `nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader` → 0 %, нет чужих `env.pocket_server` | ждать, не запускать |
| Фасад собран из основной линии | `python -m env.pocket_server --help` знает `--decode-guard` и `--prompt-format` | влить ветки |
| Чекпойнт SFT роли и его журнал | `stage-journal.json` несёт `tree_hash`, `tokenizer.hash`, `model_config` | нет — прогона нет |
| Токенизатор совпадает с журналом | sha256 `tokenizer.model` == `tokenizer.hash` | fail-closed, не «подставить» |
| Смета до запуска (AD-8) | `evidence/budget/<run-ref>.json` с `gpu_hours_estimate` | нет — не стартовать |

## 2. Фасад (одна нагрузка, порт 8099)

```bash
cd ~/axiom-eval            # чекаут основной линии
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.32 XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_FLAGS="--xla_gpu_autotune_level=0"
export JAX_COMPILATION_CACHE_DIR=$HOME/gb10-shared/jax-compile-cache

~/venv-axiom-0112/bin/python -m env.pocket_server \
  --config-path net/config-arch195m.json \
  --ckpt <каталог чекпойнта SFT роли> \
  --tokenizer-dir ~/gb10-shared/datasets/axiom-slice-v1/tokenizer \
  --host 127.0.0.1 --port 8099 --max-len 4096 --seed 1337 \
  --prompt-format tokens --decode-guard r9 --no-repeat-ngram 4 --role-max-tokens 256 \
  --guard-temperature request --return-ids
```

`--prompt-format tokens` — канон `chat-v1` (ADR-083); `--decode-guard r9` — структура гарантирована декодером, семантика свободна (ADR-084 §3a). `--guard-temperature request` — под грамматикой температура и top_p из запроса (T=1, top_p 0,95): сэмплированные роллауты с непустой дисперсией группы; по умолчанию `zero` — прежнее поведение. `--return-ids` — верхнеуровневые `prompt_ids`/`response_ids` в non-stream теле (и `return_ids: true` в `/health`): без них шаг оптимизатора невозможен.

> Для **честного on-policy режима** (раздел 9) фасад поднимается иначе: `--no-repeat-ngram 0` (no-repeat меняет распределение сэмплера и не входит в политику «модель × грамматика»), `--guard-temperature request`, `--return-ids`; команда и порядок перезагрузки — в разделе 9.

## 3. Гейт входа (ADR-084 §2) — до любой генерации кассеты

```bash
python tools/gen_rollouts.py --gate-only \
  --base-url http://127.0.0.1:8099/v1 --model axiom-arch-slice \
  --prompts data/r9-train.jsonl --role r9 --num-prompts 16 --group-size 8 --seed 1337
```

Гейт версии 2 (ADR-084 поправка №2 от 29.11). Проба — 16 групп: у генератора число промптов задаёт `--num-prompts 16` (число групп пробы — `probe_groups` в отчёте), у стадии — `--gate-probe-groups 16` (по умолчанию `prompts_per_step`). Пороги (не подкручиваются): `contract_shape ≥ 0,9`, `reward_std ≥ 0,2` (доля групп с непустой дисперсией), `overflow_p95 ≤ 1,0`, `json_valid ≥ 0,2` — доля роллаутов пробы с валидным JSON контракта роли (тот же разбор, что в награде роли; ADR-084 §2, критичная находка F1), прогноз кассеты `steps × prompts_per_step × group_size × p95(время роллаута) / 3600 ≤ 2 GPU-ч` (у генератора — `--plan-steps`/`--prompts-per-step`, по умолчанию 20 × 4). `decode_toks` остаётся в отчёте справочно: условие скорости версией 2 снято — его заменил бюджет времени кассеты. Условие `json_valid` входит и в вердикт гейта стадии (`run_rl_roles.compute_pre_rl_gate`): скелет `{"status":{"status":{` проходит `contract_shape` по префиксу, но обязан валить гейт по `json_valid=0`. **FAIL любого — стоп**: правится грамматика/данные, а не порог.

## 4. Кассета роллаутов

```bash
python tools/gen_rollouts.py \
  --base-url http://127.0.0.1:8099/v1 --model axiom-arch-slice \
  --prompts data/r9-train.jsonl --role r9 \
  --group-size 8 --prompts 32 --temperature 1.0 --max-new-tokens 256 \
  --seed 1337 --out evidence/rl-roles-r9/rollouts.jsonl --resume --require-ids
```

`--require-ids` — fail-closed: если ответ фасада не несёт `prompt_ids` и `response_ids`, генератор останавливается с причиной «фасад запущен без --return-ids: шаг оптимизатора невозможен» и ненулевым кодом. С id обе колонки пишутся верхними полями записи кассеты; журнал и `--gate-only` несут `ids_present`/`records_with_ids`.

Ожидаемый объём: 32 промпта × 8 = 256 роллаутов; при 3–5 с на роллаут — 13–21 мин. Кассета append-only, `--resume` докатывает недостающие пары `(prompt_id, sample_index)`.

**Важно:** гейт входа пробует промпты в `seeded_order` (детерминированный шаффл), поэтому кассета обязана покрывать **все** промпты окна, а не первые N файла. `--prompts` у генератора должен быть не меньше `--prompts-per-step` потребителя; иначе `contract_shape` падает в 0 и гейт fail-closed (проверено 28.11).

## 5. Шаг RLVR (алгоритмика ADR-085)

```bash
python tools/run_rl_roles.py \
  --train data/r9-train.jsonl --golden data/r9-golden.jsonl \
  --rollouts evidence/rl-roles-r9/rollouts.jsonl \
  --role r9 --group-size 8 --prompts-per-step 4 --steps 20 \
  --temperature 1.0 --beta 0 --loss-fn clipped_is --clip-ratio 0.2 \
  --drop-constant-groups on --max-group-resamples 3 \
  --pad-bucket 64 \
  --eval-every 10 --eval-n 50 --seed 1337 \
  --sft-checkpoint <путь> --sft-tree-hash <tree_hash> \
  --tokenizer-hash <sha256> --budget-gpu-hours 1.5 \
  --out evidence/rl-roles-r9
```

Остановки, которые считаются результатом, а не сбоем: `stopped_no_delta` (дельта golden ≤ 0 после 20 шагов), `stopped_golden_drop` (падение golden больше допуска `--stop-on-drop-tolerance` после порога `--stop-rule-steps`; раздел 9.6), `no_viable_groups` (нет жизнеспособных групп), `gate_failed` (гейт входа). Все пишутся в журнал с причиной; при остановках golden чекпойнт последнего шага сохраняется, код возврата 0.

## 6. Приёмка RL-чекпойнта

```bash
python tools/eval_roles.py --base-url http://127.0.0.1:8099/v1 --model axiom-arch-slice \
  --golden data/r9-golden.jsonl --roles r9 --n 150 --seed 1337 \
  --out evidence/rl-roles-r9/acceptance.json
```

Сравнение с SFT-чекпойнтом на том же golden: `json_valid` не хуже, `status_match` **строго выше** — иначе RL-чекпойнт не принимается, остаётся SFT, отрицательный результат фиксируется фактом (ADR-084 §5).

## 7. Откат и границы

- Откат роли: `mode: off` в конфиге ролей; откат модели — вернуть SFT-чекпойнт.
- Чекпойнты RL — отдельный каталог, SFT не перезаписывается.
- LLM-судья и внешние API в контуре награды запрещены (AD-2/C-039): `tools/check_reward_isolation.py` — страж.
- Пороги и веса награды после прогона не меняются; изменение — новая версия спеки/ADR.

## 8. Известные ограничения на 28.11

- `tools/run_rl_roles.py` реализует **алгоритмический слой** и потребляет кассету; генератор роллаутов — отдельный инструмент (`ROLLOUT-GEN`), шаг оптимизатора подключается носителем `net/` (ADR-085 §«Результат реализации»).
- GPU занят обучением v2d параллельной сессии (AD-7): RLVR-прогон не запускается до его завершения или явной координации.
- Скорость декода на 40M-базе 90–130 ток/с: бюджет роллаутов считать от неё, а не от «целевых» 300.
- Гейт версии 2 (ADR-084 поправка №2): скорость заменена бюджетом времени кассеты — условие `steps × prompts_per_step × group_size × p95(время роллаута) / 3600 ≤ 2 GPU-ч`; прежний порог 90 ток/с снят, `decode_toks` остаётся справочной метрикой отчёта.

## 9. Честный on-policy режим (29.11)

Требование владельца 29.11: «нужен честный RLVR». Кассетная стадия (разделы 4–5) учится на **off-policy** данных: сэмплы порождает SFT-политика, `logp_old` считается текущими параметрами (отношение ρ = 1, клип фиктивен), стоп-правило по golden пусто. Это не RL, а перевзвешивание чужой траектории. Честный режим делает роллауты шага порождением **текущей** политики.

**Инвариант:** роллауты шага k порождены политикой θ_k. После каждого шага оптимизатора сохраняется чекпойнт, фасад перезагружается с него, и 16-символьный префикс `tree_hash` из `GET /health` сверяется с `tree_hash_after` оптимизатора. Несовпадение — `reload_mismatch`, стадия падает fail-closed: обучать по роллаутам, порождённым не той политикой, запрещено.

### 9.1 Фасад

```bash
~/venv-axiom-0112/bin/python -m env.pocket_server \
  --config-path net/config-arch195m.json \
  --ckpt <каталог текущего чекпойнта> \
  --tokenizer-dir ~/gb10-shared/datasets/axiom-slice-v1/tokenizer \
  --host 127.0.0.1 --port 8099 --max-len 4096 --seed 1337 \
  --prompt-format tokens --decode-guard r9 --guard-temperature request \
  --no-repeat-ngram 0 --role-max-tokens 256 --return-ids
```

`--no-repeat-ngram 0` обязателен: no-repeat искажает распределение сэмплера, а политика честного шага — ровно «модель × грамматика». `--return-ids` обязателен: без `prompt_ids`/`response_ids` шаг оптимизатора невозможен. `/health` отдаёт `tree_hash` (16-символьный префикс `net.checkpoint.tree_hash(params)`), `ckpt`, `no_repeat_ngram`, `role_max_tokens`; до загрузки модели — `null`.

### 9.2 Стадия

```bash
python tools/run_rl_roles.py \
  --train data/r9-train.jsonl --golden data/r9-golden.jsonl \
  --provider http --base-url http://127.0.0.1:8099/v1 \
  --objective masked_pg --tokenizer ~/gb10-shared/datasets/axiom-slice-v1/tokenizer/tokenizer.model \
  --reload-cmd "<команда перезапуска фасада> {ckpt}" \
  --reload-timeout 900 \
  --role r9 --group-size 8 --prompts-per-step 4 --steps 20 \
  --temperature 1.0 --beta 0 --clip-ratio 0.2 --pad-bucket 64 \
  --eval-temperature 0 --eval-every 5 --eval-n 50 --seed 1337 \
  --optimizer on --policy-init checkpoint --sft-checkpoint <путь> \
  --checkpoint-dir ~/gb10-shared/checkpoints/rl-roles-r9 \
  --out evidence/rl-roles-r9
```

Порядок шага: роллауты на текущем фасаде → преимущества группы (ADR-085 §1) → градиент `masked_pg` → один шаг оптимизатора → чекпойнт каталога шага → команда `--reload-cmd` с подстановкой `{ckpt}` (shlex/subprocess, таймаут `--reload-timeout`, по умолчанию 900 с; ненулевой код — `reload_failed`) → полл `/health` до `status: ok` → тёплый запрос (`max_tokens=1`) → сверка `tree_hash` (`reload_mismatch`). В журнал шага пишутся `policy_tree_hash`, `reload {ckpt, seconds, warmup_seconds}`; в шапку — `on_policy: true`, `sampler {provider: http, base_url, temperature, top_p, max_new_tokens}`, `reload_cmd_enabled: true`.

Без `--reload-cmd` при `--provider http` и `--optimizer on` стадия не отказывает, но помечает результат: `on_policy: false` и предупреждение `off_policy_rollouts` — роллауты порождает статический сервер, а веса шага живут только в чекпойнте.

### 9.3 Объектив masked_pg

Роллауты идут под грамматикой: сэмпл порождается маскированным softmax при T=1, top_p=1, без no-repeat. Политика шага — `π_θ(a|s) = exp(z_a) / Σ_{b∈allowed(s)} exp(z_b)`, где `allowed(s)` — дополнение маски фасада (`RoleJsonGrammar` + `_TokenIndex` + `_RoleGuardDecoder.ban_fn` из `env/pocket_server.py`, реплика по префиксу `prompt_ids + response_ids[:t]`). Честный градиент — `∇[logp_raw(a) − logZ_allowed(s)]`, а не только `∇logp_raw`:

`L = −(1/N) Σ_i Σ_t A_i · (logp_raw(a_{i,t}) − logZ_allowed(s_{i,t}))`,

N — общее число токенов ответа в батче, `A_i` — преимущество роллаута по группе (без деления на std). Один шаг оптимизатора на батч: `logp_old` снимается до обновления, отношение old/new равно 1 по построению — в журнале `logp_ratio_identity: true`. Диагностика шага: `mask_term_mean` (средний logZ по позициям ответа), `entropy_masked`, `logp_old_masked`, `pg_loss`, `grad_norm`.

Гейт сэмплера: при `masked_pg` запросы идут `top_p=1.0`, `temperature=1.0`, а `/health` фасада обязан отдавать `no_repeat_ngram: 0` и `guard_temperature: "request"`; иначе `sampler_mismatch` с текстом, какими флагами поднять фасад. `--tokenizer` (путь к `tokenizer.model`) для `masked_pg` обязателен: индекс токенов (id → байты) строится из того же словаря, что у фасада.

`clipped_is` (по умолчанию) сохраняет прежнее поведение побайтово; `masked_pg` — новый опциональный объектив.

### 9.4 Golden-оценка и стоп-правило

Golden при `--provider http` идёт отдельной температурой `--eval-temperature` (по умолчанию равна `--temperature`; для честного прогона — `0.0`) и `top_p=1.0` при `masked_pg`; в журнале — `golden_eval {provider: http, temperature, n}`. Порог стоп-правила ADR-085 §10 задаётся флагом `--stop-rule-steps N` (по умолчанию 20): после N шагов дельта `status_match` на golden ≤ 0 останавливает прогон (`stopped_no_delta`). Теперь дельта настоящая — замеры «до/после» идут на текущей политике, а не на статическом SFT-сервере. Дополнительно `--stop-on-drop-tolerance X` (по умолчанию 0,0; раздел 9.6) включает стоп по падению golden (`stopped_golden_drop`).

### 9.5 Что считается честным ограничением

- **Один шаг оптимизатора на батч** — отношение старых и новых параметров равно 1 по построению; многоэпоховый вариант (`--inner-epochs`) намеренно не вводится.
- **T=1, top_p=1, no-repeat 0** — сэмплер ровно маскированный softmax; любая подмешанная эвристика (top_p<1, no-repeat) выводит роллауты из политики, по которой считается градиент.
- **Политика — «модель × грамматика»** — допустимое множество действий задаёт декодер фасада; KL в преимуществах (`--beta`) остаётся допустимой регуляризацией, отдельного KL-члена лосса нет (ADR-085 §6). При `--beta > 0` и `--optimizer on` опорой KL служит замороженный якорь `ref_params` (раздел 9.6), а не кассетные `ref_logprobs` — у HTTP-провайдера их нет.

Кассетный режим (разделы 4–5) остаётся для офлайн-отладки механики и описывается как **off-policy** прогон по сэмплам SFT-политики, а не как RL.

### 9.6 Итерация №2 (29.11): замороженный якорь и стоп по падению golden

Решение владельца 29.11 («согласен»): честный on-policy RLVR с якорем к SFT-политике и стопом по первому падению golden. Фон — прогон 29.11 (`evidence/facts/rlvr-onpolicy-2026-11-29.json`): train-награда −0,75 → −0,20, golden при T=0 0,92 → 0,18, β=0. В on-policy режиме `--beta` был фиктивен: `ref_logprobs` читались только из кассеты, у HTTP-провайдера их нет → KL = 0; стоп-правило — константа 20 шагов без стопа по падению.

**Флаги итерации:** `--beta 0.1 --lr 1e-5 --eval-every 1 --eval-n 50 --stop-rule-steps 1 --stop-on-drop-tolerance 0.10` (поверх флагов раздела 9.2).

**Замороженный якорь.** При `--beta > 0` и `--optimizer on` оптимизатор хранит `ref_params` — немедленную копию параметров политики на момент сборки (SFT-чекпойнт), которая не обновляется. Для каждого роллаута шага перед обновлением считаются `ref_logprobs` под `ref_params` (та же маска, что в целевой функции: для `masked_pg` — `logp_raw − logZ_mask`, для `clipped_is` — как `logp_new`) и кладутся в `spec.ref_logprobs`; если запись уже несёт `ref_logprobs` (кассета), они не пересчитываются. Дальше работает прежняя формула ADR-085 §6: `a_t = a + β·(avg_kl − kl_t)`, `kl_t = logp_policy − logp_ref`. Журнал: шаг — `ref_kl_mean` (средний per-token KL роллаутов шага к якорю), шапка — `anchor {enabled, beta, ref_tree_hash}`; `ref_tree_hash` обязан совпадать с `tree_hash_before`. `--beta > 0` при `--provider http` без якоря невозможен по построению (якорь есть всегда); при `--optimizer off` и `--beta > 0` поведение прежнее (KL только из кассеты).

**Стоп по падению golden.** `--stop-rule-steps N` (по умолчанию 20) заменяет константу `STOP_RULE_STEPS`; `--stop-on-drop-tolerance X` (по умолчанию 0,0): при `X > 0` на каждом golden-замере после шага ≥ N падение `after.status_match − before.status_match < −X` останавливает прогон статусом `stopped_golden_drop` (в журнал `stop_rule` пишутся причина, `step` и `delta`); при `X = 0` действует прежнее правило `stopped_no_delta` (дельта ≤ 0 после N шагов). Оба статуса — результат, а не сбой: код возврата 0, чекпойнт последнего шага сохраняется.

**Инвариант golden для стопа.** Golden-набор стоп-правила — отложенная валидация: его записи не входят в приёмку n=150 (раздел 6). Иначе стоп-правило подглядывает в приёмку, а выбор чекпойнта идёт по acceptance-набору; при пересечении наборов вердикт приёмки перестаёт быть честным.
