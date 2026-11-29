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

Остановки, которые считаются результатом, а не сбоем: `stopped_no_delta` (дельта golden ≤ 0 после 20 шагов), `no_viable_groups` (нет жизнеспособных групп), `gate_failed` (гейт входа). Все три пишутся в журнал с причиной.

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
