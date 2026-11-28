# RLVR: шаг оптимизатора и чекпойнт политики (finding-34) — 28.11.2026

- Статус: **шаг реализован и проверен на игрушечном носителе; orbax-путь на `net/` и живой прогон — за хостом** (в песочнице нет `jax`/`orbax`, GPU не запускался — AD-7).
- Предмет: `tools/run_rl_roles.py` — finding-34 A10: группы/преимущества/лосс/метрики считались, но веса не обновлялись и чекпойнт политики не писался; провайдеры были только `Cassette`/`Zero`, поэтому RLVR давал тождественный ноль по построению.
- Решения: `ADR-085` (преимущество без std, фильтр константных групп, grade-then-clamp, клиппированный IS ε=0,2, KL в преимуществах), `ADR-084` (форма стадии), `ADR-083` (`chat-v1`), `ADR-176` (границы записи).
- Артефакты: `tools/run_rl_roles.py`, `tools/tests/test_run_rl_roles_optimizer.py`, `evidence/runs/rlvr-optimizer-step-2026-11-28/toy-step-evidence.json`.

## 1. Что изменено

| Файл | Изменение |
|---|---|
| `tools/run_rl_roles.py` | добавлен `JaxPolicyBackend` (носитель `net/model.py` + `net/optimizer.py` + `net/checkpoint.py`), `PolicyOptimizer` (батч → преимущества → logp_new → клиппированный IS → градиент → обновление), `HTTPProvider` (OpenAI-совместимый фасад `env.pocket_server`), `build_provider`, `build_optimizer`, `tiny_model_config`, `load_policy_checkpoint`; журнал `axiom-rl-roles-journal/2` расширен блоками `optimizer`, `policy_checkpoint`, `policy_eval`; в `step_history` добавлены `entropy`, `grad_norm`, `pg_loss`, `optimizer_status` |
| `tools/tests/test_run_rl_roles_optimizer.py` | новый файл: 8 тестов механики на `ToyBackend` (чистый Python) + HTTP-провайдер + fail-closed без токенных id; 2 host-only теста на настоящем `net/` (2 слоя, vocab 32, orbax) |
| `evidence/runs/rlvr-optimizer-step-2026-11-28/toy-step-evidence.json` | машиночитаемые числа игрушечного прогона (хеши, метрики шага, golden до/после, список host-only) |

Алгоритмический слой по-прежнему **не импортирует `jax` на уровне модуля**: импорт ленивый, внутри `JaxPolicyBackend`, поэтому кассетные прогоны, награда и тесты без ML-стека работают как раньше. Перед `import jax` вызывается `jax_preflight.ensure_mem_fraction()` (ADR-041).

## 2. «Было → стало»

| Узел | Было | Стало |
|---|---|---|
| Шаг стадии | `run_step()` считает группы, преимущества, лосс по кассете; параметры не меняются | `run_step(optimizer=...)` вызывает `PolicyOptimizer.step_groups()`: `logp_new` считается той же моделью `net/model.py`, градиент — `jax.value_and_grad` от клиппированного IS, обновление — `net/optimizer.make_step` (fp32-мастер) |
| Метрики шага | `loss`, `clip_frac` (по кассете), `kl_sample_train_mean` | `loss` (клиппированный IS), `pg_loss` (диагностика policy gradient), `clip_frac`, `entropy`, `grad_norm`, `ratio_mean`, `tokens`, `rollouts_updated`; всё в `step_history` и `optimizer.*_history` |
| Чекпойнт | нет | `policy_checkpoint{path, tree_hash, step, seed, format, optimizer_tree_hash, params_dir, optimizer_dir, manifest}`; orbax: `params/` + `optimizer/` + `meta.json`, атомарная запись через временный каталог |
| Вход чекпойнта | `--sft-checkpoint` только пинился в журнал | `--policy-init checkpoint` загружает SFT-дерево (поддержаны оба раскладки: orbax-корень SFT и `<dir>/params` нашего чекпойнта); `--policy-init random` — синтетический старт |
| Провайдеры | `Cassette`/`Zero` | `HTTPProvider` (`POST {base_url}/chat/completions`, `urllib`, без jax); `--provider auto/cassette/zero/http`; `auto` сохраняет прежнее поведение |
| Токенные id | не переносились | `Prompt.prompt_ids/response_ids`, `RolloutSpec.prompt_ids/response_ids`; кассета и HTTP-ответ читают их; без id шаг **fail-closed** (`optimizer_no_token_ids`), а не «тихий ноль» |
| Golden «до/после» | провайдер фиксирован → числа не менялись | добавлен `policy_eval` (teacher-forced NLL/энтропия политики на оракульном ответе) и `golden_*.policy`; при `--optimizer on` дельта видна даже при неизменном `status_match` провайдера |
| Тесты | 36 | 36 прежних + 8 новых зелёных (песочница) + 2 host-only `jax` (skip без jax); `test_gen_rollouts.py` — 12 зелёных |

## 3. Алгоритмика шага (ADR-085)

1. **Батч** — жизнеспособные группы шага (фильтр константных групп, grade-then-clamp и MinViableGroup уже отработали до шага).
2. **Преимущества** — `a_i = r_i − mean(r)` по группе, **без деления на std**; для взятых роллаутов группы преимущества пересчитываются заново, чтобы центрирование не зависело от отброшенных записей. При `--beta > 0` KL добавляется в преимущества (`β·(avg_kl − kl_t)`), отдельного KL-члена лосса нет.
3. **logp_new** — `net.model.forward` по `prompt_ids + response_ids`, `log_softmax` по позициям ответа; промпт из суммы исключён. `chunk_size` поднимается до длины входа (как в RL-смоуке) — паддинг нулями в KDA-backward даёт NaN.
4. **Лосс** — `min(ρ·a, clip(ρ, 1−ε, 1+ε)·a)`, `ρ = exp(logp_new − logp_old)`, ε=0,2; нормировка на **общее** число токенов батча, поэтому сумма градиентов роллаутов = градиент батч-лосса.
5. **Градиент и обновление** — `jax.value_and_grad`; глобальная норма считается до клипа (`--grad-clip`, по умолчанию 0 — выключен); обновление — `net/optimizer.make_step` с `master_dtype="fp32"` (Per-Head Muon + AdamW, как SFT).
6. **Диагностика** — `loss` на on-policy шаге равен 0 по построению: `ρ=1`, `Σa=0`; это **не** отсутствие обучения, градиент ненулевой. Поэтому добавлен `pg_loss = −Σ(a_t·logp_new_t)/N` — он отличает «шаг есть» от «шага нет». В отчёте и журнале это обозначено явно.

## 4. Числа игрушечного прогона (песочница, `ToyBackend`, без jax)

Носитель: `logits = W[prev] + b`, vocab 32, чистый Python; 1 группа, 4 роллаута, 12 токенов ответа на шаг; seed 7, lr 0,5, ε=0,2.

| Метрика | Шаг 1 | Шаг 2 |
|---|---|---|
| `loss` (клиппированный IS) | 0,0 | 0,0 |
| `pg_loss` (диагностика) | 0,01452643 | 0,00420392 |
| `clip_frac` | 0,0 | 0,0 |
| `entropy` | 3,46220814 | 3,46238388 |
| `grad_norm` | 0,14366880 | 0,14372822 |
| `ratio_mean` | 1,0 | 1,0 |
| `rollouts_updated` | 4 | 4 |
| `tokens` | 12 | 12 |

| Свойство | Значение |
|---|---|
| `tree_hash` до шагов | `def0c232e7efc1efff5ee77a0e53c6c7aa8b0f222ec1495109374659cfc624fb` |
| `tree_hash` после 2 шагов | `7dedf4250b1c0b45f99f7b50d006b258c921b31a3f59c12615b8a5d25b58d14e` |
| Параметры изменились | да (`before != after`) |
| Чекпойнт прочитан обратно | да, `tree_hash` совпал с `meta.json` |
| Повтор с seed 7 | тот же `tree_hash` |
| Другой seed (8) | другой `tree_hash` (`51268696…`) |
| Golden `mean_nll` до/после | 3,56545788 → 3,52655505 (Δ = −0,03890283) |
| Golden `mean_entropy` до/после | 3,46217254 → 3,46215521 |

Оговорка: это числа **игрушечного носителя** для проверки механики; они не являются числами модели `net/` и не подменяют приёмку RLVR. Числа настоящего носителя (2 слоя, vocab 32, orbax) снимаются host-only тестами — команда в §6.

## 5. Чекпойнт политики

Раскладка (orbax, как SFT, плюс состояние оптимизатора):

```text
<checkpoint-dir>/step-000002/
  params/            # orbax-дерево параметров (net/checkpoint.save_checkpoint)
    manifest.json    # checkpoint_hash, format=orbax, master_dtype
  optimizer/         # orbax-дерево состояния (Muon/AdamW)
    manifest.json
  meta.json          # schema, format, step, seed, tree_hash, optimizer_tree_hash,
                     # lr, clip_ratio, loss_fn, grad_clip, beta, kl_discount,
                     # policy_init, checkpoint_source, vocab_size,
                     # steps_updated, tokens_updated
```

- Запись атомарная: `<dir>.tmp` → `os.replace`; при падении на позднем шаге финальный чекпойнт пишется в `finally` по последнему **успешному** `steps_updated`, а не по номеру попытки.
- По умолчанию каталог чекпойнтов — `~/gb10-shared/checkpoints/rl-roles/<имя out>`, а не рабочий каталог (C-032: веса канонически на shared-диске, копии в рабочем дереве запрещены); `--checkpoint-dir` перекрывает путь.
- Чтение: `load_policy_checkpoint(dir, cfg, seed)` восстанавливает дерево по `target=init_params(seed)` и сверяет `tree_hash` с `meta.json`; несовпадение — `StageError`.
- Журнал: `policy_checkpoint{path, tree_hash, step, seed, format, optimizer_tree_hash}`; путь санитизирован по C-054. Блок `sft_checkpoint` остаётся **пином входа** (`path`, `tree_hash`), чтобы вход и выход не смешивались.

## 6. Провайдеры и живой путь

| Провайдер | Что делает | Ограничение |
|---|---|---|
| `ZeroProvider` | пустые ответы, честный `no_viable_groups` | без модели |
| `CassetteProvider` | читает `prompt_id/attempt/sample_index/content/stop_reason/…`, теперь и `prompt_ids`/`response_ids`/`error` | ids должны быть в кассете |
| `HTTPProvider` | `POST {base_url}/chat/completions` (фасад `env.pocket_server`), поля `messages/temperature/top_p/max_tokens/seed`; ответ — `content`, `finish_reason`, `usage` | последовательный, без ретраев; ids читаются, если сервер вернёт `prompt_ids`/`response_ids` (`gen_ids`) |

`--provider auto` сохраняет прежнее поведение: `--rollouts` → кассета, иначе `--base-url` → HTTP, иначе `zero`.

**Честный разрыв живого пути:** `tools/gen_rollouts.py` и текущий фасад `env.pocket_server` не пишут в кассету токенные id — только текст и `usage`. Шаг оптимизатора поэтому на живой кассете вернёт `optimizer_no_token_ids` (**fail-closed**, без ложного нуля). Интерфейс готов: достаточно, чтобы генератор/сервер добавил `prompt_ids`/`response_ids` в запись/ответ (читатель уже принимает оба имени), либо чтобы появился отдельный токенизаторный путь. Это следующее звено для offer-52, а не подкрутка порогов.

## 7. Тесты и команды

Песочница (pytest отсутствует; использован шим-раннер того же среза, что у A10; jax отсутствует):

```text
tools/tests/test_run_rl_roles.py             36 passed
tools/tests/test_run_rl_roles_optimizer.py    8 passed, 2 skipped (jax)
tools/tests/test_gen_rollouts.py             12 passed
ИТОГО: 56 passed, 2 skipped, 0 failed
```

Host-only (выполнить в venv хоста; GPU не нужен, это CPU-тест):

```bash
~/venv-axiom-0112cpu-py312/bin/python -m pytest tools/tests/test_run_rl_roles.py -q
~/venv-axiom-0112cpu-py312/bin/python -m pytest tools/tests/test_run_rl_roles_optimizer.py -q
```

Ожидания host-only тестов: после 2 шагов `tree_hash` изменился; `loss/pg_loss/grad_norm/entropy` конечны; orbax-чекпойнт читается обратно и совпадает по `tree_hash`; повтор с тем же seed даёт тот же `tree_hash`; `golden_before.policy.mean_nll != golden_after.policy.mean_nll`. Если тест упадёт — это дефект кода, а не «нет GPU»: тест CPU-only.

Пример живого запуска (после появления ids в кассете/ответе; путь SFT-чекпойнта уточняет архитектор):

```bash
~/venv-axiom-0112cpu-py312/bin/python tools/run_rl_roles.py \
  --train data/roles/train.jsonl --golden data/roles/golden.jsonl \
  --role mix --steps 20 --group-size 8 --prompts-per-step 4 \
  --optimizer on --model-config net/config-arch195m.json \
  --policy-init checkpoint \
  --sft-checkpoint ~/gb10-shared/checkpoints/sft-r9-v2c/sft_step_4000 \
  --out evidence/rl-roles-r9 --checkpoint-dir ~/gb10-shared/checkpoints/rl-roles-r9 \
  --checkpoint-every 10 --json
```

Без `--optimizer on` поведение прежнее (все 36 тестов зелёные); без токенных id с `--optimizer on` — `optimizer_no_token_ids`, код 1, журнал записан.

## 8. Что осталось (честно)

1. **Токенные id в живом контуре.** `gen_rollouts`/фасад должны отдавать `prompt_ids`/`response_ids`; иначе 20-шаговый RLVR (offer-52) не запустится, хотя шаг уже умеет обновлять веса. Это главный оставшийся разрыв, и он виден в журнале, а не замаскирован.
2. **Батчеванный префилл.** Сейчас forward/backward идёт на каждый роллаут отдельно; jit кэшируется по форме длины. Для 20 шагов приемлемо; для 50–100 шагов и длинных промптов нужен батч/бакетирование и, возможно, chunked CE (сейчас материализуются логиты `(1, T, vocab)`).
3. **Orbax и настоящий `net/` в песочнице не исполнены** — нет `jax`/`orbax`; host-only тесты помечены `skip`, их результат должен снять хост. Числа игрушечного носителя в §4 — это механика, не вердикт модели.
4. **Реальный SFT-чекпойнт.** Загрузка поддерживает обе раскладки (orbax-корень SFT и `<dir>/params`), но на настоящем `sft_step_*` не проверялась; путь и `tree_hash` должен дать архитектор.
5. **GPU-прогон RLVR (20 шагов) не исполнялся** — AD-7, GB10 занят; смета/команда/проверки остаются за offer-52.
6. **KL/энтропийный бонус.** KL — только в преимуществах (ADR-085 §6), отдельного KL-члена нет; entropy — метрика, не бонус. Если понадобится entropy-бонус, это отдельное решение, а не «ещё один флаг по месту».
7. **HTTP-провайдер** не стримит, не делает ретраев и не обновляет веса сервера; on-policy-цикл «сервер → локальный шаг → сервер» потребует либо перезагрузки чекпойнта на сервере, либо локального сэмплера. Сейчас шаг работает на синтетическом/кассетном батче — как разрешено задачей.

## 9. Соответствие ADR-085 и границам

- §1 преимущество без std — `group_advantages` и пересчёт в `step_groups`; §2 фильтр константных групп — до шага (не менялся); §3 grade-then-clamp — до шага (не менялся); §4 T=1/β-конфликт — валидация CLI не менялась; §5 клиппированный IS ε=0,2 — `loss_impl`; §6 KL в преимуществах — `kl_adjusted_token_advantages` при `beta>0`; §8 MinViableGroup — до шага; §9 журнал — расширен, схема `/2` сохранена; §10 стоп-правило — без изменений.
- `env/reward.py`, `env/verifier.py`, пороги, SFT-стадия не тронуты; GPU не запускался; запись только в `tools/**`, `docs/reviews/**`, `evidence/runs/**` (ADR-176).
- Откат: `--optimizer off` (по умолчанию) возвращает прежнее поведение; чекпойнты и данные не мигрируют.

## 10. Ссылки

- `docs/adr/ADR-085-algoritmika-rlvr-roley-po-referensnoy-realizacii.md` — алгоритмика.
- `docs/adr/ADR-084-rlvr-roley-odna-sovmestnaya-stadiya-na.md` — форма стадии и гейт входа.
- `docs/adr/ADR-083-edinaya-serializaciya-dialoga-dlya-obucheniya.md` — `chat-v1`.
- `tools/run_rl_roles.py` — шаг, провайдеры, журнал.
- `tools/tests/test_run_rl_roles_optimizer.py` — 8 + 2 теста.
- `evidence/runs/rlvr-optimizer-step-2026-11-28/toy-step-evidence.json` — числа §4.
