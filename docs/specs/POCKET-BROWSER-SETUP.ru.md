# POCKET-BROWSER-SETUP — как поставить ролевую модель AXIOM в браузерный ArchSpine

- Статус: Proposed (исполним после приёмки роли R9; ADR-082 §7, ADR-075/077, POCKET-INTEGRATION)
- Предмет: запуск и регистрация `env/pocket_server.py` в контуре ArchSpine так, чтобы **UI не менялся**, а модель включалась только для шагов роли
- Не входит: правка Rust-кода харнесса (не требуется: любое имя модели с `base_url` уходит в `openai_compat::generic_provider`, ADR-075), обучение модели, выбор модели человеком (запрещён ADR-077)

## 1. Принцип

Человек выбирает режим/задачу, а не модель. Для шага роли политика вызывает `pocket`; ответ проходит механический гейт роли; не прошёл — тихая эскалация на хост-модель; доля эскалации пишется в журнал (POCKET-INTEGRATION §4–5). Селектор модели в UI — архитектурный дефект.

## 2. Запуск фасада (на стенде GB10, рядом с чекпойнтом)

```bash
cd ~/axiom-feat
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.32
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_FLAGS="--xla_gpu_autotune_level=0"

~/venv-axiom-0112/bin/python env/pocket_server.py \
  --config-path net/config-arch195m.json \
  --ckpt ~/gb10-shared/checkpoints/sft-checkpoints/sft_step_<N> \
  --tokenizer-dir ~/gb10-shared/datasets/axiom-slice-v1/tokenizer \
  --host 0.0.0.0 --port 8099 --max-len 8192 --seed 1337 \
  --prompt-format tokens \
  --decode-guard r9 --no-repeat-ngram 4 --role-max-tokens 256
```

Флаги и их смысл:

| флаг | что делает | почему так |
|---|---|---|
| `--prompt-format tokens` | промпт собирается id-ами обучения (`<|role|>content<EOS>`), а не текстом `build_prompt` | без этого train/serve skew: модель не видит EOS-разделители ходов |
| `--decode-guard r9` | грамматика JSON по контракту роли + стоп на закрытии объекта | структурная валидность — свойство декодера, не ёмкости модели (ADR-082 §2) |
| `--no-repeat-ngram 4` | бан повтора 4-граммы | защита от вырожденных циклов |
| `--role-max-tokens 256` | потолок выхода роли | TTFT и вызов остаются в бюджете роли |
| `--seed 1337` | пин по умолчанию; `seed` из тела запроса сильнее | детерминизм (AD-11) |

Проверка живости и формы ответа:

```bash
curl --noproxy '*' -s http://127.0.0.1:8099/v1/models | head -c 300
curl --noproxy '*' -s -X POST http://127.0.0.1:8099/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{"model":"axiom-arch-195m-44m-active","seed":1337,"temperature":0,
       "messages":[{"role":"system","content":"Ты роль R9"},
                   {"role":"user","content":"[{\"step\":\"s1\",\"status\":\"executed\",\"exit_code\":0}]"}]}'
```

Ответ обязан нести `x_axiom_seed`, `x-axiom-decode-guard`, `x-axiom-finish-reason`, а `content` — разбираться `json.loads` **без** пост-обработки. Иначе роль не включается.

## 3. Регистрация в ArchSpine

В конфигурационном TOML харнесса (`spine ui --config <файл>`; образец структуры — `config.example.toml`):

```toml
[models.axiom-pocket]
base_url      = "http://127.0.0.1:8099/v1"
model         = "axiom-arch-195m-44m-active"
max_tokens    = 256
timeout_secs  = 900
context_limit = 8192
# api_key_env не задаётся: локальный фасад ключа не требует
```

`default_model` **не меняется** — модель не становится моделью по умолчанию. Она доступна как запись реестра и вызывается только политикой роли.

Роли (POCKET-INTEGRATION §3, единственное место выбора):

```yaml
pocket:
  endpoint: http://127.0.0.1:8099/v1
  model_id: axiom-arch-195m-44m-active
  checkpoint_sha256: "<sha каталога чекпойнта>"
  seed: 1337
  roles:
    r9: {mode: shadow}   # off | shadow | on
    r4: {mode: off}
    r2: {mode: off}
  escalation:
    host_fallback: true
    max_escalation_share: 0.20
```

## 4. Порядок включения

1. `off` — регресс: поведение харнесса побайтово прежнее (роль не влияет).
2. `shadow` — параллельный вызов, ответ не показывается; в журнале поля `role`, `provider.model`, `checkpoint_sha256`, `seed`, `latency_ms`, `gate_result`, `escalated`, `reason`. UI-выдача идентична прогону `off`.
3. `on` — только при выполнении условий выхода из shadow (POCKET-INTEGRATION §5): порог роли, победа над сильной базой > 2 SE при n ≥ 150, доля эскалации ≤ 0,20, ноль случаев «прошёл гейт, но противоречит машинному вердикту».

## 5. Механическая приёмка в контуре

```bash
# приёмка роли на golden (n ≥ 150 — порог; 50 — быстрый контроль)
~/venv-axiom-0112/bin/python tools/eval_roles.py \
  --base-url http://127.0.0.1:8099/v1 --model axiom-arch-195m-44m-active \
  --golden <golden.jsonl> --roles r9 --n 150 --seed 1337 \
  --out evidence/runs/accept-r9-<date>/acceptance.json
```

Вердикт — из `acceptance.json`: `roles.R9.json_valid`, `schema_valid`, `status_match`, `false_complete`, `invented_step_refs`; пороги — ROLES-IN-ARCHSPINE §7, не подкручиваются.

## 6. Откат

- Роль: `mode: off` — немедленно, без миграции данных.
- Провайдер: остановить процесс фасада; харнесс продолжает работать, шаги обслуживает хост (POCKET-INTEGRATION §7 п.4).
- Модель: вернуть предыдущий `sft_step_<N>` (чекпойнты на сетевом диске, `keep_last=3`).
- Контракт выхода: `--decode-guard none --prompt-format text` — прежнее поведение побайтово.

## 7. Известные ограничения (объявлены, не сюрприз)

- `max_len = 8192` против `context_budget_tokens` харнесса: вход роли, не влезающий в 8K, даёт `400 context_overflow` и эскалацию на хост (честнее, чем обрезка).
- Декод 92–130 ток/с (измерено на 40M-базе): роль — асинхронный шаг, не интерактив; TTFT ≤ 2 с достижим только при коротком промпте и грамматике.
- `--decode-guard` гарантирует структуру, но **не** корректность: `status_match` измеряется отдельно и печатается в отчёте (ADR-082, Negative).
- Кэш ответов: ключ — `protocol|checkpoint|prompt|decode|schema|seed`; смена схемы или чекпойнта инвалидирует кэш.
