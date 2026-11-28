# CHAT-LAYOUT.delta — единая сериализация диалога (раскладка `chat-v1`)

> Дельта к ADR-083 / AD-16. Исполняется пакетом offer-42 (часть 1 — каноническая функция и тест
> идентичности; часть 2 — подключение фасада после коммита decode-guard).
> Предмет: **вход** роли (токены диалога), а не контракт выхода (AD-14) и не компактный рендер данных
> (ADR-082 §3) — они меняются отдельными дельтами.

## 1. Зачем

Три потребителя строят префикс диалога независимо: обучение — `net/data.py:message_token_mask` +
`pack_sequence_masked` (`BOS` + `<|role|>content<eos>` на ход), фасад — `build_prompt` (`\n`-разделители, без
`BOS`), роллауты RL — голый текст (`tools/run_rl_smoke.py:695`). На чужой раскладке модель ведёт себя как база
без SFT: R9, чекпоинт `sft_step_1408`, раскладка фасада — 0/10 контрактных ответов (копия журнала), раскладка
обучения — 10/10 по форме (`evidence/facts/r9-prompt-layout-probe-2026-11-28.json`). Раскладка входит в вердикт
роли как `prompt_version` (AD-15).

## 2. Формат `chat-v1`

Канонический префикс — ровно эта последовательность токенов, ничего больше:

```
[bos]  enc("<|system|>") enc(content_system) [eos]
       enc("<|user|>")   enc(content_user)   [eos]
       …
       enc("<|assistant|>")                        ← конец префикса, с него начинается генерация
```

- маркер роли и содержимое кодируются **отдельными** вызовами `encode` (как в обучении);
- между ходами — токен `<eos>` (id `2`), **не** `"\n"` и не пустая строка;
- `[bos]` (id `1`) — только первый токен последовательности;
- роли `<|system|>`, `<|user|>`, `<|assistant|>`, `<|tool|>` — обычный BPE-текст (added-токены словаря 48k:
  `<pad> <bos> <eos> <|code|>`), поэтому их id зависят от словаря и не хардкодятся;
- генерация останавливается на первом `<eos>`; содержимое ответа — токены между маркером ассистента и `<eos>`;
- каталог `tools[]` (R2) дописывается к содержимому system-сообщения **до** сериализации — сериализация о нём
  не знает.

Идентификатор раскладки: `CHAT_LAYOUT = "chat-v1"` — значение `prompt_version` в отчёте приёмки.

## 3. API (`net/chat_format.py`, stdlib, без jax)

```python
CHAT_LAYOUT = "chat-v1"

def chat_prefix_ids(tokenizer, messages, *, bos_id=None, eos_id=None) -> list[int]:
    """Префикс диалога для генерации: [bos] + Σ(encode(f"<|{role}|>") + encode(content) + [eos])."""

def chat_generation_suffix(tokenizer) -> list[int]:
    """encode("<|assistant|>") — маркер, после которого начинается ответ."""

def chat_full_ids(tokenizer, messages, *, bos_id=None, eos_id=None) -> list[int]:
    """Префикс + суффикс: вход для генерации (без токенов эталона)."""
```

- `messages` — список `{"role": str, "content": str}`; поле `assistant_mask` игнорируется (оно про лосс);
- `bos_id`/`eos_id` по умолчанию берутся у токенизатора (`bos_id`, `eos_id`), фолбэк — 1 и 2;
- функция не добавляет `"\n"`, не обрезает и не нормализует содержимое;
- пустое `content` даёт `encode("") == []` — маркер и `<eos>` остаются.

## 4. Инварианты и тест идентичности

`net/tests/test_chat_format.py` (обязательные кейсы):

1. **Тождество с обучением**: для ≥ 20 golden-записей роли (R9/R4/R2) —
   `chat_prefix_ids(tok, messages[:-1]) + chat_generation_suffix(tok)` **токен-в-токен** равно
   `[bos] + message_token_mask(tok, messages[:-1])[0] + encode("<|assistant|>")`.
2. **Разделитель**: в префиксе нет id перевода строки между ходами; после каждого хода стоит `eos_id`.
3. **BOS**: первый токен — `bos_id`, ровно один раз.
4. **Границы**: пустое содержимое, роль `tool`, кириллица/латиница/JSON-содержимое, содержимое с `"<|"` внутри
   (внутри строки `"<|user|>"` — часть содержимого, а не маркер: сериализация не парсит текст).
5. **Регресс `legacy`**: `env.pocket_server.build_prompt` для тех же сообщений даёт прежнюю строку
   (сохраняется, пока жив флаг `--chat-layout legacy`).

Тест не требует GPU; запускается на CPU-venv: `pytest net/tests/test_chat_format.py -q`.

## 5. Подключение потребителей (часть 2, после коммита decode-guard)

| Потребитель | Изменение |
|---|---|
| `env/pocket_server.py` | `generate()`: `prompt_ids = chat_full_ids(tok, messages)` вместо `tok.encode(build_prompt(...))`; флаг `--chat-layout {train,legacy}`, default `train`; `legacy` — прежний путь побайтово; `/health` += `chat_layout`, `ckpt`, `tree_hash` |
| `tools/run_rl_smoke.py` / `tools/run_rl_roles.py` | роллауты: префикс из `chat_full_ids` (после offer-41) |
| `tools/eval_roles.py` | отчёт += `base_url`, `checkpoint.path`, `checkpoint.tree_hash`, `prompt_version` из `/health`; без них — `verdict: "справочный"` |
| `--decode-guard` (ADR-082 §2) | проверяется **только** на `train`-раскладке; грамматика не считается исправлением раскладки |

## 6. Критерии приёмки

```
pytest net/tests/test_chat_format.py -q                  # 0 failing
pytest env/tests net/tests -q                            # без новых красных
# сквозной контроль (после части 2) на sft_step_1408, 10 golden из evidence/probes/r9-prompt-layout-2026-11-28/probe.log:
#   ответов, начинающихся с {"status"        >= 9/10
#   ответов-копий журнала ({"step" в 12 символах) == 0/10
#   отчёт eval_roles несёт checkpoint.tree_hash и prompt_version == "chat-v1"
# --chat-layout legacy воспроизводит прежние ответы побайтово
```

## 7. Вне рамок

- компактный рендер входа v2 (`build_role_sft --prompt-format compact`, ADR-082 §3) — отдельная дельта; тест
  идентичности обязан быть прогнан и на нём, когда рендер появится;
- смена токенизатора / added-токены ролей (ADR-083, отложенная альтернатива);
- многоходовые диалоги с историей ассистента (двойная роль `<eos>`: разделитель и стоп) — отдельная проверка до
  включения R2 в многоходовом режиме.
