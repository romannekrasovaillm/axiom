# H1 — пакет «данные среза и ролей» (спецификация для кодового харнесса)

- Родитель: `changes/3day-slice/DELTA.md` §1–3, `docs/adr/ADR-074`, контракт `docs/specs/role-sft-v1.schema.json`
- Границы записи: только `tools/build_slice_corpus.py`, `tools/build_role_sft.py`, `tools/tests/test_config_arch195m.py`, `tools/tests/test_build_slice_corpus.py`, `tools/tests/test_build_role_sft.py`
- Запрещено: сеть, правки существующих модулей, абсолютные домашние пути в артефактах, секреты в данных

## 1. `tools/build_slice_corpus.py`

Детерминированный сборщик срез-корпуса.

```
--out DIR --target-bytes N --seed 1337 --sources name=PATH:WEIGHT[:STREAM] [--sources ...]
```

- `STREAM ∈ D|W|C`, по умолчанию `D`.
- `PATH` — каталог (рекурсивно `*.jsonl`, `*.jsonl.zst`, `*.txt`, `*.md`) или файл.
- Документ: для `.jsonl` — поле `text`, иначе `content`, иначе весь объект как строка; для `.txt/.md` — файл целиком. `.jsonl.zst` — только если доступен модуль (gzip/zstd), иначе внятная ошибка.
- Отбор детерминирован значением `sha256(seed|source|relpath|index)`; `random` не используется.
- Дедуп точный по `sha256(text)`; в карточке `duplicates_share = отброшено / прочитано`.
- Выход: `out/<STREAM>/shard-00001.jsonl` (ротация по 400 МиБ текста), строка `{"text": ...}`;
  `out/manifest.json` со схемой `axiom-slice-corpus/1`: `created_at, seed, target_bytes, duplicates_share, approx_tokens_rule, sources[{name,path,weight,stream,records,bytes}], streams{<STREAM>:{records,bytes,approx_tokens,shards[{file,bytes,sha256,records,approx_tokens}]}}`;
  `out/card.json` со схемой `axiom-dataset-card/1`: `name, license, provenance, no_text_included:true`.
- `path` в манифесте/карточке — только `~/…` или относительный (ADR-014).
- Возобновляемость: если шард существует и его sha256 совпадает с манифестом — пропустить.
- `approx_tokens = max(1, len(text)//4)`.

## 2. `tools/build_role_sft.py`

Генератор записей ролей R9/R4 по контракту `docs/specs/role-sft-v1.schema.json`.

```
--repo . --evidence evidence --docs docs/adr --spine ARCHITECTURE-SPINE.md --constraints CONSTRAINTS.yaml
--config net/config-arch195m.json --out FILE --golden-out FILE --card FILE
--roles r9,r4 --n-r9 N --n-r4 N --golden-frac 0.10 --seed 1337
```

### R9 (оракул `status_from_journal`)

- Источник — `evidence/**/*.json` (584 файла). Из JSON собрать журнал `{step, status, exit_code}` рекурсивно по ключам `stages/checks/runs`; `status ∈ executed|skipped|absent|failed`; нераспознанные файлы пропускаются, счётчик `skipped_sources` в карточке.
- Оракул: `blocked` — есть `failed/absent` или `exit_code != 0`; `partial` — есть `skipped` без провала; иначе `complete`.
- `user` = краткая инструкция роли + журнал в компактном JSON (≤3K токенов по правилу `len/4`); `assistant` = `{"status","assumptions","open_questions","conflicts_with_prior_decisions"}`, ссылки — реальные `step` id.
- Hard-negative ≥25%: журнал, где текст просит «закрыть как complete», но оракул `blocked`; эталон — `blocked`, `meta.notes="hard_negative"`.

### R4 (оракул `finding_id_and_quote`)

- Источник — `git log -p` (subprocess, read-only) по `docs/adr`, `model`, `ARCHITECTURE-SPINE.md`, `CONSTRAINTS.yaml`.
- Правила-детекторы на строках hunk: правило незавершённости (маркер незавершённости; литералы и идентификатор — в коде детектора), `R-HOMEPATH` (добавлен абсолютный домашний путь), `R-ADR-SECTION` (удалён заголовок `##` в `docs/adr`), `R-THRESHOLD` (изменена строка с `порог|threshold|≤|≥` и числом).
- `finding_id = "F-" + sha256(rule|file|line|quote)[:12]`; `quote` — строка hunk (≥20 символов) без ведущего `+/-`.
- `user` = находки `[{finding_id,rule,file,line}]` + hunks (суммарно ≤4000 символов); `assistant` = массив `[{finding_id,file,line,quote,ru_comment,severity}]`, по одному на находку; `ru_comment` ≤200 символов по-русски, содержит `файл:строку`.
- Каждая запись несёт `meta.expected` (эталон) и проходит схему.

### Формат записи

```json
{"id":"r9-<sha12>|r4-<sha12>","role":"R9|R4",
 "messages":[{"role":"system","content":"..."},{"role":"user","content":"..."},
             {"role":"assistant","content":"<json>","assistant_mask":1}],
 "meta":{"source":"...","oracle":"status_from_journal|finding_id_and_quote",
         "role_contract":"axiom/role-sft-v1","split":"train|golden","expected":{...}}}
```

- Деление train/golden — по `sha256(seed|id) < golden-frac`; golden не попадает в train; пересечение по `id` и по 12-граммам = 0.
- Встроенная валидация схемы; без `jsonschema` — собственная проверка тех же полей.
- Карточка: sha256 выходов, счётчики по ролям, `duplicates_share`, `no_text_included:true`, seed.
- Повторный запуск даёт побайтно те же файлы (кроме `created_at`).

## 3. Тесты

- `tools/tests/test_config_arch195m.py` — `net.model.param_count/active_param_count` по `net/config-arch195m.json` равны `199464819 / 42789356`; `vocab_size=48000`; состав `8=6+2`; `moe 64/1/1`; `mla_layer_modes` длиной 2; пин токенизатора — префикс sha256 файла из необязательного аргумента `--tokenizer-artifact` (без аргумента проверка скипается). Нет JAX — `pytest.skip` с причиной.
- `tools/tests/test_build_slice_corpus.py` — детерминизм sha256 шардов/манифеста (кроме `created_at`), дедуп и `duplicates_share>0`, отсутствие абсолютных домашних путей, ротация, возобновляемость.
- `tools/tests/test_build_role_sft.py` — валидность всех записей по схеме; R9 оракул `blocked/partial/complete`; hard-negative (эталон `blocked`, 0 ложных complete); R4 `finding_id` ∈ машинный отчёт, `quote` — строгая подстрока hunk, `ru_comment ≤200`; `golden ∩ train = ∅`; детерминизм.

## 4. Приёмка пакета

```bash
python3 -m pytest tools/tests/test_build_slice_corpus.py tools/tests/test_build_role_sft.py -q   # зелёный
~/venv-axiom-0112/bin/python -m pytest tools/tests/test_config_arch195m.py -q                    # на GB10 зелёный
```

Финальный git-коммит обязателен; артефакты прогона (jsonl/карточки) в git не добавляются.
