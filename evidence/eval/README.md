# evidence/eval — eval-пакет претрейна `axiom-40m` (гейт `sft-start`, CL-017/CL-018)

Каталог закрывает eval-пакет до старта стадии `sft`: **чистота набора** (CL-018) и **калибровка лесенки** (CL-017). Собран 2026-11-26; решение о методике чистоты — `docs/adr/ADR-081`.

## 1. Почему не взят готовый `eval-v4`

Замер `leak-eval-v4-vs-axiom40m.json`: набор `eval-v4` (static+temporal, 1080 док.) против **источников прогона `axiom-40m`**:

| Источник | `ngram_overlap` (12-граммы) | Вывод |
|---|---|---|
| `tokens/D` среза `axiom-slice-v1` | **0,968** | 96,8% окон eval-документов найдены в обучающем потоке |
| `tokens/W` | 0,0 | — |
| `sft_mix_v1.jsonl` (канонный микс 85/15) | **1,0** (`docs_overlap=true`) | все 20 270 записей пересекаются |

Причина: `eval-v4` собран из тех же пулов библиотеки, что и срез (`concepts`, `extractions`, `axiom-docs`, `spine-bank`, …). Его карточка фиксировала `clean` только против `domain-purged-v1`/`ru-external-v1`, а не против среза прогона. Для `axiom-40m` набор непригоден — число по нему было бы артефактом утечки (урок Лагуны).

## 2. Что используется — `eval-holdout-axiom40m-v1`

- Данные: `~/gb10-shared/datasets/eval-axiom40m-v1/holdout-v1.jsonl` (в репозитории — симлинк `data/datasets/eval_holdout-axiom40m-v1.jsonl`, копии нет: C-032/C-033, AD-6).
- Карточка: `eval_holdout-axiom40m-v1-card.json` — sha256, состав выборки, основание исключения, оба числа leak-check.
- Сборка: `env/eval_holdout.py` (детерминированно, механика 12-граммов импортируется из `tools/check_eval_leak.py`):

```
env/eval_holdout.py \
  --sources <corpus/D/shard-00001..03.jsonl,corpus/W/shard-00001.jsonl> \
  --exclude <потреблённый префикс tokens/D и tokens/W, см. карточку> \
  --exclude ~/gb10-shared/datasets/sft_mix_v1.jsonl \
  --share 0.003 --min-texts 600 --seed 1337 --ngram 12 \
  --out ~/gb10-shared/datasets/eval-axiom40m-v1/holdout-v1.jsonl
```

Итог: кандидатов 291 991 → выбрано 876 → отброшено фильтром 654 → **222 документа**, sha256 `b59195df…`.

## 3. Два числа чистоты (ADR-081 п.3)

| Проверка | Отчёт | Результат |
|---|---|---|
| против **потреблённых** данных прогона (D 2 444 × 8192, W 2 440 × 8192 по `cursor.json`, шаг 1221) + `sft_mix_v1` | `leak-holdout-v1-vs-consumed.json` | `overlap_count = 0`, verdict `clean` — **вердиктное число** |
| против **всего источника** (`tokens/D`, `tokens/W` целиком) | `leak-holdout-v1-vs-wholesource.json` | `ngram_overlap = 1.0`, verdict `leak` — **справочное** (срез по построению внутри источника) |

Вердикт по PPL выносится по первому числу; второе печатается всегда, чтобы основание нельзя было подменить молча. Обоснование и альтернативы — `docs/adr/ADR-081-eval-holdout-pretreyn-chekpoynta-dokumentnyy.md` (Proposed, нужна подпись владельца).

## 4. Факт S-016

`evidence/facts/S-016.jsonl`: `overlap_count = 0` (`status: ok`), `holdout_sha256 = b59195df…`, `dataset_ref = data/datasets/eval_holdout-axiom40m-v1.jsonl`.

## 5. Что здесь не лежит

- Дубликат `eval_holdout-v1.jsonl` (2 760 док., источник — `corpus/D/shard-00002` без привязки к потреблённому префиксу, `source_path` с абсолютными домашними путями) — артефакт параллельной линии, не пин и не вердиктное основание; не используется и не удаляется чужой рукой.
- Тексты eval-набора в git не попадают (AD-6: приватный корпус не покидает контур).
