# Снапшот ролевых данных v2 (R9, compact) — `roles-v2-s1337`

- Дата: 2026-11-28
- Решение: ADR-082 §3/§6 (данные v2), ADR-080 (снапшот и провенанс), AD-12 (eval-чистота)
- Задача: пересобрать train в новый файл, seq_len по p99, фильтр `step:`-ссылок, дедуп,
  провенанс, детерминизм 2×, `golden ∩ train = 0`, карточка без абсолютных домашних путей
- Артефакт: `data/datasets/roles-v2/`
- Отчёт: `docs/reviews/DATA-V2-2026-11-28.ru.md`
- Статус: **train-only** — вход `data/r9-train-compact.jsonl` смонтирован, `golden`
  в чекауте не смонтирован; `golden`-критерии помечены `not_mounted`, golden не выдумывался.

## Что лежит в снапшоте

| Путь | Записей | sha256 | Байт |
|---|---:|---|---:|
| `r9/train-compact-v2.jsonl` | 9 379 | `e7c82a1a7ba4c50af72f959209859fe994680b54f74618b975a16969ed7417b5` | 24 199 539 |
| `r9/golden.jsonl` | — | — | **файла нет** (`not_mounted`) |
| `r9/card.json` | — | `fdca3e8b524e8649c007b31832e20f4a6b7e6764b4e0cc0673d2941cf6fe3173` | 10 183 |
| `manifest.json` | — | `ddfbedf0a4523efff458be74a9a0f824dce93a47c47b64685a5676d4596ddb29` | 2130 |

## Вход

- `data/r9-train-compact.jsonl` — 11 686 записей, 30 481 181 Б, sha256
  `afdddf778733a4f46525788494f8add83f6c28cb6b173e66a07988d0b2accd2c`.
  Это compact-версия pinned `roles-v1-s1337/r9/train.jsonl` (ADR-080: 11 686/314).
- `golden` — **не смонтирован**. Upstream-пин ADR-080:
  `roles-v1-s1337/r9/golden.jsonl`, 314 записей, sha256
  `abc3675d90f306557dd84959bad12c5e404250f229fc1d480f414d94cc14f6c2`.
  Поэтому `golden ∩ train` и приор golden в этом прогоне — `not_measured`.
- Вход не восстановлен и не перезаписан: файл прочитан как есть (`input_reconstructed=false`).

## Числа

| Метрика | Значение |
|---|---:|
| Вход train | 11 686 |
| Выход train | 9 379 |
| Удалено выдуманных `step:`-ссылок | 510 (все записи с обрезанной таблицей) |
| Удалено дублей по входу (`system+user`) | 1 797 |
| Удалено из-за `seq_len` (без резки) | 0 |
| `seq_len` (пин отчёта) | 1 671 |
| Измеренный p99 входа / выхода | 707 / 693 токенов |
| Максимум токенов в выходе | 775 |
| Приор входа: complete / partial / blocked | 23,12 % / 25,74 % / 51,14 % |
| Приор выхода: complete / partial / blocked | 21,00 % / 26,62 % / 52,37 % |
| Hard-negative в выходе | 2 489 (26,54 %) |
| Источников (`meta.source`) в выходе | 436 (все `evidence/`) |
| `golden ∩ train` | `not_measured` (golden не смонтирован) |

## Проверки

- Детерминизм 2×: `determinism.json` — train, карточка без `created_at` и манифест
  без `created_at`/`card.sha256` совпали.
- `--verify`: 24 проверки, `status=ok`, `golden=not_mounted` (`verify-clean.json`).
- Негативный тест: порча 1 байта в `r9/train-compact-v2.jsonl` (offset 12 099 769)
  → `verify` exit 1, `outputs.train.sha256` не совпал (`negative-test.json`).
- Golden не создавался и не подменялся; `r9/golden.jsonl` в снапшоте отсутствует.

## Воспроизведение

```bash
python3 tools/build_role_data_v2.py build \
  --train-input data/r9-train-compact.jsonl \
  --out-dir <новый-каталог> --snapshot-id roles-v2-s1337 \
  --seq-len 1671 --seed 1337 \
  --tokenizer .scratch/pipeline-v6/tok48k/variantB/tokenizer.json \
  --source-note "<провенанс>"

python3 tools/build_role_data_v2.py verify data/datasets/roles-v2 --json
```
