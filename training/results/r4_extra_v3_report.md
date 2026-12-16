# r4_extra_v3: добор r4-lint ячеек (dup_ad_id, k, AD-9xx, ru_comment)

Дата: 2026-12-16T02:59:07+00:00 · автор: data-smith · генератор: `training/data/build_r4_extra_v3.py` (seed=20261217)

## 0. TL;DR

* `training/data/r4_extra_v3_clean.jsonl`: **180** строк r4_findings (lint), sha256 `3570f133ec27eaf0…`; все 180/180 проходят `sim.verify_r4`; утечек с carve-out/обучающими наборами нет (max 8-словный Jaccard против carve-out 0.4688 < порога 0.5).
* Закрывает разрыв `r4_lint_analysis.md` §3/§5.1: `dup_ad_id` с формулировкой carve-out `повторное определение AD-901 (первое — строка N)` (в v2 — 0 строк; в базе TUNE-5c — 4 строки, но только при k=2/4, а carve-out спрашивает k=3 — уточнение к §3 п.2 анализа), `empty_field 'Prevents'` при k=1..6 (в TUNE-5c — только k=1/2), `empty_field 'Rule'` при k=1..6 (в TUNE-5c — только k=4), последовательные AD-901… как в carve-out, filename `ARCHITECTURE-SPINE.md`, severity `error`.
* Рекомендация рецепта: добавить файл в `EXTRA` (`abstain_train_clean.jsonl,r4_extra_clean.jsonl,r4_extra_v3_clean.jsonl`) — TUNE-7 после TUNE-6 (v2). Оценка состава: 4052 строк = база 2837 + abstain 604 + v2 431 + v3 180; r4-строки = 973/4052 = 24.0% (lint 521 = 12.9%, registry 452 = 11.2%) — в пределах ориентира §5.2 «≤ ~24-26 %».
* Данные-исходники не менялись; файл jsonl под `training/.gitignore` (`data/*.jsonl`) → нужен `git add -f`.

## 1. Ячейки carve-out lint (уникальные промпты) и покрытие v3

| kind | k | carve-out (уник. промптов) | база TUNE-5c (уник.) | v3 (уник.) |
|---|---:|---:|---:|---:|
| dup_ad_id | 3 | 1 | 0 | 9 |
| prevents | 3 | 1 | 0 | 8 |
| prevents | 4 | 1 | 0 | 7 |
| rule | 1 | 1 | 0 | 8 |
| rule | 2 | 1 | 0 | 8 |
| rule | 3 | 1 | 0 | 8 |

База TUNE-5c = `sft_train_clean.jsonl` + `aug1_clean.jsonl` + `aug2_clean.jsonl` (в worktree; v2 в worktree отсутствует и может добавить покрытие `rule k=1..6`/`prevents k=1..6` без `dup_ad_id` — `r4_lint_analysis.md` §4). Гейт: `python3 training/data/check_r4_coverage.py --train sft_train_clean.jsonl,aug1_clean.jsonl,aug2_clean.jsonl` → 0/6 покрыто до; с `,r4_extra_v3_clean.jsonl` → 6/6.

Покрытие по kind (сумма по k): `dup_ad_id`=36, `dup_legacy`=27, `none`=27, `prevents`=45, `rule`=45.
Покрытие по k: k=1:21, k=2:39, k=3:39, k=4:36, k=5:27, k=6:18.
Строк с последовательными id `AD-9xx` (семейство carve-out): 92/180.

## 2. Формат и проверка (`python3 training/data/build_r4_extra_v3.py --check-only`)

* `sim.verify_r4` (evals/archspine-sim/v1/sim.py:117): **180/180 OK** — ids `F-[0-9a-f]{12}`, quote ≥20 симв. и вхождение в файл, ru_comment 1..200, severity ∈ {info,warn,error}, set == expect.
* round-trip промпта: lint-JSON (issues/line/message) и excerpt с нумерацией строк разбираются обратно; line совпадает с темой дефекта (`Prevents` → base+2, `Rule` → base+3, dup → base).
* утечки: точное нормализованное совпадение промпта с carve-out (104 уник. промптов) — 0; с существующими наборами (sft_train_clean.jsonl, aug1_clean.jsonl, aug2_clean.jsonl, aug2_roles.jsonl, sft_train.jsonl, sft_train_aug.jsonl, dns_train_clean.jsonl; 3334 промптов) — 0; max 8-словный шингл-Jaccard против carve-out = **0.4688** (строка `aug2x/r4/v3/136`) при пороге 0.5.
* генерация детерминирована: seed=20261217, попыток 188, отброшено 8.

### 2.1. Сходство с carve-out в той же метрике (max 8-словный Jaccard на строку)

| файл | n | max | p95 | mean | строк J≥0.5 |
|---|---:|---:|---:|---:|---:|
| r4_extra_v3_clean.jsonl | 180 | 0.4688 | 0.3926 | 0.2057 | 0 |
| aug1_clean.jsonl | 946 | 0.9508 | 0.7937 | 0.4823 | 546 |
| aug2_clean.jsonl | 1694 | 0.8793 | 0.8197 | 0.1572 | 148 |
| sft_train_clean.jsonl | 197 | 0.8810 | 0.8333 | 0.6650 | 158 |

Метрика здесь — словный 8-грамм Jaccard по всему промпту (включая общий формат инструмента); она строже «content»-метрики offer-6 (там считались только содержательные 8-граммы, порог 0.5 давал aug1:2, aug2:16, sft_train:37 строк). В этой строгой метрике v3 не имеет ни одной строки J≥0.5; максимум 0.4688 — это k=1 `empty_field 'Rule'` с последовательным AD-9xx (та же ячейка, что carve `007/lint`, неизбежно близкий формат: отличается id, заголовок и CMP). Для сравнения, существующие clean-наборы в этой же метрике дают сотни строк J≥0.5 — это общий boilerplate промптов, а не новые утечки v3.

## 3. Комментарии `ru_comment` (лексика)

| ru_comment | строк |
|---|---:|
| lint: нарушение структуры AD-блока | 46 |
| lint: empty_field | 25 |
| lint: dup_ad_id | 12 |
| lint: duplicate_id | 12 |
| lint: не заполнено обязательное поле 'Prevents' | 10 |
| lint: пустое поле 'Rule' | 10 |
| реестр: нарушение структуры AD-блока | 7 |
| lint: пустое обязательное поле 'Prevents' в AD-блоке | 7 |
| lint: дубликат AD-id в файле | 6 |
| lint: не заполнено обязательное поле 'Rule' | 6 |
| lint: повторное определение идентификатора AD | 5 |
| lint: пустое обязательное поле 'Rule' в AD-блоке | 3 |
| lint: дубликат идентификатора AD | 2 |
| lint: пустое поле 'Prevents' | 2 |

В базе/HF-наборах 8/10 lint-строк имели комментарий «реестр: …» (перепутана лексика подвида, `r4_lint_analysis.md` §5.1 п.3). В v3 основная масса — «lint: …», но 15 % «реестр: …» оставлено намеренно: такая же формулировка есть в 4/10 строк самого carve-out (013, 035, 007, 032), и полное удаление могло бы стать сдвигом относительно eval-лексики.

## 4. Влияние на рецепт и риски

* v2 (431) уже даёт 311 lint / ~311 уник. промптов; v3 добавляет 180 lint / 180 уник. промптов. Доля r4 в рецепте с v2 и v3 = 973/4052 = 24.0%; для сравнения TUNE-5c: 493/3572 = 13.8 %. Уточнение к `r4_lint_analysis.md` §5.2: там указано «v2 даёт 1003 r4-строки из 3872 = 25.9%», но по таблице §1 и файлам база даёт 362 r4 (332 registry + 30 lint), v2 — 431 (311 lint + 120 registry), итого 793/3872 = 20.5 % (lint 341 = 8.8 % — верно; registry 452 = 11.7 %, а не 572 = 14.8 %). С v3 (180 lint) получается 973/4052 = 24.0%, т.е. в пределах ориентира ≤ ~24-26 %; если тренер хочет запас — `--n-lint 120` даёт 913/3992 = 22.9 %.
* Ожидание (r4_lint_analysis §5.4): закрыты ячейки `dup_ad_id` (021/032), `Prevents k=3/4` (022/029/008), `Rule k=1/2/3` (035/013/006/007); при v2+v3 lint 0/10 → консервативно 6–8/10, r4 6/16 → 12–14/16. Проверять в think-режиме (`r4_lint_analysis.md` §3: prefill занижает lint 0/10 против 4/10 без префилла).
* `task.fixture = None` (как у v2 `lint_rich`): для SFT не используется; если файл когда-либо станет eval-набором, нужен каталог с excerpt (напр., `sim.py:35-36` падает на `B.SANDBOX / None`). Self-check в генераторе обходит это временным fixture.
* Строки не заменяют v1/v2 и не меняют существующие файлы; манифест — `training/data/manifest_r4_extra_v3.json`.

## 5. Воспроизведение

```bash
python3 training/data/build_r4_extra_v3.py                 # перезаписать jsonl+манифест+отчёт детерминированно
python3 training/data/build_r4_extra_v3.py --check-only    # проверить текущий файл (формат, sim.verify_r4, утечки)
python3 training/data/test_r4_extra_v3.py                   # тесты генератора/гейта (без pytest)
python3 training/data/check_r4_coverage.py --strict --train sft_train_clean.jsonl,aug1_clean.jsonl,aug2_clean.jsonl,r4_extra_v3_clean.jsonl
python3 -m py_compile training/data/build_r4_extra_v3.py training/data/check_r4_coverage.py
```

Манифест: `training/data/manifest_r4_extra_v3.json` · sha256 jsonl: `3570f133ec27eaf0630deb9febaaf0c311c7c30210d24eab72c23dddfe53620e`
