# PPL-IDENTITY-2026-11-27 — «PPL-число без идентичности среза — не число»

- **Статус:** прибор и тесты введены (`tools/check_ppl_identity.py`, `tools/tests/test_check_ppl_identity.py`); правило-страж в `CONSTRAINTS.yaml` добавляет архитектор — здесь его нет.
- **Основание:** находка адверсариального ревью эвиденса эвалов 27.11.2026; EVAL-HYGIENE §3 (число без протокола — справочное); урок Лагуны LAG-ADR-025/041/044.
- **Схема отчёта:** `axiom-ppl-identity/1`.

## 1. Предмет

Два отчёта об одном чекпойнте `axiom-40m` называют «PPL базы» числа, различающиеся в 5,8 раза:

| Отчёт | PPL базы | Срез | Режим | Δ после SFT |
|---|---:|---|---|---:|
| `evidence/eval/EVAL-RESULTS-2026-11-27.md` | **203,53** | `eval_holdout-axiom40m-v1` (sha256 `b59195df…`), **64** текста | 61 781 токен, batch 2, BOS on | ×2,02 (410,20) |
| `evidence/facts/axiom-evals-2026-11-27.json` | **1190,71** | `eval_holdout-v1` (sha256 `2772e424…`), **20** текстов из 2 760 | 17 257 токенов, batch 1, BOS on | ×2,19 (2607,50) |

Разница 5,8× создана срезом и режимом (n=64 против n=20, batch 2 против 1, разные наборы), а не моделью. Пока оба числа называются «PPL базы», читатель сравнивает «×2,02» и «×2,19» и приписывает разницу модели. Проверка требует, чтобы у каждого PPL-числа идентичность среза была **рядом с числом**; без неё число — справочное (EVAL-HYGIENE §3).

## 2. Что ловит прибор

`python3 tools/check_ppl_identity.py --repo . [--json OUT] [--quiet]` сканирует `evidence/**/*.json` (рекурсивно; записи датчиков `evidence/facts/S-*.jsonl` не сканируются) и для каждой записи с числом `ppl` требует:

1. **Идентичность среза в том же объекте, что и число** (протокол-блок уровнем выше запись не подменяет): `holdout` или `holdout_sha256` (непустая строка), `n_texts` (int > 0), `n_tokens` (int > 0), `batch_size` (int > 0), `add_bos` (bool).
2. **Согласие сторон**: если в файле больше одного PPL-числа (base/after), идентичность всех сторон обязана совпадать поле в поле.
3. **Подтверждённую чистоту**: если в файле есть слово `clean`/`чист` (регистронезависимо), обязано быть `leak_check.overlap_count == 0` (int) **или** `leak_check.fact_ref` на `S-016.jsonl`, где **последняя** запись `overlap_count` — `status: ok`, `value: 0`.

## 3. Как читать коды

| Код | Что значит | Что делать |
|---|---|---|
| `missing_identity` | у записи с `ppl` нет полного среза (или JSON не читается) | переснять число с полным протоколом либо пометить число справочным (legacy-not-checked); не дописывать протокол задним числом |
| `slice_mismatch` | стороны одного файла (base/after) измерены на разных срезах/режимах | разделить отчёты по срезам или переснять на одном срезе; сравнивать числа между срезами нельзя |
| `clean_unsupported` | заявлена чистота набора, но нет `leak_check` с нулевым пересечением (или факт S-016 её не подтверждает) | прогнать `tools/check_eval_leak.py` и приложить `leak_check`/ссылку на факт S-016 |

Коды возврата: `0` — PASS; `1` — находки; `2` — нечего проверять или вход нечитаем (fail-closed: отсутствие отчётов — тоже не PASS, гейт на `command_succeeds` краснеет и на коде 2; нечитаемый отдельный JSON — находка `missing_identity`, а не молчаливый пропуск).

## 4. Почему порог не «правится»

У проверки нет числового порога, который можно подкрутить: проверяется полнота и согласованность протокола, а не величина PPL. Красный результат закрывается пересъёмкой числа с идентичностью среза или пометкой числа справочным (`legacy-not-checked`); исторические отчёты `evidence/monitoring/*` и `evidence/demo-20261022/*` остаются красными и не переписываются — их протокол неизвестен, а не «почти полон». Ничего не чинится правкой `evidence/**` или ослаблением прибора: число, подогнанное под зелёный гейт, — тот же класс ошибки, что и число без протокола.

`evidence/facts/axiom-evals-2026-11-27.json` красный по делу: у сторон `base`/`after_sft_20_steps` нет `holdout_sha256`/`n_tokens` как полей (идентичность лежит блоком выше и записью не является), а слово `clean` в ключе `ppl_clean_holdout` не подкреплено `leak_check` — хотя последний факт S-016 `overlap_count` уже `ok/0`, его надо приложить ссылкой `leak_check.fact_ref`.

## 5. Проверка

```
$ python3 tools/check_ppl_identity.py --repo .   # exit 1
$ pytest tools/tests/test_check_ppl_identity.py -q
23 passed
```

Реальный прогон 27.11.2026: `checked_files: 13`, `findings: 14`, `skipped: 1` (честное «PPL не исполнен» в `evidence/facts/axiom-sft-run-2026-11-26.json` — строка, не число). 14 находок на 13 файлов: `missing_identity` в 13 файлах и `clean_unsupported` в `axiom-evals-2026-11-27.json`.

### Приложение: вывод прибора (сокращённый; полный JSON — `--json OUT`)

```
schema: axiom-ppl-identity/1 | passed: False | checked_files: 13 | findings: 14 | skipped: 1

missing_identity   evidence/demo-20261022/eval_ppl.json
missing_identity   evidence/demo-20261022/eval_ppl_lowlr_replay.json
missing_identity   evidence/demo-20261022/eval_ppl_policy.json
missing_identity   evidence/demo-20261022/eval_ppl_seed2027.json
missing_identity   evidence/demo-20261022/eval_tool_check.json
missing_identity   evidence/facts/axiom-evals-2026-11-27.json
clean_unsupported  evidence/facts/axiom-evals-2026-11-27.json
missing_identity   evidence/monitoring/diag-45500-post.json
missing_identity   evidence/monitoring/diag-45500-pre.json
missing_identity   evidence/monitoring/eval-protocol-20261119.json
missing_identity   evidence/monitoring/final-eval-post.json
missing_identity   evidence/monitoring/final-eval-pre.json
missing_identity   evidence/monitoring/final-eval-q.json
missing_identity   evidence/safe-rerun-20261023/eval.json
SKIP: evidence/facts/axiom-sft-run-2026-11-26.json — ppl без числа: evals.ppl
```

Находки по `evidence/facts/axiom-evals-2026-11-27.json` дословно:

```json
{"file": "evidence/facts/axiom-evals-2026-11-27.json", "code": "missing_identity",
 "detail": "нет идентичности среза у PPL: evals.ppl_clean_holdout.base: holdout|holdout_sha256 (непустая строка), n_texts (int > 0), n_tokens (int > 0), batch_size (int > 0), add_bos (bool); evals.ppl_clean_holdout.after_sft_20_steps: holdout|holdout_sha256 (непустая строка), n_texts (int > 0), n_tokens (int > 0), batch_size (int > 0), add_bos (bool)"}
{"file": "evidence/facts/axiom-evals-2026-11-27.json", "code": "clean_unsupported",
 "detail": "слово clean/чист в 'evals.ppl_clean_holdout', но нет leak_check.overlap_count == 0 и нет валидного leak_check.fact_ref на S-016 (последний overlap_count: status ok, value 0)"}
```
