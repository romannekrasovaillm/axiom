# Фикстуры механики `eval_roles` (НЕ golden)

Всё в этом каталоге — **синтетика для проверки механики харнесса**, а не
приёмочный набор роли. Записи несут `meta.mechanics_only=true` и
`meta.split="mechanics"`; в вердикт R9 они не входят (ADR-080 §2, AD-12:
синтетика в golden запрещена).

| Файл | Что это |
|---|---|
| `r9-mechanics-5.jsonl` | 5 R9-записей контракта `axiom/role-sft-v1`; 3 complete, 1 blocked, 1 partial |
| `r9-mechanics-150.jsonl` | те же 5 записей × 30 с уникальными id — только чтобы пройти объёмный префлайт `--n 150` |
| `responses-ideal-5.jsonl` | идеальные ответы к 5 записям (механика PASS) |
| `responses-mutant-5.jsonl` | контрпример: ложный `complete` при эталоне `blocked` + обрезанный JSON (механика FAIL) |
| `fake_openai_server.py` | CPU-заглушка `/health` + `/v1/chat/completions` для проверки стоп-правил живого пути; отвечает фиксированным `blocked` |

Живой CPU-прогон против `fake_openai_server.py` — это проверка того, что
`eval_roles` видит `/health`, шлёт запросы и при `n < 150` пишет числа, но
статус `NOT_MEASURED`. Он **не** является измерением модели.

Каноническая приёмка R9 — только `../run-acceptance-r9-150.sh` на cc-gpu с
настоящим чекпойнтом и golden `roles-v1-s1337/r9/golden.jsonl`.
