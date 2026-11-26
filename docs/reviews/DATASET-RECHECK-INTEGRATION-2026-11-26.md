# Перепроверка датасета SFT и Axiom для Spine — сводка интегратора

- Дата: 2026-11-26 17:42 MSK · HEAD `d580977b` · ячейка `openclaw-audit`, offer-26, mission `chat-0f5c4353`
- Полный отчёт: `reports/swarm/AUDIT-REPORT-RECHECK-2026-11-26.md`
- **Интеграция:** принят архитектором 2026-11-26 из ячейки `openclaw-audit` (авто-коммит `36627a22`;
  приёмка ячейки — единственная PASS в рое: `internal:audit-report:reports/swarm`).
  Перенесены также `reports/swarm/AUDIT-REPORT-RECHECK-2026-11-26.md` (505 строк) и
  `reports/swarm/board-records-2026-11-26-recheck.jsonl` (12 finding, 6 question, 5 conflict, 5 practice).
  Правка при переносе одна — буквальные домашние пути обезличены до `~/…` (C-054); содержание не менялось.
- Board-записи: `reports/swarm/board-records-2026-11-26-recheck.jsonl` (12 finding, 6 question, 5 conflict, 5 practice, 3 adopt, 1 announce)
- Вердикт: **PARTIAL / CONCERNS**; общий PASS не заявляется

## Что подтверждено прогонами

- **R9** детерминирован: два прогона seed 1337, `n=1000` → `train=956 / golden=44`,
  sha256 `30b09b01…` / `ee989d7e…` совпали побайтно; `skipped_sources=81`.
- **R4** детерминирован: `--synth-r4 0` → `171 real / 159 train / 12 golden`; два прогона совпали.
- **Слой раскладки** `collect_role_datasets` собирает R9+R4 и проходит `--verify`; 12/12
  тестов слоя зелёные (shim без pytest).
- **Axiom-карточка** арифметически сходится: 104 438 записей, 114 225 419 approx-токенов,
  доли 0,5289/0,3923/0,0715/0,0073; md/json совпадают. Тесты пайплайна `axiom_ds` — 71 executed /
  0 failed (7 parametrized/фикстурных shim не исполнил); содержимое шардов с диска не пересчитано
  (нет `~/gb10-shared`).
- **Мини-блок env** целостен: sha256 `585a940c…` совпал с summary, 100 записей, 410
  assistant-сообщений, все `verdict_passed`.

## Что опровергнуто или не подтверждено

1. **«Ledger-путь R2 мёртв»** — неверно на текущем журнале. `build_role_sft --roles r2
   --n-r2 150` даёт 750 записей, 600 train/150 golden, exit 0; в golden 47 уникальных
   шаблонных фраз, **0/150** присутствуют в `meta.source`, `expected.arguments` пуст
   750/750. `collect_role_datasets --roles r2` собирает из этого снапшот и `--verify`
   говорит **OK**. Механически зелёный вход семантически ложен — главный риск.
2. **Стык добытчика R2 с раскладкой отсутствует**: в слое нет `mine_r2`/`--sessions`/
   `refusal`; `roles-v1-s1337` — двухролевой (R9+R4, mix 26 345), R2 в нём нет, и
   манифест не объявляет `missing_roles`. offer-19 не взят.
3. **Числа источника не запинены**: R9 golden 44 при 348 evidence-файлах против 39 при
   586; ADR-080 R9 11 686/314/5,77M токенов против прогона 11 672/328/6,42M. Нужен sha256
   манифеста состава источника + argv.
4. **R4 golden 12 из 150**, `history_ceiling` отсутствует; offer-20 не исполнен.
5. **Axiom SFT-вход не карточкован**: спека `DOMAIN-MIDTRAIN` называет
   `episodes-v1-sft.jsonl` + `sft-core-v1.jsonl.zst` (2 383→2 000), карточка — 2 043
   эпизода/122 verified и этих шардов не содержит. G4/M3 не закрыты.
6. **SFT-микс**: `build_sft_mix.py` не считает `duplicates_share`/`effective_passes`
   (SFT-STAGE §8.4); `run_sft_smoke.py:116` по умолчанию читает сырой v12, хотя спека §2
   это запрещает; канонический `sft_mix_v1` в коде не подключён; ratio 90/10 vs 85/15 vs
   88/12 не пиннут. У всех 100 записей `sft_env_block_v1-mini` `case_id=real-l0-00`.
7. **Схема `role-sft-v1`**: относительный `$id` ломает `jsonschema.validate` в
   дистрибутивном jsonschema 4.10.3; 1/12 miner-тестов падает без локального обхода.
8. **R2 mined-корпус измеряет отказ, а не компиляцию**: по finding-7…16 `qwen-code`
   (код подтверждён) 72,1 % пар — `null` из наблюдаемого ledger, в golden 75,8 % null;
   ошибка вызова и следующая реакция склеиваются в одну реплику; сплит делится по
   `sha256(id)` и assistant-12-граммам, поэтому одна реплика попадает в train и golden;
   аргументы и content не сканируются на секреты/PII; сессии всех проектов хоста
   смешаны с Axiom-ledger.
9. **B1-метрика R2 даёт PASS без аргументов**: `evaluate_r2` сравнивает только имя,
   считает ожидаемые `null` попаданием и требует `total>=150`, а не `positives>=150`.
   Unit-level контрпример: 150 записей с эталоном `read_file{path:...}` и ответом
   `{"name":"read_file","arguments":{}}` → accuracy 1.0, schema 1.0, passed=true.

## Сверка с другими ячейками

Записи `claude-code` (finding-2…6, practice-1) и `qwen-code` (finding-7…16, q-1,
practice-2) подтверждаются независимыми замерами, кроме одной формулировки: ledger-путь
не всегда отказывает — на текущем журнале он проходит с шаблонным golden. Это усиливает
finding-2. Ячейки `spine`, `kimi-code`, `qwen-code`, `theseus`, `claude-code`, `openclaw`
выпустили release с `final_status=failed` — это статус прогона/гейта, а не отзыв их
отчётов; отчёты `claude-code` и `qwen-code` использованы в сводке.

## Решения, нужные архитектору

- Q1: жёстко запрещать R2 через ledger без mined-источника.
- Q2: канонический вход SFT — `sft_mix_v1` 85/15, 88/12 или 90/10; запрещать запуск
  `run_sft_smoke` без явного `--data`/карточки микса.
- Q3: канон Axiom E — 2 043/122 или 2 383/2 000; sha256 `episodes-v1-sft.jsonl` и
  `sft-core-v1.jsonl.zst`.
- Q4: read-only монтирование `~/gb10-shared` и `~/.arch-harness/sessions` в аудит-ячейки.
- Q5: исправление Context ADR-080 про «ledger-путь мёртв».
- Q6: B1 R2 — только на позитивах с проверкой аргументов и отдельным null-precision
  или смешанная accuracy (сейчас PASS при пустых аргументах и 15/36 позитивов).

## Ограничения

`pytest` в песочнице нет — тесты гонялись shim-раннером; `spine`/`internal:audit-report`
недоступны; `~/gb10-shared` и журналы сессий не смонтированы, поэтому живой снапшот и
mined R2 имеют статус `evidence_partial`, а не подтверждённого факта.
