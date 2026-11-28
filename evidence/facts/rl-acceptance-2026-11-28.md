# Приёмка RLVR ролей — 2026-11-28 (независимая проверка, offer-54)

**Роль:** km-ver-2 (verification). **Задача:** `.arch-handoff/TASK.md` (копия миссии; файл
`.arch/swarm/MISSION-2026-11-28.md` в чекауте отсутствует). **Машинный факт:**
`evidence/facts/rl-acceptance-2026-11-28.json`.

## Итог

**Статус: NOT_MEASURED.** RLVR-чекпойнта, журнала стадии и golden для приёмки нет; сервер и GPU
недоступны; независимый прогон n≥150 выполнить нечем. Числа RLVR не заявляются и не пересказываются
как свои. Числа SFT в таблице «до» — **цитаты** существующих фактов, они не перемерялись.

Сверх «артефакта нет» проверена механика приёмки на синтетических входах (без модели). Найдено
**7 дефектов инструмента и контракта** (F1–F7: 3 критичных, 3 major, 1 minor) и одно процессное
ограничение контура (F8). Критичные: гейт входа не реализует критерий ADR-084 §2 и проходит при
`json_valid=0`; гейт обходится флагом `--preflight-gate off`; R2-приёмка даёт **PASS** на пустых
аргументах (argument-match не считается). Пока это не исправлено, даже появившийся журнал RLVR
нельзя принять как приёмку: он не доказывает ни гейт, ни качество ролей.

---

## 1. Почему NOT_MEASURED (предпосылки)

| Предпосылка | Состояние | Факт проверки |
|---|---|---|
| RLVR-чекпойнт | **нет** | `~/gb10-shared` отсутствует; `find / -xdev -name '*rl-roles*' -o -name 'stage-journal.json'` вне чекаута — пусто |
| Журнал `axiom-rl-roles-journal/2` | **нет** | ни одного `stage-journal.json` с этой схемой; в `evidence/runs/` только SFT-замеры `eval-r9-v2` |
| Golden роли R9 | **нет в чекауте** | `data/roles/` отсутствует; `roles-v1-s1337/r9/golden.jsonl` лежит вне контура (`~/gb10-shared/datasets`) |
| Сервер с моделью | **нет** | `curl 127.0.0.1:8098/health` → connection refused; 8097/8098 не слушаются |
| GPU / cc-gpu | **нет** | `/dev/nvidia*` отсутствует; `nvidia-smi` не связывается с драйвером; `cc-gpu` (и `cc_gpu`, `gpu-run`) в PATH нет |
| Git для коммита | **нет** | `.git` → несуществующий gitdir `~/axiom/.git/worktrees/...`; `git status` падает |

Миссия (п. 4) прямо разрешает этот исход: «Если чекпойнта/прогона нет — статус NOT_MEASURED с
причиной, а не пересказ чужих чисел». Причина — не отказ от работы, а отсутствие предмета замера в
контуре; после появления артефактов приёмка выполняется командами из §7.

Отчёт A10 сам подтверждает состояние: «прогон RL ещё не исполнен»
(`docs/reviews/ROLE-MODEL-V1-RESULT-2026-11-28.ru.md:37`); там же R9 — FAIL, R4/R2 — NOT_MEASURED.

---

## 2. Гейт входа: что реализовано и чего нет

ADR-084 §2 объявляет **пять** условий, включая **`json_valid` без маски ≥ 0,2 по роли**.
`compute_pre_rl_gate` (`tools/run_rl_roles.py:1022-1098`) считает только четыре:

| Условие ADR-084 §2 | В реализации |
|---|---|
| форма контракта ≥ 9/10 по роли | `contract_shape` — да, но это только префикс `{"status"` / `[` / `{"name"` (`:573-576`) |
| **`json_valid` без маски ≥ 0,2** | **нет поля и нет проверки** |
| дисперсия награды ≥ 20 % групп | `reward_std` — да |
| нет `context_overflow` на p95 | `overflow_p95` — да |
| декод ≥ 90 ток/с | `decode_toks` — да |

Исполняемая проба (синтетическая кассета, повторяющая вырожденный скелет v2b: 7 из 8 ответов —
`{"status":{"status":{` с `stop_reason=max_tokens`, 1 из 8 — валидный JSON с неверным статусом):

```
pre_rl_gate = {contract_shape: 1.0, reward_std: 1.0, overflow_p95: 0.366211,
               decode_toks: 100.0, passed: TRUE}
golden_before = {n: 30, json_valid: 0.0, status_match: 0.0, errors: 30}
```

То есть **гейт говорит «проходи», а `json_valid` на golden равен нулю**. Это ровно тот случай,
против которого написан ADR: «иначе и с маской не на чем учиться семантике». Скелет проходит
`contract_shape`, потому что проверяется префикс, а не разбор JSON.

Отдельно: `--preflight-gate` имеет допустимое значение `off` (`:1522`), а проверка исполняется
только при `on` (`:1372`). Проба с нулевой дисперсией награды:

| Флаг | exit | status | pre_rl_gate.passed |
|---|---|---|---|
| `on` (default) | 1 | `gate_failed` | false |
| `off` | 0 | `no_viable_groups` | false |

То есть при `off` стадия **стартует при проваленном гейте**; журнал честно пишет `passed=false`, но
отказа нет. Для приёмки это значит: недостаточно «журнал существует» — надо требовать
`pre_rl_gate.passed=true` (и, после исправления F1, `json_valid≥0,2`).

### Контрольная сверка заявления доски

На доске: «RLVR: гейт входа ADR-084 пройден (json_valid 0,9 >= 0,2)». Число 0,9 — это 27/30 на
**SFT v2c** (`evidence/facts/r9-v2c-eval-2026-11-28.json`), внешний 30-замер, а не `pre_rl_gate`
журнала RLVR. В самом `pre_rl_gate` поля `json_valid` нет — журналом это заявление не
подтверждается. (Число может быть верным как факт о v2c; оно не является записью гейта.)

---

## 3. Схема журнала

`JOURNAL_SCHEMA = "axiom-rl-roles-journal/2"` (`tools/run_rl_roles.py:77`), сборка — `:1155-1300`.
На синтетическом журнале, который пишет сам инструмент, все объявленные поля присутствуют:
`missing_keys = []`. Отклонения:

1. `pre_rl_gate` не несёт `json_valid` (см. §2).
2. ADR-085 §9 называет поле `golden` (before/after), реализация пишет
   `golden_before`/`golden_after`/`golden_history`. Внешний валидатор по букве ADR упадёт.
3. Нет поля идентичности **RLVR-чекпойнта на выходе** (есть только `sft_checkpoint`): приёмке
   не за что зацепиться, чтобы доказать, что чекпойнт — результат именно этого прогона (AD-4).

Вердикт по схеме: **partially_conformant**. Живого журнала для проверки нет — проверена только
схема, которую порождает код.

---

## 4. Контрпримеры метрики (проверка самой метрики, не модели)

Все прогоны — `tools/eval_roles.py --n 150 --stub-responses` на синтетических golden; это проверка
приёмочного прибора, а не измерение модели.

| Контрпример | Вердикт | Ключевые числа | Метрика должна не PASS? |
|---|---|---|---|
| **R9 always-null** | FAIL | json_valid **1.0**, schema_valid 0.0, status_match 0.0 | да, PASS не даёт — но `json_valid=1.0` (null — валидный JSON) |
| **R2 пустые аргументы** | **PASS** | tool_choice_accuracy 1.0, schema_valid 1.0, argument_match **0.0** (positives_n=50, null_n=100) | **нет — дефект** |
| **R4 частичное покрытие 9/10** | **PASS** | coverage **0.90** (порог 0.90), id/quote/line/comment 1.0 | **нет — дефект** |
| R4 лишние поля в пунктах | **PASS** | schema_valid **0.0**, coverage/id/quote/line/comment 1.0 | **нет — дефект** |
| R9 идеальные ответы (sanity) | PASS | json_valid/schema_valid/status_match 1.0 | — |

Разбор:

- **always-null.** Метрика PASS не даёт (schema/status нулевые), но `json_valid=1.0`: критерий
  гейта «json_valid ≥ 0,2» сам по себе стратегию «отвечай null» не отсекает. Нужен счёт по
  позитивам и schema/status.
- **пустые аргументы.** `evaluate_r2` (`tools/eval_roles.py:959-1050`) сравнивает только `name`;
  `arguments` не сверяются ни в приёмке, ни в награде `reward_r2` (`tools/run_rl_roles.py:339-362`:
  пустой dict — подмножество любой схемы → +1.0). Проба: все 50 позитивов отвечены
  `{"name":"read_file","arguments":{}}` при эталоне `{"path":"docs/x.md"}` → **PASS**,
  `argument_match=0.0`. Это и есть требуемый миссией `positives_n=50`, `null_n=100`,
  `argument-match=0.0` — инструмент таких полей **не печатает**.
- **частичное покрытие.** `coverage ≥ 0.90` (`:102-108`) — 10 % находок можно не вернуть и получить
  PASS. «Частичное покрытие» в смысле миссии порогом разрешено.
- **схема не гейтит.** `passed` для R4 (`:950-955`) не включает `json_valid`/`schema_valid`;
  пункты с лишними полями дают PASS при `schema_valid=0.0`.

---

## 5. Таблица «до / после»

| Стадия | Чекпойнт | Golden, n | json_valid | schema_valid | status_match | TTFT, мс | ток/с | Вердикт | Источник |
|---|---|---|---|---|---|---|---|---|---|
| SFT v2b | `sft_step_1600` (8331840f***) | r9, 50 | 0.0 | 0.0 | 0.0 | 10 696.8 | 95.73 | FAIL | `evidence/runs/eval-r9-v2/acceptance-50.json` |
| SFT v2b + guard | `sft_step_1600` | r9, 50 | 0.0 | 0.0 | 0.0 | 0.391 | — (errors=50) | FAIL (недействителен: 50×503) | `…/acceptance-50-guard.json` |
| SFT v2b + guard5 | `sft_step_1600` | r9, 20 | 0.0 | 0.0 | 0.0 | 38 369.4 | 13.35 | FAIL | `…/acceptance-20-guard5.json` |
| SFT r9 (отдельный) | `sft_step_1408` (23bf8a55***) | r9, 50 | 0.0 | 0.0 | 0.0 | 10 528 | 92.2 | FAIL | `evidence/facts/sft-r9-result-2026-11-28.json` |
| SFT v2c (инкумбент) | `sft_step_4000` | r9, 30 | 0.9 | 0.9 | 0.9 | — (call 6–21 с) | — | не приёмка (n=30) | `evidence/facts/r9-v2c-eval-2026-11-28.json` |
| **RLVR (после)** | **нет** | **нет** | **—** | **—** | **—** | **—** | **—** | **NOT_MEASURED** | этот отчёт |

Оговорки, без которых таблица врёт:

1. Числа «до» — **цитаты**, не независимый замер этой сессии (§1: сервера и GPU нет).
2. Строки SFT сняты на **разных** чекпойнтах и с разным n (20/30/50) — это не A/B. Для A/B по
   миссии нужен **один golden (sha256) и один сервер с двумя чекпойнтами**, одинаковые флаги.
3. Пороги R9 не менялись: `json_valid ≥ 0.95`, `schema_valid ≥ 0.95`, `status_match = 1.0`,
   `false_complete = 0`, `invented_step_refs = 0` (`tools/eval_roles.py:95-101`); латентность —
   130 ток/с, TTFT 2000 мс (`:212-213`), call — 90 с по умолчанию (`:214`). В
   `acceptance-50.json` порог call 120 с (прогон шёл с `--timeout 120`), в guard-прогоне — 90 с:
   **флаги различались**, это ещё один довод, что строки таблицы — не A/B.
4. Строка «SFT v2b + guard» — **недействительный прогон** (50×503: фасад запущен без
   `-m env.pocket_server`), объявлен таковым в `docs/reviews/ROLE-MODEL-V1-RESULT-2026-11-28.ru.md §8`;
   приведена только чтобы не терять след, в вердикт не входит.

---

## 6. Находки

### F1 · critical · гейт не реализует `json_valid ≥ 0,2`
`compute_pre_rl_gate` (`tools/run_rl_roles.py:1022-1098`) не считает `json_valid`; `pre_rl_gate`
его не содержит (`:1216`). `contract_shape` — только префикс (`:573-576`), поэтому скелет
`{"status":{"status":{` даёт 1.0. Проба: `passed=true` при `golden_before.json_valid=0.0`.
**Фикс:** добавить `json_valid` (без маски) в решение и в журнал; блокировать при < 0,2.

### F2 · critical · гейт обходится `--preflight-gate off`
`:1372` исполняет проверку только при `on`; `:1522` разрешает `off`. Проба: `off` → exit 0 при
`pre_rl_gate.passed=false`. **Фикс:** убрать `off` или требовать `passed=true` для любого `status=ok`.

### F3 · critical · R2 PASS на пустых аргументах
`evaluate_r2` (`tools/eval_roles.py:959-1050`) и `reward_r2` (`tools/run_rl_roles.py:339-362`) не
сверяют `arguments` с эталоном; `argument_match`/`positives_n`/`null_n` не печатаются. Проба:
`positives_n=50`, `null_n=100`, `argument_match=0.0` → **PASS**, `tool_choice_accuracy=1.0`.
**Фикс:** считать argument-match по позитивам, печатать разложение, гейтить им PASS; в награде
сверять arguments с expected.

### F4 · major · R4 PASS на частичном покрытии и на схемно-невалидных пунктах
Порог `coverage ≥ 0.90` (`:102-108`) разрешает 9/10; `passed` (`:950-955`) не включает
`json_valid`/`schema_valid`, поэтому пункты с лишними полями дают PASS при `schema_valid=0.0`.
**Фикс:** включить schema/json в passed; объявить допустимость 10 % пропусков или поднять порог.

### F5 · major · `json_valid` не различает `null`
`parse_content` принимает `null`; always-null даёт `json_valid=1.0` (schema 0, status 0).
Сам по себе критерий «json_valid ≥ 0,2» обходится стратегией «всегда null».
**Фикс:** в гейте считать долю не-null объектов контракта (schema_valid) либо печатать `null_n`
и требовать schema ≥ порога.

### F6 · major · стадия не реализует контракт приёмки §6
Нет `--share`/`--safety-share` (argparse: unrecognized arguments), нет обязательного
`--eval-golden`, `acceptance.json` не пишется; `--role mix` без golden даёт `status=ok`,
`golden_before=null`. **Фикс:** реализовать §6 и писать `acceptance.json` с дельтами против SFT.

### F7 · minor · имя поля `golden` расходится с ADR-085 §9
Реализация: `golden_before`/`golden_after`/`golden_history`. **Фикс:** привести имена к ADR или
зафиксировать схему с полным перечнем.

### F8 · info · процессные ограничения чекаута
Нет mission-файла, нет gitdir, нет `board.jsonl`, MCP доски не экспонирован. Записи — ниже.

---

## 7. Как воспроизвести

```bash
# 1. Офлайн-пробы метрики и гейта (без GPU, без модели)
python3 evidence/runs/rl-acceptance-2026-11-28/probe/probe.py

# 2. Когда появится RLVR-чекпойнт и сервер — приёмка n>=150 (A/B):
#    RLVR
python3 tools/eval_roles.py --base-url http://<rl-server>:<port> \
  --golden <roles-v1-s1337/r9/golden.jsonl> --roles r9 --n 150 \
  --render none --model axiom-arch-slice \
  --out evidence/runs/rl-acceptance-2026-11-28/acceptance-rlvr-r9-150.json
#    SFT (тот же golden, тот же сервер/флаги, другой чекпойнт)
python3 tools/eval_roles.py --base-url http://<sft-server>:<port> \
  --golden <тот же файл> --roles r9 --n 150 \
  --render none --model axiom-arch-slice \
  --out evidence/runs/rl-acceptance-2026-11-28/acceptance-sft-r9-150.json
# 3. Сверить: thresholds в обоих отчётах равны tools/eval_roles.py:95-101;
#    pre_rl_gate.passed=true и pre_rl_gate.json_valid>=0.2 в stage-journal.json.
```

Требования к приёмке, которые надо проверить в артефактах (сейчас невыполнимы):
`sha256(golden)` совпадает в обоих прогонах; `model`, `render`, `seed`, `max_tokens` одинаковы;
`n≥150`; `false_complete=0`; `invented_step_refs=0`; латентность тем же прибором.

---

## 8. Доска роя

Публикация через MCP недоступна (`.arch-handoff/AGENTS.md`: host-side MCP нет; `board.jsonl`
отсутствует). Ниже — готовые структурированные записи для архитектора.

| Тип | Заголовок | Суть | Границы |
|---|---|---|---|
| finding | `rlacc-2026-11-28-F1` | pre_rl_gate не считает `json_valid`; `passed=true` при `json_valid=0`; скелет проходит по префиксу | `tools/run_rl_roles.py`, `docs/adr/ADR-084` — вне моей рамки |
| finding | `rlacc-2026-11-28-F2` | `--preflight-gate off` позволяет старт при `passed=false` | `tools/run_rl_roles.py` |
| finding | `rlacc-2026-11-28-F3` | R2 PASS на пустых аргументах; `argument_match`/`positives_n`/`null_n` не печатаются | `tools/eval_roles.py`, `tools/run_rl_roles.py` |
| finding | `rlacc-2026-11-28-F4` | R4 PASS на coverage 0.90 и на пунктах с лишними полями (`schema_valid=0`) | `tools/eval_roles.py` |
| finding | `rlacc-2026-11-28-F5` | `json_valid=1.0` у always-null: null — валидный JSON | `tools/eval_roles.py` |
| finding | `rlacc-2026-11-28-F6` | Нет `--share`/`--safety-share`, обязательного `--eval-golden`, `acceptance.json` | `tools/run_rl_roles.py`, спека §6 |
| finding | `rlacc-2026-11-28-F7` | Поле `golden` в ADR-085 §9 против `golden_before/after` в коде | `docs/adr/ADR-085`, `tools/run_rl_roles.py` |
| question | `q-rlvr-artifacts` | Где ожидаемый путь RLVR-чекпойнта и журнала? Когда будет доступен сервер с RLVR+SFT для A/B? | ответ архитектора |
| announce | `a-rlvr-acceptance-not-measured` | Приёмка RLVR 28.11 — NOT_MEASURED: нет чекпойнта/журнала/golden/сервера; числа RLVR не заявляются. Механика приёмки имеет 3 критичных дефекта (F1–F3); после фикса — повторная приёмка командами §7 | — |

Claim задачи: `SWARM.json` — `task: offer-54`; атомарный claim через MCP не выполнен (инструмент
не экспонирован), фиксирую факт здесь.

---

## 9. Что не делалось

- GPU не запускался (запрет миссии; и он недоступен).
- Модель не вызывалась: все числа §4 — синтетические пробы метрики.
- Чужие числа RLVR не пересказываются как результат: столбец «после» пуст.
- Вне границ записи (`docs/reviews/**`, `evidence/facts/**`, `evidence/runs/**`) ничего не менялось.
- `.arch-handoff/result.json` не писался: путь вне рамки ADR-176; машинный результат —
  `evidence/facts/rl-acceptance-2026-11-28.json` и stdout харнесса. Если пакетная приёмка
  требует `result.json`, это процессный долг харнесса, а не пропуск в работе.
