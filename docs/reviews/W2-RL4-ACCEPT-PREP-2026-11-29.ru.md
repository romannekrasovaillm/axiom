# W2-5: подготовка приёмки R9 A/B — SFT v2d против rl4-anchor (29.11.2026)

- Линия: **W2-5**, task-offer **offer-60**, профиль `cc-gpu`. Миссия `.arch/swarm/MISSION-2026-11-29-wave2.md` в этом срезе отсутствует; работа велась по `.arch-handoff/TASK.md`.
- Решения: ADR-084 §5 (приёмка RL-чекпойнта), ADR-085 §10 (стоп-правило), AD-8 (смета до запуска), AD-7 (одна нагрузка), AD-4 (пины), уроки LSN-ebf28aa5/2d16c2bd (пин чекпойнта **значением**).
- Состояние: **подготовлено, GPU не запускался**. На GB10 идёт `rl4-anchor-r9-v2d-full`, лок кампании занят — по AD-7 прогон исполняет архитектор после освобождения карты.
- Изменённые файлы: `evidence/budget/axiom-eval-rl4-anchor-r150-2026-11-29.json`, `tools/eval_accept_r9_ab.sh`, `tools/check_eval_comparability.py`, `tools/eval_roles.py` (только поля отчёта), `tools/tests/test_check_eval_comparability.py`, `tools/tests/test_eval_roles_identity.py`, этот отчёт.

## 1. Смета (AD-8)

`evidence/budget/axiom-eval-rl4-anchor-r150-2026-11-29.json`, схема `budget-estimate/v1`, `run_ref` = имя файла.

| Компонент | GPU-ч |
|---|---|
| проверка карты и лок кампании | 0,02 |
| фасад A: загрузка/компиляция/прогрев | 0,08 |
| eval A (SFT v2d), n=150, T=0 | 0,17 |
| фасад B: загрузка/компиляция/прогрев | 0,08 |
| eval B (лучший шаг rl4-anchor), n=150, T=0 | 0,17 |
| независимый пересчёт и отчёт | 0,03 |
| резерв на p95-латентность и один повтор | 0,35 |
| **Итого** | **0,90** |

Расчёт: время из факта прошлой приёмки `evidence/facts/r9-v2d-eval-compact-2026-11-29.json` — TTFT 2,0–2,6 с, 44,6–64 ток/с, медиана вызова 2,2–2,6 с; 150 ответов ≈ 7–10 мин; загрузка и компиляция фасада ≈ 3 мин; прогрев ≈ 1 мин. Два прогона: 2 × (3 + 1 + 10) = 28 мин, проверки и отчёт ≈ 2 мин; резерв ×1,8 → 0,9 GPU-ч. Лимит 0,9 GPU-ч, потолок задачи — 1,0.

Проверка:

```bash
python3 tools/check_budget_gate.py --verify --run-ref axiom-eval-rl4-anchor-r150-2026-11-29
# [axiom-eval-rl4-anchor-r150-2026-11-29] OK: usd 0 ≤ лимит 0
# Итог: PASS — сметы 1 прогонов валидны
```

Стоп-правило сметы: n=150, T=0, seed 1337, раскладка `compact-v1`, guard `r9` — пороги роли не меняются; превышение 0,9 GPU-ч или 15 мин на эвал (`--max-runtime 900`) — стоп; невыполнение ADR-084 §5 — RL-чекпойнт не принимается, остаётся SFT (честный FAIL).

## 2. План A/B: `tools/eval_accept_r9_ab.sh`

Скрипт — **план**: без `--dry-run` его запускает архитектор/человек на GB10; `--dry-run` только печатает команды и не вызывает ни `nvidia-smi`, ни `flock`, ни `curl`, ни Python.

Последовательность:

1. **Выбор шага B по журналу стадии** (ADR-085 §10). База — первый замер `golden_history`; триггер — первый замер с `step >= threshold_steps`, у которого дельта `status_match` к базе `< -tolerance`; берётся замер **непосредственно перед** триггером. Стоп-правило не сработало — берётся последний замер. `tolerance` и `threshold_steps` читаются из `stop_rule` журнала; флаги `--stop-tolerance` (0,10) и `--stop-rule-steps` (1) — запасные. Если лучший шаг ≤ 0 (SFT-инициализация) — выход 1 с честным «RL-чекпойнт не принимается», без эвала.
2. **Смета**: `tools/check_budget_gate.py --preflight axiom-eval-rl4-anchor-r150-2026-11-29`; отказ — выход 7.
3. **Карта**: `nvidia-smi` util < 10 % и нет процессов `run_rl_roles|run_sft|run_sft_smoke|pretrain_run|pocket_server`; иначе выход 4 (AD-7).
4. **Лок кампании**: `flock -n` на `~/gb10-shared/.locks/axiom-r9-campaign-20261129.lock`; занят — выход 3. Пока `rl4-anchor` жив, лок занят — это ожидаемый отказ, а не дефект.
5. **Фасад A** (SFT v2d) на `:8097`: `--config-path net/config-arch195m.json --ckpt <A> --tokenizer-dir <...> --host 127.0.0.1 --port 8097 --max-len 4096 --prompt-format tokens --decode-guard r9 --guard-temperature request --no-repeat-ngram 4`. Затем `/health` → warmup (один запрос `max_tokens=1`) → `/health` ещё раз (после загрузки появляется `tree_hash`) → сверка `tree_hash` с ожидаемым (префиксом) → eval n=150 T=0.
6. **Фасад B** (лучший шаг `rl4-anchor`): те же аргументы и тот же чекаут, меняется только `--ckpt`; та же последовательность `/health` → warmup → `/health` → сверка tree_hash с журналом/манифестом → eval n=150 T=0.
7. **Независимый пересчёт**: `tools/check_eval_comparability.py --mode ab --adr084` по двум артефактам; вердикт ADR-084 §5 пишется в `adr084-verdict.json`.

Пины eval (обязательные):

- `XLA_FLAGS=--xla_gpu_deterministic_ops` — иначе `environment_pin_mismatch` (проверено фактом 29.11);
- `NET_JAX_BACKEND=gpu`, `JAX_PLATFORMS=cuda`, `JAX_DEFAULT_MATMUL_PRECISION=highest`;
- `--seed 1337`, T=0, `--decode-guard r9`, `--server-prompt-format tokens`, `--render compact-v1`, `--role-max-tokens 256`, `--no-repeat-ngram 4`, `--timeout 90`, `--max-runtime 900`;
- `--ckpt`, `--ckpt-tree-hash` (16-символьный префикс из `/health`), `--ckpt-sha256` (sha256 `manifest.json`), `--ckpt-step`, `--tokenizer` (sha256 считается в отчёте автоматически).

Коды возврата: 0 — ACCEPT; 1 — REJECT (честный FAIL, остаётся SFT); 2 — NOT_COMPARABLE; 3 — лок занят; 4 — карта занята; 5 — журнал/чекпойнт не найдены; 6 — eval не измерен/ошибка входа; 7 — смета не открывает прогон.

Dry-run (проверено, выход 0):

```bash
cd ~/axiom-rl
tools/eval_accept_r9_ab.sh --dry-run \
  --stage-journal ~/axiom-rl/evidence/runs/rl4-anchor-r9-v2d-full/stage-journal.json \
  --baseline-ckpt ~/gb10-shared/checkpoints/sft-checkpoints \
  --rl-ckpt-root ~/gb10-shared/checkpoints/rl-roles/rl4-anchor-r9-v2d-full \
  --python ~/venv-axiom-0112/bin/python \
  --out-dir ~/axiom-rl/evidence/runs/eval-r9-rl4-anchor-ab-2026-11-29
```

## 3. Сравнимость: поля отчёта и `tools/check_eval_comparability.py`

Урок LSN-ebf28aa5/2d16c2bd: отчёт без идентичности чекпойнта — справочное число. Поэтому:

- `tools/eval_roles.py` теперь пишет в `pins` **значения**: `checkpoint.path`, `checkpoint.tree_hash`, `checkpoint.sha256` (sha256 `manifest.json`, либо явный `--ckpt-sha256`), `checkpoint.step` (явный `--ckpt-step`, иначе из имени `step-000123`/`sft_step_4000`), `tokenizer_sha256` (файл или каталог с `tokenizer.model`), `layout` (`prompt_version`, `prompt_format`, `render`, `render_max_chars`), плюс прежние `golden.sha256`, `seed`, `temperature`, `decode_guard`, `code_sha256`. Добавлен агрегат `pins.identity.{complete,missing}`: он не меняет вердикт приёмки, но показывает, пригоден ли артефакт для A/B.
- `evaluate_r2` и хуки журнала не тронуты; изменения — только поля отчёта и три необязательных флага (`--ckpt-sha256`, `--ckpt-step`, `--tokenizer-sha256`). Существующие 38 тестов `test_eval_roles*.py` зелёные.

`tools/check_eval_comparability.py`:

- `--mode identity` (по умолчанию) — два артефакта одного прогона: все пины, включая идентичность чекпойнта (`tree_hash` + `sha256` + `step`), обязаны совпадать. Другой чекпойнт/golden/seed — `not_comparable` (выход 2) с перечнем полей.
- `--mode ab` — пара A/B: методика и окружение совпадают, чекпойнты **обязаны различаться**; одинаковый чекпойнт — `not_comparable`.
- Любой отсутствующий пин — `not_comparable` (fail-closed): «нет значения» не равно «значения совпали».
- Проверяется и объём: `n >= 150`, `measured_n == n`, `errors == 0`, `acceptance_status != NOT_MEASURED`; артефакт ниже объёма приёмки в сравнение не идёт.
- `--adr084` — машинный гейт п. 5 (см. §4). `--json` — машинный отчёт, `--out` — атомарная запись, `--selftest` — 8 встроенных мутантов.

Тесты: `tools/tests/test_check_eval_comparability.py` — 15 тестов (одинаковые пины; другой ckpt/golden/seed; отсутствие sha; NOT_MEASURED; A/B с разными и одинаковыми чекпойнтами; accept/reject по каждому критерию ADR-084). `tools/tests/test_eval_roles_identity.py` — 5 тестов на поля идентичности. `tools/tests/test_eval_accept_r9_ab.py` — 6 тестов скрипта-плана (`bash -n`, shellcheck при наличии, dry-run без вызовов nvidia-smi/curl/flock, выбор шага, честный отказ при шаге 0, отказ без журнала).

## 4. Критерии ADR-084 §5 в машинном виде

Применяются только к паре `--mode ab --adr084` и только если артефакты сравнимы.

| Критерий | Оператор | Смысл |
|---|---|---|
| `json_valid` кандидата | `>=` базового | структура не деградировала |
| `status_match` кандидата | `>` базового (строго) | семантика улучшилась |
| `false_complete` кандидата | `== 0` | ложных `complete` нет |
| `invented_step_refs` кандидата | `<=` базового | выдуманных `step:` не больше |

Все четыре выполнены → `accept`, выход 0. Хотя бы один нет → `reject`, выход 1, «RL-чекпойнт не принимается: остаётся SFT (честный FAIL)». Несравнимые артефакты → `not_comparable`, выход 2, гейт не применяется (вердикта нет).

## 5. Выполненные проверки (CPU, песочница)

| Проверка | Команда | Результат |
|---|---|---|
| смета | `python3 tools/check_budget_gate.py --verify --run-ref axiom-eval-rl4-anchor-r150-2026-11-29` | PASS, 0,9 ≤ 1,0 GPU-ч |
| новые тесты сравнимости | `python3 -m pytest tools/tests/test_check_eval_comparability.py -q` | 15 passed |
| новые тесты пинов | `python3 -m pytest tools/tests/test_eval_roles_identity.py -q` | 5 passed |
| прежние тесты эвала | `python3 -m pytest tools/tests/test_eval_roles.py tools/tests/test_eval_roles_render.py -q` | 38 passed |
| тесты скрипта-плана | `python3 -m pytest tools/tests/test_eval_accept_r9_ab.py -q` | 6 passed |
| selftest чекера | `python3 tools/check_eval_comparability.py --selftest` | 8/8 ok, exit 0 |
| shellcheck | `shellcheck -x tools/eval_accept_r9_ab.sh` (0.11.0) | exit 0, замечаний нет |
| синтаксис bash | `bash -n tools/eval_accept_r9_ab.sh` | exit 0 |
| dry-run | `tools/eval_accept_r9_ab.sh --dry-run --stage-journal <фикстура>` | exit 0; печатает команды, ничего не исполняет |
| выбор шага (живой разбор фикстуры) | стоп на шаге 3 при допуске 0,10 | выбран шаг 2 |
| выбор шага без срабатывания | допуск 0,5 | выбран последний шаг |
| выбор шага при провале на шаге 1 | — | выход 1, «остаётся SFT» без эвала |

Сводный прогон затронутых наборов (`test_check_eval_comparability`, `test_eval_roles_identity`, `test_eval_accept_r9_ab`, `test_eval_roles`, `test_eval_roles_render`, `test_gen_rollouts`): **87 passed**.

Полная сюита `tools/tests` в песочнице красная по окружению: 118 failed / 8 errors — наборы SFT-чекпойнтинга, пресетов и токенизатора импортируют `numpy`/`jax` и требуют git-репозитория и рабочих данных, которых в песочнице нет; четыре модуля не собираются (`git rev-parse` в `test_a4_*`, `numpy` в `test_bf16_campaign_scripts`/`test_eval_checkpoint`). К изменённым файлам это отношения не имеет: все 81 тест, импортирующие `eval_roles`/`check_eval_comparability` (включая 20 новых), зелёные.

## 6. Что не исполнялось и почему

- **GPU-прогон не исполнялся**: на GB10 идёт `rl4-anchor-r9-v2d-full`, лок кампании занят; агент в песочнице не видит GPU (AD-7, AD-8). Скрипт при занятом локе откажет — это штатное поведение.
- **Путь журнала стадии** в задаче не назван: по умолчанию `~/axiom-rl/evidence/runs/rl4-anchor-r9-v2d-full/stage-journal.json`; архитектор передаёт фактический `--stage-journal`. Если журнала нет — выход 5, без «угадывания» шага.
- **sha256 golden** в факте приведён префиксом (`abc3675d`); полный хеш в песочнице недоступен. Скрипт не подставляет усечённое значение: `--golden-sha256` необязателен, отчёт всё равно несёт полный `pins.golden.sha256`, а сравнимость проверяет его значение.
- **Коммит делает контур, не агент**: профиль `cc-gpu` прямо запрещает `git commit` из песочницы (`.git` вне смонтированного набора, корень рабочего дерева read-only; запись разрешена только в `tools/**`, `docs/reviews/**`, `evidence/{facts,runs,budget}/**`, ADR-176). Файлы подготовлены в рабочем дереве; команда для контура/владельца — в §7.

## 7. Точные команды для архитектора

Предусловие: стадия `rl4-anchor-r9-v2d-full` завершена, лок отпущен, фасад :8095 остановлен. Скрипт, смета и `check_eval_comparability.py` должны быть в чекауте, из которого идёт прогон (`--repo`); до влития W2-5 это рабочее дерево, после — основная ветка.

```bash
# 1. Журнал стадии: шаги, status_match, json_valid и решение стоп-правила
jq -r '.stop_rule' ~/axiom-rl/evidence/runs/rl4-anchor-r9-v2d-full/stage-journal.json
jq -r '.golden_history[] | [.step, .status_match, .json_valid] | @tsv' \
  ~/axiom-rl/evidence/runs/rl4-anchor-r9-v2d-full/stage-journal.json

# 2. Карта и лок свободны
nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits
flock -n ~/gb10-shared/.locks/axiom-r9-campaign-20261129.lock true && echo lock-free

# 3. Смета открывает прогон
cd ~/axiom-rl
python3 tools/check_budget_gate.py --preflight axiom-eval-rl4-anchor-r150-2026-11-29

# 4. Сухой прогон: только печать команд
tools/eval_accept_r9_ab.sh --dry-run \
  --stage-journal ~/axiom-rl/evidence/runs/rl4-anchor-r9-v2d-full/stage-journal.json \
  --baseline-ckpt ~/gb10-shared/checkpoints/sft-checkpoints \
  --rl-ckpt-root ~/gb10-shared/checkpoints/rl-roles/rl4-anchor-r9-v2d-full \
  --python ~/venv-axiom-0112/bin/python \
  --out-dir ~/axiom-rl/evidence/runs/eval-r9-rl4-anchor-ab-2026-11-29

# 5. Живой прогон (та же команда без --dry-run)
tools/eval_accept_r9_ab.sh \
  --stage-journal ~/axiom-rl/evidence/runs/rl4-anchor-r9-v2d-full/stage-journal.json \
  --baseline-ckpt ~/gb10-shared/checkpoints/sft-checkpoints \
  --rl-ckpt-root ~/gb10-shared/checkpoints/rl-roles/rl4-anchor-r9-v2d-full \
  --python ~/venv-axiom-0112/bin/python \
  --out-dir ~/axiom-rl/evidence/runs/eval-r9-rl4-anchor-ab-2026-11-29
# 0 — ACCEPT; 1 — REJECT (остаётся SFT); 2 — NOT_COMPARABLE; 3/4/5/6/7 — отказ до/во время прогона

# 6. Независимый пересчёт вручную (если нужен отдельный вызов)
cd ~/axiom-rl
python3 tools/check_eval_comparability.py \
  --baseline evidence/runs/eval-r9-rl4-anchor-ab-2026-11-29/acceptance-a-sft-v2d.json \
  --candidate evidence/runs/eval-r9-rl4-anchor-ab-2026-11-29/acceptance-b-rl4-step-<NNNNNN>.json \
  --mode ab --adr084 --json \
  --out evidence/runs/eval-r9-rl4-anchor-ab-2026-11-29/adr084-verdict.json
```

Ожидаемые артефакты прогона: `acceptance-a-sft-v2d.json`, `acceptance-b-rl4-step-<NNNNNN>.json`, `health-a.json`, `health-b.json`, `warmup-*.json`, `facade-*.log`, `ab-run-summary.json`, `adr084-verdict.json`.

Коммит (из терминала владельца, вне песочницы):

```bash
git add evidence/budget/axiom-eval-rl4-anchor-r150-2026-11-29.json \
        tools/eval_accept_r9_ab.sh tools/check_eval_comparability.py tools/eval_roles.py \
        tools/tests/test_check_eval_comparability.py tools/tests/test_eval_roles_identity.py \
        docs/reviews/W2-RL4-ACCEPT-PREP-2026-11-29.ru.md
git commit -m "W2-5 (offer-60): смета и план A/B приёмки R9 (v2d против rl4-anchor), сравнимость и гейт ADR-084 §5"
```

## 8. Риски и ограничения

- **Один чекаут на оба фасада.** A и B запускаются из одного `--repo` (по умолчанию `~/axiom-rl`), чтобы отличались только веса. Если код кампании изменился после чекпойнта, `pins.code_sha256` в отчётах разойдётся — сравнимость это покажет.
- **tree_hash — префикс.** `/health` отдаёт 16-символьный префикс, манифест — полный sha256; сверка идёт префиксом в обе стороны, в отчёт попадает значение `/health`. Это осознанно: отчёт фиксирует то, что реально загрузил фасад.
- **Порог стоп-правила из журнала.** Если в `stop_rule` нет `tolerance`/`threshold_steps`, берутся флаги 0,10/1. Архитектор может переопределить их явно; менять пороги после прогона нельзя.
- **Лок кампании.** Пока `rl4-anchor` держит лок, скрипт откажет (выход 3). Это защита от второго прогона на той же карте, а не ошибка плана.
- **Лимит 0,9 GPU-ч.** p95-латентность выше медианы в 1,5 раза уже учтена резервом; при повторе одного эвала смета остаётся в 1,0 GPU-ч. Превышение — стоп, разбор, а не «ещё немного».
- **Guard r9 против «немаскированного» ADR-084.** Задание предписывает обоим фасадам `--decode-guard r9`; поправка ADR-084 №2 говорит о приёмке на немаскированном golden. Текущий план измеряет продуктовый режим (guard r9) и применяет критерии §5 к нему. Для строгого немаскированного гейта нужен второй прогон с `--decode-guard none` — это +0,4 GPU-ч и отдельная смета, в текущие 0,9 не входит.

## 9. Доска роя

Публикацию выполняет архитектор (host-side MCP в этом адаптере нет; доска вшита в задание).

| Тип | Заголовок | Суть | Границы |
|---|---|---|---|
| announce | W2-5 (offer-60): смета и план A/B R9 готовы | Смета 0,9 GPU-ч, скрипт-план, чекер сравнимости и ADR-084 §5, отчёт; GPU не запускался (AD-7) | `tools/**`, `evidence/budget/**`, `docs/reviews/**` |
| finding | sha256 golden в факте — префикс | `evidence/facts/r9-v2d-eval-compact-2026-11-29.json` несёт `abc3675d` (8 символов); для `--expect-golden-sha256` нужен полный sha256. Скрипт не подставляет префикс: пин необязателен, полный хеш всё равно пишется в отчёт | архитектору: передать полный хеш или оставить пин пустым |
| finding | путь журнала rl4-anchor не назван | Default `~/axiom-rl/evidence/runs/rl4-anchor-r9-v2d-full/stage-journal.json`; фактический путь подтверждает архитектор, иначе скрипт отказывает (выход 5) | `--stage-journal` |
| question | шаг B при стопе на шаге 1 | Если падение > 0,10 случилось уже на шаге 1, лучший шаг = 0 (SFT): RL-чекпойнт не принимается без эвала, это заложено (выход 1). Подтвердить, что такой исход считается честным FAIL, а не поводом ослабить стоп-правило | ADR-084 §5, ADR-085 §10 |
| question | guard r9 или немаскированный golden | Задание задаёт `--decode-guard r9` для A/B; ADR-084 §5 (поправка №2) — приёмка на немаскированном golden. План измеряет продуктовый режим r9; нужен ли отдельный немаскированный прогон (+0,4 GPU-ч) | ADR-084 §5, смета |
