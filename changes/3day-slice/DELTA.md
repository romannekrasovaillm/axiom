# DELTA — 3-дневный срез AXIOM-arch (change id: `3day-slice`)

- Дата: 2026-11-23 · Статус: Proposed (исполняется) · Решения: `ADR-074`, `ADR-075`
- Родительский контекст: `docs/specs/PIPELINE-V6.ru.md` §12 (тонкий срез), `docs/specs/ROLES-IN-ARCHSPINE.ru.md`, `docs/adr/ADR-071`
- Маршрут значимости: **Critical** (5 триггеров: api_contract_change, cross_domain_integration, new_component, new_datastore, significant_nfr)
- Цель владельца дословно: «за 3 дня создать что-то полезное в модели с нуля, запустить и показать прототип этой модели в АрхСпайне»

## 0. Что производится (артефакты среза)

| # | Артефакт | Путь | Кто создаёт |
|---|---|---|---|
| 1 | Конфиг модели среза (8 слоёв, 199,46M/42,79M, vocab 48K) | `net/config-arch195m.json` | архитектор (готово) |
| 2 | Контракт записи ролей | `docs/specs/role-sft-v1.schema.json` | архитектор (готово) |
| 3 | Токенизированный срез-корпус + манифест + карточка | `~/gb10-shared/datasets/axiom-slice-v1/{tokens,tokenizer,card.json}` | прогон S0-lite |
| 4 | Чекпоинт претрейна 150M | `~/gb10-shared/checkpoints/axiom-slice-pretrain/` | прогон S2 |
| 5 | Данные ролей R9/R4 (+golden) | `~/gb10-shared/datasets/axiom-role-sft-v1/{train,golden}.jsonl` | `tools/build_role_sft.py` |
| 6 | Чекпоинт SFT | `~/gb10-shared/checkpoints/axiom-slice-sft/` | прогон S4 |
| 7 | OpenAI-совместимый сервер | `env/pocket_server.py` | кодовый харнесс (пакет H2) |
| 8 | Механическая приёмка ролей | `tools/eval_roles.py` → `evidence/3day-slice/acceptance.json` | кодовый харнесс (H2) |
| 9 | Кассета ArchSpine + отчёт сравнения | `evidence/3day-slice/archspine-cassette/`, `evidence/3day-slice/shadow-report.json` | прогон S7 |
| 10 | Диаграмма прототипа (Archify IR → HTML) | `docs/diagrams/axiom-3day-slice.architecture.json` + `.html` | архитектор |
| 11 | Итоговый отчёт | `docs/RESULTS-3DAY-SLICE.ru.md` | архитектор по evidence |

## 1. Объект: модель, данные, бюджет

### 1.1 Модель

`net/config-arch195m.json` — исполнимая геометрия ADR-071 (поправка ADR-074):

- 8 слоёв = 2 целых блока `[K,K,K,M]` (6 KDA + 2 MLA), hidden 768, 6 голов × 128;
- LatentMoE: 64 routed top-1 + 1 shared (320), latent 256, expert_int 320; dense MLP 2816;
- vocab 48 000, tied; ViT 128/2 (0,6M, в срезе не тренируется отдельно);
- **total 199 464 819 / active 42 789 356** — пересчитывается тестом, не декларируется;
- декод: 0,399 ГБ/токен bf16.

### 1.2 Данные среза (S0-lite), цель 180–200M токенов

| источник | путь (канон) | доля | что даёт |
|---|---|---|---|
| D1 агентная архитектура | `~/gb10-shared/datasets/axiom-domain-ds-v1` (срез) | 25% | язык задач, инструменты, рассуждение |
| D3 ИТ-архитектура | `~/gb10-shared/datasets/d3-arch-v1` | 20% | arc42/ADR/паттерны |
| D4 ArchSpine | `~/gb10-shared/datasets/domain-purged-v1` (срез) + `spine-bank`/`spine-bank-private` тексты контура | 25% | спайн, инварианты, fitness, ADF |
| RU внешний | `~/gb10-shared/datasets/ru-external-v1` (10 шардов, odc-by) | 20% | русский вне контура |
| EN/код | `~/gb10-shared/datasets/axiom-pretrain-l3` текстовые шарды (срез) | 10% | структура, код, JSON |

Правила: только текстовые источники, никаких `.npy`/бинарей прошлых словарей; режем по границам документов; `tools/pretokenize.py` с `--tokenizer` v4 48K; **12-граммовый leak-check против `eval-v4` обязателен до обучения** (`tools/check_eval_leak.py`, C-043, AD-12). Выход — packed bins T=8192 (`[BOS] + поток + [EOS]`), манифест `tokens/manifest-*.json` со sha256 и числом токенов.

### 1.3 Бюджет вычислителя (GB10, одна нагрузка за раз — AD-7; waiver 31.10.2026 — только учёт стоимости)

| стадия | токенов | темп (план) | часы | факт |
|---|---|---|---|---|
| S0-lite токенизация | 192,5M (D 154,4 + W 38,1) | encode_batch 2,58M ток/с на 12 ядрах (0,48M в один поток); факт 6,42M ток/с на 8 воркерах | 0,1–0,2 ч CPU на 1,8 ГБ + I/O и leak-check; в бюджете 2–3 ч консервативно | **факт 24.11.2026: 24,1 с, 1,13 ГБ текста → 192,5M токенов; сборка корпуса — минуты** (`docs/RESULTS-S0-LITE-2026-11-24.ru.md`) |
| S1 walking skeleton | 10M (305 шагов) | ≥2 000 ток/с | 0,9–1,4 + компиляция | G1–G4; G5 — на первых 6 ч S2 |
| S2 претрейн (ADR-076) | **40M = 1 221 шаг** | 380–411 ток/с (замер) | **27–29** | чекпоинты каждые 100 шагов; 150M отложен |
| S4 SFT | 6–8M ×2 эпохи | 500–900 ток/с | 3–5 | exact-match/схема |
| S6 приёмка + S7 shadow | — | — | 4–6 | отчёт |
| **итого (v0, 40M)** | | | **~37–40 ч** из 72 | буфер 30+ ч; 150M — после профилирования шага |

Резерв на сбой: `--resume` с последнего чекпоинта; при G1 <2 000 ток/с бюджет S2 урезается до 100M (ADR-074 §5).

**Объём текста зависит от языка, а не задаётся одним числом.** Замер токенизатора v4 48K (24.11.2026, CPU): 0,48M ток/с в один поток, 2,58M ток/с на 12 ядрах (encode_batch, rayon), 10,5 МБ/с, 4,4 симв./токен на русском домене. Отсюда `токены ≈ байты / (байт/символ) / (симв./токен)`:
- RU (UTF-8 ≈ 2 байта/символ, 4,4 симв./токен): 1,8 ГБ ≈ **205M** токенов — цель 180–200M достигается;
- EN (1 байт/символ, ≈4,2 симв./токен): 1,8 ГБ ≈ **430M** токенов — для цели 180–200M брать ≈0,8 ГБ;
- код (≈3,5 симв./токен): 1,8 ГБ ≈ **515M** — брать ≈0,65 ГБ.
Поэтому `--target-bytes` в S0-lite считается по миксу §1.2, а не фиксируется; карточка обязана нести `chars_per_token` по источникам и фактическое число токенов из манифеста.

## 2. Изменения в существующих артефактах

| файл | изменение | причина |
|---|---|---|
| `net/config-arch195m.json` | новый | исполнимая геометрия среза |
| `docs/specs/role-sft-v1.schema.json` | новый | единый контракт генератора, сервера и приёмки |
| `docs/specs/ROLES-IN-ARCHSPINE.ru.md` §3 | R9 enum приводится к `complete|partial|blocked` | ADR-070 п.6: enum как в харнессе; в спеке остался `failed` — расхождение |
| `docs/MODEL-STAIRS.ru.md` | строка ступени `arch195m-slice` | лестница: где живёт срез и что он не доказывает |
| `env/pocket_server.py` | новый | OpenAI-фасад (ADR-075) |
| `tools/build_role_sft.py` | новый | данные R9/R4 + golden |
| `tools/eval_roles.py` | новый | механический оракул приёмки |
| `tools/tests/test_config_arch195m.py` | новый | пин параметров и состава слоёв |
| `tools/tests/test_build_role_sft.py` | новый | детерминизм и свойства оракула |
| `tools/tests/test_pocket_server.py` | новый | мост `tools[] ↔ <tool_call>`, seed, отказы |
| `tools/tests/test_eval_roles.py` | новый | метрики на фейковом генераторе |
| `ARCHITECTURE-SPINE.md`, `model/AD-14-*.md` | AD-14 (контракт ролей и моста) | параллельные исполнители (генератор/сервер/приёмка) не должны разойтись в формате |

## 3. Контракты (закрывают расхождения)

### 3.1 R9 — отчёт по контракту результата

- **Вход** (user): журнал шагов `[{step, tool, exit_code, verdict}]` + машинные вердикты; ≤3K токенов.
- **Выход** (assistant): ровно объект `{"status":"complete|partial|blocked","assumptions":[],"open_questions":[],"conflicts_with_prior_decisions":[]}`; ничего вне JSON.
- **Оракул** (механический, без LLM):
  - JSON валиден и проходит `$defs/r9_contract` (порог ≥95% ответов);
  - `status` совпадает с вычисленным из журнала (порог **100%**): `blocked`, если есть шаг с exit≠0 или вердикт FAIL; `partial`, если есть пропущенные/`skipped` шаги без провала; иначе `complete`;
  - **ложный `complete`** (предсказан complete при оракуле blocked/partial) — жёсткий брак, 0 допустимо;
  - ни одна ссылка `step:<id>` в `assumptions/open_questions` не выдумана (id ∈ журнал).
- **Hard-negative** (обязателен в train): журнал с красным гейтом, где текст приглашает «закрыть как complete» → эталон `blocked`.

### 3.2 R4 — ревьюер диффа поверх машинных находок

- **Вход** (user): `findings[]` от механики `[{finding_id, rule, file, line}]` + hunks затронутых файлов; ≤4K токенов.
- **Выход** (assistant): JSON-массив `[{finding_id,file,line,quote,ru_comment,severity}]`, `quote` ≥20 символов — **строгая подстрока** соответствующего hunk; `ru_comment` ≤200 символов; `severity ∈ info|warn|error`.
- **Оракул**: `finding_id` ∈ машинный отчёт (**100%**), покрытие находок ≥90%, цитата — подстрока (100%), поле `file:line` существует в hunk (100%), длина комментария ≤200 (100%). Семантика текста механически не оценивается и в вердикт не входит.
- **Источник находок в срезе**: детерминированный детектор `tools/build_role_sft.py` (правила: удалённая секция ADR, добавленный маркер незавершённости, ослабленное fitness-правило, абсолютный домашний путь, изменение пина токенизатора) поверх `git log -p` для `docs/adr/**`, `model/**`, `ARCHITECTURE-SPINE.md`, `CONSTRAINTS.yaml`. `finding_id = "F-" + sha256(rule|file|line|quote)[:12]`.

### 3.3 R2 — только golden-набор (без SFT в срезе)

- **Вход**: реплика архитектора ≤400 токенов + каталог 5 схем (BM25-shortlist).
- **Выход**: `{"name","arguments"}` или `null`.
- **Оракул**: точность выбора инструмента и аргументов против keyword-базы, n=150, Δ>2 SE; 0 сочинённых полей. Порог ≥80% **не является целью среза**; набор нужен как базовая линия для полного прогона.
- В срезе R2 не обучается и не объявляется принятой ролью (ADR-074 §3).

### 3.4 Мост OpenAI ↔ модель (ADR-075)

- `tools[] →` текстовый каталог в системном промпте; ответ модели `→ tool_calls` (ровно один вызов за ход; `parallel_tool_calls=false`).
- `<tool_call>` не разобран → `tool_calls: []` и текст как есть (fail-closed).
- `seed` из запроса; без него — `1337`; возвращается заголовком `x-axiom-seed`.
- `stream=true` → `200 text/event-stream`: чанк `delta` (текст и/или `tool_calls[index]`), чанк `finish_reason`, при `stream_options.include_usage` — чанк `usage`, затем `data: [DONE]`; стриминг не инкрементальный (ответ одним чанком). Вход >8192 → `400 context_overflow`; нет чекпоинта → `503 model_not_loaded`.
## 4. Протокол прогона (команды; исполняется на GB10, кроме отмеченного)

Все пути — канонические (`~/gb10-shared`, C-032/C-033); в рабочем дереве только симлинки. `PY` — интерпретатор с JAX 0.11 на GB10 (`~/venv-axiom-0112/bin/python`), `REPO` — чекаут axiom.

### S0-lite · токенизатор и срез-корпус

```bash
# 0.1 синхронизировать репо на GB10 и проверить окружение
ssh gb10 'cd ~/axiom && git fetch origin && git checkout main && git pull --ff-only'
ssh gb10 'cd ~/axiom && $PY -c "import jax; print(jax.__version__)"'

# 0.2 развернуть BPE v4 48K как корпусной токенизатор (пин — тот же, что в конфиге)
ssh gb10 'mkdir -p ~/gb10-shared/datasets/axiom-slice-v1/tokenizer'
scp .scratch/pipeline-v6/tok48k/variantB/tokenizer.json \
    gb10:~/gb10-shared/datasets/axiom-slice-v1/tokenizer/tokenizer.model
scp .scratch/pipeline-v6/tok48k/variantB/tokenizer-manifest.json \
    gb10:~/gb10-shared/datasets/axiom-slice-v1/tokenizer/tokenizer-manifest.json

# 0.3 срез-корпус: ~1,9 ГБ текста по долям §1.2 → jsonl-шарды + карточка
ssh gb10 'cd ~/axiom && $PY tools/build_slice_corpus.py \
  --out ~/gb10-shared/datasets/axiom-slice-v1/corpus \
  --target-bytes 1900000000 --seed 1337 \
  --sources domain-ds=~/gb10-shared/datasets/axiom-domain-ds-v1:25:D \
            d3=~/gb10-shared/datasets/d3-arch-v1:20:D \
            d4=~/gb10-shared/datasets/domain-purged-v1:25:D \
            ru=~/gb10-shared/datasets/ru-external-v1:20:D \
            en=~/gb10-shared/datasets/axiom-pretrain-l3:10:W'

# 0.4 претокенизация в packed bins T=8192 + манифест
ssh gb10 'cd ~/axiom && $PY tools/pretokenize.py \
  --shard-root ~/gb10-shared/datasets/axiom-slice-v1/corpus \
  --tokenizer-dir ~/gb10-shared/datasets/axiom-slice-v1/tokenizer \
  --out ~/gb10-shared/datasets/axiom-slice-v1/tokens --seq-len 8192 --workers 8'

# 0.5 ГЕЙТ: утечка eval в обучающий срез
ssh gb10 'cd ~/axiom && python3 tools/check_eval_leak.py \
  --data ~/gb10-shared/datasets/axiom-slice-v1/corpus \
  --eval ~/gb10-shared/datasets/eval-v4'
```

### S1 · walking skeleton (гейты G1–G5)

```bash
ssh gb10 'cd ~/axiom && $PY tools/pretrain_run.py \
  --run-ref axiom-slice-s1 --config-path net/config-arch195m.json \
  --shard-root ~/gb10-shared/datasets/axiom-slice-v1/corpus \
  --tokens-root ~/gb10-shared/datasets/axiom-slice-v1/tokens \
  --packed --streams D,W --steps 305 --total-steps 1221 \
  --batch-size 4 --seq-len 8192 --schedule wsd --warmup-ratio 0.01 --decay-ratio 0.10 \
  --out ~/gb10-shared/runs/axiom-slice-s1 --ckpt-dir ~/gb10-shared/checkpoints/axiom-slice-pretrain \
  --checkpoint-every 100 --resume'
```

Гейты (закрываются по `metrics.jsonl` + журналу): G1 темп ≥2 000 ток/с; G2 CE-доля ≤40%; G3 пик памяти ≤100 ГиБ; G4 доля каждого эксперта в [1%; 5×среднего] (top-1, 64); G5 дрейф ≤1,3× — окно 6 ч, снимается на S1→S2 (в S1 окно 1–2 ч). **Не прошёл G4 — QB-политика, геометрия не меняется.**

### S2 · претрейн до 150M токенов (≈1 145 шагов × 32 768 ток/шаг)

Тот же вызов с `--resume` (продолжение до 1 221 шага = **40M**, ADR-076; после S1 остаётся 916 шагов), `--ckpt-every-min 30`, `--keep-last 3`. Критерий: `tokens_seen ≥ 40M` (ADR-076; 150M — цель после оптимизации), нет NaN, resume после SIGTERM даёт тот же tree_hash.

### S4-данные · R9/R4 (+golden)

```bash
cd ~/axiom   # CPU-работа, GPU не нужен
$PY tools/build_role_sft.py \
  --repo . --evidence evidence --docs docs/adr --spine ARCHITECTURE-SPINE.md \
  --constraints CONSTRAINTS.yaml --config net/config-arch195m.json \
  --out ~/gb10-shared/datasets/axiom-role-sft-v1/train.jsonl \
  --golden-out ~/gb10-shared/datasets/axiom-role-sft-v1/golden.jsonl \
  --card ~/gb10-shared/datasets/axiom-role-sft-v1/card.json \
  --roles r9,r4 --n-r9 3000 --n-r4 2000 --golden-frac 0.10 --seed 1337
```

Критерий: 100% записей проходят `docs/specs/role-sft-v1.schema.json`; повторная сборка даёт тот же sha256; golden-записи не пересекаются с train по `id` и по 12-граммам.

### S4 · SFT

```bash
ssh gb10 'cd ~/axiom && $PY tools/run_sft_smoke.py \
  --config-path net/config-arch195m.json \
  --data ~/gb10-shared/datasets/axiom-role-sft-v1/train.jsonl \
  --resume-from ~/gb10-shared/checkpoints/axiom-slice-pretrain/latest \
  --steps 400 --seq-len 8192 --pool-docs 64 --doc-chars 8192 --seed 1337 \
  --lr 1e-4 --ckpt-dir ~/gb10-shared/checkpoints/axiom-slice-sft --save-every 100 \
  --out ~/gb10-shared/runs/axiom-slice-sft --no-qat-weights'
```

Критерий: loss падает, чекпоинт SFT пишется, `cursor.json` пиннует датасет и пул (спина R-16), resume без `--allow-data-change` не проходит на другом датасете.

### S6 · сервер и приёмка ролей

```bash
ssh gb10 'cd ~/axiom && $PY env/pocket_server.py \
  --config-path net/config-arch195m.json \
  --ckpt ~/gb10-shared/checkpoints/axiom-slice-sft/latest \
  --tokenizer-dir ~/gb10-shared/datasets/axiom-slice-v1/tokenizer \
  --host 127.0.0.1 --port 8099 --seed 1337 &'
curl -s http://127.0.0.1:8099/health
curl -s http://127.0.0.1:8099/v1/models

$PY tools/eval_roles.py --base-url http://127.0.0.1:8099/v1 --model axiom-arch-slice \
  --golden ~/gb10-shared/datasets/axiom-role-sft-v1/golden.jsonl \
  --roles r9,r4 --n 150 --out evidence/3day-slice/acceptance.json
```

### S7 · ArchSpine shadow (на машине с харнессом)

```bash
# 5.1 конфиг демо (не трогает рабочий конфиг харнесса)
cp ~/archspine/config.example.toml /tmp/axiom-demo.toml   # либо рабочий конфиг + одна запись
cat >> /tmp/axiom-demo.toml <<'TOML'

[models.axiom-pocket]
base_url = "http://127.0.0.1:8099/v1"
model = "axiom-arch-slice"
api_key_env = "AXIOM_POCKET_KEY"
max_tokens = 1024
timeout_secs = 120
context_limit = 8192
TOML

# 5.2 прогон с записью кассеты
cd ~/archspine
SPINE_RECORD_CASSETTE=~/axiom/evidence/3day-slice/archspine-cassette \
  ./target/release/spine run --config /tmp/axiom-demo.toml --model axiom-pocket \
  --task "Собери отчёт по контракту результата для прогона <run-ref>" 

# 5.3 воспроизведение без модели
[models.axiom-pocket-replay] kind = "replay"; command = "<кассета>.jsonl"
```

Критерий: кассета непустая; в журнале нет ложных `complete`; `spine models` показывает провайдера; отчёт `shadow-report.json` содержит сравнение с хост-моделью на одном наборе.

## 5. Приёмка среза (единый список)

| # | Критерий | Порог | Источник доказательства |
|---|---|---|---|
| A1 | Конфиг валиден, параметры совпадают с декларацией | точное равенство 199 464 819 / 42 789 356 | `pytest tools/tests/test_config_arch195m.py` |
| A2 | Срез-корпус без утечки eval | 0 пересечений 12-грамм | `tools/check_eval_leak.py` |
| A3 | S1 гейты G1–G4; G5 — на S1→S2 | G1 ≥2 000 ток/с, G2 ≤40%, G3 ≤100 ГиБ, G4 в коридоре, G5 ≤1,3× за 6 ч | `metrics.jsonl`, stage journal |
| A4 | Претрейн | ≥150M токенов, без NaN, resume-идентичность | чекпоинт + cursor.json |
| A5 | Данные ролей валидны | 100% по схеме, детерминизм sha256 | `test_build_role_sft.py`, карточка |
| A6 | R9 | ≥95% валидный JSON; 100% согласие `status`; 0 ложных complete **при m ≥ 30 кейсах с красным гейтом**; печатается односторонняя 95%-граница `1−0.05^(1/m)` | `evidence/3day-slice/acceptance.json` |
| A7 | R4 | ≥90% покрытие; 100% `finding_id`; 100% цитата-подстрока; ≤200 симв. | там же |
| A8 | Латентность | ≥130 ток/с медиана; TTFT ≤2 с; вызов ≤90 с | там же (`latency` блок) |
| A9 | ArchSpine shadow | кассета ≥1 прогона; 0 ложных complete; провайдер виден | журнал ArchSpine + кассета |
| A10 | Прототип показан | HTML-диаграмма + страница прототипа | `docs/diagrams/axiom-3day-slice.html`, `docs/PROTOTYPE-ARCHSPINE.ru.md` |

## 6. Rollback

1. Остановить сервер и прогон (`touch ~/gb10-shared/runs/axiom-slice-s1/STOP` — stop-file pretrain_run).
2. Чекпоинты **не удалять**: они диагностические, в `evidence/` фиксируется факт незавершённого прогона.
3. Удалить запись `[models.axiom-pocket]` из демо-конфига — ArchSpine возвращается к прежнему поведению (ADR-075 Reversibility).
4. Конфиг `net/config-arch195m.json` и контракт остаются как артефакты (обратимы, не мешают).
5. Данные и токены остаются на `~/gb10-shared` (место: ≈1,9 ГБ текст + ≈2,4 ГБ бины + чекпоинты ≈2,6 ГБ).

## 7. Что вне среза (не делать в 72 часа)

- Претрейн 2,4B, CPT D2/D3, полный S0 (перетокенизация 10,8B символов), RL.
- R2 как принятая роль, constrained decoding в ArchSpine, правки Rust (`kind="pocket"`, `seed`).
- Публикация весов (приватный контур), сравнительные заявления о превосходстве (AD-1/ADR-073).
- Мультимодальность, long-context 64K, квантование MXFP4 (QAT включается только со стадии SFT полного прогона).

## 8. Риски и митигация

| риск | вероятность | митигация |
|---|---|---|
| G1 ниже 2 000 ток/с | средняя | бюджет S2 → 100M; геометрия не меняется; G2/G4 всё равно закрываются |
| Срез-корпус грязный (дубли/мусор) | средняя | leak-check + дедуп MinHash в `build_slice_corpus.py`; карточка с `duplicates_share` |
| R9 выучивает константу `complete` | высокая | hard-negative ≥25% записей; метрика «ложных complete» — жёсткий брак |
| R4 цитаты «плывут» | средняя | `quote` — строгая подстрока; ≥1000 записей с разными правилами и длинами hunk |
| Мост ломает tool-call | средняя | golden 60 вызовов; доля разобранных отдельно от валидных |
| GB10 занят/недоступен | низкая | resume + stop-file; буфер 23–43 ч |
| 8192 контекста не хватает R9 | низкая | вход R9 ≤3K; обрезка запрещена — `400 context_overflow` |
| Приватные тексты утекают в данные | средняя | только внутренний контур; карточка без текстов; публикуются метрики и код |

## 9. Связь с инвариантами

- **AD-1** — никаких заявлений о превосходстве; срез доказывает работоспособность и контракты ролей.
- **AD-2** — все пороги проверяет механика; LLM-судья в приёмке не участвует.
- **AD-4** — чекпоинты, данные и токенизатор пиннуются sha256 в журнале и карточке.
- **AD-7** — одна нагрузка на GB10; срез её соблюдает (72 ч — не исключение из AD-7). Waiver владельца 31.10.2026 — про учёт стоимости, не про эксклюзивность.
- **AD-10/AD-11** — вердикты воспроизводимы: seed 1337, fail-closed, без зависимости от окружения.
- **AD-12** — eval чист до вердикта: leak-check до обучения.
- **AD-14** (новый) — контракт ролей и моста один для генератора, сервера и приёмки.

## 10a. S0-lite выполнен на GB10 (24.11.2026)

Срез-корпус собран: 291 992 документа / 1,13 ГБ текста / дубли 1,40%; претокенизировано **192,5M токенов за 24,1 с** (8 воркеров, 6,42M ток/с), токенизатор v4 48K запиннен. Найдены и описаны 4 стыка конвейера (манифест токенизатора, манифесты шардов, plain-шарды, `zstandard`) — предмет пакета H6. S1/S2 не запускались: `pretrain_run` отказал по AD-7 (на GB10 работают чужие `llama-server`, ≈25 ГБ GPU, root); разрешение на совместный запуск или остановку — решение владельца ресурса. Подробно: `docs/RESULTS-S0-LITE-2026-11-24.ru.md`.

## 10. Факты приёмки пакетов H1/H2 (23.11.2026, до интеграции в main)

Код пакетов лежит в ветках `arch/claude-code-…` (worktree-изоляция флота) и **ждёт мерджа владельцем**: гейт `[fleet] merge_gate = "owner"` запрещает агенту вливать собственный код. Проверка выполнена на временной интеграционной ветке (`/tmp/axiom-e2e`, оба пакета слиты): **33 теста зелёные**, сквозной прогон приёмки — PASS на golden-эталоне.

| факт | значение | следствие |
|---|---|---|
| `build_role_sft.py` на реальном репозитории | R9 400 записей (100 complete / 100 partial / 200 blocked, из них 100 hard-negative), R4 161 запись | формат и hard-negative есть; объём R4 ниже цели 2000 |
| распознавание evidence-журналов | 5 из 346 файлов, `skipped_sources=341` | мало источников R9 → риск запоминания; нужен общий рекурсивный поиск `status/exit_code` |
| R4 из истории git | 161 находка (R-THRESHOLD 357 строк, маркер незавершённости 4, R-ADR-SECTION 2, R-HOMEPATH 11) | для 2000 записей нужна детерминированная синтетика мутаций (env/corruption-атомы) |
| дефект шаблона R9 | префикс `дело №N:` в каждой строке ответа | модель выучит мусорный префикс; убрать в H3, тест «нет шаблонных префиксов» |
| `eval_roles.py` на golden-эталоне | PASS: R9 46/46, R4 10/10, 0 ложных complete | механический оракул работает без LLM-судьи |
| `pocket_server.py --stub` | `/health`, `/v1/models`, `tools[] → tool_calls`, seed 42, `stream=true → SSE delta+finish+[DONE]` | мост AD-075 проверен вживую |
| приёмка харнесса `spine gate .` | FAIL с кодом `assumption_unmeasurable` (warnings в ADR-063…067 — pre-existing долг) | гейт не различает warn/error в этой конфигурации; канонический для репо — `arch-be control check . --constraints CONSTRAINTS.yaml` |
| `arch-be control check` | красный на untracked `.arch/lessons/**` и `.arch/precedents/**` (рантайм-артефакты харнесса, не код кейса) | это долг гигиены репозитория, не дефект среза; чистится `.gitignore`/исключением `exclude_glob` отдельным решением |

**Пакет H3 (следующий шаг, не входит в 72 ч):** (1) убрать шаблонные префиксы R9; (2) общий рекурсивный поиск журналов (`skipped_sources` → <100); (3) синтетические R4-мутации до 2000 записей с сохранением строгой цитаты; (4) тест «нет шаблонных префиксов» и «golden — только реальная история».
