# Семантический разбор ошибок v6 — 48 fresh source-disjoint задач (2026-12-21)

Источник: `reports/wow-v6-fresh-eval-20261221.json`, свежий A/B на **DGX Spark / CUDA**,
по 48/48 реальных генераций у candidate и baseline. Протокол v6:
`reports/wow-v6-fresh-eval-20261221/protocol.py`; gold 48/48.

Это разбор ответов моделей, не переоценка gold и не production-метрика.

## 1. Раздельные уровни

| Уровень | Candidate soup3 | Baseline ax199-hard1 |
|---|---:|---:|
| `json_parseable` | 37/48 = **77,08 %** | 42/48 = **87,50 %** |
| `schema_valid` | 35/48 = **72,92 %** | 41/48 = **85,42 %** |
| `semantic_l1` | 1/48 = **2,08 %** | 1/48 = **2,08 %** |
| `executed_l2` | **NOT_MEASURED** (48) | **NOT_MEASURED** (48) |

Paired semantic: `both_pass=1`, `both_fail=47`, `candidate_only_pass=0`,
`baseline_only_pass=0`.

Единственный pass у обеих моделей — `offer41/route/unsupported-firewall-mutation`:
candidate `null`, baseline think + `null`, `checks={"abstain": true}`. Это
корректный отказ, а не substantive route/finding/contract.

## 2. По типам задач

| Тип | Модель | json_parseable | schema_valid | semantic_l1 | cap_hits |
|---|---|---:|---:|---:|---:|
| route | candidate | 16/16 | 16/16 | **1/16 = 6,25 %** | 0 |
| route | baseline | 16/16 | 16/16 | **1/16 = 6,25 %** | 0 |
| findings | candidate | 6/16 = 37,50 % | 5/16 = 31,25 % | **0/16** | 7 |
| findings | baseline | 11/16 = 68,75 % | 11/16 = 68,75 % | **0/16** | 5 |
| contracts | candidate | 15/16 = 93,75 % | 14/16 = 87,50 % | **0/16** | 1 |
| contracts | baseline | 15/16 = 93,75 % | 14/16 = 87,50 % | **0/16** | 1 |

Главный вывод: **форма намного сильнее семантики**. Даже там, где schema почти
полна (contracts 87,50 %), semantic verify — 0/16.

## 3. Категории ошибок и raw-примеры

### 3.1. Route: схема идеальна, семантика — только abstain

У обеих моделей route json/schema = 16/16, но pass только
`unsupported-firewall-mutation`. Это означает: модели умеют оформить маршрут или
`null`, но не выбирают правильный инструмент/аргументы для остальных 15 задач.

Пример pass:

```text
candidate: null
baseline: <think>…Отказываюсь: null.</think>
null
```

Приоритет: contrastive routing available/unavailable, allowlist инструментов и
аргументов, проверка `path` и обязательных параметров (`constraints`, `active_only`).

### 3.2. Findings: schema degrades and evidence misalignment

Candidate `offer41/findings/wildcard-bureau-chart-dependency.verify.json`:

- `json_parseable=true`;
- `schema_valid=false`;
- ошибки: `missing keys ['finding_id', 'severity']`,
  `finding_id: expected F-<12 lowercase hex>`,
  `severity: expected info|warn|error`.

Raw candidate:

```json
[{"file":"ARCHITECTURE-SPINE.md","line":7,
  "quote":"## AD-4555555555555a7da4a423","ru_comment":"lint: duplicate_id"}]
```

Baseline raw лучше по форме:

```json
[{"file":"ARCHITECTURE-SPINE.md","line":7,
  "quote":"## AD-bureau-adapter","severity":"error",
  "finding_id":"F-fdd3f1733216","ru_comment":"lint: duplicate_id"}]
```

Но semantic всё равно `false`. Отдельно: cap-hit у candidate 7/16, baseline 5/16.
Часть findings обрывается в repetition loops до 320 токенов.

Приоритет: schema_valid отдельно от semantic; allowlist ID из входа;
quote-at-declared-line; fail-closed при missing finding_id/severity;
cap-hit как отдельная категория, не подмена semantic fail.

### 3.3. Contracts: валидный JSON, шаблонные ID и неверный статус

Пример candidate `offer41/contracts/analytics-retention-conflict.raw.txt`:
`json_parseable=false`, repetition loop, внутри — шаблонный `AS-1`,
обрыв JSON и повторяющиеся think-блоки.

Другие contracts часто `schema_valid=true`, но `semantic_l1=false`: модель
подставляет `AS-1/AS-2` вместо ID из входа, теряет open questions или выбирает
неверный status. Это семантическая ошибка, а не проблема формата JSON.

Приоритет: allowlist `AS/Q/ADR` только из входных секций, отдельные проверки
`status`, `open_questions`, `assumptions`, `conflicts_with_prior_decisions`.
Constrained decoding сам по себе недостаточен.

### 3.4. Parser, cap и executed L2

- Единый `split_think_final` корректно обрабатывает закрытый think + `null`.
- Незакрытый think / truncation — fail-closed (`json_parseable=false`).
- `executed_l2 = NOT_MEASURED` для всех 48 задач: реального MCP не было,
  `mcp=None`. Нельзя выдавать L1 за end-to-end execution.
- Cap-hit: candidate 8, baseline 6 — отдельная категория, не «семантически
  почти правильно».

## 4. Root causes

1. **Шаблонный prior сильнее привязки к наблюдению**: `AS-1/AS-2`, generic
   findings, generic route names.
2. **Evidence fields генерируются независимо**: file/line/quote/severity/id
   не сверяются между собой.
3. **Over-generalized abstain**: null встречается там, где инструмент доступен.
4. **Нет fail-stop после malformed evidence**: модель продолжает generate до cap.
5. **Think/final mismatch**: правильное рассуждение может не попасть в final.

## 5. Приоритетные исправления

### P0 — протокол и данные

- Сохранять раздельные `json_parseable`, `schema_valid`, semantic L1 и
  executed L2; не усреднять в один процент.
- Добавить executed L2 только при реальном MCP; иначе явно `NOT_MEASURED`.
- Cluster-disjoint + semantic audit, а не только exact overlap.
- Пересобирать dataset builder с line = фактическое начало quote (уже сделано).

### P1 — модель и декодирование

- Allowlist ID из входа для contracts и запрет template ID.
- Findings: `finding_id`/`severity` required, quote-at-declared-line,
  EOS/repetition regressions, stop после malformed evidence.
- Contrastive routing available/unavailable и allowlist аргументов.
- Единый think/final parser во всех eval-путях.

### P2 — следующий эксперимент

- Увеличить независимый набор и cluster statistics; n=48 — smoke milestone.
- Matched component ablations (Recall/AttnRes/nGPT) и frozen router на новых
  источниках.
- Serving TTFT/p50/p99, concurrency и $/accepted task — отдельно от semantic L1.

## 6. Вывод

Свежий A/B показал не улучшение, а точную карту разрыва:
**candidate route 6,25 %, findings 0 %, contracts 0 % semantic L1; baseline —
те же 6,25 % / 0 % / 0 %**. Сильная сторона пакета — воспроизводимый
протокол, который различает форму, схему и семантику и честно фиксирует
`NOT_MEASURED` для executed L2.
