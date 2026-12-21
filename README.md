# jev-slm — фабрика моделей-компонентов и решающих моделей

Локальный репозиторий для производства **двух классов моделей** и их контрактов:

| Класс | Что это | Бюджет | Назначение |
| --- | --- | --- | --- |
| **CMP** — компонентная модель | decoder-only LLM (LLM-архитектура, GQA + SwiGLU + RoPE) | 200–500M | специализированный генеративный компонент: извлечение, нормализация, маршрутизация текста, сжатие досье в структуру |
| **DEC** — решающая модель | та же архитектурная база + дискриминативные головы `choice` / `score` / `noul` | 200–500M | типизированное решение по досье: вероятность по кандидатам + уверенность + канал «не решаю» |

Решающая модель (DEC) предоставляется **тремя поверхностями одного контракта** и потому совместима с тремя внешними ориентирами:

1. **Jev-класс / System One** (TypeSafe AI, дискриминативный «System One»): `POST /v1/systemone` — `state` + `questions{choice,score,noul}` → `probabilities` / `confidence` / `noul`. Наш DEC — именно носитель этого класса (вендорский API вне контура).
2. **Google-стиль resource-oriented decision API** (Google API Design Guide / AIP: ресурс `decisions/{id}`, `google.rpc.Status`, идемпотентность, etag, `field_mask`): `POST /v1/projects/{p}/decisions` + `GET /v1/projects/{p}/decisions/{id}`.
3. **OpenAI-совместимый API**: `/v1/models`, `/v1/chat/completions` (в т.ч. `response_format: json_schema`, `tools`, `usage`), `/v1/responses` — для существующих клиентов и стандартных SDK.

Инвариант, который держит всю конструкцию: **модель предлагает — политика решает** (ADR-004). Модель не является авторитетом; детерминированный guard выполняет hard-правила до и после модели, а «не решаю» (`noul`/`abstain`) — штатный класс ответа, а не ошибка.

## Статус

- Маршрут: **Critical** (`significance_score` = 6: `new_component`, `new_datastore`, `cross_domain_integration`, `api_contract_change`, `significant_nfr`, `financial_impact`).
- Репозиторий содержит **решение до кода**: спеки, ADR, спайн-инварианты, конфиги, JSON-схемы, fitness-правила. Исполняемый код пишет кодовый харнесс по пакету `.arch-handoff/TASK.md` (walking skeleton).
- Человеческое решение A3: пакет выбора (choice / rationale / constraints / rejected / expiry) — в §«Гейты» ниже.

## Актуальное состояние (2026-12-21)

Подробная сводка: [`docs/STATUS-2026-12-21.ru.md`](docs/STATUS-2026-12-21.ru.md).

- **Модель:** 199M research-контур — гибрид **KDA + MLA + AttnRes** с
  looped-развёрткой `2+4+2` (4 общих core-слоя из 8). Встроен в
  **правила + машинный verifier**: модель предлагает, политика и verifier
  решают.
- **Historical SFT:** `deep1665-soup3-1463-tokDS` — **129/131 = 98,47 %**
  exact после снятия think-блока против внутреннего baseline `ax199-hard1-s1337`
  **101/131 = 77,10 %**; raw exact 114/131 против 92/131; база до SFT 0/131
  ([`reports/wow-role-eval-20261221.json`](reports/wow-role-eval-20261221.json)).
- **Rule + model cascade:** model-only **0,9542** → hybrid v2 **0,9873**,
  paired Δ +3,3 п.п. (95 % CI [+1,5; +5,1]), модель вызывается в 51/131 задаче
  ([`training/results/hybrid_router_v2_soup3_3seed.md`](training/results/hybrid_router_v2_soup3_3seed.md)).
- **Fresh source-disjoint v6 (48 задач):** json_parseable 37/48, schema_valid
  35/48, **semantic L1 1/48** (единственный pass — abstain), executed L2
  NOT_MEASURED ([`reports/wow-v6-fresh-eval-20261221.json`](reports/wow-v6-fresh-eval-20261221.json)).
- **Fresh v7 elastic depth k=1→2→4 (looped step-00001910):** 0/48 по всем
  уровням у обеих конфигураций при 3,00× токенов и 4,01× wall time —
  честный negative control ([`reports/wow-v7-research-cascade-20261221.json`](reports/wow-v7-research-cascade-20261221.json)).
- **Looping k>1 не улучшает качество:** на step1880 k=2 ΔCE −0,01419 (CI
  включает 0), k=4 +0,07120 (хуже); цена — 1,51×/2,50× warm time
  ([`reports/wow-ab-architecture-20261221.json`](reports/wow-ab-architecture-20261221.json)).
- **Воспроизводимость:** 9/9 артефактов по SHA-256, validator strong-examples
  6/6 PASS дважды, negative controls rc=1
  ([`reports/wow-v4-repro-hardening.json`](reports/wow-v4-repro-hardening.json)).
- **Frontier-исследование (GLM-5.4, Kimi):** `reports/frontier-glm54-research.md`,
  `reports/frontier-kimi-research.md`, `reports/frontier-architecture-review.md`.
  Adoption HOLD: нужна отдельная k=2 gated-update абляция с k=1 parity.

## Карта репозитория

```
ARCHITECTURE-SPINE.md        инварианты AD-1…AD-9 (что связывает, что предотвращает, чем проверяется)
CONSTRAINTS.yaml             fitness-функции артефактов (прогон: fitness_check)
docs/adr/ADR-001…005         принятые решения с альтернативами и отрицательными последствиями
docs/spec/component-model.md параметрическое семейство CMP: гиперпараметры, бюджет, критерии приёмки
docs/spec/decision-model.md  DEC: скоринг-ядро, протоколы трёх поверхностей, калибровка, аудит
docs/spec/nfr.md             измеримые NFR и метод их измерения на целевом железе
docs/spec/gigacode-integration.md  интеграция в GigaCode (форк QwenCode): сценарии A/B, матрица тестов, перенос на 2× DGX Spark
integrations/gigacode/       фрагменты настроек: OpenAI-провайдер (конформный стенд) и MCP-сервер (целевой путь)
specs/mcp/*.tool.json        контракты инструментов: decide_next_step (профиль advice) + 4 архитектурных
specs/mcp/provenance.schema.json  обязательный блок метаданных ответа (что ответило и чем проверено)
docs/spec/arch-specialist-tools.md  сервер arch-specialist: 4 узких инструмента, валидаторы, угрозы, пакет согласования
integrations/gigacode/skill/  skill «Архитектурный специалист» (SKILL.md + allowedTools)
deploy/arch-specialist.container.yaml  требования к контейнеру: сеть none, non-root, стартовые проверки
configs/model/*.yaml         конфиги моделей с аналитическим бюджетом параметров (expected_params)
configs/train/*.yaml         конфиги обучения (единственный вход обучения — конфиг, а не код)
specs/*.schema.json          JSON-схемы: systemone, конверт решения, ресурс решения
evals/                       формат золотого набора и OOD-набора, правила приёмки качества
data/README.md               схема данных и манифестов (данные и веса в git не попадают — AD-7)
packages/                    контур поставки (PyTorch, один uv-workspace): slm, jev, mcp-server, data, eval
research/jev-jax/            исследовательский трек Axiom/JAX: свой lock, вне workspace, в поставку не входит
docs/spec/monorepo-layout.md карта пакетов, границы импортов, порядок появления кода
.arch-handoff/TASK.md        пакет кодовому харнессу: walking skeleton
```

## Железо и почему именно 200–500M

Целевой стенд: **RTX 4080 SUPER 16 GB, 12 CPU, 46 GB RAM** (`nvidia-smi`, `free`).

| Бюджет | Вес fp16 | Adam-w + master fp32 | KV-кэш на 1 токен (fp32-эквивалент в fp16) | Профиль |
| --- | --- | --- | --- | --- |
| 200–250M | 0,46–0,50 GB | ≈ 3,7 GB | 16 KB/токен (8k ctx ≈ 128 MB) | полный fine-tune на одной карте, батч ≥ 8 |
| 400–500M | 0,98–1,0 GB | ≈ 7,9 GB | 30 KB/токен (8k ctx ≈ 240 MB) | полный fine-tune с gradient checkpointing |
| 30M (skeleton) | 0,06 GB | ≈ 0,5 GB | — | прогон пайплайна за минуты |

Нижняя граница 200M задана эмпирикой Jev-класса (открытые носители 322M/421M в проекте `experiments/qwen-code-jev-gate`), верхняя 500M — потолком бюджета: выше начинается конкуренция с готовыми открытыми базами и теряется смысл собственного носителя. Инвариант AD-1 держит бюджет механически (±2 %), чтобы «ещё один слой» не проходил незаметно.

## Гейты (AI-DLC, маршрут Critical)

| Гейт | Что проверяется | Кто/чем | Критерий прохождения |
| --- | --- | --- | --- |
| **A0** | фактура: лицензии и размеры базовых чекпойнтов, версии стека, поведение guided decoding | архитектор + `web_fetch` по первоисточнику | все `[ТРЕБУЕТ ПРОВЕРКИ]` в спеках закрыты или сняты из области |
| **A1** | guided discovery: применимость банковских пресетов/анкеты к решению | ADF-прогон, `banking/adf` | ответы зафиксированы, mandatory-блоки не сняты |
| **A2** | readiness пакета: спека ↔ ADR ↔ спайн ↔ fitness согласованы | `fitness_check`, `architect_review` | PASS или CONCERNS с явными оговорками |
| **A3** | человеческое решение по Critical-выбору (класс DEC-ядра, контракт, инициализация) | человек | выбор зафиксирован в ADR статусом Accepted |
| **A4** | conformance evidence: walking skeleton + замеры NFR на целевом железе | `harness_run` → `evidence_pack` | параметр-бюджет ±2 %, схема-валидность ≥ 99,9 %, guard-нарушений 0 |
| **A5** | post-deploy drift: калибровка и согласие решений на живом срезе | повтор прогона `evals/` | ECE ≤ 0,05, дрейф согласия ≤ 2 п.п. |

## Пакет решения для A3 (человеку)

- **choice**: DEC как дискриминативное скоринг-ядро на общей LLM-базе + три поверхности API; модель предлагает — политика решает; «не решаю» — штатный класс.
- **rationale**: даёт вероятности и калибровку (то, чего нет у генеративного пути), один forward-пас вместо генерации (латентность), и сохраняет тип-безопасный контракт с аудитом. Reuse эмпирики `qwen-code-jev-gate` (block-only, пороги только после reliability curve).
- **constraints**: бюджет 200–500M (±2 %), CPU/GPU-латентность цели в `docs/spec/nfr.md`, никакого вендорского периметра, данные и веса вне git.
- **rejected**: (1) генеративный JSON-декодер как единственный путь решения — нет калиброванных вероятностей; (2) чистый классификатор без LLM-базы — теряет перенос на новые `decision_type`; (3) вендорский Jev API — закрытые веса, внешний периметр.
- **expiry**: 2026-12-31 либо при первом расхождении с NFR на A4.

## Допущения (приняты в рамках нормы «Автомат», названы, обратимы)

- **A-1**: «Jev» = Jev / System One (TypeSafe AI), класс дискриминативных решающих моделей; протокол берём формой (`state` + `questions`), вендорский API — вне контура. Основание: `experiments/qwen-code-jev-gate/README.md:3,96,130`, `docs/specs/jev-gate-spec.md:1-70`.
- **A-2**: «Google Decision API» = resource-oriented decision API в стиле Google API Design Guide/AIP (ресурс, `google.rpc.Status`, идемпотентность, etag). Точный продукт не подтверждён — **[ТРЕБУЕТ ПРОВЕРКИ на A0]**; маппинг изолирован адаптером `serving/adapters/google/`.
- **A-3**: «модель принятия решений» — про типизированное решение по досье с аудитом, а не про чат; поэтому основной путь — скоринг, а не генерация.
- **A-4**: имя каталога `jev-slm` — рабочее, переименование не влияет на артефакты.

## Открытые вопросы (с владельцем)

| # | Вопрос | Владелец | Закрывается |
| --- | --- | --- | --- |
| 1 | Конкретный ориентир A-2 (продукт или стиль гайда) | владелец продукта | A0 |
| 2 | Домены первых `decision_type` и наличие золотого набора | владелец домена | A1 |
| 3 | Лицензионная база для continue-pretrain (ADR-002) | архитектор | A0 |
| 4 | Требуется ли генеративный rationale в v1 | владелец продукта | A3 |

## Как читать и как проверять

```bash
# fitness-инварианты артефактов (без исполнения команд)
fitness_check  path=jev-slm no_exec=true
# общий вердикт контура
architect_review path=jev-slm
```

Правки правил и спайна — только дельтой архитектора: ослабление `CONSTRAINTS.yaml` и инвариантов не делегируется кодовому харнессу.
