# ADR-021. Гибрид-роутер АрхСпайна в проде: инструмент route_request — правила по умолчанию, модель за флагом, выбор только в закрытом каталоге

- Date: 2026-12-16
- Status: Accepted (2026-12-17, решение владельца — подписано после трёхсидового гейта D7; правка факта базы — Поправка 6)
- Модель-автор: claude (solution-архитектор, режим design; маршрут Standard)
- Жизненный цикл: трёхсидовый гейт D7 пройден 17.12 (Поправка 3), ADR принят владельцем 17.12; пересмотр — 2026-12-23 (сроки AS-4/AS-5/AS-6, открытый разрыв NFR-Q2) и при любой смене модели, промпта или контракта (перекалибровка по ADR-008).

## Context

В АрхСпайне запрос пользователя должен превращаться в вызов инструмента закрытого каталога (`evals/archspine-sim/v1/harness/grammar-mcp-0.8.31.json`) либо в отказ. Сегодня это делает агент внешней модели. Измерения 16.12 (ADR-020, Поправка 1): детерминированные правила без ML (`training/rules_baseline.py`) идеально работают на буквальных шаблонах (1,000) и полностью решают бенч 67 задач, но слепы к парафразам и дистракторам (0,000 на трудном срезе n = 33); собственная модель 199M (SFT TUNE-5c/TUNE-6, JAX, CPU) — наоборот (0,985 на трудном срезе), но вредит на шаблонах (вред 17 задач из 131 при model-only). Гибрид v1 «правило дало null → спросить модель» даёт +23,7 п.п. [16,0; 31,7] над правилами при вреде 1,5, но двусмысленно читает `null`: верный отказ (abstain) и «нет совпадения» неразличимы, неверный ненулевой ответ правил (traj-step) не уходит модели.

Ограничения: харнесс — MCP-first (ADR-007: «модель предлагает — политика решает», режим `embedded` для модели ≤ 500M без сети); решение-инструменты обязаны иметь readout, канал noul и калибровку (ADR-008); инструмент без побочных эффектов и возвращает только валидированный артефакт или FAIL (AD-11, AD-12). Код модели — внешний репозиторий `/home/roman/axiom`, `net/` на коммите `c4e5cad8` (дерево `net/` чистое). Вывод модели идёт на CPU (JAX без CUDA в рабочем окружении), артефакт — `training/runs/ax199-abstain-s1337-t6.pkl` (carve-out 0,908). Финальная цепочка ckpt1658 (ADR-019 Am.57) даст 3 сида рецепта и 3 контроля.

## Decision

- **D1. Новый инструмент `route_request`** (MCP, `family: decision`, `semantics: advisory`, без сети и записи, stateless) в `specs/mcp/route_request.tool.json`. Вход: `{observation, history?, catalog_version}`. Выход: `{status: ok|abstain|unavailable, source: rules|model, match_type: explicit|prohibited|inferred|no_match, tool: {name, arguments}|null, abstain_reason?, probabilities, confidence, margin, noul_probability, calibration_id, thresholds_used{θ, θ_noul, source}, provenance{policy_version, model_sha256?, axiom_commit?, latency_ms, mode}}`. Схема — как у `decide_next_step.tool.json` и `provenance.schema.json`; `escalate` считает код.
- **D2. Тип совпадения правил — без меток, из веток самого правила.** `prohibited` — действие запрещено (ветка WRITE-запретов); `explicit` — в наблюдении явно назван ровно один инструмент каталога; `inferred` — инструмент выбран по ключевым словам или истории без явного имени; `no_match` — ничего не сработало. Правила r4_findings и r9_contract остаются правилами (на них модель не нужна: 16/16 и 15/15).
- **D3. Политика v2:** `prohibited` → отказ, модель **не вызывается**; `explicit`, r4, r9 → правила; `inferred`, `no_match` → модель. Ответ модели валидируется против закрытого каталога: неизвестный инструмент, невалидный JSON, пустой вывод → `abstain` (никогда не «исполнить как есть»). Абстейн модели и правила различимы в ответе (`abstain_reason`).
- **D4. Флаг режима `router.mode = rules | hybrid`, по умолчанию `rules`.** `hybrid` включается только после трёхсидового гейта (D7). Откат — переключение флага, без передеплоя; путь правил всегда остаётся прямой локальной проверкой (MCP не обязателен). Путь отката проверяется тестом `test_rollback_flag_restores_rules` и репетицией на стенде до включения `hybrid`.
- **D5. Модель — `readout: logprob`** (bootstrap по ADR-008): логиты первого токена ответа по префиксам «вызов инструмента» и «отказ» → `noul_probability`; по короткому списку кандидатов (кандидаты правил + генерация модели) → `confidence` и `margin`. `threshold_source: pending_calibration` до кривой надёжности на отдельном срезе (расширенный abstain, ADR-020/D4).
- **D6. Артефакт модели вне git** (AD-7): путь и sha256 — в конфиге роутера; модель грузится лениво; таймаут пути модели → `status: unavailable`, правила продолжают работать. Бюджет латентности: правила ≤ 50 мс, модель p95 ≤ 3 с (CPU). Код модели пинится: `axiom_commit = c4e5cad8`.
- **D7. Условие включения `hybrid` в прод-конфиге (предрегистрация):** на 3 сидах рецепта ckpt1658 (фактическая база SFT — чекпойнт `step-00001665`, Поправка 6) — на каждом срезе не хуже max(rules, model) в пределах 95 % CI парного bootstrap; вред ≤ 2 задач на 131; abstain ≥ 0,80 на ≥ 30 задачах; трудный срез ≥ +5 п.п. над правилами на ≥ 30 задачах; CI разности без нуля. До выполнения флаг остаётся `rules`.
- **D8. Наблюдаемость:** каждая маршрутизация пишет в локальный журнал `{ts, mode, match_type, source, status, tool, latency_ms, policy_version, model_sha256}` без текста запроса (хранится его sha256) — для кривой надёжности и аудита; доля ответов модели и отказов — в отчёте метрик.

**Поправка к D6 (2026-12-16 08:10 UTC, по итогам прогона тестов).** Адаптер модели требует JAX/ml_dtypes и работает только в окружении `venv-axiom-0112cpu-py312`; MCP-сервер живёт в системном python. Поэтому модель в проде — **отдельный локальный сервис** (axiom venv, HTTP на 127.0.0.1), к которому MCP-сторона обращается только при `mode = hybrid`; путь правил остаётся in-process. До появления HTTP-транспорта в пакете `mode = hybrid` на стороне MCP даёт `status: unavailable` (fail-safe). Бюджеты разведены: in-process правила ≤ 50 мс (`rules_max_ms`), холодный старт CLI-процесса ≤ 200 мс (`cli_cold_start_max_ms`); замер латентности модели выполняется в ненагруженное окно (`scripts/router_latency.py`).

**Поправка 2 (2026-12-16, итоги D7 и реализации транспорта).** Трёхсидовый гейт D7 на ckpt1658 выполнен: `training/results/router_gate_3seed.json` → **`passed = 0`**.
- Скоринг: `training/results/hybrid_router_v2_final3seed.json` (3 сида s1337/s2027/s31337; 4000 bootstrap, seed 1337); срез `abstain` = 35 задач (carve-out plain+hard 18 + расширенный `abstain_eval_ext` 17), `overall` = carve-out 131.
- Пройдено: overall hybrid **0.9822** (rules 0.6336, model 0.8321), вред **0**, трудный срез +92.9 п.п. [84.8; 99.0], `v2_acceptance` met=true (14/14 срезов), 3 сида, `abstain_ext_n>=17`.
- Провалено: `abstain` (35) hybrid **0.6667** < 0.80; `abstain_ext` (17) hybrid **0.3137** < 0.80. Причина: модель на расширенном abstain (missing_data/out_of_catalog/contradictory) почти не отказывается — по сидам 3/17, 0/17, 2/17; правила дают 5/17 `abstain` и 2/17 `no_match`; hybrid v2 отправляет 12/17 к модели. **Следствие: `configs/router.yaml` остаётся `router.mode: rules`; hybrid в прод не включается** до нового гейта на новой модели/данных.
- Гейт усилен, не ослаблен: `router_gate_3seed.py` теперь требует наличия расширенного `abstain_ext` (n≥17) и `abstain` n≥30, а также accuracy ≥0.80 на обоих.
- Транспорт реализован: `python -m archspine_router.model_server` (loopback 127.0.0.1:8793, `GET /health`, `POST /generate`, `--preload` с прогревом, однопоточный JAX, таймаут 504, ошибка 503, sha256+git-пин Axiom при загрузке) и `HttpModelClient` (stdlib) в `model.transport: http`; MCP-сервер профиля `router` стартует без `--stub-model/--model-artifact` (собственный `RouterBackend` для provenance). `configs/router.yaml` пинит `training/runs/ax199-final-s1337.pkl` sha256 `ba6f1114…`, `axiom_commit c4e5cad8`, `max_new_tokens: 128` (в eval ckpt1658 до 80 токенов), `timeout_ms: 3000`.
- Исправлены два дефекта прод-пути: (1) MCP-путь передаёт модели канонический r2-промпт (закрытый каталог + формат + история + наблюдение), а не «голое» наблюдение; (2) readout `confidence`/`margin` считается по логитам имени инструмента после teacher-forced префикса `{"name":"` (первый токен различает только вызов/отказ).
- Калибровка (отдельный dev-срез, n=39, `training/results/router_calibration.json`, `calibration_id ax199-final-s1337-calib-v1-ba6f1114`): θ=0.5, θ_noul=0.5; `noul` ECE **0.0522**, `confidence` ECE **0.0510** (цель NFR-Q2 ≤0.05 немного не достигнута, зафиксировано без подгонки); политика читает пороги из артефакта только при совпадении `model.sha256`.
- Латентность: целевой стенд RTX 4080, реальный артефакт, HTTP-сервис, `scripts/router_latency.py` (24 промпта, loadavg 12.8): правила p95 **5.638 мс** (≤50), модель p50 **640.4 мс**, p95 **716.5 мс** (≤3000), статусы ok=20/abstain=4/unavailable=0 (`training/results/router_latency.json`). Калибровочный срез n=39 на том же стенде: p50 731.9 мс, p95 1352.5 мс. GB10 (тот же артефакт, HTTP): `router_latency_gb10.json` — правила p95 2.743 мс, модель p50 967.9 / p95 **1018.2** мс; калибровка p50 952.0 / p95 1009.3 мс. Бюджет AS-4 p95 ≤ 3000 мс на GPU-профиле выполняется. Локальный CPU-профиль (пошаговый декод memory-bound ~0.4–0.5 с/токен) ~88 с/запрос — бюджет 3 с на CPU **не выполняется**; AS-4 в части CPU считается **не подтверждённым**, прод-профиль — GPU (RTX 4080).

**Поправка 3 (2026-12-17, закрытие abstain-блокера и включение hybrid).** Трёхсидовый гейт D7 на новой модели/данных выполнен: `training/results/router_gate_3seed.json` → **`passed = 1`**.
- Сиды: `ax199-hard1-s1337`, `ax199-extfix4-s2027`, `ax199-hard1-s31337` (все — цепочки SFT от ckpt1658 с расширенными abstain-данными и hard-replay); скоринг `training/results/hybrid_router_v2_final3seed.json` (4000 bootstrap, seed 1337; старый провальный прогон сохранён в `*_ckpt1658_failed.*`).
- Пройдено: `abstain` (35) hybrid **0.9238** ≥0.80; `abstain_ext` (17) **0.8431** ≥0.80; `overall` 131 hybrid **0.9771** [0.9542; 0.9924] (rules 0.6336, model 0.8193), вред **0.667** ≤2, трудный срез +**93.94** п.п. [86.87; 98.99], `v2_acceptance` met=true (14/14 срезов), 3 сида. Срез `abstain` = carve-out plain+hard 18 + eval_ext 17; overall = carve-out 131.
- Данные: `abstain_ext_train` (228 строк, 60×3 null + 48 контрастных вызовов), `abstain_ext_train_v2` (972 строки, 300×3 null + 72 контрастных), hard replay (822 строки = 234 трудных null ×3 + 120 контрастных), все с near-dup guard <0.80 против eval_ext/carveout; сырые eval-промпты не добавлялись.
- Артефакт прод-модели: `training/runs/ax199-hard1-s1337.pkl` sha256 `f600bbb5afde01c89556a6d60903941d74e05b64b1a2660f288bc8128d895a86`, Axiom `c4e5cad8`, манифест рядом; `configs/router.yaml`: **`router.mode: hybrid`**, `model.transport: http`, loopback `127.0.0.1:8793`; откат флагом `router.mode: rules` сохранён и проверен тестом; `prohibited` модель не вызывает.
- Калибровка нового артефакта: `calibration_id ax199-hard1-s1337-calib-v1-f600bbb5`, dev n=39: accuracy 0.8974, abstain precision 1.0 / recall 0.4286, ECE `noul` **0.1046**, `confidence` **0.0949**, θ=0.75, θ_noul=0.25; holdout n=47: accuracy 0.8723, abstain precision 0.75 / recall 0.60, ECE `noul` **0.1042**, `confidence` **0.1144** (`training/results/router_calibration*.json/md`). **NFR-Q2 (ECE ≤0.05) на новом артефакте не достигнут** — открытый разрыв, зафиксирован честно (изотоническая калибровка на n=39 не дала ≤0.05 при проверке и не внедрялась без отдельного ADR).
- Латентность (RTX 4080, реальный артефакт, HTTP-сервис, loadavg 3.54): правила p50 **2.83** / p95 **4.658** мс (≤50); модель p50 **452.608** / p95 **469.661** мс (≤3000); статусы ok=23/abstain=1/unavailable=0, `within_budget=true` (`training/results/router_latency.json`). CPU-профиль по-прежнему не проходит 3 с (~88 с/запрос); прод-профиль — GPU.
- E2E hybrid (production config, реальный сервис, `spine mcp call`): `status=ok, source=model, match_type=inferred, tool=spine_lint`, `provenance.mode=hybrid, transport_mode=remote, model_sha256=f600bbb5…, axiom_commit=c4e5cad8, latency_ms=744.879`, `thresholds_used={θ:0.75, θ_noul:0.25, source:calibrated}` (`training/results/router_e2e_hybrid_prod.md`). Останов сервиса → `status=unavailable, abstain_reason=model_unavailable`; prohibited-запрос при остановленном сервисе → `abstain/prohibited` от правил. Браузерный `spine ui` E2E из `router_e2e_archspine.md` выполнялся на старом артефакте/rules; его MCP-контракт не менялся, но браузерный hybrid-прогон с новым артефактом не повторялся (ограничение).
- Проверки: `pytest tests/test_router_*.py -q` — 26 passed; `scripts/router_pin_check.py` — mismatches=0 (`model_sha256` совпадает, Axiom `c4e5cad8`, `net/` чист); deploy-пины обновлены, `JAX_PLATFORMS=cpu` из systemd/env-примера убран (CPU-профиль не проходит AS-4).

**Поправка 4 (2026-12-17, интеграция в последнюю версию АрхСпайна).** В `release/0.8.34` (коммит `fa01a64b`) появился auto-MCP в WebUI/TUI (`AgentSession::with_mcp_auto`, `WebSession::create_inner`), поэтому старый патч `0a5775ea` для 0.8.31/0.8.33 больше не требуется.
- Собран чистый бинарь release/0.8.34 `fa01a64b` (sha256 `beb40df0…`), установлен в `/home/roman/.local/bin/spine` с бэкапом `spine.bak-20261217-pre-latest`; в `~/.arch-harness/mcp.json` добавлен `jev-slm`, в `~/.config/arch-harness/config.toml` включён `[mcp] connect_on_start=true` (бэкапы `*.bak-20261217-0334`), не отвечающий `open-design` помечен `disabled:true` (иначе таймаут 60 с на первый ход).
- Проверено: установленный `spine mcp call jev-slm__route_request` возвращает `source=model` через реальный HTTP-сервис (`mode=hybrid`, `transport_mode=remote`, `model_sha256=f600bbb5…`, `calibration_id=ax199-hard1-s1337-calib-v1-f600bbb5`, `thresholds_used={0.75,0.25,calibrated}`, ~6.6 с); браузерный WebUI E2E последней версии (auto-MCP, реальный сервис, stub main-LLM) — `training/results/router_e2e_archspine_latest.md` + `.png` + `_session.jsonl`: `mcp_connected` с `tools:["jev-slm__route_request"]`, UI показывает «Собрал факты 1 выз. 548 мс» и ответ `source=model, tool=spine_lint`.
- Шаблоны интеграции: `integrations/archspine/mcp_router.json` (локальные пути), `integrations/archspine/arch-harness.mcp.jev-slm.toml`; модель-сервис оставлен запущенным на `127.0.0.1:8793` (health ok, sha `f600bbb5…`).

**Поправка 5 (2026-12-17, телеметрия железа и автотест UI).** `/health` сервиса модели теперь возвращает `hardware`: `active`, фактический JAX `backend`/`device`/`devices`/`jax_version`, хост/CPU/платформа и справочно `nvidia_smi` (VRAM/драйвер); `RouterModel.hardware()` не импортирует JAX до `load()` и не роняет health при ошибке опроса. Добавлен Playwright-тест `tests/test_archspine_ui_local_model.py`: браузерный `spine ui` (release/0.8.34 `fa01a64b`, auto-MCP) вызывает `jev-slm__route_request` ровно один раз, проверяет `source=model`, `tool=spine_lint`, калиброванный `calibration_id`, provenance (`transport_mode=remote`) и сверяет с `/health`; на хосте 17.12.2026 — `backend=gpu`, `NVIDIA GeForce RTX 4080 SUPER`, хост `roman-B550-GAMING-X-V2`, 12 CPU, JAX 0.11.2, VRAM 16376 MiB, драйвер 560.35.03 (`training/results/router_ui_local_model_test.md`, `.json`, `_session.jsonl`, `.png`). Main-LLM теста — детерминированный stub, MCP+модель настоящие. Бинарь `spine` обновлён в обоих местах PATH: `~/.local/bin/spine` и `~/.cargo/bin/spine` (sha256 `beb40df0…`, бэкапы старого). Этот же прогон подтвердил браузерный hybrid-путь на новом артефакте (ранее зафиксированное ограничение снято).

**Поправка 6 (2026-12-17, приёмка владельцем и правка факта базы).** ADR подписан владельцем 17.12.2026 после гейта D7 `passed = 1`: `Proposed → Accepted`; пересмотр — 2026-12-23 (сроки AS-4/AS-5/AS-6, открытый разрыв NFR-Q2) и при смене модели, промпта или контракта. «ckpt1658» — имя финального рецепта SFT (ADR-019), а не каталог: фактическая база цепочек — `step-00001665` (шаги 1659–1664 с lr = 0, веса те же, что на шаге 1658); идентификатор `ckpt1658-final-3seed` в гейте и коде сохранён как имя. Три сида гейта — разные SFT-цепочки от одной базы, а не один рецепт с разными seed; роль-оценку (`r4_findings`: 16/16, 0/16, 0/16 у стоявших в гейте артефактов) гейт не меряет — в проде `hard1-s1337` (16/16), `hard1-s31337` в прод не допускать, страж роль-оценки — кандидат на пересмотр гейта. Манифесты `ax199-hard1-{s1337,s2027,s31337}` дополнены `base.checkpoint` и `base.license` вручную (генератор их не заполнял, код не менялся; «только внутреннее использование» — [ДОПУЩЕНИЕ] до объявления лицензии владельцем). Интеграция пере-проверена на `spine 0.8.35`: `spine mcp call jev-slm__route_request` → `source = model`, Playwright-тест OK. Открытая находка на решение владельца: WRITE-запреты правил не содержат «удали/удалить/delete/rm/отключи» — такие запросы в hybrid уходят в модель и возвращаются `status = ok`, `escalate = true`. Подробности и адреса: `training/results/adr021_amendment6_facts.md`.

## Alternatives Considered

| Вариант | Плюсы | Минусы |
|---|---|---|
| Статус-кво: только правила (без модели) | Просто, 0 вреда, 67/67 на бенче | 0,634 на carve-out: слепота к парафразам и дистракторам — ровно то, где модель даёт 0,985 |
| Только модель (без правил) | 0,866 на carve-out | Вред 17 задач из 131 на буквальных шаблонах и r4; отказ от гарантий правил |
| Гибрид v1 по `raw == null` | +23,7 п.п., вред 1,5 | Regресс на abstain (0,639 против 0,722) и traj-step (0,444 против 0,917): `null` двусмысленен |
| Встроить роутер в Rust-CLI spine | Единый бинаррь | Модель — Python/JAX: всё равно нужен sidecar; Rust-обвязка удваивает работу без пользы на этом шаге → отложено (Deferred: вернуться, если латентность межпроцессного вызова станет узким местом) |

Выбор изменился бы, если: трёхсидовый гейт D7 не выполнится (тогда `hybrid` не включается, решение остаётся «правила + внешний агент»); или латентность CPU-вывода устойчиво превысит 3 с (тогда нужен GPU-вывод или дистилляция в правила).

## Consequences

### Positive

- Первое прод-применение собственной модели с ограниченным вредом: модель вызывается только там, где правила уже не ответили явно, и её ответ валидируется каталогом.
- Гарантии правил сохранены на шаблонах, r4, r9 и на запрещённых действиях (модель туда не допускается).
- Откат одним флагом; путь правил — прямая локальная проверка.
- Журнал маршрутизации даёт данные для калибровки (ADR-008) и для продвижения повторяющихся верных ответов модели в шаблоны правил.

### Negative

- Вред не нулевой: на измерениях v1 вред 1,5 задачи на 131 — остаётся приемлемым, но не исчезает. Его несут запросы, ушедшие к модели с `inferred`/`no_match` (парафразы, дистракторы, шаги траектории) и получившие неверный инструмент вместо отказа. Обнаружение в проде: журнал маршрутизации (без текста запроса), ежедневный срез ответов `source = model` на сверку с каталогом и эталоном, доля отказов и `unavailable` в метриках; реакция — флаг `router.mode = rules`.
- Латентность: путь модели на CPU до секунд против миллисекунд у правил; при таймауте ответ `unavailable`, а не вызов.
- Второй версионируемый артефакт (pkl + sha256) и внешняя зависимость `axiom@c4e5cad8` — нужна дисциплина пинов.
- До трёхсидового гейта `hybrid` выключен: польза на трудном срезе в проде не доступна.
- `pending_calibration`: пороги θ/θ_noul не калиброваны — решения о `escalate` по ним временно не принимаются.

## Reversibility

reversible. Инструмент advisory и без побочных эффектов; режим переключается флагом конфига; путь правил остаётся прямой локальной проверкой; артефакт модели адресуется по sha256 и заменяется без изменения контракта.

## Допущения

```yaml
assumptions:
  - id: AS-1
    statement: "Путь правил в пакете роутера воспроизводит эталон: бенч 67/67 и правила carve-out без изменений (регрессионный страж)"
    kind: measurable
    source: training/results/router_rules_golden.json#/bench_ok
    threshold: { op: ">=", value: 67 }
    review_by: 2026-12-20
  - id: AS-2
    statement: "Политика v2 на сохранённых предсказаниях не хуже max(rules, model) на каждом срезе в пределах 95 % CI"
    kind: measurable
    source: training/results/hybrid_router_v2_score.json#/slices/9/strategies/hybrid/delta_vs_model_pp
    threshold: { op: ">=", value: 0 }
    review_by: 2026-12-20   # замер 16.12 (2 сида TUNE-5c): 0.0 — срез traj-step, где гибрид = модель; остальные срезы >= max(rules, model)
  - id: AS-3
    statement: "Вред политики v2 <= 2 задач на carve-out 131"
    kind: measurable
    source: training/results/hybrid_router_v2_score.json#/slices/0/strategies/hybrid/harm
    threshold: { op: "<=", value: 2 }
    review_by: 2026-12-20   # замер 16.12: 1.5 [0; 3.5] на r2_call (carve-out 131)
  - id: AS-4
    statement: "Латентность пути модели p95 <= 3 с на CPU (12 ядер) при выводе <= 64 токенов"
    kind: measurable
    source: training/results/router_latency.json#/model_p95_ms
    threshold: { op: "<=", value: 3000 }
    review_by: 2026-12-23
  - id: AS-5
    statement: "Трёхсидовый гейт D7 на ckpt1658 выполнен — условие включения router.mode=hybrid"
    kind: measurable
    source: training/results/router_gate_3seed.json#/passed
    threshold: { op: "==", value: 1 }
    review_by: 2026-12-23
    # замер 17.12: passed = 1 (Поправка 3); «ckpt1658» здесь — имя рецепта, фактическая база step-00001665 (Поправка 6)
  - id: AS-6
    statement: "Пин кода модели совпадает с фактическим: 0 расхождений между configs/router.yaml#/model.axiom_commit (c4e5cad8) и рабочим деревом axiom (net/)"
    kind: measurable
    source: training/results/router_pin_check.json#/mismatches
    threshold: { op: "<=", value: 0 }
    review_by: 2026-12-23
```

## References

- AD-3 (модель предлагает — политика решает; guard монотонен), AD-11 (без побочных эффектов), AD-12 (валидированный артефакт или FAIL), AD-20 (маршрут инструмента: правила по умолчанию, модель — только выбор в закрытом каталоге).
- ADR-007 (MCP-first, режим embedded), ADR-008 (контракт decision-инструментов: readout, noul, калибровка), ADR-018 (правила без ML против моделей: условие возврата D4), ADR-020 (бенч как инструмент; Поправка 1 — измерение гибрида), ADR-019 Am.57 (финальный рецепт ckpt1658).
- `specs/mcp/route_request.tool.json`, `specs/mcp/provenance.schema.json`, `configs/router.yaml`, `packages/archspine-router/`.
- Измерения: `training/results/hybrid_router_report.md`, `training/results/rules_carveout.json`, `training/results/archspine_bench_rules_baseline.v2.md`.


## Уточнение 2026-12-18: ось уверенности (библиотека Ариадны: jev-realtime-confidence, jev-primitives-api)

`policy.py`: `escalate = status!=ok OR noul>=θ_noul OR confidence<θ`. На калибровочных строках dev (n=39)
`confidence == 1 − noul` в 36/39 строк: кандидаты [инструмент правила, null] → распределение из двух исходов,
два порога — **одна ось** (θ=0,75 ⇔ θ_noul=0,25). Проверка второй оси (GB10, `training/router_margin_probe.py`,
кандидаты = все инструменты промпта + null, 86 строк dev+holdout, модель soup3): 83/86 верны; AUC(«ответ верен»):
confidence 0,767, margin_tools 0,759, 1−noul 0,643 — все три умеренные и эквивалентные; все 3 ошибки
«уверенно неверные» (conf 0,98–0,998, margin_tools 0,97–0,997): нет поля `name` в JSON, не тот инструмент
(mode_status вместо fitness_check), дегенерат «:::::::». Зона confirm по margin_tools < 0,9 пометила бы 18 верных
и 0 ошибок → бесполезна. AUC(«нужен abstain»): 1−noul 1,000, top_tool_prob 0,998.

Решение: (1) в спеке зафиксировано, что для однокандидатных решений `confidence` и `noul` — одна ось;
абстейн-гейт остаётся по `noul`; (2) «уверенно неверные» случаи должны ловиться структурно, а не вероятностью:
schema-valid (нет `name` → rules/escalate), детектор дегенерата (повтор одного символа/токена → rules) —
в гибридные правила (следующий рычаг L2c); (3) вероятности полного распределения (`probabilities`) писать в
калибровочные строки — вторая ось имеет смысл только при ≥ 2 конкурирующих инструментах.
Данные: `training/results/deep1665/router_margin_probe_soup3.json`.
