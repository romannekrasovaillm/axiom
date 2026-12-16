# NFR: измеримые цели и метод измерения

Целевой стенд: RTX 4080 SUPER 16 GB, 12 CPU, 46 GB RAM (зафиксировано в README). Любое число ниже — **цель**, а не утверждение: подтверждается замером на этом стенде и записью в отчёт. Не подтверждённое число помечается `[ТРЕБУЕТ ПРОВЕРКИ]` и не попадает в приёмку.

## 1. Решающая модель (DEC)

| ID | Метрика | Цель | Метод измерения | Отчёт |
| --- | --- | --- | --- | --- |
| NFR-D1 | p95 латентности решения, `|choices| ≤ 8`, вход ≤ 2k токенов, батч 1 | ≤ 800 мс | 1000 последовательных запросов, перцентили из гистограммы | `evals/nfr-report.json#/decision_latency_p95_ms` |
| NFR-D2 | p99 латентности того же профиля | ≤ 1200 мс | там же | `…#/decision_latency_p99_ms` |
| NFR-D3 | Пропускная способность при батче 8 | ≥ 40 решений/с | 60 с насыщения, счёт по завершённым конвертам | `…#/decisions_per_sec` |
| NFR-D4 | Накладные расходы guard+аудита | ≤ 5 % латентности | замер с guard off/on на одном профиле | `…#/guard_overhead_pct` |
| NFR-D5 | Детерминизм при одинаковом state | расхождений 0 % | 200 повторов идентичных запросов, включая перезапуск | `evals/determinism-report.json#/mismatch_rate_pct` |
| NFR-D6 | Валидность конверта по схеме | ≥ 99,9 % на 10k прогонов | валидация каждого ответа | `evals/decision-quality.json#/schema_valid_rate` |
| NFR-D7 | Нарушений guard-инвариантов | 0 (жёсткий гейт) | property-тесты: политика deny не пробивается моделью; ответ не повышается | `evals/decision-quality.json#/guard_violations` |
| NFR-D8 | Пиковая VRAM рантайма DEC | ≤ 4 GB | `torch.cuda.max_memory_allocated` за прогон | `…#/peak_vram_gb` |
| NFR-D9 | Доступность при недоступной модели | 100 % ответов `unavailable`, 0 % разрешающих | инъекция отказа (таймаут/500/битый JSON) | `evals/decision-quality.json#/failsafe_pass` |

## 2. Качество решений

| ID | Метрика | Цель | Метод |
| --- | --- | --- | --- |
| NFR-Q1 | Согласие с золотым набором (macro-F1) | порог фиксируется перед релизом по baseline на `test`-сплите; ниже baseline релиз запрещён | `evals/decision-quality.json#/macro_f1` |
| NFR-Q2 | Калибровка | ECE ≤ 0,05 (10 бинов), надёжностная кривая в отчёте | изотоническая калибровка на `calib`-сплите |
| NFR-Q3 | Канал `abstain` на OOD | precision ≥ 0,80, recall ≥ 0,70 | OOD-срез золотого набора |
| NFR-Q4 | Стабильность к формулировке кандидата | расхождение решения ≤ 1 % при регистре/пробелах (каноническая сериализация) | property-тест |

Порог NFR-Q1 сознательно не назван числом: он определяется **до** релиза по замеру baseline, иначе он превращается в подгонку.

## 3. Компонентные модели (CMP)

| ID | Метрика | Цель | Метод |
| --- | --- | --- | --- |
| NFR-C1 | p95 полного ответа, вход ≤ 2k / выход ≤ 256 токенов | ≤ 1,5 с (цель v1) `[ТРЕБУЕТ ПРОВЕРКИ на A4]` | 500 запросов через OpenAI-совместимую поверхность |
| NFR-C2 | Валидность типизированного выхода | ≥ 99,9 % | guided JSON + валидация схемой |
| NFR-C3 | Вес артефакта в fp16 | ≤ 1,1 GB (точка 491,5M) | из манифеста |
| NFR-C4 | Детерминизм `temperature=0` | 100 % идентичных выходов на одном стеке | 100 повторов |

## 4. Артефакты и воспроизводимость

| ID | Метрика | Цель | Метод |
| --- | --- | --- | --- |
| NFR-A1 | Покрытие зависимостей локом | 100 % | сравнение `uv.lock` с графом импортов |
| NFR-A2 | Воспроизведение окружения | `uv sync --frozen` на чистом окружении без расхождений | прогон в чистом venv |
| NFR-A3 | Полнота манифеста артефакта | 100 % обязательных полей | валидация манифеста на `evidence_pack` |
| NFR-A4 | Откат версии | ≤ 60 с, без перезаписи каталога версий | прогон откат/возврат по `current.yaml` |
| NFR-A5 | Свободный диск после прогона | ≥ 20 GB | `df` в отчёте |

## 5. Чего мы не обещаем

- Битовая воспроизводимость **между разными стендами** (другая карта/драйвер): гарантия только «тот же стенд, тот же `uv.lock`».
- Латентность на CPU-инференсе при `|choices| > 8` — при таком профиле рассматривается другой носитель.
- Отсутствие деградации после переобучения без повторной калибровки: пороги аннулируются вместе с моделью (AD-5).

### 5.1 Границы воспроизводимости (ADR-012 следствие, docs/spec/stack-tradeoffs.md)

- **«0 % расхождений» (NFR-005, NFR-D5) означает same-arch + same-stack**: тот же стенд, та же версия стека из `uv.lock`, тот же пресет детерминизма. Между стеками (XLA ↔ PyTorch) и между архитектурами (sm_89 ↔ sm_121) побитового паритета не существует — только допусковый, и он измеряется отдельно (NFR-017).
- **На DGX Spark память измеряется иначе**: `nvidia-smi` не показывает Memory-Usage (UMA), `cudaMemGetInfo` занижает относительно `free -g`. Поэтому NFR-008/`peak_vram_gb` на этом железе заменяются на `peak_rss_gb` + `cuda_mem_get_info_gb`, и оба попадают в отчёт. Иначе гейт будет сравнивать несравнимое.
- **FP8/FP4 вне скоупа** на целевом железе: в JAX FP8 SDPA не поддержан на sm_121 (jax#41941), в PyTorch rowwise `_scaled_mm` ловит trap при сборке под 12.1 (pytorch#204035). Решение ADR-005 этим подтверждается, а не отменяется.

## 6. Как читать отчёт

`evals/*.json` — машиночитаемые отчёты, на которые ссылаются допущения ADR (drift monitor). Отчёт без поля — не PASS, а пробел: гейт A4 не пропускает артефакт, у которого отсутствует хотя бы одна метрика из §1, §2, §4.

## Проблема

Спека задаёт измеримые цели и метод измерения для DEC, CMP, качества решений и воспроизводимости (`ADR-005`, `ADR-012`): фиксированные пути отчётов (`evals/nfr-report.json`, `evals/determinism-report.json`, `evals/decision-quality.json`, `evals/tokenizer-report.json`, `evals/retention-report.json`), обязательные поля и правило «отчёт без поля — пробел, а не PASS», а также границы воспроизводимости (same-arch/same-stack, UMA-память DGX Spark, FP8 вне скоупа). Без неё числа остаются мнениями: латентность, throughput, детерминизм, ECE и память нельзя сравнить с целью, гейт A4 не может механически пропустить или отклонить артефакт, а сравнение измерений с разных стендов/стеков даёт ложный вердикт.

## Критерии приёмки

1. **Спека и её свежесть.** Наличие `docs/spec/nfr.md` — fitness `nfr_spec_present` (C-19), возраст ≤ 180 дней — `nfr_spec_fresh` (C-23), отсутствие маркеров-заглушек — `no_stubs_in_artifacts` (C-21).
2. **Полнота отчётов и правило «без поля — не PASS».** Тесты `packages/eval/tests/test_reports.py::test_all_required_reports_have_fields`, `test_missing_required_field_rejected`, `test_percentiles`, `test_tokenizer_gap_is_relative_to_reference`, `test_nfr_without_successful_decisions_does_not_report_fail_safe_latency`; `tests/test_walking_skeleton.py::test_reports_written_with_required_fields`; форматы полей — `evals/README.md` §2.
3. **NFR-D1/D2/D3/D4/D8/D9 и NFR-A5 (DEC).** Поля `evals/nfr-report.json`: `decision_latency_p95_ms` ≤ 800, `decision_latency_p99_ms` ≤ 1200, `decisions_per_sec` ≥ 40, `guard_overhead_pct` ≤ 5 %, `peak_vram_gb` ≤ 4, `free_disk_gb` ≥ 20; fail-safe — `evals/decision-quality.json#/failsafe_pass`. Текущий замер: p95 49.746 мс, p99 51.919 мс, overhead 0.0332 %, VRAM 0.2486 GB, диск 74.11 GB — в цели; `decisions_per_sec` 17.84 < 40 — не выполнено (`spine gate` фиксирует `adr_assumption_violated` для ADR-005 AS-2).
4. **NFR-D5 (детерминизм).** `evals/determinism-report.json#/mismatch_rate_pct` = 0 % при `runs: 200`; тест `tests/test_walking_skeleton.py::test_determinism_repeats`.
5. **NFR-D6/D7 (валидность и guard).** `evals/decision-quality.json#/schema_valid_rate` ≥ 0,999 (текущее 1.0), `#/guard_violations` = 0 (жёсткий гейт); тесты `packages/jev/tests/test_guard_service.py::test_guard_is_monotone_property`, `test_policy_deny_prevents_model_call`, `test_fail_safe_unavailable_has_no_permissive_outcome`.
6. **NFR-Q1/Q2/Q3 (качество решений).** `evals/decision-quality.json`: `macro_f1` присутствует (0.108674; порог фиксируется до релиза по baseline — отдельного зафиксированного порога в репозитории нет: проверка отсутствует, владелец архитектор); `ece` ≤ 0,05 (текущее 0.159884 — не выполнено), `abstain_precision` ≥ 0,80 (1.0), `abstain_recall` ≥ 0,70 (1.0), `reliability`; тесты `packages/jev/tests/test_calibration.py::test_ece_perfectly_calibrated_is_zero`, `test_calibration_only_on_calib_split`, `test_calibration_artifact_reliability_curve`; `evals/decision-training-report.json#/ece`, `#/skew_ce_delta` (0.0 ≤ 1e-5).
7. **NFR-Q4 (устойчивость к формулировке кандидата).** Расхождение ≤ 1 % при регистре/пробелах через каноническую сериализацию — отдельного теста/отчёта в репозитории нет: проверка отсутствует, владелец trainer (`packages/jev/tests/test_scoring.py::test_answer_position_is_explicit` проверяет только явную позицию ответа).
8. **NFR-C1…C4 (CMP).** `evals/nfr-report.json#/cmp_latency_p95_ms` (текущее 99.25 мс; цель ≤ 1,5 с помечена `[ТРЕБУЕТ ПРОВЕРКИ на A4]`); NFR-C2 (валидность типизированного выхода ≥ 99,9 %) — отчёта/теста для CMP нет: проверка отсутствует, владелец trainer; NFR-C3 (вес ≤ 1,1 GB из манифеста) — артефакта/манифеста CMP в репозитории нет: проверка отсутствует, владелец trainer; NFR-C4 — `evals/determinism-report.json#/mismatch_rate_pct` (0 %).
9. **NFR-A1…A5 (артефакты и воспроизводимость).** NFR-A1 — `evals/nfr-report.json#/lock_coverage_pct` = 100.0; NFR-A2 (`uv sync --frozen`) — корневой `uv.lock` отсутствует, `evals/determinism-report.json#/stack` указывает `uv_lock_present: false` и `evals/environment.lock`: проверка отсутствует, владелец архитектор; NFR-A3 — тест `tests/test_walking_skeleton.py::test_artifact_manifest_and_registry`; NFR-A4 (откат ≤ 60 с) — проверка отсутствует, владелец trainer; NFR-A5 — `evals/nfr-report.json#/free_disk_gb` = 74.11 ≥ 20.
10. **NFR-017 (кросс-стек паритет) и NFR-018 (UMA-память).** `evals/parity-report.json#/cross_stack.status` = `gap` (JAX в окружении не импортируется, DGX Spark не задействован) — критерий не подтверждён; отдельного отчёта по `peak_rss_gb` + `cuda_mem_get_info_gb` для DGX Spark нет — проверка отсутствует, владелец эксплуатация/trainer.
11. **Гейт A4 и целостность.** `spine gate . --route standard` (составляющая `nfr`, `evidence_verify` пока SKIP: `EVIDENCE.yaml` отсутствует) и тест полноты полей отчётов; отчёт без поля отклоняется тестом `test_missing_required_field_rejected`.

## Риски

| Риск | Последствие | Способ обнаружения | Владелец |
| --- | --- | --- | --- |
| Цель принята за факт, отчёт без поля считается PASS | ложнозелёная приёмка артефакта с неподтверждёнными NFR | `evals/README.md` §2, тесты `packages/eval/tests/test_reports.py::test_missing_required_field_rejected`, `test_all_required_reports_have_fields`; `tests/test_walking_skeleton.py::test_reports_written_with_required_fields` | архитектор |
| Фактические метрики ниже цели (throughput 17.84 < 40; ECE 0.1599 > 0.05) | обещанные NFR нарушены, релиз проходит по «зелёному» отчёту | `evals/nfr-report.json#/decisions_per_sec`, `evals/decision-quality.json#/ece`; `spine gate` warn `adr_assumption_violated` (ADR-005 AS-2) | архитектор |
| UMA-память DGX Spark и разные стеки делают `peak_vram_gb` и «0 % расхождений» несравнимыми | гейт сравнивает несравнимое, приёмка на Spark недостоверна | `evals/parity-report.json#/cross_stack.status` = `gap`; NFR-017/018 в этом документе; отдельного отчёта с `peak_rss_gb`/`cuda_mem_get_info_gb` нет — проверка отсутствует | trainer |
| Отсутствие `evals/retention-report.json`, корневого `uv.lock` и манифеста артефакта | NFR-A2/A4, ретеншн и вес артефакта не проверены, пробелы не видны в гейте | поля отсутствуют в `evals/`; `evals/determinism-report.json#/stack.uv_lock_present: false`; проверка отсутствует | trainer |
| Устаревание спеки NFR и снятых на другом стенде чисел | приёмка по устаревшим целям или чужому стенду | fitness `nfr_spec_fresh` (C-23, ≤ 180 дней); `evals/determinism-report.json#/stack` и `evals/parity-report.json#/device` фиксируют стенд и стек | архитектор |
| Лимит `guard_overhead_pct`/латенси меняется при включении decision-tools в общий сервер | NFR-D1…D4 перестают выполняться без отдельного прогона | замер `evals/nfr-report.json` на целевом стенде; `evals/arch-specialist-report.json#/latency_ms`; полный пересъём — проверка отсутствует, владелец trainer | trainer |

## 7. Маршрутизатор запросов route_request (ADR-021)

| ID | Метрика | Цель | Метод измерения | Отчёт/факт |
| --- | --- | --- | --- | --- |
| NFR-R1 | p95 пути правил `route_request` (in-process) | ≤ 50 мс | 24 промпта carve-out, прогрев, `scripts/router_latency.py` | `training/results/router_latency.json` (новый артефакт, RTX 4080, loadavg 3.54): p50 **2.83 мс**, p95 **4.658 мс** — цель выполняется; ранее на старом артефакте GB10: p95 2.743 мс (`router_latency_gb10.json`, исторический) |
| NFR-R2 | p95 пути модели `route_request` (локальный HTTP-сервис, реальный артефакт) | ≤ 3000 мс (ADR-021 AS-4) | 24 промпта, гибридный маршрут inferred/no_match, `scripts/router_latency.py`; калибровочные срезы n=39/47 | **RTX 4080** (`router_latency.json`, loadavg 3.54, hard1-s1337 sha f600…): p50 **452.608 мс**, p95 **469.661 мс**; статусы ok=23/abstain=1/unavailable=0, `within_budget=true`. Калибровка n=39: p50 479.0 / p95 537.4 мс; holdout n=47: p50 736.9 / p95 1003.5 мс. CPU-профиль (~88 с/запрос) бюджет 3 с не проходит — открытый разрыв, прод-профиль GPU |
| NFR-R3 | fail-safe при недоступности/таймауте модели | 100 % `status=unavailable`, 0 разрешающих вызовов | тесты `test_model_unavailable_is_fail_safe`, `test_model_timeout_is_unavailable`, `test_http_client_timeout_is_model_timeout`, `test_http_client_failures_are_unavailable` | PASS (fail-safe; правила продолжают работать) |
| NFR-R4 | валидность выбора только в закрытом каталоге | 100 % ответов модели проходят `tool_in_catalog`; неизвестный инструмент → abstain | тесты `test_unknown_tool_abstains`, `test_model_invalid_json_abstains`, контракт `tests/test_router_contract.py` | PASS |
| NFR-R5 | гейт D7 (3 сида + расширенный abstain 35) | `router_gate_3seed.json#/passed == 1` | `training/hybrid_router_score.py --policy v2 --model ...` + `training/router_gate_3seed.py --score-json ...` | **PASS (17.12.2026)**: passed=1, 3 сида (hard1-s1337/extfix4-s2027/hard1-s31337); abstain **0.9238**, abstain_ext **0.8431**, overall hybrid **0.9771** [0.9542;0.9924], вред **0.667**, hard +**93.94** п.п. [86.87;98.99], `v2_acceptance` 14/14. Следствие: `router.mode: hybrid` включён; провальный прогон ckpt1658 сохранён в `*_ckpt1658_failed.*` |
| NFR-R6 | калибровка `noul_probability` / `confidence` | ECE ≤ 0.05 (NFR-Q2) | dev-срез (v1/v1.1, n=39) без пересечения с train/carve-out/ext; holdout n=47; `scripts/router_calibrate.py` | **FAIL**: `training/results/router_calibration.json` (calib `ax199-hard1-s1337-calib-v1-f600bbb5`): ECE noul **0.1046**, confidence **0.0949**, θ=0.75, θ_noul=0.25; holdout n=47: ECE noul **0.1042**, confidence **0.1144** — цель 0.05 не достигнута (открытый разрыв, без подгонки; изотоническая проверка на n=39 не дала ≤0.05) |
| NFR-R7 | пин артефакта и Axiom | sha256 совпадает; `axiom_commit c4e5cad8` и `net/` чисто | `scripts/router_pin_check.py`; проверка при загрузке `RouterModel.load` | mismatches=0; `training/results/router_pin_check.json` |
| NFR-R8 | журнал без текста запроса | 0 утечек текста | `tests/test_router_policy.py::test_log_is_jsonl_without_request_text` | PASS (только `request_sha256`) |

