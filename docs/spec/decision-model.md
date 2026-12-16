# Дельта-спека: решающая модель (DEC) и её три поверхности

- Решения: `ADR-003` (скоринг-ядро и поверхности), `ADR-004` (модель предлагает — политика решает), `ADR-005` (рантайм и приёмка).
- Инварианты: `ARCHITECTURE-SPINE.md` AD-2 … AD-6.
- Форма протокола: перенесена из `experiments/qwen-code-jev-gate/docs/specs/jev-gate-spec.md` (проверена пилотами), вендорский API вне контура.
- Маршрут: Critical. Статус: спека до кода.

## 1. Область

DEC отвечает на вопрос «какое из перечисленных решений применить к этому досье» и возвращает **типизированный конверт** (AD-2). Область v1: режимы `shadow` и `block-only`. Режим `enforce` — только по одному `decision_type`, только после калибровки и пилота на 200–500 размеченных примерах (AD-5), и это решение человека, а не флага конфигурации.

**Вне области v1:** свободный диалог; генерация обоснования моделью как авторитетного текста; многотуровые агентные сценарии; автоматическое решение по типам с финансовыми последствиями без пилота.

## 2. Скоринг-ядро

Вход: `state` (минимизированный, по белому списку полей) + набор кандидатов `choices` (≤ 32).

**Каноническая сериализация кандидата — `canonical_choice_v1`** (фиксируется в конфиге модели, изменение — новая версия сериализации):

```
<state>\n<decision_type> :: <choice_id> | <описание, NFC, обрезанные пробелы>
```

Скоринг — условная логарифмическая правдоподобность по LM-голове (ADR-003), без новых параметров:

```
s_i = (1 / |t_i|) · Σ_{t ∈ tokens(choice_i)} log p(t | state)
p_i = softmax_i(s_i / τ)              τ — температура калибровки, снимается на calib-сплите
confidence = max_i p_i ,  margin = p_(1) − p_(2)
abstain  ⇔  p_noul ≥ θ_noul   (θ_noul — из reliability curve, AD-5)
```

- При `abstain` распределение по кандидатам не используется для решения; `decision = null`, `confidence` сохраняется для диагностики.
- Без `abstain` вероятности перенормируются по кандидатам; `decision` = argmax.
- `score`-вопросы: регрессионная голова, значение + `confidence` из остаточной дисперсии; калибруется изотонической регрессией.
- Батчирование: общий префилл `state`, кандидаты — одним батчем; инвариант «батч 1 и батч N дают одинаковые вероятности в пределах допуска 1e-5» проверяется тестом (ADR-005 Negative).

## 3. Три поверхности одного контракта

| Поверхность | Запрос | Ответ |
| --- | --- | --- |
| Jev-класс (канон) | `POST /v1/systemone` с `specs/systemone.schema.json` | `answers[]` + конверт в метаданных |
| Google-стиль (ресурс) | `POST /v1/projects/{p}/decisions` (+ `GET …/decisions/{id}`, `Idempotency-Key`, `etag`) | `specs/decision-resource.schema.json`, конверт в `result` |
| OpenAI-совместимая | `POST /v1/chat/completions` с `response_format: {"type": "json_schema", …}` | конверт как структурированный объект; `usage` заполнен |

```bash
# канон: state + questions → answers
curl -sS -X POST http://127.0.0.1:8088/v1/systemone \
  -H 'content-type: application/json' -H 'Idempotency-Key: 7c2f...' \
  -d '{"decision_type":"docs.route","mode":"shadow",
       "state":{"kind":"invoice","amount":"1250.00","counterparty":"...","flags":[]},
       "questions":{"route":{"type":"choice","instructions":"Куда маршрутизировать документ?",
                             "criteria":{"fast":"без проверок","manual":"на оператора","reject":"в отказ"}}}}'
# → {"answers":{"route":{"type":"choice","choice":"manual",
#      "probabilities":{"fast":0.06,"manual":0.88,"reject":0.06},"confidence":0.88,"margin":0.82}},
#    "decision_id":"…","model_version":"dec-340m@9f2c1ab3d4e5","policy_version":"p-2026.12.1",
#    "reason_code":"MODEL_CHOICE", "decision_path":"model+guard", "audit_seq":41, …}
```

Правила для всех поверхностей: одна и та же пара `state`+`questions` при одинаковых версиях даёт один и тот же конверт; `Idempotency-Key` повторно возвращает тот же `decision_id`; поля конверта не переименовываются между поверхностями (только вложенность).

## 4. Конвейер (порядок неизменяем, AD-3)

```
state (белый список + редакция секретов)
  → policy pre-check  ──deny/escalate──→ конверт (decision_path=policy_only), модель НЕ вызывается
  → model scoring     ──unavailable───→ конверт (status=unavailable) + эскалация (AD-4)
  → guard post-check  (только понижение: abstain/escalate)
  → конверт решения   (AD-2)
  → append-only аудит (AD-6) → ответ клиенту
```

Guard проверяет: валидность схемы, кандидата из разрешённого набора `decision_type`, `confidence`/`margin` ≥ порогов, `p_noul` < θ, кросс-полевые требования (например, обязательные `evidence_refs` при высоком риске), режим. **Повышающего пути нет**: guard не может превратить `abstain` в решение.

## 5. Калибровка и пороги

- Отдельный `calib`-сплит (никогда не пересекается с train/test): на нём снимаются τ, θ_noul, порог `confidence` и надёжностная кривая.
- Метрика: ECE ≤ 0,05 (10 бинов); отчёт — `evals/decision-quality.json`.
- Порог без `calibration_report` в политике не существует (fitness C-5). Переобучение модели аннулирует пороги: их пересъём обязателен.
- `shadow` обязателен перед `block-only`, `block-only` — перед `enforce` для конкретного `decision_type`.

### 5.1 Температура и сдвиг (ADR-012)

Температура и пороги снимаются **по каждому `decision_type`/семейству отдельно**: единая температура, подобранная in-distribution, деградирует при сдвиге распределения (arXiv:1906.02530). Пересъём — при смене модели, политики или при дрейфе на A5; `calibration_id` в provenance указывает, из какой reliability curve взяты числа.

`label_smoothing` **не сочетается** с `soft_targets`: сглаживание калибрует, но разрушает dark knowledge (arXiv:1906.02629), ради которой soft targets и берутся. В конфиге обучения это правило зафиксировано комментарием, в отчёте — проверкой: одновременно `soft_targets.enabled: true` и `label_smoothing > 0` недопустимы.

## 6. Аудит

Запись на каждое решение, ровно одна, до ответа клиенту: `seq`, `prev_hash`, `hash = sha256(canonical_json(record))`, `decision_id`, `decision_type`, `state_digest` (хеш минимизированного состояния), `reason_code`, `decision_path`, `mode`, `model_version`, `policy_version`, `schema_version`, `latency_ms`, `trace_id`. Содержимое входа, персональные данные и текст модели в журнал не пишутся. Исправление ошибочного решения — новая запись-компенсация со ссылкой на исходную (`state: COMPENSATED`), исходная не редактируется.

## 7. Критерии приёмки DEC

1. Все три поверхности проходят контрактные тесты против `specs/*.schema.json`; набор полей конверта идентичен.
2. Guard монотонен (property-тест + тест «policy deny не пробивается моделью»).
3. Fail-safe: таймаут/500/битый JSON ⇒ `status=unavailable`, 0 разрешающих исходов.
4. Аудит: хеш-цепочка сходится на 10k записей, персональных данных нет, компенсация работает.
5. Качество: ECE ≤ 0,05, метрики `abstain` на OOD (precision ≥ 0,80 / recall ≥ 0,70), согласие с золотым набором выше baseline.
6. NFR: p95 ≤ 800 мс, p99 ≤ 1200 мс, ≥ 40 решений/с при батче 8, overhead guard ≤ 5 %, VRAM ≤ 4 GB, детерминизм 100 %.
7. Идемпотентность: 100 повторов одного `Idempotency-Key` дают один `decision_id` и одну аудитовую запись.

## 7.1 Обучение с нуля и цель (ADR-009)

**Инициализация:** по ADR-002 — continue-pretrain открытой базы (по умолчанию) или собственный претрейн (трек 2). Decision SFT работает на любой; контракт и оценка не меняются.

**Две цели, одна функция чтения.** `canonical_choice` (условная лог-вероятность строки кандидата) — основная: работает с динамическим набором кандидатов. `label_token_ce` (CE на токене метки) — для закрытого каталога: требует версионируемой карты меток и однотокенных меток. В одном артефакте — ровно одна цель; она и карта меток попадают в манифест и в `provenance.label_map_id`.

**Чтение вероятностей.** Позиция ответа задаётся шаблоном явно (`answer_position: explicit`), а не `logits[:, -1, :]`: иначе обучение и сервинг смотрят на разные позиции. Одна функция `score_options(state, question, options) → {probabilities, confidence, noul}` используется в лоссе и в MCP-сервере; тест V-12 сверяет CE через серверный readout с тренировочным значением (≤ 1e-5).

**Данные.** Формат примера — `specs/decision-example.schema.json`. Обязательно: метка — один токен в канонической форме (иначе пример отклоняется билдером с записью в `rejected_examples`); доля `noul` ≥ 15 % в train; soft targets из согласия аннотаторов; сплиты по `family_id`; `test` содержит `source: real` или `frozen` — синтетический test не даёт права на `enforce`.

**Калибровка.** Temperature scaling на `calib` (никогда на train/test), метрики ECE (10 бинов), Brier, reliability curve. Оптимизация confidence-loss в обучении не рекомендуется: это оптимизация метрики гейта, а не калибровка. Допустим proper scoring rule малым весом с обязательным контролем ECE.

## 7.2 Jev-пайп в исследовательском треке (Axiom/JAX), ADR-010

**Что делает Axiom.** Претрейн своего causal transformer (KDA/MLA/LatentMoE), затем decision-способность одним из двух способов: (A) continued pretraining/SFT на decision-данных после претрейна — основной для абляций; (B) подмешивание decision-примеров в data mix претрейна — эксперимент с тремя условиями (семейства вынесены, `pretrain_decision_mix_share` в манифесте, рет еншн измерен).

**Что из Axiom попадает в контур поставки.** Данные в формате `specs/decision-example.schema.json`, рецепт (доли смеси, LR, эпохи, hard/soft, форма метки) и отчёт с числами. Веса JAX-чекпоинта не конвертируются: второй путь чтения = skew.

**Требования к readout в JAX-треке.** Одна функция `decision_forward` для лосса и инференса; позиция ответа задаётся шаблоном; softmax только по множеству меток (включая `noul`); независимая numpy-эталонная реализация и parity-тест ≤ 1e-5. Без parity числа JAX и PyTorch несравнимы.

**Абляции, которые дают рецепт (а не артефакт):** 200M vs 500M; доля decision-данных в смеси; hard vs soft targets; `letter`/`bracket` vs `canonical_choice`; full FT vs LoRA (LoRA требует LR на порядок выше и отдельного замера калибровки). Каждая абляция выводится числом: accuracy, ECE, Brier, retention, option-order delta.

**Число шагов — из данных, не из головы.** Шаги считаются от объёма: `steps = epochs × ceil(N_examples / (micro_batch × grad_accum))`. Для 50k примеров при micro 8 × accum 4 это ≈1560 шагов на эпоху, то есть «10–30k шагов» — это 6–20 эпох: на синтетике это переобучение, а не обучение. Ориентир: 1–3 эпохи, warmup 3–5 %, метрики — по размеченным меткам, а не по пройденным шагам.

**Конфликты, которые JAX-трек не снимает:** MoE-роутинг против детерминизма (NFR-005, batch-invariance 1e-5); позиционное смещение letter-readout (NFR-015); деградация генеративных способностей после decision SFT (NFR-016); ARM64-переносимость (SYS-003).

## 9. Трассировка

`ADR-003` → AD-2, AD-9 → `specs/systemone.schema.json`, `specs/decision-envelope.schema.json`. `ADR-004` → AD-3, AD-4, AD-6 → тесты guard/fail-safe/аудита в пакете кода. `ADR-005` → AD-7 → `evals/nfr-report.json`. Код: `packages/jev/src/jev/{scoring,heads,guard,envelope,audit,api}/**` появляется только вместе с этим документом.

## Проблема

Спека задаёт решающую модель DEC и её единый контракт: типизированный конверт (AD-2), три поверхности одного протокола (`/v1/systemone`, ресурс `decisions`, OpenAI-совместимый фасад), неизменяемый порядок конвейера «policy pre-check → model scoring → guard post-check → конверт → append-only аудит» (AD-3, AD-4, AD-6), каноническую сериализацию кандидата, семантику `abstain`/`noul`, калибровку порогов на отдельном `calib`-сплите (AD-5) и воспроизводимое обучение без train/serve skew (ADR-009, ADR-012). Без неё три поверхности расходятся по полям и семантике, модель может повысить решение или обойти policy deny, пороги ставятся «на глаз» без reliability curve, позиция чтения вероятностей и цель обучения расходятся, а аудит нельзя проверить как хеш-цепочку — решения становятся неаудируемыми и небезопасными для контура.

## Критерии приёмки

1. **Контракт конверта и поверхностей.** Обязательные поля конверта, версии и аудит-цепочка в `specs/decision-envelope.schema.json` — fitness `envelope_has_typed_decision_fields` (C-5), `envelope_has_versions` (C-6), `envelope_has_audit_chain` (C-7), `schemas_present` (C-20), `decision_example_schema_present` (C-47); тесты `tests/test_walking_skeleton.py::test_end_to_end_scoring_envelope_audit`, `tests/mcp_server/test_http_surface.py::test_systemone_answers`, `test_decision_create_get_idempotency_etag`.
2. **Guard монотонен и не повышает решение (AD-3).** Тесты `packages/jev/tests/test_guard_service.py::test_guard_is_monotone_property`, `test_policy_deny_prevents_model_call`, `test_guard_escalates_when_confidence_below_threshold`, `test_guard_escalates_on_noul_threshold`; отчёт `evals/decision-quality.json#/guard_violations` (жёсткий гейт 0).
3. **Fail-safe (AD-4).** Таймаут/500/битый JSON дают `status=unavailable` и 0 разрешающих исходов — тесты `packages/jev/tests/test_guard_service.py::test_fail_safe_unavailable_has_no_permissive_outcome`, `test_invalid_model_response_is_unavailable`, `test_timeout_is_unavailable`; `tests/mcp_server/test_http_surface.py::FailSafeHttpTest::test_systemone_unavailable`, `test_decisions_status_unavailable`, `test_chat_completion_503_unavailable`; отчёт `evals/decision-quality.json#/failsafe_pass`.
4. **Аудит и идемпотентность (AD-6).** Append-only хеш-цепочка и отсутствие PII/содержимого — тесты `packages/jev/tests/test_guard_service.py::test_audit_is_append_only_and_has_hash_chain`, `test_audit_does_not_contain_pii_or_content`, `test_audit_rejects_content_fields`, `tests/mcp_server/test_audit_chain.py::test_hash_chain_on_1000_records`; повтор ключа — `packages/jev/tests/test_guard_service.py::test_idempotency_key_returns_same_decision_and_single_audit`, `tests/mcp_server/test_http_surface.py::test_decision_requires_idempotency_key`; отдельный прогон ровно 100 повторов одного `Idempotency-Key` — проверка отсутствует, владелец trainer.
5. **Калибровка и пороги (AD-5, ADR-012).** `policies/*.yaml` содержат `calibration_report:` и `threshold_source: calibrated|pending_calibration` — fitness `policies_declare_calibration` (C-8), `policies_declare_threshold_source` (C-9); тесты `packages/jev/tests/test_calibration.py::test_ece_perfectly_calibrated_is_zero`, `test_calibration_only_on_calib_split`, `test_calibration_artifact_reliability_curve`, `packages/jev/tests/test_heads.py::test_noul_head_learns_ood_channel`; отчёт `evals/decision-quality.json#/ece` (текущее значение 0.1599 — порог ≤ 0,05 не достигнут), `evals/decision-training-report.json` (`ece`, `brier`, `noul`, `calibration`, `thresholds`); полнота полей — `packages/eval/tests/test_reports.py::test_all_required_reports_have_fields`.
6. **Конфиг обучения DEC (ADR-009).** `configs/train/dec-*.yaml` объявляют цель/readout, долю `noul`, калибровку на `calib` и `build_stack` — fitness `dec_train_declares_objective_and_readout` (C-45), `dec_train_declares_noul_share` (C-46), `dec_train_calibrates_on_separate_split` (C-48), `dec_train_declares_build_stack` (C-49); тесты `packages/data/tests/test_builder.py::test_noul_has_no_label`, `test_multitoken_label_rejected`, `test_splits_do_not_share_families`, `test_soft_target_normalized`; `packages/slm/tests/test_ablations.py::test_soft_targets_require_path_and_reject_label_smoothing`.
7. **Readout, skew и батч-инвариант.** Тесты `packages/jev/tests/test_scoring.py::test_v12_train_serve_skew_le_1e5`, `test_answer_position_is_explicit`, `test_batch_invariance_le_1e5`, `test_model_forward_batch_invariance_le_1e5`, `tests/test_walking_skeleton.py::test_v12_and_batch_invariance_on_real_artifact`, `tests/test_readout_agreement.py::test_v7_readout_agreement_and_ece`; отчёты `evals/decision-training-report.json#/skew_ce_delta` (0.0 ≤ 1e-5), `evals/arch-specialist-report.json#/v7_readout_agreement_pct` (68.29 — порог ≥ 85 не достигнут) и `#/v7_ece` (0.039 ≤ 0,05).
8. **Детерминизм.** `evals/determinism-report.json#/mismatch_rate_pct` = 0 %; тест `tests/test_walking_skeleton.py::test_determinism_repeats`; NFR-D5.
9. **NFR DEC.** Цели `docs/spec/nfr.md`: p95 ≤ 800 мс, p99 ≤ 1200 мс, ≥ 40 решений/с, overhead guard ≤ 5 %, VRAM ≤ 4 GB — поля `evals/nfr-report.json` (`decision_latency_p95_ms`, `decision_latency_p99_ms`, `decisions_per_sec`, `guard_overhead_pct`, `peak_vram_gb`); текущие значения: p95 49.746 мс, p99 51.919 мс, throughput 17.84 решений/с (порог ≥ 40 не выполнен; `spine gate` фиксирует `adr_assumption_violated` для ADR-005 AS-2), overhead 0.0332 %, VRAM 0.2486 GB.
10. **Канал `abstain` на OOD.** `evals/decision-quality.json#/abstain_precision` (1.0 ≥ 0,80) и `#/abstain_recall` (1.0 ≥ 0,70); `evals/arch-specialist-report.json#/v10_noul_ood`; NFR-Q3.
11. **Качество на золотом наборе.** `evals/decision-quality.json#/macro_f1` присутствует (0.108674); фиксация порога до релиза по baseline на `test`-сплите — проверка отсутствует, владелец архитектор (в репозитории нет зафиксированного baseline-порога).
12. **Ретеншн после decision SFT.** Отчёт `evals/retention-report.json` в репозитории отсутствует — проверка отсутствует, владелец trainer.
13. **Трассировка и целостность.** Fitness `decision_spec_present` (C-17), `spine_lint` и `model_validate` в `spine gate . --route standard`.

## Риски

| Риск | Последствие | Способ обнаружения | Владелец |
| --- | --- | --- | --- |
| Train/serve skew: позиция чтения вероятностей или readout расходятся между обучением и сервингом | вероятности считаются по другому распределению, accuracy на обучении этого не видит | тесты `packages/jev/tests/test_scoring.py::test_v12_train_serve_skew_le_1e5`, `test_answer_position_is_explicit`, `tests/test_readout_agreement.py::test_v7_readout_agreement_and_ece`; отчёты `evals/decision-training-report.json#/skew_ce_delta`, `evals/arch-specialist-report.json#/v7_readout_agreement_pct` (68.29 < 85 — открытый разрыв) | trainer |
| Пороги без калибровки или дрейф распределения (ADR-005, ADR-012) | ложное чувство контроля, неверные `abstain`/эскалации | fitness `policies_declare_calibration` (C-8), `policies_declare_threshold_source` (C-9); `evals/decision-quality.json#/ece` (0.1599 > 0,05); `spine gate` warn `adr_assumption_violated` (ADR-005 AS-2) | архитектор |
| Guard/политика обходится или модель повышает решение | недопустимое решение вместо отказа/эскалации | тесты `packages/jev/tests/test_guard_service.py::test_guard_is_monotone_property`, `test_policy_deny_prevents_model_call`; отчёт `evals/decision-quality.json#/guard_violations` (0) | solution-architect |
| Утечка промптов train↔carve-out↔dev и дубли (ADR-017) | завышенные метрики и ретракция чисел (0,832 → 0,30 на чистых) | `training/clean_split.py`, `training/data/manifest_clean.json`, `training/test_clean_near_dup.py`, near-duplicate policy по промпту целиком | data-smith |
| Модель не умеет `abstain` и вредит на lint/r4 (ADR-018, ADR-019) | опасные ответы вместо отказа, ложные находки | `training/results/compare_rules_model.md`, `training/compare_rules_model.py`, `training/results/ax199_abstain_*.json` | trainer |
| Численная нестабильность SFT (NaN, ADR-019) | loss → nan, eval 0/131, непригодные веса | NaN-гард: тесты `training/test_nan_guard.py`, `packages/slm/tests/test_sft.py::test_sft_init_from_and_nonfinite_guard` | trainer |
