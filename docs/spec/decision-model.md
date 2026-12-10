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
