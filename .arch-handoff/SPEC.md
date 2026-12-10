> СКОМПИЛИРОВАНО МАШИНОЙ из spine/ADR/NFR — требует авторской правки архитектора.
# SPEC — контракты интерфейсов компонента

> Собрано автоматически из спек, переданных архитектором (`--spec`),
> при генерации пакета. НЕ затирается при повторной генерации —
> правьте под фактические контракты эпика.


---

## Источник: /home/roman/slm-components/docs/spec/component-model.md

# Дельта-спека: компонентные модели (CMP) 200–500M

- Решения: `ADR-001` (семейство и бюджет), `ADR-002` (инициализация), `ADR-005` (стек и приёмка).
- Инварианты: `ARCHITECTURE-SPINE.md` AD-1, AD-7, AD-8, AD-9.
- Маршрут: Critical. Статус: спека до кода; готова к handoff на walking skeleton.

## 1. Область

Компонент — модель, которая заменяет промпт-инженерию дешёвым детерминированным вызовом над структурированным входом: извлечение полей, нормализация значений, маршрутизация текста в класс, сжатие досье в структуру. Компонент обязан: (а) отдавать результат в типизированной форме, (б) укладываться в латентность вызывающего, (в) быть воспроизводимым артефактом с версией.

**Вне области v1:** дообучение под диалог общего назначения; знание-интенсивные ответы (заменяются retrieval/инструментами вокруг модели); MoE; мультимодальность; обучение на распределённом кластере.

## 2. Семейство и бюджет

Три точки бюджета (`configs/model/*.yaml`), формула и таблица — в ADR-001 §Decision. Здесь фиксируются обязательные свойства шаблона:

| Свойство | Значение | Почему связан |
| --- | --- | --- |
| Тип | decoder-only, pre-RMSNorm + RoPE + GQA + SwiGLU | одна база на CMP и DEC (ADR-003) |
| `bias` | `false` | бюджет и предсказуемость формы |
| `tie_embeddings` | `true` | экономия бюджета при V=49152 (13–22 % параметров) |
| `max_seq_len` | 4096 | KV-кэш ≤ 240 MB на 8k не нужен: входы компонентов короткие |
| `dtype` | bfloat16 (сервинг и обучение), fp32 master при обучении | стабильность на 16 GB + Adam-состояния |
| `dropout` | 0.0 | компонент работает в режиме инференса почти всегда |

**Ресурсный профиль (расчётный):**

| Точка | Вес fp16 | Adam + master fp32 (16 Б/пар.) | KV на токен | 4k ctx KV |
| --- | --- | --- | --- | --- |
| 230,7M | 0,46 GB | ≈ 3,7 GB | 16 KB | 64 MB |
| 339,7M | 0,68 GB | ≈ 5,4 GB | 30 KB | 120 MB |
| 491,5M | 0,98 GB | ≈ 7,9 GB | 30 KB | 120 MB |

Полный fine-tune 491,5M требует gradient checkpointing (`train_hints` в конфиге); иначе активации выходят за 16 GB. Значение пиковой VRAM — предмет замера на A4 (`evals/nfr-report.json#/peak_vram_gb`), не утверждение.

## 3. Инициализация и токенизатор (ADR-002)

- Трек по умолчанию — continue-pretrain открытой базы в полосе с допустимой лицензией; `tokenizer.source: inherited`, `vocab_size` берётся из манифеста базы и **обязан совпадать** с конфигом (AD-9).
- Рецепт: доменный корпус + данные базового распределения (доля ≥ 10 %), KL-якорь к базовому чекпойнту, ретеншн-набор и порог деградации ≤ 3 % (допущение AS-3 ADR-002).
- Переход на собственный BPE 48k — только по измеряемому триггеру: разрыв сжатия домена > 8 % при бюджете ≥ 20 токенов/параметр.
- Walking skeleton (`skeleton-32m`) обучается с нуля на срезе корпуса и собственном BPE 16k: цель — доказать пайплайн, а не качество.

## 4. Данные

Данные живут **вне репозитория** (AD-7), в репозиторий попадает только манифест (`data/manifests/*.yaml`) с sha256 шардов. Обязательные свойства корпуса:

- дедупликация по нормализованному хешу документа (правило: ни один документ не встречается в train и val одновременно);
- редакция секретов и персональных данных **до** записи шардов (не в момент обучения);
- разделение `train` / `val` фиксируется в манифесте и не пересобирается между прогонами без новой версии манифеста;
- происхождение (источник, лицензия, дата срез) — поля манифеста; корпус без происхождения не обучает.

Формат манифеста — `data/README.md`.

## 5. Обучение

Единственный вход — YAML (`configs/train/*.yaml`) плюс `model_config` (AD-8). Код не содержит значений по умолчанию, влияющих на результат. Обязательные элементы конфига: `seed`, `data.manifest`, `max_tokens`, оптимизатор и расписание, батчинг, `checkpoint.every_n_steps`, `eval.report`.

Каждый прогон обязан породить `manifest.json` артефакта с `config_sha256`, `tokenizer_sha256`, `data_manifest_sha256[]`, `base.license`, `stack.uv.lock_sha256` (ADR-005). Артефакт без манифеста не существует: его нельзя ни развернуть, ни откатить.

## 6. Критерии приёмки CMP (гейт A4)

1. **Бюджет**: `|params − expected_params| / expected_params ≤ 2 %`, значение в [200M; 500M] для `class: family` (AD-1, fitness C-1).
2. **Артефакт**: манифест полон, sha256 весов совпадает с содержимым, `current.yaml` указывает на версию; откат на предыдущую версию проверен однократно.
3. **Форма ответа**: для компонентов с типизированным выходом — валидность по схеме ≥ 99,9 % на тестовом срезе (guided decoding).
4. **Латентность**: p95 полного ответа при входе ≤ 2k токенов и выходе ≤ 256 токенов — не выше целевого NFR (`docs/spec/nfr.md`), замер на целевом стенде, в отчёте `evals/nfr-report.json`.
5. **Детерминизм**: повторный прогон тех же запросов при `temperature=0` даёт идентичный выход в 100 % случаев на одном стенде и стеке (иначе зафиксировать долю расхождений и причину).
6. **Ретеншн** (только для continue-pretrain): деградация общих способностей ≤ 3 % на ретеншн-наборе.
7. **Гигиена**: в артефакте и манифесте нет персональных данных, ключей и содержимого корпуса.

## 7. Риски

| Риск | Проявление | Митигация |
| --- | --- | --- |
| Наследованный словарь плох для домена | длинные токенизации, рост латентности и стоимости | измеряемый триггер перехода к своему BPE (§3) |
| Забывание после continue-pretrain | падение качества на общих входах | KL-якорь, доля общих данных, ретеншн-порог 3 % |
| Лицензионная нечистота базы | артефакт нельзя использовать в контуре | проверка лицензии до обучения, `base.license` в манифесте, локальная неизменяемая копия весов |
| Переоценка «компонент решит всё» | попытка заменить правила моделью | AD-3: право решения у policy-слоя; компонент только предлагает форму |

## 8. Трассировка

`ADR-001` → AD-1, AD-9 → fitness C-1, C-9. `ADR-002` → AD-7, AD-8 → fitness C-7, C-8. `ADR-005` → AD-7 → `evals/nfr-report.json`. Спека ↔ код: `src/slm_components/{model,tokenizer,train,eval}/**` появляется только вместе с этим документом в PR.


---

## Источник: /home/roman/slm-components/docs/spec/decision-model.md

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

## 8. Трассировка

`ADR-003` → AD-2, AD-9 → `specs/systemone.schema.json`, `specs/decision-envelope.schema.json`. `ADR-004` → AD-3, AD-4, AD-6 → тесты guard/fail-safe/аудита в пакете кода. `ADR-005` → AD-7 → `evals/nfr-report.json`. Код: `src/slm_components/decision/{scoring,heads,guard,envelope,audit,api}/**` появляется только вместе с этим документом.


---

## Источник: /home/roman/slm-components/docs/spec/nfr.md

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

## 6. Как читать отчёт

`evals/*.json` — машиночитаемые отчёты, на которые ссылаются допущения ADR (drift monitor). Отчёт без поля — не PASS, а пробел: гейт A4 не пропускает артефакт, у которого отсутствует хотя бы одна метрика из §1, §2, §4.


---

## Источник: /home/roman/slm-components/specs/systemone.schema.json

{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "$id": "https://slm-components.local/specs/systemone.schema.json",
  "title": "Jev-класс (System One): state + questions → answers",
  "description": "Каноническая поверхность DEC. Форма перенесена из работающего протокола experiments/qwen-code-jev-gate (docs/specs/jev-gate-spec.md). Вендорский API вне контура.",
  "$defs": {
    "question": {
      "type": "object",
      "additionalProperties": false,
      "required": ["type", "instructions"],
      "properties": {
        "type": { "type": "string", "enum": ["choice", "noul", "score"] },
        "instructions": { "type": "string", "minLength": 1, "maxLength": 4000 },
        "criteria": {
          "description": "Для choice — словарь кандидат→описание; для score — список уровней шкалы",
          "oneOf": [
            { "type": "object", "additionalProperties": { "type": ["string", "null"] }, "minProperties": 2, "maxProperties": 32 },
            { "type": "array", "items": { "type": "string" } }
          ]
        }
      }
    },
    "answerChoice": {
      "type": "object",
      "additionalProperties": false,
      "required": ["type", "choice", "probabilities", "confidence"],
      "properties": {
        "type": { "const": "choice" },
        "choice": { "type": "string" },
        "probabilities": { "type": "object", "additionalProperties": { "type": "number", "minimum": 0, "maximum": 1 }, "minProperties": 1 },
        "confidence": { "type": "number", "minimum": 0, "maximum": 1 },
        "margin": { "type": "number", "minimum": 0, "maximum": 1 }
      }
    },
    "answerNoul": {
      "type": "object",
      "additionalProperties": false,
      "required": ["type", "noul"],
      "properties": {
        "type": { "const": "noul" },
        "noul": { "type": "number", "minimum": 0, "maximum": 1 }
      }
    },
    "answerScore": {
      "type": "object",
      "additionalProperties": false,
      "required": ["type", "score", "confidence"],
      "properties": {
        "type": { "const": "score" },
        "score": { "type": "number" },
        "confidence": { "type": "number", "minimum": 0, "maximum": 1 }
      }
    }
  },
  "type": "object",
  "additionalProperties": false,
  "required": ["state", "questions"],
  "properties": {
    "state": {
      "description": "Минимизированный вход по белому списку полей (AD-6): без транскриптов, содержимого файлов и персональных данных. Передаётся строкой или структурой; редакция секретов — до модели.",
      "oneOf": [{ "type": "string", "maxLength": 32768 }, { "type": "object", "maxProperties": 64 }]
    },
    "questions": {
      "type": "object",
      "minProperties": 1,
      "maxProperties": 16,
      "propertyNames": { "type": "string", "pattern": "^[a-z][a-z0-9_]{1,63}$" },
      "additionalProperties": { "$ref": "#/$defs/question" }
    },
    "decision_type": { "type": "string", "pattern": "^[a-z][a-z0-9_.-]{2,63}$" },
    "mode": { "type": "string", "enum": ["shadow", "block-only", "enforce"], "default": "shadow" },
    "idempotency_key": { "type": "string", "minLength": 8, "maxLength": 128 }
  }
}


---

## Источник: /home/roman/slm-components/specs/decision-envelope.schema.json

{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "$id": "https://slm-components.local/specs/decision-envelope.schema.json",
  "title": "Конверт решения (AD-2, AD-4, AD-6)",
  "description": "Единственная форма ответа наружу для всех поверхностей: systemone, ресурс decisions, OpenAI-фасад. Обязательные поля опустить нельзя.",
  "type": "object",
  "additionalProperties": false,
  "required": [
    "decision_id", "decision_type", "status", "decision", "abstain",
    "probabilities", "confidence", "margin", "noul_probability",
    "reason_code", "evidence_refs",
    "policy_version", "model_version", "schema_version",
    "decision_path", "mode", "latency_ms", "trace_id", "audit_seq"
  ],
  "properties": {
    "decision_id": { "type": "string", "format": "uuid", "description": "Идентичность решения; повтор с тем же Idempotency-Key возвращает тот же id" },
    "decision_type": { "type": "string", "pattern": "^[a-z][a-z0-9_.-]{2,63}$", "description": "Тип решения из политики; определяет разрешённый набор кандидатов" },
    "status": { "type": "string", "enum": ["ok", "escalated", "unavailable"], "description": "unavailable — отказ модели/рантайма; разрешающего дефолта нет (AD-4)" },
    "decision": { "type": ["string", "null"], "description": "id кандидата или null при abstain/escalated/unavailable" },
    "abstain": { "type": "boolean", "description": "noul_probability >= порога из калибровки либо результат guard" },
    "probabilities": {
      "type": "object",
      "description": "Распределение по кандидатам запроса; при abstain/unavailable может быть пустым",
      "additionalProperties": { "type": "number", "minimum": 0, "maximum": 1 },
      "propertyNames": { "type": "string", "minLength": 1 }
    },
    "confidence": { "type": "number", "minimum": 0, "maximum": 1, "description": "top-1 вероятность (калиброванная)" },
    "margin": { "type": "number", "minimum": 0, "maximum": 1, "description": "top1 − top2" },
    "noul_probability": { "type": "number", "minimum": 0, "maximum": 1 },
    "reason_code": { "type": "string", "pattern": "^[A-Z][A-Z0-9_]{2,63}$", "description": "Код из закрытого перечня; reason собирается шаблоном, текст модели в reason не попадает (AD-6)" },
    "evidence_refs": {
      "type": "array",
      "items": { "type": "string", "minLength": 1 },
      "description": "Ссылки на поля входа/политики, использованные решением; без персональных данных"
    },
    "policy_version": { "type": "string", "minLength": 1 },
    "model_version": { "type": "string", "pattern": "^[a-z0-9._-]+@[0-9a-f]{12}$", "description": "model_id@sha256[:12] — контентный хеш артефакта (AD-7)" },
    "schema_version": { "type": "string", "pattern": "^[0-9]+\\.[0-9]+$" },
    "decision_path": { "type": "string", "enum": ["policy_only", "model", "model+guard"], "description": "Кто произвёл решение фактически" },
    "mode": { "type": "string", "enum": ["shadow", "block-only", "enforce"] },
    "latency_ms": { "type": "number", "minimum": 0 },
    "trace_id": { "type": "string", "minLength": 8 },
    "audit_seq": { "type": "integer", "minimum": 0, "description": "Позиция в append-only журнале; hash-цепочка (seq, prev_hash, hash) проверяема" },
    "audit_prev_hash": { "type": "string", "pattern": "^[0-9a-f]{64}$" }
  },
  "allOf": [
    {
      "if": { "properties": { "status": { "const": "ok" } }, "required": ["status"] },
      "then": {
        "properties": {
          "decision": { "type": "string" },
          "probabilities": { "minProperties": 1 }
        },
        "required": ["decision"]
      }
    },
    {
      "if": { "properties": { "abstain": { "const": true } }, "required": ["abstain"] },
      "then": { "properties": { "decision": { "type": "null" } } }
    },
    {
      "if": { "properties": { "status": { "enum": ["unavailable", "escalated"] } }, "required": ["status"] },
      "then": { "properties": { "decision": { "type": "null" } } }
    }
  ]
}
