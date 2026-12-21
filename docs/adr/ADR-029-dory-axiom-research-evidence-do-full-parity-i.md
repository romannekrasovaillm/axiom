# ADR-029. Dory-Axiom: research evidence до full parity и release gate

- Date: 2026-12-20
- Status: Proposed
- Модель-автор: Kimi K3.1 HighSpeed

## Context

Пользователь хочет показать полный перенос Dory на Axiom 199M, production-качество для АрхСпайна и публичный wow-эффект. Первичный PDF покрывает несопоставимые по масштабу 4B/6,3T/256K стадии, поэтому буквальный перенос невозможен. На 2026-12-20 есть 19 задокументированных capability и независимый обзор 25; serving/RLVR разделены между ветками, full-scale plain↔looped parity ещё не доказан, а release-аудит выявил отсутствие fresh independent eval, PII-lineage и реальные 503 при `/health=loaded`. Одновременно существует реальный 199M negative control: CE k=1/2/4 = 2,691093/2,728307/2,898969 и wall-time 22,23/30,51/51,60 с на 8 окнах. Нужно решить, что именно публиковать в АрхСпайн, не выдавая исследовательский контур за production.

## Decision

Публиковать в АрхСпайн только **Proposed research evidence**: полную карту Dory, provenance и интерактивный negative-control demo, связанные с реальным swarm run `cb87f643127b41a8`. Запретить production/frontier/personal-best claims до одного integration commit с доказанными `train(k)=prefill(k)=decode(k)=served actual_k`, full-scale forward/decode/gradient parity, paired post-loop downstream eval, свежей AD-5-калибровки каждого checkpoint/k, NFR и PII/data-lineage. Accepted AD-5 не изменять. RLVR, long-context, quantization/QAD и self-speculative не включать в production-заявку, пока их собственные preconditions не выполнены.

## Alternatives Considered

| Вариант | Плюсы | Минусы |
|---------|-------|--------|
| Ничего не публиковать до полного production | Нет риска преждевременного claims | Скрывает реальную исследовательскую работу, negative control и блокеры; выбор при полном release PASS |
| **Proposed research evidence + negative-control demo** | Честная публичная проверка, воспроизводимые числа, видимый следующий гейт | Не является победным quality claim; требует явных предупреждений и owner review |
| Объявить production/frontier сейчас | Максимальный внешний эффект | Отклонено: нет full parity, fresh eval, AD-5/k calibration, NFR и lineage; реальные serving 503 |
| Буквально повторить Dory 4B/6,3T/256K | Методическая простота ссылки | Отклонено: несопоставимые веса, данные, compute, KDA+MLA+LatentMoE и бюджет |
| Ждать только итоговый winning checkpoint | Проще демонстрация | Стимулирует cherry-picking и скрывает negative control; возврат при независимом paired выигрыше |

## Consequences

### Positive

Архитекторы получают воспроизводимый offline demo и полную карту рецепта с первичными ссылками. Negative control показывает реальную способность команды измерять compute/quality trade-off и останавливать невалидный перенос. Research change и swarm run имеют проверяемые идентификаторы; дальнейшие winning claims можно будет сравнить с зафиксированным baseline.

### Negative

Negative-control demo менее эффектен, чем необоснованный winning chart, и может выглядеть как регресс: это сознательная цена честности. Интеграция трёх веток, исправление train/prefill/decode и свежий eval потребуют дополнительного времени владельца Axiom и ML/runtime. Публикация может быть неправильно понята вне контекста, поэтому обязательны badge `NEGATIVE CONTROL`, provenance и статус Proposed. Владельцы release/calibration обязаны остановить любую попытку использовать этот ADR как production-допуск.

## Reversibility

reversible: ADR имеет статус Proposed, production и Accepted AD-5 не меняются, demo и change можно снять или заменить новым ADR после paired eval. Уже выполненные исследовательские inference/GPU-часы необратимы, но решение не запускает новый training и не создаёт migration. Переход к production — отдельный costly шаг с owner A3 и release rollback.

## Допущения

<!-- Вход ADR Drift Monitor (F3, ADR-111): решение верно, пока верны допущения. measurable — источник-метрика (файл JSON[#/указатель]) и порог; qualitative — свидетельство (инцидент, владелец, договор). У каждого — review_by. Проверка: `spine adr drift`. -->

```yaml
assumptions:
  - id: AS-1
    statement: "Публикуемый demo проверен браузером, использует реальный inference JSON и не меняет числа вне источника"
    kind: measurable
    source: artifacts/axiom-dory-production/wow-evidence.json#/playwright_verified
    threshold: { op: "==", value: true }
    review_by: 2026-12-27
  - id: AS-2
    statement: "Публикация остаётся research-only, пока release gate не стал PASS; при смене статуса требуется пересмотр ADR"
    kind: measurable
    source: artifacts/axiom-dory-production/release-gate.json#/status
    threshold: { op: "==", value: "BLOCKED" }
    review_by: 2026-12-27
#  - id: AS-1
#    statement: "Пиковая нагрузка < 200 RPS"
#    kind: measurable
#    source: metrics/payments_rps.json#/p99_rps
#    threshold: { op: "<", value: 200 }
#    review_by: 2027-04-01
```

## References

- `model/AD-5-thresholds-after-calibration.md` — Accepted; переобучение аннулирует пороги.
- `Axiom ADR-090` (Proposed) и `ADR-091` (Proposed) — рецепт и E0 parity.
- `artifacts/axiom-dory-production/recipe-coverage.json` — полная карта возможностей.
- `artifacts/axiom-dory-production/agents/01-full-recipe-review.md` — независимые 25 capability и критические расхождения.
- `artifacts/axiom-dory-production/agents/02-release-lineage.md` — release/PII/NFR блокеры.
- `artifacts/axiom-dory-production/wow-evidence.json` и `wow-demo.html` — проверенный negative-control demo.
- `hr-20261220-102913-26-2516713-0` — full-scale parity implementation/run.
- `cb87f643127b41a8` — research swarm cycle, связанный с публикацией.
