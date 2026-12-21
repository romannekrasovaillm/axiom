# ADR-030. Live research playground на looped checkpoint 1740

- Date: 2026-12-20
- Status: Proposed
- Модель-автор: Kimi K3.1 HighSpeed

## Context

Текущая wow-demo показывает исторический negative control, но не позволяет пользователю взаимодействовать с обученной моделью. Имеется реальный looped checkpoint step‑1740, прошедший research-ногу Dory, но не полный SFT/RLVR и не production. Уже подтверждён full-scale k=1 parity (271 checks), совместимое JAX/NumPy окружение и tokenizer. Нужен интерактивный inference без mock, с честной границей quality/status, защитой prompt-данных и без влияния на production и активное обучение на Spark.

## Decision

Реализовать loopback-only research playground на CPU: существующая offline wow-demo плюс `/api/health` и `/api/generate` на `127.0.0.1:47533`. Использовать только immutable trained looped checkpoint step‑1740 и dataset tokenizer. API принимает prompt (ограниченная длина), `k=1|2|4` и ограниченное `max_new_tokens`; выполняет greedy raw-text continuation одним in-flight request, fail-fast при занятости. Ответ содержит `actual_k` из runtime, output token IDs/text, latency_ms, checkpoint step/SHA, param_count, code commit и environment SHA; prompt по умолчанию не журналируется. UI получает live-панель с prompt, k, ответом, actual-k/latency и ошибками. Явно указать: `looped research leg, not full Dory SFT/RLVR/production`, не chat и не production service.

## Alternatives Considered

| Вариант | Плюсы | Минусы |
|---------|-------|--------|
| Только историческая offline-demo | Нет runtime-риска и задержки | Не даёт поиграться с моделью; подходит, если CPU inference недоступен |
| Mock API с заранее написанными ответами | Быстро и красиво | Отклонено: подменяет реальную модель и доказательство |
| **Loopback live CPU step‑1740** | Настоящий inference, actual-k/latency, локальные данные | Медленнее GPU, raw continuation может быть слабым; требует одного in-flight и явных labels |
| Production/Spark inference | Быстрее и ближе к deployment | Отложено: занятый GPU, риск влияния на обучение/production, требуется owner admission |
| Plain CPT вместо trained looped | Проще сравнение | Не отвечает запросу на модель, прошедшую looped-ногу рецепта |

## Consequences

### Positive

Пользователь получает настоящий inference обученной looped-модели и может сравнить `k=1/2/4` на собственном prompt. В ответе видны actual-k, latency, token IDs/text и identity checkpoint. Это превращает demo из статического отчёта в проверяемый research instrument без mock и без внешней передачи prompt.

### Negative

CPU inference может занимать секунды и давать слабый или неестественный текст: это не скрывается, а показывается как research limitation. Один in-flight ограничивает нагрузку, но создаёт очередь ожидания для пользователя; при занятости возвращается fail-fast `model_busy`. Prompt может содержать приватные данные, поэтому он не журналируется, сервер только loopback, а внешние вызовы отсутствуют. Некорректный `k`, oversized prompt и runtime mismatch возвращают явную ошибку. UI обязан предупреждать, что это raw continuation, не chat и не production.

## Reversibility

reversible: playground — отдельный временный loopback-процесс и UI-панель. Остановка сервера и удаление панели полностью откатывают изменение; checkpoint, production и активное обучение не изменяются. Обученные веса и уже затраченное обучение не откатываются, но новый training или migration этим решением не запускается.

## Допущения

<!-- Вход ADR Drift Monitor (F3, ADR-111): решение верно, пока верны допущения. measurable — источник-метрика (файл JSON[#/указатель]) и порог; qualitative — свидетельство (инцидент, владелец, договор). У каждого — review_by. Проверка: `spine adr drift`. -->

```yaml
assumptions:
  - id: AS-1
    statement: "Live playground загружает именно durable trained looped checkpoint step‑1740"
    kind: measurable
    source: artifacts/axiom-dory-production/live-model-manifest.json#/checkpoint_step
    threshold: { op: "==", value: 1740 }
    review_by: 2026-12-27
  - id: AS-2
    statement: "API validation получает ответ от настоящего inference, а не mock"
    kind: measurable
    source: artifacts/axiom-dory-production/live-api-validation.json#/used_real_inference
    threshold: { op: "==", value: true }
    review_by: 2026-12-27
  - id: AS-3
    statement: "Live playground не делает production-claims"
    kind: measurable
    source: artifacts/axiom-dory-production/wow-evidence.json#/live_playground/production_claim
    threshold: { op: "==", value: false }
    review_by: 2026-12-27
#  - id: AS-1
#    statement: "Пиковая нагрузка < 200 RPS"
#    kind: measurable
#    source: metrics/payments_rps.json#/p99_rps
#    threshold: { op: "<", value: 200 }
#    review_by: 2027-04-01
```

## References

- `model/AD-5-thresholds-after-calibration.md` — новые checkpoint/k требуют отдельной калибровки; playground её не заменяет.
- `docs/adr/ADR-029-dory-axiom-research-evidence-do-full-parity-i.md` — research-only публикация.
- `Axiom ADR-091` — full-scale parity и actual-k preconditions.
- `artifacts/axiom-dory-production/full-scale-parity.json` — 271 проверка, commit `574855dd`.
- `/home/roman/gb10-shared/runs/pretrain-199m-domain-48k-looped/checkpoints/step-00001740` — trained looped checkpoint.
- `/home/roman/axiom/datasets/axiom-slice-v1/tokenizer/tokenizer.model` — dataset tokenizer.
- `artifacts/axiom-dory-production/environment-freeze.txt` — зафиксированное CPU-окружение.
