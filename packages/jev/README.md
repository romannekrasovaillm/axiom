# packages/jev

Decision-модель (DEC/Jev): скоринг кандидатов, головы choice/noul/score, калибровка, guard, конверт решения, аудит. Единственный путь чтения вероятностей — этот пакет.

Стек: PyTorch (единый для всего workspace; артефакт собирается одним стеком — AD-17).
Импорт из `research/**` запрещён: исследовательский трек в поставку не входит (ADR-011 D4).

## Реализовано (walking skeleton)

- `scoring.py` — единственная функция `score_options(state, question, options)`: явная позиция ответа, softmax по кандидатам, temperature на ренормализованных логитах (AD-16). Лосс `choice_loss` использует её же (V-12).
- `heads.py` — `ChoiceHead` (readout без параметров), `NoulHead` (бинарная), `ScoreHead` (регрессия), обучение noul-головы.
- `calibration.py` — temperature scaling только на `calib`, ECE/Brier/reliability, isotonic (NFR-009, AD-5).
- `guard.py` — policy pre-check до модели + монотонный post-guard (только abstain/escalate, AD-3).
- `envelope.py` — конверт по `specs/decision-envelope.schema.json`; fail-safe `unavailable` без разрешающего дефолта (AD-2/AD-4).
- `audit.py` — append-only журнал: `seq`, `prev_hash`, `hash`, `state_digest`; PII/содержимое не пишутся (AD-6).
- `service.py` — конвейер policy → model → guard → конверт → аудит; idempotency key; embedded backend из артефакта.

## Запуск

```bash
pytest packages/jev/tests
```
