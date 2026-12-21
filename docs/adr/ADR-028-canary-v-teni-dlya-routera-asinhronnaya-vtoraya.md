# ADR-028. Canary в тени для роутера: асинхронная вторая модель в политике (shadow), лог сравнения, без влияния на ответ

- Date: 2026-12-19
- Status: Proposed
- Модель-автор: solution-architect
- Связи: ADR-021 (гибридный роутер в проде), ADR-026 (конвейер SFT на tokenizer.model — кандидат), `IMPROVEMENT-STUDY-20261218.md` §12–13 (near-dup carve-out/abstain-ext, гейт D7 на 3 сидах)

## Context

Кандидат ADR-026 (`ax199-soup3-s1337-tokDS`) прошёл гейт D7 на 3 сидах (hybrid 0,987 ± 0,009, abstain-ext 17/17), но
наборы, на которых это измерено, на 34 % (carve-out) и 41 % (abstain-ext) — near-dup к обучающим данным; прод
(`ax199-hard1-s1337`, токенизатор v4) переключать «по этим числам» нельзя. Нужны живые данные: сравнение прода и
кандидата на реальных запросах без риска для пользователей. Шлюз (MCP-сервер spine → `policy.route()`) shadow-режима
не имел: политика вызывает ровно одну модель (`configs/router.yaml → model`).

## Decision

[ДОПУЩЕНИЕ 2026-12-19, режим «Автомат», по команде владельца «сделай» (canary — «бесплатный первый шаг»)]

1. **Раздел `shadow:` в `configs/router.yaml`** (необязательный, валидируется fail-fast: `enabled`, `endpoint` — только
   http на loopback с портом, `model_id`, `sample_rate ∈ [0,1]`, `timeout_ms > 0`, `log_path`; неизвестные ключи — ошибка).
2. **Поведение политики** (`policy.py`): после основного решения, взятого у модели (ветка hybrid), при `enabled`
   и `random() ≤ sample_rate` политика **асинхронно** (один воркер `ThreadPoolExecutor`) отправляет тот же промпт и тех же
   кандидатов на `endpoint`; результат пишется в `log_path` (jsonl: `primary{tool,status,noul,confidence}`,
   `shadow{text,noul,confidence,margin}`, `agree_abstain`, `shadow_latency_ms`, `model_id`, `ts`). На ответ пользователя
   не влияет, основной путь не блокирует (submit ≤ 1 мс); если воркер занят — запись `dropped: true`; любые ошибки тени
   только логируются.
3. **Теневой сервер** — второй экземпляр `archspine_router.model_server` из `configs/router-shadow.yaml`
   (`router.mode: rules` — гейт прода для него не нужен; `model` — кандидат с манифестом: sha весов, `tokenizer_path`
   = tokenizer.model, `axiom_commit` как у прода), порт 127.0.0.1:8794, GPU-память ≤ 0,08 доли, `XLA_PYTHON_CLIENT_PREALLOCATE=false`.
   Юниты: `~/.config/systemd/user/archspine-router-model{,-shadow}.service` (копии в `deploy/`), стартуют после
   освобождения GPU обучающими цепочками (`canary_after_chains.sh`).
4. **Правило решения по canary**: кандидат идёт в прод, если на ≥ 300 живых запросах (или 7 дней) доля согласия
   abstain ≥ 95 %, доля расхождений в выборе инструмента ≤ 3 %, p95 латентности тени ≤ 3 с, и ни в одном расхождении
   тень не «хуже» по структурным проверкам (schema-valid, дегенерат) — иначе разбор расхождений вручную.

## Alternatives Considered

| Вариант | Плюсы | Минусы |
|---|---|---|
| A. Сделано: shadow в политике (лог сравнения) | ноль влияния на ответы; живые данные; дёшево (≈ 100 строк + тесты); отключается флагом | тень отвечает на «чужие» кандидаты (правило + null), а не на полный каталог → сравнение abstain/согласия, не свободного выбора; +1 GPU-процесс (~1 ГБ) |
| B. Canary-доля трафика на кандидата (A/B) | честные ответы кандидата «в бою» | риск для пользователей; нужна поддержка в шлюзе; численный выигрыш мал при 98 %+ |
| C. Сначала L3-набор, без canary | чистое сравнение на новых шаблонах | нет живого распределения; 1–2 дня |
| D. Переключить прод сразу по гейту D7 | быстрее всего | наборы near-dup → риск переоценки; необратимо для пользователей |

## Consequences

### Positive
- Первые живые свидетельства по кандидату без риска; `router_shadow.jsonl` — источник реальных расхождений для L3
  (какие запросы ripe для набора).
- Тот же механизм годится для любого будущего кандидата (меняется только `shadow:` + теневой конфиг).

### Negative
- Дополнительный GPU-процесс на хосте MCP-сервера; при занятости GPU обучением — не запускать (preflight).
- Согласие на «чужих» кандидатах завышает согласие по выбору инструмента (альтернатива — полный каталог: дороже по латентности тени).
- Лог содержит тексты запросов (как и основной `router_requests.jsonl`) — тот же режим доступа.

## Reversibility

reversible: `shadow.enabled: false` (или удаление раздела) — политика сразу перестаёт спрашивать тень; теневой сервер —
`systemctl --user stop archspine-router-model-shadow`.

## Допущения

```yaml
assumptions:
  - id: AS-1
    statement: "Shadow не влияет на латентность основного решения: submit ≤ 5 мс, ответ тени в логе arrives асинхронно"
    kind: measurable
    source: tests/test_policy_shadow.py (test_logs_agreement_without_blocking)
    threshold: { op: "<=", value: 5.0 }
    review_by: 2027-01-15
  - id: AS-2
    statement: "На ≥300 живых запросах доля согласия abstain ≥ 0.95 и расхождений инструмента ≤ 0.03"
    kind: measurable
    source: training/results/router_shadow.jsonl
    threshold: { op: ">=", value: 0.95 }
    review_by: "2026-12-26"
```

## References
- `packages/archspine-router/src/archspine_router/{config,policy}.py` (раздел `shadow`, `_shadow_*`), `tests/test_policy_shadow.py` (3/3).
- `configs/router.yaml` (раздел `shadow:`), `configs/router-shadow.yaml`, юниты `~/.config/systemd/user/archspine-router-model*.service`
  (копии в `deploy/`), стартер `training/results/deep1665/canary_after_chains.sh`.
