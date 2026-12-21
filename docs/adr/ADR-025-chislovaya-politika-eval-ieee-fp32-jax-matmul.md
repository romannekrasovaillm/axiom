# ADR-025. Числовая политика eval: IEEE fp32 (jax matmul precision highest) по умолчанию и фиксация matmul_precision в eval-JSON

- Date: 2026-12-18
- Status: Proposed
- Модель-автор: solution-architect
- Связи: ADR-024 (fixtures и fail-closed стенд), ADR-023 (гигиена оценки), `docs/plans/IMPROVEMENT-STUDY-20261218.md` §7

## Context

Один и тот же pkl (рука A: ckpt 1665 + `tokenizer.model`) на одном и том же промпте
`r4/train/022/lint` даёт **разные** greedy-ответы: на GPU (eval 2026-12-18, дефолтная точность jax) —
`[]` для всех 10 lint_lean-заданий (r4 0/10 lint, 6/16 с registry), на CPU — верную находку
(`training/probe_lint.py`). Логиты на CPU после `\n`: `[` −0,559 против `[]` −1,424 (зазор 0,86 nats).

На GPU jax по умолчанию считает fp32-матмульты через TF32 (10-битная мантисса); это меняет логиты
на уровне ~1e-3…1e-2 nats на слой и может развязывать почти ничьи иначе, чем CPU. Пром-оценки
2026-12-14 (hard1 0,8855, t6 0,9084) снимались на этой дефолтной точности.

**Статус гипотезы:** TF32 объясняет расхождение — не доказано: зазор 0,86 nats на CPU велик для
шума TF32; возможны отличия chunked-скан-ядер GPU/CPU или bf16-активаций внутри `net.model.forward`
(ветка arch/bf16-phase1). Проверка назначена: рука A на GPU с `highest` (`post_1463_chain.sh`) —
совпадение с CPU-пробой подтверждает гипотезу; расхождение при `highest` — причина не в TF32.

## Decision

[ДОПУЩЕНИЕ 2026-12-18, режим «Автомат», ждёт подписи владельца — A3]

1. `training/ax_eval.py::eval_precision`: при импорте ставит `jax_default_matmul_precision=highest`
   (IEEE fp32) — если `AX_EVAL_MATMUL_PRECISION` не пуст (дефолт `highest`; `""` — не трогать).
2. Каждая eval-JSON получает поле `matmul_precision` — доказательство числовой политики снимка.
3. Сравнение моделей (A/B, прод-гейт) допускается только при одинаковой `matmul_precision`;
   числа до 2026-12-18 — на `default` и в json не помечены (считать «default GPU»).
4. Гейт D7 (`training/router_gate_3seed.py`) требует от score-JSON поле `inputs_sha256`, а от файлов
   предсказаний — `fixtures_sha256` (carve-out) и `matmul_precision=highest` (все): `checks["eval_stand_hygiene"]`;
   score-JSON без `inputs_sha256` не проверяем → FAIL. Исторические данные — флаг `--allow-legacy-eval`.
   Подтверждение гипотезы (2026-12-18, 17:45): рука A на GPU `highest` → r4 16/16 (было 6/16 на `default`),
   рука B на `highest` → 16/16 (внутренний eval на `default` давал 12/16); прод hard1/t6 на `highest` — 0,7710/0,8855
   (на `default` 0,8855/0,9084): расхождение симметрично, точность матмульта — причина.

## Alternatives Considered

| Вариант | Плюсы | Минусы |
|---|---|---|
| A. Сделано: `highest` по умолчанию + поле в JSON | Воспроизводимость GPU↔CPU; ничего не меняет в модели; дёшево (eval 131 промпт) | Eval на GPU медленнее (IEEE fp32 без TF32); пром-числа нужно переснять для сравнения |
| B. Дефолт jax (TF32 на GPU) + фиксация устройства | Быстро | Числа привязаны к GPU; CPU-пробы несравнимы; тихие расхождения между хостами |
| C. bf16-активации осознанно (как в претрейне) | Соответствует претрейн-режиму | Меняет модель на этапе eval; требует отдельной валидации; сейчас не нужно |

## Consequences

### Positive
- Ответ модели на lint-промптах перестаёт зависеть от того, GPU или CPU; «хрупкость» r4 —
  свойство модели (недообученность на lint-находках), а не стенда — измеряется одинаково.
- Любой eval-JSON сам документирует числовую политику.

### Negative
- Снимки до 2026-12-18 (включая прод hard1/t6) на `default` — для честного сравнения их надо
  переснять на `highest` (в плане: `eval_hard1_prod.f32h.json`).
- Замедление eval на GPU (~×1,5–2 на матмультах) — приемлемо для 131 промпта.

## Reversibility

reversible: одна строка конфигурации + env-переключатель `AX_EVAL_MATMUL_PRECISION=""`.

## Допущения

```yaml
assumptions:
  - id: AS-1
    statement: "Расхождение GPU/CPU на lint объясняется числовой политикой (TF32), а не разными весами/промптами"
    kind: measurable
    source: training/results/deep1665/eval_tune1665_tokDS.f32h.json (GPU, highest; default-точность дала r4 6/16)
    threshold: { op: ">=", value: 15.0 }
    note: "r4_findings ok из 16 на GPU highest (замер 2026-12-18: 16/16 — гипотеза подтверждена)"
    review_by: 2026-12-25
  - id: AS-2
    statement: "IEEE fp32 на GPU не меняет аксиому greedy-декодирования (argmax) на r2_call/r9_contract"
    kind: measurable
    source: eval_tune1665_tokDS.f32h.json vs eval_tune1665_tokDS.reverify.json
    threshold: { op: "<=", value: 2.0 }
    note: "Δ числа верных r2+r9 (default 111/115 → highest 113/115)"
    review_by: 2026-12-25
```

## References
- `training/ax_eval.py` (eval_precision, matmul_precision в JSON), `training/probe_lint.py` (--margin),
  `training/test_ax_eval_preflight.py` (TestEvalPrecision).
- `training/results/deep1665/probe_lint_margin2.log` (логиты CPU), `eval_tune1665_tokDS.reverify.json`.
