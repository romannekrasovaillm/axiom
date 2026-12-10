# research/jev-jax — исследовательский трек Axiom/JAX (ADR-010, ADR-011)

Претрейн causal transformer (KDA/MLA/LatentMoE), вариант A (decision SFT после претрейна) и вариант B
(decision в data mix), абляции: размер модели, доля decision-данных, hard/soft targets, letter/bracket
против canonical_choice, full FT против LoRA. Считаются accuracy, ECE, Brier, retention, option-order delta.

**В поставку не входит.** Отдельный lock (не member workspace), отдельный CI-джоб, свой стек (JAX).
Обмен с packages/** — только через файлы: данные по `specs/decision-example.schema.json`, рецепт и отчёт.
Перенос архитектуры в контур поставки — отдельный ADR с пересчётом бюджета AD-1 и проверкой ARM64.
