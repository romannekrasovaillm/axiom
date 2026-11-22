# DELTA: no-rental — отказ от аренды GPU (ADR-072)

- Дата: 2026-11-22 · Решение: `docs/adr/ADR-072-polnyy-otkaz-ot-arendy-gpu-obuchenie-tolko-na.md`
- Основание: прямое решение владельца «убираем из проекта Axiom любую аренду».

## MODIFIED

- `ARCHITECTURE-SPINE.md` AD-7 — правило «Обучение идёт на аренде и не конкурирует за Spark» заменено:
  аренда запрещена (ADR-072), Spark — единственный ресурс, сериализация через `~/gb10-shared/.locks`.
- `ARCHITECTURE-SPINE.md` AD-8 — Binds «смета ↔ аренда GPU» → «смета ↔ GPU-часы GB10»; правило
  дополнено: сметы в GPU-часах GB10 и кВт·ч, `usd_estimate = 0`, preflight аренды не применяется.
- `model/INT-001-arenda-gpu.md` — status `planned` → `deprecated` (внешней системы больше нет).
- `model/NFR-003-stoimost-etapov-obucheniya.md` — мера переписана: часы GB10 + кВт·ч вместо H800-часов
  и долларов.
- `docs/adr/ADR-004-*.md` — статус: частично замещён ADR-066/071/072 (аренда и стадийность).
- `docs/RENTAL-VAST.ru.md` → `docs/archive/RENTAL-VAST.ru.md` с баннером «историческая справка».

## ADDED

- `docs/adr/ADR-072-*.md` — решение и последствия (20B на GB10 = 81 сутки; верхняя граница 2,4B).
- `docs/archive/RENTAL-VAST.ru.md` — архив методики аренды.

## NOT IN THIS DELTA (кодовый харнесс)

Удаление `tools/vast_watchdog.py`, `tools/check_rental_block.py`, rental-ветвей в
`tools/check_budget_gate.py`, `tools/preflight.py`, `tools/pretrain_run.py` и соответствующих тестов —
отдельный handoff-пакет (код меняется только кодовым харнессом).
