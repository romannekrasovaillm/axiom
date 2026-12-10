---
title: Карта обследования (reverse discovery)
repo: jev-slm
created_at: 2026-12-10
expires_at: 2027-03-10
generator: spine survey
---

# Карта обследования: jev-slm

> Файл ПОЛНОСТЬЮ генерируется `spine survey`: повторный прогон
> перезаписывает его целиком. Человеческие/LLM-дополнения `[inferred]` —
> в соседний `survey-notes.md` (survey его никогда не трогает).
> Метки: `[confirmed]` — доказано кодом/конфигом (ссылка `файл:строка`);
> `[gap]` — пробел, нужен владелец домена. Срок годности — до
> `expires_at`, затем карту пересобирают (living-spec, не разовый аудит).

## 1. Карта компонентов и владельцев
- [confirmed] стек: Python (pyproject) (packages/data/pyproject.toml:1, packages/eval/pyproject.toml:1, packages/jev/pyproject.toml:1, packages/mcp-server/pyproject.toml:1, packages/slm/pyproject.toml:1)
- [confirmed] каталог `artifacts/` — 188 файлов (artifacts/)
- [confirmed] каталог `model/` — 72 файлов (model/)
- [confirmed] каталог `packages/` — 71 файлов (packages/)
- [confirmed] каталог `docs/` — 20 файлов (docs/)
- [confirmed] каталог `configs/` — 16 файлов (configs/)
- [confirmed] каталог `evals/` — 16 файлов (evals/)
- [confirmed] каталог `tests/` — 14 файлов (tests/)
- [confirmed] каталог `specs/` — 12 файлов (specs/)
- [confirmed] каталог `data/` — 5 файлов (data/)
- [confirmed] каталог `reports/` — 5 файлов (reports/)
- [confirmed] каталог `scripts/` — 5 файлов (scripts/)
- [confirmed] каталог `integrations/` — 4 файлов (integrations/)
- [confirmed] каталог `research/` — 4 файлов (research/)
- [confirmed] каталог `changes/` — 1 файлов (changes/)
- [confirmed] каталог `deploy/` — 1 файлов (deploy/)
- [confirmed] каталог `policies/` — 1 файлов (policies/)
- [confirmed] файлов в корне репозитория: 5 (./)
- [confirmed] коммитеры `model/`: 16	Roman Nekrasov (model/)
- [confirmed] коммитеры `packages/`: 9	Roman Nekrasov (packages/)
- [confirmed] коммитеры `docs/`: 14	Roman Nekrasov (docs/)
- [confirmed] коммитеры `configs/`: 8	Roman Nekrasov (configs/)

## 2. Точки входа (API, джобы, очереди)
- [gap] Точки входа не найдены — как с системой взаимодействуют (API, джобы, очереди)?

## 3. Модель данных (миграции, SQL)
- [gap] Миграции и SQL не найдены — где схема данных и кто владеет записями?

## 4. Интеграции (host:port из конфигов)
- [confirmed] внешний endpoint `jev-slm.local` (specs/decision-envelope.schema.json:3, specs/decision-example.schema.json:3, specs/decision-resource.schema.json:3, specs/decision-resource.schema.json:29, specs/mcp/provenance.schema.json:3)
- [confirmed] внешний endpoint `json-schema.org` (specs/decision-envelope.schema.json:2, specs/decision-example.schema.json:2, specs/decision-resource.schema.json:2, specs/mcp/provenance.schema.json:2, specs/systemone.schema.json:2)

## 5. Скрытые связи (общие таблицы, файловый обмен)
- [confirmed] общая таблица `__future__` — используется из: packages, scripts, tests (packages/data/src/data/builder.py:12, packages/data/src/data/synthetic.py:6, packages/data/tests/test_builder.py:2, packages/data/tests/test_synthetic.py:2, packages/eval/src/eval/metrics.py:2)
- [confirmed] общая таблица `data` — используется из: packages, scripts (packages/data/tests/test_builder.py:10, packages/data/tests/test_synthetic.py:7, scripts/build_decision_data.py:20, scripts/build_decision_data.py:21, scripts/generate_corpus.py:17)
- [confirmed] общая таблица `datetime` — используется из: packages, scripts (packages/mcp-server/src/mcp_server/audit.py:14, packages/mcp-server/src/mcp_server/http_api.py:16, packages/mcp-server/src/mcp_server/jsonschema_lite.py:13, packages/mcp-server/src/mcp_server/provenance.py:6, scripts/run_ablation_e1.py:30)
- [confirmed] общая таблица `eval` — используется из: packages, scripts, tests (packages/eval/tests/test_reports.py:8, packages/eval/tests/test_reports.py:9, scripts/run_eval.py:30, scripts/run_eval.py:31, tests/test_walking_skeleton.py:20)
- [confirmed] общая таблица `jev` — используется из: packages, scripts, tests (packages/jev/tests/test_calibration.py:7, packages/jev/tests/test_guard_service.py:11, packages/jev/tests/test_guard_service.py:12, packages/jev/tests/test_guard_service.py:13, packages/jev/tests/test_guard_service.py:14)
- [confirmed] общая таблица `mcp_server` — используется из: scripts, tests (scripts/run_eval.py:47, scripts/run_eval.py:48, scripts/run_eval.py:49, tests/mcp_server/helpers.py:18, tests/mcp_server/test_audit_chain.py:4)
- [confirmed] общая таблица `pathlib` — используется из: packages, scripts, tests (packages/data/src/data/builder.py:19, packages/data/src/data/synthetic.py:11, packages/data/tests/conftest.py:2, packages/data/tests/test_builder.py:5, packages/data/tests/test_synthetic.py:5)
- [confirmed] общая таблица `slm` — используется из: packages, scripts, tests (packages/data/src/data/builder.py:156, packages/data/tests/test_builder.py:11, packages/jev/src/jev/service.py:307, packages/jev/src/jev/service.py:308, packages/jev/src/jev/service.py:309)
- [confirmed] общая таблица `types` — используется из: packages, tests (packages/jev/tests/test_scoring.py:4, packages/slm/tests/test_ablations.py:8, tests/test_walking_skeleton.py:14)
- [confirmed] общая таблица `typing` — используется из: packages, tests (packages/data/src/data/builder.py:20, packages/data/src/data/synthetic.py:12, packages/eval/src/eval/metrics.py:7, packages/eval/src/eval/reports.py:11, packages/jev/src/jev/audit.py:15)

## 6. Тесты и наблюдаемость
- [confirmed] каталог тестов `docs/spec/` — 7 файлов (docs/spec/)
- [confirmed] каталог тестов `packages/data/tests/` — 3 файлов (packages/data/tests/)
- [confirmed] каталог тестов `packages/eval/tests/` — 2 файлов (packages/eval/tests/)
- [confirmed] каталог тестов `packages/jev/tests/` — 5 файлов (packages/jev/tests/)
- [confirmed] каталог тестов `packages/slm/tests/` — 5 файлов (packages/slm/tests/)
- [confirmed] каталог тестов `tests/` — 14 файлов (tests/)

## 7. Долг и трупы
- [gap] Эвристика долга ничего не нашла — есть ли мёртвый код и неиспользуемые флаги (подтвердить у владельца)?

## 8. Ограничения платформы (версии из манифестов)
- [confirmed] requires-python: requires-python = ">=3.11" (packages/data/pyproject.toml:5)
- [confirmed] requires-python: requires-python = ">=3.11" (packages/eval/pyproject.toml:5)
- [confirmed] requires-python: requires-python = ">=3.11" (packages/jev/pyproject.toml:5)
- [confirmed] requires-python: requires-python = ">=3.11" (packages/mcp-server/pyproject.toml:5)
- [confirmed] requires-python: requires-python = ">=3.11" (packages/slm/pyproject.toml:5)
- [confirmed] requires-python: requires-python = ">=3.11" (pyproject.toml:5)
- [confirmed] requires-python: requires-python = ">=3.11" (research/jev-jax/pyproject.toml:5)

## 9. Риски изменения (churn по git-истории)
- [confirmed] горячий файл `.arch-handoff/MANIFEST.json` — 9 изменений за последние ≤500 коммитов (.arch-handoff/MANIFEST.json:1)
- [confirmed] горячий файл `CONSTRAINTS.yaml` — 9 изменений за последние ≤500 коммитов (CONSTRAINTS.yaml:1)
- [confirmed] горячий файл `.arch/swarm/coordination.jsonl` — 8 изменений за последние ≤500 коммитов (.arch/swarm/coordination.jsonl:1)
- [confirmed] горячий файл `ARCHITECTURE-SPINE.md` — 8 изменений за последние ≤500 коммитов (ARCHITECTURE-SPINE.md:1)
- [confirmed] горячий файл `.arch-handoff/CONSTRAINTS.yaml` — 7 изменений за последние ≤500 коммитов (.arch-handoff/CONSTRAINTS.yaml:1)

## 10. Надёжность и масштабирование (механические признаки)
- [gap] Механических признаков не найдено — это не «надёжно»: как система ведёт себя при отказе зависимости и росте нагрузки в 10 раз (таймауты, ретраи, лимиты, нагрузочные тесты)?

