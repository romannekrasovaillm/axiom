# Дельта-спека: монорепозиторий Jev+SLM (ADR-011)

## 1. Карта

```
jev-slm/                     корень; имя сохранено (D7)
  pyproject.toml                    [tool.uv.workspace] members = ["packages/*"] — контур поставки
  packages/
    slm/                            CMP: модель по конфигу, токенизатор, обучение, OpenAI-поверхность, реестр
    jev/                            DEC/Jev: скоринг, головы, калибровка, guard, конверт, аудит
    mcp-server/                     MCP-сервер: профили arch (6 tools) и advice (decide_next_step)
    data/                           сборка decision-примеров, сплиты по family_id, манифесты
    eval/                           NFR/ECE/Brier/retention/option-order → evals/*.json
  research/jev-jax/                 Axiom/JAX трек: свой lock, вне workspace, в поставку не входит
  specs/ configs/ policies/ evals/  общие контракты, конфиги, политики, форматы отчётов
  model/ docs/                      спайн-модель, ADR и спеки — общий источник истины
  integrations/gigacode/ deploy/    потребитель и требования к развёртыванию
```

## 2. Границы (проверяемые)

| Граница | Правило | Чем проверяется |
| --- | --- | --- |
| поставка ↔ исследование | `packages/**` не импортирует `research/**`; `research/**` не импортируется никем | fitness C-50…C-54 сейчас; `dependency_direction` — с первым кодом |
| чтение вероятностей | вероятность считается только в `packages/jev` | dependency_direction: импорт `numpy`-readout вне jev запрещён |
| сервер ↔ модели | `mcp-server` использует только интерфейсы бэкендов (`embedded`/`remote`) | нет импортов `packages/slm/train/**`, `packages/data/**` в сервере |
| контракты | схемы живут только в `specs/**`; копии в пакетах запрещены | ревью PR + (с кодом) правило на дубли файлов |
| два lock'а | `uv.lock` в корне и в `research/jev-jax` независимы | CI: два джоба, обновление JAX не меняет зависимости поставки |

## 3. Порядок появления кода

1. **Пакет 1 (walking skeleton)** — `packages/slm` (модель, токенизатор, обучение, реестр) + `packages/jev` (скоринг, головы, guard, конверт, аудит) + `packages/data` (билдер) + `packages/eval` (отчёты).
2. **Пакет 2** — `packages/mcp-server`, профиль `advice`.
3. **Пакет 3** — `packages/mcp-server`, профиль `arch` (6 инструментов, валидаторы, provenance, контейнер).
4. **Параллельно** — `research/jev-jax` (вариант A, абляции) со своим lock и CI; результат — рецепт и отчёт, не артефакт.

## 4. Что не делать

- Не класть код в корень `src/`: у корня нет ответственности, кроме workspace.
- Не дублировать схемы в пакетах «чтобы не зависеть от корня»: контракт один (AD-2).
- Не импортировать `research/**` из пакетов даже ради эксперимента: эксперимент ставится в research-контуре и приносит данные.
- Не вендорить форк GigaCode и Axiom: они внешние (ADR-011 D6).

## Проблема

Спека задаёт структуру монорепозитория Jev+SLM (`ADR-011`, AD-17, AD-18): один корневой `uv`-workspace (`packages/*`) как контур поставки, отдельный build-root `research/jev-jax` со своим lock'ом, пакеты по возможностям (`slm`, `jev`, `mcp-server`, `data`, `eval`) и общие контракты в `specs/**`, `configs/**`, `policies/**`, `evals/**`, `model/**`, `docs/**`. Без явных границ сервинг начинает импортировать тренировочный код, исследовательский чекпойнт или JAX-зависимости попадают в артефакт поставки, вероятность читается вне `packages/jev`, схемы дублируются в пакетах и расходятся, а внешние форк GigaCode и Axiom рискуют быть вендоренными — «монорепозиторий без границ превращается в свалку», и правила держатся только в головах.

## Критерии приёмки

1. **Корневой workspace и пакеты.** `pyproject.toml` объявляет `[tool.uv.workspace]` с участниками `packages/*` — fitness `workspace_declared` (C-52); у каждого пакета есть `packages/*/pyproject.toml` (`every_package_is_a_manifest`, C-50) и `packages/*/README.md` со строкой «Стек:» (`every_package_documents_stack`, C-51); наличие спеки — `monorepo_layout_spec_present` (C-54).
2. **Отдельный build-root исследования.** `research/jev-jax/pyproject.toml` существует и не входит в корневой workspace — fitness `research_track_has_own_build_root` (C-53); конфигурация workspace в `pyproject.toml` не перечисляет `research/jev-jax` (тест/ревью, отдельного fitness-правила на исключение нет).
3. **Граница поставка ↔ исследование.** `packages/**` не импортирует `research/**`, схемы не копируются в пакеты — тест `tests/test_walking_skeleton.py::test_monorepo_boundaries`; собственное правило `dependency_direction` в `CONSTRAINTS.yaml` до сих пор не заведено (спека §2 говорит «с первым кодом») — проверка отсутствует, владелец архитектор; поле `evals/nfr-report.json#/boundary_violations` (ADR-011 AS-2) в отчёте отсутствует.
4. **Чтение вероятностей только в `packages/jev`.** Запрет `numpy`-readout вне `jev` и импортов `packages/slm/train/**`, `packages/data/**` в `mcp-server` — правило `dependency_direction` не заведено, отдельного теста нет: проверка отсутствует, владелец архитектор; косвенно границы зафиксированы в `tests/test_walking_skeleton.py::test_monorepo_boundaries`.
5. **Контракты только в `specs/**`.** Копии схем в пакетах отсутствуют — `tests/test_walking_skeleton.py::test_monorepo_boundaries` (проверяет отсутствие `*.schema.json` под `packages/**`); fitness `schemas_present` (C-20) проверяет наличие `specs/systemone.schema.json`; отдельного правила на дубли файлов нет — проверка отсутствует, владелец архитектор.
6. **Два независимых lock'а и CI.** В репозитории корневой `uv.lock` отсутствует, `evals/determinism-report.json#/stack` фиксирует `uv_lock_present: false` и `lock_source: evals/environment.lock (pip freeze snapshot)`; отдельных CI-джобов на поставку и JAX-трек нет — проверка отсутствует, владелец архитектор/эксплуатация; покрытие зависимостей локом — поле `evals/nfr-report.json#/lock_coverage_pct` (100.0).
7. **Общие каталоги контрактов и артефактов.** `ARCHITECTURE-SPINE.md`, `docs/adr`, `specs/`, `configs/`, `policies/`, `evals/` присутствуют — fitness `spine_present` (C-15), `adr_dir_present` (C-16), `schemas_present` (C-20), `decision_spec_present` (C-17), `component_spec_present` (C-18), `nfr_spec_present` (C-19); тест `tests/test_walking_skeleton.py::test_fitness_constraints_pass` (реестр правил PASS).
8. **Запреты §4.** Отсутствие кода в корне `src/` (в репозитории корневого `src/` нет — сверка структуры), дублей схем и vendoring форка/Axiom — автоматической проверки нет: проверка отсутствует, владелец архитектор; отсутствие vendoring подтверждается `tests/test_walking_skeleton.py::test_monorepo_boundaries` лишь косвенно (импорты `research`).

## Риски

| Риск | Последствие | Способ обнаружения | Владелец |
| --- | --- | --- | --- |
| `packages/**` импортирует `research/**` или исследовательский чекпойнт попадает в артефакт | артефакт поставки загрязняется исследовательским кодом/JAX-зависимостями, воспроизводимость ломается (AD-17) | тест `tests/test_walking_skeleton.py::test_monorepo_boundaries`; поле `evals/nfr-report.json#/boundary_violations` (ADR-011 AS-2) отсутствует — проверка отсутствует; отдельного `dependency_direction` в `CONSTRAINTS.yaml` нет | архитектор |
| Чтение вероятностей вне `packages/jev` или дублирование схем в пакетах | расхождение контрактов и train/serve skew | `tests/test_walking_skeleton.py::test_monorepo_boundaries` ловит только копии `*.schema.json`; импорт readout вне `jev` не проверяется — проверка отсутствует | архитектор |
| Обновление JAX-трека ломает зависимости поставки (общий lock/CI) | сборка поставки перестаёт воспроизводиться, релиз блокируется | в репозитории нет корневого `uv.lock` и раздельных CI-джобов (`evals/determinism-report.json#/stack.lock_source`), `evals/nfr-report.json#/ci_blocking_minutes` отсутствует — проверка отсутствует | архитектор |
| Vendoring форка GigaCode/Axiom или плоский `src/` в корне | сопровождение чужого upstream, неотслеживаемая дельта, размытые границы | ревью структуры репозитория и `git ls-files`; автоматической проверки нет — проверка отсутствует | архитектор |
| Рост времени проверки поставки из-за второго стека (ADR-011 AS-1) | JAX-трек тормозит или блокирует релиз поставки | замер `evals/nfr-report.json#/ci_blocking_minutes` (порог ≤ 15, поле в отчёте отсутствует) — проверка отсутствует | эксплуатация |
