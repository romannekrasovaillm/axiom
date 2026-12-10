# Дельта-спека: монорепозиторий Jev+SLM (ADR-011)

## 1. Карта

```
slm-components/                     корень; имя сохранено (D7)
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
