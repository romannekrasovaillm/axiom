# ЛИНЗА 2/8 — где язык нужен: инвентарь точек свободного текста

Дата: 2026-11-22 · Кейс: `/home/roman/axiom` (AXIOM) · Харнесс: `/home/roman/archspine` (src Cargo)
Статус: generated_fact по фактам файл:строка; оценки «[inferred]» помечены.

Шкала проверяемости: **S** = схема/структура (парсится механически) · **R** = regex/fitness ·
**J** = LLM-судья по рубрике (JSON+цитата) · **N** = не проверяется (только чтение человеком).

## Сводка (11 точек)

| # | Точка | Проверяемость | Объём (факт) |
|---|---|---|---|
| 1 | ADR (docs/adr) | S+R+J | 68 (axiom) + 194 (archspine) = 262 |
| 2 | Дельта-спеки / change DELTA | R(J) | 10 спек + 10 changes (axiom) |
| 3 | Handoff: TASK/ARCHITECTURE/SPEC | S(J) | 2 пакета + 1 рабочий каталог |
| 4 | Вопросы владельцу (propose_options) | S | 0 в журналах кейса, 3 фикстуры |
| 5 | Пробелы → инбокс (survey gaps) | S | 4 вопроса (231 confirmed) |
| 6 | Ревью-вердикты рубрики | S+J | 7 ADR × 3 сэмпла = 21 прогон, 38 файлов |
| 7 | Имена/описания правил CONSTRAINTS | R+S | 60 правил (кейс), 141 (харнесс) |
| 8 | Шаблоны исполняемых правил | S+R | 18 шаблонов / 129 файлов |
| 9 | Карточки датасетов | S | 6 файлов (3 md + 1 json-двойник) |
| 10 | Отчёты аудита/дискавери по линзам | J+N | 7 линз, 38 файлов reports/ |
| 11 | Брифы субагентов, режимы, уроки LSN | N(слабо) | 10 агентов, 10 карточек режимов, 130 SKILL.md, 3 урока |

## 1. ADR — `docs/adr/ADR-NNN-*.md`
- Шаблон-генератор: `archspine/src/control/templates.rs:176` (`adr_template`); разделы — шапка `Date/Status/Модель-автор` (:186–195), `## Context`, `## Decision`, `## Alternatives Considered` (таблица Плюсы/Минусы), `## Consequences` → `### Positive`/`### Negative`, `## Reversibility` (reversible|costly|irreversible) `:218`, `## Допущения` с YAML-блоком `assumptions[]` (`id/statement/kind/source/threshold/review_by`) `:225`, `## References`.
- Образец: `axiom/docs/adr/ADR-069-…md` — ровно эти 9 заголовков (стр. 1,13,35,60,71,73,83,95,102,132), 8318 строк на 68 файлов; в `model/` — 52 карточки ADR.
- Потребители: человек; копия в handoff-пакет `adr/`; ADR Drift Monitor (`src/agentic/adr_drift.rs` разбирает `assumptions`); реестр `src/adr_registry.rs`.
- Механически: `R` — fitness `C-001/C-002/C-003` (`axiom/CONSTRAINTS.yaml:23,36,49`: `each_file_must_contain` на `## Alternatives Considered` / `### Negative` / `## Reversibility`); `S` — YAML-блок допущений; `J` — рубрика `adr_quality` (5 критериев × anchors 1/3/5, `archspine/assets/rubrics/adr_quality.yaml:7`). Уже 8/68 ADR имеют заполненные `assumptions` → пробел объёма.

## 2. Дельта-спеки — `docs/specs/*.md`, `changes/*/DELTA.md`
- Структура: `## 1. Предмет`, разделы требований, `## 5. Критерии приёмки дельты`, `## 6. Запреты` (`docs/specs/EVAL-HYGIENE.delta.md:8,12,30,36`); в change — `## Проблема`, `## ADDED`, `## MODIFIED` (`changes/mfu-55/DELTA.md:7,11,13`), формулировки EARS «When …, the … shall …».
- Потребитель: компилятор handoff — из требований строится критерий `openspec_change_requirements` (`archspine/src/handoff/mod.rs:143`, SHALL-тексты вшиваются в рубрику пакета) и SPEC.md.
- Механически: `R` — EARS-форма (`When … shall …`) + наличие секции критериев; `J` — через рубрику пакета. Объём: 10 + 10, тексты плотно-технические (лучший материал для few-shot).

## 3. Handoff-пакет — `TASK.md` / `ARCHITECTURE.md` / `SPEC.md`
- Генерация: `src/handoff/mod.rs:844` (`render_task_md`: заголовок, задача, критерии приёмки, `## План отката`, `## Финализация`, `## Контракт результата` JSON), `:74` (`SPEC_TEMPLATE` — Входы/Выходы/Структуры данных/Границы ошибок/Критерии верификации), `:106` сборка SPEC из спек архитектора, `:1356` (`render_spec_structured` — distill эпик-контекста 800–1500 токенов).
- Образцы: `.arch-handoff.stale-moe-063-20261122/{TASK.md,ARCHITECTURE.md,SPEC.md}` (SPEC — 8120 строк сборки), структура ARCHITECTURE.md — 10 нумерованных разделов (стр. 16–66).
- Потребитель: кодовый харнесс-исполнитель; затем `result.json` (`status/assumptions/open_questions/conflicts_with_prior_decisions`).
- Механически: `S` — JSON-контракт результата, guard на выходе `OutputChannel::Handoff` (`src/output_guard.rs:146`, вызов `src/handoff/mod.rs:548`); `J` — `handoff_quality` (5 критериев, anchors 1/3/5, origin: anchor).

## 4. Вопросы владельцу — `propose_options`
- Схема: `archspine/src/tools/ask.rs:123` — `question` (обязателен), `options[2..4]{label ≤5 слов, description: компромиссы/риски/стоимость}`, `recommended`, `fields[≤6]{id,label,type∈text|number|boolean|choice,unit,why}`, `critical`.
- Механически: `S` — JSON-схема + политика вовлечения ADR-140 («Автомат» → `assume_options`, `ask.rs:56`), `critical` → `HUMAN/blocked` (`:37`). Смысл description — `N`.
- Объём: в журналах кейса 0 вызовов, 3 фикстуры — тонкий слой, генерировать дешево, данных мало.

## 5. Пробелы → инбокс владельцу
- `reports/inbox/gaps.json` — схема `spine/survey-gaps/v1`, поля `section/question/owner` (4 записи: входы, модель данных, интеграции, версии платформы; confirmed=231).
- Потребитель: владелец репозитория через ревью. Механически: `S` (схема), текст вопроса шаблонный → кандидат на детерминированную генерацию из секции+факта, а не на модель.

## 6. Ревью-вердикты (комментарии ревью)
- Судья: `src/rubric/judge.rs:14,25` — промпт с маркерами изоляции текста, требование «rationale = Цитата: "…"», повтор только-JSON.
- Отчёт: `reports/rubric/ADR-069-….json` — `schema: spine/rubric-report/v1`, `weighted_total`, `verdict` (свободный текст), `scores[]{criterion_id,score,rationale,samples,stdev,flags}`; 7 ADR × 3 сэмпла, 38 файлов в `reports/`; сводки — `docs/reviews/RUBRIC-ASSESSMENT-2026-10-09.ru.md` (26 строк), `SPINE-BANK-AUDIT-…` (250).
- Механически: `S` — схема отчёта, шкала, stdev-стабильность; `J` — только при наличии цитаты (evidence_not_found счётчик). Сам `verdict` — свободный текст, проверяется лишь схемой.

## 7. Описания правил в `CONSTRAINTS.yaml`
- Формат: `id/name/type/glob/pattern/severity/scope/kind/evidence/owner/expiry/effort_hours` (`axiom/CONSTRAINTS.yaml:24-37`). Проза — `name` и `evidence`; исполняемая часть — `type`+`pattern`.
- Объём: 60 правил в кейсе (28 `command_succeeds`, 20 `must_contain`, 8 `each_file_must_contain`, …), 141 в харнессе.
- Механически: `R` по определению; мета-валидаторы кейса `tools/check_constraints_meta.py` (C-036), `tools/check_handoff_ruleset.py` (C-037). Вывод: имя правила можно писать дешёвой моделью — оно не исполняется, но читается человеком в отчёте гейта.

## 8. Шаблоны исполняемых правил (rule-templates)
- `assets/rule-templates/<id>/template.yaml`: `title`, `pattern` (свойство прозой), `match.ru/en` (словарь подбора), `properties[]`, `rule{name,type,severity,timeout_secs}` (`no-pii-in-logs/template.yaml:11-40`); API — `src/rule_templates.rs:2088` (`rule_template_list/get/install`).
- Объём: 18 шаблонов, 129 файлов (референс/нарушитель/фейки, python+java). Годится как эталон «текст → механика»: проза `pattern`/`properties` проверяема (`S`+`R`) и подбирается по `match`.

## 9. Карточки датасетов
- `docs/datasets/axiom-domain-ds-v1-card.md` (состав/доли/шарды+sha256/происхождение), машинный двойник `axiom-domain-ds-v1-card.json` (`card, components, shares, shards, plugin_allowlist`), генератор `tools/axiom_ds/card.py`; плюс `pretrain-l3-CARD.md`, `pretrain-l3-card.DRAFT.md`, `*-mix.md`, `sft-train-v12-normalized.ru.md` — 6 файлов.
- Механически: `S` — цифры/хеши сверяются с диском (пересчёт sha256 в карточке); прозаические разделы — `N`. Уже есть машинный двойник → прецедент «текст + JSON одной моделью».

## 10. Отчёты о находках (аудит по линзам, recover, survey)
- Каталог линз: `assets/audit/lenses.yaml:15-96` — 7 линз (`input/exec/authz/fs/output/runtime/supply`), поля `id/title/boundary/mandate/questions/out_of_scope/hints`; манифест `src/audit/lenses.rs:21-38`, вывод в отчёт `src/audit/render.rs`; граф — `reports/discovery/recover.md`.
- Механически: `S` — мандаты, покрытие, стартовые пути; сами находки — `J`/человек. Объём: 7 мандатов, 38 файлов reports/ — мандаты переиспользуемы, находки — almost unique.

## 11. Брифы субагентов / карточки режимов / уроки
- `src/subagent.rs:98-104`: `REPORT_RULES` (потолок 3000 символов, «находки со свидетельствами файл:строка»), `GENERAL_PROMPT` (роль фонового исследователя), лимит сообщения родителя 4000 симв. (`:91`).
- 10 агентских спек `assets/plugins/*/agents/*.md` (frontmatter `name/description/tools` + тело-инструкция, напр. `arch-core/agents/adr-reviewer.md:1-8`), 10 карточек режимов `assets/modes/cards/*.md`, 130 `SKILL.md`.
- Уроки: `.arch/lessons/ledger.jsonl` — `statement`+`signature{source,code}`+`scope` (3 записи), композиция в блок `LSN-*` системного промпта.
- Механически: только `S` (frontmatter, длина, наличие `file:line`-свидетельства). Ни один инструмент не оценивает качество брифа → **самая непокрытая точка** и одновременно самая частая (каждый субагент/режим).

## Выводы для раскладки ролей [inferred, уверенность высокая]
1. **Детерминированно, без модели** (шаблон + факты): вопросы инбокса (5), заголовки/скелет TASK.md и SPEC.md (3), машинная карточка датасета (9), имена правил из шаблонов (8), `propose_options`-структура (4).
2. **Дешёвая модель + механический контроль**: ADR-скелет и `name/evidence` правил (1,7), дельта-спеки по EARS и секциям (2), мандаты линз (10).
3. **Дорогая модель/человек**: `Context/Alternatives/Negative` ADR, эпик-контекст ARCHITECTURE.md, `verdict`/`rationale` ревью, находки аудита, брифы ролей (11) — здесь нужен судья с цитатой, иначе не отличить качество.
4. Обучающий корпус уже есть и размечен вердиктами: 262 ADR, 21 судейский прогон с `rationale`, 60+141 правил, 129 файлов шаблонов, 10 агентских брифов. Дефицит — 8/68 ADR с `assumptions`, 0 вызовов `propose_options` в журналах, 3 урока в реестре.
