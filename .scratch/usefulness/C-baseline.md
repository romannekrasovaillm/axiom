# ЛИНЗА C/8 — базовая линия: что СЕЙЧАС делает хост-модель в ArchSpine

Статус: generated_fact · 2026-11-22 · режим `design` · только чтение (записи в репо нет).
Допущение [A1]: «хост-модель» = то, что реально исполняет сессии ArchSpine на этой машине, а не то, что перечислено в примере конфига.

## 1. Какие модели обслуживают ArchSpine сейчас

- Действующий конфиг: `/home/roman/.config/arch-ml/config.toml` — `default_model = "deepseek"` (:1), `deepseek-flash` (:5), `deepseek-v4-pro` (:22), GigaChat-2-Pro/Max/3-Ultra (:39/:51/:63 — банковский контур), `glm-5.2` (:76), `glm-4.7` (:91), `glm-5.3` (:112), `glm-5.3-flash` (:133), `glm-4.5-air` (:151), `glm-4.7-flash` (:166), `k3` (:180), `k3.1-pro` (:189), `k3.1-pro-highspeed` (:198); прокси GLM `127.0.0.1:12080`.
- Публичный образец: `archspine/config.example.toml:15-224` — та же карта + `openrouter/google/gemini-4-neon` (:221-224), пресеты GigaChat с OAuth.
- Внешний «сильный» харнесс тоже на deepseek: `[harnesses.claude-code]` `--model deepseek-flash` (:318-319), `ANTHROPIC_MODEL/…SONNET_MODEL = deepseek-flash` (:346-347), роутер `127.0.0.1:18791` (:345). Anthropic-моделей в живом контуре нет.
- Журналы сессий `/home/roman/.arch-ml/sessions/*.jsonl` — **633 файла**, реплик по `"model"`: deepseek-flash **10819**, glm-5.3-flash 3656, glm-5.3 620, k3 429, k3.1-pro-highspeed 403, deepseek-v4-flash 191 → моно-культура deepseek ≈73%.
- Судейство: `/home/roman/axiom/reports/agentic/*.json` — **9/9** `judge_model == author_model == deepseek-flash`, standing «отчёта квалификации модели 'deepseek-flash' нет» (напр. `adr_quality--ADR-064-…json`), `escalation.to_human: true`.

## 2. Измеренные результаты R2/R9/R4 на этих моделях — НЕТ; что есть вместо

- Роли определены в `docs/specs/ROLES-IN-ARCHSPINE.ru.md:29,49,60` (R2 NL→tool-call, R9 отчёт по контракту, R4 ревью диффа); `docs/adr/ADR-070…md:9` — статус **Proposed**, expiry 2027-01-31 при отсутствии shadow-прогона. Shadow-прогона нет → замеров ролей на хост-моделях нет.
- Нумерация в линзах расходится: `.scratch/archspine-roles/8-acceptance.md:9-14` называет R1 tool-call, R2 ADR-черновик, R4 QA — при сравнении фиксировать схему, иначе метрики несопоставимы.
- Прямые указания, что мерить нельзя: `.scratch/archspine-roles/3-role-variants.md:138` «Нет отчёта `rubric qualify` ни для одной модели (K8) → порог „модель лучше хоста“ не измерить»; `8-acceptance.md:94` «судейство не независимо: `judge_model = author_model`» (было 7/7, сейчас 9/9).
- Годные измеренные прокси (всё — про хост-модели, не про pocket-роль):
  - `archspine/experiments/openspec-vs-spine/RESULTS.md` — 180 генераций (10 задач × 3 контекста × 3 прогона × 2 модели), t=0.7, один и тот же гейт: доля генераций с 0 error-нарушений **A 0/60, B 44/60 (73%), C 50/60 (83%)**; по моделям C: deepseek-v4-flash 24/30, glm-5.3-flash 26/30; B→C −25% при перекрывающихся bootstrap-интервалах, «преимущество C — модель-зависимое».
  - `archspine/docs/experiments/live-0.7.0.md` — малая модель Qwen2.5-3B на CPU: режим выбирается 4/4, но цепочку 4–9 шагов за 6 ходов модель не проходит; проходит только когда цепочку исполняет механика одним вызовом (`audit_run`, `discovery_run`) — native 100%; TTFT 518 c; судья 3B: допуск не выдан (human 100%, `verbosity_delta 2,01`).
  - `archspine/reports/rubric/` — 25 отчётов `adr_quality`: медиана weighted_total **4,7/5** (автор glm-5.3, судья deepseek-flash, n=16), 4,35 (Kimi Code, n=2), 4,8 (k3.1, n=2); независимый кросс-семейный судья — только 7 отчётов.

## 3. Процесс без модели: где время (измерено)

- Механика измерена напрямую: `.arch-handoff.stale-mosaic-20261012/mcp-calls.jsonl` (88 записей, `duration_ms`): `fitness_check` 407 мс (n=55), `architect_review` 311 мс, `trace_check` 9 мс, `delta_guard` 8 мс, `spine_lint` 1 мс. Проба сейчас: `spine mode status` **0,11 с**, `spine adr registry` **0,22 с** (68 записей, 59 находок).
- Механика внутри цепочки (`.arch-handoff/mode-ledger.jsonl`, 346 записей за 22.11): `significance_score` 1,4 с, `reverse_survey` 2,2 с, `constraints_harvest` 1,9 с, `discovery_run` 7,3 с, `mode_status` 2,5 с, `adr_registry` 0,8 с.
- С моделью в петле: медиана интервала между записями журнала 1,6 с (p90 12,4 с), но отдельные шаги дороги: `rubric_evaluate` **247 с** (n=4), `adr_new` 16,7 с, `write_file` 8,7 с, `subagent_wait` 8,1 с. Прогоны целиком: `design` 5 мин (цепочка неполна, native 29%), `pr_review` 4 мин (50 шагов), `reverse_discovery` 24 и 28 мин.
- Человек и шаблон: замера человеческого времени в репо **нет [gap]**; единственный след — `archspine/reports/human/` (4 ADR, один с author «claude (подготовка), решение — человек», rubric 4,9). Шаблон: пустой шаблон ADR проходит C-001/002/003/007 — ложный PASS (`8-acceptance.md:96`).

## 4. Четыре метрики базовой линии, замеряемые за день (без обучения)

| # | Метрика | Формула / оракул | Источник | Значение сегодня | Цена замера |
|---|---|---|---|---|---|
| M1 | Полнота режимной цепочки и native-доля | native-шагов / обязательных шагов; ошибок инструментов на 100 шагов | `spine mode status` + `mode-ledger.jsonl` | design 29% (2/8), reverse_discovery/pr_review 100% | 5–10 прогонов, ~2 ч, 0 USD |
| M2 | Tool-choice accuracy (прокси R2) | доменные вызовы / все вызовы; доля `parse_error` | `benchmarks/modes/sabench/eval.py` (CORE-фильтр), 4 задачи × 2 условия prereg | не прогонялось (prereg заморожен `benchmarks/modes/prereg_hashes.txt`) | 16 прогонов, 3–4 ч |
| M3 | `adr_quality` медиана с **независимым** кросс-семейным судьёй, k=3 | медиана weighted_total, доля `unstable`, `evidence_not_found=0` | `spine rubric …` → `reports/rubric/*.json` | 4,7/5 (судья deepseek-flash, 4,75–4,9 у strong-моделей) | 8 ADR × 3 сэмпла ≈ 24 вызова × 247 с ≈ 2 ч |
| M4 | Согласие отчёта с exit-кодом + 0 выдуманных ссылок (прокси R9) | доля расхождений `status` vs exit-код гейта; выдуманных `файл:строка` = 0 | `gate` exit + `mode status` + ручная сверка 10 ответов | 0 замеров; механика сверки уже есть | 1–2 ч |
| M5 (бонус) | Разделение «время модели / время механики» | сумма `duration_ms` механики vs сумма LLM-шагов | `mcp-calls.jsonl` + ledger | механика 0,001–0,4 с/шаг против 8–247 с/шаг LLM | 30 мин |

## 5. Вывод: с чем сравнивать и что уже известно

- Сравнивать нужно не с «нулём», а с тремя линиями: **L1 механика без модели** (мс и шаблоны, проходящие форму), **L2 deepseek-flash в петле** (дефолт, 73% журналов; ADR 4,7/5 при независимом судье, но 9/9 `human` при self-grading), **L3 контекст+гейт без роли** (180-ячеечный эксперимент: закрывает ~9 из 10 нарушений, C/B −25% незначимо).
- Уже известно: (а) главный эффект даёт структурированный контекст и гейт, роль — вторична и модель-зависима; (б) без независимого судьи роль не отличить от самой себя — это и есть текущая линия L2; (в) механика отвечает за 1–400 мс, поэтому полезность роли нужно мерить снижением ручных шагов и правок, а не скоростью; (г) precondition любой метрики — отчёт `rubric qualify` для хост-модели (G1/G2), иначе сравнение «pocket против хоста» не определено.

Подписи (норма «Автомат»): [A1] хост-модель = deepseek-flash (действующий дефолт + пиннинг харнесса); [A2] сравнение ролей ведём по нумерации спеки (`ROLES-IN-ARCHSPINE.ru.md`), а не линзы 8; [A3] человеческое время не замерено — считаем [gap], не выдумываем.
