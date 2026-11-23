# Прототип AXIOM-arch в ArchSpine: что показываем, как и чем это проверяется

- Дата: 2026-11-23 · Решения: `ADR-074` (срез), `ADR-075` (интеграция) · Дельта: `changes/3day-slice/DELTA.md`
- Диаграмма: **[`diagrams/axiom-3day-slice.html`](diagrams/axiom-3day-slice.html)** (IR: `diagrams/axiom-3day-slice.architecture.json`)
- Ранбук прогона: `docs/RUNBOOK-3DAY.ru.md`

## 1. Короткая формулировка

**Прототип — это не «чат с моделью».** Это три проверяемых факта, показанных в ArchSpine:

1. **Своя модель обучена с нуля и жива:** чекпоинт `axiom-slice-sft` (199,46M total / 42,79M active, vocab 48K) отвечает через OpenAI-совместимый endpoint `http://127.0.0.1:8099/v1`.
2. **Две роли проверены механикой, без судьи-LLM:** R9 (отчёт по контракту результата, `status` ↔ exit-код) и R4 (ревьюер диффа с `finding_id` и цитатой-подстрокой).
3. **ArchSpine ходит в неё как в обычного провайдера** — записью `[models.axiom-pocket]` в конфиге, без правок Rust (ADR-075), и оставляет кассету shadow-прогона.

## 2. Что видно на экране (сценарий 10 минут)

| шаг | действие | что должно быть видно | артефакт-доказательство |
|---|---|---|---|
| 1 | открыть `docs/diagrams/axiom-3day-slice.html` | конвейер S0-lite → S2 → SFT → сервер → ArchSpine; гейты A1–A10; честные границы | диаграмма (SHA-256 в receipt) |
| 2 | `curl -s http://127.0.0.1:8099/v1/models` | `axiom-arch-slice` в списке | лог сервера |
| 3 | `curl` R9-запрос с журналом шагов | JSON из 4 полей, `status` совпадает с exit-кодом | `evidence/3day-slice/acceptance.json` |
| 4 | `spine models` | провайдер `axiom-pocket` в реестре | вывод CLI |
| 5 | shadow-прогон | журнал шагов ArchSpine + кассета | `evidence/3day-slice/archspine-cassette/` |
| 6 | сравнение с хост-моделью | `pass@1` и Δ на одном наборе, 0 ложных `complete` | `evidence/3day-slice/shadow-report.json` |

## 3. Подключение (одна запись, откат — удаление)

```toml
[models.axiom-pocket]
base_url = "http://127.0.0.1:8099/v1"
model = "axiom-arch-slice"
api_key_env = "AXIOM_POCKET_KEY"   # значение не проверяется; поле нужно схеме
max_tokens = 1024
timeout_secs = 120
context_limit = 8192
```

Почему так, а не патчем ArchSpine: `LlmRegistry::build` (`~/archspine/src/llm.rs:556-580`) отправляет неизвестные имена в generic OpenAI-compat; мост `tools[] ↔ <tool_call>` живёт в нашем сервере. Правки `kind="pocket"` и `seed` в Rust остаются нужны для автономного режима (ADR-070 п.5), но не для прототипа.

## 4. Роли: что именно принимается и чем

| роль | вход | выход | механический оракул | порог |
|---|---|---|---|---|
| **R9** | журнал шагов + машинные вердикты ≤3K | `{status, assumptions, open_questions, conflicts_with_prior_decisions}`, `status ∈ complete\|partial\|blocked` | JSON-схема; `status` = вывод из exit-кодов; ссылки на шаги существуют | ≥95% валидных; **100%** согласие; **0** ложных `complete` |
| **R4** | машинные находки + hunks ≤4K | `[{finding_id,file,line,quote,ru_comment,severity}]` | `finding_id` ∈ отчёт; `quote` — строгая подстрока hunk ≥20 симв.; `ru_comment` ≤200 | ≥90% покрытие; **100%** id и цитат |
| **R2** (диагностика) | реплика ≤400 + 5 схем | `{name,arguments}` или `null` | keyword-база, n=150, 2 SE | ≥80% — **цель полного прогона**, в срезе не заявляется |

Контракт формата один: `docs/specs/role-sft-v1.schema.json` (AD-14). Судья-LLM в приёмке не участвует (AD-2).

## 5. Что честно **не** доказывает прототип

- **Эрудицию и русский язык как знание:** 150M токенов на 199,5M параметров ≈ 0,75 токена/параметр — модель учит формат и структуру, не «толкового архитектора».
- **Масштабную ось и сравнение с K3:** снято ADR-073; срез не несёт сравнительных заявлений (AD-1).
- **R2 как роль и tool-call в автономном цикле:** без constrained decoding и правок Rust это диагностика, не приёмка.
- **Long-context:** 8192 токена; 64K — предмет полного прогона.
- **Публикацию весов:** приватный контур, `LICENSE.banking`; публикуются код, метрики и карточки без текстов.

## 6. Как это превращается из «демо» в «роль в цикле»

1. Срез закрыл A1–A10 → решение владельца: **assist** (роль в `auditor_draft`, человек подтверждает) или **офлайн**.
2. Assist требует: правки ArchSpine `kind="pocket"` + `seed` (ADR-070 п.5), кассету ≥1 недели, 0 ложных `complete` на всём наборе, non-inferiority хосту (δ=10 п.п.).
3. Только после этого — полный прогон 2,4B (ADR-071/074) с той же схемой ролей и тем же оракулом; формат данных и приёмки не переделывается.

## 7. Ссылки

- `docs/adr/ADR-074-3-dnevnyy-srez-axiom-arch-poleznost-ranshe.md` — объект, бюджет, стоп-условия
- `docs/adr/ADR-075-vstraivanie-pocket-modeli-v-archspine-cherez.md` — интеграция без правок Rust
- `changes/3day-slice/DELTA.md` — контракты, команды, приёмка A1–A10, rollback
- `docs/RUNBOOK-3DAY.ru.md` — почасовой прогон и диагностика сбоев
- `docs/specs/role-sft-v1.schema.json` — единственный контракт формата ролей
- `docs/reviews/USEFULNESS-ASSESSMENT-2026-11-22.md` — почему R9/R4, а не R2
