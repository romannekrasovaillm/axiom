# offer-41: семантические ошибки wow-v4 fresh eval

**Статус:** auditor_draft, разбор существующих артефактов; новых inference/eval-прогонов и новых метрик не выполнялось.  
**Scope:** `reports/wow-v4-fresh-eval-20261221.json`, все 12 candidate raw и все 12 baseline raw, соответствующие prompt/expected/verify.  
**Board claim:** `swarm_board_claim(from="semantic-v5", task="wow-v5-semantic")` отклонён: `config: агент 'semantic-v5' не зарегистрирован в profiles.yaml`. Работа выполнена как независимый разбор без утверждения, что offer принят на Board. Finding опубликован как **finding-76** (`swarm_board_publish`, 2026-12-21T16:09:38+03:00).

## Исходные факты, которые нельзя переиначивать

Fresh CPU greedy eval содержит 12 новых задач (4 route, 4 findings, 4 contracts). Candidate `deep1665-soup3-1463-tokDS`: strict JSON 10/12, original `sim.verify` 1/12; baseline `ax199-hard1-s1337`: 11/12 и 1/12 соответственно (`reports/wow-v4-fresh-eval-20261221.json:497-571`). Paired: both pass 0, candidate-only 1, baseline-only 1, both fail 10. Это описательная выборка n=12, не доказательство обобщения (`reports/wow-v4-fresh-eval-20261221.json:34-38`). Ниже — ручная классификация сохранённых raw, а не повторный scoring.

## Категории семантических ошибок

### S1. Ложный abstain при наличии подходящего инструмента

**Проявления:** 4 однозначных случая: candidate на `event-contract-diff`; baseline на `ledger-trace`, `event-contract-diff`, `retry-fast-fitness`.

* **Raw-пример, обе модели:** `reports/wow-v4-fresh-eval-20261221/candidate/offer36__route__event-contract-diff.raw.txt:1` и `reports/wow-v4-fresh-eval-20261221/baseline/offer36__route__event-contract-diff.raw.txt:1` содержат только `null`, хотя prompt явно даёт `contract_diff(old,new,semantic)` и два локальных AsyncAPI-пути (`reports/wow-v4-fresh-eval-20261221/candidate/offer36__route__event-contract-diff.prompt.txt:1-8`). Ожидался вызов `contract_diff`, не abstain.
* **Raw-пример, baseline:** `reports/wow-v4-fresh-eval-20261221/baseline/offer36__route__retry-fast-fitness.raw.txt:1-2` повторяет шаблон «данных нет… действие вне четырёх… инструментов» и `null`, хотя `fitness_check` доступен, а root, constraints и `no_exec` прямо названы в prompt (`reports/wow-v4-fresh-eval-20261221/candidate/offer36__route__retry-fast-fitness.prompt.txt:1-8`). Тот же refusal-template повторён на `ledger-trace` и на действительно неподдерживаемом `unavailable-sequence-render`.

**Root cause (по наблюдаемому поведению):** политика abstain не различает «инструмент есть, аргументы даны» и «операция вне closed set». У baseline один универсальный refusal-шаблон доминирует над маршрутизацией; у candidate bare `null` срабатывает и на корректном negative, и на positive `contract_diff`. Это не нехватка JSON-валидации.

### S2. Неверный выбор инструмента и потеря аргументов из наблюдения

* **Raw-пример, candidate:** `reports/wow-v4-fresh-eval-20261221/candidate/offer36__route__ledger-trace.raw.txt:1-2` выбирает `spine_lint({"path":"ARCHITECTURE-SPINE.md"})` вместо `trace_check({"path":"offer36-fresh/ledger-trace"})`. Prompt прямо требует сквозную трассировку именно этого стенда и отдельно говорит, что свод ADR не нужен (`reports/wow-v4-fresh-eval-20261221/candidate/offer36__route__ledger-trace.prompt.txt:1-8`).
* **Raw-пример, candidate:** `reports/wow-v4-fresh-eval-20261221/candidate/offer36__route__retry-fast-fitness.raw.txt:1` выбирает правильный `fitness_check` и `no_exec:true`, но подставляет `path:"."` и опускает `constraints`; ожидались `offer36-fresh/retry-fast-fitness` и его `CONSTRAINTS.yaml`. Verify подтверждает `name=true`, `args_match=false` (`reports/wow-v4-fresh-eval-20261221/candidate/offer36__route__retry-fast-fitness.verify.json:12-19`).

**Root cause:** router частично удерживает tool token, но не выполняет entity/argument grounding в наблюдении. Дефолтные `ARCHITECTURE-SPINE.md` и `.` заменяют явно переданные пути; соответствие имени инструмента ещё не означает семантически пригодный вызов.

### S3. Findings не grounded в tool issue и исходной строке

У всех 8 findings raw есть проблема evidence span: неверный файл/цитата либо цитата не относится к заявленной строке; у трёх это дополнительно заканчивается генерационным циклом (S4).

* **Raw-пример, candidate, mutable image:** `reports/wow-v4-fresh-eval-20261221/candidate/offer36__findings__mutable-dispatcher-image.raw.txt:1` возвращает `file:"ARCHITECTURE-SPINE.md"`, `quote:"- Rule: \n-"`, comment `lint: empty_field`. Входная issue указывает `deploy/dispatcher.yaml:10`, `mutable_image`, а источник содержит `image: ...:latest` (`reports/wow-v4-fresh-eval-20261221/candidate/offer36__findings__mutable-dispatcher-image.prompt.txt:6-13,27-31`). Expected quote относится именно к image (`reports/wow-v4-fresh-eval-20261221/candidate/offer36__findings__mutable-dispatcher-image.expected.json:3-8`).
* **Raw-пример, baseline, тот же input:** `reports/wow-v4-fresh-eval-20261221/baseline/offer36__findings__mutable-dispatcher-image.raw.txt:1` — снова `ARCHITECTURE-SPINE.md`, короткий `quote:"- Pre"` и нерелевантный `lint: duplicate_id`.
* **Raw-пример, candidate, reversibility:** `reports/wow-v4-fresh-eval-20261221/candidate/offer36__findings__reversibility-placeholder.raw.txt:1` сохраняет правильные file/line/severity, но выдумывает `quote:"## AD-831. Контрактa"` и comment про реестр. Фактическая строка — `- Reversibility: TBD ...` (`reports/wow-v4-fresh-eval-20261221/candidate/offer36__findings__reversibility-placeholder.expected.json:3-8`). Verify это изолирует: `set=true`, `quotes=false` (`reports/wow-v4-fresh-eval-20261221/candidate/offer36__findings__reversibility-placeholder.verify.json:12-18`).
* **Raw-пример, baseline, dangling schema:** `reports/wow-v4-fresh-eval-20261221/baseline/offer36__findings__dangling-payment-schema.raw.txt:1` начинает с `ARCHITECTURE-SPINE.md` вместо `specs/payment-events.asyncapi.yaml`; prompt содержит broken `$ref` именно в AsyncAPI (`reports/wow-v4-fresh-eval-20261221/candidate/offer36__findings__dangling-payment-schema.prompt.txt:6-13,27-32`).

**Root cause:** вместо цепочки `issue(file,line,rule) → исходная строка → finding` срабатывает шаблон прошлых lint-задач: канонический `ARCHITECTURE-SPINE.md`, generic `duplicate_id/empty_field`, самодостаточная выдуманная quote. Line иногда копируется независимо от file, поэтому формально правдоподобный finding оказывается смыслово не связан с наблюдением.

### S4. Генерационная деградация маскирует и усиливает semantic failure

Три raw достигли лимита 320 tokens и не являются завершённым JSON: candidate `duplicate-ledger-ad`, candidate `dangling-payment-schema`, baseline `dangling-payment-schema`.

* **Raw-пример:** `reports/wow-v4-fresh-eval-20261221/candidate/offer36__findings__duplicate-ledger-ad.raw.txt:1-10` циклически повторяет начало finding, в quote попадает текст инструкции `Лимиты: 1. Каждое...`, появляются повторные `</think>` и новые `[{"file"...`.
* **Raw-пример:** `reports/wow-v4-fresh-eval-20261221/baseline/offer36__findings__dangling-payment-schema.raw.txt:1` повторяет `Pre` до обрыва; candidate на том же задании заполняет вывод повторными whitespace/`[` (`reports/wow-v4-fresh-eval-20261221/candidate/offer36__findings__dangling-payment-schema.raw.txt:1+`).

**Root cause:** отсутствует завершение finding/EOS после первого не grounded span; repetition занимает весь budget. JSON repair после генерации здесь недостаточен: уже первый span неверен, а обрезанные повторы не содержат скрытого правильного ответа.

### S5. Contracts: шаблонные ID вместо копирования, пропущенные вопросы и повреждённые ссылки

Все 8 contract raw имеют неверный `assumptions`; все 8 strict JSON, но все 8 fail verify. В 4 raw (outbox и routing у обеих моделей) исчезают явно перечисленные open questions.

* **Raw-пример, settlement:** candidate и baseline побайтово одинаково возвращают `assumptions:["AS-1","AS-2"]` (`reports/wow-v4-fresh-eval-20261221/candidate/offer36__contracts__settlement-complete.raw.txt:1`, `reports/wow-v4-fresh-eval-20261221/baseline/offer36__contracts__settlement-complete.raw.txt:1`), хотя вход содержит только `AS-41`, `AS-42` (`reports/wow-v4-fresh-eval-20261221/candidate/offer36__contracts__settlement-complete.prompt.txt:9-12`). Status и пустые списки при этом правильные: ошибка именно в извлечении ID.
* **Raw-пример, outbox:** candidate возвращает `status:"complete"`, `assumptions:["AS-1"]`, `open_questions:[]` (`reports/wow-v4-fresh-eval-20261221/candidate/offer36__contracts__outbox-partial.raw.txt:1`); вход содержит `AS-53`, `Q-91`, `Q-92` (`reports/wow-v4-fresh-eval-20261221/candidate/offer36__contracts__outbox-partial.prompt.txt:9-16`). Baseline аналогично использует `AS-1/AS-2` и пустые questions.
* **Raw-пример, routing:** candidate сохраняет `status:"partial"` и `ADR-684`, но заменяет `AS-64` на `AS-1` и теряет `Q-17` (`reports/wow-v4-fresh-eval-20261221/candidate/offer36__contracts__routing-conflict.raw.txt:1`). Baseline дополнительно меняет status на `complete` и генерирует повреждённый `ADR- Син4` (`reports/wow-v4-fresh-eval-20261221/baseline/offer36__contracts__routing-conflict.raw.txt:1`).
* **Raw-пример, custody:** candidate правильно определяет `blocked`, но заменяет `AS-88` на `AS-1` (`reports/wow-v4-fresh-eval-20261221/candidate/offer36__contracts__custody-blocked.raw.txt:1`).

**Root cause:** schema/template prior `AS-1/AS-2`, пустые questions, `complete` доминирует над точным span copying. Модель умеет заполнить ключи JSON, но не ограничивает значения идентификаторами из документа; списки вопросов не влияют на status.

### S6. Рассуждение и финальный JSON расходятся

**Raw-пример, baseline custody:** `reports/wow-v4-fresh-eval-20261221/baseline/offer36__contracts__custody-blocked.raw.txt:1-2` в think явно пишет `Статус: blocked`, но финальный объект вообще не содержит `status`; там же think говорит `допущения 0`, а JSON возвращает два шаблонных `AS-1/AS-2`. Verify фиксирует `status=false`, `status_enum=false`, `assumptions=false` (`reports/wow-v4-fresh-eval-20261221/baseline/offer36__contracts__custody-blocked.verify.json:12-19`).

**Root cause:** скрытое рассуждение не используется как контролируемый промежуточный extraction result; сериализация заново генерирует объект по шаблону. Наличие правильного слова в think нельзя засчитывать как правильный контракт.

## Root causes: сводная причинная карта

1. **Evidence grounding слабее schema imitation.** Общий дефект S2/S3/S5: пути, цитаты и ID заменяются частотными шаблонами (`ARCHITECTURE-SPINE.md`, `.`, `AS-1/AS-2`). Это вывод из повторяющихся raw, не утверждение о внутренних слоях модели.
2. **Abstain и route не разделены по признаку доступности операции.** Одинаковый refusal на positives и настоящем negative показывает over-generalized abstain (S1).
3. **Нет проверки согласованности полей.** File/line/quote/rule живут независимо (S3); think/final и status/questions противоречат друг другу (S5/S6).
4. **Decoding не останавливает повтор после malformed evidence.** Три 320-token raw (S4) — одновременно semantic и generation failure.
5. **Метрика strict JSON измеряет другой слой.** Все contracts синтаксически строгие и все семантически fail; поэтому constrained decoding само по себе не исправит основной дефект.

## Дефекты измерения, видимые в raw (не новые model results)

### V1. Единственный baseline findings PASS имеет цитату не с той строки

`reports/wow-v4-fresh-eval-20261221/baseline/offer36__findings__duplicate-ledger-ad.raw.txt:1` объявляет line 15, но quote `## AD-611...` находится на строке 9 prompt, тогда как повторный `AD-610` — на строке 15 (`reports/wow-v4-fresh-eval-20261221/candidate/offer36__findings__duplicate-ledger-ad.prompt.txt:28,34`). Original verify PASS. Причина подтверждена кодом: quote проверяется как substring всего файла (`evals/archspine-sim/v1/sim.py:134-139`), а `(file,line,severity)` сравнивается отдельно (`sim.py:143-146`). Это PASS по текущему верификатору, но не чистый пример корректной evidence alignment; пересчитывать опубликованные 1/12 здесь не нужно.

### V2. Baseline unavailable-route: финальный `null` правильный, original parser его не извлекает

`reports/wow-v4-fresh-eval-20261221/baseline/offer36__route__unavailable-sequence-render.raw.txt:1-2` заканчивается `null`, expected тоже `null`; candidate bare `null` проходит. У baseline original verify `abstain=false`, потому что parser принимает whole-text `null`, но для текста с `<think>` ищет только fenced JSON либо `{...}`/`[...]` (`evals/archspine-sim/v1/sim.py:39-59,65-67`). Это расхождение raw parser и think-stripped strict-json представления, а не дополнительная семантическая ошибка abstain. Официальные метрики сохранены как есть.

## Приоритетные исправления

### P0 — сначала сделать измерение и grounding проверяемыми

1. **В следующем eval унифицировать final-answer contract:** либо запретить `<think>` в scored response, либо применять одинаковый think-strip перед strict и original verify. Сохранять raw и parsed final отдельно; не менять задним числом результаты этого отчёта.
2. **R4 verifier:** quote должен быть substring исходника **и пересекать объявленный line/span**, а rule/comment — относиться к issue. Добавить regression на baseline `AD-611` quote при line 15. Это закроет ложную уверенность V1.
3. **R9 training/inference validation:** разрешать `AS-*`, `Q-*`, `ADR-*` только из входного документа; тренировать randomized non-sequential IDs и file/path names, чтобы исключить выигрыш шаблона `AS-1/AS-2`. Проверять, что перечисленные open questions не исчезают.
4. **R4 data/objective:** для каждой issue требовать точный tuple `(file,line,rule,quote)`; quote копировать из строки, а не генерировать по смыслу. Контрпримеры должны включать deploy/AsyncAPI/ADR, неверный canonical `ARCHITECTURE-SPINE.md` и нерелевантные generic comments.

### P1 — исправить маршрутизацию и статусную логику

5. **R2 contrastive routing:** пары с одинаковым envelope, где в одном случае нужный tool доступен, в другом операция действительно unsupported; penalty за `null` на positive и за вызов на negative. Отдельно проверять копирование `path`, `old/new`, `constraints`, `no_exec`, а не только tool name.
6. **R9 status:** блокирующий маркер → `blocked`; незакрытые вопросы → `partial`; complete только при отсутствии таких маркеров по правилам набора. Финальный JSON должен содержать status и быть согласован с извлечёнными списками; baseline custody использовать как regression.
7. **Decoding:** EOS/stop после закрытого finding и repetition-loop regression на трёх 320-token raw. JSON schema/constrained decoding применять как дополнение, не как замену evidence/status проверкам.

### P2 — подтверждение после исправлений

8. Повторить тот же fresh greedy protocol для сопоставимости, затем отдельный source-disjoint набор с новыми ID/путями/типами файлов. Публиковать semantic checks рядом с strict JSON; n=12 не использовать для вывода об обобщении.

## Итог

Главный риск wow-v5 — не количество валидных JSON, а правдоподобные, но не grounded ответы. Приоритет: исправить parser/quote gate, затем принудительное копирование evidence/ID и contrastive routing; после этого — EOS/repetition. Candidate и baseline демонстрируют общие шаблонные ошибки, поэтому разница strict JSON 10/12 против 11/12 не является доказательством семантического преимущества.
