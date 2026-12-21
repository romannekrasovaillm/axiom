# WOW v5 — независимый архитектурный контроль fresh A/B v4

**Статус:** auditor_draft / independent review, offer-42.  
**Вход v5:** Board `offer-40…42` (`.arch/swarm/board.json:1762-1802`); отдельного документа плана или результатов v5 во входах не было.  
**Метод:** прочитаны Board, summary, dataset/builder/runner, все 24 raw/verify-записи и provenance v4. Fresh inference не повторялся. Исходным `sim.verify` независимо перепроверены все 24 сохранённых raw; дополнительно сверены SHA-256 prompt/raw/expected. Совпадение: candidate **1/12**, baseline **1/12**, расхождений verdict/checks/hashes **0**. Это перепроверка сохранённых артефактов, не новый эксперимент.

## Executive verdict

v4 — полезный отрицательный результат с воспроизводимым L1-scoring, но не доказательство generalization, эквивалентности моделей или end-to-end tool use. План v5 движется в правильную сторону (новые fixtures, gold-check, разбор ошибок), однако `n≥24 + exact overlap=0 + gold=100%` проверяет **строительство набора**, а не качество модели. В offers 40–42 также нет отдельного fresh A/B inference после заморозки набора. До исправления протокола нельзя превращать v5 в новую победную историю.

## Сильные наблюдения

1. **Свежий отрицательный результат подтверждается первичными raw, а не только summary.** Candidate и baseline проходят по 1/12, `both_fail=10`, discordant=1:1 (`reports/wow-v4-fresh-eval-20261221.json:497-572`). Единственный pass candidate — `null` на задаче, где abstain и является эталоном; положительных route/findings/contracts у candidate нет (`candidate/offer36__route__unavailable-sequence-render.raw.txt:1`, соответствующий `.verify.json:9-18`). Единственный pass baseline — конкретная finding с корректными quote/set (`baseline/offer36__findings__duplicate-ledger-ad.verify.json:9-22`). Поэтому fresh-сигнал candidate слабее, чем внешне одинаковый счёт 1:1.

2. **Метрика `strict_json` не означает schema-valid.** Она проверяет лишь полный `json.loads` после think-stripping и top-level type, но не обязательные поля (`run_fresh_eval.py:131-142`). В baseline `custody-blocked` поле `status` вообще отсутствует, однако `strict_json=true`; verifier справедливо даёт `status=false`, `status_enum=false` (`baseline/offer36__contracts__custody-blocked.raw.txt:1-2`, `.verify.json:9-17`). Публиковать 10/12 и 11/12 как процент валидных контрактов нельзя.

3. **Все 24 fresh-вердикта — L1, не исполнение инструментов.** Runner вызывает `ORIGINAL_SIM.verify(..., None)` (`run_fresh_eval.py:240-247`); L2 в исходном verifier возможен только при переданном MCP (`evals/archspine-sim/v1/sim.py:80-92`). Независимый пересчёт дал только `level=L1`. Следовательно, доказаны сверка ответа с gold/grammar и цитатами fixture, но не фактический вызов инструмента, его побочные эффекты или end-to-end успех.

4. **Формат, truncation и семантика смешаны в текущем failure count.** Все три non-strict ответа достигли ровно 320 tokens и имеют JSONDecodeError: candidate — 2 findings, baseline — 1 (`candidate/offer36__findings__duplicate-ledger-ad.verify.json:9-18`, `candidate/offer36__findings__dangling-payment-schema.verify.json:9-18`, `baseline/offer36__findings__dangling-payment-schema.verify.json:9-18`). Обратный пример: обе модели на `outbox-partial` вернули parseable JSON со `status=complete`, тогда как gold — `partial`, `AS-53`, `Q-91/Q-92` (`candidate/...outbox-partial.raw.txt:1`, `.expected.json:2-10`). Это уже семантическая ошибка, а не JSON-проблема.

5. **Source-disjoint доказан только в узком exact-смысле.** Аудит честно ограничивает вывод отсутствием exact ID/source/fixture/normalized-full-prompt overlap и прямо отказывается от вывода об отсутствии semantic near-duplicates (`dataset_audit.json:47-57`). Один builder создаёт prompt, gold и fixtures (`build_fresh_tasks.py:33-48,65-103`). Это хороший самопроверенный synthetic set, но не независимый внешний holdout; gold 12/12 проверяет согласованность задачи с verifier, не качество модели.

6. **Provenance-hardening v4 — сильный, но другой evidence track.** Его positive/negative controls относятся к шести `wow-strong-examples` и fixture `/tmp/archspine-sim-v1`, а hashed model manifest — `ax199-soup3-s1337-tokDS`, не к двум fresh-arm (`reports/wow-v4-repro-hardening.json:27-38,56-100,123-147`). Он подтверждает scoring/provenance выбранных примеров, но не fresh inference, не свежие 12 задач и не training rerun. Сводный документ это ограничение корректно признаёт (`reports/axiom-architect-wow-v4-20261221.md:123-138`).

7. **Finalize пока не является самостоятельным аудитом raw.** Он читает сохранённые `*.verify.json` и агрегирует их verdicts (`run_fresh_eval.py:281-329`), затем хеширует dataset/fixtures/code, но не пересчитывает verdict из raw и не сверяет prompt/raw/expected hashes (`:330-346`). Мой пересчёт расхождений не нашёл, однако v5 должен делать эту проверку штатно и fail-closed.

8. **Wall-time двух arms нельзя сравнивать как производительность.** Интервалы candidate `11:17:04–11:37:14` и baseline `11:22:29–11:42:59` перекрываются (`candidate/summary.json:45-47`, `baseline/summary.json:45-47`); оба используют один CPU backend и общий cache path (`*/environment.json:7-27`). На correctness это не опровержение, но timing включает contention/compile и не является изолированным benchmark.

## Улучшения протокола

1. **P0 — добавить отдельный offer на fresh A/B v5.** Сначала независимый автор замораживает dataset+fixtures+gold+SHA; затем другой исполнитель запускает обе arms. До прогона опубликовать model/tokenizer/code SHA, prompt envelope, prefill, token budget, primary metric и запрет tuning на test. В текущих offers 40–42 такого исполнения и acceptance-гейта нет (`.arch/swarm/board.json:1762-1802`).

2. **P0 — разделить четыре метрики.** Публиковать `json_parseable`, `schema_valid` (required/types/additionalProperties), `semantic_verify_L1`, `executed_verify_L2`; основной результат — заранее выбранная конъюнкция, а не наиболее красивое число. Для route отдельно считать correct call, false abstain, false tool call; для findings — exact set/quote/line/severity; для contracts — status и каждый ID-set. `strict_json` переименовать или заменить настоящей JSON Schema validation.

3. **P0 — сделать cap-hit отдельным fail-closed классом.** Сохранять EOS/stop_reason и `hit_token_cap`; primary score не реанимировать обрезанный ответ, но failure analysis обязан отличать truncation от semantic error. Увеличение 320 допускается только как заранее объявленный sensitivity на dev или новом замороженном прогоне, не как подбор удачного test-rescue.

4. **P0 — независимость и мощность набора.** `n≥24` оставить лишь smoke/build milestone. До test рассчитать n по минимально значимой paired Δ и числу discordant pairs; статистику вести по независимым document/source clusters, с paired CI. Добавить lexical near-dup (shingles), adversarial semantic review и cluster-disjoint split против train/dev/calibration/v4. Exact overlap и gold=100% необходимы, но недостаточны (`offer-40`, `.arch/swarm/board.json:1762-1774`).

5. **P1 — проверять сам fresh pipeline.** Finalize должен заново читать dataset, raw/prompt/expected, проверять их SHA, уникальность task_id/model_key, соответствие model/config/tokenizer и повторно вызывать pinned verifier. Negative controls перенести на fresh suite: raw/expected/fixture corruption, stale model SHA, duplicate/missing row, cap truncation. Любое расхождение — `INCOMPLETE/FAIL`, а не агрегация старого verdict.

6. **P1 — добавить настоящий L2 для route.** В изолированных fixtures исполнить выбранный MCP tool и сравнить замороженный нормализованный результат/error; отдельно проверить запрет сети/записи. Для findings/contracts сохранить L1, но не называть весь suite end-to-end. Это закроет разрыв между «правильным JSON о tool call» и «рабочим tool use».

7. **P1 — не смешивать качество и причинность.** Текущие arms различаются checkpoint и tokenizer (`run_fresh_eval.py:40-60`), а fresh использует empty prefill (`:62-64`); исторический/cascade протокол иной. Для claim о вкладе SFT/tokenizer/prefill нужны matched ablations на dev, затем один frozen test. Если важна скорость — отдельный последовательный isolated benchmark с warmup, без перекрытия arms, и стоимость accepted task, а не текущие wall_s.

## Запрещаемые claims

До появления новых независимых данных запретить формулировки:

- «candidate лучше baseline», «модели эквивалентны» или «generalization доказана/опровергнута универсально»: n=12, discordant=1:1, вывод только об отсутствии обнаруженного преимущества на этом suite.
- «candidate решает fresh route/tasks»: его единственный pass — корректный abstain; положительных решений нет.
- «historical 98,47% — ожидаемое fresh quality» и, наоборот, «fresh 8,33% доказывает бесполезность SFT»: это разные распределения и протоколы.
- «strict JSON 83/92%» как «schema-valid», «готовность API» или «production readiness».
- «original verifier подтвердил end-to-end tool execution»: фактически все fresh verdicts L1 с `mcp=None`.
- «exact overlap=0 доказывает отсутствие утечки/semantic near-duplicates» или «это внешний независимый holdout».
- «все failures семантические» либо «достаточно увеличить token budget»: три failures являются cap-hit, остальные имеют разные причины.
- «fresh A/B доказывает вред/пользу tokenizer, soup3, KDA/MLA/AttnRes/prefill»: matched ablations нет.
- «repro-hardening воспроизвёл fresh generation/training или защитил fresh suite всеми negative controls»: это отдельный scoring-track.
- «n=24 и gold=100% в v5 обеспечат статистически значимое улучшение»; «текущие wall_s доказывают скорость/экономию».

## Приоритетный выход v5

Допустимый результат v5: frozen independent dataset → полный fresh A/B обеих arms → schema/L1/L2 и cap/failure matrix → paired cluster CI → опубликованные raw+hashes+negative controls. Даже улучшение после этого следует называть результатом **на названном suite и decode profile**, не общей архитектурной способностью или production approval.

## Board

- Claim `architect-v5` / `wow-v5-architecture`: **отклонён** — `config: агент 'architect-v5' не зарегистрирован в profiles.yaml`. Работа продолжена по явному назначению родителя; profiles/Board вручную не изменялись, успешный claim не заявляется.
- Опубликован **finding-75** с evidence `file:reports/wow-v5-architect-review.md` (`2026-12-21T16:08:53+03:00`).
- Опубликован **announce** «offer-42 / finding-75: независимый WOW v5 architecture review опубликован» (`2026-12-21T16:09:00+03:00`); отдельный числовой id Board для announce не возвращает.
