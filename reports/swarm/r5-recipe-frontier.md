# Looped Axiom R5 × Dory/frontier: что даст качество за малый бюджет

Статус: **generated_fact / auditor_draft**; выводы и приоритеты — **[inferred]**. Срез кода: `/home/roman/axiom-r5`, `feat/looped-r5`, HEAD `15d62b70` (2026-12-20). Код, конфиги, данные и артефакты не менялись; GPU/обучение/тесты не запускались.

Ключ ссылок: `net/`, `tools/`, `docs/` — в R5 на указанном HEAD; `plan.yaml` и `looped-r5/` — `/home/roman/archspine-axiom-test/looped-r5/`; `agents/` — `/home/roman/jev-slm/artifacts/axiom-dory-production/agents/`; `support-colleague-looped-axiom.md` — `/home/roman/jev-slm/reports/swarm/`; `frontier note` — `/home/roman/.arch-harness/state/attachments/s1/2-Axiom_nGPT_Looped_2026-12-20.md.txt`.

## Короткий вердикт

Старые Dory-обзоры нельзя переносить на R5 буквально: три их `BLOCK` уже закрыты **в коде** — вторая boundary norm, SFT loop-mixture, Recall/cross-loop AttnRes. Но закрыты не качество и не serving. Главная ошибка сейчас — запустить всю матрицу B/C/D/F без gradient-matched контроля: Recall/AttnRes принудительно включают full BPTT, а простой повтор F остаётся на TBPTL-1. Поэтому D−F смешает эффект Recall с эффектом другого градиента (`net/model.py:793-795`, `:1045-1052`; `plan.yaml:39-43`).

**Приоритет [inferred]:** (1) Recall-only с контролем full-BPTT и дешёвой TBPTL-1 копией, без AttnRes; (2) промежуточная output-norm на том же градиентном пути; (3) fixed-k2 против 50/50 mixture. AttnRes, KDA-only, difficulty-RLVR и aux-loss — только по условию. nGPT-с-нуля, FP4/QAD, self-speculative, 256K и last-loop KV не являются ближайшими способами получить качество 199M за малый бюджет.

## Два блокера до траты GB10

1. **Parity не переносится на текущий HEAD.** PASS в `artifacts/axiom-dory-production/full-scale-parity.json:3-5,28,43` относится к `574855dd`, `actual_loops=1`; этот commit не является предком `15d62b70`. Decode-fix `f2795756` — предок R5, но Recall/AttnRes в decode специально не реализованы (`net/model.py:754-760`). Нужен новый k=1 parity и full-forward k=2 contract именно на запускаемом SHA.
2. **Mirror dev/test ещё не независимы от SFT.** Манифест построен из всех 300 записей `train.jsonl` (`looped-r5/mirror/manifest.json:3-19`), пары разбиты на dev/test=785/239 по `source_file` (`:83-85`, `:1782-1794`), а mapping покрывает все 123 файла: 98 dev + 25 test, **train=0**. Если обучать на `r5_train.jsonl`, это transformed-train, а не held-out; просто исключить dev+test нельзя — исходного train не останется. До quality-запуска нужен новый обучающий корпус из непересекающихся источников либо честная train/dev/test пересборка с соответствующим `r5_train`; test 239 не открывать для выбора рукояток. До исправления mirror допустим только как leakage-matched sanity, не как доказательство качества. `plan.yaml:33` ещё ошибочно говорит `closed_test: not-built`, а `plan.yaml:73` противоречит `:23` по TBPTL — план надо версионировать с фактическим run-config, не полагаться на старые поля.

## Реальная карта ног recipe

Легенда: **implemented** — код есть на HEAD, качество не доказано; **primitive** — локальный механизм есть, сквозной корректности/интеграции нет; **missing** — в текущем HEAD нет пригодной реализации.

| Нога | Статус на R5 | Что это значит для 199M/GB10 |
|---|---|---|
| 2/4/2 shared core, anchor reinjection, elastic sampler, TBPTL-1, last-loop CE | **implemented** | Основа уже есть (`net/model.py:693-730`; `net/loop_sampler.py:78-94`). Не тратить время на вторую реализацию; качество k>1 ещё не показано. |
| Looped masked SFT с k на микробатч | **implemented** | Старый `BLOCK` устарел: `loops` реально входит в loss/JIT и в каждый микробатч (`tools/run_sft_smoke.py:1665-1687`, `:1751-1783`), токенные доли журналируются (`:1826-1863`). GB10-quality и полный pytest текущего SHA не подтверждены; поддержка коллеги прямо фиксирует этот пробел (`support-colleague-looped-axiom.md:18-25`). |
| Recall α=0.5 | **implemented** | Самая дешёвая содержательная ветка (`net/model.py:919-928`), но full BPTT навязан (`:793-795`). **Missing:** F-full контроль и Recall+TBPTL-1 с detach предыдущего состояния. |
| Cross-loop AttnRes | **implemented** | Сводка первого прохода добавлена (`net/model.py:931-952`), но это второй по сложности механизм и тоже full BPTT. Не запускать до сигнала Recall-only; иначе невозможно дешево локализовать выигрыш. |
| Dory вторая norm `s_t=N(F(u_t))` | **implemented / primitive serving** | `boundary_norm=intermediate` нормирует только промежуточные выходы (`net/model.py:953-954`), k=1 не меняется. Decode при k≥2 расходится по документированному дизайну (`:705-711`, `net/config.py:130-137`): исследовать можно только full-forward, не serving. |
| Frontier L2 после Recall | **не отдельная новая нога** | При α=0.5 `u=.5(s+x)`; повторная anchor-нормировка `u·‖x‖/‖u` возвращает направление legacy `N(s+x)`, то есть стирает Recall. Код правильно не делает это на входе (`net/model.py:919-928`). Не покупать ложный «L2 arm»: тестировать именно output-norm выше. |
| LoopFormer shortcut CE | **primitive для R5, off** | Aux CE есть в model (`net/model.py:713-722`, `:880-906`), но masked-SFT loss не передаёт `collect_aux_loss` (`tools/run_sft_smoke.py:1766-1783`): включения флага недостаточно. Frontier рекомендует его лишь когда длинная траектория полезна, а короткий выход деградирует (frontier note `:70-77`). Это repair-эксперимент при B1−A<−1 п.п. после отдельной wiring-проверки, не основная серия. |
| State/MoE диагностика | **primitive** | `eval_looped_k.py` измеряет CE и секунды (`:136-175`), но не `‖s_t‖/‖x‖`, `‖s2−s1‖`, cos и смену top-1. Эти поля обязательны для выбора norm/KDA-only; иначе архитектурные выводы гадают по одному CE. |
| Difficulty-aware loops | **primitive** | Функция есть (`net/loop_sampler.py:117-150`), но ties получают разные q из-за сортировки `(rate,index)` — ровно дефект из Dory-review (`agents/01-full-recipe-review.md:34`). Live fixed-k RLVR/actual-k в R5 не интегрированы; cassette/mock не считать обучением (`agents/04-rlvr-serving.md:20-31`). Не small-budget путь. |
| Fixed-k2 SFT как контроль mixture | **missing как экспериментальная ветка** | sampler позволяет `[2]`, но текущая матрица сравнивает A(k1) с mixture-ветками и не отделяет ценность смеси от постоянного k2 (`plan.yaml:35-46`). Это почти бесплатный недостающий arm. |
| MixerLoop: повтор KDA при однократном MoE/MLA | **missing** | Единственная интересная следующая efficiency-нога: frontier сообщает 41,5% прироста полного повтора при −45,9% projection FLOPs на 110M (frontier note `:86-90`). Но качество full-core у Axiom ещё не доказано, поэтому сначала сигнал, потом 1–2 дня кода; reuse top-1 routing отдельно и только по диагностике. |
| QAD/weight-only PTQ, self-speculative, prefix cache | **missing / substrate only** | STE≠QAD; нет masked full-vocab KL, draft/verify и prefix reuse (`agents/01-full-recipe-review.md:38-45`). Они восстанавливают качество после квантования или ускоряют serving, но не дают ближайшего BF16 R5-win. |
| Полный nGPT, NVFP4, FLT, PLT, 256K | **не для этого бюджета** | Нужны новая параметризация/обучение с нуля, иная аппаратная экономика или нерелевантный узкому R5 контекст. Границы подтверждены и Dory-review (`agents/01-full-recipe-review.md:28-29,38-46`), и поддержкой коллеги (`support-colleague-looped-axiom.md:58-59`). |

## Общий протокол трёх экспериментов

Это **одно-seed screening-окно (1337)**, не финальный Positive. Все ветки: один pre-R5 checkpoint, порядок документов, effective batch, supervised target tokens, LR schedule и BF16/QAT; оценка k=1/k=2 одним full-forward без KV. Сначала 8 correctness + 32 measured steps на путь с `block_until_ready`; смета ниже использует исторический сценарий 405 tok/s: A64=1.44 ч, mixture64=1.80 ч, fixed-k2 64≈2.16 ч (`plan.yaml:54-60`; frontier note `:173-185`). Фактический профиль заменяет смету до старта. 24 ч ADR-078 свободными не считаются.

Главная screening-метрика **после устранения блокера 2** — полностью верные непересекающиеся с обучением **dev** mirror-пары до verifier; дополнительно paired logprob margin на зеркальных вариантах, k1 non-inferiority, invented IDs=0, coverage≥0.9, время/память. Текущий dev на transformed-train для quality-решений не используется. Финальный критерий остаётся прежним: +3 п.п. к A+ с нижней 95% CI>0 и B1−A с нижней границей ≥−1 п.п.; для него нужны новый независимый test и 3 paired seeds (`plan.yaml:47-53`). Любые NaN/Inf/QB-NaN, future-token leak, k1 parity failure, OOM или превышение cap — немедленный стоп.

### Эксперимент 1 — Recall: отделить связь от full BPTT, AttnRes не включать

**Зачем:** это самый дешёвый способ проверить главную гипотезу и одновременно убрать скрытый множитель цены. Два последовательных этапа: **1a** F-full (`recall=0`, `cross=false`, full BPTT) против D-full (`recall=.5`, full BPTT); **1b**, только при сигнале 1a, D-TBPTL-1 с `stop_gradient(s1)` против уже измеренного D-full. Forward D-TBPTL-1 обязан совпадать с D-full; меняется только backward, прямой градиент через `x` сохраняется. F-full и D-TBPTL-1 сейчас требуют малого experiment-only plumbing: штатный конфиг допускает лишь `tbptl_depth=1`, а Recall сам снимает TBPTL (`net/config.py:761-763`; `net/model.py:793-795`).

- **Контроль:** A(k1) и A+ до wall-time каждого candidate; F-full — причинный контроль Recall; D-full — контроль для TBPTL-1. B/C/AttnRes в этот бюджет не входят.
- **Бюджет:** 8+32 профиль на путь; 1a — 64 шага A, F-full, D-full и продолжение A+ (ориентир 5.4 GB10-ч до замера full-BPTT); 1b добавляет не более 64 шагов D-TBPTL-1 (~1.8 ч по mixture-сценарию). **Hard cap 8 GB10-ч**, дальше — только отдельным решением; при нехватке cap этап 1b не начинается.
- **Метрика:** 1a — D2-full минус F2-full и A+ по dev fully-correct pairs и paired logprob margin; D1 против A. 1b — та же пара метрик плюс peak memory и sec/step. Для TBPTL-1 победа означает потерю не более 1 п.п. к D-full и ≥15% экономии wall-time **или** памяти. Forward/logits D-full vs D-TBPTL-1 до backward — max abs diff≤1e-6 FP32 на фиксированных окнах.
- **Stop-rule:** если D-full не превосходит F-full **одновременно** по dev pair-success и logprob margin, прекратить Recall, не запускать 1b и не покупать AttnRes; направить остаток в A+/данные. Если D-TBPTL-1 не даёт 15% экономии либо теряет >1 п.п., оставить full-BPTT только как research-arm. Любое forward-расхождение двух D-вариантов — дефект реализации, не quality result.

### Эксперимент 2 — `boundary_norm=intermediate`: исправляет ли масштаб качество, а не только норму

**Зачем:** исходный `‖s_t‖/‖x‖≈3.24` — измеренная аномалия, а Dory требует вторую norm (`ADR-091:10,27`; `agents/01-full-recipe-review.md:52`). Это уже реализованная нога, поэтому дешевле нового attention/nGPT. Запускать на победителе W эксперимента 1 (D-full, D-TBPTL-1 либо F-full): W и W+N должны иметь одинаковый Recall и одинаковый BPTT; иначе снова появится конфаундинг.

- **Контроль:** W без intermediate norm на тех же 64 шагах; A/A+ и k1 baseline переиспользовать из эксперимента 1. При отсутствии в 1 сигнала Recall контроль — F-full, а не B с AttnRes.
- **Бюджет:** CPU/GB10 forward-diagnostic на 8 непересекающихся окнах до обучения; затем 8+32 и 64 шага только W+N, поскольку W уже измерен. Ориентир 1.8–2.2 GB10-ч плюс повтор W при невозможности побитово воспроизвести его run; **hard cap 4.5 GB10-ч**. Serving/decode benchmark в бюджет не включать.
- **Метрика:** медиана `‖s1‖/‖x‖`, `‖s2−s1‖/(‖s1‖+ε)`, cos(s1,s2), paired CE/logprob и dev pair-success k2; k1 bitwise parity обязателен. Победа на screening — уменьшение norm ratio минимум на 25% и улучшение обеих quality-метрик относительно W без ущерба k1. Для производственного решения по-прежнему нужен +3 п.п. к A+ на новом test.
- **Stop-rule:** если уменьшение norm ratio составляет <25% или quality не улучшается, norm-ногу закрыть после 64 шагов; не добавлять aux-loss в тот же arm. Немедленно стоп при k1 diff, near-zero norm/NaN или OOM. Поскольку decode не реализует эту norm, любой положительный результат остаётся **full-forward-only**; появление serving-требования — стоп и отдельный parity design, а не скрытая подмена decode.

### Эксперимент 3 — fixed-k2 против 50/50 mixture: действительно ли нужна Dory-смесь в SFT

**Зачем:** текущая матрица не имеет fixed-k2 candidate. Mixture защищает эластичность, но половина обновлений k1 может недообучать второй проход; fixed-k2 может дать больше качества k2 за те же шаги, ценой k1. Это дешёвый конфигурационный arm, а не новая архитектура. Запускать только если W из экспериментов 1–2 показал хотя бы согласованный dev/logprob сигнал против A+.

- **Контроль:** W-mix `{1:0.5,2:0.5}` против W-fixed `{2:1}`; одинаковые checkpoint, число обновлений, данные и supervised tokens. A+ продлевается до wall-time fixed-k2; k1 сравнивается с A, k2 — с A+ и W-mix.
- **Бюджет:** 8+32 профиль; по 64 шага W-mix/W-fixed, если W-mix нельзя переиспользовать. Сценарий: 1.80+2.16 ч и не более 0.36 ч на продление уже существующего A+; **hard cap 4.5 GB10-ч**, один seed, без k=4 и k=6/8.
- **Метрика:** основная — dev fully-correct pair-success при k2; guard — k1 non-inferiority (парный bootstrap по source_file, нижняя граница разницы к A не ниже −1 п.п.), invented IDs=0, coverage≥0.9. Дополнительно фактические `loop_target_tokens`, sec/step и fully-correct docs/GB10-hour. У mixture доля k1/k2 по целевым токенам должна быть 50/50±2 п.п.
- **Stop-rule:** mismatch фактической смеси >2 п.п. делает прогон невалидным. Fixed-k2 отклонить, если k1 теряет >1 п.п. **или** k2 не превосходит W-mix по pair-success и logprob; mixture не заменять на fixed ради одного k2-point-estimate. Если оба не бьют A+ по quality/time, прекратить looped-SFT и не запускать KDA-only/RLVR.

## Что делать после этих трёх — только по триггеру

- **B1−A<−1 п.п., но B2>A+:** отдельный LoopFormer aux arm против того же W без aux; не смешивать с norm или изменением mixture.
- **Есть воспроизводимый full-core win, но цена мешает:** MixerLoop/KDA-only против W при равном wall-time; pre-gate — ≥15% экономии полного шага и потеря ≤1 п.п. на dev. `share_routing` рассматривать лишь после замера низкой top-1 согласованности; это efficiency, не качество.
- **Есть успешный SFT и live actual-k:** исправить tied quantiles, затем difficulty-routing против random при одинаковых k-квотах и generation-бюджете. Cassette/Zero не допускать к quality verdict.
- **Нет сигнала против A+:** не спасать серию AttnRes, FP4, self-speculative или k=4. Это меняет цену/сложность, но не устраняет доказанное отсутствие пользы второго прохода.

**Итог [inferred, средняя уверенность]:** максимум ожидаемого качества за малый бюджет даст не добавление ещё одной frontier-функции, а три узких испытания уже имеющихся ног с двумя недостающими контролами (F-full и fixed-k2) и одной дешёвой новой оптимизацией (Recall+TBPTL-1). До независимого test/3 seeds любой выигрыш на dev называть screening signal, не frontier/production результатом.
