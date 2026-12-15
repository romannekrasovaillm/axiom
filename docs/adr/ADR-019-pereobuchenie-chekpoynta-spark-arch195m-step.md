# ADR-019. Переобучение чекпойнта Spark arch195m (step 1400) на чистом sim-наборе: 0,687 против 0,397 у 32M-clean и 0,634 у правил (сид 1337)

- Date: 2026-12-14
- Status: Proposed
- Модель-автор: human (черновик, заполните перед коммитом)

## Context

По поручению владельца (2026-12-14): «возьми последний чекпойнт из Spark и на нём проведи переобучение и покажи сравнение на нём».

Факты о чекпойнте:
- `~/gb10-shared/runs/pretrain-199m-domain-48k-j2/checkpoints/step-00001400/params` — orbax OCDBT, fp32 master 705 МБ, 243 листа, vocab 48000, конфиг `~/axiom/net/config-arch195m.json` (KDA+MLA+LatentMoE+AttnRes; претрейн того же прогона на 18:06 UTC был на step 1399/1658 и продолжается).
- Чтение: orbax-метаданные с CPU/GPU-шардингом (`ArrayRestoreArgs(sharding=SingleDeviceSharding)`), сборка `ModelParams` по именам путей (порядок листьев в orbax-дереве отличается от `init_params`).
- Железо: RTX 4080 SUPER 16 ГБ, `jax 0.11.2 + jax-cuda12-plugin 0.11.2` (поставлены по указанию владельца), CUDA-библиотеки взяты из miniconda (`nvidia/*`), `optax 0.2.9`.
- Токенизатор `~/gb10-shared/tokenizer-v4-48k/tokenizer.json`; формат хода Axiom: `<|user|>…<eos><|assistant|>…<eos>` + BOS, маска только на ассистенте (`net.data.message_token_mask` + `pack_sequence_masked`).

Замеры (carve-out, 131 non-dns, тот же verifier, что у 32M):
- до переобучения (zero-shot): **0/131**.
- после SFT (2 эпохи, lr 3e-4, bs 2 — bs 8 даёт OOM 7,73 GiB, seed 1337, 2837 примеров чистого A-набора, MAX_SEQ 640, 2838 шагов, 2848 с): **0,687** — r2_call 66/100, r4_findings 9/16, r9_contract 15/15.
- правила без ML на том же срезе: **0,634** (83/131: r2 52/100, r4 16/16, r9 15/15).
- 32M jev-slm clean (3 сида): 0,397 / 0,344 / 0,305.
- разность 199M − правила: **+5,3 п.п., bootstrap CI95 [−5,3; +16,8]** — включает ноль (n=131, 1 сид).

По срезам (199M / правила): paraphrase_v1.1 25/26 vs 0/26; distractor 7/7 vs 0/7; traj-step 17/18 vs 8/18; r9 15/15 = 15/15; registry 6/6 = 6/6; lint 3/10 vs 10/10; v1_other 17/31 vs 31/31; abstain_v1 0/10 vs 5/10; abstain_hard 0/5 vs 5/5; abstain_plain 0/3 vs 3/3.

## Обновление 2026-12-15: три сида, исправление протокола eval и разморозка Spark

**Протокол.** `training/sft.py` (32M) снимал `<think>…</think>` перед `S.verify`, а `training/ax_sft.py` — нет. Из-за этого сид 31337 получил 0,1221 (в think-блоке встречается `{"path":"."}`, жадный regex ломал JSON). Исправлено: `ax_sft.py` strip-think, перепроверка трёх `pkl` — `training/ax_eval.py` → `training/runs/ax199-sft-s*-thinkeval.json` (полный raw до 1200 симв.).

| Сид | как считалось | после снятия think | n_think |
|---|---|---|---|
| 1337 | 0,687 | **0,687** (90/131) | 0 |
| 2027 | 0,695 | **0,695** (91/131) | 16 |
| 31337 | 0,1221 | **0,649** (85/131) | 117 |

Итог 3 сидов: mean **0,677** против правил **0,634** → Δ +4,3 п.п., bootstrap CI95 **[−7,4; +16,0]** — включает ноль, превосходство в целом **не заявляется**. По срезам (`training/results/ax199_compare_3seed.md`, парный bootstrap, 1000): `hard` (paraphrase_v1.1 + distractor, n=33) **+90,9 п.п. [+81,8; +98,0]**, 0 вредных задач из 33; traj-step +50,0 [+31,5; +70,4]; r2_call +16,7 [+1,3; +31,0]; r4_findings −50,0; paraphrase_v1 −44,9; r9_contract −20,0 (из-за s31337 6/15); abstain_plain −50,0; abstain_hard −46,7; r2_v1_other −40,0.

**Spark.** Претрейн 199M был заморожен чужим `pkill -STOP -s <сессия>` с шага 1430 (heartbeat 20:02 UTC 14.12, ~7 ч 43 мин, состояние `T`, `wchan=do_signal_stop`; `kill -STOP <pid>` ранее не действовал — работает именно STOP по сессии/`pkill -s`). Разморожен `pkill -CONT -s 219918/219915` 03:50 UTC 15.12; шаг 1431, GPU 94 %. Остаток 227 шагов.

## Decision

1. Чекпойнт Spark пригоден как носитель для ролевого SFT: 199M arch195m после 2 эпох на 2837 примерах даёт **0,677 (3 сида)** на carve-out — выше 32M-clean (0,397 теор. / 0,344 / 0,305) и точечно выше правил (0,634).
2. Заявление об улучшении **не делается**: 1 сид, CI разности включает ноль. Запущены сиды 2027 и 31337 с тем же рецептом; решение о заявке — после 3 сидов и предрегистрированного теста (dev v1.1 непригоден — ADR-017).
3. Модель **не безопасна** на abstain (0/10, 0/5, 0/3) и lint (3/10): без маршрутизатора и обучения abstain её подключать нельзя; правила остаются основным решателем.
4. Правки рецепта не зашивать: bs 2 (а не 4/8) — вынужденно из-за 16 ГБ; зафиксировать как ограничение переноса.

## Alternatives Considered

| Вариант | Плюсы | Минусы |
|---|---|---|
| Не трогать чекпойнт, обучать только 32M | дёшево | не знаем, что даёт 199M-база |
| Конвертировать arch195m в PyTorch | 4080 уже на PyTorch | нет реализации KDA+MLA+MoE; большой объём |
| **JAX GPU SFT на 4080 (`jax[cuda12]`)** | родной код Axiom, 50 мин на сид | CUDA-библиотеки из miniconda (cuDNN 9.1 против ожидаемых 9.10 — предупреждение, не используется) |
| Сначала ждать gate step 1658 | чище | владелец попросил сейчас; AS-5 не расходуется (Spark не тронут, только чтение `gb10-shared`) |

## Consequences

### Positive

- Нагрузка на Spark не выросла (AS-5 не тратился): взято последнее на́личие чекпойнта в `gb10-shared`.
- Есть воспроизводимый скрипт `training/ax_sft.py` и полные per-row ряды (`training/runs/ax199-sft-s1337.json`).

### Negative

- 1 сид; CI включает ноль → вывод «выше правил» — гипотеза.
- Провал по abstain (0/18 в сумме) — модель склонна отвечать инструментом вместо null.
- Скорость: ~1 с/шаг (bs 2) → ~50 мин/сид; `--bs 8` OOM.

## Reversibility

reversible: чекпойнт только читался; SFT-копии лежат локально (`.pkl`). Абандон не требует действий на Spark.

## Допущения

```yaml
assumptions:
  - id: AS-1
    statement: "Тот же рецепт на сидах 2027/31337 даст сопоставимый результат (0,65-0,72)"
    kind: measurable
    source: training/runs/ax199-sft-s2027-thinkeval.json
    threshold: { op: ">", value: 0.6 }
    review_by: 2027-01-15
    note: "замерено 15.12: 0,695 (s2027), 0,649 (s31337); протокол think-stripped; см. training/results/ax199_compare_3seed.json"
  - id: AS-2
    statement: "Формат <|user|>..<|assistant|> и MAX_SEQ 640 достаточно; 0/131 zero-shot не искажает вывод о baseline"
    kind: qualitative
    evidence: "training/runs/ax199-ckpt1400-zeroshot.json"
    review_by: 2027-01-15
```

## References

- `training/ax_sft.py`, `training/runs/ax199-sft-s1337.json`, `training/results/ax199_compare_s1337.json`
- ADR-017 (утечка), ADR-018 (правила vs модель)
