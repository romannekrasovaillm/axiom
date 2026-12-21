# AXIOM wow v3 — архитекторский разбор (2026-12-21)

Статус: `auditor_draft`, собрано по результатам **настоящего роя через общую
Board** (offers `offer-32`…`offer-35`, 4 независимых исполнителя, все `done`).
Протокол и Board-находки: `reports/axiom-wow-real-swarm-20261221.md`.
Это не production approval и не свежая оценка модели.

## 1. Финальный тезис

> **AXIOM — 199M research-контур, где модель, обученная с нуля, встроена в
> правила и машинный verifier АрхСпайна. Самый сильный системный результат —
> не отдельная цифра LLM, а cascade: детерминированные правила покрывают свою
> часть, модель вызывается лишь в оставшемся слоте, ответ принимается verifier.
> Historical SFT и cascade дают сильный внутренний сигнал. Looped-часть
> отдельно доказывает variable-k execution и цену повторов, но не выигрыш
> качества.**

Это усиление v2: рой добавил **техническую проверку самой доказательной
цепочки** и нашёл реальный fail-open дефект validator, который теперь исправлен.

## 2. Три факта, которые выдерживают технический разбор

### 2.1. Rule+model cascade: архитектура полезнее одиночной модели

`training/results/hybrid_router_v2_soup3_3seed.md`, отдельный
prefill-thinkeval на том же 131-row carve-out, три seeds:

- model-only: **0,9542**;
- rules+model cascade v2: **0,9873**;
- paired Δ: **+3,31 п.п.**, 95 % CI **[+1,53; +5,09]**;
- распределение: **62 rules / 18 abstain / 51 model calls**.

Модель вызывается только для **51/131 (38,9 %)** задач. Это не доказанная
экономия accepted task и не fresh holdout; по seeds эффект неоднороден.
Архитектурный смысл: **LLM занимает измеренный слот в детерминированном
контуре, а не заменяет его**.

### 2.2. Historical SFT: парный эффект и его локализация

`deep1665-soup3-1463-tokDS`, 131 задача, сохранённые greedy-ответы
2026-12-18, повторный scoring 2026-12-21:

| Протокол | AXIOM soup3 | Internal SFT baseline | Paired |
|---|---:|---:|---:|
| Exact после снятия `<think>` | **129/131 = 98,47 %** | 101/131 = 77,10 % | **28:0** |
| Raw exact | **114/131 = 87,02 %** | 92/131 = 70,23 % | **31:9** |

По ролям: r2 tool-routing **98/100 против 70/100**; r4 16/16 у обоих;
r9 15/15 у обоих; база без SFT 0/131. Главный эффект — **маршрутизация
инструментов**, а не общее «понимание архитектуры».

Это development/selection fixture: 90 уникальных normalized prompts на 131
строку, selection bias, нет внешнего matched baseline. Historical soup3 нельзя
приписывать post-loop step1880: там role quality `NOT_MEASURED`.

### 2.3. Variable-k реально исполняется, а отрицательный результат не спрятан

Post-loop step1880, один checkpoint, CPU fp32, 32 общих окна ×128 tokens:

| k | ΔCE к k=1 | 95 % CI | Warm time |
|---|---:|---:|---:|
| 2 | −0,01419 | [−0,02925; +0,00052] | 1,51× |
| 4 | +0,07120 | [+0,04501; +0,09826] | 2,50× |

k=2 не доказал улучшение; k=4 ухудшил CE и стал дороже. **k=4 не default.**
Eval slice пересекается с pretrain (12-gram overlap 0,978–0,996), поэтому это
same-checkpoint regression, не независимый holdout и не role quality.

Отдельный GB10 training loadtest, TBPTL-1, seq_len=8192, micro_batch=1:
peak memory k=1→4 **+0,79 %**, step time **+25,3 %**. Это не serving, не
TTFT/p99 и не TCO.

## 3. Техническая анатомия без «акронимного салата»

- **Параметры:** 199 464 819 total; active backbone/token — 42 789 356 по
  model manifest. Total не равен active.
- **KDA + MLA:** 6 KDA + 2 MLA. KDA имеет recurrent state, но текущий proof
  идёт через chunked path; streaming/1M-выигрыш не доказан. MLA здесь —
  dense reference/oracle; decode кэширует up-projected K/V, не только latent,
  поэтому экономия KV-cache от latent compression не доказана.
- **AttnRes:** 2 блока по 4 слоя, additive, full form O(L²d). Присутствует в
  arms, но отдельный вклад не изолирован.
- **Looping:** физически **2 input + 4 shared recurrent + 2 output**;
  повторяются только 4 core-слоя, не вся сеть. `train_loops=[1,2,3,4]`,
  `inference_loops=2`.
- **TBPTL-1:** ранние проходы отрезаны `stop_gradient`; градиент идёт через
  последний core-pass и input/output. Recall/cross-loop AttnRes требуют full
  BPTT, поэтому memory-result TBPTL на них не переносится.

Это карта исполнимых механизмов, не доказательство вклада каждого.

## 4. Что рой нашёл в доказательной цепочке — и что исправлено

`finding-69` (`reports/wow-v3-repro-audit.md`):

- 9/9 перечисленных артефактов существуют; полные SHA-256 и размеры совпали;
- validator дважды: `rc=0`, 6/6 PASS, одинаковый stdout;
- подмены raw/expected/prompt/stale machine_check корректно отклонялись;
- **но `truncated_3` и `duplicate_6` ошибочно принимались с `rc=0`**:
  проверялось лишь `len(records) >= 3`, без exact-set и uniqueness.

Координатор исправил `reports/validate_wow_strong_examples_20261221.py`:
теперь требуются ровно 6 канонических примеров, уникальность и точный набор
`(example_id, task_id, row_index)` из `SPECS`.

Повторная проверка:

```text
original:  rc=0, 6/6 PASS
truncated: rc=1, expected exactly 6 examples, got 3
duplicate: rc=1, duplicate examples ... must be unique
```

Это не косметика презентации, а **закрытие fail-open в проверке доказательств**.

## 5. Шесть примеров: сила и граница

`reports/wow-strong-examples-20261221.jsonl`: `fitness_check(no_exec=true)`,
`mode_status`, `spine_lint`, `adr_registry`, finding с точными
`ARCHITECTURE-SPINE.md:6`/quote/severity и decision contract.

Это deliberately selected positive examples, не средняя частота и не свежая
генерация. Их проверка целостна: prompt/raw/expected побайтово сверены с
первичными артефактами, strict JSON и исходный `sim.verify`.

```bash
python3 reports/validate_wow_strong_examples_20261221.py \
  reports/wow-strong-examples-20261221.jsonl
# PASS: 6 examples; strict JSON, exact sources/expectations, original sim.verify
```

## 6. Доказано / не доказано / следующий гейт

| Тезис | Статус | Доказательство и граница |
|---|---|---|
| Cascade полезен как solution architecture | **Доказано на carve-out** | 0,9542→0,9873, 3 seeds, CI; нужен fresh frozen-policy holdout и cost accepted task |
| SFT усиливает tool-routing | **Доказано на development fixture** | 129/131 против 101/131, paired 28:0; raw 114/131 против 92/131; нужен независимый набор |
| Variable-k исполняется | **Доказано** | Один checkpoint, k=1/2/4, CE/time; это не quality gain |
| k=4 улучшает модель | **Не подтверждено / опровергнуто на срезе** | CE хуже, время 2,50×; k=4 не default |
| KDA/MLA/AttnRes/Recall/nGPT дали отдельный вклад | **Не доказано** | Нужны обученные component ablations; implemented ≠ evaluated |
| Модель готова к production | **Не доказано** | Нет fresh holdout, serving TTFT/p99, concurrency, внешнего baseline, полного TCO |
| Воспроизводима модель/генерация | **Доказана лишь целостность/scoring** | 2 запуска validator, ограниченные CE repeats; fresh decode и train rerun не воспроизведены |
| Source-disjoint качество есть | **Пока нет predictions** | 486 pairs / audit PASS; test 40 пар из 8 records/4 groups; нужны predictions и cluster stats |

## 7. Следующий гейт

1. Frozen predictions на 486 source-disjoint pairs; отдельно test=40 пар с
   учётом малого числа независимых groups.
2. Matched baselines: pre-loop, тот же SFT без loops и отдельные обученные
   Recall/AttnRes/nGPT arms.
3. Per-document/cluster paired statistics и полные model/data/code manifests;
   pinned verifier (`sim.py`, validator, grammar) в чистом detached worktree.
4. Serving: TTFT, p50/p99, tokens/s, concurrency, GB10-hours и $/accepted task.

## Материалы

- Рой и Board: `reports/axiom-wow-real-swarm-20261221.md`.
- Независимый architecture review: `reports/wow-v3-architect-review.md`.
- Редактор тезиса: `reports/wow-v3-thesis-editor.md`.
- Repro-аудит: `reports/wow-v3-repro-audit.md`.
- Пятиминутное демо: `reports/axiom-architect-demo-v3-20261221.md`.
