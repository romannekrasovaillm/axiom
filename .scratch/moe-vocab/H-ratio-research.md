# ЛИНЗА H — отношение total/active у опубликованных MoE

Проверка: 22.11.2026, только первоисточники (техотчёты arXiv/HTML, vendor blogs, `config.json` моделей на HF, README репозиториев) через web_fetch.
Метки: **[П S#]** — проверено, источник S# в конце; **[ТП]** — требует проверки (не нашёл в первоисточнике / недоступно).

## Таблица (числа из config.json/техотчёта, не из памяти)

| Модель | total | active | T/A | routed/top-k | shared | hidden | expert int | vocab | слоёв | Заявленное обоснование отношения | src |
|---|---|---|---|---|---|---|---|---|---|---|---|
| GShard 600B | 600B | н/о **[ТП]** | н/о | top-2 **[П S8]** | 0 | н/о | н/о | н/о | н/о | сублинейный compute при росте ёмкости; 2048 TPU v3 за 4 дня | S8 |
| Switch-C | 1.571T **[ТП на точную цифру]** | ≈T5-XXL на токен **[ТП]** | н/о | 2048/top-1 **[ТП]** | 0 | н/о | н/о | н/о | н/о | «растим параметры, держа FLOPs/пример константой»; 7× ускорение претрейна, 4× против T5-XXL | S9 |
| Mixtral 8x7B | 46.7B | 12.9B | **3.6** | 8/2 | 0 | 4096 | 14336 | 32000 | 32 | «скорость и стоимость как у плотной 12.9B», не качество | S10, S12 |
| Mixtral 8x22B | 141B | 39B | **3.6** | 8/2 | 0 | 6144 | 16384 | 32000 | 56 | cost efficiency; быстрее любого dense 70B | S11, S13 |
| Qwen1.5-MoE-A2.7B | 14.3B | 2.7B | **5.3** | 60/4 | 4 | — | — | ~151.6K **[ТП]** | — | 64 эксперта = «оптимум серии экспериментов» (8× от обычного MoE); −75% стоимости обучения, 1.74× инференс на A100 | S7 |
| Qwen3-30B-A3B | 30B | 3.3B | **9.1** | 128/8 | 0 | 2048 | 768 | 151936 | 48 | «как Qwen2.5-dense при 10% активных параметров» | S5, S6 |
| Qwen3-235B-A22B | 235B | 22B | **10.7** | 128/8 | 0 | 4096 | 1536 | 151936 | 94 | то же | S5 |
| DeepSeek-V3/R1 | 671B | 37B | **18.1** | 256/8 | 1 | 7168 | 2048 (dense 18432) | 129280 | 61 | efficient inference + cost-effective training; fine-grained эксперты держатся, пока «отношение computation/communication постоянно» | S1, S2 |
| Kimi K2 | 1T | 32B | **31.3** | 384/8 | 1 | 7168 | 2048 | 160K | 61 | отдельного обоснования нет; 15.5T токенов, Muon | S4 |
| Kimi K3 | 2.8T | 104B | **26.9** | 896/16 | 2 | 7168 | 3072 (latent 3584) | 163840 | 93 | «≈2.5× scaling efficiency над K2»; экстремальная разрежённость требует SiTU-GLU/нормировок/Quantile Balancing | S3, S14 |
| Grok-1 | 314B | ≈78B (25% весов) | **≈4** | 8/2 | 0 | 6144 | н/о | 131072 | 64 | обоснование не опубликовано (только веса) | S15, S16 |
| OLMoE-1B-7B | 6.9B | 1.3B | **5.3** | 64/8 | 0 | 2048 | н/о | н/о | 16 | ~2× быстрее dense при равных активных; цена — память на 6.9B total | S17 |

Наблюдаемая закономерность: T/A ≈ (N_routed/k), разбавленное неразрежённой массой (attention + shared + embedding). N/k по таблице: 4, 4, 4, 6, 8, 16, 32, 48, 56 — то есть «отношение» это производная от fan-out на токен, а не самостоятельный гиперпараметр **[П S1–S17]**. Granularity (dense_ffn / expert_ffn): Mixtral 1, Qwen3-30B 8, DeepSeek-V3 9, K3 ≈11 **[П S1,S3,S6,S12]**.

## 1. Абляции «тот же total, другой active»

1. **DeepSeekMoE (2B/16B/145B):** при постоянных параметрах эксперт режется на m частей и активируется m·k — «fine-grained segmentation + shared isolation» бьёт GShard при равном и даже при 1.5× меньшем compute; 16B ≈ LLaMA2-7B при ~40% compute, 145B ≈ DeepSeek-67B при 28.5% compute. Вывод авторов: при фиксированном total выгоднее БОЛЬШЕ и МЕЛЬЧЕ экспертов + изолированные общие **[П S2]**. Это и есть проверенная абляция в нашу сторону (расти N/k), но внутри 2–145B total.
2. **Qwen1.5-MoE:** «extensive series of experiments» → 64 эксперта (8× от 8) оптимально, плюс upcycling и 4 shared/4 active; таблиц абляций в блоге не опубликовано **[П S7]**.
3. **Scaling laws for fine-grained MoE (Krajewski et al.):** granularity введена как гиперпараметр; «делать размер эксперта равным FFN неоптимально почти при любом бюджете»; выигрыш MoE против dense растёт с масштабом (оспорен вывод Clark et al.) **[П S18]**. Прямого свипа «фиксируем total, крутим active при фиксированных токенах» с кривыми качества не нашёл **[ТП]**.
4. **Конфликт про shared-экспертов:** DeepSeekMoE — shared полезны; OLMoE (7B/1.3B, 64 эксперта) в контролируемых абляциях получил «ineffectiveness of shared experts» **[П S2, S17]**. Наш дизайн (2 shared на full-width) опирается на K3, а не на абляцию нашего масштаба **[ТП]**.

## 2. Почему выше 16–32× обычно не идут

- **Память инференса ∝ total, не active:** OLMoE прямо: «стоимость инференса как у dense 1B, но нужно больше GPU-памяти под 6.9B» **[П S17]**; K3 поставляется уже в mxfp4 (compressed-tensors) — иначе 2.8T не сервится **[П S14]**.
- **Коммуникация all-to-all на каждом MoE-слое:** DeepSeek-V3 строит DualPipe именно чтобы «fine-grained эксперты между нодами при near-zero all-to-all overhead» — т.е. мелкие эксперты упираются в comm, а не в FLOPs **[П S1]**.
- **Данные на эксперта:** высокие T/A существуют только с 14.8T (V3), 15.5T (K2), ~36T (Qwen3) токенов **[П S1,S4,S5]**; у OLMoE 5.1T на 1.3B активных **[П S17]**.
- **Стабильность:** K3 заявляет нормализации/SiTU-GLU/QB как условие «extreme sparsity» **[П S3]**; K2 — MuonClip **[П S4]**. Это цена разрежённости, а не бесплатный рост ёмкости.
- **Качество:** первоисточников с выигрышем от T/A > ~32 при фиксированном total и токенах нет — 32–56× это не «доказанно плохо», а «не исследовано и требует огромного бюджета данных» **[ТП]**.

## 3. Вывод для нашего масштаба (net/config.json, пин 1009632913/502399236)

Разложение нашего total (сметчик `param_sweep.py`, 22.11.2026): embedding 245.8M (в active = 0), attention 306.6M (весь активный — **61% active**), moe.routed 244.2M (активно 40.7M), moe.shared 81.4M, moe.latent 54.3M, dense MLP 18.9M, MTP 35.8M, ViT 22.2M. Отсюда: **2.01 — не «решение о разрежённости», а следствие tied-embedding (24% total, 0 active), 61% активной массы в attention и 2 shared на full-width**. Наша разрежённость именно по экспертам: (244.2+81.4+54.3)/(40.7+81.4+54.3) = **2.15×**, N/k = 6 (12/2) — ниже всех опубликованных, кроме Mixtral/Grok (N/k=4) **[П S12,S13,S15]**.

- **Защитимо сейчас (total 0.9–1.2B, 20B токенов): 2.0–3.5×.** Расти в сторону 3.5× дёшево по FLOPs: 12→24 routed при top-2 даёт T/A ≈ 2.5 без роста active; 32 routed + 1 shared — ≈3.5. Память не преграда (bf16: 2B total ≈ 4 ГБ), преграда — `param_budget` 0.9–1.2B и бюджет токенов.
- **Отношение ≥8× на 1B total защитить нельзя:** это active ≈125M при 61% уже занятом attention; каждый эксперт получит 20B/(N/k) токенов, а ёмкость активного пути упадёт ниже уровня L3. Публичные 8–10× (Qwen3) стоят на 30–235B total и 36T токенов.
- **Что требует роста total, а не разрежённости:** 8–16× защитимо при total 3–4B и тех же ~0.5B active **и** токенах ≥100B (≥200 токенов на активный параметр); 26–31× (K2/K3) — при 1–2.8T total, mxfp4 и 15T+ токенов. Порядок действий, если хотим выше 3.5×: сначала токены, потом total экспертов, потом N/k.
- **Допущение [ДОПУЩЕНИЕ]:** «20B токенов» считаю фиксированным бюджетом претрейна; если он вырастет до ≥100B, граница защитимого отношения сдвигается к 8–12× даже при 1B total.

## Источники (все проверены 22.11.2026)
S1 https://arxiv.org/html/2412.19437v2 · S2 https://arxiv.org/html/2401.06066v1 · S3 https://arxiv.org/html/2607.24653v1 · S4 https://github.com/MoonshotAI/Kimi-K2 · S5 https://qwenlm.github.io/blog/qwen3/ · S6 https://huggingface.co/Qwen/Qwen3-30B-A3B/blob/main/config.json · S7 https://qwenlm.github.io/blog/qwen-moe/ · S8 https://ar5iv.labs.arxiv.org/html/2006.16668 · S9 https://arxiv.org/html/2101.03961v3 · S10 https://mistral.ai/news/mixtral-of-experts · S11 https://mistral.ai/news/mixtral-8x22b · S12 https://huggingface.co/mistralai/Mixtral-8x7B-v0.1/blob/main/config.json · S13 https://huggingface.co/mistralai/Mixtral-8x22B-v0.1/blob/main/config.json · S14 https://huggingface.co/moonshotai/Kimi-K3/blob/main/config.json · S15 https://github.com/xai-org/grok-1 · S16 https://x.ai/news/grok-os · S17 https://arxiv.org/html/2409.02060v2 · S18 https://arxiv.org/html/2402.07871v1 · S19 (наш скелет) /home/roman/axiom/net/config.json, .scratch/moe-vocab/param_sweep.py

Сознательно не проверено: Llama-4 (ai.meta.com и HF-config отдают ошибку/401 при fetch — цифры 109B/17B-16E, 400B/17B-128E не подтверждены), точные active-параметры GShard-600B и Switch-C, expert intermediate у Grok-1/OLMoE, Kimi-K2 config.json (взят README).
