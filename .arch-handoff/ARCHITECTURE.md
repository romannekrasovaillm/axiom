# Архитектурный контекст (epic-context)

Собран: 2026-11-19T08:40:08.059277258+00:00

Источники:
- /home/roman/.arch-ml/worktrees/decode-kv-cache-beeaca965bf56a73/claude-code-20261119074438/docs/adr/ADR-061-inference-runtime-jax-fast-path-vs-vllm.md

<!-- источник: /home/roman/.arch-ml/worktrees/decode-kv-cache-beeaca965bf56a73/claude-code-20261119074438/docs/adr/ADR-061-inference-runtime-jax-fast-path-vs-vllm.md -->

# ADR-061 — Инференс-рантайм Axiom l3-full: native JAX fast path vs порт в vLLM

- **Статус:** Accepted (решение владельца 19.11.2026: стадия A; стадия B отложена)
- **Дата:** 19.11.2026
- **Маршрут значимости:** Critical (5 триггеров: new_component, new_vendor, cross_domain_integration, data_contract_change, significant_nfr)
- **Триггер задачи:** запрос «сделай ядро на vLLM, чтобы каждый раз не компилировать JIT»

## Context



### Что происходит сейчас

`net/infer.py:generate()` не использует `jax.jit` вообще (`grep 'jit' net/infer.py` — пусто).
На каждый новый токен вызывается `model.forward(params, cfg, x, ...)` по всей выросшей
последовательности (`net/infer.py`, тело `generate`). Следствия:

1. Граф из 24 слоёв (KDA/MLA + LatentMoE + AttnRes) трассируется и исполняется заново
   на каждый токен — отсюда ~3 с/токен (32 токена ≈ 100 с после прогрева).
2. KV-кэша нет: `net/infer.py` docstring прямо фиксирует «No KV cache at skeleton scale:
   each step re-runs the forward over the grown sequence».
3. Стоимость декода растёт линейно с длиной контекста.

### Что уже есть в репозитории

Потоковые примитивы для stateful-декода **уже написаны**:

| примитив | файл:строка |
|---|---|
| `recurrent_step` (KDA, state S + ShortConv buffers) | `net/kda.py:277` |
| `chunk_step`, `wyut_chunk_step`, `cc_chunk_step` | `net/kda.py:347,473,634` |
| `short_conv_step` | `net/shortconv.py:33` |

### Что есть в vLLM

Апстрим vLLM поддерживает **ровно наш класс архитектуры**: Kimi K3 — гибрид
KDA + MLA (69 KDA + 24 full-attention), **AttnRes**, **Stable LatentMoE**, нативная
визия (vLLM blog, 04.11.2026; `vllm/model_executor/models/kimi_linear.py` в v0.16.0).
Наш конфиг — масштабированная копия: 18 KDA + 6 MLA (то же соотношение 3:1),
`attnres_blocks=2`, `moe_num_routed=12 + 2 shared top-2`, ViT-башня, MTP.

### Что есть на стенде

- GPU: **NVIDIA GB10, aarch64, compute_cap 12.1** (Blackwell).
- Контейнер `llm-platform-vllm-qwen35-9b`, vLLM `0.1.dev20073+g8e685d198` — кастомная
  dev-сборка. В ней **нет** `kimi_linear`, нет `fla` (flash-linear-attention), нет
  `vllm_flash_attn`. Есть только `mamba/`, `mla.py`, `lightning_attn.py`,
  `sparse_attn_indexer.py`, `bailing_moe_linear.py`.
- `pip download vllm==0.16.0` внутри контейнера — таймаут 120 с (сеть ограничена).
- Токенизатор: только SentencePiece `tokenizer.model` (13 МБ) + манифест; HF-формата
  (`tokenizer.json`, `tokenizer_config.json`) нет.
- Чекпоинт: Orbax (`params/d/<hash>/`), один подкаталог; HF safetensors нет.

### Наше расхождение с источником

`net/attnres.py` (docstring): AttnRes реализован **аддитивно** —
`h_l = h_{l-1} + f_l + r_l` — это наше решение (`config.json deviates`), а не форма
из отчёта. Значит upstream-класс `kimi_k3` не воспроизведёт наши числа без правки.

## Decision

**Двухстадийно.**

**Стадия A (сейчас): native JAX fast path.** Довести `generate` до stateful-декода
на существующих примитивах: `jax.jit` шага декода, перенос состояния KDA/ShortConv
между шагами, KV-кэш для MLA, `jax_compilation_cache_dir` + `jax_persistent_cache_min_compile_time_secs=0`
(прецедент уже есть: `tools/profile_step.py:1228-1229`). Цель — единицы миллисекунд
на токен при batch=1 и **нулевая** компиляция при повторных запусках.

### Стадия A2: кэш k/v вместо латента (принято 19.11.2026)

**Context.** Измеренный декод — 34,8 мс/токен (полный прогон, gate-профиль).
Профиль стоимости: `mla.stream_step` на каждом шаге пересобирает k/v по всему кэшу
`max_len=8192`: 2 × 8192 × 512 × 1536 × 2 ≈ 25,8 ГФЛОП на слой, 6 слоёв ≈ **155
ГФЛОП/токен** — больше, чем чтение всех весов модели (~2 ГБ). Стоимость постоянна
по позиции (форма фиксирована), но велика.

**Decision.** Кэшировать **k и v** (по `(max_len, H·dq)` fp32 на слой), вычисляя их
один раз в момент записи токена. Атеншен-контракции остаются по префиксу с маской.
Память: 2 × 8192 × 1536 × 4 × 6 ≈ **604 МБ** против ~100 МБ у латентного кэша;
GB10 располагает 128 ГБ.

## Alternatives Considered



### 1. Сразу полный порт в vLLM (отклонено как первый шаг)

Плюсы: готовые ядра KDA/MLA, paged KV, continuous batching, зрелый serving.
Минусы, замеренные на стенде:

- в текущем образе нет KDA-ядер; нужен новый образ под aarch64 + sm_121 — сборка
  vLLM с Triton/FlashInfer на GB10 сама по себе проект (и `pip download` уже таймаутит);
- наша AttnRes аддитивная — upstream-класс не совпадёт без модификации;
- нужен конвертер весов Orbax → safetensors и HF-токенизатор (сейчас только SP-модель);
- нужен parity-гейт по логитам, иначе расхождение чисел будет молчаливым;
- **не решает заявленную боль быстрее**: те же работы по stateful-декоду + новый рантайм.

### 2. Только persistent JIT-кэш, без KV-кэша (отклонено как достаточное)

Один флаг (`jax_compilation_cache_dir`) убирает повторную компиляцию между запусками,
но не убирает повторную трассировку на каждый токен и линейный рост стоимости декода.
Решает симптом, а не причину. Оставляем как часть Стадии A.

### 3. Статус-кво: op-by-op forward без jit (отклонено)

~3 с/токен, O(T²) на генерацию, непригодно для eval-батчей и тем более для serving.

## Consequences



### Positive

- декод перестаёт зависеть от длины контекста (состояние KDA O(1), MLA-кэш фиксированной формы);
- повторные запуски не компилируют граф (persistent cache);
- не появляется второй рантайм (PyTorch) и второй набор численных соглашений;
- инференс остаётся на том же JAX-коде, что обучение, и совпадает с `forward` в
  согласованном режиме квантизации (измерено: ΔCE 0,0013, argm

> **Контекст усечён** до 6000 символов; полные тексты — в файлах-источниках (см. MANIFEST.json).
