# Интернет-обзор техник поднятия MFU: JAX/XLA/Blackwell (DGX Spark GB10) и маленькая MoE

- **Дата обзора:** 2026-12-15
- **Задача:** offer-12 (web-scout), границы записи: `reports/**`
- **Стек:** претрейн `199m-48k` (hidden 768, 8 слоёв: 6 KDA + 2 MLA, MoE 64/top-1, эксперт `inter=320`, 42.8M активных), JAX 0.11.2 + XLA на GB10, 121 ГБ unified (официально 128 ГБ LPDDR5X), single-device.
- **Ограничение:** на GB10 ничего не запускалось; все выводы о применимости — по первоисточникам и по контексту репозитория (`docs/adr/ADR-019-*.md`, `docs/plans/SPEED-PATH-20261214.md`). Флаги и поведение проверены по актуальным `main`-источникам на 2026-12-15; в сборке XLA, пришедшей с JAX 0.11.2, набор флагов и дефолты могут отличаться — это отдельный обязательный шаг проверки.

## 0. Ключевые выводы (TL;DR)

1. **Честная рамка по TFLOPS.** У нашей модели 42.8M активных параметров → `6N ≈ 0.257 GFLOP/токен`. При 588 ток/с это ≈0.151 TFLOPS (счётчик тренера показывает 0.146 TFLOPS), то есть ≈**0.15% MFU** от bf16-пика GB10 ≈98.2 TFLOPS, а не 4.2% (4.2% — у лидера на 1.01B). Для 100 TFLOPS на нашей архитектуре потребовалось бы ≈380–390 тыс. ток/с, а идеальный шаг на 262 144 токена занял бы ≈0.69 с вместо фактических ≈446 с. Разрыв ≈650× — это не «недобранные FLOPs GEMM», а накладные расходы/маленькие матрицы/последовательные scan-и и запуск ядер. Веб-рецепты ниже в основном дают единицы–десятки процентов; **сначала нужен профиль шага**, а не вера в «100 TFLOPS флагами».
2. **Самый содержательный рычаг для нашей MoE — grouped GEMM / ragged dot.** При `micro=4, seq=8192, top-1=64` это в среднем 512 токенов на эксперта (при `micro=1` — 128), то есть 64 небольших GEMM на слой. В JAX есть встроенный `jax.lax.ragged_dot`; OpenXLA Tokamax даёт `ragged_dot` с заявленной поддержкой GPU и backward, drop-in вместо `jax.lax.ragged_dot`. Ожидание по нашей же оценке `SPEED-PATH`: 1.8–2.5× на MoE-части и 10–25% по шагу, если MoE занимает 25–40% времени (`[оценка]`, требует профиля и проверки парности). Опубликованных замеров именно для GB10 нет.
3. **Command buffer уже включён по умолчанию в актуальном XLA** (набор из 8 типов, без `WHILE`; `graph_min_graph_size=5`; `command_buffer_unroll_loops=false`). Рекомендация NVIDIA для Blackwell B200 — ограничить набор `FUSION,CUSTOM_CALL`; это гипотеза и для GB10, требует A/B. Закрытый в кампании `WHILE` (+2% хуже) — как раз не-дефолтный тип; его отрицательный результат не отменяет проверку `FUSION,CUSTOM_CALL`.
4. **Дешёвые XLA-флаги под наш профиль (scan/KDA, маленькие слои):** `xla_gpu_enable_while_loop_double_buffering=true` (и/или `JAX_OPTIMIZATION_LEVEL=O1`) и `xla_gpu_enable_custom_fusions=true` + `xla_gpu_enable_address_computation_fusion=true` (убирают лишние копии DUS при custom-ядрах, «in particular when used with scan operations»). Оба без опубликованных замеров, требуют проверки; у MaxText-рецепта есть предупреждение, что custom fusions в их релизе могут падать — проверять на нашей сборке.
5. **FP8 уже включён в лидерском стеке** (`AXIOM_GEMM_FP8=1`). Следующий шаг по точности — MXFP8/NVFP4 через JAX `jax.nn.scaled_dot_general` или TransformerEngine JAX. На B300 (5B-модель, крупные GEMM) замерено: FP8 DelayedScaling ≈1.61×, MXFP8 ≈1.44×, NVFP4 ≈2.03× к BF16 в autocast; но в том же источнике прямо сказано, что **маленькие GEMM могут не получить выигрыша или стать медленнее** из-за overhead квантизации. Наши матрицы (`hidden=768`, `expert inter=320`, ~512 строк) кардинально меньше 5B-модели, поэтому ждать кратного роста от FP4/FP8 без замера нельзя.
6. **Batch size scaling** — рабочий, но почти исчерпанный рычаг: `micro=4` уже даёт ≈82.5 ГиБ пика при кэпе 88 ГиБ; `micro=8` без remat/уменьшения seq, скорее всего, не влезет. Дальше — только remat/память/архитектура.
7. **Capacity/padding:** держать dropless grouped-путь; dense masked (`sparse_matmul=False`) на 64 экспертах — это фактически 64× лишнего счёта; для фиксированного буфера следить за `max_load_ratio`, не занижать `ragged_buffer_factor` и не включать token dropping без нужды. По Switch: capacity factor 1.0 vs 2.0 даёт 1000 vs 860 примеров/с (≈16%) при скорости потерь токенов <1%, но это старый TPUv3-замер и другой алгоритм.
8. **Fine-grained experts, shared experts, expert parallelism** — не рычаги MFU на одиночной GB10: further fine-grained segmentation уменьшает и без того маленькие матрицы экспертов; EP на одном устройстве не существует (`EP=1`), а на 2–4 Sparks добавит all-to-all по ConnectX-7; распределённый запуск/Pathways для нашей модели не нужен. Это архитектурные/многомашинные рычаги качества или масштаба, не «TFLOPS здесь и сейчас».
9. **TE MoE-слой в JAX сейчас требует ≥2 GPU** (интегрированный `moe` API; standalone token permutation/unpermutation в публичном JAX API отсутствует). Отдельный `grouped_dense` в JAX есть, но наш стек — кастомный JAX, не Flax/TE; порт потребует проверки совместимости и вряд ли дешевле `jax.lax.ragged_dot`/Tokamax.
10. **GB10-специфика:** 48 SM, 24 МиБ L2, 2.4 ГГц, 140 Вт SoC, 240 Вт БП, 128 ГБ LPDDR5X 273 ГБ/с, Tensor: FP4/FP8/FP16/BF16, 1 PFLOP NVFP4 sparse. Официального гайда по тюнингу JAX-обучения на GB10 с флагами/замерами нет: playbook `playbook-jax` — вводный туториал (NumPy vs JAX SOM, CUDA 13.0.1, UMA-заметка). Проверять троттлинг (`nvidia-smi -q -d PERFORMANCE`: SW/HW Thermal Slowdown vs SW Power Cap) и UMA-память/swap — полезно, но это диагностика, а не ускорение.

---

## 1. Контекст, числа и определения

| Факт | Значение | Источник |
|---|---|---|
| Модель | 199.5M всего / ~42.8M активных, 8 слоёв (6 KDA + 2 MLA), hidden 768, MoE 64/top-1, expert inter 320 | контекст задачи, `docs/adr/ADR-019-*.md` |
| Шаг | seq 8192, accum 262144 токена, `micro` был 2, в лидерском стеке 4 | `docs/adr/ADR-019-*.md`, `docs/plans/SPEED-PATH-20261214.md` |
| База до переключения | 588 ток/с, ~446–462 с/шаг, `tflops_achieved=0.146` | `docs/adr/ADR-019-*.md` |
| Лидер кампании | 1.01B: 1389.6 ток/с, 4.13 TFLOPS, 4.2% MFU | ADR-019 (Am.60/ADR-054 в контексте задачи) |
| Пик GB10 bf16 | ≈98.2 TFLOPS (замер cuBLAS, ADR-050 по контексту задачи) | контекст задачи / ADR-019 |
| Лидерский стек | `XLA_PYTHON_CLIENT_PREALLOCATE=false`, `MEM_FRACTION=0.72`, cap 88 ГиБ, `TF_GPU_ALLOCATOR=cuda_malloc_async`, `xla_gpu_autotune_level=1`, bf16-мастер + kahan, `per_layer_block`, `MLA_BWD_BF16`, `CE_BF16`, `MLA_PERSIST`, `GEMM_FP8=1`, `ACCUM_JIT=0`, `micro=4`, `ce_chunk=1024` | ADR-019 обновление 2026-12-15 17:50 UTC |
| Память при `micro=4` | пик ~82.5 ГиБ, кэп 88 ГиБ (`0.72 × 121.7`) | ADR-019; проверить на новом прогоне |
| MFU (определение) | `MFU = model_flops/s / peak_hardware_flops/s = теоретическое_время_шага / измеренное_время_шага`; MaxText считает FLOPs по матмулам и учитывает causal-маску attention (вдвое меньше) | [MaxText Performance metrics](https://github.com/AI-Hypercomputer/maxtext/blob/main/docs/reference/performance_metrics.md) |
| GB10 GPU | Blackwell, 48 SM, 2.4 ГГц, 24 МиБ L2, 48 Tensor Core (5-е поколение), 6144 CUDA core, Tensor: FP4/FP8/FP16/BF16; 128 ГБ LPDDR5X (8533 Мбит/с), 140 Вт SoC, 1 PFLOP NVFP4 Sparse | [GB10 whitepaper (PDF, WP-12718-001_v02, April 2026)](https://www.nvidia.com/content/dam/en-zz/Solutions/dgx-spark/nvidia-gb10-superchip-whitepaper.pdf), [DGX Spark Hardware](https://docs.nvidia.com/dgx/dgx-spark/hardware.html) |
| GB10 память/питание | 273 ГБ/с unified LPDDR5X, 256-бит; БП 240 Вт; TDP SoC 140 Вт; мониторинг `nvidia-smi -q -d PERFORMANCE`; 2 copy engine | [DGX Spark Hardware](https://docs.nvidia.com/dgx/dgx-spark/hardware.html), [Product page](https://www.nvidia.com/en-us/products/workstations/dgx-spark/) |
| ПО DGX Spark (10.12.2026) | DGX OS 7.6.0, driver 580.178.04, CUDA 13.0.3, kernel 7.0.0-1019 | [DGX Spark Release Notes](https://docs.nvidia.com/dgx/dgx-spark/release-notes.html) |
| Позиционирование NVIDIA | DGX Spark — прототипирование/валидация и fine-tuning до ~70B (inference до 200B), не production training | [DGX Spark Product page](https://www.nvidia.com/en-us/products/workstations/dgx-spark/) |

**Арифметика «потолка» (пояснение).**
- `42.8M × 6 = 256.8M FLOP/токен ≈ 0.257 GFLOP/токен`.
- `588 ток/с × 0.257 GFLOP ≈ 0.151 TFLOPS`; `0.151 / 98.2 ≈ 0.154%` MFU (счётчик 0.146 даёт ~0.149%).
- Идеальный шаг 262 144 токена: `262144 × 0.257 GFLOP = 67.3 TFLOP`; `/98.2 TFLOPS ≈ 0.686 с`; фактический шаг при 588 ток/с — `262144/588 ≈ 446 с`, разрыв ≈650×.
- Для 100 TFLOPS надо `100e12 / 0.257e9 ≈ 389 тыс. ток/с` — при 273 ГБ/с и 48 SM со 42.8M активных параметров это недостижимо; практическая цель — ток/с и доля времени в полезных ядрах, а не 100 TFLOPS.
- Отсюда практический вывод: техники, ускоряющие **только крупные GEMM**, на нашей модели могут дать меньше, чем ожидается; в первую очередь надо резать launch/scan/padding/лишние копии и группировать мелкие GEMM.

---

## 2. JAX/XLA/Blackwell/GB10: техники

Формат: **суть** → **источник** → **применимость к JAX 0.11.2 + XLA + 1×GB10** → **эффект (замер источника / оценка)**.

### 2.1 Command buffers / CUDA graphs

1. **`--xla_gpu_enable_command_buffer` (типы команд в CUDA-графе).**
   - *Суть:* XLA захватывает выбранные типы команд (CUDA graph) и переигрывает их, снижая CPU launch overhead. В актуальном `xla.proto` перечислены `FUSION, CUBLAS, CUDNN, COLLECTIVES, CONDITIONAL, WHILE, CUSTOM_CALL, CUBLASLT, DYNAMIC_SLICE_FUSION, CONVOLUTION, HOST_EXECUTE, COLLECTIVES_KERNEL`. В `debug_options_flags.cc` (main на 2026-12-15, коммит `ac1d7983fffc`) по умолчанию включены 8 типов: `COLLECTIVES_KERNEL, CONDITIONAL, CUBLAS, CUBLASLT, CUDNN, CUSTOM_CALL, DYNAMIC_SLICE_FUSION, FUSION` — **без `WHILE`**. Doc NVIDIA: «enabled by default; set to `""` to disable».
   - *Источник:* [xla.proto](https://github.com/openxla/xla/blob/main/xla/xla.proto), [debug_options_flags.cc](https://github.com/openxla/xla/blob/main/xla/debug_options_flags.cc), [JAX-Toolbox GPU_performance.md](https://github.com/NVIDIA/JAX-Toolbox/blob/main/docs/GPU_performance.md), [OpenXLA flags guidance](https://openxla.org/xla/flags_guidance).
   - *Применимость:* **требует проверки**. В лидерском стеке уже проверен `WHILE` (+2% хуже) — это не-дефолтный тип; вывод согласуется с тем, что `WHILE` в дефолтный набор не входит. Для Blackwell B200 NVIDIA рекомендует ограничить набор до `FUSION,CUSTOM_CALL` («reduces CPU launch latency overheads on B200 … improves performance on Blackwell systems in all models tested on B200»). GB10 — тоже Blackwell, но 48 SM и другая конфигурация; переносить рекомендацию без A/B нельзя. Проверить также фактический набор в XLA от JAX 0.11.2.
   - *Эффект:* количественных замеров в NVIDIA-доке нет; кампания уже получила −2% на `WHILE`. Наш шаг долгий (сотни секунд), тысячи ядер, поэтому доля CPU launch может быть небольшой; ожидание — единицы процентов, не 2×.

2. **`--xla_gpu_graph_min_graph_size` (порог захвата графа).**
   - *Суть:* «Capture a region as a function to be launched as cuda graph if the number of moved instructions reaches this threshold»; дефолт **5**. Порог можно снизить (захватывать более мелкие регионы) или повысить.
   - *Источник:* [xla.proto](https://github.com/openxla/xla/blob/main/xla/xla.proto) (`xla_gpu_graph_min_graph_size = 208`), [debug_options_flags.cc](https://github.com/openxla/xla/blob/main/xla/debug_options_flags.cc) (`opts.set_xla_gpu_graph_min_graph_size(5)`).
   - *Применимость:* **требует проверки**; если менять, то вместе с набором типов CB и замером step time + compile time. Нет опубликованных замеров.
   - *Эффект:* неизвестен; риск — больше мелких графов/overhead захвата и времени компиляции.

3. **`--xla_gpu_command_buffer_unroll_loops` (разворачивание циклов внутри CB).**
   - *Суть:* «During command buffer lowering, unroll the loop command if loop has known loop count and the loop body does not have unsupported commands»; дефолт **false**.
   - *Источник:* [xla.proto](https://github.com/openxla/xla/blob/main/xla/xla.proto), [debug_options_flags.cc](https://github.com/openxla/xla/blob/main/xla/debug_options_flags.cc) (`set_xla_gpu_command_buffer_unroll_loops(false)`).
   - *Применимость:* **требует проверки / низкий приоритет**. В нашей модели много циклов (scan/KDA, слои); но `WHILE`-захват уже дал −2%, поэтому ожидать выигрыша от разворачивания внутри CB рискованно; возможен рост графа/памяти/компиляции.
   - *Эффект:* в источниках не измерен.

4. **Режимы планирования/обновления CB и телеметрия.**
   - *Суть:* `xla_gpu_command_buffer_scheduling_mode` (`SERIALIZE|CONCURRENT|LHS|CONCURRENT_REGIONS`, дефолт `LHS`), `xla_gpu_command_buffer_update_mode` (`ALWAYS_UPDATE|SKIP_TEMP|SKIP_PROFILED`), `xla_gpu_enable_command_buffer_telemetry` (атрибуция HLO-узлов в профиле, «Requires CUDA 13.2+»).
   - *Источник:* [xla.proto](https://github.com/openxla/xla/blob/main/xla/xla.proto), [debug_options_flags.cc](https://github.com/openxla/xla/blob/main/xla/debug_options_flags.cc), [DGX Spark Release Notes](https://docs.nvidia.com/dgx/dgx-spark/release-notes.html).
   - *Применимость:* телеметрия на текущем DGX Spark (CUDA 13.0.3) **недоступна** (нужен CUDA 13.2+); `update_mode` — потенциально для снижения overhead обновления адресов, но без замеров и с риском; **требует проверки** только после профилирования. `SKIP_PROFILED`/VMM-аллокатор — экспериментально.
   - *Эффект:* нет замеров в источниках.

5. **Уже закрытые/не повторять без новых данных:** `WHILE` в command buffer (кампания: +2% хуже), `triton_gemm`/`triton_gemm_any` (кампания закрыла; JAX GPU performance tips описывает `--xla_gpu_triton_gemm_any` как emitter для поддерживаемых GEMM, дефолт false; `xla_gpu_cublas_fallback` позволяет Triton-автотюнеру откатиться на cuBLAS, если тот быстрее — имеет смысл только при включённом Triton GEMM). Источник: [JAX GPU performance tips](https://docs.jax.dev/en/latest/gpu_performance_tips.html), [JAX-Toolbox GPU_performance.md](https://github.com/NVIDIA/JAX-Toolbox/blob/main/docs/GPU_performance.md), контекст ADR-054.

### 2.2 Optimization level, latency hiding, циклы и fusion-флаги

6. **`JAX_OPTIMIZATION_LEVEL=O1` / `jax.config.update("jax_optimization_level", "O1")`.**
   - *Суть:* высокоуровневый набор XLA-GPU оптимизаций: Latency Hiding Scheduler, collective pipelining, unified SOL latency estimator (Hopper/Blackwell), while-loop unrolling/double buffering. O1 — компромисс runtime/compile time.
   - *Источник:* [JAX-Toolbox GPU_performance.md](https://github.com/NVIDIA/JAX-Toolbox/blob/main/docs/GPU_performance.md) (раздел Optimization level, ссылка на [XLA effort levels](https://openxla.org/xla/effort_levels)).
   - *Применимость:* **требует проверки**. На single-GPU коллективная часть (pipelined AR/AG/RS, SOL estimator) не задействована; полезной может быть только while-loop double-buffering/unrolling часть. Проверять как альтернативу точечным флагам, а не вместе с ними (чтобы не смешивать эффекты).
   - *Эффект:* в источнике нет численных замеров; ожидание — на уровне единиц процентов или шум.

7. **`--xla_gpu_enable_latency_hiding_scheduler=true` (LHS).**
   - *Суть:* планировщик, перекрывающий асинхронные коммуникации с вычислениями; в OpenXLA guidance дефолт **false**; JAX GPU tips (для `jaxlib==0.4.18`) рекомендует включать; в JAX-Toolbox говорится, что O1 включает его автоматически.
   - *Источник:* [OpenXLA flags guidance](https://openxla.org/xla/flags_guidance), [JAX GPU performance tips](https://docs.jax.dev/en/latest/gpu_performance_tips.html), [JAX-Toolbox GPU_performance.md](https://github.com/NVIDIA/JAX-Toolbox/blob/main/docs/GPU_performance.md).
   - *Применимость:* **не применимо/низкий приоритет на 1×GB10** — нет коллективов и межранговых коммуникаций, которые можно прятать; если внутри шага есть асинхронные копии/стримы, эффект надо проверять отдельно. Для single-GPU не тратить на него время в первую очередь.
   - *Эффект:* нет single-GPU замера; для multi-GPU — качественное описание.

8. **`--xla_gpu_enable_while_loop_double_buffering=true` и while-loop unrolling.**
   - *Суть:* double buffering while-loop позволяет перекрывать загрузки/вычисления в цикле; JAX-Toolbox: при `AUTO` O1 включает unrolling, реализующий double-buffering; MaxText GPU-рецепт явно ставит `--xla_gpu_enable_while_loop_double_buffering=true`.
   - *Источник:* [JAX-Toolbox GPU_performance.md](https://github.com/NVIDIA/JAX-Toolbox/blob/main/docs/GPU_performance.md), [JAX-Toolbox MaxText README](https://github.com/NVIDIA/JAX-Toolbox/blob/main/docs/frameworks/maxtext/README.md).
   - *Применимость:* **применимо, требует проверки**. У нас 8 слоёв, KDA chunked scan/while-циклы, chunk 64/32 — кандидат на overlap памяти/вычислений. Риск: рост памяти (может не влезть в cap 88 при B=4) и изменение порядка/парности; замерять отдельно, следить за пиком памяти.
   - *Эффект:* в источниках нет численного замера; по нашей оценке — возможные единицы–10%, проверять.

9. **`--xla_gpu_enable_custom_fusions=true` + `--xla_gpu_enable_address_computation_fusion=true`.**
   - *Суть:* NVIDIA-док: «removes extra copies introduced by DUS (dynamic-update-slice) when used in conjunction with custom NVIDIA kernels (like cuBLAS for GEMMs). This happens in particular when used with scan operations». То есть прямо про наш случай KDA scan + GEMM.
   - *Источник:* [JAX-Toolbox GPU_performance.md](https://github.com/NVIDIA/JAX-Toolbox/blob/main/docs/GPU_performance.md); в [MaxText README](https://github.com/NVIDIA/JAX-Toolbox/blob/main/docs/frameworks/maxtext/README.md) есть предупреждение: «Turn off custom fusion flags in this release (they can error)» — то есть в их релизе флаги выключены.
   - *Применимость:* **применимо, требует проверки**. Это один из немногих флагов, прямо нацеленных на scan+DUS-копии; проверить, не падает ли компиляция на JAX 0.11.2, и сравнить HLO/время шага. При ошибках/нестабильности — откатить; не включать вместе с другими fusion-флагами в первом эксперименте.
   - *Эффект:* качественно — устранение лишних копий; численного замера в источнике нет.

10. **`--xla_gpu_cudnn_gemm_fusion=true` (GEMM/bias fusion через cuDNN).**
    - *Суть:* включает GEMM/bias fusion через cuDNN; в JAX-Toolbox отмечено, что `xla_gpu_cudnn_gemm_fusion=true` может использоваться; также упомянут `xla_gpu_cublas_fallback` (fallback Triton GEMM → cuBLAS).
    - *Источник:* [JAX-Toolbox GPU_performance.md](https://github.com/NVIDIA/JAX-Toolbox/blob/main/docs/GPU_performance.md), [xla.proto](https://github.com/openxla/xla/blob/main/xla/xla.proto) (`xla_gpu_cudnn_gemm_fusion`).
    - *Применимость:* **требует проверки**; на маленьких GEMM с bias/activation может убрать запуск/трафик, но требует поддержки cuDNN/XLA версии и может конфликтовать с autotune; нет замеров.
    - *Эффект:* неизвестен; проверять на профиле ядер и step time.

11. **`--xla_gpu_enable_cudnn_fmha=false` и attention-маски Blackwell.**
    - *Суть:* флаг включает/выключает pattern matcher MHA→cuDNN Flash Attention; NVIDIA предупреждает, что на Blackwell `padding_causal` в TransformerEngine пока не поддерживается и падает в `unfused_attention` (медленнее), рекомендует `causal`.
    - *Источник:* [JAX-Toolbox GPU_performance.md](https://github.com/NVIDIA/JAX-Toolbox/blob/main/docs/GPU_performance.md).
    - *Применимость:* **не применимо напрямую** — у нас кастомные MLA/KDA, не стандартный Flax MHA. Полезно как напоминание: при любом переходе на TE/cuDNN attention на GB10 проверять маску и backend, не тащить `padding_causal` с B200-рецептов.
    - *Эффект:* для нашего стека 0.

12. **Autotune: `xla_gpu_autotune_level`, число прогонов и лимит алгоритмов.**
    - *Суть:* уровни: `0` — выключить GEMM/conv autotuning; `1` — включить без проверки корректности; `2` — +random init output; `3` — +reinit; `4+` — +проверка корректности и OOB (дефолт **4**). Лидерский стек уже использует `xla_gpu_autotune_level=1` (быстрее компиляция, без проверок корректности). Также есть `xla_gpu_autotune_num_timed_runs` (дефолт 3), `xla_gpu_blas_max_algorithms` (0 = library default, ~128; меньше — быстрее компиляция, но можно пропустить лучший алгоритм), `xla_gpu_autotune_flush_l2_cache=true` (дефолт true).
    - *Источник:* [xla.proto](https://github.com/openxla/xla/blob/main/xla/xla.proto), [debug_options_flags.cc](https://github.com/openxla/xla/blob/main/xla/debug_options_flags.cc), ADR-019.
    - *Применимость:* **лидерское значение 1 уже стоит; менять без замера не нужно**. `blas_max_algorithms`/`num_timed_runs` — это про compile time, не про MFU шага; трогать только если компиляция мешает итерациям. Уровень 1 без correctness check — осознанный компромисс; при странных численных результатах вспомнить про него.
    - *Эффект:* автоподбор алгоритмов влияет на GEMM, но в источниках нет замера «1 vs 4» на GB10; не считать рычагом MFU.

13. **`XLA_FLAGS` и проверка флагов.**
    - *Суть:* `XLA_FLAGS` надо задавать до инициализации JAX/backend; список флагов зависит от версии XLA; узнать доступные значения/дефолты можно через `xla/debug_options_flags.cc`/`xla.proto` соответствующей версии.
    - *Источник:* [JAX XLA flags](https://docs.jax.dev/en/latest/xla_flags.html), [xla.proto](https://github.com/openxla/xla/blob/main/xla/xla.proto).
    - *Применимость:* **обязательно** перед любым A/B: наш XLA из JAX 0.11.2 может не иметь части флагов `main` (например, CB telemetry или новых fusion-флагов). Проверять `--xla_dump_to`/`TF_CPP_MIN_LOG_LEVEL=0` или строку компиляции.
    - *Эффект:* организационный.

### 2.3 Точность: bf16, native FP8, MXFP8/NVFP4, TransformerEngine

14. **bf16 для matmul и вычислений.**
    - *Суть:* NVIDIA/JAX docs: на A100+ «can be a good idea to perform most computations in bfloat16»; MaxText/Flax используют bf16 по умолчанию для больших GEMM. В лидерском стеке уже `AXIOM_COMPUTE_DTYPE=bf16`, `AXIOM_MASTER_DTYPE=bf16` + kahan.
    - *Источник:* [JAX GPU performance tips](https://docs.jax.dev/en/latest/gpu_performance_tips.html), ADR-019.
    - *Применимость:* **уже применено**. Мастер в bf16 с Kahan — компромисс памяти/точности; после переключения проверить качество/loss, но это не новый рычаг.
    - *Эффект:* уже в базе.

15. **Native XLA-FP8 (E4M3 forward, E5M2 grad, delayed scaling, cuBLASLt pattern).**
    - *Суть:* JAX-Toolbox `NATIVE_FP8.md`: E4M3 обычно для forward (2× точность мантиссы), E5M2 — для градиентов; для тренировки нужны scaling factors (amax/E4M3_MAX, delayed scaling) и pattern `convert(f8→bf16/f16/f32) → multiply(scale) → dot` (или `convert → dot`), который XLA матчит на cuBLASLt FP8 (два FP8-входа + две fp32-шкалы); Flax-обёртка `Fp8DotGeneralOp` / `flax.linen.fp8_ops`; «amax history» и scales хранятся в коллекции `overwrite_with_gradient` / `fp32_max_grad` для max-накопления. В документе **нет** замеров скорости/точности и не указаны требования к GPU/флагам.
    - *Источник:* [JAX-Toolbox NATIVE_FP8.md](https://github.com/NVIDIA/JAX-Toolbox/blob/main/docs/NATIVE_FP8.md).
    - *Применимость:* **частично уже применимо**: в лидерском стеке `AXIOM_GEMM_FP8=1`. Если наш `AXIOM_GEMM_FP8` реализован через паттерн XLA/cuBLASLt — убедиться, что HLO действительно матчится (иначе это просто bf16/кастом); если через свои Pallas/Triton-ядра — проверить масштабирование/накопление и парность. Проверить, что K=768/320 и маленькие M не ухудшают FP8-кернел.
    - *Эффект:* теоретически до ~2× на FP8 GEMM против bf16 на Blackwell Tensor Cores, но в документе замеров нет; на нашей модели GEMM не являются единственным временем шага (0.15% MFU), поэтому ожидать кратного роста tok/s нельзя.

16. **MaxText/Qwix FP8 и JAX-native MXFP8/MXFP4/NVFP4 (`jax.nn.scaled_dot_general`).**
    - *Суть:* MaxText `base.yml`: `quantization` поддерживает `fp8` («8-bit floating-point gemms on nvidia gpus»), `fp8_full` (static scaling), `jax_mxfp8` / `jax_mxfp4` («OCP MX training through `jax.nn.scaled_dot_general`»), `fp8_moe`/`moe_quant_dtype=fp8` для routed expert weights, `te_gmm_quantization=te_mxfp8` для TE GMM. JAX `jax.nn.scaled_dot_general(lhs, rhs, dimension_numbers, preferred_element_type=jnp.float32, configs=None, implementation=None)` поддерживает конфиги **mxfp8, mxfp4, nvfp4**, блочное масштабирование, смешанные конфиги (например, mxfp4 на операндах и mxfp8 на градиентах), backward; возвращает array в `preferred_element_type`; `implementation` deprecated/ignored; **в доках нет заявления о Blackwell и нет замеров производительности**.
    - *Источник:* [MaxText base.yml](https://github.com/AI-Hypercomputer/maxtext/blob/main/src/maxtext/configs/base.yml) (строки 139–150, 337–352, 403), [MaxText MoE config](https://github.com/AI-Hypercomputer/maxtext/blob/main/docs/reference/core_concepts/moe_configuration.md), [JAX `scaled_dot_general`](https://docs.jax.dev/en/latest/_autosummary/jax.nn.scaled_dot_general.html), [MaxText benchmark doc](https://github.com/AI-Hypercomputer/maxtext/blob/main/docs/guides/optimization/benchmark_and_performance.md) (`fp8_gpu` для NVIDIA GPU).
    - *Применимость:* **требует проверки**. JAX-native путь (без TE) может быть ближе к нашему стеку, если в JAX 0.11.2 есть `jax.nn.scaled_dot_general` и он работает на GB10 (Blackwell Tensor: FP4/FP8/BF16). Ограничения: `preferred_element_type`/точность, отсутствие гарантии поддержки GB10 в docs; нужно проверить HLO/backend и точность. Для нашего размера матриц выигрыш может быть меньше (см. п. 18).
    - *Эффект:* в источнике нет замера; на B300 для 5B-модели TE даёт 1.44× (MXFP8) / 2.03× (NVFP4) — но это другой масштаб (п. 18).

17. **TransformerEngine JAX: рецепты MXFP8/NVFP4/DelayedScaling.**
    - *Суть:* TE JAX integration: `MXFP8BlockScaling` (Blackwell+, 32-элементные блоки), `NVFP4BlockScaling` (Blackwell+, требует Flax RNG `sr_rng`, 2D block scaling + stochastic rounding), `DelayedScaling` (Hopper+, amax history в Flax variables), `Float8CurrentScaling` (Hopper+); Flax Linen-модули `DenseGeneral`, `LayerNormDenseGeneral`, `LayerNormMLP`, `MultiHeadAttention`, `TransformerLayer`, `fp8_autocast`; `grouped_dense` для grouped GEMM в JAX (пример `grouped_linear_jax.py`), `moe`/`ep_*` — отдельные API. В `moe_expert_parallel_jax.py` используется `mesh` с осью `ep` и один device per process.
    - *Источник:* [TE JAX integration](https://github.com/NVIDIA/TransformerEngine/blob/main/docs/examples/te_jax_integration.rst), [TE JAX API](https://github.com/NVIDIA/TransformerEngine/blob/main/docs/api/jax.rst), [TE grouped_linear_jax.py](https://github.com/NVIDIA/TransformerEngine/blob/main/docs/features/mixture_of_experts/grouped_linear_jax.py).
    - *Применимость:* **для нашего Axiom-стека — требует большой интеграции / скорее не применимо напрямую**: у нас не Flax Linen и не TE-слои; замена слоёв на TE `TransformerLayer`/`DenseGeneral` не drop-in. Отдельный `te_dense.grouped_dense` в JAX технически доступен, но требует TE+cuDNN/совместимости и по эффективности надо сравнивать с Tokamax/JAX `ragged_dot`. Интегрированный TE JAX MoE слой требует ≥2 GPU (см. п. 30) → на single GB10 не подходит. Если рассматривать TE — только как отдельный прототип на наших формах и через их `benchmark_gemm.py` (см. п. 18).
    - *Эффект:* TE `speedups.rst` (см. п. 18) — замеры на B300/H200, не GB10.

18. **Замеры TE по точностям и ключевая оговорка про размер матриц.**
    - *Суть:* TE `docs/features/low_precision_training/speedups.rst`: на B300 (Blackwell) для 5B-модели (hidden 4096, intermediate 16384, 24 слоя) в autocast-режиме: MXFP8 ≈**1.44×**, NVFP4 ≈**2.03×**, FP8 DelayedScaling ≈**1.61×** к BF16; FP8 CurrentScaling ≈1.41×; в pre-quantized режиме NVFP4 ≈3.55×. На H200: FP8 DelayedScaling ≈1.69×, CurrentScaling ≈1.57×, Block Scaling ≈1.41×, pre-quantized FP8 ≈1.92×. **Но**: «Small GEMMs (e.g. the attention output projection, with K=N=hidden_size and no expansion) may see little benefit or even a slowdown when the overhead outweighs what the faster kernel saves», и «The speedup … depends on matrix dimensions… high token counts (`micro_batch_size * sequence_length`)». Для нашего `hidden=768`, `inter=320`, `M≈512` на эксперта это ровно режим маленьких матриц; выигрыш может быть нулевым/отрицательным. Есть инструмент `benchmarks/gemm/benchmark_gemm.py`.
    - *Источник:* [TE speedups.rst](https://github.com/NVIDIA/TransformerEngine/blob/main/docs/features/low_precision_training/speedups.rst), [TE gemm_profiling tutorial](https://github.com/NVIDIA/TransformerEngine/blob/main/docs/examples/gemm_profiling/gemm_profiling.rst).
    - *Применимость:* **обязательный замер на наших формах** перед любым MXFP8/NVFP4 экспериментом; на GB10 (48 SM) профиль может отличаться от B300. Уже включённый FP8 GEMM — разумный потолок; NVFP4/MXFP8 — исследовательский шаг, не быстрый MFU-рычаг.
    - *Эффект:* см. цифры B300/H200; на GB10 не измерено.

19. **NVFP4-претрейн (метод и точность).**
    - *Суть:* NVIDIA arXiv `2509.25149` (v1 29.09.2025, v2 04.03.2026): стабильное 4-битное обучение 12B-модели на 10T токенов, loss/accuracy «comparable to an FP8 baseline»; компоненты — Random Hadamard Transform (RHT) для выбросов, 2D-квантизация/скейлинг для forward/backward, стохастическое округление, selective high-precision слои. В абстракте нет замеров ускорения и явного упоминания Blackwell.
    - *Источник:* [arXiv:2509.25149](https://arxiv.org/abs/2509.25149), [JAX-Toolbox NVFP4 README](https://github.com/NVIDIA/JAX-Toolbox/blob/main/docs/frameworks/maxtext/nvfp4/README.md) (MaxText: `quantization=te_nvfp4_no_rht` / `te_nvfp4` с RHT; `remat_policy='minimal_with_context_and_quantization'`; пример — Llama3-8B, 4 GPU FSDP).
    - *Применимость:* **требует проверки / research bet**; не готовый флаг для нашего кастомного JAX. Для нашей 199M-модели риск точности и интеграции высок, а выигрыш на маленьких матрицах под вопросом.
    - *Эффект:* нет заявленного ускорения в абстракте; TE B300-замер 2.03× относится к 5B-модели.

### 2.4 DGX Spark / GB10: платформа и best practices

20. **Официальные спецификации и ограничения GB10.**
    - *Суть:* GB10 — Blackwell SoC с 20-ядерным Arm CPU (10× Cortex-X925 до 4 ГГц + 10× Cortex-A725 до 2.8 ГГц) и Blackwell GPU: 48 SM, 24 МиБ L2, 48 Tensor Core 5-го поколения, 6144 CUDA core, 2 copy engine; Tensor: FP4, FP8, FP16, BF16; 128 ГБ LPDDR5X (256-бит, 273 ГБ/с), 140 Вт TDP SoC, БП 240 Вт; 1 PFLOP NVFP4 Sparse (теоретически со sparsity). GPU может аллоцировать >100 ГиБ из unified-памяти; C2C-когерентность CPU/GPU. NVIDIA позиционирует DGX Spark для прототипирования, fine-tuning до ~70B и inference до 200B, а не production training; для масштабирования — ConnectX-7 200 Гбит/с и кластеризация 2–4 Sparks.
    - *Источник:* [GB10 whitepaper](https://www.nvidia.com/content/dam/en-zz/Solutions/dgx-spark/nvidia-gb10-superchip-whitepaper.pdf), [DGX Spark Hardware](https://docs.nvidia.com/dgx/dgx-spark/hardware.html), [DGX Spark Product page](https://www.nvidia.com/en-us/products/workstations/dgx-spark/), [DGX Spark Release Notes](https://docs.nvidia.com/dgx/dgx-spark/release-notes.html).
    - *Применимость:* **справочно/диагностика**. Наш 199M-модель легко помещается в unified-память; 48 SM и 273 ГБ/с — ключевые ограничения, а не HBM-пропускная способность дата-центровых Blackwell. Для MFU это означает: маленькие GEMM/launch/scan доминируют, а не пиковые TFLOPS.
    - *Эффект:* не техника ускорения; объясняет, почему B200-рецепты переносятся лишь частично.

21. **Питание, троттлинг, термоконтроль.**
    - *Суть:* DGX Spark: использовать штатный БП 240 Вт (другой может снизить производительность/вызвать перезагрузку); TDP SoC 140 Вт; автоматический fan control; мониторить `nvidia-smi -q -d PERFORMANCE`: смотреть `SW/HW Thermal Slowdown` (перегрев) отдельно от `SW Power Cap` (лимит мощности); рабочая температура 5–30 °C; тяжёлая нагрузка греет низ корпуса. В release notes (10.12.2026): DGX OS 7.6.0, driver 580.178.04, CUDA 13.0.3, kernel 7.0.0-1019; в 2026 были фиксы multi-Spark performance (февраль) и улучшения memory management (июль/октябрь).
    - *Источник:* [DGX Spark Hardware](https://docs.nvidia.com/dgx/dgx-spark/hardware.html), [Known Issues](https://docs.nvidia.com/dgx/dgx-spark/known-issues.html), [Release Notes](https://docs.nvidia.com/dgx/dgx-spark/release-notes.html).
    - *Применимость:* **применимо как диагностика** перед выводами о MFU: шаг 446 с — длинная нагрузка, троттлинг/частоты/температура могут вносить вклад; снять `nvidia-smi -q -d PERFORMANCE` и логи частот во время шага. Никаких «флагов» это не заменяет.
    - *Эффект:* если есть `SW Power Cap`/`HW Thermal Slowdown` — потенциально заметный, но это надо измерить, а не предполагать.

22. **UMA (unified memory) и память на DGX Spark.**
    - *Суть:* GPU делит DRAM с CPU; CPU может освобождать DRAM через swap; `cudaMemGetInfo` не учитывает reclaimable из swap и может показывать меньше доступной памяти; для оценки доступной памяти смотреть `/proc/meminfo` (`MemAvailable`, `SwapFree`, hugeTLB pages); `nvidia-smi` показывает «Memory-Usage: Not Supported» на iGPU, хотя per-process usage есть; при проблемах с buffer cache — `sync; echo 3 > /proc/sys/vm/drop_caches` (осторожно, debug workaround). В JAX-плейбуке для DGX Spark приведена та же UMA-заметка про buffer cache.
    - *Источник:* [DGX Spark Known Issues](https://docs.nvidia.com/dgx/dgx-spark/known-issues.html), [playbook-jax README](https://github.com/NVIDIA/dgx-spark-playbooks/blob/main/nvidia/playbook-jax/README.md).
    - *Применимость:* **применимо для настройки памяти/диагностики OOM**, особенно с `XLA_PYTHON_CLIENT_PREALLOCATE=false`, `MEM_FRACTION=0.72`, `TF_GPU_ALLOCATOR=cuda_malloc_async` и кэпом 88 ГиБ. Не путать «показанную» память с реально доступной; следить за swap/thrashing, который может тормозить шаг.
    - *Эффект:* не ускоряет вычисления напрямую; предотвращает OOM/скрытый swap-тормоз.

23. **Официальный playbook NVIDIA «Accelerate JAX Performance» для DGX Spark.**
    - *Суть:* `nvidia/playbook-jax` (last updated 08.03.2026): собирает Docker-образ `jax-playbook` на `nvcr.io/nvidia/cuda:13.0.1-runtime-ubuntu24.04`, запускает marimo-ноутбуки, сравнивает NumPy и JAX-реализации self-organizing map (SOM), показывает базовый JAX-туториал и UMA-заметку (flush buffer cache). **Это учебный материал, а не рецепт тренировки LLM**: нет `XLA_FLAGS`, нет бенчмарков обучения/GEMM, нет MoE/FP8/command buffer.
    - *Источник:* [playbook-jax README](https://github.com/NVIDIA/dgx-spark-playbooks/blob/main/nvidia/playbook-jax/README.md), [DGX Spark Playbooks index](https://github.com/NVIDIA/dgx-spark-playbooks).
    - *Применимость:* **справочно**: подтверждает актуальный контейнер CUDA 13.0.x и UMA-практику; как источник MFU-рецептов не применим. Важный вывод обзора: **отдельного официального гайда по тюнингу JAX-обучения на GB10 с замерами не найдено**; ближайшее — B200/H100-рекомендации JAX-Toolbox/MaxText и общие JAX GPU docs.
    - *Эффект:* 0 для MFU, кроме организационного.

24. **B200-советы JAX-Toolbox, которые стоит проверить на GB10.**
    - *Суть:* (a) `--xla_gpu_enable_command_buffer=FUSION,CUSTOM_CALL` (см. п. 1); (b) **не** устанавливать `CUDA_DEVICE_MAX_CONNECTIONS=1` на Blackwell — «This isn't needed for Blackwell and is in fact slower… leave at default» (на Hopper, наоборот, рекомендовали для latency hiding async collectives); (c) `padding_causal` в TE на Blackwell не поддержан → `causal`; (d) больше памяти (B200 180GB) → больше batch size, меньше model parallelism, меньше remat, «larger batch sizes can improve GeMM kernel efficiency»; (e) при OOM/фрагментации — `XLA_PYTHON_CLIENT_MEM_FRACTION` (обычно 0.8–0.9) и `xla_gpu_memory_limit_slop_factor` (дефолт рекомендуется).
    - *Источник:* [JAX-Toolbox GPU_performance.md](https://github.com/NVIDIA/JAX-Toolbox/blob/main/docs/GPU_performance.md).
    - *Применимость:* (a),(b),(d) — **требует проверки/гипотезы** для GB10; (c) не применимо (кастомное внимание); (e) применимо, но у нас уже `PREALLOCATE=false`/`MEM_FRACTION=0.72`/cap 88 и пик 82.5 при B=4. Проверить, что в окружении не выставлен `CUDA_DEVICE_MAX_CONNECTIONS=1` (в лидерском стеке ADR-019 его нет — это хорошо).
    - *Эффект:* в источнике численных замеров нет; качественные утверждения для B200.

### 2.5 MaxText / Pathways / JAX-Toolbox рецепты

25. **MaxText GPU-рецепт из JAX-Toolbox (H100, LLaMA2-7B).**
    - *Суть:* рекомендуемый набор флагов в [JAX-Toolbox MaxText README](https://github.com/NVIDIA/JAX-Toolbox/blob/main/docs/frameworks/maxtext/README.md): `--xla_gpu_enable_latency_hiding_scheduler=true`, `--xla_gpu_enable_command_buffer=` (пусто = выключить!), combine-пороги `all_reduce=1073741824`, `all_gather=1073741824`, `reduce_scatter=134217728`, `--xla_gpu_enable_pipelined_all_gather=true`, `--xla_gpu_enable_pipelined_reduce_scatter=true`, `--xla_gpu_enable_pipelined_all_reduce=true`, `--xla_gpu_enable_while_loop_double_buffering=true`, `--xla_gpu_enable_all_gather_combine_by_dim=false`, `--xla_gpu_enable_reduce_scatter_combine_by_dim=false`, `--xla_disable_hlo_passes=rematerialization`; для TE flash attention: `attention=cudnn_flash_te`, `NVTE_FUSED_ATTN=1`, `remat_policy=minimal_flash`; в этом релизе выключали `xla_gpu_enable_custom_fusions=false`/`address_computation_fusion=false`. Замер: DGX H100 8×80G, LLaMA2-7B BF16, seq 4096, BS/GPU 2, FSDP 8, Flash, `minimal_flash`, scan off → **0.721 с/шаг, 22.19 seq/s**. Контейнер `nvcr.io/nvidia/jax:25.10-maxtext-py3` / `ghcr.io/nvidia/jax:maxtext`.
    - *Источник:* [JAX-Toolbox MaxText README](https://github.com/NVIDIA/JAX-Toolbox/blob/main/docs/frameworks/maxtext/README.md).
    - *Применимость:* **частично**. На single GB10 коллективные флаги (combine thresholds, pipelined AR/AG/RS, NCCL) не применимы. `while_loop_double_buffering=true` — кандидат (п. 8). `--xla_disable_hlo_passes=rematerialization` — только если наша градиентная чекпойнт-политика полностью ручная; иначе риск OOM/некорректного remat; **требует проверки**. Противоречие с NVIDIA Blackwell-докой: MaxText-рецепт выключает command buffer (`=""`), а Blackwell-рекомендация — `FUSION,CUSTOM_CALL`; это разные ревизии/модели, значит нужен собственный A/B, а не копипаста. TE attention не применимо (наши MLA/KDA).
    - *Эффект:* 0.721 с/шаг — замер для другой модели/железа, не переносится; полезен как шаблон флагов и контейнера.

26. **MaxText performance methodology (как ставить эксперименты).**
    - *Суть:* [benchmark_and_performance.md](https://github.com/AI-Hypercomputer/maxtext/blob/main/docs/guides/optimization/benchmark_and_performance.md): синтетический датасет + `reuse_example_batch=1` для изоляции от input pipeline; анализ arithmetic intensity (FLOPs/Bytes) для выбора batch/sharding; remat policies от `minimal_with_context` (быстрее, больше HBM) до `full` (медленнее, меньше HBM); `estimator` с AOT-компиляцией для поиска OOM-границы без железа; примеры DeepSeek3 671B (`per_device_batch_size=2/4`, `megablox=true`, `sparse_matmul=true`, `use_ragged_sort=true` и т.д.). [performance_metrics.md](https://github.com/AI-Hypercomputer/maxtext/blob/main/docs/reference/performance_metrics.md): MFU = model FLOPs/s / peak; учитывать causal attention; не путать с hardware FLOPs (remat/reshape раздувают hardware FLOPs).
    - *Источник:* [MaxText benchmark_and_performance.md](https://github.com/AI-Hypercomputer/maxtext/blob/main/docs/guides/optimization/benchmark_and_performance.md), [MaxText performance_metrics.md](https://github.com/AI-Hypercomputer/maxtext/blob/main/docs/reference/performance_metrics.md).
    - *Применимость:* **применимо** как протокол замеров (синтетика, фиксация remat, учёт causal/active FLOPs). GPU-флагов и GB10-замеров в документе нет; это TPU-ориентированный гайд.
    - *Эффект:* организационный — снижает шум измерений.

27. **MaxText MoE-рецепты (JAX/GPU).**
    - *Суть:* [moe_configuration.md](https://github.com/AI-Hypercomputer/maxtext/blob/main/docs/reference/core_concepts/moe_configuration.md) описывает dropless-пути: Tokamax Ragged Dot GMM v2 (`sparse_matmul=True, use_tokamax_gmm=True, use_gmm_v2=True`), Tokamax GMM v1 (`use_tokamax_gmm=True`), Megablox (`megablox=True, use_tokamax_gmm=False`), JAX Ragged Dot (`megablox=False, use_tokamax_gmm=False`), а также dense masked (`sparse_matmul=False`); dropping-путь: dense + `capacity_factor>0`; TE MoEBlock (`te_moe_block=True`, требует `sparse_matmul=True`, `prefuse_moe_weights=True`, TE JAX 2.19+, `te_gmm_quantization=te_no_quant|te_mxfp8`). Настройки: `prefuse_moe_weights` (fuse wi_0/wi_1 в один grouped GEMM, backend-agnostic: Megablox/JAX Ragged Dot/Tokamax), `use_custom_sort_vjp` (замена неэффективного scatter-add от `jnp.take` в backward), `float32_weight_sum` (по умолчанию True: fp32-accumulate combine; False — bf16, только для HBM-bound при сохранении сходимости), `ragged_buffer_factor` (-1 worst-case dropless; >0 capped может дропать), `moe_dropless_fallback` (`None|step|layer`, требует `use_ring_of_experts=True, use_ragged_sort=True`), `moe_log_max_load_ratio` (диагностика максимальной загрузки эксперта), `moe_exclude_padding_from_routing`, `num_moe_token_chunks` (EP overlap, не single-GPU), `use_ring_of_experts` (EP). Тайлы GMM настраиваются `wi_tile_*`/`wo_tile_*`; JAX Ragged Dot в MaxText поддерживает forward tile-конфиги (6 конфигов), Megablox — все 18; конфиги для INT8/FP8/BF16.
    - *Источник:* [MaxText MoE configuration](https://github.com/AI-Hypercomputer/maxtext/blob/main/docs/reference/core_concepts/moe_configuration.md), [base.yml](https://github.com/AI-Hypercomputer/maxtext/blob/main/src/maxtext/configs/base.yml).
    - *Применимость:* **шаблоны для нашего кастомного MoE**, не drop-in: у нас `net/` Axiom, не MaxText. Переносить: grouped-GEMM путь, `prefuse_moe_weights` (если у эксперта две up-проекции), custom sort VJP, `ragged_buffer_factor`/dropless, `float32_weight_sum` (проверить), `moe_exclude_padding_from_routing` (если packed). `te_moe_block` на single GB10 не подходит (см. п. 30). Тайлы/бэкенды требуют замера на GB10.
    - *Эффект:* см. раздел 3; в MaxText doc нет численных замеров для JAX Ragged Dot/GPU.

28. **MaxText Pathways.**
    - *Суть:* Pathways — оркестратор крупных JAX-задач на GKE/AI Hypercomputer (batch/headless workloads, Cluster Toolkit, TPU-топологии). Документ требует GKE-кластер с Pathways, GCS-бакет и образ MaxText.
    - *Источник:* [MaxText run via Pathways](https://github.com/AI-Hypercomputer/maxtext/blob/main/docs/run_maxtext/run_maxtext_via_pathways.md).
    - *Применимость:* **не применимо** (single GB10, локальный запуск, нет GKE/TPU-слоя). Не тратить время.
    - *Эффект:* 0.

29. **JAX-Toolbox контейнеры и NVFP4-рецепт MaxText.**
    - *Суть:* NVIDIA JAX-Toolbox даёт контейнеры `nvcr.io/nvidia/jax:25.10-maxtext-py3`, `ghcr.io/nvidia/jax:maxtext` (nightly) и примеры MaxText на GPU; в `docs/frameworks/maxtext/nvfp4` — пример Llama3-8B с `quantization=te_nvfp4_no_rht` / `te_nvfp4`, `attention=cudnn_flash_te`, `ici_fsdp_parallelism=4`, `remat_policy=minimal_with_context_and_quantization`, seq 8192, BS 4, nsys.
    - *Источник:* [MaxText README](https://github.com/NVIDIA/JAX-Toolbox/blob/main/docs/frameworks/maxtext/README.md), [NVFP4 README](https://github.com/NVIDIA/JAX-Toolbox/blob/main/docs/frameworks/maxtext/nvfp4/README.md), [NVFP4 example script](https://github.com/NVIDIA/JAX-Toolbox/blob/main/docs/frameworks/maxtext/nvfp4/nvfp4_example.sh).
    - *Применимость:* **окружение/паттерны — требует проверки**: наш Axiom-проект прибит к JAX 0.11.2 и своим контейнерам; менять окружение на JAX-Toolbox контейнер ради флагов — отдельное решение (и не входит в эту задачу). 4-GPU FSDP-пример не применим к 1×GB10; полезны `minimal_with_context_and_quantization` (не рематериализовать квантизацию) и профилирование nsys.
    - *Эффект:* нет замера для нашего сценария.

---

## 3. Маленькие MoE: техники

### 3.1 Fine-grained experts и shared experts (DeepSeekMoE / DeepSeek-V3)

- **Суть.** DeepSeekMoE (arXiv:2401.06066, 11.01.2024): (1) *fine-grained expert segmentation* — разбить экспертов на `mN` более мелких и активировать `mK` из них (гибче комбинации, та же доля активных параметров); (2) *shared expert isolation* — выделить `K_s` общих экспертов, всегда активных, чтобы уменьшить избыточность routed-экспертов. Заявленные результаты: DeepSeekMoE 2B сравним с GShard 2.9B при 1.5× экспертном параметре/вычислениях; 16B ≈ LLaMA2 7B при ~40% вычислений; 145B ≈ DeepSeek 67B при ~28.5% (возможно 18.2%) вычислений. DeepSeek-V3 (arXiv:2412.19437, 27.12.2024, v2 18.02.2025): 671B total / 37B active на токен; в каждом MoE-слое **1 shared + 256 routed** экспертов, активируются **8** routed на токен, intermediate hidden эксперта 2048, не более 4 узлов на токен; auxiliary-loss-free load balancing; обучение 14.8T токенов, 2.788M H800 GPU-часов; FP8 training.
- **Источник:** [arXiv:2401.06066](https://arxiv.org/abs/2401.06066), [arXiv:2412.19437](https://arxiv.org/abs/2412.19437), [DeepSeek-V3 HTML v2](https://arxiv.org/html/2412.19437v2) (раздел архитектуры, «1 shared expert and 256 routed experts… 8 experts… at most 4 nodes»; раздел 3.3 FP8 Training).
- **Применимость к нам.** **Архитектурный выбор, не прямой рычаг MFU.** У нас уже fine-grained конфигурация: 64 эксперта top-1 при hidden 768 и expert inter 320 (отношение 320/768≈0.42; 64 эксперта — много при top-1). Дальнейшее дробление/увеличение числа экспертов уменьшит M и N каждого экспертного GEMM (сейчас в среднем 512 токенов на эксперта при micro=4 и 128 при micro=1 — и без того мало), то есть ударит по загрузке Tensor Core и вырастит долю launch/padding. Shared expert добавляет всегда активный dense-MLP (доп. FLOPs/память) — это качество/стабильность, а не MFU. DeepSeek-конфигурация (256+1, top-8, inter 2048) рассчитана на кластеры и большие матрицы; на single GB10 с 42.8M активных она не даст MFU.
- **Ожидаемый эффект.** На MFU — скорее отрицательный или нулевой; на качество при фиксированном активном compute — потенциально положительный (по бумагам), но требует отдельного quality-эксперимента. В отчёте помечаю: **не приоритет для «выжать TFLOPS»**.

### 3.2 Expert parallelism (EP)

- **Суть.** GShard (arXiv:2006.16668, 30.06.2020): лёгкие annotation API + расширение XLA для автоматического шардирования, обучили MoE-Transformer >600B параметров на 2048 TPU v3 за 4 дня. Switch Transformer (arXiv:2101.03961, 11.01.2021): в §5.4 expert+data parallelism — каждый core локально считает маршрутизацию, затем all-to-all размером `[E, C, d_model]` в bf16 (forward и backward); в Appendix D рекомендуют «one expert per core» для 2/4/8 экспертов; заявлены до 7× ускорения претрейна при том же compute и 4× против T5-XXL. DeepSpeed-MoE (arXiv:2201.05596, ICML 2022): архитектура MoE + оптимизация тренировки/инференса, заявлено 5× сокращение стоимости обучения авторегрессионной LM, 3.7× уменьшение размера модели, 7.3× inference-latency improvement — это не про EP-ускорение на одном устройстве. TE JAX: `docs/api/jax.rst` содержит `transformer_engine.jax.moe.moe`, `ep_bootstrap`, `ep_dispatch`, `ep_combine`, `EpSmConfig`; пример `moe_expert_parallel_jax.py` требует `mesh` с осью `ep` и один device per process; но в `docs/features/mixture_of_experts/mixture_of_experts.rst` написано: «The integrated JAX MoE layer currently requires multiple GPUs (at least two). A single-GPU JAX MoE example is not available through the public API.» MaxText EP: `ici_expert_parallelism`, `use_ring_of_experts` (all-gather/reduce-scatter вместо all-to-all), `enable_batch_split` (interleave 2 microbatch, TPU SparseCore overlap), `te_moe_block` (TE 2.19+, EP).
- **Источник:** [GShard](https://arxiv.org/abs/2006.16668), [Switch](https://arxiv.org/abs/2101.03961) (детали §5.4/Appendix D — [ar5iv](https://ar5iv.labs.arxiv.org/html/2101.03961)), [DeepSpeed-MoE](https://arxiv.org/abs/2201.05596), [TE API JAX](https://github.com/NVIDIA/TransformerEngine/blob/main/docs/api/jax.rst), [TE MoE doc](https://github.com/NVIDIA/TransformerEngine/blob/main/docs/features/mixture_of_experts/mixture_of_experts.rst), [MaxText MoE config](https://github.com/AI-Hypercomputer/maxtext/blob/main/docs/reference/core_concepts/moe_configuration.md), [MaxText sharding](https://github.com/AI-Hypercomputer/maxtext/blob/main/docs/guides/optimization/sharding.md), [MaxText batch_split](https://github.com/AI-Hypercomputer/maxtext/blob/main/docs/guides/optimization/batch_split.md).
- **Применимость к нам.** **Не применимо на single GB10**: одно устройство → `EP=1`, all-to-all нет. Наша модель (199.5M всего) помещается в 121 ГБ unified с запасом; EP нужен для моделей, не влезающих в память, или для масштабирования на много GPU. Кластер из 2–4 Sparks через ConnectX-7 200 Гбит/с технически возможен, но добавит межмашинные all-to-all и синхронизацию, а для 42.8M активных параметров это только замедлит шаг. MaxText `enable_batch_split`/`batch_split_ep` — TPU/SparseCore-специфичный EP-overlap, не для GB10; `use_ring_of_experts` тоже требует EP>1.
- **Ожидаемый эффект.** На 1×GB10 — 0; на multi-GPU — потенциально масштабирование модели/батча, но не рост tok/s одного устройства. **Не приоритет.**

### 3.3 Grouped GEMM / ragged dot / MoE-ядра

**Почему это релевантно.** При `micro=4, seq=8192` это 32 768 токенов; при top-1 64 эксперта средняя загрузка — 512 токенов/эксперт; при `micro=1` — 128. Каждый эксперт — GEMM примерно `M×768×320` (и обратный), то есть без grouped GEMM это 64 небольших GEMM на слой (или masked dense, см. 3.4). Grouped GEMM объединяет сегменты в один запуск, убирая launch/tail и позволяя лучше использовать Tensor Core.

1. **`jax.lax.ragged_dot` (встроенный JAX).**
   - *Суть:* «Ragged matrix multiplication»: block-diagonal grouped matmul; `lhs` `(m,k)`, `rhs` `(g,k,n)`, `group_sizes` `(g,)`; i-й блок `lhs` умножается на i-й срез `rhs`; есть `precision`, `preferred_element_type`, `group_offset`, `out_sharding`, `reduction_order`. Возвращает `(m,n)`.
   - *Источник:* [JAX `ragged_dot` docs](https://docs.jax.dev/en/latest/_autosummary/jax.lax.ragged_dot.html), [MaxText MoE config](https://github.com/AI-Hypercomputer/maxtext/blob/main/docs/reference/core_concepts/moe_configuration.md) (режим `sparse_matmul=True, use_tokamax_gmm=False, megablox=False`), [MaxText pallas/perf doc](https://github.com/AI-Hypercomputer/maxtext/blob/main/docs/guides/optimization/pallas_kernels_performance.md) (Megablox GMM для MoE; Pallas-путь).
   - *Применимость:* **применимо, высший приоритет проверки**. В JAX 0.11.2 примитив есть; но в доках JAX не описаны backend/GPU-ограничения и производительность, а в MaxText тонкие tile-настройки для JAX Ragged Dot заявлены только для forward (6 конфигов; INT8/FP8/BF16) — значит на GB10 обязательно проверить lowering (какой kernel получается в HLO/профиле), скорость fwd+bwd и парность. Если сейчас в нашем MoE цикл по 64 экспертам или masked dense — переход на `ragged_dot` даст основной выигрыш; если уже есть группировка — проверить, не лучше ли Tokamax.
   - *Ожидаемый эффект:* собственного замера в JAX docs нет; по `SPEED-PATH` `[оценка]`: MoE-часть 1.8–2.5×, шаг +10–25% при доле MoE 25–40%. Обязательна проверка парности (меняется порядок накопления).

2. **OpenXLA Tokamax `ragged_dot` (GPU + TPU, fwd+bwd).**
   - *Суть:* Tokamax — библиотека кастомных кернелов (JAX + Pallas, PyTorch API на TPU): MoE-блоки (grouped matmul, token gather/scatter, TopK), attention-варианты (paged, splash, gated deltanet, Kimi delta attention, MLA), autotuning/benchmarking. В таблице supported ops: `ragged_dot` — **GPU, TPU**, PyTorch/API ✅, **Bwd Pass ✅**, «Performs grouped matrix multiplication (MegaBlocks; drop-in for `jax.lax.ragged_dot`, with gmm_v2 as one of its TPU backends)».
   - *Источник:* [Tokamax README](https://github.com/openxla/tokamax), [Tokamax supported ops](https://openxla.org/tokamax/supported_ops).
   - *Применимость:* **применимо, требует проверки**. Это ближайший готовый JAX-путь к GPU grouped GEMM с backward, если встроенный `ragged_dot` в JAX 0.11.2 на GB10 lowering-ится неоптимально. Проверить: версию Tokamax, совместимость с JAX 0.11.2/CUDA 13.0/GB10 (Blackwell sm_121?), наличие GPU-ядра для наших dtype/shape (BF16/FP8), benchmark на нашей конфигурации, парность. В `docs` Tokamax упоминает `kda`/ML attention только для TPU — не путать с нашим KDA (у нас свой); для MoE `ragged_dot` GPU заявлен.
   - *Ожидаемый эффект:* в источниках нет замера для GB10; ожидание как в п. 1 (по нашей оценке 10–25% шага), проверить на месте.

3. **`prefuse_moe_weights` (MaxText): объединить две up-проекции эксперта в один grouped GEMM.**
   - *Суть:* при `sparse_matmul=True` фьюзит два FFN1 grouped GEMM (`wi_0` и `wi_1`) в один вызов; веса хранятся `(num_experts, embed_dim, 2*mlp_dim)`, активации читаются из HBM один раз на forward вместо двух; backend-agnostic — работает с Megablox, JAX Ragged Dot, Tokamax. Также упомянут `moe_unsliced_prefused_wi` (передавать fused `wi` через `shard_map` одним операндом; TP=1).
   - *Источник:* [MaxText MoE config](https://github.com/AI-Hypercomputer/maxtext/blob/main/docs/reference/core_concepts/moe_configuration.md), [base.yml](https://github.com/AI-Hypercomputer/maxtext/blob/main/src/maxtext/configs/base.yml) (`prefuse_moe_weights`, `moe_unsliced_prefused_wi`).
   - *Применимость:* **требует проверки**. Если в нашем эксперте gated MLP с двумя up-матрицами (wi_0/wi_1), объединение уменьшает число запусков и трафик HBM; если эксперт уже одно-матричный/иная схема — не применимо. Проверить layout/парность.
   - *Ожидаемый эффект:* нет численного замера в doc; качественно — меньше HBM-трафика и один GEMM вместо двух.

4. **`use_custom_sort_vjp` (MaxText): эффективный backward для сортировки/роутинга.**
   - *Суть:* заменяет неэффективный scatter-add, который XLA генерирует для `jax.numpy.take` в backward, на кастомный VJP sort при sparse matmul.
   - *Источник:* [MaxText MoE config](https://github.com/AI-Hypercomputer/maxtext/blob/main/docs/reference/core_concepts/moe_configuration.md), [base.yml](https://github.com/AI-Hypercomputer/maxtext/blob/main/src/maxtext/configs/base.yml).
   - *Применимость:* **применимо как паттерн**, если наш grouped/routing путь использует `jnp.take`/сортировку токенов; проверить профиль backward на наличие scatter-add. Не готовый флаг Axiom.
   - *Ожидаемый эффект:* не измерен в источнике; потенциально снижает долю backward-ядер сортировки/рассеивания.

5. **Megablox в MaxText — TPU-only Pallas (НЕ GPU).**
   - *Суть:* `src/maxtext/kernels/megablox/backend.py`: docstring «Grouped matrix multiplication kernels for TPU written in Pallas»; `common.py`: `tpu_kind()` и проверки, для не-TPU кидает `NotImplementedError`; файлы `pallas_mosaic_tpu_v2_gmm_kernel.py`, `pallas_mosaic_tpu_v2_tgmm_kernel.py`.
   - *Источник:* [MaxText megablox/backend.py](https://github.com/AI-Hypercomputer/maxtext/blob/main/src/maxtext/kernels/megablox/backend.py), [common.py](https://github.com/AI-Hypercomputer/maxtext/blob/main/src/maxtext/kernels/megablox/common.py), [MaxText MoE config](https://github.com/AI-Hypercomputer/maxtext/blob/main/docs/reference/core_concepts/moe_configuration.md).
   - *Применимость:* **не применимо на GB10** (в текущем MaxText это TPU Pallas-ветка). Не путать с PyTorch MegaBlocks ниже.
   - *Ожидаемый эффект:* 0.

6. **MegaBlocks (Databricks, PyTorch/CUDA).**
   - *Суть:* dropless-MoE (dMoE) как block-sparse операции; не дропает токены и убирает `capacity_factor`; заявлено до **40%** быстрее MoEs с Tutel (лучший capacity factor) и до **2.4×** быстрее dense Transformers с Megatron-LM; ставится `pip install megablocks`, `megablocks[gg]` даёт grouped GEMM (`mlp_impl='grouped'`, рекомендуют для Hopper); интегрирован с Megatron-LM (data/expert/pipeline parallel), PyTorch.
   - *Источник:* [arXiv:2211.15841](https://arxiv.org/abs/2211.15841), [databricks/megablocks README](https://github.com/databricks/megablocks).
   - *Применимость:* **напрямую не применимо к JAX** (нет JAX API; CUDA/PyTorch). Полезно как дизайн-референс (dropless/block-sparse/grouped GEMM) и как источник оценок порядка эффекта; порт через CuTe DSL/custom call — отдельный крупный проект, дешевле проверить JAX `ragged_dot`/Tokamax. Заявленные 40%/2.4× — на другом железе/моделях/фреймворке, не переносить как ожидание для GB10.
   - *Ожидаемый эффект:* ориентир для MoE-кернелов, не прямой замер.

7. **Triton grouped GEMM / `triton_kernels` (OpenAI/Triton).**
   - *Суть:* `python/triton_kernels/triton_kernels/matmul.py` (`matmul_ogs`): Matrix Multiplication + Outer Gather/Scatter — grouped matmul с `gather_indx`/`scatter_indx`, fused gather/scatter, ragged metadata, поддержка MXFP/NVFP layouts (`BlackwellActMXScaleLayout`, `BlackwellMX4ValueShuffledLayout`, `RaggedTensorMetadata`), `fused_comm` для распределённых; PyTorch/Triton-ориентировано. XLA-путь `xla_gpu_enable_triton_gemm` / `triton_gemm_any` — отдельный (кампания уже закрыла: хуже).
   - *Источник:* [triton_kernels/matmul.py](https://github.com/triton-lang/triton/blob/main/python/triton_kernels/triton_kernels/matmul.py), [triton_kernels tree](https://github.com/triton-lang/triton/tree/main/python/triton_kernels), [JAX GPU performance tips](https://docs.jax.dev/en/latest/gpu_performance_tips.html).
   - *Применимость:* **напрямую не применимо к JAX** (это PyTorch-обвязка; XLA Triton emitter — другой путь и уже проверен отрицательно). Можно подсмотреть идеи (fused gather/scatter, ragged metadata), но реализовать в JAX можно через Pallas/CuTe DSL, что дорого. `xla_gpu_cublas_fallback` — только если включать Triton GEMM.
   - *Ожидаемый эффект:* прямого нет.

8. **TransformerEngine JAX `grouped_dense` / `moe` / EP.**
   - *Суть:* TE JAX `dense.grouped_dense(x, kernel, group_sizes=..., bias=...)` — один grouped dense вызов вместо цикла по экспертам (`x` — expert-contiguous токены, `kernel [E,H,F]`, `group_sizes [E]` int32 на устройстве; пример `grouped_linear_jax.py`). TE MoE doc: grouped GEMM сохраняет token counts на устройстве, избегая host sync и помогая CUDA graph capture; при MXFP8 нужно паддить блок токенов каждого эксперта до кратности 128 строкам и передавать padded counts в `group_sizes`; fused grouped MLP (FC1+активация+FC2) требует FFN dim, кратного 128, и поддержки на SM100/103/107, BF16/MXFP8/NVFP4; NVFP4 требует отдельные веса на эксперта. Интегрированный TE JAX MoE слой требует **≥2 GPU**; standalone token permutation/unpermutation в публичном JAX API отсутствуют; `te_moe_block` в MaxText требует TE 2.19+ с expert-parallel MoE.
   - *Источник:* [TE MoE doc](https://github.com/NVIDIA/TransformerEngine/blob/main/docs/features/mixture_of_experts/mixture_of_experts.rst), [grouped_linear_jax.py](https://github.com/NVIDIA/TransformerEngine/blob/main/docs/features/mixture_of_experts/grouped_linear_jax.py), [TE JAX API](https://github.com/NVIDIA/TransformerEngine/blob/main/docs/api/jax.rst), [MaxText MoE config](https://github.com/AI-Hypercomputer/maxtext/blob/main/docs/reference/core_concepts/moe_configuration.md).
   - *Применимость:* **частично/требует проверки**. `grouped_dense` сам по себе может работать на одном GPU (пример JAX), но это зависимость TE+Flax/совместимость с JAX 0.11.2/GB10 и наш кастомный слой; `moe`/MoE-слой — **не применимо на single GB10** (≥2 GPU, нет permutation в JAX). `te_moe_block` в MaxText — не для нас.
   - *Ожидаемый эффект:* grouped GEMM как таковой (см. п. 1–2); TE-специфичного замера для single GB10 нет.

9. **Pallas Mosaic GPU и CuTe DSL для кастомных MoE-ядер (крайний вариант).**
   - *Суть:* Pallas — JAX kernel language; Mosaic GPU backend поддерживает Hopper (wgmma) и Blackwell (`tcgen05`, TMEM; `plgpu.emit_pipeline`, `plgpu.SMEM`, `plgpu.ACC`, явная синхронизация). CuTe DSL в JAX (`cutlass.jax.cutlass_call`) оборачивает `@cute.jit` как JAX custom call; требования: SM 8.0+ (рекомендовано 9.0+), CUDA 12.9/13.1, JAX 0.8.1+, CUTLASS 4.4+, Python 3.10+; пример simple tiled GEMM **не превосходит cuBLAS**; ценность — в кастомных fusion/нестандартных layout/mixed precision, которых нет в cuBLAS. MaxText Pallas doc: Pallas оправдан на ragged/irregular (MoE), bandwidth-bound и нестандартных операциях; для обычных dense GEMM XLA уже силён; сложность/поддержка/autodiff (нужен custom_vjp) высокие.
   - *Источник:* [Pallas index](https://docs.jax.dev/en/latest/pallas/index.html), [Pallas GPU quickstart](https://docs.jax.dev/en/latest/pallas/gpu/quickstart.html), [CuTe DSL in JAX](https://docs.jax.dev/en/latest/notebooks/cute_dsl_jax.html), [MaxText Pallas performance](https://github.com/AI-Hypercomputer/maxtext/blob/main/docs/guides/optimization/pallas_kernels_performance.md).
   - *Применимость:* **не приоритет; только после профиля**. Если `ragged_dot`/Tokamax не дадут нужного или обнаружится конкретное узкое место (например, KDA scan/fusion или MoE combine), Pallas/CuTe — инструмент. Писать с нуля grouped GEMM на GB10 без явного профиля — высокий риск/затраты; CuTe DSL требует минимум CUDA 12.9 (рекомендовано 13.1), на DGX Spark сейчас 13.0.3 — выше минимума, но ниже рекомендованной; проверить совместимость/обновление/контейнер.
   - *Ожидаемый эффект:* в источниках нет численных обещаний для наших форм; «simple GEMM не быстрее cuBLAS».

### 3.4 Capacity / padding / token dropping / load balancing

- **Формула и замеры Switch.** Expert capacity = `(tokens per batch / num experts) × capacity factor` (Eq. 3). Capacity factor >1 создаёт буфер против дисбаланса; высокий CF — wasted compute/memory (пустые слоты), низкий — overflow/дропы. В Table 1 (Switch-Base, 128 экспертов, 32 TPUv3) speed: CF 2.0 → **860** ex/s, 1.25 → **910**, 1.0 → **1000** (MoE-Base: 2.0 → 840, 1.25 → 790, 1.0 → 860); качество при 100k шагов: NLLP -1.554/-1.553/-1.561 (без принципиальной разницы). Дропы токенов обычно **<1%** (токен идёт через residual). Under-capacity эксперты паддятся — «inefficient use of hardware, but mathematically correct». No-Token-Left-Behind (перенаправление overflow ко второму эксперту) не дал эмпирических улучшений. Load-balancing loss: `loss = α · N · Σ f_i P_i`, α=1e-2, `f_i` — доля токенов, `P_i` — доля вероятности; минимум при равномерном `1/N`.
  - *Источник:* [Switch Transformer arXiv:2101.03961](https://arxiv.org/abs/2101.03961), детали — [ar5iv HTML](https://ar5iv.labs.arxiv.org/html/2101.03961).
- **MaxText-механика.** `sparse_matmul=True` использует специализированные kernels (Tokamax Ragged Dot/Megablox/JAX Ragged Dot) и «is generally faster for MoE»; `sparse_matmul=False` — dense с маскированием (для проверки корректности или dropping-стратегии). `capacity_factor > 0` (EF=-1) — только с dense; `ragged_buffer_factor` (sparse): >0 — явный буфер с возможным дропом при превышении, -1 — worst-case буфер без дропов. `moe_dropless_fallback` = `step`/`layer` позволяет тренироваться с уменьшенным capped-буфером, гарантируя отсутствие дропов (за счёт replay шага или per-layer `lax.cond`; требует `use_ring_of_experts=True, use_ragged_sort=True`); `moe_log_max_load_ratio` логирует `learning/moe_max_load_ratio` — по нему можно подбирать `ragged_buffer_factor`; `moe_exclude_padding_from_routing` исключает padding-токены из MoE-роутинга/буфера/load-balance (важно для packed батчей).
  - *Источник:* [MaxText MoE config](https://github.com/AI-Hypercomputer/maxtext/blob/main/docs/reference/core_concepts/moe_configuration.md), [base.yml](https://github.com/AI-Hypercomputer/maxtext/blob/main/src/maxtext/configs/base.yml).
- **Load balancing без aux loss.** DeepSeek-V3: auxiliary-loss-free load balancing (bias в router score, обновляемый по load); TE `expert_bias` (sigmoid/sqrtsoftplus: bias добавляется к score только для top-k выбора, не меняет routing weights; обновлять между шагами: перегруженным — ниже, недогруженным — выше); MaxText `routed_bias`, `routed_bias_update_rate` (обновление `rate * sign(mean_load - load)`), а также sequence-wise balance loss (DeepSeek V4 в MaxText). На single GB10 баланс важен не для коммуникаций (их нет), а чтобы max эксперт не раздувал padded buffer/не вызывал дропы и tail-эффект.
  - *Источник:* [DeepSeek-V3 arXiv:2412.19437](https://arxiv.org/abs/2412.19437), [TE MoE load balancing](https://github.com/NVIDIA/TransformerEngine/blob/main/docs/features/mixture_of_experts/mixture_of_experts.rst), [MaxText MoE config](https://github.com/AI-Hypercomputer/maxtext/blob/main/docs/reference/core_concepts/moe_configuration.md).
- **Применимость к нам.** **Применимо частично.** Если наш MoE сейчас реализован как dense-маска по 64 экспертам — это катастрофа по MFU (64× лишних вычислений), но в контексте SPEED-PATH говорится о «64 мелких GEMM» / классическом grouped GEMM, значит, скорее всего, цикл/сегменты по экспертам. В любом случае:
  1) держать dropless path `sparse_matmul`-типа (grouped/ragged), не dense masked;
  2) если буфер статичен — оценить padding до тайла (например, до 128 строк для MXFP8/TE) и max load; мониторить `max_load_ratio`; не ставить слишком большой worst-case буфер, если он увеличивает цену;
  3) token dropping без нужды не включать (качество; по Switch drop <1%, но при нашем маленьком батче на эксперта 128–512 строк дисбаланс может быть существеннее);
  4) балансировка (bias/aux loss) — если эмпирика покажет перекос; это меняет роутинг и требует проверки качества.
- **Ожидаемый эффект.** По Switch замер: CF 1.0 vs 2.0 ≈ +16% speed на Switch-Base (1000 vs 860 ex/s; MoE-Base +2%) — но это TPUv3/другая модель; для нашего случая главный эффект — избежать padding/dense-раздутия и дропов, а не конкретные 16%. Точный эффект зависит от распределения токенов по экспертам; измерить `max_load_ratio` и долю padded-строк.

### 3.5 Batch size scaling

- **Суть.** Увеличение `micro_batch` (или `micro × seq`, т.е. числа токенов на микробатч) увеличивает M в GEMM экспертов: больше строк на один вызов → выше arithmetic intensity и загрузка Tensor Core, меньше доля launch/fixed overhead. NVIDIA B200-док: «Increase batch sizes where possible: larger batch sizes can improve GeMM kernel efficiency» (в контексте большего объёма памяти B200 180GB). MaxText: для выбора batch/remat использовать arithmetic intensity / roofline и `estimator` (AOT-поиск OOM-границы); `reuse_example_batch=1` для изоляции от data pipeline; remat-политики от `minimal_with_context` (быстрее, больше HBM) до `full` (медленнее, меньше HBM). TE speedups прямо связывает выигрыш low-precision с `micro_batch_size * sequence_length`.
  - *Источник:* [JAX-Toolbox GPU_performance.md](https://github.com/NVIDIA/JAX-Toolbox/blob/main/docs/GPU_performance.md), [MaxText benchmark_and_performance.md](https://github.com/AI-Hypercomputer/maxtext/blob/main/docs/guides/optimization/benchmark_and_performance.md), [TE speedups.rst](https://github.com/NVIDIA/TransformerEngine/blob/main/docs/features/low_precision_training/speedups.rst).
- **Применимость к нам.** **Применимо, но упор в память.** Уже `micro=4` (лидерский стек): `4 × 8192 = 32768` токенов, среднее 512 токенов/эксперт при top-1 64 (при `micro=2` — 256, при 1 — 128). Пик памяти при B=4 ~82.5 ГиБ при кэпе 88 ГиБ и `MEM_FRACTION=0.72`; `micro=8` (65536 токенов, 1024/эксперт) потребует ~вдвое больше памяти — без снижения remat/seq/оптимизатора не влезет. Увеличение `accum` (262144 → 524288) не меняет M в GEMM на микробатч, а лишь частоту обновления весов; на MFU шага влияет слабо (больше шагов без optimizer, но micro GEMM те же). Проверить `micro=6` (или 8) с более агрессивным remat/меньшим seq — отдельный эксперимент с контролем OOM/троттлинга; `micro=4` уже дало прирост относительно 2 (`SPEED-PATH [оценка]` 5–10% на 1→4; фактический замер нового стека — в соседней задаче `mfu_hunt`).
- **Ожидаемый эффект.** В официальных источниках численного процента нет; качественно — рост эффективности GEMM/уменьшение доли накладных. Наш потолок по памяти — B=4; ждать большого прироста от дальнейшего batch scaling без изменения памяти не стоит.

### 3.6 Sequence packing

- **Суть.** Упаковка нескольких примеров переменной длины в одну фиксированную последовательность (например, 8192) с массивами `*_segmentation` и `*_position`, чтобы attention/позиции не смешивались между документами. MaxText: `packing: true` (дефолт) в `base.yml`; `grain_packing_type: 'first_fit'` (также `best_fit`, `concat_then_split`), `packing_max_segments_per_sample: 25`, `reset_attention_mask: true` (сброс attention/позиций после EOD), `eod_mask_loss`; `src/maxtext/input_pipeline/packing/sequence_packing.py` (адаптировано из mesh-tf) создаёт `inputs_segmentation`, `inputs_position`, `targets_segmentation`, `targets_position`; `max_segments_per_seq` (для TE `DotProductAttention`: на GPU ставить ~32, иначе TE может падать/повреждать данные при слишком большом числе сегментов); `moe_exclude_padding_from_routing` — если packed-батч содержит padding, не пускать его в MoE-роутинг/буфер. Grain docs: packing работает через буферы; `packing: true` в примере config; `grain_elastic_num_shards` и т.п. — для multi-host.
  - *Источник:* [MaxText base.yml](https://github.com/AI-Hypercomputer/maxtext/blob/main/src/maxtext/configs/base.yml) (строки 1261–1275, 1326, 1360–1362), [sequence_packing.py](https://github.com/AI-Hypercomputer/maxtext/blob/main/src/maxtext/input_pipeline/packing/sequence_packing.py), [MaxText MoE config](https://github.com/AI-Hypercomputer/maxtext/blob/main/docs/reference/core_concepts/moe_configuration.md), [MaxText Grain guide](https://github.com/AI-Hypercomputer/maxtext/blob/main/docs/guides/data_input_pipeline/data_input_grain.md).
- **Применимость к нам.** **Применимо только если есть padding/переменные длины.** Для претрейна `199m-48k` данные, судя по `SPEED-PATH`/ADR-019, уже подаются как последовательности 8192 токенов (непрерывный поток/документы), поэтому packing, скорее всего, уже де-факто выполняется (EOD/reset attention) и дополнительного ускорения претрейна не даст. Для SFT/eval/коротких доменных документов packing может убрать долю пустых токенов; выигрыш пропорционален доле padding (если в среднем длина документа сильно меньше 8192 — эффект большой). Риски: нужно протащить `segmentation` в нашу кастомную MLA/KDA-внимание (иначе cross-document attention и порча качества) и в MoE (padding-токены не должны маршрутизироваться/занимать capacity); для TE-attention — ограничение `max_segments_per_seq`; проверить `reset_attention_mask`/позиции.
  - *Ожидаемый эффект.* В MaxText docs **нет численного замера**; эффект = доля устранённого padding (может быть от 0 до кратного на коротких данных); на претрейне с полными 8192 — около 0. Не приоритет для MFU претрейна.

---

## 4. Сводная таблица применимости

| # | Техника | Статус для JAX 0.11.2 + XLA + 1×GB10 | Ожидаемый эффект / замер источника | Основной источник |
|---:|---|---|---|---|
| 1 | Ограничить command buffer `FUSION,CUSTOM_CALL` (B200-совет) | **требует проверки** (GB10 ≠ B200; дефолт — 8 типов) | нет чисел; «improves on all B200 models» | [NVIDIA GPU_performance.md](https://github.com/NVIDIA/JAX-Toolbox/blob/main/docs/GPU_performance.md) |
| 2 | Command buffer `WHILE` | **уже закрыто: +2% хуже** (кампания) | −2% | ADR-054/контекст; [xla.proto](https://github.com/openxla/xla/blob/main/xla/xla.proto) |
| 3 | `xla_gpu_graph_min_graph_size` (деф. 5) | **требует проверки**, низкий приоритет | неизвестно | [debug_options_flags.cc](https://github.com/openxla/xla/blob/main/xla/debug_options_flags.cc) |
| 4 | `xla_gpu_command_buffer_unroll_loops` (деф. false) | **требует проверки**, низкий приоритет (WHILE уже хуже) | неизвестно | [xla.proto](https://github.com/openxla/xla/blob/main/xla/xla.proto) |
| 5 | CB telemetry | **недоступно** (нужен CUDA 13.2+, на DGX Spark 13.0.3) | — | [xla.proto](https://github.com/openxla/xla/blob/main/xla/xla.proto), [Release Notes](https://docs.nvidia.com/dgx/dgx-spark/release-notes.html) |
| 6 | `JAX_OPTIMIZATION_LEVEL=O1` | **требует проверки** (полезен в основном while-loop unrolling на 1 GPU) | в источнике без чисел | [NVIDIA GPU_performance.md](https://github.com/NVIDIA/JAX-Toolbox/blob/main/docs/GPU_performance.md) |
| 7 | `xla_gpu_enable_latency_hiding_scheduler` | **не применимо/низкий приоритет** на 1 GPU (нет коллективов) | для multi-GPU overlap; 1 GPU — ~0 | [OpenXLA flags guidance](https://openxla.org/xla/flags_guidance) |
| 8 | `xla_gpu_enable_while_loop_double_buffering=true` | **применимо, требует проверки** (scan/циклы; риск памяти) | не измерен в источниках | [NVIDIA GPU_performance.md](https://github.com/NVIDIA/JAX-Toolbox/blob/main/docs/GPU_performance.md) |
| 9 | `xla_gpu_enable_custom_fusions=true` + `address_computation_fusion=true` | **применимо, требует проверки** (DUS/scan; у MaxText предупреждение о падениях) | не измерен; качественно — убрать копии DUS | [NVIDIA GPU_performance.md](https://github.com/NVIDIA/JAX-Toolbox/blob/main/docs/GPU_performance.md), [MaxText README](https://github.com/NVIDIA/JAX-Toolbox/blob/main/docs/frameworks/maxtext/README.md) |
| 10 | `xla_gpu_cudnn_gemm_fusion=true` | **требует проверки** | не измерен | [NVIDIA GPU_performance.md](https://github.com/NVIDIA/JAX-Toolbox/blob/main/docs/GPU_performance.md) |
| 11 | `xla_gpu_autotune_level` (деф. 4; у нас 1) | **уже 1 в лидерском стеке**; не трогать без замера | 0/1/4 — compile/correctness, не MFU | [xla.proto](https://github.com/openxla/xla/blob/main/xla/xla.proto), [flags.cc](https://github.com/openxla/xla/blob/main/xla/debug_options_flags.cc) |
| 12 | `triton_gemm` / `triton_gemm_any` | **уже закрыто** (хуже; не повторять без новых данных) | отрицательный результат кампании | ADR-054/контекст; [JAX GPU tips](https://docs.jax.dev/en/latest/gpu_performance_tips.html) |
| 13 | bf16 compute/master | **уже включено** (bf16 + kahan) | — | [JAX GPU tips](https://docs.jax.dev/en/latest/gpu_performance_tips.html) |
| 14 | Native XLA-FP8 | **уже `AXIOM_GEMM_FP8=1`**; проверить HLO-паттерн/скейлы | замеров в доке нет; теоретически ~2× GEMM | [NATIVE_FP8.md](https://github.com/NVIDIA/JAX-Toolbox/blob/main/docs/NATIVE_FP8.md) |
| 15 | `jax.nn.scaled_dot_general` (MXFP8/MXFP4/NVFP4) | **требует проверки** (наличие в JAX 0.11.2, GB10 backend, точность) | замеров в доке нет | [JAX scaled_dot_general](https://docs.jax.dev/en/latest/_autosummary/jax.nn.scaled_dot_general.html) |
| 16 | TE JAX MXFP8/NVFP4/DelayedScaling | **требует проверки/большая интеграция**; TE MoE — ≥2 GPU | B300 5B: 1.44×/2.03×/1.61×, но малые GEMM могут медленнее | [TE speedups](https://github.com/NVIDIA/TransformerEngine/blob/main/docs/features/low_precision_training/speedups.rst), [TE JAX](https://github.com/NVIDIA/TransformerEngine/blob/main/docs/examples/te_jax_integration.rst) |
| 17 | NVFP4-претрейн | **research bet**, не готовый флаг Axiom | 12B/10T ≈ FP8 по качеству; ускорение в абстракте не указано | [arXiv:2509.25149](https://arxiv.org/abs/2509.25149) |
| 18 | GB10: троттлинг/питание/термоконтроль | **применимо как диагностика** | не ускоряет само; выявляет потери | [DGX Spark Hardware](https://docs.nvidia.com/dgx/dgx-spark/hardware.html) |
| 19 | UMA: swap/`cudaMemGetInfo`/buffer cache | **применимо для диагностики памяти** | предотвращает OOM/swap-тормоз | [Known Issues](https://docs.nvidia.com/dgx/dgx-spark/known-issues.html) |
| 20 | Playbook-jax NVIDIA | **справочно** (туториал, не тюнинг LLM) | 0 | [playbook-jax](https://github.com/NVIDIA/dgx-spark-playbooks/blob/main/nvidia/playbook-jax/README.md) |
| 21 | Не ставить `CUDA_DEVICE_MAX_CONNECTIONS=1` на Blackwell | **гипотеза/требует проверки** (у нас не выставлен — ок) | на B200 медленнее; на Hopper иначе | [NVIDIA GPU_performance.md](https://github.com/NVIDIA/JAX-Toolbox/blob/main/docs/GPU_performance.md) |
| 22 | MaxText GPU flags (collectives, pipelined, NCCL) | **не применимо** на 1 GPU (кроме while-loop double buffering / remat) | H100-замер 0.721 с/шаг (LLaMA2-7B) — не наш кейс | [MaxText README](https://github.com/NVIDIA/JAX-Toolbox/blob/main/docs/frameworks/maxtext/README.md) |
| 23 | Pathways | **не применимо** (single host) | 0 | [MaxText Pathways](https://github.com/AI-Hypercomputer/maxtext/blob/main/docs/run_maxtext/run_maxtext_via_pathways.md) |
| 24 | Fine-grained experts + shared expert | **архитектурный выбор, не MFU-рычаг**; дробление ухудшит мелкие GEMM | по бумагам качество/активный compute; MFU скорее − | [DeepSeekMoE](https://arxiv.org/abs/2401.06066), [DeepSeek-V3](https://arxiv.org/abs/2412.19437) |
| 25 | Expert parallelism | **не применимо** на 1×GB10 (`EP=1`); multi-Spark добавит all-to-all | 0 на 1 GPU; масштабирование только на кластере | [Switch](https://arxiv.org/abs/2101.03961), [GShard](https://arxiv.org/abs/2006.16668), [TE MoE](https://github.com/NVIDIA/TransformerEngine/blob/main/docs/features/mixture_of_experts/mixture_of_experts.rst) |
| 26 | `jax.lax.ragged_dot` | **применимо, высший приоритет** (проверить lowering/парность на GB10) | [оценка] MoE 1.8–2.5×, шаг +10–25% | [JAX ragged_dot](https://docs.jax.dev/en/latest/_autosummary/jax.lax.ragged_dot.html), [MaxText MoE](https://github.com/AI-Hypercomputer/maxtext/blob/main/docs/reference/core_concepts/moe_configuration.md) |
| 27 | Tokamax `ragged_dot` (GPU) | **применимо, требует проверки** (GPU+fwd/bwd заявлены) | замеров на GB10 нет | [Tokamax supported ops](https://openxla.org/tokamax/supported_ops), [Tokamax](https://github.com/openxla/tokamax) |
| 28 | `prefuse_moe_weights` | **требует проверки** (если 2 up-проекции) | меньше HBM-трафика/запусков; без чисел | [MaxText MoE](https://github.com/AI-Hypercomputer/maxtext/blob/main/docs/reference/core_concepts/moe_configuration.md) |
| 29 | `use_custom_sort_vjp` | **применимо как паттерн** (если backward scatter-add болит) | без чисел | [MaxText MoE](https://github.com/AI-Hypercomputer/maxtext/blob/main/docs/reference/core_concepts/moe_configuration.md) |
| 30 | Megablox в MaxText | **не применимо** (TPU-only Pallas) | 0 | [MaxText backend.py](https://github.com/AI-Hypercomputer/maxtext/blob/main/src/maxtext/kernels/megablox/backend.py) |
| 31 | MegaBlocks (PyTorch) | **не применимо напрямую** (CUDA/PyTorch; дизайн-референс) | 40% vs Tutel, 2.4× vs dense Megatron (не наш замер) | [MegaBlocks README](https://github.com/databricks/megablocks), [arXiv:2211.15841](https://arxiv.org/abs/2211.15841) |
| 32 | Triton grouped GEMM (`triton_kernels`) | **не применимо напрямую** (PyTorch/Triton); XLA Triton GEMM закрыт | 0; идеи — для Pallas/CuTe | [triton_kernels matmul.py](https://github.com/triton-lang/triton/blob/main/python/triton_kernels/triton_kernels/matmul.py) |
| 33 | TE JAX `grouped_dense` / интегрированный MoE | `grouped_dense` — **требует проверки**; интегрированный MoE — **не применимо** (≥2 GPU, нет permutation в JAX) | без замера на 1 GPU | [TE MoE doc](https://github.com/NVIDIA/TransformerEngine/blob/main/docs/features/mixture_of_experts/mixture_of_experts.rst) |
| 34 | Pallas Mosaic GPU / CuTe DSL | **только после профиля**, высокий риск/затраты | simple GEMM не быстрее cuBLAS; выигрыш — в кастомных fusion | [Pallas GPU](https://docs.jax.dev/en/latest/pallas/gpu/quickstart.html), [CuTe DSL](https://docs.jax.dev/en/latest/notebooks/cute_dsl_jax.html) |
| 35 | Capacity factor / token dropping | **применимо с оговорками**; лучше dropless grouped; dense masked — нет | Switch: CF 1.0 vs 2.0 = 1000 vs 860 ex/s; дропы <1% | [Switch](https://arxiv.org/abs/2101.03961), [MaxText MoE](https://github.com/AI-Hypercomputer/maxtext/blob/main/docs/reference/core_concepts/moe_configuration.md) |
| 36 | `ragged_buffer_factor` / `moe_dropless_fallback` / `moe_log_max_load_ratio` | **применимо как паттерн** (мониторить max load) | без числа; снижает padding/дропы | [MaxText MoE](https://github.com/AI-Hypercomputer/maxtext/blob/main/docs/reference/core_concepts/moe_configuration.md) |
| 37 | Load balancing bias / aux-free | **требует проверки** (если есть перекос; меняет роутинг/качество) | без числа; DeepSeek-V3/ TE `expert_bias` | [DeepSeek-V3](https://arxiv.org/abs/2412.19437), [TE MoE](https://github.com/NVIDIA/TransformerEngine/blob/main/docs/features/mixture_of_experts/mixture_of_experts.rst) |
| 38 | Batch size scaling | **применимо, упор в память** (micro=4 уже; B=4 ~82.5 ГиБ / cap 88) | официального % нет; [оценка] 5–10% micro 1→4 | [NVIDIA GPU_performance.md](https://github.com/NVIDIA/JAX-Toolbox/blob/main/docs/GPU_performance.md), [MaxText benchmark](https://github.com/AI-Hypercomputer/maxtext/blob/main/docs/guides/optimization/benchmark_and_performance.md) |
| 39 | Sequence packing | **применимо для SFT/eval/переменных длин**; претрейн уже 8192 — эффект ~0 | без замера; пропорционально padding | [MaxText base.yml](https://github.com/AI-Hypercomputer/maxtext/blob/main/src/maxtext/configs/base.yml), [sequence_packing.py](https://github.com/AI-Hypercomputer/maxtext/blob/main/src/maxtext/input_pipeline/packing/sequence_packing.py) |
| 40 | `float32_weight_sum=False` (MoE combine) | **требует проверки** (только HBM-bound; точность) | не измерен | [MaxText MoE](https://github.com/AI-Hypercomputer/maxtext/blob/main/docs/reference/core_concepts/moe_configuration.md) |

---

## 5. Рекомендуемый порядок проверок (без запусков на GB10 в этой задаче)

1. **Профиль шага (обязательно до флагов).** `nsys`/`jax.profiler.trace` вокруг 2–3 прогретых шагов; доля времени по группам ядер (GEMM / KDA-scan / MoE dispatch-sort-combine / elementwise / memory), число ядер на токен, пик памяти. Зафиксировать частоты/температуру (`nvidia-smi -q -d PERFORMANCE`) — нет ли `SW/HW Thermal Slowdown`/`SW Power Cap`. Если MoE >25–40% — приоритет grouped GEMM; если доминирует scan/KDA — приоритет fusion/while-loop/double-buffer; если elementwise/dtype — приоритет fusion/FP8/bf16.
2. **Grouped GEMM для MoE (наибольший ожидаемый эффект).** Если сейчас цикл по 64 экспертам/masked dense — прототип `jax.lax.ragged_dot` (или Tokamax `ragged_dot` GPU, если встроенный lowering плох на GB10): forward+backward, `group_sizes` (int32), `preferred_element_type`, проверить парность на 2–3 шагах/логах; применить `prefuse_moe_weights`, если у эксперта две up-проекции, и `use_custom_sort_vjp`-паттерн, если в профиле есть scatter-add. Ожидание `[оценка]`: MoE-часть 1.8–2.5×, шаг +10–25% (проверить на месте; веб-замеров GB10 нет). Контроль: OOM, память, скорость, loss.
3. **Capacity/padding/load balance.** Убедиться, что путь dropless/sparse; если буфер фиксированный — измерить распределение токенов по экспертам (max/mean load ratio), размер padding до тайла; не включать dropping без нужды; при перекосе — bias/aux-free (с проверкой качества). Никогда не возвращаться к dense masked `sparse_matmul=False` на 64 экспертах (64× compute).
4. **Дешёвые XLA-флаги (A/B по одному, с фиксацией compile time и памяти).**
   - command buffer: дефолтный набор (как в текущей сборке) vs `--xla_gpu_enable_command_buffer=FUSION,CUSTOM_CALL` vs `""` (полное выключение); помнить, что `WHILE` уже дал −2%.
   - `--xla_gpu_enable_while_loop_double_buffering=true` (и/или `JAX_OPTIMIZATION_LEVEL=O1`).
   - `--xla_gpu_enable_custom_fusions=true --xla_gpu_enable_address_computation_fusion=true` (scan/DUS; при ошибках компиляции — откатить; не смешивать с другими флагами в том же прогоне).
   - `--xla_gpu_cudnn_gemm_fusion=true`.
   - низкий приоритет: `--xla_gpu_graph_min_graph_size=...`, `--xla_gpu_command_buffer_unroll_loops=true`, `--xla_gpu_command_buffer_scheduling_mode=...`, `update_mode=SKIP_TEMP/SKIP_PROFILED` (только если профиль покажет launch/overhead).
   - `xla_gpu_autotune_level=1` уже стоит; не менять без причины; `xla_gpu_blas_max_algorithms`/`num_timed_runs` — только про compile time.
   - `xla_gpu_enable_latency_hiding_scheduler` на 1 GPU не приоритет; коллективные флаги/NCCL/FSDP — пропустить.
5. **Batch/memory.** `micro=4` уже; `micro=6/8` — только если есть память (remat policy, меньший seq/ckpt, оптимизатор); проверять OOM/троттлинг/пик; помнить, что `accum` не увеличивает M в GEMM. Ожидание скромное; B=4 уже близко к потолку памяти при cap 88.
6. **Точность.** Native FP8 уже (`AXIOM_GEMM_FP8=1`) — проверить, что HLO действительно идёт в FP8 cuBLASLt-паттерн (или в наше кастомное ядро с корректным scaling); MXFP8/NVFP4 через JAX `scaled_dot_general`/TE — только после замера на наших формах (`benchmark_gemm.py`/аналог); помнить B300-числа (1.44×/2.03×) относятся к 5B и крупным GEMM, у нас матрицы маленькие и overhead квантизации может съесть выигрыш. NVFP4 — research bet, не быстрый рычаг.
7. **Sequence packing.** Проверить, есть ли padding в текущем претрейне/SFT/eval; если претрейн уже непрерывный поток 8192 — не трогать; для SFT/eval с короткими документами — packing + корректные `segmentation` в MLA/KDA и исключение padding из MoE-роутинга; учесть `max_segments_per_seq` при TE-attention.
8. **Архитектура/мультимашинность.** Fine-grained experts дальше не дробить ради MFU; shared expert — только если quality-эксперимент; EP/Pathways/мульти-Spark — не для 1×GB10 и 199M-модели; TE MoE-слой (≥2 GPU) не тащить; MegaBlocks/Triton kernels напрямую не применимы; Pallas/CuTe — только по конкретному профилю.
9. **Документировать всё в `training/results`/отчёте** (вне моих границ записи; это для владельца/архитектора): по каждому изменению — флаг/код, замер step time/tok/s/TFLOPS, пик памяти, температура/частоты, парность/loss, чтобы отделить реальный выигрыш от шума и троттлинга.

---

## 6. Ограничения обзора и что не проверялось

- **На GB10 ничего не запускалось** — все оценки применимости статические. Численные ожидания для GB10, кроме внешних замеров B300/H200/H100/TPUv3 и наших `[оценка]` из `SPEED-PATH`, не подтверждены.
- **Версии/коммиты источников на 2026-12-15:** XLA main `ac1d7983fffc`; MaxText main `4f2cc4d1e447`; NVIDIA/JAX-Toolbox `1ef151b3921d` (последний коммит `docs/GPU_performance.md` — 2026-07-07); TransformerEngine `208da57d4f3f`; Tokamax `4093d2f1ce8e`; Triton `957fe92afcfb`; JAX `e934654cd67e`. Документы могут меняться; дефолты флагов в XLA, пришедшем с JAX 0.11.2, **не проверены** (это отдельный шаг).
- **Переносимость:** большинство JAX-Toolbox/MaxText рекомендаций — B200/B300/H100/TPU-ориентированные; GB10 (48 SM, 24 МиБ L2, 273 ГБ/с unified, 140 Вт SoC) имеет другую память/масштаб. B200-совет `FUSION,CUSTOM_CALL` и B300-числа точности — гипотезы для GB10, не гарантии.
- **Противоречия в источниках:** (a) JAX-Toolbox `GPU_performance.md` включает command buffer по умолчанию и советует `FUSION,CUSTOM_CALL` для B200, а JAX-Toolbox MaxText README ставит `--xla_gpu_enable_command_buffer=` (пусто, выключено) и выключает `custom_fusions`; (b) TE JAX integration page пишет «Expert parallelism (MoE): coming soon», при этом `docs/api/jax.rst` и примеры уже содержат `moe`/`ep_*`/`grouped_dense`, а MoE doc прямо говорит, что интегрированный JAX MoE требует ≥2 GPU и standalone permutation в JAX API нет; (c) MaxText MoE doc называет Megablox dropless-путём, но код `src/maxtext/kernels/megablox/backend.py` в текущем main — TPU-only Pallas. В отчёте отмечены обе стороны; при использовании сверять версию/фактическое поведение.
- **Не проверялось:** наличие/поведение `tokamax` и `jax.nn.scaled_dot_general` именно в JAX 0.11.2 на GB10; совместимость CUDA 13.0.3 с CuTe DSL (док требует минимум CUDA 12.9, рекомендовано 13.1); точные HLO-паттерны нашего `AXIOM_GEMM_FP8`/`AXIOM_MLA_PERSIST`/KDA; фактический профиль шага (MoE vs scan vs elementwise) — это следующий шаг владельца/команды.

---

## 7. Источники (первоисточники и ссылки)

**JAX / XLA / NVIDIA JAX-Toolbox**
- JAX GPU performance tips — https://docs.jax.dev/en/latest/gpu_performance_tips.html
- JAX XLA flags — https://docs.jax.dev/en/latest/xla_flags.html
- JAX `lax.ragged_dot` — https://docs.jax.dev/en/latest/_autosummary/jax.lax.ragged_dot.html
- JAX `nn.scaled_dot_general` — https://docs.jax.dev/en/latest/_autosummary/jax.nn.scaled_dot_general.html
- JAX Pallas index / GPU quickstart — https://docs.jax.dev/en/latest/pallas/index.html, https://docs.jax.dev/en/latest/pallas/gpu/quickstart.html
- JAX CuTe DSL — https://docs.jax.dev/en/latest/notebooks/cute_dsl_jax.html
- NVIDIA JAX-Toolbox GPU performance — https://github.com/NVIDIA/JAX-Toolbox/blob/main/docs/GPU_performance.md
- NVIDIA JAX-Toolbox NATIVE_FP8 — https://github.com/NVIDIA/JAX-Toolbox/blob/main/docs/NATIVE_FP8.md
- NVIDIA JAX-Toolbox MaxText README — https://github.com/NVIDIA/JAX-Toolbox/blob/main/docs/frameworks/maxtext/README.md
- NVIDIA JAX-Toolbox NVFP4 README — https://github.com/NVIDIA/JAX-Toolbox/blob/main/docs/frameworks/maxtext/nvfp4/README.md
- OpenXLA flags guidance — https://openxla.org/xla/flags_guidance
- OpenXLA `xla.proto` / `debug_options_flags.cc` — https://github.com/openxla/xla/blob/main/xla/xla.proto, https://github.com/openxla/xla/blob/main/xla/debug_options_flags.cc
- OpenXLA Tokamax — https://github.com/openxla/tokamax, supported ops — https://openxla.org/tokamax/supported_ops

**MaxText**
- Optimization guide — https://github.com/AI-Hypercomputer/maxtext/blob/main/docs/guides/optimization.md
- Benchmark & performance — https://github.com/AI-Hypercomputer/maxtext/blob/main/docs/guides/optimization/benchmark_and_performance.md
- Pallas kernels performance — https://github.com/AI-Hypercomputer/maxtext/blob/main/docs/guides/optimization/pallas_kernels_performance.md
- MoE configuration — https://github.com/AI-Hypercomputer/maxtext/blob/main/docs/reference/core_concepts/moe_configuration.md
- Performance metrics / MFU — https://github.com/AI-Hypercomputer/maxtext/blob/main/docs/reference/performance_metrics.md
- base.yml — https://github.com/AI-Hypercomputer/maxtext/blob/main/src/maxtext/configs/base.yml
- sequence_packing.py — https://github.com/AI-Hypercomputer/maxtext/blob/main/src/maxtext/input_pipeline/packing/sequence_packing.py
- Grain data pipeline guide — https://github.com/AI-Hypercomputer/maxtext/blob/main/docs/guides/data_input_pipeline/data_input_grain.md
- Sharding guide — https://github.com/AI-Hypercomputer/maxtext/blob/main/docs/guides/optimization/sharding.md
- Batch-split guide — https://github.com/AI-Hypercomputer/maxtext/blob/main/docs/guides/optimization/batch_split.md
- Run via Pathways — https://github.com/AI-Hypercomputer/maxtext/blob/main/docs/run_maxtext/run_maxtext_via_pathways.md
- Megablox backend — https://github.com/AI-Hypercomputer/maxtext/blob/main/src/maxtext/kernels/megablox/backend.py, common.py — https://github.com/AI-Hypercomputer/maxtext/blob/main/src/maxtext/kernels/megablox/common.py

**TransformerEngine**
- JAX integration — https://github.com/NVIDIA/TransformerEngine/blob/main/docs/examples/te_jax_integration.rst
- JAX API — https://github.com/NVIDIA/TransformerEngine/blob/main/docs/api/jax.rst
- MoE overview (JAX constraints, grouped GEMM/MLP, EP) — https://github.com/NVIDIA/TransformerEngine/blob/main/docs/features/mixture_of_experts/mixture_of_experts.rst
- grouped_linear_jax.py / moe_expert_parallel_jax.py — https://github.com/NVIDIA/TransformerEngine/blob/main/docs/features/mixture_of_experts/grouped_linear_jax.py, https://github.com/NVIDIA/TransformerEngine/blob/main/docs/features/mixture_of_experts/moe_expert_parallel_jax.py
- Low-precision speedups (B300/H200) — https://github.com/NVIDIA/TransformerEngine/blob/main/docs/features/low_precision_training/speedups.rst

**DGX Spark / GB10**
- GB10 whitepaper — https://www.nvidia.com/content/dam/en-zz/Solutions/dgx-spark/nvidia-gb10-superchip-whitepaper.pdf
- DGX Spark Hardware — https://docs.nvidia.com/dgx/dgx-spark/hardware.html
- DGX Spark Known Issues — https://docs.nvidia.com/dgx/dgx-spark/known-issues.html
- DGX Spark Release Notes — https://docs.nvidia.com/dgx/dgx-spark/release-notes.html
- DGX Spark Product page — https://www.nvidia.com/en-us/products/workstations/dgx-spark/
- playbook-jax — https://github.com/NVIDIA/dgx-spark-playbooks/blob/main/nvidia/playbook-jax/README.md
- DGX Spark Playbooks index — https://github.com/NVIDIA/dgx-spark-playbooks

**MoE / sequence packing / papers**
- DeepSeekMoE — https://arxiv.org/abs/2401.06066
- DeepSeek-V3 — https://arxiv.org/abs/2412.19437, HTML v2 — https://arxiv.org/html/2412.19437v2
- Switch Transformer — https://arxiv.org/abs/2101.03961, ar5iv — https://ar5iv.labs.arxiv.org/html/2101.03961
- GShard — https://arxiv.org/abs/2006.16668
- DeepSpeed-MoE — https://arxiv.org/abs/2201.05596
- MegaBlocks — https://arxiv.org/abs/2211.15841, GitHub — https://github.com/databricks/megablocks
- NVFP4 pretraining — https://arxiv.org/abs/2509.25149
- Triton kernels (matmul_ogs) — https://github.com/triton-lang/triton/blob/main/python/triton_kernels/triton_kernels/matmul.py

**Внутренний контекст**
- `docs/adr/ADR-019-pereobuchenie-chekpoynta-spark-arch195m-step.md` (обновление 2026-12-15 17:50 UTC, лидерский стек MFU-55, потолок)
- `docs/plans/SPEED-PATH-20261214.md` (профиль шага, оценки рычагов, grouped GEMM/command buffers)
