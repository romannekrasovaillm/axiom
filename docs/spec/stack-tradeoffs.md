# Стеки: JAX и PyTorch — плюсы, минусы, что упущено

Назначение: дать решение по стекам, проверяемое фактами, и зафиксировать, **что именно мы упускали** в предыдущих обсуждениях. Решения: ADR-005 (стек поставки), ADR-009 (обучение DEC), ADR-010 (два контура), ADR-011 (монорепозиторий), AD-17 (артефакт одним стеком). Этот документ решения не меняет — он объясняет, **почему они остаются верными**, и добавляет то, чего в них не было.

Проверено 2026-12-10 тремя линзами (по первоисточникам: индексы PyPI, дока JAX, исходники XLA, GitHub issues, docs.nvidia.com) и локально на этой машине. Не подтверждённое помечено явно.

## 1. Локальные факты (измерены здесь)

| Факт | Значение |
| --- | --- |
| GPU / compute capability | RTX 4080 SUPER, sm_89, 16 GB |
| torch | 2.4.0+cu121 (CUDA 12.1), `torch.compile` доступен |
| triton | 3.0.0 |
| transformers / tokenizers / datasets / numpy | 4.44.2 / 0.19.1 / 3.1.0 / 1.26.4 |
| **JAX / flax / optax / vllm** | **не установлены** |
| Замер (skeleton-32m, bf16, micro 16 × accum 2) | **≈68 000 токенов/с**, 47 с на 142 шага |
| Потолок прогона на локальном корпусе | 142 шага (2,3M токенов) — корпус 19,4 MB |

Следствие: «JAX-трек» на этой машине **не имеет окружения**. Эксперименты Axiom живут отдельно (`/home/roman/axiom`, код на JAX, конфиги `config-arch124m/195m`, замеренная скорость на GB10 — 377 ток/с = 1,16 % MFU на 1,01B по их же ADR-052), а `env/requirements.txt` Axiom содержит только `pyyaml/pytest/httpx` — версия JAX там не зафиксирована (`[НЕ ПОДТВЕРЖДЕНО]`).

## 2. Матрица по нашим измерениям

Оценка: `+` выигрывает, `−` проигрывает, `=` паритет. В скобках — основание.

| Измерение | PyTorch | JAX | Что это значит для нас |
| --- | --- | --- | --- |
| **Порог входа на x86_64 (сейчас)** | **+** (уже работает, 68k ток/с) | − (нет окружения; jaxlib 0.11+ требует Python ≥3.12, у нас 3.11) | исследования требуют отдельного venv и апгрейда Python |
| **aarch64 (DGX Spark)** | **+** колёса cu130 aarch64 (torch 2.13–2.15), sm_121 в arch-листе, triton 3.9.0 aarch64 | **+** jaxlib 0.12.1 cp312–cp315 aarch64, `jax[cuda13]` | оба переносимы; JAX требует Python ≥3.12 |
| **GB10/sm_121: известные дефекты** | `_scaled_mm` FP8 trap при source-build 12.1 (#204035, open); cuDNN `nn.LSTM` ×5–40 медленнее (#203213) | 0.11.2 — молча неверные результаты в float64-scatter (#41888, фикс в 0.12.1); коллективы висят/абортят (#41183, #41607); multi-host hang (#38503) | на GB10 JAX требует пина ≥0.12.1; FP8 в обоих стеках — вне скоупа (в JAX FP8 SDPA вообще не поддержан, #41941) |
| **Сервинг / инференс** | **+** vLLM 0.35.0 aarch64, DGX Spark nightly CI (merged 2026-12-09); OpenAI-совместимый сервер «из коробки» | **−** JAX-бэкенда в vLLM нет; JetStream архивирован; путь — свой сервер (jit + KV) или `jax.export` | контур поставки обязан быть там, где есть vLLM |
| **Логиты и калибровка** | **+** прямой доступ к логитам, temperature/ECE тривиальны | **+** тоже прямой (jit возвращает логиты) | паритет; но у JAX-пути сервинг свой ⇒ второй путь исполнения (AD-17) |
| **Детерминизм** | флаги: `use_deterministic_algorithms` + `CUBLAS_WORKSPACE_CONFIG` + cudnn.deterministic | флаг: `--xla_gpu_deterministic_ops` (+ `--xla_gpu_autotune_level=0`), det-компиляции не читают autotune-cache → медленнее | побитовость **только same-arch/same-stack**; между стеками недостижима ⇒ NFR-017 |
| **Интероп/экспорт** | — | — | **PyTorch не потребляет `jax.export`/StableHLO** (дока JAX, проверено линзой); стандартного конвертера весов нет; safetensors — контейнер, не семантика осей; окно совместимости 6 мес/−3 нед | любой мост = второй путь исполнения |
| **Численный паритет между стеками** | — | — | реалистично: fp32 max\|Δlogit\| 1e-4…1e-3; bf16 1e-2…1e-1; главный источник расхождений — TF32 (в JAX включён по умолчанию для matmul, в torch — для conv) | сверка возможна только допусковая и только по «золотым логитам» |
| **Отладка/профилирование** | **+** torch.profiler/kineto, module-level атрибуция, хук-бисекция | − jax.profiler/HLO; XLA фьюзит, атрибуция по слоям теряется (спасает `named_scope`) | при инциденте в проде PyTorch дешевле |
| **Экосистема под нашу задачу** | **+** transformers/tokenizers/datasets/PEFT, десятки рецептов калибровки | = flax/optax/orbax/einops — pure-python, aarch64 не блокер | JAX не даёт ничего, чего нам не хватает, кроме XLA |
| **Распределённое (2× Spark)** | есть (DDP/FSDP, NCCL), но у нас 200–500M влезают в один узел | `jax.distributed` + mesh; NCCL aarch64 есть; **прямой QSFP-путь между Spark не подтверждён** (`[НЕ ПОДТВЕРЖДЕНО]`), при откате в Socket — известные баги (#2499, #2503) | DP=2 — в обоих стеках новый код; не аргумент за JAX |
| **Кадры и сопровождение в банке** | **+** распространённость, найм, ревью | − редкость, bus factor | риск эксплуатации |
| **Скорость исследовательских итераций** | = | **+** jit/shard_map/pallas, чистая функциональность, удобные абляции | единственный реальный плюс JAX для нас — и он уже используется в research |
| **Версионная хрупкость** | матрица cu130/aarch64, source-build FP8 — ловушка | jaxlib+plugin+ptxas/libdevice, Python ≥3.12, молча неверные результаты на 0.11.2 | оба требуют пина и проверок на старте |

## 3. Что мы упустили (главное)

1. **MFU на целевом железе, а не «стек».** Замер Axiom: 377 ток/с = **1,16 % MFU** на 1,01B на GB10. Если узкое место — не фреймворк, а достижимая эффективность, то смена стека не спасает; спасает замер и профиль. Для 200–500M замеров на GB10 нет (`[НЕ ПОДТВЕРЖДЕНО]`).
2. **UMA-память ломает наш NFR.** На DGX Spark `nvidia-smi` показывает «Memory-Usage: Not Supported», а `cudaMemGetInfo` занижает относительно `free -g`. Наши `peak_vram_gb` и NFR-008 («DEC ≤ 4 GB VRAM») на Spark измеряются иначе ⇒ нужна отдельная метрика (RSS + UMA) и переопределение приёмки — иначе гейт будет врать.
3. **Python-версия — скрытый контракт.** jaxlib 0.11+ требует Python ≥3.12; у нас 3.11; PyTorch-контур на 3.11 работает. Единый Python между контурами **невозможен без апгрейда** поставки — это отдельное решение, которое мы не обсуждали.
4. **Названия флагов детерминизма разные, а гарантия одна — same-arch.** Наш NFR-005 «0 % расхождений» без уточнения «тот же стенд + тот же стек» невыполним по определению; в спеке это сказано про стенды, но не про стеки — исправлено (NFR-017).
5. **FP8 закрыт на GB10 в обоих стеках** — в JAX через #41941 (FP8 SDPA), в torch через #204035 (rowwise `_scaled_mm`). Мы это и так не планировали (ADR-005), но теперь это факт, а не предположение.
6. **`flash-attn` на aarch64 без колеса** (только sdist) ⇒ на Spark путь — SDPA/FlashInfer. Наш `runtime.attention: [ТРЕБУЕТ ПРОВЕРКИ]` из этого получает конкретный ответ.
7. **`jax.export` не мост.** PyTorch не потребляет StableHLO (проверено), окно 6 мес/−3 нед, custom calls вне гарантий. Единственный безопасный «мост» — **золотые логиты** как гейт паритета, а не как путь исполнения.
8. **Сервинг JAX-модели — свой.** vLLM без JAX-бэкенда, JetStream архивирован ⇒ либо свой сервер (у нас уже есть прецедент — `pocket_server.py` с seed и логитами), либо экспорт. И то и другое нарушает AD-17 для поставки.
9. **Отладка стоит денег.** Nsight общий, но атрибуция по слоям в JAX теряется (XLA фьюзит), а в torch — есть. Для инцидентов в банке это разница в часах.
10. **Кадровый риск.** PyTorch-специалистов в банке кратно больше; JAX-код станет «критическим знанием одного-двух человек».

## 4. Вывод (без изменения решений)

- **PyTorch — контур поставки.** Основание усилено: vLLM с DGX Spark CI, колёса aarch64, отладка, кадры, наши 68k ток/с уже измерены. Ограничения известны и обходимы: FP8 вне скоупа, `flash-attn` → SDPA/FlashInfer, память на UMA — отдельная метрика.
- **JAX — исследовательский трек.** Основание: скорость итераций и уже накопленный код Axiom. Ограничения жёсткие: пин `jaxlib 0.12.1 + jax[cuda13]`, Python 3.12 в отдельном venv, `--xla_gpu_deterministic_ops` + 3 повтора, FP8 вне скоупа, 2-узловой DP — только после проверки IB-пути и watchdog по #38503.
- **Мост между контурами — данные, рецепт и «золотые логиты»** (fp32, 8×512 токенов, max\|Δ\|, cos, Δargmax, ΔECE ≤ 0,01). Никаких рантайм-артефактов между стеками.
- **Пересмотр** — только по числам: если замер MFU на 200–500M на GB10 покажет, что JAX-путь кратно эффективнее PyTorch при равном железе, — открывается ADR на перенос. Не раньше.

## 5. Чек-лист первого дня на DGX Spark (PASS-критерии)

```bash
nvidia-smi                        # 580.x; «Memory-Usage: Not Supported» — ожидаемо
python -c "import torch;print(torch.__version__, torch.cuda.get_device_capability(), torch.cuda.get_arch_list())"
                                  # capability (12,1); в arch_list есть sm_121/sm_120
python -c "import torch, torch.nn as nn; m=torch.compile(nn.Linear(64,64).cuda()); print(m(torch.randn(8,64,device='cuda')).shape)"
                                  # torch.compile без падения при triton 3.9.x
python -c "import torch;print(torch.cuda.mem_get_info())"; free -g
                                  # сверить: на UMA cudaMemGetInfo занижает
vllm serve <dec-340m> --max-model-len 4096
                                  # стартует с FlashInfer/SDPA
# 2 узла (только если понадобится DP):
NCCL_DEBUG=INFO all_reduce_perf -b 8 -e 128M -f 2   # зафиксировать bandwidth как baseline
```

Плюс наш собственный тест: 3 повтора одинакового запроса при `deterministic` → одинаковые логиты (same-arch), запись в `evals/determinism-report.json`.

## Проблема

Документ фиксирует, почему решения по стекам (`ADR-005`, `ADR-009`, `ADR-010`, `ADR-011`, AD-17) остаются верными, и что именно упускалось в обсуждениях: PyTorch — контур поставки (vLLM, колёса aarch64, отладка, кадры, измеренные 68k ток/с), JAX — исследовательский трек (скорость итераций и Axiom), мост между контурами — только данные, рецепт и «золотые логиты», а не рантайм-артефакты; побитовая воспроизводимость только same-arch/same-stack; на DGX Spark UMA-память меняет измерение; Python 3.11 vs 3.12, FP8 вне скоупа, `flash-attn` без aarch64-колеса и дефекты jaxlib/torch на sm_121 — скрытые контракты. Без этого документа выбор стека обсуждается заново по ощущениям, `jax.export` принимают за безопасный мост, смешивают два пути исполнения в одном артефакте и сравнивают несравнимые замеры — решения ADR-005/009/010/011 размываются, а перенос на Spark выявляет блокеры поздно.

## Критерии приёмки

1. **Один стек на артефакт (AD-17).** Для DEC `configs/train/dec-*.yaml` объявляет `build_stack:` — fitness `dec_train_declares_build_stack` (C-49); `configs/train/dec-sft.yaml` содержит `build_stack: pytorch`; для остальных артефактов отдельного fitness-правила нет — проверка отсутствует, владелец архитектор; отсутствие импортов `research/**` в `packages/**` — `tests/test_walking_skeleton.py::test_monorepo_boundaries`.
2. **Два build-root (ADR-011).** `pyproject.toml` объявляет `[tool.uv.workspace]` (`workspace_declared`, C-52), `research/jev-jax/pyproject.toml` существует (`research_track_has_own_build_root`, C-53), спека раскладки на месте (`monorepo_layout_spec_present`, C-54).
3. **Базисные факты замерены локально.** `evals/parity-report.json` (`device`, `torch`), `evals/determinism-report.json#/stack` (`torch`, `python`, `lock_source`), `evals/nfr-report.json#/lock_coverage_pct` (100.0), `evals/tokenizer-report.json`; тест бюджета `packages/slm/tests/test_model.py::test_param_budget_within_two_percent`.
4. **Детерминизм внутри одного стека (NFR-005).** `evals/determinism-report.json#/mismatch_rate_pct` = 0 %; тесты `tests/test_walking_skeleton.py::test_determinism_repeats`, `packages/slm/tests/test_train.py::test_pretrain_is_deterministic`; `packages/jev/tests/test_scoring.py::test_batch_invariance_le_1e5`, `test_model_forward_batch_invariance_le_1e5`.
5. **Кросс-стек паритет только допусковый (NFR-017).** `evals/parity-report.json`: `within_pytorch.mismatch_rate_pct` 0.0, `within_pytorch.skew_ce_delta` 0.0 ≤ 1e-5, `cross_stack.status` = `gap` (JAX в окружении не импортируется, DGX Spark не задействован) — критерий NFR-017 не подтверждён, проверка отсутствует, владелец trainer; тест `tests/test_walking_skeleton.py::test_v12_and_batch_invariance_on_real_artifact`.
6. **Абляции — только конфигом, baseline не меняется по умолчанию.** Тесты `packages/slm/tests/test_ablations.py::test_off_loss_is_baseline_bitwise`, `test_off_adamw_is_baseline_bitwise`, `test_off_model_has_no_extra_qk_parameters`, `test_soft_targets_require_path_and_reject_label_smoothing`; `configs/train/dec-sft.yaml` (выключенные `z_loss`/`label_smoothing`/`soft_targets`) и `configs/model/cmp-240m.yaml` (`stability.qk_norm: false`).
7. **UMA-память и переносимость на GB10/sm_121 (NFR-018).** Отдельного отчёта с `peak_rss_gb` + `cuda_mem_get_info_gb` и прогона чек-листа §5 в репозитории нет — проверка отсутствует, владелец эксплуатация/trainer; `evals/nfr-report.json#/device` фиксирует только локальный `cuda:0`.
8. **FP8 вне скоупа и пины версий.** Проверки отсутствия FP8 в конфигах/коде и пина `jaxlib 0.12.1 + jax[cuda13]` в репозитории нет — проверка отсутствует, владелец trainer/архитектор; косвенно — `evals/determinism-report.json#/stack` фиксирует версии локального стека.
9. **Целостность ссылок и гейт.** `spine gate . --route standard`: `sensors`, `spine_lint`, `model_validate` без ошибок по этому документу; наличие правил `dec_train_declares_build_stack` (C-49), `workspace_declared` (C-52), `research_track_has_own_build_root` (C-53), `monorepo_layout_spec_present` (C-54).

## Риски

| Риск | Последствие | Способ обнаружения | Владелец |
| --- | --- | --- | --- |
| Смешение JAX и PyTorch в одном артефакте или попытка `jax.export` как моста | второй путь исполнения, skew чтения вероятностей, несравнимые числа (AD-17) | fitness `dec_train_declares_build_stack` (C-49) для DEC; `tests/test_walking_skeleton.py::test_monorepo_boundaries`; `evals/parity-report.json#/cross_stack.status`; для прочих артефактов — проверка отсутствует | архитектор |
| JAX-трек ломает зависимости поставки или не имеет окружения (Python 3.11 vs ≥ 3.12) | сборка поставки блокируется, исследовательский трек стоит | `workspace_declared` (C-52), `research_track_has_own_build_root` (C-53); `evals/parity-report.json#/cross_stack` (`gap`); корневого `uv.lock` и раздельных CI-джобов нет — проверка отсутствует | архитектор |
| UMA-память DGX Spark и разные стеки делают `peak_vram_gb` и «0 % расхождений» несравнимыми | гейт A4 сравнивает несравнимое, приёмка на Spark недостоверна | `evals/determinism-report.json#/stack`, `evals/parity-report.json#/cross_stack` (`gap`); NFR-017/018 в `docs/spec/nfr.md`; отдельного отчёта по UMA нет — проверка отсутствует | trainer |
| Обновление vLLM/torch/JAX без пересъёма приёмки | регресс латентности/детерминизма проходит незамеченным | поля `evals/nfr-report.json`, `evals/determinism-report.json`; тест полноты `packages/eval/tests/test_reports.py::test_all_required_reports_have_fields`; отдельного правила обновления стека нет — проверка отсутствует | архитектор |
| Нет aarch64-колёс (`torch`/`vllm`/`tokenizers`), `flash-attn` без wheel, дефекты sm_121/jaxlib 0.11.2 | перенос на Spark блокируется или даёт молча неверные результаты | чек-лист §5 и X-1 (отчёт отсутствует — проверка отсутствует); `evals/parity-report.json#/cross_stack` (`gap`) | эксплуатация |
| Численная нестабильность/NaN при смене стека или режима обучения (ADR-019, s31337-t5c) | непригодные веса, eval 0/131, ложные выводы о рецепте | NaN-гард: `training/test_nan_guard.py`, `packages/slm/tests/test_sft.py::test_sft_init_from_and_nonfinite_guard`; протокол eval и сравнение — `training/results/ax199_compare_3seed.json` | trainer |
| Утечка train↔carve-out↔dev при оценке стека/рецепта (ADR-017) и вред модели на abstain/lint (ADR-018, ADR-019) | завышенные метрики и неверный выбор стека/рецепта | `training/clean_split.py`, `training/data/manifest_clean.json`, `training/test_clean_near_dup.py`; `training/results/compare_rules_model.md` | data-smith |
