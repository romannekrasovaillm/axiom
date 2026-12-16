# packages/slm

Генеративные компоненты (CMP): сборка модели по конфигу, токенизатор, обучение, реестр артефактов.

Стек: PyTorch (единый для всего workspace; артефакт собирается одним стеком — AD-17).
Импорт из `research/**` запрещён: исследовательский трек в поставку не входит (ADR-011 D4).

## Реализовано (walking skeleton)

| Модуль | Что делает |
| --- | --- |
| `slm/config.py` | загрузка `configs/model/*.yaml` и `configs/train/*.yaml`; без дефолтов, влияющих на результат (AD-8) |
| `slm/model.py` | decoder-only: pre-RMSNorm, RoPE, GQA, SwiGLU, tied embeddings, bias=false; подсчёт бюджета AD-1 |
| `slm/tokenizer.py` | byte-level BPE с `vocab_size` из конфига; словарь + sha256; отчёт токенов/символ |
| `slm/train.py` | pretrain по train-конфигу: seed, чекпойнты `keep_last`, `manifest.json` (weights/config/tokenizer/data sha256, build_stack=pytorch) |
| `slm/sft.py` | ролевой SFT АрхСпайна: masked CE только по ответу, бюджет промпта в токенах (ужатие блока файла r4), NaN-гард шага, манифест и публикация версии (AD-7/AD-8/AD-17) |
| `slm/registry.py` | неизменяемые каталоги версий `artifacts/<model>/versions/<sha12>` + `current.yaml` (AD-7) |

## Запуск

```bash
PYTHONPATH=packages/slm/src python -m slm.train --config configs/train/skeleton-pretrain.yaml
python scripts/train_archspine_sft.py --config configs/train/archspine-role-sft.yaml
PYTHONPATH=packages/slm/src python scripts/param_report.py --out evals/param-budget-report.json
pytest packages/slm/tests
```
