# data/ — монтирование наборов SFT/RL симлинками (C-032/C-033)

Канонически датасеты живут на сетевом диске `~/gb10-shared/datasets`; в рабочем
каталоге кейса лежат **только симлинки**. Копия крупного файла в рабочем
каталоге запрещена (решение владельца 12.09.2026) и проверяется механически:

```bash
find . -type f -size +500M -not -path './.git/*' -print -quit   # пусто = C-033 ok
find . -type f \( -name '*.safetensors' -o -name '*.gguf' -o -name '*.pt' \
    -o -name '*.pth' -o -name '*.ckpt' \) -print -quit          # пусто = C-032 ok
```

`find -type f` не разыменовывает симлинки, поэтому смонтированный набор под
запрет не попадает — это и есть смысл правила.

## Что смонтировано

| Симлинк | Цель | Назначение |
|---|---|---|
| `datasets/sft_train_v12.jsonl` | `~/gb10-shared/datasets/sft_train_v12.jsonl` | SFT-стадия A4 (`tools/run_sft_smoke.py`) |
| `datasets/axiom-domain-ds-v1` | `~/gb10-shared/datasets/axiom-domain-ds-v1/` | доменный датасет ADR-020 (E-эпизоды + CPT-корпус K/D/S); карточка — `docs/datasets/axiom-domain-ds-v1-card.md` |

`sft_train_v12.jsonl` = `sft_train_v10.1.jsonl` + `sft_train_v11.jsonl`
(`~/gb10-shared/build_sft_v12.sh`, 28.08.2026), 44 949 документов формата
`{"messages": [...]}`. Выбор набора по умолчанию и причина — в журнале стадии
(`evidence/a4-run-wire/sft/stage-journal.json`, поле `notes`).

Чекпойнты стадии монтируются так же: канонически —
`~/gb10-shared/checkpoints/sft-smoke`, в репозитории симлинк
`evidence/a4-run-wire/sft/checkpoint` (C-032: веса только симлинками).

## Восстановление монтирования

```bash
ln -sfn ~/gb10-shared/datasets/sft_train_v12.jsonl data/datasets/sft_train_v12.jsonl
ln -sfn ~/gb10-shared/datasets/axiom-domain-ds-v1 data/datasets/axiom-domain-ds-v1
```

Содержимое `axiom-domain-ds-v1` (приватный домен, AD-6) в git не попадает никогда:
в репозитории — только симлинк и карточка с числами и хешами
(`docs/datasets/axiom-domain-ds-v1-card.md`).

Симлинк, ведущий на несуществующий файл или вне `~/gb10-shared`, — отказ
стадии до всякого обучения (`tools/run_sft_smoke.py:validate_data_path`).

## Снапшот ролевых данных v2 (`roles-v2-s1337`)

`data/datasets/roles-v2/` — новый снапшот R9-компакт (ADR-082 §3/§6, ADR-080),
собранный `tools/build_role_data_v2.py` из смонтированного
`data/r9-train-compact.jsonl` (11 686 записей, sha256 `afdddf77…ccd2c`). Он лежит
**в репозитории**, потому что `~/gb10-shared` в этом контуре не смонтирован; это
исключение из правила «датасеты только симлинками», а не новый канон. Состав:
`r9/train-compact-v2.jsonl` (9 379 записей, sha256 `e7c82a1a…17b5`),
`r9/card.json`, `manifest.json`, `sources.json`, `overlap-report.json`,
`reweight-proposal.json`. `golden` в снапшот **не входит**: файл в чекауте не
смонтирован (upstream-пин ADR-080 — 314 записей, sha256 `abc3675d…f6c2`),
поэтому golden-критерии помечены `not_mounted`, а golden не выдумывался.
Отчёт: `docs/reviews/DATA-V2-2026-11-28.ru.md`; прогон:
`evidence/runs/roles-v2-s1337/`. v1 (`roles-v1-s1337`) не перезаписывался.
