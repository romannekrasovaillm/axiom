# Рой v2: усиление wow-тезиса AXIOM — 2026-12-21

Статус: `auditor_draft` координатора. Запущено **4 независимых фоновых агента**;
все завершены (`done`). Новые обучение и model inference не запускались.

## Исполнители и артефакты

| Агент | Задача | Отчёт | Главный вклад |
|---|---|---|---|
| `sa-20261221-132432-04-4064337-2` | Редактор тезиса | `reports/wow-v2-thesis-editor.md` | Разнести historical SFT, pre-loop 1730 и post-loop 1880; raw + think-stripped метрики всегда вместе; 7 усиленных формулировок |
| `sa-20261221-132432-05-4064337-2` | Режиссура демо | `reports/wow-v2-demo-director.md` | Сначала наблюдаемый вывод, потом архитектура; 3 примера route/finding/contract; 10 жёстких вопросов |
| `sa-20261221-132432-06-4064337-2` | Аудит воспроизводимости | `reports/wow-v2-repro-audit.md` | 9/9 путей и SHA совпали; validator дважды 6/6; negative controls; выявлены пробелы provenance |
| `sa-20261221-132432-07-4064337-2` | Senior architecture review | `reports/wow-v2-architect-review.md` | Отделить evidence tracks; добавить rule+model cascade; убрать намёки на production/SOTA/TCO |

## Что рой добавил нового и проверяемого

### 1. Не одна модель, а решение «правила + модель»

`training/results/hybrid_router_v2_soup3_3seed.md`: на том же carve-out в
отдельном prefill-thinkeval протоколе cascade v2 даёт **0,987 против 0,954
model-only**, парная Δ **+3,3 п.п., CI [+1,5; +5,1]**. В модель направляются
только **51/131** задач (38,9 %); остальные обрабатываются правилами или
получают управляемый abstain.

Это более сильный архитектурный результат, чем одиночный accuracy: **LLM не
заменяет детерминированный контур, а встроена в него**.

### 2. Парный эффект historical SFT: 28 исправлений, 0 проигрышей

`reports/wow-role-eval-20261221-paired.json`: на think-stripped метрике
**129/131 против 101/131**, candidate-only **28**, baseline-only **0**.
Raw: **114/131 против 92/131**, discordant **31:9**.

Это сильный внутренний сигнал, но набор development/selection, McNemar —
exploratory, а не подтверждение независимого holdout.

### 3. Воспроизводимость подтверждена аудитом, а не декларацией

`reports/wow-v2-repro-audit.md`:

- 9/9 путей существуют; полные SHA-256 и размеры совпали;
- `axiom-r5` HEAD совпадает с зафиксированным; `jev-slm` pinned-коммит —
  предок текущего HEAD;
- validator дважды: `rc=0`, **6/6 PASS**, stdout побайтово одинаков;
- negative controls: повреждение raw и сохранённого PASS приводит к `rc=1`;
- существующие repeat JSON: post1880 3/3 CE и pre1730 24/24 CE равны.

При этом сохранены честные пробелы: не хешированы model manifest и fixture tree,
repeat claims нужно связывать с конкретными JSON и `/tmp/eval-slice.bin`,
абсолютные пути ограничивают переносимость. Это **PARTIAL provenance**, а не
полная побитовая воспроизводимость на другом стенде.

### 4. Source-disjoint следующий гейт уже частично подготовлен

`reports/r5-source-split-audit.json`: **PASS**, 486 pairs, нулевые overlap по
normalized text/source files/families/record ids. Но test — только **40 пар из
8 records / 4 groups** (`reports/r5-source-split-build.json`). Predictions ещё
нет, поэтому это готовый asset, а не новый качественный результат.

## Редакторские решения для v2

1. **Финальный тезис:** research-контур, где 199M-модель встроена в правила и
   машинный verifier; historical SFT и cascade — сильный внутренний сигнал;
   looping — variable-k execution, не доказанный quality gain.
2. **Не склеивать evidence objects:** historical soup3, hybrid cascade,
   post-loop 1880 и pre-loop 1730 маркируются отдельно.
3. **98,47 % всегда рядом с raw 87,02 %** и подписью development fixture;
   прирост локализован прежде всего в tool-routing r2 (98/100 против 70/100).
4. **Не писать** production-ready, «понимает архитектуру», «побеждает SOTA»,
   «доказанный TCO», «свежая генерация» или «детерминизм модели» без области.
5. **Negative control оставить:** k=2 незначим, k=4 хуже и 2,50× дороже;
   k=4 не promotion/default.

Итоговые документы: `reports/axiom-architect-wow-v2-20261221.md` и
`reports/axiom-architect-demo-v2-20261221.md`.
