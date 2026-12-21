# Board-рой v4: усиление результатов AXIOM — 2026-12-21

Статус: `auditor_draft` координатора. Запущен **новый настоящий рой через общую
Board**: 4 независимых task-offer (`offer-36`…`offer-39`), назначены роли,
запущены 4 фоновых исполнителя, все завершились `done`. Получены 4 отчёта и
Board-находки `finding-70…74`. Обучение на Spark не останавливалось и не менялось.

## 1. Задания, роли и отчёты

| Offer | Роль / исполнитель | Отчёт | Board | Итог |
|---|---|---|---|---|
| `offer-36` fresh eval | verification, `fresh-evaluator` (`sa-20261221-140330-12-4064337-2`) | `reports/wow-v4-fresh-eval-20261221.json` + raw артефакты | `finding-73` (промежуточный 6/12 baseline), **`finding-74` FINAL** | **complete**: 12/12 candidate + 12/12 baseline, fresh greedy CPU |
| `offer-37` provenance | verification, `repro-v4` (`sa-20261221-140330-13-4064337-2`) | `reports/wow-v4-repro-hardening.json` + runner/logs | `finding-70` | PASS self-graded: полные hashes, fixture tree, validator и negative controls |
| `offer-38` architecture | adversarial, `architect-v4` (`sa-20261221-140330-14-4064337-2`) | `reports/wow-v4-architect-review.md` | `finding-72` + announce | 6 сильных фактов, 12 ограничений, технический разбор и приоритетные гейты |
| `offer-39` demo | implementation, `demo-v4` (`sa-20261221-140330-15-4064337-2`) | `reports/wow-v4-demo-director.md` | `finding-71` | Непрерывный тайминг 300 с, route/finding/contract, 10 Q&A |

Claims исполнителей вызывались первым шагом; для части профилей Board их
отклонила (`repro-v4`, `architect-v4`, `demo-v4` не зарегистрированы). Профили
не менялись. Поэтому offers могут оставаться `open`; работа назначалась
координатором напрямую, а отчёты и findings опубликованы на Board. Успешный
атомарный claim для всех ролей не заявляется.

## 2. Что добавлено по существу

### 2.1. Полноценная свежая оценка на новых задачах

`reports/wow-v4-fresh-eval-20261221.json`:

- **12 новых задач**: 4 route, 4 findings, 4 contracts; новые IDs, исходные
  документы и fixture trees. Gold проходит оригинальный `sim.verify` **12/12**.
- Аудит: exact ID/source/fixture/normalized-full-prompt overlap с 16 586
  существующими строками = **0**; это не доказательство отсутствия семантических
  near-duplicates.
- **FRESH greedy CPU inference** для `deep1665-soup3-1463-tokDS` и
  `ax199-hard1-s1337`, 12/12 у каждой модели. Полные prompt/raw/expected,
  per-task verdicts и SHA-256 сохранены; gold не подставлялся вместо ответа.

Фактические метрики `original_sim_verify`:

| Модель | Route | Findings | Contracts | Итого | Strict JSON |
|---|---:|---:|---:|---:|---:|
| Candidate soup3 | 1/4 | 0/4 | 0/4 | **1/12 (8,33 %)** | 10/12 |
| Baseline ax199-hard1 | 0/4 | 1/4 | 0/4 | **1/12 (8,33 %)** | 11/12 |

Paired: `both_pass=0`, `candidate_only=1`, `baseline_only=1`, `both_fail=10`.
Это маленький набор (n=12), поэтому выводы только описательные. Главный факт:
**исторические 98,47 % не подтвердились на новых задачах**; development fixture
нельзя использовать как ожидание качества на новых данных.

### 2.2. Provenance hardening

`reports/wow-v4-repro-hardening.json`:

- полные SHA-256 `sim.py`, validator, grammar, model manifest, dataset и
  дополнительных входов;
- fixture tree `/tmp/archspine-sim-v1`: 537 файлов, tree hash совпал,
  `restore_fixtures.py --check` → gold-check OK;
- validator дважды: оба `rc=0`, **6/6 PASS**, stdout побайтово одинаков;
- negative controls: `truncated`, `duplicate`, `raw_corruption`,
  `expected_corruption`, `stale_machine_check` — все ожидаемо `rc=1`;
- сохранены команды, Python 3.11.8, stdout/stderr и их SHA-256.

Это воспроизводимость scoring/provenance, не inference и не независимый holdout.

### 2.3. Независимый архитекторский разбор

`reports/wow-v4-architect-review.md`:

- paired per-row пересчёт historical SFT подтверждён: stripped 129/131 против
  101/131 (28:0), raw 114/131 против 92/131 (31:9);
- cascade: 98,73 % против 95,42 % model-only, 51/131 model calls; но это
  offline-оценка сохранённых предсказаний, не deployed online-verifier;
- looped k=2 не доказал выигрыш CE, k=4 хуже и 2,501× warm time; default k=1;
- KDA chunked-training не доказывает streaming latency; MLA streaming cache
  хранит up-projected K/V; AttnRes full-prefix O(L²d); Recall/cross-loop
  требуют full BPTT.

## 3. Итоговые документы v4

- `reports/axiom-architect-wow-v4-20261221.md` — усиленный разбор с
  разделением доказано/не доказано и честным контрастом historical/fresh.
- `reports/axiom-architect-demo-v4-20261221.md` — 5-минутное демо с фактическим
  свежим A/B, командами и Q&A.

## 4. Следующий гейт

1. Увеличить fresh source-disjoint набор до статистически значимого размера с
   per-document/cluster statistics; не смешивать его с development fixture.
2. Разобрать failure profile: candidate route 1/4, findings 0/4, contracts 0/4;
   baseline findings 1/4. Нужны исправления данных/промптов/декодинга, а не
   подмена ожидаемых ответов.
3. Matched component ablations (Recall/AttnRes/nGPT) и frozen router на новых
   источниках.
4. Serving TTFT/p50/p99, concurrency и $/accepted task; полные manifests для
   immutable evidence snapshots.
