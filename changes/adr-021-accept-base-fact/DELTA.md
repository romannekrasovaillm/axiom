# Дельта: adr-021-accept-base-fact

- Route: Fast (`significance_score`: 0 из 15 триггеров)
- Created: 2026-12-17
- Baseline: `145b68f`
- Статус: применена — документы и декларативные данные, исполняемого кода нет.

## Проблема

ADR-021 подписан владельцем, но остался `Proposed` в прозе и в модели. В ADR «ckpt1658»
читается как каталог чекпойнта, тогда как фактическая база SFT-цепочек — `step-00001665`
(каталога `step-00001658` на диске нет, ADR-019). У манифестов артефактов гейта
`base.checkpoint = null`, `base.license = "unknown"`. Доказательство интеграции с АрхСпайном
относилось к снятому бинарнику (sha256 `beb40df0…`), а в PATH уже стоит сборка `0.8.35`.

## MODIFIED

- `docs/adr/ADR-021-gibrid-router-arhspayna-v-prode-instrument-route.md` — статус
  `Proposed → Accepted` (решение владельца 17.12), жизненный цикл, уточнение D7,
  комментарий к AS-5, Поправка 6 (факт базы, цепочки сидов, провенанс, пере-проверка,
  открытая находка).
- `model/ADR-021-gibrid-router-v-prode.md` — `status: "Accepted"` и абзац Поправки 6.
- `training/results/router_e2e_archspine_latest.md` — раздел 5: пере-проверка на
  `spine 0.8.35` и находка по WRITE-списку правил.
- `training/results/adr021_amendment6_facts.md` (новый) — подробности Поправки 6: цепочки
  сидов, роль-оценка, провенанс манифестов, адреса кода; вынесены из ADR, чтобы документ
  оставался в лимите рубрики (24 000 символов).
- Вне git (`training/runs/` игнорируется): `ax199-hard1-{s1337,s2027,s31337}.pkl.manifest.json` —
  заполнены `base.checkpoint` и `base.license`; исходники — `*.manifest.json.bak-20261217-prebase`.

## ADDED

- When владелец принимает ADR, the репозиторий shall хранить одинаковый статус в прозе
  (`docs/adr/`) и в типизированной модели (`model/`). Проверка: `adr_registry` — нет
  расхождения `status_mismatch` по этому ADR.
- When SFT-артефакт закрепляется за прод-конфигом, its манифест shall называть базовый
  чекпойнт претрейна и лицензию базы. Проверка:
  `python3 -c "import json;m=json.load(open('training/runs/ax199-hard1-s1337.pkl.manifest.json'));assert m['base']['checkpoint'] and m['base']['license']!='unknown'"`.

## REMOVED

- Нет.

## План отката

`git revert` коммита с дельтой. Манифесты вернуть из `*.manifest.json.bak-20261217-prebase`.
Статус ADR-021 вернуть в `Proposed` — только по решению владельца.

## Критерии приёмки

- [x] `adr_registry .` — расхождение статуса ADR-021 закрыто (12 остальных находок
      существовали до дельты и в неё не входят)
- [x] `model_validate` — passed, 75 сущностей, 0 находок
- [x] `fitness_check` (без исполнения команд) — PASS, 54 правила
- [x] пере-проверка на `spine 0.8.35`: `spine mcp call jev-slm__route_request` → `source = model`;
      `tests/test_archspine_ui_local_model.py` — OK
- [x] `spine gate . --route fast` — PASS после оформления дельты (цепочка режима 8/8)
- [x] рубрика `adr_quality` по обновлённому ADR-021 — pass, 4,70/5, критериев с баллом ≤ 2 нет
      (судья deepseek-flash, отчёт `reports/rubric/ADR-021-gibrid-router-arhspayna-v-prode-instrument-route.json`)
- [ ] решение владельца по WRITE-списку правил: расширять список или требовать отказа
      при `escalate = true`
