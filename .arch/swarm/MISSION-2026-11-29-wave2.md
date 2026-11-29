# Миссия роя, волна 2 (29.11.2026, вечер): Axiom R2/R4/R9 — прод-качество полного пайпа

- Владелец: человек. Приёмка — механике (AD-2). Архитектор запускает волну и вливает результаты.
- Читать первым этот файл, затем — текст своего offer на Board (`.arch/swarm/board.json`).
- База волны: HEAD `3e4eaf14` (ветка `feat/pocket-3day`). Решения, не обсуждаемые заново: ADR-082 (контракт
  выхода), ADR-083 (`chat-v1`), ADR-084 (RLVR-гейт, правки 29.11), ADR-085 (алгоритмика RLVR), ADR-086
  (ход «мысль → контракт»), ADR-080/081 (снапшоты ролей, holdout), ADR-074 (журналы прогонов).
- Первичные источники фактов: `docs/reviews/R9-CAMPAIGN-2026-11-29.ru.md`, `evidence/facts/*.json`,
  `tools/eval_roles.py` (пороги ролей), `docs/specs/ROLES-IN-ARCHSPINE.ru.md` §7.

## 1. Где мы сейчас (проверено архитектором 29.11 16:10 МСК)

| Что | Состояние |
|---|---|
| Претрейн 40M | готов, `axiom-40m/step-00001221` (199,5M total / 44,3M active) |
| SFT R9 | инкумбент v2d `sft_step_4000`; v2e прироста не дала. Приёмка v2d n=150 (compact-v1): `json_valid 0,973`, `status_match 0,947`, `invented 174` — FAIL по порогам роли |
| RLVR | on-policy lr 1e-4 политику разрушает (ADR-084, результат 29.11). **Сейчас на GB10 идёт `rl4-anchor`** (β=0,1, lr 1e-5, 20 шагов, стоп по падению golden-val; чекаут `~/axiom-rl`, фасад `:8095`, лок кампании `~/gb10-shared/.locks/axiom-r9-campaign-20261129.lock`) |
| Мысли учителя (ADR-086) | генерация идёт в фоне: мост `tools/teacher_spine_ui.py` на инстанс ArchSpine `:39937`, `tools/teacher_think.py` по R9 (11 686) и R2 (6 000); выход `evidence/teacher-think-r{9,2}-spine/` |
| Фасад/эвал/RL и `<think>` | **не знают блок мысли**: в `env/pocket_server.py`, `tools/eval_roles.py`, `tools/run_rl_roles.py` нет обработки `<think>…</think>`; сборщик `tools/build_role_think_sft.py` уже пишет мысль + контракт |
| R4 | golden = **11 записей** (train 14 659); для приёмки нужно ≥ 150 из реальных evidence, без синтетики |
| R2 | golden 2 186 + 50 отказов (`r2-mined-v2`); метрика B1 «по позитивам» (offer-34) не реализована |
| Гейт репозитория | FAIL по fitness: C-007 (слова-заглушки в `.arch/lessons`, `reports/`), C-054 (абсолютные пути), C-066/C-071 (14 прогонов без `journal.json`), C-069 (13 merge без трейлеров), C-056/C-057 (known-red), `rule_weakened` ×3. Комната решений `run-c45f1e3d811ea540`: gaps «гейт» и «свежесть доказательства» |

## 2. Цель волны (проверяемая)

1. Каждая стадия пайпа (eval, RL, decode-bench) оставляет `journal.json` с XLA-окружением и heartbeat — C-066/C-071 зелёные на новых прогонах; старые 14 прогонов закрыты честной заморозкой (не fabrication).
2. Фасад, эвал и награда RL понимают ход «мысль → контракт» (ADR-086 п. 1, 4, 5, 7а) — на stub-модели и тестах, без GPU.
3. golden R4 ≥ 150 записей из реальных evidence, детерминированная сборка, без пересечения с train (AD-12).
4. Метрика R2 по позитивам: `positives_n`, `null_n`, `argument_match`, `null_precision`, три контрпримера дают FAIL.
5. Подготовлена (без запуска) приёмка `rl4-anchor` n ≥ 150 A/B против SFT v2d: смета AD-8, команды, критерии — архитектор исполняет на GB10 после освобождения карты.
6. Независимый пересчёт чисел 29.11 и аудит инвариантов AD-4/7/8/12/13 — по файл:строка, не по пересказу.
7. Любое изменение — коммит в своей ветке + отчёт `docs/reviews/W2-<ЛИНИЯ>-2026-11-29.ru.md`; общий PASS не подразумевается.

## 3. Жёсткие ограничения (нарушение = отказ в приёмке)

- **AD-7: GPU запрещён.** Не запускать ничего на GB10: нет `ssh gb10`, нет записи в `~/gb10-shared`, нет старта
  процессов с моделью. Не трогать идущие процессы: `run_rl_roles.py` (rl4-anchor), `env.pocket_server` (:8095),
  `tools/teacher_spine_ui.py serve` (:8766), `tools/teacher_think.py` (два), инстансы ArchSpine (:40001, :39937).
  Разрешено: CPU-тесты, stub-модель, чтение логов, подготовка команд и смет.
- **AD-13:** работать только в своём worktree; `~/axiom` (общий чекаут) не редактировать.
- **AD-12:** golden не попадает в train; при сомнении — не добавлять. Пороги ролей не менять.
- **AD-8:** смета — до запуска; в этой волне запусков нет — только файлы смет.
- Только свои `allow_paths`. Смежный дефект — finding на Board, не правка.
- Гигиена (C-054/C-007/C-011): в новых и правимых артефактах — `~/` вместо абсолютных домашних путей, без слов-заглушек
  (переформулируй: «не сделано», «решение за владельцем»), без секретов и токенов.
- Практики Board (обязательны): practice-1 (детерминизм двух прогонов + негативный тест + боевые тесты в рабочем дереве),
  practice-2 (контрпримеры для любой метрики приёмки).
- Уроки 28–29.11: пин чекпойнта в артефактах приёмки — значением; «одна карта — одна стадия»; кассетный режим = off-policy.

## 4. Карта зон волны

| Линия | Профиль | Зона записи | Файлы-конфликты (правки локальны!) |
|---|---|---|---|
| W2-1 Журналы стадий | hm-impl-1 | `tools/**`, `docs/reviews/**`, `evidence/facts/**`, `evidence/runs/**` | `tools/eval_roles.py`, `tools/run_rl_roles.py` — только хуки журнала в main/цикле |
| W2-2 Метрика R2 | cw-impl-1 | `tools/**`, `docs/reviews/**`, `evidence/facts/**`, `evidence/runs/**` | `tools/eval_roles.py` — только `evaluate_r2` и поля отчёта |
| W2-3 Мысль → контракт | cc-impl-1 | `env/**`, `tools/**`, `docs/reviews/**`, `evidence/facts/**`, `evidence/runs/**` | `env/pocket_server.py`; `tools/eval_roles.py` — только вспомогательная функция среза `<think>`; `tools/run_rl_roles.py` — только срез перед наградой |
| W2-4 golden R4 | th-impl-1 | `tools/**`, `data/**`, `docs/reviews/**`, `evidence/facts/**`, `evidence/runs/**` | новый сборщик в `tools/`, данные в `data/` |
| W2-5 Смета приёмки RL | cc-gpu | `tools/**`, `docs/reviews/**`, `evidence/facts/**`, `evidence/runs/**`, `evidence/budget/**` | без запуска |
| W2-6 Пересчёт | km-ver-1 | `docs/reviews/**`, `evidence/facts/**`, `evidence/runs/**` | только чтение кода |
| W2-7 Аудит инвариантов | sp-spine-1 | `docs/reviews/**`, `evidence/facts/**` | только чтение |
| W2-8 Адверсариум ADR-086 | qw-adv-1 | находки на Board, `docs/reviews/**` | код не править |

Порядок влития (архитектор): W2-1 → W2-2 → W2-3 → остальные; конфликты в `tools/eval_roles.py` снимает архитектор.

## 5. Команды контура (CPU)

```bash
~/venv-axiom-0112cpu-py312/bin/python -m pytest tools/tests -q
~/venv-axiom-0112cpu-py312/bin/python -m pytest env/tests -q
~/venv-axiom-0112cpu-py312/bin/python tools/check_reward_isolation.py
spine control check . --changed-since 3e4eaf14 --constraints CONSTRAINTS.yaml
```

## 6. Как publish результат

1. Коммит в ветке своего worktree (в теле — id своего offer).
2. Отчёт `docs/reviews/W2-<ЛИНИЯ>-2026-11-29.ru.md`: что сделано, команды, числа, что не сработало.
3. Board: finding — дефект вне зоны; practice — повторяемый приём; answer — на вопрос.
4. В финальном ответе — JSON-контракт: `status`, `changed`, `evidence`, `open_questions`, `next`.

## 7. Границы волны

- Не «переучиваем заново»: база 40M признана достаточной для формы, не для семантики (ADR-082 §5). Числа не
  подкручиваются: не достигается — честный FAIL.
- `net/**` (архитектура модели), `CONSTRAINTS.yaml`, `ARCHITECTURE-SPINE.md`, `docs/adr/**` — не трогать; предложение — на Board.
- Не оставлять фоновых процессов, которые переживут прогон, без записи pid и команды остановки.
