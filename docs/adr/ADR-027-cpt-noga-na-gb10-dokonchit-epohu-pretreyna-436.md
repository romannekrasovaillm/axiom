# ADR-027. CPT-нога на GB10: докончить эпоху претрейна (436→654M токенов) от decayed-чекпойнта 1665 косинусом с peak 1.2e-3, новый run-dir и смета

- Date: 2026-12-18
- Status: Accepted
- Модель-автор: solution-architect
- Принято: владелец в сессии 2026-12-18 («го» на предложение «CPT: докончить эпоху (218M ток.)», ~49 ч GB10)
- Связи: `IMPROVEMENT-STUDY-20261218.md` L5 (0,67 эпохи), ADR-022 (tokenizer.model), ADR-026 (конвейер SFT), AXIOM: ADR-008 (смета), STOP-записка в `runs/pretrain-199m-domain-48k-j2/STOP` (ловушка resume), Axiom ADR-021 (decay-шард Q)

## Context

Претрейн `pretrain-199m-domain-48k-j2` (1658 шагов × 262 144 токена = 436,5M) остановлен на 0,67 эпохи микса
D/R/K/S/J (654M); decay 5 % (83 шага) вместо 10–20 %, хвост 1658–1665 шёл с lr=0 (ловушка resume: `--steps` —
длина ноги, горизонт расписания — `total_steps`; расписания считают по абсолютному шагу). Доступные чекпойнты
1650/1660/1665 — все decayed. Замер темпа по `metrics.jsonl`: медиана **1232 токена/с** (213 с/шаг; после resume с
JIT=1 и троттлингом 96 °C было до 450 с/шаг) → 830 шагов (218M) = **49 ч**, худший случай ~104 ч.

SFT-конвейер на базе 1463 (ADR-026) уже даёт carve-out 0,92–0,98 и abstain-ext 17/17; что даст докончение эпохи —
гипотеза (устойчивость lint-margin, r2), измеряется после ноги тем же конвейером (сид 1337) против линии 1463.

Тренажёр AXIOM (axiom-r4 @1645603d) не поддерживает re-warm относительно начала ноги: warmup считается от шага 0.
Прямой WSD-прыжок с lr≈0 на peak после decay — риск всплеска лосса. Поэтому — косинус от абсолютного шага.

## Decision

1. **Новая нога = новый run-dir** `~/gb10-shared/runs/pretrain-199m-domain-48k-cpt/` с копией `checkpoints/`
   (step-00001665 + cursor.json) из j2: `--resume` подхватит шаг 1665 и курсор данных (436,47M токенов), журнал j2
   не перезаписывается (дефект `run_after_1658.sh`).
2. **Расписание:** `--schedule cosine --lr 1.2e-3 --warmup-ratio 0.01 --decay-ratio 0.15`, `--steps 830 --total-steps 2495`.
   Косинус на абсолютном шаге даёт вход в ногу при lr ≈ 3,0e-4 (25 % peak; 3 % исходного peak 1e-2) и плавный
   спад к 0 к шагу 2495 — re-warm без прыжка и с отжигом; последние 15 % шагов — decay-шард Q (библиотека Ариадны, midtraining-lr-and-scaling: отжиг 10–20 % токенов на высококачественных данных; в исходном было 5 %).
3. **Данные и режим без изменений:** `--config-path net/config-pretrain-199m-48k.json --model-preset l3-full`,
   `--streams D,R,K,S,J --mix D=0.22,R=0.24,K=0.17,S=0.25,J=0.12`, seq 8192, accum 262144, micro 1, `--stage pretrain`
   (midtrain-политика требует leak-check-конфиг — не настроен), окружение и флаги юнита владельца
   (`pretrain-j2-unit.sh`: bf16 master kahan, per-layer grad ckpt, FP8 GEMM, mem fraction 0.72, cap 88 ГиБ).
4. **Смета AD-8:** `evidence/budget/pretrain-199m-domain-48k-cpt.json`: target_tokens 660M, gpu_hours_estimate 120 ч,
   limit_usd 0, approved_by — владелец (2026-12-18, «го» в сессии). Host-health-отчёт — свежий перед стартом.
5. **Смоук до старта:** 2 шага в копии каталога (`…-cpt-smoke`): resume с копии, печатный lr на шаге 1665 ≈ 3,0e-4,
   темп шага. **Стоп-правила:** kill-switch через 110 ч; watchdog лосса — EMA(20) > 2× стартового лосса ноги или
   NaN/Inf → `STOP`; чекпойнты каждые 10 шагов, keep-last 3 (плюс отдельные копии шагов ~2000/2245 для A/B).
6. **После ноги:** stream loss (GB10), полный конвейер ADR-026 на PC (сид 1337) от финального чекпойнта, сравнение с
   линией 1463 по carve-out/abstain-ext/stream loss; решение о замене базы — отдельным ADR.

## Alternatives Considered

| Вариант | Плюсы | Минусы |
|---|---|---|
| A. Сделано: косинус от decayed-чекпойнта, новая нога, тот же микс | Без правки тренажёра; мягкий вход (3e-4) и отжиг; доканчивает эпоху; дёшево в решении | Входной lr в 5× выше точки останова (возможен кратковременный бамп лосса — под watchdog); decay-шард Q перечитывает начало (21,8M уже видены); 49 ч GB10 заняты |
| B. WSD с re-warm (`--rewarm-steps`) в train_loop | Канонический re-warm | Правка тренажёра AXIOM (ADR-конфиг-мапы, тесты) — отдельное решение; сейчас не согласовано |
| C. Перепретрейн с нуля по WSD 10–20 % decay, 1 эпоха+ | Чистая кривая | 654M+ токенов ≈ 6+ суток GB10; текущая база уже достаточна для SFT |
| D. Не продолжать: улучшать только SFT (микс претрейна в SFT — ADR-026/исследование §8.3) | Дёшево, уже в очереди | Не устраняет 0,67 эпохи и короткий decay — ограничения базы |

## Consequences

### Positive
- База увидит полную эпоху микса с нормальным отжигом; SFT-конвейер получает вторую базу для сравнения (1463 vs 2495).
- Нога воспроизводима: скрипты `pretrain-cpt-{smoke,unit,watchdog}.sh` в `~/axiom-r4`, курсор и чекпойнты — в новом каталоге.
- Журнал и смета j2 не затронуты.

### Negative
- 49 ч (худший 104 ч) GB10 заняты; другие задачи Spark (батчевые инференсы) — только с mem fraction ≤ 0,1 либо ждать.
- Косинус не даёт стабильной фазы: lr падает с первого шага ноги (это осознанный «re-warm-отжиг», а не WSD).
- Если бамп лосса не устоится за ~50 шагов — нога будет остановлена watchdog; потрачено ≤ 3 ч.

## Reversibility

reversible: `touch STOP` в каталоге ноги; чекпойнты j2 не изменяются (копия); базой SFT остаётся 1463 до отдельного ADR.

## Допущения

```yaml
assumptions:
  - id: AS-1
    statement: "Вход в ногу при lr 3.0e-4 не даёт устойчивого всплеска: EMA(20) лосса в первых 50 шагах <= 2x стартового"
    kind: measurable
    source: ~/gb10-shared/runs/pretrain-199m-domain-48k-cpt/metrics.jsonl
    threshold: { op: "<=", value: 2.0 }
    review_by: 2026-12-19
  - id: AS-2
    statement: "Темп ноги не хуже 1232 токена/с медианы (нога <= 60 ч)"
    kind: measurable
    source: ~/gb10-shared/runs/pretrain-199m-domain-48k-cpt/metrics.jsonl (tokens_per_sec)
    threshold: { op: ">=", value: 1232.0 }
    review_by: 2026-12-20
  - id: AS-3
    statement: "База cpt даёт SFT-конвейеру carve-out >= 0.90 и abstain-ext >= 14/17 на сиде 1337"
    kind: measurable
    source: training/results/deep1665/eval_tune2495_tokDS.f32h.json (после ноги)
    threshold: { op: ">=", value: 0.90 }
    review_by: "2026-12-24"
```

## References
- Запуски: `~/axiom-r4/pretrain-cpt-smoke.sh`, `pretrain-cpt-unit.sh`, `pretrain-cpt-watchdog.sh`;
  смета `~/axiom-r4/evidence/budget/pretrain-199m-domain-48k-cpt.json`; host-health `evidence/host-health/`.
- Курсор исходной ноги: `~/gb10-shared/runs/pretrain-199m-domain-48k-j2/checkpoints/cursor.json` (tokens_total 436,47M).
- `tools/pretrain_run.py --help` (steps/total-steps/resume/schedule), `net/train_loop.py::lr_at` (абсолютный шаг).

## Статус запуска (2026-12-18 21:55 МСК)

Подготовлено на Spark (`~/axiom-r4`): смета `evidence/budget/pretrain-199m-domain-48k-cpt.json`, копии чекпойнтов
и курсора в `~/gb10-shared/runs/pretrain-199m-domain-48k-cpt{,-smoke}/checkpoints/`, скрипты `pretrain-cpt-smoke.sh`
(2 шага), `pretrain-cpt-unit.sh` (830 шагов), `pretrain-cpt-watchdog.sh` (лосс EMA(20) > 2× базы или NaN → STOP;
kill-switch 110 ч; копии чекпойнтов 1900/2100/2300 в `keep/`), свежий host-health-отчёт.

**Блокер:** гейт host-health отказал в смоуке — `xid_count=12 > 0`: в журнале ядра 12 строк
`NVRM: … Out of memory [NV_ERR_NO_MEMORY]` от 2026-12-18 05:13 (инцидент earlyoom с тремя XLA-процессами утром,
до этой сессии). Это не аппаратный Xid, но гейт по конструкции fail-closed (`host-xid`) и не имеет обхода;
журнал живёт до перезагрузки хоста. Решение за владельцем: перезагрузка GB10 (после завершения PC-цепочек
~00:30 — они читают `~/gb10-shared`) либо иной допуск. После перезагрузки: `host_health_report.py --run-ref pretrain-199m-domain-48k-cpt`
→ `systemd-run --user --unit=cpt-smoke … pretrain-cpt-smoke.sh` → проверить lr ≈ 3,0e-4 на шаге 1665 и темп →
`systemd-run --user --unit=cpt-unit … pretrain-cpt-unit.sh` + `--unit=cpt-watchdog … pretrain-cpt-watchdog.sh`.

## Дополнение 2026-12-18 22:20 (библиотека Ариадны: `cuda-kernels/gb10-nvrm-storm{,-cure}`, `midtraining/midtraining-lr-and-scaling`)

1. **Диагноз блокера — NVRM storm, не аппаратный Xid.** 12 строк `NV_ERR_NO_MEMORY` (05:13 локально) — утренний
   инцидент трёх XLA-процессов с дефолтной преаллокацией 91 ГБ каждый (0,75 × 121 ГБ). Сейчас `buddyinfo`
   order-9 = 1543 блоков (здорово), MemAvailable 58 ГБ. Гейт host-health прав по конструкции (fail-closed), журнал
   ядра очищается только перезагрузкой.
2. **Автостарт после перезагрузки** — владельцу достаточно перезагрузить GB10: юнит `~/.config/systemd/user/cpt-autostart.service`
   (enabled, работает под linger) крутит `~/axiom-r4/pretrain-cpt-autostart.sh`: ждёт `xid_count=0` (поле верхнего уровня
   host-health JSON), делает **пилот 20 шагов** (finetune-gates: пилот всегда; должен дойти до шага 1685, лосс ≤ 2× стартового,
   иначе повтор через 10 мин), затем `systemctl --user start cpt-unit.service` + watchdog. `cpt-unit.service` —
   `Restart=on-failure` (падение/kill → resume с последнего чекпойнта, `--resume` уже в скрипте), `TimeoutStopSec=3600`.
   Watchdog дополнен (gb10-longrun-stability): heartbeat старше 40 мин при активном юните → `kill --signal=KILL`,
   systemd перезапустит. Разрядка — удалить `~/gb10-shared/runs/pretrain-199m-domain-48k-cpt/ARMED`.
   Логи: `…/autostart.log`, `…/watchdog.log`. Копии скриптов — `training/results/deep1665/spark/`.
   Тайминг: PC-цепочки читают `~/gb10-shared` до ~00:30 (сид 31337 → finalize → mix40 → stream loss на GB10);
   перезагрузка после этого безопасна, до — mix40 упадёт на чтении чекпойнта.
3. **Decay-шард Q — 15 %** шагов ноги (`--decay-ratio 0.15` вместо 5 %): обзор midtraining (библиотека) — отжиг
   10–20 % токенов на высококачественных данных; фаза Q в тренажёре не зависит от типа расписания, при косинусе
   это и есть «быстрый» участок. Скрипты смоука/юнита обновлены.
4. **Профилактика storm (корневые слои — нужен sudo, владельцу):** слой 1 — swap 16 ГБ, `vm.min_free_kbytes=2097152`,
   `vm.compaction_proactiveness=100`, `vm.swappiness=10`, `vm.watermark_scale_factor=150`, `vm.extfrag_threshold=200`,
   THP `never/never/0`; слой 2 — mem-guardian (`compact_memory` каждые 2 с, `/proc/buddyinfo` order-9 < 100 — алерт).
   Рабочее правило без root уже введено: `~/gb10-shared/jev-slm-sync/gb10_preflight.sh` (source до GPU-задачи:
   order-9 ≥ 100, MemAvailable ≥ 24 ГБ, ни одного GPU-процесса с `XLA_PYTHON_CLIENT_MEM_FRACTION > 0.35`) —
   проверен: `order-9=1543 MemAvailable=58ГБ python_procs=3 -> OK`.
5. **SFT на GB10.** Лог ax_sft синхронизируется только на шагах 1 и кратных 20 → «elapsed» на шаге 20 включает
   компиляцию XLA первого шага: прежние «≥ 8 с/шаг» — артефакт окна. Добавлена атрибуция `AX_SFT_PHASE_TIMERS=1`
   (data/gpu на окно 20 шагов, время шага 1 с компиляцией). Калибровки: `sft_bench3.sh` (20 шагов, bs 2/8/32) и
   `sft_bench4.sh` (60 шагов, steady-state, с атрибуцией) — в работе. Гипотеза
   (spark-vs-spot): шаг bs 2 × 640 ограничен запусками ядер и оптимизатором на 199M параметров, а не вычислением,
   поэтому bs 32 почти не дороже — тогда GB10 пригодна для новых рецептов (mix40) параллельно с PC, но не для
   репликации сидов (нужен тот же bs). Пакинг последовательностей в ax_sft невозможен без правки модели:
   AXIOM `net/model.py` не поддерживает `cu_seqlens`/`segment_ids` (сквозное внимание между примерами).

## Пилот ядра/троттлинга (2026-12-18 22:40) — сделан в виде «лестницы на реальной ноге», ждёт перезагрузки

Замеры: в простое SM 2405 МГц (макс 3003), 13 Вт, 57 °C, причин троттлинга нет. Внутри ноги j2 (шаги 924→1665):
tokens/s 1659 (первые 100 шагов) → 690 (последние 100), шаг 158 → 380 с — деградация в ходе прогона; телеметрии
в `metrics.jsonl` нет, причину (тепло/сотенанты) по журналу не разделить. Бенчмарк владельца (evidence/mfu-55/cycle34-tune):
стационар ноги **1389 ток/с**, шаг 23,6 с при B=4 — то есть нога уже идёт на стационарной скорости тренажёра, а
кампания MFU (36 циклов: batch/accum, fp8, MoE-bwd, тайлинг, fused dispatch, async/prealloc, fuse) рычаги ядра почти исчерпала
(«рычаг тайлинга закрыт», dispatch −50 % отклонён). Мой прежний прогноз «49 ч → 35 ч» был завышен.

Что сделано: `~/axiom-r4/pretrain-cpt-ladder.sh` (копия в `training/results/deep1665/spark/`): 5 вариантов × 3 шага
настоящей ноги от копии чекпойнта 1665 (шаг 1 — с компиляцией, 2–3 — стационар), флаги юнита владельца как база, по одному
рычагу на вариант: v0 base, v1 remat none, v2 autotune 4, v3 dense flash, v4 micro 2; телеметрия clocks/power/temp/throttle
каждые 5 с; чекпойнты не пишутся, курсор не двигается; итог `ladder_summary.json` (step_s, tokens/s, лосс-паритет к v0,
max temp/min clocks). Профайлер `tools/profile_step.py` для l3-full не работает («persistent kernel C=64,H=6 не в sieve») —
поэтому лестница именно на ноге. Запуск: автостарт после перезагрузки при флаге `LADDER` (поставлен) — лестница (~1 ч 15 мин,
смета cpt), затем пилот 20 шагов и юнит. Решение о смене флагов юнита — за владельцем по `ladder_summary.json`.
Ожидание по данным кампании: remat none — единственный рычаг с потенциальными +10–15 % (если память позволит), остальные ≤ 5 %;
главный рычаг против «49 → 104 ч» — тепло и отсутствие сотенантов (правило preflight: сумма MEM_FRACTION ≤ 0,85).

## Запуск 2026-12-19 (перезагрузка GB10 по команде владельца «перезагрузи сам», `sudo -n systemctl reboot`)

Два гейта тренажёра, которые я не учёл, и как обошёл:
1. **`decay_ratio` запиннен в курсоре (H4):** resume с `--decay-ratio 0.15` отклонён («параметры не совпали с
   запинненными в курсоре: decay_ratio 0.05 != 0.15»). Пункт Decision 2 про 15 % **отменён** — нога идёт с 5 % Q-шарда
   как исходная нога; иначе только новая нога без resume (невозможно: курсор данных — в чекпойнте).
2. **`host-gpu-churn`: один GPU-прогон на загрузку** (`gpu_runs_since_boot=1 → reboot перед длинным прогоном`).
   Лестница из 5 вариантов + пилот + юнит = 7 прогонов → автостарт v2 — машина состояний с перезагрузками:
   `PHASE=ladder` (по одному варианту за загрузку, `LADDER_QUEUE`) → reboot → `PHASE=pilot` (20 шагов) → reboot →
   `PHASE=unit`. Состояние: `…/pretrain-199m-domain-48k-cpt/{ARMED,PHASE,LADDER_QUEUE}`; лог `autostart.log`;
   пилот-проверка `cpt_pilot_check.py` (persist, не /tmp). Первая попытка без учёта гейта ушла в отказ — исправлено,
   GB10 перезагружена второй раз в 05:31Z (по часам хоста), v0_base стартовал на чистой загрузке (boot=22 s,
   preflight order-9=3718, MemAvailable=111 ГБ).
Скрипты (копии): `training/results/deep1665/spark/pretrain-cpt-autostart.sh`, `pretrain-cpt-ladder.sh`.

## Троттлинг: что показала библиотека и первый замер (2026-12-19 05:50Z по часам хоста)

Библиотека (`gb10/gb10-longrun-stability` §4, `sm121-profiling`): под плотной тренировкой исправная GB10 держит мощность
стационарно; «пила» мощности после прогрева = троттлинг/лимит платформы; деградация ток/с > 10–15 % за час = тепловой
стационар или фрагментация (смотреть, что просело первым — мощность или память); OEM: Founders Edition сбрасывает частоты
раньше vapor-chamber версий (MSI EdgeXpert), разница 5–10 % на устойчивой нагрузке; +5–7 °C в комнате смещают точку
троттлинга; не ставить бокс в нишу. Наша GB10 — референс (FE).

Замер лестницы (v0_base, 1 шаг до остановки по смете): GPU **88 °C, 56–59 Вт, clocks_throttle_reasons 0x20 = SW thermal
slowdown** в первом же шаге (619 с с компиляцией, 423 ток/с; лосс 2,7353 при lr 3,04e-4 — вход без всплеска), SoC-зона
acpitz 98 °C. Вывод: нога **связана охлаждением, а не лимитом мощности** (63 Вт против >100 Вт возможности) — ускорение
ядер (remat/autotune/flash) при тепловом пределе даёт меньше, чем обещал MFU-бенчмарк в холодном состоянии; реальный
рычаг — физический: холодная комната, свободный тракт воздуха, (для будущих покупок) vapor-chamber версия.
Телеметрия теперь пишется в ноге: watchdog каждые 10 мин → `watchdog_telemetry.csv` (мощность, clocks.sm, температура,
причина троттлинга), лестница — каждые 5 с. ETA ноги считать по троттлированному стационару из `ladder_summary.json`
(v2–v4, v0/v1 перезапуски), а не по 1389 ток/с холодного бенчмарка.

## ETA ноги уточнён по лестнице (2026-12-19 09:35 МСК)

Стационар ноги на чистой загрузке (v0_base, micro 1): **423 / 382 с/шаг (620–686 ток/с)** при GPU 89 °C, 56 Вт,
SM 2392 МГц (макс 3003), throttle 0x20 (SW thermal slowdown); v4_micro2: 368 с/шаг. Прежняя медиана j2 1232 ток/с —
смесь холодных первых шагов ноги (158 с/шаг после reboot) и троттлированного хвоста (380 с). Реалистичная ETA ноги:
830 × ~400 с ≈ **92 ч** (худший случай AD-8 — 104 ч — почти совпал). Пилот 20 шагов ≈ 2,3 ч. Программных рычагов
против теплового предела нет (power limit N/A, fan N/A; `nvidia-dgx-telemetry` с 15 датчиками отключён — root);
DGX Dashboard на 127.0.0.1:11000 отдаёт сенсоры только через UI/авторизацию. Watchdog пишет `power.draw.instant`,
`clocks.sm/clocks.max.sm`, температуру и причину троттлинга каждые 10 мин (`watchdog_telemetry.csv`).
