# Независимая проверка решения A3 (ADR-019 Am.57): финальный рецепт ckpt1658 = TUNE-6 (r4_extra v2)

Дата проверки: 2026-12-16 · границы: только чтение (правок вне `reports/**` нет) · проверяемое решение: `docs/adr/ADR-019-pereobuchenie-chekpoynta-spark-arch195m-step.md:273-284`, `training/results/ax199_abstain_final.json:1-13,54`.

## Вердикт

**FAIL** — независимый пересчёт по первичным файлам `training/results/*` **не подтверждает** ключевое новое основание A3: результата TUNE-6 на сиде 1337 (`ax199_abstain_s1337-t6.*`, carve-out 119/131, r4 15/16) в репозитории и worktree нет ни в `training/results/`, ни в `training/runs/`. Дополнительно в обосновании A3 есть арифметическая ошибка (доля r4 для v3 указана 27,2%, фактически 24,0%) и расхождение `n_train` (3872 в ADR/STATE против 3870 по текущим данным после fix-18). При этом проверяемые части A3 проходят: TUNE-5c на 2/3 сидов подтверждён первичными файлами и на 3/3 — сводом; доля r4 в миксе v2 = 20,5% ≤ 26%; пререгистрация ADR-019 не изменена; watcher fail-fast на `STOP`/отсутствие ключей даёт exit 4.

Итоговая матрица:

| Проверка | Результат | Комментарий |
|---|---|---|
| TUNE-5c: s1337, s2027 (carve-out, контроль, r4) | PASS | первичные JSON в `training/results/` |
| TUNE-5c: s31337 (carve-out 0,870, контроль 0,664, r4 6/16) | CONCERN | первичных файлов нет; только производный `replicate_t5c_summary.json` |
| TUNE-5c 3/3: средние 0,868 / 0,677, r4 6/16 < 8 | PASS (по своду) | арифметика свода верна; 2/3 сверено с первичными |
| TUNE-6 s1337: carve-out 0,908 (119/131), r4 15/16, +8,4 п.п. к v1 | **FAIL (не проверяемо)** | первичный результат/лог прогона отсутствует |
| Доля r4 в миксе v2 (431 строка r4_extra) | PASS | 793/3870 = 20,49% (по старой базе 793/3872 = 20,48%) ≤ 26% |
| Обоснование отклонения v3 «27,2% > 24–26%» | **FAIL (числовая ошибка)** | фактически 973/4050 = 24,02% (973/4052 = 24,01%); 27,2% = 973/3572 — неверный знаменатель |
| Смена рецепта не меняет пороги/протокол ADR-019 | PASS | diff `61c4e9c` только дописывает Am.57 и обновляет STATE; пороги и prefill не тронуты |
| Watcher fail-fast на STOP / const / пустой extra / нет файла | PASS | `final_recipe_check.py --require-files` exit 4; проверено изолированно |
| `final_recipe_check --require-files` на текущем STATE в worktree | CONCERN | exit 4: `abstain_train_clean.jsonl` и `r4_extra_clean.jsonl` отсутствуют в worktree (gitignored) |
| `n_train` TUNE-6 = 3872 | CONCERN | текущие данные дают 3870 (2835+604+431); 3872 = 2837+604+431 (база до fix-18) |
| STATE `next` указывает v1 | CONCERN | `ax199_abstain_final.json:54` всё ещё `r4_extra_clean_v1.jsonl`; watcher поле не читает |

## (а) TUNE-5c: 3 сида, контроли, r4

Первичные файлы, доступные в worktree/git:

- `training/results/ax199_abstain_s1337-t5c.json` (runs: `ax199-abstain-s1337-t5c-prefill`; baseline: `ax199-sft1463c-s1337-prefill`)
- `training/results/ax199_sft1463c_s1337.json`
- `training/results/ax199_abstain_s2027-t5c.json` (runs: `ax199-abstain-s2027-t5c-prefill`)
- `training/results/ax199_sft1463c_s2027.json`

Пересчёт из `slices` первичных JSON (команда — чтение JSON и печать срезов `carve-out (131, non-dns)` и `carve-out/r4_findings`):

| Сид | Роль | carve-out | r4_findings | Источник |
|---|---|---:|---:|---|
| 1337 | рецепт | 108/131 = 0,8244 | 6/16 = 0,3750 | `ax199_abstain_s1337-t5c.json` |
| 1337 | контроль | 91/131 = 0,6947 | 5/16 = 0,3125 | `ax199_sft1463c_s1337.json` |
| 2027 | рецепт | 119/131 = 0,9084 | 6/16 = 0,3750 | `ax199_abstain_s2027-t5c.json` |
| 2027 | контроль | 88/131 = 0,6718 | 6/16 = 0,3750 | `ax199_sft1463c_s2027.json` |
| 31337 | рецепт | 114/131 = 0,8702 | 6/16 = 0,3750 | **первичного файла нет**; `replicate_t5c_summary.json` (`seed_rows[seed=31337].recipe_guards`) |
| 31337 | контроль | 87/131 = 0,6641 | 6/16 = 0,3750 | **первичного файла нет**; `replicate_t5c_summary.json` (`control_guards`) |

Проверка:
- `git ls-files training/results` и `git log --all -- training/results/ax199_abstain_s31337-t5cv1.json training/results/ax199_sft1463c_s31337.json` — файлов нет ни в worktree, ни в истории. `replicate_t5c_summary.json` — производный свод; для сидов 1337/2027 его `recipe_guards`/`control_guards` побайтно совпадают с пересчётом из первичных JSON (сверено скриптом: `recipe_guards` и `control_guards` равны).
- Средние по 3 сидам из `replicate_t5c_summary.json`: carve-out рецепта `(108+119+114)/3 = 113,6667/131 = 0,8677` (в ADR 0,868), контроль `(91+88+87)/3 = 88,6667/131 = 0,6768` (0,677). r4 по всем сидам рецепта `6/16` → гард `r4 ≥ 8/16` не пройден. Числа ADR (`0,824 / 0,908 / 0,870` против `0,695 / 0,672 / 0,664`; r4 6/16) воспроизводятся, но вклад s31337 опирается только на свод, а не на первичный результат.
- Замечание по базе: в задании/ADR фигурирует «база sft1463c-s1337-prefill 0,710», но первичный `ax199_sft1463c_s1337.json` даёт для самой базы **91/131 = 0,695** (срез `vs_base` = `93/131 = 0,710` — это `ax199-sft-s1337-prefill`, т.е. другой базовый прогон, ckpt1400). Смешение баз уже отмечалось в `reports/swarm/prefill-audit.md:58`; в Am.57 эта цифра не используется, но в проверяемом факте она подписана неверно.

## (б) TUNE-6 s1337, доля r4 и v3

### TUNE-6 s1337: результат отсутствует

- `git ls-files training/results training/runs` и `ls training/results training/runs` не содержат `ax199_abstain_s1337-t6.*`, `ax199-abstain-s1337-t6*` и вообще файлов TUNE-6.
- `git log --all -S 'ax199_abstain_s1337-t6'` и `-S '15/16'` находят только постановку (`training/post_repl.sh:6,8`, `training/results/ax199_abstain_final.json`, ADR Am.57) и не находят JSON результата.
- В `training/results/ax199_*.json` нет ни одного файла с carve-out `119/131` и `r4 15/16` одновременно: `119/131 = 0,908` есть у `ax199_abstain_s2027-t5c.json`, но там `r4 6/16`.
- Следовательно, утверждения Am.57:275 / `ax199_abstain_final.json:5,12,13` — carve-out `0,908 (119/131)`, `r4 15/16`, «тот же сид на v1 — 0,824 и 6/16», «+8,4 п.п. к v2» — **нельзя независимо подтвердить** по первичным артефактам. Арифметика самих заявленных чисел верна (`(119-108)/131 = 8,40 п.п.`; `15/16 = 0,9375 > 8/16`), но источник отсутствует. `training/post_repl.sh:6-8` задаёт прогон и prefill-eval (`PREFILL=1`) — это только постановка, не результат.

### Воспроизведение данных v2/abstain и доля r4

В `/tmp` (без изменения `training/data/**`) запущены генераторы с патчем каталога данных:
- `build_r4_extra.py` (дефолты `--n-lint 11 --n-registry 120 --n-lint-rich 300 --seed 20261216`) → 431 строка, `{'lint': 11, 'registry': 120, 'lint_rich': 300}`, `target=[]` у 24; raw sha256 `4b01852d32bbbe57166f82592b7fda5966b0f21deb737581b8fd100ba1514c94` — совпадает с `manifest_r4_extra.json`.
- `build_abstain.py` (дефолты) → 604 строки; sha256 `89dd9334272e25689a9d1d5dd19247c2258781f842c0b7d3a9f81d3b2488af39` — совпадает с `manifest_clean.json`.
- `clean_split.py` → `r4_extra_clean.jsonl`: 431 строка, все `role=r4_findings`, sha256 `fa372065436f62475b70889570bfdc32d7cccfc9f1d0f9875cb71f32414db451` (совпадает с `manifest_clean.json`); `abstain_train_clean.jsonl`: 604 строки, все `role=r2_call`.

Текущие базовые clean-файлы (подтверждено `python3 training/data/data_audit.py` и подсчётом строк):
`197 + 944 + 1694 = 2835` строк; из них `r4_findings` = `40 + 0 + 322 = 362`, `r2_call` = 1456, `r9_contract` = 1017.

| Микс | База | +abstain | +r4_extra | Всего | r4-строки | Доля r4 | Доля lint |
|---|---:|---:|---:|---:|---:|---:|---:|
| V2 (факт, текущая база) | 2835 | 604 | 431 | 3870 | 362+431 = 793 | **20,49%** | 341/3870 = 8,81% |
| V2 (если база 2837 до fix-18) | 2837 | 604 | 431 | 3872 | 793 | **20,48%** | 341/3872 = 8,81% |
| V2+V3 (текущая база) | 2835 | 604 | 431+180 | 4050 | 362+431+180 = 973 | **24,02%** | 521/4050 = 12,86% |
| V2+V3 (база 2837) | 2837 | 604 | 611 | 4052 | 973 | **24,01%** | 521/4052 = 12,86% |

Выводы:
1. **V2: доля r4 = 20,49% ≤ 26% — требование выполнено.** (Если сравнивать с ориентиром r4_lint_analysis §5.2 «не поднимать выше ~24%» — тоже ниже.) Ошибочная цифра `25,9%` в `r4_lint_analysis.md:172` (`1003/3872`) получается двойным учётом registry v2 (120 строк); это уже исправлено в `r4_extra_v3_report.md:70`.
2. **V3: заявленные 27,2% неверны.** `973/4052 = 24,01%` (и `973/4050 = 24,02%`). `27,2%` получается только при делении числителя с v2+v3 на знаменатель TUNE-5c `3572` (`973/3572 = 27,24%`; либо `973/3570 = 27,25%`), т.е. знаменатель не включает добавленные 431 и 180 строк. Фактическая доля 24,0% находится **внутри** ориентира 24–26% (и равна верхней границе «~24%»); утверждение ADR:279 / STATE:12 «27,2% > рекомендованной 24–26%» арифметически неверно. Откладывать v3 всё равно можно (нет SFT-результатов, новая экспериментальная точка TUNE-7, файл не в manifest_clean), но не по основанию «27,2% > 24–26%».

### n_train 3872 vs 3870

`manifest_clean.json`: `model_A_total = 2835` (после fix-18: `aug1_clean` 946→944, коммит `0b253b5`, 2026-12-16 06:10 +0300 = 03:10Z). ADR:275/277 и STATE:12 указывают `n_train 3872 = 2837 + 604 + 431` (база до fix-18). Текущий рецепт даст `2835 + 604 + 431 = 3870`. Без run-JSON/лога TUNE-6 невозможно установить, обучался ли он на 3872 (до fix-18) или на 3870; в любом случае цифра 3872 в STATE/ADR не соответствует текущим файлам, а финальный watcher на 1658 получит 3870 строк (на 2 строки меньше — удалённые fix-18 near-verbatim carve-out из `aug1_clean`). Это не меняет долю r4 (>26%), но расхождение с репликацией TUNE-6 требует фиксации.

## (в) Пререгистрация ADR-019 не изменена

- `git diff 61c4e9c~1 61c4e9c --stat`: изменены только `docs/adr/ADR-019-...md` (+12 строк, только добавлен раздел Am.57 `273-284`) и `training/results/ax199_abstain_final.json` (+30/-7). Никакие пороги/протокол в существующих строках ADR не правились.
- Предрегистрированные пороги на месте (ADR:112-113,129,201-202): abstain ≥ 14/18; hard ≥ 31/33; traj-step ≥ 16/18; tool-call ≥ 64/82; r4 ≥ 8/16; r9 ≥ 14/15; carve-out ≥ 92/131; TUNE/STOP abstain 9–13 / ≤8 (:115-116); репликация по средним 3 сидов против 3 контролей (:211-215).
- Протокол оценки — тот же prefill пустого `<think>`: `training/post_repl.sh:8` (`PREFILL=1`), `training/watch_spark_then_sft.sh:52` (`PREFILL=1`), `training/eval_abstain_seed.sh:14-17` (суффикс `-prefill` и `--prefill`). Watcher по-прежнему гонит 3 сида рецепта + 3 парных контроля (`ax199-final-s*` / `ax199-ctrl-s*`, `watch_spark_then_sft.sh:46-49`) — это репликация TUNE-6, критерии те же.
- Замечание: решение опирается на 1 сид TUNE-6 (Am.57 Consequences это признаёт); это выбор рецепта, а не смена порогов/протокола — вердикт по-прежнему выносится по 3 сидам против 3 контролей.

## (г) Watcher fail-fast и STATE

`training/watch_spark_then_sft.sh:37-43`:
```
recipe_parse(){ python3 training/final_recipe_check.py --require-files "$STATE" training/data; }
_recipe="$(recipe_parse)" || { log "..."; log "SFT не запущен (fail-fast finding-42)"; exit 4; }
```
Проверено изолированно (`final_recipe_check.py` на синтетических STATE в `/tmp` с dummy-файлами данных):
- валидный STATE (extras `abstain_train_clean.jsonl,r4_extra_clean.jsonl`, `cosine`, `0.5`, `TUNE`) → exit 0, `EXTRA=... LRS=cosine TMIX=0.5`;
- `verdict=STOP` → exit 4 (`ERR: verdict=STOP — устаревшее решение...`);
- нет `lr_schedule_for_final` → exit 4 (не молчаливый `const`); `linear` → exit 4;
- нет `think_mix_for_final` → exit 4; пустой `recipe_extra_for_final` без `recipe_is_base=true` → exit 4; с `recipe_is_base=true` → exit 0;
- отсутствующий файл данных при `--require-files` → exit 4;
- legacy-ключ `extra_for_final` поддержан явно → exit 0.
- `run_abstain_seed.sh:16-18` не подставляет `const`/abstain при пустом `EXTRA`: `${EXTRA-abstain_train_clean.jsonl}` при переданном `EXTRA=""` даёт пустой список (контроль без extra), а `LR_SCHED` watcher передаёт явно (`watch_spark_then_sft.sh:48`). Молчаливого отката на `const` в watcher нет.
- Тесты `training/test_final_recipe_and_manifest.py`: все 7 функций PASS локальным runner'ом (без pytest): `test_final_state_contract_and_watcher`, `test_final_recipe_check_fail_fast_cases`, `test_read_rows_fail_fast_on_sha_and_count_mismatch`, `test_read_rows_strict_manifest_flag`, `test_read_rows_verifies_manifest_and_records_fingerprint`, `test_base_clean_files_match_manifest_clean`, `test_artifact_manifest_required_fields_and_sha`.
- **Но** в чистом worktree `python3 training/final_recipe_check.py --require-files training/results/ax199_abstain_final.json training/data` даёт **exit 4**: `ERR: нет файла данных training/data/abstain_train_clean.jsonl; нет файла данных training/data/r4_extra_clean.jsonl`. Оба extra-файла gitignored (`training/.gitignore: data/*.jsonl`) и в worktree отсутствуют; `data_audit.py` подтверждает `MISSING` при совпадающих sha в манифесте. Поэтому заявление Am.57:277 «проверено ... exit 0» в этом снимке **не воспроизводится**; оно будет верно только на хосте, где файлы данных присутствуют и совпадают с sha из `manifest_clean.json` (иначе `data_manifest_guard.read_rows` упадёт до обучения).
- STALE: `ax199_abstain_final.json:54` (`next`) всё ещё перечисляет `r4_extra_clean_v1.jsonl`, хотя верхнеуровневый `recipe_extra_for_final` уже v2 (`r4_extra_clean.jsonl`); watcher читает только `recipe_extra_for_final`, так что функционально не влияет, но противоречие в артефакте.

## Команды проверки (воспроизводимо)

```bash
# первичные числа TUNE-5c s1337/s2027 и контроли
python3 - <<'EOF'
import json
for f in ['training/results/ax199_abstain_s1337-t5c.json','training/results/ax199_abstain_s2027-t5c.json',
          'training/results/ax199_sft1463c_s1337.json','training/results/ax199_sft1463c_s2027.json']:
    d=json.load(open(f)); m={s['slice']:s for s in d['slices']}
    print(f, m['carve-out (131, non-dns)']['model_seeds'], m['carve-out/r4_findings']['model_seeds'])
EOF

# наличие/отсутствие TUNE-6 и s31337 первичных файлов
git ls-files training/results | grep -E 't6|s31337-t5cv1|sft1463c_s31337' || echo "нет"
git log --all -S 'ax199_abstain_s1337-t6' --oneline

# свод 3 сидов и его сверка с первичными
python3 - <<'EOF'
import json, statistics
S=json.load(open('training/results/replicate_t5c_summary.json'))
print([ (r['seed'], r['recipe_guards']['carve_out'], r['control_guards']['carve_out'], r['recipe_guards']['r4'], r['control_guards']['r4']) for r in S['seed_rows']])
print(statistics.mean(r['recipe_guards']['carve_out'] for r in S['seed_rows'])/131,
      statistics.mean(r['control_guards']['carve_out'] for r in S['seed_rows'])/131)
EOF

# воспроизведение v2/abstain в /tmp и подсчёт долей r4
python3 - <<'EOF'
# см. также run-лог: build_r4_extra.py/build_abstain.py/clean_split.py с D=/tmp/...
# фактические sha: v2 raw 4b01852d..., v2 clean fa372065..., abstain 89dd9334...
base_r4=362; v2=431; v3=180; base_n=2835; abstain=604
print('v2', (base_r4+v2), '/', base_n+abstain+v2, '=', (base_r4+v2)/(base_n+abstain+v2))
print('v3', (base_r4+v2+v3), '/', base_n+abstain+v2+v3, '=', (base_r4+v2+v3)/(base_n+abstain+v2+v3))
print('wrong 973/3572 =', 973/3572)
EOF

# контракт STATE/watcher
python3 training/final_recipe_check.py --require-files training/results/ax199_abstain_final.json training/data; echo "exit=$?"
python3 - <<'EOF'
# 7 тест-функций test_final_recipe_and_manifest.py напрямую (pytest-free)
import importlib.util, sys
spec=importlib.util.spec_from_file_location('t','training/test_final_recipe_and_manifest.py')
m=importlib.util.module_from_spec(spec); sys.modules['t']=m; spec.loader.exec_module(m)
for n in [x for x in dir(m) if x.startswith('test_')]: getattr(m,n)(); print('PASS',n)
EOF

# пререгистрация не тронута
git diff 61c4e9c~1 61c4e9c --stat
python3 training/data/data_audit.py
```

## Блокеры для снятия FAIL (вне границ этой задачи; только находки)

1. Закоммитить/приложить первичный результат TUNE-6 s1337 (`training/results/ax199_abstain_s1337-t6.json` или эквивалент) и per-task `training/runs/ax199-abstain-s1337-t6-prefill-thinkeek.json` (+ лог с `n_train`), чтобы пересчитать 119/131, r4 15/16 и +8,4 п.п. независимо.
2. Закоммитить первичные `ax199_abstain_s31337-t5cv1.json`, `ax199_sft1463c_s31337.json` (и соответствующие `training/runs/*-prefill-thinkeek.json`) для 3/3 репликации TUNE-5c.
3. Исправить обоснование A3/STATE: доля r4 v3 = 24,0% (973/4050 или 973/4052), а не 27,2%; `n_train` текущего рецепта = 3870 (или явно оговорить 3872 как историческую базу до fix-18 и зафиксировать, на какой версии данных обучался TUNE-6); `next` в STATE — `r4_extra_clean.jsonl` (v2).
4. Либо закоммитить чистые extras (`abstain_train_clean.jsonl`, `r4_extra_clean.jsonl`) в разрешённом виде, либо зафиксировать, что `final_recipe_check --require-files` exit 0 проверен только на хосте с этими файлами (в чистом worktree сейчас exit 4).
