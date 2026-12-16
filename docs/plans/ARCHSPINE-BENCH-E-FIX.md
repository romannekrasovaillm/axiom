# ArchSpine bench: исправление дефекта E (`expected.affected`)

- Дата: 2026-12-16
- Версия бенча: **1.1.0** (`meta.version`), n=67 (A 5, B 12, C 12, D 8, E 10, F 10, G 10)
- Файл бенча: `docs/plans/archspine_bench.json`, sha256 файла `ab77152f9a58ca62…` (`ab77152f9a58ca62fc69692ffb196ae564a073e2daf0015f44b95d34186967f1`)
- `meta.sha256` (канонический sha256 набора задач): `282284b6cb74b03f12d374a8edd875367fffca190df9cd6508fa13a91881d35c`
- Прежний бенч: `docs/plans/archspine_bench.v39c7853f.json` — **не изменён**, sha256 `39c7853f75d2d2f9d85f323250044fbce5b3061999fe9aebd1bc4a734b90e61d`
- Источник: `spine model impact --id <entity> --json <repo>` (CLI доступен в worktree, rc=0; 69 строк `affected` включая саму сущность → **68** сущностей для `expected.affected`). Снимок сохранён: `docs/plans/archspine_bench_e_impact_snapshot.json` (sha256 файла `edc904742fdf0a6b4bacb5f7562c65f6d6f6a3a1afef49e43ed659d5f1dce10d`, канонический sha256 сущностей `506983bb80385a8f0c562da0ba65d781399a04a75f09e8c0f4034cc5edc2b6a1`, `repo_head=5538acb`).

## Что сделано

1. `docs/plans/build_archspine_bench.py`:
   - убрано усечение `affected[:15]` в `family_E` → `expected.affected` = полный список;
   - пути `REPO`/`OUT` вычисляются от расположения скрипта (переопределяются `ARCHSPINE_BENCH_REPO`), хардкод `/home/roman/jev-slm` удалён;
   - добавлены `BENCH_VERSION = "1.1.0"`, запись `meta.version`, `meta.sha256 = sha256(канонический JSON tasks)`;
   - добавлены воспроизводимые режимы `--capture-snapshot` (снять полный `spine model impact` E-01..E-10 в evidence-снимок) и `--patch-e --impact-source snapshot|cli` (пересобрать только `expected.affected` задач E из полного источника, сохранив остальные 57 задач побайтно).
2. `docs/plans/archspine_bench.json`: изменены только `expected.affected` у E-01..E-10 (15 → 68) и `meta` (`version: 1.1.0`, `sha256` c72190d7… → 282284b6…); `id`, `prompt`, `expected` остальных 57 задач побайтно неизменны; дефекты G (префикс пути) и C (`min_match`) не тронуты — раннер их нормализует.
3. `docs/plans/archspine_bench_e_impact_snapshot.json`: новый снимок полного ответа CLI для 10 сущностей (`affected`, `n_affected_expected`, `raw_stdout_sha256`, `summary`). Сборка из снимка и из живого CLI даёт побайтно одинаковый `archspine_bench.json` (sha256 `ab77152f9a58ca62fc69692ffb196ae564a073e2daf0015f44b95d34186967f1`).
4. `training/eval_archspine_bench.py`: обновлён текст раздела отчёта о дефектах bench (E исправлен в `meta.version=1.1.0`); логика чекеров и вех не менялась. sha256 `45cfd79c3082c17e21ce9bd5d3ad9448b48ddc22ca0f972dfd37a1bbe8bb5664`.
5. `training/results/archspine_bench_rules_baseline.v2.json` / `.md` — новый пересчёт rules baseline; прежние `training/results/archspine_bench_rules_baseline.json` / `.md` не перезаписаны (старый json sha256 `4b598e2fd6fa430f928ce614fce6e084df572d5d282404eb96faede4b4d4021f`, старый md sha256 `917643ac887aaf92bb903d366b372bd0ecbb532d6636254f83e803df0e01c9db`).
6. `training/results/archspine_bench_gold_selftest.v2.json` / `.md` — прогон gold-самотеста на новом бенче; прежние `archspine_bench_gold_selftest.*` не перезаписаны.

## Проверки

- **Gold-самотест раннера**: `67/67 = 1.0000` (A 5/5, B 12/12, C 12/12, D 8/8, E 10/10, F 10/10, G 10/10), M1 PASS, M2 PASS, M3(A) PASS (`training/results/archspine_bench_gold_selftest.v2.json`, sha256 `e02324143974cbbec3832a3c14d589e57a14470a9e9375f92be4a1bcb19ac456`).
- **Rules baseline v2**: `67/67 = 1.0000`; **E_jaccard_mean = 1.0** (порог ≥0.6), id_accuracy = 1.0 (≥0.80), выдуманных id = 0/697 (0.0); **M2 = PASS**, M1 PASS, M3(A) PASS. Все 10 задач E: J=1.0. Файлы: `training/results/archspine_bench_rules_baseline.v2.json` (sha256 `958827bc7d3d00847fbd6f8de0fad39bae3ea55289456036d667a190f2aa391e`), `.md`.
  - Прежний baseline (на старом бенче): 57/67, E_jaccard=0.2206, M2 FAIL — сохранён без изменений как исторический замер.
- **Инварианты diff** (проверено скриптом): 57 задач вне E идентичны побайтно (канонический JSON); у всех E изменён только `expected.affected`; в `meta` изменены только `version` и `sha256`; старый файл бенча sha256 не изменился.
- **Тесты раннера**: `training/test_archspine_bench.py` — 6/6 PASS (без pytest: вызов `test_*` из python).
- **Fitness-гейт**: `fitness_check` (MCP spine, `no_exec=true`, путь worktree) — `passed=true`, правил 54, нарушений 0 (error 0, warn 0), ослаблений нет; content-покрытие 254/254, пустых glob 0.

## Воспроизведение (без сети и GPU)

```bash
# 1. Пересобрать новый бенч из сохранённого старого + evidence-снимка (детерминированно, sha256 = ab77152f9a58ca62fc69692ffb196ae564a073e2daf0015f44b95d34186967f1)
python3 docs/plans/build_archspine_bench.py --patch-e \
  --bench-in docs/plans/archspine_bench.v39c7853f.json \
  --out docs/plans/archspine_bench.json \
  --impact-source snapshot
sha256sum docs/plans/archspine_bench.json   # ab77152f9a58ca62fc69692ffb196ae564a073e2daf0015f44b95d34186967f1

# 1а. Альтернатива: из живого CLI worktree (результат побайтно тот же)
python3 docs/plans/build_archspine_bench.py --patch-e \
  --bench-in docs/plans/archspine_bench.v39c7853f.json \
  --out /tmp/archspine_bench.cli.json --impact-source cli
cmp /tmp/archspine_bench.cli.json docs/plans/archspine_bench.json && echo IDENTICAL

# 1б. Обновить evidence-снимок из CLI (канонический sha256 сущностей 506983bb80385a8f0c562da0ba65d781399a04a75f09e8c0f4034cc5edc2b6a1)
#     (generated_at меняется → sha256 файла снимка меняется; содержимое entities то же)
python3 docs/plans/build_archspine_bench.py --capture-snapshot \
  --bench-in docs/plans/archspine_bench.v39c7853f.json \
  --snapshot docs/plans/archspine_bench_e_impact_snapshot.json

# 2. Gold-самотест (67/67)
python3 training/eval_archspine_bench.py --gold-selftest --name gold_selftest.v2

# 3. Пересчёт rules baseline в новые файлы v2
python3 training/eval_archspine_bench.py --rules-baseline --name rules_baseline.v2

# 4. Проверка diff и тестов раннера
diff -u docs/plans/archspine_bench.v39c7853f.json docs/plans/archspine_bench.json
python3 - <<'PY'
import json
o=json.load(open('docs/plans/archspine_bench.v39c7853f.json')); n=json.load(open('docs/plans/archspine_bench.json'))
assert all(a==b for a,b in zip(o['tasks'],n['tasks']) if a['family']!='impact')
assert all(a['id']==b['id'] and a['prompt']==b['prompt'] and a['context']==b['context'] and a['checker']==b['checker'] for a,b in zip(o['tasks'],n['tasks']))
for a,b in zip(o['tasks'],n['tasks']):
    if a['family']=='impact':
        assert a['expected'].keys()==b['expected'].keys()=={'affected'}
        assert len(a['expected']['affected'])==15 and len(b['expected']['affected'])==68
print('OK: non-E identical; E 15->68')
PY
```

## E-задачи: было → стало

| id | entity | было | стало | raw stdout sha256 (CLI) |
|---|---|---:|---:|---|
| E-01 | CMP-001 | 15 | 68 | 386c5daa6b92… |
| E-02 | CMP-002 | 15 | 68 | f9cfbf2af6dc… |
| E-03 | CMP-003 | 15 | 68 | 7c6d4aac4f1f… |
| E-04 | CMP-004 | 15 | 68 | 86f553c73379… |
| E-05 | CMP-005 | 15 | 68 | 033a7d7e761b… |
| E-06 | CMP-006 | 15 | 68 | 16cc47fea45e… |
| E-07 | CMP-007 | 15 | 68 | 7e90ad25b2d7… |
| E-08 | CMP-008 | 15 | 68 | 173a9403e6f1… |
| E-09 | CMP-009 | 15 | 68 | b4a467cda719… |
| E-10 | CMP-010 | 15 | 68 | b9c0f8a3d645… |

Снимок и CLI совпадают: `expected.affected` каждой задачи = `[a["id"] for a in spine_model_impact["affected"] if a["id"] != entity]` (68 id, без усечения; порядок сохраняется как у CLI).

## Приложение: unified diff `archspine_bench.v39c7853f.json` → `archspine_bench.json`

```diff
--- docs/plans/archspine_bench.v39c7853f.json	2026-12-16 09:14:09.677090399 +0300
+++ docs/plans/archspine_bench.json	2026-12-16 09:15:49.725032541 +0300
@@ -10,9 +10,10 @@
    "F": 10,
    "G": 10
   },
-  "sha256": "c72190d79165e36e20d90ef624d874b6b0d5905fe7c1a3fb8f579fa382d80824",
+  "sha256": "282284b6cb74b03f12d374a8edd875367fffca190df9cd6508fa13a91881d35c",
   "repo": "/home/roman/jev-slm",
-  "cutoff": "сессии J до 2026-12-05; мутации и вопросы порождены 2026-12-13"
+  "cutoff": "сессии J до 2026-12-05; мутации и вопросы порождены 2026-12-13",
+  "version": "1.1.0"
  },
  "tasks": [
   {
@@ -820,7 +821,60 @@
      "CMP-009",
      "CMP-010",
      "INT-001",
-     "INT-002"
+     "INT-002",
+     "INT-003",
+     "INT-004",
+     "INT-005",
+     "INT-006",
+     "INT-007",
+     "NFR-001",
+     "NFR-002",
+     "NFR-003",
+     "NFR-004",
+     "NFR-005",
+     "NFR-006",
+     "NFR-007",
+     "NFR-008",
+     "NFR-009",
+     "NFR-010",
+     "NFR-011",
+     "NFR-012",
+     "NFR-013",
+     "NFR-014",
+     "NFR-015",
+     "NFR-016",
+     "NFR-017",
+     "NFR-018",
+     "AD-1",
+     "AD-10",
+     "AD-11",
+     "AD-12",
+     "AD-13",
+     "AD-14",
+     "AD-15",
+     "AD-16",
+     "AD-17",
+     "AD-19",
+     "AD-2",
+     "AD-3",
+     "AD-4",
+     "AD-5",
+     "AD-6",
+     "AD-7",
+     "AD-8",
+     "AD-9",
+     "ADR-001",
+     "ADR-002",
+     "ADR-003",
+     "ADR-004",
+     "ADR-005",
+     "ADR-006",
+     "ADR-007",
+     "ADR-008",
+     "ADR-009",
+     "ADR-010",
+     "ADR-012",
+     "ADR-013"
     ]
    },
    "checker": {
@@ -852,7 +906,60 @@
      "CMP-009",
      "CMP-010",
      "INT-001",
-     "INT-002"
+     "INT-002",
+     "INT-003",
+     "INT-004",
+     "INT-005",
+     "INT-006",
+     "INT-007",
+     "NFR-001",
+     "NFR-002",
+     "NFR-003",
+     "NFR-004",
+     "NFR-005",
+     "NFR-006",
+     "NFR-007",
+     "NFR-008",
+     "NFR-009",
+     "NFR-010",
+     "NFR-011",
+     "NFR-012",
+     "NFR-013",
+     "NFR-014",
+     "NFR-015",
+     "NFR-016",
+     "NFR-017",
+     "NFR-018",
+     "AD-1",
+     "AD-10",
+     "AD-11",
+     "AD-12",
+     "AD-13",
+     "AD-14",
+     "AD-15",
+     "AD-16",
+     "AD-17",
+     "AD-19",
+     "AD-2",
+     "AD-3",
+     "AD-4",
+     "AD-5",
+     "AD-6",
+     "AD-7",
+     "AD-8",
+     "AD-9",
+     "ADR-001",
+     "ADR-002",
+     "ADR-003",
+     "ADR-004",
+     "ADR-005",
+     "ADR-006",
+     "ADR-007",
+     "ADR-008",
+     "ADR-009",
+     "ADR-010",
+     "ADR-012",
+     "ADR-013"
     ]
    },
    "checker": {
@@ -884,7 +991,60 @@
      "CMP-009",
      "CMP-010",
      "INT-001",
-     "INT-002"
+     "INT-002",
+     "INT-003",
+     "INT-004",
+     "INT-005",
+     "INT-006",
+     "INT-007",
+     "NFR-001",
+     "NFR-002",
+     "NFR-003",
+     "NFR-004",
+     "NFR-005",
+     "NFR-006",
+     "NFR-007",
+     "NFR-008",
+     "NFR-009",
+     "NFR-010",
+     "NFR-011",
+     "NFR-012",
+     "NFR-013",
+     "NFR-014",
+     "NFR-015",
+     "NFR-016",
+     "NFR-017",
+     "NFR-018",
+     "AD-1",
+     "AD-10",
+     "AD-11",
+     "AD-12",
+     "AD-13",
+     "AD-14",
+     "AD-15",
+     "AD-16",
+     "AD-17",
+     "AD-19",
+     "AD-2",
+     "AD-3",
+     "AD-4",
+     "AD-5",
+     "AD-6",
+     "AD-7",
+     "AD-8",
+     "AD-9",
+     "ADR-001",
+     "ADR-002",
+     "ADR-003",
+     "ADR-004",
+     "ADR-005",
+     "ADR-006",
+     "ADR-007",
+     "ADR-008",
+     "ADR-009",
+     "ADR-010",
+     "ADR-012",
+     "ADR-013"
     ]
    },
    "checker": {
@@ -916,7 +1076,60 @@
      "CMP-009",
      "CMP-010",
      "INT-001",
-     "INT-002"
+     "INT-002",
+     "INT-003",
+     "INT-004",
+     "INT-005",
+     "INT-006",
+     "INT-007",
+     "NFR-001",
+     "NFR-002",
+     "NFR-003",
+     "NFR-004",
+     "NFR-005",
+     "NFR-006",
+     "NFR-007",
+     "NFR-008",
+     "NFR-009",
+     "NFR-010",
+     "NFR-011",
+     "NFR-012",
+     "NFR-013",
+     "NFR-014",
+     "NFR-015",
+     "NFR-016",
+     "NFR-017",
+     "NFR-018",
+     "AD-1",
+     "AD-10",
+     "AD-11",
+     "AD-12",
+     "AD-13",
+     "AD-14",
+     "AD-15",
+     "AD-16",
+     "AD-17",
+     "AD-19",
+     "AD-2",
+     "AD-3",
+     "AD-4",
+     "AD-5",
+     "AD-6",
+     "AD-7",
+     "AD-8",
+     "AD-9",
+     "ADR-001",
+     "ADR-002",
+     "ADR-003",
+     "ADR-004",
+     "ADR-005",
+     "ADR-006",
+     "ADR-007",
+     "ADR-008",
+     "ADR-009",
+     "ADR-010",
+     "ADR-012",
+     "ADR-013"
     ]
    },
    "checker": {
@@ -948,7 +1161,60 @@
      "CMP-009",
      "CMP-010",
      "INT-001",
-     "INT-002"
+     "INT-002",
+     "INT-003",
+     "INT-004",
+     "INT-005",
+     "INT-006",
+     "INT-007",
+     "NFR-001",
+     "NFR-002",
+     "NFR-003",
+     "NFR-004",
+     "NFR-005",
+     "NFR-006",
+     "NFR-007",
+     "NFR-008",
+     "NFR-009",
+     "NFR-010",
+     "NFR-011",
+     "NFR-012",
+     "NFR-013",
+     "NFR-014",
+     "NFR-015",
+     "NFR-016",
+     "NFR-017",
+     "NFR-018",
+     "AD-1",
+     "AD-10",
+     "AD-11",
+     "AD-12",
+     "AD-13",
+     "AD-14",
+     "AD-15",
+     "AD-16",
+     "AD-17",
+     "AD-19",
+     "AD-2",
+     "AD-3",
+     "AD-4",
+     "AD-5",
+     "AD-6",
+     "AD-7",
+     "AD-8",
+     "AD-9",
+     "ADR-001",
+     "ADR-002",
+     "ADR-003",
+     "ADR-004",
+     "ADR-005",
+     "ADR-006",
+     "ADR-007",
+     "ADR-008",
+     "ADR-009",
+     "ADR-010",
+     "ADR-012",
+     "ADR-013"
     ]
    },
    "checker": {
@@ -980,7 +1246,60 @@
      "CMP-009",
      "CMP-010",
      "INT-001",
-     "INT-002"
+     "INT-002",
+     "INT-003",
+     "INT-004",
+     "INT-005",
+     "INT-006",
+     "INT-007",
+     "NFR-001",
+     "NFR-002",
+     "NFR-003",
+     "NFR-004",
+     "NFR-005",
+     "NFR-006",
+     "NFR-007",
+     "NFR-008",
+     "NFR-009",
+     "NFR-010",
+     "NFR-011",
+     "NFR-012",
+     "NFR-013",
+     "NFR-014",
+     "NFR-015",
+     "NFR-016",
+     "NFR-017",
+     "NFR-018",
+     "AD-1",
+     "AD-10",
+     "AD-11",
+     "AD-12",
+     "AD-13",
+     "AD-14",
+     "AD-15",
+     "AD-16",
+     "AD-17",
+     "AD-19",
+     "AD-2",
+     "AD-3",
+     "AD-4",
+     "AD-5",
+     "AD-6",
+     "AD-7",
+     "AD-8",
+     "AD-9",
+     "ADR-001",
+     "ADR-002",
+     "ADR-003",
+     "ADR-004",
+     "ADR-005",
+     "ADR-006",
+     "ADR-007",
+     "ADR-008",
+     "ADR-009",
+     "ADR-010",
+     "ADR-012",
+     "ADR-013"
     ]
    },
    "checker": {
@@ -1012,7 +1331,60 @@
      "CMP-009",
      "CMP-010",
      "INT-001",
-     "INT-002"
+     "INT-002",
+     "INT-003",
+     "INT-004",
+     "INT-005",
+     "INT-006",
+     "INT-007",
+     "NFR-001",
+     "NFR-002",
+     "NFR-003",
+     "NFR-004",
+     "NFR-005",
+     "NFR-006",
+     "NFR-007",
+     "NFR-008",
+     "NFR-009",
+     "NFR-010",
+     "NFR-011",
+     "NFR-012",
+     "NFR-013",
+     "NFR-014",
+     "NFR-015",
+     "NFR-016",
+     "NFR-017",
+     "NFR-018",
+     "AD-1",
+     "AD-10",
+     "AD-11",
+     "AD-12",
+     "AD-13",
+     "AD-14",
+     "AD-15",
+     "AD-16",
+     "AD-17",
+     "AD-19",
+     "AD-2",
+     "AD-3",
+     "AD-4",
+     "AD-5",
+     "AD-6",
+     "AD-7",
+     "AD-8",
+     "AD-9",
+     "ADR-001",
+     "ADR-002",
+     "ADR-003",
+     "ADR-004",
+     "ADR-005",
+     "ADR-006",
+     "ADR-007",
+     "ADR-008",
+     "ADR-009",
+     "ADR-010",
+     "ADR-012",
+     "ADR-013"
     ]
    },
    "checker": {
@@ -1044,7 +1416,60 @@
      "CMP-009",
      "CMP-010",
      "INT-001",
-     "INT-002"
+     "INT-002",
+     "INT-003",
+     "INT-004",
+     "INT-005",
+     "INT-006",
+     "INT-007",
+     "NFR-001",
+     "NFR-002",
+     "NFR-003",
+     "NFR-004",
+     "NFR-005",
+     "NFR-006",
+     "NFR-007",
+     "NFR-008",
+     "NFR-009",
+     "NFR-010",
+     "NFR-011",
+     "NFR-012",
+     "NFR-013",
+     "NFR-014",
+     "NFR-015",
+     "NFR-016",
+     "NFR-017",
+     "NFR-018",
+     "AD-1",
+     "AD-10",
+     "AD-11",
+     "AD-12",
+     "AD-13",
+     "AD-14",
+     "AD-15",
+     "AD-16",
+     "AD-17",
+     "AD-19",
+     "AD-2",
+     "AD-3",
+     "AD-4",
+     "AD-5",
+     "AD-6",
+     "AD-7",
+     "AD-8",
+     "AD-9",
+     "ADR-001",
+     "ADR-002",
+     "ADR-003",
+     "ADR-004",
+     "ADR-005",
+     "ADR-006",
+     "ADR-007",
+     "ADR-008",
+     "ADR-009",
+     "ADR-010",
+     "ADR-012",
+     "ADR-013"
     ]
    },
    "checker": {
@@ -1076,7 +1501,60 @@
      "CMP-008",
      "CMP-010",
      "INT-001",
-     "INT-002"
+     "INT-002",
+     "INT-003",
+     "INT-004",
+     "INT-005",
+     "INT-006",
+     "INT-007",
+     "NFR-001",
+     "NFR-002",
+     "NFR-003",
+     "NFR-004",
+     "NFR-005",
+     "NFR-006",
+     "NFR-007",
+     "NFR-008",
+     "NFR-009",
+     "NFR-010",
+     "NFR-011",
+     "NFR-012",
+     "NFR-013",
+     "NFR-014",
+     "NFR-015",
+     "NFR-016",
+     "NFR-017",
+     "NFR-018",
+     "AD-1",
+     "AD-10",
+     "AD-11",
+     "AD-12",
+     "AD-13",
+     "AD-14",
+     "AD-15",
+     "AD-16",
+     "AD-17",
+     "AD-19",
+     "AD-2",
+     "AD-3",
+     "AD-4",
+     "AD-5",
+     "AD-6",
+     "AD-7",
+     "AD-8",
+     "AD-9",
+     "ADR-001",
+     "ADR-002",
+     "ADR-003",
+     "ADR-004",
+     "ADR-005",
+     "ADR-006",
+     "ADR-007",
+     "ADR-008",
+     "ADR-009",
+     "ADR-010",
+     "ADR-012",
+     "ADR-013"
     ]
    },
    "checker": {
@@ -1108,7 +1586,60 @@
      "CMP-008",
      "CMP-009",
      "INT-001",
-     "INT-002"
+     "INT-002",
+     "INT-003",
+     "INT-004",
+     "INT-005",
+     "INT-006",
+     "INT-007",
+     "NFR-001",
+     "NFR-002",
+     "NFR-003",
+     "NFR-004",
+     "NFR-005",
+     "NFR-006",
+     "NFR-007",
+     "NFR-008",
+     "NFR-009",
+     "NFR-010",
+     "NFR-011",
+     "NFR-012",
+     "NFR-013",
+     "NFR-014",
+     "NFR-015",
+     "NFR-016",
+     "NFR-017",
+     "NFR-018",
+     "AD-1",
+     "AD-10",
+     "AD-11",
+     "AD-12",
+     "AD-13",
+     "AD-14",
+     "AD-15",
+     "AD-16",
+     "AD-17",
+     "AD-19",
+     "AD-2",
+     "AD-3",
+     "AD-4",
+     "AD-5",
+     "AD-6",
+     "AD-7",
+     "AD-8",
+     "AD-9",
+     "ADR-001",
+     "ADR-002",
+     "ADR-003",
+     "ADR-004",
+     "ADR-005",
+     "ADR-006",
+     "ADR-007",
+     "ADR-008",
+     "ADR-009",
+     "ADR-010",
+     "ADR-012",
+     "ADR-013"
     ]
    },
    "checker": {
```
