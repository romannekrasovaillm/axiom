# W4-1 — оракул R5: `tools/r5_oracle.py` по контракту §1 (01.12.2026)

- **Линия:** W4-1 (offer-1), профиль `r5-oracle`, работа только в своём worktree.
- **Основание:** `.arch/swarm/MISSION-2026-12-01-r5.md` §1 (контракт
  `axiom/r5-oracle/v1`) и §4 (DoD линии W4-1); `.arch-handoff/AGENTS.md`.
- **База приёмки:** `d8a40ec68704db77ef443ebee54bd82f6041c35a` (из `.arch-handoff/TASK.md`).
- **Границы записи:** `tools/**`, `docs/reviews/**`, `evidence/facts/**`.
  `tools/eval_roles.py`, `tools/build_role_sft.py`, `docs/specs/**`,
  `CONSTRAINTS.yaml`, `ARCHITECTURE-SPINE.md`, `docs/adr/**`, `model/**` не тронуты.
  GPU, сеть и модель не использовались (AD-7).

## 1. Что сделано

| Файл | Изменение |
|---|---|
| `tools/r5_oracle.py` | **новый**: stdlib-модуль по контракту §1 — `SCHEMA`, `ID_PREFIXES`, `key_ids`, `facts`, `coverage`, `facts_coverage`, `invented`, `length_budget`, `verdict`, `selftest`; CLI `--source/--summary/--json` и `--selftest` |
| `tools/tests/test_r5_oracle.py` | **новый**: 59 тестов контракта (API, ID, факты, покрытия, выдумки, бюджет, вердикт, selftest, CLI, stdlib-only, независимость от cwd); pytest-совместимы, исполняются и stdlib-раннером `python3 tools/tests/test_r5_oracle.py` |
| `docs/reviews/W4-R5-ORACLE.ru.md` | этот отчёт |

Имена и поля публичного API — ровно §1, без расширения и сокращения. Пороги
§3 (0.90 / 0.80 / 0 выдумок) зашиты константами; формула бюджета §1 п.5
воспроизведена буквально.

## 2. Контракт: объявленные решения

Контракт оставлял открытые места; они закрыты детерминированно и объявлены на
доске роя (ответ на `q-1`, announce про запинненный реестр, находка
`finding-10`). Ниже — машинная формулировка.

1. **ID.** Шаблон `(ADR|NFR|CMP|CL|C|AD|S)-<1–4 ASCII-цифры>`; соседние
   символы не могут быть буквами/цифрами (Unicode-класс `[^\W_]`). Точное
   написание: `C-1` и `C-001` разные, `AD-016` и `AD-16` разные. Кириллическая
   `С-013` (U+0421), fullwidth `C-０１３` и `C-0١٣` — не ID.
2. **Факты.** «Число в одной строке с ID» = **ближайшее к ID число в этой же
   строке** (расстояние между промежутками токенов). При равном расстоянии
   побеждает число справа от ID, затем более раннее в строке. Для каждой
   встречи ID — одно число; пары через границу строк не строятся; цифры внутри
   ID (`013` в `C-013`) значением не считаются. Значение нормализуется по §1
   п.3 (пробелы-разделители убрать, `,`→`.`, `−`→`-`); `%` сохраняется.
   Одинаковые пары `(ID, значение)` схлопываются.
3. **`facts_coverage` при пустом знаменателе.** Если у источника нет ни одной
   пары, покрытие фактов = `1.0` (терять нечего; `invented_facts` остаётся
   нулевой толерантности). Это объявленный выбор вместо деления 0/0.
4. **`not_applicable`.** При `source_ids = 0`: `id_coverage = None`,
   `passed = False`, в `reasons` есть токен `not_applicable`. Токены причин
   фиксированы и упорядочены: `not_applicable`, `id_coverage`,
   `facts_coverage`, `invented_ids`, `invented_facts`, `length`; `reasons`
   перечисляет все нарушения, не первое.
5. **Разрез foreign/unknown.** `invented_ids = summary_ids − source_ids` не
   зависит от окружения. Разрез идёт по **запинненному снимку**
   `_REPOSITORY_ID_SPACE` (константа модуля, не сканирование cwd/дерева):
   260 ID, снято 01.12.2026 с канонического корпуса `CONSTRAINTS.yaml`,
   `ARCHITECTURE-SPINE.md`, `docs/adr`, `docs/specs`, `docs/research`, `model`.
   `verdict.passed` от разреза не зависит (AD-11, AD-4). Обновление снимка —
   решение архитектора вместе со спекой/ADR роли.
6. **Единицы бюджета.** `length` и `budget` — символы Python (`len`), формула
   `max(400, min(1200, round(0.3 * len(source))))`; в схеме фиксируется
   `budget_unit: chars`.
7. **Selftest.** 12 мутантов: шесть обязательных §1 п.7 (а)–(е), бюджет,
   точное написание ID, дубли, нормализация значения, юникод-двойники,
   инверсия атрибуции через строки. Это закрывает и «минимум 6» §1 п.7, и
   «8 обязательны» §4.

## 3. Мутанты selftest

Команда и код возврата — §4, строка 1. Все 12 исходов совпали с ручной меткой:

| # | Имя | Ожидалось | Получено |
|---|---|---|---|
| 1 | `honest_summary_pass` | `pass` | `pass` |
| 2 | `invented_id_fails` | `fail:invented_ids` | `fail:invented_ids` |
| 3 | `missing_id_below_coverage_fails` | `fail:id_coverage` | `fail:id_coverage` |
| 4 | `dump_all_ids_without_numbers_fails_facts_coverage` | `fail:facts_coverage` | `fail:facts_coverage` |
| 5 | `invented_number_fails` | `fail:invented_facts` | `fail:invented_facts` |
| 6 | `source_without_ids_is_not_applicable` | `not_applicable` | `not_applicable` |
| 7 | `over_budget_fails_length` | `fail:length` | `fail:length` |
| 8 | `exact_spelling_is_not_normalized` | `fail:id_coverage,facts_coverage,invented_ids,invented_facts` | то же |
| 9 | `duplicate_ids_are_counted_once` | `pass` | `pass` |
| 10 | `fact_value_normalization_matches` | `pass` | `pass` |
| 11 | `unicode_lookalikes_are_not_ids` | `pass` | `pass` |
| 12 | `cross_line_attribution_inversion_fails` | `fail:facts_coverage,invented_facts` | то же |

## 4. Прогоны: команда → код возврата → числа

| # | Команда | Код | Что доказано |
|---|---|---|---|
| 1 | `python3 tools/r5_oracle.py --selftest` | 0 | `cases=12`, `passed=true`; sha256 вывода `b0b5a9bc699ba023335f384823fd7d6d8b30c22f8afb500fe0345544b955e698` (две команды подряд — `cmp -s` код 0, sha256 совпал) |
| 2 | `python3 tools/tests/test_r5_oracle.py` (stdlib-раннер) | 0 | `59/59 passed, 0 failed` |
| 3 | `python3 -m pytest tools/tests/test_r5_oracle.py -q` | 1 | в песочнице pytest отсутствует: `No module named pytest`; это не провал тестов, модуль pytest-совместим (все тесты — обычные `test_*`, без фикстур) |
| 4 | `python3 -m py_compile tools/r5_oracle.py tools/tests/test_r5_oracle.py` | 0 | синтаксис обоих файлов |
| 5 | `sha256sum tools/r5_oracle.py tools/tests/test_r5_oracle.py` | 0 | код `29d1361786fde50b38570d1e1a99aac8bf33163f53a0ce55075bb7a105b4e88e`, тесты `0c75f973d5c4c15c1acd002c47bca58a0de49a5c3627136ded6fff07cd3a1d73` |
| 6 | `python3 - <<'PY' … _repository_id_space() … PY` | 0 | `total 260`; ADR 91, C 73, CL 23, AD 19, NFR 6, CMP 6, S 42 |
| 7 | `python3 - <<'PY' … fresh scan canonical roots … PY` | 0 | `fresh_scan 260`, `equal_to_pinned true` — снимок совпадает с текущим каноническим корпусом |

Детерминизм selftest (к строке 1):

```bash
python3 tools/r5_oracle.py --selftest > /tmp/s1.json
python3 tools/r5_oracle.py --selftest > /tmp/s2.json
cmp -s /tmp/s1.json /tmp/s2.json        # код 0
sha256sum /tmp/s1.json /tmp/s2.json     # обе суммы b0b5a9bc…
```

Полные команды строк 6–7:

```bash
python3 - <<'PY'
import sys
sys.path.insert(0, "tools")
import r5_oracle as o
space = o._repository_id_space()
print("total", len(space))
for prefix in o.ID_PREFIXES:
    print(prefix, sum(1 for i in space if i.rsplit("-", 1)[0] == prefix))
PY
# код 0: total 260; ADR 91, C 73, CL 23, AD 19, NFR 6, CMP 6, S 42
```

```bash
python3 - <<'PY'
import sys
from pathlib import Path
sys.path.insert(0, "tools")
import r5_oracle as o
roots = ("CONSTRAINTS.yaml", "ARCHITECTURE-SPINE.md", "docs/adr",
         "docs/specs", "docs/research", "model")
suffixes = {".md", ".yaml", ".yml", ".json"}
ids = set()
for rel in roots:
    path = Path(rel)
    if path.is_file():
        files = [path]
    elif path.is_dir():
        files = sorted(c for c in path.rglob("*")
                       if c.is_file() and c.suffix.lower() in suffixes)
    else:
        files = []
    for file in files:
        ids.update(o.key_ids(file.read_text(encoding="utf-8", errors="replace")))
print("fresh_scan", len(ids), "equal_to_pinned", ids == set(o._repository_id_space()))
PY
# код 0: fresh_scan 260 equal_to_pinned True
```

CLI-смоук на фикстурах (временный каталог вне репозитория):

```bash
tmp=$(mktemp -d)
printf 'C-001: 24\nC-002: 31\n' > "$tmp/source.md"
printf 'C-001: 24\nC-002: 31\n' > "$tmp/summary-pass.md"
printf 'C-001: 24\n'            > "$tmp/summary-fail.md"
python3 tools/r5_oracle.py --source "$tmp/source.md" --summary "$tmp/summary-pass.md" --json
python3 tools/r5_oracle.py --source "$tmp/source.md" --summary "$tmp/summary-fail.md" --json
python3 tools/r5_oracle.py --source "$tmp/nope.md" --summary "$tmp/nope2.md" --json
```

| Случай | Код | Числа из JSON |
|---|---|---|
| PASS-фикстура | 0 | `passed=true`, `id_coverage=1.0`, `facts_coverage=1.0`, `length=20`, `budget=400` |
| FAIL-фикстура | 1 | `passed=false`, `reasons=["id_coverage","facts_coverage"]`, `id_coverage=0.5`, `facts_coverage=0.5`, `length=10`, `budget=400` |
| Нет файла | 2 | stderr `ошибка входа: … No such file or directory` |

Приёмка репозитория:

```bash
spine control check . --baseline .arch-handoff/accept-baseline.json --json \
  --base d8a40ec68704db77ef443ebee54bd82f6041c35a   # код 1
```

Числа из JSON: 73 находки (error 3, warn 70), правил 70, долг baseline 5
(закрыто 2). **Ни одна находка не адресована** `tools/r5_oracle.py` или
`tools/tests/test_r5_oracle.py`:

```bash
python3 - <<'PY'
import json
d = json.load(open("/tmp/spine-check.json"))
print("r5_issues", sum(1 for i in d["issues"]
      if "r5_oracle" in json.dumps(i) or "W4-R5" in json.dumps(i)))
PY
# код 0, r5_issues 0
```

Все три error — среда без git, воспроизводится без наших файлов:

```bash
python3 tools/check_referenced_paths.py --changed-since origin/main --quiet   # код 1, C-064: git недоступен
python3 tools/check_merge_discipline.py --repo . --range 8fca29a3..HEAD --quiet  # код 1, C-069: git log недоступен
```

Третья error — ratchet-следствие падения C-064 на `.arch-handoff/accept-baseline.json`
(«стало 1, было 0»), а не новая находка в коде. На стенде с git команду нужно
повторить.

Гигиена новых артефактов (C-007: слово-заглушка; C-054: домашний абсолют):

```bash
python3 - <<'PY'
import re
from pathlib import Path
bad = re.compile(r"\b" + "TO" + "DO" + r"\b|\b" + "TB" + "D" + r"\b|\b" + "FIX" + "ME" + r"\b|/" + "home" + "/")
files = [Path("tools/r5_oracle.py"), Path("tools/tests/test_r5_oracle.py"),
         Path("docs/reviews/W4-R5-ORACLE.ru.md")]
print("hits", sum(len(bad.findall(p.read_text(encoding="utf-8"))) for p in files))
PY
# код 0, hits 0
```

## 5. Границы применимости и находки

| id | Суть | Где |
|---|---|---|
| W4-ORACLE-F1 | §1 п.7 требует минимум 6 мутантов, §4 — 8 обязательных; реализовано 12, оба требования выполнены, источник надо согласовать | Board `finding-10`; миссия строки 46 и 66 |
| W4-ORACLE-F2 | Привязка числа к ID была неоднозначна (декартово/первое/ближайшее); объявлено «ближайшее в строке» с tie-break вправо; W4-3 подстраивает M-06/M-07/M-15 | Board `answer q-1`; §2 п.2 |
| W4-ORACLE-F3 | `not_applicable` не был выразим полями §1; зафиксировано `id_coverage=None`, `passed=False`, токен `not_applicable`, точные токены причин | Board `answer q-1`, `finding-3` |
| W4-ORACLE-F4 | `facts_coverage` при `source_facts=[]` не определён; объявлено `1.0` с обоснованием; W4-4 при желании считает `n_no_facts` отдельно | Board `answer q-1`, `finding-4` |
| W4-ORACLE-F5 | ID-пространство репозитория не входило в сигнатуры; разрез `foreign/unknown` — запинненная константа (260 ID), `passed` от неё не зависит; обновление снимка — решение архитектора | Board `announce`; §2 п.5 |
| W4-ORACLE-F6 | Полярность утверждения не проверяется: «не менее» ↔ «не более» даёт тот же PASS. Это лексическое покрытие, не смысловая верность | §1 не содержит признака полярности; Board `finding-5` |
| W4-ORACLE-F7 | ID внутри URL и HTML-комментария считается присутствующим: `<!-- C-001: 24 -->` проходит, URL-шум в источнике снижает покрытие. Контекстной политики §1 не задаёт; менять семантику без архитектора нельзя | Board `finding-6` |
| W4-ORACLE-F8 | Бюджет в символах, а §2 говорит о токенах: `budget_unit: chars`; W4-2/W4-4 обязаны использовать ту же единицу | Board `finding-7`; §2 п.6 |

## 6. Что не доказано

- **pytest** по `tools/tests/test_r5_oracle.py` в песочнице не запускался:
  модуля нет (код 1, §4 строка 3). Под stdlib-раннером 59/59 (код 0); на стенде
  нужен `python3 -m pytest tools/tests/test_r5_oracle.py -q`.
- **Приёмка** `spine control check …` в песочнице даёт код 1 из-за отсутствия
  git (три error среда, §4), а не из-за новых находок; нужен повтор на стенде.
- **Числа роли R5** (покрытие/факты/SE на n ≥ 100) — линия W4-4; здесь оракул,
  не замер.
- **Смысловая верность** выжимки: полярность и контексты URL/комментариев не
  проверяются (F6, F7); приёмка вправе заявлять лексическое покрытие ID/фактов,
  но не истинность утверждений.
- **Снимок ID-пространства** — 260 ID на 01.12.2026; при изменении
  канонического корпуса снимок обновляет архитектор (F5).

## 7. Доска роя

- `answer q-1` (r5-oracle): машинный контракт — `not_applicable`, токены
  причин, правило привязки числа, ID-пространство.
- `announce` (r5-oracle): разрез foreign/unknown переведён на запинненную
  константу `_REPOSITORY_ID_SPACE`.
- `finding-10` (r5-oracle): противоречие «6 мутантов §1 п.7 против 8
  обязательных §4»; закрыто реализацией 12 мутантов, источник требует правки.

## 8. Коммит

Git из песочницы экземпляра недоступен (профиль: коммит делает контур).
Текст коммита для контура:

```
W4-1 (offer-1): оракул R5 axiom/r5-oracle/v1 — tools/r5_oracle.py, тесты, отчёт

- покрытие ID/фактов, invented_ids/invented_facts, бюджет длины, selftest 12 мутантов
- привязка числа к ID: ближайшее в строке; not_applicable: id_coverage=None, passed=False
- запинненный снимок ID-пространства репозитория (260 ID); вердикт не зависит от окружения
- тесты tools/tests/test_r5_oracle.py (59); отчёт docs/reviews/W4-R5-ORACLE.ru.md
```
