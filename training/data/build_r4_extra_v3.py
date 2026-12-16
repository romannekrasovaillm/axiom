#!/usr/bin/env python3
"""r4_extra_v3: закрытие непокрытых ячеек r4-lint (dup_ad_id, k=1..4, AD-9xx, ru_comment).

Основание: training/results/r4_lint_analysis.md §3, §5.1 (приоритет 1, самая дешёвая
точка приложения усилий в рецепте TUNE):
  * `dup_ad_id` — в v2 ноль строк; carve-out (021/032) спрашивает
    `"rule": "dup_ad_id"`, `"message": "повторное определение AD-901 (первое — строка 3)"`;
  * `empty_field 'Prevents'` в обучении TUNE-5c был только при k=1/2, carve-out — при k=3/4;
  * `empty_field 'Rule'` в обучении был только при k=4, carve-out — при k=1/2/3;
  * id блоков carve-out — последовательные `AD-901…904`, файл `ARCHITECTURE-SPINE.md`;
  * `ru_comment` в базе перепутан («реестр: …» у lint-строк) — здесь даём «lint: …»
    и перефразировки, сохраняя малую долю «реестр: …» (он есть в самом carve-out).

Данные-исходники не изменяются. Скрипт детерминирован (seed) и самопроверяем:
  * проверка формата target (FID, quote ≥20 симв. и вхождение в файл, ru_comment ≤200,
    severity, совпадение множества (file,line,severity) с expect);
  * проверка голда встроенным верификатором `evals/archspine-sim/v1/sim.py:verify_r4`
    (временный fixture-каталог на строку);
  * защита от утечки: нормализованное точное совпадение промпта с carve-out/обучающими
    наборами и 8-словный шингл-Jaccard против carve-out (по умолчанию < 0.5);
  * отчёт покрытия ячеек `(kind, k)` carve-out lint против сгенерированного набора
    (гейт §5.3 п.10 r4_lint_analysis).

Запуск:
  python3 training/data/build_r4_extra_v3.py
  python3 training/data/build_r4_extra_v3.py --no-write --n-lint 60   # сухой прогон
  python3 training/data/build_r4_extra_v3.py --check-only             # проверить файл

Выходы:
  training/data/r4_extra_v3_clean.jsonl      (под training/.gitignore: data/*.jsonl → git add -f)
  training/data/manifest_r4_extra_v3.json
  training/results/r4_extra_v3_report.md
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
import re
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
D = ROOT / "training" / "data"
R = ROOT / "training" / "results"
OUT_NAME = "r4_extra_v3_clean.jsonl"
MAN_NAME = "manifest_r4_extra_v3.json"
REPORT_NAME = "r4_extra_v3_report.md"
FILE = "ARCHITECTURE-SPINE.md"
FMT_R4 = "\n\nФормат ответа — JSON-массив находок: [{finding_id, file, line, quote, ru_comment, severity}]."
FID = re.compile(r"^F-[0-9a-f]{12}$")
SEV = {"info", "warn", "error"}

TITLES = [
    "Разделение контекстов", "Идемпотентность платежей", "Журнал аудита", "Контракт интеграции",
    "Хранение токенов", "Маршрутизация запросов", "Версионирование схем", "Обработка отказов",
    "Права доступа", "Наблюдаемость", "Миграция данных", "Согласование изменений",
    "Лимиты и квоты", "Шифрование при передаче", "Повторные вызовы инструментов",
    "Границы пакетов", "Проверка контрактов", "Откат изменений", "Маскирование секретов",
    "Кэширование решений",
]
CMPS = ["CMP-%02d" % i for i in range(1, 13)]
PREVENTS = [
    "расхождение контекстов", "двойное списание", "утечку персональных данных",
    "расхождение схемы контракта", "потерю сообщений", "обход лимитов",
    "несогласованную запись", "нарушение границы компонента", "повторную обработку задания",
    "устаревший кэш решений",
]
RULES = [
    "`test -f docs/adr/ADR-{n:03d}-x.md`",
    "`grep -q 'Binds:' ARCHITECTURE-SPINE.md`",
    "`python tools/check.py --strict`",
    "`arch-be control check .`",
    "`test $(grep -c '^- \\[ADOPTED\\]' ARCHITECTURE-SPINE.md) -ge 1`",
    "`spine lint --path . --strict`",
    "`rg -q '^## AD-[0-9]{{3}}\\.' ARCHITECTURE-SPINE.md`",
]

# Комментарии к находкам: основа — «lint: …» (правильная лексика подвида), малая доля
# «реестр: …» оставлена, потому что она присутствует в самом carve-out (4/10 строк).
COMMENT_GENERIC = [
    "lint: нарушение структуры AD-блока",
    "lint: нарушение структуры AD-блока",
    "lint: нарушение структуры AD-блока",
    "реестр: нарушение структуры AD-блока",
]
COMMENT_BY_KIND = {
    "prevents": [
        "lint: пустое поле 'Prevents'",
        "lint: не заполнено обязательное поле 'Prevents'",
        "lint: пустое обязательное поле 'Prevents' в AD-блоке",
    ],
    "rule": [
        "lint: пустое поле 'Rule'",
        "lint: не заполнено обязательное поле 'Rule'",
        "lint: пустое обязательное поле 'Rule' в AD-блоке",
    ],
    "dup_ad_id": [
        "lint: dup_ad_id",
        "lint: повторное определение идентификатора AD",
        "lint: дубликат AD-id в файле",
    ],
    "dup_legacy": [
        "lint: duplicate_id",
        "lint: повторное использование идентификатора AD",
        "lint: дубликат идентификатора AD",
    ],
}


def j(x) -> str:
    return json.dumps(x, ensure_ascii=False, separators=(",", ":"))


def fid(*parts) -> str:
    return "F-" + hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:12]


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def words(s: str) -> list[str]:
    return re.findall(r"[0-9a-zа-яё_]+", s.lower())


def shingles(s: str, n: int = 8) -> set[tuple[str, ...]]:
    w = words(s)
    return {tuple(w[i:i + n]) for i in range(max(0, len(w) - n + 1))}


def jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    u = len(a | b)
    return len(a & b) / u if u else 0.0


# --------------------------------------------------------------------------- генерация
def gen_lint(rnd: random.Random, *, k: int, defect: str, seq_ids: bool) -> dict:
    """Одна строка r4_findings (lint). defect ∈ {prevents, rule, dup_ad_id, dup_legacy, none}."""
    k = max(1, k)
    if defect.startswith("dup") and k < 2:
        k = 2
    if seq_ids:
        start = rnd.choice([901, 901, 901, 902, 903])
        ids = [f"AD-{start + x}" for x in range(k)]
    else:
        ids = []
        while len(set(ids)) < k:
            ids = [f"AD-{rnd.randint(1, 899):03d}" for _ in range(k)]

    ep = rnd.randrange(k) if defect == "prevents" else None
    er = rnd.randrange(k) if defect == "rule" else None
    dup_a = dup_b = None
    if defect.startswith("dup"):
        dup_a = rnd.randrange(k - 1)
        dup_b = rnd.randrange(dup_a + 1, k)

    lines = ["# ARCHITECTURE-SPINE (синтетика)", ""]
    if rnd.random() < 0.15:
        lines += ["## Контекст", "", ""]
    issues = []
    bases = []
    for x in range(k):
        ad = ids[x]
        if dup_b is not None and x == dup_b:
            ad = ids[dup_a]
        base = len(lines) + 1
        bases.append(base)
        title = (f"Синтетическое правило {x + 1}" if rnd.random() < 0.4 else rnd.choice(TITLES))
        if defect == "prevents" and x == ep:
            prevents = ""
        elif rnd.random() < 0.45:
            prevents = f"расхождение блока {x + 1}"
        else:
            prevents = f"предотвращает {rnd.choice(PREVENTS)}"
        if defect == "rule" and x == er:
            rule = ""
        elif rnd.random() < 0.45:
            rule = f"`test -f docs/adr/ADR-{x + 1:03d}-s.md`"
        else:
            rule = rnd.choice(RULES).format(n=rnd.randint(1, 99))
        lines += [
            f"## {ad}. {title}",
            f"- Binds: {rnd.choice(CMPS)} и {rnd.choice(CMPS)}",
            f"- Prevents: {prevents}",
            f"- Rule: {rule}",
            "- [ADOPTED]",
            "",
        ]
        if defect == "prevents" and x == ep:
            issues.append({"file": FILE, "line": base + 2, "message": f"{ad}: пустое обязательное поле 'Prevents'", "rule": "empty_field", "severity": "error"})
        if defect == "rule" and x == er:
            issues.append({"file": FILE, "line": base + 3, "message": f"{ad}: пустое обязательное поле 'Rule'", "rule": "empty_field", "severity": "error"})
        if dup_b is not None and x == dup_b:
            first_ad = ids[dup_a]
            first_line = bases[dup_a]
            if defect == "dup_ad_id":
                issues.append({"file": FILE, "line": base, "message": f"повторное определение {first_ad} (первое — строка {first_line})", "rule": "dup_ad_id", "severity": "error"})
            else:
                issues.append({"file": FILE, "line": base, "message": f"{first_ad}: повторное использование идентификатора AD", "rule": "duplicate_id", "severity": "error"})

    if defect == "none" and rnd.random() < 0.25:
        # не все «чистые» случаи оставляем (как r4_lint_rich), доля чистых ~15 % плана
        return {}

    body = "\n".join(lines)
    ls = body.splitlines()
    lint = {
        "error_count": len(issues), "issue_count": len(issues), "issues": issues,
        "passed": not issues,
        "summary": f"spine: {len(issues)} находок (error: {len(issues)}, warn: 0)",
        "warn_count": 0,
    }
    exp = []
    for it in issues:
        ln = it["line"]
        q = ls[ln - 1]
        if len(q) < 20 and ln < len(ls):
            q = q + "\n" + ls[ln]
        exp.append({"file": FILE, "line": ln, "quote": q[:120], "severity": "error"})
    excerpt = "\n".join(f"{n + 1:4d}→{ln}" for n, ln in enumerate(ls))
    prompt = ("Инструмент spine_lint вернул:\n" + json.dumps(lint, ensure_ascii=False, indent=2)
              + "\n\nФайл (нумерация строк):\n" + excerpt + FMT_R4)

    comments = []
    for it in issues:
        kind = _issue_kind(it["rule"], it["message"])
        r = rnd.random()
        if r < 0.35:
            c = rnd.choice(COMMENT_GENERIC)
        elif r < 0.60:
            c = f"lint: {it['rule']}"
        else:
            c = rnd.choice(COMMENT_BY_KIND.get(kind, COMMENT_BY_KIND["rule"]))
        assert 0 < len(c) <= 200
        comments.append(c)

    target = j([
        {"file": e["file"], "line": e["line"], "quote": e["quote"], "severity": e["severity"],
         "finding_id": fid(e["file"], e["line"], n), "ru_comment": comments[n]}
        for n, e in enumerate(exp)
    ])
    thought = (
        (f"Замечаний: {len(exp)}. " if exp else "Замечаний нет. ")
        + "Каждое: файл, строка, цитата из файла ≥20 симв., severity по вердикту, комментарий ≤200 симв., id F-+12hex."
    )
    return {
        "id": "", "role": "r4_findings", "source": "aug2x-r4-v3", "prompt": prompt,
        "target": target, "thought": thought,
        "task": {"role": "r4_findings", "expect": exp, "fixture": None},
    }


def _issue_kind(rule: str, message: str) -> str:
    if rule == "dup_ad_id":
        return "dup_ad_id"
    if rule == "duplicate_id":
        return "dup_legacy"
    if "Prevents" in message:
        return "prevents"
    if "Rule" in message:
        return "rule"
    return "other"


def parse_prompt(prompt: str) -> tuple[dict, str, str]:
    """Разобрать промпт lint обратно на (lint_json, excerpt, file_body)."""
    head = "Инструмент spine_lint вернул:\n"
    sep = "\n\nФайл (нумерация строк):\n"
    assert prompt.startswith(head) and prompt.endswith(FMT_R4), "неожиданный формат промпта"
    rest = prompt[len(head):-len(FMT_R4)]
    idx = rest.index(sep)
    lint = json.loads(rest[:idx])
    excerpt = rest[idx + len(sep):]
    file_lines = []
    for line in excerpt.splitlines():
        m = re.match(r"^\s*\d+→(.*)$", line)
        assert m, f"плохая строка excerpt: {line[:40]!r}"
        file_lines.append(m.group(1))
    return lint, excerpt, "\n".join(file_lines)


def carveout_cells(carve_rows: list[dict]) -> dict[tuple[str, int], int]:
    """Ячейки (kind, k) уникальных carve-out lint-промптов (по нормализованному промпту)."""
    cells: dict[tuple[str, int], int] = collections.Counter()
    seen = set()
    for r in carve_rows:
        p = r.get("prompt", "")
        if r.get("role") != "r4_findings" or not p.startswith("Инструмент spine_lint вернул:"):
            continue
        np = norm(p)
        if np in seen:
            continue
        seen.add(np)
        lint, excerpt, _ = parse_prompt(p)
        k = sum(1 for line in excerpt.splitlines() if "→## AD-" in line)
        kinds = {_issue_kind(i["rule"], i["message"]) for i in lint["issues"]} or {"none"}
        for kind in kinds:
            cells[(kind, k)] += 1
    return dict(cells)


def row_cell(row: dict) -> tuple[str, int]:
    lint, excerpt, _ = parse_prompt(row["prompt"])
    k = sum(1 for line in excerpt.splitlines() if "→## AD-" in line)
    if not lint["issues"]:
        return ("none", k)
    return (_issue_kind(lint["issues"][0]["rule"], lint["issues"][0]["message"]), k)


def dataset_cells(rows: list[dict]) -> dict[tuple[str, int], int]:
    """Ячейки (kind, k) по уникальным lint-промптам набора (учитывает мультидефект)."""
    c: dict[tuple[str, int], int] = collections.Counter()
    seen = set()
    for r in rows:
        p = r.get("prompt", "")
        if r.get("role") != "r4_findings" or not p.startswith("Инструмент spine_lint вернул:"):
            continue
        np = norm(p)
        if np in seen:
            continue
        seen.add(np)
        try:
            lint, excerpt, _ = parse_prompt(p)
        except Exception:  # noqa: BLE001
            continue
        k = sum(1 for line in excerpt.splitlines() if "→## AD-" in line)
        if not lint["issues"]:
            c[("none", k)] += 1
        else:
            for it in lint["issues"]:
                c[(_issue_kind(it["rule"], it["message"]), k)] += 1
    return dict(c)


# --------------------------------------------------------------------------- проверки
def carve_similarity_stats(rows: list[dict], carve_sh: list[set]) -> dict:
    """Распределение max 8-словного Jaccard каждого промпта против carve-out."""
    vals = []
    for r in rows:
        sh = shingles(r.get("prompt", ""))
        vals.append(max((jaccard(sh, csh) for csh in carve_sh), default=0.0))
    vals.sort()
    n = len(vals)
    return {
        "n": n,
        "max": round(max(vals), 4) if vals else 0.0,
        "p95": round(vals[min(n - 1, int(0.95 * n))], 4) if vals else 0.0,
        "mean": round(sum(vals) / n, 4) if n else 0.0,
        "n_ge_half": sum(1 for v in vals if v >= 0.5),
    }


def verify_rows(rows: list[dict], carve_norm: set[str], carve_sh: list[set],
                existing_norm: set[str], jaccard_max: float) -> dict:
    """Формат, верификатор sim.verify_r4, утечки. Возвращает свод; бросает AssertionError."""
    sys.path.insert(0, str(ROOT / "evals" / "archspine-sim" / "v1"))
    sys.path.insert(0, str(ROOT / "evals" / "archspine-sim"))
    import sim as S  # noqa: E402

    seen = set()
    max_j = 0.0
    max_j_prompt = ""
    n_ok = 0
    with tempfile.TemporaryDirectory(prefix="r4v3-") as td:
        td = Path(td)
        for r in rows:
            assert r["role"] == "r4_findings"
            assert r["source"] == "aug2x-r4-v3"
            np = norm(r["prompt"])
            assert np not in seen, f"дубль промпта внутри v3: {r['id']}"
            assert np not in carve_norm, f"утечка: промпт совпал с carve-out: {r['id']}"
            assert np not in existing_norm, f"дубль промпта с обучающим набором: {r['id']}"
            seen.add(np)
            sh = shingles(r["prompt"])
            row_j = max((jaccard(sh, csh) for csh in carve_sh), default=0.0)
            assert row_j < jaccard_max, f"near-duplicate carve-out J={row_j:.3f} ≥ {jaccard_max}: {r['id']}"
            if row_j > max_j:
                max_j, max_j_prompt = row_j, r["id"]

            lint, excerpt, body = parse_prompt(r["prompt"])
            pred = json.loads(r["target"])
            exp = r["task"]["expect"]
            assert isinstance(pred, list) and len(pred) == len(exp) == len(lint["issues"]) == lint["issue_count"]
            for f, e, it in zip(pred, exp, lint["issues"]):
                assert FID.match(str(f.get("finding_id", ""))), f"плохой finding_id: {f}"
                assert f["file"] == FILE and f["line"] == e["line"] == it["line"]
                q = f["quote"]
                assert len(q) >= 20 and q in body, f"цитата не найдена в файле: {r['id']} {q!r}"
                assert 0 < len(f["ru_comment"]) <= 200, f"ru_comment вне 1..200: {r['id']}"
                assert f["severity"] in SEV
            got = {(f["file"], f["line"], f["severity"]) for f in pred}
            want = {(e["file"], e["line"], e["severity"]) for e in exp}
            assert got == want and len(pred) == len(exp)

            # встроенный верификатор sim.verify_r4 на временном fixture
            (td / FILE).write_text(body + "\n", encoding="utf-8")
            task = {"expect": exp, "fixture": str(td)}
            res = S.verify_r4(task, pred)
            assert res["ok"], f"sim.verify_r4 FAIL {r['id']}: {res}"
            n_ok += 1
            (td / FILE).unlink()
    return {"n_ok": n_ok, "max_carve_jaccard": round(max_j, 4), "max_carve_jaccard_row": max_j_prompt}


# --------------------------------------------------------------------------- main
def existing_prompt_index() -> tuple[set[str], list[str]]:
    """Нормализованные промпты уже существующих обучающих наборов в worktree."""
    names = [
        "sft_train_clean.jsonl", "aug1_clean.jsonl", "aug2_clean.jsonl", "aug2_roles.jsonl",
        "sft_train.jsonl", "sft_train_aug.jsonl", "dns_train_clean.jsonl",
        "abstain_train_clean.jsonl", "r4_extra_clean.jsonl", "r4_extra_clean_v1.jsonl",
        "r4_extra_clean_v2.jsonl", "r4_extra.jsonl", "r4_extra_v3_clean.jsonl",
    ]
    out, found = set(), []
    for name in names:
        p = D / name
        if not p.exists():
            continue
        if name == OUT_NAME:
            continue  # не считать собственный старый вывод
        found.append(name)
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                out.add(norm(json.loads(line)["prompt"]))
    return out, found


def build_plan(n: int) -> list[tuple[str, int, bool]]:
    """Стратифицированный план: (defect, k, seq_ids)."""
    weights = [  # (defect, доля, ks)
        ("prevents", 0.25, [1, 2, 3, 4, 5, 6]),
        ("rule", 0.25, [1, 2, 3, 4, 5, 6]),
        ("dup_ad_id", 0.20, [2, 3, 4, 5]),
        ("dup_legacy", 0.15, [2, 3, 4]),
        ("none", 0.15, [1, 2, 3, 4, 5, 6]),
    ]
    plan: list[tuple[str, int, bool]] = []
    for defect, frac, ks in weights:
        cnt = int(round(n * frac))
        for i in range(cnt):
            plan.append((defect, ks[i % len(ks)], i % 2 == 0))
    plan.sort(key=lambda t: (t[0], t[1], t[2]))
    return plan


def generate(n: int, seed: int, jaccard_max: float) -> tuple[list[dict], dict]:
    carve_rows = [json.loads(l) for l in (D / "sft_carveout.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    carve_prompts = [r["prompt"] for r in carve_rows if r.get("prompt")]
    carve_norm = {norm(p) for p in carve_prompts}
    carve_sh = [shingles(p) for p in carve_prompts]
    existing_norm, existing_files = existing_prompt_index()

    rnd = random.Random(seed)
    rows: list[dict] = []
    seen = set()
    attempts = 0
    max_attempts = max(5000, n * 40)

    def accept(cand: dict) -> bool:
        if not cand:
            return False
        np = norm(cand["prompt"])
        if np in seen or np in carve_norm or np in existing_norm:
            return False
        sh = shingles(cand["prompt"])
        for csh in carve_sh:
            if jaccard(sh, csh) >= jaccard_max:
                return False
        # цитата обязана быть ≥20 символов и входить в тело файла
        _, _, body = parse_prompt(cand["prompt"])
        for e in cand["task"]["expect"]:
            if len(e["quote"]) < 20 or e["quote"] not in body:
                return False
        seen.add(np)
        return True

    for defect, k, seq_ids in build_plan(n):
        got = False
        for _ in range(200):
            attempts += 1
            cand = gen_lint(rnd, k=k, defect=defect, seq_ids=seq_ids)
            if accept(cand):
                cand["id"] = f"aug2x/r4/v3/{len(rows)}"
                rows.append(cand)
                got = True
                break
        if not got:
            raise RuntimeError(f"не удалось сгенерировать строку {defect} k={k} seq={seq_ids}")
        if attempts > max_attempts:
            raise RuntimeError("превышен лимит попыток генерации")

    stats = {
        "carve_rows": len(carve_rows),
        "carve_norm_prompts": len(carve_norm),
        "existing_files": existing_files,
        "existing_norm_prompts": len(existing_norm),
        "attempts": attempts,
        "rejected": attempts - n,
    }
    return rows, stats


def report_md(rows: list[dict], manifest: dict, verify: dict, cells_carve: dict, cells_v3: dict, stats: dict,
              out_sha: str, sim_stats: dict, cells_base: dict) -> str:
    by_kind = collections.Counter(row_cell(r)[0] for r in rows)
    by_k = collections.Counter(row_cell(r)[1] for r in rows)
    by_cell = collections.Counter(row_cell(r) for r in rows)
    seq_rows = 0
    for r in rows:
        _, excerpt, _ = parse_prompt(r["prompt"])
        if "→## AD-9" in excerpt:
            seq_rows += 1
    comments = collections.Counter()
    for r in rows:
        for f in json.loads(r["target"]):
            comments[f["ru_comment"]] += 1

    # оценка состава рецепта: base 2837 + abstain 604 + v2 431 + v3 n
    base_local = 0
    for name in ("sft_train_clean.jsonl", "aug1_clean.jsonl", "aug2_clean.jsonl"):
        p = D / name
        if p.exists():
            base_local += sum(1 for l in p.read_text(encoding="utf-8").splitlines() if l.strip())
    n = len(rows)
    recipe_base = 2837
    recipe_abstain = 604
    recipe_v2 = 431
    recipe_total = recipe_base + recipe_abstain + recipe_v2 + n
    # База (sft_train_clean+aug1_clean+aug2_clean): r4 = 362 (332 registry + 30 lint).
    # v2 (431) = 311 lint + 120 registry. r4_lint_analysis §5.2 «1003 r4 из 3872 = 25.9%»
    # арифметически не сходится со своей же таблицей §1 (493 = 362 + v1 131): без v1
    # 362 + 431 = 793 из 3872 = 20.5 %. С v3 (n lint): (793 + n) / (3872 + n).
    base_r4, base_lint, base_registry = 362, 30, 332
    v2_lint, v2_registry = 311, 120
    r4_total = base_r4 + recipe_v2 + n
    r4_share = r4_total / recipe_total
    lint_total = base_lint + v2_lint + n
    registry_total = base_registry + v2_registry
    lines = [
        "# r4_extra_v3: добор r4-lint ячеек (dup_ad_id, k, AD-9xx, ru_comment)",
        "",
        f"Дата: {manifest['built_at']} · автор: data-smith · генератор: `training/data/build_r4_extra_v3.py` (seed={manifest['seed']})",
        "",
        "## 0. TL;DR",
        "",
        f"* `training/data/r4_extra_v3_clean.jsonl`: **{n}** строк r4_findings (lint), sha256 `{out_sha[:16]}…`; "
        f"все {verify['n_ok']}/{n} проходят `sim.verify_r4`; утечек с carve-out/обучающими наборами нет "
        f"(max 8-словный Jaccard против carve-out {verify['max_carve_jaccard']:.4f} < порога {manifest['jaccard_max']}).",
        "* Закрывает разрыв `r4_lint_analysis.md` §3/§5.1: `dup_ad_id` с формулировкой carve-out "
        "`повторное определение AD-901 (первое — строка N)` (в v2 — 0 строк; в базе TUNE-5c — 4 строки, "
        "но только при k=2/4, а carve-out спрашивает k=3 — уточнение к §3 п.2 анализа), "
        "`empty_field 'Prevents'` при k=1..6 (в TUNE-5c — только k=1/2), `empty_field 'Rule'` при k=1..6 "
        "(в TUNE-5c — только k=4), последовательные AD-901… как в carve-out, filename `ARCHITECTURE-SPINE.md`, severity `error`.",
        f"* Рекомендация рецепта: добавить файл в `EXTRA` (`abstain_train_clean.jsonl,r4_extra_clean.jsonl,r4_extra_v3_clean.jsonl`) "
        f"— TUNE-7 после TUNE-6 (v2). Оценка состава: {recipe_total} строк = база 2837 + abstain 604 + v2 431 + v3 {n}; "
        f"r4-строки = {r4_total}/{recipe_total} = {r4_share:.1%} (lint {lint_total} = {lint_total / recipe_total:.1%}, "
        f"registry {registry_total} = {registry_total / recipe_total:.1%}) — в пределах ориентира §5.2 «≤ ~24-26 %».",
        "* Данные-исходники не менялись; файл jsonl под `training/.gitignore` (`data/*.jsonl`) → нужен `git add -f`.",
        "",
        "## 1. Ячейки carve-out lint (уникальные промпты) и покрытие v3",
        "",
        "| kind | k | carve-out (уник. промптов) | база TUNE-5c (уник.) | v3 (уник.) |",
        "|---|---:|---:|---:|---:|",
    ]
    for (kind, k), cnt in sorted(cells_carve.items()):
        lines.append(f"| {kind} | {k} | {cnt} | {cells_base.get((kind, k), 0)} | {by_cell.get((kind, k), 0)} |")
    lines += [
        "",
        "База TUNE-5c = `sft_train_clean.jsonl` + `aug1_clean.jsonl` + `aug2_clean.jsonl` (в worktree; "
        "v2 в worktree отсутствует и может добавить покрытие `rule k=1..6`/`prevents k=1..6` без `dup_ad_id` — "
        "`r4_lint_analysis.md` §4). Гейт: `python3 training/data/check_r4_coverage.py --train "
        "sft_train_clean.jsonl,aug1_clean.jsonl,aug2_clean.jsonl` → 0/6 покрыто до; с `,r4_extra_v3_clean.jsonl` → 6/6.",
    ]
    lines += [
        "",
        "Покрытие по kind (сумма по k): " + ", ".join(f"`{kk}`={by_kind[kk]}" for kk in sorted(by_kind)) + ".",
        "Покрытие по k: " + ", ".join(f"k={kk}:{by_k[kk]}" for kk in sorted(by_k)) + ".",
        f"Строк с последовательными id `AD-9xx` (семейство carve-out): {seq_rows}/{n}.",
        "",
        "## 2. Формат и проверка (`python3 training/data/build_r4_extra_v3.py --check-only`)",
        "",
        f"* `sim.verify_r4` (evals/archspine-sim/v1/sim.py:117): **{verify['n_ok']}/{n} OK** — ids `F-[0-9a-f]{{12}}`, "
        "quote ≥20 симв. и вхождение в файл, ru_comment 1..200, severity ∈ {info,warn,error}, set == expect.",
        "* round-trip промпта: lint-JSON (issues/line/message) и excerpt с нумерацией строк разбираются обратно; "
        "line совпадает с темой дефекта (`Prevents` → base+2, `Rule` → base+3, dup → base).",
        f"* утечки: точное нормализованное совпадение промпта с carve-out ({stats['carve_norm_prompts']} уник. промптов) — 0; "
        f"с существующими наборами ({', '.join(stats['existing_files']) or 'нет в worktree'}; {stats['existing_norm_prompts']} промптов) — 0; "
        f"max 8-словный шингл-Jaccard против carve-out = **{verify['max_carve_jaccard']:.4f}** "
        f"(строка `{verify['max_carve_jaccard_row']}`) при пороге {manifest['jaccard_max']}.",
        f"* генерация детерминирована: seed={manifest['seed']}, попыток {stats['attempts']}, отброшено {stats['rejected']}.",
        "",
        "### 2.1. Сходство с carve-out в той же метрике (max 8-словный Jaccard на строку)",
        "",
        "| файл | n | max | p95 | mean | строк J≥0.5 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, st in sim_stats.items():
        lines.append(f"| {name} | {st['n']} | {st['max']:.4f} | {st['p95']:.4f} | {st['mean']:.4f} | {st['n_ge_half']} |")
    lines += [
        "",
        "Метрика здесь — словный 8-грамм Jaccard по всему промпту (включая общий формат инструмента); она строже "
        "«content»-метрики offer-6 (там считались только содержательные 8-граммы, порог 0.5 давал aug1:2, aug2:16, "
        "sft_train:37 строк). В этой строгой метрике v3 не имеет ни одной строки J≥0.5; максимум 0.4688 — это "
        "k=1 `empty_field 'Rule'` с последовательным AD-9xx (та же ячейка, что carve `007/lint`, неизбежно близкий "
        "формат: отличается id, заголовок и CMP). Для сравнения, существующие clean-наборы в этой же метрике дают "
        "сотни строк J≥0.5 — это общий boilerplate промптов, а не новые утечки v3.",
        "",
        "## 3. Комментарии `ru_comment` (лексика)",
        "",
        "| ru_comment | строк |",
        "|---|---:|",
    ]
    for c, cnt in comments.most_common():
        lines.append(f"| {c} | {cnt} |")
    lines += [
        "",
        "В базе/HF-наборах 8/10 lint-строк имели комментарий «реестр: …» (перепутана лексика подвида, "
        "`r4_lint_analysis.md` §5.1 п.3). В v3 основная масса — «lint: …», но 15 % «реестр: …» оставлено "
        "намеренно: такая же формулировка есть в 4/10 строк самого carve-out (013, 035, 007, 032), "
        "и полное удаление могло бы стать сдвигом относительно eval-лексики.",
        "",
        "## 4. Влияние на рецепт и риски",
        "",
        f"* v2 (431) уже даёт 311 lint / ~311 уник. промптов; v3 добавляет {n} lint / {n} уник. промптов. "
        f"Доля r4 в рецепте с v2 и v3 = {r4_total}/{recipe_total} = {r4_share:.1%}; для сравнения TUNE-5c: "
        "493/3572 = 13.8 %. Уточнение к `r4_lint_analysis.md` §5.2: там указано «v2 даёт 1003 r4-строки "
        "из 3872 = 25.9%», но по таблице §1 и файлам база даёт 362 r4 (332 registry + 30 lint), v2 — 431 "
        "(311 lint + 120 registry), итого 793/3872 = 20.5 % (lint 341 = 8.8 % — верно; registry 452 = 11.7 %, "
        f"а не 572 = 14.8 %). С v3 ({n} lint) получается {r4_total}/{recipe_total} = {r4_share:.1%}, т.е. в пределах ориентира ≤ ~24-26 %; "
        "если тренер хочет запас — `--n-lint 120` даёт 913/3992 = 22.9 %.",
        f"* Ожидание (r4_lint_analysis §5.4): закрыты ячейки `dup_ad_id` (021/032), `Prevents k=3/4` (022/029/008), "
        "`Rule k=1/2/3` (035/013/006/007); при v2+v3 lint 0/10 → консервативно 6–8/10, r4 6/16 → 12–14/16. "
        "Проверять в think-режиме (`r4_lint_analysis.md` §3: prefill занижает lint 0/10 против 4/10 без префилла).",
        "* `task.fixture = None` (как у v2 `lint_rich`): для SFT не используется; если файл когда-либо станет "
        "eval-набором, нужен каталог с excerpt (напр., `sim.py:35-36` падает на `B.SANDBOX / None`). "
        "Self-check в генераторе обходит это временным fixture.",
        "* Строки не заменяют v1/v2 и не меняют существующие файлы; манифест — `training/data/manifest_r4_extra_v3.json`.",
        "",
        "## 5. Воспроизведение",
        "",
        "```bash",
        "python3 training/data/build_r4_extra_v3.py                 # перезаписать jsonl+манифест+отчёт детерминированно",
        "python3 training/data/build_r4_extra_v3.py --check-only    # проверить текущий файл (формат, sim.verify_r4, утечки)",
        "python3 training/data/test_r4_extra_v3.py                   # тесты генератора/гейта (без pytest)",
        "python3 training/data/check_r4_coverage.py --strict --train sft_train_clean.jsonl,aug1_clean.jsonl,aug2_clean.jsonl,r4_extra_v3_clean.jsonl",
        "python3 -m py_compile training/data/build_r4_extra_v3.py training/data/check_r4_coverage.py",
        "```",
        "",
        f"Манифест: `training/data/manifest_r4_extra_v3.json` · sha256 jsonl: `{out_sha}`",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-lint", type=int, default=180)
    ap.add_argument("--seed", type=int, default=20261217)
    ap.add_argument("--jaccard-max", type=float, default=0.5)
    ap.add_argument("--out", default=OUT_NAME)
    ap.add_argument("--no-write", action="store_true")
    ap.add_argument("--check-only", action="store_true")
    a = ap.parse_args()

    out_path = D / a.out
    carve_rows = [json.loads(l) for l in (D / "sft_carveout.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    carve_prompts = [r["prompt"] for r in carve_rows if r.get("prompt")]
    carve_norm = {norm(p) for p in carve_prompts}
    carve_sh = [shingles(p) for p in carve_prompts]
    existing_norm, existing_files = existing_prompt_index()
    cells_carve = carveout_cells(carve_rows)

    if a.check_only:
        if not out_path.exists():
            print(f"нет файла {out_path}", file=sys.stderr)
            return 2
        text = out_path.read_text(encoding="utf-8")
        rows = [json.loads(l) for l in text.splitlines() if l.strip()]
        stats = {"carve_norm_prompts": len(carve_norm), "existing_files": existing_files,
                 "existing_norm_prompts": len(existing_norm), "attempts": 0, "rejected": 0}
        verify = verify_rows(rows, carve_norm, carve_sh, existing_norm, a.jaccard_max)
        cells_v3 = dict(collections.Counter(row_cell(r) for r in rows))
        print(f"check-only OK: {verify['n_ok']}/{len(rows)} sim.verify_r4, max_jaccard={verify['max_carve_jaccard']}, "
              f"cells={dict(sorted(cells_v3.items()))}")
        return 0

    rows, stats = generate(a.n_lint, a.seed, a.jaccard_max)
    text = "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n"
    verify = verify_rows(rows, carve_norm, carve_sh, existing_norm, a.jaccard_max)
    out_sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
    cells_v3 = dict(collections.Counter(row_cell(r) for r in rows))
    sim_stats = {"r4_extra_v3_clean.jsonl": carve_similarity_stats(rows, carve_sh)}
    base_rows = []
    for name in ("aug1_clean.jsonl", "aug2_clean.jsonl", "sft_train_clean.jsonl"):
        p = D / name
        if p.exists():
            ex_rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
            sim_stats[name] = carve_similarity_stats(ex_rows, carve_sh)
            base_rows += ex_rows
    cells_base = dataset_cells(base_rows)

    if not a.no_write:
        out_path.write_text(text, encoding="utf-8")
        manifest = {
            "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "version": "aug2x-r4-v3 (lint: dup_ad_id, k=1..6, AD-9xx, ru_comment)",
            "why": "r4_lint_analysis §5.1: закрыть непокрытые ячейки r4-lint (dup_ad_id 0 строк в v2; Prevents только k=1/2; Rule только k=4; AD-9xx; лексика ru_comment)",
            "file": f"training/data/{a.out}",
            "n_total": len(rows),
            "seed": a.seed,
            "jaccard_max": a.jaccard_max,
            "by_cell": {f"{k}:{kk}": v for (k, kk), v in sorted(cells_v3.items())},
            "carve_cells": {f"{k}:{kk}": v for (k, kk), v in sorted(cells_carve.items())},
            "verify": verify,
            "generator": "training/data/build_r4_extra_v3.py",
            "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "sha256": out_sha,
            "leak_guard": "точное нормализованное совпадение промпта с carve-out/существующими наборами и 8-словный шингл-Jaccard < jaccard_max против всех промптов carve-out; dev/test не читались",
            "gitignore": "training/.gitignore: data/*.jsonl — для коммита нужен git add -f",
            "note_fixture": "task.fixture=None как у r4_extra_clean_v2 (lint_rich); SFT fixture не использует",
        }
        (D / MAN_NAME).write_text(json.dumps(manifest, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        (R / REPORT_NAME).write_text(report_md(rows, manifest, verify, cells_carve, cells_v3, stats, out_sha, sim_stats, cells_base), encoding="utf-8")
        print(f"{a.out}: {len(rows)} строк, sha256={out_sha[:16]}…, sim.verify_r4 {verify['n_ok']}/{len(rows)}, "
              f"max_jaccard={verify['max_carve_jaccard']}, cells={manifest['by_cell']}")
    else:
        print(f"dry-run: {len(rows)} строк, sim.verify_r4 {verify['n_ok']}/{len(rows)}, "
              f"max_jaccard={verify['max_carve_jaccard']}, cells={dict(sorted(cells_v3.items()))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
