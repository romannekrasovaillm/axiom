#!/usr/bin/env python3
"""Дополнительные r4_findings-строки из генераторов augment2 (r4_lint, r4_registry) с новым seed.

Зачем (ADR-019, обновление 15.12): инъекция abstain+близнецы (604 r2-строки) снижает долю r4 в миксе (12,8 % → 10,5 %)
и уводит приор r4 к «пустому» ответу `[]` (TUNE-1 под префиллом: 11 из 13 ошибок r4 — `[]` при наличии находок, база 9/16).
Новые r4-строки восстанавливают долю и приор находок; содержимое — то же семейство, что aug2/carve-out, с другими индексами.
Защита от утечки — clean_split (точное совпадение промптов с carve-out).

  python3 training/build_r4_extra.py  # дефолты = manifest_r4_extra.json (v2): --n-lint 11 --n-registry 120 --n-lint-rich 300 --seed 20261216 (sha 4b01852d…)
  python3 training/build_r4_extra.py [--n-lint 11] [--n-registry 120] [--seed 20261216]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training"))
import augment2  # noqa: E402

D = ROOT / "training/data"


TITLES = ["Разделение контекстов", "Идемпотентность платежей", "Журнал аудита", "Контракт интеграции", "Хранение токенов",
          "Маршрутизация запросов", "Версионирование схем", "Обработка отказов", "Права доступа", "Наблюдаемость",
          "Миграция данных", "Согласование изменений", "Лимиты и квоты", "Шифрование при передаче"]
CMPS = ["CMP-%02d" % i for i in range(1, 13)]
PREVENTS = ["расхождение контекстов", "двойное списание", "утечку персональных данных", "расхождение схемы контракта",
            "потерю сообщений", "обход лимитов", "несогласованную запись", "нарушение границы компонента"]
RULES = ["`test -f docs/adr/ADR-{n:03d}-x.md`", "`grep -q 'Binds:' ARCHITECTURE-SPINE.md`", "`python tools/check.py --strict`",
         "`arch-be control check .`", "`test $(grep -c '^- \\[ADOPTED\\]' ARCHITECTURE-SPINE.md) -ge 1`"]
EXTRA_BLOCKS = ["## Контекст", "- Связано: ADR-%03d", "- Решение обязательно для всех компонентов домена", "", "## Границы", "- Внутри: CMP-A", "- Снаружи: внешние системы", ""]


def r4_lint_rich(rnd: random.Random, i: int) -> dict:
    """То же семейство, что augment2.r4_lint (lint-JSON + файл с нумерацией → JSON-массив находок), но с разнообразным
    содержимым: AD-ID, заголовки, CMP, до 6 блоков, несколько дефектов в файле, вставные разделы, ~25 % чистых файлов.
    Оригинал даёт ~11 уникальных промптов — модель на r4-lint отвечала `[]` (0/10 в carve-out)."""
    k = rnd.randint(1, 6)
    ids = [f"AD-{rnd.randint(1, 899):03d}" for _ in range(k)]
    while len(set(ids)) < k:  # уникальные, если не dup
        ids = [f"AD-{rnd.randint(1, 899):03d}" for _ in range(k)]
    defects = set()
    if rnd.random() < 0.45: defects.add("empty_prevents")
    if rnd.random() < 0.45: defects.add("empty_rule")
    if k >= 2 and rnd.random() < 0.4: defects.add("dup")
    dup_pair = tuple(rnd.sample(range(k), 2)) if "dup" in defects else None
    ep_block = rnd.randrange(k); er_block = rnd.randrange(k)
    lines = ["# ARCHITECTURE-SPINE (синтетика)", ""]; issues = []
    for x, ad in enumerate(ids):
        if rnd.random() < 0.25: lines += EXTRA_BLOCKS[: rnd.randint(2, 6)]
        if dup_pair and x == dup_pair[1]: ad = ids[dup_pair[0]]
        prevents = "" if ("empty_prevents" in defects and x == ep_block) else f"предотвращает {rnd.choice(PREVENTS)}"
        rule = "" if ("empty_rule" in defects and x == er_block) else rnd.choice(RULES).format(n=rnd.randint(1, 99))
        base = len(lines) + 1
        lines += [f"## {ad}. {rnd.choice(TITLES)}", f"- Binds: {rnd.choice(CMPS)} и {rnd.choice(CMPS)}",
                  f"- Prevents: {prevents}", f"- Rule: {rule}", "- [ADOPTED]", ""]
        if "empty_prevents" in defects and x == ep_block:
            issues.append({"file": "ARCHITECTURE-SPINE.md", "line": base + 2, "message": f"{ad}: пустое обязательное поле 'Prevents'", "rule": "empty_field", "severity": "error"})
        if "empty_rule" in defects and x == er_block:
            issues.append({"file": "ARCHITECTURE-SPINE.md", "line": base + 3, "message": f"{ad}: пустое обязательное поле 'Rule'", "rule": "empty_field", "severity": "error"})
        if dup_pair and x == dup_pair[1]:
            issues.append({"file": "ARCHITECTURE-SPINE.md", "line": base, "message": f"{ad}: повторное использование идентификатора AD", "rule": "duplicate_id", "severity": "error"})
    if not issues and rnd.random() < 0.75:
        return None  # часть чистых файлов не включаем (остаются ~25 % с target [])
    body = "\n".join(lines); ls = body.splitlines()
    lint = {"error_count": len(issues), "issue_count": len(issues), "issues": issues, "passed": not issues,
            "summary": f"spine: {len(issues)} находок (error: {len(issues)}, warn: 0)", "warn_count": 0}
    exp = []
    for it in issues:
        ln = it["line"]; q = ls[ln - 1]
        if len(q) < 20 and ln < len(ls): q = q + "\n" + ls[ln]
        exp.append({"file": "ARCHITECTURE-SPINE.md", "line": ln, "quote": q[:120], "severity": "error"})
    excerpt = "\n".join(f"{n + 1:4d}→{l}" for n, l in enumerate(ls))
    prompt = "Инструмент spine_lint вернул:\n" + json.dumps(lint, ensure_ascii=False, indent=2) + "\n\nФайл (нумерация строк):\n" + excerpt + augment2.FMT_R4
    target = augment2.j([dict(e, finding_id=augment2.fid(e["file"], e["line"], n), ru_comment="lint: " + issues[n]["rule"]) for n, e in enumerate(exp)])
    return {"id": f"aug2x/r4/lint_rich/{i}", "role": "r4_findings", "source": "aug2x-r4-lint-rich", "prompt": prompt, "target": target,
            "thought": (f"Замечаний: {len(exp)}. " if exp else "Замечаний нет. ") + "Каждое: файл, строка, цитата из файла ≥20 симв., severity по вердикту, комментарий ≤200 симв., id F-+12hex.",
            "task": {"role": "r4_findings", "expect": exp, "fixture": None}}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-lint-rich", type=int, default=300)
    ap.add_argument("--n-lint", type=int, default=11)  # = manifest_r4_extra.json by_kind.lint=11 (v2: 11+120+300=431)
    ap.add_argument("--n-registry", type=int, default=120)
    ap.add_argument("--seed", type=int, default=20261216)
    a = ap.parse_args()
    rnd = random.Random(a.seed)
    carve = {json.loads(l)["prompt"] for l in open(D / "sft_carveout.jsonl") if l.strip()}
    rows, seen = [], set()

    def add(kind, x):
        if not x or x["prompt"] in carve or x["prompt"] in seen:
            return
        seen.add(x["prompt"])
        x = dict(x); x["id"] = f"aug2x/r4/{kind}/{len(rows)}"; x["source"] = "aug2x-r4"
        rows.append(x)

    # генераторы часто возвращают None (~5 % успешно для lint) — идём до нужного количества или лимита попыток
    for kind, fn, want, limit in (("lint", augment2.r4_lint, a.n_lint, a.n_lint * 40), ("registry", augment2.r4_registry, a.n_registry, a.n_registry * 4)):
        got, i = 0, 0
        while got < want and i < limit:
            x = fn(rnd, 20_000 + (0 if kind == "lint" else 50_000) + i); i += 1
            if x is None:
                continue
            before = len(rows); add(kind, x); got += int(len(rows) > before)

    got, i = 0, 0
    while got < a.n_lint_rich and i < a.n_lint_rich * 10:
        x = r4_lint_rich(rnd, 30_000 + i); i += 1
        if x is None:
            continue
        before = len(rows); add("lint_rich", x); got += int(len(rows) > before)
    assert all(r["role"] == "r4_findings" for r in rows)
    s = "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n"
    (D / "r4_extra.jsonl").write_text(s, encoding="utf-8")
    kinds = Counter(r["id"].split("/")[2] for r in rows)
    empty = sum(1 for r in rows if r["target"].strip() == "[]")
    man = {"built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "version": "aug2x-r4-v2 (lint_rich: расширенный генератор r4-lint)",
           "why": "восстановить долю r4 и приор находок после инъекции abstain+близнецы (TUNE-1 prefill: r4 3/16, 11× «[]» при наличии находок)",
           "n_total": len(rows), "by_kind": dict(kinds), "n_empty_target": empty, "seed": a.seed,
           "leak_guard": "промпты, совпадающие с carve-out, отброшены; dev/test не читались",
           "sha256": hashlib.sha256(s.encode()).hexdigest()}
    (D / "manifest_r4_extra.json").write_text(json.dumps(man, ensure_ascii=False, indent=1))
    print(f"r4_extra.jsonl: {len(rows)} строк {dict(kinds)}, target=[] у {empty}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
