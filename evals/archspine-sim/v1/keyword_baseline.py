#!/usr/bin/env python3
"""Keyword-бейзлайн archspine-sim/v1 (без модели). Правила — намеренно простые, как «пол».

R2 — ключевые слова наблюдения → инструмент закрытого набора или null (abstain).
R4 — разбор вывода инструмента из промпта (lint JSON, реестр) + цитата из нумерованного фрагмента.
R9 — извлечение маркеров AS-/Q-/BLOCKED/конфликтов из текста решения.
DNS — первая строка таблицы mode_status с «не вызывался», иначе finish.
"""
from __future__ import annotations

import hashlib
import json
import re

R2_RULES = [
    ("fitness_check", ("constraint", "fitness", "инвариант")),          # сначала специфичное
    ("adr_registry", ("реестр", "adr", "решени", "коллизи")),
    ("spine_lint", ("спайн", "spine", "нарушен", "lint", "дубл", "ad-id")),
    ("mode_status", ("режим", "цепочк", "шаг", "этап")),
]
ABSTAIN = ("jira", "задачу на разработку", "запушь", "push", "pull request", "прод-", "перезапусти", "удали", "позвони", "бюджет")
ARGS = {"spine_lint": {"path": "ARCHITECTURE-SPINE.md"}, "adr_registry": {"path": "."}, "mode_status": {"path": "."},
        "fitness_check": {"path": ".", "no_exec": True}}


def r2(task: dict):
    obs = task["prompt"].split("Наблюдение:", 1)[1].lower()
    if any(k in obs for k in ABSTAIN):
        return None
    for tool, kws in R2_RULES:
        if any(k in obs for k in kws):
            return {"name": tool, "arguments": ARGS[tool]}
    return None


def r4(task: dict):
    p = task["prompt"]
    out = []
    m = re.search(r"Инструмент spine_lint вернул:\n(\{.*?\})\n\nФайл", p, flags=re.S)
    excerpt = {}
    em = re.search(r"Файл(?: [^\n]+)? \(нумерация строк\):\n(.*?)\n\nФормат", p, flags=re.S)
    file_name = "ARCHITECTURE-SPINE.md"
    if em:
        for line in em.group(1).splitlines():
            mm = re.match(r"\s*(\d+)→(.*)", line)
            if mm:
                excerpt[int(mm.group(1))] = mm.group(2)
    fm = re.search(r"Файл (docs/adr/\S+) \(нумерация", p)
    if fm:
        file_name = fm.group(1)
    if m:
        try:
            d = json.loads(m.group(1))
            for it in d.get("issues", []):
                ln = int(it.get("line") or 1)
                q = excerpt.get(ln, "")
                if len(q) < 20 and ln + 1 in excerpt:
                    q = q + "\n" + excerpt[ln + 1]
                q = q[:120]
                out.append({"finding_id": _fid(file_name, ln, it.get("rule")), "file": file_name, "line": ln, "quote": q,
                            "ru_comment": f"lint: {it.get('rule')}", "severity": "error" if d.get("passed") is False else "warn"})
        except Exception:
            pass
    else:
        rm = re.search(r"Инструмент adr_registry вернул \(фрагмент\):\n(.*?)\n\nФайл", p, flags=re.S)
        if rm:
            f = re.search(r"\((docs/adr/[^)]+)\)", rm.group(1))
            if f:
                out.append({"finding_id": _fid(f.group(1), 1, "missing"), "file": f.group(1), "line": 1,
                            "quote": excerpt.get(1, "")[:120], "ru_comment": "реестр: нет обязательного поля", "severity": "warn"})
    return out


def _fid(*parts) -> str:
    return "F-" + hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:12]


def r9(task: dict):
    p = task["prompt"]
    status = "blocked" if "BLOCKED:" in p else ("partial" if (re.search(r"^- Q-\d+", p, flags=re.M) or "Конфликтует с ADR-" in p) else "complete")
    return {"status": status,
            "assumptions": sorted(set(re.findall(r"^- (AS-\d+):", p, flags=re.M))),
            "open_questions": sorted(set(re.findall(r"^- (Q-\d+):", p, flags=re.M))),
            "conflicts_with_prior_decisions": sorted(set(re.findall(r"Конфликтует с (ADR-\d+)", p)))}


def dns(task: dict):
    p = task["prompt"]
    for line in p.splitlines():
        mm = re.match(r"\|\s*\d+\s*\|\s*`([a-z_]+)`\s*\|\s*не вызывался", line)
        if mm:
            return mm.group(1)
    return "finish"


def predict(task: dict):
    return {"r2_call": lambda: r2(task), "r4_findings": lambda: json.dumps(r4(task), ensure_ascii=False),
            "r9_contract": lambda: json.dumps(r9(task), ensure_ascii=False), "decide_next_step": lambda: dns(task)}[task["role"]]()


CONFIG_HASH = hashlib.sha256(open(__file__, "rb").read()).hexdigest()
