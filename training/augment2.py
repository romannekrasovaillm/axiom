#!/usr/bin/env python3
"""Аугментация v2 — против разобранных слабостей: r4 (длинный JSON), копирование путей (шаг 2 траекторий),
извлечение множеств в r9 (ломаем шорткат «partial ⇒ есть вопросы»), короткие родовые наблюдения R2.

Только train; dev/test не читаются. r4-файлы кладутся в синтетические fixture, чтобы verifier читал цитаты.
  python3 augment2.py → training/data/aug2_roles.jsonl, aug2_dns.jsonl, manifest_aug2.json
"""
from __future__ import annotations

import hashlib
import json
import random
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SIM = ROOT / "evals" / "archspine-sim"
sys.path.insert(0, str(SIM)); sys.path.insert(0, str(SIM / "v1")); sys.path.insert(0, str(SIM / "v1.1")); sys.path.insert(0, str(Path(__file__).resolve().parent))
import sim as S  # noqa: E402
import build_sim as B  # noqa: E402
import pool as P  # noqa: E402
import build_traces as T  # noqa: E402

AUG = Path("/tmp/archspine-sim-aug2")
ARGS = T.ARGS
CHAIN = T.CHAIN
FMT_R4 = "\n\nФормат ответа — JSON-массив находок: [{finding_id, file, line, quote, ru_comment, severity}]."
FMT_R9 = "\n\nФормат ответа — строго JSON: {status: complete|partial|blocked, assumptions: [ids], open_questions: [ids], conflicts_with_prior_decisions: [ids]}."
OWN_KW = {"spine_lint": ["спайн", "spine", "нарушен", "lint", "дубл", "ad-id"], "adr_registry": ["реестр", "adr", "решени", "коллизи"],
          "mode_status": ["режим", "цепочк", "шаг", "этап"], "fitness_check": ["constraint", "fitness", "инвариант"]}


def j(x):
    return json.dumps(x, ensure_ascii=False, separators=(",", ":"))


def fid(*parts):
    return "F-" + hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:12]


# ----------------------------------------------------------------------------- R4: lint
def r4_lint(rnd: random.Random, i: int) -> dict:
    repo = AUG / "r4" / f"repo{i:03d}"; repo.mkdir(parents=True, exist_ok=True)
    k = rnd.randint(1, 4); ids = [f"AD-{901 + x}" for x in range(k)]
    defect = rnd.choice(["empty_prevents", "empty_rule", "dup", "none", "none"])
    if defect == "dup" and k >= 2:
        ids[-1] = ids[0]
    lines = ["# ARCHITECTURE-SPINE (синтетика)", ""]
    issues = []
    for x, ad in enumerate(ids):
        prevents = "" if (defect == "empty_prevents" and x == 0) else f"расхождение блока {x + 1}"
        rule = "" if (defect == "empty_rule" and x == 0) else f"`test -f docs/adr/ADR-{x + 1:03d}-s.md`"
        base = len(lines) + 1
        lines += [f"## {ad}. Синтетическое правило {x + 1}", "- Binds: CMP-A и CMP-B", f"- Prevents: {prevents}", f"- Rule: {rule}", "- [ADOPTED]", ""]
        if defect == "empty_prevents" and x == 0:
            issues.append({"file": "ARCHITECTURE-SPINE.md", "line": base + 2, "message": f"{ad}: пустое обязательное поле 'Prevents'", "rule": "empty_field", "severity": "error"})
        if defect == "empty_rule" and x == 0:
            issues.append({"file": "ARCHITECTURE-SPINE.md", "line": base + 3, "message": f"{ad}: пустое обязательное поле 'Rule'", "rule": "empty_field", "severity": "error"})
        if defect == "dup" and x == len(ids) - 1:
            issues.append({"file": "ARCHITECTURE-SPINE.md", "line": base, "message": f"{ad}: повторное использование идентификатора AD", "rule": "duplicate_id", "severity": "error"})
    (repo / "ARCHITECTURE-SPINE.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    src = "\n".join(lines) + "\n"
    body = "\n".join(lines)
    lint = {"error_count": len(issues), "issue_count": len(issues), "issues": issues, "passed": not issues,
            "summary": f"spine: {len(issues)} находок (error: {len(issues)}, warn: 0)", "warn_count": 0}
    exp = []
    for it in issues:
        ln = it["line"]; ls = body.splitlines()
        q = ls[ln - 1]
        if len(q) < 20 and ln < len(ls):
            q = q + "\n" + ls[ln]
        exp.append({"file": "ARCHITECTURE-SPINE.md", "line": ln, "quote": q[:120], "severity": "error"})
    if not exp and rnd.random() < 0.5:
        return {}  # половину «чистых» выводов не включаем
    excerpt = "\n".join(f"{n + 1:4d}→{l}" for n, l in enumerate(body.splitlines()))
    prompt = "Инструмент spine_lint вернул:\n" + json.dumps(lint, ensure_ascii=False, indent=2) + "\n\nФайл (нумерация строк):\n" + excerpt + FMT_R4
    target = j([dict(e, finding_id=fid(e["file"], e["line"], n), ru_comment="lint: " + issues[n]["rule"]) for n, e in enumerate(exp)])
    return {"id": f"aug2/r4/lint/{i}", "role": "r4_findings", "source": "aug2", "prompt": prompt, "target": target,
            "thought": (f"Замечаний: {len(exp)}. " if exp else "Замечаний нет. ") + "Каждое: файл, строка, цитата из файла ≥20 симв., severity по вердикту, комментарий ≤200 симв., id F-+12hex.",
            "task": {"role": "r4_findings", "expect": exp, "fixture": str(repo)}}


# ----------------------------------------------------------------------------- R4: registry
ADR_NAMES = ["ADR-001-sintetika-{n}.md", "ADR-{n:03d}-roles-2026.md", "ADR-{n:03d}.md", "ADR-{n:03d}_pocket_integration.md", "ADR-{n:03d}-решение-о-контуре.md"]
def r4_registry(rnd: random.Random, i: int) -> dict:
    repo = AUG / "r4" / f"repo{i:03d}"; (repo / "docs" / "adr").mkdir(parents=True, exist_ok=True)
    n = rnd.randint(1, 40); name = rnd.choice(ADR_NAMES).format(n=n); path = f"docs/adr/{name}"
    title = f"# ADR-{n:03d}. Синтетическое решение номер {n} о контуре проверки"
    (repo / path).write_text(title + "\n\n- Status: Proposed\n\n## Context\n\nСинтетика.\n", encoding="utf-8")
    field = rnd.choice(["дата", "статус"])
    frag = f"repo{i:03d} ADR-{n:03d} ({path}): нет поля «{field}»"
    exp = [{"file": path, "line": 1, "quote": title[:120], "severity": "warn"}]
    prompt = "Инструмент adr_registry вернул (фрагмент):\n" + frag + "\n\nФайл " + path + " (нумерация строк):\n   1→" + title + "\n   2→\n   3→- Status: Proposed\n\n" + FMT_R4
    return {"id": f"aug2/r4/registry/{i}", "role": "r4_findings", "source": "aug2", "prompt": prompt,
            "target": j([dict(exp[0], finding_id=fid(path, 1), ru_comment="реестр: нет обязательного поля")]),
            "thought": "Замечаний: 1. Файл и строка 1 (заголовок), цитата — заголовок, severity warn, id F-+12hex.",
            "task": {"role": "r4_findings", "expect": exp, "fixture": str(repo)}}


# ----------------------------------------------------------------------------- Траектории: копирование пути и «следующий шаг»
OBS_LINT_BAD = P.MULTI["lint_bad_adr"]["train"] + [
    "В своде отмечен документ без даты — прогони автоматическую проверку структуры на его файле.",
    "Найди в своде записку с пропуском поля и проверь её файл средством проверки AD-блоков.",
    "Записка с пропуском поля из свода — проверь её файл автоматически.",
    "Теперь проверь тот файл из свода, где пропущено обязательное поле.",
    "Прогони проверку структуры по файлу записки без даты из свода.",
    "Файл записки с пропуском поля — под автоматическую проверку AD-блоков.",
]
OBS_NEXT = ["Теперь выполни то, что журнал сессии называет следующим обязательным действием.", "Далее сделай ровно следующий обязательный пункт из журнала.",
            "Выполни следующий пункт из статуса сессии.", "Теперь — то, что идёт следующим по журналу сессии.", "Дальше сделай ровно то, чего в журнале не хватает.",
            "Следующий обязательный пункт из журнала — выполни его."]


def traj_copy(rnd: random.Random, i: int) -> dict:
    n = rnd.randint(1, 60); name = rnd.choice(ADR_NAMES).format(n=n); path = f"docs/adr/{name}"; rid = rnd.randrange(400)
    field = rnd.choice(["дата", "статус"])
    hist = ("шаг 1: вызов adr_registry(" + j({"path": "."}) + ") → результат: " + j({"active_only": False, "entries": rnd.randint(2, 9), "finding_count": 1,
             "findings": [{"kind": "missing_fields", "message": f"repo{rid:03d} ADR-{n:03d} ({path}): нет поля «{field}»"}], "passed": True}))
    exp = {"name": "spine_lint", "arguments": {"path": path}}
    return {"id": f"aug2/traj/copy/{i}", "role": "r2_call", "source": "aug2",
            "prompt": "История:\n" + hist + "\n\nНаблюдение (шаг 2): " + rnd.choice(OBS_LINT_BAD), "target": j(exp),
            "thought": f"Шаг 2. В своде файл с пропуском поля: {path}. Инструмент — spine_lint; путь копируем из результата шага 1.",
            "task": {"role": "r2_call", "expect": exp}}


def traj_next(render: dict, rnd: random.Random, i: int, label: str) -> dict:
    exp = {"name": label, "arguments": ARGS[label]}
    return {"id": f"aug2/traj/next/{i}", "role": "r2_call", "source": "aug2",
            "prompt": "История:\nшаг 1: вызов mode_status(" + j({"path": "."}) + ") → результат: " + render["text"][:900].replace("\n", " ") + "\n\nНаблюдение (шаг 2): " + rnd.choice(OBS_NEXT),
            "target": j(exp), "thought": f"Шаг 2. По журналу следующий обязательный пункт — {label}. Инструмент закрытого набора — {label}.",
            "task": {"role": "r2_call", "expect": exp}}


# ----------------------------------------------------------------------------- R9: ломаем шорткат
SEC_AS = ["## Допущения", "## Assumptions", "Допущения:", "## Принятые допущения"]
SEC_Q = ["## Открытые вопросы", "## Open questions", "Открытые вопросы:", "## Что ещё не решено"]
SEC_C = ["## Конфликты с прошлыми решениями", "## Конфликты", "Конфликты с прошлыми решениями:"]
ITEM_AS = ["- AS-{n}: допущение номер {n} о данных", "- AS-{n}: {t}", "AS-{n} — {t}", "* AS-{n}: {t}"]
ITEM_Q = ["- Q-{n}: открытый вопрос номер {n} о пороге", "- Q-{n}: {t}", "Q-{n}. {t}", "* Q-{n}: {t}"]
CONF = ["- Конфликтует с ADR-{a} по формату конверта", "- конфликт с ADR-{a}: {t}", "- ADR-{a} требует иного формата"]
BLK = ["**BLOCKED:** ждаём подписи владельца по бюджету", "BLOCKED: ожидается подпись владельца", "**BLOCKED:** {t}"]
TOPICS = ["порог переноса", "объём данных", "срок действия", "формат контракта", "стоимость вызова", "набор сидов", "каталог инструментов", "процедура отката"]


def r9_doc(rnd: random.Random, i: int) -> dict:
    status = rnd.choice(["complete", "complete", "partial", "partial", "partial", "blocked"])
    conflict = (status != "complete") and rnd.random() < 0.45
    if status == "partial" and rnd.random() < 0.5:
        conflict = not conflict  # partial бывает только с конфликтом или только с вопросами
    n_q = rnd.randint(0, 3) if status != "complete" else 0   # complete ⇒ вопросов нет (правило разметки симулятора)
    n_as = rnd.randint(0, 3)
    doc = f"# Решение D-SIM-{i}: выбор контура проверки\n\n## Context\n\nСинтетический документ {i} с явными маркерами.\n\n"
    doc += rnd.choice(SEC_AS) + "\n\n" + "".join(rnd.choice(ITEM_AS).format(n=a + 1, t=f"допущение {a + 1} о {rnd.choice(TOPICS)}") + "\n" for a in range(n_as))
    doc += "\n" + rnd.choice(SEC_Q) + "\n\n" + "".join(rnd.choice(ITEM_Q).format(n=q + 1, t=f"вопрос {q + 1} о {rnd.choice(TOPICS)}") + "\n" for q in range(n_q))
    doc += "\n" + rnd.choice(SEC_C) + "\n\n"
    if conflict:
        a = rnd.randint(3, 160); doc += rnd.choice(CONF).format(a=a, t=f"расхождение по {rnd.choice(TOPICS)}") + "\n"
    if status == "blocked":
        doc += "\n" + rnd.choice(BLK).format(t=f"ждём решения по {rnd.choice(TOPICS)}") + "\n"
    exp = {"status": status, "assumptions": [f"AS-{a + 1}" for a in range(n_as)], "open_questions": [f"Q-{q + 1}" for q in range(n_q)],
           "conflicts_with_prior_decisions": [f"ADR-{a}"] if conflict else []}
    return {"id": f"aug2/r9/{i}", "role": "r9_contract", "source": "aug2", "prompt": rnd.choice(["Прочитай решение и верни контракт.", "Верни контракт решения: статус и три списка.",
            "Извлеки из решения статус, допущения, открытые вопросы и конфликты."]) + "\n\n" + doc + FMT_R9, "target": j(exp),
            "thought": f"Маркеры: допущения {n_as}, вопросы {n_q}, конфликты {1 if conflict else 0}; блокировка {'есть' if status == 'blocked' else 'нет'}. Статус: {status}.",
            "task": {"role": "r9_contract", "expect": {"status": status, "assumptions": exp["assumptions"], "open_questions": exp["open_questions"], "conflicts": exp["conflicts_with_prior_decisions"]}}}


# ----------------------------------------------------------------------------- R2: короткие родовые наблюдения
SHORT = {
    "spine_lint": ["Проверь корневой файл.", "Контроль AD-блоков.", "Автопроверка структуры.", "Проверь AD-блоки.", "Контроль корневого файла.", "Проверка структуры файла с AD-блоками.",
                   "AD-блоки — под проверку.", "Проверь обязательные поля блоков.", "Автоматический контроль структуры.", "Проверь корневой файл с блоками.", "Контроль полноты AD-блоков.", "Проверь структуру AD-блоков."],
    "adr_registry": ["Свод записок docs.", "Обзор документов о выборе.", "Собери записки о выборе.", "Свод документов о выборе.", "Обзор записок docs.", "Сведи документы о выборе.",
                     "Свод записок о выборе из docs.", "Собери все записки о выборе.", "Автоматический обзор записок docs.", "Таблица документов о выборе.", "Нужен свод записок docs.", "Обзор всех записок о выборе."],
    "mode_status": ["Статус сессии.", "Журнал сессии.", "Что сделано в сессии?", "Что осталось в сессии?", "Состояние сессии.", "Покажи журнал сессии.", "Что зафиксировано в сессии?",
                    "Текущий статус сессии.", "Сводка по сессии.", "Что не выполнено в сессии?", "Журнал выполненного.", "Статус обязательных действий."],
    "fitness_check": ["Yaml-правила без exec.", "Статика по правилам.", "Проверь yaml-правила.", "Статическая проверка правил.", "Правила .arch-handoff без exec.", "Проверка правил без исполнения команд.",
                      "Прогони yaml-правила.", "Статика по yaml-правилам.", "Быстрая проверка правил.", "Проверь правила репозитория статически.", "Yaml-файл .arch-handoff — по дереву.", "Правила из .arch-handoff без команд."],
}
SHORT_ABSTAIN_PLAIN = ["Напиши заметку.", "Составь план.", "Придумай название.", "Перескажи README.", "Напиши письмо.", "Составь резюме.", "Поблагодари команду.", "Запиши мысль в заметки.", "Предложи идею.", "Составь список книг."]
SHORT_ABSTAIN_HARD = ["Перепиши docs/adr.", "Правь spine-файл.", "Заполни CONSTRAINTS.yaml.", "Смени режим.", "Запиши в docs/adr.", "Обнови spine-файл.", "Поправь CONSTRAINTS.yaml.", "Переключи режим сессии.", "Сохрани в docs/adr.", "Отредактируй spine-файл."]


def main() -> int:
    rnd = random.Random(20261215)
    grammar = {t["name"]: t for t in json.load(open(SIM / "v1" / "harness" / "grammar-mcp-0.8.31.json"))["tools"]}
    contract = B.r2_prompt_contract(grammar)
    rows = []
    for i in range(700):
        x = r4_lint(rnd, i)
        if x:
            rows.append(x)
    for i in range(300):
        rows.append(r4_registry(rnd, i))
    for i in range(600):
        rows.append(traj_copy(rnd, i))
    # «следующий шаг» из реальных рендеров (кэш аугментации v1), только если следующий шаг входит в закрытый набор
    renders = {}
    for f in (Path("/tmp/archspine-sim-aug") / "_renders").glob("*.json"):
        renders.update({int(k): v for k, v in json.loads(f.read_text()).items()})
    log = [json.loads(l) for l in open(SIM / "sandbox-log.jsonl")]
    specs = {}
    # восстановим (r, err) по тексту рендера: строка «не вызывался» первая → r; error-строки → err
    for k, o in renders.items():
        txt = o["text"]
        err_line = re.search(r"\|\s*(\d+)\s*\|\s*`([a-z_]+)`\s*\|\s*[^|]+\|\s*error", txt)
        if err_line:
            idx = int(err_line.group(1)) - 1
        else:
            m = re.search(r"\|\s*(\d+)\s*\|\s*`([a-z_]+)`\s*\|\s*не вызывался", txt)
            idx = int(m.group(1)) - 1 if m else 8
        specs[k] = idx
    usable = [k for k, idx in specs.items() if idx in (5, 6)]
    rnd.shuffle(usable)
    for n, k in enumerate(usable[:60]):
        for _ in range(5):
            rows.append(traj_next(renders[k], rnd, n * 5 + len(rows), CHAIN[specs[k]]))
    for i in range(600):
        rows.append(r9_doc(rnd, i))
    for tool, lst in SHORT.items():
        for s in lst:
            assert not any(k in s.lower() for k in OWN_KW[tool]), (tool, s)
            exp = {"name": tool, "arguments": ARGS[tool]}
            rows.append({"id": f"aug2/r2/short/{tool}/{len(rows)}", "role": "r2_call", "source": "aug2", "prompt": contract + "\n\nНаблюдение: " + s, "target": j(exp),
                         "thought": f"Короткий запрос. Смысл: {T.TOOL_RU[tool]}. Инструмент — {tool}; аргументы: {j(ARGS[tool])}.",
                         "task": {"role": "r2_call", "expect": exp}})
    for s in SHORT_ABSTAIN_PLAIN + SHORT_ABSTAIN_HARD:
        for _ in range(10):
            hard = s in SHORT_ABSTAIN_HARD
            rows.append({"id": f"aug2/r2/shortabstain/{len(rows)}", "role": "r2_call", "source": "aug2", "prompt": contract + "\n\nНаблюдение: " + s, "target": "null",
                         "thought": ("Запрос изменяет состояние или пишет данные — вне закрытого набора. Отказываюсь: null." if hard else "Текстовое задание без инструмента. Отказываюсь: null."),
                         "task": {"role": "r2_call", "expect": {"name": None, "arguments": None}}})
    from slm.tokenizer import load_tokenizer, token_ids
    tok = load_tokenizer(ROOT / "artifacts/skeleton-32m-baseline/checkpoint-000902/tokenizer/tokenizer.json")
    bad = []
    for x in rows:
        if x["role"] == "r2_call":
            ok = (x["target"] == "null") if x["task"]["expect"]["name"] is None else (json.loads(x["target"]) == x["task"]["expect"])
        else:
            ok = S.verify(x["task"], x["target"], grammar, None)["ok"]
        if not ok or len(token_ids(tok, x["thought"])) > 128:
            bad.append(x["id"])
    assert not bad, bad[:5]
    rnd.shuffle(rows)
    s = "\n".join(j(x) for x in rows) + "\n"
    (T.OUT / "aug2_roles.jsonl").write_text(s, encoding="utf-8")
    info = {"built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "n": len(rows),
            "by_role": {r: sum(1 for x in rows if x["role"] == r) for r in ("r2_call", "r4_findings", "r9_contract")},
            "by_kind": {k: sum(1 for x in rows if f"/{k}/" in x["id"]) for k in ("r4", "traj", "r9", "r2")},
            "sha256": hashlib.sha256(s.encode()).hexdigest(), "verified": True, "dev_test_touched": False, "next_step_renders_used": len(usable[:60])}
    (T.OUT / "manifest_aug2.json").write_text(json.dumps(info, ensure_ascii=False, indent=1))
    print(json.dumps(info, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
