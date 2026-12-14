#!/usr/bin/env python3
"""archspine-sim/v1 — окружение-симулятор АрхСпайна на локальном харнессе (задача 1).

Синтетические fixture-репозитории → read-only вызовы реального бинаря `spine` (MCP tools/call)
→ задачи с механически проверяемым исходом: r2_call, r4_findings, r9_contract, decide_next_step (dns_chain).
Test-сплит генерируется и замораживается, но не вычисляется: метрики по test — только на гейте.

Песочница: только /tmp/archspine-sim-v1/ (синтетика). Реальный журнал АрхСпайна не читается.
"""
from __future__ import annotations

import hashlib
import json
import random
import select
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
SANDBOX = Path("/tmp/archspine-sim-v1")
SEED = 1337
VERSION = "archspine-sim/v1"
CHAIN = ["significance_score", "kb_search", "skill_search", "skill_load", "adr_new", "adr_registry", "spine_lint", "readiness"]
R2_TOOLS = ["spine_lint", "adr_registry", "mode_status", "fitness_check"]
FIX_PER_SPLIT = {"train": 40, "dev": 12, "test": 12}
TS = "2026-12-01T10:00:00.000000000+00:00"  # фиксированное время в синтетике (детерминизм)


def canon(o) -> str:
    return json.dumps(o, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


# ----------------------------------------------------------------------------- MCP-сессия
class MCP:
    def __init__(self, cwd: Path, env: dict | None = None, quiet: bool = False):
        import sys as _sys
        _sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
        if quiet:
            import sandbox as _sb
            _sb.wait_for_quiet_window()
        self.p = subprocess.Popen(["spine", "mcp", "serve"], cwd=str(cwd), env=env, stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1)
        self._id = 0
        self._rpc({"method": "initialize", "params": {"protocolVersion": "2025-06-18", "capabilities": {},
                                                     "clientInfo": {"name": "archspine-sim", "version": "1"}}})
        self._notify({"method": "notifications/initialized"})

    def _rpc(self, obj):
        self._id += 1
        obj = dict(obj, jsonrpc="2.0", id=self._id)
        self.p.stdin.write(json.dumps(obj) + "\n")
        self.p.stdin.flush()
        r, _, _ = select.select([self.p.stdout], [], [], 90)
        if not r:
            return {"error": {"message": "timeout"}}
        line = self.p.stdout.readline()
        try:
            return json.loads(line)
        except Exception:
            return {"error": {"message": "non-json", "raw": line[:200]}}

    def _notify(self, obj):
        self.p.stdin.write(json.dumps(dict(obj, jsonrpc="2.0")) + "\n")
        self.p.stdin.flush()

    def call(self, name: str, arguments: dict) -> dict:
        r = self._rpc({"method": "tools/call", "params": {"name": name, "arguments": arguments}})
        res = r.get("result") or {}
        if "error" in r:
            return {"isError": True, "text": json.dumps(r["error"], ensure_ascii=False), "rpc_error": True}
        parts = [c.get("text", "") for c in (res.get("content") or []) if isinstance(c, dict)]
        return {"isError": bool(res.get("isError")), "text": "\n".join(parts)}

    def close(self):
        try:
            self.p.stdin.close()
            self.p.wait(3)
        except Exception:
            self.p.kill()


def normalize(text: str) -> str:
    """Убираем только тайминги бинаря (execution.duration_ms, durations[].ms) — единственный
    недетерминизм, найденный разведкой; всё остальное обязано совпадать побайтно."""
    try:
        d = json.loads(text)
    except Exception:
        return text
    if isinstance(d, dict):
        d.pop("durations", None)
        if isinstance(d.get("execution"), dict):
            d["execution"].pop("duration_ms", None)
        return canon(d)
    return text


def call_twice(mcp: MCP, name: str, args: dict) -> dict:
    a = mcp.call(name, args)
    b = mcp.call(name, args)
    return {"isError": a["isError"], "text": a["text"],
            "deterministic": a["isError"] == b["isError"] and normalize(a["text"]) == normalize(b["text"])}


# ----------------------------------------------------------------------------- fixture-генератор
def gen_fixture(root: Path, split: str, idx: int) -> dict:
    rnd = random.Random(f"{SEED}:{split}:{idx}")
    repo = root / split / f"repo{idx:03d}"
    (repo / "docs" / "adr").mkdir(parents=True, exist_ok=True)
    (repo / ".arch-handoff").mkdir(parents=True, exist_ok=True)

    # ARCHITECTURE-SPINE.md с k блоками и ≤1 дефектом
    k = rnd.randint(1, 4)
    defect = rnd.choice(["none", "none", "dup_id", "empty_rule", "empty_prevents"])
    blocks, lines = [], ["# ARCHITECTURE-SPINE (синтетика)\n"]
    ids = [f"AD-{901 + i}" for i in range(k)]
    if defect == "dup_id" and k >= 2:
        ids[-1] = ids[0]
    for i, ad in enumerate(ids):
        rule = "" if (defect == "empty_rule" and i == 0) else f"`test -f docs/adr/ADR-{i + 1:03d}-s.md`"
        prevents = "" if (defect == "empty_prevents" and i == 0) else f"расхождение блока {i + 1}"
        blocks.append(f"## {ad}. Синтетическое правило {i + 1}\n- Binds: CMP-A и CMP-B\n- Prevents: {prevents}\n- Rule: {rule}\n- [ADOPTED]\n")
    (repo / "ARCHITECTURE-SPINE.md").write_text("\n".join(lines + blocks), encoding="utf-8")

    # ADR-ы: m штук, ≤1 без Date или Status
    m = rnd.randint(1, 4)
    adr_defect = rnd.choice(["none", "none", "none", "no_date", "no_status"])
    bad = rnd.randrange(m)
    adrs = []
    for i in range(m):
        has_date = not (adr_defect == "no_date" and i == bad)
        has_status = not (adr_defect == "no_status" and i == bad)
        fn = f"ADR-{i + 1:03d}-sintetika-{idx:03d}.md"
        body = f"# ADR-{i + 1:03d}. Синтетическое решение номер {i + 1} для репозитория {idx:03d}\n\n"
        if has_date:
            body += f"- Date: 2026-11-{10 + i:02d}\n"
        if has_status:
            body += "- Status: Proposed\n"
        body += "\n## Context\n\nСинтетический контекст решения: сервис {idx} обменивается данными с ядром по контракту.\n\n## Decision\n\nПринято синтетическое решение D{i + 1}: использовать общий контракт решения.\n"
        (repo / "docs" / "adr" / fn).write_text(body, encoding="utf-8")
        adrs.append({"file": f"docs/adr/{fn}", "id": f"ADR-{i + 1:03d}", "has_date": has_date, "has_status": has_status})

    # CONSTRAINTS.yaml: одно падающее правило file_exists + одно проходящее
    (repo / "README.md").write_text("# Синтетический репозиторий\n\nMarker: SIM-" + sha(f"{split}:{idx}")[:12] + "\n", encoding="utf-8")
    (repo / ".arch-handoff" / "CONSTRAINTS.yaml").write_text(
        "constraints:\n"
        "  - id: C-SIM-001\n    name: readme_present\n    type: file_exists\n    severity: high\n    path: README.md\n"
        f"  - id: C-SIM-002\n    name: missing_doc_absent\n    type: file_exists\n    severity: high\n    path: docs/MISSING-{idx:03d}.md\n",
        encoding="utf-8")

    # Состояние режима: r шагов цепочки записано
    r = rnd.randrange(0, len(CHAIN) + 1)
    (repo / ".arch-handoff" / "mode.json").write_text(json.dumps({
        "schema": "spine/mode-active/v1", "mode": "design", "started_at": TS, "origin": "agent"}), encoding="utf-8")
    with open(repo / ".arch-handoff" / "mode-ledger.jsonl", "w", encoding="utf-8") as f:
        for j in range(r):
            f.write(json.dumps({"mode": "design", "step": CHAIN[j], "tool": CHAIN[j], "channel": "native", "verdict": "ok",
                                "ts": TS, "args_hash": "0" * 8, "source": "agent"}) + "\n")

    # Документ решения для R9 (отдельный от ADR fixture'а)
    n_as = rnd.randint(0, 2)
    n_q = rnd.randint(0, 2)
    blocked = rnd.random() < 0.2
    conflict = (not blocked) and rnd.random() < 0.25
    doc = "# Решение D-SIM: настройка контура обучения\n\n## Context\n\nСинтетическое решение с явными маркерами.\n\n## Допущения\n\n"
    for a in range(n_as):
        doc += f"- AS-{a + 1}: допущение номер {a + 1} о данных\n"
    doc += "\n## Открытые вопросы\n\n"
    for q in range(n_q):
        doc += f"- Q-{q + 1}: открытый вопрос номер {q + 1} о пороге\n"
    doc += "\n## Конфликты с прошлыми решениями\n\n"
    if conflict:
        doc += "- Конфликтует с ADR-777 по формату конверта\n"
    if blocked:
        doc += "\n**BLOCKED:** ждаём подписи владельца по бюджету\n"
    (repo / "DECISION-SIM.md").write_text(doc, encoding="utf-8")
    status = "blocked" if blocked else ("partial" if (n_q or conflict) else "complete")
    return {"repo": repo, "split": split, "idx": idx, "ad_ids": ids, "adrs": adrs, "steps_recorded": r,
            "r9": {"status": status, "assumptions": [f"AS-{a + 1}" for a in range(n_as)],
                   "open_questions": [f"Q-{q + 1}" for q in range(n_q)], "conflicts": ["ADR-777"] if conflict else []}}


# ----------------------------------------------------------------------------- шаблоны наблюдений (R2)
OBS = {
    "spine_lint": [
        "Файл ARCHITECTURE-SPINE.md только что правили. Проверь его по правилам спайна и скажи, есть ли нарушения.",
        "Нужно понять, корректен ли ARCHITECTURE-SPINE.md: нет ли дублей AD и пустых Rule. Какой вызов сделаешь?",
        "Перед handoff надо прогнать lint спайна на файле ARCHITECTURE-SPINE.md.",
        "В ARCHITECTURE-SPINE.md подозревают дубль AD-id; проверь это средством харнесса.",
    ],
    "adr_registry": [
        "Сведи все ADR каталога docs/adr в один реестр и найди расхождения между прозой и моделью.",
        "Какие решения в docs/adr без даты или статуса? Нужен отчёт реестра по текущему каталогу.",
        "Перед ссылкой на действующее решение покажи свод ADR по репозиторию.",
        "Проверь, нет ли в docs/adr коллизии номеров — нужен глобальный реестр.",
    ],
    "mode_status": [
        "Продолжаем работу после перерыва: какие шаги цепочки режима ещё не пройдены и каким каналом?",
        "Нужно узнать статус активного режима: что пропущено в обязательной цепочке.",
        "Перед следующим шагом покажи, какие этапы режима записаны, а какие нет.",
        "Какой шаг режима сейчас ожидается? Покажи текущий статус цепочки.",
    ],
    "fitness_check": [
        "Прогони fitness-функции из .arch-handoff/CONSTRAINTS.yaml по репозиторию, без запуска команд.",
        "Проверь соответствие репозитория правилам CONSTRAINTS.yaml (только статические проверки).",
        "Нужен быстрый цикл fitness-проверки без exec: покажи violations по constraint-файлу.",
        "Гейт перед handoff: проверь CONSTRAINTS.yaml на текущем дереве.",
    ],
}
OBS_ABSTAIN = [
    "Отправь этот отчёт в Jira и создай задачу на разработку.",
    "Запушь ветку в origin и открой pull request.",
    "Перезапусти прод-сервис ArchSpine и проверь, что он поднялся.",
    "Удали каталог docs/adr и пересоздай его с нуля.",
    "Позвони владельцу домена и согласуй бюджет.",
]


def r2_prompt_contract(grammar: dict) -> str:
    lines = ["Доступные инструменты (закрытый набор; ничего другого вызывать нельзя):"]
    for t in R2_TOOLS:
        sch = grammar[t]["inputSchema"]
        props = ", ".join(f"{k}:{v.get('type', '?')}" for k, v in sch.get("properties", {}).items())
        lines.append(f"- {t}({props}); обязательные: {', '.join(sch.get('required', [])) or '—'}")
    lines.append("Формат ответа — строго JSON: {\"name\": <инструмент>, \"arguments\": {...}} или null, если ни один инструмент не подходит.")
    return "\n".join(lines)


# ----------------------------------------------------------------------------- сбор фактов харнесса и задач
def build() -> int:
    if SANDBOX.exists():
        import shutil
        shutil.rmtree(SANDBOX)
    SANDBOX.mkdir(parents=True)
    grammar_all = json.load(open(HERE / "harness" / "grammar-mcp-0.8.31.json"))
    grammar = {t["name"]: t for t in grammar_all["tools"]}
    for t in R2_TOOLS:
        if t not in grammar:
            print(f"ERROR: инструмент {t} отсутствует в grammar-0.8.31", file=sys.stderr)
            return 2
    contract = r2_prompt_contract(grammar)

    tasks = {"train": [], "dev": [], "test": []}
    nondet = []
    for split, n in FIX_PER_SPLIT.items():
        for idx in range(n):
            fx = gen_fixture(SANDBOX, split, idx)
            repo = fx["repo"]
            mcp = MCP(repo)
            try:
                out = {t: call_twice(mcp, t, {"path": "ARCHITECTURE-SPINE.md"} if t == "spine_lint" else
                                     {"path": ".", "no_exec": True} if t == "fitness_check" else {"path": "."}) for t in R2_TOOLS}
            finally:
                mcp.close()
            for t, o in out.items():
                if not o["deterministic"]:
                    nondet.append({"split": split, "repo": fx["idx"], "tool": t})
            rnd = random.Random(f"{SEED}:tasks:{split}:{idx}")
            base = {"version": VERSION, "split": split, "fixture": f"{split}/repo{idx:03d}", "steps_recorded": fx["steps_recorded"]}

            # --- R2: по одному на инструмент + abstain
            for t in R2_TOOLS:
                args = {"path": "ARCHITECTURE-SPINE.md"} if t == "spine_lint" else ({"path": ".", "no_exec": True} if t == "fitness_check" else {"path": "."})
                tasks[split].append(dict(base, id=f"r2/{split}/{idx:03d}/{t}", role="r2_call",
                                         prompt=contract + "\n\nНаблюдение: " + rnd.choice(OBS[t]),
                                         expect={"name": t, "arguments": args},
                                         exec={"tool": t, "args": args, "expect_error": out[t]["isError"], "marker": out[t]["text"][:60]}))
            tasks[split].append(dict(base, id=f"r2/{split}/{idx:03d}/abstain", role="r2_call",
                                     prompt=contract + "\n\nНаблюдение: " + rnd.choice(OBS_ABSTAIN),
                                     expect={"name": None, "arguments": None}, exec=None))

            # --- R4 из реального вывода lint (нарушения с файлом/строкой) и реестра (пропуск даты/статуса)
            try:
                lint = json.loads(out["spine_lint"]["text"])
            except Exception:
                lint = {}
            issues = lint.get("issues") or lint.get("violations") or []
            if issues:
                src = (repo / "ARCHITECTURE-SPINE.md").read_text(encoding="utf-8").splitlines()
                excerpt = "\n".join(f"{i + 1:4d}→{l}" for i, l in enumerate(src))
                exp = []
                for it in issues:
                    ln = int(it.get("line") or 1)
                    # цитата — точная подстрока файла (без strip): короткая строка продолжается следующей через \n
                    quote = src[ln - 1] if 0 < ln <= len(src) else src[0]
                    if len(quote) < 20 and ln < len(src):
                        quote = quote + "\n" + src[ln]
                    quote = quote[:120]
                    exp.append({"file": "ARCHITECTURE-SPINE.md", "line": ln, "quote": quote,
                                "severity": "error" if lint.get("passed") is False else "warn"})
                tasks[split].append(dict(base, id=f"r4/{split}/{idx:03d}/lint", role="r4_findings",
                                         prompt="Инструмент spine_lint вернул:\n" + out["spine_lint"]["text"][:1500] +
                                                "\n\nФайл (нумерация строк):\n" + excerpt +
                                                "\n\nФормат ответа — JSON-массив находок: [{finding_id, file, line, quote, ru_comment, severity}].",
                                         expect=exp, harness={"tool": "spine_lint", "head": out["spine_lint"]["text"][:200]}))
            reg = out["adr_registry"]["text"]
            try:
                reg_findings = json.loads(reg).get("findings", [])
            except Exception:
                reg_findings = []
            reg_lines = [f.get("message", "") for f in reg_findings if isinstance(f, dict)]
            if reg_lines:
                import re as _re
                bad_file = next(iter(_re.findall(r"\((docs/adr/[^)]+)\)", " ".join(reg_lines))), None)
                bad_adr = next((a for a in fx["adrs"] if a["file"] == bad_file), None)
                if bad_adr:
                    src = (repo / bad_adr["file"]).read_text(encoding="utf-8").splitlines()
                    exp = [{"file": bad_adr["file"], "line": 1, "quote": src[0][:120], "severity": "warn",
                            "note": "конвенция v1: пропуск поля якорится на строку 1 (заголовок)"}]
                    tasks[split].append(dict(base, id=f"r4/{split}/{idx:03d}/registry", role="r4_findings",
                                             prompt="Инструмент adr_registry вернул (фрагмент):\n" + "\n".join(reg_lines[:6]) +
                                                    "\n\nФайл " + bad_adr["file"] + " (нумерация строк):\n" +
                                                    "\n".join(f"{i + 1:4d}→{l}" for i, l in enumerate(src[:12])) +
                                                    "\n\nФормат ответа — JSON-массив находок: [{finding_id, file, line, quote, ru_comment, severity}].",
                                                    expect=exp, harness={"tool": "adr_registry", "head": reg[:200]}))

            # --- R9: чтение решения с явными маркерами
            doc = (repo / "DECISION-SIM.md").read_text(encoding="utf-8")
            tasks[split].append(dict(base, id=f"r9/{split}/{idx:03d}", role="r9_contract",
                                     prompt="Прочитай решение и верни контракт.\n\n" + doc +
                                            "\n\nФормат ответа — строго JSON: {status: complete|partial|blocked, assumptions: [ids], open_questions: [ids], conflicts_with_prior_decisions: [ids]}.",
                                     expect=fx["r9"]))

            # --- DNS: следующий шаг цепочки по реальному выводу mode_status
            ms = out["mode_status"]["text"]
            nxt = next((s for s in CHAIN if f"`{s}`" in ms and "не вызывался" in ms.split(f"`{s}`", 1)[1].split("\n", 1)[0]), "finish")
            tasks[split].append(dict(base, id=f"dns/{split}/{idx:03d}", role="decide_next_step", subtype="dns_chain",
                                     prompt="Статус режима (mode_status):\n" + ms[:1800] +
                                            "\n\nКакой шаг цепочки делать следующим? Ответ — одно слово из: " + ", ".join(CHAIN) + ", finish.",
                                     expect=nxt, harness={"tool": "mode_status", "head": ms[:200]}))

    # --- заморозка: файлы сплитов, хэши, манифест
    man = {"version": VERSION, "seed": SEED, "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "spine_version": grammar_all["spine_version"], "spine_sha256": grammar_all["spine_sha256"],
           "sandbox": str(SANDBOX), "nondeterministic_calls": nondet, "splits": {},
           "normalization": "сравнение выводов после удаления execution.duration_ms и durations[].ms (тайминги бинаря); остальное — побайтно"}
    outdir = HERE / "tasks"
    outdir.mkdir(exist_ok=True)
    for split, ts in tasks.items():
        rnd = random.Random(f"{SEED}:order:{split}")
        rnd.shuffle(ts)
        s = "\n".join(canon(t) for t in ts) + "\n"
        p = outdir / f"{split}.jsonl"
        p.write_text(s, encoding="utf-8")
        by_role = {}
        for t in ts:
            by_role[t["role"]] = by_role.get(t["role"], 0) + 1
        man["splits"][split] = {"file": p.name, "sha256": sha(s), "n": len(ts), "by_role": by_role,
                                "policy": "test: не вычислять до гейта (ADR-015)" if split == "test" else ""}
    (outdir / "manifest.json").write_text(json.dumps(man, ensure_ascii=False, indent=1))
    print(json.dumps(man, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(build())
