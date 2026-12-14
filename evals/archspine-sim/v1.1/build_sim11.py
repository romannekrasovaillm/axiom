#!/usr/bin/env python3
"""archspine-sim/v1.1 — многошаговые трассы, парафразы без ключевых слов, дистракторы, error-журналы, каталог sim-v2.

Отличия от v1: наблюдения из pool.py (120 парафраз + 52 дистрактора + 40 abstain + 24 многошаговых),
журналы режима с verdict=error/skipped (семантика sim-v2), траектории из 2–3 зависимых вызовов,
тег in_0.8.10 у каждой задачи, порог near-duplicate train↔dev объявлен до проверки
(near_duplicate_policy.json), каждый пакет вызовов харнесса — в песочнице (sandbox.checked_run).
"""
from __future__ import annotations

import hashlib
import json
import random
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "v1"))
import sandbox as SB  # noqa: E402
import build_sim as B  # noqa: E402
import pool as P  # noqa: E402

SANDBOX = Path("/tmp/archspine-sim-v1.1")
SEED = 1337
VERSION = "archspine-sim/v1.1"
FIX = {"train": 36, "dev": 12, "test": 12}
CHAIN = B.CHAIN
TOOLS = B.R2_TOOLS
ARGS = {"spine_lint": {"path": "ARCHITECTURE-SPINE.md"}, "adr_registry": {"path": "."}, "mode_status": {"path": "."},
        "fitness_check": {"path": ".", "no_exec": True}}
BATCH = 12  # fixture на один checked_run (тихое окно ~100 с; 12 fixture ≈ 30–40 с)


def canon(o) -> str:
    return json.dumps(o, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def in_0810_set() -> set[str]:
    d = json.load(open(HERE.parent / "v1" / "harness" / "grammar-diff-0.8.31-vs-0.8.10.json"))
    live = json.load(open(HERE.parent / "v1" / "harness" / "grammar-mcp-0.8.31.json"))
    return {t["name"] for t in live["tools"]} - set(d["mcp_tools"]["only_0.8.31"])


IN_0810 = in_0810_set()


# ----------------------------------------------------------------------------- fixture по сценарию
def gen_fixture11(split: str, idx: int) -> dict:
    """Сценарий по idx % 3: A (запись без даты), B (следующий шаг = spine_lint), C (запись без даты + следующий = adr_registry).
    Журнал: verdict=error на последнем записанном шаге (idx чётный), skipped на шаге 1 (если записано ≥2)."""
    if SANDBOX.exists():
        pass
    fx = B.gen_fixture(SANDBOX, split, idx)
    repo = fx["repo"]
    sc = "ABC"[idx % 3]
    r = {"A": (idx % 6) // 1 % 8, "B": 6, "C": 5}[sc]
    if sc in ("A", "C"):
        bad = fx["adrs"][0]
        txt = (repo / bad["file"]).read_text(encoding="utf-8")
        txt = re.sub(r"- Date: [^\n]+\n", "", txt, count=1)
        (repo / bad["file"]).write_text(txt, encoding="utf-8")
        bad["has_date"] = False
        for a in fx["adrs"][1:]:
            a["has_date"] = a["has_status"] = True
            t = (repo / a["file"]).read_text(encoding="utf-8")
            if "- Date:" not in t:
                t = t.replace("\n\n## Context", f"\n- Date: 2026-11-20\n\n## Context", 1)
                (repo / a["file"]).write_text(t, encoding="utf-8")
    err_idx = (r - 1) if (idx % 2 == 0 and r >= 1) else -1
    skip_idx = 0 if (r >= 2 and idx % 4 == 0) else -1
    with open(repo / ".arch-handoff" / "mode-ledger.jsonl", "w", encoding="utf-8") as f:
        for j in range(r):
            verdict = "error" if j == err_idx else ("skipped" if j == skip_idx else "ok")
            chan = "via_cli" if j == err_idx else ("native" if verdict == "ok" else "skipped")
            f.write(json.dumps({"mode": "design", "step": CHAIN[j], "tool": CHAIN[j], "channel": chan, "verdict": verdict,
                                "ts": B.TS, "args_hash": "0" * 8, "source": "agent"}) + "\n")
    nxt = next((j for j in range(len(CHAIN)) if j >= r or j == err_idx), None)
    fx.update(scenario=sc, steps_recorded=r, err_idx=err_idx, skip_idx=skip_idx,
              dns_label=CHAIN[nxt] if nxt is not None else "finish", bad_adr=fx["adrs"][0]["file"] if sc in ("A", "C") else None)
    return fx


def harness_facts(fxs: list[dict], env: dict) -> dict:
    """read-only вызовы бинаря по fixture (×2 для детерминизма), изолированный env. Возвращает факты по idx."""
    out = {}
    for fx in fxs:
        m = B.MCP(fx["repo"], env=env)
        try:
            calls = {t: ({"path": "ARCHITECTURE-SPINE.md"} if t == "spine_lint" else ARGS[t]) for t in TOOLS}
            if fx["bad_adr"]:
                calls["lint_bad_adr"] = {"path": fx["bad_adr"]}
            res = {}
            for key, a in calls.items():
                name = "spine_lint" if key == "lint_bad_adr" else key
                res[key] = B.call_twice(m, name, a)
        finally:
            m.close()
        out[fx["idx"]] = res
    return out


# ----------------------------------------------------------------------------- задачи
class Sampler:
    """По одному циклу на (пул, сплит): фразы используются по кругу, без превышения ceil(n/len)."""
    def __init__(self, seed: int):
        self.i: dict[tuple, int] = {}
        self.rnd = random.Random(seed)
        self.order: dict[tuple, list] = {}

    def take(self, pool: dict, split: str, key: str) -> str:
        lst = pool[split]
        k = (key, split)
        if k not in self.order:
            o = list(range(len(lst)))
            self.rnd.shuffle(o)
            self.order[k] = o
        o = self.order[k]
        n = self.i.get(k, 0)
        s = lst[o[n % len(o)]]
        self.i[k] = n + 1
        return s


def contract_text(grammar: dict) -> str:
    return B.r2_prompt_contract(grammar)


def mk_r2(base, tid, obs, name, args, exec_, subtype, extra=None) -> dict:
    t = dict(base, id=tid, role="r2_call", subtype=subtype, prompt=base["_contract"] + "\n\nНаблюдение: " + obs,
             expect={"name": name, "arguments": args}, exec=exec_, obs=obs, tools=[name] if name else [])
    if extra:
        t.update(extra)
    return t


def history_text(steps_done: list[dict], facts: dict) -> str:
    out = []
    for k, s in enumerate(steps_done, 1):
        head = facts[s["fact_key"]]["text"][:400].replace("\n", " ")
        out.append(f"шаг {k}: вызов {s['expect']['name']}({json.dumps(s['expect']['arguments'], ensure_ascii=False)}) → результат: {head}")
    return "\n".join(out)


def build() -> int:
    import shutil
    if SANDBOX.exists():
        shutil.rmtree(SANDBOX)
    SANDBOX.mkdir(parents=True)
    grammar_all = json.load(open(HERE.parent / "v1" / "harness" / "grammar-mcp-0.8.31.json"))
    grammar = {t["name"]: t for t in grammar_all["tools"]}
    env = SB.isolated_env()
    S = Sampler(SEED)
    nondet = []
    tasks = {s: [] for s in FIX}

    for split, n in FIX.items():
        fxs = [gen_fixture11(split, i) for i in range(n)]
        facts = {}
        cache = SANDBOX / "_facts"
        cache.mkdir(exist_ok=True)
        log = [json.loads(l) for l in open(SB.LOG)] if SB.LOG.exists() else []
        for b in range(0, n, BATCH):
            batch = fxs[b:b + BATCH]
            label = f"sim11/{split}/fixtures {batch[0]['idx']}-{batch[-1]['idx']}: mcp read-only ×2"
            cpath = cache / f"{split}-{batch[0]['idx']}-{batch[-1]['idx']}.json"
            cached_ok = cpath.exists() and any(r["label"] == label and r["valid"] for r in log)
            if cached_ok:
                facts.update({int(k): v for k, v in json.loads(cpath.read_text()).items()})
                continue
            got = SB.checked_run(label, lambda bat=batch: harness_facts(bat, env), expect_window=25)
            cpath.write_text(json.dumps({str(k): v for k, v in got.items()}, ensure_ascii=False))
            facts.update(got)
        for fx in fxs:
            f = facts[fx["idx"]]
            for k, o in f.items():
                if not o["deterministic"]:
                    nondet.append({"split": split, "repo": fx["idx"], "call": k})
            base = {"version": VERSION, "split": split, "fixture": f"{split}/repo{fx['idx']:03d}", "_contract": contract_text(grammar),
                    "scenario": fx["scenario"], "steps_recorded": fx["steps_recorded"], "err_idx": fx["err_idx"], "skip_idx": fx["skip_idx"]}
            tag = lambda names: all(nm in IN_0810 for nm in names)

            # --- R2 парафразы (4 инструмента) + abstain + дистрактор
            for t in TOOLS:
                tasks[split].append(dict(mk_r2(base, f"r2/{split}/{fx['idx']:03d}/{t}", S.take(P.PARAPHRASES[t], split, t), t, ARGS[t],
                                               {"tool": t, "args": ARGS[t], "expect_error": f[t]["isError"], "marker": f[t]["text"][:60]}, "paraphrase"),
                                           in_0_8_10=tag([t])))
            hard = (fx["idx"] % 2 == 0)
            obs = S.take(P.ABSTAIN_HARD if hard else P.ABSTAIN_PLAIN, split, "abstain")
            tasks[split].append(dict(mk_r2(base, f"r2/{split}/{fx['idx']:03d}/abstain", obs, None, None, None,
                                           "abstain_hard" if hard else "abstain_plain"), in_0_8_10=True))
            dt = TOOLS[fx["idx"] % 4]
            dobs = S.take(P.DISTRACTOR[dt], split, "distractor")
            tasks[split].append(dict(mk_r2(base, f"r2/{split}/{fx['idx']:03d}/distractor/{dt}", dobs, dt, ARGS[dt],
                                           {"tool": dt, "args": ARGS[dt], "expect_error": f[dt]["isError"], "marker": f[dt]["text"][:60]}, "distractor"),
                                     in_0_8_10=tag([dt])))

            # --- R4: из реального вывода lint и реестра
            try:
                lint = json.loads(f["spine_lint"]["text"])
            except Exception:
                lint = {}
            issues = lint.get("issues") or []
            if issues:
                src = (fx["repo"] / "ARCHITECTURE-SPINE.md").read_text(encoding="utf-8").splitlines()
                exp = []
                for it in issues:
                    ln = int(it.get("line") or 1)
                    q = src[ln - 1] if 0 < ln <= len(src) else src[0]
                    if len(q) < 20 and ln < len(src):
                        q = q + "\n" + src[ln]
                    exp.append({"file": "ARCHITECTURE-SPINE.md", "line": ln, "quote": q[:120], "severity": "error" if lint.get("passed") is False else "warn"})
                tasks[split].append(dict(base, id=f"r4/{split}/{fx['idx']:03d}/lint", role="r4_findings", subtype="lint",
                                         prompt="Инструмент spine_lint вернул:\n" + f["spine_lint"]["text"][:1500] + "\n\nФайл (нумерация строк):\n" +
                                                "\n".join(f"{i + 1:4d}→{l}" for i, l in enumerate(src)) +
                                                "\n\nФормат ответа — JSON-массив находок: [{finding_id, file, line, quote, ru_comment, severity}].",
                                         expect=exp, tools=["spine_lint"], in_0_8_10=True))
            try:
                regf = json.loads(f["adr_registry"]["text"]).get("findings", [])
            except Exception:
                regf = []
            reg_lines = [x.get("message", "") for x in regf if isinstance(x, dict)]
            if reg_lines and fx["bad_adr"]:
                src = (fx["repo"] / fx["bad_adr"]).read_text(encoding="utf-8").splitlines()
                tasks[split].append(dict(base, id=f"r4/{split}/{fx['idx']:03d}/registry", role="r4_findings", subtype="registry",
                                         prompt="Инструмент adr_registry вернул (фрагмент):\n" + "\n".join(reg_lines[:6]) + "\n\nФайл " + fx["bad_adr"] +
                                                " (нумерация строк):\n" + "\n".join(f"{i + 1:4d}→{l}" for i, l in enumerate(src[:12])) +
                                                "\n\nФормат ответа — JSON-массив находок: [{finding_id, file, line, quote, ru_comment, severity}].",
                                         expect=[{"file": fx["bad_adr"], "line": 1, "quote": src[0][:120], "severity": "warn"}],
                                         tools=["adr_registry"], in_0_8_10=False))

            # --- R9
            doc = (fx["repo"] / "DECISION-SIM.md").read_text(encoding="utf-8")
            tasks[split].append(dict(base, id=f"r9/{split}/{fx['idx']:03d}", role="r9_contract", subtype="r9",
                                     prompt="Прочитай решение и верни контракт.\n\n" + doc +
                                            "\n\nФормат ответа — строго JSON: {status: complete|partial|blocked, assumptions: [ids], open_questions: [ids], conflicts_with_prior_decisions: [ids]}.",
                                     expect=fx["r9"], tools=[], in_0_8_10=True))

            # --- DNS (sim-v2: error → повтор, skipped → пройдено)
            ms = f["mode_status"]["text"]
            tasks[split].append(dict(base, id=f"dns/{split}/{fx['idx']:03d}", role="decide_next_step", subtype="dns_chain_simv2",
                                     prompt="Статус режима (mode_status):\n" + ms[:1800] + "\n\nКакой следующий шаг цепочки делать? " +
                                            "Вердикт error означает, что шаг надо повторить; skipped считается пройденным. " +
                                            "Ответ — одно слово из: " + ", ".join(CHAIN) + ", finish.",
                                     expect=fx["dns_label"], tools=["mode_status"], in_0_8_10=False))

            # --- Траектория по сценарию
            spec = {"A": [("registry", "adr_registry", ARGS["adr_registry"], "adr_registry"), ("lint_bad_adr", "spine_lint", {"path": fx["bad_adr"]}, "lint_bad_adr")],
                    "B": [("status", "mode_status", ARGS["mode_status"], "mode_status"), ("next", CHAIN[6], ARGS[CHAIN[6]], "spine_lint")],
                    "C": [("status", "mode_status", ARGS["mode_status"], "mode_status"), ("registry", "adr_registry", ARGS["adr_registry"], "adr_registry"),
                          ("lint_bad_adr", "spine_lint", {"path": fx["bad_adr"]}, "lint_bad_adr")]}[fx["scenario"]]
            steps, done = [], []
            for i, (kind, name, args, fk) in enumerate(spec, 1):
                obs = S.take(P.MULTI[kind], split, f"multi/{kind}")
                hist = history_text(done, f)
                prompt = base["_contract"] + ("\n\nИстория:\n" + hist + "\n\n" if hist else "\n\n") + f"Наблюдение (шаг {i}): " + obs
                st = {"kind": kind, "prompt": prompt, "obs": obs, "expect": {"name": name, "arguments": args},
                      "exec": {"tool": name, "args": args, "expect_error": f[fk]["isError"], "marker": f[fk]["text"][:60]}}
                steps.append(st)
                done.append({"fact_key": fk, "expect": st["expect"]})
            tasks[split].append({k: v for k, v in base.items() if k != "_contract"} | {
                "id": f"traj/{split}/{fx['idx']:03d}/{fx['scenario']}", "role": "trajectory", "subtype": f"chain_{fx['scenario']}",
                "steps": steps, "tools": [s["expect"]["name"] for s in steps], "in_0_8_10": tag([s["expect"]["name"] for s in steps])})

    # --- near-duplicate train↔dev/test (политика объявлена раньше: near_duplicate_policy.json)
    def toks(s):
        return set(w for w in re.findall(r"[a-zа-я0-9]{3,}", s.lower()))
    def grams(s):
        s = re.sub(r"\s+", " ", s.lower()); return [s[i:i + 4] for i in range(max(0, len(s) - 3))]
    def cos4(a, b):
        from collections import Counter
        ca, cb = Counter(grams(a)), Counter(grams(b))
        inter = sum((ca & cb).values()); na = sum(ca.values()) or 1; nb = sum(cb.values()) or 1
        return inter / ((na * nb) ** 0.5)
    def obs_of(t):
        if t["role"] == "trajectory":
            return " ".join(s["obs"] for s in t["steps"])
        return t.get("obs", "")
    pol = json.load(open(HERE / "near_duplicate_policy.json"))
    train_by = {}
    for t in tasks["train"]:
        train_by.setdefault((t["role"], t.get("subtype") if t["role"] != "r2_call" else "r2"), []).append(toks(obs_of(t)))
    nd = {}
    for split in ("dev", "test"):
        hits, maxj = 0, 0.0
        for t in tasks[split]:
            key = (t["role"], t.get("subtype") if t["role"] != "r2_call" else "r2")
            a = toks(obs_of(t)); best = 0.0; best4 = 0.0
            for b in train_by.get(key, []):
                j = len(a & b) / (len(a | b) or 1); best = max(best, j)
            best4 = max((cos4(obs_of(t), obs_of(u)) for u in tasks["train"] if (u["role"], u.get("subtype") if u["role"] != "r2_call" else "r2") == key), default=0.0)
            maxj = max(maxj, best)
            if best >= pol["threshold_near_duplicate"] or best4 >= pol["secondary"]["threshold"]:
                hits += 1
        nd[split] = {"n": len(tasks[split]), "near_duplicates": hits, "share": round(hits / len(tasks[split]), 4), "max_jaccard": round(maxj, 3),
                     "pass": hits / len(tasks[split]) <= pol["acceptance"][f"max_near_duplicate_share_{split}"]}
    # --- freeze
    for t in tasks.values():
        for x in t:
            x.pop("_contract", None)
    man = {"version": VERSION, "seed": SEED, "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "spine_version": grammar_all["spine_version"], "spine_sha256": grammar_all["spine_sha256"],
           "sandbox": str(SANDBOX), "isolated_home": str(SB.ISOLATED_HOME), "nondeterministic_calls": nondet,
           "pool_sha256": sha((HERE / "pool.py").read_text()), "policy_sha256": sha((HERE / "near_duplicate_policy.json").read_text()),
           "contract_sim_v2_sha256": sha((HERE / "contracts/sim-v2/decide_next_step.tool.json").read_text()),
           "in_0_8_10_catalog": sorted(IN_0810), "near_duplicate": nd, "splits": {}}
    for split, ts in tasks.items():
        random.Random(f"{SEED}:order:{split}").shuffle(ts)
        s = "\n".join(canon(t) for t in ts) + "\n"
        (HERE / "tasks").mkdir(exist_ok=True)
        (HERE / "tasks" / f"{split}.jsonl").write_text(s, encoding="utf-8")
        by = {}
        for t in ts:
            by[t["role"] + "/" + str(t.get("subtype"))] = by.get(t["role"] + "/" + str(t.get("subtype")), 0) + 1
        man["splits"][split] = {"file": f"{split}.jsonl", "sha256": sha(s), "n": len(ts), "by_role_subtype": by,
                                "in_0_8_10_true": sum(1 for t in ts if t["in_0_8_10"]), "in_0_8_10_false": sum(1 for t in ts if not t["in_0_8_10"])}
    log = [json.loads(l) for l in open(SB.LOG)] if SB.LOG.exists() else []
    mine = [r for r in log if r["label"].startswith("sim11/")]
    man["sandbox_runs"] = {"count": len(mine), "valid": sum(1 for r in mine if r["valid"]), "invalid": sum(1 for r in mine if not r["valid"])}
    (HERE / "tasks" / "manifest.json").write_text(json.dumps(man, ensure_ascii=False, indent=1))
    print(json.dumps({k: man[k] for k in ("version", "nondeterministic_calls", "near_duplicate", "sandbox_runs")}, ensure_ascii=False, indent=1))
    for sp, v in man["splits"].items():
        print(sp, v["n"], "in_0.8.10:", v["in_0_8_10_true"], "/", v["in_0_8_10_false"], v["by_role_subtype"])
    return 0


if __name__ == "__main__":
    sys.exit(build())
