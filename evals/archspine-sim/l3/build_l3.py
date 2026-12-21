#!/usr/bin/env python3
"""L3-набор роутера: новые формулировки наблюдений (observations_l3.yaml) + контракт промпта из build_sim
(тот же каталог инструментов и формат «Наблюдение:», чтобы измерять навык выбора, а не устойчивость к формату).

Что делает:
  1. собирает задачи r2_call (4 инструмента + abstain + distractor + 4 «двухшаговых» с явным первым шагом);
  2. gold-check: верификатор sim.verify принимает золотой вызов каждой строки (иначе — код 3);
  3. near-dup к SFT-файлам по тексту наблюдения (5-граммы, ≥0.5 — near-dup): требование ≤ 10 % на группу;
  4. пишет tasks_l3.jsonl и manifest.json (sha256 yaml и tasks, счётчики).

  python3 evals/archspine-sim/l3/build_l3.py
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
V1 = HERE.parent / "v1"
REPO = V1.parent.parent
sys.path.insert(0, str(V1))
import yaml  # noqa: E402

import build_sim as B  # noqa: E402
import sim as S  # noqa: E402

SFT_FILES = ["sft_train_clean.jsonl", "abstain_train_clean.jsonl", "r4_extra_clean.jsonl", "abstain_ext_train.jsonl",
             "abstain_ext_train_v2.jsonl", "abstain_hard_replay.jsonl"]


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def ngrams(text: str, n: int = 5):
    toks = re.findall(r"\w+", text.lower())
    return {" ".join(toks[i:i + n]) for i in range(max(len(toks) - n + 1, 0))}


def task_part(prompt: str) -> str:
    i = prompt.find("Наблюдение:")
    return prompt[i + len("Наблюдение:"):].strip() if i >= 0 else prompt.strip()


def sft_grams() -> set:
    g = set()
    for f in SFT_FILES:
        p = REPO / "training/data" / f
        if p.exists():
            for line in open(p, encoding="utf-8"):
                if line.strip():
                    g |= ngrams(task_part(json.loads(line).get("prompt") or ""))
    return g


def _obs_text(x) -> str:
    """YAML превращает «ключ: значение» внутри элемента списка в mapping — возвращаем исходную строку."""
    if isinstance(x, dict):
        return ": ".join(f"{k}: {v}" if v is not None else str(k) for k, v in x.items())
    return str(x)


def main() -> int:
    banks = yaml.safe_load((HERE / "observations_l3.yaml").read_text(encoding="utf-8"))
    for spec in banks["tools"].values():
        spec["obs"] = [_obs_text(o) for o in spec["obs"]]
    grammar = {t["name"]: t for t in json.load(open(V1 / "harness/grammar-mcp-0.8.31.json"))["tools"]}
    contract = B.r2_prompt_contract(grammar)
    tasks = []
    for group, spec in banks["tools"].items():
        for i, obs in enumerate(spec["obs"]):
            gold = {"name": None if group in ("abstain", "distractor") else group,
                    "arguments": None if group in ("abstain", "distractor") else spec["args"]}
            tasks.append({"id": f"l3/{group}/{i:03d}", "role": "r2_call", "subtype": group, "split": "l3",
                          "prompt": contract + "\n\nНаблюдение: " + obs, "expect": gold, "fixture": None, "exec": None})
    two_step = [("сначала реестр ADR, lint спайна потом", "adr_registry"), ("режим сначала: статус, потом всё остальное", "mode_status"),
                ("fitness по CONSTRAINTS без команд, реестр не трогай", "fitness_check"), ("нужен только lint спайна, без fitness и реестра", "spine_lint")]
    for i, (obs, tool) in enumerate(two_step):
        args = {"path": "ARCHITECTURE-SPINE.md"} if tool == "spine_lint" else ({"path": ".", "no_exec": True} if tool == "fitness_check" else {"path": "."})
        tasks.append({"id": f"l3/two_step/{i:03d}", "role": "r2_call", "subtype": "two_step", "split": "l3",
                      "prompt": contract + "\n\nНаблюдение: " + obs, "expect": {"name": tool, "arguments": args}, "fixture": None, "exec": None})
    # gold-check верификатором
    bad = []
    for t in tasks:
        raw = "null" if t["expect"]["name"] is None else json.dumps({"name": t["expect"]["name"], "arguments": t["expect"]["arguments"]}, ensure_ascii=False)
        v = S.verify({"role": "r2_call", "expect": t["expect"], "fixture": None, "exec": None}, raw, grammar, None)
        if not v.get("ok"):
            bad.append((t["id"], v.get("checks")))
    if bad:
        print(f"FAIL gold-check: {len(bad)} задач не проходят верификатор: {bad[:5]}", file=sys.stderr)
        return 3
    # near-dup к SFT
    g = sft_grams(); per_group = {}
    for t in tasks:
        q = ngrams(task_part(t["prompt"]))
        t["near_dup"] = round(len(q & g) / len(q), 3) if q else 0.0
        d = per_group.setdefault(t["subtype"], {"n": 0, "near_dup_ge_0.5": 0, "max": 0.0})
        d["n"] += 1; d["near_dup_ge_0.5"] += int(t["near_dup"] >= 0.5); d["max"] = max(d["max"], t["near_dup"])
    for k, d in per_group.items():
        d["share_ge_0.5"] = round(d["near_dup_ge_0.5"] / d["n"], 3)
    out_tasks = HERE / "tasks_l3.jsonl"
    with open(out_tasks, "w", encoding="utf-8") as w:
        for t in tasks:
            w.write(json.dumps(t, ensure_ascii=False) + "\n")
    manifest = {"schema": "archspine-sim/l3-manifest/v1", "version": "l3", "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "n_tasks": len(tasks), "by_subtype": per_group, "observations_sha256": sha(HERE / "observations_l3.yaml"),
                "tasks_sha256": sha(out_tasks), "contract_from": "build_sim.r2_prompt_contract (grammar-mcp-0.8.31)",
                "rule_near_dup": "≤ 0.10 на группу по 5-граммам текста наблюдения к любому SFT-файлу (IMPROVEMENT-STUDY §12)"}
    (HERE / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(manifest["by_subtype"], ensure_ascii=False))
    print(f"→ {out_tasks} ({len(tasks)} задач); manifest {HERE / 'manifest.json'}")
    return 0 if all(d["share_ge_0.5"] <= 0.10 for d in per_group.values()) else 2


if __name__ == "__main__":
    raise SystemExit(main())
