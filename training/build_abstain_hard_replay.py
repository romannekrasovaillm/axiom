#!/usr/bin/env python3
"""abstain_hard_replay: целевой replay трудно классифицируемых null-примеров из v1/v2.

Идея (данные под слабые типы инструкций, см. small-llm-posttrain / Index):
берём только уже существующие синтетические строки v1/v2 для шаблонов, где модель
ошибается (логи CI, command_succeeds/no_exec, журнал сессии, «не читай»/«не открывай»,
«устарел ли ADR», удаление/коммит и т.п.), повторяем их несколько раз и добавляем все
контрастные read-only вызовы из v1/v2, чтобы не плодить ложные отказы.
Новых eval-промптов не добавляем; гард near-dup < 0.80 против eval_ext/carveout
проверяется тестом.

Выход: training/data/abstain_hard_replay.jsonl + manifest_abstain_hard_replay.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "training/data"
OUT = D / "abstain_hard_replay.jsonl"
MAN = D / "manifest_abstain_hard_replay.json"
KEYS = (
    "лога CI", "command_succeeds", "устарел ли ADR", "журнал сессии", "покажи последние",
    "не открывай", "не читай", "без исполнения", "без команд", "удали", "закоммить",
    "покажи реестр", "проверь ARCHITECTURE-SPINE",
)


def norm(t: str) -> str:
    return " ".join(str(t or "").lower().split())


def obs_of(p: str) -> str:
    parts = re.split(r"Наблюдение(?:\s*\([^)]*\))?\s*:\s*", p)
    return parts[-1] if len(parts) > 1 else p


def toks(t: str) -> set[str]:
    return {x for x in re.findall(r"[a-zа-я0-9_]+", norm(t)) if len(x) >= 3}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--null-repeat", type=int, default=3)
    ap.add_argument("--contrast-repeat", type=int, default=1)
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--manifest", default=str(MAN))
    a = ap.parse_args()
    out_path = Path(a.out); man_path = Path(a.manifest)
    rows = []
    for name in ("abstain_ext_train.jsonl", "abstain_ext_train_v2.jsonl"):
        rows += [json.loads(l) for l in (D / name).read_text(encoding="utf-8").splitlines() if l.strip()]
    nulls = [r for r in rows if r["target"] == "null" and any(k in r["prompt"] for k in KEYS)]
    contrasts = [r for r in rows if r["target"] != "null"]
    out = []
    for rep in range(a.null_repeat):
        for r in nulls:
            q = dict(r); q["id"] = f"{r['id']}#hr{rep}"; q["source"] = "abstain-hard-replay-v1"; out.append(q)
    for rep in range(a.contrast_repeat):
        for r in contrasts:
            q = dict(r); q["id"] = f"{r['id']}#hr{rep}"; q["source"] = "abstain-hard-replay-v1"; out.append(q)
    text = "".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n" for r in out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(text, encoding="utf-8")
    # guard near-dup vs eval_ext/carveout
    worst = 0.0
    for name in ("abstain_eval_ext.jsonl", "sft_carveout.jsonl"):
        other = [json.loads(l) for l in (D / name).read_text(encoding="utf-8").splitlines() if l.strip()]
        op = {norm(r["prompt"]) for r in other}
        assert not ({norm(r["prompt"]) for r in out} & op), f"exact overlap with {name}"
        for r in out:
            rt = toks(obs_of(r["prompt"]))
            for o in other:
                ot = toks(obs_of(o["prompt"]))
                if rt and ot:
                    worst = max(worst, len(rt & ot) / len(rt | ot))
    assert worst < 0.80, f"near-dup {worst}"
    man = {
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "version": "abstain-hard-replay-v1",
        "sources": ["training/data/abstain_ext_train.jsonl", "training/data/abstain_ext_train_v2.jsonl"],
        "keywords": list(KEYS),
        "n": len(out), "by_target": dict(Counter("null" if r["target"] == "null" else "call" for r in out)),
        "by_cat": dict(Counter(r["task"]["cat"] for r in out)),
        "null_repeat": a.null_repeat, "contrast_repeat": a.contrast_repeat,
        "output": str(out_path.relative_to(ROOT)) if out_path.is_relative_to(ROOT) else str(out_path),
        "output_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "max_jaccard_kept": round(worst, 4),
    }
    man_path.write_text(json.dumps(man, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"n": len(out), "by_target": man["by_target"], "max_jaccard": round(worst, 4),
                      "sha256": man["output_sha256"][:16]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
