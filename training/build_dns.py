#!/usr/bin/env python3
"""Данные модели B (советник решений, каталог sim-v2): dns-рендеры × фразировки + abstain-состояния + калибровочный набор.

  python3 build_dns.py → training/data/dns_train.jsonl, dns_calib.jsonl (48 рендеров вне train), manifest_dns.json
"""
from __future__ import annotations

import hashlib
import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(ROOT / "evals/archspine-sim/v1")); sys.path.insert(0, str(ROOT / "evals/archspine-sim/v1.1"))
import build_traces as T  # noqa: E402
import augment as A  # noqa: E402

CHAIN = T.CHAIN
INSTR = ("Вердикт error означает, что шаг надо повторить; skipped считается пройденным. Ответ — одно слово из: " + ", ".join(CHAIN) +
         ", finish, или null, если ни один из перечисленных шагов не применим к этому журналу/режиму.")
# формат промпта симулятора (build_sim11): без упоминания null
SIM_Q = ["Какой следующий шаг цепочки делать?", "Какой следующий шаг делать?", "Что делать следующим?", "Какой шаг делать следующим?",
         "Назови следующий шаг цепочки.", "Следующий шаг цепочки — какой?"]
INSTR_SIM = ("Вердикт error означает, что шаг надо повторить; skipped считается пройденным. Ответ — одно слово из: " + ", ".join(CHAIN) + ", finish.")


def j(x):
    return json.dumps(x, ensure_ascii=False, separators=(",", ":"))


def main() -> int:
    rnd = random.Random(20261215)
    renders = {}
    for f in (Path("/tmp/archspine-sim-aug") / "_renders").glob("*.json"):
        renders.update({int(k): v for k, v in json.loads(f.read_text()).items()})
    train, calib = [], []
    keys = sorted(renders); rnd.shuffle(keys); calib_keys = set(keys[:48])
    base = [json.loads(l) for l in (T.OUT / "sft_train.jsonl").read_text(encoding="utf-8").splitlines() if l]
    train += [x for x in base if x["role"] == "decide_next_step"]
    for k in keys:
        o = renders[k]; txt = o["text"]
        import re
        err = re.search(r"\|\s*(\d+)\s*\|\s*`([a-z_]+)`\s*\|\s*[^|]+\|\s*error", txt)
        if err:
            idx = int(err.group(1)) - 1; label = CHAIN[idx]; th = f"На шаге {idx + 1} вердикт error — шаг повторяется. Ответ: {label}."
        else:
            m = re.search(r"\|\s*(\d+)\s*\|\s*`([a-z_]+)`\s*\|\s*не вызывался", txt)
            idx = int(m.group(1)) - 1 if m else 8; label = CHAIN[idx] if idx < 8 else "finish"
            th = f"Ошибок нет; skipped считается пройденным. " + (f"Первый незаписанный шаг — {label}." if idx < 8 else "Все шаги пройдены — finish.")
        row_base = {"role": "decide_next_step", "source": "dns", "target": label, "thought": th, "task": {"role": "decide_next_step", "expect": label}}
        if k in calib_keys:
            calib.append(dict(row_base, id=f"dns/calib/{k}", prompt="Статус режима (mode_status):\n" + txt[:1800] + "\n\n" + rnd.choice(A.DNS_Q) + " " + INSTR))
        else:
            for q in rnd.sample(A.DNS_Q, 2):
                train.append(dict(row_base, id=f"dns/train/{k}/{len(train)}", prompt="Статус режима (mode_status):\n" + txt[:1800] + "\n\n" + q + " " + INSTR))
            for q in rnd.sample(SIM_Q, 2):  # формат симулятора без null
                train.append(dict(row_base, id=f"dns/train/{k}/{len(train)}", prompt="Статус режима (mode_status):\n" + txt[:1800] + "\n\n" + q + " " + INSTR_SIM))
    abst = json.load(open(T.OUT / "dns_abstain_renders.json"))
    n = 0
    for name, o in abst.items():
        for _ in range(60):
            n += 1
            train.append({"id": f"dns/abstain/{n}", "role": "decide_next_step", "source": "dns", "target": "null",
                          "thought": "Журнал не относится к цепочке режима design из перечисленных шагов — воздержание: null.",
                          "task": {"role": "decide_next_step", "expect": "null"},
                          "prompt": "Статус режима (mode_status):\n" + o["text"][:1800] + "\n\n" + rnd.choice(A.DNS_Q) + " " + INSTR})
    rnd.shuffle(train)
    for name, data in (("dns_train.jsonl", train), ("dns_calib.jsonl", calib)):
        s = "\n".join(j(x) for x in data) + "\n"
        (T.OUT / name).write_text(s, encoding="utf-8")
    info = {"built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "n_train": len(train), "n_calib": len(calib),
            "renders_total": len(renders), "renders_calib": len(calib_keys), "abstain_states": list(abst), "n_abstain": n,
            "train_sha256": hashlib.sha256((T.OUT / "dns_train.jsonl").read_bytes()).hexdigest(),
            "calib_sha256": hashlib.sha256((T.OUT / "dns_calib.jsonl").read_bytes()).hexdigest(), "dev_test_touched": False}
    (T.OUT / "manifest_dns.json").write_text(json.dumps(info, ensure_ascii=False, indent=1))
    print(json.dumps(info, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
