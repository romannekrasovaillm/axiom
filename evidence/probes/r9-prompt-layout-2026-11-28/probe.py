#!/usr/bin/env python3
"""Диагностический зонд (одноразовый, вне репозитория): влияет ли расхождение
сериализации промпта «обучение vs инференс» на качество роли R9.

Форматы префикса (жадное декодирование, один чекпоинт, одни golden-промпты):
  A_srv       BOS-нет, разделитель ходов "\\n", кодирование всей строкой  (= env/pocket_server.build_prompt)
  B_train     BOS-да,  разделитель ходов EOS,  кодирование по сообщениям  (= net.data.message_token_mask + pack_sequence_masked)
  C_bos_nl    BOS-да,  разделитель "\\n"                                           (изолирует эффект BOS)
  D_nobos_eos BOS-нет, разделитель EOS                                             (изолирует эффект разделителя)
"""
import json
import os
import sys
import time
from pathlib import Path

os.chdir(os.path.expanduser("~/axiom-feat"))
sys.path.insert(0, "tools")
sys.path.insert(0, ".")

import jax.random as jr  # noqa: E402

import eval_roles  # noqa: E402
from env.pocket_server import _load_tokenizer, _resolve_params_dir, build_prompt  # noqa: E402
from net import checkpoint as checkpoint_mod  # noqa: E402
from net import infer as infer_mod  # noqa: E402
from net import model as model_mod  # noqa: E402
from net.config import load_config  # noqa: E402
from net.data import message_token_mask  # noqa: E402

CKPT_NAME = sys.argv[1] if len(sys.argv) > 1 else "sft_step_1408"
N = int(sys.argv[2]) if len(sys.argv) > 2 else 10
MAX_NEW = int(sys.argv[3]) if len(sys.argv) > 3 else 200

cfg_path = Path("net/config-arch195m.json")
cfg = load_config(cfg_path)
tok_dir = Path.home() / "gb10-shared/datasets/axiom-slice-v1/tokenizer"
adapter = _load_tokenizer(tok_dir, cfg_path, cfg)
tok = adapter.tokenizer
print("specials pad/bos/eos =", tok.pad_id, tok.bos_id, tok.eos_id,
      "| vocab", tok.vocab_size, "| cfg.vocab", cfg.vocab_size, flush=True)

ckpt = Path.home() / "gb10-shared/checkpoints/sft-checkpoints" / CKPT_NAME
t0 = time.time()
target = model_mod.init_params(jr.PRNGKey(1337), cfg)
params = checkpoint_mod.load_checkpoint(_resolve_params_dir(ckpt), target=target)
print(f"loaded {CKPT_NAME} in {time.time() - t0:.1f}s", flush=True)

golden_path = Path.home() / "gb10-shared/datasets/roles/roles-v1-s1337/r9/golden.jsonl"
golden = [json.loads(line) for line in open(golden_path, encoding="utf-8")]
print("golden records:", len(golden), flush=True)


def expected_status(record):
    last = [m for m in record["messages"] if m.get("role") == "assistant"][-1]
    try:
        return json.loads(last["content"])["status"]
    except Exception:  # noqa: BLE001
        return None


def prefix(msgs, bos, sep):
    if sep == "nl":
        ids = list(adapter.encode(build_prompt(msgs, None)))
    else:
        ids, _ = message_token_mask(tok, msgs, eos_id=tok.eos_id)
        ids = list(ids) + list(adapter.encode("<|assistant|>"))
    return ([tok.bos_id] if bos else []) + ids


FORMATS = [
    ("B_train", True, "eos"),
    ("A_srv", False, "nl"),
    ("C_bos_nl", True, "nl"),
    ("D_nobos_eos", False, "eos"),
]

sample_msgs = [eval_roles.request_messages(r) for r in golden[:N]]
statuses = [expected_status(r) for r in golden[:N]]
print("\n== layout of sample 0 (first 12 ids / tail) ==", flush=True)
for name, bos, sep in FORMATS:
    ids = prefix(sample_msgs[0], bos, sep)
    print(f"  {name}: len={len(ids)} head={ids[:12]} tail={ids[-6:]}")
sys.stdout.flush()

for name, bos, sep in FORMATS:
    valid = contract = smatch = 0
    started = time.time()
    per_call = []
    for i, msgs in enumerate(sample_msgs):
        ids = prefix(msgs, bos, sep)
        t1 = time.time()
        out = infer_mod.generate_fast(
            params, cfg, ids, MAX_NEW, 0.0, 1337, top_p=1.0, max_len=4096
        )
        dt = time.time() - t1
        text = adapter.decode([int(x) for x in out])
        parsed_ok, parsed = eval_roles.parse_content(text)
        is_contract = bool(parsed_ok and eval_roles.valid_r9_contract(parsed))
        is_status = bool(
            parsed_ok and isinstance(parsed, dict) and parsed.get("status") == statuses[i]
        )
        valid += bool(parsed_ok)
        contract += is_contract
        smatch += is_status
        per_call.append((len(ids), len(out), round(dt, 1)))
        flag = "OK " if is_status else "BAD"
        print(f"[{name}] {flag} #{i} in={len(ids)} out={len(out)} {dt:.1f}s "
              f"expected={statuses[i]} :: {text[:150]!r}", flush=True)
    total = time.time() - started
    print(f"== {name}: json_valid {valid}/{N} contract {contract}/{N} "
          f"status_match {smatch}/{N} | {total:.0f}s | per-call(in,out,s) {per_call}",
          flush=True)

print("PROBE DONE", flush=True)
