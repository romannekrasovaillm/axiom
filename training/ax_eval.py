#!/usr/bin/env python3
"""Перепроверка eval ax199 с корректным протоколом: снять `<think>…</think>` до S.verify.

Зачем: SFT использует think-mix 0.5, модель может выдать `<think>…</think>\n{json}`.
`sft`-eval кладёт в json обрезанный raw (200 симв.) и зовёт S.verify на сыром тексте;
в think-блоке встречается `{"path":"."}` и жадный regex ломает JSON. Здесь — полный
ответ в json и снятие think.

  LD_LIBRARY_PATH=… venv-axiom-0112cpu-py312/bin/python training/ax_eval.py --pkl training/runs/ax199-sft-s1337.pkl
"""
from __future__ import annotations

import argparse
import json
import pickle
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training"))
import ax_sft as A  # noqa: E402

THINK_RE = re.compile(r"</think>")


def strip_think(raw: str) -> str:
    m = list(THINK_RE.finditer(raw))
    return raw[m[-1].end():].lstrip() if m else raw.lstrip()


def _grammar():
    return {t["name"]: t for t in json.load(open(ROOT / "evals/archspine-sim/v1/harness/grammar-mcp-0.8.31.json"))["tools"]}


def preflight_fixtures(rows, log=print) -> str:
    """Fail-closed: без fixture-репозиториев verify_r4 не может проверить цитаты (эталон тоже падает).

    Возвращает sha256 дерева fixtures (пишется в eval-JSON как доказательство состояния стенда).
    """
    sys.path.insert(0, str(ROOT / "evals/archspine-sim/v1"))
    import build_sim as B
    from restore_fixtures import tree_sha
    missing = sorted({r["task"]["fixture"] for r in rows
                      if r["task"].get("fixture") and not (B.SANDBOX / r["task"]["fixture"]).is_dir()})
    if missing:
        raise SystemExit(f"fixtures отсутствуют в {B.SANDBOX}: {missing[:5]}… ({len(missing)} репо) — "
                         "eval даст r4 quotes=False даже на эталоне. Восстанови: "
                         "python3 evals/archspine-sim/v1/restore_fixtures.py")
    sha, n = tree_sha(B.SANDBOX)
    log(f"fixtures OK: {n} файлов, sha256={sha[:16]}…")
    return sha


def reverify(path: str, out_path: str, log=print) -> dict:
    """Пересчёт ok по сохранённым raw без модели (после восстановления fixtures/изменения verify)."""
    import sim as S
    grammar = _grammar()
    cv = [json.loads(l) for l in open(ROOT / "training/data/sft_carveout.jsonl") if l.strip()]
    task_by_id = {r["id"]: r["task"] for r in cv}
    d = json.load(open(path, encoding="utf-8"))
    rows, n_ok, n_ok_raw = [], 0, 0
    for r in d["rows"]:
        v = S.verify(task_by_id[r["id"]], strip_think(r["raw"]), grammar, None)
        v0 = S.verify(task_by_id[r["id"]], r["raw"], grammar, None)
        r2 = dict(r, ok=bool(v["ok"]), ok_raw=bool(v0["ok"]), checks=v.get("checks"))
        rows.append(r2); n_ok += int(v["ok"]); n_ok_raw += int(v0["ok"])
    by = {}
    for r in rows:
        s = by.setdefault(r["role"], [0, 0]); s[0] += int(r["ok"]); s[1] += 1
    sha = preflight_fixtures(cv, log)
    ev = {"n": len(rows), "acc": round(n_ok / max(1, len(rows)), 4),
          "acc_as_scored": round(n_ok_raw / max(1, len(rows)), 4),
          "n_think": sum(r["had_think"] for r in rows),
          "by_role": {k: f"{v[0]}/{v[1]}" for k, v in by.items()}, "rows": rows,
          "reverified_from": path, "pkl": d.get("pkl"), "prefill": d.get("prefill"),
          "acc_before": d.get("acc"), "by_role_before": d.get("by_role"), "fixtures_sha256": sha}
    Path(out_path).write_text(json.dumps(ev, ensure_ascii=False, indent=1))
    log(f"reverify: acc {d.get('acc')} → {ev['acc']} by_role {d.get('by_role')} → {ev['by_role']} -> {out_path}")
    return ev


def eval_precision(jax, log=print) -> str:
    """IEEE fp32 для eval по умолчанию (AX_EVAL_MATMUL_PRECISION=highest): на GPU дефолт jax — TF32,
    и почти ничья logits между `[]` и `[{` на lint-промптах развязывается по-разному на GPU и CPU
    (2026-12-18: r4 0/10 на GPU против верного ответа на CPU для того же pkl)."""
    import os
    prec = os.environ.get("AX_EVAL_MATMUL_PRECISION", "highest")
    if prec:
        jax.config.update("jax_default_matmul_precision", prec)
    try:
        cur = jax.config.jax_default_matmul_precision  # jax >= 0.4.35: атрибут, не config.read
    except Exception:
        cur = jax.config.read("jax_default_matmul_precision")
    log(f"jax_default_matmul_precision={cur}")
    return str(cur)


def eval_carveout(params, tok, cfg, log=print, prefill=""):
    import jax
    from net import infer
    import sim as S

    matmul_precision = eval_precision(jax, log)
    grammar = _grammar()
    cv = [json.loads(l) for l in open(ROOT / "training/data/sft_carveout.jsonl") if l.strip()]
    rows = [r for r in cv if r["role"] != "decide_next_step"]
    fixtures_sha = preflight_fixtures(cv, log)
    out, n_ok, n_ok_raw = [], 0, 0
    for i, r in enumerate(rows):
        pids = tok.encode("<|user|>") + tok.encode(r["prompt"]) + [A.EOS] + tok.encode("<|assistant|>")
        if prefill:  # thinking выключен префиллом пустого блока (как Qwen3 enable_thinking=False): модель не может уйти в <think>-цикл
            pids = pids + tok.encode(prefill)
        gen = infer.generate_fast(params, cfg, [A.BOS] + pids, max_new_tokens=320, temperature=0.0, seed=0,
                                  chunk_size=A.CE_CHUNK, compile_cache_dir=str(ROOT / "training/.jax_cache"))
        raw = tok.decode(gen)[:1200]
        v = S.verify(r["task"], strip_think(raw), grammar, None)
        v0 = S.verify(r["task"], raw, grammar, None)
        out.append({"id": r["id"], "role": r["role"], "ok": bool(v["ok"]), "ok_raw": bool(v0["ok"]),
                    "had_think": "</think>" in raw, "raw": raw})
        n_ok += int(v["ok"]); n_ok_raw += int(v0["ok"])
        if i % 20 == 0:
            log(f"eval {i}/{len(rows)} ok={n_ok} raw={n_ok_raw}")
    by = {}
    for r in out:
        s = by.setdefault(r["role"], [0, 0]); s[0] += int(r["ok"]); s[1] += 1
    return {"n": len(out), "acc": round(n_ok / max(1, len(out)), 4),
            "acc_as_scored": round(n_ok_raw / max(1, len(out)), 4),
            "n_think": sum(r["had_think"] for r in out),
            "by_role": {k: f"{v[0]}/{v[1]}" for k, v in by.items()}, "rows": out,
            "fixtures_sha256": fixtures_sha, "matmul_precision": matmul_precision}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkl", default="")
    ap.add_argument("--reverify", default="",
                    help="JSON существующего eval: пересчитать ok по сохранённым raw без модели (после restore_fixtures)")
    ap.add_argument("--out", default="")
    ap.add_argument("--prefill", default="", help="текст после <|assistant|>; '<think>\n\n</think>\n' = thinking выключен")
    a = ap.parse_args()
    log = lambda s: print(s, flush=True)
    if a.reverify:
        out = a.out or (a.reverify[:-5] + ".reverify.json" if a.reverify.endswith(".json") else a.reverify + ".reverify.json")
        reverify(a.reverify, out, log)
        return
    if not a.pkl:
        raise SystemExit("нужно --pkl (модель) или --reverify (пересчёт сохранённого eval)")
    import jax
    log(f"devices: {jax.devices()}")
    cfg = A.load_cfg()
    # ADR-022: токенизатор обязан совпадать с тем, на котором обучен pkl (манифест артефакта хранит tokenizer_sha256);
    # старые pkl (v4-json) — только через `python ax_tok_wrap.py eval v4 -- …`.
    import hashlib
    import os
    man_p = Path(a.pkl + ".manifest.json")
    have = hashlib.sha256(open(A.TOKENIZER, "rb").read()).hexdigest()
    want = json.load(open(man_p)).get("tokenizer_sha256") if man_p.exists() else None
    mismatch = (want is None) or not (have.startswith(want[:12]) or (want or "").startswith(have[:12]))
    if mismatch and os.environ.get("AX_TOKENIZER_OVERRIDE") != "1":
        raise SystemExit(f"tokenizer mismatch (ADR-022): pkl {'обучен с tokenizer_sha256=' + str(want)[:12] + '…' if want else 'БЕЗ манифеста — токенизатор неизвестен'}, "
                         f"а TOKENIZER={A.TOKENIZER} ({have[:12]}…). Запусти через `python ax_tok_wrap.py eval ds|v4 -- …`.")
    tok = A.tok_load()
    with open(a.pkl, "rb") as f:
        params = jax.tree_util.tree_map(jax.numpy.asarray, pickle.load(f))
    t0 = time.time()
    ev = eval_carveout(params, tok, cfg, log, a.prefill)
    ev["pkl"] = a.pkl; ev["wall_s"] = round(time.time() - t0, 1); ev["prefill"] = a.prefill
    out = a.out or (str(a.pkl)[:-4] + ("-prefill" if a.prefill else "") + "-thinkeval.json")
    Path(out).write_text(json.dumps(ev, ensure_ascii=False, indent=1))
    log(f"acc(think-stripped)={ev['acc']} acc(as_scored)={ev['acc_as_scored']} n_think={ev['n_think']} {ev['by_role']} -> {out}")


if __name__ == "__main__":
    main()
