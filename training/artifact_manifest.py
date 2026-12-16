#!/usr/bin/env python3
"""Манифест артефакта SFT-модели (stdlib-only): «артефакт без манифеста не существует».

Закрывает часть finding-44 (docs/spec/component-model.md:58-63; REQUIRED_MANIFEST_FIELDS в
packages/mcp-server/.../artifact.py): рядом с .pkl пишется <name>.pkl.manifest.json с обязательными
полями model_id, weights_sha256, checkpoint_date, data_mix_id, tokenizer_sha256 + config_sha256,
data_manifest_sha256[], data_files (sha256/n каждого файла набора), base, stack, eval_after.

Контур поставки (JAX-сервер vs порт в PyTorch, AD-17) — решение владельца (finding-44); манифест
стек-агностичен и фиксирует факт сборки артефакта.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

REQUIRED_MANIFEST_FIELDS = ("model_id", "weights_sha256", "checkpoint_date", "data_mix_id", "tokenizer_sha256")


def sha256_file(path: str | Path) -> str:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"artifact manifest: нет файла {p}")
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _compact_eval(ev: dict | None) -> dict | None:
    if not isinstance(ev, dict):
        return ev
    return {k: ev.get(k) for k in ("n", "acc", "by_role") if k in ev}


def build_artifact_manifest(weight_path: str | Path, res: dict, *, tokenizer_path: str | Path,
                            config_path: str | Path, data_dir: str | Path,
                            extra: tuple | list = (), model_id: str | None = None,
                            created_at: str | None = None) -> dict:
    wp = Path(weight_path)
    created_at = created_at or datetime.now(timezone.utc).isoformat(timespec="seconds")
    data_dir = Path(data_dir)
    dman = []
    for name in ("manifest_clean.json", "manifest_abstain.json", "manifest_r4_extra.json", "manifest_extra_files.json"):
        p = data_dir / name
        if p.exists():
            dman.append(sha256_file(p))
    extras = list(extra or [])
    data_mix_id = "sft-A-turnkey:" + ("+".join(extras) if extras else "base")
    if dman:
        data_mix_id += ":" + hashlib.sha256("".join(dman).encode()).hexdigest()[:12]
    man = {
        "schema": "archspine/model-artifact-manifest/v1",
        "model_id": model_id or f"jev-ax199-arch195m-sft/{wp.stem}",
        "weights_sha256": sha256_file(wp),
        "weight_file": wp.name,
        "weight_bytes": wp.stat().st_size,
        "checkpoint_date": created_at[:10],
        "data_mix_id": data_mix_id,
        "tokenizer_sha256": sha256_file(tokenizer_path),
        "config_sha256": sha256_file(config_path),
        "data_manifest_sha256": dman,
        "created_at": created_at,
        "run": {k: res.get(k) for k in ("ckpt", "init_pkl", "epochs", "lr", "lr_schedule", "warmup_frac", "seed", "bs",
                                        "max_seq", "think_mix", "base_data", "extra_data", "n_train", "n_null_target")
                if k in res},
        "data_files": res.get("data_files", {}),
        "eval_after": _compact_eval(res.get("eval_after")),
        "base": {"checkpoint": res.get("ckpt"), "license": res.get("base_license", "unknown")},
        "stack": {"name": "jax-arch195m/ax_sft.py", "uv_lock_sha256": res.get("uv_lock_sha256"),
                  "note": "JAX-контур обучения; контур поставки/сервинга — решение владельца (finding-44, AD-17)"},
    }
    missing = [k for k in REQUIRED_MANIFEST_FIELDS if not man.get(k)]
    if missing:
        raise ValueError(f"artifact manifest: нет обязательных полей {missing}")
    return man


def write_artifact_manifest(weight_path: str | Path, res: dict, **kw) -> tuple[Path, dict]:
    """Строит и пишет <weight_path>.manifest.json; возвращает (path, manifest)."""
    wp = Path(weight_path)
    man = build_artifact_manifest(wp, res, **kw)
    mp = wp.with_name(wp.name + ".manifest.json")
    mp.write_text(json.dumps(man, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return mp, man
