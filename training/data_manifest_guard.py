#!/usr/bin/env python3
"""Fail-fast сверка SFT-файлов данных с манифестами (finding-43; без numpy/jax — только stdlib).

Инцидент 3872 vs 3572 строк (r4_extra v1→v2 подменили поверх, NaN, ADR-019:224-231): read_rows(extra)
проверяет sha256 и число строк каждого файла, для которого есть запись в manifest_clean.json
(блок "files") или в manifest_extra_files.json (если создан), и падает ДО обучения при расхождении.
Файлы без записи в манифесте (версионные extras) допускаются — их отпечаток пишется в run-JSON;
при AXIOM_STRICT_MANIFEST=1 отсутствие манифеста — ошибка.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "training/data"
# Отпечатки фактически прочитанных файлов последнего вызова read_rows (provenance в run-JSON).
READ_FINGERPRINTS: dict = {}


def manifest_expected(data_dir: Path | None = None) -> dict:
    """{file: {sha256, n, manifest}} из manifest_clean.json (+ manifest_extra_files.json)."""
    d = DATA_DIR if data_dir is None else data_dir
    exp = {}
    p = d / "manifest_clean.json"
    if p.exists():
        m = json.loads(p.read_text(encoding="utf-8"))
        for name, info in (m.get("files") or {}).items():
            if isinstance(info, dict) and info.get("sha256"):
                exp[name] = {"sha256": info["sha256"], "n": info.get("n"), "manifest": "manifest_clean.json"}
    p = d / "manifest_extra_files.json"
    if p.exists():
        for name, info in json.loads(p.read_text(encoding="utf-8")).items():
            if isinstance(info, dict) and info.get("sha256"):
                exp.setdefault(name, {"sha256": info["sha256"], "n": info.get("n"), "manifest": "manifest_extra_files.json"})
    return exp


def read_rows(extra=(), verify: bool = True, data_dir: Path | None = None, base=None):
    """Читает базовые clean-файлы + extra с fail-fast сверкой манифестов; фильтрует роли модели A.

    base: необязательный кортеж имён базовых файлов (по умолчанию три clean-сплита);
    пустой кортеж позволяет обучать/дообучать только на extra (контрольные прогоны).
    """
    global READ_FINGERPRINTS
    d = DATA_DIR if data_dir is None else data_dir
    if base is None:
        base = ("sft_train_clean.jsonl", "aug1_clean.jsonl", "aug2_clean.jsonl")
    files = (*base, *extra)
    expected = manifest_expected(d) if verify else {}
    strict = os.environ.get("AXIOM_STRICT_MANIFEST", "") == "1"
    rows = []
    fps = {}
    for f in files:
        p = d / f
        if not p.exists():
            raise FileNotFoundError(f"train data file not found: {p}")
        raw = p.read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        lines = [l for l in raw.decode("utf-8").splitlines() if l.strip()]
        fps[f] = {"sha256": sha, "n": len(lines)}
        e = expected.get(f)
        if e is not None:
            if sha != e["sha256"]:
                raise RuntimeError(
                    f"manifest sha256 mismatch for {f}: actual {sha} != {e['sha256']} ({e['manifest']}); "
                    "проверьте версию файла данных (finding-43)")
            if e.get("n") is not None and len(lines) != int(e["n"]):
                raise RuntimeError(
                    f"manifest row-count mismatch for {f}: actual {len(lines)} != {e['n']} ({e['manifest']})")
        elif strict:
            raise RuntimeError(f"no manifest entry for {f} (AXIOM_STRICT_MANIFEST=1)")
        rows.extend(json.loads(l) for l in lines)
    READ_FINGERPRINTS = fps
    return [r for r in rows if r["role"] in ("r2_call", "r4_findings", "r9_contract")]
