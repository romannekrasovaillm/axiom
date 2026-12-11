#!/usr/bin/env python3
"""Сетка E1 по контракту research/jev-jax/E1-RUNBOOK.md.

Что гарантирует запуск (и почему это не «на глаз»):

* железо — отказ, если среди GPU нет устройства с подстрокой `--device-guard`
  (по умолчанию «4080»); дочерний процесс получает `CUDA_VISIBLE_DEVICES` только
  на найденную карту. DGX Spark в E1 не участвует — он занят обучением Axiom;
* детерминизм — `CUBLAS_WORKSPACE_CONFIG=:4096:8` выставляется в окружении
  дочернего процесса ДО импорта torch (runbook §6), seed берётся из конфига точки;
* бюджет — точка с `tokens_seen < --min-tokens-per-point` не считается вердиктом,
  итог помечается INCOMPLETE (runbook §2);
* инкрементальность — отчёт `--out` перезаписывается атомарно после каждой точки,
  так что таймаут или kill не стирают уже полученные числа (runbook §6).

Конфиги точек — источник гиперпараметров (AD-8): раннер их не переписывает, а
проверяет, что `data.manifest` совпадает с `--corpus-manifest`, и падает, если нет.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]

# До импорта torch: детерминированные ядра cuBLAS (runbook §6).
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else (ROOT / p)


def pick_device(guard: str, dry_run: bool) -> dict:
    """Выбрать GPU, имя которой содержит guard; вернуть индекс и имя."""
    if dry_run and not _torch_available():
        return {"index": None, "name": f"<dry-run: torch не импортирован, guard '{guard}'>"}
    import torch

    if not torch.cuda.is_available():
        raise SystemExit("E1: CUDA недоступна — прогон на CPU не разрешён (runbook §6)")
    names = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    for index, name in enumerate(names):
        if guard.lower() in name.lower():
            return {"index": index, "name": name}
    raise SystemExit(
        "E1: ни одна GPU не содержит '" + guard + "': " + ", ".join(names) + ". "
        "Прогон остановлен: DGX Spark занят обучением Axiom, E1 считается только на RTX 4080."
    )


def _torch_available() -> bool:
    try:
        import torch  # noqa: F401
    except Exception:
        return False
    return True


def child_env(device: dict) -> dict:
    env = dict(os.environ)
    env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    env["PYTHONPATH"] = str(ROOT / "packages" / "slm" / "src")
    if device.get("index") is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(device["index"])
    return env


def load_grid(grid: str) -> list[Path]:
    path = resolve(grid)
    if path.is_dir():
        configs = sorted(path.glob("*.yaml"))
    elif path.is_file() and path.suffix in {".yaml", ".yml"}:
        configs = [path]
    else:
        raise SystemExit(f"E1: сетка не найдена: {path}")
    if not configs:
        raise SystemExit(f"E1: в {path} нет ни одного конфига точки")
    return configs


def point_meta(cfg_path: Path, corpus_manifest: Path) -> dict:
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    declared = resolve(cfg["data"]["manifest"])
    if declared != corpus_manifest:
        raise SystemExit(
            f"E1: {cfg_path.name}: data.manifest={declared} != --corpus-manifest={corpus_manifest}. "
            "Гиперпараметры и данные точки задаются конфигом (AD-8): поправьте конфиг, а не раннер."
        )
    return {
        "name": cfg_path.stem,
        "run_id": cfg.get("run_id"),
        "out_dir": resolve(cfg["checkpoint"]["out_dir"]),
        "epochs": int(cfg["training"]["epochs"]),
        "max_steps": int(cfg["training"]["max_steps"]),
        "optimizer": cfg["optimizer"]["name"],
        "schedule": cfg["optimizer"]["schedule"],
        "lr": float(cfg["optimizer"]["lr"]),
        "seed": int(cfg["seed"]),
        "config_sha256": sha256_file(cfg_path),
        "config": str(cfg_path),
    }


def _seeded_config(cfg_path: Path, seed: int) -> Path:
    """Производный конфиг для повторного сида: меняются только seed и адреса вывода.

    Гиперпараметры и данные остаются из исходного конфига (AD-8); файл кладётся в
    artifacts/, чтобы сетка в configs/ оставалась единственным источником истины.
    """
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    stem = cfg_path.stem
    cfg["seed"] = int(seed)
    cfg["run_id"] = f"{cfg.get('run_id') or stem}-s{seed}"
    cfg.setdefault("checkpoint", {})["out_dir"] = f"artifacts/e1/{stem}-s{seed}"
    if isinstance(cfg.get("eval"), dict):
        cfg["eval"]["report"] = f"evals/e1/{stem}-s{seed}.json"
    out = ROOT / "artifacts" / "e1-seedconfigs" / f"{stem}-s{seed}.yaml"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return out


def with_seed(cfg_path: Path, meta: dict, seed: int, corpus_manifest: Path) -> tuple[Path, dict]:
    """Точка с данным сидом. Сид из конфига переиспользуется как есть (без перезаписи)."""
    if int(seed) == int(meta["seed"]):
        reused = dict(meta)
        reused["point_base"] = meta["name"]
        return cfg_path, reused
    placed = _seeded_config(cfg_path, seed)
    derived = point_meta(placed, corpus_manifest)
    derived["point_base"] = meta["name"]
    return placed, derived


def run_point(cfg_path: Path, log_dir: Path, env: dict) -> int:
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{cfg_path.stem}.log"
    started = time.time()
    with log_path.open("w", encoding="utf-8") as log:
        log.write(f"# E1 point {cfg_path.stem} at {datetime.now(timezone.utc).isoformat()}\n")
        log.flush()
        proc = subprocess.run(
            [sys.executable, "-m", "slm.train", "--config", str(cfg_path)],
            cwd=str(ROOT),
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        rc = proc.returncode
    print(f"  rc={rc} за {round(time.time() - started, 1)} с, лог {log_path.relative_to(ROOT)}", flush=True)
    return rc


def read_report(meta: dict) -> dict | None:
    report_path = meta["out_dir"] / "train_report.json"
    if not report_path.is_file():
        return None
    return json.loads(report_path.read_text(encoding="utf-8"))


def collect_point(meta: dict, rc: int, log_dir: Path) -> dict:
    report = read_report(meta)
    row = {
        "point": meta["name"],
        "run_id": meta["run_id"],
        "config": meta["config"],
        "config_sha256": meta["config_sha256"],
        "optimizer": meta["optimizer"],
        "schedule": meta["schedule"],
        "lr": meta["lr"],
        "seed": meta["seed"],
        "epochs_configured": meta["epochs"],
        "max_steps": meta["max_steps"],
        "rc": rc,
        "log": str((log_dir / f"{meta['name']}.log").relative_to(ROOT)),
        "status": "failed",
    }
    if rc != 0 or report is None:
        return row
    m = report["metrics"]
    val = m.get("val_loss") or []
    elapsed = float(m.get("elapsed_sec") or 0.0)
    tokens = int(m.get("tokens_seen") or 0)
    row.update(
        {
            "status": "ok",
            "steps": int(m.get("steps") or 0),
            "tokens_seen": tokens,
            "tokens_per_sec": round(tokens / elapsed, 1) if elapsed else None,
            "elapsed_sec": elapsed,
            "final_train_loss": m.get("final_train_loss"),
            "val_loss": val[-1]["val_loss"] if val else None,
            "grad_norm_p95": m.get("grad_norm_p95"),
            "max_abs_logit": m.get("max_abs_logit"),
            "effective_device": m.get("effective_device"),
            "effective_precision": m.get("effective_precision"),
            "param_delta_pct": m.get("param_delta_pct"),
        }
    )
    return row


def seed_aggregate(results: list[dict], baseline: str) -> dict | None:
    """Свести точки по базовому имени и сравнить средние между сидами (2σ).

    Одна точка на конфигурацию не отличает выигрыш в десятые доли процента от
    разброса между запусками. Блок появляется только если хотя бы у одной точки
    больше одного сида — иначе возвращается None и вердикт остаётся точечным.
    """
    ok = [r for r in results if r.get("status") == "ok" and r.get("val_loss") is not None]
    groups: dict[str, list[dict]] = {}
    for r in ok:
        groups.setdefault(r.get("point_base") or r["point"], []).append(r)
    if not any(len(rows) > 1 for rows in groups.values()):
        return None
    stats: dict[str, dict] = {}
    for name, rows in groups.items():
        vals = [float(r["val_loss"]) for r in rows]
        mean = sum(vals) / len(vals)
        std = (sum((v - mean) ** 2 for v in vals) / (len(vals) - 1)) ** 0.5 if len(vals) > 1 else 0.0
        stats[name] = {
            "n": len(vals),
            "seeds": sorted(int(r.get("seed") or 0) for r in rows),
            "mean_val_loss": round(mean, 6),
            "std_val_loss": round(std, 6),
            "val_losses": [round(v, 6) for v in vals],
        }
    base = stats.get(baseline)
    comparisons: dict[str, dict] = {}
    if base and base["n"] > 1:
        for name, s in stats.items():
            if name == baseline or s["n"] < 2:
                continue
            delta = s["mean_val_loss"] - base["mean_val_loss"]
            se = (
                (s["std_val_loss"] ** 2) / s["n"] + (base["std_val_loss"] ** 2) / base["n"]
            ) ** 0.5
            comparisons[name] = {
                "delta_mean_pct": round(100.0 * delta / base["mean_val_loss"], 3),
                "std_err_pct": round(100.0 * se / base["mean_val_loss"], 3),
                "significant_2sigma": bool(se > 0 and abs(delta) >= 2 * se),
                "seeds": s["seeds"],
            }
    return {"baseline": baseline, "groups": stats, "comparisons": comparisons}


def _seed_note(seed_block: dict) -> str | None:
    comp = seed_block.get("comparisons") or {}
    if not comp:
        return None
    n = max(g["n"] for g in seed_block["groups"].values())
    best = min(comp, key=lambda k: comp[k]["delta_mean_pct"])
    c = comp[best]
    outcome = "значимо" if c["significant_2sigma"] else "в пределах разброса между сидами"
    return (
        f"Повторные сиды (до {n} на точку): {best} — разница средних "
        f"{c['delta_mean_pct']}% против 2σ≈{round(2 * c['std_err_pct'], 3)}%, {outcome}."
    )


def analyse(results: list[dict], baseline: str, min_tokens: int, points_total: int) -> dict:
    analysis = _analyse_core(results, baseline, min_tokens, points_total)
    seed_block = seed_aggregate(results, baseline)
    if seed_block:
        analysis["seed_check"] = seed_block
        note = _seed_note(seed_block)
        if note:
            analysis["verdict"] = (analysis.get("verdict", "") + " " + note).strip()
    return analysis


def _analyse_core(results: list[dict], baseline: str, min_tokens: int, points_total: int) -> dict:
    ok = [r for r in results if r["status"] == "ok"]
    base = next((r for r in ok if r["point"] == baseline), None)
    analysis: dict = {
        "baseline": baseline,
        "min_tokens_per_point": min_tokens,
        "points_ok": len(ok),
        "points_total": points_total,
        "caveats": [
            "корпус синтетический: E1 измеряет поведение оптимизации, не качество решения (E2/E3 требуют real/frozen-среза, ADR-013 D5)",
            "бюджет набран эпохами по одному корпусу: сравнение точек валидно, абсолютные значения val_loss смещены переобучением одинаково для всех точек",
            "выигрыш в loss надо сравнивать при равных вычислениях: цена тумблера в пропускной способности указана в results[].tokens_per_sec",
        ],
    }
    if base is None or base.get("val_loss") is None:
        analysis["verdict"] = "INCOMPLETE — baseline " + baseline + " не выполнен, сравнивать не с чем"
        return analysis
    deltas = {}
    for r in ok:
        if r.get("val_loss") is None:
            continue
        deltas[r["point"]] = round(100.0 * (r["val_loss"] - base["val_loss"]) / base["val_loss"], 3)
    if not deltas:
        analysis["verdict"] = "INCOMPLETE — нет валидных val_loss"
        return analysis
    best = min(deltas, key=lambda k: deltas[k])
    analysis.update(
        {
            "delta_val_pct": deltas,
            "spread_val_loss": round(max(r["val_loss"] for r in ok) - min(r["val_loss"] for r in ok), 6),
            "best": {"point": best, "delta_val_pct": deltas[best]},
        }
    )
    short = [r["point"] for r in ok if int(r.get("tokens_seen") or 0) < min_tokens]
    failed = [r["point"] for r in results if r["status"] != "ok"]
    if failed or short or len(ok) != points_total:
        reasons = []
        if failed:
            reasons.append("не выполнены точки: " + ", ".join(failed))
        if short:
            reasons.append(
                "бюджет точки ниже минимума: "
                + ", ".join(f"{p} < {min_tokens}" for p in short)
            )
        if len(ok) != points_total:
            reasons.append(f"выполнено {len(ok)} из {points_total} точек")
        analysis["verdict"] = "INCOMPLETE — " + "; ".join(reasons)
        return analysis
    if deltas[best] <= -2.0:
        analysis["verdict"] = (
            f"E1 ACCEPTED по критерию: {best} даёт {deltas[best]}% val_loss при равных токенах "
            "(порог ≥2%). Смена дефолта ADR-013 D1 требует отдельного ADR."
        )
    else:
        analysis["verdict"] = (
            f"E1 REJECTED: лучший результат {best} {deltas[best]}% при пороге ≥2% — "
            "дефолт остаётся cosine + AdamW (ADR-013 D1)."
        )
    return analysis


def write_report(path: Path, report: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def done_points(results: list[dict], min_tokens: int) -> set[str]:
    """Точки, которые уже выполнены с достаточным бюджетом: их дозапуск не повторяет."""
    return {
        r["point"]
        for r in results
        if r.get("status") == "ok" and int(r.get("tokens_seen") or 0) >= min_tokens
    }


def merge_results(existing: list[dict], rows: list[dict]) -> list[dict]:
    """Слить результаты дозапуска с уже записанными: точка с тем же именем заменяется."""
    merged = [dict(r) for r in existing]
    index = {r["point"]: i for i, r in enumerate(merged)}
    for row in rows:
        if row["point"] in index:
            merged[index[row["point"]]] = row
        else:
            merged.append(row)
            index[row["point"]] = len(merged) - 1
    return merged


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--grid", default="configs/ablations/e1", help="каталог или файл конфигов точек")
    parser.add_argument("--corpus-manifest", default="data/manifests/e1-corpus.yaml")
    parser.add_argument("--out", default="evals/ablation-e1-v1.json")
    parser.add_argument("--min-tokens-per-point", type=int, default=100_000_000)
    parser.add_argument("--device-guard", default="4080", help="подстрока имени GPU; иначе отказ")
    parser.add_argument("--baseline", default="cosine-adamw-lr6e-4")
    parser.add_argument("--only", default="", help="имена точек через запятую")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="доклеить результаты к уже существующему --out (дозапуск недостающих точек)",
    )
    parser.add_argument(
        "--seeds",
        default="",
        help="список сидов через запятую: каждая точка повторяется на каждом сиде "
        "(сид из конфига переиспользуется, остальным строятся производные конфиги)",
    )
    parser.add_argument("--top", type=int, default=0, help="взять первые N точек сетки")
    parser.add_argument("--dry-run", action="store_true", help="проверить конфиги и железо, не обучать")
    args = parser.parse_args(argv)

    corpus_manifest = resolve(args.corpus_manifest)
    if not corpus_manifest.is_file():
        raise SystemExit(f"E1: манифест корпуса не найден: {corpus_manifest}")
    corpus = yaml.safe_load(corpus_manifest.read_text(encoding="utf-8"))

    all_configs = load_grid(args.grid)
    all_metas = [point_meta(cfg, corpus_manifest) for cfg in all_configs]
    selected = {meta["name"] for meta in all_metas}
    if args.only:
        wanted = {name.strip() for name in args.only.split(",") if name.strip()}
        selected = selected & wanted
        if not selected:
            raise SystemExit(f"E1: ни одна из точек {sorted(wanted)} не найдена")
    if args.top:
        selected = {meta["name"] for meta in all_metas[: args.top]}
    picked = [meta for meta in all_metas if meta["name"] in selected]
    configs = [cfg for cfg, meta in zip(all_configs, all_metas) if meta["name"] in selected]
    metas = picked
    seed_list = [int(part) for part in args.seeds.split(",") if part.strip()]
    if seed_list:
        expanded_configs: list[Path] = []
        expanded_metas: list[dict] = []
        for cfg_path, meta in zip(configs, metas):
            for seed in seed_list:
                derived_cfg, derived_meta = with_seed(cfg_path, meta, seed, corpus_manifest)
                expanded_configs.append(derived_cfg)
                expanded_metas.append(derived_meta)
        configs, metas = expanded_configs, expanded_metas
        total_points = len(metas)
    else:
        total_points = len(all_metas)
    device = pick_device(args.device_guard, args.dry_run)
    print(f"E1: точек {len(metas)}, GPU '{device['name']}', guard '{args.device_guard}'", flush=True)
    if args.dry_run:
        for meta in metas:
            print(f"  {meta['name']}: epochs={meta['epochs']} max_steps={meta['max_steps']} out={meta['out_dir']}")
        return 0

    log_dir = ROOT / "artifacts" / "e1-logs"
    env = child_env(device)
    report_path = resolve(args.out)
    started = datetime.now(timezone.utc)
    report = {
        "report_id": args.out.rsplit("/", 1)[-1].removesuffix(".json"),
        "date": started.date().isoformat(),
        "adr": "ADR-012 (политика приёма), ADR-013 D1 (дефолты обучения)",
        "runbook": "research/jev-jax/E1-RUNBOOK.md",
        "environment": {
            "device": device["name"],
            "device_guard": args.device_guard,
            "hostname": socket.gethostname(),
            "host_arch": platform.machine(),
            "torch": _torch_version(),
            "cublas_workspace_config": env["CUBLAS_WORKSPACE_CONFIG"],
            "cuda_visible_devices": env.get("CUDA_VISIBLE_DEVICES"),
        },
        "provenance": {
            "code_commit": _git_commit(),
            "corpus_manifest": str(corpus_manifest),
            "corpus_manifest_sha256": sha256_file(corpus_manifest),
            "corpus_id": corpus.get("corpus_id"),
            "data_shards": [
                {"path": s["path"], "sha256": s["sha256"]} for s in corpus.get("shards", [])
            ],
            "grid": args.grid,
        },
        "budget": {
            "min_tokens_per_point": args.min_tokens_per_point,
            "points": [
                {"point": m["name"], "epochs": m["epochs"], "max_steps": m["max_steps"],
                 "config_sha256": m["config_sha256"]}
                for m in metas
            ],
        },
        "results": [],
        "analysis": {},
        "resolution": {
            "points_total": total_points,
            "points_done": 0,
            "seeds": len(seed_list) if seed_list else 1,
        },
    }
    previous_results: list[dict] = []
    if args.resume and report_path.is_file():
        previous = json.loads(report_path.read_text(encoding="utf-8"))
        previous_results = previous.get("results", [])
        report["results"] = [dict(r) for r in previous_results]
        report["resolution"]["points_done"] = len([r for r in previous_results if r.get("status") == "ok"])
        report["analysis"] = analyse(
            report["results"], args.baseline, args.min_tokens_per_point, total_points
        )
    write_report(report_path, report)

    done = done_points(report["results"], args.min_tokens_per_point)
    for index, (cfg_path, meta) in enumerate(zip(configs, metas), start=1):
        if meta["name"] in done:
            print(f"[{index}/{len(metas)}] {meta['name']}: пропуск (уже выполнен)", flush=True)
            continue
        print(f"[{index}/{len(metas)}] {meta['name']}", flush=True)
        rc = run_point(cfg_path, log_dir, env)
        row = collect_point(meta, rc, log_dir)
        report["results"] = merge_results(report["results"], [row])
        report["resolution"]["points_done"] = len([r for r in report["results"] if r["status"] == "ok"])
        report["analysis"] = analyse(
            report["results"], args.baseline, args.min_tokens_per_point, total_points
        )
        write_report(report_path, report)
        print(f"  status={row['status']} tokens={row.get('tokens_seen')} val={row.get('val_loss')}", flush=True)

    report = json.loads(report_path.read_text(encoding="utf-8"))
    report["finished_at"] = datetime.now(timezone.utc).isoformat()
    report["analysis"] = analyse(report["results"], args.baseline, args.min_tokens_per_point, total_points)
    write_report(report_path, report)
    print("ИТОГ: " + report["analysis"]["verdict"], flush=True)
    print(f"отчёт: {report_path}", flush=True)
    return 0


def _torch_version() -> str:
    import torch

    return torch.__version__


def _git_commit() -> str | None:
    try:
        return (
            subprocess.run(
                ["git", "rev-parse", "HEAD"], cwd=str(ROOT), capture_output=True, text=True, check=True
            ).stdout.strip()
        )
    except Exception:
        return None


if __name__ == "__main__":
    raise SystemExit(main())
