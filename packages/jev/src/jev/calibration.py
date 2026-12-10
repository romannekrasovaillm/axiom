"""Калибровка (NFR-009, AD-5, AD-15): temperature scaling, isotonic, ECE/Brier/reliability.

Температура и пороги снимаются ТОЛЬКО на calib-сплите. Порог без отчёта не существует;
калибровка — часть артефакта (calibration_id) и попадает в provenance.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

import torch
import torch.nn.functional as F


class CalibrationError(ValueError):
    pass


def _as_tensor(values) -> torch.Tensor:
    if isinstance(values, torch.Tensor):
        return values.float()
    return torch.tensor(values, dtype=torch.float32)


def ece(probabilities: Iterable[float], correct: Iterable[bool | int], n_bins: int = 10) -> float:
    """Expected Calibration Error по уверенности top-1 (10 бинов по умолчанию)."""
    p = _as_tensor(list(probabilities))
    y = _as_tensor(list(correct))
    if p.numel() == 0:
        return 0.0
    boundaries = torch.linspace(0.0, 1.0, n_bins + 1)
    total = 0.0
    for i in range(n_bins):
        lo, hi = boundaries[i], boundaries[i + 1]
        mask = (p > lo) & (p <= hi) if i else (p >= lo) & (p <= hi)
        count = int(mask.sum())
        if count == 0:
            continue
        conf = float(p[mask].mean())
        acc = float(y[mask].mean())
        total += count / p.numel() * abs(conf - acc)
    return float(total)


def brier(probabilities: Sequence[float], targets: Sequence[float]) -> float:
    p = _as_tensor(list(probabilities))
    y = _as_tensor(list(targets))
    return float(((p - y) ** 2).mean()) if p.numel() else 0.0


def reliability_curve(
    probabilities: Iterable[float], correct: Iterable[bool | int], n_bins: int = 10
) -> list[dict]:
    p = _as_tensor(list(probabilities))
    y = _as_tensor(list(correct))
    boundaries = torch.linspace(0.0, 1.0, n_bins + 1)
    rows: list[dict] = []
    for i in range(n_bins):
        lo, hi = boundaries[i], boundaries[i + 1]
        mask = (p > lo) & (p <= hi) if i else (p >= lo) & (p <= hi)
        count = int(mask.sum())
        if count == 0:
            rows.append({"lo": float(lo), "hi": float(hi), "count": 0, "accuracy": None, "confidence": None})
            continue
        rows.append(
            {
                "lo": float(lo),
                "hi": float(hi),
                "count": count,
                "accuracy": float(y[mask].mean()),
                "confidence": float(p[mask].mean()),
            }
        )
    return rows


def multiclass_brier(probabilities: torch.Tensor, labels: torch.Tensor) -> float:
    one_hot = F.one_hot(labels.long(), num_classes=probabilities.shape[1]).float()
    return float(((probabilities - one_hot) ** 2).sum(dim=1).mean())


def nll(scores: torch.Tensor, labels: torch.Tensor, temperature: float) -> float:
    logits = scores / float(temperature)
    return float(F.cross_entropy(logits, labels.long()))


def fit_temperature(
    scores: torch.Tensor,
    labels: torch.Tensor,
    grid: Sequence[float] | None = None,
) -> float:
    """Температура, минимизирующая NLL на calib-сплите (grid search + уточнение)."""
    scores = scores.float()
    labels = labels.long()
    if scores.shape[0] != labels.shape[0] or scores.shape[0] == 0:
        raise CalibrationError("scores/labels не совпадают по числу примеров")
    candidates = list(grid) if grid is not None else [0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.3, 1.6, 2.0, 2.5, 3.0, 4.0, 5.0, 7.0, 10.0]
    best_tau = 1.0
    best = math.inf
    for tau in candidates:
        value = nll(scores, labels, tau)
        if value < best:
            best, best_tau = value, float(tau)
    lo, hi = best_tau / 1.5, best_tau * 1.5
    for _ in range(40):
        m1 = lo + (hi - lo) / 3
        m2 = hi - (hi - lo) / 3
        if nll(scores, labels, m1) < nll(scores, labels, m2):
            hi = m2
        else:
            lo = m1
    return float(lo + (hi - lo) / 2)


def macro_f1(predicted: Sequence[str | int], expected: Sequence[str | int]) -> float:
    if len(predicted) != len(expected):
        raise CalibrationError("predicted/expected разной длины")
    labels = sorted(set(expected) | set(predicted))
    scores = []
    for label in labels:
        tp = sum(1 for p, e in zip(predicted, expected, strict=True) if p == label and e == label)
        fp = sum(1 for p, e in zip(predicted, expected, strict=True) if p == label and e != label)
        fn = sum(1 for p, e in zip(predicted, expected, strict=True) if p != label and e == label)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        scores.append(2 * precision * recall / (precision + recall) if precision + recall else 0.0)
    return sum(scores) / len(scores) if scores else 0.0


def fit_isotonic(values: Sequence[float], targets: Sequence[float]) -> list[dict]:
    """PAVA: монотонная (неубывающая) калибровка score-головы."""
    if len(values) != len(targets):
        raise CalibrationError("values/targets разной длины")
    order = sorted(range(len(values)), key=lambda i: values[i])
    blocks: list[dict] = []
    for idx in order:
        blocks.append({"sum_w": 1.0, "sum_y": float(targets[idx]), "x": float(values[idx]), "x_sum": float(values[idx])})
        while len(blocks) >= 2 and blocks[-2]["sum_y"] / blocks[-2]["sum_w"] > blocks[-1]["sum_y"] / blocks[-1]["sum_w"]:
            b = blocks.pop()
            a = blocks.pop()
            blocks.append(
                {
                    "sum_w": a["sum_w"] + b["sum_w"],
                    "sum_y": a["sum_y"] + b["sum_y"],
                    "x": a["x"],
                    "x_sum": a["x_sum"] + b["x_sum"],
                }
            )
    return [
        {
            "x_min": b["x"],
            "x_max": b["x_sum"] / b["sum_w"] if b["sum_w"] else b["x"],
            "y": b["sum_y"] / b["sum_w"],
        }
        for b in blocks
    ]


def apply_isotonic(points: list[dict], value: float) -> float:
    for point in points:
        if value <= point["x_max"]:
            return float(point["y"])
    return float(points[-1]["y"]) if points else 0.0


@dataclass
class CalibrationArtifact:
    calibration_id: str
    method: str
    split: str
    temperature: float
    noul_threshold: float
    confidence_threshold: float
    n: int
    ece: float
    brier: float
    reliability: list[dict] = field(default_factory=list)
    extra: dict = field(default_factory=dict)

    def to_json(self, path: str | Path | None = None) -> dict:
        data = asdict(self)
        if path is not None:
            out = Path(path)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return data

    @classmethod
    def from_json(cls, path: str | Path) -> "CalibrationArtifact":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(**data)


def calibration_id(payload: dict) -> str:
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()[:16]


def calibrate_choice(
    scores: torch.Tensor,
    labels: torch.Tensor,
    *,
    split: str,
    noul_threshold: float,
    confidence_threshold: float,
    n_bins: int = 10,
    grid: Sequence[float] | None = None,
    method: str = "temperature_scaling",
) -> CalibrationArtifact:
    """Калибровка choice-readout. Вызывать только на calib-сплите (NFR-009)."""
    if split != "calib":
        raise CalibrationError(
            f"калибровка допустима только на split='calib' (получен {split!r}); NFR-009/AD-5"
        )
    scores = scores.float()
    labels = labels.long()
    temperature = fit_temperature(scores, labels, grid)
    probs = F.softmax(scores / temperature, dim=-1)
    confidence, predicted = probs.max(dim=-1)
    correct = (predicted == labels).float()
    result_ece = ece(confidence.tolist(), correct.tolist(), n_bins)
    result_brier = multiclass_brier(probs, labels)
    cid = calibration_id(
        {
            "method": method,
            "split": split,
            "temperature": round(temperature, 8),
            "noul_threshold": noul_threshold,
            "confidence_threshold": confidence_threshold,
            "n": int(scores.shape[0]),
        }
    )
    return CalibrationArtifact(
        calibration_id=cid,
        method=method,
        split=split,
        temperature=temperature,
        noul_threshold=noul_threshold,
        confidence_threshold=confidence_threshold,
        n=int(scores.shape[0]),
        ece=result_ece,
        brier=result_brier,
        reliability=reliability_curve(confidence.tolist(), correct.tolist(), n_bins),
        extra={"n_classes": int(scores.shape[1]), "argmax_accuracy": float(correct.mean())},
    )
