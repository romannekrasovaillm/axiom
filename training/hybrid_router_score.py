#!/usr/bin/env python3
"""Скоринг гибридного роутера «правила → модель» на сохранённых предсказаниях carve-out.

Три стратегии на одних и тех же промптах (один и тот же verifier / ok-флаг):
  * rules-only  — ответ детерминированных правил (`training/rules_baseline.py`);
  * model-only  — ответ сохранённой модели;
  * hybrid      — политика v1 (rule-first) или v2 (по типу совпадения match_type):
      v1: правило, если raw != "null"; иначе модель;
      v2: abstain → отказ без модели; exact_template | r4_findings | r9_contract → правила;
          иначе (inferred | no_match) → модель.

Сигнал переключения доступен в проде без меток (gold): выводы правил — `raw`/`match_type`
(см. `rule_exact_match`, `rule_match_type`). Метки (`ok`/`expect`) для маршрутизации
не используются, только для последующей оценки.

Метрики по каждому срезу:
  * accuracy каждой из трёх стратегий + парный bootstrap 95 % CI (перевыборка задач,
    одни и те же индексы для всех стратегий в ресэмпле);
  * harm — правило было право, а гибрид ошибся; gain — правило ошиблось, а гибрид прав;
    для model-only считается по всем парам, для hybrid — на маршрутизированных/переопределённых
    парах (rules-only: harm = gain = 0, модель не используется);
  * доля промптов, ушедших к модели (routed), и действия политики v2 (rule/model/abstain).

Входы — сохранённые JSON-предсказания:
  * правила: `training/results/rules_carveout.json` (rows: id, role, subtype, ok, raw, match_type);
  * модель: `training/runs/<run>-thinkeval.json` (rows: id, role, ok, raw) либо JSON со
    `slices` (dict/list), где у срезов есть `rows` (rows: id, role, ok, ...).
Дубли id выравниваются по вхождению (`id#occN`), как в `compare_rules_model.py`.

Режимы запуска (CPU, без GPU):
  python3 training/hybrid_router_score.py [--policy v1|v2]
      авто: если готовы все 3 сида финальной цепочки ckpt1658
      (training/runs/ax199-final-s{1337,2027,31337}-prefill-thinkeval.json), считает их;
      иначе — доступные сохранённые сиды TUNE-6, затем TUNE-5c (валидные prefill-прогоны).
  python3 training/hybrid_router_score.py --policy v2 --final-3seed
      строго 3 сида ckpt1658 для политики v2; если файлов ещё нет — понятная ошибка и
      ненулевой код возврата (одна и та же команда после завершения цепочки ADR-019 Am.57).
  python3 training/hybrid_router_score.py --rules ... --model a.json --model b.json
      явные входы (можно повторять --model).

Выходы по умолчанию:
  v1: training/results/hybrid_router_score.json  и training/results/hybrid_router_report.md
  v2: training/results/hybrid_router_v2_score.json и training/results/hybrid_router_v2_report.md
  (в JSON обоих режимов есть slices_by_policy с v1 и v2).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import sys
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "training" / "results"

DEFAULT_BOOTSTRAP = 4000  # >= 2000 по критерию приёмки
DEFAULT_SEED = 1337       # зафиксирован
FINAL_SEEDS = (1337, 2027, 31337)
FINAL_RUN_TMPL = "training/runs/ax199-final-s{seed}-prefill-thinkeval.json"
DEFAULT_RULES = "training/results/rules_carveout.json"
DEFAULT_OUT_JSON = "training/results/hybrid_router_score.json"
DEFAULT_OUT_REPORT = "training/results/hybrid_router_report.md"

SWITCH_SIGNAL = "rules_abstain"
SWITCH_SIGNAL_V2 = "rules_match_type"
# Допустимые значения raw, означающие «правило не дало точного совпадения» (abstain/no-match).
ABSTAIN_RAW = {"null", "none", ""}

# Политики гибрида:
#   v1 — rule-first по raw == "null": не-null → правило, null → модель;
#   v2 — по типу совпадения rules_baseline (match_type, без эталонных меток):
#        abstain → отказ без модели; exact_template | r4_findings | r9_contract → правила;
#        иначе (inferred / no_match) → модель.
POLICIES = ("v1", "v2")
MATCH_TYPES = ("exact_template", "inferred", "abstain", "no_match")
RULE_ALWAYS_ROLES = ("r4_findings", "r9_contract")
DEFAULT_OUT_JSON_V2 = "training/results/hybrid_router_v2_score.json"
DEFAULT_OUT_REPORT_V2 = "training/results/hybrid_router_v2_report.md"
EXT_RULES_PATH = "training/results/rules_abstain_ext.json"
EXT_MODEL_SUFFIX = "-abstain-ext-prefill-thinkeval.json"


# ---------------------------------------------------------------------------
# Загрузка и нормализация сохранённых предсказаний
# ---------------------------------------------------------------------------
def mcnemar_exact(b: int, c: int) -> dict:
    """Двусторонний точный тест Мак-Немара по числам расходящихся пар b и c.

    b — правило право, кандидат ошибся (harm); c — правило ошибся, кандидат прав (gain).
    При n = b + c = 0 тест не определён → p = 1.0 (нет свидетельств различия).
    """
    b, c = int(b), int(c)
    n = b + c
    if n == 0:
        return {"b": 0, "c": 0, "n_discordant": 0, "p_value": 1.0}
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) / float(2 ** n)
    p = min(1.0, 2.0 * tail)
    # 6 значащих цифр, чтобы очень малые p не превращались в 0.0
    return {"b": b, "c": c, "n_discordant": n, "p_value": float(f"{p:.6g}")}


def _sha256_file(path) -> str | None:
    """SHA-256 файла; None, если файла нет (хеш не выдумываем)."""
    try:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return None


def _as_bool(value) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    return str(value).strip().lower() in {"true", "1", "yes", "y", "ok", "pass"}


def _as_float(value, default=0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def occurrence_keys(rows: list[dict]) -> list[str]:
    """Уникальный ключ id#occN: в carve-out часть id повторяется для разных задач."""
    seen: dict[str, int] = {}
    out: list[str] = []
    for row in rows:
        rid = str(row.get("id", ""))
        n = seen.get(rid, 0)
        out.append(f"{rid}#occ{n}")
        seen[rid] = n + 1
    return out


def rows_by_occurrence(rows: list[dict]) -> dict[str, dict]:
    return dict(zip(occurrence_keys(rows), rows))


def _rows_with_meta(obj, slice_name: str | None = None) -> list[dict]:
    """Достаёт список предсказаний из JSON: rows или slices[*].rows."""
    if isinstance(obj, list):
        return [r for r in obj if isinstance(r, dict)]
    if not isinstance(obj, dict):
        raise ValueError("ожидался JSON-объект или список предсказаний")
    if isinstance(obj.get("rows"), list):
        return [r for r in obj["rows"] if isinstance(r, dict)]
    slices = obj.get("slices")
    if isinstance(slices, dict):
        items = slices.items()
    elif isinstance(slices, list):
        items = [(s.get("slice") or s.get("name") or str(i), s) for i, s in enumerate(slices)]
    else:
        items = []
    rows: list[dict] = []
    for name, sl in items:
        if slice_name is not None and name != slice_name:
            continue
        if not isinstance(sl, dict):
            continue
        if isinstance(sl.get("rows"), list):
            for r in sl["rows"]:
                if isinstance(r, dict):
                    rr = dict(r)
                    rr.setdefault("slice", sl.get("slice") or sl.get("name") or name)
                    rows.append(rr)
    if rows:
        return rows
    raise ValueError(
        "в JSON нет предсказаний: ожидались rows[] или slices{...}.rows[] "
        "(агрегированные slices без per-task rows не годятся для парного bootstrap)"
    )


def load_predictions_file(path: str | Path, slice_name: str | None = None) -> tuple[list[dict], dict]:
    path = Path(path)
    obj = json.loads(path.read_text(encoding="utf-8"))
    rows = _rows_with_meta(obj, slice_name)
    meta = {}
    if isinstance(obj, dict):
        for k in ("predictor", "model", "run", "seed", "protocol", "ts", "acc", "slice", "mode"):
            if k in obj and not isinstance(obj[k], (list, dict)):
                meta[k] = obj[k]
    meta["path"] = str(path)
    return rows, meta


def rule_exact_match(rule_row: dict) -> bool:
    """Unlabeled-сигнал прода: дало ли правило точный ответ (True) или abstain/no-match (False).

    Использует только вывод правила (`raw`/`pred`/`abstain`/`exact_match`), не `ok` и не метки.
    """
    if "exact_match" in rule_row:
        return _as_bool(rule_row["exact_match"])
    if "abstain" in rule_row:
        return not _as_bool(rule_row["abstain"])
    raw = rule_row.get("raw", rule_row.get("pred"))
    if raw is None:
        return False
    text = str(raw).strip()
    return text.lower() not in ABSTAIN_RAW


def _load_rules_baseline():
    """Ленивый импорт rules_baseline (для классификации match_type по prompt, без меток)."""
    try:
        import rules_baseline as RB  # noqa: WPS433
        return RB
    except Exception:  # noqa: BLE001
        try:
            here = str(Path(__file__).resolve().parent)
            if here not in sys.path:
                sys.path.insert(0, here)
            import rules_baseline as RB  # noqa: WPS433
            return RB
        except Exception:  # noqa: BLE001
            return None


def rule_match_type(rule_row: dict, ctx: dict | None = None, key: str | None = None) -> str:
    """Тип совпадения правила: из поля match_type либо выводится по prompt/raw (без меток).

    `match_type` в строке — предпочтительный источник (его публикует rules_baseline).
    Для старых сохранённых строк без match_type тип вычисляется по промпту через
    `rules_baseline.classify_match` (или по raw, если промпта нет). Поле `ok` не читается.
    """
    mt = rule_row.get("match_type")
    if isinstance(mt, str) and mt in MATCH_TYPES:
        return mt
    if "abstain" in rule_row and _as_bool(rule_row["abstain"]):
        return "abstain"
    if "exact_match" in rule_row and "match_type" not in rule_row:
        return "exact_template" if _as_bool(rule_row["exact_match"]) else "no_match"
    prompt = None
    if ctx and key is not None:
        prompt = ctx.get("prompt_by_key", {}).get(key)
    if prompt is not None:
        RB = _load_rules_baseline()
        if RB is not None and hasattr(RB, "classify_match"):
            try:
                role = str(rule_row.get("role", ""))
                raw = rule_row.get("raw", rule_row.get("pred", ""))
                return RB.classify_match(role, prompt, raw)
            except Exception:  # noqa: BLE001
                pass
    raw = rule_row.get("raw", rule_row.get("pred"))
    if raw is None or str(raw).strip().lower() in ABSTAIN_RAW:
        return "no_match"
    return "inferred"


def v2_action(match_type: str, role: str) -> str:
    """Действие политики v2: 'rule' | 'model' | 'abstain' (отказ без модели)."""
    if match_type == "abstain":
        return "abstain"
    if match_type == "exact_template" or role in RULE_ALWAYS_ROLES:
        return "rule"
    return "model"


def route_action(rule_row: dict, policy: str = "v1", match_type: str | None = None) -> str:
    """Действие гибрида по строке правила: 'rule' | 'model' | 'abstain'."""
    if policy not in POLICIES:
        raise ValueError(f"неизвестная политика: {policy!r} (ожидалось {POLICIES})")
    if policy == "v1":
        return "rule" if rule_exact_match(rule_row) else "model"
    mt = match_type if match_type in MATCH_TYPES else rule_match_type(rule_row)
    return v2_action(mt, str(rule_row.get("role", "")))


def routes_to_model(rule_row: dict, signal: str = SWITCH_SIGNAL, policy: str = "v1",
                    match_type: str | None = None) -> bool:
    """True — промпт уходит к модели (для v2: действие 'model'; abstain/rule — False)."""
    if policy not in POLICIES:
        raise ValueError(f"неизвестная политика: {policy!r} (ожидалось {POLICIES})")
    if policy == "v1":
        if signal != SWITCH_SIGNAL:
            raise ValueError(f"неизвестный сигнал переключения: {signal!r}")
        return route_action(rule_row, "v1") == "model"
    if signal not in (SWITCH_SIGNAL, SWITCH_SIGNAL_V2):
        raise ValueError(f"неизвестный сигнал переключения: {signal!r}")
    return route_action(rule_row, "v2", match_type=match_type) == "model"


# ---------------------------------------------------------------------------
# Срезы carve-out (та же логика подтипов, что в ax199_slices_3seed.py)
# ---------------------------------------------------------------------------
def _load_subtype_context(root: Path, rules_rows: list[dict]) -> dict:
    ctx: dict = {"prompt_by_key": {}, "by_prompt": {}, "task_by_key": {}, "refusal_ok_by_key": {}}
    cv_path = root / "training/data/sft_carveout.jsonl"
    if cv_path.exists():
        try:
            cv_rows = [json.loads(line) for line in cv_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            if len(cv_rows) == len(rules_rows):
                keys = occurrence_keys(rules_rows)
                ctx["prompt_by_key"] = dict(
                    zip(keys, [r.get("prompt", "") for r in cv_rows])
                )
                ctx["task_by_key"] = dict(
                    zip(keys, [r.get("task") for r in cv_rows])
                )
        except (OSError, ValueError):
            pass
    v11_path = root / "evals/archspine-sim/v1.1/tasks/train.jsonl"
    if v11_path.exists():
        try:
            by_prompt = {}
            for line in v11_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                t = json.loads(line)
                if t.get("prompt"):
                    by_prompt[t["prompt"]] = t.get("subtype")
            ctx["by_prompt"] = by_prompt
        except (OSError, ValueError):
            pass
    return ctx


def resolve_subtype(key: str, row: dict, ctx: dict) -> str:
    rid = str(row.get("id", ""))
    if rid.split("/")[0] == "traj" or "#s" in rid:
        return "traj-step"
    p11 = ctx["by_prompt"].get(ctx["prompt_by_key"].get(key, ""))
    if p11:
        return "paraphrase_v1.1" if p11 == "paraphrase" else p11
    st2 = row.get("subtype")
    if st2 == "paraphrase":
        return "paraphrase_v1"
    if st2 and st2 not in ("r2_call",):
        return st2
    has_prompt = bool(ctx["prompt_by_key"].get(key))
    if has_prompt and not rule_exact_match(row):
        return "abstain_v1"
    return "r2_v1_other"


def _is_ext_row(p: dict) -> bool:
    return p.get("subtype") == "abstain_ext"


def _canonical_predicates(n_total: int):
    hard = ("paraphrase_v1.1", "distractor")
    abstain = ("abstain_plain", "abstain_hard", "abstain_ext")
    not_ext = lambda p: not _is_ext_row(p)
    return [
        ("r2_call", "carve-out/r2_call", lambda p: p["role"] == "r2_call" and not_ext(p)),
        ("r4_findings", "carve-out/r4_findings", lambda p: p["role"] == "r4_findings"),
        ("r9_contract", "carve-out/r9_contract", lambda p: p["role"] == "r9_contract"),
        ("paraphrase_v1.1", "carve-out/r2/paraphrase_v1.1",
         lambda p: p["role"] == "r2_call" and p["subtype"] == "paraphrase_v1.1"),
        ("paraphrase_v1", "carve-out/r2/paraphrase_v1",
         lambda p: p["role"] == "r2_call" and p["subtype"] == "paraphrase_v1"),
        ("distractor", "carve-out/r2/distractor",
         lambda p: p["role"] == "r2_call" and p["subtype"] == "distractor"),
        ("abstain_plain", "carve-out/r2/abstain_plain",
         lambda p: p["role"] == "r2_call" and p["subtype"] == "abstain_plain"),
        ("abstain_hard", "carve-out/r2/abstain_hard",
         lambda p: p["role"] == "r2_call" and p["subtype"] == "abstain_hard"),
        ("abstain_ext", "abstain-ext (eval_ext, 17)",
         lambda p: p["role"] == "r2_call" and p["subtype"] == "abstain_ext"),
        ("r2_v1_other", "carve-out/r2/r2_v1_other",
         lambda p: p["role"] == "r2_call" and p["subtype"] == "r2_v1_other"),
        ("traj-step", "carve-out/r2/traj-step",
         lambda p: p["role"] == "r2_call" and p["subtype"] == "traj-step"),
        ("hard", "carve-out/r2/hard (paraphrase+distractor)",
         lambda p: p["role"] == "r2_call" and p["subtype"] in hard),
        ("abstain", "abstain (plain+hard+ext)",
         lambda p: p["role"] == "r2_call" and p["subtype"] in abstain),
        ("overall", f"carve-out ({n_total}, non-dns)", not_ext),
    ]


def build_slices(pairs: list[dict], subtype_ctx: dict | None = None, root: Path | None = None) -> "OrderedDict[str, dict]":
    """Группирует пары по срезам. pairs — список dict с key/id/role/subtype/rule_ok/model_ok/route.

    Если у всех строк задано явное поле `slice` (например, синтетика/готовый json slices),
    используются только явные срезы. Иначе — стандартные срезы carve-out.
    """
    for p in pairs:
        if not p.get("subtype"):
            p["subtype"] = resolve_subtype(p["key"], p.get("_rule_row", {}), subtype_ctx or {"prompt_by_key": {}, "by_prompt": {}})
    explicit = [p.get("slice") for p in pairs]
    groups: "OrderedDict[str, dict]" = OrderedDict()
    if pairs and all(explicit):
        for p in pairs:
            name = str(p["slice"])
            g = groups.setdefault(name, {"key": name, "name": name, "predicate": None, "items": []})
            g["items"].append(p)
        return groups
    n_total = sum(1 for p in pairs if not _is_ext_row(p))
    for skey, name, pred in _canonical_predicates(n_total):
        items = [p for p in pairs if pred(p)]
        if items:
            groups[name] = {"key": skey, "name": name, "predicate": None, "items": items}
    return groups


# ---------------------------------------------------------------------------
# Парные метрики и bootstrap
# ---------------------------------------------------------------------------
def _refusal_ok(rule_row: dict, rule_ok: float, key: str, ctx: dict) -> float:
    """Корректность отказа (null) для действия abstain политики v2.

    Если правило уже вернуло null — это тот же ответ, что у правила (rule_ok).
    Явный refusal_ok/abstain_ok в строке имеет приоритет; иначе при не-null raw
    отказ проверяется через verifier по task из контекста (метки при маршрутизации не читаются).
    """
    for fld in ("refusal_ok", "abstain_ok"):
        if fld in rule_row:
            return 1.0 if _as_bool(rule_row[fld]) else 0.0
    raw = rule_row.get("raw", rule_row.get("pred"))
    if raw is None or str(raw).strip().lower() in ABSTAIN_RAW:
        return float(rule_ok)
    if key in ctx.get("refusal_ok_by_key", {}):
        return float(ctx["refusal_ok_by_key"][key])
    task = ctx.get("task_by_key", {}).get(key)
    if task is not None:
        try:
            sim_dir = str(ROOT / "evals/archspine-sim/v1")
            if sim_dir not in sys.path:
                sys.path.insert(0, sim_dir)
            import sim as S  # noqa: WPS433
            if task.get("role") == "decide_next_step":
                ok = S.verify_dns(task, "null")["ok"]
            else:
                grammar = {t["name"]: t for t in json.loads(
                    (ROOT / "evals/archspine-sim/v1/harness/grammar-mcp-0.8.31.json").read_text(encoding="utf-8")
                )["tools"]}
                ok = S.verify(task, "null", grammar, None)["ok"]
            ctx.setdefault("refusal_ok_by_key", {})[key] = bool(ok)
            return 1.0 if ok else 0.0
        except Exception:  # noqa: BLE001
            pass
    return float(rule_ok)


def join_predictions(rules_rows: list[dict], model_rows: list[dict], subtype_ctx: dict | None = None,
                     policy: str = "v1") -> dict:
    """Сопоставляет предсказания правил и модели на одних промптах (по id#occN).

    Для каждой пары считаются исходы обеих политик: v1 (rule-first по raw == null)
    и v2 (по match_type: abstain → отказ, exact_template/r4/r9 → правило, иначе → модель).
    """
    if policy not in POLICIES:
        raise ValueError(f"неизвестная политика: {policy!r} (ожидалось {POLICIES})")
    if subtype_ctx is None:
        subtype_ctx = _load_subtype_context(ROOT, rules_rows)
    rule_map = rows_by_occurrence(rules_rows)
    model_map = rows_by_occurrence(model_rows)
    pairs = []
    unmatched_rules = []
    for key, rrow in rule_map.items():
        if key not in model_map:
            unmatched_rules.append(key)
            continue
        mrow = model_map[key]
        role = rrow.get("role", mrow.get("role", ""))
        r_ok = 1.0 if _as_bool(rrow.get("ok")) else 0.0
        m_ok = 1.0 if _as_bool(mrow.get("ok")) else 0.0
        # v1: rule-first по raw == "null"
        route_v1 = routes_to_model(rrow, policy="v1")
        hybrid_ok_v1 = m_ok if route_v1 else r_ok
        # v2: по типу совпадения (без меток)
        mt = rule_match_type(rrow, subtype_ctx, key)
        action_v2 = v2_action(mt, str(role))
        route_v2 = action_v2 == "model"
        if action_v2 == "rule":
            hybrid_ok_v2 = r_ok
        elif action_v2 == "model":
            hybrid_ok_v2 = m_ok
        else:
            hybrid_ok_v2 = _refusal_ok(rrow, r_ok, key, subtype_ctx)
        if policy == "v1":
            route, hybrid_ok, action = route_v1, hybrid_ok_v1, ("model" if route_v1 else "rule")
        else:
            route, hybrid_ok, action = route_v2, hybrid_ok_v2, action_v2
        pairs.append({
            "key": key,
            "id": rrow.get("id", mrow.get("id")),
            "role": role,
            "subtype": resolve_subtype(key, rrow, subtype_ctx) if subtype_ctx else (rrow.get("subtype") or ""),
            "slice": rrow.get("slice") or mrow.get("slice"),
            "rule_ok": r_ok,
            "model_ok": m_ok,
            "hybrid_ok": hybrid_ok,
            "route": bool(route),
            "action": action,
            "match_type": mt,
            "hybrid_ok_v1": hybrid_ok_v1,
            "route_v1": bool(route_v1),
            "hybrid_ok_v2": hybrid_ok_v2,
            "route_v2": bool(route_v2),
            "action_v2": action_v2,
            "rule_raw": rrow.get("raw", rrow.get("pred", "")),
            "exact_match": rule_exact_match(rrow),
            "_rule_row": rrow,
        })
    unmatched_model = [k for k in model_map if k not in rule_map]
    return {
        "pairs": pairs,
        "n_rules": len(rule_map),
        "n_model": len(model_map),
        "n_matched": len(pairs),
        "unmatched_rules": len(unmatched_rules),
        "unmatched_model": len(unmatched_model),
        "subtype_ctx": subtype_ctx,
        "policy": policy,
    }


def _percentile(sorted_values: list[float], q: float) -> float:
    if not sorted_values:
        return float("nan")
    pos = (len(sorted_values) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return sorted_values[lo]
    frac = pos - lo
    return sorted_values[lo] * (1.0 - frac) + sorted_values[hi] * frac


def _clean_number(x: float):
    x = float(x)
    if abs(x - round(x)) < 1e-9:
        return int(round(x))
    return round(x, 3)


def _clean_rate(x: float) -> float:
    return round(float(x), 4)


def _clean_pp(x: float) -> float:
    return round(float(x), 2)


def score_items(items: list[dict], n_boot: int = DEFAULT_BOOTSTRAP, seed: int = DEFAULT_SEED,
                policy: str = "v1") -> dict:
    """Считает accuracy/harm/gain трёх стратегий + парный bootstrap CI.

    items: список dict с rule_ok (0/1), model_ok (0/1 или среднее по сидам), route (bool);
    опционально hybrid_ok (готовый исход гибрида: для v2 abstain → отказ),
    action ('rule'|'model'|'abstain') и match_type (для сводок).
    В каждом bootstrap-ресэмпле используются одни и те же индексы для всех стратегий.
    """
    if n_boot < 1:
        raise ValueError("n_boot должен быть >= 1")
    n = len(items)
    if n == 0:
        raise ValueError("пустой срез")
    r = [float(it["rule_ok"]) for it in items]
    m = [float(it["model_ok"]) for it in items]
    route = [1.0 if it["route"] else 0.0 for it in items]
    h = [float(it["hybrid_ok"]) if "hybrid_ok" in it else (m[i] if route[i] else r[i]) for i, it in enumerate(items)]

    # pair-level harm/gain: модель испортила верный ответ правила / починила неверный
    m_harm_i = [r[i] * (1.0 - m[i]) for i in range(n)]
    m_gain_i = [(1.0 - r[i]) * m[i] for i in range(n)]
    # hybrid-вклад: учитывается итоговый ответ гибрида (модель на route=1; для v2 — и отказ)
    h_harm_i = [r[i] * (1.0 - h[i]) for i in range(n)]
    h_gain_i = [(1.0 - r[i]) * h[i] for i in range(n)]

    sums = {
        "rule": sum(r), "model": sum(m), "hybrid": sum(h),
        "m_harm": sum(m_harm_i), "m_gain": sum(m_gain_i),
        "h_harm": sum(h_harm_i), "h_gain": sum(h_gain_i),
    }
    routed_count = sum(1 for x in route if x)
    point = {
        "rule": sums["rule"] / n, "model": sums["model"] / n, "hybrid": sums["hybrid"] / n,
        "model_delta": (sums["model"] - sums["rule"]) / n * 100.0,
        "hybrid_delta": (sums["hybrid"] - sums["rule"]) / n * 100.0,
        "hybrid_delta_model": (sums["hybrid"] - sums["model"]) / n * 100.0,
    }

    rnd = random.Random(seed)
    boot_keys = ("rule", "model", "hybrid", "m_harm", "m_gain", "h_harm", "h_gain")
    boot = {k: [] for k in boot_keys}
    boot_delta_model = []
    boot_delta_hybrid = []
    boot_delta_hybrid_vs_model = []
    for _ in range(n_boot):
        idx = [rnd.randrange(n) for _ in range(n)]
        b_rule = 0.0
        b_model = 0.0
        b_hybrid = 0.0
        b_mh = 0.0
        b_mg = 0.0
        b_hh = 0.0
        b_hg = 0.0
        for i in idx:
            b_rule += r[i]
            b_model += m[i]
            b_hybrid += h[i]
            b_mh += m_harm_i[i]
            b_mg += m_gain_i[i]
            b_hh += h_harm_i[i]
            b_hg += h_gain_i[i]
        boot["rule"].append(b_rule)
        boot["model"].append(b_model)
        boot["hybrid"].append(b_hybrid)
        boot["m_harm"].append(b_mh)
        boot["m_gain"].append(b_mg)
        boot["h_harm"].append(b_hh)
        boot["h_gain"].append(b_hg)
        boot_delta_model.append((b_model - b_rule) / n * 100.0)
        boot_delta_hybrid.append((b_hybrid - b_rule) / n * 100.0)
        boot_delta_hybrid_vs_model.append((b_hybrid - b_model) / n * 100.0)
    for k in boot:
        boot[k].sort()
    boot_delta_model.sort()
    boot_delta_hybrid.sort()
    boot_delta_hybrid_vs_model.sort()

    def ci_frac(vals: list[float]) -> list[float]:
        return [_clean_rate(_percentile(vals, 0.025) / n), _clean_rate(_percentile(vals, 0.975) / n)]

    def ci_count(vals: list[float]) -> list[float]:
        return [_clean_number(_percentile(vals, 0.025)), _clean_number(_percentile(vals, 0.975))]

    def ci_pp(vals: list[float]) -> list[float]:
        return [_clean_pp(_percentile(vals, 0.025)), _clean_pp(_percentile(vals, 0.975))]

    # rules-only: модель не участвует, harm = gain = 0 по определению
    rules_only = {
        "accuracy": _clean_rate(point["rule"]),
        "accuracy_ci95": ci_frac(boot["rule"]),
        "harm": 0, "harm_rate": 0.0, "harm_ci95": [0, 0],
        "gain": 0, "gain_rate": 0.0, "gain_ci95": [0, 0],
        "delta_vs_rules_pp": 0.0, "delta_vs_rules_ci95_pp": [0.0, 0.0],
    }
    model_only = {
        "accuracy": _clean_rate(point["model"]),
        "accuracy_ci95": ci_frac(boot["model"]),
        "harm": _clean_number(sums["m_harm"]),
        "harm_rate": _clean_rate(sums["m_harm"] / n),
        "harm_ci95": ci_count(boot["m_harm"]),
        "gain": _clean_number(sums["m_gain"]),
        "gain_rate": _clean_rate(sums["m_gain"] / n),
        "gain_ci95": ci_count(boot["m_gain"]),
        "delta_vs_rules_pp": _clean_pp(point["model_delta"]),
        "delta_vs_rules_ci95_pp": ci_pp(boot_delta_model),
    }
    hybrid = {
        "accuracy": _clean_rate(point["hybrid"]),
        "accuracy_ci95": ci_frac(boot["hybrid"]),
        "harm": _clean_number(sums["h_harm"]),
        "harm_rate": _clean_rate(sums["h_harm"] / n),
        "harm_ci95": ci_count(boot["h_harm"]),
        "gain": _clean_number(sums["h_gain"]),
        "gain_rate": _clean_rate(sums["h_gain"] / n),
        "gain_ci95": ci_count(boot["h_gain"]),
        "delta_vs_rules_pp": _clean_pp(point["hybrid_delta"]),
        "delta_vs_rules_ci95_pp": ci_pp(boot_delta_hybrid),
        "delta_vs_model_pp": _clean_pp(point["hybrid_delta_model"]),
        "delta_vs_model_ci95_pp": ci_pp(boot_delta_hybrid_vs_model),
    }
    # Парный точный тест Мак-Немара (L11): определён, только когда исходы бинарные (один сид).
    # Для объединённых по сидам (дробных) исходов — "available": false и опора на парный bootstrap CI.
    if all(float(v) in (0.0, 1.0) for v in (r + m + h)):
        def _mcnemar_pair(base: list[float], cand: list[float]) -> dict:
            b = sum(1 for x, y in zip(base, cand) if x == 1.0 and y == 0.0)
            c = sum(1 for x, y in zip(base, cand) if x == 0.0 and y == 1.0)
            return mcnemar_exact(b, c)

        significance = {
            "method": "exact McNemar (two-sided binomial test on discordant pairs)",
            "available": True,
            "hybrid_vs_rules": _mcnemar_pair(r, h),
            "model_vs_rules": _mcnemar_pair(r, m),
            "hybrid_vs_model": _mcnemar_pair(m, h),
        }
    else:
        significance = {
            "method": "exact McNemar (two-sided binomial test on discordant pairs)",
            "available": False,
            "reason": "pooled multi-seed outcomes are fractional; significance per seed is in slices_by_policy",
        }
    out = {
        "n": n,
        "routed": {"count": routed_count, "frac": _clean_rate(routed_count / n)},
        "switch_signal": SWITCH_SIGNAL if policy == "v1" else SWITCH_SIGNAL_V2,
        "policy": policy,
        "strategies": {
            "rules_only": rules_only,
            "model_only": model_only,
            "hybrid": hybrid,
        },
        "counts": {
            "rules_ok": _clean_number(sums["rule"]),
            "model_ok": _clean_number(sums["model"]),
            "hybrid_ok": _clean_number(sums["hybrid"]),
            "pair_harm_rule_ok_model_wrong": _clean_number(sums["m_harm"]),
            "pair_gain_rule_wrong_model_ok": _clean_number(sums["m_gain"]),
            "hybrid_harm_routed_rule_ok_model_wrong": _clean_number(sums["h_harm"]),
            "hybrid_gain_routed_rule_wrong_model_ok": _clean_number(sums["h_gain"]),
        },
        "bootstrap": {
            "n_resamples": n_boot,
            "seed": seed,
            "method": "paired percentile bootstrap by tasks (same indices for all strategies)",
        },
        "significance": significance,
    }
    if any("action" in it for it in items):
        actions = {"rule": 0, "model": 0, "abstain": 0}
        for it in items:
            a = it.get("action") or ("model" if it.get("route") else "rule")
            actions[a] = actions.get(a, 0) + 1
        out["actions"] = actions
    mt_counts = {}
    for it in items:
        mt = it.get("match_type")
        if mt in MATCH_TYPES:
            mt_counts[mt] = mt_counts.get(mt, 0) + 1
    if mt_counts:
        out["match_type_counts"] = {k: mt_counts[k] for k in MATCH_TYPES if k in mt_counts}
    return out


def _policy_item(p: dict, policy: str) -> dict:
    if policy == "v1":
        route = p.get("route_v1", p.get("route", False))
        h_ok = p.get("hybrid_ok_v1", p.get("hybrid_ok", p["model_ok"] if route else p["rule_ok"]))
        action = "model" if route else "rule"
    else:
        route = p.get("route_v2", p.get("route", False))
        h_ok = p.get("hybrid_ok_v2", p.get("hybrid_ok", p["model_ok"] if route else p["rule_ok"]))
        action = p.get("action_v2", "model" if route else "rule")
    item = {"rule_ok": p["rule_ok"], "model_ok": p["model_ok"], "route": route, "hybrid_ok": h_ok,
            "action": action}
    if p.get("match_type") in MATCH_TYPES:
        item["match_type"] = p["match_type"]
    return item


def score_pairs(pairs: list[dict], subtype_ctx: dict | None = None, root: Path | None = None,
                n_boot: int = DEFAULT_BOOTSTRAP, seed: int = DEFAULT_SEED,
                policy: str = "v1") -> list[dict]:
    if policy not in POLICIES:
        raise ValueError(f"неизвестная политика: {policy!r} (ожидалось {POLICIES})")
    groups = build_slices(pairs, subtype_ctx=subtype_ctx, root=root)
    out = []
    for name, g in groups.items():
        items = [_policy_item(p, policy) for p in g["items"]]
        metrics = score_items(items, n_boot=n_boot, seed=seed, policy=policy)
        metrics["slice"] = name
        metrics["slice_key"] = g["key"]
        out.append(metrics)
    return out


# ---------------------------------------------------------------------------
# Мульти-сид агрегация (среднее по задачам/сидам, как в compare_rules_model.py)
# ---------------------------------------------------------------------------
def _pool_seeds(seed_pairs: list[list[dict]], subtype_ctx: dict | None = None, root: Path | None = None) -> list[dict]:
    """Объединяет пары нескольких сидов: по каждой задаче среднее model_ok среди сидов."""
    if len(seed_pairs) == 1:
        return seed_pairs[0]
    maps = [{p["key"]: p for p in pairs} for pairs in seed_pairs]
    first_by_key = {p["key"]: p for p in seed_pairs[0]}
    common = [p["key"] for p in seed_pairs[0] if all(p["key"] in mp for mp in maps)]
    pooled = []
    for key in common:
        base = dict(first_by_key[key])
        model_vals = [float(mp[key]["model_ok"]) for mp in maps]
        model_ok = sum(model_vals) / len(model_vals)
        base["model_ok"] = model_ok
        base["model_ok_by_seed"] = model_vals
        # v1
        route_v1 = base.get("route_v1", base.get("route"))
        base["route_v1"] = route_v1
        base["hybrid_ok_v1"] = model_ok if route_v1 else base["rule_ok"]
        # v2
        route_v2 = base.get("route_v2", base.get("route"))
        action_v2 = base.get("action_v2", "model" if route_v2 else "rule")
        base["route_v2"] = route_v2
        base["action_v2"] = action_v2
        if action_v2 == "model":
            base["hybrid_ok_v2"] = model_ok
        elif action_v2 == "rule":
            base["hybrid_ok_v2"] = base["rule_ok"]
        else:  # abstain: вердикт отказа от сида не зависит
            base["hybrid_ok_v2"] = base.get("hybrid_ok_v2", base["rule_ok"])
        base["route"] = route_v1
        base["hybrid_ok"] = base["hybrid_ok_v1"]
        pooled.append(base)
    return pooled


def score_seed(rules_rows: list[dict], model_rows: list[dict], subtype_ctx: dict,
               n_boot: int = DEFAULT_BOOTSTRAP, seed: int = DEFAULT_SEED,
               policy: str = "v1") -> dict:
    joined = join_predictions(rules_rows, model_rows, subtype_ctx=subtype_ctx, policy=policy)
    slices_by_policy = {
        pol: score_pairs(joined["pairs"], subtype_ctx=subtype_ctx, n_boot=n_boot, seed=seed, policy=pol)
        for pol in POLICIES
    }
    return {
        "n_matched": joined["n_matched"],
        "n_rules": joined["n_rules"],
        "n_model": joined["n_model"],
        "unmatched_rules": joined["unmatched_rules"],
        "unmatched_model": joined["unmatched_model"],
        "pairs": joined["pairs"],
        "slices": slices_by_policy[policy],
        "slices_by_policy": slices_by_policy,
    }


def combine_seeds(seed_results: list[dict], subtype_ctx: dict, n_boot: int = DEFAULT_BOOTSTRAP,
                  seed: int = DEFAULT_SEED, policy: str = "v1") -> dict | None:
    if len(seed_results) <= 1:
        return None
    pooled_pairs = _pool_seeds([r["pairs"] for r in seed_results])
    slices = score_pairs(pooled_pairs, subtype_ctx=subtype_ctx, n_boot=n_boot, seed=seed, policy=policy)
    # all-seed harm/gain (как в compare_rules_model): все сиды ошиблись/правы
    groups = build_slices(pooled_pairs, subtype_ctx=subtype_ctx)
    route_key = "route_v1" if policy == "v1" else "route_v2"
    for sl in slices:
        items = groups[sl["slice"]]["items"]
        idx_by_key = {p["key"]: i for i, p in enumerate(pooled_pairs)}
        rules_ok = [p["rule_ok"] > 0.5 for p in pooled_pairs]
        per_model = [p.get("model_ok_by_seed", [p["model_ok"]]) for p in pooled_pairs]
        harm_all = 0
        gain_all = 0
        h_harm_all = 0
        h_gain_all = 0
        for p in items:
            i = idx_by_key[p["key"]]
            vals = per_model[i]
            routed = p.get(route_key, p.get("route"))
            if rules_ok[i] and all(v < 0.5 for v in vals):
                harm_all += 1
                if routed:
                    h_harm_all += 1
            if (not rules_ok[i]) and all(v > 0.5 for v in vals):
                gain_all += 1
                if routed:
                    h_gain_all += 1
        sl["all_seed_counts"] = {
            "model_harm": harm_all, "model_gain": gain_all,
            "hybrid_harm": h_harm_all, "hybrid_gain": h_gain_all,
        }
    return {
        "n_seeds": len(seed_results),
        "n_matched": len(pooled_pairs),
        "slices": slices,
    }


# ---------------------------------------------------------------------------
# Автообнаружение сидов и вердикт ADR-018/D4
# ---------------------------------------------------------------------------
def final_3seed_paths(root: Path = ROOT) -> list[Path]:
    return [root / FINAL_RUN_TMPL.format(seed=s) for s in FINAL_SEEDS]


def discover_model_runs(root: Path = ROOT, final_only: bool = False) -> tuple[list[Path], str]:
    """Возвращает (пути к предсказаниям модели, метка группы сидов).

    Авто-режим: если готовы все 3 сида ckpt1658 — они; иначе последняя доступная
    валидная группа prefill-прогонов (TUNE-6 → TUNE-5c → базовые SFT).
    """
    final_paths = final_3seed_paths(root)
    if final_only:
        missing = [str(p.relative_to(root)) for p in final_paths if not p.exists()]
        if missing:
            raise FileNotFoundError(
                "финальная цепочка ckpt1658 ещё не завершена: нет " + ", ".join(missing) + ". "
                "Запустите ту же команду после появления всех трёх prefill-прогонов (ADR-019 Am.57)."
            )
        return final_paths, "ckpt1658-final-3seed"
    if all(p.exists() for p in final_paths):
        return final_paths, "ckpt1658-final-3seed"
    runs_dir = root / "training/runs"
    for label, pattern in (
        ("tune6", "ax199-abstain-s{seed}-t6-prefill-thinkeval.json"),
        ("tune5c", "ax199-abstain-s{seed}-t5c-prefill-thinkeval.json"),
        ("sft-base", "ax199-sft-s{seed}-prefill-thinkeval.json"),
    ):
        found = [runs_dir / pattern.format(seed=s) for s in FINAL_SEEDS]
        found = [p for p in found if p.exists()]
        if found:
            return found, label
    raise FileNotFoundError(
        "не найдено ни одного сохранённого prefill-прогона модели в training/runs (ожидались "
        "ax199-final-s*-prefill-thinkeval.json после цепочки ckpt1658 или ax199-abstain-s*-t5c/t6)"
    )


def load_invalid_markers(root: Path = ROOT) -> list[str]:
    inv = root / "training/results/invalid"
    if not inv.is_dir():
        return []
    return sorted(p.name for p in inv.glob("*INVALID*.json"))


def evaluate_d4(slices: list[dict], n_seeds: int) -> dict:
    """Проверяет условие возврата ADR-018/D4 (на него ссылается ADR-020 D4).

    Критерии: abstain >= 0.80 на >= 30 задачах; трудный срез (парафразы+дистракторы)
    >= +5 п.п. над правилами на >= 30 задачах; 3 сида; парный bootstrap, CI без нуля.
    Считаем отдельно для model-only (качество собственной модели) и для hybrid (rule-first).
    """
    by_key = {s["slice_key"]: s for s in slices}

    def _acc(sl, strat):
        return sl["strategies"][strat]["accuracy"]

    def _delta(sl, strat):
        st = sl["strategies"][strat]
        return st["delta_vs_rules_pp"], st["delta_vs_rules_ci95_pp"]

    checks = {}
    hard = by_key.get("hard")
    abstain = by_key.get("abstain")
    for strat in ("model_only", "hybrid"):
        if hard:
            delta, ci = _delta(hard, strat)
            checks[f"hard_{strat}_n>=30"] = {"value": hard["n"], "threshold": ">=30", "passed": hard["n"] >= 30}
            checks[f"hard_{strat}_delta>=+5pp"] = {"value": delta, "threshold": ">=+5.0", "passed": delta >= 5.0}
            checks[f"hard_{strat}_ci95_excludes_zero"] = {
                "value": ci, "threshold": "ci_low > 0", "passed": ci[0] > 0
            }
        if abstain:
            acc = _acc(abstain, strat)
            checks[f"abstain_{strat}_n>=30"] = {"value": abstain["n"], "threshold": ">=30", "passed": abstain["n"] >= 30}
            checks[f"abstain_{strat}_acc>=0.80"] = {
                "value": acc, "threshold": ">=0.80", "passed": acc >= 0.80
            }
    checks["seeds>=3"] = {"value": n_seeds, "threshold": ">=3", "passed": n_seeds >= 3}

    # Итог D4: все условия одновременно (по модели; hybrid — как измеренная конструкция)
    required_model = [
        "hard_model_only_n>=30", "hard_model_only_delta>=+5pp", "hard_model_only_ci95_excludes_zero",
        "abstain_model_only_n>=30", "abstain_model_only_acc>=0.80", "seeds>=3",
    ]
    required_hybrid = [
        "hard_hybrid_n>=30", "hard_hybrid_delta>=+5pp", "hard_hybrid_ci95_excludes_zero",
        "abstain_hybrid_n>=30", "abstain_hybrid_acc>=0.80", "seeds>=3",
    ]
    met_model = all(checks.get(k, {}).get("passed", False) for k in required_model)
    met_hybrid = all(checks.get(k, {}).get("passed", False) for k in required_hybrid)
    failed_model = [k for k in required_model if not checks.get(k, {}).get("passed", False)]
    failed_hybrid = [k for k in required_hybrid if not checks.get(k, {}).get("passed", False)]
    return {
        "criterion": "ADR-018/D4 (ссылка из ADR-020 D4): abstain>=0.80 на >=30; трудный срез >=+5 п.п. над правилами на >=30; 3 сида; парный bootstrap, CI без нуля",
        "met": bool(met_model),
        "met_model_only": bool(met_model),
        "met_hybrid": bool(met_hybrid),
        "failed_criteria_model_only": failed_model,
        "failed_criteria_hybrid": failed_hybrid,
        "checks": checks,
        "note": "carve-out — сохранённые предсказания; для окончательного вывода нужны 3 сида ckpt1658 (ADR-019 Am.57)",
    }


# ---------------------------------------------------------------------------
# Отчёт
# ---------------------------------------------------------------------------
def _fmt_acc(st: dict) -> str:
    lo, hi = st["accuracy_ci95"]
    return f"{st['accuracy']:.3f} [{lo:.3f}; {hi:.3f}]"


def _fmt_delta(st: dict) -> str:
    lo, hi = st["delta_vs_rules_ci95_pp"]
    return f"{st['delta_vs_rules_pp']:+.1f} [{lo:+.1f}; {hi:+.1f}]"


def _fmt_num(x) -> str:
    if isinstance(x, int):
        return str(x)
    f = float(x)
    return str(int(round(f))) if abs(f - round(f)) < 1e-9 else f"{f:.1f}"


def _fmt_hg(st: dict) -> str:
    h, hci = st["harm"], st["harm_ci95"]
    g, gci = st["gain"], st["gain_ci95"]
    return (f"{_fmt_num(h)} [{_fmt_num(hci[0])}; {_fmt_num(hci[1])}] / "
            f"{_fmt_num(g)} [{_fmt_num(gci[0])}; {_fmt_num(gci[1])}]")


def _render_table(slices: list[dict], pooled: bool = False) -> list[str]:
    lines = [
        "| Срез | n | В модель k/n (%) | Rules-only acc [95 % CI] | Model-only acc [95 % CI] | Hybrid acc [95 % CI] | Δ hybrid−rules, п.п. [CI] | Δ model−rules, п.п. [CI] |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for s in slices:
        r = s["strategies"]["rules_only"]
        m = s["strategies"]["model_only"]
        h = s["strategies"]["hybrid"]
        routed = s["routed"]
        lines.append(
            f"| {s['slice']} | {s['n']} | {routed['count']}/{s['n']} ({routed['frac'] * 100:.1f} %) | "
            f"{_fmt_acc(r)} | {_fmt_acc(m)} | {_fmt_acc(h)} | {_fmt_delta(h)} | {_fmt_delta(m)} |"
        )
    lines += [
        "",
        "| Срез | n | Rules harm/gain | Model harm [CI] / gain [CI] | Hybrid harm [CI] / gain [CI] |",
        "|---|---|---|---|---|",
    ]
    for s in slices:
        m = s["strategies"]["model_only"]
        h = s["strategies"]["hybrid"]
        lines.append(
            f"| {s['slice']} | {s['n']} | 0 / 0 | {_fmt_hg(m)} | {_fmt_hg(h)} |"
        )
    if pooled:
        lines += [
            "",
            "Harm/gain в pooled-таблице — среднее по сидам число задач (дробное); "
            "дополнительно в JSON есть `all_seed_counts` (все сиды ошиблись/правы).",
        ]
    return lines


def _seed_label(path: Path, meta: dict, seed_info: dict | None = None) -> str:
    d = seed_info or {}
    seed = d.get("seed", meta.get("seed"))
    pred = meta.get("predictor") or path.stem
    parts = [f"сид {seed}" if seed is not None else "сид ?"]
    if pred:
        parts.append(str(pred))
    return " — ".join(parts)


def _infer_seed_from_name(path: Path):
    m = re.search(r"-s(\d{3,6})(?:-|\.|$)", path.stem)
    return int(m.group(1)) if m else None


def _display_path(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return str(path)


def ext_model_path(path: Path) -> Path:
    """Путь предсказаний модели на расширенном abstain (17 промптов) для данного прогона."""
    name = path.name
    if name.endswith("-prefill-thinkeval.json"):
        return path.with_name(name[: -len("-prefill-thinkeval.json")] + EXT_MODEL_SUFFIX)
    if name.endswith(".json"):
        return path.with_name(name[:-5] + EXT_MODEL_SUFFIX)
    return path.with_name(name + EXT_MODEL_SUFFIX)


def _run_one_model(rules_rows: list[dict], path: Path, subtype_ctx: dict, n_boot: int, seed: int,
                   policy: str = "v1", ext_rules_rows: list[dict] | None = None,
                   ext_model_path: Path | None = None) -> dict:
    model_rows, meta = load_predictions_file(path)
    if meta.get("seed") is None:
        inferred = _infer_seed_from_name(path)
        if inferred is not None:
            meta["seed"] = inferred
    if not meta.get("predictor"):
        meta["predictor"] = path.stem
    n_carveout = len(model_rows)
    ext_rows: list[dict] = []
    if ext_rules_rows is not None and ext_model_path is not None and Path(ext_model_path).exists():
        ext_rows, _ = load_predictions_file(ext_model_path)
        rules_combined = list(rules_rows) + list(ext_rules_rows)
        model_combined = list(model_rows) + list(ext_rows)
    else:
        rules_combined, model_combined = rules_rows, model_rows
    res = score_seed(rules_combined, model_combined, subtype_ctx, n_boot=n_boot, seed=seed, policy=policy)
    res["path"] = str(path)
    res["meta"] = meta
    res["n_carveout"] = n_carveout
    res["n_ext"] = len(ext_rows)
    if ext_rows:
        res["ext_path"] = str(ext_model_path)
    return res


def evaluate_v2_acceptance(slices: list[dict], n_seeds: int) -> dict:
    """Критерий приёмки v2 (ADR-020 поправка 1).

    На каждом срезе v2 не хуже max(rules, model) в пределах 95 % CI (парный bootstrap
    против более сильного базлайна; либо точка v2 >= max, либо верхняя граница CI >= 0);
    вред <= 2 задач на 131 (overall); carve-out >= 0.90 (overall).
    """
    per_slice = []
    all_ok = True
    for sl in slices:
        r = sl["strategies"]["rules_only"]["accuracy"]
        m = sl["strategies"]["model_only"]["accuracy"]
        h = sl["strategies"]["hybrid"]
        v2 = h["accuracy"]
        if m > r + 1e-12:
            baseline, delta_point, ci = "model", h.get("delta_vs_model_pp", round((v2 - m) * 100, 2)), h.get("delta_vs_model_ci95_pp", [0.0, 0.0])
        else:
            baseline, delta_point, ci = "rules", h.get("delta_vs_rules_pp", round((v2 - r) * 100, 2)), h.get("delta_vs_rules_ci95_pp", [0.0, 0.0])
        max_acc = max(r, m)
        point_ok = v2 + 1e-9 >= max_acc
        within_ci = point_ok or (isinstance(ci, list) and len(ci) == 2 and ci[1] >= 0.0)
        per_slice.append({
            "slice": sl["slice"], "n": sl["n"],
            "rules_acc": r, "model_acc": m, "max_baseline_acc": max_acc,
            "v2_acc": v2,
            "baseline_strategy": baseline,
            "delta_vs_max_baseline_pp": delta_point,
            "delta_ci95_pp": ci,
            "v2_point_not_worse": bool(point_ok),
            "not_worse_within_ci95": bool(within_ci),
            "passed": bool(within_ci),
        })
        all_ok = all_ok and bool(within_ci)
    by_key = {s["slice_key"]: s for s in slices}
    overall = by_key.get("overall")
    v2_acc = overall["strategies"]["hybrid"]["accuracy"] if overall else None
    v2_harm = overall["strategies"]["hybrid"]["harm"] if overall else None
    checks = {
        "per_slice_not_worse_than_max_within_ci95": {
            "value": f"{sum(1 for x in per_slice if x['passed'])}/{len(per_slice)} срезов",
            "threshold": "все срезы: v2 не хуже max(rules, model) в пределах 95 % CI",
            "passed": bool(all_ok),
        },
        "overall_acc>=0.90": {"value": v2_acc, "threshold": ">=0.90", "passed": bool(v2_acc is not None and v2_acc >= 0.90)},
        "overall_harm<=2": {"value": v2_harm, "threshold": "<=2", "passed": bool(v2_harm is not None and v2_harm <= 2)},
    }
    return {
        "criterion": "v2 (ADR-020 поправка 1): на каждом срезе не хуже max(rules, model) в пределах 95 % CI; вред <= 2 задач на 131; carve-out >= 0.90",
        "met": bool(all(c["passed"] for c in checks.values())),
        "checks": checks,
        "per_slice": per_slice,
        "n_seeds": n_seeds,
    }


def build_output(rules_path: Path, model_paths: list[Path], group: str,
                 n_boot: int, seed: int, root: Path, policy: str = "v1") -> dict:
    if policy not in POLICIES:
        raise ValueError(f"неизвестная политика: {policy!r} (ожидалось {POLICIES})")
    rules_rows, rules_meta = load_predictions_file(rules_path)
    rules_meta = dict(rules_meta, path=_display_path(rules_path, root))
    subtype_ctx = _load_subtype_context(root, rules_rows)
    # Расширенный abstain (ADR-020/D4, 17 промптов вне train/carve-out): включается,
    # только если есть и правила (rules_abstain_ext.json), и предсказания модели
    # для КАЖДОГО оцениваемого сида. Иначе состав срезов прежний (carve-out 131).
    ext_rules_path = root / EXT_RULES_PATH
    ext_paths = [ext_model_path(p) for p in model_paths]
    ext_rules_rows = None
    ext_included = False
    if ext_rules_path.exists() and all(p.exists() for p in ext_paths):
        ext_rules_rows, _ = load_predictions_file(ext_rules_path)
        ext_included = True
    seed_results = []
    for idx, p in enumerate(model_paths):
        r = _run_one_model(
            rules_rows, p, subtype_ctx, n_boot, seed, policy=policy,
            ext_rules_rows=ext_rules_rows if ext_included else None,
            ext_model_path=ext_paths[idx] if ext_included else None,
        )
        r["display_path"] = _display_path(p, root)
        seed_results.append(r)
    pooled_by_policy = {
        pol: (combine_seeds(seed_results, subtype_ctx, n_boot=n_boot, seed=seed, policy=pol)
              if len(seed_results) > 1 else None)
        for pol in POLICIES
    }
    primary_by_policy = {
        pol: (pooled_by_policy[pol]["slices"] if pooled_by_policy[pol] else seed_results[0]["slices_by_policy"][pol])
        for pol in POLICIES
    }
    primary_slices = primary_by_policy[policy]
    pooled = pooled_by_policy[policy]
    switch_signal = SWITCH_SIGNAL if policy == "v1" else SWITCH_SIGNAL_V2
    switch_desc = (
        "rules_baseline output raw == 'null' (abstain/no exact match) -> model; else rule answer. Unlabeled: uses rule output only."
        if policy == "v1" else
        "rules_baseline match_type (exact_template | inferred | abstain | no_match; no gold labels): "
        "abstain -> refusal without model; exact_template | r4_findings | r9_contract -> rule; else -> model."
    )
    hybrid_policy = (
        "rule-first: use rule if exact_match, else model" if policy == "v1" else
        "match-type policy v2: abstain -> refusal; exact_template/r4_findings/r9_contract -> rule; inferred/no_match -> model"
    )
    out = {
        "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "group": group,
        "policy": policy,
        "rules": {"path": _display_path(rules_path, root), "meta": rules_meta, "n_rows": len(rules_rows)},
        "models": [
            {"path": r["display_path"], "meta": dict(r["meta"], path=r["display_path"]), "n_matched": r["n_matched"]}
            for r in seed_results
        ],
        "protocol": {
            "switch_signal": switch_signal,
            "switch_signal_description": switch_desc,
            "strategies": ["rules_only", "model_only", "hybrid"],
            "hybrid_policy": hybrid_policy,
            "hybrid_policies": list(POLICIES),
            "policies": {
                "v1": "rule-first by raw == 'null'",
                "v2": "match_type: abstain -> refusal (no model); exact_template/r4_findings/r9_contract -> rule; else -> model",
            },
            "harm_definition": "rule ok & hybrid wrong on routed/overridden pairs (model-only: all pairs); rules-only: 0",
            "gain_definition": "rule wrong & hybrid ok on routed/overridden pairs (model-only: all pairs); rules-only: 0",
            "slices": "same subtype resolution as ax199_slices_3seed.py",
            "bootstrap": {"n_resamples": n_boot, "seed": seed, "paired": True},
        },
        "invalid_artifacts": load_invalid_markers(root),
        "inputs_sha256": {
            "rules": _sha256_file(rules_path),
            "model_predictions": {_display_path(p, root): _sha256_file(p) for p in model_paths},
            "ext_rules": _sha256_file(ext_rules_path) if ext_included else None,
            "ext_model_predictions": {_display_path(p, root): _sha256_file(p) for p in ext_paths},
            "dataset_carveout": _sha256_file(root / "training/data/sft_carveout.jsonl"),
            "dataset_tasks_v11": _sha256_file(root / "evals/archspine-sim/v1.1/tasks/train.jsonl"),
        },
        "extended_abstain": {
            "included": bool(ext_included),
            "rules_path": _display_path(ext_rules_path, root) if ext_included else None,
            "model_paths": [_display_path(p, root) for p in ext_paths] if ext_included else [],
            "n": len(ext_rules_rows) if ext_included and ext_rules_rows is not None else 0,
            "note": "abstain-срез = carve-out plain+hard (18) + расширенный eval_ext (17) = 35; overall остаётся carve-out 131",
        },
        "seeds": [
            {
                "seed": r["meta"].get("seed"),
                "path": r["display_path"] if "display_path" in r else r["path"],
                "meta": dict(r["meta"], path=r.get("display_path", r["path"])),
                "n_matched": r["n_matched"],
                "unmatched_rules": r["unmatched_rules"],
                "unmatched_model": r["unmatched_model"],
                "slices": r["slices"],
                "slices_by_policy": r.get("slices_by_policy", {policy: r["slices"]}),
            }
            for r in seed_results
        ],
        "pooled": pooled,
        "pooled_by_policy": pooled_by_policy,
        "slices": primary_slices,
        "slices_by_policy": primary_by_policy,
        "adr018_d4": evaluate_d4(primary_slices, len(seed_results)),
        "v2_acceptance": evaluate_v2_acceptance(primary_by_policy["v2"], len(seed_results)),
    }
    return out


def render_report(out: dict) -> str:
    lines = [
        "# Гибридный роутер «правила → модель» на carve-out: rules-only / model-only / hybrid (rule-first)",
        "",
        f"Обновлено: {out['ts']}",
        "",
        "## Данные и протокол",
        "",
        f"- Группа сидов: `{out['group']}`; сидов: {len(out['seeds'])}.",
        f"- Правила: `{out['rules']['path']}` ({out['rules']['n_rows']} строк).",
    ]
    for i, m in enumerate(out["models"]):
        info = out["seeds"][i]
        lines.append(
            f"- Модель [{i + 1}]: `{m['path']}` (seed={info.get('seed')}, "
            f"сопоставлено {info['n_matched']} промптов; "
            f"не сопоставлено rules/model: {info['unmatched_rules']}/{info['unmatched_model']})."
        )
    if out.get("invalid_artifacts"):
        lines.append("- Исключённые/невалидные артефакты: " + ", ".join(f"`{x}`" for x in out["invalid_artifacts"]) + ".")
    if out["group"] == "tune5c":
        lines.append(
            "- Примечание: TUNE-6 (`ax199_abstain_s1337-t6.json` из ADR-020) и 3 сида ckpt1658 "
            "в сохранённых артефактах этого worktree отсутствуют; скоринг идёт на доступных валидных "
            "TUNE-5c prefill-сидах (s1337, s2027); s31337-t5c помечен INVALID (NaN) и не используется."
        )
    elif out["group"] == "ckpt1658-final-3seed":
        lines.append("- Использованы 3 финальных сида ckpt1658 (ADR-019 Am.57).")
    if out["seeds"] and out["seeds"][0].get("unmatched_rules"):
        lines.append(
            f"- Не сопоставлено строк правил: {out['seeds'][0]['unmatched_rules']} "
            "(в т.ч. dns/decide_next_step carve-out — у этих прогонов модели A нет предсказаний на тех промптах)."
        )
    lines += [
        "",
        "**Сигнал переключения (доступен в проде без меток):** вывод `rules_baseline` — "
        "`raw == \"null\"` означает «правило не дало точного совпадения / abstain» → промпт уходит к модели; "
        "не-null вывод — точное совпадение → остаётся у правила. Метки `ok` при маршрутизации не используются.",
        "",
        "**Определения:** harm — модель испортила верный ответ правила (rule ok & model wrong); "
        "gain — модель починила неверный (rule wrong & model ok). Для model-only — по всем парам; "
        "для hybrid — только на промптах, ушедших к модели (rules-only: harm=gain=0). "
        "Model-only вызывает модель на 100 % промптов; доля hybrid-маршрутизации — колонка «В модель».",
        "",
        "Источник данных: сохранённые per-task предсказания (`rows`: id/role/ok/raw) из rules и model JSON "
        "(поддерживаются также `slices[*].rows`); агрегированные slices без per-task rows для парного "
        "bootstrap не используются.",
        "",
        f"Парный bootstrap: {out['protocol']['bootstrap']['n_resamples']} ресэмплов, "
        f"seed={out['protocol']['bootstrap']['seed']}, одни и те же индексы задач для всех стратегий; "
        "95 % CI — перцентильный.",
        "",
        "Парный точный тест Мак-Немара (двусторонний, биномиальный по расходящимся парам): в JSON "
        "каждого среза поле `significance` (hybrid↔rules, model↔rules, hybrid↔model); определён для "
        "бинарных исходов одного сида, для объединённых по сидам — `available: false` + причина. "
        "Хеши входов — поле `inputs_sha256` верхнего уровня JSON.",
        "",
    ]
    if len(out["seeds"]) > 1:
        lines += ["## Свод по сидам (среднее по задачам/сидам, парный bootstrap по задачам)", ""]
        lines += _render_table(out["pooled"]["slices"], pooled=True)
        lines.append("")
        for info, sres in zip(out["models"], out["seeds"]):
            lines += [
                f"## Сид {sres.get('seed')}: `{info['path']}`",
                "",
                f"Предсказатель: `{info['meta'].get('predictor', 'н/д')}`; сопоставлено {sres['n_matched']} промптов.",
                "",
            ]
            lines += _render_table(sres["slices"])
            lines.append("")
    else:
        lines += ["## Срезы", ""]
        lines += _render_table(out["slices"])
        lines.append("")

    d4 = out["adr018_d4"]
    met_word = "ВЫПОЛНЯЕТСЯ" if d4["met"] else "НЕ ВЫПОЛНЯЕТСЯ (не подтверждено)"
    lines += [
        "## Вывод: выполняется ли ADR-018/D4 на доступных сидах",
        "",
        f"Критерий: {d4['criterion']}.",
        "",
        f"**Итог: {met_word}** (model-only: {d4['met_model_only']}, hybrid: {d4['met_hybrid']}).",
        "",
    ]
    if out["group"] != "ckpt1658-final-3seed":
        lines.append(
            f"На доступных сидах группа `{out['group']}` (сидов: {len(out['seeds'])}): "
            "условие D4 в полном объёме не подтверждено; после завершения финальной цепочки "
            "ckpt1658 повторите команду из раздела ниже."
        )
        lines.append("")
    if d4["failed_criteria_model_only"]:
        lines.append("- Не пройдено (model-only): " + ", ".join(f"`{x}`" for x in d4["failed_criteria_model_only"]) + ".")
    if d4["failed_criteria_hybrid"]:
        lines.append("- Не пройдено (hybrid): " + ", ".join(f"`{x}`" for x in d4["failed_criteria_hybrid"]) + ".")
    checks = d4["checks"]
    lines += ["", "| Проверка | Значение | Порог | Итог |", "|---|---|---|---|"]
    for name, ch in checks.items():
        val = ch["value"]
        if isinstance(val, list):
            val_s = "[" + "; ".join(f"{float(v):.2f}" for v in val) + "]"
        elif isinstance(val, (int, float)):
            val_s = f"{val:.3f}" if isinstance(val, float) and abs(val) <= 1 else str(val)
        else:
            val_s = str(val)
        lines.append(f"| {name} | {val_s} | {ch['threshold']} | {'PASS' if ch['passed'] else 'FAIL'} |")

    by_key = {s["slice_key"]: s for s in out["slices"]}
    hard, abstain = by_key.get("hard"), by_key.get("abstain")
    lines += ["", "### Конструкция гибрида (rule-first) на доступных данных", ""]
    if hard and abstain:
        for label, sl in (("трудный срез", hard), ("abstain", abstain)):
            r = sl["strategies"]["rules_only"]
            m = sl["strategies"]["model_only"]
            h = sl["strategies"]["hybrid"]
            lines.append(
                f"- {label} (n={sl['n']}, к модели ушло {sl['routed']['count']}/{sl['n']} = "
                f"{sl['routed']['frac'] * 100:.1f} %): rules {r['accuracy']:.3f}, "
                f"model-only {m['accuracy']:.3f}, hybrid {h['accuracy']:.3f}; "
                f"hybrid Δ={h['delta_vs_rules_pp']:+.1f} п.п. "
                f"[{h['delta_vs_rules_ci95_pp'][0]:+.1f}; {h['delta_vs_rules_ci95_pp'][1]:+.1f}], "
                f"harm/gain={_fmt_num(h['harm'])}/{_fmt_num(h['gain'])}."
            )
        overall = by_key.get("overall")
        if overall:
            r, m, h = (overall["strategies"][k] for k in ("rules_only", "model_only", "hybrid"))
            lines.append(
                f"- carve-out целиком (n={overall['n']}): rules-only {r['accuracy']:.3f}, "
                f"model-only {m['accuracy']:.3f}, hybrid {h['accuracy']:.3f}; "
                f"hybrid harm/gain={_fmt_num(h['harm'])}/{_fmt_num(h['gain'])}, "
                f"model-only harm/gain={_fmt_num(m['harm'])}/{_fmt_num(m['gain'])}; "
                f"к модели ушло {overall['routed']['count']}/{overall['n']} = {overall['routed']['frac'] * 100:.1f} %."
            )
    construction_note = (
        "Вывод по конструкции: гибрид rule-first сохраняет ответ правила на точных совпадениях "
        "(не трогает буквальные шаблоны, где модель ошибается) и отдаёт модели только abstain/no-match; "
        "цена — harm на abstain-задачах, где правило отвечает `null` верно, а модель может ошибиться."
    )
    if abstain:
        hr = abstain["strategies"]["hybrid"]
        rr = abstain["strategies"]["rules_only"]
        construction_note += (
            f" На срезе abstain (n={abstain['n']}) hybrid {hr['accuracy']:.3f} против rules-only {rr['accuracy']:.3f} "
            f"(Δ {hr['delta_vs_rules_pp']:+.1f} п.п.): сигнал `raw == \"null\"` не различает намеренный "
            "отказ правила (`null`) и отсутствие точного совпадения, поэтому корректный `null` правила "
            "уходит к модели. Для прода это ограничение сигнала; альтернативный сигнал (например, "
            "явные признаки запрета в наблюдении) требует отдельной проверки на данных."
        )
    if len(out["seeds"]) > 1:
        per_seed = []
        for info, sres in zip(out["models"], out["seeds"]):
            ov = {s["slice_key"]: s for s in sres["slices"]}.get("overall")
            if ov:
                per_seed.append(
                    f"сид {sres.get('seed')}: hybrid {ov['strategies']['hybrid']['accuracy']:.3f} "
                    f"vs model-only {ov['strategies']['model_only']['accuracy']:.3f} "
                    f"vs rules {ov['strategies']['rules_only']['accuracy']:.3f}"
                )
        if per_seed:
            construction_note += (
                " По сидам (carve-out целиком): " + "; ".join(per_seed) + ". "
                "Гибрид не доминирует model-only на каждом сиде: он выигрывает на exact-строках, "
                "где модель вредит (r4/r2 paraphrase_v1), но теряет gain модели на exact-строках, "
                "где правило ошибается, и на abstain-строках."
            )
    lines += [
        "",
        construction_note,
        "",
        "Полный вердикт ADR-018/D4 требует 3 сидов ckpt1658 и расширения abstain-среза до >= 30 задач.",
        "",
        "## Повторный запуск одной командой на 3 сидах ckpt1658",
        "",
        "Когда финальная цепочка ADR-019 Am.57 создаст "
        "`training/runs/ax199-final-s{1337,2027,31337}-prefill-thinkeval.json`, выполните:",
        "",
        "```bash",
        "python3 training/hybrid_router_score.py --final-3seed",
        "```",
        "",
        "или просто `python3 training/hybrid_router_score.py` — авто-режим сам выберет 3 финальных сида, "
        "как только все три файла на месте, и перезапишет этот отчёт. Без GPU.",
        "",
        "Проверка: `python3 training/test_hybrid_router_score.py` (юнит-тесты на синтетике, stdlib, без GPU/сети).",
        "",
    ]
    return "\n".join(lines)


def _render_v2_table(slices_v1: list[dict], slices_v2: list[dict]) -> list[str]:
    v1map = {s["slice_key"]: s for s in slices_v1}
    lines = [
        "| Срез | n | Тип совпадения (rule) | В модель v1 k/n (%) | Отказов v2 | В модель v2 k/n (%) | "
        "Rules-only acc [95 % CI] | Model-only acc [95 % CI] | Hybrid v1 acc [95 % CI] | Hybrid v2 acc [95 % CI] | "
        "Δ v2−max(rules, model), п.п. [95 % CI] |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for s2 in slices_v2:
        s1 = v1map.get(s2["slice_key"], s2)
        r = s2["strategies"]["rules_only"]
        m = s2["strategies"]["model_only"]
        h1 = s1["strategies"]["hybrid"]
        h2 = s2["strategies"]["hybrid"]
        mtc = s2.get("match_type_counts", {})
        mt_s = " ".join(f"{k[:4]}:{mtc[k]}" for k in ("exact_template", "inferred", "abstain", "no_match") if k in mtc) or "—"
        actions = s2.get("actions", {})
        abst = actions.get("abstain", 0)
        if m["accuracy"] > r["accuracy"] + 1e-12:
            delta_pp, delta_ci = h2.get("delta_vs_model_pp", round((h2["accuracy"] - m["accuracy"]) * 100, 2)), h2.get("delta_vs_model_ci95_pp", [0.0, 0.0])
        else:
            delta_pp, delta_ci = h2.get("delta_vs_rules_pp", round((h2["accuracy"] - r["accuracy"]) * 100, 2)), h2.get("delta_vs_rules_ci95_pp", [0.0, 0.0])
        lines.append(
            f"| {s2['slice']} | {s2['n']} | {mt_s} | "
            f"{s1['routed']['count']}/{s1['n']} ({s1['routed']['frac'] * 100:.1f} %) | "
            f"{abst}/{s2['n']} | "
            f"{s2['routed']['count']}/{s2['n']} ({s2['routed']['frac'] * 100:.1f} %) | "
            f"{_fmt_acc(r)} | {_fmt_acc(m)} | {_fmt_acc(h1)} | {_fmt_acc(h2)} | "
            f"{delta_pp:+.1f} [{delta_ci[0]:+.1f}; {delta_ci[1]:+.1f}] |"
        )
    return lines


def _render_v2_hg_table(slices_v1: list[dict], slices_v2: list[dict]) -> list[str]:
    v1map = {s["slice_key"]: s for s in slices_v1}
    lines = [
        "| Срез | n | Model harm [CI] / gain [CI] | Hybrid v1 harm [CI] / gain [CI] | Hybrid v2 harm [CI] / gain [CI] |",
        "|---|---|---|---|---|",
    ]
    for s2 in slices_v2:
        s1 = v1map.get(s2["slice_key"], s2)
        m = s2["strategies"]["model_only"]
        h1 = s1["strategies"]["hybrid"]
        h2 = s2["strategies"]["hybrid"]
        lines.append(
            f"| {s2['slice']} | {s2['n']} | {_fmt_hg(m)} | {_fmt_hg(h1)} | {_fmt_hg(h2)} |"
        )
    return lines


def _render_match_type_table(slices_v2: list[dict]) -> list[str]:
    lines = [
        "| Срез | n | exact_template | inferred | abstain | no_match |",
        "|---|---|---|---|---|---|",
    ]
    for s in slices_v2:
        mtc = s.get("match_type_counts", {})
        lines.append(
            f"| {s['slice']} | {s['n']} | {mtc.get('exact_template', 0)} | {mtc.get('inferred', 0)} | "
            f"{mtc.get('abstain', 0)} | {mtc.get('no_match', 0)} |"
        )
    return lines


def render_report_v2(out: dict) -> str:
    slices_v1 = out.get("slices_by_policy", {}).get("v1", out["slices"])
    slices_v2 = out.get("slices_by_policy", {}).get("v2", out["slices"])
    lines = [
        "# Гибридный роутер v2 «тип совпадения → модель» на carve-out: rules-only / model-only / hybrid v1 / hybrid v2",
        "",
        f"Обновлено: {out['ts']}",
        "",
        "## Данные и протокол",
        "",
        f"- Группа сидов: `{out['group']}`; сидов: {len(out['seeds'])}.",
        f"- Правила: `{out['rules']['path']}` ({out['rules']['n_rows']} строк).",
    ]
    for i, m in enumerate(out["models"]):
        info = out["seeds"][i]
        lines.append(
            f"- Модель [{i + 1}]: `{m['path']}` (seed={info.get('seed')}, "
            f"сопоставлено {info['n_matched']} промптов; "
            f"не сопоставлено rules/model: {info['unmatched_rules']}/{info['unmatched_model']})."
        )
    if out.get("invalid_artifacts"):
        lines.append("- Исключённые/невалидные артефакты: " + ", ".join(f"`{x}`" for x in out["invalid_artifacts"]) + ".")
    if out["group"] == "tune5c":
        lines.append(
            "- Примечание: TUNE-6 (`ax199_abstain_s1337-t6.json` из ADR-020) и 3 сида ckpt1658 "
            "в сохранённых артефактах этого worktree отсутствуют; скоринг идёт на доступных валидных "
            "TUNE-5c prefill-сидах (s1337, s2027); s31337-t5c помечен INVALID (NaN) и не используется."
        )
    elif out["group"] == "ckpt1658-final-3seed":
        lines.append("- Использованы 3 финальных сида ckpt1658 (ADR-019 Am.57).")
    if out["seeds"] and out["seeds"][0].get("unmatched_rules"):
        lines.append(
            f"- Не сопоставлено строк правил: {out['seeds'][0]['unmatched_rules']} "
            "(в т.ч. dns/decide_next_step carve-out — у этих прогонов модели A нет предсказаний на тех промптах)."
        )
    lines += [
        "",
        "**Тип совпадения (`match_type`) публикует `rules_baseline`** (обратно совместимо: `raw`/`ok` сохраняются; "
        "тип не использует эталонные метки `ok`/`expect`, только `role`/`prompt`/вывод правила): "
        "`exact_template` — совпадение с буквальным шаблоном; `inferred` — ответ выведен правилом "
        "(ключевые слова/regex/таблица), не шаблон; `abstain` — по правилу нужно воздержаться (намеренный `null`); "
        "`no_match` — правило не нашло совпадения.",
        "",
        "**Политика v2:** `abstain` → отказ (`null`) без вызова модели; "
        "`exact_template`, `r4_findings`, `r9_contract` → ответ правила; "
        "иначе (`inferred`, `no_match`) → модель. "
        "**Политика v1 (для сравнения):** rule-first по `raw == \"null\"`.",
        "",
        "**Определения:** harm — правило было право, а гибрид ошибся (на маршрутизированных/переопределённых "
        "парах; model-only — по всем парам; rules-only — 0); gain — правило ошиблось, а гибрид прав. "
        "Колонка «Отказов v2» — сколько промптов получили отказ по правилу без вызова модели; "
        "«В модель» — доля вызовов модели.",
        "",
        "Источник данных: сохранённые per-task предсказания (`rows`: id/role/ok/raw/… + `match_type` у правил) "
        "из rules и model JSON; агрегированные slices без per-task rows не используются.",
        "",
        f"Парный bootstrap: {out['protocol']['bootstrap']['n_resamples']} ресэмплов, "
        f"seed={out['protocol']['bootstrap']['seed']}, одни и те же индексы задач для всех стратегий; "
        "95 % CI — перцентильный.",
        "",
        "Парный точный тест Мак-Немара (двусторонний, биномиальный по расходящимся парам): в JSON "
        "каждого среза поле `significance` (hybrid↔rules, model↔rules, hybrid↔model); определён для "
        "бинарных исходов одного сида, для объединённых по сидам — `available: false` + причина. "
        "Хеши входов — поле `inputs_sha256` верхнего уровня JSON.",
        "",
    ]
    if len(out["seeds"]) > 1:
        lines += ["## Свод по сидам (среднее по задачам/сидам, парный bootstrap по задачам)", ""]
        lines += _render_v2_table(slices_v1, slices_v2)
        lines.append("")
        lines += _render_v2_hg_table(slices_v1, slices_v2)
        lines.append("")
        lines += ["### Типы совпадения по срезам (вывод rules_baseline)", ""]
        lines += _render_match_type_table(slices_v2)
        lines.append("")
        for info, sres in zip(out["models"], out["seeds"]):
            sv1 = sres.get("slices_by_policy", {}).get("v1", sres["slices"])
            sv2 = sres.get("slices_by_policy", {}).get("v2", sres["slices"])
            lines += [
                f"## Сид {sres.get('seed')}: `{info['path']}`",
                "",
                f"Предсказатель: `{info['meta'].get('predictor', 'н/д')}`; сопоставлено {sres['n_matched']} промптов.",
                "",
            ]
            lines += _render_v2_table(sv1, sv2)
            lines.append("")
            lines += _render_v2_hg_table(sv1, sv2)
            lines.append("")
    else:
        lines += ["## Срезы", ""]
        lines += _render_v2_table(slices_v1, slices_v2)
        lines.append("")
        lines += _render_v2_hg_table(slices_v1, slices_v2)
        lines.append("")
        lines += ["### Типы совпадения по срезам (вывод rules_baseline)", ""]
        lines += _render_match_type_table(slices_v2)
        lines.append("")

    acc = out.get("v2_acceptance", {})
    met = bool(acc.get("met"))
    lines += [
        "## Критерий приёмки v2 (ADR-020 поправка 1)",
        "",
        f"Критерий: {acc.get('criterion', '')}.",
        "",
        f"**Итог на доступных сидах: {'ВЫПОЛНЯЕТСЯ' if met else 'НЕ ВЫПОЛНЕНО (на доступных данных)'}**",
        "",
    ]
    if out["group"] != "ckpt1658-final-3seed":
        lines.append(
            f"На доступных сидах группа `{out['group']}` (сидов: {len(out['seeds'])}): "
            "критерий проверен предварительно; окончательное подтверждение — одной командой на 3 сидах "
            "ckpt1658 после завершения финальной цепочки ADR-019 Am.57 (раздел «Команды»)."
        )
        lines.append("")
    checks = acc.get("checks", {})
    lines += ["| Проверка | Значение | Порог | Итог |", "|---|---|---|---|"]
    for name, ch in checks.items():
        val = ch.get("value")
        if isinstance(val, list):
            val_s = "[" + "; ".join(f"{float(v):.2f}" for v in val) + "]"
        elif isinstance(val, (int, float)):
            val_s = f"{val:.3f}" if isinstance(val, float) and abs(val) <= 1 else str(val)
        else:
            val_s = str(val)
        lines.append(f"| {name} | {val_s} | {ch.get('threshold', '')} | {'PASS' if ch.get('passed') else 'FAIL'} |")
    lines += [
        "",
        "| Срез | n | Rules-only | Model-only | max(rules, model) | Hybrid v2 | Δ v2−max, п.п. [95 % CI] | Точка v2 >= max | В пределах 95 % CI | Итог |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in acc.get("per_slice", []):
        ci = row.get("delta_ci95_pp") or [0.0, 0.0]
        lines.append(
            f"| {row['slice']} | {row['n']} | {row['rules_acc']:.3f} | {row['model_acc']:.3f} | "
            f"{row['max_baseline_acc']:.3f} | {row['v2_acc']:.3f} | "
            f"{row['delta_vs_max_baseline_pp']:+.1f} [{ci[0]:+.1f}; {ci[1]:+.1f}] | "
            f"{'да' if row['v2_point_not_worse'] else 'нет'} | "
            f"{'да' if row['not_worse_within_ci95'] else 'нет'} | "
            f"{'PASS' if row['passed'] else 'FAIL'} |"
        )
    lines.append("")
    if met:
        lines.append(
            "Вывод: на доступных данных политика v2 проходит критерий: на каждом срезе не хуже "
            "max(rules, model), вред в пределах порога, carve-out >= 0.90."
        )
    else:
        failed = [row for row in acc.get("per_slice", []) if not row.get("passed")]
        failed_checks = [k for k, ch in checks.items() if not ch.get("passed")]
        failed_slices_s = ", ".join(
            "%s (v2 %.3f vs max %.3f, Δ %+.1f п.п.)" % (
                r["slice"], r["v2_acc"], r["max_baseline_acc"], r["delta_vs_max_baseline_pp"]
            )
            for r in failed
        ) or "—"
        lines.append(
            "Вывод: критерий v2 на доступных данных НЕ достигнут. "
            "Не пройдены проверки: " + (", ".join(f"`{k}`" for k in failed_checks) or "—") + "; "
            "срезы ниже max(rules, model) за пределами 95 % CI: " + failed_slices_s + "."
        )
    if len(out["seeds"]) > 1:
        lines += [
            "",
            "Пер-сид (overall, v2); проверка harm<=2 в таблице выше — по среднему на задачу/сид (pooled):",
            "",
        ]
        for info, sres in zip(out["models"], out["seeds"]):
            sv2 = {s["slice_key"]: s for s in sres.get("slices_by_policy", {}).get("v2", sres["slices"])}.get("overall")
            if not sv2:
                continue
            h = sv2["strategies"]["hybrid"]
            r = sv2["strategies"]["rules_only"]
            m = sv2["strategies"]["model_only"]
            note = " — >2 на этом сиде (не подгонялось)" if h["harm"] > 2 else ""
            lines.append(
                f"- сид {sres.get('seed')}: v2 {h['accuracy']:.3f}, rules-only {r['accuracy']:.3f}, "
                f"model-only {m['accuracy']:.3f}, harm {_fmt_num(h['harm'])}/131{note}, "
                f"gain {_fmt_num(h['gain'])}, routed {sv2['routed']['count']}/131, actions {sv2.get('actions', {})}."
            )
    lines += [
        "",
        "## Команды (CPU, без GPU)",
        "",
        "Пересчёт предсказаний правил с типом совпадения и тесты типов:",
        "",
        "```bash",
        "python3 training/rules_baseline.py --slices carveout,calib",
        "python3 training/test_rules_match_type.py",
        "```",
        "",
        "Скоринг v1 и v2 на сохранённых предсказаниях (парный bootstrap 4000, seed 1337):",
        "",
        "```bash",
        "python3 training/hybrid_router_score.py --policy v2   # этот отчёт; в JSON есть slices_by_policy для v1 и v2",
        "python3 training/hybrid_router_score.py --policy v1   # отчёт v1 (обратная совместимость)",
        "```",
        "",
        "Одна команда на 3 сидах ckpt1658, когда появятся "
        "`training/runs/ax199-final-s{1337,2027,31337}-prefill-thinkeval.json`:",
        "",
        "```bash",
        "python3 training/hybrid_router_score.py --policy v2 --final-3seed",
        "# авто-режим сам выберет 3 финальных сида, когда все три файла на месте:",
        "python3 training/hybrid_router_score.py --policy v2",
        "```",
        "",
        "Тесты (stdlib, синтетика, без GPU/сети):",
        "",
        "```bash",
        "python3 training/test_rules_match_type.py",
        "python3 training/test_hybrid_router_score.py",
        "```",
        "",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", default=str(ROOT), help="корень репозитория")
    ap.add_argument("--rules", default=None, help=f"предсказания правил (по умолчанию {DEFAULT_RULES})")
    ap.add_argument("--model", action="append", default=None, help="предсказания модели (можно повторять)")
    ap.add_argument("--policy", choices=list(POLICIES), default="v1",
                    help="политика гибрида: v1 (rule-first по raw==null) или v2 (по match_type); по умолчанию v1")
    ap.add_argument("--final-3seed", action="store_true",
                    help="строго 3 сида ckpt1658 (ax199-final-s*-prefill-thinkeval.json)")
    ap.add_argument("--n-boot", type=int, default=DEFAULT_BOOTSTRAP, help="число bootstrap-ресэмплов (>=2000)")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED, help="seed bootstrap (зафиксирован)")
    ap.add_argument("--out-json", default=None,
                    help=f"JSON-выход (по умолчанию {DEFAULT_OUT_JSON} для v1; {DEFAULT_OUT_JSON_V2} для v2)")
    ap.add_argument("--out-report", default=None,
                    help=f"Markdown-отчёт (по умолчанию {DEFAULT_OUT_REPORT} для v1; {DEFAULT_OUT_REPORT_V2} для v2)")
    args = ap.parse_args(argv)

    root = Path(args.root).resolve()
    rules_path = Path(args.rules) if args.rules else root / DEFAULT_RULES
    if not rules_path.is_absolute():
        rules_path = (root / rules_path).resolve()

    if args.model:
        model_paths = [Path(p) if Path(p).is_absolute() else (root / p).resolve() for p in args.model]
        group = "explicit"
    else:
        try:
            model_paths, group = discover_model_runs(root, final_only=args.final_3seed)
        except FileNotFoundError as exc:
            print(f"ERR: {exc}", file=sys.stderr)
            return 2
    missing = [str(p) for p in [rules_path] + model_paths if not p.exists()]
    if missing:
        print("ERR: нет входных файлов: " + ", ".join(missing), file=sys.stderr)
        return 2
    if args.n_boot < 2000:
        print(f"WARN: --n-boot={args.n_boot} < 2000 (критерий приёмки требует >= 2000)", file=sys.stderr)

    out = build_output(rules_path, model_paths, group, n_boot=args.n_boot, seed=args.seed, root=root,
                       policy=args.policy)
    default_json = DEFAULT_OUT_JSON if args.policy == "v1" else DEFAULT_OUT_JSON_V2
    default_report = DEFAULT_OUT_REPORT if args.policy == "v1" else DEFAULT_OUT_REPORT_V2
    out_json = Path(args.out_json) if args.out_json else root / default_json
    out_report = Path(args.out_report) if args.out_report else root / default_report
    if not out_json.is_absolute():
        out_json = (root / out_json).resolve()
    if not out_report.is_absolute():
        out_report = (root / out_report).resolve()
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_report.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    report_text = render_report_v2(out) if args.policy == "v2" else render_report(out)
    out_report.write_text(report_text, encoding="utf-8")

    # краткая сводка в stdout
    by_key = {s["slice_key"]: s for s in out["slices"]}
    overall = by_key.get("overall", out["slices"][-1])
    print(f"policy={args.policy} group={group} seeds={len(out['seeds'])} n={overall['n']} "
          f"routed={overall['routed']['count']}/{overall['n']} ({overall['routed']['frac'] * 100:.1f}%)")
    for k in ("rules_only", "model_only", "hybrid"):
        st = overall["strategies"][k]
        print(f"  {k:10s} acc={st['accuracy']:.3f} ci={st['accuracy_ci95']} "
              f"harm={st['harm']} gain={st['gain']} delta={st['delta_vs_rules_pp']:+.1f}pp")
    if out.get("slices_by_policy", {}).get("v2"):
        ov2 = {s["slice_key"]: s for s in out["slices_by_policy"]["v2"]}.get("overall")
        if ov2:
            h2 = ov2["strategies"]["hybrid"]
            print(f"  v2-hybrid  acc={h2['accuracy']:.3f} ci={h2['accuracy_ci95']} "
                  f"harm={h2['harm']} gain={h2['gain']} delta={h2['delta_vs_rules_pp']:+.1f}pp "
                  f"actions={ov2.get('actions', {})}")
    print(f"ADR-018/D4 met={out['adr018_d4']['met']} (model) / {out['adr018_d4']['met_hybrid']} (hybrid)")
    print(f"v2_acceptance met={out['v2_acceptance']['met']}")
    print(f"→ {out_json}\n→ {out_report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
