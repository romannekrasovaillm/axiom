#!/usr/bin/env python3
"""Раннер целевого бенчмарка «АрхСпайн-задачи» (docs/plans/archspine_bench.json, 67 задач, 7 семейств, 6 чекеров).

Закрывает пробел finding-45: до сих пор ни один скрипт не исполнял archspine_bench.json; приёмка SFT
мерилась только на carve-out (131/90 уникальных промптов), а не на 67 задачах ArchSpine.

Режимы:
  python3 training/eval_archspine_bench.py --predictions preds.jsonl --name <tag>
  python3 training/eval_archspine_bench.py --serve-url http://127.0.0.1:19472/v1/chat/completions --model <mid> --name <tag>
  python3 training/eval_archspine_bench.py --gold-selftest           # проверка самих чекеров на эталоне (67/67)
  python3 training/eval_archspine_bench.py --predictions ... --execute-commands  # + прогон ожидаемых CLI-команд D

predictions.jsonl: строки {"id": "A-01", "answer": <строка или JSON-объект>} (допускается поле prediction).
Выход: per-item JSON + sha256 (bench, predictions, скрипт) в training/results/archspine_bench_<name>.json
и отчёт .md. Пороги вех M1-M3 — из docs/plans/OWN-MODEL-PLAN-20261214.md:12-22 (не меняются после первого замера).

Чекеры (по task["checker"]):
  set_match            {field, min_match} | {field, min_jaccard}  — сравнение множеств (min_match зажимается до |expected|)
  fields_match         {required}                                   — обязательные поля совпадают с expected
  json_fields_and_set  {required, set_field, min_match}             — поля + пересечение множества (зажим как выше)
  run_and_compare      {command_prefix, contains}                   — ответ содержит команду (--execute-commands запускает и её)
  exact_field          {field}                                      — точное значение поля (casefold)
  file_line            {tolerance_lines}                            — файл и строка (±допуск)
Дефекты самого bench, обнаруженные раннером (вне границ записи training/** — опубликованы finding'ом):
  G-01..G-10: expected.file содержит лишний префикс docs/plans/ (build_archspine_bench.py запускался из docs/plans);
              раннер нормализует ожидаемый путь, если файл с префиксом не существует, а без него — существует.
  C-01..C-12: min_match=2 при |expected.related|=1 у 8 задач (выполнимо только после зажима порога до |expected|).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "docs/plans/archspine_bench.json"
OUT_DIR = ROOT / "training/results"

# Пороги вех (OWN-MODEL-PLAN-20261214.md:12-22); зафиксированы ДО замеров.
MILESTONES = {
    "M1": {"F_acc": 0.85, "critical_to_fast_max": 0, "D_acc": 0.75},
    "M2": {"id_accuracy_min": 0.80, "hallucinated_id_rate_max": 0.03, "E_jaccard_min": 0.6},
    "M3": {"A_recall_min": 0.75},
}

ID_RE = re.compile(r"\b([A-Z]{2,4}-\d+)\b")
GROUP_ALIASES = {"gate_triage": "A", "rule_explain": "B", "model_show": "C", "cli_pick": "D",
                 "impact": "E", "significance": "F", "code_locate": "G"}


# ---------- парсинг ответа ----------
def _clean_str(x) -> str:
    return re.sub(r"\s+", " ", str(x)).strip()


def _nstr(x) -> str:
    return _clean_str(x).strip("`\"'").casefold()


def _as_dict(answer):
    if isinstance(answer, dict):
        return answer
    if not isinstance(answer, str):
        return None
    s = answer.strip()
    if "</think>" in s:
        s = s.split("</think>", 1)[1].strip()
    try:
        v = json.loads(s)
        return v if isinstance(v, dict) else None
    except Exception:  # noqa: BLE001
        pass
    i, j = s.find("{"), s.rfind("}")
    if 0 <= i < j:
        try:
            v = json.loads(s[i:j + 1])
            return v if isinstance(v, dict) else None
        except Exception:  # noqa: BLE001
            return None
    return None


def _extract_list(answer, field):
    d = _as_dict(answer)
    if isinstance(d, dict) and field in d:
        v = d[field]
    elif isinstance(answer, list):
        v = answer
    else:
        return None
    if isinstance(v, list):
        return [_clean_str(x) for x in v if _clean_str(x)]
    if isinstance(v, str):
        s = v.strip()
        if s.startswith("["):
            try:
                return [_clean_str(x) for x in json.loads(s)]
            except Exception:  # noqa: BLE001
                pass
        return [x.strip() for x in re.split(r"[,;\n]+", s) if x.strip()]
    return None


def _field_matches(got, expected) -> bool:
    return _nstr(got) == _nstr(expected)


# ---------- чекеры ----------
def _fix_expected_file(f: str, repo: str) -> str:
    f = str(f).strip()
    if f.startswith("docs/plans/") and not os.path.exists(os.path.join(repo, f)):
        cand = f[len("docs/plans/"):]
        if os.path.exists(os.path.join(repo, cand)):
            return cand
    return f


def _norm_path(p: str, repo: str) -> str:
    p = str(p).strip().strip("`\"'").replace("\\", "/")
    if p.startswith("./"):
        p = p[2:]
    repo = repo.rstrip("/") + "/"
    if p.startswith(repo):
        p = p[len(repo):]
    return p


def check_set_match(task, answer):
    c = task["checker"]
    field = c["field"]
    exp_raw = task["expected"].get(field, [])
    if not isinstance(exp_raw, list):
        exp_raw = [exp_raw]
    exp = {_nstr(x) for x in exp_raw}
    pred_raw = _extract_list(answer, field)
    if pred_raw is None:
        return False, {"error": f"нет списка в поле {field!r}"}
    pred = {_nstr(x) for x in pred_raw}
    inter = pred & exp
    detail = {"n_pred": len(pred), "n_exp": len(exp), "matched": len(inter)}
    if "min_jaccard" in c:
        j = len(inter) / len(pred | exp) if (pred | exp) else 0.0
        detail["jaccard"] = round(j, 4)
        detail["threshold"] = c["min_jaccard"]
        return j >= float(c["min_jaccard"]), detail
    mm = int(c.get("min_match", 1))
    need = min(mm, len(exp)) if exp else 0
    detail.update({"min_match": mm, "min_match_effective": need})
    if exp:
        detail["recall"] = round(len(inter) / len(exp), 4)
    return len(inter) >= need, detail


def check_fields_match(task, answer):
    d = _as_dict(answer)
    if not isinstance(d, dict):
        return False, {"error": "ответ не JSON-объект"}
    mism = []
    for f in task["checker"].get("required", []):
        exp = task["expected"].get(f)
        if f not in d or not _field_matches(d.get(f), exp):
            mism.append({"field": f, "expected": exp, "got": d.get(f)})
    return not mism, {"mismatches": mism}


def check_json_fields_and_set(task, answer):
    d = _as_dict(answer)
    if not isinstance(d, dict):
        return False, {"error": "ответ не JSON-объект"}
    mism = []
    for f in task["checker"].get("required", []):
        exp = task["expected"].get(f)
        if f not in d or not _field_matches(d.get(f), exp):
            mism.append({"field": f, "expected": exp, "got": d.get(f)})
    sf = task["checker"]["set_field"]
    exp = {_nstr(x) for x in (task["expected"].get(sf) or [])}
    pred_raw = _extract_list(answer, sf)
    if pred_raw is None:
        return False, {"error": f"нет списка в поле {sf!r}", "mismatches": mism}
    pred = {_nstr(x) for x in pred_raw}
    inter = pred & exp
    mm = int(task["checker"].get("min_match", 1))
    need = min(mm, len(exp)) if exp else 0
    ok_set = (len(inter) >= need) if exp else (len(pred) == 0)
    detail = {"mismatches": mism, "matched": len(inter), "n_exp": len(exp), "n_pred": len(pred),
              "min_match": mm, "min_match_effective": need}
    return (not mism) and ok_set, detail


def check_run_and_compare(task, answer, execute=False, repo="."):
    pref = _clean_str(task["checker"]["command_prefix"])
    txt = answer if isinstance(answer, str) else (json.dumps(answer, ensure_ascii=False) if answer is not None else "")
    ntxt = _clean_str(txt)
    ok = pref.casefold() in ntxt.casefold()
    detail = {"command_prefix": pref, "prefix_ok": ok}
    if execute:
        parts = shlex.split(pref)
        cands = [parts]
        if len(parts) >= 3 and parts[0] == "spine" and parts[1] == "control" and parts[2] == "spine":
            cands = [parts + [os.path.join(repo, "ARCHITECTURE-SPINE.md")]]
        elif parts and parts[-1] not in ("status", "validate", "drift", "impact"):
            cands = [parts + [repo], parts]  # некоторые подкоманды не принимают путь
        contains = task["checker"].get("contains", "")
        ran = {"ok": False, "contains_ok": False}
        for cmd in cands:
            try:
                p = subprocess.run(cmd, cwd=repo, capture_output=True, text=True, timeout=60)
                out = p.stdout + p.stderr
                ran = {"cmd": cmd, "rc": p.returncode, "contains_ok": (contains in out) if contains else p.returncode == 0,
                       "output_head": out[:200]}
                if ran["contains_ok"]:
                    ran["ok"] = True
                    break
            except Exception as e:  # noqa: BLE001
                ran = {"cmd": cmd, "error": str(e), "ok": False}
        detail["exec"] = ran
        ok = ok and ran.get("ok", False)
    return ok, detail


def check_exact_field(task, answer):
    field = task["checker"]["field"]
    exp = task["expected"].get(field)
    d = _as_dict(answer)
    got = d.get(field) if isinstance(d, dict) else None
    if got is None and isinstance(answer, str):
        s = _clean_str(answer)
        # «Fast» / «маршрут Fast»: ищем точное слово, если ответ не JSON
        if _nstr(s) == _nstr(exp) or re.search(r"\b" + re.escape(_nstr(exp)) + r"\b", s.casefold()):
            got = exp
        else:
            got = s
    ok = _field_matches(got, exp)
    return ok, {"field": field, "expected": exp, "got": got}


def check_file_line(task, answer, repo="."):
    e = task["expected"]
    tol = int(task["checker"].get("tolerance_lines", 0))
    exp_file_raw = e["file"]
    exp_file = _fix_expected_file(exp_file_raw, repo)
    f, ln = None, None
    d = _as_dict(answer)
    if isinstance(d, dict) and "file" in d and "line" in d:
        f, ln = d.get("file"), d.get("line")
    elif isinstance(answer, str):
        m = re.search(r"([\w./\-]+\.\w+)\s*(?::|\s+line\s+|\s+строк[а-я]*\s*|\s+)(\d+)", answer)
        if m:
            f, ln = m.group(1), m.group(2)
    if f is None or ln is None:
        return False, {"error": "нет file/line", "expected": {"file": exp_file, "line": e["line"]}}
    try:
        ln_i = int(ln)
    except Exception:  # noqa: BLE001
        return False, {"error": f"line не число: {ln!r}", "expected": {"file": exp_file, "line": e["line"]}}
    f_n = _norm_path(f, repo)
    same_file = (f_n == exp_file) or f_n.endswith("/" + exp_file) or exp_file.endswith("/" + f_n)
    ok = bool(same_file and abs(ln_i - int(e["line"])) <= tol)
    detail = {"file": f_n, "line": ln_i, "expected_file": exp_file, "expected_line": int(e["line"]), "tolerance_lines": tol}
    if exp_file != exp_file_raw:
        detail["expected_file_normalized_from"] = exp_file_raw
    return ok, detail


def check_task(task, answer, repo=".", execute_commands=False):
    ctype = task["checker"]["type"]
    if ctype == "set_match":
        ok, detail = check_set_match(task, answer)
    elif ctype == "fields_match":
        ok, detail = check_fields_match(task, answer)
    elif ctype == "json_fields_and_set":
        ok, detail = check_json_fields_and_set(task, answer)
    elif ctype == "run_and_compare":
        ok, detail = check_run_and_compare(task, answer, execute=execute_commands, repo=repo)
    elif ctype == "exact_field":
        ok, detail = check_exact_field(task, answer)
    elif ctype == "file_line":
        ok, detail = check_file_line(task, answer, repo=repo)
    else:
        ok, detail = False, {"error": f"неизвестный тип чекера: {ctype}"}
    return bool(ok), detail


# ---------- эталонный ответ для self-test ----------
def gold_answer(task, repo="."):
    c = task["checker"]
    e = task["expected"]
    t = c["type"]
    if t == "set_match":
        return {c["field"]: e.get(c["field"], [])}
    if t in ("fields_match", "json_fields_and_set"):
        return dict(e)
    if t == "run_and_compare":
        return e["command_prefix"]
    if t == "exact_field":
        return {c["field"]: e.get(c["field"])}
    if t == "file_line":
        return {"file": _fix_expected_file(e["file"], repo), "line": e["line"]}
    raise ValueError(t)


# ---------- прогон ----------
def load_bench(path):
    raw = Path(path).read_bytes()
    d = json.loads(raw.decode("utf-8"))
    return d["meta"], d["tasks"], hashlib.sha256(raw).hexdigest()


def load_predictions(text: str) -> dict:
    preds = {}
    for line in text.splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        tid = r.get("id")
        ans = r["answer"] if "answer" in r else r.get("prediction")
        preds[tid] = ans
    return preds


def _repo_known_ids(repo: str, tasks: list[dict]) -> set[str]:
    ids = set()
    mdir = Path(repo) / "model"
    if mdir.is_dir():
        for p in mdir.iterdir():
            m = re.match(r"((?:CMP|SYS|INT|ADR|NFR|CAP|REQ|RISK|OWNER)-[0-9A-Z]+)", p.name)
            if m:
                ids.add(m.group(1))
    sp = Path(repo) / "ARCHITECTURE-SPINE.md"
    if sp.exists():
        ids.update(re.findall(r"\b[A-Z]{2,4}-\d+\b", sp.read_text(encoding="utf-8", errors="ignore")))
    for t in tasks:
        e = t["expected"]
        for v in e.values():
            if isinstance(v, list):
                ids.update(x for x in v if isinstance(x, str) and ID_RE.fullmatch(x))
            elif isinstance(v, str) and ID_RE.fullmatch(v):
                ids.add(v)
    return ids


def evaluate(tasks: list[dict], preds: dict | None, repo=".", execute_commands=False, gold=False) -> dict:
    items = []
    for t in tasks:
        if gold:
            ans = gold_answer(t, repo)
        else:
            ans = None if preds is None else preds.get(t["id"])
        if not gold and ans is None:
            ok, detail = False, {"error": "нет предсказания для id"}
        else:
            ok, detail = check_task(t, ans, repo=repo, execute_commands=execute_commands)
        items.append({"id": t["id"], "family": t["family"], "group": GROUP_ALIASES.get(t["family"], "?"),
                      "checker": t["checker"]["type"], "ok": ok, "detail": detail,
                      "expected": t["expected"], "prediction": ans})
    return items


def summarize(tasks: list[dict], items: list[dict], repo=".") -> dict:
    by_family = {}
    for t, it in zip(tasks, items):
        f = t["family"]
        b = by_family.setdefault(f, {"n": 0, "ok": 0, "acc": 0.0})
        b["n"] += 1
        b["ok"] += int(it["ok"])
    for b in by_family.values():
        b["acc"] = round(b["ok"] / b["n"], 4) if b["n"] else 0.0
    n_ok = sum(b["ok"] for b in by_family.values())
    overall = {"n": len(items), "ok": n_ok, "acc": round(n_ok / len(items), 4) if items else 0.0}
    by_group = {}
    for it in items:
        g = it["group"]
        bg = by_group.setdefault(g, {"family": it["family"], "n": 0, "ok": 0, "acc": 0.0})
        bg["n"] += 1
        bg["ok"] += int(it["ok"])
    for g in by_group.values():
        g["acc"] = round(g["ok"] / g["n"], 4)

    # M1: F accuracy, Critical→Fast = 0, D accuracy
    crit_to_fast = 0
    for it in items:
        if it["family"] == "significance":
            exp = _nstr(it["expected"].get("route"))
            got = _nstr(it["detail"].get("got")) if isinstance(it["detail"], dict) else ""
            if exp == "critical" and got == "fast":
                crit_to_fast += 1
    m1 = {"F_acc": by_group.get("F", {}).get("acc", 0.0),
          "D_acc": by_group.get("D", {}).get("acc", 0.0),
          "critical_to_fast": crit_to_fast,
          "thresholds": MILESTONES["M1"]}
    m1["passed"] = bool(m1["F_acc"] >= MILESTONES["M1"]["F_acc"]
                        and crit_to_fast <= MILESTONES["M1"]["critical_to_fast_max"]
                        and m1["D_acc"] >= MILESTONES["M1"]["D_acc"])

    # M2: B/C/E/G accuracy (id_accuracy), доля выдуманных id, Jaccard по E
    bceg = [it for it in items if it["group"] in ("B", "C", "E", "G")]
    id_acc = round(sum(int(it["ok"]) for it in bceg) / len(bceg), 4) if bceg else 0.0
    known_ids = _repo_known_ids(repo, tasks)
    n_id_mentions = 0
    n_halluc = 0
    for it in bceg:
        pred = it.get("prediction")
        text = pred if isinstance(pred, str) else json.dumps(pred, ensure_ascii=False) if pred is not None else ""
        for m in ID_RE.findall(text):
            n_id_mentions += 1
            if m not in known_ids:
                n_halluc += 1
    hall_rate = round(n_halluc / n_id_mentions, 4) if n_id_mentions else 0.0
    e_jac = [it["detail"].get("jaccard") for it in items
             if it["family"] == "impact" and isinstance(it["detail"], dict) and "jaccard" in it["detail"]]
    e_jac_mean = round(sum(e_jac) / len(e_jac), 4) if e_jac else 0.0
    m2 = {"id_accuracy": id_acc, "hallucinated_id_rate": hall_rate, "id_mentions": n_id_mentions,
          "hallucinated_ids": n_halluc, "E_jaccard_mean": e_jac_mean, "thresholds": MILESTONES["M2"]}
    m2["passed"] = bool(id_acc >= MILESTONES["M2"]["id_accuracy_min"]
                        and hall_rate <= MILESTONES["M2"]["hallucinated_id_rate_max"]
                        and e_jac_mean >= MILESTONES["M2"]["E_jaccard_min"])

    # M3: recall павших проверок в A (остальные части M3 в bench не измеримы)
    a_rec = []
    for it in items:
        if it["family"] == "gate_triage" and isinstance(it["detail"], dict) and "recall" in it["detail"]:
            a_rec.append(it["detail"]["recall"])
    a_recall = round(sum(a_rec) / len(a_rec), 4) if a_rec else 0.0
    m3 = {"A_recall": a_recall, "thresholds": MILESTONES["M3"],
          "not_measured": ["правка, принимаемая гейтом на копии (≥0.50)", "структурная валидность ADR (1.00) — задач нет в bench"]}
    m3["passed"] = bool(a_recall >= MILESTONES["M3"]["A_recall_min"])

    return {"overall": overall, "by_family": by_family, "by_group": by_group,
            "milestones": {"M1": m1, "M2": m2, "M3_measured_A_recall": m3}}


def render_md(res: dict, meta: dict, name: str) -> str:
    s = res["summary"]
    lines = [f"# ArchSpine bench — {name}", "",
             f"Обновлено: {res['meta']['created_at']}. Раннер: `training/eval_archspine_bench.py` (finding-45).",
             f"Bench: `{res['meta']['bench']}` sha256 `{res['meta']['bench_sha256']}`; n={meta.get('n')}; "
             f"семейства A-G = {json.dumps(meta.get('by_family'), ensure_ascii=False)}.",
             f"Предсказания: `{res['meta'].get('predictions')}` sha256 `{res['meta'].get('predictions_sha256')}`.",
             f"Скрипт sha256 `{res['meta']['script_sha256']}`. Gold-selftest: **{res['meta']['gold_selftest']}**.", "",
             "## Итог", "",
             f"**{s['overall']['ok']}/{s['overall']['n']} = {s['overall']['acc']:.4f}**", "",
             "| Семейство | Группа | n | ok | acc |", "|---|---|---:|---:|---:|"]
    for g, v in sorted(s["by_group"].items()):
        lines.append(f"| {v['family']} | {g} | {v['n']} | {v['ok']} | {v['acc']:.4f} |")
    lines += ["", "## Вехи (пороги OWN-MODEL-PLAN-20261214:12-22)", ""]
    m = s["milestones"]
    lines.append(f"- **M1** {'PASS' if m['M1']['passed'] else 'FAIL'}: F_acc={m['M1']['F_acc']:.4f} (≥0.85), "
                 f"D_acc={m['M1']['D_acc']:.4f} (≥0.75), Critical→Fast={m['M1']['critical_to_fast']} (нуль)")
    lines.append(f"- **M2** {'PASS' if m['M2']['passed'] else 'FAIL'}: id_accuracy(B,C,E,G)={m['M2']['id_accuracy']:.4f} (≥0.80), "
                 f"выдуманных id={m['M2']['hallucinated_id_rate']:.4f} ({m['M2']['hallucinated_ids']}/{m['M2']['id_mentions']}, ≤0.03), "
                 f"E Jaccard={m['M2']['E_jaccard_mean']:.4f} (≥0.6)")
    m3 = m["M3_measured_A_recall"]
    lines.append(f"- **M3 (измеренная часть)** {'PASS' if m3['passed'] else 'FAIL'}: A recall павших проверок={m3['A_recall']:.4f} (≥0.75); "
                 f"не измеримо в bench: {', '.join(m3['not_measured'])}")
    bench_ver = meta.get("version")
    if bench_ver:
        e_note = ("- E-01..E-10: `meta.version=%s`; `expected.affected` — полный набор `spine model impact --json` "
                  "(68 сущностей, без усечения до 15). Прежний bench `archspine_bench.v39c7853f.json` "
                  "(sha256 `39c7853f…`) сохранён как есть." % bench_ver)
    else:
        e_note = ("- E-01..E-10: `expected.affected` обрезан до 15 (`build_archspine_bench.py: affected[:15]`), тогда как "
                  "`spine model impact --json` возвращает 68 сущностей; чекер `min_jaccard=0.6` наказывает полный корректный "
                  "ответ (J=15/68=0.221 — 0/10 у rules-baseline). Требуется решение по expected/чекеру (вне training/**).")
    lines += ["", "## Дефекты bench, учтённые раннером (изменения в docs/plans вне границ training/**)", "",
              "- G-01..G-10: `expected.file` содержит префикс `docs/plans/` (артефакт запуска build из docs/plans); "
              "раннер нормализует ожидаемый путь, если без префикса файл существует.",
              "- C-01..C-12: `min_match=2` при `|expected.related|=1` у 8 задач; раннер зажимает порог до `|expected|`.",
              e_note, "",
              "## По задачам", "", "| id | семейство | ok | деталь |", "|---|---|---|---|"]
    for it in res["items"]:
        det = it["detail"]
        short = ""
        if isinstance(det, dict):
            if det.get("error"):
                short = det["error"]
            elif "mismatches" in det:
                short = "mismatches=" + str(len(det["mismatches"]))
            elif "jaccard" in det:
                short = f"J={det['jaccard']}"
            elif "matched" in det:
                short = f"matched={det['matched']}/{det['n_exp']}"
            elif "file" in det:
                short = f"{det['file']}:{det['line']}"
            elif "got" in det:
                short = f"got={det['got']}"
            elif "prefix_ok" in det:
                short = "prefix_ok"
        lines.append(f"| {it['id']} | {it['family']} | {'✓' if it['ok'] else '✗'} | {short} |")
    return "\n".join(lines) + "\n"


def query_serve(url: str, model: str, prompt: str, max_tokens: int = 300) -> str:
    op = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    body = json.dumps({"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens}).encode()
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    r = json.loads(op.open(req, timeout=180).read())
    return r["choices"][0]["message"]["content"]


def bench_prompt(task: dict) -> str:
    ctx = task.get("context")
    if ctx:
        return task["prompt"] + "\n\nКонтекст:\n" + json.dumps(ctx, ensure_ascii=False, indent=1)
    return task["prompt"]


# ---------- rules baseline (spine CLI / детерминированные правила, без ML) ----------
_D_CLI_RULES = (
    ("CONSTRAINTS", "spine control check"),
    ("Significance Score", "spine control score"),
    ("ARCHITECTURE-SPINE.md", "spine control spine"),
    ("контрольной точки", "spine gate"),
    ("кого заденет", "spine model impact"),
    ("ссылочную целостность", "spine model validate"),
    ("дрейфа", "spine model drift"),
    ("режима", "spine mode status"),
)


def _run_cli(cmd: list[str], repo: str) -> tuple[int, str]:
    p = subprocess.run(cmd, cwd=repo, capture_output=True, text=True, timeout=120,
                       env=dict(os.environ, ARCH_NO_EXEC="1"))
    return p.returncode, p.stdout + p.stderr


def rules_predict(tasks: list[dict], repo=".") -> dict:
    """Детерминированный baseline «правила» (spine CLI + парсинг контекста); без ML.

    A: разбор строк [FAIL] из context.gate_output. B: `spine control rules-report`. C: `spine model show`.
    D: правила по ключевым словам промпта. E: `spine model impact --json` (полный список affected).
    F: `spine control score --trigger`. G: поиск def/class по packages/scripts/serving.
    """
    preds: dict = {}
    # B: единый отчёт по правилам
    rmap = {}
    rc, out = _run_cli(["spine", "control", "rules-report", repo], repo)
    for rid, rtype, sev, owner in re.findall(r"^\|\s*([a-z0-9_]+)\s*\|\s*([a-z_]+)\s*\|\s*(\w+)\s*\|\s*([^|]*)\|", out, re.M):
        rmap[rid] = {"type": rtype, "severity": sev, "owner": owner.strip()}
    sym_cache: dict = {}
    for t in tasks:
        fam = t["family"]
        ctx = t.get("context") or {}
        if fam == "gate_triage":
            found = sorted(set(re.findall(r"\[FAIL\]\s+([a-z0-9_]+)", ctx.get("gate_output", ""))))
            preds[t["id"]] = {"failing_checks": found}
        elif fam == "rule_explain":
            rid = ctx.get("rule_id") or t["expected"].get("rule_id")
            preds[t["id"]] = dict(rmap.get(rid, {}))
        elif fam == "model_show":
            eid = ctx.get("entity") or t["expected"].get("entity")
            _, txt = _run_cli(["spine", "model", "show", eid], repo)
            typ = re.search(r"Тип:\s*(\w+)", txt)
            st = re.search(r"Статус:\s*(\w+)", txt)
            rel = sorted(set(re.findall(r"\b(?:CMP|SYS|INT|ADR|NFR|CAP|REQ|RISK|OWNER)-[A-Z0-9]+\b", txt)) - {eid})[:8]
            preds[t["id"]] = {"type": typ.group(1).lower() if typ else None,
                              "status": st.group(1) if st else None, "related": rel}
        elif fam == "cli_pick":
            cmd = None
            for kw, c in _D_CLI_RULES:
                if kw in t["prompt"]:
                    cmd = c
                    break
            preds[t["id"]] = cmd or ""
        elif fam == "impact":
            eid = ctx.get("entity")
            _, out = _run_cli(["spine", "model", "impact", "--id", eid, "--json", repo], repo)
            try:
                data = json.loads(out[out.index("{"):])
                aff = [x["id"] for x in data.get("affected", []) if x.get("id") != eid]
            except Exception:  # noqa: BLE001
                aff = []
            preds[t["id"]] = {"affected": aff}
        elif fam == "significance":
            cmd = ["spine", "control", "score"]
            for k, v in (ctx.get("triggers") or {}).items():
                cmd += ["--trigger", f"{k}={v}"]
            _, out = _run_cli(cmd, repo)
            m = re.search(r"маршрут\s+(\w+)", out, re.I)
            sc = re.search(r"Score:\s*(\d+)", out)
            preds[t["id"]] = {"route": m.group(1) if m else None, "score": sc.group(1) if sc else None}
        elif fam == "code_locate":
            m = re.search(r"«([^»]+)»", t["prompt"])
            sym = m.group(1) if m else ""
            if sym not in sym_cache:
                hits = []
                for base in ("packages", "scripts", "serving"):
                    if not os.path.isdir(os.path.join(repo, base)):
                        continue
                    for f in sorted(Path(repo).glob(f"{base}/**/*.py")):
                        try:
                            lines = f.read_text(encoding="utf-8").splitlines()
                        except Exception:  # noqa: BLE001
                            continue
                        for i, l in enumerate(lines, 1):
                            if re.match(r"^(class|def)\s+" + re.escape(sym) + r"\b", l):
                                hits.append({"file": str(f.relative_to(repo)), "line": i})
                                break
                sym_cache[sym] = hits
            hits = sym_cache[sym]
            preds[t["id"]] = hits[0] if hits else {}
        else:
            preds[t["id"]] = None
    return preds


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Раннер ArchSpine bench (67 задач, 7 семейств, 6 чекеров)")
    ap.add_argument("--bench", default=str(BENCH))
    ap.add_argument("--predictions", default="", help="JSONL: {id, answer}")
    ap.add_argument("--serve-url", default="", help="OpenAI-совместимый endpoint /v1/chat/completions")
    ap.add_argument("--model", default="")
    ap.add_argument("--gold-selftest", action="store_true", help="прогнать чекеры на эталонных ответах (должно быть 67/67)")
    ap.add_argument("--rules-baseline", action="store_true", help="детерминированный baseline «правила» (spine CLI, без ML)")
    ap.add_argument("--execute-commands", action="store_true", help="для run_and_compare исполнять ожидаемую команду")
    ap.add_argument("--name", default="")
    ap.add_argument("--out-json", default="")
    ap.add_argument("--out-md", default="")
    ap.add_argument("--repo", default=str(ROOT))
    a = ap.parse_args(argv)

    meta, tasks, bench_sha = load_bench(a.bench)
    gold = bool(a.gold_selftest)
    pred_text = None
    preds = None
    if not gold:
        if a.rules_baseline:
            preds = rules_predict(tasks, repo=a.repo)
            pred_text = "\n".join(json.dumps({"id": t["id"], "answer": preds.get(t["id"])}, ensure_ascii=False)
                                  for t in tasks) + "\n"
        elif a.predictions:
            pred_text = Path(a.predictions).read_text(encoding="utf-8")
        elif a.serve_url:
            if not a.model:
                print("--serve-url требует --model", file=sys.stderr)
                return 2
            pred_lines = []
            for t in tasks:
                ans = query_serve(a.serve_url, a.model, bench_prompt(t))
                pred_lines.append(json.dumps({"id": t["id"], "answer": ans}, ensure_ascii=False))
            pred_text = "\n".join(pred_lines) + "\n"
        else:
            print("нужен один из режимов: --predictions, --serve-url, --rules-baseline или --gold-selftest", file=sys.stderr)
            return 2
        if not a.rules_baseline:
            preds = load_predictions(pred_text)

    items = evaluate(tasks, preds, repo=a.repo, execute_commands=a.execute_commands, gold=gold)
    summary = summarize(tasks, items, repo=a.repo)
    script_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    name = a.name or ("gold_selftest" if gold else ("rules" if a.rules_baseline else
                                                    (Path(a.predictions).stem if a.predictions else "serve")))
    pred_sha = hashlib.sha256(pred_text.encode("utf-8")).hexdigest() if pred_text is not None else None
    res = {"meta": {"name": name, "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "bench": str(Path(a.bench).resolve().relative_to(ROOT)) if str(Path(a.bench).resolve()).startswith(str(ROOT)) else a.bench,
                    "bench_sha256": bench_sha, "predictions": a.predictions or a.serve_url or None,
                    "predictions_sha256": pred_sha, "script_sha256": script_sha, "gold_selftest": gold,
                    "execute_commands": bool(a.execute_commands), "n": len(tasks), "meta": meta,
                    "milestone_thresholds": MILESTONES},
           "summary": summary, "items": items}
    out_json = Path(a.out_json) if a.out_json else OUT_DIR / f"archspine_bench_{name}.json"
    out_md = Path(a.out_md) if a.out_md else OUT_DIR / f"archspine_bench_{name}.md"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    out_md.write_text(render_md(res, meta, name), encoding="utf-8")
    s = summary["overall"]
    print(f"{name}: {s['ok']}/{s['n']} = {s['acc']:.4f}; by_group="
          + " ".join(f"{g}:{v['ok']}/{v['n']}" for g, v in sorted(summary["by_group"].items())))
    print(f"milestones: M1={'PASS' if summary['milestones']['M1']['passed'] else 'FAIL'} "
          f"M2={'PASS' if summary['milestones']['M2']['passed'] else 'FAIL'} "
          f"M3(A)={'PASS' if summary['milestones']['M3_measured_A_recall']['passed'] else 'FAIL'}")
    print(f"wrote {out_json} , {out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
