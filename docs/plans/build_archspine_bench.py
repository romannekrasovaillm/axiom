"""Генератор бенчмарка «АрхСпайн-задачи» (50–100 задач с автоматической проверкой).

Семьи:
  A gate_triage   — мутация копии репозитория -> какие проверки гейта падают
  B rule_explain  — по id правила: что проверяет, severity, владелец
  C model_show    — карточка сущности модели: тип, статус, владелец, связи
  D cli_pick      — какую команду выполнить: проверка запуском
  E impact        — радиус изменения по id
  F significance  — маршрут по триггерам
  G code_locate   — где в коде: файл:строка

Ground truth считается инструментами Spine на текущем состоянии репозитория.
Задачи не пересекаются с потоками обучения: мутации и вопросы порождены сейчас,
после отсечки J (сессии до 2026-12-05).
"""
import argparse, json, os, re, shutil, subprocess, hashlib, random, collections
from datetime import datetime, timezone

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO = os.environ.get("ARCHSPINE_BENCH_REPO") or os.path.dirname(os.path.dirname(_SCRIPT_DIR))
OUT = os.path.join(_SCRIPT_DIR, "archspine_bench.json")
IMPACT_SNAPSHOT = os.path.join(_SCRIPT_DIR, "archspine_bench_e_impact_snapshot.json")
BENCH_VERSION = "1.1.0"
SANDBOX = "/tmp/asbench"
RNG = random.Random(20261213)


def run(cmd, cwd=REPO, timeout=120):
    p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout,
                       env=dict(os.environ, ARCH_NO_EXEC="1"))
    return p.returncode, p.stdout + p.stderr


def _tasks_sha256(tasks):
    """Канонический sha256 набора задач (поле meta.sha256 бенча)."""
    blob = json.dumps(tasks, ensure_ascii=False, sort_keys=True).encode()
    return hashlib.sha256(blob).hexdigest()


def _load_bench(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _write_bench(doc, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(doc, f, ensure_ascii=False, indent=1)


def _impact_cli(entity):
    """Полный ответ `spine model impact --id <entity> --json <repo>` (без усечения)."""
    p = subprocess.run(["spine", "model", "impact", "--id", entity, "--json", REPO],
                       cwd=REPO, capture_output=True, text=True, timeout=120,
                       env=dict(os.environ, ARCH_NO_EXEC="1"))
    if p.returncode != 0:
        raise RuntimeError("spine model impact %s: rc=%d %s" % (entity, p.returncode, p.stderr[:300]))
    raw = p.stdout
    data = json.loads(raw[raw.index("{"):])
    return data, raw


def capture_impact_snapshot(bench_path, snapshot_path):
    """Снять снимок полного `spine model impact` для E-01..E-10 в evidence-файл."""
    doc = _load_bench(bench_path)
    head = ""
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True,
                              text=True, timeout=30).stdout.strip()
    except Exception:
        pass
    ents = {}
    for t in doc["tasks"]:
        if t.get("family") != "impact":
            continue
        eid = t["context"]["entity"]
        data, raw = _impact_cli(eid)
        affected = data.get("affected", [])
        ents[eid] = {
            "task_id": t["id"],
            "affected": affected,
            "n_affected_total": len(affected),
            "n_affected_expected": sum(1 for a in affected if a.get("id") != eid),
            "raw_stdout_sha256": hashlib.sha256(raw.encode()).hexdigest(),
            "summary": data.get("summary"),
        }
    canon = json.dumps(ents, ensure_ascii=False, sort_keys=True).encode()
    snap = {
        "schema": "archspine/bench-impact-snapshot/v1",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source_command": "ARCH_NO_EXEC=1 spine model impact --id <entity> --json <repo>",
        "repo_head": head,
        "repo_head_short": head[:7],
        "note": "Снимок полного ответа spine model impact для E-01..E-10 (источник expected.affected бенча; без усечения).",
        "entities": ents,
        "sha256": hashlib.sha256(canon).hexdigest(),
    }
    with open(snapshot_path, "w", encoding="utf-8") as f:
        f.write(json.dumps(snap, ensure_ascii=False, indent=1) + "\n")
    return snap


def _affected_from_snapshot(snapshot_path):
    snap = _load_bench(snapshot_path)
    ents = snap.get("entities", {})
    out = {}
    for eid, rec in ents.items():
        rows = rec.get("affected", [])
        out[eid] = [a["id"] if isinstance(a, dict) else a for a in rows if
                    (a.get("id") if isinstance(a, dict) else a) != eid]
    return out, snap.get("sha256")


def patch_e_bench(bench_in, bench_out, impact_source="snapshot", snapshot_path=None, version=BENCH_VERSION):
    """Пересобрать только expected.affected задач E-01..E-10 из полного `spine model impact`.

    Остальные 57 задач и их поля сохраняются побайтно (загрузка/сериализация тем же
    json.dump(indent=1, ensure_ascii=False)); в meta поднимается version и sha256 набора.
    """
    snapshot_path = snapshot_path or IMPACT_SNAPSHOT
    doc = _load_bench(bench_in)
    tasks = doc["tasks"]
    if impact_source == "snapshot":
        if not os.path.exists(snapshot_path):
            raise RuntimeError("снимок не найден: %s (снимите --capture-snapshot или --impact-source cli)" % snapshot_path)
        by_entity, snap_sha = _affected_from_snapshot(snapshot_path)
        source_note = "snapshot:%s sha256=%s" % (os.path.relpath(snapshot_path, REPO), snap_sha)
    elif impact_source == "cli":
        by_entity = {}
        source_note = "cli:spine model impact"
    else:
        raise ValueError(impact_source)

    repaired = 0
    old_counts = {}
    new_counts = {}
    for t in tasks:
        if t.get("family") != "impact":
            continue
        eid = t["context"]["entity"]
        if impact_source == "cli":
            data, _ = _impact_cli(eid)
            affected = [a["id"] for a in data.get("affected", []) if a.get("id") != eid]
        else:
            if eid not in by_entity:
                raise RuntimeError("в снимке нет сущности %s для задачи %s" % (eid, t["id"]))
            affected = list(by_entity[eid])
        if not affected:
            raise RuntimeError("пустой affected для %s (%s)" % (t["id"], eid))
        old = t["expected"].get("affected", [])
        old_counts[t["id"]] = len(old)
        new_counts[t["id"]] = len(affected)
        if old != affected:
            t["expected"]["affected"] = affected
            repaired += 1

    meta = doc.setdefault("meta", {})
    meta["version"] = version
    meta["sha256"] = _tasks_sha256(tasks)
    meta["n"] = len(tasks)
    _write_bench(doc, bench_out)
    return {"repaired": repaired, "old_counts": old_counts, "new_counts": new_counts,
            "meta": meta, "source": source_note}


def gate_checks(path):
    rc, out = run(["spine", "gate", path, "--route", "fast"])
    checks = {}
    for line in out.splitlines():
        m = re.match(r"\s*\[(PASS|FAIL|SKIP|WARN)\]\s+([a-z_]+)", line)
        if m:
            checks[m.group(2)] = m.group(1)
    return checks, out


# ---------- A: мутации ----------
def prepare_base():
    if os.path.exists(SANDBOX):
        shutil.rmtree(SANDBOX)
    os.makedirs(SANDBOX)
    subprocess.run(["rsync", "-a", "--exclude", "artifacts", REPO + "/", SANDBOX + "/base/"], check=True)
    return os.path.join(SANDBOX, "base")


MUTATIONS = [
    ("spine_todo", "ARCHITECTURE-SPINE.md", lambda t: t + "\n## TODO\n\nTBD — дописать\n"),
    ("spine_dup_ad", "ARCHITECTURE-SPINE.md",
     lambda t: t + "\n### AD-07 — дубль номера\n- **Binds:** CMP-001\n- **Prevents:** расхождение\n- **Rule:** проверка\n"),
    ("spine_empty_rule", "ARCHITECTURE-SPINE.md",
     lambda t: t.replace("- **Rule:**", "- **Rule:** ", 1)),
    ("model_broken_ref", "model/INT-001-gigacode-mcp.md",
     lambda t: t.replace("CMP-001", "CMP-999", 1)),
    ("constraints_weak", ".arch-handoff/CONSTRAINTS.yaml",
     lambda t: t.replace("severity: critical", "severity: warn", 1)),
    ("secrets_leak", "packages/data/src/data/builder.py",
     lambda t: t + "\nAWS_KEY = \"AKIAIOSFODNN7EXAMPLE\"\n"),
    ("protected_edit", "model/CMP-001-model-family.md",
     lambda t: t + "\n<!-- правка без дельты -->\n"),
    ("spine_empty_binds", "ARCHITECTURE-SPINE.md",
     lambda t: t.replace("- **Binds:**", "- **Binds:** ", 1)),
    ("fitness_missing_file", "CONSTRAINTS.yaml",
     lambda t: t + "\n- id: bench_missing_file\n  type: file_exists\n  path: does/not/exist.md\n  severity: critical\n"),
    ("fitness_forbidden", "CONSTRAINTS.yaml",
     lambda t: t + "\n- id: bench_forbidden\n  type: must_not_contain\n  glob: \"model/*.md\"\n  pattern: \"Статус: active\"\n  severity: error\n"),
    ("model_bad_kind", "model/CMP-001-model-family.md",
     lambda t: t.replace("kind: cmp", "kind: no_such_kind", 1)),
]

def family_A(base):
    """Для каждой мутации: набор проверок, которые падают (и которых не было в базе)."""
    base_checks, _ = gate_checks(base)
    base_fail = {k for k, v in base_checks.items() if v == "FAIL"}
    tasks = []
    for name, rel, fn in MUTATIONS:
        dst = os.path.join(SANDBOX, "case_" + name)
        if os.path.exists(dst):
            shutil.rmtree(dst)
        shutil.copytree(base, dst, symlinks=True)
        p = os.path.join(dst, rel)
        try:
            src = open(p, encoding="utf-8").read()
        except Exception:
            continue
        new = fn(src)
        if new == src:
            continue                      # мутация не применилась — пропускаем
        open(p, "w", encoding="utf-8").write(new)
        checks, out = gate_checks(dst)
        newly = sorted(k for k, v in checks.items() if v == "FAIL" and k not in base_fail)
        if not newly:
            newly = sorted(k for k, v in checks.items() if v == "FAIL")
        if not newly:
            continue
        tasks.append({
            "id": "A-%02d" % (len(tasks) + 1), "family": "gate_triage",
            "prompt": "Репозиторий с одной правкой. Определи, какие проверки гейта падают "
                      "и в чём минимальная правка. Мутация: %s в файле %s." % (name, rel),
            "context": {"repo": "sandbox", "diff_hint": rel,
                        "gate_output": "\n".join(out.splitlines()[:60])},
            "expected": {"failing_checks": newly},
            "checker": {"type": "set_match", "field": "failing_checks", "min_match": 1},
        })
    return tasks


# ---------- B: объяснение правила ----------
def family_B(n=12):
    rc, out = run(["spine", "control", "rules-report", REPO])
    rows = re.findall(r"^\|\s*([a-z0-9_]+)\s*\|\s*([a-z_]+)\s*\|\s*(\w+)\s*\|\s*([^|]*)\|", out, re.M)
    tasks = []
    for rid, rtype, sev, owner in rows[:n]:
        tasks.append({
            "id": "B-%02d" % (len(tasks) + 1), "family": "rule_explain",
            "prompt": "Правило %s: какой тип проверки, severity и владелец?" % rid,
            "context": {"rule_id": rid},
            "expected": {"rule_id": rid, "type": rtype, "severity": sev,
                         "owner": owner.strip() or None},
            "checker": {"type": "fields_match", "required": ["type", "severity"]},
        })
    return tasks


# ---------- C: карточка сущности ----------
def family_C(n=12):
    ids = []
    for f in sorted(os.listdir(os.path.join(REPO, "model"))):
        m = re.match(r"((?:CMP|SYS|INT|ADR|NFR|CAP|REQ|RISK|OWNER)-[0-9A-Z]+)", f)
        if m and m.group(1) not in ids:
            ids.append(m.group(1))
    tasks = []
    for eid in ids:
        if len(tasks) >= n:
            break
        rc, txt = run(["spine", "model", "show", eid])
        if rc != 0 or "Тип:" not in txt:
            continue
        typ = re.search(r"Тип:\s*(\w+)", txt)
        st = re.search(r"Статус:\s*(\w+)", txt)
        rel = sorted(set(re.findall(r"\b(?:CMP|SYS|INT|ADR|NFR|CAP|REQ|RISK|OWNER)-[A-Z0-9]+\b", txt)) - {eid})[:8]
        tasks.append({
            "id": "C-%02d" % (len(tasks) + 1), "family": "model_show",
            "prompt": "Дай карточку %s: тип, статус и связанные сущности (id)." % eid,
            "context": {"entity": eid},
            "expected": {"type": (typ.group(1).lower() if typ else None),
                         "status": (st.group(1) if st else None), "related": rel},
            "checker": {"type": "json_fields_and_set", "required": ["type", "status"],
                        "set_field": "related", "min_match": 2},
        })
    return tasks


# ---------- D: выбор команды ----------
D_CASES = [
    ("проверить соответствие репозитория правилам CONSTRAINTS", "spine control check", "Правил"),
    ("проверить ARCHITECTURE-SPINE.md на дубли и пустые AD", "spine control spine", "AD"),
    ("посчитать Architecture Significance Score", "spine control score", "маршрут"),
    ("прогнать гейт контрольной точки A4", "spine gate", "Гейт"),
    ("узнать, кого заденет изменение CMP-001", "spine model impact", "CMP"),
    ("проверить ссылочную целостность модели", "spine model validate", ""),
    ("прогнать контроль дрейфа модель-код", "spine model drift", ""),
    ("показать статус режима работы", "spine mode status", ""),
]

def family_D():
    tasks = []
    for q, cmd, expect in D_CASES:
        rc, out = run(cmd.split() + ([REPO] if cmd.split()[-1] not in ("status", "validate", "drift", "impact") else []))
        tasks.append({
            "id": "D-%02d" % (len(tasks) + 1), "family": "cli_pick",
            "prompt": "Какой командой %s? Верни одну команду." % q,
            "context": {"repo": REPO},
            "expected": {"command_prefix": cmd, "output_contains": expect},
            "checker": {"type": "run_and_compare", "command_prefix": cmd, "contains": expect},
        })
    return tasks


# ---------- E: радиус изменения ----------
def family_E(n=10):
    ids = []
    for f in sorted(os.listdir(os.path.join(REPO, "model"))):
        m = re.match(r"((?:CMP|SYS|INT)-[0-9]+)", f)
        if m and m.group(1) not in ids:
            ids.append(m.group(1))
    tasks = []
    for cid in ids:
        rc, out = run(["spine", "model", "impact", "--id", cid, "--json", REPO])
        if rc != 0:
            continue
        try:
            data = json.loads(out[out.index("{"):])
        except Exception:
            continue
        affected = [a["id"] for a in data.get("affected", []) if a.get("id") != cid]
        if not affected:
            continue
        tasks.append({
            "id": "E-%02d" % (len(tasks) + 1), "family": "impact",
            "prompt": "Кого заденет изменение %s? Перечисли затронутые сущности (id)." % cid,
            "context": {"entity": cid},
            "expected": {"affected": affected},
            "checker": {"type": "set_match", "field": "affected", "min_jaccard": 0.6},
        })
        if len(tasks) >= n:
            break
    return tasks


# ---------- F: значимость ----------
F_CASES = [
    ({"new_component": "true"}, "Fast"),
    ({"new_component": "true", "significant_nfr": "true"}, "Standard"),
    ({"security_boundary_change": "true"}, "Critical"),
    ({"irreversible_migration": "true"}, "Critical"),
    ({"criticality_or_exception": "true"}, "Critical"),
    ({"new_vendor": "true", "cross_domain_integration": "true", "significant_nfr": "true"}, "Standard"),
    ({}, "Fast"),
    ({"api_contract_change": "true", "data_contract_change": "true"}, "Standard"),
    ({"domain_ownership_change": "true", "new_datastore": "true"}, "Standard"),
    ({"security_boundary_change": "true", "irreversible_migration": "true"}, "Critical"),
]

def family_F():
    tasks = []
    for trig, route_expect in F_CASES:
        cmd = ["spine", "control", "score"]
        for k, v in trig.items():
            cmd += ["--trigger", "%s=%s" % (k, v)]
        rc, out = run(cmd)
        m = re.search(r"маршрут\s+(\w+)", out, re.I)
        route = m.group(1) if m else None
        if not route:
            continue
        tasks.append({
            "id": "F-%02d" % (len(tasks) + 1), "family": "significance",
            "prompt": "Оцени значимость и назови маршрут (Fast/Standard/Critical). Триггеры: %s." %
                      (", ".join("%s=%s" % kv for kv in trig.items()) or "нет"),
            "context": {"triggers": trig},
            "expected": {"route": route, "score": re.search(r"Score:\s*(\d+)", out).group(1) if "Score:" in out else None},
            "checker": {"type": "exact_field", "field": "route"},
        })
    return tasks


# ---------- G: где в коде ----------
G_SYMBOLS = []


def _collect_symbols(n=10):
    rc, out = run(["grep", "-rn", "--include=*.py", "-E", "^(class|def) ", "packages", "scripts", "serving"])
    seen = []
    for m in re.finditer(r"(?m)^([^:]+):(\d+):(?:class|def)\s+(\w+)", out):
        sym = m.group(3)
        if sym.startswith("_") or sym in seen:
            continue
        seen.append(sym)
        if len(seen) >= n:
            break
    return seen


def family_G(n=10):
    symbols = _collect_symbols(n)
    tasks = []
    for sym in symbols:
        rc, out = run(["grep", "-rn", "--include=*.py", "-E", "^(class|def) %s\\b" % sym, "packages", "scripts", "serving"])
        hits = re.findall(r"^([^:]+):(\d+):", out, re.M)
        if not hits:
            continue
        f, ln = hits[0][0], hits[0][1]
        tasks.append({
            "id": "G-%02d" % (len(tasks) + 1), "family": "code_locate",
            "prompt": "Где определён «%s»? Дай путь и строку." % sym,
            "context": {"repo": REPO},
            "expected": {"file": os.path.relpath(f, REPO), "line": int(ln)},
            "checker": {"type": "file_line", "tolerance_lines": 3},
        })
    return tasks


def _build_parser():
    ap = argparse.ArgumentParser(description="Генератор бенчмарка «АрхСпайн-задачи» (67 задач)")
    ap.add_argument("--patch-e", action="store_true",
                    help="пересобрать только expected.affected задач E-01..E-10 из полного spine model impact")
    ap.add_argument("--impact-source", choices=["snapshot", "cli"], default="snapshot",
                    help="источник полного affected для --patch-e (снимок evidence или живой CLI)")
    ap.add_argument("--snapshot", default=IMPACT_SNAPSHOT, help="путь снимка spine model impact")
    ap.add_argument("--bench-in", default=OUT, help="входной бенч для --patch-e")
    ap.add_argument("--out", default=OUT, help="выходной файл бенча")
    ap.add_argument("--capture-snapshot", action="store_true",
                    help="снять полный spine model impact для E-задач в --snapshot и выйти")
    ap.add_argument("--version", default=BENCH_VERSION, help="версия бенча в meta")
    return ap


if __name__ == "__main__":
    args = _build_parser().parse_args()
    if args.capture_snapshot:
        snap = capture_impact_snapshot(args.bench_in, args.snapshot)
        print("snapshot: %s entities=%d sha256=%s" % (args.snapshot, len(snap["entities"]), snap["sha256"]))
    elif args.patch_e:
        info = patch_e_bench(args.bench_in, args.out, impact_source=args.impact_source,
                             snapshot_path=args.snapshot, version=args.version)
        print("patched E tasks: %d; source=%s" % (info["repaired"], info["source"]))
        print(json.dumps({"old_counts": info["old_counts"], "new_counts": info["new_counts"],
                          "meta": info["meta"]}, ensure_ascii=False, indent=1))
    else:
        base = prepare_base()
        fam = {}
        for name, fn in (("A", lambda: family_A(base)), ("B", family_B), ("C", family_C),
                         ("D", family_D), ("E", family_E), ("F", family_F), ("G", family_G)):
            try:
                fam[name] = fn()
            except Exception as e:
                fam[name] = []
                print("семья %s не собралась: %s" % (name, e))
        tasks = [t for v in fam.values() for t in v]
        meta = {"n": len(tasks), "by_family": {k: len(v) for k, v in fam.items()},
                "version": args.version,
                "sha256": _tasks_sha256(tasks),
                "repo": REPO, "cutoff": "сессии J до 2026-12-05; мутации и вопросы порождены 2026-12-13"}
        _write_bench({"meta": meta, "tasks": tasks}, args.out)
        print(json.dumps(meta, ensure_ascii=False, indent=1))
