#!/usr/bin/env python3
"""Расхождения грамматики 0.8.31 (бинарь, факт tools/list) vs 0.8.10 (ветка release/0.8.10-pocket-r4, исходники).

Асимметрия источников честно фиксируется: 0.8.31 — исполненный бинарь (tools/list),
0.8.10 — только исходники (бинаря на хосте нет). Ничего не пишет в репозиторий ArchSpine.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARCHSPINE = Path("/home/roman/archspine")
BRANCH = "release/0.8.10-pocket-r4"
TAG = "v0.8.31"


def git(*args: str) -> str:
    r = subprocess.run(["git", "-C", str(ARCHSPINE), *args], capture_output=True, text=True, timeout=120)
    return r.stdout if r.returncode == 0 else ""


def names_from_rs(src: str) -> set[str]:
    """Имена инструментов из Rust-каталога: литералы name / "name" в json!-массивах."""
    out = set()
    for m in re.finditer(r'(?:name\s*:|\"name\"\s*:)\s*"([a-z][a-z0-9_]+)"', src):
        out.add(m.group(1))
    return out


def main() -> int:
    live = json.load(open(HERE / "harness" / "grammar-mcp-0.8.31.json"))
    live_tools = {t["name"]: t for t in live["tools"]}

    # --- 0.8.10: где каталог инструментов в исходниках ветки
    # Каталог 0.8.10: src/mcp_server/protocol.rs, только тело fn tool_specs() (до следующей fn / #[cfg(test)])
    cat_src = git("show", f"{BRANCH}:src/mcp_server/protocol.rs")
    catalog_file = "src/mcp_server/protocol.rs::tool_specs"
    i = cat_src.find("fn tool_specs()")
    j = re.search(r"\n(?:#\[cfg\(test\)\]|(?:pub )?fn [a-z_]+\()", cat_src[i + 14:])
    region = cat_src[i:i + 14 + (j.start() if j else len(cat_src))]
    old_names = set(re.findall(r'"name"\s*:\s*"([a-z][a-z0-9_]+)"', region))
    catalog_files_scanned = 1
    src_hits = {catalog_file: region}
    # CLI: факт только для 0.8.31 (исполнен --help); для 0.8.10 — «не проверено» (бинаря нет)
    new_cli = set(json.load(open(HERE / "harness" / "cli-subcommands.json")))
    old_cli: set[str] = set()

    # --- Контракты R4/R9: парсер pocket-ветки против role-sft-v1.schema.json
    schema = json.load(open(Path("/home/roman/axiom/docs/specs/role-sft-v1.schema.json")))["$defs"]
    r4 = schema["r4_findings"]["items"]["properties"]
    r9 = schema["r9_contract"]["properties"]
    r4_rs = git("show", f"{BRANCH}:src/pocket_r4.rs")
    r5_rs = git("show", f"{BRANCH}:src/pocket_r5.rs")
    contracts = {
        "schema_file": "/home/roman/axiom/docs/specs/role-sft-v1.schema.json",
        "r4_schema": {"quote_minLength": r4["quote"].get("minLength"), "ru_comment_maxLength": r4["ru_comment"].get("maxLength"),
                      "severity_enum": r4["severity"].get("enum"), "finding_id_pattern": r4["finding_id"].get("pattern")},
        "r9_schema": {"status_enum": r9["status"].get("enum")},
        "pocket_parser_facts": {
            "quote_min_in_src": sorted({int(x) for x in re.findall(r'quote[^\n]{0,80}?(\d{2})', r4_rs + r5_rs)})[:8],
            "mentions_severity_error": "error" in r4_rs, "mentions_status_blocked": "blocked" in (r4_rs + r5_rs),
            "has_json_schema_validation": ("jsonschema" in r4_rs.lower()) or ("schema" in r5_rs.lower()),
            "r4_rs_lines": r4_rs.count("\n"), "r5_rs_lines": r5_rs.count("\n"),
        },
    }

    # --- Аргументы общих инструментов
    old_src_all = "\n".join(src_hits.values())
    arg_diff = []
    for n in sorted(set(live_tools) & old_names):
        props_live = set((live_tools[n].get("inputSchema") or {}).get("properties", {}))
        req_live = set((live_tools[n].get("inputSchema") or {}).get("required", []))
        m = re.search(r'"name"\s*:\s*"' + re.escape(n) + r'"(.{0,2500}?)(?="name"\s*:\s*"|\]\s*\))', old_src_all, flags=re.S)
        if not m:
            continue
        body = m.group(1)
        props_old = set(re.findall(r'"([a-z_]+)"\s*:\s*\{', body.split('"required"')[0]))
        reqm = re.search(r'"required"\s*:\s*\[([^\]]*)\]', body)
        req_old = set(re.findall(r'"([a-z_]+)"', reqm.group(1))) if reqm else set()
        if props_old - {"items", "properties"} == set() or props_live == props_old - {"items", "properties"}:
            continue
        props_old = props_old - {"items", "properties"}
        if (props_live, req_live) != (props_old, req_old):
            arg_diff.append({"tool": n, "only_props_0.8.31": sorted(props_live - props_old),
                             "only_props_0.8.10": sorted(props_old - props_live),
                             "required_0.8.31": sorted(req_live), "required_0.8.10": sorted(req_old)})

    r2_closed = ["fitness_check", "model_query", "mode_status", "spine_lint", "adr_registry", "significance_score",
                 "tool_search", "recover", "read_file", "grep"]
    r2_status = {n: {"in_0.8.31_mcp": n in live_tools, "in_0.8.10_src": n in old_names} for n in r2_closed}

    diff = {
        "sources": {"new": f"{TAG}: бинар spine {live['spine_version']}, sha256={live['spine_sha256']}, MCP tools/list (исполнено)",
                    "old": f"{BRANCH}: только исходники {ARCHSPINE}, файлов с inputSchema={catalog_files_scanned}, каталог={catalog_file} (бинарь на хосте отсутствует; регекс-оценка)"},
        "mcp_tools": {"count_0.8.31": len(live_tools), "count_0.8.10_src": len(old_names),
                      "only_0.8.10": sorted(old_names - set(live_tools)), "only_0.8.31": sorted(set(live_tools) - old_names),
                      "args_changed": arg_diff},
        "cli": {"count_0.8.31": len(new_cli), "count_0.8.10": "не проверено (бинаря 0.8.10 на хосте нет; в 0.8.31 нет подкоманды lint — spine_lint только MCP-инструмент)"},
        "r2_closed_set_status": r2_status,
        "contracts_r4_r9": contracts,
        "caveats": [
            "0.8.10 не исполнялся: имена инструментов извлечены регексом из тела fn tool_specs() в src/mcp_server/protocol.rs ветки; плагинные инструменты ветки не учтены.",
            "read_file/grep — инструменты агентного рантайма, не бинаря spine: в MCP tools/list их нет (ошибка -32602 «неизвестный инструмент»).",
            "Плагинные инструменты (ru-architecture и др.) входят в tools/list 0.8.31; в исходниках ветки их нет — попадают в only_0.8.31.",
        ],
    }
    (HERE / "harness" / "grammar-diff-0.8.31-vs-0.8.10.json").write_text(json.dumps(diff, ensure_ascii=False, indent=1))
    m = diff["mcp_tools"]
    print("0.8.10 tool_specs names:", m["count_0.8.10_src"], "| only_0.8.10:", m["only_0.8.10"])
    print("only_0.8.31 (%d):" % len(m["only_0.8.31"]), " ".join(m["only_0.8.31"]))
    print("args_changed:", [(x["tool"], x["only_props_0.8.31"], x["only_props_0.8.10"], x["required_0.8.31"], x["required_0.8.10"]) for x in m["args_changed"]])
    print("r2:", {k: v for k, v in diff["r2_closed_set_status"].items()})
    return 0


if __name__ == "__main__":
    sys.exit(main())
