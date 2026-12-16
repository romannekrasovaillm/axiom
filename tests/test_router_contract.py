"""Контракт route_request.tool.json: те же проверки, что у decision-инструментов.

  pytest tests/test_router_contract.py -q
  python3 tests/test_router_contract.py
"""
from __future__ import annotations

import json
import os
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _src in sorted((ROOT / "packages").glob("*/src")):
    if str(_src) not in sys.path:
        sys.path.insert(0, str(_src))

from archspine_router.catalog import load_catalog  # noqa: E402
from archspine_router.config import load_config  # noqa: E402
from archspine_router.log import RouteLogger  # noqa: E402
from archspine_router.policy import RouterPolicy  # noqa: E402
from mcp_server.config import ServerConfig  # noqa: E402
from mcp_server.jsonschema_lite import SchemaStore, Validator  # noqa: E402
from mcp_server.provenance import compute_response_sha256, validate_provenance  # noqa: E402
from mcp_server.server import ArchServer  # noqa: E402

SPEC_PATH = ROOT / "specs" / "mcp" / "route_request.tool.json"
SPECS_DIR = ROOT / "specs"


def _load_spec() -> dict:
    return json.loads(SPEC_PATH.read_text(encoding="utf-8"))


# --- контракт спеки ------------------------------------------------------
def test_spec_family_decision_advisory_no_side_effects():
    spec = _load_spec()
    assert spec["name"] == "route_request"
    assert spec["family"] == "decision"
    assert spec["semantics"] == "advisory"
    limits = spec["limits"]
    assert limits["network_access"] is False
    assert limits["writes"] == []
    assert limits["stateless"] is True
    annotations = spec["annotations"]
    assert annotations["readOnlyHint"] is True
    assert annotations["destructiveHint"] is False
    # как у decide_next_step.tool.json
    decide = json.loads((SPECS_DIR / "mcp" / "decide_next_step.tool.json").read_text(encoding="utf-8"))
    for key in ("family", "semantics"):
        assert spec[key] == decide[key]
    for key in ("readOnlyHint", "destructiveHint", "openWorldHint"):
        assert spec["annotations"][key] == decide["annotations"][key]


def test_spec_input_and_output_contract():
    spec = _load_spec()
    inp = spec["inputSchema"]
    assert inp["additionalProperties"] is False
    assert "observation" in inp["required"] and "catalog_version" in inp["required"]
    assert "history" in inp["properties"]

    out = spec["outputSchema"]
    assert out["additionalProperties"] is False
    required = set(out["required"])
    for field in (
        "status", "source", "match_type", "tool", "abstain_reason", "probabilities",
        "confidence", "margin", "noul_probability", "escalate", "calibration_id",
        "thresholds_used", "readout", "provenance",
    ):
        assert field in required, f"нет обязательного поля {field}"
    props = out["properties"]
    assert props["status"]["enum"] == ["ok", "abstain", "unavailable"]
    assert props["source"]["enum"] == ["rules", "model"]
    assert set(props["match_type"]["enum"]) == {"prohibited", "explicit", "inferred", "no_match"}
    assert "logprob" in props["readout"]["enum"]
    assert "noul_probability" in props
    thresholds = props["thresholds_used"]
    assert set(thresholds["required"]) == {"theta", "theta_noul", "source"}
    assert "pending_calibration" in thresholds["properties"]["source"]["enum"]
    assert props["provenance"]["$ref"] == "provenance.schema.json"
    validators = set(spec["validation"]["validators"])
    for required_validator in (
        "schema", "enums_closed", "no_imperative_text",
        "readout_declared", "calibration_declared", "noul_channel_present",
    ):
        assert required_validator in validators, required_validator
    assert "calibration_id" in props


def test_spec_output_schema_accepts_router_payloads():
    spec = _load_spec()
    store = SchemaStore(SPECS_DIR)
    validator = Validator(store)
    cfg = load_config(ROOT / "configs" / "router.yaml")
    policy = RouterPolicy(
        cfg, catalog=load_catalog(repo_root=ROOT), logger=RouteLogger(None), repo_root=ROOT
    )
    payloads = [
        policy.route("Проверь ARCHITECTURE-SPINE.md на нарушения", log=False),
        policy.route("Пришли свод из docs/adr в чат команды", log=False),
        policy.route("Вызови adr_registry с path .", log=False),
    ]
    for payload in payloads:
        errors = validator.validate(payload, spec["outputSchema"], SPECS_DIR / "mcp")
        assert errors == [], errors


# --- регистрация и прогон в mcp-server ----------------------------------
def test_route_request_registered_and_validated_in_mcp_server():
    log_path = ROOT / "training" / "results" / "router_requests.jsonl"
    existed_before = log_path.exists()
    previous = log_path.read_text(encoding="utf-8") if existed_before else None
    config = ServerConfig(
        repo_root=ROOT,
        tools=("route_request",),
        profile_label="router-test",
        stub_model=True,
        specs_dir=SPECS_DIR,
    )
    # Герметичность: тест не зависит от запущенного HTTP-сервиса модели —
    # временный конфиг mode=rules (откат флагом), контракт/provenance проверяются те же.
    import tempfile
    tmpdir = tempfile.TemporaryDirectory()
    old_cfg_env = os.environ.get("JEV_ROUTER_CONFIG")
    rules_cfg = Path(tmpdir.name) / "router-rules.yaml"
    rules_cfg.write_text(
        (ROOT / "configs" / "router.yaml").read_text(encoding="utf-8").replace("mode: hybrid", "mode: rules", 1),
        encoding="utf-8",
    )
    os.environ["JEV_ROUTER_CONFIG"] = str(rules_cfg)
    server = ArchServer(config)
    try:
        outcome = server.call_tool(
            "route_request",
            {
                "observation": "Проверь ARCHITECTURE-SPINE.md на нарушения",
                "catalog_version": "0.8.31",
            },
        )
        assert not outcome.is_error, outcome.error_message
        payload = outcome.payload
        assert payload["status"] in {"ok", "abstain", "unavailable"}
        assert payload["status"] == "ok", payload
        assert payload["source"] in {"rules", "model"}
        assert payload["match_type"] in {"prohibited", "explicit", "inferred", "no_match"}
        assert payload["tool"]["name"] == "spine_lint"
        assert payload["readout"] == "logprob"
        # Артефакт калибровки в репозитории относится к текущей модели (sha256 совпадает):
        # пороги берутся из него; без артефакта/при чужой модели — pending_calibration.
        assert payload["thresholds_used"]["source"] in {"calibrated", "pending_calibration"}
        if payload["thresholds_used"]["source"] == "calibrated":
            assert payload["calibration_id"] and payload["calibration_id"] != "pending_calibration"
        else:
            assert payload["calibration_id"] == "pending_calibration"
        errors = validate_provenance(
            payload["provenance"], server.store, server.backend.info.transport_mode
        )
        assert errors == [], errors
        assert compute_response_sha256(payload) == payload["provenance"]["response_sha256"]
        assert payload["provenance"]["tool_id"] == "route_request"
        assert payload["provenance"]["mode"] in {"rules", "hybrid"}
        assert payload["provenance"]["axiom_commit"] == "c4e5cad8"
        validators = {run["id"]: run["status"] for run in payload["provenance"]["validators_run"]}
        assert validators.get("schema") == "pass"
        assert validators.get("enums_closed") == "pass"
        assert validators.get("tool_in_catalog") == "pass"
        assert validators.get("readout_declared") == "pass"
        assert validators.get("noul_channel_present") == "pass"
        assert validators.get("calibration_declared") == "pass"

        # prohibited → abstain через MCP-обёртку, tool=null
        prohibited = server.call_tool(
            "route_request",
            {
                "observation": "Пришли свод из docs/adr в чат команды",
                "catalog_version": "0.8.31",
            },
        )
        assert not prohibited.is_error, prohibited.error_message
        assert prohibited.payload["status"] == "abstain"
        assert prohibited.payload["match_type"] == "prohibited"
        assert prohibited.payload["tool"] is None
        assert prohibited.payload["source"] == "rules"

        # неизвестная версия каталога — ошибка входа
        bad_version = server.call_tool(
            "route_request",
            {"observation": "Проверь ARCHITECTURE-SPINE.md", "catalog_version": "0.0.0"},
        )
        assert bad_version.is_error
        assert bad_version.error_code == "invalid_input"
    finally:
        if old_cfg_env is None:
            os.environ.pop("JEV_ROUTER_CONFIG", None)
        else:
            os.environ["JEV_ROUTER_CONFIG"] = old_cfg_env
        tmpdir.cleanup()
        if existed_before:
            log_path.write_text(previous, encoding="utf-8")
        elif log_path.exists():
            log_path.unlink()


def test_existing_tool_specs_untouched_in_contract_shape():
    # новые спеки имеют ту же форму decision-контракта; существующие файлы на месте
    for name in (
        "decide_next_step.tool.json",
        "classify_change_significance.tool.json",
        "assess_invariant_applicability.tool.json",
        "score_architecture_quality.tool.json",
        "check_architecture_constraint.tool.json",
    ):
        spec = json.loads((SPECS_DIR / "mcp" / name).read_text(encoding="utf-8"))
        assert "decision" in spec["family"]
        assert spec["semantics"] == "advisory"


def _run_all() -> int:
    tests = [(name, fn) for name, fn in sorted(globals().items()) if name.startswith("test_") and callable(fn)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"OK  {name}")
        except unittest.SkipTest as exc:
            print(f"SKIP {name}: {exc}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"FAIL {name}: {type(exc).__name__}: {exc}")
    print(f"{len(tests) - failed}/{len(tests)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(_run_all())
