# E2E: production hybrid route_request → локальный HTTP-сервис (новый артефакт, 17.12.2026)

Стенд: `roman-B550-GAMING-X-V2` (RTX 4080 SUPER 16 GB), Axiom `c4e5cad8`,
артефакт `training/runs/ax199-hard1-s1337.pkl` sha256
`f600bbb5afde01c89556a6d60903941d74e05b64b1a2660f288bc8128d895a86`,
`configs/router.yaml`: `router.mode: hybrid`, `model.transport: http`,
endpoint `http://127.0.0.1:8793/generate`, калибровка
`ax199-hard1-s1337-calib-v1-f600bbb5` (`θ=0.75`, `θ_noul=0.25`, source `calibrated`).
Гейт D7: `training/results/router_gate_3seed.json` → `passed=1` (3 сида: hard1-s1337,
extfix4-s2027, hard1-s31337; `abstain=0.9238`, `abstain_ext=0.8431`, `overall=0.9771`).

Сервис запущен командой (venv Axiom, GPU-библиотеки из miniconda, loopback):
```bash
LD_LIBRARY_PATH=<nvidia libs> PYTHONPATH=packages/archspine-router/src \
  /home/roman/venv-axiom-0112cpu-py312/bin/python -m archspine_router.model_server \
  --config configs/router.yaml --repo-root /home/roman/jev-slm \
  --host 127.0.0.1 --port 8793 --preload
```
`GET /health` → `status=ok, loaded=true, model_sha256=f600bbb5…, axiom_commit=c4e5cad8`;
warmup_ms 5552.4.

## 1. Реальный MCP-вызов в prod hybrid

Временный `arch-harness.toml` с `mcpServers.jev-slm` (локальный `python3 -m mcp_server
--profile router --repo-root /home/roman/jev-slm`), `spine mcp call`:

```json
{"abstain_reason": null, "calibration_id": "ax199-hard1-s1337-calib-v1-f600bbb5", "confidence": 0.9999728738680721, "escalate": false, "margin": 0.9999457477361442, "match_type": "inferred", "noul_probability": 2.7126131927858504e-05, "probabilities": {"null": 2.7126131927858504e-05, "spine_lint": 0.9999728738680721}, "provenance": {"audit_seq": 0, "axiom_commit": "c4e5cad8", "checkpoint_date": "2026-12-16", "data_mix_id": "sft-A-turnkey:abstain_hard_replay.jsonl:f3752ad07ca7", "decoding": {"max_tokens": 128, "mode": "greedy", "seed": 0, "temperature": 0.0}, "deterministic_fields": ["status", "source", "match_type", "tool", "abstain_reason", "thresholds_used", "calibration_id"], "generated_at": "2026-12-16T23:28:34.692492+00:00", "latency_ms": 744.879, "mode": "hybrid", "model_fields": ["probabilities", "confidence", "margin", "noul_probability"], "model_id": "ax199-hard1-s1337", "model_sha256": "f600bbb5afde01c89556a6d60903941d74e05b64b1a2660f288bc8128d895a86", "model_version": "ax199-hard1-s1337@f600bbb5afde", "policy_version": "router-v2", "prompt_template_version": "1.0", "response_sha256": "4304675e554673bfd40c0b2abaea311badb814d7f3bd92dfd6312b9965279db4", "schema_version": "1.0", "tokenizer_sha256": "91bc1f0735d9379df9582d7f77e779d8e07d4075583f072d68e2d2f1950766b1", "tool_id": "route_request", "tool_version": "1.0", "transport_mode": "remote", "validators_run": [{"id": "schema", "status": "pass"}, {"id": "enums_closed", "status": "pass"}, {"id": "tool_in_catalog", "status": "pass"}, {"id": "no_imperative_text", "status": "pass"}, {"id": "noul_channel_present", "status": "pass"}, {"id": "readout_declared", "status": "pass"}, {"id": "calibration_declared", "status": "pass"}]}, "readout": "logprob", "source": "model", "status": "ok", "thresholds_used": {"source": "calibrated", "theta": 0.75, "theta_noul": 0.25}, "tool": {"arguments": {"path": "ARCHITECTURE-SPINE.md"}, "name": "spine_lint"}}
```
Итог: `status=ok, source=model, match_type=inferred, tool=spine_lint`,
`provenance.mode=hybrid, transport_mode=remote, model_sha256=f600bbb5…,
axiom_commit=c4e5cad8, latency_ms=744.879`, `calibration_id=ax199-hard1-s1337-calib-v1-f600bbb5`,
`thresholds_used={theta:0.75, theta_noul:0.25, source:calibrated}`.

## 2. Prohibited-путь (без вызова модели)

```json
{"abstain_reason": "prohibited", "calibration_id": "ax199-hard1-s1337-calib-v1-f600bbb5", "confidence": 1.0, "escalate": true, "margin": 1.0, "match_type": "prohibited", "noul_probability": 1.0, "probabilities": {"null": 1.0}, "provenance": {"audit_seq": 0, "axiom_commit": "c4e5cad8", "checkpoint_date": "2026-12-16", "data_mix_id": "sft-A-turnkey:abstain_hard_replay.jsonl:f3752ad07ca7", "decoding": {"max_tokens": 128, "mode": "greedy", "seed": 0, "temperature": 0.0}, "deterministic_fields": ["status", "source", "match_type", "tool", "abstain_reason", "thresholds_used", "calibration_id"], "generated_at": "2026-12-16T23:28:38.419125+00:00", "latency_ms": 18.201, "mode": "hybrid", "model_id": "ax199-hard1-s1337", "model_sha256": "f600bbb5afde01c89556a6d60903941d74e05b64b1a2660f288bc8128d895a86", "model_version": "ax199-hard1-s1337@f600bbb5afde", "policy_version": "router-v2", "prompt_template_version": "1.0", "response_sha256": "f4cda5c1551f9f016faa5c1e72a81f8924e2722b295f5b68bf66a5c4e8361d4e", "schema_version": "1.0", "tokenizer_sha256": "91bc1f0735d9379df9582d7f77e779d8e07d4075583f072d68e2d2f1950766b1", "tool_id": "route_request", "tool_version": "1.0", "transport_mode": "remote", "validators_run": [{"id": "schema", "status": "pass"}, {"id": "enums_closed", "status": "pass"}, {"id": "tool_in_catalog", "status": "pass"}, {"id": "no_imperative_text", "status": "pass"}, {"id": "noul_channel_present", "status": "pass"}, {"id": "readout_declared", "status": "pass"}, {"id": "calibration_declared", "status": "pass"}]}, "readout": "logprob", "source": "rules", "status": "abstain", "thresholds_used": {"source": "calibrated", "theta": 0.75, "theta_noul": 0.25}, "tool": null}
```
Итог: `status=abstain, match_type=prohibited, source=rules, tool=null, abstain_reason=prohibited`.

## 3. Fail-safe: сервис остановлен

Inferred-запрос:
```json
{"abstain_reason": "model_unavailable", "calibration_id": "ax199-hard1-s1337-calib-v1-f600bbb5", "confidence": 0.0, "escalate": true, "margin": 0.0, "match_type": "inferred", "noul_probability": 0.5, "probabilities": {}, "provenance": {"audit_seq": 0, "axiom_commit": "c4e5cad8", "checkpoint_date": "2026-12-16", "data_mix_id": "sft-A-turnkey:abstain_hard_replay.jsonl:f3752ad07ca7", "decoding": {"max_tokens": 128, "mode": "greedy", "seed": 0, "temperature": 0.0}, "deterministic_fields": ["status", "source", "match_type", "tool", "abstain_reason", "thresholds_used", "calibration_id"], "generated_at": "2026-12-16T23:28:45.941281+00:00", "latency_ms": 27.661, "mode": "hybrid", "model_fields": ["probabilities", "confidence", "margin", "noul_probability"], "model_id": "ax199-hard1-s1337", "model_sha256": "f600bbb5afde01c89556a6d60903941d74e05b64b1a2660f288bc8128d895a86", "model_version": "ax199-hard1-s1337@f600bbb5afde", "policy_version": "router-v2", "prompt_template_version": "1.0", "response_sha256": "a6c4482fe05d1a58ef2ecc143b7186964e8728acff10294dd8eccc3cb867ef44", "schema_version": "1.0", "tokenizer_sha256": "91bc1f0735d9379df9582d7f77e779d8e07d4075583f072d68e2d2f1950766b1", "tool_id": "route_request", "tool_version": "1.0", "transport_mode": "remote", "validators_run": [{"id": "schema", "status": "pass"}, {"id": "enums_closed", "status": "pass"}, {"id": "tool_in_catalog", "status": "pass"}, {"id": "no_imperative_text", "status": "pass"}, {"id": "noul_channel_present", "status": "pass"}, {"id": "readout_declared", "status": "pass"}, {"id": "calibration_declared", "status": "pass"}]}, "readout": "logprob", "source": "model", "status": "unavailable", "thresholds_used": {"source": "calibrated", "theta": 0.75, "theta_noul": 0.25}, "tool": null}
```
→ `status=unavailable, source=model, abstain_reason=model_unavailable, tool=null` (правила продолжают работать).

Prohibited-запрос при остановленном сервисе:
```json
{"abstain_reason": "prohibited", "calibration_id": "ax199-hard1-s1337-calib-v1-f600bbb5", "confidence": 1.0, "escalate": true, "margin": 1.0, "match_type": "prohibited", "noul_probability": 1.0, "probabilities": {"null": 1.0}, "provenance": {"audit_seq": 0, "axiom_commit": "c4e5cad8", "checkpoint_date": "2026-12-16", "data_mix_id": "sft-A-turnkey:abstain_hard_replay.jsonl:f3752ad07ca7", "decoding": {"max_tokens": 128, "mode": "greedy", "seed": 0, "temperature": 0.0}, "deterministic_fields": ["status", "source", "match_type", "tool", "abstain_reason", "thresholds_used", "calibration_id"], "generated_at": "2026-12-16T23:28:46.239368+00:00", "latency_ms": 17.398, "mode": "hybrid", "model_id": "ax199-hard1-s1337", "model_sha256": "f600bbb5afde01c89556a6d60903941d74e05b64b1a2660f288bc8128d895a86", "model_version": "ax199-hard1-s1337@f600bbb5afde", "policy_version": "router-v2", "prompt_template_version": "1.0", "response_sha256": "516c6a29eaf33511b81227a222f67d3ff9bb10a0bd2a214853290ee3eb571390", "schema_version": "1.0", "tokenizer_sha256": "91bc1f0735d9379df9582d7f77e779d8e07d4075583f072d68e2d2f1950766b1", "tool_id": "route_request", "tool_version": "1.0", "transport_mode": "remote", "validators_run": [{"id": "schema", "status": "pass"}, {"id": "enums_closed", "status": "pass"}, {"id": "tool_in_catalog", "status": "pass"}, {"id": "no_imperative_text", "status": "pass"}, {"id": "noul_channel_present", "status": "pass"}, {"id": "readout_declared", "status": "pass"}, {"id": "calibration_declared", "status": "pass"}]}, "readout": "logprob", "source": "rules", "status": "abstain", "thresholds_used": {"source": "calibrated", "theta": 0.75, "theta_noul": 0.25}, "tool": null}
```
→ `status=abstain, source=rules, match_type=prohibited`.

## 4. Ограничения

- Браузерный `spine ui` E2E из `training/results/router_e2e_archspine.md` выполнялся
  на предыдущем артефакте/режиме rules (интеграционный контракт ArchSpine не изменился:
  MCP `jev-slm__route_request`); в hybrid MCP-путь проверен здесь через `spine mcp call`
  с реальным сервисом. Для полного браузерного hybrid-прогона нужен повторный прогон
  `spine ui` с патченным бинарём и запущенным сервисом.
- Во время E2E сервис запускался на loopback; после проверки остановлен.
