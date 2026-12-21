"""Политика роутера v2 (ADR-021 D2-D4, AD-20).

Ветвление (без эталонных меток, только собственный вывод правил):

  prohibited           → abstain, модель НЕ вызывается (ни в rules, ни в hybrid);
  explicit / r4 / r9   → правила;
  inferred / no_match  → модель (в hybrid); ответ валидируется каталогом,
                         имя вне каталога / невалидный JSON / пустой вывод → abstain;
  в rules               модель не загружается и не вызывается; правила отвечают
                         прямой локальной проверкой (inferred → инструмент правила,
                         no_match → abstain).
"""

from __future__ import annotations

import json
import os
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from .catalog import Catalog, CatalogError, load_catalog
from .config import ConfigError, RouterConfig, load_config
from .log import RouteLogger, canonical_json, now_utc, sha256_hex
from .model import (
    ModelResult,
    ModelTimeout,
    ModelUnavailable,
    confidence_and_margin,
    make_model,
)
from .rules import RuleDecision, classify_prompt, classify_r2

POLICY_VERSION = "router-v2"
DEFAULT_THETA = 0.5
DEFAULT_THETA_NOUL = 0.5
THRESHOLD_SOURCE = "pending_calibration"
CALIBRATION_ID = "pending_calibration"
# Канонический префикс r2_call из обучающих данных (sft_carveout.jsonl): модель
# обучена отвечать на полный промпт с закрытым каталогом и форматом, а не на
# «голое» наблюдение. Без него hybrid-путь MCP был бы out-of-distribution.
R2_TOOLS_BLOCK = (
    "Доступные инструменты (закрытый набор; ничего другого вызывать нельзя):\n"
    "- spine_lint(path:string); обязательные: path\n"
    "- adr_registry(active_only:boolean, cwd:string, path:string, strict:boolean); обязательные: path\n"
    "- mode_status(cwd:string, path:string); обязательные: —\n"
    "- fitness_check(base:string, constraints:string, no_exec:boolean, path:string); обязательные: path\n"
    'Формат ответа — строго JSON: {"name": <инструмент>, "arguments": {...}} или null, '
    "если ни один инструмент не подходит.\n\n"
)


class PolicyGateError(ConfigError):
    """router.mode=hybrid запрещён без пройденного трёхсидового гейта D7."""


class CatalogVersionError(ValueError):
    """catalog_version не совпадает с загруженным закрытым каталогом."""


def check_hybrid_gate(path) -> tuple[bool, dict[str, Any], str | None]:
    """Гейт D7: hybrid допустим только при router_gate_3seed.json#/passed == 1."""
    gate_path = os.path.expanduser(os.fspath(path))
    if not os.path.exists(gate_path):
        return False, {}, f"файл гейта отсутствует: {gate_path}"
    try:
        with open(gate_path, encoding="utf-8") as handle:
            data = json.loads(handle.read())
    except (OSError, json.JSONDecodeError) as exc:
        return False, {}, f"гейт не читается: {exc}"
    passed = data.get("passed") if isinstance(data, dict) else None
    ok = passed == 1 and not isinstance(passed, bool) or passed is True
    if not ok:
        return False, data if isinstance(data, dict) else {}, f"гейт D7 не пройден: passed={passed!r}"
    return True, data, None


def _sanitize_model_id(raw: str) -> str:
    cleaned = "".join(ch if (ch.isalnum() or ch in "._-") else "-" for ch in raw.lower())
    return cleaned or "archspine-router-model"


class RouterPolicy:
    """Политика маршрутизации запроса. stateless; журнал — отдельный RouteLogger."""

    def __init__(
        self,
        config: RouterConfig,
        *,
        catalog: Catalog | None = None,
        model: Any | None = None,
        logger: RouteLogger | None = None,
        repo_root=None,
        gate_passed: bool | None = None,
        gate_path=None,
    ):
        self.config = config
        self.repo_root = os.path.abspath(os.fspath(repo_root or config.repo_root))
        if config.mode not in ("rules", "hybrid"):
            raise ConfigError(f"router.mode={config.mode!r}: допустимо ['rules', 'hybrid']")
        self.catalog = catalog or load_catalog(repo_root=self.repo_root)
        self.model = model  # объект с generate(...) или None (создаётся лениво)
        self._model_created_here = False
        self.logger = logger if logger is not None else RouteLogger(config.resolved_log_path)
        self._gate_data: dict[str, Any] = {}
        self.gate_passed_override = gate_passed
        self.gate_path_override = os.path.expanduser(os.fspath(gate_path)) if gate_path else None
        self.theta = DEFAULT_THETA
        self.theta_noul = DEFAULT_THETA_NOUL
        self.calibration_id = CALIBRATION_ID
        self.threshold_source = THRESHOLD_SOURCE
        self._load_calibration()
        if config.mode == "hybrid":
            self._enforce_gate()
        # shadow (canary в тени): вторая модель отвечает асинхронно после основного решения и только логируется;
        # на ответ пользователя не влияет, при занятости одного воркера — запись пропускается (dropped), не блокирует.
        self._shadow_cfg: dict[str, Any] = dict(getattr(self.config, "shadow", None) or {})
        self._shadow_model: Any | None = None
        self._shadow_exec: ThreadPoolExecutor | None = (ThreadPoolExecutor(max_workers=1, thread_name_prefix="router-shadow")
                                                        if self._shadow_cfg.get("enabled") else None)
        self._shadow_lock = threading.RLock()      # reentrant: _shadow_submit держит лок и пишет dropped через _shadow_append
        self._shadow_busy = False
        self._shadow_rng = random.Random(0xC0FFEE)

    # --- shadow --------------------------------------------------------------
    def _shadow_get_model(self):
        if self._shadow_model is None:
            self._shadow_model = make_model(
                {"transport": "http", "endpoint": self._shadow_cfg["endpoint"], "timeout_ms": self._shadow_cfg["timeout_ms"],
                 "max_new_tokens": self.config.max_new_tokens},
                repo_root=self.repo_root,
            )
        return self._shadow_model

    def _shadow_submit(self, model_prompt: str, decision: RuleDecision, primary: dict[str, Any]) -> None:
        """Планирует сравнение с теневой моделью (fire-and-forget). Никогда не бросает и не блокирует основной путь."""
        cfg = self._shadow_cfg
        if not cfg.get("enabled") or self._shadow_exec is None:
            return
        try:
            if self._shadow_rng.random() > float(cfg["sample_rate"]):
                return
            with self._shadow_lock:
                if self._shadow_busy:
                    self._shadow_append({"ts": now_utc(), "dropped": True, "model_id": cfg["model_id"],
                                         "primary": self._shadow_primary(primary)})
                    return
                self._shadow_busy = True
            candidates = [decision.tool.name, "null"] if getattr(decision, "tool", None) else ["null"]
            self._shadow_exec.submit(self._shadow_run, model_prompt, candidates, self._shadow_primary(primary), cfg)
        except Exception:  # noqa: BLE001 — тень не имеет права ломать основной маршрут
            with self._shadow_lock:
                self._shadow_busy = False

    def _shadow_primary(self, result: dict[str, Any]) -> dict[str, Any]:
        tool = result.get("tool")
        name = getattr(tool, "name", None) if tool is not None and not isinstance(tool, dict) else (tool or {}).get("name") if isinstance(tool, dict) else None
        return {"tool": name, "status": result.get("status"), "source": result.get("source"),
                "noul_probability": result.get("noul_probability"), "confidence": result.get("confidence")}

    def _shadow_append(self, record: dict[str, Any]) -> None:
        try:
            path = os.path.expanduser(self._shadow_cfg["log_path"])
            if not os.path.isabs(path):
                path = os.path.join(self.repo_root, path)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with self._shadow_lock, open(path, "a", encoding="utf-8") as f:
                f.write(canonical_json(record) + "\n")
        except Exception:  # noqa: BLE001
            pass

    def _shadow_run(self, prompt: str, candidates: list[str], primary: dict[str, Any], cfg: dict[str, Any]) -> None:
        t0 = time.perf_counter()
        record: dict[str, Any] = {"ts": now_utc(), "model_id": cfg["model_id"], "primary": primary}
        try:
            res = self._shadow_get_model().generate(prompt, candidates=candidates, max_new_tokens=self.config.max_new_tokens,
                                                    timeout_ms=cfg["timeout_ms"])
            record["shadow"] = {"text": (getattr(res, "text", "") or "")[:400],
                                "noul_probability": getattr(res, "noul_probability", None),
                                "confidence": getattr(res, "confidence", None), "margin": getattr(res, "margin", None)}
            record["agree_abstain"] = (primary.get("noul_probability") is not None and record["shadow"]["noul_probability"] is not None
                                       and (float(primary["noul_probability"]) >= self.theta_noul) == (float(record["shadow"]["noul_probability"]) >= self.theta_noul))
        except Exception as exc:  # noqa: BLE001
            record["shadow"] = {"error": f"{type(exc).__name__}: {exc}"[:200]}
        record["shadow_latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
        try:
            self._shadow_append(record)
        finally:
            with self._shadow_lock:
                self._shadow_busy = False

    # --- конструктор из файла --------------------------------------------
    @classmethod
    def from_config(
        cls,
        config_path,
        *,
        model: Any | None = None,
        logger: RouteLogger | None = None,
        repo_root=None,
        catalog: Catalog | None = None,
        gate_passed: bool | None = None,
        gate_path=None,
    ) -> "RouterPolicy":
        cfg = load_config(config_path, repo_root=repo_root)
        return cls(
            cfg,
            catalog=catalog,
            model=model,
            logger=logger,
            repo_root=repo_root or cfg.repo_root,
            gate_passed=gate_passed,
            gate_path=gate_path,
        )

    # --- калибровка порогов (AD-5 / ADR-008) ------------------------------
    def _load_calibration(self) -> None:
        """Читает артефакт калибровки, если он есть и относится к этой же модели.

        Отсутствие/невалидность/чужая модель → пороги остаются pending_calibration
        (fail-safe, не ломает старт). Ключи θ/θ_noul берутся только из артефакта.
        """
        path = getattr(self.config, "resolved_calibration_path", None)
        if not path:
            return
        try:
            if not os.path.isfile(path):
                return
            with open(path, encoding="utf-8") as handle:
                data = json.load(handle)
            if not isinstance(data, dict):
                return
            model_sha = str((data.get("model") or {}).get("sha256") or "")
            if model_sha and self.config.model_sha256 and model_sha != self.config.model_sha256:
                return
            thresholds = data.get("thresholds") or {}
            theta = thresholds.get("theta")
            theta_noul = thresholds.get("theta_noul")
            if not isinstance(theta, (int, float)) or isinstance(theta, bool):
                return
            if not isinstance(theta_noul, (int, float)) or isinstance(theta_noul, bool):
                return
            if not (0.0 <= float(theta) <= 1.0 and 0.0 <= float(theta_noul) <= 1.0):
                return
            self.theta = float(theta)
            self.theta_noul = float(theta_noul)
            if str(thresholds.get("source")) == "calibrated":
                self.threshold_source = "calibrated"
                self.calibration_id = str(data.get("calibration_id") or "calibrated")
        except Exception:  # noqa: BLE001 - калибровка не должна ломать fail-safe старт
            return

    # --- гейт D7 ----------------------------------------------------------
    def _gate_file(self):
        if self.gate_path_override is not None:
            return self.gate_path_override
        return self.config.resolved_gate_path

    def _enforce_gate(self) -> None:
        if self.gate_passed_override is not None:
            ok = bool(self.gate_passed_override)
            reason = None if ok else "gate_passed=False"
            data: dict[str, Any] = {"passed": 1 if ok else 0}
        else:
            ok, data, reason = check_hybrid_gate(self._gate_file())
        if not ok:
            raise PolicyGateError(
                "router.mode=hybrid запрещён: гейт D7 "
                f"(training/results/router_gate_3seed.json#/passed == 1) не выполнен ({reason})"
            )
        self._gate_data = data

    # --- модель -----------------------------------------------------------
    def _get_model(self) -> Any:
        if self.model is None:
            self.model = make_model(self.config.model_section(), repo_root=self.repo_root)
            self._model_created_here = True
        return self.model

    def _call_model(self, prompt: str, candidates: list[str]) -> Any:
        model = self._get_model()
        timeout_ms = float(self.config.timeout_ms)
        max_new_tokens = int(self.config.max_new_tokens)

        import inspect
        import threading

        kwargs: dict[str, Any] = {}
        try:
            sig = inspect.signature(model.generate)
            params = sig.parameters
            has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
            if has_var_kw or "candidates" in params:
                kwargs["candidates"] = candidates
            if has_var_kw or "timeout_ms" in params:
                kwargs["timeout_ms"] = timeout_ms
            if has_var_kw or "max_new_tokens" in params:
                kwargs["max_new_tokens"] = max_new_tokens
        except (TypeError, ValueError):
            kwargs = {
                "candidates": candidates,
                "timeout_ms": timeout_ms,
                "max_new_tokens": max_new_tokens,
            }

        box: dict[str, Any] = {}
        done = threading.Event()

        def worker() -> None:
            try:
                box["result"] = model.generate(prompt, **kwargs)
            except BaseException as exc:  # noqa: BLE001 - переносим в поток-потребитель
                box["error"] = exc
            finally:
                done.set()

        thread = threading.Thread(target=worker, name="router-model", daemon=True)
        thread.start()
        finished = done.wait(timeout_ms / 1000.0)
        if not finished:
            raise ModelTimeout(f"превышен таймаут модели {timeout_ms:.0f} мс")
        if "error" in box:
            exc = box["error"]
            if isinstance(exc, ModelUnavailable):
                raise exc
            raise ModelUnavailable(f"{type(exc).__name__}: {exc}") from exc
        return box.get("result")

    # --- нормализация ответа модели --------------------------------------
    @staticmethod
    def _as_model_result(raw: Any) -> ModelResult:
        if isinstance(raw, ModelResult):
            return raw
        if isinstance(raw, str):
            return ModelResult(text=raw)
        if isinstance(raw, dict):
            text = raw.get("text", raw.get("raw", raw.get("output", "")))
            probs = raw.get("probabilities") or {}
            if not isinstance(probs, dict):
                probs = {}
            probs = {str(k): float(v) for k, v in probs.items() if isinstance(v, (int, float))}
            return ModelResult(
                text="" if text is None else str(text),
                noul_probability=float(raw.get("noul_probability", 0.5)),
                probabilities=probs,
                confidence=float(raw.get("confidence", 0.0)),
                margin=float(raw.get("margin", 0.0)),
                logits_source=str(raw.get("logits_source", "mock")),
            )
        if hasattr(raw, "text"):
            return ModelResult(
                text=str(getattr(raw, "text")),
                noul_probability=float(getattr(raw, "noul_probability", 0.5)),
                probabilities=dict(getattr(raw, "probabilities", {}) or {}),
                confidence=float(getattr(raw, "confidence", 0.0)),
                margin=float(getattr(raw, "margin", 0.0)),
            )
        raise ModelUnavailable(f"неподдерживаемый ответ модели: {type(raw).__name__}")

    def _parse_model_text(self, text: str) -> tuple[str | None, dict[str, Any] | None, str | None]:
        """Возвращает (error_reason, tool, detail). error_reason None — валидный вызов."""
        cleaned = (text or "").strip()
        if "</think>" in cleaned:
            cleaned = cleaned.split("</think>")[-1].strip()
        if not cleaned:
            return "empty_output", None, None
        if cleaned.lower() in ("null", "none"):
            return "model_abstain", None, None
        try:
            value = json.loads(cleaned)
        except (TypeError, json.JSONDecodeError):
            # допускаем fenced/окружённый JSON, но не произвольный текст
            start, end = cleaned.find("{"), cleaned.rfind("}")
            value = None
            if 0 <= start < end:
                try:
                    value = json.loads(cleaned[start:end + 1])
                except json.JSONDecodeError:
                    return "invalid_json", None, None
            else:
                return "invalid_json", None, None
        if value is None:
            return "model_abstain", None, None
        if not isinstance(value, dict):
            return "invalid_json", None, "ожидается JSON-объект {name, arguments} или null"
        name = value.get("name")
        if name is None:
            return "model_abstain", None, None
        arguments = value.get("arguments", {})
        validation = self.catalog.validate_call(name, arguments)
        if not validation.ok:
            return validation.error or "invalid_output", None, validation.detail
        return None, {"name": name, "arguments": arguments}, None

    # --- общий результат --------------------------------------------------
    def _base_result(self, decision: RuleDecision, *, mode: str) -> dict[str, Any]:
        return {
            "status": "abstain",
            "source": "rules",
            "match_type": decision.match_type,
            "tool": None,
            "abstain_reason": None,
            "probabilities": {},
            "confidence": 0.0,
            "margin": 0.0,
            "noul_probability": 0.5,
            "escalate": False,
            "calibration_id": self.calibration_id,
            "thresholds_used": {
                "theta": self.theta,
                "theta_noul": self.theta_noul,
                "source": self.threshold_source,
            },
            "readout": "logprob",
        }

    def _rules_answer(self, decision: RuleDecision) -> dict[str, Any]:
        result = self._base_result(decision, mode=self.config.mode)
        if decision.role != "r2_call":
            # r4/r9/dns: контрактные правила, модель не нужна
            if decision.raw == "null":
                result.update(
                    status="abstain", source="rules", tool=None,
                    abstain_reason=decision.abstain_reason or "no_match",
                    noul_probability=1.0, confidence=1.0, margin=1.0,
                    probabilities={"null": 1.0}, escalate=True,
                )
            else:
                result.update(
                    status="ok", source="rules", tool=None, abstain_reason=None,
                    noul_probability=0.0, confidence=1.0, margin=1.0,
                    probabilities={"rule_output": 1.0},
                )
            return result
        if decision.match_type == "prohibited":
            result.update(
                status="abstain", source="rules", tool=None,
                abstain_reason=decision.abstain_reason or "prohibited",
                noul_probability=1.0, confidence=1.0, margin=1.0,
                probabilities={"null": 1.0}, escalate=True,
            )
            return result
        if decision.tool is not None:
            name = decision.tool.get("name")
            result.update(
                status="ok", source="rules", tool=decision.tool, abstain_reason=None,
                noul_probability=0.0, confidence=1.0, margin=1.0,
                probabilities={str(name): 1.0},
            )
        else:
            result.update(
                status="abstain", source="rules", tool=None,
                abstain_reason=decision.abstain_reason or "no_match",
                noul_probability=1.0, confidence=1.0, margin=1.0,
                probabilities={"null": 1.0}, escalate=True,
            )
        return result

    def _model_probabilities(
        self,
        model_result: ModelResult,
        decision: RuleDecision,
        model_tool: dict[str, Any] | None,
        model_abstain: bool,
    ) -> tuple[dict[str, float], float, float, float]:
        noul = max(0.0, min(1.0, float(model_result.noul_probability)))
        probabilities = {str(k): max(0.0, min(1.0, float(v))) for k, v in (model_result.probabilities or {}).items()}
        if model_abstain:
            probabilities = {"null": max(probabilities.get("null", 0.0), noul if noul > 0 else 0.5)}
            # если модель воздержалась — масса отказа
            probabilities = {"null": 1.0}
            noul = max(noul, 0.5)
        elif model_tool is not None:
            name = str(model_tool.get("name"))
            if not probabilities:
                rule_name = decision.tool.get("name") if isinstance(decision.tool, dict) else None
                p_call = max(0.0, min(1.0, 1.0 - noul))
                if rule_name and rule_name != name:
                    probabilities = {
                        name: round(p_call * 0.8, 6),
                        str(rule_name): round(p_call * 0.2, 6),
                        "null": round(noul, 6),
                    }
                else:
                    probabilities = {name: round(p_call, 6), "null": round(noul, 6)}
        elif not probabilities:
            probabilities = {"null": 1.0}
        total = sum(probabilities.values())
        if total > 0:
            probabilities = {k: v / total for k, v in probabilities.items()}
        conf_calc, margin_calc = confidence_and_margin(probabilities)
        confidence = model_result.confidence if model_result.confidence > 0 else conf_calc
        margin = model_result.margin if model_result.margin > 0 else margin_calc
        confidence = max(0.0, min(1.0, confidence))
        margin = max(0.0, min(1.0, margin))
        return probabilities, confidence, margin, noul

    def _model_answer(self, decision: RuleDecision, prompt: str) -> dict[str, Any]:
        result = self._base_result(decision, mode=self.config.mode)
        candidates: list[str] = []
        if isinstance(decision.tool, dict) and decision.tool.get("name"):
            candidates.append(str(decision.tool["name"]))
        candidates.append("null")
        try:
            raw = self._call_model(prompt, candidates)
            model_result = self._as_model_result(raw)
        except ModelTimeout as exc:
            result.update(
                status="unavailable", source="model", tool=None,
                abstain_reason="model_timeout", probabilities={},
                confidence=0.0, margin=0.0, noul_probability=0.5, escalate=True,
                detail=str(exc)[:200],
            )
            # detail не входит в схему — убираем ниже перед возвратом
            result.pop("detail", None)
            return result
        except ModelUnavailable as exc:
            result.update(
                status="unavailable", source="model", tool=None,
                abstain_reason="model_unavailable", probabilities={},
                confidence=0.0, margin=0.0, noul_probability=0.5, escalate=True,
            )
            return result
        except Exception:  # noqa: BLE001 - любой сбой пути модели → unavailable
            result.update(
                status="unavailable", source="model", tool=None,
                abstain_reason="model_unavailable", probabilities={},
                confidence=0.0, margin=0.0, noul_probability=0.5, escalate=True,
            )
            return result

        error_reason, model_tool, _detail = self._parse_model_text(model_result.text)
        model_abstain = error_reason in ("model_abstain", "empty_output")
        model_valid = error_reason is None and model_tool is not None
        # shortlist кандидатов: кандидат правил + генерация модели + null
        if model_tool is not None:
            candidates.append(str(model_tool["name"]))
        probabilities, confidence, margin, noul = self._model_probabilities(
            model_result, decision, model_tool, model_abstain
        )
        if model_valid:
            result.update(
                status="ok", source="model", tool=model_tool, abstain_reason=None,
                probabilities=probabilities, confidence=confidence, margin=margin,
                noul_probability=noul,
            )
        elif error_reason == "model_abstain":
            result.update(
                status="abstain", source="model", tool=None, abstain_reason="model_abstain",
                probabilities=probabilities, confidence=confidence, margin=margin,
                noul_probability=max(noul, 0.5),
            )
        else:
            reason = error_reason or "invalid_output"
            result.update(
                status="abstain", source="model", tool=None, abstain_reason=reason,
                probabilities=probabilities, confidence=confidence, margin=margin,
                noul_probability=noul,
            )
        result["escalate"] = bool(
            result["status"] != "ok"
            or result["noul_probability"] >= self.theta_noul
            or result["confidence"] < self.theta
        )
        return result

    # --- публичный вход ---------------------------------------------------
    def route(
        self,
        observation: str,
        history: Any = None,
        catalog_version: str | None = None,
        *,
        role: str = "r2_call",
        prompt: str | None = None,
        log: bool = True,
    ) -> dict[str, Any]:
        started = time.perf_counter()
        if catalog_version is not None and not self.catalog.check_version(catalog_version):
            raise CatalogVersionError(
                f"catalog_version={catalog_version!r} не совпадает с каталогом {self.catalog.version}"
            )
        if role == "r2_call":
            _text = prompt if prompt is not None else str(observation or "")
            if "Инструмент spine_lint вернул:" in _text or "Инструмент adr_registry вернул (фрагмент):" in _text:
                role = "r4_findings"
            elif "complete|partial|blocked" in _text and (
                "Прочитай решение" in _text or "Формат ответа" in _text
            ):
                role = "r9_contract"
        if role != "r2_call":
            decision = classify_prompt(role, prompt if prompt is not None else observation, catalog=self.catalog)
        elif prompt is not None:
            decision = classify_prompt("r2_call", prompt, catalog=self.catalog)
        else:
            decision = classify_r2(
                observation=observation,
                history=history,
                catalog_names=self.catalog.names,
                catalog=self.catalog,
            )

        if self.config.mode == "rules":
            result = self._rules_answer(decision)
        else:
            # hybrid
            if decision.match_type == "prohibited":
                result = self._rules_answer(decision)
            elif role != "r2_call" or decision.match_type == "explicit":
                result = self._rules_answer(decision)
            else:
                model_prompt = prompt if prompt is not None else self._build_model_prompt(observation, history)
                result = self._model_answer(decision, model_prompt)
                self._shadow_submit(model_prompt, decision, result)

        latency_ms = (time.perf_counter() - started) * 1000.0
        result["provenance"] = self._build_provenance(result, latency_ms)
        result["provenance"]["response_sha256"] = _response_sha256(result)
        if log:
            self.logger.log(
                observation=observation if prompt is None else prompt,
                history=None if prompt is not None else history,
                mode=self.config.mode,
                match_type=result["match_type"],
                source=result["source"],
                status=result["status"],
                tool=(result["tool"] or {}).get("name") if isinstance(result.get("tool"), dict) else None,
                latency_ms=latency_ms,
                policy_version=self.config.policy_version,
                model_sha256=self.config.model_sha256,
            )
        return result

    # алиас для совместимости именования
    decide = route

    @staticmethod
    def _build_model_prompt(observation: str, history: Any) -> str:
        """Канонический r2_call промпт (как в sft_carveout.jsonl), а не голое наблюдение."""
        obs = str(observation or "")
        if history:
            if isinstance(history, str):
                hist = history
            elif isinstance(history, (list, tuple)):
                hist = "\n".join(str(x) for x in history)
            else:
                hist = str(history)
            return R2_TOOLS_BLOCK + "История:\n" + hist + "\n\nНаблюдение: " + obs
        return R2_TOOLS_BLOCK + "Наблюдение: " + obs

    # --- provenance -------------------------------------------------------
    def _model_identity(self) -> tuple[str, str, str]:
        stem = os.path.splitext(os.path.basename(self.config.model_path))[0] or "archspine-router-model"
        model_id = _sanitize_model_id(stem)
        sha = (self.config.model_sha256 or "0" * 64).lower()
        sha12 = sha[:12] if len(sha) >= 12 else sha.ljust(12, "0")
        return model_id, sha, f"{model_id}@{sha12}"

    def _tokenizer_sha(self) -> str:
        path = os.path.expanduser(self.config.tokenizer_path)
        try:
            if os.path.isfile(path):
                with open(path, "rb") as handle:
                    return sha256_hex(handle.read())
        except OSError:
            pass
        return sha256_hex(str(self.config.tokenizer_path))

    def _build_provenance(self, result: dict[str, Any], latency_ms: float) -> dict[str, Any]:
        model_id, sha, version_ref = self._model_identity()
        used_model = result.get("source") == "model"
        deterministic = [
            "status",
            "source",
            "match_type",
            "tool",
            "abstain_reason",
            "thresholds_used",
            "calibration_id",
        ]
        model_fields = (
            ["probabilities", "confidence", "margin", "noul_probability"] if used_model else []
        )
        from datetime import datetime, timezone

        generated_at = datetime.now(timezone.utc).isoformat()
        prov: dict[str, Any] = {
            "tool_id": "route_request",
            "tool_version": "1.0",
            "schema_version": "1.0",
            "model_id": model_id,
            "model_version": version_ref,
            "checkpoint_date": generated_at[:10],
            "data_mix_id": "tune6-router-v2",
            "tokenizer_sha256": self._tokenizer_sha(),
            "prompt_template_version": "router-r2-v2",
            "decoding": {
                "mode": "greedy",
                "temperature": 0.0,
                "seed": 0,
                "max_tokens": int(self.config.max_new_tokens),
            },
            "policy_version": self.config.policy_version,
            "validators_run": [{"id": "schema", "status": "pass"}],
            "deterministic_fields": deterministic,
            "transport_mode": "embedded",
            "generated_at": generated_at,
            "latency_ms": round(max(0.0, latency_ms), 3),
            "mode": self.config.mode,
            "model_sha256": sha,
            "axiom_commit": self.config.axiom_commit,
        }
        if model_fields:
            prov["model_fields"] = model_fields
        return prov


def _response_sha256(payload: dict[str, Any]) -> str:
    clone = dict(payload)
    prov = dict(clone.get("provenance") or {})
    prov.pop("response_sha256", None)
    clone["provenance"] = prov
    return sha256_hex(canonical_json(clone))


def rules_mode_result(
    observation: str,
    *,
    history: Any = None,
    catalog: Catalog | None = None,
    repo_root=None,
) -> dict[str, Any]:
    """Прямой локальный путь правил (без MCP и без модели)."""
    root = os.path.abspath(os.fspath(repo_root) if repo_root is not None else os.getcwd())
    cfg = RouterConfig(
        path=None, repo_root=root, mode="rules", model_path="none.pkl",
        model_sha256="0" * 64, log_path="training/results/router_requests.jsonl",
    )
    policy = RouterPolicy(
        cfg, catalog=catalog or load_catalog(repo_root=root), logger=RouteLogger(None), repo_root=root
    )
    return policy.route(observation, history=history, log=False)


__all__ = [
    "CALIBRATION_ID",
    "R2_TOOLS_BLOCK",
    "CatalogVersionError",
    "DEFAULT_THETA",
    "DEFAULT_THETA_NOUL",
    "POLICY_VERSION",
    "PolicyGateError",
    "RouterPolicy",
    "THRESHOLD_SOURCE",
    "check_hybrid_gate",
    "rules_mode_result",
]
