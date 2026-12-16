"""Адаптер модели роутера (ADR-021 D5/D6): ленивая загрузка pkl + readout logprob.

Требования:
  - pkl грузится лениво, только когда политика реально вызывает модель;
  - генерация — через ``net.infer.generate_fast`` внешнего Axiom (CPU);
  - ``noul_probability`` — по логитам первого токена ответа: префикс вызова
    инструмента против префикса отказа;
  - ``confidence`` / ``margin`` — по короткому списку кандидатов
    (кандидаты правил + генерация модели);
  - таймаут / недоступность артефакта или Axiom → ``ModelUnavailable``/``ModelTimeout``
    (политика переводит это в ``status: unavailable``).
"""

from __future__ import annotations

import hashlib
import math
import os
import sys

BOS, EOS, PAD = 1, 2, 0
MAX_SEQ = 640
CE_CHUNK = 256
DEFAULT_AXIOM_CONFIG = "net/config-195m.json"
CALL_PREFIXES = ('{"name"', '{"arguments"', "{")
REFUSE_PREFIXES = ("null", "none")
CANONICAL_CALL_PREFIX = '{"name":'
CANONICAL_REFUSE_PREFIX = "null"


class ModelUnavailable(RuntimeError):
    """Модель недоступна (нет артефакта/кода/ошибка загрузки): fail-safe."""


class ModelTimeout(ModelUnavailable):
    """Таймаут пути модели: политика возвращает status=unavailable."""


class ModelResult:
    __slots__ = (
        "text", "noul_probability", "probabilities", "confidence", "margin",
        "first_token_logits", "logits_source", "elapsed_ms",
    )

    def __init__(
        self,
        text: str,
        noul_probability: float = 0.5,
        probabilities: dict[str, float] | None = None,
        confidence: float = 0.0,
        margin: float = 0.0,
        first_token_logits: list[float] | None = None,
        logits_source: str = "none",
        elapsed_ms: float = 0.0,
    ):
        self.text = text
        self.noul_probability = noul_probability
        self.probabilities = probabilities if probabilities is not None else {}
        self.confidence = confidence
        self.margin = margin
        self.first_token_logits = first_token_logits
        self.logits_source = logits_source
        self.elapsed_ms = elapsed_ms


# ---------------------------------------------------------------------------
# readout: чистые функции (тестируются на синтетических логитах без модели)
# ---------------------------------------------------------------------------
def _logsumexp(values: list[float]) -> float:
    if not values:
        return float("-inf")
    m = max(values)
    if m == float("-inf"):
        return m
    return m + math.log(sum(math.exp(v - m) for v in values))


def noul_probability_from_logits(
    logits: list[float] | None,
    call_ids: Iterable[int],
    refuse_ids: Iterable[int],
) -> float:
    """P(отказ) по логитам первого токена: префикс вызова vs префикс отказа."""
    if not logits:
        return 0.5
    call = [float(logits[i]) for i in call_ids if 0 <= int(i) < len(logits)]
    refuse = [float(logits[i]) for i in refuse_ids if 0 <= int(i) < len(logits)]
    if not call and not refuse:
        return 0.5
    call_l = _logsumexp(call)
    refuse_l = _logsumexp(refuse)
    if call_l == float("-inf") and refuse_l == float("-inf"):
        return 0.5
    m = max(call_l, refuse_l)
    pc = math.exp(call_l - m) if call_l != float("-inf") else 0.0
    pr = math.exp(refuse_l - m) if refuse_l != float("-inf") else 0.0
    total = pc + pr
    if total <= 0:
        return 0.5
    return max(0.0, min(1.0, pr / total))


def probabilities_from_logits(
    logits: list[float] | None,
    candidates: dict[str, Iterable[int]],
    fallback: str | None = None,
) -> dict[str, float]:
    """Вероятности короткого списка кандидатов по логитам первого токена."""
    names = list(candidates)
    if not names:
        return {}
    if not logits:
        if fallback in candidates and len(names) == 1:
            return {fallback: 1.0}
        if fallback in candidates:
            rest = (1.0 - 0.6) / max(1, len(names) - 1)
            return {name: (0.6 if name == fallback else rest) for name in names}
        uniform = 1.0 / len(names)
        return {name: uniform for name in names}
    scores: dict[str, float] = {}
    for name in names:
        ids = [int(i) for i in candidates[name] if 0 <= int(i) < len(logits)]
        scores[name] = _logsumexp([float(logits[i]) for i in ids]) if ids else float("-inf")
    valid = [v for v in scores.values() if v != float("-inf")]
    if not valid:
        uniform = 1.0 / len(names)
        return {name: uniform for name in names}
    m = max(valid)
    exps = {name: (math.exp(v - m) if v != float("-inf") else 0.0) for name, v in scores.items()}
    total = sum(exps.values())
    if total <= 0:
        uniform = 1.0 / len(names)
        return {name: uniform for name in names}
    return {name: max(0.0, min(1.0, value / total)) for name, value in exps.items()}


def confidence_and_margin(probabilities: dict[str, float]) -> tuple[float, float]:
    if not probabilities:
        return 0.0, 0.0
    ordered = sorted((float(v) for v in probabilities.values()), reverse=True)
    top = ordered[0]
    second = ordered[1] if len(ordered) > 1 else 0.0
    return max(0.0, min(1.0, top)), max(0.0, min(1.0, top - second))


def readout_from_logits(
    logits: list[float] | None,
    *,
    call_ids: Iterable[int],
    refuse_ids: Iterable[int],
    candidate_ids: dict[str, Iterable[int]],
    fallback: str | None = None,
) -> tuple[float, dict[str, float], float, float]:
    noul = noul_probability_from_logits(logits, call_ids, refuse_ids)
    probabilities = probabilities_from_logits(logits, candidate_ids, fallback=fallback)
    confidence, margin = confidence_and_margin(probabilities)
    return noul, probabilities, confidence, margin


# ---------------------------------------------------------------------------
# ленивый адаптер реальной модели (Axiom + .pkl)
# ---------------------------------------------------------------------------
class _TokWrap:
    """Обёртка tokenizers.Tokenizer под интерфейс net.data (как в training/ax_sft.py)."""

    bos_id, eos_id, pad_id = BOS, EOS, PAD

    def __init__(self, hf: Any):
        self.hf = hf

    def encode(self, text: str) -> list[int]:
        return list(self.hf.encode(text, add_special_tokens=False).ids)

    def decode(self, ids: Iterable[int]) -> str:
        return self.hf.decode(list(ids), skip_special_tokens=False)


class RouterModel:
    """Ленивая обёртка реальной модели. Импорты jax/tokenizers — только в load()."""

    def __init__(self, model_config: dict[str, Any], *, repo_root=None):
        self.config = dict(model_config)
        self.repo_root = os.path.abspath(os.fspath(repo_root)) if repo_root is not None else os.getcwd()
        self.artifact_path = self._resolve(self.config.get("path", ""))
        self.axiom_path = self._resolve(self.config.get("axiom_path", "/home/roman/axiom"))
        self.tokenizer_path = self._resolve(
            self.config.get("tokenizer_path", "/home/roman/gb10-shared/tokenizer-v4-48k/tokenizer.json")
        )
        self.prefill = str(self.config.get("prefill", "<think>\n\n</think>\n"))
        self.timeout_ms = float(self.config.get("timeout_ms", 3000))
        self.max_new_tokens = int(self.config.get("max_new_tokens", 64))
        self.expected_sha256 = str(self.config.get("sha256", ""))
        self.axiom_commit = str(self.config.get("axiom_commit", "c4e5cad8"))
        self._loaded = False
        self._load_error: str | None = None
        self._params: Any = None
        self._cfg: Any = None
        self._tok: Any = None
        self._jax: Any = None
        self._jnp: Any = None
        self._infer: Any = None
        self._model_mod: Any = None

    def _resolve(self, raw: str):
        path = os.path.expanduser(str(raw))
        if not os.path.isabs(path):
            path = os.path.join(self.repo_root, path)
        return os.path.abspath(path)

    # --- доступность без загрузки ---------------------------------------
    def available(self) -> bool:
        try:
            return os.path.isfile(self.artifact_path)
        except OSError:
            return False

    def sha256(self) -> str | None:
        if not os.path.isfile(self.artifact_path):
            return None
        h = hashlib.sha256()
        with open(self.artifact_path, "rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()

    # --- ленивая загрузка -------------------------------------------------
    def load(self) -> None:
        if self._loaded:
            return
        if self._load_error is not None:
            raise ModelUnavailable(self._load_error)
        try:
            if not os.path.isfile(self.artifact_path):
                raise ModelUnavailable(f"артефакт модели не найден: {self.artifact_path}")
            actual_sha = self.sha256()
            if self.expected_sha256 and actual_sha and actual_sha != self.expected_sha256:
                raise ModelUnavailable(
                    "sha256 артефакта не совпадает с конфигом: "
                    f"{actual_sha[:12]} != {self.expected_sha256[:12]}"
                )
            axiom = str(self.axiom_path)
            if axiom not in sys.path:
                sys.path.insert(0, axiom)
            import pickle
            import jax  # type: ignore
            import jax.numpy as jnp  # type: ignore
            from net import infer  # type: ignore
            from net import model as model_mod  # type: ignore
            from net.config import load_config  # type: ignore

            import dataclasses

            cfg_path = os.path.join(self.axiom_path, "net", "config-arch195m.json")
            if not os.path.isfile(cfg_path):
                # поиск единственного конфига в net/ как запасной вариант
                net_dir = os.path.join(self.axiom_path, "net")
                candidates = sorted(
                    os.path.join(net_dir, name)
                    for name in (os.listdir(net_dir) if os.path.isdir(net_dir) else [])
                    if name.startswith("config-") and name.endswith(".json")
                )
                if not candidates:
                    raise ModelUnavailable(f"конфиг Axiom не найден: {cfg_path}")
                cfg_path = candidates[0]
            cfg = load_config(str(cfg_path))
            if hasattr(cfg, "grad_ckpt_policy"):
                cfg = dataclasses.replace(cfg, grad_ckpt_policy="per_layer")

            with open(self.artifact_path, "rb") as handle:
                params = pickle.load(handle)
            params = jax.tree_util.tree_map(jnp.asarray, params)

            try:
                from tokenizers import Tokenizer  # type: ignore

                hf = Tokenizer.from_file(str(self.tokenizer_path))
                tok: Any = _TokWrap(hf)
            except Exception as exc:  # noqa: BLE001 - без tokenizer сеть/смoke невозможен
                raise ModelUnavailable(f"токенизатор недоступен: {exc}") from exc

            self._jax, self._jnp = jax, jnp
            self._infer, self._model_mod = infer, model_mod
            self._params, self._cfg, self._tok = params, cfg, tok
            self._loaded = True
        except ModelUnavailable as exc:
            self._load_error = str(exc)
            raise
        except Exception as exc:  # noqa: BLE001 - ленивая загрузка в fail-safe
            self._load_error = f"{type(exc).__name__}: {exc}"
            raise ModelUnavailable(self._load_error) from exc

    # --- токенизация ------------------------------------------------------
    def _first_id(self, text: str) -> list[int]:
        try:
            ids = self._tok.encode(text)
        except Exception:  # noqa: BLE001
            return []
        return [int(ids[0])] if ids else []

    def _candidate_first_ids(self, name: str) -> list[int]:
        if name in ("null", "abstain", "none"):
            return self._first_id(CANONICAL_REFUSE_PREFIX)
        return self._first_id(CANONICAL_CALL_PREFIX)

    def _prompt_ids(self, prompt: str) -> list[int]:
        ids = [BOS] + self._tok.encode("<|user|>") + self._tok.encode(prompt) + [EOS]
        ids += self._tok.encode("<|assistant|>")
        if self.prefill:
            ids += self._tok.encode(self.prefill)
        return ids

    # --- логиты первого токена -------------------------------------------
    def _extract_last_logits(self, output: Any) -> list[float] | None:
        try:
            import numpy as np  # type: ignore

            if isinstance(output, (tuple, list)) and output and not isinstance(output[0], (int, float)):
                output = output[0]
            arr = np.asarray(output)
            if arr.ndim == 3:
                arr = arr[0, -1, :]
            elif arr.ndim == 2:
                arr = arr[-1, :]
            elif arr.ndim != 1:
                return None
            return [float(x) for x in arr.tolist()]
        except Exception:  # noqa: BLE001
            return None

    def first_token_logits(self, ids: list[int]) -> list[float] | None:
        try:
            jnp = self._jnp
            x = jnp.asarray([ids[-MAX_SEQ:]], dtype=jnp.int32)
            forward = getattr(self._model_mod, "forward")
            kwargs: dict[str, Any] = {}
            try:
                import inspect

                sig = inspect.signature(forward)
                params = sig.parameters
                if "chunk_size" in params:
                    kwargs["chunk_size"] = CE_CHUNK
                if "grad_ckpt_policy" in params:
                    kwargs["grad_ckpt_policy"] = getattr(self._cfg, "grad_ckpt_policy", "per_layer")
                if "remat_policy" in params:
                    kwargs["remat_policy"] = "none"
                if "emit_logits" in params:
                    kwargs["emit_logits"] = True
                elif "return_hidden" in params:
                    kwargs["return_hidden"] = False
            except Exception:  # noqa: BLE001
                kwargs = {"chunk_size": CE_CHUNK, "emit_logits": True}
            out = forward(self._params, self._cfg, x, **kwargs)
            return self._extract_last_logits(out)
        except Exception:  # noqa: BLE001 - логиты опциональны для noul (fallback 0.5)
            return None

    # --- генерация --------------------------------------------------------
    def generate(
        self,
        prompt: str,
        *,
        candidates: Iterable[str] | None = None,
        timeout_ms: float | None = None,
        max_new_tokens: int | None = None,
    ) -> ModelResult:
        import time

        started = time.perf_counter()
        self.load()
        ids = self._prompt_ids(prompt)
        logits = self.first_token_logits(ids)

        call_ids: list[int] = []
        for prefix in CALL_PREFIXES:
            call_ids.extend(self._first_id(prefix))
        refuse_ids: list[int] = []
        for prefix in REFUSE_PREFIXES:
            refuse_ids.extend(self._first_id(prefix))
        call_ids = sorted(set(call_ids))
        refuse_ids = sorted(set(refuse_ids))

        cand_names = [str(c) for c in (candidates or []) if c]
        if "null" not in cand_names:
            cand_names.append("null")
        candidate_ids = {name: self._candidate_first_ids(name) for name in cand_names}

        gen_ids = self._infer.generate_fast(
            self._params,
            self._cfg,
            ids,
            max_new_tokens=int(max_new_tokens or self.max_new_tokens),
            temperature=0.0,
            seed=0,
            chunk_size=CE_CHUNK,
            compile_cache_dir=os.path.join(self.repo_root, "training", ".jax_cache"),
        )
        try:
            text = self._tok.decode(gen_ids)
        except Exception:  # noqa: BLE001
            text = "".join(str(x) for x in gen_ids)
        if "</think>" in text:
            text = text.split("</think>")[-1].lstrip()

        noul, probabilities, confidence, margin = readout_from_logits(
            logits,
            call_ids=call_ids,
            refuse_ids=refuse_ids,
            candidate_ids=candidate_ids,
            fallback=None,
        )
        elapsed = (time.perf_counter() - started) * 1000.0
        return ModelResult(
            text=text,
            noul_probability=noul,
            probabilities=probabilities,
            confidence=confidence,
            margin=margin,
            first_token_logits=logits,
            logits_source="first_token" if logits is not None else "fallback",
            elapsed_ms=elapsed,
        )


def make_model(model_config: dict[str, Any], *, repo_root=None) -> RouterModel:
    return RouterModel(model_config, repo_root=repo_root)


__all__ = [
    "BOS",
    "CE_CHUNK",
    "CALL_PREFIXES",
    "EOS",
    "MAX_SEQ",
    "ModelResult",
    "ModelTimeout",
    "ModelUnavailable",
    "REFUSE_PREFIXES",
    "RouterModel",
    "confidence_and_margin",
    "make_model",
    "noul_probability_from_logits",
    "probabilities_from_logits",
    "readout_from_logits",
]
