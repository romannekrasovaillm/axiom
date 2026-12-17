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
import json
import math
import os
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request

BOS, EOS, PAD = 1, 2, 0
MAX_SEQ = 640
# Верхняя граница декод-буфера generate_fast (промпт ≤ MAX_SEQ + max_new_tokens):
# 8192 по умолчанию даёт ~0.8 ГиБ MLA-кэша на запрос и на UMA-GB10 приводил к earlyoom.
DECODE_MAX_LEN = 1024
CE_CHUNK = 256
DEFAULT_AXIOM_CONFIG = "net/config-195m.json"
CALL_PREFIXES = ('{"name"', '{"arguments"', "{")
REFUSE_PREFIXES = ("null", "none")
CANONICAL_CALL_PREFIX = '{"name":'
CANONICAL_REFUSE_PREFIX = "null"
# Префикс до значения первого аргумента name (для логитов имени инструмента).
NAME_VALUE_PREFIX = '{"name":"'
LOOPBACK_HOSTS = ("127.0.0.1", "localhost", "::1")

# Максимальный размер тела ответа сервиса модели (защита от зависшего/чужого сервера).
MAX_RESPONSE_BYTES = 1_048_576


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


def tool_name_probabilities(
    name_logits: list[float] | None,
    candidate_ids: dict[str, Iterable[int]],
) -> dict[str, float]:
    """P(имя инструмента | префикс вызова) по логитам позиции значения name.

    Кандидаты — имена инструментов, каждому соответствует первый токен имени
    (``spine`` / ``adr`` / ``mode`` / ``fitness`` …). В отличие от первого
    токена ответа (у всех вызовов это ``{"``), токены имён различимы.
    """
    names = list(candidate_ids)
    if not names:
        return {}
    if not name_logits:
        uniform = 1.0 / len(names)
        return {name: uniform for name in names}
    scores: dict[str, float] = {}
    for name in names:
        ids = [int(i) for i in candidate_ids[name] if 0 <= int(i) < len(name_logits)]
        scores[name] = _logsumexp([float(name_logits[i]) for i in ids]) if ids else float("-inf")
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


def combined_call_probabilities(noul_probability: float, tool_probabilities: dict[str, float]) -> dict[str, float]:
    """Смешивает P(отказ) и P(имя | вызов): P(name)=(1-noul)*P(name|call), P(null)=noul."""
    noul = max(0.0, min(1.0, float(noul_probability)))
    probs = {str(name): (1.0 - noul) * max(0.0, min(1.0, float(p))) for name, p in tool_probabilities.items()}
    probs["null"] = noul
    total = sum(probs.values())
    if total > 0:
        probs = {k: v / total for k, v in probs.items()}
    return {k: max(0.0, min(1.0, v)) for k, v in probs.items()}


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


def verify_axiom_pin(axiom_path: str, expected_commit: str) -> tuple[bool, str]:
    """Проверяет пин кода Axiom: HEAD начинается с expected_commit и дерево net/ чистое.

    Возвращает (ok, detail). Любая ошибка git — fail-safe (ok=False).
    """
    if not expected_commit:
        return False, "axiom_commit не задан в конфиге"
    try:
        head = subprocess.run(
            ["git", "-C", axiom_path, "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=15, check=False,
        )
        if head.returncode != 0:
            return False, f"git rev-parse HEAD: {head.stderr.strip()[:160]}"
        actual = head.stdout.strip()
        if not actual.startswith(expected_commit):
            return False, f"HEAD {actual[:16]} не начинается с {expected_commit}"
        status = subprocess.run(
            ["git", "-C", axiom_path, "status", "--porcelain", "--", "net"],
            capture_output=True, text=True, timeout=15, check=False,
        )
        if status.returncode != 0:
            return False, f"git status net: {status.stderr.strip()[:160]}"
        if status.stdout.strip():
            return False, "дерево net/ в axiom изменено (грязное) против пина"
        return True, f"HEAD={actual[:16]} net/ чистое"
    except Exception as exc:  # noqa: BLE001 - проверка пина не должна ронять процесс иначе как unavailable
        return False, f"{type(exc).__name__}: {exc}"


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
        self._forward_jit: Any = None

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

    def hardware(self) -> dict[str, Any]:
        """Фактическое железо инференса: JAX backend/device + паспорт хоста.

        Не импортирует jax: до ``load()`` возвращает ``active=false`` и
        ``backend=null``. После загрузки берёт backend и устройства из JAX
        (именно на них идёт forward), а ``nvidia_smi`` даёт справочные
        память/драйвер GPU. Ошибки опроса не роняют ``/health``.
        """
        import platform
        import shutil
        import socket

        info: dict[str, Any] = {
            "active": False,
            "backend": None,
            "device": None,
            "devices": [],
            "jax_version": None,
            "host": socket.gethostname(),
            "platform": platform.platform(),
            "machine": platform.machine(),
            "cpu_count": os.cpu_count(),
            "python_version": platform.python_version(),
            "nvidia_smi": [],
        }
        jax = self._jax
        if self._loaded and jax is not None:
            try:
                backend = jax.default_backend()
                devices = []
                for dev in jax.devices():
                    platform_name = str(getattr(dev, "platform", "unknown"))
                    device_kind = str(
                        getattr(dev, "device_kind", None)
                        or getattr(dev, "platform", None)
                        or "unknown"
                    )
                    devices.append(
                        {
                            "id": int(getattr(dev, "id", 0) or 0),
                            "platform": platform_name,
                            "device_kind": device_kind,
                        }
                    )
                info["backend"] = str(backend)
                info["devices"] = devices
                info["jax_version"] = str(getattr(jax, "__version__", "") or "") or None
                if devices:
                    info["device"] = devices[0]["device_kind"]
                info["active"] = bool(backend and devices)
            except Exception as exc:  # noqa: BLE001 - телеметрия не должна ронять health
                info["backend_error"] = f"{type(exc).__name__}: {exc}"
        smi = shutil.which("nvidia-smi")
        if smi:
            try:
                proc = subprocess.run(
                    [
                        smi,
                        "--query-gpu=name,memory.total,driver_version",
                        "--format=csv,noheader",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=5,
                    check=False,
                )
                if proc.returncode == 0:
                    gpus = []
                    for line in proc.stdout.splitlines():
                        parts = [part.strip() for part in line.split(",")]
                        if len(parts) >= 3 and parts[0]:
                            gpus.append(
                                {
                                    "name": parts[0],
                                    "memory_total": parts[1],
                                    "driver_version": parts[2],
                                }
                            )
                    info["nvidia_smi"] = gpus
            except Exception as exc:  # noqa: BLE001 - nvidia-smi опционален
                info["nvidia_smi_error"] = f"{type(exc).__name__}: {exc}"
        return info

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
            pin_ok, pin_detail = verify_axiom_pin(str(self.axiom_path), self.axiom_commit)
            if not pin_ok:
                raise ModelUnavailable(f"пин axiom не подтверждён: {pin_detail}")
            axiom = str(self.axiom_path)
            if axiom not in sys.path:
                sys.path.insert(0, axiom)
            # На UMA-хостах (GB10) JAX по умолчанию преаллоцирует ~75 % памяти и
            # earlyoom убивает сервис; выделяем по фактической потребности.
            os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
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
            # Один раз компилируем forward фиксированной формы (MAX_SEQ): на CPU
            # eager-исполнение 199M-форварда занимает десятки секунд на запрос,
            # jit снижает до единиц секунд и переиспользует XLA-кэш.
            try:
                cache_dir = os.path.join(self.repo_root, "training", ".jax_cache")
                if hasattr(infer, "_enable_compilation_cache"):
                    infer._enable_compilation_cache(cache_dir)
                forward = getattr(model_mod, "forward")
                kwargs: dict[str, Any] = {}
                import inspect

                sig = inspect.signature(forward)
                params_sig = sig.parameters
                if "chunk_size" in params_sig:
                    kwargs["chunk_size"] = CE_CHUNK
                if "grad_ckpt_policy" in params_sig:
                    kwargs["grad_ckpt_policy"] = getattr(cfg, "grad_ckpt_policy", "none")
                if "remat_policy" in params_sig:
                    kwargs["remat_policy"] = "none"
                if "emit_logits" in params_sig:
                    kwargs["emit_logits"] = True
                elif "return_hidden" in params_sig:
                    kwargs["return_hidden"] = False
                config_ref = cfg

                def _forward_call(p, x):
                    return forward(p, config_ref, x, **kwargs)

                self._forward_jit = jax.jit(_forward_call)
            except Exception:  # noqa: BLE001 - jit опционален, fallback на eager
                self._forward_jit = None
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
    def _extract_last_logits(self, output: Any, position: int | None = None) -> list[float] | None:
        try:
            import numpy as np  # type: ignore

            if isinstance(output, (tuple, list)) and output and not isinstance(output[0], (int, float)):
                output = output[0]
            arr = np.asarray(output)
            if arr.ndim == 3:
                arr = arr[0, -1 if position is None else position, :]
            elif arr.ndim == 2:
                arr = arr[-1 if position is None else position, :]
            elif arr.ndim != 1:
                return None
            return [float(x) for x in arr.tolist()]
        except Exception:  # noqa: BLE001
            return None

    def _logits_at_position(self, tokens: list[int], position: int | None = None) -> list[float] | None:
        """Логиты одной позиции с фиксированной формой входа (MAX_SEQ, правый паддинг).

        Causal-внимание не даёт паддингу справа повлиять на логит позиции
        ``position`` (проверяется тестом на реальном артефакте). Фиксированная
        форма одна на все запросы: forward компилируется один раз и переиспользует
        XLA-кэш (на CPU это разница между минутами и секундами).
        """
        try:
            jnp = self._jnp
            seq = list(tokens[-MAX_SEQ:])
            if position is None or position < 0 or position >= len(seq):
                position = len(seq) - 1
            pad = [PAD] * (MAX_SEQ - len(seq))
            x = jnp.asarray([seq + pad], dtype=jnp.int32)
            if self._forward_jit is not None:
                out = self._forward_jit(self._params, x)
            else:
                forward = getattr(self._model_mod, "forward")
                kwargs: dict[str, Any] = {}
                try:
                    import inspect

                    sig = inspect.signature(forward)
                    params_sig = sig.parameters
                    if "chunk_size" in params_sig:
                        kwargs["chunk_size"] = CE_CHUNK
                    if "grad_ckpt_policy" in params_sig:
                        kwargs["grad_ckpt_policy"] = getattr(self._cfg, "grad_ckpt_policy", "per_layer")
                    if "remat_policy" in params_sig:
                        kwargs["remat_policy"] = "none"
                    if "emit_logits" in params_sig:
                        kwargs["emit_logits"] = True
                    elif "return_hidden" in params_sig:
                        kwargs["return_hidden"] = False
                except Exception:  # noqa: BLE001
                    kwargs = {"chunk_size": CE_CHUNK, "emit_logits": True}
                out = forward(self._params, self._cfg, x, **kwargs)
            return self._extract_last_logits(out, position=position)
        except Exception:  # noqa: BLE001 - логиты опциональны для noul (fallback 0.5)
            return None

    def first_token_logits(self, ids: list[int]) -> list[float] | None:
        seq = list(ids[-MAX_SEQ:])
        return self._logits_at_position(seq, position=len(seq) - 1)

    def name_token_logits(self, ids: list[int]) -> list[float] | None:
        """Логиты позиции значения ``name`` при teacher-forced префиксе вызова."""
        try:
            prefix_ids = self._tok.encode(NAME_VALUE_PREFIX)
        except Exception:  # noqa: BLE001
            return None
        keep = max(1, MAX_SEQ - len(prefix_ids))
        seq = list(ids[-keep:]) + list(prefix_ids)
        return self._logits_at_position(seq, position=len(seq) - 1)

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

        gen_ids = self._infer.generate_fast(
            self._params,
            self._cfg,
            ids,
            max_new_tokens=int(max_new_tokens or self.max_new_tokens),
            temperature=0.0,
            seed=0,
            chunk_size=CE_CHUNK,
            max_len=DECODE_MAX_LEN,
            compile_cache_dir=os.path.join(self.repo_root, "training", ".jax_cache"),
        )
        try:
            text = self._tok.decode(gen_ids)
        except Exception:  # noqa: BLE001
            text = "".join(str(x) for x in gen_ids)
        if "</think>" in text:
            text = text.split("</think>")[-1].lstrip()

        # Кандидаты readout: кандидаты правил + null + сгенерированное имя (если распознано).
        import re

        match = re.search(r'"name"\s*:\s*"([^"]+)"', text)
        if match and match.group(1) not in cand_names:
            cand_names.append(match.group(1))
        tool_names = [name for name in cand_names if name not in ("null", "abstain", "none")]
        tool_ids = {name: self._first_id(name) for name in tool_names}
        tool_ids = {name: ids_ for name, ids_ in tool_ids.items() if ids_}

        name_logits = self.name_token_logits(ids) if tool_ids else None
        if name_logits is not None and tool_ids:
            noul = noul_probability_from_logits(logits, call_ids, refuse_ids)
            probabilities = combined_call_probabilities(
                noul, tool_name_probabilities(name_logits, tool_ids)
            )
            confidence, margin = confidence_and_margin(probabilities)
            source = "first_token+name_token"
        else:
            candidate_ids = {name: self._candidate_first_ids(name) for name in cand_names}
            noul, probabilities, confidence, margin = readout_from_logits(
                logits,
                call_ids=call_ids,
                refuse_ids=refuse_ids,
                candidate_ids=candidate_ids,
                fallback=None,
            )
            source = "first_token" if logits is not None else "fallback"
        elapsed = (time.perf_counter() - started) * 1000.0
        return ModelResult(
            text=text,
            noul_probability=noul,
            probabilities=probabilities,
            confidence=confidence,
            margin=margin,
            first_token_logits=logits,
            logits_source=source,
            elapsed_ms=elapsed,
        )


class HttpModelClient:
    """HTTP-клиент локального сервиса модели (stdlib, loopback-only, fail-safe).

    Транспорт нужен, потому что адаптер модели требует JAX/ml_dtypes (venv Axiom),
    а MCP-сервер и роутер живут в системном Python. Сервис — ``model_server.py``
    на 127.0.0.1; клиент проверяет loopback, таймаут и sha256 модели в ответе.
    """

    def __init__(self, model_config: dict[str, Any], *, repo_root=None):
        self.config = dict(model_config)
        self.repo_root = os.path.abspath(os.fspath(repo_root)) if repo_root is not None else os.getcwd()
        self.endpoint = str(self.config.get("endpoint") or "")
        self.timeout_ms = float(self.config.get("timeout_ms", 3000))
        self.max_new_tokens = int(self.config.get("max_new_tokens", 64))
        self.expected_sha256 = str(self.config.get("sha256", ""))
        self.axiom_commit = str(self.config.get("axiom_commit", ""))
        self._check_endpoint()

    def _check_endpoint(self) -> None:
        parsed = urllib.parse.urlparse(self.endpoint)
        if parsed.scheme != "http":
            raise ModelUnavailable(f"model.endpoint: ожидается http://127.0.0.1:<port>/generate, получено {self.endpoint!r}")
        host = parsed.hostname or ""
        if host not in LOOPBACK_HOSTS:
            raise ModelUnavailable(f"model.endpoint: допустим только loopback, получено {host!r}")
        if not parsed.port:
            raise ModelUnavailable("model.endpoint: не указан порт")
        if parsed.path.rstrip("/") != "/generate":
            raise ModelUnavailable(f"model.endpoint: ожидается путь /generate, получено {parsed.path!r}")

    def available(self) -> bool:
        return bool(self.endpoint)

    def sha256(self) -> str | None:
        return self.expected_sha256 or None

    def load(self) -> None:  # noqa: D401 - интерфейс совместим с RouterModel
        return None

    def generate(
        self,
        prompt: str,
        *,
        candidates: Iterable[str] | None = None,
        timeout_ms: float | None = None,
        max_new_tokens: int | None = None,
    ) -> ModelResult:
        import socket
        import time

        started = time.perf_counter()
        effective_timeout_ms = float(timeout_ms or self.timeout_ms)
        timeout_s = max(0.05, effective_timeout_ms / 1000.0)
        payload = {
            "prompt": str(prompt),
            "candidates": [str(c) for c in (candidates or []) if c],
            "max_new_tokens": int(max_new_tokens or self.max_new_tokens),
            "timeout_ms": effective_timeout_ms,
        }
        request = urllib.request.Request(
            self.endpoint,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout_s) as response:
                raw = response.read(MAX_RESPONSE_BYTES + 1)
        except urllib.error.HTTPError as exc:
            if exc.code == 504:
                raise ModelTimeout(f"сервис модели: таймаут ({exc.code})") from exc
            raise ModelUnavailable(f"сервис модели: HTTP {exc.code}") from exc
        except (socket.timeout, TimeoutError) as exc:
            raise ModelTimeout(f"сервис модели: таймаут {effective_timeout_ms:.0f} мс") from exc
        except urllib.error.URLError as exc:
            reason = getattr(exc, "reason", None)
            if isinstance(reason, (socket.timeout, TimeoutError)):
                raise ModelTimeout(f"сервис модели: таймаут {effective_timeout_ms:.0f} мс") from exc
            raise ModelUnavailable(f"сервис модели недоступен: {reason}") from exc
        except OSError as exc:
            raise ModelUnavailable(f"сервис модели: ошибка сети: {exc}") from exc
        if len(raw) > MAX_RESPONSE_BYTES:
            raise ModelUnavailable("сервис модели: превышен размер ответа")
        try:
            data = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ModelUnavailable(f"сервис модели: невалидный JSON: {exc}") from exc
        if not isinstance(data, dict):
            raise ModelUnavailable("сервис модели: ответ не объект")
        if data.get("status") == "timeout":
            raise ModelTimeout("сервис модели: таймаут на стороне сервиса")
        if data.get("error") or data.get("status") == "unavailable":
            raise ModelUnavailable(f"сервис модели: {data.get('error') or 'unavailable'}")
        returned_sha = str(data.get("model_sha256") or "")
        if self.expected_sha256 and returned_sha and returned_sha != self.expected_sha256:
            raise ModelUnavailable(
                f"сервис модели: sha256 модели {returned_sha[:12]} != {self.expected_sha256[:12]}"
            )
        probabilities = data.get("probabilities") or {}
        if not isinstance(probabilities, dict):
            probabilities = {}
        probabilities = {
            str(k): float(v) for k, v in probabilities.items()
            if isinstance(v, (int, float)) and not isinstance(v, bool)
        }
        elapsed = (time.perf_counter() - started) * 1000.0
        return ModelResult(
            text="" if data.get("text") is None else str(data.get("text")),
            noul_probability=float(data.get("noul_probability", 0.5)),
            probabilities=probabilities,
            confidence=float(data.get("confidence", 0.0)),
            margin=float(data.get("margin", 0.0)),
            logits_source=str(data.get("logits_source", "http")),
            elapsed_ms=float(data.get("elapsed_ms") or elapsed),
        )


def make_model(model_config: dict[str, Any], *, repo_root=None):
    """Выбирает транспорт модели по конфигу: `transport: http` → HTTP-клиент, иначе in-process."""
    transport = str(model_config.get("transport", "inproc") or "inproc").lower()
    if transport == "http":
        return HttpModelClient(model_config, repo_root=repo_root)
    if transport in ("inproc", "in-process", "embedded"):
        return RouterModel(model_config, repo_root=repo_root)
    raise ModelUnavailable(f"model.transport={transport!r}: допустимо ['inproc', 'http']")


__all__ = [
    "BOS",
    "CE_CHUNK",
    "CALL_PREFIXES",
    "DECODE_MAX_LEN",
    "EOS",
    "HttpModelClient",
    "LOOPBACK_HOSTS",
    "MAX_SEQ",
    "ModelResult",
    "ModelTimeout",
    "ModelUnavailable",
    "REFUSE_PREFIXES",
    "RouterModel",
    "NAME_VALUE_PREFIX",
    "combined_call_probabilities",
    "confidence_and_margin",
    "make_model",
    "noul_probability_from_logits",
    "probabilities_from_logits",
    "readout_from_logits",
    "tool_name_probabilities",
    "verify_axiom_pin",
]
