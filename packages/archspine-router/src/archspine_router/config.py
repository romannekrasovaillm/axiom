"""Конфиг роутера (configs/router.yaml): строгая валидация при старте (T2).

Неизвестные ключи — ошибка (fail-fast). Парсер — минимальный YAML-подмножество
на stdlib (вложенные отображения и скаляры); PyYAML не требуется.
"""

from __future__ import annotations

import os
import re


class ConfigError(ValueError):
    """Ошибка конфигурации роутера: старт отклоняется (fail-fast)."""


# Разрешённая схема ключей (всё, чего здесь нет, — ошибка).
ALLOWED_KEYS: dict[str, tuple[str, ...]] = {
    "router": ("mode", "policy_version", "gate_path", "calibration_path"),
    "model": ("path", "sha256", "axiom_path", "axiom_commit", "timeout_ms", "max_new_tokens",
              "tokenizer_path", "prefill", "transport", "endpoint"),
    "budgets": ("rules_max_ms", "model_p95_max_ms", "cli_cold_start_max_ms"),
}
TOP_LEVEL_KEYS = ("router", "model", "budgets", "log_path")
REQUIRED_KEYS: dict[str, tuple[str, ...]] = {
    "router": ("mode",),
    "model": ("path", "sha256", "axiom_path", "axiom_commit", "timeout_ms", "max_new_tokens"),
    "budgets": ("rules_max_ms", "model_p95_max_ms", "cli_cold_start_max_ms"),
}
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
COMMIT_RE = re.compile(r"^[0-9a-f]{7,40}$")
MODES = ("rules", "hybrid")
DEFAULT_POLICY_VERSION = "router-v2"
DEFAULT_GATE_PATH = "training/results/router_gate_3seed.json"
DEFAULT_CALIBRATION_PATH = "training/results/router_calibration.json"
DEFAULT_TOKENIZER_PATH = "/home/roman/gb10-shared/tokenizer-v4-48k/tokenizer.json"
DEFAULT_PREFILL = "<think>\n\n</think>\n"
DEFAULT_TRANSPORT = "inproc"
TRANSPORTS = ("inproc", "http")
DEFAULT_ENDPOINT = "http://127.0.0.1:8793/generate"
LOOPBACK_HOSTS = ("127.0.0.1", "localhost", "::1")


# ---------------------------------------------------------------------------
# минимальный YAML-парсер (отображения + скаляры)
# ---------------------------------------------------------------------------
def _strip_comment(line: str) -> str:
    in_single = in_double = False
    for i, ch in enumerate(line):
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double:
            return line[:i]
    return line


def _scalar(raw: str) -> Any:
    value = raw.strip()
    if not value:
        return ""
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
        inner = value[1:-1]
        if value[0] == '"':
            inner = (
                inner.replace("\\n", "\n")
                .replace("\\t", "\t")
                .replace('\\"', '"')
                .replace("\\\\", "\\")
            )
        return inner
    low = value.lower()
    if low in ("true", "false"):
        return low == "true"
    if low in ("null", "~"):
        return None
    if re.fullmatch(r"-?[0-9]+", value):
        return int(value)
    if re.fullmatch(r"-?[0-9]+\.[0-9]+([eE][+-]?[0-9]+)?", value) or re.fullmatch(
        r"-?[0-9]+[eE][+-]?[0-9]+", value
    ):
        return float(value)
    return value


def _parse_yaml_subset(text: str) -> dict[str, Any]:
    """Парсит YAML-подмножество: mapping-и с отступами и скалярные значения."""
    lines: list[tuple[int, str, int]] = []
    for lineno, raw in enumerate(text.splitlines(), 1):
        if "\t" in raw[: len(raw) - len(raw.lstrip())]:
            raise ConfigError(f"строка {lineno}: табуляция в отступе не допускается")
        cleaned = _strip_comment(raw).rstrip()
        if not cleaned.strip():
            continue
        indent = len(cleaned) - len(cleaned.lstrip(" "))
        lines.append((indent, cleaned.strip(), lineno))

    def parse_block(index: int, indent: int) -> tuple[dict[str, Any], int]:
        out: dict[str, Any] = {}
        while index < len(lines):
            cur_indent, content, lineno = lines[index]
            if cur_indent < indent:
                break
            if cur_indent > indent:
                raise ConfigError(f"строка {lineno}: неожиданный отступ")
            if content.startswith("- "):
                raise ConfigError(f"строка {lineno}: списки в конфиге роутера не поддерживаются")
            if ":" not in content:
                raise ConfigError(f"строка {lineno}: ожидается 'ключ: значение'")
            key, _, rest = content.partition(":")
            key = key.strip()
            rest = rest.strip()
            if not key:
                raise ConfigError(f"строка {lineno}: пустой ключ")
            if key in out:
                raise ConfigError(f"строка {lineno}: дублирующийся ключ {key!r}")
            index += 1
            if rest:
                out[key] = _scalar(rest)
            else:
                # вложенное отображение
                if index >= len(lines) or lines[index][0] <= indent:
                    out[key] = {}
                else:
                    child_indent = lines[index][0]
                    child, index = parse_block(index, child_indent)
                    out[key] = child
        return out, index

    if not lines:
        return {}
    result, consumed = parse_block(0, lines[0][0])
    if consumed != len(lines):  # pragma: no cover - защита целостности
        raise ConfigError("не удалось разобрать весь конфиг")
    if not isinstance(result, dict):  # pragma: no cover
        raise ConfigError("корень конфига должен быть отображением")
    return result


# ---------------------------------------------------------------------------
# схема и валидация
# ---------------------------------------------------------------------------
class RouterConfig:
    def __init__(
        self,
        path=None,
        repo_root=None,
        mode: str = "rules",
        policy_version: str = DEFAULT_POLICY_VERSION,
        gate_path: str = DEFAULT_GATE_PATH,
        calibration_path: str = DEFAULT_CALIBRATION_PATH,
        model_path: str = "",
        model_sha256: str = "",
        axiom_path: str = "/home/roman/axiom",
        axiom_commit: str = "c4e5cad8",
        timeout_ms: int = 3000,
        max_new_tokens: int = 64,
        tokenizer_path: str = DEFAULT_TOKENIZER_PATH,
        prefill: str = DEFAULT_PREFILL,
        transport: str = DEFAULT_TRANSPORT,
        endpoint: str = "",
        rules_max_ms: float = 50.0,
        model_p95_max_ms: float = 3000.0,
        cli_cold_start_max_ms: float = 200.0,
        log_path: str = "training/results/router_requests.jsonl",
        raw: dict[str, Any] | None = None,
        shadow: dict[str, Any] | None = None,
    ):
        self.path = path
        self.repo_root = os.path.abspath(os.fspath(repo_root)) if repo_root is not None else os.getcwd()
        self.mode = mode
        self.policy_version = policy_version
        self.gate_path = gate_path
        self.calibration_path = calibration_path
        self.model_path = model_path
        self.model_sha256 = model_sha256
        self.axiom_path = axiom_path
        self.axiom_commit = axiom_commit
        self.timeout_ms = timeout_ms
        self.max_new_tokens = max_new_tokens
        self.tokenizer_path = tokenizer_path
        self.prefill = prefill
        self.transport = transport
        self.endpoint = endpoint
        self.rules_max_ms = rules_max_ms
        self.model_p95_max_ms = model_p95_max_ms
        self.cli_cold_start_max_ms = cli_cold_start_max_ms
        self.log_path = log_path
        self.raw = raw if raw is not None else {}
        # shadow (canary в тени): необязательная вторая модель, вызывается асинхронно после основного решения,
        # только пишет лог сравнения (никак не влияет на ответ) — ADR-026/ADR-028
        self.shadow = dict(shadow or {})

    # --- разрешение путей ------------------------------------------------
    def resolve(self, raw: str):
        p = os.path.expanduser(os.fspath(raw))
        if not os.path.isabs(p):
            p = os.path.join(os.fspath(self.repo_root), p)
        return os.path.abspath(p)

    @property
    def resolved_model_path(self):
        return self.resolve(self.model_path)

    @property
    def resolved_log_path(self):
        return self.resolve(self.log_path)

    @property
    def resolved_gate_path(self):
        return self.resolve(self.gate_path)

    @property
    def resolved_calibration_path(self):
        return self.resolve(self.calibration_path)

    def model_section(self) -> dict[str, Any]:
        return {
            "path": self.model_path,
            "sha256": self.model_sha256,
            "axiom_path": self.axiom_path,
            "axiom_commit": self.axiom_commit,
            "timeout_ms": self.timeout_ms,
            "max_new_tokens": self.max_new_tokens,
            "tokenizer_path": self.tokenizer_path,
            "prefill": self.prefill,
            "transport": self.transport,
            "endpoint": self.endpoint,
        }


def _validate_section(name: str, value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ConfigError(f"{name}: ожидается отображение")
    allowed = set(ALLOWED_KEYS[name])
    unknown = sorted(set(value) - allowed)
    if unknown:
        raise ConfigError(f"{name}: неизвестные ключи: {unknown}")
    missing = [key for key in REQUIRED_KEYS[name] if key not in value]
    if missing:
        raise ConfigError(f"{name}: отсутствуют обязательные ключи: {missing}")
    return value


SHADOW_KEYS = ("enabled", "endpoint", "model_id", "sample_rate", "timeout_ms", "log_path")


def _validate_shadow(value: Any) -> dict[str, Any]:
    """shadow: {enabled, endpoint(http loopback), model_id, sample_rate∈[0,1], timeout_ms>0, log_path} — необязательный раздел."""
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ConfigError("shadow: ожидается отображение")
    unknown = sorted(set(value) - set(SHADOW_KEYS))
    if unknown:
        raise ConfigError(f"shadow: неизвестные ключи: {unknown}")
    out = dict(value)
    out["enabled"] = bool(out.get("enabled", False))
    if out["enabled"]:
        endpoint = str(out.get("endpoint", "")).strip()
        from urllib.parse import urlparse
        parsed = urlparse(endpoint)
        if parsed.scheme != "http" or (parsed.hostname or "") not in LOOPBACK_HOSTS or not parsed.port:
            raise ConfigError(f"shadow.endpoint: допустим только http URL на loopback с портом, получено {endpoint!r}")
        out["endpoint"] = endpoint
        if not str(out.get("model_id", "")).strip():
            raise ConfigError("shadow.model_id: обязателен при shadow.enabled")
        sr = out.get("sample_rate", 1.0)
        if isinstance(sr, bool) or not isinstance(sr, (int, float)) or not (0.0 <= float(sr) <= 1.0):
            raise ConfigError("shadow.sample_rate: ожидается число в [0, 1]")
        out["sample_rate"] = float(sr)
        tm = out.get("timeout_ms", 2000)
        if isinstance(tm, bool) or not isinstance(tm, (int, float)) or tm <= 0:
            raise ConfigError("shadow.timeout_ms: ожидается положительное число")
        out["timeout_ms"] = float(tm)
        lp = out.get("log_path", "training/results/router_shadow.jsonl")
        if not isinstance(lp, str) or not lp.strip():
            raise ConfigError("shadow.log_path: ожидается непустая строка")
        out["log_path"] = lp
    return out


def validate_config_dict(data: dict[str, Any], *, repo_root: Path, path: Path | None = None) -> RouterConfig:
    if not isinstance(data, dict):
        raise ConfigError("корень конфига должен быть отображением")
    unknown_top = sorted(set(data) - set(TOP_LEVEL_KEYS) - {"shadow"})
    if unknown_top:
        raise ConfigError(f"неизвестные ключи верхнего уровня: {unknown_top}")
    missing_top = [key for key in TOP_LEVEL_KEYS if key not in data]
    if missing_top:
        raise ConfigError(f"отсутствуют обязательные разделы: {missing_top}")

    shadow = _validate_shadow(data.get("shadow"))

    router = _validate_section("router", data["router"])
    model = _validate_section("model", data["model"])
    budgets = _validate_section("budgets", data["budgets"])

    mode = router["mode"]
    if mode not in MODES:
        raise ConfigError(f"router.mode={mode!r}: допустимо {list(MODES)}")
    policy_version = router.get("policy_version", DEFAULT_POLICY_VERSION)
    if not isinstance(policy_version, str) or not policy_version.strip():
        raise ConfigError("router.policy_version: ожидается непустая строка")
    gate_path = router.get("gate_path", DEFAULT_GATE_PATH)
    if not isinstance(gate_path, str) or not gate_path.strip():
        raise ConfigError("router.gate_path: ожидается непустая строка")
    calibration_path = router.get("calibration_path", DEFAULT_CALIBRATION_PATH)
    if not isinstance(calibration_path, str) or not calibration_path.strip():
        raise ConfigError("router.calibration_path: ожидается непустая строка")

    model_path = model["path"]
    if not isinstance(model_path, str) or not model_path.strip():
        raise ConfigError("model.path: ожидается непустая строка")
    model_sha = model["sha256"]
    if not isinstance(model_sha, str) or not SHA256_RE.match(model_sha):
        raise ConfigError("model.sha256: ожидается 64 hex-символа (sha256 артефакта)")
    axiom_path = model["axiom_path"]
    if not isinstance(axiom_path, str) or not axiom_path.strip():
        raise ConfigError("model.axiom_path: ожидается непустая строка")
    axiom_commit = model["axiom_commit"]
    if not isinstance(axiom_commit, str) or not COMMIT_RE.match(axiom_commit):
        raise ConfigError("model.axiom_commit: ожидается hex-коммит (7..40 символов)")
    timeout_ms = model["timeout_ms"]
    if isinstance(timeout_ms, bool) or not isinstance(timeout_ms, (int, float)) or timeout_ms <= 0:
        raise ConfigError("model.timeout_ms: ожидается положительное число")
    max_new_tokens = model["max_new_tokens"]
    if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int) or max_new_tokens <= 0:
        raise ConfigError("model.max_new_tokens: ожидается положительное целое")
    tokenizer_path = model.get("tokenizer_path", DEFAULT_TOKENIZER_PATH)
    if not isinstance(tokenizer_path, str) or not tokenizer_path.strip():
        raise ConfigError("model.tokenizer_path: ожидается непустая строка")
    prefill = model.get("prefill", DEFAULT_PREFILL)
    if not isinstance(prefill, str):
        raise ConfigError("model.prefill: ожидается строка")
    transport = model.get("transport", DEFAULT_TRANSPORT)
    if not isinstance(transport, str) or transport not in TRANSPORTS:
        raise ConfigError(f"model.transport={transport!r}: допустимо {list(TRANSPORTS)}")
    endpoint = model.get("endpoint", DEFAULT_ENDPOINT if transport == "http" else "")
    if not isinstance(endpoint, str):
        raise ConfigError("model.endpoint: ожидается строка")
    if transport == "http":
        if not endpoint.strip():
            raise ConfigError("model.endpoint: обязателен при model.transport=http")
        from urllib.parse import urlparse

        parsed = urlparse(endpoint)
        if parsed.scheme != "http" or (parsed.hostname or "") not in LOOPBACK_HOSTS or not parsed.port:
            raise ConfigError(
                "model.endpoint: допустим только http URL на loopback с портом "
                f"(127.0.0.1|localhost|::1), получено {endpoint!r}"
            )

    for bkey in ("rules_max_ms", "model_p95_max_ms", "cli_cold_start_max_ms"):
        bval = budgets[bkey]
        if isinstance(bval, bool) or not isinstance(bval, (int, float)) or bval <= 0:
            raise ConfigError(f"budgets.{bkey}: ожидается положительное число")

    log_path = data["log_path"]
    if not isinstance(log_path, str) or not log_path.strip():
        raise ConfigError("log_path: ожидается непустая строка")

    return RouterConfig(
        path=path,
        repo_root=os.path.abspath(os.fspath(repo_root)),
        mode=mode,
        policy_version=policy_version,
        gate_path=gate_path,
        calibration_path=calibration_path,
        model_path=model_path,
        model_sha256=model_sha,
        axiom_path=axiom_path,
        axiom_commit=axiom_commit,
        timeout_ms=timeout_ms,
        max_new_tokens=max_new_tokens,
        tokenizer_path=tokenizer_path,
        prefill=prefill,
        transport=transport,
        endpoint=endpoint,
        rules_max_ms=float(budgets["rules_max_ms"]),
        model_p95_max_ms=float(budgets["model_p95_max_ms"]),
        cli_cold_start_max_ms=float(budgets.get("cli_cold_start_max_ms", 200.0)),
        log_path=log_path,
        raw=data,
        shadow=shadow,
    )


def parse_config_text(text: str, *, repo_root: Path, path: Path | None = None) -> RouterConfig:
    try:
        data = _parse_yaml_subset(text)
    except ConfigError:
        raise
    except Exception as exc:  # pragma: no cover - защита парсера
        raise ConfigError(f"не удалось разобрать YAML: {exc}") from exc
    return validate_config_dict(data, repo_root=repo_root, path=path)


def find_repo_root(start=None):
    """Корень репозитория: каталог с configs/router.yaml и каталогом specs/mcp."""
    current = os.path.abspath(os.fspath(start) if start is not None else os.getcwd())
    if os.path.isfile(current):
        current = os.path.dirname(current)
    while True:
        if os.path.isdir(os.path.join(current, "specs", "mcp")) or os.path.isfile(
            os.path.join(current, "configs", "router.yaml")
        ):
            return current
        parent = os.path.dirname(current)
        if parent == current:
            return current
        current = parent


def load_config(path, *, repo_root=None) -> RouterConfig:
    cfg_path = os.path.expanduser(os.fspath(path))
    if not os.path.isabs(cfg_path):
        # сначала относительно cwd, затем от корня репозитория
        cwd_candidate = os.path.abspath(os.path.join(os.getcwd(), cfg_path))
        if os.path.exists(cwd_candidate):
            cfg_path = cwd_candidate
        else:
            root = os.fspath(repo_root) if repo_root is not None else find_repo_root()
            cfg_path = os.path.abspath(os.path.join(root, cfg_path))
    if not os.path.exists(cfg_path):
        raise ConfigError(f"конфиг не найден: {cfg_path}")
    root = os.fspath(repo_root) if repo_root is not None else find_repo_root(os.path.dirname(cfg_path))
    try:
        with open(cfg_path, encoding="utf-8") as handle:
            text = handle.read()
    except OSError as exc:
        raise ConfigError(f"конфиг не читается: {exc}") from exc
    return parse_config_text(text, repo_root=os.path.abspath(root), path=cfg_path)


__all__ = [
    "ALLOWED_KEYS",
    "ConfigError",
    "DEFAULT_CALIBRATION_PATH",
    "DEFAULT_ENDPOINT",
    "DEFAULT_GATE_PATH",
    "DEFAULT_POLICY_VERSION",
    "DEFAULT_TRANSPORT",
    "LOOPBACK_HOSTS",
    "MODES",
    "REQUIRED_KEYS",
    "TRANSPORTS",
    "RouterConfig",
    "find_repo_root",
    "load_config",
    "parse_config_text",
    "validate_config_dict",
]
