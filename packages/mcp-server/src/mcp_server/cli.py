"""CLI сервера: профили arch/advice, stdio или HTTP, fail-fast (ADR-007/008)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .config import ConfigError, ServerConfig, find_repo_root, parse_profiles
from .http_api import serve_http
from .server import ArchServer


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mcp-server",
        description="MCP-сервер arch-specialist: профили arch (6 tools) и advice (decide_next_step).",
    )
    parser.add_argument(
        "--profile",
        default="arch",
        help="arch, advice или arch,advice (по умолчанию arch)",
    )
    parser.add_argument("--stub-model", action="store_true", help="явная заглушка модели (transport_mode=stub)")
    parser.add_argument("--model-artifact", help="путь к артефакту модели (обязателен без --stub-model)")
    parser.add_argument(
        "--simulate-model-unavailable",
        action="store_true",
        help="тестовый fail-safe: модель считается недоступной",
    )
    parser.add_argument("--transport", choices=["stdio", "http"], default="stdio")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--repo-root", help="корень репозитория (иначе поиск вверх или JEV_SLM_ROOT)")
    parser.add_argument("--smoke", action="store_true", help="прогнать smoke по tools и HTTP-маршрутам")
    return parser


def build_config(args: argparse.Namespace) -> ServerConfig:
    root = Path(args.repo_root).expanduser().resolve() if args.repo_root else find_repo_root()
    tools = parse_profiles(args.profile)
    config = ServerConfig(
        repo_root=root,
        tools=tools,
        profile_label=args.profile,
        stub_model=args.stub_model,
        model_artifact=args.model_artifact,
        simulate_model_unavailable=args.simulate_model_unavailable,
    )
    return config


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        config = build_config(args)
    except ConfigError as exc:
        print(f"mcp-server: {exc}", file=sys.stderr)
        return 2

    if args.smoke:
        from .smoke import run_smoke

        try:
            return run_smoke(config)
        except ConfigError as exc:
            print(f"mcp-server: {exc}", file=sys.stderr)
            return 2

    try:
        server = ArchServer(config)
    except ConfigError as exc:
        print(f"mcp-server: fail-fast: {exc}", file=sys.stderr)
        return 2

    if args.transport == "http":
        try:
            serve_http(config, args.host, args.port)
        except ConfigError as exc:  # pragma: no cover
            print(f"mcp-server: {exc}", file=sys.stderr)
            return 2
        return 0

    server.serve_stdio()
    return 0
