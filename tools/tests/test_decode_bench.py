"""Тесты единого измерителя декода ``tools/decode_bench.py`` (миссия 28.11.2026).

Проверяется ровно то, что требует приёмка:

* 20 golden-записей: ``n=20``, ``tokens/answer`` p50/p95/max, пустые ответы;
  токены — декодированные токены ответа без prompt (в кассете — записанное
  ``completion_tokens``);
* файл с заведомо оборванными ответами: доля обрывов по ``max_tokens``
  ловится по ``stop_reason``/``finish_reason`` и по равенству лимиту;
* пустой файл: ``n=0``, метрики ``null``, без деления на ноль, код 0;
* сухой режим детерминирован: два прогона на одном входе дают один отчёт;
* HTTP-режим на CPU: TTFT — первый НЕПУСТОЙ delta-чанк (пустой/пробельный
  чанк не засчитывается), ``completion_tokens`` — из ``usage``, tok/s — из
  полного времени вызова;
* ошибки записей (timeout/parse_error) не попадают в n, но видны в errors_n;
* отсутствие ``completion_tokens`` — ошибка входа (2), а не молчаливый ноль.
"""

from __future__ import annotations

import contextlib
import io
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Optional

TOOLS_DIR = Path(__file__).resolve().parents[1]
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import decode_bench  # noqa: E402

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "decode_bench"
GOLDEN20 = FIXTURES / "golden20.jsonl"

#: Ожидаемые числа golden20 (пин фикстуры; фикстура не пересчитывается в тесте).
GOLDEN20_N = 20
GOLDEN20_P50 = 93.0
GOLDEN20_P95 = 152.0
GOLDEN20_MAX = 181


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> Path:
    path.write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
        encoding="utf-8",
    )
    return path


def _run_stdout(argv: list[str]) -> tuple[int, str, str]:
    stdout = io.StringIO()
    stderr = io.StringIO()
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        code = decode_bench.main(argv)
    return code, stdout.getvalue(), stderr.getvalue()


def _run_main(argv: list[str]) -> tuple[int, dict[str, Any], str]:
    code, text, stderr = _run_stdout(argv)
    report = json.loads(text) if text.strip() else {}
    return code, report, stderr


def _record(
    record_id: str,
    *,
    content: str = "answer",
    completion_tokens: Optional[int] = None,
    **extra: Any,
) -> dict[str, Any]:
    record: dict[str, Any] = {"id": record_id, "content": content}
    if completion_tokens is not None:
        record["completion_tokens"] = completion_tokens
    record.update(extra)
    return record


# ---------------------------------------------------------------------------
# Сухой режим: golden 20, детерминизм, пустой файл
# ---------------------------------------------------------------------------


def test_golden20_tokens_p50_p95_max() -> None:
    """20 golden-записей: n=20, токены ответа p50/p95/max, пустых нет."""
    assert GOLDEN20.is_file(), f"нет фикстуры {GOLDEN20}"
    code, report, _ = _run_main(["--from-jsonl", str(GOLDEN20)])
    assert code == 0
    assert report["schema"] == "axiom-decode-bench/1"
    assert report["mode"] == "from-jsonl"
    assert report["n"] == GOLDEN20_N
    assert report["records_n"] == GOLDEN20_N
    assert report["errors_n"] == 0
    assert report["tokens_per_answer"] == {
        "p50": GOLDEN20_P50,
        "p95": GOLDEN20_P95,
        "max": GOLDEN20_MAX,
    }
    # В golden-кассете нет записанного времени: TTFT/tok/s честно не измерены.
    assert report["ttft_ms"]["measured_n"] == 0
    assert report["ttft_ms"]["p50"] is None
    assert report["tokens_per_sec"]["measured_n"] == 0
    assert report["tokens_per_sec"]["p50"] is None
    # Признак обрыва в golden-эталоне не записан — неизвестен, не «ноль фактов».
    assert report["truncated_by_max_tokens"]["known_n"] == 0
    assert report["truncated_by_max_tokens"]["unknown_n"] == GOLDEN20_N
    assert report["truncated_by_max_tokens"]["share"] == 0.0
    assert report["truncated_by_max_tokens"]["known_share"] is None
    assert report["empty_answers"] == {"n": 0, "share": 0.0}
    assert report["tokens_source"] == {"recorded": GOLDEN20_N}


def test_dry_mode_is_byte_deterministic(tmp_path: Path) -> None:
    """Один вход — побайтно один отчёт (без времени и случайности)."""
    cassette = _write_jsonl(
        tmp_path / "det.jsonl",
        [
            _record("a", content="alpha", completion_tokens=3, latency_ms=100.0,
                    ttft_ms=10.0, finish_reason="stop"),
            _record("b", content="beta", completion_tokens=5, latency_ms=200.0,
                    ttft_ms=20.0, finish_reason="stop"),
        ],
    )
    first_code, first_text, _ = _run_stdout(["--from-jsonl", str(cassette)])
    second_code, second_text, _ = _run_stdout(["--from-jsonl", str(cassette)])
    assert first_code == second_code == 0
    assert first_text == second_text


def test_empty_file_n0_without_division(tmp_path: Path) -> None:
    """Пустой файл: n=0, все перцентили null, доли 0.0, код 0."""
    empty = tmp_path / "empty.jsonl"
    empty.write_text("", encoding="utf-8")
    code, report, _ = _run_main(["--from-jsonl", str(empty)])
    assert code == 0
    assert report["n"] == 0
    assert report["records_n"] == 0
    assert report["tokens_per_answer"] == {"p50": None, "p95": None, "max": None}
    assert report["ttft_ms"]["p50"] is None
    assert report["ttft_ms"]["p95"] is None
    assert report["ttft_ms"]["measured_n"] == 0
    assert report["tokens_per_sec"]["p50"] is None
    assert report["tokens_per_sec"]["measured_n"] == 0
    assert report["truncated_by_max_tokens"]["share"] == 0.0
    assert report["truncated_by_max_tokens"]["known_share"] is None
    assert report["empty_answers"] == {"n": 0, "share": 0.0}


def test_empty_answers_share(tmp_path: Path) -> None:
    """Пустой ответ — без единого непробельного символа; доля по n."""
    cassette = _write_jsonl(
        tmp_path / "empty-answers.jsonl",
        [
            _record("e1", content="", completion_tokens=0),
            _record("e2", content="   \n\t ", completion_tokens=0),
            _record("e3", content="ok", completion_tokens=1),
        ],
    )
    code, report, _ = _run_main(["--from-jsonl", str(cassette)])
    assert code == 0
    assert report["n"] == 3
    assert report["empty_answers"] == {"n": 2, "share": round(2 / 3, 4)}


# ---------------------------------------------------------------------------
# Контроль обрывов по max_tokens
# ---------------------------------------------------------------------------


def test_truncated_control_catches_max_tokens(tmp_path: Path) -> None:
    """Заведомо оборванные ответы ловятся всеми тремя механизмами."""
    cassette = _write_jsonl(
        tmp_path / "truncated.jsonl",
        [
            # 4 записи кассеты gen_rollouts: stop_reason=max_tokens.
            *[
                _record(
                    f"t{i}",
                    content="x" * 40,
                    completion_tokens=32,
                    stop_reason="max_tokens",
                    max_tokens=32,
                )
                for i in range(4)
            ],
            # finish_reason=length — тот же обрыв в OpenAI-диалекте.
            _record(
                "t4",
                content="y" * 20,
                completion_tokens=20,
                finish_reason="length",
                max_tokens=20,
            ),
            # Равенство лимиту без причин: единственный доступный признак.
            _record(
                "t5",
                content="z" * 30,
                completion_tokens=32,
                max_tokens=32,
            ),
            # Явный stop сильнее равенства лимиту — это НЕ обрыв.
            _record(
                "natural",
                content="n" * 30,
                completion_tokens=32,
                finish_reason="stop",
                max_tokens=32,
            ),
        ],
    )
    code, report, _ = _run_main(["--from-jsonl", str(cassette)])
    assert code == 0
    assert report["n"] == 7
    truncated = report["truncated_by_max_tokens"]
    assert truncated["n"] == 6
    assert truncated["share"] == round(6 / 7, 4)
    assert truncated["known_n"] == 7
    assert truncated["unknown_n"] == 0
    assert truncated["known_share"] == round(6 / 7, 4)
    assert truncated["basis"] == {
        "stop_reason": 4,
        "finish_reason": 2,
        "max_tokens_equality": 1,
    }


def test_truncated_flag_used_without_mechanical_reason(tmp_path: Path) -> None:
    """Флаг ``truncated`` — когда причин нет; причина сильнее противоречия."""
    cassette = _write_jsonl(
        tmp_path / "flag.jsonl",
        [
            _record("flag-false", content="x", completion_tokens=10, truncated=False),
            _record("flag-true", content="y", completion_tokens=10, truncated=True),
            # Противоречие: механический length сильнее флага false — обрыв ловится.
            _record(
                "reason-wins",
                content="z",
                completion_tokens=10,
                truncated=False,
                finish_reason="length",
            ),
        ],
    )
    code, report, _ = _run_main(["--from-jsonl", str(cassette)])
    assert code == 0
    assert report["truncated_by_max_tokens"]["n"] == 2
    assert report["truncated_by_max_tokens"]["basis"] == {
        "truncated_flag": 2,
        "finish_reason": 1,
    }


# ---------------------------------------------------------------------------
# Токены: определение и источники
# ---------------------------------------------------------------------------


def test_tokens_exclude_prompt_and_accept_usage_sources(tmp_path: Path) -> None:
    """Токены — только ответ: огромный prompt не влияет; usage/token_ids читаются."""
    cassette = _write_jsonl(
        tmp_path / "sources.jsonl",
        [
            _record(
                "recorded",
                content="answer",
                completion_tokens=7,
                prompt="п" * 10_000,
            ),
            {"id": "usage", "content": "answer", "usage": {"completion_tokens": 9}},
            {"id": "ids", "content": "answer", "token_ids": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]},
        ],
    )
    code, report, _ = _run_main(["--from-jsonl", str(cassette)])
    assert code == 0
    assert report["n"] == 3
    assert report["tokens_per_answer"]["max"] == 11
    assert report["tokens_source"] == {
        "recorded": 1,
        "usage": 1,
        "token_ids": 1,
    }


def test_missing_completion_tokens_is_input_error(tmp_path: Path) -> None:
    """Нет числа токенов — отказ входа (2), а не выдуманный ноль."""
    cassette = _write_jsonl(
        tmp_path / "missing.jsonl",
        [{"id": "x", "content": "непустой ответ без completion_tokens"}],
    )
    code, report, stderr = _run_main(["--from-jsonl", str(cassette)])
    assert code == 2
    assert report == {}
    assert "completion_tokens" in stderr


def _minimal_tokenizer(path: Path) -> Path:
    """Собрать валидный ``tokenizers-json/v1`` на 256 байтовых токенов (CPU)."""
    byte_values = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    codepoints = byte_values[:]
    extra = 0
    for byte in range(256):
        if byte not in byte_values:
            byte_values.append(byte)
            codepoints.append(256 + extra)
            extra += 1
    symbols = [chr(codepoint) for codepoint in codepoints]
    payload = {
        "version": "1.0",
        "added_tokens": [
            {"id": 0, "content": "<pad>"},
            {"id": 1, "content": "<bos>"},
            {"id": 2, "content": "<eos>"},
        ],
        "normalizer": None,
        "pre_tokenizer": {
            "type": "ByteLevel",
            "add_prefix_space": False,
            "trim_offsets": True,
            "use_regex": True,
        },
        "decoder": {"type": "ByteLevel"},
        "model": {
            "type": "BPE",
            "vocab": {symbol: index for index, symbol in enumerate(symbols)},
            "merges": [],
        },
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_pinned_tokenizer_counts_tokens_without_recorded_counts(tmp_path: Path) -> None:
    """Нет ``completion_tokens`` — считает запиннутый --tokenizer, sha в отчёте."""
    cassette = _write_jsonl(
        tmp_path / "answers.jsonl",
        [
            {"id": "a", "content": "hello"},
            {"id": "b", "content": "hi"},
            {"id": "c", "content": ""},
        ],
    )
    tokenizer = _minimal_tokenizer(tmp_path / "tokenizer.json")
    code, report, stderr = _run_main(
        [
            "--from-jsonl",
            str(cassette),
            "--tokenizer",
            str(tokenizer),
        ]
    )
    assert code == 0, stderr
    assert report["n"] == 3
    assert report["tokens_per_answer"] == {"p50": 2.0, "p95": 5.0, "max": 5}
    assert report["tokens_source"] == {"tokenizer": 3}
    assert report["tokens_source_mixed"] is False
    assert report["parameters"]["tokenizer"]["vocab_size"] == 256
    assert report["parameters"]["tokenizer"]["sha256"] == decode_bench.sha256_file(
        tokenizer
    )


def test_mixed_token_sources_are_flagged(tmp_path: Path) -> None:
    """Записанные токены + токенизатор — в отчёте виден риск двух единиц."""
    cassette = _write_jsonl(
        tmp_path / "mixed.jsonl",
        [
            {"id": "recorded", "content": "hello", "completion_tokens": 1},
            {"id": "tokenizer", "content": "hello"},
        ],
    )
    tokenizer = _minimal_tokenizer(tmp_path / "tokenizer.json")
    code, report, stderr = _run_main(
        ["--from-jsonl", str(cassette), "--tokenizer", str(tokenizer)]
    )
    assert code == 0, stderr
    assert report["tokens_source"] == {"recorded": 1, "tokenizer": 1}
    assert report["tokens_source_mixed"] is True


def test_errors_excluded_from_n(tmp_path: Path) -> None:
    """timeout/parse_error не ответ: n меньше records_n, errors_n виден, код 1."""
    cassette = _write_jsonl(
        tmp_path / "errors.jsonl",
        [
            # Диалект кассеты gen_rollouts: идентификатор — prompt_id.
            {
                "prompt_id": "ok",
                "content": "ok",
                "completion_tokens": 1,
                "latency_ms": 10.0,
                "stop_reason": "eos",
                "truncated": False,
            },
            {
                "id": "timeout",
                "content": "",
                "stop_reason": "timeout",
                "timed_out": True,
                "error": "timeout: 90s",
            },
            {
                "id": "parse",
                "content": "",
                "stop_reason": "parse_error",
                "error": "HTTP 500",
            },
        ],
    )
    code, report, _ = _run_main(["--from-jsonl", str(cassette)])
    assert code == 1
    assert report["n"] == 1
    assert report["records_n"] == 3
    assert report["errors_n"] == 2
    assert report["errors"] == {"timeout": 1, "parse_error": 1}
    assert report["sample_ids"] == ["ok"]


def test_tokens_per_sec_uses_total_latency(tmp_path: Path) -> None:
    """tok/s = completion_tokens / latency (end-to-end), как decode_toks."""
    cassette = _write_jsonl(
        tmp_path / "speed.jsonl",
        [
            _record("a", content="x", completion_tokens=100, latency_ms=2000.0),
            _record("b", content="y", completion_tokens=50, latency_ms=1000.0),
            # Нулевая латентность и нулевые токены не участвуют.
            _record("zero", content="z", completion_tokens=0, latency_ms=0.0),
        ],
    )
    code, report, _ = _run_main(["--from-jsonl", str(cassette)])
    assert code == 0
    assert report["tokens_per_sec"] == {"p50": 50.0, "measured_n": 2}
    assert report["empty_answers"]["n"] == 0


# ---------------------------------------------------------------------------
# HTTP-клиент (локальный CPU-сервер, без GPU и без внешней сети)
# ---------------------------------------------------------------------------


class _StubServer:
    """Локальный SSE/JSON-сервер; запоминает последний payload."""

    def __init__(self, handler):  # type: ignore[no-untyped-def]
        self.last_payload: dict[str, Any] = {}
        outer = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt, *args):  # noqa: N802,ARG002
                return

            def do_POST(self):  # noqa: N802
                length = int(self.headers.get("Content-Length") or 0)
                outer.last_payload = json.loads(self.rfile.read(length).decode("utf-8"))
                handler(self, outer.last_payload)

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def __enter__(self) -> "_StubServer":
        self.thread.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()

    @property
    def base_url(self) -> str:
        host, port = self.httpd.server_address[:2]
        return f"http://{host}:{port}/v1"


def _send_sse_chunks(handler: BaseHTTPRequestHandler, chunks: list[str], pause: float = 0.0) -> None:
    body = "".join(chunks).encode("utf-8")
    handler.send_response(200)
    handler.send_header("Content-Type", "text/event-stream; charset=utf-8")
    handler.send_header("Content-Length", str(len(body)))
    handler.send_header("Connection", "close")
    handler.end_headers()
    if pause > 0 and len(chunks) > 1:
        first = chunks[0].encode("utf-8")
        handler.wfile.write(first)
        handler.wfile.flush()
        time.sleep(pause)
        handler.wfile.write(b"".join(chunk.encode("utf-8") for chunk in chunks[1:]))
    else:
        handler.wfile.write(body)
    handler.wfile.flush()
    handler.close_connection = True


def _sse(*payloads: dict[str, Any]) -> list[str]:
    return [f"data: {json.dumps(payload, ensure_ascii=False)}\n\n" for payload in payloads] + [
        "data: [DONE]\n\n"
    ]


def test_http_stream_ttft_first_nonempty_delta(tmp_path: Path) -> None:
    """TTFT — первый непустой чанк: пробельный чанк не засчитывается."""

    def handler(connection: BaseHTTPRequestHandler, payload: dict[str, Any]) -> None:
        assert payload["stream"] is True
        assert payload["stream_options"] == {"include_usage": True}
        assert payload["max_tokens"] == 16
        _send_sse_chunks(
            connection,
            _sse(
                {"choices": [{"index": 0, "delta": {"content": "   "}}]},
                {"choices": [{"index": 0, "delta": {"content": "ok"}}]},
                {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
                {
                    "choices": [],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6},
                },
            ),
            pause=0.06,
        )

    prompts = _write_jsonl(tmp_path / "prompts.jsonl", [{"id": "p1", "prompt": "hi"}])
    with _StubServer(handler) as server:
        code, report, stderr = _run_main(
            [
                "--url",
                server.base_url,
                "--prompts",
                str(prompts),
                "--max-tokens",
                "16",
                "--timeout",
                "5",
            ]
        )
    assert code == 0, stderr
    assert report["n"] == 1
    assert report["tokens_per_answer"]["p50"] == 1.0
    assert report["ttft_ms"]["measured_n"] == 1
    assert report["ttft_ms"]["p50"] >= 40.0  # 60 мс пауза после пробельного чанка
    assert report["ttft_ms"]["p50"] < 5000.0
    assert report["tokens_per_sec"]["measured_n"] == 1
    assert report["tokens_per_sec"]["p50"] > 0.0
    assert report["truncated_by_max_tokens"]["known_n"] == 1
    assert report["truncated_by_max_tokens"]["n"] == 0
    assert report["errors_n"] == 0
    assert report["ttft_ms"]["sources"] == {"stream_first_nonempty_delta": 1}


def test_http_nonstream_ttft_header_and_usage(tmp_path: Path) -> None:
    """Не-SSE ответ: TTFT из x_axiom_ttft_ms, токены из usage."""

    def handler(connection: BaseHTTPRequestHandler, payload: dict[str, Any]) -> None:
        assert payload["stream"] is True
        body = json.dumps(
            {
                "choices": [
                    {"index": 0, "message": {"content": "один два"}, "finish_reason": "stop"}
                ],
                "usage": {"prompt_tokens": 3, "completion_tokens": 4, "total_tokens": 7},
            },
            ensure_ascii=False,
        ).encode("utf-8")
        connection.send_response(200)
        connection.send_header("Content-Type", "application/json")
        connection.send_header("x_axiom_ttft_ms", "12.5")
        connection.send_header("Content-Length", str(len(body)))
        connection.end_headers()
        connection.wfile.write(body)

    prompts = _write_jsonl(tmp_path / "prompts.jsonl", [{"id": "p1", "prompt": "hi"}])
    with _StubServer(handler) as server:
        code, report, stderr = _run_main(
            ["--url", server.base_url, "--prompts", str(prompts), "--timeout", "5"]
        )
    assert code == 0, stderr
    assert report["n"] == 1
    assert report["tokens_per_answer"]["p50"] == 4.0
    assert report["ttft_ms"]["p50"] == 12.5
    assert report["ttft_ms"]["sources"] == {"header": 1}
    assert report["tokens_per_sec"]["measured_n"] == 1


def test_http_error_is_reported_not_measured(tmp_path: Path) -> None:
    """HTTP 500 — errors_n=1, n=0, код 1; ответ не выдумывается."""

    def handler(connection: BaseHTTPRequestHandler, payload: dict[str, Any]) -> None:
        body = b'{"error": {"code": "boom"}}'
        connection.send_response(500)
        connection.send_header("Content-Type", "application/json")
        connection.send_header("Content-Length", str(len(body)))
        connection.end_headers()
        connection.wfile.write(body)

    prompts = _write_jsonl(tmp_path / "prompts.jsonl", [{"id": "p1", "prompt": "hi"}])
    with _StubServer(handler) as server:
        code, report, _ = _run_main(
            ["--url", server.base_url, "--prompts", str(prompts), "--timeout", "5"]
        )
    assert code == 1
    assert report["n"] == 0
    assert report["records_n"] == 1
    assert report["errors_n"] == 1
    assert report["errors"] == {"parse_error": 1}


# ---------------------------------------------------------------------------
# Определения в отчёте
# ---------------------------------------------------------------------------


def test_definitions_are_embedded(tmp_path: Path) -> None:
    """Отчёт несёт определения единиц — числа нельзя прочитать без них."""
    cassette = _write_jsonl(
        tmp_path / "one.jsonl", [_record("a", content="x", completion_tokens=1)]
    )
    code, report, _ = _run_main(["--from-jsonl", str(cassette)])
    assert code == 0
    definitions = report["definitions"]
    assert "без prompt" in definitions["token"]
    assert "НЕПУСТОГО" in definitions["ttft_ms"]
    assert "completion_tokens / (latency_ms/1000)" in definitions["tokens_per_sec"]
