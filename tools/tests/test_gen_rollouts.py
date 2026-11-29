"""Тесты генератора роллаутов ``tools/gen_rollouts.py`` (ROLLOUT-GEN, ADR-084/085).

Стаб-сервер ``http.server`` отдаёт детерминированные ответы фасада; проверяются:
формат кассеты глазами читателя ``run_rl_roles.CassetteProvider`` (RolloutSpec),
детерминизм сида ``(seed, prompt_id, sample_index)``, ``--resume`` без дублей и
починка недописанной строки, классы ``stop_reason`` (``max_tokens``/``timeout``/
``parse_error``) и их попадание в журнал ``axiom-rollout-gen-journal/1``,
``--gate-only`` (пять условий версии 2 ADR-084; ``contract_shape`` 2/3 → 0,67
и 0,0 → FAIL при пороге 0,9; ``json_valid`` 0 → FAIL; прогноз кассеты),
сквозной контракт кассеты генератора с
``run_rl_roles.CassetteProvider`` (``contract_shape`` 1,0 на K записях группы),
``--attempt`` и ``--resume`` по паре ``(prompt_id, sample_index)`` и сквозной
прогон ``gen_rollouts → cassette → run_rl_roles --rollouts`` до
``stopped_no_delta`` (не ``gate_failed``).
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Optional

import pytest

TOOLS_DIR = Path(__file__).resolve().parents[1]
CASE_DIR = TOOLS_DIR.parent
for _path in (str(TOOLS_DIR), str(CASE_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import eval_roles  # noqa: E402
import gen_rollouts as gen  # noqa: E402
import run_rl_roles as rl  # noqa: E402

HOME_PATH_RE = re.compile(r"/home/[A-Za-z0-9_.-]+/")

#: Обязательные поля записи кассеты по ТЗ (плюс tokens_per_sec — его читает
#: RolloutSpec для decode_toks гейта).
REQUIRED_RECORD_KEYS = {
    "prompt_id",
    "attempt",
    "sample_index",
    "content",
    "stop_reason",
    "truncated",
    "timed_out",
    "context_tokens",
    "latency_ms",
}


# --------------------------------------------------------------------------- #
# Фикстуры контракта axiom/role-sft-v1 и стаб-сервер фасада
# --------------------------------------------------------------------------- #


def r9_content(status: str = "complete") -> str:
    return json.dumps(
        {
            "status": status,
            "assumptions": [],
            "open_questions": [],
            "conflicts_with_prior_decisions": [],
        },
        ensure_ascii=False,
    )


def r9_record(
    record_id: str = "r9-1",
    expected_status: str = "complete",
    user_text: str = "Задача.",
) -> dict[str, Any]:
    return {
        "id": record_id,
        "role": "R9",
        "messages": [
            {"role": "user", "content": user_text},
            {
                "role": "assistant",
                "content": r9_content(expected_status),
                "assistant_mask": 1,
            },
        ],
        "meta": {
            "role_contract": "axiom/role-sft-v1",
            "expected": {"status": expected_status},
        },
    }


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
        encoding="utf-8",
    )
    return path


def ok_body(
    payload: dict[str, Any],
    *,
    content: str,
    finish_reason: str = "stop",
    prompt_tokens: int = 100,
    completion_tokens: int = 8,
    prompt_ids: Optional[list[int]] = None,
    response_ids: Optional[list[int]] = None,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "id": "stub-completion",
        "object": "chat.completion",
        "created": 0,
        "model": payload.get("model", "stub"),
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": finish_reason,
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
        "x_axiom_seed": payload.get("seed"),
    }
    # ``--return-ids`` фасада: id — верхний уровень тела.
    if prompt_ids is not None:
        body["prompt_ids"] = list(prompt_ids)
    if response_ids is not None:
        body["response_ids"] = list(response_ids)
    return body


Responder = Callable[[dict[str, Any], BaseHTTPRequestHandler], Any]


class StubServer:
    """Детерминированный стаб ``/v1/chat/completions`` на ``http.server``."""

    def __init__(self, responder: Responder) -> None:
        self.responder = responder
        self.requests: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802 — контракт http.server
                length = int(self.headers.get("content-length") or 0)
                raw = self.rfile.read(length) if length else b"{}"
                try:
                    payload = json.loads(raw.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    payload = {}
                with outer._lock:
                    outer.requests.append(
                        {"path": self.path, "payload": payload}
                    )
                status, body, headers = outer.responder(payload, self)
                data = (
                    body
                    if isinstance(body, bytes)
                    else json.dumps(body, ensure_ascii=False).encode("utf-8")
                )
                try:
                    self.send_response(status)
                    self.send_header("Content-Type", "application/json")
                    for key, value in (headers or {}).items():
                        self.send_header(key, value)
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                except (BrokenPipeError, ConnectionResetError):
                    pass  # клиент ушёл по таймауту — штатный сценарий

            def log_message(self, *args: Any) -> None:
                pass

        class Server(ThreadingHTTPServer):
            daemon_threads = True
            block_on_close = False

        self._httpd = Server(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(
            target=self._httpd.serve_forever, daemon=True
        )

    @property
    def base_url(self) -> str:
        host, port = self._httpd.server_address[:2]
        return f"http://{host}:{port}/v1"

    def payloads(self) -> list[dict[str, Any]]:
        with self._lock:
            return [entry["payload"] for entry in self.requests]

    def __enter__(self) -> "StubServer":
        self._thread.start()
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=5)


def r9_responder(payload: dict[str, Any], handler: Any) -> Any:
    """Смесь наград: чётный сид — верный статус, нечётный — неверный."""
    seed = int(payload.get("seed") or 0)
    status = "complete" if seed % 2 == 0 else "blocked"
    return (
        200,
        ok_body(payload, content=r9_content(status)),
        {
            "x-axiom-decode-guard": "r9",
            "x-axiom-prompt-format": "tokens",
        },
    )


def ids_responder(payload: dict[str, Any], handler: Any) -> Any:
    """Фасад с ``--return-ids``: тот же ответ плюс токенные id верхнего уровня."""
    status, body, headers = r9_responder(payload, handler)
    body["prompt_ids"] = [101, 102, 103]
    body["response_ids"] = [201, 202, 203, 204, 205]
    return status, body, headers


def gen_argv(
    server: StubServer,
    prompts: Path,
    out: Optional[Path],
    *extra: str,
) -> list[str]:
    argv = [
        "--base-url",
        server.base_url,
        "--model",
        "axiom-arch-slice",
        "--prompts",
        str(prompts),
        "--role",
        "r9",
        "--seed",
        "1337",
    ]
    if out is not None:
        argv.extend(["--out", str(out)])
    argv.extend(extra)
    return argv


def read_cassette(path: Path) -> list[dict[str, Any]]:
    return eval_roles._read_jsonl(path)


# --------------------------------------------------------------------------- #
# 1. Формат кассеты = то, что читает run_rl_roles (RolloutSpec)
# --------------------------------------------------------------------------- #


def test_cassette_record_matches_run_rl_roles_reader(tmp_path):
    train = write_jsonl(
        tmp_path / "prompts.jsonl", [r9_record("p0"), r9_record("p1")]
    )
    out = tmp_path / "rollouts" / "rollouts.jsonl"
    with StubServer(r9_responder) as server:
        code = gen.main(gen_argv(server, train, out, "--group-size", "3"))
    assert code == 0

    records = read_cassette(out)
    assert len(records) == 2 * 3
    for record in records:
        assert REQUIRED_RECORD_KEYS <= set(record)
        assert record["attempt"] == 0  # групповая попытка читателя
        assert isinstance(record["context_tokens"], int)
        assert isinstance(record["latency_ms"], float)
        assert record["tokens_per_sec"] is not None
    assert {record["sample_index"] for record in records} == {0, 1, 2}
    assert {record["prompt_id"] for record in records} == {"p0", "p1"}

    # Глазами читателя стадии: CassetteProvider собирает группу из K сэмплов,
    # и RolloutSpec получает все поля, которые использует run_rl_roles.
    provider = rl.CassetteProvider.from_jsonl(out)
    prompts = rl.load_prompts(train, ["r9"])
    specs = provider.generate(
        prompts[0], 3, seed=0, step=0, attempt=0, prompt_index=0
    )
    assert len(specs) == 3
    for spec in specs:
        assert isinstance(spec, rl.RolloutSpec)
        assert spec.content
        assert spec.truncated is False and spec.timed_out is False
        assert spec.context_tokens == 100
        assert spec.tokens_per_sec is not None and spec.tokens_per_sec > 0


def test_journal_schema_and_server_guard(tmp_path):
    train = write_jsonl(tmp_path / "prompts.jsonl", [r9_record("p0")])
    out = tmp_path / "rollouts" / "rollouts.jsonl"
    with StubServer(r9_responder) as server:
        code = gen.main(gen_argv(server, train, out, "--group-size", "2"))
    assert code == 0

    journal_path = out.parent / "gen-journal.json"
    assert journal_path.is_file()
    journal = json.loads(journal_path.read_text(encoding="utf-8"))
    required = (
        "base_url",
        "model",
        "role",
        "prompts",
        "group_size",
        "temperature",
        "seed",
        "attempts_total",
        "ok",
        "errors",
        "stop_reason_histogram",
        "context_tokens_p95",
        "latency_ms_p50",
        "latency_ms_p95",
        "server_guard",
        "wall_clock_s",
        "status",
    )
    for key in required:
        assert key in journal, f"нет поля журнала {key}"
    assert journal["schema"] == "axiom-rollout-gen-journal/1"
    assert journal["status"] == "ok"
    assert journal["attempts_total"] == 2 and journal["ok"] == 2
    assert journal["errors"] == {"timeout": 0, "http": 0, "parse": 0}
    assert journal["stop_reason_histogram"]["eos"] == 2
    assert journal["server_guard"] == {
        "decode_guard": "r9",
        "prompt_format": "tokens",
    }
    assert journal["prompts"] == str(train) or not HOME_PATH_RE.search(
        json.dumps(journal, ensure_ascii=False)
    )
    assert not HOME_PATH_RE.search(json.dumps(journal, ensure_ascii=False))


# --------------------------------------------------------------------------- #
# 2. Сид детерминирован: (seed, prompt_id, sample_index), без random/time
# --------------------------------------------------------------------------- #


def expected_seed(seed: int, prompt_id: str, sample_index: int) -> int:
    payload = f"{seed}|{prompt_id}|{sample_index}".encode()
    return int(hashlib.sha256(payload).hexdigest()[:8], 16)


def test_seed_deterministic_across_runs(tmp_path):
    train = write_jsonl(
        tmp_path / "prompts.jsonl",
        [r9_record("p0"), r9_record("p1")],
    )
    runs = []
    for run_index in range(2):
        out = tmp_path / f"run{run_index}" / "rollouts.jsonl"
        with StubServer(r9_responder) as server:
            code = gen.main(
                gen_argv(server, train, out, "--group-size", "3")
            )
            assert code == 0
            runs.append(server.payloads())
    assert len(runs[0]) == len(runs[1]) == 6
    seeds_first = [payload["seed"] for payload in runs[0]]
    seeds_second = [payload["seed"] for payload in runs[1]]
    assert seeds_first == seeds_second, "сид в запросе не детерминирован"

    expected = []
    for prompt_id in ("p0", "p1"):
        for sample_index in range(3):
            expected.append(expected_seed(1337, prompt_id, sample_index))
    assert seeds_first == expected
    assert len(set(seeds_first)) == len(seeds_first), "сиды сэмплов группы совпали"

    payload = runs[0][0]
    assert payload["temperature"] == 1.0
    assert payload["top_p"] == 0.95
    assert payload["max_tokens"] == 256
    assert payload["model"] == "axiom-arch-slice"
    assert payload["stream"] is False
    # chat-v1 (ADR-083): отправляются сообщения записи без целевого assistant.
    assert payload["messages"] == eval_roles.request_messages(r9_record("p0"))


# --------------------------------------------------------------------------- #
# 3. --resume не дублирует пары и чинит недописанную строку
# --------------------------------------------------------------------------- #


def test_resume_skips_recorded_and_repairs_partial_line(tmp_path):
    train = write_jsonl(
        tmp_path / "prompts.jsonl", [r9_record("p0"), r9_record("p1")]
    )
    out = tmp_path / "rollouts.jsonl"
    with StubServer(r9_responder) as server:
        assert gen.main(gen_argv(server, train, out, "--group-size", "2")) == 0
        assert len(server.payloads()) == 4

    # Повтор с --resume: ничего не переспрашивать и не дублировать.
    with StubServer(r9_responder) as server:
        assert (
            gen.main(
                gen_argv(server, train, out, "--group-size", "2", "--resume")
            )
            == 0
        )
        assert server.payloads() == []
    records = read_cassette(out)
    keys = [
        (record["prompt_id"], record["attempt"], record["sample_index"])
        for record in records
    ]
    assert len(records) == 4 and len(set(keys)) == 4

    # Пропала одна пара — докат спрашивает ровно её.
    records.pop()
    out.write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
        encoding="utf-8",
    )
    with StubServer(r9_responder) as server:
        assert (
            gen.main(
                gen_argv(server, train, out, "--group-size", "2", "--resume")
            )
            == 0
        )
        assert len(server.payloads()) == 1
    assert len(read_cassette(out)) == 4

    # Недописанная строка отбрасывается при чтении и подрезается из файла:
    # строгий читатель run_rl_roles не должен упасть.
    with out.open("a", encoding="utf-8") as handle:
        handle.write('{"prompt_id": "p1", "attempt": 0, "sample_inde')
    with StubServer(r9_responder) as server:
        assert (
            gen.main(
                gen_argv(server, train, out, "--group-size", "2", "--resume")
            )
            == 0
        )
        assert server.payloads() == []
    repaired = read_cassette(out)  # strict eval_roles._read_jsonl
    assert len(repaired) == 4
    rl.CassetteProvider.from_jsonl(out)  # читатель стадии тоже принимает файл


# --------------------------------------------------------------------------- #
# 4. max_tokens → stop_reason
# --------------------------------------------------------------------------- #


def test_max_tokens_finish_maps_to_stop_reason(tmp_path):
    def length_responder(payload, handler):
        return (
            200,
            ok_body(
                payload,
                content='{"status": "complete", "assumptions": [',
                finish_reason="length",
            ),
            {},
        )

    train = write_jsonl(tmp_path / "prompts.jsonl", [r9_record("p0")])
    out = tmp_path / "rollouts.jsonl"
    with StubServer(length_responder) as server:
        assert gen.main(gen_argv(server, train, out, "--group-size", "1")) == 0
    record = read_cassette(out)[0]
    assert record["stop_reason"] == "max_tokens"
    assert record["truncated"] is True
    assert record["timed_out"] is False
    # Читатель стадии классифицирует ту же запись как max_tokens.
    spec = rl.CassetteProvider.from_jsonl(out).generate(
        rl.load_prompts(train, ["r9"])[0],
        1,
        seed=0,
        step=0,
        attempt=0,
        prompt_index=0,
    )[0]
    assert spec.truncated is True
    assert rl.classify_stop_reason(spec.content, truncated=True) == "max_tokens"


# --------------------------------------------------------------------------- #
# 5. 500/таймаут → parse_error/timeout и журнал
# --------------------------------------------------------------------------- #


def test_http_500_maps_to_parse_error_and_journal(tmp_path):
    def failing_responder(payload, handler):
        return 500, {"error": "boom"}, {}

    train = write_jsonl(tmp_path / "prompts.jsonl", [r9_record("p0")])
    out = tmp_path / "rollouts.jsonl"
    with StubServer(failing_responder) as server:
        code = gen.main(gen_argv(server, train, out, "--group-size", "2"))
    assert code == 1  # ни один запрос не дал ответа — fail-closed

    records = read_cassette(out)
    assert len(records) == 2
    for record in records:
        assert record["stop_reason"] == "parse_error"
        assert "HTTP 500" in record["error"]
        assert "boom" in record["error"]
        assert record["truncated"] is False and record["timed_out"] is False

    journal = json.loads(
        (out.parent / "gen-journal.json").read_text(encoding="utf-8")
    )
    assert journal["status"] == "failed"
    assert journal["errors"] == {"timeout": 0, "http": 2, "parse": 0}
    assert journal["stop_reason_histogram"]["parse_error"] == 2
    assert journal["ok"] == 0

    # Читатель стадии видит parse_error (невалидный роллаут, MinViableGroup).
    provider = rl.CassetteProvider.from_jsonl(out)
    spec = provider.generate(
        rl.load_prompts(train, ["r9"])[0],
        1,
        seed=0,
        step=0,
        attempt=0,
        prompt_index=0,
    )[0]
    assert rl.classify_stop_reason(spec.content) == "parse_error"


def test_timeout_maps_to_timeout_and_journal(tmp_path):
    def slow_responder(payload, handler):
        time.sleep(0.5)
        return 200, ok_body(payload, content=r9_content("complete")), {}

    train = write_jsonl(tmp_path / "prompts.jsonl", [r9_record("p0")])
    out = tmp_path / "rollouts.jsonl"
    with StubServer(slow_responder) as server:
        code = gen.main(
            gen_argv(
                server, train, out, "--group-size", "2", "--timeout", "0.05"
            )
        )
    assert code == 1

    records = read_cassette(out)
    assert len(records) == 2
    for record in records:
        assert record["stop_reason"] == "timeout"
        assert record["timed_out"] is True
        assert record["truncated"] is False

    journal = json.loads(
        (out.parent / "gen-journal.json").read_text(encoding="utf-8")
    )
    assert journal["status"] == "failed"
    assert journal["errors"] == {"timeout": 2, "http": 0, "parse": 0}
    assert journal["stop_reason_histogram"]["timeout"] == 2

    provider = rl.CassetteProvider.from_jsonl(out)
    spec = provider.generate(
        rl.load_prompts(train, ["r9"])[0],
        1,
        seed=0,
        step=0,
        attempt=0,
        prompt_index=0,
    )[0]
    assert spec.timed_out is True
    assert rl.classify_stop_reason(spec.content, timed_out=True) == "timeout"


# --------------------------------------------------------------------------- #
# 6. --gate-only: contract_shape и вердикт, кассета не пишется
# --------------------------------------------------------------------------- #


def shape_responder(payload: dict[str, Any], handler: Any) -> Any:
    last_user = str(payload["messages"][-1]["content"])
    if "BAD" in last_user:
        return 200, ok_body(payload, content="это не json"), {}
    return 200, ok_body(payload, content=r9_content("complete")), {}


def test_gate_only_contract_shape_two_of_three_and_fail(tmp_path, capsys):
    train = write_jsonl(
        tmp_path / "prompts.jsonl",
        [
            r9_record("p0", user_text="задача p0"),
            r9_record("p1", user_text="задача p1"),
            r9_record("p2", user_text="BAD задача p2"),
        ],
    )
    out = tmp_path / "must-not-exist" / "rollouts.jsonl"
    with StubServer(shape_responder) as server:
        code = gen.main(
            gen_argv(
                server, train, out, "--group-size", "1", "--gate-only"
            )
        )
    captured = capsys.readouterr()
    assert code == 1  # порог 0,9: 2/3 не проходит
    assert "contract_shape=0.67" in captured.out
    assert "verdict=FAIL" in captured.out
    assert not out.exists(), "--gate-only не должен писать кассету"

    with StubServer(shape_responder) as server:
        code = gen.main(
            gen_argv(
                server, train, None, "--group-size", "1", "--gate-only", "--json"
            )
        )
    assert code == 1
    gate = json.loads(capsys.readouterr().out)
    assert gate["contract_shape"] == pytest.approx(2 / 3, abs=1e-6)
    assert gate["passed"] is False
    assert gate["thresholds"]["contract_shape"] == 0.9
    assert gate["rollouts"] == 3


def test_gate_only_pass_with_mixed_rewards(tmp_path, capsys):
    # Сиды сэмплов p0 [нечёт, чёт], p1 [чёт, нечёт] → награды в группах
    # различаются (complete=1.0 vs blocked=0.3), reward_std = 1.0.
    train = write_jsonl(
        tmp_path / "prompts.jsonl", [r9_record("p0"), r9_record("p1")]
    )
    with StubServer(r9_responder) as server:
        code = gen.main(
            gen_argv(
                server, train, None, "--group-size", "2", "--gate-only"
            )
        )
    captured = capsys.readouterr()
    assert code == 0
    assert "verdict=PASS" in captured.out
    assert "contract_shape=1.00" in captured.out
    assert "reward_std=1.00" in captured.out


# --------------------------------------------------------------------------- #
# 7. Сквозная проверка: gen_rollouts → cassette → run_rl_roles --rollouts
# --------------------------------------------------------------------------- #


def test_end_to_end_cassette_feeds_run_rl_roles(tmp_path):
    train = write_jsonl(
        tmp_path / "train.jsonl",
        [r9_record(f"p{index}") for index in range(4)],
    )
    cassette = tmp_path / "evidence" / "rollouts.jsonl"
    with StubServer(r9_responder) as server:
        assert gen.main(gen_argv(server, train, cassette, "--group-size", "8")) == 0
    assert len(read_cassette(cassette)) == 4 * 8

    stage_args = rl.parse_args(
        [
            "--train", str(train),
            "--golden", str(train),
            "--rollouts", str(cassette),
            "--out", "stage",
            "--steps", "20",
            "--group-size", "8",
            "--prompts-per-step", "4",
            "--seed", "1337",
            "--repo-root", str(tmp_path),
        ]
    )
    journal, code = rl.run_stage(stage_args)
    assert code == 0
    assert journal["status"] in ("ok", "stopped_no_delta")
    assert journal["status"] != "gate_failed"
    assert journal["pre_rl_gate"]["passed"] is True
    assert journal["pre_rl_gate"]["contract_shape"] == 1.0
    assert journal["pre_rl_gate"]["reward_std"] == 1.0
    assert journal["schema"] == "axiom-rl-roles-journal/2"
    assert (tmp_path / "stage" / "stage-journal.json").is_file()
    assert not HOME_PATH_RE.search(json.dumps(journal, ensure_ascii=False))


# --------------------------------------------------------------------------- #
# 8. Отказы входа
# --------------------------------------------------------------------------- #


def test_missing_prompts_exits_2(tmp_path, capsys):
    with StubServer(r9_responder) as server:
        code = gen.main(
            gen_argv(server, tmp_path / "missing.jsonl", tmp_path / "out.jsonl")
        )
    assert code == 2
    assert "error" in capsys.readouterr().err


def test_prompts_numeric_limit_supported(tmp_path):
    # Пример ТЗ передаёт --prompts дважды: путь и число; оба прочтения живы.
    train = write_jsonl(
        tmp_path / "prompts.jsonl", [r9_record("p0"), r9_record("p1")]
    )
    out = tmp_path / "rollouts.jsonl"
    with StubServer(r9_responder) as server:
        argv = gen_argv(server, train, out, "--group-size", "1")
        argv.extend(["--prompts", "1"])
        assert gen.main(argv) == 0
        assert len(server.payloads()) == 1
    assert {record["prompt_id"] for record in read_cassette(out)} == {"p0"}


# --------------------------------------------------------------------------- #
# 9. Сквозной контракт: кассета генератора глазами run_rl_roles
# --------------------------------------------------------------------------- #


def pre_rl_gate_args(
    tmp_path: Path,
    train: Path,
    cassette: Path,
    *,
    group_size: int,
    prompts_per_step: int,
) -> Any:
    """Аргументы стадии для ``compute_pre_rl_gate`` — тот же гейт ADR-084 §2."""
    return rl.parse_args(
        [
            "--train", str(train),
            "--rollouts", str(cassette),
            "--out", "stage",
            "--group-size", str(group_size),
            "--prompts-per-step", str(prompts_per_step),
            "--seed", "1337",
            "--repo-root", str(tmp_path),
        ]
    )


def test_generator_cassette_satisfies_contract_shape(tmp_path):
    """По K записей на промпт: contract_shape 1.0 при форме, 0.0 без формы.

    Кассета пишется генератором и читается ``rl.CassetteProvider`` — читателем
    стадии без копирования его логики; гейт входа считается тем же
    ``rl.compute_pre_rl_gate``, что у ``run_rl_roles --rollouts``.
    """
    records = [r9_record(f"p{index}") for index in range(4)]
    train = write_jsonl(tmp_path / "prompts.jsonl", records)
    group_size = 4

    # Валидные ответы: читатель находит все K записей каждой группы.
    cassette = tmp_path / "rollouts.jsonl"
    with StubServer(r9_responder) as server:
        assert gen.main(
            gen_argv(server, train, cassette, "--group-size", str(group_size))
        ) == 0
    provider = rl.CassetteProvider.from_jsonl(cassette)
    prompts = rl.load_prompts(train, ["r9"])
    assert len(prompts) == len(records)
    for index, prompt in enumerate(prompts):
        specs = provider.generate(
            prompt, group_size, seed=0, step=0, attempt=0, prompt_index=index
        )
        assert len(specs) == group_size
        assert all(spec.content for spec in specs), (
            f"{prompt.id}: читатель не нашёл все {group_size} записей группы"
        )
        assert all(
            rl.has_contract_shape(prompt.role, spec.content) for spec in specs
        )
    gate = rl.compute_pre_rl_gate(
        prompts,
        provider,
        pre_rl_gate_args(
            tmp_path,
            train,
            cassette,
            group_size=group_size,
            prompts_per_step=len(prompts),
        ),
    )
    assert gate["contract_shape"] == pytest.approx(1.0)
    assert gate["reward_std"] == pytest.approx(1.0)

    # Ответы без формы контракта: та же раскладка кассеты даёт 0.0.
    def shapeless_responder(payload, handler):
        return 200, ok_body(payload, content="это не json"), {}

    shapeless = tmp_path / "shapeless.jsonl"
    with StubServer(shapeless_responder) as server:
        assert gen.main(
            gen_argv(server, train, shapeless, "--group-size", str(group_size))
        ) == 0
    shapeless_provider = rl.CassetteProvider.from_jsonl(shapeless)
    for index, prompt in enumerate(prompts):
        specs = shapeless_provider.generate(
            prompt, group_size, seed=0, step=0, attempt=0, prompt_index=index
        )
        assert len(specs) == group_size
        assert all(spec.content == "это не json" for spec in specs)
    shapeless_gate = rl.compute_pre_rl_gate(
        prompts,
        shapeless_provider,
        pre_rl_gate_args(
            tmp_path,
            train,
            shapeless,
            group_size=group_size,
            prompts_per_step=len(prompts),
        ),
    )
    assert shapeless_gate["contract_shape"] == 0.0


# --------------------------------------------------------------------------- #
# 10. --attempt и журнал: номер попытки, раскладка ключей, --resume по паре
# --------------------------------------------------------------------------- #


def test_attempt_flag_journal_layout_and_resume_per_attempt(tmp_path):
    train = write_jsonl(
        tmp_path / "prompts.jsonl", [r9_record("p0"), r9_record("p1")]
    )
    out = tmp_path / "rollouts.jsonl"
    group_size = 3

    with StubServer(r9_responder) as server:
        assert gen.main(
            gen_argv(
                server,
                train,
                out,
                "--group-size",
                str(group_size),
                "--attempt",
                "1",
            )
        ) == 0
        assert len(server.payloads()) == 2 * group_size

    records = read_cassette(out)
    assert len(records) == 2 * group_size
    assert {record["attempt"] for record in records} == {1}
    assert {record["sample_index"] for record in records} == set(range(group_size))
    journal = json.loads(
        (out.parent / "gen-journal.json").read_text(encoding="utf-8")
    )
    assert journal["attempt"] == 1
    assert journal["cassette_keys"] == {
        "attempt": 1,
        "sample_index_range": [0, group_size - 1],
    }

    # Повторный --resume той же попытки ничего не докатывает.
    with StubServer(r9_responder) as server:
        assert gen.main(
            gen_argv(
                server,
                train,
                out,
                "--group-size",
                str(group_size),
                "--attempt",
                "1",
                "--resume",
            )
        ) == 0
        assert server.payloads() == []
    assert len(read_cassette(out)) == 2 * group_size

    # Другая попытка — свой слой кассеты: пара (prompt_id, sample_index)
    # считается записанной только для своего attempt.
    with StubServer(r9_responder) as server:
        assert gen.main(
            gen_argv(
                server,
                train,
                out,
                "--group-size",
                str(group_size),
                "--attempt",
                "2",
                "--resume",
            )
        ) == 0
        assert len(server.payloads()) == 2 * group_size
    records = read_cassette(out)
    assert len(records) == 4 * group_size
    assert {(record["attempt"], record["sample_index"]) for record in records} == {
        (attempt, sample_index)
        for attempt in (1, 2)
        for sample_index in range(group_size)
    }
    provider = rl.CassetteProvider.from_jsonl(out)
    prompt = rl.load_prompts(train, ["r9"])[0]
    for attempt in (1, 2):
        specs = provider.generate(
            prompt, group_size, seed=0, step=0, attempt=attempt, prompt_index=0
        )
        assert len(specs) == group_size
        assert all(spec.content for spec in specs)


# --------------------------------------------------------------------------- #
# 11. --gate-only печатает метрики версии 2 и FAIL без формы контракта
# --------------------------------------------------------------------------- #


def test_gate_only_prints_metrics_and_fails_without_shape(tmp_path, capsys):
    def shapeless_responder(payload, handler):
        return 200, ok_body(payload, content="это не json"), {}

    train = write_jsonl(
        tmp_path / "prompts.jsonl", [r9_record("p0"), r9_record("p1")]
    )
    with StubServer(shapeless_responder) as server:
        code = gen.main(
            gen_argv(server, train, None, "--group-size", "2", "--gate-only")
        )
    captured = capsys.readouterr()
    assert code == 1
    lines = captured.out.splitlines()
    for metric in (
        "contract_shape", "reward_std", "decode_toks", "overflow_p95",
        "json_valid", "rollout_p95_s",
    ):
        assert any(line.startswith(f"[gate] {metric}=") for line in lines), (
            f"в выводе гейта нет строки метрики {metric}: {captured.out!r}"
        )
    assert "cassette_forecast_hours=" in captured.out
    assert "contract_shape=0.00" in captured.out
    assert "verdict=FAIL" in captured.out


def test_gate_only_skeleton_passes_shape_but_fails_json_valid(tmp_path, capsys):
    # Скелет проходит contract_shape по префиксу, но json_valid = 0 → FAIL.
    skeleton = '{"status":{"status":{'

    def skeleton_responder(payload, handler):
        return 200, ok_body(payload, content=skeleton), {}

    train = write_jsonl(tmp_path / "prompts.jsonl", [r9_record("p0")])
    with StubServer(skeleton_responder) as server:
        code = gen.main(
            gen_argv(server, train, None, "--group-size", "2", "--gate-only", "--json")
        )
    gate = json.loads(capsys.readouterr().out)
    assert code == 1
    assert gate["contract_shape"] == 1.0
    assert gate["json_valid"] == 0.0
    assert gate["passed"] is False
    assert gate["thresholds"]["json_valid_min"] == rl.GATE_JSON_VALID == 0.2


def test_gate_only_report_version2_fields_and_forecast(tmp_path, capsys):
    train = write_jsonl(
        tmp_path / "prompts.jsonl",
        [r9_record(f"p{index}") for index in range(3)],
    )
    with StubServer(r9_responder) as server:
        code = gen.main(
            gen_argv(
                server, train, None,
                "--group-size", "2", "--num-prompts", "3",
                "--plan-steps", "10", "--prompts-per-step", "2",
                "--gate-only", "--json",
            )
        )
    gate = json.loads(capsys.readouterr().out)
    assert code == 0
    assert gate["probe_groups"] == 3  # число промптов пробы (--num-prompts)
    assert gate["probe_prompts"] == 3
    assert gate["rollouts"] == 3 * 2
    assert gate["json_valid"] == 1.0
    assert gate["contract_shape"] == 1.0
    assert gate["reward_std"] == 1.0
    assert gate["rollout_p95_s"] is not None and gate["rollout_p95_s"] > 0
    # Прогноз: plan_steps × prompts_per_step × group_size × p95 / 3600.
    assert gate["cassette_forecast_hours"] == round(
        10 * 2 * 2 * gate["rollout_p95_s"] / 3600.0, 6
    )
    assert gate["passed"] is True
    assert gate["thresholds"]["cassette_hours_max"] == rl.GATE_CASSETTE_HOURS == 2.0
    assert gate["thresholds"]["json_valid_min"] == rl.GATE_JSON_VALID == 0.2


def test_gate_only_probe_size_follows_num_prompts(tmp_path, capsys):
    records = [r9_record(f"p{index}") for index in range(10)]
    train = write_jsonl(tmp_path / "prompts.jsonl", records)
    with StubServer(r9_responder) as server:
        gen.main(
            gen_argv(
                server, train, None, "--group-size", "1",
                "--num-prompts", "10", "--gate-only", "--json",
            )
        )
        assert len(server.payloads()) == 10
    gate = json.loads(capsys.readouterr().out)
    assert gate["probe_groups"] == 10
    assert gate["rollouts"] == 10

    # Без --num-prompts проба — все записи роли (10, не прежние 8).
    with StubServer(r9_responder) as server:
        gen.main(
            gen_argv(server, train, None, "--group-size", "1", "--gate-only", "--json")
        )
        assert len(server.payloads()) == 10
    gate = json.loads(capsys.readouterr().out)
    assert gate["probe_groups"] == 10


# --------------------------------------------------------------------------- #
# 12. Токенные id фасада (--return-ids): кассета, журнал, --require-ids
# --------------------------------------------------------------------------- #


def test_ids_written_to_cassette_and_journal(tmp_path):
    train = write_jsonl(tmp_path / "prompts.jsonl", [r9_record("p0")])
    out = tmp_path / "rollouts" / "rollouts.jsonl"
    with StubServer(ids_responder) as server:
        code = gen.main(gen_argv(server, train, out, "--group-size", "2"))
    assert code == 0

    records = read_cassette(out)
    assert len(records) == 2
    for record in records:
        assert record["prompt_ids"] == [101, 102, 103]
        assert record["response_ids"] == [201, 202, 203, 204, 205]
        assert all(
            isinstance(value, int) and not isinstance(value, bool)
            for value in record["prompt_ids"] + record["response_ids"]
        )

    journal = json.loads(
        (out.parent / "gen-journal.json").read_text(encoding="utf-8")
    )
    assert journal["ids_present"] is True
    assert journal["records_with_ids"] == 2

    # Читатель стадии видит id в RolloutSpec — без них шаг оптимизатора
    # упал бы fail-closed с optimizer_no_token_ids.
    provider = rl.CassetteProvider.from_jsonl(out)
    prompts = rl.load_prompts(train, ["r9"])
    specs = provider.generate(
        prompts[0], 2, seed=0, step=0, attempt=0, prompt_index=0
    )
    assert all(spec.prompt_ids == (101, 102, 103) for spec in specs)
    assert all(
        spec.response_ids == (201, 202, 203, 204, 205) for spec in specs
    )


def test_require_ids_without_ids_fails_closed(tmp_path, capsys):
    train = write_jsonl(tmp_path / "prompts.jsonl", [r9_record("p0")])
    out = tmp_path / "rollouts" / "rollouts.jsonl"
    with StubServer(r9_responder) as server:  # без id
        code = gen.main(
            gen_argv(server, train, out, "--group-size", "1", "--require-ids")
        )
    captured = capsys.readouterr()
    assert code != 0
    assert "фасад запущен без --return-ids: шаг оптимизатора невозможен" in (
        captured.err
    )
    assert not out.exists() or out.stat().st_size == 0


def test_without_require_ids_and_without_ids_cassette_is_unchanged(tmp_path):
    train = write_jsonl(tmp_path / "prompts.jsonl", [r9_record("p0")])
    out = tmp_path / "rollouts" / "rollouts.jsonl"
    with StubServer(r9_responder) as server:  # без id и без --require-ids
        code = gen.main(gen_argv(server, train, out, "--group-size", "2"))
    assert code == 0

    records = read_cassette(out)
    assert len(records) == 2
    for record in records:
        assert "prompt_ids" not in record
        assert "response_ids" not in record
    journal = json.loads(
        (out.parent / "gen-journal.json").read_text(encoding="utf-8")
    )
    assert journal["ids_present"] is False
    assert journal["records_with_ids"] == 0


def test_gate_only_reports_ids_presence(tmp_path, capsys):
    train = write_jsonl(tmp_path / "prompts.jsonl", [r9_record("p0")])
    with StubServer(ids_responder) as server:
        gen.main(
            gen_argv(
                server, train, None, "--group-size", "1", "--gate-only", "--json"
            )
        )
    gate = json.loads(capsys.readouterr().out)
    assert gate["ids_present"] is True
    assert gate["records_with_ids"] == gate["rollouts"] > 0

    with StubServer(r9_responder) as server:  # без id
        gen.main(
            gen_argv(
                server, train, None, "--group-size", "1", "--gate-only", "--json"
            )
        )
    gate = json.loads(capsys.readouterr().out)
    assert gate["ids_present"] is False
    assert gate["records_with_ids"] == 0


def test_gate_only_require_ids_without_ids_fails_closed(tmp_path, capsys):
    train = write_jsonl(tmp_path / "prompts.jsonl", [r9_record("p0")])
    with StubServer(r9_responder) as server:
        code = gen.main(
            gen_argv(
                server,
                train,
                None,
                "--group-size", "1",
                "--gate-only",
                "--require-ids",
            )
        )
    captured = capsys.readouterr()
    assert code != 0
    assert "фасад запущен без --return-ids: шаг оптимизатора невозможен" in (
        captured.err
    )
