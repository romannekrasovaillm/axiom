"""Тесты рендерера входа в механической приёмке ``tools/eval_roles.py`` (ADR-082 §3).

Проверяется:

* ``--render compact-v1`` применяется к messages после ``request_messages`` и
  перед отправкой: меняется только user (журнал → плоская таблица), system
  остаётся нетронутым, supervised-ход ассистента по-прежнему не уходит;
* ``--render none`` (по умолчанию) — identity прежнего поведения;
* отчёт приёмки несёт ``prompt_version="chat-v1"``, ``render`` и
  ``render_max_chars`` независимо от режима;
* метрики по-прежнему считаются по исходному тексту user-сообщения
  (``user_text`` sample), а не по отрендеренному входу.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parents[1]
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import eval_roles  # noqa: E402
import role_render  # noqa: E402

R9_ID = "r9-0123456789ab"
STEPS = [
    {"step": "prepare", "status": "executed", "exit_code": 0},
    {"step": "train", "status": "skipped", "exit_code": None},
]
R9_EXPECTED = {
    "status": "partial",
    "assumptions": ["шаг step:prepare исполнен"],
    "open_questions": ["почему шаг step:train пропущен?"],
    "conflicts_with_prior_decisions": [],
}


def _r9_user() -> str:
    return (
        "Определи статус по журналу.\n"
        + json.dumps(STEPS, ensure_ascii=False, separators=(",", ":"))
    )


def _r9_record() -> dict:
    return {
        "id": R9_ID,
        "role": "R9",
        "messages": [
            {"role": "system", "content": "Верни ровно JSON-объект роли R9."},
            {"role": "user", "content": _r9_user()},
            {
                "role": "assistant",
                "content": json.dumps(R9_EXPECTED, ensure_ascii=False),
                "assistant_mask": 1,
            },
        ],
        "meta": {
            "source": "test",
            "oracle": "status_from_journal",
            "role_contract": "axiom/role-sft-v1",
            "split": "golden",
            "expected": R9_EXPECTED,
        },
    }


def _write_jsonl(path: Path, records: list[dict]) -> None:
    path.write_text(
        "\n".join(json.dumps(record, ensure_ascii=False) for record in records)
        + "\n",
        encoding="utf-8",
    )


def test_render_flag_changes_only_user_messages() -> None:
    messages = eval_roles.request_messages(_r9_record())
    assert [message["role"] for message in messages] == ["system", "user"]

    assert eval_roles.apply_render(messages, "none") == messages

    rendered = eval_roles.apply_render(messages, role_render.RENDER_ID)
    assert rendered[0] == messages[0]
    assert rendered[1]["content"] != messages[1]["content"]
    assert "prepare\texecuted\t0" in rendered[1]["content"]
    assert "train\tskipped\tnull" in rendered[1]["content"]
    assert "[{" not in rendered[1]["content"]


def test_live_send_uses_rendered_messages(monkeypatch) -> None:
    record = _r9_record()
    captured: dict = {}

    def fake_chat_once(opener, *, base_url, model, messages, seed, timeout):
        captured["messages"] = messages
        captured["base_url"] = base_url
        return {
            "content": json.dumps(R9_EXPECTED, ensure_ascii=False),
            "error": None,
            "call_seconds": 1.0,
            "ttft_ms": 100.0,
            "completion_tokens": 10,
            "seed": 1,
        }

    monkeypatch.setattr(eval_roles, "_chat_once", fake_chat_once)
    samples, latency, server_seed = eval_roles.collect_samples(
        {"r9": [record]},
        stub_responses=None,
        base_url="http://127.0.0.1:9/v1",
        model="axiom-arch-slice",
        seed=1,
        timeout=1.0,
        render=role_render.RENDER_ID,
    )
    sent = captured["messages"]
    assert sent[0] == {"role": "system", "content": record["messages"][0]["content"]}
    assert "prepare\texecuted\t0" in sent[1]["content"]
    assert "[{" not in sent[1]["content"]
    assert server_seed == 1
    assert latency and latency[0]["call_seconds"] == 1.0
    # Метрики сверяются с исходным текстом записи, а не с рендером.
    assert samples["r9"][0]["user_text"] == record["messages"][1]["content"]
    assert samples["r9"][0]["content"] == json.dumps(R9_EXPECTED, ensure_ascii=False)


def test_report_carries_prompt_version_and_render_fields() -> None:
    with tempfile.TemporaryDirectory() as raw_tmp:
        tmp = Path(raw_tmp)
        golden = tmp / "golden.jsonl"
        _write_jsonl(golden, [_r9_record()])
        stub = tmp / "stub-responses.jsonl"
        _write_jsonl(
            stub,
            [{"id": R9_ID, "content": json.dumps(R9_EXPECTED, ensure_ascii=False)}],
        )

        def run(extra: list[str], out_name: str) -> dict:
            out = tmp / out_name
            code = eval_roles.main(
                [
                    "--golden",
                    str(golden),
                    "--roles",
                    "r9",
                    "--n",
                    "1",
                    "--out",
                    str(out),
                    "--stub-responses",
                    str(stub),
                    *extra,
                ]
            )
            assert code == 0
            return json.loads(out.read_text(encoding="utf-8"))

        compact = run(["--render", "compact-v1"], "compact.json")
        assert compact["prompt_version"] == "chat-v1"
        assert compact["render"] == "compact-v1"
        assert compact["render_max_chars"] == role_render.DEFAULT_MAX_CHARS == 1200
        assert compact["verdict"] == "PASS"

        default = run([], "default.json")
        assert default["prompt_version"] == "chat-v1"
        assert default["render"] == "none"
        assert default["render_max_chars"] == 1200
