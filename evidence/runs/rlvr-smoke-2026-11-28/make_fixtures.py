#!/usr/bin/env python3
"""CPU-фикстуры smoke-прогона RLVR-ролей (offer-45, 2026-11-28).

Синтетика ТОЛЬКО для проверки провода и схемы журнала
``axiom-rl-roles-journal/2``; это не данные обучения и не доказательство
качества роли.  Ответы кассеты детерминированы, группа из двух роллаутов
на каждый промпт содержит верный и неверный статус (непустая дисперсия
награды для гейта входа).

Файлы: train.jsonl, golden.jsonl, rollouts.jsonl, card.json.
Пути в артефактах — относительные (C-054).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIX = HERE / "fixtures"


def r9_answer(status: str) -> str:
    return json.dumps(
        {
            "status": status,
            "assumptions": [],
            "open_questions": [],
            "conflicts_with_prior_decisions": [],
        },
        ensure_ascii=False,
        separators=(",", ":"),
    )


def r9_record(record_id: str, expected_status: str) -> dict:
    return {
        "id": record_id,
        "role": "R9",
        "messages": [
            {"role": "user", "content": "Проверь журнал и верни контракт статуса."},
            {
                "role": "assistant",
                "content": r9_answer(expected_status),
                "assistant_mask": 1,
            },
        ],
        "meta": {
            "role_contract": "axiom/role-sft-v1",
            "expected": {"status": expected_status},
        },
    }


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
        encoding="utf-8",
    )


def cassette_entry(
    prompt_id: str,
    sample_index: int,
    content: str,
    *,
    logp_new: list[float],
    logp_old: list[float],
    ref_logp: list[float],
    stop_reason: str = "eos",
) -> dict:
    return {
        "prompt_id": prompt_id,
        "attempt": 0,
        "sample_index": sample_index,
        "content": content,
        "stop_reason": stop_reason,
        "truncated": False,
        "timed_out": False,
        "context_tokens": 150,
        "latency_ms": 1250.0,
        "completion_tokens": 60,
        "tokens_per_sec": 120.0,
        "seed": 1337 + sample_index,
        "finish_reason": "stop",
        "error": None,
        "logprobs_old": logp_old,
        "logprobs_new": logp_new,
        "ref_logprobs": ref_logp,
    }


def main() -> None:
    FIX.mkdir(parents=True, exist_ok=True)
    train = [
        r9_record("p0", "complete"),
        r9_record("p1", "blocked"),
        r9_record("p2", "partial"),
    ]
    golden = [
        r9_record("g0", "complete"),
        r9_record("g1", "blocked"),
        r9_record("g2", "partial"),
        r9_record("g3", "complete"),
    ]
    write_jsonl(FIX / "train.jsonl", train)
    write_jsonl(FIX / "golden.jsonl", golden)

    # Группа p0: sample 0 — верно (eos, близкий logp), sample 1 — неверный
    # статус с ρ=1.35 (вне клипа 1±0.2) → clip_frac > 0.
    # Группа p1: sample 0 — верно (blocked), sample 1 — false_complete (−0.7).
    cassette = [
        cassette_entry(
            "p0", 0, r9_answer("complete"),
            logp_new=[-0.10, -0.20], logp_old=[-0.105, -0.205],
            ref_logp=[-0.105, -0.205],
        ),
        cassette_entry(
            "p0", 1, r9_answer("blocked"),
            logp_new=[-0.10, -0.20], logp_old=[-0.40, -0.50],
            ref_logp=[-0.40, -0.50],
        ),
        cassette_entry(
            "p1", 0, r9_answer("blocked"),
            logp_new=[-0.11, -0.21], logp_old=[-0.115, -0.215],
            ref_logp=[-0.115, -0.215],
        ),
        cassette_entry(
            "p1", 1, r9_answer("complete"),
            logp_new=[-0.10, -0.20], logp_old=[-0.40, -0.50],
            ref_logp=[-0.40, -0.50],
        ),
        # p2 — редко используется (шаги 20 с prompts-per-step 1: чётные p0,
        # нечётные p1); запись добавлена, чтобы любой wrap не давал пустоту.
        cassette_entry(
            "p2", 0, r9_answer("partial"),
            logp_new=[-0.10], logp_old=[-0.105], ref_logp=[-0.105],
        ),
        cassette_entry(
            "p2", 1, r9_answer("complete"),
            logp_new=[-0.10], logp_old=[-0.30], ref_logp=[-0.30],
        ),
    ]
    # Golden: один верный ответ на каждый промпт (sample_index 0).
    for gid, status in (("g0", "complete"), ("g1", "blocked"),
                        ("g2", "partial"), ("g3", "complete")):
        cassette.append(
            cassette_entry(
                gid, 0, r9_answer(status),
                logp_new=[-0.10], logp_old=[-0.105], ref_logp=[-0.105],
            )
        )
    write_jsonl(FIX / "rollouts.jsonl", cassette)

    print("fixtures:", FIX)


if __name__ == "__main__":
    main()
