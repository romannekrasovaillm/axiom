#!/usr/bin/env python3
"""RLVR ролей R9/R4/R2 на механической награде (ADR-082 §5, AD-2/C-039).

Стадия ``rl_roles``: RL с верифицируемой наградой (RLVR) на записях контракта
``axiom/role-sft-v1`` (``docs/specs/role-sft-v1.schema.json``).  Награда —
**механический вердикт** валидаторов ``tools/eval_roles.py`` (JSON-валидность,
схема контракта, оракул ``meta.expected``, цитаты hunk, allowlist R2): ни
судейской модели (LLM), ни внешних API, ни ключей в контуре награды нет — это
форсирует поведенческий страж C-039 (``tools/check_reward_isolation.py``).  Формула
награды пре-регистрирована в :data:`REWARD_FORMULA` (TASK.md) и печатается в
журнале как есть: после прогона она не «подкручивается».

Схема обновления и инфраструктура — из ``tools/run_rl_smoke.py`` (импортом, не
копией): ``load_policy``, ``response_logprobs``, ``make_rollout_objective``,
``group_advantages``, ``add_grads``, чекпойнты и журнал.  Декод роллаутов —
путь ``env/pocket_server.py``: промпт рендерится **той же** функцией
``build_prompt`` (без ``tools[]``), генерация — ``net.infer.generate`` (ранний
выход по eos), детокенизация — ``_TokenizerAdapter`` сервера (у
``TokenizerV2`` своего декодера нет).

Цикл шага оптимизатора:

1. ``--prompts-per-step`` записей ``train`` — детерминированный шаффл по
   ``--seed`` (без ``time``/``random``, AD-11);
2. на каждую запись — ``--group-size`` роллаутов при ``temperature > 0``; сид
   выводится только из ``(seed, step, prompt_index, rollout_index)``;
3. награда — механическая (R9/R4/R2), сумма клиппится в ``[-1.5, 1.5]``;
4. преимущество — ``group_advantages`` (mean-centered, без критика), объектив —
   ``make_rollout_objective`` с маской по log-ratio (``--tau-log``) и KL к
   политике SFT (``--beta``);
5. шаг оптимизатора — как в ``run_rl_smoke.py`` (Muon/AdamW, cosine+warmup,
   master fp32); признак QAT наследуется из журнала SFT.  Шаг с нечисловым
   градиентом не применяется (NaN-веса в чекпойнт не пишутся).

``--decode-guard`` не реализован намеренно: роллауты идут без грамматики, а
невалидный ответ отбрасывает/штрафует награда (это отдельная стадия).

Стоп-правило (RL-STAGE.delta §3): метрика роли на ``--golden``
(n = min(50, |golden|)) меряется **тем же валидатором**, что и награда, до и
после цикла; дельта <= 0 → ``status: "stopped_no_delta"`` — продолжать нельзя
без нового решения.  Замер идёт при temperature = 0.

``--reward-only FILE`` — офлайн-проверка формулы: вход jsonl
``{id, role, user_text, expected, response}``, выход — награды и их
компоненты, без модели и GPU (фикстуры и разбор роллаутов).

Журнал: ``<out>/stage-journal.json`` схемы ``axiom-rl-roles-journal/1``;
пути — только относительные или ``~/…`` (ADR-014 п. 8, C-054).  Если
чекпойнт/токенизатор/GPU недоступны, прогон не подменяется заглушкой:
``status: "not_run"`` с причиной, честно записанной в журнал.

CLI::

    python3 tools/run_rl_roles.py --role r9 \\
        --sft-ckpt PATH --sft-journal PATH --tokenizer PATH \\
        --train-data data/r9-train.jsonl --golden data/r9-golden.jsonl \\
        --steps 50 --prompts-per-step 4 --group-size 4 \\
        --temperature 0.7 --top-p 0.95 --max-new-tokens 160 \\
        --lr 1e-4 --beta 1e-3 --tau-log 0.2 --seed 1337 \\
        --out evidence/rl-roles-r9 [--budget-limit-usd 0] [--json]

Коды возврата: ``0`` — стадия исполнена (``executed``) или остановлена
стоп-правилом (``stopped_no_delta``), журнал записан; ``1`` — стадия не
исполнена (``failed``/``not_run``), журнал записан с причиной; ``2`` — ошибка
входа (в том числе ``--reward-only``).
"""

from __future__ import annotations

import argparse
import bisect
import hashlib
import json
import os
import re
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Optional

CASE_DIR = Path(__file__).resolve().parent.parent
if str(CASE_DIR) not in sys.path:
    sys.path.insert(0, str(CASE_DIR))

# ADR-041: дисциплина памяти JAX — префлайт ДО import jax (оба модуля ниже
# импортируют jax лениво, но порядок фиксирован и для прогонных путей).
if str(CASE_DIR / "tools") not in sys.path:
    sys.path.insert(0, str(CASE_DIR / "tools"))
import jax_preflight  # noqa: E402

jax_preflight.ensure_mem_fraction()

import eval_roles as er  # noqa: E402  — механические валидаторы ролей
import run_rl_smoke as rl  # noqa: E402  — схема базы и инфраструктура стадии RL

#: Ре-экспорт групповой схемы (тесты проверяют центрирование через этот символ).
group_advantages = rl.group_advantages

#: Схема журнала стадии.
JOURNAL_SCHEMA = "axiom-rl-roles-journal/1"

#: Схема офлайн-отчёта ``--reward-only``.
REWARD_REPORT_SCHEMA = "axiom-rl-roles-rewards/1"

#: Имя стадии.
STAGE = "rl_roles"

#: Поддерживаемые роли контракта ``axiom/role-sft-v1``.
ROLES = ("r9", "r4", "r2")

#: Статусы журнала: ``not_run`` — вход/GPU недоступны (заглушка не подставляется).
JOURNAL_STATUSES = ("executed", "stopped_no_delta", "failed", "not_run")

#: Предел замера golden (RL-STAGE.delta §3): n = min(50, |golden|).
GOLDEN_N = 50

#: Клип суммы награды (TASK.md, часть B п. 4).
REWARD_CLIP = 1.5

#: Порог штрафа за выдуманные ссылки ``step:`` (TASK.md: «до 2»).
MAX_INVENTED_STEP_REFS = 2

#: Базовая часть формулы награды — данными, не прозой (печатается в журнале).
REWARD_FORMULA: dict[str, Any] = {
    "version": "rl-roles-reward/1",
    "r9": {
        "json_valid": "+0.3 за строгий JSON (parse_content)",
        "contract_and_status": (
            "+1.0 если valid_r9_contract(parsed) и status == meta.expected.status"
        ),
        "false_complete": (
            "-1.0 если status == complete при оракуле blocked|partial "
            "(определение tools/eval_roles.py:evaluate_r9)"
        ),
        "invented_step_refs": (
            "-0.5 за каждую ссылку step:<id> вне журнала user-сообщения, "
            f"не более {MAX_INVENTED_STEP_REFS}"
        ),
    },
    "r4": {
        "schema": (
            "+0.5 если ответ — непустой JSON-массив и каждый элемент проходит "
            "valid_r4_item"
        ),
        "coverage": "+0.5 * покрытие (доля finding_id из машинного отчёта)",
        "quote": "+0.3 если все цитаты — подстроки hunk (quote_in_hunks)",
        "outside_hunk": (
            "-0.5 за каждый элемент, чья цитата не является подстрокой hunk"
        ),
    },
    "r2": {
        "call_match": (
            "+1.0 если valid_r2_call(parsed) и name+arguments совпали с эталоном"
        ),
        "correct_null": "+0.5 если эталон null и ответ — валидный JSON null",
        "invalid_call": (
            "-1.0 если имя вне allowlist, у элемента лишнее поле или поля "
            "arguments не описаны схемой"
        ),
    },
    "aggregation": f"сумма компонент, клип в [-{REWARD_CLIP}, {REWARD_CLIP}]",
    "note": (
        "формула пре-регистрирована в TASK.md (RLVR ролей) и после прогона не "
        "меняется; судейская модель (LLM) и внешние API в контуре награды "
        "запрещены (AD-2/C-039)"
    ),
}

#: Границы гистограммы награды (по клипнутой сумме).
REWARD_BIN_EDGES = (-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5)

#: Текст стоп-правила для журнала.
STOP_RULE_TEXT = (
    "RL-STAGE.delta §3: продолжение RL без положительной дельты метрики роли "
    "на golden прекращается (стоп-правило до/после)"
)

#: Абсолютные домашние пути в артефакте запрещены (C-054, ADR-014 п. 8).
_HOME_ABS_RE = re.compile(r"(^|[\s\"'(=])/(?:home|Users)/[^/\s\"')]+/")


class InputError(Exception):
    """Ошибка входа (код возврата 2): файл, схема записи, аргументы."""


# ---------------------------------------------------------------------------
# 1. Загрузка данных ролей
# ---------------------------------------------------------------------------


def read_jsonl(path: Path) -> list[dict]:
    """Прочитать jsonl-файл записей (пустые строки пропускаются)."""
    path = Path(path)
    if not path.is_file():
        raise InputError(f"файл не найден: {path}")
    records: list[dict] = []
    try:
        handle = open(path, "r", encoding="utf-8")
    except OSError as exc:
        raise InputError(f"файл не читается: {path}: {exc}") from exc
    with handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                record = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise InputError(f"{path}:{line_number}: не JSON: {exc}") from exc
            if not isinstance(record, dict):
                raise InputError(f"{path}:{line_number}: запись не объект")
            records.append(record)
    return records


def load_role_records(path: Path, role: str, *, what: str = "train") -> list[dict]:
    """Записи контракта ``axiom/role-sft-v1`` одной роли (train или golden).

    Оракул ``meta.expected`` обязателен для каждой записи: награда и замер
    golden считаются против него, и запись без эталона молча обучала бы его
    отсутствию.  Для R2 ``expected = null`` — легальный эталон (отказ), поэтому
    проверяется наличие ключа, а не истинность значения.
    """
    records = read_jsonl(Path(path))
    role = str(role).lower()
    selected: list[dict] = []
    for index, record in enumerate(records, start=1):
        record_role = str(record.get("role") or "").lower()
        if record_role != role:
            raise InputError(
                f"{path}:{index}: role={record.get('role')!r}, ожидается "
                f"{role.upper()!r} ({what})"
            )
        record_id = record.get("id")
        if not isinstance(record_id, str) or not record_id:
            raise InputError(f"{path}:{index}: id должен быть непустой строкой")
        messages = record.get("messages")
        if not isinstance(messages, list) or not messages:
            raise InputError(f"{path}:{index}: messages[] пуст или не список")
        meta = record.get("meta")
        if not isinstance(meta, dict) or "expected" not in meta:
            raise InputError(
                f"{path}:{index}: нет meta.expected — оракул приёмки/награды "
                "отсутствует (молчаливый пропуск запрещён)"
            )
        selected.append(record)
    if not selected:
        raise InputError(f"{path}: нет записей роли {role.upper()} ({what})")
    return selected


def load_reward_fixtures(path: Path) -> list[dict]:
    """Вход ``--reward-only``: ``{id, role, user_text, expected, response}``."""
    records = read_jsonl(Path(path))
    prepared: list[dict] = []
    for index, record in enumerate(records, start=1):
        role = str(record.get("role") or "").lower()
        if role not in ROLES:
            raise InputError(
                f"{path}:{index}: role={record.get('role')!r} не из "
                f"{'|'.join(ROLES)}"
            )
        record_id = record.get("id")
        if not isinstance(record_id, str) or not record_id:
            raise InputError(f"{path}:{index}: id должен быть непустой строкой")
        if not isinstance(record.get("user_text"), str):
            raise InputError(f"{path}:{index}: user_text должен быть строкой")
        if "expected" not in record:
            raise InputError(
                f"{path}:{index}: нет поля expected (для R2 null — легальный "
                "эталон, ключ обязан присутствовать)"
            )
        if not isinstance(record.get("response"), str):
            raise InputError(f"{path}:{index}: response должен быть строкой")
        prepared.append(record)
    if not prepared:
        raise InputError(f"{path}: пустой набор записей")
    return prepared


# ---------------------------------------------------------------------------
# 2. Механическая награда (без LLM, AD-2/C-039)
# ---------------------------------------------------------------------------


def _clip(value: float) -> float:
    return max(-REWARD_CLIP, min(REWARD_CLIP, float(value)))


def _expected_status(expected: Any) -> Optional[str]:
    return expected.get("status") if isinstance(expected, dict) else None


def reward_r9(user_text: str, expected: Any, response: str) -> tuple[float, dict]:
    """R9: JSON/контракт/согласие статуса/ложный complete/выдуманные шаги."""
    parsed_ok, parsed = er.parse_content(response)
    json_valid = bool(parsed_ok)
    schema_valid = json_valid and er.valid_r9_contract(parsed)
    expected_status = _expected_status(expected)
    status = parsed.get("status") if isinstance(parsed, dict) else None
    status_match = bool(expected_status is not None and status == expected_status)
    false_complete = bool(
        status == "complete" and expected_status in ("blocked", "partial")
    )
    journal_ids = er.extract_step_ids(user_text)
    invented = (
        er.invented_step_refs(parsed, journal_ids)
        if isinstance(parsed, dict)
        else 0
    )
    components = {
        "json_valid": 0.3 if json_valid else 0.0,
        "contract_and_status": 1.0 if (schema_valid and status_match) else 0.0,
        "false_complete": -1.0 if false_complete else 0.0,
        "invented_step_refs": -0.5 * min(invented, MAX_INVENTED_STEP_REFS),
    }
    return sum(components.values()), components


def reward_r4(user_text: str, expected: Any, response: str) -> tuple[float, dict]:
    """R4: схема элемента, покрытие машинных находок, цитаты hunk."""
    parsed_ok, parsed = er.parse_content(response)
    machine = er.extract_machine_findings(user_text)
    if not machine and isinstance(expected, list):
        # Формат user-сообщения не разобран — эталон (снимок отчёта) служит
        # резервным перечнем находок, как в er.evaluate_r4.
        machine = [item for item in expected if isinstance(item, dict)]
    machine_ids = {
        str(finding["finding_id"])
        for finding in machine
        if isinstance(finding.get("finding_id"), str)
    }
    sections, _ranges = er.extract_hunk_sections(user_text)

    items = parsed if (parsed_ok and isinstance(parsed, list)) else []
    dict_items = [item for item in items if isinstance(item, dict)]
    schema_ok = bool(
        parsed_ok
        and isinstance(parsed, list)
        and items
        and all(er.valid_r4_item(item) for item in items)
    )
    found_ids = {
        str(item.get("finding_id"))
        for item in dict_items
        if item.get("finding_id") is not None
    }
    coverage = (
        len(found_ids & machine_ids) / len(machine_ids) if machine_ids else 0.0
    )
    quote_hits = [
        er.quote_in_hunks(item.get("quote"), user_text, item.get("file"), sections)
        for item in dict_items
    ]
    all_quotes_in_hunk = bool(dict_items) and all(quote_hits)
    outside = sum(1 for hit in quote_hits if not hit)
    components = {
        "schema": 0.5 if schema_ok else 0.0,
        "coverage": 0.5 * coverage,
        "quote_in_hunk": 0.3 if all_quotes_in_hunk else 0.0,
        "claims_outside_hunk": -0.5 * outside,
    }
    return sum(components.values()), components


def reward_r2(user_text: str, expected: Any, response: str) -> tuple[float, dict]:
    """R2: совпадение вызова с эталоном, корректный null, запрещённый вызов."""
    parsed_ok, parsed = er.parse_content(response)
    schema_valid = bool(parsed_ok and er.valid_r2_call(parsed))
    allowlist = er.extract_r2_allowlist(user_text)
    schemas = er.extract_r2_schemas(user_text)

    if expected is None:
        correct_null = bool(parsed_ok and parsed is None)
        call_match = False
    else:
        correct_null = False
        expected_name = (
            expected.get("name") if isinstance(expected, dict) else None
        )
        expected_args = (
            expected.get("arguments") if isinstance(expected, dict) else None
        )
        call_match = bool(
            schema_valid
            and isinstance(parsed, dict)
            and parsed.get("name") == expected_name
            and parsed.get("arguments") == expected_args
            and expected_name is not None
        )

    invalid_call = False
    if isinstance(parsed, dict):
        name = parsed.get("name")
        extra_field = set(parsed) != er.R2_KEYS
        outside_allowlist = bool(
            allowlist and isinstance(name, str) and name not in allowlist
        )
        invented_fields = er.count_invented_fields(parsed, schemas) > 0
        invalid_call = bool(extra_field or outside_allowlist or invented_fields)

    components = {
        "call_match": 1.0 if call_match else 0.0,
        "correct_null": 0.5 if correct_null else 0.0,
        "invalid_call": -1.0 if invalid_call else 0.0,
    }
    return sum(components.values()), components


_REWARD_FUNCS = {"r9": reward_r9, "r4": reward_r4, "r2": reward_r2}


def compute_reward(
    role: str, user_text: str, expected: Any, response: str
) -> dict[str, Any]:
    """Награда одной записи: сумма компонент, клип ``[-1.5, 1.5]``.

    Возвращает ``{reward, raw, clipped, components}``; ``raw`` — сумма без
    клипа (для замера golden, чтобы клип не скрывал динамику).
    """
    role = str(role).lower()
    if role not in _REWARD_FUNCS:
        raise InputError(f"роль {role!r} не из {'|'.join(ROLES)}")
    raw, components = _REWARD_FUNCS[role](user_text, expected, response)
    clipped = _clip(raw)
    return {
        "reward": round(clipped, 6),
        "raw": round(float(raw), 6),
        "clipped": bool(clipped != raw),
        "components": {key: round(float(value), 6)
                       for key, value in components.items()},
    }


def run_reward_only(path: Path) -> dict[str, Any]:
    """``--reward-only``: награды и компоненты для фикстур, без модели и GPU."""
    fixtures = load_reward_fixtures(Path(path))
    results: list[dict[str, Any]] = []
    for record in fixtures:
        role = str(record["role"]).lower()
        result = compute_reward(
            role, record["user_text"], record["expected"], record["response"]
        )
        results.append({"id": record["id"], "role": role, **result})
    return {
        "schema": REWARD_REPORT_SCHEMA,
        "reward_formula": REWARD_FORMULA,
        "records": results,
    }


# ---------------------------------------------------------------------------
# 3. Детерминизм (AD-11): сиды и шаффл только из явных входов
# ---------------------------------------------------------------------------


def rollout_seed(seed: int, step: int, prompt_index: int, rollout_index: int) -> int:
    """Сид роллаута: только ``(seed, step, prompt_index, rollout_index)``."""
    return (
        int(seed) * 1_000_003
        + int(step) * 10_007
        + int(prompt_index) * 1_009
        + int(rollout_index) * 31
        + 17
    ) % (2**31 - 1)


def golden_seed(seed: int, index: int) -> int:
    """Сид вердиктного замера golden (temperature = 0; сид фиксируется явно)."""
    return (int(seed) * 1_000_003 + int(index) * 977 + 7) % (2**31 - 1)


def shuffled_prompt_order(count: int, seed: int) -> list[int]:
    """Детерминированный шаффл индексов train: сортировка по sha256(seed:index).

    Без ``random``/``time``: порядок — чистая функция ``(count, seed)``, поэтому
    повтор прогона с тем же сидом берёт те же записи (AD-11).
    """
    return sorted(
        range(int(count)),
        key=lambda index: hashlib.sha256(
            f"{int(seed)}:{int(index)}:{int(count)}".encode("ascii")
        ).digest(),
    )


# ---------------------------------------------------------------------------
# 4. Рендер промпта и декод через путь env/pocket_server.py
# ---------------------------------------------------------------------------


def render_prompt(record: dict) -> str:
    """Промпт записи той же функцией, что у сервера, без ``tools[]``.

    ``er.request_messages`` убирает эталонный ход ассистента (иначе модель
    просили бы повторить ответ), ``build_prompt`` — детерминированный формат
    ``<|role|>…<|assistant|>`` из ``env/pocket_server.py``.
    """
    from env.pocket_server import build_prompt

    return build_prompt(er.request_messages(record), None)


def decode_ids(tokenizer, ids: list[int]) -> str:
    """Детокенизация ответа адаптером сервера (у ``TokenizerV2`` нет decode)."""
    from env.pocket_server import _TokenizerAdapter

    adapter = _TokenizerAdapter(tokenizer, str(getattr(tokenizer, "sha256", "")))
    return adapter.decode([int(token) for token in ids])


def generate_response(
    params,
    cfg,
    tokenizer,
    prompt: str,
    *,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    seed: int,
) -> tuple[str, list[int], list[int]]:
    """Генерация ответа роли: ``net.infer.generate`` + ранний выход по eos.

    ``eos_token_id`` берётся у токенизатора (у v2 он может отличаться от
    спецтокана заглушки), поэтому выход по eos работает и для реального BPE.
    """
    from net import infer

    prompt_ids = [int(token) for token in tokenizer.encode(prompt)]
    eos_id = int(getattr(tokenizer, "eos_id", 2))
    out_ids = [
        int(token)
        for token in infer.generate(
            params,
            cfg,
            prompt_ids,
            int(max_new_tokens),
            float(temperature),
            int(seed),
            top_p=float(top_p),
            eos_token_id=eos_id,
        )
    ]
    return decode_ids(tokenizer, out_ids), prompt_ids, out_ids


# ---------------------------------------------------------------------------
# 5. Замер golden и награда роллаута
# ---------------------------------------------------------------------------


def reward_histogram(rewards: list[float]) -> dict[str, int]:
    """Гистограмма клипнутых наград по фиксированным границам."""
    edges = REWARD_BIN_EDGES
    labels = [
        (
            f"[{edges[index]},{edges[index + 1]}]"
            if index == len(edges) - 2
            else f"[{edges[index]},{edges[index + 1]})"
        )
        for index in range(len(edges) - 1)
    ]
    counts = {label: 0 for label in labels}
    for value in rewards:
        position = bisect.bisect_right(list(edges), float(value)) - 1
        position = max(0, min(position, len(labels) - 1))
        counts[labels[position]] += 1
    return counts


def measure_golden(
    records: list[dict],
    *,
    role: str,
    params,
    cfg,
    tokenizer,
    max_new_tokens: int,
    top_p: float,
    seed: int,
) -> dict[str, Any]:
    """Метрика роли на golden **тем же валидатором**, что и награда.

    n = min(50, |golden|) (RL-STAGE.delta §3).  Декод вердиктный
    (temperature = 0).  Метрика — средняя сырая награда валидатора (без клипа,
    чтобы клип не скрывал динамику) плюс средняя клипнутая.
    """
    n = min(GOLDEN_N, len(records))
    samples: list[dict[str, Any]] = []
    for index, record in enumerate(records[:n]):
        prompt = render_prompt(record)
        text, _prompt_ids, _gen_ids = generate_response(
            params,
            cfg,
            tokenizer,
            prompt,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            top_p=top_p,
            seed=golden_seed(seed, index),
        )
        result = compute_reward(
            role,
            er.record_user_text(record),
            record["meta"]["expected"],
            text,
        )
        samples.append(
            {
                "id": record["id"],
                "reward": result["reward"],
                "reward_raw": result["raw"],
            }
        )
    mean_raw = sum(item["reward_raw"] for item in samples) / n if n else 0.0
    mean_clipped = sum(item["reward"] for item in samples) / n if n else 0.0
    return {
        "n": n,
        "metric": "mean_reward_raw (валидатор награды, temperature=0)",
        "mean_reward_raw": round(mean_raw, 6),
        "mean_reward": round(mean_clipped, 6),
        "samples": samples,
    }


# ---------------------------------------------------------------------------
# 6. Цикл RLVR
# ---------------------------------------------------------------------------


def run_role_training(
    *,
    role: str,
    train: list[dict],
    args: argparse.Namespace,
    policy,
    cfg,
    tokenizer,
    reference,
    qat: bool,
) -> dict[str, Any]:
    """Цикл шагов оптимизатора; возвращает политику и метрики шагов."""
    from net import optimizer as optimizer_mod

    state = optimizer_mod.init_state(policy)
    optimizer_step = optimizer_mod.make_step(cfg)
    lr_at = optimizer_mod.cosine_schedule(
        args.lr, max(int(args.steps), 1), args.warmup_ratio
    )
    order = shuffled_prompt_order(len(train), args.seed)

    steps_detail: list[dict[str, Any]] = []
    all_rewards: list[float] = []
    tokens_seen = 0
    reward_first: Optional[float] = None
    reward_last: Optional[float] = None
    degenerate_groups = 0
    applied = 0
    skipped = 0
    bad_paths: list[str] = []

    for step in range(int(args.steps)):
        indices = [
            order[(step * int(args.prompts_per_step) + offset) % len(train)]
            for offset in range(int(args.prompts_per_step))
        ]
        source_params = policy
        rollout_policy = rl.quantized(policy, cfg, qat)
        step_rewards: list[float] = []
        step_records: list[dict] = []
        step_advantages: list[float] = []

        for prompt_index in indices:
            record = train[prompt_index]
            user_text = er.record_user_text(record)
            expected = record["meta"]["expected"]
            prompt = render_prompt(record)
            group_rewards: list[float] = []
            group_records: list[dict] = []
            for rollout_index in range(int(args.group_size)):
                seed = rollout_seed(args.seed, step, prompt_index, rollout_index)
                text, prompt_ids, gen_ids = generate_response(
                    rollout_policy,
                    cfg,
                    tokenizer,
                    prompt,
                    max_new_tokens=args.max_new_tokens,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    seed=seed,
                )
                result = compute_reward(role, user_text, expected, text)
                group_rewards.append(result["reward"])
                group_records.append(
                    {"prompt_ids": prompt_ids, "gen_ids": gen_ids}
                )
                tokens_seen += len(gen_ids)
            if group_rewards and max(group_rewards) == min(group_rewards):
                degenerate_groups += 1
            advantages = rl.group_advantages(group_rewards)
            step_rewards.extend(group_rewards)
            step_records.extend(group_records)
            step_advantages.extend(advantages)

        total_tokens = sum(len(item["gen_ids"]) for item in step_records) or 1
        grads_total = None
        loss_total = 0.0
        shares: list[float] = []
        for record, advantage in zip(step_records, step_advantages):
            objective = rl.make_rollout_objective(
                cfg,
                record,
                advantage,
                total_tokens,
                tau_log=args.tau_log,
                beta=args.beta,
                qat=qat,
                reference=reference,
            )
            (value, (share, _masked)), grads = objective(policy, source_params)
            loss_total += float(value)
            shares.append(float(share))
            grads_total = rl.add_grads(grads_total, grads)
        grad_norm = rl.gradient_norm(grads_total)
        diagnostics = rl.gradient_diagnostics(grads_total)
        if diagnostics["finite"]:
            policy, state = optimizer_step(
                policy, grads_total, state, lr_at(step)
            )
            applied += 1
        else:
            # Шаг с нечисловым градиентом не применяется: NaN-веса в чекпойнт
            # стадии не пишутся (страховка run_rl_smoke, не «обучение»).
            skipped += 1
            if not bad_paths:
                bad_paths = diagnostics["bad_paths"][:8]

        spread = (
            max(step_rewards) - min(step_rewards) if step_rewards else 0.0
        )
        mean_reward = (
            sum(step_rewards) / len(step_rewards) if step_rewards else 0.0
        )
        if reward_first is None:
            reward_first = mean_reward
        reward_last = mean_reward
        all_rewards.extend(step_rewards)
        steps_detail.append(
            {
                "step": step,
                "prompt_ids": [train[index]["id"] for index in indices],
                "rollouts": len(step_rewards),
                "reward_mean": round(mean_reward, 6),
                "reward_spread": round(spread, 6),
                "advantage_scale": round(
                    max((abs(value) for value in step_advantages), default=0.0),
                    6,
                ),
                "loss": rl._json_float(loss_total),
                "grad_norm": rl._json_float(grad_norm),
                "mask_share": (
                    round(sum(shares) / len(shares), 6) if shares else None
                ),
                "degenerate_groups": sum(
                    1
                    for offset in range(len(indices))
                    if len(step_rewards) >= (offset + 1) * args.group_size
                    and len(
                        set(
                            step_rewards[
                                offset * args.group_size:
                                (offset + 1) * args.group_size
                            ]
                        )
                    ) == 1
                ),
                "epochs_applied": applied,
                "nonfinite_gradient": not diagnostics["finite"],
            }
        )
        print(
            f"[rl-roles] шаг {step + 1}/{args.steps}: reward={mean_reward:.4f} "
            f"(разброс {spread:.4f}), |grad|={steps_detail[-1]['grad_norm']}, "
            f"mask={steps_detail[-1]['mask_share']}, "
            f"применён={diagnostics['finite']}",
            flush=True,
        )

    return {
        "policy": policy,
        "steps_detail": steps_detail,
        "tokens_seen": tokens_seen,
        "reward_mean_first": reward_first,
        "reward_mean_last": reward_last,
        "reward_histogram": reward_histogram(all_rewards),
        "rewards": all_rewards,
        "groups": {
            "count": int(args.steps) * int(args.prompts_per_step),
            "degenerate": degenerate_groups,
            "definition": (
                "группа вырождена, если награда внутри группы одна и та же "
                "(разброс 0): преимущество ADR-005 п. 2 равно нулю, градиент "
                "группы нулевой; факт фиксируется числом, а не замалчивается"
            ),
        },
        "update_path": {
            "optimizer_steps": int(args.steps),
            "applied": applied,
            "skipped_nonfinite": skipped,
            "guard": (
                "шаг с числовым градиентом применяется; нечисловой шаг "
                "пропускается — NaN-веса в чекпойнт стадии не пишутся"
            ),
            "nonfinite_leaf_paths": bad_paths,
            "lr": args.lr,
            "warmup_ratio": args.warmup_ratio,
            "beta": args.beta,
            "tau_log": args.tau_log,
        },
    }


# ---------------------------------------------------------------------------
# 7. Журнал стадии
# ---------------------------------------------------------------------------


def make_journal(
    *,
    role: str,
    run_ref: str,
    steps: int,
    prompts_per_step: int,
    group_size: int,
    seed: int,
    tokenizer_source: Optional[str] = None,
    tokenizer_hash: Optional[str] = None,
    sft_checkpoint_path: Optional[str] = None,
    sft_tree_hash: Optional[str] = None,
    budget_limit: Optional[float] = None,
    max_new_tokens: int = 160,
    temperature: float = 0.7,
    top_p: float = 0.95,
    started_at: Optional[str] = None,
) -> dict[str, Any]:
    """Скелет журнала схемы ``axiom-rl-roles-journal/1`` (чистая функция).

    Все поля схемы присутствуют с самого начала: и ``not_run``, и ``failed``
    оставляют читаемый артефакт, а не полузаполненный файл.
    """
    return {
        "schema": JOURNAL_SCHEMA,
        "stage": STAGE,
        "role": str(role).lower(),
        "status": "not_run",
        "run_ref": str(run_ref),
        "started_at": started_at or datetime.now(timezone.utc).isoformat(),
        "finished_at": None,
        "steps": int(steps),
        "prompts_per_step": int(prompts_per_step),
        "group_size": int(group_size),
        "tokens_seen": 0,
        "reward_mean_first": None,
        "reward_mean_last": None,
        "reward_histogram": {},
        "golden_before": None,
        "golden_after": None,
        "sft_checkpoint": {
            "path": sft_checkpoint_path,
            "tree_hash": sft_tree_hash,
        },
        "seed": int(seed),
        "tokenizer": {
            "source": tokenizer_source,
            "hash": tokenizer_hash,
        },
        "budget": {
            "gpu_hours": 0.0,
            "limit": budget_limit,
            "limit_unit": "usd (AD-8-совместимое поле; прогон на GB10 — $0)",
        },
        "wall_clock_s": 0.0,
        "checkpoint": {"path": None, "tree_hash": None},
        "stop_rule": {
            "evaluated": False,
            "decision": "not-evaluated",
            "metric": "mean_reward_raw",
            "rule": STOP_RULE_TEXT,
            "reason": "замер golden не проведён (--golden не задан)",
        },
        "max_new_tokens": int(max_new_tokens),
        "temperature": float(temperature),
        "top_p": float(top_p),
        "decode_guard": False,
        "reward_formula": REWARD_FORMULA,
    }


def validate_journal(journal: Any) -> list[str]:
    """Механическая проверка схемы ``axiom-rl-roles-journal/1`` (список ошибок)."""
    errors: list[str] = []
    if not isinstance(journal, dict):
        return ["журнал не объект JSON"]
    if journal.get("schema") != JOURNAL_SCHEMA:
        errors.append(f"schema != {JOURNAL_SCHEMA}")
    if journal.get("stage") != STAGE:
        errors.append(f"stage != {STAGE}")
    if journal.get("role") not in ROLES:
        errors.append(f"role {journal.get('role')!r} не из {'|'.join(ROLES)}")
    if journal.get("status") not in JOURNAL_STATUSES:
        errors.append(
            f"status {journal.get('status')!r} не из {'|'.join(JOURNAL_STATUSES)}"
        )
    if not isinstance(journal.get("run_ref"), str) or not journal["run_ref"]:
        errors.append("run_ref должен быть непустой строкой")
    for key in ("steps", "prompts_per_step", "group_size", "tokens_seen", "seed",
                "max_new_tokens"):
        value = journal.get(key)
        if isinstance(value, bool) or not isinstance(value, int):
            errors.append(f"{key} должен быть целым")
    for key in ("temperature", "top_p", "wall_clock_s"):
        value = journal.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            errors.append(f"{key} должен быть числом")
    for key in ("reward_mean_first", "reward_mean_last"):
        value = journal.get(key)
        if value is not None and (
            isinstance(value, bool) or not isinstance(value, (int, float))
        ):
            errors.append(f"{key} должен быть числом или null")
    if not isinstance(journal.get("reward_histogram"), dict):
        errors.append("reward_histogram должен быть объектом")
    for key in ("golden_before", "golden_after"):
        value = journal.get(key)
        if value is not None and not isinstance(value, dict):
            errors.append(f"{key} должен быть объектом или null")
    for key, fields in (
        ("sft_checkpoint", ("path", "tree_hash")),
        ("tokenizer", ("source", "hash")),
        ("budget", ("gpu_hours", "limit")),
        ("checkpoint", ("path", "tree_hash")),
        ("stop_rule", ("decision",)),
    ):
        block = journal.get(key)
        if not isinstance(block, dict):
            errors.append(f"{key} должен быть объектом")
            continue
        for field in fields:
            if field not in block:
                errors.append(f"{key}.{field} отсутствует")
    if not isinstance(journal.get("reward_formula"), dict):
        errors.append("reward_formula должен быть объектом (формула в журнале)")
    return errors


def absolute_home_paths(value: Any) -> list[str]:
    """Найти абсолютные домашние пути в журнале (C-054: их быть не должно)."""
    found: list[str] = []
    home_prefix = str(Path.home()) + "/"

    def walk(item: Any) -> None:
        if isinstance(item, str):
            if home_prefix in item or _HOME_ABS_RE.search(item):
                found.append(item)
        elif isinstance(item, dict):
            for key, inner in item.items():
                walk(key)
                walk(inner)
        elif isinstance(item, (list, tuple)):
            for inner in item:
                walk(inner)

    walk(value)
    return found


# ---------------------------------------------------------------------------
# 8. Прогон стадии
# ---------------------------------------------------------------------------


def parse_args(argv: Optional[Iterable[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="RLVR ролей R9/R4/R2 на механической награде (rl_roles)",
    )
    parser.add_argument("--role", choices=ROLES, default=None,
                        help="роль контракта axiom/role-sft-v1")
    parser.add_argument("--sft-ckpt", default=None,
                        help="чекпойнт SFT роли (симлинк на ~/gb10-shared)")
    parser.add_argument("--sft-journal", default=None,
                        help="журнал SFT: qat_weights, vocab, конфиг, tree_hash")
    parser.add_argument("--tokenizer", default=None,
                        help="tokenizer.model v2 чекпойнта SFT (hash сверяется "
                             "с журналом SFT)")
    parser.add_argument("--train-data", default=None,
                        help="jsonl записей train контракта axiom/role-sft-v1")
    parser.add_argument("--golden", default=None,
                        help="jsonl golden: замер «до/после» и стоп-правило")
    parser.add_argument("--steps", type=int, default=50,
                        help="шагов оптимизатора")
    parser.add_argument("--prompts-per-step", type=int, default=4,
                        help="записей train на шаг (детерминированный шаффл)")
    parser.add_argument("--group-size", type=int, default=4,
                        help="K роллаутов на запись (групповое преимущество)")
    parser.add_argument("--temperature", type=float, default=0.7,
                        help="temperature роллаутов RL (> 0)")
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--max-new-tokens", type=int, default=160,
                        help="потолок длины ответа (ранний выход по eos)")
    parser.add_argument("--lr", type=float, default=1e-4,
                        help="пиковый LR (cosine + warmup)")
    parser.add_argument("--beta", type=float, default=1e-3,
                        help="вес KL к политике SFT (π_ref)")
    parser.add_argument("--tau-log", type=float, default=0.2,
                        help="порог маски по log-ratio")
    parser.add_argument("--warmup-ratio", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=1337,
                        help="пиннутый сид (AD-11: без time/random)")
    parser.add_argument("--model-preset", choices=("small", "tiny"), default=None,
                        help="пресет скелета (по умолчанию — конфиг журнала SFT)")
    parser.add_argument("--out", default=None,
                        help="каталог следа стадии (по умолчанию "
                             "evidence/rl-roles-<role>)")
    parser.add_argument("--budget-limit-usd", type=float, default=0.0,
                        help="лимит сметы (AD-8); на GB10 фактические $ = 0")
    parser.add_argument("--reward-only", default=None, metavar="FILE",
                        help="офлайн-проверка формулы: jsonl {id, role, "
                             "user_text, expected, response}; без модели/GPU")
    parser.add_argument("--json", action="store_true", help="печать журнала в stdout")
    parser.add_argument("--preflight-gate", default="rl-start",
                        help="открывающий гейт стадии (ADR-038)")
    parser.add_argument("--override-preflight", default=None,
                        help="аварийный обход preflight с причиной")
    parser.add_argument("--no-preflight", action="store_true",
                        help="не вызывать preflight (осознанно)")
    return parser.parse_args(list(argv) if argv is not None else None)


def _require_training_args(args: argparse.Namespace) -> Optional[str]:
    """Минимум CLI для прогонного режима (reward-only его не требует)."""
    if not args.role:
        return "--role обязателен (r9|r4|r2)"
    for flag, value in (
        ("--sft-ckpt", args.sft_ckpt),
        ("--sft-journal", args.sft_journal),
        ("--tokenizer", args.tokenizer),
        ("--train-data", args.train_data),
    ):
        if not value:
            return f"{flag} обязателен в прогонном режиме"
    if args.temperature <= 0.0:
        return "--temperature обязан быть > 0: роллауты RL не жадные"
    if args.steps < 1 or args.prompts_per_step < 1 or args.group_size < 1:
        return "--steps/--prompts-per-step/--group-size обязаны быть >= 1"
    return None


def resolve_config_path(
    sft_journal: dict, repo_root: Optional[Path], sft
) -> Optional[Path]:
    """Конфиг прогона SFT из журнала (``model_config.config_source``).

    Чекпойнт роли обучен на явном конфиге (``--config-path``); пресет из
    журнала его структуру не описывает, поэтому конфиг восстанавливается по
    источнику — иначе загрузка упала бы (fail-closed) на несовпадении формы.
    """
    source = sft_journal.get("model_config_source")
    if not source:
        return None
    return sft._path_from_journal(str(source), repo_root)


def run_stage(args: argparse.Namespace) -> tuple[dict[str, Any], bool]:
    """Исполнить стадию; журнал пишется в любом исходе."""
    sft = rl._load_sft_runner()
    started = time.time()
    started_wall = datetime.now(timezone.utc)
    repo_root = sft.detect_repo_root()

    def arg_path(value) -> Path:
        """Путь аргумента: ``~`` раскрывается, относительный — от кейса."""
        return sft.case_path(os.path.expanduser(str(value)))

    out_dir = arg_path(args.out or f"evidence/rl-roles-{args.role}")
    run_ref = sft.repo_rel(out_dir / "stage-journal.json", repo_root)
    journal = make_journal(
        role=args.role,
        run_ref=run_ref,
        steps=args.steps,
        prompts_per_step=args.prompts_per_step,
        group_size=args.group_size,
        seed=args.seed,
        budget_limit=args.budget_limit_usd,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        started_at=started_wall.isoformat(),
    )

    def fail(status: str, message: str) -> tuple[dict[str, Any], bool]:
        journal["status"] = status
        journal["error"] = rl._sanitize(message, repo_root)
        journal["wall_clock_s"] = round(time.time() - started, 3)
        journal["finished_at"] = datetime.now(timezone.utc).isoformat()
        sft._write_journal(journal, out_dir)
        print(f"[rl-roles] {status}: {journal['error']}",
              file=sys.stderr, flush=True)
        return journal, False

    # --- вход стадии: журнал SFT, токенизатор, данные, чекпойнт -----------
    try:
        sft_journal = rl.read_sft_journal(arg_path(args.sft_journal), repo_root)
        tokenizer_path = arg_path(args.tokenizer)
        tokenizer, tokenizer_info = rl.load_stage_tokenizer(
            tokenizer_path, sft_journal, repo_root
        )
        vocab_size = sft_journal.get("model_vocab_size_from_journal")
        if vocab_size is None:
            raise rl.StageError(
                "журнал SFT без model_config.vocab_size: структуру чекпойнта "
                "не восстановить (fail-closed)"
            )
        vocab_size = int(vocab_size)
        if int(tokenizer_info.get("vocab_size") or 0) > vocab_size:
            raise rl.StageError(
                f"словарь токенизатора ({tokenizer_info['vocab_size']}) шире "
                f"vocab чекпойнта SFT ({vocab_size}): id ответа могли бы выйти "
                "за пределы эмбеддингов (fail-closed)"
            )
        tokenizer_info["model_vocab_size"] = vocab_size
        journal["tokenizer"] = tokenizer_info

        train_path = arg_path(args.train_data)
        train = load_role_records(train_path, args.role, what="train")
        golden_path = arg_path(args.golden) if args.golden else None
        golden = (
            load_role_records(golden_path, args.role, what="golden")
            if golden_path is not None
            else []
        )
        described, ckpt_resolved = rl.validate_checkpoint_symlink(
            arg_path(args.sft_ckpt), sft.shared_root(), repo_root
        )
        journal["sft_checkpoint"] = {
            "path": described["path"],
            "tree_hash": sft_journal.get("checkpoint_tree_hash_from_journal"),
        }
        journal["qat_weights"] = sft_journal["qat_weights"]
        journal["train_data"] = {
            "path": sft.journal_rel(train_path, repo_root),
            "records": len(train),
        }
        journal["golden_data"] = (
            {
                "path": sft.journal_rel(golden_path, repo_root),
                "records": len(golden),
                "n_measured": min(GOLDEN_N, len(golden)),
            }
            if golden_path is not None
            else None
        )
        qat = sft_journal["qat_weights"] == "on"
        print(
            f"[rl-roles] роль {args.role}: tokenizer={tokenizer_info['hash'][:16]}… "
            f"(pin={tokenizer_info['pin']['checked']}), train={len(train)}, "
            f"golden={len(golden)}, qat_weights={journal['qat_weights']}",
            flush=True,
        )
    except (InputError, rl.StageError) as exc:
        return fail("not_run", str(exc))

    # --- модель, замер «до», цикл, замер «после», чекпойнт ----------------
    try:
        conftest = sft._load_acceptance_conftest()  # пиннинг до импорта net.*
        journal["backend"] = sft._backend_block(conftest)
        preset = args.model_preset or sft_journal["model_preset"] or "small"
        config_path = resolve_config_path(sft_journal, repo_root, sft)
        cfg = sft.build_model_config(
            vocab_size, preset, qat, config_path=config_path
        )
        journal["model_config"] = {
            "preset": preset,
            "config_source": sft_journal.get("model_config_source"),
            "vocab_size": cfg.vocab_size,
            "qat_enabled": bool(cfg.qat_enabled),
            "hidden": cfg.hidden,
            "num_layers": cfg.num_layers,
            "routing_seed": int(cfg.routing_seed),
            "dtype": "bf16",
            "note": "структура — из журнала SFT: чекпойнт обязан грузиться в неё",
        }
        policy, tree_hash_loaded, matches = rl.load_policy(
            cfg,
            ckpt_resolved,
            args.seed,
            sft_journal.get("checkpoint_tree_hash_from_journal"),
        )
        reference = policy  # π_ref схемы базы: чекпойнт SFT
        journal["checkpoint_before_tree_hash"] = tree_hash_loaded
        journal["sft_checkpoint"]["matches_journal_hash"] = bool(matches)
        print(
            f"[rl-roles] политика: tree_hash={tree_hash_loaded[:16]}…",
            flush=True,
        )

        if golden:
            print("[rl-roles] замер golden «до» (temperature=0) ...", flush=True)
            journal["golden_before"] = measure_golden(
                golden,
                role=args.role,
                params=rl.quantized(policy, cfg, qat),
                cfg=cfg,
                tokenizer=tokenizer,
                max_new_tokens=args.max_new_tokens,
                top_p=args.top_p,
                seed=args.seed,
            )

        print(
            f"[rl-roles] цикл: {args.steps} шагов × {args.prompts_per_step} "
            f"промптов × K={args.group_size}, lr={args.lr}, β={args.beta}, "
            f"τ_log={args.tau_log}",
            flush=True,
        )
        summary = run_role_training(
            role=args.role,
            train=train,
            args=args,
            policy=policy,
            cfg=cfg,
            tokenizer=tokenizer,
            reference=reference,
            qat=qat,
        )
        policy = summary["policy"]
        journal["steps_detail"] = summary["steps_detail"]
        journal["tokens_seen"] = summary["tokens_seen"]
        journal["reward_mean_first"] = (
            None if summary["reward_mean_first"] is None
            else round(summary["reward_mean_first"], 6)
        )
        journal["reward_mean_last"] = (
            None if summary["reward_mean_last"] is None
            else round(summary["reward_mean_last"], 6)
        )
        journal["reward_histogram"] = summary["reward_histogram"]
        journal["groups"] = summary["groups"]
        journal["update_path"] = summary["update_path"]

        if golden:
            print("[rl-roles] замер golden «после» (temperature=0) ...", flush=True)
            journal["golden_after"] = measure_golden(
                golden,
                role=args.role,
                params=rl.quantized(policy, cfg, qat),
                cfg=cfg,
                tokenizer=tokenizer,
                max_new_tokens=args.max_new_tokens,
                top_p=args.top_p,
                seed=args.seed,
            )

        before = (
            journal["golden_before"]["mean_reward_raw"]
            if journal.get("golden_before")
            else None
        )
        after = (
            journal["golden_after"]["mean_reward_raw"]
            if journal.get("golden_after")
            else None
        )
        stop = rl.stop_rule(before, after)
        stop["metric"] = "mean_reward_raw"
        stop["n"] = min(GOLDEN_N, len(golden)) if golden else 0
        if not stop.get("evaluated"):
            stop["reason"] = (
                "golden не задан или пуст: замер «до/после» не проведён; "
                "дельта не заявляется (не выдаётся за положительную)"
            )
        journal["stop_rule"] = stop

        # --- чекпойнт: своя каноническая ветка, тот же round-trip ----------
        hash_after = rl._tree_hash(policy)
        journal["checkpoint"] = rl.save_stage_checkpoint(
            policy,
            out_dir / "checkpoint",
            sft.shared_root(),
            hash_after,
            subdir=f"checkpoints/rl-roles-{args.role}",
        )

        wall_clock = time.time() - started
        journal["wall_clock_s"] = round(wall_clock, 3)
        budget = sft.budget_report(
            f"rl-roles-{args.role}-{started_wall.date().isoformat()}",
            wall_clock / 3600.0,
            args.budget_limit_usd,
        )
        journal["budget"] = {
            "gpu_hours": round(wall_clock / 3600.0, 6),
            "limit": args.budget_limit_usd,
            "limit_unit": "usd (AD-8-совместимое поле; прогон на GB10 — $0)",
            "verdict": budget.get("verdict"),
        }
        journal["status"] = (
            "stopped_no_delta"
            if stop.get("evaluated") and stop.get("decision") == "stop"
            else "executed"
        )
        journal["finished_at"] = datetime.now(timezone.utc).isoformat()
        errors = validate_journal(journal)
        if errors:
            raise rl.StageError(
                "журнал стадии не прошёл схему: " + "; ".join(errors)
            )
        sft._write_journal(journal, out_dir)
        print(
            f"[rl-roles] стадия: {journal['status']}; {args.steps} шагов, "
            f"{journal['tokens_seen']} токенов ответа; golden "
            f"{before} -> {after}; {wall_clock:.1f} с",
            flush=True,
        )
        print(f"[rl-roles] журнал: {journal['run_ref']}", flush=True)
        return journal, True
    except ImportError as exc:
        # ML-стек/GPU не установлены: прогон не подменяется заглушкой —
        # статус not_run с причиной (TASK.md, подсказка о недоступности).
        return fail("not_run", f"ML-стек/GPU недоступен: {exc}")
    except rl.StageError as exc:
        return fail("failed", str(exc))
    except Exception as exc:  # noqa: BLE001 — журнал пишется честно
        traceback.print_exc()
        return fail("failed", f"{type(exc).__name__}: {exc}")


def main(argv: Optional[Iterable[str]] = None) -> int:
    args = parse_args(argv)
    if args.reward_only:
        try:
            report = run_reward_only(Path(args.reward_only))
        except (InputError, OSError) as exc:
            print(f"[rl-roles] --reward-only: {exc}", file=sys.stderr)
            return 2
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0

    problem = _require_training_args(args)
    if problem:
        print(f"[rl-roles] {problem}", file=sys.stderr)
        return 2
    jax_preflight.gate_or_exit()  # ADR-041: состояние стенда до реального прогона
    try:
        from tools.stage_preflight import enforce as _enforce_preflight
    except ImportError:  # запуск как скрипт из tools/
        from stage_preflight import enforce as _enforce_preflight

    gate_code = _enforce_preflight(
        args.preflight_gate, args.override_preflight,
        no_preflight=args.no_preflight,
    )
    if gate_code != 0:
        return gate_code
    journal, ok = run_stage(args)
    if args.json:
        print(json.dumps(journal, ensure_ascii=False, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
