#!/usr/bin/env python3
"""RLVR ролей R9/R4/R2 — алгоритмика по референсу Tinker (ADR-084, ADR-085).

Инструмент реализует алгоритмический слой совместной RL-стадии ролей:

* **преимущество** — групповое центрирование без деления на std:
  ``a_i = r_i − mean(r)`` (ADR-085 §1);
* **фильтр константных групп** (``--drop-constant-groups on``) —
  константная группа не тратит шаг, а заменяется пересэмплированием
  промпта до ``--max-group-resamples`` раз (ADR-085 §2); пересэмплирование
  детерминировано от ``(seed, step, prompt_index, attempt)`` — ни ``random``,
  ни время в сид не входят;
* **grade-then-clamp** — оценка выполняется всегда, затем при
  ``stop_reason ∈ {max_tokens, timeout}`` награда клампится ``r = min(r, 0)``;
  плоский ноль за обрезку не применяется (ADR-085 §3);
* **температура 1.0** — при ``--temperature != 1.0`` и ``--beta > 0`` прогон
  отклоняется на старте; при ``--beta 0`` отклонение допустимо и пишется
  в журнал (ADR-085 §4);
* **лосс** — клиппированное отношение ``min(ρ·a, clip(ρ, 1−ε, 1+ε)·a)``,
  ``ρ = exp(logp_new − logp_old)`` по токенам ответа; ``importance_sampling``
  оставлен только как диагностика (ADR-085 §5). ``stable_reinforce`` не
  реализуется;
* **KL в преимуществах** — при ``--beta > 0`` KL против SFT-политики
  добавляется к преимуществам как ``β·(avg_kl − per_token_kl)``; отдельного
  KL-члена лосса нет (ADR-085 §6);
* **MinViableGroup** — группа жизнеспособна, если валидных роллаутов
  (не ``parse_error``/``timeout``) ≥ ``ceil(K/2)``; шаг без жизнеспособных
  групп останавливает прогон со статусом ``no_viable_groups`` (ADR-085 §8);
* **журнал** — схема ``axiom-rl-roles-journal/2`` с путями только
  относительными или ``~/…`` (C-054).

Генерация роллаутов отделена от алгоритмики: инструмент принимает кассету
ответов ``--rollouts`` (jsonl) либо провайдера, внедряемого тестами. Это
позволяет проверять механику (преимущество, фильтр, кламп, лосс, KL,
viability, журнал) без модельного стека; шаг оптимизатора подключается
носителем ``net/`` в живом прогоне. Судейская модель (LLM) и внешние API
в контур награды не вводятся (AD-2/C-039).

Награда считается механическими валидаторами ``tools/eval_roles.py``
(``valid_r9_contract``, ``valid_r4_item``, ``valid_r2_call`` и их извлечения)
— без масштабирования награды и без судейской модели (ADR-084 §4, ADR-085 §11).

CLI::

    python3 tools/run_rl_roles.py \\
        --train data/roles/train.jsonl --golden data/roles/golden.jsonl \\
        --rollouts evidence/rl-roles/rollouts.jsonl \\
        --out evidence/rl-roles --steps 20

Код возврата: 0 — прогон исполнен (включая штатные остановки
``stopped_no_delta``/``no_viable_groups``); 1 — отказ/сбой (гейт входа,
отсутствующий вход, ошибка) — журнал пишется всегда.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

CASE_DIR = Path(__file__).resolve().parent.parent
for _entry in (str(CASE_DIR), str(CASE_DIR / "tools")):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

import eval_roles  # noqa: E402  (механические валидаторы ролей)

#: Схема журнала стадии (ADR-085 §9).
JOURNAL_SCHEMA = "axiom-rl-roles-journal/2"

#: Контракт golden/train-записей ролей.
ROLE_CONTRACT = "axiom/role-sft-v1"

SUPPORTED_ROLES: tuple[str, ...] = ("r9", "r4", "r2")

#: Классы завершения роллаута (ADR-085 §3).
STOP_REASONS: tuple[str, ...] = ("eos", "max_tokens", "parse_error", "timeout")

#: Классы, при которых награда клампится ``min(r, 0)`` (grade-then-clamp).
CLAMPED_STOP_REASONS: tuple[str, ...] = ("max_tokens", "timeout")

#: Классы, при которых роллаут невалиден для MinViableGroup.
INVALID_STOP_REASONS: tuple[str, ...] = ("parse_error", "timeout")

LOSS_FNS: tuple[str, ...] = ("clipped_is", "importance_sampling")

#: Открывающие последовательности формы контракта по роли (ADR-084 §2).
CONTRACT_OPENINGS: dict[str, tuple[str, ...]] = {
    "r9": ('{"status"',),
    "r4": ("[",),
    "r2": ('{"name"', "null"),
}

#: Стоп-правило golden: проверяется после 20 шагов (ADR-085 §10).
STOP_RULE_STEPS = 20

#: Порог гейта входа: форма контракта и дисперсия награды (ADR-084 §2).
GATE_CONTRACT_SHAPE = 0.9
GATE_REWARD_STD = 0.2
GATE_DECODE_TOKS = 90.0

#: Путь сметы стадии (AD-8/C-041).
BUDGET_PLAN = "evidence/budget/axiom-rl-roles-v1.json"

#: Фильтр абсолютных домашних путей (C-054).
_HOME_PATH_RE = re.compile(r"/home/[A-Za-z0-9_.-]+/")


class StageError(RuntimeError):
    """Прогон не исполнен: вход недопустим или инвариант нарушен."""


# ---------------------------------------------------------------------------
# Гигиена путей (C-054): относительные или ~/…, без абсолютных домашних путей
# ---------------------------------------------------------------------------


def sanitize_path(path: Any, repo_root: Optional[Path] = None) -> str:
    """Путь для журнала: от корня репозитория, либо ``~/…``, либо без дома.

    Абсолютный домашний путь не попадает в артефакт ни в каком случае:
    путь под ``$HOME`` заменяется на ``~/…``, неизвестный путь вне
    репозитория и дома лишается домашнего префикса.
    """
    raw = str(path)
    if raw.startswith("~"):
        return raw
    root = Path(repo_root).resolve() if repo_root is not None else CASE_DIR
    home = Path.home().resolve()
    candidate = Path(raw).expanduser()
    try:
        resolved = candidate.resolve()
    except OSError:  # pragma: no cover — битый путь
        resolved = candidate
    try:
        return resolved.relative_to(root).as_posix()
    except ValueError:
        pass
    try:
        return "~/" + resolved.relative_to(home).as_posix()
    except ValueError:
        pass
    return _HOME_PATH_RE.sub("~/", resolved.as_posix())


def sanitize_message(message: str) -> str:
    """Сообщение об ошибке без абсолютных домашних путей (C-054)."""
    return _HOME_PATH_RE.sub("~/", str(message))


def resolve_input(path: Any, repo_root: Path) -> Path:
    """Входной путь: ``~`` раскрывается, относительный — от корня кейса."""
    candidate = Path(str(path)).expanduser()
    return candidate if candidate.is_absolute() else (repo_root / candidate)


# ---------------------------------------------------------------------------
# Детерминизм (AD-11): пересэмплирование без random/time
# ---------------------------------------------------------------------------


def attempt_seed(seed: int, step: int, prompt_index: int, attempt: int) -> int:
    """Детерминированный сид попытки: стабильная форма ``hash((seed, step, …))``.

    ``hash()`` кортежа целых стабилен в пределах процесса, но не является
    контрактом между версиями интерпретатора; sha256 от той же четвёрки даёт
    тот же детерминизм без зависимости от ``PYTHONHASHSEED``.  Ни ``random``,
    ни время в сид не входят.
    """
    payload = f"{int(seed)}:{int(step)}:{int(prompt_index)}:{int(attempt)}"
    digest = hashlib.sha256(payload.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % (2**31 - 1)


def seeded_order(items: Sequence[Any], seed: int) -> list[Any]:
    """Порядок записей, детерминированный от ``seed`` (без ``random``)."""

    def key(item: Any) -> tuple[str, str]:
        digest = hashlib.sha256(
            f"{int(seed)}:{getattr(item, 'id', repr(item))}".encode("utf-8")
        ).hexdigest()
        return digest, str(getattr(item, "id", ""))

    return sorted(items, key=key)


def replacement_prompt(
    ordered: Sequence[Any],
    base_index: int,
    seed: int,
    step: int,
    prompt_index: int,
    attempt: int,
) -> Any:
    """Замена константной группы: другой промпт, выбранный сидом попытки."""
    if len(ordered) <= 1:
        return ordered[base_index % len(ordered)]
    rng = attempt_seed(seed, step, prompt_index, attempt)
    offset = 1 + rng % (len(ordered) - 1)
    return ordered[(base_index + offset) % len(ordered)]


# ---------------------------------------------------------------------------
# stop_reason: класс завершения по факту
# ---------------------------------------------------------------------------


def classify_stop_reason(
    content: str, *, truncated: bool = False, timed_out: bool = False
) -> str:
    """Класс завершения роллаута по факту.

    ``timeout`` — превышен бюджет; ``max_tokens`` — оборван по лимиту
    (приоритетнее разбора: оборванный JSON — следствие обрезки);
    ``parse_error`` — декод не дал валидный JSON; ``eos`` — натуральный конец.
    """
    if timed_out:
        return "timeout"
    if truncated:
        return "max_tokens"
    parsed_ok, _ = eval_roles.parse_content(content)
    return "eos" if parsed_ok else "parse_error"


# ---------------------------------------------------------------------------
# Преимущество: групповое центрирование без std (ADR-085 §1)
# ---------------------------------------------------------------------------


def group_advantages(values: Sequence[float]) -> list[float]:
    """``a_i = r_i − mean(r)``; деления на std нет (это другой алгоритм).

    Нормировка на std запрещена ADR-085 §1: масштаб шага задаёт ``--lr``,
    а в константных группах деление на std дало бы 0/0.  Контракт:
    сумма преимуществ группы равна нулю.
    """
    if not values:
        return []
    mean = sum(values) / len(values)
    return [value - mean for value in values]


def is_constant_group(rewards: Sequence[float]) -> bool:
    """Группа константна, если все награды равны (референс: ``all_same``)."""
    return bool(rewards) and all(reward == rewards[0] for reward in rewards)


# ---------------------------------------------------------------------------
# MinViableGroup (ADR-085 §8)
# ---------------------------------------------------------------------------


def min_valid_rollouts(group_size: int) -> int:
    """Порог жизнеспособности: ``ceil(K/2)`` валидных роллаутов."""
    return math.ceil(group_size / 2)


def is_viable_group(rollouts: Sequence["Rollout"]) -> bool:
    """Валидных (не ``parse_error``/``timeout``) ≥ ``ceil(K/2)``."""
    valid = sum(
        1 for rollout in rollouts if rollout.stop_reason not in INVALID_STOP_REASONS
    )
    return valid >= min_valid_rollouts(len(rollouts))


# ---------------------------------------------------------------------------
# Механическая награда ролей (ADR-084 §4): без судьи и без масштабирования
# ---------------------------------------------------------------------------


def reward_r9(
    parsed: Any, parsed_ok: bool, expected: Any, user_text: str
) -> float:
    """R9: +1 за валидный контракт и статус оракула; штрафы за дефекты.

    ``false_complete`` — −1, выдуманная ссылка ``step:<id>`` — −0.5 за штуку;
    валидная структура при неверном статусе весит не выше 0.3 (структура
    не должна весить как семантика).
    """
    if not parsed_ok or not eval_roles.valid_r9_contract(parsed):
        return 0.0
    expected_status = expected.get("status") if isinstance(expected, dict) else None
    status = parsed.get("status")
    score = 1.0 if status == expected_status else 0.3
    if status == "complete" and expected_status in ("blocked", "partial"):
        score -= 1.0
    journal_ids = eval_roles.extract_step_ids(user_text)
    score -= 0.5 * eval_roles.invented_step_refs(parsed, journal_ids)
    return round(score, 6)


def reward_r4(
    parsed: Any, parsed_ok: bool, expected: Any, user_text: str
) -> float:
    """R4: +1 за пункт с ``finding_id`` ∈ отчёт и цитатой-подстрокой hunk.

    Цитата вне hunk — −0.5; балл нормируется на число машинных находок,
    чтобы награда не росла от «много пунктов» (масштаб награды не вводится).
    """
    if not parsed_ok or not isinstance(parsed, list):
        return 0.0
    machine = eval_roles.extract_machine_findings(user_text)
    if not machine and isinstance(expected, list):
        machine = [item for item in expected if isinstance(item, dict)]
    machine_ids = {
        str(item.get("finding_id"))
        for item in machine
        if isinstance(item.get("finding_id"), str)
    }
    sections, _ranges = eval_roles.extract_hunk_sections(user_text)
    score = 0.0
    for item in parsed:
        if not isinstance(item, dict):
            continue
        quote = item.get("quote")
        quote_ok = eval_roles.quote_in_hunks(quote, user_text, item.get("file"), sections)
        item_id = item.get("finding_id")
        if (
            item_id is not None
            and str(item_id) in machine_ids
            and quote_ok
            and eval_roles.valid_r4_item(item)
        ):
            score += 1.0
        elif isinstance(quote, str) and quote and not quote_ok:
            score -= 0.5
    denominator = max(len(machine_ids), 1)
    return round(max(-1.0, min(1.0, score / denominator)), 6)


def reward_r2(
    parsed: Any, parsed_ok: bool, expected: Any, user_text: str
) -> float:
    """R2: +1 за вызов из allowlist с аргументами только из схемы.

    Корректный ``null`` там, где инструмент запрещён, — +0.5; вызов вне
    allowlist режима — −1 (fail-closed роли R2).
    """
    if not parsed_ok:
        return 0.0
    if parsed is None:
        return 0.5 if expected is None else 0.0
    if not eval_roles.valid_r2_call(parsed):
        return 0.0
    allowlist = eval_roles.extract_r2_allowlist(user_text)
    name = parsed.get("name")
    if allowlist and name not in allowlist:
        return -1.0
    schemas = eval_roles.extract_r2_schemas(user_text)
    if eval_roles.count_invented_fields(parsed, schemas) > 0:
        return 0.0
    return 1.0


def grade_content(
    role: str,
    content: str,
    expected: Any,
    user_text: str,
    stop_reason: str,
) -> tuple[float, bool]:
    """Оценка роллаута ВСЕГДА, затем grade-then-clamp по ``stop_reason``.

    При ``max_tokens``/``timeout`` награда клампится ``min(r, 0)``: модель
    не выигрывает от упора в лимит, но отрицательный сигнал сохраняется
    (плоский ноль за обрезку не применяется, ADR-085 §3).
    """
    parsed_ok, parsed = eval_roles.parse_content(content)
    if role == "r9":
        reward = reward_r9(parsed, parsed_ok, expected, user_text)
    elif role == "r4":
        reward = reward_r4(parsed, parsed_ok, expected, user_text)
    elif role == "r2":
        reward = reward_r2(parsed, parsed_ok, expected, user_text)
    else:  # pragma: no cover — роль валидируется на входе
        raise StageError(f"роль {role!r} не поддерживается")
    clamped = stop_reason in CLAMPED_STOP_REASONS
    if clamped:
        reward = min(reward, 0.0)
    return round(float(reward), 6), clamped


# ---------------------------------------------------------------------------
# Лосс: клиппированное отношение (ADR-085 §5), KL — в преимуществах (§6)
# ---------------------------------------------------------------------------


def importance_ratio(logp_new: float, logp_old: float) -> float:
    """``ρ = exp(logp_new − logp_old)`` по токену ответа."""
    return math.exp(float(logp_new) - float(logp_old))


def ratio_objective(
    ratio: float, advantage: float, *, clip_ratio: float, loss_fn: str
) -> float:
    """Объектив ``min(ρ·a, clip(ρ, 1−ε, 1+ε)·a)`` (или голый IS для диагностики)."""
    if loss_fn == "importance_sampling":
        return ratio * advantage
    if loss_fn != "clipped_is":  # pragma: no cover — валидируется на входе
        raise StageError(f"loss_fn {loss_fn!r} не поддерживается")
    clipped = min(max(ratio, 1.0 - clip_ratio), 1.0 + clip_ratio)
    return min(ratio * advantage, clipped * advantage)


def token_objective(
    logp_new: float,
    logp_old: float,
    advantage: float,
    *,
    clip_ratio: float = 0.2,
    loss_fn: str = "clipped_is",
) -> float:
    """Объектив одного токена ответа; KL-члена здесь нет и быть не должно."""
    return ratio_objective(
        importance_ratio(logp_new, logp_old), advantage,
        clip_ratio=clip_ratio, loss_fn=loss_fn,
    )


def discounted_future_sums(
    values: Sequence[float], discount: float
) -> list[float]:
    """Дисконтированные будущие суммы ``Σ_{s≥t} γ^{s−t} v_s`` (``--kl-discount``)."""
    if discount <= 0.0:
        return [float(value) for value in values]
    result = [0.0] * len(values)
    running = 0.0
    for index in range(len(values) - 1, -1, -1):
        running = float(values[index]) + discount * running
        result[index] = running
    return result


def kl_adjusted_token_advantages(
    advantage: float,
    per_token_kl: Sequence[float],
    *,
    beta: float,
    kl_discount: float = 0.0,
) -> list[float]:
    """KL в преимуществах: ``a_t = a + β·(avg_kl − kl_t)`` (ADR-085 §6).

    ``per_token_kl = logp_policy − logp_ref`` против SFT-политики; при
    ``kl_discount > 0`` используются дисконтированные будущие суммы KL.
    Отдельного KL-члена лосса нет: регуляризация направляет преимущество,
    а не глушит градиент целиком.
    """
    if beta <= 0.0 or not per_token_kl:
        return [float(advantage)] * len(per_token_kl)
    values = discounted_future_sums(per_token_kl, kl_discount)
    average = sum(values) / len(values)
    return [float(advantage) + beta * (average - value) for value in values]


def per_token_kl(
    logp_policy: Sequence[float], logp_ref: Sequence[float]
) -> list[float]:
    """Пер-токенный KL-сигнал ``logp_policy − logp_ref`` (только при равной длине)."""
    if len(logp_policy) != len(logp_ref) or not logp_policy:
        return []
    return [float(policy) - float(ref) for policy, ref in zip(logp_policy, logp_ref)]


def compute_rollout_loss(
    logp_new: Sequence[float],
    logp_old: Sequence[float],
    token_advantages: Sequence[float],
    *,
    clip_ratio: float,
    loss_fn: str,
) -> dict[str, float]:
    """Лосс роллаута по токенам ответа и диагностика ``clip_frac``.

    Возвращает ``objective_sum`` (сумма объективов; лосс = −sum/N),
    ``tokens``, ``clipped`` (токены с ρ вне коридора).  Отдельного KL-члена
    в объективе нет — KL уже сидит в ``token_advantages``.
    """
    if not (
        len(logp_new) == len(logp_old) == len(token_advantages) and len(logp_new) > 0
    ):
        return {"objective_sum": 0.0, "tokens": 0, "clipped": 0}
    objective_sum = 0.0
    clipped = 0
    for new, old, advantage in zip(logp_new, logp_old, token_advantages):
        ratio = importance_ratio(new, old)
        if not 1.0 - clip_ratio <= ratio <= 1.0 + clip_ratio:
            clipped += 1
        objective_sum += ratio_objective(
            ratio, advantage, clip_ratio=clip_ratio, loss_fn=loss_fn
        )
    return {
        "objective_sum": objective_sum,
        "tokens": len(logp_new),
        "clipped": clipped,
    }


# ---------------------------------------------------------------------------
# Записи и роллауты
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Prompt:
    """Промпт роллаута: вход роли, оракул и раскладка сообщений."""

    id: str
    role: str
    messages: tuple[dict[str, str], ...]
    user_text: str
    expected: Any


@dataclass
class RolloutSpec:
    """Сырой ответ генератора: факты завершения и токенные логи вероятностей."""

    content: str = ""
    truncated: bool = False
    timed_out: bool = False
    tokens_per_sec: Optional[float] = None
    context_tokens: Optional[int] = None
    logprobs_old: Sequence[float] = field(default_factory=tuple)
    logprobs_new: Sequence[float] = field(default_factory=tuple)
    ref_logprobs: Sequence[float] = field(default_factory=tuple)


@dataclass
class Rollout:
    """Оценённый роллаут: класс завершения, награда, преимущество."""

    prompt_id: str
    role: str
    content: str
    stop_reason: str
    expected: Any
    user_text: str
    reward: float = 0.0
    clamped: bool = False
    spec: RolloutSpec = field(default_factory=RolloutSpec)
    advantage: float = 0.0
    token_advantages: list[float] = field(default_factory=list)
    token_kls: list[float] = field(default_factory=list)

    @property
    def valid(self) -> bool:
        """Валиден для MinViableGroup: не ``parse_error``/``timeout``."""
        return self.stop_reason not in INVALID_STOP_REASONS


@dataclass
class GroupResult:
    """Итог группы промпта: попытки пересэмплирования и жизнеспособность."""

    prompt_id: str
    rollouts: list[Rollout]
    attempts: int
    constant_attempts: int
    constant: bool
    viable: bool
    clamped: int
    generated_rollouts: int


def has_contract_shape(role: str, content: str) -> bool:
    """Форма контракта роли: ``{"status"`` / ``[`` / ``{"name"`` или ``null``."""
    stripped = content.lstrip()
    return any(stripped.startswith(opening) for opening in CONTRACT_OPENINGS[role])


def load_prompts(
    path: Path, roles: Iterable[str], *, require_expected: bool = True
) -> list[Prompt]:
    """Прочитать train/golden-записи контракта ``axiom/role-sft-v1``."""
    allowed = set(roles)
    prompts: list[Prompt] = []
    for index, record in enumerate(eval_roles._read_jsonl(Path(path)), start=1):
        eval_roles._validate_record(record, f"{path}:{index}")
        role = str(record["role"]).lower()
        if role not in allowed:
            continue
        expected = record["meta"].get("expected")
        if require_expected and expected is None:
            raise eval_roles.InputError(
                f"{path}:{index}: запись {record['id']} без meta.expected — "
                "механический оракул награды отсутствует"
            )
        prompts.append(
            Prompt(
                id=str(record["id"]),
                role=role,
                messages=tuple(eval_roles.request_messages(record)),
                user_text=eval_roles.record_user_text(record),
                expected=expected,
            )
        )
    return prompts


class Provider:
    """Источник роллаутов: ``generate`` возвращает ``RolloutSpec`` на сэмпл."""

    def generate(
        self,
        prompt: Prompt,
        k: int,
        *,
        seed: int,
        step: int,
        attempt: int,
        prompt_index: int,
    ) -> list[RolloutSpec]:  # pragma: no cover — интерфейс
        raise NotImplementedError


class ZeroProvider(Provider):
    """Пустой источник: валидных роллаутов нет (честный ``no_viable_groups``)."""

    def generate(self, prompt, k, *, seed, step, attempt, prompt_index):
        return [RolloutSpec(content="") for _ in range(k)]


class CassetteProvider(Provider):
    """Кассета ответов: ``(prompt_id, attempt, sample_index) -> спецификация``.

    Если записи попытки нет, используется запись попытки 0 (поле ``attempt``
    необязательно).  Отсутствующая запись — пустой ответ (``parse_error``),
    а не подделка награды.
    """

    def __init__(self, entries: dict[tuple[str, int, int], RolloutSpec]):
        self.entries = entries

    @classmethod
    def from_jsonl(cls, path: Path) -> "CassetteProvider":
        entries: dict[tuple[str, int, int], RolloutSpec] = {}
        for index, record in enumerate(eval_roles._read_jsonl(Path(path)), start=1):
            prompt_id = record.get("prompt_id")
            if not isinstance(prompt_id, str) or not prompt_id:
                raise eval_roles.InputError(f"{path}:{index}: кассета без prompt_id")
            attempt = int(record.get("attempt", 0))
            sample_index = int(record.get("sample_index", 0))
            stop_reason = str(record.get("stop_reason", ""))
            entries[(prompt_id, attempt, sample_index)] = RolloutSpec(
                content=str(record.get("content", "")),
                truncated=bool(record.get("truncated", stop_reason == "max_tokens")),
                timed_out=bool(record.get("timed_out", stop_reason == "timeout")),
                tokens_per_sec=record.get("tokens_per_sec"),
                context_tokens=record.get("context_tokens"),
                logprobs_old=tuple(record.get("logprobs_old", ())),
                logprobs_new=tuple(record.get("logprobs_new", ())),
                ref_logprobs=tuple(record.get("ref_logprobs", ())),
            )
        return cls(entries)

    def generate(self, prompt, k, *, seed, step, attempt, prompt_index):
        specs: list[RolloutSpec] = []
        for sample_index in range(k):
            spec = self.entries.get((prompt.id, attempt, sample_index))
            if spec is None:
                spec = self.entries.get((prompt.id, 0, sample_index))
            specs.append(spec if spec is not None else RolloutSpec(content=""))
        return specs


def generate_group(
    prompt: Prompt,
    provider: Provider,
    group_size: int,
    *,
    rng_seed: int,
    step: int,
    attempt: int,
    prompt_index: int,
) -> list[Rollout]:
    """Сгенерировать и оценить группу из ``K`` роллаутов промпта."""
    specs = list(
        provider.generate(
            prompt, group_size, seed=rng_seed, step=step,
            attempt=attempt, prompt_index=prompt_index,
        )
    )
    if len(specs) < group_size:
        specs.extend(RolloutSpec(content="") for _ in range(group_size - len(specs)))
    specs = specs[:group_size]
    rollouts: list[Rollout] = []
    for spec in specs:
        stop_reason = classify_stop_reason(
            spec.content, truncated=spec.truncated, timed_out=spec.timed_out
        )
        reward, clamped = grade_content(
            prompt.role, spec.content, prompt.expected, prompt.user_text, stop_reason
        )
        kls = per_token_kl(spec.logprobs_new, spec.ref_logprobs)
        rollouts.append(
            Rollout(
                prompt_id=prompt.id,
                role=prompt.role,
                content=spec.content,
                stop_reason=stop_reason,
                expected=prompt.expected,
                user_text=prompt.user_text,
                reward=reward,
                clamped=clamped,
                spec=spec,
                token_kls=kls,
            )
        )
    return rollouts


def collect_group(
    prompt: Prompt,
    prompt_index: int,
    ordered: Sequence[Prompt],
    provider: Provider,
    args: argparse.Namespace,
    *,
    step: int,
) -> GroupResult:
    """Группа с фильтром константных наград и детерминированным пересэмплированием.

    Константная группа отбрасывается и заменяется группой другого промпта
    (до ``--max-group-resamples`` попыток).  При исчерпании попыток группа
    ``viable=false`` и в градиент не идёт.  ``--drop-constant-groups off``
    возвращает прежнее поведение: группа живёт, преимущества нулевые.
    """
    drop = args.drop_constant_groups == "on"
    max_attempt = args.max_group_resamples if drop else 0
    attempts = 0
    constant_attempts = 0
    clamped_total = 0
    generated_total = 0
    chosen = prompt
    rollouts: list[Rollout] = []
    for attempt in range(max_attempt + 1):
        if attempt > 0:
            chosen = replacement_prompt(
                ordered, prompt_index, args.seed, step, prompt_index, attempt
            )
        rng_seed = attempt_seed(args.seed, step, prompt_index, attempt)
        rollouts = generate_group(
            chosen,
            provider,
            args.group_size,
            rng_seed=rng_seed,
            step=step,
            attempt=attempt,
            prompt_index=prompt_index,
        )
        attempts += 1
        generated_total += len(rollouts)
        clamped_total += sum(1 for rollout in rollouts if rollout.clamped)
        constant = is_constant_group([rollout.reward for rollout in rollouts])
        if not constant or not drop:
            break
        constant_attempts += 1
    constant = is_constant_group([rollout.reward for rollout in rollouts])
    viable = is_viable_group(rollouts)
    if drop and constant:
        viable = False
    return GroupResult(
        prompt_id=chosen.id,
        rollouts=rollouts,
        attempts=attempts,
        constant_attempts=constant_attempts,
        constant=constant,
        viable=viable,
        clamped=clamped_total,
        generated_rollouts=generated_total,
    )


# ---------------------------------------------------------------------------
# Шаг: преимущества, KL в преимуществах, лосс
# ---------------------------------------------------------------------------


def assign_advantages(groups: Sequence[GroupResult], args: argparse.Namespace) -> list[Rollout]:
    """Преимущества жизнеспособных групп; KL входит туда же, не в лосс."""
    used: list[Rollout] = []
    for group in groups:
        if not group.viable:
            continue
        advantages = group_advantages([rollout.reward for rollout in group.rollouts])
        for rollout, advantage in zip(group.rollouts, advantages):
            rollout.advantage = advantage
            token_count = len(rollout.spec.logprobs_new)
            if rollout.token_kls:
                rollout.token_advantages = kl_adjusted_token_advantages(
                    advantage,
                    rollout.token_kls,
                    beta=args.beta,
                    kl_discount=args.kl_discount,
                )
            else:
                rollout.token_advantages = [advantage] * token_count
            used.append(rollout)
    return used


def aggregate_loss(
    rollouts: Sequence[Rollout], args: argparse.Namespace
) -> dict[str, Any]:
    """Лосс шага и диагностика: ``clip_frac``, ``kl_sample_train_mean``."""
    objective_sum = 0.0
    tokens = 0
    clipped = 0
    kl_sum = 0.0
    kl_tokens = 0
    for rollout in rollouts:
        stats = compute_rollout_loss(
            rollout.spec.logprobs_new,
            rollout.spec.logprobs_old,
            rollout.token_advantages,
            clip_ratio=args.clip_ratio,
            loss_fn=args.loss_fn,
        )
        objective_sum += stats["objective_sum"]
        tokens += stats["tokens"]
        clipped += stats["clipped"]
        kl_sum += sum(rollout.token_kls)
        kl_tokens += len(rollout.token_kls)
    return {
        "loss": round(-objective_sum / tokens, 8) if tokens else 0.0,
        "clip_frac": round(clipped / tokens, 6) if tokens else 0.0,
        "kl_sample_train_mean": round(kl_sum / kl_tokens, 8) if kl_tokens else 0.0,
        "loss_tokens": tokens,
        "clipped_tokens": clipped,
        "kl_sum": kl_sum,
        "kl_tokens": kl_tokens,
    }


def run_step(
    step: int,
    ordered: Sequence[Prompt],
    provider: Provider,
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Один шаг: группы → фильтр → viability → преимущества → лосс."""
    groups: list[GroupResult] = []
    for index in range(args.prompts_per_step):
        prompt_index = (step * args.prompts_per_step + index) % len(ordered)
        groups.append(
            collect_group(
                ordered[prompt_index],
                prompt_index,
                ordered,
                provider,
                args,
                step=step,
            )
        )
    viable_groups = [group for group in groups if group.viable]
    used = assign_advantages(groups, args) if viable_groups else []
    loss_stats = aggregate_loss(used, args)
    rewards = [rollout.reward for group in groups for rollout in group.rollouts]
    return {
        "step": step,
        "status": "ok" if viable_groups else "no_viable_groups",
        "groups": groups,
        "loss": loss_stats["loss"],
        "clip_frac": loss_stats["clip_frac"],
        "kl_sample_train_mean": loss_stats["kl_sample_train_mean"],
        "loss_tokens": loss_stats["loss_tokens"],
        "clipped_tokens": loss_stats["clipped_tokens"],
        "kl_sum": loss_stats["kl_sum"],
        "kl_tokens": loss_stats["kl_tokens"],
        "reward_mean": round(sum(rewards) / len(rewards), 6) if rewards else None,
        "rollouts_used": len(used),
        "clipped": sum(group.clamped for group in groups),
        "generated_rollouts": sum(group.generated_rollouts for group in groups),
        "generated_groups": sum(group.attempts for group in groups),
        "constant_groups": sum(group.constant_attempts for group in groups),
        "final_groups": len(groups),
        "viable_groups": len(viable_groups),
    }


# ---------------------------------------------------------------------------
# Инлайн-эвал golden и стоп-правило (ADR-085 §10)
# ---------------------------------------------------------------------------


def _role_metric(role: str, metrics: dict[str, Any]) -> float:
    """Скаляр статуса роли из метрик того же валидатора (eval_roles)."""
    if role == "r9":
        return float(metrics.get("status_match", 0.0))
    if role == "r4":
        return float(metrics.get("coverage", 0.0))
    if role == "r2":
        return float(metrics.get("tool_choice_accuracy", 0.0))
    return 0.0


def evaluate_golden(
    golden: Sequence[Prompt],
    provider: Provider,
    *,
    seed: int,
    limit: int,
    step_label: int = 0,
) -> dict[str, Any]:
    """Замер на golden тем же механическим валидатором (n = min(limit, |golden|))."""
    subset = list(golden)[: max(0, min(limit, len(golden)))]
    samples: dict[str, list[dict[str, Any]]] = {}
    for index, prompt in enumerate(subset):
        rng_seed = attempt_seed(seed, -2, index, 0)
        specs = list(
            provider.generate(
                prompt, 1, seed=rng_seed, step=-2, attempt=0, prompt_index=index
            )
        )
        spec = specs[0] if specs else RolloutSpec(content="")
        parsed_ok, _ = eval_roles.parse_content(spec.content)
        samples.setdefault(prompt.role, []).append(
            {
                "content": spec.content,
                "expected": prompt.expected,
                "user_text": prompt.user_text,
                "error": None if parsed_ok else "parse_error",
            }
        )
    roles: dict[str, Any] = {}
    weighted = 0.0
    total = 0
    json_valid = 0.0
    for role, role_samples in samples.items():
        if role == "r9":
            metrics = eval_roles.evaluate_r9(role_samples)
        elif role == "r4":
            metrics = eval_roles.evaluate_r4(role_samples)
        else:
            metrics = eval_roles.evaluate_r2(role_samples)
        roles[role] = metrics
        weighted += _role_metric(role, metrics) * len(role_samples)
        json_valid += float(metrics.get("json_valid", 0.0)) * len(role_samples)
        total += len(role_samples)
    return {
        "step": step_label,
        "n": total,
        "status_match": round(weighted / total, 6) if total else 0.0,
        "json_valid": round(json_valid / total, 6) if total else 0.0,
        "roles": roles,
    }


def golden_stop_rule(
    before: Optional[dict[str, Any]],
    after: Optional[dict[str, Any]],
    *,
    steps_executed: int,
    threshold_steps: int = STOP_RULE_STEPS,
) -> dict[str, Any]:
    """Стоп-правило: после 20 шагов дельта ``status_match`` ≤ 0 — стоп."""
    rule = (
        f"ADR-085 §10: после {threshold_steps} шагов дельта status_match на "
        "golden ≤ 0 — остановка (stopped_no_delta)"
    )
    if before is None or after is None:
        return {
            "evaluated": False,
            "decision": "not_evaluated",
            "rule": rule,
            "reason": "golden или замер golden недоступен: дельта не измерена",
        }
    delta = round(float(after["status_match"]) - float(before["status_match"]), 6)
    if steps_executed < threshold_steps:
        return {
            "evaluated": True,
            "decision": "not_applicable",
            "threshold_steps": threshold_steps,
            "steps_executed": steps_executed,
            "delta": delta,
            "rule": rule,
            "reason": f"шагов {steps_executed} < {threshold_steps}: стоп-правило не применяется",
        }
    if delta <= 0:
        return {
            "evaluated": True,
            "decision": "stop",
            "status": "stopped_no_delta",
            "threshold_steps": threshold_steps,
            "steps_executed": steps_executed,
            "delta": delta,
            "rule": rule,
            "reason": "дельта status_match не положительна после 20 шагов",
        }
    return {
        "evaluated": True,
        "decision": "continue",
        "threshold_steps": threshold_steps,
        "steps_executed": steps_executed,
        "delta": delta,
        "rule": rule,
        "reason": "дельта status_match положительна — обучение допустимо",
    }


# ---------------------------------------------------------------------------
# Гейт входа pre_rl_gate (ADR-084 §2; журнал ADR-085 §9)
# ---------------------------------------------------------------------------


def _percentile(values: Sequence[float], quantile: float) -> Optional[float]:
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil(quantile * len(ordered)))
    return float(ordered[min(rank, len(ordered)) - 1])


def compute_pre_rl_gate(
    prompts: Sequence[Prompt],
    provider: Provider,
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Замер гейта входа на пробе групп из K роллаутов (fail-closed).

    ``contract_shape`` — доля роллаутов с формой контракта роли;
    ``reward_std`` — доля проб-групп с непустой дисперсией награды;
    ``overflow_p95`` — p95 отношения контекста к ``--max-len`` (None — не измерено);
    ``decode_toks`` — медиана ток/с (None — не измерено).
    """
    probe = list(prompts)[: max(1, min(args.prompts_per_step, len(prompts)))]
    contract_hits = 0
    contract_total = 0
    non_constant = 0
    groups_total = 0
    contexts: list[float] = []
    speeds: list[float] = []
    for index, prompt in enumerate(probe):
        rng_seed = attempt_seed(args.seed, -1, index, 0)
        rollouts = generate_group(
            prompt,
            provider,
            args.group_size,
            rng_seed=rng_seed,
            step=-1,
            attempt=0,
            prompt_index=index,
        )
        groups_total += 1
        if not is_constant_group([rollout.reward for rollout in rollouts]):
            non_constant += 1
        for rollout in rollouts:
            contract_total += 1
            if has_contract_shape(prompt.role, rollout.content):
                contract_hits += 1
            if rollout.spec.context_tokens is not None:
                contexts.append(float(rollout.spec.context_tokens) / float(args.max_len))
            if rollout.spec.tokens_per_sec is not None:
                speeds.append(float(rollout.spec.tokens_per_sec))
    contract_shape = round(contract_hits / contract_total, 6) if contract_total else 0.0
    reward_std = round(non_constant / groups_total, 6) if groups_total else 0.0
    overflow_p95 = _percentile(contexts, 0.95)
    decode_toks: Optional[float] = None
    if speeds:
        ordered_speeds = sorted(speeds)
        middle = len(ordered_speeds) // 2
        if len(ordered_speeds) % 2:
            decode_toks = round(ordered_speeds[middle], 3)
        else:
            decode_toks = round(
                (ordered_speeds[middle - 1] + ordered_speeds[middle]) / 2.0, 3
            )
    passed = bool(
        contract_shape >= GATE_CONTRACT_SHAPE
        and reward_std >= GATE_REWARD_STD
        and overflow_p95 is not None
        and overflow_p95 <= 1.0
        and decode_toks is not None
        and decode_toks >= GATE_DECODE_TOKS
    )
    return {
        "contract_shape": contract_shape,
        "reward_std": reward_std,
        "overflow_p95": round(overflow_p95, 6) if overflow_p95 is not None else None,
        "decode_toks": decode_toks,
        "passed": passed,
        "thresholds": {
            "contract_shape": GATE_CONTRACT_SHAPE,
            "reward_std": GATE_REWARD_STD,
            "overflow_p95_max": 1.0,
            "decode_toks_min": GATE_DECODE_TOKS,
        },
        "definitions": (
            "contract_shape — доля проб-роллаутов с формой контракта; "
            "reward_std — доля проб-групп с непустой дисперсией награды "
            "(ADR-084 §2: ≥0.2 при группе 8); overflow_p95 — p95 "
            "контекст/max_len; decode_toks — медиана ток/с"
        ),
    }


# ---------------------------------------------------------------------------
# Журнал стадии
# ---------------------------------------------------------------------------


def budget_block(
    repo_root: Path, wall_seconds: float, limit_override: Optional[float]
) -> dict[str, Any]:
    """Смета AD-8/C-041: лимит GPU-часов и факт (офлайн — 0 GPU-ч)."""
    plan_path = repo_root / BUDGET_PLAN
    limit = limit_override
    usd_limit: Optional[float] = None
    plan_rel: Optional[str] = None
    if plan_path.is_file():
        try:
            plan = json.loads(plan_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            plan = {}
        plan_rel = BUDGET_PLAN
        if limit is None and isinstance(plan.get("gpu_hours_estimate"), (int, float)):
            limit = float(plan["gpu_hours_estimate"])
        if isinstance(plan.get("limit_usd"), (int, float)):
            usd_limit = float(plan["limit_usd"])
    if limit is None:
        limit = 1.5
    used = 0.0  # офлайн-кассета: GPU не задействован
    return {
        "plan": plan_rel,
        "gpu_hours_limit": round(float(limit), 6),
        "gpu_hours_used": used,
        "usd_limit": usd_limit,
        "wall_clock_s": round(wall_seconds, 3),
        "within_limit": used <= limit,
    }


def tokenizer_block(args: argparse.Namespace, repo_root: Path) -> dict[str, Any]:
    """Токенизатор стадии: источник и хеш (по умолчанию — net/config.json)."""
    if args.tokenizer_hash is not None:
        return {"source": "--tokenizer-hash", "hash": args.tokenizer_hash}
    tokenizer_hash = None
    config_path = repo_root / "net" / "config.json"
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
        tokenizer_hash = config.get("tokenizer_hash")
    except (OSError, json.JSONDecodeError):
        tokenizer_hash = None
    return {"source": "net/config.json:tokenizer_hash", "hash": tokenizer_hash}


def build_journal(
    args: argparse.Namespace,
    *,
    repo_root: Path,
    status: str,
    steps_executed: int,
    step_records: Sequence[dict[str, Any]],
    gate: dict[str, Any],
    golden_before: Optional[dict[str, Any]],
    golden_after: Optional[dict[str, Any]],
    golden_history: Sequence[dict[str, Any]],
    stop_rule: dict[str, Any],
    wall_seconds: float,
    error: Optional[str] = None,
) -> dict[str, Any]:
    """Собрать журнал ``axiom-rl-roles-journal/2`` с гигиеной путей (C-054)."""
    generated_groups = sum(record.get("generated_groups", 0) for record in step_records)
    constant_groups = sum(record.get("constant_groups", 0) for record in step_records)
    final_groups = sum(record.get("final_groups", 0) for record in step_records)
    viable_groups = sum(record.get("viable_groups", 0) for record in step_records)
    generated_rollouts = sum(
        record.get("generated_rollouts", 0) for record in step_records
    )
    clamped = sum(record.get("clipped", 0) for record in step_records)
    loss_tokens = sum(record.get("loss_tokens", 0) for record in step_records)
    clipped_tokens = sum(record.get("clipped_tokens", 0) for record in step_records)
    kl_sum = sum(record.get("kl_sum", 0.0) for record in step_records)
    kl_tokens = sum(record.get("kl_tokens", 0) for record in step_records)
    reward_means = [record.get("reward_mean") for record in step_records]
    reward_means = [value for value in reward_means if value is not None]

    journal: dict[str, Any] = {
        "schema": JOURNAL_SCHEMA,
        "status": status,
        "role": args.role,
        "seed": int(args.seed),
        "steps": int(steps_executed),
        "requested_steps": int(args.steps),
        "group_size": int(args.group_size),
        "prompts_per_step": int(args.prompts_per_step),
        "rollouts_total": int(steps_executed) * int(args.prompts_per_step) * int(args.group_size),
        "rollouts_planned": int(args.steps) * int(args.prompts_per_step) * int(args.group_size),
        "rollouts_generated": generated_rollouts,
        "temperature": float(args.temperature),
        "temperature_deviation": (
            {
                "temperature": float(args.temperature),
                "beta": float(args.beta),
                "note": "не-1 температура допустима только при --beta 0; "
                        "отклонение зафиксировано (ADR-085 §4)",
            }
            if abs(float(args.temperature) - 1.0) > 1e-12
            else None
        ),
        "loss_fn": args.loss_fn,
        "clip_ratio": float(args.clip_ratio),
        "beta": float(args.beta),
        "kl_discount": float(args.kl_discount),
        "drop_constant_groups": args.drop_constant_groups,
        "max_group_resamples": int(args.max_group_resamples),
        "eval_every": int(args.eval_every),
        "pre_rl_gate": gate,
        "reward_mean_first": reward_means[0] if reward_means else None,
        "reward_mean_last": reward_means[-1] if reward_means else None,
        "constant_group_share": (
            round(constant_groups / generated_groups, 6) if generated_groups else 0.0
        ),
        "clamped_share": (
            round(clamped / generated_rollouts, 6) if generated_rollouts else 0.0
        ),
        "viable_share": (
            round(viable_groups / final_groups, 6) if final_groups else 0.0
        ),
        "clip_frac": (
            round(clipped_tokens / loss_tokens, 6) if loss_tokens else 0.0
        ),
        "kl_sample_train_mean": (
            round(kl_sum / kl_tokens, 8) if kl_tokens else 0.0
        ),
        "golden_before": golden_before,
        "golden_after": golden_after,
        "golden_history": list(golden_history),
        "budget": budget_block(repo_root, wall_seconds, args.budget_gpu_hours),
        "tokenizer": tokenizer_block(args, repo_root),
        "sft_checkpoint": {
            "path": sanitize_path(args.sft_checkpoint, repo_root),
            "tree_hash": args.sft_tree_hash,
        },
        "stop_rule": stop_rule,
        "definitions": {
            "constant_group_share": (
                "константные сгенерированные группы / все сгенерированные группы "
                "(включая попытки пересэмплирования)"
            ),
            "clamped_share": (
                "роллауты с stop_reason ∈ {max_tokens, timeout} / все "
                "сгенерированные роллауты"
            ),
            "viable_share": "жизнеспособные финальные группы / финальные группы",
            "clip_frac": (
                "токены с ρ вне [1−ε, 1+ε] / токены с посчитанным лоссом"
            ),
            "kl_sample_train_mean": (
                "средний per-token KL (logp_policy − logp_ref) по токенам ответов"
            ),
            "reward_mean_first_last": (
                "средняя награда (после клампа) по роллаутам финальных групп "
                "первого/последнего шага"
            ),
            "rollouts_total": "steps × prompts_per_step × group_size (номинал)",
            "advantage": "a_i = r_i − mean(r), без деления на std (ADR-085 §1)",
            "loss": (
                "min(ρ·a, clip(ρ, 1−ε, 1+ε)·a) по токенам ответа; "
                "KL — только в преимуществах (ADR-085 §5–6)"
            ),
        },
        "step_history": [
            {
                "step": record.get("step"),
                "status": record.get("status"),
                "reward_mean": record.get("reward_mean"),
                "loss": record.get("loss"),
                "clip_frac": record.get("clip_frac"),
                "kl_sample_train_mean": record.get("kl_sample_train_mean"),
                "generated_groups": record.get("generated_groups"),
                "constant_groups": record.get("constant_groups"),
                "final_groups": record.get("final_groups"),
                "viable_groups": record.get("viable_groups"),
                "generated_rollouts": record.get("generated_rollouts"),
                "rollouts_used": record.get("rollouts_used"),
            }
            for record in step_records
        ],
        "inputs": {
            "train": sanitize_path(args.train, repo_root),
            "golden": sanitize_path(args.golden, repo_root) if args.golden else None,
            "rollouts": sanitize_path(args.rollouts, repo_root) if args.rollouts else None,
            "repo_root": sanitize_path(repo_root, repo_root),
        },
        "started_at": datetime.now(timezone.utc).isoformat(),
    }
    if error is not None:
        journal["error"] = sanitize_message(error)
    return journal


def write_journal(out_dir: Path, journal: dict[str, Any]) -> Path:
    """Атомарная запись журнала стадии."""
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "stage-journal.json"
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(journal, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temporary.replace(path)
    return path


# ---------------------------------------------------------------------------
# Прогон стадии
# ---------------------------------------------------------------------------


def run_stage(
    args: argparse.Namespace, *, provider: Optional[Provider] = None
) -> tuple[dict[str, Any], int]:
    """Исполнить стадию; журнал пишется всегда.  Возврат: (журнал, код)."""
    started = time.time()
    repo_root = Path(args.repo_root).resolve() if args.repo_root else CASE_DIR
    out_dir = resolve_input(args.out, repo_root)
    step_records: list[dict[str, Any]] = []
    golden_history: list[dict[str, Any]] = []
    golden_before: Optional[dict[str, Any]] = None
    golden_after: Optional[dict[str, Any]] = None
    status = "failed"
    error: Optional[str] = None
    gate: dict[str, Any] = {
        "contract_shape": 0.0,
        "reward_std": 0.0,
        "overflow_p95": None,
        "decode_toks": None,
        "passed": False,
        "note": "гейт не измерен",
    }
    stop_rule = golden_stop_rule(None, None, steps_executed=0)
    code = 1
    steps_executed = 0
    failure_status: Optional[str] = None

    try:
        roles = SUPPORTED_ROLES if args.role == "mix" else (args.role,)
        train_path = resolve_input(args.train, repo_root)
        if not train_path.is_file():
            raise StageError(f"train-набор не найден: {sanitize_path(train_path, repo_root)}")
        prompts = load_prompts(train_path, roles)
        if not prompts:
            raise StageError("в train-наборе нет записей выбранных ролей")
        ordered = seeded_order(prompts, args.seed)
        golden: Optional[list[Prompt]] = None
        if args.golden:
            golden_path = resolve_input(args.golden, repo_root)
            if not golden_path.is_file():
                raise StageError(
                    f"golden-набор не найден: {sanitize_path(golden_path, repo_root)}"
                )
            golden = load_prompts(golden_path, roles)
            if not golden:
                raise StageError("в golden-наборе нет записей выбранных ролей")
        if provider is None:
            if args.rollouts:
                provider = CassetteProvider.from_jsonl(
                    resolve_input(args.rollouts, repo_root)
                )
            else:
                provider = ZeroProvider()

        gate = compute_pre_rl_gate(ordered, provider, args)
        if args.preflight_gate == "on" and not gate["passed"]:
            failure_status = "gate_failed"
            raise StageError(
                "гейт входа не пройден (ADR-084 §2, fail-closed): "
                f"contract_shape={gate['contract_shape']}, "
                f"reward_std={gate['reward_std']}, "
                f"overflow_p95={gate['overflow_p95']}, "
                f"decode_toks={gate['decode_toks']}"
            )

        if golden is not None:
            golden_before = evaluate_golden(
                golden, provider, seed=args.seed, limit=args.eval_n, step_label=0
            )

        status = "ok"
        for step in range(args.steps):
            record = run_step(step, ordered, provider, args)
            step_records.append(record)
            steps_executed = step + 1
            if golden is not None and steps_executed % args.eval_every == 0:
                golden_history.append(
                    evaluate_golden(
                        golden,
                        provider,
                        seed=args.seed,
                        limit=args.eval_n,
                        step_label=steps_executed,
                    )
                )
            if record["status"] == "no_viable_groups":
                status = "no_viable_groups"
                break
        if golden is not None and (
            not golden_history or golden_history[-1]["step"] != steps_executed
        ):
            golden_history.append(
                evaluate_golden(
                    golden,
                    provider,
                    seed=args.seed,
                    limit=args.eval_n,
                    step_label=steps_executed,
                )
            )
        golden_after = golden_history[-1] if golden_history else None
        stop_rule = golden_stop_rule(
            golden_before, golden_after, steps_executed=steps_executed
        )
        if status == "ok" and stop_rule.get("decision") == "stop":
            status = "stopped_no_delta"
        code = 0
    except (StageError, eval_roles.InputError, OSError, json.JSONDecodeError) as exc:
        error = sanitize_message(str(exc))
        if status != "no_viable_groups":
            status = failure_status or ("absent" if not step_records else "failed")
        code = 1
    finally:
        journal = build_journal(
            args,
            repo_root=repo_root,
            status=status,
            steps_executed=steps_executed,
            step_records=step_records,
            gate=gate,
            golden_before=golden_before,
            golden_after=golden_after,
            golden_history=golden_history,
            stop_rule=stop_rule,
            wall_seconds=time.time() - started,
            error=error,
        )
        write_journal(out_dir, journal)
    return journal, code


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def validate_config(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """Проверки старта: конфликт KL и температуры, допустимые диапазоны."""
    if abs(float(args.temperature) - 1.0) > 1e-12 and float(args.beta) > 0.0:
        parser.error(
            "--temperature != 1.0 конфликтует с --beta > 0 (ADR-085 §4): "
            "KL-регуляризация и не-1 температура несовместимы; "
            "запустите с --beta 0 или --temperature 1.0"
        )
    if args.beta < 0.0:
        parser.error("--beta не может быть отрицательным")
    if not 0.0 <= args.kl_discount < 1.0:
        parser.error("--kl-discount должен быть в [0, 1)")
    if not 0.0 < args.clip_ratio < 1.0:
        parser.error("--clip-ratio должен быть в (0, 1)")
    if args.group_size < 1:
        parser.error("--group-size должен быть ≥ 1")
    if args.prompts_per_step < 1:
        parser.error("--prompts-per-step должен быть ≥ 1")
    if args.steps < 1:
        parser.error("--steps должен быть ≥ 1")
    if args.max_group_resamples < 0:
        parser.error("--max-group-resamples не может быть отрицательным")
    if args.eval_every < 1:
        parser.error("--eval-every должен быть ≥ 1")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="RLVR ролей R9/R4/R2: алгоритмика ADR-085 и журнал стадии"
    )
    parser.add_argument("--train", default="data/roles/train.jsonl",
                        help="train-записи контракта axiom/role-sft-v1 (jsonl)")
    parser.add_argument("--golden", default=None,
                        help="golden-набор для инлайн-эвала и стоп-правила")
    parser.add_argument("--rollouts", default=None,
                        help="кассета ответов jsonl {prompt_id, attempt, sample_index, content, …}")
    parser.add_argument("--out", default="evidence/rl-roles",
                        help="каталог журнала стадии (stage-journal.json)")
    parser.add_argument("--role", choices=("mix", "r9", "r4", "r2"), default="mix",
                        help="роль стадии; mix — совместная стадия (ADR-084 §1)")
    parser.add_argument("--group-size", type=int, default=8,
                        help="K роллаутов на промпт (ADR-085 §7)")
    parser.add_argument("--prompts-per-step", type=int, default=4,
                        help="промптов на шаг (ADR-085 §7)")
    parser.add_argument("--steps", type=int, default=20,
                        help="шагов обновления (ADR-085 §7)")
    parser.add_argument("--temperature", type=float, default=1.0,
                        help="температура роллаутов (T=1; не-1 только при --beta 0)")
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--beta", type=float, default=0.0,
                        help="вес KL в преимуществах (0 — выключен, ADR-085 §6)")
    parser.add_argument("--kl-discount", type=float, default=0.0,
                        help="дисконт будущих KL-сумм (0 — без дисконта)")
    parser.add_argument("--lr", type=float, default=1e-4, help="пиковый LR")
    parser.add_argument("--loss-fn", choices=LOSS_FNS, default="clipped_is",
                        help="объектив: clipped_is (по умолчанию) или importance_sampling")
    parser.add_argument("--clip-ratio", type=float, default=0.2,
                        help="ε клипа отношения ρ (ADR-085 §5)")
    parser.add_argument("--drop-constant-groups", choices=("on", "off"), default="on",
                        help="фильтр константных групп (ADR-085 §2)")
    parser.add_argument("--max-group-resamples", type=int, default=3,
                        help="попыток пересэмплирования константной группы")
    parser.add_argument("--eval-every", type=int, default=10,
                        help="замер golden каждые N шагов (ADR-085 §10)")
    parser.add_argument("--eval-n", type=int, default=50,
                        help="n golden-замера: min(50, |golden|)")
    parser.add_argument("--max-len", type=int, default=8192,
                        help="раскладка chat-v1: лимит контекста для overflow_p95")
    parser.add_argument("--preflight-gate", choices=("on", "off"), default="on",
                        help="гейт входа ADR-084 §2 (fail-closed по умолчанию)")
    parser.add_argument("--seed", type=int, default=1337, help="пиннутый сид (AD-11)")
    parser.add_argument("--sft-checkpoint", default="~/gb10-shared/checkpoints/sft-roles",
                        help="SFT-чекпойнт — reference KL и вход стадии")
    parser.add_argument("--sft-tree-hash", default=None,
                        help="tree_hash SFT-чекпойнта (пиннинг входа)")
    parser.add_argument("--tokenizer-hash", default=None,
                        help="хеш токенизатора (по умолчанию net/config.json)")
    parser.add_argument("--budget-gpu-hours", type=float, default=None,
                        help="лимит GPU-ч (по умолчанию — смета evidence/budget)")
    parser.add_argument("--repo-root", default=None,
                        help="корень кейса для относительных путей (по умолчанию корень репозитория)")
    parser.add_argument("--json", action="store_true", help="печать журнала в stdout")
    return parser


def parse_args(argv: Optional[Iterable[str]] = None) -> argparse.Namespace:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    validate_config(parser, args)
    return args


def main(argv: Optional[Iterable[str]] = None) -> int:
    args = parse_args(argv)
    journal, code = run_stage(args)
    if args.json:
        print(json.dumps(journal, ensure_ascii=False, indent=2))
    else:
        print(
            f"[rl-roles] status={journal.get('status')} "
            f"steps={journal.get('steps')} "
            f"constant_group_share={journal.get('constant_group_share')} "
            f"viable_share={journal.get('viable_share')} "
            f"clip_frac={journal.get('clip_frac')}"
        )
        if journal.get("error"):
            print(f"[rl-roles] error: {journal['error']}", file=sys.stderr)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
