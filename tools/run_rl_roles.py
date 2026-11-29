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
* **замороженный якорь** (итерация №2, 29.11) — при ``--beta > 0`` и
  ``--optimizer on`` оптимизатор хранит ``ref_params`` — немедленную копию
  стартовой политики (SFT-чекпойнт), которая не обновляется.  Перед каждым
  обновлением ``ref_logprobs`` роллаутов шага считаются под ``ref_params``
  (та же маска, что в целевой функции: ``masked_pg`` — ``logp_raw − logZ``,
  ``clipped_is`` — как ``logp_new``) и кладутся в ``spec.ref_logprobs``;
  кассетные ``ref_logprobs`` не пересчитываются.  Журнал шага — ``ref_kl_mean``,
  шапка — ``anchor {enabled, beta, ref_tree_hash}``;
* **стоп по падению golden** (итерация №2) — ``--stop-rule-steps N``
  (default 20) заменяет константу порога, ``--stop-on-drop-tolerance X``
  (default 0.0): при ``X > 0`` падение ``status_match`` больше ``X`` на любом
  golden-замере после шага ``≥ N`` останавливает прогон статусом
  ``stopped_golden_drop``; при ``X = 0`` действует прежнее ``stopped_no_delta``;
* **MinViableGroup** — группа жизнеспособна, если валидных роллаутов
  (не ``parse_error``/``timeout``) ≥ ``ceil(K/2)``; шаг без жизнеспособных
  групп останавливает прогон со статусом ``no_viable_groups`` (ADR-085 §8);
* **журнал** — схема ``axiom-rl-roles-journal/2`` с путями только
  относительными или ``~/…`` (C-054);
* **честный on-policy** (``--provider http --reload-cmd "<шаблон>"``) —
  после каждого шага оптимизатора чекпойнт политики сохраняется, шаблон
  перезагружает фасад с подстановкой ``{ckpt}``, стадия ждёт ``/health``
  ``status: ok``, шлёт тёплый запрос и сверяет 16-символьный префикс
  ``tree_hash`` фасада с ``tree_hash_after`` оптимизатора
  (``reload_mismatch`` — fail-closed).  Журнал помечает ``on_policy: true``;
  ``--provider http`` без ``--reload-cmd`` при шаге оптимизатора —
  ``on_policy: false`` и предупреждение ``off_policy_rollouts``;
* **объектив** ``--objective {clipped_is,masked_pg}`` — ``masked_pg`` даёт
  точный policy gradient политики «модель × грамматика»
  ``π(a|s) = exp(z_a)/Σ_{b∈allowed(s)} exp(z_b)``: маска ``allowed`` —
  реплика грамматики фасада по префиксу из ``env/pocket_server.py``,
  лосс ``−(1/N) Σ A·(logp_raw − logZ_allowed)``, один шаг на батч
  (``logp_ratio_identity``); golden-оценка идёт ``--eval-temperature``.

Генерация роллаутов отделена от алгоритмики: инструмент принимает кассету
ответов ``--rollouts`` (jsonl), HTTP-провайдер ``--base-url`` (фасад
``env.pocket_server``, OpenAI-совместимый ``POST /v1/chat/completions``) либо
провайдера, внедряемого тестами. Это позволяет проверять механику
(преимущество, фильтр, кламп, лосс, KL, viability, журнал) без модельного
стека. Судейская модель (LLM) и внешние API в контур награды не вводятся
(AD-2/C-039).

Шаг оптимизатора (``--optimizer on``) реализован поверх носителя ``net/``:
параметры — :func:`net.model.init_params`, лог-вероятности ответа —
:func:`net.model.forward` (та же модель, не копия), обновление —
:func:`net.optimizer.make_step`, чекпойнт — :mod:`net.checkpoint` (orbax +
``tree_hash``).  Алгоритмический слой не импортирует ``jax`` на уровне
модуля: импорт ленивый, внутри :class:`JaxPolicyBackend`, поэтому кассетные
прогоны и тесты награды идут без ML-стека.  Батч шага принимает
``prompt_ids``/``response_ids`` (кассета или провайдер); без них шаг
fail-closed (``optimizer_no_token_ids``), а не «тихий ноль».

Награда считается механическими валидаторами ``tools/eval_roles.py``
(``valid_r9_contract``, ``valid_r4_item``, ``valid_r2_call`` и их извлечения)
— без масштабирования награды и без судейской модели (ADR-084 §4, ADR-085 §11).

**Блок мысли** (``--think-budget N``, ADR-086; 0 — выключено) — перед
валидатором награды тот же срез ``tools/role_think.py``, что у фасада и
эвала: проверяется ``contract_text``, незакрытая мысль даёт штраф −1,0,
закрытая сверх бюджета — −0,5; остальная награда роли не меняется.
``stop_reason``/гейт входа считаются по тому же срезу.  При ``N=0``
поведение прежнее, поля режима мысли в журнал не добавляются.

CLI::

    python3 tools/run_rl_roles.py \\
        --train data/roles/train.jsonl --golden data/roles/golden.jsonl \\
        --rollouts evidence/rl-roles/rollouts.jsonl \\
        --out evidence/rl-roles --steps 20

Код возврата: 0 — прогон исполнен (включая штатные остановки
``stopped_no_delta``/``stopped_golden_drop``/``no_viable_groups``); 1 —
отказ/сбой (гейт входа, отсутствующий вход, ошибка) — журнал пишется всегда.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import re
import shlex
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

CASE_DIR = Path(__file__).resolve().parent.parent
for _entry in (str(CASE_DIR), str(CASE_DIR / "tools")):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

import eval_roles  # noqa: E402  (механические валидаторы ролей)
import run_journal  # noqa: E402  (журнал прогона journal.json, W2-1)
import role_think  # noqa: E402  (единый срез блока мысли, ADR-086)

#: Тот же объект функции среза, что у фасада и эвала (миссия W2-3 п. 4).
strip_think = role_think.strip_think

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

#: Объективы шага: ``clipped_is`` — прежнее поведение (отношение ρ), ``masked_pg``
#: — точный policy gradient политики «модель × грамматика»
#: ``π(a|s) = exp(z_a) / Σ_{b∈allowed(s)} exp(z_b)`` (честный on-policy режим).
OBJECTIVES: tuple[str, ...] = ("clipped_is", "masked_pg")

#: Открывающие последовательности формы контракта по роли (ADR-084 §2).
CONTRACT_OPENINGS: dict[str, tuple[str, ...]] = {
    "r9": ('{"status"',),
    "r4": ("[",),
    "r2": ('{"name"', "null"),
}

#: Дефолт ``--stop-rule-steps``: стоп-правило golden проверяется после
#: 20 шагов (ADR-085 §10); флаг заменяет константу.
STOP_RULE_STEPS = 20

#: Дефолт ``--stop-on-drop-tolerance``: 0.0 — прежнее правило
#: ``stopped_no_delta`` (дельта ≤ 0 после порога), > 0 — стоп по падению
#: golden ``stopped_golden_drop`` (итерация №2, 29.11).
STOP_ON_DROP_TOLERANCE = 0.0

#: Порог гейта входа: форма контракта и дисперсия награды (ADR-084 §2).
GATE_CONTRACT_SHAPE = 0.9
GATE_REWARD_STD = 0.2

#: Справочный порог прежней версии гейта (90 ток/с): версия 2 (ADR-084
#: поправка №2) его не проверяет — ``decode_toks`` остаётся в отчёте
#: справкой, а вердикт несёт бюджет времени кассеты.
GATE_DECODE_TOKS = 90.0

#: Пятая метрика гейта входа (ADR-084 §2; критичная находка F1 приёмки
#: 28.11): доля роллаутов пробы с валидным JSON контракта роли — порог 0,2.
GATE_JSON_VALID = 0.2

#: Бюджет времени кассеты, ч (ADR-084 поправка №2, решение владельца 29.11):
#: ``steps × prompts_per_step × group_size × p95(время роллаута) ≤ 2 GPU-ч``.
GATE_CASSETTE_HOURS = 2.0

#: Путь сметы стадии (AD-8/C-041).
BUDGET_PLAN = "evidence/budget/axiom-rl-roles-v1.json"

#: Схема чекпойнта политики RLVR (orbax; params + optimizer state + meta).
POLICY_CHECKPOINT_SCHEMA = "axiom-policy-checkpoint/1"

#: Конфиг носителя по умолчанию — та же модель, что у SFT-стадии.
DEFAULT_MODEL_CONFIG = "net/config-arch195m.json"

#: Дефолты HTTP-провайдера (фасад env.pocket_server).
DEFAULT_HTTP_TIMEOUT_S = 120.0

#: Таймаут перезагрузки фасада (команда и ожидание /health), с.
DEFAULT_RELOAD_TIMEOUT_S = 900.0

#: Период полла /health при перезагрузке фасада, с.
HEALTH_POLL_INTERVAL_S = 0.25

#: Схема контракта ролей по умолчанию (та же, что у фасада).
DEFAULT_ROLE_SCHEMA = "docs/specs/role-sft-v1.schema.json"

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


def health_url(base_url: str) -> str:
    """``/health`` фасада из OpenAI-совместимого ``base_url`` (…/v1)."""
    root = str(base_url).rstrip("/")
    if root.endswith("/v1"):
        root = root[: -len("/v1")]
    return root + "/health"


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
    content: str,
    *,
    truncated: bool = False,
    timed_out: bool = False,
    think_budget: int = 0,
    think_tokenizer: Optional[Any] = None,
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
    contract_text = content
    if int(think_budget) > 0:
        slice_ = strip_think(content, tokenizer=think_tokenizer)
        if slice_.thought is not None:
            contract_text = slice_.contract_text
    parsed_ok, _ = eval_roles.parse_content(contract_text)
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
    think_budget: int = 0,
    think_tokenizer: Optional[Any] = None,
) -> tuple[float, bool]:
    """Оценка роллаута ВСЕГДА, затем grade-then-clamp по ``stop_reason``.

    При ``max_tokens``/``timeout`` награда клампится ``min(r, 0)``: модель
    не выигрывает от упора в лимит, но отрицательный сигнал сохраняется
    (плоский ноль за обрезку не применяется, ADR-085 §3).
    """
    budget = int(think_budget)
    contract_text = content
    think_penalty = 0.0
    if budget > 0:
        slice_ = strip_think(content, tokenizer=think_tokenizer)
        if slice_.thought is not None:
            contract_text = slice_.contract_text
            if not slice_.closed:
                # ADR-086 п. 7а: закрытость обязательна.  Контракта после
                # незакрытого маркера нет — штраф поверх нулевой базы.
                think_penalty = role_think.THINK_PENALTY_UNCLOSED
            elif int(slice_.think_tokens) > budget:
                think_penalty = role_think.THINK_PENALTY_OVER_BUDGET
    parsed_ok, parsed = eval_roles.parse_content(contract_text)
    if role == "r9":
        reward = reward_r9(parsed, parsed_ok, expected, user_text)
    elif role == "r4":
        reward = reward_r4(parsed, parsed_ok, expected, user_text)
    elif role == "r2":
        reward = reward_r2(parsed, parsed_ok, expected, user_text)
    else:  # pragma: no cover — роль валидируется на входе
        raise StageError(f"роль {role!r} не поддерживается")
    reward = round(float(reward) + think_penalty, 6)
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
    """Промпт роллаута: вход роли, оракул и раскладка сообщений.

    ``prompt_ids``/``response_ids`` — тензорные идентификаторы для шага
    оптимизатора (кассета или провайдер).  Пустые значения — данные без
    токенов: шаг оптимизатора такой роллаут не берёт (и честно пишет это в
    журнал), награда и алгоритмика при этом работают как прежде.
    """

    id: str
    role: str
    messages: tuple[dict[str, str], ...]
    user_text: str
    expected: Any
    prompt_ids: tuple[int, ...] = ()
    response_ids: tuple[int, ...] = ()


@dataclass
class RolloutSpec:
    """Сырой ответ генератора: факты завершения и токенные логи вероятностей."""

    content: str = ""
    truncated: bool = False
    timed_out: bool = False
    tokens_per_sec: Optional[float] = None
    latency_ms: Optional[float] = None
    context_tokens: Optional[int] = None
    logprobs_old: Sequence[float] = field(default_factory=tuple)
    logprobs_new: Sequence[float] = field(default_factory=tuple)
    ref_logprobs: Sequence[float] = field(default_factory=tuple)
    prompt_ids: Sequence[int] = field(default_factory=tuple)
    response_ids: Sequence[int] = field(default_factory=tuple)
    error: Optional[str] = None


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


def _contract_text_for_reward(
    content: str,
    think_budget: int,
    think_tokenizer: Optional[Any] = None,
) -> str:
    """Срез мысли перед механическим валидатором (ADR-086, единая функция)."""
    if int(think_budget) <= 0:
        return content
    slice_ = strip_think(content, tokenizer=think_tokenizer)
    if slice_.thought is None:
        return content
    return slice_.contract_text


def has_contract_shape(
    role: str,
    content: str,
    *,
    think_budget: int = 0,
    think_tokenizer: Optional[Any] = None,
) -> bool:
    """Форма контракта роли: ``{"status"`` / ``[`` / ``{"name"`` или ``null``."""
    stripped = _contract_text_for_reward(
        content, think_budget, think_tokenizer
    ).lstrip()
    return any(stripped.startswith(opening) for opening in CONTRACT_OPENINGS[role])


def is_role_json_valid(
    role: str,
    content: str,
    *,
    think_budget: int = 0,
    think_tokenizer: Optional[Any] = None,
) -> bool:
    """Валидный JSON контракта роли — тот же разбор, что в награде роли.

    ``eval_roles.parse_content`` (строгий JSON и ничего вокруг) плюс допуск
    контракта роли, которым живёт механическая награда: r9 — полный
    ``valid_r9_contract``, r4 — список пунктов, r2 — ``null`` или
    ``valid_r2_call``.  Скелет ``{"status":{"status":{`` форму контракта
    проходит (``has_contract_shape`` — префикс), но здесь даёт False.
    """
    parsed_ok, parsed = eval_roles.parse_content(
        _contract_text_for_reward(content, think_budget, think_tokenizer)
    )
    if not parsed_ok:
        return False
    if role == "r9":
        return bool(eval_roles.valid_r9_contract(parsed))
    if role == "r4":
        return isinstance(parsed, list)
    if role == "r2":
        return bool(eval_roles.valid_r2_call(parsed))
    return False  # pragma: no cover — роль валидируется на входе


def _int_tuple(value: Any, *, source: str) -> tuple[int, ...]:
    """Токенные идентификаторы записи: целые без bool, пустое — пустой кортеж."""
    if value is None:
        return ()
    if isinstance(value, (str, bytes)):
        raise eval_roles.InputError(f"{source}: ожидается список целых id, получена строка")
    try:
        items = list(value)
    except TypeError as exc:
        raise eval_roles.InputError(
            f"{source}: ожидается список целых id, получено {type(value).__name__}"
        ) from exc
    result: list[int] = []
    for item in items:
        if isinstance(item, bool) or not isinstance(item, int):
            raise eval_roles.InputError(
                f"{source}: id токена должен быть целым, получено {item!r}"
            )
        result.append(int(item))
    return tuple(result)


def _optional_float(value: Any) -> Optional[float]:
    """Число из записи или ``None`` (без догадок и без падения)."""
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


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
        prompt_ids = _int_tuple(
            record.get("prompt_ids", record["meta"].get("prompt_ids")),
            source=f"{path}:{index}:prompt_ids",
        )
        response_ids = _int_tuple(
            record.get(
                "response_ids",
                record["meta"].get("response_ids", record["meta"].get("gen_ids")),
            ),
            source=f"{path}:{index}:response_ids",
        )
        prompts.append(
            Prompt(
                id=str(record["id"]),
                role=role,
                messages=tuple(eval_roles.request_messages(record)),
                user_text=eval_roles.record_user_text(record),
                expected=expected,
                prompt_ids=prompt_ids,
                response_ids=response_ids,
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
                tokens_per_sec=_optional_float(record.get("tokens_per_sec")),
                latency_ms=_optional_float(record.get("latency_ms")),
                context_tokens=record.get("context_tokens"),
                logprobs_old=tuple(record.get("logprobs_old", ())),
                logprobs_new=tuple(record.get("logprobs_new", ())),
                ref_logprobs=tuple(record.get("ref_logprobs", ())),
                prompt_ids=_int_tuple(
                    record.get("prompt_ids"),
                    source=f"{path}:{index}:prompt_ids",
                ),
                response_ids=_int_tuple(
                    record.get("response_ids", record.get("gen_ids")),
                    source=f"{path}:{index}:response_ids",
                ),
                error=(
                    None if record.get("error") is None
                    else str(record.get("error"))
                ),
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


class HTTPProvider(Provider):
    """Живой провайдер: OpenAI-совместимый фасад ``env.pocket_server``.

    Один ``POST {base_url}/chat/completions`` на сэмпл (контракт фасада:
    ``messages``, ``temperature``, ``top_p``, ``max_tokens``, ``seed``).
    Клиент — ``urllib`` из стандартной библиотеки: алгоритмический слой не
    тянет ``jax``/``requests``.  Ответ даёт текст и факты завершения; если
    сервер вернёт нестандартные ``prompt_ids``/``response_ids`` (или
    ``gen_ids``), они попадают в :class:`RolloutSpec` и шаг оптимизатора
    может обновлять веса.  Без токенных id шаг честно отказывает
    (``optimizer_no_token_ids``), а не выдаёт ноль за обучение.

    Режим ``masked_pg`` (честный on-policy): сэмплер роллаутов —
    ``temperature=1.0``, ``top_p=1.0`` (маска грамматики внутри фасада);
    ``/health``/прогрев используются перезагрузкой фасада после шага, а
    golden-клоны (``with_eval_temperature``) берут ``--eval-temperature``
    при том же ``top_p=1.0``.
    """

    def __init__(
        self,
        base_url: str,
        *,
        model: str = "axiom",
        timeout: float = DEFAULT_HTTP_TIMEOUT_S,
        max_new_tokens: int = 160,
        temperature: float = 1.0,
        top_p: float = 0.95,
        masked_pg: bool = False,
        eval_sampling: bool = False,
        opener: Optional[urllib.request.OpenerDirector] = None,
    ) -> None:
        self.base_url = str(base_url).rstrip("/")
        self.model = str(model)
        self.timeout = float(timeout)
        self.max_new_tokens = int(max_new_tokens)
        self.temperature = float(temperature)
        self.top_p = float(top_p)
        #: ``masked_pg``: сэмплер политики «модель × грамматика» — top_p 1.0
        #: принудительно (T=1 ставит стадия при сборке провайдера).
        self.masked_pg = bool(masked_pg)
        #: Golden-оценка: температура замера (``--eval-temperature``), а не
        #: роллаута; top_p=1.0 при ``masked_pg`` сохраняется.
        self.eval_sampling = bool(eval_sampling)
        self.opener = opener or urllib.request.build_opener()

    def _sampling_params(self) -> tuple[float, float]:
        """Фактические ``(temperature, top_p)`` запроса сэмплирования."""
        if self.masked_pg and not self.eval_sampling:
            return 1.0, 1.0
        return float(self.temperature), (1.0 if self.masked_pg else float(self.top_p))

    def with_eval_temperature(self, temperature: float) -> "HTTPProvider":
        """Клон для golden-оценки: температура замера, top_p сэмплера."""
        return HTTPProvider(
            self.base_url,
            model=self.model,
            timeout=self.timeout,
            max_new_tokens=self.max_new_tokens,
            temperature=float(temperature),
            top_p=self.top_p,
            masked_pg=self.masked_pg,
            eval_sampling=True,
            opener=self.opener,
        )

    def _request_seed(self, seed: int, sample_index: int) -> int:
        """Сид сэмпла: детерминированный, без времени и ``random``."""
        return (int(seed) + 7919 * int(sample_index)) % (2**31 - 1)

    def fetch_health(self, timeout: Optional[float] = None) -> dict[str, Any]:
        """GET ``/health`` без исключений: ``{"error": …}`` при недоступности."""
        url = health_url(self.base_url)
        request = urllib.request.Request(url, method="GET")
        wait = self.timeout if timeout is None else float(timeout)
        try:
            with self.opener.open(request, timeout=wait) as response:
                raw = response.read()
        except urllib.error.HTTPError as exc:
            try:
                detail = exc.read().decode("utf-8", errors="replace")[:300]
            except OSError:
                detail = ""
            return {"error": f"HTTP {exc.code}: {detail}".strip()}
        except (socket.timeout, TimeoutError) as exc:
            return {"error": f"timeout: {exc}"}
        except urllib.error.URLError as exc:
            return {"error": f"{type(exc).__name__}: {exc.reason}"}
        except OSError as exc:
            return {"error": f"{type(exc).__name__}: {exc}"}
        try:
            body = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            return {"error": f"ответ /health не JSON: {exc}"}
        if not isinstance(body, dict):
            return {"error": "/health вернул не объект"}
        return body

    def wait_health(
        self, timeout: float, *, require_tree_hash: bool = False
    ) -> dict[str, Any]:
        """Полл ``/health`` до ``status: ok`` (и ``tree_hash``, если нужно).

        Таймаут — тот же, что у команды перезагрузки; неготовность фасада
        после перезагрузки — ``StageError('reload_failed')`` (fail-closed).
        """
        deadline = time.monotonic() + float(timeout)
        last: dict[str, Any] = {}
        while True:
            remaining = max(1.0, deadline - time.monotonic())
            last = self.fetch_health(timeout=min(self.timeout, remaining))
            ready = last.get("status") == "ok"
            if require_tree_hash:
                ready = ready and last.get("tree_hash") is not None
            if ready:
                return last
            if time.monotonic() >= deadline:
                reason = last.get("error") or json.dumps(
                    {
                        key: last.get(key)
                        for key in ("status", "loaded", "tree_hash")
                    },
                    ensure_ascii=False,
                )
                raise StageError(
                    f"reload_failed: /health не готов за {float(timeout)} с: "
                    + sanitize_message(str(reason))
                )
            time.sleep(min(HEALTH_POLL_INTERVAL_S, max(0.0, deadline - time.monotonic())))

    def warmup(self, timeout: Optional[float] = None) -> float:
        """Тёплый запрос после перезагрузки: ``max_tokens=1``, T=0.

        Возвращает секунды прогрева; отказ прогрева — ``reload_failed``
        (роллауты следующего шага не должны идти на неготовый фасад).
        """
        url = self.base_url + "/chat/completions"
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": "warmup"}],
            "temperature": 0.0,
            "top_p": 1.0,
            "max_tokens": 1,
            "seed": 1337,
            "stream": False,
        }
        request = urllib.request.Request(
            url,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        started = time.perf_counter()
        wait = self.timeout if timeout is None else float(timeout)
        try:
            with self.opener.open(request, timeout=wait) as response:
                response.read()
        except urllib.error.HTTPError as exc:
            try:
                detail = exc.read().decode("utf-8", errors="replace")[:300]
            except OSError:
                detail = ""
            raise StageError(
                f"reload_failed: тёплый запрос HTTP {exc.code}: "
                + sanitize_message(detail)
            ) from exc
        except (socket.timeout, TimeoutError) as exc:
            raise StageError(f"reload_failed: тёплый запрос timeout: {exc}") from exc
        except (urllib.error.URLError, OSError) as exc:
            raise StageError(
                f"reload_failed: тёплый запрос не прошёл: {type(exc).__name__}: {exc}"
            ) from exc
        return time.perf_counter() - started

    def _post(self, messages: Sequence[dict[str, str]], seed: int) -> dict[str, Any]:
        url = self.base_url + "/chat/completions"
        temperature, top_p = self._sampling_params()
        payload = {
            "model": self.model,
            "messages": [dict(item) for item in messages],
            "temperature": temperature,
            "top_p": top_p,
            "max_tokens": self.max_new_tokens,
            "seed": int(seed),
            "stream": False,
        }
        request = urllib.request.Request(
            url,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        started = time.perf_counter()
        try:
            with self.opener.open(request, timeout=self.timeout) as response:
                raw = response.read()
        except urllib.error.HTTPError as exc:
            try:
                detail = exc.read().decode("utf-8", errors="replace")[:300]
            except OSError:
                detail = ""
            return {
                "error": f"HTTP {exc.code}: {detail}".strip(),
                "error_class": "http",
                "latency_ms": (time.perf_counter() - started) * 1000.0,
            }
        except (socket.timeout, TimeoutError) as exc:
            return {
                "error": f"timeout: {exc}",
                "error_class": "timeout",
                "latency_ms": (time.perf_counter() - started) * 1000.0,
            }
        except urllib.error.URLError as exc:
            reason = exc.reason
            error_class = (
                "timeout"
                if isinstance(reason, (socket.timeout, TimeoutError))
                else "http"
            )
            return {
                "error": f"{type(exc).__name__}: {reason}",
                "error_class": error_class,
                "latency_ms": (time.perf_counter() - started) * 1000.0,
            }
        except OSError as exc:
            return {
                "error": f"{type(exc).__name__}: {exc}",
                "error_class": "http",
                "latency_ms": (time.perf_counter() - started) * 1000.0,
            }
        latency_ms = (time.perf_counter() - started) * 1000.0
        try:
            body = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            return {
                "error": f"ответ сервера не JSON: {exc}",
                "error_class": "parse",
                "latency_ms": latency_ms,
            }
        choices = body.get("choices") if isinstance(body, dict) else None
        first = choices[0] if isinstance(choices, list) and choices else None
        message = first.get("message") if isinstance(first, dict) else None
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str):
            return {
                "error": "в ответе нет choices[0].message.content",
                "error_class": "parse",
                "latency_ms": latency_ms,
            }
        usage = body.get("usage") if isinstance(body, dict) else None
        usage = usage if isinstance(usage, dict) else {}
        return {
            "content": content,
            "finish_reason": (
                first.get("finish_reason") if isinstance(first, dict) else None
            ),
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "prompt_ids": body.get("prompt_ids"),
            "response_ids": body.get("response_ids", body.get("gen_ids")),
            "latency_ms": latency_ms,
            "error": None,
            "error_class": None,
        }

    def generate(self, prompt, k, *, seed, step, attempt, prompt_index):
        specs: list[RolloutSpec] = []
        for sample_index in range(k):
            request_seed = self._request_seed(seed, sample_index)
            result = self._post(prompt.messages, request_seed)
            error_class = result.get("error_class")
            finish_reason = result.get("finish_reason")
            content = str(result.get("content", ""))
            completion_tokens = result.get("completion_tokens")
            latency_ms = float(result.get("latency_ms") or 0.0)
            tokens_per_sec: Optional[float] = None
            if completion_tokens and latency_ms > 0.0:
                tokens_per_sec = round(
                    float(completion_tokens) / (latency_ms / 1000.0), 3
                )
            specs.append(
                RolloutSpec(
                    content=content,
                    truncated=finish_reason == "length",
                    timed_out=error_class == "timeout",
                    tokens_per_sec=tokens_per_sec,
                    latency_ms=latency_ms if latency_ms > 0.0 else None,
                    context_tokens=result.get("prompt_tokens"),
                    prompt_ids=_int_tuple(
                        result.get("prompt_ids"),
                        source=f"http:{prompt.id}:prompt_ids",
                    ),
                    response_ids=_int_tuple(
                        result.get("response_ids"),
                        source=f"http:{prompt.id}:response_ids",
                    ),
                    error=(
                        None if result.get("error") is None
                        else str(result.get("error"))
                    ),
                )
            )
        return specs


class GrammarMaskBuilder:
    """Маски ``allowed(s)`` роли — реплика грамматики фасада по префиксу.

    Реализации не копируются: :class:`~env.pocket_server.RoleJsonGrammar`,
    ``_TokenIndex`` и ``_RoleGuardDecoder`` импортируются из
    ``env/pocket_server.py`` (импорт ленивый — ``jax`` на уровне модуля не
    тянется).  Для позиции ``t`` маска — дополнение ``banned``, которое
    вернул бы фасад: ``ban_fn(prompt_ids + response_ids[:t])`` при
    ``--decode-guard <role> --no-repeat-ngram 0``; на принимающем состоянии
    разрешён только ``eos`` — как в сэмплере фасада.
    """

    def __init__(
        self,
        tokenizer_path: Path,
        schema_path: Path,
        *,
        vocab_size: int,
    ) -> None:
        import env.pocket_server as pocket  # noqa: PLC0415 — ленивый импорт
        from build_sft_mix import TokenizerV2  # noqa: PLC0415 — словарь v2

        tokenizer = TokenizerV2(Path(tokenizer_path))
        adapter = pocket._TokenizerAdapter(
            tokenizer, str(getattr(tokenizer, "sha256", ""))
        )
        if int(adapter.vocab_size) != int(vocab_size):
            raise StageError(
                "masked_pg: словарь токенизатора не совпал с cfg.vocab_size "
                f"({int(adapter.vocab_size)} != {int(vocab_size)})"
            )
        eos_id = int(adapter.eos_id)
        self.vocab_size = int(vocab_size)
        self.table = pocket._TokenIndex(
            adapter.token_bytes(),
            self.vocab_size,
            eos_id,
            exclude_ids=frozenset(adapter._added_tokens) | {eos_id},
        )
        self._grammar_cls = pocket.RoleJsonGrammar
        self._decoder_cls = pocket._RoleGuardDecoder
        try:
            document = json.loads(Path(schema_path).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise StageError(
                "masked_pg: схема роли не читается: "
                f"{sanitize_path(schema_path)}: {exc}"
            ) from exc
        if not isinstance(document, dict):
            raise StageError(
                f"masked_pg: схема роли — не JSON-объект: {sanitize_path(schema_path)}"
            )
        self.schema = document

    def allowed_mask(
        self,
        role: str,
        prompt_ids: Sequence[int],
        response_ids: Sequence[int],
    ) -> list[Any]:
        """Маска ``(n_resp, vocab)``: True — токен разрешён грамматикой роли.

        Роль и ``has_tools`` — как у фасада: запросы стадии не несут
        ``tools[]``, поэтому ``has_tools=False`` (плоская ветвь r2_call).
        """
        import numpy as np  # noqa: PLC0415 — нужен только для masked_pg

        role = str(role).lower()
        if role not in SUPPORTED_ROLES:
            raise StageError(f"masked_pg: роль {role!r} не поддерживается")
        try:
            grammar = self._grammar_cls(role, self.schema, has_tools=False)
            decoder = self._decoder_cls(grammar, self.table, 0)
        except StageError:
            raise
        except Exception as exc:  # noqa: BLE001 — отказ грамматики
            raise StageError(
                f"masked_pg: грамматика роли {role} не собрана: {exc}"
            ) from exc
        ban = decoder.ban_fn(len(prompt_ids))
        prefix = [int(token) for token in prompt_ids]
        rows: list[Any] = []
        for token in response_ids:
            try:
                banned = ban(prefix)
            except StageError:
                raise
            except Exception as exc:  # noqa: BLE001 — префикс вне грамматики
                raise StageError(
                    f"masked_pg: маска роли {role} на позиции {len(rows)} "
                    f"не построена: {exc}"
                ) from exc
            row = np.ones(self.vocab_size, dtype=np.bool_)
            if banned:
                row[
                    np.fromiter(
                        (int(value) for value in banned),
                        dtype=np.int64,
                        count=len(banned),
                    )
                ] = False
            rows.append(row)
            prefix.append(int(token))
        return rows


def build_mask_fn(args: argparse.Namespace, repo_root: Path, cfg: Any):
    """Собрать ``mask_fn(rollout) -> allowed-маска`` для ``masked_pg``.

    ``--tokenizer`` обязателен: индекс токенов (id → байты) строится из
    ``tokenizer.model`` — без словаря маска не воспроизводима.  Схема —
    ``--schema`` или репо-относительная схема ролей по умолчанию.
    """
    tokenizer_raw = getattr(args, "tokenizer", None)
    if not tokenizer_raw:
        raise StageError(
            "masked_pg требует --tokenizer (путь к tokenizer.model): "
            "маска allowed строится из словаря токенизатора"
        )
    tokenizer_path = resolve_input(tokenizer_raw, repo_root)
    if not tokenizer_path.is_file():
        raise StageError(
            f"masked_pg: tokenizer.model не найден: {sanitize_path(tokenizer_path, repo_root)}"
        )
    schema_raw = getattr(args, "schema", None) or DEFAULT_ROLE_SCHEMA
    schema_path = resolve_input(schema_raw, repo_root)
    if not schema_path.is_file():
        raise StageError(
            f"masked_pg: схема роли не найдена: {sanitize_path(schema_path, repo_root)}"
        )
    builder = GrammarMaskBuilder(
        tokenizer_path, schema_path, vocab_size=int(cfg.vocab_size)
    )

    def mask_fn(rollout: Rollout) -> list[Any]:
        return builder.allowed_mask(
            rollout.role,
            rollout.spec.prompt_ids,
            rollout.spec.response_ids,
        )

    return mask_fn


def check_masked_sampler(args: argparse.Namespace, provider: HTTPProvider) -> None:
    """Гейт сэмплера ``masked_pg``: фасад обязан сэмплировать закон политики.

    Политика — маскированный softmax при T=1, top_p=1 и без no-repeat.
    Фасад, отдающий ``no_repeat_ngram ≠ 0`` или
    ``guard_temperature ≠ request``, порождает роллауты из другой политики —
    шаг обучал бы не то распределение (fail-closed ``sampler_mismatch``).
    """
    health = provider.fetch_health(timeout=float(args.http_timeout))
    if health.get("error") or health.get("status") != "ok":
        raise StageError(
            "sampler_mismatch: /health фасада недоступен: "
            + sanitize_message(str(health.get("error") or health))
        )
    problems: list[str] = []
    no_repeat = health.get("no_repeat_ngram")
    if int(no_repeat or 0) != 0:
        problems.append(f"no_repeat_ngram={no_repeat} (нужно 0)")
    guard_temperature = health.get("guard_temperature")
    if guard_temperature != "request":
        problems.append(f"guard_temperature={guard_temperature!r} (нужно 'request')")
    if problems:
        role = str(getattr(args, "role", "mix"))
        role_flag = "<role>" if role == "mix" else role
        raise StageError(
            "sampler_mismatch: фасад сэмплирует не по политике masked_pg ("
            + "; ".join(problems)
            + "); поднимите фасад с --decode-guard "
            + role_flag
            + " --guard-temperature request --no-repeat-ngram 0 --return-ids"
        )


def build_provider(args: argparse.Namespace, repo_root: Path) -> Provider:
    """Источник роллаутов по флагам: кассета, HTTP-фасад или пустой.

    ``auto`` сохраняет прежнее поведение: ``--rollouts`` — кассета, иначе
    ``--base-url`` — живой фасад, иначе ``ZeroProvider`` (честный
    ``no_viable_groups``).  При ``--objective masked_pg`` сэмплер фасада
    принудительно T=1, top_p=1 — закон маскированного softmax.
    """
    kind = str(getattr(args, "provider", "auto"))
    masked_pg = str(getattr(args, "objective", "clipped_is")) == "masked_pg"
    if kind == "auto":
        if args.rollouts:
            kind = "cassette"
        elif getattr(args, "base_url", None):
            kind = "http"
        else:
            kind = "zero"
    if kind == "cassette":
        if not args.rollouts:
            raise StageError("--provider cassette требует --rollouts (jsonl кассеты)")
        return CassetteProvider.from_jsonl(resolve_input(args.rollouts, repo_root))
    if kind == "http":
        if not getattr(args, "base_url", None):
            raise StageError("--provider http требует --base-url (фасад env.pocket_server)")
        return HTTPProvider(
            args.base_url,
            model=str(getattr(args, "model", "axiom")),
            timeout=float(getattr(args, "http_timeout", DEFAULT_HTTP_TIMEOUT_S)),
            max_new_tokens=int(getattr(args, "max_new_tokens", 160)),
            temperature=1.0 if masked_pg else float(getattr(args, "temperature", 1.0)),
            top_p=1.0 if masked_pg else float(getattr(args, "top_p", 0.95)),
            masked_pg=masked_pg,
        )
    return ZeroProvider()


def generate_group(
    prompt: Prompt,
    provider: Provider,
    group_size: int,
    *,
    rng_seed: int,
    step: int,
    attempt: int,
    prompt_index: int,
    think_budget: int = 0,
    think_tokenizer: Optional[Any] = None,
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
            spec.content,
            truncated=spec.truncated,
            timed_out=spec.timed_out,
            think_budget=think_budget,
            think_tokenizer=think_tokenizer,
        )
        reward, clamped = grade_content(
            prompt.role,
            spec.content,
            prompt.expected,
            prompt.user_text,
            stop_reason,
            think_budget=think_budget,
            think_tokenizer=think_tokenizer,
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
            think_budget=int(getattr(args, "think_budget", 0)),
            think_tokenizer=getattr(args, "think_tokenizer_obj", None),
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


# ---------------------------------------------------------------------------
# Шаг оптимизатора поверх носителя net/ (ADR-085 §1, §5; finding-34)
# ---------------------------------------------------------------------------

#: Токен правого паддинга шага оптимизатора (``--pad-bucket``).
PAD_ID = 0


def padded_length(n: int, pad_bucket: int) -> int:
    """``T = ceil(n / pad_bucket) * pad_bucket``; ``pad_bucket <= 0`` — без паддинга."""
    n = int(n)
    bucket = int(pad_bucket)
    if bucket <= 0:
        return n
    return ((n + bucket - 1) // bucket) * bucket


def pad_token_ids(
    prompt_ids: Sequence[int],
    response_ids: Sequence[int],
    pad_bucket: int = 0,
) -> tuple[list[int], int, int, int]:
    """Правый паддинг ``prompt + response`` до бакета.

    Возврат ``(ids, n_prompt, n_resp, T)``: ``T - (n_prompt + n_resp)``
    токенов ``PAD_ID`` в хвосте.  Причинная модель на реальных позициях от
    хвостового паддинга не зависит; ``pad_bucket <= 0`` — вход как раньше.
    """
    prompt = [int(value) for value in prompt_ids]
    response = [int(value) for value in response_ids]
    n = len(prompt) + len(response)
    total = padded_length(n, pad_bucket)
    ids = prompt + response + [PAD_ID] * (total - n)
    return ids, len(prompt), len(response), total


class JaxPolicyBackend:
    """Носитель шага: ``net/model.py``, ``net/optimizer.py``, ``net/checkpoint.py``.

    Модель не дублируется: лог-вероятности ответа считает
    :func:`net.model.forward` (та же сборка, что у SFT/инференса), обновление —
    :func:`net.optimizer.make_step` (Per-Head Muon + AdamW, fp32-мастер),
    чекпойнт — :mod:`net.checkpoint` (orbax + ``tree_hash``).

    Импорт ``jax`` — только здесь и только лениво (ADR-041: лимит памяти XLA
    выставляется до импорта).  Алгоритмический слой модуля остаётся
    импортируемым без ML-стека.
    """

    name = "net/"

    def __init__(self, cfg: Any, pad_bucket: int = 0) -> None:
        import jax_preflight  # stdlib-only; XLA-лимит ДО import jax (ADR-041)

        jax_preflight.ensure_mem_fraction()
        import jax
        import jax.numpy as jnp

        from net import checkpoint as checkpoint_mod
        from net import model as model_mod
        from net import optimizer as optimizer_mod

        self.jax = jax
        self.jnp = jnp
        self.cfg = cfg
        #: ``--pad-bucket``: правый паддинг входа до бакета (0 — выключено).
        self.pad_bucket = max(0, int(pad_bucket))
        self.vocab_size = int(cfg.vocab_size)
        self._model = model_mod
        self._checkpoint = checkpoint_mod
        self._optimizer = optimizer_mod
        self._loss_grad_fn = None
        self._loss_grad_key: Optional[tuple[float, str]] = None
        self._masked_loss_grad_fn = None
        self._masked_logprobs_fn = None
        self._step_fn = None
        self._logprobs_fn = jax.jit(self._logprobs_impl)

    # -- параметры и состояние -------------------------------------------

    def init_params(self, seed: int):
        return self._model.init_params(
            self.jax.random.PRNGKey(int(seed)), self.cfg
        )

    def init_state(self, params) -> Any:
        """Состояние оптимизатора того же режима, что ``make_step`` (fp32)."""
        return self._optimizer.init_state(params, master_dtype="fp32")

    def tree_hash(self, params) -> str:
        return self._checkpoint.tree_hash(params)

    def clone_params(self, params):
        """Немедленная копия дерева параметров (якорь ``ref_params``)."""
        return self.jax.tree_util.tree_map(
            lambda leaf: self.jnp.array(leaf), params
        )

    # -- лог-вероятности и лосс ----------------------------------------

    def _ids(self, prompt_ids: Sequence[int], response_ids: Sequence[int]):
        """``(ids, n_prompt, n_resp, T)``: правый паддинг до ``pad_bucket``."""
        ids, n_prompt, n_resp, total = pad_token_ids(
            prompt_ids, response_ids, self.pad_bucket
        )
        return (
            self.jnp.asarray([ids], dtype=self.jnp.int32),
            n_prompt,
            n_resp,
            total,
        )

    def _logprobs_impl(self, params, ids):
        """``(logp следующего токена, энтропия)`` по всем позициям ``(T-1,)``.

        Массивы полной длины, не зависящие от ``n_prompt``: срез ответа
        делает Python-код вне jit (``picked_all[n_prompt-1 : n_prompt-1+
        n_resp]``).  Поэтому ``n_prompt``/``n_resp`` — не static-аргументы jit:
        компиляций столько, сколько различных ``T`` (с ``--pad-bucket`` —
        бакетов, не роллаутов).

        ``chunk_size`` поднимается до длины входа (как в RL-смоуке):
        паддинг нулями в KDA-backward даёт NaN на нулевых строках, а чанк,
        равный длине, паддинга не создаёт и семантику не меняет.
        """
        logits = self._model.forward(
            params,
            self.cfg,
            ids,
            chunk_size=max(int(ids.shape[1]), 1),
            grad_ckpt_policy=str(getattr(self.cfg, "grad_ckpt_policy", "none")),
        )
        logp_all = self.jax.nn.log_softmax(logits[:, :-1], axis=-1)
        targets = ids[:, 1:]
        picked_all = self.jnp.take_along_axis(
            logp_all, targets[..., None], axis=-1
        )[0, :, 0]
        entropy_all = -self.jnp.sum(
            self.jnp.exp(logp_all[0]) * logp_all[0], axis=-1
        )
        return picked_all, entropy_all

    def logprobs(
        self, params, prompt_ids: Sequence[int], response_ids: Sequence[int]
    ) -> tuple[list[float], list[float]]:
        """Лог-вероятности и энтропия токенов ответа (без градиента)."""
        if not response_ids:
            return [], []
        ids, n_prompt, n_resp, _total = self._ids(prompt_ids, response_ids)
        picked_all, entropy_all = self._logprobs_fn(params, ids)
        start = n_prompt - 1
        end = start + n_resp
        logp = picked_all[start:end]
        entropy = entropy_all[start:end]
        return [float(value) for value in logp], [float(value) for value in entropy]

    def _make_loss_grad(self, clip_ratio: float, loss_fn: str):
        jax = self.jax
        jnp = self.jnp

        def loss_impl(params, ids, logp_old, token_adv, mask, inv_total):
            """Лосс по полным ``(T-1,)`` массивам: реальные позиции — по mask.

            ``logp_old``/``token_adv`` уже разложены по позициям ответа
            (нули вне них), ``mask`` — 1.0 на позициях ответа и 0.0 на
            паддинге: вклад паддинга в objective и entropy равен нулю,
            ``clipped_count`` считает только позиции с mask=1, нормировка
            ``inv_total`` — прежнее общее число реальных токенов батча.
            """
            logp_new_all, entropy_all = self._logprobs_impl(params, ids)
            ratios = jnp.exp(logp_new_all - logp_old)
            outside = jnp.logical_or(
                ratios < 1.0 - clip_ratio, ratios > 1.0 + clip_ratio
            )
            real = mask > 0.0
            clipped_count = jnp.sum(
                jnp.logical_and(outside, real).astype(jnp.float32)
            )
            if loss_fn == "importance_sampling":
                objective = ratios * token_adv
            else:
                clipped = jnp.clip(
                    ratios, 1.0 - clip_ratio, 1.0 + clip_ratio
                )
                objective = jnp.minimum(ratios * token_adv, clipped * token_adv)
            objective = objective * mask
            loss = -jnp.sum(objective) * inv_total
            return loss, (
                jnp.sum(entropy_all * mask),
                clipped_count,
                jnp.sum(ratios * mask),
                jnp.sum(token_adv * logp_new_all),
            )

        # Статические аргументы — только замыкание (clip_ratio, loss_fn);
        # форма T — единственная причина перекомпиляции (--pad-bucket её квантует).
        return jax.jit(jax.value_and_grad(loss_impl, argnums=0, has_aux=True))

    def loss_and_grad(
        self,
        params,
        prompt_ids: Sequence[int],
        response_ids: Sequence[int],
        logp_old: Sequence[float],
        token_advantages: Sequence[float],
        total_tokens: int,
        clip_ratio: float,
        loss_fn: str,
    ) -> tuple[float, Any, dict[str, float]]:
        """Лосс и градиент одного роллаута (вклад в батч-лосс шага)."""
        ids, n_prompt, n_resp, total = self._ids(prompt_ids, response_ids)
        if n_resp <= 0:
            raise StageError("оптимизатор: пустой ответ (нет токенов для лосса)")
        if len(logp_old) != n_resp or len(token_advantages) != n_resp:
            raise StageError(
                "оптимизатор: длина logp_old/token_advantages не совпадает "
                f"с ответом ({len(logp_old)}/{len(token_advantages)} vs {n_resp})"
            )
        if total_tokens < 1:
            raise StageError("оптимизатор: total_tokens < 1")
        key = (float(clip_ratio), str(loss_fn))
        if self._loss_grad_fn is None or self._loss_grad_key != key:
            self._loss_grad_fn = self._make_loss_grad(float(clip_ratio), str(loss_fn))
            self._loss_grad_key = key
        # Позиции ответа в полном (T-1,) диапазоне: n_prompt-1 .. n_prompt-1+n_resp;
        # паддинг — нули и mask=0 (правый хвост).
        pad = total - (n_prompt + n_resp)
        head = [0.0] * (n_prompt - 1)
        logp_old_arr = self.jnp.asarray(
            head + [float(value) for value in logp_old] + [0.0] * pad,
            dtype=self.jnp.float32,
        )
        adv_arr = self.jnp.asarray(
            head + [float(value) for value in token_advantages] + [0.0] * pad,
            dtype=self.jnp.float32,
        )
        mask_arr = self.jnp.asarray(
            head + [1.0] * n_resp + [0.0] * pad,
            dtype=self.jnp.float32,
        )
        inv_total = self.jnp.asarray(1.0 / float(total_tokens), dtype=self.jnp.float32)
        (loss, aux), grads = self._loss_grad_fn(
            params, ids, logp_old_arr, adv_arr, mask_arr, inv_total
        )
        entropy_sum, clipped_count, ratio_sum, pg_sum = aux
        return (
            float(loss),
            grads,
            {
                "entropy_sum": float(entropy_sum),
                "clipped_tokens": float(clipped_count),
                "ratio_sum": float(ratio_sum),
                "pg_sum": float(pg_sum),
                "tokens": float(n_resp),
            },
        )

    # -- masked_pg: точный PG политики «модель × грамматика» -------------

    def _make_masked_loss_grad(self):
        """Лосс ``−(1/N) Σ A·(logp_raw(a) − logZ_allowed)`` по маске позиции.

        ``logZ_allowed`` — ``logsumexp`` лог-софтмакса по позициям
        ``allowed(s)`` (маска фасада); на позиции с единственным разрешённым
        токеном вклад нулевой (``logZ = logp_raw`` выбранного токена).
        Диагностика — суммы энтропии маскированного распределения,
        ``logZ`` и masked ``logp`` по позициям ответа; ``mask`` (1.0 на
        реальных токенах ответа) гасит паддинг и голову промпта.
        """
        jax = self.jax
        jnp = self.jnp

        def loss_impl(params, ids, token_adv, allowed, mask, inv_total):
            logits = self._model.forward(
                params,
                self.cfg,
                ids,
                chunk_size=max(int(ids.shape[1]), 1),
                grad_ckpt_policy=str(
                    getattr(self.cfg, "grad_ckpt_policy", "none")
                ),
            )
            logp_all = self.jax.nn.log_softmax(logits[:, :-1], axis=-1)[0]
            masked_logp_all = jnp.where(
                allowed, logp_all, jnp.asarray(-jnp.inf, dtype=logp_all.dtype)
            )
            log_z = jax.nn.logsumexp(masked_logp_all, axis=-1)
            targets = ids[0, 1:]
            picked = jnp.take_along_axis(
                logp_all, targets[:, None], axis=-1
            )[:, 0]
            masked_logp = picked - log_z
            probabilities = jnp.exp(masked_logp_all - log_z[:, None])
            entropy = log_z - jnp.sum(probabilities * logp_all, axis=-1)
            objective = token_adv * masked_logp * mask
            loss = -jnp.sum(objective) * inv_total
            return loss, (
                jnp.sum(entropy * mask),
                jnp.sum(log_z * mask),
                jnp.sum(masked_logp * mask),
                jnp.sum(picked * token_adv * mask),
            )

        return jax.jit(jax.value_and_grad(loss_impl, argnums=0, has_aux=True))

    def masked_loss_and_grad(
        self,
        params,
        prompt_ids: Sequence[int],
        response_ids: Sequence[int],
        token_advantages: Sequence[float],
        allowed_mask: Sequence[Sequence[bool]],
        total_tokens: int,
    ) -> tuple[float, Any, dict[str, float]]:
        """Лосс и градиент ``masked_pg`` одного роллаута (вклад в батч).

        ``allowed_mask[t]`` — маска словаря на позиции ответа ``t``
        (реплика грамматики фасада по префиксу).  Позиции головы промпта и
        паддинга — all-True и гасятся ``mask=0``: в лосс и диагностику они
        не входят.  Пустая маска на позиции ответа — отказ шага.
        """
        import numpy as np  # noqa: PLC0415 — только для masked_pg

        ids, n_prompt, n_resp, total = self._ids(prompt_ids, response_ids)
        if n_resp <= 0:
            raise StageError("оптимизатор: пустой ответ (нет токенов для лосса)")
        if len(token_advantages) != n_resp or len(allowed_mask) != n_resp:
            raise StageError(
                "оптимизатор: длина token_advantages/allowed_mask не совпадает "
                f"с ответом ({len(token_advantages)}/{len(allowed_mask)} vs {n_resp})"
            )
        if total_tokens < 1:
            raise StageError("оптимизатор: total_tokens < 1")
        pad = total - (n_prompt + n_resp)
        allowed_rows = np.ones((total - 1, self.vocab_size), dtype=np.bool_)
        for index, row in enumerate(allowed_mask):
            values = np.asarray(row, dtype=np.bool_).reshape(-1)
            if values.shape[0] != self.vocab_size:
                raise StageError(
                    "оптимизатор: строка allowed-маски не совпадает со словарём "
                    f"({values.shape[0]} != {self.vocab_size})"
                )
            if not bool(values.any()):
                raise StageError(
                    f"оптимизатор: пустая allowed-маска на позиции {index} "
                    "(роллаут не под грамматикой роли)"
                )
            allowed_rows[n_prompt - 1 + index] = values
        head = [0.0] * (n_prompt - 1)
        adv_arr = self.jnp.asarray(
            head + [float(value) for value in token_advantages] + [0.0] * pad,
            dtype=self.jnp.float32,
        )
        mask_arr = self.jnp.asarray(
            head + [1.0] * n_resp + [0.0] * pad,
            dtype=self.jnp.float32,
        )
        allowed_arr = self.jnp.asarray(allowed_rows)
        inv_total = self.jnp.asarray(1.0 / float(total_tokens), dtype=self.jnp.float32)
        if self._masked_loss_grad_fn is None:
            self._masked_loss_grad_fn = self._make_masked_loss_grad()
        (loss, aux), grads = self._masked_loss_grad_fn(
            params, ids, adv_arr, allowed_arr, mask_arr, inv_total
        )
        entropy_sum, mask_term_sum, masked_logp_sum, pg_sum = aux
        if not math.isfinite(float(loss)):
            raise StageError("оптимизатор: нечисловой лосс masked_pg")
        return (
            float(loss),
            grads,
            {
                "entropy_sum": float(entropy_sum),
                "mask_term_sum": float(mask_term_sum),
                "masked_logp_sum": float(masked_logp_sum),
                "pg_sum": float(pg_sum),
                "tokens": float(n_resp),
            },
        )

    def _make_masked_logprobs(self):
        """``logp_raw − logZ_allowed`` по позициям (якорь ``masked_pg``).

        Та же формула, что у лосса ``masked_pg``: на позиции ``t``
        ``logp_raw(a_t) − logsumexp_{v∈allowed(s_t)} logp_raw(v)``.  Служит
        ``ref_logprobs`` под замороженными ``ref_params`` (KL к якорю).
        """
        jax = self.jax
        jnp = self.jnp

        def logprobs_impl(params, ids, allowed):
            logits = self._model.forward(
                params,
                self.cfg,
                ids,
                chunk_size=max(int(ids.shape[1]), 1),
                grad_ckpt_policy=str(
                    getattr(self.cfg, "grad_ckpt_policy", "none")
                ),
            )
            logp_all = jax.nn.log_softmax(logits[:, :-1], axis=-1)[0]
            masked_logp_all = jnp.where(
                allowed, logp_all, jnp.asarray(-jnp.inf, dtype=logp_all.dtype)
            )
            log_z = jax.nn.logsumexp(masked_logp_all, axis=-1)
            targets = ids[0, 1:]
            picked = jnp.take_along_axis(
                logp_all, targets[:, None], axis=-1
            )[:, 0]
            return picked - log_z

        return jax.jit(logprobs_impl)

    def masked_logprobs(
        self,
        params,
        prompt_ids: Sequence[int],
        response_ids: Sequence[int],
        allowed_mask: Sequence[Sequence[bool]],
    ) -> list[float]:
        """Лог-вероятности ответа под маской ``allowed`` (без градиента).

        Тот же контракт маски, что у :meth:`masked_loss_and_grad`: строки —
        позиции ответа, позиции головы промпта и паддинга all-True и не
        входят в результат.
        """
        import numpy as np  # noqa: PLC0415 — только для masked_pg

        if not response_ids:
            return []
        ids, n_prompt, n_resp, total = self._ids(prompt_ids, response_ids)
        allowed_rows = np.ones((total - 1, self.vocab_size), dtype=np.bool_)
        for index, row in enumerate(allowed_mask):
            values = np.asarray(row, dtype=np.bool_).reshape(-1)
            if values.shape[0] != self.vocab_size:
                raise StageError(
                    "оптимизатор: строка allowed-маски не совпадает со словарём "
                    f"({values.shape[0]} != {self.vocab_size})"
                )
            allowed_rows[n_prompt - 1 + index] = values
        if self._masked_logprobs_fn is None:
            self._masked_logprobs_fn = self._make_masked_logprobs()
        values = self._masked_logprobs_fn(
            params, ids, self.jnp.asarray(allowed_rows)
        )
        start = n_prompt - 1
        end = start + n_resp
        return [float(value) for value in values[start:end]]

    # -- арифметика дерева и обновление ---------------------------------

    def add_grads(self, total, grads):
        if total is None:
            return grads
        return self.jax.tree_util.tree_map(lambda a, b: a + b, total, grads)

    def scale_grads(self, grads, factor: float):
        if factor == 1.0:
            return grads
        return self.jax.tree_util.tree_map(lambda leaf: leaf * factor, grads)

    def grad_norm(self, grads) -> float:
        leaves = self.jax.tree_util.tree_leaves(grads)
        total = 0.0
        for leaf in leaves:
            total += float(self.jnp.sum(leaf * leaf))
        return math.sqrt(max(total, 0.0))

    def apply(self, params, grads, state, lr: float):
        if self._step_fn is None:
            self._step_fn = self._optimizer.make_step(
                self.cfg, master_dtype="fp32"
            )
        return self._step_fn(params, grads, state, float(lr))

    # -- чекпойнт -------------------------------------------------------

    def save(self, params, state, directory: Path, meta: dict[str, Any]) -> dict[str, Any]:
        """Атомарная запись orbax-чекпойнта: params + optimizer + meta.json."""
        directory = Path(directory)
        temporary = directory.with_name(directory.name + ".tmp")
        if temporary.exists():
            shutil.rmtree(temporary, ignore_errors=True)
        temporary.mkdir(parents=True, exist_ok=True)
        params_hash = self._checkpoint.save_checkpoint(params, temporary / "params")
        state_hash = None
        if state is not None:
            state_hash = self._checkpoint.save_checkpoint(
                state, temporary / "optimizer"
            )
        payload = dict(meta)
        payload.update(
            {
                "schema": POLICY_CHECKPOINT_SCHEMA,
                "format": "orbax",
                "tree_hash": params_hash,
                "optimizer_tree_hash": state_hash,
                "params_dir": "params",
                "optimizer_dir": "optimizer" if state is not None else None,
                "manifest": "params/manifest.json",
            }
        )
        (temporary / "meta.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        if directory.exists():
            shutil.rmtree(directory)
        temporary.replace(directory)
        payload["path"] = str(directory)
        return payload

    def load(self, directory: Path, target):
        """Прочитать дерево политики: наш ``<dir>/params`` или SFT-корень orbax.

        SFT-канонический чекпойнт — orbax-листья в корне каталога
        (``run_sft_smoke.save_stage_checkpoint``), а чекпойнт политики RLVR
        несёт ``params/`` рядом с ``optimizer/`` и ``meta.json``; читатель
        принимает оба, чтобы вход стадии не зависел от раскладки.
        """
        directory = Path(directory)
        params_dir = (
            directory / "params" if (directory / "params").is_dir() else directory
        )
        return self._checkpoint.load_checkpoint(params_dir, target=target)


class PolicyOptimizer:
    """Шаг RLVR: группы → преимущества → logp_new → клиппированный IS → шаг.

    Батч — жизнеспособные группы шага (уже прошедшие фильтр константных
    групп, grade-then-clamp и MinViableGroup).  Для каждой группы берутся
    роллауты с ``prompt_ids``/``response_ids``; преимущества пересчитываются
    по ADR-085 §1 на взятом подмножестве (центрирование без std).  Если
    токенных id нет ни у одного роллаута, шаг возвращает ``no_token_ids``:
    тихого нуля не будет.

    ``logp_old`` берётся из кассеты, если длина совпадает с ответом; иначе
    считается текущей политикой до обновления и замораживается
    (``stop_gradient``) — это on-policy-режим синтетического батча.

    ``objective="masked_pg"`` — точный policy gradient политики
    «модель × грамматика»: маска ``allowed(s)`` приходит из ``mask_fn``
    (реплика грамматики фасада, ``--tokenizer``), лосс шага —
    ``−(1/N) Σ A·(logp_raw − logZ_allowed)``.  Один шаг на батч: отношение
    старых и новых параметров равно 1 по построению
    (``logp_ratio_identity``).
    """

    def __init__(
        self,
        cfg: Any = None,
        *,
        backend: Any = None,
        seed: int = 1337,
        lr: float = 1e-4,
        clip_ratio: float = 0.2,
        loss_fn: str = "clipped_is",
        grad_clip: float = 0.0,
        beta: float = 0.0,
        kl_discount: float = 0.0,
        params: Any = None,
        checkpoint: Optional[Path] = None,
        policy_init: Optional[str] = None,
        pad_bucket: int = 0,
        objective: str = "clipped_is",
        mask_fn: Any = None,
    ) -> None:
        if backend is None:
            if cfg is None:
                raise StageError("PolicyOptimizer: нужен cfg носителя или backend")
            backend = JaxPolicyBackend(cfg, pad_bucket=int(pad_bucket))
        if objective not in OBJECTIVES:
            raise StageError(
                f"оптимизатор: объектив {objective!r} не из {list(OBJECTIVES)}"
            )
        self.backend = backend
        self.cfg = cfg if cfg is not None else getattr(backend, "cfg", None)
        self.vocab_size = int(getattr(backend, "vocab_size", 0))
        #: ``--pad-bucket``: правый паддинг входа шага (0 — выключено).
        self.pad_bucket = max(0, int(pad_bucket))
        self.seed = int(seed)
        self.lr = float(lr)
        self.clip_ratio = float(clip_ratio)
        self.loss_fn = str(loss_fn)
        self.grad_clip = float(grad_clip)
        self.beta = float(beta)
        self.kl_discount = float(kl_discount)
        #: ``--objective``: clipped_is (прежнее) или masked_pg (точный PG).
        self.objective = str(objective)
        #: ``mask_fn(rollout) -> allowed-маска`` для masked_pg.
        self.mask_fn = mask_fn
        self.policy_init = str(
            policy_init or ("checkpoint" if checkpoint else "random")
        )
        self.checkpoint_source: Optional[str] = None
        if params is None:
            structure = backend.init_params(self.seed)
            if checkpoint is not None:
                self.params = backend.load(Path(checkpoint), structure)
                self.checkpoint_source = str(checkpoint)
            else:
                self.params = structure
        else:
            self.params = params
        self.state = backend.init_state(self.params)
        self.tree_hash_before = self.tree_hash()
        self.tree_hash_after = self.tree_hash_before
        #: Замороженный якорь (итерация №2, 29.11): при ``--beta > 0`` —
        #: немедленная копия стартовой политики (SFT-чекпойнт), которая не
        #: обновляется; ``ref_logprobs`` шага считаются под ней.  При
        #: ``--beta 0`` якоря нет (прежнее поведение и цена).
        self.ref_params = (
            self._clone_params(self.params) if self.beta > 0.0 else None
        )
        self.ref_tree_hash = (
            self.backend.tree_hash(self.ref_params)
            if self.ref_params is not None
            else None
        )
        self.steps_updated = 0
        self.tokens_updated = 0
        self.history: list[dict[str, Any]] = []

    # -- замороженный якорь ---------------------------------------------

    def _clone_params(self, params):
        """Копия дерева параметров: ``clone_params`` носителя или deepcopy."""
        clone = getattr(self.backend, "clone_params", None)
        if callable(clone):
            return clone(params)
        return copy.deepcopy(params)

    def anchor_block(self) -> dict[str, Any]:
        """Шапка журнала: состояние якоря KL (``--beta > 0``)."""
        return {
            "enabled": self.ref_params is not None,
            "beta": self.beta,
            "ref_tree_hash": self.ref_tree_hash,
        }

    def _anchor_logprobs(
        self, params, rollout: Rollout, allowed_mask: Any = None
    ) -> list[float]:
        """Лог-вероятности ответа под ``params`` (маска целевой функции)."""
        prompt_ids = tuple(rollout.spec.prompt_ids)
        response_ids = tuple(rollout.spec.response_ids)
        if self.objective == "masked_pg":
            if allowed_mask is None:
                allowed_mask = self._allowed_mask(rollout)
            return [
                float(value)
                for value in self.backend.masked_logprobs(
                    params, prompt_ids, response_ids, allowed_mask
                )
            ]
        logp, _entropy = self.backend.logprobs(
            params, prompt_ids, response_ids
        )
        return [float(value) for value in logp]

    def _anchor_token_kls(
        self, rollout: Rollout, allowed_mask: Any = None
    ) -> list[float]:
        """``kl_t = logp_policy − logp_ref`` против якоря (ADR-085 §6).

        ``ref_logprobs`` из записи (кассета) не пересчитываются; иначе
        считаются под ``ref_params`` и кладутся в ``spec.ref_logprobs``.
        """
        ref_logprobs = [float(value) for value in rollout.spec.ref_logprobs]
        if not ref_logprobs:
            ref_logprobs = self._anchor_logprobs(
                self.ref_params, rollout, allowed_mask
            )
            rollout.spec.ref_logprobs = tuple(ref_logprobs)
        policy_logprobs = self._anchor_logprobs(
            self.params, rollout, allowed_mask
        )
        token_kls = per_token_kl(policy_logprobs, ref_logprobs)
        rollout.token_kls = token_kls
        return token_kls

    # -- идентификаторы --------------------------------------------------

    def _ids_available(self, rollout: Rollout) -> bool:
        prompt_ids = tuple(rollout.spec.prompt_ids)
        response_ids = tuple(rollout.spec.response_ids)
        if not prompt_ids or not response_ids:
            return False
        for value in prompt_ids + response_ids:
            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or not 0 <= value < self.vocab_size
            ):
                raise StageError(
                    f"оптимизатор: id токена {value!r} вне словаря "
                    f"[0, {self.vocab_size}) у роллаута {rollout.prompt_id}"
                )
        return True

    def tree_hash(self) -> str:
        return self.backend.tree_hash(self.params)

    def _allowed_mask(self, rollout: Rollout) -> Any:
        """Маска ``allowed(s)`` роллаута через ``mask_fn`` (fail-closed)."""
        if self.mask_fn is None:
            raise StageError(
                "masked_pg: грамматическая маска не сконфигурирована — "
                "нужен --tokenizer (словарь для реплики грамматики фасада)"
            )
        try:
            mask = self.mask_fn(rollout)
        except StageError:
            raise
        except Exception as exc:  # noqa: BLE001 — отказ построения маски
            raise StageError(f"masked_pg: маска не построена: {exc}") from exc
        response_ids = tuple(rollout.spec.response_ids)
        if len(mask) != len(response_ids):
            raise StageError(
                "masked_pg: число строк маски не совпадает с ответом "
                f"({len(mask)} != {len(response_ids)})"
            )
        for position, (row, token) in enumerate(zip(mask, response_ids)):
            if len(row) != self.vocab_size:
                raise StageError(
                    "masked_pg: строка маски не совпадает со словарём "
                    f"({len(row)} != {self.vocab_size})"
                )
            if not bool(row[int(token)]):
                raise StageError(
                    "masked_pg: токен ответа вне allowed-маски "
                    f"(роллаут {rollout.prompt_id}, позиция {position}): "
                    "роллаут порождён не грамматикой роли"
                )
        return mask

    # -- шаг -------------------------------------------------------------

    def step_groups(
        self, groups: Sequence[GroupResult], *, step: int
    ) -> dict[str, Any]:
        """Один шаг обновления по жизнеспособным группам роллаутов.

        При включённом якоре (``--beta > 0``) KL каждого роллаута считается
        до обновления: ``kl_t = logp_policy − logp_ref`` под ``ref_params``
        (``spec.ref_logprobs``; кассетные значения не пересчитываются).
        """
        items: list[tuple[Rollout, list[float]]] = []
        allowed_masks: dict[int, Any] = {}
        skipped_no_ids = 0
        skipped_too_few = 0
        groups_updated = 0
        ref_kl_sum = 0.0
        ref_kl_tokens = 0
        for group in groups:
            if not group.viable:
                continue
            eligible = [r for r in group.rollouts if self._ids_available(r)]
            if len(eligible) < min_valid_rollouts(len(group.rollouts)):
                if eligible:
                    skipped_too_few += 1
                else:
                    skipped_no_ids += 1
                continue
            advantages = group_advantages([r.reward for r in eligible])
            groups_updated += 1
            for rollout, advantage in zip(eligible, advantages):
                token_kls = list(rollout.token_kls)
                if self.ref_params is not None:
                    allowed_mask = None
                    if self.objective == "masked_pg":
                        allowed_mask = self._allowed_mask(rollout)
                        allowed_masks[id(rollout)] = allowed_mask
                    token_kls = self._anchor_token_kls(rollout, allowed_mask)
                    ref_kl_sum += sum(token_kls)
                    ref_kl_tokens += len(token_kls)
                    rollout.token_kls = token_kls
                if token_kls:
                    token_advantages = kl_adjusted_token_advantages(
                        advantage,
                        token_kls,
                        beta=self.beta,
                        kl_discount=self.kl_discount,
                    )
                else:
                    token_advantages = [float(advantage)] * len(
                        rollout.spec.response_ids
                    )
                items.append((rollout, token_advantages))
        if not items:
            status = "no_token_ids" if skipped_no_ids else "no_eligible_rollouts"
            return {
                "status": status,
                "step": int(step),
                "loss": None,
                "clip_frac": 0.0,
                "entropy": None,
                "grad_norm": None,
                "ratio_mean": None,
                "tokens": 0,
                "rollouts_updated": 0,
                "groups_updated": 0,
                "skipped_groups_no_ids": skipped_no_ids,
                "skipped_groups_too_few": skipped_too_few,
                "ref_kl_mean": None,
            }
        total_tokens = sum(len(r.spec.response_ids) for r, _ in items)
        grads_total = None
        loss_total = 0.0
        entropy_sum = 0.0
        clipped_tokens = 0.0
        ratio_sum = 0.0
        pg_sum = 0.0
        mask_term_sum = 0.0
        masked_logp_sum = 0.0
        for rollout, token_advantages in items:
            prompt_ids = tuple(rollout.spec.prompt_ids)
            response_ids = tuple(rollout.spec.response_ids)
            if self.objective == "masked_pg":
                allowed_mask = allowed_masks.get(id(rollout))
                if allowed_mask is None:
                    allowed_mask = self._allowed_mask(rollout)
                loss, grads, aux = self.backend.masked_loss_and_grad(
                    self.params,
                    prompt_ids,
                    response_ids,
                    token_advantages,
                    allowed_mask,
                    total_tokens,
                )
                mask_term_sum += float(aux.get("mask_term_sum", 0.0))
                masked_logp_sum += float(aux.get("masked_logp_sum", 0.0))
            else:
                logp_old = list(rollout.spec.logprobs_old)
                if len(logp_old) != len(response_ids):
                    logp_old, _ = self.backend.logprobs(
                        self.params, prompt_ids, response_ids
                    )
                loss, grads, aux = self.backend.loss_and_grad(
                    self.params,
                    prompt_ids,
                    response_ids,
                    logp_old,
                    token_advantages,
                    total_tokens,
                    self.clip_ratio,
                    self.loss_fn,
                )
                clipped_tokens += float(aux["clipped_tokens"])
                ratio_sum += float(aux["ratio_sum"])
            if not math.isfinite(float(loss)):
                raise StageError(
                    f"оптимизатор: нечисловой лосс шага {step} "
                    f"(роллаут {rollout.prompt_id})"
                )
            grads_total = self.backend.add_grads(grads_total, grads)
            loss_total += float(loss)
            entropy_sum += float(aux["entropy_sum"])
            pg_sum += float(aux.get("pg_sum", 0.0))
        grad_norm = float(self.backend.grad_norm(grads_total))
        if not math.isfinite(grad_norm):
            raise StageError(f"оптимизатор: нечисловая норма градиента шага {step}")
        applied_norm = grad_norm
        if self.grad_clip > 0.0 and grad_norm > self.grad_clip:
            factor = self.grad_clip / (grad_norm + 1e-12)
            grads_total = self.backend.scale_grads(grads_total, factor)
            applied_norm = grad_norm * factor
        self.params, self.state = self.backend.apply(
            self.params, grads_total, self.state, self.lr
        )
        self.steps_updated += 1
        self.tokens_updated += total_tokens
        masked = self.objective == "masked_pg"
        metrics = {
            "status": "ok",
            "step": int(step),
            "objective": self.objective,
            "loss": round(loss_total, 8),
            # masked_pg: отношение old/new равно 1 по построению (один шаг на батч).
            "clip_frac": 0.0 if masked else round(clipped_tokens / total_tokens, 6),
            "entropy": round(entropy_sum / total_tokens, 8),
            "entropy_masked": round(entropy_sum / total_tokens, 8),
            "mask_term_mean": (
                round(mask_term_sum / total_tokens, 8) if masked else None
            ),
            "logp_old_masked": (
                round(masked_logp_sum / total_tokens, 8) if masked else None
            ),
            "logp_ratio_identity": True if masked else None,
            "grad_norm": round(grad_norm, 8),
            "grad_norm_applied": round(applied_norm, 8),
            "ratio_mean": 1.0 if masked else round(ratio_sum / total_tokens, 8),
            "pg_loss": round(-pg_sum / total_tokens, 8),
            "tokens": int(total_tokens),
            "clipped_tokens": int(round(clipped_tokens)),
            "rollouts_updated": len(items),
            "groups_updated": groups_updated,
            "skipped_groups_no_ids": skipped_no_ids,
            "skipped_groups_too_few": skipped_too_few,
            # Средний per-token KL роллаутов шага к замороженному якорю; при
            # --beta 0 якоря нет — метрики нет (None).
            "ref_kl_mean": (
                round(ref_kl_sum / ref_kl_tokens, 8)
                if self.ref_params is not None and ref_kl_tokens
                else (0.0 if self.ref_params is not None else None)
            ),
            "lr": self.lr,
        }
        self.history.append(metrics)
        return metrics

    # -- эвал golden и чекпойнт ----------------------------------------

    def evaluate_policy(self, prompts: Sequence[Prompt]) -> dict[str, Any]:
        """Teacher-forced golden-оценка политики: средний logp/NLL/энтропия.

        Считается на тех golden-записях, у которых есть ``prompt_ids`` и
        ``response_ids`` (оракульный ответ).  Это не подмена приёмки роли:
        ``status_match`` по-прежнему даёт механический валидатор на golden;
        здесь — метрика самой политики, по которой видна дельта «до/после».
        """
        entries = [
            prompt
            for prompt in prompts
            if prompt.prompt_ids and prompt.response_ids
        ]
        if not entries:
            return {
                "available": False,
                "n": 0,
                "reason": "у golden-записей нет prompt_ids/response_ids — "
                          "teacher-forced оценка политики недоступна",
            }
        tokens = 0
        logp_sum = 0.0
        entropy_sum = 0.0
        for prompt in entries:
            logp, entropy = self.backend.logprobs(
                self.params, prompt.prompt_ids, prompt.response_ids
            )
            tokens += len(logp)
            logp_sum += sum(logp)
            entropy_sum += sum(entropy)
        if tokens == 0:
            return {
                "available": False,
                "n": 0,
                "reason": "у golden-записей пустые ответы",
            }
        mean_logprob = logp_sum / tokens
        return {
            "available": True,
            "n": len(entries),
            "tokens": tokens,
            "mean_logprob": round(mean_logprob, 8),
            "mean_nll": round(-mean_logprob, 8),
            "mean_entropy": round(entropy_sum / tokens, 8),
        }

    def save(self, directory: Path, *, step: int) -> dict[str, Any]:
        meta = {
            "step": int(step),
            "seed": self.seed,
            "lr": self.lr,
            "objective": self.objective,
            "clip_ratio": self.clip_ratio,
            "loss_fn": self.loss_fn,
            "grad_clip": self.grad_clip,
            "beta": self.beta,
            "kl_discount": self.kl_discount,
            "policy_init": self.policy_init,
            "checkpoint_source": (
                None
                if self.checkpoint_source is None
                else sanitize_path(self.checkpoint_source)
            ),
            "vocab_size": self.vocab_size,
            "steps_updated": self.steps_updated,
            "tokens_updated": self.tokens_updated,
        }
        payload = self.backend.save(self.params, self.state, Path(directory), meta)
        self.tree_hash_after = str(payload["tree_hash"])
        return payload


def tiny_model_config():
    """Крошечный носитель для теста шага: 2 слоя, vocab 32, dense-standard."""
    from net.config import ModelConfig

    return ModelConfig(
        vocab_size=32,
        hidden=32,
        num_layers=2,
        num_kda_layers=0,
        num_mla_layers=0,
        num_heads=2,
        head_dim=16,
        dense_standard_layers=2,
        kda_dk=16,
        kda_dv=16,
        kda_decay_rank=8,
        mla_head_dim=16,
        mla_latent_dim=32,
        mla_top_k=8,
        mla_index_heads=1,
        mla_index_dim=8,
        mlp_intermediate=64,
        moe_dense_layers=2,
        moe_latent_dim=32,
        moe_num_routed=2,
        moe_num_shared=1,
        moe_top_k=1,
        moe_expert_intermediate=32,
        moe_shared_intermediate=32,
        attnres_blocks=1,
        attnres_block_size=2,
        vit_patch=8,
        vit_hidden=16,
        vit_depth=1,
        vit_heads=1,
        vit_mlp=32,
        image_size=16,
        scan_layers=False,
    )


def build_model_config(args: argparse.Namespace, repo_root: Path):
    """Конфиг носителя: файл ``--model-config`` или встроенный tiny-пресет."""
    preset = str(getattr(args, "model_preset", "config"))
    if preset == "tiny":
        return tiny_model_config()
    path = resolve_input(getattr(args, "model_config", DEFAULT_MODEL_CONFIG), repo_root)
    if not path.is_file():
        raise StageError(
            f"конфиг носителя не найден: {sanitize_path(path, repo_root)}"
        )
    from net.config import load_config

    return load_config(path)


def build_optimizer(
    args: argparse.Namespace, repo_root: Path, cfg: Any = None
) -> PolicyOptimizer:
    """Собрать шаг оптимизатора по флагам стадии (fail-closed).

    ``--objective masked_pg`` требует ``--tokenizer``: маска allowed(s)
    строится из словаря токенизатора репликой грамматики фасада; без неё
    шаг отказывает (``StageError``), а не подменяет градиент.
    """
    if cfg is None:
        cfg = build_model_config(args, repo_root)
    objective = str(getattr(args, "objective", "clipped_is"))
    mask_fn = None
    if objective == "masked_pg":
        mask_fn = build_mask_fn(args, repo_root, cfg)
    checkpoint: Optional[Path] = None
    if str(getattr(args, "policy_init", "checkpoint")) == "checkpoint":
        checkpoint = resolve_input(args.sft_checkpoint, repo_root)
        if not checkpoint.exists():
            raise StageError(
                "--policy-init checkpoint: SFT-чекпойнт не найден "
                f"({sanitize_path(checkpoint, repo_root)}); для синтетического "
                "батча передайте --policy-init random"
            )
    return PolicyOptimizer(
        cfg,
        seed=int(args.seed),
        lr=float(args.lr),
        clip_ratio=float(args.clip_ratio),
        loss_fn=str(args.loss_fn),
        grad_clip=float(getattr(args, "grad_clip", 0.0)),
        beta=float(getattr(args, "beta", 0.0)),
        kl_discount=float(getattr(args, "kl_discount", 0.0)),
        checkpoint=checkpoint,
        policy_init=str(getattr(args, "policy_init", "checkpoint")),
        pad_bucket=int(getattr(args, "pad_bucket", 0)),
        objective=objective,
        mask_fn=mask_fn,
    )


def load_policy_checkpoint(directory: Path, cfg: Any, *, seed: int = 1337):
    """Прочитать чекпойнт политики обратно и сверить ``tree_hash`` с meta."""
    backend = JaxPolicyBackend(cfg)
    target = backend.init_params(int(seed))
    params = backend.load(Path(directory), target)
    meta_path = Path(directory) / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    actual = backend.tree_hash(params)
    declared = meta.get("tree_hash")
    if declared is not None and str(declared) != actual:
        raise StageError(
            "чекпойнт политики: tree_hash восстановленного дерева не совпал с "
            f"meta.json ({actual} != {declared})"
        )
    return params, meta, actual


def run_step(
    step: int,
    ordered: Sequence[Prompt],
    provider: Provider,
    args: argparse.Namespace,
    optimizer: Optional[PolicyOptimizer] = None,
) -> dict[str, Any]:
    """Один шаг: группы → фильтр → viability → преимущества → шаг → лосс."""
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
    optimizer_metrics: Optional[dict[str, Any]] = None
    status = "ok" if viable_groups else "no_viable_groups"
    if optimizer is not None and viable_groups:
        optimizer_metrics = optimizer.step_groups(viable_groups, step=step)
        if optimizer_metrics["status"] != "ok":
            status = (
                "optimizer_no_token_ids"
                if optimizer_metrics["status"] == "no_token_ids"
                else "optimizer_no_eligible_rollouts"
            )
        else:
            loss_stats = {
                **loss_stats,
                "loss": optimizer_metrics["loss"],
                "clip_frac": optimizer_metrics["clip_frac"],
                "loss_tokens": optimizer_metrics["tokens"],
                "clipped_tokens": optimizer_metrics.get(
                    "clipped_tokens", 0
                ),
            }
    rewards = [rollout.reward for group in groups for rollout in group.rollouts]
    generation_errors = sum(
        1
        for group in groups
        for rollout in group.rollouts
        if rollout.spec.error
    )
    record = {
        "step": step,
        "status": status,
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
        "generation_errors": generation_errors,
        "optimizer": optimizer_metrics,
    }
    if optimizer_metrics is not None:
        record["entropy"] = optimizer_metrics.get("entropy")
        record["entropy_masked"] = optimizer_metrics.get("entropy_masked")
        record["mask_term_mean"] = optimizer_metrics.get("mask_term_mean")
        record["logp_old_masked"] = optimizer_metrics.get("logp_old_masked")
        record["grad_norm"] = optimizer_metrics.get("grad_norm")
        record["ratio_mean"] = optimizer_metrics.get("ratio_mean")
        record["pg_loss"] = optimizer_metrics.get("pg_loss")
        record["ref_kl_mean"] = optimizer_metrics.get("ref_kl_mean")
        record["optimizer_status"] = optimizer_metrics.get("status")
        record["optimizer_updated_rollouts"] = optimizer_metrics.get(
            "rollouts_updated"
        )
    return record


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
    think_budget: int = 0,
    think_tokenizer: Optional[Any] = None,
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
        content = _contract_text_for_reward(
            spec.content, int(think_budget), think_tokenizer
        )
        parsed_ok, _ = eval_roles.parse_content(content)
        samples.setdefault(prompt.role, []).append(
            {
                "content": content,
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
    tolerance: float = STOP_ON_DROP_TOLERANCE,
) -> dict[str, Any]:
    """Стоп-правило golden после ``threshold_steps`` шагов.

    ``tolerance == 0`` — прежнее правило ADR-085 §10: дельта
    ``status_match`` ≤ 0 — стоп ``stopped_no_delta``.  ``tolerance > 0`` —
    стоп по падению golden (итерация №2): ``дельта < −tolerance`` —
    ``stopped_golden_drop`` с номером шага; падение в пределах допуска —
    ``continue`` (правило «дельта ≤ 0» не действует).
    """
    tolerance = float(tolerance)
    if tolerance > 0.0:
        rule = (
            "стоп по падению golden (итерация №2): после шага ≥ "
            f"{threshold_steps} дельта status_match < −{tolerance} — "
            "остановка (stopped_golden_drop)"
        )
    else:
        rule = (
            f"ADR-085 §10: после {threshold_steps} шагов дельта status_match на "
            "golden ≤ 0 — остановка (stopped_no_delta)"
        )
    if before is None or after is None:
        return {
            "evaluated": False,
            "decision": "not_evaluated",
            "rule": rule,
            "tolerance": tolerance,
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
            "tolerance": tolerance,
            "rule": rule,
            "reason": f"шагов {steps_executed} < {threshold_steps}: стоп-правило не применяется",
        }
    if tolerance > 0.0:
        if delta < -tolerance:
            return {
                "evaluated": True,
                "decision": "stop",
                "status": "stopped_golden_drop",
                "threshold_steps": threshold_steps,
                "steps_executed": steps_executed,
                "step": steps_executed,
                "delta": delta,
                "tolerance": tolerance,
                "rule": rule,
                "reason": (
                    f"дельта status_match {delta} < −{tolerance} на шаге "
                    f"{steps_executed} — остановка (stopped_golden_drop)"
                ),
            }
        return {
            "evaluated": True,
            "decision": "continue",
            "threshold_steps": threshold_steps,
            "steps_executed": steps_executed,
            "delta": delta,
            "tolerance": tolerance,
            "rule": rule,
            "reason": (
                f"падение status_match {delta} в пределах допуска "
                f"−{tolerance} — обучение продолжается"
            ),
        }
    if delta <= 0:
        return {
            "evaluated": True,
            "decision": "stop",
            "status": "stopped_no_delta",
            "threshold_steps": threshold_steps,
            "steps_executed": steps_executed,
            "delta": delta,
            "tolerance": tolerance,
            "rule": rule,
            "reason": (
                f"дельта status_match не положительна после {threshold_steps} шагов"
            ),
        }
    return {
        "evaluated": True,
        "decision": "continue",
        "threshold_steps": threshold_steps,
        "steps_executed": steps_executed,
        "delta": delta,
        "tolerance": tolerance,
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
    """Замер гейта входа версии 2 на пробе групп из K роллаутов (fail-closed).

    ``contract_shape`` — доля роллаутов с формой контракта роли;
    ``reward_std`` — доля проб-групп с непустой дисперсией награды;
    ``overflow_p95`` — p95 отношения контекста к ``--max-len`` (None — не измерено);
    ``decode_toks`` — медиана ток/с (справочно: в вердикт версии 2 не входит);
    ``json_valid`` — доля роллаутов с валидным JSON контракта роли (тот же
    разбор, что в механической награде; ADR-084 §2, порог 0,2);
    ``rollout_p95_s`` — p95 ``latency_ms`` роллаутов пробы, сек;
    ``cassette_forecast_hours`` — прогноз времени кассеты
    ``steps × prompts_per_step × group_size × rollout_p95_s / 3600``
    (ADR-084 поправка №2, бюджет ``GATE_CASSETTE_HOURS`` = 2 GPU-ч).

    Размер пробы — ``--gate-probe-groups`` (0 — как ``--prompts-per-step``);
    фактическое число промптов пробы пишется в ``probe_groups``.
    """
    probe_size = int(getattr(args, "gate_probe_groups", 0) or 0)
    if probe_size < 1:
        probe_size = int(args.prompts_per_step)
    probe = list(prompts)[: max(1, min(probe_size, len(prompts)))]
    contract_hits = 0
    contract_total = 0
    json_valid_hits = 0
    non_constant = 0
    groups_total = 0
    contexts: list[float] = []
    speeds: list[float] = []
    latencies_s: list[float] = []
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
            think_budget=int(getattr(args, "think_budget", 0)),
            think_tokenizer=getattr(args, "think_tokenizer_obj", None),
        )
        groups_total += 1
        if not is_constant_group([rollout.reward for rollout in rollouts]):
            non_constant += 1
        for rollout in rollouts:
            contract_total += 1
            if has_contract_shape(
                prompt.role,
                rollout.content,
                think_budget=int(getattr(args, "think_budget", 0)),
                think_tokenizer=getattr(args, "think_tokenizer_obj", None),
            ):
                contract_hits += 1
            if is_role_json_valid(
                prompt.role,
                rollout.content,
                think_budget=int(getattr(args, "think_budget", 0)),
                think_tokenizer=getattr(args, "think_tokenizer_obj", None),
            ):
                json_valid_hits += 1
            if rollout.spec.context_tokens is not None:
                contexts.append(float(rollout.spec.context_tokens) / float(args.max_len))
            if rollout.spec.tokens_per_sec is not None:
                speeds.append(float(rollout.spec.tokens_per_sec))
            latency_ms = rollout.spec.latency_ms
            if latency_ms is not None and float(latency_ms) > 0.0:
                latencies_s.append(float(latency_ms) / 1000.0)
    contract_shape = round(contract_hits / contract_total, 6) if contract_total else 0.0
    json_valid = round(json_valid_hits / contract_total, 6) if contract_total else 0.0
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
    rollout_p95_s = _percentile(latencies_s, 0.95)
    cassette_forecast_hours: Optional[float] = None
    if rollout_p95_s is not None:
        cassette_forecast_hours = round(
            float(args.steps)
            * float(args.prompts_per_step)
            * float(args.group_size)
            * float(rollout_p95_s)
            / 3600.0,
            6,
        )
    passed = bool(
        contract_shape >= GATE_CONTRACT_SHAPE
        and reward_std >= GATE_REWARD_STD
        and overflow_p95 is not None
        and overflow_p95 <= 1.0
        and json_valid >= GATE_JSON_VALID
        and cassette_forecast_hours is not None
        and cassette_forecast_hours <= GATE_CASSETTE_HOURS
    )
    return {
        "probe_groups": len(probe),
        "contract_shape": contract_shape,
        "reward_std": reward_std,
        "overflow_p95": round(overflow_p95, 6) if overflow_p95 is not None else None,
        "decode_toks": decode_toks,
        "json_valid": json_valid,
        "rollout_p95_s": (
            round(rollout_p95_s, 6) if rollout_p95_s is not None else None
        ),
        "cassette_forecast_hours": cassette_forecast_hours,
        "passed": passed,
        "thresholds": {
            "contract_shape": GATE_CONTRACT_SHAPE,
            "reward_std": GATE_REWARD_STD,
            "overflow_p95_max": 1.0,
            "json_valid_min": GATE_JSON_VALID,
            "cassette_hours_max": GATE_CASSETTE_HOURS,
        },
        "definitions": (
            "contract_shape — доля проб-роллаутов с формой контракта; "
            "reward_std — доля проб-групп с непустой дисперсией награды "
            "(ADR-084 §2: ≥0.2 при группе 8); overflow_p95 — p95 "
            "контекст/max_len; json_valid — доля проб-роллаутов с валидным "
            "JSON контракта роли (ADR-084 §2: ≥0.2; тот же разбор, что в "
            "награде роли); rollout_p95_s — p95 latency_ms роллаутов пробы, "
            "сек; cassette_forecast_hours = steps × prompts_per_step × "
            "group_size × rollout_p95_s / 3600 (ADR-084 поправка №2: ≤2 GPU-ч); "
            "decode_toks — медиана ток/с, справочно (условие скорости "
            "версией 2 снято)"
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
    optimizer_summary: Optional[dict[str, Any]] = None,
    policy_checkpoint: Optional[dict[str, Any]] = None,
    policy_eval: Optional[dict[str, Any]] = None,
    on_policy: bool = False,
    reload_cmd_enabled: bool = False,
    warnings: Optional[Sequence[str]] = None,
    sampler: Optional[dict[str, Any]] = None,
    golden_eval: Optional[dict[str, Any]] = None,
    anchor: Optional[dict[str, Any]] = None,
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
        "objective": str(getattr(args, "objective", "clipped_is")),
        "on_policy": bool(on_policy),
        "reload_cmd_enabled": bool(reload_cmd_enabled),
        "warnings": list(warnings or []),
        "sampler": sampler or {"provider": "unknown"},
        "golden_eval": golden_eval,
        "clip_ratio": float(args.clip_ratio),
        "beta": float(args.beta),
        "kl_discount": float(args.kl_discount),
        "anchor": (
            anchor
            if anchor is not None
            else {
                "enabled": False,
                "beta": float(args.beta),
                "ref_tree_hash": None,
            }
        ),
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
        "optimizer": optimizer_summary or {"enabled": False},
        "policy_checkpoint": policy_checkpoint,
        "policy_eval": policy_eval or {"enabled": False},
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
            "anchor": (
                "замороженная копия стартовой политики (ref_params): enabled "
                "при --beta > 0 и шаге оптимизатора; ref_tree_hash — tree_hash "
                "якоря (обязан совпадать с tree_hash_before)"
            ),
            "ref_kl_mean": (
                "средний per-token KL (logp_policy − logp_ref) роллаутов шага "
                "к замороженному якорю; None — якоря нет (--beta 0)"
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
            "entropy": "средняя энтропия политики по токенам ответа",
            "grad_norm": "глобальная L2-норма градиента шага (до клипа)",
            "pg_loss": (
                "диагностический policy-gradient лосс −Σ(a_t·logp_new_t)/N; "
                "на on-policy шаге клиппированный IS-лосс равен 0 по построению "
                "(Σa=0), градиент при этом ненулевой"
            ),
            "policy_eval": (
                "teacher-forced golden-оценка политики: средний logp/NLL/энтропия "
                "на оракульных ответах (не подмена status_match)"
            ),
            "policy_checkpoint": (
                "orbax-чекпойнт политики: params + optimizer state + meta.json "
                "с tree_hash"
            ),
            "on_policy": (
                "true — роллауты шага порождены текущей политикой: чекпойнт "
                "шага перезагружен в фасад и tree_hash сверен по /health"
            ),
            "objective": (
                "clipped_is — прежнее поведение; masked_pg — точный PG "
                "политики «модель × грамматика» с масками allowed(s)"
            ),
            "masked_pg": (
                "лосс −(1/N) Σ A·(logp_raw − logZ_allowed); logZ_allowed — "
                "logsumexp по позициям allowed(s); logp_old_masked снят до "
                "обновления (logp_ratio_identity: true)"
            ),
            "reload": (
                "перезагрузка фасада после шага: ckpt (путь по C-054), "
                "seconds — команда, warmup_seconds — тёплый запрос"
            ),
            "golden_eval": (
                "golden-замер на текущей политике: provider, temperature "
                "(--eval-temperature), n"
            ),
            "off_policy_rollouts": (
                "предупреждение: --provider http с шагом оптимизатора без "
                "--reload-cmd; роллауты порождает статический сервер"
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
                "generation_errors": record.get("generation_errors"),
                "entropy": record.get("entropy"),
                "grad_norm": record.get("grad_norm"),
                "ratio_mean": record.get("ratio_mean"),
                "pg_loss": record.get("pg_loss"),
                "mask_term_mean": record.get("mask_term_mean"),
                "entropy_masked": record.get("entropy_masked"),
                "logp_old_masked": record.get("logp_old_masked"),
                "ref_kl_mean": record.get("ref_kl_mean"),
                "policy_tree_hash": record.get("policy_tree_hash"),
                "reload": record.get("reload"),
                "optimizer_status": record.get("optimizer_status"),
                "optimizer_updated_rollouts": record.get(
                    "optimizer_updated_rollouts"
                ),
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
    if journal["objective"] == "masked_pg":
        # Один шаг оптимизатора на батч: logp_old снят до обновления теми же
        # параметрами, поэтому отношение old/new тождественно 1.
        journal["logp_ratio_identity"] = True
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
# On-policy: перезагрузка фасада после каждого шага (дело 29.11)
# ---------------------------------------------------------------------------


def provider_kind(provider: Provider) -> str:
    """Машинное имя источника роллаутов для журнала."""
    if isinstance(provider, HTTPProvider):
        return "http"
    if isinstance(provider, CassetteProvider):
        return "cassette"
    if isinstance(provider, ZeroProvider):
        return "zero"
    return type(provider).__name__


def run_reload_cmd(template: str, ckpt_dir: Path, timeout: float) -> float:
    """Выполнить ``--reload-cmd`` с подстановкой ``{ckpt}``; вернуть секунды.

    Оболочка — ``shlex.split`` + ``subprocess.run`` без ``shell=True``:
    шаблон не проходит через интерпретатор оболочки.  Ненулевой код —
    ``StageError('reload_failed')``: роллауты следующего шага не должны
    порождаться старыми весами.
    """
    command = str(template).replace("{ckpt}", str(ckpt_dir))
    try:
        argv = shlex.split(command)
    except ValueError as exc:
        raise StageError(
            f"reload_failed: шаблон --reload-cmd не разбирается: {exc}"
        ) from exc
    if not argv:
        raise StageError("reload_failed: пустая команда --reload-cmd")
    started = time.perf_counter()
    try:
        completed = subprocess.run(
            argv,
            capture_output=True,
            text=True,
            timeout=float(timeout),
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise StageError(
            f"reload_failed: команда перезагрузки превысила таймаут {float(timeout)} с"
        ) from exc
    except OSError as exc:
        raise StageError(
            "reload_failed: команда перезагрузки не запустилась: "
            + sanitize_message(f"{type(exc).__name__}: {exc}")
        ) from exc
    seconds = time.perf_counter() - started
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout or "").strip()
        message = f"reload_failed: команда перезагрузки вернула код {completed.returncode}"
        if detail:
            message += ": " + sanitize_message(detail[:300])
        raise StageError(message)
    return seconds


def reload_policy(
    args: argparse.Namespace,
    provider: HTTPProvider,
    ckpt_dir: Path,
    optimizer: PolicyOptimizer,
    repo_root: Path,
) -> dict[str, Any]:
    """Перезагрузить фасад на чекпойнт шага и сверить веса по ``/health``.

    Порядок инварианта «роллауты шага k порождены политикой θ_k»:
    команда с ``{ckpt}`` → полл ``/health`` до ``status: ok`` → тёплый
    запрос → повторный ``/health`` с ``tree_hash``; 16-символьный префикс
    обязан совпасть с ``tree_hash_after`` оптимизатора (иначе
    ``reload_mismatch``, fail-closed).
    """
    seconds = run_reload_cmd(args.reload_cmd, ckpt_dir, args.reload_timeout)
    provider.wait_health(float(args.reload_timeout))
    warmup_seconds = provider.warmup(timeout=float(args.http_timeout))
    health = provider.wait_health(
        float(args.reload_timeout), require_tree_hash=True
    )
    actual = str(health.get("tree_hash") or "")
    expected = str(optimizer.tree_hash_after)
    if actual[:16] != expected[:16]:
        raise StageError(
            "reload_mismatch: /health tree_hash "
            f"{actual[:16]!r} != tree_hash_after {expected[:16]!r}: "
            "роллауты следующего шага не от текущей политики"
        )
    return {
        "ckpt": sanitize_path(ckpt_dir, repo_root),
        "seconds": round(float(seconds), 3),
        "warmup_seconds": round(float(warmup_seconds), 3),
    }


def sampler_block(
    provider: Provider, args: argparse.Namespace
) -> dict[str, Any]:
    """Фактический сэмплер роллаутов в шапку журнала."""
    if isinstance(provider, HTTPProvider):
        temperature, top_p = (
            (1.0, 1.0)
            if str(getattr(args, "objective", "clipped_is")) == "masked_pg"
            else (float(provider.temperature), float(provider.top_p))
        )
        return {
            "provider": "http",
            "base_url": provider.base_url,
            "temperature": temperature,
            "top_p": top_p,
            "max_new_tokens": int(provider.max_new_tokens),
        }
    return {
        "provider": provider_kind(provider),
        "base_url": None,
        "temperature": float(getattr(args, "temperature", 1.0)),
        "top_p": float(getattr(args, "top_p", 0.95)),
        "max_new_tokens": int(getattr(args, "max_new_tokens", 160)),
    }


# ---------------------------------------------------------------------------
# Прогон стадии
# ---------------------------------------------------------------------------


def run_journal_status(stage_status: str) -> str:
    """Статус stage-journal → терминальный статус journal.json (W2-1).

    ``ok`` → completed; ``stopped_*`` сохраняются (терминальны по префиксу);
    честные «не измерено» (гейт/нет жизнеспособных групп) → not_measured;
    остальные отказы → failed.  Словарь согласован с check_run_heartbeat.py.
    """
    value = str(stage_status or "").strip().lower()
    if value == "ok":
        return run_journal.STATUS_COMPLETED
    if value.startswith(run_journal.STOPPED_PREFIX) and len(value) > len(
        run_journal.STOPPED_PREFIX
    ):
        return value
    if value in (
        "gate_failed",
        "no_viable_groups",
        "optimizer_no_token_ids",
        "optimizer_no_eligible_rollouts",
        "absent",
    ):
        return run_journal.STATUS_NOT_MEASURED
    return run_journal.STATUS_FAILED


def run_journal_reason(
    status: str, error: Optional[str], stop_rule: dict[str, Any]
) -> str:
    """Причина терминального статуса: стадия, ошибка, решение стоп-правила."""
    parts = [f"stage_status={status}"]
    if error:
        parts.append(sanitize_message(str(error)))
    decision = str(stop_rule.get("decision") or "")
    if decision == "stop" or str(status).startswith(run_journal.STOPPED_PREFIX):
        parts.append(
            "stop_rule=%s" % (stop_rule.get("status") or decision or "stop")
        )
    return "; ".join(parts)


def run_stage(
    args: argparse.Namespace,
    *,
    provider: Optional[Provider] = None,
    optimizer: Optional[PolicyOptimizer] = None,
) -> tuple[dict[str, Any], int]:
    """Исполнить стадию; журнал пишется всегда.  Возврат: (журнал, код)."""
    started = time.time()
    repo_root = Path(args.repo_root).resolve() if args.repo_root else CASE_DIR
    out_dir = resolve_input(args.out, repo_root)
    run_dir = (
        resolve_input(args.run_dir, repo_root)
        if getattr(args, "run_dir", None)
        else out_dir
    )
    run_journal_obj = run_journal.RunJournal(
        run_dir,
        tool="run_rl_roles",
        extra={
            "role": args.role,
            "requested_steps": int(args.steps),
            "seed": int(args.seed),
            "stage_journal": sanitize_path(out_dir / "stage-journal.json", repo_root),
        },
    )
    run_journal_obj.start("start")
    # Точный счёт токенов мысли — если задан --tokenizer (ADR-086 п. 4);
    # без него срез использует честную прокси-меру len/4.
    raw_tokenizer = getattr(args, "tokenizer", None)
    args.think_tokenizer_obj = (
        role_think.load_tokenizer(resolve_input(raw_tokenizer, repo_root))
        if int(getattr(args, "think_budget", 0)) > 0 and raw_tokenizer
        else None
    )
    step_records: list[dict[str, Any]] = []
    golden_history: list[dict[str, Any]] = []
    golden_before: Optional[dict[str, Any]] = None
    golden_after: Optional[dict[str, Any]] = None
    policy_checkpoint: Optional[dict[str, Any]] = None
    optimizer_summary: Optional[dict[str, Any]] = None
    status = "failed"
    error: Optional[str] = None
    gate: dict[str, Any] = {
        "probe_groups": 0,
        "contract_shape": 0.0,
        "reward_std": 0.0,
        "overflow_p95": None,
        "decode_toks": None,
        "json_valid": 0.0,
        "rollout_p95_s": None,
        "cassette_forecast_hours": None,
        "passed": False,
        "note": "гейт не измерен",
    }
    stop_rule_steps = int(
        getattr(args, "stop_rule_steps", STOP_RULE_STEPS)
    )
    stop_on_drop_tolerance = float(
        getattr(args, "stop_on_drop_tolerance", STOP_ON_DROP_TOLERANCE)
    )
    stop_rule = golden_stop_rule(
        None,
        None,
        steps_executed=0,
        threshold_steps=stop_rule_steps,
        tolerance=stop_on_drop_tolerance,
    )
    code = 1
    steps_executed = 0
    failure_status: Optional[str] = None
    optimizer_obj = optimizer
    provider_is_http = False
    reload_configured = bool(getattr(args, "reload_cmd", None))

    def _optimizer_summary(enabled: bool) -> dict[str, Any]:
        if not enabled or optimizer_obj is None:
            return {"enabled": False}
        preset = str(getattr(args, "model_preset", "config"))
        model_config = (
            "builtin:tiny"
            if preset == "tiny"
            else sanitize_path(
                resolve_input(
                    getattr(args, "model_config", DEFAULT_MODEL_CONFIG), repo_root
                ),
                repo_root,
            )
        )
        history = list(optimizer_obj.history)
        return {
            "enabled": True,
            "carrier": str(getattr(optimizer_obj.backend, "name", "backend")),
            "model_config": model_config,
            "policy_init": optimizer_obj.policy_init,
            "checkpoint_source": (
                None
                if optimizer_obj.checkpoint_source is None
                else sanitize_path(optimizer_obj.checkpoint_source, repo_root)
            ),
            "seed": optimizer_obj.seed,
            "lr": optimizer_obj.lr,
            "clip_ratio": optimizer_obj.clip_ratio,
            "loss_fn": optimizer_obj.loss_fn,
            "objective": optimizer_obj.objective,
            "grad_clip": optimizer_obj.grad_clip,
            "beta": optimizer_obj.beta,
            "kl_discount": optimizer_obj.kl_discount,
            "pad_bucket": int(getattr(optimizer_obj, "pad_bucket", 0)),
            "steps_updated": optimizer_obj.steps_updated,
            "tokens_updated": optimizer_obj.tokens_updated,
            "tree_hash_before": optimizer_obj.tree_hash_before,
            "tree_hash_after": optimizer_obj.tree_hash_after,
            "loss_history": [item.get("loss") for item in history],
            "clip_frac_history": [item.get("clip_frac") for item in history],
            "entropy_history": [item.get("entropy") for item in history],
            "entropy_masked_history": [
                item.get("entropy_masked") for item in history
            ],
            "mask_term_mean_history": [
                item.get("mask_term_mean") for item in history
            ],
            "logp_old_masked_history": [
                item.get("logp_old_masked") for item in history
            ],
            "grad_norm_history": [item.get("grad_norm") for item in history],
            "ratio_mean_history": [item.get("ratio_mean") for item in history],
            "pg_loss_history": [item.get("pg_loss") for item in history],
            "checkpoint": policy_checkpoint,
        }

    def _golden_eval(step_label: int) -> dict[str, Any]:
        # Golden на HTTP-фасаде — своей температурой замера (--eval-temperature;
        # для честного прогона 0.0), top_p=1.0 при masked_pg.
        eval_provider = provider
        if isinstance(provider, HTTPProvider):
            eval_provider = provider.with_eval_temperature(
                float(getattr(args, "eval_temperature", args.temperature))
            )
        result = evaluate_golden(
            golden or [],
            eval_provider,
            seed=args.seed,
            limit=args.eval_n,
            step_label=step_label,
            think_budget=int(getattr(args, "think_budget", 0)),
            think_tokenizer=getattr(args, "think_tokenizer_obj", None),
        )
        if optimizer_obj is not None and golden:
            result["policy"] = optimizer_obj.evaluate_policy(golden)
        return result

    try:
        roles = SUPPORTED_ROLES if args.role == "mix" else (args.role,)
        train_path = resolve_input(args.train, repo_root)
        if not train_path.is_file():
            raise StageError(f"train-набор не найден: {sanitize_path(train_path, repo_root)}")
        prompts = load_prompts(train_path, roles)
        if not prompts:
            raise StageError("в train-наборе нет записей выбранных ролей")
        ordered = seeded_order(prompts, args.seed)
        run_journal_obj.phase("load")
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
            provider = build_provider(args, repo_root)
        provider_is_http = isinstance(provider, HTTPProvider)
        if reload_configured and not provider_is_http:
            failure_status = "reload_unsupported"
            raise StageError(
                "--reload-cmd требует --provider http (живой фасад "
                "env.pocket_server): перезагружать нечего"
            )
        if (
            str(getattr(args, "objective", "clipped_is")) == "masked_pg"
            and provider_is_http
        ):
            try:
                check_masked_sampler(args, provider)
            except StageError as exc:
                failure_status = str(exc).split(":", 1)[0]
                raise

        gate = compute_pre_rl_gate(ordered, provider, args)
        run_journal_obj.phase("gate")
        if args.preflight_gate == "on" and not gate["passed"]:
            failure_status = "gate_failed"
            raise StageError(
                "гейт входа не пройден (ADR-084 §2, поправка №2, fail-closed): "
                f"probe_groups={gate['probe_groups']}, "
                f"contract_shape={gate['contract_shape']}, "
                f"reward_std={gate['reward_std']}, "
                f"overflow_p95={gate['overflow_p95']}, "
                f"json_valid={gate['json_valid']}, "
                f"rollout_p95_s={gate['rollout_p95_s']}, "
                f"cassette_forecast_hours={gate['cassette_forecast_hours']}, "
                f"decode_toks={gate['decode_toks']} (справочно)"
            )

        if optimizer_obj is None and str(getattr(args, "optimizer", "off")) == "on":
            try:
                optimizer_obj = build_optimizer(args, repo_root)
            except Exception as exc:  # noqa: BLE001 — отказ сборки шага
                failure_status = "optimizer_unavailable"
                optimizer_summary = {
                    "enabled": True,
                    "carrier": "net/",
                    "status": "unavailable",
                    "reason": sanitize_message(str(exc)),
                }
                raise StageError(
                    "шаг оптимизатора недоступен: " + sanitize_message(str(exc))
                ) from exc
        if optimizer_obj is not None:
            optimizer_summary = _optimizer_summary(True)

        if golden is not None:
            golden_before = _golden_eval(0)

        status = "ok"
        for step in range(args.steps):
            run_journal_obj.phase("step", step + 1)
            record = run_step(
                step, ordered, provider, args, optimizer=optimizer_obj
            )
            step_records.append(record)
            steps_executed = step + 1
            if record["status"] in (
                "no_viable_groups",
                "optimizer_no_token_ids",
                "optimizer_no_eligible_rollouts",
            ):
                status = str(record["status"])
                if status != "no_viable_groups":
                    code = 1
                break
            checkpoint_every = int(getattr(args, "checkpoint_every", 0) or 0)
            reload_after_step = (
                reload_configured
                and provider_is_http
                and optimizer_obj is not None
                and record.get("optimizer_status") == "ok"
            )
            periodic_checkpoint = (
                optimizer_obj is not None
                and checkpoint_every > 0
                and steps_executed % checkpoint_every == 0
            )
            if reload_after_step or periodic_checkpoint:
                checkpoint_dir = (
                    _checkpoint_dir(args, repo_root, out_dir)
                    / f"step-{steps_executed:06d}"
                )
                payload = optimizer_obj.save(checkpoint_dir, step=steps_executed)
                policy_checkpoint = _sanitize_checkpoint(payload, repo_root)
                if reload_after_step:
                    try:
                        reload_info = reload_policy(
                            args,
                            provider,
                            checkpoint_dir,
                            optimizer_obj,
                            repo_root,
                        )
                    except StageError as exc:
                        failure_status = str(exc).split(":", 1)[0]
                        raise
                    record["policy_tree_hash"] = optimizer_obj.tree_hash_after
                    record["reload"] = reload_info
            # Golden-замер идёт ПОСЛЕ перезагрузки: дельта «до/после» меряется
            # на текущей политике фасада (в on-policy режиме — уже θ_k).
            if golden is not None and steps_executed % args.eval_every == 0:
                run_journal_obj.phase("golden", steps_executed)
                evaluation = _golden_eval(steps_executed)
                golden_history.append(evaluation)
                # Стоп по падению golden (итерация №2): при
                # --stop-on-drop-tolerance > 0 — на каждом golden-замере
                # после шага ≥ N.  При допуске 0 прежнее правило применяется
                # только в конце прогона (поведение не меняется).
                if stop_on_drop_tolerance > 0.0 and status == "ok":
                    drop_rule = golden_stop_rule(
                        golden_before,
                        evaluation,
                        steps_executed=steps_executed,
                        threshold_steps=stop_rule_steps,
                        tolerance=stop_on_drop_tolerance,
                    )
                    if drop_rule.get("decision") == "stop":
                        stop_rule = drop_rule
                        status = str(drop_rule["status"])
                        break
        if golden is not None and (
            not golden_history or golden_history[-1]["step"] != steps_executed
        ):
            run_journal_obj.phase("golden", steps_executed)
            golden_history.append(_golden_eval(steps_executed))
        golden_after = golden_history[-1] if golden_history else None
        stop_rule = golden_stop_rule(
            golden_before,
            golden_after,
            steps_executed=steps_executed,
            threshold_steps=stop_rule_steps,
            tolerance=stop_on_drop_tolerance,
        )
        if status == "ok" and stop_rule.get("decision") == "stop":
            status = str(stop_rule.get("status") or "stopped_no_delta")
        if status in (
            "ok",
            "stopped_no_delta",
            "stopped_golden_drop",
            "no_viable_groups",
        ):
            code = 0
        else:
            code = 1
    except (StageError, eval_roles.InputError, OSError, json.JSONDecodeError) as exc:
        error = sanitize_message(str(exc))
        if status not in (
            "no_viable_groups",
            "optimizer_no_token_ids",
            "optimizer_no_eligible_rollouts",
        ):
            status = failure_status or ("absent" if not step_records else "failed")
        code = 1
    except Exception as exc:  # noqa: BLE001 — журнал пишется всегда
        error = sanitize_message(f"{type(exc).__name__}: {exc}")
        if status not in (
            "no_viable_groups",
            "optimizer_no_token_ids",
            "optimizer_no_eligible_rollouts",
        ):
            status = failure_status or ("absent" if not step_records else "failed")
        code = 1
    finally:
        if optimizer_obj is not None and optimizer_obj.steps_updated > 0:
            checkpoint_step = int(optimizer_obj.steps_updated)
            if (
                policy_checkpoint is None
                or int(policy_checkpoint.get("step", -1)) != checkpoint_step
            ):
                try:
                    payload = optimizer_obj.save(
                        _checkpoint_dir(args, repo_root, out_dir)
                        / f"step-{checkpoint_step:06d}",
                        step=checkpoint_step,
                    )
                    policy_checkpoint = _sanitize_checkpoint(payload, repo_root)
                except Exception as exc:  # noqa: BLE001 — чекпойнт не записан
                    if error is None:
                        error = sanitize_message(
                            "чекпойнт политики не записан: " + str(exc)
                        )
                    if status in (
                        "ok",
                        "stopped_no_delta",
                        "stopped_golden_drop",
                        "no_viable_groups",
                    ):
                        status = "checkpoint_failed"
                    code = 1
        if optimizer_obj is not None:
            optimizer_summary = _optimizer_summary(True)
        before_policy = (
            golden_before.get("policy") if isinstance(golden_before, dict) else None
        )
        after_policy = (
            golden_after.get("policy") if isinstance(golden_after, dict) else None
        )
        if optimizer_obj is not None:
            policy_eval = {"enabled": True, "before": before_policy, "after": after_policy}
            if (
                isinstance(before_policy, dict)
                and isinstance(after_policy, dict)
                and before_policy.get("available")
                and after_policy.get("available")
            ):
                policy_eval["delta_mean_nll"] = round(
                    float(after_policy["mean_nll"])
                    - float(before_policy["mean_nll"]),
                    8,
                )
                policy_eval["delta_mean_logprob"] = round(
                    float(after_policy["mean_logprob"])
                    - float(before_policy["mean_logprob"]),
                    8,
                )
        else:
            policy_eval = {"enabled": False}
        # Честность режима: on-policy только когда роллауты перезагружаются
        # с чекпойнта шага (http + --reload-cmd + шаг оптимизатора).
        on_policy = bool(
            provider_is_http and reload_configured and optimizer_obj is not None
        )
        reload_cmd_enabled = bool(provider_is_http and reload_configured)
        warnings_list: list[str] = []
        if provider_is_http and optimizer_obj is not None and not reload_configured:
            warnings_list.append("off_policy_rollouts")
        sampler = (
            sampler_block(provider, args)
            if provider is not None
            else {"provider": "unknown"}
        )
        golden_eval_info = {
            "provider": provider_kind(provider) if provider is not None else None,
            "temperature": float(
                getattr(args, "eval_temperature", args.temperature)
            ),
            "n": (golden_after or golden_before or {}).get("n", 0),
        }
        anchor_info = (
            optimizer_obj.anchor_block()
            if optimizer_obj is not None
            else {
                "enabled": False,
                "beta": float(getattr(args, "beta", 0.0)),
                "ref_tree_hash": None,
            }
        )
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
            optimizer_summary=optimizer_summary,
            policy_checkpoint=policy_checkpoint,
            policy_eval=policy_eval,
            on_policy=on_policy,
            reload_cmd_enabled=reload_cmd_enabled,
            warnings=warnings_list,
            sampler=sampler,
            golden_eval=golden_eval_info,
            anchor=anchor_info,
        )
        write_journal(out_dir, journal)
        run_journal_obj.finish(
            run_journal_status(status),
            run_journal_reason(status, error, stop_rule),
        )
    return journal, code


def _checkpoint_dir(
    args: argparse.Namespace, repo_root: Path, out_dir: Path
) -> Path:
    """Каталог чекпойнтов политики: ``--checkpoint-dir`` или shared-путь.

    По умолчанию веса не копируются в рабочий каталог (C-032): канонический
    путь — ``~/gb10-shared/checkpoints/rl-roles/<имя out>``.  Тесты и
    синтетические прогоны передают ``--checkpoint-dir`` явно.
    """
    raw = getattr(args, "checkpoint_dir", None)
    if raw:
        return resolve_input(raw, repo_root)
    return Path.home() / "gb10-shared" / "checkpoints" / "rl-roles" / out_dir.name


def _sanitize_checkpoint(payload: dict[str, Any], repo_root: Path) -> dict[str, Any]:
    """Чекпойнт в журнал: путь по C-054, хеши и шаг — значением."""
    result = dict(payload)
    for key in ("path",):
        if isinstance(result.get(key), str):
            result[key] = sanitize_path(result[key], repo_root)
    return result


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
    if int(getattr(args, "gate_probe_groups", 0)) < 0:
        parser.error(
            "--gate-probe-groups не может быть отрицательным "
            "(0 — как --prompts-per-step; N ≥ 1 — явный размер пробы)"
        )
    if args.steps < 1:
        parser.error("--steps должен быть ≥ 1")
    if args.max_group_resamples < 0:
        parser.error("--max-group-resamples не может быть отрицательным")
    if args.eval_every < 1:
        parser.error("--eval-every должен быть ≥ 1")
    if int(getattr(args, "stop_rule_steps", STOP_RULE_STEPS)) < 1:
        parser.error("--stop-rule-steps должен быть ≥ 1")
    tolerance = float(
        getattr(args, "stop_on_drop_tolerance", STOP_ON_DROP_TOLERANCE)
    )
    if tolerance < 0.0 or not math.isfinite(tolerance):
        parser.error(
            "--stop-on-drop-tolerance должен быть конечным и ≥ 0 "
            "(0 — прежнее правило stopped_no_delta)"
        )
    if getattr(args, "checkpoint_every", 0) < 0:
        parser.error("--checkpoint-every не может быть отрицательным")
    if getattr(args, "grad_clip", 0.0) < 0.0:
        parser.error("--grad-clip не может быть отрицательным")
    if int(getattr(args, "pad_bucket", 0)) < 0:
        parser.error("--pad-bucket не может быть отрицательным")
    try:
        args.think_budget = role_think.validate_think_budget(
            getattr(args, "think_budget", 0)
        )
    except ValueError as exc:
        parser.error(f"--think-budget: {exc}")
    if getattr(args, "http_timeout", DEFAULT_HTTP_TIMEOUT_S) <= 0.0:
        parser.error("--http-timeout должен быть > 0")
    if getattr(args, "reload_timeout", DEFAULT_RELOAD_TIMEOUT_S) <= 0.0:
        parser.error("--reload-timeout должен быть > 0")
    if getattr(args, "eval_temperature", None) is None:
        # Golden-оценка по умолчанию идёт той же температурой, что роллауты;
        # честный прогон задаёт --eval-temperature 0 явно.
        args.eval_temperature = float(args.temperature)
    elif not math.isfinite(float(args.eval_temperature)):
        parser.error("--eval-temperature должен быть конечным числом")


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
    parser.add_argument("--provider", choices=("auto", "cassette", "zero", "http"),
                        default="auto",
                        help="источник роллаутов; auto: кассета → HTTP → zero")
    parser.add_argument("--base-url", default=None,
                        help="базовый URL фасада без /chat/completions (например, http://127.0.0.1:8099/v1)")
    parser.add_argument("--model", default="axiom", help="имя модели в запросе к фасаду")
    parser.add_argument("--http-timeout", type=float, default=DEFAULT_HTTP_TIMEOUT_S,
                        help="таймаут одного HTTP-запроса, с")
    parser.add_argument("--out", default="evidence/rl-roles",
                        help="каталог журнала стадии (stage-journal.json)")
    parser.add_argument(
        "--run-dir",
        default=None,
        help="каталог журнала прогона journal.json + heartbeat (по умолчанию — --out)",
    )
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
                        help="вес KL в преимуществах (0 — выключен, ADR-085 §6); "
                             "при > 0 с --optimizer on якорь ref_params — копия "
                             "стартовой политики, ref_logprobs считаются под ней")
    parser.add_argument("--kl-discount", type=float, default=0.0,
                        help="дисконт будущих KL-сумм (0 — без дисконта)")
    parser.add_argument("--lr", type=float, default=1e-4, help="пиковый LR")
    parser.add_argument("--optimizer", choices=("on", "off"), default="off",
                        help="шаг оптимизатора поверх net/ (по умолчанию off — прежнее поведение)")
    parser.add_argument("--model-config", default=DEFAULT_MODEL_CONFIG,
                        help="конфиг носителя net/ (для --optimizer on)")
    parser.add_argument("--model-preset", choices=("config", "tiny"), default="config",
                        help="config — файл --model-config; tiny — встроенный носитель 2 слоя/vocab 32")
    parser.add_argument("--policy-init", choices=("checkpoint", "random"), default="checkpoint",
                        help="старт политики: SFT-чекпойнт (fail-closed) или синтетический random")
    parser.add_argument("--checkpoint-dir", default=None,
                        help="каталог чекпойнтов политики (по умолчанию <out>/policy)")
    parser.add_argument("--checkpoint-every", type=int, default=0,
                        help="чекпойнт каждые N шагов (0 — только финальный)")
    parser.add_argument("--grad-clip", type=float, default=0.0,
                        help="клип глобальной нормы градиента (0 — выключен)")
    parser.add_argument("--pad-bucket", type=int, default=0,
                        help="правый паддинг входа шага до бакета T (0 — выключено, "
                             "прежнее поведение; живой прогон — 64)")
    parser.add_argument("--loss-fn", choices=LOSS_FNS, default="clipped_is",
                        help="объектив: clipped_is (по умолчанию) или importance_sampling")
    parser.add_argument("--objective", choices=OBJECTIVES, default="clipped_is",
                        help="объектив шага: clipped_is — прежнее поведение; "
                             "masked_pg — точный PG политики «модель × грамматика» "
                             "(честный on-policy; требует --tokenizer)")
    parser.add_argument("--tokenizer", default=None,
                        help="путь к tokenizer.model: словарь для масок allowed "
                             "при --objective masked_pg")
    parser.add_argument("--think-budget", type=int, default=0,
                        help="бюджет блока мысли «<think>…</think>» (ADR-086 п. 4): "
                             "0 — блок запрещён (прежнее поведение); 32, 64, …, "
                             "256 — срез мысли перед наградой, штраф за "
                             "незакрытость/превышение бюджета")
    parser.add_argument("--schema", default=None,
                        help=f"схема контракта ролей для масок masked_pg "
                             f"(по умолчанию {DEFAULT_ROLE_SCHEMA})")
    parser.add_argument("--eval-temperature", type=float, default=None,
                        help="температура golden-оценки (по умолчанию = "
                             "--temperature; для честного прогона 0.0)")
    parser.add_argument("--reload-cmd", default=None,
                        help="шаблон команды перезагрузки фасада после каждого "
                             "шага оптимизатора; {ckpt} подставляется каталогом "
                             "чекпойнта (только --provider http)")
    parser.add_argument("--reload-timeout", type=float,
                        default=DEFAULT_RELOAD_TIMEOUT_S,
                        help="таймаут команды перезагрузки и ожидания /health, с")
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
    parser.add_argument("--stop-rule-steps", type=int, default=STOP_RULE_STEPS,
                        help="порог стоп-правила golden в шагах (ADR-085 §10; "
                             "по умолчанию 20)")
    parser.add_argument("--stop-on-drop-tolerance", type=float,
                        default=STOP_ON_DROP_TOLERANCE,
                        help="допуск падения golden: при > 0 падение status_match "
                             "больше допуска после порога шагов останавливает "
                             "прогон (stopped_golden_drop); 0 — прежнее правило "
                             "stopped_no_delta")
    parser.add_argument("--max-len", type=int, default=8192,
                        help="раскладка chat-v1: лимит контекста для overflow_p95")
    parser.add_argument("--preflight-gate", choices=("on", "off"), default="on",
                        help="гейт входа ADR-084 §2 (fail-closed по умолчанию)")
    parser.add_argument("--gate-probe-groups", type=int, default=0,
                        help="промптов пробы гейта: 0 — как --prompts-per-step "
                             "(прежний размер); версия 2 (ADR-084 поправка №2) — 16")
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
