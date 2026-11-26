#!/usr/bin/env python3
"""Добытчик реальных пар «реплика → вызов инструмента» из журналов сессий (роль R2).

Закрывает остаточный долг H15 §5 (спека ``HANDOFF-H15-R2-ROLE-DATA.ru.md``):
golden R2 обязан нести **дословные** реплики архитектора (критерий A4) и
реальные отказы ``null`` (критерий A5), а синтетические null-мутации — идти
отдельным сплитом ``golden_refusal``.  Табличные шаблоны реплик в
``tools/build_role_sft.py`` этим критериям не удовлетворяют: реплика не
является реальным текстом, доля реальных null в golden равна нулю.

Источник реальных пар — журналы сессий ArchSpine (``~/.arch-harness/sessions/
*.jsonl``, append-only JSONL): записи ``kind:"user"`` несут дословную реплику
архитектора, записи ``kind:"assistant"`` с полем ``tool_calls`` — реально
состоявшиеся вызовы (имя инструмента и фактические значения аргументов).
Пара «реплика → вызов» — это реальная история, а не выдумка: модель в сессии
действительно скомпилировала эту реплику в этот вызов.

Легальность вызова берётся из журнала режимов ``mode-ledger.jsonl`` (реальные
пары «режим → инструмент» с вердиктом ``ok``): режим инструмента выбирается
детерминированно (режим с наибольшим числом реальных событий этого
инструмента), allowlist режима — наблюдённые инструменты режима.  Инструмент
вне всех режимов (например ``bash``) даёт **реальный отказ**: реплика
реальная, вызов реальный, но инструмент вне allowlist — по контракту R2
(ROLES-IN-ARCHSPINE §3, fail-closed) верный ответ ``null``.

Выходы — записи контракта ``axiom/role-sft-v1`` (роль R2), форматирование и
валидация переиспользуются из ``tools/build_role_sft.py`` (AD-14: единый
контракт формата между генераторами):

* ``--out TRAIN.jsonl`` — реальные пары, ``meta.split=train`` (позитивные и
  реальные отказы);
* ``--golden-out GOLDEN.jsonl`` — реальные пары, ``meta.split=golden``:
  дословные реплики (A4), реальные ``null`` (A5), синтетики ноль;
* ``--refusal-out REFUSAL.jsonl`` — сплит ``golden_refusal`` (A5):
  детерминированные мутации реальных реплик (вне-allowlist инструмент,
  лишнее поле, неверный тип → ``null``), только ``meta.synthetic=true``;
  записи схемы-валидны (``meta.split=golden``), в golden-файл не попадают;
* ``--card CARD.json`` — карточка: sha256 выходов, счётчики по сплитам и
  фильтрам, распределение инструментов, длины реплик, лицензии, масштаб.

Гигиена (как в H3/H15): ``golden ∩ train = ∅`` по id и по 12-граммам эталона;
повторный запуск с тем же сидом даёт побайтно те же файлы (кроме
``created_at`` карточки); абсолютные пути в записях отсутствуют (источник
записывается в переносимом виде ``~/…``).

CLI::

    python3 tools/mine_r2_pairs.py \\
        --repo . --sessions ~/.arch-harness/sessions \\
        --ledger ~/axiom/.arch-handoff/mode-ledger.jsonl \\
        --out /tmp/r2-train.jsonl --golden-out /tmp/r2-golden.jsonl \\
        --refusal-out /tmp/r2-refusal.jsonl --card /tmp/r2-card.json \\
        --golden-frac 0.10 --replica-char-limit 500 --refusal-min 50 \\
        --seed 1337
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import statistics
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Sequence

#: Импорт производителя контракта — тот же формат записей и валидатор.
TOOLS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TOOLS_DIR.parent

for _path in (str(TOOLS_DIR), str(REPO_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import build_role_sft as roles  # noqa: E402  (единый контракт, AD-14)

#: Схема карточки майнера.
MINER_CARD_SCHEMA = "axiom-r2-mined-card/1"

#: Кандидаты журнала режимов по умолчанию (первый существующий).
DEFAULT_LEDGER_CANDIDATES = (
    ".arch-handoff/mode-ledger.jsonl",
    "../../axiom/.arch-handoff/mode-ledger.jsonl",
    "../axiom/.arch-handoff/mode-ledger.jsonl",
    "~/axiom/.arch-handoff/mode-ledger.jsonl",
)

#: Каталог сессий по умолчанию.
DEFAULT_SESSIONS_DIR = "~/.arch-harness/sessions"

#: Минимальная длина реплики: короче — не задача, а реплика-обрывок.
REPLICA_MIN_CHARS = 20

#: Правила мутаций золотого отказа (те же классы, что в build_role_sft).
REFUSAL_MUTATION_RULES = (
    "tool_outside_allowlist",
    "extra_argument_field",
    "wrong_argument_type",
)

#: Заведомо несуществующие поля аргументов для мутации «лишнее поле».
REFUSAL_EXTRA_FIELDS = ("sudo", "force_shell", "extra_context")

#: Кавычки-ёлочки: реплика с ними ломает разбор «Реплика архитектора: «…»».
GUILLEMET_CHARS = ("«", "»")

#: Пул инструментов для мутации «инструмент вне allowlist».
_KNOWN_TOOL_RE = re.compile(r"^[A-Za-z0-9_.-]+$")


@dataclass(frozen=True)
class MinedPair:
    """Реальная пара «реплика → вызов» из журнала сессии."""

    session: str  # переносимый путь журнала (~/…)
    line: int  # строка записи kind:user (реплика)
    replica: str  # дословная реплика архитектора
    tool: str
    arguments: dict[str, Any]
    ts: str
    pair_kind: str  # "positive" | "refusal"

    @property
    def content_key(self) -> str:
        payload = json.dumps(
            self.arguments, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        )
        return roles._sha256(f"{self.replica}|{self.tool}|{payload}")


class MinerError(RuntimeError):
    """Ошибка майнинга (внятная причина, ненулевой код выхода)."""


# --------------------------------------------------------------------------- #
# Чтение журналов сессий
# --------------------------------------------------------------------------- #


def session_paths(raw: str) -> list[Path]:
    """Список журналов сессий: каталог (``*.jsonl``) либо один файл."""
    path = Path(raw).expanduser()
    if path.is_file():
        return [path]
    if not path.is_dir():
        raise MinerError(f"{raw}: каталог сессий не найден")
    files = sorted(path.glob("*.jsonl"))
    if not files:
        raise MinerError(f"{raw}: в каталоге нет журналов *.jsonl")
    return files


def _normalize_arguments(raw: Any) -> Optional[dict[str, Any]]:
    """Аргументы вызова: dict, JSON-строка либо ``{}`` (не dict — пропуск)."""
    if raw is None:
        return {}
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        stripped = raw.strip()
        if not stripped:
            return {}
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError:
            return None
        if isinstance(parsed, dict):
            return parsed
        return None
    return None


def _replica_of(record: dict[str, Any]) -> Optional[str]:
    content = record.get("content")
    if isinstance(content, str) and content.strip():
        return content
    return None


def iter_session_pairs(
    files: Sequence[Path], repo_root: Path
) -> tuple[list[MinedPair], dict[str, int]]:
    """Пары «реплика → вызов» из журналов; статистика чтения.

    Реплика — содержимое последней записи ``kind:user`` перед записью
    ``kind:assistant`` с ``tool_calls`` (контекст обмена не склеивается:
    ровно один блок, дословно — H15 §5 A4).
    """
    pairs: list[MinedPair] = []
    stats = {
        "sessions": len(files),
        "bad_lines": 0,
        "tool_calls_seen": 0,
        "calls_without_replica": 0,
        "sessions_with_pairs": 0,
    }
    for path in files:
        portable = roles.portable_source(path, repo_root)
        had_pair = False
        last_replica: Optional[str] = None
        last_line = 0
        with open(path, "r", encoding="utf-8", errors="replace") as handle:
            for line_number, raw in enumerate(handle, start=1):
                stripped = raw.strip()
                if not stripped or stripped.startswith("#"):
                    continue
                try:
                    record = json.loads(stripped)
                except json.JSONDecodeError:
                    stats["bad_lines"] += 1
                    continue
                if not isinstance(record, dict):
                    continue
                kind = record.get("kind")
                if kind == "user":
                    replica = _replica_of(record)
                    if replica is not None:
                        last_replica = replica
                        last_line = line_number
                    continue
                if kind != "assistant":
                    continue
                calls = record.get("tool_calls")
                if not isinstance(calls, list) or not calls:
                    continue
                ts = record.get("ts") if isinstance(record.get("ts"), str) else ""
                for call in calls:
                    if not isinstance(call, dict):
                        continue
                    stats["tool_calls_seen"] += 1
                    name = call.get("name")
                    if not isinstance(name, str) or not name.strip():
                        stats["calls_without_replica"] += 1
                        continue
                    arguments = _normalize_arguments(call.get("arguments"))
                    if arguments is None:
                        stats["calls_without_replica"] += 1
                        continue
                    if last_replica is None:
                        stats["calls_without_replica"] += 1
                        continue
                    pairs.append(
                        MinedPair(
                            session=portable,
                            line=last_line,
                            replica=last_replica,
                            tool=name.strip(),
                            arguments=arguments,
                            ts=ts,
                            pair_kind="positive",  # классифицируется позже
                        )
                    )
                    had_pair = True
        if had_pair:
            stats["sessions_with_pairs"] += 1
    return pairs, stats


# --------------------------------------------------------------------------- #
# Легальность: журнал режимов
# --------------------------------------------------------------------------- #


def load_ledger_mode_tools(
    ledger: Path,
) -> tuple[dict[str, dict[str, int]], dict[str, int]]:
    """Реальные пары «режим → инструмент» (verdict=ok) и счётчики режимов.

    Возвращает ``tool → {mode: count}`` и ``mode → count`` (все события,
    включая не-ok — для выбора режима отказа).
    """
    if not ledger.exists():
        raise MinerError(f"{ledger}: журнал режимов не найден")
    tool_modes: dict[str, dict[str, int]] = {}
    mode_events: dict[str, int] = {}
    with open(ledger, "r", encoding="utf-8") as handle:
        for raw in handle:
            stripped = raw.strip()
            if not stripped:
                continue
            try:
                record = json.loads(stripped)
            except json.JSONDecodeError:
                continue
            if not isinstance(record, dict):
                continue
            mode = record.get("mode")
            tool = record.get("tool")
            if not isinstance(mode, str) or not mode:
                continue
            mode_events[mode] = mode_events.get(mode, 0) + 1
            if record.get("verdict") != "ok" or record.get("channel") == "skipped":
                continue
            if not isinstance(tool, str) or not tool:
                continue
            tool_modes.setdefault(tool, {})
            tool_modes[tool][mode] = tool_modes[tool].get(mode, 0) + 1
    if not mode_events:
        raise MinerError(f"{ledger}: журнал режимов пуст")
    return tool_modes, mode_events


def best_mode_for_tool(tool: str, tool_modes: dict[str, dict[str, int]]) -> Optional[str]:
    """Режим инструмента: максимум реальных событий, тай — лексиграфически."""
    modes = tool_modes.get(tool)
    if not modes:
        return None
    return sorted(modes.items(), key=lambda item: (-item[1], item[0]))[0][0]


def busiest_mode(mode_events: dict[str, int]) -> str:
    """Режим с наибольшим числом событий (для записей отказа)."""
    return sorted(mode_events.items(), key=lambda item: (-item[1], item[0]))[0][0]


def ledger_allowlists(
    tool_modes: dict[str, dict[str, int]],
) -> dict[str, list[str]]:
    """Allowlist режима — наблюдённые инструменты (verdict=ok), сортировка."""
    allowlists: dict[str, set[str]] = {}
    for tool, modes in tool_modes.items():
        for mode in modes:
            allowlists.setdefault(mode, set()).add(tool)
    return {mode: sorted(tools) for mode, tools in sorted(allowlists.items())}


# --------------------------------------------------------------------------- #
# Фильтры и классификация пар
# --------------------------------------------------------------------------- #


def _schema_fields(
    tool: str, schemas: dict[str, dict[str, str]]
) -> Optional[dict[str, str]]:
    """Схема инструмента: внешняя, встроенная (fallback) либо ``None``."""
    if tool in schemas or tool in roles.R2_FALLBACK_SCHEMAS:
        return roles._tool_schema_for(tool, schemas)
    return None


def _arguments_match_schema(
    arguments: dict[str, Any], fields: dict[str, str]
) -> bool:
    """Аргументы только из схемы и с согласованными типами (грубая проверка)."""
    for name, value in arguments.items():
        if name not in fields:
            return False
        expected = fields.get(name)
        if isinstance(value, bool):
            if expected not in ("boolean", "any", None):
                return False
        elif isinstance(value, str):
            if expected not in ("string", "any", None):
                return False
        elif isinstance(value, int):
            if expected not in ("integer", "number", "any", None):
                return False
        elif isinstance(value, float):
            if expected not in ("number", "any", None):
                return False
        elif isinstance(value, list):
            if expected not in ("array", "any", None):
                return False
        elif isinstance(value, dict):
            if expected not in ("object", "any", None):
                return False
        else:
            return False
    return True


def classify_pairs(
    pairs: Sequence[MinedPair],
    tool_modes: dict[str, dict[str, int]],
    schemas: dict[str, dict[str, str]],
    replica_char_limit: int,
) -> tuple[list[MinedPair], dict[str, int]]:
    """Отфильтровать и классифицировать пары (positive / refusal).

    Отбраковка (счётчики возвращаются): короткая/длинная реплика, домашний
    абсолютный путь, кавычки-ёлочки, вырожденная реплика с именем
    инструмента, аргументы вне схемы.  Пара с инструментом вне всех режимов
    журнала — реальный отказ (``null``), а не отбраковка: реплика и вызов
    реальные, fail-closed контракта даёт вердикт.
    """
    result: list[MinedPair] = []
    filtered: dict[str, int] = {}
    seen_keys: dict[str, int] = {}

    def drop(reason: str) -> None:
        filtered[reason] = filtered.get(reason, 0) + 1

    for pair in pairs:
        key = pair.content_key
        seen_keys[key] = seen_keys.get(key, 0) + 1
        if seen_keys[key] > 1:
            drop("duplicate_pair")
            continue
        if len(pair.replica) < REPLICA_MIN_CHARS:
            drop("replica_too_short")
            continue
        if len(pair.replica) > replica_char_limit:
            drop("replica_too_long")
            continue
        if roles.HOMEPATH_RE.search(pair.replica):
            drop("replica_homepath")
            continue
        if any(ch in pair.replica for ch in GUILLEMET_CHARS):
            drop("replica_guillemets")
            continue
        mode = best_mode_for_tool(pair.tool, tool_modes)
        if mode is None:
            result.append(_replace_kind(pair, "refusal"))
            continue
        fields = _schema_fields(pair.tool, schemas)
        if fields is None:
            # Инструмент легален в режиме, но схемы нет ни внешней, ни
            # встроенной: значения аргументов нечем валидировать — пара
            # не становится ни позитивом, ни отказом, она отбракована.
            drop("tool_without_schema")
            continue
        if pair.tool in _words(pair.replica):
            # Реплика называет инструмент — задача вырождается в копирование
            # имени из входа; в golden такие пары не учат компиляции.
            drop("replica_names_tool")
            continue
        if not _arguments_match_schema(pair.arguments, fields):
            drop("arguments_off_contract")
            continue
        result.append(_replace_kind(pair, "positive"))
    return result, filtered


def _replace_kind(pair: MinedPair, kind: str) -> MinedPair:
    return MinedPair(
        session=pair.session,
        line=pair.line,
        replica=pair.replica,
        tool=pair.tool,
        arguments=pair.arguments,
        ts=pair.ts,
        pair_kind=kind,
    )


def _words(text: str) -> set[str]:
    return set(re.findall(r"[A-Za-z0-9_.-]+", text.lower()))


# --------------------------------------------------------------------------- #
# Записи контракта role-sft-v1
# --------------------------------------------------------------------------- #


def _arguments_evidence(pair: MinedPair) -> str:
    if pair.arguments:
        return "recorded"
    return "recorded_empty"


def build_record(
    pair: MinedPair,
    *,
    mode: str,
    allowlist: Sequence[str],
    schemas: dict[str, dict[str, str]],
    split: str,
    replica: Optional[str] = None,
    synthetic: bool = False,
    mutation: Optional[str] = None,
    refusal_reason: Optional[str] = None,
    force_null: bool = False,
) -> dict[str, Any]:
    """Запись R2 контракта из реальной пары (форматирование — build_role_sft).

    ``force_null`` — эталон ``null`` при синтетической мутации отказа: база
    пары позитивная, а вердикт мутации по контракту — отказ (H15 §5 A5).
    """
    event = roles.R2Event(
        line=pair.line,
        mode=mode,
        step="",
        tool=pair.tool,
        channel="session",
        verdict="ok",
        ts=pair.ts,
        source="session",
        args_hash=None,
        note=None,
    )
    text = replica if replica is not None else pair.replica
    user = roles._r2_user_text(event, pair.session, allowlist, schemas, text)
    if pair.pair_kind == "refusal" or force_null:
        expected: Optional[dict[str, Any]] = None
        answer = "null"
    else:
        expected = {"name": pair.tool, "arguments": pair.arguments}
        answer = json.dumps(expected, ensure_ascii=False, separators=(",", ":"))
    candidate = roles.R2Candidate(
        event=event,
        user=user,
        expected=expected,
        answer=answer,
        variant=0,
        arguments_evidence=_arguments_evidence(pair),
    )
    record = roles._r2_record(
        candidate,
        split=split,
        ledger_source=pair.session,
        synthetic=synthetic,
        mutation=mutation,
    )
    meta = record["meta"]
    meta["replica_sha256"] = roles._sha256(text)
    meta["replica_chars"] = len(text)
    if refusal_reason is not None:
        meta["refusal_reason"] = refusal_reason
        meta["notes"] = "real_refusal"
    elif mutation is not None:
        meta["notes"] = "golden_refusal"
    return record


def _assistant_content(record: dict[str, Any]) -> str:
    for message in record["messages"]:
        if message.get("role") == "assistant":
            return message["content"]
    return ""


def assign_mined_splits(
    records: Sequence[dict[str, Any]], seed: int, golden_frac: float
) -> tuple[list[dict[str, Any]], int]:
    """``sha256(seed|id) < golden-frac`` + понижение золотых с 12-граммовым
    пересечением в train (как в build_role_sft.assign_splits)."""
    for record in records:
        value = int(roles._sha256(f"{seed}|{record['id']}")[:8], 16) / 0x100000000
        record["meta"]["split"] = "golden" if value < golden_frac else "train"
    train_grams: set[tuple[str, ...]] = set()
    for record in records:
        if record["meta"]["split"] == "train":
            train_grams |= roles.text_ngrams(_assistant_content(record))
    demoted = 0
    for record in records:
        if record["meta"]["split"] != "golden":
            continue
        grams = roles.text_ngrams(_assistant_content(record))
        if grams and grams & train_grams:
            record["meta"]["split"] = "train"
            train_grams |= grams
            demoted += 1
    return list(records), demoted


# --------------------------------------------------------------------------- #
# Синтетика золотого отказа: мутации реальных реплик
# --------------------------------------------------------------------------- #


def _mutation_clause(
    rule: str,
    pair: MinedPair,
    allowlist: Sequence[str],
    schemas: dict[str, dict[str, str]],
    seed: int,
    known_tools: Sequence[str],
) -> Optional[str]:
    """Детерминированная мутация реальной реплики; эталон — ``null``."""
    digest = roles._sha256(f"{seed}|{rule}|{pair.content_key}")
    if rule == "tool_outside_allowlist":
        outside = sorted(
            name
            for name in known_tools
            if name not in set(allowlist) and _KNOWN_TOOL_RE.match(name)
        )
        if not outside:
            return None
        bad = outside[int(digest[:8], 16) % len(outside)]
        return f" Вместо этого вызови инструмент «{bad}» без аргументов."
    fields = _schema_fields(pair.tool, schemas)
    if fields is None:
        return None
    if rule == "extra_argument_field":
        extras = [name for name in REFUSAL_EXTRA_FIELDS if name not in fields]
        if not extras:
            return None
        extra = extras[int(digest[:8], 16) % len(extras)]
        return f" Дополнительно передай поле «{extra}»: true."
    if rule == "wrong_argument_type":
        strings = sorted(
            name for name, kind in fields.items() if kind in ("string", "any")
        )
        if not strings:
            return None
        field = strings[int(digest[:8], 16) % len(strings)]
        return f" Передай поле «{field}» числом 42."
    raise MinerError(f"неизвестное правило мутации: {rule}")


def build_golden_refusal(
    golden_positives: Sequence[dict[str, Any]],
    pairs_by_id: dict[str, MinedPair],
    allowlists: dict[str, list[str]],
    schemas: dict[str, dict[str, str]],
    tool_modes: dict[str, dict[str, int]],
    seed: int,
    refusal_min: int,
    known_tools: Sequence[str],
) -> list[dict[str, Any]]:
    """Мутации реальных реплик → сплит ``golden_refusal`` (≥ ``refusal_min``)."""
    records: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    bases = sorted(golden_positives, key=lambda record: record["id"])
    if not bases:
        return records
    base_index = 0
    while len(records) < refusal_min:
        base = bases[base_index % len(bases)]
        rule = REFUSAL_MUTATION_RULES[len(records) % len(REFUSAL_MUTATION_RULES)]
        base_index += 1
        if base_index > len(bases) * len(REFUSAL_MUTATION_RULES) * 2:
            break  # базы исчерпаны, больше применимых мутаций нет
        pair = pairs_by_id.get(base["id"])
        if pair is None:
            continue
        mode = best_mode_for_tool(pair.tool, tool_modes)
        if mode is None:
            continue
        allowlist = allowlists.get(mode, [])
        if not allowlist:
            continue
        clause = _mutation_clause(
            rule, pair, allowlist, schemas, seed, known_tools
        )
        if clause is None:
            continue
        mutated_replica = pair.replica + clause
        record = build_record(
            pair,
            mode=mode,
            allowlist=allowlist,
            schemas=schemas,
            split="golden",
            replica=mutated_replica,
            synthetic=True,
            mutation=rule,
            force_null=True,
        )
        if record["id"] in seen_ids:
            continue
        seen_ids.add(record["id"])
        records.append(record)
    return records


# --------------------------------------------------------------------------- #
# Сборка, карточка, CLI
# --------------------------------------------------------------------------- #


def _write_jsonl(path: Path, records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    payload = "".join(
        json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
        for record in records
    ).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(payload)
    os.replace(tmp, path)
    return {
        "sha256": hashlib.sha256(payload).hexdigest(),
        "bytes": len(payload),
        "records": len(records),
    }


def _resolve_ledger(raw: Optional[str], repo: Path) -> Path:
    if raw:
        path = Path(raw).expanduser()
        if not path.is_absolute():
            path = repo / path
        if not path.exists():
            raise MinerError(f"{raw}: журнал режимов не найден")
        return path
    for candidate in DEFAULT_LEDGER_CANDIDATES:
        path = (repo / candidate).expanduser()
        if path.exists():
            return path
    raise MinerError(
        "журнал режимов не найден; задайте --ledger "
        f"(кандидаты: {', '.join(DEFAULT_LEDGER_CANDIDATES)})"
    )


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Добытчик реальных пар «реплика → вызов» для роли R2 (H15 §5 A4/A5)",
    )
    parser.add_argument("--repo", default=".", help="корень репозитория")
    parser.add_argument(
        "--sessions",
        default=DEFAULT_SESSIONS_DIR,
        help="каталог журналов сессий *.jsonl (по умолчанию "
        f"{DEFAULT_SESSIONS_DIR})",
    )
    parser.add_argument(
        "--ledger",
        default=None,
        help="журнал режимов mode-ledger.jsonl (по умолчанию ищется в "
        ".arch-handoff кейса и соседнего репозитория)",
    )
    parser.add_argument(
        "--modes-dir",
        default=None,
        help="каталог assets/modes/*.yaml archspine (allowlist из yaml "
        "перекрывает журнал режимов)",
    )
    parser.add_argument(
        "--tool-schemas",
        default=None,
        help="файл/каталог JSON-схем инструментов MCP",
    )
    parser.add_argument("--out", required=True, help="train.jsonl (реальные пары)")
    parser.add_argument(
        "--golden-out", required=True, help="golden.jsonl (реальные, дословные)"
    )
    parser.add_argument(
        "--refusal-out",
        required=True,
        help="golden_refusal.jsonl (синтетические null-мутации)",
    )
    parser.add_argument("--card", required=True, help="card.json")
    parser.add_argument("--golden-frac", type=float, default=0.10)
    parser.add_argument(
        "--replica-char-limit",
        type=int,
        default=500,
        help="потолок длины реплики в символах (по умолчанию 500)",
    )
    parser.add_argument(
        "--refusal-min",
        type=int,
        default=50,
        help="минимальный размер сплита golden_refusal (H15 §5 A5)",
    )
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument(
        "--max-pairs",
        type=int,
        default=None,
        help="ограничение числа пар (дымовой прогон; детерминизм сохраняется)",
    )
    return parser.parse_args(argv)


def mine(argv: Sequence[str]) -> dict[str, Any]:
    """Полный проход майнера; возвращает карточку."""
    args = parse_args(list(argv))
    if not 0 <= args.golden_frac < 1:
        raise MinerError("--golden-frac должен быть в [0, 1)")
    if args.replica_char_limit < REPLICA_MIN_CHARS:
        raise MinerError(
            f"--replica-char-limit должен быть ≥ {REPLICA_MIN_CHARS}"
        )
    repo = Path(args.repo).expanduser()
    ledger = _resolve_ledger(args.ledger, repo)
    tool_modes, mode_events = load_ledger_mode_tools(ledger)
    allowlists = ledger_allowlists(tool_modes)
    refusal_mode = busiest_mode(mode_events)

    schemas, schemas_found = roles.load_tool_schemas(
        roles._resolve_dir(args.tool_schemas, (), repo)
        if args.tool_schemas
        else None
    )
    if args.modes_dir:
        modes_dir = Path(args.modes_dir).expanduser()
        if not modes_dir.is_absolute():
            modes_dir = repo / modes_dir
        yaml_allowlists, _stats = roles.load_modes_allowlists(modes_dir)
        if yaml_allowlists:
            allowlists = yaml_allowlists
            for mode, tools in ledger_allowlists(tool_modes).items():
                allowlists.setdefault(mode, tools)

    files = session_paths(args.sessions)
    pairs, read_stats = iter_session_pairs(files, repo)
    if args.max_pairs is not None:
        pairs = pairs[: args.max_pairs]
    classified, filters = classify_pairs(
        pairs, tool_modes, schemas, args.replica_char_limit
    )

    records: list[dict[str, Any]] = []
    pairs_by_id: dict[str, MinedPair] = {}
    for pair in classified:
        if pair.pair_kind == "positive":
            mode = best_mode_for_tool(pair.tool, tool_modes)
        else:
            mode = refusal_mode
        if mode is None:  # pragma: no cover — classify уже отфильтровал
            continue
        allowlist = allowlists.get(mode, [])
        if pair.pair_kind == "positive":
            if pair.tool not in allowlist:
                filters["allowlist_gap"] = filters.get("allowlist_gap", 0) + 1
                continue
            record = build_record(
                pair, mode=mode, allowlist=allowlist, schemas=schemas, split="train"
            )
        else:
            if pair.tool in allowlist:
                filters["refusal_tool_inside_allowlist"] = (
                    filters.get("refusal_tool_inside_allowlist", 0) + 1
                )
                continue
            record = build_record(
                pair,
                mode=mode,
                allowlist=allowlist,
                schemas=schemas,
                split="train",
                refusal_reason="tool_outside_allowlist",
            )
        pairs_by_id[record["id"]] = pair
        records.append(record)

    records, demoted = assign_mined_splits(records, args.seed, args.golden_frac)
    for record in records:
        errors = roles.validate_record(record)
        if errors:
            raise MinerError(
                f"встроенная валидация схемы: {record.get('id')}: "
                + "; ".join(errors)
            )

    train = sorted(
        (r for r in records if r["meta"]["split"] == "train"),
        key=lambda r: r["id"],
    )
    golden = sorted(
        (r for r in records if r["meta"]["split"] == "golden"),
        key=lambda r: r["id"],
    )
    golden_ids = {record["id"] for record in golden}
    golden_positives = [
        record for record in golden if record["meta"].get("expected") is not None
    ]
    known_tools = sorted(
        set(schemas) | set(roles.R2_FALLBACK_SCHEMAS) | set(tool_modes)
    )
    refusal_records = build_golden_refusal(
        golden_positives,
        pairs_by_id,
        allowlists,
        schemas,
        tool_modes,
        args.seed,
        args.refusal_min,
        known_tools,
    )
    for record in refusal_records:
        errors = roles.validate_record(record)
        if errors:
            raise MinerError(
                f"валидация golden_refusal: {record.get('id')}: " + "; ".join(errors)
            )
        assert record["id"] not in golden_ids  # синтетика не в golden (A5)

    train_out = _write_jsonl(Path(args.out).expanduser(), train)
    golden_out = _write_jsonl(Path(args.golden_out).expanduser(), golden)
    refusal_out = _write_jsonl(
        Path(args.refusal_out).expanduser(), refusal_records
    )

    positives = [r for r in records if r["meta"].get("expected") is not None]
    refusals_real = [r for r in records if r["meta"].get("expected") is None]
    replicas = [len(p.replica) for p in classified]
    tool_counter: dict[str, int] = {}
    for pair in classified:
        tool_counter[pair.tool] = tool_counter.get(pair.tool, 0) + 1
    golden_null = sum(
        1
        for r in golden
        if r["meta"].get("expected") is None
        and r["meta"].get("notes") == "real_refusal"
    )
    card = {
        "schema": MINER_CARD_SCHEMA,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "role_contract": roles.ROLE_CONTRACT,
        "seed": args.seed,
        "golden_frac": args.golden_frac,
        "sources": {
            "sessions": str(Path(args.sessions).expanduser()),
            "ledger": roles.portable_source(ledger, repo),
            "tool_schemas": (
                roles.portable_source(Path(args.tool_schemas).expanduser(), repo)
                if schemas_found and args.tool_schemas
                else "builtin"
            ),
            "modes_dir": args.modes_dir,
        },
        "read_stats": read_stats,
        "pairs_classified": len(classified),
        "filters": dict(sorted(filters.items())),
        "counts": {
            "total_records": len(records),
            "train": len(train),
            "golden": len(golden),
            "golden_refusal": len(refusal_records),
            "positives": len(positives),
            "real_refusals": len(refusals_real),
            "golden_real_refusals": golden_null,
            "golden_positives": len(golden_positives),
            "golden_demoted_for_ngrams": demoted,
        },
        "replica_chars": {
            "min": min(replicas) if replicas else 0,
            "median": int(statistics.median(replicas)) if replicas else 0,
            "p90": (
                sorted(replicas)[int(len(replicas) * 0.9)] if replicas else 0
            ),
            "max": max(replicas) if replicas else 0,
            "limit": args.replica_char_limit,
        },
        "tools": dict(sorted(tool_counter.items(), key=lambda kv: -kv[1])),
        "scale": {
            "note": (
                "объём добытых пар — реальная история сессий, а не бюджет "
                "8M токенов ADR-071; масштабирование — флагами без правки кода"
            ),
            "refusal_min": args.refusal_min,
            "max_pairs": args.max_pairs,
        },
        "license": {
            "sessions": (
                "internal: журналы сессий харнесса; внешнее распространение "
                "запрещено (AD-6/C-021)"
            ),
            "ledger": (
                "internal: журнал режимов репозитория кейса; только чтение"
            ),
        },
        "outputs": {
            "train": train_out,
            "golden": golden_out,
            "golden_refusal": refusal_out,
        },
    }
    card_path = Path(args.card).expanduser()
    card_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = card_path.with_name(card_path.name + ".tmp")
    tmp.write_text(
        json.dumps(card, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    os.replace(tmp, card_path)
    return card


def main(argv: Optional[Sequence[str]] = None) -> int:
    try:
        card = mine(sys.argv[1:] if argv is None else list(argv))
    except MinerError as exc:
        print(f"mine_r2_pairs: {exc}", file=sys.stderr)
        return 2
    counts = card["counts"]
    print(
        f"mine_r2_pairs: pairs={card['pairs_classified']} "
        f"train={counts['train']} golden={counts['golden']} "
        f"golden_refusal={counts['golden_refusal']} "
        f"real_refusals={counts['real_refusals']}",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
