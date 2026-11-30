#!/usr/bin/env python3
"""SFT-набор R9 на минимальных оракульных контрактах — эксперимент B (W2-12).

Вопрос эксперимента (предрегистрация): ``false_complete`` и
``invented_step_refs`` — проблема ЦЕЛЕЙ (шаблонные фразы «учтён по журналу
step:<id>» в исходных целях R9) или предел 40M-базы?  Чтобы ответить, против
инкумбента v2d меняется ровно одна вещь — цель ассистента:

* **префикс не трогается.**  ``system`` и ``user`` (уже в рендере ``compact-v1``)
  переносятся побайтно; раскладка ``chat-v1`` применяется стадией SFT
  (``net.data.message_token_mask``) к тем же ``messages`` — префикс обучения
  совпадает с v2d по построению (тест идентичности — ``tools/tests/
  test_build_r9_oracle_sft.py``);
* **цель — минимальный оракульный контракт** той же функцией, что пишет
  контрольная нога ADR-086 (``teacher_think.minimal_r9_contract``, вызывается
  из ``tools/build_role_think_sft.py``): ``{"status": <оракул>,
  "assumptions": [], "open_questions": [], "conflicts_with_prior_decisions": []}``
  компактным JSON без пробелов после ``:`` и ``,``;
* **оракул — по видимому журналу.**  Шаги извлекаются из user-сообщения тем же
  извлекателем, что у контрольной ноги (``teacher_think.journal_steps``:
  таблица compact-v1, JSON-массив, затем ``collect_journal``), статус считает
  канонический оракул ``build_role_sft.oracle_status``.  Для обрезанных рендером
  записей («… (+N шагов не показано)») статус считается по показанным строкам:
  модель может вывести только то, что видит.  Расхождения с исходной меткой
  считаются и пишутся в манифест (``label_flips_vs_source``), а не прячутся.

Вход — train R9 в рендере ``compact-v1`` (``train-compact-v1.jsonl`` /
``train-compact-v2.jsonl``), один или несколько ``--input``.  Вход обязан быть
неподвижной точкой рендера: повторный ``role_render.render_compact`` не меняет
``messages``.  Иначе — отказ (сырой вход подменял бы раскладку v2d); осознанно
разрешить сырой вход можно флагом ``--allow-raw`` — тогда рендер делает та же
функция, что собирала train v2d (``build_role_sft.render_train_prompt``).

Правила (fail-closed, нарушение — отказ сборки, а не тихой пропуск):

* запись валидна по ``axiom/role-sft-v1`` (``build_role_sft.validate_record``),
  роль R9, ровно ``[system, user, assistant]``, ``meta.split == "train"``
  (golden во входе train — отказ, AD-12);
* записей без видимого журнала цель не существует — пропускаются и считаются
  (``skipped.no_visible_journal``);
* ``id`` сохраняется от исходной записи (парность с v2d по ``id``); дубль ``id``
  с иным содержимым — отказ; одинаковые ``id`` по нескольким входам — считается;
* по умолчанию дедупликации по входу нет: множество записей то же, что у
  инкумбента (меняется только цель).  ``--dedup-inputs`` включает правило
  сборщика v2 (остаётся запись с наименьшим ``id``);
* AD-12: ``golden ∩ train = 0`` по ``id``.  С ``--golden`` пересечение
  пересчитывается, ненулевое — отказ до записи.  Без ``--golden`` статус
  ``not_checked`` — и ``verify`` считает это НЕУДАЧЕЙ, а не успехом.

Выход — каталог::

    train-oracle-v1.jsonl     # записи role-sft-v1, у ассистента минимальный контракт
    train-oracle-v1.ids.txt   # id по строке, по возрастанию (проверка golden ∩ train)
    manifest.json             # sha256, n, распределение статусов, провенанс

Сборка детерминирована: два прогона на тех же входах дают побайтно те же три
файла (в манифесте нет времени).  ``verify`` пересчитывает хеши, идентичность
``ids``-файла, для каждой записи — «цель == минимальный контракт оракула по
видимому журналу», неподвижную точку рендера и пересечение с golden; порча
одного байта в любом из трёх файлов — FAIL.  ``audit`` — только чтение: для
любого R9-jsonl (train, golden) считает расхождения метки с оракулом до и после
рендера ``compact-v1`` (потолок ``status_match`` на golden при рендере фасадом).

CLI::

    python3 tools/build_r9_oracle_sft.py build \\
        --input ~/gb10-shared/datasets/roles/roles-v1-s1337/r9/train-compact-v1.jsonl \\
        [--input ~/gb10-shared/datasets/roles/roles-v2-s1337/r9/train-compact-v2.jsonl] \\
        --golden ~/gb10-shared/datasets/roles/roles-v1-s1337/r9/golden.jsonl \\
        --out-dir ~/gb10-shared/datasets/roles/roles-r9-oracle-s1337/r9 \\
        [--tokenizer ~/gb10-shared/datasets/axiom-slice-v1/tokenizer/tokenizer.model] [--json]

    python3 tools/build_r9_oracle_sft.py verify <каталог> \\
        [--golden ~/gb10-shared/datasets/roles/roles-v1-s1337/r9/golden.jsonl] [--json]

    python3 tools/build_r9_oracle_sft.py audit \\
        --input ~/gb10-shared/datasets/roles/roles-v1-s1337/r9/golden.jsonl --first 150 \\
        [--out evidence/facts/r9-golden-oracle-floor-2026-11-29.json] [--json]

Коды возврата: ``0`` — сборка/проверка успешна; ``1`` — ``verify`` нашёл
расхождение; ``2`` — отказ входа.  GPU не нужен; только stdlib.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Optional, Sequence

CASE_DIR = Path(__file__).resolve().parent.parent
for _entry in (str(CASE_DIR), str(CASE_DIR / "tools")):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

import build_role_data_v2 as role_data_v2  # noqa: E402  (ключ дедупа по входу, TokenCounter)
import build_role_think_sft as role_think_sft  # noqa: E402  (контрольная нога ADR-086)
import build_role_sft as role_sft  # noqa: E402  (канонический оракул R9, рендер train)
import eval_roles  # noqa: E402  (чтение jsonl)
import role_render  # noqa: E402  (единственный рендерер compact-v1)
import teacher_think  # noqa: E402  (извлекатель журнала, контракт контрольной ноги)

#: Схемы манифеста набора, отчёта проверки и отчёта аудита.
MANIFEST_SCHEMA = "axiom-r9-oracle-sft-manifest/1"
VERIFY_SCHEMA = "axiom-r9-oracle-sft-verify/1"
AUDIT_SCHEMA = "axiom-r9-oracle-audit/1"
BUILDER_NAME = "tools/build_r9_oracle_sft.py"

#: Имена файлов набора.
TRAIN_FILE = "train-oracle-v1.jsonl"
IDS_FILE = "train-oracle-v1.ids.txt"
MANIFEST_FILE = "manifest.json"

#: Рецепт, относительно которого меняется только цель (инкумбент v2d).
RECIPE_REF = "v2d"
ORACLE_NAME = "status_from_journal"
TARGET_NAME = "minimal_r9_contract"
ROLE_CONTRACT = role_sft.ROLE_CONTRACT
R9_STATUSES = tuple(role_sft.R9_STATUSES)
MESSAGE_ROLES = ("system", "user", "assistant")

#: ``seq_len`` рецепта v2d: окно упаковки, в которое цель должна поместиться.
DEFAULT_SEQ_LEN = 512

#: Лицензия по умолчанию: набор — производный train R9 снапшотов roles-*-s1337
#: (журналы evidence репозитория кейса), внешнее распространение запрещено.
DEFAULT_LICENSE = (
    "internal: производный набор от roles-v1-s1337/r9/train-compact-v1 и "
    "roles-v2-s1337/r9/train-compact-v2 (журналы evidence репозитория кейса); "
    "внешнее распространение запрещено (AD-6/C-021); в карточках источника "
    "лицензия не объявлена"
)

# Переиспользование, не копия: те же объекты функций, что у контура.
oracle_status = role_sft.oracle_status
journal_steps = teacher_think.journal_steps
minimal_r9_contract = teacher_think.minimal_r9_contract
render_compact = role_render.render_compact
is_truncated = role_render.is_truncated
validate_record = role_sft.validate_record
render_train_prompt = role_sft.render_train_prompt
record_input_key = role_data_v2.record_input_key
dump_jsonl = role_think_sft.dump_jsonl

# Контрольная нога ADR-086 обязана звать ровно этот объект функции.
if role_think_sft.teacher_think.minimal_r9_contract is not minimal_r9_contract:
    raise RuntimeError(
        "teacher_think.minimal_r9_contract и функция контрольной ноги "
        "build_role_think_sft — разные объекты: переиспользование нарушено"
    )


class BuildError(RuntimeError):
    """Сборка/проверка невозможна: вход или инвариант нарушен."""


# ---------------------------------------------------------------------------
# Хеши, пути, JSONL
# ---------------------------------------------------------------------------


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    try:
        return sha256_bytes(path.read_bytes())
    except OSError as exc:
        raise BuildError(f"не читается {path}: {exc}") from exc


def portable_path(path: Path | str) -> str:
    return teacher_think.portable_path(path)


def resolve_portable(path: Path | str) -> Path:
    """Обратное развёртывание: ``$HOME/…`` и ``~/…`` → абсолютный путь."""
    return Path(os.path.expandvars(os.path.expanduser(str(path))))


def resolve_declared_golden(root: Path, path_text: str) -> Optional[Path]:
    """Найти golden, заявленный в манифесте; ``None`` — не найден (verify FAIL).

    ``portable_path`` (C-054) хранит домашние пути как ``$HOME/…``, а чужие
    абсолютные — только именем файла, поэтому одного развёртывания мало:
    путь пробуется как есть (абсолютный/``$HOME``), затем рядом с каталогом
    набора, рядом с его родителем и в текущем каталоге.  Возвращается первый
    существующий файл; если не найден ни один — ``None``, и проверка падает,
    а не пропускается.
    """
    raw = resolve_portable(path_text)
    candidates = (
        [raw]
        if raw.is_absolute()
        else [root / raw, root.parent / raw, Path.cwd() / raw]
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    try:
        return eval_roles._read_jsonl(path)
    except eval_roles.InputError as exc:
        raise BuildError(str(exc)) from exc


def parse_jsonl(payload: bytes) -> list[dict[str, Any]]:
    """Разобрать байты jsonl; любая порча — ``BuildError`` (не тихой пропуск)."""
    records: list[dict[str, Any]] = []
    try:
        text = payload.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise BuildError(f"jsonl не UTF-8: {exc}") from exc
    for number, line in enumerate(text.split("\n"), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            record = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise BuildError(f"строка {number}: не JSON: {exc}") from exc
        if not isinstance(record, dict):
            raise BuildError(f"строка {number}: запись не объект")
        records.append(record)
    return records


def canonical_json(value: Any) -> str:
    """Каноническая строка для сравнения записей (ключи отсортированы)."""
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def write_bytes_atomic(path: Path, payload: bytes) -> None:
    teacher_think.write_bytes_atomic(path, payload)


def dump_json(value: Any) -> bytes:
    return (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def _status_block(counter: Counter) -> dict[str, int]:
    """Распределение статусов: все три ключа всегда присутствуют."""
    return {status: int(counter.get(status, 0)) for status in R9_STATUSES}


def _sorted_counter(counter: Counter) -> dict[str, int]:
    return {key: int(counter[key]) for key in sorted(counter)}


# ---------------------------------------------------------------------------
# Префикс chat-v1: что стадия SFT кодирует до содержимого ассистента
# ---------------------------------------------------------------------------


def assistant_message(record: dict[str, Any]) -> dict[str, Any]:
    return record["messages"][2]


def user_text(record: dict[str, Any]) -> str:
    return str(record["messages"][1]["content"])


def prefix_pieces(record: dict[str, Any]) -> list[tuple[str, str]]:
    """Куски, которые ``net.data.message_token_mask`` кодирует до цели.

    Проекция формата хода ``<|role|>`` + содержимое + EOS: до ассистента —
    полные ходы system/user, затем маркер ассистента.  Токен-в-токен
    идентичность проверяется тестом на самой ``message_token_mask`` (jax);
    побайтовая идентичность этих кусков — её достаточное условие.
    """
    pieces: list[tuple[str, str]] = []
    for message in record["messages"]:
        role = str(message["role"])
        pieces.append(("marker", f"<|{role}|>"))
        if role == "assistant":
            break
        pieces.append(("content", str(message["content"])))
        pieces.append(("eos", ""))
    return pieces


def prefix_bytes(record: dict[str, Any]) -> bytes:
    return "".join(text for _kind, text in prefix_pieces(record)).encode("utf-8")


def is_compact_fixed_point(record: dict[str, Any]) -> bool:
    """Повторный рендер ``compact-v1`` не меняет ``messages``."""
    return render_compact(record["messages"]) == record["messages"]


def visible_oracle_status(record: dict[str, Any]) -> Optional[str]:
    """Статус оракула по видимому модели журналу; ``None`` — журнала нет."""
    steps = journal_steps(user_text(record))
    if not steps:
        return None
    return oracle_status(steps)


def record_shape_errors(record: Any) -> list[str]:
    """Ошибки контракта/формы R9-записи (пусто — запись корректна)."""
    if not isinstance(record, dict):
        return ["запись не объект"]
    errors = list(validate_record(record))
    if record.get("role") != "R9":
        errors.append(f"роль {record.get('role')!r}, ожидается R9")
    messages = record.get("messages")
    roles = (
        tuple(str(message.get("role")) for message in messages)
        if isinstance(messages, list)
        else ()
    )
    if roles != MESSAGE_ROLES:
        errors.append(f"ходы {roles}, ожидается system/user/assistant")
    return errors


# ---------------------------------------------------------------------------
# Одна запись: исходная → оракульная
# ---------------------------------------------------------------------------


def oracle_record(record: dict[str, Any]) -> Optional[dict[str, Any]]:
    """Запись с целью = минимальный контракт оракула; ``None`` — журнала нет.

    ``system``/``user`` и порядок ключей переносятся глубокой копией без
    изменений; заменяется только ``content`` ассистента (и ``meta.expected``
    как его разбор).  Провенанс — ``meta.oracle_sft``.
    """
    status = visible_oracle_status(record)
    if status is None:
        return None
    target = minimal_r9_contract(status)
    new = copy.deepcopy(record)
    assistant_message(new)["content"] = target
    new["meta"]["expected"] = json.loads(target)
    new["meta"]["oracle_sft"] = {
        "recipe_ref": RECIPE_REF,
        "target": TARGET_NAME,
        "source_status": record["meta"]["expected"]["status"],
        "visible_steps": len(journal_steps(user_text(record))),
        "visible_truncated": is_truncated(user_text(record)),
        "source_target_chars": len(str(assistant_message(record)["content"])),
    }
    return new


class TokenMeasure:
    """Длины кусков записи в токенах; без токенизатора — прокси ``len/4``."""

    def __init__(self, tokenizer: Optional[str]) -> None:
        self.path: Optional[str] = None
        self.sha256: Optional[str] = None
        self.tokenizer = None
        self.measure_name = "proxy len/4 (токенизатор не задан)"
        if tokenizer:
            path = Path(os.path.expanduser(str(tokenizer)))
            if not path.is_file():
                raise BuildError(f"токенизатор не найден: {tokenizer}")
            try:
                counter = role_data_v2.TokenCounter(path)
            except role_data_v2.BuildError as exc:
                raise BuildError(str(exc)) from exc
            self.tokenizer = counter.tokenizer
            self.sha256 = counter.sha256
            self.path = portable_path(path)
            self.measure_name = counter.measure

    def n(self, text: str) -> int:
        if self.tokenizer is None:
            return -(-len(text) // 4)
        return len(self.tokenizer.encode(text))

    def measure(
        self, source: dict[str, Any], new: dict[str, Any], seq_len: int
    ) -> dict[str, Any]:
        """Где цель попадает в окно упаковки ``BOS + tokens[:seq_len-2] + EOS``.

        ``prefix`` — токены до цели (BOS + ходы system/user + маркер
        ассистента), ``*_target`` — цель + EOS хода.  ``place``: ``fits`` —
        цель целиком в окне; ``target_cut`` — цель обрезана; ``no_target`` —
        цели в окне нет.
        """
        prefix = 1  # BOS упаковки (net.data.pack_sequence_masked)
        for kind, text in prefix_pieces(new):
            prefix += self.n(text) + (1 if kind == "eos" else 0)
        source_target = self.n(str(assistant_message(source)["content"])) + 1
        oracle_target = self.n(str(assistant_message(new)["content"])) + 1
        limit = seq_len - 2

        def place(target: int) -> str:
            if prefix >= limit:
                return "no_target"
            return "target_cut" if prefix + target > limit else "fits"

        return {
            "prefix": prefix,
            "source_target": source_target,
            "oracle_target": oracle_target,
            "source_place": place(source_target),
            "oracle_place": place(oracle_target),
        }


def _percentile(values: Sequence[int], quantile: float) -> Optional[int]:
    return role_sft._nearest_rank(list(values), quantile)


def window_stats(
    measures: Sequence[dict[str, Any]], measure: TokenMeasure, seq_len: int
) -> dict[str, Any]:
    """Статистика окна: помещается ли цель (исходная и оракульная) в ``seq_len``."""

    def block(place_key: str, target_key: str) -> dict[str, Any]:
        places = Counter(item[place_key] for item in measures)
        targets = [int(item[target_key]) for item in measures]
        total = len(measures)
        return {
            "fits": places["fits"],
            "target_cut": places["target_cut"],
            "no_target": places["no_target"],
            "target_complete_share": round(places["fits"] / total, 6)
            if total
            else 0.0,
            "target_tokens_p50": _percentile(targets, 0.50),
            "target_tokens_p90": _percentile(targets, 0.90),
            "target_tokens_max": max(targets) if targets else None,
        }

    prefixes = [int(item["prefix"]) for item in measures]
    return {
        "measure": measure.measure_name,
        "tokenizer_sha256": measure.sha256,
        "seq_len": seq_len,
        "limit_tokens": seq_len - 2,
        "n": len(measures),
        "prefix_tokens_p50": _percentile(prefixes, 0.50),
        "prefix_tokens_p90": _percentile(prefixes, 0.90),
        "source_target": block("source_place", "source_target"),
        "oracle_target": block("oracle_place", "oracle_target"),
    }


def input_groups(records: Sequence[dict[str, Any]], label_of) -> dict[str, Any]:
    """Группы одинакового входа (system+user) и конфликты меток внутри группы."""
    groups: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        groups.setdefault(record_input_key(record), []).append(record)
    multi = [group for group in groups.values() if len(group) > 1]
    conflicting = [group for group in multi if len({label_of(r) for r in group}) > 1]
    return {
        "groups": len(multi),
        "extra_records": sum(len(group) - 1 for group in multi),
        "conflicting_label_groups": len(conflicting),
        "conflicting_label_records": sum(len(group) for group in conflicting),
    }


# ---------------------------------------------------------------------------
# Golden (AD-12)
# ---------------------------------------------------------------------------


def golden_intersection(train_ids: Sequence[str], golden: Sequence[Path]) -> dict[str, Any]:
    """AD-12: пересечение по ``id``; статус ``ok`` — только когда измерено."""
    refs: list[dict[str, Any]] = []
    golden_ids: set[str] = set()
    for path in golden:
        if not path.is_file():
            raise BuildError(f"golden не найден: {path}")
        records = read_jsonl(path)
        for index, record in enumerate(records, start=1):
            record_id = record.get("id")
            if not isinstance(record_id, str) or not record_id:
                raise BuildError(
                    f"{portable_path(path)}:{index}: golden-запись без id"
                )
            golden_ids.add(record_id)
        refs.append(
            {
                "path": portable_path(path),
                "sha256": sha256_file(path),
                "records": len(records),
            }
        )
    inter = sorted(set(train_ids) & golden_ids)
    return {
        "status": "ok",
        "golden": refs,
        "golden_ids": len(golden_ids),
        "golden_excluded": sum(int(ref["records"]) for ref in refs),
        "intersection_ids": len(inter),
        "intersection_first": inter[:5],
    }


# ---------------------------------------------------------------------------
# build
# ---------------------------------------------------------------------------


def _dedup(
    pairs: Sequence[tuple[dict[str, Any], dict[str, Any]]],
    measures: dict[str, dict[str, Any]],
    skipped: Counter,
    *,
    dedup_inputs: bool,
) -> list[dict[str, Any]]:
    """Дубль ``id`` (одинаковые — считать, разные — отказ); опция — дедуп по входу."""
    kept: dict[str, dict[str, Any]] = {}
    source_json: dict[str, str] = {}
    for source, new in pairs:
        record_id = new["id"]
        if record_id in kept:
            if source_json[record_id] != canonical_json(source):
                raise BuildError(
                    f"конфликт id {record_id}: записи с одним id различаются "
                    "в источниках"
                )
            skipped["duplicate_id"] += 1
            continue
        source_json[record_id] = canonical_json(source)
        kept[record_id] = new
    records = list(kept.values())
    if not dedup_inputs:
        return records
    seen: set[str] = set()
    deduped: list[dict[str, Any]] = []
    for record in sorted(records, key=lambda item: item["id"]):
        key = record_input_key(record)
        if key in seen:
            skipped["duplicate_input"] += 1
            measures.pop(record["id"], None)
            continue
        seen.add(key)
        deduped.append(record)
    return deduped


def build(args: argparse.Namespace) -> dict[str, Any]:
    inputs = [Path(item).expanduser() for item in args.input]
    if not inputs:
        raise BuildError("нужен хотя бы один --input")
    out_dir = Path(args.out_dir).expanduser()
    seq_len = int(args.seq_len)
    if seq_len < 16:
        raise BuildError("--seq-len должен быть >= 16")
    dedup_inputs = bool(args.dedup_inputs)

    measure = TokenMeasure(args.tokenizer)
    skipped: Counter[str] = Counter()
    input_refs: list[dict[str, Any]] = []
    pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    measures: dict[str, dict[str, Any]] = {}
    rendered_now = 0

    for path in inputs:
        if not path.is_file():
            raise BuildError(f"вход не найден: {path}")
        records = read_jsonl(path)
        input_refs.append(
            {
                "path": portable_path(path),
                "sha256": sha256_file(path),
                "records": len(records),
            }
        )
        for index, record in enumerate(records, start=1):
            where = f"{portable_path(path)}:{index}"
            if str(record.get("role", "")).upper() != "R9":
                skipped["other_role"] += 1
                continue
            errors = record_shape_errors(record)
            if errors:
                raise BuildError(f"{where}: {'; '.join(errors)}")
            if record["meta"].get("split") != "train":
                raise BuildError(
                    f"{where}: meta.split={record['meta'].get('split')!r} — на "
                    "входе не train; golden в обучении запрещён (AD-12)"
                )
            source = record
            if not is_compact_fixed_point(source):
                if not args.allow_raw:
                    raise BuildError(
                        f"{where}: вход не в рендере compact-v1 (повторный рендер "
                        "меняет messages); подайте train-compact-v*.jsonl либо "
                        "осознанно --allow-raw"
                    )
                source = copy.deepcopy(record)
                render_train_prompt([source])
                rendered_now += 1
            new = oracle_record(source)
            if new is None:
                skipped["no_visible_journal"] += 1
                continue
            measures[new["id"]] = measure.measure(source, new, seq_len)
            pairs.append((source, new))

    records = _dedup(pairs, measures, skipped, dedup_inputs=dedup_inputs)
    if not records:
        raise BuildError("ни одна запись не получила оракульную цель — собирать нечего")
    records.sort(key=lambda item: item["id"])
    train_ids = [record["id"] for record in records]

    status_distribution = Counter(
        record["meta"]["expected"]["status"] for record in records
    )
    source_distribution = Counter(
        record["meta"]["oracle_sft"]["source_status"] for record in records
    )
    flips: Counter[str] = Counter()
    flips_in_untruncated = 0
    truncated = 0
    hard_negative = 0
    for record in records:
        info = record["meta"]["oracle_sft"]
        truncated += int(bool(info["visible_truncated"]))
        hard_negative += int(record["meta"].get("notes") == "hard_negative")
        if info["source_status"] != record["meta"]["expected"]["status"]:
            flips[f"{info['source_status']}->{record['meta']['expected']['status']}"] += 1
            flips_in_untruncated += int(not info["visible_truncated"])

    input_records = sum(int(ref["records"]) for ref in input_refs)
    skipped_block = {
        "other_role": int(skipped["other_role"]),
        "no_visible_journal": int(skipped["no_visible_journal"]),
        "duplicate_id": int(skipped["duplicate_id"]),
        "duplicate_input": int(skipped["duplicate_input"]),
    }
    arithmetic_ok = len(records) + sum(skipped_block.values()) == input_records
    if not arithmetic_ok:
        raise BuildError(
            "арифметика счётчиков не сходится: "
            f"{len(records)} + {sum(skipped_block.values())} != {input_records}"
        )

    if args.golden:
        golden_check = golden_intersection(
            train_ids, [Path(item).expanduser() for item in args.golden]
        )
        if golden_check["intersection_ids"]:
            raise BuildError(
                "golden ∩ train ≠ 0 по id (AD-12): "
                + ", ".join(golden_check["intersection_first"])
            )
    else:
        golden_check = {"status": "not_checked"}

    warnings: list[str] = []
    if not args.golden:
        warnings.append(
            "golden не задан: пересечение golden ∩ train не измерено (verify "
            "даёт FAIL, пока не подан --golden)"
        )
    if flips_in_untruncated:
        warnings.append(
            f"label_flips_in_untruncated={flips_in_untruncated}: исходная метка "
            "расходится с оракулом на необрезанных записях (шум меток источника)"
        )
    if skipped_block["no_visible_journal"]:
        warnings.append(
            f"skipped.no_visible_journal={skipped_block['no_visible_journal']}: "
            "записи без видимого журнала исключены (цель для них не существует)"
        )

    train_bytes = dump_jsonl(records)
    ids_payload = ("".join(f"{record_id}\n" for record_id in train_ids)).encode("utf-8")
    manifest = {
        "schema": MANIFEST_SCHEMA,
        "builder": BUILDER_NAME,
        "role": "R9",
        "role_contract": ROLE_CONTRACT,
        "experiment": {
            "line": "W2-12",
            "name": "B",
            "decision_refs": [
                "ADR-082 (контракт выхода, пороги роли)",
                "ADR-086 п. 6 (контрольная нога: оракул вместо шаблонных целей)",
                "ADR-083 (chat-v1)",
                "ADR-080/081 (снапшот, holdout)",
                "AD-4/AD-8/AD-12",
            ],
            "changed_vs_recipe": "target only (assistant.content)",
        },
        "recipe_ref": RECIPE_REF,
        "oracle": {
            "name": ORACLE_NAME,
            "status": "build_role_sft.oracle_status",
            "journal": "teacher_think.journal_steps",
            "contract": "teacher_think.minimal_r9_contract",
            "contract_shared_with": (
                "tools/build_role_think_sft.py (контрольная нога ADR-086) — "
                "тот же объект функции"
            ),
            "scope": "visible journal: по показанным модели строкам после compact-v1",
        },
        "render": {
            "id": role_render.RENDER_ID,
            "max_chars": role_render.DEFAULT_MAX_CHARS,
            "prefix": "byte-identical to source (system/user untouched)",
            "chat_layout": (
                "chat-v1 — применяется стадией SFT (net.data.message_token_mask) "
                "к тем же messages; в файл не входит"
            ),
            "input_mode": (
                "raw rendered by build_role_sft.render_train_prompt (--allow-raw)"
                if args.allow_raw
                else "compact fixed point"
            ),
        },
        "id_policy": "source id (парность с v2d по id)",
        "dedup_inputs": dedup_inputs,
        "license": list(args.license) if args.license else [DEFAULT_LICENSE],
        "inputs": input_refs,
        "outputs": {
            "train": {
                "path": TRAIN_FILE,
                "sha256": sha256_bytes(train_bytes),
                "bytes": len(train_bytes),
                "records": len(records),
            },
            "ids": {
                "path": IDS_FILE,
                "sha256": sha256_bytes(ids_payload),
                "bytes": len(ids_payload),
                "records": len(train_ids),
            },
        },
        "n": len(records),
        "counts": {
            "input_records": input_records,
            "output_records": len(records),
            "skipped": skipped_block,
            "rendered_now": rendered_now,
            "arithmetic_ok": arithmetic_ok,
        },
        "status_distribution": _status_block(status_distribution),
        "source_status_distribution": _status_block(source_distribution),
        "label_flips_vs_source": {
            "count": int(sum(flips.values())),
            "by_pair": _sorted_counter(flips),
            "in_truncated": int(sum(flips.values())) - flips_in_untruncated,
            "in_untruncated": flips_in_untruncated,
        },
        "truncated_records": truncated,
        "hard_negative": hard_negative,
        "input_groups": input_groups(
            records, lambda record: record["meta"]["oracle_sft"]["source_status"]
        ),
        "window": window_stats(
            [measures[record_id] for record_id in train_ids], measure, seq_len
        ),
        "golden_check": golden_check,
        "warnings": warnings,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    write_bytes_atomic(out_dir / TRAIN_FILE, train_bytes)
    write_bytes_atomic(out_dir / IDS_FILE, ids_payload)
    write_bytes_atomic(out_dir / MANIFEST_FILE, dump_json(manifest))
    return manifest


# ---------------------------------------------------------------------------
# verify
# ---------------------------------------------------------------------------


class _Checks:
    def __init__(self) -> None:
        self.items: list[dict[str, Any]] = []

    def add(self, name: str, ok: Optional[bool], details: Any = None) -> bool:
        item: dict[str, Any] = {"name": name, "ok": bool(ok)}
        if details is not None:
            item["details"] = details
        self.items.append(item)
        return bool(ok)

    @property
    def passed(self) -> bool:
        return bool(self.items) and all(item["ok"] for item in self.items)


def _first(values: Sequence[int], limit: int = 5) -> list[int]:
    return [int(value) for value in values[:limit]]


def _verify_records(records: Sequence[dict[str, Any]], checks: _Checks) -> None:
    bad_shape: list[int] = []
    bad_split: list[int] = []
    bad_contract: list[int] = []
    bad_expected: list[int] = []
    bad_fixed_point: list[int] = []
    bad_refs: list[int] = []
    bad_provenance: list[int] = []
    status_of: dict[str, Optional[str]] = {}
    for index, record in enumerate(records, start=1):
        errors = record_shape_errors(record)
        if errors:
            bad_shape.append(index)
            continue
        if record["meta"].get("split") != "train":
            bad_split.append(index)
        content = str(assistant_message(record)["content"])
        status = visible_oracle_status(record)
        status_of[record["id"]] = status
        if status is None or content != minimal_r9_contract(status):
            bad_contract.append(index)
        try:
            if record["meta"].get("expected") != json.loads(content):
                bad_expected.append(index)
        except json.JSONDecodeError:
            bad_expected.append(index)
        if not is_compact_fixed_point(record):
            bad_fixed_point.append(index)
        if "step:" in content or "step:" in json.dumps(
            record["meta"].get("expected"), ensure_ascii=False
        ):
            bad_refs.append(index)
        info = record["meta"].get("oracle_sft")
        if (
            not isinstance(info, dict)
            or info.get("recipe_ref") != RECIPE_REF
            or info.get("target") != TARGET_NAME
            or info.get("source_status") not in R9_STATUSES
        ):
            bad_provenance.append(index)
    checks.add("records_contract_role_sft_v1", not bad_shape, _first(bad_shape) or None)
    checks.add("records_split_train", not bad_split, _first(bad_split) or None)
    checks.add(
        "target_equals_minimal_oracle_contract",
        not bad_contract,
        {"count": len(bad_contract), "first": _first(bad_contract)},
    )
    checks.add("meta_expected_equals_target", not bad_expected, _first(bad_expected) or None)
    checks.add("compact_v1_fixed_point", not bad_fixed_point, _first(bad_fixed_point) or None)
    checks.add("target_has_no_step_refs", not bad_refs, _first(bad_refs) or None)
    checks.add("provenance_meta_oracle_sft", not bad_provenance, _first(bad_provenance) or None)

    # Одинаковый вход (system+user) обязан иметь одинаковую цель.
    groups: dict[str, set[str]] = {}
    for record in records:
        if record_shape_errors(record):
            continue
        groups.setdefault(record_input_key(record), set()).add(
            str(assistant_message(record)["content"])
        )
    conflicted = sum(1 for targets in groups.values() if len(targets) > 1)
    checks.add("identical_inputs_same_target", conflicted == 0, {"groups": conflicted})


def verify(args: argparse.Namespace) -> dict[str, Any]:
    root = Path(args.dir).expanduser()
    checks = _Checks()
    manifest: Any = None
    try:
        manifest = json.loads((root / MANIFEST_FILE).read_text(encoding="utf-8"))
        checks.add("manifest_readable", True)
    except (OSError, json.JSONDecodeError) as exc:
        checks.add("manifest_readable", False, str(exc))
    if not isinstance(manifest, dict):
        return {"schema": VERIFY_SCHEMA, "verdict": "FAIL", "checks": checks.items}

    checks.add("manifest_schema", manifest.get("schema") == MANIFEST_SCHEMA)
    checks.add("manifest_recipe_ref", manifest.get("recipe_ref") == RECIPE_REF)
    checks.add(
        "manifest_oracle",
        isinstance(manifest.get("oracle"), dict)
        and manifest["oracle"].get("name") == ORACLE_NAME
        and manifest["oracle"].get("contract", "").endswith("minimal_r9_contract"),
    )

    try:
        train_bytes = (root / TRAIN_FILE).read_bytes()
        checks.add("train_readable", True)
    except OSError as exc:
        checks.add("train_readable", False, str(exc))
        return {"schema": VERIFY_SCHEMA, "verdict": "FAIL", "checks": checks.items}
    declared = (manifest.get("outputs") or {}).get("train") or {}
    actual_sha = sha256_bytes(train_bytes)
    checks.add(
        "train_sha256",
        actual_sha == declared.get("sha256"),
        {"expected": declared.get("sha256"), "actual": actual_sha},
    )
    checks.add("train_bytes", len(train_bytes) == declared.get("bytes"))
    try:
        records = parse_jsonl(train_bytes)
        checks.add("train_jsonl_parses", True)
    except BuildError as exc:
        checks.add("train_jsonl_parses", False, str(exc))
        records = []
    checks.add(
        "train_records",
        len(records) == declared.get("records") == manifest.get("n"),
        {"parsed": len(records), "declared": declared.get("records")},
    )
    if records:
        _verify_records(records, checks)

    train_ids = [str(record.get("id")) for record in records]
    ids_declared = (manifest.get("outputs") or {}).get("ids") or {}
    try:
        ids_bytes = (root / IDS_FILE).read_bytes()
        ids_sha = sha256_bytes(ids_bytes)
        checks.add("ids_readable", True)
    except OSError as exc:
        checks.add("ids_readable", False, str(exc))
        ids_bytes, ids_sha = b"", None
    checks.add(
        "ids_sha256",
        ids_sha == ids_declared.get("sha256"),
        {"expected": ids_declared.get("sha256"), "actual": ids_sha},
    )
    ids_text = ids_bytes.decode("utf-8", errors="replace")
    ids_lines = [line for line in ids_text.split("\n") if line]
    checks.add("ids_format_one_per_line", ids_text in ("", "\n".join(ids_lines) + "\n"))
    checks.add(
        "ids_match_records",
        ids_lines == train_ids,
        {"ids": len(ids_lines), "records": len(train_ids)},
    )
    checks.add("ids_sorted_unique", ids_lines == sorted(set(ids_lines)))

    if records:
        distribution = _status_block(
            Counter(
                str(record.get("meta", {}).get("expected", {}).get("status"))
                for record in records
            )
        )
        checks.add(
            "status_distribution",
            distribution == manifest.get("status_distribution"),
            {"recomputed": distribution, "declared": manifest.get("status_distribution")},
        )
        checks.add(
            "n_equals_status_sum",
            manifest.get("n") == sum(distribution.values()),
        )

    # AD-12: пересечение обязано быть измерено; not_checked — не успех.
    declared_golden = manifest.get("golden_check") or {}
    if args.golden:
        try:
            result = golden_intersection(
                train_ids, [Path(item).expanduser() for item in args.golden]
            )
        except BuildError as exc:
            checks.add("golden_intersection_ids_zero", False, str(exc))
        else:
            checks.add(
                "golden_intersection_ids_zero",
                result["intersection_ids"] == 0,
                result,
            )
    elif declared_golden.get("status") == "ok":
        declared_refs = declared_golden.get("golden", [])
        resolved = [
            resolve_declared_golden(root, str(ref.get("path", "")))
            for ref in declared_refs
        ]
        missing = [
            str(ref.get("path"))
            for ref, path in zip(declared_refs, resolved)
            if path is None
        ]
        if not declared_refs:
            checks.add(
                "golden_intersection_ids_zero",
                False,
                "манифест: golden_check.status=ok без списка golden — "
                "пересечение не измерено",
            )
        elif missing:
            checks.add(
                "golden_intersection_ids_zero",
                False,
                "golden из манифеста недоступен для пересчёта: "
                + ", ".join(missing),
            )
        else:
            paths = [path for path in resolved if path is not None]
            result = golden_intersection(train_ids, paths)
            same_sha = result["golden"] == [
                {"path": ref["path"], "sha256": ref["sha256"], "records": ref["records"]}
                for ref in declared_golden.get("golden", [])
            ]
            checks.add(
                "golden_intersection_ids_zero",
                result["intersection_ids"] == 0 and same_sha,
                {"recomputed": result, "golden_sha_unchanged": same_sha},
            )
    else:
        checks.add(
            "golden_intersection_ids_zero",
            False,
            "golden не задан (status=not_checked): пересечение не измерено — "
            "подайте --golden (AD-12)",
        )
    return {
        "schema": VERIFY_SCHEMA,
        "verdict": "PASS" if checks.passed else "FAIL",
        "dir": portable_path(root),
        "train_sha256": actual_sha,
        "n": len(records),
        "checks": checks.items,
    }


# ---------------------------------------------------------------------------
# audit (только чтение)
# ---------------------------------------------------------------------------


def audit(args: argparse.Namespace) -> dict[str, Any]:
    """Расхождения метки с оракулом до/после compact-v1 — потолок status_match."""
    inputs = [Path(item).expanduser() for item in args.input]
    if not inputs:
        raise BuildError("нужен хотя бы один --input")
    first = int(args.first) if args.first else None
    if first is not None and first <= 0:
        raise BuildError("--first должен быть > 0")
    reports: list[dict[str, Any]] = []
    for path in inputs:
        if not path.is_file():
            raise BuildError(f"вход не найден: {path}")
        records = read_jsonl(path)
        r9 = [
            record
            for record in records
            if str(record.get("role", "")).upper() == "R9"
        ]
        selected = r9[:first] if first is not None else r9
        label_dist: Counter[str] = Counter()
        pairs: Counter[str] = Counter()
        counters = Counter()
        evaluated = 0
        for record in selected:
            expected = (record.get("meta") or {}).get("expected")
            label = expected.get("status") if isinstance(expected, dict) else None
            if label not in R9_STATUSES:
                counters["without_label"] += 1
                continue
            evaluated += 1
            label_dist[label] += 1
            raw_steps = journal_steps(user_text(record))
            raw_status = oracle_status(raw_steps) if raw_steps else None
            rendered = render_compact(record["messages"])
            compact_user = str(rendered[1]["content"])
            compact_steps = journal_steps(compact_user)
            compact_status = oracle_status(compact_steps) if compact_steps else None
            counters["truncated"] += int(is_truncated(compact_user))
            if raw_status is None:
                counters["no_visible_journal_raw"] += 1
            if compact_status is None:
                counters["no_visible_journal_compact"] += 1
            if raw_status is not None and raw_status != label:
                counters["mismatch_label_vs_oracle_raw"] += 1
            if compact_status is not None and compact_status != label:
                counters["mismatch_label_vs_oracle_compact"] += 1
                pairs[f"{label}->{compact_status}"] += 1
        reports.append(
            {
                "path": portable_path(path),
                "sha256": sha256_file(path),
                "records": len(records),
                "r9_records": len(r9),
                "evaluated": {
                    "selection": f"first {first} R9 по порядку файла"
                    if first is not None
                    else "все R9-записи",
                    "n": len(selected),
                    "with_label": evaluated,
                },
                "label_distribution": _status_block(label_dist),
                "truncated": int(counters["truncated"]),
                "no_visible_journal_raw": int(counters["no_visible_journal_raw"]),
                "no_visible_journal_compact": int(counters["no_visible_journal_compact"]),
                "mismatch_label_vs_oracle_raw": int(counters["mismatch_label_vs_oracle_raw"]),
                "mismatch_label_vs_oracle_compact": int(
                    counters["mismatch_label_vs_oracle_compact"]
                ),
                "by_pair_label_to_oracle_compact": _sorted_counter(pairs),
                "status_match_ceiling_compact": (
                    round(1 - counters["mismatch_label_vs_oracle_compact"] / evaluated, 6)
                    if evaluated
                    else None
                ),
                "input_groups": input_groups(
                    selected,
                    lambda record: str(
                        ((record.get("meta") or {}).get("expected") or {}).get("status")
                    ),
                ),
            }
        )
    return {
        "schema": AUDIT_SCHEMA,
        "tool": BUILDER_NAME,
        "oracle": {
            "status": "build_role_sft.oracle_status",
            "journal": "teacher_think.journal_steps",
            "render": role_render.RENDER_ID,
            "max_chars": role_render.DEFAULT_MAX_CHARS,
        },
        "reading": (
            "mismatch_label_vs_oracle_compact — число записей, на которых модель, "
            "идеально выучившая правило оракула по видимому журналу, ответит "
            "не-меткой: статус не выводим из показанного входа. Это верхняя "
            "граница status_match на этом наборе при рендере compact-v1 "
            "(1 − mismatch / n)."
        ),
        "inputs": reports,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "SFT-набор R9 на минимальных оракульных контрактах "
            "(эксперимент B, W2-12; GPU не нужен)"
        )
    )
    sub = parser.add_subparsers(dest="command", required=True)

    build_parser_ = sub.add_parser("build", help="собрать train-oracle-v1.jsonl + manifest")
    build_parser_.add_argument(
        "--input", action="append", required=True,
        help="train R9 в рендере compact-v1 (можно несколько раз)",
    )
    build_parser_.add_argument("--out-dir", required=True, help="каталог набора")
    build_parser_.add_argument(
        "--golden", action="append", default=None,
        help="golden jsonl для проверки golden ∩ train по id (AD-12; можно несколько раз)",
    )
    build_parser_.add_argument(
        "--tokenizer", default=None,
        help="tokenizer.model (tokenizers-json/v1) для статистики окна; без него — прокси len/4",
    )
    build_parser_.add_argument(
        "--seq-len", type=int, default=DEFAULT_SEQ_LEN,
        help=f"окно упаковки рецепта (по умолчанию {DEFAULT_SEQ_LEN} — v2d)",
    )
    build_parser_.add_argument(
        "--allow-raw", action="store_true",
        help="разрешить сырой вход: рендер compact-v1 делает build_role_sft.render_train_prompt",
    )
    build_parser_.add_argument(
        "--dedup-inputs", action="store_true",
        help="дедуп по входу (sha256(system+user)), остаётся наименьший id — как у сборщика v2",
    )
    build_parser_.add_argument(
        "--license", action="append", default=None,
        help="строка лицензии блока (можно несколько раз); по умолчанию — internal/AD-6",
    )
    build_parser_.add_argument("--json", action="store_true", help="печать манифеста в stdout")

    verify_parser = sub.add_parser("verify", help="пересчитать хеши, цели и golden ∩ train")
    verify_parser.add_argument("dir", help="каталог набора")
    verify_parser.add_argument(
        "--golden", action="append", default=None,
        help="golden jsonl для пересчёта пересечения (AD-12; можно несколько раз)",
    )
    verify_parser.add_argument("--json", action="store_true", help="печать отчёта в stdout")

    audit_parser = sub.add_parser(
        "audit", help="только чтение: метка против оракула до/после compact-v1"
    )
    audit_parser.add_argument(
        "--input", action="append", required=True,
        help="R9-jsonl (train или golden; можно несколько раз)",
    )
    audit_parser.add_argument(
        "--first", type=int, default=None,
        help="учитывать только первые N R9-записей по порядку файла (выборка приёмки)",
    )
    audit_parser.add_argument("--out", default=None, help="записать JSON-отчёт в файл")
    audit_parser.add_argument("--json", action="store_true", help="печать отчёта в stdout")
    return parser


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    return build_parser().parse_args(list(argv) if argv is not None else None)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    try:
        if args.command == "build":
            manifest = build(args)
            if args.json:
                print(json.dumps(manifest, ensure_ascii=False, indent=2))
            else:
                print(
                    f"build_r9_oracle_sft: n={manifest['n']} "
                    f"status={manifest['status_distribution']} "
                    f"flips={manifest['label_flips_vs_source']['count']} "
                    f"truncated={manifest['truncated_records']} "
                    f"golden={manifest['golden_check'].get('status')} "
                    f"sha256={manifest['outputs']['train']['sha256'][:12]}",
                    file=sys.stderr,
                )
            return 0
        if args.command == "verify":
            report = verify(args)
            if args.json:
                print(json.dumps(report, ensure_ascii=False, indent=2))
            else:
                failures = [item for item in report["checks"] if not item["ok"]]
                for item in failures:
                    print(
                        f"verify FAIL: {item['name']}: {item.get('details', '')}",
                        file=sys.stderr,
                    )
                print(
                    f"verify: {report['verdict']} "
                    f"({len(report['checks']) - len(failures)}/{len(report['checks'])})",
                    file=sys.stderr,
                )
            return 0 if report["verdict"] == "PASS" else 1
        if args.command == "audit":
            report = audit(args)
            if args.out:
                write_bytes_atomic(Path(args.out).expanduser(), dump_json(report))
            if args.json:
                print(json.dumps(report, ensure_ascii=False, indent=2))
            else:
                for item in report["inputs"]:
                    print(
                        f"audit {item['path']}: n={item['evaluated']['with_label']} "
                        f"mismatch_raw={item['mismatch_label_vs_oracle_raw']} "
                        f"mismatch_compact={item['mismatch_label_vs_oracle_compact']} "
                        f"ceiling={item['status_match_ceiling_compact']}"
                    )
            return 0
    except BuildError as exc:
        print(f"build_r9_oracle_sft: {exc}", file=sys.stderr)
        return 2
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
