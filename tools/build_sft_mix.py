#!/usr/bin/env python3
"""Детерминированный сборщик SFT-микса ``sft_mix_v1`` (ADR-062 §1).

Вход — два jsonl-блока в формате ``messages[]``:

* ``sft_train_v12-normalized.jsonl`` — доменный блок (44 949 записей);
* env-блок §13 (``env/sft_block.py``, ``source="env_block_v1"``).

Пропорция задаётся **по токенам**, а не по строкам: токенизатор v2
(``tokenizers-json/v1``, ``tokenizer.model`` претрейн-корпуса), подсчёт по
сообщениям.  Тот блок, которого «больше» по токенам, детерминированно
подрезается до доли ``--ratio``; второй входит целиком.  Это ровно бюджет
ADR-062: весь env-блок (≈4,5M токенов) + ≈0,55 эпохи v12 (≈41M) = ≈45,5M
токенов, доля v12 — 90%.

Требования и как они выполнены:

* **детерминизм** — отбор идёт по ключу ``sha256(seed|block|index)`` (не
  ``random``: тот зависит от версии/PYTHONHASHSEED), порядок вывода —
  детерминированное чередование блоков; повторная сборка даёт тот же
  ``sha256``;
* **потоковое чтение** — оба прохода читают файл построчно (486 МБ не
  грузятся в память); в памяти живут только счётчики токенов по записям;
* **карточка** (ADR-004) — имя, sha256 выхода, записи/токены по блокам,
  лицензии, ``source`` траекторий env-блока, дата, seed, версия токенизатора;
* **симлинки** (C-032/C-033) — выход и карточка пишутся на канонический
  диск; путь внутри рабочего дерева разрешён только как симлинк наружу,
  копия в рабочем дереве — отказ;
* **без зависимостей** — только stdlib: ``json``, ``hashlib``, ``re``,
  ``argparse``.  Модуль не импортирует ``net/`` (там jax), поэтому запускается
  обычным ``python3``.

CLI::

    python3 tools/build_sft_mix.py \\
        --v12 ~/gb10-shared/datasets/sft_train_v12-normalized.jsonl \\
        --env-block ~/gb10-shared/datasets/sft_env_block_v1.jsonl \\
        --ratio 0.9 --seed 1337 \\
        --out ~/gb10-shared/datasets/sft_mix_v1.jsonl \\
        --card ~/gb10-shared/datasets/sft_mix_v1-card.json

Токенизатор по умолчанию — v2 на ``~/gb10-shared/datasets/axiom-pretrain-l3/
tokenizer-v2/tokenizer.model``; ``--tokenizer`` переопределяет путь (тесты,
пересборка на другом снимке).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterator, Optional, Sequence

#: Схема карточки микса.
CARD_SCHEMA = "axiom-sft-mix-card/1"

#: Доля v12 по умолчанию (ADR-062: 90/10 по токенам).
DEFAULT_RATIO = 0.9

#: Сид отбора по умолчанию (пин AD-11).
DEFAULT_SEED = 1337

#: Допустимое отклонение фактической доли от ``--ratio`` (спека §1).
RATIO_TOLERANCE = 0.005

#: Канонический токенизатор v2 (``tokenizers-json/v1``).
DEFAULT_TOKENIZER = (
    Path.home()
    / "gb10-shared"
    / "datasets"
    / "axiom-pretrain-l3"
    / "tokenizer-v2"
    / "tokenizer.model"
)

#: Имена файлов-манифестов рядом с артефактом токенизатора.
TOKENIZER_MANIFEST = "tokenizer-manifest.json"

#: Схема env-блока (``env/sft_block.py``).
ENV_BLOCK_SCHEMA = "axiom-sft-env-block/1"

#: Реестр лицензий блоков v12.  Зеркало ``tools/run_sft_smoke.BLOCK_LICENSES``
#: (импортировать раннер отсюда нельзя: он тянет jax, а билдер обязан
#: запускаться обычным ``python3``).  Блок вне реестра получает честное
#: «не установлена», а не выдуманную лицензию.
SOURCE_LICENSES: dict[str, tuple[str, str]] = {
    "teacher_oxalpha_reasoning": (
        "не заявлена (синтетический вывод сторонней модели-учителя; "
        "внутреннее экспериментальное использование)",
        "teacher traces stealth/ox-alpha через OpenRouter, OXALPHA_HANDOFF.md 24.08.2026",
    ),
    "teacher_oxalpha_multiturn": (
        "не заявлена (синтетический вывод сторонней модели-учителя; "
        "внутреннее экспериментальное использование)",
        "teacher traces stealth/ox-alpha (мультитёрн), OXALPHA_HANDOFF.md 24.08.2026",
    ),
    "oxalpha_reasoning": (
        "не заявлена (синтетика того же пула, отфильтрованная RL-промптами)",
        "фильтр утечки build_sft_v10.py по RL-пулу",
    ),
    "oxalpha_multiturn": (
        "не заявлена (синтетика того же пула, отфильтрованная RL-промптами)",
        "фильтр утечки build_sft_v10.py по RL-пулу",
    ),
    "teacher_native_xhigh": (
        "не заявлена (синтетический вывод модели-учителя Qwen3.8-27B)",
        "teacher_reasoning_v10 (нативный xhigh), build_sft_v10.py",
    ),
    "teacher_multiturn_xhigh": (
        "не заявлена (синтетический вывод модели-учителя Qwen3.8-27B)",
        "teacher_multiturn_v10 (LLM-based), build_sft_v10.py",
    ),
    "v4_": (
        "generated (собственные прогоны, self-distillation)",
        "self-distill Qwen2.5-15B (s1337/s2024/s42/s777/s31415), build_sft_v4.py",
    ),
    "v10_base": (
        "не установлена (в записи о сборке происхождение не объявлено)",
        "базовые примеры sft_train_v3, сохранённые build_sft_v10.py",
    ),
    "env_block_v1": (
        "внутренняя генерация (reference-траектории env/sft_block.py; "
        "внешняя лицензия не применима)",
        "env/sft_block.py по SFT-STAGE.delta §8.5, реальные наблюдения §13",
    ),
}


class MixError(RuntimeError):
    """Микс не собран: вход недопустим или инвариант нарушен."""


# ---------------------------------------------------------------------------
# Токенизатор v2: ``tokenizers-json/v1`` без внешних зависимостей
# ---------------------------------------------------------------------------


def bytes_to_unicode() -> dict[int, str]:
    """Байт → unicode-символ ByteLevel (стандартная таблица GPT-2)."""
    printable = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    codes = printable[:]
    extra = 0
    for byte in range(256):
        if byte not in printable:
            printable.append(byte)
            codes.append(256 + extra)
            extra += 1
    return dict(zip(printable, (chr(code) for code in codes)))


_BYTE_TO_UNICODE = bytes_to_unicode()

#: GPT-2/ByteLevel-контракции — часть pre-tokenizer'а токенизатора v2.
_CONTRACTIONS = ("'re", "'ve", "'ll", "'s", "'t", "'m", "'d")


def split_gpt2(text: str) -> Iterator[str]:
    """Разбиение ByteLevel-претокенайзером (regex GPT-2), без зависимости ``regex``.

    Порядок альтернатив дословно как у `` ?\\p{L}+| ?\\p{N}+|...|\\s+(?!\\S)|\\s+``;
    ``\\p{L}`` — ``str.isalpha``, ``\\p{N}`` — ``str.isnumeric``.  Разбиение
    проверено на реальных сообщениях v12/env-блока против библиотеки
    ``tokenizers`` (совпадение id-последовательностей).
    """
    index = 0
    length = len(text)
    while index < length:
        contraction = None
        for candidate in _CONTRACTIONS:
            if text.startswith(candidate, index):
                contraction = candidate
                break
        if contraction is not None:
            yield contraction
            index += len(contraction)
            continue

        start = index
        probe = start
        if text[probe] == " " and probe + 1 < length:
            probe += 1

        end = probe
        while end < length and text[end].isalpha():
            end += 1
        if end > probe:
            yield text[start:end]
            index = end
            continue

        end = probe
        while end < length and text[end].isnumeric():
            end += 1
        if end > probe:
            yield text[start:end]
            index = end
            continue

        end = probe
        while (
            end < length
            and not text[end].isspace()
            and not text[end].isalpha()
            and not text[end].isnumeric()
        ):
            end += 1
        if end > probe:
            yield text[start:end]
            index = end
            continue

        if text[start].isspace():
            end = start
            while end < length and text[end].isspace():
                end += 1
            if end == length:
                yield text[start:end]
                index = end
                continue
            if end - start >= 2:
                # ``\s+(?!\S)``: последний пробел серии остаётся следующему
                # претокену (`` ?\p{L}+`` и т.п.).
                yield text[start:end - 1]
                index = end - 1
                continue
            yield text[start:end]
            index = end
            continue

        # Недостижимо для текста (любой символ — буква/цифра/пробел/прочее),
        # но без «молчаливого» пропуска: один символ, чтобы двигаться дальше.
        yield text[start]
        index = start + 1


class TokenizerV2:
    """Минимальный byte-level BPE по ``tokenizer.model`` (``tokenizers-json/v1``).

    Реализованы ровно те части пайплайна, которые влияют на id: added-tokens
    (спецтокены), ByteLevel-претокенизация и BPE-мерджи по рангу.  Нормализатор
    у v2 — ``null``; dropout/byte_fallback выключены в самом файле.  Зависимостей
    нет: 13 МБ JSON читаются stdlib'ом.

    Точность проверена против ``tokenizers`` на реальных сообщениях v12 и
    env-блока (100% совпадение id), а также на граничных строках (пробелы,
    переводы строк, смешанная кириллица/латиница, спецтокены).
    """

    FORMAT = "tokenizers-json/v1"

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        try:
            raw = self.path.read_bytes()
        except OSError as exc:
            raise MixError(f"токенизатор не читается: {self.path}: {exc}") from exc
        self.sha256 = hashlib.sha256(raw).hexdigest()
        try:
            payload = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise MixError(f"токенизатор не JSON ({self.path}): {exc}") from exc

        model = payload.get("model") or {}
        if str(model.get("type") or "").lower() != "bpe":
            raise MixError(
                f"токенизатор {self.path}: модель {model.get('type')!r}, ожидается BPE"
            )
        vocab = model.get("vocab")
        if not isinstance(vocab, dict) or not vocab:
            raise MixError(f"токенизатор {self.path}: пустой/отсутствующий vocab")
        self.vocab: dict[str, int] = {str(k): int(v) for k, v in vocab.items()}
        self.vocab_size = max(self.vocab.values()) + 1

        merges = model.get("merges") or []
        self.merges: list[tuple[str, str]] = []
        self.ranks: dict[tuple[str, str], int] = {}
        for rank, pair in enumerate(merges):
            if isinstance(pair, str):
                left, _, right = pair.partition(" ")
                if not _:
                    raise MixError(
                        f"токенизатор {self.path}: merge {pair!r} не пары 'a b'"
                    )
            elif isinstance(pair, (list, tuple)) and len(pair) == 2:
                left, right = str(pair[0]), str(pair[1])
            else:
                raise MixError(
                    f"токенизатор {self.path}: merge #{rank} не пара: {pair!r}"
                )
            self.merges.append((left, right))
            self.ranks.setdefault((left, right), rank)

        # ByteLevel обязан покрывать все 256 байт: иначе счётчик токенов
        # получил бы <unk> и «пропорция по токенам» стала бы фикцией.
        missing = [symbol for symbol in _BYTE_TO_UNICODE.values() if symbol not in self.vocab]
        if missing:
            raise MixError(
                f"токенизатор {self.path}: ByteLevel-алфавит неполон "
                f"({len(missing)} символов вне vocab)"
            )

        added = payload.get("added_tokens") or []
        self.added: list[tuple[str, int]] = sorted(
            (
                (str(token["content"]), int(token["id"]))
                for token in added
                if token.get("content")
            ),
            key=lambda item: (-len(item[0]), item[0]),
        )
        self._added_map = dict(self.added)
        if self.added:
            self._added_re = re.compile(
                "(" + "|".join(re.escape(token) for token, _ in self.added) + ")"
            )
        else:
            self._added_re = None
        self.pad_id = self._added_map.get("<pad>", 0)
        self.bos_id = self._added_map.get("<bos>", 1)
        self.eos_id = self._added_map.get("<eos>", 2)

        self._bpe_cached = lru_cache(maxsize=200_000)(self._bpe_uncached)

    # -- BPE ---------------------------------------------------------------

    def _bpe_uncached(self, symbols: str) -> tuple[int, ...]:
        """BPE по рангу мерджа: на каждом шаге сливаются все вхождения лучшей пары."""
        current = list(symbols)
        ranks = self.ranks
        while len(current) > 1:
            best_rank: Optional[int] = None
            best_left = best_right = ""
            for index in range(len(current) - 1):
                rank = ranks.get((current[index], current[index + 1]))
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank = rank
                    best_left = current[index]
                    best_right = current[index + 1]
            if best_rank is None:
                break
            merged: list[str] = []
            index = 0
            while index < len(current):
                if (
                    index + 1 < len(current)
                    and current[index] == best_left
                    and current[index + 1] == best_right
                ):
                    merged.append(best_left + best_right)
                    index += 2
                else:
                    merged.append(current[index])
                    index += 1
            current = merged
        return tuple(self.vocab.get(symbol, self.pad_id) for symbol in current)

    def _encode_plain(self, text: str) -> list[int]:
        ids: list[int] = []
        for chunk in split_gpt2(text):
            encoded = chunk.encode("utf-8")
            symbols = "".join(_BYTE_TO_UNICODE[byte] for byte in encoded)
            ids.extend(self._bpe_cached(symbols))
        return ids

    def encode(self, text: str) -> list[int]:
        if not isinstance(text, str):
            raise TypeError(f"encode ожидает str, получен {type(text).__name__}")
        if self._added_re is None:
            return self._encode_plain(text)
        ids: list[int] = []
        for part in self._added_re.split(text):
            if not part:
                continue
            special = self._added_map.get(part)
            if special is not None:
                ids.append(special)
            else:
                ids.extend(self._encode_plain(part))
        return ids


# ---------------------------------------------------------------------------
# Пути: канонический диск и рабочее дерево (C-032/C-033)
# ---------------------------------------------------------------------------


def detect_repo_root(cwd: Optional[Path] = None) -> Optional[Path]:
    """Корень git-репозитория (``git rev-parse --show-toplevel``) или None.

    В рабочих деревьях роя git-метаданные могут быть недоступны (``.git``
    ссылается на отсутствующий gitdir).  Тогда корень берётся по месту самого
    инструмента (``tools/build_sft_mix.py`` → корень чекаута): иначе стражи
    C-032/C-033 молча пропускают копии в рабочем дереве (fail-open, AD-10).
    """
    script_root = Path(__file__).resolve().parent.parent
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--show-toplevel"],
            capture_output=True,
            text=True,
            timeout=30,
            cwd=str(cwd or script_root),
        )
    except (OSError, subprocess.SubprocessError):
        return _fallback_repo_root(cwd, script_root)
    if proc.returncode != 0:
        return _fallback_repo_root(cwd, script_root)
    root = (proc.stdout or "").strip()
    return Path(root).resolve() if root else _fallback_repo_root(cwd, script_root)


def _fallback_repo_root(
    cwd: Optional[Path], script_root: Path
) -> Optional[Path]:
    """Корень чекаута по месту инструмента, если git-метаданные недоступны."""
    candidate = Path(cwd) if cwd is not None else script_root
    try:
        candidate = candidate.resolve()
    except OSError:
        return None
    if (candidate / "tools" / "build_sft_mix.py").is_file():
        return candidate
    return None



def shared_root() -> Path:
    """Канонический сетевой диск (``GB10_SHARED`` или ``~/gb10-shared``)."""
    return Path(os.environ.get("GB10_SHARED") or (Path.home() / "gb10-shared"))


def _inside(path: Path, root: Optional[Path]) -> bool:
    if root is None:
        return False
    return path == root or root in path.parents


def display_path(path: Path, repo_root: Optional[Path]) -> str:
    """Путь для карточки: относительный от репо, ``~/…`` или абсолютный."""
    resolved = Path(path)
    try:
        resolved = resolved.resolve()
    except OSError:
        pass
    if repo_root is not None:
        try:
            return resolved.relative_to(repo_root).as_posix()
        except ValueError:
            pass
    try:
        return "~/" + resolved.relative_to(Path.home()).as_posix()
    except ValueError:
        return resolved.as_posix()


def validate_input(path: str | Path, repo_root: Optional[Path], *, role: str) -> Path:
    """Входной jsonl: файл; копия в рабочем дереве запрещена (C-032/C-033)."""
    given = Path(os.path.expanduser(str(path)))
    if not given.is_file():
        raise MixError(f"{role}: файл не найден: {given}")
    resolved = given.resolve()
    if _inside(resolved, repo_root):
        if not given.is_symlink():
            raise MixError(
                f"{role}: {display_path(given, repo_root)} — копия в рабочем "
                "дереве; данные монтируются симлинком на ~/gb10-shared "
                "(C-032/C-033)"
            )
        # Симлинк в репо, ведущий внутрь репо, — та же копия под другим именем.
        if _inside(given.resolve(), repo_root):
            raise MixError(
                f"{role}: симлинк ведёт внутрь рабочего дерева "
                f"({display_path(resolved, repo_root)}); нужен канонический диск"
            )
    return resolved


def resolve_write_target(
    path: str | Path, repo_root: Optional[Path], *, role: str
) -> Path:
    """Куда физически писать выход: в репо — только через симлинк наружу.

    Возвращает **цель** записи (симлинк в рабочем дереве остаётся симлинком,
    а не заменяется файлом).  Копия в рабочем дереве — отказ до записи.
    """
    given = Path(os.path.expanduser(str(path)))
    try:
        target = given.resolve(strict=False)
    except OSError as exc:
        raise MixError(f"{role}: путь не разрешается: {given}: {exc}") from exc
    if _inside(target, repo_root):
        raise MixError(
            f"{role}: {display_path(target, repo_root)} — файл в рабочем "
            "дереве; артефакты пишутся на канонический диск, в репо — только "
            "симлинк (C-032/C-033)"
        )
    if given.is_symlink():
        link_target_raw = os.readlink(given)
        link_target = Path(link_target_raw)
        if not link_target.is_absolute():
            link_target = given.parent / link_target
        if _inside(link_target.resolve(strict=False), repo_root):
            raise MixError(
                f"{role}: симлинк {given} ведёт внутрь рабочего дерева "
                "(копия под другим именем); нужен канонический диск (C-032)"
            )
    return Path(os.path.abspath(str(target)))


# ---------------------------------------------------------------------------
# Сканирование блоков (потоково)
# ---------------------------------------------------------------------------


def _source_license(source: str) -> tuple[str, str]:
    for prefix, licence in SOURCE_LICENSES.items():
        if source.startswith(prefix):
            return licence
    return (
        "не установлена (источник не объявлен в реестре лицензий сборщика)",
        "происхождение в записи о сборке не объявлено",
    )


def _content_len(tokenizer: TokenizerV2, content: str, cache: dict[bytes, int]) -> int:
    """Длина токенизации содержимого с кэшем по sha256 (повторяемые промпты)."""
    key = hashlib.blake2b(content.encode("utf-8"), digest_size=16).digest()
    cached = cache.get(key)
    if cached is None:
        cached = len(tokenizer.encode(content))
        cache[key] = cached
    return cached


def count_message_tokens(
    tokenizer: TokenizerV2,
    messages: Sequence[dict[str, Any]],
    *,
    cache: dict[bytes, int],
    marker_cache: dict[str, int],
) -> int:
    """Токенов в документе: разделитель роли + содержимое + завершающий EOS.

    Та же схема, что у стадии (``net/data.message_token_mask``): счётчик микса
    обязан совпадать с тем, что реально учит SFT.
    """
    total = 0
    for message in messages:
        if not isinstance(message, dict):
            raise MixError(f"сообщение не объект: {type(message).__name__}")
        role = str(message.get("role") or "?")
        content = message.get("content")
        if content is None:
            content = ""
        if not isinstance(content, str):
            raise MixError(
                f"содержимое сообщения роли {role!r} не строка: "
                f"{type(content).__name__}"
            )
        marker_len = marker_cache.get(role)
        if marker_len is None:
            marker_len = len(tokenizer.encode(f"<|{role}|>"))
            marker_cache[role] = marker_len
        total += marker_len + _content_len(tokenizer, content, cache) + 1
    return total


@dataclass
class BlockScan:
    """Результат потокового прохода по блоку."""

    name: str
    path: Path
    display_path: str
    sha256: str
    bytes: int
    records: int
    token_counts: list[int] = field(default_factory=list)
    sources: Counter = field(default_factory=Counter)
    source_tokens: Counter = field(default_factory=Counter)
    source_records: Counter = field(default_factory=Counter)
    schemas: Counter = field(default_factory=Counter)
    generators: Counter = field(default_factory=Counter)
    scenarios: Counter = field(default_factory=Counter)
    verdicts: Counter = field(default_factory=Counter)

    @property
    def tokens(self) -> int:
        return sum(self.token_counts)


def scan_block(
    path: Path,
    *,
    name: str,
    tokenizer: TokenizerV2,
    repo_root: Optional[Path],
    env_block: bool = False,
) -> BlockScan:
    """Один потоковый проход: sha256, записи, токены, состав, лицензии.

    Файл не грузится целиком: читается построчно, хеш обновляется сырыми
    байтами.  В памяти — только ``token_counts`` (по int на запись).
    """
    digest = hashlib.sha256()
    total_bytes = 0
    records = 0
    scan = BlockScan(
        name=name,
        path=path,
        display_path=display_path(path, repo_root),
        sha256="",
        bytes=0,
        records=0,
    )
    content_cache: dict[bytes, int] = {}
    marker_cache: dict[str, int] = {}

    try:
        handle = open(path, "rb")
    except OSError as exc:
        raise MixError(f"{name}: файл не читается: {path}: {exc}") from exc
    with handle:
        for line_number, raw in enumerate(handle, 1):
            digest.update(raw)
            total_bytes += len(raw)
            if not raw.strip():
                continue
            try:
                doc = json.loads(raw)
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise MixError(
                    f"{name}: строка {line_number} не JSON: {exc}"
                ) from exc
            messages = doc.get("messages")
            if not isinstance(messages, list) or not messages:
                raise MixError(
                    f"{name}: строка {line_number} без непустого messages[]"
                )

            source = str(doc.get("source") or "<не объявлен>")
            tokens = count_message_tokens(
                tokenizer, messages, cache=content_cache, marker_cache=marker_cache
            )
            scan.token_counts.append(tokens)
            scan.sources[source] += 1
            scan.source_records[source] += 1
            scan.source_tokens[source] += tokens
            records += 1

            if env_block:
                schema = str(doc.get("schema") or "<не объявлен>")
                scan.schemas[schema] += 1
                if schema not in ("<не объявлен>", ENV_BLOCK_SCHEMA):
                    raise MixError(
                        f"{name}: строка {line_number}: схема {schema!r}, "
                        f"ожидается {ENV_BLOCK_SCHEMA!r}"
                    )
                scan.generators[str(doc.get("generator") or "<не объявлен>")] += 1
                scenario = str(doc.get("scenario") or "<не объявлен>")
                scan.scenarios[scenario] += 1
                verdict = doc.get("verdict_passed")
                if verdict is None:
                    scan.verdicts["<не объявлен>"] += 1
                elif bool(verdict):
                    scan.verdicts["true"] += 1
                else:
                    scan.verdicts["false"] += 1
                    raise MixError(
                        f"{name}: строка {line_number} ({scenario}): "
                        "verdict_passed=false — блок не прошёл стража "
                        "(ADR-062: env-блок без passed=true в микс не входит)"
                    )

    scan.sha256 = digest.hexdigest()
    scan.bytes = total_bytes
    scan.records = records
    if records == 0:
        raise MixError(f"{name}: блок пуст (нет записей)")
    return scan


# ---------------------------------------------------------------------------
# Отбор по токенам и порядок вывода
# ---------------------------------------------------------------------------


def _order_key(seed: int, block: str, index: int) -> bytes:
    """Детерминированный ключ перемешивания: не зависит от версии ``random``."""
    return hashlib.sha256(f"{seed}|{block}|{index}".encode("utf-8")).digest()


def choose_indices(
    token_counts: Sequence[int], target_tokens: float, *, seed: int, block: str
) -> tuple[list[int], int]:
    """Детерминированно выбрать записи до ``target_tokens`` (как можно ближе).

    Порядок выбора — сортировка индексов по ``sha256(seed|block|index)``;
    берём записи, пока сумма не достигнет цели, затем сравниваем «с последней»
    и «без последней» записи (минимум |доля - цель| выбирает вызывающий).
    Возврат — (отсортированные индексы, сумма токенов).
    """
    order = sorted(range(len(token_counts)), key=lambda index: _order_key(seed, block, index))
    chosen: list[int] = []
    total = 0
    for index in order:
        if total >= target_tokens:
            break
        chosen.append(index)
        total += int(token_counts[index])
    return sorted(chosen), total


def _ratio_distance(v12_tokens: int, env_tokens: int, ratio: float) -> float:
    total = v12_tokens + env_tokens
    if total <= 0:
        return float("inf")
    return abs(v12_tokens / total - ratio)


def select_blocks(
    v12: BlockScan, env: BlockScan, ratio: float, seed: int
) -> tuple[list[int], list[int], int, int]:
    """Выбрать записи обоих блоков под целевую долю v12 по токенам.

    Анкер — блок, которого «больше»: весь меньший блок входит целиком, больший
    подрезается.  Для реальных данных это весь env-блок (≈4,5M токенов) и
    ≈0,55 эпохи v12 (≈41M) — бюджет ADR-062.
    """
    all_v12 = list(range(v12.records))
    all_env = list(range(env.records))
    needed_v12 = env.tokens * ratio / (1.0 - ratio)
    if needed_v12 <= v12.tokens:
        chosen, total = choose_indices(
            v12.token_counts, needed_v12, seed=seed, block="v12"
        )
        # Сравнить «с последней» и «без последней» записью: гранулярность
        # записи не должна уводить долю от цели, если можно ближе.
        if chosen:
            trimmed = chosen[:-1]
            trimmed_total = total - int(v12.token_counts[chosen[-1]])
            if _ratio_distance(trimmed_total, env.tokens, ratio) < _ratio_distance(
                total, env.tokens, ratio
            ):
                chosen, total = trimmed, trimmed_total
        return chosen, all_env, total, env.tokens

    needed_env = v12.tokens * (1.0 - ratio) / ratio
    chosen, total = choose_indices(
        env.token_counts, needed_env, seed=seed, block="env_block"
    )
    if chosen:
        trimmed = chosen[:-1]
        trimmed_total = total - int(env.token_counts[chosen[-1]])
        if _ratio_distance(v12.tokens, trimmed_total, ratio) < _ratio_distance(
            v12.tokens, total, ratio
        ):
            chosen, total = trimmed, trimmed_total
    return all_v12, chosen, v12.tokens, total


def _iter_selected(path: Path, selected: set[int]) -> Iterator[bytes]:
    """Сырые строки выбранных записей (индексы — по непустым строкам)."""
    index = 0
    with open(path, "rb") as handle:
        for raw in handle:
            if not raw.strip():
                continue
            if index in selected:
                yield raw if raw.endswith(b"\n") else raw + b"\n"
            index += 1
    if selected and max(selected) >= index:
        raise MixError(
            f"выбор ссылается на несуществующие записи: {path} "
            f"(индекс {max(selected)} при {index} записях)"
        )


def _interleaved_lines(
    v12_path: Path,
    v12_selected: set[int],
    env_path: Path,
    env_selected: set[int],
) -> Iterator[bytes]:
    """Детерминированное чередование блоков: env равномерно внутри v12.

    Чередование не влияет на пропорцию (она посчитана по токенам), но смоук
    читает голову микса — env-примеры обязаны в ней встречаться, иначе окно
    SFT не покроет интерфейс §13 (LAG-061/062).
    """
    v12_iter = _iter_selected(v12_path, v12_selected)
    env_iter = _iter_selected(env_path, env_selected)
    v12_total = len(v12_selected)
    env_total = len(env_selected)
    if v12_total == 0:
        yield from env_iter
        return
    if env_total == 0:
        yield from v12_iter
        return

    if v12_total >= env_total:
        big, small = v12_iter, env_iter
        big_total, small_total = v12_total, env_total
    else:
        big, small = env_iter, v12_iter
        big_total, small_total = env_total, v12_total

    inserted = 0
    for position, line in enumerate(big, 1):
        yield line
        target = round((inserted + 1) * big_total / (small_total + 1))
        while inserted < small_total and position >= target:
            yield next(small)
            inserted += 1
            target = round((inserted + 1) * big_total / (small_total + 1))
    while inserted < small_total:
        yield next(small)
        inserted += 1


def write_mix(
    target: Path,
    v12: BlockScan,
    env: BlockScan,
    v12_selected: list[int],
    env_selected: list[int],
) -> dict[str, Any]:
    """Записать микс атомарно; вернуть sha256/байты/записи выхода."""
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + f".tmp-{os.getpid()}")
    digest = hashlib.sha256()
    total_bytes = 0
    records = 0
    try:
        with open(tmp, "wb") as handle:
            for raw in _interleaved_lines(
                v12.path, set(v12_selected), env.path, set(env_selected)
            ):
                handle.write(raw)
                digest.update(raw)
                total_bytes += len(raw)
                records += 1
        os.replace(tmp, target)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
    expected = len(v12_selected) + len(env_selected)
    if records != expected:
        raise MixError(
            f"выход содержит {records} записей, ожидалось {expected} "
            "(отбор и запись разошлись)"
        )
    return {"sha256": digest.hexdigest(), "bytes": total_bytes, "records": records}


# ---------------------------------------------------------------------------
# Карточка (ADR-004)
# ---------------------------------------------------------------------------


def _licence_summary(entries: Sequence[dict[str, Any]]) -> str:
    licences = sorted({entry["license"] for entry in entries})
    if not licences:
        return "не установлена"
    if len(licences) == 1:
        return licences[0]
    return "смешанный: " + "; ".join(licences)


def _block_licences(scan: BlockScan) -> list[dict[str, Any]]:
    entries = []
    for source, count in sorted(scan.sources.items(), key=lambda kv: (-kv[1], kv[0])):
        licence, provenance = _source_license(source)
        entries.append(
            {
                "source": source,
                "records_total": int(count),
                "tokens_total": int(scan.source_tokens.get(source, 0)),
                "license": licence,
                "provenance": provenance,
            }
        )
    return entries


def _tokenizer_manifest(path: Path, repo_root: Optional[Path]) -> dict[str, Any]:
    manifest_path = path.parent / TOKENIZER_MANIFEST
    if not manifest_path.is_file():
        return {}
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise MixError(f"манифест токенизатора не читается: {manifest_path}: {exc}") from exc
    return {
        "path": display_path(manifest_path, repo_root),
        "sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "tokenizer_hash": payload.get("tokenizer_hash"),
        "vocab_size": payload.get("vocab_size"),
        "specials": payload.get("specials"),
    }


def build_card(
    *,
    name: str,
    output: dict[str, Any],
    target: Path,
    repo_root: Optional[Path],
    v12: BlockScan,
    env: BlockScan,
    v12_selected: Sequence[int],
    env_selected: Sequence[int],
    v12_tokens: int,
    env_tokens: int,
    ratio: float,
    seed: int,
    tokenizer: TokenizerV2,
    date: str,
) -> dict[str, Any]:
    total_tokens = v12_tokens + env_tokens
    if total_tokens <= 0:
        raise MixError("микс пуст по токенам")
    actual_ratio = v12_tokens / total_tokens
    deviation = abs(actual_ratio - ratio)

    v12_licences = _block_licences(v12)
    env_licences = _block_licences(env)
    blocks = {
        "v12": {
            "path": v12.display_path,
            "sha256": v12.sha256,
            "bytes": v12.bytes,
            "records_total": v12.records,
            "tokens_total": v12.tokens,
            "records_selected": len(v12_selected),
            "tokens_selected": v12_tokens,
            "licenses": v12_licences,
            "license": _licence_summary(v12_licences),
            "sources": dict(sorted(v12.sources.items(), key=lambda kv: (-kv[1], kv[0]))),
        },
        "env_block": {
            "path": env.display_path,
            "sha256": env.sha256,
            "bytes": env.bytes,
            "records_total": env.records,
            "tokens_total": env.tokens,
            "records_selected": len(env_selected),
            "tokens_selected": env_tokens,
            "licenses": env_licences,
            "license": _licence_summary(env_licences),
            "source": sorted(env.sources),
            "generator": sorted(env.generators),
            "schema": sorted(env.schemas),
            "scenarios": dict(env.scenarios),
            "verdict_passed": dict(env.verdicts),
        },
    }
    tokenizer_manifest = _tokenizer_manifest(tokenizer.path, repo_root)
    return {
        "schema": CARD_SCHEMA,
        "name": name,
        "sha256": output["sha256"],
        "date": date,
        "seed": seed,
        "output": {
            "path": display_path(target, repo_root),
            "sha256": output["sha256"],
            "bytes": output["bytes"],
            "records": output["records"],
        },
        "ratio": {
            "v12": ratio,
            "env_block": 1.0 - ratio,
            "actual_v12": actual_ratio,
            "actual_env_block": 1.0 - actual_ratio,
            "deviation": deviation,
            "tolerance": RATIO_TOLERANCE,
        },
        "tokenizer": {
            "path": display_path(tokenizer.path, repo_root),
            "format": tokenizer.FORMAT,
            "version": tokenizer.sha256,
            "vocab_size": tokenizer.vocab_size,
            "merges": len(tokenizer.merges),
            "ids": {
                "pad": tokenizer.pad_id,
                "bos": tokenizer.bos_id,
                "eos": tokenizer.eos_id,
            },
            **tokenizer_manifest,
        },
        "tokenizer_version": tokenizer.sha256,
        "blocks": blocks,
        "records": {
            "v12": blocks["v12"]["records_selected"],
            "env_block": blocks["env_block"]["records_selected"],
            "total": output["records"],
        },
        "tokens": {
            "v12": v12_tokens,
            "env_block": env_tokens,
            "total": total_tokens,
        },
        "licenses": {
            "v12": blocks["v12"]["license"],
            "env_block": blocks["env_block"]["license"],
        },
        "env_source": {
            "source": sorted(env.sources),
            "generator": sorted(env.generators),
            "scenarios": dict(env.scenarios),
            "verdict_passed": dict(env.verdicts),
        },
    }


# ---------------------------------------------------------------------------
# Сборка
# ---------------------------------------------------------------------------


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp-{os.getpid()}")
    try:
        tmp.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def build_mix(
    *,
    v12: str | Path,
    env_block: str | Path,
    out: str | Path,
    card: str | Path,
    ratio: float = DEFAULT_RATIO,
    seed: int = DEFAULT_SEED,
    tokenizer: str | Path | None = None,
    date: str | None = None,
    repo_root: Optional[Path] = None,
) -> dict[str, Any]:
    """Собрать микс; вернуть карточку (и записать её).

    Исключения — :class:`MixError`: вход недопустим, пропорция вне допуска,
    данные в рабочем дереве, env-блок не прошёл стража.  Никакая часть
    контракта не «зеленеет» молча.
    """
    if not (0.0 < float(ratio) < 1.0):
        raise MixError(f"--ratio={ratio}: ожидается 0 < ratio < 1")
    ratio = float(ratio)
    seed = int(seed)
    repo_root = repo_root if repo_root is not None else detect_repo_root()
    date = date or datetime.now(timezone.utc).date().isoformat()

    tokenizer_path = Path(os.path.expanduser(str(tokenizer or DEFAULT_TOKENIZER)))
    tokenizer_obj = TokenizerV2(tokenizer_path)

    v12_path = validate_input(v12, repo_root, role="--v12")
    env_path = validate_input(env_block, repo_root, role="--env-block")

    out_target = resolve_write_target(out, repo_root, role="--out")
    card_target = resolve_write_target(card, repo_root, role="--card")
    if out_target == card_target:
        raise MixError("--out и --card указывают на один и тот же файл")

    print(f"[build_sft_mix] v12: {v12_path}", flush=True)
    print(f"[build_sft_mix] env: {env_path}", flush=True)
    print(
        f"[build_sft_mix] токенизатор: {tokenizer_path} "
        f"(sha256={tokenizer_obj.sha256[:16]}…, vocab={tokenizer_obj.vocab_size})",
        flush=True,
    )
    v12_scan = scan_block(
        v12_path, name="v12", tokenizer=tokenizer_obj, repo_root=repo_root
    )
    env_scan = scan_block(
        env_path,
        name="env_block",
        tokenizer=tokenizer_obj,
        repo_root=repo_root,
        env_block=True,
    )
    print(
        f"[build_sft_mix] v12: {v12_scan.records} записей, "
        f"{v12_scan.tokens} токенов; env: {env_scan.records} записей, "
        f"{env_scan.tokens} токенов",
        flush=True,
    )

    v12_selected, env_selected, v12_tokens, env_tokens = select_blocks(
        v12_scan, env_scan, ratio, seed
    )
    total = v12_tokens + env_tokens
    if total <= 0:
        raise MixError("отбор не дал ни одного токена")
    actual = v12_tokens / total
    deviation = abs(actual - ratio)
    print(
        f"[build_sft_mix] отбор: v12 {len(v12_selected)}/{v12_scan.records} записей "
        f"({v12_tokens} ток.), env {len(env_selected)}/{env_scan.records} записей "
        f"({env_tokens} ток.); доля v12={actual:.6f} "
        f"(отклонение {deviation:.6f}, допуск {RATIO_TOLERANCE})",
        flush=True,
    )
    if deviation > RATIO_TOLERANCE:
        raise MixError(
            "фактическая доля v12 по токенам отличается от --ratio больше "
            f"допуска: |{actual:.6f} - {ratio:.6f}| = {deviation:.6f} > "
            f"{RATIO_TOLERANCE}; гранулярность записей не позволяет собрать "
            "микс (нужен более дробный блок или другой ratio)"
        )

    output = write_mix(out_target, v12_scan, env_scan, v12_selected, env_selected)
    print(
        f"[build_sft_mix] выход: {out_target} ({output['records']} записей, "
        f"{output['bytes']} Б, sha256={output['sha256'][:16]}…)",
        flush=True,
    )

    card_payload = build_card(
        # Имя — имя микса (выхода), а не имя файла карточки: карточка может
        # называться иначе (`…-card.json`), микс от этого не переименовывается.
        name=out_target.stem,
        output=output,
        target=out_target,
        repo_root=repo_root,
        v12=v12_scan,
        env=env_scan,
        v12_selected=v12_selected,
        env_selected=env_selected,
        v12_tokens=v12_tokens,
        env_tokens=env_tokens,
        ratio=ratio,
        seed=seed,
        tokenizer=tokenizer_obj,
        date=date,
    )
    _write_json_atomic(card_target, card_payload)
    print(
        f"[build_sft_mix] карточка: {card_target} "
        f"(sha256 выхода {card_payload['sha256'][:16]}…)",
        flush=True,
    )
    return card_payload


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Детерминированный сборщик SFT-микса (ADR-062 §1)",
    )
    parser.add_argument(
        "--v12",
        required=True,
        help="sft_train_v12-normalized.jsonl (или его симлинк)",
    )
    parser.add_argument(
        "--env-block",
        required=True,
        help="env-блок §13 (sft_env_block_v1.jsonl)",
    )
    parser.add_argument(
        "--ratio",
        type=float,
        default=DEFAULT_RATIO,
        help="доля v12 по токенам (по умолчанию 0.9 = 90/10)",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--out", required=True, help="выходной jsonl (канонический диск)")
    parser.add_argument("--card", required=True, help="карточка ADR-004 (json)")
    parser.add_argument(
        "--tokenizer",
        default=None,
        help=f"tokenizer.model v2 (по умолчанию {DEFAULT_TOKENIZER})",
    )
    parser.add_argument(
        "--date",
        default=None,
        help="дата карточки YYYY-MM-DD (по умолчанию сегодня, UTC)",
    )
    return parser.parse_args(list(argv) if argv is not None else None)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    try:
        build_mix(
            v12=args.v12,
            env_block=args.env_block,
            out=args.out,
            card=args.card,
            ratio=args.ratio,
            seed=args.seed,
            tokenizer=args.tokenizer,
            date=args.date,
        )
    except MixError as exc:
        print(f"[build_sft_mix] ОТКАЗ: {exc}", file=sys.stderr, flush=True)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
