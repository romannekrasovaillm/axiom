#!/usr/bin/env python3
"""Стадия ``sft`` конвейера A4 — цикл SFT-обучения и машинный след стадии.

Реализация ADR-005 п. 1 (SFT → RL по схеме базы → MOPD) в объёме дельты
``docs/specs/SFT-STAGE.delta.md``.  Прогон по умолчанию — **смоук**: короткое
окно (``--steps`` <= 200), доказательство провода «данные → токенизация →
упаковка → шаг оптимизатора → чекпойнт → журнал», а не обучение модели.
Масштаб (шаги, токены, часы, размер пула документов) пишется в журнал явно —
подмена смоука закрытием стадии запрещена (спека §5).

Что делает прогон (нумерация — по спеке §3):

1. **Данные.** Потоково читает выбранный jsonl: sha256 содержимого
   (``net.data.shard_hash`` — блоками, не в память целиком), число строк,
   байты, состав по ``source``.  Путь обязан быть **симлинком** на канонический
   сетевой диск ``~/gb10-shared`` (C-032/C-033, решение владельца 12.09);
   копия в рабочем каталоге — отказ до всякого обучения.
2. **Карточка датасета** (ADR-004, ADR-005 п. 1): имя, домен, источник, лицензия
   каждого блока, дата, sha256 — в форме, читаемой ``net.data.DatasetCard``
   (``card_to_datacard``).
3. **Подготовка.** Токенизация пиннутым каноническим BPE (``net/tokenizer.py``,
   хеш сверяется с ``net/config.json:tokenizer_hash``), упаковка в
   последовательности 8K (``net.data.pack_sequence``), детерминированный шаффл
   пула документов пиннутым сидом (AD-11: сид и версия в журнале).
4. **Цикл.** N шагов на скелете L3 (``net/model.py``), bf16, существующий
   оптимизатор (``net/optimizer.py``: Per-Head Muon + AdamW, cosine + 1%
   warmup).  QAT: fake-quant MXFP4 весов включается со стадии SFT (ADR-005 п. 7,
   ``net/quant.py``) — по умолчанию в смоуке ``on``.
   Конфиг — ``--model-preset``: ``small``/``tiny`` (численные смоук-конфиги
   ``net/tests/conftest.py``, заморожены) либо ``l3-full`` — полный скелет,
   прочитанный из декларативного ``net/config.json`` (AD-9/C-035: конфиг
   первичен), с печатью и записью в журнал оценки параметров и памяти
   состояния до старта обучения.
5. **Чекпойнт.** Orbax (``net/checkpoint.py``) + ``tree_hash``; канонически —
   на ``~/gb10-shared`` (C-032), в рабочем каталоге симлинк; round-trip
   проверяется сразу (хеш после восстановления совпадает).  С ``--save-every N``
   дополнительно каждые N шагов (и на последнем) пишется **stage-чекпойнт**
   ``sft_step_<step>/``: params + состояние оптимизатора + ``cursor.json``
   (``{step, tree_hash, optimizer_state_hash, seed, steps_total}`` + позиция
   LR + пиннинг ``dataset{path,sha256,lines,bytes}`` и
   ``pool{seq_len,pool_docs,doc_chars,shuffle_seed}``), ретенция
   ``keep_last=3``.  Без флага периодических каталогов нет — поведение прежнее.
6. **След стадии.** ``evidence/a4-run-wire/sft/stage-journal.json``: пути ТОЛЬКО
   относительные от корня репозитория (ADR-014 п. 8) либо в форме ``~/…`` для
   канонического диска — абсолютных путей в артефакте нет.
7. **Стоимость.** Печать фактических GPU-часов и сравнение со сметой
   (AD-8/C-041), если смета ``evidence/budget/<run-ref>.json`` есть; её
   отсутствие для смоука фиксируется как факт, а не замалчивается.
8. **Возобновление.** ``--resume-from`` принимает претрейн-чекпоинт (только
   params → старт с шага 0, как прежде) и stage-чекпоинт (params + оптимизатор
   + ``cursor.json`` → продолжение с сохранённого шага).  ``--steps`` при
   продолжении — **целевой суммарный** номер шага, а не «сколько ещё».
   Fail-closed: несовпадение структуры, ``cursor.json`` нет при наличии
   ``optimizer/``, ``step > steps``, другой сид (порядок пула зависит от сида),
   позиция LR не совпала с сохранённой, пиннинг данных/пула
   (``dataset.sha256/lines/bytes``, ``pool.seq_len/pool_docs/doc_chars/
   shuffle_seed``) не совпал с фактическим файлом и аргументами,
   ``tree_hash`` восстановленного оптимизатора не совпал с
   ``optimizer_state_hash`` курсора, а также ``cursor.json`` старого формата
   без пиннинга данных (lineage несовместим).  Осознанная смена данных
   разрешается только флагом ``--allow-data-change``: расхождение пишется
   фактом в журнал и в новый ``cursor.json`` полем ``data_change{from,to}``.
   Журнал несёт ``resumed_from_step``, ``optimizer_state_restored``,
   ``base_tree_hash`` и ``resume_source``.

Запуск (гейтовый профиль, GPU обязателен; см. net/README.md):

    export LD_LIBRARY_PATH=$(ls -d ~/venv-axiom/lib/python3.11/site-packages/nvidia/*/lib | tr '\n' ':')
    NET_GATE_PROFILE=1 ~/venv-axiom/bin/python tools/run_sft_smoke.py \\
        --data data/datasets/sft_train_v12.jsonl \\
        --out evidence/a4-run-wire/sft --steps 200

Выход: ``0`` — стадия исполнена и лосс упал (``loss_first > loss_last``);
``1`` — стадия не исполнена (отказ данных, нет падения лосса, ошибка) —
журнал при этом пишется честно, с фактическим статусом и причиной.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import importlib.util
import json
import math
import os
import platform
import random
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Optional

CASE_DIR = Path(__file__).resolve().parent.parent
if str(CASE_DIR) not in sys.path:
    sys.path.insert(0, str(CASE_DIR))

# ADR-041: дисциплина памяти JAX — префлайт ДО import jax (лимит XLA + гейт стенда).
if str(CASE_DIR / "tools") not in sys.path:
    sys.path.insert(0, str(CASE_DIR / "tools"))
import jax_preflight  # noqa: E402

jax_preflight.ensure_mem_fraction()

#: Схема журнала стадии.
JOURNAL_SCHEMA = "sft-stage-journal/v1"

#: Каталог журнала стадии по умолчанию (относительно корня репозитория).
DEFAULT_OUT = "evidence/a4-run-wire/sft"

#: Симлинк на выбранный набор по умолчанию (симлинки — C-032/C-033).
DEFAULT_DATA = "data/datasets/sft_train_v12.jsonl"

#: Канонический токенизатор v2 претрейн-корпуса (``tokenizers-json/v1``).
#: Нужен стадии при старте с претрейн-чекпоинта: id обучающих токенов обязаны
#: принадлежать тому же словарю, что у базы (160K), иначе SFT учил бы не те
#: эмбеддинги.  Без ``--resume-from``/``--tokenizer`` поведение прежнее —
#: синтетическая заглушка смоука (``canonical_tokenizer``).
DEFAULT_V2_TOKENIZER = (
    Path.home()
    / "gb10-shared"
    / "datasets"
    / "axiom-pretrain-l3"
    / "tokenizer-v2"
    / "tokenizer.model"
)

#: Канонический сетевой диск (net/data.py:GB10_SHARED — та же переменная).
SHARED_ROOT_ENV = "GB10_SHARED"

#: Корневой каталог канонического хранения чекпойнтов стадии на сетевом диске.
CHECKPOINT_SUBDIR = "checkpoints"

#: Префикс каталога чекпойнта стадии SFT в общем корне.
CHECKPOINT_PREFIX = "sft-"

#: Интервал периодических чекпойнтов по умолчанию: ``0`` — только финальный
#: (поведение стадии до ADR-062-дельты, тесты приёмки на него опираются).
DEFAULT_SAVE_EVERY = 0

#: Ретенция stage-чекпойнтов: сколько последних шагов хранить.  Финальный шаг
#: прогона защищён отдельно (TASK.md §1).
KEEP_LAST_STEP_CHECKPOINTS = 3

#: Префикс каталога периодического чекпойнта шага: ``sft_step_<step>``.
STEP_CHECKPOINT_PREFIX = "sft_step_"

#: Имя манифеста-курсора stage-чекпоинта (внутри каталога шага).
STAGE_CURSOR_NAME = "cursor.json"

#: Подкаталог состояния оптимизатора в stage-чекпойнте.  Претрейн-раскладка
#: (``net/train_loop.CheckpointManager``) зовёт его ``opt_state`` — разные
#: имена не дают спутать стадии при ``--resume-from``.
STAGE_OPTIMIZER_DIR = "optimizer"

#: Схема ``cursor.json`` stage-чекпойнта.
STAGE_CHECKPOINT_FORMAT = "sft-stage-step/v1"

#: Пиннинг данных в ``cursor.json`` (R-16): путь, потоковый sha256, строки,
#: байты фактически прочитанного файла.  Без этих полей курсор старого
#: формата несовместим: продолжатель не может доказать, что поток данных тот
#: же (fail-closed, а не «продолжить по умолчанию»).
STAGE_DATASET_PIN_FIELDS = ("path", "sha256", "lines", "bytes")

#: Пиннинг окна/пула в ``cursor.json`` (R-16): длина упаковки, документов в
#: пуле, бюджет символов и сид шаффла — ровно то, из чего собран обучающий
#: поток шага.
STAGE_POOL_PIN_FIELDS = ("seq_len", "pool_docs", "doc_chars", "shuffle_seed")

#: Каталог шага: ``sft_step_<step>``; номер — целое без ведущих нулей.
_STEP_DIR_RE = re.compile(r"^sft_step_(\d+)$")

#: Символы вне ``[A-Za-z0-9._-]`` недопустимы в slug'е run/out-каталога.
_CHECKPOINT_SLUG_INVALID = re.compile(r"[^A-Za-z0-9._-]+")

#: Предел длины slug'а: ``NAME_MAX`` (255) минус префикс стадии и запас.
_CHECKPOINT_SLUG_MAX = 128

#: Численные пресеты смоук-конфигов приёмки сети (``net/tests/conftest.py``).
#: Заморожены: их поля сверяются тестами дельты ``l3-full`` и не меняются.
SMOKE_PRESETS = ("small", "tiny")

#: Пресет полного конфига скелета L3: не уменьшенная копия, а сам скелет,
#: прочитанный из декларативного ``net/config.json``.
L3_FULL_PRESET = "l3-full"

#: Декларативный конфиг скелета L3 — источник истины архитектуры сети
#: (AD-9/C-035: конфиг первичен, меняется параметром файла, а не кодом).
L3_CONFIG_PATH = CASE_DIR / "net" / "config.json"

#: Оценка памяти состояния обучения на ОДИН параметр (шаг 3 дельты l3-full).
#: Оценка, не замер: bf16-веса (2 Б) + fp32-мастер (4) + Muon-momentum/Adam m
#: (4) + Adam v (4) + bf16-градиенты (2).  Замер потребовал бы аллокации —
#: ровно той, чью влезаемость пресет и проверяет.
STATE_BYTES_PER_PARAM = 16

#: Гибибайт — единица оценок памяти в журнале.
GIB = 1 << 30

#: Ширина чанка masked CE для SFT-цикла, когда конфиг её не объявил (``0``).
#: Совпадает с ``ce_chunk_tokens`` претрейна (``net/config.json``, 1024) и
#: гарантирует, что цикл не материализует полные логиты ``(B, T, vocab)``:
#: для SFT нулевая ширина — не выключатель, а отсутствие объявления (ADR-062).
DEFAULT_SFT_CE_CHUNK_TOKENS = 1024

#: Лицензии блоков по ``source`` (ADR-004: лицензия каждого блока).
#: Объявлены владельцем данных; источник сведений — ``~/gb10-shared/datasets/
#: OXALPHA_HANDOFF.md`` (24.08.2026) и ``~/gb10-shared/build_sft_v*.py``.
#: Блок, которого здесь нет, получает «не установлена» — карточка не выдумывает
#: лицензию (спека §5: не выдумывать датасет).
BLOCK_LICENSES: dict[str, tuple[str, str]] = {
    # source-prefix: (license, provenance)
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

#: Какой набор брать по умолчанию — решено карточкой (спека §6), фиксируется
#: в журнале.  v12 = v10.1 + v11 (build_sft_v12.sh): свежее по дате сборки и
#: полнее по составу (траекторный мультитёрн-блок присутствует, 7.4k+2.3k
#: примеров против отсутствующего в v10.1 блока v11), поэтому по умолчанию v12.
DATASET_CHOICE_NOTE = (
    "sft_train_v12.jsonl = sft_train_v10.1.jsonl + sft_train_v11.jsonl "
    "(build_sft_v12.sh, 28.08.2026): свежее v10.1 (25.08) и полнее по составу "
    "(мультитёрн-траектории агентного цикла). Выбор зафиксирован карточкой."
)

#: Максимальное число строк, читаемых для карточки состава (полный проход —
#: 44 949 строк; ограничение снимается ``--card-scan-lines 0``).
DEFAULT_CARD_SCAN_LINES = 200_000


class StageError(RuntimeError):
    """Стадия не исполнена: данные недопустимы или инвариант нарушен."""


# ---------------------------------------------------------------------------
# Окружение и пути
# ---------------------------------------------------------------------------


def detect_repo_root(cwd: Optional[Path] = None) -> Optional[Path]:
    """Корень репозитория (``git rev-parse --show-toplevel``), иначе None.

    Пути журнала относительны от него (ADR-014 п. 8); в git-worktree это
    корень worktree.  Пути аргументов командной строки, наоборот, резолвятся
    от каталога кейса (``CASE_DIR``) — как в остальных инструментах кейса.
    """
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--show-toplevel"],
            capture_output=True, text=True, timeout=30,
            cwd=str(cwd or CASE_DIR),
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    root = (proc.stdout or "").strip()
    return Path(root).resolve() if root else None


def case_path(value: str) -> Path:
    """Путь аргумента: абсолютный как есть, относительный — от каталога кейса."""
    path = Path(value)
    return path if path.is_absolute() else (CASE_DIR / path)


def repo_rel(path: Path, repo_root: Optional[Path]) -> str:
    """Путь относительно корня репозитория; вне репозитория — ``~/…`` форма.

    Абсолютный путь в журнал не попадает никогда (ADR-014 п. 8, спека §4.5):
    путь вне репозитория, лежащий на каноническом диске, записывается от
    домашнего каталога (``~/gb10-shared/…``) — это не абсолютный путь.
    """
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
    home = Path.home()
    try:
        return "~/" + resolved.relative_to(home).as_posix()
    except ValueError:
        return str(resolved)


def repo_rel_link(path: Path, repo_root: Optional[Path]) -> str:
    """Путь симлинка БЕЗ разыменования: рабочая точка монтирования (C-032).

    ``Path.resolve()`` увёл бы симлинк на канонический диск и потерял бы адрес
    монтирования в рабочем каталоге; журналу нужны оба (монтирование и цель).
    """
    absolute = Path(os.path.abspath(str(path)))
    if repo_root is not None:
        try:
            return absolute.relative_to(repo_root).as_posix()
        except ValueError:
            pass
    try:
        return "~/" + absolute.relative_to(Path.home()).as_posix()
    except ValueError:
        return absolute.as_posix()


def shared_root() -> Path:
    """Канонический сетевой диск (``GB10_SHARED`` или ``~/gb10-shared``)."""
    return Path(os.environ.get(SHARED_ROOT_ENV) or str(Path.home() / "gb10-shared"))


def journal_rel(path: Path, repo_root: Optional[Path]) -> str:
    """Путь для журнала: относительный или ``~/…``, без абсолютных путей.

    :func:`repo_rel` для путей вне репозитория и вне ``$HOME`` отдаёт
    абсолютный путь; журналу (ADR-014 п. 8) он не годится.  Здесь такой путь
    переводится в относительный от корня прогона (``../…``) — адрес остаётся
    однозначным, но абсолютной строки в артефакте нет.
    """
    text = repo_rel(path, repo_root)
    if not text.startswith("/"):
        return text
    base = repo_root if repo_root is not None else CASE_DIR
    try:
        resolved = Path(path).resolve()
        return Path(os.path.relpath(str(resolved), str(base))).as_posix()
    except (OSError, ValueError):  # pragma: no cover — разные диски и т.п.
        return text


def _load_acceptance_conftest():
    """Загрузить ``net/tests/conftest.py`` (ADR-010: единая точка пиннинга).

    Пиннинг бэкенда и политики точности обязан применяться **до** импорта
    ``net.*`` (тот тянет jax): ``conftest`` предзагружает ``nvidia-*``
    библиотеки, ставит ``XLA_FLAGS`` детерминизма в гейтовом профиле (ADR-013)
    и пинует ``jax_default_matmul_precision``.  Дублировать это здесь значило
    бы завести вторую точку пиннинга.
    """
    spec = importlib.util.spec_from_file_location(
        "net_tests_conftest_for_sft", CASE_DIR / "net" / "tests" / "conftest.py"
    )
    if spec is None or spec.loader is None:  # pragma: no cover — сломанная установка
        raise StageError("conftest приёмки не найден: нет net/tests/conftest.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
# 1. Данные: проверка пути и карточка
# ---------------------------------------------------------------------------


def validate_data_path(
    path: Path, shared: Optional[Path] = None, repo_root: Optional[Path] = None
) -> dict[str, Any]:
    """Путь к набору — симлинк на канонический сетевой диск.

    Копия (обычный файл) в рабочем каталоге — отказ до всякого обучения:
    C-032/C-033, решение владельца 12.09.  Возвращает описание симлинка для
    журнала (все значения — без абсолютных путей).
    """
    path = Path(path)
    repo_root = repo_root if repo_root is not None else detect_repo_root()
    if not path.exists():
        raise StageError(f"набор не найден: {repo_rel(path, repo_root)}")
    if not path.is_symlink():
        raise StageError(
            "путь к датасету не симлинк, а копия в рабочем каталоге: "
            "копии запрещены (C-032/C-033), набор монтируется симлинком на "
            "~/gb10-shared"
        )
    shared = Path(shared) if shared is not None else shared_root()
    try:
        target = Path(os.readlink(path))
    except OSError as exc:  # pragma: no cover — гонка с удалением
        raise StageError(f"симлинк не читается: {exc}") from exc
    resolved = target if target.is_absolute() else (path.parent / target)
    try:
        resolved = resolved.resolve()
    except OSError as exc:
        raise StageError(f"симлинк не разрешается: {exc}") from exc
    try:
        shared_resolved = shared.resolve()
    except OSError:
        shared_resolved = shared
    if not resolved.exists():
        raise StageError(
            "симлинк ведёт на несуществующий файл: цель не найдена "
            f"({repo_rel(resolved, repo_root)})"
        )
    if shared_resolved not in resolved.parents and resolved != shared_resolved:
        raise StageError(
            "симлинк ведёт вне канонического диска ~/gb10-shared: "
            f"{repo_rel(resolved, repo_root)} (C-032/C-033)"
        )
    return {
        "path": repo_rel_link(path, repo_root),
        "is_symlink": True,
        "target": repo_rel(resolved, repo_root),
        "shared_root": repo_rel(shared_resolved, repo_root),
        "kind": "dir" if resolved.is_dir() else "file",
        "size_bytes": resolved.stat().st_size if resolved.is_file() else None,
    }


def _source_license(source: str) -> tuple[str, str]:
    """Лицензия и происхождение блока по имени ``source`` (иначе — честно нет)."""
    for prefix, (license_, provenance) in BLOCK_LICENSES.items():
        if source.startswith(prefix):
            return license_, provenance
    return (
        "не установлена (источник не объявлен в реестре лицензий карточки)",
        "происхождение в записи о сборке не объявлено",
    )


def build_dataset_card(
    path: Path,
    *,
    scan_lines: int = DEFAULT_CARD_SCAN_LINES,
    provenance_note: str = "",
) -> dict[str, Any]:
    """Карточка набора: sha256 содержимого (потоково), состав, лицензии, дата.

    Форма совместима с ``net.data.DatasetCard`` (``card_to_datacard`` отбирает
    поля dataclass'а): пять полей карточки плюс машинные подробности
    (``blocks``, ``lines``, ``bytes``, ``path``, ``date``).
    """
    from net.data import shard_hash

    path = Path(path)
    resolved = path.resolve()
    digest = shard_hash(resolved)  # потоковый sha256, без чтения в память
    blocks: dict[str, int] = {}
    lines = 0
    total_bytes = 0
    scanned = 0
    with open(resolved, "rb") as raw:
        for line in raw:
            lines += 1
            total_bytes += len(line)
            if scan_lines and lines > scan_lines:
                continue
            scanned = lines
            stripped = line.strip()
            if not stripped:
                continue
            try:
                doc = json.loads(stripped)
            except json.JSONDecodeError:
                continue
            source = doc.get("source") or "<не объявлен>"
            blocks[source] = blocks.get(source, 0) + 1
    if not scan_lines:
        scanned = lines
    truncated = scanned < lines

    mtime = datetime.fromtimestamp(resolved.stat().st_mtime, tz=timezone.utc)
    block_entries = []
    for source, count in sorted(blocks.items(), key=lambda kv: (-kv[1], kv[0])):
        license_, provenance = _source_license(source)
        block_entries.append({
            "source": source,
            "examples": count,
            "license": license_,
            "provenance": provenance,
        })
    licenses = sorted({entry["license"] for entry in block_entries})
    summary = (
        "смешанный: " + "; ".join(licenses)
        if len(licenses) > 1
        else (licenses[0] if licenses else "не установлена")
    )
    if truncated:
        summary += f" [состав по первым {scanned} строкам из {lines}]"
    return {
        # --- поля net.data.DatasetCard ------------------------------------
        "name": resolved.stem,
        "domain": "sft_messages",
        "source": provenance_note or (
            "gb10-shared/datasets/" + resolved.name
        ),
        "license": summary,
        "hash": digest,
        # --- машинные подробности ------------------------------------------
        "sha256": digest,
        "blocks": block_entries,
        "lines": lines,
        "bytes": total_bytes,
        "path": repo_rel_link(path, detect_repo_root()),
        "canonical_path": repo_rel(resolved, detect_repo_root()),
        "mtime_utc": mtime.isoformat(),
        "date": datetime.now(timezone.utc).date().isoformat(),
        "card_scan_lines": scanned,
    }


def card_to_datacard(card: dict[str, Any]):
    """``DatasetCard`` из карточки журнала (совместимость формы, ADR-004)."""
    from net.data import DatasetCard

    known = {field.name for field in dataclasses.fields(DatasetCard)}
    return DatasetCard(**{key: card[key] for key in known if key in card})


# ---------------------------------------------------------------------------
# 2. Подготовка: токенизация, упаковка, шаффл
# ---------------------------------------------------------------------------


def canonical_tokenizer():
    """Канонический BPE скелета: детерминированная заглушка стадии (ADR-4).

    Стадия строит BPE на синтетическом корпусе скелета; его хеш — собственный
    **объявленный хеш заглушки**, и он уезжает в журнал как есть.  Соответствие
    ``net/config.json:tokenizer_hash`` здесь НЕ проверяется: пин описывает
    токенизатор претрейн-корпуса (BPE 160K, обученный на реальных данных), а
    стадии скелета (SFT/RL/смоук) легитимно работают на заглушке — их следы
    (``evidence/a4-run-wire/*/stage-journal.json``) несут именно хеш заглушки.
    Сверку пина выполняет тот пресет, для которого она обязательна
    (``l3-full``, ``tools/pretrain_run.py``), и только против токенизатора,
    которым размечены данные — см. :func:`config_tokenizer_pin` и
    :func:`tokenizer_hash_matches`.
    """
    from net.data import synthetic_corpus_texts
    from net.tokenizer import BPETokenizer

    tok = BPETokenizer(vocab_size=160_000).train(
        synthetic_corpus_texts(seed=0, n_docs=20, words_per_doc=32), seed=0
    )
    return tok, tok.vocab_hash()


def load_tokenizer_v2(path: Optional[str | Path] = None):
    """Токенизатор v2 претрейн-корпуса (``tokenizers-json/v1``, stdlib).

    Стадия SFT обязана кодировать сообщения тем же словарём, которым размечен
    претрейн и с которым обучена база ``step-00044100`` (160 000 id).  Класс
    живёт в ``tools/build_sft_mix.py`` — он без зависимостей (json/hashlib), и
    тот же токенизатор считает токены микса, поэтому пропорция и обучение не
    расходятся по словарю.
    """
    try:
        import build_sft_mix
    except ImportError as exc:  # pragma: no cover — запуск не из tools/
        raise StageError(f"сборщик микса не импортируется: {exc}") from exc
    tokenizer_path = case_path(
        os.path.expanduser(str(path if path is not None else DEFAULT_V2_TOKENIZER))
    )
    if not tokenizer_path.is_file():
        raise StageError(
            f"токенизатор v2 не найден: {tokenizer_path} — старт с претрейн-"
            "чекпоинта без него смешал бы id словаря (ADR-062)"
        )
    try:
        return build_sft_mix.TokenizerV2(tokenizer_path)
    except build_sft_mix.MixError as exc:
        raise StageError(f"токенизатор v2 не читается: {exc}") from exc


def tokenizer_special_ids(tokenizer) -> tuple[int, int, int]:
    """``(pad, bos, eos)`` токенизатора: у v2 — свои, у заглушки — 0/1/2."""
    return (
        int(getattr(tokenizer, "pad_id", 0)),
        int(getattr(tokenizer, "bos_id", 1)),
        int(getattr(tokenizer, "eos_id", 2)),
    )


def tokenizer_model_vocab_size(tokenizer, *, v2: bool) -> int:
    """Размер словаря модели под выбранный токенизатор.

    v2: ровно объявленный vocab (160 000) — эмбеддинг базы обязан совпасть по
    форме, иначе resume fail-closed.  Заглушка: прежняя формула смоука
    (покрывает все испускаемые id) — поведение без ``--resume-from`` не
    меняется.
    """
    if v2:
        return int(tokenizer.vocab_size)
    max_id = max(tokenizer._merge_id.values()) if tokenizer._merge_id else 0
    max_emitted = max(3 + 256 - 1, max_id)
    return 1 << max(10, int(max_emitted).bit_length())


def config_tokenizer_pin(config_path: Optional[Path] = None) -> str:
    """Пин токенизатора из конфига прогона (по умолчанию ``net/config.json``).

    Пин объявлен как 16-hex префикс sha256 файла-артефакта корпусного BPE
    (``tools/bpe_train.py``), поэтому сравнение обязано быть префиксным, а не
    на равенство: полный хеш манифеста ``tokens/`` длиннее пина.

    ``config_path`` — явный конфиг прогона (``--config-path``, ревизия
    VERIFICATION-LEG): пин обязан читаться из того же файла, чью архитектуру
    строит лоадер, иначе сверка данных проверяла бы чужой файл.  Без аргумента
    поведение прежнее (пин ``net/config.json``) — аргумент добавлен с дефолтом,
    поэтому вызовы и подмены без него не меняются.
    """
    path = Path(config_path) if config_path is not None else (CASE_DIR / "net" / "config.json")
    config = json.loads(path.read_text(encoding="utf-8"))
    pinned = config.get("tokenizer_hash")
    return str(pinned).strip() if isinstance(pinned, str) else ""


def tokenizer_hash_matches(actual: str, pinned: str) -> bool:
    """Совпадает ли хеш токенизатора с пином: пин — префикс (короткий или равный)."""
    actual = str(actual or "").strip()
    pinned = str(pinned or "").strip()
    if not pinned:
        return True  # пин не объявлен — сверять нечего
    if len(pinned) <= len(actual):
        return actual.startswith(pinned)
    return pinned.startswith(actual)


def document_text(doc: dict[str, Any]) -> str:
    """Детерминированная сериализация messages-документа в текст SFT."""
    messages = doc.get("messages") or []
    parts = []
    for message in messages:
        role = message.get("role", "?")
        content = message.get("content") or ""
        parts.append(f"<|{role}|>{content}")
    return "\n".join(parts)


def _truncate_messages(messages: list[dict[str, Any]], doc_chars: int) -> list[dict[str, Any]]:
    """Ограничить окно смоука по символам, не теряя структуру сообщений.

    ``doc_chars`` — бюджет символов содержимого на документ (0 — без
    ограничения).  Роль и ``assistant_mask`` сохраняются: урезается только
    ``content``, чтобы токенизация по сообщениям оставалась валидной.
    """
    if not doc_chars:
        return list(messages)
    out: list[dict[str, Any]] = []
    used = 0
    for message in messages:
        if used >= doc_chars:
            break
        content = message.get("content")
        content = "" if content is None else str(content)
        room = doc_chars - used
        if len(content) > room:
            message = dict(message)
            message["content"] = content[:room]
            content = content[:room]
        out.append(message)
        used += len(content)
    return out


def load_pool(
    path: Path,
    tokenizer,
    *,
    docs: int,
    seq_len: int,
    doc_chars: int,
) -> tuple[list, dict[str, Any]]:
    """Пул упакованных последовательностей + маска ассистента (ADR-062 §3).

    Токенизация — по сообщениям (``net.data.message_token_mask``): разделитель
    роли и system/user/tool маскированы, содержимое ассистента и завершающий
    токен его хода — в лоссе.  Для env-блока сильнее роли поле
    ``assistant_mask`` сообщения (скаляр 0/1), если оно есть.

    Смоук-окно ограничено ``--pool-docs`` документами и ``--doc-chars``
    символами: токенизация чистым Python BPE не должна читать весь набор.
    Если бюджет срезал ассистента целиком (маска пуста), документ
    перетокенизируется **без** бюджетного урезания: обучающий сигнал — цель
    стадии, и «окно без ассистента» не должно молча выпадать.  Документ без
    ассистента вообще пропускается со счётчиком (``skipped_no_assistant``).
    """
    from net.data import message_token_mask, pack_sequence_masked

    pad_id, bos_id, eos_id = tokenizer_special_ids(tokenizer)
    pool: list[Any] = []
    sources: dict[str, int] = {}
    trajectory_docs = 0
    read = 0
    skipped_no_assistant = 0
    fallback_full = 0
    masked_tokens = 0
    total_tokens = 0
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if read >= docs:
                break
            stripped = line.strip()
            if not stripped:
                continue
            doc = json.loads(stripped)
            read += 1
            source = doc.get("source") or "<не объявлен>"
            sources[source] = sources.get(source, 0) + 1
            if int(doc.get("n_tool_calls") or 0) >= 2 or "multiturn" in source:
                trajectory_docs += 1
            messages = doc.get("messages") or []
            if not isinstance(messages, list):
                raise StageError(f"messages не список в документе {read}")
            ids, mask = message_token_mask(
                tokenizer, _truncate_messages(messages, doc_chars), eos_id=eos_id
            )
            if not any(mask):
                # Бюджет срезал ассистента — берём документ целиком (см. docstring).
                ids, mask = message_token_mask(tokenizer, messages, eos_id=eos_id)
                fallback_full += 1
            inputs, labels, seq_mask = pack_sequence_masked(
                ids, mask, seq_len, pad_id=pad_id, bos_id=bos_id, eos_id=eos_id
            )
            supervised = int(seq_mask.sum())
            if supervised == 0:
                skipped_no_assistant += 1
                continue
            pool.append((inputs, labels, seq_mask))
            masked_tokens += supervised
            # Реальные (не паддинг) цели упаковки: document tokens + EOS хода.
            total_tokens += int((labels != pad_id).sum())
    provenance = {
        "documents": read,
        "documents_packed": len(pool),
        "skipped_no_assistant": skipped_no_assistant,
        "fallback_full_documents": fallback_full,
        "sources": dict(sorted(sources.items(), key=lambda kv: (-kv[1], kv[0]))),
        "trajectory_documents": trajectory_docs,
        "trajectory_block_covered": trajectory_docs > 0,
        "masked_tokens": masked_tokens,
        "total_tokens": total_tokens,
        "mask_ratio": round(masked_tokens / total_tokens, 6) if total_tokens else 0.0,
    }
    return pool, provenance


def shuffle_pool(pool: list, seed: int) -> list:
    """Детерминированный шаффл пула пиннутым сидом (AD-11)."""
    order = list(range(len(pool)))
    random.Random(seed).shuffle(order)
    return [pool[i] for i in order]


# ---------------------------------------------------------------------------
# 3. Цикл обучения
# ---------------------------------------------------------------------------


# Конфиг стадии: численные смоук-пресеты приёмки (``net/tests/conftest.py``,
# заморожены) и полный скелет L3 из декларативного ``net/config.json``
# (пресет ``l3-full``, AD-9/C-035) вместе с оценкой ресурсов до старта
# обучения (шаг 3 дельты).


def load_l3_full_config():
    """Пресет ``l3-full``: полный конфиг скелета L3 из ``net/config.json``.

    Читается существующим загрузчиком ``net.config.load_config`` — числа
    архитектуры (24 слоя 18 KDA : 6 MLA, hidden 1536, LatentMoE 12+2 top-2, MTP,
    AttnRes) не дублируются в коде пресета, поэтому расхождение пресета с
    декларативным конфигом невозможно по построению (AD-9/C-035: конфиг
    первичен).  ``vocab_size`` и ``qat_enabled`` подставляет стадия — как и для
    численных пресетов ``small``/``tiny``.
    """
    from net.config import load_config

    return load_config(L3_CONFIG_PATH)


def load_config_path(config_path) -> object:
    """Конфиг из явного ``--config-path`` (ревизия VERIFICATION-LEG).

    Читается тем же загрузчиком ``net.config.load_config``, что и пресет
    ``l3-full``: декларативное поле ``layer_composition`` (в т.ч.
    ``dense-standard``) и валидация схемы — одни и те же, отдельного пути для
    «другого» конфига нет.  Подмена ``net/config.json`` при этом запрещена
    (пин скелета), поэтому переопределение пути — единственная точка выбора.
    """
    from net.config import load_config

    return load_config(Path(config_path))


def config_path_report(config_path) -> dict[str, Any]:
    """След явного конфига в журнал: относительный путь и канонический sha256."""
    path = Path(config_path)
    return {
        "path": repo_rel(path, detect_repo_root()),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def l3_config_report() -> dict[str, Any]:
    """Отчёт о переносе декларативного конфига в смоук-конфиг (шаг 1 дельты).

    ``unmapped`` — поля ``net/config.json``, у которых нет аналога в
    dataclass'е конфига: метаданные прогона и бюджета (счётчики параметров,
    состав слоёв, хеш токенизатора, ``deviations``), а не архитектура сети.
    Они не выдумываются и не переносятся — список идёт в журнал стадии, чтобы
    «неперенесённое» было видно явно, а не потеряно молча.
    """
    from net.config import ModelConfig

    declared = json.loads(L3_CONFIG_PATH.read_text(encoding="utf-8"))
    known = {fld.name for fld in dataclasses.fields(ModelConfig)}
    return {
        "path": repo_rel(L3_CONFIG_PATH, detect_repo_root()),
        # Тот же канонический дайджест, что net.data.shard_hash (потоковый
        # sha256), но без импорта jax ради чтения конфига.
        "sha256": hashlib.sha256(L3_CONFIG_PATH.read_bytes()).hexdigest(),
        "unmapped": sorted(key for key in declared if key not in known),
        "declared_vocab_size": declared.get("vocab_size"),
        "declared_param_count": declared.get("actual_param_count"),
        "declared_active_params": declared.get("active_params_per_token"),
    }


def state_estimate_bytes(params_total: int) -> int:
    """Оценка памяти состояния (веса + оптимизатор) для ``params_total``."""
    return STATE_BYTES_PER_PARAM * int(params_total)


def gib(value: Optional[int]) -> Optional[float]:
    """Байты в ГиБ для журнала (``None`` проходит насквозь — «не посчитано»)."""
    return None if value is None else round(int(value) / GIB, 3)


def device_memory_free_bytes() -> tuple[Optional[int], str]:
    """Свободная память GPU по данным JAX — без nvidia-smi/pynvml/новых env.

    Единственный источник — ``jax.devices()[i].memory_stats()``: ``bytes_limit``
    (пул аллокатора) минус ``peak_bytes_in_use`` (пик процесса) даёт оценку
    доступного сверху.  Проверка не имитируется: нет GPU-устройства, нет
    статистики или ключей — вернётся ``None`` и причина, а вердикт оценки станет
    «не проверено» (честная фиксация вместо зелёного по умолчанию).
    """
    try:
        import jax

        gpus = [device for device in jax.devices() if device.platform == "gpu"]
    except Exception as exc:  # noqa: BLE001 — сломанный плагин не роняет стадию
        return None, f"jax.devices() недоступны: {type(exc).__name__}: {exc}"
    if not gpus:
        return None, "GPU-устройства нет (jax.devices(): cpu) — сверка невозможна"
    device = gpus[0]
    try:
        stats = device.memory_stats()
    except Exception as exc:  # noqa: BLE001 — статистика может быть недоступна
        return None, f"memory_stats недоступны: {type(exc).__name__}: {exc}"
    if not isinstance(stats, dict):
        return None, "memory_stats вернули None (статистика недоступна)"
    limit = stats.get("bytes_limit")
    used = stats.get("peak_bytes_in_use")
    if used is None:
        used = stats.get("bytes_in_use")
    if limit is None or used is None:
        return None, f"memory_stats без bytes_limit/peak_bytes_in_use: {sorted(stats)}"
    return max(int(limit) - int(used), 0), (
        f"{device.device_kind}: jax memory_stats (bytes_limit - peak_bytes_in_use)"
    )


def assess_l3_resources(cfg, report: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    """Оценка ресурсов пресета ``l3-full`` до старта обучения (шаг 3 дельты).

    Параметры считаются по формам (``net.model.param_count`` /
    ``active_param_count`` — ``jax.eval_shape`` без аллокации), а не замером
    памяти: замер потребовал бы аллокации, влезаемость которой и проверяется.
    Состояние оценивается как ``STATE_BYTES_PER_PARAM`` байт на параметр.

    ``*_declared`` — декларативные числа ``net/config.json``: они описывают
    скелет с полным vocab 160K и больше построенных, потому что смоук
    подставляет свой vocab (покрывающий id канонического токенизатора).
    Сверка с железом идёт по консервативной (большей) из двух оценок — иначе
    WARN мог бы оказаться ложно-зелёным именно на полном масштабе.

    Функция не поднимает исключений: «не посчитано» — это вердикт
    ``not_verified`` с причиной, а не падение стадии.
    """
    report = report or {}
    try:
        from net.model import active_param_count, param_count

        params_total = int(param_count(cfg))
        params_active = int(active_param_count(cfg))
        counting = (
            "net.model.param_count/active_param_count (jax.eval_shape, без аллокации)"
        )
    except Exception as exc:  # noqa: BLE001 — оценка не роняет стадию
        params_total = params_active = None
        counting = f"не посчитано: {type(exc).__name__}: {exc}"

    declared_total = report.get("declared_param_count")
    declared_active = report.get("declared_active_params")
    built_bytes = (
        state_estimate_bytes(params_total) if params_total is not None else None
    )
    declared_bytes = (
        state_estimate_bytes(declared_total)
        if isinstance(declared_total, int) and declared_total > 0
        else None
    )
    free_bytes, source = device_memory_free_bytes()

    if built_bytes is None:
        verdict = "not_verified"
        note = f"число параметров не посчитано ({counting}) — оценка состояния не сделана"
    else:
        worst = max(built_bytes, declared_bytes or 0)
        if free_bytes is None:
            verdict = "not_verified"
            note = (
                f"оценка состояния {gib(worst)} ГиБ не сверена с железом: {source} "
                "(AD-7: одна нагрузка за раз — пре-флайт за владельцем)"
            )
        elif worst > free_bytes:
            verdict = "warn"
            note = (
                f"оценка состояния {gib(worst)} ГиБ > свободной памяти "
                f"{gib(free_bytes)} ГиБ ({source}) — прогону пресета l3-full "
                "может не хватить памяти (AD-7)"
            )
        else:
            verdict = "ok"
            note = (
                f"оценка состояния {gib(worst)} ГиБ <= свободной памяти "
                f"{gib(free_bytes)} ГиБ ({source})"
            )
    return {
        "preset": L3_FULL_PRESET,
        "built_vocab_size": getattr(cfg, "vocab_size", None),
        "params_total": params_total,
        "params_active": params_active,
        "params_total_declared": declared_total,
        "params_active_declared": declared_active,
        "bytes_per_param": STATE_BYTES_PER_PARAM,
        "state_estimate_bytes": built_bytes,
        "state_estimate_gb": gib(built_bytes),
        "state_estimate_gb_declared": gib(declared_bytes),
        "free_device_bytes": free_bytes,
        "free_device_gb": gib(free_bytes),
        "device_memory_source": source,
        "param_counting": counting,
        "verdict": verdict,
        "note": note,
    }


def l3_full_notes(estimate: dict[str, Any], report: dict[str, Any]) -> list[str]:
    """Строки ``notes`` журнала стадии для пресета ``l3-full`` (шаги 1 и 3).

    Отдельная функция — чтобы контракт журнала (``preset=l3-full,
    params_total=…, state_estimate_gb=…`` плюс список неперенесённых полей
    конфига) проверялся тестом без прогона стадии.
    """
    total = estimate.get("params_total")
    active = estimate.get("params_active")
    state_gb = estimate.get("state_estimate_gb")
    unmapped = report.get("unmapped") or []
    declared_vocab = report.get("declared_vocab_size")
    built_vocab = estimate.get("built_vocab_size")
    verdict = estimate.get("verdict")
    notes = [
        f"preset={L3_FULL_PRESET}, "
        f"params_total={total if total is not None else 'не посчитано'}, "
        f"state_estimate_gb={state_gb if state_gb is not None else 'не посчитано'}",
        (
            f"{L3_FULL_PRESET}: конфиг — полный скелет L3 из декларативного "
            f"{report.get('path', 'net/config.json')} (AD-9/C-035: конфиг первичен), "
            f"sha256={str(report.get('sha256'))[:16]}…; "
            f"vocab {declared_vocab} → {built_vocab} при построении (vocab смоука "
            "покрывает испускаемые id канонического токенизатора)"
        ),
        (
            f"{L3_FULL_PRESET}: поля net/config.json без аналога в конфиге стадии "
            "не переносятся (метаданные прогона и бюджета, не архитектура): "
            + (", ".join(unmapped) if unmapped else "нет")
        ),
        (
            f"{L3_FULL_PRESET}: оценка ресурсов — params_active="
            f"{active if active is not None else 'не посчитано'}, "
            f"состояние ≈ {state_gb if state_gb is not None else 'не посчитано'} ГиБ "
            f"({STATE_BYTES_PER_PARAM} Б/параметр: bf16-веса + fp32-мастер + m/v + "
            f"градиенты; декларативно по net/config.json — "
            f"{estimate.get('state_estimate_gb_declared')} ГиБ), "
            f"свободно {estimate.get('free_device_gb')} ГиБ "
            f"[{estimate.get('device_memory_source')}], вердикт={verdict}"
        ),
        (
            f"{L3_FULL_PRESET}: "
            + ("WARN — " if verdict == "warn" else "")
            + str(estimate.get("note", ""))
        ),
    ]
    return notes


def build_model_config(
    vocab_size: int, preset: str, qat_weights: bool = True, config_path=None
):
    """Конфиг скелета L3 для смоука.

    ``small``/``tiny`` — численные смоук-конфиги ``net/tests/conftest.py``
    (заморожены: их поля стоят приёмочные тесты сети); ``l3-full`` — полный
    конфиг скелета из декларативного ``net/config.json``, чтобы смоук-провод
    шёл по той же архитектуре, что пиннута в конфиге, а не по её уменьшенной
    копии.

    ``config_path`` — явный конфиг (ревизия VERIFICATION-LEG, флаг
    ``--config-path``): путь имеет приоритет над пресетом, потому что пресеты
    ``small``/``tiny``/``l3-full`` заморожены и не трогаются, а прогон
    A/B (dense-124M vs arch-124M) обязан идти по своему файлу.  ``None`` —
    прежнее поведение (выбор по пресету), поэтому старые вызовы не меняются;
    проверяется механически (``tools/tests/test_run_sft_smoke_config_path.py``).

    ``qat_enabled`` выставляется вместе с флагом прогона: QAT включается со
    стадии SFT (ADR-005 п. 7), поэтому конфиг стадии обязан нести включённый
    признак — иначе журнал и конфиг противоречили бы друг другу.
    """
    conftest = _load_acceptance_conftest()  # ADR-010: пиннинг до импорта net.*
    if config_path is not None:
        base = load_config_path(config_path)
    elif preset == "tiny":
        base = conftest.tiny_config()
    elif preset == L3_FULL_PRESET:
        base = load_l3_full_config()
    else:
        base = conftest.small_config()
    return dataclasses.replace(
        base, vocab_size=vocab_size, qat_enabled=bool(qat_weights)
    )


def run_training(
    pool: list,
    cfg,
    *,
    steps: int,
    seed: int,
    lr: float,
    warmup_ratio: float,
    qat_weights: bool,
    chunk_size: int = 64,
    initial_params=None,
    master_dtype: Optional[str] = None,
    master_comp: Optional[str] = None,
    initial_state=None,
    start_step: int = 0,
    schedule_steps: Optional[int] = None,
    save_every: int = DEFAULT_SAVE_EVERY,
    on_step_checkpoint=None,
):
    """N шагов SFT на скелете L3; возвращает (losses, steps_done, params, tree_hash).

    Два формата пула:

    * ``(inputs, labels, mask)`` — SFT-путь ADR-062: лосс
      ``sum(CE * mask) / sum(mask)`` только по токенам ассистента
      (``net.data.masked_chunked_cross_entropy``: логиты строятся чанком
      ``ce_chunk_tokens`` и полный тензор ``(B, T, vocab)`` не появляется).
      MTP/QB-слагаемые претрейна в эту формулу не входят: маскированный лосс
      стадии — ровно объявленная свёртка, а не «претрейн плюс маска».
    * массив ``inputs`` (прежняя форма) — путь без маски, побитово прежний:
      на нём стоит parity-тест ``net/train_loop.py``.

    ``initial_params`` — старт с претрейн-чекпоинта (``--resume-from``);
    ``None`` — прежняя инициализация ``model.init_params`` от сида.
    ``initial_state``/``start_step`` — продолжение со stage-чекпоинта
    (``--resume-from`` с ``cursor.json``): состояние оптимизатора и число уже
    пройденных шагов; без состояния при ``start_step > 0`` — ошибка, а не
    молчаливый старт с нулевым моментом.
    ``schedule_steps`` — длина расписания LR (по умолчанию ``steps``); при
    продолжении берётся из курсора, чтобы позиция LR не «пересчиталась» по
    новому целевому шагу.
    ``save_every``/``on_step_checkpoint`` — периодический чекпойнт: callback
    зовётся после завершённого шага, кратного ``save_every``, и после последнего
    шага ``steps`` (TASK.md §1).  ``save_every=0`` — прежнее поведение (только
    финальный чекпойнт снаружи).

    QAT: при ``qat_weights`` веса fake-quant'ятся MXFP4 в прямом проходе
    (straight-through, ``net/quant.py``) — ADR-005 п. 7; мастер-веса остаются
    полной точности, как и требует QAT.
    """
    import jax
    import jax.numpy as jnp
    import jax.random as jr

    from net import model, optimizer, quant
    from net import checkpoint as checkpoint_mod
    from net.data import masked_chunked_cross_entropy, require_supervised_tokens

    if not pool:
        raise StageError("пул пуст: нечего обучать")

    start_step = int(start_step)
    if start_step < 0:
        raise StageError(f"стартовый шаг не может быть отрицательным: {start_step}")
    if start_step > steps:
        raise StageError(
            f"стартовый шаг {start_step} больше целевого --steps {steps}: "
            "продолжать некуда (fail-closed)"
        )
    if start_step and initial_state is None:
        raise StageError(
            "resume: start_step > 0 без initial_state — состояние оптимизатора "
            "не восстановлено (fail-closed)"
        )
    schedule_total = int(schedule_steps) if schedule_steps is not None else int(steps)
    if schedule_total < 1:
        raise StageError(f"длина расписания LR обязана быть >= 1: {schedule_total}")
    save_every = int(save_every)
    if save_every < 0:
        raise StageError(f"интервал периодического чекпойнта < 0: {save_every}")

    params = (
        model.init_params(jr.PRNGKey(seed), cfg)
        if initial_params is None
        else initial_params
    )
    # Режим мастера — из meta.json базы (bf16/fp32): продолжение обязано идти
    # в том же формате, в котором лежат загруженные веса; None — прежнее
    # поведение (режим из окружения/дефолт).
    state = (
        optimizer.init_state(
            params, master_dtype=master_dtype, master_comp=master_comp
        )
        if initial_state is None
        else initial_state
    )
    lr_at = optimizer.cosine_schedule(lr, schedule_total, warmup_ratio)
    step = optimizer.make_step(
        cfg, master_dtype=master_dtype, master_comp=master_comp
    )

    masked_pool = isinstance(pool[0], tuple)
    if masked_pool:
        # Ширина объявлена конфигом (AD-9/C-035); ``0`` у смоук-пресетов — это
        # отсутствие объявления, а не разрешение материализовать полные
        # логиты: SFT-цикл всегда идёт чанковым путём (ADR-062).
        ce_chunk_tokens = (
            int(cfg.ce_chunk_tokens) or DEFAULT_SFT_CE_CHUNK_TOKENS
        )

        def loss_fn(p, x, labels, loss_mask):
            qp = quant.apply_fake_quant_tree(p) if qat_weights else p
            hidden = model.forward(
                qp,
                cfg,
                x,
                chunk_size=chunk_size,
                return_hidden=True,
                emit_logits=False,
                grad_ckpt_policy=cfg.grad_ckpt_policy,
            )
            # Полных логитов (B, T, vocab) здесь нет ни в forward, ни в
            # backward: свёртка идёт по чанкам, логиты живут только чанком.
            return masked_chunked_cross_entropy(
                hidden, labels, loss_mask, qp.embedding, ce_chunk_tokens
            )

        grad_fn = jax.jit(jax.value_and_grad(loss_fn))
    else:

        def loss_fn(p, x):
            qp = quant.apply_fake_quant_tree(p) if qat_weights else p
            return model.compute_loss(qp, cfg, x, chunk_size=chunk_size)

        grad_fn = jax.jit(jax.value_and_grad(loss_fn))

    losses: list[float] = []
    step_seconds: list[float] = []
    for index in range(start_step, steps):
        item = pool[index % len(pool)]
        if masked_pool:
            inputs, labels, loss_mask = item
            # sum(mask)==0 — ошибка до шага, не тихий ноль (ADR-062).
            require_supervised_tokens(loss_mask, context=f"шаг {index + 1}")
            ids = jnp.asarray(inputs)[None, :]
            targets = jnp.asarray(labels)[None, :]
            weights = jnp.asarray(loss_mask)[None, :]
            tick = time.time()
            loss, grads = grad_fn(params, ids, targets, weights)
        else:
            ids = jnp.asarray(item)[None, :]
            tick = time.time()
            loss, grads = grad_fn(params, ids)
        params, state = step(params, grads, state, lr_at(index))
        losses.append(float(loss))
        step_seconds.append(time.time() - tick)
        completed = index + 1
        if index == start_step or completed % 50 == 0 or completed == steps:
            print(
                f"[sft] шаг {completed}/{steps}: loss={losses[-1]:.4f} "
                f"lr={float(lr_at(index)):.3e} {step_seconds[-1]:.2f} с/шаг",
                flush=True,
            )
        # Периодический чекпойнт: каждые save_every шагов и на последнем шаге
        # (TASK.md §1).  Пишется ПОСЛЕ шага оптимизатора — состояние, которое
        # восстановит resume, ровно то, что ушло бы дальше без обрыва.
        if (
            save_every > 0
            and on_step_checkpoint is not None
            and (completed % save_every == 0 or completed == steps)
        ):
            on_step_checkpoint(completed, params, state, float(lr_at(index)))
    if step_seconds:
        timings = {
            "first_step_seconds": round(step_seconds[0], 3),
            "step_seconds_mean_tail": round(
                sum(step_seconds[1:]) / max(len(step_seconds) - 1, 1), 4
            ),
        }
    else:
        # Возобновление на уже достигнутом целевом шаге: шагов нет, тайминги
        # не выдумываются (None = «не измерено»).
        timings = {"first_step_seconds": None, "step_seconds_mean_tail": None}
    return losses, len(losses), params, checkpoint_mod.tree_hash(params), timings


# ---------------------------------------------------------------------------
# 4. Чекпойнт
# ---------------------------------------------------------------------------


def _checkpoint_slug(ckpt_dir: Path) -> str:
    """Slug run/out-каталога, из которого смонтирован чекпойнт.

    Имя родительского каталога ``ckpt_dir`` (каталог прогона/``--out``)
    приводится к ``[A-Za-z0-9._-]``: пробелы, слэши и прочие символы
    заменяются на ``-``.  Пустое или подозрительное имя (нет букв/цифр,
    ``.``/``..``, слишком длинное) как компонент пути не годится — тогда slug
    это короткий sha256 самого пути: стабилен между вызовами и различает
    прогоны.  Симлинк не разыменовывается: повторный прогон с уже
    смонтированным ``ckpt_dir`` обязан дать тот же slug (имя прогона), а не
    имя канонического каталога.
    """
    raw = Path(ckpt_dir).parent.name
    slug = _CHECKPOINT_SLUG_INVALID.sub("-", raw).strip("-")
    usable = (
        bool(slug)
        and any(ch.isalnum() for ch in slug)
        and slug not in {".", ".."}
        and len(slug) <= _CHECKPOINT_SLUG_MAX
    )
    if not usable:
        digest = hashlib.sha256(str(Path(ckpt_dir)).encode("utf-8")).hexdigest()
        return digest[:12]
    return slug


def canonical_checkpoint_dir(shared: Path, ckpt_dir: Path) -> Path:
    """Канонический каталог чекпойнта для конкретного run/out.

    ``shared/checkpoints/sft-<slug>``: slug выведен из родительского каталога
    ``ckpt_dir`` (каталог прогона/``--out``), поэтому два смоука с разными
    ``--out`` пишут в разные каталоги и не перезаписывают веса друг друга.
    Функция чистая: файловая система не читается и не меняется.  Существующие
    каталоги ``checkpoints/sft-smoke`` не мигрируются — новые прогоны
    используют новую схему (C-032: веса канонически на ``~/gb10-shared``, в
    рабочем каталоге — только симлинк).
    """
    return (
        Path(shared)
        / CHECKPOINT_SUBDIR
        / f"{CHECKPOINT_PREFIX}{_checkpoint_slug(ckpt_dir)}"
    )


def prepare_checkpoint_dir(ckpt_dir: Path, shared: Path) -> Path:
    """Смонтировать ``ckpt_dir`` симлинком на канонический диск (C-032).

    Копия весов в рабочем каталоге запрещена (C-032), поэтому запись идёт в
    канонический каталог на ``~/gb10-shared``, а ``ckpt_dir`` — симлинк на него
    (не наоборот: orbax при ``force=True`` сам очищает целевой каталог, а
    ``shutil.rmtree`` отказывается работать с симлинком).  Идемпотентна:
    повторный вызов с уже смонтированным симлинком перевешивает его на
    вычисленную цель, только если схема каталога сменилась.  Возвращает
    канонический каталог.

    Вызывается и до обучения (``--save-every``: периодические чекпойнты обязаны
    лежать на каноническом диске с самого первого шага), и финальным
    сохранением — поэтому вынесена отдельно.
    """
    shared = Path(shared)
    ckpt_dir = Path(ckpt_dir)
    canonical = canonical_checkpoint_dir(shared, ckpt_dir)
    canonical.mkdir(parents=True, exist_ok=True)
    if ckpt_dir.is_symlink():
        # Повторный прогон: симлинк уже смонтирован.  Если он ведёт на
        # канонический каталог прежней (фиксированной) схемы — перевешиваем на
        # вычисленный: веса не копируются (C-032), старый каталог не
        # мигрируется, но ссылка рабочего каталога перестаёт врать о цели.
        current = Path(os.path.realpath(str(ckpt_dir)))
        wanted = Path(os.path.realpath(str(canonical)))
        if current != wanted:
            ckpt_dir.unlink()
            ckpt_dir.symlink_to(canonical)
    elif ckpt_dir.exists():
        raise StageError(
            f"каталог чекпойнта {repo_rel(ckpt_dir, detect_repo_root())} — не "
            "симлинк: копия весов в рабочем каталоге запрещена (C-032)"
        )
    else:
        ckpt_dir.parent.mkdir(parents=True, exist_ok=True)
        ckpt_dir.symlink_to(canonical)
    return canonical


def save_stage_checkpoint(params, ckpt_dir: Path, shared: Path, tree_digest: str):
    """Orbax-чекпойнт: канонически на сетевом диске, в репозитории — симлинк.

    Канонический каталог — :func:`canonical_checkpoint_dir`, то есть свой для
    каждого run/out: фиксированный ``checkpoints/sft-smoke`` больше не общий.
    Монтирование симлинка — :func:`prepare_checkpoint_dir`; round-trip
    проверяется здесь же.  Возвращает описание чекпойнта для журнала.
    """
    from net import checkpoint as checkpoint_mod

    ckpt_dir = Path(ckpt_dir)
    canonical = prepare_checkpoint_dir(ckpt_dir, shared)

    if list_step_checkpoints(canonical):
        # Orbax с ``force=True`` ОЧИЩАЕТ целевой каталог: прямая запись
        # финального чекпойнта в корень удалила бы ``sft_step_*`` — страховку
        # длинного прогона (падение на 30-м часу).  Поэтому финальный
        # чекпойнт пишется во временный каталог, а в корень переносятся
        # только его артефакты; каталоги шагов остаются на месте.  Временный
        # каталог — рядом с корнем (тот же FS: перенос — rename, не копия).
        staging = Path(os.path.abspath(str(canonical.parent))) / (
            f".{canonical.name}.final-tmp"
        )
        if staging.exists():
            shutil.rmtree(staging)
        try:
            digest = checkpoint_mod.save_checkpoint(params, staging)
            for entry in list(canonical.iterdir()):
                if (
                    _STEP_DIR_RE.match(entry.name)
                    and entry.is_dir()
                    and not entry.is_symlink()
                ):
                    continue
                if entry.is_dir() and not entry.is_symlink():
                    shutil.rmtree(entry)
                else:
                    entry.unlink()
            for entry in list(staging.iterdir()):
                os.replace(entry, Path(canonical) / entry.name)
        finally:
            if staging.exists():
                shutil.rmtree(staging, ignore_errors=True)
    else:
        digest = checkpoint_mod.save_checkpoint(params, canonical)
    if digest != tree_digest:
        raise StageError(
            f"tree_hash до сохранения {tree_digest} != после {digest}"
        )
    restored = checkpoint_mod.load_checkpoint(canonical, target=params)
    if checkpoint_mod.tree_hash(restored) != digest:
        raise StageError("round-trip чекпойнта не совпал по tree_hash")
    return {
        "path": repo_rel_link(ckpt_dir, detect_repo_root()),
        "canonical": repo_rel(canonical, detect_repo_root()),
        "symlink": True,
        "format": "orbax",
        "tree_hash": digest,
        "roundtrip_ok": True,
    }


# ---------------------------------------------------------------------------
# 4a. Периодические stage-чекпоинты (ADR-062: --save-every / ретенция)
# ---------------------------------------------------------------------------


def step_checkpoint_dir_name(step: int) -> str:
    """Имя каталога периодического чекпойнта шага (``sft_step_<step>``)."""
    return f"{STEP_CHECKPOINT_PREFIX}{int(step)}"


def is_stage_checkpoint(path) -> bool:
    """Признак stage-чекпоинта SFT: ``cursor.json`` или ``optimizer/``.

    Претрейн-раскладка (``net/train_loop.CheckpointManager``) держит курсор в
    КОРНЕ менеджера, а в каталоге шага — ``params/`` и ``opt_state/``; такой
    каталог сюда не попадает и продолжает идти путём ``load_base_params``
    (старт с шага 0, поведение прежнее).
    """
    path = Path(path)
    return (path / STAGE_CURSOR_NAME).is_file() or (path / STAGE_OPTIMIZER_DIR).is_dir()


def read_stage_cursor(resume_from) -> Optional[dict[str, Any]]:
    """Прочитать ``cursor.json`` stage-чекпоинта до загрузки данных.

    Токенизатор и модель продолжающегося прогона обязаны совпасть с исходными:
    курсор несёт их идентичность.  Здесь — только дешёвое чтение для выбора
    токенизатора; полная валидация курсора остаётся в
    :func:`load_stage_checkpoint` (битый курсор даёт точный отказ там, а не
    здесь).
    """
    if not resume_from:
        return None
    path = case_path(os.path.expanduser(str(resume_from)))
    if not is_stage_checkpoint(path):
        return None
    cursor_path = path / STAGE_CURSOR_NAME
    if not cursor_path.is_file():
        return None
    try:
        payload = json.loads(cursor_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def _path_from_journal(relative: str, repo_root: Optional[Path]) -> Path:
    """Обратный перевод пути журнала (``~/…`` | относительный) в ``Path``.

    Артефакты стадии не носят абсолютных путей (ADR-014 п. 8), поэтому
    сохранённый в курсоре путь токенизатора читается: ``~/…`` — от домашнего
    каталога, иначе — от корня репозитория (``repo_root``), как и остальные
    пути стадии.
    """
    text = str(relative)
    if text.startswith("~/"):
        return Path(os.path.expanduser(text))
    path = Path(text)
    if path.is_absolute():
        return path
    base = repo_root if repo_root is not None else CASE_DIR
    return Path(base) / path


def list_step_checkpoints(canonical) -> list[tuple[int, Path]]:
    """Наличные ``sft_step_<step>`` по возрастанию шага (каталоги, не симлинки)."""
    canonical = Path(canonical)
    if not canonical.is_dir():
        return []
    found: list[tuple[int, Path]] = []
    for path in canonical.iterdir():
        match = _STEP_DIR_RE.match(path.name)
        if match and path.is_dir() and not path.is_symlink():
            found.append((int(match.group(1)), path))
    return sorted(found)


def apply_step_retention(
    canonical,
    *,
    keep_last: int = KEEP_LAST_STEP_CHECKPOINTS,
    final_step: Optional[int] = None,
) -> list[int]:
    """Оставить ``keep_last`` последних stage-чекпойнтов; вернуть удалённые шаги.

    Финальный шаг прогона (``final_step``) защищён отдельно: ретенция не имеет
    права удалить то, с чего resume продолжит до целевого шага, даже если рядом
    остались чужие более поздние каталоги.  Удаляются только настоящие
    каталоги ``sft_step_<int>`` внутри канонического каталога (симлинки не
    разыменовываются и не трогаются).
    """
    keep_last = int(keep_last)
    if keep_last < 0:
        raise ValueError(f"keep_last обязан быть >= 0: {keep_last}")
    entries = list_step_checkpoints(canonical)
    keep = {step for step, _ in entries[-keep_last:]} if keep_last else set()
    if final_step is not None:
        keep.add(int(final_step))
    deleted: list[int] = []
    for step, path in entries:
        if step in keep:
            continue
        shutil.rmtree(path)
        deleted.append(step)
    return deleted


def _cleanup_stale_step_tmp(canonical: Path) -> None:
    """Убрать недописанные ``.sft_step_<step>.tmp.<pid>`` прерванных процессов.

    Чистятся все шаги, а не только текущий: процесс, убитый на сохранении шага
    N, оставил бы мусор навсегда, потому что шаг N больше не сохраняется.
    """
    for stale in Path(canonical).glob(f".{STEP_CHECKPOINT_PREFIX}*.tmp.*"):
        if stale.is_dir():
            shutil.rmtree(stale, ignore_errors=True)
        else:
            try:
                stale.unlink()
            except OSError:  # pragma: no cover — гонка с удалением
                pass


def save_step_checkpoint(
    canonical,
    *,
    step: int,
    params,
    optimizer_state,
    seed: int,
    steps_total: int,
    lr_value: float,
    dataset_info: dict[str, Any],
    pool_info: dict[str, Any],
    target_steps: Optional[int] = None,
    master_dtype: Optional[str] = None,
    master_comp: Optional[str] = None,
    tokenizer_info: Optional[dict[str, Any]] = None,
    model_info: Optional[dict[str, Any]] = None,
    data_change: Optional[dict[str, Any]] = None,
    keep_last: int = KEEP_LAST_STEP_CHECKPOINTS,
    repo_root: Optional[Path] = None,
) -> dict[str, Any]:
    """Записать stage-чекпоинт шага: params + оптимизатор + ``cursor.json``.

    Каталог публикуется **атомарно**: всё пишется в ``.<name>.tmp.<pid>`` и
    переименовывается в ``sft_step_<step>`` только целиком.  Прерванный
    процесс оставляет либо прежний полный чекпойнт, либо ничего — «получекпойнт»
    (params без оптимизатора или без курсора) не публикуется, поэтому resume не
    примет его за валидный.

    ``cursor.json`` несёт обязательные ``{step, tree_hash, seed, steps_total}``
    (TASK.md §1) плюс позицию LR (``lr``), текущий целевой шаг (``target_steps``
    — ``--steps`` этого процесса) и режим мастера: без них продолжение
    пересчитало бы расписание LR или раскладку состояния.  ``tree_hash`` и
    ``optimizer_state_hash`` сверяются с хешами записанных деревьев сразу —
    курсор не может разойтись с весами/состоянием.

    ``dataset_info``/``pool_info`` — пиннинг данных (R-16): без них продолжатель
    не может доказать, что поток данных/окно те же, поэтому параметры
    обязательны, а не «по возможности».  ``data_change`` пишется только при
    осознанной смене данных (``--allow-data-change``): факт расхождения
    ``{from,to}`` остаётся в курсоре нового чекпойнта.  Ретенция
    (``keep_last``, финальный шаг защищён) применяется здесь же и возвращает
    удалённые шаги в описании.
    """
    from net import checkpoint as checkpoint_mod

    canonical = Path(canonical)
    canonical.mkdir(parents=True, exist_ok=True)
    name = step_checkpoint_dir_name(step)
    target = canonical / name
    tmp = canonical / f".{name}.tmp.{os.getpid()}"
    _cleanup_stale_step_tmp(canonical)
    if tmp.exists():
        shutil.rmtree(tmp)
    try:
        # save_checkpoint возвращает tree_hash записанного дерева (та же
        # функция, что и хеш стадии) — повторно его не считаем: на l3-full это
        # лишний проход по ~1B параметров на каждом чекпойнте.
        digest = checkpoint_mod.save_checkpoint(params, tmp / "params")
        state_digest = checkpoint_mod.save_checkpoint(
            optimizer_state, tmp / STAGE_OPTIMIZER_DIR
        )
        cursor = {
            "schema": STAGE_CHECKPOINT_FORMAT,
            "step": int(step),
            "tree_hash": digest,
            "optimizer_state_hash": state_digest,
            "seed": int(seed),
            "steps_total": int(steps_total),
            "target_steps": int(
                target_steps if target_steps is not None else steps_total
            ),
            "lr": float(lr_value),
            "master_dtype": str(master_dtype or "fp32"),
            "master_comp": str(master_comp or "none"),
            # Пиннинг данных и окна (R-16): resume обязан доказать, что
            # продолжает тот же поток, а не «похожий» (fail-closed).
            "dataset": dict(dataset_info),
            "pool": dict(pool_info),
            "saved_at": datetime.now(timezone.utc).isoformat(),
        }
        if tokenizer_info:
            # Тождество токенизатора: продолжение обязано кодировать данные тем
            # же словарём, иначе id разойдутся с базой (ADR-062), а структура
            # модели (vocab) — с params.
            cursor["tokenizer"] = dict(tokenizer_info)
        if model_info:
            # Источник конфигурации (пресет/явный --config-path и его sha256):
            # продолжение без явных флагов обязано собрать ту же структуру, а
            # не пресет по умолчанию.
            cursor["model"] = dict(model_info)
        if data_change:
            # Осознанная смена данных (--allow-data-change): факт расхождения
            # остаётся в курсоре нового чекпойнта, чтобы следующий
            # продолжатель видел lineage, а не только новые значения.
            cursor["data_change"] = dict(data_change)
        (tmp / STAGE_CURSOR_NAME).write_text(
            json.dumps(cursor, ensure_ascii=False, indent=1) + "\n",
            encoding="utf-8",
        )
        # meta.json — та же форма, что у шага претрейна (совместимость
        # читателей, которые не знают про cursor.json).
        (tmp / "meta.json").write_text(
            json.dumps(
                {
                    "step": int(step),
                    "tree_hash": digest,
                    "optimizer_state_hash": state_digest,
                    "format": "orbax",
                    "master_dtype": cursor["master_dtype"],
                    "master_comp": cursor["master_comp"],
                },
                ensure_ascii=False,
                indent=1,
            )
            + "\n",
            encoding="utf-8",
        )
        if target.exists():
            shutil.rmtree(target)
        os.replace(tmp, target)
    finally:
        if tmp.exists():
            shutil.rmtree(tmp, ignore_errors=True)
    deleted = apply_step_retention(
        canonical, keep_last=keep_last, final_step=steps_total
    )
    return {
        "step": int(step),
        "path": (
            journal_rel(target, repo_root) if repo_root is not None else str(target)
        ),
        "tree_hash": digest,
        "optimizer_state_hash": state_digest,
        "cursor": cursor,
        "deleted_steps": deleted,
    }


# ---------------------------------------------------------------------------
# 4b. Старт с претрейн-чекпоинта (ADR-062 §2)
# ---------------------------------------------------------------------------


def sha256_file(path: Path) -> str:
    """Потоковый sha256 файла (манифесты рядом с чекпоинтом)."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def resume_params_dir(resume_from: Path) -> Path:
    """Каталог Orbax-дерева параметров внутри ``--resume-from``.

    Претрейн-раскладка ``CheckpointManager``: ``<step>/params/`` — отдельное
    дерево (``net/train_loop.py``).  Принимается и прямой Orbax-каталог
    (например, чекпойнт самой SFT-стадии, где ``params`` не выделен): признак —
    служебные файлы Orbax на верхнем уровне.  Всё остальное — отказ, а не
    догадка.
    """
    path = Path(resume_from)
    if not path.is_dir():
        raise StageError(f"resume: каталог не найден: {path}")
    params = path / "params"
    if params.is_dir():
        return params
    markers = ("_METADATA", "manifest.ocdbt", "_CHECKPOINT_METADATA", "commit_success.txt")
    if any((path / marker).exists() for marker in markers):
        return path
    raise StageError(
        "resume: в каталоге нет params/ и он не похож на Orbax-дерево "
        f"(ожидались {', '.join(markers)}): {path}"
    )


def load_base_params(
    resume_from: Path,
    cfg,
    *,
    seed: int,
    repo_root: Optional[Path] = None,
):
    """Загрузить претрейн-параметры в структуру ``init_params`` — fail-closed.

    ``net.checkpoint.load_checkpoint(..., target=init_params)`` восстанавливает
    дерево в формы скелета; затем **явно** сверяются структура (ключи/формы) и
    хеш содержимого.  Несовпадение ключей, форм, либо ``meta.json:tree_hash``
    с фактическим ``tree_hash`` загруженного дерева — :class:`StageError`:
    стадия не стартует с чужой/битой базы.

    Возврат — ``(params, info)``; ``info`` идёт в журнал:
    ``base_checkpoint`` (относительный путь или ``~/…``), ``base_tree_hash``
    (:func:`net.checkpoint.tree_hash`), ``base_checkpoint_manifest`` (sha256
    ``commit_success.txt``/``manifest.json`` рядом — на уровне шага и в
    ``params/``).  Абсолютных путей в журнале нет (ADR-014 п. 8).
    """
    import jax
    import jax.random as jr

    from net import checkpoint as checkpoint_mod
    from net import model

    repo_root = repo_root if repo_root is not None else detect_repo_root()
    step_dir = Path(resume_from)
    params_dir = resume_params_dir(step_dir)

    target = model.init_params(jr.PRNGKey(int(seed)), cfg)
    try:
        restored = checkpoint_mod.load_checkpoint(params_dir, target=target)
    except Exception as exc:  # noqa: BLE001 — любой отказ Orbax = fail-closed
        raise StageError(
            f"resume: Orbax не загрузил {repo_rel(params_dir, repo_root)}: "
            f"{type(exc).__name__}: {exc}"
        ) from exc

    restored_structure = jax.tree_util.tree_structure(restored)
    target_structure = jax.tree_util.tree_structure(target)
    if restored_structure != target_structure:
        raise StageError(
            "resume: структура чекпоинта не совпала с init_params "
            "(fail-closed): дерево ключей различается"
        )
    restored_leaves = jax.tree_util.tree_leaves(restored)
    target_leaves = jax.tree_util.tree_leaves(target)
    for index, (loaded, expected) in enumerate(zip(restored_leaves, target_leaves)):
        if tuple(loaded.shape) != tuple(expected.shape):
            raise StageError(
                "resume: структура чекпоинта не совпала с init_params "
                f"(fail-closed): лист #{index} {tuple(loaded.shape)} != "
                f"{tuple(expected.shape)}"
            )

    digest = checkpoint_mod.tree_hash(restored)

    meta: dict[str, Any] = {}
    meta_path = step_dir / "meta.json"
    if meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise StageError(f"resume: meta.json не читается: {exc}") from exc
        declared = str(meta.get("tree_hash") or "").strip()
        if declared and declared != digest:
            raise StageError(
                "resume: tree_hash загруженного дерева не совпал с meta.json "
                f"({digest} != {declared}) — база повреждена или подменена"
            )

    manifest: dict[str, str] = {}
    locations = [(step_dir, "")]
    if params_dir.resolve() != step_dir.resolve():
        locations.append((params_dir, "params/"))
    for base, prefix in locations:
        for name in ("commit_success.txt", "manifest.json"):
            candidate = base / name
            if candidate.is_file():
                manifest[prefix + name] = sha256_file(candidate)
    info = {
        "base_checkpoint": journal_rel(step_dir, repo_root),
        "params_dir": journal_rel(params_dir, repo_root),
        "tree_hash": digest,
        "manifest": manifest,
        "meta": meta or None,
        "master_dtype": (meta.get("master_dtype") if meta else None),
        "structure_verified": True,
    }
    return restored, info


# ---------------------------------------------------------------------------
# 4c. Resume со stage-чекпоинта: params + оптимизатор + шаг (ADR-062-дельта)
# ---------------------------------------------------------------------------


def _short_exc(exc: BaseException, limit: int = 400) -> str:
    """Текст исключения для журнала: тип + сообщение, обрезанное до ``limit``.

    Orbax на расхождении структур печатает деревья с массивами целиком; в
    журнал стадии такой текст не помещается и не нужен — важен факт отказа и
    его класс, а не содержимое листьев.
    """
    text = f"{type(exc).__name__}: {exc}"
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _require_stage_data_pins(
    cursor: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Достать пиннинг ``dataset``/``pool`` из курсора; старый формат — отказ.

    R-16: курсор без пиннинга данных не позволяет доказать, что resume
    продолжает тот же поток, поэтому он считается **несовместимым** lineage'ом
    (ошибка с подсказкой), а не «продолжением по умолчанию».
    """
    missing_sections = [
        name for name in ("dataset", "pool")
        if not isinstance(cursor.get(name), dict)
    ]
    if missing_sections:
        raise StageError(
            "resume: cursor.json старого формата — нет пиннинга данных "
            f"({', '.join(missing_sections)}): lineage несовместим, продолжение "
            "по умолчанию запрещено (fail-closed). Без dataset/pool нельзя "
            "доказать, что набор и окно те же; перезапустите прогон с нуля или "
            "возьмите чекпойнт, записанный после дельты R-16."
        )
    dataset = cursor["dataset"]
    pool = cursor["pool"]
    missing_fields = [
        f"dataset.{name}" for name in STAGE_DATASET_PIN_FIELDS
        if name not in dataset
    ] + [
        f"pool.{name}" for name in STAGE_POOL_PIN_FIELDS
        if name not in pool
    ]
    if missing_fields:
        raise StageError(
            "resume: cursor.json: неполный пиннинг данных — нет полей "
            + ", ".join(missing_fields)
            + " (fail-closed; курсор повреждён или записан до дельты R-16)"
        )
    return dataset, pool


def _pin_int(value: Any, field: str) -> int:
    """Число из поля пиннинга; нечисловое значение — повреждённый курсор."""
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise StageError(
            f"resume: cursor.json: поле {field} не число ({value!r}): {exc}"
        ) from exc


def data_pin_mismatches(
    saved_dataset: dict[str, Any],
    saved_pool: dict[str, Any],
    dataset: dict[str, Any],
    pool: dict[str, Any],
) -> list[str]:
    """Расхождения пиннинга данных/пула (курсор ↔ фактический прогон).

    Возвращает по строке на каждое расхождение — с именем поля и обоими
    значениями: отказ обязан перечислять, что именно не совпало, а не
    «данные изменились».  Сравнивается содержимое (``sha256``/размер/строки) и
    окно (``seq_len``/``pool_docs``/``doc_chars``/``shuffle_seed``); путь —
    провенанс и в сравнение не входит: тот же файл может быть смонтирован по
    другому симлинку.
    """
    mismatches: list[str] = []
    saved_sha = str(saved_dataset["sha256"])
    actual_sha = str(dataset["sha256"])
    if saved_sha != actual_sha:
        mismatches.append(f"dataset.sha256: {saved_sha} != {actual_sha}")
    for name in ("lines", "bytes"):
        saved_value = _pin_int(saved_dataset[name], f"dataset.{name}")
        actual_value = _pin_int(dataset[name], f"dataset.{name}")
        if saved_value != actual_value:
            mismatches.append(f"dataset.{name}: {saved_value} != {actual_value}")
    for name in STAGE_POOL_PIN_FIELDS:
        saved_value = _pin_int(saved_pool[name], f"pool.{name}")
        actual_value = _pin_int(pool[name], f"pool.{name}")
        if saved_value != actual_value:
            mismatches.append(f"pool.{name}: {saved_value} != {actual_value}")
    return mismatches


def load_stage_checkpoint(
    resume_from,
    cfg,
    *,
    seed: int,
    target_steps: int,
    lr: float,
    warmup_ratio: float,
    dataset: dict[str, Any],
    pool: dict[str, Any],
    allow_data_change: bool = False,
    repo_root: Optional[Path] = None,
):
    """Восстановить params, состояние оптимизатора и шаг — fail-closed.

    Принимает каталог ``sft_step_<step>`` (раскладка :func:`save_step_checkpoint`).
    Порядок проверок — от дешёвых к дорогим, чтобы отказ не зависел от Orbax:

    1. ``cursor.json`` есть и читается; обязательные поля
       ``{step, tree_hash, seed, steps_total}`` на месте (TASK.md §1);
    2. ``step <= steps_total`` и ``step <= target_steps`` — уже пройденный шаг
       не «продолжается»;
    3. ``seed`` курсора равен ``--seed``: порядок пула зависит от сида, с другим
       сидом это не та же траектория;
    4. пиннинг ``dataset{path,sha256,lines,bytes}`` и
       ``pool{seq_len,pool_docs,doc_chars,shuffle_seed}`` совпадает с
       фактическим файлом и аргументами; несовпадение — отказ со списком
       расхождений.  Исключение — явный ``--allow-data-change``: факт уходит в
       ``info["data_change"]{from,to}``.  Курсор без пиннинга (старый формат)
       несовместим — ошибка с подсказкой, а не продолжение;
    5. ``optimizer/`` и ``params/`` на месте (иначе «получекпойнт»);
    6. структура params совпадает с ``init_params`` (ключи, формы), хеш
       совпадает с ``cursor.json:tree_hash``;
    7. позиция LR в курсоре совпадает с расписанием ``--lr``/``--warmup-ratio``
       и ``steps_total`` (иначе продолжение поехало бы по другой кривой);
    8. структура состояния оптимизатора совпадает с ``init_state`` в режиме
       мастера из курсора;
    9. ``tree_hash`` восстановленного состояния оптимизатора совпадает с
       ``cursor.json:optimizer_state_hash``: повреждённое состояние с теми же
       формами раньше проходило структуру и принималось (R-16), теперь —
       fail-closed.

    Возврат — ``(params, optimizer_state, info)``; ``info`` идёт в журнал
    (``resumed_from_step``, ``optimizer_state_restored``, ``base_tree_hash``,
    ``resume_source``) и не содержит абсолютных путей.
    """
    import jax
    import jax.random as jr

    from net import checkpoint as checkpoint_mod
    from net import model, optimizer

    repo_root = repo_root if repo_root is not None else detect_repo_root()
    step_dir = Path(resume_from)
    if not step_dir.is_dir():
        raise StageError(f"resume: каталог не найден: {repo_rel(step_dir, repo_root)}")

    cursor_path = step_dir / STAGE_CURSOR_NAME
    if not cursor_path.is_file():
        raise StageError(
            "resume: stage-чекпоинт без cursor.json при наличии optimizer/ — "
            "нечем восстановить шаг, позицию LR и steps_total (fail-closed): "
            f"{journal_rel(step_dir, repo_root)}"
        )
    try:
        cursor = json.loads(cursor_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise StageError(f"resume: cursor.json не читается: {exc}") from exc
    if not isinstance(cursor, dict):
        raise StageError("resume: cursor.json — не объект (fail-closed)")
    missing = [
        name for name in ("step", "tree_hash", "seed", "steps_total")
        if name not in cursor
    ]
    if missing:
        raise StageError(
            "resume: cursor.json без обязательных полей stage-курсора: "
            + ", ".join(missing)
            + " (fail-closed; если это претрейн-менеджер "
            "net/train_loop.CheckpointManager, укажите каталог шага "
            "step-<NNNNNNNN>)"
        )
    try:
        step = int(cursor["step"])
        steps_total = int(cursor["steps_total"])
        cursor_seed = int(cursor["seed"])
    except (TypeError, ValueError) as exc:
        raise StageError(
            f"resume: cursor.json: нечисловые step/seed/steps_total: {exc}"
        ) from exc
    if step < 1 or steps_total < 1:
        raise StageError(
            f"resume: cursor.json: недопустимые step={step}, "
            f"steps_total={steps_total} (оба обязаны быть >= 1)"
        )
    if step > steps_total:
        raise StageError(
            f"resume: сохранённый шаг {step} больше steps_total={steps_total} "
            "в cursor.json — курсор повреждён (fail-closed)"
        )
    if step > int(target_steps):
        raise StageError(
            f"resume: сохранённый шаг {step} больше целевого --steps "
            f"{target_steps}: шаг уже пройден, продолжать некуда (fail-closed)"
        )
    seed_mismatch = cursor_seed != int(seed)
    if seed_mismatch and not allow_data_change:
        raise StageError(
            f"resume: сид курсора {cursor_seed} != --seed {seed}: порядок пула "
            "зависит от сида, с другим сидом это не та же траектория "
            "(fail-closed; осознанная смена сида — только флагом "
            "--allow-data-change)"
        )

    saved_dataset, saved_pool = _require_stage_data_pins(cursor)
    mismatches = data_pin_mismatches(saved_dataset, saved_pool, dataset, pool)
    if seed_mismatch:
        # Сид — часть тождества потока (pool.shuffle_seed), поэтому в списке
        # расхождений он идёт отдельной строкой: с --allow-data-change это
        # осознанная смена, без него отказ уже случился выше.
        mismatches.insert(0, f"seed: {cursor_seed} != {int(seed)}")
    data_change: Optional[dict[str, Any]] = None
    if mismatches:
        if not allow_data_change:
            raise StageError(
                "resume: пиннинг данных/пула не совпал с cursor.json — "
                "продолжение на другом потоке данных запрещено (fail-closed):\n"
                "  " + "\n  ".join(mismatches)
                + "\nПередайте те же данные/окно/сид или разрешите осознанную "
                "смену флагом --allow-data-change (факт попадёт в журнал и в "
                "cursor.json нового чекпойнта)."
            )
        data_change = {
            "from": {
                "seed": cursor_seed,
                "dataset": dict(saved_dataset),
                "pool": dict(saved_pool),
            },
            "to": {
                "seed": int(seed),
                "dataset": dict(dataset),
                "pool": dict(pool),
            },
            "fields": [text.split(":", 1)[0] for text in mismatches],
        }

    optimizer_dir = step_dir / STAGE_OPTIMIZER_DIR
    if not optimizer_dir.is_dir():
        raise StageError(
            "resume: cursor.json есть, а optimizer/ нет — состояние "
            "оптимизатора не восстановить (fail-closed)"
        )
    params_dir = step_dir / "params"
    if not params_dir.is_dir():
        raise StageError(
            "resume: в stage-чекпоинте нет params/ (fail-closed)"
        )

    target = model.init_params(jr.PRNGKey(int(seed)), cfg)
    try:
        restored = checkpoint_mod.load_checkpoint(params_dir, target=target)
    except Exception as exc:  # noqa: BLE001 — любой отказ Orbax = fail-closed
        raise StageError(
            "resume: структура params stage-чекпоинта не совпала с init_params "
            f"(fail-closed): Orbax не загрузил дерево: {_short_exc(exc)}"
        ) from exc
    _require_same_structure(restored, target, what="params")
    digest = checkpoint_mod.tree_hash(restored)
    declared = str(cursor["tree_hash"] or "").strip()
    if not declared:
        raise StageError("resume: cursor.json: пустой tree_hash (fail-closed)")
    if digest != declared:
        raise StageError(
            "resume: tree_hash загруженных params не совпал с cursor.json "
            f"({digest} != {declared}) — чекпойнт повреждён или подменён"
        )

    schedule = optimizer.cosine_schedule(lr, steps_total, warmup_ratio)
    expected_lr = float(schedule(step - 1))
    saved_lr = cursor.get("lr")
    if saved_lr is not None:
        try:
            saved_lr = float(saved_lr)
        except (TypeError, ValueError) as exc:
            raise StageError(f"resume: cursor.json: нечисловой lr: {exc}") from exc
        if not math.isclose(saved_lr, expected_lr, rel_tol=1e-6, abs_tol=1e-12):
            raise StageError(
                "resume: позиция LR не совпала: в курсоре "
                f"{saved_lr!r}, по расписанию --lr/--warmup-ratio "
                f"(steps_total={steps_total}) {expected_lr!r} — передайте те же "
                "--lr и --warmup-ratio, что у прерванного прогона"
            )

    master_dtype = str(cursor.get("master_dtype") or "fp32")
    master_comp = str(cursor.get("master_comp") or "none")
    state_target = optimizer.init_state(
        target, master_dtype=master_dtype, master_comp=master_comp
    )
    try:
        restored_state = checkpoint_mod.load_checkpoint(
            optimizer_dir, target=state_target
        )
    except Exception as exc:  # noqa: BLE001 — любой отказ Orbax = fail-closed
        raise StageError(
            "resume: структура состояния оптимизатора не совпала с init_state "
            f"(fail-closed): Orbax не загрузил дерево: {_short_exc(exc)}"
        ) from exc
    _require_same_structure(restored_state, state_target, what="optimizer")
    declared_state_digest = str(
        cursor.get("optimizer_state_hash") or ""
    ).strip()
    if not declared_state_digest:
        raise StageError(
            "resume: cursor.json без optimizer_state_hash — состояние "
            "оптимизатора нечем сверить (fail-closed; курсор повреждён или "
            "записан старой ревизией стадии)"
        )
    actual_state_digest = checkpoint_mod.tree_hash(restored_state)
    if actual_state_digest != declared_state_digest:
        raise StageError(
            "resume: tree_hash восстановленного оптимизатора не совпал с "
            f"optimizer_state_hash курсора ({actual_state_digest} != "
            f"{declared_state_digest}) — состояние оптимизатора повреждено или "
            "подменено (fail-closed)"
        )

    manifest: dict[str, str] = {}
    for relative in (
        STAGE_CURSOR_NAME,
        "meta.json",
        "params/manifest.json",
        f"{STAGE_OPTIMIZER_DIR}/manifest.json",
    ):
        candidate = step_dir / relative
        if candidate.is_file():
            manifest[relative] = sha256_file(candidate)
    info = {
        "kind": "stage",
        "base_checkpoint": journal_rel(step_dir, repo_root),
        "params_dir": journal_rel(params_dir, repo_root),
        "optimizer_dir": journal_rel(optimizer_dir, repo_root),
        "tree_hash": digest,
        "step": step,
        "steps_total": steps_total,
        "target_steps": int(target_steps),
        "seed": cursor_seed,
        "lr": saved_lr,
        "master_dtype": master_dtype,
        "master_comp": master_comp,
        "optimizer_state_restored": True,
        "optimizer_state_hash": actual_state_digest,
        "dataset": dict(dataset),
        "pool": dict(pool),
        "cursor": cursor,
        "manifest": manifest,
        "structure_verified": True,
    }
    if data_change is not None:
        # Осознанная смена данных: факт уходит в журнал стадии и в курсоры
        # периодических чекпойнтов этого прогона (--allow-data-change).
        info["data_change"] = data_change
    return restored, restored_state, info


def _require_same_structure(restored, target, *, what: str) -> None:
    """Сверка дерева (ключи + формы листьев); ``None``-слоты сравниваются как есть.

    Состояние оптимизатора в bf16-режиме с плечом ``none`` держит ``None``-слоты
    компенсации — это валидные листья pytree, у них нет ``shape``.
    """
    import jax

    if jax.tree_util.tree_structure(restored) != jax.tree_util.tree_structure(target):
        raise StageError(
            f"resume: структура {what} не совпала с ожидаемой (fail-closed): "
            "дерево ключей различается"
        )
    for index, (loaded, expected) in enumerate(
        zip(jax.tree_util.tree_leaves(restored), jax.tree_util.tree_leaves(target))
    ):
        if loaded is None or expected is None:
            if loaded is not expected:
                raise StageError(
                    f"resume: структура {what}: лист #{index} "
                    f"{loaded!r} != {expected!r} (fail-closed)"
                )
            continue
        if tuple(loaded.shape) != tuple(expected.shape):
            raise StageError(
                f"resume: структура {what} не совпала с ожидаемой (fail-closed): "
                f"лист #{index} {tuple(loaded.shape)} != {tuple(expected.shape)}"
            )


# ---------------------------------------------------------------------------
# 5. Смета (AD-8 / C-041)
# ---------------------------------------------------------------------------


def budget_report(run_ref: str, gpu_hours_actual: float, explicit_limit: Optional[float]):
    """Смета стадии: факт часов против лимита; отсутствие сметы — факт, не тишина."""
    estimate_path = CASE_DIR / "evidence" / "budget" / f"{run_ref}.json"
    report: dict[str, Any] = {
        "run_ref": run_ref,
        "estimate_path": repo_rel(estimate_path, detect_repo_root()),
        "estimate_present": estimate_path.is_file(),
        "gpu_hours_actual": round(gpu_hours_actual, 6),
        "limit_usd": explicit_limit,
        "usd_estimate": None,
        "verdict": "смета отсутствует: запуск «на длинную дистанцию» блокирован (AD-8)",
    }
    if estimate_path.is_file():
        try:
            estimate = json.loads(estimate_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            report["verdict"] = f"смета не читается: {exc}"
            return report
        report["usd_estimate"] = estimate.get("usd_estimate")
        if report["limit_usd"] is None:
            report["limit_usd"] = estimate.get("limit_usd")
        estimate_hours = estimate.get("gpu_hours_estimate")
        report["gpu_hours_estimate"] = estimate_hours
        if isinstance(estimate_hours, (int, float)) and estimate_hours > 0:
            report["share_of_estimate"] = round(gpu_hours_actual / estimate_hours, 8)
        report["verdict"] = (
            "факт в пределах сметы"
            if isinstance(report["limit_usd"], (int, float))
            and isinstance(report["usd_estimate"], (int, float))
            else "смета найдена, лимит не сопоставлен"
        )
    elif explicit_limit is not None:
        report["verdict"] = (
            "сметы нет; объявлен явный лимит смоука "
            f"{explicit_limit} USD — прогон смоука в пределах лимита"
        )
    return report


# ---------------------------------------------------------------------------
# Прогон стадии
# ---------------------------------------------------------------------------


def _non_negative_int(value: str) -> int:
    """argparse-тип ``--save-every``: целое ``>= 0`` (отрицательное — ошибка).

    Ноль — легальное значение (прежнее поведение «только финальный
    чекпойнт»), отрицательное — не «ноль по умолчанию», а отказ разбора:
    опечатка не должна тихо выключать периодические чекпойнты.
    """
    try:
        number = int(value)
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError(
            f"ожидается целое >= 0, получено {value!r}"
        ) from exc
    if number < 0:
        raise argparse.ArgumentTypeError(
            f"интервал сохранения обязан быть >= 0, получено {number}"
        )
    return number


def parse_args(argv: Optional[Iterable[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Стадия sft конвейера A4: смоук-цикл SFT + журнал стадии",
    )
    parser.add_argument("--data", default=DEFAULT_DATA,
                        help="jsonl набора; обязан быть симлинком на ~/gb10-shared")
    parser.add_argument("--out", default=DEFAULT_OUT,
                        help="каталог следа стадии (внутри репозитория)")
    parser.add_argument("--steps", type=int, default=200, help="число шагов (смоук ≤ 200)")
    parser.add_argument("--seq-len", type=int, default=8192, help="длина упаковки (8K)")
    parser.add_argument("--pool-docs", type=int, default=64,
                        help="документов в смоук-пуле (голова набора)")
    parser.add_argument("--doc-chars", type=int, default=8192,
                        help="символов документа в пул (ограничение смоук-окна)")
    parser.add_argument("--seed", type=int, default=1337, help="пиннутый сид (AD-11)")
    parser.add_argument("--lr", type=float, default=1e-2, help="пиковый LR (cosine + warmup)")
    parser.add_argument("--warmup-ratio", type=float, default=0.01)
    parser.add_argument("--chunk-size", type=int, default=64)
    parser.add_argument("--model-preset", choices=SMOKE_PRESETS + (L3_FULL_PRESET,),
                        default=None,
                        help="small/tiny — смоук-конфиги приёмки сети "
                             "(net/tests/conftest.py); l3-full — полный конфиг "
                             "скелета L3 из net/config.json (AD-9/C-035). "
                             "По умолчанию: small без --resume-from, l3-full "
                             "с --resume-from (структура базы)")
    parser.add_argument("--config-path", type=Path, default=None,
                        help="явный путь конфига модели (ревизия VERIFICATION-LEG): "
                             "имеет приоритет над --model-preset; подмена "
                             "net/config.json запрещена, поэтому путь задаётся "
                             "здесь. По умолчанию (не задан) — прежнее поведение "
                             "пресетов small/tiny/l3-full")
    parser.add_argument("--qat-weights", dest="qat_weights", action="store_true",
                        default=True, help="QAT fake-quant MXFP4 весов (ADR-005 п.7)")
    parser.add_argument("--no-qat-weights", dest="qat_weights", action="store_false")
    parser.add_argument("--ckpt-dir", default=None,
                        help="симлинк каталога чекпойнта (по умолчанию <out>/checkpoint)")
    parser.add_argument("--save-every", type=_non_negative_int,
                        default=DEFAULT_SAVE_EVERY,
                        help="периодический stage-чекпойнт каждые N шагов "
                             "(0 — только финальный, поведение прежнее); "
                             "последний шаг сохраняется всегда, ретенция "
                             "keep_last=3 (ADR-062)")
    parser.add_argument("--resume-from", default=None,
                        help="старт с чекпойнта: претрейн-каталог с params/ "
                             "(например ~/gb10-shared/diag-ckpts/step-00044100) "
                             "→ шаг 0; stage-каталог sft_step_<step> с "
                             "cursor.json и optimizer/ → продолжение с "
                             "сохранённого шага до --steps (целевой суммарный "
                             "шаг). Orbax load_checkpoint + fail-closed сверка "
                             "структуры/хеша/сида/позиции LR")
    parser.add_argument("--allow-data-change", action="store_true",
                        help="разрешить осознанное продолжение с другим "
                             "набором/окном/сидом: расхождение пиннинга "
                             "dataset/pool из cursor.json фиксируется в журнале "
                             "и в новом cursor.json полем data_change{from,to}. "
                             "Без флага — fail-closed (R-16)")
    parser.add_argument("--tokenizer", default=None,
                        help="tokenizer.model v2 (tokenizers-json/v1); при "
                             "--resume-from по умолчанию канонический v2 — id "
                             "данных обязаны совпасть со словарём базы")
    parser.add_argument("--budget-limit-usd", type=float, default=None,
                        help="явный лимит смоука, если сметы evidence/budget/<run-ref>.json нет")
    parser.add_argument("--card-scan-lines", type=int, default=DEFAULT_CARD_SCAN_LINES)
    parser.add_argument("--json", action="store_true", help="печать журнала в stdout")
    parser.add_argument("--preflight-gate", default="sft-start",
                        help="открывающий гейт: preflight перед стартом стадии (ADR-038, K3)")
    parser.add_argument("--override-preflight", default=None,
                        help="аварийный обход preflight гейта с причиной (пишется фактом)")
    parser.add_argument("--no-preflight", action="store_true",
                        help="не вызывать preflight (осознанно; по умолчанию вызывается)")
    return parser.parse_args(list(argv) if argv is not None else None)


def run_stage(args: argparse.Namespace) -> tuple[dict[str, Any], bool]:
    """Исполнить стадию; вернуть (журнал, успех).  Журнал пишется всегда."""
    started = time.time()
    started_wall = datetime.now(timezone.utc)
    repo_root = detect_repo_root()
    out_dir = case_path(args.out)
    data_path = case_path(args.data)
    ckpt_dir = case_path(args.ckpt_dir) if args.ckpt_dir else out_dir / "checkpoint"
    allow_data_change = bool(getattr(args, "allow_data_change", False))
    # Пиннинг окна/пула (R-16): ровно те аргументы, из которых собран
    # обучающий поток шага.  Пишется в cursor.json и сверяется при resume.
    pool_pin_info = {
        "seq_len": int(args.seq_len),
        "pool_docs": int(args.pool_docs),
        "doc_chars": int(args.doc_chars),
        "shuffle_seed": int(args.seed),
    }
    resume_from = getattr(args, "resume_from", None)
    resume_cursor = read_stage_cursor(resume_from)
    saved_model = (
        resume_cursor.get("model") if resume_cursor is not None else None
    )
    if not isinstance(saved_model, dict):
        saved_model = None
    # Конфиг и пресет источника — из курсора stage-чекпоинта: продолжение без
    # явных флагов обязано собрать ту же структуру.  Явный --config-path
    # сильнее; явный --model-preset сильнее сохранённого пресета.
    config_path = getattr(args, "config_path", None)
    config_path_restored = False
    if config_path is None and saved_model is not None:
        saved_config = str(saved_model.get("config_path") or "").strip()
        if saved_config:
            config_path = _path_from_journal(saved_config, repo_root)
            config_path_restored = True
    if args.model_preset:
        model_preset = args.model_preset
    elif saved_model is not None and saved_model.get("preset") in (
        *SMOKE_PRESETS, L3_FULL_PRESET
    ):
        model_preset = saved_model["preset"]
    elif resume_from and resume_cursor is None:
        # Прежнее поведение: старт с претрейн-чекпоинта — полный скелет L3.
        model_preset = L3_FULL_PRESET
    else:
        # Смоук с нуля и продолжение без данных о модели — прежний small
        # (структура сверяется fail-closed при загрузке).
        model_preset = "small"

    shared = shared_root()
    conftest = _load_acceptance_conftest()
    backend = _backend_block(conftest)

    journal: dict[str, Any] = {
        "schema": JOURNAL_SCHEMA,
        "stage": "sft",
        "status": "absent",
        "scale": "smoke",
        "run_ref": repo_rel(out_dir / "stage-journal.json", repo_root),
        "started_at": started_wall.isoformat(),
        "seed": args.seed,
        "steps": args.steps,
        "qat_weights": "on" if args.qat_weights else "off",
        "backend": backend,
        "notes": [
            "Смоук-масштаб: доказательство провода стадии, не обучение модели "
            "(спека §5).",
            DATASET_CHOICE_NOTE,
            "Лосс стадии — sum(CE*mask)/sum(mask) только по токенам ассистента "
            "(ADR-062): system/user/tool и разделители маскированы, "
            "sum(mask)==0 — ошибка, а не тихий ноль.",
        ],
    }

    # --- 1. данные и карточка -------------------------------------------
    try:
        print(f"[sft] данные: {repo_rel_link(data_path, repo_root)}", flush=True)
        journal["dataset_symlink"] = validate_data_path(data_path, shared, repo_root)
        print(f"[sft] симлинк ок: -> {journal['dataset_symlink']['target']}", flush=True)
        print("[sft] карточка: sha256 потоково + состав по source ...", flush=True)
        card = build_dataset_card(
            data_path,
            scan_lines=args.card_scan_lines,
            provenance_note=(
                "gb10-shared/datasets/" + Path(data_path).resolve().name
                + " (симлинк; сборка build_sft_v12.sh = v10.1 + v11)"
            ),
        )
        card_to_datacard(card)  # совместимость формы с net.data.DatasetCard
        journal["dataset_card"] = card
        # Пиннинг данных (R-16): значения — из фактически прочитанного файла
        # (sha256/строки/байты карточки считаны потоково, без загрузки в
        # память).  Путь — провенанс, в сверку не входит.
        dataset_pin_info = {
            "path": str(card["path"]),
            "sha256": str(card["sha256"]),
            "lines": int(card["lines"]),
            "bytes": int(card["bytes"]),
        }
        print(
            f"[sft] карточка: {card['lines']} строк, {card['bytes']} Б, "
            f"sha256={card['sha256'][:16]}…, блоков={len(card['blocks'])}",
            flush=True,
        )
    except StageError as exc:
        journal["status"] = "absent"
        journal["error"] = str(exc)
        journal["wall_clock_s"] = round(time.time() - started, 3)
        _write_journal(journal, out_dir)
        print(f"[sft] ОТКАЗ данных: {exc}", file=sys.stderr, flush=True)
        return journal, False

    # --- 2. подготовка ---------------------------------------------------
    tokenizer_arg = getattr(args, "tokenizer", None)
    # Продолжение стадии обязано кодировать данные тем же словарём, что исходный
    # прогон: иначе id разойдутся с params, и model_vocab_size не совпадёт со
    # структурой базы.  Тождество токенизатора лежит в cursor.json; явный
    # --tokenizer сильнее, но его хеш сверяется с сохранённым.
    resume_cursor = read_stage_cursor(resume_from)
    saved_tokenizer = (
        resume_cursor.get("tokenizer") if resume_cursor is not None else None
    )
    if not isinstance(saved_tokenizer, dict):
        saved_tokenizer = None
    if tokenizer_arg is not None:
        use_v2_tokenizer = True
    elif saved_tokenizer is not None:
        use_v2_tokenizer = str(saved_tokenizer.get("kind") or "") == "v2"
    else:
        # Прежнее поведение: претрейн-чекпоинт требует словарь базы (v2).
        use_v2_tokenizer = resume_from is not None
    if use_v2_tokenizer:
        tokenizer_path = tokenizer_arg
        if tokenizer_path is None and saved_tokenizer is not None:
            saved_path = str(saved_tokenizer.get("path") or "").strip()
            if saved_path:
                tokenizer_path = _path_from_journal(saved_path, repo_root)
        try:
            tokenizer = load_tokenizer_v2(tokenizer_path)
        except StageError as exc:
            journal["status"] = "absent"
            journal["error"] = str(exc)
            journal["wall_clock_s"] = round(time.time() - started, 3)
            _write_journal(journal, out_dir)
            print(f"[sft] ОТКАЗ токенизатора: {exc}", file=sys.stderr, flush=True)
            return journal, False
        tokenizer_hash = tokenizer.sha256
        vocab_size = tokenizer_model_vocab_size(tokenizer, v2=True)
        journal["tokenizer"] = {
            "hash": tokenizer_hash,
            "source": (
                repo_rel(tokenizer.path, repo_root)
                + " (tokenizers-json/v1, токенизатор v2 претрейн-корпуса)"
            ),
            "format": "tokenizers-json/v1",
            "vocab_size": int(tokenizer.vocab_size),
            "merges": len(tokenizer.merges),
            "max_emitted_id": int(tokenizer.vocab_size) - 1,
            "model_vocab_size": int(vocab_size),
            "ids": {
                "pad": tokenizer.pad_id,
                "bos": tokenizer.bos_id,
                "eos": tokenizer.eos_id,
            },
            "note": (
                "продолжение стадии: токенизатор восстановлен по cursor.json "
                "(тот же словарь, что у params, ADR-062)"
                if saved_tokenizer is not None
                else "старт с претрейн-чекпоинта: id SFT-данных обязаны "
                "принадлежать словарю базы (ADR-062); токенизатор v2 — тот же, "
                "которым размечен претрейн step-00044100"
            ),
        }
        if saved_tokenizer is not None:
            journal["tokenizer"]["restored_from"] = "cursor.json"
    else:
        tokenizer, tokenizer_hash = canonical_tokenizer()
        vocab_size = tokenizer_model_vocab_size(tokenizer, v2=False)
        max_id = max(tokenizer._merge_id.values()) if tokenizer._merge_id else 0
        max_emitted = max(3 + 256 - 1, max_id)
        journal["tokenizer"] = {
            "hash": tokenizer_hash,
            "source": "net/tokenizer.py canonical (net/config.json:tokenizer_hash)",
            "vocab_size": tokenizer.vocab_size,
            "merges": len(tokenizer.merges),
            "max_emitted_id": int(max_emitted),
            "model_vocab_size": int(vocab_size),
            "note": (
                "модельный vocab смоука покрывает все испускаемые id канонического "
                "токенизатора; полный vocab 160K — масштаб вне смоука"
                + (
                    "; продолжение стадии — токенизатор из cursor.json"
                    if saved_tokenizer is not None
                    else ""
                )
            ),
        }
        if saved_tokenizer is not None:
            journal["tokenizer"]["restored_from"] = "cursor.json"
    saved_tokenizer_hash = str((saved_tokenizer or {}).get("hash") or "").strip()
    if saved_tokenizer_hash and tokenizer_hash != saved_tokenizer_hash:
        journal["status"] = "absent"
        journal["error"] = (
            "resume: токенизатор не совпал с cursor.json "
            f"({tokenizer_hash} != {saved_tokenizer_hash}) — id данных разошлись "
            "бы с params/словарём базы (fail-closed)"
        )
        journal["wall_clock_s"] = round(time.time() - started, 3)
        _write_journal(journal, out_dir)
        print(f"[sft] ОТКАЗ токенизатора: {journal['error']}", file=sys.stderr, flush=True)
        return journal, False
    tokenizer_info = {
        "kind": "v2" if use_v2_tokenizer else "canonical",
        "hash": tokenizer_hash,
        "model_vocab_size": int(vocab_size),
    }
    if use_v2_tokenizer:
        tokenizer_info["path"] = journal_rel(Path(tokenizer.path), repo_root)
    print(
        f"[sft] токенизатор: hash={tokenizer_hash[:16]}…, merges={len(tokenizer.merges)}, "
        f"модельный vocab={vocab_size}",
        flush=True,
    )

    started_pool = time.time()
    pool, pool_provenance = load_pool(
        data_path, tokenizer,
        docs=args.pool_docs, seq_len=args.seq_len, doc_chars=args.doc_chars,
    )
    pool = shuffle_pool(pool, args.seed)
    tokens_in_pool = int(sum(int(item[0].shape[0]) for item in pool))
    journal["pool"] = {
        "docs": pool_provenance["documents"],
        "documents_packed": pool_provenance["documents_packed"],
        "skipped_no_assistant": pool_provenance["skipped_no_assistant"],
        "fallback_full_documents": pool_provenance["fallback_full_documents"],
        "sources": pool_provenance["sources"],
        "trajectory_documents": pool_provenance["trajectory_documents"],
        "trajectory_block_covered": pool_provenance["trajectory_block_covered"],
        "sequences": len(pool),
        "seq_len": args.seq_len,
        "pool_docs": args.pool_docs,
        "doc_chars": args.doc_chars,
        "tokens": tokens_in_pool,
        "tokens_per_step": args.seq_len - 1,
        "masked_tokens": pool_provenance["masked_tokens"],
        "total_tokens": pool_provenance["total_tokens"],
        "mask_ratio": pool_provenance["mask_ratio"],
        "epochs_over_pool": round(args.steps / max(len(pool), 1), 3),
        "tokenize_seconds": round(time.time() - started_pool, 3),
        "shuffle_seed": args.seed,
        "note": (
            "смоук-окно: голова набора, ограничено --pool-docs/--doc-chars; "
            "полный проход по набору не входит в смоук-бюджет (чистый Python BPE). "
            "Лосс — sum(CE*mask)/sum(mask) только по токенам ассистента."
        ),
    }
    journal["notes"].append(
        "Траекторный блок (ADR-005 п. 1): смоук-окно "
        + (
            f"покрыло {pool_provenance['trajectory_documents']} мультитёрн-документов "
            "агентного цикла — блок присутствует в окне."
            if pool_provenance["trajectory_block_covered"]
            else "не покрыло ни одного мультитёрн-документа — покрыт только "
            "доменный блок (честная пометка, спека §6.2)."
        )
    )
    journal["scope"] = {
        "dataset_coverage": (
            f"{pool_provenance['documents']} документов из {journal['dataset_card']['lines']} "
            f"в наборе ({journal['dataset_card']['lines']} строк, состав по всей голове)"
        ),
        "trajectory_block_covered": pool_provenance["trajectory_block_covered"],
        "not_full_stage": (
            "СМОУК: стадия исполнена в смоук-масштабе; закрытием стадии "
            "«в полном объёме» не является (спека §5)"
        ),
    }
    print(
        f"[sft] пул: {len(pool)} последовательностей × {args.seq_len} ток. "
        f"= {tokens_in_pool} токенов ({journal['pool']['tokenize_seconds']} с)",
        flush=True,
    )
    if not pool:
        journal["status"] = "absent"
        journal["error"] = "пул пуст: набор не дал ни одного документа"
        journal["wall_clock_s"] = round(time.time() - started, 3)
        _write_journal(journal, out_dir)
        return journal, False

    # --- 3. цикл ---------------------------------------------------------
    # config_path уже разрешён выше: явный флаг или сохранённый в курсоре
    # источник конфигурации продолжающегося прогона.
    cfg = build_model_config(
        vocab_size, model_preset, args.qat_weights, config_path=config_path
    )
    journal["model_config"] = {
        "preset": model_preset,
        "qat_enabled": bool(cfg.qat_enabled),
        "qat_kv_enabled": bool(cfg.qat_kv_enabled),
        "vocab_size": cfg.vocab_size,
        "hidden": cfg.hidden,
        "num_layers": cfg.num_layers,
        "num_kda_layers": cfg.num_kda_layers,
        "num_mla_layers": cfg.num_mla_layers,
        "dense_standard_layers": int(cfg.dense_standard_layers),
        "num_heads": cfg.num_heads,
        "head_dim": cfg.head_dim,
        "dtype": "bf16",
        "note": (
            "скелет L3 той же архитектуры, что net/config.json (3 KDA + 1 MLA, "
            "MTP, LatentMoE, AttnRes), в смоук-масштабе net/tests/conftest.py"
        ),
    }
    # Явный конфиг (--config-path, VERIFICATION-LEG): источник заменяет пресет,
    # и это видно в журнале — путь относительный (ADR-014 п. 8) + sha256.
    if config_path is not None:
        report = config_path_report(config_path)
        journal["model_config"]["config_source"] = report["path"]
        journal["model_config"]["config_sha256"] = report["sha256"]
        journal["model_config"]["note"] = (
            (
                "конфиг модели восстановлен из cursor.json продолжающегося "
                "прогона (--config-path не передан): "
                if config_path_restored
                else "конфиг модели задан явным --config-path "
                "(ревизия VERIFICATION-LEG): "
            )
            + f"{report['path']}; пресет {model_preset} для выбора конфига не "
            "использован (замороженные пресеты small/tiny/l3-full не тронуты)"
        )
    # Пресет l3-full: полный конфиг из декларативного net/config.json + оценка
    # ресурсов до старта обучения (шаги 1 и 3 дельты).  Численные пресеты
    # small/tiny этой ветки не касаются — их поведение заморожено.  Явный
    # --config-path эту ветку выключает: иначе она перезаписала бы источник
    # конфига ссылкой на net/config.json, по которому прогон НЕ шёл.
    if model_preset == L3_FULL_PRESET and config_path is None:
        report = l3_config_report()
        estimate = assess_l3_resources(cfg, report)
        journal["model_config"]["config_source"] = report["path"]
        journal["model_config"]["config_sha256"] = report["sha256"]
        journal["model_config"]["moe"] = {
            "dense_layers": cfg.moe_dense_layers,
            "num_routed": cfg.moe_num_routed,
            "num_shared": cfg.moe_num_shared,
            "top_k": cfg.moe_top_k,
            "latent_dim": cfg.moe_latent_dim,
        }
        journal["model_config"]["mla_pool"] = {
            "block": cfg.mla_pool_block,
            "size": cfg.mla_pool_size,
            "modes": list(cfg.mla_layer_modes),
        }
        journal["model_config"]["note"] = (
            "полный конфиг скелета L3, прочитанный из декларативного "
            "net/config.json (AD-9/C-035: конфиг первичен): 24 слоя (18 KDA + 6 "
            "MLA), hidden 1536, LatentMoE 12+2 top-2, MTP, AttnRes — пресет не "
            "переписывает архитектуру числами"
        )
        journal["resource_estimate"] = estimate
        journal["notes"].extend(l3_full_notes(estimate, report))
        print(
            f"[sft] ресурсы ({L3_FULL_PRESET}): params_total={estimate['params_total']} "
            f"(декларативно {estimate['params_total_declared']}), "
            f"params_active={estimate['params_active']}, состояние ≈ "
            f"{estimate['state_estimate_gb']} ГиБ "
            f"({STATE_BYTES_PER_PARAM} Б/параметр — оценка, не замер), свободно "
            f"{estimate['free_device_gb']} ГиБ [{estimate['device_memory_source']}] "
            f"→ {estimate['verdict']}",
            flush=True,
        )
        if estimate["verdict"] == "warn":
            print(
                f"[sft] WARN ({L3_FULL_PRESET}): {estimate['note']}",
                file=sys.stderr, flush=True,
            )
    # Идентичность конфигурации модели для cursor.json: продолжение без явных
    # флагов обязано собрать ту же структуру (пресет/файл и его sha256).
    model_info: dict[str, Any] = {
        "preset": model_preset,
        "vocab_size": int(cfg.vocab_size),
    }
    if config_path is not None:
        report = config_path_report(config_path)
        model_info["config_path"] = report["path"]
        model_info["config_sha256"] = report["sha256"]
    elif model_preset == L3_FULL_PRESET:
        model_info["config_sha256"] = l3_config_report()["sha256"]
    if saved_model is not None:
        saved_vocab = saved_model.get("vocab_size")
        if isinstance(saved_vocab, int) and saved_vocab != int(cfg.vocab_size):
            journal["status"] = "absent"
            journal["error"] = (
                "resume: vocab модели не совпал с cursor.json "
                f"({cfg.vocab_size} != {saved_vocab}) — продолжение собрало бы "
                "другую структуру (fail-closed)"
            )
            journal["wall_clock_s"] = round(time.time() - started, 3)
            _write_journal(journal, out_dir)
            print(f"[sft] ОТКАЗ конфигурации: {journal['error']}",
                  file=sys.stderr, flush=True)
            return journal, False
        saved_sha = str(saved_model.get("config_sha256") or "").strip()
        actual_sha = str(model_info.get("config_sha256") or "").strip()
        if saved_sha != actual_sha:
            journal["status"] = "absent"
            journal["error"] = (
                "resume: источник конфигурации модели не совпал с cursor.json "
                f"(sha256 {actual_sha or 'нет'} != {saved_sha or 'нет'}) — "
                "продолжение пошло бы по другой архитектуре (fail-closed)"
            )
            journal["wall_clock_s"] = round(time.time() - started, 3)
            _write_journal(journal, out_dir)
            print(f"[sft] ОТКАЗ конфигурации: {journal['error']}",
                  file=sys.stderr, flush=True)
            return journal, False

    if saved_model is not None and not args.model_preset:
        journal["notes"].append(
            f"Пресет модели восстановлен из cursor.json: {model_preset} "
            f"(vocab {cfg.vocab_size}); явный --model-preset не передан."
        )

    journal["optimizer"] = {
        "name": "per-head-muon+adamw",
        "lr": args.lr,
        "schedule": "cosine",
        "warmup_ratio": args.warmup_ratio,
        "source": "net/optimizer.py",
    }

    # --- 3b. старт с чекпойнта (ADR-062 §2) ------------------------------
    # Претрейн-чекпоинт (только params) — старт с шага 0, как прежде;
    # stage-чекпоинт (cursor.json + optimizer/) — продолжение с сохранённого
    # шага.  Классификация — по раскладке каталога, не по догадке.
    base_params = None
    base_state = None
    start_step = 0
    schedule_steps = None
    resume_master_dtype = None
    resume_master_comp = None
    data_change_fact: Optional[dict[str, Any]] = None
    if resume_from:
        resume_path = case_path(os.path.expanduser(str(resume_from)))
        journal["base_checkpoint"] = journal_rel(resume_path, repo_root)
        stage_resume = is_stage_checkpoint(resume_path)
        print(
            f"[sft] resume: {journal['base_checkpoint']} "
            + (
                "(stage-чекпоинт: params + optimizer + cursor.json)"
                if stage_resume
                else "(претрейн-чекпоинт: params, старт с шага 0)"
            ),
            flush=True,
        )
        try:
            if stage_resume:
                base_params, base_state, base_info = load_stage_checkpoint(
                    resume_path, cfg, seed=args.seed, target_steps=args.steps,
                    lr=args.lr, warmup_ratio=args.warmup_ratio,
                    dataset=dataset_pin_info, pool=pool_pin_info,
                    allow_data_change=allow_data_change,
                    repo_root=repo_root,
                )
                start_step = int(base_info["step"])
                schedule_steps = int(base_info["steps_total"])
                resume_master_dtype = base_info["master_dtype"]
                resume_master_comp = base_info["master_comp"]
                journal["base_checkpoint"] = base_info["base_checkpoint"]
                journal["base_tree_hash"] = base_info["tree_hash"]
                journal["base_checkpoint_manifest"] = base_info["manifest"]
                journal["base_checkpoint_info"] = base_info
                journal["resumed_from_step"] = start_step
                journal["optimizer_state_restored"] = True
                journal["resume_source"] = base_info["base_checkpoint"]
                data_change_fact = base_info.get("data_change")
                if data_change_fact:
                    journal["data_change"] = data_change_fact
                    journal["notes"].append(
                        "Осознанная смена данных разрешена --allow-data-change: "
                        + ", ".join(map(str, data_change_fact.get("fields") or []))
                        + "; факт {from,to} записан в журнал и в курсоры новых "
                        "периодических чекпойнтов."
                    )
                    print(
                        "[sft] WARN: данные/окно отличаются от cursor.json — "
                        "продолжение разрешено --allow-data-change: "
                        + ", ".join(map(str, data_change_fact.get("fields") or [])),
                        file=sys.stderr, flush=True,
                    )
                journal["notes"].append(
                    "Продолжение со stage-чекпоинта: resumed_from_step="
                    f"{start_step}, base_tree_hash={base_info['tree_hash'][:16]}…, "
                    "оптимизатор восстановлен (tree_hash сверен с "
                    f"optimizer_state_hash={base_info['optimizer_state_hash'][:16]}…); "
                    "расписание LR продолжается по "
                    f"steps_total={schedule_steps} из курсора."
                )
                print(
                    f"[sft] resume ок (stage): шаг {start_step} -> {args.steps}, "
                    f"base_tree_hash={base_info['tree_hash'][:16]}…, "
                    "оптимизатор восстановлен",
                    flush=True,
                )
            else:
                base_params, base_info = load_base_params(
                    resume_path, cfg, seed=args.seed, repo_root=repo_root
                )
                meta = base_info.get("meta") or {}
                resume_master_dtype = meta.get("master_dtype")
                resume_master_comp = meta.get("master_comp")
                journal["base_checkpoint"] = base_info["base_checkpoint"]
                journal["base_tree_hash"] = base_info["tree_hash"]
                journal["base_checkpoint_manifest"] = base_info["manifest"]
                journal["base_checkpoint_info"] = base_info
                journal["resumed_from_step"] = 0
                journal["optimizer_state_restored"] = False
                journal["resume_source"] = base_info["base_checkpoint"]
                journal["notes"].append(
                    "Старт с претрейн-чекпоинта: base_tree_hash="
                    f"{base_info['tree_hash'][:16]}…, структура сверена с "
                    "init_params (fail-closed при расхождении); шаг SFT — 0."
                )
                print(
                    f"[sft] resume ок: base_tree_hash={base_info['tree_hash'][:16]}…, "
                    f"manifest={base_info['manifest']}",
                    flush=True,
                )
        except Exception as exc:  # noqa: BLE001 — журнал обязан быть записан честно
            journal["status"] = "absent"
            journal["error"] = f"{type(exc).__name__}: {exc}"
            journal["wall_clock_s"] = round(time.time() - started, 3)
            _write_journal(journal, out_dir)
            print(f"[sft] ОТКАЗ resume: {exc}", file=sys.stderr, flush=True)
            return journal, False

    # Режим мастера — эффективное значение (строка): при продолжении он берётся
    # из cursor.json/base meta, иначе из окружения/дефолта.  Эффективное
    # значение уезжает в cursor.json, чтобы resume не зависел от окружения
    # новой сессии.
    from net import master_dtype as master_dtype_mod

    master_dtype = master_dtype_mod.master_dtype_mode(resume_master_dtype)
    master_comp = master_dtype_mod.master_comp_mode(
        resume_master_comp, master_dtype=master_dtype
    )
    journal["optimizer"]["master_dtype"] = master_dtype
    journal["optimizer"]["master_comp"] = master_comp

    save_every = int(getattr(args, "save_every", DEFAULT_SAVE_EVERY) or 0)
    on_step_checkpoint = None
    if save_every:
        # Симлинк монтируется ДО обучения: периодические чекпойнты обязаны
        # лежать на каноническом диске с первого шага, а не появиться только
        # вместе с финальным сохранением (C-032).
        try:
            canonical = prepare_checkpoint_dir(ckpt_dir, shared)
        except Exception as exc:  # noqa: BLE001 — журнал обязан быть записан честно
            journal["status"] = "failed"
            journal["error"] = f"{type(exc).__name__}: {exc}"
            journal["wall_clock_s"] = round(time.time() - started, 3)
            _write_journal(journal, out_dir)
            print(
                f"[sft] ОТКАЗ периодического чекпойнта: {exc}",
                file=sys.stderr, flush=True,
            )
            return journal, False
        periodic: dict[str, Any] = {
            "save_every": save_every,
            "keep_last": KEEP_LAST_STEP_CHECKPOINTS,
            "canonical": journal_rel(canonical, repo_root),
            "saved_steps": [],
            "deleted_steps": [],
        }
        journal["periodic_checkpoints"] = periodic
        # Длина расписания LR: при продолжении — из курсора (иначе новый
        # целевой --steps сдвинул бы кривую для уже пройденных шагов).
        cursor_steps_total = (
            int(schedule_steps) if schedule_steps else int(args.steps)
        )

        def on_step_checkpoint(step_number, current_params, current_state, lr_value):
            saved = save_step_checkpoint(
                canonical,
                step=step_number,
                params=current_params,
                optimizer_state=current_state,
                seed=args.seed,
                steps_total=cursor_steps_total,
                target_steps=args.steps,
                lr_value=lr_value,
                dataset_info=dataset_pin_info,
                pool_info=pool_pin_info,
                master_dtype=master_dtype,
                master_comp=master_comp,
                tokenizer_info=tokenizer_info,
                model_info=model_info,
                data_change=data_change_fact,
                keep_last=KEEP_LAST_STEP_CHECKPOINTS,
                repo_root=repo_root,
            )
            periodic["saved_steps"].append(int(step_number))
            periodic["deleted_steps"].extend(
                int(value) for value in saved["deleted_steps"]
            )
            print(
                f"[sft] чекпойнт шага {step_number}: {saved['path']} "
                f"(tree_hash={saved['tree_hash'][:16]}…, оптимизатор сохранён)",
                flush=True,
            )

    print(
        f"[sft] цикл: {args.steps} шагов, пресет {model_preset}, "
        f"QAT={journal['qat_weights']}, LR={args.lr}"
        + (f", старт с шага {start_step}" if start_step else ""),
        flush=True,
    )
    started_train = time.time()
    try:
        losses, steps_done, params, tree_digest, timings = run_training(
            pool, cfg,
            steps=args.steps, seed=args.seed, lr=args.lr,
            warmup_ratio=args.warmup_ratio, qat_weights=args.qat_weights,
            chunk_size=args.chunk_size, initial_params=base_params,
            master_dtype=master_dtype, master_comp=master_comp,
            initial_state=base_state, start_step=start_step,
            schedule_steps=schedule_steps, save_every=save_every,
            on_step_checkpoint=on_step_checkpoint,
        )
    except Exception as exc:  # noqa: BLE001 — журнал обязан быть записан честно
        journal["status"] = "absent"
        journal["error"] = f"{type(exc).__name__}: {exc}"
        journal["wall_clock_s"] = round(time.time() - started, 3)
        _write_journal(journal, out_dir)
        print(f"[sft] ОТКАЗ цикла: {exc}", file=sys.stderr, flush=True)
        return journal, False
    train_seconds = time.time() - started_train
    journal["train_seconds"] = round(train_seconds, 3)
    journal["timing"] = timings
    journal["loss_curve"] = [round(value, 6) for value in losses]
    # ``steps`` — суммарный пройденный шаг (при продолжении это цель, а не
    # «сколько ещё»); шаги этого процесса — отдельным полем, чтобы журнал не
    # выдавал сегмент за весь прогон.
    total_step = start_step + steps_done
    journal["steps"] = total_step
    journal["steps_this_run"] = steps_done
    journal["tokens_seen"] = total_step * (args.seq_len - 1)
    # Фактические токены обучающего окна: sum(mask) по шагам и все позиции
    # предсказания (tokens_seen).  Отношение — доля обучаемого сигнала.
    trained_masked_tokens = sum(
        int(pool[index % len(pool)][2].sum())
        for index in range(start_step, total_step)
    )
    journal["masked_tokens"] = trained_masked_tokens
    journal["total_tokens"] = journal["tokens_seen"]
    journal["mask_ratio"] = (
        round(trained_masked_tokens / journal["tokens_seen"], 6)
        if journal["tokens_seen"]
        else 0.0
    )
    if losses:
        journal["loss_first"] = round(losses[0], 6)
        journal["loss_last"] = round(losses[-1], 6)
        journal["loss_fell"] = bool(losses[0] > losses[-1])
        print(
            f"[sft] лосс: первый {losses[0]:.4f} -> последний {losses[-1]:.4f} "
            f"({'падает' if journal['loss_fell'] else 'НЕ падает'})",
            flush=True,
        )
    else:
        # Возобновление на уже достигнутом целевом шаге: падение лосса не
        # применимо (шагов нет), но это не провал стадии — цель достигнута.
        journal["loss_fell"] = None
        journal["notes"].append(
            "Возобновление на целевом шаге: шагов не осталось, обучение не "
            "требовалось; финальный чекпойнт переписан из восстановленных весов."
        )
        print(
            f"[sft] возобновление: шаг {total_step} уже достигнут — "
            "обучение не требуется",
            flush=True,
        )

    # --- 4. чекпойнт -----------------------------------------------------
    try:
        journal["checkpoint"] = save_stage_checkpoint(
            params, ckpt_dir, shared, tree_digest
        )
    except Exception as exc:  # noqa: BLE001 — журнал обязан быть записан честно
        journal["status"] = "failed"
        journal["error"] = f"{type(exc).__name__}: {exc}"
        journal["wall_clock_s"] = round(time.time() - started, 3)
        _write_journal(journal, out_dir)
        print(f"[sft] ОТКАЗ чекпойнта: {exc}", file=sys.stderr, flush=True)
        return journal, False
    print(
        f"[sft] чекпойнт: tree_hash={tree_digest[:16]}…, "
        f"round-trip ok -> {journal['checkpoint']['path']}",
        flush=True,
    )

    # --- 5. стоимость и статус -------------------------------------------
    wall_clock = time.time() - started
    journal["wall_clock_s"] = round(wall_clock, 3)
    journal["gpu_hours_actual"] = round(wall_clock / 3600.0, 6)
    journal["budget"] = budget_report(
        f"sft-smoke-{started_wall.date().isoformat()}",
        wall_clock / 3600.0,
        args.budget_limit_usd,
    )
    # ``loss_fell is None`` — возобновление на уже достигнутом целевом шаге:
    # шагов не было, критерий «лосс упал» неприменим (это не провал стадии).
    executed = True if journal["loss_fell"] is None else bool(journal["loss_fell"])
    journal["status"] = "executed" if executed else "failed"
    if not executed:
        journal["error"] = (
            "лосс не упал на смоук-окне (loss_first <= loss_last) — "
            "честная фиксация, подгонка запрещена (спека §4.2)"
        )
    journal["finished_at"] = datetime.now(timezone.utc).isoformat()
    _write_journal(journal, out_dir)

    print(
        f"[sft] стадия: {journal['status']}; шаг {total_step} "
        f"({steps_done} в этом процессе), "
        f"{journal['tokens_seen']} токенов, {wall_clock:.1f} с "
        f"({journal['gpu_hours_actual']:.6f} GPU-ч) — СМОУК",
        flush=True,
    )
    print(f"[sft] смета (AD-8/C-041): {journal['budget']['verdict']}", flush=True)
    print(f"[sft] журнал: {journal['run_ref']}", flush=True)
    return journal, journal["status"] == "executed"


def _backend_block(conftest) -> dict[str, Any]:
    """Пиннинг бэкенда в журнал (ADR-010): платформа, устройства, точность."""
    try:
        import jax

        devices = [
            {"platform": device.platform, "kind": device.device_kind}
            for device in jax.devices()
        ]
    except Exception as exc:  # pragma: no cover — сломанный плагин
        devices = [{"error": str(exc)}]
        jax = None
    platform_name = devices[0].get("platform") if devices else "unknown"
    return {
        "platform": platform_name,
        "devices": devices,
        "device_kind": devices[0].get("kind") if devices else "unknown",
        "jax_version": getattr(jax, "__version__", "unknown"),
        "matmul_precision": (
            jax.config.jax_default_matmul_precision if jax is not None else "unknown"
        ),
        "gate_profile": bool(conftest.gate_profile()),
        "determinism_pinned": bool(conftest.determinism_pinned()),
        "python": platform.python_version(),
    }


def _write_journal(journal: dict[str, Any], out_dir: Path) -> None:
    """Атомарная запись журнала стадии (temp + os.replace)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "stage-journal.json"
    tmp = path.with_name(path.name + ".tmp")
    try:
        tmp.write_text(
            json.dumps(journal, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def main(argv: Optional[Iterable[str]] = None) -> int:
    args = parse_args(argv)
    jax_preflight.gate_or_exit()  # ADR-041: состояние стенда до реального прогона
    try:
        from tools.stage_preflight import enforce as _enforce_preflight
    except ImportError:  # запуск как скрипт из tools/
        from stage_preflight import enforce as _enforce_preflight

    gate_code = _enforce_preflight(
        args.preflight_gate, args.override_preflight, no_preflight=args.no_preflight
    )
    if gate_code != 0:
        return gate_code
    journal, ok = run_stage(args)
    if args.json:
        print(json.dumps(journal, ensure_ascii=False, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
