"""Периодические чекпоинты SFT и resume по шагу (ADR-062).

Источник контракта — TASK.md прогона «SFT: периодические чекпоинты и resume по
шагу».  Прежняя стадия сохраняла чекпойнт только в конце: падение на длинном
прогоне (~36 GPU-ч) теряло всё, потому что состояние оптимизатора между
процессами не переносилось.  Проверяется ровно то, что делает resume готовым, а
не «примерно похожим»:

* **инвариант возобновления** (главный тест): прогон 8 шагов без сохранений даёт
  последовательность лоссов ``L`` и финальный ``tree_hash H``; прогон,
  оборванный после шага 4 при ``--save-every 2``, продолженный **новым
  процессом** с ``--resume-from <sft_step_4>`` и ``--steps 8``, даёт лоссы шагов
  5–8, совпадающие с ``L[4:]`` (допуск 1e-6), и финальный ``tree_hash``, равный
  ``H``.  Расхождение означает, что params, состояние оптимизатора или позиция
  LR восстановлены не полностью;
* **раскладка периодического чекпойнта**: ``sft_step_<step>/`` несёт ``params/``,
  ``optimizer/`` и ``cursor.json`` с ``{step, tree_hash, seed, steps_total}``;
  последний шаг сохраняется даже когда он не кратен ``--save-every``;
  ретенция ``keep_last=3`` удаляет старые, но не финальный;
* **C-032**: каталог прогона в рабочем дереве — симлинк на канонический диск,
  даже если процесс убит до финального сохранения;
* **fail-closed**: нет ``cursor.json`` при наличии оптимизатора, ``step >
  steps``, несовпадение структуры/сида, исчезнувший ``optimizer/`` — отказ
  стадии, а не тихий старт с шага 0;
* **прежнее поведение**: без ``--save-every`` периодических каталогов нет, а
  претрейн-чекпоинт (только params) по-прежнему стартует с шага 0;
* **пиннинг данных (R-16)**: ``cursor.json`` несёт
  ``dataset{path,sha256,lines,bytes}`` и
  ``pool{seq_len,pool_docs,doc_chars,shuffle_seed}``; resume сверяет их с
  фактическим файлом и аргументами fail-closed со списком расхождений;
  ``--allow-data-change`` разрешает осознанную смену и пишет факт
  ``data_change{from,to}`` в журнал и в новый курсор; курсор старого формата
  без пиннинга несовместим (ошибка с подсказкой, не «продолжение»);
* **состояние оптимизатора**: ``tree_hash`` восстановленного состояния
  сверяется с ``optimizer_state_hash`` курсора — повреждённое состояние с
  теми же формами отвергается (раньше проходила только структурная сверка).

Смоук-прогоны идут на CPU (``NET_JAX_BACKEND=cpu``) в смоук-масштабе: тест мерит
провод «шаг → периодический чекпойнт → новый процесс → продолжение», а не
железо.  Временный каталог создаётся ВНУТРИ репозитория: журнал стадии пишет
пути относительно его корня (ADR-014 п. 8), а ``GB10_SHARED`` подменяется
скретчем, чтобы тест не трогал канонический диск.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Iterator

import pytest

TOOLS_DIR = Path(__file__).resolve().parents[1]
CASE_DIR = TOOLS_DIR.parent
for _path in (str(TOOLS_DIR), str(CASE_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

# Пиннинг бэкенда ДО первого импорта jax (ADR-010): субагенты теста обязаны
# остаться CPU-прогонами, даже если на стенде есть GPU.
os.environ.setdefault("NET_JAX_BACKEND", "cpu")

import run_sft_smoke as runner  # noqa: E402 — после правки sys.path

RUNNER = CASE_DIR / "tools" / "run_sft_smoke.py"

#: Шаги прогонов инварианта — ровно как в TASK.md: 8 базовых, обрыв после 4.
INVARIANT_STEPS = 8
CRASH_AFTER = 4
SAVE_EVERY = 2

#: Допуск совпадения лоссов возобновлённого прогона (TASK.md §3).
LOSS_TOL = 1e-6

_CURSOR_REQUIRED = (
    "step", "tree_hash", "optimizer_state_hash", "seed", "steps_total",
    "dataset", "pool",
)

#: Пиннинг данных/окна рукописных курсоров (R-16): значения-заглушки для
#: проверок fail-closed.  Реальные прогоны пишут сюда карточку файла и
#: аргументы окна (см. ``test_periodic_checkpoint_layout_and_final_step``).
DATASET_PIN = {
    "path": "data.jsonl",
    "sha256": "d" * 64,
    "lines": 3,
    "bytes": 120,
}
POOL_PIN = {
    "seq_len": 64,
    "pool_docs": 3,
    "doc_chars": 400,
    "shuffle_seed": 1337,
}


# ---------------------------------------------------------------------------
# Инфраструктура: скретч-диск, набор, токенизатор, запуск стадии
# ---------------------------------------------------------------------------


@pytest.fixture
def sandbox() -> Iterator[Path]:
    """Временный каталог ВНУТРИ репозитория (журнал — относительные пути)."""
    base = Path(tempfile.mkdtemp(
        prefix=".sft-checkpointing-", dir=str(TOOLS_DIR / "tests")
    ))
    try:
        yield base
    finally:
        shutil.rmtree(base, ignore_errors=True)


def _tiny_tokenizer_payload() -> dict[str, Any]:
    """Минимальный ``tokenizers-json/v1``: ByteLevel-алфавит + спецтокены.

    Форма повторяет ``net/tests/test_sft_masking.py``: словарь v2 стадии
    читается ``tools/build_sft_mix.TokenizerV2`` без зависимостей, поэтому
    тесту достаточно byte-level модели.
    """
    from build_sft_mix import bytes_to_unicode

    vocab: dict[str, int] = {"<pad>": 0, "<bos>": 1, "<eos>": 2}
    for byte, symbol in sorted(bytes_to_unicode().items()):
        vocab[symbol] = 4 + byte
    return {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": [
            {"id": 0, "content": "<pad>", "special": True},
            {"id": 1, "content": "<bos>", "special": True},
            {"id": 2, "content": "<eos>", "special": True},
        ],
        "normalizer": None,
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": False, "use_regex": True},
        "post_processor": None,
        "decoder": {"type": "ByteLevel", "add_prefix_space": True, "use_regex": True},
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": None,
            "continuing_subword_prefix": None,
            "end_of_word_suffix": None,
            "fuse_unk": False,
            "byte_fallback": False,
            "ignore_merges": False,
            "vocab": vocab,
            "merges": [],
        },
    }


def _stage_fixture(sandbox: Path) -> dict[str, Path]:
    """Скретч-«сетевой диск»: набор, симлинк в рабочем каталоге, токенизатор."""
    shared = sandbox / "shared"
    datasets = shared / "datasets"
    datasets.mkdir(parents=True)
    tokenizer = shared / "tokenizer.model"
    tokenizer.write_text(
        json.dumps(_tiny_tokenizer_payload(), ensure_ascii=False), encoding="utf-8"
    )
    record = {
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "user question"},
            {"role": "assistant", "content": "assistant answer"},
        ],
        "source": "synthetic_checkpointing_test",
    }
    dataset = datasets / "mini.jsonl"
    dataset.write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for _ in range(3)),
        encoding="utf-8",
    )
    link = sandbox / "data.jsonl"
    link.symlink_to(dataset)
    return {"shared": shared, "data": link, "tokenizer": tokenizer, "dataset": dataset}


def _alternate_dataset(
    fixture: dict[str, Path],
    sandbox: Path,
    *,
    name: str = "mini-alt.jsonl",
    records: int = 4,
) -> Path:
    """Второй jsonl в каноническом сторе + симлинк: смена потока данных.

    Содержимое другое (иное число записей и другие сообщения), поэтому у файла
    другой sha256/размер/число строк — resume обязан отказать без
    ``--allow-data-change``.
    """
    payload = {
        "messages": [
            {"role": "system", "content": "sys-alt"},
            {"role": "user", "content": "alternate question"},
            {"role": "assistant", "content": "alternate answer"},
        ],
        "source": "synthetic_checkpointing_test_alt",
    }
    dataset = fixture["shared"] / "datasets" / name
    dataset.write_text(
        "".join(
            json.dumps(payload, ensure_ascii=False) + "\n" for _ in range(records)
        ),
        encoding="utf-8",
    )
    link = sandbox / name.replace(".jsonl", "-link.jsonl")
    link.symlink_to(dataset)
    return link


def _stage_command(
    sandbox: Path,
    fixture: dict[str, Path],
    *,
    out: str,
    steps: int,
    extra: tuple[str, ...] = (),
    tokenizer: bool = True,
    model_preset: str | None = "tiny",
) -> list[str]:
    cmd = [
        sys.executable, str(RUNNER),
        "--data", str(fixture["data"]),
        "--out", str(sandbox / out),
        "--ckpt-dir", str(sandbox / out / "checkpoint"),
        "--steps", str(steps),
        "--seq-len", "64",
        "--pool-docs", "3",
        "--doc-chars", "400",
        "--card-scan-lines", "0",
        "--no-preflight",
    ]
    if model_preset is not None:
        cmd += ["--model-preset", model_preset]
    if tokenizer:
        cmd += ["--tokenizer", str(fixture["tokenizer"])]
    return cmd + list(extra)


def _stage_env(fixture: dict[str, Path]) -> dict[str, str]:
    env = dict(os.environ)
    env["GB10_SHARED"] = str(fixture["shared"])
    env["NET_JAX_BACKEND"] = "cpu"
    env.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.05")
    return env


def _run_stage(
    sandbox: Path,
    fixture: dict[str, Path],
    *,
    out: str,
    steps: int,
    extra: tuple[str, ...] = (),
    tokenizer: bool = True,
    model_preset: str | None = "tiny",
) -> subprocess.CompletedProcess:
    return subprocess.run(
        _stage_command(
            sandbox, fixture, out=out, steps=steps, extra=extra,
            tokenizer=tokenizer, model_preset=model_preset,
        ),
        cwd=str(CASE_DIR), env=_stage_env(fixture),
        capture_output=True, text=True, timeout=900,
    )


def _popen_stage(
    sandbox: Path,
    fixture: dict[str, Path],
    *,
    out: str,
    steps: int,
    extra: tuple[str, ...] = (),
    tokenizer: bool = True,
    model_preset: str | None = "tiny",
) -> subprocess.Popen:
    return subprocess.Popen(
        _stage_command(
            sandbox, fixture, out=out, steps=steps, extra=extra,
            tokenizer=tokenizer, model_preset=model_preset,
        ),
        cwd=str(CASE_DIR), env=_stage_env(fixture),
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )


def _journal(sandbox: Path, out: str) -> dict[str, Any]:
    path = sandbox / out / "stage-journal.json"
    assert path.is_file(), "журнал стадии не записан"
    return json.loads(path.read_text(encoding="utf-8"))


def _canonical(sandbox: Path, out: str) -> Path:
    return runner.canonical_checkpoint_dir(
        sandbox / "shared", sandbox / out / "checkpoint"
    )


def _kill_after_step(
    proc: subprocess.Popen, shared: Path, step: int, *, timeout: float = 900.0
) -> Path:
    """Убить процесс сразу после появления ``sft_step_<step>/cursor.json``.

    Каталог шага появляется атомарным переименованием (tmp → ``sft_step_N``),
    поэтому наличие ``cursor.json`` означает, что чекпойнт дописан целиком.
    Возврат — каталог шага.  Процесс мог успеть уйти дальше — содержимое уже
    записанного чекпойнта от этого не зависит; ретенция ``keep_last=3`` не
    удаляет шаг N, пока не появились три более поздних.
    """
    deadline = time.time() + timeout
    pattern = Path(shared) / "checkpoints"
    try:
        while time.time() < deadline:
            hits = sorted(pattern.glob(f"sft-*/sft_step_{step}/cursor.json"))
            if hits:
                return hits[0].parent
            if proc.poll() is not None:
                hits = sorted(pattern.glob(f"sft-*/sft_step_{step}/cursor.json"))
                if hits:
                    return hits[0].parent
                output = proc.communicate()[0]
                pytest.fail(
                    f"процесс завершился до чекпойнта шага {step}: {output[-4000:]}"
                )
            time.sleep(0.05)
        pytest.fail(f"чекпойнт шага {step} не появился за {timeout} с")
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.communicate(timeout=120)


def _write_cursor(stage: Path, *, step: int, **overrides: Any) -> dict[str, Any]:
    """Рукописный stage-чекпоинт для проверок fail-closed (без Orbax)."""
    stage.mkdir(parents=True, exist_ok=True)
    (stage / "optimizer").mkdir(exist_ok=True)
    (stage / "params").mkdir(exist_ok=True)
    cursor = {
        "step": step,
        "tree_hash": "0" * 64,
        "optimizer_state_hash": "e" * 64,
        "seed": 1337,
        "steps_total": max(step, INVARIANT_STEPS),
        "lr": 0.0,
        "master_dtype": "fp32",
        "master_comp": "none",
        "dataset": dict(DATASET_PIN),
        "pool": dict(POOL_PIN),
    }
    cursor.update(overrides)
    (stage / "cursor.json").write_text(
        json.dumps(cursor, ensure_ascii=False), encoding="utf-8"
    )
    return cursor


# ---------------------------------------------------------------------------
# 1. Флаг --save-every: прежнее поведение по умолчанию
# ---------------------------------------------------------------------------


def test_save_every_defaults_to_zero_and_parses():
    """Без флага поведение прежнее: только финальный чекпойнт."""
    assert runner.parse_args([]).save_every == 0
    assert runner.parse_args(["--save-every", "2"]).save_every == 2


def test_save_every_rejects_negative_value():
    """Отрицательный интервал — ошибка разбора, а не тихий ноль."""
    with pytest.raises(SystemExit):
        runner.parse_args(["--save-every", "-1"])


def test_stage_detection_does_not_mistake_pretrain_layout():
    """Претрейн-раскладка (params/ без cursor.json) — не stage-чекпоинт."""
    pretrain = Path(tempfile.mkdtemp(prefix="pretrain-", dir=str(TOOLS_DIR / "tests")))
    try:
        (pretrain / "params").mkdir()
        assert runner.is_stage_checkpoint(pretrain) is False
        (pretrain / "cursor.json").write_text("{}", encoding="utf-8")
        assert runner.is_stage_checkpoint(pretrain) is True
    finally:
        shutil.rmtree(pretrain, ignore_errors=True)


# ---------------------------------------------------------------------------
# 2. Раскладка периодического чекпойнта, последний шаг, ретенция
# ---------------------------------------------------------------------------


def test_periodic_checkpoint_layout_and_final_step(sandbox):
    """``--save-every 2`` при 5 шагах: каталоги 2, 4 и финальный 5."""
    fixture = _stage_fixture(sandbox)
    proc = _run_stage(
        sandbox, fixture, out="layout", steps=5, extra=("--save-every", "2")
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    journal = _journal(sandbox, "layout")

    canonical = _canonical(sandbox, "layout")
    steps = [step for step, _ in runner.list_step_checkpoints(canonical)]
    assert steps == [2, 4, 5], f"ожидались шаги 2,4,5 (финальный всегда), получено {steps}"
    assert (sandbox / "layout" / "checkpoint").is_symlink(), "C-032: рабочий каталог — симлинк"
    assert canonical.is_dir() and canonical.name.startswith("sft-")

    final_stage = canonical / "sft_step_5"
    assert (final_stage / "params").is_dir(), "params не сохранены"
    assert (final_stage / "optimizer").is_dir(), "состояние оптимизатора не сохранено"
    cursor = json.loads((final_stage / "cursor.json").read_text(encoding="utf-8"))
    for field in _CURSOR_REQUIRED:
        assert field in cursor, f"cursor.json без обязательного поля {field}"
    assert cursor["step"] == 5
    assert cursor["seed"] == 1337
    assert cursor["steps_total"] == 5
    assert len(cursor["tree_hash"]) == 64
    # R-16: пиннинг данных и окна — из фактического файла и аргументов стадии.
    assert cursor["dataset"]["sha256"] == journal["dataset_card"]["sha256"]
    assert cursor["dataset"]["lines"] == journal["dataset_card"]["lines"]
    assert cursor["dataset"]["bytes"] == journal["dataset_card"]["bytes"]
    assert cursor["pool"] == {
        "seq_len": 64,
        "pool_docs": 3,
        "doc_chars": 400,
        "shuffle_seed": 1337,
    }
    assert len(cursor["optimizer_state_hash"]) == 64
    # Тождество модели/токенизатора едет в курсоре: продолжение без явных
    # флагов соберёт ту же структуру и тот же словарь.
    assert cursor["model"]["preset"] == "tiny"
    assert cursor["model"]["vocab_size"] == journal["model_config"]["vocab_size"]
    assert cursor["tokenizer"]["kind"] == "v2"
    assert cursor["tokenizer"]["hash"] == journal["tokenizer"]["hash"]
    # Кеш params в манифесте — тот же, что записан в курсор.
    manifest = json.loads((final_stage / "params" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["checkpoint_hash"] == cursor["tree_hash"]
    # Финальный полный чекпойнт стадии не сломан и совпадает по весам.
    assert journal["checkpoint"]["tree_hash"] == cursor["tree_hash"]
    assert journal["periodic_checkpoints"]["save_every"] == 2
    assert journal["periodic_checkpoints"]["saved_steps"] == [2, 4, 5]


def test_no_periodic_checkpoints_without_flag(sandbox):
    """``--save-every`` не задан — каталогов ``sft_step_*`` нет (прежнее)."""
    fixture = _stage_fixture(sandbox)
    proc = _run_stage(sandbox, fixture, out="plain", steps=3)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert runner.list_step_checkpoints(_canonical(sandbox, "plain")) == []
    assert _journal(sandbox, "plain")["checkpoint"]["roundtrip_ok"] is True


def test_retention_keeps_last_three_and_final(sandbox):
    """Ретенция: старые удаляются, последние три и финальный остаются."""
    canonical = sandbox / "checkpoints" / "sft-retention"
    for step in (2, 4, 6, 8):
        (canonical / f"sft_step_{step}").mkdir(parents=True)

    deleted = runner.apply_step_retention(canonical, keep_last=3, final_step=8)

    assert deleted == [2]
    assert [step for step, _ in runner.list_step_checkpoints(canonical)] == [4, 6, 8]


def test_retention_keeps_final_step_of_this_run(sandbox):
    """Финальный шаг прогона защищён даже при чужих более поздних каталогах."""
    canonical = sandbox / "checkpoints" / "sft-retention-final"
    for step in (2, 4, 6, 10):
        (canonical / f"sft_step_{step}").mkdir(parents=True)

    deleted = runner.apply_step_retention(canonical, keep_last=3, final_step=6)

    assert deleted == [2]
    assert [step for step, _ in runner.list_step_checkpoints(canonical)] == [4, 6, 10]


# ---------------------------------------------------------------------------
# 3. Главный тест: инвариант возобновления
# ---------------------------------------------------------------------------


def test_resume_invariant_matches_uninterrupted_run(sandbox):
    """Обрыв после шага 4 + новый процесс ⇒ лоссы 5–8 и tree_hash как у 8 шагов."""
    fixture = _stage_fixture(sandbox)

    # --- 1. база: 8 шагов без сохранений ---------------------------------
    baseline = _run_stage(sandbox, fixture, out="baseline", steps=INVARIANT_STEPS)
    assert baseline.returncode == 0, baseline.stdout + baseline.stderr
    base_journal = _journal(sandbox, "baseline")
    losses = base_journal["loss_curve"]
    final_hash = base_journal["checkpoint"]["tree_hash"]
    assert len(losses) == INVARIANT_STEPS
    assert final_hash and len(final_hash) == 64
    # Без флага периодических каталогов нет (поведение прежнее).
    assert runner.list_step_checkpoints(_canonical(sandbox, "baseline")) == []

    # --- 2. прогон, оборванный сразу после чекпойнта шага 4 --------------
    crashed = _popen_stage(
        sandbox, fixture, out="crashed", steps=INVARIANT_STEPS,
        extra=("--save-every", str(SAVE_EVERY)),
    )
    stage4 = _kill_after_step(crashed, fixture["shared"], CRASH_AFTER)
    assert crashed.poll() is not None, "процесс не был остановлен"

    ckpt_dir = sandbox / "crashed" / "checkpoint"
    assert ckpt_dir.is_symlink(), "C-032: симлинк монтируется до финального сохранения"
    # Шаг 4 гарантирован ретенцией (keep_last=3) даже если процесс успел уйти
    # дальше до сигнала: более поздние каталоги вытесняют только шаг 2.
    assert (ckpt_dir / f"sft_step_{CRASH_AFTER}").is_dir()
    cursor = json.loads((stage4 / "cursor.json").read_text(encoding="utf-8"))
    assert cursor["step"] == CRASH_AFTER
    assert cursor["steps_total"] == INVARIANT_STEPS
    assert cursor["seed"] == 1337
    assert len(cursor["tree_hash"]) == 64
    # Пиннинг данных/окна едет в курсоре: успешный resume ниже доказывает, что
    # сверка с фактическим файлом и аргументами проходит без изменений (R-16).
    assert cursor["dataset"]["sha256"] == base_journal["dataset_card"]["sha256"]
    assert cursor["dataset"]["lines"] == base_journal["dataset_card"]["lines"]
    assert cursor["dataset"]["bytes"] == base_journal["dataset_card"]["bytes"]
    assert cursor["pool"]["seq_len"] == 64
    assert cursor["pool"]["pool_docs"] == 3
    assert cursor["pool"]["doc_chars"] == 400
    assert cursor["pool"]["shuffle_seed"] == cursor["seed"]
    assert (stage4 / "optimizer").is_dir()

    # --- 3. новый процесс продолжает с шага 4 до 8 -----------------------
    # --tokenizer и --model-preset НЕ передаются: тождество словаря и пресета
    # обязано прийти из курсора (как в приёмке «resume до 6» без лишних флагов).
    resumed = _run_stage(
        sandbox, fixture, out="resumed", steps=INVARIANT_STEPS,
        extra=("--resume-from", str(stage4)), tokenizer=False,
        model_preset=None,
    )
    assert resumed.returncode == 0, resumed.stdout + resumed.stderr
    resumed_journal = _journal(sandbox, "resumed")

    assert resumed_journal["resumed_from_step"] == CRASH_AFTER
    assert resumed_journal["optimizer_state_restored"] is True
    assert resumed_journal["base_tree_hash"] == cursor["tree_hash"]
    assert resumed_journal["resume_source"]
    assert not resumed_journal["resume_source"].startswith("/")
    assert resumed_journal["steps"] == INVARIANT_STEPS
    assert resumed_journal["tokenizer"]["restored_from"] == "cursor.json"
    assert resumed_journal["tokenizer"]["hash"] == base_journal["tokenizer"]["hash"]
    assert resumed_journal["model_config"]["preset"] == "tiny"
    assert (
        resumed_journal["model_config"]["vocab_size"]
        == base_journal["model_config"]["vocab_size"]
    )

    resumed_losses = resumed_journal["loss_curve"]
    assert len(resumed_losses) == INVARIANT_STEPS - CRASH_AFTER, (
        "возобновлённый процесс обязан пройти ровно шаги 5–8"
    )
    for index, (got, want) in enumerate(zip(resumed_losses, losses[CRASH_AFTER:])):
        assert abs(got - want) <= LOSS_TOL, (
            f"лосс шага {CRASH_AFTER + index + 1}: {got} != {want} "
            f"(допуск {LOSS_TOL}) — состояние оптимизатора/позиция LR не "
            "восстановлены"
        )
    assert resumed_journal["checkpoint"]["tree_hash"] == final_hash, (
        "финальный tree_hash возобновлённого прогона не совпал с базовым"
    )


# ---------------------------------------------------------------------------
# 4. Fail-closed границы resume
# ---------------------------------------------------------------------------


def _tiny_cfg():
    return runner.build_model_config(256, "tiny", False)


def _load(
    stage: Path,
    *,
    target_steps: int = INVARIANT_STEPS,
    seed: int = 1337,
    dataset: dict[str, Any] = DATASET_PIN,
    pool: dict[str, Any] = POOL_PIN,
    allow_data_change: bool = False,
):
    return runner.load_stage_checkpoint(
        stage, _tiny_cfg(), seed=seed, target_steps=target_steps,
        lr=runner.parse_args([]).lr, warmup_ratio=runner.parse_args([]).warmup_ratio,
        dataset=dataset, pool=pool, allow_data_change=allow_data_change,
    )


def test_stage_checkpoint_without_cursor_fails_closed(sandbox):
    """Оптимизатор есть, а cursor.json нет — отказ, не старт с шага 0."""
    stage = sandbox / "sft_step_4"
    (stage / "params").mkdir(parents=True)
    (stage / "optimizer").mkdir()
    (stage / "params" / "manifest.json").write_text("{}", encoding="utf-8")

    with pytest.raises(runner.StageError, match="cursor"):
        _load(stage)


def test_stage_checkpoint_without_optimizer_fails_closed(sandbox):
    """cursor.json обещает шаг 4, а состояния оптимизатора нет — отказ."""
    stage = sandbox / "sft_step_4"
    _write_cursor(stage, step=4)
    shutil.rmtree(stage / "optimizer")

    with pytest.raises(runner.StageError, match="optimizer"):
        _load(stage)


def test_resume_step_beyond_target_fails_closed(sandbox):
    """``--steps`` меньше сохранённого шага — отказ (шаг уже пройден)."""
    stage = sandbox / "sft_step_9"
    _write_cursor(stage, step=9)

    with pytest.raises(runner.StageError, match="step|шаг"):
        _load(stage, target_steps=INVARIANT_STEPS)


def test_resume_seed_mismatch_fails_closed(sandbox):
    """Другой сид = другой шаффл пула; молча продолжать нельзя."""
    stage = sandbox / "sft_step_4"
    _write_cursor(stage, step=4, seed=7)

    with pytest.raises(runner.StageError, match="seed|сид"):
        _load(stage, seed=1337)


def test_resume_cursor_missing_required_field_fails_closed(sandbox):
    """Курсор без steps_total не позволяет восстановить расписание LR."""
    stage = sandbox / "sft_step_4"
    _write_cursor(stage, step=4)
    cursor = json.loads((stage / "cursor.json").read_text(encoding="utf-8"))
    cursor.pop("steps_total")
    (stage / "cursor.json").write_text(json.dumps(cursor), encoding="utf-8")

    with pytest.raises(runner.StageError, match="steps_total"):
        _load(stage)


def test_stage_resume_structure_mismatch_fails_closed(sandbox):
    """Чужая структура params — отказ (fail-closed), а не догадка."""
    import jax.numpy as jnp

    from net import checkpoint as checkpoint_mod

    stage = sandbox / "sft_step_4"
    (stage / "params").mkdir(parents=True)
    digest = checkpoint_mod.save_checkpoint({"w": jnp.arange(3)}, stage / "params")
    (stage / "optimizer").mkdir()
    _write_cursor(stage, step=4, tree_hash=digest)

    with pytest.raises(runner.StageError, match="структур"):
        _load(stage)


def test_stage_resume_without_params_fails_closed(sandbox):
    """Курсор и оптимизатор есть, params/ нет — «получекпойнт», отказ."""
    stage = sandbox / "sft_step_4"
    _write_cursor(stage, step=4)
    shutil.rmtree(stage / "params")

    with pytest.raises(runner.StageError, match="params"):
        _load(stage)


def test_stage_resume_tree_hash_mismatch_fails_closed(sandbox, tiny_cfg):
    """Хеш курсора не совпал с весами — подмена/порча, отказ."""
    import jax.random as jr
    from net import checkpoint as checkpoint_mod
    from net import model

    stage = sandbox / "sft_step_4"
    (stage / "params").mkdir(parents=True)
    params = model.init_params(jr.PRNGKey(1337), tiny_cfg)
    checkpoint_mod.save_checkpoint(params, stage / "params")
    (stage / "optimizer").mkdir()
    _write_cursor(stage, step=4, tree_hash="0" * 64)

    with pytest.raises(runner.StageError, match="tree_hash"):
        runner.load_stage_checkpoint(
            stage, tiny_cfg, seed=1337, target_steps=INVARIANT_STEPS,
            lr=1e-2, warmup_ratio=0.01,
            dataset=DATASET_PIN, pool=POOL_PIN,
        )


def test_stage_resume_lr_position_mismatch_fails_closed(sandbox, tiny_cfg):
    """Позиция LR в курсоре не та — продолжение поехало бы по другой кривой."""
    import jax.random as jr
    from net import checkpoint as checkpoint_mod
    from net import model

    stage = sandbox / "sft_step_4"
    (stage / "params").mkdir(parents=True)
    params = model.init_params(jr.PRNGKey(1337), tiny_cfg)
    digest = checkpoint_mod.save_checkpoint(params, stage / "params")
    (stage / "optimizer").mkdir()
    _write_cursor(stage, step=4, tree_hash=digest, lr=0.0)

    with pytest.raises(runner.StageError, match="LR"):
        runner.load_stage_checkpoint(
            stage, tiny_cfg, seed=1337, target_steps=INVARIANT_STEPS,
            lr=1e-2, warmup_ratio=0.01,
            dataset=DATASET_PIN, pool=POOL_PIN,
        )


# ---------------------------------------------------------------------------
# 4c. Пиннинг данных и состояния оптимизатора (R-16)
# ---------------------------------------------------------------------------


def test_old_cursor_without_data_pins_is_incompatible(sandbox):
    """Курсор до R-16 (без dataset/pool) — несовместимый lineage, не resume."""
    stage = sandbox / "sft_step_4"
    _write_cursor(stage, step=4)
    cursor = json.loads((stage / "cursor.json").read_text(encoding="utf-8"))
    cursor.pop("dataset")
    cursor.pop("pool")
    (stage / "cursor.json").write_text(json.dumps(cursor), encoding="utf-8")

    with pytest.raises(runner.StageError, match="старого формата"):
        _load(stage)


def test_resume_dataset_change_lists_all_mismatches(sandbox):
    """Другой файл: отказ перечисляет sha256/строки/байты, а не «другие данные»."""
    stage = sandbox / "sft_step_4"
    _write_cursor(stage, step=4)
    changed = dict(DATASET_PIN, sha256="a" * 64, lines=4, bytes=200)

    with pytest.raises(runner.StageError) as excinfo:
        _load(stage, dataset=changed)

    message = str(excinfo.value)
    for field in ("dataset.sha256", "dataset.lines", "dataset.bytes"):
        assert field in message
    assert "--allow-data-change" in message


@pytest.mark.parametrize(
    "field,changed_value",
    [
        ("seq_len", 128),
        ("pool_docs", 4),
        ("doc_chars", 800),
        ("shuffle_seed", 7),
    ],
)
def test_resume_pool_pin_change_fails_closed(sandbox, field, changed_value):
    """Смена окна/сида пула: продолжение на другом потоке — отказ с полем."""
    stage = sandbox / "sft_step_4"
    _write_cursor(stage, step=4)
    changed = dict(POOL_PIN, **{field: changed_value})

    with pytest.raises(runner.StageError) as excinfo:
        _load(stage, pool=changed)

    message = str(excinfo.value)
    assert f"pool.{field}" in message
    assert "--allow-data-change" in message


def test_resume_optimizer_state_hash_mismatch_fails_closed(sandbox, tiny_cfg):
    """Подмена состояния оптимизатора (те же формы) — отказ по tree_hash."""
    import jax
    import jax.numpy as jnp
    import jax.random as jr

    from net import checkpoint as checkpoint_mod
    from net import model, optimizer

    stage = sandbox / "sft_step_4"
    (stage / "params").mkdir(parents=True)
    params = model.init_params(jr.PRNGKey(1337), tiny_cfg)
    digest = checkpoint_mod.save_checkpoint(params, stage / "params")
    state = optimizer.init_state(
        params, master_dtype="fp32", master_comp="none"
    )
    state_digest = checkpoint_mod.save_checkpoint(state, stage / "optimizer")
    schedule = optimizer.cosine_schedule(
        runner.parse_args([]).lr, INVARIANT_STEPS,
        runner.parse_args([]).warmup_ratio,
    )
    _write_cursor(
        stage, step=4, tree_hash=digest,
        optimizer_state_hash=state_digest, lr=float(schedule(3)),
    )
    # Подмена: ключи/формы те же, байты другие — структурная сверка пройдёт,
    # hash — нет (именно этого стража не было до R-16).
    leaves, treedef = jax.tree_util.tree_flatten(state)
    tampered = jax.tree_util.tree_unflatten(
        treedef, [jnp.asarray(leaf) + 1 for leaf in leaves]
    )
    checkpoint_mod.save_checkpoint(tampered, stage / "optimizer")

    with pytest.raises(
        runner.StageError, match="optimizer_state_hash|оптимизатор"
    ):
        _load(stage)


def test_allow_data_change_permits_seed_change(sandbox, tiny_cfg):
    """``--allow-data-change``: смена сида пула — осознанный факт, не отказ."""
    import jax.random as jr

    from net import checkpoint as checkpoint_mod
    from net import model, optimizer

    stage = sandbox / "sft_step_4"
    (stage / "params").mkdir(parents=True)
    params = model.init_params(jr.PRNGKey(1337), tiny_cfg)
    digest = checkpoint_mod.save_checkpoint(params, stage / "params")
    state = optimizer.init_state(
        params, master_dtype="fp32", master_comp="none"
    )
    state_digest = checkpoint_mod.save_checkpoint(state, stage / "optimizer")
    schedule = optimizer.cosine_schedule(
        runner.parse_args([]).lr, INVARIANT_STEPS,
        runner.parse_args([]).warmup_ratio,
    )
    _write_cursor(
        stage, step=4, tree_hash=digest,
        optimizer_state_hash=state_digest, lr=float(schedule(3)),
        seed=7, pool=dict(POOL_PIN, shuffle_seed=7),
    )

    _, _, info = _load(stage, allow_data_change=True)

    fact = info["data_change"]
    assert fact["from"]["seed"] == 7
    assert fact["to"]["seed"] == 1337
    assert "seed" in fact["fields"]
    assert "pool.shuffle_seed" in fact["fields"]
    assert info["optimizer_state_restored"] is True


def test_resume_with_changed_dataset_fails_closed(sandbox):
    """Смена файла данных без флага: стадия отказывает и пишет причину в журнал."""
    fixture = _stage_fixture(sandbox)
    first = _run_stage(
        sandbox, fixture, out="data-base", steps=3, extra=("--save-every", "1")
    )
    assert first.returncode == 0, first.stdout + first.stderr
    stage = _canonical(sandbox, "data-base") / "sft_step_1"
    old_cursor = json.loads((stage / "cursor.json").read_text(encoding="utf-8"))

    alternate = _alternate_dataset(fixture, sandbox)
    second = _run_stage(
        sandbox, fixture, out="data-changed", steps=3,
        extra=("--resume-from", str(stage), "--data", str(alternate)),
    )

    assert second.returncode == 1, second.stdout + second.stderr
    journal = _journal(sandbox, "data-changed")
    assert journal["status"] == "absent"
    assert "dataset.sha256" in journal["error"]
    assert "--allow-data-change" in journal["error"]
    assert "data_change" not in journal, "без флага факт смены данных не пишется"
    assert old_cursor["dataset"]["sha256"] != runner.build_dataset_card(
        alternate, scan_lines=0
    )["sha256"]


def test_allow_data_change_records_fact_in_journal_and_cursor(sandbox):
    """``--allow-data-change``: факт ``{from,to}`` в журнале и новом курсоре."""
    fixture = _stage_fixture(sandbox)
    baseline = _run_stage(
        sandbox, fixture, out="allow-base", steps=INVARIANT_STEPS,
        extra=("--save-every", str(SAVE_EVERY)),
    )
    assert baseline.returncode == 0, baseline.stdout + baseline.stderr
    # Шаг 4 переживает ретенцию завершённого базового прогона (keep_last=3 из
    # шагов 2,4,6,8 удаляет только шаг 2) — с него и продолжаем.
    stage = _canonical(sandbox, "allow-base") / f"sft_step_{CRASH_AFTER}"
    old_cursor = json.loads((stage / "cursor.json").read_text(encoding="utf-8"))

    alternate = _alternate_dataset(fixture, sandbox)
    resumed = _run_stage(
        sandbox, fixture, out="allow-resume", steps=INVARIANT_STEPS,
        extra=(
            "--resume-from", str(stage),
            "--data", str(alternate),
            "--allow-data-change",
            "--save-every", str(SAVE_EVERY),
        ),
    )
    assert resumed.returncode == 0, resumed.stdout + resumed.stderr
    journal = _journal(sandbox, "allow-resume")

    fact = journal["data_change"]
    assert fact["from"]["dataset"]["sha256"] == old_cursor["dataset"]["sha256"]
    assert fact["to"]["dataset"]["sha256"] != fact["from"]["dataset"]["sha256"]
    assert "dataset.sha256" in fact["fields"]
    assert journal["resumed_from_step"] == CRASH_AFTER

    new_stage = (
        _canonical(sandbox, "allow-resume") / f"sft_step_{INVARIANT_STEPS}"
    )
    new_cursor = json.loads(
        (new_stage / "cursor.json").read_text(encoding="utf-8")
    )
    assert new_cursor["dataset"]["sha256"] == fact["to"]["dataset"]["sha256"]
    assert new_cursor["pool"]["shuffle_seed"] == 1337
    assert new_cursor["data_change"] == fact


@pytest.fixture
def tiny_cfg():
    """Конфиг приёмки ``tiny`` (тот же, что у смоук-пресета стадии)."""
    return runner.build_model_config(256, "tiny", False)


def test_stage_resume_restores_tokenizer_from_cursor(sandbox):
    """Продолжение без ``--tokenizer`` берёт словарь из cursor.json.

    Свежий прогон без ``--tokenizer`` идёт на канонической заглушке стадии;
    продолжение не должно молча переключиться на v2 (тогда разойдутся id и
    ``model_vocab_size`` со структурой params).
    """
    fixture = _stage_fixture(sandbox)
    first = _run_stage(
        sandbox, fixture, out="canon", steps=3,
        extra=("--save-every", "1"), tokenizer=False,
    )
    assert first.returncode == 0, first.stdout + first.stderr
    first_journal = _journal(sandbox, "canon")
    stage = _canonical(sandbox, "canon") / "sft_step_1"
    cursor = json.loads((stage / "cursor.json").read_text(encoding="utf-8"))
    assert cursor["tokenizer"]["kind"] == "canonical"
    assert cursor["tokenizer"]["hash"] == first_journal["tokenizer"]["hash"]

    resumed = _run_stage(
        sandbox, fixture, out="canon-resume", steps=3,
        extra=("--resume-from", str(stage)), tokenizer=False,
    )
    assert resumed.returncode == 0, resumed.stdout + resumed.stderr
    journal = _journal(sandbox, "canon-resume")

    assert journal["resumed_from_step"] == 1
    assert journal["optimizer_state_restored"] is True
    assert journal["tokenizer"]["restored_from"] == "cursor.json"
    assert journal["tokenizer"]["hash"] == first_journal["tokenizer"]["hash"]
    assert journal["model_config"]["vocab_size"] == first_journal["model_config"]["vocab_size"]
    # Та же траектория: шаги 2–3 совпадают с исходными, финал — тот же.
    assert journal["loss_curve"] == first_journal["loss_curve"][1:]
    assert journal["checkpoint"]["tree_hash"] == first_journal["checkpoint"]["tree_hash"]


def test_resume_to_reached_target_is_a_noop(sandbox):
    """``--steps`` равен сохранённому шагу: обучение не требуется, но не провал."""
    fixture = _stage_fixture(sandbox)
    first = _run_stage(
        sandbox, fixture, out="full", steps=3, extra=("--save-every", "3")
    )
    assert first.returncode == 0, first.stdout + first.stderr
    first_journal = _journal(sandbox, "full")
    stage = _canonical(sandbox, "full") / "sft_step_3"
    assert stage.is_dir()

    second = _run_stage(
        sandbox, fixture, out="noop", steps=3,
        extra=("--resume-from", str(stage)),
    )
    assert second.returncode == 0, second.stdout + second.stderr
    journal = _journal(sandbox, "noop")

    assert journal["resumed_from_step"] == 3
    assert journal["steps"] == 3
    assert journal["steps_this_run"] == 0
    assert journal["loss_curve"] == []
    assert journal["loss_fell"] is None
    assert journal["status"] == "executed"
    assert journal["checkpoint"]["tree_hash"] == first_journal["checkpoint"]["tree_hash"]
