"""Приёмочные тесты детерминированного сборщика SFT-микса (ADR-062 §1).

Источник истины — задача дельты (``.arch-handoff/TASK.md`` §1), а не
реализация.  Проверяется:

* **пропорция по токенам** (не по строкам) и отклонение от ``--ratio``
  ≤ 0,5%;
* **детерминизм**: два прогона с одним ``--seed`` дают байт-идентичный выход
  и тот же ``sha256``; другой сид меняет отбор;
* **карточка ADR-004**: имя, sha256 выхода, записи/токены по каждому блоку,
  лицензии блоков, ``source`` env-траекторий, дата, seed, версия токенизатора;
* **C-032/C-033**: копия в рабочем дереве — отказ, симлинк наружу — можно;
* потоковое чтение проверяется косвенно: тест подаёт файлы, которые читаются
  построчно, и не требует их загрузки в память.

Тесты не трогают канонический ``~/gb10-shared``: «сетевым диском» служит
временный каталог, токенизатор — синтетический ``tokenizers-json/v1`` с
ByteLevel-алфавитом (как у v2, но без обученных мерджей).
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
import tempfile
from pathlib import Path

import pytest

TOOLS_DIR = Path(__file__).resolve().parents[1]
CASE_DIR = TOOLS_DIR.parent
for _path in (str(TOOLS_DIR), str(CASE_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import build_sft_mix as mix  # noqa: E402

REPO_ROOT = mix.detect_repo_root()

_TMP_COUNTER = [0]


def _tiny_tokenizer_payload() -> dict:
    """ByteLevel-BPE без мерджей: 1 токен на байт, детерминированно и быстро."""
    vocab = {"<pad>": 0, "<bos>": 1, "<eos>": 2}
    for byte, symbol in sorted(mix.bytes_to_unicode().items()):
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
        "pre_tokenizer": {
            "type": "ByteLevel",
            "add_prefix_space": False,
            "trim_offsets": True,
            "use_regex": True,
        },
        "post_processor": None,
        "decoder": {
            "type": "ByteLevel",
            "add_prefix_space": True,
            "trim_offsets": True,
            "use_regex": True,
        },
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


def _write_tokenizer(path: Path) -> Path:
    path.write_text(
        json.dumps(_tiny_tokenizer_payload(), ensure_ascii=False),
        encoding="utf-8",
    )
    return path


def _v12_record(index: int) -> dict:
    # Длины фиксированы — отбор зависит от сида, а не от разъезжающихся длин.
    return {
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "user"},
            {"role": "assistant", "content": f"{index:04d}" + "a" * 16},
        ],
        "source": "teacher_oxalpha_reasoning",
    }


def _env_record(index: int, *, verdict: bool = True) -> dict:
    return {
        "messages": [
            {"role": "system", "content": "sys", "assistant_mask": 0},
            {"role": "user", "content": "user", "assistant_mask": 0},
            {"role": "assistant", "content": f"e{index:04d}" + "a" * 6, "assistant_mask": 1},
            {"role": "tool", "content": f"t{index:04d}" + "t" * 2, "assistant_mask": 0},
            {"role": "assistant", "content": f"f{index:04d}" + "b" * 6, "assistant_mask": 1},
        ],
        "source": "env_block_v1",
        "generator": "env/sft_block.py",
        "schema": mix.ENV_BLOCK_SCHEMA,
        "scenario": "S1",
        "verdict_passed": verdict,
    }


def _write_jsonl(path: Path, records: list[dict]) -> Path:
    with open(path, "w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    return path


@pytest.fixture
def workspace() -> Path:
    """«Сетевой диск» (вне репозитория) + скретч внутри рабочего дерева.

    Данные канонически лежат вне рабочего дерева — как ``~/gb10-shared``;
    ``workspace/shared`` — симлинк на этот диск, поэтому входы для сборщика
    законны, а копия в ``workspace/scratch`` (внутри репозитория) — нет
    (C-032/C-033).  Оба каталога удаляются после теста.
    """
    _TMP_COUNTER[0] += 1
    base = Path(tempfile.mkdtemp(
        prefix=f".sft-mix-test-{_TMP_COUNTER[0]}-", dir=str(TOOLS_DIR / "tests")
    ))
    outside = Path(tempfile.mkdtemp(prefix="sft-mix-shared-"))
    (base / "shared").symlink_to(outside)
    (base / "scratch").mkdir()
    try:
        yield base
    finally:
        shutil.rmtree(base, ignore_errors=True)
        shutil.rmtree(outside, ignore_errors=True)


def _prepare(
    workspace: Path,
    *,
    n_v12: int = 400,
    n_env: int = 100,
) -> dict[str, Path]:
    shared = workspace / "shared"
    tokenizer = _write_tokenizer(shared / "tokenizer.model")
    v12 = _write_jsonl(shared / "v12.jsonl", [_v12_record(i) for i in range(n_v12)])
    env = _write_jsonl(shared / "env.jsonl", [_env_record(i) for i in range(n_env)])
    return {"shared": shared, "tokenizer": tokenizer, "v12": v12, "env": env}


def _build(
    prepared: dict[str, Path],
    *,
    out: Path | None = None,
    card: Path | None = None,
    seed: int = 1337,
    ratio: float = 0.9,
    date: str = "2026-11-19",
) -> dict:
    shared = prepared["shared"]
    out = out if out is not None else shared / "sft_mix_v1.jsonl"
    card = card if card is not None else shared / "sft_mix_v1-card.json"
    return mix.build_mix(
        v12=prepared["v12"],
        env_block=prepared["env"],
        out=out,
        card=card,
        ratio=ratio,
        seed=seed,
        tokenizer=prepared["tokenizer"],
        date=date,
        repo_root=REPO_ROOT,
    )


# ---------------------------------------------------------------------------
# 1. Пропорция по токенам и детерминизм
# ---------------------------------------------------------------------------


def test_ratio_is_measured_in_tokens_within_half_percent(workspace):
    prepared = _prepare(workspace)
    card = _build(prepared)

    v12_tokens = card["tokens"]["v12"]
    env_tokens = card["tokens"]["env_block"]
    total = v12_tokens + env_tokens
    actual = v12_tokens / total

    assert total > 0
    assert abs(actual - 0.9) <= mix.RATIO_TOLERANCE
    # Это доля по токенам, а не по записям: строки не совпадают с 90%.
    records = card["records"]
    assert records["v12"] + records["env_block"] == total_records(card)
    assert abs(records["v12"] / (records["v12"] + records["env_block"]) - 0.9) > 0.001

    # Счётчик карточки — тот же, что в блоках.
    assert card["blocks"]["v12"]["tokens_selected"] == v12_tokens
    assert card["blocks"]["env_block"]["tokens_selected"] == env_tokens
    assert card["ratio"]["actual_v12"] == pytest.approx(actual)
    assert card["ratio"]["deviation"] <= mix.RATIO_TOLERANCE


def total_records(card: dict) -> int:
    """Записей в выходе: карточка и фактический файл должны сходиться."""
    return card["output"]["records"]


def test_same_seed_same_sha256_and_bytes(workspace):
    prepared = _prepare(workspace)
    shared = prepared["shared"]
    first_card = _build(
        prepared, out=shared / "mix-a.jsonl", card=shared / "mix-a-card.json"
    )
    second_card = _build(
        prepared, out=shared / "mix-b.jsonl", card=shared / "mix-b-card.json"
    )

    first_bytes = (shared / "mix-a.jsonl").read_bytes()
    second_bytes = (shared / "mix-b.jsonl").read_bytes()
    assert first_bytes == second_bytes, "повторная сборка не байт-идентична"
    assert first_card["sha256"] == second_card["sha256"]
    assert hashlib.sha256(first_bytes).hexdigest() == first_card["sha256"]


def test_different_seed_changes_selection(workspace):
    prepared = _prepare(workspace)
    shared = prepared["shared"]
    first = _build(prepared, out=shared / "a.jsonl", card=shared / "a-card.json", seed=1337)
    second = _build(prepared, out=shared / "b.jsonl", card=shared / "b-card.json", seed=7)

    assert first["sha256"] != second["sha256"], "сид не влияет на отбор"
    assert (shared / "a.jsonl").read_bytes() != (shared / "b.jsonl").read_bytes()


def test_output_is_interleaved_env_inside_v12(workspace):
    """env-примеры встречаются в голове микса (смоук читает голову)."""
    prepared = _prepare(workspace)
    card = _build(prepared)
    lines = (prepared["shared"] / "sft_mix_v1.jsonl").read_text(encoding="utf-8").splitlines()
    first_block = [json.loads(line).get("source") for line in lines[:40]]
    assert "env_block_v1" in first_block, (
        "env-блок не попал в голову микса — смоук-окно не покроет интерфейс §13"
    )


# ---------------------------------------------------------------------------
# 2. Карточка ADR-004
# ---------------------------------------------------------------------------


def test_card_has_required_fields(workspace):
    prepared = _prepare(workspace)
    card = _build(prepared)
    card_path = prepared["shared"] / "sft_mix_v1-card.json"
    stored = json.loads(card_path.read_text(encoding="utf-8"))

    assert stored == card
    assert stored["schema"] == mix.CARD_SCHEMA
    assert stored["name"] == "sft_mix_v1"
    assert stored["date"] == "2026-11-19"
    assert stored["seed"] == 1337
    assert len(stored["sha256"]) == 64
    assert stored["sha256"] == hashlib.sha256(
        (prepared["shared"] / "sft_mix_v1.jsonl").read_bytes()
    ).hexdigest()

    assert len(stored["tokenizer_version"]) == 64
    assert stored["tokenizer_version"] == hashlib.sha256(
        prepared["tokenizer"].read_bytes()
    ).hexdigest()

    sources = {"v12": prepared["v12"], "env_block": prepared["env"]}
    for block, source_path in sources.items():
        entry = stored["blocks"][block]
        assert entry["records_total"] > 0
        assert entry["tokens_total"] > 0
        assert entry["records_selected"] > 0
        assert entry["tokens_selected"] > 0
        assert entry["license"].strip()
        assert entry["sha256"] == hashlib.sha256(
            source_path.read_bytes()
        ).hexdigest()
        assert entry["path"]

    assert stored["records"]["total"] == stored["output"]["records"]
    assert stored["tokens"]["total"] == stored["tokens"]["v12"] + stored["tokens"]["env_block"]
    # Лицензии и происхождение env-траекторий — обязательные поля карточки.
    assert stored["licenses"]["v12"].strip()
    assert "внутренняя генерация" in stored["licenses"]["env_block"]
    assert stored["env_source"]["source"] == ["env_block_v1"]
    assert stored["env_source"]["generator"] == ["env/sft_block.py"]
    assert stored["env_source"]["scenarios"] == {"S1": 100}
    assert stored["blocks"]["env_block"]["verdict_passed"] == {"true": 100}


def test_charges_records_and_tokens_per_block(workspace):
    prepared = _prepare(workspace)
    card = _build(prepared)
    output_lines = (prepared["shared"] / "sft_mix_v1.jsonl").read_text(
        encoding="utf-8"
    ).splitlines()
    assert len(output_lines) == card["records"]["total"]
    assert card["records"]["total"] == card["output"]["records"]


# ---------------------------------------------------------------------------
# 3. Симлинки и отказ от копии (C-032/C-033)
# ---------------------------------------------------------------------------


def test_copy_in_worktree_is_refused(workspace):
    prepared = _prepare(workspace)
    copy_path = workspace / "scratch" / "copy-out.jsonl"
    with pytest.raises(mix.MixError, match="рабочем дереве"):
        _build(prepared, out=copy_path)
    assert not copy_path.exists(), "копия в рабочем дереве создана вопреки запрету"


def test_card_copy_in_worktree_is_refused(workspace):
    prepared = _prepare(workspace)
    copy_path = workspace / "scratch" / "copy-card.json"
    with pytest.raises(mix.MixError, match="рабочем дереве"):
        _build(prepared, card=copy_path)
    assert not copy_path.exists()


def test_symlink_to_shared_disk_is_allowed(workspace):
    prepared = _prepare(workspace)
    shared = prepared["shared"]
    link_out = workspace / "scratch" / "mix-link.jsonl"
    link_card = workspace / "scratch" / "card-link.json"
    link_out.symlink_to(shared / "mix.jsonl")
    link_card.symlink_to(shared / "mix-card.json")

    card = _build(prepared, out=link_out, card=link_card)

    assert link_out.is_symlink(), "симлинк заменён копией"
    assert link_card.is_symlink()
    assert (shared / "mix.jsonl").is_file()
    assert (shared / "mix-card.json").is_file()
    assert card["sha256"] == hashlib.sha256((shared / "mix.jsonl").read_bytes()).hexdigest()


def test_input_copy_in_worktree_is_refused(workspace):
    prepared = _prepare(workspace)
    copy = workspace / "scratch" / "v12-copy.jsonl"
    copy.write_text(prepared["v12"].read_text(encoding="utf-8"), encoding="utf-8")
    with pytest.raises(mix.MixError, match="копия в рабочем дереве"):
        mix.build_mix(
            v12=copy,
            env_block=prepared["env"],
            out=prepared["shared"] / "x.jsonl",
            card=prepared["shared"] / "x-card.json",
            tokenizer=prepared["tokenizer"],
            repo_root=REPO_ROOT,
        )


# ---------------------------------------------------------------------------
# 4. Границы ошибок: env-блок и ratio
# ---------------------------------------------------------------------------


def test_env_block_with_failed_verdict_is_refused(workspace):
    prepared = _prepare(workspace)
    bad_env = _write_jsonl(
        prepared["shared"] / "env-bad.jsonl",
        [_env_record(0, verdict=True), _env_record(1, verdict=False)],
    )
    with pytest.raises(mix.MixError, match="verdict_passed=false"):
        mix.build_mix(
            v12=prepared["v12"],
            env_block=bad_env,
            out=prepared["shared"] / "bad.jsonl",
            card=prepared["shared"] / "bad-card.json",
            tokenizer=prepared["tokenizer"],
            repo_root=REPO_ROOT,
        )


def test_ratio_outside_unit_interval_is_refused(workspace):
    prepared = _prepare(workspace)
    with pytest.raises(mix.MixError, match="0 < ratio < 1"):
        _build(prepared, ratio=1.0)


def test_unreachable_ratio_is_refused_not_written(workspace):
    """Гранулярность записей не позволяет 0,5% — отказ, а не «почти»."""
    prepared = _prepare(workspace, n_v12=2, n_env=1)
    with pytest.raises(mix.MixError, match="доля v12"):
        _build(prepared)


# ---------------------------------------------------------------------------
# 5. Счётчик токенов совпадает со стадией SFT
# ---------------------------------------------------------------------------


def test_token_count_matches_stage_message_tokenizer(workspace):
    """Счётчик микса и токенизация стадии — один и тот же контракт."""
    pytest.importorskip("jax")
    from net import data as net_data

    prepared = _prepare(workspace, n_v12=3, n_env=2)
    tokenizer = mix.TokenizerV2(prepared["tokenizer"])
    for path in (prepared["v12"], prepared["env"]):
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                record = json.loads(line)
                expected_ids, expected_mask = net_data.message_token_mask(
                    tokenizer, record["messages"], eos_id=tokenizer.eos_id
                )
                counted = mix.count_message_tokens(
                    tokenizer,
                    record["messages"],
                    cache={},
                    marker_cache={},
                )
                assert counted == len(expected_ids)
                assert len(expected_mask) == len(expected_ids)
