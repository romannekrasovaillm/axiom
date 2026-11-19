"""SFT-стадия: маскирование ассистента, resume и бюджет шагов (ADR-062).

Источник истины — задача дельты §3–§4; реализация — ``net/data.py``
(``pack_sequence_masked``/``message_token_mask``/``masked_cross_entropy``) и
``tools/run_sft_smoke.py`` (маскированный лосс, ``--resume-from``, журнал).

Сценарии:

1. **Выравнивание маски** — маска идёт с labels (сдвиг на 1): ``mask[i]``
   относится к предсказываемому токену ``labels[i]``; искусственный EOS
   упаковки и паддинг не обучаются; ``pack_sequence`` не изменился.
2. **Инвариантность** — изменение system/user-содержимого не меняет лосс
   (эти цели маскированы), изменение assistant-содержимого — меняет; при
   пустой маске — ошибка, не тихий ноль.
3. **Resume** — round-trip ``tree_hash`` через Orbax, манифест рядом с
   чекпоинтом, подмена структуры → fail-closed, ``base_tree_hash`` в журнале
   стадии.
4. **Бюджет** — шаги останавливаются по ``--steps``, журнал несёт фактическое
   время (``train_seconds``/``wall_clock_s``) и счётчики маски.

Тесты идут на CPU (``NET_JAX_BACKEND=cpu``); чекпоинты — во временном каталоге
ВНУТРИ репозитория, чтобы журнальные пути оставались относительными
(ADR-014 п. 8).
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Iterator

import jax.numpy as jnp
import jax.random as jr
import pytest

NET_DIR = Path(__file__).resolve().parent.parent
CASE_DIR = NET_DIR.parent
REPO_ROOT = CASE_DIR
TOOLS_DIR = CASE_DIR / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import run_sft_smoke as runner  # noqa: E402  (после conftest: пиннинг ADR-010)
from net import checkpoint as checkpoint_mod  # noqa: E402
from net import data as net_data  # noqa: E402
from net import model  # noqa: E402

_TMP_COUNTER = [0]


@pytest.fixture
def repo_scratch() -> Iterator[Path]:
    """Временный каталог внутри репозитория (удаляется после теста)."""
    _TMP_COUNTER[0] += 1
    scratch = Path(tempfile.mkdtemp(
        prefix=f".sft-mask-test-{_TMP_COUNTER[0]}-", dir=str(NET_DIR / "tests")
    ))
    try:
        yield scratch
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


class CharTokenizer:
    """Детерминированный байтовый «токенизатор» для тестов маски.

    Каждый символ — один токен в диапазоне 10..59 (не пересекается с
    pad/bos/eos 0/1/2).  Формат сообщений и маска проверяются независимо от
    настоящего BPE.
    """

    pad_id = 0
    bos_id = 1
    eos_id = 2

    def encode(self, text: str) -> list[int]:
        return [10 + (ord(symbol) % 50) for symbol in text]


# ---------------------------------------------------------------------------
# 1. Выравнивание маски с labels (сдвиг)
# ---------------------------------------------------------------------------


def test_pack_sequence_masked_aligns_mask_with_labels():
    token_ids = [10, 11, 12, 13]
    mask = [0, 1, 0, 1]

    inputs, labels, out_mask = net_data.pack_sequence_masked(
        token_ids, mask, context_len=8, pad_id=0, bos_id=1, eos_id=2
    )

    assert inputs.tolist() == [1, 10, 11, 12, 13, 2, 0]
    assert labels.tolist() == [10, 11, 12, 13, 2, 0, 0]
    # mask[i] относится к labels[i] = seq[i+1]: сдвиг на один вместе с labels.
    assert out_mask.tolist() == [0, 1, 0, 1, 0, 0, 0]
    assert out_mask[1] == 1 and labels[1] == 11  # assistant-токен
    assert out_mask[0] == 0 and labels[0] == 10  # system/user
    assert out_mask[-1] == 0 and labels[-1] == 0  # паддинг не обучается
    for index in range(len(labels) - 1):
        if labels[index] == 2:  # искусственный EOS упаковки
            assert out_mask[index] == 0


def test_pack_sequence_masked_keeps_pack_sequence_unchanged():
    """``pack_sequence`` (претрейн) не тронут: inputs/labels те же."""
    tokens = [7, 8, 9, 10, 11]
    inputs_ref, labels_ref = net_data.pack_sequence(tokens, context_len=8)
    inputs, labels, out_mask = net_data.pack_sequence_masked(
        tokens, [1] * len(tokens), context_len=8
    )

    assert inputs.tolist() == inputs_ref.tolist()
    assert labels.tolist() == labels_ref.tolist()
    # Ассистентских меток ровно столько, сколько токенов содержимого.
    assert int(out_mask.sum()) == len(tokens)


def test_pack_sequence_masked_truncates_long_sequence():
    tokens = list(range(10, 30))
    mask = [1] * len(tokens)
    inputs, labels, out_mask = net_data.pack_sequence_masked(
        tokens, mask, context_len=6
    )
    assert len(inputs) == len(labels) == len(out_mask) == 5
    assert inputs.tolist() == [1, 10, 11, 12, 13]
    assert labels.tolist() == [10, 11, 12, 13, 2]


def test_pack_sequence_masked_rejects_misaligned_mask():
    with pytest.raises(ValueError, match="не выровнена"):
        net_data.pack_sequence_masked([1, 2, 3], [1, 0], context_len=8)


# ---------------------------------------------------------------------------
# 2. Токенизация сообщений и маска ассистента
# ---------------------------------------------------------------------------


def test_message_mask_marks_assistant_content_and_turn_end():
    tokenizer = CharTokenizer()
    messages = [
        {"role": "system", "content": "SS"},
        {"role": "user", "content": "UU"},
        {"role": "assistant", "content": "AA"},
    ]
    ids, mask = net_data.message_token_mask(tokenizer, messages, eos_id=2)

    assert len(ids) == len(mask)
    # Содержимое ассистента и завершающий EOS его хода — в лоссе.
    assert mask[-3:] == [1, 1, 1]
    # system/user и разделители — нет.
    assert mask[0] == 0
    assert mask.count(1) == len("AA") + 1
    assert ids[-1] == 2


def test_env_assistant_mask_overrides_role():
    tokenizer = CharTokenizer()
    messages = [
        {"role": "user", "content": "UU", "assistant_mask": 1},
        {"role": "assistant", "content": "AA", "assistant_mask": 0},
        {"role": "assistant", "content": "BB", "assistant_mask": [0, 1]},
    ]
    ids, mask = net_data.message_token_mask(tokenizer, messages, eos_id=2)

    marker_user = len("<|user|>")
    marker_assistant = len("<|assistant|>")
    # user с assistant_mask=1: содержимое и его EOS в лоссе.
    user_content = slice(marker_user, marker_user + 2)
    assert mask[user_content] == [1, 1]
    assert mask[marker_user + 2] == 1
    cursor = marker_user + 3
    # assistant с assistant_mask=0: содержимое и EOS маскированы.
    assert mask[cursor + marker_assistant: cursor + marker_assistant + 2] == [0, 0]
    assert mask[cursor + marker_assistant + 2] == 0
    cursor += marker_assistant + 3
    # Списочная маска выровнена с токенами содержимого.
    assert mask[cursor + marker_assistant: cursor + marker_assistant + 2] == [0, 1]


def test_env_assistant_mask_list_misaligned_is_error():
    tokenizer = CharTokenizer()
    with pytest.raises(ValueError, match="assistant_mask"):
        net_data.message_token_mask(
            tokenizer,
            [{"role": "assistant", "content": "AA", "assistant_mask": [1]}],
            eos_id=2,
        )


# ---------------------------------------------------------------------------
# 3. Инвариантность лосса: system/user не влияют, assistant влияет
# ---------------------------------------------------------------------------


def _messages(system: str, user: str, assistant: str) -> list[dict]:
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
        {"role": "assistant", "content": assistant},
    ]


def _pack(messages: list[dict]):
    tokenizer = CharTokenizer()
    ids, mask = net_data.message_token_mask(tokenizer, messages, eos_id=2)
    return net_data.pack_sequence_masked(ids, mask, context_len=64)


def test_masked_loss_is_invariant_to_system_and_user_targets():
    tokenizer = CharTokenizer()
    # Одинаковая длина: меняются только значения токенов, не позиции.
    base = _pack(_messages("SS", "UU", "AA"))
    system_changed = _pack(_messages("XX", "UU", "AA"))
    user_changed = _pack(_messages("SS", "YY", "AA"))
    assistant_changed = _pack(_messages("SS", "UU", "ZZ"))

    logits = jr.normal(jr.PRNGKey(0), (1, 63, 64))
    loss_base = net_data.masked_cross_entropy(*_loss_args(logits, base))

    for changed in (system_changed, user_changed):
        inputs, labels, mask = changed
        base_inputs, base_labels, base_mask = base
        # Изменились только цели вне маски — лосс обязан остаться прежним.
        assert mask.tolist() == base_mask.tolist()
        differing = (labels != base_labels)
        assert bool((mask[differing] == 0).all())
        loss_changed = net_data.masked_cross_entropy(*_loss_args(logits, changed))
        assert float(loss_changed) == pytest.approx(float(loss_base), rel=0, abs=0)

    inputs, labels, mask = assistant_changed
    base_labels = base[1]
    base_mask = base[2]
    differing = labels != base_labels
    assert bool((mask[differing] == 1).any())
    loss_assistant = net_data.masked_cross_entropy(*_loss_args(logits, assistant_changed))
    assert float(loss_assistant) != pytest.approx(float(loss_base), rel=0, abs=0)


def _loss_args(logits, packed):
    inputs, labels, mask = packed
    return logits, labels[None, :], mask[None, :]


def test_require_supervised_tokens_raises_on_zero_mask():
    with pytest.raises(ValueError, match=r"sum\(mask\)==0"):
        net_data.require_supervised_tokens(jnp.zeros((8,), dtype=jnp.int32))


def test_run_training_refuses_zero_mask_pool(tiny_cfg):
    """Пустая маска — ошибка стадии до шага, а не тихий ноль (ADR-062)."""
    length = 16
    inputs = jnp.zeros((length,), dtype=jnp.int32)
    labels = jnp.ones((length,), dtype=jnp.int32)
    mask = jnp.zeros((length,), dtype=jnp.int32)
    with pytest.raises(ValueError, match=r"sum\(mask\)==0"):
        runner.run_training(
            [(inputs, labels, mask)],
            tiny_cfg,
            steps=1,
            seed=0,
            lr=1e-2,
            warmup_ratio=0.01,
            qat_weights=False,
        )


# ---------------------------------------------------------------------------
# 4. Resume: round-trip, манифест, fail-closed
# ---------------------------------------------------------------------------


def _save_base(scratch: Path, params, *, step: int = 5) -> Path:
    step_dir = scratch / f"step-{step:08d}"
    (step_dir / "params").mkdir(parents=True)
    digest = checkpoint_mod.save_checkpoint(params, step_dir / "params")
    (step_dir / "meta.json").write_text(
        json.dumps(
            {"step": step, "tree_hash": digest, "format": "orbax", "master_dtype": "fp32"},
            ensure_ascii=False,
            indent=1,
        ),
        encoding="utf-8",
    )
    (step_dir / "commit_success.txt").write_text("ok\n", encoding="utf-8")
    return step_dir


def test_resume_roundtrip_tree_hash_and_manifest(repo_scratch, tiny_cfg):
    params = model.init_params(jr.PRNGKey(7), tiny_cfg)
    step_dir = _save_base(repo_scratch, params)
    expected_hash = checkpoint_mod.tree_hash(params)

    restored, info = runner.load_base_params(
        step_dir, tiny_cfg, seed=0, repo_root=REPO_ROOT
    )

    assert info["structure_verified"] is True
    assert info["tree_hash"] == expected_hash
    assert checkpoint_mod.tree_hash(restored) == expected_hash
    # Пути журнала — не абсолютные (ADR-014 п. 8).
    assert not info["base_checkpoint"].startswith("/")
    assert not info["params_dir"].startswith("/")
    # Манифесты рядом с чекпоинтом — с их собственными sha256.
    assert "commit_success.txt" in info["manifest"]
    assert "params/manifest.json" in info["manifest"]
    manifest_path = step_dir / "params" / "manifest.json"
    assert info["manifest"]["params/manifest.json"] == hashlib.sha256(
        manifest_path.read_bytes()
    ).hexdigest()
    assert info["meta"]["tree_hash"] == expected_hash


def test_resume_structure_mismatch_fails_closed(repo_scratch, tiny_cfg):
    step_dir = repo_scratch / "step-bad"
    (step_dir / "params").mkdir(parents=True)
    checkpoint_mod.save_checkpoint({"w": jnp.arange(3)}, step_dir / "params")

    with pytest.raises(runner.StageError, match="resume"):
        runner.load_base_params(step_dir, tiny_cfg, seed=0, repo_root=REPO_ROOT)


def test_resume_without_params_dir_fails_closed(repo_scratch, tiny_cfg):
    empty = repo_scratch / "empty"
    empty.mkdir()
    with pytest.raises(runner.StageError, match="params/"):
        runner.load_base_params(empty, tiny_cfg, seed=0, repo_root=REPO_ROOT)


def test_resume_meta_hash_mismatch_fails_closed(repo_scratch, tiny_cfg):
    params = model.init_params(jr.PRNGKey(1), tiny_cfg)
    step_dir = _save_base(repo_scratch, params)
    meta = json.loads((step_dir / "meta.json").read_text(encoding="utf-8"))
    meta["tree_hash"] = "0" * 64
    (step_dir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")

    with pytest.raises(runner.StageError, match="tree_hash"):
        runner.load_base_params(step_dir, tiny_cfg, seed=0, repo_root=REPO_ROOT)


# ---------------------------------------------------------------------------
# 5. Стадия целиком: маска в журнале, resume-поле, бюджет шагов
# ---------------------------------------------------------------------------


def _tiny_tokenizer_payload() -> dict:
    from build_sft_mix import bytes_to_unicode  # tools/ в sys.path

    vocab = {"<pad>": 0, "<bos>": 1, "<eos>": 2}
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


def _stage_fixture(scratch: Path) -> tuple[Path, Path]:
    shared = scratch / "shared"
    datasets = shared / "datasets"
    datasets.mkdir(parents=True)
    tokenizer = shared / "tokenizer.model"
    tokenizer.write_text(
        json.dumps(_tiny_tokenizer_payload(), ensure_ascii=False), encoding="utf-8"
    )
    data = datasets / "mini.jsonl"
    record = {
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "user question"},
            {"role": "assistant", "content": "assistant answer"},
        ],
        "source": "synthetic_stage_test",
    }
    with open(data, "w", encoding="utf-8") as handle:
        for _ in range(3):
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    link = scratch / "data.jsonl"
    link.symlink_to(data)
    return link, tokenizer


def _run_stage(
    scratch: Path, link: Path, tokenizer: Path, *, out: str, steps: int = 8,
    extra: tuple[str, ...] = (),
) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env["GB10_SHARED"] = str(scratch / "shared")
    env["NET_JAX_BACKEND"] = "cpu"
    env.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.05")
    cmd = [
        sys.executable, str(CASE_DIR / "tools" / "run_sft_smoke.py"),
        "--data", str(link),
        "--out", str(scratch / out),
        "--ckpt-dir", str(scratch / out / "checkpoint"),
        "--steps", str(steps),
        "--seq-len", "64",
        "--pool-docs", "3",
        "--doc-chars", "400",
        "--model-preset", "tiny",
        "--card-scan-lines", "0",
        "--tokenizer", str(tokenizer),
        "--no-preflight",
        *extra,
    ]
    return subprocess.run(
        cmd, cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, timeout=900
    )


def _journal(scratch: Path, out: str) -> dict:
    path = scratch / out / "stage-journal.json"
    assert path.is_file(), "журнал стадии не записан"
    return json.loads(path.read_text(encoding="utf-8"))


def _relative(relative: str) -> Path:
    if relative.startswith("~/"):
        return Path.home() / relative[2:]
    return REPO_ROOT / relative


def test_stage_mask_resume_and_budget(repo_scratch):
    link, tokenizer = _stage_fixture(repo_scratch)
    first = _run_stage(repo_scratch, link, tokenizer, out="out1")
    assert first.returncode == 0, first.stdout + first.stderr
    journal_first = _journal(repo_scratch, "out1")

    # Бюджет: шаги останавливаются по --steps, журнал несёт фактическое время.
    assert journal_first["steps"] == 8
    assert journal_first["tokens_seen"] == 8 * (64 - 1)
    assert journal_first["train_seconds"] > 0
    assert journal_first["wall_clock_s"] > 0
    assert journal_first["status"] == "executed"

    # Маска в журнале: счётчики и доля согласованы.
    assert journal_first["masked_tokens"] > 0
    assert journal_first["total_tokens"] == 8 * (64 - 1)
    assert journal_first["mask_ratio"] == pytest.approx(
        journal_first["masked_tokens"] / journal_first["total_tokens"], rel=1e-6
    )
    assert 0.0 < journal_first["mask_ratio"] < 1.0
    assert journal_first["pool"]["masked_tokens"] > 0
    assert journal_first["pool"]["mask_ratio"] > 0

    checkpoint_path = _relative(journal_first["checkpoint"]["canonical"])
    second = _run_stage(
        repo_scratch,
        link,
        tokenizer,
        out="out2",
        extra=("--resume-from", str(checkpoint_path)),
    )
    assert second.returncode == 0, second.stdout + second.stderr
    journal_second = _journal(repo_scratch, "out2")

    assert journal_second["base_tree_hash"] == journal_first["checkpoint"]["tree_hash"]
    assert journal_second["base_checkpoint"]
    assert not journal_second["base_checkpoint"].startswith("/")
    manifest = journal_second["base_checkpoint_manifest"]
    assert "manifest.json" in manifest
    assert len(manifest["manifest.json"]) == 64
    assert journal_second["status"] == "executed"
    assert journal_second["steps"] == 8


def test_stage_resume_structure_mismatch_is_blocked(repo_scratch, tiny_cfg):
    """Подмена структуры базы — стадия не исполняется (fail-closed)."""
    link, tokenizer = _stage_fixture(repo_scratch)
    bad = repo_scratch / "bad-base" / "params"
    bad.mkdir(parents=True)
    checkpoint_mod.save_checkpoint({"w": jnp.arange(3)}, bad)

    proc = _run_stage(
        repo_scratch,
        link,
        tokenizer,
        out="blocked",
        steps=1,
        extra=("--resume-from", str(repo_scratch / "bad-base")),
    )
    assert proc.returncode != 0
    journal = _journal(repo_scratch, "blocked")
    assert journal["status"] == "absent"
    assert "resume" in journal["error"]
