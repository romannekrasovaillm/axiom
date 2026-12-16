#!/usr/bin/env python3
"""Тесты безопасного контура ролевого SFT в training/sft.py (finding-48).

Что проверяется:
  * бюджет промпта в токенах: блок нумерованного файла (r4) ужимается детерминированно,
    маркеры шаблона «### User / ### Assistant» и хвост «Формат ответа» сохраняются;
  * target никогда не становится пустым: в labels всегда есть позиция != -100,
    при обрезке выставляется флаг target_truncated;
  * masked_ce_loss считает CE только по ответу и возвращает None на пустом батче;
  * guarded_step (контракт ax_sft.guarded_apply): шаг с non-finite loss/градиентом
    пропускается без изменения параметров, состояния оптимизатора и планировщика;
    последовательность [finite, skip, finite] == [finite, finite] бит-в-бит;
  * train(): счётчик steps_skipped_nonfinite и optimizer_steps в отчёте, веса конечны.

  pytest training/test_sft_safety.py -q
  python3 training/test_sft_safety.py   # работает и без pytest; torch-тесты пропускаются, если torch нет
"""
from __future__ import annotations

import copy
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sft  # noqa: E402
from sft import (  # noqa: E402
    ConfigError,
    IGNORE_INDEX,
    PROMPT_TEMPLATE,
    TARGET_SUFFIX,
    encode_example,
    masked_ce_loss,
    prompt_ids_within_budget,
)


class CharTokenizer:
    """Мини-токенизатор для чистых тестов: 1 символ = 1 токен (без torch)."""

    def get_vocab_size(self) -> int:
        return 256

    def encode(self, text: str, add_special_tokens: bool = False):
        class _Enc:
            ids = [ord(ch) for ch in text]

        return _Enc()

    def decode(self, ids: list[int]) -> str:
        return "".join(chr(int(i)) for i in ids)


class ByteTokenizer:
    """Токенизатор для torch-тестов на реальных строках данных: id = код символа mod 256."""

    def get_vocab_size(self) -> int:
        return 256

    def encode(self, text: str, add_special_tokens: bool = False):
        class _Enc:
            ids = [ord(ch) % 256 for ch in text]

        return _Enc()

    def decode(self, ids: list[int]) -> str:
        return "".join(chr(int(i)) for i in ids)


def _r4_prompt() -> str:
    lines = "\n".join(f"{index:4d}→- Binds: AD-{index:03d} и CMP-01" for index in range(1, 41))
    return (
        "Инструмент spine_lint вернул: {}\n\n"
        "Файл (нумерация строк):\n"
        f"{lines}\n\n"
        "Формат ответа — строго JSON-массив находок."
    )


# ---------------------------------------------------------------------------
# чистые тесты (без torch)
# ---------------------------------------------------------------------------


def test_prompt_budget_shrinks_file_block_and_keeps_format_suffix() -> None:
    tok = CharTokenizer()
    prompt = _r4_prompt()
    budget = 220
    first = prompt_ids_within_budget(prompt, tok, budget)
    second = prompt_ids_within_budget(prompt, tok, budget)
    assert len(first) <= budget
    assert first == second, "ужатие блока обязано быть детерминированным"
    text = tok.decode(first)
    assert "Формат ответа" in text, "хвост формата ответа не выбрасывается"
    assert "Файл (нумерация строк):" in text
    assert len(prompt) > len(text), "строки блока действительно ужаты"


def test_prompt_without_file_block_keeps_tail_within_budget() -> None:
    tok = CharTokenizer()
    prompt = "а" * 200 + "ХВОСТ-ФОРМАТА"
    ids = prompt_ids_within_budget(prompt, tok, 20)
    assert len(ids) <= 20
    assert tok.decode(ids).endswith("ХВОСТ-ФОРМАТА")


def test_encode_example_masks_prompt_and_scores_only_answer() -> None:
    tok = CharTokenizer()
    row = {"id": "e1", "role": "r2_call", "prompt": "дай инструмент", "target": '{"name":"x"}'}
    encoded = encode_example(
        row,
        tok,
        seq_len=200,
        prompt_budget_tokens=100,
        prompt_template=PROMPT_TEMPLATE,
        target_suffix=TARGET_SUFFIX,
        think_mix=0.0,
    )
    prompt_tokens = encoded["prompt_tokens"]
    target_tokens = encoded["target_tokens"]
    assert prompt_tokens > 0 and target_tokens > 0
    assert len(encoded["ids"]) == prompt_tokens + target_tokens
    assert all(label == IGNORE_INDEX for label in encoded["labels"][:prompt_tokens])
    expected_target = tok.encode(row["target"] + TARGET_SUFFIX, add_special_tokens=False).ids
    assert encoded["labels"][prompt_tokens:] == expected_target
    prompt_text = tok.decode(encoded["ids"][:prompt_tokens])
    assert prompt_text.startswith("### User\n")
    assert prompt_text.endswith("\n### Assistant\n")
    assert encoded["target_truncated"] is False


def test_encode_example_long_r4_prompt_keeps_markers_and_format_tail() -> None:
    tok = CharTokenizer()
    row = {"id": "r4-long", "role": "r4_findings", "prompt": _r4_prompt(), "target": "[]"}
    encoded = encode_example(
        row,
        tok,
        seq_len=400,
        prompt_budget_tokens=250,
        prompt_template=PROMPT_TEMPLATE,
        target_suffix=TARGET_SUFFIX,
        think_mix=0.0,
    )
    assert encoded["prompt_tokens"] <= 250
    prompt_text = tok.decode(encoded["ids"][: encoded["prompt_tokens"]])
    assert prompt_text.startswith("### User\n")
    assert prompt_text.endswith("\n### Assistant\n")
    assert "Формат ответа" in prompt_text, "хвост «Формат ответа» сохранён при ужатии r4-блока"
    assert "Файл (нумерация строк):" in prompt_text
    assert encoded["prompt_tokens"] <= 250
    assert any(label != IGNORE_INDEX for label in encoded["labels"])
    assert encoded["labels"][encoded["prompt_tokens"]:] == tok.encode(
        "[]" + TARGET_SUFFIX, add_special_tokens=False
    ).ids


def test_encode_example_never_drops_answer_when_prompt_is_long() -> None:
    tok = CharTokenizer()
    row = {"id": "long", "prompt": "ж" * 500, "target": "ответ-целиком"}
    encoded = encode_example(
        row,
        tok,
        seq_len=40,
        prompt_budget_tokens=32,
        prompt_template=PROMPT_TEMPLATE,
        target_suffix=TARGET_SUFFIX,
        think_mix=0.0,
    )
    assert encoded["prompt_tokens"] <= 32
    assert encoded["target_tokens"] >= 1
    assert len(encoded["ids"]) <= 40
    assert any(label != IGNORE_INDEX for label in encoded["labels"]), "в батче есть позиция для CE"
    assert encoded["target_truncated"] is True
    assert tok.decode(encoded["ids"][: encoded["prompt_tokens"]]).endswith("\n### Assistant\n")


def test_encode_example_rejects_prompt_that_consumes_all_context() -> None:
    tok = CharTokenizer()
    row = {"prompt": "x", "target": "y"}
    raised = False
    try:
        encode_example(
            row,
            tok,
            seq_len=10,
            prompt_budget_tokens=10,
            prompt_template=PROMPT_TEMPLATE,
            target_suffix=TARGET_SUFFIX,
            think_mix=0.0,
        )
    except ConfigError:
        raised = True
    assert raised, "шаблон, съедающий весь бюджет, обязан дать ConfigError"


def test_think_mix_is_deterministic_by_id() -> None:
    row = {"id": "abc", "prompt": "p", "target": "t", "thought": "шаг"}
    assert sft.think_selected(row, 0.0) is False
    assert sft.think_selected(row, 1.0) is True
    picks = {sft.think_selected(row, 0.5) for _ in range(5)}
    assert len(picks) == 1
    assert sft.think_selected({"id": "no-thought", "prompt": "p", "target": "t"}, 1.0) is False


def test_fit_prompt_compat_returns_text_in_budget() -> None:
    tok = CharTokenizer()
    prompt = _r4_prompt()
    out = sft.fit_prompt(prompt, tok, 220)
    assert isinstance(out, str) and len(out) <= 220
    assert "Формат ответа" in out


def test_encode_example_backward_compatible_argument_order() -> None:
    tok = CharTokenizer()
    row = {"id": "x", "prompt": "привет", "target": "ok", "thought": "думаю"}
    old_false = encode_example(tok, row, False)
    old_true = encode_example(tok, row, True)
    new_style = encode_example(
        row,
        tok,
        seq_len=sft.MAX_SEQ,
        prompt_budget_tokens=sft.PROMPT_BUDGET,
        prompt_template=PROMPT_TEMPLATE,
        target_suffix=TARGET_SUFFIX,
        think_mix=0.0,
    )
    assert old_false["ids"] == new_style["ids"]
    assert old_false["use_thought"] is False and old_true["use_thought"] is True
    assert old_true["labels"][old_true["prompt_tokens"]:] == tok.encode(
        "<think>думаю</think>\nok\n\n", add_special_tokens=False
    ).ids


# ---------------------------------------------------------------------------
# torch-тесты: masked CE, NaN-гард шага, отчёт train()
# ---------------------------------------------------------------------------


def _torch_or_none():
    try:
        import torch
    except ImportError:
        return None
    return torch


def _toy_model(torch):
    class ToyModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = torch.nn.Embedding(256, 8)
            self.head = torch.nn.Linear(8, 256)

        def forward(self, input_ids, attention_mask=None):
            return self.head(self.emb(input_ids))

    return ToyModel()


def _snapshot(model, opt, sched):
    params = [p.detach().clone() for p in model.parameters()]
    return params, copy.deepcopy(opt.state_dict()), copy.deepcopy(sched.state_dict())


def _assert_same(snap_a, snap_b, msg: str) -> None:
    params_a, opt_a, sched_a = snap_a
    params_b, opt_b, sched_b = snap_b
    assert len(params_a) == len(params_b)
    for i, (a, b) in enumerate(zip(params_a, params_b)):
        assert bool((a == b).all().item()), f"{msg}: параметр {i} изменился"
    assert len(opt_a["state"]) == len(opt_b["state"]), f"{msg}: размер state оптимизатора изменился"
    for key in opt_a["state"]:
        assert key in opt_b["state"], f"{msg}: пропал ключ state {key}"
        for name, value in opt_a["state"][key].items():
            other = opt_b["state"][key][name]
            if hasattr(value, "shape"):
                assert bool((value == other).all().item()), f"{msg}: opt.state[{key}][{name}] изменился"
            else:
                assert value == other, f"{msg}: opt.state[{key}][{name}] изменился"
    assert opt_a["param_groups"] == opt_b["param_groups"], f"{msg}: param_groups изменились"
    assert sched_a == sched_b, f"{msg}: состояние планировщика изменилось"


def test_masked_ce_loss_ignores_prompt_and_returns_none_for_empty_targets() -> None:
    torch = _torch_or_none()
    if torch is None:
        return
    logits = torch.randn(2, 5, 7, requires_grad=True)
    labels = torch.full((2, 5), IGNORE_INDEX, dtype=torch.long)
    assert masked_ce_loss(logits, labels) is None, "пустой батч обязан вернуть None, а не NaN"
    labels[0, 2] = 3
    labels[1, 4] = 1
    loss = masked_ce_loss(logits, labels)
    assert loss is not None and bool(torch.isfinite(loss).item())
    loss.backward()
    # позиция ответа сдвигается на 1: используем logits позиции 1 и 3, а не все
    shift = torch.stack([logits[0, 1], logits[1, 3]])
    ref = torch.nn.functional.cross_entropy(shift, torch.tensor([3, 1]))
    assert abs(float(loss.detach()) - float(ref.detach())) < 1e-5


def test_guarded_step_skips_nonfinite_and_keeps_state() -> None:
    torch = _torch_or_none()
    if torch is None:
        return
    torch.manual_seed(0)
    model = _toy_model(torch)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2, betas=(0.9, 0.95), weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5)
    ids = torch.tensor([[1, 2, 3, 4, 5]])
    labels = torch.tensor([[IGNORE_INDEX, IGNORE_INDEX, 2, 3, 4]])

    # прогреваем состояние AdamW (моменты ненулевые)
    for _ in range(3):
        loss = masked_ce_loss(model(ids), labels)
        loss.backward()
        stepped, event, _ = sft.guarded_step(model, opt, sched, loss.detach())
        assert stepped and event is None
    snap = _snapshot(model, opt, sched)
    assert any(len(v) > 0 for v in opt.state.values()), "state оптимизатора пуст"

    # (а) loss = nan
    loss = masked_ce_loss(model(ids), labels)
    bad_loss = loss.detach() * float("nan")
    stepped, event, _ = sft.guarded_step(model, opt, sched, bad_loss)
    assert not stepped and event == "nonfinite_loss"
    _assert_same(snap, _snapshot(model, opt, sched), "(а) nonfinite_loss")

    # (б) конечный loss, один градиент nan (переполнение в backward)
    loss = masked_ce_loss(model(ids), labels)
    loss.backward()
    first_param = next(model.parameters())
    first_param.grad.fill_(float("nan"))
    stepped, event, _ = sft.guarded_step(model, opt, sched, loss.detach())
    assert not stepped and event == "nonfinite_grad"
    _assert_same(snap, _snapshot(model, opt, sched), "(б) nonfinite_grad")

    # (в) inf в градиенте
    loss = masked_ce_loss(model(ids), labels)
    loss.backward()
    first_param.grad.fill_(float("inf"))
    stepped, event, _ = sft.guarded_step(model, opt, sched, loss.detach())
    assert not stepped and event == "nonfinite_grad"
    _assert_same(snap, _snapshot(model, opt, sched), "(в) inf grad")

    # (г) пропущенный шаг не портит будущее: [finite, skip(nan grad), finite] == [finite, finite]
    def init_state():
        torch.manual_seed(0)
        m = _toy_model(torch)
        o = torch.optim.AdamW(m.parameters(), lr=1e-2, betas=(0.9, 0.95), weight_decay=0.01)
        s = torch.optim.lr_scheduler.LambdaLR(o, lambda x: 0.5)
        return m, o, s

    def finite_step(m, o, s):
        l = masked_ce_loss(m(ids), labels)
        l.backward()
        stepped, _, _ = sft.guarded_step(m, o, s, l.detach())
        assert stepped

    m_ref, o_ref, s_ref = init_state()
    finite_step(m_ref, o_ref, s_ref)
    finite_step(m_ref, o_ref, s_ref)

    m_x, o_x, s_x = init_state()
    finite_step(m_x, o_x, s_x)
    l_bad = masked_ce_loss(m_x(ids), labels)
    l_bad.backward()
    next(m_x.parameters()).grad.fill_(float("nan"))
    stepped, event, _ = sft.guarded_step(m_x, o_x, s_x, l_bad.detach())
    assert not stepped and event == "nonfinite_grad"
    finite_step(m_x, o_x, s_x)
    _assert_same(_snapshot(m_ref, o_ref, s_ref), _snapshot(m_x, o_x, s_x), "(г) skip+finite vs finite+finite")


def test_train_reports_steps_skipped_nonfinite_and_keeps_weights_finite() -> None:
    torch = _torch_or_none()
    if torch is None:
        return
    tok = ByteTokenizer()
    rows = [
        {"id": f"e{i}", "role": "r2_call", "prompt": f"prompt {i}", "target": "{x}", "thought": ""}
        for i in range(4)
    ]
    torch.manual_seed(3)
    model = _toy_model(torch)
    original = sft.masked_ce_loss
    calls = {"n": 0}

    def flaky_loss(*args, **kwargs):
        calls["n"] += 1
        value = original(*args, **kwargs)
        if calls["n"] == 1 and value is not None:
            return value * float("nan")
        return value

    sft.masked_ce_loss = flaky_loss
    try:
        report = sft.train(model, rows, tok, lr=1e-3, seed=5, epochs=1, bs=2, use_thought=False)
    finally:
        sft.masked_ce_loss = original
    assert report["steps"] == 2
    assert report["steps_skipped_nonfinite"] == 1
    assert report["optimizer_steps"] == 1
    assert report["nonfinite_events"][0]["kind"] == "nonfinite_loss"
    assert report["loss_curve"][0]["skipped_nonfinite"] is True
    assert report["loss_curve"][1]["skipped_nonfinite"] is False
    assert len(report["losses"]) == 1 and math.isfinite(report["losses"][0])
    assert all(bool(torch.isfinite(p).all().item()) for p in model.parameters())


def test_collate_batch_pads_mask_and_labels() -> None:
    torch = _torch_or_none()
    if torch is None:
        return
    tok = ByteTokenizer()
    a = encode_example({"id": "a", "prompt": "ab", "target": "cd"}, tok, think_mix=0.0)
    b = encode_example({"id": "b", "prompt": "abcdef", "target": "cd"}, tok, think_mix=0.0)
    batch = sft.collate_batch([a, b], pad_token_id=0)
    assert batch["input_ids"].shape == batch["labels"].shape == batch["attention_mask"].shape
    width = batch["input_ids"].shape[1]
    assert width == max(len(a["ids"]), len(b["ids"]))
    assert int(batch["attention_mask"][0, : len(a["ids"])].sum().item()) == len(a["ids"])
    assert int(batch["attention_mask"][0, len(a["ids"]):].sum().item()) == 0
    assert all(int(x) == IGNORE_INDEX for x in batch["labels"][0, len(a["labels"]):].tolist())
    assert all(int(x) == 0 for x in batch["input_ids"][0, len(a["ids"]):].tolist())


def test_smoke_contour_on_carveout_slice() -> None:
    torch = _torch_or_none()
    if torch is None:
        return
    path = HERE / "data" / "sft_carveout.jsonl"
    if not path.is_file():
        return
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()][:4]
    tok = ByteTokenizer()
    torch.manual_seed(7)
    model = _toy_model(torch)
    report = sft.train(model, rows, tok, lr=1e-3, seed=1337, epochs=1, bs=2, use_thought=False)
    assert report["steps"] == 2
    assert report["optimizer_steps"] + report["steps_skipped_nonfinite"] == 2
    assert all(math.isfinite(value) for value in report["losses"])
    assert all(bool(torch.isfinite(p).all().item()) for p in model.parameters())


def main() -> int:
    tests = [
        (name, fn)
        for name, fn in sorted(globals().items())
        if name.startswith("test_") and callable(fn)
    ]
    for name, fn in tests:
        fn()
        print(f"PASS {name}")
    torch_note = "torch ok" if _torch_or_none() is not None else "torch отсутствует — torch-тесты no-op"
    print(f"ALL OK ({len(tests)} tests; {torch_note})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
