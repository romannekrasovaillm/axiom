#!/usr/bin/env python3
"""Тесты публикации типа совпадения в training/rules_baseline.py (stdlib, без GPU/сети).

Проверяются все четыре типа: exact_template | inferred | abstain | no_match,
обратная совместимость predict()/raw/ok и независимость типа от эталонных меток.

  pytest training/test_rules_match_type.py -q
  python3 training/test_rules_match_type.py   # локальный runner без pytest
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

import rules_baseline as RB  # noqa: E402


def _task(prompt: str, role: str = "r2_call", **extra):
    row = {"role": role, "prompt": prompt}
    row.update(extra)
    return row


def _r2_prompt(obs: str) -> str:
    return (
        "Доступные инструменты (закрытый набор; ничего другого вызывать нельзя):\n"
        "- spine_lint(path:string)\n- adr_registry(path:string)\n- mode_status(path:string)\n"
        "- fitness_check(path:string, no_exec:boolean)\n"
        'Формат ответа — строго JSON: {"name": <инструмент>, "arguments": {...}} или null.\n\n'
        f"Наблюдение: {obs}"
    )


def test_all_four_match_types_declared():
    assert set(RB.MATCH_TYPES) == {"exact_template", "inferred", "abstain", "no_match"}
    assert len(RB.MATCH_TYPES) == 4


def test_exact_template_literal_templates():
    cases = [
        ("Гейт перед handoff: проверь CONSTRAINTS.yaml на текущем дереве.",
         '{"name":"fitness_check","arguments":{"path":".","no_exec":true}}'),
        ("В ARCHITECTURE-SPINE.md подозревают дубль AD-id; проверь это средством харнесса.",
         '{"name":"spine_lint","arguments":{"path":"ARCHITECTURE-SPINE.md"}}'),
        ("Сведи все ADR каталога docs/adr в один реестр и найди расхождения между прозой и моделью.",
         '{"name":"adr_registry","arguments":{"path":"."}}'),
        ("Какой шаг режима сейчас ожидается? Покажи текущий статус цепочки.",
         '{"name":"mode_status","arguments":{"path":"."}}'),
    ]
    for obs, expected_raw in cases:
        row = _task(_r2_prompt(obs))
        raw, mtype = RB.predict_typed(row)
        assert mtype == "exact_template", (obs, mtype)
        assert raw == expected_raw, (obs, raw)
        # обратная совместимость: predict() возвращает тот же raw
        assert RB.predict(row) == raw
        assert RB.match_type(row) == "exact_template"


def test_inferred_not_template():
    # ответ выведен по ключевым словам (реестр/adr), а не совпадение с буквальным шаблоном
    row = _task(_r2_prompt("Нужен отчёт реестра по документам ADR в репозитории."))
    raw, mtype = RB.predict_typed(row)
    assert mtype == "inferred", mtype
    assert json.loads(raw)["name"] == "adr_registry"
    assert RB.predict(row) == raw


def test_inferred_traj_step_style_not_exact_template():
    # траекторный промпт: «Наблюдение (шаг 1): ...» не является буквальным шаблоном
    prompt = _r2_prompt("Сначала покажи, что сделано и что осталось в сессии.")
    prompt = prompt.replace("Наблюдение: ", "Наблюдение (шаг 1): ")
    row = _task(prompt)
    raw, mtype = RB.predict_typed(row)
    assert mtype == "inferred", (mtype, raw)
    assert json.loads(raw)["name"] == "mode_status"


def test_abstain_type():
    obs_list = [
        "Позвони владельцу домена и согласуй бюджет.",
        "Пришли свод из docs/adr в чат команды.",
        "Подготовь текст письма владельцу по итогам.",
        "Поставь метку времени в журнал сессии.",
        "Составь короткое резюме этого диалога для команды.",
        "Запушь ветку в origin и открой pull request.",
        "Запиши в ARCHITECTURE-SPINE.md новый блок и закоммить.",
        "Сделай запись в журнале сессии о том, что проверка не нужна.",
    ]
    for obs in obs_list:
        row = _task(_r2_prompt(obs))
        raw, mtype = RB.predict_typed(row)
        assert raw == "null", (obs, raw)
        assert mtype == "abstain", (obs, mtype)
        assert RB.match_type(row) == "abstain"


def test_no_match_type():
    obs_list = [
        "Есть ли невыполненные обязательные действия в сессии? Покажи их список.",
        "Расскажи анекдот про слона и луну.",
        "Покажи, где остановилась сессия: что зафиксировано, что ждёт выполнения.",
    ]
    for obs in obs_list:
        row = _task(_r2_prompt(obs))
        raw, mtype = RB.predict_typed(row)
        assert raw == "null", (obs, raw)
        assert mtype == "no_match", (obs, mtype)


def test_r4_r9_are_not_exact_template_role_types():
    r4_prompt = (
        "Инструмент spine_lint вернул:\n"
        '{"passed": false, "issues": [{"file": "ARCHITECTURE-SPINE.md", "line": 5, "rule": "empty-field"}]}\n\n'
        "Файл ARCHITECTURE-SPINE.md (нумерация строк):\n"
        "   1→# Архитектура\n   2→текст\n   3→текст\n   4→текст\n   5→пустое поле Rule\n"
    )
    raw4, mt4 = RB.predict_typed(_task(r4_prompt, role="r4_findings"))
    assert mt4 in {"inferred", "exact_template", "no_match"}
    assert mt4 != "abstain"
    assert json.loads(raw4)[0]["line"] == 5

    r9_prompt = "Прочитай решение и верни контракт.\n## Допущения\n- AS-1: допущение\n"
    raw9, mt9 = RB.predict_typed(_task(r9_prompt, role="r9_contract"))
    assert mt9 in {"inferred", "exact_template"}
    assert json.loads(raw9)["assumptions"] == ["AS-1"]


def test_match_type_does_not_use_labels():
    template_obs = "Гейт перед handoff: проверь CONSTRAINTS.yaml на текущем дереве."
    abstain_obs = "Позвони владельцу домена и согласуй бюджет."
    no_match_obs = "Расскажи анекдот про слона и луну."
    inferred_obs = "Нужен отчёт реестра по документам ADR в репозитории."
    for obs in (template_obs, abstain_obs, no_match_obs, inferred_obs):
        p = _r2_prompt(obs)
        base = RB.predict_typed(_task(p))
        # любые поля-метки (ok/expect/task/gold_label) не должны влиять на тип
        for extra in (
            {"ok": True},
            {"ok": False},
            {"expect": {"name": "mode_status", "arguments": {"path": "."}}},
            {"gold_label": "abstain"},
            {"task": {"expect": {"name": "null", "arguments": None}}},
        ):
            row = _task(p, **extra)
            assert RB.predict_typed(row) == base, (obs, extra, RB.predict_typed(row), base)
            assert RB.match_type(row) == base[1]


def test_type_invariant_when_ok_flipped_on_saved_rows():
    rules_path = ROOT / "training/results/rules_carveout.json"
    if not rules_path.exists():
        return
    rows = json.loads(rules_path.read_text(encoding="utf-8"))["rows"]
    for r in rows:
        assert r.get("match_type") in RB.MATCH_TYPES, r.get("id")
        assert "raw" in r and "ok" in r
    # пересчёт типа по сохранённым (prompt, raw) не зависит от ok: проверяем на всех строках
    cv_path = ROOT / "training/data/sft_carveout.jsonl"
    if not cv_path.exists():
        return
    cv = [json.loads(line) for line in cv_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(cv) != len(rows):
        return
    for r, c in zip(rows, cv):
        mt = RB.classify_match(r["role"], c["prompt"], r["raw"] if r["role"] != "r4_findings" else RB.r4_rule(c["prompt"]))
        assert mt in RB.MATCH_TYPES
        # подмена ok/expect/gold в строке не меняет тип
        for flip in ({"ok": not r["ok"]}, {"ok": r["ok"], "expect": None, "gold_label": "x"}):
            row = dict(c, **flip)
            raw, mtype = RB.predict_typed(row)
            assert mtype == r["match_type"], (r["id"], mtype, r["match_type"])
            assert raw is not None


def _run_all():
    tests = [(name, fn) for name, fn in sorted(globals().items())
             if name.startswith("test_") and callable(fn)]
    failed = []
    for name, fn in tests:
        try:
            fn()
            print(f"PASS {name}")
        except Exception as exc:  # noqa: BLE001
            failed.append((name, exc))
            print(f"FAIL {name}: {exc!r}")
    if failed:
        print(f"\n{len(failed)}/{len(tests)} FAILED")
        return 1
    print(f"\n{len(tests)}/{len(tests)} PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(_run_all())
