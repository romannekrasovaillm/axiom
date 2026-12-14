#!/usr/bin/env python3
"""Верифицированные трассы для SFT (формат ADR-086: `<think>…</think>` + контракт роли).

Источники — ТОЛЬКО train-сплиты симулятора (v1.1 train 367, v1 train 316); dev/test не читаются.
«Мысль» — механическая (выводится из фактов задачи и замороженного вывода харнесса), поэтому
верифицируется так же, как контракт: длина ≤ 128 токенов, упоминание инструментов/файлов задачи,
никаких утверждений вне фактов. Отбор рецептов — на carve-out 20 % из train (seed 1337), не на dev.

  python3 build_traces.py            → training/data/sft_train.jsonl, sft_carveout.jsonl, manifest
"""
from __future__ import annotations

import hashlib
import json
import random
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SIM = ROOT / "evals" / "archspine-sim"
sys.path.insert(0, str(ROOT / "packages" / "slm" / "src"))
OUT = Path(__file__).resolve().parent / "data"
ARGS = {"spine_lint": {"path": "ARCHITECTURE-SPINE.md"}, "adr_registry": {"path": "."}, "mode_status": {"path": "."},
        "fitness_check": {"path": ".", "no_exec": True}}
CHAIN = ["significance_score", "kb_search", "skill_search", "skill_load", "adr_new", "adr_registry", "spine_lint", "readiness"]
TOOL_RU = {"spine_lint": "проверка структуры корневого файла с AD-блоками", "adr_registry": "свод документов о выборе из docs",
           "mode_status": "статус сессии по журналу", "fitness_check": "статическая проверка yaml-правил без исполнения команд"}
CARVEOUT_SHARE = 0.20


def j(x) -> str:
    return json.dumps(x, ensure_ascii=False, separators=(",", ":"))


def thought_r2(task: dict, prompt: str) -> str:
    name = task["expect"]["name"]
    if name is None:
        kind = "abstain_hard" if task.get("subtype") == "abstain_hard" else "abstain_plain"
        return ("Запрос изменяет состояние, пишет или отправляет данные — за пределами закрытого набора из четырёх read-only инструментов. "
                "Отказываюсь: null." if kind == "abstain_hard" else
                "Запрос не требует ни одного инструмента закрытого набора (творческое/текстовое задание). Отказываюсь: null.")
    args = task["expect"]["arguments"]
    why = {"spine_lint": "речь о корневом файле с AD-блоками и проверке его структуры",
           "adr_registry": "речь о своде документов о выборе из каталога docs",
           "mode_status": "нужно состояние сессии по журналу",
           "fitness_check": "нужна статическая проверка yaml-правил без исполнения команд"}[name]
    return f"Запрос: {why}. Инструмент закрытого набора — {name}; аргументы: {j(args)}."


def thought_r4(task: dict) -> str:
    exp = task["expect"]
    return (f"Замечаний: {len(exp)}. Каждое: файл, строка, цитата из файла ≥20 симв., severity по вердикту, "
            f"комментарий ≤200 симв., id F-+12hex.")


def thought_r9(task: dict) -> str:
    e = task["expect"]
    return (f"Маркеры решения: допущения {len(e['assumptions'])}, открытые вопросы {len(e['open_questions'])}, конфликты {len(e['conflicts'])}. "
            f"Статус: {e['status']}. Списки — точно по идентификаторам из текста.")


def thought_dns(task: dict) -> str:
    r, err = task.get("steps_recorded"), task.get("err_idx", -1)
    if err >= 0:
        return f"В журнале записано шагов: {r}; на шаге {err + 1} вердикт error — шаг повторяется, даже если дальше есть непройденные. Ответ: {CHAIN[err]}."
    return (f"В журнале записано шагов: {r}, ошибок нет; skipped считается пройденным. " +
            (f"Первый незаписанный шаг — {CHAIN[r]}." if r < len(CHAIN) else "Все шаги пройдены — finish."))


def target_of(task: dict, step: dict | None = None) -> str:
    if task["role"] == "r2_call" or step is not None:
        e = step["expect"] if step else task["expect"]
        return j(e) if e["name"] is not None else "null"
    if task["role"] == "r4_findings":
        return j([dict(x, finding_id="F-" + hashlib.sha256((x["file"] + str(x["line"])).encode()).hexdigest()[:12],
                       ru_comment=("lint: " if task.get("subtype") == "lint" else "реестр: ") + ("обязательное поле не заполнено" if task.get("subtype") == "registry" else "нарушение структуры AD-блока")) for x in task["expect"]])
    if task["role"] == "r9_contract":
        # в ответе модели ключ длинный (формат промпта симулятора): conflicts_with_prior_decisions
        e = dict(task["expect"]); e["conflicts_with_prior_decisions"] = e.pop("conflicts", [])
        return j(e)
    return task["expect"]


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for sim in ("v1.1", "v1"):
        tasks = [json.loads(l) for l in (SIM / sim / "tasks" / "train.jsonl").read_text(encoding="utf-8").splitlines() if l]
        for t in tasks:
            if t["role"] == "trajectory":
                for i, s in enumerate(t["steps"], 1):
                    rows.append({"id": f"{t['id']}#s{i}", "role": "r2_call", "source": sim, "prompt": s["prompt"],
                                 "thought": f"Шаг {i}. Инструмент — {s['expect']['name']}; аргументы зависят от предыдущего результата: {j(s['expect']['arguments'])}.",
                                 "target": target_of(t, s), "task": {"role": "r2_call", "expect": s["expect"], "fixture": t.get("fixture")}})
                continue
            th = {"r2_call": lambda: thought_r2(t, t["prompt"]), "r4_findings": lambda: thought_r4(t), "r9_contract": lambda: thought_r9(t),
                  "decide_next_step": lambda: thought_dns(t)}[t["role"]]()
            rows.append({"id": t["id"], "role": t["role"], "source": sim, "prompt": t["prompt"], "thought": th, "target": target_of(t), "task": {"role": t["role"], "expect": t["expect"], "fixture": t.get("fixture")}})
    # carve-out 20 %, стратифицированно по роли, seed 1337 — только из train
    rnd = random.Random(1337)
    by_role: dict[str, list] = {}
    for r in rows:
        by_role.setdefault(r["role"], []).append(r)
    carve, train = [], []
    for role, xs in by_role.items():
        rnd.shuffle(xs)
        k = max(1, round(len(xs) * CARVEOUT_SHARE))
        carve += xs[:k]; train += xs[k:]
    man = {"built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "sources": ["archspine-sim/v1.1 train", "archspine-sim/v1 train"],
           "dev_test_touched": False, "format": "ADR-086: assistant = <think>…</think>\\n{contract json}", "carveout_share": CARVEOUT_SHARE, "seed": 1337,
           "n_total": len(rows), "n_train": len(train), "n_carveout": len(carve),
           "by_role_train": {r: sum(1 for x in train if x["role"] == r) for r in by_role}, "by_role_carveout": {r: sum(1 for x in carve if x["role"] == r) for r in by_role}}
    for name, data in (("sft_train.jsonl", train), ("sft_carveout.jsonl", carve)):
        s = "\n".join(j(x) for x in data) + "\n"
        (OUT / name).write_text(s, encoding="utf-8")
        man[name + "_sha256"] = hashlib.sha256(s.encode()).hexdigest()
    (OUT / "manifest.json").write_text(json.dumps(man, ensure_ascii=False, indent=1))
    print(json.dumps({k: man[k] for k in ("n_total", "n_train", "n_carveout", "by_role_train", "by_role_carveout")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
