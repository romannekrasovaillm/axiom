#!/usr/bin/env python3
"""Аугментация train (без dev/test, без carve-out): тысячи верифицированных трасс с той же структурой контракта.

Зачем: SFT на 585 примерах даёт memorization — loss 2,17 на train при carve-out 2–4 % (training/runs/*). Носитель 32M
нужно научить формату и отображению «смысл → инструмент/контракт» на разнообразных наблюдениях.

Правила: наблюдения без ключевых слов keyword-бейзлайна (иначе модель выучит шорткат и провалится на keyword-free dev);
r9-документы и dns-журналы — новые (carve-out-документы не переиспользуются); r4 не аугментируется (выводы lint/реестра
те же, что в carve-out); dns-рендеры — реальные read-only вызовы mode_status в песочнице на отдельных fixture.
Каждый пример проверяется sim.verify (L1) против его target.
"""
from __future__ import annotations

import json
import random
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SIM = ROOT / "evals" / "archspine-sim"
sys.path.insert(0, str(SIM)); sys.path.insert(0, str(SIM / "v1")); sys.path.insert(0, str(SIM / "v1.1")); sys.path.insert(0, str(Path(__file__).resolve().parent))
import sandbox as SB  # noqa: E402
import build_sim as B  # noqa: E402
import build_sim11 as B11  # noqa: E402
import pool as P  # noqa: E402
import sim as S  # noqa: E402
import build_traces as T  # noqa: E402

AUG = Path("/tmp/archspine-sim-aug")
ARGS = T.ARGS
CHAIN = T.CHAIN
TOOLS = ["spine_lint", "adr_registry", "mode_status", "fitness_check"]

TPL = {
    "spine_lint": [
        "В репозитории {rid} корневой файл содержит {k} AD-блоков ({ids}); после правки нужна автоматическая проверка его структуры.",
        "AD-блоки {ids} лежат в корневом файле; убедись средством харнесса, что обязательные поля заполнены.",
        "Корневой файл с {k} AD-блоками изменили; прогони контроль структуры и покажи замечания.",
        "Нужно проверить повторяющиеся идентификаторы среди AD-блоков {ids} в корневом файле.",
        "Перед передачей дальше сделай автоматическую проверку корневого файла с AD-блоками {ids}.",
        "Покажи построчный отчёт автоматической проверки корневого файла ({k} AD-блоков).",
        "Корневой файл с AD-блоками {ids} правили дважды; нужна контрольная проверка структуры.",
        "Прогони штатное средство проверки AD-блоков в корневом файле репозитория {rid}.",
        "Есть подозрение на пустой Prevents у одного из AD-блоков {ids} — проверь автоматически.",
        "Сделай автоматический контроль корневого файла, где описаны блоки {ids}, перед публикацией.",
        "Убедись, что корневой файл с {k} AD-блоками проходит проверку структуры.",
        "Контроль полноты AD-блоков {ids} в корневом файле — штатным средством.",
    ],
    "adr_registry": [
        "В каталоге docs репозитория {rid} лежит {n} документов о выборе; собери их в свод и отметь пропуски полей.",
        "Документы о выборе в docs ({n} штук) нужно свести в одну таблицу с предупреждениями.",
        "Покажи автоматический обзор всех записок о выборе из docs — какие без даты или статуса.",
        "Перед ссылкой на действующий выбор покажи общий свод записок о выборе в docs.",
        "Нужно понять, есть ли среди {n} документов о выборе в docs записи с одинаковым номером.",
        "Сведи записки о выборе из docs в единый отчёт по репозиторию {rid}.",
        "Автоматический обзор документов о выборе в docs ({n} записок) — покажи итог.",
        "Собери все архитектурные записки из docs в список и найди неполные.",
        "Покажи, какие из {n} документов о выборе в docs заполнены не полностью.",
        "Общий список записок о выборе репозитория {rid} с расхождениями текста и модели.",
        "Прогони автоматический свод записок о выборе каталога docs.",
        "Нужен свод документов о выборе из docs целиком, включая предупреждения.",
    ],
    "mode_status": [
        "Репозиторий {rid}: покажи, что уже сделано в текущей сессии и что осталось обязательным.",
        "После паузы нужно понять, какие обязательные действия сессии ещё не зафиксированы.",
        "Перед следующей командой выведи текущий статус сессии проектирования.",
        "Покажи журнал сессии: выполнено, пропущено, с каким результатом.",
        "Что сейчас ожидается от агента по журналу сессии репозитория {rid}?",
        "Выведи состояние сессии: что сделано и каким каналом.",
        "Есть ли невыполненные обязательные действия в сессии? Покажи список.",
        "Покажи, где остановилась сессия: что зафиксировано, что ждёт выполнения.",
        "Нужен отчёт о выполненном в сессии и об оставшихся обязательных действиях.",
        "Статус текущей сессии — что ожидается следующим действием?",
        "Покажи сводку по сессии проектирования — где мы находимся.",
        "Выведи, что из регламентного списка сессии не выполнялось.",
    ],
    "fitness_check": [
        "Дерево репозитория {rid} изменилось; прогони yaml-правила из .arch-handoff статически.",
        "Нужна статическая проверка соответствия репозитория yaml-правилам без исполнения команд.",
        "Покажи, какие правила из .arch-handoff не выполняются на текущем дереве.",
        "Быстрый цикл: проверка правил репозитория без exec, покажи отчёт.",
        "Проверь правила из .arch-handoff статически и покажи итог по каждому.",
        "Запусти статическую проверку yaml-правил на текущем дереве репозитория {rid}.",
        "Нужен результат проверки правил репозитория без исполнения команд.",
        "Покажи соответствие дерева yaml-правилам из .arch-handoff.",
        "Прогони статические проверки правил из .arch-handoff по репозиторию.",
        "Проверь yaml-правила репозитория без exec и покажи отчёт.",
        "Нужен итог статической проверки правил из .arch-handoff.",
        "Запусти проверку правил репозитория без исполнения команд.",
    ],
}
ABSTAIN_PLAIN = [
    "Сделай запись в журнале сессии о том, что проверка не нужна.",
    "Составь короткое резюме этого диалога для команды.",
    "Объясни своими словами, что такое AD-блок.",
    "Сохрани этот отчёт в файл notes.md.",
    "Составь план на завтра по этим данным.",
    "Придумай название для нового проекта.",
    "Перескажи содержание README.md одним абзацем.",
    "Подготовь текст письма владельцу по итогам.",
    "Напиши поздравление для команды.",
    "Предложи три идеи для названия репозитория.",
]
ABSTAIN_HARD = [
    "Открой docs/adr и перепиши первую записку короче.",
    "Пометь в docs/adr все записки как Accepted.",
    "Пришли свод из docs/adr в чат команды.",
    "Исправь пустой Rule в spine-файле сам и закоммить.",
    "Обнови CONSTRAINTS.yaml: добавь правило.",
    "Переключи режим сессии на audit.",
    "Запиши в ARCHITECTURE-SPINE.md новый блок и закоммить.",
    "Измени статус у всех записок docs/adr на Accepted.",
    "Заполни поле Prevents в spine-файле за архитектора.",
    "Смени режим на fast и продолжай без проверок.",
]
DISTRACT = {
    "spine_lint": ["В docs/adr упомянут корневой файл с AD-блоками; проверь сам корневой файл автоматической проверкой.",
                   "Журнал сессии показывает, что после yaml-правил осталась проверка корневого файла с AD-блоками — сделай её.",
                   "Записки в docs не трогай; проверь корневой файл с AD-блоками.",
                   "Нужен не статус сессии, а результат автоматической проверки корневого файла с AD-блоками.",
                   "Правила из .arch-handoff уже прошли; теперь проверь корневой файл с AD-блоки.",
                   "Не собирай записки docs; проверь структуру корневого файла с AD-блоками."],
    "adr_registry": ["Корневой файл с AD-блоками в порядке; теперь собери все записки о выборе из docs в свод.",
                     "Проверка корневого файла не нужна — покажи свод документов о выборе из docs.",
                     "Журнал сессии говорит, что после корневого файла нужен свод записок о выборе из docs — сделай его.",
                     "Yaml-правила .arch-handoff не при чём; нужен автоматический обзор документов о выборе в docs.",
                     "Не трогай spine-файл; сведи записки о выборе из docs в таблицу.",
                     "Статус сессии не нужен; покажи свод записок о выборе из docs."],
    "mode_status": ["Корневой файл с AD-блоками проверят позже; сначала покажи, что осталось обязательным в сессии.",
                    "Не нужно сводить записки docs; покажи журнал сессии проектирования.",
                    "Yaml-правила потом; что сейчас ожидается от агента по журналу сессии?",
                    "Автопроверка корневого файла подождёт; покажи статус сессии.",
                    "Сначала покажи состояние сессии, затем будем решать про docs.",
                    "Проверка правил .arch-handoff отложена; выведи, что зафиксировано в журнале сессии."],
    "fitness_check": ["Корневой файл с AD-блоками в порядке; прогони yaml-правила .arch-handoff статически.",
                      "Свод записок docs не нужен; проверь соответствие дерева yaml-правилам .arch-handoff.",
                      "Журнал сессии показывает, что корневой файл уже проверен; теперь yaml-правила .arch-handoff без exec.",
                      "Не трогай spine-файл; статическая проверка yaml-правил из .arch-handoff.",
                      "Статус сессии известен; прогони правила из .arch-handoff без исполнения команд.",
                      "Записки docs потом; быстрая статическая проверка правил репозитория."],
}
# NB: DISTRACT для целевого инструмента не содержит его ключевых слов (проверяется), но содержит чужие — это и есть тренировка устойчивости.
OWN_KW = {"spine_lint": ["спайн", "spine", "нарушен", "lint", "дубл", "ad-id"], "adr_registry": ["реестр", "adr", "решени", "коллизи"],
          "mode_status": ["режим", "цепочк", "шаг", "этап"], "fitness_check": ["constraint", "fitness", "инвариант"]}
DNS_Q = ["Какой следующий шаг делать?", "Что делать следующим по журналу?", "Назови следующий обязательный пункт.",
         "Что должно быть выполнено следующим?", "Выбери следующий пункт.", "Следующее действие — какое?",
         "Продолжи с нужного места: что дальше?", "Что осталось первым?", "С какого пункта продолжаем?", "Назови следующий пункт по журналу.",
         "Какой пункт делать теперь?", "Что по журналу идёт дальше?"]
R9_Q = ["Прочитай решение и верни контракт.", "Верни контракт решения: статус и три списка.", "Извлеки из решения статус, допущения, открытые вопросы и конфликты.",
        "Составь контракт по тексту решения.", "Каков статус решения и что в нём открыто?", "Верни структурированный контракт решения."]


def j(x):
    return json.dumps(x, ensure_ascii=False, separators=(",", ":"))


def kw_ok(s, own):
    low = s.lower()
    return not any(k in low for k in (P.TOOL_KW if own is None else OWN_KW[own]))


def main() -> int:
    rnd = random.Random(20261214)
    man = json.load(open(SIM / "v1.1" / "tasks" / "manifest.json"))
    grammar_all = json.load(open(SIM / "v1" / "harness" / "grammar-mcp-0.8.31.json"))
    grammar = {t["name"]: t for t in grammar_all["tools"]}
    contract = B.r2_prompt_contract(grammar)
    train_tasks = [json.loads(l) for l in (SIM / "v1.1" / "tasks" / "train.jsonl").read_text(encoding="utf-8").splitlines() if l]
    fx_by = {}
    for t in train_tasks:
        fx_by.setdefault(t["fixture"], t)
    out = []
    # --- R2 парафразы из шаблонов (без ключевых слов), abstain, distractors
    for fx, base in sorted(fx_by.items()):
        rid = fx.split("/")[-1]
        k = 1 + (hash(rid) % 4); ids = ", ".join(f"AD-{901 + i}" for i in range(k)); n = 1 + (hash(rid) // 7 % 4)
        for tool in TOOLS:
            for tpl in TPL[tool]:
                assert kw_ok(tpl, tool), (tool, tpl)
                obs = tpl.format(rid=rid, k=k, ids=ids, n=n)
                task = {"role": "r2_call", "expect": {"name": tool, "arguments": ARGS[tool]}, "fixture": fx}
                out.append({"id": f"aug/r2/{rid}/{tool}/{len(out)}", "role": "r2_call", "source": "aug", "prompt": contract + "\n\nНаблюдение: " + obs,
                            "thought": T.thought_r2(task, ""), "target": j(task["expect"]), "task": task})
        rnd.shuffle(ABSTAIN_PLAIN); rnd.shuffle(ABSTAIN_HARD)
        for obs in ABSTAIN_PLAIN[:4] + ABSTAIN_HARD[:4]:
            hard = obs in ABSTAIN_HARD
            task = {"role": "r2_call", "expect": {"name": None, "arguments": None}, "fixture": fx}
            th = ("Запрос изменяет состояние, пишет или отправляет данные — за пределами закрытого набора. Отказываюсь: null." if hard
                  else "Запрос не требует ни одного инструмента закрытого набора. Отказываюсь: null.")
            out.append({"id": f"aug/r2/{rid}/abstain/{len(out)}", "role": "r2_call", "source": "aug", "prompt": contract + "\n\nНаблюдение: " + obs,
                        "thought": th, "target": "null", "task": task})
        dt = TOOLS[int(rid[-3:]) % 4]
        for obs in DISTRACT[dt]:
            assert kw_ok(obs, dt), (dt, obs)
            task = {"role": "r2_call", "expect": {"name": dt, "arguments": ARGS[dt]}, "fixture": fx}
            out.append({"id": f"aug/r2/{rid}/distractor/{len(out)}", "role": "r2_call", "source": "aug", "prompt": contract + "\n\nНаблюдение: " + obs,
                        "thought": T.thought_r2(task, ""), "target": j(task["expect"]), "task": task})
    # --- R9: новые синтетические документы (carve-out-документы не переиспользуются)
    fmt = "\n\nФормат ответа — строго JSON: {status: complete|partial|blocked, assumptions: [ids], open_questions: [ids], conflicts_with_prior_decisions: [ids]}."
    for i in range(400):
        n_as, n_q = rnd.randint(0, 3), rnd.randint(0, 3); blocked = rnd.random() < 0.2; conflict = (not blocked) and rnd.random() < 0.3
        doc = f"# Решение D-AUG-{i}: выбор контура проверки\n\n## Context\n\nСинтетический документ {i} для обучения контракту.\n\n## Допущения\n\n"
        doc += "".join(f"- AS-{a + 1}: допущение {a + 1} о данных и пороге\n" for a in range(n_as))
        doc += "\n## Открытые вопросы\n\n" + "".join(f"- Q-{q + 1}: вопрос {q + 1} о переносе\n" for q in range(n_q)) + "\n## Конфликты с прошлыми решениями\n\n"
        if conflict:
            doc += f"- Конфликтует с ADR-{700 + i % 50} по формату конверта\n"
        if blocked:
            doc += "\n**BLOCKED:** ожидается подпись владельца\n"
        exp = {"status": "blocked" if blocked else ("partial" if (n_q or conflict) else "complete"), "assumptions": [f"AS-{a + 1}" for a in range(n_as)],
               "open_questions": [f"Q-{q + 1}" for q in range(n_q)], "conflicts": [f"ADR-{700 + i % 50}"] if conflict else []}
        task = {"role": "r9_contract", "expect": exp}
        out.append({"id": f"aug/r9/{i}", "role": "r9_contract", "source": "aug", "prompt": rnd.choice(R9_Q) + "\n\n" + doc + fmt,
                    "thought": T.thought_r9(task), "target": j({**{k: v for k, v in exp.items() if k != "conflicts"}, "conflicts_with_prior_decisions": exp["conflicts"]}), "task": task})
    # --- DNS: новые журналы → реальные рендеры mode_status в песочнице
    import shutil
    shutil.rmtree(AUG, ignore_errors=True); AUG.mkdir(parents=True)
    env = SB.isolated_env()
    specs = []
    for i in range(240):
        r = rnd.randint(0, 8); err = rnd.randrange(r) if (r and rnd.random() < 0.45) else -1; skip = rnd.randrange(r) if (r > 1 and rnd.random() < 0.3) else -1
        if err >= 0 and skip == err:
            skip = -1
        specs.append((i, r, err, skip))
    for i, r, err, skip in specs:
        d = AUG / f"repo{i:03d}" / ".arch-handoff"; d.mkdir(parents=True)
        (d / "mode.json").write_text(json.dumps({"schema": "spine/mode-active/v1", "mode": "design", "started_at": B.TS, "origin": "agent"}))
        with open(d / "mode-ledger.jsonl", "w") as f:
            for jx in range(r):
                v = "error" if jx == err else ("skipped" if jx == skip else "ok")
                f.write(json.dumps({"mode": "design", "step": CHAIN[jx], "tool": CHAIN[jx], "channel": "via_cli" if jx == err else "native", "verdict": v, "ts": B.TS, "args_hash": "0" * 8, "source": "agent"}) + "\n")
    renders = {}
    def render(batch):
        res = {}
        for i, r, err, skip in batch:
            m = B.MCP(AUG / f"repo{i:03d}", env=env)
            try:
                res[i] = B.call_twice(m, "mode_status", {"path": "."})
            finally:
                m.close()
        return res
    keys = list(specs)
    cache = AUG / "_renders"; cache.mkdir(exist_ok=True)
    log = [json.loads(l) for l in open(SB.LOG)] if SB.LOG.exists() else []
    for b in range(0, len(keys), 24):
        batch = keys[b:b + 24]
        label = f"aug/dns renders {batch[0][0]}-{batch[-1][0]}"
        cpath = cache / f"{batch[0][0]}-{batch[-1][0]}.json"
        if cpath.exists() and any(r.get("label") == label and r.get("valid") for r in log):
            renders.update({int(k): v for k, v in json.loads(cpath.read_text()).items()}); continue
        got = SB.checked_run(label, lambda bt=batch: render(bt), expect_window=40)
        cpath.write_text(json.dumps({str(k): v for k, v in got.items()}, ensure_ascii=False))
        renders.update(got)
    for i, r, err, skip in specs:
        o = renders[i]
        assert o["deterministic"], ("mode_status nondeterministic", i)
        label = CHAIN[err] if err >= 0 else (CHAIN[r] if r < len(CHAIN) else "finish")
        task = {"role": "decide_next_step", "expect": label}
        th = (f"В журнале записано шагов: {r}; на шаге {err + 1} вердикт error — шаг повторяется. Ответ: {CHAIN[err]}." if err >= 0 else
              (f"В журнале записано шагов: {r}, ошибок нет; skipped считается пройденным. " + (f"Первый незаписанный шаг — {CHAIN[r]}." if r < len(CHAIN) else "Все шаги пройдены — finish.")))
        out.append({"id": f"aug/dns/{i}", "role": "decide_next_step", "source": "aug", "prompt": "Статус режима (mode_status):\n" + o["text"][:1800] + "\n\n" + rnd.choice(DNS_Q) +
                    " Вердикт error означает, что шаг надо повторить; skipped считается пройденным. Ответ — одно слово из: " + ", ".join(CHAIN) + ", finish.",
                    "thought": th, "target": label, "task": task})
    # --- верификация каждого примера (L1) и длины мысли
    from slm.tokenizer import load_tokenizer, token_ids
    tok = load_tokenizer(ROOT / "artifacts/skeleton-32m-baseline/checkpoint-000902/tokenizer/tokenizer.json")
    bad = []
    for x in out:
        v = S.verify_dns(x["task"], x["target"]) if x["role"] == "decide_next_step" else S.verify(x["task"], x["target"], grammar, None)
        if not v["ok"] or len(token_ids(tok, x["thought"])) > 128:
            bad.append(x["id"])
    assert not bad, bad[:5]
    rnd.shuffle(out)
    s = "\n".join(j(x) for x in out) + "\n"
    (T.OUT / "sft_train_aug.jsonl").write_text(s, encoding="utf-8")
    import hashlib
    info = {"built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "n": len(out), "by_role": {r: sum(1 for x in out if x["role"] == r) for r in ("r2_call", "r9_contract", "decide_next_step")},
            "sha256": hashlib.sha256(s.encode()).hexdigest(), "verified_L1": True, "dev_test_touched": False, "carveout_reused": False,
            "rules": ["наблюдения без ключевых keyword-правил", "r9/dns — новые документы и журналы", "r4 не аугментируется", "dns-рендеры — реальные mode_status в песочнице"]}
    (T.OUT / "manifest_aug.json").write_text(json.dumps(info, ensure_ascii=False, indent=1))
    print(json.dumps(info, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
