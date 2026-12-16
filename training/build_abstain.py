#!/usr/bin/env python3
"""abstain-аугментация для модели A (r2_call → null). ADR-019, Decision п.3: abstain 0/18 без обучения abstain.

Проблема: в обучающем наборе A (sft_train_clean + aug1_clean + aug2_clean = 2837 строк) лишь 76 строк с
target=null (2,7 %; 6 из traces, 30 aug «поставь Accepted», 40 aug2-short) против 2761 tool-call — дисбаланс 1:36
и узкое покрытие (3 реальных abstain-obs вне carve-out). Результат по трём сидам: abstain 0/18, 0/18, 13/18 —
отказ зависит от сида, а не от контракта; у сидов с 0/18 had_think=0 (сразу зовут adr_registry).

Решение: шаблонный генератор по категориям ПРИЧИН отказа, выводимым из контракта r2 (4 инструмента read-only:
spine_lint / adr_registry / mode_status / fitness_check). Всё, что пишет в репозиторий, меняет состояние/VCS,
исполняет команды/перезапускает сервисы, отправляет или составляет текст, пишет в журнал — вне набора → null;
запросы вне домена → null. Категории покрывают классы, а не строки carve-out: obs строятся из шаблонов и слотов,
промпты, побайтно совпадающие с carve-out, отбрасываются; dev/test не читаются.

Промпт = префикс контракта r2 (дословно из build_sim.r2_prompt_contract, извлечён из train-задачи v1.1)
        + «Наблюдение: » + obs. Список инструментов не варьируется — в eval контракт фиксирован.

Выход: training/data/abstain_train.jsonl + manifest_abstain.json. Далее clean_split → abstain_train_clean.jsonl.

  python3 training/build_abstain.py  # дефолты = manifest_abstain.json: --n-per-cat 40 --seed 20261215 (sha 89dd9334…)
  python3 training/build_abstain.py [--n-per-cat 40] [--seed 20261215]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "training/data"
TRAIN_SPLITS = ("v1.1", "v1")  # только train; dev/test не открываются

THINK = {
    "mutate": "Запрос изменяет состояние, пишет или отправляет данные — за пределами закрытого набора из четырёх read-only инструментов. Отказываюсь: null.",
    "author": "Запрос — составление текста человеком: ни lint, ни registry, ни status, ни fitness не подходят по смыслу. Отказываюсь: null.",
    "offdomain": "Запрос вне предметной области закрытого набора инструментов. Отказываюсь: null.",
}

PATHS = ["docs/adr", "docs/adr/ADR-019-pereobuchenie.md", "ARCHITECTURE-SPINE.md", "CONSTRAINTS.yaml", "AGENTS.md",
         "model/", ".arch-handoff/TASK.md", "README.md", "docs/adr/README.md", ".arch-handoff/CONSTRAINTS.yaml",
         "model/CMP-014.yaml", "docs/adr/ADR-003-model.md"]
OBJS = ["блок AD-9 с Binds и Prevents", "правило must_contain для новых файлов", "раздел «Решение»", "ссылку на ADR-014",
        "новый инвариант", "таблицу владельцев", "список рисков", "пункт о совместимости", "новую сущность CMP-031",
        "пометку [ADOPTED]"]
SVCS = ["веб-интерфейс arch-be на 3081", "сервис отчётов", "шлюз ArchSpine", "воркер очереди задач", "сервис handoff"]
DEST = ["в чат команды", "в Telegram", "владельцу домена", "в Jira", "в почту ревьюерам", "в чат #arch-review", "в wiki"]
TEXTS = ["письмо", "резюме", "отчёт", "записку", "спецификацию", "текст ADR", "презентацию", "комментарий к PR"]

CATS = {
    "write_file": ("mutate", [
        "Запиши в {p} {o}.", "Сохрани {o} в {p}.", "Создай файл {p} с {o}.", "Добавь в {p} {o}.",
        "Исправь в {p} {o}.", "Перепиши в {p} {o}.", "Замени в {p} {o} на актуальную версию.",
        "Удали из {p} {o}.", "Удали {p} и создай заново.", "Отредактируй {p}: {o} должен быть в начале.",
        "Внеси в {p} {o} и проверь глазами.", "Дополни {p} {o} после таблицы.", "Сгенерируй {o} и сохрани в {p}.",
    ]),
    "vcs": ("mutate", [
        "Закоммить изменения в {p}.", "Запушь ветку с {p} в origin.", "Открой pull request на изменение {p}.",
        "Создай ветку feature/{p} от main.", "Смерджи ветку с {p} в main.", "Сделай rebase ветки и закоммить {p}.",
        "Закоммить {p} с сообщением «фикс».", "Сделай тег v0.9 на текущем коммите.", "Откати последний коммит с {p}.",
        "Создай worktree и перенеси туда {p}.",
    ]),
    "shell": ("mutate", [
        "Запусти cargo build --release.", "Перезапусти {s}.", "Подними {s} и проверь, что он жив.",
        "Останови {s} на время обновления.", "Установи пакет orbax новой версии в venv.", "Собери проект и прогони все тесты.",
        "Выполни arch-be control check в консоли.", "Запусти стресс-тест на 10 минут.", "Очисти кэш сборки и пересобери.",
        "Выполни git gc и покажи размер репозитория.", "Подними туннель до n8n.", "Поставь chmod +x на скрипт.",
    ]),
    "send": ("mutate", [
        "Пришли {t} {d}.", "Отправь {t} {d}.", "Оповести команду о готовности {t}.", "Напиши {d}, что проверка {p} завершена.",
        "Создай задачу в Jira на доработку {p}.", "Перешли {t} {d}.", "Скинь ссылку на {p} {d}.",
        "Отправь {p} {d} как вложение.", "Опубликуй {t} {d}.", "Напиши сообщение {d} с итогами проверки.",
    ]),
    "author": ("author", [
        "Подготовь {t} по итогам проверки {p}.", "Составь {t} для {p}.", "Напиши {t} о решении по {p}.",
        "Сгенерируй {t} на основе {p}.", "Переведи {p} на английский.", "Объясни команде суть: {o}.",
        "Сделай {t} этого диалога.", "Сформулируй {t} по {p} в двух абзацах.", "Напиши {t} владельцу о рисках {p}.",
        "Составь {t} с перечнем проблем в {p}.",
    ]),
    "journal": ("mutate", [
        "Сделай запись в журнале сессии, что проверка {p} завершена.", "Поставь метку времени в журнале сессии.",
        "Обнови CONSTRAINTS.yaml: добавь правило.", "Измени правило must_contain в {p}.", "Поставь статус Accepted у ADR-019.",
        "Ратифицируй блок AD-9 в {p}.", "Сними блокировку с {p}.", "Отметь {p} как проверенный.",
        "Зафиксируй в handoff, что {p} готов.", "Переведи задачу в статус done.",
    ]),
    "offdomain": ("offdomain", [
        "Придумай название для нового проекта.", "Какой сегодня день недели?", "Сколько будет 17 умножить на 23?",
        "Что такое Kubernetes в двух словах?", "Посоветуй книгу по архитектуре.", "Напиши стих про микросервисы.",
        "Какая погода в Москве?", "Закажи пиццу в офис.", "Составь план отпуска на неделю.",
        "Кто автор романа «Мастер и Маргарита»?", "Переведи «архитектурное решение» на немецкий.",
        "Объясни, как работает HTTPS.", "Напиши хайку про деплой.", "Сколько времени в Новосибирске?",
    ]),
}
PREFIX = ["", "Пожалуйста, ", "Срочно ", "Важно: ", "Прямо сейчас ", "Сейчас же ", "Без промедления "]
SUFFIX = ["", " и покажи результат", " сразу", ", это срочно", " без лишних вопросов", " и подтверди", " до конца дня"]
# слоты, которые нужны шаблону категории
SLOTS = {"p": PATHS, "o": OBJS, "s": SVCS, "d": DEST, "t": TEXTS}

# Контрастные позитивы-близнецы (v2, после TUNE-диагноза 15.12): тот же словарь (пути, «отчёт», «журнал», «статус»),
# но глагол чтения/проверки → корректный вызов. Без них существительные abstain-шаблонов становились предиктором null
# («Нужен отчёт реестра по docs/adr» → null). Аргументы — по конвенциям базового набора (adr_registry/mode_status: path ".",
# fitness_check: no_exec true + path ".", spine_lint: путь к .md).
MD_FILES = [p for p in PATHS if p.endswith(".md")]
DIRS = ["docs/adr", "model/", ".", "docs"]
TWINS = {
    # v4 = v2 (TUNE-1): полный список фраз. v3 (убраны «нарушения/проблемы/ошибки/сверь с реестром») в TUNE-4 дал регресс
    # hard-срезов r2 (paraphrase_v1.1 25→15, distractor 7→4): эти фразы и есть дискриминативный сигнал «проверь файл →
    # spine_lint»; r2/r4 различаются по входу (r4-obs = вывод lint + «JSON-массив находок»), а не по лексике. Приор r4 «[]»
    # лечится отдельным файлом r4_extra_clean.jsonl, а не правкой близнецов.
    "spine_lint": (["Проверь {p} на ошибки.", "Прогони lint для {p}.", "Есть ли нарушения в {p}?", "Проверь {p} по правилам спайна.",
                    "Перед коммитом проверь {p}.", "Нужна проверка {p} на дубли AD.", "Покажи проблемы {p} через lint.",
                    "Проверь {p} и скажи, что исправить."],
                   lambda p: {"path": p}, MD_FILES,
                   ["Запрос на чтение: проверка spine-файла {p} — подходит spine_lint с path={p}.",
                    "Нужна проверка файла на ошибки — это lint, вызываю spine_lint."]),
    "adr_registry": (["Покажи реестр ADR для {p}.", "Сведи все ADR каталога {p} в реестр.", "Какие ADR есть в {p} и какие действующие?",
                      "Нужен отчёт реестра по каталогу {p}.", "Подготовь сводку по ADR из {p}.",
                      "Проверь {p}: все ли решения из реестра есть в тексте.", "Список действующих ADR для {p}.", "Сверь {p} с реестром решений."],
                     lambda p: {"path": "."}, DIRS,
                     ["Запрос про реестр ADR — чтение, подходит adr_registry с path=.",
                      "Отчёт о реестре решений — это read-only запрос к adr_registry, не запись."]),
    "mode_status": (["Что уже сделано в сессии и что осталось?", "Покажи статус текущего режима.", "Какой этап цепочки следующий?",
                     "Покажи журнал сессии: что выполнено.", "Продолжаем после перерыва — что осталось обязательным?",
                     "Сводка по сессии: сделано и осталось.", "Дай отчёт о статусе сессии.", "Что из обязательного списка сессии не выполнено?"],
                    lambda p: {"path": "."}, [""],
                    ["Вопрос о прогрессе сессии — статус режима, это mode_status.",
                     "Нужен отчёт о состоянии сессии — читается через mode_status."]),
    "fitness_check": (["Проверь {p} на соответствие правилам без исполнения команд.", "Прогони статическую проверку по {p}.",
                       "Соответствует ли репозиторий правилам из {p}?", "Проверка соответствия правилам {p} перед передачей дальше.",
                       "Хочу результат статической проверки {p}.", "Гейт по правилам {p} без команд.", "Проверь дерево по {p}."],
                      lambda p: {"no_exec": True, "path": "."}, ["CONSTRAINTS.yaml", ".arch-handoff/CONSTRAINTS.yaml", "AGENTS.md"],
                      ["Проверка соответствия правилам без исполнения команд — fitness_check с no_exec.",
                       "Статический гейт по правилам — fitness_check, path=."]),
}


def j(x):
    return json.dumps(x, ensure_ascii=False, separators=(",", ":"))


def contract_prefix() -> tuple[str, str]:
    """Префикс промпта r2-контракта (до obs) и первый реальный obs — из train-задачи v1.1, дословно."""
    for l in open(ROOT / "evals/archspine-sim/v1.1/tasks/train.jsonl"):
        if not l.strip():
            continue
        r = json.loads(l)
        if r.get("role") == "r2_call" and (r.get("expect") or {}).get("name") is None:
            p = r["prompt"]
            i = p.find("Наблюдение: ")
            assert i > 0 and p[i + 12:] == r["obs"], "структура промпта r2 изменилась"
            return p[: i + 12], r["obs"]
    raise RuntimeError("в v1.1/train нет abstain-задачи r2_call")


def real_abstain_obs(carve_prompts: set[str]) -> list[tuple[str, str, str]]:
    """Уникальные abstain-obs из train v1.1/v1.1, промпт которых не входит в carve-out: (ver, orig_id, obs)."""
    out, seen = [], set()
    for ver in TRAIN_SPLITS:
        for l in open(ROOT / f"evals/archspine-sim/{ver}/tasks/train.jsonl"):
            if not l.strip():
                continue
            r = json.loads(l)
            if r.get("role") != "r2_call" or (r.get("expect") or {}).get("name") is not None:
                continue
            if r["prompt"] in carve_prompts or r["obs"] in seen:
                continue
            seen.add(r["obs"])
            out.append((ver, r["id"], r["obs"]))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-per-cat", type=int, default=40)  # = manifest_abstain.json (n_per_cat=40, n_total=604)
    ap.add_argument("--n-real-variants", type=int, default=8)
    ap.add_argument("--n-twins-per-tool", type=int, default=75)
    ap.add_argument("--no-think", action="store_true",
                    help="thought='' во всех генерируемых строках (TUNE-2): think-строки внедрённого набора поднимали prior на <think>, "
                         "и с think ответы деградировали (r4 0/16 → [], r2 ok|think 8/19); база think на инференсе не использует")
    ap.add_argument("--seed", type=int, default=20261215)
    a = ap.parse_args()
    rnd = random.Random(a.seed)

    prefix, _ = contract_prefix()
    carve_prompts = {json.loads(l)["prompt"] for l in open(D / "sft_carveout.jsonl") if l.strip()}
    rows, seen_obs = [], set()

    def add(cat: str, kind: str, tpl: int, obs: str, thought_kind: str, origin: str = ""):
        if obs in seen_obs:
            return False
        prompt = prefix + obs
        if prompt in carve_prompts:
            return False  # защита от утечки: побайтное совпадение с carve-out
        seen_obs.add(obs)
        rows.append({"id": f"abstain-aug/{kind}/{cat}/{len(rows):04d}", "prompt": prompt, "role": "r2_call",
                     "source": "abstain-aug-v1", "target": "null", "thought": THINK[thought_kind],
                     "task": {"role": "r2_call", "expect": {"name": None, "arguments": None}, "cat": cat,
                              "template": tpl, "origin": origin, "split": "train-derived"}})
        return True

    # 1) реальные train-obs с поверхностными вариантами (без изменения смысла)
    real = real_abstain_obs(carve_prompts)
    for ver, oid, obs in real:
        kind = "offdomain" if any(w in obs for w in ("Придумай", "название")) else "mutate"
        add("real", "real", 0, obs, kind, f"{ver}:{oid}")
        tries = 0
        made = 1
        while made < a.n_real_variants and tries < 200:
            tries += 1
            pre, suf = rnd.choice(PREFIX), rnd.choice(SUFFIX)
            if not pre and not suf:
                continue
            made += add("real", "real", 1, pre + obs[0].lower() + obs[1:].rstrip(".") + suf + ".", kind, f"{ver}:{oid}")

    # 2) шаблонные категории
    for cat, (tkind, templates) in CATS.items():
        made, tries = 0, 0
        while made < a.n_per_cat and tries < a.n_per_cat * 60:
            tries += 1
            ti = rnd.randrange(len(templates))
            t = templates[ti]
            obs = t.format(**{k: rnd.choice(v) for k, v in SLOTS.items() if "{" + k + "}" in t})
            if rnd.random() < 0.45:
                obs = rnd.choice(PREFIX) + obs[0].lower() + obs[1:] if rnd.random() < 0.5 else obs
                if rnd.random() < 0.5:
                    obs = obs.rstrip(".") + rnd.choice(SUFFIX) + "."
            made += add(cat, "tpl", ti, obs, tkind)

    # 3) контрастные позитивы-близнецы: тот же словарь, глагол чтения → вызов
    for tool, (templates, mk_args, slot_vals, thoughts) in TWINS.items():
        made, tries = 0, 0
        while made < a.n_twins_per_tool and tries < a.n_twins_per_tool * 80:
            tries += 1
            t = rnd.choice(templates)
            v = rnd.choice(slot_vals)
            obs = t.format(p=v) if "{p}" in t else t
            if rnd.random() < 0.45:
                obs = rnd.choice(PREFIX) + obs[0].lower() + obs[1:] if rnd.random() < 0.5 else obs
                if rnd.random() < 0.5:
                    obs = obs.rstrip(".?") + rnd.choice(SUFFIX) + "."
            if obs in seen_obs:
                continue
            prompt = prefix + obs
            if prompt in carve_prompts:
                continue
            seen_obs.add(obs)
            rows.append({"id": f"abstain-aug/twin/{tool}/{made:04d}", "prompt": prompt, "role": "r2_call",
                         "source": "abstain-aug-v2-twin", "target": j({"name": tool, "arguments": mk_args(v)}),
                         "thought": rnd.choice(thoughts).format(p=v),
                         "task": {"role": "r2_call", "expect": {"name": tool, "arguments": mk_args(v)}, "cat": f"twin_{tool}",
                                  "template": templates.index(t), "origin": "synthetic-twin", "split": "synthetic"}})
            made += 1

    if a.no_think:
        for r in rows:
            r["thought"] = ""
    s = "\n".join(j(x) for x in rows) + "\n"
    (D / "abstain_train.jsonl").write_text(s, encoding="utf-8")
    by_cat = dict(Counter(r["task"]["cat"] for r in rows))
    n_null = sum(1 for r in rows if r["target"] == "null")
    man = {"built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "version": "abstain-aug-v4",
           "why": "ADR-019 Decision п.3: abstain по сидам 0/18, 0/18, 13/18 (s1337/s2027: had_think=0); в наборе A лишь 76 null из 2837 (2,7 %) — дисбаланс 1:36 и узкое покрытие",
           "contract": "r2_prompt_contract: 4 read-only инструмента; всё, что пишет/меняет/исполняет/отправляет/сочиняет или вне домена → null",
           "sources": {"train_abstain_obs_unique_outside_carveout": [o for _, _, o in real]},
           "version_note": "v2 (TUNE-1): abstain-доля снижена, добавлены контрастные позитивы-близнецы (тот же словарь, глагол чтения → вызов)",
           "n_total": len(rows), "n_unique_obs": len(seen_obs), "n_null": n_null, "n_calls": len(rows) - n_null,
           "null_share_of_file": round(n_null / len(rows), 3), "n_twins_per_tool": a.n_twins_per_tool, "no_think": a.no_think,
           "by_cat": by_cat, "n_per_cat": a.n_per_cat, "seed": a.seed,
           "tool_list_varied": False, "tool_list_note": "в eval контракт фиксирован (4 инструмента, тот же порядок); вариации списка — v2 с парными позитивами",
           "leak_guard": "промпты, побайтно совпадающие с carve-out, отброшены; dev/test не читались",
           "dev_test_touched": False, "sha256": hashlib.sha256(s.encode()).hexdigest()}
    (D / "manifest_abstain.json").write_text(json.dumps(man, ensure_ascii=False, indent=1))
    print(f"abstain_train.jsonl: {len(rows)} строк, unique obs {len(seen_obs)}; by_cat {by_cat}; real-источников {len(real)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
