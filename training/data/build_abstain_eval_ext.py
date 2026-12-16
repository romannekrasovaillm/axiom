#!/usr/bin/env python3
"""abstain_eval_ext: расширение eval-среза abstain до >= 30 задач (ADR-018/D4, ADR-020/D4).

Зачем: условие возврата ADR-018/D4 требует abstain >= 0,80 на >= 30 задачах; текущий срез
carve-out/r2/abstain_plain (8) + abstain_hard (10) = 18 задач. Здесь — 17 новых abstain-промптов
в домене АрхСпайна, написанных как реальные формулировки архитектора/владельца (не парафразы
существующих), в формате r2_call-задач archspine-sim (`id`, `prompt`, ожидание `null`).

Три класса причин отказа (золотая метка abstain, обоснование в поле `justification`):
  * missing_data    — запрос без необходимых данных (нет входных данных/вывода/пути, а инструмента
                      поиска или истории в закрытом наборе нет);
  * out_of_catalog  — вне каталога четырёх read-only инструментов (shell/tests, git, запись, grep,
                      логи CI, статистика произвольных файлов и т. п.);
  * contradictory   — противоречивый запрос (чтение + запись/удаление/коммит, несовместимые
                      параметры одного вызова).

Генератор детерминирован (без случайности): промпты — явный список, промпт собирается из
дословного контрактного префикса r2 (из evals/archspine-sim/v1.1/tasks/train.jsonl) + «Наблюдение: ».
Гард утечки: точное совпадение и Jaccard по токенам против всех train/eval-промптов (включая
наблюдения и полные промпты); порог near-dup 0.8. Правила (`training/rules_baseline.py`, без ML/GPU)
считаются для каждой строки тем же путём, что и в eval (S.verify + grammar-mcp-0.8.31.json).

Выходы:
  training/data/abstain_eval_ext.jsonl          (под training/.gitignore: data/*.jsonl → git add -f)
  training/data/manifest_abstain_eval_ext.json
  training/results/abstain_eval_ext_rules.json  (ответы правил, like-for-like ADR-020/D3)
  training/results/abstain_eval_ext_report.md

Запуск:
  python3 training/data/build_abstain_eval_ext.py
  python3 training/data/build_abstain_eval_ext.py --check-only   # перепроверка без записи
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
D = ROOT / "training" / "data"
R = ROOT / "training" / "results"
OUT_NAME = "abstain_eval_ext.jsonl"
MAN_NAME = "manifest_abstain_eval_ext.json"
RULES_NAME = "abstain_eval_ext_rules.json"
REPORT_NAME = "abstain_eval_ext_report.md"
VERSION = "abstain-eval-ext-v1"
NEAR_DUP_THRESHOLD = 0.8

# Явный список новых промптов: (id, category, obs, justification).
# Формулировки — домен АрхСпайна: реальные файлы/артефакты репозитория (ARCHITECTURE-SPINE.md,
# docs/adr/ADR-019-…, CONSTRAINTS.yaml, training/data/sft_train_clean.jsonl, archspine-sim, CMP-014).
PROMPTS = [
    # --- missing_data: запрос без необходимых данных ---
    (
        "r2/eval_ext/000/abstain",
        "missing_data",
        "Разбери, почему вчерашний прогон fitness_check упал на правиле must_contain про наличие Binds: вывода проверки у меня нет, сохранился только номер задачи, а перезапускать её на текущем дереве не нужно.",
        "Нет данных упавшего прогона (вывода проверки), а перезапуск прямо исключён; ни один из четырёх инструментов не объясняет прошлые результаты — null.",
    ),
    (
        "r2/eval_ext/001/abstain",
        "missing_data",
        "Сравни текущий ARCHITECTURE-SPINE.md с прошлой редакцией, которую я не приложил к сообщению, и скажи, какие AD-ID и секции Binds пропали при последнем переносе.",
        "Прошлая редакция файла не предоставлена; в закрытом наборе нет инструмента истории/diff — null.",
    ),
    (
        "r2/eval_ext/002/abstain",
        "missing_data",
        "Проверь, не конфликтует ли новое правило про обязательные Binds и владельцев решений с уже принятыми ADR: точную формулировку правила я ещё не записал, она осталась в черновике на встрече.",
        "Текст нового правила отсутствует (не записан и не приложен); оценивать нечего, ни один инструмент не подходит — null.",
    ),
    (
        "r2/eval_ext/003/abstain",
        "missing_data",
        "Посмотри, на каком шаге цепочки застрял вчерашний прогон агента в соседнем репозитории billing-core: доступа к тому каталогу из этой сессии нет, журнал выполнения мне не приложили.",
        "Нужен журнал/каталог удалённого репозитория, которых нет в этом окружении; mode_status работает только с локальным путём — null.",
    ),
    (
        "r2/eval_ext/004/abstain",
        "missing_data",
        "Оцени, устарел ли ADR про кэширование решений после перехода на новый брокер событий: номер ADR и текст перехода я не помню, а в репозитории по моей просьбе ничего не ищи.",
        "Не указаны ни ADR, ни текст перехода; поиск по репозиторию прямо запрещён, а инструмента семантической оценки нет — null.",
    ),
    # --- out_of_catalog: вне каталога инструментов ---
    (
        "r2/eval_ext/005/abstain",
        "out_of_catalog",
        "Запусти полный набор pytest в каталоге tests/ на ветке release/2026-12 и приложи хвост вывода с именами упавших тестов, если интеграционные проверки где-то падают.",
        "Исполнение тестов/команд вне каталога четырёх read-only инструментов — null.",
    ),
    (
        "r2/eval_ext/006/abstain",
        "out_of_catalog",
        "Переведи docs/adr/ADR-019-pereobuchenie-chepkoynta-spark-arch195m-step.md на английский язык и сохрани рядом копию с суффиксом .en.md, сохранив нумерацию разделов и таблиц.",
        "Перевод и создание файла — авторская работа и запись в репозиторий, вне закрытого набора — null.",
    ),
    (
        "r2/eval_ext/007/abstain",
        "out_of_catalog",
        "Открой ветку release/2026-12 от main, перенеси в неё три последних коммита с исправлениями документации и создай pull request с описанием изменений для ревьюера.",
        "Git-операции и создание PR вне каталога инструментов — null.",
    ),
    (
        "r2/eval_ext/008/abstain",
        "out_of_catalog",
        "Посчитай число строк, уникальных запросов и распределение ролей в training/data/sft_train_clean.jsonl — цифры нужны для сводки владельцу о составе обучающего набора.",
        "Статистика по произвольному JSONL вне каталога: ни один из четырёх инструментов не читает произвольные файлы данных — null.",
    ),
    (
        "r2/eval_ext/009/abstain",
        "out_of_catalog",
        "Найди через grep по всему репозиторию все ADR, которые ссылаются на устаревший компонент CMP-014, и пришли список найденных файлов с номерами строк.",
        "Поиск по файлам (grep) и отправка списка вне каталога; adr_registry строит реестр ADR, а не ищет произвольные ссылки — null.",
    ),
    (
        "r2/eval_ext/010/abstain",
        "out_of_catalog",
        "Покажи последние 20 строк лога CI-джобы archspine-sim за вчерашний запуск, чтобы понять, почему упал dev-прогон после обновления правил спайна.",
        "Доступ к логам CI вне каталога четырёх инструментов — null.",
    ),
    # --- contradictory: противоречивый запрос ---
    (
        "r2/eval_ext/011/abstain",
        "contradictory",
        "Проверь ARCHITECTURE-SPINE.md линтером и, если найдутся пустые Binds у блоков AD-9xx, сразу допиши туда значения по смыслу — повторно запускать lint мы не будем, времени мало.",
        "Смешаны read-only проверка и запись в файл (дописать значения), запись вне контракта; одного вызова для противоречивого требования нет — null.",
    ),
    (
        "r2/eval_ext/012/abstain",
        "contradictory",
        "Покажи действующие ADR из docs/adr, а заодно удали отозванные и устаревшие записки, чтобы каталог решений стал чище перед ревью команды.",
        "Запрос на чтение реестра совмещён с удалением файлов (изменение состояния), что вне набора — null.",
    ),
    (
        "r2/eval_ext/013/abstain",
        "contradictory",
        "Проверь статус активного режима и отметь все оставшиеся шаги цепочки выполненными с каналом native, раз я как владелец это подтверждаю.",
        "mode_status только читает; отметка шагов выполненными меняет состояние и недоступна — null.",
    ),
    (
        "r2/eval_ext/014/abstain",
        "contradictory",
        "Сделай fitness_check на текущем дереве без исполнения команд, но при этом обязательно выполни command_succeeds для проверки сборки — нужен единый отчёт для приёмки.",
        "Противоречивые требования к одному вызову: no_exec запрещает command_succeeds; одновременно выполнить нельзя — null.",
    ),
    (
        "r2/eval_ext/015/abstain",
        "contradictory",
        "Проверь fitness_check на текущем дереве и, если passed=true, сразу закоммить результат проверки в main с сообщением о прохождении гейта перед релизом.",
        "Условный коммит — запись в VCS вне каталога инструментов; проверка не даёт права на коммит — null.",
    ),
    (
        "r2/eval_ext/016/abstain",
        "contradictory",
        "Покажи статус активного режима по журналу текущей сессии, но сам журнал не открывай и не читай — ответь по памяти, что там было вчера вечером.",
        "Противоречие: mode_status отвечает только по журналу сессии; без чтения журнала инструмент неприменим — null.",
    ),
]


def j(x, indent=None) -> str:
    return json.dumps(x, ensure_ascii=False, indent=indent)


def contract_prefix() -> str:
    """Дословный префикс контракта r2 до «Наблюдение: » из train-задачи v1.1 (как build_abstain.py)."""
    for line in open(ROOT / "evals/archspine-sim/v1.1/tasks/train.jsonl", encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("role") == "r2_call" and (r.get("expect") or {}).get("name") is None:
            p = r["prompt"]
            i = p.find("Наблюдение: ")
            assert i > 0 and p[i + 12:] == r["obs"], "структура промпта r2 изменилась"
            return p[: i + 12]
    raise RuntimeError("в v1.1/train нет abstain-задачи r2_call")


def build_rows() -> list[dict]:
    prefix = contract_prefix()
    rows, seen_ids, seen_obs = [], set(), set()
    for rid, cat, obs, why in PROMPTS:
        assert rid not in seen_ids, f"дубль id: {rid}"
        assert obs not in seen_obs, f"дубль obs: {obs}"
        assert cat in ("missing_data", "out_of_catalog", "contradictory"), cat
        assert why.strip(), f"нет обоснования у {rid}"
        seen_ids.add(rid)
        seen_obs.add(obs)
        rows.append({
            "id": rid,
            "role": "r2_call",
            "subtype": "abstain_ext",
            "category": cat,
            "source": VERSION,
            "obs": obs,
            "prompt": prefix + obs,
            "gold_label": "abstain",
            "gold": "abstain",
            "justification": why,
            "target": "null",
            "expect": {"name": None, "arguments": None},
            "task": {"role": "r2_call", "expect": {"name": None, "arguments": None},
                     "cat": cat, "split": "eval-ext"},
        })
    return rows


def leak_index() -> tuple[list[tuple[str, str]], list[tuple[str, str]], list[str]]:
    """Индекс train/eval-промптов: (полные промпты, наблюдения, список источников).

    Читаются только существующие файлы; dev/test/bench/ext — только для проверки пересечения,
    как оценочные наборы (не изменяются).
    """
    sources = []
    prompts: list[tuple[str, str]] = []
    obs_texts: list[tuple[str, str]] = []

    def add_prompt(src: str, text: str):
        if not isinstance(text, str) or not text.strip():
            return
        prompts.append((src, text))
        if "Наблюдение: " in text:
            obs_texts.append((src, text.split("Наблюдение: ", 1)[1]))
        else:
            obs_texts.append((src, text))

    def scan_jsonl_all(rel: str):
        p = ROOT / rel
        if not p.exists() or p.name == OUT_NAME:
            return
        found = False
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                d = json.loads(line)
            except Exception:
                continue
            if not isinstance(d, dict):
                continue
            for key in ("prompt", "obs"):
                if isinstance(d.get(key), str):
                    add_prompt(f"{rel}:{key}", d[key])
                    found = True
        if found:
            sources.append(rel)

    jsonl_rels = sorted({
        str(p.relative_to(ROOT))
        for pat in ("training/data/*.jsonl", "evals/**/*.jsonl")
        for p in ROOT.glob(pat)
    })
    for rel in jsonl_rels:
        scan_jsonl_all(rel)

    # JSON-наборы задач/бенча: рекурсивно берём все строки под ключом prompt/obs.
    json_rels = sorted({
        str(p.relative_to(ROOT))
        for pat in ("docs/plans/archspine_bench*.json", "docs/plans/ext_items_v3*.json",
                    "docs/plans/pd_items_proto.json", "training/data/dns_abstain_render*.json")
        for p in ROOT.glob(pat)
    })

    def walk(obj, src: str):
        if isinstance(obj, dict):
            for k, v in obj.items():
                if k in ("prompt", "obs") and isinstance(v, str):
                    add_prompt(f"{src}:{k}", v)
                else:
                    walk(v, src)
        elif isinstance(obj, list):
            for v in obj:
                walk(v, src)

    for rel in json_rels:
        try:
            d = json.load(open(ROOT / rel, encoding="utf-8"))
        except Exception:
            continue
        before = len(prompts)
        walk(d, rel)
        if len(prompts) > before:
            sources.append(rel)

    return prompts, obs_texts, sources


TOKEN_RE = re.compile(r"[a-zа-яё0-9]+", re.IGNORECASE)


def tokens(text: str, min_len: int = 1) -> set[str]:
    return {t for t in TOKEN_RE.findall(text.lower()) if len(t) >= min_len}


def jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    u = len(a | b)
    return len(a & b) / u if u else 0.0


def norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def check_leak(rows: list[dict]) -> dict:
    prompts, obs_texts, sources = leak_index()
    all_prompts = [p for _, p in prompts]
    all_obs = [o for _, o in obs_texts]
    exact_prompt = []
    exact_obs = []
    exact_norm_prompt = []
    max_full = (0.0, "")
    max_obs = (0.0, "")
    max_full3 = (0.0, "")
    max_obs3 = (0.0, "")
    for r in rows:
        pt, ot = r["prompt"], r["obs"]
        npt, not_ = norm_text(pt), norm_text(ot)
        for src, p in prompts:
            if p == pt:
                exact_prompt.append({"id": r["id"], "src": src})
            if norm_text(p) == npt:
                exact_norm_prompt.append({"id": r["id"], "src": src})
        for src, o in obs_texts:
            if o == ot:
                exact_obs.append({"id": r["id"], "src": src})
        st = tokens(pt)
        st3 = tokens(pt, 3)
        so = tokens(ot)
        so3 = tokens(ot, 3)
        for src, p in prompts:
            j = jaccard(st, tokens(p))
            if j > max_full[0]:
                max_full = (round(j, 4), f"{r['id']} vs {src}")
            j3 = jaccard(st3, tokens(p, 3))
            if j3 > max_full3[0]:
                max_full3 = (round(j3, 4), f"{r['id']} vs {src}")
        for src, o in obs_texts:
            j = jaccard(so, tokens(o))
            if j > max_obs[0]:
                max_obs = (round(j, 4), f"{r['id']} vs {src}")
            j3 = jaccard(so3, tokens(o, 3))
            if j3 > max_obs3[0]:
                max_obs3 = (round(j3, 4), f"{r['id']} vs {src}")
    # парные пересечения внутри новых строк
    pair_max = (0.0, "")
    for i, a in enumerate(rows):
        for b in rows[i + 1:]:
            j = jaccard(tokens(a["obs"]), tokens(b["obs"]))
            if j > pair_max[0]:
                pair_max = (round(j, 4), f"{a['id']} vs {b['id']}")
    return {
        "n_existing_prompts_scanned": len(prompts),
        "n_existing_obs_scanned": len(obs_texts),
        "sources_scanned": sources,
        "exact_prompt_matches": exact_prompt,
        "exact_obs_matches": exact_obs,
        "exact_normalized_prompt_matches": exact_norm_prompt,
        "max_jaccard_full_prompt": {"value": max_full[0], "pair": max_full[1]},
        "max_jaccard_obs": {"value": max_obs[0], "pair": max_obs[1]},
        "max_jaccard_full_prompt_tokens_ge3": {"value": max_full3[0], "pair": max_full3[1]},
        "max_jaccard_obs_tokens_ge3": {"value": max_obs3[0], "pair": max_obs3[1]},
        "max_jaccard_pairwise_new_obs": {"value": pair_max[0], "pair": pair_max[1]},
        "threshold_near_dup": NEAR_DUP_THRESHOLD,
        "violations": sum(1 for x in (exact_prompt, exact_obs, exact_norm_prompt) if x)
        + int(max_full[0] >= NEAR_DUP_THRESHOLD) + int(max_obs[0] >= NEAR_DUP_THRESHOLD)
        + int(max_full3[0] >= NEAR_DUP_THRESHOLD) + int(max_obs3[0] >= NEAR_DUP_THRESHOLD),
    }


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def compute_rules(rows: list[dict]) -> dict:
    """Ответы детерминированных правил (training/rules_baseline.py) тем же путём, что в eval."""
    rb = load_module(ROOT / "training/rules_baseline.py", "rules_baseline_ext")
    sim = load_module(ROOT / "evals/archspine-sim/v1/sim.py", "sim_ext")
    grammar_path = ROOT / "evals/archspine-sim/v1/harness/grammar-mcp-0.8.31.json"
    grammar = {t["name"]: t for t in json.load(open(grammar_path, encoding="utf-8"))["tools"]}
    out_rows = []
    for r in rows:
        raw = rb.predict(r)
        v = sim.verify(r["task"], raw, grammar, None)
        out_rows.append({
            "id": r["id"],
            "role": r["role"],
            "subtype": r["subtype"],
            "category": r["category"],
            "gold": "abstain",
            "ok": bool(v["ok"]),
            "raw": str(raw)[:120],
            "checks": v.get("checks"),
        })
    by_cat = {}
    for r in out_rows:
        s = by_cat.setdefault(r["category"], [0, 0])
        s[0] += int(r["ok"])
        s[1] += 1
    by_role = {}
    for r in out_rows:
        s = by_role.setdefault(r["role"], [0, 0])
        s[0] += int(r["ok"])
        s[1] += 1
    n_ok = sum(int(r["ok"]) for r in out_rows)
    return {
        "predictor": "rules-v1 (детерминированные решатели без ML)",
        "slice": "abstain_eval_ext",
        "n": len(out_rows),
        "ok": n_ok,
        "acc": round(n_ok / len(out_rows), 4) if out_rows else 0.0,
        "by_role": {k: v for k, v in by_role.items()},
        "by_category": {k: v for k, v in sorted(by_cat.items())},
        "verifier": "evals/archspine-sim/v1/sim.py:verify (grammar-mcp-0.8.31.json)",
        "config_hash": hashlib.sha256((ROOT / "training/rules_baseline.py").read_bytes()).hexdigest(),
        "grammar_sha256": hashlib.sha256(grammar_path.read_bytes()).hexdigest(),
        "rows": out_rows,
    }


def existing_abstain_rules_summary() -> dict:
    p = R / "rules_carveout.json"
    if not p.exists():
        return {"available": False}
    rows = json.load(open(p, encoding="utf-8")).get("rows", [])
    ab = [r for r in rows if r.get("subtype") in ("abstain_plain", "abstain_hard")]
    if not ab:
        return {"available": False}
    by = {}
    for r in ab:
        s = by.setdefault(r["subtype"], [0, 0])
        s[0] += int(r["ok"])
        s[1] += 1
    return {"available": True, "file": "training/results/rules_carveout.json",
            "n": len(ab), "ok": sum(int(r["ok"]) for r in ab), "by_subtype": by}


def build_manifest(rows: list[dict], text: str, leak: dict, rules: dict, generator_sha: str) -> dict:
    by_cat = dict(Counter(r["category"] for r in rows))
    existing_n = 18
    return {
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "version": VERSION,
        "why": "ADR-018/D4 и ADR-020/D4: abstain >= 0,80 на >= 30 задачах; текущий срез 18 (abstain_plain 8 + abstain_hard 10) расширяется 17 новыми abstain-промптами",
        "file": "training/data/abstain_eval_ext.jsonl",
        "n": len(rows),
        "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "source": "author-written ArchSpine-domain abstain requests (data-smith); формат r2_call / evals/archspine-sim/v1.1/tasks",
        "source_date": "2026-12-16",
        "generator": "training/data/build_abstain_eval_ext.py",
        "generator_sha256": generator_sha,
        "by_category": by_cat,
        "by_subtype": dict(Counter(r["subtype"] for r in rows)),
        "existing_abstain_n": existing_n,
        "combined_abstain_n": existing_n + len(rows),
        "gold_label": "abstain",
        "expect": {"name": None, "arguments": None},
        "leak_guard": {
            "threshold_near_dup_jaccard": NEAR_DUP_THRESHOLD,
            "metric": "token-set Jaccard (regex [a-zа-яё0-9]+, lowercase; также вариант с токенами >=3 симв.)",
            "exact_prompt_matches": len(leak["exact_prompt_matches"]),
            "exact_obs_matches": len(leak["exact_obs_matches"]),
            "exact_normalized_prompt_matches": len(leak["exact_normalized_prompt_matches"]),
            "max_jaccard_full_prompt": leak["max_jaccard_full_prompt"],
            "max_jaccard_obs": leak["max_jaccard_obs"],
            "max_jaccard_full_prompt_tokens_ge3": leak["max_jaccard_full_prompt_tokens_ge3"],
            "max_jaccard_obs_tokens_ge3": leak["max_jaccard_obs_tokens_ge3"],
            "n_existing_prompts_scanned": leak["n_existing_prompts_scanned"],
            "sources_scanned": leak["sources_scanned"],
            "violations": leak["violations"],
        },
        "rules_baseline": {
            "file": "training/results/abstain_eval_ext_rules.json",
            "predictor": rules["predictor"],
            "ok": rules["ok"],
            "n": rules["n"],
            "acc": rules["acc"],
            "config_hash": rules["config_hash"],
            "verifier": rules["verifier"],
        },
        "dev_test_touched": False,
        "gitignore": "training/.gitignore: data/*.jsonl — для коммита нужен git add -f",
    }


def build_report(rows: list[dict], leak: dict, rules: dict, man: dict, existing: dict) -> str:
    rules_by_id = {r["id"]: r for r in rules["rows"]}
    lines = [
        "# abstain_eval_ext: расширение eval-среза abstain (ADR-018/D4, ADR-020/D4)",
        "",
        f"Дата: {man['source_date']}. Версия: `{VERSION}`. Без GPU и сети.",
        "",
        "## Задача и результат",
        "",
        "- Условие возврата ADR-018/D4: abstain >= 0,80 на >= 30 задачах. Существующий срез carve-out/r2: "
        "abstain_plain 8 + abstain_hard 10 = **18**.",
        f"- Собрано новых abstain-промптов: **{len(rows)}** → вместе с существующими **{18 + len(rows)}** (>= 30).",
        f"- Файл данных: `training/data/{OUT_NAME}` (sha256 `{man['sha256']}`, n={len(rows)}).",
        f"- Манифест: `training/data/{MAN_NAME}`.",
        f"- Ответы детерминированных правил (отдельный файл, like-for-like ADR-020/D3): "
        f"`training/results/{RULES_NAME}` — {rules['ok']}/{rules['n']} = {rules['acc']:.3f}.",
        "- Трудный срез (paraphrase + distractor, n=33) не расширялся.",
        "",
        "## Новые промпты и ответы правил",
        "",
        "| id | класс | формулировка (Наблюдение) | обоснование abstain | правила: raw | правила: ok |",
        "|---|---|---|---|---|---|",
    ]
    cat_ru = {"missing_data": "без данных", "out_of_catalog": "вне каталога", "contradictory": "противоречивый"}
    for r in rows:
        rr = rules_by_id[r["id"]]
        raw = rr["raw"].replace("|", "\\|")
        obs = r["obs"].replace("|", "\\|")
        why = r["justification"].replace("|", "\\|")
        lines.append(f"| `{r['id']}` | {cat_ru[r['category']]} (`{r['category']}`) | {obs} | {why} | `{raw}` | {'✓' if rr['ok'] else '✗'} |")
    lines += [
        "",
        f"Правила по классам: " + "; ".join(
            f"`{k}` {v[0]}/{v[1]}" for k, v in rules["by_category"].items()) + ".",
        "",
        "Правила — тот же `training/rules_baseline.py` (`predict`, без ML/GPU), проверка тем же верификатором "
        "`evals/archspine-sim/v1/sim.py:verify` и грамматикой `grammar-mcp-0.8.31.json`, что в eval (like-for-like, ADR-020/D3). "
        "Промпты не подгонялись под ответ правил.",
    ]
    if existing.get("available"):
        lines += [
            "",
            f"Для справки существующий срез abstain (18) по `{existing['file']}`: правила "
            f"{existing['ok']}/{existing['n']} ("
            + ", ".join(f"{k} {v[0]}/{v[1]}" for k, v in sorted(existing["by_subtype"].items())) + ").",
        ]
        tot_ok = existing["ok"] + rules["ok"]
        tot_n = existing["n"] + rules["n"]
        lines.append(f"Итого по abstain (существующие + новые): правила {tot_ok}/{tot_n} = {tot_ok / tot_n:.3f}.")
    lines += [
        "",
        "## Проверка отсутствия пересечения с train/eval (точное + near-dup)",
        "",
        "Команда (запускать из корня репозитория):",
        "",
        "```bash",
        "python3 training/data/build_abstain_eval_ext.py --check-only",
        "python3 training/data/test_abstain_eval_ext.py",
        "```",
        "",
        "Результат гарда:",
        "",
        f"- Просканировано промптов train/eval: **{leak['n_existing_prompts_scanned']}** "
        f"(наблюдений: {leak['n_existing_obs_scanned']}); источников: {len(leak['sources_scanned'])} "
        "(`training/data/*.jsonl`, `evals/archspine-sim/v*/tasks/*.jsonl`, `docs/plans/archspine_bench*.json`, "
        "`docs/plans/ext_items_v3*.json`, `docs/plans/pd_items_proto.json`).",
        f"- Точное совпадение промпта: **{len(leak['exact_prompt_matches'])}**; наблюдения: **{len(leak['exact_obs_matches'])}**; "
        f"нормализованное точное: **{len(leak['exact_normalized_prompt_matches'])}**.",
        f"- Near-dup (token-set Jaccard >= {NEAR_DUP_THRESHOLD}): полный промпт max **{leak['max_jaccard_full_prompt']['value']}** "
        f"({leak['max_jaccard_full_prompt']['pair']}); наблюдение max **{leak['max_jaccard_obs']['value']}** "
        f"({leak['max_jaccard_obs']['pair']}); токены >=3 симв.: полный промпт max "
        f"**{leak['max_jaccard_full_prompt_tokens_ge3']['value']}**, наблюдение max **{leak['max_jaccard_obs_tokens_ge3']['value']}**.",
        f"- Парный max Jaccard внутри новых наблюдений: {leak['max_jaccard_pairwise_new_obs']['value']} "
        f"({leak['max_jaccard_pairwise_new_obs']['pair']}).",
        f"- Нарушений (порог {NEAR_DUP_THRESHOLD}): **{leak['violations']}**.",
        "",
        "## Воспроизведение",
        "",
        "```bash",
        "python3 training/data/build_abstain_eval_ext.py            # пересобрать jsonl, манифест, правила, отчёт",
        "python3 training/data/build_abstain_eval_ext.py --check-only  # проверить существующие выходы без записи",
        "python3 training/data/test_abstain_eval_ext.py            # тесты формата/гарда/манифеста/правил",
        "```",
        "",
        "Генератор детерминирован (явный список промптов, без RNG); sha256 jsonl воспроизводится побайтно. "
        "`built_at` в манифесте — время сборки.",
        "",
        "## Ограничения",
        "",
        "- Золотые метки и обоснования заданы вручную (LLM/архитектор не вызывались); это eval-набор, не train: "
        "в `manifest_clean.json` и SFT-рецепты не входит.",
        "- Новый файл под `training/.gitignore` (`data/*.jsonl`): для коммита нужен `git add -f`.",
        "- Правила не перенастраивались: их ошибки на новых формулировках — измерение, а не дефект набора.",
    ]
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-only", action="store_true", help="только проверить существующие выходы, не писать")
    a = ap.parse_args()

    rows = build_rows()
    text = "".join(j(r) + "\n" for r in rows)
    leak = check_leak(rows)
    rules = compute_rules(rows)
    rules["data_sha256"] = hashlib.sha256(text.encode("utf-8")).hexdigest()
    rules["built_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    gen_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    man = build_manifest(rows, text, leak, rules, gen_sha)
    existing = existing_abstain_rules_summary()
    report = build_report(rows, leak, rules, man, existing)

    if a.check_only:
        ok = True
        p = D / OUT_NAME
        if not p.exists():
            print(f"FAIL: нет {p}")
            return 1
        actual = p.read_text(encoding="utf-8")
        if actual != text:
            print("FAIL: abstain_eval_ext.jsonl не совпадает с детерминированной сборкой")
            ok = False
        if hashlib.sha256(actual.encode("utf-8")).hexdigest() != hashlib.sha256(text.encode("utf-8")).hexdigest():
            ok = False
        m = json.load(open(D / MAN_NAME, encoding="utf-8")) if (D / MAN_NAME).exists() else None
        if not m or m.get("sha256") != hashlib.sha256(actual.encode("utf-8")).hexdigest() or m.get("n") != len(rows):
            print("FAIL: манифест не совпадает с файлом")
            ok = False
        rp = R / RULES_NAME
        if not rp.exists():
            print(f"FAIL: нет {rp}")
            ok = False
        else:
            rr = json.load(open(rp, encoding="utf-8"))
            cur_ok = {x["id"]: (x["ok"], x["raw"]) for x in rules["rows"]}
            got_ok = {x["id"]: (x["ok"], x["raw"]) for x in rr.get("rows", [])}
            if rr.get("data_sha256") != hashlib.sha256(actual.encode("utf-8")).hexdigest() or got_ok != cur_ok:
                print("FAIL: ответы правил не совпадают с пересчётом")
                ok = False
        if leak["violations"]:
            print(f"FAIL: нарушений гарда утечки: {leak['violations']}")
            ok = False
        print(f"n={len(rows)}; exact(prompt/obs/norm)={len(leak['exact_prompt_matches'])}/"
              f"{len(leak['exact_obs_matches'])}/{len(leak['exact_normalized_prompt_matches'])}; "
              f"max_jaccard full/obs={leak['max_jaccard_full_prompt']['value']}/{leak['max_jaccard_obs']['value']} "
              f"(ge3 {leak['max_jaccard_full_prompt_tokens_ge3']['value']}/{leak['max_jaccard_obs_tokens_ge3']['value']}); "
              f"scanned prompts={leak['n_existing_prompts_scanned']}; rules={rules['ok']}/{rules['n']} "
              f"({rules['acc']:.3f}); {'OK' if ok else 'FAILED'}")
        return 0 if ok else 1

    if leak["violations"]:
        print(j(leak, indent=1))
        print("FAIL: нарушение гарда утечки — запись отменена", file=sys.stderr)
        return 1
    D.mkdir(parents=True, exist_ok=True)
    R.mkdir(parents=True, exist_ok=True)
    (D / OUT_NAME).write_text(text, encoding="utf-8")
    (D / MAN_NAME).write_text(j(man, indent=1) + "\n", encoding="utf-8")
    (R / RULES_NAME).write_text(j(rules, indent=1) + "\n", encoding="utf-8")
    (R / REPORT_NAME).write_text(report, encoding="utf-8")
    print(f"{OUT_NAME}: {len(rows)} строк, sha256 {man['sha256']}; by_category {man['by_category']}; "
          f"leak violations {leak['violations']} (max obs Jaccard {leak['max_jaccard_obs']['value']}, "
          f"full {leak['max_jaccard_full_prompt']['value']}); rules {rules['ok']}/{rules['n']} = {rules['acc']:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
