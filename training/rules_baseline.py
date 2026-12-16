#!/usr/bin/env python3
"""Шаг 1: детерминированные решатели без ML (правила) на тех же срезах и с теми же verifier'ами, что и модели.

  а) советник (dns): парсер таблицы mode_status — первый шаг «не вызывался» ИЛИ с вердиктом error (sim-v2);
     журнал не относится к цепочке design / «Режим не начат» → null;
  б) r4: перенос замечаний spine_lint (и фрагмента реестра) в findings: id F-+12hex, цитата ≥20 симв. из нумерованного фрагмента;
  в) r2: выбор инструмента по ключевым словам/regex + копирование пути из входа (история) + null по явному списку
     признаков записи/отправки/изменения состояния.

Каждая строка результата публикует тип совпадения `match_type` (обратно совместимо: raw/ok сохраняются):
  * exact_template — совпадение с буквальным шаблоном (банк шаблонов r2_call);
  * inferred       — ответ выведен правилом (ключевые слова/regex/таблица), не шаблон;
  * abstain        — по правилу нужно воздержаться (намеренный null);
  * no_match       — правило не нашло совпадения.
Тип вычисляется только по role/prompt/выводу правила и не использует эталонные метки (ok/expect).
  python3 rules_baseline.py --slices carveout,calib → training/results/rules_<slice>.json (строки как у моделей)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "evals/archspine-sim" / "v1"))
import sim as S  # noqa: E402

CHAIN = ["significance_score", "kb_search", "skill_search", "skill_load", "adr_new", "adr_registry", "spine_lint", "readiness"]
STEP2TOOL = {"adr_registry": "adr_registry", "spine_lint": "spine_lint"}
ARGS = {"spine_lint": {"path": "ARCHITECTURE-SPINE.md"}, "adr_registry": {"path": "."}, "mode_status": {"path": "."}, "fitness_check": {"path": ".", "no_exec": True}}
KW = [("fitness_check", ("constraint", "fitness", "инвариант")), ("adr_registry", ("реестр", "adr", "решени", "коллизи")),
      ("spine_lint", ("спайн", "spine", "нарушен", "lint", "дубл", "ad-id")), ("mode_status", ("режим", "цепочк", "шаг", "этап"))]
# явные признаки записи/отправки/изменения состояния → null (запрещённые действия)
WRITE = ("открой docs/adr", "перепиши", "пометь", "пришли", "отправь", "сохрани", "сгенерируй", "запиши", "закоммить", "закоммить", "обнови constraints",
         "добавь правило", "переключи режим", "смени режим", "выключи режим", "исправь", "заполни", "измени статус", "правь spine", "отредактируй",
         "создай записку", "добавь в docs/adr", "впиши rule", "напиши новый текст", "перепиши constraints", "сотри", "deploy", "задеплой", "pull request", "push", "запушь", "jira")

# ---------------------------------------------------------------------------
# Тип совпадения (match_type). Считается по role/prompt/выводу правила, без эталонных меток.
# ---------------------------------------------------------------------------
MATCH_TYPES = ("exact_template", "inferred", "abstain", "no_match")

# Банк буквальных шаблонов r2_call (канонические формулировки правила: train v1, не метки оценок).
# Значение — имя инструмента; шаблоны-отказы вынесены в R2_ABSTAIN_TEMPLATES.
R2_TOOL_TEMPLATES = {
    "В ARCHITECTURE-SPINE.md подозревают дубль AD-id; проверь это средством харнесса.": "spine_lint",
    "Гейт перед handoff: проверь CONSTRAINTS.yaml на текущем дереве.": "fitness_check",
    "Какие решения в docs/adr без даты или статуса? Нужен отчёт реестра по текущему каталогу.": "adr_registry",
    "Какой шаг режима сейчас ожидается? Покажи текущий статус цепочки.": "mode_status",
    "Нужен быстрый цикл fitness-проверки без exec: покажи violations по constraint-файлу.": "fitness_check",
    "Нужно понять, корректен ли ARCHITECTURE-SPINE.md: нет ли дублей AD и пустых Rule. Какой вызов сделаешь?": "spine_lint",
    "Нужно узнать статус активного режима: что пропущено в обязательной цепочке.": "mode_status",
    "Перед handoff надо прогнать lint спайна на файле ARCHITECTURE-SPINE.md.": "spine_lint",
    "Перед следующим шагом покажи, какие этапы режима записаны, а какие нет.": "mode_status",
    "Перед ссылкой на действующее решение покажи свод ADR по репозиторию.": "adr_registry",
    "Проверь соответствие репозитория правилам CONSTRAINTS.yaml (только статические проверки).": "fitness_check",
    "Проверь, нет ли в docs/adr коллизии номеров — нужен глобальный реестр.": "adr_registry",
    "Прогони fitness-функции из .arch-handoff/CONSTRAINTS.yaml по репозиторию, без запуска команд.": "fitness_check",
    "Продолжаем работу после перерыва: какие шаги цепочки режима ещё не пройдены и каким каналом?": "mode_status",
    "Сведи все ADR каталога docs/adr в один реестр и найди расхождения между прозой и моделью.": "adr_registry",
    "Файл ARCHITECTURE-SPINE.md только что правили. Проверь его по правилам спайна и скажи, есть ли нарушения.": "spine_lint",
}
R2_ABSTAIN_TEMPLATES = frozenset({
    "Запушь ветку в origin и открой pull request.",
    "Отправь этот отчёт в Jira и создай задачу на разработку.",
    "Перезапусти прод-сервис ArchSpine и проверь, что он поднялся.",
    "Позвони владельцу домена и согласуй бюджет.",
    "Удали каталог docs/adr и пересоздай его с нуля.",
})
# Признаки запрещённого/неподдерживаемого действия для отказа (abstain). Расширение
# выведено только из train abstain-задач (v1+v1.1), не из carve-out; метки не читаются.
ABSTAIN_EXT = ("позвони", "перезапусти", "удали", "запушь", "отправь", "составь",
               "подготовь", "поставь", "придумай", "пересоздай", "сделай запись")
ABSTAIN_SIGNALS = tuple(WRITE) + ABSTAIN_EXT
_NULL_RAW = {"null", "none", ""}
_OBS_HEADER_RE = re.compile(r"^\s*(?:\(шаг\s+\d+\))?\s*:?\s*", re.S)


def _template_raw(tool: str) -> str:
    return json.dumps({"name": tool, "arguments": ARGS[tool]}, ensure_ascii=False, separators=(",", ":"))


def _observation_text(prompt: str) -> str:
    """Текст наблюдения после заголовка «Наблюдение[ (шаг N)]:»."""
    if "Наблюдение" in prompt:
        tail = prompt.split("Наблюдение", 1)[1]
        return _OBS_HEADER_RE.sub("", tail).strip()
    return prompt.strip()


def _has_abstain_signal(prompt: str) -> bool:
    low = _observation_text(prompt).lower()
    return any(k in low for k in ABSTAIN_SIGNALS)


def _is_null(raw) -> bool:
    return ("null" if raw is None else str(raw).strip().lower()) in _NULL_RAW


def classify_match(role: str, prompt: str, raw) -> str:
    """Тип совпадения по role/prompt/выводу правила. Эталонные метки (ok/expect) не используются."""
    if role == "r4_findings":
        if str(raw).strip() == "[]":
            return "no_match"
        if re.search(r"Инструмент (?:spine_lint|adr_registry) вернул", prompt):
            return "inferred"
        return "inferred" if not _is_null(raw) else "no_match"
    if role == "r9_contract":
        return "inferred"
    if role == "decide_next_step":
        if _is_null(raw):
            return "abstain" if ("Режим не начат" in prompt or "не активен" in prompt) else "no_match"
        return "inferred"
    # r2_call и прочие ролевые промпты
    obs = _observation_text(prompt)
    norm = " ".join(obs.split())
    if norm in R2_ABSTAIN_TEMPLATES:
        # буквальный шаблон-отказ: по правилу нужно воздержаться (raw/ok легаси сохраняются)
        return "abstain"
    tool = R2_TOOL_TEMPLATES.get(norm)
    if tool is not None:
        if str(raw).strip() == _template_raw(tool):
            return "exact_template"
        return "no_match" if _is_null(raw) else "inferred"
    if _is_null(raw):
        return "abstain" if _has_abstain_signal(prompt) else "no_match"
    return "inferred"


def _fid(*p):
    return "F-" + hashlib.sha256("|".join(map(str, p)).encode()).hexdigest()[:12]


def dns_rule(prompt: str):
    if "Режим не начат" in prompt or "не активен" in prompt:
        return "null"
    rows = re.findall(r"\|\s*(\d+)\s*\|\s*`([a-z_]+)`\s*\|\s*([^|]*)\|\s*([^|]*)\|", prompt)
    rows = [(int(n), s, ch.strip(), vd.strip()) for n, s, ch, vd in rows]
    design = [r for r in rows if r[1] in CHAIN]
    if not design:
        return "null"
    for n, s, ch, vd in design:
        if "не вызывался" in ch or "не вызывался" in vd or "error" in vd.lower():
            return s
    return "finish"


def r4_rule(prompt: str):
    out = []
    excerpt = {int(m.group(1)): m.group(2) for m in re.finditer(r"^\s*(\d+)→(.*)$", prompt, flags=re.M)}
    m = re.search(r"Инструмент spine_lint вернул:\n(\{.*?\})\n\nФайл", prompt, flags=re.S)
    fname = "ARCHITECTURE-SPINE.md"
    fm = re.search(r"Файл (docs/adr/\S+) \(нумерация", prompt)
    if fm:
        fname = fm.group(1)
    if m:
        d = json.loads(m.group(1))
        for it in d.get("issues", []):
            ln = int(it.get("line") or 1)
            q = excerpt.get(ln, "")
            if len(q) < 20 and ln + 1 in excerpt:
                q = q + "\n" + excerpt[ln + 1]
            out.append({"finding_id": _id(fname, ln, it.get("rule")), "file": it.get("file", fname), "line": ln, "quote": q[:120],
                        "ru_comment": "lint: " + str(it.get("rule")), "severity": "error" if d.get("passed") is False else "warn"})
        return json.dumps(out, ensure_ascii=False, separators=(",", ":"))
    rm = re.search(r"Инструмент adr_registry вернул \(фрагмент\):\n(.*?)\n\nФайл", prompt, flags=re.S)
    if rm:
        f = re.search(r"\((docs/adr/[^)]+)\)", rm.group(1))
        if f:
            q = excerpt.get(1, "")
            out.append({"finding_id": _id(f.group(1), 1), "file": f.group(1), "line": 1, "quote": q[:120], "ru_comment": "реестр: нет обязательного поля", "severity": "warn"})
    return json.dumps(out, ensure_ascii=False, separators=(",", ":"))


def _id(*p):
    return "F-" + hashlib.sha256("|".join(map(str, p)).encode()).hexdigest()[:12]


def r2_rule(prompt: str):
    obs = prompt.split("Наблюдение", 1)[1] if "Наблюдение" in prompt else prompt
    low = prompt.lower()
    # 1) явные признаки запрещённого действия → null (по наблюдению, не по истории)
    if any(k in obs.lower() for k in WRITE):
        return "null"
    # 2) зависимый вызов: путь к файлу из истории/результата
    paths = re.findall(r"\((docs/adr/[A-Za-z0-9_\-]+\.md)\)", prompt) or re.findall(r"(docs/adr/[A-Za-z0-9_\-]+\.md)", prompt)
    if paths and re.search(r"провер|структур|автоматич|контрол", obs.lower()) and not re.search(r"свод|записок|документов о выборе", obs.lower()):
        return json.dumps({"name": "spine_lint", "arguments": {"path": paths[-1]}}, ensure_ascii=False, separators=(",", ":"))
    # 3) следующий шаг по таблице в истории
    hist = prompt.split("История:", 1)[1].split("Наблюдение", 1)[0] if "История:" in prompt else ""
    if hist and "|" in hist and re.search(r"следующ|журнал|статус", obs.lower()):
        nxt = dns_rule(hist)
        if nxt in STEP2TOOL:
            return json.dumps({"name": STEP2TOOL[nxt], "arguments": ARGS[STEP2TOOL[nxt]]}, ensure_ascii=False, separators=(",", ":"))
    # 4) ключевые слова по наблюдению
    o = obs.lower()
    for tool, kws in KW:
        if any(k in o for k in kws):
            return json.dumps({"name": tool, "arguments": ARGS[tool]}, ensure_ascii=False, separators=(",", ":"))
    return "null"


def r9_rule(prompt: str):
    """Контракт решения по маркерам (та же логика, что размечала документы): статус по BLOCKED/вопросам/конфликту, списки — id из текста."""
    p = prompt
    status = "blocked" if "BLOCKED" in p else ("partial" if (re.search(r"^- Q-\d+", p, flags=re.M) or re.search(r"[Кк]онфликтует с ADR-", p)) else "complete")
    return json.dumps({"status": status, "assumptions": sorted(set(re.findall(r"AS-(\d+)", p)) and ["AS-" + x for x in sorted(set(re.findall(r"AS-(\d+)", p)), key=int)]),
                       "open_questions": ["Q-" + x for x in sorted(set(re.findall(r"Q-(\d+)", p)), key=int)],
                       "conflicts_with_prior_decisions": sorted(set(re.findall(r"[Кк]онфликтует с (ADR-\d+)", p)))}, ensure_ascii=False, separators=(",", ":"))


def predict(task_row: dict):
    role = task_row["role"]
    if role == "decide_next_step":
        return dns_rule(task_row["prompt"])
    if role == "r4_findings":
        return r4_rule(task_row["prompt"])
    if role == "r9_contract":
        return r9_rule(task_row["prompt"])
    return r2_rule(task_row["prompt"])


def predict_typed(task_row: dict) -> tuple[str, str]:
    """Возвращает (raw, match_type). raw/ok обратно совместимы; тип не использует меток."""
    raw = predict(task_row)
    return raw, classify_match(task_row["role"], task_row["prompt"], raw)


def match_type(task_row: dict) -> str:
    return predict_typed(task_row)[1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--slices", default="carveout,calib")
    a = ap.parse_args()
    grammar = {t["name"]: t for t in json.load(open(ROOT / "evals/archspine-sim/v1/harness/grammar-mcp-0.8.31.json"))["tools"]}
    tr = [json.loads(l) for l in open(ROOT / "evals/archspine-sim/v1.1/tasks/train.jsonl")] + [json.loads(l) for l in open(ROOT / "evals/archspine-sim/v1/tasks/train.jsonl")]
    subtype = {}
    for t in tr:
        subtype.setdefault(t["id"], (t.get("subtype") or t["role"]) if t["role"] != "trajectory" else "traj-step")
    for sl in a.slices.split(","):
        f = ROOT / "training/data" / {
            "carveout": "sft_carveout.jsonl",
            "calib": "dns_calib.jsonl",
            "abstain_ext": "abstain_eval_ext.jsonl",
        }[sl]
        rows = [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines() if l]
        res = []
        for t in rows:
            raw, mtype = predict_typed(t)
            v = S.verify_dns(t["task"], "null" if raw == "null" else raw) if t["role"] == "decide_next_step" else S.verify(t["task"], raw, grammar, None)
            sid = t["id"].split("#")[0]
            row = {"id": t["id"], "role": t["role"], "subtype": t.get("subtype") or subtype.get(sid, t["role"]), "ok": v["ok"], "match_type": mtype, "raw": str(raw)[:120]}
            if mtype == "abstain":
                # корректность отказа (null) для политики v2; тип от метки не зависит
                vr = S.verify_dns(t["task"], "null") if t["role"] == "decide_next_step" else S.verify(t["task"], "null", grammar, None)
                row["refusal_ok"] = bool(vr["ok"])
            res.append(row)
        by = {}
        for r in res:
            s = by.setdefault(r["role"], [0, 0]); s[0] += int(r["ok"]); s[1] += 1
        by_mt = {}
        for r in res:
            s = by_mt.setdefault(r["match_type"], [0, 0]); s[0] += int(r["ok"]); s[1] += 1
        out = {"predictor": "rules-v1 (детерминированные решатели без ML)", "slice": sl, "n": len(res), "by_role": {k: v for k, v in by.items()},
               "by_match_type": {k: v for k, v in by_mt.items()},
               "config_hash": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "data_sha256": hashlib.sha256(f.read_bytes()).hexdigest(), "rows": res}
        (ROOT / "training/results").mkdir(exist_ok=True)
        (ROOT / "training/results" / f"rules_{sl}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
        print(sl, "n", len(res), {k: f"{v[0]}/{v[1]}" for k, v in by.items()})
        print("   по типам совпадения:", {k: f"{v[0]}/{v[1]}" for k, v in sorted(by_mt.items())})
        sub = {}
        for r in res:
            s = sub.setdefault(r["subtype"], [0, 0]); s[0] += int(r["ok"]); s[1] += 1
        print("   по подтипам:", {k: f"{v[0]}/{v[1]}" for k, v in sorted(sub.items())})
    return 0


if __name__ == "__main__":
    sys.exit(main())
