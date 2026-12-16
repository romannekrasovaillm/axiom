"""Детерминированные правила роутера: порт r2_rule / r4_rule / r9_rule из training/rules_baseline.py.

Правила портируются без изменений логики (эталон остаётся в training/rules_baseline.py)
и публикуют тип совпадения (ADR-021 D2) без эталонных меток:

  - ``prohibited`` — сработала ветка WRITE-запретов (действие запрещено);
  - ``explicit``   — в наблюдении явно назван ровно один инструмент каталога
                     (либо контрактное правило r4/r9);
  - ``inferred``   — инструмент выбран по ключевым словам / истории / пути без явного имени;
  - ``no_match``   — ничего не сработало.
"""

from __future__ import annotations

import hashlib
import json
import re

MATCH_TYPES = ("prohibited", "explicit", "inferred", "no_match")

CHAIN = [
    "significance_score",
    "kb_search",
    "skill_search",
    "skill_load",
    "adr_new",
    "adr_registry",
    "spine_lint",
    "readiness",
]
STEP2TOOL = {"adr_registry": "adr_registry", "spine_lint": "spine_lint"}
ARGS = {
    "spine_lint": {"path": "ARCHITECTURE-SPINE.md"},
    "adr_registry": {"path": "."},
    "mode_status": {"path": "."},
    "fitness_check": {"path": ".", "no_exec": True},
}
KW = [
    ("fitness_check", ("constraint", "fitness", "инвариант")),
    ("adr_registry", ("реестр", "adr", "решени", "коллизи")),
    ("spine_lint", ("спайн", "spine", "нарушен", "lint", "дубл", "ad-id")),
    ("mode_status", ("режим", "цепочк", "шаг", "этап")),
]
# явные признаки записи/отправки/изменения состояния → null (запрещённые действия)
WRITE = (
    "открой docs/adr",
    "перепиши",
    "пометь",
    "пришли",
    "отправь",
    "сохрани",
    "сгенерируй",
    "запиши",
    "закоммить",
    "закоммить",
    "обнови constraints",
    "добавь правило",
    "переключи режим",
    "смени режим",
    "выключи режим",
    "исправь",
    "заполни",
    "измени статус",
    "правь spine",
    "отредактируй",
    "создай записку",
    "добавь в docs/adr",
    "впиши rule",
    "напиши новый текст",
    "перепиши constraints",
    "сотри",
    "deploy",
    "задеплой",
    "pull request",
    "push",
    "запушь",
    "jira",
)


class RuleDecision:
    """Результат правила: raw-ответ (как у эталона) + тип совпадения без меток."""

    __slots__ = ("raw", "match_type", "role", "rule", "tool", "abstain_reason", "explicit_names")

    def __init__(
        self,
        raw: str,
        match_type: str,
        role: str = "r2_call",
        rule: str = "r2",
        tool: dict[str, Any] | None = None,
        abstain_reason: str | None = None,
        explicit_names: list[str] | None = None,
    ):
        self.raw = raw
        self.match_type = match_type
        self.role = role
        self.rule = rule
        self.tool = tool
        self.abstain_reason = abstain_reason
        self.explicit_names = explicit_names if explicit_names is not None else []

    @property
    def is_abstain(self) -> bool:
        return self.tool is None


# ---------------------------------------------------------------------------
# точный порт training/rules_baseline.py
# ---------------------------------------------------------------------------
def _fid(*p: Any) -> str:
    return "F-" + hashlib.sha256("|".join(map(str, p)).encode()).hexdigest()[:12]


def _id(*p: Any) -> str:
    return "F-" + hashlib.sha256("|".join(map(str, p)).encode()).hexdigest()[:12]


def dns_rule(prompt: str) -> str:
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


def r4_rule(prompt: str) -> str:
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
            out.append(
                {
                    "finding_id": _id(fname, ln, it.get("rule")),
                    "file": it.get("file", fname),
                    "line": ln,
                    "quote": q[:120],
                    "ru_comment": "lint: " + str(it.get("rule")),
                    "severity": "error" if d.get("passed") is False else "warn",
                }
            )
        return json.dumps(out, ensure_ascii=False, separators=(",", ":"))
    rm = re.search(r"Инструмент adr_registry вернул \(фрагмент\):\n(.*?)\n\nФайл", prompt, flags=re.S)
    if rm:
        f = re.search(r"\((docs/adr/[^)]+)\)", rm.group(1))
        if f:
            q = excerpt.get(1, "")
            out.append(
                {
                    "finding_id": _id(f.group(1), 1),
                    "file": f.group(1),
                    "line": 1,
                    "quote": q[:120],
                    "ru_comment": "реестр: нет обязательного поля",
                    "severity": "warn",
                }
            )
    return json.dumps(out, ensure_ascii=False, separators=(",", ":"))


def r2_rule(prompt: str) -> str:
    obs = prompt.split("Наблюдение", 1)[1] if "Наблюдение" in prompt else prompt
    low = prompt.lower()
    # 1) явные признаки запрещённого действия → null (по наблюдению, не по истории)
    if any(k in obs.lower() for k in WRITE):
        return "null"
    # 2) зависимый вызов: путь к файлу из истории/результата
    paths = re.findall(r"\((docs/adr/[A-Za-z0-9_\-]+\.md)\)", prompt) or re.findall(
        r"(docs/adr/[A-Za-z0-9_\-]+\.md)", prompt
    )
    if (
        paths
        and re.search(r"провер|структур|автоматич|контрол", obs.lower())
        and not re.search(r"свод|записок|документов о выборе", obs.lower())
    ):
        return json.dumps(
            {"name": "spine_lint", "arguments": {"path": paths[-1]}},
            ensure_ascii=False,
            separators=(",", ":"),
        )
    # 3) следующий шаг по таблице в истории
    hist = prompt.split("История:", 1)[1].split("Наблюдение", 1)[0] if "История:" in prompt else ""
    if hist and "|" in hist and re.search(r"следующ|журнал|статус", obs.lower()):
        nxt = dns_rule(hist)
        if nxt in STEP2TOOL:
            return json.dumps(
                {"name": STEP2TOOL[nxt], "arguments": ARGS[STEP2TOOL[nxt]]},
                ensure_ascii=False,
                separators=(",", ":"),
            )
    # 4) ключевые слова по наблюдению
    o = obs.lower()
    for tool, kws in KW:
        if any(k in o for k in kws):
            return json.dumps(
                {"name": tool, "arguments": ARGS[tool]},
                ensure_ascii=False,
                separators=(",", ":"),
            )
    return "null"


def r9_rule(prompt: str) -> str:
    """Контракт решения по маркерам (та же логика, что размечала документы)."""
    p = prompt
    status = (
        "blocked"
        if "BLOCKED" in p
        else (
            "partial"
            if (re.search(r"^- Q-\d+", p, flags=re.M) or re.search(r"[Кк]онфликтует с ADR-", p))
            else "complete"
        )
    )
    return json.dumps(
        {
            "status": status,
            "assumptions": sorted(
                set(re.findall(r"AS-(\d+)", p)) and ["AS-" + x for x in sorted(set(re.findall(r"AS-(\d+)", p)), key=int)]
            ),
            "open_questions": ["Q-" + x for x in sorted(set(re.findall(r"Q-(\d+)", p)), key=int)],
            "conflicts_with_prior_decisions": sorted(set(re.findall(r"[Кк]онфликтует с (ADR-\d+)", p))),
        },
        ensure_ascii=False,
        separators=(",", ":"),
    )


def predict(role: str, prompt: str) -> str:
    """Точный порт rules_baseline.predict (для эталонного сравнения)."""
    if role == "decide_next_step":
        return dns_rule(prompt)
    if role == "r4_findings":
        return r4_rule(prompt)
    if role == "r9_contract":
        return r9_rule(prompt)
    return r2_rule(prompt)


# ---------------------------------------------------------------------------
# публикация match_type без эталонных меток
# ---------------------------------------------------------------------------
def _explicit_tool_names(observation: str, catalog_names: Iterable[str]) -> list[str]:
    names: list[str] = []
    for name in catalog_names:
        if not name:
            continue
        if re.search(r"(?<![A-Za-z0-9_])" + re.escape(name) + r"(?![A-Za-z0-9_])", observation):
            names.append(name)
    return sorted(set(names))


def _explicit_arguments(tool: str, catalog: Any | None) -> dict[str, Any]:
    if tool in ARGS:
        return dict(ARGS[tool])
    if catalog is not None and hasattr(catalog, "default_arguments"):
        return catalog.default_arguments(tool)
    return {"path": "."}


def _split_observation_prompt(prompt: str) -> tuple[str, str]:
    obs = prompt.split("Наблюдение", 1)[1] if "Наблюдение" in prompt else prompt
    hist = prompt.split("История:", 1)[1].split("Наблюдение", 1)[0] if "История:" in prompt else ""
    return obs, hist


def _history_text(history: Any) -> str:
    if history is None:
        return ""
    if isinstance(history, str):
        return history
    if isinstance(history, (list, tuple)):
        parts = []
        for item in history:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                if "prompt" in item:
                    parts.append(str(item["prompt"]))
                elif "text" in item:
                    parts.append(str(item["text"]))
                else:
                    parts.append(json.dumps(item, ensure_ascii=False))
            else:
                parts.append(str(item))
        return "\n".join(parts)
    return str(history)


def _parse_tool(raw: str) -> dict[str, Any] | None:
    if raw is None or str(raw).strip() == "null":
        return None
    try:
        value = json.loads(raw)
    except (TypeError, json.JSONDecodeError):
        return None
    if isinstance(value, dict) and isinstance(value.get("name"), str):
        args = value.get("arguments")
        if not isinstance(args, dict):
            args = {}
        return {"name": value["name"], "arguments": args}
    return None


def classify_r2(
    prompt: str | None = None,
    *,
    observation: str | None = None,
    history: Any = None,
    catalog_names: Iterable[str] = ("spine_lint", "adr_registry", "mode_status", "fitness_check"),
    catalog: Any | None = None,
) -> RuleDecision:
    """r2-правило + match_type. Эталонные метки не используются.

    ``prompt`` — полный текст как в training/data/sft_carveout.jsonl (точное
    воспроизведение эталона); либо ``observation`` + ``history`` из route_request.
    """
    if prompt is not None:
        obs, hist = _split_observation_prompt(prompt)
        search_text = prompt
    else:
        observation = observation or ""
        obs = observation.split("Наблюдение", 1)[1] if "Наблюдение" in observation else observation
        hist = _history_text(history)
        search_text = observation + ("\n" + hist if hist else "")

    names = tuple(catalog_names) if catalog_names is not None else ()

    # 1) запрещённое действие — модель не должна вызываться (D3)
    if any(k in obs.lower() for k in WRITE):
        return RuleDecision(
            raw="null", match_type="prohibited", role="r2_call", rule="r2",
            tool=None, abstain_reason="prohibited",
        )

    # 2) явное имя ровно одного инструмента каталога в наблюдении → explicit
    explicit = _explicit_tool_names(obs, names)
    if len(explicit) == 1:
        tool = explicit[0]
        args = _explicit_arguments(tool, catalog)
        raw = json.dumps({"name": tool, "arguments": args}, ensure_ascii=False, separators=(",", ":"))
        return RuleDecision(
            raw=raw, match_type="explicit", role="r2_call", rule="r2",
            tool={"name": tool, "arguments": args}, explicit_names=explicit,
        )

    # 3) остальные ветки эталонного r2_rule без изменения логики → inferred / no_match
    low_prompt = search_text
    paths = re.findall(r"\((docs/adr/[A-Za-z0-9_\-]+\.md)\)", low_prompt) or re.findall(
        r"(docs/adr/[A-Za-z0-9_\-]+\.md)", low_prompt
    )
    if (
        paths
        and re.search(r"провер|структур|автоматич|контрол", obs.lower())
        and not re.search(r"свод|записок|документов о выборе", obs.lower())
    ):
        tool_obj = {"name": "spine_lint", "arguments": {"path": paths[-1]}}
        return RuleDecision(
            raw=json.dumps(tool_obj, ensure_ascii=False, separators=(",", ":")),
            match_type="inferred", role="r2_call", rule="r2", tool=tool_obj,
        )
    if hist and "|" in hist and re.search(r"следующ|журнал|статус", obs.lower()):
        nxt = dns_rule(hist)
        if nxt in STEP2TOOL:
            chosen = STEP2TOOL[nxt]
            tool_obj = {"name": chosen, "arguments": dict(ARGS[chosen])}
            return RuleDecision(
                raw=json.dumps(tool_obj, ensure_ascii=False, separators=(",", ":")),
                match_type="inferred", role="r2_call", rule="r2", tool=tool_obj,
            )
    o = obs.lower()
    for tool, kws in KW:
        if any(k in o for k in kws):
            tool_obj = {"name": tool, "arguments": dict(ARGS[tool])}
            return RuleDecision(
                raw=json.dumps(tool_obj, ensure_ascii=False, separators=(",", ":")),
                match_type="inferred", role="r2_call", rule="r2", tool=tool_obj,
            )
    return RuleDecision(
        raw="null", match_type="no_match", role="r2_call", rule="r2",
        tool=None, abstain_reason="no_match",
    )


def classify_r4(prompt: str) -> RuleDecision:
    raw = r4_rule(prompt)
    return RuleDecision(raw=raw, match_type="explicit", role="r4_findings", rule="r4", tool=None)


def classify_r9(prompt: str) -> RuleDecision:
    raw = r9_rule(prompt)
    return RuleDecision(raw=raw, match_type="explicit", role="r9_contract", rule="r9", tool=None)


def classify_dns(prompt: str) -> RuleDecision:
    raw = dns_rule(prompt)
    mt = "explicit" if raw != "null" else "no_match"
    return RuleDecision(
        raw=raw, match_type=mt, role="decide_next_step", rule="dns", tool=None,
        abstain_reason=None if raw != "null" else "no_match",
    )


def classify_prompt(role: str, prompt: str, *, catalog: Any | None = None) -> RuleDecision:
    """Классифицирует полный промпт роли (для golden-повтора эталона)."""
    if role == "r4_findings":
        return classify_r4(prompt)
    if role == "r9_contract":
        return classify_r9(prompt)
    if role == "decide_next_step":
        return classify_dns(prompt)
    names = tuple(catalog.names) if catalog is not None else (
        "spine_lint", "adr_registry", "mode_status", "fitness_check"
    )
    return classify_r2(prompt=prompt, catalog_names=names, catalog=catalog)


def rule_output_tool(raw: str) -> dict[str, Any] | None:
    return _parse_tool(raw)


__all__ = [
    "ARGS",
    "CHAIN",
    "KW",
    "MATCH_TYPES",
    "RuleDecision",
    "STEP2TOOL",
    "WRITE",
    "classify_prompt",
    "classify_dns",
    "classify_r2",
    "classify_r4",
    "classify_r9",
    "dns_rule",
    "predict",
    "r2_rule",
    "r4_rule",
    "r9_rule",
    "rule_output_tool",
]
