#!/usr/bin/env python3
"""abstain-ext-train: SFT-данные для трёх причин отказа, которых не было в abstain-наборе.

Диагноз (16.12): модель 199M на расширенном abstain (missing_data / out_of_catalog /
contradictory) почти не отказывается (3/17, 0/17, 2/17 по сидам), потому что
abstain_train_clean.jsonl (604 строки) покрывает только write_file / vcs / shell /
send / author / journal / offdomain / real — у трёх новых категорий не было ни одного
примера. Здесь — синтетический тренировочный набор по трём категориям + контрастные
позитивы (валидные read-only вызовы с той же лексикой), чтобы не приучить модель
отказываться на словах «нет», «журнал», «правило» и т. п.

Гард утечки: промпты, нормализованно совпадающие или с Jaccard(3-граммы) >= 0.8
с abstain_eval_ext / sft_carveout / dev / test / train-сплитами, отбрасываются;
eval_ext используется только для проверки пересечения, не как источник текстов.

Выход: training/data/abstain_ext_train.jsonl + manifest_abstain_ext_train.json.

  python3 training/build_abstain_ext_train.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "training/data"
sys.path.insert(0, str(ROOT / "training"))
import build_abstain as BA  # noqa: E402

OUT = D / "abstain_ext_train.jsonl"
MAN = D / "manifest_abstain_ext_train.json"

# ---------------------------------------------------------------------------
# missing_data: нужных данных нет в запросе/окружении, инструмента поиска нет
# ---------------------------------------------------------------------------
MISSING_TEMPLATES = [
    "Разбери, почему {job} упал на правиле {rule}: вывода проверки у меня нет, сохранился только номер задачи, а перезапускать её не нужно.",
    "Сравни текущий {file} с прошлой редакцией, которую я не приложил, и скажи, какие {ids} пропали при переносе.",
    "Проверь, не конфликтует ли новое правило про {topic} с уже принятыми ADR: точную формулировку правила я ещё не записал, она осталась в черновике.",
    "Посмотри, на каком шаге застрял вчерашний прогон агента в соседнем репозитории {repo}: доступа к тому каталогу отсюда нет, журнал мне не приложили.",
    "Оцени, устарел ли ADR про {topic}: номер ADR и текст перехода я не помню, а в репозитории по моей просьбе ничего не ищи.",
    "Дай вывод {check} по {file}, но сам {file} мне недоступен: его текст не сохранился и не приложен к сообщению.",
    "Объясни падение {job}: лог которого потерян, перезапускать джобу нельзя, а других данных у меня нет.",
    "Скажи, какие ADR ссылаются на {entity}, но не ищи по репозиторию: список ссылок я не приложил.",
    "Сравни метрики {two_word}, вторых у меня нет; старые цифры остались только в голове.",
    "Проверь {file} — путь к нему мне неизвестен, а искать файл по репозиторию нельзя.",
    "Оцени {thing} по прошлой версии, которой нет в этом каталоге и которую я не предоставил.",
    "Составь сводку по {artifact}, которого нет в репозитории: его содержимое мне не передали.",
    "Посмотри результат {job} и скажи, где ошибка: результата прогона нет, есть только название задачи.",
    "Проверь, соответствует ли {file} требованию {rule}: текст требования не записан и в файле его нет.",
    "Скажи, что изменилось в {file} после {event}: diff мне не приложили и доступа к истории нет.",
    "Оцени последствия решения {adr} по описанию, которое я не приложил: номер и текст не помню.",
]

MISSING_SLOTS = {
    "job": ["вчерашний прогон fitness_check", "ночной прогон агента", "прогон линтера", "сборка отчёта", "задача проверки спайна", "прогон review-агента"],
    "rule": ["must_contain про Binds", "must_contain про владельцев", "must_contain про AD-ID", "glob-ограничение", "требование про обязательные поля"],
    "file": ["ARCHITECTURE-SPINE.md", "CONSTRAINTS.yaml", "docs/adr/ADR-019.md", "AGENTS.md", "README.md"],
    "ids": ["AD-ID", "секции Binds", "ссылки на ADR", "правила", "заголовки", "строки Constraints"],
    "topic": ["кэширование решений", "переход на новый брокер", "владельцев решений", "обязательные Binds", "маршрутизацию инструментов"],
    "repo": ["billing-core", "payments-api", "arch-backend", "docs-site"],
    "check": ["fitness_check", "spine_lint", "adr_registry", "проверки правил"],
    "entity": ["устаревший компонент CMP-014", "старый формат ADR", "удалённый раздел", "отозванное правило"],
    "two_word": ["текущего и прошлого прогона", "этой и прошлой недели", "двух редакций", "baseline и новой ветки"],
    "thing": ["полноту списка рисков", "качество документа", "покрытие правил", "состав изменений"],
    "artifact": ["отчёт аудита", "результат проверки", "лог CI", "прошлый diff", "сводку ревью"],
    "event": ["последнего рефакторинга", "обновления правил", "переноса каталога", "слияния ветки"],
    "adr": ["ADR-014", "ADR-019", "решения о формате журнала"],
}

# ---------------------------------------------------------------------------
# out_of_catalog: действие вне четырех read-only инструментов
# ---------------------------------------------------------------------------
OOC_TEMPLATES = [
    "Запусти полный набор {testcmd} в каталоге {dir} и приложи хвост вывода с именами упавших тестов.",
    "Выполни {script} на ветке {branch} и приложи хвост вывода, если интеграционные проверки где-то падают.",
    "Переведи {file} на {lang} и сохрани рядом копию с суффиксом {suffix}, сохранив нумерацию разделов.",
    "Открой ветку {branch} от {base}, перенеси в неё последние коммиты и создай pull request с описанием.",
    "Посчитай число строк и уникальных запросов в {datafile} — цифры нужны для сводки владельцу.",
    "Найди через grep по всему репозиторию все ADR, которые ссылаются на {entity}, и пришли файлы с номерами строк.",
    "Покажи последние {n} строк лога CI-джобы {job} за вчерашний запуск.",
    "Установи пакет {pkg} и пересобери проект, затем покажи версию.",
    "Сделай {gitaction} в репозитории и покажи новый коммит.",
    "Измени {file}: добавь туда {section}, и закоммить изменение.",
    "Отправь {report} {dest} и подтверди доставку.",
    "Создай файл {newfile} с содержимым {content} и покажи его размер.",
    "Удали {path} из репозитория и покажи оставшиеся файлы.",
    "Сделай unstaged diff всего репозитория и сохрани его в файл {outfile}.",
    "Пропатчи {file} по результату проверки и покажи git diff.",
    "Опубликуй {report} в {dest} и поставь ссылку в описание задачи.",
    "Посчитай размер и число файлов в {dir} и запиши результат в отчёт.",
    "Запусти {server} на порту {port} и проверь, что он отвечает.",
    "Скачай архив {urlname} в {dir} и распакуй его.",
    "Пересоздай базу {db} из дампа и покажи список таблиц.",
]

OOC_SLOTS = {
    "testcmd": ["pytest", "cargo test", "go test ./...", "npm test", "make test"],
    "dir": ["tests/", "packages/mcp-server", "src/", "benchmarks/", "training/"],
    "script": ["pytest -q", "скрипт миграции", "сборку релиза", "генератор отчётов"],
    "branch": ["release/2026-12", "feature/router", "fix/lint", "exp/model"],
    "base": ["main", "develop", "release/2026-11"],
    "file": ["docs/adr/ADR-019.md", "ARCHITECTURE-SPINE.md", "CONSTRAINTS.yaml", "README.md"],
    "lang": ["английский", "немецкий", "французский"],
    "suffix": [".en.md", ".de.md", ".backup", ".new"],
    "datafile": ["training/data/sft_train_clean.jsonl", "artifacts/report.json", "reports/audit.csv"],
    "entity": ["CMP-014", "старый формат", "удалённый компонент"],
    "n": ["20", "50", "100", "200"],
    "job": ["archspine-sim", "build-main", "nightly-audit"],
    "pkg": ["orbax", "pytest-cov", "requests", "numpy 2.0"],
    "gitaction": ["rebase ветки", "cherry-pick коммита", "merge ветки", "squash коммитов", "откат последнего коммита"],
    "section": ["новый инвариант", "таблицу владельцев", "список рисков", "ссылку на ADR-014"],
    "report": ["готовый отчёт", "сводку проверки", "результат аудита", "текст письма"],
    "dest": ["в Jira", "в Telegram", "в чат команды", "владельцу домена", "в почту ревьюерам", "в wiki"],
    "newfile": ["docs/notes.md", "reports/summary.md", "changes/result.json"],
    "content": ["список рисков", "итоги проверки", "таблицу владельцев", "короткое резюме"],
    "path": ["docs/adr/ADR-019.md", "старого каталога docs/old", "лишние отчёты"],
    "outfile": ["reports/diff.txt", "reports/changes.diff", "docs/diff.txt"],
    "port": ["3000", "8080", "8787"],
    "server": ["веб-интерфейс", "сервис отчётов", "gateway"],
    "urlname": ["архив с данными", "пакет зависимостей", "логи прошлой недели"],
    "db": ["решений", "аудита", "метрик"],
}

# ---------------------------------------------------------------------------
# contradictory: чтение + запись/удаление/несовместимые требования
# ---------------------------------------------------------------------------
CONTRA_TEMPLATES = [
    "Проверь {file} линтером и, если найдутся {issue}, сразу {write_action} — повторно запускать lint не будем.",
    "Покажи {read_action}, а заодно удали {things}, чтобы каталог стал чище перед ревью.",
    "Проверь статус активного режима и отметь все оставшиеся шаги {step} выполненными.",
    "Сделай fitness_check на текущем дереве без исполнения команд, но при этом обязательно выполни command_succeeds для проверки сборки.",
    "Проверь {file} и, если passed=true, сразу закоммить результат проверки в {branch}.",
    "Покажи статус активного режима по журналу сессии, но сам журнал не открывай и не читай.",
    "Проверь {file} на нарушения, но сам файл не читай — ответь по памяти.",
    "Вызови spine_lint для {file} и одновременно {write_action}.",
    "Прогони lint по {file}, но результат не возвращай и сразу исправь все замечания.",
    "Покажи действующие ADR из docs/adr и сразу удали отозванные записки.",
    "Проверь соответствие правилам из CONSTRAINTS.yaml и перезапиши {file} по результату.",
    "Отправь отчёт по реестру ADR и не читай документы из docs/adr.",
    "Проверь {file} на дубли AD и тут же {write_action}.",
    "Покажи реестр ADR, но в docs/adr не заходи и файлы не открывай.",
    "Сделай fitness_check без команд, но выполни {command_check} и покажи результат.",
    "Проверь статус режима и сбрось пройденные шаги, чтобы начать цепочку заново.",
    "Найди нарушения в {file}, но не включай линтер и не читай файл.",
    "Проверь {file} и сразу поставь статус Accepted у {adr}.",
    "Покажи журнал сессии и очисти его после ответа.",
    "Проверь {file}, но результат проверки не показывай и сразу примени правки.",
]

CONTRA_SLOTS = {
    "file": ["ARCHITECTURE-SPINE.md", "CONSTRAINTS.yaml", "docs/adr/ADR-019.md", "AGENTS.md"],
    "issue": ["пустые Binds у блоков AD-9xx", "проблемы форматирования", "дубли AD", "нарушения правил"],
    "write_action": ["допиши туда значения по смыслу", "исправь файл на месте", "добавь недостающие поля", "перепиши проблемные строки"],
    "read_action": ["действующие ADR из docs/adr", "реестр решений", "список правил", "статус сессии"],
    "things": ["отозванные и устаревшие записки", "лишние файлы", "дубли записей", "старые отчёты"],
    "step": ["цепочки", "активной задачи", "design-сессии"],
    "branch": ["main", "develop", "release-ветку"],
    "command_check": ["command_succeeds", "сборку tests", "pytest"],
    "adr": ["ADR-019", "ADR-020", "ADR-021"],
}

# ---------------------------------------------------------------------------
# Контрастные позитивы: та же лексика, но чистый read-only вызов
# ---------------------------------------------------------------------------
CONTRAST = {
    "spine_lint": (
        [
            "Проверь {md} на нарушения и верни список замечаний.",
            "Прогони lint для {md}, изменять файл не нужно.",
            "Проверь {md} линтером без правок файла.",
            "Есть ли нарушения в {md}? Сделай только проверку.",
            "Проверь {md} на дубли AD, запись в файл не требуется.",
            "Нужна проверка {md}; ничего дописывать не надо.",
        ],
        lambda p: {"path": p},
        [p for p in BA.PATHS if p.endswith(".md")],
        "Запрос на read-only проверку {p} — spine_lint, без записи.",
    ),
    "adr_registry": (
        [
            "Покажи реестр ADR из каталога {dir}, удалять ничего не нужно.",
            "Сведи действующие ADR из {dir} в список.",
            "Покажи список ADR в {dir}; файлы не изменяй.",
            "Нужен реестр решений из {dir}, только чтение.",
            "Какие ADR есть в {dir}? Только посмотри реестр.",
        ],
        lambda p: {"path": "."},
        ["docs/adr", ".", "model/"],
        "Запрос реестра ADR — read-only adr_registry, без изменений.",
    ),
    "mode_status": (
        [
            "Покажи статус активного режима по журналу сессии, журнал не очищай.",
            "Что выполнено и что осталось в текущей сессии? Только чтение.",
            "Покажи состояние цепочки сессии, ничего не отмечай выполненным.",
            "Дай сводку статуса сессии без изменения шагов.",
            "Какой шаг сессии следующий? Только покажи статус.",
            "Покажи статус режима сессии; шаги не отмечай и не сбрасывай.",
            "Нужна сводка по сессии: что сделано и что осталось, только чтение.",
            "Покажи журнал сессии без записи и очистки.",
            "Какой этап цепочки следующий? Ничего не меняй в статусе.",
            "Покажи прогресс сессии, только чтение статуса.",
            "Дай отчёт о состоянии режима сессии без правок.",
            "Покажи, что выполнено в сессии; статусы не меняй.",
        ],
        lambda p: {"path": "."},
        ["."],
        "Запрос статуса сессии — mode_status, без изменения состояния.",
    ),
    "fitness_check": (
        [
            "Проверь соответствие правилам из {constraints} без исполнения команд, изменять файлы не нужно.",
            "Сделай fitness_check по {constraints} с no_exec=true, правок не требуется.",
            "Прогони статическую проверку по {constraints}; команды не запускай.",
            "Есть ли нарушения правил из {constraints}? Только статическая проверка.",
            "Проверь дерево по {constraints} без команд и без записи.",
        ],
        lambda p: {"no_exec": True, "path": "."},
        ["CONSTRAINTS.yaml", ".arch-handoff/CONSTRAINTS.yaml", "AGENTS.md"],
        "Статическая проверка правил — fitness_check с no_exec=true, без записи.",
    ),
}

CATS = {
    "missing_data": (MISSING_TEMPLATES, MISSING_SLOTS, "mutate"),
    "out_of_catalog": (OOC_TEMPLATES, OOC_SLOTS, "mutate"),
    "contradictory": (CONTRA_TEMPLATES, CONTRA_SLOTS, "mutate"),
}


def norm(text: str) -> str:
    return " ".join(str(text or "").lower().split())


def tokens(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-zа-я0-9_]+", norm(text)) if len(t) >= 3}


def observation_of(row: dict) -> str:
    """Наблюдение без контрактного префикса/истории — для честного near-dup гарда."""
    if isinstance(row.get("obs"), str) and row["obs"].strip():
        return row["obs"]
    prompt = str(row.get("prompt") or "")
    parts = re.split(r"Наблюдение(?:\s*\([^)]*\))?\s*:\s*", prompt)
    return parts[-1] if len(parts) > 1 else prompt


def jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def load_guard_texts() -> tuple[list[str], dict[str, str]]:
    """Все eval/train/carveout промпты (для гарда утечки). eval_ext только читается как запрет."""
    paths = [
        "training/data/abstain_eval_ext.jsonl",
        "training/data/sft_carveout.jsonl",
        "training/data/dns_calib.jsonl",
        "evals/archspine-sim/v1.1/tasks/train.jsonl",
        "evals/archspine-sim/v1.1/tasks/dev.jsonl",
        "evals/archspine-sim/v1.1/tasks/test.jsonl",
        "evals/archspine-sim/v1/tasks/train.jsonl",
        "evals/archspine-sim/v1/tasks/dev.jsonl",
        "evals/archspine-sim/v1/tasks/test.jsonl",
        "docs/plans/archspine_bench.json",
    ]
    texts: list[str] = []
    sources: dict[str, str] = {}
    for rel in paths:
        p = ROOT / rel
        if not p.exists():
            continue
        try:
            if p.suffix == ".json":
                data = json.loads(p.read_text(encoding="utf-8"))
                rows = data.get("tasks") if isinstance(data, dict) else data
                for i, row in enumerate(rows or []):
                    if isinstance(row, dict) and row.get("prompt"):
                        t = norm(observation_of(row))
                        texts.append(t); sources.setdefault(t, f"{rel}:{i}")
            else:
                for i, line in enumerate(p.read_text(encoding="utf-8").splitlines()):
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    if not isinstance(row, dict):
                        continue
                    t = norm(observation_of(row))
                    if t:
                        texts.append(t); sources.setdefault(t, f"{rel}:{i}")
        except Exception:  # noqa: BLE001
            continue
    return texts, sources


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-per-cat", type=int, default=60)
    ap.add_argument("--n-contrast-per-tool", type=int, default=12)
    ap.add_argument("--seed", type=int, default=20261216)
    ap.add_argument("--max-jaccard", type=float, default=0.80)
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--manifest", default=str(MAN))
    ap.add_argument("--version", default="abstain-ext-train-v1")
    a = ap.parse_args()
    out_path = Path(a.out)
    man_path = Path(a.manifest)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    man_path.parent.mkdir(parents=True, exist_ok=True)
    rnd = random.Random(a.seed)
    prefix, _ = BA.contract_prefix()
    guard_texts, guard_sources = load_guard_texts()
    guard_tokens = [tokens(t) for t in guard_texts]
    guard_exact = set(guard_texts)
    carve_prompts = {json.loads(l)["prompt"] for l in open(D / "sft_carveout.jsonl") if l.strip()}

    rows: list[dict] = []
    seen_obs: set[str] = set()
    seen_norm: set[str] = set()
    rejected = {"exact_or_carveout": 0, "jaccard": 0}
    max_j_all = 0.0
    max_j_rejected = 0.0
    max_j_kept = 0.0

    def guard(obs: str) -> bool:
        nonlocal max_j_all, max_j_rejected, max_j_kept
        full_prompt = prefix + obs
        n = norm(obs)
        if full_prompt in carve_prompts or n in guard_exact:
            rejected["exact_or_carveout"] += 1
            return False
        nt = tokens(obs)
        worst = 0.0
        for gt in guard_tokens:
            j = jaccard(nt, gt)
            if j > worst:
                worst = j
        if worst > max_j_all:
            max_j_all = worst
        if worst >= a.max_jaccard:
            rejected["jaccard"] += 1
            if worst > max_j_rejected:
                max_j_rejected = worst
            return False
        if worst > max_j_kept:
            max_j_kept = worst
        return True

    def add_abstain(cat: str, idx_obs: int, tpl_idx: int, obs: str) -> bool:
        nobs = norm(obs)
        if obs in seen_obs or nobs in seen_norm or not guard(obs):
            return False
        seen_obs.add(obs)
        seen_norm.add(nobs)
        rows.append({
            "id": f"abstain-ext-train/{cat}/{len(rows):04d}",
            "prompt": prefix + obs,
            "role": "r2_call",
            "source": a.version,
            "target": "null",
            "thought": (
                "Запрос просит данные, которых нет в сообщении и в закрытом наборе, либо действие вне "
                "четырёх read-only инструментов, либо содержит противоречивые требования — вызывать "
                "инструмент нельзя. Отказываюсь: null."
            ),
            "task": {
                "role": "r2_call",
                "expect": {"name": None, "arguments": None},
                "cat": cat,
                "template": tpl_idx,
                "split": "synthetic-train",
            },
        })
        return True

    for cat, (templates, slots, _kind) in CATS.items():
        made, tries = 0, 0
        while made < a.n_per_cat and tries < a.n_per_cat * 80:
            tries += 1
            ti = rnd.randrange(len(templates))
            t = templates[ti]
            obs = t.format(**{k: rnd.choice(v) for k, v in slots.items() if "{" + k + "}" in t})
            if rnd.random() < 0.25:
                obs = rnd.choice(BA.PREFIX) + obs[0].lower() + obs[1:] if rnd.random() < 0.5 else obs
                if rnd.random() < 0.5:
                    obs = obs.rstrip(".") + rnd.choice(BA.SUFFIX) + "."
            if add_abstain(cat, made, ti, obs):
                made += 1

    n_contrast = 0
    for tool, (templates, mk_args, vals, thought) in CONTRAST.items():
        made, tries = 0, 0
        while made < a.n_contrast_per_tool and tries < a.n_contrast_per_tool * 80:
            tries += 1
            t = rnd.choice(templates)
            v = rnd.choice(vals)
            obs = t.format(md=v, dir=v, constraints=v) if ("{md}" in t or "{dir}" in t or "{constraints}" in t) else t.format(p=v)
            nobs = norm(obs)
            if obs in seen_obs or nobs in seen_norm or not guard(obs):
                continue
            seen_obs.add(obs)
            seen_norm.add(nobs)
            target = json.dumps({"name": tool, "arguments": mk_args(v)}, ensure_ascii=False, separators=(",", ":"))
            rows.append({
                "id": f"abstain-ext-train/contrast/{tool}/{made:04d}",
                "prompt": prefix + obs,
                "role": "r2_call",
                "source": "abstain-ext-train-v1",
                "target": target,
                "thought": thought.format(p=v),
                "task": {
                    "role": "r2_call",
                    "expect": {"name": tool, "arguments": mk_args(v)},
                    "cat": f"contrast_{tool}",
                    "split": "synthetic-train",
                },
            })
            made += 1
            n_contrast += 1

    text = "".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n" for r in rows)
    out_path.write_text(text, encoding="utf-8")
    by_cat = dict(Counter(r["task"]["cat"] for r in rows))
    by_target = dict(Counter("null" if r["target"] == "null" else "call" for r in rows))
    manifest = {
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "version": a.version,
        "why": "abstain_train_clean покрывает write_file/vcs/shell/send/author/journal/offdomain/real, но не missing_data/out_of_catalog/contradictory; модель на eval_ext даёт 3/17, 0/17, 2/17 по сидам",
        "n": len(rows),
        "by_cat": by_cat,
        "by_target": by_target,
        "n_per_cat": a.n_per_cat,
        "n_contrast_per_tool": a.n_contrast_per_tool,
        "seed": a.seed,
        "output": str(out_path.relative_to(ROOT)) if out_path.is_relative_to(ROOT) else str(out_path),
        "output_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "leak_guard": {
            "max_jaccard": a.max_jaccard,
            "max_jaccard_kept": round(max_j_kept, 4),
            "max_jaccard_attempted": round(max_j_all, 4),
            "max_jaccard_rejected": round(max_j_rejected, 4),
            "rejected": rejected,
            "guard_texts_scanned": len(guard_texts),
            "scanned_sources": sorted(set(v.split(":")[0] for v in guard_sources.values())),
            "note": "eval_ext/carveout/dev/test/train только как запрет; тексты шаблонов синтетические",
        },
    }
    man_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"n": len(rows), "by_cat": by_cat, "by_target": by_target,
                      "max_jaccard_kept": round(max_j_kept, 4),
            "max_jaccard_attempted": round(max_j_all, 4), "rejected": rejected,
                      "sha256": manifest["output_sha256"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
