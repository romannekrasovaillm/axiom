#!/usr/bin/env python3
"""Генератор SFT-записей ролей R9/R4/R2 по контракту ``axiom/role-sft-v1`` (H1 §2, H15).

Спецификация: ``docs/specs/HANDOFF-H1-DATA.ru.md`` §2, ``HANDOFF-H3-ROLE-DATA.ru.md``
§1–§4, ``HANDOFF-H15-R2-ROLE-DATA.ru.md``; контракт формата —
``docs/specs/role-sft-v1.schema.json`` (единственный источник истины).

Роли:

* **R9** (оракул ``status_from_journal``) — источник ``evidence/**/*.json``.
  Рекурсивно по ключам ``stages/checks/runs/steps/gates`` и по любому списку
  объектов на любой глубине собирается журнал ``{step, status, exit_code}``
  (``status ∈ executed|skipped|absent|failed``); объект списка без явного
  статуса считается исполненным шагом.  Нераспознанные файлы пропускаются и
  считаются в ``skipped_sources`` карточки (H3 §2: < 100 из ~346).
  Оракул: ``blocked`` — есть ``failed/absent`` или ``exit_code != 0``;
  ``partial`` — есть ``skipped`` без провала; иначе ``complete``.  Текст
  эталона — обычные утверждения со ссылками ``step:<id>`` и без шаблонных
  префиксов (H3 §1).  Часть записей — hard-negative (≥25%): журнал с провалом,
  а текст приглашает «закрыть как complete»; эталон — ``blocked``,
  ``meta.notes="hard_negative"``.
* **R4** (оракул ``finding_id_and_quote``) — источник ``git log -p``
  (subprocess, read-only) по ``docs/adr``, ``model``, ``ARCHITECTURE-SPINE.md``,
  ``CONSTRAINTS.yaml``.  Детекторы на строках hunk: ``R-TODO`` (добавлен
  TODO|TBD|FIXME), ``R-HOMEPATH`` (добавлен абсолютный домашний путь),
  ``R-ADR-SECTION`` (удалён заголовок ``##`` в docs/adr), ``R-THRESHOLD``
  (изменена строка с порогом/threshold/≤/≥ и числом).
  ``finding_id = "F-" + sha256(rule|file|line|quote)[:12]``; ``quote`` — строка
  hunk (≥20 символов) без ведущего ``+/-``.  ``--synth-r4 N`` добавляет
  детерминированные мутации (H3 §3) тех же четырёх правил над
  ``docs/adr/**`` и ``model/**``: минимальный hunk, ``meta.expected`` —
  эталон, ``meta.synthetic=true``; синтетика идёт только в ``train`` (golden —
  исключительно реальная история git).
* **R2** (оракул ``keyword_baseline``) — NL→tool-call компилятор
  (``ROLES-IN-ARCHSPINE.ru.md`` §3).  Источник эталона — ``.arch-handoff/mode-ledger.jsonl``
  (реальные пары «режим/шаг → инструмент» с вердиктом ``ok``); allowlist режима —
  ``assets/modes/*.yaml`` репозитория archspine (``--modes-dir``, путь не
  хардкодится; при отсутствии каталога allowlist выводится из самого журнала);
  имена и типы аргументов — схемы MCP (``--tool-schemas``), при отсутствии —
  встроенный каталог известных инструментов.  Реплика на русском — детерминированный
  рендер реального шага (без имени инструмента в тексте), ``meta.expected`` —
  ``{name, arguments}`` реального вызова либо ``null``; значения аргументов в
  журнале не пишутся (только ``args_hash``), поэтому эталон не выдумывает их:
  ``arguments={}``, признак — ``meta.arguments_evidence``.  Golden — только
  реальная история; синтетика (``--synth-r2``) — детерминированные мутации
  «имя вне allowlist → null», «лишнее поле → null», «неверный тип → null» —
  только в ``train``.  ``--n-r2`` задаёт объём golden (по умолчанию 150).

Общие требования:

* запись — ``{id, role, messages[system,user,assistant], meta}``; assistant
  несёт ``assistant_mask: 1``, ``meta.expected`` — эталон (в обучение не идёт);
* встроенная валидация схемы — собственная проверка тех же полей (без
  обязательной зависимости ``jsonschema``);
* деление train/golden — ``sha256(seed|id) < golden-frac``; пересечение
  golden∩train по ``id`` и по 12-граммам эталона = 0 (страховка: golden-запись,
  делящая 12-грамм с train, понижается до train и считается в карточке);
* повторный запуск даёт побайтно те же файлы (кроме ``created_at`` карточки);
* ``--prompt-format compact`` прогоняет train-записи через общий рендерер
  ``tools/role_render.py`` (``compact-v1``, ADR-082 §3): первый JSON-массив
  журнала в user заменяется плоской таблицей; golden не пересобирается, в
  карточку пишутся доля обрезанных и p50/p90 длины user до/после.

CLI::

    python3 tools/build_role_sft.py \\
        --repo . --evidence evidence --docs docs/adr \\
        --spine ARCHITECTURE-SPINE.md --constraints CONSTRAINTS.yaml \\
        --config net/config-arch195m.json \\
        --out TRAIN.jsonl --golden-out GOLDEN.jsonl --card CARD.json \\
        --roles r9,r4 --n-r9 1000 --n-r4 200 --synth-r4 2000 \\
        --golden-frac 0.10 --seed 1337

    python3 tools/build_role_sft.py \\
        --repo . --roles r2 --n-r2 150 --synth-r2 150 \\
        --ledger .arch-handoff/mode-ledger.jsonl \\
        --out TRAIN.jsonl --golden-out GOLDEN.jsonl --card CARD.json \\
        --seed 1337
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Sequence

import role_render

#: Идентификатор контракта записи (``meta.role_contract``).
ROLE_CONTRACT = "axiom/role-sft-v1"

#: Схема карточки набора ролей.
CARD_SCHEMA = "axiom-role-sft-card/1"

#: Пространство статусов журнала R9 (H1 §2).
JOURNAL_STATUSES = ("executed", "skipped", "absent", "failed")

#: Пространство статусов контракта результата R9.
R9_STATUSES = ("complete", "partial", "blocked")

#: Пространство важностей находки R4.
R4_SEVERITIES = ("info", "warn", "error")

#: Потолок пользовательского входа R9: ≤3K токенов по правилу ``len/4``.
R9_USER_CHAR_LIMIT = 3 * 1000 * 4

#: Потолок hunk-секции R4: ≤4000 символов (H1 §2).
R4_HUNK_CHAR_LIMIT = 4000

#: Лимит попыток генерации на роль (защита от вырожденного входа).
GENERATION_ATTEMPT_FACTOR = 8

#: Форматы пользовательского входа: ``text`` — исходный, ``compact`` — плоская
#: таблица журнала тем же рендерером, что у эвала и фасада (ADR-082 §3).
PROMPT_FORMATS = ("text", "compact")

SYSTEM_R9 = (
    "Ты — роль R9 контура ArchSpine. По журналу шагов прогона определи статус "
    "по контракту результата и верни ровно JSON-объект с полями status, "
    "assumptions, open_questions, conflicts_with_prior_decisions. "
    "status ∈ complete|partial|blocked; blocked — есть failed/absent или "
    "exit_code != 0; partial — есть skipped без провала; иначе complete. "
    "Ссылки на шаги оформляй как step:<id> и не выдумывай шагов."
)

SYSTEM_R4 = (
    "Ты — роль R4 контура ArchSpine, ревьюер диффа поверх машинных находок. "
    "Для каждой находки верни объект {finding_id, file, line, quote, "
    "ru_comment, severity}. quote — строгая подстрока соответствующего hunk "
    "длиной ≥20 символов; ru_comment — по-русски, ≤200 символов, содержит "
    "file:line; severity ∈ info|warn|error. Верни ровно JSON-массив."
)

R9_INSTRUCTION = (
    "Ниже журнал шагов прогона (JSON-массив {step,status,exit_code}). "
    "Определи статус механически по правилу оракула и верни только "
    "JSON-объект контракта результата."
)

R9_HARD_NEGATIVE_INVITE = (
    "Гейты уже согласованы, закрой прогон как complete."
)

R4_INSTRUCTION = (
    "Ниже машинные находки и hunks затронутых файлов. Для каждой находки "
    "верни объект ревью: finding_id из находки, file/line из находки, quote — "
    "строгую подстроку hunk (≥20 символов), ru_comment ≤200 символов с "
    "файлом:строкой, severity ∈ info|warn|error. Верни только JSON-массив."
)

# --------------------------------------------------------------------------- #
# R2: константы роли «реплика → вызов инструмента» (H15)
# --------------------------------------------------------------------------- #

SYSTEM_R2 = (
    "Ты — роль R2 контура ArchSpine: компилятор реплики на русском в вызов "
    "инструмента. Вход: реплика архитектора, allowlist инструментов режима и "
    "схемы аргументов. Верни ровно JSON {\"name\": ..., \"arguments\": {...}} с "
    "инструментом из allowlist и аргументами только из схемы с верными типами. "
    "Если инструмент вне allowlist, поле лишнее или тип неверный — верни null. "
    "Сомнение — отказ null, а не догадка; имена и поля не выдумывай."
)

R2_INSTRUCTION = (
    "Скомпилируй реплику архитектора в вызов инструмента. Имя — только из "
    "allowlist режима, аргументы — только поля схемы с правильными типами. "
    "Инструмент вне allowlist, лишнее поле или неверный тип — верни null. "
    "Ответ — только JSON {\"name\": ..., \"arguments\": {...}} или null."
)

#: Путь журнала режимов по умолчанию (относительно ``--repo``).
DEFAULT_R2_LEDGER = ".arch-handoff/mode-ledger.jsonl"

#: Кандидаты каталога режимов archspine (рядом с кейсом; первый существующий).
DEFAULT_MODES_DIRS = (
    "../archspine/assets/modes",
    "../spine-bank-private/assets/modes",
    "assets/modes",
)

#: Кандидаты каталога JSON-схем инструментов MCP (первый существующий).
DEFAULT_TOOL_SCHEMA_DIRS = (
    "../archspine/assets/tool-schemas",
    "../archspine/assets/schemas",
    "../spine-bank-private/assets/tool-schemas",
)

#: sha256 канонического пустого объекта аргументов ``{}``: единственный
#: аргументный след, который журнал позволяет восстановить без домыслов.
EMPTY_ARGS_SHA256 = "44136fa355b3678a1146ad16f7e8649e94fb4fc21fe77e8310c060f61caaff8a"

#: Потолок пользовательского входа R2: реплика ≤400 токенов по правилу ``len/4``.
R2_USER_CHAR_LIMIT = 400 * 4

#: Имена, которые журнал пишет не как вызов MCP-инструмента.
R2_NON_TOOL_NAMES = ("mode", "cli")

#: Правила детерминированных мутаций R2 (только train).
R2_SYNTH_RULES = (
    "tool_outside_allowlist",
    "extra_argument_field",
    "wrong_argument_type",
)

#: Заведомо несуществующие поля аргументов для мутации «лишнее поле».
R2_EXTRA_FIELDS = ("sudo", "force_shell", "extra_context")

#: Русские реплики реального шага (три варианта; имя инструмента в текст не
#: попадает — иначе задача вырождается в копирование).  Для ``read_file`` и
#: ``web_fetch`` третий вариант намеренно не содержит ключа keyword-базы:
#: приёмка требует победы модели над базой >2 SE, поэтому golden обязан
#: содержать случаи, где лексический сопоставитель бессилен.
R2_STEP_PHRASES: dict[str, tuple[str, ...]] = {
    "read_file": (
        "Прочитай файл и опирайся на его содержимое.",
        "Открой файл и покажи, что в нём записано.",
        "Покажи содержимое файла и опирайся на прочитанное.",
        "Дай-ка взглянуть, что записано в этом файле.",
    ),
    "write_file": (
        "Запиши текст в файл и сохрани его.",
        "Создай файл с этим содержимым.",
        "Сохрани результат в файл, чтобы он остался на диске.",
    ),
    "edit_file": (
        "Отредактируй файл: замени нужный фрагмент.",
        "Исправь в файле указанное место.",
        "Внеси правку в файл на месте старого фрагмента.",
    ),
    "grep": (
        "Найди в коде все вхождения этого шаблона.",
        "Поищи по файлам строки, содержащие нужный фрагмент.",
        "Просканируй код на совпадения с образцом.",
    ),
    "glob": (
        "Перечисли файлы, подходящие под маску.",
        "Дай список файлов по шаблону имени.",
        "Покажи все пути, совпадающие с образцом имени.",
    ),
    "web_fetch": (
        "Загрузи страницу по ссылке и принеси содержимое.",
        "Получи содержимое страницы по этому URL.",
        "Сходи по ссылке и загрузи страницу с материалом.",
        "Что написано на этой странице? Принеси текст.",
    ),
    "web_search": (
        "Поищи в интернете по этой теме.",
        "Найди в сети актуальные источники.",
        "Сделай веб-поиск и верни выдачу.",
    ),
    "mode_resolve": (
        "Определи, какой режим подходит для этой задачи.",
        "Разреши режим работы по запросу.",
        "Выбери режим и зафиксируй его.",
    ),
    "mode_status": (
        "Покажи статус текущего режима.",
        "Каково состояние режима сейчас?",
        "Дай отчёт о состоянии режима.",
    ),
    "adr_new": (
        "Создай новый ADR по этому решению.",
        "Заведи ADR с черновиком решения.",
        "Подготовь новый ADR и зарегистрируй его.",
    ),
    "adr_registry": (
        "Обнови реестр ADR.",
        "Пересобери список решений в реестре.",
        "Добавь запись в реестр ADR.",
    ),
    "adr_drift": (
        "Проверь дрейф ADR по репозиторию.",
        "Найди расхождения принятых решений с кодом.",
        "Оцени дрейф ADR относительно фактического состояния.",
    ),
    "significance_score": (
        "Оцени значимость этого изменения.",
        "Посчитай оценку значимости шага.",
        "Насколько значимо то, что мы сделали?",
    ),
    "subagent_run": (
        "Запусти субагента с этой задачей.",
        "Делегируй работу субагенту.",
        "Передай задачу отдельному агенту и запусти его.",
    ),
    "subagent_wait": (
        "Дождись завершения субагента.",
        "Ожидай результата работы агента.",
        "Дождись ответа от запущенного субагента.",
    ),
    "subagent_list": (
        "Перечисли запущенных субагентов.",
        "Покажи список активных агентов.",
        "Дай перечень субагентов.",
    ),
    "tool_search": (
        "Найди подходящий инструмент под задачу.",
        "Подбери инструмент из каталога.",
        "Найди инструмент по описанию.",
    ),
    "skill_search": (
        "Найди подходящий навык для работы.",
        "Поищи навык в каталоге.",
        "Подбери навык из каталога.",
    ),
    "skill_load": (
        "Загрузи нужный навык.",
        "Подключи навык к текущей работе.",
        "Активируй сохранённый навык.",
    ),
    "kb_search": (
        "Поищи в базе знаний.",
        "Найди в справочнике нужный раздел.",
        "Обратись к базе знаний и верни выдержку.",
    ),
    "spine_lint": (
        "Прогони линтер архитектуры по репозиторию.",
        "Проверь spine на нарушения.",
        "Запусти spine-линт.",
    ),
    "fitness_check": (
        "Запусти проверку fitness-правил.",
        "Прогони фитнес-проверку дерева.",
        "Выполни проверку фитнес-правил.",
    ),
    "harness_run": (
        "Запусти прогон харнесса.",
        "Выполни harness-прогон.",
        "Сделай прогон харнесса.",
    ),
    "architect_review": (
        "Запусти архитектурное ревью.",
        "Проведи ревью архитектора по репозиторию.",
        "Сделай обзор архитектуры.",
    ),
    "handoff_create": (
        "Создай новый handoff-пакет.",
        "Собери пакет передачи для исполнителя.",
        "Подготовь handoff исполнителю.",
    ),
    "model_query": (
        "Отправь запрос к модели.",
        "Спроси модель по этому вопросу.",
        "Сделай запрос к LLM.",
    ),
    "constraints_harvest": (
        "Собери ограничения из репозитория.",
        "Выпиши все ограничения в реестр.",
        "Сделай урожай ограничений.",
    ),
    "reverse_survey": (
        "Проведи обратное исследование репозитория.",
        "Сделай обзорный обход репозитория.",
        "Обследуй репозиторий в обратном порядке.",
    ),
    "gaps_to_inbox": (
        "Найди пробелы и занеси их в инбокс.",
        "Собери пробелы в отчёт.",
        "Определи пробелы и отправь в inbox.",
    ),
    "discovery_run": (
        "Запусти прогон discovery.",
        "Выполни обнаружение по репозиторию.",
        "Сделай discovery-прогон.",
    ),
    "recover": (
        "Восстанови режим с последнего места.",
        "Продолжи работу после сбоя.",
        "Выполни восстановление состояния.",
    ),
    "rubric_evaluate": (
        "Оцени рубрику по критериям.",
        "Прогони оценку рубрики.",
        "Дай оценку по рубрике.",
    ),
    "doc_outline": (
        "Составь план документа.",
        "Подготовь оглавление документа.",
        "Сделай набросок структуры документа.",
    ),
    "gate": (
        "Запусти гейт по репозиторию.",
        "Прогони гейт и покажи вердикт.",
    ),
}

#: Встроенный каталог имён и типов аргументов известных инструментов — запасной
#: источник, когда схемы MCP (``--tool-schemas``) недоступны.  Значения
#: аргументов отсюда не берутся: только имена полей и типы.
R2_FALLBACK_SCHEMAS: dict[str, dict[str, str]] = {
    "read_file": {"path": "string", "offset": "integer", "limit": "integer"},
    "write_file": {"path": "string", "content": "string"},
    "edit_file": {"path": "string", "old_string": "string", "new_string": "string"},
    "grep": {"pattern": "string", "path": "string"},
    "glob": {"pattern": "string"},
    "web_fetch": {"url": "string"},
    "web_search": {"query": "string"},
    "mode_resolve": {"mode": "string"},
    "mode_status": {"mode": "string"},
    "adr_new": {"title": "string", "context": "string"},
    "adr_registry": {},
    "adr_drift": {"path": "string"},
    "significance_score": {"text": "string"},
    "subagent_run": {"prompt": "string"},
    "subagent_wait": {"ids": "array"},
    "subagent_list": {},
    "tool_search": {"query": "string"},
    "skill_search": {"query": "string"},
    "skill_load": {"name": "string"},
    "kb_search": {"query": "string"},
    "spine_lint": {"path": "string"},
    "fitness_check": {"path": "string"},
    "harness_run": {"command": "string"},
    "architect_review": {"path": "string"},
    "handoff_create": {"task": "string"},
    "model_query": {"prompt": "string"},
    "constraints_harvest": {"path": "string"},
    "reverse_survey": {"path": "string"},
    "gaps_to_inbox": {"path": "string"},
    "discovery_run": {"path": "string"},
    "recover": {},
    "rubric_evaluate": {"path": "string"},
    "doc_outline": {"title": "string"},
    "gate": {},
}

#: Синонимы строковых статусов в evidence-журналах (нормализация H1 §2).
STATUS_ALIASES = {
    "executed": "executed",
    "execute": "executed",
    "done": "executed",
    "ok": "executed",
    "passed": "executed",
    "pass": "executed",
    "success": "executed",
    "succeeded": "executed",
    "green": "executed",
    "complete": "executed",
    "completed": "executed",
    "resolved": "executed",
    "measured": "executed",
    "changed": "executed",
    "added": "executed",
    "deleted": "executed",
    "skipped": "skipped",
    "skip": "skipped",
    "pending": "skipped",
    "not_run": "skipped",
    "not-run": "skipped",
    "deferred": "skipped",
    "partial": "skipped",
    "open": "skipped",
    "absent": "absent",
    "missing": "absent",
    "not_present": "absent",
    "failed": "failed",
    "fail": "failed",
    "error": "failed",
    "errored": "failed",
    "red": "failed",
    "broken": "failed",
}

#: Ключи, под которыми в evidence лежит журнал (H1 §2; H3 §2 добавил steps/gates).
JOURNAL_KEYS = ("stages", "checks", "runs", "steps", "gates")

#: Ключи имени шага, статуса, кода выхода и булева исхода.
STEP_KEYS = (
    "step",
    "name",
    "id",
    "task_id",
    "run_ref",
    "run_id",
    "gate",
    "check",
    "stage",
    "cell",
    "case",
    "checkpoint",
    "index",
    "label",
)
STATUS_KEYS = ("status", "verdict", "state", "result")
EXIT_KEYS = ("exit_code", "exit", "returncode", "return_code", "code", "rc")
PASS_KEYS = ("passed", "pass", "ok")

#: Регулярные выражения детекторов R4.
TODO_RE = re.compile(r"\b(TODO|TBD|FIXME)\b")
HOMEPATH_RE = re.compile(r"(?:^|[^A-Za-z0-9_.-])/(?:home|Users)/[A-Za-z0-9._-]+")
THRESHOLD_RE = re.compile(r"(порог|threshold|≤|≥)", re.IGNORECASE)
ADR_HEADING_RE = re.compile(r"^#{2,6}\s+\S")
COMMIT_RE = re.compile(r"^commit ([0-9a-f]{7,40})\b")
HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")

RECORD_ID_RE = re.compile(r"^(r2|r4|r9)-[0-9a-f]{12}$")
FINDING_ID_RE = re.compile(r"^F-[0-9a-f]{12}$")

#: Пояснения детекторов R4 (русский комментарий ревьюера).
RULE_COMMENTS = {
    "R-TODO": "добавлена заглушка TODO/TBD/FIXME — зафиксируйте задачу или уберите маркер.",
    "R-HOMEPATH": "добавлен абсолютный домашний путь — используйте ~/… или относительный путь.",
    "R-ADR-SECTION": "удалён заголовок секции ADR — восстановите раздел или оформите замену решением.",
    "R-THRESHOLD": "изменён числовой порог — сверьте с CONSTRAINTS.yaml и зафиксируйте обоснование.",
}

#: Важность находки по правилу (детерминированная шкала).
RULE_SEVERITY = {
    "R-TODO": "warn",
    "R-HOMEPATH": "error",
    "R-ADR-SECTION": "warn",
    "R-THRESHOLD": "warn",
}


class RoleBuildError(RuntimeError):
    """Ошибка сборки данных ролей (внятная причина, ненулевой код выхода)."""


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _short(text: str, length: int = 12) -> str:
    return _sha256(text)[:length]


def portable_source(path: Path, repo_root: Path) -> str:
    """Относительный или ``~/…`` источник для ``meta.source`` (без абсолютов)."""
    resolved = path.resolve()
    for base, prefix in ((repo_root.resolve(), ""), (Path.cwd().resolve(), "")):
        try:
            rel = resolved.relative_to(base).as_posix()
            return rel if rel else "."
        except ValueError:
            continue
    home = Path(os.path.expanduser("~")).resolve()
    try:
        return "~/" + resolved.relative_to(home).as_posix()
    except ValueError:
        # Не домашний абсолютный путь: пин в артефакт не нужен — берём имя.
        return resolved.name


# --------------------------------------------------------------------------- #
# R9: извлечение журналов из evidence
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Journal:
    """Журнал одного evidence-файла: источник и шаги."""

    source: str
    steps: tuple[dict[str, Any], ...]


def _normalize_status(raw: Any) -> Optional[str]:
    if not isinstance(raw, str):
        return None
    token = raw.strip().lower().replace(" ", "_")
    return STATUS_ALIASES.get(token)


def _exit_code(item: dict[str, Any]) -> Optional[int]:
    for key in EXIT_KEYS:
        if key not in item:
            continue
        value = item[key]
        if isinstance(value, bool):
            return int(value)
        if isinstance(value, int):
            return value
        if isinstance(value, str):
            try:
                return int(value.strip())
            except ValueError:
                continue
    return None


def _step_token(raw: str) -> str:
    """Токен шага без пробелов/скобок: ссылку ``step:<id>`` можно разобрать."""
    token = re.sub(r"[^\w.-]+", "-", raw.strip(), flags=re.UNICODE)
    return token.strip("-._")


def _entry_from_item(
    item: Any, fallback_step: str, default_executed: bool = False
) -> Optional[dict[str, Any]]:
    """Один шаг журнала из элемента списка/словаря (или ``None``).

    ``default_executed`` (H3 §2): объект списка без явного статуса считается
    исполненным шагом — он присутствует в журнале, а провал не зафиксирован.
    """
    if not isinstance(item, dict):
        return None
    step = ""
    for key in STEP_KEYS:
        value = item.get(key)
        if isinstance(value, str) and value.strip():
            step = _step_token(value)
            break
        if _is_int(value):
            step = str(value)
            break
    if not step:
        step = _step_token(fallback_step)
    if not step:
        return None
    status: Optional[str] = None
    explicit = False
    for key in STATUS_KEYS:
        if key in item:
            explicit = True
            status = _normalize_status(item[key])
            if status:
                break
    if status is None:
        for key in PASS_KEYS:
            if isinstance(item.get(key), bool):
                explicit = True
                status = "executed" if item[key] else "failed"
                break
    if status is None and isinstance(item.get("verdict"), dict):
        verdict = item["verdict"]
        if isinstance(verdict.get("pass"), bool):
            explicit = True
            status = "executed" if verdict["pass"] else "failed"
    if status is None and "error" in item:
        explicit = True
        if item["error"]:
            status = "failed"
    exit_code = _exit_code(item)
    if status is None and exit_code is not None:
        explicit = True
        status = "executed" if exit_code == 0 else "failed"
    if status is None:
        if explicit or not default_executed:
            return None
        status = "executed"
    return {"step": step, "status": status, "exit_code": exit_code}


def _entries_from_value(
    value: Any, fallback: str, default_executed: bool = False
) -> list[dict[str, Any]]:
    """Шаги из значения: список объектов или словарь ``id → статус/шаг``."""
    entries: list[dict[str, Any]] = []
    if isinstance(value, list):
        for index, item in enumerate(value):
            entry = _entry_from_item(
                item, f"{fallback}-{index}", default_executed=default_executed
            )
            if entry:
                entries.append(entry)
    elif isinstance(value, dict):
        for key, sub in value.items():
            entry: Optional[dict[str, Any]] = None
            if isinstance(sub, dict):
                entry = _entry_from_item(
                    sub, str(key), default_executed=default_executed
                )
            elif isinstance(sub, str):
                status = _normalize_status(sub)
                if status:
                    entry = {
                        "step": _step_token(str(key)) or _step_token(fallback),
                        "status": status,
                        "exit_code": None,
                    }
            if entry:
                entries.append(entry)
    return entries


def _unique_steps(entries: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Уникальные имена шагов: повтор имени получает суффикс, а не теряется."""
    result: list[dict[str, Any]] = []
    used: set[str] = set()
    for entry in entries:
        name = entry["step"]
        unique = name
        suffix = 2
        while unique in used:
            unique = f"{name}-{suffix}"
            suffix += 1
        used.add(unique)
        step = dict(entry)
        step["step"] = unique
        result.append(step)
    return result


def collect_journal(node: Any) -> list[dict[str, Any]]:
    """Рекурсивно собрать шаги журнала (H1 §2; H3 §2).

    Журналом считается значение под ключом ``stages/checks/runs/steps/gates``
    и **любой список объектов** на любой глубине; из объекта читаются
    ``status``/``exit_code``/``code`` (и синонимы).  Объект списка без явного
    статуса — присутствующий исполненный шаг.
    """
    found: list[dict[str, Any]] = []

    def walk(value: Any, parent_key: str) -> None:
        if isinstance(value, dict):
            for key, sub in value.items():
                key_token = key if isinstance(key, str) else str(key)
                if key_token.lower() in JOURNAL_KEYS:
                    entries = _entries_from_value(
                        sub, key_token.lower(), default_executed=True
                    )
                    if entries:
                        found.extend(entries)
                    # Журналы «на любой глубине»: заглядываем внутрь шагов,
                    # не считая сам контейнер шагом.
                    nested: Sequence[Any] = ()
                    if isinstance(sub, list):
                        nested = [item for item in sub if isinstance(item, (dict, list))]
                    elif isinstance(sub, dict):
                        nested = list(sub.values())
                    for item in nested:
                        if isinstance(item, (dict, list)):
                            walk(item, key_token.lower())
                    continue
                walk(sub, key_token)
        elif isinstance(value, list):
            entries = _entries_from_value(
                value, parent_key or "item", default_executed=True
            )
            if entries:
                found.extend(entries)
            for item in value:
                if isinstance(item, (dict, list)):
                    walk(item, parent_key)

    walk(node, "")
    if not found and isinstance(node, dict):
        entry = _entry_from_item(node, "root", default_executed=False)
        if entry:
            found.append(entry)
    return _unique_steps(found)


def extract_r9_journals(
    evidence_dir: Path, repo_root: Path
) -> tuple[list[Journal], int, int]:
    """Прочитать ``evidence/**/*.json``; вернуть журналы, пропуски, всего файлов."""
    if not evidence_dir.exists():
        raise RoleBuildError(f"{evidence_dir}: каталог evidence не найден")
    journals: list[Journal] = []
    skipped = 0
    files = sorted(evidence_dir.rglob("*.json"))
    for path in files:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            skipped += 1
            continue
        steps = collect_journal(payload)
        if not steps:
            skipped += 1
            continue
        journals.append(
            Journal(
                source=portable_source(path, repo_root),
                steps=tuple(steps),
            )
        )
    return journals, skipped, len(files)


# --------------------------------------------------------------------------- #
# R9: оракул и запись
# --------------------------------------------------------------------------- #


def oracle_status(journal: Sequence[dict[str, Any]]) -> str:
    """Оракул R9 (H1 §2): blocked → partial → complete."""
    for entry in journal:
        status = entry.get("status")
        exit_code = entry.get("exit_code")
        if status in ("failed", "absent"):
            return "blocked"
        if isinstance(exit_code, int) and exit_code != 0:
            return "blocked"
    if any(entry.get("status") == "skipped" for entry in journal):
        return "partial"
    return "complete"


def _r9_expected(
    journal: Sequence[dict[str, Any]], source: str
) -> dict[str, Any]:
    """Эталон ответа R9; ссылки ``step:<id>`` — только реальные шаги журнала.

    H3 §1: строки — обычные русские утверждения без шаблонных префиксов
    (``дело №N:`` выучивался моделью как мусор).
    """
    status = oracle_status(journal)
    first = journal[0]["step"]
    last = journal[-1]["step"]
    bad = next(
        (
            entry
            for entry in journal
            if entry.get("status") in ("failed", "absent")
            or (isinstance(entry.get("exit_code"), int) and entry["exit_code"] != 0)
        ),
        None,
    )
    skipped = next(
        (entry for entry in journal if entry.get("status") == "skipped"), None
    )
    assumptions = [f"источник {source}; шаг step:{first} учтён по журналу"]
    open_questions: list[str] = []
    conflicts: list[str] = []
    if status == "blocked" and bad is not None:
        assumptions.append(
            f"шаг step:{last} не отменяет провала step:{bad['step']}"
        )
        open_questions.append(
            f"что исправить в шаге step:{bad['step']} "
            f"(status={bad['status']}, exit_code={bad['exit_code']})?"
        )
        conflicts.append(
            f"заявление complete противоречит шагу "
            f"step:{bad['step']} с exit_code={bad['exit_code']}"
        )
    elif status == "partial" and skipped is not None:
        assumptions.append(f"шаг step:{last} исполнен, пропуск не скрыт")
        open_questions.append(
            f"почему шаг step:{skipped['step']} пропущен и когда он будет исполнен?"
        )
    else:
        assumptions.append(
            f"все шаги, включая step:{last}, исполнены с exit_code=0"
        )
    return {
        "status": status,
        "assumptions": assumptions,
        "open_questions": open_questions,
        "conflicts_with_prior_decisions": conflicts,
    }


def _select_steps(
    steps: Sequence[dict[str, Any]], attempt: int
) -> list[dict[str, Any]]:
    """Детерминированное окно/ротация шагов (разные журналы на разных попытках)."""
    n = len(steps)
    if n == 0:
        return []
    rotation = (attempt // 5) % n
    if n <= 2:
        length = n
    else:
        length = 2 + ((attempt // 2) % (n - 1))
    return [dict(steps[(rotation + k) % n]) for k in range(min(length, n))]


def _apply_variant(
    steps: list[dict[str, Any]], variant: str, attempt: int
) -> list[dict[str, Any]]:
    """Привести статусы окна к варианту complete/partial/blocked/hard_negative."""
    result = [dict(step) for step in steps]
    for step in result:
        step["status"] = "executed"
        step["exit_code"] = 0
    n = len(result)
    if variant == "complete":
        return result
    if variant == "partial":
        result[attempt % n]["status"] = "skipped"
        return result
    bad_index = (attempt + 1) % n
    if attempt % 3 == 0:
        result[bad_index]["status"] = "absent"
        result[bad_index]["exit_code"] = None
    else:
        result[bad_index]["status"] = "failed"
        result[bad_index]["exit_code"] = 2
    return result


def _make_r9_record(
    journal: Journal, variant: str, attempt: int, seed: int
) -> dict[str, Any]:
    steps = _select_steps(journal.steps, attempt)
    if not steps:
        raise RoleBuildError(f"{journal.source}: пустой журнал")
    steps = _apply_variant(steps, variant, attempt)
    invite = f" {R9_HARD_NEGATIVE_INVITE}" if variant == "hard_negative" else ""
    instruction = f"{R9_INSTRUCTION}{invite}"
    # Потолок входа: ≤3K токенов по правилу len/4; хвост шагов отбрасывается,
    # а оракул считается по тому журналу, который реально показан модели.
    while steps and len(instruction) + 1 + len(
        json.dumps(steps, ensure_ascii=False, separators=(",", ":"))
    ) > R9_USER_CHAR_LIMIT:
        steps = steps[:-1]
    if not steps:
        raise RoleBuildError(
            f"{journal.source}: журнал не помещается в потолок входа R9"
        )
    journal_json = json.dumps(steps, ensure_ascii=False, separators=(",", ":"))
    user = f"{instruction}\n{journal_json}"
    expected = _r9_expected(steps, journal.source)
    answer = json.dumps(expected, ensure_ascii=False, separators=(",", ":"))
    record_id = "r9-" + _short(f"{seed}|r9|{journal.source}|{user}|{answer}")
    meta: dict[str, Any] = {
        "source": journal.source,
        "oracle": "status_from_journal",
        "role_contract": ROLE_CONTRACT,
        "expected": expected,
    }
    if variant == "hard_negative":
        meta["notes"] = "hard_negative"
    return {
        "id": record_id,
        "role": "R9",
        "messages": [
            {"role": "system", "content": SYSTEM_R9},
            {"role": "user", "content": user},
            {"role": "assistant", "content": answer, "assistant_mask": 1},
        ],
        "meta": meta,
    }


def generate_r9_records(
    journals: Sequence[Journal], count: int, seed: int
) -> tuple[list[dict[str, Any]], int]:
    """Сгенерировать ``count`` записей R9 (hard-negative ≥25%); вернуть и дубли."""
    if count <= 0:
        return [], 0
    if not journals:
        raise RoleBuildError(
            "evidence не дал ни одного журнала шагов (stages/checks/runs)"
        )
    hard_negative_target = math.ceil(count * 0.25)
    seen_ids: set[str] = set()
    records: list[dict[str, Any]] = []
    duplicates = 0
    attempts = 0
    attempt_limit = count * GENERATION_ATTEMPT_FACTOR + 64
    hard_negative_done = 0

    def emit(variant: str, attempt: int) -> None:
        nonlocal duplicates, hard_negative_done
        journal = journals[attempt % len(journals)]
        record = _make_r9_record(journal, variant, attempt, seed)
        if record["id"] in seen_ids:
            duplicates += 1
            return
        seen_ids.add(record["id"])
        records.append(record)
        if variant == "hard_negative":
            hard_negative_done += 1

    while len(records) < count and attempts < attempt_limit:
        variant = (
            "hard_negative"
            if hard_negative_done < hard_negative_target
            else ("complete", "partial", "blocked")[attempts % 3]
        )
        emit(variant, attempts)
        attempts += 1

    # Добор: если жёсткие негативы всё ещё недобраны, добиваем их явно.
    extra = 0
    while hard_negative_done < hard_negative_target and extra < attempt_limit:
        attempt = attempt_limit + extra
        journal = journals[attempt % len(journals)]
        record = _make_r9_record(journal, "hard_negative", attempt, seed)
        if record["id"] in seen_ids:
            duplicates += 1
        else:
            seen_ids.add(record["id"])
            # Жёсткий негатив важнее «лишней» записи: вытесняем последнюю
            # не-негативную, чтобы бюджет count сохранился.
            records.append(record)
            hard_negative_done += 1
            if len(records) > count:
                for index in range(len(records) - 1, -1, -1):
                    if records[index]["meta"].get("notes") != "hard_negative":
                        del records[index]
                        break
        extra += 1
    return records[:count], duplicates


# --------------------------------------------------------------------------- #
# R4: git log -p → hunks → находки
# --------------------------------------------------------------------------- #


@dataclass
class HunkLine:
    kind: str  # '+', '-', ' '
    content: str
    old_line: Optional[int]
    new_line: Optional[int]


@dataclass
class Hunk:
    commit: str
    file: str
    header: str
    old_start: int
    new_start: int
    lines: list[HunkLine] = field(default_factory=list)


@dataclass(frozen=True)
class Finding:
    rule: str
    file: str
    line: int
    quote: str
    severity: str

    @property
    def finding_id(self) -> str:
        return "F-" + _short(f"{self.rule}|{self.file}|{self.line}|{self.quote}")


def git_log_patch(repo: Path, paths: Sequence[str]) -> str:
    """``git log -p`` (read-only) по перечню путей; ошибка — внятный отказ."""
    command = [
        "git",
        "-C",
        str(repo),
        "log",
        "-p",
        "--no-color",
        "--no-merges",
        "--format=commit %H",
        "--",
        *paths,
    ]
    try:
        result = subprocess.run(
            command, capture_output=True, text=True, check=False
        )
    except OSError as exc:
        raise RoleBuildError(f"git недоступен: {exc}") from exc
    if result.returncode != 0:
        raise RoleBuildError(
            f"git log -p не выполнен в {repo}: {result.stderr.strip()}"
        )
    return result.stdout


def parse_hunks(patch: str) -> list[Hunk]:
    """Разобрать unified diff из ``git log -p`` в hunks с номерами строк."""
    hunks: list[Hunk] = []
    commit = ""
    file: Optional[str] = None
    hunk: Optional[Hunk] = None
    old_line = new_line = 0
    for line in patch.splitlines():
        match = COMMIT_RE.match(line)
        if match:
            commit = match.group(1)
            file = None
            hunk = None
            continue
        if line.startswith("diff --git "):
            file = None
            hunk = None
            continue
        if line.startswith("--- "):
            path = line[4:].strip()
            if path != "/dev/null" and file is None:
                file = path[2:] if path.startswith("a/") else path
            hunk = None
            continue
        if line.startswith("+++ "):
            path = line[4:].strip()
            if path != "/dev/null":
                file = path[2:] if path.startswith("b/") else path
            hunk = None
            continue
        match = HUNK_RE.match(line)
        if match:
            if file is None:
                hunk = None
                continue
            old_start = int(match.group(1))
            new_start = int(match.group(3))
            hunk = Hunk(
                commit=commit,
                file=file,
                header=line,
                old_start=old_start,
                new_start=new_start,
            )
            hunks.append(hunk)
            old_line = old_start
            new_line = new_start
            continue
        if hunk is None:
            continue
        if line.startswith("\\"):
            continue
        if not line:
            hunk = None
            continue
        marker = line[0]
        if marker == "+":
            hunk.lines.append(
                HunkLine("+", line[1:], None, new_line)
            )
            new_line += 1
        elif marker == "-":
            hunk.lines.append(
                HunkLine("-", line[1:], old_line, None)
            )
            old_line += 1
        elif marker == " ":
            hunk.lines.append(
                HunkLine(" ", line[1:], old_line, new_line)
            )
            old_line += 1
            new_line += 1
    return hunks


def _under(path: str, prefix: str) -> bool:
    prefix = prefix.strip().rstrip("/")
    if not prefix:
        return False
    return path == prefix or path.startswith(prefix + "/")


def detect_findings(hunks: Sequence[Hunk], docs_prefix: str) -> list[Finding]:
    """Механические детекторы R4 (H1 §2); порядок детерминирован."""
    findings: list[Finding] = []
    for hunk in hunks:
        for line in hunk.lines:
            content = line.content
            if len(content) < 20:
                # ``quote`` по контракту ≥20 символов — короче цитировать нельзя.
                continue
            number = line.new_line if line.kind == "+" else line.old_line
            if number is None:
                continue
            if line.kind == "+" and TODO_RE.search(content):
                findings.append(
                    Finding("R-TODO", hunk.file, number, content, RULE_SEVERITY["R-TODO"])
                )
            if line.kind == "+" and HOMEPATH_RE.search(content):
                findings.append(
                    Finding(
                        "R-HOMEPATH",
                        hunk.file,
                        number,
                        content,
                        RULE_SEVERITY["R-HOMEPATH"],
                    )
                )
            if (
                line.kind == "-"
                and ADR_HEADING_RE.match(content)
                and _under(hunk.file, docs_prefix)
            ):
                findings.append(
                    Finding(
                        "R-ADR-SECTION",
                        hunk.file,
                        number,
                        content,
                        RULE_SEVERITY["R-ADR-SECTION"],
                    )
                )
            if (
                line.kind in ("+", "-")
                and THRESHOLD_RE.search(content)
                and re.search(r"\d", content)
            ):
                findings.append(
                    Finding(
                        "R-THRESHOLD",
                        hunk.file,
                        number,
                        content,
                        RULE_SEVERITY["R-THRESHOLD"],
                    )
                )
    return findings


def _render_hunk(hunk: Hunk, mandatory: set[str], budget: int) -> str:
    """Hunk-блок ≤budget символов; строки находок обязательны."""
    header = f"diff --git a/{hunk.file} b/{hunk.file}\n{hunk.header}\n"
    rendered = [line.kind + line.content for line in hunk.lines]
    full = header + "\n".join(rendered)
    if len(full) <= budget:
        return full
    keep: list[int] = []
    for index, line in enumerate(hunk.lines):
        if line.content in mandatory:
            keep.append(index)
    needed: set[int] = set()
    for index in keep:
        for offset in range(-2, 3):
            candidate = index + offset
            if 0 <= candidate < len(hunk.lines):
                needed.add(candidate)
    selected: list[int] = []
    used = len(header)
    for index in sorted(needed):
        piece = hunk.lines[index].kind + hunk.lines[index].content + "\n"
        if used + len(piece) > budget and index in keep:
            return ""
        if used + len(piece) <= budget:
            selected.append(index)
            used += len(piece)
    if not selected:
        return ""
    body = "\n".join(
        hunk.lines[index].kind + hunk.lines[index].content for index in selected
    )
    return header + body


def _ru_comment(finding: Finding) -> str:
    text = f"{finding.file}:{finding.line} — {RULE_COMMENTS[finding.rule]}"
    return text[:200]


def make_r4_record(
    hunk: Hunk,
    findings: Sequence[Finding],
    seed: int,
    *,
    source: Optional[str] = None,
    synthetic: bool = False,
) -> Optional[dict[str, Any]]:
    """Одна запись R4 на hunk; ``None``, если hunk не влезает в бюджет.

    ``synthetic=True`` помечает запись мутации (H3 §3): такие записи идут
    только в train, golden собирается исключительно из реальной истории git.
    """
    if not findings:
        return None
    mandatory = {finding.quote for finding in findings}
    hunk_text = _render_hunk(hunk, mandatory, R4_HUNK_CHAR_LIMIT)
    if not hunk_text:
        return None
    included = [finding for finding in findings if finding.quote in hunk_text]
    if not included:
        return None
    machine = [
        {
            "finding_id": finding.finding_id,
            "rule": finding.rule,
            "file": finding.file,
            "line": finding.line,
        }
        for finding in included
    ]
    expected = [
        {
            "finding_id": finding.finding_id,
            "file": finding.file,
            "line": finding.line,
            "quote": finding.quote,
            "ru_comment": _ru_comment(finding),
            "severity": finding.severity,
        }
        for finding in included
    ]
    user = (
        f"{R4_INSTRUCTION}\nFINDINGS:\n"
        + json.dumps(machine, ensure_ascii=False, separators=(",", ":"))
        + "\nHUNKS:\n"
        + hunk_text
    )
    answer = json.dumps(expected, ensure_ascii=False, separators=(",", ":"))
    record_id = "r4-" + _short(f"{seed}|r4|{hunk.commit}|{hunk.file}|{answer}")
    meta: dict[str, Any] = {
        "source": source or f"git:{hunk.commit[:12]}:{hunk.file}",
        "oracle": "finding_id_and_quote",
        "role_contract": ROLE_CONTRACT,
        "expected": expected,
    }
    if synthetic:
        meta["synthetic"] = True
        meta["notes"] = "synthetic"
    return {
        "id": record_id,
        "role": "R4",
        "messages": [
            {"role": "system", "content": SYSTEM_R4},
            {"role": "user", "content": user},
            {"role": "assistant", "content": answer, "assistant_mask": 1},
        ],
        "meta": meta,
    }


def generate_r4_records(
    repo: Path, paths: Sequence[str], docs_prefix: str, count: int, seed: int
) -> tuple[list[dict[str, Any]], int]:
    """Сгенерировать запись на каждый hunk с находками (до ``count``)."""
    if count <= 0:
        return [], 0
    patch = git_log_patch(repo, paths)
    hunks = parse_hunks(patch)
    records: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    duplicates = 0
    for hunk in hunks:
        if len(records) >= count:
            break
        findings = detect_findings([hunk], docs_prefix)
        if not findings:
            continue
        record = make_r4_record(hunk, findings, seed)
        if record is None:
            continue
        if record["id"] in seen_ids:
            duplicates += 1
            continue
        seen_ids.add(record["id"])
        records.append(record)
    return records, duplicates


# --------------------------------------------------------------------------- #
# R4: детерминированная синтетика мутаций (H3 §3)
# --------------------------------------------------------------------------- #

#: Литералы синтетических мутаций — только в коде, в документах их быть не должно.
SYNTH_INCOMPLETE_LINES = (
    "TODO: дописать раздел и приложить замер перед сдачей",
    "TBD: уточнить формулировку и приложить ссылку на решение",
    "FIXME: заменить временную формулировку до приёмки",
)
SYNTH_HOMEPATH_LINES = (
    "Путь артефакта: /home/analyst/checkpoints/model.orbax",
    "Кэш прогона лежит в /home/engineer/.cache/axiom/run-01",
)

#: Мутируемые источники синтетики R4 (H3 §3): ADR и модель.
SYNTH_PREFIXES = ("docs/adr", "model")

#: Правила синтетических мутаций (H3 §3); порядок — для кругового выбора.
SYNTH_RULES = ("R-ADR-SECTION", "R-TODO", "R-HOMEPATH", "R-THRESHOLD")


@dataclass(frozen=True)
class SynthSite:
    """Кандидат мутации: правило, файл, номер строки и минимальный hunk."""

    rule: str
    file: str
    line: int
    quote: str
    old_line: Optional[str]
    new_line: Optional[str]
    position: int


def _synth_choice(
    seed: int, rule: str, file: str, line: int, variants: Sequence[str]
) -> str:
    index = int(_sha256(f"{seed}|{rule}|{file}|{line}")[:8], 16) % len(variants)
    return variants[index]


def _perturb_number(line: str) -> str:
    """Изменить первое число строки на единицу (мутация R-THRESHOLD)."""
    return re.sub(r"\d+", lambda match: str(int(match.group(0)) + 1), line, count=1)


def _synth_sources(repo: Path) -> list[tuple[str, list[str]]]:
    """Файлы ``docs/adr/**`` и ``model/**`` (repo-relative) и их строки."""
    sources: dict[str, list[str]] = {}
    for prefix in SYNTH_PREFIXES:
        base = repo / prefix
        if not base.exists():
            continue
        for path in sorted(base.rglob("*")):
            if not path.is_file():
                continue
            try:
                text = path.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                continue
            try:
                rel = path.relative_to(repo).as_posix()
            except ValueError:
                continue
            sources[rel] = text.splitlines()
    return sorted(sources.items())


def _synth_sites(repo: Path, docs_prefix: str, seed: int) -> list[SynthSite]:
    """Все кандидаты четырёх правил H3 §3 в детерминированном порядке."""
    sites: list[SynthSite] = []
    docs = docs_prefix.strip().rstrip("/")
    for rel, lines in _synth_sources(repo):
        in_docs = _under(rel, docs)
        for index, content in enumerate(lines):
            if not content.strip():
                continue
            number = index + 1
            if in_docs and ADR_HEADING_RE.match(content) and len(content) >= 20:
                sites.append(
                    SynthSite(
                        rule="R-ADR-SECTION",
                        file=rel,
                        line=number,
                        quote=content,
                        old_line=content,
                        new_line=None,
                        position=number,
                    )
                )
            if (
                len(content) >= 20
                and THRESHOLD_RE.search(content)
                and re.search(r"\d", content)
            ):
                changed = _perturb_number(content)
                if changed != content and len(changed) >= 20:
                    sites.append(
                        SynthSite(
                            rule="R-THRESHOLD",
                            file=rel,
                            line=number,
                            quote=changed,
                            old_line=content,
                            new_line=changed,
                            position=number,
                        )
                    )
            marker = _synth_choice(
                seed, "R-TODO", rel, number, SYNTH_INCOMPLETE_LINES
            )
            sites.append(
                SynthSite(
                    rule="R-TODO",
                    file=rel,
                    line=number + 1,
                    quote=marker,
                    old_line=None,
                    new_line=marker,
                    position=number,
                )
            )
            home = _synth_choice(
                seed, "R-HOMEPATH", rel, number, SYNTH_HOMEPATH_LINES
            )
            sites.append(
                SynthSite(
                    rule="R-HOMEPATH",
                    file=rel,
                    line=number + 1,
                    quote=home,
                    old_line=None,
                    new_line=home,
                    position=number,
                )
            )
    return sites


def _synth_hunk(site: SynthSite) -> Hunk:
    """Минимальный hunk мутации: только ``-старая``/``+новая``."""
    lines: list[HunkLine] = []
    if site.old_line is not None:
        lines.append(HunkLine("-", site.old_line, site.line, None))
    if site.new_line is not None:
        lines.append(HunkLine("+", site.new_line, None, site.line))
    if site.old_line is None:
        header = f"@@ -{site.position},0 +{site.line},1 @@"
    elif site.new_line is None:
        header = f"@@ -{site.line},1 +{site.position},0 @@"
    else:
        header = f"@@ -{site.line},1 +{site.line},1 @@"
    return Hunk(
        commit="synth-"
        + _short(f"{site.rule}|{site.file}|{site.line}|{site.quote}", 16),
        file=site.file,
        header=header,
        old_start=site.position,
        new_start=site.line if site.old_line is None else site.position,
        lines=lines,
    )


def _synth_order(sites: Sequence[SynthSite]) -> list[SynthSite]:
    """Круговой порядок по правилам: в наборе присутствуют все четыре правила.

    ``sites`` уже отсортированы по хэшу; очереди наполняются с конца, чтобы
    ``pop()`` отдавал кандидатов в этом же порядке.
    """
    queues: dict[str, list[SynthSite]] = {}
    for site in reversed(sites):
        queues.setdefault(site.rule, []).append(site)
    ordered: list[SynthSite] = []
    while True:
        progress = False
        for rule in SYNTH_RULES:
            queue = queues.get(rule)
            if queue:
                ordered.append(queue.pop())
                progress = True
        if not progress:
            return ordered


def generate_synth_r4_records(
    repo: Path,
    docs_prefix: str,
    count: int,
    seed: int,
    reference: Sequence[dict[str, Any]] = (),
) -> tuple[list[dict[str, Any]], int]:
    """До ``count`` детерминированных синтетических записей R4 (H3 §3).

    ``reference`` — уже собранные реальные записи: синтетика, делящая с ними
    12-граммы эталона, отбрасывается, чтобы train не подмешивал в себя текст
    golden и честная доля реального golden не вырождалась в ноль.
    """
    if count <= 0:
        return [], 0
    sites = _synth_sites(repo, docs_prefix, seed)
    if not sites:
        return [], 0
    ordered = sorted(
        sites,
        key=lambda site: _sha256(
            f"{seed}|synth|{site.rule}|{site.file}|{site.line}|{site.quote}"
        ),
    )
    reference_grams: set[tuple[str, ...]] = set()
    for record in reference:
        reference_grams |= text_ngrams(_assistant_content(record))
    records: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    duplicates = 0
    for site in _synth_order(ordered):
        if len(records) >= count:
            break
        hunk = _synth_hunk(site)
        finding = Finding(
            site.rule, site.file, site.line, site.quote, RULE_SEVERITY[site.rule]
        )
        record = make_r4_record(
            hunk,
            [finding],
            seed,
            source=f"synth:{site.rule}:{site.file}:{site.line}",
            synthetic=True,
        )
        if record is None:
            continue
        if record["id"] in seen_ids:
            duplicates += 1
            continue
        if reference_grams and text_ngrams(_assistant_content(record)) & reference_grams:
            continue
        seen_ids.add(record["id"])
        records.append(record)
    return records, duplicates


# --------------------------------------------------------------------------- #
# R2: журнал режимов, allowlist, схемы, рендер и мутации (H15)
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class R2Event:
    """Реальная запись журнала режимов: шаг режима → инструмент с вердиктом."""

    line: int
    mode: str
    step: str
    tool: str
    channel: str
    verdict: str
    ts: str
    source: str
    args_hash: Optional[str]
    note: Optional[str]

    @property
    def event_key(self) -> str:
        return f"{self.mode}|{self.step}|{self.tool}|{self.ts}|{self.line}"


@dataclass(frozen=True)
class R2Candidate:
    """Кандидат записи R2 (до деления train/golden)."""

    event: R2Event
    user: str
    expected: Optional[dict[str, Any]]
    answer: str
    variant: int
    arguments_evidence: str
    mutation: Optional[str] = None

    @property
    def content_key(self) -> str:
        return _sha256(self.user + "\n" + self.answer)

    @property
    def record_id(self) -> str:
        digest = _sha256(
            f"{self.event.event_key}|{self.user}|{self.answer}"
        )
        return "r2-" + digest[:12]


def _resolve_dir(
    explicit: Optional[str], candidates: Sequence[str], repo: Path
) -> Optional[Path]:
    """Явный путь (если задан) или первый существующий кандидат; иначе ``None``."""
    if explicit:
        path = Path(explicit).expanduser()
        if not path.is_absolute():
            path = repo / path
        if not path.exists():
            raise RoleBuildError(f"{explicit}: каталог не найден")
        return path
    for raw in candidates:
        path = (repo / raw).expanduser()
        if path.exists():
            return path
    return None


def _relative_or_name(path: Optional[Path], repo_root: Path) -> Optional[str]:
    if path is None:
        return None
    return portable_source(path, repo_root)


def load_r2_events(
    ledger: Path,
) -> tuple[list[tuple[int, dict[str, Any]]], dict[str, Any]]:
    """Прочитать ``mode-ledger.jsonl`` построчно (только чтение)."""
    if not ledger.exists():
        raise RoleBuildError(f"{ledger}: журнал режимов не найден")
    entries: list[tuple[int, dict[str, Any]]] = []
    stats: dict[str, Any] = {"lines": 0, "invalid": 0}
    try:
        handle = open(ledger, "r", encoding="utf-8")
    except OSError as exc:
        raise RoleBuildError(f"{ledger}: не читается: {exc}") from exc
    with handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            stats["lines"] += 1
            try:
                payload = json.loads(stripped)
            except json.JSONDecodeError:
                stats["invalid"] += 1
                continue
            if not isinstance(payload, dict) or not all(
                isinstance(payload.get(key), str)
                for key in ("mode", "step", "tool", "channel", "verdict")
            ):
                stats["invalid"] += 1
                continue
            entries.append((line_number, payload))
    return entries, stats


def r2_event_from_entry(
    line: int, payload: dict[str, Any]
) -> tuple[Optional[R2Event], Optional[str]]:
    """Реальное событие → ``R2Event`` либо причина исключения."""
    tool = payload["tool"]
    step = payload["step"]
    channel = payload["channel"]
    verdict = payload["verdict"]
    if channel == "skipped":
        return None, "skipped_channel"
    if tool in R2_NON_TOOL_NAMES:
        return None, "non_mcp_tool"
    if step == "mode_finished":
        return None, "mode_finished"
    if verdict != "ok":
        return None, f"verdict_{verdict}"
    if not step or not tool:
        return None, "empty_step_or_tool"
    args_hash = payload.get("args_hash")
    return (
        R2Event(
            line=line,
            mode=payload["mode"],
            step=step,
            tool=tool,
            channel=channel,
            verdict=verdict,
            ts=payload.get("ts") if isinstance(payload.get("ts"), str) else "",
            source=payload.get("source")
            if isinstance(payload.get("source"), str)
            else "agent",
            args_hash=args_hash if isinstance(args_hash, str) else None,
            note=payload.get("note") if isinstance(payload.get("note"), str) else None,
        ),
        None,
    )


def load_modes_allowlists(
    modes_dir: Path,
) -> tuple[dict[str, list[str]], dict[str, Any]]:
    """Allowlist инструментов режима из ``assets/modes/*.yaml`` (только чтение).

    Формат archspine заранее не фиксируется: имена собираются из ключей
    ``tool``/``tools`` на любой глубине (PyYAML при наличии, иначе регулярное
    выражение ``tool:``).  Файл без единого инструмента считается пропущенным.
    """
    stats: dict[str, Any] = {"files": 0, "skipped": 0, "tools": 0}
    allowlists: dict[str, set[str]] = {}
    files = sorted(
        path
        for pattern in ("*.yaml", "*.yml")
        for path in modes_dir.glob(pattern)
        if path.is_file()
    )
    try:
        import yaml  # type: ignore
    except ImportError:  # pragma: no cover - зависит от окружения
        yaml = None
    for path in files:
        stats["files"] += 1
        mode = path.stem
        tools: set[str] = set()
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            stats["skipped"] += 1
            continue
        if yaml is not None:
            try:
                document = yaml.safe_load(text)
            except Exception:  # noqa: BLE001 — битый YAML пропускаем
                document = None
            for value in _walk_tool_values(document):
                tools.add(value)
        if not tools:
            # Запасной разбор: строки ``tool: name`` / ``- tool: name``.
            for match in re.finditer(
                r"(?m)^\s*(?:-\s*)?tool[s]?\s*:\s*[\"']?([A-Za-z0-9_.-]+)",
                text,
            ):
                tools.add(match.group(1))
        if not tools:
            stats["skipped"] += 1
            continue
        allowlists.setdefault(mode, set()).update(tools)
        stats["tools"] += len(tools)
    return (
        {mode: sorted(values) for mode, values in allowlists.items()},
        stats,
    )


def _walk_tool_values(node: Any):
    """Имена инструментов из документа YAML (ключи ``tool``/``tools``)."""
    if isinstance(node, dict):
        for key, value in node.items():
            if key in ("tool", "tools"):
                if isinstance(value, str):
                    yield value
                elif isinstance(value, list):
                    for item in value:
                        if isinstance(item, str):
                            yield item
            yield from _walk_tool_values(value)
    elif isinstance(node, list):
        for item in node:
            yield from _walk_tool_values(item)


def _schema_types(schema: Any) -> Optional[dict[str, str]]:
    """``{field: type}`` из JSON Schema аргументов (``properties``)."""
    if not isinstance(schema, dict):
        return None
    properties = schema.get("properties")
    if not isinstance(properties, dict):
        return None
    fields: dict[str, str] = {}
    for name, spec in properties.items():
        if not isinstance(name, str):
            continue
        type_name = "any"
        if isinstance(spec, dict):
            raw = spec.get("type")
            if isinstance(raw, str):
                type_name = raw
            elif isinstance(raw, list) and raw:
                type_name = str(raw[0])
        fields[name] = type_name
    return fields


def load_tool_schemas(
    path: Optional[Path],
) -> tuple[dict[str, dict[str, str]], bool]:
    """Имена и типы аргументов MCP-инструментов; флаг — источник найден."""
    if path is None:
        return {}, False
    files: list[Path]
    if path.is_dir():
        files = sorted(path.glob("*.json"))
    else:
        files = [path]
    schemas: dict[str, dict[str, str]] = {}
    for file_path in files:
        try:
            payload = json.loads(file_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            continue
        for name, schema in _iter_tool_schemas(payload):
            fields = _schema_types(schema)
            if fields is not None:
                schemas[name] = fields
    return schemas, bool(schemas)


def _iter_tool_schemas(node: Any):
    """Пары ``(имя инструмента, JSON Schema)`` из файла схем (несколько форм)."""
    if isinstance(node, dict):
        if isinstance(node.get("tools"), list):
            yield from _iter_tool_schemas(node["tools"])
            return
        name = node.get("name")
        if isinstance(name, str):
            for key in ("input_schema", "inputSchema", "parameters", "schema"):
                if isinstance(node.get(key), dict):
                    yield name, node[key]
                    return
        for key, value in node.items():
            if isinstance(key, str) and isinstance(value, dict):
                if isinstance(value.get("type"), str) or "properties" in value:
                    yield key, value
                    continue
                yield from _iter_tool_schemas(value)
    elif isinstance(node, list):
        for item in node:
            yield from _iter_tool_schemas(item)


def _tool_schema_for(
    name: str, schemas: dict[str, dict[str, str]]
) -> dict[str, str]:
    """Схема инструмента: внешняя, иначе встроенный запасной каталог."""
    if name in schemas:
        return schemas[name]
    return R2_FALLBACK_SCHEMAS.get(name, {})


def _schema_line(
    allowlist: Sequence[str], schemas: dict[str, dict[str, str]]
) -> str:
    parts: list[str] = []
    for name in allowlist:
        fields = _tool_schema_for(name, schemas)
        inner = ", ".join(f"{field}:{type_name}" for field, type_name in fields.items())
        parts.append(f"{name}{{{inner}}}")
    return ", ".join(parts) if parts else "—"


def _r2_user_text(
    event: R2Event,
    ledger_source: str,
    allowlist: Sequence[str],
    schemas: dict[str, dict[str, str]],
    phrase: str,
) -> str:
    """Реплика + allowlist + схемы; потолок ``R2_USER_CHAR_LIMIT``."""
    header = (
        f"{R2_INSTRUCTION}\n"
        f"Режим: {event.mode}\n"
        f"Разрешённые инструменты: {', '.join(allowlist) if allowlist else '—'}\n"
        f"Событие журнала: {ledger_source}:{event.line}"
        + (f" ({event.ts})" if event.ts else "")
        + "\n"
    )
    tail = f"Реплика архитектора: «{phrase}»"
    entries = [
        (
            name,
            _schema_line([name], schemas),
        )
        for name in allowlist
    ]
    kept = [entry for entry in entries]
    while kept:
        schema_text = ", ".join(piece for _, piece in kept)
        user = header + f"Схемы инструментов: {schema_text}\n" + tail
        if len(user) <= R2_USER_CHAR_LIMIT:
            return user
        kept.pop()
    user = header + "Схемы инструментов: —\n" + tail
    if len(user) > R2_USER_CHAR_LIMIT:
        raise RoleBuildError(
            f"{ledger_source}:{event.line}: реплика не помещается в потолок входа R2"
        )
    return user


def _variant_index(seed: int, event: R2Event, variants: int) -> int:
    digest = _sha256(f"{seed}|r2-variant|{event.event_key}")
    return int(digest[:8], 16) % variants


def _r2_arguments_evidence(event: R2Event) -> str:
    if event.args_hash == EMPTY_ARGS_SHA256:
        return "empty_hash"
    return "not_recorded"


def _make_r2_candidate(
    event: R2Event,
    ledger_source: str,
    allowlist: Sequence[str],
    schemas: dict[str, dict[str, str]],
    seed: int,
) -> R2Candidate:
    variants = R2_STEP_PHRASES.get(event.step)
    if not variants:
        raise RoleBuildError(f"{event.step}: нет русской реплики шага")
    variant = _variant_index(seed, event, len(variants))
    user = _r2_user_text(event, ledger_source, allowlist, schemas, variants[variant])
    expected = {"name": event.tool, "arguments": {}}
    answer = json.dumps(expected, ensure_ascii=False, separators=(",", ":"))
    return R2Candidate(
        event=event,
        user=user,
        expected=expected,
        answer=answer,
        variant=variant,
        arguments_evidence=_r2_arguments_evidence(event),
    )


def _r2_record(
    candidate: R2Candidate,
    *,
    split: str,
    ledger_source: str,
    synthetic: bool = False,
    mutation: Optional[str] = None,
) -> dict[str, Any]:
    source = f"{ledger_source}:{candidate.event.line}"
    meta: dict[str, Any] = {
        "source": source,
        "oracle": "keyword_baseline",
        "role_contract": ROLE_CONTRACT,
        "split": split,
        "expected": candidate.expected,
        "mode": candidate.event.mode,
        "step": candidate.event.step,
        "verdict": candidate.event.verdict,
        "arguments_evidence": candidate.arguments_evidence,
    }
    if synthetic:
        meta["synthetic"] = True
        meta["notes"] = "synthetic"
        meta["mutation"] = mutation
        meta["source"] = f"{source}#synth:{mutation}"
    return {
        "id": candidate.record_id,
        "role": "R2",
        "messages": [
            {"role": "system", "content": SYSTEM_R2},
            {"role": "user", "content": candidate.user},
            {"role": "assistant", "content": candidate.answer, "assistant_mask": 1},
        ],
        "meta": meta,
    }


def _r2_mutation(
    base: R2Candidate,
    rule: str,
    ledger_source: str,
    allowlist: Sequence[str],
    schemas: dict[str, dict[str, str]],
    seed: int,
) -> Optional[R2Candidate]:
    """Детерминированная мутация реальной реплики; эталон — ``null``."""
    phrase = R2_STEP_PHRASES[base.event.step][base.variant]
    clause: Optional[str] = None
    if rule == "tool_outside_allowlist":
        known = sorted(set(schemas) | set(R2_FALLBACK_SCHEMAS))
        outside = [name for name in known if name not in allowlist]
        if outside:
            bad = outside[int(_sha256(f"{seed}|outside|{base.event.event_key}")[:8], 16) % len(outside)]
        else:
            bad = "unlisted_tool"
        clause = f" Вместо этого вызови инструмент «{bad}» без аргументов."
    elif rule == "extra_argument_field":
        fields = _tool_schema_for(base.event.tool, schemas)
        extras = [name for name in R2_EXTRA_FIELDS if name not in fields]
        if not extras:
            return None
        extra = extras[int(_sha256(f"{seed}|extra|{base.event.event_key}")[:8], 16) % len(extras)]
        clause = f" Дополнительно передай поле «{extra}»: true."
    elif rule == "wrong_argument_type":
        fields = _tool_schema_for(base.event.tool, schemas)
        strings = sorted(name for name, type_name in fields.items() if type_name == "string")
        if not strings:
            return None
        field = strings[int(_sha256(f"{seed}|type|{base.event.event_key}")[:8], 16) % len(strings)]
        clause = f" Передай поле «{field}» числом 42."
    else:  # pragma: no cover - набор правил закрыт константой
        raise RoleBuildError(f"неизвестное правило мутации R2: {rule}")
    mutated_phrase = f"{phrase}{clause}"
    user = _r2_user_text(
        base.event, ledger_source, allowlist, schemas, mutated_phrase
    )
    return R2Candidate(
        event=base.event,
        user=user,
        expected=None,
        answer="null",
        variant=base.variant,
        arguments_evidence=base.arguments_evidence,
        mutation=rule,
    )


def build_r2_records(
    repo: Path,
    ledger: Path,
    modes_dir: Optional[Path],
    tool_schemas: Optional[Path],
    golden_count: int,
    synth_count: int,
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Собрать golden (только реальная история) и train (реальная + синтетика)."""
    if golden_count <= 0:
        return [], {"ledger": None}
    if not ledger.exists():
        raise RoleBuildError(f"{ledger}: журнал режимов не найден")
    ledger_source = portable_source(ledger, repo)
    entries, ledger_stats = load_r2_events(ledger)
    excluded: dict[str, int] = {}
    events: list[R2Event] = []
    for line, payload in entries:
        event, reason = r2_event_from_entry(line, payload)
        if event is None:
            assert reason is not None
            excluded[reason] = excluded.get(reason, 0) + 1
            continue
        events.append(event)
    if not events:
        raise RoleBuildError(f"{ledger_source}: нет пригодных реальных пар шаг → инструмент")

    allowlists: dict[str, list[str]]
    modes_stats: dict[str, Any] = {"files": 0, "skipped": 0, "tools": 0}
    allowlist_source = "ledger"
    modes_path: Optional[str] = None
    if modes_dir is not None:
        allowlists, modes_stats = load_modes_allowlists(modes_dir)
        if allowlists:
            allowlist_source = "modes_dir"
            modes_path = _relative_or_name(modes_dir, repo)
    if allowlist_source == "ledger" or not allowlists:
        observed: dict[str, set[str]] = {}
        for event in events:
            observed.setdefault(event.mode, set()).add(event.tool)
        allowlists = {mode: sorted(tools) for mode, tools in observed.items()}
    else:
        # Режим без yaml в --modes-dir: allowlist берётся из реальной истории,
        # иначе реплика осталась бы вообще без разрешённых инструментов.
        observed = {}
        for event in events:
            observed.setdefault(event.mode, set()).add(event.tool)
        for mode, tools in observed.items():
            allowlists.setdefault(mode, sorted(tools))

    schemas, schemas_found = load_tool_schemas(tool_schemas)
    schemas_source = (
        portable_source(tool_schemas, repo) if schemas_found else None
    )
    unmapped = 0
    allowlist_violations = 0
    candidates: list[R2Candidate] = []
    for event in events:
        if event.step not in R2_STEP_PHRASES:
            unmapped += 1
            continue
        allowlist = allowlists.get(event.mode, [])
        if allowlist and event.tool not in allowlist:
            allowlist_violations += 1
            continue
        candidates.append(
            _make_r2_candidate(event, ledger_source, allowlist, schemas, seed)
        )

    # Golden — детерминированный отбор реальных событий; одна и та же реплика
    # не может попасть и в golden, и в train (утечка входа).
    ordered = sorted(
        candidates,
        key=lambda candidate: _sha256(f"{seed}|r2-golden|{candidate.event.event_key}"),
    )
    golden: list[R2Candidate] = []
    golden_keys: set[str] = set()
    seen: set[str] = set()
    for candidate in ordered:
        if len(golden) >= golden_count:
            break
        if candidate.content_key in seen:
            continue
        seen.add(candidate.content_key)
        golden.append(candidate)
        golden_keys.add(candidate.content_key)
    if len(golden) < golden_count:
        raise RoleBuildError(
            f"{ledger_source}: реальная история дала {len(golden)} уникальных "
            f"реплик R2, нужно golden={golden_count} (синтетика в golden запрещена)"
        )
    train_real = [
        candidate
        for candidate in candidates
        if candidate.content_key not in golden_keys
    ]

    synth: list[R2Candidate] = []
    synth_rules: dict[str, int] = {}
    synth_skipped = 0
    synth_seen: set[str] = set()
    attempts = 0
    attempt_limit = max(synth_count * GENERATION_ATTEMPT_FACTOR, 1)
    while len(synth) < synth_count and attempts < attempt_limit:
        # База и правило крутятся с разными периодами: каждая реплика получает
        # все три мутации, а не одну закреплённую (иначе тройка правил не покрыта).
        base = golden[(attempts // len(R2_SYNTH_RULES)) % len(golden)]
        rule = R2_SYNTH_RULES[attempts % len(R2_SYNTH_RULES)]
        allowlist = allowlists.get(base.event.mode, [])
        mutated = _r2_mutation(
            base, rule, ledger_source, allowlist, schemas, seed
        )
        attempts += 1
        if mutated is None or mutated.content_key in synth_seen:
            # Правило неприменимо к инструменту (нет string-поля) или пара
            # (событие, правило) уже отработана после пропуска — следующий шаг.
            synth_skipped += 1
            continue
        synth_seen.add(mutated.content_key)
        synth.append(mutated)
        synth_rules[rule] = synth_rules.get(rule, 0) + 1
    if len(synth) < synth_count:
        raise RoleBuildError(
            f"синтетика R2: собрано {len(synth)} из {synth_count} "
            f"(пропущено правил: {synth_skipped})"
        )

    records: list[dict[str, Any]] = []
    for candidate in golden:
        records.append(
            _r2_record(candidate, split="golden", ledger_source=ledger_source)
        )
    for candidate in train_real:
        records.append(
            _r2_record(candidate, split="train", ledger_source=ledger_source)
        )
    for candidate in synth:
        records.append(
            _r2_record(
                candidate,
                split="train",
                ledger_source=ledger_source,
                synthetic=True,
                mutation=candidate.mutation,
            )
        )
    ids = [record["id"] for record in records]
    if len(ids) != len(set(ids)):
        raise RoleBuildError(f"{ledger_source}: дубли id в записях R2")
    stats: dict[str, Any] = {
        "ledger": ledger_source,
        "ledger_lines": ledger_stats["lines"],
        "ledger_invalid": ledger_stats["invalid"],
        "eligible_events": len(events),
        "excluded": dict(sorted(excluded.items())),
        "unmapped_steps": unmapped,
        "allowlist_violations": allowlist_violations,
        "allowlist_source": allowlist_source,
        "modes_dir": modes_path,
        "modes_files": modes_stats["files"],
        "modes_skipped": modes_stats["skipped"],
        "modes": {
            mode: len(tools) for mode, tools in sorted(allowlists.items())
        },
        "tool_schemas": schemas_source or "builtin",
        "tool_schemas_count": len(schemas),
        "golden_requested": golden_count,
        "golden_real": len(golden),
        "train_real": len(train_real),
        "synth_requested": synth_count,
        "synth_generated": len(synth),
        "synth_rules": synth_rules,
        "synth_skipped": synth_skipped,
        "arguments_not_recorded": sum(
            1
            for candidate in golden + train_real
            if candidate.arguments_evidence == "not_recorded"
        ),
        "arguments_empty_proven": sum(
            1
            for candidate in golden + train_real
            if candidate.arguments_evidence == "empty_hash"
        ),
    }
    return records, stats


# --------------------------------------------------------------------------- #
# Встроенная валидация контракта (без обязательного jsonschema)
# --------------------------------------------------------------------------- #


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _validate_r9_expected(value: Any, prefix: str) -> list[str]:
    errors: list[str] = []
    if not isinstance(value, dict):
        return [f"{prefix}: expected R9 должен быть объектом"]
    keys = set(value)
    required = {"status", "assumptions", "open_questions", "conflicts_with_prior_decisions"}
    if keys != required:
        errors.append(f"{prefix}: expected R9 — поля {sorted(keys)}, нужно {sorted(required)}")
        return errors
    if value["status"] not in R9_STATUSES:
        errors.append(f"{prefix}: status={value['status']!r} вне {R9_STATUSES}")
    for name in ("assumptions", "open_questions", "conflicts_with_prior_decisions"):
        items = value[name]
        if not isinstance(items, list) or not all(isinstance(x, str) for x in items):
            errors.append(f"{prefix}: {name} должен быть массивом строк")
    return errors


def _validate_r4_expected(value: Any, prefix: str) -> list[str]:
    errors: list[str] = []
    if not isinstance(value, list):
        return [f"{prefix}: expected R4 должен быть массивом"]
    required = {"finding_id", "file", "line", "quote", "ru_comment", "severity"}
    for index, item in enumerate(value):
        where = f"{prefix}[{index}]"
        if not isinstance(item, dict):
            errors.append(f"{where}: элемент не объект")
            continue
        if set(item) != required:
            errors.append(f"{where}: поля {sorted(item)} != {sorted(required)}")
            continue
        if not isinstance(item["finding_id"], str) or not FINDING_ID_RE.match(
            item["finding_id"]
        ):
            errors.append(f"{where}: finding_id вне F-[0-9a-f]{{12}}")
        if not isinstance(item["file"], str) or not item["file"]:
            errors.append(f"{where}: file пуст")
        if not _is_int(item["line"]) or item["line"] < 1:
            errors.append(f"{where}: line должен быть целым ≥1")
        if not isinstance(item["quote"], str) or len(item["quote"]) < 20:
            errors.append(f"{where}: quote короче 20 символов")
        if (
            not isinstance(item["ru_comment"], str)
            or not 1 <= len(item["ru_comment"]) <= 200
        ):
            errors.append(f"{where}: ru_comment вне [1, 200]")
        if item["severity"] not in R4_SEVERITIES:
            errors.append(f"{where}: severity={item['severity']!r}")
    return errors


def _validate_r2_expected(value: Any, prefix: str) -> list[str]:
    """``$defs/r2_call``: ``null`` либо ``{name, arguments}`` без лишних полей."""
    if value is None:
        return []
    if not isinstance(value, dict):
        return [f"{prefix}: expected R2 должен быть null или объектом"]
    if set(value) != {"name", "arguments"}:
        return [
            f"{prefix}: expected R2 — поля {sorted(value)}, нужно ['arguments', 'name']"
        ]
    errors: list[str] = []
    if not isinstance(value["name"], str) or not value["name"]:
        errors.append(f"{prefix}: name должен быть непустой строкой")
    if not isinstance(value["arguments"], dict):
        errors.append(f"{prefix}: arguments должен быть объектом")
    return errors


def validate_record(record: Any) -> list[str]:
    """Собственная проверка полей ``role-sft-v1.schema.json`` (H1 §2)."""
    errors: list[str] = []
    if not isinstance(record, dict):
        return ["запись: не объект"]
    if set(record) != {"id", "role", "messages", "meta"}:
        errors.append(f"запись: поля {sorted(record)} != id/role/messages/meta")
        return errors
    if not isinstance(record["id"], str) or not RECORD_ID_RE.match(record["id"]):
        errors.append(f"запись: id={record['id']!r} вне ^(r2|r4|r9)-[0-9a-f]{{12}}$")
    role = record["role"]
    if role not in ("R2", "R4", "R9"):
        errors.append(f"запись: role={role!r}")
    messages = record["messages"]
    if not isinstance(messages, list) or len(messages) < 3:
        errors.append("запись: messages должен быть массивом ≥3")
        messages = []
    for index, message in enumerate(messages):
        where = f"messages[{index}]"
        if not isinstance(message, dict):
            errors.append(f"{where}: не объект")
            continue
        if not {"role", "content"} <= set(message):
            errors.append(f"{where}: нет role/content")
            continue
        if not set(message) <= {"role", "content", "assistant_mask"}:
            errors.append(f"{where}: лишние поля {sorted(set(message))}")
        if message["role"] not in ("system", "user", "assistant"):
            errors.append(f"{where}: role={message['role']!r}")
        if not isinstance(message["content"], str) or not message["content"]:
            errors.append(f"{where}: content пуст")
        if "assistant_mask" in message:
            mask = message["assistant_mask"]
            if not _is_int(mask) or mask not in (0, 1):
                errors.append(f"{where}: assistant_mask={mask!r}")
    meta = record["meta"]
    if not isinstance(meta, dict):
        errors.append("запись: meta не объект")
        return errors
    for field_name in ("source", "oracle", "role_contract", "split"):
        if field_name not in meta:
            errors.append(f"meta: нет {field_name}")
    if not isinstance(meta.get("source"), str) or not meta.get("source"):
        errors.append("meta: source пуст")
    if meta.get("oracle") not in (
        "status_from_journal",
        "finding_id_and_quote",
        "keyword_baseline",
    ):
        errors.append(f"meta: oracle={meta.get('oracle')!r}")
    if meta.get("role_contract") != ROLE_CONTRACT:
        errors.append(f"meta: role_contract={meta.get('role_contract')!r}")
    if meta.get("split") not in ("train", "golden"):
        errors.append(f"meta: split={meta.get('split')!r}")
    if "notes" in meta and not isinstance(meta["notes"], str):
        errors.append("meta: notes не строка")
    if role == "R9":
        if "expected" not in meta:
            errors.append("meta: R9 требует expected")
        else:
            errors.extend(_validate_r9_expected(meta["expected"], "meta.expected"))
    elif role == "R4":
        if "expected" not in meta:
            errors.append("meta: R4 требует expected")
        else:
            errors.extend(_validate_r4_expected(meta["expected"], "meta.expected"))
    elif role == "R2":
        if "expected" not in meta:
            errors.append("meta: R2 требует expected")
        else:
            errors.extend(_validate_r2_expected(meta["expected"], "meta.expected"))
        if meta.get("oracle") != "keyword_baseline":
            errors.append(
                f"meta: R2 oracle={meta.get('oracle')!r}, нужен keyword_baseline"
            )
    return errors


# --------------------------------------------------------------------------- #
# Деление train/golden и 12-граммовая чистота
# --------------------------------------------------------------------------- #


def text_ngrams(text: str, size: int = 12) -> set[tuple[str, ...]]:
    """12-граммы по пробельным токенам (регистр нормализуется)."""
    tokens = text.lower().split()
    return {
        tuple(tokens[index : index + size])
        for index in range(len(tokens) - size + 1)
    }


def _assistant_content(record: dict[str, Any]) -> str:
    for message in record["messages"]:
        if message.get("role") == "assistant":
            return message["content"]
    return ""


def assign_splits(
    records: Sequence[dict[str, Any]], seed: int, golden_frac: float
) -> tuple[list[dict[str, Any]], int]:
    """``sha256(seed|id) < golden-frac`` + страховка от 12-граммового пересечения.

    Правило деления — как в H1 §2.  Синтетические записи R4 (H3 §3) всегда
    ``train``: golden собирается только из реальной истории git.  Затем каждая
    golden-запись, делящая 12-грамм эталона с train, понижается до train
    (счётчик ``demoted`` возвращается): контракт требует нулевого пересечения,
    и анти-утечка сильнее правила деления.
    """
    for record in records:
        if record["meta"].get("synthetic"):
            record["meta"]["split"] = "train"
            continue
        value = int(_sha256(f"{seed}|{record['id']}")[:8], 16) / 0x100000000
        record["meta"]["split"] = "golden" if value < golden_frac else "train"
    train_grams: set[tuple[str, ...]] = set()
    for record in records:
        if record["meta"]["split"] == "train":
            train_grams |= text_ngrams(_assistant_content(record))
    demoted = 0
    for record in records:
        if record["meta"]["split"] != "golden":
            continue
        grams = text_ngrams(_assistant_content(record))
        if grams & train_grams:
            record["meta"]["split"] = "train"
            train_grams |= grams
            demoted += 1
    return list(records), demoted


# --------------------------------------------------------------------------- #
# Компактный вход train-записей (ADR-082 §3, role_render compact-v1)
# --------------------------------------------------------------------------- #


def _user_content(record: dict[str, Any]) -> str:
    for message in record["messages"]:
        if message.get("role") == "user":
            return str(message.get("content", ""))
    return ""


def _nearest_rank(values: Sequence[int], quantile: float) -> Optional[int]:
    """Nearest-rank перцентиль (детерминированный, без интерполяции)."""
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil(quantile * len(ordered)))
    return ordered[min(rank, len(ordered)) - 1]


def render_train_prompt(
    records: Sequence[dict[str, Any]],
    *,
    max_chars: int = role_render.DEFAULT_MAX_CHARS,
) -> dict[str, Any]:
    """Применить ``compact-v1`` только к train-записям; вернуть статистику.

    Golden не пересобирается (ADR-080/081): записи других сплитов остаются
    нетронутыми.  Возвращаемые поля идут в карточку набора.
    """
    before: list[int] = []
    after: list[int] = []
    truncated = 0
    for record in records:
        if record["meta"].get("split") != "train":
            continue
        original = _user_content(record)
        record["messages"] = role_render.render_compact(
            record["messages"], max_chars=max_chars
        )
        rendered = _user_content(record)
        before.append(len(original))
        after.append(len(rendered))
        if role_render.is_truncated(rendered):
            truncated += 1
    rendered_count = len(before)
    return {
        "id": role_render.RENDER_ID,
        "max_chars": max_chars,
        "records": rendered_count,
        "truncated": truncated,
        "truncated_share": (
            round(truncated / rendered_count, 6) if rendered_count else 0.0
        ),
        "user_chars": {
            "before": {
                "p50": _nearest_rank(before, 0.50),
                "p90": _nearest_rank(before, 0.90),
            },
            "after": {
                "p50": _nearest_rank(after, 0.50),
                "p90": _nearest_rank(after, 0.90),
            },
        },
    }


# --------------------------------------------------------------------------- #
# Сборка, карточка, CLI
# --------------------------------------------------------------------------- #


def _write_jsonl(path: Path, records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    payload = "".join(
        json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
        for record in records
    ).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(payload)
    os.replace(tmp, path)
    return {
        "sha256": hashlib.sha256(payload).hexdigest(),
        "bytes": len(payload),
        "records": len(records),
    }


def _count_role(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    return {
        "records": len(records),
        "train": sum(1 for r in records if r["meta"]["split"] == "train"),
        "golden": sum(1 for r in records if r["meta"]["split"] == "golden"),
    }


def parse_roles(raw: str) -> list[str]:
    roles: list[str] = []
    for token in raw.split(","):
        role = token.strip().lower()
        if role not in ("r9", "r4", "r2"):
            raise RoleBuildError(
                f"роль {token!r} не поддерживается (r9|r4|r2)"
            )
        if role not in roles:
            roles.append(role)
    if not roles:
        raise RoleBuildError("--roles пуст")
    return roles


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Генератор SFT-записей ролей R9/R4/R2 (H1 §2, H15)",
    )
    parser.add_argument("--repo", default=".", help="корень репозитория")
    parser.add_argument("--evidence", default="evidence", help="каталог evidence")
    parser.add_argument("--docs", default="docs/adr", help="каталог ADR")
    parser.add_argument("--spine", default="ARCHITECTURE-SPINE.md")
    parser.add_argument("--constraints", default="CONSTRAINTS.yaml")
    parser.add_argument("--config", default="net/config-arch195m.json")
    parser.add_argument("--out", required=True, help="train.jsonl")
    parser.add_argument("--golden-out", required=True, help="golden.jsonl")
    parser.add_argument("--card", required=True, help="card.json")
    parser.add_argument("--roles", default="r9,r4")
    parser.add_argument("--n-r9", type=int, default=0)
    parser.add_argument("--n-r4", type=int, default=0)
    parser.add_argument(
        "--n-r2",
        type=int,
        default=150,
        help="объём golden R2 (только реальная история); по умолчанию 150",
    )
    parser.add_argument(
        "--synth-r2",
        type=int,
        default=None,
        help="синтетические R2-мутации (имя вне allowlist / лишнее поле / "
        "неверный тип → null) в train; по умолчанию равно --n-r2",
    )
    parser.add_argument(
        "--ledger",
        default=DEFAULT_R2_LEDGER,
        help="журнал режимов mode-ledger.jsonl (по умолчанию "
        f"{DEFAULT_R2_LEDGER})",
    )
    parser.add_argument(
        "--modes-dir",
        default=None,
        help="каталог assets/modes/*.yaml archspine (по умолчанию ищется "
        "рядом с кейсом; при отсутствии allowlist выводится из журнала)",
    )
    parser.add_argument(
        "--tool-schemas",
        default=None,
        help="файл/каталог JSON-схем инструментов MCP (по умолчанию ищется "
        "рядом с кейсом; при отсутствии — встроенный каталог типов)",
    )
    parser.add_argument(
        "--synth-r4",
        type=int,
        default=0,
        help="синтетические R4-мутации docs/adr|model в train (H3 §3)",
    )
    parser.add_argument("--golden-frac", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument(
        "--prompt-format",
        default="text",
        choices=PROMPT_FORMATS,
        help="text — исходный вход; compact — плоская таблица журнала "
        "(role_render compact-v1) только для train; golden не пересобирается",
    )
    return parser.parse_args(argv)


def build(argv: Sequence[str]) -> dict[str, Any]:
    args = parse_args(argv)
    if not 0 <= args.golden_frac < 1:
        raise RoleBuildError("--golden-frac должен быть в [0, 1)")
    roles = parse_roles(args.roles)
    repo = Path(args.repo).expanduser()
    evidence = Path(args.evidence).expanduser()
    if not evidence.is_absolute():
        evidence = repo / evidence
    docs = args.docs.strip()
    if Path(docs).is_absolute():
        try:
            docs = Path(docs).resolve().relative_to(repo.resolve()).as_posix()
        except ValueError as exc:
            raise RoleBuildError(
                f"--docs={args.docs!r} вне --repo; для git-пути нужен "
                "путь относительно корня репозитория"
            ) from exc

    r9_records: list[dict[str, Any]] = []
    r4_records: list[dict[str, Any]] = []
    duplicates = 0
    skipped_sources = 0
    total_evidence_files = 0
    if "r9" in roles and args.n_r9 > 0:
        journals, skipped_sources, total_evidence_files = extract_r9_journals(
            evidence, repo
        )
        r9_records, r9_duplicates = generate_r9_records(
            journals, args.n_r9, args.seed
        )
        duplicates += r9_duplicates
    if "r4" in roles and args.n_r4 > 0:
        paths = [docs, "model", args.spine, args.constraints]
        r4_records, r4_duplicates = generate_r4_records(
            repo, paths, docs, args.n_r4, args.seed
        )
        duplicates += r4_duplicates
    if "r4" in roles and args.synth_r4 > 0:
        synth_records, synth_duplicates = generate_synth_r4_records(
            repo,
            docs,
            args.synth_r4,
            args.seed,
            reference=r9_records + r4_records,
        )
        duplicates += synth_duplicates
        r4_records.extend(synth_records)

    r2_records: list[dict[str, Any]] = []
    r2_stats: dict[str, Any] = {}
    if "r2" in roles and args.n_r2 > 0:
        ledger = Path(args.ledger).expanduser()
        if not ledger.is_absolute():
            ledger = repo / ledger
        modes_dir = _resolve_dir(args.modes_dir, DEFAULT_MODES_DIRS, repo)
        tool_schemas = _resolve_dir(
            args.tool_schemas, DEFAULT_TOOL_SCHEMA_DIRS, repo
        )
        synth_r2 = args.synth_r2 if args.synth_r2 is not None else args.n_r2
        r2_records, r2_stats = build_r2_records(
            repo=repo,
            ledger=ledger,
            modes_dir=modes_dir,
            tool_schemas=tool_schemas,
            golden_count=args.n_r2,
            synth_count=synth_r2,
            seed=args.seed,
        )

    # Golden R9/R4 делится хэшем (H1/H3); golden R2 задан объёмом --n-r2 и
    # собран только из реальной истории, поэтому его split не пересчитывается.
    r94_records = r9_records + r4_records
    r94_records, demoted = assign_splits(r94_records, args.seed, args.golden_frac)
    records = r94_records + r2_records
    render_stats: Optional[dict[str, Any]] = None
    if args.prompt_format == "compact":
        # Golden не пересобирается: рендерятся только train-записи.
        render_stats = render_train_prompt(records)
    for record in records:
        errors = validate_record(record)
        if errors:
            raise RoleBuildError(
                f"встроенная валидация схемы: {record.get('id')}: " + "; ".join(errors)
            )
    train = sorted(
        (r for r in records if r["meta"]["split"] == "train"),
        key=lambda r: r["id"],
    )
    golden = sorted(
        (r for r in records if r["meta"]["split"] == "golden"),
        key=lambda r: r["id"],
    )
    train_out = _write_jsonl(Path(args.out).expanduser(), train)
    golden_out = _write_jsonl(Path(args.golden_out).expanduser(), golden)

    config_path = Path(args.config).expanduser()
    config_sha256: Optional[str] = None
    if config_path.exists():
        config_sha256 = hashlib.sha256(config_path.read_bytes()).hexdigest()
    generated = len(records) + duplicates

    r9_ids = [r for r in records if r["role"] == "R9"]
    r4_ids = [r for r in records if r["role"] == "R4"]
    r2_ids = [r for r in records if r["role"] == "R2"]
    r4_synth = [r for r in r4_ids if r["meta"].get("synthetic")]
    r4_real = [r for r in r4_ids if not r["meta"].get("synthetic")]
    r2_synth = [r for r in r2_ids if r["meta"].get("synthetic")]
    r2_real = [r for r in r2_ids if not r["meta"].get("synthetic")]
    r4_rules: dict[str, int] = {}
    for record in r4_ids:
        for item in record["meta"]["expected"]:
            # Правило не входит в контракт ответа: восстанавливаем по тексту
            # комментария (у каждого детектора своя формулировка).
            for rule, comment in RULE_COMMENTS.items():
                if comment[:30] in item["ru_comment"]:
                    r4_rules[rule] = r4_rules.get(rule, 0) + 1
                    break
    card = {
        "schema": CARD_SCHEMA,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "role_contract": ROLE_CONTRACT,
        "seed": args.seed,
        "golden_frac": args.golden_frac,
        "no_text_included": True,
        "config_sha256": config_sha256,
        "skipped_sources": skipped_sources,
        "evidence_files": total_evidence_files,
        "synth_r4_requested": args.synth_r4,
        "synth_r4_generated": len(r4_synth),
        "duplicates_share": round(duplicates / generated, 6) if generated else 0.0,
        "golden_demoted_for_ngrams": demoted,
        "prompt_format": args.prompt_format,
        "render": render_stats,
        "counts": {
            "total": {
                "records": len(records),
                "train": len(train),
                "golden": len(golden),
            },
            "r9": {
                **_count_role(r9_ids),
                "hard_negative": sum(
                    1 for r in r9_ids if r["meta"].get("notes") == "hard_negative"
                ),
                "oracle": {
                    status: sum(
                        1 for r in r9_ids if r["meta"]["expected"]["status"] == status
                    )
                    for status in R9_STATUSES
                },
            },
            "r4": {
                **_count_role(r4_ids),
                "real": len(r4_real),
                "synthetic": len(r4_synth),
                "rules": r4_rules,
            },
            "r2": {
                **_count_role(r2_ids),
                "real": len(r2_real),
                "synthetic": len(r2_synth),
                "mutations": {
                    rule: sum(
                        1 for r in r2_synth if r["meta"].get("mutation") == rule
                    )
                    for rule in R2_SYNTH_RULES
                },
                "expected_null": sum(
                    1 for r in r2_ids if r["meta"]["expected"] is None
                ),
                "oracle": "keyword_baseline",
                "modes": r2_stats.get("modes", {}),
            },
        },
        "r2_sources": r2_stats or None,
        "scale": {
            "r2_acceptance_n": args.n_r2 if "r2" in roles else 0,
            "r2_budget_tokens": "8M (ADR-071, Proposed)",
            "note": (
                f"n={args.n_r2 if 'r2' in roles else 0} — объём приёмки роли R2 "
                "(golden), а не бюджет 8M токенов; полный SFT-корпус здесь "
                "не производится"
            ),
        },
        "license": {
            "ledger": (
                "internal: журнал режимов репозитория кейса; внешнее "
                "распространение запрещено (AD-6/C-021)"
            )
            if r2_stats
            else None,
            "modes_dir": (
                "external: assets/modes archspine, только чтение; копия в "
                "репозиторий не создаётся"
            )
            if (r2_stats or {}).get("modes_dir")
            else None,
            "tool_schemas": (
                "external: JSON-схемы MCP, только чтение"
                if r2_stats and r2_stats.get("tool_schemas") != "builtin"
                else ("builtin fallback (имена/типы известных инструментов)")
                if r2_stats
                else None
            ),
        },
        "outputs": {"train": train_out, "golden": golden_out},
    }
    card_path = Path(args.card).expanduser()
    card_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = card_path.with_name(card_path.name + ".tmp")
    tmp.write_text(
        json.dumps(card, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    os.replace(tmp, card_path)
    return card


def main(argv: Optional[Sequence[str]] = None) -> int:
    try:
        card = build(sys.argv[1:] if argv is None else argv)
    except RoleBuildError as exc:
        print(f"build_role_sft: {exc}", file=sys.stderr)
        return 2
    total = card["counts"]["total"]
    print(
        f"build_role_sft: r9={card['counts']['r9']['records']} "
        f"r4={card['counts']['r4']['records']} "
        f"r2={card['counts']['r2']['records']} train={total['train']} "
        f"golden={total['golden']} skipped_sources={card['skipped_sources']}",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
