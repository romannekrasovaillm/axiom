#!/usr/bin/env python3
"""Механическая приёмка ролей R9/R4/R2 (DELTA §3.1–3.2, §5; AD-2 — без судьи-LLM).

Офлайн или поверх живого фасада ``env/pocket_server.py``:

* читает golden-записи контракта ``axiom/role-sft-v1``
  (``docs/specs/role-sft-v1.schema.json``);
* отправляет в сервер только ``messages`` (эталон ``meta.expected`` и
  supervised-ход ассистента не уходят — иначе приёмка мерила бы эхо ответа);
* сверяет ответ с ``meta.expected`` механически:

  R9 — ``json_valid``, ``schema_valid`` (``$defs/r9_contract``),
  ``status_match`` (оракул — ``meta.expected.status``), ``false_complete``,
  ``invented_step_refs`` (ссылки ``step:<id>`` вне журнала из user-сообщения);
  R4 — ``coverage`` (найденные ``finding_id`` / машинные), ``id_match``,
  ``quote_substring`` (цитата — подстрока строки hunk без ведущего ``+/-``),
  ``comment_len_ok`` (≤200), ``line_exists`` (``file:line`` есть в находке/
  hunk);
  R2 — ``schema_valid`` (``$defs/r2_call``: ``null | {name, arguments}``),
  ``tool_choice_accuracy`` против эталона, детерминированная keyword-база
  «реплика → инструмент» (без модели, AD-2/C-039), доля null-отказов,
  число сочинённых полей; метрика B1 — ``positives_n`` / ``null_n``,
  ``accuracy_pos`` (полный вызов на позитивах), ``baseline_pos``,
  ``argument_match`` (аргументы на записях с пригодным evidence),
  ``null_precision`` и победа >2 SE по позитивам.  Позитивы разрезаются по
  классам ``mode_tool`` / ``file_harness`` / ``other`` (явные списки
  ``R2_MODE_TOOL_SCHEMAS``/``R2_FILE_HARNESS_TOOLS``); ``underpowered``
  печатается, когда позитивов класса меньше приёмочного объёма 150 (AS-6).
  Если модель не задана
  (``--base-url``/``--stub-responses`` отсутствуют), для R2 измеряется сама
  keyword-база: отчёт помечается ``subject=keyword_baseline`` и победа
  модели над базой не заявляется (``not_measured``);

* считает латентность (TTFT из ``x_axiom_ttft_ms`` или время первого ответа,
  ``tokens_per_sec``, ``call_seconds``; медиана и p95) и применяет пороги
  DELTA §5.

CLI::

    python3 tools/eval_roles.py \\
        --base-url http://127.0.0.1:8099/v1 --model axiom-arch-slice \\
        --golden GOLDEN.jsonl --roles r9,r4 --n 150 \\
        --out evidence/3day-slice/acceptance.json \\
        [--timeout 90] [--stub-responses FILE]

``--stub-responses FILE`` — офлайн-прогон на записанных ответах
(jsonl ``{id, content}``; необязательные ``ttft_ms``/``call_seconds``/
``completion_tokens`` включают расчёт латентности): сервер не нужен.

``--render {none,compact-v1,facade}`` — режим рендера входа ролей
(``tools/role_render.py``, ADR-082 §3):

* ``none`` (по умолчанию) — клиент не рендерит; фасад обязан не рендерить
  (сверка с ``/health.role_render``);
* ``compact-v1`` — клиент рендерит ``messages`` после ``request_messages``
  и перед отправкой; фасад обязан быть в том же режиме (иначе отказ, а не
  тихое расхождение заявленного и фактического рендера);
* ``facade`` — клиент **не** рендерит: фактический режим берётся из
  ``/health.role_render`` и пишется в отчёт значением.  Требует живого
  фасада, который это поле отдаёт.

Отчёт всегда несёт ``prompt_version="chat-v1"``, ``render`` (фактический
режим), ``render_requested``, ``render_source`` и ``render_max_chars``.

**Верификатор R9 (ADR-088 с поправкой от 29.11, offer-70).**  Фасад с
``--role-verify report|enforce`` кладёт решение в тело ответа
(``x_axiom_verifier``); ``_chat_once`` его сохраняет, блок R9 отчёта несёт
обслуживаемые метрики (``status_match``, ``false_complete``,
``invented_step_refs`` — как в ответе фасада) и метрики модели до
верификатора (``status_match_model``, ``false_complete_model``,
``invented_step_refs_model`` = обслуженный + ``ref_masked_count``), счётчики
``verifier_codes{}``/``verifier_modes{}``, ``journal_found`` и
``ref_masked_count``.  Записи с ``journal_truncated`` из модельных метрик
статуса исключены (модель не видела скрытых строк) и посчитаны отдельно
(``journal_truncated_n``).  Пин ``verifier=<mode>`` пишется значением:
``/health.role_verify`` фасада (``verifier_source=facade_health``), режим из
тел ответов обязан с ним совпасть (иначе ``verifier_mode_mismatch`` /
``verifier_extension_missing`` → NOT_MEASURED).  Приёмка под
``report``/``enforce`` — только с ``--render facade`` (клиентский рендер
лишает фасад исходного журнала).  ``invented_step_refs`` считается по всем
трём текстовым полям и по множеству id верификатора (``env/role_verify.py``);
расхождение с прежним ``extract_step_ids`` объявлено в
``extract_step_ids_disagreement_n``.  Без расширения в ответах (verifier off)
метрики модели равны обслуживаемым.

``--think-budget N`` — режим мысли ADR-086 (0 — не измеряется).  Срез
``<think>…</think>`` делается единой функцией ``tools/role_think.py``:
валидаторы R9/R4/R2 получают ``contract_text``, а в блок роли пишутся
``think_present``/``think_closed``/``think_within_budget`` (порог 0,95 по
каждому) и ``think_tokens`` p50/p95.  При выключенном режиме эти поля —
``NOT_MEASURED``, а не 0: нули нельзя читать как провал формата.

**Стоп-правила приёмки (ADR-082 §6, AD-11).** Приёмка роли существует только
на объявленном объёме: ``--n >= --min-n`` (по умолчанию 150) и столько же
фактически измеренных ответов.  Если сервер не поднялся (``/health`` не
отвечает), модель не загружена (``loaded=false``), не заданы пины окружения
(бэкенд, политика точности, детерминизм, чекпойнт + ``tree_hash``,
токенизатор), не совпал sha256 golden или измерено меньше ``--min-n``
ответов — статус ``NOT_MEASURED``, а не PASS/FAIL по части.  Запросы в этом
случае не отправляются (кроме диагностики: ``--diagnostic`` разрешает
справочный прогон, но вердикта не даёт).  Пороги качества не меняются.

Пины окружения записываются в отчёт (AD-11): ``backend``, ``precision``
(``jax_default_matmul_precision``), ``determinism`` (``XLA_FLAGS``), ``seed``,
пути ``ckpt``/``tokenizer``/``config``, ``tree_hash`` чекпойнта, его
sha256 и шаг, sha256 ``tokenizer.model``, раскладка входа, sha256 golden и
sha256 кода эвала/фасада.  Идентичность чекпойнта пишется значениями
(LSN-ebf28aa5): ``pins.identity`` показывает, пригоден ли артефакт для A/B;
без полного набора основных пинов вердикт не выносится.

Код возврата: 0 — PASS, 1 — FAIL, 2 — ошибка входа, 3 — NOT_MEASURED
(включая недоступный сервер и объём ниже приёмочного).  Артефакт прогона —
JSON схемы ``axiom-role-acceptance/1``; поля ``status``/``acceptance_status``
и ``not_measured_reasons`` добавлены к прежним.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import statistics
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import role_render
import run_journal
import role_think

#: Единая реализация среза мысли (ADR-086, миссия W2-3 п. 4): тот же объект
#: функции, что у фасада и RL, — второй реализации в эвале нет.
strip_think = role_think.strip_think

SCHEMA = "axiom-role-acceptance/1"
#: Версия промпта фасада: компактный рендер — часть контракта входа (ADR-082 §3).
PROMPT_VERSION = "chat-v1"
#: Потолок user-сообщения после рендера; фиксируется в отчёте.
DEFAULT_RENDER_MAX_CHARS = role_render.DEFAULT_MAX_CHARS
SUPPORTED_RENDERS = ("none", role_render.RENDER_ID, "facade")
#: Режимы, которые фасад может отдавать в ``/health.role_render``.
SERVER_RENDERS = ("none", role_render.RENDER_ID)
#: Режимы верификатора R9 фасада — ``/health.role_verify`` (ADR-088).
SERVER_VERIFIERS = ("off", "report", "enforce")
#: Поля R9 со ссылками ``step:<id>``: приёмка считает все три (ADR-088, поправка (в)).
R9_REF_FIELDS = ("assumptions", "open_questions", "conflicts_with_prior_decisions")
#: Прежний набор полей (два): значение по умолчанию ``invented_step_refs``, чтобы
#: награда RL (``run_rl_roles``) не менялась от правки эвала.
LEGACY_REF_FIELDS = ("assumptions", "open_questions")
ROLE_CONTRACT = "axiom/role-sft-v1"
SUPPORTED_ROLES = ("r9", "r4", "r2")
STATUS_ENUM = {"complete", "partial", "blocked"}
R9_KEYS = {
    "status",
    "assumptions",
    "open_questions",
    "conflicts_with_prior_decisions",
}
R4_KEYS = {"finding_id", "file", "line", "quote", "ru_comment", "severity"}
R2_KEYS = {"name", "arguments"}
SEVERITY_ENUM = {"info", "warn", "error"}
FINDING_ID_RE = re.compile(r"^F-[0-9a-f]{12}$")

#: Маркеры R2-записи: реплика и входные контракты разбираются механически.
R2_UTTERANCE_RE = re.compile(r"Реплика архитектора:\s*«([^»]*)»")
R2_ALLOWLIST_RE = re.compile(r"Разрешённые инструменты:\s*([^\n]+)")
R2_SCHEMAS_RE = re.compile(r"Схемы инструментов:\s*([^\n]+)")

#: Пороги DELTA §5 (A6–A8).
THRESHOLDS_R9 = {
    "json_valid": 0.95,
    "schema_valid": 0.95,
    "status_match": 1.0,
    "false_complete": 0,
    "invented_step_refs": 0,
}
THRESHOLDS_R4 = {
    "coverage": 0.90,
    "id_match": 1.0,
    "quote_substring": 1.0,
    "comment_len_ok": 1.0,
    "line_exists": 1.0,
}
#: Пороги приёмки R2 (ROLES-IN-ARCHSPINE §7): валидность схемы, точность
#: выбора инструмента против keyword-базы при n≥150 и победа >2 SE.
THRESHOLDS_R2 = {
    "schema_valid": 0.90,
    "tool_choice_accuracy": 0.80,
    "invented_fields": 0,
    "n_min": 150,
    "win_se": 2.0,
}

#: Режимные инструменты R2 — пять схем MCP (ADR-070 п. 6: ``fitness_check``
#: 55/88 + 4; ADR-089 п. 3 перечисляет их явно).  Это целевая задача роли:
#: вызов инструмента режима ArchSpine, а не файловой обвязки.
R2_MODE_TOOL_SCHEMAS: tuple[str, ...] = (
    "spine_lint",
    "fitness_check",
    "adr_new",
    "mode_status",
    "kb_search",
)

#: Файловый харнесс R2 — файловые инструменты обвязки.  Разрез нужен, чтобы
#: не выдавать точность на ``read_file``/``glob`` за точность целевой задачи
#: (ADR-089 п. 3, допущение AS-6).
R2_FILE_HARNESS_TOOLS: tuple[str, ...] = (
    "read_file",
    "write_file",
    "edit_file",
    "grep",
    "glob",
)

R2_TOOL_CLASSES: tuple[str, ...] = ("mode_tool", "file_harness", "other")
R2_CLASS_SOURCE = (
    "ADR-070 п.6 (набор схем R2 — пять MCP: fitness_check + 4) и "
    "ADR-089 п.3 (spine_lint, fitness_check, adr_new, mode_status, kb_search)"
)


def r2_tool_class(name: Optional[str]) -> str:
    """Класс позитива R2 по имени эталонного инструмента.

    ``mode_tool`` — пять схем MCP режима (ADR-070 п. 6, ADR-089 п. 3);
    ``file_harness`` — файловые инструменты обвязки; ``other`` — остальные.
    Классификация механическая: списки выше — единственный источник.
    """
    if name in R2_MODE_TOOL_SCHEMAS:
        return "mode_tool"
    if name in R2_FILE_HARNESS_TOOLS:
        return "file_harness"
    return "other"

#: Z-квантиль 95% (двусторонний) для интервала Уилсона.
WILSON_Z = 1.959963984540054

#: Детерминированная keyword-база «реплика → инструмент» (без модели).
#: Сопоставление — по нормализованным фразам; вес фразы — число слов.
R2_KEYWORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("read_file", ("прочитай файл", "прочти файл", "открой файл", "содержимое файла")),
    ("write_file", ("запиши текст", "создай файл", "сохрани результат")),
    ("edit_file", ("отредактируй файл", "исправь в файле", "внеси правку")),
    ("grep", ("найди в коде", "поищи по файлам", "просканируй код", "вхождения")),
    ("glob", ("перечисли файлы", "список файлов", "под маску", "шаблону имени",
              "образцом имени")),
    ("web_fetch", ("загрузи страницу", "содержимое страницы", "получи содержимое страницы")),
    ("web_search", ("поищи в интернете", "найди в сети", "веб-поиск")),
    ("mode_resolve", ("определи какой режим", "разреши режим", "выбери режим")),
    ("mode_status", ("статус текущего режима", "состояние режима",
                     "о состоянии режима")),
    ("adr_new", ("создай новый adr", "заведи adr", "новый adr",
                 "подготовь новый adr")),
    ("adr_registry", ("реестр adr", "список решений", "пересобери список")),
    ("adr_drift", ("дрейф adr", "расхождения принятых решений")),
    ("significance_score", ("оцени значимость", "оценку значимости",
                            "насколько значимо")),
    ("subagent_run", ("запусти субагента", "делегируй", "передай задачу")),
    ("subagent_wait", ("дождись завершения субагента", "ожидай результата",
                       "дождись ответа")),
    ("subagent_list", ("перечисли запущенных субагентов", "список активных агентов",
                       "перечень субагентов")),
    ("tool_search", ("найди подходящий инструмент", "подбери инструмент",
                     "инструмент по описанию")),
    ("skill_search", ("найди подходящий навык", "поищи навык", "навык из каталога")),
    ("skill_load", ("загрузи нужный навык", "подключи навык",
                    "активируй сохранённый навык")),
    ("kb_search", ("базе знаний", "справочнике", "базу знаний")),
    ("spine_lint", ("линтер архитектуры", "проверь spine", "spine линт")),
    ("fitness_check", ("проверку fitness", "фитнес проверку",
                       "проверку фитнес правил")),
    ("harness_run", ("прогон харнесса", "harness прогон")),
    ("architect_review", ("архитектурное ревью", "ревью архитектора",
                          "обзор архитектуры")),
    ("handoff_create", ("handoff пакет", "пакет передачи", "подготовь handoff")),
    ("model_query", ("запрос к модели", "спроси модель", "запрос к llm")),
    ("constraints_harvest", ("собери ограничения", "выпиши все ограничения",
                             "урожай ограничений")),
    ("reverse_survey", ("обратное исследование", "обзорный обход репозитория",
                        "обследуй репозиторий")),
    ("gaps_to_inbox", ("найди пробелы", "собери пробелы", "определи пробелы")),
    ("discovery_run", ("прогон discovery", "выполни обнаружение",
                       "discovery прогон")),
    ("recover", ("восстанови режим", "продолжи работу после сбоя",
                 "восстановление состояния")),
    ("rubric_evaluate", ("оцени рубрику", "оценку рубрики", "оценку по рубрике")),
    ("doc_outline", ("план документа", "оглавление документа",
                     "структуры документа")),
)

#: Запасной каталог типов аргументов, когда в user-сообщении схем нет.
R2_FALLBACK_FIELDS: dict[str, tuple[str, ...]] = {
    "read_file": ("path", "offset", "limit"),
    "write_file": ("path", "content"),
    "edit_file": ("path", "old_string", "new_string"),
    "grep": ("pattern", "path"),
    "glob": ("pattern",),
    "web_fetch": ("url",),
    "web_search": ("query",),
    "mode_resolve": ("mode",),
    "mode_status": ("mode",),
    "adr_new": ("title", "context"),
    "adr_registry": (),
    "adr_drift": ("path",),
    "significance_score": ("text",),
    "subagent_run": ("prompt",),
    "subagent_wait": ("ids",),
    "subagent_list": (),
    "tool_search": ("query",),
    "skill_search": ("query",),
    "skill_load": ("name",),
    "kb_search": ("query",),
    "spine_lint": ("path",),
    "fitness_check": ("path",),
    "harness_run": ("command",),
    "architect_review": ("path",),
    "handoff_create": ("task",),
    "model_query": ("prompt",),
    "constraints_harvest": ("path",),
    "reverse_survey": ("path",),
    "gaps_to_inbox": ("path",),
    "discovery_run": ("path",),
    "recover": (),
    "rubric_evaluate": ("path",),
    "doc_outline": ("title",),
}

TARGET_TOKENS_PER_SEC = 130.0
MAX_TTFT_MS = 2000.0
DEFAULT_TIMEOUT_SECS = 90.0
DEFAULT_MAX_TOKENS = 1024

#: Загрузка чекпойнта и компиляция — до измеряемых запросов (lazy load
#: фасада иначе попал бы в TTFT первого ответа; 503 без модели — стоп).
DEFAULT_WARMUP_TIMEOUT_SECS = 600.0

#: Объём приёмки роли (ROLES-IN-ARCHSPINE §7, ADR-080 AS-2).  Меньше —
#: только справочный прогон ``--diagnostic``; вердикта он не даёт.
MIN_ACCEPTANCE_N = 150

#: Статусы приёмки (AD-2: механический вердикт, без «частичного PASS»).
STATUS_PASS = "PASS"
STATUS_FAIL = "FAIL"
STATUS_NOT_MEASURED = "NOT_MEASURED"

#: Ожидаемый формат промпта сервера (ADR-083, канон ``chat-v1``).
EXPECTED_PROMPT_FORMAT = "tokens"


class InputError(Exception):
    """Ошибка входа приёмки (код возврата 2)."""


def sha256_file(path: Path) -> str:
    """sha256 файла; нечитаемый файл — ошибка входа (2), не пустая строка."""
    digest = hashlib.sha256()
    try:
        with open(path, "rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError as exc:
        raise InputError(f"не читается {path}: {exc}") from exc
    return digest.hexdigest()


def _repo_sha256(relative: str) -> Optional[str]:
    """sha256 файла репозитория (пин кода без зависимости от git)."""
    path = Path(__file__).resolve().parents[1] / relative
    try:
        return sha256_file(path)
    except InputError:
        return None


#: Шаг чекпойнта в имени каталога: ``step-000123``, ``sft_step_4000``,
#: ``checkpoint-40m-step-00001221`` — берётся последнее число в хвосте.
#: Границы — lookaround, чтобы соседние компоненты пути не «съедали»
#: разделитель и не теряли следующий ``step-`` (напр. ``.../step_00/step-123``).
CKPT_STEP_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:sft_)?step[-_]?0*(\d+)(?![0-9])"
)


def checkpoint_step_from_path(path: Optional[str]) -> Optional[int]:
    """Шаг чекпойнта из имени каталога/файла; нет числа — ``None``.

    Значение пина (LSN-ebf28aa5): отчёт приёмки обязан нести шаг чекпойнта,
    а не только путь.  Имя — единственный источник, который есть у эвала без
    загрузки orbax; явный ``--ckpt-step`` важнее имени.
    """
    if not path:
        return None
    matches = CKPT_STEP_RE.findall(str(path))
    if not matches:
        return None
    try:
        return int(matches[-1])
    except ValueError:
        return None


def _optional_sha256(path: Path) -> Optional[str]:
    """sha256 файла или ``None``, если файла нет/он нечитаем (пин не обязателен)."""
    try:
        if not path.is_file():
            return None
        return sha256_file(path)
    except (OSError, InputError):
        return None


def checkpoint_sha256(
    path: Optional[str], explicit: Optional[str] = None
) -> Optional[str]:
    """sha256 чекпойнта: явный пин, манифест каталога или сам файл.

    Канонический чекпойнт ``net.checkpoint`` пишет рядом ``manifest.json``
    (``checkpoint_hash`` = tree_hash).  Для «пина значением» хешируется
    манифест: он меняется вместе с весами и не требует чтения orbax.
    """
    if explicit:
        return str(explicit)
    if not path:
        return None
    candidate = Path(os.path.expanduser(str(path)))
    if candidate.is_dir():
        return _optional_sha256(candidate / "manifest.json")
    if candidate.is_file():
        return _optional_sha256(candidate)
    return None


def tokenizer_sha256(
    path: Optional[str], explicit: Optional[str] = None
) -> Optional[str]:
    """sha256 ``tokenizer.model``: файл или каталог с ним."""
    if explicit:
        return str(explicit)
    if not path:
        return None
    candidate = Path(os.path.expanduser(str(path)))
    if candidate.is_dir():
        return _optional_sha256(candidate / "tokenizer.model")
    return _optional_sha256(candidate)


def health_url(base_url: str) -> str:
    """``/health`` фасада из OpenAI-совместимого ``base_url`` (…/v1)."""
    root = base_url.rstrip("/")
    if root.endswith("/v1"):
        root = root[: -len("/v1")]
    return root + "/health"


def probe_health(base_url: str, timeout: float = 5.0) -> dict[str, Any]:
    """Проверить, что фасад поднят и модель загружена, ДО дорогих запросов.

    Возвращает ``{ok, url, error, data}`` без исключений: недоступность —
    это стоп-правило ``server_unavailable``, а не падение эвала.
    """
    url = health_url(base_url)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        request = urllib.request.Request(url, method="GET")
        with opener.open(request, timeout=timeout) as response:
            raw = response.read()
    except Exception as exc:  # noqa: BLE001 — недоступность = NOT_MEASURED
        return {
            "ok": False,
            "url": url,
            "error": f"{type(exc).__name__}: {exc}",
            "data": None,
        }
    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        return {
            "ok": False,
            "url": url,
            "error": f"ответ /health не JSON: {exc}",
            "data": None,
        }
    if not isinstance(data, dict):
        return {
            "ok": False,
            "url": url,
            "error": "/health вернул не объект",
            "data": None,
        }
    return {"ok": True, "url": url, "error": None, "data": data}


def warmup_server(
    base_url: str, model: str, timeout: float = DEFAULT_WARMUP_TIMEOUT_SECS
) -> dict[str, Any]:
    """Один запрос ``max_tokens=1``, чтобы фасад загрузил чекпойнт.

    Фасад грузит модель лениво: ``/health`` до первого запроса отдаёт
    ``loaded=false`` даже у исправного сервера.  Прогрев отделяет загрузку и
    компиляцию от измеряемых ответов и отличает «ещё не загружено» от
    «загрузить невозможно» (503 на прогреве — стоп ``model_not_loaded``).
    """
    url = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": "warmup"}],
        "temperature": 0.0,
        "seed": 1337,
        "max_tokens": 1,
        "stream": False,
    }
    request = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    started = time.perf_counter()
    try:
        with opener.open(request, timeout=timeout) as response:
            raw = response.read()
        elapsed = time.perf_counter() - started
    except urllib.error.HTTPError as exc:
        try:
            detail = exc.read().decode("utf-8", errors="replace")[:300]
        except OSError:
            detail = ""
        return {
            "ok": False,
            "error": f"HTTP {exc.code}: {detail}".strip(),
            "elapsed_seconds": round(time.perf_counter() - started, 3),
        }
    except Exception as exc:  # noqa: BLE001 — отказ прогрева = стоп
        return {
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
            "elapsed_seconds": round(time.perf_counter() - started, 3),
        }
    try:
        body = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        return {
            "ok": False,
            "error": f"ответ прогрева не JSON: {exc}",
            "elapsed_seconds": round(elapsed, 3),
        }
    return {
        "ok": True,
        "error": None,
        "elapsed_seconds": round(elapsed, 3),
        "loaded": True,
        "choices": len(body.get("choices") or []) if isinstance(body, dict) else 0,
    }


def expected_decode_guard(roles: list[str]) -> Optional[str]:
    """Один режим guard на прогон: для одной роли — её guard, иначе None."""
    return roles[0] if len(roles) == 1 else None


def environment_pin_mismatches(args: argparse.Namespace) -> list[str]:
    """Расхождения объявленных пинов с окружением процесса (AD-11).

    Проверяются только переменные, которые реально заданы: eval может жить
    в отдельной оболочке от сервера, и требовать от него JAX-переменные
    значило бы мерить оболочку, а не прогон.  Если переменная задана и
    расходится с флагом — это дефект пина, а не «другое окружение».
    """
    mismatches: list[str] = []
    backend = os.environ.get("NET_JAX_BACKEND")
    if args.backend and backend and backend != args.backend:
        mismatches.append(
            f"NET_JAX_BACKEND={backend!r} != --backend={args.backend!r}"
        )
    platforms = os.environ.get("JAX_PLATFORMS")
    if args.backend == "gpu" and platforms and "cuda" not in platforms.lower():
        mismatches.append(
            f"JAX_PLATFORMS={platforms!r} не содержит cuda при --backend=gpu"
        )
    precision = os.environ.get("JAX_DEFAULT_MATMUL_PRECISION")
    if args.precision and precision and precision != args.precision:
        mismatches.append(
            "JAX_DEFAULT_MATMUL_PRECISION="
            f"{precision!r} != --precision={args.precision!r}"
        )
    xla_flags = os.environ.get("XLA_FLAGS")
    if args.determinism and xla_flags and args.determinism not in xla_flags:
        mismatches.append(
            f"XLA_FLAGS={xla_flags!r} не содержит {args.determinism!r}"
        )
    return mismatches


def build_pins(
    args: argparse.Namespace,
    golden_path: Path,
    golden_sha256: str,
    seed: int,
    roles: list[str],
) -> dict[str, Any]:
    """Пины окружения и идентичности прогона (AD-11, ADR-083 §5).

    Пины — операторские: фасад этой ревизии не отдаёт бэкенд/точность в
    ``/health``.  Отчёт фиксирует их рядом с сырым ``/health``, чтобы вердикт
    нельзя было перенести на другое окружение молча.
    """
    guard_expected = expected_decode_guard(roles)
    golden_match: Optional[bool] = None
    if args.expect_golden_sha256:
        golden_match = golden_sha256 == args.expect_golden_sha256
    ckpt_sha256 = checkpoint_sha256(
        args.ckpt, getattr(args, "ckpt_sha256", None)
    )
    ckpt_step = getattr(args, "ckpt_step", None)
    if ckpt_step is None:
        ckpt_step = checkpoint_step_from_path(args.ckpt)
    tok_sha256 = tokenizer_sha256(
        args.tokenizer, getattr(args, "tokenizer_sha256", None)
    )
    pins: dict[str, Any] = {
        "backend": args.backend,
        "precision": args.precision,
        "determinism": args.determinism,
        "seed": int(seed),
        "request_seed": int(args.seed),
        "temperature": 0.0,
        "model": args.model,
        "base_url": args.base_url,
        "server_prompt_format": args.server_prompt_format,
        "expected_prompt_format": EXPECTED_PROMPT_FORMAT,
        "decode_guard": args.decode_guard,
        "expected_decode_guard": guard_expected,
        "server_role_max_tokens": int(args.role_max_tokens),
        "server_no_repeat_ngram": int(args.no_repeat_ngram),
        "server_think_budget": int(getattr(args, "think_budget", 0)),
        "request_max_tokens": DEFAULT_MAX_TOKENS,
        "render": args.render,
        "timeout_seconds": float(args.timeout),
        "max_runtime_seconds": float(args.max_runtime),
        "warmup": not bool(args.no_warmup),
        "warmup_timeout_seconds": float(args.warmup_timeout),
        "checkpoint": {
            "path": args.ckpt,
            "tree_hash": args.ckpt_tree_hash,
            "sha256": ckpt_sha256,
            "step": int(ckpt_step) if ckpt_step is not None else None,
        },
        "tokenizer": args.tokenizer,
        "tokenizer_sha256": tok_sha256,
        "layout": {
            "prompt_version": PROMPT_VERSION,
            "prompt_format": args.server_prompt_format,
            "render": args.render,
            "render_max_chars": DEFAULT_RENDER_MAX_CHARS,
        },
        "config": args.config,
        "process_env": {
            "NET_JAX_BACKEND": os.environ.get("NET_JAX_BACKEND"),
            "JAX_PLATFORMS": os.environ.get("JAX_PLATFORMS"),
            "JAX_DEFAULT_MATMUL_PRECISION": os.environ.get(
                "JAX_DEFAULT_MATMUL_PRECISION"
            ),
            "AXIOM_COMPUTE_DTYPE": os.environ.get("AXIOM_COMPUTE_DTYPE"),
            "XLA_FLAGS": os.environ.get("XLA_FLAGS"),
        },
        "code_sha256": {
            "tools/eval_roles.py": _repo_sha256("tools/eval_roles.py"),
            "env/pocket_server.py": _repo_sha256("env/pocket_server.py"),
        },
        "golden": {
            "path": str(golden_path),
            "sha256": golden_sha256,
            "expected_sha256": args.expect_golden_sha256,
            "match": golden_match,
        },
    }
    missing: list[str] = []
    for field in ("backend", "precision", "determinism"):
        if not getattr(args, field):
            missing.append(field)
    if not args.ckpt:
        missing.append("checkpoint.path")
    if not args.ckpt_tree_hash:
        missing.append("checkpoint.tree_hash")
    if not args.tokenizer:
        missing.append("tokenizer")
    if args.server_prompt_format != EXPECTED_PROMPT_FORMAT:
        missing.append(f"server_prompt_format={EXPECTED_PROMPT_FORMAT}")
    if guard_expected and args.decode_guard != guard_expected:
        missing.append(f"decode_guard={guard_expected}")
    pins["missing"] = missing
    pins["complete"] = not missing
    # Идентичность прогона для сравнимости (значениями, не путями).  Это не
    # стоп-правило приёмки: отсутствие хеша/шага делает артефакт непригодным
    # для A/B (`tools/check_eval_comparability.py`), но не отменяет замер.
    identity_missing: list[str] = []
    if not args.ckpt:
        identity_missing.append("checkpoint.path")
    if not args.ckpt_tree_hash:
        identity_missing.append("checkpoint.tree_hash")
    if not ckpt_sha256:
        identity_missing.append("checkpoint.sha256")
    if ckpt_step is None:
        identity_missing.append("checkpoint.step")
    if not tok_sha256:
        identity_missing.append("tokenizer_sha256")
    pins["identity"] = {
        "complete": not identity_missing,
        "missing": identity_missing,
    }
    return pins


def stop_rule(code: str, detail: str) -> dict[str, str]:
    """Запись стоп-правила: код (машинный) и факт (человеческий)."""
    return {"code": code, "detail": detail}


# ---------------------------------------------------------------------------
# Чтение golden и stub-ответов
# ---------------------------------------------------------------------------


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    try:
        handle = open(path, "r", encoding="utf-8")
    except OSError as exc:
        raise InputError(f"не читается {path}: {exc}") from exc
    records: list[dict[str, Any]] = []
    with handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                record = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise InputError(f"{path}:{line_number}: не JSON: {exc}") from exc
            if not isinstance(record, dict):
                raise InputError(f"{path}:{line_number}: запись не объект")
            records.append(record)
    return records


def _validate_record(record: dict[str, Any], source: str) -> None:
    """Проверить минимум контракта, достаточный для механической сверки."""
    for key in ("id", "role", "messages", "meta"):
        if key not in record:
            raise InputError(f"{source}: нет поля {key!r} (контракт {ROLE_CONTRACT})")
    if not isinstance(record["id"], str) or not record["id"]:
        raise InputError(f"{source}: id должен быть непустой строкой")
    role = record["role"]
    if not isinstance(role, str) or role.upper() not in ("R2", "R9", "R4"):
        raise InputError(f"{source}: role {role!r} не из R2|R9|R4")
    messages = record["messages"]
    if not isinstance(messages, list) or not messages:
        raise InputError(f"{source}: messages[] пуст или не список")
    for index, message in enumerate(messages):
        if not isinstance(message, dict):
            raise InputError(f"{source}: messages[{index}] не объект")
        if not isinstance(message.get("role"), str) or not isinstance(
            message.get("content"), str
        ):
            raise InputError(f"{source}: messages[{index}] без role/content")
    meta = record["meta"]
    if not isinstance(meta, dict):
        raise InputError(f"{source}: meta не объект")
    contract = meta.get("role_contract")
    if contract is not None and contract != ROLE_CONTRACT:
        raise InputError(
            f"{source}: meta.role_contract={contract!r}, ожидается {ROLE_CONTRACT!r}"
        )


def load_golden(path: Path, roles: list[str], n: int) -> dict[str, list[dict[str, Any]]]:
    """Загрузить golden и выбрать по ``n`` записей на каждую запрошенную роль."""
    records = _read_jsonl(path)
    selected: dict[str, list[dict[str, Any]]] = {role: [] for role in roles}
    for index, record in enumerate(records, start=1):
        _validate_record(record, f"{path}:{index}")
        role = str(record["role"]).lower()
        if role in ("r9", "r4", "r2") and "expected" not in record["meta"]:
            # Оракул обязателен для каждой записи роли, даже вне выборки --n:
            # golden по контракту не бывает без эталона, а молчаливый пропуск
            # маскировал бы дефект набора.
            raise InputError(
                f"{path}:{index}: golden-запись {record['id']} без meta.expected "
                "— оракул приёмки отсутствует (молчаливый пропуск запрещён)"
            )
        if role == "r2" and not valid_r2_call(record["meta"]["expected"]):
            raise InputError(
                f"{path}:{index}: meta.expected {record['id']} не по $defs/r2_call "
                "(null | {name, arguments})"
            )
        if role not in selected:
            continue
        if len(selected[role]) >= n:
            continue
        selected[role].append(record)
    for role in roles:
        if not selected[role]:
            raise InputError(f"в golden нет записей роли {role.upper()} для приёмки")
    return selected


def load_stub_responses(path: Path) -> dict[str, dict[str, Any]]:
    """Офлайн-кассета ответов ``{id, content[, ttft_ms, call_seconds, ...]}``."""
    responses: dict[str, dict[str, Any]] = {}
    for index, entry in enumerate(_read_jsonl(path), start=1):
        record_id = entry.get("id")
        if not isinstance(record_id, str) or not record_id:
            raise InputError(f"{path}:{index}: stub-ответ без id")
        if not isinstance(entry.get("content"), str):
            raise InputError(f"{path}:{index}: stub-ответ {record_id} без content")
        if record_id in responses:
            raise InputError(f"{path}:{index}: дубль id {record_id} в stub-ответах")
        responses[record_id] = entry
    return responses


def record_user_text(record: dict[str, Any]) -> str:
    """User-сообщение записи (вход роли, без эталона)."""
    for message in record["messages"]:
        if isinstance(message, dict) and message.get("role") == "user":
            return str(message.get("content", ""))
    return ""


def request_messages(record: dict[str, Any]) -> list[dict[str, str]]:
    """Сообщения для сервера: без эталона и без supervised-хода ассистента."""
    messages: list[dict[str, str]] = []
    for message in record["messages"]:
        try:
            mask = int(message.get("assistant_mask") or 0)
        except (TypeError, ValueError):
            mask = 0
        if message.get("role") == "assistant" and mask == 1:
            continue
        messages.append(
            {"role": str(message["role"]), "content": str(message["content"])}
        )
    # Целевой ход — последний assistant (даже если генератор не проставил маску):
    # отправлять его значило бы просить модель повторить эталон.
    if messages and messages[-1]["role"] == "assistant":
        messages.pop()
    return messages


def apply_render(
    messages: list[dict[str, str]],
    render: str,
    *,
    max_chars: int = DEFAULT_RENDER_MAX_CHARS,
) -> list[dict[str, str]]:
    """Рендер входа перед отправкой: ``none``/``facade`` — identity, иначе compact-v1.

    ``facade`` — режим «рендерит сервер»: клиент отправляет исходные
    сообщения, фактический рендер берётся из ``/health.role_render`` и
    сверяется в ``main`` до сбора ответов.
    """
    if render in ("none", "facade"):
        return messages
    if render == role_render.RENDER_ID:
        return role_render.render_compact(messages, max_chars=max_chars)
    raise InputError(f"рендер {render!r} не поддерживается ({SUPPORTED_RENDERS})")


def server_role_render(health: Optional[dict[str, Any]]) -> Optional[str]:
    """``/health.role_render`` живого фасада; ``None`` — поле не отдано.

    ``None`` означает фасад ревизии до ADR-082 §3-фикса: он рендер не
    применяет, то есть фактический режим — ``none``.  Для ``--render facade``
    отсутствие поля — отказ: фактическое значение неизвестно, а не «none по
    догадке».
    """
    if not health or not health.get("ok"):
        return None
    data = health.get("data")
    if not isinstance(data, dict):
        return None
    raw = data.get("role_render")
    if raw is None:
        return None
    if not isinstance(raw, str) or raw not in SERVER_RENDERS:
        raise InputError(
            f"/health.role_render={raw!r} не из {SERVER_RENDERS}"
        )
    return raw


def server_role_verify(health: Optional[dict[str, Any]]) -> Optional[str]:
    """``/health.role_verify`` живого фасада; ``None`` — поле не отдано.

    ``None`` означает фасад ревизии до offer-70: верификатора в нём нет, то
    есть фактический режим — ``off``.  Неизвестное значение — отказ входа,
    а не догадка: режим верификатора — пин приёмки (ADR-088, AD-11).
    """
    if not health or not health.get("ok"):
        return None
    data = health.get("data")
    if not isinstance(data, dict):
        return None
    raw = data.get("role_verify")
    if raw is None:
        return None
    if not isinstance(raw, str) or raw not in SERVER_VERIFIERS:
        raise InputError(
            f"/health.role_verify={raw!r} не из {SERVER_VERIFIERS}"
        )
    return raw


# ---------------------------------------------------------------------------
# Механические извлечения из user-сообщения
# ---------------------------------------------------------------------------


def _json_values(text: str) -> list[Any]:
    """Все сбалансированные JSON-объекты/массивы, встроенные в текст."""
    spans: list[tuple[int, int]] = []
    depth = 0
    start: Optional[int] = None
    in_string = False
    escaped = False
    for index, char in enumerate(text):
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char in "{[":
            if depth == 0:
                start = index
            depth += 1
        elif char in "}]":
            if depth:
                depth -= 1
                if depth == 0 and start is not None:
                    spans.append((start, index + 1))
                    start = None
    values: list[Any] = []
    for begin, end in spans:
        try:
            values.append(json.loads(text[begin:end]))
        except json.JSONDecodeError:
            continue
    return values


def _walk_dicts(value: Any):
    if isinstance(value, dict):
        yield value
        for item in value.values():
            yield from _walk_dicts(item)
    elif isinstance(value, list):
        for item in value:
            yield from _walk_dicts(item)


def _norm_path(path: Any) -> str:
    text = str(path or "").strip().replace("\\", "/")
    while text.startswith("./"):
        text = text[2:]
    for prefix in ("a/", "b/"):
        if text.startswith(prefix):
            text = text[2:]
    return text


def _same_file(left: Any, right: Any) -> bool:
    a, b = _norm_path(left), _norm_path(right)
    if not a or not b:
        return False
    return a == b or a.endswith("/" + b) or b.endswith("/" + a)


def extract_machine_findings(user_text: str) -> list[dict[str, Any]]:
    """Машинные находки ``[{finding_id, rule, file, line}]`` из user-сообщения."""
    findings: list[dict[str, Any]] = []
    seen: set[str] = set()
    for value in _json_values(user_text):
        for obj in _walk_dicts(value):
            finding_id = obj.get("finding_id")
            if not isinstance(finding_id, str) or not finding_id:
                continue
            if finding_id in seen:
                continue
            seen.add(finding_id)
            findings.append(obj)
    if findings:
        return findings
    # Текст без разбираемого JSON: id всё равно извлекаются (file/line — нет).
    for match in re.finditer(r'"finding_id"\s*:\s*"([^"]+)"', user_text):
        finding_id = match.group(1)
        if finding_id and finding_id not in seen:
            seen.add(finding_id)
            findings.append({"finding_id": finding_id})
    return findings


def extract_hunk_sections(
    user_text: str,
) -> tuple[dict[str, list[str]], dict[str, list[tuple[int, int]]]]:
    """Разбить user-сообщение на секции файлов и диапазоны строк ``@@``.

    Понимает формат unified diff: ``diff --git a/X b/X``, ``+++ b/X``,
    ``@@ -a,b +c,d @@``.  Если заголовков нет, секций не будет — проверка
    цитаты откатится к строкам всего сообщения.
    """
    sections: dict[str, list[str]] = {}
    ranges: dict[str, list[tuple[int, int]]] = {}
    current: Optional[str] = None
    for line in user_text.splitlines():
        match = re.match(r"^diff --git a/(.+?) b/(.+)$", line)
        if match:
            current = _norm_path(match.group(2))
            sections.setdefault(current, [])
            continue
        match = re.match(r"^\+\+\+ (?:b/)?(.+)$", line)
        if match:
            current = _norm_path(match.group(1))
            sections.setdefault(current, [])
            continue
        match = re.match(r"^--- (?:a/)?(.+)$", line)
        if match and current is None:
            current = _norm_path(match.group(1))
            sections.setdefault(current, [])
            continue
        match = re.match(
            r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", line
        )
        if match and current is not None:
            new_start = int(match.group(3))
            new_count = max(int(match.group(4) or 1), 1)
            ranges.setdefault(current, []).append(
                (new_start, new_start + new_count - 1)
            )
            sections[current].append(line)
            continue
        if current is not None:
            sections[current].append(line)
    return sections, ranges


def _strip_diff_marker(line: str) -> str:
    if line[:1] in ("+", "-", " "):
        return line[1:]
    return line


def quote_in_hunks(
    quote: str,
    user_text: str,
    file: Any,
    sections: dict[str, list[str]],
) -> bool:
    """Цитата — подстрока строки hunk (ведущий ``+/-/`` не входит в цитату)."""
    if not isinstance(quote, str) or not quote:
        return False
    lines: list[str] = []
    if sections:
        for name, block in sections.items():
            if file is not None and _same_file(name, file):
                lines.extend(block)
        if not lines:
            return False  # файл ответа не встречается в hunk'ах
    else:
        lines = user_text.splitlines()
    for line in lines:
        if quote in line:
            return True
        stripped = _strip_diff_marker(line)
        if stripped != line and quote in stripped:
            return True
    return False


def line_exists(
    file: Any,
    line: Any,
    machine_findings: list[dict[str, Any]],
    ranges: dict[str, list[tuple[int, int]]],
) -> bool:
    """``file:line`` — машинная находка или строка внутри hunk-диапазона."""
    if not isinstance(file, str) or not file.strip():
        return False
    if isinstance(line, bool) or not isinstance(line, int) or line < 1:
        return False
    for finding in machine_findings:
        if _same_file(finding.get("file"), file):
            try:
                if int(finding.get("line")) == line:
                    return True
            except (TypeError, ValueError):
                continue
    for name, spans in ranges.items():
        if _same_file(name, file) and any(
            start <= line <= end for start, end in spans
        ):
            return True
    return False


def extract_step_ids(user_text: str) -> set[str]:
    """Идентификаторы шагов журнала из user-сообщения (ключ ``step``)."""
    ids: set[str] = set()
    for value in _json_values(user_text):
        for obj in _walk_dicts(value):
            step = obj.get("step")
            if isinstance(step, (str, int)) and not isinstance(step, bool):
                ids.add(str(step))
    for match in re.finditer(r'"step"\s*:\s*(?:"([^"]*)"|(-?\d+))', user_text):
        ids.add(match.group(1) if match.group(1) is not None else match.group(2))
    ids.discard("")
    return ids


_STEP_REF_RE = re.compile(r"step:\s*([^\s,;)\]}'\"]+)")


def step_references(text: str) -> list[str]:
    """Ссылки ``step:<id>`` в строке отчёта (хвостовая пунктуация отброшена)."""
    return [match.group(1).rstrip(".,;:") for match in _STEP_REF_RE.finditer(text)]


def invented_step_refs(
    parsed: dict[str, Any], journal_ids: set[str], *, fields=tuple(LEGACY_REF_FIELDS)
) -> int:
    """Сколько ссылок ``step:<id>`` вне журнала — по одному вхождению на ссылку.

    ``fields`` — текстовые поля контракта: по умолчанию прежние два
    (``assumptions``/``open_questions`` — так считает награда RL), приёмка R9
    передаёт все три (:data:`R9_REF_FIELDS`, ADR-088 поправка (в)).  Считаются
    только элементы-строки списков — там же верификатор фасада заменяет ссылки.
    """
    count = 0
    for key in fields:
        items = parsed.get(key)
        if not isinstance(items, list):
            continue
        for item in items:
            if not isinstance(item, str):
                continue
            for reference in step_references(item):
                if reference and reference not in journal_ids:
                    count += 1
    return count


# ---------------------------------------------------------------------------
# Валидация ответов по $defs схемы axiom/role-sft-v1
# ---------------------------------------------------------------------------


def valid_r9_contract(parsed: Any) -> bool:
    if not isinstance(parsed, dict):
        return False
    if set(parsed) != R9_KEYS:
        return False
    if parsed.get("status") not in STATUS_ENUM:
        return False
    for key in ("assumptions", "open_questions", "conflicts_with_prior_decisions"):
        items = parsed.get(key)
        if not isinstance(items, list) or not all(
            isinstance(item, str) for item in items
        ):
            return False
    return True


def valid_r4_item(item: Any) -> bool:
    if not isinstance(item, dict) or set(item) != R4_KEYS:
        return False
    finding_id = item.get("finding_id")
    if not isinstance(finding_id, str) or not FINDING_ID_RE.match(finding_id):
        return False
    if not isinstance(item.get("file"), str) or not item["file"]:
        return False
    line = item.get("line")
    if isinstance(line, bool) or not isinstance(line, int) or line < 1:
        return False
    quote = item.get("quote")
    if not isinstance(quote, str) or len(quote) < 20:
        return False
    comment = item.get("ru_comment")
    if not isinstance(comment, str) or not 1 <= len(comment) <= 200:
        return False
    if item.get("severity") not in SEVERITY_ENUM:
        return False
    return True


def valid_r2_call(parsed: Any) -> bool:
    """``$defs/r2_call``: ``null`` либо ``{name, arguments}`` без лишних полей."""
    if parsed is None:
        return True
    if not isinstance(parsed, dict) or set(parsed) != R2_KEYS:
        return False
    name = parsed.get("name")
    if not isinstance(name, str) or not name:
        return False
    return isinstance(parsed.get("arguments"), dict)


# ---------------------------------------------------------------------------
# R2: keyword-база «реплика → инструмент» (детерминированно, без модели)
# ---------------------------------------------------------------------------


def extract_r2_utterance(user_text: str) -> str:
    """Реплика архитектора из user-сообщения (маркер ``«…»``)."""
    match = R2_UTTERANCE_RE.search(user_text)
    if match:
        return match.group(1)
    # Маркера нет (ручная запись): репликой считаем последнюю непустую строку.
    for line in reversed(user_text.splitlines()):
        stripped = line.strip()
        if stripped:
            return stripped
    return ""


def extract_r2_allowlist(user_text: str) -> set[str]:
    """Allowlist режима из user-сообщения (пустое множество — не задан)."""
    match = R2_ALLOWLIST_RE.search(user_text)
    if not match:
        return set()
    names: set[str] = set()
    for token in match.group(1).split(","):
        name = token.strip()
        if re.fullmatch(r"[A-Za-z0-9_.-]+", name):
            names.add(name)
    return names


def _split_top_level(body: str) -> list[str]:
    """Разбить ``a{x,y}, b{z}`` по запятым верхнего уровня."""
    parts: list[str] = []
    depth = 0
    current: list[str] = []
    for char in body:
        if char == "{":
            depth += 1
        elif char == "}":
            depth = max(depth - 1, 0)
        if char == "," and depth == 0:
            parts.append("".join(current).strip())
            current = []
            continue
        current.append(char)
    if current:
        parts.append("".join(current).strip())
    return [part for part in parts if part]


def extract_r2_schemas(user_text: str) -> dict[str, set[str]]:
    """Схемы аргументов ``name{field:type, ...}`` из user-сообщения."""
    match = R2_SCHEMAS_RE.search(user_text)
    if not match:
        return {}
    schemas: dict[str, set[str]] = {}
    for entry in _split_top_level(match.group(1)):
        if "{" not in entry or "}" not in entry:
            continue
        name, inner = entry.split("{", 1)
        name = name.strip()
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", name):
            continue
        fields: set[str] = set()
        for part in inner.rsplit("}", 1)[0].split(","):
            if ":" not in part:
                continue
            field = part.split(":", 1)[0].strip()
            if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", field):
                fields.add(field)
        schemas[name] = fields
    return schemas


def _normalize_ru(text: str) -> str:
    lowered = text.lower().replace("ё", "е")
    return re.sub(r"[^0-9a-zа-я]+", " ", lowered).strip()


_NORMALIZED_KEYWORDS: tuple[tuple[str, tuple[str, ...]], ...] = tuple(
    (tool, tuple(_normalize_ru(phrase) for phrase in phrases))
    for tool, phrases in R2_KEYWORDS
)


def keyword_baseline_call(user_text: str) -> Optional[dict[str, Any]]:
    """Детерминированная keyword-база «реплика → инструмент» (AD-2: без модели).

    Кандидаты сужаются allowlist'ом режима из user-сообщения; побеждает
    инструмент с наибольшим суммарным весом совпавших фраз (вес — число слов),
    при равенстве — лексикографически первый.  Нет совпадений — ``None``
    (fail-closed, как у роли).
    """
    utterance = _normalize_ru(extract_r2_utterance(user_text))
    if not utterance:
        return None
    allowlist = extract_r2_allowlist(user_text)
    best_tool: Optional[str] = None
    best_score = 0.0
    for tool, phrases in _NORMALIZED_KEYWORDS:
        if allowlist and tool not in allowlist:
            continue
        score = 0.0
        for phrase in phrases:
            if phrase and f" {phrase} " in f" {utterance} ":
                score += len(phrase.split())
        if score <= 0:
            continue
        if score > best_score or (
            score == best_score
            and best_tool is not None
            and tool < best_tool
        ):
            best_tool = tool
            best_score = score
    if best_tool is None:
        return None
    return {"name": best_tool, "arguments": {}}


def count_invented_fields(
    parsed: Any, schemas: dict[str, set[str]]
) -> int:
    """Сколько полей ``arguments`` не описано схемой инструмента (сочинённые)."""
    if not isinstance(parsed, dict):
        return 0
    name = parsed.get("name")
    arguments = parsed.get("arguments")
    if not isinstance(name, str) or not isinstance(arguments, dict):
        return 0
    if name in schemas:
        allowed = schemas[name]
    else:
        allowed = set(R2_FALLBACK_FIELDS.get(name, ()))
    return sum(1 for field in arguments if field not in allowed)


def wilson_interval(
    successes: int, total: int, z: float = WILSON_Z
) -> tuple[float, float, float]:
    """Интервал Уилсона 95%: ``(low, p, high)``; при n=0 — нули."""
    if total <= 0:
        return (0.0, 0.0, 0.0)
    p = successes / total
    denominator = 1.0 + z * z / total
    centre = (p + z * z / (2 * total)) / denominator
    half = (
        z
        * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total))
        / denominator
    )
    return (
        round(max(0.0, centre - half), 6),
        round(p, 6),
        round(min(1.0, centre + half), 6),
    )


def parse_content(content: str) -> tuple[bool, Any]:
    """Строгий разбор ответа: JSON и ничего вокруг (контракт роли)."""
    try:
        return True, json.loads(content.strip())
    except (json.JSONDecodeError, AttributeError):
        return False, None


# ---------------------------------------------------------------------------
# Метрики
# ---------------------------------------------------------------------------


def _ratio(numerator: int, denominator: int) -> float:
    return round(numerator / denominator, 6) if denominator else 0.0


def _format_optional_metric(value: Optional[float]) -> str:
    """Печать метрики: ``n/a`` для неопределённой (нет знаменателя)."""
    return "n/a" if value is None else f"{value:.6f}"


def _role_verify_module():
    """``env.role_verify`` — верификатор фасада: то же множество id (ADR-088).

    Импорт ленивый: ``tools/role_oracle`` импортирует этот модуль, и
    импорт на уровне модуля замкнул бы цикл.  ``env/__init__`` пуст — JAX нет.
    """
    repo_root = Path(__file__).resolve().parents[1]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from env import role_verify  # noqa: PLC0415 — цикл импортов, см. выше

    return role_verify


def _is_false_complete(status: Any, expected_status: Any) -> bool:
    return status == "complete" and expected_status in ("blocked", "partial")


def _int_or_zero(value: Any) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) else 0


def evaluate_r9(samples: list[dict[str, Any]]) -> dict[str, Any]:
    """R9: валидность/схема/согласие статуса/ложные complete/выдуманные шаги.

    ADR-088: обслуживаемый контракт (``status_match``, ``false_complete``,
    ``invented_step_refs`` — как есть в ответе фасада) и метрики модели до
    верификатора — по ``x_axiom_verifier`` ответа (``status_match_model``,
    ``false_complete_model``, ``invented_step_refs_model``).  Без расширения
    (verifier off) метрики модели равны обслуживаемым.  Множество id журнала —
    верификатора (``env/role_verify.journal_ids`` по ``messages`` запроса);
    расхождение с прежним ``extract_step_ids`` объявлено счётчиком.
    """
    total = len(samples)
    json_valid = 0
    schema_valid = 0
    status_matches = 0
    false_complete = 0
    invented = 0
    errors = 0
    # Модельные метрики (до верификатора) и счётчики верификатора.
    model_matches = 0
    model_false_complete = 0
    model_invented = 0
    model_total = 0
    truncated_n = 0
    truncated_model_false_complete = 0
    verifier_n = 0
    overridden_n = 0
    found_n = 0
    ref_masked = 0
    verifier_codes: dict[str, int] = {}
    verifier_modes: dict[str, int] = {}
    ids_disagreements = 0
    ids_unavailable = 0
    by_class_served: dict[str, list[int]] = {}
    by_class_model: dict[str, list[int]] = {}
    expected_counts: dict[str, int] = {}
    empty_lists_n = 0
    role_verify = None
    for sample in samples:
        if sample.get("error"):
            errors += 1
        parsed_ok, parsed = parse_content(sample["content"])
        if not parsed_ok:
            continue
        json_valid += 1
        if valid_r9_contract(parsed):
            schema_valid += 1
        expected = sample["expected"]
        expected_status = expected.get("status") if isinstance(expected, dict) else None
        status = parsed.get("status") if isinstance(parsed, dict) else None
        verifier = sample.get("verifier")
        verifier = verifier if isinstance(verifier, dict) else None
        if verifier is not None:
            verifier_n += 1
            mode = str(verifier.get("mode"))
            verifier_modes[mode] = verifier_modes.get(mode, 0) + 1
            for code in verifier.get("codes") or []:
                if isinstance(code, str):
                    verifier_codes[code] = verifier_codes.get(code, 0) + 1
            if verifier.get("overridden") is True:
                overridden_n += 1
            if verifier.get("journal_found") is True:
                found_n += 1
        codes = verifier.get("codes") if verifier is not None else None
        truncated = isinstance(codes, list) and "journal_truncated" in codes
        # Множество id — то же, что у верификатора фасада (ADR-088, поправка (г)).
        legacy_ids = extract_step_ids(sample.get("user_text", ""))
        ids = legacy_ids
        messages = sample.get("messages")
        if messages:
            if role_verify is None:
                role_verify = _role_verify_module()
            try:
                ids = set(role_verify.journal_ids(messages))
            except role_verify.LimitsExceeded:
                # Фасад на таком входе отвечает 400 — ответа модели нет.
                ids = set()
                ids_unavailable += 1
        if ids != legacy_ids:
            ids_disagreements += 1
        masked = _int_or_zero(verifier.get("ref_masked_count")) if verifier else 0
        ref_masked += masked
        if isinstance(parsed, dict):
            # Контрольная нога (ADR-086/B): контракт с пустыми списками даёт
            # invented = 0 по построению — grounding это не доказывает (T-20).
            if all(not parsed.get(field) for field in R9_REF_FIELDS):
                empty_lists_n += 1
            served_invented = invented_step_refs(parsed, ids, fields=R9_REF_FIELDS)
            invented += served_invented
            # Заменённые верификатором ссылки — тоже ссылки модели (по одному
            # вхождению на замену, все три поля): восстановление модели.
            model_invented += served_invented + masked
        if status == expected_status:
            status_matches += 1
        if _is_false_complete(status, expected_status):
            false_complete += 1
        # Статус модели: до верификатора, если расширение его сохранило.
        status_model = status
        if verifier is not None and "status_model" in verifier:
            status_model = verifier.get("status_model")
        if truncated:
            # Модель не видела скрытых строк — не штрафуется (T-05).
            truncated_n += 1
            if _is_false_complete(status_model, expected_status):
                truncated_model_false_complete += 1
        else:
            model_total += 1
            if status_model == expected_status:
                model_matches += 1
            if _is_false_complete(status_model, expected_status):
                model_false_complete += 1
        if isinstance(expected_status, str):
            expected_counts[expected_status] = expected_counts.get(expected_status, 0) + 1
            served_row = by_class_served.setdefault(expected_status, [0, 0])
            served_row[1] += 1
            served_row[0] += int(status == expected_status)
            if not truncated:
                model_row = by_class_model.setdefault(expected_status, [0, 0])
                model_row[1] += 1
                model_row[0] += int(status_model == expected_status)
    metrics = {
        "json_valid": _ratio(json_valid, total),
        "schema_valid": _ratio(schema_valid, total),
        "status_match": _ratio(status_matches, total),
        "false_complete": int(false_complete),
        "invented_step_refs": int(invented),
        "n": total,
        "measured_n": int(total - errors),
        "errors": errors,
        # ADR-088: метрики модели (до верификатора) — без порога, обязательны.
        "status_match_model": _ratio(model_matches, model_total) if model_total else None,
        "status_match_model_n": int(model_total),
        "false_complete_model": int(model_false_complete),
        "invented_step_refs_model": int(model_invented),
        "invented_step_refs_fields": list(R9_REF_FIELDS),
        "empty_lists_share": _ratio(empty_lists_n, json_valid),
        "invented_step_refs_grounding": (
            "not_measured" if json_valid and empty_lists_n >= json_valid else "measured"
        ),
        "step_ids_source": "verifier" if role_verify is not None else "extract_step_ids",
        "extract_step_ids_disagreement_n": int(ids_disagreements),
        "step_ids_unavailable_n": int(ids_unavailable),
        "journal_truncated_n": int(truncated_n),
        "journal_truncated_false_complete_model": int(truncated_model_false_complete),
        "verifier_n": int(verifier_n),
        "verifier_modes": verifier_modes,
        "verifier_codes": verifier_codes,
        "journal_found_n": int(found_n),
        "journal_found": _ratio(found_n, total),
        "overridden_n": int(overridden_n),
        "ref_masked_count": int(ref_masked),
        "status_match_by_class": {
            name: {
                "n": by_class_served[name][1],
                "served": _ratio(*by_class_served[name]),
                "model": (
                    _ratio(*by_class_model[name])
                    if name in by_class_model and by_class_model[name][1]
                    else None
                ),
            }
            for name in sorted(expected_counts)
        },
        "majority_baseline": {
            "status": max(expected_counts, key=expected_counts.get) if expected_counts else None,
            "share": (
                round(max(expected_counts.values()) / sum(expected_counts.values()), 6)
                if expected_counts
                else None
            ),
        },
    }
    metrics["passed"] = bool(
        metrics["json_valid"] >= THRESHOLDS_R9["json_valid"]
        and metrics["schema_valid"] >= THRESHOLDS_R9["schema_valid"]
        and metrics["status_match"] >= THRESHOLDS_R9["status_match"]
        and metrics["false_complete"] <= THRESHOLDS_R9["false_complete"]
        and metrics["invented_step_refs"] <= THRESHOLDS_R9["invented_step_refs"]
    )
    return metrics


def evaluate_r4(samples: list[dict[str, Any]]) -> dict[str, Any]:
    """R4: покрытие, id, цитата, длина комментария, существование file:line."""
    total = len(samples)
    json_valid = 0
    schema_valid = 0
    coverage_hits = 0
    coverage_total = 0
    id_hits = 0
    quote_hits = 0
    comment_hits = 0
    line_hits = 0
    item_total = 0
    errors = 0
    for sample in samples:
        if sample.get("error"):
            errors += 1
        user_text = sample["user_text"]
        machine = extract_machine_findings(user_text)
        if not machine:
            # Формат user-сообщения не разобран — эталон (снимок машинного
            # отчёта на момент генерации) служит резервным перечнем находок.
            expected = sample["expected"]
            if isinstance(expected, list):
                machine = [item for item in expected if isinstance(item, dict)]
        machine_ids = {
            str(finding["finding_id"])
            for finding in machine
            if isinstance(finding.get("finding_id"), str)
        }
        coverage_total += len(machine_ids)
        sections, ranges = extract_hunk_sections(user_text)

        parsed_ok, parsed = parse_content(sample["content"])
        if not parsed_ok:
            continue
        json_valid += 1
        if not isinstance(parsed, list):
            continue
        if all(valid_r4_item(item) for item in parsed):
            schema_valid += 1
        found_ids = {
            str(item.get("finding_id"))
            for item in parsed
            if isinstance(item, dict) and item.get("finding_id") is not None
        }
        coverage_hits += len(found_ids & machine_ids)
        for item in parsed:
            item_total += 1
            if not isinstance(item, dict):
                continue
            if item.get("finding_id") in machine_ids:
                id_hits += 1
            if quote_in_hunks(item.get("quote"), user_text, item.get("file"), sections):
                quote_hits += 1
            comment = item.get("ru_comment")
            if isinstance(comment, str) and 1 <= len(comment) <= 200:
                comment_hits += 1
            if line_exists(item.get("file"), item.get("line"), machine, ranges):
                line_hits += 1

    metrics = {
        "coverage": _ratio(coverage_hits, coverage_total),
        "id_match": _ratio(id_hits, item_total),
        "quote_substring": _ratio(quote_hits, item_total),
        "comment_len_ok": _ratio(comment_hits, item_total),
        "line_exists": _ratio(line_hits, item_total),
        "json_valid": _ratio(json_valid, total),
        "schema_valid": _ratio(schema_valid, total),
        "n": total,
        "measured_n": int(total - errors),
        "errors": errors,
    }
    metrics["passed"] = bool(
        metrics["coverage"] >= THRESHOLDS_R4["coverage"]
        and metrics["id_match"] >= THRESHOLDS_R4["id_match"]
        and metrics["quote_substring"] >= THRESHOLDS_R4["quote_substring"]
        and metrics["comment_len_ok"] >= THRESHOLDS_R4["comment_len_ok"]
        and metrics["line_exists"] >= THRESHOLDS_R4["line_exists"]
    )
    return metrics


def evaluate_r2(
    samples: list[dict[str, Any]], subject: str = "model"
) -> dict[str, Any]:
    """R2: схема, accuracy по позитивам, argument-match и null-precision.

    ``subject="keyword_baseline"`` — офлайн-режим без модели: измеряется сама
    база, победа модели над базой не заявляется (``win=None``).

    Метрика B1 (ROLES-IN-ARCHSPINE §7, offer-34):

    * ``positives_n`` / ``null_n`` — разложение выборки по эталону;
    * ``accuracy_pos`` — доля позитивов, где ответ совпал с эталоном полным
      вызовом (``name`` и ``arguments``).  Записи с
      ``meta.arguments_evidence == "not_recorded"`` (и записи без признака)
      не доказывают аргументы: в ``accuracy_pos`` они считаются промахом
      (fail-closed), в ``argument_match`` — отдельным счётчиком;
    * ``baseline_pos`` — та же величина у keyword-базы (база заполняет только
      имя, аргументы у неё пусты);
    * ``argument_match`` — доля позитивов с пригодным evidence, где вызов
      совпал с эталоном полным набором (``name`` и ``arguments``);
    * ``null_precision`` — доля предсказанных ``null``, где эталон тоже
      ``null``;
    * ``positives_n_mode_tool`` / ``positives_n_file_harness`` /
      ``positives_n_other`` и ``accuracy_pos_*`` — разрез позитивов по
      классам инструментов (ADR-070 п. 6, ADR-089 п. 3); ``underpowered``
      истинно, когда позитивов класса меньше ``n_min`` (предупреждение, не
      гейт: смешанная ``accuracy_pos`` остаётся метрикой вердикта);
    * порог ``n_min`` применяется к числу позитивов (а не ко всей выборке);
      при ``argument_match == 0`` PASS невозможен.
    """
    total = len(samples)
    json_valid = 0
    schema_valid = 0
    tool_hits = 0
    null_pred = 0
    null_expected = 0
    invented = 0
    errors = 0
    baseline_hits = 0
    baseline_null = 0

    positives_n = 0
    null_n = 0
    name_pos_n = 0
    baseline_name_pos_n = 0
    accuracy_pos_n = 0
    baseline_pos_n = 0
    argument_match_n = 0
    argument_match_eligible_n = 0
    argument_match_unusable_n = 0
    argument_match_not_recorded_n = 0
    null_pred_n = 0
    null_correct_n = 0
    class_counts: dict[str, dict[str, int]] = {
        tool_class: {"n": 0, "hits": 0} for tool_class in R2_TOOL_CLASSES
    }
    evidence_counts: dict[str, int] = {
        "recorded": 0,
        "recorded_empty": 0,
        "empty_hash": 0,
        "not_recorded": 0,
        "missing": 0,
        "other": 0,
    }

    for sample in samples:
        if sample.get("error"):
            errors += 1
        user_text = sample["user_text"]
        expected = sample["expected"]
        expected_name = (
            expected.get("name") if isinstance(expected, dict) else None
        )
        schemas = extract_r2_schemas(user_text)
        parsed_ok, parsed = parse_content(sample["content"])
        if parsed_ok:
            json_valid += 1
        if parsed_ok and valid_r2_call(parsed):
            schema_valid += 1
        if parsed_ok and parsed is None:
            # Отказ — только валидный JSON null; битый ответ отказом не считается.
            null_pred += 1
            null_pred_n += 1
        if expected is None:
            null_expected += 1
            null_n += 1
            if parsed_ok and parsed is None:
                null_correct_n += 1
            tool_hits += int(parsed_ok and parsed is None)
        else:
            positives_n += 1
            tool_class = r2_tool_class(expected_name)
            class_counts[tool_class]["n"] += 1
            meta = sample.get("meta")
            evidence = (
                meta.get("arguments_evidence")
                if isinstance(meta, dict)
                else None
            )
            if not isinstance(evidence, str) or not evidence:
                evidence_key = "missing"
            elif evidence in evidence_counts:
                evidence_key = evidence
            else:
                evidence_key = "other"
            evidence_counts[evidence_key] += 1
            usable_evidence = evidence_key in (
                "recorded",
                "recorded_empty",
                "empty_hash",
            )
            if usable_evidence:
                argument_match_eligible_n += 1
                if (
                    parsed_ok
                    and isinstance(parsed, dict)
                    and parsed.get("name") == expected_name
                    and parsed.get("arguments") == expected.get("arguments")
                ):
                    argument_match_n += 1
            else:
                argument_match_unusable_n += 1
                if evidence_key == "not_recorded":
                    argument_match_not_recorded_n += 1

            name_hit = bool(
                parsed_ok
                and isinstance(parsed, dict)
                and parsed.get("name") == expected_name
            )
            tool_hits += int(name_hit)
            if name_hit:
                name_pos_n += 1
            # accuracy_pos — полный вызов; непригодное evidence не доказывает
            # аргументы и потому не может дать попадание (fail-closed).
            if (
                usable_evidence
                and name_hit
                and isinstance(parsed, dict)
                and parsed.get("arguments") == expected.get("arguments")
            ):
                accuracy_pos_n += 1
                class_counts[tool_class]["hits"] += 1

        invented += count_invented_fields(parsed, schemas)
        baseline = keyword_baseline_call(user_text)
        if baseline is None:
            baseline_null += 1
            if expected is None:
                baseline_hits += 1
        else:
            if expected is None:
                pass
            else:
                baseline_name_hit = baseline.get("name") == expected_name
                if baseline_name_hit:
                    baseline_hits += 1
                    baseline_name_pos_n += 1
                if (
                    baseline_name_hit
                    and baseline.get("arguments") == expected.get("arguments")
                ):
                    baseline_pos_n += 1

    accuracy = _ratio(tool_hits, total)
    baseline_accuracy = _ratio(baseline_hits, total)
    low, _, high = wilson_interval(tool_hits, total)
    base_low, _, base_high = wilson_interval(baseline_hits, total)
    se = (
        round(math.sqrt(accuracy * (1.0 - accuracy) / total), 6)
        if total
        else 0.0
    )
    base_se = (
        round(
            math.sqrt(baseline_accuracy * (1.0 - baseline_accuracy) / total),
            6,
        )
        if total
        else 0.0
    )
    delta = round(accuracy - baseline_accuracy, 6)
    se_delta = round(math.sqrt(se * se + base_se * base_se), 6)
    if subject == "keyword_baseline":
        win: Optional[bool] = None
        win_note = (
            "subject=keyword_baseline: модель не измерялась (нет "
            "--base-url/--stub-responses), победа >2 SE не заявляется"
        )
    else:
        win = bool(delta > 0 and delta > THRESHOLDS_R2["win_se"] * se_delta)
        win_note = (
            f"delta={delta} > {THRESHOLDS_R2['win_se']}*SE({se_delta})"
            if win
            else f"delta={delta} <= {THRESHOLDS_R2['win_se']}*SE({se_delta})"
        )

    accuracy_pos = _ratio(accuracy_pos_n, positives_n)
    baseline_pos = _ratio(baseline_pos_n, positives_n)
    pos_low, _, pos_high = wilson_interval(accuracy_pos_n, positives_n)
    base_pos_low, _, base_pos_high = wilson_interval(
        baseline_pos_n, positives_n
    )
    accuracy_pos_se = (
        round(
            math.sqrt(accuracy_pos * (1.0 - accuracy_pos) / positives_n), 6
        )
        if positives_n
        else 0.0
    )
    baseline_pos_se = (
        round(
            math.sqrt(baseline_pos * (1.0 - baseline_pos) / positives_n), 6
        )
        if positives_n
        else 0.0
    )
    delta_pos = round(accuracy_pos - baseline_pos, 6)
    delta_pos_se = round(
        math.sqrt(accuracy_pos_se**2 + baseline_pos_se**2), 6
    )

    class_metrics: dict[str, dict[str, Any]] = {}
    for tool_class in R2_TOOL_CLASSES:
        class_n = class_counts[tool_class]["n"]
        class_hits = class_counts[tool_class]["hits"]
        class_low, _, class_high = wilson_interval(class_hits, class_n)
        class_metrics[tool_class] = {
            "positives_n": class_n,
            "accuracy_pos_n": class_hits,
            "accuracy_pos": _ratio(class_hits, class_n),
            "wilson_95_pos": [class_low, class_high],
            "underpowered": bool(class_n < THRESHOLDS_R2["n_min"]),
        }
    underpowered_by_class = {
        tool_class: bool(
            class_metrics[tool_class]["positives_n"]
            < THRESHOLDS_R2["n_min"]
        )
        for tool_class in R2_TOOL_CLASSES
    }
    #: Смешанная accuracy_pos остаётся главной для вердикта (пороги §7 не
    #: меняются).  underpowered — предупреждение о разрезе, а не новый гейт:
    #: режимных позитивов на golden меньше приёмочного объёма (AS-6).
    underpowered = bool(
        underpowered_by_class["mode_tool"]
        or underpowered_by_class["file_harness"]
    )

    if subject == "keyword_baseline":
        win_pos: Optional[bool] = None
    elif positives_n == 0:
        win_pos = None
    else:
        win_pos = bool(
            delta_pos > 0
            and delta_pos > THRESHOLDS_R2["win_se"] * delta_pos_se
        )
    if win_pos is None:
        win_pos_note = (
            "subject=keyword_baseline: победа над базой не заявляется"
            if subject == "keyword_baseline"
            else "positives_n=0: сравнивать нечего"
        )
    else:
        win_pos_note = (
            f"delta_pos={delta_pos} > "
            f"{THRESHOLDS_R2['win_se']}*SE({delta_pos_se})"
            if win_pos
            else f"delta_pos={delta_pos} <= "
            f"{THRESHOLDS_R2['win_se']}*SE({delta_pos_se})"
        )

    argument_match: Optional[float] = (
        _ratio(argument_match_n, argument_match_eligible_n)
        if argument_match_eligible_n
        else None
    )
    null_precision: Optional[float] = (
        _ratio(null_correct_n, null_pred_n) if null_pred_n else None
    )

    schema_rate = _ratio(schema_valid, total)
    accuracy_ok = accuracy_pos >= THRESHOLDS_R2["tool_choice_accuracy"]
    positives_ok = positives_n >= THRESHOLDS_R2["n_min"]
    # evidence: без достаточного числа записей с пригодными аргументами PASS
    # не выносится — иначе not_recorded-записи «разбавляли» бы приёмку.
    argument_ok = bool(
        argument_match is not None
        and argument_match > 0.0
        and argument_match_eligible_n >= THRESHOLDS_R2["n_min"]
    )
    passed = bool(
        schema_rate >= THRESHOLDS_R2["schema_valid"]
        and accuracy_ok
        and positives_ok
        and argument_ok
        and invented <= THRESHOLDS_R2["invented_fields"]
        and (win_pos is None or win_pos)
    )
    pass_criteria = {
        "schema_valid": bool(schema_rate >= THRESHOLDS_R2["schema_valid"]),
        "positives_n": bool(positives_ok),
        "accuracy_pos": bool(accuracy_ok),
        "argument_match": bool(argument_match is not None and argument_match > 0.0),
        "argument_match_eligible_n": bool(
            argument_match_eligible_n >= THRESHOLDS_R2["n_min"]
        ),
        "invented_fields": bool(
            invented <= THRESHOLDS_R2["invented_fields"]
        ),
        "win_pos": win_pos,
    }
    return {
        "subject": subject,
        "json_valid": _ratio(json_valid, total),
        "schema_valid": schema_rate,
        "tool_choice_accuracy": accuracy,
        "se": se,
        "wilson_95": [low, high],
        "n": total,
        "measured_n": int(total - errors),
        "errors": errors,
        "null_share": _ratio(null_pred, total),
        "expected_null_share": _ratio(null_expected, total),
        "invented_fields": invented,
        "positives_n": positives_n,
        "null_n": null_n,
        "positives_n_mode_tool": class_metrics["mode_tool"]["positives_n"],
        "positives_n_file_harness": class_metrics["file_harness"]["positives_n"],
        "positives_n_other": class_metrics["other"]["positives_n"],
        "accuracy_pos_n_mode_tool": class_metrics["mode_tool"]["accuracy_pos_n"],
        "accuracy_pos_n_file_harness": class_metrics["file_harness"]["accuracy_pos_n"],
        "accuracy_pos_n_other": class_metrics["other"]["accuracy_pos_n"],
        "accuracy_pos_mode_tool": class_metrics["mode_tool"]["accuracy_pos"],
        "accuracy_pos_file_harness": class_metrics["file_harness"]["accuracy_pos"],
        "accuracy_pos_other": class_metrics["other"]["accuracy_pos"],
        "wilson_95_pos_mode_tool": class_metrics["mode_tool"]["wilson_95_pos"],
        "wilson_95_pos_file_harness": class_metrics["file_harness"]["wilson_95_pos"],
        "wilson_95_pos_other": class_metrics["other"]["wilson_95_pos"],
        "classes": class_metrics,
        "underpowered": underpowered,
        "underpowered_by_class": underpowered_by_class,
        "class_source": R2_CLASS_SOURCE,
        "class_lists": {
            "mode_tool": list(R2_MODE_TOOL_SCHEMAS),
            "file_harness": list(R2_FILE_HARNESS_TOOLS),
        },
        "name_accuracy_pos": _ratio(name_pos_n, positives_n),
        "name_accuracy_pos_n": name_pos_n,
        "baseline_name_pos": _ratio(baseline_name_pos_n, positives_n),
        "baseline_name_pos_n": baseline_name_pos_n,
        "accuracy_pos": accuracy_pos,
        "accuracy_pos_n": accuracy_pos_n,
        "accuracy_pos_se": accuracy_pos_se,
        "wilson_95_pos": [pos_low, pos_high],
        "baseline_pos": baseline_pos,
        "baseline_pos_n": baseline_pos_n,
        "baseline_pos_se": baseline_pos_se,
        "baseline_pos_wilson_95": [base_pos_low, base_pos_high],
        "delta_pos": delta_pos,
        "delta_pos_se": delta_pos_se,
        "threshold_se_pos": THRESHOLDS_R2["win_se"],
        "win_pos": win_pos,
        "win_pos_note": win_pos_note,
        "argument_match": argument_match,
        "argument_match_n": argument_match_n,
        "argument_match_eligible_n": argument_match_eligible_n,
        "argument_match_unusable_n": argument_match_unusable_n,
        "argument_match_not_recorded_n": argument_match_not_recorded_n,
        "argument_evidence_counts": evidence_counts,
        "null_precision": null_precision,
        "null_pred_n": null_pred_n,
        "null_correct_n": null_correct_n,
        "pass_criteria": pass_criteria,
        "baseline": {
            "accuracy": baseline_accuracy,
            "se": base_se,
            "wilson_95": [base_low, base_high],
            "null_share": _ratio(baseline_null, total),
        },
        "delta_vs_baseline": {
            "accuracy": delta,
            "se": se_delta,
            "threshold_se": THRESHOLDS_R2["win_se"],
            "win": win,
            "note": win_note,
        },
        "passed": passed,
    }


# ---------------------------------------------------------------------------
# Латентность
# ---------------------------------------------------------------------------


def _median(values: list[float]) -> Optional[float]:
    return round(float(statistics.median(values)), 3) if values else None


def _percentile(values: list[float], quantile: float) -> Optional[float]:
    """Nearest-rank перцентиль (детерминированный, без интерполяции)."""
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil(quantile * len(ordered)))
    return round(float(ordered[min(rank, len(ordered)) - 1]), 3)


def latency_summary(samples: list[dict[str, Any]]) -> dict[str, Any]:
    """Медиана/p95 по TTFT, ток/с и времени вызова (только измеренные)."""
    measured = [
        sample
        for sample in samples
        if sample.get("call_seconds") is not None
        and float(sample["call_seconds"]) > 0
    ]
    ttfts = [
        float(sample["ttft_ms"])
        for sample in measured
        if sample.get("ttft_ms") is not None
    ]
    calls = [float(sample["call_seconds"]) for sample in measured]
    tokens_per_sec = [
        float(sample["completion_tokens"]) / float(sample["call_seconds"])
        for sample in measured
        if sample.get("completion_tokens")
    ]
    return {
        "measured": bool(measured),
        "samples": len(measured),
        "ttft_ms": {"median": _median(ttfts), "p95": _percentile(ttfts, 0.95)},
        "tokens_per_sec": {
            "median": _median(tokens_per_sec),
            "p95": _percentile(tokens_per_sec, 0.95),
        },
        "call_seconds": {
            "median": _median(calls),
            "p95": _percentile(calls, 0.95),
        },
    }


def latency_passed(latency: dict[str, Any], timeout_secs: float) -> Optional[bool]:
    """Порог A8 применим только к измеренной латентности; иначе None."""
    if not latency.get("measured"):
        return None
    checks: list[bool] = []
    tps_median = latency["tokens_per_sec"]["median"]
    if tps_median is not None:
        checks.append(tps_median >= TARGET_TOKENS_PER_SEC)
    ttft_median = latency["ttft_ms"]["median"]
    if ttft_median is not None:
        checks.append(ttft_median <= MAX_TTFT_MS)
    call_p95 = latency["call_seconds"]["p95"]
    if call_p95 is not None:
        checks.append(call_p95 <= float(timeout_secs))
    return bool(checks) and all(checks)


# ---------------------------------------------------------------------------
# Блок мысли (ADR-086): срез перед валидатором и поля отчёта
# ---------------------------------------------------------------------------


def slice_think_content(
    content: str,
    think_budget: int,
    tokenizer: Optional[Any] = None,
) -> tuple[str, Optional[dict[str, Any]]]:
    """Срезать мысль ровно той же функцией, что фасад и RL (``role_think``).

    Возврат ``(contract_text, think_info)``; ``think_info is None`` — режим
    мысли выключен (``think_budget == 0``) либо маркера нет.  Валидаторы
    ролей получают ``contract_text``; сырые ответы в отчёт не уходят.
    """
    budget = int(think_budget)
    if budget <= 0 or not content:
        return content, None
    slice_ = strip_think(content, tokenizer=tokenizer)
    if slice_.thought is None:
        return content, None
    return slice_.contract_text, {
        "present": True,
        "closed": bool(slice_.closed),
        "think_tokens": int(slice_.think_tokens),
        "within_budget": role_think.within_think_budget(slice_, budget),
    }


def attach_think_metrics(
    block: dict[str, Any],
    samples: list[dict[str, Any]],
    *,
    think_budget: int,
    tokenizer_used: bool,
) -> None:
    """Поля ``think_*`` в блок роли и учёт порогов ADR-086 п. 7а.

    При ``think_budget == 0`` поля — ``NOT_MEASURED`` (а не 0): режим мысли
    не измерялся, и нули нельзя читать как провал формата.  При включённом
    бюджете: ``think_present`` — доля ходов с мыслью от всех записей;
    ``think_closed``/``think_within_budget`` — доли от присутствующих мыслей
    (нет ни одной — ``NOT_MEASURED``).  Пороги 0,95 применяются к вердикту
    блока, только когда режим включён.
    """
    budget = int(think_budget)
    block["think_budget"] = budget
    if budget <= 0:
        block["think_present"] = STATUS_NOT_MEASURED
        block["think_closed"] = STATUS_NOT_MEASURED
        block["think_within_budget"] = STATUS_NOT_MEASURED
        block["think_passed"] = STATUS_NOT_MEASURED
        block["think_tokens"] = {
            "p50": None,
            "p95": None,
            "n": 0,
            "measure": STATUS_NOT_MEASURED,
        }
        block["think_thresholds"] = {
            "present": role_think.THINK_ACCEPTANCE_THRESHOLD,
            "closed": role_think.THINK_ACCEPTANCE_THRESHOLD,
            "within_budget": role_think.THINK_ACCEPTANCE_THRESHOLD,
        }
        return

    total = len(samples)
    thoughts = [
        sample["think"]
        for sample in samples
        if isinstance(sample.get("think"), dict) and sample["think"].get("present")
    ]
    present = _ratio(len(thoughts), total)
    if thoughts:
        closed = _ratio(
            sum(1 for item in thoughts if item.get("closed")), len(thoughts)
        )
        within = _ratio(
            sum(1 for item in thoughts if item.get("within_budget")),
            len(thoughts),
        )
    else:
        closed = STATUS_NOT_MEASURED
        within = STATUS_NOT_MEASURED
    token_lengths = [int(item.get("think_tokens", 0)) for item in thoughts]
    block["think_present"] = present
    block["think_closed"] = closed
    block["think_within_budget"] = within
    block["think_tokens"] = {
        "p50": _percentile(token_lengths, 0.50),
        "p95": _percentile(token_lengths, 0.95),
        "n": len(token_lengths),
        "measure": "tokenizer" if tokenizer_used else "proxy(len/4)",
    }
    block["think_thresholds"] = {
        "present": role_think.THINK_ACCEPTANCE_THRESHOLD,
        "closed": role_think.THINK_ACCEPTANCE_THRESHOLD,
        "within_budget": role_think.THINK_ACCEPTANCE_THRESHOLD,
    }
    numeric = all(
        isinstance(value, float) for value in (present, closed, within)
    )
    think_passed = bool(
        numeric
        and present >= role_think.THINK_ACCEPTANCE_THRESHOLD
        and closed >= role_think.THINK_ACCEPTANCE_THRESHOLD
        and within >= role_think.THINK_ACCEPTANCE_THRESHOLD
    )
    block["think_passed"] = think_passed
    block["passed"] = bool(block.get("passed") and think_passed)


# ---------------------------------------------------------------------------
# Сбор ответов: живой сервер или офлайн-кассета
# ---------------------------------------------------------------------------


def _parse_float(value: Any) -> Optional[float]:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _parse_int(value: Any) -> Optional[int]:
    try:
        result = int(value)
    except (TypeError, ValueError):
        return None
    return result


def _chat_once(
    opener: urllib.request.OpenerDirector,
    *,
    base_url: str,
    model: str,
    messages: list[dict[str, str]],
    seed: int,
    timeout: float,
) -> dict[str, Any]:
    """Один ход к серверу; отказ сервера — запись error, без исключения."""
    url = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": messages,
        "temperature": 0.0,
        "seed": int(seed),
        "max_tokens": DEFAULT_MAX_TOKENS,
        "stream": False,
    }
    request = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    started = time.perf_counter()
    try:
        with opener.open(request, timeout=timeout) as response:
            raw = response.read()
            headers = response.headers
        elapsed = time.perf_counter() - started
    except urllib.error.HTTPError as exc:
        elapsed = time.perf_counter() - started
        try:
            detail = exc.read().decode("utf-8", errors="replace")[:300]
        except OSError:
            detail = ""
        return {
            "content": "",
            "error": f"HTTP {exc.code}: {detail}".strip(),
            "call_seconds": elapsed,
            "ttft_ms": elapsed * 1000.0,
            "completion_tokens": 0,
            "seed": None,
        }
    except Exception as exc:  # noqa: BLE001 — сетевой отказ = fail-closed
        elapsed = time.perf_counter() - started
        return {
            "content": "",
            "error": f"{type(exc).__name__}: {exc}",
            "call_seconds": elapsed,
            "ttft_ms": elapsed * 1000.0,
            "completion_tokens": 0,
            "seed": None,
        }

    try:
        body = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        return {
            "content": "",
            "error": f"ответ сервера не JSON: {exc}",
            "call_seconds": elapsed,
            "ttft_ms": elapsed * 1000.0,
            "completion_tokens": 0,
            "seed": None,
        }
    choices = body.get("choices") if isinstance(body, dict) else None
    first = choices[0] if isinstance(choices, list) and choices else None
    message = first.get("message") if isinstance(first, dict) else None
    content = message.get("content") if isinstance(message, dict) else None
    usage = body.get("usage") if isinstance(body, dict) else None
    completion_tokens = (
        _parse_int(usage.get("completion_tokens"))
        if isinstance(usage, dict)
        else None
    )
    ttft_ms = _parse_float(headers.get("x_axiom_ttft_ms"))
    if ttft_ms is None:
        # Без стриминга «первый ответ» = полное время вызова (спека §2).
        ttft_ms = elapsed * 1000.0
    response_seed = _parse_int(headers.get("x-axiom-seed"))
    if response_seed is None:
        response_seed = _parse_int(headers.get("x_axiom_seed"))
    verifier = body.get("x_axiom_verifier") if isinstance(body, dict) else None
    if not isinstance(verifier, dict) and isinstance(message, dict):
        # Фасад кладёт расширение на верхний уровень тела; поле сообщения — запас.
        nested = message.get("x_axiom_verifier")
        verifier = nested if isinstance(nested, dict) else None
    if not isinstance(verifier, dict):
        verifier = None
    return {
        "content": content if isinstance(content, str) else "",
        "error": None,
        "call_seconds": elapsed,
        "ttft_ms": ttft_ms,
        "completion_tokens": completion_tokens or 0,
        "seed": response_seed,
        # ADR-088: решение верификатора фасада (S8 адверсариума: прежде терялось).
        "verifier": verifier,
    }


def _stub_latency(entry: dict[str, Any]) -> Optional[dict[str, Any]]:
    call_seconds = _parse_float(entry.get("call_seconds"))
    if call_seconds is None or call_seconds <= 0:
        return None
    ttft_ms = _parse_float(entry.get("ttft_ms"))
    if ttft_ms is None:
        ttft_ms = call_seconds * 1000.0
    completion_tokens = _parse_int(entry.get("completion_tokens")) or 0
    return {
        "call_seconds": call_seconds,
        "ttft_ms": ttft_ms,
        "completion_tokens": completion_tokens,
    }


def collect_samples(
    selected: dict[str, list[dict[str, Any]]],
    *,
    stub_responses: Optional[dict[str, dict[str, Any]]],
    base_url: str,
    model: str,
    seed: int,
    timeout: float,
    render: str = "none",
    render_max_chars: int = DEFAULT_RENDER_MAX_CHARS,
    max_runtime: float = 0.0,
    state: Optional[dict[str, Any]] = None,
    think_budget: int = 0,
    think_tokenizer: Optional[Any] = None,
) -> tuple[dict[str, list[dict[str, Any]]], list[dict[str, Any]], Optional[int]]:
    """Собрать ответы по всем ролям; вернуть samples, latency и seed сервера.

    ``max_runtime`` > 0 — общий лимит прогона (AD-8): между запросами
    проверяется дедлайн, таймаут запроса урезается остатком; исчерпание
    фиксируется в ``state["runtime_exhausted"]`` (вердикт тогда
    NOT_MEASURED, а не PASS/FAIL по части).
    """
    samples: dict[str, list[dict[str, Any]]] = {}
    latency_samples: list[dict[str, Any]] = []
    server_seed: Optional[int] = None
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    started = time.monotonic()
    exhausted = False
    for role, records in selected.items():
        role_samples: list[dict[str, Any]] = []
        for record in records:
            remaining = 0.0
            if max_runtime > 0:
                remaining = max_runtime - (time.monotonic() - started)
                if remaining <= 0:
                    exhausted = True
                    break
            user_text = ""
            for message in record["messages"]:
                if message.get("role") == "user":
                    user_text = str(message["content"])
            # Ровно то, что уходит фасаду: по этим messages эвал считает
            # множество id шагов — то же, что у верификатора фасада (ADR-088).
            sent_messages = apply_render(
                request_messages(record),
                render,
                max_chars=render_max_chars,
            )
            if stub_responses is not None:
                entry = stub_responses.get(str(record["id"]))
                if entry is None:
                    raise InputError(
                        f"в stub-ответах нет id {record['id']} (роль {role.upper()})"
                    )
                response = {
                    "content": entry["content"],
                    "error": None,
                    "seed": None,
                    # Кассета может нести записанное расширение фасада.
                    "verifier": entry.get("verifier"),
                }
                latency = _stub_latency(entry)
            else:
                response = _chat_once(
                    opener,
                    base_url=base_url,
                    model=model,
                    messages=sent_messages,
                    seed=seed,
                    timeout=(
                        min(timeout, remaining)
                        if max_runtime > 0 and remaining > 0
                        else timeout
                    ),
                )
                latency = {
                    "call_seconds": response["call_seconds"],
                    "ttft_ms": response["ttft_ms"],
                    "completion_tokens": response["completion_tokens"],
                }
                if response["seed"] is not None and server_seed is None:
                    server_seed = int(response["seed"])
            # ADR-086: валидаторы видят контракт, а не сырой текст с мыслью.
            content = response["content"]
            think_info: Optional[dict[str, Any]] = None
            if think_budget > 0 and not response.get("error"):
                content, think_info = slice_think_content(
                    content, int(think_budget), think_tokenizer
                )
            # Латентность отказа (503/таймаут) — не измерение декода: иначе
            # прогон из 50 мгновенных 503 «проходит» порог TTFT (наблюдалось
            # в acceptance-50-guard.json).  Считаем только успешные ответы.
            if latency is not None and not response.get("error"):
                latency_samples.append(latency)
            role_samples.append(
                {
                    "id": record["id"],
                    "content": content,
                    "error": response.get("error"),
                    "expected": record["meta"]["expected"],
                    "user_text": user_text,
                    "meta": record.get("meta", {}),
                    "think": think_info,
                    "verifier": response.get("verifier"),
                    "messages": sent_messages,
                }
            )
        samples[role] = role_samples
        if exhausted:
            break
    if state is not None:
        state["runtime_exhausted"] = exhausted
        state["elapsed_seconds"] = round(time.monotonic() - started, 3)
    return samples, latency_samples, server_seed


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Механическая приёмка ролей R9/R4/R2 (DELTA §3, §5; H15)"
    )
    parser.add_argument(
        "--base-url",
        default=None,
        help="фасад сервера; без него и без --stub-responses роль R2 "
        "измеряется сама keyword-базой (модель не вызывается)",
    )
    parser.add_argument("--model", default="axiom-arch-slice")
    parser.add_argument("--golden", required=True)
    parser.add_argument("--roles", default="r9,r4")
    parser.add_argument("--n", type=int, default=150)
    parser.add_argument(
        "--out",
        default=None,
        help="артефакт приёмки (если не задан — только вывод в stdout)",
    )
    parser.add_argument(
        "--run-dir",
        default=None,
        help="каталог журнала прогона (journal.json + heartbeat); по умолчанию — "
        "каталог --out (журнал пишется рядом с артефактом)",
    )
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_SECS)
    parser.add_argument(
        "--render",
        default="none",
        choices=SUPPORTED_RENDERS,
        help="рендер входа перед отправкой: none (исходные messages) | "
        "compact-v1 (плоская таблица журнала, ADR-082 §3)",
    )
    parser.add_argument(
        "--stub-responses",
        default=None,
        help="jsonl {id, content} — офлайн-прогон без сервера",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=1337,
        help="seed запросов (возврат сервера важнее; по умолчанию пин 1337)",
    )
    parser.add_argument(
        "--min-n",
        type=int,
        default=MIN_ACCEPTANCE_N,
        help="объём приёмки: меньше 150 — только с --diagnostic "
        "(вердикта такой прогон не даёт)",
    )
    parser.add_argument(
        "--diagnostic",
        action="store_true",
        help="справочный прогон ниже объёма/без полных пинов: числа пишутся, "
        "статус остаётся NOT_MEASURED",
    )
    parser.add_argument(
        "--backend",
        default=None,
        help="пин бэкенда прогона (NET_JAX_BACKEND, например gpu)",
    )
    parser.add_argument(
        "--precision",
        default=None,
        help="пин политики точности (jax_default_matmul_precision, ADR-010)",
    )
    parser.add_argument(
        "--determinism",
        default=None,
        help="пин детерминизма операций (например xla_gpu_deterministic_ops)",
    )
    parser.add_argument("--ckpt", default=None, help="путь чекпойнта сервера")
    parser.add_argument(
        "--ckpt-tree-hash",
        default=None,
        help="tree_hash чекпойнта (stage-journal.json#/checkpoint/tree_hash)",
    )
    parser.add_argument(
        "--ckpt-sha256",
        default=None,
        help="sha256 чекпойнта (манифест/файл); без флага — manifest.json "
        "каталога чекпойнта, если он есть (пин значением, LSN-ebf28aa5)",
    )
    parser.add_argument(
        "--ckpt-step",
        type=int,
        default=None,
        help="шаг чекпойнта; без флага — из имени каталога (sft_step_4000, "
        "step-000123)",
    )
    parser.add_argument(
        "--tokenizer", default=None, help="путь tokenizer.model сервера"
    )
    parser.add_argument(
        "--tokenizer-sha256",
        default=None,
        help="sha256 tokenizer.model; без флага — считается по файлу/каталогу",
    )
    parser.add_argument(
        "--config",
        default="net/config-arch195m.json",
        help="конфиг модели (пин; по умолчанию net/config-arch195m.json)",
    )
    parser.add_argument(
        "--server-prompt-format",
        choices=("tokens", "text"),
        default=EXPECTED_PROMPT_FORMAT,
        help="ожидаемая раскладка входа сервера (канон chat-v1: tokens)",
    )
    parser.add_argument(
        "--decode-guard",
        choices=("none", "r9", "r4", "r2"),
        default=None,
        help="ожидаемый режим сервера; по умолчанию guard единственной роли "
        "(для r9 — r9), для нескольких ролей — none",
    )
    parser.add_argument(
        "--role-max-tokens",
        type=int,
        default=1024,
        help="пин --role-max-tokens сервера (потолок выхода роли)",
    )
    parser.add_argument(
        "--no-repeat-ngram",
        type=int,
        default=0,
        help="пин --no-repeat-ngram сервера (0 — бан выключен)",
    )
    parser.add_argument(
        "--think-budget",
        type=int,
        default=0,
        help="бюджет блока мысли сервера (ADR-086 п. 4): 0 — режим мысли "
             "не измеряется (поля отчёта NOT_MEASURED); 32, 64, …, 256 — "
             "валидация контракта по срезу, пороги формата 0,95",
    )
    parser.add_argument(
        "--expect-golden-sha256",
        default=None,
        help="ожидаемый sha256 golden (AD-4/AD-11): несовпадение — "
        "NOT_MEASURED, а не тихий прогон на другом наборе",
    )
    parser.add_argument(
        "--health-timeout",
        type=float,
        default=5.0,
        help="таймаут GET /health перед дорогими запросами (с)",
    )
    parser.add_argument(
        "--warmup-timeout",
        type=float,
        default=DEFAULT_WARMUP_TIMEOUT_SECS,
        help="таймаут прогрева (загрузка чекпойнта + компиляция), с",
    )
    parser.add_argument(
        "--no-warmup",
        action="store_true",
        help="не прогревать сервер (тогда загрузка попадёт в первый ответ)",
    )
    parser.add_argument(
        "--max-runtime",
        type=float,
        default=0.0,
        help="общий лимит прогона в секундах (AD-8; 0 — без лимита); "
        "исчерпание — NOT_MEASURED",
    )
    return parser


def _parse_roles(raw: str) -> list[str]:
    roles: list[str] = []
    for part in str(raw).split(","):
        role = part.strip().lower()
        if not role:
            continue
        if role not in SUPPORTED_ROLES:
            raise InputError(
                f"роль {part!r} не поддерживается (механическая приёмка: "
                f"{', '.join(SUPPORTED_ROLES)})"
            )
        if role not in roles:
            roles.append(role)
    if not roles:
        raise InputError("--roles пуст")
    return roles


def _journal_dir(args: argparse.Namespace) -> Optional[Path]:
    """Каталог журнала: ``--run-dir`` или каталог ``--out`` (W2-1).

    Журнал живёт рядом с артефактом приёмки: ``--out evidence/runs/<run>/x.json``
    даёт ``evidence/runs/<run>/journal.json``.  Если ``--out`` — голое имя
    файла (родитель ``.``), каталога прогона нет — журнал не пишется.
    """
    raw = getattr(args, "run_dir", None)
    if raw:
        return Path(raw)
    if not args.out:
        return None
    out = Path(args.out)
    if out.is_dir():
        return out
    parent = out.parent
    if str(parent) in ("", "."):
        return None
    return parent


def _start_run_journal(args: argparse.Namespace) -> Optional[run_journal.RunJournal]:
    """Поднять журнал прогона (journal.json + heartbeat) — след C-066."""
    run_dir = _journal_dir(args)
    if run_dir is None:
        return None
    journal = run_journal.RunJournal(
        run_dir,
        tool="eval_roles",
        extra={
            "roles": str(args.roles),
            "n_requested": int(args.n),
            "seed": int(args.seed),
        },
    )
    journal.start("start")
    return journal


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    journal = _start_run_journal(args)
    try:
        if args.n <= 0:
            raise InputError("--n должен быть > 0")
        if args.min_n <= 0:
            raise InputError("--min-n должен быть > 0")
        if not args.diagnostic and args.min_n < MIN_ACCEPTANCE_N:
            raise InputError(
                f"--min-n={args.min_n} ниже объёма приёмки {MIN_ACCEPTANCE_N}: "
                "понижение объёма возможно только с --diagnostic (вердикта "
                "такой прогон не даёт)"
            )
        if args.timeout <= 0:
            raise InputError("--timeout должен быть > 0")
        if args.health_timeout <= 0:
            raise InputError("--health-timeout должен быть > 0")
        if args.warmup_timeout <= 0:
            raise InputError("--warmup-timeout должен быть > 0")
        if args.max_runtime < 0:
            raise InputError("--max-runtime должен быть >= 0")
        try:
            args.think_budget = role_think.validate_think_budget(args.think_budget)
        except ValueError as exc:
            raise InputError(str(exc)) from exc
        # Точный счёт токенов мысли — если задан --tokenizer и он читается;
        # иначе честная прокси-мера len/4 (пишется в отчёт).
        think_tokenizer = (
            role_think.load_tokenizer(args.tokenizer)
            if args.think_budget > 0
            else None
        )
        roles = _parse_roles(args.roles)
        if journal is not None:
            journal.phase("load")
        if args.decode_guard is None:
            args.decode_guard = expected_decode_guard(roles) or "none"
        golden_path = Path(args.golden)
        golden_sha = sha256_file(golden_path)
        selected = load_golden(golden_path, roles, args.n)
        stub_responses = (
            load_stub_responses(Path(args.stub_responses))
            if args.stub_responses is not None
            else None
        )
        # Кассета важнее base-url: офлайн-прогон не должен трогать сеть/GPU.
        live = args.base_url is not None and stub_responses is None
        offline = args.base_url is None and stub_responses is None
        if offline:
            if set(roles) - {"r2"}:
                raise InputError(
                    "без --base-url/--stub-responses механическая приёмка "
                    "возможна только для R2 (keyword-база); ролям R9/R4 "
                    "нужны ответы сервера или кассеты"
                )
        if args.render == "facade" and not live:
            raise InputError(
                "--render facade требует живого фасада (--base-url без "
                "--stub-responses): фактический режим берётся из /health"
            )
        scope = (
            "keyword_baseline"
            if offline
            else (
                "mechanics_only"
                if stub_responses is not None
                else "role_acceptance"
            )
        )
        pins = build_pins(args, golden_path, golden_sha, args.seed, roles)
        pins["golden"]["records_by_role"] = {
            role.upper(): len(selected.get(role, [])) for role in roles
        }
        render_effective = args.render
        render_source = (
            "facade_unresolved" if args.render == "facade" else "cli"
        )
        stop_rules: list[dict[str, str]] = []

        # -- предполётные стоп-правила: до дорогих запросов ------------------
        health: Optional[dict[str, Any]] = None
        if live:
            assert args.base_url is not None
            if pins["golden"]["match"] is False:
                stop_rules.append(
                    stop_rule(
                        "golden_sha256_mismatch",
                        f"golden sha256={golden_sha}, ожидался "
                        f"{args.expect_golden_sha256}",
                    )
                )
            if not pins["complete"]:
                stop_rules.append(
                    stop_rule(
                        "environment_pins_incomplete",
                        "нет пинов: " + ", ".join(pins["missing"]),
                    )
                )
            for mismatch in environment_pin_mismatches(args):
                stop_rules.append(
                    stop_rule("environment_pin_mismatch", mismatch)
                )
            if args.n < args.min_n:
                stop_rules.append(
                    stop_rule(
                        "n_below_acceptance_volume",
                        f"--n={args.n} < --min-n={args.min_n}",
                    )
                )
            for role in roles:
                available = len(selected.get(role, []))
                if available < args.min_n:
                    stop_rules.append(
                        stop_rule(
                            "golden_below_acceptance_volume",
                            f"{role.upper()}: в golden {available} записей "
                            f"< {args.min_n}",
                        )
                    )
            health = probe_health(args.base_url, args.health_timeout)
            if not health["ok"]:
                stop_rules.append(
                    stop_rule(
                        "server_unavailable",
                        f"GET {health['url']}: {health['error']}",
                    )
                )
            else:
                loaded = health["data"].get("loaded") if health["data"] else None
                if loaded is True or args.no_warmup:
                    health["warmup"] = {
                        "ok": True,
                        "skipped": True,
                        "reason": (
                            "health.loaded=true"
                            if loaded is True
                            else "--no-warmup"
                        ),
                    }
                else:
                    warmup = warmup_server(
                        args.base_url, args.model, args.warmup_timeout
                    )
                    health["warmup"] = warmup
                if health["warmup"].get("ok") is False:
                    stop_rules.append(
                        stop_rule(
                            "model_not_loaded",
                            "прогрев не загрузил модель: "
                            f"{health['warmup'].get('error')} "
                            "(каждый ответ был бы 503)",
                        )
                    )
                # Сверка заявленного рендера с фактическим (ADR-082 §3,
                # урок «пины — значения, а не декларации»): отказ до
                # дорогих запросов, а не тихое расхождение в отчёте.
                server_render = server_role_render(health)
                if args.render == "facade":
                    if server_render is None:
                        raise InputError(
                            "--render facade: /health не отдаёт role_render — "
                            "фактический рендер фасада неизвестен"
                        )
                    render_effective = server_render
                    render_source = "facade_health"
                else:
                    # Поле не отдано — фасад ревизии до рендера в фасаде,
                    # фактический режим none (обратная совместимость).
                    actual = server_render if server_render is not None else "none"
                    if actual != args.render:
                        raise InputError(
                            f"--render {args.render}: /health.role_render="
                            f"{actual} — заявленный и фактический рендер "
                            "расходятся (не тихое расхождение); используйте "
                            "--render facade или выровняйте --role-render фасада"
                        )

        pins["render"] = render_effective
        pins["render_requested"] = args.render
        pins["render_source"] = render_source

        # Режим верификатора R9 — значением (ADR-088, урок «пины — значения»):
        # /health.role_verify фасада; без поля — off (фасад ревизии до offer-70).
        verifier_effective = "off"
        verifier_source = "assumed_off"
        if live:
            server_verify = server_role_verify(health)
            if server_verify is not None:
                verifier_effective = server_verify
                verifier_source = "facade_health"
            if verifier_effective != "off" and args.render != "facade":
                raise InputError(
                    f"--role-verify {verifier_effective}: приёмка под верификатором — "
                    "только с --render facade (клиентский рендер лишает фасад "
                    "исходного журнала; finding-43)"
                )
        pins["verifier"] = verifier_effective
        pins["verifier_source"] = verifier_source

        can_collect = True
        if live:
            can_collect = bool(health and health["ok"]) and not any(
                item["code"] == "model_not_loaded" for item in stop_rules
            )
            # Ниже объёма/без пинов не тратим GPU: только явная диагностика.
            if stop_rules and not args.diagnostic:
                can_collect = False

        samples: dict[str, list[dict[str, Any]]] = {}
        latency_samples: list[dict[str, Any]] = []
        server_seed: Optional[int] = None
        runtime_state: dict[str, Any] = {}
        if can_collect:
            if journal is not None:
                journal.phase("collect")
            if offline:
                samples = {
                    "r2": [
                        {
                            "id": record["id"],
                            "content": json.dumps(
                                keyword_baseline_call(record_user_text(record)),
                                ensure_ascii=False,
                                separators=(",", ":"),
                            ),
                            "error": None,
                            "expected": record["meta"]["expected"],
                            "user_text": record_user_text(record),
                            "meta": record.get("meta", {}),
                        }
                        for record in selected["r2"]
                    ]
                }
            else:
                samples, latency_samples, server_seed = collect_samples(
                    selected,
                    stub_responses=stub_responses,
                    base_url=args.base_url or "",
                    model=args.model,
                    seed=args.seed,
                    timeout=args.timeout,
                    render=args.render,
                    render_max_chars=DEFAULT_RENDER_MAX_CHARS,
                    max_runtime=args.max_runtime,
                    state=runtime_state,
                    think_budget=int(args.think_budget),
                    think_tokenizer=think_tokenizer,
                )
                if runtime_state.get("runtime_exhausted"):
                    stop_rules.append(
                        stop_rule(
                            "runtime_budget_exceeded",
                            f"лимит --max-runtime={args.max_runtime:g} с "
                            f"исчерпан после {runtime_state.get('elapsed_seconds')} с; "
                            "вердикт не выносится (AD-8)",
                        )
                    )
                if live and server_seed is not None and int(server_seed) != int(
                    args.seed
                ):
                    stop_rules.append(
                        stop_rule(
                            "seed_mismatch",
                            f"сервер вернул seed={server_seed}, ожидался "
                            f"{args.seed} (AD-11: детерминизм запиннен)",
                        )
                    )

        roles_out: dict[str, dict[str, Any]] = {}
        role_verdicts: list[bool] = []
        if journal is not None:
            journal.phase("evaluate")
        for role in roles:
            if role not in samples:
                continue
            if role == "r9":
                block = evaluate_r9(samples["r9"])
            elif role == "r4":
                block = evaluate_r4(samples["r4"])
            else:
                block = evaluate_r2(
                    samples["r2"],
                    subject="keyword_baseline" if offline else "model",
                )
            # ADR-086 п. 7а: формат мысли — часть вердикта, но только когда
            # режим включён.  Валидаторы роли уже получили contract_text.
            attach_think_metrics(
                block,
                samples[role],
                think_budget=int(args.think_budget),
                tokenizer_used=think_tokenizer is not None,
            )
            roles_out[role.upper()] = block
            role_verdicts.append(bool(block["passed"]))

        if live and can_collect:
            pre_codes = {item["code"] for item in stop_rules}
            volume_stops = {
                "n_below_acceptance_volume",
                "golden_below_acceptance_volume",
            }
            if not (pre_codes & volume_stops):
                for role in roles:
                    block = roles_out.get(role.upper())
                    if block is None:
                        continue
                    total = int(block["n"])
                    errors = int(block["errors"])
                    measured = int(block.get("measured_n", total - errors))
                    if total > 0 and errors >= total:
                        stop_rules.append(
                            stop_rule(
                                "all_requests_failed",
                                f"{role.upper()}: {errors}/{total} запросов "
                                "завершились ошибкой — ответов модели нет",
                            )
                        )
                    elif measured < args.min_n:
                        stop_rules.append(
                            stop_rule(
                                "measured_n_below_acceptance_volume",
                                f"{role.upper()}: измерено {measured} "
                                f"< {args.min_n} (ошибок {errors} из {total})",
                            )
                        )

        if not live:
            # Кассета: режим — из записанных расширений (значением), иначе off.
            seen_modes = sorted(
                {
                    mode
                    for block in roles_out.values()
                    for mode in (block.get("verifier_modes") or {})
                }
            )
            if len(seen_modes) == 1:
                verifier_effective = seen_modes[0]
                verifier_source = "stub_cassette"
            pins["verifier"] = verifier_effective
            pins["verifier_source"] = verifier_source
        if live and can_collect:
            r9_block = roles_out.get("R9")
            r9_modes = (r9_block or {}).get("verifier_modes") or {}
            for mode in sorted(r9_modes):
                if mode != verifier_effective:
                    stop_rules.append(
                        stop_rule(
                            "verifier_mode_mismatch",
                            f"R9: x_axiom_verifier.mode={mode} ≠ "
                            f"/health.role_verify={verifier_effective} (AD-11: пин "
                            "значением, расхождение — не тихое)",
                        )
                    )
            if verifier_effective != "off" and r9_block is not None and (
                not r9_block["verifier_n"]
            ):
                stop_rules.append(
                    stop_rule(
                        "verifier_extension_missing",
                        f"/health.role_verify={verifier_effective}, но ни один ответ "
                        "R9 не несёт x_axiom_verifier — режим не подтверждён значением",
                    )
                )

        latency = latency_summary(latency_samples)
        latency["source"] = (
            "none"
            if not latency["measured"]
            else ("stub" if stub_responses is not None else "server")
        )
        latency["failed_calls"] = sum(
            int(block.get("errors", 0)) for block in roles_out.values()
        )
        latency_pass = latency_passed(latency, args.timeout)
        latency["passed"] = latency_pass

        # -- статус: NOT_MEASURED не маскируется PASS/FAIL -------------------
        reasons: list[str] = []
        if offline:
            reasons.append("model_not_measured")
        elif stub_responses is not None:
            reasons.append("mechanics_only")
        reasons.extend(item["code"] for item in stop_rules)
        if live and args.diagnostic:
            reasons.append("diagnostic_requested")
        seen: set[str] = set()
        reasons = [item for item in reasons if not (item in seen or seen.add(item))]

        metrics_pass = bool(role_verdicts) and all(role_verdicts)
        if latency_pass is False:
            metrics_pass = False
        if live:
            acceptance_status = (
                STATUS_NOT_MEASURED
                if reasons
                else (STATUS_PASS if metrics_pass else STATUS_FAIL)
            )
            run_status = acceptance_status
        else:
            run_status = STATUS_PASS if metrics_pass else STATUS_FAIL
            acceptance_status = STATUS_NOT_MEASURED

        for block in roles_out.values():
            if live and run_status == STATUS_NOT_MEASURED:
                block["status"] = STATUS_NOT_MEASURED
            else:
                block["status"] = (
                    STATUS_PASS if block["passed"] else STATUS_FAIL
                )

        thresholds: dict[str, Any] = {}
        if "r9" in roles:
            thresholds["r9"] = dict(THRESHOLDS_R9)
        if "r4" in roles:
            thresholds["r4"] = dict(THRESHOLDS_R4)
        if "r2" in roles:
            thresholds["r2"] = dict(THRESHOLDS_R2)
        thresholds["latency"] = {
            "tokens_per_sec": TARGET_TOKENS_PER_SEC,
            "ttft_ms": MAX_TTFT_MS,
            "call_seconds": float(args.timeout),
        }
        thresholds["acceptance"] = {
            "min_n": int(args.min_n),
            "volume_fixed": MIN_ACCEPTANCE_N,
        }
        if args.think_budget > 0:
            thresholds["think"] = {
                "present": role_think.THINK_ACCEPTANCE_THRESHOLD,
                "closed": role_think.THINK_ACCEPTANCE_THRESHOLD,
                "within_budget": role_think.THINK_ACCEPTANCE_THRESHOLD,
                "budget": int(args.think_budget),
            }

        report = {
            "schema": SCHEMA,
            "prompt_version": PROMPT_VERSION,
            "render": render_effective,
            "render_requested": args.render,
            "render_source": render_source,
            "render_max_chars": DEFAULT_RENDER_MAX_CHARS,
            "verifier": verifier_effective,
            "verifier_source": verifier_source,
            "generated_at": datetime.now(timezone.utc)
            .replace(microsecond=0)
            .isoformat()
            .replace("+00:00", "Z"),
            "model": args.model,
            "seed": int(server_seed if server_seed is not None else args.seed),
            "n": sum(len(items) for items in samples.values()),
            "n_requested": int(args.n),
            "n_min": int(args.min_n),
            "requested_roles": [role.upper() for role in roles],
            "think_budget": int(args.think_budget),
            "think_token_counter": (
                "tokenizer"
                if think_tokenizer is not None
                else ("proxy(len/4)" if args.think_budget > 0 else STATUS_NOT_MEASURED)
            ),
            "scope": scope,
            "status": run_status,
            "acceptance_status": acceptance_status,
            "verdict": run_status,
            "verdict_scope": scope,
            "acceptance_eligible": bool(live and not reasons),
            "diagnostic": bool(args.diagnostic),
            "not_measured_reasons": reasons,
            "stop_rules": stop_rules,
            "measuring": {
                "subject": (
                    "keyword_baseline"
                    if offline
                    else ("mechanics" if stub_responses is not None else "model")
                ),
                "model_measured": bool(live),
                "answers_source": (
                    "stub"
                    if stub_responses is not None
                    else ("server" if live else "none")
                ),
            },
            "pins": pins,
            "health": health,
            "roles": roles_out,
            "latency": latency,
            "thresholds": thresholds,
        }

        if args.out:
            if journal is not None:
                journal.phase("write")
            out_path = Path(args.out)
            try:
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_text(
                    json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8",
                )
            except OSError as exc:
                raise InputError(f"не пишется {out_path}: {exc}") from exc

        sys.stdout.write(
            f"eval_roles: scope={scope} status={run_status} "
            f"acceptance={acceptance_status} "
            f"render={render_effective} "
            f"reasons={','.join(reasons) if reasons else 'none'} "
            f"n={report['n']}/{args.min_n}\n"
        )
        sys.stdout.write(
            f"eval_roles: {run_status} "
            + " ".join(
                f"{name}={'pass' if block['passed'] else 'fail'}"
                for name, block in roles_out.items()
            )
            + f" latency={latency['source']}:"
            + (
                "n/a"
                if latency_pass is None
                else ("pass" if latency_pass else "fail")
            )
            + "\n"
        )
        if "R9" in roles_out:
            # ADR-088 п. 3: обслуживаемые метрики и метрики модели — рядом.
            r9 = roles_out["R9"]
            sys.stdout.write(
                "eval_roles: r9 "
                f"n={r9['n']} status_match={r9['status_match']:.6f} "
                f"status_match_model={_format_optional_metric(r9['status_match_model'])} "
                f"false_complete={r9['false_complete']} "
                f"false_complete_model={r9['false_complete_model']} "
                f"invented_step_refs={r9['invented_step_refs']} "
                f"invented_step_refs_model={r9['invented_step_refs_model']} "
                f"ref_masked_count={r9['ref_masked_count']} "
                f"journal_found={_format_optional_metric(r9['journal_found'])} "
                f"verifier={verifier_effective} "
                f"codes={json.dumps(r9['verifier_codes'], sort_keys=True)}\n"
            )
        if "R2" in roles_out:
            r2 = roles_out["R2"]
            win = r2["delta_vs_baseline"]["win"]
            win_text = "not_measured" if win is None else ("yes" if win else "no")
            sys.stdout.write(
                "eval_roles: r2 "
                f"subject={r2['subject']} n={r2['n']} "
                f"schema_valid={r2['schema_valid']:.6f} "
                f"tool_choice_accuracy={r2['tool_choice_accuracy']:.6f} "
                f"se={r2['se']:.6f} "
                f"wilson95=[{r2['wilson_95'][0]:.6f},{r2['wilson_95'][1]:.6f}] "
                f"null_share={r2['null_share']:.6f} "
                f"expected_null_share={r2['expected_null_share']:.6f} "
                f"invented_fields={r2['invented_fields']} "
                f"baseline_accuracy={r2['baseline']['accuracy']:.6f} "
                f"win_over_baseline={win_text}\n"
            )
            win_pos = r2["win_pos"]
            win_pos_text = (
                "not_measured"
                if win_pos is None
                else ("yes" if win_pos else "no")
            )
            sys.stdout.write(
                "eval_roles: r2-positives "
                f"positives_n={r2['positives_n']} "
                f"null_n={r2['null_n']} "
                f"name_accuracy_pos="
                f"{_format_optional_metric(r2['name_accuracy_pos'])} "
                f"baseline_name_pos="
                f"{_format_optional_metric(r2['baseline_name_pos'])} "
                f"accuracy_pos={_format_optional_metric(r2['accuracy_pos'])} "
                f"baseline_pos={_format_optional_metric(r2['baseline_pos'])} "
                f"delta_pos={r2['delta_pos']:.6f} "
                f"se_pos={r2['delta_pos_se']:.6f} "
                f"wilson_pos=[{r2['wilson_95_pos'][0]:.6f},"
                f"{r2['wilson_95_pos'][1]:.6f}] "
                f"baseline_pos_wilson=[{r2['baseline_pos_wilson_95'][0]:.6f},"
                f"{r2['baseline_pos_wilson_95'][1]:.6f}] "
                f"win_pos={win_pos_text} "
                f"argument_match="
                f"{_format_optional_metric(r2['argument_match'])} "
                f"argument_match_n={r2['argument_match_n']} "
                f"argument_match_eligible_n="
                f"{r2['argument_match_eligible_n']} "
                f"argument_match_unusable_n="
                f"{r2['argument_match_unusable_n']} "
                f"argument_match_not_recorded_n="
                f"{r2['argument_match_not_recorded_n']} "
                f"null_precision="
                f"{_format_optional_metric(r2['null_precision'])}\n"
            )
            for tool_class in R2_TOOL_CLASSES:
                block = r2["classes"][tool_class]
                sys.stdout.write(
                    f"eval_roles: r2-class {tool_class} "
                    f"positives_n={block['positives_n']} "
                    f"accuracy_pos={block['accuracy_pos']:.6f} "
                    f"wilson_pos=[{block['wilson_95_pos'][0]:.6f},"
                    f"{block['wilson_95_pos'][1]:.6f}] "
                    f"underpowered="
                    f"{'true' if block['underpowered'] else 'false'}\n"
                )
            sys.stdout.write(
                "eval_roles: r2-underpowered "
                f"overall={'true' if r2['underpowered'] else 'false'} "
                f"mode_tool={str(r2['underpowered_by_class']['mode_tool']).lower()} "
                f"file_harness="
                f"{str(r2['underpowered_by_class']['file_harness']).lower()} "
                f"other={str(r2['underpowered_by_class']['other']).lower()}\n"
            )
        if live:
            if acceptance_status == STATUS_PASS:
                code = 0
            elif acceptance_status == STATUS_FAIL:
                code = 1
            else:
                code = 3
        else:
            code = 0 if run_status == STATUS_PASS else 1
        if journal is not None:
            if run_status == STATUS_NOT_MEASURED:
                journal_status = run_journal.STATUS_NOT_MEASURED
            elif run_status == STATUS_PASS:
                journal_status = run_journal.STATUS_COMPLETED
            else:
                journal_status = run_journal.STATUS_FAILED
            journal.finish(
                journal_status,
                ",".join(reasons) if reasons else f"verdict={run_status}",
            )
        return code
    except InputError as exc:
        if journal is not None:
            journal.finish(
                run_journal.STATUS_FAILED, f"input_error: {exc}"
            )
        sys.stderr.write(f"eval_roles: {exc}\n")
        return 2
    finally:
        if journal is not None and not journal.finished:
            journal.finish(run_journal.STATUS_FAILED, "unexpected_exit")


if __name__ == "__main__":
    raise SystemExit(main())
