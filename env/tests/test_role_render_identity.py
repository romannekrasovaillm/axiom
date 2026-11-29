"""Идентичность рендера входа ролей: фасад ≡ клиент эвала (ADR-082 §3).

Находка 29.11 (finding-39): ``tools/role_render.py:4-6`` заявляет, что данные,
эвал и фасад вызывают одну функцию, но фасад рендер не применял — продуктовый
вызов ``/v1/chat/completions`` получал «сырой» журнал, и обученная на
``compact-v1`` модель теряла контракт (v2d: json_valid 0,48 вместо 0,973).

Здесь проверяется ровно то, что закрывает train/serve skew:

* ``--role-render compact-v1``: префикс фасада в раскладке chat-v1
  **токен-в-токен** равен префиксу, который строит клиент ``eval_roles``
  (``request_messages`` → ``apply_render(compact-v1)`` → ``prepare_messages``),
  на ≥ 20 golden-записях R9 (журналы разной длины, включая обрезку);
* ``--role-render none``: промпт **побайтово** прежний — литеральный пин
  ``<|system|>…\\n<|user|>…\\n<|assistant|>`` и равенство дефолту функций;
* ``/health`` всегда отдаёт ``role_render`` — по нему оператор приёмки
  сверяет фактический режим фасада (пин значением, а не декларацией).

Токенизатор теста — детерминированный посимвольный (1 символ = 1 токен):
идентичность рендера не зависит от словаря, а раскладка chat-v1 уже
проверяется ``test_role_prompt.py`` на реальном/фикстурном BPE.
"""

from __future__ import annotations

import json
import sys
import threading
import urllib.request
from pathlib import Path

import pytest

CASE_DIR = Path(__file__).resolve().parents[2]
TOOLS_DIR = CASE_DIR / "tools"
for _path in (str(CASE_DIR), str(TOOLS_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import eval_roles  # noqa: E402
import role_render  # noqa: E402
from env import pocket_server  # noqa: E402
from env.role_prompt import build_prompt_ids  # noqa: E402


class _CharTokenizer:
    """Посимвольный словарь: ``encode`` инъективен и детерминирован."""

    pad_id = 0
    bos_id = 1
    eos_id = 2
    vocab_size = 0x110000
    sha256 = "char-level-identity"

    def encode(self, text: str) -> list[int]:
        return [ord(char) for char in str(text)]

    def decode(self, ids: list[int]) -> str:
        return "".join(chr(int(token)) for token in ids)


TOKENIZER = _CharTokenizer()


class _RecordingGenerate:
    """Подмена ``net.infer.generate_fast``: запоминает prompt_ids."""

    def __init__(self) -> None:
        self.prompts: list[list[int]] = []

    def __call__(self, params, cfg, prompt_ids, new_tokens, temperature, seed, *, top_p=1.0, max_len=0):
        self.prompts.append([int(token) for token in prompt_ids])
        return [11, 12]


def _model(role_render: str = "none") -> pocket_server.PocketModel:
    """PocketModel с внедрённым словарём: без JAX/чекпойнта и загрузки."""
    model = pocket_server.PocketModel(
        seed=1337,
        max_len=1 << 20,
        stub=False,
        prompt_format="tokens",
        role_render=role_render,
    )
    model._loaded = True
    model._tokenizer = TOKENIZER
    model._generate_fast = _RecordingGenerate()
    return model


def _facade_prompt_ids(messages: list[dict], role_render: str) -> list[int]:
    """Id промпта фасада ровно тем путём, что у ``POST /v1/chat/completions``."""
    model = _model(role_render)
    model.generate(
        messages,
        None,
        temperature=0.0,
        top_p=1.0,
        max_tokens=1,
        seed=1337,
    )
    assert len(model._generate_fast.prompts) == 1
    return model._generate_fast.prompts[0]


def _client_prefix_ids(record: dict) -> list[int]:
    """Префикс клиента эвала: ``request_messages`` → клиентский render → chat-v1."""
    messages = eval_roles.request_messages(record)
    rendered = eval_roles.apply_render(messages, role_render.RENDER_ID)
    prepared = pocket_server.prepare_messages(rendered, None)
    return build_prompt_ids(TOKENIZER, prepared, eos_id=TOKENIZER.eos_id)


# ---------------------------------------------------------------------------
# ≥ 20 golden-записей R9: журналы разной длины, включая обрезку compact-v1
# ---------------------------------------------------------------------------

_STATUSES = ("executed", "skipped", "failed")
_EXIT_CODES = (0, None, 2)


def _r9_record(index: int) -> dict:
    """Golden-запись R9 в контракте ``axiom/role-sft-v1``.

    Длина журнала растёт с индексом: записи 0..5 короткие, 6..23 длинные —
    часть обязана упереться в ``max_chars=1200`` и получить строку обрезки,
    иначе тест не покрывает ветку «… (+N шагов не показано)».
    """
    steps_total = (index % 6) * 4 + 1 if index < 6 else 24 + (index - 6) * 3
    steps = [
        {
            "step": f"s{position:03d}",
            "status": _STATUSES[position % len(_STATUSES)],
            "exit_code": _EXIT_CODES[position % len(_EXIT_CODES)],
        }
        for position in range(steps_total)
    ]
    journal = json.dumps(steps, ensure_ascii=False, separators=(",", ":"))
    expected = {
        "status": "partial" if steps_total % 2 else "complete",
        "assumptions": [f"шаг step:{steps[0]['step']} учтён"],
        "open_questions": [],
        "conflicts_with_prior_decisions": [],
    }
    return {
        "id": f"r9-golden-{index:04d}",
        "role": "R9",
        "messages": [
            {
                "role": "system",
                "content": "Ты — роль R9 контура ArchSpine. Верни ровно JSON-объект.",
            },
            {
                "role": "user",
                "content": "Определи статус по журналу шагов.\n" + journal,
            },
            {
                "role": "assistant",
                "content": json.dumps(expected, ensure_ascii=False),
                "assistant_mask": 1,
            },
        ],
        "meta": {
            "source": "test-fixture",
            "oracle": "status_from_journal",
            "role_contract": "axiom/role-sft-v1",
            "split": "golden",
            "expected": expected,
        },
    }


GOLDEN_RECORDS = [_r9_record(index) for index in range(24)]


def test_fixture_is_contract_valid_and_has_at_least_20_golden_r9() -> None:
    assert len(GOLDEN_RECORDS) >= 20
    rendered_long = 0
    for index, record in enumerate(GOLDEN_RECORDS, start=1):
        eval_roles._validate_record(record, f"fixture:{index}")
        assert record["role"] == "R9" and record["meta"]["split"] == "golden"
        messages = eval_roles.request_messages(record)
        rendered = eval_roles.apply_render(messages, role_render.RENDER_ID)
        if role_render.is_truncated(rendered[-1]["content"]):
            rendered_long += 1
    # Негативный контроль покрытия: длинные журналы действительно обрезаны,
    # иначе ветка обрезки в identity-тесте не исполняется.
    assert rendered_long >= 1, "нет ни одной обрезанной записи — фикстура слабая"


# ---------------------------------------------------------------------------
# 1. compact-v1: фасад ≡ клиент эвала, токен-в-токен
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "record", GOLDEN_RECORDS, ids=[record["id"] for record in GOLDEN_RECORDS]
)
def test_facade_compact_matches_eval_client_prefix(record: dict) -> None:
    """24 golden R9: фасад с compact-v1 отдаёт те же id, что клиент эвала."""
    client_messages = eval_roles.request_messages(record)
    facade_ids = _facade_prompt_ids(client_messages, role_render.RENDER_ID)
    assert facade_ids == _client_prefix_ids(record)

    # Контрпример (practice-2): без рендера промпт обязан отличаться —
    # иначе тест не доказал бы, что фасад рендер вообще применил.
    rendered_user = role_render.render_compact(client_messages)[-1]["content"]
    if rendered_user != client_messages[-1]["content"]:
        assert _facade_prompt_ids(client_messages, "none") != facade_ids


def test_facade_compact_is_exactly_one_shared_renderer() -> None:
    """Рендер фасада — побайтово ``role_render.render_compact`` (одна функция)."""
    messages = eval_roles.request_messages(GOLDEN_RECORDS[-1])
    assert pocket_server.apply_role_render(
        messages, role_render.RENDER_ID
    ) == role_render.render_compact(messages)
    assert pocket_server.apply_role_render(messages, "none") == messages


def test_unknown_role_render_is_configuration_error() -> None:
    with pytest.raises(ValueError):
        pocket_server.apply_role_render([], "compact-v2")
    with pytest.raises(ValueError):
        pocket_server.PocketModel(
            seed=1, max_len=8, stub=True, role_render="compact-v2"
        )


# ---------------------------------------------------------------------------
# 2. none: побайтово прежний вывод (регресс)
# ---------------------------------------------------------------------------

_PLAIN_MESSAGES = [
    {"role": "system", "content": "Правила роли."},
    {"role": "user", "content": "Статус шага 1."},
]

_PLAIN_PROMPT = (
    "<|system|>Правила роли.\n"
    "<|user|>Статус шага 1.\n"
    "<|assistant|>"
)

_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_status",
            "parameters": {"type": "object", "properties": {}},
        },
    }
]

_TOOLS_PROMPT = (
    "<|system|>Правила роли.\n\n# tools[]\n"
    "[\n  {\n    \"function\": {\n      \"name\": \"get_status\",\n"
    "      \"parameters\": {\n        \"properties\": {},\n"
    "        \"type\": \"object\"\n      }\n    },\n"
    "    \"type\": \"function\"\n  }\n]\n"
    "Вызов инструмента — ровно один блок "
    "<tool_call>{\"name\": \"...\", \"args\": {...}}</tool_call>."
    "\n<|user|>Статус шага 1.\n<|assistant|>"
)


def test_none_prompt_is_byte_identical_to_previous_layout() -> None:
    """``none`` — литеральный пин прежней текстовой раскладки (до правки)."""
    assert pocket_server.build_prompt(_PLAIN_MESSAGES) == _PLAIN_PROMPT
    assert (
        pocket_server.build_prompt(_PLAIN_MESSAGES, None, role_render="none")
        == _PLAIN_PROMPT
    )
    assert pocket_server.build_prompt(_PLAIN_MESSAGES, _TOOLS) == _TOOLS_PROMPT
    assert pocket_server.prepare_messages(_PLAIN_MESSAGES) == [
        {"role": "system", "content": "Правила роли."},
        {"role": "user", "content": "Статус шага 1."},
    ]


def test_none_token_prefix_matches_previous_chat_v1_contract() -> None:
    """``tokens`` + ``none``: id — литеральный пин chat-v1 (BOS + EOS ходов)."""
    model = _model("none")
    model.generate(
        _PLAIN_MESSAGES,
        None,
        temperature=0.0,
        top_p=1.0,
        max_tokens=1,
        seed=1337,
    )
    expected = [TOKENIZER.bos_id]
    for message in _PLAIN_MESSAGES:
        expected.extend(TOKENIZER.encode(f"<|{message['role']}|>"))
        expected.extend(TOKENIZER.encode(message["content"]))
        expected.append(TOKENIZER.eos_id)
    expected.extend(TOKENIZER.encode("<|assistant|>"))
    assert model._generate_fast.prompts == [expected]
    # Раскладка не подменена текстовой (у текста разделитель — \n, не EOS).
    assert expected != TOKENIZER.encode(pocket_server.build_prompt(_PLAIN_MESSAGES))


# ---------------------------------------------------------------------------
# 3. /health отдаёт фактический role_render
# ---------------------------------------------------------------------------


def _health(role_render: str) -> dict:
    server = pocket_server.create_server(
        host="127.0.0.1", port=0, stub=True, role_render=role_render
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        host, port = server.server_address[0], server.server_address[1]
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(f"http://{host}:{port}/health", timeout=5) as response:
            return json.loads(response.read().decode("utf-8"))
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


@pytest.mark.parametrize("role_render", ["none", role_render.RENDER_ID])
def test_health_reports_role_render(role_render: str) -> None:
    health = _health(role_render)
    assert health["status"] == "ok"
    assert health["role_render"] == role_render
