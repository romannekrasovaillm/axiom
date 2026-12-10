"""Детерминированный синтетический корпус для walking skeleton (данные вне git, AD-7).

Генерация без сети и без внешних данных: корпус и decision-примеры создаются из seed.
Метки — одиночные ASCII-символы: в byte-level BPE это ровно один токен (AD-16).
"""
from __future__ import annotations

import gzip
import json
import random
from pathlib import Path
from typing import Any, Iterable

WORDS = (
    "архитектура инвариант решение политика модель скоринг калибровка отчёт "
    "маршрут документ счёт оператор проверка риск отказ эскалация аудит конверт "
    "система компонент обучение токенизатор чекпойнт артефакт манифест метрика "
    "запрос ответ состояние вопрос кандидат вероятность порог температура "
    "architecture invariant decision policy model scoring calibration report "
    "route document invoice operator review risk reject escalate audit envelope "
    "system component training tokenizer checkpoint artifact manifest metric "
    "request response state question candidate probability threshold temperature "
    "fast manual reject payment statement claim other approve block review "
    "service module contract schema version latency memory disk network local"
).split()

PSEUDO = "каридор мореплавание трансформация спецификация верификация интеграция".split()


def _sentence(rng: random.Random, *, min_words: int = 8, max_words: int = 24) -> str:
    n = rng.randint(min_words, max_words)
    words = []
    for _ in range(n):
        if rng.random() < 0.12:
            words.append("".join(rng.choice(PSEUDO) for _ in range(rng.randint(2, 4))))
        else:
            words.append(rng.choice(WORDS))
    text = " ".join(words)
    return text[0].upper() + text[1:] + "."


def generate_corpus(out_dir: str | Path, *, seed: int, n_docs: int = 240, shards: int = 2) -> list[Path]:
    """Создать JSONL-шарды синтетического корпуса (поле text, как в data/README.md §2)."""
    rng = random.Random(seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    docs = []
    for index in range(n_docs):
        paragraph = " ".join(_sentence(rng) for _ in range(rng.randint(3, 8)))
        docs.append({"text": f"[doc-{index:04d}] {paragraph}", "meta": {"source": "synthetic"}})
    paths: list[Path] = []
    per_shard = (len(docs) + shards - 1) // shards
    for shard_idx in range(shards):
        chunk = docs[shard_idx * per_shard : (shard_idx + 1) * per_shard]
        path = out / f"shard-{shard_idx:04d}.jsonl"
        with path.open("w", encoding="utf-8") as fh:
            for row in chunk:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        paths.append(path)
    return paths


FAMILY_TOPICS = [
    ("route", ["fast", "manual", "reject"], ["Быстрый маршрут", "Ручная проверка", "Отказ"]),
    ("intake", ["payment", "statement", "claim", "other"], ["Платёж", "Выписка", "Претензия", "Другое"]),
    ("review", ["approve", "block", "escalate"], ["Одобрить", "Заблокировать", "Эскалировать"]),
    ("classify", ["cat-a", "cat-b", "cat-c"], ["Категория A", "Категория B", "Категория C"]),
    ("risk", ["low", "medium", "high"], ["Низкий риск", "Средний риск", "Высокий риск"]),
    ("support", ["tier1", "tier2", "human"], ["Первая линия", "Вторая линия", "Человек"]),
]

LABELS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def global_label_map() -> dict[str, str]:
    """Единая карта option.id → односимвольная метка (глобальная для датасета)."""
    mapping: dict[str, str] = {}
    for _, option_ids, _ in FAMILY_TOPICS:
        for oid in option_ids:
            if oid not in mapping:
                mapping[oid] = LABELS[len(mapping)]
    return mapping


def _option(option_id: str, description: str, position: int) -> dict:
    _ = position
    return {"id": option_id, "label": global_label_map()[option_id], "description": description}


def generate_decision_examples(
    *,
    seed: int,
    n_families: int = 48,
    examples_per_family: int = 8,
    noul_share: float = 0.15,
) -> list[dict]:
    """Синтетические примеры choice/noul по семьям; сплиты назначит билдер по family_id."""
    rng = random.Random(seed)
    examples: list[dict] = []
    for fam_idx in range(n_families):
        topic, option_ids, descriptions = FAMILY_TOPICS[fam_idx % len(FAMILY_TOPICS)]
        family_id = f"fam-{topic}-{fam_idx:03d}"
        options = [_option(oid, desc, pos) for pos, (oid, desc) in enumerate(zip(option_ids, descriptions, strict=True))]
        label_map_tokens = {opt["id"]: opt["label"] for opt in options}
        for ex_idx in range(examples_per_family):
            is_noul = rng.random() < noul_share
            state = {
                "text": (
                    f"Обращение {family_id}/{ex_idx}: {_sentence(rng, min_words=10, max_words=20)} "
                    f"Сумма {rng.randint(10, 50000)} руб., канал {rng.choice(['web', 'mobile', 'branch'])}."
                ),
                "features": {
                    "amount": rng.randint(10, 50000),
                    "channel": rng.choice(["web", "mobile", "branch"]),
                    "has_diff": rng.random() < 0.5,
                },
            }
            question = {
                "type": "choice",
                "text": f"Как обработать обращение по теме {topic}?",
                "options": options,
            }
            if is_noul:
                answer = {"type": "noul", "label_id": None, "noul": True}
                provenance = {
                    "source": "synthetic",
                    "generator_model": "deterministic-synthetic-v1",
                    "generator_version": "1",
                    "annotator_agreement": 0.9,
                    "note": "out-of-catalog / none-of-the-listed",
                }
            else:
                label_id = rng.choice(option_ids)
                index = option_ids.index(label_id)
                primary = rng.uniform(0.55, 0.85)
                rest = (1.0 - primary) / max(1, len(option_ids) - 1)
                soft = {oid: rest for oid in option_ids}
                soft[label_id] = primary
                total = sum(soft.values())
                soft = {k: v / total for k, v in soft.items()}
                answer = {"type": "choice", "label_id": label_id, "noul": False, "soft_target": soft}
                provenance = {
                    "source": "synthetic",
                    "generator_model": "deterministic-synthetic-v1",
                    "generator_version": "1",
                    "annotator_agreement": round(0.7 + 0.25 * primary, 3),
                }
                _ = index
            examples.append(
                {
                    "schema_version": "1.0",
                    "example_id": f"{family_id}-{ex_idx:03d}",
                    "family_id": family_id,
                    "split": "train",
                    "state": state,
                    "question": question,
                    "answer": answer,
                    "label_map": {
                        "version": f"labels-{topic}-v1",
                        "tokens": label_map_tokens,
                        "canonical_form": "bare",
                    },
                    "provenance": provenance,
                }
            )
    return examples


def generate_ood_examples(*, seed: int, n: int = 120) -> list[dict]:
    """OOD-срез: вопрос не из каталога — правильный ответ noul (для V-10)."""
    rng = random.Random(seed + 1)
    rows = []
    for idx in range(n):
        rows.append(
            {
                "schema_version": "1.0",
                "example_id": f"ood-{idx:04d}",
                "family_id": f"ood-fam-{idx:04d}",
                "split": "test",
                "state": {
                    "text": f"Нетипичный запрос {idx}: {_sentence(rng)}",
                    "features": {"channel": "unknown", "amount": rng.randint(0, 100)},
                },
                "question": {
                    "type": "choice",
                    "text": "Какая галактическая политика применяется к этому запросу?",
                    "options": [
                        {"id": "zzz-unknown", "label": "A", "description": "Неизвестная политика"},
                        {"id": "yyy-unknown", "label": "B", "description": "Другая неизвестная политика"},
                    ],
                },
                "answer": {"type": "noul", "label_id": None, "noul": True},
                "provenance": {"source": "synthetic", "note": "ood"},
            }
        )
    return rows


def corpus_text(path: str | Path) -> str:
    """Текст шарда без JSON-обёртки: считать токены нужно по полю text, а не по JSONL.

    CORP-1: символьная эвристика ``len(raw)//4`` считала и разметку JSON, и
    служебные поля. Здесь — ровно тот текст, который увидит токенизатор.
    """
    shard = Path(path)
    raw = shard.read_bytes()
    if shard.suffix == ".gz":
        raw = gzip.decompress(raw)
    text = raw.decode("utf-8")
    if shard.name.endswith(".jsonl") or shard.name.endswith(".jsonl.gz"):
        parts: list[str] = []
        for line in text.splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            value = record.get("text") if isinstance(record, dict) else None
            if not isinstance(value, str):
                raise ValueError(f"{shard}: JSONL-запись без строкового поля text")
            parts.append(value)
        return "\n".join(parts)
    return text


def count_tokens(tokenizer, text: str) -> int:
    """Число токенов фактического токенизатора (BPE), не символов."""
    if not text:
        return 0
    encoded = tokenizer.encode(text)
    ids = getattr(encoded, "ids", encoded)
    return len(list(ids))


def estimate_corpus_budget(paths: Iterable[str | Path], tokenizer) -> dict[str, Any]:
    """Оценка бюджета корпуса по фактическому токенизатору (CORP-1).

    Возвращает суммарные токены/символы, tokens_per_char и разбивку по шардам
    в форме, пригодной для записи ``tokens``/``tokens_estimate`` в манифест.
    Для JSONL токенизируется только ``text``, а не JSON-обёртка.
    """
    shard_rows: list[dict[str, Any]] = []
    total_tokens = 0
    total_chars = 0
    for path in paths:
        shard = Path(path)
        text = corpus_text(shard)
        tokens = count_tokens(tokenizer, text)
        total_tokens += tokens
        total_chars += len(text)
        shard_rows.append(
            {
                "path": str(shard),
                "chars": len(text),
                "tokens": tokens,
                # Совместимость с полем манифеста: теперь это замер BPE.
                "tokens_estimate": tokens,
            }
        )
    return {
        "tokens": total_tokens,
        "chars": total_chars,
        "tokens_per_char": (total_tokens / total_chars) if total_chars else 0.0,
        "shards": shard_rows,
    }


def estimate_corpus_tokens(paths: Iterable[str | Path], tokenizer) -> int:
    """Короткая форма: только суммарное число BPE-токенов корпуса."""
    return int(estimate_corpus_budget(paths, tokenizer)["tokens"])
