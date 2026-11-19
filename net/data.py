"""Pretrain data pipeline — 4-domain shards + vision-min, card + hash, packing.

MODEL-L3-SKELETON.md section 4.  The four text domains (Web Text, Code,
Mathematics, Knowledge) follow the K3 taxonomy (:676-677); vision-min covers
captions/OCR (native multimodal).  Data lives canonically on
``~/gb10-shared`` and is mounted by symlink (C-032/C-033) — no copies
are ever made in the working tree.  Each dataset carries a card (source,
license) and a content hash.

For the smoke tests a deterministic synthetic stream is provided so the
pipeline runs without downloading any real corpus.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path

import jax
import jax.numpy as jnp

from . import compute_dtype

GB10_SHARED = Path(
    os.environ.get("GB10_SHARED") or str(Path.home() / "gb10-shared")
)


class Domain:
    WEB_TEXT = "web_text"
    CODE = "code"
    MATHEMATICS = "mathematics"
    KNOWLEDGE = "knowledge"
    VISION = "vision"


DOMAINS = [Domain.WEB_TEXT, Domain.CODE, Domain.MATHEMATICS, Domain.KNOWLEDGE]


@dataclass(frozen=True)
class DatasetCard:
    name: str
    domain: str
    source: str
    license: str
    hash: str  # SHA-256 of the canonical shard, computed at ingestion


# Public datasets by domain (source URLs / licenses, per ADR-004).  The hashes
# are pinned at ingestion time; here they are empty until a shard is mounted.
PUBLIC_DATASETS: list[DatasetCard] = [
    DatasetCard("c4-subset", Domain.WEB_TEXT, "https://huggingface.co/datasets/allenai/c4", "ODC-BY", ""),
    DatasetCard("the-stack-subset", Domain.CODE, "https://huggingface.co/datasets/bigcode/the-stack", "various OSS", ""),
    DatasetCard("open-web-math", Domain.MATHEMATICS, "https://huggingface.co/datasets/open-web-math/open-web-math", "ODC-BY", ""),
    DatasetCard("wikipedia-2024", Domain.KNOWLEDGE, "https://huggingface.co/datasets/wikimedia/wikipedia", "CC-BY-SA", ""),
    DatasetCard("sbu-captions", Domain.VISION, "https://huggingface.co/datasets/sbu_captions", "custom", ""),
]


def shard_hash(path: Path, chunk: int = 1 << 20) -> str:
    """Content hash of a shard file (streamed, no full read into memory)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            block = f.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def write_manifest(cards: list[DatasetCard], out: Path) -> None:
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"datasets": [asdict(c) for c in cards]}, f, indent=2, ensure_ascii=False)


def symlink_shard(shard_path: Path, name: str, target_dir: Path) -> Path:
    """Create a symlink to a canonical shard; never copy (C-032/C-033)."""
    target_dir.mkdir(parents=True, exist_ok=True)
    link = target_dir / name
    if not link.exists():
        link.symlink_to(shard_path)
    return link


def pack_sequence(token_ids: list[int], context_len: int, pad_id: int = 0, bos_id: int = 1, eos_id: int = 2) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Pack a token sequence to exactly ``context_len`` (labels = input shifted)."""
    seq = [bos_id] + list(token_ids[: context_len - 2]) + [eos_id]
    seq = seq + [pad_id] * (context_len - len(seq))
    seq = seq[:context_len]
    inputs = jnp.asarray(seq[:-1], dtype=jnp.int32)
    labels = jnp.asarray(seq[1:], dtype=jnp.int32)
    return inputs, labels


def message_token_mask(
    tokenizer,
    messages: list[dict],
    *,
    eos_id: int = 2,
) -> tuple[list[int], list[int]]:
    """Токенизировать ``messages`` и построить маску ассистента по токенам.

    Формат хода: ``<|role|>`` (разделитель, маска 0) + содержимое сообщения +
    завершающий токен хода ``eos_id``.  Маска = 1 для **содержимого
    ассистента и завершающего токена его хода**, 0 для system/user/tool и
    разделителей — стандартная SFT-семантика (SFT-STAGE.delta §8.3/§8.5).

    Поле сообщения ``assistant_mask`` (env-блок §13) сильнее роли: скаляр
    ``0/1`` применяется ко всему содержимому, список — построчно (длина
    обязана совпадать с числом токенов содержимого).  Завершающий токен хода
    получает ту же маску, что и содержимое: ход без обучающих токенов не
    учит модель и его собственный конец.

    ``pack_sequence_masked`` затем сдвигает маску вместе с labels, поэтому
    здесь маска выровнена с ``token_ids`` (позиция токена), а не с входами.
    """
    ids: list[int] = []
    mask: list[int] = []
    for message in messages:
        if not isinstance(message, dict):
            raise ValueError(f"сообщение не объект: {type(message).__name__}")
        role = str(message.get("role") or "?")
        content = message.get("content")
        if content is None:
            content = ""
        if not isinstance(content, str):
            raise ValueError(
                f"содержимое сообщения роли {role!r} не строка: "
                f"{type(content).__name__}"
            )
        marker_ids = list(tokenizer.encode(f"<|{role}|>"))
        ids.extend(marker_ids)
        mask.extend([0] * len(marker_ids))

        content_ids = list(tokenizer.encode(content))
        declared = message.get("assistant_mask")
        if declared is None:
            effective = 1 if role == "assistant" else 0
            content_mask = [effective] * len(content_ids)
        elif isinstance(declared, (list, tuple)):
            if len(declared) != len(content_ids):
                raise ValueError(
                    "assistant_mask сообщения не выровнен с его токенами: "
                    f"{len(declared)} != {len(content_ids)}"
                )
            content_mask = [1 if int(bit) else 0 for bit in declared]
            effective = 1 if any(content_mask) else 0
        else:
            effective = 1 if int(declared) else 0
            content_mask = [effective] * len(content_ids)
        ids.extend(content_ids)
        mask.extend(content_mask)

        ids.append(int(eos_id))
        mask.append(int(effective))
    return ids, mask


def pack_sequence_masked(
    token_ids: list[int],
    mask: list[int],
    context_len: int,
    pad_id: int = 0,
    bos_id: int = 1,
    eos_id: int = 2,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Упаковать последовательность с маской лосса (SFT-стадия, ADR-062).

    Упаковка дословно повторяет ``pack_sequence`` (она не меняется: на ней
    держится претрейн): ``BOS + tokens[:T-2] + EOS`` с паддингом до ``T``.
    Маска едет вместе с последовательностью и сдвигается **так же, как
    labels**: ``out_mask[i]`` — маска токена ``labels[i] = seq[i+1]``, то есть
    токена, который предсказывается со входа ``i``.  Искусственный EOS
    упаковки и паддинг не обучаются никогда (маска 0); завершающий токен хода
    ассистента входит в ``token_ids`` и получает 1 от вызывающего
    (:func:`message_token_mask`).

    Возврат — ``(inputs, labels, mask)``, все int32 длины ``context_len - 1``.
    """
    if context_len < 2:
        raise ValueError(f"context_len={context_len}: нужно >= 2")
    if len(token_ids) != len(mask):
        raise ValueError(
            "маска не выровнена с токенами: "
            f"{len(mask)} != {len(token_ids)}"
        )
    limit = context_len - 2
    tokens = [int(token) for token in token_ids[:limit]]
    token_mask = [1 if int(bit) else 0 for bit in mask[:limit]]
    seq = [int(bos_id)] + tokens + [int(eos_id)]
    seq_mask = [0] + token_mask + [0]
    pad = context_len - len(seq)
    seq.extend([int(pad_id)] * pad)
    seq_mask.extend([0] * pad)
    inputs = jnp.asarray(seq[:-1], dtype=jnp.int32)
    labels = jnp.asarray(seq[1:], dtype=jnp.int32)
    out_mask = jnp.asarray(seq_mask[1:], dtype=jnp.int32)
    return inputs, labels, out_mask


def require_supervised_tokens(mask, *, context: str = "loss") -> int:
    """Проверить, что маска содержит обучающие токены; 0 — ошибка, не ноль.

    Свёртка ``sum(CE * mask) / sum(mask)`` при пустой маске даёт ``0/0`` —
    тихий ``nan``/ноль, который выглядел бы как «лосс посчитан».  Стадия
    обязана падать явно (ADR-062, маскирование ассистента), поэтому проверка
    стоит **до** jit-шага, где маска ещё конкретна.
    """
    total = int(jnp.sum(jnp.asarray(mask)))
    if total == 0:
        raise ValueError(
            f"{context}: sum(mask)==0 — в окне нет ни одного обучающего токена "
            "(маскирование ассистента); тихий ноль запрещён"
        )
    return total


def masked_cross_entropy(logits, labels, mask):
    """``sum(CE * mask) / sum(mask)`` — SFT-лосс только по токенам ассистента.

    **Референс для тестов, не для тренировочного цикла:** принимает полные
    логиты ``(B, T, vocab)`` и потому материализует тензор, из-за которого
    SFT-шаг на 8K упирался в память.  Цикл считает ту же свёртку через
    :func:`masked_chunked_cross_entropy`; здесь она остаётся, чтобы
    эквивалентность чанкового пути проверялась против прямого определения
    ADR-062.

    Вызывающий обязан заранее проверить непустую маску
    (:func:`require_supervised_tokens`): здесь свёртка ровно та, что объявлена
    в ADR-062, без подмены нулём.
    """
    logp = jax.nn.log_softmax(logits, axis=-1)
    nll = -jnp.take_along_axis(logp, labels[..., None], axis=-1)[..., 0]
    weights = jnp.asarray(mask, dtype=nll.dtype)
    return jnp.sum(nll * weights) / jnp.sum(weights)


def masked_chunked_cross_entropy(hidden, labels, mask, embedding, chunk_tokens):
    """``sum(CE * mask) / sum(mask)``; логиты материализуются чанком.

    Вход — ``hidden (B, T, D)`` от
    ``model.forward(..., emit_logits=False, return_hidden=True)``, ``labels``
    и ``mask`` — ``(B, T)``, ``embedding`` — ``(vocab, D)``.  Тело чанка
    дословно повторяет эталон ``model._chunked_cross_entropy``: проекция
    ``f @ embedding.T`` (через ``compute_dtype.gemm``), ``log_softmax``,
    gather NLL по цели, взвешивание маской; по чанкам копятся **глобальные**
    сумма и счётчик, деление — в конце.  Это не среднее средних: хвостовой
    чанк не должен весить как полный.

    Каждый чанк обёрнут в ``jax.checkpoint``, поэтому backward пересчитывает
    логиты одного чанка, а не хранит остатки всех: тензор ``(B, T, vocab)``
    не появляется ни в forward, ни в backward — ровно то, что снимает OOM и
    замедление SFT на ``seq-len 8192`` (ADR-062).

    ``sum(mask)==0`` — ошибка, а не тихий ``0/0``.  Под ``jit`` маска —
    трассер, поэтому проверка выполняется для конкретного значения; цикл
    обязан вызвать :func:`require_supervised_tokens` до jit-шага (как и
    раньше).  Ширина ``chunk_tokens`` статична и должна быть > 0.
    """
    hidden = jnp.asarray(hidden)
    labels = jnp.asarray(labels)
    weights = jnp.asarray(mask)
    embedding = jnp.asarray(embedding)

    if hidden.ndim != 3:
        raise ValueError(f"hidden: ожидается (B, T, D), получено {hidden.shape}")
    batch, total_rows, width = hidden.shape
    if labels.shape != (batch, total_rows):
        raise ValueError(
            f"labels: ожидается {(batch, total_rows)}, получено {labels.shape}"
        )
    if weights.shape != labels.shape:
        raise ValueError(
            f"mask: ожидается {labels.shape}, получено {weights.shape}"
        )
    if embedding.ndim != 2 or embedding.shape[1] != width:
        raise ValueError(
            f"embedding: ожидается (vocab, {width}), получено {embedding.shape}"
        )
    chunk_tokens = int(chunk_tokens)
    if chunk_tokens <= 0:
        raise ValueError(
            f"chunk_tokens={chunk_tokens}: нужно > 0 (чанковый путь SFT)"
        )
    if total_rows == 0:
        raise ValueError(
            "masked_chunked_cross_entropy: T=0 — нечего свёртывать"
        )

    total_mask = jnp.sum(weights)
    if not isinstance(total_mask, jax.core.Tracer):
        if int(total_mask) == 0:
            raise ValueError(
                "masked_chunked_cross_entropy: sum(mask)==0 — в окне нет ни "
                "одного обучающего токена (маскирование ассистента); тихий "
                "ноль запрещён"
            )

    def chunk_body(features, targets, emb, chunk_mask):
        logits = compute_dtype.gemm(features, emb.T)
        logp = jax.nn.log_softmax(logits, axis=-1)
        nll = -jnp.take_along_axis(logp, targets[..., None], axis=-1)[..., 0]
        chunk_weights = chunk_mask.astype(nll.dtype)
        return jnp.sum(nll * chunk_weights), jnp.sum(chunk_weights)

    run_chunk = jax.checkpoint(chunk_body)
    total_sum = jnp.zeros(())
    total_count = jnp.zeros(())
    for start in range(0, total_rows, chunk_tokens):
        end = min(start + chunk_tokens, total_rows)
        part_sum, part_count = run_chunk(
            hidden[:, start:end],
            labels[:, start:end],
            embedding,
            weights[:, start:end],
        )
        total_sum = total_sum + part_sum
        total_count = total_count + part_count
    return total_sum / total_count


def synthetic_stream(key, batch_size: int, seq_len: int, vocab_size: int, steps: int):
    """Deterministic synthetic token stream for smoke tests (no corpus)."""
    def gen(step_key):
        k1, k2 = jax.random.split(step_key)
        ids = jax.random.randint(k1, (batch_size, seq_len), 0, vocab_size, dtype=jnp.int32)
        return ids
    for s in range(steps):
        yield gen(jax.random.fold_in(key, s))


def synthetic_corpus_texts(seed: int = 0, n_docs: int = 200, words_per_doc: int = 64) -> list[str]:
    """Deterministic text sample used to train the tokenizer in the smoke tests."""
    import random
    rng = random.Random(seed)
    vocab = ["the", "model", "attention", "delta", "token", "context", "language",
             "код", "математика", "знание", "зрение", "сеть", "обучение", "данные",
             "x", "y", "=", "1", "2", "3", "(", ")", "{", "}", "[", "]", "int", "def"]
    docs = []
    for _ in range(n_docs):
        docs.append(" ".join(rng.choice(vocab) for _ in range(words_per_doc)))
    return docs
