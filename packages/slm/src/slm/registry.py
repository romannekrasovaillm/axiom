"""Реестр артефактов: версия = контентный хеш, каталог версии не перезаписывается (AD-7).

Раскладка:
    artifacts/<model_id>/versions/<sha12>/   неизменяемый каталог версии
    artifacts/<model_id>/current.yaml        указатель на активную версию
    artifacts/current.yaml                   сводный указатель по моделям
"""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import yaml


class RegistryError(RuntimeError):
    pass


def _digest_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def content_digest(paths: list[str | Path]) -> str:
    """Контентный хеш набора файлов: sha256 от отсортированных (путь, sha256)."""
    items = []
    for raw in paths:
        path = Path(raw)
        if path.is_file():
            items.append((path.name, _digest_file(path)))
        elif path.is_dir():
            for sub in sorted(p for p in path.rglob("*") if p.is_file()):
                items.append((str(sub.relative_to(path)), _digest_file(sub)))
        else:
            raise RegistryError(f"нет файла/каталога для хеша: {path}")
    payload = json.dumps(sorted(items), ensure_ascii=False, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def publish_version(artifacts_root: str | Path, model_id: str, source_dir: str | Path) -> dict:
    """Скопировать артефакт в версионный каталог. Повторная публикация не перезаписывает.

    Хешируется весь каталог версии (веса, конфиг, токенизатор, manifest.json):
    подмена любого файла даёт другую версию (AD-7).
    """
    root = Path(artifacts_root)
    src = Path(source_dir)
    digest = content_digest([src])
    version = digest[:12]
    dest = root / model_id / "versions" / version
    if dest.exists():
        return {"model_id": model_id, "version": version, "path": str(dest), "reused": True}
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src, dest)
    return {"model_id": model_id, "version": version, "path": str(dest), "reused": False}


def set_current(artifacts_root: str | Path, model_id: str, version: str) -> Path:
    root = Path(artifacts_root)
    version_dir = root / model_id / "versions" / version
    if not version_dir.is_dir():
        raise RegistryError(f"версии {version} нет в реестре {model_id}")
    pointer = root / model_id / "current.yaml"
    pointer.parent.mkdir(parents=True, exist_ok=True)
    pointer.write_text(
        yaml.safe_dump({"model_id": model_id, "version": version, "path": str(version_dir)}, sort_keys=False),
        encoding="utf-8",
    )
    summary = root / "current.yaml"
    data = {}
    if summary.is_file():
        data = yaml.safe_load(summary.read_text(encoding="utf-8")) or {}
    data.setdefault("models", {})[model_id] = {"version": version, "path": str(version_dir)}
    summary.write_text(yaml.safe_dump(data, sort_keys=True), encoding="utf-8")
    return pointer


def get_current(artifacts_root: str | Path, model_id: str) -> dict:
    pointer = Path(artifacts_root) / model_id / "current.yaml"
    if not pointer.is_file():
        raise RegistryError(f"нет указателя current.yaml для {model_id}")
    data = yaml.safe_load(pointer.read_text(encoding="utf-8"))
    if not data or "version" not in data:
        raise RegistryError(f"битый указатель {pointer}")
    return data


def resolve_current(artifacts_root: str | Path, model_id: str) -> Path:
    data = get_current(artifacts_root, model_id)
    path = Path(data["path"])
    if not path.is_dir():
        raise RegistryError(f"каталог версии не найден: {path}")
    return path
