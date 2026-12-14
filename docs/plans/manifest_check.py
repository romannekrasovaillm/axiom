"""Проверка обязательных полей манифеста датасета (решение владельца 2026-12-14).

Обязательные поля — то, без чего пересборку нельзя признать воспроизводимой:
  schema, created_at, updated_at, root
  tokenizer.sha256, tokenizer.vocab_size, tokenizer.family_version
  cutoff.date, cutoff.exclusions_sha256            <- отсечка сессий сдвигается при каждой пересборке
  benchmark.sha256, benchmark.n_tasks, benchmark.version
  pipeline.code_sha, pipeline.venv_lock_sha256
  masking.rules_version, masking.test_result, masking.residual
  streams.<S>.packed_manifest_sha256, streams.<S>.packed_stream_tokens
Только чтение. Запуск: python3 manifest_check.py <каталог датасета>
"""
import json, os, sys, hashlib

REQUIRED = [
    "schema", "created_at", "updated_at", "root",
    "tokenizer.sha256", "tokenizer.vocab_size", "tokenizer.family_version",
    "cutoff.date", "cutoff.exclusions_sha256",
    "benchmark.sha256", "benchmark.n_tasks", "benchmark.version",
    "pipeline.code_sha", "pipeline.venv_lock_sha256",
    "masking.rules_version", "masking.test_result", "masking.residual",
    "scanners.detect_secrets.version", "scanners.detect_secrets.sha256_wheel",
    "scanners.gitleaks.version", "scanners.gitleaks.sha256_binary",
    "scanners.counters", "scanners.residual_findings", "scanners.generic_entropy",
]


def get(d, path):
    cur = d
    for part in path.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur


def main(root):
    inv = os.path.join(root, "inventory.json")
    d = json.load(open(inv))
    missing = [p for p in REQUIRED if get(d, p) in (None, "", {})]
    streams = d.get("streams", {})
    for name, s in streams.items():
        for f in ("packed_manifest_sha256", "packed_stream_tokens"):
            if not s.get(f):
                missing.append("streams.%s.%s" % (name, f))
    print("датасет: %s" % root)
    print("схема: %s | потоков: %d | токенов: %s" % (d.get("schema"), len(streams),
                                                     d.get("total_packed_stream_tokens")))
    if not missing:
        print("ИТОГ: все обязательные поля на месте")
        return 0
    print("ИТОГ: не хватает %d полей:" % len(missing))
    for m in missing:
        print("  -", m)
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "."))
