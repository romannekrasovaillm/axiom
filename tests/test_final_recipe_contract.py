#!/usr/bin/env python3
"""Тест-гард контракта финального SFT-рецепта (finding-42).

Защищает от повтора дефекта: пустой ``recipe_extra_for_final`` / ``verdict=STOP``
или отсутствие обязательных ключей → watcher молча уходит на базовый const-рецепт.
Контракт:

  * ``training/results/ax199_abstain_final.json``:
      - ``verdict == "TUNE"``;
      - ``recipe_extra_for_final`` — непустой список имён файлов из ``training/data``;
      - ``lr_schedule_for_final`` и ``think_mix_for_final`` заданы;
  * каждый файл из ``recipe_extra_for_final`` существует в ``training/data`` и его
    sha256 совпадает с sha256 из манифеста (``manifest_clean.json.files`` или
    манифест с явным полем ``file``);
  * ``training/final_recipe_check.py --require-files <state> training/data``
    возвращает exit 0 и печатает непустой ``EXTRA=...`` (плюс ``LRS=``, ``TMIX=``);
  * ``training/watch_spark_then_sft.sh`` вызывает ``final_recipe_check.py --require-files``
    и при невалидном состоянии делает fail-fast ``exit 4``.

Запуск (без GPU, без сети, только чтение JSON/файлов):
  pytest tests/test_final_recipe_contract.py -q
  python3 tests/test_final_recipe_contract.py        # если pytest не установлен
  scripts/run_recipe_guard_tests.sh
"""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STATE_PATH = ROOT / "training" / "results" / "ax199_abstain_final.json"
DATA_DIR = ROOT / "training" / "data"
CHECKER = ROOT / "training" / "final_recipe_check.py"
WATCHER = ROOT / "training" / "watch_spark_then_sft.sh"
ALLOWED_LR_SCHEDULES = ("const", "cosine")
CHECKER_TIMEOUT_S = 10


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


# ---------- чтение и валидация контракта STATE ----------
def _load_json(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        raise AssertionError(f"не читается JSON {path}: {exc}") from exc
    _require(isinstance(data, dict), f"{path}: ожидается JSON-объект, получено {type(data).__name__}")
    return data


def check_state_contract(state: dict, state_name: str = STATE_PATH.name) -> list[str]:
    """Проверяет ключи финального рецепта; возвращает непустой список extras или бросает AssertionError."""
    errs: list[str] = []

    verdict = state.get("verdict")
    if verdict == "STOP":
        errs.append(
            f"{state_name}: verdict=STOP — финальный рецепт снова остановлен/обнулён "
            "(finding-42: watcher уйдёт на базовый const-рецепт); нужен verdict='TUNE' "
            "с непустым recipe_extra_for_final"
        )
    elif verdict != "TUNE":
        errs.append(f"{state_name}: verdict={verdict!r}, ожидается 'TUNE'")

    extras = state.get("recipe_extra_for_final")
    if not isinstance(extras, list):
        errs.append(
            f"{state_name}: recipe_extra_for_final={extras!r} — должен быть непустым списком "
            "имён файлов из training/data"
        )
    elif len(extras) == 0:
        errs.append(
            f"{state_name}: recipe_extra_for_final пуст — рецепт снова обнулён "
            "(finding-42); нужен непустой список файлов extra"
        )
    else:
        for idx, item in enumerate(extras):
            if not isinstance(item, str) or not item.strip():
                errs.append(
                    f"{state_name}: recipe_extra_for_final[{idx}]={item!r} — "
                    "ожидается непустое имя файла"
                )

    lrs = state.get("lr_schedule_for_final")
    if lrs is None or lrs == "":
        errs.append(
            f"{state_name}: lr_schedule_for_final не задан "
            f"(ожидается явное значение, допустимо: {ALLOWED_LR_SCHEDULES})"
        )
    elif lrs not in ALLOWED_LR_SCHEDULES:
        errs.append(
            f"{state_name}: lr_schedule_for_final={lrs!r} вне допустимых {ALLOWED_LR_SCHEDULES}"
        )

    tmix = state.get("think_mix_for_final")
    if tmix is None:
        errs.append(f"{state_name}: think_mix_for_final не задан")
    elif isinstance(tmix, bool) or not isinstance(tmix, (int, float)):
        errs.append(f"{state_name}: think_mix_for_final={tmix!r} — ожидается число")
    elif not (0.0 <= float(tmix) <= 1.0):
        errs.append(f"{state_name}: think_mix_for_final={tmix!r} вне диапазона [0, 1]")

    if errs:
        raise AssertionError("КОНТРАКТ ФИНАЛЬНОГО РЕЦЕПТА НАРУШЕН: " + "; ".join(errs))
    return list(extras)


# ---------- sha256 extras против манифеста ----------
def _is_plain_filename(name: str) -> bool:
    return bool(name) and Path(name).name == name and name not in (".", "..")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def find_manifest_sha256(data_dir: Path, filename: str) -> tuple[str, Path, str]:
    """Ищет sha256 файла extra в манифестах training/data.

    Приоритет — manifest_clean.json: files[<filename>].sha256 (там лежат sha
    потребляемых *_clean.jsonl). Также принимаются манифесты с явным полем
    ``file`` (например, manifest_r4_extra_v3.json). Сырой manifest_r4_extra.json
    относится к r4_extra.jsonl (другой sha), поэтому не угадывается по имени.
    """
    _require(
        _is_plain_filename(filename),
        f"недопустимое имя файла extra {filename!r}: ожидается имя файла в training/data без каталогов",
    )
    candidates: list[tuple[str, Path, str]] = []
    clean = data_dir / "manifest_clean.json"
    if clean.is_file():
        man = _load_json(clean)
        files = man.get("files")
        if isinstance(files, dict) and isinstance(files.get(filename), dict):
            sha = files[filename].get("sha256")
            if isinstance(sha, str) and len(sha) == 64:
                candidates.append((sha.lower(), clean, f"files[{filename!r}].sha256"))
    for mp in sorted(data_dir.glob("manifest*.json")):
        if mp == clean:
            continue
        try:
            man = json.loads(mp.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        if not isinstance(man, dict):
            continue
        declared = man.get("file")
        if isinstance(declared, str) and Path(declared).name == filename:
            sha = man.get("sha256")
            if isinstance(sha, str) and len(sha) == 64:
                candidates.append((sha.lower(), mp, "file+sha256"))
    if not candidates:
        raise AssertionError(
            f"для файла extra '{filename}' нет sha256 в манифестах {data_dir} "
            "(ожидается manifest_clean.json.files[...] или манифест с полем file)"
        )
    unique = {sha for sha, _, _ in candidates}
    if len(unique) > 1:
        detail = ", ".join(f"{p.name}:{sha[:12]}…" for sha, p, _ in candidates)
        raise AssertionError(f"противоречивые sha256 для '{filename}' в манифестах: {detail}")
    return candidates[0]


def check_extra_files(extras: list[str], data_dir: Path) -> dict[str, str]:
    """Проверяет существование и sha256 каждого extra; бросает AssertionError со списком дефектов."""
    errs: list[str] = []
    checked: dict[str, str] = {}
    for name in extras:
        if not isinstance(name, str) or not _is_plain_filename(name):
            errs.append(f"недопустимое имя файла extra {name!r}")
            continue
        path = data_dir / name
        if not path.is_file():
            errs.append(
                f"файл extra '{name}' отсутствует в {data_dir} (путь {path}) — "
                "рецепт ссылается на удалённый/несобранный файл; пересоберите данные "
                "или обновите STATE"
            )
            continue
        try:
            expected, manifest_path, loc = find_manifest_sha256(data_dir, name)
        except AssertionError as exc:
            errs.append(str(exc))
            continue
        actual = sha256_file(path)
        if actual != expected:
            errs.append(
                f"sha256 файла extra '{name}' не совпадает с манифестом {manifest_path.name} "
                f"({loc}): фактический {actual}, ожидаемый {expected} — файл подменён/пересобран "
                "без обновления манифеста"
            )
        else:
            checked[name] = actual
    if errs:
        raise AssertionError("ФАЙЛЫ RECIPE_EXTRA_FOR_FINAL НЕ ПРОШЛИ ПРОВЕРКУ: " + "; ".join(errs))
    return checked


# ---------- запуск final_recipe_check.py ----------
def run_final_recipe_check(state_path: Path, data_dir: Path) -> subprocess.CompletedProcess[str]:
    _require(CHECKER.is_file(), f"не найден {CHECKER}")
    return subprocess.run(
        [sys.executable, str(CHECKER), "--require-files", str(state_path), str(data_dir)],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=CHECKER_TIMEOUT_S,
    )


def parse_checker_kv(stdout: str) -> dict[str, str]:
    kv: dict[str, str] = {}
    for line in stdout.splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            if key in ("EXTRA", "LRS", "TMIX"):
                kv[key] = value
    return kv


def check_checker_success(state_path: Path, data_dir: Path, expected_extras: list[str]) -> dict[str, str]:
    cp = run_final_recipe_check(state_path, data_dir)
    if cp.returncode != 0:
        raise AssertionError(
            f"final_recipe_check.py --require-files {state_path} {data_dir} вернул exit "
            f"{cp.returncode} (ожидается 0): stdout={cp.stdout!r} stderr={cp.stderr!r}"
        )
    kv = parse_checker_kv(cp.stdout)
    _require(
        bool(kv.get("EXTRA", "").strip()),
        f"final_recipe_check.py --require-files вернул exit 0, но не напечатал непустой EXTRA "
        f"(stdout={cp.stdout!r})",
    )
    expected_str = ",".join(expected_extras)
    _require(
        kv["EXTRA"] == expected_str,
        f"EXTRA из final_recipe_check.py ({kv['EXTRA']!r}) не совпадает с "
        f"recipe_extra_for_final ({expected_str!r})",
    )
    _require(bool(kv.get("LRS", "").strip()), f"final_recipe_check.py не напечатал LRS (stdout={cp.stdout!r})")
    _require(bool(kv.get("TMIX", "").strip()), f"final_recipe_check.py не напечатал TMIX (stdout={cp.stdout!r})")
    return kv


# ---------- статическая проверка watcher ----------
def _active_shell_lines(text: str) -> list[tuple[int, str]]:
    return [
        (no, line)
        for no, line in enumerate(text.splitlines(), 1)
        if line.strip() and not line.lstrip().startswith("#")
    ]


def _guarded_region(active: list[tuple[int, str]], idx: int) -> str:
    """Строка вызова + последующие строки до закрытия её блока ``{...}`` или ``if ! ... fi``."""
    line = active[idx][1]
    parts = [line]
    depth = line.count("{") - line.count("}")
    if depth <= 0:
        # многострочный fail-fast вида «if ! cmd; then ... exit 4; fi»
        if re.search(r"\bif\s+!", line) and not re.search(r"\bfi\b", line):
            for j in range(idx + 1, min(len(active), idx + 8)):
                nxt = active[j][1]
                parts.append(nxt)
                if re.search(r"\bfi\b", nxt):
                    break
        return "\n".join(parts)
    for j in range(idx + 1, min(len(active), idx + 8)):
        nxt = active[j][1]
        parts.append(nxt)
        depth += nxt.count("{") - nxt.count("}")
        if depth <= 0:
            break
    return "\n".join(parts)


def check_watcher_contract(watcher_text: str, name: str = WATCHER.name) -> None:
    active = _active_shell_lines(watcher_text)
    checker_line_re = re.compile(r"\bpython3?\s+[^\n;|&]*final_recipe_check\.py\b")
    checker_lines = [
        (idx, no, line)
        for idx, (no, line) in enumerate(active)
        if checker_line_re.search(line) and "--require-files" in line
    ]
    if not checker_lines:
        raise AssertionError(
            f"{name}: не найден активный вызов «python3 ... final_recipe_check.py --require-files» "
            "(finding-42: watcher без общего валидатора STATE)"
        )

    wrappers: list[str] = []
    for _, _, line in checker_lines:
        m = re.search(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(\)\s*\{", line)
        if m:
            wrappers.append(m.group(1))

    fail_fast_ok = False
    for idx, (no, line) in enumerate(active):
        is_direct_call = bool(checker_line_re.search(line)) and "(){" not in line.replace(" ", "")
        is_wrapper_call = any(
            re.search(rf"(?<![A-Za-z0-9_]){re.escape(w)}(?![A-Za-z0-9_])", line)
            and "(){" not in line.replace(" ", "")
            and not line.lstrip().startswith("#")
            and re.search(rf"(?:\$\(|^\s*|;\s*|&&\s*|\|\|\s*){re.escape(w)}\b", line)
            for w in wrappers
        )
        if not (is_direct_call or is_wrapper_call):
            continue
        region = _guarded_region(active, idx)
        has_guard = bool(re.search(r"\|\||\bif\s+!", line)) or bool(re.search(r"\|\||\bif\s+!", region))
        if has_guard and re.search(r"\bexit\s+4\b", region):
            fail_fast_ok = True
            break

    if not fail_fast_ok:
        raise AssertionError(
            f"{name}: вызов final_recipe_check.py --require-files не обёрнут fail-fast "
            "«|| { ... exit 4; }» при невалидном состоянии (finding-42: нельзя молча идти на const/пустой extra)"
        )


# ---------- фикстуры для мутационных самопроверок ----------
def _write_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")


def _toy_state() -> dict:
    return {
        "verdict": "TUNE",
        "recipe_extra_for_final": ["extra_a.jsonl"],
        "lr_schedule_for_final": "cosine",
        "think_mix_for_final": 0.5,
    }


def _toy_data(root: Path) -> tuple[Path, Path, str]:
    data_dir = root / "data"
    data_dir.mkdir(parents=True)
    raw = b'{"id":"toy/1","role":"r2_call"}\n'
    (data_dir / "extra_a.jsonl").write_bytes(raw)
    sha = hashlib.sha256(raw).hexdigest()
    _write_json(
        data_dir / "manifest_clean.json",
        {"files": {"extra_a.jsonl": {"n": 1, "sha256": sha}}},
    )
    state_path = root / "state.json"
    _write_json(state_path, _toy_state())
    return data_dir, state_path, sha


VALID_WATCHER = """#!/usr/bin/env bash
set -uo pipefail
recipe_parse(){ python3 training/final_recipe_check.py --require-files "$STATE" training/data; }
_recipe="$(recipe_parse)" || { log "STATE-контракт рецепта невалиден: ${_recipe#ERR: }"; log "SFT не запущен (fail-fast finding-42)"; exit 4; }
EXTRA=$(printf '%s\\n' "$_recipe" | sed -n 's/^EXTRA=//p')
"""


def _expect_fail(fn, *needles: str) -> str:
    """Вызывает fn и проверяет, что она бросает AssertionError с понятными подстроками."""
    try:
        fn()
    except AssertionError as exc:
        msg = str(exc)
        for needle in needles:
            _require(
                needle in msg,
                f"сообщение об ошибке не содержит {needle!r}: {msg!r}",
            )
        return msg
    raise AssertionError("ожидался AssertionError (дефект должен ронять тест-гард), но проверка прошла")


# ---------- реальные проверки контракта (зелёные на валидном STATE) ----------
def test_final_state_contract_tune_nonempty_extras_and_required_fields() -> None:
    state = _load_json(STATE_PATH)
    extras = check_state_contract(state)
    _require(len(extras) > 0, "recipe_extra_for_final должен быть непустым")


def test_recipe_extra_files_exist_and_match_manifest_sha256() -> None:
    state = _load_json(STATE_PATH)
    extras = check_state_contract(state)
    checked = check_extra_files(extras, DATA_DIR)
    _require(set(checked) == set(extras), f"проверены не все extras: {sorted(checked)} vs {extras}")


def test_final_recipe_check_require_files_exit_zero_and_nonempty_extra() -> None:
    state = _load_json(STATE_PATH)
    extras = check_state_contract(state)
    kv = check_checker_success(STATE_PATH, DATA_DIR, extras)
    _require(bool(kv["EXTRA"]), "EXTRA должен быть непустым")


def test_watcher_has_final_recipe_check_and_fail_fast_exit_4() -> None:
    _require(WATCHER.is_file(), f"не найден watcher {WATCHER}")
    check_watcher_contract(WATCHER.read_text(encoding="utf-8"))


# ---------- мутационные самопроверки: тест краснеет на каждом дефекте ----------
def test_validator_fails_on_zeroed_recipe_defects() -> None:
    base = _toy_state()
    check_state_contract(base)  # контроль: валидное состояние проходит

    for label, mutant, needles in (
        ("STOP", {**base, "verdict": "STOP"}, ("verdict=STOP", "TUNE")),
        ("verdict!=TUNE", {**base, "verdict": "GO"}, ("verdict='GO'", "'TUNE'")),
        ("empty extra", {**base, "recipe_extra_for_final": []}, ("пуст", "recipe_extra_for_final")),
        ("extra missing", {k: v for k, v in base.items() if k != "recipe_extra_for_final"}, ("recipe_extra_for_final", "списк")),
        ("extra not list", {**base, "recipe_extra_for_final": "extra_a.jsonl"}, ("непустым списком",)),
        ("extra bad item", {**base, "recipe_extra_for_final": [""]}, ("recipe_extra_for_final[0]",)),
        ("lr missing", {k: v for k, v in base.items() if k != "lr_schedule_for_final"}, ("lr_schedule_for_final", "не задан")),
        ("lr invalid", {**base, "lr_schedule_for_final": "linear"}, ("lr_schedule_for_final", "вне допустимых")),
        ("think_mix missing", {k: v for k, v in base.items() if k != "think_mix_for_final"}, ("think_mix_for_final", "не задан")),
        ("think_mix not number", {**base, "think_mix_for_final": "0.5"}, ("think_mix_for_final", "число")),
    ):
        _expect_fail(lambda m=mutant: check_state_contract(m), *needles)


def test_validator_fails_when_extra_file_missing_or_tampered() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        data_dir, state_path, sha = _toy_data(root)
        extras = check_state_contract(_load_json(state_path))
        checked = check_extra_files(extras, data_dir)
        _require(checked == {"extra_a.jsonl": sha}, "валидный toy-файл должен совпасть с манифестом")

        # (a) файл extra удалён → красный с понятным сообщением
        (data_dir / "extra_a.jsonl").unlink()
        _expect_fail(lambda: check_extra_files(extras, data_dir), "отсутствует", "extra_a.jsonl")
        _expect_fail(
            lambda: check_checker_success(state_path, data_dir, extras),
            "exit 4",
            "extra_a.jsonl",
        )
        # (b) файл extra изменён (sha256 не совпадает с манифестом) → красный
        (data_dir / "extra_a.jsonl").write_bytes(b'{"id":"toy/1","role":"r2_call","tampered":1}\n')
        _expect_fail(lambda: check_extra_files(extras, data_dir), "sha256", "не совпадает", "extra_a.jsonl")
        # (c) записи в манифесте нет → красный
        (data_dir / "extra_a.jsonl").write_bytes(b'{"id":"toy/1","role":"r2_call"}\n')
        _write_json(data_dir / "manifest_clean.json", {"files": {}})
        _expect_fail(lambda: check_extra_files(extras, data_dir), "нет sha256", "extra_a.jsonl")


def test_watcher_validator_fails_when_check_or_fail_fast_removed() -> None:
    check_watcher_contract(VALID_WATCHER)  # контроль: валидный watcher проходит
    mutants = {
        "нет вызова final_recipe_check": VALID_WATCHER.replace(
            "recipe_parse(){ python3 training/final_recipe_check.py --require-files \"$STATE\" training/data; }",
            "recipe_parse(){ echo 'EXTRA='; }",
        ),
        "нет --require-files": VALID_WATCHER.replace(
            "final_recipe_check.py --require-files", "final_recipe_check.py"
        ),
        "вызов закомментирован": VALID_WATCHER.replace(
            "recipe_parse(){ python3 training/final_recipe_check.py --require-files \"$STATE\" training/data; }",
            "# recipe_parse(){ python3 training/final_recipe_check.py --require-files \"$STATE\" training/data; }",
        ).replace(
            "_recipe=\"$(recipe_parse)\" || { log \"STATE-контракт рецепта невалиден: ${_recipe#ERR: }\"; log \"SFT не запущен (fail-fast finding-42)\"; exit 4; }",
            "_recipe=\"$(recipe_parse)\"",
        ),
        "нет exit 4": VALID_WATCHER.replace("; exit 4; }", "; exit 0; }"),
        "fail-fast пропущен (|| true)": VALID_WATCHER.replace(
            "_recipe=\"$(recipe_parse)\" || { log \"STATE-контракт рецепта невалиден: ${_recipe#ERR: }\"; log \"SFT не запущен (fail-fast finding-42)\"; exit 4; }",
            "_recipe=\"$(recipe_parse)\" || true",
        ),
    }
    for label, text in mutants.items():
        _require(text != VALID_WATCHER, f"мутант {label} не изменил текст")
        try:
            check_watcher_contract(text)
        except AssertionError:
            continue
        raise AssertionError(f"дефект watcher '{label}': тест-гард не покраснел")


def test_final_recipe_check_script_fail_fast_exit_4_on_invalid_state() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        data_dir, state_path, _ = _toy_data(root)
        ok = run_final_recipe_check(state_path, data_dir)
        _require(ok.returncode == 0, f"валидный STATE должен давать exit 0: {ok.stdout!r} {ok.stderr!r}")
        kv = parse_checker_kv(ok.stdout)
        _require(kv.get("EXTRA") == "extra_a.jsonl", f"ожидался EXTRA=extra_a.jsonl, получено {ok.stdout!r}")

        bad_states = {
            "STOP": {**_toy_state(), "verdict": "STOP"},
            "пустой extra": {**_toy_state(), "recipe_extra_for_final": []},
            "нет lr_schedule": {k: v for k, v in _toy_state().items() if k != "lr_schedule_for_final"},
            "нет think_mix": {k: v for k, v in _toy_state().items() if k != "think_mix_for_final"},
            "нет файла": {**_toy_state(), "recipe_extra_for_final": ["missing.jsonl"]},
        }
        for idx, (label, bad) in enumerate(bad_states.items()):
            bp = root / f"bad_{idx}.json"
            _write_json(bp, bad)
            cp = run_final_recipe_check(bp, data_dir)
            _require(cp.returncode == 4, f"{label}: ожидался exit 4, получен {cp.returncode} ({cp.stdout!r})")
            _require("ERR:" in cp.stdout, f"{label}: в stdout нет ERR: ({cp.stdout!r})")


def _main() -> int:
    tests = [
        (name, obj)
        for name, obj in sorted(globals().items())
        if name.startswith("test_") and callable(obj)
    ]
    failed = 0
    for name, fn in tests:
        try:
            fn()
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"FAIL {name}: {type(exc).__name__}: {exc}", file=sys.stderr)
        else:
            print(f"OK   {name}")
    print(f"{len(tests) - failed}/{len(tests)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(_main())
