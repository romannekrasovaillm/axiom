"""T-H9 — heartbeat прогона: durable-след фазы, переживающий kill -9 (C-066/H9b).

Почему тест существует
----------------------
probe1 (24.11.2026) оставил только ``journal.json`` со статусом ``absent``,
probe2 — пустой каталог: между стартом и первым шагом лежит JAX-компиляция в
десятки минут, и отличить «компилируется» от «умер» было нечем.  H9 добавляет
**производителя** heartbeat (``tools/run_heartbeat.py``), H9b — durable-запись
(``tmp → flush → fsync(fd) → replace → fsync(dir)``) и честный след после
жёсткого убийства процесса.

Сценарии:

* старт пишет ``heartbeat.json`` (schema/phase/status/ts/pid), ``set_phase`` и
  ``set_step`` видны сразу, фон обновляет ``ts``;
* атомарность: после записей нет ``*.tmp``, файл парсится как JSON;
* ``stop("done")`` — финальный статус, поток остановлен, повторный ``start``
  запрещён (stop — финальная запись);
* битый каталог — исключение, а не тихий пропуск;
* интеграция с внешним стражем ``check_run_heartbeat``: живой прогон проходит,
  терминальный снимает требование;
* **kill -9**: подпроцесс стартует ``Heartbeat(phase="compile")`` и спит,
  родитель убивает SIGKILL → страж обязан сказать ``run-heartbeat-stale``
  (а не «следа нет»), ``heartbeat.json`` парсится, ``phase == "compile"``;
* smoke ``pretrain_run``: короткий путь отказа (без JAX-тестов) оставляет
  ``journal.json`` с терминальным ``status``/``phase`` и ``heartbeat.json``.

Тяжёлые pretrain/JAX-прогоны здесь не исполняются (граница пакета H9b).
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

TOOLS_DIR = Path(__file__).resolve().parents[1]
CASE_DIR = TOOLS_DIR.parent
for _path in (str(TOOLS_DIR), str(CASE_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from run_heartbeat import Heartbeat, atomic_write_json  # noqa: E402

#: Путь файла heartbeat в каталоге прогона (контракт H9).
HEARTBEAT = "heartbeat.json"


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _report(runs_dir: Path, **kwargs) -> dict:
    guard = pytest.importorskip(
        "check_run_heartbeat", reason="внешний страж C-066 отсутствует"
    )
    return guard.run(runs_dir, **kwargs)


# --------------------------------------------------------------------------- #
# Контракт Heartbeat
# --------------------------------------------------------------------------- #


def test_start_writes_heartbeat_and_updates_are_immediate(tmp_path: Path) -> None:
    """start() создаёт heartbeat.json; set_phase/set_step видны без ожидания тика."""
    heartbeat = Heartbeat(tmp_path, "probe-start", interval_s=30.0)
    try:
        heartbeat.start("start")
        payload = _read(tmp_path / HEARTBEAT)
        assert payload["schema"] == "axiom-run-heartbeat/1"
        assert payload["run_ref"] == "probe-start"
        assert payload["pid"] == os.getpid()
        assert payload["phase"] == "start"
        assert payload["status"] == "running"
        assert payload["step"] is None
        assert payload["ts"], "ts обязателен: по нему страж судит о свежести"

        heartbeat.set_phase("compile")
        payload = _read(tmp_path / HEARTBEAT)
        assert payload["phase"] == "compile"
        assert payload["status"] == "running"

        heartbeat.set_step(7)
        payload = _read(tmp_path / HEARTBEAT)
        assert payload["step"] == 7
        assert payload["phase"] == "compile"

        heartbeat.set_phase("step", 8)
        payload = _read(tmp_path / HEARTBEAT)
        assert (payload["phase"], payload["step"]) == ("step", 8)
    finally:
        heartbeat.stop("done")


def test_background_thread_refreshes_ts(tmp_path: Path) -> None:
    """Поток обновляет ts не реже interval_s — иначе живой прогон выглядел бы мёртвым."""
    heartbeat = Heartbeat(tmp_path, "probe-tick", interval_s=0.02)
    try:
        heartbeat.start("compile")
        first = _read(tmp_path / HEARTBEAT)["ts"]
        time.sleep(0.15)
        second = _read(tmp_path / HEARTBEAT)["ts"]
        assert second != first
        assert _read(tmp_path / HEARTBEAT)["phase"] == "compile"
    finally:
        heartbeat.stop("done")


def test_writes_are_atomic_and_json_parsable(tmp_path: Path) -> None:
    """После серии записей нет *.tmp, файл — валидный JSON (tmp→fsync→replace)."""
    target = tmp_path / "journal.json"
    atomic_write_json(target, {"schema": "x", "value": 1}, indent=1)
    assert _read(target) == {"schema": "x", "value": 1}
    assert list(tmp_path.glob("*.tmp")) == []

    heartbeat = Heartbeat(tmp_path, "probe-atomic", interval_s=0.02)
    try:
        heartbeat.start("scan")
        for step in range(5):
            heartbeat.set_step(step)
        # Пока поток жив, *.tmp — законная транзитная стадия записи; проверять
        # их отсутствие можно только после stop() (иначе тест гоняется с писателем).
        payload = _read(tmp_path / HEARTBEAT)
        assert payload["step"] == 4
        assert payload["phase"] == "scan"
    finally:
        heartbeat.stop("failed")
    assert list(tmp_path.glob("*.tmp")) == []
    assert _read(tmp_path / HEARTBEAT)["status"] == "failed"


def test_stop_is_terminal_and_thread_is_stopped(tmp_path: Path) -> None:
    """stop("done") — финальная запись; поток мёртв, повторный start запрещён."""
    heartbeat = Heartbeat(tmp_path, "probe-stop", interval_s=0.02)
    heartbeat.start("step")
    heartbeat.set_step(3)
    heartbeat.stop("done")

    payload = _read(tmp_path / HEARTBEAT)
    assert payload["status"] == "done"
    assert payload["step"] == 3
    assert heartbeat._thread is not None
    assert not heartbeat._thread.is_alive()

    stamp = (tmp_path / HEARTBEAT).stat().st_mtime
    time.sleep(0.1)
    assert (tmp_path / HEARTBEAT).stat().st_mtime == stamp, (
        "после stop поток не должен переписывать файл"
    )

    with pytest.raises(RuntimeError):
        heartbeat.start("start")

    # Повторный stop — no-op: финальный статус не переигрывается.
    heartbeat.stop("failed")
    assert _read(tmp_path / HEARTBEAT)["status"] == "done"


def test_broken_out_dir_raises_instead_of_silent_skip(tmp_path: Path) -> None:
    """Каталог-файл/нет прав — исключение: тихий пропуск следа запрещён."""
    blocked = tmp_path / "not-a-dir"
    blocked.write_text("file, not dir", encoding="utf-8")
    with pytest.raises(OSError):
        Heartbeat(blocked, "probe-broken").start()


# --------------------------------------------------------------------------- #
# Интеграция с внешним стражем
# --------------------------------------------------------------------------- #


def test_guard_accepts_live_run_then_terminal_journal(tmp_path: Path) -> None:
    """Свежий heartbeat живого прогона — не находка; терминальный статус снимает требование."""
    runs = tmp_path / "runs"
    run_dir = runs / "probe-live"
    run_dir.mkdir(parents=True)
    journal = {
        "schema": "pretrain-run-journal/v1",
        "run_ref": "probe-live",
        "status": "running",
        "phase": "compile",
    }
    (run_dir / "journal.json").write_text(json.dumps(journal), encoding="utf-8")

    heartbeat = Heartbeat(run_dir, "probe-live", interval_s=0.05)
    heartbeat.start("compile")
    try:
        report = _report(runs, now=time.time(), max_age=900)
        assert report["status"] == "pass", report["findings"]
        assert report["findings"] == []
    finally:
        heartbeat.stop("done")

    journal.update({"status": "done", "phase": "step"})
    (run_dir / "journal.json").write_text(json.dumps(journal), encoding="utf-8")
    # Даже устаревший heartbeat после терминального статуса — не находка.
    report = _report(runs, now=time.time() + 10_000, max_age=900)
    assert report["status"] == "pass", report["findings"]


# --------------------------------------------------------------------------- #
# H9b.5: kill -9 — след «compile», а не «следа нет»
# --------------------------------------------------------------------------- #

_KILL9_SCRIPT = """
    import json
    import pathlib
    import sys
    import time

    sys.path.insert(0, {tools!r})
    from run_heartbeat import Heartbeat

    run_dir = pathlib.Path(sys.argv[1])
    journal = {{
        "schema": "pretrain-run-journal/v1",
        "run_ref": "kill9-probe",
        "status": "running",
        "phase": "compile",
    }}
    (run_dir / "journal.json").write_text(json.dumps(journal), encoding="utf-8")
    heartbeat = Heartbeat(run_dir, "kill9-probe", interval_s=0.05)
    heartbeat.start("compile")
    print("ready", flush=True)
    time.sleep(60)
"""


@pytest.mark.skipif(not hasattr(signal, "SIGKILL"), reason="нужен POSIX SIGKILL")
def test_kill9_leaves_stale_compile_heartbeat(tmp_path: Path) -> None:
    """Процесс убит SIGKILL — страж обязан увидеть stale heartbeat фазы compile.

    Без JAX и без pretrain: подпроцесс только стартует heartbeat и спит.
    """
    guard = pytest.importorskip(
        "check_run_heartbeat", reason="внешний страж C-066 отсутствует"
    )
    runs = tmp_path / "runs"
    run_dir = runs / "kill9-probe"
    run_dir.mkdir(parents=True)

    script = tmp_path / "probe_kill9.py"
    script.write_text(
        textwrap.dedent(_KILL9_SCRIPT.format(tools=str(TOOLS_DIR))),
        encoding="utf-8",
    )

    proc = subprocess.Popen(
        [sys.executable, str(script), str(run_dir)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        line = proc.stdout.readline() if proc.stdout is not None else ""
        assert line.strip() == "ready", f"подпроцесс не стартовал: {line!r}"
        heartbeat_path = run_dir / HEARTBEAT
        assert heartbeat_path.is_file(), "heartbeat должен существовать до первого шага"
        proc.kill()  # SIGKILL: ни finally, ни atexit в подпроцессе не исполнятся
        proc.wait(timeout=10)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=10)

    payload = _read(heartbeat_path)
    assert payload["phase"] == "compile"
    assert payload["status"] == "running"

    # Порог свежести 1 с: файл после убийства не обновляется.
    time.sleep(1.2)
    result = subprocess.run(
        [
            sys.executable,
            str(TOOLS_DIR / "check_run_heartbeat.py"),
            "--runs-dir",
            str(runs),
            "--max-age",
            "1",
            "--json",
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    report = json.loads(result.stdout)
    classes = {finding["class"] for finding in report["findings"]}
    assert guard.CLASS_STALE in classes, report["findings"]
    assert guard.CLASS_NO_TERMINAL not in classes, (
        "сердцебиение есть и читается — «следа нет» здесь ложь"
    )
    assert report["status"] == "fail"


# --------------------------------------------------------------------------- #
# Smoke pretrain_run: журнал running → терминальный, heartbeat на диске
# --------------------------------------------------------------------------- #


def test_pretrain_run_refusal_leaves_terminal_journal_and_heartbeat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Короткий путь отказа (битый корпусной токенизатор) — след честный.

    JAX/тяжёлый цикл не поднимаются: отказ случается до него (а в окружении без
    numpy — ещё раньше, на импорте net.*; журнал и heartbeat пишутся в обоих
    случаях и обязаны быть терминальными).
    """
    pretrain_run = pytest.importorskip("pretrain_run")
    guard = pytest.importorskip(
        "check_run_heartbeat", reason="внешний страж C-066 отсутствует"
    )
    # Кэп памяти заведомо выше fraction × MemTotal — отказ должен быть не про кэп.
    monkeypatch.setenv("AXIOM_MEM_CAP_GIB", "1024")
    monkeypatch.setenv("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.1")

    shard_root = tmp_path / "shards"
    tokenizer_dir = shard_root / "tokenizer"
    tokenizer_dir.mkdir(parents=True)
    # Артефакт с чужим хешем: сверка с пином net/config.json откажет до JAX.
    (tokenizer_dir / "tokenizer.model").write_bytes(b"not-a-canonical-tokenizer")

    runs = tmp_path / "runs"
    out_dir = runs / "hb-smoke"
    code = pretrain_run.main(
        [
            "--shard-root",
            str(shard_root),
            "--out",
            str(out_dir),
            "--run-ref",
            "hb-smoke",
            "--steps",
            "0",
        ]
    )
    assert code == 1

    journal = _read(out_dir / "journal.json")
    assert journal["status"] in ("failed", "refused"), journal.get("refusal")
    assert journal.get("status") != "running"
    assert journal.get("phase"), "фаза журнала обязана называть, где прогон кончился"

    heartbeat = _read(out_dir / HEARTBEAT)
    assert heartbeat["schema"] == "axiom-run-heartbeat/1"
    assert heartbeat["status"] in ("done", "failed")
    assert heartbeat["phase"], "heartbeat без phase неотличим от мусора"
    assert journal.get("phase") == heartbeat["phase"]

    report = guard.run(runs, now=time.time(), max_age=900)
    assert report["status"] == "pass", report["findings"]
