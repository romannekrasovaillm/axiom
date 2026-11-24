# H9 — heartbeat прогона: след до первого шага (C-066)

- Повод: probe1 оставил только `journal.json` (status=absent), probe2 — пустой каталог. `metrics.jsonl` пишется с первого шага, а JAX-компиляция занимает десятки минут; при жёстком отказе узла нельзя отличить «компилируется» от «умер».
- Внешний страж уже есть: `tools/check_run_heartbeat.py` (ревьюер, ветка review/pocket-3day, selftest 6/6). Нужен **производитель** heartbeat в раннере.
- Границы записи: `tools/pretrain_run.py`, `net/train_loop.py`, `tools/run_heartbeat.py` (новый), `tools/tests/test_run_heartbeat.py` (новый)
- Запрещено: менять формат `metrics.jsonl`, схему `journal.json` (кроме полей status/phase), поведение чекпоинтов

## 1. `tools/run_heartbeat.py`

```python
class Heartbeat:
    def __init__(self, out_dir: Path, run_ref: str, interval_s: float = 30.0): ...
    def start(self, phase: str = "start") -> None      # пишет сразу и запускает поток
    def set_phase(self, phase: str, step: int | None = None) -> None
    def set_step(self, step: int) -> None
    def stop(self, status: str = "done") -> None       # останавливает поток, финальная запись
```

- Файл `heartbeat.json`: `{schema:"axiom-run-heartbeat/1", run_ref, pid, phase, step, ts (ISO-8601 UTC), status:"running"|"done"|"failed"}`.
- **Атомарная запись**: `<tmp>` в том же каталоге → `write` → `flush` → `os.fsync(fd)` → `os.replace` → `fsync` каталога. Поток обновляет `ts` не реже `interval_s`.
- `set_phase`/`set_step` пишут немедленно (не ждут тика), состояние под `threading.Lock`.
- `stop(status)` — финальная запись, поток завершается, `join(timeout)`.

## 2. `tools/pretrain_run.py`

1. Сразу после создания `out_dir` (до `build_tokenizer_and_config`): `heartbeat = Heartbeat(...)`; `journal["status"]="running"; journal["phase"]="start"`; записать journal (атомарно, как уже делается `_write_journal`), затем `heartbeat.start("start")`.
2. Перед `build_tokenizer_and_config` → `set_phase("tokenizer")`; перед сканом данных → `set_phase("scan")`; перед вызовом train loop → `set_phase("compile")`.
3. В `TrainConfig` передать `on_step`-колбэк: первый вызов → `set_phase("step", step)`, далее `set_step(step)`.
4. В `finally` (и на путях отказа) — `heartbeat.stop(status)`; `journal["status"]` = `done`/`failed`/`refused`; journal пишется атомарно.
5. Любое исключение до старта потока: journal всё равно пишется с `status="failed", phase="start"`.

## 3. `net/train_loop.py`

- В `TrainConfig` (dataclass) добавить `on_step: Optional[Callable[[int], None]] = None` (импорт `Callable` при необходимости).
- После `metrics.log(...)` на успешном шаге вызвать `if train_config.on_step: train_config.on_step(int(step_index))`. Никаких других изменений в цикле.

## 4. Тесты

`tools/tests/test_run_heartbeat.py`:
- `start()` создаёт `heartbeat.json` с phase/status/ts; `set_phase`/`set_step` видны сразу;
- атомарность: после записи нет `*.tmp`; файл парсится как JSON;
- `stop("done")` → status done, поток остановлен (повторный start не нужен);
- битый каталог/нет прав → исключение, не тихий пропуск;
- `check_run_heartbeat.py --runs-dir <tmp>` на этих файлах не даёт находок (интеграция с внешним стражем; если tool отсутствует — skip с причиной).
- `pretrain_run` smoke: с `--steps 0` (или коротким путём отказа) journal содержит `status` и `phase`, heartbeat существует.

## 5. Приёмка

```bash
python3 -m pytest tools/tests/test_run_heartbeat.py tools/tests/test_pretrain_tokenizer_override.py -q
python3 tools/check_run_heartbeat.py --selftest
```

Финальный git-коммит обязателен.

## Дополнение H9b (CHAL-026/027) — пережить kill -9 и объявить кэп

1. **journal.json атомарно и durable**: писать не только `os.replace`, а `tmp → write → flush → os.fsync(file) → os.replace → fsync(dir)`; иначе при жёстком сбросе останется пустой/старый journal. То же для heartbeat.
2. **Кэп в журнале**: `journal["backend"]["mem_cap_gib"]` и `journal["backend"]["xla_mem_fraction"]`; значения — фактические: `mem_cap_gib` из `AXIOM_MEM_CAP_GIB` (дефолт 40), `xla_mem_fraction` из `XLA_PYTHON_CLIENT_MEM_FRACTION`. Если `fraction × MemTotal > cap` — отказ старта (`PocketError`-подобный), журнал `status=failed` с причиной. `MemTotal` из `/proc/meminfo`.
3. **XLA env до импорта JAX**: выставить `os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"]` в самом начале `main()`/`execute()` до первого импорта `net.*` (если JAX уже импортирован — зафиксировать в журнале `backend.xla_env_too_late=true`, не притворяться).
4. **determinism_pinned**: если `NET_GATE_PROFILE=1` — `true` и `determinism_source="NET_GATE_PROFILE"`; иначе `false` и `metrics_comparable=false` (G1 — только для конкретного незапинненного запуска).
5. **Тест kill -9**: subprocess запускает маленький скрипт, который стартует `Heartbeat(phase="compile")` и спит; родитель убивает SIGKILL; затем `check_run_heartbeat.py --runs-dir <tmp> --max-age 1` обязан дать `run-heartbeat-stale` (а не «следа нет»), `heartbeat.json` парсится, `phase=="compile"`. Без JAX и без pretrain-тестов.
6. **Приёмка**: `python3 -m pytest tools/tests/test_run_heartbeat.py -q` и `python3 tools/check_run_heartbeat.py --selftest` — зелёные; тяжёлые pretrain-тесты в этом пакете НЕ запускать.
