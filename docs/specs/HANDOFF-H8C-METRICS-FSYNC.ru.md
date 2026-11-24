# H8c — metrics.jsonl: строка шага durable на диске (fsync), не только close

- Повод: два жёстких отказа GB10 не оставили ни одной метрики. `MetricsWriter.log` открывает файл на строку и закрывает его, но `close()` не гарантирует сброс page cache на диск при жёстком сбросе/потере питания; для аварийного хвоста нужен `fsync`.
- Границы записи: `net/train_loop.py`, `tools/tests/test_metrics_writer_durability.py` (новый)
- Запрещено: менять формат строки/схему `METRICS_SCHEMA`, путь файла, поведение `read()`

## Решение

В `MetricsWriter.log` после `handle.write(...)`:

```python
handle.flush()
os.fsync(handle.fileno())
```

`os` импортировать в модуль (если ещё нет). Один fsync на шаг — цена приемлема (шаг секунды/минуты).

## Тест

`tools/tests/test_metrics_writer_durability.py`:
- `log()` создаёт файл, строка читается `read()` сразу после возврата;
- две записи — две строки, schema на месте;
- после `log()` файл имеет ненулевой размер и `os.stat().st_mtime` меняется (косвенная проверка записи);
- обрыв файла (дописать половину строки вручную) — `read()` не падает и возвращает целые строки (прежнее поведение H5).

## Приёмка

```bash
python3 -m pytest tools/tests/test_metrics_writer_durability.py tools/tests/test_pretrain*.py -q
```

Финальный git-коммит обязателен.
