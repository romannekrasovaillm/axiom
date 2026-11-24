# H6 — стык S0-lite: build_slice_corpus → pretokenize без ручных адаптеров

- Найдено при первом реальном прогоне S0-lite на GB10 (24.11.2026): два инструмента одного конвейера не стыкуются.
- Границы записи: `tools/bpe_train.py`, `tools/tests/test_pretokenize_plain_shards.py` (новый)
- Запрещено: менять `tools/build_slice_corpus.py`, `tools/pretokenize.py`, схему выходных `.bin`

## Дефект (факт прогона)

`tools/build_slice_corpus.py` пишет `out/<S>/shard-*.jsonl` (plain) и один `out/manifest.json`
(схема `axiom-slice-corpus/1`). `tools/pretokenize.py` через `bpe_train.load_corpus_shards` требует
`out/<S>/manifest-<s>.json` (контракт `prep_pretrain`) и через `iter_shard_texts` читает только
`.jsonl.zst` (`import zstandard`). Пришлось вручную: пересобрать манифесты по потокам, сжать шарды
`zstd -3` и сгенерировать манифест токенизатора другой схемы. Ручные шаги не записаны в ранбуке —
следующий исполнитель встанет на том же месте.

## Решение (минимальное, обратно совместимое)

1. `bpe_train.load_corpus_shards(root, streams)`:
   - если `<root>/<S>/manifest-<s>.json` есть — поведение прежнее (контракт `prep_pretrain`);
   - если нет, но есть `<root>/manifest.json` со схемой `axiom-slice-corpus/1` — собрать шарды потока
     из `manifest["streams"][S]["shards"]`; путь = `<root>/<S>/<file>`; поля `sha256`, `bytes`,
     `records`, `approx_tokens` брать из манифеста; отсутствующий файл — отказ (`CorpusError`), не пропуск.
2. `bpe_train.iter_shard_texts(shard)`:
   - `.jsonl.zst` → прежний zstd-ридер;
   - `.jsonl.gz` → gzip-ридер;
   - иначе → обычный текстовый файл построчно (тот же разбор JSON и те же пропуски невалидных строк).
   `zstandard` остаётся обязательным только для `.zst`.
3. Тест `tools/tests/test_pretokenize_plain_shards.py`:
   - фикстура: `out/D/shard-00001.jsonl` + `out/manifest.json` (axiom-slice-corpus/1);
   - `load_corpus_shards(out, ["D"])` возвращает 1 шард с верными `records/bytes`;
   - `iter_shard_texts` отдаёт тексты из plain и `.gz`, невалидная строка → пустая, не падение;
   - отсутствующий файл из манифеста → `CorpusError`;
   - если доступен `tokenizers`, `python3 tools/pretokenize.py --shard-root out --out tokens --streams D --limit-mb 1`
     даёт `tokens/D/shard-*.bin` и `manifest-d.json`; иначе тест CLI скипается с причиной.

## Приёмка

```bash
python3 -m pytest tools/tests/test_pretokenize_plain_shards.py -q          # зелёный
python3 -m pytest tools/tests/test_pretokenize.py tools/tests/test_bpe*.py -q  # без регрессий
```

Финальный git-коммит обязателен.
