# evals/: золотые наборы и отчёты

Здесь живут **форматы и правила**. Сами наборы данных — вне репозитория (AD-7); в git попадают только манифесты с хешами и отчёты прогонов.

## 1. Золотой набор (`decision-golden.yaml`)

```yaml
set_id: decision-golden-v1
version: 1
decision_types:
  docs.route:
    choices: [fast, manual, reject]
    records:
      data: "[ТРЕБУЕТ ПРОВЕРКИ: A1 — путь к шарду вне репозитория, владелец домена]"
      sha256: "<sha256 шарда>"
      count: 500
      labels: {fast: 120, manual: 300, reject: 80}
    ood:
      data: "<путь к OOD-срезу>"
      sha256: "<sha256>"
      count: 150
policy:
  splits: {train: 0.70, calib: 0.15, test: 0.15}   # пересечение запрещено
  calibration_report: evals/decision-quality.json#/reliability
```

Требования: покрытие всех кандидатов, отдельный OOD-срез для канала `abstain`, `calib` и `test` не пересекаются ни одним документом.

## 2. Отчёты (фиксированные пути — на них ссылаются допущения ADR)

| Файл | Обязательные поля |
| --- | --- |
| `nfr-report.json` | `decision_latency_p95_ms`, `decision_latency_p99_ms`, `decisions_per_sec`, `model_latency_p95_ms`, `fail_safe_latency_p95_ms`, `guard_overhead_pct`, `peak_vram_gb`, `free_disk_gb`, `lock_coverage_pct`, `cmp_latency_p95_ms` |
| `determinism-report.json` | `mismatch_rate_pct`, `runs`, `stack{uv_lock_sha256}` |
| `tokenizer-report.json` | `tokens_per_char`, `tokens_per_char_gap_pct`, `vocab_size`, `source` |
| `retention-report.json` | `retention_drop_pct`, `suite` |
| `decision-quality.json` | `macro_f1`, `ece`, `schema_valid_rate`, `guard_violations`, `failsafe_pass`, `abstain_precision`, `abstain_recall`, `reliability`, `thresholds{confidence,noul,temperature}` |

Отчёт без обязательного поля — не PASS, а пробел: артефакт не принимается на A4.

Семантика NFR-полей: `model_latency_p95_ms` — только успешные решения (модель + guard), `fail_safe_latency_p95_ms` — ветка отказа (`status=unavailable`). `decision_latency_p95_ms`, `decision_latency_p99_ms` и `decisions_per_sec` относятся к успешной ветке; если успешных решений нет — `null`, а `statuses` фиксирует фактическое распределение. `guard_overhead_pct` при нуле успешных также `null`.

Семантика tokenizer-поля: `tokens_per_char_gap_pct` — относительное расхождение `tokens_per_char` с эталонным словарём (ADR-002 AS-2), а не `1 − tokens_per_char`. Если эталонный словарь в прогоне не задан, поле равно `null`, а `reference_tokenizer` и `gap_reason` объясняют причину.

## 3. Правила приёмки качества

1. Порог согласия (`macro_f1`) фиксируется **до** релиза по baseline на `test`-сплите; регресс относительно baseline блокирует релиз.
2. `guard_violations` = 0 — жёсткий гейт, а не метрика тренда.
3. `failsafe_pass` = true — жёсткий гейт (AD-4).
4. `schema_valid_rate` ≥ 0,999; `ece` ≤ 0,05.
5. Пороги, использованные в прогоне, обязаны совпадать с `policies/*.yaml` (`threshold_source`), иначе прогон недействителен.
6. `abstain_rate` (доля решений со `status=escalated`) — обязательное поле `decision-quality.json`. Значение 1,0 — **красный**: канал отказа вырожден, система эскалирует всё. Значение 1,0 допустимо только как измеренный факт с записанной причиной, но не как «зелёный fail-safe».

## 4. Прогон

```bash
# качество (calib → пороги, test → приёмка)
python -m eval.decision --config configs/train/dec-sft.yaml --out evals/decision-quality.json
# NFR на целевом стенде
python -m eval.nfr --profile docs/spec/nfr.md --out evals/nfr-report.json
# доказательства для гейта
evidence_pack path=jev-slm route=critical
evidence_verify path=jev-slm
```

Команды исполняются только после появления кода (пакет `.arch-handoff/TASK.md`); до этого спецификация отчётов — требование к пакету, а не факт.
