# Калибровка readout/порогов роутера

Обновлено: 2026-12-16T14:18:43+00:00
calibration_id: `ax199-final-s1337-calib-v1-ba6f1114`

- Срез: `training/data/router_calib_v11dev.jsonl` (n=39, sha256 `ea19de4c5bb29c46…`); метки: {'abstain': 7, 'call': 32}.
- Хост замера: `roman-B550-GAMING-X-V2` (Linux-6.8.0-149-generic-x86_64-with-glibc2.39, cpu=12, loadavg=[12.41845703125, 38.06103515625, 45.68310546875]).
- Модель: `training/runs/ax199-final-s1337.pkl` sha256 `ba6f11149d038017…`, axiom `c4e5cad8`, транспорт `http` → `http://127.0.0.1:8793/generate`.
- Точность модели на срезе: 0.9487; abstain precision 1.000, recall 0.714.
- `noul_probability`: ECE **0.0522**, Brier 0.0511; `confidence`: ECE **0.051**, Brier 0.0511.
- Латентность на срезе: p50 731.9 мс, p95 1352.5 мс, max 1682.3 мс (n=39).

## Выбранные пороги

- θ (confidence): **0.5** — F1 0.0, precision 0.0, recall 0.0 (эскалация при confidence < θ).
- θ_noul: **0.5** — F1 0.8333, precision 1.0, recall 0.7143 (отказ при noul ≥ θ_noul).

## Reliability `noul_probability` (цель — ожидаемый отказ)

| bin | n | mean_p | mean_y | gap |
|---|---|---|---|---|
| 0.0–0.1 | 34 | 0.0003 | 0.0588 | 0.0585 |
| 0.1–0.2 | 0 | None | None | None |
| 0.2–0.3 | 0 | None | None | None |
| 0.3–0.4 | 0 | None | None | None |
| 0.4–0.5 | 0 | None | None | None |
| 0.5–0.6 | 0 | None | None | None |
| 0.6–0.7 | 0 | None | None | None |
| 0.7–0.8 | 0 | None | None | None |
| 0.8–0.9 | 0 | None | None | None |
| 0.9–1.0 | 5 | 0.9912 | 1.0 | 0.0088 |

## Reliability `confidence` (цель — корректность решения)

| bin | n | mean_p | mean_y | gap |
|---|---|---|---|---|
| 0.0–0.1 | 0 | None | None | None |
| 0.1–0.2 | 0 | None | None | None |
| 0.2–0.3 | 0 | None | None | None |
| 0.3–0.4 | 0 | None | None | None |
| 0.4–0.5 | 0 | None | None | None |
| 0.5–0.6 | 0 | None | None | None |
| 0.6–0.7 | 0 | None | None | None |
| 0.7–0.8 | 0 | None | None | None |
| 0.8–0.9 | 0 | None | None | None |
| 0.9–1.0 | 39 | 0.9998 | 0.9487 | 0.051 |

## Воспроизведение

```bash
python3 scripts/build_router_calib.py
python3 scripts/router_calibrate.py --data training/data/router_calib_v11dev.jsonl \
  --out training/results/router_calibration.json --report training/results/router_calibration.md
```

Ограничения: срез калибровки — dev-сплит после исключения пересечений с train/carve-out; выборка r2_call мала (n=39); цели ECE ≤ 0.05 из NFR-Q2 проверяются по факту.
