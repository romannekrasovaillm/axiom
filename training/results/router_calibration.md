# Калибровка readout/порогов роутера

Обновлено: 2026-12-16T23:24:20+00:00
calibration_id: `ax199-hard1-s1337-calib-v1-f600bbb5`

- Срез: `training/data/router_calib_v11dev.jsonl` (n=39, sha256 `ea19de4c5bb29c46…`); метки: {'abstain': 7, 'call': 32}.
- Хост замера: `roman-B550-GAMING-X-V2` (Linux-6.8.0-149-generic-x86_64-with-glibc2.39, cpu=12, loadavg=[8.32275390625, 4.37939453125, 4.0380859375]).
- Модель: `training/runs/ax199-hard1-s1337.pkl` sha256 `f600bbb5afde01c8…`, axiom `c4e5cad8`, транспорт `http` → `http://127.0.0.1:8793/generate`.
- Точность модели на срезе: 0.8974; abstain precision 1.000, recall 0.429.
- `noul_probability`: ECE **0.1046**, Brier 0.0916; `confidence`: ECE **0.0949**, Brier 0.0897.
- Латентность на срезе: p50 479.0 мс, p95 537.4 мс, max 540.5 мс (n=39).

## Выбранные пороги

- θ (confidence): **0.75** — F1 0.4, precision 1.0, recall 0.25 (эскалация при confidence < θ).
- θ_noul: **0.25** — F1 0.7273, precision 1.0, recall 0.5714 (отказ при noul ≥ θ_noul).

## Reliability `noul_probability` (цель — ожидаемый отказ)

| bin | n | mean_p | mean_y | gap |
|---|---|---|---|---|
| 0.0–0.1 | 35 | 0.0011 | 0.0857 | 0.0846 |
| 0.1–0.2 | 0 | None | None | None |
| 0.2–0.3 | 1 | 0.2613 | 1.0 | 0.7387 |
| 0.3–0.4 | 0 | None | None | None |
| 0.4–0.5 | 0 | None | None | None |
| 0.5–0.6 | 0 | None | None | None |
| 0.6–0.7 | 0 | None | None | None |
| 0.7–0.8 | 1 | 0.78 | 1.0 | 0.22 |
| 0.8–0.9 | 1 | 0.8415 | 1.0 | 0.1585 |
| 0.9–1.0 | 1 | 0.9992 | 1.0 | 0.0008 |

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
| 0.7–0.8 | 1 | 0.7387 | 0.0 | 0.7387 |
| 0.8–0.9 | 0 | None | None | None |
| 0.9–1.0 | 38 | 0.999 | 0.9211 | 0.0779 |

## Воспроизведение

```bash
python3 scripts/router_calibrate.py --data training/data/router_calib_v11dev.jsonl \
  --out training/results/router_calibration.json --report training/results/router_calibration.md
```

Ограничения: срез калибровки — dev-сплит после исключения пересечений с train/carve-out; выборка r2_call мала (n=39); цели ECE ≤ 0.05 из NFR-Q2 проверяются по факту.
