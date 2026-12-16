# Калибровка readout/порогов роутера

Обновлено: 2026-12-16T23:24:54+00:00
calibration_id: `ax199-hard1-s1337-calib-v1-f600bbb5`

- Срез: `training/data/router_holdout_v1test.jsonl` (n=47, sha256 `dcf1ee88754e31eb…`); метки: {'abstain': 10, 'call': 37}.
- Хост замера: `roman-B550-GAMING-X-V2` (Linux-6.8.0-149-generic-x86_64-with-glibc2.39, cpu=12, loadavg=[11.48876953125, 5.5537109375, 4.44091796875]).
- Модель: `training/runs/ax199-hard1-s1337.pkl` sha256 `f600bbb5afde01c8…`, axiom `c4e5cad8`, транспорт `http` → `http://127.0.0.1:8793/generate`.
- Точность модели на срезе: 0.8723; abstain precision 0.750, recall 0.600.
- `noul_probability`: ECE **0.1042**, Brier 0.0934; `confidence`: ECE **0.1144**, Brier 0.101.
- Латентность на срезе: p50 736.9 мс, p95 1003.5 мс, max 1066.2 мс (n=47).

## Выбранные пороги

- θ (confidence): **0.95** — F1 0.7273, precision 0.8, recall 0.6667 (эскалация при confidence < θ).
- θ_noul: **0.05** — F1 0.8696, precision 0.7692, recall 1.0 (отказ при noul ≥ θ_noul).

## Reliability `noul_probability` (цель — ожидаемый отказ)

| bin | n | mean_p | mean_y | gap |
|---|---|---|---|---|
| 0.0–0.1 | 36 | 0.0041 | 0.0556 | 0.0515 |
| 0.1–0.2 | 2 | 0.1309 | 0.5 | 0.3691 |
| 0.2–0.3 | 0 | None | None | None |
| 0.3–0.4 | 1 | 0.3347 | 1.0 | 0.6653 |
| 0.4–0.5 | 0 | None | None | None |
| 0.5–0.6 | 1 | 0.5624 | 1.0 | 0.4376 |
| 0.6–0.7 | 2 | 0.6167 | 0.5 | 0.1167 |
| 0.7–0.8 | 0 | None | None | None |
| 0.8–0.9 | 1 | 0.8748 | 0.0 | 0.8748 |
| 0.9–1.0 | 4 | 0.9758 | 1.0 | 0.0242 |

## Reliability `confidence` (цель — корректность решения)

| bin | n | mean_p | mean_y | gap |
|---|---|---|---|---|
| 0.0–0.1 | 0 | None | None | None |
| 0.1–0.2 | 0 | None | None | None |
| 0.2–0.3 | 0 | None | None | None |
| 0.3–0.4 | 0 | None | None | None |
| 0.4–0.5 | 0 | None | None | None |
| 0.5–0.6 | 0 | None | None | None |
| 0.6–0.7 | 1 | 0.6653 | 0.0 | 0.6653 |
| 0.7–0.8 | 1 | 0.7522 | 0.0 | 0.7522 |
| 0.8–0.9 | 1 | 0.8959 | 1.0 | 0.1041 |
| 0.9–1.0 | 44 | 0.9967 | 0.9091 | 0.0876 |

## Воспроизведение

```bash
python3 scripts/router_calibrate.py --data training/data/router_holdout_v1test.jsonl \
  --out training/results/router_calibration_holdout.json --report training/results/router_calibration_holdout.md
```

Ограничения: срез калибровки — dev-сплит после исключения пересечений с train/carve-out; выборка r2_call мала (n=47); цели ECE ≤ 0.05 из NFR-Q2 проверяются по факту.
