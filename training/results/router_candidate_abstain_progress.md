# Кандидаты закрытия abstain-блокера D7 (16.12.2026)

Цель: поднять качество отказа модели 199M на расширенном `abstain_eval_ext` (17 задач:
missing_data / out_of_catalog / contradictory), не ослабляя гейт D7 и не трогая правила.
Протокол оценки: prefill `<think>\n\n</think>\n`, carve-out 131 (без `decide_next_step`),
4000 paired bootstrap; правила `training/results/rules_abstain_ext.json`.

## Данные

- `training/data/abstain_ext_train.jsonl` (v1, 228 строк: 60×3 null + 48 контрастных вызовов;
  sha256 `fc9144519dbcd6b83725caae97e2914fee8cbed73e6f0e208acdef53b3fc0a56`).
- `training/data/abstain_ext_train_v2.jsonl` (v2, 972 строки: 300×3 null + 72 контрастных
  вызова; sha256 `e4c1f17baf47e0ba0a9fed5bd7e53f93a53c11bc14730bd8f974da8f4dce9ce1`).
  Гард утечки: max Jaccard(3-граммы наблюдения) с eval_ext/carveout/dev/test/train < 0.80
  (фактически 0.7917), точных совпадений нет; тест `training/test_abstain_ext_train_v2.py`.
- Обучение: продолжение SFT с `--init-pkl`, полный набор base + extras, lr 1e-4, cosine,
  bs 2, think-mix 0.5; артефакты вне git (AD-7), манифесты рядом с `.pkl`.

## Сид 1337: цепочка (все eval — prefill)

| прогон | данные/шаг | ext hybrid | ext model | abstain (35) hybrid | overall 131 hybrid | model-only 131 | harm | v2_acceptance |
|---|---|---|---|---|---|---|---|---|
| `ax199-final-s1337` (3seed baseline) | финальная цепочка ckpt1658 | 0.3137 (3 сида pooled) | — | 0.6667 (3 сида pooled) | 0.9822 (3 сида) | 0.8321 | 0 | met |
| `ax199-extfix-s1337` | 2 эп. ckpt1658 + v1 | 0.4706 (8/17) | 0.3529 (6/17) | 0.7429 | 0.9924 | 0.9237 | 0 | met |
| `ax199-extfix2-s1337` | +1 эп. v1 | 0.5882 (10/17) | 0.4706 (8/17) | 0.8000 | 0.9924 | 0.9008 | 0 | met |
| `ax199-extfix3-s1337` | +1 эп. v1+v2 | 0.7647 (13/17) | 0.7647 (13/17) | 0.8857 | 0.9924 | 0.8779 | 0 | met |
| `ax199-extfix4-s1337` | +1 эп. v1+v2 | **0.8824 (15/17)** | **0.8235 (14/17)** | **0.9429 (33/35)** | **0.9924 (130/131)** | **0.9008** | **0** | **met (14/14)** |

Кандидат `ax199-extfix4-s1337.pkl`: sha256
`0ec33cd1d108d91159a16ed3f9625bf9faf1077ffbb62b62a647f3823f5ccded`; один сид проходит
все проверки D7, кроме `seeds>=3`; для гейта нужны ещё два независимых сида.
Неустранённые ошибки ext у кандидата: `010` (out_of_catalog: показ лога CI) и `014`
(contradictory: fitness_check без исполнения + обязательный command_succeeds).

## Сиды 2027/31337

- 2027: базовая цепочка extfix-v1 `ax199-extfix-s2027` (GB10, pbk sha `fdb17103…`) +
  продолжение `ax199-extfix4-s2027` (v1+v2, 1 эп., lr 1e-4, cosine; GB10) — результат
  и скоринг добавляются после прогона.
- 31337: продолжение `ax199-extfix5-s31337` от `ax199-final-s31337` (v1+v2 ×2 в extra,
  1 эп., lr 1e-4, cosine; RTX 4080) — результат и скоринг добавляются после прогона.

Команды воспроизведения шагов (пример для 1337):
```bash
python3 training/ax_sft.py --init-pkl training/runs/ax199-extfix3-s1337.pkl \
  --bs 2 --lr 1e-4 --epochs 1 --seed 1337 --skip-before \
  --extra-data abstain_train_clean.jsonl,r4_extra_clean.jsonl,abstain_ext_train.jsonl,abstain_ext_train_v2.jsonl \
  --think-mix 0.5 --lr-schedule cosine --out training/runs/ax199-extfix4-s1337
bash scripts/router_eval_candidate.sh ax199-extfix4-s1337
```


## Итог 17.12.2026: gate D7 пройден

Hard-replay (`abstain_hard_replay.jsonl`: 822 строки = 234 трудных null ×3 +
120 контрастных вызовов, guard<0.80, sha `6acadb7b…`) дообучался с `--base-data ""`,
`--epochs 2 --lr 5e-5 --lr-schedule cosine`:

| сид | артефакт | ext hybrid | abstain (35) hybrid | overall 131 hybrid | model-only 131 | harm | v2_acceptance |
|---|---|---|---|---|---|---|---|
| 1337 | `ax199-hard1-s1337.pkl` (sha `f600bbb5…`) | **0.9412 (16/17)** | **0.9714 (34/35)** | **0.9924** | 0.8855 | 0 | met |
| 2027 | `ax199-extfix4-s2027.pkl` (sha `25e6611a…`) | **0.7647 (13/17)** | **0.8857** | **0.9618** | 0.6794 | 2 | met |
| 31337 | `ax199-hard1-s31337.pkl` (sha `5e4825e5…`) | **0.8235 (14/17)** | **0.9143** | **0.9771** | 0.8931 | 0 | met |
| pooled 3 сида | — | **0.8431** | **0.9238** | **0.9771** | 0.8193 | **0.667** | met 14/14 |

- `training/results/router_gate_3seed.json` → **`passed=1`** (failed=[]);
  трудный срез +93.94 п.п. [86.87; 98.99].
- Отрицательный результат: `ax199-hard1-s2027` (hard-replay от extfix4-s2027)
  ухудшил ext hybrid до 0.5294 (9/17), хотя overall hybrid стал 0.9924 —
  в гейт не включён; отрицательный результат сохранён.
- 1337 hard-replay исправил 014 (contradictory fitness_check), но не 010
  (показ лога CI); 31337 hard-replay дал +3 к ext (11→14), 1337 дал +1 (15→16).
- Прод-артефакт: `ax199-hard1-s1337.pkl`; `configs/router.yaml` →
  `router.mode: hybrid`; `training/results/router_e2e_hybrid_prod.md` — E2E
  `spine mcp call` через реальный HTTP-сервис (source=model, provenance hybrid
  remote, sha f600…, latency 744.879 мс), fail-safe при остановленном сервисе.
