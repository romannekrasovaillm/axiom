#!/usr/bin/env bash
# Оценка SFT-прогона: ax_eval (think снят перед verify) → слайсы против правил и одной модели базы → вердикт по
# предрегистрированным в ADR-019 (обновление 15.12) порогам go / tune / stop.
#   ./eval_abstain_seed.sh <run-name> [baseline-run=ax199-sft-1337] [out=ax199_abstain_<run>]
#   run/baseline — имена прогонов training/runs/<name>.pkl и <name>-thinkeval.json
set -euo pipefail
RUN="${1:?run-name}"; BASE="${2:-ax199-sft-1337}"; OUT="${3:-ax199_abstain_${RUN#ax199-abstain-}}"
cd "$(dirname "$0")/.."
NV=$(ls -d /home/roman/miniconda3/lib/python3.*/site-packages/nvidia | head -1)
LDLP=""; for d in "$NV"/*/lib "$NV"/*/lib64; do [ -d "$d" ] && LDLP="$LDLP:$d"; done; LDLP="${LDLP#:}"
# PREFILL=1 → thinking выключен префиллом пустого <think> (Qwen3 enable_thinking=False); прогоны/база получают суффикс -prefill
PARG=(); RUNB="$RUN"; BASEB="$BASE"
if [ "${PREFILL:-0}" = 1 ]; then PARG=(--prefill $'<think>\n\n</think>\n'); RUNB="$RUN-prefill"; BASEB="$BASE-prefill"; fi
if [ ! -f "training/runs/${RUNB}-thinkeval.json" ]; then
  while nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q .; do echo "GPU занята, жду"; sleep 60; done
  LD_LIBRARY_PATH="$LDLP" /home/roman/venv-axiom-0112cpu-py312/bin/python training/ax_eval.py --pkl "training/runs/${RUN}.pkl" "${PARG[@]}" 2>&1 | grep -v "^E1215\|^W1215\|^I1215"
fi
python3 training/ax199_slices_3seed.py --runs "$RUNB" --baseline "$BASEB" --out "$OUT" > /dev/null
python3 - "training/results/${OUT}.json" "$RUNB" <<'EOF'
import json, sys
d = json.load(open(sys.argv[1])); S = {s["slice"]: s for s in d["slices"]}
g = lambda k: S[k]["model_seeds"][0].split("/")[0]
n = lambda k: S[k]["n"]
ab = int(g("carve-out/r2/abstain_plain")) + int(g("carve-out/r2/abstain_hard"))
hard, hard_n = int(g("carve-out/r2/hard (paraphrase+distractor)")), n("carve-out/r2/hard (paraphrase+distractor)")
traj = int(g("carve-out/r2/traj-step")); tc = int(g("carve-out/r2_call")) - ab; allc = int(g("carve-out (131, non-dns)"))
r4 = int(g("carve-out/r4_findings").split("/")[0]); r9 = int(g("carve-out/r9_contract").split("/")[0])
# гарды r4/r9 добавлены 15.12 после TUNE-1 (r4 0/16 прошло под старые критерии) — пробел предрегистрации, закрыт явно
ok = ab >= 14 and hard >= 31 and traj >= 16 and tc >= 64 and allc >= 89 and r4 >= 8 and r9 >= 14
v = "GO" if ok else ("TUNE" if ab >= 9 else "STOP")
print(f"{sys.argv[2]}: abstain {ab}/18 | hard {hard}/{hard_n} | traj-step {traj}/18 | r2 tool-call {tc}/82 | r4 {r4}/16 | r9 {r9}/15 | carve-out {allc}/131 → {v}")
for k in ("carve-out/r2/abstain_plain", "carve-out/r2/abstain_hard", "carve-out/r2/abstain_v1", "carve-out/r2/paraphrase_v1.1",
          "carve-out/r2/distractor", "carve-out/r2/traj-step", "carve-out/r2/paraphrase_v1", "carve-out/r2/lint", "carve-out/r2/registry",
          "carve-out/r2/r2_v1_other", "carve-out/r4_findings", "carve-out/r9_contract"):
    if k not in S: continue
    s = S[k]; print(f"   {k:36s} {s['model_seeds'][0]:>15s}  base {s['vs_base']['base_seeds'][0]:>15s}  Δ {s['vs_base']['diff_mean_pp']:+5.1f}")
EOF
