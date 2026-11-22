#!/bin/bash
# S0b — прогон tools/check_eval_leak.py: каждый шард отдельным процессом (полный поток, без выборок)
set -u
cd /home/roman/axiom
OUT=.scratch/pipeline-v6/leak
EV=""
for f in /home/roman/gb10-shared/datasets/eval-v4/static/d{1,2,3,4}.jsonl \
         /home/roman/gb10-shared/datasets/eval-v4/temporal/d{1,2,3,4}.jsonl; do
  EV="$EV --eval $f"
done
run_one() {
  src="$1"
  base=$(basename "$src" .jsonl.zst)
  python3 tools/check_eval_leak.py $EV --source "$src" --quiet \
      --json "$OUT/$base.json" > "$OUT/$base.log" 2>&1
  echo "$? $base" >> "$OUT/exitcodes.txt"
}
export -f run_one
export OUT EV
ls /home/roman/gb10-shared/datasets/domain-purged-v1/*.jsonl.zst \
   /home/roman/gb10-shared/datasets/ru-external-v1/*.jsonl.zst \
 | xargs -P 8 -I{} bash -c 'run_one "$@"' _ {}
