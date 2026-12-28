#!/bin/bash
# Train the floating-point and the integer-gated model for one seed, side by side on one GPU,
# then run the 8-bit state check on both. Matches the 2B-token runs of the paper.
# usage: DATA=/path/to/tokens bash code/run_pair.sh <seed> [tokens, default 2e9]
set -e
s=${1:?seed}; TOK=${2:-2e9}; DATA=${DATA:-/data}; OUT=${OUT:-results-run}
mkdir -p "$OUT" logs
for k in fla_kda fla_kda_igBc; do
  python code/train_gpu.py --kind $k --lr 1e-3 --seed $s --tokens $TOK --bs 16 --T 1024 \
      --out "$OUT" --data "$DATA" --compile 0 > logs/train-$k-s$s.log 2>&1 &
done
wait
for k in fla_kda fla_kda_igBc; do
  t=$k-d768L12-lr0.001-s$s
  DATA="$DATA" FMTS=fp32,int8-had OUT="$OUT/quant_$t.json" python code/quant_long.py "$OUT/$t.pt" > logs/int8-$k-s$s.log 2>&1
done
