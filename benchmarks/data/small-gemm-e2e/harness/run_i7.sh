#!/bin/bash
# The i7 session, gated: other processes < 30% CPU 3 samples running before the
# start, sampled during it; a session they disturbed (>= 30%) is discarded and retried.
set -u
cd ~/gemm-e2e
T=8; CPUS=0,2,4,6,8,10,12,14; ROUNDS=3; REPS=300
others() { top -bn2 -d1 -w 200 | awk '/^top -/{n++} n==2 && $1 ~ /^[0-9]+$/ && $12 != "gemm_e2e" && $12 != "top" {s+=$9} END{printf "%.0f\n", s}'; }
for attempt in $(seq 1 30); do
  ok=0; while (( ok < 3 )); do v=$(others); if (( v < 30 )); then ok=$((ok+1)); else ok=0; echo "gate: others ${v}%"; timeout 20 tail -f /dev/null; fi; done
  OUT=results/$(hostname)-$(date -u +%Y%m%dT%H%M%SZ); mkdir -p "$OUT"
  { echo "host=$(hostname) threads=$T cpus=$CPUS rounds=$ROUNDS reps=$REPS attempt=$attempt"; lscpu | grep "Model name"; } > "$OUT/env.txt"
  ( while :; do echo "$(date +%T) $(others)"; done ) > "$OUT/others.log" &
  SP=$!
  for r in $(seq 1 $ROUNDS); do
    IFS=, read -ra SPECLIST <<< "${SPECS:-host build-ob,cblas build-ob,cblas build-mkl}"
    for spec in "${SPECLIST[@]}"; do
      set -- $spec
      MTL5_NUM_THREADS=$T OPENBLAS_NUM_THREADS=$T MKL_NUM_THREADS=$T MKL_DYNAMIC=FALSE MKL_THREADING_LAYER=GNU taskset -c $CPUS \
        ./$2/gemm_e2e --reps $REPS --only $1 > "$OUT/$1-${2#build-}-r$r.txt" 2>&1
    done
  done
  kill $SP; wait $SP 2>/dev/null
  max=$(awk '{if ($2>m) m=$2} END{print m+0}' "$OUT/others.log")
  echo "attempt $attempt: others max ${max}% -> $OUT"
  if (( max < 30 )); then echo done; exit 0; fi
  mv "$OUT" "$OUT-disturbed"
done
echo "gave up"; exit 1
