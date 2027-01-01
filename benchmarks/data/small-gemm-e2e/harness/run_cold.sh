#!/bin/bash
# run_cold.sh THREADS CPUS REPS "SPEC..." : REPS repetitions; in each, every
# spec once at n = 1 and once at n = 3, each a fresh process, in rotating order.
# A spec is ENGINE:BUILDDIR (gemm_cold) or npu (the NPU script, n = 1, n = 3
# and the three-MatMul graph). With GATE=1 (the shared i7) each process waits
# until other processes use < 30% CPU for 3 samples, and one that was disturbed
# while it ran (>= 30% in the samples around it) is run again, up to 5 times.
set -u
T=$1; CPUS=$2; REPS=$3; SPECS=$4
cd "$(dirname "$0")"
OUT=$PWD/results-cold/$(hostname)-$(date -u +%Y%m%dT%H%M%SZ); mkdir -p "$OUT"
{ echo "host=$(hostname) threads=$T cpus=$CPUS reps=$REPS specs=$SPECS gate=${GATE:-0}"; uname -a; lscpu | grep "Model name"; } > "$OUT/env.txt"
others() { top -bn2 -d0.5 -w 200 | awk '/^top -/{n++} n==2 && $1 ~ /^[0-9]+$/ && $12 != "gemm_cold" && $12 != "top" && $12 != "python3.12" {s+=$9} END{printf "%.0f\n", s}'; }
gate() { local ok=0 v; while (( ok < 3 )); do v=$(others); if (( v < 30 )); then ok=$((ok+1)); else ok=0; timeout 10 tail -f /dev/null; fi; done; }
one() {   # one process: $@ the command; its output goes to $OUT/runs.txt
  local tries=0
  while :; do
    [ "${GATE:-0}" = 1 ] && gate
    local o; o=$(MTL5_NUM_THREADS=$T OPENBLAS_NUM_THREADS=$T MKL_NUM_THREADS=$T MKL_DYNAMIC=FALSE MKL_THREADING_LAYER=GNU \
                 taskset -c "$CPUS" "$@" 2>/dev/null)
    if [ "${GATE:-0}" = 1 ] && (( $(others) >= 30 )) && (( tries < 5 )); then tries=$((tries+1)); echo "disturbed: $*" >> "$OUT/disturbed.txt"; continue; fi
    echo "$o" | sed "s/^/rep=$r spec=$spec /" >> "$OUT/runs.txt"; return
  done
}
for r in $(seq 1 "$REPS"); do
  for spec in $SPECS; do
    for n in 1 3; do
      if [ "$spec" = npu ]; then
        (cd npu && ADSP_LIBRARY_PATH=/usr/lib one ~/drone-bench-qnn-venv/bin/python run_npu_cold.py . --n $n)
      else
        one "./${spec#*:}/gemm_cold" --engine "${spec%%:*}" --n $n
      fi
    done
    [ "$spec" = npu ] && (cd npu && ADSP_LIBRARY_PATH=/usr/lib one ~/drone-bench-qnn-venv/bin/python run_npu_cold.py . --graph3)
  done
  SPECS="$(echo $SPECS | awk '{for(i=2;i<=NF;i++) printf "%s ", $i; print $1}')"   # rotate the order
done
echo "$OUT"
