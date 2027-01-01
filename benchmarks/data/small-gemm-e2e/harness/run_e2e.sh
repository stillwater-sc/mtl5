#!/bin/bash
# run_e2e.sh THREADS CPULIST ROUNDS [REPS]: each engine in its own process,
# pinned to CPULIST, ROUNDS times, into results/<host>-<date>/.
set -u
T=$1; CPUS=$2; ROUNDS=$3; REPS=${4:-300}
cd "$(dirname "$0")"
OUT=results/$(hostname)-$(date -u +%Y%m%dT%H%M%SZ); mkdir -p "$OUT"
{ echo "host=$(hostname) threads=$T cpus=$CPUS rounds=$ROUNDS reps=$REPS"; uname -a; lscpu | grep -E "Model name"; } > "$OUT/env.txt"
[ -r /sys/devices/platform/gpu.0/devfreq ] && nvpmodel -q 2>/dev/null >> "$OUT/env.txt"
for r in $(seq 1 "$ROUNDS"); do
  for e in device host cblas; do
    MTL5_NUM_THREADS=$T OPENBLAS_NUM_THREADS=$T MKL_NUM_THREADS=$T taskset -c "$CPUS" \
      ./build/gemm_e2e --reps "$REPS" --only $e > "$OUT/$e-r$r.txt" 2>&1
  done
  if [ -f npu/mm1.onnx ]; then
    (cd npu && ADSP_LIBRARY_PATH=/usr/lib ~/drone-bench-qnn-venv/bin/python run_npu.py . "$REPS" 2>&1 | grep -E "^npu" > "../$OUT/npu-r$r.txt")
  fi
done
echo "$OUT"
