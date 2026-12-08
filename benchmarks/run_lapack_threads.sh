#!/usr/bin/env bash
# Thread scaling of a vendor LAPACK's factorizations on a Linux machine
# (issue 1063); the counterpart of run_lapack_threads.ps1, for a build tree that
# already has bench_lapack_threads (MTL5_WITH_BLAS=ON, MTL5_WITH_LAPACK=ON).
#
# Runs the binary once, pinned to $CPUS with taskset, with every library's
# thread variable at the largest --threads value (the sweep lowers it in the
# process), and completes the CSV's sidecar with the preflight record and the
# run's keys. Preflight's gates are enforced: a failed one stops the run before
# it measures, unless NO_GATE=1, which records them as report-only.
#
# Environment:
#   BUILD    the build tree (required)
#   CPUS     taskset list, e.g. 0,2,4,6,8,10,12,14 (default: unpinned)
#   LABEL    the run's label (default: <vendor>-pinned, or -unpinned)
#   OUT      results directory (default: build-lapack-threads/<host>-<UTC time>)
#   NO_GATE  1: record preflight's gates without enforcing them
#   BENCH_MACHINE, CLOCK_POLICY   as in benchmarks/sidecar.sh
# Extra arguments go to the binary (--ops, --sizes, --threads, --reps, --min-time).
#
# Usage:
#   BUILD=build-openblas CPUS=0,2,4,6,8,10,12,14 BENCH_MACHINE=i7-12700k \
#       benchmarks/run_lapack_threads.sh --sizes 256,512,1024,2048 --threads 1,2,4,8
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
. "$SCRIPT_DIR/sidecar.sh"

[ -n "${BUILD:-}" ] || { echo "run_lapack_threads.sh: set BUILD to a build tree" >&2; exit 2; }
EXE="$BUILD/benchmarks/bench_lapack_threads"
[ -x "$EXE" ] || { echo "run_lapack_threads.sh: no $EXE (build the bench_lapack_threads target)" >&2; exit 2; }

tmax=8
args=("$@")
for ((i = 0; i + 1 < ${#args[@]}; i++)); do
    if [ "${args[i]}" = "--threads" ]; then
        tmax=$(tr ',' '\n' <<<"${args[i+1]}" | sort -n | tail -1)
    fi
done

OUT="${OUT:-$ROOT/build-lapack-threads/$(hostname)-$(date -u +%Y%m%dT%H%M%SZ)}"
mkdir -p "$OUT"
for v in OPENBLAS_NUM_THREADS MKL_NUM_THREADS BLIS_NUM_THREADS OMP_NUM_THREADS; do
    export "$v=$tmax"
done

pin=()
cpus=unpinned
if [ -n "${CPUS:-}" ]; then pin=(taskset -c "$CPUS"); cpus=$CPUS; fi
arm=$([ -n "${CPUS:-}" ] && echo pinned || echo unpinned)
vendor=$("$EXE" --ops gemm --sizes 8 --threads "$tmax" --reps 1 --min-time 0 | sed -n 's/^vendor=\([^ ]*\).*/\1/p')
label="${LABEL:-$vendor-$arm}"
csv="$OUT/$label.csv"
rm -f "$csv" "$csv.sysinfo"

gate=()
[ "${NO_GATE:-0}" = 1 ] && gate=(--report-only)
if ! preflight=$("${pin[@]}" "$SCRIPT_DIR/preflight.sh" --threads "$tmax" --repo "$ROOT" "${gate[@]}" --ignore-path "$OUT"); then
    echo "run_lapack_threads.sh: preflight failed (above), not measured; NO_GATE=1 measures and records it" >&2
    exit 1
fi
"${pin[@]}" "$EXE" "$@" --label "$label" --csv "$csv" | tee "$OUT/$label.txt"
printf '%s\n' "$preflight" >> "$csv.sysinfo"
sidecar_set "$csv.sysinfo" "arm=$arm"
sidecar_finish "$csv.sysinfo" benchmark=bench_lapack_threads class=sweep "bench_cpus=$cpus"
echo "results: $OUT"
