#!/usr/bin/env bash
# On-node threading scaling for the #297 rollout: native 1->N scaling of every
# threaded kernel family, pinned to distinct PHYSICAL cores so the numbers
# reflect cores, not SMT siblings (the pitfall documented in
# docs/design/multicore-scaling-investigation.md).
#
# Suites (one CSV per family, backend column labelled "native-t<T>"):
#   gemm_rect  -- rectangular GEMM: the BLIS multi-loop (2D) grid            (#311)
#   lu/qr/chol -- dense factorizations                                       (#298,#300)
#   ewise      -- element-wise vector/matrix expression sweeps              (#312)
#   sparse     -- level-scheduled sparse triangular solves                  (#301-#309)
#
# This harness follows the run contract in docs/benchmarks/run-contract.md:
# preflight gates the session (before the build and again before measuring),
# runs are pinned, the CSVs go to a per-machine OUTDIR, and every sidecar
# records the machine state. It does not interleave (see run-contract.md).
#
# Environment:
#   OUTDIR       REQUIRED. Where the CSVs land, one directory PER MACHINE, e.g.
#                benchmarks/data/i7-12700k. There is no default: the CSVs are
#                named by family, not by machine, and this script deletes them
#                before writing, so a shared default overwrites another
#                machine's committed results (#439, #477).
#   BENCH_PCPUS  comma list of physical-core logical ids (one sibling per core),
#                longest first-T prefix is pinned. Default for an i7-12700K:
#                0,2,4,6,8,10,12,14. SET THIS TO MATCH YOUR TOPOLOGY
#                (see: lscpu -e=CPU,CORE,MAXMHZ).
#   THREADS      thread counts to sweep (default "1 2 4 8").
#   LAPACK_SIZES dense factor sizes (default 1024,2048,4096).
#   SPARSE_SIZES sparse 2-D grid sides (default 100,160 -- see the cost note
#                below before raising it).
#   BUILD        build dir (default build-scaling-297).
#   JOBS         build parallelism (default 4).
#   ALLOW_DIRTY=1  permit a dirty working tree (recorded as tree_git_dirty=1).
#
# Example:
#   OUTDIR=benchmarks/data/i7-12700k BENCH_PCPUS=0,2,4,6,8,10,12,14 \
#       THREADS="1 2 4 8" benchmarks/run_scaling_297.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$ROOT"

PCPUS="${BENCH_PCPUS:-0,2,4,6,8,10,12,14}"
THREADS="${THREADS:-1 2 4 8}"
LAPACK_SIZES="${LAPACK_SIZES:-1024,2048,4096}"
# Sparse grid sides. The cost is dominated by the UNTIMED factorization each
# case performs before the (millisecond) solves are measured, and it grows
# steeply. Measured whole-suite wall clock at T=1 on an i7-12700K, with the
# 3-D grid clamped (#322):
#
#     side 100    11 s
#     side 160     3 m 38 s
#     side 200     8 m 46 s
#     side 320    not measured; its 2-D case alone is n=102,400
#
# That is per thread count, and the factorization is serial, so every value in
# THREADS pays it again: this default is ~230 s x 4 = ~15 min, in proportion
# with the rest of this driver.
#
# The previous default of 200,320 did not complete: a T=1 run was killed after
# 3 h 28 min without finishing its first size (#321). #322 clamped the 3-D grid,
# which is what brought side 200 down to the 8 m 46 s above, but 200,320 is
# still far too slow for a four-thread-count sweep. Raise this deliberately.
SPARSE_SIZES="${SPARSE_SIZES:-100,160}"
BUILD="${BUILD:-build-scaling-297}"
if [ -z "${OUTDIR:-}" ]; then
    echo "OUTDIR is required: give this machine its own directory, e.g." >&2
    echo "  OUTDIR=benchmarks/data/<machine> $0" >&2
    echo "Existing machine directories:" >&2
    ls -d benchmarks/data/*/ 2>/dev/null | sed 's|^|  |' >&2
    exit 2
fi
DATA="$OUTDIR"
mkdir -p "$DATA"

IFS=',' read -r -a PCPU_ARR <<< "$PCPUS"

TMAX=0
for T in $THREADS; do
    if ! [ "$T" -ge 1 ] 2>/dev/null; then
        echo "THREADS: '$T' is not a positive integer" >&2; exit 2
    fi
    if (( T > ${#PCPU_ARR[@]} )); then
        echo "error: T=$T exceeds the ${#PCPU_ARR[@]} physical core(s) in BENCH_PCPUS ($PCPUS);" >&2
        echo "       add more cores to BENCH_PCPUS or reduce THREADS." >&2
        exit 2
    fi
    (( T > TMAX )) && TMAX=$T
done

# Gate the session (#442, #477). Called before the build, so a dirty tree or a
# competing compile fails in seconds, and again after it, because the build
# heats the machine and the state the measurements start in is the one the
# sidecars record.
preflight_gate() {
    local kv
    if ! kv=$("$SCRIPT_DIR/preflight.sh" --threads "$TMAX" --repo "$ROOT" \
                  --ignore-path "$DATA"); then
        echo "preflight failed -- not measuring. Fix the above, or set ALLOW_DIRTY=1" >&2
        echo "if you accept a dirty tree (it is then recorded as such)." >&2
        exit 1
    fi
    printf '%s\n' "$kv"
}
preflight_gate >/dev/null

# pcpus_for <T>: comma list of the first T physical-core ids.
pcpus_for() {
    local t="$1" out=""
    for ((i = 0; i < t && i < ${#PCPU_ARR[@]}; ++i)); do
        out="${out:+$out,}${PCPU_ARR[$i]}"
    done
    printf '%s' "$out"
}

echo "=== configure + build native-fast benchmarks ($BUILD) ==="
cmake -B "$BUILD" -DMTL5_BUILD_BENCHMARKS=ON -DCMAKE_BUILD_TYPE=Release \
    -DMTL5_NATIVE_FAST_GEMM=ON -DMTL5_WITH_HIGHWAY=ON -DMTL5_NATIVE_ARCH=ON >/dev/null
cmake --build "$BUILD" --target bench_all bench_sparse -j"${JOBS:-4}" >/dev/null

# run_native <csv-name> <binary> <bench-args...>: sweep THREADS, one process per
# T pinned to the first-T physical cores; concatenate into one per-suite CSV.
run_native() {
    local name="$1"; shift
    local bin="$1"; shift
    local out="$DATA/scaling_${name}.csv"; rm -f "$out" "$out.sysinfo"; local first=1
    for T in $THREADS; do
        local pin; pin="$(pcpus_for "$T")"
        local tmp; tmp="$(mktemp)"
        echo "  $name  T=$T  pinned to CPUs $pin"
        env MTL5_NUM_THREADS="$T" taskset -c "$pin" "$bin" "$@" \
            --label "native-t${T}" --csv "$tmp" >/dev/null
        if [[ $first -eq 1 ]]; then
            cat "$tmp" > "$out"; first=0
            # The binary writes <csv>.sysinfo; the per-T runs merge into one
            # CSV, so the first one's sidecar is kept and completed below.
            [[ -f "$tmp.sysinfo" ]] && mv "$tmp.sysinfo" "$out.sysinfo"
        else
            tail -n +2 "$tmp" >> "$out"
        fi
        rm -f "$tmp" "$tmp.sysinfo"
    done
    # The run's keys (#930): the machine's state, what ran, the thread counts
    # the CSV holds, and the cores they were pinned to.
    if [[ -f "$out.sysinfo" ]]; then
        printf '%s\n' "$PREFLIGHT_KV" >> "$out.sysinfo"
        SIDECARS+=("$out.sysinfo")
        sidecar_put "$out.sysinfo" "pool_size=$(echo $THREADS | tr ' ' ',')" "label=native"
        printf 'harness_pinned_cpus=%s\nharness_interleaved=0\n' "$PCPUS" >> "$out.sysinfo"
        sidecar_finish "$out.sysinfo" "benchmark=$(basename "$bin")" "class=${BENCH_CLASS:-scaling $name}" \
                       "bench_cpus=$PCPUS" "harness=run_scaling_297.sh" || SIDECAR_FAIL=1
    else
        echo "  $out.sysinfo was not written" >&2; SIDECAR_FAIL=1
    fi
    echo "  -> $out"
}

BA="$BUILD/benchmarks/bench_all"
BS="$BUILD/benchmarks/bench_sparse"
# Gate again now the build is done; this record is the one the sidecars carry.
PREFLIGHT_KV=$(preflight_gate)
. "$SCRIPT_DIR/sidecar.sh"
SIDECAR_FAIL=0
SIDECARS=()

echo "=== gemm-rect (multi-loop 2D grid) ==="
run_native gemm_rect "$BA" --suite gemm-rect
echo "=== dense factorizations (lu / qr / cholesky) ==="
run_native lu   "$BA" --suite lu       --lapack-sizes "$LAPACK_SIZES"
run_native qr   "$BA" --suite qr       --lapack-sizes "$LAPACK_SIZES"
run_native chol "$BA" --suite cholesky --lapack-sizes "$LAPACK_SIZES"
echo "=== element-wise sweeps ==="
run_native ewise "$BA" --suite ewise
echo "=== sparse triangular solves (level-scheduled) ==="
run_native sparse "$BS" --sizes "$SPARSE_SIZES"

# The temperature the run ended at, in every sidecar. A failed read is recorded
# as unavailable, never left out.
if ! AFTER_KV=$("$SCRIPT_DIR/preflight.sh" --phase after); then
    echo "WARNING: postflight thermal read failed; recording thermal_after_c=unavailable." >&2
    AFTER_KV="thermal_after_c=unavailable"
fi
case "$AFTER_KV" in
    *thermal_after_c=*) ;;
    *) AFTER_KV="thermal_after_c=unavailable" ;;
esac
for s in "${SIDECARS[@]}"; do
    printf '%s\n' "$AFTER_KV" >> "$s"
done

if [[ "$SIDECAR_FAIL" != 0 ]]; then
    echo "run_scaling_297.sh: a sidecar lacks required keys (above); do not commit it as is" >&2
    exit 1
fi
echo
echo "Done. Analyze with:"
echo "  ./benchmarks/analyze_scaling.py $DATA/scaling_*.csv --plot $DATA/scaling_297.png"
echo "  (add --op <substr> to focus one family, e.g. --op ewise or --op snlu)"
