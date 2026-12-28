#!/usr/bin/env bash
# Characterize this machine with mtl5_bench: the one command (#721 M2).
#
#   git clone https://github.com/stillwater-sc/mtl5 && cd mtl5
#   benchmarks/platform.sh
#
# What it does, in order:
#   1. preflight.sh gates the session (dirty tree, competing load, governor,
#      thermals) and records the machine state. A failed gate stops here, before
#      ten minutes of building. --no-gate records without gating (CI, or a first
#      look at a machine), and says so in the data.
#   2. Configures and builds mtl5_bench once per VARIANT, each in its own clean
#      build directory -- the build is the backend (benchmarks/README.md):
#        native       generic C++, no SIMD library
#        native-fast  Highway SIMD + MTL5's blocked GEMM, -march=native where
#                     that is safe (not on SVE hardware: #720; not on macOS)
#        blas         system BLAS/LAPACK, if CMake finds one (else skipped), plus
#                     the CHOLMOD and MKL PARDISO reference entries where found (#810)
#      Every variant is built before any is measured, so no measurement runs on
#      a machine still hot from compiling the next one.
#   3. preflight again, after the builds: the temperature that matters is the
#      one the measurements start at.
#   4. Runs every variant at every thread count, writing per run:
#        <variant>-t<T>.json + .sysinfo   (results + provenance, machine state
#                                          appended from preflight)
#        <variant>-t<T>.md                (capability card)
#      and summary.md, all the cards in one file, ready for
#      docs/benchmarks/systems.md.
#
# Options:
#   --class small|medium|large   problem sizes (default: medium)
#   --variants LIST              comma list (default: native,native-fast,blas;
#                                blas is skipped if no BLAS is found). The
#                                device variants cuda, metal, hip and vulkan (#1034)
#                                are never a default: each builds its backend
#                                plus the system BLAS/LAPACK when found, and
#                                runs only the `accel` entries, the device
#                                against the host at several sizes. The `cpu`
#                                variant (issue 1034) runs those entries' host
#                                rows alone, on a machine with no GPU runtime:
#                                the reference for other machines' GPUs
#   --threads LIST               comma list of thread counts (default: 1 and
#                                the number of online CPUs)
#   --jobs N                     parallel compile jobs (default: half the CPUs,
#                                at least 1 -- template-heavy translation units
#                                exhaust memory on small boards before CPUs)
#   --out DIR                    results directory (default:
#                                build-platform/results/<host>-<UTC time>)
#   --machine NAME               machine name for the cards (default: the
#                                device-tree board model on ARM boards, else
#                                the CPU brand)
#   --cpus LIST                  pin the measurements (#737): a run at T threads
#                                gets CPU affinity to the first T CPUs of LIST
#                                (taskset -c; Linux only). LIST is comma-separated
#                                CPU ids or ranges ("0,2,4,6" or "0-3"), one per
#                                core to measure, in the order threads should take
#                                them. The builds are not pinned. Each run's
#                                sidecar records bench_cpus=. Without --cpus the
#                                runs are unpinned, recorded as
#                                bench_cpus=unpinned, and a machine with SMT or
#                                mixed core types gets a warning: its threads may
#                                land on siblings or little cores.
#   --clock-policy TEXT          the clock policy the caller applied, recorded
#                                in every sidecar as clock_policy= (the machine
#                                profiles in benchmarks/machines/*-platform.sh
#                                set it)
#   --arch FLAGS                 the native-fast and blas builds' arch flags in place of
#                                -march=native (MTL5_NATIVE_ARCH_FLAGS), for a
#                                compiler that under-detects the host: GCC 13
#                                resolves -march=native to baseline Armv8.0-a on
#                                the Ventuno Q (#806). Also applies where
#                                -march=native is otherwise skipped (SVE, macOS):
#                                an explicit flag is the operator's decision.
#   --no-gate                    record the machine state but never stop on it
#
# Exit: 0 if every run passed every check; 1 if a gate, a build or a check
# failed; 2 on a usage error.
#
# Portable to bash 3.2 (macOS's /bin/bash): no mapfile, no associative arrays,
# and every expansion of a possibly-empty array is guarded, because 3.2 treats
# "${empty[@]}" as an unbound variable under set -u.
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

ncpu=$(getconf _NPROCESSORS_ONLN 2>/dev/null || nproc 2>/dev/null || echo 1)
CLASS=medium
VARIANTS="native,native-fast,blas"
THREADS=""
JOBS=$(( ncpu / 2 > 0 ? ncpu / 2 : 1 ))
OUT=""
MACHINE=""
GATE=1
CPUS=""
CLOCK_POLICY=""
ARCH=""

need_value() { [ "$2" -ge 2 ] || { echo "platform.sh: $1 requires a value" >&2; exit 2; }; }
while [ $# -gt 0 ]; do
    case "$1" in
        --class)    need_value "$1" $#; CLASS=$2; shift 2 ;;
        --variants) need_value "$1" $#; VARIANTS=$2; shift 2 ;;
        --threads)  need_value "$1" $#; THREADS=$2; shift 2 ;;
        --jobs)     need_value "$1" $#; JOBS=$2; shift 2 ;;
        --out)      need_value "$1" $#; OUT=$2; shift 2 ;;
        --machine)  need_value "$1" $#; MACHINE=$2; shift 2 ;;
        --cpus)     need_value "$1" $#; CPUS=$2; shift 2 ;;
        --clock-policy) need_value "$1" $#; CLOCK_POLICY=$2; shift 2 ;;
        --arch)     need_value "$1" $#; ARCH=$2; shift 2 ;;
        --no-gate)  GATE=0; shift ;;
        -h|--help)  sed -n '2,/^set -uo/p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//; /^set -uo/d'; exit 0 ;;
        *) echo "platform.sh: unknown argument '$1'" >&2; exit 2 ;;
    esac
done
case "$CLASS" in small|medium|large) ;; *) echo "platform.sh: --class must be small, medium or large" >&2; exit 2 ;; esac
case "$JOBS" in ''|*[!0-9]*) echo "platform.sh: --jobs must be a number" >&2; exit 2 ;; esac
[ -n "$THREADS" ] || { THREADS=1; [ "$ncpu" -gt 1 ] && THREADS="1,$ncpu"; }
IFS=',' read -r -a THREAD_LIST <<< "$THREADS"
IFS=',' read -r -a VARIANT_LIST <<< "$VARIANTS"
max_threads=1
for t in "${THREAD_LIST[@]}"; do
    case "$t" in ''|*[!0-9]*|0) echo "platform.sh: bad thread count '$t'" >&2; exit 2 ;; esac
    [ "$t" -gt "$max_threads" ] && max_threads=$t
done
# Ascending and de-duplicated: the 1-thread run, when requested, comes first,
# so every later run has this session's baseline to compare against.
THREAD_LIST=($(printf '%s\n' "${THREAD_LIST[@]}" | sort -n -u))
for v in "${VARIANT_LIST[@]}"; do
    case "$v" in native|native-fast|blas|cpu|cuda|metal|hip|vulkan) ;; *) echo "platform.sh: unknown variant '$v'" >&2; exit 2 ;; esac
done

# -- CPU pinning (#737) -----------------------------------------------------------
# CPU_LIST: the --cpus ids, expanded and in order. pin_prefix T prints the first
# T of them as a taskset list.
CPU_LIST=()
if [ -n "$CPUS" ]; then
    [ "$(uname -s)" = Linux ] || { echo "platform.sh: --cpus needs Linux (taskset)" >&2; exit 2; }
    command -v taskset >/dev/null 2>&1 || { echo "platform.sh: --cpus needs taskset (util-linux)" >&2; exit 2; }
    IFS=',' read -r -a cpu_items <<< "$CPUS"
    for item in "${cpu_items[@]}"; do
        case "$item" in
            *[!0-9-]*|''|-*|*-) echo "platform.sh: bad --cpus item '$item'" >&2; exit 2 ;;
            *-*) lo=${item%-*}; hi=${item#*-}
                 [ "$lo" -le "$hi" ] || { echo "platform.sh: bad --cpus range '$item'" >&2; exit 2; }
                 c=$lo; while [ "$c" -le "$hi" ]; do CPU_LIST+=("$c"); c=$((c + 1)); done ;;
            *) CPU_LIST+=("$item") ;;
        esac
    done
    dups=$(printf '%s\n' "${CPU_LIST[@]}" | sort -n | uniq -d | tr '\n' ' ')
    if [ -n "$dups" ]; then
        # Affinity is a set: "0,0" pins a 2-thread run to one CPU.
        echo "platform.sh: --cpus repeats CPU(s) $dups" >&2; exit 2
    fi
    for c in "${CPU_LIST[@]}"; do
        if [ -r "/sys/devices/system/cpu/cpu$c/online" ] && [ "$(cat "/sys/devices/system/cpu/cpu$c/online")" != 1 ]; then
            echo "platform.sh: --cpus names cpu$c, which is offline" >&2; exit 2
        fi
        [ -d "/sys/devices/system/cpu/cpu$c" ] || { echo "platform.sh: --cpus names cpu$c, which does not exist" >&2; exit 2; }
    done
    if [ "${#CPU_LIST[@]}" -lt "$max_threads" ]; then
        echo "platform.sh: --cpus lists ${#CPU_LIST[@]} CPUs but --threads asks for $max_threads" >&2; exit 2
    fi
fi
pin_list() {   # T -> the first T CPUs of --cpus, comma-separated
    local t=$1 out="" i=0
    while [ "$i" -lt "$t" ]; do out="$out${out:+,}${CPU_LIST[$i]}"; i=$((i + 1)); done
    printf '%s' "$out"
}
# Without --cpus, say when the scheduler is free to pick a sibling or a little core.
if [ "${#CPU_LIST[@]}" -eq 0 ] && [ "$(uname -s)" = Linux ]; then
    smt=0; mixed=0
    for f in /sys/devices/system/cpu/cpu[0-9]*/topology/thread_siblings_list; do
        [ -r "$f" ] || continue
        case "$(cat "$f")" in *,*|*-*) smt=1; break ;; esac
    done
    nmax=$(cat /sys/devices/system/cpu/cpu[0-9]*/cpufreq/cpuinfo_max_freq 2>/dev/null | sort -u | wc -l)
    nparts=$(sed -n 's/^CPU part[[:space:]]*:[[:space:]]*//p' /proc/cpuinfo 2>/dev/null | sort -u | wc -l)
    [ "$nmax" -gt 1 ] || [ "$nparts" -gt 1 ] && mixed=1
    if [ "$smt" -eq 1 ] || [ "$mixed" -eq 1 ]; then
        echo "WARNING: unpinned run on a machine with$([ "$smt" -eq 1 ] && echo " SMT")$([ "$smt" -eq 1 ] && [ "$mixed" -eq 1 ] && echo " and")$([ "$mixed" -eq 1 ] && echo " mixed core types"):" >&2
        echo "         threads may land on SMT siblings or slower cores. Pass --cpus, or use the" >&2
        echo "         machine's profile in benchmarks/machines/*-platform.sh (#737)." >&2
    fi
fi

BUILD_ROOT="$ROOT/build-platform"
host=$(hostname -s 2>/dev/null || hostname 2>/dev/null || echo host)
[ -n "$OUT" ] || OUT="$BUILD_ROOT/results/${host}-$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$OUT/logs" || { echo "platform.sh: cannot create $OUT" >&2; exit 1; }
OUT="$(cd "$OUT" && pwd)"

# The board (ARM SBCs), else lscpu's model name. Not the CPU brand alone: on an
# ARM VM with no device tree, mtl5_bench's brand is the bare MIDR part number
# ("0xd49" on the Neoverse N2 runners), while lscpu names it ("Neoverse-N2").
if [ -z "$MACHINE" ] && [ -r /proc/device-tree/model ]; then
    MACHINE=$(tr -d '\0' < /proc/device-tree/model)
fi
if [ -z "$MACHINE" ] && [ "$(uname -m)" != x86_64 ] && command -v lscpu >/dev/null 2>&1; then
    MACHINE=$(lscpu | sed -n 's/^Model name:[[:space:]]*//p' | head -1)
fi

echo "mtl5 platform benchmark: class=$CLASS variants=$VARIANTS threads=$THREADS jobs=$JOBS cpus=${CPUS:-unpinned}"
echo "results: $OUT"

# -- 1. preflight, before the builds ------------------------------------------
preflight() {   # extra args...
    # No --ignore-path: build-platform/ is gitignored (build-*/), so it can never
    # make the tree dirty.
    local args=(--threads "$max_threads" --repo "$ROOT")
    [ "$GATE" -eq 1 ] || args+=(--report-only)
    if [ "${#CPU_LIST[@]}" -gt 0 ]; then
        taskset -c "$(pin_list "${#CPU_LIST[@]}")" "$SCRIPT_DIR/preflight.sh" "${args[@]}" "$@"
    else
        "$SCRIPT_DIR/preflight.sh" "${args[@]}" "$@"
    fi
}
if ! preflight > "$OUT/logs/preflight-before-build.txt"; then
    echo "preflight failed -- not measuring. Fix the above, pass --no-gate to record" >&2
    echo "without gating, or set ALLOW_DIRTY=1 to accept a dirty tree (it is recorded)." >&2
    exit 1
fi

# -- 2. build every variant -----------------------------------------------------
has_sve=0
grep -qw sve /proc/cpuinfo 2>/dev/null && has_sve=1

simd_flags() {   # variant -> Highway and the arch flags, one per line
    printf '%s\n' -DMTL5_WITH_HIGHWAY=ON
    if [ -n "$ARCH" ]; then
        echo "  $1: arch flags '$ARCH' (--arch), not -march=native." >&2
        printf '%s\n' -DMTL5_NATIVE_ARCH=ON "-DMTL5_NATIVE_ARCH_FLAGS=$ARCH"
    elif [ "$has_sve" -eq 1 ]; then
        echo "  $1: SVE hardware -- not using -march=native, which demotes" >&2
        echo "  the SIMD batch to one lane with GCC (#720); baseline NEON instead." >&2
    elif [ "$(uname -s)" = Darwin ]; then
        echo "  $1: macOS -- baseline target, no -march=native." >&2
    else
        echo -DMTL5_NATIVE_ARCH=ON
    fi
}

variant_flags() {   # variant -> cmake args on stdout, one per line
    case "$1" in
        native) ;;
        native-fast)
            simd_flags native-fast
            printf '%s\n' -DMTL5_NATIVE_FAST_GEMM=ON ;;
        # The direct-solver reference entries (CHOLMOD, MKL PARDISO, #810) run
        # here, each where its library is found; elsewhere they are listed as
        # skipped. native-fast's SIMD flags too, without the native GEMM
        # (#1203): level 1 never calls BLAS (#773), so without them the blas
        # card's dot/axpy/nrm2/scal rows time MTL5's scalar fallback. Levels 2
        # and 3 still go to BLAS.
        blas)
            simd_flags blas
            printf '%s\n' -DMTL5_WITH_BLAS=ON -DMTL5_WITH_LAPACK=ON -DMTL5_BENCH_REFERENCES=ON ;;
        # A device variant's host rows should be the best host library on the
        # machine, so it also links BLAS/LAPACK; the build loop retries without
        # them where none is found.
        cuda)  printf '%s\n' -DMTL5_WITH_CUDA=ON  -DMTL5_WITH_BLAS=ON -DMTL5_WITH_LAPACK=ON ;;
        metal) printf '%s\n' -DMTL5_WITH_METAL=ON -DMTL5_WITH_BLAS=ON -DMTL5_WITH_LAPACK=ON ;;
        hip)   printf '%s\n' -DMTL5_WITH_HIP=ON   -DMTL5_WITH_BLAS=ON -DMTL5_WITH_LAPACK=ON ;;
        vulkan) printf '%s\n' -DMTL5_WITH_VULKAN=ON -DMTL5_WITH_BLAS=ON -DMTL5_WITH_LAPACK=ON ;;
        # The device benchmark's host rows alone (issue 1034): on a machine with
        # no GPU runtime, the CPU reference for other machines' GPUs.
        cpu)   printf '%s\n' -DMTL5_BENCH_ACCEL_HOST=ON -DMTL5_WITH_BLAS=ON -DMTL5_WITH_LAPACK=ON ;;
    esac
}
# The variants that run only the accel area: the device builds, and the cpu
# build of their host rows. Each retries without BLAS/LAPACK where none is found.
is_device_variant() { case "$1" in cuda|metal|hip|vulkan|cpu) return 0 ;; esac; return 1; }

BUILT=()
SKIPPED=()
failed=0
for v in "${VARIANT_LIST[@]}"; do
    dir="$BUILD_ROOT/$v"
    rm -rf "$dir"
    extra=()
    while IFS= read -r f; do [ -n "$f" ] && extra+=("$f"); done < <(variant_flags "$v")
    echo "== build $v"
    if ! cmake -S "$ROOT" -B "$dir" -DCMAKE_BUILD_TYPE=Release -DMTL5_BUILD_BENCHMARKS=ON \
           -DMTL5_BUILD_TESTS=OFF -DMTL5_BUILD_EXAMPLES=OFF ${extra[@]+"${extra[@]}"} \
           > "$OUT/logs/$v.configure.log" 2>&1; then
        if [ "$v" = blas ]; then
            # Since issue 1203 the blas build also takes Highway, which can fail
            # on its own (no network to fetch it). Configure with the BLAS flags
            # alone: if that works, BLAS is there and the failure is a real one.
            rm -rf "$dir"
            if cmake -S "$ROOT" -B "$dir" -DCMAKE_BUILD_TYPE=Release -DMTL5_BUILD_BENCHMARKS=ON \
                   -DMTL5_BUILD_TESTS=OFF -DMTL5_BUILD_EXAMPLES=OFF \
                   -DMTL5_WITH_BLAS=ON -DMTL5_WITH_LAPACK=ON \
                   > "$OUT/logs/$v.configure-blas-only.log" 2>&1; then
                rm -rf "$dir"
                echo "   configure FAILED, though BLAS/LAPACK was found: the SIMD flags (see $OUT/logs/$v.configure.log)" >&2
                SKIPPED+=("$v: configure failed"); failed=1; continue
            fi
            rm -rf "$dir"
            # Skip only when CMake says BLAS or LAPACK is missing: FindBLAS and
            # FindLAPACK's "Could NOT find", or older CMake's "A required library
            # with ... API not found". Any other failure (a full disk, say) is one.
            if ! grep -Eq "Could NOT find (BLAS|LAPACK)|required library with (BLAS|LAPACK) API not found" \
                    "$OUT/logs/$v.configure-blas-only.log"; then
                echo "   configure FAILED, and not for a missing BLAS/LAPACK (see $OUT/logs/$v.configure-blas-only.log)" >&2
                SKIPPED+=("$v: configure failed"); failed=1; continue
            fi
            echo "   skipped: no BLAS/LAPACK found (see logs/$v.configure-blas-only.log)"
            SKIPPED+=("$v: no BLAS/LAPACK found")
            continue
        fi
        # A device variant without a system BLAS/LAPACK: its host rows run
        # MTL5's generic code instead (the sidecar's blas_vendor is empty).
        if is_device_variant "$v"; then
            dev_only=()
            for f in ${extra[@]+"${extra[@]}"}; do
                case "$f" in -DMTL5_WITH_BLAS=*|-DMTL5_WITH_LAPACK=*) ;; *) dev_only+=("$f") ;; esac
            done
            rm -rf "$dir"
            if cmake -S "$ROOT" -B "$dir" -DCMAKE_BUILD_TYPE=Release -DMTL5_BUILD_BENCHMARKS=ON \
                   -DMTL5_BUILD_TESTS=OFF -DMTL5_BUILD_EXAMPLES=OFF "${dev_only[@]}" \
                   > "$OUT/logs/$v.configure.log" 2>&1; then
                echo "   $v: no BLAS/LAPACK found -- the host rows run MTL5's generic code"
            else
                echo "   skipped: $v did not configure; is its toolkit installed? (see logs/$v.configure.log)"
                SKIPPED+=("$v: configure failed (toolkit not found?)")
                continue
            fi
        else
            echo "   configure FAILED (see $OUT/logs/$v.configure.log)" >&2
            SKIPPED+=("$v: configure failed"); failed=1; continue
        fi
    fi
    # CMake's MTL5_NATIVE_ARCH guard (#806): the arch flags miss a feature this
    # CPU has. Repeated here because nobody reads a configure log that succeeded.
    if grep -q "MTL5_NATIVE_ARCH: this CPU has" "$OUT/logs/$v.configure.log"; then
        echo "   WARNING: the arch flags do not enable every feature this CPU has; the" >&2
        echo "   build gets the baseline ISA. Pass --arch (see logs/$v.configure.log)." >&2
    fi
    if ! cmake --build "$dir" --target mtl5_bench --parallel "$JOBS" > "$OUT/logs/$v.build.log" 2>&1; then
        echo "   build FAILED (see $OUT/logs/$v.build.log)" >&2
        SKIPPED+=("$v: build failed"); failed=1; continue
    fi
    BUILT+=("$v")
done
[ "${#BUILT[@]}" -gt 0 ] || { echo "nothing built -- no measurements" >&2; exit 1; }

# -- 3. preflight, after the builds ---------------------------------------------
if ! preflight > "$OUT/logs/preflight.txt"; then
    echo "preflight failed after the builds -- not measuring (see above)" >&2
    exit 1
fi

# -- 4. measure -----------------------------------------------------------------
RUNS=()
for v in "${BUILT[@]}"; do
    exe="$BUILD_ROOT/$v/benchmarks/mtl5_bench"
    t1_json=""   # this invocation's 1-thread result for $v, once it exists
    for t in "${THREAD_LIST[@]}"; do
        base="$OUT/$v-t$t"
        echo "== run $v, $t thread(s)"
        # A reused --out may hold a previous session's files for this run: remove
        # them, so neither the summary nor a baseline can pick up stale data.
        rm -f "$base.json" "$base.json.sysinfo" "$base.md"
        args=(--class "$CLASS" --label "$v" --json "$base.json" --card "$base.md")
        [ -n "$MACHINE" ] && args+=(--machine "$MACHINE")
        # A device variant measures the device against the host (#1034); the
        # rest of the catalogue is the blas variant's.
        if is_device_variant "$v"; then args+=(--filter accel/); fi
        # Thread scaling (#721 M6): every run after the 1-thread one is compared
        # with it, entry by entry -- speedup and parallel efficiency in the JSON
        # and the card. The pool is sized once per process, so scaling can only
        # be measured across runs.
        # Only a baseline THIS invocation produced: a file left by an earlier session
        # could come from another build.
        if [ "$t" != 1 ] && [ -n "$t1_json" ]; then args+=(--baseline "$t1_json"); fi
        # Every library's pool is pinned to the same count: OpenBLAS, MKL and BLIS
        # start one thread per core by default, so a "1-thread" BLAS run would
        # otherwise use all of them (a 1-thread blas3 measured 202% of the
        # 1-thread ceiling before this).
        # Pinned (#737): this run's threads get the first t CPUs of --cpus.
        pin=()
        bench_cpus=unpinned
        if [ "${#CPU_LIST[@]}" -gt 0 ]; then
            bench_cpus=$(pin_list "$t")
            pin=(taskset -c "$bench_cpus")
        fi
        if MTL5_NUM_THREADS=$t OPENBLAS_NUM_THREADS=$t MKL_NUM_THREADS=$t BLIS_NUM_THREADS=$t \
           OMP_NUM_THREADS=$t ${pin[@]+"${pin[@]}"} "$exe" "${args[@]}" > "$OUT/logs/$v-t$t.log" 2>&1; then
            echo "   $(tail -1 "$OUT/logs/$v-t$t.log")"
        else
            echo "   FAILED: $(tail -1 "$OUT/logs/$v-t$t.log") (see logs/$v-t$t.log)" >&2
            failed=1
        fi
        # Machine state into the sidecar, so it is IN the data (#442).
        if [ -f "$base.json.sysinfo" ]; then
            { cat "$OUT/logs/preflight.txt"
              echo "bench_cpus=$bench_cpus"
              echo "clock_policy=${CLOCK_POLICY:-not applied}"
              after=$("$SCRIPT_DIR/preflight.sh" --phase after 2>/dev/null) || after=""
              case "$after" in *thermal_after_c=*) echo "$after" ;; *) echo "thermal_after_c=unavailable" ;; esac
            } >> "$base.json.sysinfo"
            RUNS+=("$base")
            [ "$t" = 1 ] && [ -f "$base.json" ] && t1_json="$base.json"
        fi
    done
done

# -- summary --------------------------------------------------------------------
{
    echo "# mtl5_bench platform characterization"
    echo
    echo "Class \`$CLASS\`, variants ${BUILT[*]}, threads $THREADS, CPUs ${CPUS:-unpinned}, clock policy ${CLOCK_POLICY:-not applied}, $(date -u +%Y-%m-%dT%H:%M:%SZ)."
    if [ "${#SKIPPED[@]}" -gt 0 ]; then
        echo; echo "Not measured:"; printf -- '- %s\n' ${SKIPPED[@]+"${SKIPPED[@]}"}
    fi
    echo
    for r in ${RUNS[@]+"${RUNS[@]}"}; do [ -f "$r.md" ] && cat "$r.md"; done
} > "$OUT/summary.md"

echo
echo "summary: $OUT/summary.md"
exit "$failed"
