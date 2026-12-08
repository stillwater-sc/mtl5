# MTL5 Benchmark Suite -- Policy-based backend comparison
# Built when MTL5_BUILD_BENCHMARKS=ON

# Benchmark harness headers are included via <benchmarks/harness/...>
# so we add the parent of this directory to the include path.

add_executable(bench_all bench_all.cpp)
target_link_libraries(bench_all PRIVATE MTL5::mtl5)
target_include_directories(bench_all PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/..
)
set_target_properties(bench_all PROPERTIES FOLDER "Benchmarks")

# The platform benchmark (#721): one binary that characterizes a machine --
# FMA peak and triad bandwidth probes, then every registered operation at a
# fixed size, each result checked and placed on the machine's roofline. The
# registry and entries live in platform/.
add_executable(mtl5_bench mtl5_bench.cpp)
target_link_libraries(mtl5_bench PRIVATE MTL5::mtl5)
target_include_directories(mtl5_bench PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/..)
set_target_properties(mtl5_bench PROPERTIES FOLDER "Benchmarks")
add_dependencies(mtl5_bench mtl5_build_info)
# Every registry entry instantiates its own kernels, and the native-fast and
# blas builds of mtl5_bench.cpp exceed COFF's default 2^16 sections under
# Visual Studio 2026 (C1128, found by the #944 tracking run on both Ryzen
# NUCs). MSVC and clang-cl both take /bigobj.
if(MSVC)
    target_compile_options(mtl5_bench PRIVATE /bigobj)
endif()

# The device backends (#1034): a build that defines one of the backend targets
# links it, which registers the `accel` entries (platform/entries_accel.hpp) and
# labels the run by its runtime. Each backend's toolkit version is defined
# under its own name; the sidecar records the one runtime::preferred selects.
# The host rows' library, by its file name: blas_vendor() names only the
# vendors whose thread count MTL5 caps, so Accelerate, say, reads as "".
if(MTL5_WITH_BLAS AND BLAS_LIBRARIES)
    list(GET BLAS_LIBRARIES 0 _mtl5_bench_blas)
    get_filename_component(_mtl5_bench_blas "${_mtl5_bench_blas}" NAME_WE)
    string(REGEX REPLACE "^lib" "" _mtl5_bench_blas "${_mtl5_bench_blas}")
    target_compile_definitions(mtl5_bench PRIVATE "MTL5_BENCH_BLAS_LIBRARY=\"${_mtl5_bench_blas}\"")
endif()
if(TARGET mtl5_metal)
    target_link_libraries(mtl5_bench PRIVATE MTL5::metal)
    target_compile_definitions(mtl5_bench PRIVATE "MTL5_BENCH_TOOLKIT_METAL=\"Metal, Darwin ${CMAKE_SYSTEM_VERSION}\"")
endif()
if(TARGET mtl5_cuda)
    target_link_libraries(mtl5_bench PRIVATE MTL5::cuda)
    target_compile_definitions(mtl5_bench PRIVATE "MTL5_BENCH_TOOLKIT_CUDA=\"CUDA ${CUDAToolkit_VERSION}\"")
endif()
if(TARGET mtl5_hip)
    target_link_libraries(mtl5_bench PRIVATE MTL5::hip)
    target_compile_definitions(mtl5_bench PRIVATE
        "MTL5_BENCH_TOOLKIT_HIP=\"HIP ${hip_VERSION}, rocBLAS ${rocblas_VERSION}, rocSOLVER ${rocsolver_VERSION}\"")
endif()
if(TARGET mtl5_vulkan)
    target_link_libraries(mtl5_bench PRIVATE MTL5::vulkan)
    target_compile_definitions(mtl5_bench PRIVATE "MTL5_BENCH_TOOLKIT_VULKAN=\"Vulkan headers ${Vulkan_VERSION}\"")
endif()

# The host-only accel build (issue 1034): the `accel` area's host rows (gemm,
# gemv, LU and Cholesky at the device benchmark's sizes) without a device
# backend, so a machine with no GPU runtime measures the same problems as a
# reference for other machines' GPUs. platform.sh turns this on for its `cpu`
# variant, which also links BLAS/LAPACK.
option(MTL5_BENCH_ACCEL_HOST
       "mtl5_bench: register the accel area's host rows without a device backend" OFF)
if(MTL5_BENCH_ACCEL_HOST)
    target_compile_definitions(mtl5_bench PRIVATE MTL5_BENCH_ACCEL_HOST)
endif()

# Reference entries for the direct solvers (#810, benchmarks/platform/
# entries_direct.hpp): CHOLMOD and MKL PARDISO, each where it is found and
# listed as skipped where it is not. platform.sh turns this on for its blas
# variant. The library itself is unchanged: CHOLMOD is visible to mtl5_bench
# only, and MKL is not linked at all -- mtl5_bench dlopen()s libmkl_rt with
# RTLD_LOCAL, so MKL's BLAS symbols cannot displace the BLAS this build chose.
option(MTL5_BENCH_REFERENCES
       "mtl5_bench: CHOLMOD and MKL PARDISO reference entries where found" OFF)
if(MTL5_BENCH_REFERENCES)
    target_compile_definitions(mtl5_bench PRIVATE MTL5_BENCH_REFERENCES)
    if(NOT MTL5_WITH_SUITESPARSE_CHOLMOD)
        find_path(MTL5_BENCH_CHOLMOD_INCLUDE_DIR cholmod.h
                  PATH_SUFFIXES suitesparse include/suitesparse)
        find_library(MTL5_BENCH_CHOLMOD_LIBRARY NAMES cholmod)
        if(MTL5_BENCH_CHOLMOD_INCLUDE_DIR AND MTL5_BENCH_CHOLMOD_LIBRARY)
            target_compile_definitions(mtl5_bench PRIVATE MTL5_HAS_CHOLMOD)
            target_include_directories(mtl5_bench PRIVATE ${MTL5_BENCH_CHOLMOD_INCLUDE_DIR})
            target_link_libraries(mtl5_bench PRIVATE ${MTL5_BENCH_CHOLMOD_LIBRARY})
            message(STATUS "mtl5_bench: ref_cholmod entries with ${MTL5_BENCH_CHOLMOD_LIBRARY}")
        else()
            message(STATUS "mtl5_bench: CHOLMOD not found -- ref_cholmod entries are skipped")
        endif()
    endif()
    if(NOT WIN32)
        find_library(MTL5_BENCH_MKL_RT NAMES mkl_rt
                     HINTS ENV MKLROOT PATH_SUFFIXES lib lib/intel64
                     PATHS /opt/intel/oneapi/mkl/latest)
        if(MTL5_BENCH_MKL_RT)
            target_compile_definitions(mtl5_bench PRIVATE MTL5_BENCH_MKL_RT="${MTL5_BENCH_MKL_RT}")
            message(STATUS "mtl5_bench: ref_pardiso entries will load ${MTL5_BENCH_MKL_RT}")
        else()
            message(STATUS "mtl5_bench: libmkl_rt not found -- ref_pardiso entries look for it at run time")
        endif()
        target_link_libraries(mtl5_bench PRIVATE ${CMAKE_DL_LIBS})
    endif()
endif()

# Block-scaled integer gemv (#628): per-block reduce_dot_widen vs dequantize +
# float dot vs reduce_dot_block_scaled, at block 32 and 256. Native-only; the
# result is only meaningful with MTL5_WITH_HIGHWAY=ON and a -march that names
# the target being measured.
add_executable(bench_block_scaled_dot bench_block_scaled_dot.cpp)
target_link_libraries(bench_block_scaled_dot PRIVATE MTL5::mtl5)
target_include_directories(bench_block_scaled_dot PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/..)
set_target_properties(bench_block_scaled_dot PROPERTIES FOLDER "Benchmarks")

# Givens rotation cost (#697): math::givens_rotation against the plain formula,
# inside the fast-path interval and outside it. Native-only; build it Release.
add_executable(bench_givens bench_givens.cpp)
target_link_libraries(bench_givens PRIVATE MTL5::mtl5)
target_include_directories(bench_givens PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/..)
set_target_properties(bench_givens PROPERTIES FOLDER "Benchmarks")

# KLU performance scoreboard: native KLU vs SuiteSparse KLU (epic #138, Phase 0).
# Links MTL5::mtl5, which propagates MTL5_HAS_KLU + the KLU library when the
# build is configured with -DMTL5_WITH_SUITESPARSE_KLU=ON; otherwise it builds
# native-only.
add_executable(bench_klu bench_klu.cpp)
target_link_libraries(bench_klu PRIVATE MTL5::mtl5)
target_include_directories(bench_klu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/..)
set_target_properties(bench_klu PROPERTIES FOLDER "Benchmarks")

# SuperLU performance scoreboard: native LU vs SuiteSparse SuperLU (epic #186,
# Phase 0 / #180). Links MTL5::mtl5, which propagates MTL5_HAS_SUPERLU + the
# SuperLU library when the build is configured with -DMTL5_WITH_SUPERLU=ON;
# otherwise it builds native-only.
add_executable(bench_superlu bench_superlu.cpp)
target_link_libraries(bench_superlu PRIVATE MTL5::mtl5)
target_include_directories(bench_superlu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/..)
set_target_properties(bench_superlu PROPERTIES FOLDER "Benchmarks")

# Sparse triangular-solve scaling scoreboard (#297 phase 2): measures the
# level-scheduled solve() phase of the native sparse Cholesky/LDLT/LU and
# supernodal solvers across MTL5_NUM_THREADS. Native-only; needs no external
# library. Run under benchmarks/run_scaling.sh with SUITE=sparse-solve.
add_executable(bench_sparse bench_sparse.cpp)
target_link_libraries(bench_sparse PRIVATE MTL5::mtl5)
target_include_directories(bench_sparse PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/..)
set_target_properties(bench_sparse PROPERTIES FOLDER "Benchmarks")

# Cache-blocking A/B (#426 / #430 / #432): the SAME source built twice, once with
# MTL5_ENABLE_CACHE_DETECTION and once without, so the two binaries differ only
# in kc/mc. Driven by benchmarks/run_blocking_ab.sh, which pins and interleaves
# them. The `-default` arm is what MTL5 ships; the `-detected` arm is the opt-in
# under test, which measured a loss on the i7-12700K.
# FOUR arms, because the four-machine result (#430) says kc and mc do not behave
# alike -- the Ryzen run varied mc alone and cost nothing, while both machines
# whose kc moved lost throughput. `kconly` and `mconly` turn that inference into
# a measurement: L1 feeds kc, L2 feeds mc, and each arm detects one of them.
#
# All four are the SAME source; only the macro differs, so any difference in
# throughput is a difference in blocking.
# `ccap` is the #453 arm: L2 detection PLUS the runtime C-strip bound on mc. It
# is deliberately mconly + the cap, so `ccap` vs `mconly` isolates the cap and
# `ccap` vs `default` answers the shipped question.
# One if-chain rather than two parallel lists: an arm needs TWO defines, and a
# ";"-joined list element is silently FLATTENED into the outer list by CMake, so
# the parallel-list form shifted every later index and handed `ccap` only half
# its configuration. It still built and ran, reporting "L2 only" -- a
# misconfigured arm that looks like a working one, which is the failure this
# whole benchmark tree exists to make impossible.
# `tileN` and `isaregs` are the #643 register-tile arms. `tileN` sets mr = N and
# nothing else (MTL5_GEMM_MR_OVERRIDE), so N in {6,8,10,12,14,16} against `default`
# is a tile sweep at fixed nr, kc, mc and nc.
# `isaregs` is the rejected candidate, kept measurable: the target ISA's full
# register file at the 3/4 rule (MTL5_GEMM_TARGET_REGISTER_FILE), which is 12xnr
# on NEON and AVX-512 and identical to `default` on AVX2. The sweep put NEON's
# peak at 8xnr, which is what aarch64 now ships; see docs/benchmarks/systems.md.
# On aarch64, `default` is mr = 8, so `tile8` equals it there and `tile6` is the
# pre-#643 tile.
set(_ab_tile_arms tile6 tile8 tile10 tile12 tile14 tile16)
set(_ab_arms default detected kconly mconly ccap ccap2 legacymc isaregs ${_ab_tile_arms})
foreach(_arm ${_ab_arms})
    if(_arm STREQUAL "default")
        set(_def "")
    elseif(_arm STREQUAL "detected")
        set(_def MTL5_ENABLE_CACHE_DETECTION)
    elseif(_arm STREQUAL "kconly")
        set(_def MTL5_ENABLE_CACHE_DETECTION_L1)
    elseif(_arm STREQUAL "mconly")
        set(_def MTL5_ENABLE_CACHE_DETECTION_L2)
    elseif(_arm STREQUAL "ccap")
        set(_def MTL5_ENABLE_CACHE_DETECTION_L2 MTL5_GEMM_C_STRIP_CAP)
    elseif(_arm STREQUAL "ccap2")
        # As ccap, but the budget charges the C strip ALONE. The Xeon run says
        # A does not belong in it: every win was a shape where C alone overflowed
        # L2, every loss a shape where C already fitted.
        set(_def MTL5_ENABLE_CACHE_DETECTION_L2 MTL5_GEMM_C_STRIP_CAP
                 MTL5_GEMM_C_STRIP_CAP_C_ONLY)
    elseif(_arm STREQUAL "legacymc")
        # The pre-#458 balanced_mc: the threaded ic step chosen by block count,
        # not by the busiest thread's micro-panels. `default` vs `legacymc` is the
        # #458 before/after, from one tree in one session.
        set(_def MTL5_GEMM_LEGACY_BALANCED_MC)
    elseif(_arm STREQUAL "isaregs")
        set(_def MTL5_GEMM_TARGET_REGISTER_FILE)
    elseif(_arm IN_LIST _ab_tile_arms)
        string(SUBSTRING "${_arm}" 4 -1 _mr)
        set(_def MTL5_GEMM_MR_OVERRIDE=${_mr})
    else()
        message(FATAL_ERROR "no defines configured for A/B arm '${_arm}'")
    endif()
    add_executable(bench_blocking_ab_${_arm} bench_blocking_ab.cpp)
    target_link_libraries(bench_blocking_ab_${_arm} PRIVATE MTL5::mtl5)
    target_include_directories(bench_blocking_ab_${_arm} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/..)
    set_target_properties(bench_blocking_ab_${_arm} PROPERTIES FOLDER "Benchmarks")
    if(NOT _def STREQUAL "")
        target_compile_definitions(bench_blocking_ab_${_arm} PRIVATE ${_def})
    endif()
    # Provenance is regenerated per build, so the recorded commit follows the
    # working tree rather than the last configure (#442).
    add_dependencies(bench_blocking_ab_${_arm} mtl5_build_info)
endforeach()

# Blocking response-curve sweep (#453): the same bench_blocking_ab source, built
# with the diagnostic override so kc/mc/nc can be set per run from the
# environment. Separate target so no other binary carries the knob.
# Offline enumeration of where the candidate nc models disagree (#479). Measures
# nothing -- pure functions only -- so it plans a scarce-hardware session instead
# of consuming one.
add_executable(sweep_nc_models sweep_nc_models.cpp)
target_link_libraries(sweep_nc_models PRIVATE MTL5::mtl5)
target_include_directories(sweep_nc_models PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/..)
add_dependencies(sweep_nc_models mtl5_build_info)

# The timing half of #479: what the disagreement the sweep found is WORTH.
# Shares nc_shapes.hpp with the sweep, so the shapes nominated there are the
# shapes measured here -- by construction, not by two lists agreeing.
add_executable(bench_nc_models bench_nc_models.cpp)
target_link_libraries(bench_nc_models PRIVATE MTL5::mtl5)
target_include_directories(bench_nc_models PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/..)
set_target_properties(bench_nc_models PROPERTIES FOLDER "Benchmarks")
add_dependencies(bench_nc_models mtl5_build_info)

add_executable(bench_blocking_sweep bench_blocking_ab.cpp)
target_link_libraries(bench_blocking_sweep PRIVATE MTL5::mtl5)
target_include_directories(bench_blocking_sweep PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/..)
target_compile_definitions(bench_blocking_sweep PRIVATE MTL5_ENABLE_BLOCKING_OVERRIDE)
set_target_properties(bench_blocking_sweep PROPERTIES FOLDER "Benchmarks")
add_dependencies(bench_blocking_sweep mtl5_build_info)

# The i-k-j generic GEMM (#549) and the CRS x dense product (#550): one source
# built against the headers before and after, compared by
# docs/performance/ikj-gemm-and-crs-dense.md. fig_mult_ikj draws that page's
# non-zero structure and access-pattern figures.
add_executable(bench_mult_ikj bench_mult_ikj.cpp)
target_link_libraries(bench_mult_ikj PRIVATE MTL5::mtl5)
set_target_properties(bench_mult_ikj PROPERTIES FOLDER "Benchmarks")

# congruence A*P*A^T through gemmt (#656) against the two-product form, dense
# and CRS A, reported in docs/algorithms/gemmt.md.
add_executable(bench_congruence bench_congruence.cpp)
target_link_libraries(bench_congruence PRIVATE MTL5::mtl5)
set_target_properties(bench_congruence PROPERTIES FOLDER "Benchmarks")

add_executable(fig_mult_ikj fig_mult_ikj.cpp)
target_link_libraries(fig_mult_ikj PRIVATE MTL5::mtl5)
set_target_properties(fig_mult_ikj PROPERTIES FOLDER "Benchmarks")

# The accuracy architecture (#596): the cost of the accumulator paths of
# lu_factor and cholesky_factor, and the loop-order figures of
# docs/architecture/accuracy-architecture.md.
add_executable(bench_accumulator_factor bench_accumulator_factor.cpp)
target_link_libraries(bench_accumulator_factor PRIVATE MTL5::mtl5)
set_target_properties(bench_accumulator_factor PROPERTIES FOLDER "Benchmarks")

add_executable(fig_loop_orders fig_loop_orders.cpp)
target_link_libraries(fig_loop_orders PRIVATE MTL5::mtl5)
set_target_properties(fig_loop_orders PROPERTIES FOLDER "Benchmarks")

# A vendor BLAS called from inside an MTL5 region (#640): the batched-dgemm
# region with the vendor uncapped, capped, and called directly. Meaningful only
# with MTL5_WITH_BLAS=ON; benchmarks/run_vendor_nested.sh builds one tree per
# vendor.
add_executable(bench_vendor_nested bench_vendor_nested.cpp)
target_include_directories(bench_vendor_nested PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/..)
target_link_libraries(bench_vendor_nested PRIVATE MTL5::mtl5)
set_target_properties(bench_vendor_nested PROPERTIES FOLDER "Benchmarks")
add_dependencies(bench_vendor_nested mtl5_build_info)

# Thread scaling of the vendor LAPACK factorizations over n (issue 1063): getrf,
# potrf, geqrf, syev and gesdd called directly, with dgemm as the control.
# Meaningful only with MTL5_WITH_BLAS=ON and MTL5_WITH_LAPACK=ON.
add_executable(bench_lapack_threads bench_lapack_threads.cpp)
target_include_directories(bench_lapack_threads PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/..)
target_link_libraries(bench_lapack_threads PRIVATE MTL5::mtl5)
set_target_properties(bench_lapack_threads PROPERTIES FOLDER "Benchmarks")
add_dependencies(bench_lapack_threads mtl5_build_info)
# Its argument and output checks (issue 1063 review): an empty list and a label
# that is not a plain CSV field are refused, and a CSV that cannot be opened
# (here a directory of that name) is an error. Each test passes on the message,
# so a crash does not pass for a refusal.
if(MTL5_BUILD_TESTS AND MTL5_WITH_BLAS AND MTL5_WITH_LAPACK)
    add_test(NAME bench_lapack_threads_empty_list
             COMMAND bench_lapack_threads --threads , --ops gemm --sizes 8)
    set_tests_properties(bench_lapack_threads_empty_list PROPERTIES
                         PASS_REGULAR_EXPRESSION "needs at least one value")
    add_test(NAME bench_lapack_threads_label_with_comma
             COMMAND bench_lapack_threads --label "a,b" --ops gemm --sizes 8 --threads 1)
    set_tests_properties(bench_lapack_threads_label_with_comma PROPERTIES
                         PASS_REGULAR_EXPRESSION "holds a comma")
    add_test(NAME bench_lapack_threads_trailing_junk
             COMMAND bench_lapack_threads --threads 4junk --ops gemm --sizes 8)
    set_tests_properties(bench_lapack_threads_trailing_junk PROPERTIES
                         PASS_REGULAR_EXPRESSION "is not a positive integer")
    add_test(NAME bench_lapack_threads_min_time_inf
             COMMAND bench_lapack_threads --min-time inf --ops gemm --sizes 8 --threads 1)
    set_tests_properties(bench_lapack_threads_min_time_inf PROPERTIES
                         PASS_REGULAR_EXPRESSION "not a finite number")
    set(_blt_dir "${CMAKE_CURRENT_BINARY_DIR}/bench_lapack_threads_csv_test")
    add_test(NAME bench_lapack_threads_csv_unwritable_setup
             COMMAND ${CMAKE_COMMAND} -E make_directory "${_blt_dir}/out.csv")
    set_tests_properties(bench_lapack_threads_csv_unwritable_setup PROPERTIES
                         FIXTURES_SETUP blt_csv_dir)
    add_test(NAME bench_lapack_threads_csv_unwritable
             COMMAND bench_lapack_threads --ops gemm --sizes 8 --threads 1 --reps 1 --min-time 0
                     --csv "${_blt_dir}/out.csv")
    set_tests_properties(bench_lapack_threads_csv_unwritable PROPERTIES
                         FIXTURES_REQUIRED blt_csv_dir PASS_REGULAR_EXPRESSION "cannot write .*out\\.csv")
endif()

# Dispatch and join latency of thread_pool and spin_pool (#636), as
# percentiles; benchmarks/run_pool_latency.sh runs every arm in its own process.
add_executable(bench_pool_latency bench_pool_latency.cpp)
target_include_directories(bench_pool_latency PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/..)
target_link_libraries(bench_pool_latency PRIVATE MTL5::mtl5)
set_target_properties(bench_pool_latency PROPERTIES FOLDER "Benchmarks")
add_dependencies(bench_pool_latency mtl5_build_info)

# The interleave width of the generic row kernels (#772): times gemv, trmv and
# the forward substitution at each width and prints the -D defines for the
# fastest on this machine.
add_executable(bench_interleave_rows bench_interleave_rows.cpp)
target_include_directories(bench_interleave_rows PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/..)
target_link_libraries(bench_interleave_rows PRIVATE MTL5::mtl5)
# Reports the run-time choice (#778); the sweeps call each width directly.
target_compile_definitions(bench_interleave_rows PRIVATE MTL5_INTERLEAVE_RUNTIME)

# What run-time selection costs per call (#778): the same generic gemv built
# with the compile-time width and with run-time selection, to compare.
add_executable(bench_interleave_dispatch bench_interleave_dispatch.cpp)
target_include_directories(bench_interleave_dispatch PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/..)
target_link_libraries(bench_interleave_dispatch PRIVATE MTL5::mtl5)
target_compile_definitions(bench_interleave_dispatch PRIVATE BENCH_COMPILE_TIME_WIDTH)
set_target_properties(bench_interleave_dispatch PROPERTIES FOLDER "Benchmarks")
add_executable(bench_interleave_dispatch_runtime bench_interleave_dispatch.cpp)
target_include_directories(bench_interleave_dispatch_runtime PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/..)
target_link_libraries(bench_interleave_dispatch_runtime PRIVATE MTL5::mtl5)
target_compile_definitions(bench_interleave_dispatch_runtime PRIVATE MTL5_INTERLEAVE_RUNTIME)
set_target_properties(bench_interleave_dispatch_runtime PROPERTIES FOLDER "Benchmarks")
set_target_properties(bench_interleave_rows PROPERTIES FOLDER "Benchmarks")

# The column sweep against the row kernel, by shape (#884): times both on a
# column-major A for square, short-wide and tall shapes and prints CSV with
# the ratio, to find where the sweep stops paying.
add_executable(bench_column_sweep bench_column_sweep.cpp)
target_include_directories(bench_column_sweep PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/..)
target_link_libraries(bench_column_sweep PRIVATE MTL5::mtl5)
set_target_properties(bench_column_sweep PROPERTIES FOLDER "Benchmarks")

# Future: individual focused benchmarks can be added here
# add_executable(bench_gemm bench_gemm.cpp)
# target_link_libraries(bench_gemm PRIVATE MTL5::mtl5)
# target_include_directories(bench_gemm PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/..)
