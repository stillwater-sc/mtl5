cmake_minimum_required(VERSION 3.22...4.2)

# ── Version from git tag ────────────────────────────────────────────────
# If building from a git tag like v5.3.0, extract the version automatically.
# Falls back to the hardcoded version below when git is unavailable or
# the working directory is not a tagged commit.
set(MTL5_FALLBACK_VERSION "5.30.0")

find_package(Git QUIET)
if(GIT_FOUND)
    execute_process(
        COMMAND ${GIT_EXECUTABLE} describe --tags --match "v[0-9]*" --abbrev=0
        WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
        OUTPUT_VARIABLE MTL5_GIT_TAG
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET
        RESULT_VARIABLE GIT_DESCRIBE_RESULT
    )
    if(GIT_DESCRIBE_RESULT EQUAL 0 AND MTL5_GIT_TAG MATCHES "^v([0-9]+\\.[0-9]+\\.[0-9]+)")
        set(MTL5_DETECTED_VERSION "${CMAKE_MATCH_1}")
        message(STATUS "MTL5 version from git tag: ${MTL5_DETECTED_VERSION}")
    else()
        set(MTL5_DETECTED_VERSION "${MTL5_FALLBACK_VERSION}")
        message(STATUS "MTL5 version (fallback): ${MTL5_DETECTED_VERSION}")
    endif()
else()
    set(MTL5_DETECTED_VERSION "${MTL5_FALLBACK_VERSION}")
    message(STATUS "MTL5 version (no git): ${MTL5_DETECTED_VERSION}")
endif()

project(MTL5
    VERSION ${MTL5_DETECTED_VERSION}
    LANGUAGES CXX
    DESCRIPTION "Matrix Template Library 5 — C++20 header-only linear algebra"
)

# ── CMake infrastructure ────────────────────────────────────────────────
set_property(GLOBAL PROPERTY USE_FOLDERS ON)
list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/tools/cmake")
include(banners)
include(compiler_helpers)
print_header()

# ── Options ──────────────────────────────────────────────────────────────
option(MTL5_BUILD_TESTS    "Build the test suite"       ON)
option(MTL5_BUILD_EXAMPLES "Build the examples"         ON)
option(MTL5_WITH_BLAS               "Link BLAS library for dense acceleration" OFF)
option(MTL5_WITH_LAPACK             "Link LAPACK library for factorizations"  OFF)
option(MTL5_WITH_ZLIB               "Link zlib for transparent gzip (.mtx.gz) Matrix Market reading" OFF)
option(MTL5_WITH_HIGHWAY            "Use Google Highway for SIMD-accelerated native kernels" OFF)
option(MTL5_WITH_METAL              "Build MTL5::metal, the Metal/MPS backend for Apple GPUs (Apple only, #1021)" OFF)
option(MTL5_WITH_CUDA               "Define MTL5::cuda, the CUDA backend over cuBLAS and cuSOLVER for NVIDIA GPUs (#1018)" OFF)
option(MTL5_WITH_HIP                "Define MTL5::hip, the HIP backend over rocBLAS and rocSOLVER for AMD GPUs (#1019)" OFF)
option(MTL5_WITH_VULKAN             "Build MTL5::vulkan, the Vulkan compute backend with MTL5's own shaders, for Adreno and other GPUs (#1022)" OFF)
option(MTL5_NATIVE_ARCH            "Tune in-tree builds for the host CPU (-march=native; non-portable binaries)" OFF)
set(MTL5_NATIVE_ARCH_FLAGS "-march=native" CACHE STRING
    "The flags MTL5_NATIVE_ARCH adds (space-separated). Replace -march=native where it under-detects the host, e.g. on the Ventuno Q (#806)")
option(MTL5_NATIVE_SCALABLE_SVE    "With MTL5_NATIVE_ARCH and Highway on scalable-SVE AArch64, keep Highway's scalable SVE target (one-lane batch until #427) instead of NEON (#720)" OFF)
option(MTL5_NATIVE_FAST_GEMM       "Route mtl::mult through the native blocked GEMM / SIMD GEMV path" OFF)
option(MTL5_WITH_UMFPACK            "Link UMFPACK library (SuiteSparse)"      OFF)
option(MTL5_WITH_SUPERLU            "Link SuperLU library"                    OFF)
option(MTL5_WITH_SUITESPARSE_KLU    "Link KLU sparse solver (SuiteSparse)"    OFF)
option(MTL5_WITH_SUITESPARSE_CHOLMOD "Link CHOLMOD Cholesky (SuiteSparse)"    OFF)
option(MTL5_WITH_SUITESPARSE_SPQR   "Link SuiteSparseQR (SuiteSparse)"       OFF)
option(MTL5_BUILD_BENCHMARKS "Build the benchmark suite" OFF)
option(MTL5_BUILD_REGRESSION_TESTS "Build large-scale regression tests (slow)" OFF)
option(MTL5_CMAKE_TRACE    "Trace CMake target creation" OFF)
option(MTL5_SHARED_POOL_LIBRARY "Build and install mtl5_pool, a shared library holding one thread pool for every module that links MTL5::shared_pool" OFF)

# ── Global settings ─────────────────────────────────────────────────────
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# ── Configure version header ────────────────────────────────────────────
configure_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/include/mtl/version.hpp.in"
    "${CMAKE_CURRENT_BINARY_DIR}/include/mtl/version.hpp"
    @ONLY
)

# ── Build provenance for benchmark results (#442) ───────────────────────
# Regenerated at BUILD time, not configure time: a configure-time commit goes
# stale as soon as you commit and rebuild, and a sidecar naming the wrong commit
# is worse than one naming none. The script rewrites the header only when its
# content changes, so nothing rebuilds spuriously. Not part of the mtl5 INTERFACE
# -- putting a per-commit define on every consumer would invalidate their objects
# on each commit; benchmark targets depend on this target explicitly.
#
# CMAKE_CXX_FLAGS alone is usually EMPTY: the optimisation level lives in
# CMAKE_CXX_FLAGS_<CONFIG> and MTL5_NATIVE_ARCH adds -march=native through
# target_compile_options. A sidecar reading `cxx_flags=` on a -O3 -march=native
# build records nothing while looking like it recorded something, so the
# per-config flags are folded in here. The authoritative answer to "which ISA"
# is build_isa in the sidecar, taken from the compiler's own predefined macros
# (mtl/util/system_info.hpp) -- flags are the intent, that is the effect.
set(MTL5_PROVENANCE_FLAGS "${CMAKE_CXX_FLAGS} $<$<CONFIG:Debug>:${CMAKE_CXX_FLAGS_DEBUG}>$<$<CONFIG:Release>:${CMAKE_CXX_FLAGS_RELEASE}>$<$<CONFIG:RelWithDebInfo>:${CMAKE_CXX_FLAGS_RELWITHDEBINFO}>$<$<CONFIG:MinSizeRel>:${CMAKE_CXX_FLAGS_MINSIZEREL}>")
if(MTL5_NATIVE_ARCH)
    if(MTL5_NATIVE_ARCH_FLAGS STREQUAL "-march=native")
        set(MTL5_PROVENANCE_FLAGS "${MTL5_PROVENANCE_FLAGS} [MTL5_NATIVE_ARCH=ON]")
    else()
        set(MTL5_PROVENANCE_FLAGS "${MTL5_PROVENANCE_FLAGS} [MTL5_NATIVE_ARCH=ON: ${MTL5_NATIVE_ARCH_FLAGS}]")
    endif()
endif()

add_custom_target(mtl5_build_info ALL
    COMMAND ${CMAKE_COMMAND}
            -DSRC_DIR=${CMAKE_CURRENT_SOURCE_DIR}
            -DTEMPLATE=${CMAKE_CURRENT_SOURCE_DIR}/include/mtl/build_info.hpp.in
            -DOUTPUT=${CMAKE_CURRENT_BINARY_DIR}/include/mtl/build_info.hpp
            "-DCXX_FLAGS=${MTL5_PROVENANCE_FLAGS}"
            -DCMAKE_TYPE=$<CONFIG>
            -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/GitInfo.cmake
    BYPRODUCTS ${CMAKE_CURRENT_BINARY_DIR}/include/mtl/build_info.hpp
    COMMENT "Recording build provenance (git commit, cxx flags)"
    VERBATIM)

# Generate it once at configure time too, so a consumer that includes the header
# without depending on the target still compiles. Genex do not expand here, so
# the per-config flags are resolved directly; single-config generators know the
# build type at this point and multi-config ones get the plain flags until the
# build-time regeneration above corrects them.
string(TOUPPER "${CMAKE_BUILD_TYPE}" _prov_cfg)
execute_process(COMMAND ${CMAKE_COMMAND}
    -DSRC_DIR=${CMAKE_CURRENT_SOURCE_DIR}
    -DTEMPLATE=${CMAKE_CURRENT_SOURCE_DIR}/include/mtl/build_info.hpp.in
    -DOUTPUT=${CMAKE_CURRENT_BINARY_DIR}/include/mtl/build_info.hpp
    "-DCXX_FLAGS=${CMAKE_CXX_FLAGS} ${CMAKE_CXX_FLAGS_${_prov_cfg}}"
    -DCMAKE_TYPE=${CMAKE_BUILD_TYPE}
    -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/GitInfo.cmake)

# ── Named test-matrix catalog data dir (universal#1210) ─────────────────
# Bake the in-tree path to the .mtx catalog so mtl::testsuite::by_name() works
# out of the box for in-tree / FetchContent consumers; installed consumers pass
# an explicit directory.
set(MTL5_TESTSUITE_DATA_DIR "${CMAKE_CURRENT_SOURCE_DIR}/data/testsuite")
configure_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/include/mtl/testsuite_config.hpp.in"
    "${CMAKE_CURRENT_BINARY_DIR}/include/mtl/testsuite_config.hpp"
    @ONLY
)

# ── Header-only INTERFACE library ────────────────────────────────────────
add_library(mtl5 INTERFACE)
add_library(MTL5::mtl5 ALIAS mtl5)

target_include_directories(mtl5 INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}/include>
    $<INSTALL_INTERFACE:include>
)

target_compile_features(mtl5 INTERFACE cxx_std_20)

# Host-CPU tuning for in-tree builds (tests, benchmarks, native kernels). Off by
# default to keep binaries portable; -march=native lets the SIMD layer pick the
# widest ISA (the blocking params in mtl/simd/blocking.hpp adapt accordingly).
# BUILD_INTERFACE only, so it never leaks into the installed/exported flags.
#
# MTL5_NATIVE_ARCH_FLAGS replaces -march=native where the compiler under-detects
# the host (#806). GCC 13 resolves -march=native to baseline Armv8.0-a on the
# Arduino Ventuno Q (Cortex-A78C + A55): it passes no -march or -mcpu on to cc1,
# so the build loses DotProd, and the quad GEMM runs Highway's emulation at
# about a sixth of SDOT's rate. The guard below catches that case on AArch64 Linux: it
# compares the features the flags enable with the ones /proc/cpuinfo lists.
# The configurations the flag probes below check: a multi-config generator's
# list, a single-config build's CMAKE_BUILD_TYPE, or, with neither,
# _MTL5_NO_BUILD_TYPE, checked once with CMAKE_CXX_FLAGS alone.
if(CMAKE_CONFIGURATION_TYPES)
    set(_mtl5_probe_configs ${CMAKE_CONFIGURATION_TYPES})
elseif(CMAKE_BUILD_TYPE)
    set(_mtl5_probe_configs "${CMAKE_BUILD_TYPE}")
else()
    set(_mtl5_probe_configs "_MTL5_NO_BUILD_TYPE")
endif()

# Whether SOURCE compiles with the flags the mtl5 targets of configuration
# CONFIG see, in their order: CMAKE_CXX_FLAGS, then CMAKE_CXX_FLAGS_<CONFIG>,
# then MTL5_NATIVE_ARCH_FLAGS when MTL5_NATIVE_ARCH is on (a
# target_compile_options, so last; a later -march wins). The result goes to
# the cache variable RESULT, re-checked on every configure, since it depends
# on the flags. check_cxx_source_compiles puts CMAKE_REQUIRED_FLAGS before the
# try-compile configuration's own flags, so the probe is compiled in CONFIG
# with CMAKE_CXX_FLAGS_<CONFIG> blanked, and gets that configuration's flags
# and the native flags, in that order, through CMAKE_REQUIRED_FLAGS. A
# function, so the variables it changes for the probe stay in its scope: a
# parent project's normal CMAKE_CXX_FLAGS_<CONFIG> (under add_subdirectory or
# FetchContent) is left as it was (issue 1105).
function(mtl5_check_config_compiles config source result)
    include(CheckCXXSourceCompiles)
    unset(${result} CACHE)
    if(config STREQUAL "_MTL5_NO_BUILD_TYPE")
        set(CMAKE_TRY_COMPILE_CONFIGURATION "")
        set(CMAKE_REQUIRED_FLAGS "")
    else()
        string(TOUPPER "${config}" _uc)
        set(CMAKE_TRY_COMPILE_CONFIGURATION "${config}")
        set(CMAKE_REQUIRED_FLAGS "${CMAKE_CXX_FLAGS_${_uc}}")
        set(CMAKE_CXX_FLAGS_${_uc} "")
    endif()
    if(MTL5_NATIVE_ARCH)
        string(APPEND CMAKE_REQUIRED_FLAGS " ${MTL5_NATIVE_ARCH_FLAGS}")
    endif()
    check_cxx_source_compiles("${source}" ${result})
endfunction()

if(MTL5_NATIVE_ARCH AND NOT MSVC)
    separate_arguments(_mtl5_arch_flags NATIVE_COMMAND "${MTL5_NATIVE_ARCH_FLAGS}")
    foreach(_f IN LISTS _mtl5_arch_flags)
        target_compile_options(mtl5 INTERFACE $<BUILD_INTERFACE:${_f}>)
    endforeach()

    if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)$" AND
       CMAKE_HOST_SYSTEM_NAME STREQUAL "Linux" AND NOT CMAKE_CROSSCOMPILING AND
       EXISTS "/proc/cpuinfo")
        file(STRINGS "/proc/cpuinfo" _mtl5_cpu_features REGEX "^Features" LIMIT_COUNT 1)
        include(CheckCXXSourceCompiles)
        set(_mtl5_saved_flags "${CMAKE_REQUIRED_FLAGS}")
        set(CMAKE_REQUIRED_FLAGS "${MTL5_NATIVE_ARCH_FLAGS}")
        set(_mtl5_missing "")
        # cpuinfo feature : the predefined macro the flags must produce
        foreach(_pair "asimddp:__ARM_FEATURE_DOTPROD" "i8mm:__ARM_FEATURE_MATMUL_INT8")
            string(REPLACE ":" ";" _pair "${_pair}")
            list(GET _pair 0 _feat)
            list(GET _pair 1 _macro)
            if(_mtl5_cpu_features MATCHES "[ \t]${_feat}([ \t]|$)")
                # Re-checked on every configure: the result depends on the flags.
                unset(MTL5_NATIVE_ARCH_HAS_${_macro} CACHE)
                check_cxx_source_compiles("
                    #ifndef ${_macro}
                    #error not enabled
                    #endif
                    int main() { return 0; }" MTL5_NATIVE_ARCH_HAS_${_macro})
                if(NOT MTL5_NATIVE_ARCH_HAS_${_macro})
                    list(APPEND _mtl5_missing "${_feat} (${_macro})")
                endif()
            endif()
        endforeach()
        set(CMAKE_REQUIRED_FLAGS "${_mtl5_saved_flags}")
        if(_mtl5_missing)
            list(JOIN _mtl5_missing ", " _mtl5_missing)
            message(WARNING
                "MTL5_NATIVE_ARCH: this CPU has ${_mtl5_missing}, but "
                "MTL5_NATIVE_ARCH_FLAGS='${MTL5_NATIVE_ARCH_FLAGS}' does not enable it. "
                "The compiler under-detects this host (GCC 13 does so on heterogeneous "
                "SoCs such as the Ventuno Q's A78C + A55, #806); the build gets the "
                "baseline ISA. Set MTL5_NATIVE_ARCH_FLAGS to what the CPU has, for example "
                "'-march=armv8.2-a+dotprod+fp16+rcpc -mtune=cortex-a78c' on that board.")
        endif()
    endif()

    # Scalable SVE (#720). On N2, V1, V2, Graviton 3/4 and Grace, -march=native
    # enables SVE without a fixed vector length (__ARM_FEATURE_SVE_BITS), so
    # Highway picks its scalable SVE/SVE2 target. mtl::simd::batch has no
    # compile-time lane count for it and falls back to one lane (#427): the most
    # tuned build would have no SIMD at all. Until #427, disable Highway's SVE
    # targets there, so it takes the best NEON target the flags allow
    # (NEON_BF16 with crypto, bf16 and dotprod; NEON_WITHOUT_AES without AES).
    # That gives up predication and gathers, not width: these cores' SVE is 128
    # bits, except V1's 256. Flags that fix the length (-msve-vector-bits=N)
    # define __ARM_FEATURE_SVE_BITS and keep SVE.
    # The probe runs with or without Highway: the GCC 13 warning below concerns
    # every scalable-SVE build, and only the Highway target choice needs it on.
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)$")
        # Checked per configuration, with that configuration's flags before the
        # native ones (issue 1105): -msve-vector-bits=256 in
        # CMAKE_CXX_FLAGS_RELEASE fixes the length for Release, and the probe
        # that saw the native flags alone reported scalable SVE there.
        set(_mtl5_scalable_configs "")
        foreach(_mtl5_config IN LISTS _mtl5_probe_configs)
            string(TOUPPER "${_mtl5_config}" _mtl5_config_uc)
            mtl5_check_config_compiles("${_mtl5_config}" "
                #if !defined(__ARM_FEATURE_SVE) || (defined(__ARM_FEATURE_SVE_BITS) && __ARM_FEATURE_SVE_BITS > 0)
                #error not scalable SVE
                #endif
                int main() { return 0; }" MTL5_NATIVE_ARCH_SCALABLE_SVE_${_mtl5_config_uc})
            if(MTL5_NATIVE_ARCH_SCALABLE_SVE_${_mtl5_config_uc})
                list(APPEND _mtl5_scalable_configs "${_mtl5_config}")
            endif()
        endforeach()
        # The definition below applies to those configurations only; with no
        # build type, to every build.
        if(_mtl5_scalable_configs STREQUAL "_MTL5_NO_BUILD_TYPE")
            set(_mtl5_scalable_genex "1")
            set(_mtl5_scalable_configs "no build type")
        else()
            list(JOIN _mtl5_scalable_configs "," _mtl5_scalable_genex)
            set(_mtl5_scalable_genex "$<CONFIG:${_mtl5_scalable_genex}>")
        endif()
        if(_mtl5_scalable_configs)
            # GCC 13 code built for scalable SVE can make a C++ exception call
            # std::terminate instead of reaching its handler (issue 1016). On
            # GitHub's ubuntu-24.04-arm runners with CPU part 0xd84, every run
            # of op_test_sylvester aborted, under -march=native or
            # -march=armv9-a. The same build ran cleanly on Neoverse N2
            # (0xd49), and so did builds without SVE, with a fixed vector
            # length, from GCC 14 or from Clang 18. GCC 14.2 has its own fault
            # with -march=native there: it emits an SVE2 `whilewr` the
            # assembler rejects.
            if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_CXX_COMPILER_VERSION VERSION_LESS 14)
                message(WARNING
                    "MTL5_NATIVE_ARCH: '${MTL5_NATIVE_ARCH_FLAGS}' enables scalable SVE, and GCC "
                    "${CMAKE_CXX_COMPILER_VERSION} code built for it can turn a thrown exception "
                    "into std::terminate on some CPUs (issue 1016). Use Clang; or GCC 14 or later "
                    "(GCC 14.2 also needs --param=vect-max-version-for-alias-checks=0 there, or it "
                    "emits an SVE2 whilewr the assembler rejects); or add -msve-vector-bits=<bits> "
                    "to MTL5_NATIVE_ARCH_FLAGS.")
            endif()
            if(NOT MTL5_WITH_HIGHWAY)
                # No Highway targets to choose.
            elseif(MTL5_NATIVE_SCALABLE_SVE)
                message(WARNING
                    "MTL5_NATIVE_ARCH: '${MTL5_NATIVE_ARCH_FLAGS}' enables scalable SVE, and "
                    "MTL5_NATIVE_SCALABLE_SVE=ON keeps Highway's scalable target. "
                    "The reductions (dot, sum of squares, row-major GEMV) and the float/double "
                    "GEMM are vector-length agnostic there, but mtl::simd::batch has one lane, "
                    "so the other batch kernels are scalar (#427). Leave "
                    "MTL5_NATIVE_SCALABLE_SVE OFF for NEON, or add -msve-vector-bits=<bits> "
                    "to MTL5_NATIVE_ARCH_FLAGS for fixed-length SVE (#720).")
            else()
                target_compile_definitions(mtl5 INTERFACE
                    $<BUILD_INTERFACE:$<${_mtl5_scalable_genex}:HWY_DISABLED_TARGETS=HWY_ALL_SVE>>)
                message(STATUS
                    "MTL5_NATIVE_ARCH: scalable SVE detected (${_mtl5_scalable_configs}); Highway's "
                    "SVE targets are disabled there so mtl::simd uses NEON (#720, "
                    "MTL5_NATIVE_SCALABLE_SVE=ON keeps SVE)")
            endif()
        endif()
    endif()
endif()

# Route mtl::mult through the native blocked GEMM / SIMD GEMV path (epic #82).
# Off by default so the generic path is the baseline; the benchmark gate (#93)
# turns it on for the `native-fast` build. BUILD_INTERFACE only.
if(MTL5_NATIVE_FAST_GEMM)
    target_compile_definitions(mtl5 INTERFACE $<BUILD_INTERFACE:MTL5_NATIVE_FAST_GEMM>)
endif()

# The interleave width of the generic row kernels (#772), for every type and
# kernel: include/mtl/interface/interleave_rows.hpp. Empty keeps the measured
# per-type default; benchmarks/bench_interleave_rows reports the fastest width.
# BUILD_INTERFACE only: a downstream build passes -DMTL5_INTERLEAVE_ROWS itself.
set(MTL5_INTERLEAVE_ROWS "" CACHE STRING
    "Rows the generic gemv/trmv/forward substitution interleave (1-64; empty = per-type default)")
if(NOT MTL5_INTERLEAVE_ROWS STREQUAL "")
    if(NOT MTL5_INTERLEAVE_ROWS MATCHES "^[1-9][0-9]?$" OR MTL5_INTERLEAVE_ROWS GREATER 64)
        message(FATAL_ERROR "MTL5_INTERLEAVE_ROWS must be an integer from 1 to 64, got '${MTL5_INTERLEAVE_ROWS}'")
    endif()
    target_compile_definitions(mtl5 INTERFACE $<BUILD_INTERFACE:MTL5_INTERLEAVE_ROWS=${MTL5_INTERLEAVE_ROWS}>)
endif()

# Choose that width at run time instead, from the CPU (#778):
# include/mtl/interface/interleave_runtime.hpp. Compiles each of those kernels
# at five widths for float and double, so it is off by default. BUILD_INTERFACE
# only: a downstream build defines MTL5_INTERLEAVE_RUNTIME itself.
option(MTL5_INTERLEAVE_RUNTIME "Choose the generic row kernels' interleave width at run time (#778)" OFF)
if(MTL5_INTERLEAVE_RUNTIME)
    target_compile_definitions(mtl5 INTERFACE $<BUILD_INTERFACE:MTL5_INTERLEAVE_RUNTIME>)
endif()

# Sanitizers for in-tree builds (tests/benchmarks): pass a comma-separated list,
# e.g. -DMTL5_SANITIZE=address,undefined. BUILD_INTERFACE only so it never leaks
# into installed/exported flags. Used to validate the packing + micro-kernel
# (#91). Not for MSVC (use its own /fsanitize separately).
set(MTL5_SANITIZE "" CACHE STRING "Sanitizers for in-tree builds (e.g. address,undefined)")
if(MTL5_SANITIZE AND NOT MSVC)
    target_compile_options(mtl5 INTERFACE
        $<BUILD_INTERFACE:-fsanitize=${MTL5_SANITIZE};-fno-omit-frame-pointer;-g>)
    target_link_options(mtl5 INTERFACE
        $<BUILD_INTERFACE:-fsanitize=${MTL5_SANITIZE}>)
endif()

if(MTL5_WITH_BLAS)
    find_package(BLAS REQUIRED)
    # A library given by hand on Windows (-DBLAS_LIBRARIES=C:\...\x.lib, as
    # benchmarks/run_sweeps.ps1 does) keeps its backslashes, and the probes
    # below write BLAS_LIBRARIES into a generated CMakeLists.txt, where "\U"
    # is a syntax error (#1113). CMake paths use forward slashes.
    if(WIN32)
        string(REPLACE "\\" "/" BLAS_LIBRARIES "${BLAS_LIBRARIES}")
    endif()
    target_compile_definitions(mtl5 INTERFACE MTL5_HAS_BLAS)
    target_link_libraries(mtl5 INTERFACE ${BLAS_LIBRARIES})
endif()

# ?gemmt, the triangular-output product (#656), is a BLAS extension: MKL,
# BLIS and recent OpenBLAS export it; reference BLAS before 3.12 and
# older OpenBLAS do not. Re-checked on every configure for the same reason as
# the vendor checks below. Without it gemmt takes its generic path.
#
# Linking dgemmt_ is not enough. OpenBLAS 0.3.26 (Ubuntu 24.04's) exports it
# but checks lda against B's row count and ldb against A's, so a valid call
# with k > n is rejected through xerbla and leaves C unwritten; 0.3.27 fixed
# the check. The probe therefore runs such a call, n = 1 and k = 2, and uses
# ?gemmt only if it gets the right answer. Not when cross-compiling, where the
# program cannot run: gemmt then keeps its generic path.
set(MTL5_BLAS_HAS_GEMMT OFF)
if(MTL5_WITH_BLAS)
    include(CheckCXXSourceCompiles)
    include(CMakePushCheckState)
    cmake_push_check_state(RESET)
    set(CMAKE_REQUIRED_QUIET ON)
    set(CMAKE_REQUIRED_LIBRARIES ${BLAS_LIBRARIES})
    unset(MTL5_BLAS_HAS_GEMMT CACHE)
    unset(MTL5_BLAS_GEMMT_LINKS CACHE)
    unset(MTL5_BLAS_GEMMT_WORKS CACHE)
    set(_mtl5_gemmt_probe [[
        extern "C" void dgemmt_(const char*, const char*, const char*, const int*,
                                const int*, const double*, const double*, const int*,
                                const double*, const int*, const double*, double*,
                                const int*);
        int main() {
            // C (1x1) = A (1x2) * B (2x1): lda = 1, ldb = 2.
            const int n = 1, k = 2, lda = 1, ldb = 2, ldc = 1;
            const double alpha = 1.0, beta = 0.0;
            const double A[2] = {1.0, 2.0}, B[2] = {3.0, 4.0};
            double C = 0.0;
            dgemmt_("L", "N", "N", &n, &k, &alpha, A, &lda, B, &ldb, &beta, &C, &ldc);
            return C == 11.0 ? 0 : 1;
        }]])
    check_cxx_source_compiles("${_mtl5_gemmt_probe}" MTL5_BLAS_GEMMT_LINKS)
    if(MTL5_BLAS_GEMMT_LINKS AND NOT CMAKE_CROSSCOMPILING)
        include(CheckCXXSourceRuns)
        check_cxx_source_runs("${_mtl5_gemmt_probe}" MTL5_BLAS_GEMMT_WORKS)
        if(MTL5_BLAS_GEMMT_WORKS)
            set(MTL5_BLAS_HAS_GEMMT ON)
        endif()
    endif()
    cmake_pop_check_state()
    if(MTL5_BLAS_HAS_GEMMT)
        target_compile_definitions(mtl5 INTERFACE MTL5_BLAS_HAS_GEMMT)
        message(STATUS "BLAS ?gemmt: found")
    elseif(MTL5_BLAS_GEMMT_LINKS AND CMAKE_CROSSCOMPILING)
        message(STATUS "BLAS ?gemmt: links, not probed when cross-compiling (gemmt uses its generic path)")
    elseif(MTL5_BLAS_GEMMT_LINKS)
        message(STATUS "BLAS ?gemmt: links but fails its probe (gemmt uses its generic path)")
    else()
        message(STATUS "BLAS ?gemmt: not found (gemmt uses its generic path)")
    endif()
endif()

if(MTL5_WITH_LAPACK)
    find_package(LAPACK REQUIRED)
    # A library given by hand on Windows (-DLAPACK_LIBRARIES=C:\...\x.lib, as
    # benchmarks/run_sweeps.ps1 does) keeps its backslashes, and the probes
    # below write LAPACK_LIBRARIES into a generated CMakeLists.txt, where "\U"
    # is a syntax error (#1113). CMake paths use forward slashes.
    # FindLAPACK runs FindBLAS again, which sets BLAS_LIBRARIES from the
    # cache once more: both are normalized here.
    if(WIN32)
        string(REPLACE "\\" "/" LAPACK_LIBRARIES "${LAPACK_LIBRARIES}")
        string(REPLACE "\\" "/" BLAS_LIBRARIES "${BLAS_LIBRARIES}")
    endif()
    target_compile_definitions(mtl5 INTERFACE MTL5_HAS_LAPACK)
    target_link_libraries(mtl5 INTERFACE ${LAPACK_LIBRARIES})
endif()

# Which vendor the BLAS/LAPACK libraries are (#640), found by the symbol that
# vendor's thread control exports, not by a guess at run time. A vendor call
# made inside an MTL5 region runs on one thread where the control's scope is
# the calling thread (MKL, BLIS); OpenBLAS's is the whole process, so it is
# only reported. See include/mtl/interface/vendor_threads.hpp. A generic
# libblas.so.3 that forwards to a vendor without exporting its control (the
# Debian BLIS one) is detected as no vendor: name the vendor with BLA_VENDOR.
if(MTL5_WITH_BLAS OR MTL5_WITH_LAPACK)
    include(CheckCXXSourceCompiles)
    include(CMakePushCheckState)
    cmake_push_check_state(RESET)
    set(CMAKE_REQUIRED_QUIET ON)
    set(CMAKE_REQUIRED_LIBRARIES ${BLAS_LIBRARIES} ${LAPACK_LIBRARIES})
    # Re-checked on every configure: the results are cached, and a build tree
    # reconfigured with another BLA_VENDOR must not keep the old vendor's.
    unset(MTL5_BLAS_HAS_MKL_THREADS CACHE)
    unset(MTL5_BLAS_HAS_BLIS_THREADS CACHE)
    unset(MTL5_BLAS_HAS_OPENBLAS_THREADS CACHE)
    unset(MTL5_BLAS_IS_AOCL CACHE)
    check_cxx_source_compiles([[
        extern "C" int MKL_Set_Num_Threads_Local(int);
        int main() { return MKL_Set_Num_Threads_Local(0); }]] MTL5_BLAS_HAS_MKL_THREADS)
    check_cxx_source_compiles([[
        extern "C" void bli_thread_set_num_threads(long long);
        int main() { bli_thread_set_num_threads(1); return 0; }]] MTL5_BLAS_HAS_BLIS_THREADS)
    # AMD's AOCL-BLAS is a BLIS (#1113): its thread control is BLIS's, and it
    # is treated as BLIS. Only its own symbols tell it apart, for the message.
    # The probe calls the symbol, so the link needs it; it is not run.
    if(MTL5_BLAS_HAS_BLIS_THREADS)
        check_cxx_source_compiles([[
            extern "C" bool bli_aocl_enable_instruction_query(void);
            int main() { return bli_aocl_enable_instruction_query() ? 0 : 1; }]] MTL5_BLAS_IS_AOCL)
    endif()
    check_cxx_source_compiles([[
        extern "C" void openblas_set_num_threads(int);
        int main() { openblas_set_num_threads(1); return 0; }]] MTL5_BLAS_HAS_OPENBLAS_THREADS)
    # BLIS made its thread setting thread-local in 1.0 (unless built with
    # BLIS_DISABLE_TLS); in 0.9 it is one process-wide value, so a cap set on
    # a worker would make the application's direct calls serial too. Whether
    # it is per-thread is measured, not read from a version number: a worker
    # thread sets 1, and the main thread must still read 4. Not when cross-
    # compiling, where the program cannot run: BLIS is then left uncapped.
    set(MTL5_BLAS_BLIS_PER_THREAD OFF)
    if(MTL5_BLAS_HAS_BLIS_THREADS AND NOT CMAKE_CROSSCOMPILING)
        include(CheckCXXSourceRuns)
        find_package(Threads REQUIRED)
        # BLAS alone, where BLIS's thread control is: this program runs, and
        # a LAPACK that needs a library found only on LD_LIBRARY_PATH would
        # stop it loading. AOCL-LAPACK (libflame) needs its libaoclutils.so so
        # (#1113); gcc's --as-needed on Ubuntu dropped it, clang's link kept it.
        if(BLAS_LIBRARIES)
            set(CMAKE_REQUIRED_LIBRARIES ${BLAS_LIBRARIES})
        endif()
        list(APPEND CMAKE_REQUIRED_LIBRARIES Threads::Threads)
        unset(MTL5_BLAS_BLIS_THREAD_LOCAL CACHE)
        check_cxx_source_runs([[
            #include <thread>
            extern "C" void bli_thread_set_num_threads(long long);
            extern "C" long long bli_thread_get_num_threads(void);
            int main() {
                bli_thread_set_num_threads(4);
                std::thread t([] { bli_thread_set_num_threads(1); });
                t.join();
                return bli_thread_get_num_threads() == 4 ? 0 : 1;
            }]] MTL5_BLAS_BLIS_THREAD_LOCAL)
        if(MTL5_BLAS_BLIS_THREAD_LOCAL)
            set(MTL5_BLAS_BLIS_PER_THREAD ON)
        endif()
    endif()
    cmake_pop_check_state()
    if(MTL5_BLAS_HAS_MKL_THREADS)
        set(MTL5_BLAS_VENDOR mkl)
    elseif(MTL5_BLAS_HAS_BLIS_THREADS)
        set(MTL5_BLAS_VENDOR blis)
    elseif(MTL5_BLAS_HAS_OPENBLAS_THREADS)
        set(MTL5_BLAS_VENDOR openblas)
    else()
        set(MTL5_BLAS_VENDOR "")
    endif()
    if(MTL5_BLAS_VENDOR)
        string(TOUPPER "${MTL5_BLAS_VENDOR}" _vendor)
        target_compile_definitions(mtl5 INTERFACE MTL5_BLAS_VENDOR_${_vendor})
        set(_blis_kind "")
        if(MTL5_BLAS_VENDOR STREQUAL "blis" AND MTL5_BLAS_IS_AOCL)
            # The name only (#1113): AOCL-BLAS is handled as BLIS in every other
            # way, but a result must say which library it measured.
            target_compile_definitions(mtl5 INTERFACE MTL5_BLAS_BLIS_AOCL)
            set(_blis_kind "AOCL-BLAS, ")
        endif()
        if(MTL5_BLAS_VENDOR STREQUAL "blis" AND MTL5_BLAS_BLIS_PER_THREAD)
            target_compile_definitions(mtl5 INTERFACE MTL5_BLAS_BLIS_PER_THREAD)
            message(STATUS "BLAS/LAPACK vendor: blis (${_blis_kind}per-thread control: capped in MTL5 regions)")
        elseif(MTL5_BLAS_VENDOR STREQUAL "blis")
            message(STATUS "BLAS/LAPACK vendor: blis (${_blis_kind}process-wide control: not capped in MTL5 regions)")
        else()
            message(STATUS "BLAS/LAPACK vendor: ${MTL5_BLAS_VENDOR}")
        endif()
    else()
        message(STATUS "BLAS/LAPACK vendor: not identified (vendor calls are not capped in MTL5 regions)")
    endif()
endif()

if(MTL5_WITH_ZLIB)
    find_package(ZLIB REQUIRED)
    target_compile_definitions(mtl5 INTERFACE MTL5_HAS_ZLIB)
    target_link_libraries(mtl5 INTERFACE ZLIB::ZLIB)
endif()

# Google Highway (Apache-2.0 / BSD-3-Clause): SIMD backend for mtl::simd.
# Optional, like BLAS/LAPACK — without it mtl::simd uses a portable scalar
# fallback, so MTL5 stays MIT and dependency-free by default. Found if already
# installed, otherwise fetched at a pinned version (reproducible).
if(MTL5_WITH_HIGHWAY)
    find_package(hwy 1.4 QUIET)   # match the pinned FetchContent tag below
    if(NOT hwy_FOUND)
        include(FetchContent)
        set(HWY_ENABLE_TESTS    OFF CACHE BOOL "" FORCE)
        set(HWY_ENABLE_EXAMPLES OFF CACHE BOOL "" FORCE)
        set(HWY_ENABLE_CONTRIB  OFF CACHE BOOL "" FORCE)
        set(HWY_ENABLE_INSTALL  OFF CACHE BOOL "" FORCE)
        FetchContent_Declare(highway
            GIT_REPOSITORY https://github.com/google/highway.git
            GIT_TAG        1.4.0
            GIT_SHALLOW    TRUE)
        # Highway 1.4.0 sets cmake_policy(CMP0111 OLD), a GTest workaround,
        # which newer CMake reports as a deprecation warning on every
        # configure. That is Highway's to fix, not ours, so deprecation
        # warnings are off while it is added. A normal variable, not the cache:
        # unsetting it afterwards restores whatever the user had (-Wdeprecated
        # included) for the rest of MTL5.
        set(CMAKE_WARN_DEPRECATED OFF)
        FetchContent_MakeAvailable(highway)
        unset(CMAKE_WARN_DEPRECATED)
    endif()
    # BUILD_INTERFACE only: a fetched `hwy` target can't be part of MTL5's
    # install export set. Highway is active for in-tree consumers (tests,
    # benchmarks, the native kernels); an installed MTL5 re-enables it against
    # its own Highway, like the BLAS/LAPACK backends.
    target_compile_definitions(mtl5 INTERFACE $<BUILD_INTERFACE:MTL5_HAS_HIGHWAY>)
    target_link_libraries(mtl5 INTERFACE $<BUILD_INTERFACE:hwy>)

    # x86: flags that enable FMA but not Highway's AVX2 target. Highway's x86
    # baselines need AES and CLMUL from SSE4 up (SSE4 is "SSE4.2 plus AES +
    # CLMUL", AVX2 adds BMI2, FMA and F16C), so -march=x86-64-v3, which has no
    # AES or CLMUL, compiles Highway's SSSE3 target: 4 float lanes, not 8. The
    # compiler can still use FMA, and with its default -ffp-contract=fast it
    # fuses some of the multiply-adds Highway issues separately on that target
    # and not others. A kernel's vector body and its scalar tail then round
    # differently, which test_tail_body_agreement reports (#512).
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|i[3-6]86)$" AND NOT MSVC)
        # Each configuration is checked with its own flags, in the order the mtl5
        # targets see them (mtl5_check_config_compiles).
        set(_mtl5_fma_mismatch "")
        set(_mtl5_fma_not_aes_only FALSE)
        # Highway 1.4's AVX2 baseline (hwy/detect_targets.h), with its overrides:
        # AVX2, BMI2 and FMA (or HWY_DISABLE_BMI2_FMA), F16C (or HWY_DISABLE_F16C),
        # and AES and CLMUL (or HWY_DISABLE_PCLMUL_AES).
        set(_mtl5_hwy_avx2_but_aes "defined(__AVX2__) && (defined(HWY_DISABLE_BMI2_FMA) || (defined(__BMI2__) && defined(__FMA__))) && (defined(HWY_DISABLE_F16C) || defined(__F16C__))")
        set(_mtl5_hwy_aes "(defined(HWY_DISABLE_PCLMUL_AES) || (defined(__AES__) && defined(__PCLMUL__)))")
        foreach(_mtl5_config IN LISTS _mtl5_probe_configs)
            if(_mtl5_config STREQUAL "_MTL5_NO_BUILD_TYPE")
                set(_mtl5_label "(no build type)")
            else()
                set(_mtl5_label "${_mtl5_config}")
            endif()
            string(TOUPPER "${_mtl5_config}" _mtl5_config_uc)
            set(_mtl5_var "MTL5_HIGHWAY_FMA_WITHOUT_AVX2_TARGET_${_mtl5_config_uc}")
            mtl5_check_config_compiles("${_mtl5_config}" "
                #if !defined(__FMA__) || (${_mtl5_hwy_avx2_but_aes} && ${_mtl5_hwy_aes})
                #error the flags select Highway's AVX2 target, or do not enable FMA
                #endif
                int main() { return 0; }" ${_mtl5_var})
            if(${_mtl5_var})
                list(APPEND _mtl5_fma_mismatch "${_mtl5_label}")
                # Is AES/CLMUL all that is missing (the x86-64-v3 case)?
                mtl5_check_config_compiles("${_mtl5_config}" "
                    #if !(${_mtl5_hwy_avx2_but_aes})
                    #error more than AES and CLMUL is missing
                    #endif
                    int main() { return 0; }" ${_mtl5_var}_AES_ONLY)
                if(NOT ${_mtl5_var}_AES_ONLY)
                    set(_mtl5_fma_not_aes_only TRUE)
                endif()
            endif()
        endforeach()
        if(_mtl5_fma_mismatch)
            list(JOIN _mtl5_fma_mismatch ", " _mtl5_fma_mismatch)
            set(_mtl5_fma_msg
                "MTL5_WITH_HIGHWAY: the compiler flags for ${_mtl5_fma_mismatch} enable FMA "
                "but not Highway's AVX2 target, so Highway compiles an SSE target: "
                "mtl::simd gets 4 float lanes instead of 8, and the compiler's FMA "
                "contraction makes a kernel's vector body and scalar tail round differently "
                "(test_tail_body_agreement fails). ")
            if(_mtl5_fma_not_aes_only)
                string(APPEND _mtl5_fma_msg
                    "Highway's AVX2 target needs AVX2, BMI2, F16C, AES and CLMUL, and the "
                    "flags lack more than AES and CLMUL. Enable the missing ones if the target "
                    "CPU has them (-mavx2 -mbmi2 -mf16c -maes -mpclmul), or build without FMA "
                    "(-mno-fma), so that no multiply-add is fused.")
            else()
                string(APPEND _mtl5_fma_msg
                    "Only AES and CLMUL are missing, as with -march=x86-64-v3. Add -maes "
                    "-mpclmul to the flags if the target CPU has them, or "
                    "-DHWY_DISABLE_PCLMUL_AES if it does not (MTL5 uses neither). "
                    "-march=native helps only on a host that has AES and CLMUL.")
            endif()
            message(WARNING "${_mtl5_fma_msg}")
        endif()
    endif()
endif()

if(MTL5_WITH_UMFPACK)
    find_path(UMFPACK_INCLUDE_DIR umfpack.h
        PATH_SUFFIXES suitesparse SuiteSparse)
    find_library(UMFPACK_LIBRARY NAMES umfpack)
    if(UMFPACK_INCLUDE_DIR AND UMFPACK_LIBRARY)
        target_compile_definitions(mtl5 INTERFACE MTL5_HAS_UMFPACK)
        target_include_directories(mtl5 INTERFACE ${UMFPACK_INCLUDE_DIR})
        target_link_libraries(mtl5 INTERFACE ${UMFPACK_LIBRARY})
        message(STATUS "UMFPACK found: ${UMFPACK_LIBRARY}")
    else()
        message(FATAL_ERROR "UMFPACK requested but not found. "
            "Install libsuitesparse-dev or set UMFPACK_INCLUDE_DIR and UMFPACK_LIBRARY.")
    endif()
endif()

if(MTL5_WITH_SUPERLU)
    find_path(SUPERLU_INCLUDE_DIR slu_ddefs.h
        PATH_SUFFIXES superlu SuperLU)
    find_library(SUPERLU_LIBRARY NAMES superlu)
    if(SUPERLU_INCLUDE_DIR AND SUPERLU_LIBRARY)
        target_compile_definitions(mtl5 INTERFACE MTL5_HAS_SUPERLU)
        target_include_directories(mtl5 INTERFACE ${SUPERLU_INCLUDE_DIR})
        target_link_libraries(mtl5 INTERFACE ${SUPERLU_LIBRARY})
        message(STATUS "SuperLU found: ${SUPERLU_LIBRARY}")
    else()
        message(FATAL_ERROR "SuperLU requested but not found. "
            "Install libsuperlu-dev or set SUPERLU_INCLUDE_DIR and SUPERLU_LIBRARY.")
    endif()
endif()

if(MTL5_WITH_SUITESPARSE_KLU)
    find_path(KLU_INCLUDE_DIR klu.h
        PATH_SUFFIXES suitesparse SuiteSparse)
    find_library(KLU_LIBRARY NAMES klu)
    find_library(BTF_LIBRARY NAMES btf)
    find_library(AMD_LIBRARY NAMES amd)
    find_library(COLAMD_LIBRARY NAMES colamd)
    find_library(SUITESPARSE_CONFIG_LIBRARY NAMES suitesparseconfig)
    if(KLU_INCLUDE_DIR AND KLU_LIBRARY)
        target_compile_definitions(mtl5 INTERFACE MTL5_HAS_KLU)
        target_include_directories(mtl5 INTERFACE ${KLU_INCLUDE_DIR})
        target_link_libraries(mtl5 INTERFACE ${KLU_LIBRARY})
        foreach(_lib BTF_LIBRARY AMD_LIBRARY COLAMD_LIBRARY SUITESPARSE_CONFIG_LIBRARY)
            if(${_lib})
                target_link_libraries(mtl5 INTERFACE ${${_lib}})
            endif()
        endforeach()
        message(STATUS "KLU found: ${KLU_LIBRARY}")
    else()
        message(FATAL_ERROR "KLU requested but not found. "
            "Install libsuitesparse-dev or set KLU_INCLUDE_DIR and KLU_LIBRARY.")
    endif()
endif()

if(MTL5_WITH_SUITESPARSE_CHOLMOD)
    find_path(CHOLMOD_INCLUDE_DIR cholmod.h
        PATH_SUFFIXES suitesparse SuiteSparse)
    find_library(CHOLMOD_LIBRARY NAMES cholmod)
    if(CHOLMOD_INCLUDE_DIR AND CHOLMOD_LIBRARY)
        target_compile_definitions(mtl5 INTERFACE MTL5_HAS_CHOLMOD)
        target_include_directories(mtl5 INTERFACE ${CHOLMOD_INCLUDE_DIR})
        target_link_libraries(mtl5 INTERFACE ${CHOLMOD_LIBRARY})
        message(STATUS "CHOLMOD found: ${CHOLMOD_LIBRARY}")
    else()
        message(FATAL_ERROR "CHOLMOD requested but not found. "
            "Install libsuitesparse-dev or set CHOLMOD_INCLUDE_DIR and CHOLMOD_LIBRARY.")
    endif()
endif()

if(MTL5_WITH_SUITESPARSE_SPQR)
    find_path(SPQR_INCLUDE_DIR SuiteSparseQR_C.h
        PATH_SUFFIXES suitesparse SuiteSparse)
    find_library(SPQR_LIBRARY NAMES spqr)
    # interface/spqr.hpp calls cholmod_* itself (the matrix, the dense
    # vectors, the workspace), so CHOLMOD is linked directly, not only as
    # SPQR's dependency (#839).
    find_library(CHOLMOD_LIBRARY NAMES cholmod)
    if(SPQR_INCLUDE_DIR AND SPQR_LIBRARY AND CHOLMOD_LIBRARY)
        target_compile_definitions(mtl5 INTERFACE MTL5_HAS_SPQR)
        target_include_directories(mtl5 INTERFACE ${SPQR_INCLUDE_DIR})
        target_link_libraries(mtl5 INTERFACE ${SPQR_LIBRARY} ${CHOLMOD_LIBRARY})
        message(STATUS "SPQR found: ${SPQR_LIBRARY}")
    else()
        message(FATAL_ERROR "SPQR requested but not found. "
            "Install libsuitesparse-dev or set SPQR_INCLUDE_DIR, SPQR_LIBRARY and CHOLMOD_LIBRARY.")
    endif()
endif()

# ── The Metal backend (#1021) ──────────────────────────────────────────────
# Apple GPUs through Metal and Metal Performance Shaders. Metal is an
# Objective-C API, so this is MTL5's one compiled Objective-C++ file, built
# into MTL5::metal; code that links it gets MTL5_HAS_METAL, and with it
# runtime::metal and the MPS dispatch in include/mtl/interface/metal.hpp.
# Header-only MTL5 is unchanged without it.
if(MTL5_WITH_METAL)
    if(NOT APPLE)
        message(FATAL_ERROR "MTL5_WITH_METAL needs an Apple platform (Metal is macOS/iOS only)")
    endif()
    enable_language(OBJCXX)
    add_library(mtl5_metal STATIC src/mtl5_metal.mm)
    add_library(MTL5::metal ALIAS mtl5_metal)
    target_link_libraries(mtl5_metal PUBLIC mtl5
        "-framework Foundation" "-framework Metal" "-framework MetalPerformanceShaders")
    target_compile_definitions(mtl5_metal PUBLIC MTL5_HAS_METAL)
    target_compile_options(mtl5_metal PRIVATE -fobjc-arc)
    set_target_properties(mtl5_metal PROPERTIES
        EXPORT_NAME metal
        OBJCXX_STANDARD 20
        OBJCXX_STANDARD_REQUIRED ON)
endif()

# ── The CUDA backend (#1018) ───────────────────────────────────────────────
# NVIDIA GPUs through cuBLAS and cuSOLVER. The backend is header-only C++
# over the CUDA runtime's C API, so the host compiler builds it and no nvcc
# is needed: MTL5::cuda is an interface target that links the toolkit's
# libraries and defines MTL5_HAS_CUDA, and with it runtime::cuda and the
# dispatch in include/mtl/interface/cuda.hpp. Header-only MTL5 is unchanged
# without it. Point CUDAToolkit_ROOT at a toolkit that CMake does not find.
if(MTL5_WITH_CUDA)
    find_package(CUDAToolkit REQUIRED)
    add_library(mtl5_cuda INTERFACE)
    add_library(MTL5::cuda ALIAS mtl5_cuda)
    # NVRTC compiles MTL5's own kernels at run time (cuda_rtc.hpp, #1123), so the
    # backend stays header-only.
    target_link_libraries(mtl5_cuda INTERFACE mtl5 CUDA::cudart CUDA::cublas CUDA::cusolver CUDA::nvrtc)
    target_compile_definitions(mtl5_cuda INTERFACE MTL5_HAS_CUDA)
    set_target_properties(mtl5_cuda PROPERTIES EXPORT_NAME cuda)
    message(STATUS "CUDA backend: CUDA toolkit ${CUDAToolkit_VERSION} at ${CUDAToolkit_LIBRARY_DIR}")
endif()

# ── The HIP backend (#1019) ────────────────────────────────────────────────
# AMD GPUs through ROCm: rocBLAS and rocSOLVER. Like the CUDA backend it is
# header-only C++ over C APIs, so the host compiler builds it and no hipcc is
# needed: MTL5::hip is an interface target over ROCm's hip::host (which
# defines __HIP_PLATFORM_AMD__), roc::rocblas and roc::rocsolver, and defines
# MTL5_HAS_HIP. Header-only MTL5 is unchanged without it. ROCm is found under
# CMAKE_PREFIX_PATH (typically /opt/rocm).
if(MTL5_WITH_HIP)
    find_package(hip REQUIRED CONFIG)
    find_package(rocblas REQUIRED CONFIG)
    find_package(rocsolver REQUIRED CONFIG)
    # hipRTC compiles MTL5's own kernels at run time (hip_rtc.hpp, #1123), so the
    # backend stays header-only. It ships with hip-dev and hip-runtime-amd.
    find_package(hiprtc REQUIRED CONFIG)
    add_library(mtl5_hip INTERFACE)
    add_library(MTL5::hip ALIAS mtl5_hip)
    target_link_libraries(mtl5_hip INTERFACE mtl5 hip::host roc::rocblas roc::rocsolver hiprtc::hiprtc)
    target_compile_definitions(mtl5_hip INTERFACE MTL5_HAS_HIP)
    set_target_properties(mtl5_hip PROPERTIES EXPORT_NAME hip)
    message(STATUS "HIP backend: HIP ${hip_VERSION}, rocBLAS ${rocblas_VERSION}, rocSOLVER ${rocsolver_VERSION}")
endif()

# ── The Vulkan backend (#1022) ─────────────────────────────────────────────
# GPUs through Vulkan compute: chosen for Qualcomm Adreno, which has no vendor
# BLAS, and portable to any Vulkan 1.0 device. There is no library to wrap, so
# the kernels are MTL5's own GLSL shaders (src/vulkan/*.comp), compiled to
# SPIR-V by glslc and embedded in MTL5::vulkan, a static library built from
# src/mtl5_vulkan.cpp. Code that links it gets MTL5_HAS_VULKAN, and with it
# runtime::vulkan and the dispatch in include/mtl/interface/vulkan.hpp.
# Header-only MTL5 is unchanged without it. Needs the Vulkan headers and
# loader and glslc (libvulkan-dev and glslc on Debian and Ubuntu).
if(MTL5_WITH_VULKAN)
    find_package(Vulkan REQUIRED COMPONENTS glslc)
    set(_mtl5_vk_dir "${CMAKE_CURRENT_BINARY_DIR}/mtl5_vulkan")
    set(_mtl5_vk_spv "")
    # Each entry is <embedded name>:<source>[:<macro>...]. The sgemm shaders are
    # also built with ACCUMULATE, for the later parts of a long inner index,
    # and with UPDATE (C += A * B), for the factorizations' trailing updates.
    # sgemm is also built with SPLIT, whose slices of workgroups each run a part
    # of the inner index of a product with a small C, and sgemm_sum sums the
    # slices (#1222).
    # saxpy2d, srowperm and strsm serve the blocked LU and Cholesky; srowreduce is
    # the row reductions (#1123), srowsoftmax the row softmax (#1120), and
    # sgemmfew the product with a few columns (#1160),
    # srownorm the layer and RMS norms (#1121), and sepilogue the bias,
    # activation and residual on a gemm's result (#1122), and sblockgemv the
    # quantized gemv and sblockgemm the quantized gemm over block_matrix
    # weights (#1124), sblockgather the row gather (embedding lookup) from
    # them, srope rotary position embedding, and skvappend and sattention the
    # binary16 KV append and causal attention over it (#1137), and
    # spixelshuffle the patch merge of vision encoders and saddrows and
    # sblockaddrows (sblockgather with ADD_ROWS) their position embeddings
    # (#1148). The _split
    # shaders share a long row among many workgroups (#1170).
    foreach(entry sgemm:sgemm sgemm_acc:sgemm:ACCUMULATE sgemm_split:sgemm:SPLIT sgemm_sum:sgemm_sum sgemm_staged:sgemm_staged
                  sgemm_staged_acc:sgemm_staged:ACCUMULATE sgemm_upd:sgemm:UPDATE
                  sgemm_staged_upd:sgemm_staged:UPDATE sgemv:sgemv sgemvt:sgemv:TRANSPOSED sgemmfew:sgemmfew sgemmfewt:sgemmfew:TRANSPOSED saxpy2d:saxpy2d srowperm:srowperm strsm:strsm
                  srowreduce:srowreduce srowsoftmax:srowsoftmax
                  srowsoftmax_inplace:srowsoftmax:INPLACE srownorm:srownorm srownorm_inplace:srownorm:INPLACE
                  srownorm_split:srownorm_split srowsoftmax_split:srowsoftmax_split srowreduce_split:srowreduce_split
                  sepilogue:sepilogue sblockgemv:sblockgemv sblockgemm:sblockgemm sblockgather:sblockgather srope:srope
                  skvappend:skvappend sattention:sattention sself_attention:sattention:SELF spixelshuffle:spixelshuffle
                  saddrows:saddrows saddrows_inplace:saddrows:INPLACE sblockaddrows:sblockgather:ADD_ROWS
                  sblockaddrows_inplace:sblockgather:ADD_ROWS:INPLACE)
        string(REPLACE ":" ";" _parts "${entry}")
        list(GET _parts 0 _name)
        list(GET _parts 1 shader)
        set(_defs "")
        list(LENGTH _parts _n)
        if(_n GREATER 2)
            # Every part after the source is a macro (sblockaddrows_inplace has two).
            list(SUBLIST _parts 2 -1 _macros)
            foreach(_macro IN LISTS _macros)
                list(APPEND _defs "-D${_macro}")
            endforeach()
        endif()
        set(_src "${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/${shader}.comp")
        set(_spv "${_mtl5_vk_dir}/${_name}.spv")
        add_custom_command(OUTPUT "${_spv}"
            COMMAND ${CMAKE_COMMAND} -E make_directory "${_mtl5_vk_dir}"
            COMMAND Vulkan::glslc -O --target-env=vulkan1.0 ${_defs} -o "${_spv}" "${_src}"
            DEPENDS "${_src}"
            COMMENT "Compiling the Vulkan shader ${shader}.comp ${_defs} to SPIR-V"
            VERBATIM)
        list(APPEND _mtl5_vk_spv "${_spv}")
    endforeach()
    list(JOIN _mtl5_vk_spv "|" _mtl5_vk_inputs)
    add_custom_command(OUTPUT "${_mtl5_vk_dir}/mtl5_vulkan_spirv.h"
        COMMAND ${CMAKE_COMMAND} "-DOUTPUT=${_mtl5_vk_dir}/mtl5_vulkan_spirv.h" "-DINPUTS=${_mtl5_vk_inputs}"
                -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/EmbedSpirv.cmake"
        DEPENDS ${_mtl5_vk_spv} "${CMAKE_CURRENT_SOURCE_DIR}/cmake/EmbedSpirv.cmake"
        COMMENT "Embedding the Vulkan shaders"
        VERBATIM)
    add_library(mtl5_vulkan STATIC src/mtl5_vulkan.cpp "${_mtl5_vk_dir}/mtl5_vulkan_spirv.h")
    add_library(MTL5::vulkan ALIAS mtl5_vulkan)
    target_include_directories(mtl5_vulkan PRIVATE "${_mtl5_vk_dir}")
    target_link_libraries(mtl5_vulkan PUBLIC mtl5 Vulkan::Vulkan)
    target_compile_definitions(mtl5_vulkan PUBLIC MTL5_HAS_VULKAN)
    set_target_properties(mtl5_vulkan PROPERTIES
        EXPORT_NAME vulkan
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED ON
        POSITION_INDEPENDENT_CODE ON)
    message(STATUS "Vulkan backend: Vulkan ${Vulkan_VERSION}, glslc ${Vulkan_GLSLC_EXECUTABLE}")
endif()

# ── Subdirectories ───────────────────────────────────────────────────────
if(MTL5_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()

if(MTL5_BUILD_EXAMPLES)
    add_subdirectory(examples)
endif()

if(MTL5_BUILD_BENCHMARKS)
    add_subdirectory(benchmarks)
endif()

# ── One thread pool across shared libraries (#639) ──────────────────────
# Header-only MTL5 gives each shared object built with hidden visibility, and
# each Windows DLL, its own copy of the thread pool. Modules that link
# MTL5::shared_pool get MTL5_SHARED_POOL defined and all use the pool that this
# library holds. Off by default: the header-only build is unchanged.
if(MTL5_SHARED_POOL_LIBRARY)
    add_library(mtl5_pool SHARED src/mtl5_pool.cpp)
    add_library(MTL5::shared_pool ALIAS mtl5_pool)
    target_link_libraries(mtl5_pool PUBLIC mtl5)
    target_compile_definitions(mtl5_pool PUBLIC MTL5_SHARED_POOL PRIVATE MTL5_SHARED_POOL_BUILD)
    set_target_properties(mtl5_pool PROPERTIES
        EXPORT_NAME shared_pool
        CXX_VISIBILITY_PRESET hidden
        VISIBILITY_INLINES_HIDDEN ON
        VERSION ${PROJECT_VERSION}
        SOVERSION ${PROJECT_VERSION_MAJOR})
endif()

# ── Install rules ────────────────────────────────────────────────────────
include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

install(TARGETS mtl5
    EXPORT MTL5Targets
    INCLUDES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
)

if(MTL5_SHARED_POOL_LIBRARY)
    install(TARGETS mtl5_pool
        EXPORT MTL5Targets
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    )
endif()

if(MTL5_WITH_METAL)
    install(TARGETS mtl5_metal
        EXPORT MTL5Targets
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    )
endif()

if(MTL5_WITH_CUDA)
    install(TARGETS mtl5_cuda EXPORT MTL5Targets)
endif()

if(MTL5_WITH_HIP)
    install(TARGETS mtl5_hip EXPORT MTL5Targets)
endif()

if(MTL5_WITH_VULKAN)
    install(TARGETS mtl5_vulkan
        EXPORT MTL5Targets
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    )
endif()

install(DIRECTORY include/mtl
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
    FILES_MATCHING PATTERN "*.hpp"
)

install(FILES "${CMAKE_CURRENT_BINARY_DIR}/include/mtl/version.hpp"
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/mtl
)

# Named test-matrix catalog: the generated data-path header + the .mtx data set
# (universal#1210). Installed consumers pass the installed data dir explicitly to
# mtl::testsuite::by_name(), since the baked-in macro points at the build tree.
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/include/mtl/testsuite_config.hpp"
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/mtl
)
install(DIRECTORY data/testsuite
    DESTINATION ${CMAKE_INSTALL_DATADIR}/mtl5
    FILES_MATCHING PATTERN "*.mtx"
)

install(EXPORT MTL5Targets
    FILE MTL5Targets.cmake
    NAMESPACE MTL5::
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/MTL5
)

configure_package_config_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/cmake/MTL5Config.cmake.in"
    "${CMAKE_CURRENT_BINARY_DIR}/MTL5Config.cmake"
    INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/MTL5
)

write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/MTL5ConfigVersion.cmake"
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMajorVersion
)

install(FILES
    "${CMAKE_CURRENT_BINARY_DIR}/MTL5Config.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/MTL5ConfigVersion.cmake"
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/MTL5
)

# ── Configuration summary ───────────────────────────────────────────────
include(summary)
mtl5_print_configuration_summary()
