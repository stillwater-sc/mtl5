# Auto-discover test sources and create Catch2 test targets per category.
# Each .cpp file becomes target "${prefix}_<filename_stem>" and a CTest entry.

file(GLOB CONCEPT_SRC "concepts/*.cpp")
compile_all("true" "concept" "Tests/concepts" "MTL5::mtl5;Catch2::Catch2WithMain" ${CONCEPT_SRC})

file(GLOB SIMD_SRC "simd/*.cpp")
compile_all("true" "simd" "Tests/simd" "MTL5::mtl5;Catch2::Catch2WithMain" ${SIMD_SRC})

file(GLOB MATH_SRC "math/*.cpp")
compile_all("true" "math" "Tests/math" "MTL5::mtl5;Catch2::Catch2WithMain" ${MATH_SRC})

file(GLOB DETAIL_SRC "detail/*.cpp")
compile_all("true" "detail" "Tests/detail" "MTL5::mtl5;Catch2::Catch2WithMain" ${DETAIL_SRC})

file(GLOB PARALLEL_SRC "parallel/*.cpp")
compile_all("true" "parallel" "Tests/parallel" "MTL5::mtl5;Catch2::Catch2WithMain" ${PARALLEL_SRC})

# The spin_pool as the kernels' pool (#636): the selection test, and the
# threaded factorization and GEMM tests built a second time with
# MTL5_POOL_SPIN, so their bit-identical checks run on it.
target_compile_definitions(parallel_test_pool_select_spin_mt PRIVATE MTL5_POOL_SPIN)
foreach(_spin_src factorization gemm)
    add_executable(op_test_${_spin_src}_spin_mt operation/test_${_spin_src}_mt.cpp)
    target_link_libraries(op_test_${_spin_src}_spin_mt PRIVATE MTL5::mtl5 Catch2::Catch2WithMain)
    target_compile_definitions(op_test_${_spin_src}_spin_mt PRIVATE MTL5_POOL_SPIN)
    set_target_properties(op_test_${_spin_src}_spin_mt PROPERTIES FOLDER "Tests/operation")
    add_test(NAME op_test_${_spin_src}_spin_mt COMMAND op_test_${_spin_src}_spin_mt)
endforeach()

# One thread pool across shared libraries (#639). A test-only copy of the
# mtl5_pool library, two hidden-visibility modules that define
# MTL5_SHARED_POOL by linking it, and one that does not; the executable checks
# that the first two and itself share one pool. Every target is in this
# directory, so on Windows the DLLs land next to the executable.
set(_shared_pool_dir ${CMAKE_CURRENT_SOURCE_DIR}/parallel/shared_pool)
add_library(parallel_shared_pool_lib SHARED ${PROJECT_SOURCE_DIR}/src/mtl5_pool.cpp)
target_link_libraries(parallel_shared_pool_lib PUBLIC MTL5::mtl5)
target_compile_definitions(parallel_shared_pool_lib
    PUBLIC MTL5_SHARED_POOL PRIVATE MTL5_SHARED_POOL_BUILD)
set_target_properties(parallel_shared_pool_lib PROPERTIES
    CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON FOLDER "Tests/parallel")
foreach(_module shared_a shared_b local)
    add_library(parallel_shared_pool_${_module} SHARED ${_shared_pool_dir}/plugin_${_module}.cpp)
    target_link_libraries(parallel_shared_pool_${_module} PRIVATE MTL5::mtl5)
    set_target_properties(parallel_shared_pool_${_module} PROPERTIES
        CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON FOLDER "Tests/parallel")
endforeach()
# The same two modes again with default visibility, so their inline functions
# are exported side by side and must not interpose on each other.
foreach(_module shared_default local_default)
    add_library(parallel_shared_pool_${_module} SHARED ${_shared_pool_dir}/plugin_${_module}.cpp)
    target_link_libraries(parallel_shared_pool_${_module} PRIVATE MTL5::mtl5)
    set_target_properties(parallel_shared_pool_${_module} PROPERTIES FOLDER "Tests/parallel")
endforeach()
target_link_libraries(parallel_shared_pool_shared_a PRIVATE parallel_shared_pool_lib)
target_link_libraries(parallel_shared_pool_shared_b PRIVATE parallel_shared_pool_lib)
target_link_libraries(parallel_shared_pool_shared_default PRIVATE parallel_shared_pool_lib)
add_executable(parallel_test_shared_pool_mt ${_shared_pool_dir}/test_shared_pool_mt.cpp)
target_link_libraries(parallel_test_shared_pool_mt PRIVATE
    parallel_shared_pool_lib parallel_shared_pool_shared_a parallel_shared_pool_shared_b
    parallel_shared_pool_local parallel_shared_pool_local_default
    parallel_shared_pool_shared_default Catch2::Catch2WithMain)
set_target_properties(parallel_test_shared_pool_mt PROPERTIES FOLDER "Tests/parallel")
add_test(NAME parallel_test_shared_pool_mt COMMAND parallel_test_shared_pool_mt)

file(GLOB MAT_SRC "mat/*.cpp")
compile_all("true" "mat" "Tests/mat" "MTL5::mtl5;Catch2::Catch2WithMain" ${MAT_SRC})

file(GLOB VEC_SRC "vec/*.cpp")
compile_all("true" "vec" "Tests/vec" "MTL5::mtl5;Catch2::Catch2WithMain" ${VEC_SRC})

file(GLOB OP_SRC "operation/*.cpp")
compile_all("true" "op" "Tests/operation" "MTL5::mtl5;Catch2::Catch2WithMain" ${OP_SRC})

file(GLOB FUNCTOR_SRC "functor/*.cpp")
compile_all("true" "functor" "Tests/functor" "MTL5::mtl5;Catch2::Catch2WithMain" ${FUNCTOR_SRC})

file(GLOB ITL_SRC "itl/*.cpp")
compile_all("true" "itl" "Tests/itl" "MTL5::mtl5;Catch2::Catch2WithMain" ${ITL_SRC})

file(GLOB IO_SRC "io/*.cpp")
compile_all("true" "io" "Tests/io" "MTL5::mtl5;Catch2::Catch2WithMain" ${IO_SRC})

file(GLOB RECURSION_SRC "recursion/*.cpp")
compile_all("true" "recursion" "Tests/recursion" "MTL5::mtl5;Catch2::Catch2WithMain" ${RECURSION_SRC})

file(GLOB GENERATOR_SRC "generators/*.cpp")
compile_all("true" "generators" "Tests/generators" "MTL5::mtl5;Catch2::Catch2WithMain" ${GENERATOR_SRC})

file(GLOB INTERFACE_SRC "interface/*.cpp")
compile_all("true" "iface" "Tests/interface" "MTL5::mtl5;Catch2::Catch2WithMain" ${INTERFACE_SRC})

# A backend test skips itself without a device (unless MTL5_REQUIRE_<backend>
# is set). ctest reports a run in which every case skipped as skipped, not
# failed, so a machine without the GPU runs the suite green and shows what it
# did not run. It is recognized by Catch2's summary line, in which skipped
# follows passed directly only when nothing failed. Not by the exit code:
# Catch2 3.5 exits with the number of failed assertions, so 4 (its
# all-skipped code) is also four failures (review of #1031). Catch2 leaves
# "0 passed" out of the line when every case skipped ("test cases: 10 | 10
# skipped"), the case of a test file whose every case needs a device (#1120).
function(mtl5_backend_tests_may_skip prefix)
    foreach(src IN LISTS ARGN)
        get_filename_component(name ${src} NAME_WE)
        set_tests_properties(${prefix}_${name} PROPERTIES
            SKIP_REGULAR_EXPRESSION "test cases: +[0-9]+ \\| +(0 passed \\| +)?[0-9]+ skipped\n")
    endforeach()
endfunction()

# The Metal backend (#1021): only with -DMTL5_WITH_METAL=ON, linked to
# MTL5::metal. Each test skips itself on a machine without a Metal device.
if(TARGET mtl5_metal)
    file(GLOB METAL_SRC "metal/*.cpp")
    compile_all("true" "metal" "Tests/metal" "MTL5::metal;Catch2::Catch2WithMain" ${METAL_SRC})
    mtl5_backend_tests_may_skip(metal ${METAL_SRC})
endif()

# The CUDA backend (#1018), only with -DMTL5_WITH_CUDA=ON, which defines
# MTL5::cuda. Each test skips itself on a machine without a CUDA device.
if(TARGET mtl5_cuda)
    file(GLOB CUDA_SRC "cuda/*.cpp")
    compile_all("true" "cuda" "Tests/cuda" "MTL5::cuda;Catch2::Catch2WithMain" ${CUDA_SRC})
    mtl5_backend_tests_may_skip(cuda ${CUDA_SRC})
endif()

# The HIP backend (#1019), only with -DMTL5_WITH_HIP=ON, which defines
# MTL5::hip. Each test skips itself on a machine without a HIP device.
if(TARGET mtl5_hip)
    file(GLOB HIP_SRC "hip/*.cpp")
    compile_all("true" "hip" "Tests/hip" "MTL5::hip;Catch2::Catch2WithMain" ${HIP_SRC})
    mtl5_backend_tests_may_skip(hip ${HIP_SRC})
endif()

# The Vulkan backend (#1022), only with -DMTL5_WITH_VULKAN=ON, linked to
# MTL5::vulkan. Each test skips itself on a machine without a Vulkan device.
if(TARGET mtl5_vulkan)
    file(GLOB VULKAN_SRC "vulkan/*.cpp")
    compile_all("true" "vulkan" "Tests/vulkan" "MTL5::vulkan;Catch2::Catch2WithMain" ${VULKAN_SRC})
    mtl5_backend_tests_may_skip(vulkan ${VULKAN_SRC})
endif()

file(GLOB SPARSE_SRC "sparse/*.cpp")
compile_all("true" "sparse" "Tests/sparse" "MTL5::mtl5;Catch2::Catch2WithMain" ${SPARSE_SRC})

# The threaded solve tests assert BIT-IDENTITY against their serial counterparts
# (#381). That claim is about ACCUMULATION ORDER -- the level-scheduled gather
# visits each row's entries in the same increasing-column order the serial CSC
# scatter does -- and it is true at the source level.
#
# FP contraction does not change that order; it fuses a multiply and an add. But
# it is applied per-expression, so the compiler may contract one of the two loop
# nests and not the other, and the results then differ in the last ulp. Measured
# under -O3 -march=native: half the entries differ, by ~1 eps relative to the
# solution norm. With contraction off, 0 entries differ on both GCC and Clang.
#
# So these targets pin contraction, which is what makes the order claim testable
# rather than a claim about the optimizer. MSVC needs nothing: /fp:precise is the
# default and does not contract across statements.
#
# The invariants that hold under ANY flags -- determinism across repeated
# threaded runs, and agreement with the serial solve to a measured bound -- are
# asserted inside the tests themselves and are not affected by this.
#
# op_test_mult_ikj makes the same kind of claim for the i-k-j GEMM and the CRS x
# dense product (#549, #550): bit-identical to the i-j-k loop because each C(r,c)
# sees the same terms in the same order. Under -march=x86-64-v3 or on AArch64 the
# i-k-j loop contracts every term to an FMA while the i-j-k reference contracts
# only some, so the bits differ even though the order does not.
#
# op_test_blas_row_loops asserts the same for the row forms of trsm, trmm, symm,
# symv, syrk and syr2k against their old column loops (#724). With contraction
# on, GCC can fuse a product into the next statement's add in the scalar loop
# (alpha*B(i,c) into the first subtraction, say) where the vector loop has
# stored it to the row buffer first: an ulp apart, in the same order.
#
# op_test_trmv_trsv_interleaved asserts the same for the W-row forms of the
# generic trmv, forward substitution and mat*vec against their one-row loops
# (#749, #772): the same terms in the same order, which contraction can fuse in
# one and not the other. op_test_interleave_rows_override does the same for
# the widths the -D overrides set, and op_test_interleave_runtime for each
# width run-time selection can pick (#778).
#
# op_test_gemmt asserts that gemmt's triangle and congruence's result are
# bit-identical to mult_generic, and that a CRS and a dense A give the same bits
# (#656): the same terms in the same order, which the i-k-j, dot-product and
# sparse loops contract differently.
#
# op_test_cholesky_ordering compares cholesky_factor's term-by-term ordering
# (#556) with a reference loop written the same way, bit for bit. That claim is
# about the order of operations too, and needs the same flag.
#
# op_test_householder_textbook does the same for the textbook Householder
# reflector and qr_factor (#559).
#
# op_test_mult_acc_panel_mt asserts that the packed-panel accumulator GEMM (#587)
# is bit-identical to the dot-product kernel it replaced. The packed kernel
# vectorizes across columns, so on an FMA target it can contract acc += a*b
# where the scalar reference does not.
#
# op_test_accumulation_configs_mt compares configuration 1 (the product rounds,
# then the sum) with configuration 2 (fma_accumulator) (#586). Contracting
# acc += a*b turns the first into the second, and the comparison measures nothing.
# op_test_accumulation_solvers_mt runs the same configurations through the solvers.
#
# op_test_dense_direct_accumulator asserts that a plain accumulator in the
# element type gives the void dense factorizations bit for bit (#585): the same
# products in the same order, which contraction can fuse in one and not the other.
#
# itl_test_pc_accumulator asserts the same for the incomplete-factorization
# preconditioners (#585): a plain accumulator reproduces the void path bit for bit.
#
# op_test_spgemm_accumulator asserts the same for spgemm (#585).
#
# op_test_svd_accumulator asserts the same for svd (#585).
#
# op_test_sum_trace_accumulator asserts the same for sum and trace (#585).
#
# itl_test_mg_accumulator asserts the same for the multigrid transfers (#585).
#
# sparse_test_solve_accumulator_policy asserts that the level-scheduled solves,
# with the default and with an `Acc == Value` accumulator (#535), are bit-identical
# to the dense_* scatter references -- the same order-of-operations claim as
# trisolve_level_schedule_mt, broken the same way by contraction.
#
# op_test_ogita_rump_oishi evaluates Corollary 4.7's computable error bound in
# working precision; the corollary is proved for separately rounded operations,
# and a fused multiply-add in that expression changes the bound being tested.
#
# concept_test_shim_genericity compares MTL5 on native_shim with MTL5 on the
# native type underneath, bit for bit where both run the same code (#703).
# Contraction can fuse an operation in one and not the other.
#
# itl_test_krylov_matrix_free asserts that each Krylov solver gives the same
# bits on a stored matrix and on a matrix-free operator wrapping it (#278).
# Those are two instantiations of the solver, and contraction can fuse an
# operation in one and not the other, as for concept_test_shim_genericity: with
# -march=x86-64-v3, idr_s's two instantiations differed in 25 of 40 entries
# while the stored matrix run twice was identical (#753).
#
# sparse_test_supernodal_lu asserts that the panel update (#195) gives the
# column-at-a-time factors bit for bit: the same terms in the same order, but
# the pre-pass's fused, register-tiled GEMV and the column GEMV are two loop
# nests, which contraction can fuse differently. Under GCC -ffp-contract=fast
# with -march=x86-64-v3 the convection-diffusion grid's L differed at panel 2.
#
# sparse_test_native_klu asserts that a 1x1 block's direct solve (#908) gives
# the general per-block path's bits, against a reference loop in the test that
# does the coupling update val -= B(i,j) * y(j) as the solve does. Contraction
# can fuse one and not the other: on AArch64 (SVE2 lane) one entry of a
# bidiagonal solve differed by an ulp.
#
# math_test_pow2_scaling asserts that inside the old band the power-of-two
# scaled Givens rotation (#671) gives the unscaled formula's bits: scaling by
# 2^-e is exact and commutes with every rounding. Contraction can fuse a*a or
# b*b in the test's reference and the other in the header, moving r by an ulp.
if(NOT MSVC)
    foreach(mt_target sparse_test_supernodal_ldlt_mt
                      sparse_test_supernodal_lu_mt
                      sparse_test_supernodal_lu
                      sparse_test_native_klu
                      sparse_test_trisolve_level_schedule_mt
                      op_test_mult_ikj
                      op_test_blas_row_loops
                      op_test_trmv_trsv_interleaved
                      op_test_interleave_rows_override
                      op_test_interleave_runtime
                      op_test_gemmt
                      op_test_cholesky_ordering
                      op_test_householder_textbook
                      op_test_mult_acc_panel_mt
                      op_test_accumulation_configs_mt
                      op_test_accumulation_solvers_mt
                      op_test_dense_direct_accumulator
                      itl_test_pc_accumulator
                      op_test_spgemm_accumulator
                      op_test_svd_accumulator
                      op_test_sum_trace_accumulator
                      itl_test_mg_accumulator
                      op_test_ogita_rump_oishi
                      math_test_pow2_scaling
                      concept_test_shim_genericity
                      itl_test_krylov_matrix_free
                      sparse_test_solve_accumulator_policy)
        if(TARGET ${mt_target})
            target_compile_options(${mt_target} PRIVATE -ffp-contract=off)
        endif()
    endforeach()
endif()

# math_test_error_free checks that the error-free transformations hold under
# the most aggressive contraction setting the header supports: error_free.hpp
# switches contraction off for split and two_product_dekker itself, so the test
# does the opposite of the targets above. GCC honours its optimize region under
# -ffp-contract=fast; Clang's plain -ffp-contract=fast overrides pragmas, so
# Clang gets -ffp-contract=fast-honor-pragmas where it has it (LLVM Clang 12+;
# Apple Clang does not), and else its default, -ffp-contract=on, which honours
# the pragma too. It bites wherever the target has an FMA (the ARM64 runners);
# -ffast-math stays unsupported.
if(NOT MSVC AND TARGET math_test_error_free)
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        include(CheckCXXCompilerFlag)
        check_cxx_compiler_flag(-ffp-contract=fast-honor-pragmas MTL5_HAS_FP_CONTRACT_HONOR_PRAGMAS)
        if(MTL5_HAS_FP_CONTRACT_HONOR_PRAGMAS)
            target_compile_options(math_test_error_free PRIVATE -ffp-contract=fast-honor-pragmas)
        else()
            target_compile_options(math_test_error_free PRIVATE -ffp-contract=on)
        endif()
    else()
        target_compile_options(math_test_error_free PRIVATE -ffp-contract=fast)
    endif()
endif()

file(GLOB ARRAY_SRC "array/*.cpp")
compile_all("true" "array" "Tests/array" "MTL5::mtl5;Catch2::Catch2WithMain" ${ARRAY_SRC})

file(GLOB TENSOR_SRC "tensor/*.cpp")
compile_all("true" "tensor" "Tests/tensor" "MTL5::mtl5;Catch2::Catch2WithMain" ${TENSOR_SRC})

file(GLOB UTIL_SRC "util/*.cpp")
compile_all("true" "util" "Tests/util" "MTL5::mtl5;Catch2::Catch2WithMain" ${UTIL_SRC})

target_include_directories(util_test_bench_median PRIVATE ${PROJECT_SOURCE_DIR})

# -- Provenance escaping probe (#443) ----------------------------------------
# util/test_provenance_escaping.cpp asserts that a value survives cmake/
# GitInfo.cmake byte for byte. Generate the header it checks, from a value
# carrying every hazard at once: Windows backslashes (which become bogus \f and
# \b escapes), an embedded quote (which ends the literal early), and CRLF plus a
# bare newline (which an earlier implementation discarded).
#
# The expected bytes are handed to the test through string(HEX), which has no
# backslash handling of its own, so the expectation cannot be dragged along by a
# broken escaper.
#
# This ran as a `cmake -P` script that invoked ${CMAKE_CXX_COMPILER} directly.
# That cannot work under MSVC -- cl.exe needs the developer environment, which
# the ctest step does not have -- so it failed on the one platform whose flags
# and CRLF line endings motivate the escaping in the first place. Compiling it as
# an ordinary test target uses whatever toolchain the build already configured.
set(_prov_dir ${CMAKE_CURRENT_BINARY_DIR}/provenance_probe)
set(_prov_hostile "/I C:\\foo\\bar /D S=\"q\"\r\nsecond\nthird -Wall")
execute_process(
    COMMAND ${CMAKE_COMMAND}
            -DSRC_DIR=${PROJECT_SOURCE_DIR}
            -DTEMPLATE=${PROJECT_SOURCE_DIR}/include/mtl/build_info.hpp.in
            -DOUTPUT=${_prov_dir}/build_info.hpp
            -DCXX_FLAGS=${_prov_hostile}
            -DCMAKE_TYPE=Release
            -P ${PROJECT_SOURCE_DIR}/cmake/GitInfo.cmake
    RESULT_VARIABLE _prov_rc
    OUTPUT_QUIET ERROR_VARIABLE _prov_err)
if(NOT _prov_rc EQUAL 0)
    message(FATAL_ERROR "GitInfo.cmake failed for the provenance probe: ${_prov_err}")
endif()

string(HEX "${_prov_hostile}" _prov_hex)
string(REGEX REPLACE "(..)" "0x\\1," _prov_bytes "${_prov_hex}")
file(WRITE ${_prov_dir}/expected.hpp
     "// Generated by tests/unit/CMakeLists.txt -- do not edit.\n"
     "#pragma once\n"
     "#define MTL5_TEST_PROVENANCE_EXPECTED_BYTES ${_prov_bytes}\n")

target_include_directories(util_test_provenance_escaping PRIVATE ${CMAKE_CURRENT_BINARY_DIR})

# -- Compile-failure tests ---------------------------------------------------
# Each source in compile_fail/ MUST NOT compile. The targets are
# EXCLUDE_FROM_ALL and are built on demand by ctest, so a normal build is
# unaffected.
#
# These use PASS_REGULAR_EXPRESSION rather than WILL_FAIL deliberately: WILL_FAIL
# passes whenever the build returns non-zero, so a typo in the test source would
# make it pass green while proving nothing. Matching the expected diagnostic
# instead means the test only passes when compilation fails for the RIGHT reason.
# Each source declares that diagnostic in an "// EXPECT-ERROR: <regex>" line.
#
# Every test runs `cmake --build` on this one build tree, and two builds of one
# tree at once collide (ninja and make lock or rewrite shared state), so under
# `ctest -j` a test can fail with the collision's message instead of its
# diagnostic. RESOURCE_LOCK runs them one at a time; other tests still run
# alongside.
if(CMAKE_CONFIGURATION_TYPES)
    set(_cf_config --config $<CONFIG>)
else()
    set(_cf_config "")
endif()

file(GLOB COMPILE_FAIL_SRC "compile_fail/*.cpp")
foreach(cf_src ${COMPILE_FAIL_SRC})
    get_filename_component(cf_stem ${cf_src} NAME_WE)
    set(cf_target compile_fail_${cf_stem})

    file(STRINGS ${cf_src} cf_expect REGEX "^// EXPECT-ERROR: ")
    if(NOT cf_expect)
        message(FATAL_ERROR
            "${cf_src} has no '// EXPECT-ERROR: <regex>' line; a compile-failure "
            "test without one cannot verify why it failed.")
    endif()
    string(REGEX REPLACE "^// EXPECT-ERROR: " "" cf_expect "${cf_expect}")

    add_executable(${cf_target} EXCLUDE_FROM_ALL ${cf_src})
    target_link_libraries(${cf_target} PRIVATE MTL5::mtl5)
    set_target_properties(${cf_target} PROPERTIES FOLDER "Tests/compile_fail")

    add_test(NAME ${cf_target}
             COMMAND ${CMAKE_COMMAND} --build ${CMAKE_BINARY_DIR}
                     --target ${cf_target} ${_cf_config})
    set_tests_properties(${cf_target} PROPERTIES
        PASS_REGULAR_EXPRESSION "${cf_expect}"
        LABELS "compile_fail"
        RESOURCE_LOCK mtl5_build_tree)
endforeach()

# -- Death tests ---------------------------------------------------------------
# A death test makes one call that must fail an assertion, chosen by its
# argument. The source undefines NDEBUG, so it runs in every build type, and
# turns SIGABRT into a normal exit, because ctest counts a signal as a failure
# even when the output matches. The test passes only when the output names the
# expected assertion. (The aliased-mult death tests of #696 are gone: since #840
# and #855, mult computes an aliased output through a temporary instead.)
#
# Not on MSVC: its debug CRT can report a failed assertion in a dialog, which
# would hang a CI runner instead of failing.
if(NOT MSVC)
    # A move of another size into a non-owning object aborts in every build
    # (#856): a dense_vector or dense2D over a caller's buffer, an ndarray view.
    add_executable(death_test_nonowning_move death/nonowning_move.cpp)
    target_link_libraries(death_test_nonowning_move PRIVATE MTL5::mtl5)
    set_target_properties(death_test_nonowning_move PROPERTIES FOLDER "Tests/death")
    add_test(NAME death_test_nonowning_move_vector COMMAND death_test_nonowning_move vector)
    add_test(NAME death_test_nonowning_move_matrix COMMAND death_test_nonowning_move matrix)
    add_test(NAME death_test_nonowning_move_ndarray COMMAND death_test_nonowning_move ndarray)
    set_tests_properties(death_test_nonowning_move_vector death_test_nonowning_move_matrix
                         PROPERTIES PASS_REGULAR_EXPRESSION
                         "mtl5: contiguous_memory_block: move-assigning a block of another size"
                         LABELS "death")
    set_tests_properties(death_test_nonowning_move_ndarray PROPERTIES
        PASS_REGULAR_EXPRESSION "mtl5: ndarray: move-assigning an array of another shape to a view"
        LABELS "death")

    # The shape assertions of the matrix expressions (#824).
    add_executable(death_test_mat_expr_shape death/mat_expr_shape.cpp)
    target_link_libraries(death_test_mat_expr_shape PRIVATE MTL5::mtl5)
    set_target_properties(death_test_mat_expr_shape PROPERTIES FOLDER "Tests/death")
    add_test(NAME death_test_mat_expr_shape_sum COMMAND death_test_mat_expr_shape sum)
    set_tests_properties(death_test_mat_expr_shape_sum PROPERTIES
        PASS_REGULAR_EXPRESSION "e1_\\.num_rows\\(\\) == e2_\\.num_rows\\(\\)" LABELS "death")
    add_test(NAME death_test_mat_expr_shape_product COMMAND death_test_mat_expr_shape product)
    set_tests_properties(death_test_mat_expr_shape_product PROPERTIES
        PASS_REGULAR_EXPRESSION "e1_\\.num_cols\\(\\) == e2_\\.num_rows\\(\\)" LABELS "death")

    # The element-access assertions of block_matrix_view and the MX schemes (#826).
    add_executable(death_test_mat_index_asserts death/mat_index_asserts.cpp)
    target_link_libraries(death_test_mat_index_asserts PRIVATE MTL5::mtl5)
    set_target_properties(death_test_mat_index_asserts PROPERTIES FOLDER "Tests/death")
    add_test(NAME death_test_mat_index_asserts_block_row COMMAND death_test_mat_index_asserts block_row)
    set_tests_properties(death_test_mat_index_asserts_block_row PROPERTIES
        PASS_REGULAR_EXPRESSION "r < rows_" LABELS "death")
    add_test(NAME death_test_mat_index_asserts_decode_element COMMAND death_test_mat_index_asserts decode_element)
    set_tests_properties(death_test_mat_index_asserts_decode_element PROPERTIES
        PASS_REGULAR_EXPRESSION "j < block_size" LABELS "death")
endif()

# The genericity tests over the number type (#703) carry the `generic` label,
# so `ctest -L generic` runs them alone. They are ordinary unit tests and run
# in Tier 1 on every platform.
foreach(_generic_test concept_test_native_shim concept_test_shim_genericity)
    if(TEST ${_generic_test})
        set_tests_properties(${_generic_test} PROPERTIES LABELS generic)
    endif()
endforeach()

# A bad argument to a BLAS or LAPACK routine is reported by its error handler,
# xerbla, which prints "** On entry to DSYEV parameter number 5 had an illegal
# value". Reference LAPACK's xerbla then ends the process with status 0, so a
# test that reaches it stops early and still passes; OpenBLAS's xerbla prints
# and returns. Either way the message means MTL5 called the library wrongly,
# so it fails the test (#849: syev and gesdd on an empty matrix).
if(MTL5_WITH_BLAS OR MTL5_WITH_LAPACK)
    get_property(_unit_tests DIRECTORY PROPERTY TESTS)
    foreach(_unit_test IN LISTS _unit_tests)
        set_property(TEST ${_unit_test} APPEND PROPERTY FAIL_REGULAR_EXPRESSION "had an illegal value")
    endforeach()
endif()
