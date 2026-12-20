include(FetchContent)

FetchContent_Declare(
    Catch2
    GIT_REPOSITORY https://github.com/catchorg/Catch2.git
    GIT_TAG        v3.5.2
)
FetchContent_MakeAvailable(Catch2)

list(APPEND CMAKE_MODULE_PATH ${catch2_SOURCE_DIR}/extras)
include(Catch2Testing OPTIONAL)

# Test-only support headers (#703): native_shim, a user-defined number type
# for checking that MTL5 stays generic over the number type. Every test under
# tests/ includes them as <mtl5_test/...>. They are not under include/mtl, so
# they are not part of the installed library.
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/support)

add_subdirectory(unit)
add_subdirectory(integration)

# -- exceptions and RTTI disabled (#652) --------------------------------------
# Firmware builds with -fno-exceptions -fno-rtti, so dense_vector and dense2D
# (fixed-size, on-stack, and the thread pool they include) must compile that
# way. Built once per pool mode: the default, MTL5_POOL_SPIN's spin_pool,
# MTL5_SHARED_POOL with the pool defined in the test itself, and the serial
# pool of a C++ library without threads (MTL5_HAS_THREADS 0, eaw issue 79).
# test_firmware_kernels runs the kernels MCU firmware uses that way, with the
# default and the serial pool; test_no_exceptions_all_headers includes all of
# MTL5 that way, with GCC and Clang 21+ (older Clang rejects a non-dependent
# throw in any template when it parses it). GCC and Clang only: MSVC and
# Clang-CL spell the flags differently.
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang" AND NOT CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
    foreach(_pool default serial)
        set(_tgt build_test_firmware_kernels_${_pool})
        add_executable(${_tgt} no_exceptions/test_firmware_kernels.cpp)
        target_link_libraries(${_tgt} PRIVATE MTL5::mtl5)
        target_compile_options(${_tgt} PRIVATE -fno-exceptions -fno-rtti -Wall -Wextra -Werror)
        if(_pool STREQUAL "serial")
            target_compile_definitions(${_tgt} PRIVATE MTL5_HAS_THREADS=0)
        endif()
        set_target_properties(${_tgt} PROPERTIES FOLDER "Tests/build")
        add_test(NAME ${_tgt} COMMAND ${_tgt})
    endforeach()
    # Not with the sparse direct solver bindings, which wrap host libraries
    # (SuiteSparse, SuperLU) that no firmware links, and throw on their errors.
    if((CMAKE_CXX_COMPILER_ID STREQUAL "GNU" OR CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL 21)
       AND NOT (MTL5_WITH_UMFPACK OR MTL5_WITH_SUPERLU OR MTL5_WITH_SUITESPARSE_KLU
                OR MTL5_WITH_SUITESPARSE_CHOLMOD OR MTL5_WITH_SUITESPARSE_SPQR))
        foreach(_pool default serial)
            set(_tgt build_test_no_exceptions_all_headers_${_pool})
            add_executable(${_tgt} no_exceptions/test_no_exceptions_all_headers.cpp)
            target_link_libraries(${_tgt} PRIVATE MTL5::mtl5)
            target_compile_options(${_tgt} PRIVATE -fno-exceptions -fno-rtti -Wall -Wextra -Werror)
            if(_pool STREQUAL "serial")
                target_compile_definitions(${_tgt} PRIVATE MTL5_HAS_THREADS=0)
            endif()
            set_target_properties(${_tgt} PROPERTIES FOLDER "Tests/build")
        endforeach()
    endif()
    # spin and shared need threads (an #error without them, issue 1114). What
    # decides is MTL5_HAS_THREADS as the build sees it: detected from the C++
    # library, or forced to 0 in the build's flags. Without threads, only
    # default and serial are built.
    # Probed on every configure: check_cxx_source_compiles caches its result,
    # which would outlive a change to the flags.
    include(CheckCXXSourceCompiles)
    unset(MTL5_TEST_HAS_THREADS CACHE)
    set(CMAKE_REQUIRED_INCLUDES ${PROJECT_SOURCE_DIR}/include)
    check_cxx_source_compiles([[
        #include <mtl/detail/threads.hpp>
        #if !MTL5_HAS_THREADS
        #  error "no threads"
        #endif
        int main() { return 0; }
    ]] MTL5_TEST_HAS_THREADS)
    unset(CMAKE_REQUIRED_INCLUDES)
    set(_pools default serial)
    if(MTL5_TEST_HAS_THREADS)
        list(APPEND _pools spin shared)
    endif()
    foreach(_pool IN LISTS _pools)
        set(_tgt build_test_no_exceptions_${_pool})
        add_executable(${_tgt} no_exceptions/test_no_exceptions.cpp)
        target_link_libraries(${_tgt} PRIVATE MTL5::mtl5)
        target_compile_options(${_tgt} PRIVATE -fno-exceptions -fno-rtti -Wall -Wextra -Werror)
        if(_pool STREQUAL "spin")
            target_compile_definitions(${_tgt} PRIVATE MTL5_POOL_SPIN)
        elseif(_pool STREQUAL "shared")
            target_compile_definitions(${_tgt} PRIVATE MTL5_SHARED_POOL MTL5_SHARED_POOL_BUILD)
        elseif(_pool STREQUAL "serial")
            target_compile_definitions(${_tgt} PRIVATE MTL5_HAS_THREADS=0)
        endif()
        set_target_properties(${_tgt} PROPERTIES FOLDER "Tests/build")
        add_test(NAME ${_tgt} COMMAND ${_tgt})
    endforeach()
endif()

# -- benchmark preflight contract (#442) -------------------------------------
# preflight.sh and preflight.ps1 are one contract with two implementations that
# run on disjoint machines, so they drift silently unless each platform checks
# its own half. Windows picks the .ps1, everything else the .sh; both are held to
# the same key list in tools/cmake/test_preflight.cmake.
if(WIN32)
    find_program(MTL5_PREFLIGHT_INTERP NAMES pwsh powershell)
    set(_preflight_script ${PROJECT_SOURCE_DIR}/benchmarks/preflight.ps1)
else()
    find_program(MTL5_PREFLIGHT_INTERP NAMES bash)
    set(_preflight_script ${PROJECT_SOURCE_DIR}/benchmarks/preflight.sh)
endif()
if(MTL5_PREFLIGHT_INTERP)
    add_test(NAME bench_preflight_contract
             COMMAND ${CMAKE_COMMAND}
                     -DINTERP=${MTL5_PREFLIGHT_INTERP}
                     -DSCRIPT=${_preflight_script}
                     -DREPO=${PROJECT_SOURCE_DIR}
                     -P ${PROJECT_SOURCE_DIR}/tools/cmake/test_preflight.cmake)
endif()

# The PowerShell harnesses run on one machine each, by hand, ten minutes into a
# session -- so a syntax error surfaces at the worst moment on the one machine
# nobody else has. Parse them wherever a PowerShell is present, which on the
# hosted runners includes Linux.
#
# Not on Apple: on the macos-latest runner image, launching pwsh now fails in
# LaunchServices (_LSOpenURLsWithCompletionHandler error -1712, a timeout)
# before it parses anything, and leaves orphaned pwsh processes. The same
# scripts are still parsed on the Linux and Windows runners, and they only
# run on Windows.
find_program(MTL5_POWERSHELL NAMES pwsh powershell)
if(MTL5_POWERSHELL AND NOT APPLE)
    file(GLOB MTL5_PS1_HARNESSES "${PROJECT_SOURCE_DIR}/benchmarks/*.ps1")
    if(MTL5_PS1_HARNESSES)
        add_test(NAME bench_powershell_parse
                 COMMAND ${CMAKE_COMMAND}
                         -DINTERP=${MTL5_POWERSHELL}
                         "-DSCRIPTS=${MTL5_PS1_HARNESSES}"
                         -P ${PROJECT_SOURCE_DIR}/tools/cmake/test_powershell_parse.cmake)
    endif()
endif()

if(MTL5_BUILD_REGRESSION_TESTS)
    add_subdirectory(regression)
endif()
