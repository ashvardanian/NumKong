# CMake is the preferred way to compile the C shared libraries, tests, and benchmarks.
# Use like:
#
#   cmake -B build_release -D CMAKE_BUILD_TYPE=Release -D NUMKONG_BUILD_TEST=ON
#   cmake --build build_release --config Release
#   build_release/numkong_cpu_test
#
# CMake options:
#
#   -D CMAKE_BUILD_TYPE=<Release|Debug|RelWithDebInfo>
#   -D NUMKONG_BUILD_TEST=<ON|OFF>           (default: OFF, with NUMKONG_BUILD_LIBRARIES also the shared-library test)
#   -D NUMKONG_BUILD_BENCH=<ON|OFF>          (default: OFF)
#   -D NUMKONG_BUILD_PYTHON=<ON|OFF>         (default: OFF, the CPython extension scikit-build-core packages)
#   -D NUMKONG_BUILD_NODE=<ON|OFF>           (default: OFF, the Node addon cmake-js builds)
#   -D NUMKONG_BUILD_SWIFT=<ON|OFF>          (default: OFF, the XCFramework or artifact bundle SwiftPM links)
#   -D NUMKONG_SWIFT_TRIPLES=<list>          (default: the target's, like aarch64-unknown-linux-gnu, off Apple platforms)
#   -D NUMKONG_CUDA_ARCH=<code>              (default: empty for no CUDA, `all` for the release set, `native`, or one
#                                            code like `100f`, added to the libraries, tests and benchmarks built)
#   -D NUMKONG_ROCM_ARCH=<code>              (default: empty for no ROCm, `all` for gfx942;gfx950;gfx1250;gfx1251,
#                                            `native`, or one gfx target)
#   -D NUMKONG_METAL_ARCH=<family>           (default: empty for no Metal, `all` for apple7;apple9;apple10, or one
#                                            family)
#   -D NUMKONG_COMPARE_TO_BLAS=<AUTO|ON|OFF> (default: AUTO)
#   -D NUMKONG_COMPARE_TO_MKL=<AUTO|ON|OFF>  (default: AUTO)
#   -D NUMKONG_BUILD_LIBRARIES=<ON|OFF>      (default: ON when top-level, building and installing the static and
#                                            shared libraries; OFF builds them only for a target that links them)
#   -D NUMKONG_BUILD_SANITIZERS=<off|address|thread> (default: off, address also arms UndefinedBehaviorSanitizer)
#   -D NUMKONG_WERROR=<ON|OFF>               (default: OFF, the `check` preset switches it on)
#   -D NUMKONG_MARCH=<arch>                  (default: the NUMKONG_MARCH environment variable, empty for the
#                                            portable ABI floor, an ISA level, a CPU name, `native`, or under the
#                                            WebAssembly toolchains the module's one SIMD capability, `serial`,
#                                            `v128` or `v128relaxed`)
#   -D NUMKONG_MULTIVERSIONED=<ON|OFF>       (default: ON, every capability above the floor with runtime dispatch;
#                                            OFF keeps only what NUMKONG_MARCH implies, one kernel per operation)
#   -D NUMKONG_TARGET_<CAPABILITY>=<0|1>     (default: whether `probes/<capability>.c` compiles, and 1 only where
#                                            it does)
#
# Different SIMD ISA extensions require different compiler versions:
#
#   - Basic functionality:  GCC 9+, Clang 10+, MSVC 2019+
#   - Float16 support:      GCC 12+, Clang 16+
#   - Intel AMX/Arm SME:    GCC 14+, Clang 18+
#
# To run on macOS with Homebrew LLVM:
#
#     brew install llvm openblas ccache
#     cmake -B build_release -D CMAKE_BUILD_TYPE=Release \
#           -D NUMKONG_BUILD_TEST=ON \
#           -D CMAKE_C_COMPILER="$(brew --prefix llvm)/bin/clang" \
#           -D CMAKE_CXX_COMPILER="$(brew --prefix llvm)/bin/clang++" \
#           -D CMAKE_CXX_STANDARD_INCLUDE_DIRECTORIES="$(brew --prefix openblas)/include"
#     cmake --build build_release --config Release
#
# To cross-compile for ARM64:
#
#     cmake -B build_arm64 -D CMAKE_TOOLCHAIN_FILE=cmake/toolchain-aarch64-gnu.cmake \
#           -D NUMKONG_BUILD_TEST=ON
#
# To cross-compile for RISC-V:
#
#     cmake -B build_riscv -D CMAKE_TOOLCHAIN_FILE=cmake/toolchain-riscv64-llvm.cmake \
#           -D NUMKONG_BUILD_TEST=ON
#
# To cross-compile for Android ARM64 (requires ANDROID_NDK_ROOT):
#
#     cmake -B build_android -D CMAKE_TOOLCHAIN_FILE=$ANDROID_NDK_ROOT/build/cmake/android.toolchain.cmake \
#           -D ANDROID_ABI=arm64-v8a -D ANDROID_PLATFORM=android-28 -D NUMKONG_BUILD_LIBRARIES=ON
#
# To build with Intel ICX (Intel oneAPI DPC++/C++ Compiler):
#
#     sudo apt-get install -y intel-oneapi-compiler-dpcpp-cpp
#     source /opt/intel/oneapi/setvars.sh
#     cmake -B build_icx -D CMAKE_BUILD_TYPE=Release \
#           -D CMAKE_C_COMPILER=icx -D CMAKE_CXX_COMPILER=icpx \
#           -D NUMKONG_BUILD_TEST=ON
#     cmake --build build_icx --config Release
#
# If your system CMake is older than 4.3, or 4.4 with CUDA, install a recent release from PyPI or the Kitware APT repo.
#
#     python -m pip install "cmake>=4.4"
#
# NumKong does not support NVHPC (nvc and nvc++): those compilers cannot apply per-function
# __attribute__((target(...))), which is how SIMD kernels are dispatched in this library.
#
cmake_minimum_required(VERSION 4.3)

# Enable the in-repo Git hooks. Git will not auto-run hooks shipped inside a clone (that would let any
# cloned repo execute code), so point `core.hooksPath` at `.githooks` here — configuring the build arms
# the `pre-commit` / `commit-msg` checks. Skipped when built as a subproject — mutating a submodule's
# Git config is not a consumer's business — or without `.git` (tarball / export builds).
if (CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_SOURCE_DIR AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/.git")
    execute_process(
        COMMAND git config core.hooksPath .githooks WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        RESULT_VARIABLE numkong_hooks_status_ OUTPUT_QUIET ERROR_QUIET
    )
    # `git clang-format` skips `.hip` and `.metal` unless told, while `pre-commit` judges them.
    execute_process(
        COMMAND git config clangFormat.extensions c,h,cc,cpp,hpp,cu,cuh,hip,metal
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}" OUTPUT_QUIET ERROR_QUIET
    )
    if (numkong_hooks_status_ EQUAL 0)
        message(STATUS "numkong: Git hooks enabled (core.hooksPath -> .githooks)")
    endif ()
endif ()

# Embedded debug information avoids depending on a running MSVC PDB server during probes.
if (NOT DEFINED CMAKE_MSVC_DEBUG_INFORMATION_FORMAT)
    set(CMAKE_MSVC_DEBUG_INFORMATION_FORMAT "$<$<CONFIG:Debug,RelWithDebInfo>:Embedded>")
endif ()

# Every binding reads its version from `VERSION`, which the release bumps.
file(STRINGS "${CMAKE_CURRENT_SOURCE_DIR}/VERSION" numkong_version_line_ LIMIT_COUNT 1)
# CMake versions are numeric, so the pre-release suffix of `VERSION` stays out of `PROJECT_VERSION`.
string(REGEX MATCH "^[0-9]+\\.[0-9]+\\.[0-9]+" numkong_version_ "${numkong_version_line_}")
project(
    numkong
    VERSION ${numkong_version_}
    LANGUAGES C CXX
    DESCRIPTION
        "Portable mixed-precision math, linear-algebra, & retrieval library with 4000+ kernel symbols for x86, Arm, RISC-V, LoongArch, Power, & WebAssembly, covering numeric types from 4-bit integers & floats to 128-bit complex numbers"
    HOMEPAGE_URL "https://github.com/ashvardanian/NumKong"
)

# The floors are the newest GCC and Clang an Ubuntu LTS packages; the Android NDK pins a Clang of its own.
foreach (language_ C CXX)
    set(compiler_ "${CMAKE_${language_}_COMPILER_ID}")
    set(version_ "${CMAKE_${language_}_COMPILER_VERSION}")
    if (compiler_ STREQUAL "GNU" AND version_ VERSION_LESS 15)
        message(FATAL_ERROR "${language_} needs GCC 15 or newer, not ${version_}")
    elseif (compiler_ STREQUAL "Clang" AND NOT ANDROID AND version_ VERSION_LESS 22)
        message(FATAL_ERROR "${language_} needs Clang 22 or newer, not ${version_}")
    elseif (compiler_ STREQUAL "MSVC" AND MSVC_VERSION VERSION_LESS 1950)
        message(FATAL_ERROR "${language_} needs Visual Studio 2026 or newer, not MSVC ${version_}")
    endif ()
endforeach ()

# Standards are floors each target declares through `target_compile_features`, so a parent project's units and the
# fetched dependencies build at the standard they pick for themselves.
set(CMAKE_C_EXTENSIONS NO)
set(CMAKE_CXX_EXTENSIONS NO)
# No target uses C++20 modules, and a Clang installed without `clang-scan-deps` would fail every C++ unit.
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)

set(numkong_os_wasi_ OFF)

if (CMAKE_SYSTEM_NAME STREQUAL "WASI")
    set(numkong_os_wasi_ ON)
endif ()

option(NUMKONG_BUILD_LIBRARIES "Compile numkong_static and numkong_shared in the default build and install them"
       ${PROJECT_IS_TOP_LEVEL}
)
option(NUMKONG_INSTALL "Install headers, libraries & the CMake package files" ${PROJECT_IS_TOP_LEVEL})
option(NUMKONG_BUILD_TEST "Compile precision tests, and shared-library tests with NUMKONG_BUILD_LIBRARIES" OFF)
option(NUMKONG_BUILD_BENCH "Compile micro-benchmarks for current ISA" OFF)
option(NUMKONG_BUILD_PYTHON "Compile the CPython extension over the static library" OFF)
option(NUMKONG_BUILD_NODE "Compile the Node addon over the static library; cmake-js switches it on" OFF)
option(NUMKONG_BUILD_SWIFT "Package the static library for SwiftPM, as an XCFramework or an artifact bundle" OFF)
set(NUMKONG_CUDA_ARCH "" CACHE STRING "NVIDIA code the libraries, tests and benchmarks build for: all, native or one")
set(NUMKONG_ROCM_ARCH "" CACHE STRING "AMD target the libraries, tests and benchmarks build for: all, native or one")
set(NUMKONG_METAL_ARCH "" CACHE STRING "Apple GPU family whose capabilities the libraries embed: all or one")

# Seeded from the environment at the first configure, so `cargo` and `cmake-js` honour `NUMKONG_MARCH=native`.
set(NUMKONG_MARCH "$ENV{NUMKONG_MARCH}"
    CACHE STRING "The `-march` floor, like x86-64-v3 or native, or a WebAssembly module's SIMD capability, like v128"
)
option(NUMKONG_MULTIVERSIONED "Keep every capability above the floor, or only the best one NUMKONG_MARCH implies" ON)

# The kernel families and dtypes the libraries compile, every one by default; a left-out member answers
# `nk_unsupported_k`, an empty list is a real choice, and `scalar` and `cast` always compile.
include(cmake/numkong_features.cmake)
numkong_members_option(FAMILIES "${numkong_FAMILIES_members_}" "Kernel families to compile, such as dots;spatials")
numkong_members_option(DTYPES "${numkong_DTYPES_members_}" "Dtypes to compile kernels for, such as f32;bf16;i8")
foreach (family_ IN LISTS numkong_FAMILIES_left_out_)
    list(APPEND numkong_selection_definitions_ ${numkong_FAMILIES_${family_}_switch_}=0)
endforeach ()
foreach (dtype_ IN LISTS numkong_DTYPES_left_out_)
    list(APPEND numkong_selection_definitions_ ${numkong_DTYPES_${dtype_}_switch_}=0)
endforeach ()

option(NUMKONG_WERROR "Treat compiler warnings as errors" OFF)
set(NUMKONG_BUILD_SANITIZERS "off"
    CACHE STRING "Sanitizers for every target NumKong builds: off, address with undefined, or thread"
)
set_property(CACHE NUMKONG_BUILD_SANITIZERS PROPERTY STRINGS off address thread)

# `add_test()` entries are only generated when testing is enabled.
if (NUMKONG_BUILD_TEST)
    enable_testing()
endif ()

# BLAS/MKL options: ON (require), OFF (disable), AUTO (detect if available)
set(NUMKONG_COMPARE_TO_BLAS "AUTO" CACHE STRING "Include BLAS (OpenBLAS/Accelerate) in tests and benchmarks")
set(NUMKONG_COMPARE_TO_MKL "AUTO" CACHE STRING "Include Intel MKL in tests and benchmarks")
set_property(CACHE NUMKONG_COMPARE_TO_BLAS PROPERTY STRINGS "AUTO" "ON" "OFF")
set_property(CACHE NUMKONG_COMPARE_TO_MKL PROPERTY STRINGS "AUTO" "ON" "OFF")

# CUDA baselines for the CUDA rows of the benchmarks
option(NUMKONG_COMPARE_TO_CUBLAS "Include cuBLASLt and cuBLAS in CUDA benchmarks" ON)
option(NUMKONG_COMPARE_TO_CUDNN "Include cuDNN attention in CUDA benchmarks, found under NUMKONG_CUDNN_ROOT" OFF)
option(NUMKONG_COMPARE_TO_CUVS "Include cuVS distances in CUDA benchmarks, found under NUMKONG_CUVS_ROOTS" OFF)
set(NUMKONG_CUDNN_ROOT "" CACHE PATH "cuDNN 9.26 or newer, holding include/cudnn.h and lib/libcudnn.so*")
set(NUMKONG_CUVS_ROOTS "" CACHE STRING "Prefixes holding libcuvs_c, librmm, librapids_logger and dlpack")

# Single-configuration generators default to Release; multi-configuration ones pick per build.
get_property(numkong_multi_config_ GLOBAL PROPERTY GENERATOR_IS_MULTI_CONFIG)
if (NOT numkong_multi_config_ AND NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif ()

include(cmake/numkong_flags.cmake)

# Debug builds check the library's invariants through `nk_assert_`, which release builds compile out.
add_compile_definitions($<$<CONFIG:Debug>:NUMKONG_DEBUG=1>)

# Probe link-time optimization once and reuse it: the shared library, the tests, and the
# benchmarks all get IPO for Release builds so the exact `-O3 + LTO` codegen that ships also
# runs in the test suite. LTO-only miscompiles are otherwise invisible — e.g. cross-TU
# unrolling of a runtime-bounded loop can speculatively divide by a tensor shape's zero-filled
# spare extents and trap (#DE / SIGFPE); see shape_storage_::normalize_spare_.
include(CheckIPOSupported)
set(numkong_ipo_configuration_ "${CMAKE_TRY_COMPILE_CONFIGURATION}")
set(CMAKE_TRY_COMPILE_CONFIGURATION Release)
check_ipo_supported(RESULT numkong_ipo_supported_ OUTPUT numkong_ipo_support_output_)
set(CMAKE_TRY_COMPILE_CONFIGURATION "${numkong_ipo_configuration_}")
unset(numkong_ipo_configuration_)
if (NOT numkong_ipo_supported_)
    message(STATUS "Link-time optimization not available: ${numkong_ipo_support_output_}")
endif ()

# What a consumer picks between, spelled as what they get:
#
# numkong::abi - the C headers of `c/`, declaring every public function, with nothing to link. numkong::types - the
# containers of `include/numkong/*.hpp`, calling nothing the library exports. numkong::header - the C headers and the
# kernels of `include/`, compiled into the consumer's own units with `NUMKONG_HEADER_ONLY=1`. numkong::static and
# numkong::shared - the compiled library, below. numkong::cpp - the C++ SDK of `cpp/`, with the static library its
# verbs dispatch through.
#
# The include paths & sources wear `BUILD_INTERFACE` genexes, so the targets stay exportable: the installed package
# resolves headers under the install prefix instead.
include(GNUInstallDirs)
file(GLOB numkong_abi_sources_ c/numkong/*.h)
file(GLOB numkong_kernel_sources_ include/numkong/*.h)
file(GLOB numkong_types_sources_ include/numkong/*.hpp)
file(GLOB numkong_cpp_sources_ cpp/numkong/*.hpp)

add_library(numkong_abi INTERFACE)
set_target_properties(numkong_abi PROPERTIES EXPORT_NAME abi)
# MSVC reads BOM-less UTF-8 in the system code page, so consumers of these Unicode-commented headers need `/utf-8`.
target_compile_options(
    numkong_abi INTERFACE "$<$<OR:$<COMPILE_LANG_AND_ID:C,MSVC>,$<COMPILE_LANG_AND_ID:CXX,MSVC>>:/utf-8>"
)
target_sources(numkong_abi INTERFACE "$<BUILD_INTERFACE:${numkong_abi_sources_}>")
target_include_directories(
    numkong_abi INTERFACE $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/c> $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)
target_compile_features(numkong_abi INTERFACE c_std_99)

# MSVC's traditional preprocessor can't short-circuit `defined(__has_builtin) && __has_builtin(...)`.
# The conforming preprocessor (/Zc:preprocessor, available since MSVC 2019 16.6) handles this.
# Scoped via INTERFACE so it propagates only to targets that link against numkong.
if (MSVC)
    target_compile_options(numkong_abi INTERFACE /Zc:preprocessor)
endif ()

# The containers, which need no define and link nothing beyond `numkong::abi`, as `cmake/numkong_types.cmake` checks.
# The roots are listed here, not only inherited from `numkong::abi`, as
# `$<TARGET_PROPERTY:numkong::types,INTERFACE_INCLUDE_DIRECTORIES>` does not follow links.
add_library(numkong_types INTERFACE)
set_target_properties(numkong_types PROPERTIES EXPORT_NAME types)
target_sources(numkong_types INTERFACE "$<BUILD_INTERFACE:${numkong_types_sources_}>")
target_include_directories(
    numkong_types INTERFACE $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/c> $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
                            $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)
target_link_libraries(numkong_types INTERFACE numkong_abi)
target_compile_features(numkong_types INTERFACE cxx_std_23)

# The whole library header-only: the C headers of `numkong::abi` include the kernels of `include/` under
# `NUMKONG_HEADER_ONLY`, so C and C++20 consumers keep their standard, and C++ code using the containers links
# `numkong::types` too for their C++23 floor. The C++ SDK of `cpp/` links the library, so it stays out. The roots are
# listed here, not only inherited, as `$<TARGET_PROPERTY:numkong::header,INTERFACE_INCLUDE_DIRECTORIES>` does not follow
# links.
add_library(numkong_header INTERFACE)
set_target_properties(numkong_header PROPERTIES EXPORT_NAME header)
target_sources(numkong_header INTERFACE "$<BUILD_INTERFACE:${numkong_kernel_sources_}>")
target_include_directories(
    numkong_header
    INTERFACE $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/c> $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
              $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)
target_link_libraries(numkong_header INTERFACE numkong_abi)
# Consumers of the header target compile every kernel themselves, and link no dispatch points.
target_compile_definitions(numkong_header INTERFACE NUMKONG_HEADER_ONLY=1)
if (APPLE)
    set(numkong_embed_compiler_
        "$<AND:$<PLATFORM_ID:Darwin>,$<OR:$<COMPILE_LANG_AND_ID:C,Clang,AppleClang>,$<COMPILE_LANG_AND_ID:CXX,Clang,AppleClang>>>"
    )
    if (IS_ABSOLUTE "${CMAKE_INSTALL_INCLUDEDIR}")
        set(numkong_embed_install_dir_ "${CMAKE_INSTALL_INCLUDEDIR}")
    else ()
        set(numkong_embed_install_dir_ "$<INSTALL_PREFIX>/${CMAKE_INSTALL_INCLUDEDIR}")
    endif ()
    set(numkong_embed_options_
        "$<${numkong_embed_compiler_}:$<BUILD_INTERFACE:--embed-dir=${PROJECT_SOURCE_DIR}/include>>"
        "$<${numkong_embed_compiler_}:$<INSTALL_INTERFACE:--embed-dir=${numkong_embed_install_dir_}>>"
    )
    target_compile_options(numkong_header INTERFACE ${numkong_embed_options_})
endif ()

# Enable Clang C modules for incremental compilation. Build-tree only: the flags reference this
# build's module cache, so they must never leak into the exported package.
if (CMAKE_C_COMPILER_ID MATCHES "Clang")
    target_compile_options(
        numkong_header
        INTERFACE $<BUILD_INTERFACE:$<$<COMPILE_LANGUAGE:C>:-fmodules>>
                  $<BUILD_INTERFACE:$<$<COMPILE_LANGUAGE:C>:-fimplicit-module-maps>>
                  $<BUILD_INTERFACE:$<$<COMPILE_LANGUAGE:C>:-fmodules-cache-path=${CMAKE_BINARY_DIR}/module-cache>>
    )

    # Install module map
    if (NUMKONG_INSTALL)
        install(FILES ${CMAKE_CURRENT_SOURCE_DIR}/c/module.modulemap DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
    endif ()

    message(STATUS "Clang C modules enabled: cache at ${CMAKE_BINARY_DIR}/module-cache")
endif ()

include(cmake/numkong_types.cmake)

include(cmake/numkong_platform.cmake)

# One compile probe per capability under `probes/`, defining `NUMKONG_ARCH_<ARCH>_<CAPABILITY>_` as the toolchain
# compiles it and `NUMKONG_TARGET_<CAPABILITY>` as the build keeps it through `numkong::cpu_capabilities_compiled`, and
# every flag as 0 through `numkong_cpu_capabilities_disabled_`. Each probe compiles at the units'
# `numkong_unit_arch_flags_`, which `try_compile` would not take from `add_compile_options`.
include(cmake/numkong_probes.cmake)

include(cmake/numkong_gpu.cmake)

if (NUMKONG_MARCH)
    set(numkong_floor_ "${NUMKONG_MARCH}")
else ()
    set(numkong_floor_ "the portable floor")
endif ()
get_property(numkong_capabilities_compiled_ GLOBAL PROPERTY numkong_capabilities_compiled)
list(JOIN numkong_capabilities_compiled_ " " numkong_capabilities_summary_)
if (NUMKONG_MULTIVERSIONED)
    message(STATUS "NumKong: multiversioned above ${numkong_floor_}")
else ()
    message(STATUS "NumKong: monoversioned for ${numkong_floor_}: ${numkong_capabilities_summary_}")
endif ()

# BLAS/MKL detection (shared by tests and benchmarks)
# Options can be: ON (require), OFF (disable), AUTO (detect if available)
set(numkong_blas_found_ FALSE)
set(numkong_mkl_found_ FALSE)

# Skip BLAS/MKL/Accelerate detection when cross-compiling (host libraries won't work)
if (CMAKE_CROSSCOMPILING AND NUMKONG_COMPARE_TO_MKL STREQUAL "AUTO")
    message(STATUS "Cross-compiling: skipping MKL detection (host library)")
    set(numkong_compare_to_mkl_ "OFF")
else ()
    set(numkong_compare_to_mkl_ "${NUMKONG_COMPARE_TO_MKL}")
endif ()

if (CMAKE_CROSSCOMPILING AND NUMKONG_COMPARE_TO_BLAS STREQUAL "AUTO")
    message(STATUS "Cross-compiling: skipping BLAS detection (host library)")
    set(numkong_compare_to_blas_ "OFF")
else ()
    set(numkong_compare_to_blas_ "${NUMKONG_COMPARE_TO_BLAS}")
endif ()

# Probe whether C++ test executables need an explicit math library (`-lm`) on this toolchain.
set(numkong_cxx_math_library_ "")
if (NUMKONG_BUILD_TEST)
    include(cmake/numkong_math_library.cmake)
    numkong_detect_cxx_math_library(numkong_cxx_math_library_)
    message(STATUS "NumKong: Explicit libm for C++ tests: ${numkong_cxx_math_library_}")
endif ()

# Only where the precision suites or benchmarks build, as a partial build skips both
if ((NUMKONG_BUILD_TEST OR NUMKONG_BUILD_BENCH) AND NOT (numkong_FAMILIES_left_out_ OR numkong_DTYPES_left_out_))
    # MKL detection
    if (NOT numkong_compare_to_mkl_ STREQUAL "OFF")
        # Use environment variable MKLROOT or standard MKL paths
        if (DEFINED ENV{MKLROOT})
            set(numkong_mkl_root_ $ENV{MKLROOT})
        else ()
            # Try common installation paths
            if (EXISTS "/opt/intel/oneapi/mkl/latest")
                set(numkong_mkl_root_ "/opt/intel/oneapi/mkl/latest")
            elseif (EXISTS "/opt/intel/mkl")
                set(numkong_mkl_root_ "/opt/intel/mkl")
            endif ()
        endif ()

        if (numkong_mkl_root_)
            # Verify the libraries actually exist (prefer shared libraries for simpler linking)
            if (EXISTS "${numkong_mkl_root_}/lib/libmkl_intel_lp64.so")
                message(STATUS "MKL found at: ${numkong_mkl_root_}")
                set(numkong_mkl_found_ TRUE)
                set(numkong_mkl_include_dirs_ ${numkong_mkl_root_}/include)
                set(numkong_mkl_libraries_
                    ${numkong_mkl_root_}/lib/libmkl_intel_lp64.so ${numkong_mkl_root_}/lib/libmkl_sequential.so
                    ${numkong_mkl_root_}/lib/libmkl_core.so pthread m dl
                )
            elseif (EXISTS "${numkong_mkl_root_}/lib/intel64/libmkl_intel_lp64.a")
                # Fallback to static libraries (Linux/FreeBSD)
                message(STATUS "MKL found at: ${numkong_mkl_root_} (static)")
                set(numkong_mkl_found_ TRUE)
                set(numkong_mkl_include_dirs_ ${numkong_mkl_root_}/include)
                set(numkong_mkl_libraries_
                    -Wl,--start-group ${numkong_mkl_root_}/lib/intel64/libmkl_intel_lp64.a
                    ${numkong_mkl_root_}/lib/intel64/libmkl_sequential.a ${numkong_mkl_root_}/lib/intel64/libmkl_core.a
                    -Wl,--end-group pthread m dl
                )
            elseif (EXISTS "${numkong_mkl_root_}/lib/mkl_intel_lp64_dll.lib")
                # Windows import libraries
                message(STATUS "MKL found at: ${numkong_mkl_root_} (Windows)")
                set(numkong_mkl_found_ TRUE)
                set(numkong_mkl_include_dirs_ ${numkong_mkl_root_}/include)
                set(numkong_mkl_libraries_
                    ${numkong_mkl_root_}/lib/mkl_intel_lp64_dll.lib ${numkong_mkl_root_}/lib/mkl_sequential_dll.lib
                    ${numkong_mkl_root_}/lib/mkl_core_dll.lib
                )
            elseif (numkong_compare_to_mkl_ STREQUAL "ON")
                message(FATAL_ERROR "MKL libraries not found at ${numkong_mkl_root_}/lib/")
            else ()
                message(STATUS "MKL directory found but libraries missing, skipping MKL")
            endif ()
        elseif (numkong_compare_to_mkl_ STREQUAL "ON")
            message(FATAL_ERROR "MKL not found. Set MKLROOT environment variable or install Intel oneAPI.")
        else ()
            message(STATUS "MKL not found (auto-detection), skipping MKL benchmarks")
        endif ()
    endif ()

    # BLAS detection (skip if MKL found in AUTO mode, since MKL provides BLAS)
    # We differentiate between:
    # - numkong_mkl_found_: Intel MKL
    # - numkong_accelerate_found_: Apple Accelerate framework
    # - numkong_blas_found_: Generic CBLAS (OpenBLAS, etc.)
    if (NOT numkong_compare_to_blas_ STREQUAL "OFF")
        if (numkong_mkl_found_ AND NOT numkong_compare_to_blas_ STREQUAL "ON")
            message(STATUS "BLAS: Using MKL (skipping separate BLAS detection)")
        elseif (APPLE)
            # Apple Accelerate is always available on macOS
            message(STATUS "Using Apple Accelerate framework")
            set(numkong_accelerate_found_ TRUE)
            set(numkong_accelerate_libraries_ "-framework Accelerate")
            set(numkong_accelerate_include_dirs_ "")
        else ()
            # Try to find BLAS without REQUIRED flag for auto-detection
            find_package(BLAS QUIET)

            if (BLAS_FOUND)
                message(STATUS "BLAS found: ${BLAS_LIBRARIES}")
                set(numkong_blas_found_ TRUE)
                set(numkong_blas_libraries_ ${BLAS_LIBRARIES})
                set(numkong_blas_include_dirs_ ${BLAS_INCLUDE_DIRS})
            elseif (numkong_compare_to_blas_ STREQUAL "ON")
                message(FATAL_ERROR "BLAS not found. Install OpenBLAS or set NUMKONG_COMPARE_TO_BLAS=OFF")
            else ()
                message(STATUS "BLAS not found (auto-detection), skipping BLAS benchmarks")
            endif ()
        endif ()
    endif ()

    # Summary
    if (numkong_blas_found_ OR numkong_mkl_found_ OR numkong_accelerate_found_)
        message(
            STATUS
                "Comparison libraries: BLAS=${numkong_blas_found_}, MKL=${numkong_mkl_found_}, Accelerate=${numkong_accelerate_found_}"
        )
    endif ()
endif ()

# The BLAS, Accelerate and MKL baselines the benchmarks and tests compare against.
add_library(numkong_baselines_ INTERFACE)
if (numkong_blas_found_ AND NOT numkong_os_wasi_)
    target_compile_definitions(numkong_baselines_ INTERFACE NUMKONG_COMPARE_TO_BLAS=1)
    target_include_directories(numkong_baselines_ INTERFACE ${numkong_blas_include_dirs_})
    target_link_libraries(numkong_baselines_ INTERFACE ${numkong_blas_libraries_})
endif ()
if (numkong_accelerate_found_ AND NOT numkong_os_wasi_)
    target_compile_definitions(numkong_baselines_ INTERFACE NUMKONG_COMPARE_TO_ACCELERATE=1 ACCELERATE_NEW_LAPACK)
    target_include_directories(numkong_baselines_ INTERFACE ${numkong_accelerate_include_dirs_})
    target_link_libraries(numkong_baselines_ INTERFACE ${numkong_accelerate_libraries_})
endif ()
if (numkong_mkl_found_ AND NOT numkong_os_wasi_)
    target_compile_definitions(numkong_baselines_ INTERFACE NUMKONG_COMPARE_TO_MKL=1)
    target_include_directories(numkong_baselines_ INTERFACE ${numkong_mkl_include_dirs_})
    target_link_libraries(numkong_baselines_ INTERFACE ${numkong_mkl_libraries_})
endif ()

# The test and bench harnesses print through {fmt}, pinned to the release StringZilla and USearch fetch, because in a
# nested build the first `FetchContent_Declare` wins.
if (NUMKONG_BUILD_TEST OR NUMKONG_BUILD_BENCH)
    include(FetchContent)
    FetchContent_Declare(
        fmt GIT_REPOSITORY https://github.com/fmtlib/fmt.git GIT_TAG 1be298e1bd68957e4cd352e1f676f00e07dcfb57 # 12.2.0
        FIND_PACKAGE_ARGS 12.2.0
    )
    FetchContent_MakeAvailable(fmt)
endif ()

# Build benchmarks, which call every family's tier kernels, so only where the build keeps every member
if (NUMKONG_BUILD_BENCH AND NOT (numkong_FAMILIES_left_out_ OR numkong_DTYPES_left_out_))
    add_executable(
        numkong_bench
        bench/main.cpp bench/dot.cpp bench/spatial.cpp bench/set.cpp bench/curved.cpp bench/probability.cpp
        bench/each.cpp bench/trigonometry.cpp bench/geospatial.cpp bench/shapes.cpp bench/sparse.cpp bench/cast.cpp
        bench/reduce.cpp
        # ISA-family cross/batch files for parallel compilation
        bench/cross_serial.cpp bench/cross_x8664.cpp bench/cross_arm64.cpp bench/cross_blas.cpp bench/cross_riscv64.cpp
        bench/cross_ppc64.cpp bench/cross_wasm.cpp bench/cross_loongarch64.cpp bench/cross_metal.cpp bench/maxsim.cpp
    )
    target_link_libraries(numkong_bench numkong_cpp numkong_warnings fmt::fmt)
    # The settings and seeded streams come from the test harness's own header
    target_include_directories(numkong_bench PRIVATE "${PROJECT_SOURCE_DIR}/test")

    # Mirror the shipped Release codegen.
    if (numkong_ipo_supported_ AND NOT NUMKONG_MULTIVERSIONED)
        set_target_properties(numkong_bench PROPERTIES INTERPROCEDURAL_OPTIMIZATION_RELEASE TRUE)
    endif ()

    # WASI-specific configuration for benchmarks
    if (numkong_os_wasi_)
        set_target_properties(numkong_bench PROPERTIES OUTPUT_NAME "numkong_bench.wasm")
        message(STATUS "NumKong: Building benchmarks for WASI (output: numkong_bench.wasm)")
    endif ()

    target_link_libraries(numkong_bench numkong_baselines_)

    # Declares the capability kernels the library defines, to call them directly.
    target_link_libraries(numkong_bench numkong_cpu_capabilities_compiled)
endif ()

# The library's units: one dispatch unit per family, holding its dispatch points and finder, and one
# unit per enabled CPU capability, defining that capability's kernels of every family. Each unit names its own
# capability, so every file compiles with the same flags and the units build in parallel. WebAssembly enables its
# capabilities through NUMKONG_MARCH, so its units follow the platform. A GPU vendor left out gets a unit of its runtime
# services answering `nk_missing_gpu_k`, so every build exports the same names.
set(numkong_dispatch_units_
    src/dispatch/dot.c src/dispatch/dots.c src/dispatch/spatial.c src/dispatch/spatials.c src/dispatch/set.c
    src/dispatch/sets.c src/dispatch/maxsim.c src/dispatch/attention.c src/dispatch/sparse.c src/dispatch/reduce.c
    src/dispatch/each.c src/dispatch/cast.c src/dispatch/scalar.c src/dispatch/trigonometry.c src/dispatch/curved.c
    src/dispatch/probability.c src/dispatch/geospatial.c src/dispatch/shapes.c src/dispatch/alignments.c
)
set(numkong_library_units_
    ${numkong_dispatch_units_}
    src/capabilities/serial.c
    $<$<NOT:$<BOOL:${NUMKONG_CUDA_ARCH}>>:src/missing/cuda.c>
    $<$<NOT:$<BOOL:${NUMKONG_ROCM_ARCH}>>:src/missing/rocm.c>
    $<$<NOT:$<BOOL:${NUMKONG_METAL_ARCH}>>:src/missing/metal.c>
    $<$<BOOL:${numkong_target_haswell_compiled}>:src/capabilities/haswell.c>
    $<$<BOOL:${numkong_target_alder_compiled}>:src/capabilities/alder.c>
    $<$<BOOL:${numkong_target_sierra_compiled}>:src/capabilities/sierra.c>
    $<$<BOOL:${numkong_target_skylake_compiled}>:src/capabilities/skylake.c>
    $<$<BOOL:${numkong_target_icelake_compiled}>:src/capabilities/icelake.c>
    $<$<BOOL:${numkong_target_genoa_compiled}>:src/capabilities/genoa.c>
    $<$<BOOL:${numkong_target_turin_compiled}>:src/capabilities/turin.c>
    $<$<BOOL:${numkong_target_sapphire_compiled}>:src/capabilities/sapphire.c>
    $<$<BOOL:${numkong_target_diamond_compiled}>:src/capabilities/diamond.c>
    $<$<BOOL:${numkong_target_sapphireamx_compiled}>:src/capabilities/sapphireamx.c>
    $<$<BOOL:${numkong_target_graniteamx_compiled}>:src/capabilities/graniteamx.c>
    $<$<BOOL:${numkong_target_diamondamx_compiled}>:src/capabilities/diamondamx.c>
    $<$<BOOL:${numkong_target_neon_compiled}>:src/capabilities/neon.c>
    $<$<BOOL:${numkong_target_neonhalf_compiled}>:src/capabilities/neonhalf.c>
    $<$<BOOL:${numkong_target_neonbfdot_compiled}>:src/capabilities/neonbfdot.c>
    $<$<BOOL:${numkong_target_neonfhm_compiled}>:src/capabilities/neonfhm.c>
    $<$<BOOL:${numkong_target_neonsdot_compiled}>:src/capabilities/neonsdot.c>
    $<$<BOOL:${numkong_target_neonfp8_compiled}>:src/capabilities/neonfp8.c>
    $<$<BOOL:${numkong_target_sve_compiled}>:src/capabilities/sve.c>
    $<$<BOOL:${numkong_target_svehalf_compiled}>:src/capabilities/svehalf.c>
    $<$<BOOL:${numkong_target_svesdot_compiled}>:src/capabilities/svesdot.c>
    $<$<BOOL:${numkong_target_svebfdot_compiled}>:src/capabilities/svebfdot.c>
    $<$<BOOL:${numkong_target_sve2_compiled}>:src/capabilities/sve2.c>
    $<$<BOOL:${numkong_target_sme_compiled}>:src/capabilities/sme.c>
    $<$<BOOL:${numkong_target_smef64_compiled}>:src/capabilities/smef64.c>
    $<$<BOOL:${numkong_target_smebi32_compiled}>:src/capabilities/smebi32.c>
    $<$<BOOL:${numkong_target_rvv_compiled}>:src/capabilities/rvv.c>
    $<$<BOOL:${numkong_target_rvvhalf_compiled}>:src/capabilities/rvvhalf.c>
    $<$<BOOL:${numkong_target_rvvbf16_compiled}>:src/capabilities/rvvbf16.c>
    $<$<BOOL:${numkong_target_rvvbb_compiled}>:src/capabilities/rvvbb.c>
    $<$<BOOL:${numkong_arch_wasm_}>:src/capabilities/v128.c>
    $<$<BOOL:${numkong_arch_wasm_}>:src/capabilities/v128relaxed.c>
    $<$<BOOL:${numkong_target_powervsx_compiled}>:src/capabilities/powervsx.c>
    $<$<BOOL:${numkong_target_loongsonasx_compiled}>:src/capabilities/loongsonasx.c>
    $<$<BOOL:${numkong_target_powermma_compiled}>:src/capabilities/powermma.c>
)
# Dispatch calls kernels through `void *` signatures on purpose, which every supported ABI passes alike
set_source_files_properties(
    ${numkong_dispatch_units_}
    PROPERTIES COMPILE_OPTIONS
               "$<$<AND:$<C_COMPILER_ID:Clang,AppleClang>,$<BOOL:${NUMKONG_BUILD_SANITIZERS}>>:-fno-sanitize=function>"
)

# Build tests
set(numkong_test_sources_
    test/main_cpu.cpp test/dot.cpp test/spatial.cpp test/set.cpp test/curved.cpp test/probability.cpp test/each.cpp
    test/trigonometry.cpp test/geospatial.cpp test/shapes.cpp test/alignments.cpp test/cast.cpp test/reduce.cpp
    test/sparse.cpp
    # ISA-family cross/batch files for parallel compilation
    test/cross_serial.cpp test/cross_runtime.cpp test/cross_x8664.cpp test/cross_x8664amx.cpp test/cross_arm64.cpp
    test/cross_blas.cpp test/cross_riscv64.cpp test/cross_ppc64.cpp test/cross_loongarch64.cpp test/cross_wasm.cpp
    test/maxsim.cpp test/tensor.cpp
)
# The standard and {fmt} headers of `test/harness.hpp`, parsed once per test binary rather than once per suite.
set(numkong_test_precompiled_ <chrono> <complex> <random> <regex> <string> <vector> <fmt/format.h>)

if (NUMKONG_BUILD_TEST AND (numkong_FAMILIES_left_out_ OR numkong_DTYPES_left_out_))
    # A build leaving members out runs only the public-ABI check, as the precision suites call left-out kernels.
    add_executable(numkong_family_test test/family_selection.cpp)
    target_link_libraries(numkong_family_test numkong_static numkong_types numkong_cpu_capabilities_disabled_ fmt::fmt)
    target_compile_definitions(numkong_family_test PRIVATE ${numkong_selection_definitions_})
    add_test(NAME numkong_family_test COMMAND numkong_family_test)
elseif (NUMKONG_BUILD_TEST)
    # C++ precision test (ULP-based error analysis)
    add_executable(numkong_cpu_test ${numkong_test_sources_})
    target_link_libraries(numkong_cpu_test numkong_cpp numkong_warnings fmt::fmt ${numkong_cxx_math_library_})
    target_precompile_headers(numkong_cpu_test PRIVATE ${numkong_test_precompiled_})

    # Mirror the shipped Release codegen.
    if (numkong_ipo_supported_ AND NOT NUMKONG_MULTIVERSIONED)
        set_target_properties(numkong_cpu_test PROPERTIES INTERPROCEDURAL_OPTIMIZATION_RELEASE TRUE)
    endif ()

    # WASI-specific configuration
    if (numkong_os_wasi_)
        set_target_properties(numkong_cpu_test PROPERTIES OUTPUT_NAME "numkong_cpu_test.wasm")
        message(STATUS "NumKong: Building tests for WASI (output: numkong_cpu_test.wasm)")
    endif ()

    target_link_libraries(numkong_cpu_test numkong_baselines_)

    # Declares the capability kernels the library defines, to call them directly.
    target_link_libraries(numkong_cpu_test numkong_cpu_capabilities_compiled)

    add_test(NAME numkong_cpu_test COMMAND numkong_cpu_test)

    # The tile scheduler the bindings share, on every thread count, under whatever sanitizer the build enables.
    if (NOT numkong_os_wasi_)
        find_package(Threads REQUIRED)
        add_executable(numkong_parallel_test test/parallel.cpp src/parallel.c)
        target_include_directories(numkong_parallel_test PRIVATE src)
        target_link_libraries(numkong_parallel_test numkong_cpp numkong_warnings fmt::fmt Threads::Threads)
        add_test(NAME numkong_parallel_test COMMAND numkong_parallel_test)
    endif ()

    # Header-only consumers may build with `-ffast-math -fno-finite-math-only`, which folds `x - x == 0`
    if (CMAKE_CXX_COMPILER_ID MATCHES "^(GNU|Clang|AppleClang|IntelLLVM)$" AND NOT CMAKE_CXX_COMPILER_FRONTEND_VARIANT
                                                                               STREQUAL "MSVC"
    )
        set_source_files_properties(
            test/shapes_fast_math.cpp PROPERTIES COMPILE_OPTIONS "-ffast-math;-fno-finite-math-only"
                                                 SKIP_PRECOMPILE_HEADERS ON
        )
    endif ()
    # Every capability's cross file compiling its kernels inline, with the stubbed dispatch points and finder, over the C
    # headers and the containers alone, as the C++ SDK links the library; capabilities this CPU lacks are skipped.
    add_executable(
        numkong_cpu_header_test
        test/main_header.cpp test/shapes_fast_math.cpp test/cross_serial.cpp test/cross_x8664.cpp
        test/cross_x8664amx.cpp test/cross_arm64.cpp test/cross_riscv64.cpp test/cross_ppc64.cpp
        test/cross_loongarch64.cpp test/cross_wasm.cpp
    )
    target_link_libraries(
        numkong_cpu_header_test numkong_header numkong_types numkong_cpu_capabilities_compiled numkong_warnings
        fmt::fmt ${numkong_cxx_math_library_}
    )
    target_precompile_headers(numkong_cpu_header_test PRIVATE ${numkong_test_precompiled_})
    add_test(NAME numkong_cpu_header_test COMMAND numkong_cpu_header_test)
endif ()

# The static library, which every binding but Swift links and a parent project reaches as `numkong::static`, and the
# shared library, or the Emscripten JS module. WASI has no dynamic loader, so it builds the static one alone. Without
# `NUMKONG_BUILD_LIBRARIES`, they build only for the targets that link them.
set(numkong_library_sources_ ${numkong_abi_sources_} ${numkong_kernel_sources_} src/numkong.c ${numkong_library_units_})
if (NOT NUMKONG_BUILD_LIBRARIES)
    set(numkong_library_exclusion_ EXCLUDE_FROM_ALL)
endif ()

# Emscripten requires building as executable to generate JS bindings
if (CMAKE_SYSTEM_NAME STREQUAL "Emscripten")
    set(numkong_libraries_ numkong_shared numkong_static)
    # Detect wasm64 (memory64) mode
    if (CMAKE_SYSTEM_PROCESSOR STREQUAL "wasm64")
        set(numkong_wasm64_ ON)
    else ()
        set(numkong_wasm64_ OFF)
    endif ()

    # An executable needs `main`, which the stub gives the JS module.
    add_executable(numkong_shared ${numkong_library_exclusion_} ${numkong_library_sources_} src/emscripten_stub.c)

    # Consumers that `add_subdirectory(numkong)` link a library, not the `.js` executable.
    add_library(numkong_static STATIC ${numkong_library_exclusion_} ${numkong_library_sources_})
    set_target_properties(numkong_static PROPERTIES EXPORT_NAME static)

    # One module carries one SIMD capability, the toolchain's NUMKONG_MARCH, so its name says which.
    if (numkong_wasm64_)
        set(numkong_wasm_module_name_ "numkong-wasm64-${numkong_wasm_simd_}")
    else ()
        set(numkong_wasm_module_name_ "numkong-wasm32-${numkong_wasm_simd_}")
    endif ()
    # Generates `${numkong_wasm_module_name_}.js` + `.wasm`
    set_target_properties(numkong_shared PROPERTIES OUTPUT_NAME "${numkong_wasm_module_name_}" SUFFIX ".js")
    message(STATUS "NumKong: Building Emscripten module ${numkong_wasm_module_name_}")

    # `types.h` leaves every non-WebAssembly capability off, and `v128` and `v128relaxed` follow `-msimd128` and
    # `-mrelaxed-simd`, so the module links no capability target.
    target_link_options(
        numkong_shared
        PRIVATE
        "SHELL:-sEXPORT_ES6=1" # Generate ES6 module
        "SHELL:-sMODULARIZE=1" # Wrap in module factory
        "SHELL:-sEXPORT_NAME=NumKongModule" # Export name
        "SHELL:-sEXPORTED_FUNCTIONS=['_malloc','_free','_nk_dot_f32_best','_nk_dot_f64_best','_nk_dot_f16_best','_nk_dot_bf16_best','_nk_dot_i8_best','_nk_dot_u8_best','_nk_dot_e4m3_best','_nk_dot_e5m2_best','_nk_dot_e2m3_best','_nk_dot_e3m2_best','_nk_dot_e2m1_best','_nk_dot_i4_best','_nk_dot_u4_best','_nk_dot_u1_best','_nk_angular_f32_best','_nk_angular_f64_best','_nk_angular_f16_best','_nk_angular_bf16_best','_nk_angular_i8_best','_nk_angular_u8_best','_nk_sqeuclidean_f32_best','_nk_sqeuclidean_f64_best','_nk_sqeuclidean_f16_best','_nk_sqeuclidean_bf16_best','_nk_sqeuclidean_i8_best','_nk_sqeuclidean_u8_best','_nk_euclidean_f32_best','_nk_euclidean_f64_best','_nk_euclidean_f16_best','_nk_euclidean_bf16_best','_nk_euclidean_i8_best','_nk_euclidean_u8_best','_nk_angular_e4m3_best','_nk_angular_e5m2_best','_nk_angular_e2m3_best','_nk_angular_e3m2_best','_nk_angular_i4_best','_nk_angular_u4_best','_nk_euclidean_e4m3_best','_nk_euclidean_e5m2_best','_nk_euclidean_e2m3_best','_nk_euclidean_e3m2_best','_nk_euclidean_i4_best','_nk_euclidean_u4_best','_nk_sqeuclidean_e4m3_best','_nk_sqeuclidean_e5m2_best','_nk_sqeuclidean_e2m3_best','_nk_sqeuclidean_e3m2_best','_nk_sqeuclidean_i4_best','_nk_sqeuclidean_u4_best','_nk_sqeuclidean_e2m1_best','_nk_sqeuclidean_u1_best','_nk_hamming_u1_best','_nk_hamming_u8_best','_nk_jaccard_u1_best','_nk_jaccard_u16_best','_nk_jaccard_u32_best','_nk_kullbackleibler_f32_best','_nk_kullbackleibler_f64_best','_nk_kullbackleibler_f16_best','_nk_kullbackleibler_bf16_best','_nk_jensenshannon_f32_best','_nk_jensenshannon_f64_best','_nk_jensenshannon_f16_best','_nk_jensenshannon_bf16_best','_nk_capabilities_detected_cpu','_nk_capabilities_compiled_cpu','_nk_capabilities_enabled_cpu','_nk_capabilities_name','_nk_status_name','_nk_dots_pack_size_f32_best','_nk_dots_pack_size_f64_best','_nk_dots_pack_size_f16_best','_nk_dots_pack_size_bf16_best','_nk_dots_pack_size_i8_best','_nk_dots_pack_size_u8_best','_nk_dots_pack_f32_best','_nk_dots_pack_f64_best','_nk_dots_pack_f16_best','_nk_dots_pack_bf16_best','_nk_dots_pack_i8_best','_nk_dots_pack_u8_best','_nk_dots_pack_transposed_f32_best','_nk_dots_pack_transposed_f16_best','_nk_dots_pack_transposed_bf16_best','_nk_dots_packed_f32_best','_nk_dots_packed_f64_best','_nk_dots_packed_f16_best','_nk_dots_packed_bf16_best','_nk_dots_packed_i8_best','_nk_dots_packed_u8_best','_nk_dots_packed_gradients_f16_best','_nk_dots_packed_gradients_bf16_best','_nk_dots_packed_gradients_workspace_f16_best','_nk_dots_packed_gradients_workspace_bf16_best','_nk_cast_best','_nk_dots_packed_shape_f32_best','_nk_dots_packed_shape_f64_best','_nk_dots_packed_shape_f16_best','_nk_dots_packed_shape_bf16_best','_nk_dots_packed_shape_i8_best','_nk_dots_packed_shape_u8_best','_nk_dots_symmetric_f32_best','_nk_dots_symmetric_f64_best','_nk_dots_symmetric_f16_best','_nk_dots_symmetric_bf16_best','_nk_dots_symmetric_i8_best','_nk_dots_symmetric_u8_best','_nk_angulars_packed_f32_best','_nk_angulars_packed_f64_best','_nk_angulars_packed_f16_best','_nk_angulars_packed_bf16_best','_nk_angulars_symmetric_f32_best','_nk_angulars_symmetric_f64_best','_nk_angulars_symmetric_f16_best','_nk_angulars_symmetric_bf16_best','_nk_euclideans_packed_f32_best','_nk_euclideans_packed_f64_best','_nk_euclideans_packed_f16_best','_nk_euclideans_packed_bf16_best','_nk_euclideans_symmetric_f32_best','_nk_euclideans_symmetric_f64_best','_nk_euclideans_symmetric_f16_best','_nk_euclideans_symmetric_bf16_best']"
        "SHELL:-sEXPORTED_RUNTIME_METHODS=['wasmMemory']" # Export memory object
        "SHELL:-sALLOW_MEMORY_GROWTH=1" # Dynamic memory
        "SHELL:-sENVIRONMENT=web,node" # Both browser and Node.js
        "SHELL:-sSINGLE_FILE=0" # Separate .wasm file (recommended)
        "SHELL:-sEXPORT_ALL=0" # Security - don't export everything
        "SHELL:-sSTANDALONE_WASM=0" # Keep JS wrapper (required for browser)
        "SHELL:-sINITIAL_MEMORY=16MB" # Initial heap size
        "SHELL:-sSTACK_SIZE=5MB" # Stack size for recursion
        "SHELL:-sIMPORTED_MEMORY=1" # The host hands in the memory
        $<$<CONFIG:Debug>:-sASSERTIONS=2> # Runtime checks in debug builds
        $<$<CONFIG:Release>:-flto> # Optimize across units at link time
    )
    target_compile_options(numkong_shared PRIVATE $<$<CONFIG:Release>:-flto>)

    # Memory64 link option for wasm64 builds, which also lifts the memory ceiling from 2 GB to 16 GB
    if (numkong_wasm64_)
        target_link_options(numkong_shared PRIVATE "SHELL:--target=wasm64" "SHELL:-sMAXIMUM_MEMORY=16GB")
    else ()
        target_link_options(numkong_shared PRIVATE "SHELL:-sMAXIMUM_MEMORY=2GB")
    endif ()

    # Under Emscripten numkong_shared is an executable (.js/.wasm), not a shared
    # library. CMake refuses target_link_libraries against an imported
    # executable unless it exports its symbol table. Upstream projects that
    # add_subdirectory(numkong) and link to numkong_shared need this.
    set_target_properties(numkong_shared PROPERTIES ENABLE_EXPORTS ON)
else ()
    add_library(numkong_static STATIC ${numkong_library_exclusion_} ${numkong_library_sources_})
    # Position-independent, as the bindings link it into shared objects and position-independent executables.
    set_target_properties(numkong_static PROPERTIES EXPORT_NAME static POSITION_INDEPENDENT_CODE ON)
    if (CMAKE_SYSTEM_NAME STREQUAL "WASI")
        set(numkong_libraries_ numkong_static)
    else ()
        add_library(numkong_shared SHARED ${numkong_library_exclusion_} ${numkong_library_sources_})
        # Windows exports every symbol, as `NUMKONG_API` spells no `__declspec` for the DLL.
        set_target_properties(numkong_shared PROPERTIES EXPORT_NAME shared WINDOWS_EXPORT_ALL_SYMBOLS ON)
        set(numkong_libraries_ numkong_static numkong_shared)
    endif ()
    foreach (library_ ${numkong_libraries_})
        # MSVC gates the C11 atomics `src/numkong.c` caches detection in behind a flag.
        target_compile_options(${library_} PRIVATE $<$<C_COMPILER_ID:MSVC>:/experimental:c11atomics /Gw>)

        # Hide all symbols by default; only NUMKONG_API-annotated API functions are exported.
        # Strip unwind tables from this pure-C library (saves ~78 KB).
        if (NOT MSVC)
            target_compile_options(
                ${library_} PRIVATE -fvisibility=hidden -fno-asynchronous-unwind-tables -fno-builtin-memset
                                    -fno-builtin-memcpy -fno-builtin-memmove
            )
            if (CMAKE_C_COMPILER_ID STREQUAL "GNU")
                target_compile_options(${library_} PRIVATE -fno-tree-loop-distribute-patterns)
            endif ()
        endif ()

        # MSVC ARM64 cross-compilation: <intrin.h> pulls in <winnt.h> which
        # requires _ARM64_ to be defined. The Visual Studio generator doesn't
        # always propagate this for pure-C targets, so it reaches every binding that includes the headers too.
        if (MSVC AND numkong_arch_arm64_)
            target_compile_definitions(${library_} PUBLIC _ARM64_)
        endif ()

        # Link-time optimization only for a monoversioned build, whose folded tables leave the kernels they skip out
        # of the link. A multiversioned library reaches every kernel through its tables, so LTO inlines nothing there
        # and would re-run the vectorizers the portable floor switches off, as Clang keeps no record of those flags in
        # the bitcode. Any other static archive ships machine code any toolchain, cGo included, can link. MSVC's `/GL`
        # objects hide the symbols `WINDOWS_EXPORT_ALL_SYMBOLS` must list.
        if (numkong_ipo_supported_ AND NOT MSVC AND NOT NUMKONG_MULTIVERSIONED)
            set_target_properties(${library_} PROPERTIES INTERPROCEDURAL_OPTIMIZATION TRUE)
            if (library_ STREQUAL "numkong_static")
                # Its objects are bitcode, so every link that takes them must optimize at link time too.
                target_link_options(${library_} INTERFACE ${CMAKE_C_COMPILE_OPTIONS_IPO} ${CMAKE_C_LINK_OPTIONS_IPO})
            endif ()
        endif ()

        # Every capability the toolchain builds; `nk_capabilities_enabled_cpu()` picks among them at load.
        target_link_libraries(${library_} PRIVATE $<BUILD_INTERFACE:numkong_cpu_capabilities_compiled>)
    endforeach ()
endif ()

# Every flavour of the library: C11, as `src/numkong.c` caches detection in <stdatomic.h> atomics, the warnings, the C
# ABI it answers, and the include paths its own units read. A monoversioned build folds each dispatch table to the
# kernel of the best enabled capability implementing its operation.
foreach (library_ ${numkong_libraries_})
    target_compile_features(${library_} PRIVATE c_std_11)
    target_link_libraries(${library_} PRIVATE $<BUILD_INTERFACE:numkong_warnings>)
    target_link_libraries(${library_} PUBLIC numkong_abi)
    # The library's units compile the kernels of `include/` and reach their private `dispatch.h` by name.
    target_include_directories(${library_} PRIVATE "${PROJECT_SOURCE_DIR}/include" "${PROJECT_SOURCE_DIR}/src")
    if (NOT NUMKONG_MULTIVERSIONED)
        target_compile_definitions(${library_} PRIVATE NUMKONG_MULTIVERSIONED=0)
    endif ()
    target_compile_definitions(${library_} PRIVATE ${numkong_selection_definitions_})
endforeach ()

add_subdirectory(cpp)

# The export set's names, which an installed core defines instead of this tree, so the bindings wrap it unchanged.
# Seeded from the environment at the first configure, as `build.rs` reads it, so `cmake-js` and wheels honour it.
set(NUMKONG_LIBRARY_DIR "$ENV{NUMKONG_LIBRARY_DIR}"
    CACHE PATH "The lib/ of an installed portable core, which bindings wrap instead of a build"
)
if (NUMKONG_LIBRARY_DIR)
    find_package(numkong CONFIG REQUIRED PATHS "${NUMKONG_LIBRARY_DIR}/cmake/numkong" NO_DEFAULT_PATH)
else ()
    add_library(numkong::abi ALIAS numkong_abi)
    add_library(numkong::types ALIAS numkong_types)
    add_library(numkong::header ALIAS numkong_header)
    add_library(numkong::static ALIAS numkong_static)
    add_library(numkong::cpp ALIAS numkong_cpp)
    if (TARGET numkong_shared AND NOT CMAKE_SYSTEM_NAME STREQUAL "Emscripten")
        add_library(numkong::shared ALIAS numkong_shared)
    endif ()
endif ()

# The `numkong._numkong` extension, which scikit-build-core builds and packages from `pyproject.toml`.
if (NUMKONG_BUILD_PYTHON)
    # scikit-build-core names the stable-ABI component for GIL interpreters and leaves it empty for free-threaded ones.
    find_package(Python 3.12 REQUIRED COMPONENTS Interpreter Development.Module ${SKBUILD_SABI_COMPONENT})
    if (SKBUILD_SABI_VERSION)
        set(numkong_python_sabi_ USE_SABI ${SKBUILD_SABI_VERSION})
    endif ()
    find_package(OpenMP COMPONENTS C)
    find_package(Threads REQUIRED)
    python_add_library(
        numkong_python MODULE WITH_SOABI ${numkong_python_sabi_} python/numkong.c python/tensor.c python/matrix.c
        python/types.c python/distance.c python/each.c python/trigonometry.c python/geospatial.c python/shapes.c
        python/alignments.c python/attention.c python/maxsim.c python/numpy_interop.c python/dlpack_interop.c
        src/parallel.c
    )
    set_target_properties(numkong_python PROPERTIES OUTPUT_NAME "_numkong")
    target_compile_features(numkong_python PRIVATE c_std_11)
    target_include_directories(numkong_python PRIVATE python src)
    target_link_libraries(
        numkong_python PRIVATE numkong::static numkong_warnings $<$<PLATFORM_ID:Linux,FreeBSD>:m> Threads::Threads
                               $<$<AND:$<BOOL:${OpenMP_C_FOUND}>,$<PLATFORM_ID:Linux,FreeBSD>>:OpenMP::OpenMP_C>
    )
    # The module's one export is its init function; the static library's kernels stay inside it.
    set_target_properties(numkong_python PROPERTIES C_VISIBILITY_PRESET hidden)
    if (APPLE)
        target_link_options(numkong_python PRIVATE "LINKER:-exported_symbol,_PyInit__numkong")
    elseif (NOT WIN32) # ? PE exports only what `dllexport` marks, and MinGW `lld` rejects the flag
        target_link_options(numkong_python PRIVATE "LINKER:--exclude-libs,ALL")
    endif ()
    install(TARGETS numkong_python DESTINATION numkong COMPONENT numkong_python)
endif ()

# The `numkong.node` addon, which `cmake-js` builds from `package.json` and which links the C interface as an archive.
if (NUMKONG_BUILD_NODE)
    if (NOT CMAKE_JS_INC)
        message(FATAL_ERROR "The Node addon is built by cmake-js, which supplies the headers and import library")
    endif ()
    find_package(OpenMP COMPONENTS C)
    find_package(Threads REQUIRED)
    # `CMAKE_JS_SRC` is the Windows delay-load hook and empty everywhere else.
    add_library(numkong_node SHARED javascript/numkong.c src/parallel.c ${CMAKE_JS_SRC})
    set_target_properties(numkong_node PROPERTIES PREFIX "" SUFFIX ".node" OUTPUT_NAME "numkong")
    target_compile_features(numkong_node PRIVATE c_std_11)
    target_include_directories(numkong_node PRIVATE ${CMAKE_JS_INC} include src)
    target_compile_definitions(numkong_node PRIVATE NAPI_VERSION=8)
    target_compile_options(numkong_node PRIVATE $<$<C_COMPILER_ID:MSVC>:/Zc:preprocessor>)
    target_link_libraries(
        numkong_node PRIVATE numkong::static numkong_warnings ${CMAKE_JS_LIB} Threads::Threads
                             $<$<AND:$<BOOL:${OpenMP_C_FOUND}>,$<PLATFORM_ID:Linux,FreeBSD>>:OpenMP::OpenMP_C>
    )
endif ()

# Shared-library test (tests runtime dispatch path)
if (NUMKONG_BUILD_TEST AND NUMKONG_BUILD_LIBRARIES AND TARGET numkong_shared AND NOT (numkong_FAMILIES_left_out_
                                                                                      OR numkong_DTYPES_left_out_)
)
    add_executable(numkong_cpu_shared_test ${numkong_test_sources_})
    target_include_directories(numkong_cpu_shared_test PRIVATE "${PROJECT_SOURCE_DIR}/cpp")
    target_link_libraries(
        numkong_cpu_shared_test numkong_shared numkong_types numkong_warnings fmt::fmt ${numkong_cxx_math_library_}
    )
    target_precompile_headers(numkong_cpu_shared_test PRIVATE ${numkong_test_precompiled_})

    # Mirror the shipped Release codegen.
    if (numkong_ipo_supported_ AND NOT NUMKONG_MULTIVERSIONED)
        set_target_properties(numkong_cpu_shared_test PROPERTIES INTERPROCEDURAL_OPTIMIZATION_RELEASE TRUE)
    endif ()

    # The shared-library test must exercise only the DLL dispatch path, so compile the test binary
    # at the platform baseline, without SIMD extensions. This keeps types.h auto-detection, such as
    # MSVC `_MSC_VER >= 1920` → `NUMKONG_TARGET_SKYLAKE=1`, from calling capability kernels directly.
    # All ISA-specific kernel coverage comes from numkong_cpu_test and numkong_cpu_header_test.
    target_link_libraries(numkong_cpu_shared_test numkong_cpu_capabilities_disabled_)

    add_test(NAME numkong_cpu_shared_test COMMAND numkong_cpu_shared_test)
endif ()

# One unit per GPU generation, as USearch builds them, so no cubin or code object carries another generation's
# kernels and the units compile in parallel. The dispatch units see every capability some listed code runs.
if (NUMKONG_CUDA_ARCH)
    find_package(CUDAToolkit 13.0 REQUIRED)
    string(REGEX REPLACE "-(real|virtual)" "" numkong_cuda_codes_ "${numkong_cuda_resolved_architectures_}")
    numkong_select_gpu_codes(
        numkong_cuda_unit_codes_ "${numkong_cuda_resolved_architectures_}" "${numkong_cuda_codes_}"
    )
    numkong_select_gpu_codes(
        numkong_ampere_unit_codes_ "${numkong_cuda_resolved_architectures_}" "${numkong_target_ampere_architectures}"
    )
    numkong_select_gpu_codes(
        numkong_ada_unit_codes_ "${numkong_cuda_resolved_architectures_}" "${numkong_target_ada_architectures}"
    )
    numkong_select_gpu_codes(
        numkong_hopper_unit_codes_ "${numkong_cuda_resolved_architectures_}" "${numkong_target_hopper_architectures}"
    )
    numkong_select_gpu_codes(
        numkong_blackwell_unit_codes_ "${numkong_cuda_resolved_architectures_}"
        "${numkong_target_blackwell_architectures}"
    )
    numkong_select_gpu_codes(
        numkong_blackwellrtx_unit_codes_ "${numkong_cuda_resolved_architectures_}"
        "${numkong_target_blackwellrtx_architectures}"
    )
    numkong_select_gpu_codes(
        numkong_blackwellultra_unit_codes_ "${numkong_cuda_resolved_architectures_}"
        "${numkong_target_blackwellultra_architectures}"
    )
    # The runtime CMake's own `CMAKE_CUDA_RUNTIME_LIBRARY` names, so a consumer keeping the runtime inside its shared
    # library sets it to Static before adding this directory and inherits the static archive.
    set(numkong_cuda_runtime_ CUDA::cudart)
    if (CMAKE_CUDA_RUNTIME_LIBRARY STREQUAL "Static")
        set(numkong_cuda_runtime_ CUDA::cudart_static)
    endif ()
    numkong_add_gpu_unit(
        src/capabilities/cuda.cu "${numkong_cuda_unit_codes_}" numkong_cuda_capabilities_compiled_
        ${numkong_cuda_runtime_}
    )
    numkong_add_gpu_unit(
        src/capabilities/ampere.cu "${numkong_ampere_unit_codes_}" numkong_cuda_capabilities_compiled_
        ${numkong_cuda_runtime_}
    )
    numkong_add_gpu_unit(
        src/capabilities/ada.cu "${numkong_ada_unit_codes_}" numkong_cuda_capabilities_compiled_
        ${numkong_cuda_runtime_}
    )
    numkong_add_gpu_unit(
        src/capabilities/hopper.cu "${numkong_hopper_unit_codes_}" numkong_cuda_capabilities_compiled_
        ${numkong_cuda_runtime_}
    )
    numkong_add_gpu_unit(
        src/capabilities/blackwell.cu "${numkong_blackwell_unit_codes_}" numkong_cuda_capabilities_compiled_
        ${numkong_cuda_runtime_}
    )
    numkong_add_gpu_unit(
        src/capabilities/blackwellrtx.cu "${numkong_blackwellrtx_unit_codes_}" numkong_cuda_capabilities_compiled_
        ${numkong_cuda_runtime_}
    )
    numkong_add_gpu_unit(
        src/capabilities/blackwellultra.cu "${numkong_blackwellultra_unit_codes_}" numkong_cuda_capabilities_compiled_
        ${numkong_cuda_runtime_}
    )
    foreach (library_ ${numkong_libraries_})
        target_link_libraries(${library_} PRIVATE $<BUILD_INTERFACE:numkong_cuda_capabilities_compiled_>)
    endforeach ()
endif ()

# Both GPU vendors may share one library: their units are separate files, each vendor has its own capability group,
# and each numbers its own devices.
if (NUMKONG_ROCM_ARCH)
    if (NOT TARGET hip::host) # another library in the same project may have found HIP already
        find_package(hip REQUIRED GLOBAL)
    endif ()
    numkong_select_gpu_codes(
        numkong_cdna3_unit_codes_ "${numkong_rocm_resolved_architectures_}" "${numkong_target_cdna3_architectures}"
    )
    numkong_select_gpu_codes(
        numkong_cdna4_unit_codes_ "${numkong_rocm_resolved_architectures_}" "${numkong_target_cdna4_architectures}"
    )
    numkong_select_gpu_codes(
        numkong_cdna5_unit_codes_ "${numkong_rocm_resolved_architectures_}" "${numkong_target_cdna5_architectures}"
    )
    numkong_add_gpu_unit(
        src/capabilities/rocm.hip "${numkong_rocm_resolved_architectures_}" numkong_rocm_capabilities_compiled_
        hip::host
    )
    numkong_add_gpu_unit(
        src/capabilities/cdna3.hip "${numkong_cdna3_unit_codes_}" numkong_rocm_capabilities_compiled_ hip::host
    )
    numkong_add_gpu_unit(
        src/capabilities/cdna4.hip "${numkong_cdna4_unit_codes_}" numkong_rocm_capabilities_compiled_ hip::host
    )
    numkong_add_gpu_unit(
        src/capabilities/cdna5.hip "${numkong_cdna5_unit_codes_}" numkong_rocm_capabilities_compiled_ hip::host
    )
    foreach (library_ ${numkong_libraries_})
        target_link_libraries(${library_} PRIVATE $<BUILD_INTERFACE:numkong_rocm_capabilities_compiled_>)
    endforeach ()
    set_target_properties(${numkong_libraries_} PROPERTIES HIP_ARCHITECTURES "${numkong_rocm_resolved_architectures_}")
    # HIP-Clang cannot read the GCC link-time-optimized objects of the CPU sources, so the host linker links.
    set_target_properties(${numkong_libraries_} PROPERTIES LINKER_LANGUAGE C)
endif ()

if (NUMKONG_METAL_ARCH)
    # Metal compiles its kernels on the device, so the C units hold only the host side of each Apple capability.
    add_library(numkong_metal_ OBJECT src/capabilities/metal.c src/capabilities/apple9.c src/capabilities/apple10.c)
    target_include_directories(
        numkong_metal_ PRIVATE "${PROJECT_SOURCE_DIR}/c" "${PROJECT_SOURCE_DIR}/include" "${PROJECT_SOURCE_DIR}/cpp"
                               "${PROJECT_SOURCE_DIR}/src"
    )
    set_target_properties(numkong_metal_ PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_link_libraries(
        numkong_metal_ PRIVATE numkong_cpu_capabilities_disabled_ numkong_metal_capabilities_compiled_ numkong_warnings
    )
    target_compile_definitions(numkong_metal_ PRIVATE ${numkong_selection_definitions_})
    target_compile_options(numkong_metal_ PRIVATE -fvisibility=hidden "--embed-dir=${PROJECT_SOURCE_DIR}/include")
    foreach (library_ ${numkong_libraries_})
        target_sources(${library_} PRIVATE $<TARGET_OBJECTS:numkong_metal_>)
        target_link_libraries(
            ${library_} PRIVATE $<BUILD_INTERFACE:numkong_metal_capabilities_compiled_>
            PUBLIC "-framework Metal" "-framework Foundation" "$<$<PLATFORM_ID:Darwin>:-framework IOKit>"
                   "$<$<PLATFORM_ID:Darwin>:-framework CoreFoundation>"
        )
        target_compile_options(${library_} INTERFACE ${numkong_embed_options_})
    endforeach ()
endif ()

# Configures CUDA suites for `architectures_`: C++23, `constexpr` host helpers
# callable from device code so the tensor views stay GPU-friendly, and the host baseline forwarded to NVCC.
function (numkong_configure_cuda_suite target_ architectures_)
    target_include_directories(
        ${target_} PRIVATE "${PROJECT_SOURCE_DIR}/c" "${PROJECT_SOURCE_DIR}/include" "${PROJECT_SOURCE_DIR}/cpp"
    )
    set_target_properties(
        ${target_} PROPERTIES CUDA_STANDARD 23 CUDA_STANDARD_REQUIRED YES CUDA_EXTENSIONS NO CUDA_ARCHITECTURES
                                                                                             "${architectures_}"
    )
    target_compile_options(${target_} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>)
    if (MSVC)
        # {fmt} demands `/utf-8` for Unicode output, which NVCC's front end on Windows cannot honour.
        target_compile_definitions(${target_} PRIVATE FMT_UNICODE=0)
        if (numkong_arch_arm64_)
            target_compile_definitions(${target_} PRIVATE _ARM64_)
        endif ()
    elseif (numkong_arch_x8664_)
        target_compile_options(
            ${target_}
            PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-march=x86-64>
                    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-fno-tree-vectorize>
                    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-fno-tree-slp-vectorize>
        )
    elseif (numkong_arch_arm64_)
        target_compile_options(
            ${target_}
            PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-march=armv8-a>
                    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-fno-tree-vectorize>
                    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-fno-tree-slp-vectorize>
        )
    endif ()
    target_link_libraries(${target_} PRIVATE fmt::fmt)
endfunction ()

# Compiles a ROCm test target for `architectures_` the way every ROCm test expects: C++23 over the public headers.
function (numkong_configure_rocm_test target_ architectures_)
    target_include_directories(
        ${target_} PRIVATE "${PROJECT_SOURCE_DIR}/c" "${PROJECT_SOURCE_DIR}/include" "${PROJECT_SOURCE_DIR}/cpp"
    )
    set_target_properties(
        ${target_} PROPERTIES HIP_ARCHITECTURES "${architectures_}" HIP_STANDARD 23 HIP_STANDARD_REQUIRED YES
                              HIP_EXTENSIONS NO
    )
    target_link_libraries(${target_} PRIVATE fmt::fmt)
endfunction ()

# An object library of GPU suite or benchmark units over the public headers. A vendor this build compiles takes its
# capabilities; otherwise the units compile away as C++, as every `cross_*` family does off its platform.
function (numkong_add_gpu_leaf leaf_ enabled_ capabilities_)
    add_library(${leaf_} OBJECT ${ARGN})
    target_include_directories(
        ${leaf_} PRIVATE "${PROJECT_SOURCE_DIR}/c" "${PROJECT_SOURCE_DIR}/include" "${PROJECT_SOURCE_DIR}/cpp"
    )
    target_link_libraries(${leaf_} PRIVATE fmt::fmt numkong_cpu_capabilities_disabled_ numkong_warnings)
    target_compile_features(${leaf_} PRIVATE cxx_std_23)
    if (enabled_)
        target_link_libraries(${leaf_} PRIVATE ${capabilities_})
    else ()
        set_source_files_properties(${ARGN} PROPERTIES LANGUAGE CXX)
    endif ()
endfunction ()

if (TARGET numkong_cpu_test)
    numkong_add_gpu_leaf(
        numkong_test_cuda "${NUMKONG_CUDA_ARCH}" numkong_cuda_capabilities_compiled_ test/cross_cuda.cu
        test/each_cuda.cu test/cast_cuda.cu test/reduce_cuda.cu test/tensor_cuda.cu test/shapes_cuda.cu
        test/alignments_cuda.cu
    )
    # CMake keeps one language per source, so HIP reaches the unit it shares with CUDA through an include
    file(CONFIGURE OUTPUT test/shapes_rocm.hip CONTENT "#if defined(__HIP__)
#include \"@PROJECT_SOURCE_DIR@/test/shapes_cuda.cu\"
#else
#include \"@PROJECT_SOURCE_DIR@/test/harness.hpp\"
void ashvardanian::numkong::test::run_shapes_rocm_cases() {}
#endif
" @ONLY
    )
    file(CONFIGURE OUTPUT test/alignments_rocm.hip CONTENT "#if defined(__HIP__)
#include \"@PROJECT_SOURCE_DIR@/test/alignments_cuda.cu\"
#else
#include \"@PROJECT_SOURCE_DIR@/test/harness.hpp\"
void ashvardanian::numkong::test::run_alignments_rocm_cases() {}
#endif
" @ONLY
    )
    numkong_add_gpu_leaf(
        numkong_test_rocm "${NUMKONG_ROCM_ARCH}" numkong_rocm_capabilities_compiled_ test/cross_rocm.hip
        test/each_rocm.hip test/cast_rocm.hip "${CMAKE_CURRENT_BINARY_DIR}/test/shapes_rocm.hip"
        "${CMAKE_CURRENT_BINARY_DIR}/test/alignments_rocm.hip"
    )
    numkong_add_gpu_leaf(
        numkong_test_metal "${NUMKONG_METAL_ARCH}" numkong_metal_capabilities_compiled_ test/cross_metal.cpp
        test/each_metal.cpp test/cast_metal.cpp test/shapes_metal.cpp test/alignments_metal.cpp
    )
    foreach (test_ numkong_cpu_test numkong_cpu_shared_test)
        if (TARGET ${test_})
            target_sources(
                ${test_} PRIVATE $<TARGET_OBJECTS:numkong_test_cuda> $<TARGET_OBJECTS:numkong_test_rocm>
                                 $<TARGET_OBJECTS:numkong_test_metal>
            )
            if (NUMKONG_CUDA_ARCH)
                target_link_libraries(${test_} CUDA::cupti)
            endif ()
        endif ()
    endforeach ()
    if (NUMKONG_CUDA_ARCH)
        numkong_configure_cuda_suite(numkong_test_cuda "${numkong_cuda_resolved_architectures_}")
        target_link_libraries(numkong_test_cuda PRIVATE ${numkong_cuda_runtime_} CUDA::cupti)
    endif ()
    if (NUMKONG_ROCM_ARCH)
        numkong_configure_rocm_test(numkong_test_rocm "${numkong_rocm_resolved_architectures_}")
        target_link_libraries(numkong_test_rocm PRIVATE hip::host)
    endif ()
    if (NUMKONG_METAL_ARCH)
        target_compile_options(numkong_test_metal PRIVATE ${numkong_embed_options_})
    endif ()
endif ()

if (TARGET numkong_bench)
    numkong_add_gpu_leaf(
        numkong_bench_cuda "${NUMKONG_CUDA_ARCH}" numkong_cuda_capabilities_compiled_ bench/cross_cuda.cu
        bench/each_cuda.cu bench/cast_cuda.cu bench/reduce_cuda.cu
    )
    numkong_add_gpu_leaf(
        numkong_bench_rocm "${NUMKONG_ROCM_ARCH}" numkong_rocm_capabilities_compiled_ bench/cross_rocm.hip
        bench/each_rocm.hip
    )
    target_include_directories(numkong_bench_cuda PRIVATE "${PROJECT_SOURCE_DIR}/test")
    target_include_directories(numkong_bench_rocm PRIVATE "${PROJECT_SOURCE_DIR}/test")
    target_sources(numkong_bench PRIVATE $<TARGET_OBJECTS:numkong_bench_cuda> $<TARGET_OBJECTS:numkong_bench_rocm>)

    # CUDA rows in the same `numkong_bench`, from bench/*_cuda.cu, with optional cuBLAS, cuDNN and cuVS baselines.
    if (NUMKONG_CUDA_ARCH)
        find_package(CUDAToolkit 13.0 REQUIRED)
        numkong_configure_cuda_suite(numkong_bench_cuda "${numkong_cuda_resolved_architectures_}")
        target_compile_definitions(
            numkong_bench_cuda
            PRIVATE NUMKONG_COMPARE_TO_CUBLAS=$<BOOL:${NUMKONG_COMPARE_TO_CUBLAS}>
                    NUMKONG_COMPARE_TO_CUDNN=$<BOOL:${NUMKONG_COMPARE_TO_CUDNN}>
                    NUMKONG_COMPARE_TO_CUVS=$<BOOL:${NUMKONG_COMPARE_TO_CUVS}>
        )
        target_link_libraries(numkong_bench ${numkong_cuda_runtime_})
        target_link_libraries(numkong_bench_cuda PRIVATE ${numkong_cuda_runtime_})
        if (NUMKONG_COMPARE_TO_CUBLAS)
            target_link_libraries(numkong_bench CUDA::cublas CUDA::cublasLt)
            target_link_libraries(numkong_bench_cuda PRIVATE CUDA::cublas CUDA::cublasLt)
        endif ()
        if (NUMKONG_COMPARE_TO_CUDNN)
            include(cmake/numkong_cudnn.cmake)
            target_link_libraries(numkong_bench numkong_cudnn)
            target_link_libraries(numkong_bench_cuda PRIVATE numkong_cudnn)
        endif ()
        if (NUMKONG_COMPARE_TO_CUVS)
            include(cmake/numkong_cuvs.cmake)
            target_link_libraries(numkong_bench numkong_cuvs)
            target_link_libraries(numkong_bench_cuda PRIVATE numkong_cuvs)
        endif ()
    endif ()

    if (NUMKONG_ROCM_ARCH)
        numkong_configure_rocm_test(numkong_bench_rocm "${numkong_rocm_resolved_architectures_}")
        target_link_libraries(numkong_bench hip::host)
        target_link_libraries(numkong_bench_rocm PRIVATE hip::host)
    endif ()

    # Metal rows in the same `numkong_bench`, from bench/cross_metal.cpp, over the queue's shared memory.
    if (NUMKONG_METAL_ARCH)
        target_link_libraries(numkong_bench numkong_metal_capabilities_compiled_)
        target_link_libraries(numkong_bench "-framework Metal" "-framework Foundation")
    endif ()
endif ()

include(cmake/numkong_install.cmake)
