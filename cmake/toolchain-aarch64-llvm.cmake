# AArch64 LLVM toolchain for NumKong, driving Clang against the distribution's GCC cross sysroot.
#
# Usage:
#   sudo apt install clang lld gcc-aarch64-linux-gnu g++-aarch64-linux-gnu libc6-dev-arm64-cross qemu-user
#   cmake --preset linux_arm64_llvm -D LLVM_ROOT=/usr/lib/llvm-23
#
# Optional inputs:
#   -D LLVM_ROOT=/path/to/llvm
#   -D AARCH64_SYSROOT=/path/to/aarch64/sysroot
#   -D AARCH64_QEMU_LD_PREFIX=/usr/aarch64-linux-gnu
#   -D AARCH64_QEMU_CPU=max
#   -D AARCH64_TRIPLE=aarch64-linux-gnu
#
# Testing with QEMU:
#   Tests will automatically run under QEMU via CMAKE_CROSSCOMPILING_EMULATOR, on `max` by default,
#   which runs every kit, or on the ARMv8.0-A baseline with `-D AARCH64_QEMU_CPU=cortex-a53`.

set(CMAKE_SYSTEM_NAME Linux)
set(CMAKE_SYSTEM_PROCESSOR aarch64)

if (DEFINED ENV{AARCH64_TRIPLE})
    set(AARCH64_TRIPLE "$ENV{AARCH64_TRIPLE}" CACHE STRING "AArch64 target triple for LLVM cross-compilation")
else ()
    set(AARCH64_TRIPLE "aarch64-linux-gnu" CACHE STRING "AArch64 target triple for LLVM cross-compilation")
endif ()
set(ENV{AARCH64_TRIPLE} "${AARCH64_TRIPLE}")

# Only a self-contained rootfs is a sysroot. Distribution cross packages install into the build
# root, so the sysroot is `/` — Clang's default — and `--target` alone finds the multiarch paths.
if (DEFINED ENV{AARCH64_SYSROOT})
    set(AARCH64_SYSROOT "$ENV{AARCH64_SYSROOT}" CACHE PATH "AArch64 sysroot for LLVM cross-compilation")
endif ()
if (DEFINED AARCH64_SYSROOT)
    set(ENV{AARCH64_SYSROOT} "${AARCH64_SYSROOT}")
endif ()

# `qemu-user`'s `-L` is the guest *interpreter* prefix, not a sysroot: it is where
# `ld-linux-aarch64.so.1` and the guest shared libraries live. On Debian that is
# `/usr/<triple>` even though the compiler sysroot is `/`, so it is its own input, and a
# self-contained rootfs carries its own loader. Left uncached, the default follows the sysroot.
if (NOT DEFINED AARCH64_QEMU_LD_PREFIX)
    if (DEFINED ENV{QEMU_LD_PREFIX})
        set(AARCH64_QEMU_LD_PREFIX "$ENV{QEMU_LD_PREFIX}")
    elseif (AARCH64_SYSROOT AND NOT AARCH64_SYSROOT STREQUAL "/")
        set(AARCH64_QEMU_LD_PREFIX "${AARCH64_SYSROOT}")
    else ()
        set(AARCH64_QEMU_LD_PREFIX "/usr/${AARCH64_TRIPLE}")
    endif ()
endif ()

# `max` enables every extension QEMU implements for this target.
if (DEFINED ENV{AARCH64_QEMU_CPU})
    set(AARCH64_QEMU_CPU "$ENV{AARCH64_QEMU_CPU}" CACHE STRING "CPU model for `qemu-aarch64 -cpu`")
else ()
    set(AARCH64_QEMU_CPU "max" CACHE STRING "CPU model for `qemu-aarch64 -cpu`")
endif ()
set(ENV{AARCH64_QEMU_CPU} "${AARCH64_QEMU_CPU}")

if (DEFINED ENV{LLVM_ROOT})
    set(LLVM_ROOT "$ENV{LLVM_ROOT}" CACHE PATH "LLVM toolchain root for cross-compilation")
elseif (EXISTS "/opt/homebrew/opt/llvm/bin/clang")
    set(LLVM_ROOT "/opt/homebrew/opt/llvm" CACHE PATH "LLVM toolchain root for cross-compilation")
elseif (EXISTS "/usr/local/opt/llvm/bin/clang")
    set(LLVM_ROOT "/usr/local/opt/llvm" CACHE PATH "LLVM toolchain root for cross-compilation")
endif ()
if (DEFINED LLVM_ROOT)
    set(ENV{LLVM_ROOT} "${LLVM_ROOT}")
endif ()

# `check_ipo_supported()` uses try_compile's whole-project signature, which ignores
# `CMAKE_TRY_COMPILE_PLATFORM_VARIABLES` — hence the duplicate `set(ENV{...})` above.
set(CMAKE_TRY_COMPILE_PLATFORM_VARIABLES LLVM_ROOT AARCH64_SYSROOT AARCH64_QEMU_LD_PREFIX AARCH64_QEMU_CPU
                                         AARCH64_TRIPLE
)

if (DEFINED LLVM_ROOT)
    set(numkong_llvm_bin_ "${LLVM_ROOT}/bin")
    set(CMAKE_C_COMPILER "${numkong_llvm_bin_}/clang")
    set(CMAKE_CXX_COMPILER "${numkong_llvm_bin_}/clang++")
    set(CMAKE_AR "${numkong_llvm_bin_}/llvm-ar")
    set(CMAKE_RANLIB "${numkong_llvm_bin_}/llvm-ranlib")
else ()
    find_program(CMAKE_C_COMPILER clang REQUIRED)
    find_program(CMAKE_CXX_COMPILER clang++ REQUIRED)
    find_program(CMAKE_AR llvm-ar REQUIRED)
    find_program(CMAKE_RANLIB llvm-ranlib REQUIRED)
endif ()
# The host's GNU linker reads no LLVM bitcode for another architecture, which link-time optimization leaves.
set(CMAKE_LINKER_TYPE LLD)

if (DEFINED AARCH64_SYSROOT)
    set(CMAKE_SYSROOT "${AARCH64_SYSROOT}")
endif ()
set(CMAKE_C_COMPILER_TARGET "${AARCH64_TRIPLE}")
set(CMAKE_CXX_COMPILER_TARGET "${AARCH64_TRIPLE}")
set(CMAKE_ASM_COMPILER_TARGET "${AARCH64_TRIPLE}")

# No `-march` here: `CMakeLists.txt` pins the dispatch floor with `-march=armv8-a`, and each kit
# picks its own instructions per function.

find_program(numkong_qemu_aarch64_ qemu-aarch64)
if (numkong_qemu_aarch64_)
    set(CMAKE_CROSSCOMPILING_EMULATOR "${numkong_qemu_aarch64_};-L;${AARCH64_QEMU_LD_PREFIX};-cpu;${AARCH64_QEMU_CPU}")
endif ()

if (DEFINED AARCH64_SYSROOT)
    set(CMAKE_FIND_ROOT_PATH "${AARCH64_SYSROOT}")
endif ()
set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_PACKAGE ONLY)
