# RISC-V 64 Linux, cross-compiled with GCC 16 or newer, and run under QEMU.
#
# ~~~
#   sudo apt install g++-16-riscv64-linux-gnu qemu-user
#   cmake -B build_riscv64_gnu -D CMAKE_TOOLCHAIN_FILE=cmake/toolchain-riscv64-gnu.cmake
#   cmake --build build_riscv64_gnu
# ~~~
#
# Inputs, also read from the environment so try-compiles and `check_ipo_supported()` see them:
#   -D RISCV_TOOLCHAIN_PATH=/opt/riscv a self-contained toolchain with its own rootfs
#   -D RISCV_TRIPLE=riscv64-linux-gnu  the compiler prefix and multiarch directory
#   -D RISCV_COMPILER_SUFFIX=-16       for versioned compilers like `<triple>-gcc-16`
#   -D RISCV_SYSROOT=...               that rootfs, by default `<toolchain>/sysroot`
#   -D RISCV_QEMU_LD_PREFIX=...        guest libraries, `/usr/<triple>` or the sysroot
#   -D RISCV_QEMU_CPU=max              the emulated CPU
#   -D RISCV_MABI=lp64d                the ABI, the one flag nothing else sets
#
# GCC 16 is the floor: it is the first to implement `#pragma GCC target("arch=+v")` for RISC-V, so
# pass `-D RISCV_COMPILER_SUFFIX=-16` where only versioned compilers exist. QEMU emulates `max` by
# default, which runs every kit; `-D RISCV_QEMU_CPU=rv64` runs the RV64GC floor.
set(CMAKE_SYSTEM_NAME Linux)
set(CMAKE_SYSTEM_PROCESSOR riscv64)

set(cross_inputs_ RISCV_TOOLCHAIN_PATH RISCV_TRIPLE RISCV_COMPILER_SUFFIX RISCV_SYSROOT RISCV_QEMU_LD_PREFIX
                  RISCV_QEMU_CPU RISCV_MABI
)
foreach (input_ IN LISTS cross_inputs_)
    if (NOT DEFINED ${input_} AND NOT "$ENV{${input_}}" STREQUAL "")
        set(${input_} "$ENV{${input_}}")
    endif ()
endforeach ()
if (NOT DEFINED RISCV_TRIPLE)
    set(RISCV_TRIPLE riscv64-linux-gnu)
endif ()
if (NOT DEFINED RISCV_SYSROOT AND DEFINED RISCV_TOOLCHAIN_PATH)
    set(RISCV_SYSROOT "${RISCV_TOOLCHAIN_PATH}/sysroot")
endif ()
if (NOT DEFINED RISCV_QEMU_LD_PREFIX AND DEFINED ENV{QEMU_LD_PREFIX})
    set(RISCV_QEMU_LD_PREFIX "$ENV{QEMU_LD_PREFIX}")
elseif (NOT DEFINED RISCV_QEMU_LD_PREFIX AND DEFINED RISCV_SYSROOT)
    set(RISCV_QEMU_LD_PREFIX "${RISCV_SYSROOT}")
elseif (NOT DEFINED RISCV_QEMU_LD_PREFIX)
    set(RISCV_QEMU_LD_PREFIX "/usr/${RISCV_TRIPLE}")
endif ()
if (NOT DEFINED RISCV_QEMU_CPU)
    set(RISCV_QEMU_CPU max)
endif ()
if (NOT DEFINED RISCV_MABI)
    set(RISCV_MABI lp64d)
endif ()
set(ENV{RISCV_TOOLCHAIN_PATH} "${RISCV_TOOLCHAIN_PATH}")
set(ENV{RISCV_TRIPLE} "${RISCV_TRIPLE}")
set(ENV{RISCV_COMPILER_SUFFIX} "${RISCV_COMPILER_SUFFIX}")
set(ENV{RISCV_SYSROOT} "${RISCV_SYSROOT}")
set(ENV{RISCV_QEMU_LD_PREFIX} "${RISCV_QEMU_LD_PREFIX}")
set(ENV{RISCV_QEMU_CPU} "${RISCV_QEMU_CPU}")
set(ENV{RISCV_MABI} "${RISCV_MABI}")
set(CMAKE_TRY_COMPILE_PLATFORM_VARIABLES ${cross_inputs_})
set(CMAKE_TRY_COMPILE_TARGET_TYPE STATIC_LIBRARY)

if (DEFINED RISCV_TOOLCHAIN_PATH)
    set(cross_prefix_ "${RISCV_TOOLCHAIN_PATH}/bin/${RISCV_TRIPLE}-")
else ()
    set(cross_prefix_ "${RISCV_TRIPLE}-")
endif ()
set(CMAKE_C_COMPILER "${cross_prefix_}gcc${RISCV_COMPILER_SUFFIX}")
set(CMAKE_CXX_COMPILER "${cross_prefix_}g++${RISCV_COMPILER_SUFFIX}")
set(CMAKE_C_FLAGS_INIT "-mabi=${RISCV_MABI}")
set(CMAKE_CXX_FLAGS_INIT "-mabi=${RISCV_MABI}")
if (DEFINED RISCV_SYSROOT)
    set(CMAKE_SYSROOT "${RISCV_SYSROOT}")
    set(CMAKE_FIND_ROOT_PATH "${RISCV_SYSROOT}")
endif ()

find_program(cross_qemu_ qemu-riscv64)
if (cross_qemu_)
    set(CMAKE_CROSSCOMPILING_EMULATOR "${cross_qemu_};-L;${RISCV_QEMU_LD_PREFIX};-cpu;${RISCV_QEMU_CPU}")
endif ()

set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_PACKAGE ONLY)
