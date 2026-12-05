# AArch64 Linux, cross-compiled with GCC, and run under QEMU.
#
# ~~~
#   sudo apt install g++-aarch64-linux-gnu qemu-user
#   cmake -B build_aarch64_gnu -D CMAKE_TOOLCHAIN_FILE=cmake/toolchain-aarch64-gnu.cmake
#   cmake --build build_aarch64_gnu
# ~~~
#
# Inputs, also read from the environment so try-compiles and `check_ipo_supported()` see them:
#   -D AARCH64_TOOLCHAIN_PATH=/opt/aarch a self-contained toolchain with its own rootfs
#   -D AARCH64_TRIPLE=aarch64-linux-gnu  the compiler prefix and multiarch directory
#   -D AARCH64_COMPILER_SUFFIX=-15       for versioned compilers like `<triple>-gcc-15`
#   -D AARCH64_SYSROOT=...               that rootfs, by default `<toolchain>/sysroot`
#   -D AARCH64_QEMU_LD_PREFIX=...        guest libraries, `/usr/<triple>` or the sysroot
#   -D AARCH64_QEMU_CPU=max              the emulated CPU
#
# QEMU emulates `max` by default, which runs every capability; `-D AARCH64_QEMU_CPU=cortex-a53`
# runs the ARMv8.0 floor.
set(CMAKE_SYSTEM_NAME Linux)
set(CMAKE_SYSTEM_PROCESSOR aarch64)

set(cross_inputs_ AARCH64_TOOLCHAIN_PATH AARCH64_TRIPLE AARCH64_COMPILER_SUFFIX AARCH64_SYSROOT AARCH64_QEMU_LD_PREFIX
                  AARCH64_QEMU_CPU
)
foreach (input_ IN LISTS cross_inputs_)
    if (NOT DEFINED ${input_} AND NOT "$ENV{${input_}}" STREQUAL "")
        set(${input_} "$ENV{${input_}}")
    endif ()
endforeach ()
if (NOT DEFINED AARCH64_TRIPLE)
    set(AARCH64_TRIPLE aarch64-linux-gnu)
endif ()
if (NOT DEFINED AARCH64_SYSROOT AND DEFINED AARCH64_TOOLCHAIN_PATH)
    set(AARCH64_SYSROOT "${AARCH64_TOOLCHAIN_PATH}/sysroot")
endif ()
if (NOT DEFINED AARCH64_QEMU_LD_PREFIX AND DEFINED ENV{QEMU_LD_PREFIX})
    set(AARCH64_QEMU_LD_PREFIX "$ENV{QEMU_LD_PREFIX}")
elseif (NOT DEFINED AARCH64_QEMU_LD_PREFIX AND DEFINED AARCH64_SYSROOT)
    set(AARCH64_QEMU_LD_PREFIX "${AARCH64_SYSROOT}")
elseif (NOT DEFINED AARCH64_QEMU_LD_PREFIX)
    set(AARCH64_QEMU_LD_PREFIX "/usr/${AARCH64_TRIPLE}")
endif ()
if (NOT DEFINED AARCH64_QEMU_CPU)
    set(AARCH64_QEMU_CPU max)
endif ()
set(ENV{AARCH64_TOOLCHAIN_PATH} "${AARCH64_TOOLCHAIN_PATH}")
set(ENV{AARCH64_TRIPLE} "${AARCH64_TRIPLE}")
set(ENV{AARCH64_COMPILER_SUFFIX} "${AARCH64_COMPILER_SUFFIX}")
set(ENV{AARCH64_SYSROOT} "${AARCH64_SYSROOT}")
set(ENV{AARCH64_QEMU_LD_PREFIX} "${AARCH64_QEMU_LD_PREFIX}")
set(ENV{AARCH64_QEMU_CPU} "${AARCH64_QEMU_CPU}")
set(CMAKE_TRY_COMPILE_PLATFORM_VARIABLES ${cross_inputs_})
set(CMAKE_TRY_COMPILE_TARGET_TYPE STATIC_LIBRARY)

if (DEFINED AARCH64_TOOLCHAIN_PATH)
    set(cross_prefix_ "${AARCH64_TOOLCHAIN_PATH}/bin/${AARCH64_TRIPLE}-")
else ()
    set(cross_prefix_ "${AARCH64_TRIPLE}-")
endif ()
set(CMAKE_C_COMPILER "${cross_prefix_}gcc${AARCH64_COMPILER_SUFFIX}")
set(CMAKE_CXX_COMPILER "${cross_prefix_}g++${AARCH64_COMPILER_SUFFIX}")
if (DEFINED AARCH64_SYSROOT)
    set(CMAKE_SYSROOT "${AARCH64_SYSROOT}")
    set(CMAKE_FIND_ROOT_PATH "${AARCH64_SYSROOT}")
endif ()

find_program(cross_qemu_ qemu-aarch64)
if (cross_qemu_)
    set(CMAKE_CROSSCOMPILING_EMULATOR "${cross_qemu_};-L;${AARCH64_QEMU_LD_PREFIX};-cpu;${AARCH64_QEMU_CPU}")
endif ()

set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_PACKAGE ONLY)
