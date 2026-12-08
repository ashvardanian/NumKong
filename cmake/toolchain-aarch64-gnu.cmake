# AArch64 Linux with glibc, compiled by GCC, run under QEMU.
#
# ~~~
#   sudo apt install g++-aarch64-linux-gnu qemu-user
#   cmake --preset linux_arm64
#   cmake --build --preset linux_arm64
#   ctest --preset linux_arm64
# ~~~
#
# Inputs:
#   -D CMAKE_SYSROOT=...    a target root in place of the Debian layout under `/usr/<triple>`
#   QEMU_LD_PREFIX=...      the guest libraries, from the environment, by default that root
#   -D AARCH64_QEMU_CPU=max the emulated CPU
#
# QEMU emulates `max` by default, which runs every capability; `-D AARCH64_QEMU_CPU=cortex-a53`
# runs the ARMv8.0 floor.
set(CMAKE_SYSTEM_NAME Linux)
set(CMAKE_SYSTEM_PROCESSOR aarch64)
# Debian and Fedora name a cross GCC `<triple>-gcc`, Ubuntu only `<triple>-gcc-<major>`, whose newest sorts last.
file(GLOB cross_gcc_ "/usr/bin/aarch64-linux-gnu-gcc-[1-9][0-9]")
file(GLOB cross_gxx_ "/usr/bin/aarch64-linux-gnu-g++-[1-9][0-9]")
if (cross_gcc_ AND cross_gxx_)
    list(GET cross_gcc_ -1 newest_gcc_)
    list(GET cross_gxx_ -1 newest_gxx_)
endif ()
find_program(CMAKE_C_COMPILER NAMES aarch64-linux-gnu-gcc ${newest_gcc_} REQUIRED)
find_program(CMAKE_CXX_COMPILER NAMES aarch64-linux-gnu-g++ ${newest_gxx_} REQUIRED)
set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_PACKAGE ONLY)
# QEMU's loader prefix follows CMAKE_SYSROOT, but not the host's `/` that holds no target loader, else Debian's layout.
if (DEFINED ENV{QEMU_LD_PREFIX})
    set(cross_loader_ "$ENV{QEMU_LD_PREFIX}")
elseif (CMAKE_SYSROOT AND NOT CMAKE_SYSROOT STREQUAL "/")
    set(cross_loader_ "${CMAKE_SYSROOT}")
else ()
    set(cross_loader_ "/usr/aarch64-linux-gnu")
endif ()
set(AARCH64_QEMU_CPU "max" CACHE STRING "The CPU `qemu-aarch64` emulates")
find_program(cross_runner_ qemu-aarch64)
if (cross_runner_)
    set(CMAKE_CROSSCOMPILING_EMULATOR "${cross_runner_};-L;${cross_loader_};-cpu;${AARCH64_QEMU_CPU}")
endif ()
