# ARMv7 GNU toolchain for NumKong, driving GCC, to compile the AArch32 kernels without running them.
#
# Usage:
#   sudo apt install gcc-arm-linux-gnueabihf g++-arm-linux-gnueabihf
#   cmake --preset linux_armv7
#
# Optional inputs, the only ones naming the compilers, so a host `CC` or `CXX` can't replace them:
#   -D ARMV7_TRIPLE=arm-linux-gnueabihf # binary prefix
#   -D ARMV7_COMPILER_SUFFIX=-16        # selects `arm-linux-gnueabihf-gcc-16`, defaulting to the environment's

set(CMAKE_SYSTEM_NAME Linux)
set(CMAKE_SYSTEM_PROCESSOR arm)

if (DEFINED ENV{ARMV7_TRIPLE})
    set(ARMV7_TRIPLE "$ENV{ARMV7_TRIPLE}" CACHE STRING "ARMv7 target triple, used as the compiler prefix")
else ()
    set(ARMV7_TRIPLE "arm-linux-gnueabihf" CACHE STRING "ARMv7 target triple, used as the compiler prefix")
endif ()
set(ARMV7_COMPILER_SUFFIX "$ENV{ARMV7_COMPILER_SUFFIX}" CACHE STRING "Version suffix on the cross compiler, e.g. `-16`")
# `check_ipo_supported()` uses try_compile's whole-project signature, which ignores
# `CMAKE_TRY_COMPILE_PLATFORM_VARIABLES`, so the environment carries both as well.
set(ENV{ARMV7_TRIPLE} "${ARMV7_TRIPLE}")
set(ENV{ARMV7_COMPILER_SUFFIX} "${ARMV7_COMPILER_SUFFIX}")
set(CMAKE_TRY_COMPILE_PLATFORM_VARIABLES ARMV7_TRIPLE ARMV7_COMPILER_SUFFIX)

set(CMAKE_C_COMPILER "${ARMV7_TRIPLE}-gcc${ARMV7_COMPILER_SUFFIX}")
set(CMAKE_CXX_COMPILER "${ARMV7_TRIPLE}-g++${ARMV7_COMPILER_SUFFIX}")

# Toolchain validation only needs to prove the project compiles.
set(CMAKE_TRY_COMPILE_TARGET_TYPE STATIC_LIBRARY)

# Search paths for libraries and headers, target system only.
set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_PACKAGE ONLY)
