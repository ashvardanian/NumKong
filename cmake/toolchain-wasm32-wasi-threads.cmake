# WebAssembly 32-bit under WASI Preview 1 threads, over an imported shared memory, and run under Wasmtime.
#
# ~~~
#   curl https://wasmtime.dev/install.sh -sSf | bash -s -- --version v36.0.23
#   ln -sf wasmtime ~/.wasmtime/bin/wasmtime-threads
#   export WASI_SDK_PATH=~/wasi-sdk # unpacked from github.com/WebAssembly/wasi-sdk/releases
#   cmake --preset wasm32_wasi_threads
#   cmake --build --preset wasm32_wasi_threads
#   ctest --preset wasm32_wasi_threads
# ~~~
#
# The runner is found as `wasmtime-threads`, so the Wasmtime LTS that still spawns wasi-threads can sit beside a newer
# `wasmtime`.

set(CMAKE_SYSTEM_NAME WASI)
set(CMAKE_SYSTEM_VERSION 1)
set(CMAKE_SYSTEM_PROCESSOR wasm32)

if (DEFINED WASI_SDK_PATH)
    set(wasi_sdk_path_ "${WASI_SDK_PATH}")
elseif (DEFINED ENV{WASI_SDK_PATH})
    set(wasi_sdk_path_ "$ENV{WASI_SDK_PATH}")
elseif (EXISTS "$ENV{HOME}/wasi-sdk/bin")
    set(wasi_sdk_path_ "$ENV{HOME}/wasi-sdk")
else ()
    message(FATAL_ERROR "Set WASI_SDK_PATH to the WASI SDK installation path")
endif ()
file(TO_CMAKE_PATH "${wasi_sdk_path_}" wasi_sdk_path_)
set(ENV{WASI_SDK_PATH} "${wasi_sdk_path_}")

if (CMAKE_HOST_WIN32)
    set(wasi_tool_suffix_ ".exe")
else ()
    set(wasi_tool_suffix_ "")
endif ()

set(CMAKE_C_COMPILER "${wasi_sdk_path_}/bin/clang${wasi_tool_suffix_}")
set(CMAKE_CXX_COMPILER "${wasi_sdk_path_}/bin/clang++${wasi_tool_suffix_}")
set(CMAKE_AR "${wasi_sdk_path_}/bin/llvm-ar${wasi_tool_suffix_}")
set(CMAKE_RANLIB "${wasi_sdk_path_}/bin/llvm-ranlib${wasi_tool_suffix_}")
set(CMAKE_SYSROOT "${wasi_sdk_path_}/share/wasi-sysroot")
set(CMAKE_FIND_ROOT_PATH "${CMAKE_SYSROOT}")

set(CMAKE_C_FLAGS_INIT "--target=wasm32-wasip1-threads -pthread")
set(CMAKE_CXX_FLAGS_INIT "--target=wasm32-wasip1-threads -pthread")
set(CMAKE_EXE_LINKER_FLAGS_INIT
    "-Wl,--import-memory -Wl,--export-memory -Wl,--shared-memory -Wl,--max-memory=2147483648 -Wl,-z,stack-size=1048576"
)

set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_PACKAGE ONLY)

find_program(wasi_threads_runner_ wasmtime-threads PATHS "$ENV{HOME}/.wasmtime/bin")
find_program(wasi_threads_runner_ wasmtime PATHS "$ENV{HOME}/.wasmtime/bin")
if (wasi_threads_runner_)
    set(CMAKE_CROSSCOMPILING_EMULATOR
        "${wasi_threads_runner_};run;-W;relaxed-simd=y,threads=y,exceptions=y;-S;threads=y,inherit-env=y;--dir;.;--dir;${CMAKE_BINARY_DIR}"
        CACHE STRING "Runs the threaded WASI tests"
    )
endif ()
