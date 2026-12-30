# Contributing to NumKong

To keep the quality of the code high, we follow the [coding style and conventions](https://github.com/ashvardanian/ashvardanian/blob/master/CONTRIBUTING.md) shared across multiple projects — covering Git history, C++ and Python formatting, dependency management, and documentation.

## Bugs First

The most useful contributions, in order:

- __A reproducible bug report:__ the smallest input that fails, the exact version and build, the hardware, and what you expected.
- __A bug fix__ with the test that catches it.
- __A feature request__ that describes the problem you face.

Features, refactors and "improvements" come last, and only after we agree on a design in an issue.
NumKong keeps one design language across its kernels, C interface and bindings, and code written before that conversation rarely fits it.

## Directory Tree

Each line below names a path and the layer or binding it holds:

```
c/numkong/                The C interface: one .h per kernel family with its dispatch points, types and capabilities
include/numkong/          The C kernels, CUDA C and MSL, and the GPU runtimes
include/numkong/*.hpp     The containers of numkong::types: types, memory, vector and tensor
include/numkong/*/        Kernels, one file per CPU or GPU capability — serial, haswell, neon, sme, rvv, ampere, etc.
cpp/numkong/              The verbs of numkong::cpp: one .hpp per kernel family, plus devices, random and the numkong.hpp umbrella
src/                      Library units: per-family dispatch points, per-capability kernels, binding thread pools
probes/                   One compile probe per capability, `<capability>.c`, which CMake runs for every binding
test/                     C++ precision tests — see test/README.md
bench/                    C++ benchmark suite and JS bench runner — see bench/README.md
python/                   CPython extension, no SWIG or PyBind11
javascript/               Node.js native addon + Emscripten WASM + TypeScript API
rust/                     Rust FFI bindings
swift/                    Swift Package Manager bindings
golang/                   Go cgo bindings
mojo/                     Mojo bindings, opening the shared library at run time
cmake/                    The ISA probe module, the package config, and cross-compilation toolchain files
```

A file never includes both a library's SDK umbrella `<X/X.hpp>` and its native umbrella `<X.hpp>`, for this library and every sibling, and nothing under `include/` includes a header that resolves under `cpp/`; C headers are the ABI every SDK sits on, so they are free everywhere. `.githooks/pre-commit` refuses both.

Each kernel library, such as NumKong or StringZilla, keeps its containers in `include/<lib>/*.hpp` behind its `::types` target, which links only the C ABI, carries no define, includes no kernel and calls nothing the library exports.
Each engine keeps its templates in `include/<lib>/`, which its `::header` target names.
ForkUnion and SmashTable define nothing for header-only builds, so their `::header` is also their container layer.
Every operation one of a library's kernels backs is a verb under `cpp/`, which links the library, calls only `_best` exports and includes only C and `::types` headers.
Packed owners live beside those verbs and store their bytes in `vector<byte_t>` with the caller's allocator.
The types headers take no packing callbacks.
No relative header path sits in two of `c/`, `include/` and `cpp/`.
A product's `include/` takes a sibling's `::types` and C headers, never its `cpp/` verbs, and no binding calls a `_serial` kernel.
`.githooks/pre-commit` refuses each of these.

## C and C++

### Building

The presets in `CMakePresets.json` are the configurations CI builds, and `cmake --list-presets` shows the ones this machine can run.

```sh
cmake --preset release -D NUMKONG_COMPARE_TO_BLAS=1
cmake --build --preset release
ctest --preset release                  # the static and shared-library suites
build_release/numkong_bench
```

`debug`, `check`, `cuda`, `rocm`, `metal`, the `linux_<arch>` cross builds under QEMU, Android and WASM follow the same three commands.
The cross-compiling presets build through `cmake/toolchain-<target>.cmake`, each opening with the commands that install or locate its compiler, SDK and runner.
Machine-specific settings, like a compiler path, belong in an untracked `CMakeUserPresets.json`.

| CMake Flag                    | Default             | Description                                                                   |
| :---------------------------- | :------------------ | :---------------------------------------------------------------------------- |
| `NUMKONG_BUILD_TEST`          | `OFF`               | Compile precision tests, and with the shared library also tests against it    |
| `NUMKONG_BUILD_BENCH`         | `OFF`               | Compile micro-benchmarks                                                      |
| `NUMKONG_BUILD_PYTHON`        | `OFF`               | Compile the CPython extension, as `pip install .` does through scikit-build   |
| `NUMKONG_BUILD_NODE`          | `OFF`               | Compile the Node addon, as `npm run build-native` does through `cmake-js`     |
| `NUMKONG_BUILD_SWIFT`         | `OFF`               | Package the static library for SwiftPM, as the `swift` preset does            |
| `NUMKONG_BUILD_LIBRARIES`     | `ON`, if top-level  | Build and install the static and shared libraries by default                  |
| `NUMKONG_INSTALL`             | `ON`, if top-level  | Install headers, libraries, and the CMake package files                       |
| `NUMKONG_INSTALL_HEADER`      | `OFF`               | Also install the kernels of `include/numkong/<family>/` and `numkong::header` |
| `NUMKONG_BUILD_SANITIZERS`    | `off`               | Instrument the build with `address`, plus UBSan, or `thread`                  |
| `NUMKONG_WERROR`              | `OFF`               | Treat warnings as errors, as the `check` preset does                          |
| `NUMKONG_CUDA_ARCH`           | empty, for no CUDA  | NVIDIA code: `all` for the release set, `native`, or one like `100f`          |
| `NUMKONG_ROCM_ARCH`           | empty, for no ROCm  | AMD code: `all` for `gfx942;gfx950;gfx1250;gfx1251`, `native`, or one         |
| `NUMKONG_METAL_ARCH`          | empty, for no Metal | Apple GPU families to embed: `all` for `apple7;apple9;apple10`, or one        |
| `NUMKONG_COMPARE_TO_BLAS`     | `AUTO`              | Include OpenBLAS, or Apple's Accelerate on macOS, into test/bench comparisons |
| `NUMKONG_COMPARE_TO_MKL`      | `AUTO`              | Include Intel MKL into test/bench comparisons                                 |
| `NUMKONG_COMPARE_TO_CUBLAS`   | `ON`                | Include cuBLASLt and cuBLAS into CUDA benchmarks                              |
| `NUMKONG_COMPARE_TO_CUDNN`    | `OFF`               | Include cuDNN attention into CUDA benchmarks, from `NUMKONG_CUDNN_ROOT`       |
| `NUMKONG_COMPARE_TO_CUVS`     | `OFF`               | Include cuVS distances into CUDA benchmarks, from `NUMKONG_CUVS_ROOTS`        |
| `NUMKONG_MARCH`               | `$NUMKONG_MARCH`    | The floor: `x86-64-v3`, a CPU, the host's `native`, or a WASM `v128relaxed`   |
| `NUMKONG_MULTIVERSIONED`      | `ON`                | `OFF` keeps one kernel per operation, the best the floor implies              |
| `NUMKONG_FAMILIES`            | every family        | Kernel families to compile; `scalar` and `cast` always compile                |
| `NUMKONG_DTYPES`              | every dtype         | Dtypes to compile kernels for; left-out ones answer `nk_unsupported_k`        |
| `NUMKONG_TARGET_<CAPABILITY>` | its probe's verdict | `0` drops a capability, `1` keeps one where its probe compiles                |

Every binding builds the static library through this `CMakeLists.txt`, or links one it built, so CMake is the one place that probes which capabilities the toolchain builds.
Each capability's probe, `probes/<capability>.c`, calls one of its kernels, compiled header-only at the baseline flags as the library compiles it.
Capabilities are scoped per function by target pragmas on every platform; LASX, POWER9 and POWER10 need GCC 15 or newer for that, and other toolchains leave them off.
The library compiles every capability the toolchain builds and dispatches between them by runtime detection, and `-D NUMKONG_TARGET_<CAPABILITY>=0` leaves a capability out.
A monoversioned build, `-D NUMKONG_MULTIVERSIONED=OFF`, keeps only the capabilities whose predefined macros `NUMKONG_MARCH` implies, as `probes/implied.c` reads them through `types.h`, and folds each dispatch table to its best kernel.
There `-D NUMKONG_TARGET_<CAPABILITY>=1` vouches for a capability no compiler macro reports, as MSVC reports none of the AVX-512 subsets.
A monoversioned build names one machine: one CPU, and at most one GPU architecture per vendor that every GPU in it shares.
It compiles the best capability that machine runs and folds every dispatch row to it, and CMake refuses two CUDA or two ROCm architectures with `NUMKONG_MULTIVERSIONED=OFF`.
On any other machine, or under a mask narrowed below the folded capability, a dispatch point answers `nk_missing_kernel_k`, never a crash or a slower kernel.
The scalar math and element conversions, like `nk_f32_sqrt_best` and `nk_f16_to_f32_best`, return values rather than statuses, so their rows keep every kernel.
The `xeon4_hopper`, `xeon6_blackwell`, `venice_mi450`, `grace_hopper` and `vera_rubin` presets build that way for one machine and its one GPU code, spelling every capability as 1 or 0 rather than trusting the macros.
A multiversioned `NUMKONG_CUDA_ARCH=all` compiles each GPU unit once, at the lowest code its capability needs: PTX for the CUDA baseline at `compute_75`, for Ampere at `compute_80` and for Ada at `compute_89`, and family SASS for `90a`, `100f`, `103f` and `120f`.
A named or `native` code compiles as SASS alone.
Units calling capability kernels link `numkong::cpu_capabilities_compiled`, the build-tree twin of `nk_capabilities_compiled_cpu()`: every CPU capability the toolchain compiles.
`numkong::header` carries no verdict, so a header-only consumer enables what its own flags name, and the runtime mask picks the compiled capabilities the CPU runs.
Each CPU capability's flags for a unit compiled whole for it are cached as `numkong_target_<capability>_flags`, and each GPU capability's architectures as `numkong_target_<capability>_architectures`.
Six words name what the build and the runtime know of a capability:

| Word       | Question                                                      | When        | Scope                         |
| :--------- | :------------------------------------------------------------ | :---------- | :---------------------------- |
| `probe`    | Can the toolchain build this capability?                      | Configure ¹ | The build                     |
| `target`   | Is this capability's unit in the build?                       | Compile ²   | The build                     |
| `implied`  | What do the floor's flags already guarantee?                  | Compile ³   | The build                     |
| `compiled` | Does the binary carry this capability's code for this device? | Runtime ⁴   | The build, or each GPU's code |
| `detected` | Does this device offer the capability?                        | Runtime ⁵   | The device                    |
| `enabled`  | What may dispatch pick?                                       | Runtime ⁶   | The device                    |

> ¹ As CMake compiles `probes/<capability>.c`.
> ² As `NUMKONG_TARGET_<CAPABILITY>`.
> ³ From predefined macros, and at runtime where no OS is asked.
> ⁴ As `nk_capabilities_compiled_cpu` or `_cuda(ordinal)` report.
> ⁵ As `nk_capabilities_detected_cpu` or `_cuda(ordinal)` report.
> ⁶ `detected` and `compiled` at once, less a refused AMX grant.

Each binding hands CMake its options its own way:

| Binding | Builds                                            | Passing another option                                          |
| :------ | :------------------------------------------------ | :-------------------------------------------------------------- |
| Python  | `NUMKONG_BUILD_PYTHON`, from `pyproject.toml`     | `pip install . -C cmake.define.NUMKONG_MARCH=native`            |
| Rust    | `numkong_static`, from `build.rs`                 | `cargo build --features cuda`, or `rocm` or `metal`             |
| Node    | `NUMKONG_BUILD_NODE`, from `package.json`         | `npm run build-native -- --CDNUMKONG_MARCH=native`              |
| Go      | `numkong_static`, built by hand for `cgo`         | `cmake -D NUMKONG_MARCH=native`, then `--target numkong_static` |
| Swift   | `NUMKONG_BUILD_SWIFT`, from the `swift` preset    | `cmake --preset swift -D NUMKONG_MARCH=native`                  |
| Mojo    | `numkong_shared`, from the root `pixi.toml`       | `pixi run configure -D NUMKONG_MARCH=native`                    |
| WASM    | the `wasm*_emscripten` and `wasm32_wasi*` presets | `cmake --preset wasm32_wasi -D NUMKONG_MARCH=v128relaxed`       |

A Python CUDA build that names its architecture in the environment, as `NUMKONG_CUDA_ARCH=all pip install .`, selects CMake 4.4 by itself.
Passed as a config setting instead, the architecture needs that floor named beside it: `pip install . -C cmake.define.NUMKONG_CUDA_ARCH=all -C 'cmake.version=>=4.4'`.

Rust links an archive CMake already built when `NUMKONG_LIBRARY_DIR` names its directory, and Go always does.
On WebAssembly, `build.rs` hands CMake the toolchain the Rust target needs and the SIMD capability its target features declare, as [rust/README.md](rust/README.md#webassembly) lists.
`numkong_static` needs nothing beyond the C library, so its consumers add only what their own sources need: `libm` for Python's, and OpenMP where `src/parallel.c` joins the Python extension or the Node addon.
A GPU build adds the runtime it compiled against, `cudart` or `amdhip64`, which the CMake targets carry and `build.rs` names.

[Test Suites](#test-suites) explains how the suites run, what they check and the variables they read.

### Target Baseline Policy

`CMakeLists.txt`, which every binding builds through, pins the TU-level baseline to each architecture's ABI floor so distributable artifacts run on any CPU matching the ABI, not just the build host.
SIMD kernels live inside `#pragma GCC target(...)` regions and run only when the capability mask holds their capability — see the README's [Dispatch Points & Capability Masks](README.md#dispatch-points--capability-masks) section.

| Target arch   | GCC/Clang baseline   | MSVC baseline   | Notes                                                       |
| :------------ | :------------------- | :-------------- | :---------------------------------------------------------- |
| `x86_64`      | `-march=x86-64`      | `/arch:SSE2`    | System V psABI / Microsoft x64 ABI floor; SSE2 is mandatory |
| `aarch64`     | `-march=armv8-a`     | `/arch:armv8.0` | ARMv8-A ABI floor; NEON is mandatory                        |
| `riscv64`     | `-march=rv64gc`      | …               | V extension is runtime-probed and dispatched                |
| `powerpc64le` | `-mcpu=power8`       | …               | ELFv2 ABI floor; POWER9 VSX and POWER10 MMA are dispatched  |
| `loongarch64` | `-march=loongarch64` | …               | LASX is runtime-probed and dispatched                       |

GCC/Clang builds also pass `-fno-tree-vectorize -fno-tree-slp-vectorize` so the auto-vectorizer cannot promote serial fallbacks to baseline SIMD (NEON, SSE2, VSX, …).
That keeps the capability dispatch design intact: "serial" kernels stay actually serial, and the per-pragma SIMD kernels — which use explicit intrinsics, not vectorized scalar code — are the sole source of SIMD emission.
MSVC has no per-function target pragma and no command-line vectorizer toggle, so the explicit `/arch:` flags above match defaults and document intent only; NumKong's MSVC strategy is compile-time gating via `_MSC_VER` version checks (see `c/numkong/types.h`).
LASX, POWER9 and POWER10 scope per function only under GCC 15 or newer, whose target pragma defines `__loongarch_asx` and `__POWER9_VECTOR__` inside the region, so `types.h` opens `lasxintrin.h` and `altivec.h` there.
Clang's headers stay closed without `-mlasx`, `-mcpu=power9` or `-mcpu=power10`, so a Clang build leaves these capabilities off, and the cross toolchains drive GCC 15.

For host-tuned local builds, set `NUMKONG_MARCH=native`, either as the CMake option `-DNUMKONG_MARCH=native` or as an environment variable.
`pip install` reads the variable on every build, while `cargo build` and `npm run build-native` read it when they first configure their build directory.
The resulting artifact bakes host-specific instructions into scaffolding code and is __not__ portable.

### Compiler Requirements

| ISA Family                        | GCC | Clang | AppleClang |  MSVC |
| :-------------------------------- | --: | ----: | :--------- | ----: |
| Base — serial, NEON, AVX2         | 15+ |   22+ | Xcode 26+  | 2026+ |
| Float16 — NEONHalf, Sapphire FP16 | 15+ |   22+ | Xcode 26+  | 2026+ |
| AVX-512 — Skylake, Ice Lake       | 15+ |   22+ | …          | 2026+ |
| AVX-512BF16 — Genoa               | 15+ |   22+ | …          | 2026+ |
| Intel AMX — Sapphire, Granite     | 15+ |   22+ | …          | 2026+ |
| Arm SME                           | 15+ |   22+ | Xcode 26+  |     … |
| RISC-V Vector — RVV 1.0           | 16+ |   22+ | …          |     … |
| RVV + Zvfh/Zvfbfwma/Zvbb          | 16+ |   22+ | …          |     … |
| LoongArch LASX                    | 15+ |     … | …          |     … |
| POWER9 VSX                        | 15+ |     … | …          |     … |
| POWER10 MMA                       | 15+ |     … | …          |     … |

NumKong builds with GCC 15, Clang 22 with libstdc++ 15 or libc++ 22, Xcode 26 or VS 2026; CUDA code needs nvcc 13.5.
Building from source needs CMake 4.3, or 4.4 with CUDA, which `pip install cmake` provides where the system package is older.
On Ubuntu 26.04, whose CMake is 4.2, take the compilers from the default packages and CMake from pip:

```sh
sudo apt install gcc g++ ninja-build
pip install cmake
```

### Cross-Compilation

NumKong ships its toolchain files in `cmake/`, each named `toolchain-<name>.cmake`.
Tests and benchmarks run transparently under QEMU via `CMAKE_CROSSCOMPILING_EMULATOR`.
Targets with a `qemu-*` emulator additionally require `qemu-user`.

| Target            | Toolchain             | Emulator                      | Prerequisites                                |
| :---------------- | :-------------------- | :---------------------------- | :------------------------------------------- |
| ARM64 Linux LLVM  | `aarch64-llvm`        | `qemu-aarch64 -cpu max`       | Clang 22+, `gcc-aarch64-linux-gnu`           |
| ARM64 Linux GCC   | `aarch64-gnu`         | `qemu-aarch64 -cpu max`       | `gcc-aarch64-linux-gnu`                      |
| ARMv7 Linux GCC   | `armv7-gnu`           | …                             | `gcc-arm-linux-gnueabihf`                    |
| RISC-V 64 LLVM    | `riscv64-llvm`        | `qemu-riscv64 -cpu max`       | Clang 22+, `gcc-riscv64-linux-gnu`           |
| RISC-V 64 GCC     | `riscv64-gnu`         | `qemu-riscv64 -cpu max`       | GCC 16+, `gcc-riscv64-linux-gnu`             |
| ppc64le Linux     | `ppc64le-gnu`         | `qemu-ppc64le -cpu power10`   | `gcc-powerpc64le-linux-gnu`                  |
| LoongArch 64      | `loongarch64-gnu`     | `qemu-loongarch64 -cpu la464` | `gcc-loongarch64-linux-gnu`                  |
| Android ARM64     | the NDK's own         | …                             | `ANDROID_NDK_ROOT`                           |
| Android ARMv7     | the NDK's own         | …                             | `ANDROID_NDK_ROOT`                           |
| WASM32 Emscripten | `wasm32-emscripten`   | Node.js                       | Emscripten 3.1.27+, `v128` by default        |
| WASM64 Emscripten | `wasm64-emscripten`   | Node.js 24+                   | Emscripten 3.1.35+, `v128relaxed` by default |
| WASI              | `wasm32-wasi`         | Wasmtime / Wasmer             | WASI SDK 24+, `v128` by default              |
| WASI threads      | `wasm32-wasi-threads` | Wasmtime with threads         | WASI SDK 24+, `v128relaxed` by default       |

Each QEMU toolchain names its emulated core in `<ARCH>_QEMU_CPU`, the richest by default so the tests run every compiled capability.
A baseline leg passes the baseline core instead, which runs the library without any capability: `-D AARCH64_QEMU_CPU=cortex-a53`, `-D RISCV_QEMU_CPU=rv64`, `-D PPC_QEMU_CPU=power8`, or `-D LOONGARCH_QEMU_CPU=la464,lsx=off,lasx=off`.

A WebAssembly module carries one SIMD capability, `serial`, `v128` or `v128relaxed`, and `NUMKONG_MARCH` selects it for every toolchain and binding.
Each toolchain file sets its default, and `CMakeLists.txt` turns the choice into `-msimd128` and `-mrelaxed-simd` for every unit, whatever flags a binding passes.
Emscripten names each module after its capability, so both wasm32 modules can share the preset's build directory.

The Linux and Android recipes below build the tests too, and `ctest --test-dir <build>` runs them under the emulator the table names; [test/README.md](test/README.md#wasm) covers the WASM runtimes.
Set `NUMKONG_IN_QEMU=1` to shrink test shapes under emulation, and in Python the default `NUMKONG_SCALE` too.

__ARM64 Linux__

```sh
cmake -B build_arm64 -DCMAKE_TOOLCHAIN_FILE=cmake/toolchain-aarch64-llvm.cmake -DNUMKONG_BUILD_TEST=1
cmake --build build_arm64 --parallel
NUMKONG_IN_QEMU=1 ctest --test-dir build_arm64 # runs under qemu-aarch64 -cpu max
```

The ISA floor is `armv8-a`; individual kernels are gated by the compile probes in `probes/`.
Clang and GCC 16 build the SME kernels, and GCC links them through the weak `__arm_tpidr2_save` and `__arm_tpidr2_restore` stubs in `dots/sme.h`.
GCC 15 refuses SME without SVE2, so its builds probe SME off and ship without them.

__RISC-V 64 with GCC__

```sh
cmake -B build_riscv -DCMAKE_TOOLCHAIN_FILE=cmake/toolchain-riscv64-gnu.cmake -DNUMKONG_BUILD_TEST=1
cmake --build build_riscv --parallel
NUMKONG_IN_QEMU=1 ctest --test-dir build_riscv # runs under qemu-riscv64 -cpu max
```

The ISA floor is `rv64gc`, and the RVV capabilities dispatch at runtime.
Needs GCC 16 or newer: the RVV kernels gate on `#pragma GCC target("arch=+v")`, which GCC implements for RISC-V only from 16, and 14 and 15 ignore it and then fail on the intrinsics.
GCC 16 is not in Debian stable yet, so this currently needs it from `sid`.

__RISC-V 64 with LLVM__

```sh
export LLVM_ROOT=/path/to/llvm # optional
cmake -B build_riscv_llvm -DCMAKE_TOOLCHAIN_FILE=cmake/toolchain-riscv64-llvm.cmake -DNUMKONG_BUILD_TEST=1
cmake --build build_riscv_llvm --parallel
NUMKONG_IN_QEMU=1 ctest --test-dir build_riscv_llvm
```

Set `RISCV_SYSROOT` only for a self-contained toolchain; distribution cross packages need none.

__Android ARM64__

Android has no emulator in the table, so the tests run on a device:

```sh
cmake -B build_android -DCMAKE_TOOLCHAIN_FILE="$ANDROID_NDK_ROOT/build/cmake/android.toolchain.cmake" \
    -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-28 -DNUMKONG_BUILD_TEST=1
cmake --build build_android --parallel
adb push build_android/numkong_cpu_test /data/local/tmp/
adb shell /data/local/tmp/numkong_cpu_test
```

__WASM via Emscripten__

```sh
source ~/emsdk/emsdk_env.sh
cmake --preset wasm32_emscripten                                     # numkong-wasm32-v128
cmake --build --preset wasm32_emscripten
```

For the `v128relaxed` module beside it, and for wasm64 — Memory64:

```sh
cmake --preset wasm32_emscripten -D NUMKONG_MARCH=v128relaxed  # numkong-wasm32-v128relaxed
cmake --build --preset wasm32_emscripten
cmake --preset wasm32_emscripten -D NUMKONG_MARCH=serial       # numkong-wasm32-serial
cmake --build --preset wasm32_emscripten
cmake --preset wasm64_emscripten                               # numkong-wasm64-v128relaxed
cmake --build --preset wasm64_emscripten
```

__WASI__

```sh
export WASI_SDK_PATH=~/wasi-sdk                                      # the default, when unset
cmake --preset wasm32_wasi
cmake --build --preset wasm32_wasi
ctest --preset wasm32_wasi
```

For a module over an imported shared memory, which hosts with WASI threads run:

```sh
cmake --preset wasm32_wasi_threads
cmake --build --preset wasm32_wasi_threads
ctest --preset wasm32_wasi_threads
```

__iOS Simulator via Xcode__

```sh
xcodebuild test -scheme NumKong -destination 'platform=iOS Simulator,name=iPhone 16'
```

### macOS

With Apple Clang and Homebrew OpenBLAS:

```sh
brew install openblas
cmake -B build_release -D CMAKE_BUILD_TYPE=Release \
      -D NUMKONG_BUILD_TEST=1 \
      -D NUMKONG_BUILD_BENCH=1 \
      -D NUMKONG_COMPARE_TO_BLAS=1 \
      -D CMAKE_PREFIX_PATH="$(brew --prefix openblas)" \
      -D CMAKE_CXX_STANDARD_INCLUDE_DIRECTORIES="$(brew --prefix openblas)/include"
cmake --build build_release --config Release --parallel
```

With Homebrew Clang — recommended for full ISA support:

```sh
brew install llvm openblas
unset DEVELOPER_DIR
cmake -B build_release -D CMAKE_BUILD_TYPE=Release \
      -D NUMKONG_BUILD_TEST=1 \
      -D NUMKONG_BUILD_BENCH=1 \
      -D NUMKONG_COMPARE_TO_BLAS=1 \
      -D CMAKE_CXX_STANDARD_INCLUDE_DIRECTORIES="$(brew --prefix openblas)/include" \
      -D CMAKE_C_LINK_FLAGS="-L$(xcrun --sdk macosx --show-sdk-path)/usr/lib" \
      -D CMAKE_EXE_LINKER_FLAGS="-L$(xcrun --sdk macosx --show-sdk-path)/usr/lib" \
      -D CMAKE_C_COMPILER="$(brew --prefix llvm)/bin/clang" \
      -D CMAKE_CXX_COMPILER="$(brew --prefix llvm)/bin/clang++" \
      -D CMAKE_OSX_SYSROOT="$(xcrun --sdk macosx --show-sdk-path)" \
      -D CMAKE_OSX_DEPLOYMENT_TARGET=$(sw_vers -productVersion)
cmake --build build_release --config Release --parallel
```

### BLAS Threading

When benchmarking with BLAS cross-validation, disable multi-threading in BLAS libraries to avoid interference — see [bench/README.md](bench/README.md#environment-variables) for the `*_NUM_THREADS` variables.

### Debugger Breakpoints

Useful breakpoints for debugging:

- `__asan::ReportGenericError` — illegal memory accesses.
- `__GI_exit` — exit points at end of any executable.
- `__builtin_unreachable` — unexpected code paths.
- `abort` — failed `nk_assert_` invariant checks in `NUMKONG_DEBUG` builds.

See [test/README.md](test/README.md) for test framework details and [bench/README.md](bench/README.md) for benchmark configuration.

### C and C++ Formatting

Once done editing the code, please run analyzers and formatters:

```bash
git ls-files '*.h' '*.c' '*.hpp' '*.cpp' | xargs clang-format -i # Use Clang Format 22 or newer
```

## Test Suites

### Principles

Tests call the public surface: the C ABI and its dispatch points first, and the C++ wrappers for what C cannot reach; the Python module and the Rust crate are tested through what they export.
The few private includes are listed under [Private Surface Waivers](#private-surface-waivers), each with what the public surface lacks.
A kernel is never its own oracle, and inputs are never drawn through the kernels under test; each result is held to a serial reference in a wider type, as [test/README.md](test/README.md#reference-baselines) explains.
Tests never read a library's internal layouts, and each family's oracle is the `<verb>_reference` beside it, never a serial kernel or a helper named `_oracle`, `_naive` or `_golden`.
Oracles never compile out: tests hold no `assert`, and every test unit opens with `#undef NDEBUG // ! A test's oracle must stay live in every build`.
Benchmarks never include `test/`, each tree keeps its own harness, and neither uses a test or benchmark framework.
One binary carries every vendor's shard, and the device is chosen at runtime, as [Devices](#devices) explains.
The harness owns stdout, while test bodies write their diagnostics to stderr.
Settings are read once, and a value that does not parse prints one line naming it and exits with 1.
Skips are honest: a filter that selects no case fails the run, a case that cannot run says why, and a test missing a dependency names it.

The C++ harness holds one mutable global, `test_run`, the run in progress: its settings, the case under way, the count of failed checks with the last one's file and line, and the passed, failed and skipped cases.
Checks fire on worker threads, inside helpers and in device wrappers as well as in a case's own body, so `run_test_case` diffs the failed-check count around each case rather than threading a tally through every call.
A debugger reads it from a core dump as `p test_run`, and the crash handlers print the case in progress before the backtrace.

### Running

Configure, build and test the `debug` preset, which compiles with Clang and AddressSanitizer:

```sh
cmake --preset debug                    # Clang with AddressSanitizer
cmake --build --preset debug
ctest --preset debug
```

The `cuda`, `rocm` and `metal` presets add one vendor's shard each, and `cmake --workflow --preset <name>` runs them.
No preset packages NVIDIA and AMD together, but a build setting both `NUMKONG_CUDA_ARCH` and `NUMKONG_ROCM_ARCH` links both shards into one `numkong_cpu_test`.
[test/README.md](test/README.md) covers the WASM and cross-compiled builds, and the JavaScript and Swift suites.

A run prints the library and the machine, then its settings, one verdict line per case with its statistics row beneath, and a summary:

```text
NumKong 8.0.0
- Compiled for: serial,haswell,skylake,icelake,genoa,sapphire
- This machine: serial,haswell,skylake,icelake
- Seed: 42, scale: 1
- Filter: none
- nk_dots_packed_f64_haswell ... ok (0.12 s)
- nk_dots_packed_f64_sapphire ... skipped: needs nk_cap_sapphire_k
3120 passed, 0 failed, 412 skipped, seed 42
```

A failed check prints where it failed, with its detail beneath, and the case goes on, so one run lists every mismatch it reaches.
A case whose statistics exceed its family's bound, or that saw a failed check, prints its verdict and a `rerun:` line on stderr, naming the binary, the seed, and a filter that selects only that case:

```text
  check failed at /path/to/NumKong/test/cross.hpp:212
    expected 0 within 1e-05, got 0.25
- nk_dots_packed_f64_haswell ... FAILED: 1 failed check(s)
  rerun: build_debug/numkong_cpu_test --seed 42 --filter '^nk_dots_packed_f64_haswell$'
```

The run exits with 1 when a case failed, a check failed outside any case, or the filter selected nothing, and with 3 when `NUMKONG_NO_SKIPS=1` refused a skip.
`NUMKONG_ASSERT=0` keeps the report-only mode: the statistics still print, but record no failed check.
`NUMKONG_TRAP_ON_FAILURE=1` raises `SIGTRAP` at the first failed check instead, which stops a debugger there, or dumps a core without one:

```sh
NUMKONG_TRAP_ON_FAILURE=1 NUMKONG_FILTER='^nk_dots_packed_f64_haswell$' gdb -ex run --args build_debug/numkong_cpu_test
```

A crash stops the run with `*** SIGSEGV in case '<label>' - backtrace follows ***` and a backtrace where the C library has one.

The Python suite runs as the CI runs it, after installing the `test` group, and `test-oracles` for the reference libraries; a test whose dependency is missing skips and names it:

```sh
pip install -e . --group test --group test-oracles
python -X faulthandler -m pytest -x
```

The header pytest prints names the module it imported, `NumKong <version> from <path>`, then the same `- Seed: 42, scale: 1` line as the C++ runner, then every other setting the run uses.
The Rust tests run as `cargo test`, with the default features, `--features std` and `--features parallel`, as the [Rust](#rust) section shows.

### Environment

Each setting is an environment variable, and in the C++ runner a `--name` flag of the same name overrides it, as `--scale 0.1` or `--filter='^dot\.'`:

| Variable                      | Flag                    | Default     | Meaning                                                                         |
| :---------------------------- | :---------------------- | :---------- | :------------------------------------------------------------------------------ |
| `NUMKONG_SEED`                | `--seed`                | `42`        | Any unsigned 64-bit seed, or `random` to draw one, which a run prints           |
| `NUMKONG_SCALE`               | `--scale`               | `1`         | Multiplier for the work of every randomized case ¹                              |
| `NUMKONG_FILTER`              | `--filter`              | unset       | C++ only: regex searched in case labels and benchmark rows                      |
| `NUMKONG_DEVICES`             | `--devices`             | auto        | C++ only: comma-separated `backend:ordinal` devices, like `cuda:0,rocm:1`       |
| `NUMKONG_TRAP_ON_FAILURE`     | `--trap-on-failure`     | `0`         | C++ only: raises `SIGTRAP` at the first failed check ²                          |
| `NUMKONG_NO_SKIPS`            | `--no-skips`            | `0`         | C++ only: exits with 3 when any case skipped ³                                  |
| `NUMKONG_TIME_LIMIT`          | `--time-limit`          | `1s`        | C++ only: randomized trials per case, like `200ms`, `1s` or `2m`                |
| `NUMKONG_ASSERT`              | `--assert`              | `1`         | C++ only: `0` reports a case's statistics without failing it                    |
| `NUMKONG_DIMS`                | `--dims`                | `1536`      | Vector dimensions for dot and spatial tests ⁴                                   |
| `NUMKONG_CURVED_DIMS`         | `--curved-dims`         | `64`        | Vector dimensions for curved tests ⁵                                            |
| `NUMKONG_SPARSE_DIMS`         | `--sparse-dims`         | `256`       | Universe size for sparse tests                                                  |
| `NUMKONG_SHAPE_POINTS`        | `--shape-points`        | `32`        | Points per cloud for shape tests                                                |
| `NUMKONG_DIMS_HEIGHT`         | `--dims-height`         | `1024`      | GEMM M dimensions ⁶                                                             |
| `NUMKONG_DIMS_WIDTH`          | `--dims-width`          | `128`       | GEMM N dimensions ⁶                                                             |
| `NUMKONG_DIMS_DEPTH`          | `--dims-depth`          | `1536`      | GEMM K dimensions ⁶                                                             |
| `NUMKONG_MAX_COORD_ANGLE`     | `--max-coord-angle`     | `180`       | Maximum angle in degrees between geospatial points                              |
| `NUMKONG_IN_QEMU`             | `--in-qemu`             | `0`         | Shrinks shapes for emulation, and Python's default scale to `0.3`               |
| `NUMKONG_SCALE_THRESHOLD`     | `--scale-threshold`     | `0.02`      | C++ only: max error over the largest reference, for attention                   |
| `NUMKONG_RANDOM_DISTRIBUTION` | `--random-distribution` | `lognormal` | C++ only: `uniform`, `lognormal` or `cauchy`                                    |
| `NUMKONG_EXPECT_SIMD`         | -                       | `1`         | Python only: `0` skips the check that a SIMD machine's baseline was compiled in |

> ¹ Python repeats each case `round(10·scale)` times.
> ² To stop there under a debugger.
> ³ For runners that must cover everything.
> ⁴ C++ runs the first, and Python 19 sizes by default.
> ⁵ Python samples 5 of `NUMKONG_DIMS` by default.
> ⁶ Python samples 6 of `NUMKONG_DIMS` by default.

A switch is off when unset, empty or `0`, and on otherwise.
The dimension and GEMM variables take one count or a comma-separated list, like `64,128,256`.
Python reads only the variables, beside `pytest -k` and pytest's own options, and Rust reads only `NUMKONG_SEED`, filtering through `cargo test <name>`.

`NUMKONG_SEED` keys every case's own stream by the case's name, as `stream_key(seed, name, index)`, identical in C++, Python and Rust.
A case's inputs therefore never depend on which cases ran before it, so `NUMKONG_SEED` together with `NUMKONG_FILTER` is a faithful reproduction recipe.

```sh
NUMKONG_SEED=random build_debug/numkong_cpu_test                                   # A fresh seed, which the run prints
NUMKONG_FILTER='^nk_dots_packed_' build_debug/numkong_cpu_test                     # One family across every capability
NUMKONG_FILTER='_haswell$' NUMKONG_TIME_LIMIT=5s build_debug/numkong_cpu_test      # One capability, longer per case
NUMKONG_SCALE=0.1 python -X faulthandler -m pytest -x -k dot                       # pytest selects through -k
```

### Writing a Test

A C++ case is a `void` function, or one returning `case_result_t` when it may skip, that `main` runs as `run_test_case("<label>", function, arguments...)`.
It takes no settings or context, as the run is `test_run`, and it skips only by returning `case_result_t::skipped(reason)`, with a reason like `needs nk_cap_haswell_k` or `no GPU device`.
A kernel row is a case of its own, so a cross-check starts with `if (!capable(capability)) return case_result_t::skipped("needs nk_cap_haswell_k");` and is registered as `run_kernel_case("nk_dots_packed_f64_haswell", test_dots_packed<f64_t>, haswell, nk_dots_packed_f64_haswell)`.
A label spells the code under test exactly: the C symbol of the kernel, or the test function's own name, or call notation such as `test_cast<bf16_t, f32_t>(nk_cast_serial)` when one function runs over several choices.
So `NUMKONG_FILTER='_haswell$'` runs one capability and `NUMKONG_FILTER='^nk_dots_packed_'` one family across all of them.

`stats.accumulate(actual, reference)` records a result against its reference, and the family's bound judges the statistics once the case's trials end.
`stats.accumulate_bounded(actual, reference, bound)` records a float within `bound` plus the rounding into its type, as no float kernel but a cast promises its bits.
3 classes of values stay outside every bound.
A NaN reference demands a NaN, and an infinite one the infinity of its sign.
A zero reference takes either zero, and `stats.expect_signed_zero(actual, reference, "property")` checks the sign of a zero only where a contract defines it, like RMSNorm's zero row or SiLU at −∞.
Python's `assert_allclose` and Rust's `assert_close` keep the same 3 classes.
`stats.expect_true(held, "property")` records a boolean property the statistics report by name, and the first one a case fails also counts as a failed check at its line.
Outside the statistics, a case checks with the functions of `test/harness.hpp`, each of which counts a failed check at the caller's line, lets the case go on, and returns whether it held:

- `expect_true(held)`, for any condition;
- `expect_equal(actual, wanted)`, which prints both operands when they differ;
- `expect_near(actual, wanted, tolerance)`, holding when `|actual - wanted| <= tolerance * max(1, |actual|, |wanted|)`;
- `expect_device_success(status)`, in CUDA units from `test/backend_cuda.hpp`, which prints the vendor's error string.

A message trails the operands as a format string and its arguments, `expect_true(held, "row {} of {}", row, rows)`, never folded into the condition as `held && "text"`.
Where the step after a failed check would be unsafe, the case stops on the check's answer, as in `if (!expect_device_success(cudaMalloc(...))) return {};`.
A case draws its inputs from `split_mix_generator_t generator {case_stream_key()}`, keyed by the run's seed and the case's label, so the capabilities and backends of one family share inputs, and never from a literal seed.

A Python test is `test_<subject>_<behaviour>`, read as a sentence, with a one-line docstring saying what holds.
It draws from the `seed`, `rng` or `np_rng` fixture, never from a literal seed.
The seed is `stream_key(NUMKONG_SEED, name, step)`, where `name` is the test function and its parameters other than the `BACKEND_AXES`, here `capabilities`, and `step` is the pytest-repeat step, so every CPU capability sees the same inputs while other parameters and repeats draw apart.
A kernel test takes the `capabilities` fixture, which runs it once per capability this build compiled and this CPU executes, each with a serial fallback, and records its errors and timings through the `stats` fixture, whose per-module report prints after the run.
A randomized test repeats `SETTINGS.repetitions` times, or `SETTINGS.reduced_repetitions` for the costlier matrix and shape sweeps, both derived from `NUMKONG_SCALE`.
Axis names follow one vocabulary: `dtype` for the input scalar type, `ndim` for a vector's length, `count` for the rows of a batch, `rows`, `columns` and `depth` for a matrix shape, and `capabilities` for the kernel backend.
Parametrize names are tuples, and the decorators run top-down as marks, then the backend axis, `dtype`, `ndim` or the shape, `count`, and the rest.
`MAX_CASES_PER_TEST` in `test/base.py` caps how many cases one test function expands to, its backend axes aside, and raising it is a decision for review.
Results are compared through `assert_allclose` of `test/base.py`, which defaults its tolerances by the dtype of the result.
A test that needs an optional dependency says so where it is decided, as `@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")` or `pytest.importorskip("torch", reason="PyTorch is not installed")`, and a build or device it needs, through a mark of `test/base.py`: `requires_free_threading`, `requires_metal` or `requires_numpy_dtype_registration`.
Anything only a run can find out, like a CUDA device that CuPy can use, skips inside a fixture.

A Rust test is named as a behaviour sentence without a `test_` prefix, like `capability_names_match_the_c_table`, and calls the crate's `pub` API.
The pinned region of `rust/testing.rs` gives it `skipped(reason)`, which a test that cannot run here returns, `case_stream_key(index)` for its seeds, `ScratchDirectory` and `block_on`, and below that region the helpers several modules' tests share, like the `TestableType` tolerances, `assert_close` and `check_binary`.
`test/base.py`, `test/conftest.py` and `rust/testing.rs` each hold a pinned `Shared` region, which the pre-commit hook keeps identical to its canonical copy, so edit around it.

### Benchmarks

`bench/harness.hpp` carries the same pinned settings readers as `test/harness.hpp`, so its variables parse, refuse and take `--name` flags the same way, under the `NUMWARS_` prefix that [NumWars](https://github.com/ashvardanian/NumWars) shares.
Those names, and the `NUMKONG_*` names the benchmarks also read, stay as they are; [bench/README.md](bench/README.md#environment-variables) lists them.
A benchmark row is named after the kernel it times, which is what `NUMWARS_FILTER` matches, and a run prints the same machine header and `- Name: value` settings echo as the tests.

### Devices

CMake compiles each vendor's units, `*_cuda.cu`, `*_rocm.hip` and `*_metal.cpp`, into an object library of their own and links them all into the one test binary; a vendor left out compiles its units as plain C++ that define empty entry points.
Test bodies are templates over the backend, `host_backend_t` in `test/harness.hpp` or a `device_backend` in `test/backend_device.hpp`, with the device scenarios in `test/cross_device.hpp`, and the vendor files only bind them.
A unit's vendor switches, `NUMKONG_ARCH_CUDA_`, `NUMKONG_ARCH_ROCM_` and `NUMKONG_ARCH_METAL_`, never exclude each other: each vendor gets its own `#if` block, never an `#elif` to another vendor's switch or a switch negated beside another's.
Compiler predefines, like `__CUDA_ARCH__` or `__HIP_DEVICE_COMPILE__`, describe one compilation and are exempt.
Only `c/numkong/types.h` tests `__CUDACC__`, `__HIPCC__`, `__HIP__` or `__HIP_DEVICE_COMPILE__`; every other file reads the switches it derives.
A `simt.cuh` compiles with no vendor header in sight, so it includes no `cuda.cuh` or `rocm.cuh`, and shared code needing a vendor's rounding or barrier is a generator over `vendor` that each vendor's header expands.
A unit compiled once per vendor, like `test/shapes_cuda.cu`, which ROCm compiles through an include CMake generates, gives whatever depends on the vendor internal linkage or a vendor name, so the linked shards never define one entity twice.
`NUMKONG_DEVICES` lists `backend:ordinal` pairs, each ordinal counted within its backend, and selects exactly those, refusing an unavailable backend or ordinal; unset, the runner takes device 0 of each compiled backend that has one, and a case for a backend without a device skips with `no GPU device`.

### Private Surface Waivers

These tests reach past the public surface:

- `test/shapes_metal.cpp` includes `numkong/shapes/metal.h` for `nk_wassersteinprocrustes_simdgroup_scratch_bytes_f16_metal_` and the transport scratch helpers, which the C ABI does not export.
- `rust/cast.rs` calls `nk_cast_best` through FFI in `check_byte_match_c`, to hold the block-scaled casts' bytes against the C kernel fed a hand-built descriptor, which no public call exposes.
- `rust/capabilities.rs` calls the crate-private `nk_status_t::check` in `statuses_read_their_c_codes`, as the C status codes reach the public API only through the errors they become.

## Python

Python bindings are implemented using pure CPython, so you wouldn't need to install SWIG, PyBind11, or any other third-party library.
Still, you need a virtual environment.
If you already have one:

```sh
pip install -e . --group test                       # build locally from source, with the test dependencies
pip install --group test-oracles                    # optional reference libraries
python -X faulthandler -m pytest -x                 # to run tests

# to check supported SIMD instructions:
python -c "import numkong; print(repr(numkong.capabilities_enabled_cpu))"
```

Alternatively, use `uv` to create the virtual environment.

```sh
uv venv --python 3.13t          # or your preferred version
source .venv/bin/activate       # activate the environment
uv pip install -e .             # build locally from source

# to run GIL-related tests in a free-threaded environment:
uv pip install --group test --group test-oracles
PYTHON_GIL=0 python -m pytest -x -k gil
```

Here, `-x` will stop on the first failure.
Warnings are errors, as `pyproject.toml` configures, and the header prints every `NUMKONG_*` setting the run uses.

When building on macOS, same as with C/C++, use non-Apple Clang version:

```sh
brew install llvm
CC=$(brew --prefix llvm)/bin/clang CXX=$(brew --prefix llvm)/bin/clang++ pip install -e .
```

Wheels pin a portable per-arch baseline by default — see [Target Baseline Policy](#target-baseline-policy).
For host-tuned local installs, set `NUMKONG_MARCH=native pip install -e .` (the resulting build is not redistributable).

Before merging your changes you may want to test your changes against the entire matrix of Python versions NumKong supports.
For that you need the `cibuildwheel`, which is tricky to use on macOS and Windows, as it would target just the local environment.
Still, if you have Docker running on any desktop OS, you can use it to build and test the Python bindings for all Python versions for Linux:

```sh
pip install cibuildwheel
cibuildwheel
cibuildwheel --platform linux                   # works on any OS and builds all Linux backends
cibuildwheel --platform linux --archs x86_64    # 64-bit x86, the most common on desktop and servers
cibuildwheel --platform linux --archs aarch64   # 64-bit Arm for mobile devices, Apple M-series, and AWS Graviton
cibuildwheel --platform linux --archs i686      # 32-bit Linux
cibuildwheel --platform macos                   # works only on macOS
cibuildwheel --platform windows                 # works only on Windows
```

You may need root privileges for multi-architecture builds:

```sh
sudo $(which cibuildwheel) --platform linux
```

On Windows and macOS, to avoid frequent path resolution issues, you may want to use:

```sh
python -m cibuildwheel --platform windows
```

### Python Linting & Formatting

Once done editing the code, please run analyzers and formatters:

```bash
ruff check .   # lint (docstrings, imports, bugbears — see pyproject [tool.ruff])
ruff format .  # format (replaces Black; same 120-column width)
```

Configuring the CMake build (`cmake -B build ...`) arms the repo's Git hooks (`core.hooksPath` → `.githooks`), which re-run these formatters plus `clang-format` / `cmake-format` on staged changes and enforce the `<Verb>: <Summary>` commit message.
Bypass knowingly with `git commit --no-verify`.

## Rust

Test the crate from the repository root, and tune a build to the host only for local runs:

```sh
cargo test -p numkong
cargo test -p numkong -- --nocapture         # to see the output
NUMKONG_MARCH=native cargo build --release   # for host-tuned local builds
```

The crate pins a portable per-arch baseline by default — see [Target Baseline Policy](#target-baseline-policy).

To automatically detect the Minimum Supported Rust Version — MSRV:

```sh
cargo +stable install cargo-msrv
cargo msrv find --ignore-lockfile
```

Please avoid the temptation of using macros in this Rust code.

## JavaScript

See [javascript/README.md](javascript/README.md) for JavaScript/TypeScript development, WASM support, and API documentation.

Quick reference:

```sh
npm run build-js        # Build TypeScript
npm test                # Run tests
npm run bench           # Run benchmarks
```

`npm run prebuild` builds the addon through `cmake-js` and stages it under `prebuilds/`.
On Linux the addon links OpenMP, so staging copies the runtime beside it and `patchelf` points its run path at `$ORIGIN`, as no base system carries one.

## Swift

SwiftPM links the static library CMake builds, in an [SE-0482](https://github.com/swiftlang/swift-evolution/blob/main/proposals/0482-swiftpm-static-library-binary-target-non-apple-platforms.md) artifact bundle.
A checkout builds its own and points `NUMKONG_SWIFT_ARTIFACT` at it, relative to the package root, while every other consumer downloads the release's:

```sh
cmake --preset swift && cmake --build --preset swift
export NUMKONG_SWIFT_ARTIFACT=build_swift/NumKongC.artifactbundle
swift build && swift test -v
```

A package depending on this one by path, as USearch does, reads the same variable.
The manifest reads it from the environment of whatever evaluates it, `swift`, `xcodebuild` or Xcode, so an Xcode started from the Dock does not see a shell's `export`.
Each build adds its target to the artifact in `NUMKONG_SWIFT_DIRECTORY`, which defaults to the build directory, so a simulator slice joins the macOS one:

```sh
cmake --preset swift -B build_swift_iossim -D NUMKONG_SWIFT_DIRECTORY=$PWD/build_swift \
    -D CMAKE_SYSTEM_NAME=iOS -D CMAKE_OSX_SYSROOT=iphonesimulator -D CMAKE_OSX_ARCHITECTURES=arm64 \
    -D CMAKE_OSX_DEPLOYMENT_TARGET=26.0 -D NUMKONG_TARGET_SME=0 -D NUMKONG_TARGET_SMEF64=0 \
    -D NUMKONG_TARGET_SMEBI32=0 -D NUMKONG_SWIFT_TRIPLES=arm64-apple-ios-simulator
cmake --build build_swift_iossim
```

The simulators lack the `__sme_memset` routine streaming SME code calls, hence the SME verdicts turned off.
`.github/workflows/build-swift.yml` builds every triple the release ships, and `.github/scripts/mint-release.sh` writes the checksum into `Package.swift` before tagging.
On Linux, `swift package experimental-audit-binary-artifact build_swift/NumKongC.artifactbundle` checks that the archive needs nothing beyond the C library.

`Package.swift` declares `swift-tools-version:6.4`, so the package needs Swift 6.4 or newer.
Running Swift on Linux requires a couple of extra steps, as the Swift compiler is not available in the default repositories.
Please get the most recent Swift tarball from the [official website](https://www.swift.org/install/).
At the time of writing, for 64-bit Arm CPU running Ubuntu 24.04, the following commands would work:

```bash
wget https://download.swift.org/swift-6.4.0-release/ubuntu2404-aarch64/swift-6.4.0-RELEASE/swift-6.4.0-RELEASE-ubuntu24.04-aarch64.tar.gz
tar xzf swift-6.4.0-RELEASE-ubuntu24.04-aarch64.tar.gz
sudo mv swift-6.4.0-RELEASE-ubuntu24.04-aarch64 /usr/share/swift
echo "export PATH=/usr/share/swift/usr/bin:$PATH" >> ~/.bashrc
source ~/.bashrc
```

You can check the available images on [`swift.org/download` page](https://www.swift.org/download/#releases).
For x86 CPUs, the following commands would work:

```bash
wget https://download.swift.org/swift-6.4.0-release/ubuntu2404/swift-6.4.0-RELEASE/swift-6.4.0-RELEASE-ubuntu24.04.tar.gz
tar xzf swift-6.4.0-RELEASE-ubuntu24.04.tar.gz
sudo mv swift-6.4.0-RELEASE-ubuntu24.04 /usr/share/swift
echo "export PATH=/usr/share/swift/usr/bin:$PATH" >> ~/.bashrc
source ~/.bashrc
```

Alternatively, on Linux, the official Swift Docker image can be used for builds and tests:

```bash
sudo docker run --rm -v "$PWD:/workspace" -w /workspace swift:6.4 /bin/bash -cl "
    apt-get update && apt-get install -y cmake &&
    cmake --preset swift -B build_swift_linux -D CMAKE_C_COMPILER=clang -D CMAKE_CXX_COMPILER=clang++ &&
    cmake --build build_swift_linux &&
    NUMKONG_SWIFT_ARTIFACT=build_swift_linux/NumKongC.artifactbundle swift test -c release"
```

## Go

Test the module and run its benchmarks from the repository root:

```sh
go test ./golang/                                  # To test
go test -run=^$ -bench=. -benchmem ./bench/golang/ # To benchmark
```

## Mojo

The binding under `mojo/` opens the shared library with `dlopen` rather than linking it, so a consumer needs no linker flags of its own.
Pixi brings the compiler, builds the library with the `release_shared` preset in `build_pixi/`, and installs it into the environment:

```sh
pixi run configure -D NUMKONG_MARCH=native   # Optional, like any other CMake option
pixi run test                                # To build the library and test
pixi run mojo format -l 120 mojo             # To format
```

Mojo has no test discovery, so `main` of `mojo/test.mojo` registers every test by hand, and one that is missing there never runs.
The GPU tests print why they were skipped when no CUDA device answers.

## Commits

`.githooks/commit-msg` checks every message:

- The title reads `<Verb>: <Summary>`, where the verb is one of `Add`, `Break`, `Chore`, `Docs`, `Fix`, `Improve` or `Make`.
- The summary opens with a capital letter, unless it opens with a code identifier, which keeps its own case.
- The title runs to at most 80 characters, and a body line to at most 100 columns, unless it holds a URL or is indented code.
- The message carries no AI-assistant attribution, since authorship is the human who committed.

Git's merge, `fixup!` and `squash!` titles are exempt from the title rules.
A `Release: vX.Y.Z` title is exempt too, but its commit must stamp every version site, and no other commit may change `VERSION`.
`.githooks/pre-commit` formats and judges the staged lines, and `.githooks/selftest` runs both hooks against their fixtures.
On a pull request, `.github/scripts/check-commits.sh` replays `commit-msg` over every commit and runs `pre-commit` over the whole range.

## Releases

`.github/scripts/mint-release.sh X.Y.Z` cuts a release from a clean checkout of the branch it ships.
It builds the Swift binaries for that version, stamps every version site and the binaries' checksums, and commits `Release: vX.Y.Z`.
`.github/scripts/check-release.sh` then checks that commit, even in a clone where `core.hooksPath` is unset, before the script tags it and pushes both.
Then it publishes the GitHub release with the binaries attached, marking `X.Y.Z-rc.N` candidates as prereleases.
Publishing starts every `release-<binding>.yml` at once, and each runs `check-release.sh` before it builds anything, so each registry trusts only its own binding's file.

## Continuous Integration

CI rows run inside the FatWheels images, pinned by digest, which carry every toolchain: see FatWheels' Scope for the vocabulary.
A row chooses its compiler once, through the image default or `CC` and `CXX`, and never installs a compiler, edits `PATH` or `LD_LIBRARY_PATH` for one, or repeats it as `-D CMAKE_*_COMPILER`.
CMake stops below GCC 15, Clang 22 or Visual Studio 2026, so no build file names a compiler version.
A toolchain file states one target for any project: target facts, inputs through standard names such as `CC`, `CXX`, `CMAKE_SYSROOT` and one SDK root variable, limits and a runner.
Presets set this project's options and cache knobs, never raw compiler or linker flags, and `cmake/numkong_flags.cmake` turns those options into target flags.
It also defines the `Check` build type that the `check` preset names, and keeps build paths out of every Release build.
The hooks refuse a compiler version in a build file, raw flags in a preset, and a toolchain file that lacks its usage block or names a `NUMKONG_` option.
This project's own dependencies, such as the bindings' packages, install in its CI or vendor in its build, never in an image.

## Adding a New Kernel Family

To add a new operation family, for example `foo`:

1. __C header__: create `c/numkong/foo.h`.
   It declares, with `NUMKONG_API`, the dispatch points like `nk_foo_f32_best`, every capability's kernel under its `NUMKONG_TARGET_*` guard, and the finder `nk_foo_find_kernel`.
   It ends with the header-only tail: the capability headers, then a stub per dispatch point and for the finder, each returning `nk_missing_library_k`.
   It tests no vendor switch: `c/numkong/capabilities.h` and `c/numkong/memory.h` declare every vendor's runtime services unconditionally.
2. __Kernels per capability__: add `include/numkong/foo/serial.h`, `foo/neon.h`, `foo/haswell.h`, etc.
   Each opens the guards of its capability's shape, listed under [Macro Naming](#macro-naming).
   A kernel never calls another public kernel: logic two kernels share lives in a helper named for what it computes.
   A kernel takes typed arguments, from a per-dtype macro in `serial.h` or a body per capability, never a runtime `nk_dtype_t`.
   Each dtype on each capability has its own body, calling typed helpers directly: never a function pointer, whether a parameter, a typedef or a struct field.
   Compilers inline a pointer argument but not one stored in a struct whose address escapes, which then costs an indirect call per element.
   The public punned kernel types and the `_best` capability lists are the only function pointers.
   Kernels for types narrower than F32, and every helper and struct they reach, compute in F32 or exact integers, never F64.
   Block-scaled kernels rebase into F32 and fall back to the exact F32 path.
   Block-scaled kernels meet `nk_accumulation_error_bound` over Σ|aᵢ · bᵢ|, the element products after their scales.
   A reduction accumulates one tier above the narrowest type it reads or writes, F32 for anything narrower than F32 and F64 for F32, and compensates only when input and output are both F64.
   Its element-wise steps run at their input's working precision, and family headers state the reduction type in a `nk_<family>_*_dtype` helper.
   SME kernels finish in predicated streaming SVE, never NEON, which faults in streaming mode.
   A new `nk_define_*` macro needs approval: add it to the `StatementMacros` list of `.clang-format` in the same commit.
3. __Library__: create `src/dispatch/foo.c` with a `static` capability list per dispatch point, like `nk_foo_f32_capabilities`, the `_best` body that picks from it, and `nk_foo_find_kernel`.
   Include each capability header from its unit, like `src/capabilities/haswell.c`, and route the family's kernel kinds to `nk_foo_find_kernel` in `src/numkong.c`.
4. __C++ wrapper__: create `cpp/numkong/foo.hpp` with the typed C++ API, ending in the dispatch point's mask and stream.
5. __Test__: create `test/foo.cpp` with precision validation against `f118_t` references.
6. __Benchmark__: create `bench/foo.cpp` over the `bench/harness.hpp` timing loop.
7. __Cross-platform tests__: add a scenario to `test/cross.hpp`, then register it in the relevant `test/cross_*` files, `test/cross_cuda.cu` and `test/cross_rocm.hip` included.
8. __CMakeLists.txt__: wire the new source files into the `numkong_cpu_test` and `numkong_bench` targets.
9. __Language bindings__: update `python/numkong.c`, `javascript/numkong.c`, `rust/numkong.rs`, etc. as needed.
   No verb allocates.
   A GPU verb takes any memory its device reaches, and the runtime checks that per call.
   Unified memory comes only from an explicit `copy`, or by name from an allocator, like `cuda_unified_allocator` in C++ and `UnifiedAllocator` in Rust.
   A GPU verb runs the capabilities the caller names.

## Adding a Capability to an Existing Family

A capability's kernel shares its dispatch point's signature short of the mask: it returns an `nk_status_t` and takes a trailing `nk_stream_t stream`, which a CPU kernel asserts is null.
Every such kernel is wired in four places beyond its capability's header:

1. __Declaration__: add the `NUMKONG_API` declaration with the matching `@copydoc` under its `NUMKONG_TARGET_*` guard in the first half of `c/numkong/<family>.h`.
2. __Capability kernels__: add the kernel under its `NUMKONG_TARGET_*` guard to its capability group's array in `nk_<operation>_<dtype>_capabilities` in `src/dispatch/<family>.c`, in the order of the capability bits, and its bit to that group's mask.
   Its unit, like `src/capabilities/haswell.c` or `src/capabilities/hopper.cu`, defines it; a new capability gets a new unit.
3. __Precision tests__: register the kernel in `numkong_cpu_test`, usually in the existing `test/<family>.cpp` suite.
4. __Benchmarks__: register the kernel in `numkong_bench`, usually in the existing `bench/<family>.cpp` suite.

Use the existing family suite unless the kernel introduces a genuinely new test shape.
The rule is about coverage and reachability, not about creating a brand new source file for every symbol.

There are two intentional exceptions:

- `cast`: the family-level `nk_cast_*` kernels follow the same header, list, test, and bench rule, and the scalar conversions are dispatched in `src/dispatch/cast.c` and covered through `test/cast.cpp` and `bench/cast.cpp`.
- `scalar`: scalar helpers are centrally declared in `c/numkong/scalar.h`, dispatched in `src/dispatch/scalar.c`, and currently do not follow the per-helper `numkong_cpu_test` and `numkong_bench` registration pattern.

## Lean State

A type holds only what it cannot recompute, and names each part for what it holds.
These rules are shared by every sibling library, and the pre-commit hook enforces each rule that names a check.

- Members are named for what they hold, never for their type.
  Write `request->call` or `call->kept`, never `call->call` or `file.file`.
  Checked by `check_self_repeat_access`.
- Derived state is a method, not a field.
  A count, mask or capacity that follows from other members is computed when asked, so it can never disagree with them.
- One fact, one constant.
  Every `_k` constant states its derivation in its docblock, or says "measured" and where, and no other constant restates it.
- An owner that never moves holds its parts by value.
  A pointer is for a part that outlives its owner, moves apart from it, or is shared beyond it.
- Empty allocators take no bytes.
  An allocator member is declared `[[no_unique_address]]`, so a container over a stateless allocator is no larger than its own state.
  Checked by `check_empty_member_bytes`.
- One allocator type per memory.
  C++ and Rust name each after the vendor's API and the kind of memory, like `cuda_device_allocator` and `CUDADeviceAllocator`, and make it from a stream of that vendor.
  One whose blocks the host can't write declares `host_accessible_k` false beside the `handle` of the stream its blocks follow, so containers refuse to fill or index them and CPU verbs refuse their packs.
  A container never takes the device as a parameter of its own.
- No wrapper without its own state or invariant.
  A type that only forwards to one member is a name for that member, so use an alias or a function instead.
- Concepts are `a_`/`an_` noun phrases.
  A concept names what satisfies it, as `an_allocator` or `a_task_callback`: `an_` before a vowel sound, singular, with no `is_` or `has_` prefix and no `_concept` or `_t` suffix.
  One that takes a caller's data says how a verb uses it, `a_readable_` or `a_writable_`.
  Checked by `check_concept_names` and `check_concepts_say_readable`.

## Failures and Lifetimes

These rules are shared by every sibling library too, and hold in each language's own idiom.

- Report what can fail.
  A verb that takes sizes, memory, files or a GPU reports its status, while a CPU verb with nothing to refuse returns a plain value and stops the program if its kernel was left out of the build.
  No failure becomes an empty mask, "not found", zero or a slower path.
  Checked by `check_statuses_checked_in_release` and `check_statuses_never_discarded`.
- Look kernels up through their status.
  A binding passes what `nk_find_kernel_punned` returns to its own status check, never a hand-written error.
  Checked by `check_kernel_lookups_checked`.
- One error type per binding.
  It holds the status and a message, Swift spells it in every `throws(Error)`, and what a call must report beside its status, such as the index of a malformed string, is an output parameter.
  Checked by `check_rust_one_error_type` and `check_swift_throws_typed`.
- Allocators answer null.
  `allocate` never throws, a container turns null into a status, and `construct` refuses standard containers, which would write through it.
  Checked by `check_allocators_answer_null`.
- Owners outlive views.
  An object with live views, exported buffers or capsules refuses to move or free its storage, and is never initialized twice.
- A borrow ends at the join.
  A Rust stream's scope aborts when its join fails, since the device may still write what the scope borrowed, and it goes last in every signature.
  Checked by `check_rust_scope_last`.
- One path in, one path out.
  Check the arguments, find the kernel, ask the size, allocate, call, and release everything in one place, with what is not held yet zeroed instead of flagged.
  Checked by `check_ownership_flags_absent`.
- Acronyms keep their capitals.
  Rust and Mojo types say `CUDAStream` and `EachSwiGLU`.
  Checked by `check_acronyms_capitalized`.

## Shared Vocabulary

Every SDK spells one concept with one name, in its own casing, and the pre-commit hook enforces each rule that names a check.

- One concept, one name.
  C says `nk_sqeuclidean_f32_best`, Python, Rust, JavaScript and Swift `sqeuclidean`, and Go `SqEuclideanU8`.
  No SDK borrows a name from its language's library instead, like `indexOf`, `LastIndex`, `findFirst` or `find_first_of`.
  Checked by `check_sdk_names_use_shared_words`.
- `r` marks the reversed form.
  It stands before the verb, as in `rfind`, `rsplit` and `rmatches`, and no name says `first` or `last`.
- A set of bytes is a `byteset`.
  Its complement is a `not_byteset`, as in `find_byteset` and `rfind_not_byteset`.
- `find` is light and `search` is stateful.
  `find` takes plain bytes, while `search` takes prepared state, such as an engine.
- Interface names stay.
  A name an interface of the language demands keeps its spelling, like `Error` and `String` in Go, Python's dunder methods and Rust's standard traits.
- The module tells shared names apart.
  A name shared with a language's standard library is told apart by the module, as `Swift.Error` is, never by a prefix.
  Checked by `check_sdk_names_use_shared_words`.
- Constructors follow the language.
  A thing that may fail to be made takes the form its SDK already has: a static `make` returning `expected` in C++, `new`, `new_in` and `new_on` in Rust, calling the type in Python, `init` with a label in Swift, a static `from` in JavaScript, `New<Type>` in Go and `__init__` in Mojo.
  No method is named `new` or `new_in` outside Rust, and none `make` outside C++.
  Checked by `check_sdk_names_use_shared_words`.
- A pack is made by that form and refilled by `assign`.
  JavaScript and Swift say `assign` and Go `Assign<DType>`, with `assign_transposed` where C has `nk_dots_pack_transposed_f32_best`.
  No SDK keeps a free `dots_pack` beside them, as it would be a second name for `assign`.
- One base name, one signature.
  A C function without a capability suffix shares its base name with a kernel family only as its dispatch point, taking its kernels' arguments.
  Checked by `check_base_names_have_one_signature`.
- A list of capabilities takes one line per architecture: `best` and `serial`, then x86, Arm, RISC-V, WASM, LoongArch, POWER.
- Benchmarks and tests add no external symbols.
  A harness template takes a kernel by its own name, and a constant stays `static`, `constexpr` or in an unnamed namespace.
  Checked by `check_harness_adds_no_externs`.

## Wording & Styling

A lot of effort goes into keeping the wording and styling of the code consistent.
Variable names must reflect the __semantic operation__, not just the intrinsic name.
A `@par Statuses:` block lists only the statuses a function's contract adds, while resource failures, cancellation, deferral and defects are covered once by the categories in the `nk_status_t` docblock.
Markdown and Rust doc comments never set two code spans side by side; name one in prose and keep one span, as `.githooks/pre-commit` checks.

### Variable Names & Type Suffixes

Reading mixed-precision kernels can be very confusing when different wide registers encode numbers differently.
So most of the kernel code encodes the inner register representation into the symbol name:

- Fixed-width ISAs (NEON, x86, WASM) use `<name>_<dtype>x<count>` variable naming convention — e.g. `sum_f32x4`, `a_f64x2`, `query_f64x8`.
- SVE uses `<name>_<dtype>x` with no count, since VL is runtime — e.g. `a_f32x`, `accumulator_f64x`.
- RVV uses `<name>_<dtype>m<lmul>` for the LMUL register-group multiplier — e.g. `a_f32m1`, `sum_f64m2`.

For the `<name>` part, prefer full words over abbreviations: `accumulator` instead of `acc`, `sum` instead of `s`, `low` & `high` instead of `lo` & `hi`.
Regardless of the intrinsic name used to produce a value, the variable name should reflect its relation to surrounding code.

The sizes and the memory of a call's workspace are different things, so they take different names:

- `workspace` is an `nk_workspace_t` a size query fills, or `query_workspace` and `document_workspace` where two meet.
- `scratch` is the memory allocated from it, which a kernel takes as its `workspace` argument.

> A good example is naming upcasted register halves.
> With `svunpklo` & `svunpkhi` in SVE, `vget_low` & `vget_high` in NEON, or `_mm256_extractf128` in x86, the values are contiguous halves of the register — so we call them `low` and `high`:

```c
svfloat32_t values_low_f32x  = svreinterpret_f32_u32(svlsl_n_u32_x(p, svunpklo_u32(raw), 16));
svfloat32_t values_high_f32x = svreinterpret_f32_u32(svlsl_n_u32_x(p, svunpkhi_u32(raw), 16));
```

But `svcvt` & `svcvtlt` in SVE select interleaved even/odd elements, not contiguous halves.
Using `low` & `high` here would mislead reviewers into assuming a different control flow.
So we compensate the non-expressive intrinsic name with a more accurate variable name:

```c
svfloat32_t values_even_f32x = svcvt_f32_f16_x(pred_even_b32x, values_f16x);   // elements 0,2,4,...
svfloat32_t values_odd_f32x  = svcvtlt_f32_f16_x(pred_odd_b32x, values_f16x);  // elements 1,3,5,...
```

Similarly, in AMX tile-based GEMMs, the A matrix is split into a top half and a bottom half, while B tiles cover left and right halfs.
Using `high` & `low` would suggest register halves; `top` & `bottom` reflects the spatial role in the matrix multiplication:

```c
_tile_loadd(0, a_tile_top, a_stride);         // A top rows
_tile_loadd(1, a_tile_bottom, a_stride);      // A bottom rows
_tile_loadd(2, b_tile_left, 64);              // B left columns
_tile_loadd(3, b_tile_right, 64);             // B right columns
```

For the `<dtype>` part, values like `u8`, `bf16`, `f64c`, `i4`, and `e3m2` are used — except where the type doesn't matter, such as predicate masks, loads, and stores.
Those use `b32` or `b8`, reflecting the number of bits in each mask element.

---

For scalar variables, similar preferences for cleaner and longer variable names apply:

- Loop variables use `i` for simple loops; `row_tile_index`, `column_tile_index`, `depth_step` for nested tile loops.
- Matrix / GEMM dimensions use `rows`, `columns`, `depth` — never single-letter `m`, `n`, `k`.
- Tile terminology is descriptive: `tile_dimension`, `row_in_tile`, `column_within_tile`.
- Element counts are explicit about what's counted: `count_scalars`, `count_pairs`.
- Strides are always in bytes and named `a_stride`; element strides say so: `a_stride_elements = a_stride / sizeof(nk_f16_t)`.

### Intrinsic Style

Prefer explicit named intrinsics over implicit syntax or manual bit manipulation.
Power VSX uses `vec_xl()`, `vec_xst()` — never implicit Altivec vector operators.
x86 AVX-512 uses `_mm512_mask_*` K-mask intrinsics — never manual bitwise ops on `__mmask16`.
When hardware has no intrinsic, wrap raw assembly in a `NUMKONG_INLINE` helper and document the instruction mnemonic:

```c
NUMKONG_INLINE void nk_start_sme_streaming_(void) {
    __asm__ __volatile__("smstart sm" ::: "memory");
}
```

### Function Naming

Kernels: `nk_<operation>_<dtype>_<capability>` — e.g. `nk_dot_f32_sve`, `nk_dots_packed_bf16_ampere`.
Dispatch points replace the capability with `best` — e.g. `nk_dot_f32_best` — and the static lists of their kernels in every capability group add `capabilities` — e.g. `nk_dot_f32_capabilities`.
Internal helpers use a trailing underscore and put their role before their dtype: `nk_<family>_<role>_<dtype>_<capability>_` — e.g. `nk_dots_tile_bf16_haswell_`, `nk_reduce_add_f32x16_skylake_`.
The family is the folder the helper lives in.
Conversions: `nk_<src>x<count>_to_<dst>x<count>_<isa>_` — e.g. `nk_e4m3x8_to_f32x8_haswell_`.
Only conversions, reinterpretations like `nk_u16_as_f16_`, and helpers of no family open with a dtype.
Checked by `check_helpers_name_role_before_dtype`.
Helpers, types and constants put the capability last as well, and only a role suffix may follow it: `_t` for a type, `_k` for a constant, `_kernel_` for a GPU entry point, `_streaming_` for SME streaming-mode code, or the trailing `_` of an internal name, like `nk_attention_pack_directory_cuda_kernel_`.
Descriptors precede the dtype, as in `nk_reduce_minmax_strided_u16_neon_`, so every name reads operation, dtype, then capability.
Index through a typed pointer bound to a named local, never through a cast: `nk_f32_t const *norms = (nk_f32_t const *)arguments->b_norms;` then `norms[column]`.

Code that several capabilities share belongs to one of three layers, named in the capability's place:

- `serial`, portable and capability-neutral, in each family's `serial.h`.
- `simt`, the portable C source that CUDA and HIP both compile, in each family's `simt.cuh`, like `nk_dot_i8x4_simt_`.
  It holds no vendor or generation intrinsic and no `#if` on either: a vendor's warp primitives live in its baseline, like `nk_shuffle_xor_f32_rocm_`, and an instruction lives in the oldest capability that has it, like `nk_dot_i8x4_cdna3_`, which newer ones call by name.
- `metal`, what every Metal tier shares, in a family's `metal.h` and the `metal.metal` shaders it embeds, like `nk_dots_workspace_metal_`.

A constant identical across the GPU layers is defined once in `serial.h` with the adjective `gpu`, and one whose value differs per layer takes its layer instead.

### Helper Roles

A private helper of a matrix kernel takes one of six roles:

| Role        | What it does                                                              |
| :---------- | :------------------------------------------------------------------------ |
| `pack`      | Rearranges one matrix                                                     |
| `tile`      | Computes one small block of results, all held in registers                |
| `packed`    | Loops over tiles for A × B, over any range of rows and columns            |
| `symmetric` | Loops over tiles for A × A                                                |
| `sumsq`     | Computes squared norms                                                    |
| `recompute` | Computes one pair again, when its scales are too far apart for a fast sum |

One tile serves both loops, and a kernel whose packed columns read differently from raw ones adds a second, `nk_dots_tile_symmetric_<dtype>_<capability>_`.
A tile that covers fewer rows, fewer columns or the diagonal takes its shape as arguments, never as a word in its name.
Checked by `check_helpers_use_listed_roles`.

Steps over registers are named `init`, `update`, `finalize`, `load` and `store`, in every family.
Each word has one meaning, so no helper that prepares a state is named `start`, `open`, `begin` or `setup`, none that ends one `finish` or `close`, and none that adds to one `accumulate`.
A word that means something else stays, such as opening a file.

### Kernel Composition

A search for a private function's full name finds where it is made and every kernel that uses it:

- __One macro makes one private function.__
  It takes that function's full name first, then every function it calls, as `nk_define_dots_packed_` takes `nk_dots_packed_bf16_haswell_` and then `nk_dots_tile_bf16_haswell_`, and pastes nothing with `##`.
- __Only entry macros paste names__, and they make only public functions and the `__global__` kernel each one launches.
  That kernel is named after its public function plus `_kernel_`.
  They paste a private helper's name only where it varies by `vendor` alone, like `nk_each_launch_##vendor##_`, while the tile, the joining kernel and every other helper arrive as arguments.
  Entry macros say `entries`, like `nk_define_dots_entries_` and `nk_define_dots_entries_metal_`, and may expand one another.
- __Code that names no typed helper is a plain function__, never part of a macro.

The one exception is a generator over `vendor` in a `simt.cuh`, which may paste `##vendor##` and hold several helpers, but never mixes private and public functions.
Checked by `check_codegen_macros_make_one_function`.

A macro name reads `nk_define_<family>[_<role>][_<variant>][_entries][_<backend>]_`, like `nk_define_dots_tile_block_scaled_` and `nk_define_each_scale_entries_simt_`.
Every macro that makes a public function says `entries`, whether its body defines one or expands a macro that does.
The backend, one of `simt`, `cuda`, `rocm`, `metal` and `blackwell`, comes last, and only a backend follows `entries`.
A macro of Metal shaders makes only `kernel` functions and says no `entries`, like `nk_define_dots_tile_metal_`.
Checked by `check_codegen_macros_follow_the_grammar`.

### GPU Naming

The GPU capability groups are `cuda`, `rocm` and `metal`, beside the CPU's `cpu`.
Each word names its group's baseline bit, like `nk_cap_cuda_k`, its functions and its library units, like `src/capabilities/hopper.cu`, and no symbol or source path names a vendor, like `nvidia`, `amd` or `apple`.
A function that touches a device is either a producer or a consumer:

- A __producer__ reports a device's capabilities or opens a stream on it.
  It ends with its group, and it is the only kind of function that takes a device's `ordinal`: `nk_count_devices_cuda(&count)`, `nk_capabilities_enabled_cuda(ordinal, &capabilities)` and `nk_stream_init_cuda(ordinal, &stream)`.
- A __consumer__ takes the `capabilities` it picks from and a trailing `nk_stream_t stream`, but never an ordinal, since the stream names its device: `nk_memory_copy_best(target, source, bytes, capabilities, stream)`.
  It ends in `best` like any dispatch point, and its twins end in their capability, like `nk_memory_copy_cuda(target, source, bytes, stream)`.

Arguments come in one order: inputs, outputs, workspace, allocator, capabilities, stream, as in `nk_dots_pack_size_f32_best(columns, depth, &workspace, capabilities)`.
The exception is a copy, which takes its target first, like `memcpy`.

A null stream is the default stream of the default device: the calling thread's current device on CUDA and ROCm, and the system default device on Metal.
On the CPU the stream must be null.
Each of these words has one meaning across the library:

| Word                                             | Meaning                                                      | Appears as                                                       |
| :----------------------------------------------- | :----------------------------------------------------------- | :--------------------------------------------------------------- |
| `cpu`, `cuda`, `rocm`, `metal`                   | A capability group and its baseline bit                      | Suffixes ¹, `src/capabilities/<group>.*`                         |
| `simt`                                           | The portable C source CUDA and HIP both compile              | `<family>/simt.cuh`, suffixes like `_simt_`                      |
| `metal`, as a layer                              | What every Metal tier shares                                 | `<family>/metal.h`, `<family>/metal.metal`, the suffix `_metal_` |
| `gpu`                                            | Adjective for every GPU group                                | `nk_cap_gpus_k`, `nk_missing_gpu_k`                              |
| `device`                                         | A processor kernels run on, which a stream belongs to        | `nk_count_devices_cuda`, `nk_device_enter_cuda_`                 |
| `ordinal`                                        | A device's index within its group, as its runtime numbers it | Producer parameters only                                         |
| `stream`                                         | A vendor queue ², which names its device                     | The trailing `nk_stream_t stream` of every consumer              |
| `unified`                                        | Memory both the host and the stream's device address         | `nk_allocator_init_unified_best`                                 |
| A capability, like `hopper`, `cdna4` or `apple9` | One bit of a mask                                            | The last token before the role suffix                            |
| `kernel`                                         | A GPU entry point                                            | `_kernel_`, right after the capability                           |

> ¹ Of producers, twins and kernels.
> ² A `cudaStream_t`, `hipStream_t` or `id<MTLCommandQueue>`.

### Loop Unrolling

Every unrolled loop follows six rules, so the same source means the same thing to every GPU compiler.

__Every directive states its count, and the count is the loop's bound token.__
The loop is then visibly compile-time-sized.

```c
#pragma unroll                       // Before
#pragma unroll batch_k               // After
for (unsigned slot = 0; slot != batch_k; ++slot)
```

__A bound check on the counter is a `continue`, never a `break`.__
Data exits, like a ballot that found a match or a state that died, keep their `break` or `return`.

```c
if (index >= count) break;           // Before
if (index >= count) continue;        // After
```

__Bounds are constants at the loop.__
When the real count is only known at runtime, the loop runs to the array's capacity and guards each step.

```c
for (unsigned word = 0; word != words_per_lane; ++word) {      // Before
for (unsigned word = 0; word != words_max_k; ++word) {         // After
    if (word >= words_per_lane) continue;
```

__Partial depths are named constants.__
The doc comment names the hardware property the depth trades.

```c
#pragma unroll 16                     // Before
#pragma unroll band_loads_in_flight_k // After, documented as the loads kept ahead of the ordered sum
```

__Each language has one spelling.__
GPU code writes `#pragma unroll K`, or `_Pragma("unroll K")` inside macros, with no parentheses.
CPU C headers write `#pragma GCC unroll K`, with no `clang loop` and no pairs gated on the compiler.

```c
#if defined(__clang__)               // Before
#pragma clang loop unroll(full)
#elif defined(__GNUC__)
#pragma GCC unroll 64
#endif
#pragma GCC unroll class_count_k     // After
```

__`#pragma unroll 1` keeps a one-line reason.__

```c
#pragma unroll 1 // The body spills when replicated.
```

The same pragma means different things on NVCC, HIP's Clang and Metal.
A bound check after `#pragma unroll 16` makes NVCC unroll at runtime and spill to a stack frame, while `continue` unrolls fully everywhere.
Metal only records a hint and decides when the pipeline is created.

The pre-commit hook judges these rules on every changed line.
Clang turns a failed requested unroll into an error with `-Werror=pass-failed`, under the repository's `WERROR` option.
For kernels, check by hand that Clang's `-Rpass=loop-unroll -Rpass-missed=loop-unroll` reports "completely unrolled" for each loop, and that `ptxas -v` shows no new stack frame.
Metal unrolls are judged by benchmark only.

### Macro Naming

Every all-caps name starts with the full project name, `NUMKONG_`.
A trailing `_` marks a name as internal: it may change in any release, and nothing outside this repository may define or test it.
A name without it is a public contract, either a switch you may set or a value you may read.

| Family                                      | Form                             | Example                       |
| :------------------------------------------ | :------------------------------- | :---------------------------- |
| Capability whose kernels this unit has      | `NUMKONG_TARGET_<NAME>`          | `NUMKONG_TARGET_HASWELL`      |
| Capability whose code compiles              | `NUMKONG_ARCH_<ARCH>_<NAME>_`    | `NUMKONG_ARCH_X8664_HASWELL_` |
| Header-only build, without runtime dispatch | `NUMKONG_HEADER_ONLY`            |                               |
| Debug-only checks                           | `NUMKONG_DEBUG`                  |                               |
| Optional facility                           | `NUMKONG_WITH_[<OS>_]<FACILITY>` |                               |
| Permission for a liberty                    | `NUMKONG_ALLOW_<LIBERTY>`        | `NUMKONG_ALLOW_ISA_REDIRECT`  |
| Architecture or GPU runtime                 | `NUMKONG_ARCH_<ARCH>_`           | `NUMKONG_ARCH_X8664_`         |
| Operating-system fact                       | `NUMKONG_OS_<OS>_`               | `NUMKONG_OS_LINUX_`           |
| Toolchain fact                              | `NUMKONG_HAS_<FEATURE>_`         |                               |

Architectures are spelled as one token each, `X8664`, `X8632`, `ARM64`, `RISCV64`, `PPC64`, `LOONGARCH64`, `S390X` and `WASM`, and GPU architectures `CUDA` and `ROCM`.
A GPU architecture holds beside the host's architecture in both compiler passes, so it never follows a CPU architecture in an `#elif` chain.
Metal has no compiler macro on the host side, so its host API is a switch the build sets where it links Metal and Foundation.
The library also sets `NUMKONG_ARCH_CUDA_` or `NUMKONG_ARCH_ROCM_` for its host-only units, so the targets of `src/dispatch/*.c` list the kernels that the `src/capabilities/*.cu` and `src/capabilities/*.hip` units compile.
CUDA and ROCm code under `c/` and `include/` needs no definition from the library's CMake: a consumer's own nvcc or hipcc unit including `numkong/each/cuda.cuh` builds from the compiler's predefines alone.
The build passes every unit the same `NUMKONG_TARGET_*` verdicts, so a unit turns off each capability its headers include besides its own, like `src/capabilities/genoa.c` turning off Haswell, Skylake and Icelake, and each kernel is defined in exactly one unit.
A new cross-capability include needs the same line in the unit, or the link reports the kernels defined twice.
Each GPU unit compiles only the codes its generation runs.
Every name in these families is always defined, as 0 or 1, and tested with `#if`.
`defined(...)` appears only in a `!defined` default and in a guard that an `#error` follows.
Only the Platform Identity region of `c/numkong/types.h` reads operating-system predefines like `__linux__`.
Compiler predefines like `__clang__`, `__GNUC__` and `_MSC_VER` are read raw where they matter.

Three families guard platform code, each with its own job:

- `NUMKONG_ARCH_<ARCH>_` holds where the platform or its runtime is present.
  It gates detection, intrinsic includes, vendor primitives and the runtime helpers of `cuda.cuh`, `rocm.cuh` and `metal.h`.
  Runtime services are the allocators, memory, streams, events, device counts and enabled masks.
- `NUMKONG_ARCH_<ARCH>_<NAME>_` holds where a capability's code compiles.
  The unit's flags or its GPU vendor say so, or the build's probe did; it never reads a target.
  Only `c/numkong/types.h` detects these, one per capability, and they gate building blocks, intrinsic includes and union members.
  A capability's flag also holds wherever the flag of one built on it holds, like Haswell's under Skylake's.
- `NUMKONG_TARGET_<NAME>` holds where this unit has a capability's kernels.
  It gates kernel definitions and declarations, dispatch-table entries and compiled masks.
  It defaults to its own detection, captured before any flag is raised, and a GPU generation's to 0.
  It is never capped by its flag: a unit with the target and without the flag declares the kernels it links from the library.

The library's build raises or zeroes every CPU flag with its probe's verdict, and its targets with the verdict after `-D NUMKONG_TARGET_<NAME>=0` and the build kind.
A GPU generation's flag holds wherever its vendor's compiler does, since its building blocks are `static __device__ __forceinline__` and emitted only where a kernel compiled for that generation calls them.
Which generations a device runs is the runtime's answer, as `nk_capabilities_compiled_cuda` asks `cudaFuncGetAttributes` to load one kernel of each unit.
A capability header opens its guards right after its include guard, in one of three shapes:

- A __capability__, CPU or GPU, like `dots/haswell.h` or `dots/ampere.cuh`, opens its architecture and its flag, `NUMKONG_ARCH_X8664_` and `NUMKONG_ARCH_X8664_HASWELL_`.
  Its building blocks sit at that scope, and its public kernels and codegen stamps in one inner `#if NUMKONG_TARGET_HASWELL` after them.
  A GPU header ends in that region, which holds what a launch reaches: kernels, tables only they read, launchers and entry points.
  No kernel sits under an `||` of targets: a body several generations launch is a building block, and each generation's file wraps it in its own kernel, like `nk_attention_pack_directory_ampere_kernel_` over `nk_attention_pack_directory_cuda_`.
  `extern "C"` opens after the includes, before the pragma push, which wraps the building blocks and the target region.
  A header of kernels alone pushes the pragma first inside its target region instead, with a comment on that `#if`, as an empty push region fails under -Werror.
  A GPU building block compiles at every code its vendor targets, so it takes inline PTX or builtins, never intrinsics CUDA declares only for newer `__CUDA_ARCH__`.
- A __floor__, like `dots/cuda.cuh`, `dots/metal.h` or `serial.h`, opens its vendor alone, or nothing for `serial.h`.
  Its public kernels sit in one inner `#if NUMKONG_TARGET_CUDA`, or its vendor's or `NUMKONG_TARGET_SERIAL`.
- The __portable GPU__ layer, `simt.cuh`, opens `NUMKONG_ARCH_CUDA_ || NUMKONG_ARCH_ROCM_`.

Every `#endif` names its guard, or its first names and `...` where the whole guard would not fit, and no other condition in a capability header tests a platform.
The one exception is a compiler workaround in `serial.h`, like `defined(__GNUC__)` on `ARM64`.
No C ABI header and no host unit of `src/` tests a vendor switch to reach a runtime service.
CMake compiles `src/capabilities/<vendor>.*` where a vendor is on and `src/missing/<vendor>.c`, answering `nk_missing_gpu_k`, where it is off, so every build exports the same names.
A header-only unit answers `nk_missing_library_k` from every GPU runtime service, even under nvcc.
They guard kernel declarations and dispatch entries by `NUMKONG_TARGET_<NAME>`.
