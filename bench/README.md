# NumKong Benchmarks

Internal profiling suite comparing NumKong's SIMD backends against each other and optionally against BLAS libraries.
For broader comparisons — Rust, Python, etc. — see [NumWars](https://github.com/ashvardanian/NumWars).

- On x86 it compares serial code to manually-vectorized Haswell, Skylake, Ice Lake, Genoa, Sapphire Rapids and newer-generation SIMD kernels.
- On Arm it compares serial code to manually-vectorized NEON, SVE, SVE2, and SME with various extensions for BF16 and mixed-precision dot-products.
- On RISC-V it compares serial code to manually-vectorized RVV 1.0 kernels with and without BB, BF16, and F16 extensions.
- In WASM environments it compares serial code to manually-vectorized V128 kernels with Relaxed SIMD extensions.

## C++

### Building

Configure a release build with the benchmarks on, then compile it:

```sh
cmake -B build_release -D CMAKE_BUILD_TYPE=Release -D NUMKONG_BUILD_BENCH=1
cmake --build build_release --config Release --parallel
```

With BLAS or MKL cross-validation:

```sh
cmake -B build_release -D CMAKE_BUILD_TYPE=Release \
      -D NUMKONG_BUILD_BENCH=1 \
      -D NUMKONG_COMPARE_TO_BLAS=1 \
      -D NUMKONG_COMPARE_TO_MKL=1
```

On macOS with Homebrew Clang and OpenBLAS — see [CONTRIBUTING.md](../CONTRIBUTING.md#macos) for the full recipe, adding `-DNUMKONG_BUILD_BENCH=1` to the cmake flags.

Compiler requirements vary by ISA target — see [CONTRIBUTING.md](../CONTRIBUTING.md#compiler-requirements) for the full table.

### GPUs

`NUMKONG_CUDA_ARCH` adds CUDA rows to `numkong_bench`, beside cuBLASLt and cuBLAS baselines unless `NUMKONG_COMPARE_TO_CUBLAS=OFF`.
Building only the cubin of the GPU at hand keeps the compile short:

```sh
cmake -B build_cuda -D CMAKE_BUILD_TYPE=Release -D NUMKONG_BUILD_BENCH=ON -D NUMKONG_CUDA_ARCH=120f
cmake --build build_cuda --target numkong_bench
build_cuda/numkong_bench
```

Adding `-D NUMKONG_COMPARE_TO_CUDNN=ON -D NUMKONG_CUDNN_ROOT=<dir>` also times cuDNN attention, from a cuDNN 9.26 or newer tree holding `include/cudnn.h` and `lib/libcudnn.so*`.
Adding `-D NUMKONG_COMPARE_TO_CUVS=ON -D NUMKONG_CUVS_ROOTS=<dir;dir>` also times cuVS pairwise distances, from prefixes holding `libcuvs_c`, `librmm`, `librapids_logger`, and the `dlpack` headers.
`NUMKONG_METAL_ARCH` adds the Metal rows the same way on Apple Silicon.

### Running

Run every benchmark, or narrow the run by name and lengthen it for stabler numbers:

```sh
build_release/numkong_bench                                    # run all benchmarks
NUMWARS_FILTER=dot build_release/numkong_bench                 # filter by name
NUMWARS_TIME_LIMIT=30s build_release/numkong_bench             # longer runs for stable results
```

Each setting is an environment variable that its flag overrides, as `--time-limit 30s`.
The linked runner uses device zero of each available compiled GPU backend by default.
An explicit device list selects all listed devices and rejects unavailable backends or ordinals.
Each benchmark prints one line: its name, calls per second, and its counters.

### Environment Variables

| Variable                       | Flag                     | Default | Description                                                       |
| :----------------------------- | :----------------------- | ------: | :---------------------------------------------------------------- |
| `NUMWARS_DEVICES`              | `--devices`              |    auto | Comma-separated vendor-local devices, for example `cuda:0,rocm:1` |
| `NUMWARS_FILTER`               | `--filter`               |   unset | ECMAScript regex searched in benchmark names ¹                    |
| `NUMWARS_SEED`                 | `--seed`                 |    `42` | RNG seed for reproducible inputs, or `random` to draw one         |
| `NUMWARS_WARMUP`               | `--warmup`               |    `1s` | Untimed run per benchmark, `<int>ms` or `<int>s`                  |
| `NUMWARS_TIME_LIMIT`           | `--time-limit`           |   `10s` | Timed run per benchmark, `<int>ms` or `<int>s`                    |
| `NUMWARS_BATCH_PER_CORE`       | `--batch-per-core`       |  `2048` | Elements, pairs or points per call ²                              |
| `NUMWARS_DIMS`                 | `--dims`                 |  `1536` | Vector dimension for dot/spatial benchmarks                       |
| `NUMWARS_DIMS_HEIGHT`          | `--dims-height`          |  `1024` | GEMM M dimension, dataset size in kNN                             |
| `NUMWARS_DIMS_WIDTH`           | `--dims-width`           |   `128` | GEMM N dimension, query count in kNN                              |
| `NUMWARS_DIMS_DEPTH`           | `--dims-depth`           |  `1536` | GEMM K dimension, vector dimension in kNN                         |
| `NUMWARS_HEADS_QUERY`          | `--heads-query`          |    `32` | Query heads for attention benchmarks                              |
| `NUMWARS_HEADS_SHARED`         | `--heads-shared`         |     `8` | Key-value heads the query heads share, a divisor of the above     |
| `NUMKONG_CURVED_DIMS`          | `--curved-dims`          |    `64` | Vector dimension for curved / bilinear form benchmarks            |
| `NUMKONG_SHAPE_POINTS`         | `--shape-points`         |    `32` | Points per cloud for shape benchmarks                             |
| `NUMKONG_SPARSE_FIRST_LENGTH`  | `--sparse-first-length`  |  `1024` | First set size for sparse benchmarks                              |
| `NUMKONG_SPARSE_SECOND_LENGTH` | `--sparse-second-length` |  `8192` | Second set size for sparse benchmarks                             |
| `NUMKONG_SPARSE_INTERSECTION`  | `--sparse-intersection`  |   `0.5` | Intersection share in (0, 1] for sparse benchmarks                |
| `NUMKONG_MAX_COORD_ANGLE`      | `--max-coord-angle`      |   `180` | Maximum angle in degrees for geospatial benchmarks                |

> ¹ An invalid regex matches as a substring.
> ² For the each, cast, reduce, trigonometry and geospatial benchmarks.

The seed in use opens the output as `- Seed: <n>`, so a `random` draw replays.

Disable multi-threading in BLAS libraries to avoid interference:

```sh
export OPENBLAS_NUM_THREADS=1    # for OpenBLAS
export MKL_NUM_THREADS=1         # for Intel MKL
export VECLIB_MAXIMUM_THREADS=1  # for Apple Accelerate
export BLIS_NUM_THREADS=1        # for BLIS
```

### Reported Units

| Benchmark Type                          | Counter      | Meaning                                                         |
| :-------------------------------------- | :----------- | :-------------------------------------------------------------- |
| Vector kernels — dot, spatial, set, ... | `bytes`      | Bytes of input consumed per second, both input vectors combined |
| GEMM, symmetric, batch                  | `scalar-ops` | Scalar multiply-accumulate operations per second / FLOPS        |
| Reductions, casts, trigonometry         | `bytes`      | Bytes of input consumed per second, single input vector         |

Byte rates print in binary units, like `GB/s`, and every other rate in decimal ones, like `G/s`.
Rates keep four significant digits, so a slow row reads `47.6/s` rather than rounding to zero.

__bytes__: total bytes across all input vectors read per call.
For a pair of 1536-dimensional `f32` vectors: `2 * 1536 * 4 = 12288` bytes per call.

__scalar-ops__: number of scalar arithmetic operations.
For dense GEMM: `2 * M * N * K` per call.
For symmetric GEMM: `N * (N + 1) * K` per call.

## JavaScript

### Running

Each npm script runs the suite under one JavaScript runtime, and the same variables configure every one:

```sh
npm run bench:native                                          # Node.js native addon
npm run bench:emscripten                                      # Emscripten WASM with SIMD
npm run bench:wasi                                            # WASI portable execution
npm run bench:browser                                         # Chromium via Playwright
npm run bench:all                                             # all runtimes
NUMWARS_DIMS=768 NUMWARS_FILTER="dot" npm run bench:native    # custom config
```

| Variable             |  Default | Description                                                |
| :------------------- | -------: | :--------------------------------------------------------- |
| `NUMWARS_DIMS`       |   `1536` | Vector dimensionality                                      |
| `NUMKONG_ITERATIONS` |   `1000` | Number of benchmark iterations                             |
| `NUMWARS_FILTER`     |     `.*` | Regex to filter benchmarks                                 |
| `NUMKONG_RUNTIME`    | `native` | Runtime: `native`, `emscripten`, `wasi`                    |
| `NUMWARS_SEED`       |     `42` | Random seed for reproducible data, or `random` to draw one |

### Output

JSON results are written to `bench/results/`.
Generate a Markdown comparison report:

```sh
npm run bench:report
cat bench/results/report.md
```

## WASM

__Emscripten — wasm32 and wasm64__

```sh
source ~/emsdk/emsdk_env.sh
cmake --preset wasm32_emscripten -D NUMKONG_BUILD_BENCH=ON
cmake --build --preset wasm32_emscripten
cmake --preset wasm64_emscripten -D NUMKONG_BUILD_BENCH=ON
cmake --build --preset wasm64_emscripten
```

Each toolchain file picks one SIMD capability through `NUMKONG_MARCH`, `v128` for wasm32 and `v128relaxed` for wasm64 by default; pass `-D NUMKONG_MARCH=v128relaxed` to time the relaxed kernels on wasm32.

__WASI__

```sh
export WASI_SDK_PATH=~/wasi-sdk
cmake --preset wasm32_wasi -D NUMKONG_BUILD_BENCH=ON
cmake --build --preset wasm32_wasi
```

The `wasm32_wasi_threads` preset is the threaded twin, with shared memory and the relaxed capability by default.

__Running__

```sh
wasmtime run -W simd=y,relaxed-simd=y -S inherit-env=y ./build_wasm32_wasi/numkong_bench.wasm
wasmer run --enable-simd --enable-relaxed-simd ./build_wasm32_wasi/numkong_bench.wasm
node ./build_wasm32_emscripten/numkong_bench.js
```

A module from the threads toolchain also needs `-W threads=y,shared-memory=y -S threads=y` under Wasmtime.

Browser benchmarks via Playwright:

```sh
npm run bench:browser
```

__Interpreting WASM Results__

WASM benchmarks run slower than native due to JIT compilation overhead and memory indirection.
Expected performance relative to native:

| Runtime              | Typical Throughput vs Native |
| :------------------- | ---------------------------: |
| Emscripten / Node.js |                       60–80% |
| WASI / Wasmtime      |                       50–70% |
| Browser / Chromium   |                       40–60% |

wasm64 / Memory64 adds ~5–10% overhead vs wasm32 due to 64-bit pointer arithmetic.
Relaxed SIMD provides measurable gains for fused multiply-add patterns — compare with and without `-W relaxed-simd=y` to quantify.

## Methodology

The performance tables in the family READMEs under `include/numkong/` come from re-running `numkong_cpu_test` for accuracy and `numkong_bench` for throughput, at the input shapes and in the units each table names.

- Each kernel runs for at least 20 seconds per configuration, unless its table says otherwise.
- Pin benchmark threads to suitable cores where the operating system supports it; macOS foreground scheduling does not guarantee a particular core type — see [Pinning to Performance Cores](#pinning-to-performance-cores).
- Workloads that significantly degrade CPU frequencies, like Intel AMX and Apple SME, run in separate passes, so they do not skew the throughput of other kernels — see [Frequency Scaling on AMX and SME](#frequency-scaling-on-amx-and-sme).
- Accuracy is the mean ULP, units in last place, unless a table notes otherwise: the average number of representable floating-point values between the result and the exact answer.
- Rows marked `🧩` time external BLAS or MKL baselines rather than NumKong kernels.

## Frequency Scaling on AMX and SME

Intel AMX tiles on Sapphire Rapids and later cause P-state throttling: the CPU reduces its frequency when AMX instructions execute, similar to heavy AVX-512 workloads.
Arm SME streaming mode on Graviton4 and Apple M4 has analogous frequency effects when entering and exiting streaming SVE mode.

This means AMX/SME benchmarks that interleave with non-AMX/SME work will show misleading throughput numbers as the CPU oscillates between frequency states.

Mitigations:

- Use `NUMWARS_WARMUP=5s` or `NUMWARS_TIME_LIMIT=30s` to settle the frequency before and across the measurement window.
- Disable turbo boost with `echo 1 > /sys/devices/system/cpu/intel_pstate/no_turbo` on Linux.
- Run AMX/SME benchmarks in isolation — do not mix them with non-AMX/SME benchmarks in the same invocation.
- Filter with `NUMWARS_FILTER=amx` or `NUMWARS_FILTER=sme` for dedicated runs.

## Pinning to Performance Cores

### Linux

Pin the benchmark to the first four cores with either tool:

```sh
taskset -c 0-3 ./build_release/numkong_bench
numactl --physcpubind=0-3 ./build_release/numkong_bench
```

For dedicated benchmarking machines, add `isolcpus=4-7` to the kernel command line and pin benchmarks to isolated cores.

### macOS

No direct core-pinning API exists on macOS.
Run with foreground scheduling; `taskpolicy -b` puts the process in background mode and should not be used for these measurements.
`taskpolicy -B -p <pid>` removes background mode from an existing process, but does not pin it to a performance core.
Run with minimal background load for reproducible results.

### Windows

Launch the benchmark under an affinity mask from the command prompt:

```sh
start /affinity 0xF numkong_bench.exe
```

The hex mask `0xF` pins to cores 0-3.
