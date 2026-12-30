# NumKong for Rust

NumKong's Rust crate keeps most of the native kernel surface while expressing it in Rust-native terms.
Rust is a natural fit for NumKong when you want static typing, explicit ownership, and strong container APIs without giving up mixed precision.
Traits cover scalar metric families.

`Tensor`, `Vector`, and packed matrix types cover the higher-level workflows.
Custom allocators, low-precision storage wrappers, and explicit row-contiguity checks stay visible instead of being hidden behind a dynamic runtime.
The crate makes the storage policy and result promotion visible.
That matters for fp16, bf16, fp8, packed bits, and strided reductions.

## Quickstart

This program prepares the calling thread for the kernels, then takes the dot product of two `f32` arrays:

```rust
use numkong::{Capabilities, Dot};

fn main() {
    Capabilities::enabled_cpu().configure_thread_cpu().unwrap();
    let a = [1.0_f32, 2.0, 3.0];
    let b = [4.0_f32, 5.0, 6.0];
    let dot = f32::dot(&a, &b).unwrap();
    println!("dot={dot}");
}
```

## Highlights

This is the most fully featured high-level SDK after Python.
It is a good fit if you want most of the native breadth without dropping into a manual FFI layer.

__Trait-first scalar API.__
`Type::operation(&a, &b)` stays compact and predictable.
__Allocator-aware tensors.__
`Tensor`, `DotsPackedMatrix`, and `MaxSimPackedMatrix` can use custom allocators.
__Storage-first low precision.__
`f16`, `bf16`, fp8, fp6, and packed integer wrappers are first-class types.
__Matrix kernels with explicit contracts.__
Packed and symmetric kernels validate shapes and row contiguity.
__No hidden thread pool.__
Parallel helpers remain host-controlled.
__Fork Union support.__
The `parallel` feature is the intended native orchestration layer.

## Ecosystem Comparison

| Feature                      | NumKong                         | [nalgebra][nalgebra]           | [ndarray][ndarray]                |
| :--------------------------- | :------------------------------ | :----------------------------- | :-------------------------------- |
| Operation families           | beyond linear algebra ¹         | linear algebra, decompositions | n-dimensional arithmetic          |
| Precision                    | sub-byte to Float64 ²           | Float32 and Float64 only ³     | Float32 and Float64 only ³        |
| Runtime SIMD dispatch        | per call ⁴                      | none                           | none                              |
| Packed matrix, GEMM-like     | pack once, reuse across batches | matmul, no packing             | `dot`, no packing                 |
| Symmetric kernels, SYRK-like | skips duplicate pairs ⁵         | no duplicate-pair skipping     | no duplicate-pair skipping        |
| Memory model                 | caller-owned ⁶                  | heap matrices, custom storage  | heap arrays, no custom allocators |
| Host-side parallelism        | reusable `ThreadPool` ⁷         | Rayon, optionally              | Rayon, optionally                 |

> ¹ Dots, distances, binary, probability, geospatial, curved, shapes, alignments, sparse, MaxSim, attention, elementwise, reductions, casts and trigonometry.
> ² BFloat16 through sub-byte types widen automatically, and sums are Kahan-compensated.
> ³ No widening, at standard accuracy.
> ⁴ The highest capability the CPU runs and the build holds, across x86, Arm, RISC-V, Power and LoongArch.
> ⁵ Up to 2x faster for self-distances.
> ⁶ `Tensor` and `DotsPackedMatrix` take custom allocators.
> ⁷ Partitioning rows, with no hidden threads.

[nalgebra]: https://github.com/dimforge/nalgebra
[ndarray]: https://github.com/rust-ndarray/ndarray

NumKong validates `f16` and `bf16` interop against the `half` crate in its own test suite.
That lets you move between ecosystem-standard half types and NumKong's kernel-facing wrappers without ambiguity.

## Installation

Minimal:

```toml
[dependencies]
numkong = "8"
```

With host-side parallel helpers:

```toml
[dependencies]
numkong = { version = "8", features = ["parallel", "std"] }
```

## Compilation and Backend Selection

The crate builds the C library through CMake, which probes the compiler for every backend of the target architecture, so the build machine needs CMake 4.3, or 4.4 with CUDA.
All supported backends are compiled into a single binary and selected at runtime.
Setting `NUMKONG_LIBRARY_DIR` to the exact directory holding a `numkong_static` archive CMake already built skips the build and links that archive, which must keep every family and dtype, as the SDK reads a left-out kernel as a miss. For Visual Studio build trees, include the configuration directory, such as `build_msvc2026_x64/Release`. Cargo-managed builds use CMake's install target and link from its installed `lib` directory.

The two CPU features are `std`, which enables standard library support, and `parallel`, which adds host-side orchestration via ForkUnion and implies `std`.

The `cuda`, `rocm` and `metal` features add the NVIDIA, AMD and Apple GPU kernels, imply `std`, and may be combined.
The first two need `nvcc` or `hipcc` on the build machine, and the binary then links `libcudart` or `libamdhip64` from the toolkit CMake found.
Metal compiles its kernels on the device at first use, and the binary links the Metal framework.

```toml
[dependencies]
numkong = { version = "8", features = ["cuda"] }
```

Backend selection follows the target architecture.
ARM gets NEON, SVE, and SME, with SME available on Linux, FreeBSD, and macOS.
x86-64 gets Haswell (AVX2), Skylake/Ice Lake/Sapphire Rapids AVX-512 variants, and AMX on Linux and Windows only.
RISC-V gets RVV backends on Linux and FreeBSD.
Power gets POWER9 VSX and POWER10 MMA, and LoongArch gets LASX, only when the C compiler `build.rs` drives is GCC 15 or newer.
WebAssembly gets the one SIMD capability the Rust target declares, as the next section shows.
A backend the compiler cannot build is left out, and `NUMKONG_MARCH=native` tunes the scaffolding for the build host, as described in [CONTRIBUTING.md](../CONTRIBUTING.md#target-baseline-policy).

### WebAssembly

An engine validates a WebAssembly module whole, so the crate compiles one SIMD capability, the one the Rust target declares: `v128relaxed` under `-C target-feature=+relaxed-simd`, `v128` under `+simd128`, and the serial kernels alone without either, for engines that lack SIMD.
A target declaring neither fails the build, rather than quietly falling back to the serial kernels.
`build.rs` passes that capability to CMake as `NUMKONG_MARCH`, beside the toolchain the target needs:

| Rust target                                        | CMake toolchain                             | Needs                            |
| :------------------------------------------------- | :------------------------------------------ | :------------------------------- |
| `wasm32-wasip1`, `wasm32-wasip2`                   | `cmake/toolchain-wasm32-wasi.cmake`         | `WASI_SDK_PATH`, or `~/wasi-sdk` |
| `wasm32-wasip1-threads`                            | `cmake/toolchain-wasm32-wasi-threads.cmake` | `WASI_SDK_PATH`, or `~/wasi-sdk` |
| `wasm32-unknown-emscripten`                        | `cmake/toolchain-wasm32-emscripten.cmake`   | `EMSDK`                          |
| `wasm32-unknown-unknown`, `wasm64-unknown-unknown` | none, as the library needs no libc          | a Clang with WebAssembly         |

```sh
RUSTFLAGS="-C target-feature=+relaxed-simd" cargo build --target wasm32-wasip1
```

## Runtime Dispatch

`Capabilities` answers for the CPU and each GPU group through its associated functions, and `Capabilities::configure_thread_cpu` enables CPU-specific acceleration features such as Intel AMX.
It must be called once per thread before using AMX operations.

```rust
use numkong::{Capabilities, Capability};

let enabled = Capabilities::enabled_cpu();
enabled.configure_thread_cpu().unwrap();

println!("dispatching to {enabled}"); // like "serial,neon,neonhalf"
if enabled.contains(Capability::SapphireAMX) {
    println!("AMX enabled");
}

for ordinal in 0..Capabilities::count_devices_cuda().unwrap() {
    println!("CUDA device {ordinal} runs {}", Capabilities::enabled_cuda(ordinal).unwrap()); // like "cuda,ampere,hopper"
}
```

Each group reports a `Capabilities` set of `Capability` bits along two independent axes, plus the set dispatch uses:

- `detected_cpu()`, `detected_cuda(ordinal)` and their ROCm and Metal kin: what the device can execute, from CPUID or HWCAP on the CPU and from the runtime on a GPU
- `compiled_cpu()`, `compiled_cuda(ordinal)` and their kin: what this binary contains, from the probes at build time, and on a GPU only the code that one device runs
- `enabled_cpu()`, `enabled_cuda(ordinal)` and their kin: what dispatch runs within, i.e. both axes at once

Reach for the `enabled_` ones unless you specifically mean one of the raw axes.
`detected_cpu()` describes the machine and says nothing about whether a kernel was compiled in, so a build whose ISA probes failed still reports your CPU's full feature set while containing no SIMD kernels at all.
The crate keeps no process state: every CPU kernel call passes `Capabilities::CPUS`, and the library clamps it to the CPU capabilities it settles as it loads.
GPU kernels accept buffers the device can reach, which the runtime checks per call.
The type of a stream names its vendor: `CPUStream`, `CUDAStream`, `HIPStream` and `MetalStream` are `Stream<V>` over the vendors `CPU`, `CUDA`, `HIP` and `Metal`.
`CUDAStream::new(ordinal)` makes a stream on a device and dispatches with the capabilities enabled there, `CPUStream::default()` names the CPU, and `stream.synchronize()` waits for it.
The unsafe `CUDAStream::adopt(ordinal, handle)` borrows a stream you made on a device, with the capabilities enabled there, and `from_raw(capabilities, handle)` takes the capabilities from you.
Either borrows the vendor's default stream when the handle is null.
Nine allocators, each made from a stream of its own vendor, name the vendor and the kind of their memory.

- `CUDAUnifiedAllocator`, `HIPUnifiedAllocator` and `MetalUnifiedAllocator` back containers the host and that stream's device both address.
- `CUDAPinnedAllocator`, `HIPPinnedAllocator` and `MetalPinnedAllocator` back host containers that device copies without staging.
- `CUDADeviceAllocator`, `HIPDeviceAllocator` and `MetalDeviceAllocator` back packs only the device addresses, and no `Tensor` or `Vector`.

The unsafe `scope.memory_copy(target, source, bytes)` queues a byte copy between such blocks behind the stream's work, and the CPU copies at once.
`stream.scope(|scope| ...)` runs the safe `_on` verbs, each queueing on that stream with its capabilities, and joins it before anything they borrow is released.

Call `configure_thread_cpu` at the start of every thread that will use AMX operations.
In a thread-pool setting, each worker thread needs its own call.
The function is idempotent and cheap to call more than once on the same thread.

## Core Traits

The crate root re-exports the main metric families:

- `Dot`, `VDot`, `Angular`, `SqEuclidean`, `Euclidean`
- `Hamming`, `Jaccard`
- `KullbackLeibler`, `JensenShannon`
- `SqEuclideans3D`
- `Bilinear`, `Mahalanobis`
- `Moments`, `MinMax`
- `Scale`, `Add`, `Blend`, `FMA`

The standard call shape is:

```rust
use numkong::{Dot, JensenShannon, Jaccard, u1x8};

let a = [1.0_f32, 2.0, 3.0];
let b = [4.0_f32, 5.0, 6.0];
let dot = f32::dot(&a, &b).unwrap();

let bits_a = [u1x8(0b11110000), u1x8(0b00001111)];
let bits_b = [u1x8(0b11110000), u1x8(0b11110000)];
let jaccard = u1x8::jaccard(&bits_a, &bits_b).unwrap();

let p = [0.2_f32, 0.3, 0.5];
let q = [0.1_f32, 0.3, 0.6];
let jensenshannon = f32::jensenshannon(&p, &q).unwrap();

println!("{dot} {jaccard} {jensenshannon}");
```

Every slice kernel returns a `Result`, failing with `Status::UnexpectedDimensions` when operand lengths differ and with the kernel's own `Status` when it refuses its operands.
The one `Error` of the crate pairs that `status` with a static `message`, empty when the library itself reported the failure, and implements `core::error::Error` also without `std`.
`MinMax` returns `Ok(None)` for an all-NaN input, which is an empty result rather than a failure.

## Dot Products

Dot products span real, complex, quantized, and packed storage types.

```rust
use numkong::{Dot, VDot, f32c};

let a = [f32c { re: 1.0, im: 2.0 }, f32c { re: 3.0, im: 4.0 }];
let b = [f32c { re: 5.0, im: 6.0 }, f32c { re: 7.0, im: 8.0 }];

let dot = f32c::dot(&a, &b).unwrap();
let vdot = f32c::vdot(&a, &b).unwrap(); // like numpy.vdot, conjugated

println!("{dot:?} {vdot:?}");
```

## Dense Distances

The dense spatial family covers `sqeuclidean`, `euclidean`, and `angular`.
The main value over naive loops is the combination of SIMD and safer accumulation policy.

```rust
use numkong::Euclidean;

let a = [1_i8, 2, 3, 4];
let b = [4_i8, 3, 2, 1];

let distance = i8::euclidean(&a, &b).unwrap(); // widened output, not int8
println!("{distance}");
```

`e2m1x2` and `u1x8` implement only `SqEuclidean`.
Block-scaled formats implement `Dot` and all three distances too, over tensors, spans or views that carry their codes and scales together:

```rust
use numkong::{Angular, NVFP4, CastToBlockScaledOps, Tensor};

let a = Tensor::<f32>::full(&[64], 1.0).unwrap().cast_to_block_scaled::<NVFP4>().unwrap();
let b = Tensor::<f32>::full(&[64], 2.0).unwrap().cast_to_block_scaled::<NVFP4>().unwrap();
let distance = NVFP4::angular(&a, &b).unwrap();
```

## Scalar Types

The scalar wrappers are storage-first types.
They are not decorative aliases over `f32`.

| Type   | Layout        | Bytes |        Range | Inf | NaN |
| :----- | :------------ | ----: | -----------: | :-: | :-: |
| `f16`  | 1+5+10        |     2 |       ±65504 | yes | yes |
| `bf16` | 1+8+7         |     2 |    ±3.4×10³⁸ | yes | yes |
| `e4m3` | 1+4+3         |     1 |         ±448 | no  | yes |
| `e5m2` | 1+5+2         |     1 |       ±57344 | yes | yes |
| `e2m3` | 1+2+3 (6 bit) |     1 |         ±7.5 | no  | no  |
| `e3m2` | 1+3+2 (6 bit) |     1 |          ±28 | no  | no  |
| `u1x8` | 8 packed bits |     1 |  0–1 per bit |  …  |  …  |
| `u4x2` | 2×4-bit uint  |     1 | 0–15 per nib |  …  |  …  |
| `i4x2` | 2×4-bit int   |     1 | −8–7 per nib |  …  |  …  |

The trait hierarchy documents intent:

- `PlainDType` — raw storable element type.
- `NumberLike` — adds numeric conversion and ordering.
- `FloatConvertible` — adds unpacking and float-domain conversion.

The output type is intentionally wider than the storage type for many operations.
For example, `i8::dot` returns `i32`.
`f32::dot` returns a wider accumulator type.
Moments reductions widen even more aggressively.

## Set Similarity

Packed-binary metrics work on packed words instead of boolean slices.
That is the right model once the workload is "semantic hash" rather than "array of booleans".

```rust
use numkong::{Dot, Hamming, Jaccard, u1x8};

let a = [u1x8(0b10101010), u1x8(0b11110000)];
let b = [u1x8(0b10101110), u1x8(0b11000000)];
let hamming = u1x8::hamming(&a, &b).unwrap();
let jaccard = u1x8::jaccard(&a, &b).unwrap();
let overlap = u1x8::dot(&a, &b).unwrap(); // set bits in common
```

`Dot` on `u1x8` is the intersection count Jaccard normalises, so a ranking pass can skip the division.

Integer set Jaccard works on sorted arrays of integer identifiers.

```rust
let set_a = [1_u32, 3, 5, 7, 9];
let set_b = [3_u32, 5, 8, 9, 10];
let jaccard_sets = u32::jaccard(&set_a, &set_b).unwrap();
assert!(jaccard_sets > 0.0 && jaccard_sets < 1.0); // |A ∩ B| / |A ∪ B|
```

## Probability Metrics

Kullback-Leibler divergence depends on which distribution comes first, while Jensen-Shannon does not, as the asserts check:

```rust
use numkong::{JensenShannon, KullbackLeibler};

let p = [0.2_f32, 0.3, 0.5];
let q = [0.1_f32, 0.3, 0.6];
let kl_forward = f32::kullbackleibler(&p, &q).unwrap();
let kl_reverse = f32::kullbackleibler(&q, &p).unwrap();
assert!(kl_forward != kl_reverse); // Kullback-Leibler is asymmetric

let js_forward = f32::jensenshannon(&p, &q).unwrap();
let js_reverse = f32::jensenshannon(&q, &p).unwrap();
assert!((js_forward - js_reverse).abs() < 1e-6, "Jensen-Shannon is symmetric");
```

## Geospatial Metrics

Inputs are latitudes and longitudes in radians.
Outputs are meters.

`HaversinesPackedMatrix` and `VincentysPackedMatrix` pack a set of points once each.
Their methods score every point of one set, the rows, against every point of another, the columns, into a caller's row-major slice of __rows × columns__ entries.

```rust
use numkong::{HaversinesPackedMatrix, TensorSpan, VincentysPackedMatrix};

// Statue of Liberty (40.6892°N, 74.0445°W) → Big Ben (51.5007°N, 0.1246°W)
let liberty_latitudes = [0.7101605100_f64];
let liberty_longitudes = [-1.2923203180_f64];
let big_ben_latitudes = [0.8988567821_f64];
let big_ben_longitudes = [-0.0021746802_f64];
let mut distance = [0.0_f64; 1];

let liberty = VincentysPackedMatrix::new(&liberty_latitudes, &liberty_longitudes).unwrap();
let big_ben = VincentysPackedMatrix::new(&big_ben_latitudes, &big_ben_longitudes).unwrap();
let mut distances = TensorSpan::<f64>::from_slice(&mut distance, &[1, 1]).unwrap();
liberty.vincentys_packed_into(&big_ben, &mut distances).unwrap(); // ≈ 5,589,857 m (ellipsoidal, baseline)

let liberty = HaversinesPackedMatrix::new(&liberty_latitudes, &liberty_longitudes).unwrap();
let big_ben = HaversinesPackedMatrix::new(&big_ben_latitudes, &big_ben_longitudes).unwrap();
liberty.haversines_packed_into(&big_ben, &mut distances).unwrap(); // ≈ 5,574,848 m (spherical, ~15 km less)
```

Haversine uses the IUGG mean radius of 6,371,008.8 m, and Vincenty the WGS-84 ellipsoid.
`SqEuclideans3D` scores `[x, y, z]` points the same way, with no packing.
`i32` coordinates, like Earth-fixed centimeters, give exact `u64` squares, and `f64` ones give `f64`.

```rust
use numkong::SqEuclideans3D;

let satellites = [[637_813_700_i32, 0, 0], [0, 637_813_700, 0]];
let stations = [[-637_813_700_i32, 0, 0], [0, 0, 637_813_700], [637_813_600, 0, 0]];
let mut squares = [0_u64; 6];
i32::sqeuclideans3d(&satellites, &stations, &mut squares).unwrap();
assert_eq!(squares[2], 10_000); // a meter apart
```

`haversines_packed_into_on` and `vincentys_packed_into_on` queue on a `Stream::scope`, as the shapes verbs do, on CUDA and ROCm.
Every capability reads the packs `new_in` writes, so `new_in` with a `CUDAUnifiedAllocator` places them for a GPU.
The results matrix names both point counts, so no verb reads a pack before launching, and `shape()?` or `shape_on(&stream)?` reads one on demand.
`assign` repacks in place, and `reserve` pre-grows a pack for the points and capabilities that will pack.
`new_on` packs on a stream's device instead, and `pack_size` takes the capabilities the pack is sized for.

## Curved Metrics

Curved-space kernels combine vectors with an extra metric tensor or covariance inverse.

```rust
use numkong::{Bilinear, Mahalanobis, f32c};

// Complex bilinear form: aᴴ M b
let a = [f32c { re: 1.0, im: 0.0 }; 16];
let b = [f32c { re: 0.0, im: 1.0 }; 16];
let metric = [f32c { re: 1.0, im: 0.0 }; 16 * 16];
let bilinear = f32c::bilinear(&a, &b, &metric).unwrap();

// Real Mahalanobis distance: √((a−b)ᵀ M⁻¹ (a−b))
let x = [1.0_f32; 32];
let y = [2.0_f32; 32];
let mut inv_cov = vec![0.0_f32; 32 * 32];
for i in 0..32 { inv_cov[i * 32 + i] = 1.0; } // identity matrix
let distance = f32::mahalanobis(&x, &y, &inv_cov).unwrap();
```

## Tensors and Views

The container model is unusual enough that it needs direct documentation.

- `Vector<T>` owns one-dimensional storage.
- `VectorView<'a, T>` is an immutable borrowed view.
- `VectorSpan<'a, T>` is a mutable borrowed view.
- `Tensor<T, A, MAX_RANK>` owns N-dimensional storage and can use a custom allocator.
- `TensorView` and `TensorSpan` are the borrowed forms.
- `Matrix<T>` is a rank-2 alias over `Tensor<T, _, 2>`.

Import `numkong::prelude::*` to use the same operations on owned tensors, views and spans.
For two contiguous vectors of equal length, `a.dot(&b)` returns the widened scalar product.
A stepped or reversed view gives `Status::UnexpectedDimensions` so callers can decide whether to materialize a contiguous copy.

`Tensor` and `DotsPackedMatrix` are generic over `core::alloc::Allocator` and default to `numkong::Global`, which forwards to the system heap.
Views and spans borrow their owner's allocator, and every allocating operation, like `view.sin()` or `view.dots_packed(&packed)`, allocates its result through a clone of its first operand's allocator.
An arena that is not `Clone` works by reference, as `&Arena`, and views over foreign memory report `Global`.
Owned allocations start on `DEFAULT_ALIGNMENT`, the C library's boundary: 128 bytes on Arm and x86, 64 on WASM, 256 on IBM Z.
That does _not_ mean callers must align their source buffers manually.
It means owned outputs and packed payloads are allocated in a SIMD-friendly way when the crate owns them.

Owned containers are fixed-capacity resizable.
`capacity()` reports the allocated storage-value ceiling.
`resize()` reshapes within that ceiling without moving storage, so an outstanding `as_slice`/`view`/`span` is never invalidated — the borrow checker rejects a `&mut self` resize while any borrow is alive, so this is enforced at compile time.
`reserve()` is the explicit opt-in that may reallocate and move storage to grow, and `clear()` empties the logical shape while keeping capacity.
`BlockScaledTensor` resizes its packed elements and per-block scales in lockstep.

```rust
use numkong::{RangeStep, SliceRange, Tensor};

let t = Tensor::<f32>::from_slice(&[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], &[3, 3]).unwrap();

let col = t.slice((.., 1_usize)).unwrap();                  // t[:, 1]  — column 1
let rows = t.slice((0..2_usize, ..)).unwrap();              // t[0:2, :] — first two rows
let tail = t.slice((-2_isize.., ..)).unwrap();              // t[-2:, :] — last two rows
let neg = t.slice((.., -2..-1_isize)).unwrap();             // t[:, -2:-1]
let step = t.slice((.., RangeStep::new(0, 3, 2))).unwrap(); // t[:, ::2]

// Explicit &[SliceRange] syntax also works
let col = t.slice(&[SliceRange::full(), SliceRange::index(1)]).unwrap();
```

Tuple elements implement `SliceArg` — each monomorphized with zero runtime dispatch:

| Rust syntax                     | Meaning                                |
| :------------------------------ | :------------------------------------- |
| `..`                            | all                                    |
| `0_usize` / `-1_isize`          | single index (negative wraps from end) |
| `1..4_usize` / `-3..-1_isize`   | half-open range                        |
| `..3_usize` / `..-1_isize`      | from start                             |
| `1_usize..` / `-2_isize..`      | to end                                 |
| `0..=2_usize` / `-3..=-1_isize` | inclusive range                        |
| `RangeStep::new(0, 6, 2)`       | stepped (no Rust literal)              |

Integer literals default to `i32` — use `_usize` / `_isize` suffixes.
Negative `isize` values wrap from the dimension end, like Python.

Iteration works at the logical-dimension level.
For sub-byte types like `i4x2`, iteration yields one item per dimension, so a 6-dimension vector stored in 3 bytes yields 6 items.
Immutable iterators (`iter()`) yield `DimensionRef<T>`, which dereferences to `T::DimensionScalar`.
Mutable iterators (`iter_mut()`) yield `DimensionMut<T>`, which writes back on drop — the only way to mutate individual nibbles or bits.

```rust
use numkong::{Vector, i4x2};

let mut nibbles = Vector::<i4x2>::zeros(4).unwrap();
for (i, mut dim) in nibbles.iter_mut().enumerate() {
    *dim = i as i8;
}
assert_eq!(nibbles.get(0_usize).unwrap(), 0);
assert_eq!(nibbles.get(3_usize).unwrap(), 3);
```

Vectors and tensors can be converted between each other without copying:

```rust
use numkong::{Vector, Tensor};

let v = Vector::<f32>::from_scalars(&[1.0, 2.0, 3.0]).unwrap();
let t: Tensor<f32, _, 8> = v.into_tensor().unwrap();
assert_eq!(t.shape(), &[3]);
let v2 = t.into_vector().unwrap();
assert_eq!(v2.dims(), 3);
```

The main layout rules are:

- General slicing and transposition are supported by views.
- Elementwise and many reduction kernels accept strided views.
- Matrix-style kernels require rank-2 inputs with contiguous rows.
- A tensor can be non-contiguous overall and still have contiguous rows.
- Some reductions have SIMD kernels for strided lanes.
- Some backends still fall back depending on alignment and dtype.

Sub-byte types (`i4x2`, `u4x2`, `u1x8`) use logical shapes.
A shape of `[8]` for `i4x2` means 8 nibbles (stored in 4 bytes), not 8 bytes.
The innermost extent counts dimensions, a multiple of the values per byte: 2 for nibble types, 8 for bit types.
Transpose and reshape are not supported for sub-byte types — they return `Status::Unsupported`.

## Elementwise and Reductions

Elementwise kernels live on tensors and views.
They are not a promise that every arbitrary strided view gets the same SIMD path on every backend.

```rust
use numkong::Tensor;

let a = Tensor::<f32>::from_slice(&[1.0, 2.0, 3.0, 4.0], &[2, 2]).unwrap();
let b = Tensor::<f32>::full(&[2, 2], 2.0).unwrap();

let blended = a.view().blend(&b.view(), 0.25, 0.75).unwrap();
let sines = blended.sin().unwrap();

assert_eq!(sines.shape(), &[2, 2]);
```

The `_inplace` methods update a tensor in its own storage and report a kernel failure:

```rust
use numkong::Tensor;

let mut t = Tensor::<f32>::full(&[4], 1.0).unwrap();
t.add_scalar_inplace(10.0).unwrap();
t.sub_scalar_inplace(0.5).unwrap();
t.mul_scalar_inplace(2.0).unwrap();
```

Pass the scope last to queue a slice operation such as `f32::scale_on` or `f32::moments_on`, or a tensor operation such as `bf16::rmsnorm_on`.
A GPU kernel reads the coefficients on the device too, so `alpha` and `beta` come by reference, and the reductions write into the caller's outputs rather than returning them.
Metal has no `f64` kernels, no `f32` moments and no scale, blend or FMA of 32-bit and wider integers, so those verbs fail on it with `Status::MissingKernel`, as C reports.

```rust
use numkong::{CUDAStream, CUDAUnifiedAllocator, Scale};

let stream = CUDAStream::new(0)?;
let unified = CUDAUnifiedAllocator::new(&stream)?;
let (mut x, mut y, mut coefficients) = (Vec::new_in(unified), Vec::new_in(unified), Vec::new_in(unified));
x.resize(4096, 1.0_f32);
y.resize(4096, 0.0_f32);
coefficients.extend([2.0_f32, 0.5]);
stream.scope(|scope| f32::scale_on(&x, &coefficients[0], &coefficients[1], &mut y, scope))?;
```

## Trigonometry

The trigonometric kernels share the tensor and view surface.
They are useful both directly and as a sanity check that the container path is not just about matrix kernels.

```rust
use numkong::Tensor;

let a = Tensor::<f32>::from_slice(&[0.0, 1.0, 2.0, 3.0], &[2, 2]).unwrap();
let c = a.cos().unwrap();
let s = a.sin().unwrap();

assert_eq!(c.shape(), &[2, 2]);
assert_eq!(s.shape(), &[2, 2]);
```

## Moments Reductions

Moments reductions return both sum and sum-of-squares.
That is the right building block for norms and variance-like workflows.

```rust
use numkong::{MomentsOps, Tensor};

let narrow = Tensor::<u8>::full(&[1024], 255).unwrap();
let (sum, sumsq) = narrow.moments().unwrap();

assert!(sum > 255);      // a naive u8 accumulation would overflow immediately
assert!(sumsq > 255u64); // same for sum-of-squares
```

The input type determines the widened return types of `sum()` and `moments()`.
Use `sum_axis_into(axis, keep_dims, &mut sums)` or `norm_axis_into(axis, keep_dims, &mut norms)` to reuse strided outputs.
Each lane writes its result directly into the destination without allocating a temporary tensor.

## Min/Max Reductions

Min/max reductions return a `MinMaxResult` with both the value and its flat index:

```rust
use numkong::Tensor;

let t = Tensor::<f32>::from_slice(&[
    3.0, 0.0, 7.0,
    1.0, 2.0, 5.0,
    4.0, -1.0, 6.0,
], &[3, 3]).unwrap();

let second_column = t.slice((.., 1_usize)).unwrap();  // t[:, 1]
let idx = second_column.argmin().unwrap();

assert_eq!(idx, 2);
```

## Sparse Operations

Sparse helpers cover both sorted-index intersection and weighted sparse dot products.

```rust
use numkong::{SparseIntersect, SparseDot};

let a_idx = [1_u32, 3, 5, 7];
let b_idx = [3_u32, 4, 5, 8];
let count = u32::sparse_intersect(&a_idx, &b_idx).unwrap();
assert_eq!(count, 2); // indices 3 and 5

let a_weights = [1.0_f32, 2.0, 3.0, 4.0];
let b_weights = [5.0_f32, 6.0, 7.0, 8.0];
let dot = u32::sparse_dot(&a_idx, &b_idx, &a_weights, &b_weights).unwrap();
assert!(dot > 0.0); // weighted dot over shared indices
```

## Matrix Kernels

Packed kernels are the main "matrix throughput" path in the crate.
They are `GEMM`-like in workload shape.
They are not a thin BLAS clone.

```rust
use numkong::{DotsPackedMatrix, Tensor};

let a = Tensor::<f32>::full(&[1024, 512], 1.0).unwrap();
let b = Tensor::<f32>::full(&[256, 512], 1.0).unwrap();

let b_packed = DotsPackedMatrix::new(&b).unwrap();
assert_eq!(b_packed.shape().unwrap().columns, 256);
let c = a.dots_packed(&b_packed).unwrap();

assert_eq!(c.shape(), &[1024, 256]);
```

The useful economics are:

- pack `B` once
- reuse it across many `A` batches
- convert or pad once during packing instead of on every multiply
- reuse precomputed norms for `angulars_packed` and `euclideans_packed`

The crate checks row contiguity because these kernels assume contiguous rows.
Caller-side source alignment is not required.
The owned packed buffer handles its own aligned allocation internally.

For training C = A × Bᵀ, `DotsPackedMatrix::new_transposed(&b)` packs Bᵀ, without a copy for `bf16`, `f16` and `f32`.
dA is `dots_packed` of dC, narrowed to the dtype of A, against that pack, and `dots_packed_gradients` writes dB in `f32` for `bf16` and `f16` inputs.

```rust
use numkong::{DotsPackedMatrix, Tensor, bf16};

let a = Tensor::<bf16>::full(&[64, 512], bf16::from_f32(1.0)).unwrap();
let b = Tensor::<bf16>::full(&[256, 512], bf16::from_f32(1.0)).unwrap();
let c_gradient = Tensor::<f32>::full(&[64, 256], 1.0).unwrap();

let b_transposed = DotsPackedMatrix::new_transposed(&b).unwrap();
let a_gradient = c_gradient.cast::<bf16>().unwrap().dots_packed(&b_transposed).unwrap();
let b_gradient = a.dots_packed_gradients(&c_gradient).unwrap();
assert_eq!(a_gradient.shape(), &[64, 512]);
assert_eq!(b_gradient.shape(), &[256, 512]);
```

`DotsPackedMatrix::new_in` takes any of the nine allocators, packs in the layout of its stream's device and waits for it.
The type of the pack then names that vendor, as in `DotsPackedMatrix<f32, CUDADeviceAllocator<'_>>`, and a verb of another vendor refuses to compile with it: a pack on the heap on a GPU's stream, or a pack in unified memory on the CPU.
Two devices of one vendor can differ too, so a verb on a stream of other capabilities than the pack's returns `Status::MissingKernel`.
An allocator of your own holds these packs once it implements `StreamAllocator`, with `CPU` as its vendor and the stream of `Global` for one on the heap.
`dots_packed_into_on`, `angulars_packed_into_on` and `euclideans_packed_into_on` queue on a `Stream::scope`, as the shapes verbs do, in a `workspace` the device reaches.
`Dots::dots_packed_workspace` and its kin size it, and an empty one is enough where they ask for none, as on the CPU.
`assign` repacks in place, so a loop over operands of one shape allocates only on its first pack.
Read a pack's columns and depth with `shape()?`, which waits for the writes of its stream.
Products, distances and attention never read the packed header before launch: the query and output views name every dimension, and the CPU kernels check them against the header.
`AttentionPackedMatrix::new_in` and `assign` follow the same rules for a ragged key/value cache.
Import `AttentionPackedOps` to call `queries.attention_packed(&cache, kv_heads, depth, &offsets, None, usize::MAX, 0)` for causal attention, naming the K/V heads and depth the cache was packed with.
Use `queries.attention_packed_into(&cache, kv_heads, depth, &offsets, None, usize::MAX, 0, &mut output)` to reuse an `f32` tensor of the query shape.
For a device pack, call `attention_packed_into_on` with the same arguments followed by the scope and keep offsets and append counts accessible to both the host and device.
`append` and `append_on` take the depth too and write new rows into the spare rows of each segment's slot, so a decoding cache grows without a repack.
`append` waits for the stream of the cache's allocator, and `append_on` queues on a scope.
A full slot drops excess rows and reports `Status::UnexpectedDimensions` on the next shape inspection.
Use `tokens()?` to count stored rows after a clipped append.
`pack_size` of both packs takes the capabilities that will pack, `reserve` those of the allocator's stream, and the attention ones the slot boundaries too, as every pack spans its slots' spare rows.
The unsafe `from_packed_bytes_in` adopts bytes packed for the device of its allocator's stream, and the unsafe `peek_shape` takes the capabilities that packed them.
`attention_rope_on` rotates on a `Stream::scope`.

```rust
use numkong::{CUDADeviceAllocator, CUDAStream, CUDAUnifiedAllocator, Dots, DotsPackedMatrix, DotsPackedOps, Tensor};

let stream = CUDAStream::new(0)?;
let unified = CUDAUnifiedAllocator::new(&stream)?;
let a = Tensor::<f32, _>::full_in(&[1024, 512], 1.0, unified)?;
let b = Tensor::<f32, _>::full_in(&[256, 512], 1.0, unified)?;

let b_packed = DotsPackedMatrix::new_in(&b, CUDADeviceAllocator::new(&stream)?)?;
let mut c = Tensor::<f64, _>::full_in(&[1024, 256], 0.0, unified)?;
let mut workspace = Vec::new_in(unified);
workspace.resize(f32::dots_packed_workspace(1024, 256, 512, &stream)?.device.fastest_bytes, 0_u8);
stream.scope(|scope| a.dots_packed_into_on(&b_packed, &mut c, &mut workspace, scope))?;
```

## Symmetric Kernels

Symmetric kernels are for self-similarity and self-distance.
They are `SYRK`-like in shape.
They avoid duplicate `(i, j)` and `(j, i)` work.

```rust
use numkong::Tensor;

let vectors = Tensor::<f32>::full(&[100, 768], 1.0).unwrap();
let gram = vectors.view().dots_symmetric().unwrap();

assert_eq!(gram.shape(), &[100, 100]);
```

`dots_symmetric_into_on`, `angulars_symmetric_into_on` and `euclideans_symmetric_into_on` queue the same work on a `Stream::scope`, with no pack to match, in the workspace `Dots::dots_symmetric_workspace` and its kin size.

This family is also where row-window partitioning becomes the natural parallel model.
That is structurally different from packed `GEMM`-style work against a shared packed RHS.

## MaxSim

MaxSim is the late-interaction primitive used by systems such as [ColBERT](https://arxiv.org/abs/2004.12832).
It is not "just another matrix multiply".

```rust
use numkong::{MaxSimPackedMatrix, MaxSimPackedShape, Tensor};

let queries = Tensor::<f32>::full(&[4, 16], 1.0).unwrap();
let docs = Tensor::<f32>::full(&[8, 16], 1.0).unwrap();

let queries_packed = MaxSimPackedMatrix::new(&queries).unwrap();
let docs_packed = MaxSimPackedMatrix::new(&docs).unwrap();
assert_eq!(queries_packed.shape().unwrap(), MaxSimPackedShape { vectors: 4, depth: 16 });
let score = queries_packed.maxsim_packed(&docs_packed).unwrap();

assert!(score.is_finite());
```

## Many-to-Many Shape Distances

`ShapesPackedMatrix` packs point clouds of any sizes once each, centered and rotated onto their principal axes.
The clouds arrive end to end as `[T; 3]` points, cut by `offsets`, which holds one more entry than there are clouds, rising from 0 to the number of points.
`assign` and `assign_normalized` repack into the buffer a matrix already owns, reallocating only when it must grow.
A matrix owns a host block, from which `clouds()` and `pose(i)?` read the sizes and the pose of cloud `i` once the pack's stream joins, and a device block that [kernels read](../include/numkong/shapes/README.md#packing).
Its methods score every cloud of one set against every cloud of another into caller-provided slices.
Distances are `f32` for `f16` clouds and `f64` for the others, and the optional rotations are row-major `[f32; 9]` matrices taking each column cloud onto each row cloud.
On equal sizes, Wasserstein-Procrustes is at most the Kabsch RMSD of a known correspondence, and equals it when that correspondence is an optimal plan.

```rust
use numkong::ShapesPackedMatrix;

let tetrahedron = [[0.0_f32, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 3.0]];
let triangle = [[1.0_f32, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

let rows = ShapesPackedMatrix::new(&tetrahedron, &[0, 4]).unwrap();
let both = [&tetrahedron[..], &triangle[..]].concat(); // clouds end to end, cut by offsets
let columns = ShapesPackedMatrix::new(&both, &[0, 4, 7]).unwrap();

let mut distances = [0.0_f64; 2];
let mut rotations = [[0.0_f32; 9]; 2];
rows.wassersteinprocrustes_packed_into(&columns, &mut distances, Some(&mut rotations)).unwrap();
assert!(distances[0] < 1e-6);

rows.chamfers_packed_into(&columns, &mut distances, None, f64::INFINITY).unwrap();
assert_eq!((columns.clouds(), columns.pose(1).unwrap().points), (2, 3));

let mut unpacked = [[0.0_f32; 3]; 3];
columns.unpack(1, &mut unpacked).unwrap(); // the inverse of packing, within one rounding
assert!(unpacked.iter().flatten().zip(triangle.iter().flatten()).all(|(a, b)| (a - b).abs() < 1e-6));

let grown = tetrahedron.map(|point| point.map(|value| value * 3.7 + 1.0));
let similar = ShapesPackedMatrix::new_normalized(&grown, &[0, 4]).unwrap();
let normalized = ShapesPackedMatrix::new_normalized(&tetrahedron, &[0, 4]).unwrap();
normalized.wassersteinprocrustes_packed_into(&similar, &mut distances[..1], None).unwrap();
assert!(distances[0] < 1e-6 && similar.pose(0).unwrap().scale > 3.0 * normalized.pose(0).unwrap().scale);
```

`ShapesPackedMatrix::new_normalized` also divides every cloud by its RMS distance from the centroid, kept as the `scale` of `pose(i)?`, so every kind ignores size as well as pose.
The pack layout is private, and the `points`, `centroid`, `frame`, `spreads` and `max_radius` of `pose(i)?` report the rest of each cloud's pose and bounds.
`unpack(i, &mut points)` writes cloud `i` back interleaved, in its original pose and scale, within one rounding to the cloud type.
Between normalized packs, the rotation also scales by `scale_a / scale_b`, and each kind compares the packed coordinates, so mixing absolute and normalized packs in one call is the caller's choice.

`ShapesPackedMatrix::warpingprocrustes_packed_into` scores every packed chain against every other, finding each pair's warping path and proper rigid fit itself.
The transport kinds, `wassersteinprocrustes_packed_into` and `gromovwassersteins_packed_into`, and `warpingprocrustes_packed_into` allocate their workspace through the row set's allocator for the call.

Every kind has a safe `_into_on` verb, which runs the capabilities of a `Stream::scope` and keeps every borrow until the stream joins.
`new_in` with a `CUDAUnifiedAllocator` packs on the host into a device block the GPU reads as it stands, as every capability reads every pack, and `new_on` packs on the device of a stream.
The scoped methods use caller-provided `results` and `workspace` buffers and return `Status::DeviceMemoryMismatch` if the device cannot reach them.

```rust
use numkong::{CUDAStream, CUDAUnifiedAllocator, Shapes, ShapesPackedMatrix, f16};

let stream = CUDAStream::new(0)?;
let unified = CUDAUnifiedAllocator::new(&stream)?;
let packs = ShapesPackedMatrix::<f16, _>::new_in(&points, &offsets, unified)?;

let (mut results, mut workspace) = (Vec::new_in(unified), Vec::new_in(unified));
results.resize(packs.clouds() * packs.clouds(), 0.0_f32);
workspace.resize(packs.chamfers_packed_workspace(&packs, &stream)?.device.fastest_bytes, 0_u8);
stream.scope(|scope| packs.chamfers_packed_into_on(&packs, &mut results, None, limit, &mut workspace, scope))?;
```

## Chain Alignments

`Alignments`, implemented for `f64` and `f32`, compares ordered chains, like protein backbones or time series, one pair at a time.
`alignment` is the semiglobal alignment of a similarity matrix with affine gaps, `warping` the dynamic time warping of a cost matrix anchored at both corners, and `superposition` the proper rotation and translation taking the paired points of one chain onto another.
Paths land in the caller's `path_rows` and `path_columns`, each at least `rows + columns` long, and the two dynamic programs take a workspace of the size `alignment_workspace` reports, aligned to `DEFAULT_ALIGNMENT`.
`alignment_workspace` takes the stream whose device runs them, as the GPUs need other workspaces than the CPU.

```rust
use numkong::{Alignments, CPUStream, DEFAULT_ALIGNMENT};

let costs = [0.0_f64, 1.0, 1.0, 0.0];
let bytes = f64::alignment_workspace(2, 2, &CPUStream::default()).unwrap().device.fastest_bytes;
let mut backing = vec![0_u8; bytes + DEFAULT_ALIGNMENT];
let offset = backing.as_ptr().align_offset(DEFAULT_ALIGNMENT);
let (mut rows, mut columns) = ([0_u32; 4], [0_u32; 4]);
let workspace = &mut backing[offset..offset + bytes];
let (count, cost) = f64::warping(&costs, 2, 2, &mut rows, &mut columns, workspace).unwrap();
assert_eq!(count, 2);
assert!(cost.abs() < 1e-12);
```

`superposition` takes both chains as slices of `[f64; 3]` points and the path's rows and columns as its pairs, and returns a `Superposition` holding the rotation, the translation and the RMSD.
`alignment_on`, `warping_on` and `superposition_on` queue on a `Stream::scope` and write the path length, the score and the fit into the caller's memory, which a GPU must reach.
Metal runs only the `f32` kernels, as Apple GPUs have no `f64`.

## Tolerance Comparison

Exact floating-point equality is rarely what you want after arithmetic.
`allclose()` checks every element pair with the formula:

$$
|a - b| \leq \text{atol} + \text{rtol} \cdot |b|
$$

Available on `Vector`, `VectorView`, `VectorSpan`, `Tensor`, `TensorView`, and `TensorSpan`.
For tensors, `allclose` is provided by the `AllCloseOps` trait — import it if calling on a `ReadableTensor` implementor.
Shape mismatch returns `false`.
The scalar helper `is_close` is re-exported at crate root.

```rust
use numkong::{is_close, Vector, Tensor};

// Scalar check
assert!(is_close(1.0, 1.0 + 1e-8, 1e-6, 0.0));

// Vector tolerance check
let a = Vector::<f32>::full(3, 1.0).unwrap();
let b = Vector::<f32>::full(3, 1.0 + 1e-7).unwrap();
assert!(a.allclose(&b, 1e-6, 0.0));

// Tensor tolerance check
let ta = Tensor::<f32>::full(&[2, 3], 1.0).unwrap();
let tb = Tensor::<f32>::full(&[2, 3], 1.0 + 1e-7).unwrap();
assert!(ta.allclose(&tb, 1e-6, 0.0));
```

## Type Casting

The `cast` function performs bulk conversion between contiguous slices.
Any pair of types that implement `CastDType` (all `NumberLike` scalars) can be converted.

```rust
use numkong::{cast, f16, bf16};

let src: Vec<f32> = vec![1.0, 2.0, 3.0];
let mut dst: Vec<f16> = vec![f16::from(0.0_f32); 3];
cast(&src, &mut dst).unwrap();
assert!((dst[0].to_f32() - 1.0).abs() < 0.01);
```

`Tensor`, `TensorView`, and `TensorSpan` expose casting via the `CastOps` trait.
`cast()` allocates a new tensor; `cast_into()` writes into a pre-allocated `TensorSpan`.
Strided and non-contiguous views are supported: the implementation scans strides from the innermost dimension outward to find the longest contiguous tail, then walks the outer dimensions and casts each contiguous block in a single kernel call.

```rust
use numkong::{Tensor, f16};

let src = Tensor::<f32>::full(&[4, 4], 1.0).unwrap();
let mut dst = Tensor::<f16>::zeros(&[4, 4]).unwrap();
src.view().cast_into(&mut dst.span()).unwrap();
```

`numkong::cast_on(&source, &mut dest, scope)` queues the slice conversion on a `Stream::scope`, with both slices in memory the device reaches.

## Parallelism

NumKong does not own a thread pool.
The `parallel` feature adds host-side orchestration helpers via [ForkUnion](https://github.com/ashvardanian/ForkUnion), not a hidden scheduler.

```rust
use numkong::{DotsPackedMatrix, Tensor};
use forkunion::{ThreadPool, Topology};

let a = Tensor::<f32>::full(&[4096, 768], 1.0).unwrap();
let b = Tensor::<f32>::full(&[8192, 768], 1.0).unwrap();
let topology = Topology::new().unwrap();
let mut pool = ThreadPool::spawn(&topology, 4).unwrap();

// GEMM-like: rows of A partitioned across threads, one shared packed B
let b_packed = DotsPackedMatrix::new(&b).unwrap();
let c = a.dots_packed_parallel(&b_packed, &mut pool).unwrap();
assert_eq!(c.shape(), &[4096, 8192]);

// SYRK-like: row windows of one square output partitioned across threads
let gram = a.dots_symmetric_parallel(&mut pool).unwrap();
assert_eq!(gram.shape(), &[4096, 4096]);
```

Packing splits the same way: `DotsPackedMatrix::new_parallel` by columns, `AttentionPackedMatrix::new_parallel` by segments and heads, and `ShapesPackedMatrix::new_parallel` by clouds.
`ShapesPackedMatrix::chamfers_packed_parallel_into` and its siblings split the row clouds, each thread solving in its own workspace, and `SqEuclideans3D::sqeuclideans3d_parallel` splits the row points.
Each shapes call takes a range of row clouds against every column cloud, so concurrent calls over disjoint row ranges of one result matrix are safe.

Rayon or a manual thread pool can still work if the rest of your application already depends on them.

## External Memory

Views wrap raw pointers without ownership, owned containers accept custom allocators, and the scalar trait API works on any `&[T]` regardless of how the memory was allocated.

`TensorSpan::from_slice` and `VectorSpan::from_slice` borrow a mutable slice safely, and their `_strided` twins take byte strides for windows into wider buffers.
The constructor is the one proof that a layout fits its slice, so a short slice, overlapping axes or a negative stride come back as an error instead of reaching a kernel.

```rust
use numkong::{TensorSpan, VectorSpan};

let mut storage = vec![0.0f64; 32 * 64];
let mut output = TensorSpan::<f64>::from_slice(&mut storage, &[32, 64]).unwrap();
let mut column = VectorSpan::from_slice_strided(&mut storage, 32, 64 * 8).unwrap();
```

`VectorView::from_raw_parts` and `TensorView::from_raw_parts` wrap device-accessible or externally allocated memory.
The mutable counterparts `VectorSpan::from_raw_parts` and `TensorSpan::from_raw_parts` work the same way with `*mut T`.

```rust
use numkong::{VectorView, TensorView};

let embeddings_ptr: *const f32 = /* from CUDA, mmap, or FFI */;
let embeddings = unsafe {
    VectorView::from_raw_parts(embeddings_ptr, 1024, std::mem::size_of::<f32>() as isize)
};

let shape = [32, 64];
let strides = [64 * 4, 4]; // row-major f32
let matrix = unsafe { TensorView::<f32>::from_raw_parts(embeddings_ptr, &shape, &strides) }.unwrap();
```

Owned containers accept any [`core::alloc::Allocator`](https://doc.rust-lang.org/core/alloc/trait.Allocator.html), such as the `CUDAUnifiedAllocator` and `CUDAPinnedAllocator` of a stream:

```rust
use numkong::{CUDAStream, CUDAUnifiedAllocator, Vector};

let stream = CUDAStream::new(0)?;
let queries = Vector::<f32, _>::zeros_in(1024, CUDAUnifiedAllocator::new(&stream)?)?;
```

`core` also implements the trait for `&A`, so an allocator that is not `Clone` — a bump arena holding a cursor, say — goes in by reference and the container borrows it:

```rust
let arena = BumpArena::new();
let queries = Vector::<f32, _>::zeros_in(1024, &arena).unwrap();
let keys = Vector::<f32, _>::zeros_in(1024, &arena).unwrap();
```

The trait-based scalar API works on any `&[T]` — `Vec`, mmap, arena, or pinned buffer:

```rust
use numkong::Dot;

let weights: &[f32] = /* any contiguous slice */;
let similarity = f32::dot(weights, weights).unwrap();
```
