# NumKong for Swift

Apple Silicon is a power-efficient, high-throughput CPU-GPU combination widely used for on-device AI workloads across phones, tablets, and laptops.
NumKong provides hardware-accelerated vector math for Swift without pulling in a full tensor framework.
It gives you collection-based dense metrics, binary set distances, owning tensors, explicit matrix views, reusable packed matrices, symmetric all-pairs kernels, MaxSim late-interaction scoring, geospatial distance helpers, and storage wrappers for low-precision formats that Swift does not model natively.

Swift users usually want one of two things.
They either want ergonomic collection-based scalar metrics.
Or they want a compact matrix API for repeated retrieval-style workloads.
This package targets those two cases directly instead of pretending to be a full tensor framework.

## Quickstart

Call a metric as a method of one array, with the other as its argument:

```swift
import NumKong

let a: [F32] = [1, 2, 3]
let b: [F32] = [4, 5, 6]
let dot = try a.dot(b) // widened to F64
print(dot)
```

## Highlights

__Collection-first scalar API.__
Plain `[F32]`, `[F16]`, `[I8]`, `[U1x8]`, and other wrapper arrays work directly.
__Owning tensors.__
`Tensor<T>` owns its storage, produces views and spans without nested pointer closures, and drives the matrix kernel API.
__Explicit matrix views.__
`MatrixView` and `MatrixSpan` make strides and ownership visible.
__Reusable packed matrices.__
`DotsPackedMatrix` owns its internal packed buffer and can be reused across repeated queries.
__Binary metrics.__
`U1x8` packs 8 bits per byte; Hamming and Jaccard kernels operate directly on those packed words.
__MaxSim and ColBERT-style late interaction.__
`MaxSimPackedMatrix` and `.maxsimPacked(_:)` cover token-level late-interaction scoring.
__No hidden output allocation.__
You own the result buffers for matrix kernels.
__Low-precision wrappers.__
Storage wrappers preserve exact bits for bf16 and mini-float formats.
__Unaligned caller buffers are fine.__
Packing handles internal layout itself.

## Ecosystem Comparison

| Feature                      | NumKong                      | Accelerate/vDSP                 | [MLX][mlx]                           |
| :--------------------------- | :--------------------------- | :------------------------------ | :----------------------------------- |
| Operation families           | dots, distances and more ¹   | dots, distances, FFT, some BLAS | matmul, elementwise, reductions, FFT |
| Precision                    | sub-byte to F64 ²            | F32, F64, limited F16           | F16, BF16 and F32 ³                  |
| Runtime SIMD dispatch        | per call ⁴                   | Apple-only, no ISA selection    | GPU dispatch only                    |
| Packed matrix, GEMM-like     | `DotsPackedMatrix` ⁵         | BLAS GEMM                       | GEMM in a graph, cached              |
| Symmetric kernels, SYRK-like | skips duplicate pairs ⁶      | `cblas_ssyrk`, rank-k updates   | no duplicate-pair skipping           |
| Collection-based API         | any `RandomAccessCollection` | pointer-based vDSP              | `MLXArray`-based                     |
| Memory model                 | caller-owned buffers ⁷       | `UnsafePointer`, caller-managed | graph-managed, cached                |

> ¹ Dots, distances, binary, geospatial and MaxSim.
> ² Float8, Float6 and packed bits widen automatically, and sums are Kahan-compensated.
> ³ No Float8 or sub-byte types, and accuracy depends on the backend.
> ⁴ The highest capability the CPU runs and the build holds, across x86, Arm and RISC-V.
> ⁵ Packs once, then reused across query batches.
> ⁶ `dotsSymmetric`, `angularsSymmetric` and their siblings, up to 2x faster.
> ⁷ `Tensor` and `DotsPackedMatrix` own their storage.

[mlx]: https://github.com/ml-explore/mlx

## Installation

Add NumKong to `Package.swift`:

```swift
dependencies: [
    .package(url: "https://github.com/ashvardanian/NumKong.git", from: "8.0.0")
]
```

Then add the product to your target:

```swift
.target(
    name: "MyApp",
    dependencies: [
        .product(name: "NumKong", package: "NumKong")
    ]
)
```

The `NumKong` product carries the C layer too, which a target imports as `NumKongC`.
SwiftPM downloads it prebuilt from the GitHub release, as one artifact bundle for Apple platforms, Linux, Windows, Android and WASI.
The WASI variant carries the strict `v128` SIMD capability, which every engine with SIMD128 validates.
Xcode package integration uses the same URL.

## Dot Products

Dot products follow a collection-first shape.

```swift
import NumKong

let a: [U8] = [1, 2, 3, 4]
let b: [U8] = [4, 3, 2, 1]

let dot = try a.dot(b) // widened to U32, not U8
print(dot)
```

For `F32`, the scalar result widens to `F64`.
For `F16`, it widens to `F32`.
For `I8`, it widens to `I32`.
For `U8`, it widens to `U32`.

## Dense Distances

The collection extensions are the lightest entry point.
They are a good fit for per-vector retrieval and ranking work.

```swift
import NumKong

let a: [F16] = [1, 2, 3, 4]
let b: [F16] = [4, 3, 2, 1]

let sqeuclidean = try a.sqeuclidean(b) // widens to F32
let euclidean = try a.euclidean(b)
let angular = try a.angular(b)

print(sqeuclidean, euclidean, angular)
```

The widening is deliberate.
That is the main difference from a naive same-storage implementation.

## Set Similarity

Binary metrics work on packed words instead of boolean slices.
That is the right model once the workload is "semantic hash" or "binary embedding" rather than "array of booleans".
`U1x8` packs 8 bits into one byte.

```swift
import NumKong

// Each U1x8 holds 8 bits. Two elements = 16 bits total.
let a: [U1x8] = [U1x8(bitPattern: 0b10101010), U1x8(bitPattern: 0b11110000)]
let b: [U1x8] = [U1x8(bitPattern: 0b10101110), U1x8(bitPattern: 0b11000000)]

let hamming = try a.hamming(b) // U32: count of differing bits
let jaccard = try a.jaccard(b) // F32: Jaccard distance in [0, 1]

print(hamming, jaccard)
```

`Hamming` returns `U32` — the count of differing bits across all packed words.
`Jaccard` returns `F32` — the set-theoretic distance computed on bit populations.

## Tensors and Views

`Tensor<T>` is the owning two-dimensional type.
It allocates its own buffer, handles deallocation on `deinit`, and produces non-owning views and spans without nesting `withUnsafeBufferPointer` closures.

```swift
import NumKong

// From an existing array:
let t = try Tensor<F32>.fromArray([1, 2, 3, 4, 5, 6], rows: 2, columns: 3)

// Zero-initialized:
let z = try Tensor<F32>.zeros(rows: 4, columns: 768)

// Constant fill:
let c = try Tensor<F32>.full(rows: 4, columns: 768, value: 1.0)

// Subscript access:
let v = t[0, 2] // row 0, col 2

// Row buffer access:
let row1 = t.row(1) // UnsafeBufferPointer<F32>

// Non-owning views:
let view: MatrixView<F32>  = t.view  // immutable
let span: MatrixSpan<F32>  = t.span  // mutable
```

`Tensor<T>` is fixed-capacity resizable.
`capacity` reports the allocated element ceiling.
`resize(rows:columns:)` reshapes within capacity without moving storage, so an existing `view`, `span`, or `row()` stays valid.
`reserve(_:)` may reallocate to grow, which __invalidates__ any view, span, or row pointer obtained earlier.
`clear()` empties the tensor while keeping capacity.

The view/span split is the same aliasing discipline used throughout the binding.
`MatrixView` is non-owning and immutable.
`MatrixSpan` is non-owning and mutable.
Neither allocates.

The ownership model is explicit:

- `MatrixView<Element>` is a non-owning immutable view.
- `MatrixSpan<Element>` is a non-owning mutable view.
- `DotsPackedMatrix<Element>` and `MaxSimPackedMatrix<Element>` own one packed buffer each and deallocate it on `deinit`.
- `Tensor<Element>` owns its element storage and deallocates it on `deinit`.

Both packed owners allocate their payload with `UnsafeMutableRawBufferPointer.allocate(byteCount:alignment:)`.
They store no sizes of their own, and `shape` reads them from the header.
`withBytes` lends the packed bytes as a `RawSpan` for the duration of a closure.
The alignment is 64 bytes for the owned packed buffer.
That does _not_ mean your source matrix must be aligned.
Packing accepts ordinary Swift-managed buffers and handles the internal layout itself.

The Tensor API eliminates the nested closure structure required when working directly with Swift's `withUnsafeBufferPointer`.
The difference in call-site verbosity is significant for anything more than a single kernel call:

```swift
// Without Tensor — three nested closures just to call one kernel
try a.withUnsafeBufferPointer { aPtr in
    try b.withUnsafeBufferPointer { bPtr in
        try out.withUnsafeMutableBufferPointer { outPtr in
            let aView = MatrixView(baseAddress: aPtr.baseAddress!, rows: 2, columns: 3)
            let bView = MatrixView(baseAddress: bPtr.baseAddress!, rows: 2, columns: 3)
            var cSpan = MatrixSpan(baseAddress: outPtr.baseAddress!, rows: 2, columns: 2)
            let packed = try DotsPackedMatrix<F32>(packing: bView)
            try dotsPacked(aView, packed, &cSpan)
        }
    }
}

// With Tensor — no closures at the call site
let a = try Tensor<F32>.fromArray([1, 2, 3, 4, 5, 6], rows: 2, columns: 3)
let b = try Tensor<F32>.fromArray([7, 8, 9, 1, 0, 1], rows: 2, columns: 3)
let packed = try DotsPackedMatrix(packing: b)
let c = try a.dotsPacked(packed) // returns Tensor<F64>
```

## Matrix Kernels

Packed kernels are the GEMM-like throughput path.
They are useful when the right-hand side is reused across many query batches.

```swift
import NumKong

let a = try Tensor<F32>.fromArray([1, 2, 3, 4, 5, 6], rows: 2, columns: 3)
let b = try Tensor<F32>.fromArray([7, 8, 9, 1, 0, 1], rows: 2, columns: 3)

let packed = try DotsPackedMatrix(packing: b) // DotsPackedMatrix<F32>, owned
let shape  = try packed.shape              // DotsPackedShape(columns: 2, depth: 3)
let dots   = try a.dotsPacked(packed)      // Tensor<F64>, 2x2
let angs   = try a.angularsPacked(packed)  // Tensor<F64>, 2x2
let eucs   = try a.euclideansPacked(packed)// Tensor<F64>, 2x2

assert(dots.rows == 2 && dots.columns == 2)
```

For training C = A × Bᵀ, `DotsPackedMatrix(packingTransposed:)` packs a weight from B itself, read as its transpose.
`dotsPackedGradients` then returns both `F32` gradients, of A and of B, from the gradient of C.

```swift
let x = try Tensor<BF16>.fromArray([1.0, 2.0, 3.0, 4.0], rows: 2, columns: 2)
let w = try Tensor<BF16>.fromArray([1.0, 0.0, 2.0, 1.0, -1.0, 3.0], rows: 3, columns: 2)
let yGradient = try Tensor<F32>.fromArray([1, -2, 0.5, 3, 1, -1], rows: 2, columns: 3)
let (xGradient, wGradient) = try x.dotsPackedGradients(DotsPackedMatrix(packingTransposed: w.view), yGradient)
```

The free-function API (`dotsPacked`, `angularsPacked`, etc.) accepts `MatrixView`, `DotsPackedMatrix`, and `MatrixSpan` directly for cases where you need manual buffer management — see the verbosity comparison in the Tensors section above.

## Symmetric Matrix Kernels

Symmetric kernels compute self-similarity or self-distance matrices.
They are the right shape for `SYRK`-like workloads and row-window partitioning.

```swift
import NumKong

let vectors = try Tensor<F32>.fromArray([
    1, 0, 0,
    0, 1, 0,
    0, 0, 1,
], rows: 3, columns: 3)

let gram = try vectors.dotsSymmetric()       // Tensor<F64>, 3x3
let dists = try vectors.euclideansSymmetric()// Tensor<F64>, 3x3
let angs  = try vectors.angularsSymmetric()  // Tensor<F64>, 3x3

assert(gram.rows == 3 && gram.columns == 3)
```

The free-function form (`dotsSymmetric`, `angularsSymmetric`, etc.) exposes `rowsBegin` and `rowsEnd` parameters for external partitioning.

## Set Distance Kernels

Set distance kernels operate on `U1x8` matrices where each row is a packed binary vector.
The same packed and symmetric shapes available for dense metrics exist here.

```swift
import NumKong

// Eight binary vectors, each 16 bits wide (2 x U1x8 per row)
let rows = 8
let columns = 2
var rawBits = [U1x8](repeating: U1x8(bitPattern: 0b10101010), count: rows * columns)

let t = try rawBits.withUnsafeMutableBufferPointer { buf -> Tensor<U1x8> in
    let data = Array(buf)
    return try Tensor<U1x8>.fromArray(data, rows: rows, columns: columns)
}

let packed = try DotsPackedMatrix<U1x8>(packing: t.view)

// Cross-matrix Hamming distances: shape [8, 8]
let hammings = try t.hammingsPacked(packed)  // Tensor<U32>

// Symmetric all-pairs Jaccard distances: shape [8, 8]
let jaccards = try t.jaccardsSymmetric()     // Tensor<F32>

assert(hammings.rows == rows && hammings.columns == rows)
assert(jaccards.rows == rows && jaccards.columns == rows)
```

Free-function forms are also available:

```swift
try hammingsPacked(view, packed, &span)
try jaccardsPacked(view, packed, &span)
try hammingsSymmetric(view, &span, rowsBegin: 0, rowsEnd: rows)
try jaccardsSymmetric(view, &span, rowsBegin: 0, rowsEnd: rows)
```

## MaxSim

MaxSim is the late-interaction primitive used by systems such as [ColBERT](https://arxiv.org/abs/2004.12832).
Each query is a small matrix of token vectors.
Each document is a small matrix of token vectors.
The score between a query and a document is the sum of maximum cosine similarities between each query token and any document token.
That is not a standard matrix multiply.

```swift
import NumKong

// 4 query tokens, each 16-dimensional
let queries = try Tensor<F32>.full(rows: 4, columns: 16, value: 1.0)

// 8 document tokens, each 16-dimensional
let docs = try Tensor<F32>.full(rows: 8, columns: 16, value: 1.0)

let queryPacked = try MaxSimPackedMatrix(packing: queries.view)  // MaxSimPackedMatrix<F32>
let docPacked   = try MaxSimPackedMatrix(packing: docs.view)     // MaxSimPackedMatrix<F32>

let score = try queryPacked.maxsimPacked(docPacked)  // F64
assert(score.isFinite)
```

`MaxSimPackedMatrix` can also be constructed directly from a `MatrixView`:

```swift
let view = queries.view
let packed = try MaxSimPackedMatrix<F32>(packing: view)
```

Supported types and their output types:

| Input type | Score output |
| :--------- | :----------- |
| `F32`      | `F64`        |
| `BF16`     | `F32`        |
| `F16`      | `F32`        |

`F16` support is unavailable on Intel macOS and Mac Catalyst, where Swift's `F16` type does not exist; every other target, including Linux and Windows on x86-64, has it.

## Low-Precision Storage Wrappers

Swift has no built-in bf16, mini-float, or packed-bit scalar types.
NumKong ships storage wrappers instead.

- __`BF16`__ — 1+8+7 bit layout (sign + exponent + mantissa), 2 bytes.
  Same dynamic range as `F32` with reduced precision.
  Supports NaN and Inf.
- __`E5M2`__ — 1+5+2 bit layout, 1 byte.
  Range ±57344.
  Supports Inf and NaN.
- __`E4M3`__ — 1+4+3 bit layout, 1 byte.
  Range ±448.
  No Inf representation; NaN is encoded only as `0x7F` or `0xFF`.
- __`E3M2`__ — 1+3+2 bit layout, 1 byte (6 bits used).
  Range ±28.
  No Inf, no NaN.
- __`E2M3`__ — 1+2+3 bit layout, 1 byte (6 bits used).
  Range ±7.5.
  No Inf, no NaN.
- __`I4x2`__ and __`U4x2`__ — two 4-bit lanes per byte, low nibble first.
  Signed lanes span -8...7, unsigned 0...15; `first` and `second` unpack them and `init(first:second:)` packs them, with `first` in the low nibble.
  Supports dot, angular, and Euclidean scalar and matrix kernels.
- __`U1x8`__ — 8 packed bits per byte.
  Used for binary embeddings and semantic hashing.
  Supports Hamming and Jaccard scalar and matrix kernels.

Every floating-point wrapper provides `init(bitPattern:)`, `init(float:)`, and `var float: F32`.
All are `@frozen`, `Equatable`, `Hashable`, `Sendable`.
`U1x8`, `I4x2`, and `U4x2` provide `init(bitPattern:)` and expose their underlying `U8` value.
These wrappers are exact-storage types first.
They are there to preserve bits and make the native kernels callable from Swift.
They are not pretending to be standard-library numeric types.

## Scalar Types

The output type is intentionally wider than the storage type for most operations.
The table below documents the promotion for scalar collection extensions.

| Input type | `.dot()` | `.angular()` | `.euclidean()` | `.sqeuclidean()` | `.hamming()` | `.jaccard()` |
| :--------- | :------- | :----------- | :------------- | :--------------- | :----------- | :----------- |
| `F64`      | `F64`    | `F64`        | `F64`          | `F64`            | …            | …            |
| `F32`      | `F64`    | `F64`        | `F64`          | `F64`            | …            | …            |
| `BF16`     | `F32`    | `F32`        | `F32`          | `F32`            | …            | …            |
| `F16`      | `F32`    | `F32`        | `F32`          | `F32`            | …            | …            |
| `I8`       | `I32`    | `F32`        | `F32`          | `U32`            | …            | …            |
| `I4x2`     | `I32`    | `F32`        | `F32`          | `U32`            | …            | …            |
| `U8`       | `U32`    | `F32`        | `F32`          | `U32`            | …            | …            |
| `U4x2`     | `U32`    | `F32`        | `F32`          | `U32`            | …            | …            |
| `E2M1x2`   | …        | …            | …              | `F32`            | …            | …            |
| `U1x8`     | …        | …            | …              | `U32`            | `U32`        | `F32`        |

The matrix kernel output types follow a similar pattern but vary for the mini-float formats:

| Input type | Dots output | Spatial output | Hamming output | Jaccard output |
| :--------- | :---------- | :------------- | :------------- | :------------- |
| `F64`      | `F64`       | `F64`          | …              | …              |
| `F32`      | `F64`       | `F64`          | …              | …              |
| `BF16`     | `F32`       | `F32`          | …              | …              |
| `F16`      | `F32`       | `F32`          | …              | …              |
| `E5M2`     | `F32`       | `F32`          | …              | …              |
| `E4M3`     | `F32`       | `F32`          | …              | …              |
| `E3M2`     | `F32`       | `F32`          | …              | …              |
| `E2M3`     | `F32`       | `F32`          | …              | …              |
| `I8`       | `I32`       | `F32`          | …              | …              |
| `I4x2`     | `I32`       | `F32`          | …              | …              |
| `U8`       | `U32`       | `F32`          | …              | …              |
| `U4x2`     | `U32`       | `F32`          | …              | …              |
| `U1x8`     | `U32`       | …              | `U32`          | `F32`          |

## Geospatial Metrics

`HaversinesPackedMatrix` and `VincentysPackedMatrix` pack a set of points once, two coordinate spans in radians.
`shape` reads their point count back.
`haversinesPacked` and `vincentysPacked` score every point of one pack against every point of another.
Outputs are in meters, row-major with one row per point of the first pack.

```swift
import NumKong

// Statue of Liberty (40.6892°N, 74.0445°W) → Big Ben (51.5007°N, 0.1246°W)
let libertyLatitudes: [F64] = [0.7101605100]
let libertyLongitudes: [F64] = [-1.2923203180]
let bigBenLatitudes: [F64] = [0.8988567821]
let bigBenLongitudes: [F64] = [-0.0021746802]

let liberty = try VincentysPackedMatrix(latitudes: libertyLatitudes.span, longitudes: libertyLongitudes.span)
let bigBen = try VincentysPackedMatrix(latitudes: bigBenLatitudes.span, longitudes: bigBenLongitudes.span)
let ellipsoidal = try liberty.vincentysPacked(bigBen) // ≈ 5,589,857 m on WGS-84
```

The free functions `haversinesPacked(_:_:_:)` and `vincentysPacked(_:_:_:)` write into a caller-owned `MatrixSpan<F64>`.

## Runtime Dispatch

Capability detection is exposed directly for diagnostics and tests:

```swift
import NumKong

// `capabilitiesEnabled` is what dispatch runs within: detected on this CPU AND compiled into the binary.
let enabled = try Device.cpu.capabilitiesEnabled
print(enabled)                 // like "serial,neon,neonhalf,neonfhm,neonsdot"
print(enabled.contains(.neon)) // `Capability` is an `OptionSet`

// The two raw axes, when you specifically mean one of them:
let onThisCpu = try Device.cpu.capabilitiesDetected
let inThisBinary = try Device.cpu.capabilitiesCompiled

// Set up each thread that runs kernels:
try Device.cpu.configureThread(enabled)

// GPUs are devices too, by their runtime's own ordinal:
for ordinal in 0..<(try Device.countDevices(.metal)) {
    print(try Device(kind: .metal, ordinal: ordinal).capabilitiesEnabled) // like "metal,apple9"
}
```

- `Device.cpu` is the host CPU, and `Device(kind:ordinal:)` any device `Device.countDevices(_:)` counts, zero of them without a GPU, throwing an `Error` past the last one.
  A file that imports `NumKong` writes `Swift.Error` for the standard protocol, because `Error` alone names the library's own type.
- `capabilitiesDetected` is what the device can execute, from CPUID or HWCAP on the CPU.
- `capabilitiesCompiled` is what this binary contains, from the ISA probes at build time, and on a GPU only the code that device runs.
- `capabilitiesEnabled` is what dispatch runs within, both axes at once, which the library settles for the CPU as it loads, and on the CPU always contains `.serial`.
  Every CPU kernel call passes `Capability.cpus`, which the library clamps to it, so the module keeps no mask of its own.
- `configureThread(_:)` sets per-thread state such as Intel AMX tiles for the given CPU capabilities, usually the enabled ones.

Reach for `capabilitiesEnabled` unless you specifically mean one of the raw axes.
`capabilitiesDetected` describes the machine and says nothing about whether a kernel was compiled in, so a build whose ISA probes failed still reports your CPU's full feature set while containing no SIMD kernels at all.

You usually do not need to branch on this in application code.
The native layer still selects the best enabled kernel automatically.
