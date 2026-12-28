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

let a: [Float32] = [1, 2, 3]
let b: [Float32] = [4, 5, 6]
let dot = a.dot(b) // widened to Float64
print(dot as Any)
```

## Highlights

__Collection-first scalar API.__
Plain `[Float32]`, `[Float16]`, `[Int8]`, `[U1x8]`, and other wrapper arrays work directly.
__Owning tensors.__
`Tensor<T>` owns its storage, produces views and spans without nested pointer closures, and drives the matrix kernel API.
__Explicit matrix views.__
`MatrixView` and `MatrixSpan` make strides and ownership visible.
__Reusable packed matrices.__
`DotsPackedMatrix` owns its internal packed buffer and can be reused across repeated queries.
__Binary metrics.__
`U1x8` packs 8 bits per byte; Hamming and Jaccard kernels operate directly on those packed words.
__MaxSim and ColBERT-style late interaction.__
`MaxSimPackedMatrix` and `.maxSimPack()` cover token-level late-interaction scoring.
__No hidden output allocation.__
You own the result buffers for matrix kernels.
__Low-precision wrappers.__
Storage wrappers preserve exact bits for bf16 and mini-float formats.
__Unaligned caller buffers are fine.__
Packing handles internal layout itself.

## Ecosystem Comparison

| Feature                      | NumKong                      | Accelerate/vDSP                   | [MLX][mlx]                           |
| :--------------------------- | :--------------------------- | :-------------------------------- | :----------------------------------- |
| Operation families           | dots, distances and more ¹   | dots, distances, FFT, some BLAS   | matmul, elementwise, reductions, FFT |
| Precision                    | sub-byte to Float64 ²        | Float32, Float64, limited Float16 | Float16, BFloat16 and Float32 ³      |
| Runtime SIMD dispatch        | per call ⁴                   | Apple-only, no ISA selection      | GPU dispatch only                    |
| Packed matrix, GEMM-like     | `DotsPackedMatrix` ⁵         | BLAS GEMM                         | GEMM in a graph, cached              |
| Symmetric kernels, SYRK-like | skips duplicate pairs ⁶      | `cblas_ssyrk`, rank-k updates     | no duplicate-pair skipping           |
| Collection-based API         | any `RandomAccessCollection` | pointer-based vDSP                | `MLXArray`-based                     |
| Memory model                 | caller-owned buffers ⁷       | `UnsafePointer`, caller-managed   | graph-managed, cached                |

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
SwiftPM downloads it prebuilt from the GitHub release: an XCFramework on Apple platforms, and an artifact bundle for Linux, Windows, Android and WASI.
The WASI variant carries the strict `v128` SIMD capability, which every engine with SIMD128 validates.
Xcode package integration uses the same URL.

## Dot Products

Dot products follow a collection-first shape.

```swift
import NumKong

let a: [UInt8] = [1, 2, 3, 4]
let b: [UInt8] = [4, 3, 2, 1]

let dot = a.dot(b) // widened to UInt32, not UInt8
print(dot as Any)
```

For `Float32`, the scalar result widens to `Float64`.
For `Float16`, it widens to `Float32`.
For `Int8`, it widens to `Int32`.
For `UInt8`, it widens to `UInt32`.

## Dense Distances

The collection extensions are the lightest entry point.
They are a good fit for per-vector retrieval and ranking work.

```swift
import NumKong

let a: [Float16] = [1, 2, 3, 4]
let b: [Float16] = [4, 3, 2, 1]

let sqeuclidean = a.sqeuclidean(b) // widens to Float32
let euclidean = a.euclidean(b)
let angular = a.angular(b)

print(sqeuclidean as Any, euclidean as Any, angular as Any)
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

let hamming = a.hamming(b) // UInt32: count of differing bits
let jaccard = a.jaccard(b) // Float32: Jaccard distance in [0, 1]

print(hamming as Any, jaccard as Any)
```

`Hamming` returns `UInt32` — the count of differing bits across all packed words.
`Jaccard` returns `Float32` — the set-theoretic distance computed on bit populations.

## Tensors and Views

`Tensor<T>` is the owning two-dimensional type.
It allocates its own buffer, handles deallocation on `deinit`, and produces non-owning views and spans without nesting `withUnsafeBufferPointer` closures.

```swift
import NumKong

// From an existing array:
let t = try Tensor<Float32>.fromArray([1, 2, 3, 4, 5, 6], rows: 2, columns: 3)

// Zero-initialized:
let z = try Tensor<Float32>.zeros(rows: 4, columns: 768)

// Constant fill:
let c = try Tensor<Float32>.full(rows: 4, columns: 768, value: 1.0)

// Subscript access:
let v = t[0, 2] // row 0, col 2

// Row buffer access:
let row1 = t.row(1) // UnsafeBufferPointer<Float32>

// Non-owning views:
let view: MatrixView<Float32>  = t.view  // immutable
let span: MatrixSpan<Float32>  = t.span  // mutable
```

`Tensor<T>` is fixed-capacity resizable.
`capacity` reports the allocated element ceiling.
`tryResize(rows:columns:)` reshapes within capacity without moving storage, so an existing `view()`, `span()`, or `row()` stays valid.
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
They store no sizes of their own, and `shape()` reads them from the header.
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
            let packed = try DotsPackedMatrix<Float32>(packing: bView)
            try dotsPacked(aView, packed, &cSpan)
        }
    }
}

// With Tensor — no closures at the call site
let a = try Tensor<Float32>.fromArray([1, 2, 3, 4, 5, 6], rows: 2, columns: 3)
let b = try Tensor<Float32>.fromArray([7, 8, 9, 1, 0, 1], rows: 2, columns: 3)
let packed = try b.packForDots()
let c = try a.dotsPacked(packed) // returns Tensor<Float64>
```

## Matrix Kernels

Packed kernels are the GEMM-like throughput path.
They are useful when the right-hand side is reused across many query batches.

```swift
import NumKong

let a = try Tensor<Float32>.fromArray([1, 2, 3, 4, 5, 6], rows: 2, columns: 3)
let b = try Tensor<Float32>.fromArray([7, 8, 9, 1, 0, 1], rows: 2, columns: 3)

let packed = try b.packForDots()           // DotsPackedMatrix<Float32>, owned
let shape  = try packed.shape              // DotsPackedShape(columns: 2, depth: 3)
let dots   = try a.dotsPacked(packed)      // Tensor<Float64>, 2x2
let angs   = try a.angularsPacked(packed)  // Tensor<Float64>, 2x2
let eucs   = try a.euclideansPacked(packed)// Tensor<Float64>, 2x2

assert(dots.rows == 2 && dots.columns == 2)
```

For training C = A × Bᵀ, `packTransposedForDots` packs a weight from B itself, read as its transpose.
`dotsPackedGradients` then returns both `Float32` gradients, of A and of B, from the gradient of C.

```swift
let x = try Tensor<BFloat16>.fromArray([1.0, 2.0, 3.0, 4.0], rows: 2, columns: 2)
let w = try Tensor<BFloat16>.fromArray([1.0, 0.0, 2.0, 1.0, -1.0, 3.0], rows: 3, columns: 2)
let yGradient = try Tensor<Float32>.fromArray([1, -2, 0.5, 3, 1, -1], rows: 2, columns: 3)
let (xGradient, wGradient) = try x.dotsPackedGradients(w.packTransposedForDots(), yGradient)
```

The free-function API (`dotsPacked`, `angularsPacked`, etc.) accepts `MatrixView`, `DotsPackedMatrix`, and `MatrixSpan` directly for cases where you need manual buffer management — see the verbosity comparison in the Tensors section above.

## Symmetric Matrix Kernels

Symmetric kernels compute self-similarity or self-distance matrices.
They are the right shape for `SYRK`-like workloads and row-window partitioning.

```swift
import NumKong

let vectors = try Tensor<Float32>.fromArray([
    1, 0, 0,
    0, 1, 0,
    0, 0, 1,
], rows: 3, columns: 3)

let gram = try vectors.dotsSymmetric()       // Tensor<Float64>, 3x3
let dists = try vectors.euclideansSymmetric()// Tensor<Float64>, 3x3
let angs  = try vectors.angularsSymmetric()  // Tensor<Float64>, 3x3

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
let hammings = try t.hammingsPacked(packed)  // Tensor<UInt32>

// Symmetric all-pairs Jaccard distances: shape [8, 8]
let jaccards = try t.jaccardsSymmetric()     // Tensor<Float32>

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
let queries = try Tensor<Float32>.full(rows: 4, columns: 16, value: 1.0)

// 8 document tokens, each 16-dimensional
let docs = try Tensor<Float32>.full(rows: 8, columns: 16, value: 1.0)

let queryPacked = try queries.maxSimPack()  // MaxSimPackedMatrix<Float32>
let docPacked   = try docs.maxSimPack()     // MaxSimPackedMatrix<Float32>

let score = try queryPacked.score(docPacked)  // Float64
assert(score.isFinite)
```

`MaxSimPackedMatrix` can also be constructed directly from a `MatrixView`:

```swift
let view = queries.view
let packed = try MaxSimPackedMatrix<Float32>(packing: view)
```

Supported types and their output types:

| Input type | Score output |
| :--------- | :----------- |
| `Float32`  | `Float64`    |
| `BFloat16` | `Float32`    |
| `Float16`  | `Float32`    |

`Float16` support is unavailable on Intel macOS and Mac Catalyst, where Swift's `Float16` type does not exist; every other target, including Linux and Windows on x86-64, has it.

## Low-Precision Storage Wrappers

Swift has no built-in bf16, mini-float, or packed-bit scalar types.
NumKong ships storage wrappers instead.

- __`BFloat16`__ — 1+8+7 bit layout (sign + exponent + mantissa), 2 bytes.
  Same dynamic range as `Float32` with reduced precision.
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

Every floating-point wrapper provides `init(bitPattern:)`, `init(float:)`, and `var float: Float32`.
All are `@frozen`, `Equatable`, `Hashable`, `Sendable`.
`U1x8`, `I4x2`, and `U4x2` provide `init(bitPattern:)` and expose their underlying `UInt8` value.
These wrappers are exact-storage types first.
They are there to preserve bits and make the native kernels callable from Swift.
They are not pretending to be standard-library numeric types.

## Scalar Types

The output type is intentionally wider than the storage type for most operations.
The table below documents the promotion for scalar collection extensions.

| Input type | `.dot()`  | `.angular()` | `.euclidean()` | `.sqeuclidean()` | `.hamming()` | `.jaccard()` |
| :--------- | :-------- | :----------- | :------------- | :--------------- | :----------- | :----------- |
| `Float64`  | `Float64` | `Float64`    | `Float64`      | `Float64`        | …            | …            |
| `Float32`  | `Float64` | `Float64`    | `Float64`      | `Float64`        | …            | …            |
| `BFloat16` | `Float32` | `Float32`    | `Float32`      | `Float32`        | …            | …            |
| `Float16`  | `Float32` | `Float32`    | `Float32`      | `Float32`        | …            | …            |
| `Int8`     | `Int32`   | `Float32`    | `Float32`      | `UInt32`         | …            | …            |
| `I4x2`     | `Int32`   | `Float32`    | `Float32`      | `UInt32`         | …            | …            |
| `UInt8`    | `UInt32`  | `Float32`    | `Float32`      | `UInt32`         | …            | …            |
| `U4x2`     | `UInt32`  | `Float32`    | `Float32`      | `UInt32`         | …            | …            |
| `E2M1x2`   | …         | …            | …              | `Float32`        | …            | …            |
| `U1x8`     | …         | …            | …              | `UInt32`         | `UInt32`     | `Float32`    |

The matrix kernel output types follow a similar pattern but vary for the mini-float formats:

| Input type | Dots output | Spatial output | Hamming output | Jaccard output |
| :--------- | :---------- | :------------- | :------------- | :------------- |
| `Float64`  | `Float64`   | `Float64`      | …              | …              |
| `Float32`  | `Float64`   | `Float64`      | …              | …              |
| `BFloat16` | `Float32`   | `Float32`      | …              | …              |
| `Float16`  | `Float32`   | `Float32`      | …              | …              |
| `E5M2`     | `Float32`   | `Float32`      | …              | …              |
| `E4M3`     | `Float32`   | `Float32`      | …              | …              |
| `E3M2`     | `Float32`   | `Float32`      | …              | …              |
| `E2M3`     | `Float32`   | `Float32`      | …              | …              |
| `Int8`     | `Int32`     | `Float32`      | …              | …              |
| `I4x2`     | `Int32`     | `Float32`      | …              | …              |
| `UInt8`    | `UInt32`    | `Float32`      | …              | …              |
| `U4x2`     | `UInt32`    | `Float32`      | …              | …              |
| `U1x8`     | `UInt32`    | …              | `UInt32`       | `Float32`      |

## Geospatial Metrics

`HaversinesPackedMatrix` and `VincentysPackedMatrix` pack a set of points once, two coordinate spans in radians.
`shape()` reads their point count back.
`haversinesPacked` and `vincentysPacked` score every point of one pack against every point of another.
Outputs are in meters, row-major with one row per point of the first pack.

```swift
import NumKong

// Statue of Liberty (40.6892°N, 74.0445°W) → Big Ben (51.5007°N, 0.1246°W)
let libertyLatitudes: [Float64] = [0.7101605100]
let libertyLongitudes: [Float64] = [-1.2923203180]
let bigBenLatitudes: [Float64] = [0.8988567821]
let bigBenLongitudes: [Float64] = [-0.0021746802]

let liberty = try VincentysPackedMatrix(latitudes: libertyLatitudes.span, longitudes: libertyLongitudes.span)
let bigBen = try VincentysPackedMatrix(latitudes: bigBenLatitudes.span, longitudes: bigBenLongitudes.span)
let ellipsoidal = try liberty.vincentysPacked(bigBen) // ≈ 5,589,857 m on WGS-84
```

The free functions `haversinesPacked(_:_:_:)` and `vincentysPacked(_:_:_:)` write into a caller-owned `MatrixSpan<Float64>`.

## Runtime Dispatch

Capability detection is exposed directly for diagnostics and tests:

```swift
import NumKong

// `capabilitiesEnabled` is what dispatch runs within: detected on this CPU AND compiled into the binary.
let enabled = try Device.cpu.capabilitiesEnabled
print(enabled)                 // like "serial,neon,neonhalf,neonfhm,neonsdot"
print(enabled.contains(.neon)) // `Capabilities` is an `OptionSet`

// The two raw axes, when you specifically mean one of them:
let onThisCpu = try Device.cpu.capabilitiesDetected
let inThisBinary = Device.cpu.capabilitiesCompiled

// Set up each thread that runs kernels:
try Device.cpu.configureThread(enabled)

// GPUs are devices too, by their runtime's own ordinal:
for ordinal in 0..<(try Device.count(.metal)) {
    print(try Device(kind: .metal, ordinal: ordinal).capabilitiesEnabled) // like "metal,apple9"
}
```

- `Device.cpu` is the host CPU, and `Device(kind:ordinal:)` any device `Device.count(_:)` counts, zero of them without a GPU, throwing an `Error` past the last one.
- `capabilitiesDetected` is what the device can execute, from CPUID or HWCAP on the CPU.
- `capabilitiesCompiled` is what this binary contains, from the ISA probes at build time, and on a GPU only the code that device runs.
- `capabilitiesEnabled` is what dispatch runs within, both axes at once, which the library settles for the CPU as it loads, and on the CPU always contains `.serial`.
  Every CPU kernel call passes `Capabilities.cpus`, which the library clamps to it, so the module keeps no mask of its own.
- `configureThread(_:)` sets per-thread state such as Intel AMX tiles for the given CPU capabilities, usually the enabled ones.

Reach for `capabilitiesEnabled` unless you specifically mean one of the raw axes.
`capabilitiesDetected` describes the machine and says nothing about whether a kernel was compiled in, so a build whose ISA probes failed still reports your CPU's full feature set while containing no SIMD kernels at all.

You usually do not need to branch on this in application code.
The native layer still selects the best enabled kernel automatically.
