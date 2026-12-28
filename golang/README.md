# NumKong for Go

NumKong's Go binding gives you native SIMD-accelerated kernels without building a custom cGo shim.
It covers dot products, dense distances, geospatial helpers, packed matrix kernels, symmetric self-similarity, binary set metrics, probability metrics, and MaxSim late interaction through a slice-based API that fits naturally into Go's numeric idioms.

## Quickstart

This program scores two `float32` slices, and every result comes back widened to `float64`:

```go
package main

import (
	"fmt"

	nk "github.com/ashvardanian/NumKong/golang"
)

func main() {
	a := []float32{1, 2, 3}
	b := []float32{4, 5, 6}

	dot, err := nk.DotF32(a, b)
	if err != nil {
		panic(err)
	}
	fmt.Println(dot) // 32, widened to float64
}
```

## Highlights

__Slice-based API.__
Plain Go slices are the input model.
__Widened outputs.__
`int8` and `float32` storage widens into safer return types.
__Packed matrix kernels.__
GEMM-like batch workloads with pack-once-reuse-many semantics via `DotsPackedMatrix`.
__Symmetric self-similarity.__
SYRK-like kernels that skip duplicate `(i, j)` and `(j, i)` work.
__MaxSim late interaction.__
ColBERT-style scoring with pre-packed queries and documents via `MaxSimPackedMatrix`.
__Binary set metrics.__
Hamming and Jaccard on packed bit vectors and set-hash vectors.
__Probability metrics.__
Kullback-Leibler divergence and Jensen-Shannon distance.
__Geospatial included.__
`HaversinesPackedMatrix` and `VincentysPackedMatrix` are part of the same package.
__Capability bits exposed.__
You can inspect the runtime SIMD surface from Go.

## Ecosystem Comparison

| Feature                      | NumKong                    | [GoNum][gonum]                          |
| :--------------------------- | :------------------------- | :-------------------------------------- |
| Operation families           | dots, distances and more ¹ | dots, distances, some statistics        |
| Precision                    | sub-byte to Float64 ²      | Float64 only                            |
| Runtime SIMD dispatch        | per call ³                 | none, some hand-written assembly        |
| Packed matrix, GEMM-like     | `DotsPackedMatrix` ⁴       | `mat.Dense.Mul`, no persistent packing  |
| Symmetric kernels, SYRK-like | skips duplicate pairs ⁵    | no duplicate-pair skipping              |
| Memory model                 | caller-owned slices ⁶      | allocates internally, in many functions |
| Host-side parallelism        | reusable `WorkerPool` ⁷    | partial, in `gonum/optimize`            |

> ¹ Dots, distances, binary, probability, geospatial and MaxSim.
> ² BFloat16 through sub-byte types widen automatically, and sums are Kahan-compensated.
> ³ The highest capability the CPU runs and the build holds, across x86, Arm, RISC-V, Power and LoongArch.
> ⁴ Pack once, then reuse the packed form across query batches.
> ⁵ Up to 2x faster for self-distances.
> ⁶ cGo passes pointers without copying.
> ⁷ For packed and symmetric batch operations.

[gonum]: https://github.com/gonum/gonum

## Installation

The Go binding links the prebuilt static NumKong library through cGo, so programs carry it whole.
Install `libnumkong_static.a` from the latest release, the `.deb` on Linux or the archive on macOS, or build it with `cmake --build --preset release_shared --target numkong_static` and copy it next to the Go sources.
An archive elsewhere, like the one `NUMKONG_LIBRARY_DIR` names for the Rust crate, links through `CGO_LDFLAGS="-L$NUMKONG_LIBRARY_DIR"`.

Import the subpackage from the root module:

    import nk "github.com/ashvardanian/NumKong/golang"

The module path is `github.com/ashvardanian/NumKong`.
The Go binding lives under `github.com/ashvardanian/NumKong/golang`.

CGO must be enabled (the default).
Any C99-capable compiler that cGo supports works: GCC or Clang, and MinGW-w64 on Windows.

## Dot Products

Dot products cover `float64`, `float32`, `int8`, and `uint8`.

```go
package main

import (
	"fmt"

	nk "github.com/ashvardanian/NumKong/golang"
)

func main() {
	a64 := []float64{1, 2, 3}
	b64 := []float64{4, 5, 6}
	fmt.Println(nk.DotF64(a64, b64))

	a32 := []float32{1, 2, 3}
	b32 := []float32{4, 5, 6}
	fmt.Println(nk.DotF32(a32, b32)) // widened to float64

	a8 := []int8{1, 2, 3, 4}
	b8 := []int8{4, 3, 2, 1}
	fmt.Println(nk.DotI8(a8, b8)) // widened to int32

	au := []uint8{1, 2, 3, 4}
	bu := []uint8{4, 3, 2, 1}
	fmt.Println(nk.DotU8(au, bu)) // widened to uint32
}
```

`DotF32` returns `float64`.
`DotI8` returns `int32`.
`DotU8` returns `uint32`.
Those widened outputs are deliberate.

## Dense Distances

The dense distance family includes squared Euclidean, Euclidean, and angular distance.
Each metric supports `float64`, `float32`, `int8`, and `uint8`.

```go
package main

import (
	"fmt"

	nk "github.com/ashvardanian/NumKong/golang"
)

func main() {
	a := []float64{1, 2, 3, 4}
	b := []float64{4, 3, 2, 1}

	fmt.Println(nk.SqEuclideanF64(a, b))
	fmt.Println(nk.EuclideanF64(a, b))
	fmt.Println(nk.AngularF64(a, b))
}
```

The `int8` and `uint8` families widen their outputs.
`AngularF32` and `EuclideanF32` return `float64`.
`AngularI8`, `AngularU8`, `EuclideanI8`, `EuclideanU8` return `float32`.
`SqEuclideanI8` and `SqEuclideanU8` return `uint32`.
The `F16` and `BF16` families take `Float16` and `BFloat16` bits and return `float32`.
`SqEuclideanU1` counts the differing bits of two packed binary vectors.

## Set Similarity

Hamming and Jaccard distances for binary and set-hash vectors.

```go
// Byte-level Hamming distance
a := []uint8{1, 2, 3, 4}
b := []uint8{1, 0, 3, 5}
fmt.Println(nk.HammingU8(a, b)) // 2 <nil>

// Bit-level Hamming distance (packed binary vectors)
x := []byte{0xFF}
y := []byte{0x0F}
fmt.Println(nk.HammingU1(x, y, 8)) // 4 <nil>

// Bit-level Jaccard distance
fmt.Println(nk.JaccardU1(x, y, 8)) // 0.5 <nil>

// Set-hash Jaccard (MinHash-style)
h16a := []uint16{1, 2, 3, 4}
h16b := []uint16{3, 4, 5, 6}
fmt.Println(nk.JaccardU16(h16a, h16b))

h32a := []uint32{10, 20, 30}
h32b := []uint32{30, 40, 50}
fmt.Println(nk.JaccardU32(h32a, h32b))
```

## Probability Metrics

Kullback-Leibler divergence and Jensen-Shannon distance for probability distributions.

```go
package main

import (
	"fmt"

	nk "github.com/ashvardanian/NumKong/golang"
)

func main() {
	p := []float64{0.25, 0.25, 0.25, 0.25}
	q := []float64{0.1, 0.2, 0.3, 0.4}

	fmt.Println(nk.KullbackLeiblerF64(p, q)) // KL divergence
	fmt.Println(nk.JensenShannonF64(p, q))   // JS distance (symmetric)
}
```

`KullbackLeiblerF64` and `JensenShannonF64` take `[]float64` and return `float64`.
`KullbackLeiblerF32` and `JensenShannonF32` take `[]float32` and return `float64` (widened).

## Geospatial Metrics

`HaversinesPackedMatrix` and `VincentysPackedMatrix` pack a set of points once, and `Shape()` reads their point count back.
`HaversinesPackedF64` and `VincentysPackedF64` score every point of one pack against every point of another.
Inputs are in radians.
Outputs are written into caller-owned slices, one row of distances per point of the first pack.

```go
package main

import (
	"fmt"

	nk "github.com/ashvardanian/NumKong/golang"
)

func main() {
	// Statue of Liberty (40.6892°N, 74.0445°W) → Big Ben (51.5007°N, 0.1246°W)
	libertyLatitudes := []float64{0.7101605100}
	libertyLongitudes := []float64{-1.2923203180}
	bigBenLatitudes := []float64{0.8988567821}
	bigBenLongitudes := []float64{-0.0021746802}
	distances := make([]float64, 1)

	liberty, err := nk.NewVincentysPackedMatrixF64(libertyLatitudes, libertyLongitudes)
	if err != nil {
		panic(err)
	}
	bigBen, err := nk.NewVincentysPackedMatrixF64(bigBenLatitudes, bigBenLongitudes)
	if err != nil {
		panic(err)
	}
	if err := nk.VincentysPackedF64(liberty, bigBen, distances); err != nil {
		panic(err)
	}
	fmt.Println(distances[0]) // ≈ 5,589,857 m on WGS-84
}
```

The output slice is caller-owned.
That keeps allocation behavior explicit and predictable.

## Matrix Kernels

Packed kernels are the main batch-throughput path.
The `DotsPackedMatrix` struct owns the packed bytes and records their dtype.
`Shape()` reads the column count and depth from the pack.

```go
package main

import (
	"fmt"

	nk "github.com/ashvardanian/NumKong/golang"
)

func main() {
	rows, columns, depth := 4, 8, 16
	a := make([]float32, rows*depth)     // 4 query vectors of dimension 16
	b := make([]float32, columns*depth)  // 8 database vectors of dimension 16

	// Fill with sample data
	for i := range a { a[i] = float32(i % 7) }
	for i := range b { b[i] = float32(i % 5) }

	// Pack the right-hand side (once, reuse across batches)
	bPacked, err := nk.NewDotsPackedMatrixF32(b, columns, depth)
	if err != nil {
		panic(err)
	}

	// Compute A × Bᵀ
	c := make([]float64, rows*columns)
	if err := nk.DotsPackedF32(a, bPacked, c, rows); err != nil {
		panic(err)
	}

	// Angular and Euclidean distances use the same DotsPackedMatrix
	angDist := make([]float64, rows*columns)
	if err := nk.AngularsPackedF32(a, bPacked, angDist, rows); err != nil {
		panic(err)
	}

	eucDist := make([]float64, rows*columns)
	if err := nk.EuclideansPackedF32(a, bPacked, eucDist, rows); err != nil {
		panic(err)
	}

	fmt.Println(c[:columns]) // first row of the result matrix
}
```

`DotsPackedF64` takes `[]float64` and produces `[]float64`.
`DotsPackedF32` takes `[]float32` and produces `[]float64` (widened).
`DotsPackedI8` takes `[]int8` and produces `[]int32` (widened).
`DotsPackedU8` takes `[]uint8` and produces `[]uint32` (widened).
The same widening pattern applies to `AngularsPacked*` and `EuclideansPacked*` variants.

For training C = A × Bᵀ, `NewDotsPackedMatrixTransposedBF16` packs a weight from B itself, read as its transpose.
`DotsPackedGradientsBF16` then writes both `float32` gradients, of A and of B, from the gradient of C.
`BFloat16` and `Float16` slices hold raw bit patterns, and the `F16` and `F32` variants follow the same shape.

```go
aBits := []nk.BFloat16{0x3F80, 0x4000, 0x4040, 0x4080} // A: 2×2, the values 1, 2, 3 and 4
bBits := []nk.BFloat16{0x3F80, 0, 0x4000, 0x3F80, 0xBF80, 0x4040} // B: 3×2
cGradient := []float32{1, -2, 0.5, 3, 1, -1} // 2×3
bTransposed, err := nk.NewDotsPackedMatrixTransposedBF16(bBits, 2, 3)
if err != nil {
	panic(err)
}
aGradient, bGradient := make([]float32, 2*2), make([]float32, 3*2)
if err := nk.DotsPackedGradientsBF16(aBits, bTransposed, cGradient, aGradient, bGradient, 2); err != nil {
	panic(err)
}
```

## Symmetric Kernels for SYRK-Like Workloads

Symmetric kernels compute self-similarity or self-distance matrices.
They skip duplicate `(i, j)` and `(j, i)` pairs, filling only the upper triangle and mirroring the result.

```go
package main

import (
	"fmt"

	nk "github.com/ashvardanian/NumKong/golang"
)

func main() {
	n, depth := 4, 8
	vectors := make([]float32, n*depth)
	for i := range vectors { vectors[i] = float32(i % 5) }

	// Gram matrix: all-pairs dot products
	gram := make([]float64, n*n)
	if err := nk.DotsSymmetricF32(vectors, n, depth, gram); err != nil {
		panic(err)
	}

	// Angular distance matrix
	angDist := make([]float64, n*n)
	if err := nk.AngularsSymmetricF32(vectors, n, depth, angDist); err != nil {
		panic(err)
	}

	// Euclidean distance matrix
	eucDist := make([]float64, n*n)
	if err := nk.EuclideansSymmetricF32(vectors, n, depth, eucDist); err != nil {
		panic(err)
	}

	fmt.Println("gram[0]:", gram[0])
	fmt.Println("angular[0,1]:", angDist[1])
	fmt.Println("euclidean[0,1]:", eucDist[1])
}
```

Available symmetric variants: `DotsSymmetric{F64,F32,I8,U8}`, `AngularsSymmetric{F64,F32,I8,U8}`, `EuclideansSymmetric{F64,F32,I8,U8}`.

## Binary Packed and Symmetric Kernels

Binary vectors use `[]byte` storage where `depth` is the number of bits.
`DimensionsToValues("u1", depth)` gives the bytes per vector, and `depth` must be a multiple of `DimensionsPerValue("u1")`.
Packing uses `NewDotsPackedMatrixU1`.

```go
package main

import (
	"fmt"

	nk "github.com/ashvardanian/NumKong/golang"
)

func main() {
	n, depth := 4, 64 // 4 vectors of 64 dimensions each
	bytesPerVec := nk.DimensionsToValues("u1", depth)
	vectors := make([]byte, n*bytesPerVec)
	for i := range vectors { vectors[i] = byte(i * 37) }

	// Pack for batch queries
	columns := 2
	queryVectors := vectors[:columns*bytesPerVec]
	queryPacked, err := nk.NewDotsPackedMatrixU1(queryVectors, columns, depth)
	if err != nil {
		panic(err)
	}

	// Hamming distances: n database vectors × columns query vectors
	hammingResult := make([]uint32, n*columns)
	if err := nk.HammingsPackedU1(vectors, queryPacked, hammingResult, n); err != nil {
		panic(err)
	}

	// Jaccard distances
	jaccardResult := make([]float32, n*columns)
	if err := nk.JaccardsPackedU1(vectors, queryPacked, jaccardResult, n); err != nil {
		panic(err)
	}

	// Symmetric Hamming distance matrix
	hammingSym := make([]uint32, n*n)
	if err := nk.HammingsSymmetricU1(vectors, n, depth, hammingSym); err != nil {
		panic(err)
	}

	// Symmetric Jaccard distance matrix
	jaccardSym := make([]float32, n*n)
	if err := nk.JaccardsSymmetricU1(vectors, n, depth, jaccardSym); err != nil {
		panic(err)
	}

	fmt.Println("hamming packed:", hammingResult[:columns])
	fmt.Println("jaccard symmetric[0,1]:", jaccardSym[1])
}
```

## MaxSim

MaxSim is the late-interaction primitive used by systems such as [ColBERT](https://arxiv.org/abs/2004.12832).
It computes the sum of per-query-token maximum cosine similarities across document tokens.
The result is an angular distance: `sum(1 - max_cosine)`.

The `MaxSimPackedMatrix` struct reads the vector count and depth from its packed buffer with `Shape()`.

```go
package main

import (
	"fmt"

	nk "github.com/ashvardanian/NumKong/golang"
)

func main() {
	queryTokens, docTokens, depth := 4, 8, 16

	queries := make([]float32, queryTokens*depth)
	docs := make([]float32, docTokens*depth)
	for i := range queries { queries[i] = float32(i%5) + 1 }
	for i := range docs { docs[i] = float32(i%3) + 1 }

	// Pack both sides
	qPacked, err := nk.NewMaxSimPackedMatrixF32(queries, queryTokens, depth)
	if err != nil {
		panic(err)
	}
	dPacked, err := nk.NewMaxSimPackedMatrixF32(docs, docTokens, depth)
	if err != nil {
		panic(err)
	}

	// Compute MaxSim score
	score, err := nk.MaxSimF32(qPacked, dPacked)
	if err != nil {
		panic(err)
	}
	fmt.Println("MaxSim score:", score)
}
```

## Parallelism

`WorkerPool` provides pre-pinned goroutines with pre-configured SIMD state.
Create once, reuse across batch calls, close when done; closing again does nothing.
The pool amortizes `Device.ConfigureThread` + `LockOSThread` cost across all batch operations.

```go
package main

import (
	"fmt"

	nk "github.com/ashvardanian/NumKong/golang"
)

func main() {
	columns, depth, totalQueries := 1024, 128, 10000

	db := make([]float32, columns*depth)
	queries := make([]float32, totalQueries*depth)
	for i := range db { db[i] = float32(i%7) * 0.1 }
	for i := range queries { queries[i] = float32(i%11) * 0.1 }

	dbPacked, err := nk.NewDotsPackedMatrixF32(db, columns, depth)
	if err != nil {
		panic(err)
	}

	// Create a reusable pool (defaults to GOMAXPROCS workers)
	pool := nk.NewWorkerPool(8)
	defer pool.Close()

	// Packed batch operations dispatch to the pool
	results := make([]float64, totalQueries*columns)
	if err := dbPacked.DotsF32WithPool(queries, results, totalQueries, pool); err != nil {
		panic(err)
	}

	// Angular and Euclidean distances use the same pool
	angResults := make([]float64, totalQueries*columns)
	if err := dbPacked.AngularsF32WithPool(queries, angResults, totalQueries, pool); err != nil {
		panic(err)
	}

	fmt.Println("first result row:", results[:columns])
}
```

Symmetric operations also support pool-based parallelism:

```go
n, depth := 1000, 128
vectors := make([]float32, n*depth)
gram := make([]float64, n*n)

pool := nk.NewWorkerPool(0) // 0 = GOMAXPROCS
defer pool.Close()

if err := nk.DotsSymmetricF32WithPool(vectors, n, depth, gram, pool); err != nil {
	panic(err)
}
```

For one-off parallel work without a pool, you can still use `ConfigureThread` directly:

```go
go func() {
	enabled, _ := nk.CPU().CapabilitiesEnabled()
	unlock, _ := nk.CPU().ConfigureThread(enabled) // lock thread + configure SIMD
	defer unlock()                                 // release the OS thread on return
	if err := nk.DotsPackedF32(queries, dbPacked, results, rows); err != nil {
		panic(err)
	}
}()
```

## Runtime Dispatch

A `Device` is the host CPU, from `CPU()`, or a GPU by its runtime's own ordinal, from `NewDevice(DeviceCUDA, 0)` and its `DeviceROCm` and `DeviceMetal` twins, counted by `CountDevices`, zero without one.
`Device.ConfigureThread` pins the current goroutine to an OS thread via `runtime.LockOSThread`, enables the CPU-specific state the given capabilities need, such as Intel AMX tiles, then returns an unlock function, or an error with the thread already unlocked.
Goroutines can migrate between OS threads, so thread-local state (AMX tiles) would be lost without pinning.

```go
cpu := nk.CPU()
enabled, _ := cpu.CapabilitiesEnabled()   // what dispatch runs within: detected on this CPU and compiled in
unlock, _ := cpu.ConfigureThread(enabled) // lock thread, configure what dispatch uses
defer unlock()                            // release the OS thread on return

fmt.Println(enabled)                 // like "serial,neon,neonhalf,neonfhm,neonsdot"
fmt.Println(enabled.Has(nk.CapNEON)) // test one capability

if gpu, err := nk.NewDevice(nk.DeviceMetal, 0); err == nil {
	fmt.Println(gpu.CapabilitiesEnabled()) // like "metal,apple9"
}
```

`CapabilitiesDetected` and `CapabilitiesCompiled` report the two raw axes, what the device executes and what this binary contains, on a GPU only the code that device runs.
Every kernel call passes `CapCPUs`, which the library clamps to the CPU's `CapabilitiesEnabled`, settled as it loads, so the package keeps no mask of its own.
Every capability is a typed `Capability` constant, like `CapSerial`, `CapNEON`, `CapHaswell`, `CapSapphireAMX`, `CapSME`, `CapAmpere`, and `CapApple9`, and `CapCPUs`, `CapGPUs`, and `CapAny` group them.
These are useful for logging the active platform or gating optional benchmark paths.

## cGo Integration Notes

This package is a cGo wrapper over the C library.
That means a few rules matter:

- Input slices must have matching lengths where the API expects paired vectors.
- Every kernel returns an error for mismatched or short slices, zero-sized packs and kernel failures.
- Scalar functions return zero for empty slices.
- The slice backing arrays remain owned by Go.
- `DotsPackedMatrix`, `MaxSimPackedMatrix`, `HaversinesPackedMatrix` and `VincentysPackedMatrix` own their packed buffers.
- Constructors validate that input slices are large enough for the given dimensions.
- Batch functions validate both input and output slice sizes.
- Symmetric output matrices must be n × n in size.

### Memory Safety

Go automatically pins slice backing arrays for the duration of each cGo call.
No `runtime.Pinner` or manual pinning is needed from the caller.

`DotsPackedMatrix` and `MaxSimPackedMatrix` hold strong Go references to their `[]byte` buffers.
This keeps the packed data alive for garbage collection as long as the struct is reachable.

Memory footprint in Go is easiest to think about in two layers.
The slice header is the ordinary Go slice header.
The payload is the backing array you already own.
NumKong does not wrap those slices in extra heap-owning tensor objects in this binding.
