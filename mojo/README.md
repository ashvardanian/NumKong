# NumKong for Mojo

NumKong's Mojo package binds the C interface in `c/numkong/`, opening the shared library with `dlopen` rather than linking it, so a consumer builds with no linker flags of its own.
Spans and matrix views name the kind of their elements at compile time, so a verb without a kernel for a kind fails to compile.
Packs, workspaces and results belong to the caller, and every verb takes the stream it runs on last.

## Quickstart

This program prepares the calling thread for the kernels, then takes the dot product of two `Float32` lists:

```mojo
from numkong import CPUStream, Library, dot

def main() raises:
    var cpu = CPUStream(Library())
    cpu.configure_thread()
    var a: List[Float32] = [1, 2, 3]
    var b: List[Float32] = [4, 5, 6]
    print("dot =", dot(a, b, cpu))
```

## Highlights

__Kinds checked at compile time.__
`ScalarKind` tells bits, nibbles and FP8 formats apart even where all of them are stored in `UInt8`.
__Wide results.__
The result type follows the input kind, so `Int8` products add up in `Int32` and `Float32` ones in `Float64`.
__No hidden allocations.__
Verbs that need scratch have a `_workspace` twin that sizes it, and the caller passes the memory.
__One verb for every device.__
The type of the stream names its vendor, and the same call queues on a GPU.
__No hidden thread pool.__
Matrix verbs take ranges of rows, which your threads split.

## Ecosystem Comparison

| Feature               | NumKong                           | Loops over the standard library's `SIMD` |
| :-------------------- | :-------------------------------- | :--------------------------------------- |
| Instruction set       | picked at run time, per call      | picked at compile time                   |
| Precision             | widened by the kernel             | that of the element, unless you cast     |
| Sub-byte kinds        | bits, nibbles, FP6 and FP4        | unpacked by hand                         |
| Block-scaled kinds    | NVFP4 and the MX formats          | unpacked by hand                         |
| Matrix products       | pack once, reuse across batches   | written by hand                          |
| Host-side parallelism | your threads, over ranges of rows | your threads                             |

## Installation

The package needs Mojo 1.3, through [Pixi](https://pixi.sh), on Linux x86-64, Linux AArch64 or macOS on Apple silicon.
Pixi builds it from source, and the library arrives as its run dependency, in the environment prefix `mojo build` bakes as runpath:

```toml
[workspace]
preview = ["pixi-build"]

[dependencies]
numkong_mojo = { git = "https://github.com/ashvardanian/NumKong", subdirectory = "mojo", tag = "v8.0.0-rc.1" }
```

From a checkout, `pixi run test` builds the library through the repository's CMake preset and runs `mojo/test.mojo` against it.
Any CMake option goes to `configure` once and stays for every later run:

```sh
pixi run configure -D NUMKONG_MARCH=native
pixi run test
```

A project installing the package passes the same options as `package.build.config.extra-args` of its `numkong` dependency, since Pixi hides the shell's variables from package builds.

## Compilation and Backend Selection

CMake compiles every CPU capability its probes accept into one shared library, and each call picks among them.
To use a library you built yourself, put its folder on the loader's path, such as `LD_LIBRARY_PATH`, and import the package from `mojo/`:

```sh
cmake --preset release_shared
cmake --build --preset release_shared --target numkong_shared
LD_LIBRARY_PATH=build_release_shared mojo run -I mojo program.mojo
```

`Library()` raises `LIBRARY_MISSING` when the loader finds nothing, `VERSION_MISMATCH` for another major version, and `SYMBOL_MISSING` when an entry point is absent.
`library.compiled(kind)` tells whether that build kept the kernels of a kind.
The Pixi package holds the CPU kernels alone, so a GPU needs a library configured with `NUMKONG_CUDA_ARCH`, `NUMKONG_ROCM_ARCH` or `NUMKONG_METAL_ARCH`.

### WebAssembly

The package targets Linux and macOS only.

## Runtime Dispatch

A stream holds the capabilities its calls may use, which are those the device has and the library was compiled for.
Pass `capabilities` to narrow them, as when comparing a kernel with its serial twin:

```mojo
from numkong import Capabilities, CPUStream, Library

def main() raises:
    var library = Library()
    var cpu = CPUStream(library)
    cpu.configure_thread()
    print("dispatching to", library.capabilities_name(cpu.capabilities()))
    if cpu.capabilities().contains(Capabilities.SAPPHIREAMX):
        print("AMX enabled")

    var serial = CPUStream(library, capabilities=Capabilities.SERIAL)
    print("dispatching to", library.capabilities_name(serial.capabilities()))
```

`library.capabilities_detected`, `capabilities_compiled` and `capabilities_enabled` answer for any device of a vendor.
A pack is laid out for the capabilities of its allocator's stream, and a stream of others gets `MISSING_KERNEL`.
`HeapAllocator` stands for every capability of the CPU, so a narrowed `CPUStream` takes no packs.
Call `configure_thread` once on every thread that runs kernels, as AMX needs its permission from the system.

`CUDAStream`, `HIPStream` and `MetalStream` open a queue on one GPU, and raise `MISSING_GPU` when none answers.
Their `UnifiedAllocator`, `PinnedAllocator` and `DeviceAllocator` twins, like `CUDAUnifiedAllocator`, place vectors and packs in memory that device reaches.
Verbs return once queued, and `synchronize` waits for them and raises what failed.
Each result needs a `Vector` of its own, as Mojo refuses two mutable spans of one.
The forms of `moments` and `minmax` that take spans for their results run on any stream.

```mojo
from numkong import CUDAStream, CUDAUnifiedAllocator, Library, Vector, add

def main() raises:
    var cuda = CUDAStream(Library())
    var a = Vector[DType.float32](CUDAUnifiedAllocator(cuda), 1024)
    var sums = Vector[DType.float32](CUDAUnifiedAllocator(cuda), 1024)
    var numbers = a.span()
    for index in range(1024):
        numbers[index] = Float32(index)
    add(numbers, numbers, sums.span(), cuda)
    cuda.synchronize()
    var results = sums.span()
    print(results[1023])
```

## Core Traits

`Allocator` is the one trait to implement, for packs and vectors in memory of your own.
Operands that may be left out come as empty spans.
Verbs are free functions, named as in C++, and infer the kind from the element type.
Name the kind where the storage is ambiguous, as for bits kept in bytes:

```mojo
from numkong import CPUStream, Library, ScalarKind, dot, jaccard, jensenshannon

def main() raises:
    var cpu = CPUStream(Library())
    var a: List[Float32] = [1, 2, 3]
    var b: List[Float32] = [4, 5, 6]
    print(dot(a, b, cpu))

    var bits_a: List[UInt8] = [0b11110000, 0b00001111]
    var bits_b: List[UInt8] = [0b11110000, 0b11110000]
    print(jaccard[kind=ScalarKind.U1X8](bits_a, bits_b, cpu))

    var p: List[Float32] = [0.2, 0.3, 0.5]
    var q: List[Float32] = [0.1, 0.3, 0.6]
    print(jensenshannon(p, q, cpu))
```

Verbs raise an `Error` whose `status` compares with constants like `Status.UNEXPECTED_DIMENSIONS`.

## Dot Products

`dot` takes real, complex, packed and block-scaled vectors, and `vdot` conjugates the first complex one:

```mojo
from std.complex import ComplexScalar
from numkong import CPUStream, Library, dot, vdot

def main() raises:
    var cpu = CPUStream(Library())
    comptime Complex = ComplexScalar[DType.float32]
    var a: List[Complex] = [Complex(1, 2), Complex(3, 4)]
    var b: List[Complex] = [Complex(5, 6), Complex(7, 8)]
    var product = dot(a, b, cpu)
    var conjugated = vdot(a, b, cpu)  # like numpy.vdot
    print(product.re, product.im)
    print(conjugated.re, conjugated.im)
```

## Dense Distances

`sqeuclidean`, `euclidean` and `angular` return wider numbers than they read:

```mojo
from numkong import CPUStream, Library, euclidean

def main() raises:
    var cpu = CPUStream(Library())
    var a: List[Int8] = [1, 2, 3, 4]
    var b: List[Int8] = [4, 3, 2, 1]
    print(euclidean(a, b, cpu))  # a float, not Int8
```

`E2M1X2` has `sqeuclidean` alone.
Block-scaled vectors come as views of one row that carry the codes and the scales together:

```mojo
from numkong import BlockScaledMatrix, CPUStream, HeapAllocator, Library, MatrixView, ScalarKind, angular, cast

def main() raises:
    var cpu = CPUStream(Library())
    var values: List[Float32] = [float for float in [Float32(1), 2, 3, 4] for _ in range(16)]
    var quantized = BlockScaledMatrix[ScalarKind.NVFP4](HeapAllocator(), 1, 64)
    cast(MatrixView.of(values, 64), quantized.span(), cpu)
    print(angular(quantized.view(), quantized.view(), cpu))
```

## Scalar Types

Mojo's own types name most kinds, and `UInt8` stores the rest:

| `ScalarKind`                    | Stored in               | Values per element |
| :------------------------------ | :---------------------- | -----------------: |
| `F64`, `F32`, `F16`, `BF16`     | the float of that width |                  1 |
| `I8` to `I64`, `U8` to `U64`    | the integer             |                  1 |
| `F64C`, `F32C`, `F16C`, `BF16C` | `ComplexScalar`         |                  1 |
| `E4M3`, `E5M2`, `E2M3`, `E3M2`  | `UInt8`                 |                  1 |
| `E2M1X2`, `I4X2`, `U4X2`        | `UInt8`                 |                  2 |
| `U1X8`                          | `UInt8`                 |                  8 |

Block-scaled kinds keep one more byte per block, the scale:

| `ScalarKind`                                                | Dimensions per block |
| :---------------------------------------------------------- | -------------------: |
| `NVFP4`                                                     |                   16 |
| `MXFP8E5M2`, `MXFP8E4M3`, `MXFP6E3M2`, `MXFP6E2M3`, `MXFP4` |                   32 |

`kind.bytes_for(dimensions)` and `kind.dimensions_in(bytes)` convert between the two sizes.
`sqrt`, `rsqrt`, `fma`, `order`, `saturating_add` and `saturating_mul` work on single numbers, rounding as the kernels do.

## Set Similarity

`hamming` counts the positions that differ and `jaccard` gives a distance, over bits, bytes or MinHash signatures of `UInt16` and `UInt32`.
On bits, `dot` counts those in common:

```mojo
from numkong import CPUStream, Library, ScalarKind, dot, hamming, jaccard

def main() raises:
    var cpu = CPUStream(Library())
    var a: List[UInt8] = [0b10101010, 0b11110000]
    var b: List[UInt8] = [0b10101110, 0b11000000]
    print(hamming[kind=ScalarKind.U1X8](a, b, cpu))
    print(jaccard[kind=ScalarKind.U1X8](a, b, cpu))
    print(dot[kind=ScalarKind.U1X8](a, b, cpu))

    var signature: List[UInt32] = [1, 2, 3, 4]
    var other: List[UInt32] = [1, 2, 3, 9]
    print(jaccard(signature, other, cpu))
```

## Probability Metrics

The Kullback-Leibler divergence depends on which distribution comes first, and the Jensen-Shannon distance does not:

```mojo
from numkong import CPUStream, Library, jensenshannon, kullbackleibler

def main() raises:
    var cpu = CPUStream(Library())
    var p: List[Float32] = [0.2, 0.3, 0.5]
    var q: List[Float32] = [0.1, 0.3, 0.6]
    print(kullbackleibler(p, q, cpu), kullbackleibler(q, p, cpu))
    print(jensenshannon(p, q, cpu), jensenshannon(q, p, cpu))
```

## Geospatial Metrics

Inputs are latitudes and longitudes in radians, and outputs are meters.
Each set of points is packed once, and every row point is measured against every column point:

```mojo
from numkong import CPUStream, HeapAllocator, Library, MatrixSpan, VincentysPackedMatrix, vincentys_pack, vincentys_packed

def main() raises:
    var cpu = CPUStream(Library())
    var liberty_latitudes: List[Float64] = [0.7101605100]
    var liberty_longitudes: List[Float64] = [-1.2923203180]
    var big_ben_latitudes: List[Float64] = [0.8988567821]
    var big_ben_longitudes: List[Float64] = [-0.0021746802]
    var liberty = VincentysPackedMatrix(HeapAllocator())
    var big_ben = VincentysPackedMatrix(HeapAllocator())
    vincentys_pack(liberty_latitudes, liberty_longitudes, liberty, cpu)
    vincentys_pack(big_ben_latitudes, big_ben_longitudes, big_ben, cpu)
    var meters: List[Float64] = [0]
    vincentys_packed(liberty, big_ben, MatrixSpan.of(meters, 1), cpu)
    print(meters[0])
```

`haversines_pack` and `haversines_packed` do the same on a sphere, faster and less exact.
`sqeuclideans3d` measures interleaved `[x, y, z]` points without a pack, exactly for `Int32` coordinates.
`terrain_pack` prepares a grid of heights for `terrain_heights_packed`, which reads the ground between its cells, and `clearances_packed`, which tells how far a line of sight stays above it.

## Curved Metrics

`bilinear` and `mahalanobis` weigh dimensions by a square matrix, row after row:

```mojo
from numkong import CPUStream, Library, bilinear, mahalanobis

def main() raises:
    var cpu = CPUStream(Library())
    var a: List[Float32] = [3, 1]
    var b: List[Float32] = [0, 5]
    var metric: List[Float32] = [1, 0, 0, 2]
    print(bilinear(a, b, metric, cpu))
    print(mahalanobis(a, b, metric, cpu))
```

## Tensors and Views

`Vector`, `Matrix` and `BlockScaledMatrix` own memory from an allocator, and packs own only their bytes.
Views end in `View` to read and in `Span` to write, over memory you keep:

| Rows         | Owner               | To read                 | To write                |
| :----------- | :------------------ | :---------------------- | :---------------------- |
| Plain        | `Matrix`            | `MatrixView`            | `MatrixSpan`            |
| Block-scaled | `BlockScaledMatrix` | `BlockScaledMatrixView` | `BlockScaledMatrixSpan` |

- `matrix.view()` and `matrix.span()` borrow an owner of either family.
- `MatrixView.of(values, columns)` takes rows laid back to back.
- `MatrixView.of[stored=kind](codes, columns)` names the kind that the storage hides.
- `BlockScaledMatrixView[kind].of(codes, scales, columns)` takes codes and scales you keep.
- `with_tensor_scale(scale)` adds the third part of NVFP4, which is 1 without it.
- `rows_between(begin, end)` narrows any view to a range of rows.

A view of values that do not divide into whole rows raises `UNEXPECTED_DIMENSIONS`.
A new `Vector` or matrix holds undefined elements until something writes them.
A `cast` on the CPU derives the NVFP4 scale of the tensor, so quantize a tensor in one call rather than by ranges of rows.

## Elementwise and Reductions

`scale`, `add`, `blend` and `fma` write weighted sums, and their `_inplace` twins write over their first input:

```mojo
from numkong import CPUStream, Library, blend, scale_inplace

def main() raises:
    var cpu = CPUStream(Library())
    var a: List[Float32] = [1, 2, 3, 4]
    var b: List[Float32] = [2, 2, 2, 2]
    var blended = List[Float32](length=4, fill=0)
    blend(a, b, 0.25, 0.75, blended, cpu)
    scale_inplace(blended, 2, 1, cpu)
    print(blended)
```

A GPU reads the factors on the device, so there they come as spans of one element.
`rmsnorm`, `swiglu`, `crossentropy` and their `_gradients` serve training, and `rmscast` normalizes rows into a narrower kind.

## Trigonometry

`sin`, `cos` and `atan` take radians, and have `_inplace` twins as well:

```mojo
from numkong import CPUStream, Library, cos, sin_inplace

def main() raises:
    var cpu = CPUStream(Library())
    var angles: List[Float32] = [0, 1, 2, 3]
    var cosines = List[Float32](length=4, fill=0)
    cos(angles, cosines, cpu)
    sin_inplace(angles, cpu)
    print(cosines, angles)
```

## Moments Reductions

`moments` returns the sum and the sum of squares, widened so that neither overflows early:

```mojo
from numkong import CPUStream, Library, moments

def main() raises:
    var cpu = CPUStream(Library())
    var values = List[UInt8](length=1024, fill=255)
    var sums = moments(values, cpu)
    print(sums.sum, sums.sumsq)
```

## Min/Max Reductions

`minmax` returns both extrema with their positions, which are `None` when the input is empty or all NaN.
A stride reads one column of a matrix:

```mojo
from numkong import CPUStream, Library, minmax

def main() raises:
    var cpu = CPUStream(Library())
    var matrix: List[Float32] = [3, 0, 7, 1, 2, 5, 4, -1, 6]
    var extrema = minmax(matrix[1:], cpu, 3)  # the second column
    print(extrema.min_value, extrema.min_index.value())
```

## Sparse Operations

Indices are sorted and unique.
`sparse_intersect` counts those in common, writing them out when given room, and `sparse_dot` multiplies the weights they share:

```mojo
from numkong import CPUStream, Library, sparse_dot, sparse_intersect

def main() raises:
    var cpu = CPUStream(Library())
    var a: List[UInt32] = [1, 3, 5, 7]
    var b: List[UInt32] = [3, 4, 5, 8]
    var a_weights: List[Float32] = [1, 2, 3, 4]
    var b_weights: List[Float32] = [5, 6, 7, 8]
    print(sparse_intersect(a, b, cpu))
    print(sparse_dot(a, b, a_weights, b_weights, cpu))
```

## Matrix Kernels

Pack the right side once, then multiply any number of batches by it.
`angulars_packed` and `euclideans_packed` read the same pack, and on bits `hammings_packed` and `jaccards_packed` do:

```mojo
from numkong import CPUStream, DotsPackedMatrix, HeapAllocator, Library, MatrixSpan, MatrixView, ScalarKind, Vector
from numkong import dots_pack, dots_packed, dots_packed_workspace

def main() raises:
    var cpu = CPUStream(Library())
    cpu.configure_thread()
    var a = List[Float32](length=4 * 512, fill=1)
    var b = List[Float32](length=8 * 512, fill=1)

    var packed = DotsPackedMatrix[ScalarKind.F32](HeapAllocator())
    dots_pack(MatrixView.of(b, 512), packed, cpu)

    var bytes = dots_packed_workspace[ScalarKind.F32](4, 8, 512, cpu).device.fastest_bytes
    var workspace = Vector[DType.uint8](HeapAllocator(), bytes)
    var products = List[Float64](length=4 * 8, fill=0)
    dots_packed(MatrixView.of(a, 512), packed, MatrixSpan.of(products, 8), workspace.span(), cpu)
    print(products[0])
```

`dots_pack_transposed` packs the transposed matrix, and `dots_packed_gradients` writes the gradient of the packed side.
`attention_pack` keeps the keys and values of a batch, `attention_append` grows them while decoding, and `attention_packed` answers queries, with `attention_packed_gradients` for training and `attention_rope` for rotary embeddings.

## Symmetric Kernels

`dots_symmetric`, `angulars_symmetric`, `euclideans_symmetric`, `hammings_symmetric` and `jaccards_symmetric` compare the rows of one matrix with each other.
They write the diagonal and what is right of it, for the rows in a range:

```mojo
from numkong import CPUStream, HeapAllocator, Library, MatrixSpan, MatrixView, ScalarKind, Vector
from numkong import dots_symmetric, dots_symmetric_workspace

def main() raises:
    var cpu = CPUStream(Library())
    cpu.configure_thread()
    var vectors: List[Float32] = [1, 2, 3, 4, 5, 6]
    var bytes = dots_symmetric_workspace[ScalarKind.F32](3, 2, cpu).device.fastest_bytes
    var workspace = Vector[DType.uint8](HeapAllocator(), bytes)
    var gram = List[Float64](length=9, fill=0)
    dots_symmetric(MatrixView.of(vectors, 2), MatrixSpan.of(gram, 3), workspace.span(), cpu)
    print(gram)
```

## MaxSim

`maxsim` is the late interaction of systems like [ColBERT](https://arxiv.org/abs/2004.12832), adding up the angular distance from every query vector to its nearest document vector:

```mojo
from numkong import CPUStream, HeapAllocator, Library, MatrixView, MaxSimPackedMatrix, ScalarKind, maxsim, maxsim_pack

def main() raises:
    var cpu = CPUStream(Library())
    cpu.configure_thread()
    var query: List[Float32] = [1, 0, 0, 1]
    var document: List[Float32] = [1, 0, 1, 1, 0, 2]
    var query_packed = MaxSimPackedMatrix[ScalarKind.F32](HeapAllocator())
    var document_packed = MaxSimPackedMatrix[ScalarKind.F32](HeapAllocator())
    maxsim_pack(MatrixView.of(query, 2), query_packed, cpu)
    maxsim_pack(MatrixView.of(document, 2), document_packed, cpu)
    print(maxsim(query_packed, document_packed, cpu))
```

## Many-to-Many Shape Distances

`shapes_pack` centers point clouds of any sizes and turns them onto their principal axes.
Clouds arrive end to end, cut by offsets that hold one more entry than there are clouds:

```mojo
from numkong import CPUStream, HeapAllocator, Library, MatrixSpan, ScalarKind, ShapesPackedMatrix, Vector
from numkong import chamfers_packed, chamfers_packed_workspace, shapes_pack

def main() raises:
    var cpu = CPUStream(Library())
    var points: List[Float32] = [0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0, 3, 1, 0, 0, 0, 1, 0, 0, 0, 1]
    var offsets: List[UInt32] = [0, 4, 7]
    var packed = ShapesPackedMatrix[ScalarKind.F32](HeapAllocator())
    shapes_pack(points, offsets, packed, cpu)

    var bytes = chamfers_packed_workspace[ScalarKind.F32](4, 4, cpu).device.fastest_bytes
    var workspace = Vector[DType.uint8](HeapAllocator(), bytes)
    var distances = List[Float64](length=4, fill=0)
    var rotations = List[Float32]()  # not wanted here
    chamfers_packed(packed, packed, MatrixSpan.of(distances, 2), rotations, Float64.max, workspace.span(), cpu)
    print(distances)
```

`rmsds_packed`, `hausdorffs_packed`, `wassersteinprocrustes_packed`, `gromovwassersteins_packed` and `warpingprocrustes_packed` read the same packs.
`shapes_pack_normalized` also divides each cloud by its size, `shapes_packed_poses` tells where a cloud was, and `shapes_unpack` restores it.

## Chain Alignments

`alignment` finds the best semiglobal alignment of a similarity matrix with affine gaps, `warping` the cheapest dynamic time warping path of a cost matrix, and `superposition` the rigid motion taking paired points onto each other:

```mojo
from numkong import CPUStream, HeapAllocator, Library, MatrixView, ScalarKind, Vector, warping, warping_workspace

def main() raises:
    var cpu = CPUStream(Library())
    var costs: List[Float64] = [0, 1, 1, 0]
    var path_rows = List[UInt32](length=4, fill=0)
    var path_columns = List[UInt32](length=4, fill=0)
    var count = 0
    var cost = Float64(0)
    var bytes = warping_workspace[ScalarKind.F64](2, 2, cpu).device.fastest_bytes
    var workspace = Vector[DType.uint8](HeapAllocator(), bytes)
    var bands = List[UInt32]()  # no bands
    warping(MatrixView.of(costs, 2), bands, bands, path_rows, path_columns, count, cost, workspace.span(), cpu)
    print(count, cost)
```

Paths need room for as many pairs as the matrix has rows and columns together.

## Tolerance Comparison

The package adds none, as the standard library's `isclose` and `assert_almost_equal` take an absolute and a relative tolerance.

## Type Casting

`cast` converts whole vectors or matrices between any two kinds, block-scaled ones included:

```mojo
from numkong import CPUStream, Library, ScalarKind, cast

def main() raises:
    var cpu = CPUStream(Library())
    var source: List[Float32] = [1, 2, 3]
    var halves = List[Float16](length=3, fill=0)
    cast(source, halves, cpu)
    var codes = List[UInt8](length=3, fill=0)
    cast[to_kind=ScalarKind.E4M3](source, codes, cpu)
    print(halves, codes)
```

`to_f32` and `from_f32` convert one small float, and `decode_to` and `encode_from` one `Block`.

## Parallelism

NumKong does not own a thread pool.
Give each of your threads a range of rows, a workspace of its own, and one call to `configure_thread`:

- `dots_packed` and its siblings take a view and a span narrowed by `rows_between`.
- Symmetric and shapes verbs take `rows_begin` and `rows_end`, and attention `tasks_begin` and `tasks_end`.
- `dots_pack`, `shapes_pack` and `attention_pack` have overloads that fill part of a pack sized beforehand.

## External Memory

Spans borrow any contiguous memory, so lists, mapped files and buffers of other libraries need no copy.
`MatrixView(unsafe_elements=..., rows=..., columns=..., stride_bytes=...)` views rows at any address, spaced or on a device, and `MatrixSpan` has the same constructor.
The block-scaled ones take `unsafe_codes`, `unsafe_scales` and `unsafe_tensor_scale` instead.
`CUDAStream.adopt(library, ordinal, cuda_stream)` wraps a `cudaStream_t` another library made and never frees it, and `HIPStream` and `MetalStream` adopt theirs the same way.
