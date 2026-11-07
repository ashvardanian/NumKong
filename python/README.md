# NumKong for Python

NumKong for Python is the main high-level SDK in the project.
It targets the gap between `numpy` and low-level native kernels: you keep buffer-protocol interoperability and shape-aware outputs, but you stop giving up mixed precision, widened accumulators, packed reuse, and backend-specific optimizations every time you leave `float64`.
It combines NumPy-friendly buffers with native mixed-precision kernels, zero-copy tensor views, packed and symmetric matrix operations, sparse helpers, many-to-many shape distances, and MaxSim.

The API feels NumPy-shaped with familiar scalar, batched, and all-pairs entrypoints, while `Tensor` keeps shape, dtype, and strides visible through a memoryview-backed container.
Low-precision dtypes (BFloat16, Float8, Float6, packed bits) flow through the same API, and dense, packed, and symmetric kernels release the GIL around native work.

## Ecosystem Comparison

| Feature                         | NumKong                               | [NumPy][numpy]/[SciPy][scipy]      | [PyTorch][pytorch]                               |
| :------------------------------ | :------------------------------------ | :--------------------------------- | :----------------------------------------------- |
| Operation families              | beyond linear algebra ¹               | dots, distances and more ²         | dots, distances, elementwise, reductions         |
| Precision                       | sub-byte to Float64 ³                 | Float16, partial BFloat16          | Float16, BFloat16, partial Float8 ⁴              |
| Runtime SIMD dispatch           | per call ⁵                            | runtime, among compiled targets    | compile-time on CPUs, runtime on CUDA            |
| Packed matrix, GEMM-like        | pack once, reuse across batches       | `np.dot` or `@`, no packing        | `torch.mm`, no packing                           |
| Symmetric kernels, SYRK-like    | skips duplicate pairs ⁶               | `pdist` one triangle, `cdist` both | `X @ X.T`, both triangles                        |
| Output parameter `out=`         | every major entry point               | most `ufunc`s ⁷                    | `torch.mm` and `torch.matmul`, not `torch.cdist` |
| Fast CPython calling convention | direct `METH_FASTCALL`                | `vectorcall` in 2.0+               | no, tensor dispatch overhead                     |
| GIL release                     | batched, packed and symmetric kernels | some operations                    | most operations                                  |

> ¹ Dots, distances, binary, probability, geospatial, curved, shapes, alignments, sparse, MaxSim, attention, elementwise, gradients, reductions, casts and trigonometry.
> ² Elementwise, reductions, and some probability through `cdist`.
> ³ Float8, Float6, Int4 and packed bits widen automatically, and sums are Kahan-compensated.
> ⁴ Explicit AMP is required.
> ⁵ The best ISA from a capability mask, at runtime on x86, Arm and RISC-V.
> ⁶ Up to 2x faster for self-distances.
> ⁷ SciPy supports `out=` in some functions only.

[numpy]: https://github.com/numpy/numpy
[scipy]: https://github.com/scipy/scipy
[pytorch]: https://github.com/pytorch/pytorch

## Quickstart

Take the dot product of two `float32` NumPy vectors, which NumKong accumulates in a wider type:

```python
import numpy as np
import numkong as nk

a, b = np.random.randn(1536).astype(np.float32), np.random.randn(1536).astype(np.float32)
dot = nk.dot(a, b)  # widened accumulation, not same-dtype
print(dot)
```

## Stateful Random Generation

`nk.Generator` samples `random`, `uniform`, `normal`, `standard_normal`, `integers`, `laplace`, `beta`, and `poisson`, and provides `choice` and `shuffle`. Sampling, parameter broadcasting, and state management run inside NumKong. NumPy is optional.

```python
import copy
import numkong as nk

rng = nk.Generator(seed=137)
noise = rng.normal(0.0, 0.1, size=(256, 256, 3), dtype="float32")
label = rng.integers(10)
clone = copy.deepcopy(rng)
state = rng.state
```

Omitting `size` returns a Python scalar when parameters are scalar. Array parameters broadcast from the trailing dimensions; an omitted `size` uses their broadcast shape. Floating output defaults to `float64`; `float32` is available directly. Integer output defaults to `int64` and supports signed and unsigned 8-, 16-, 32-, and 64-bit dtypes, including their full ranges. `integers` uses an exclusive upper bound unless `endpoint=True`.

For an existing NumPy consumer, pass an allocator once. NumKong fills the resulting arrays directly and does not call NumPy's random distributions:

```python
import numpy as np

rng = nk.Generator(137, array_factory=np.empty)
noise = rng.standard_normal((256, 256, 3), dtype=np.float32)
assert isinstance(noise, np.ndarray)
positions = rng.integers(0, np.array([64, 96]), size=(100, 2))
selected = rng.choice(1_000_000, size=1000, replace=False)
rng.shuffle(selected)
```

The allocator is called as `array_factory(shape, dtype="float32")` or with another supported dtype name. It must return a writable, aligned, C-contiguous buffer of the requested shape and dtype. Without an allocator, array results are NumKong `Tensor` objects. Sampling methods also accept `out=`; they fill that buffer and return `None`. `choice` allocates its result through the factory and does not accept `out=`.

`choice` supports one-dimensional populations, including scalar selection of string labels, optional weights, and sampling without replacement. Array results from sequence populations currently support numeric values. Sparse unweighted selection uses memory proportional to the number of requested samples. `shuffle` mutates Python lists or C-contiguous arrays along their first axis.

Each instance owns a SplitMix64 stream. Explicit uint64 seeds reproduce the same sequence of calls and shapes for a fixed NumKong version and platform; `None` obtains entropy from the operating system. These sequences differ from NumPy. Floating sampling uses host `libm`, so exact results can differ across platforms. State reads, writes, and complete fills are serialized per instance; independent instances can fill concurrently with the GIL released. Copies and pickle round trips preserve the stream position and allocator. This generator is for simulation and numerical workloads, not cryptography.

Normal sampling uses a 256-strip Ziggurat, bounded integers use rejection sampling, beta uses Johnk and Marsaglia–Tsang sampling, and Poisson uses multiplication for small rates and transformed rejection for larger rates. The algorithms and lookup tables derived from NumPy retain its BSD notice in `c/numkong/random_ziggurat.LICENSE`.

Run the Python-call comparison with `python bench/bench_random.py --size 1000000 --repeats 21`. It includes allocation on both paths and compares against NumPy's default PCG64 generator; different engines and small output sizes can produce different rankings.

## Installation

From PyPI:

```sh
python -m pip install numkong
```

From a local checkout:

```sh
python -m pip install .
```

Quick runtime check:

```sh
python -c "import numkong as nk; print(repr(nk.capabilities_enabled_cpu))"
```

## Wheel Compatibility and Building from Source

Pre-built wheels are available on PyPI for Linux (x86_64, aarch64, riscv64, plus i686, ppc64le, s390x), macOS (x86_64, arm64), and Windows (AMD64, ARM64).
Python 3.12 through 3.15 is supported, including the free-threaded 3.14t and 3.15t.
Every wheel compiles each capability the toolchain supports and picks among them at runtime, so a single wheel covers all CPU generations on a given architecture.

When building from source, the compiler requirements depend on the platform.
On macOS x86 only AVX2 is available; on macOS ARM NEON is always present, but SME requires Apple M4+ with Xcode 26+.
RISC-V builds need GCC 16 or Clang 22, as older GCC ignores the target pragmas the RVV kernels opt in with, and the riscv64 wheels build with Clang and LLD.
Power and LoongArch kernels need GCC 15 or newer, and the ppc64le wheels carry none of them.
On Windows, MSVC 19.50+ (Visual Studio 2026) is recommended for full AVX-512 with FP16/BF16/VNNI.
Build parallelism is controlled by `CMAKE_BUILD_PARALLEL_LEVEL`, which should be lowered in memory-constrained containers.
Python-side parallelism uses `stream=nk.Stream.cpu(threads)` on the GIL-free kernels, or `concurrent.futures` around them.
A CPU stream runs on OpenMP on Linux and FreeBSD where the compiler provides it and on POSIX threads otherwise, on Grand Central Dispatch on macOS, and on the system thread pool on Windows.

```sh
CMAKE_BUILD_PARALLEL_LEVEL=2 pip install . --no-build-isolation
```

## Dot Products

Dot products are their own family because storage type, conjugation rules, and output widening matter.

```python
import numpy as np
import numkong as nk

a = (np.random.randn(256) + 1j * np.random.randn(256)).astype(np.complex64)
b = (np.random.randn(256) + 1j * np.random.randn(256)).astype(np.complex64)

dot = nk.dot(a, b)   # numpy.dot(a, b)
vdot = nk.vdot(a, b) # numpy.vdot(a, b)

print(dot, vdot)
```

Real low-precision inputs can also be routed through explicit dtype tags when the storage buffer itself is raw bytes.

## Dense Distances

The dense distance entrypoints cover `sqeuclidean`, `euclidean`, and `angular`.
The first important difference from NumPy or SciPy is that the accumulator policy is not forced to match the storage dtype.

```python
import numpy as np
import numkong as nk

a = np.random.randn(768).astype(np.float16)
b = np.random.randn(768).astype(np.float16)

sqeuclidean = nk.sqeuclidean(a, b)
euclidean = nk.euclidean(a, b)
angular = nk.angular(a, b)
```

For `float16`, a naive same-dtype implementation is exactly the kind of path that loses precision or widens too late.
NumKong's API makes the widening policy part of the kernel contract.
Block-scaled tensors, like `dense.cast("mxfp4")`, go to the same functions, as vectors or matrices.

### Output Control: `out=`, `dtype=`, and `out_dtype=`

Most distance and dot-product entrypoints accept `out=`, `dtype=`, and `out_dtype=` keyword arguments.
Passing them avoids dynamic memory allocations for temporary objects.

```python
import numpy as np
import numkong as nk

queries = np.random.randn(100, 768).astype(np.float32)
database = np.random.randn(100, 768).astype(np.float32)

# Pre-allocated output with out=
out = nk.zeros((100,), dtype="f32")
nk.sqeuclidean(queries, database[:100], out=out)  # writes in-place, returns None

# Explicit input dtype for raw byte buffers
raw = np.frombuffer(some_bytes, dtype=np.uint16)
nk.dot(raw, raw, dtype=nk.bf16)  # reinterpret uint16 as bf16

# Output dtype override
nk.euclidean(queries[0], database[0], out_dtype="f32")  # accumulate in f64, downcast result
```

When `out=` is provided, the function writes results in-place and returns `None`.
The `out` array must be pre-allocated with the correct shape and a supported dtype.
For custom float types (`bf16`, `f16`, `e4m3`, `e5m2`, `e2m3`, `e3m2`), type objects are preferred over strings — they are faster to dispatch and provide IDE autocomplete:

```python
nk.dot(a, b, dtype=nk.bf16) # works faster
nk.dot(a, b, dtype="bf16")  # works a bit slower
```

## Buffer-First Casting

`nk.cast` converts a CPU buffer in one native pass.
Unlike `nk.Tensor(a).cast(dtype)`, it never stages `a` through an intermediate NumKong `Tensor`.
The input may have arbitrary rank and strides, and the returned `Tensor` preserves its shape and is C-contiguous.

```python
image_u8 = np.random.randint(0, 256, size=(1080, 1920, 3), dtype=np.uint8)
image_f32 = nk.cast(image_u8, "f32")

# Reuse an existing allocation — writes in place and hands `out` back.
out = np.empty(image_u8.shape, dtype=np.float32)
assert nk.cast(image_u8, "f32", out=out) is out
```

Any writable buffer works as `out`, whether a NumPy array, a `memoryview`, or a NumKong `Tensor`.
It must be C-contiguous, exactly the input shape, already of the requested dtype, and must not overlap the input.
A NumKong `Tensor` is the way to name a dtype NumPy cannot express, such as `bf16`, `u1`, `i4`, or `u4`.
The native conversion runs without the GIL.

Packed dtypes — `u1`, `i4`, `u4`, and `e2m1` — count __logical dimensions__ in a `Tensor` shape.
Dimension count must be a multiple of the values per byte: 8 for `u1` and 2 for the nibble types, with element 0 in the low nibble and, for `u1`, the lowest bit.
The buffer protocol, `__array_interface__`, `nbytes`, and DLPack expose the whole bytes, so a raw NumPy byte array passed with `dtype="i4"` holds two dimensions per byte.

```python
codes = np.arange(16, dtype=np.uint8) % 8
packed = nk.cast(codes, "i4")
assert packed.shape == (16,) and packed.nbytes == 8
assert memoryview(packed).shape == (8,)             # whole bytes
assert nk.Tensor(np.asarray(memoryview(packed)), dtype="i4").shape == (16,)
assert packed[3] == 3 and nk.dot(packed, packed) == int(codes.astype(np.int64) @ codes)
```

The conversion policy is NumKong's core policy.
Same-dtype conversion makes an independent copy, and narrower floating formats use round-to-nearest, ties-to-even.
Float-to-integer conversion rounds ties to even, saturates finite overflows and infinities, and maps `NaN` to zero.
All NumKong dtype names are accepted as targets.

## Set Similarity

Packed-binary metrics operate on packed bits.
That is why the right NumPy equivalent uses `np.packbits`, not `bool` arrays fed to scalar Python code.
A `u1` Tensor counts bits in its shape, while a raw byte array passed with `dtype="u1"` holds 8 bits per byte.

```python
import numpy as np
import numkong as nk

a_bits = np.random.randint(0, 2, size=256, dtype=np.uint8)
b_bits = np.random.randint(0, 2, size=256, dtype=np.uint8)
a, b = np.packbits(a_bits, bitorder="little"), np.packbits(b_bits, bitorder="little")  # 32 bytes each

hamming = nk.hamming(a, b, dtype="u1")
jaccard = nk.jaccard(a, b, dtype="u1")

a_tensor = nk.cast(a_bits, "u1")  # shape (256,), 32 bytes of storage
```

Integer set Jaccard works on sorted ascending arrays of integer identifiers.
Both inputs must be sorted in ascending order for correct results.

```python
set_a = np.array([1, 3, 5, 7, 9], dtype=np.uint32)   # must be sorted ascending
set_b = np.array([3, 5, 8, 9, 10], dtype=np.uint32)  # must be sorted ascending
jaccard_sets = nk.jaccard(set_a, set_b)              # |A ∩ B| / |A ∪ B|
assert 0.0 < jaccard_sets < 1.0, "|A ∩ B| / |A ∪ B| should be in (0, 1)"
```

## Probability Metrics

Probability divergences deserve their own section because they are not just "one more distance".

```python
import numpy as np
import numkong as nk

p = np.array([0.2, 0.3, 0.5], dtype=np.float32)
q = np.array([0.1, 0.3, 0.6], dtype=np.float32)

kl_forward, kl_reverse = nk.kullbackleibler(p, q), nk.kullbackleibler(q, p)
assert kl_forward != kl_reverse, "Kullback-Leibler is asymmetric"

js_forward, js_reverse = nk.jensenshannon(p, q), nk.jensenshannon(q, p)
np.testing.assert_allclose(js_forward, js_reverse, atol=1e-6)  # Jensen-Shannon is symmetric
```

## Geospatial Metrics

Geospatial kernels score every row point against every column point into a `[rows, columns]` matrix.
Inputs are in radians, and outputs are in metres.
Haversine and Vincenty take both sides as packs, built once per point set, so the many-to-many kernels evaluate no trigonometry before their per-pair work.

```python
import numpy as np
import numkong as nk

# Statue of Liberty, Big Ben, Eiffel Tower
latitudes = np.radians([40.6892, 51.5007, 48.8584])
longitudes = np.radians([-74.0445, -0.1246, 2.2945])

ellipsoid = nk.VincentysPackedMatrix(latitudes, longitudes)  # any input dtype is cast to float64
sphere = nk.HaversinesPackedMatrix(latitudes, longitudes)
assert len(sphere) == sphere.shape.points == 3

vincentys = np.asarray(nk.vincentys_packed(ellipsoid, ellipsoid))  # Liberty → Big Ben ≈ 5,589,857 m on WGS-84
haversines = np.asarray(nk.haversines_packed(sphere, sphere))      # Liberty → Big Ben ≈ 5,574,848 m on the mean sphere
assert vincentys.shape == haversines.shape == (3, 3)

# Earth-fixed centimetres square exactly in 64 bits
stations = np.array([[631_000_000, 0, 0], [0, 637_800_000, 0]], dtype=np.int32)
squares = np.asarray(nk.sqeuclideans3d(stations, stations))
assert squares.dtype == np.uint64 and squares[0, 1] == 631_000_000**2 + 637_800_000**2
```

`nk.haversines_packed` measures 2R · atan2(‖a − b‖, ‖a + b‖) with the IUGG mean radius of 6,371,008.8 m.
That form stays conditioned from a millimetre to the antipode, and reads within 0.5% of the ellipsoidal geodesic.
`nk.vincentys_packed` iterates Vincenty's inverse formula on the WGS-84 ellipsoid until the longitude settles within 1e-12 radians.
A pair near the antipode that never settles reports its last iterate after 100 iterations.
`nk.sqeuclideans3d` takes two `[n, 3]` matrices, both `int32` or both `float64`, and returns `uint64` or `float64` squares.
The `int32` squares are exact whenever every axis difference fits 32 bits, which Earth-fixed centimetres below 4,359 km of altitude always satisfy.
A CPU `stream=` splits the row points across workers.
`nk.HaversinesPackedMatrix.pack_size(points)` and `nk.VincentysPackedMatrix.pack_size(points)` return the bytes a pack takes.
A pack keeps its point count in a header ahead of its planar arrays, so a view of fewer points would need a header of its own.
Indexing therefore returns the pack itself for a key selecting every point in order, and raises `ValueError` for any other.

## Curved Metrics

Curved-space kernels use an extra metric tensor or inverse covariance and should not be mixed into the Euclidean section.

```python
import numpy as np
import numkong as nk

# Complex bilinear form: aᴴ M b
a = (np.ones(16) + 1j * np.zeros(16)).astype(np.complex64)
b = (np.zeros(16) + 1j * np.ones(16)).astype(np.complex64)
m = np.eye(16, dtype=np.complex64)
bilinear = nk.bilinear(a, b, m)

# Real Mahalanobis distance: √((a−b)ᵀ M⁻¹ (a−b))
x = np.ones(32, dtype=np.float32)
y = np.full(32, 2.0, dtype=np.float32)
inv_cov = np.eye(32, dtype=np.float32)
mahalanobis = nk.mahalanobis(x, y, inv_cov)
```

## Scalar Types

NumKong exposes two different low-precision stories in Python.
It exposes Python scalar objects for a few formats.
And it exposes tensor dtypes for the broader buffer-oriented path.

The six scalar types have stable payload sizes even though Python object headers are not:

| Type      | Bits   | Bytes |     Range | Inf | NaN |
| :-------- | :----- | ----: | --------: | :-: | :-: |
| `nk.f16`  | 1+5+10 |     2 |    ±65504 | yes | yes |
| `nk.bf16` | 1+8+7  |     2 | ±3.4×10³⁸ | yes | yes |
| `nk.e4m3` | 1+4+3  |     1 |      ±448 | no  | yes |
| `nk.e5m2` | 1+5+2  |     1 |    ±57344 | yes | yes |
| `nk.e2m3` | 1+2+3  |     1 |      ±7.5 | no  | no  |
| `nk.e3m2` | 1+3+2  |     1 |       ±28 | no  | no  |

The Bits column shows sign + exponent + mantissa bit counts.
The Bytes column is the stable payload size; the 8-bit and 6-bit types both store 1 byte because the sub-byte formats are padded to byte alignment.

The full object footprint is interpreter-dependent.
Use `sys.getsizeof(nk.f16(1.0))` if you need the heap footprint of the Python wrapper object itself.
Use `Tensor.itemsize` and `Tensor.nbytes` for the stable payload sizes of array storage.

`ml_dtypes` matters here because NumKong explicitly interoperates with the formats that NumPy still does not model well.
The test suite compares `bf16`, `e4m3`, `e5m2`, `e2m3`, and `e3m2` behavior against `ml_dtypes` where that comparison is meaningful.

Promotion is intentional.
Mixed exotic floats are routed through wider compute types rather than pretending a same-width accumulator is good enough.

## ml_dtypes Interoperability

NumKong accepts `ml_dtypes` arrays directly — no `.view(np.uint8)` workaround needed:

```python
import ml_dtypes
a = np.random.randn(100, 768).astype(np.float32).astype(ml_dtypes.bfloat16)
b = np.random.randn(100, 768).astype(np.float32).astype(ml_dtypes.bfloat16)
result = nk.cdist(a, b, "dot")  # just works
```

NumKong scalars also work as NumPy dtype specifiers:

```python
arr = np.array([1.0, 2.0, 3.0], dtype=nk.bf16)
float(arr[0])  # → 1.0
```

Type name mapping between the two libraries:

| ml_dtypes                      | NumKong                      | Status                                    |
| :----------------------------- | :--------------------------- | :---------------------------------------- |
| `ml_dtypes.bfloat16`           | `nk.bf16` / `"bf16"`         | Identical format                          |
| `ml_dtypes.float8_e4m3`        | `nk.e4m3` / `"e4m3"`         | Identical (IEEE E4M3)                     |
| `ml_dtypes.float8_e4m3fn`      | `nk.e4m3` / `"e4m3"`         | Identical (E4M3FN = no inf)               |
| `ml_dtypes.float8_e5m2`        | `nk.e5m2` / `"e5m2"`         | Identical format                          |
| `ml_dtypes.float6_e2m3fn`      | `nk.e2m3` / `"e2m3"`         | Identical (MX E2M3)                       |
| `ml_dtypes.float6_e3m2fn`      | `nk.e3m2` / `"e3m2"`         | Identical (MX E3M2)                       |
| `ml_dtypes.float8_e4m3fnuz`    | …                            | Rejected: different bias, NaN, and zero   |
| `ml_dtypes.float8_e5m2fnuz`    | …                            | Rejected: different NaN and zero encoding |
| `ml_dtypes.float8_e4m3b11fnuz` | …                            | Rejected: bias=11, incompatible encoding  |
| `ml_dtypes.float8_e8m0fnu`     | `"float8_e8m0"` / `"e8m0"`   | MX block scale byte (see `BlockScaledTensor`)  |
| `ml_dtypes.float8_e3m4`        | …                            | Not supported: no NumKong kernel          |
| `ml_dtypes.float4_e2m1fn`      | `"float4_e2m1"` / `"e2m1"`   | NVFP4/MXFP4 element (see `BlockScaledTensor`)  |
| `ml_dtypes.int4`               | `"i4"`                       | Compatible via buffer protocol            |
| `ml_dtypes.uint4`              | `"u4"`                       | Compatible via buffer protocol            |
| `ml_dtypes.int2`               | …                            | Not supported                             |
| `ml_dtypes.uint2`              | …                            | Not supported                             |

## Block-Scaled Formats (OCP MX & NVIDIA NVFP4)

Block-scaled formats group elements into fixed-size blocks, each carrying its own scale byte.

| Format        | Block | Element | Scale   | Global    |
| :------------ | ----: | :------ | :------ | :-------- |
| `"nvfp4"`     |    16 | `e2m1`  | `ue4m3` | `float32` |
| `"mxfp4"`     |    32 | `e2m1`  | `ue8m0` | …         |
| `"mxfp6e2m3"` |    32 | `e2m3`  | `ue8m0` | …         |
| `"mxfp6e3m2"` |    32 | `e3m2`  | `ue8m0` | …         |
| `"mxfp8e4m3"` |    32 | `e4m3`  | `ue8m0` | …         |
| `"mxfp8e5m2"` |    32 | `e5m2`  | `ue8m0` | …         |
| `"mxint8"`    |    32 | `i8`    | `ue8m0` | …         |

Quantization happens through the same `cast` verb used for dense casts.
Passing a block-scaled dtype name to a dense `Tensor.cast(...)` returns a `BlockScaledTensor`; calling `cast(...)` on a `BlockScaledTensor` with a dense dtype materializes it back.
Quantization is always along the __last axis__, which must be a whole multiple of the block size.

A `BlockScaledTensor` exposes plain read attributes, but no getter/setter methods:

| Attribute       | Type             | Meaning                                                               |
| :-------------- | :--------------- | :-------------------------------------------------------------------- |
| `.elements`     | `Tensor`         | Element codes (e.g. `e2m1`), in the logical dense shape               |
| `.block_scales` | `Tensor`         | One scale byte per block (`ue4m3` / `ue8m0`), last axis = `n / block` |
| `.tensor_scale` | `float` / `None` | NVFP4 per-tensor multiplier; `None` for the MX family                 |
| `.block_size`   | `int`            | Elements per block (16 for NVFP4, 32 for MX)                          |
| `.dtype`        | `str`            | Composite format name (e.g. `"nvfp4"`)                                |
| `.shape`        | `tuple`          | Logical (dense) shape                                                 |

```python
import numkong, numpy as np

x = np.random.randn(64).astype(np.float32)
t = numkong.Tensor(x)

# Encode → BlockScaledTensor. For NVFP4 the per-tensor scale is auto-derived and surfaced as `.tensor_scale`.
q = t.cast("nvfp4")
assert q.dtype == "nvfp4" and q.block_size == 16
assert isinstance(q.tensor_scale, float)          # NVFP4 carries a per-tensor float
assert q.block_scales.shape == (4,)               # 64 / 16 blocks

# Decode / materialize back to a dense Tensor of any standard dtype.
out = q.cast("f32")                               # also "f16", "bf16", ...

# MX formats carry no per-tensor scale.
qm = t.cast("mxfp4")
assert qm.tensor_scale is None and qm.block_size == 32

# Block-aligned slicing returns a BlockScaledTensor view sharing storage; both children slice in lockstep.
X = numkong.Tensor(np.random.randn(3, 64).astype(np.float32)).cast("nvfp4")
row = X[1]             # → BlockScaledTensor of shape (64,)
columns = X[:, 16:48]  # → BlockScaledTensor of shape (3, 32); start/stop must be block-aligned
materialized = row.cast("f32")
```

The `.elements` and `.block_scales` tensors are DLPack-exportable for zero-copy hand-off to PyTorch, CuPy, and friends.
The `e2m1`, `e8m0`, and `ue4m3` bytes exchange as `kDLFloat4_e2m1fn`, `kDLFloat8_e8m0fnu`, and `kDLFloat8_e4m3fn`, with the capsule's last extent counting bytes:

```python
import torch
scales = torch.from_dlpack(q.block_scales)   # zero-copy view of the scale bytes
```

## Tensors and Views

`Tensor` is a memoryview-backed object with NumPy-like metadata.
It is the central container for strided views, transpose, reshape, flatten, and axis reductions.

```python
import numpy as np
import numkong as nk

t = nk.Tensor(np.arange(12, dtype=np.float32).reshape(3, 4))

print(t.shape, t.dtype, t.ndim, t.strides, t.itemsize, t.nbytes)
print(np.asarray(t))      # zero-copy array view when layout allows it
print(t.T.shape)          # transposed Tensor view
print(t.reshape(2, 6).shape)
print(t.flatten().shape)

# Slicing — row, column, and scalar access
row0 = t[0, :]            # first row, shape (4,)
col2 = t[:, 2]            # third column, strided view, shape (3,)
val  = t[1, 2]            # scalar element access → 6.0

# Reductions compose with sliced views
idx = col2.argmin()        # index of the minimum in the third column
mn, i0, mx, i1 = col2.minmax()
```

The important layout rules are:

- `Tensor` preserves shape and byte strides.
- Transpose and slicing can produce non-contiguous views.
- General reductions accept those views.
- Matrix-style packed kernels require row-contiguous left operands.
- Packed and symmetric outputs require C-contiguous `out` buffers.

### Memory Layout Requirements

| API family                                  | Input requirement        | Output requirement                         |
| :------------------------------------------ | :----------------------- | :----------------------------------------- |
| Dense distances, like `dot` or `euclidean`  | contiguous rows ¹        | `out=` with a contiguous inner dimension ² |
| `cdist`                                     | as dense distances       | `out=` of rank 2, `(a.count, b.count)`     |
| Elementwise, like `scale`, `blend` or `fma` | any strides              | `out=` of the input shape, strides kept    |
| Packed matrix, like `dots_packed`           | left operand of rank 2 ³ | C-contiguous, of the expected dtype        |
| Symmetric, like `dots_symmetric`            | contiguous rows          | `out=` as a C-contiguous square matrix     |
| Tensor reductions, like `sum` or `argmin`   | any strides              | a scalar or a reduced tensor               |

> ¹ `strides[last] <= itemsize`, so strided rows, like sliced columns, are rejected.
> ² Any stride along the first dimension.
> ³ With contiguous rows and no negative strides.

## All-Pairs APIs and cdist

`cdist` is the NumPy/SciPy-shaped all-pairs entrypoint.
It handles rectangular matrix pairs and symmetric self-distance cases.

```python
import numpy as np
import numkong as nk

queries = np.random.randn(100, 768).astype(np.float32)
database = np.random.randn(10_000, 768).astype(np.float32)

pairwise = nk.angular(queries, database[:100])             # rectangular broadcasted pairwise call
all_pairs = nk.cdist(queries, database, metric="angular")  # scipy.spatial.distance.cdist analogue

assert np.asarray(pairwise).shape == (100, 100)
assert np.asarray(all_pairs).shape == (100, 10_000)
```

`cdist` and the packed and symmetric kernels take a CPU stream, where `nk.Stream.cpu(0)` means every logical processor, and row ranges are still available for partitioning the work yourself.
`DotsPackedMatrix` and its `assign` take it too, splitting the packed matrix by columns.

## Elementwise and Reductions

Elementwise arithmetic and fused operations are their own family.
They share the tensor infrastructure but should not be collapsed into the reduction or matrix sections.

```python
import numpy as np
import numkong as nk

a = np.arange(8, dtype=np.float32)
b = np.flip(a).copy()

scaled = nk.scale(a, alpha=2.0, beta=1.0)     # 2 * a + 1
blended = nk.blend(a, b, alpha=0.25, beta=0.75)
fused = nk.fma(a, b, a, alpha=1.0, beta=1.0)  # a * b + a

assert np.asarray(scaled).shape == (8,)
assert np.asarray(fused).shape == (8,)
```

## Moments Reductions

Moments reductions return `(sum, sum_of_squares)`.
The key property is that NumKong does not force you into same-storage accumulation.

```python
import numpy as np
import numkong as nk

x = np.full(4096, 255, dtype=np.uint8)

nk_sum, nk_sumsq = nk.moments(nk.Tensor(x))
naive_sum = np.sum(x, dtype=np.uint8)        # overflows immediately
naive_sumsq = np.sum(x * x, dtype=np.uint8)  # also overflows

print(nk_sum, nk_sumsq, naive_sum, naive_sumsq)
assert nk_sum > int(naive_sum)
assert nk_sumsq > int(naive_sumsq)
```

Same-width accumulation is a bad default for low-precision storage.

Pass `axis` to get two tensors with the same reduced shape.
These reductions leave one sum and one sum of squares per channel:

```python
images = np.arange(2 * 4 * 8 * 3, dtype=np.uint8).reshape(2, 4, 8, 3)
sums, sums_of_squares = nk.moments(images, axis=(0, 1, 2))
assert sums.shape == sums_of_squares.shape == (3,)
```

Pass `keepdims=True` to retain the reduced axes with length one, and `out` with a pair of tensors to write into them.

## Min/Max Reductions

Min/max reductions are in a separate section because they cover strided reduction cases.
NumKong provides SIMD-accelerated strided reductions that are not common in other libraries.

```python
import numpy as np
import numkong as nk

matrix = nk.Tensor(np.array([
    [ 3.0,  0.0, 7.0],
    [ 1.0,  2.0, 5.0],
    [ 4.0, -1.0, 6.0],
], dtype=np.float32))

second_column = matrix[:, 1]  # strided view into a row-major Nx3 tensor

idx = second_column.argmin()
mn, i0, mx, i1 = second_column.minmax()

assert idx == 2
assert int(i0) == 2
assert float(np.asarray(mn)) == -1.0
```

Fresh measurement for the rewritten docs:
on an Apple M2 Pro, `np.argmin(matrix[:, 1])` on a row-major float32 array of 2,000,000 x 3 took about 1.63 ms median.
The equivalent NumKong `matrix[:, 1].argmin()` took about `0.67 ms` median.
That is about `2.45x` faster on this strided reduction case.

Pass `axis` to get four tensors with the same reduced shape: minimums, their indices, maximums and their indices.
These reductions find the extremes of every channel:

```python
images = np.arange(2 * 4 * 8 * 3, dtype=np.uint8).reshape(2, 4, 8, 3)
mins, argmins, maxs, argmaxs = nk.minmax(images, axis=(0, 1, 2))
assert mins.shape == argmaxs.shape == (3,)
```

Indices count elements within each slice, and an all-NaN slice reports `2**64 - 1` for both, where the scalar form returns `None`.
Pass `keepdims=True` to retain the reduced axes with length one, and `out` with four tensors to write into them.

## Sparse Operations

Sparse helpers cover both sorted-index intersections and weighted sparse dot products.

```python
import numpy as np
import numkong as nk

idx_a, idx_b = np.array([1, 3, 5, 7], dtype=np.uint32), np.array([3, 4, 5, 8], dtype=np.uint32)
intersection_size = nk.sparse_intersect(idx_a, idx_b) # len(np.intersect1d(idx_a, idx_b))
assert intersection_size == 2, "indices 3 and 5"

val_a, val_b = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32), np.array([5.0, 6.0, 7.0, 8.0], dtype=np.float32)
sparse_dot = nk.sparse_dot(idx_a, val_a, idx_b, val_b)
assert sparse_dot > 0, "weighted dot over shared indices"
```

## Matrix Kernels

Packed matrix kernels are the right tool when the right-hand side is reused across many query batches.
This is the `GEMM`-like story.

```python
import numpy as np
import numkong as nk

left = np.random.randn(128, 768).astype(np.float32)
right = np.random.randn(10_000, 768).astype(np.float32)

right_packed = nk.DotsPackedMatrix(right, dtype="f32")  # pack once, reuse many times
scores = nk.dots_packed(left, right_packed)             # equivalent to left @ right.T

assert scores.shape == (128, 10_000)
assert right_packed.shape == right.shape
assert right_packed.nbytes == nk.DotsPackedMatrix.pack_size(10_000, 768, dtype="f32")
```

Important runtime rules from the current implementation:

- `a` must be rank-2
- `a` must have contiguous rows
- negative strides are rejected for these matrix kernels
- `out`, when provided, must be C-contiguous with the expected dtype
- `rows_begin` and `rows_end` split the left operand rows

On a GPU, packed dots and geodesic distances take the result dimensions from `out` and check the required bytes without waiting for the stream.
Padding can give different shapes the same byte count, so use the original dimensions when sizing `out`.
Reading a GPU pack's shape waits for the stream.

The arithmetic advantages are:

- one-time packing of `B`
- one-time internal layout conversion and depth padding
- norm reuse for `angulars_packed` and `euclideans_packed`
- no repeated scan of the original right-hand-side layout

Packing itself does not require aligned caller buffers.
The packed object owns its internal payload and handles the layout under the hood.

`Tensor @ DotsPackedMatrix` is also supported and maps to the same packed dot-product path.

## Symmetric Kernels for SYRK-Like Workloads

Symmetric kernels solve a different problem from packed cross-matrix kernels.
They compute self-similarity or self-distance matrices.
This is the `SYRK`-like story.

```python
import numpy as np
import numkong as nk

vectors = np.random.randn(1024, 768).astype(np.float32)
out = nk.zeros((1024, 1024), dtype="f64")

nk.dots_symmetric(vectors, out=out, rows_begin=0, rows_end=256)
nk.dots_symmetric(vectors, out=out, rows_begin=256, rows_end=512)

assert out.shape == (1024, 1024)
```

This family has different economics from packed `GEMM`-like work.
It avoids duplicate `(i, j)` and `(j, i)` evaluations.
It is naturally partitioned by row windows of one square output.

`angulars_symmetric` and `euclideans_symmetric` also benefit from reuse of dot-product-derived work inside the symmetric sweep.
That is why these APIs are faster than a nested Python loop over `angular(a[i], a[j])`.

## Many-to-Many Shape Distances

Point clouds are packed once each, centered on their centroids and rotated onto their principal axes.
The packed sets then score every row cloud against every column cloud, and the clouds may differ in size.
Chamfer and Hausdorff compare nearest partners under the 8 sign flips of the principal axes.
Wasserstein-Procrustes solves for the exact transport plan and the best rotation or reflection together.
On equal sizes it is at most the Kabsch RMSD of a known correspondence, and equals it when that correspondence is an optimal plan.
Gromov-Wasserstein compares the clouds' own distance matrices.
Warping-Procrustes takes ordered chains instead, finding each pair's warping path and proper rigid fit itself.

```python
import numpy as np
import numkong as nk

molecules = [np.random.randn(atoms, 3) for atoms in (20, 31, 60)]
points, offsets = np.concatenate(molecules), np.array([0, 20, 51, 111], dtype=np.uint32)
rows = nk.ShapesPackedMatrix(points, offsets)  # float64 input packs as float32
columns = nk.ShapesPackedMatrix(points[20:], offsets[1:] - 20)
assert rows.shape == (3, 111) and columns.shape == (2, 91)  # clouds and total points

rotations = np.empty((3, 2, 3, 3), dtype=np.float32)
distances = nk.wassersteinprocrustes_packed(rows, columns, rotations=rotations)
assert np.asarray(distances).shape == (3, 2)
assert distances[1, 0] < 1e-6, "a molecule against itself"

chamfers = nk.chamfers_packed(rows, columns, rows_begin=0, rows_end=1)  # other rows stay zero
assert np.asarray(chamfers).dtype == np.float64
assert np.allclose(np.asarray(rows.unpack(1)), molecules[1], atol=1e-5)  # the inverse of packing

grown = nk.ShapesPackedMatrix.normalized(molecules[0] * 3.7 + 1.0, offsets[:2])  # divided by its RMS radius
originals = nk.ShapesPackedMatrix.normalized(points, offsets)
normalized = nk.wassersteinprocrustes_packed(originals, grown)
assert normalized[0, 0] < 1e-5
```

Each rotation takes column cloud `b` onto row cloud `a` through the centroids: `a ≈ (b - b.mean(0)) @ R.T + a.mean(0)`.
The optional `rotations=` output is a writable C-contiguous `float32` buffer of shape `[rows, columns, 3, 3]`, and the functions always return the distances.
`nk.ShapesPackedMatrix.normalized` also divides every cloud by its RMS distance from the centroid, so every kind ignores size as well as pose.
Between normalized packs, the rotation also scales by `scale_a / scale_b`, and each kind compares the packed coordinates, so mixing absolute and normalized packs in one call is the caller's choice.
The pack layout is private, and the `centroids`, `frames`, `scales`, `spreads` and `max_radii` properties report every cloud's pose and bounds.
`unpack(index)` returns one cloud as a `[points, 3]` tensor in the pack dtype and its original pose and scale, within one storage rounding.
Chamfer and Hausdorff take `limit=`: distances up to it are exact, and a pair past it may stop early and report a lower bound that also lies past it.
Chamfer, Wasserstein-Procrustes, Gromov-Wasserstein and Warping-Procrustes allocate their workspace inside the call, or take a writable `workspace=` of at least the `device.smallest_bytes` of the `nk.Workspace` that `nk.chamfers_packed_workspace(a, b, stream=stream)` returns, `fastest_bytes` at full speed, with its `wassersteinprocrustes`, `gromovwassersteins` and `warpingprocrustes` siblings.
`nk.rmsds_packed(a, b)` scores clouds of equally many points, point i matching point i under the best rotation.
Every kind takes `out=`, a writable C-contiguous `[rows, columns]` buffer of its output dtype.
Float16 packs write `float32` and float32 packs write `float64`.
To reuse storage across different batch sizes, take the required prefix of a flat buffer and then reshape it to the current result dimensions.
Every kind takes a CPU `stream=`, splitting the rows into min(threads, rows) windows with a workspace each, and both packing functions take it to split the clouds.
A few rows against many columns fill fewer workers, so pass the larger set as `a` and read the transposed result.
Every kind takes `rows_begin=` and `rows_end=`, scoring only those rows of `a` into their rows of `out=` and leaving the others, so concurrent calls over disjoint row ranges of one `out=` are safe.

Packs need no GPU kernel: the host packs them, and `copy` places the device block in unified memory on the GPU the mask names.
Every shape function then runs that mask in one launch on a GPU `stream=`, so it needs `out=` and, where the workspace size is not zero, a single window of `workspace=`.

```python
gpu = nk.capabilities_enabled_cuda(0)
packs = nk.ShapesPackedMatrix(points, offsets, dtype="f16", stream=nk.Stream.cpu(8)).copy(capabilities=gpu)
distances = nk.from_dlpack(torch.empty((n, n), device="cuda"))
nk.chamfers_packed(packs, packs, out=distances, limit=2.5, stream=stream)
nk.stream_synchronize(gpu, stream=stream)
```

Metal runs `float16` packs only, and writes only into blocks of its own allocator, so a plain NumPy `out=` raises `BufferError`:

```python
gpu = nk.capabilities_enabled_metal(0)
packs = nk.ShapesPackedMatrix(points, offsets, dtype="f16").copy(gpu)
distances = nk.empty((n, n), dtype="f32", capabilities=gpu)
nk.chamfers_packed(packs, packs, out=distances, limit=2.5)
nk.stream_synchronize(gpu)
```

Keep the output and its operands alive through synchronization, then read or reuse the output.

## Chain Alignments

`alignment`, `warping` and `superposition` compare ordered chains, like protein backbones or time series, one pair at a time over `float64` or `float32` inputs.
`alignment` is the semiglobal alignment of a similarity matrix with affine gaps, free at both ends, and returns the rows and the columns of the matched pairs and the score.
`warping` is the dynamic time warping of a cost matrix anchored at both corners, and returns the rows and the columns of its path and the cost.
`superposition` takes two `(points, 3)` chains and the indices of the paired points in each, like either path, and returns the rotation, the translation and the RMSD of `b ≈ R a + t`.

```python
import numpy as np
import numkong as nk

a = np.random.randn(5, 3)                                     # the moving chain
b = np.random.randn(7, 3)                                     # the target chain
distances = np.linalg.norm(a[:, None] - b[None, :], axis=-1)  # 5 × 7

pairs_a, pairs_b, score = nk.alignment(2.0 - distances, gap_open=1.0, gap_extend=0.5)
path_rows, path_columns, cost = nk.warping(distances)
rotation, translation, rmsd = nk.superposition(a, b, pairs_a, pairs_b)

assert np.asarray(rotation).shape == (3, 3)
```

## MaxSim

MaxSim is the late-interaction primitive used by systems such as [ColBERT](https://arxiv.org/abs/2004.12832).
It is not generic matrix multiplication.

```python
import numpy as np
import numkong as nk

queries = np.random.randn(32, 128).astype(np.float32)
documents = np.random.randn(192, 128).astype(np.float32)

q = nk.MaxSimPackedMatrix(queries, dtype="f32")
d = nk.MaxSimPackedMatrix(documents, dtype="f32")
score = nk.maxsim_packed(q, d)

assert np.isfinite(score)
assert q.shape == queries.shape
assert q.nbytes == nk.MaxSimPackedMatrix.pack_size(32, 128, dtype="f32")
```

## Attention with a Pre-Packed KV-Cache

Ragged scaled-dot-product attention packs the key/value tokens once, then scores many queries against them.
Segments of different lengths share one packed cache, addressed by cumulative `key_offsets`.
A segment may hold fewer keys than its slot, as a decode cache with spare room does: pass `key_lengths` too, and the keys past each length are left out of the pack.

```python
import numpy as np
import numkong as nk

lengths = [6, 10]  # two ragged segments
offsets = np.array([0, *np.cumsum(lengths)], dtype=np.uint32)
tokens, heads, depth = int(offsets[-1]), 2, 64

k = nk.Tensor(np.random.randn(tokens, heads * depth).astype(np.float32)).cast("bf16")
v = nk.Tensor(np.random.randn(tokens, heads * depth).astype(np.float32)).cast("bf16")
kv = nk.AttentionPackedMatrix(k, v, key_offsets=offsets, depth=depth)

queries = nk.Tensor(np.random.randn(tokens, heads * depth).astype(np.float32)).cast("bf16")
geometry = dict(key_value_head_count=heads, depth=depth)
out = nk.attention_packed(queries, kv, query_offsets=offsets, **geometry)
windowed = nk.attention_packed(queries, kv, query_offsets=offsets, keys_before=3, keys_after=0, **geometry)

assert kv.shape == (heads, depth, len(lengths))
assert kv.tokens == tokens
```

Queries align to the end of each segment's keys: row `r` of `q` queries over `k` keys sits at position `r + k - q` and sees `keys_before` keys before it and `keys_after` after, `None` being unbounded.
So `keys_after=0` is causal for prefill and decode alike, and adding `keys_before=w - 1` slides a window of `w` keys.
Rows that see no key come back as zeros.
Attention names the K/V head count the cache was packed with, and the depth of a 2-D `q`, so no call reads the cache before queuing: the CPU kernels check them against its header, while a GPU launch relies on the caller to match it.
Gradients allocated by the call read the key slots from the cache, so they need a host-readable one; on a GPU, pass `key_gradient=` and `value_gradient=`.

For training, the forward also fills a `(tokens, heads)` log-sum-exp, and `attention_packed_gradients` turns it, the output and its gradient into `float32` query, key and value gradients of a BF16 cache under the same band.
The gradients call runs on the device holding the cache, as the forward does.
On a CPU, `workspace=` takes scratch of the size `attention_packed_gradients_workspace` reports, and without it the call allocates that scratch itself:

```python
log_sum_exp = np.empty((tokens, heads), dtype=np.float32)
out = nk.attention_packed(queries, kv, query_offsets=offsets, **geometry, keys_after=0, log_sum_exp=log_sum_exp)
output_gradient = np.random.randn(tokens, heads * depth).astype(np.float32)
query_gradient, key_gradient, value_gradient = nk.attention_packed_gradients(
    queries, kv, query_offsets=offsets, **geometry, output=out, output_gradient=output_gradient,
    log_sum_exp=log_sum_exp, keys_after=0)
```

`query_gradient=` takes a pre-allocated `(tokens, heads * depth)` f32 tensor, whose rows may sit in a wider buffer.
With a CPU `stream=`, attention cuts its grid of query tokens × heads into 16 windows of equal task counts per thread, which the pool hands out dynamically, so a single decode token still spreads over its heads.

## Training Gradients

The backward kernels recompute what they need from the forward's inputs and return `float32` gradients, or write them into the outputs given.
`swiglu_gradients` and `rmsnorm_gradients` differentiate `swiglu` and `rmsnorm`, and `crossentropy_gradients` writes the gradient of `crossentropy` along with the losses and the log-sum-exp in the same pass.
`dots_packed_gradients` returns the gradients of `c = a @ b.T` for `a` and `b`, taking `b` packed by `DotsPackedMatrix.transposed(b)`.

```python
import numpy as np
import numkong as nk

rows, classes = 4, 10
logits = np.random.randn(rows, classes).astype(np.float32)
targets = np.random.randint(0, classes, size=rows).astype(np.uint32)
losses = np.empty(rows, dtype=np.float32)
logits_gradient = nk.crossentropy_gradients(logits, targets, losses=losses, scale=1 / rows)

a = nk.Tensor(np.random.randn(8, 16).astype(np.float32)).cast("bf16")
b = nk.Tensor(np.random.randn(4, 16).astype(np.float32)).cast("bf16")
c_gradient = np.random.randn(8, 4).astype(np.float32)
a_gradient, b_gradient = nk.dots_packed_gradients(a, nk.DotsPackedMatrix.transposed(b), c_gradient)
```

## Parallelism

Capability detection is explicit, through module attributes for the CPU and functions taking an ordinal for each GPU vendor:

```python
import numpy as np
import numkong as nk

# `enabled` is what dispatch runs within: detected on this CPU AND compiled into the wheel, settled as the library loads.
print(repr(nk.capabilities_enabled_cpu))
print(nk.Capability.SKYLAKE in nk.capabilities_enabled_cpu) # will AVX-512 kernels run here?

# The two raw axes, when you specifically mean one of them:
print(repr(nk.capabilities_detected_cpu)) # this CPU
print(repr(nk.capabilities_compiled_cpu)) # this build

# Prepare a thread that runs kernels, like Arm's FPCR; the library already asked for AMX tiles as it loaded.
nk.configure_thread_cpu(nk.capabilities_enabled_cpu)

# Narrow a single call, e.g. to test one capability: what cannot run here is dropped.
a = np.random.randn(1536).astype(np.float32)
print(nk.dot(a, a, capabilities=nk.Capability.SERIAL)) # the reference kernel
```

Every function that runs kernels takes the mask as `capabilities=` and an `nk.Stream` as `stream=`, which defaults to one thread on the CPU and to the default stream of a GPU.
It defaults to every CPU capability, which the library clamps to the enabled ones, so the binding keeps no mask of its own.
A GPU bit in it runs a function with GPU kernels on that GPU, which then needs `out=` there, while a function without them raises `BufferError`.
GPU tensors dispatch with their own device's mask, see [GPU Tensors through DLPack](#gpu-tensors-through-dlpack).
Read the logical dimensions of any pack through `packed.shape`, a named tuple read on the pack's own device.
Every tier lays out dots, attention and MaxSim packs its own way, and a pack does not name the tier that made it.
So their pack types and `_packed` functions raise `MissingKernelError` for a mask that selects another pack kernel than the device holding the pack does, this CPU or a GPU.
`nk.cdist` packs within the call, so it still narrows to any tier.
The mask model is the one in [Dispatch Points & Capability Masks](../README.md#dispatch-points--capability-masks).

The current implementation releases the GIL around the native dense metric calls and around the packed and symmetric matrix kernels.
The repository also has threading tests for packed and symmetric row-range partitioning.

`GEMM`-like packed work and `SYRK`-like symmetric work should be documented differently:

```python
import concurrent.futures
import numpy as np
import numkong as nk

left = np.random.randn(4096, 768).astype(np.float32)
right = np.random.randn(8192, 768).astype(np.float32)
packed = nk.DotsPackedMatrix(right, dtype="f32")
out = nk.zeros((4096, 8192), dtype="f64")  # out must be pre-allocated with correct shape and dtype

def packed_chunk(start, end):
    nk.dots_packed(left, packed, out=out, rows_begin=start, rows_end=end) # split left rows against one shared packed RHS

with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
    for start in range(0, 4096, 1024):
        pool.submit(packed_chunk, start, min(start + 1024, 4096))
```

`SYRK`-like work instead splits the row windows of one square output, each thread filling its own rows of the shared `out`:

```python
import concurrent.futures
import numpy as np
import numkong as nk

vectors = np.random.randn(4096, 768).astype(np.float32)
out = nk.zeros((4096, 4096), dtype="f64")  # out must be pre-allocated with correct shape and dtype

def symmetric_chunk(start, end):
    nk.dots_symmetric(vectors, out=out, rows_begin=start, rows_end=end) # split row windows of one square output

with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
    for start in range(0, 4096, 1024):
        pool.submit(symmetric_chunk, start, min(start + 1024, 4096))
```

OpenMP and other native schedulers still matter in lower layers.
For Python, the intended user-facing story is external partitioning around the GIL-free kernels you actually use.

## GPU Tensors through DLPack

Builds with `NUMKONG_CUDA_ARCH=all`, `NUMKONG_ROCM_ARCH=all` or `NUMKONG_METAL_ARCH=all` in the environment also carry the CUDA, ROCm or Metal kernels.
`nk.count_devices_cuda()` counts the devices this process sees, zero without the runtime or its kernels, and `nk.capabilities_enabled_cuda(0)` reports the mask device 0 dispatches with, raising `ValueError` past the last.
`nk.capabilities_detected_cuda` and `nk.capabilities_compiled_cuda` answer per device as their CPU twins do for the CPU, the `_rocm` and `_metal` functions do the same for the other vendors, and `configure_thread_cpu` is CPU only.
`nk.from_dlpack` imports a CUDA or ROCm tensor without a copy and records its device.
Only `DotsPackedMatrix`, the dots, angulars and euclideans `_packed` and `_symmetric` functions, `AttentionPackedMatrix`, `attention_packed`, `attention_packed_gradients` and `attention_rope`, the elementwise `add`, `scale`, `blend`, `fma`, `rmsnorm`, `rmscast` and `swiglu`, `nk.cast` and `Tensor.cast`, `moments` and `minmax`, `alignment`, `warping` and `superposition`, and `HaversinesPackedMatrix` and `VincentysPackedMatrix` run on it, with that device's enabled capabilities.
`add` there takes two contiguous tensors of the dtype of `out=`, and either `cast` a C-contiguous tensor.
`moments` and `minmax` reduce every element of a C-contiguous Tensor into the 0-D Tensors of `out=`, as per-axis reductions would need a launch per slice.
`alignment`, `warping` and `superposition` fill an `out=` tuple as the kernels lay it out, the first two with a `workspace=` that `nk.alignment_workspace` sizes.
`multiply` and `add` of a scalar stage through host memory, so a GPU mask makes them raise `BufferError`.
`scale`, `blend` and `fma` read `alpha` and `beta` on the device, so a GPU call takes them as 0-D Tensors of the scale dtype in memory it reaches.
`attention_packed_gradients` writes into its `query_gradient=`, `key_gradient=` and `value_gradient=`, and `attention_rope` rotates `x` in place unless given `out=`.
The shape functions, `haversines_packed` and `vincentys_packed` also take it for their outputs, and run a pack copied by `copy(capabilities)` when given the same `capabilities=`.
Element access, NumPy conversion, `cdist`, `maxsim_packed` and every other CPU kernel raise `BufferError` rather than read device memory.
No verb allocates, so every GPU call writes into an `out=` its device reaches.
The dots and attention families take that as a Tensor on the same device, and mixing devices raises `ValueError`.
The dots, angulars and euclideans `_packed` and `_symmetric` functions also take a `workspace=` on a GPU, which their `*_workspace` query sizes from the same rows, `stream=` and row bounds.
It returns an `nk.Workspace` of a `host` and a `device` side, each of `fastest_bytes`, `smallest_bytes` and `bytes_per_slot`, and `workspace=` takes the `device` one.
Where `device.smallest_bytes` is nonzero, pass writable, C-contiguous scratch the device reaches, of at least that size, and keep it alive and apart from the inputs and `out=` until the stream finishes.
On the CPU every query reports zeros and the keyword goes unused.
On CUDA and ROCm their runtime also checks per call that the device reaches every operand, raising `BufferError` for the rest.
The shape functions take any memory the device reaches, a Tensor or a buffer over managed or pinned memory, which the runtime checks per call, raising `BufferError` for the rest.
Unified memory comes only when asked for, as in `nk.ShapesPackedMatrix(points, offsets).copy(capabilities=gpu)` and `nk.zeros(shape, capabilities=gpu, memory=nk.MemoryKind.UNIFIED)`, which frees with the tensor and its views and refuses `resize()` and `reserve()`.
`nk.empty`, `nk.zeros`, `nk.ones` and `nk.full` take the `capabilities=`, `memory=` and `stream=` of `Tensor.copy`, so a GPU output needs no host tensor first.
The last three write their values on the CPU, so they raise `BufferError` for `DEVICE` memory of CUDA and ROCm: copy a host tensor there.
`memory=` picks the block of either by its `nk.MemoryKind`: `PINNED`, the default, host memory the device reads and copies without staging, `DEVICE`, which only the device addresses, or `UNIFIED`, whose pages migrate to whichever side touches them.
Metal and the CPU address all three from the host, and anything else, a string included, raises `TypeError`.
`nk.Stream.cuda(ordinal)`, beside `rocm` and `metal`, owns a stream on one device, serves every `stream=`, and is what `DEVICE` memory of CUDA and ROCm names its device by, raising `ValueError` without one.
A pinned or unified tensor passes beside device ones of its vendor, so `nk.dots_packed(a, packed, out=out)` takes `a` in device memory and `out` in pinned.
A copy follows the work queued on `stream=` and finishes before it returns, so its target is ready to read and its source free to go.
An `out=` that overlaps the tensor it copies raises `ValueError`.
`BlockScaledTensor.copy(capabilities=gpu)` copies its codes and block scales the same way.
A GPU call queues one launch on `stream=`, a `Stream`, or `None` for the vendor's default stream, and returns before it finishes, as PyTorch does, and `nk.stream_synchronize(capabilities, stream=stream)` waits for it.
`nk.Stream.adopt_cuda(ordinal, handle)`, beside `adopt_rocm` and `adopt_metal`, wraps a stream another library made, which that library keeps alive and frees.
Metal tensors are host-readable and keep running on the CPU kernels, except where the mask picks Metal, over blocks of its allocator.
The shape functions take it from their packs, while `DotsPackedMatrix`, `AttentionPackedMatrix`, the `_symmetric` functions, `add`, `rmsnorm`, `rmscast`, `swiglu` and `Tensor.cast` take it from `capabilities=nk.capabilities_enabled_metal(0)`, and the `_packed` functions from their packs.
Metal memory never crosses libraries: NumKong and StringZilla each keep their own registry of unified blocks, so a block one library copied is not one the other's Metal kernels reach.

```python
import torch
import numkong as nk

left = torch.randn(4096, 768, device="cuda", dtype=torch.bfloat16)
right = torch.randn(8192, 768, device="cuda", dtype=torch.bfloat16)
capabilities = nk.capabilities_enabled_cuda(right.device.index)
packed_storage = torch.empty(nk.DotsPackedMatrix.pack_size(8192, 768, "bf16", capabilities=capabilities),
                             device="cuda", dtype=torch.uint8)
result = torch.empty(4096, 8192, device="cuda", dtype=torch.float32)

stream = nk.Stream.adopt_cuda(right.device.index, torch.cuda.current_stream().cuda_stream)
packed = nk.DotsPackedMatrix(nk.from_dlpack(right), out=nk.from_dlpack(packed_storage), stream=stream)
nk.dots_packed(nk.from_dlpack(left), packed, out=nk.from_dlpack(result), stream=stream)
nk.stream_synchronize(capabilities, stream=stream)
```

## External Memory

NumKong implements the Python buffer protocol for zero-copy interop with NumPy, PyTorch, and other buffer-aware libraries.
Two additional primitives cover pointer-level workflows: `data_ptr` reads the integer address out of any `Tensor`, and `from_pointer()` wraps any integer address back into one.

`data_ptr` returns the raw address, suitable for passing into ctypes, CUDA, or any FFI boundary.
`from_pointer(address, shape, dtype, *, strides=None, owner=None)` creates a non-owning `Tensor` view.
The optional `owner` keeps the source object alive for the lifetime of the view.

```python
import numpy as np
import numkong as nk

# Round-trip through an integer address
matrix = nk.zeros((3, 4), dtype='f32')
address = matrix.data_ptr
matrix_view = nk.from_pointer(address, (3, 4), 'f32', owner=matrix)

# Wrap a NumPy array with zero copies
embeddings = np.random.randn(1024).astype(np.float32)
embeddings_view = nk.from_pointer(embeddings.ctypes.data, (1024,), 'f32', owner=embeddings)
nk.dot(embeddings, embeddings_view)  # same underlying data
```

PyTorch tensors already implement the buffer protocol, so most functions accept them directly.
For explicit pointer-level control, or to go the other direction, the same primitives apply:

```python
import torch

query = torch.randn(512)
nk.dot(query, query)  # buffer protocol, zero copy

# Explicit pointer wrap
query_view = nk.from_pointer(query.data_ptr(), tuple(query.shape), 'f32', owner=query)

# NumKong → PyTorch: 1D via buffer protocol, N-D via NumPy bridge
flat = torch.frombuffer(memoryview(nk_tensor), dtype=torch.float32)
shaped = torch.as_tensor(np.asarray(nk_tensor))
```

CUDA unified memory, pinned buffers, and mmap'd files all work the same way — any CPU-accessible pointer is valid.

```python
import ctypes, mmap

# CUDA unified memory (ensure CPU accessibility first)
cudart = ctypes.CDLL("libcudart.so")
unified_ptr = ctypes.c_void_p()
cudart.cudaMallocManaged(ctypes.byref(unified_ptr), 4096, 1)
cudart.cudaDeviceSynchronize()
unified = nk.from_pointer(unified_ptr.value, (1024,), 'f32')

# Memory-mapped file
with open("data.bin", "r+b") as f:
    mapping = mmap.mmap(f.fileno(), 0)
    mapped = nk.from_pointer(ctypes.addressof(
        ctypes.c_char.from_buffer(mapping)),
        (1024,), 'f32', owner=mapping)
```
