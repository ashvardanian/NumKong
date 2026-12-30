# NumKong for C++

The C++ SDK dispatches through the [C ABI](../c/README.md) using the fastest enabled capability that supports each call.
The input dtype determines the result type through aliases such as `nk::f32_t::dot_output_t`.
The [tests](../test/README.md) compare these results against wider references.

The scalars, allocators, vectors and tensors in `include/numkong/{types,memory,vector,tensor}.hpp` need only the C headers.
The verbs and pack owners in `cpp/numkong/` link the library.
Each pack owner lives beside the verbs that create and inspect it.
The umbrella header `numkong/numkong.hpp` includes every family in `ashvardanian::numkong`.

Vector operations accept contiguous runs such as `std::vector`, `std::array`, `std::span`, C arrays and `nk::vector_view`.
Pass a matrix or tensor to retain its rank and strides, or select one row explicitly with `matrix.row(i).as_vector()`.
Operations that produce arrays write to a mutable destination you supply.
Allocate the destination and reserve any packed storage once, then reuse them for each batch.

## Installation

Fetch the repository at configure time and link the target that matches how much of NumKong you need:

```cmake
include(FetchContent)

FetchContent_Declare(
    numkong
    GIT_REPOSITORY https://github.com/ashvardanian/NumKong.git
    GIT_SHALLOW TRUE
)
FetchContent_MakeAvailable(numkong)

target_link_libraries(my_target PRIVATE numkong::cpp) # or numkong::header numkong::types
```

`numkong::cpp` adds `cpp/`, installed into `include/numkong/` beside the C headers, as an include root beside the `c/` and `include/` of `numkong::types`, requires C++23, and links `numkong::static`, so the verbs dispatch through the compiled kernels.
The supported floor is GCC 15, Clang 22 with libstdc++ 15 or libc++ 22, Xcode 26 or VS 2026; CUDA code needs nvcc 13.5.
Building from source needs CMake 4.3, or 4.4 with CUDA, which `pip install cmake` provides where the system package is older.
`numkong::header` with `numkong::types` compiles every kernel into your own translation units instead and offers the containers, but not the verbs, which link the library; the [C guide](../c/README.md#installation) lists every target and the header-only trade-off.
An installed NumKong provides the same targets through `find_package(numkong CONFIG REQUIRED)`.

## Quickstart

This program computes a scalar dot product, then reuses a vector to hold the pairwise sums.

```cpp
#include <vector>
#include <numkong/numkong.hpp>

namespace nk = ashvardanian::numkong;

int main() {
    std::vector<nk::f32_t> a {1, 2, 3}, b {4, 5, 6};
    auto [dot, status] = nk::dot(a, b); // nk::f32_t::dot_output_t == nk::f64_t
    if (nk::failed(status)) return 1;

    std::vector<nk::f32_t> sums(a.size());
    if (nk::failed(nk::add(a, b, sums))) return 1;
    return double(dot) == 32 && float(sums[0]) == 5 ? 0 : 1;
}
```

Standard containers count storage values, so an `std::vector<nk::u1x8_t>` of 4 bytes holds 32 dimensions, while NumKong's own vectors and views count dimensions.
Runs must fill whole storage values, so odd bit and nibble lengths pad with zero bits up to the next byte, and a view ending mid-value is refused.
Strided views are refused with `nk::status_t::unexpected_dimensions_k`, and `vector_view::values()` turns a contiguous view into an `std::span` or refuses the same way.
The first typed input gives the kernel its dtype, including for C arrays, spans and NumKong views.
For raw storage, specify the dtype explicitly, as in `nk::dot<nk::f32_t>(raw_a, raw_b)`.
Calls with a destination return `nk::status_t`.
For example, `nk::scale(a, 2.0f, 1.0f, out)` takes a mutable run of the same size as `a`.
The metric for `nk::bilinear(a, b, metric)` and `nk::mahalanobis(a, b, metric)` must be a rank-two square matrix with contiguous rows, no padding and one row per vector dimension.
Scalar reductions return small structs, including `{sum, sumsq}` for `nk::moments(a)` and a `minmax_output` for `nk::minmax(a)`.
For an axis reduction such as `nk::sum(input, axis, output)`, provide the reduced shape or retain the axis with extent one.

## Statuses & Devices

Every kernel call takes an `nk::stream` last, and without one runs on the CPU with its best kernels.
Check the returned `nk::status_t` before using the output.
That scoped enum mirrors `nk_status_t` value for value, converts to it with `static_cast`, and is tested with `nk::succeeded` and `nk::failed` rather than as a `bool`.
Storage factories such as `nk::tensor<T>::zeros`, size queries and scalar reductions return an `nk::expected<T>` holding the `value` and its `status`, which converts to `true` on success and unpacks with structured bindings.
A failed factory leaves its `value` empty, while a zero-volume request succeeds with an empty one.
A stream belongs to one vendor by its type, `cpu_stream_t`, `cuda_stream_t`, `hip_stream_t` or `metal_stream_t`, and holds a device's queue with the capabilities enabled there:

```cpp
auto [stream, stream_status] = nk::cuda_stream_t::make(0); // GPU 0, or `missing_gpu_k` past the last one
if (nk::failed(stream_status)) return stream_status;
auto const serial = nk::cpu_stream_t::from_raw(nk_cap_serial_k, nullptr); // the CPU, held to its serial kernels
```

`from_raw` borrows a handle of yours, which stays yours to free, with the capabilities to pick kernels from.
A stream naming no capability that has the kernel, an empty mask included, answers `nk::status_t::missing_kernel_k`.
A monoversioned build keeps only its best capability, so a CPU stream narrowed below it answers the same.
To list devices and their capabilities, call `nk_count_devices_cuda`, `nk_capabilities_enabled_cuda` and their twins.

The verbs need the library, and every header in `cpp/numkong/` refuses to compile in a header-only build, which keeps the containers and calls each capability's kernels by name.
The [C guide](../c/README.md#capabilities-and-devices) describes the masks themselves.

## Scalar Types

The scalar types in `include/numkong/types.hpp` are storage tags over the C scalars the [C guide](../c/README.md#scalar-types) tabulates.
Each holds its raw layout, its `dtype()`, `from_raw`, the default output types, and the kernel function pointer signatures for each family.

Default promotions are encoded on the type.
For example, `f32_t::dot_output_t` is wider than `f32_t`.
`i8_t::dot_output_t` is `i32_t`.
`u1x8_t::dot_output_t` is `u32_t`.

Every wrapper writes the alias of its input type, like `typename in_type_::dot_output_t`, which is what its C kernel writes, so the result type is never a template argument.

An operation a multiversioned kernel of NumKong backs is a verb in `cpp/numkong/`, and its spelling on the type is deleted, naming the verb in its declaration.
That covers converting a narrow float to or from `float`, comparing and ordering the narrow floats, `sqrt`, `rsqrt` and `fma` of `f32_t`, `f64_t` and `f16_t`, the saturating integer arithmetic, and decoding a block-scaled block:

```cpp
#include <numkong/numkong.hpp>

namespace nk = ashvardanian::numkong;

nk::f16_t half = nk::cast<nk::f32_t, nk::f16_t>(1.5f);                 // was nk::f16_t(1.5f)
float wide = nk::to_f32(half);                                         // was float(half)
int sign = nk::order(half, nk::f16_t::zero());                         // was half > nk::f16_t::zero()
nk::f32_t root = nk::sqrt(nk::f32_t {2.0f});                           // was nk::f32_t {2.0f}.sqrt()
nk::i8_t clamped = nk::saturating_add(nk::i8_t {100}, nk::i8_t {100}); // 127
auto [narrow, status] = nk::cast<nk::f32_t, nk::e4m3_t>(wide, nk::cpu_stream_t {});
```

Each scalar verb runs the best CPU kernel and returns its value, and an overload taking a CPU stream returns an `nk::expected`.
Operations no kernel of NumKong backs stay on the type: the bit-level ones on every type, like `from_bits`, `is_nan`, `abs` and negation, and the plain arithmetic, comparisons and math of `f32_t`, `f64_t`, the complex types of those and the integers.
The narrow floats, `f16_t`, `bf16_t`, `e4m3_t`, `e5m2_t`, `e2m3_t`, `e3m2_t`, `ue8m0_t` and `ue4m3_t`, lost their implicit conversion to `float`, their construction from numbers, their arithmetic and comparison operators, their member math, and their `std::formatter`; the half-precision complex types lost their arithmetic and theirs.
The sub-byte types `i4x2_t`, `u4x2_t` and `u1x8_t` keep their `std::formatter`, which prints bits and nibbles.

## Tensors and Views

The native containers are where most integration mistakes happen.
They need to be documented explicitly.

- `vector<T, A>` owns storage and defaults to `heap_allocator<T, 64>`.
- `vector_view<T>` is a const strided non-owning view.
- `vector_span<T>` is a mutable strided non-owning view.
- `tensor<T, A, R>` owns rank-`R` storage and also defaults to aligned allocation.
- `tensor_view<T>` and `tensor_span<T>` are the view forms.
- `matrix`, `matrix_view`, and `matrix_span` are rank-2 aliases.

The important layout rules are:

- Signed strides are supported by the view types.
- Reversed and sliced views are valid for many elementwise and reduction kernels.
- `reshape` and `flatten` require contiguous layout.
- Matrix-style kernels care about _row contiguity_, not just total tensor contiguity.
- Negative strides are conceptually valid views, but matrix packing and packed matmul workflows are not written around them.

The API is intentionally not STL-shaped.
`vector_view`, `tensor_view`, and `matrix_view` prioritize signed strides, sub-byte storage, and kernel compatibility over resizable-container ergonomics.

Memory ownership is explicit.
`vector` and `tensor` deallocate through their allocator.
`vector_view`, `tensor_view`, `matrix_view`, and spans never own memory.
And heterogenous index types for `operator[]` enable more interesting access patterns:

```cpp
#include <numkong/numkong.hpp>

namespace nk = ashvardanian::numkong;
using nk::slice, nk::all, nk::f32_t, nk::tensor;

auto [t, status] = tensor<f32_t>::from({
    {1, 2, 3},
    {4, 5, 6},
    {7, 8, 9},
});
assert(nk::succeeded(status) && "allocated");

f32_t scalar_at_2d_coordinate = t[1, -1];
f32_t scalar_at_global_offset = t[5];
assert(scalar_at_2d_coordinate == scalar_at_global_offset && "same value");

auto view = t.view();
auto scalar_as_tensor = view[1, 1, slice];
auto second_row = view[1, slice];
auto second_column = view[all, 1, slice];
assert(second_row[1] == second_column[1] && "same value");
```

You can also use a more traditional syntax with member functions, also leveraging built-in functionality for hardware-accelerated strided reductions and elementwise operations along any axis combination.
Similar to NumPy, but statically typed:

```cpp
auto second_column = view[all, 1, slice];                 // strided column view → {2, 5, 8}
auto [minimum_index, argmin_status] = nk::argmin(second_column); // index of the minimum in the second column
```

The view types are conceptually close to `std::mdspan` from C++23.
The main differences are sub-byte element support, signed strides, and the kernel dispatch integration that `std::mdspan` does not provide.
If your codebase already uses `std::mdspan`, converting at the NumKong call boundary is straightforward:

```cpp
#include <numkong/numkong.hpp>
#include <mdspan>

namespace nk = ashvardanian::numkong;

// Existing std::mdspan from your codebase
float data[] = {1, 2, 3, 4, 5, 6, 7, 8, 9};
auto md = std::mdspan<float, std::extents<std::size_t, 3, 3>>(data);

// Wrap into a NumKong matrix_view — data pointer, extents, and strides map directly
auto view = nk::matrix_view<nk::f32_t>(
    reinterpret_cast<nk::f32_t const *>(md.data_handle()),
    md.extent(0), md.extent(1));

// Now use any NumKong kernel on it
auto [dot, status] = nk::dot(view.row(0).as_vector(), view.row(1).as_vector());
```

## Iterators and Enumeration

NumKong containers expose random-access iterators for element and row traversal.

- __`dimension_iterator`__ — random-access iterator over element values, used by `vector`, `vector_view`, and `vector_span`.
  Supports all standard iterator operations plus `index()` to retrieve the current position.
- __`axis_iterator`__ — random-access iterator over sub-views (rows), used by `tensor_view` and `tensor_span`.
  Also exposes `index()`.
- __`enumerate()`__ — free function returning a lightweight view that yields `{index, value}` pairs from any container with `begin()`/`end()`/`size()`.

```cpp
#include <numkong/numkong.hpp>

namespace nk = ashvardanian::numkong;

auto [v, v_status] = nk::vector<nk::f16_t>::zeros(128);
if (nk::failed(v_status)) return v_status;
for (auto [i, val] : nk::enumerate(v))
    std::printf("[%zu] = %f\n", i, nk::to_f32(val));

// index() on raw iterators
for (auto it = v.begin(); it != v.end(); ++it)
    std::printf("[%zu] = %f\n", it.index(), nk::to_f32(*it));
```

Since `tensor.hpp` includes `vector.hpp`, `enumerate()` works on tensor row views too.

Tensors also support range-for over all logical scalar elements, yielding `(position, value)` pairs.
For sub-byte types each dimension is a logical scalar.
Use `.dims()` to iterate values without positions.

```cpp
for (auto [pos, val] : matrix)          { /* pos is std::array<size_t, R> */ }
for (auto [pos, ref] : matrix.span())   { ref = nk::f32_t{1}; }
for (auto val : matrix.dims())          { /* scalar only, no position */ }
```

## Matrix Kernels

`nk::dots_packed_matrix` packs the right-hand side once and reuses it across any number of left-hand batches, with the economics the [C guide](../c/README.md#matrix-kernels) lists.

```cpp
#include <numkong/numkong.hpp>

namespace nk = ashvardanian::numkong;

auto [a, a_status] = nk::tensor<nk::f32_t>::full({2, 4}, nk::f32_t {1});
auto [b, b_status] = nk::tensor<nk::f32_t>::full({3, 4}, nk::f32_t {2});
if (nk::failed(a_status) || nk::failed(b_status)) return nk::failed(a_status) ? a_status : b_status;
auto [packed, packed_status] = nk::dots_packed_matrix<nk::f32_t>::make(b);
if (nk::failed(packed_status)) return packed_status;

auto [c, c_status] = nk::matrix<nk::f32_t::dot_output_t>::zeros({a.extent(0), b.extent(0)});
if (nk::failed(c_status)) return c_status;
auto [workspace, workspace_status] = nk::dots_packed_workspace<nk::f32_t>(a.extent(0), b.extent(0), b.extent(1));
if (nk::failed(workspace_status)) return workspace_status;
auto [scratch, scratch_status] = nk::vector<nk::byte_t>::uninitialized(workspace.device.fastest_bytes);
if (nk::failed(scratch_status)) return scratch_status;
auto status = nk::dots_packed(a, packed, c.span(), scratch);
```

The owner holds the bytes and the allocator.
To reuse that allocation for new data, call `packed.assign(b)` after all outstanding reads finish.
Packing grows the storage when the new pack exceeds `packed.capacity_bytes()`, and `packed.reserve(bytes)` grows it ahead of time.
Growing a live pack copies the bytes on the host, so a pack in [GPU memory](#external-memory) has no `reserve`: pack the widest operand first instead.
A packing kernel failure leaves the owner empty with its storage available for retry.
Call `nk::dots_packed_shape(packed)` for its column count and depth, and check the returned status before using either field.
On a GPU it waits for the stream of the pack's allocator.
On a GPU pass a result span and match the pack's column count and depth yourself so the launch can proceed without waiting for the header.
Keep the pack, inputs, outputs and workspace alive through completion.
For a kernel that needs scratch space, query its workspace requirements and pass an aligned `std::span<nk::byte_t>` after the output.
The same pack can feed `nk::angulars_packed` and `nk::euclideans_packed` with destinations of their respective result types.

For training through C = A × Wᵀ, `make_transposed(w)` packs Wᵀ without a copy, as `make` does from a view with contiguous columns like `w.as_matrix().transpose()`, so the gradient of A is `nk::dots_packed` of the gradient of C narrowed to the dtype of A.
`nk::dots_packed_gradients` writes the `f32` gradient of W for `bf16` and `f16` inputs, with scratch that `nk::dots_packed_gradients_workspace` sizes.

```cpp
auto [w_transposed, w_transposed_status] = nk::dots_packed_matrix<nk::bf16_t>::make_transposed(w); // for the gradient of A
if (nk::failed(w_transposed_status)) return w_transposed_status;
auto [w_gradient, w_gradient_status] = nk::matrix<nk::f32_t>::zeros({w.extent(0), w.extent(1)});
if (nk::failed(w_gradient_status)) return w_gradient_status;
auto [workspace, workspace_status] = nk::dots_packed_gradients_workspace<nk::bf16_t>(a.extent(0), w.extent(0), w.extent(1));
if (nk::failed(workspace_status)) return workspace_status;
auto [scratch, scratch_status] = nk::vector<nk::byte_t>::uninitialized(workspace.device.fastest_bytes);
if (nk::failed(scratch_status)) return scratch_status;
auto status = nk::dots_packed_gradients(c_gradient, a, w_gradient.span(), scratch);
```

## Symmetric Kernels

The symmetric kernels solve a different problem.
They compute self-similarity or self-distance without paying for both triangles independently.

```cpp
auto [vectors, vectors_status] = nk::tensor<nk::f32_t>::full({100, 768}, nk::f32_t {1});
if (nk::failed(vectors_status)) return vectors_status;
auto [gram, gram_status] = nk::matrix<nk::f32_t::dot_output_t>::zeros({100, 100});
auto [angular_dists, angular_status] = nk::matrix<nk::f32_t::angular_output_t>::zeros({100, 100});
if (nk::failed(gram_status)) return gram_status;
if (nk::failed(angular_status)) return angular_status;
auto status = nk::dots_symmetric(vectors.as_matrix(), gram.span());
if (nk::succeeded(status)) status = nk::angulars_symmetric(vectors.as_matrix(), angular_dists.span());
```

This is SYRK-like in the sense that the output is square and symmetric.
The important difference from packed GEMM-style work is the partitioning model.
You typically split by output row windows, not by distinct left batches against a shared packed right-hand side.

The arithmetic advantage is straightforward.
The symmetric kernels avoid recomputing both `(i, j)` and `(j, i)` pairs.
That cuts the pair count almost in half before any micro-kernel details matter.

## Shape Distances

The `nk::shapes_packed_matrix` owner packs every cloud in one call of the [C shape kernels](../c/README.md#many-to-many-shape-distances), and owns the host and device block they fill.
The C verbs take a range of row clouds against every column cloud, so concurrent calls over disjoint row ranges of one result matrix are safe.
Call `nk::shapes_packed_poses(packs, index)` to inspect a cloud once the pack's stream is done, checking its status, and `nk::shapes_packed_shape(packs).largest_points` to size a workspace.
Use `make_normalized` or `assign_normalized` to normalize each cloud during packing.

```cpp
nk::f32_t const points[] = {0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1,            // query: rows 0-3
                            0, 0, 0, 0, 2, 0, 0, 0, 2, 2, 0, 0, 1, 1, 1};  // candidate: rows 4-8
std::uint32_t const offsets[] = {0, 4, 9};
auto [packs, status] = nk::shapes_packed_matrix<nk::f32_t>::make({points, 9, 3}, {offsets, 3u});
if (nk::failed(status)) return status;
nk::f64_t distances[4];
status = nk::hausdorffs_packed(packs, packs, {distances, 2, 2}, {}, nk::f64_t::positive_infinity());
```

The result span must have one row per cloud in the first pack and one column per cloud in the second.
For rotations, pass a contiguous `[rows, columns, 3, 3]` span in place of `{}`.
The geodesic calls `nk::haversines_packed(a, b, distances)` and `nk::vincentys_packed(a, b, distances)` take two `nk::haversines_packed_matrix` or `nk::vincentys_packed_matrix` owners, each from its own `make(latitudes, longitudes)`, and an F64 distance matrix.
Match its dimensions to the point counts of the two packs before a GPU launch.

## Chain Alignments

`nk::alignment`, `nk::warping` and `nk::superposition` forward to the [C alignment kernels](../c/README.md#chain-alignments) over `nk::f64_t` or `nk::f32_t` chains, and `nk::alignment_workspace` and `nk::warping_workspace` size the scratch of the two dynamic programs:

```cpp
nk::f64_t const costs[] = {0, 1, 1, 0}; // 2 rows of 2 columns
auto [workspace, status] = nk::warping_workspace<nk::f64_t>(2, 2);
if (nk::failed(status)) return status;
auto [scratch, scratch_status] = nk::vector<nk::byte_t>::uninitialized(workspace.device.fastest_bytes);
if (nk::failed(scratch_status)) return scratch_status;
nk_u32_t path_rows[4], path_columns[4];
nk_size_t count = 0;
nk::f64_t cost;
status = nk::warping(nk::matrix_view<nk::f64_t>(costs, 2, 2), {}, {}, {path_rows, 4u},
                     {path_columns, 4u}, count, cost, scratch);
```

`nk::superposition` takes the path's rows and columns as its pairs and writes the rotation, the translation and the RMSD taking one chain onto the other.

## MaxSim

MaxSim is the late-interaction primitive used by systems such as [ColBERT](https://arxiv.org/abs/2004.12832).
It is not generic matrix multiplication.
It packs query and document token vectors into a scoring-specific layout and computes a late-interaction score.

```cpp
auto [queries, queries_status] = nk::tensor<nk::bf16_t>::full({32, 128}, nk::bf16_t::one());
auto [docs, docs_status] = nk::tensor<nk::bf16_t>::full({192, 128}, nk::bf16_t::one());
if (nk::failed(queries_status) || nk::failed(docs_status)) return nk::failed(queries_status) ? queries_status : docs_status;

auto [q, q_status] = nk::maxsim_packed_matrix<nk::bf16_t>::make(queries);
auto [d, d_status] = nk::maxsim_packed_matrix<nk::bf16_t>::make(docs);
if (nk::failed(q_status) || nk::failed(d_status)) return nk::failed(q_status) ? q_status : d_status;
auto [score, score_status] = nk::maxsim_packed(q, d);
```

The two `maxsim_packed_matrix` operands may use different allocators.
Its footprint is exposed through `size_bytes()`.

## Packed Attention

Attention packs a ragged batch of keys and values once, then attends to it with any number of query batches.
Pass the key-value head count and query offsets alongside the `attention_packed_matrix` owner.
The query offsets divide the query tensor into as many segments as the keys, with possibly different lengths for decoding.
The packing overload reads the key offsets and lengths on the host.
Inspect the directory with `nk::attention_packed_shape(packed)`, which on a GPU waits for the stream of the pack's allocator.
The returned pointers borrow the pack and remain in its address space.
A device launch assumes matching dimensions and valid query offsets.

```cpp
#include <numkong/attention.hpp>

// Two sequences of 32 and 64 tokens, 8 query heads over 2 key-value heads of depth 64
auto [keys, keys_status] = nk::tensor<nk::bf16_t>::full({96, 2, 64}, nk::bf16_t::one());
auto [values, values_status] = nk::tensor<nk::bf16_t>::full({96, 2, 64}, nk::bf16_t::one());
auto [queries, queries_status] = nk::tensor<nk::bf16_t>::full({96, 8, 64}, nk::bf16_t::one());
auto [output, output_status] = nk::tensor<nk::f32_t>::zeros({96, 8, 64});
for (nk::status_t made : {keys_status, values_status, queries_status, output_status})
    if (nk::failed(made)) return made;
nk_u32_t const offsets[] = {0, 32, 96}, lengths[] = {32, 64};

nk::vector_view<nk_u32_t> const boundaries(offsets, 3u);
auto [packed, status] = nk::attention_packed_matrix<nk::bf16_t>::make(keys.view(), values.view(), boundaries, {lengths, 2u});
if (nk::failed(status)) return status;
std::size_t const all_keys = std::numeric_limits<std::size_t>::max(), causal = 0;
status = nk::attention_packed(queries.view(), packed, boundaries, output.span(), {}, keys.extent(1), 0.125f,
                              all_keys, causal, {});
```

The two window sizes specify how many keys before and after its position a query can attend to.
Queries align to the end of each segment's keys, so `keys_after = 0` is causal for prefill and decode alike, and `keys_before = 4095` with it attends to at most 4096 keys per row.
For explicit task windows across workers, use the C attention dispatch functions.

## Parallelism

NumKong does not manage its own threads.
That is deliberate.
The library is designed to sit inside a larger scheduler.

GEMM-like packed work is usually partitioned across row ranges of `A` against one shared packed `B`:

```cpp
using nk::range, nk::all, nk::slice;
fork_union.parallel_for(0, worker_count, [&](std::size_t t) {
    auto start = t * rows_per_worker;
    auto stop = std::min(start + rows_per_worker, total_rows);
    auto a_slice = a[range(start, stop), all, slice].as_matrix();
    auto c_slice = c[range(start, stop), all, slice].as_matrix();
    statuses[t] = nk::dots_packed(a_slice, packed, c_slice);
});
```

SYRK-like symmetric work is partitioned by output row windows on one matrix:

```cpp
fork_union.parallel_for(0, worker_count, [&](std::size_t t) {
    auto start = t * rows_per_worker;
    auto count = std::min(rows_per_worker, total_rows - start);
    statuses[t] = nk::dots_symmetric(vectors.as_matrix(), gram.as_matrix(), start, start + count);
    if (nk::succeeded(statuses[t]))
        statuses[t] = nk::angulars_symmetric(vectors.as_matrix(), angular_dists.as_matrix(), start, start + count);
});
```

We recommend [ForkUnion](https://github.com/ashvardanian/ForkUnion) for that host-side orchestration.
OpenMP is still a reasonable fit if the rest of your application already uses it.
Manual thread pools and task systems also work well because the kernels have explicit row-range interfaces.

The C++26 Executors TS (`std::execution`) is a natural fit here.
NumKong kernels take explicit row-range parameters and do not own threads, so they compose directly with `std::execution::bulk` or any sender/receiver scheduler.
When executors ship in your toolchain, replacing the `parallel_for` lambda above with a `bulk` sender is a one-line change.

## External Memory

C++ views wrap any pointer without ownership, and owning containers accept any C++ Allocator.
`heap_allocator` defaults to 64-byte alignment for owned containers, but unaligned caller inputs are still valid for the kernels that accept raw pointers or views.

```cpp
auto view = nk::tensor_view<nk::f32_t>(mmap_ptr, rows, columns);                      // non-owning view
auto v = nk::vector<float, nk::heap_allocator<float, 4096>>::zeros(1024);          // allocator-aware owning
```

`policy_allocator<T>` adapts any C `nk_allocator_t` policy, such as an arena, with the stream its allocations name or null, as its frees name none:

```cpp
nk_allocator_t arena;
if (auto status = nk_allocator_init_arena(&arena, buffer, buffer_bytes, 64); status != nk_success_k) return nk::status_t(status);
auto [weights, weights_status] = nk::vector<nk::f32_t, nk::policy_allocator<nk::f32_t>>::zeros(1024, {arena, nullptr});
```

GPU memory has one allocator type per vendor and kind, declared in `<numkong/devices.hpp>` and named after the vendor's API, with CUDA's shown here and `hip_` and `metal_` ones beside them.

| Allocator                   | Memory                                          | Host writes it |
| :-------------------------- | :---------------------------------------------- | :------------- |
| `cuda_device_allocator<T>`  | blocks only the device addresses                | no             |
| `cuda_pinned_allocator<T>`  | host blocks that device copies without staging  | yes            |
| `cuda_unified_allocator<T>` | managed blocks the host and device both address | yes            |

`make(stream)` binds an allocator to the stream whose device holds its blocks, and returns `missing_gpu_k` in a build without that vendor or, for device memory, on a stream with a null handle.
Another vendor's stream doesn't compile.
It must outlive device blocks, which are allocated in its order and freed behind the work queued on it without waiting.
`make` and `assign` of a `dots_packed_matrix` or an `attention_packed_matrix` run on the allocator's stream and lay the pack out for its capabilities, so join it before another stream reads the pack.
The geospatial packs have one layout on every device and take a stream of their own, which for device memory must be the allocator's, or they answer `device_memory_mismatch_k`.
Pinned and unified blocks may outlive it, as freeing them waits for all work on their device.

```cpp
#include <numkong/devices.hpp>

auto [stream, stream_status] = nk::cuda_stream_t::make(0);
if (nk::failed(stream_status)) return stream_status;
auto [unified, unified_status] = nk::cuda_unified_allocator_t::make(stream);
auto [memory, memory_status] = nk::cuda_device_allocator_t::make(stream);
if (nk::failed(unified_status) || nk::failed(memory_status)) return nk::failed(unified_status) ? unified_status : memory_status;

auto [b, b_status] = nk::tensor<nk::f32_t, nk::cuda_unified_allocator<nk::f32_t>>::full({256, 512}, nk::f32_t::one(), unified);
if (nk::failed(b_status)) return b_status;
auto [packed, packed_status] = nk::dots_packed_matrix<nk::f32_t, nk::cuda_device_allocator_t>::make(b, memory);
if (nk::failed(packed_status)) return packed_status;
```

A container over a device allocator has `uninitialized`, its shape and its raw pointers, while `zeros`, `full`, indexing, iteration, `reserve` and the implicit `std::span` don't compile, on Metal too.
A `std::vector` over one doesn't compile either where it would write: "The host can't write device memory".
`std::basic_string`, `std::deque` and `std::unordered_map` write past that check, so they compile over device memory and crash: use an `nk::vector` instead.
A product or distance over a dots or attention pack takes a stream of its allocator's vendor, so a call without one doesn't compile over GPU memory, unified included.
A stream with other capabilities than the pack was laid out for, such as another GPU's or a narrowed CPU one, answers `missing_kernel_k`.
A device tensor or vector given to a verb without a stream does compile and crashes, so name its stream.
