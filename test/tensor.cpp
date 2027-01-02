/**
 *  @file test/tensor.cpp
 *  @author Ash Vardanian
 *  @date February 6, 2026
 *  @brief C++ vector type instantiation tests.
 */
#undef NDEBUG // ! A test's oracle must stay live in every build

#include <array>   // `std::array`
#include <complex> // `std::complex`
#include <format>  // `std::format`
#include <limits>  // `std::numeric_limits`
#include <random>  // `std::mt19937`
#include <span>    // `std::span`
#include <vector>  // `std::vector`

#include "harness.hpp" // `comparison_family_t`

#include "numkong/attention.hpp"    // `attention_packed_matrix`, `attention_packed`
#include "numkong/cast.hpp"         // `cast`
#include "numkong/devices.hpp"      // `cuda_device_allocator`, `stream`
#include "numkong/dot.hpp"          // `dot`
#include "numkong/dots.hpp"         // `dots_packed_matrix`, `dots_packed_shape`
#include "numkong/each.hpp"         // `sub`
#include "numkong/maxsim.hpp"       // `maxsim_packed_matrix`, `maxsim_packed`
#include "numkong/random.hpp"       // `fill_uniform`
#include "numkong/spatial.hpp"      // `euclidean`
#include "numkong/spatials.hpp"     // `angulars_symmetric`
#include "numkong/curved.hpp"       // `bilinear`
#include "numkong/reduce.hpp"       // `sum`
#include "numkong/set.hpp"          // `hamming`
#include "numkong/trigonometry.hpp" // `sin`

/*  Explicit instantiations for tensor types, forcing full compilation of all APIs. */
template struct nk::tensor<nk::f32_t>;
template struct nk::tensor<nk::f64_t>;
template struct nk::tensor<nk::f16_t>;
template struct nk::tensor<nk::bf16_t>;
template struct nk::tensor<nk::i8_t>;
template struct nk::tensor<nk::f32_t, nk::cuda_device_allocator<nk::f32_t>>;
template struct nk::vector<nk::f32_t, nk::cuda_device_allocator<nk::f32_t>>;

/*  Views and spans for rank-2 matrices and the default rank. */
template struct nk::tensor_view<nk::f32_t, 2>;
template struct nk::tensor_view<nk::f32_t, 8>;
template struct nk::tensor_span<nk::f32_t, 2>;
template struct nk::tensor_span<nk::f32_t, 8>;
template struct nk::tensor_view<nk::bf16_t, 2>;
template struct nk::tensor_span<nk::bf16_t, 2>;

namespace ashvardanian::numkong::test {

template <typename value_type_>
error_stats_t test_vector_basics() {
    error_stats_t stats(comparison_family_t::exact_k);
    constexpr std::size_t dims_per_value = nk::dimensions_per_value<value_type_>();
    constexpr std::size_t test_dims = 64 * dims_per_value;
    auto v = make_vector<value_type_>(test_dims);
    stats.expect_true(v.size() == test_dims, "vector size");
    stats.expect_true(v.size_values() == test_dims / dims_per_value, "vector value count");
    std::size_t count = 0;
    for (auto it = v.begin(); it != v.end(); ++it) ++count;
    stats.expect_true(count == test_dims, "iterated element count");
    return stats;
}

error_stats_t test_vector_indexing() {
    error_stats_t stats(comparison_family_t::exact_k);
    auto v = make_vector<float>(5);
    for (std::size_t i = 0; i < v.size(); ++i) v[i] = static_cast<float>(i + 1);

    auto view = nk::vector_view<float>(v.values_data(), unsigned(v.size()));
    auto span = nk::vector_span<float>(v.values_data(), unsigned(v.size()));
    auto strided = nk::vector_view<float>(reinterpret_cast<nk::byte_t const *>(v.values_data()), 3u, sizeof(float));

    stats.expect_true(v[std::size_t {2}] == 3.0f, "vector unsigned indexing failed");
    stats.expect_true(view[2u] == 3.0f, "view unsigned indexing failed");
    stats.expect_true(view[std::ptrdiff_t {-1}] == 5.0f, "view signed indexing failed");
    stats.expect_true(span[unsigned {3}] == 4.0f, "span unsigned indexing failed");
    stats.expect_true(strided[2u] == 3.0f, "raw view unsigned stride ctor failed");
    nk::vector_view<float> const spanned = std::span<float const>(v);
    stats.expect_true(spanned.size() == 5 && spanned[4u] == 5.0f, "view from a span failed");
    nk::vector_span<float> const writable = std::span<float>(v);
    writable[0u] = 7.0f;
    stats.expect_true(writable.size() == 5 && v[std::size_t {0}] == 7.0f, "span from a span failed");
    v[std::size_t {0}] = 1.0f;

    auto sub = view[nk::range(1u, 4u)];
    stats.expect_true(sub.size() == 3, "unsigned range size mismatch");
    stats.expect_true(sub[0u] == 2.0f, "unsigned range first element mismatch");

    auto tail = view[nk::range(-3, -1)];
    stats.expect_true(tail.size() == 2, "signed range size mismatch");
    stats.expect_true(tail[0u] == 3.0f, "signed range first element mismatch");
    stats.expect_true(tail[1u] == 4.0f, "signed range last element mismatch");
    auto wide = make_vector<float>(100);
    wide[50] = 3.14f;
    wide[-1] = 42.0f;
    stats.expect_true(wide[50] == 3.14f && wide[99] == 42.0f, "vector signed indexing failed");
    return stats;
}

error_stats_t test_move_semantics() {
    error_stats_t stats(comparison_family_t::exact_k);
    auto v1 = make_vector<nk::f32_t>(100);
    v1[50] = nk::f32_t(42.0f);

    nk::vector<nk::f32_t> v2 = std::move(v1);
    stats.expect_true(v2.size() == 100, "move ctor size mismatch");
    stats.expect_true(v2[50] == nk::f32_t(42.0f), "move ctor value mismatch");
    stats.expect_true(v1.size() == 0, "moved-from vector not empty"); // NOLINT(bugprone-use-after-move)

    nk::vector<nk::f32_t> v3;
    v3 = std::move(v2);
    stats.expect_true(v3.size() == 100, "move assign size mismatch");
    stats.expect_true(v3[50] == nk::f32_t(42.0f), "move assign value mismatch");
    return stats;
}

error_stats_t test_swap() {
    error_stats_t stats(comparison_family_t::exact_k);
    auto v1 = make_vector<nk::i8_t>(10);
    auto v2 = make_vector<nk::i8_t>(20);
    v1[0] = nk::i8_t(1);
    v2[0] = nk::i8_t(2);

    swap(v1, v2);
    stats.expect_true(v1.size() == 20, "swap v1 size mismatch");
    stats.expect_true(v2.size() == 10, "swap v2 size mismatch");
    stats.expect_true(v1[0] == nk::i8_t(2), "swap v1 value mismatch");
    stats.expect_true(v2[0] == nk::i8_t(1), "swap v2 value mismatch");
    return stats;
}

error_stats_t test_view_span_rev() {
    error_stats_t stats(comparison_family_t::exact_k);
    auto v = make_vector<float>(5);
    v[0] = 1.0f;
    v[1] = 2.0f;
    v[2] = 3.0f;
    v[3] = 4.0f;
    v[4] = 5.0f;

    auto view = v.view();
    stats.expect_true(view.size() == 5, "view size mismatch");
    stats.expect_true(view[-1] == 5.0f, "view signed indexing failed");

    auto span = v.span();
    span[0] = 10.0f;
    stats.expect_true(v[0] == 10.0f, "span write-through failed");

    auto rev = view.rev();
    stats.expect_true(rev[0] == 5.0f, "reversed view first element mismatch");
    stats.expect_true(rev[4] == 10.0f, "reversed view last element mismatch");
    return stats;
}

error_stats_t test_range_slicing() {
    error_stats_t stats(comparison_family_t::exact_k);
    auto v = make_vector<float>(5);
    v[0] = 1.0f;
    v[1] = 2.0f;
    v[2] = 3.0f;
    v[3] = 4.0f;
    v[4] = 5.0f;

    auto sub = v[nk::range(1, 4)];
    stats.expect_true(sub.size() == 3, "range slice size mismatch");
    stats.expect_true(sub[0] == 2.0f, "range slice first element mismatch");
    stats.expect_true(sub[2] == 4.0f, "range slice last element mismatch");
    return stats;
}

/** Whether the host may zero or index a tensor over @p allocator_type_ memory. */
template <typename allocator_type_>
concept a_zeroed_tensor_ = requires { nk::tensor<nk::f32_t, allocator_type_>::zeros({2, 3}); };
template <typename allocator_type_>
concept an_indexed_tensor_ = requires(nk::tensor<nk::f32_t, allocator_type_> &tensor) { tensor[0]; };

/** Whether any host iterator, span or random fill opens on @p container_type_ . */
template <typename container_type_>
concept a_host_walked_ = requires(std::mt19937 &generator,
                                  container_type_ &container) { nk::fill_uniform(generator, container); } ||
                         std::is_convertible_v<container_type_ const &, std::span<nk::f32_t const>> ||
                         requires(container_type_ const &container) { container.cbegin(); } ||
                         requires(container_type_ const &container) { container.end(); };

/** Whether a stream of @p vendor_ makes an @p allocator_type_ . */
template <typename allocator_type_, nk_capability_t vendor_>
concept a_made_allocator_ = requires(nk::stream<vendor_> const &stream) { allocator_type_::make(stream); };

/** Whether a product over a pack in @p allocator_type_ memory compiles on a @p vendor_ stream. */
template <typename allocator_type_, nk_capability_t vendor_>
concept a_read_pack_ = requires(
    nk::matrix_view<nk::f32_t> a, nk::dots_packed_matrix<nk::f32_t, allocator_type_> const &packed,
    nk::matrix_span<nk::f64_t> products, std::span<nk::byte_t> workspace,
    nk::stream<vendor_> const &stream) { nk::dots_packed(a, packed, products, workspace, stream); };

static_assert(nk::a_writable_vector_handle_<nk::vector<nk::f32_t, nk::cuda_unified_allocator<nk::f32_t>>> &&
                  a_zeroed_tensor_<nk::hip_unified_allocator<nk::f32_t>> &&
                  an_indexed_tensor_<nk::metal_pinned_allocator<nk::f32_t>> &&
                  nk::a_reachable_allocator_<nk::cuda_pinned_allocator_t, nk_cap_cpus_k>,
              "the host reaches unified and page-locked memory, so containers and CPU verbs take both");
static_assert(!nk::a_writable_vector_handle_<nk::vector<nk::f32_t, nk::cuda_device_allocator<nk::f32_t>>> &&
                  !a_zeroed_tensor_<nk::hip_device_allocator<nk::f32_t>> &&
                  !an_indexed_tensor_<nk::metal_device_allocator<nk::f32_t>> &&
                  !a_host_walked_<nk::vector<nk::f32_t, nk::cuda_device_allocator<nk::f32_t>>> &&
                  !a_host_walked_<nk::tensor<nk::f32_t, nk::cuda_device_allocator<nk::f32_t>>>,
              "the host would fault on GPU memory, so no container writes or reads it there");
static_assert(!nk::a_reachable_allocator_<nk::cuda_device_allocator_t, nk_cap_cpus_k>,
              "a CPU verb would fault on a pack in GPU memory, so it needs that GPU's stream");
static_assert(a_made_allocator_<nk::cuda_unified_allocator_t, nk_cap_cuda_k> &&
                  !a_made_allocator_<nk::cuda_unified_allocator_t, nk_cap_rocm_k> &&
                  !a_made_allocator_<nk::cuda_unified_allocator_t, nk_cap_cpus_k>,
              "an allocator takes the streams of its own vendor alone");
static_assert(a_read_pack_<nk::heap_allocator<nk::byte_t>, nk_cap_cpus_k> &&
                  a_read_pack_<nk::cuda_device_allocator_t, nk_cap_cuda_k> &&
                  !a_read_pack_<nk::cuda_unified_allocator_t, nk_cap_cpus_k> &&
                  !a_read_pack_<nk::cuda_unified_allocator_t, nk_cap_rocm_k>,
              "a pack is laid out for its allocator's vendor, even where the host reaches it");

/** Device memory needs a stream to name its device, and an allocator whose vendor this build leaves
 *  out reports so and hands out nothing. */
error_stats_t test_device_allocators() {
    error_stats_t stats(comparison_family_t::exact_k);
    stats.expect_true(
        nk::cuda_device_allocator_t::make(nk::cuda_stream_t::from_raw(nk_cap_cuda_k, nullptr)).status ==
                nk::status_t::missing_gpu_k &&
            nk::hip_device_allocator_t::make(nk::hip_stream_t::from_raw(nk_cap_rocm_k, nullptr)).status ==
                nk::status_t::missing_gpu_k &&
            nk::metal_device_allocator_t::make(nk::metal_stream_t::from_raw(nk_cap_metal_k, nullptr)).status ==
                nk::status_t::missing_gpu_k,
        "device memory was handed out without a stream");
    auto [bytes, made] = nk::cuda_pinned_allocator_t::make(nk::cuda_stream_t::from_raw(nk_cap_cuda_k, nullptr));
    if (nk::succeeded(made)) return stats;
    stats.expect_true(made == nk::status_t::missing_gpu_k, "a build without CUDA made its allocator");
    stats.expect_true(bytes.allocate(64) == nullptr, "a failed allocator handed out memory");
    return stats;
}

/** One block at @c offset bytes into aligned storage, how many bytes came back, on what stream. */
struct single_block_t {
    alignas(64) std::byte storage[64];
    std::size_t offset = 0, freed_bytes = 0;
    nk_stream_t freed_on = nullptr;

    static void *allocate(nk_size_t bytes, void *handle, nk_stream_t) noexcept {
        single_block_t &block = *static_cast<single_block_t *>(handle);
        return bytes ? block.storage + block.offset : nullptr;
    }
    static void free(void *, nk_size_t bytes, void *handle, nk_stream_t stream) noexcept {
        static_cast<single_block_t *>(handle)->freed_bytes = bytes;
        static_cast<single_block_t *>(handle)->freed_on = stream;
    }
};

/** Zero values still take a block, one too loosely aligned for its type goes back, a policy that
 *  can't free hands out none, and only device memory names and compares the stream it frees on. */
error_stats_t test_policy_allocators() {
    error_stats_t stats(comparison_family_t::exact_k);
    single_block_t block;
    nk::policy_allocator<nk::byte_t> bytes({single_block_t::allocate, single_block_t::free, &block}, nullptr);
    nk::byte_t *const empty = bytes.allocate(0);
    stats.expect_true(empty != nullptr, "zero values took no block");
    bytes.deallocate(empty, 0);
    stats.expect_true(block.freed_bytes == 1, "zero values freed other bytes than they took");

    char handles[2];
    auto *const stream = reinterpret_cast<nk_stream_t>(&handles[0]);
    auto *const other = reinterpret_cast<nk_stream_t>(&handles[1]);
    nk::cuda_device_allocator_t device(bytes.policy, stream);
    device.deallocate(device.allocate(1), 1);
    stats.expect_true(block.freed_on == stream && device != nk::cuda_device_allocator_t(bytes.policy, other),
                      "device memory left its stream");
    auto [storage, stored] = nk::vector<nk::byte_t, nk::cuda_device_allocator_t>::uninitialized(8, device);
    stats.expect_true(
        nk::succeeded(stored) && storage.resize_uninitialized(4, other) == nk::status_t::device_memory_mismatch_k &&
            storage.size() == 8 && nk::succeeded(storage.resize_uninitialized(4, stream)) && storage.size() == 4,
        "device memory was sized for another stream than its own");
    nk::cuda_pinned_allocator_t pinned(bytes.policy, stream);
    pinned.deallocate(pinned.allocate(1), 1);
    stats.expect_true(block.freed_on == nullptr && pinned == nk::cuda_pinned_allocator_t(bytes.policy, other),
                      "memory the host reaches was bound to its stream");

    block.offset = 1;
    stats.expect_true(nk::policy_allocator<nk::f32_t>(bytes).allocate(4) == nullptr && block.freed_bytes == 16,
                      "a misaligned block was kept");
    bytes.policy.free = nullptr;
    stats.expect_true(bytes.allocate(1) == nullptr, "a block nothing can free was handed out");
    return stats;
}

error_stats_t test_custom_allocator() {
    error_stats_t stats(comparison_family_t::exact_k);
    using custom_alloc_t = nk::heap_allocator<nk::f32_t, 128>;
    auto [v, v_status] = nk::vector<nk::f32_t, custom_alloc_t>::zeros(256);
    stats.expect_true(nk::succeeded(v_status), "custom allocator allocation failed");
    stats.expect_true(v.size() == 256, "custom allocator size mismatch");
    v[128] = nk::f32_t(99.0f);
    stats.expect_true(v[128] == nk::f32_t(99.0f), "custom allocator value mismatch");
    stats.expect_true(reinterpret_cast<std::size_t>(v.data()) % 128 == 0, "custom allocator alignment mismatch");
    stats.expect_true(custom_alloc_t().allocate((std::numeric_limits<std::size_t>::max)()) == nullptr,
                      "allocation size overflow accepted");

    // The bytes of 2^60 such rows wrap to zero, which leaves the 16 of the last one.
    std::size_t const wrapped_rows = (std::size_t {1} << 60) + 1;
    auto [wrapped, wrapped_status] = nk::tensor<nk::f32_t>::uninitialized({wrapped_rows, 4});
    stats.expect_true(wrapped_status == nk::status_t::unexpected_dimensions_k && wrapped.empty(),
                      "tensor of a wrapped size allocated");
    auto [row, row_status] = nk::tensor<nk::f32_t>::zeros({1, 4});
    stats.expect_true(nk::succeeded(row_status) &&
                          row.resize({wrapped_rows, 4}) == nk::status_t::unexpected_dimensions_k && row.extent(0) == 1,
                      "tensor resized to a wrapped size");
    stats.expect_true(row.view().reshape({wrapped_rows, 4}).empty(), "view reshaped to a wrapped size");

    alignas(64) char storage[256];
    nk_allocator_t policy;
    stats.expect_true(nk_allocator_init_arena(&policy, storage, sizeof(storage), 64) == nk_success_k,
                      "arena initialization failed");
    nk::policy_allocator<float> arena(policy, nullptr);
    nk::policy_allocator<char> rebound(arena);
    stats.expect_true(rebound == arena && rebound != nk::policy_allocator<char> {}, "rebind lost allocation context");
    stats.expect_true(rebound.allocate(sizeof(storage)) == nullptr, "arena accepted oversized allocation");
    auto *first = rebound.allocate(64);
    stats.expect_true(first == storage + 64, "failed allocation consumed arena space");
    auto const saved = policy;
    stats.expect_true(nk_allocator_init_heap(&policy, 3) == nk_unexpected_dimensions_k &&
                          policy.allocate == saved.allocate && policy.free == saved.free &&
                          policy.handle == saved.handle,
                      "invalid initializer changed allocation policy");
    rebound.deallocate(first, 64);

    return stats;
}

/** One packed type's dimensions: storage counts whole values, element reads return the dimension's
 *  component, @c code reads its raw bits with the first dimension lowest, writes leave neighbours
 *  alone, and views from a @c std::span count dimensions. */
template <typename packed_type_>
error_stats_t test_packed_dimension_access() {
    error_stats_t stats(comparison_family_t::exact_k);
    constexpr std::size_t per_value = nk::dimensions_per_value<packed_type_>();
    constexpr unsigned bits = nk::bits_per_dimension<packed_type_>();
    using copy_t = nk::dimension_copy<packed_type_>;
    static_assert(std::is_same_v<copy_t, std::conditional_t<bits == 1, bool, typename packed_type_::component_t>>,
                  "element reads of packed types return their components, and a bit reads as bool");

    auto v = make_vector<packed_type_>(64);
    stats.expect_true(v.size() == 64 && v.size_values() == 64 / per_value, "size counts dimensions, values values");
    stats.expect_true(nk::vector<packed_type_>::zeros(per_value + 1).status == nk::status_t::unexpected_dimensions_k,
                      "allocated part of a value");
    stats.expect_true(v.resize(63) == nk::status_t::unexpected_dimensions_k && v.size() == 64,
                      "resized to part of a value");

    constexpr unsigned pattern = 0xA5, mask = (1u << bits) - 1;
    *v.raw_values_data() = pattern;
    for (std::size_t dimension = 0; dimension != per_value; ++dimension)
        stats.expect_true(v[dimension].code() == ((pattern >> (dimension * bits)) & mask),
                          "code reads a dimension's bits, the first dimension lowest");

    if constexpr (std::is_assignable_v<nk::dimension_proxy<packed_type_> &, copy_t>) {
        nk::vector_view<packed_type_> const read = v.view();
        copy_t const first = read[0];
        v[per_value] = first;
        stats.expect_true(read[per_value] == first && v[per_value + 1].code() == 0,
                          "a write sets its dimension and leaves the next one alone");
    }

    nk::vector_view<packed_type_> const view = std::span<packed_type_ const>(v);
    nk::tensor_view<packed_type_, 1> const tensor = std::span<packed_type_ const>(v);
    auto const [values, values_status] = tensor.values();
    stats.expect_true(
        view.size() == 64 && tensor.extent(0) == 64 && nk::succeeded(values_status) && values.size() == v.size_values(),
        "views from a std::span count dimensions and give their values back");
    return stats;
}

error_stats_t test_packed_tensor_indexing() {
    error_stats_t stats(comparison_family_t::exact_k);
    auto [t4, t4_status] = nk::tensor<nk::u4x2_t>::zeros({2, 4});
    stats.expect_true(nk::succeeded(t4_status), "packed u4 tensor allocation failed");

    for (int i = 0; i < 8; ++i) t4[i] = i + 1;

    stats.expect_true(int(t4[0]) == 1, "packed flat lookup failed");
    stats.expect_true(int(t4[-1]) == 8, "packed negative flat lookup failed");
    stats.expect_true((int(t4[0, 3]) == 4), "packed exact lookup failed");
    stats.expect_true((int(t4[1, -1]) == 8), "packed negative exact lookup failed");

    auto second_row = t4[1, nk::slice];
    stats.expect_true(second_row.rank() == 1 && second_row.extent(0) == 4, "packed row slice rank mismatch");
    stats.expect_true(int(second_row[0]) == 5 && int(second_row[-1]) == 8, "packed row slice values mismatch");
    second_row[1] = 14;
    stats.expect_true((int(t4[1, 1]) == 14), "packed row slice write-through failed");

    auto [t1, t1_status] = nk::tensor<nk::u1x8_t>::zeros({2, 8});
    stats.expect_true(nk::succeeded(t1_status), "packed u1 tensor allocation failed");
    t1[0] = true;
    t1[7] = true;
    t1[11] = true;
    t1[-1] = true;

    stats.expect_true(bool(t1[0]), "packed bit flat lookup failed");
    stats.expect_true((bool(t1[0, 7])), "packed bit exact lookup failed");
    stats.expect_true((bool(t1[1, 3])), "packed bit second-row lookup failed");
    stats.expect_true(bool(t1[-1]), "packed bit negative flat lookup failed");

    auto bits = t1[1, nk::slice];
    stats.expect_true(bits.rank() == 1 && bits.extent(0) == 8, "packed bit slice rank mismatch");
    bits[4] = true;
    stats.expect_true((bool(t1[1, 4])), "packed bit slice write-through failed");
    return stats;
}

error_stats_t test_packed_tensor_fail_closed_views() {
    error_stats_t stats(comparison_family_t::exact_k);
    auto [packed, packed_status] = nk::tensor<nk::i4x2_t>::zeros({2, 4});
    stats.expect_true(nk::succeeded(packed_status), "packed tensor allocation failed");
    stats.expect_true(packed.view().transpose().empty(), "packed transpose should fail closed");
    stats.expect_true((!packed[1, nk::slice].empty()), "packed row slice should remain supported");
    stats.expect_true((packed[1, 2, nk::slice].empty()), "packed scalar trailing slice should fail closed");
    return stats;
}

/** Packed values and their dimension proxies print through @c std::format. */
error_stats_t test_std_format_packed() {
    error_stats_t stats(comparison_family_t::exact_k);
    // Packed type formatters
    { [[maybe_unused]] auto s = std::format("{}", nk::i4x2_t {}); }
    { [[maybe_unused]] auto s = std::format("{:x}", nk::u4x2_t {}); }
    { [[maybe_unused]] auto s = std::format("{}", nk::u1x8_t {}); }

    // Sub-byte ref formatters
    nk_i4x2_t packed_i = 0x53;
    nk::dimension_proxy<nk::i4x2_t> iref(&packed_i, 0);
    stats.expect_true(std::format("{}", iref) == "3", "i4 dimension_proxy default format");
    stats.expect_true(std::format("{:x}", iref) == "3", "i4 dimension_proxy hex format");
    stats.expect_true(std::format("{:b}", iref) == "0011", "i4 dimension_proxy binary format");
    stats.expect_true(std::format("{:#}", iref) == "3 [0x3]", "i4 dimension_proxy annotated format");

    nk_u4x2_t packed_u = 0xA7;
    nk::dimension_proxy<nk::u4x2_t> uref(&packed_u, 1);
    stats.expect_true(std::format("{}", uref) == "10", "u4 dimension_proxy default format");
    stats.expect_true(std::format("{:x}", uref) == "a", "u4 dimension_proxy hex format");
    stats.expect_true(std::format("{:b}", uref) == "1010", "u4 dimension_proxy binary format");

    nk_u1x8_t packed_b = 0xA0;
    nk::dimension_proxy<nk::u1x8_t> bref(&packed_b, 7);
    stats.expect_true(std::format("{}", bref) == "1", "u1 dimension_proxy format");
    return stats;
}

/** Vector owners, views and spans, and the packed dimensions they address. */
void run_vector_cases() {
    auto const serial = nk_cap_serial_k;

    run_kernel_case("test_vector_basics<float>", test_vector_basics<float>, serial);
    run_kernel_case("test_vector_basics<double>", test_vector_basics<double>, serial);
    run_kernel_case("test_vector_basics<nk::f16_t>", test_vector_basics<nk::f16_t>, serial);
    run_kernel_case("test_vector_basics<nk::bf16_t>", test_vector_basics<nk::bf16_t>, serial);
    run_kernel_case("test_vector_basics<nk::i8_t>", test_vector_basics<nk::i8_t>, serial);
    run_kernel_case("test_vector_basics<nk::f32c_t>", test_vector_basics<nk::f32c_t>, serial);
    run_kernel_case("test_vector_basics<std::complex<double>>", test_vector_basics<std::complex<double>>, serial);
    run_kernel_case("test_vector_basics<nk::i4x2_t>", test_vector_basics<nk::i4x2_t>, serial);
    run_kernel_case("test_vector_basics<nk::u1x8_t>", test_vector_basics<nk::u1x8_t>, serial);

    run_kernel_case("test_vector_indexing", test_vector_indexing, serial);
    run_kernel_case("test_move_semantics", test_move_semantics, serial);
    run_kernel_case("test_swap", test_swap, serial);
    run_kernel_case("test_view_span_rev", test_view_span_rev, serial);
    run_kernel_case("test_range_slicing", test_range_slicing, serial);
    run_kernel_case("test_custom_allocator", test_custom_allocator, serial);
    run_kernel_case("test_device_allocators", test_device_allocators, serial);
    run_kernel_case("test_policy_allocators", test_policy_allocators, serial);

    run_kernel_case("test_packed_dimension_access<nk::i4x2_t>", test_packed_dimension_access<nk::i4x2_t>, serial);
    run_kernel_case("test_packed_dimension_access<nk::u4x2_t>", test_packed_dimension_access<nk::u4x2_t>, serial);
    run_kernel_case("test_packed_dimension_access<nk::u1x8_t>", test_packed_dimension_access<nk::u1x8_t>, serial);
    run_kernel_case("test_packed_dimension_access<nk::e2m1x2_t>", test_packed_dimension_access<nk::e2m1x2_t>, serial);
    run_kernel_case("test_std_format_packed", test_std_format_packed, serial);
}

error_stats_t test_tensor_operator_indexing() {
    error_stats_t stats(comparison_family_t::exact_k);
    auto [t, t_status] = nk::tensor<float>::zeros({2, 3});
    stats.expect_true(nk::succeeded(t_status), "tensor allocation failed");

    for (int i = 0; i < 6; ++i) t[i] = static_cast<float>(i + 1);

    stats.expect_true(t[0] == 1.0f, "flat tensor lookup failed");
    stats.expect_true(t[-1] == 6.0f, "negative flat tensor lookup failed");
    stats.expect_true((t[0, 0] == 1.0f), "exact tensor lookup failed");
    stats.expect_true((t[1, -1] == 6.0f), "negative exact tensor lookup failed");

    auto whole = t[nk::slice];
    stats.expect_true(whole.rank() == 2, "slice identity rank mismatch");
    stats.expect_true(whole.extent(0) == 2 && whole.extent(1) == 3, "slice identity extents mismatch");

    auto row1 = t[1, nk::slice];
    stats.expect_true(row1.rank() == 1, "row slice rank mismatch");
    stats.expect_true(row1.extent(0) == 3, "row slice extent mismatch");
    stats.expect_true(row1[0] == 4.0f && row1[-1] == 6.0f, "row slice values mismatch");
    row1[1] = 42.0f;
    stats.expect_true((t[1, 1] == 42.0f), "row slice write-through failed");

    auto cell = t[1, 1, nk::slice];
    stats.expect_true(cell.rank() == 0, "scalar slice rank mismatch");
    stats.expect_true(cell.scalar() == 42.0f, "scalar slice value mismatch");
    cell.scalar_ref() = 24.0f;
    stats.expect_true((t[1, 1] == 24.0f), "scalar slice write-through failed");

    auto const &ct = t;
    auto const last_row = ct[-1, nk::slice];
    stats.expect_true(last_row.rank() == 1, "const row slice rank mismatch");
    stats.expect_true(last_row[0] == 4.0f, "const row slice mismatch");

    auto [cube, cube_status] = nk::tensor<float>::zeros({2, 3, 4});
    stats.expect_true(nk::succeeded(cube_status), "cube allocation failed");
    for (int i = 0; i < 24; ++i) cube[i] = static_cast<float>(i);

    auto plane = cube[1, nk::slice];
    stats.expect_true(plane.rank() == 2 && plane.extent(0) == 3 && plane.extent(1) == 4, "plane slice mismatch");
    auto line = cube[1, 2, nk::slice];
    stats.expect_true(line.rank() == 1 && line.extent(0) == 4, "line slice mismatch");
    stats.expect_true((line[3] == cube[1, 2, 3]), "line slice element mismatch");
    auto point = cube[1, 2, 3, nk::slice];
    stats.expect_true((point.rank() == 0 && point.scalar() == cube[1, 2, 3]), "point slice mismatch");
    nk::tensor_span<float, 2> const matrix = plane.with_max_rank<2>();
    nk::tensor_span<float, 1> const matrix_row = matrix[1, nk::slice];
    stats.expect_true((matrix_row.extent(0) == 4 && matrix_row[0] == cube[1, 1, 0]),
                      "an indexed slice of a matrix must bind to a rank-1 span");

    // all_t slicing: extract a column
    auto second_column = t[nk::all, 1, nk::slice];
    stats.expect_true(second_column.rank() == 1, "all_t column rank mismatch");
    stats.expect_true(second_column.numel() == 2, "all_t column numel mismatch");

    // range slicing: extract a sub-range of rows
    auto first_two_planes = cube[nk::range(0, 2), nk::slice];
    stats.expect_true(first_two_planes.rank() == 3, "range slice rank mismatch");
    stats.expect_true(first_two_planes.extent(0) == 2, "range slice extent mismatch");
    auto no_planes = cube[nk::range(1, 1), nk::slice];
    stats.expect_true(no_planes.rank() == 3 && no_planes.extent(0) == 0 && no_planes.numel() == 0,
                      "empty range slice should keep its rank and hold nothing");
    auto no_planes_narrowed = cube[nk::range(1, 1), nk::all, nk::slice];
    stats.expect_true(no_planes_narrowed.rank() == 3 && no_planes_narrowed.numel() == 0,
                      "empty range+all slice should keep its rank and hold nothing");

    // combined: range + all_t + slice on a 3D tensor
    auto sub = cube[nk::range(0, 2), nk::all, nk::slice];
    stats.expect_true(sub.rank() == 3 && sub.extent(0) == 2 && sub.extent(1) == 3, "range+all slice mismatch");

    // row() access
    auto row0 = t.row(0);
    stats.expect_true(row0.rank() == 1 && row0.extent(0) == 3, "row() rank/extent mismatch");
    auto row0_via_slice = t[0, nk::slice];
    stats.expect_true(row0[0] == row0_via_slice[0], "row() should match t[0, slice]");
    return stats;
}

/** Native, foreign and packed elements iterate exactly as their lookup reads them. */
template <typename value_type_>
error_stats_t test_tensor_iteration() {
    error_stats_t stats(comparison_family_t::exact_k);
    constexpr std::size_t dims_per_value = nk::dimensions_per_value<value_type_>();
    auto values = make_vector<value_type_>(3 * 2 * 8 * dims_per_value);
    split_mix_generator_t generator(case_stream_key());
    fill_random_bits(generator, values);
    // The leading half of every row, so each row's walk ends a stride short of the next row.
    nk::tensor_view<value_type_> const cube(values.values_data(), {3, 2, 8 * dims_per_value});
    nk::tensor_view<value_type_> const half =
        cube[nk::all, nk::all, nk::range(std::size_t {0}, 4 * dims_per_value), nk::slice];
    std::size_t matched = 0;
    for (auto it = half.begin(); it != half.end(); ++it) {
        auto const [position, value] = *it;
        auto const looked_up = half[position[0], position[1], position[2]];
        static_assert(std::is_same_v<decltype(value), decltype(looked_up)>,
                      "the memcmp below compares both byte for byte, so iteration must yield the lookup's type");
        matched += std::memcmp(&value, &looked_up, sizeof(value)) == 0;
    }
    stats.expect_true(matched == half.numel(), "tensor iteration differs from its lookup");
    return stats;
}

error_stats_t test_rank1_negative_stride_reductions() {
    error_stats_t stats(comparison_family_t::bounded_k);
    using value_t = nk::f32_t;
    using minmax_t = typename value_t::reduce_minmax_value_t;

    value_t data[] = {1.0f, 2.0f, 3.0f, 4.0f};
    nk::shape_storage_<8> shape {};
    shape.rank = 1;
    shape.extents[0] = 4;
    shape.strides[0] = -static_cast<std::ptrdiff_t>(sizeof(value_t));
    nk::tensor_view<value_t> reversed(reinterpret_cast<nk::byte_t const *>(data + 3), shape);

    auto [m, moments_status] = nk::moments(reversed);
    auto [mm, minmax_status] = nk::minmax(reversed);
    stats.expect_status(moments_status);
    stats.expect_status(minmax_status);
    stats.accumulate_bounded(m.sum, 10.0, 0.0);
    stats.accumulate_bounded(m.sumsq, 30.0, 0.0);
    stats.expect_true(mm.min_value == minmax_t(1.0f), "negative-stride min mismatch");
    stats.expect_true(mm.max_value == minmax_t(4.0f), "negative-stride max mismatch");
    return stats;
}

error_stats_t test_rank1_axis_reductions() {
    error_stats_t stats(comparison_family_t::exact_k);
    auto [v, v_status] = nk::tensor<nk::i8_t>::zeros({4});
    stats.expect_true(nk::succeeded(v_status), "rank-1 tensor allocation failed");
    auto values = v.as_vector();
    values[0u] = 4;
    values[1u] = -2;
    values[2u] = 7;
    values[3u] = -5;

    using value_t = nk::i8_t;
    value_t::reduce_moments_sum_t sum {};
    value_t::reduce_moments_sumsq_t squares {};
    value_t::reduce_minmax_value_t minimum {}, maximum {};
    std::size_t first_min = 0, first_max = 0;
    auto scalar = []<typename type_>(type_ &value) {
        return nk::tensor_span<type_>(&value, std::array<std::size_t, 0> {});
    };
    stats.expect_status(nk::moments(v.view(), 0, scalar(sum), scalar(squares)));
    stats.expect_status(nk::minmax(v.view(), 0, scalar(minimum), scalar(maximum)));
    stats.expect_status(nk::argmin(v.view(), 0, scalar(first_min)));
    stats.expect_status(nk::argmax(v.view(), 0, scalar(first_max)));
    stats.expect_true(sum == decltype(sum)(4) && squares == decltype(squares)(94), "rank-1 moments");
    stats.expect_true(minimum == decltype(minimum)(-5) && maximum == decltype(maximum)(7), "rank-1 extremes");
    stats.expect_true(first_min == 3 && first_max == 2, "rank-1 positions");
    return stats;
}

/**
 *  @brief Explicit template instantiation test for all tensor-level operations.
 *
 *  Forces the compiler to fully instantiate every type × operation combination, catching signature
 *  mismatches, missing type traits, and implicit conversion errors that syntax-only checks miss.
 */
template <typename value_type_>
error_stats_t test_tensor_ops() {
    error_stats_t stats(comparison_family_t::exact_k);
    using tensor_t = nk::tensor<value_type_>;

    // Create small test tensors
    auto [a, a_status] = tensor_t::zeros({4, 8});
    auto [b, b_status] = tensor_t::zeros({4, 8});
    stats.expect_true(nk::succeeded(a_status) && nk::succeeded(b_status), "tensor allocation");

    auto av = a.view();
    auto bv = b.view();

    stats.expect_status(nk::sum(av).status);
    stats.expect_status(nk::moments(av).status);
    stats.expect_status((nk::min)(av).status);
    stats.expect_status((nk::max)(av).status);
    stats.expect_status(nk::argmin(av).status);
    stats.expect_status(nk::argmax(av).status);
    stats.expect_status(nk::minmax(av).status);

    using sum_t = typename value_type_::reduce_moments_sum_t;
    using square_t = typename value_type_::reduce_moments_sumsq_t;
    using extreme_t = typename value_type_::reduce_minmax_value_t;
    sum_t sums[8] {};
    square_t squares[4] {};
    extreme_t mins[8] {}, maxs[8] {};
    std::size_t indices[8] {};
    stats.expect_status(nk::sum(av, 0, nk::tensor_span<sum_t>(sums, 8u)));
    stats.expect_status(
        nk::moments(av, 1, nk::matrix_span<sum_t>(sums, 4u, 1u), nk::matrix_span<square_t>(squares, 4u, 1u)));
    stats.expect_status(nk::minmax(av, 0, nk::tensor_span<extreme_t>(mins, 8u), nk::tensor_span<extreme_t>(maxs, 8u)));
    stats.expect_status((nk::min)(av, 0, nk::tensor_span<extreme_t>(mins, 8u)));
    stats.expect_status((nk::max)(av, 1, nk::matrix_span<extreme_t>(maxs, 4u, 1u)));
    stats.expect_status(nk::argmin(av, 0, nk::tensor_span<std::size_t>(indices, 8u)));
    stats.expect_status(nk::argmax(av, 1, nk::matrix_span<std::size_t>(indices, 4u, 1u)));
    stats.expect_true(nk::sum(av, 1, nk::tensor_span<sum_t>(sums, 8u)) == nk::status_t::unexpected_dimensions_k,
                      "sum accepted the unreduced axis length");

    using scale_t = typename value_type_::scale_t;
    scale_t scalar {1};
    auto [out, out_status] = tensor_t::zeros({4, 8});
    stats.expect_true(nk::succeeded(out_status), "output allocation");
    stats.expect_status(nk::add(av, bv, out.span()));
    stats.expect_status(nk::sub(av, bv, out.span()));
    stats.expect_status(nk::mul(av, bv, out.span()));
    stats.expect_status(nk::add(av, scalar, out.span()));
    stats.expect_status(nk::sub(av, scalar, out.span()));
    stats.expect_status(nk::mul(av, scalar, out.span()));

    // Affine
    scale_t alpha {1}, beta {0};
    stats.expect_status(nk::scale(av, alpha, beta, out.span()));
    stats.expect_status(nk::blend(av, bv, alpha, beta, out.span()));
    stats.expect_status(nk::fma(av, bv, av, alpha, beta, out.span()));

    // from 1D
    {
        auto [from1d, from1d_status] = tensor_t::from({value_type_ {}, value_type_ {}, value_type_ {}});
        stats.expect_true(nk::succeeded(from1d_status), "from 1D failed");
        stats.expect_true(from1d.rank() == 1 && from1d.numel() == 3, "from 1D shape mismatch");
    }

    // from 2D
    {
        auto [from2d,
              from2d_status] = tensor_t::from({{value_type_ {}, value_type_ {}}, {value_type_ {}, value_type_ {}}});
        stats.expect_true(nk::succeeded(from2d_status), "from 2D failed");
        stats.expect_true(from2d.rank() == 2 && from2d.extent(0) == 2 && from2d.extent(1) == 2,
                          "from 2D shape mismatch");
    }

    // row() access
    {
        auto row0 = a.row(0);
        stats.expect_true(row0.rank() == 1 && row0.extent(0) == 8, "row() shape mismatch");
    }

    // Convenience view constructor (ptr, rows, columns)
    {
        nk::tensor_view<value_type_> view_from_ptr(a.data(), 4, 8);
        stats.expect_true(view_from_ptr.rank() == 2 && view_from_ptr.extent(0) == 4, "convenience view ctor mismatch");
    }
    return stats;
}

template <typename value_type_>
error_stats_t test_tensor_symmetric() {
    error_stats_t stats(comparison_family_t::exact_k);
    using tensor_t = nk::tensor<value_type_>;
    auto [a, a_status] = tensor_t::zeros({4, 8});
    stats.expect_true(nk::succeeded(a_status), "tensor allocation");
    auto am = a.as_matrix();

    using dot_t = typename value_type_::dot_output_t;
    using angular_t = typename value_type_::angular_output_t;
    using euclidean_t = typename value_type_::euclidean_output_t;
    dot_t products[16] {};
    angular_t angles[16] {};
    euclidean_t distances[16] {};
    stats.expect_status(nk::dots_symmetric(am, nk::matrix_span<dot_t>(products, 4, 4), 0, 4, {}));
    stats.expect_status(nk::angulars_symmetric(am, nk::matrix_span<angular_t>(angles, 4, 4), 0, 4, {}));
    stats.expect_status(nk::euclideans_symmetric(am, nk::matrix_span<euclidean_t>(distances, 4, 4), 0, 4, {}));
    return stats;
}

template <typename value_type_>
error_stats_t test_tensor_packed() {
    error_stats_t stats(comparison_family_t::exact_k);
    using tensor_t = nk::tensor<value_type_>;
    auto [a, a_status] = tensor_t::zeros({4, 8});
    auto [b, b_status] = tensor_t::zeros({6, 8});
    stats.expect_true(nk::succeeded(a_status) && nk::succeeded(b_status), "tensor allocation");

    nk::dots_packed_matrix<value_type_> packed;
    auto const packed_status = packed.assign(b);
    auto am = a.as_matrix();
    auto [result, result_status] = nk::matrix<typename value_type_::dot_output_t>::zeros({4, 6});
    stats.expect_true(nk::succeeded(packed_status) && !packed.empty(), "packed matrix empty");
    stats.expect_true(nk::succeeded(result_status) && !result.empty(), "packed result empty");
    if (stats.failed_expectations) return stats;
    auto const [shape, shape_status] = nk::dots_packed_shape(packed);
    stats.expect_status(shape_status);
    stats.expect_true(shape.columns == b.extent(0) && shape.depth == b.extent(1), "wrong packed dimensions");
    stats.expect_true(
        nk::dots_packed(am, packed, result.span(), {}, nk::cpu_stream_t::from_raw(nk_cap_serial_k, nullptr)) ==
            nk::status_t::missing_kernel_k,
        "a pack was read under other capabilities than it was laid out for");
    stats.expect_status(nk::dots_packed(am, packed, result.span(), {}));
    auto [narrow, narrow_status] = nk::matrix<typename value_type_::dot_output_t>::zeros({4, 5});
    stats.expect_status(narrow_status);
    if (nk::failed(narrow_status)) return stats;
    stats.expect_true(nk::dots_packed(am, packed, narrow.span(), {}) == nk::status_t::unexpected_dimensions_k,
                      "wrong output width accepted");
    return stats;
}

template <typename value_type_>
error_stats_t test_tensor_maxsim() {
    error_stats_t stats(comparison_family_t::exact_k);
    using tensor_t = nk::tensor<value_type_>;
    auto [q, q_status] = tensor_t::zeros({3, 16});
    auto [d, d_status] = tensor_t::zeros({5, 16});
    stats.expect_true(nk::succeeded(q_status) && nk::succeeded(d_status), "tensor allocation");

    nk::maxsim_packed_matrix<value_type_> pq, pd;
    if (!stats.expect_status(pq.assign(q)) || !stats.expect_status(pd.assign(d))) return stats;
    stats.expect_status(nk::maxsim_packed(pq, pd).status);
    stats.expect_true(nk::maxsim_packed(pq, pd, nk::cpu_stream_t::from_raw(nk_cap_serial_k, nullptr)).status ==
                          nk::status_t::missing_kernel_k,
                      "a pack was read under other capabilities than it was laid out for");
    return stats;
}

error_stats_t test_view_overloads() {
    error_stats_t stats(comparison_family_t::bounded_k);
    nk::f32_t a_data[8] {}, c_data[64] {};
    std::array<nk::f32_t, 8> b_array {};
    std::vector<nk::f32_t> b_vector(8);
    std::vector<float> b_raw(8);
    auto a_view = nk::vector_view<nk::f32_t>(a_data, 8u);
    auto c_view = nk::matrix_view<nk::f32_t>(c_data, 8u, 8u);

    // Inputs are all zero, so the metrics that are defined there must come back zero.
    auto [dot, dot_status] = nk::dot(a_data, b_array);
    stats.expect_status(dot_status);
    stats.accumulate_bounded(dot, 0.0, 0.0);
    auto [euclidean, euclidean_status] = nk::euclidean(a_view, b_vector);
    stats.expect_status(euclidean_status);
    stats.accumulate_bounded(euclidean, 0.0, 0.0);
    auto [sqeuclidean, sqeuclidean_status] = nk::sqeuclidean(std::span<nk::f32_t const>(b_vector), a_view);
    stats.expect_status(sqeuclidean_status);
    stats.accumulate_bounded(sqeuclidean, 0.0, 0.0);
    auto [raw_dot, raw_dot_status] = nk::dot(a_view, b_raw);
    stats.expect_status(raw_dot_status);
    stats.accumulate_bounded(raw_dot, 0.0, 0.0);
    double raw_matrix[2][4] {{1, 2, 3, 4}, {1, 1, 1, 1}};
    nk::tensor_view<double, 2> const raw_tensor {&raw_matrix[0][0], 2u, 4u};
    auto [raw_row_dot, raw_row_dot_status] = nk::dot<nk::f64_t>(raw_tensor[0, nk::slice].as_vector(),
                                                                raw_tensor[1, nk::slice].as_vector());
    stats.expect_status(raw_row_dot_status);
    stats.accumulate_bounded(raw_row_dot, 10.0, 0.0);
    float raw_rows[16] {};
    double raw_products[16] {};
    stats.expect_status(nk::dots_symmetric<nk::f32_t>(nk::matrix_view<float>(raw_rows, 4u, 4u),
                                                      nk::matrix_span<double>(raw_products, 4u, 4u), 0, 4, {}));
    stats.expect_status(nk::angular(a_view, b_array).status);
    stats.expect_status(nk::bilinear(a_view, b_array, c_view).status);
    stats.expect_status(nk::mahalanobis(a_view, b_vector, c_view).status);

    auto short_view = nk::vector_view<nk::f32_t>(a_data, 7u);
    stats.expect_true(nk::dot(a_view, short_view).status == nk::status_t::unexpected_dimensions_k,
                      "dot of mismatched lengths");
    nk::tensor_view<nk::f32_t, 3> const flat {c_data, {64}}, rectangular {c_data, {4, 16}}, cube {c_data, {8, 8, 1}};
    nk::f32_t padded_data[8 * 9] {};
    auto const padded = strided_matrix(padded_data, 8, 8, 9);
    for (auto const &metric : {flat, rectangular, cube}) {
        stats.expect_true(nk::bilinear(a_view, b_array, metric).status == nk::status_t::unexpected_dimensions_k,
                          "bilinear accepted a metric with the wrong shape");
    }
    stats.expect_true(nk::mahalanobis(a_view, b_array, padded).status == nk::status_t::unexpected_dimensions_k,
                      "Mahalanobis accepted a padded metric");
    auto strided_view = nk::vector_view<nk::f32_t>(reinterpret_cast<nk::byte_t const *>(a_data), 4u,
                                                   2 * sizeof(nk::f32_t));
    stats.expect_true(nk::dot(strided_view, strided_view).status == nk::status_t::unexpected_dimensions_k,
                      "dot of strided views");
    auto const row = nk::matrix_view<nk::f32_t>(a_data, 1, 4);
    auto const destination = nk::matrix_span<nk::f32_t>(c_data, 1, 4);
    stats.expect_true(nk::rmsnorm(row, strided_view, destination, 1, 1e-5f) == nk::status_t::unexpected_dimensions_k,
                      "RMSNorm accepted strided gains");
    stats.expect_true(
        nk::attention_rope(row, strided_view, strided_view, destination, 1, 4) == nk::status_t::unexpected_dimensions_k,
        "RoPE accepted strided tables");
    stats.expect_true(strided_view.values().status == nk::status_t::unexpected_dimensions_k,
                      "values of a strided view");
    auto const [a_values, a_values_status] = a_view.values();
    stats.expect_true(nk::succeeded(a_values_status) && a_values.size() == 8, "values of a contiguous view");
    nk::tensor_span<nk::f32_t, 1> const a_tensor = std::span<nk::f32_t>(a_data);
    nk::tensor_view<nk::f32_t, 1> const a_tensor_view = std::span<nk::f32_t const>(a_data);
    auto const [tensor_values, tensor_values_status] = a_tensor.values();
    auto const [tensor_view_values, tensor_view_values_status] = a_tensor_view.values();
    stats.expect_true(a_tensor.extent(0) == 8 && nk::succeeded(tensor_values_status) &&
                          tensor_values.data() == a_data && nk::succeeded(tensor_view_values_status) &&
                          tensor_view_values.size() == 8,
                      "a tensor from a span gives the same values back");

    // Sub-byte runs must fill whole storage values: 5 nibbles or 13 bits end mid-byte.
    nk::i4x2_t nibbles[4] {};
    nk::u1x8_t bits[2] {};
    auto odd_nibbles = nk::vector_view<nk::i4x2_t>(nibbles, 5u);
    auto odd_bits = nk::vector_view<nk::u1x8_t>(bits, 13u);
    stats.expect_true(odd_nibbles.values().status == nk::status_t::unexpected_dimensions_k, "values of 5 nibbles");
    stats.expect_true(nk::dot(odd_nibbles, odd_nibbles).status == nk::status_t::unexpected_dimensions_k,
                      "dot of 5 nibbles");
    stats.expect_true(nk::hamming(odd_bits, odd_bits).status == nk::status_t::unexpected_dimensions_k,
                      "hamming of 13 bits");
    auto even_nibbles = nk::vector_view<nk::i4x2_t>(nibbles, 6u);
    auto [nibbles_dot, nibbles_status] = nk::dot(even_nibbles, even_nibbles);
    stats.expect_true(nk::succeeded(nibbles_status) && nibbles_dot == nk::i32_t(0), "dot of 6 nibbles");

    std::vector<nk::f32_t> output(8);
    stats.expect_status(nk::scale(a_view, 2.0f, 1.0f, output));
    stats.accumulate_bounded(output[7], 1.0, 0.0);
    stats.expect_status(nk::add(output, b_array, nk::vector_span<nk::f32_t>(a_data, 8u)));
    stats.accumulate_bounded(a_data[0], 1.0, 0.0);
    stats.expect_status(nk::sin(b_array, output));
    stats.accumulate_bounded(output[0], 0.0, 0.0);
    stats.expect_true(nk::add(a_view, short_view, output) == nk::status_t::unexpected_dimensions_k,
                      "add of mismatched lengths");

    auto [moments, moments_status] = nk::moments(a_data);
    stats.expect_status(moments_status);
    stats.accumulate_bounded(moments.sum, 8.0, 0.0);
    auto [extremes, extremes_status] = nk::minmax(b_vector);
    stats.expect_true(nk::succeeded(extremes_status) && extremes.min_index == 0, "minmax of zeros");
    return stats;
}

/** Stateful allocator counting its allocations through a shared counter, which proves the
 *  factories use the instance they were given. */
template <typename value_type_>
struct counting_allocator {
    using value_type = value_type_;
    std::size_t *allocations = nullptr;

    counting_allocator() noexcept = default;
    explicit counting_allocator(std::size_t *counter) noexcept : allocations(counter) {}
    template <typename other_type_>
    counting_allocator(counting_allocator<other_type_> const &other) noexcept : allocations(other.allocations) {}

    value_type_ *allocate(std::size_t n) noexcept {
        if (allocations) ++*allocations;
        return nk::heap_allocator<value_type_>().allocate(n);
    }
    void deallocate(value_type_ *p, std::size_t n) noexcept { nk::heap_allocator<value_type_>().deallocate(p, n); }

    template <typename other_type_>
    bool operator==(counting_allocator<other_type_> const &other) const noexcept {
        return allocations == other.allocations;
    }
};

error_stats_t test_custom_allocator_factories() {
    error_stats_t stats(comparison_family_t::exact_k);
    using value_t = nk::f32_t;
    using sum_t = value_t::reduce_moments_sum_t;
    std::size_t allocations = 0;
    counting_allocator<value_t> counting(&allocations);
    auto [a, a_status] = nk::tensor<value_t>::zeros({4, 8});
    auto [out, out_status] = nk::tensor<value_t, counting_allocator<value_t>>::zeros({4, 8}, counting);
    auto [sums, sum_status] = nk::tensor<sum_t, counting_allocator<sum_t>>::zeros({8}, counting);
    if (!stats.expect_status(a_status) || !stats.expect_status(out_status) || !stats.expect_status(sum_status))
        return stats;
    auto av = a.view();
    stats.expect_status(nk::scale(av, 1.0, 0.0, out.span()));
    stats.expect_status(nk::sin(av, out.span()));
    stats.expect_status(nk::copy(av, out.span()));
    stats.expect_status(nk::sum(av, 0, sums.span()));
    stats.expect_true(allocations == 2, "reusing a destination allocated storage");

    auto const [bytes, size_status] = nk::dots_pack_size<nk::f32_t>(4, 8);
    nk::dots_packed_matrix<nk::f32_t, counting_allocator<nk::byte_t>> packed(counting);
    if (!stats.expect_status(size_status) || !stats.expect_status(packed.reserve(bytes))) return stats;
    auto const *storage = packed.data();
    stats.expect_status(packed.assign(av.as_matrix()));
    stats.expect_status(packed.assign(nk::matrix_view<nk::f32_t>(a.data(), 1, 8)));
    stats.expect_true(allocations == 3 && packed.data() == storage && packed.capacity_bytes() >= bytes,
                      "repacking moved the reserved buffer");
    auto const [shape, shape_status] = nk::dots_packed_shape(packed);
    stats.expect_status(shape_status);
    stats.expect_true(shape.columns == 1 && shape.depth == 8, "repacking kept the old shape");

    using mx_t = nk::mxfp8e4m3_t;
    using mx_tensor_t =
        nk::block_scaled_tensor<mx_t, counting_allocator<mx_t::element_t>, counting_allocator<mx_t::scale_t>>;
    auto mx = mx_tensor_t::uninitialized({4, 64}, counting_allocator<mx_t::element_t>(counting),
                                         counting_allocator<mx_t::scale_t>(counting));
    stats.expect_true(mx && allocations == 5, "block_scaled_tensor ignored the allocator instances");
    return stats;
}

template <typename from_type_, typename to_type_>
error_stats_t test_tensor_cast() {
    error_stats_t stats(comparison_family_t::exact_k);
    auto src = make_vector<from_type_>(64);
    auto dst = make_vector<to_type_>(64);
    split_mix_generator_t generator(case_stream_key());
    fill_random(generator, src);

    auto src_view = nk::vector_view<from_type_>(src.values_data(), static_cast<std::size_t>(src.size()));
    auto dst_span = nk::vector_span<to_type_>(dst.values_data(), static_cast<std::size_t>(dst.size()));

    // Vector owners and borrowed views must agree element for element.
    auto dst_via_views = make_vector<to_type_>(64);
    auto dst_via_views_span = nk::vector_span<to_type_>(dst_via_views.values_data(),
                                                        static_cast<std::size_t>(dst_via_views.size()));
    stats.expect_status(nk::cast(src, dst_span));
    stats.expect_status(nk::cast<from_type_, to_type_>(src_view, dst_via_views_span));
    for (std::size_t i = 0; i < dst.size(); ++i) stats.accumulate(dst[i], dst_via_views[i]);
    return stats;
}

/** Typed-pointer ctors — count, initializer_list, @c std::array — with an out-of-range guard. */
error_stats_t test_typed_pointer_ctors() {
    error_stats_t stats(comparison_family_t::exact_k);
    alignas(64) float buf[64];
    for (int i = 0; i < 64; ++i) buf[i] = static_cast<float>(i);
    auto *p = reinterpret_cast<nk::f32_t *>(buf);

    nk::tensor_view<nk::f32_t> v1(p, 6); // rank-1 (ptr, count)
    stats.expect_true(v1.rank() == 1 && v1.numel() == 6, "typed-ptr view (count) ctor");
    nk::tensor_span<nk::f32_t> s1(p, 6);
    stats.expect_true(s1.rank() == 1 && s1.numel() == 6, "typed-ptr span (count) ctor");

    nk::tensor_view<nk::f32_t> v2(p, {2, 3}); // (ptr, initializer_list)
    stats.expect_true(v2.rank() == 2 && v2.numel() == 6, "typed-ptr view (list) ctor");

    std::array<std::size_t, 2> ext {3, 4}; // (ptr, std::array)
    nk::tensor_view<nk::f32_t> v3(p, ext);
    stats.expect_true(v3.rank() == 2 && v3.numel() == 12, "typed-ptr view (array) ctor");

    // An out-of-range rank (too many, or empty) fails closed to an empty handle — like reshape() —
    // rather than overflowing the fixed-capacity shape storage.
    nk::tensor_view<nk::f32_t, 2> over(p, {2, 3, 4});
    stats.expect_true(over.empty(), "over-rank list -> empty handle");
    nk::tensor_span<nk::f32_t, 4> empty_list(p, std::initializer_list<std::size_t> {});
    stats.expect_true(empty_list.empty(), "empty extents list -> empty handle");
    return stats;
}

/** Owners, views, spans and their rows hand C kernels their storage as the raw type, in place. */
error_stats_t test_raw_values_data() {
    error_stats_t stats(comparison_family_t::exact_k);
    using raw_t = nk::bf16_t::raw_t;
    auto [owner, status] = nk::tensor<nk::bf16_t>::zeros({2, 3});
    if (!stats.expect_status(status)) return stats;
    nk::tensor_view<nk::bf16_t> const view = owner.view();
    nk::tensor_span<nk::bf16_t> const span = owner.span();
    nk::vector_view<nk::bf16_t> const row = view.row(1).as_vector();
    static_assert(std::is_same_v<decltype(view.raw_values_data()), raw_t const *>,
                  "a view hands kernels a read-only raw pointer, so it binds only to their inputs");
    static_assert(std::is_same_v<decltype(span.raw_values_data()), raw_t *>,
                  "a span hands kernels a writable raw pointer, so it binds to their outputs");
    static_assert(std::is_same_v<decltype(span.row(1).as_vector().raw_values_data()), raw_t *>,
                  "a row of a span stays writable, so row-wise kernels can write into it");
    static_assert(std::is_same_v<decltype(nk::vector_view<float> {}.raw_values_data()), float const *>,
                  "a native type is its own raw type, so its views pass straight to kernels");
    stats.expect_true(static_cast<void const *>(owner.raw_values_data()) == owner.data() &&
                          static_cast<void const *>(view.raw_values_data()) == view.byte_data() &&
                          static_cast<void const *>(span.raw_values_data()) == span.byte_data() &&
                          static_cast<void const *>(row.raw_values_data()) == row.byte_data(),
                      "raw pointers alias the storage they view");
    return stats;
}

/** Typed views and spans cross to their bytes and back with rank and outer strides kept, as
 *  @c std::as_bytes does for spans, and fail closed where the bytes would not lie end to end. */
error_stats_t test_byte_views() {
    error_stats_t stats(comparison_family_t::exact_k);
    alignas(64) float buffer[24];
    for (int i = 0; i < 24; ++i) buffer[i] = static_cast<float>(i);
    auto *const values = reinterpret_cast<nk::f32_t *>(buffer);

    // A matrix's bytes keep its rows and its row pitch, and the last extent counts bytes.
    nk::tensor_span<nk::f32_t, 2> const matrix(values, 4, 6);
    nk::tensor_span<std::byte, 2> const bytes = nk::as_writable_bytes(matrix);
    stats.expect_true(bytes.rank() == 2 && bytes.extent(0) == 4 && bytes.extent(1) == 24, "matrix bytes extents");
    stats.expect_true(bytes.stride_bytes(0) == 24 && bytes.stride_bytes(1) == 1, "matrix bytes strides");
    stats.expect_true(bytes.byte_data() == matrix.byte_data(), "matrix bytes alias the matrix");
    stats.expect_true(nk::as_bytes(matrix).byte_data() == matrix.byte_data(), "read-only bytes of a span");

    constexpr std::size_t matrix_row_bytes = 2 * sizeof(nk::f32_t);
    std::size_t const oversized_rows =
        static_cast<std::size_t>((std::numeric_limits<std::ptrdiff_t>::max)()) / matrix_row_bytes + 1;
    nk::tensor_view<nk::f32_t, 2> const oversized_matrix(
        values, std::array<std::size_t, 2> {oversized_rows, 2},
        std::array<std::ptrdiff_t, 2> {matrix_row_bytes, sizeof(nk::f32_t)});
    auto const oversized_matrix_bytes = nk::as_bytes(oversized_matrix);
    stats.expect_true(oversized_matrix_bytes.extent(1) == matrix_row_bytes &&
                          oversized_matrix_bytes.values().status == nk::status_t::unexpected_dimensions_k,
                      "byte values refuse overflow across the outer axis");

    // The bytes read back as the same values, and as another dtype of the same width.
    nk::tensor_span<nk::f32_t, 2> const again = nk::as_writable_values<nk::f32_t>(bytes);
    stats.expect_true(again.extent(0) == 4 && again.extent(1) == 6 && again.stride_bytes(0) == 24, "values round trip");
    stats.expect_true(again[1, 1] == matrix[1, 1], "values alias the bytes");
    nk::tensor_view<std::uint32_t, 2> const words = nk::as_values<std::uint32_t>(nk::as_bytes(matrix));
    stats.expect_true(words.extent(1) == 6 && words[0, 1] == 0x3F800000u, "bytes read as another dtype");
    nk::tensor_view<nk::f16_t, 2> const halves = nk::as_values<nk::f16_t>(nk::as_bytes(matrix));
    stats.expect_true(halves.extent(1) == 12 && halves.stride_bytes(1) == 2, "a narrower dtype doubles the extent");

    // A strided view keeps its outer pitch; one strided along its last dimension fails closed.
    nk::tensor_view<nk::f32_t, 2> const pitched(values, std::array<std::size_t, 2> {2, 3},
                                                std::array<std::ptrdiff_t, 2> {48, 4});
    stats.expect_true(pitched.extent(0) == 2 && pitched.stride_bytes(0) == 48 && pitched[1, 2] == values[14],
                      "strided constructor");
    stats.expect_true(nk::as_bytes(pitched).stride_bytes(0) == 48, "outer pitch survives");
    nk::tensor_view<nk::f32_t, 2> const columns(values, std::array<std::size_t, 2> {3, 2},
                                                std::array<std::ptrdiff_t, 2> {4, 24});
    stats.expect_true(nk::as_bytes(columns).empty(), "a strided last dimension fails closed");

    // Bytes that end mid-value, or start misaligned, fail closed too.
    std::span<std::byte> const raw = std::as_writable_bytes(std::span<float>(buffer, 24));
    stats.expect_true(nk::as_values<nk::f32_t>(raw.first(10)).empty(), "bytes ending mid-value");
    stats.expect_true(nk::as_values<nk::f32_t>(raw.subspan(2, 8)).empty(), "misaligned bytes");
    nk::tensor_span<nk::f32_t, 1> const flat = nk::as_writable_values<nk::f32_t>(raw);
    stats.expect_true(flat.extent(0) == 24 && flat.data() == values, "a byte std::span reads as a rank-1 span");

    // Packed dtypes count logical dimensions, so their bytes hold half or an eighth as many.
    alignas(64) nk::u8_t packed_bytes[4] = {};
    nk::tensor_view<nk::u4x2_t, 1> const nibbles(reinterpret_cast<nk::u4x2_t const *>(packed_bytes), 8);
    stats.expect_true(nk::as_bytes(nibbles).extent(0) == 4, "packed values count their storage bytes");
    stats.expect_true(nk::as_values<nk::u1x8_t>(nk::as_bytes(nibbles)).extent(0) == 32, "bits per byte");

    // Vectors cross the same way.
    nk::vector_span<nk::f32_t> const row(values, 6u);
    nk::vector_span<std::byte> const row_bytes = nk::as_writable_bytes(row);
    stats.expect_true(row_bytes.size() == 24 && row_bytes.stride_bytes() == 1, "vector bytes");
    stats.expect_true(nk::as_values<nk::f32_t>(row_bytes).size() == 6, "vector values round trip");
    stats.expect_true(nk::as_writable_values<nk::f32_t>(row_bytes).data() == values, "vector values alias");
    stats.expect_true(nk::as_bytes(nk::vector_view<nk::f32_t>(values, 6u)).size() == 24, "vector view bytes");

    std::size_t const oversized =
        static_cast<std::size_t>((std::numeric_limits<std::ptrdiff_t>::max)()) / sizeof(nk::f32_t) + 1;
    nk::tensor_view<nk::f32_t, 1> const oversized_tensor(values, std::array<std::size_t, 1> {oversized},
                                                         std::array<std::ptrdiff_t, 1> {sizeof(nk::f32_t)});
    stats.expect_true(nk::as_bytes(oversized_tensor).empty(), "oversized tensor bytes fail closed");
    stats.expect_true(nk::as_bytes(nk::vector_view<nk::f32_t>(values, oversized)).empty(),
                      "oversized vector bytes fail closed");
    return stats;
}

/** `explicit operator bool` on every owning + non-owning handle type. */
error_stats_t test_operator_bool() {
    error_stats_t stats(comparison_family_t::exact_k);
    auto [t, t_status] = nk::tensor<nk::f32_t>::uninitialized({2, 3});
    nk::tensor<nk::f32_t> te {};
    stats.expect_true(nk::succeeded(t_status) && static_cast<bool>(t) && !te, "tensor bool");
    stats.expect_true(static_cast<bool>(t.view()) && !te.view(), "tensor_view bool");
    stats.expect_true(static_cast<bool>(t.span()), "tensor_span bool");

    auto v = make_vector<nk::f32_t>(4);
    nk::vector<nk::f32_t> ve {};
    stats.expect_true(static_cast<bool>(v) && !ve, "vector bool");
    stats.expect_true(static_cast<bool>(v.view()) && static_cast<bool>(v.span()), "vector view/span bool");

    auto [q, q_status] = nk::block_scaled_tensor<nk::nvfp4_t>::uninitialized({2, 32});
    nk::block_scaled_tensor<nk::nvfp4_t> qe {};
    stats.expect_true(nk::succeeded(q_status) && static_cast<bool>(q) && !qe, "block_scaled_tensor bool");
    stats.expect_true(static_cast<bool>(q.view()) && static_cast<bool>(q.span()), "scaled view/span bool");
    return stats;
}

/** Templated `flatten<out_rank_>()` with an explicit non-default output rank. */
error_stats_t test_flatten_out_rank() {
    error_stats_t stats(comparison_family_t::exact_k);
    auto [t, t_status] = nk::tensor<nk::f32_t>::uninitialized({2, 3, 4});
    stats.expect_true(nk::succeeded(t_status), "tensor allocation");
    auto f1 = t.flatten<1>();
    stats.expect_true(f1.rank() == 1 && f1.numel() == 24, "tensor flatten<1>");
    auto fv = t.view().flatten<1>();
    stats.expect_true(fv.rank() == 1 && fv.numel() == 24, "view flatten<1>");
    auto fs = t.span().flatten<2>();
    stats.expect_true(fs.numel() == 24, "span flatten<2>");
    return stats;
}

/** Fixed-capacity resize contract: data()-stability, beyond-capacity fail, reserve/clear/move. */
error_stats_t test_resize_capacity() {
    error_stats_t stats(comparison_family_t::exact_k);
    auto [t, t_status] = nk::tensor<nk::f32_t>::uninitialized({8, 4}); // capacity 32
    stats.expect_true(nk::succeeded(t_status) && t.capacity() == 32, "capacity from initial shape");
    auto *p0 = t.data();
    stats.expect_true(nk::succeeded(t.resize({2, 4})) && t.numel() == 8 && t.data() == p0,
                      "resize within capacity keeps data()");
    stats.expect_true(t.resize({100, 100}) == nk::status_t::unexpected_dimensions_k && t.numel() == 8,
                      "resize beyond capacity fails, shape kept");
    std::size_t ext[2] = {4, 4};
    stats.expect_true(nk::succeeded(t.resize(ext, 2)) && t.numel() == 16, "resize (ptr,rank) overload");
    stats.expect_true(nk::succeeded(t.reserve(64)) && t.capacity() >= 64, "reserve grows capacity");
    stats.expect_true(nk::succeeded(t.resize({8, 8})), "resize into grown capacity");
    t.clear();
    stats.expect_true(t.empty() && t.capacity() >= 64, "clear -> empty, capacity kept");

    auto [t2, t2_status] = nk::tensor<nk::f32_t>::uninitialized({4, 4});
    stats.expect_true(nk::succeeded(t2_status), "tensor allocation");
    auto cap = t2.capacity();
    nk::tensor<nk::f32_t> t3 = std::move(t2);
    stats.expect_true(t3.capacity() == cap, "move preserves capacity");

    auto [q, q_status] = nk::block_scaled_tensor<nk::nvfp4_t>::uninitialized({2, 32}); // block_size 16
    stats.expect_true(nk::succeeded(q_status), "scaled tensor allocation");
    stats.expect_true(nk::succeeded(q.resize({2, 16})) && q.extent(1) == 16, "scaled coordinated resize");
    stats.expect_true(q.resize({2, 20}) == nk::status_t::unexpected_dimensions_k,
                      "scaled resize rejects non-block-aligned last extent");
    stats.expect_true(q.resize({8, 64}) == nk::status_t::unexpected_dimensions_k,
                      "scaled resize beyond capacity fails");
    stats.expect_true(nk::succeeded(q.reserve(256)) && nk::succeeded(q.resize({4, 64})), "scaled reserve then resize");

    auto [v, v_status] = nk::vector<nk::f32_t>::uninitialized(16);
    stats.expect_true(nk::succeeded(v_status) && v.capacity() == 16, "vector capacity");
    auto *vp0 = v.values_data();
    stats.expect_true(nk::succeeded(v.resize(8)) && v.size() == 8 && v.values_data() == vp0,
                      "vector resize keeps data()");
    stats.expect_true(v.resize(100) == nk::status_t::unexpected_dimensions_k, "vector resize beyond capacity fails");
    stats.expect_true(nk::succeeded(v.reserve(64)) && nk::succeeded(v.resize(50)), "vector reserve then resize");
    v.clear();
    stats.expect_true(v.empty() && v.capacity() >= 64, "vector clear");
    return stats;
}

/** Exercise tensor trigonometry with a shared destination, including the caller's strides. */
template <typename value_type_>
error_stats_t test_tensor_trig() {
    error_stats_t stats(comparison_family_t::exact_k);
    using tensor_t = nk::tensor<value_type_>;
    auto [a, a_status] = tensor_t::zeros({4, 8});
    auto [out, out_status] = tensor_t::zeros({4, 8});
    stats.expect_true(nk::succeeded(a_status) && nk::succeeded(out_status), "tensor allocation");
    auto av = a.view();

    stats.expect_status(nk::sin(av, out.span()));
    stats.expect_status(nk::cos(av, out.span()));
    stats.expect_status(nk::atan(av, out.span()));
    return stats;
}

/** Folds @p actual into @p stats against @p wanted within the scale threshold of the largest
 *  @p wanted , the floor of @c accumulate_attention. */
template <typename value_type_>
void accumulate_elements(error_stats_t &stats, nk::tensor_view<value_type_> actual,
                         nk::tensor_view<value_type_> wanted) {
    double largest = 0;
    for (std::size_t index = 0; index != wanted.numel(); ++index)
        largest = nk::max_of(largest, std::fabs(to_double(wanted[index])));
    for (std::size_t index = 0; index != actual.numel(); ++index)
        stats.accumulate_bounded(actual[index], wanted[index], test_run.settings.scale_threshold * largest);
}

/** Compare the packed attention view against direct dispatch for full and causal windows. */
template <typename value_type_>
error_stats_t test_tensor_attention() {
    using result_t = typename value_type_::attention_output_t;
    error_stats_t stats(comparison_family_t::bounded_k);
    split_mix_generator_t generator(case_stream_key());
    constexpr std::size_t tokens = 10, heads = 4, key_value_heads = 2, depth = 32;
    constexpr nk_f32_t scale = 0.125f;
    nk_u32_t const offsets[] = {0, 4, 10}, lengths[] = {4, 6};
    nk::vector_view<nk_u32_t> const key_offsets(offsets, 3u), key_lengths(lengths, 2u);

    auto keys = nk::tensor<value_type_>::zeros({tokens, key_value_heads, depth});
    auto values = nk::tensor<value_type_>::zeros({tokens, key_value_heads, depth});
    auto queries = nk::tensor<value_type_>::zeros({tokens, heads, depth});
    auto output = nk::tensor<result_t>::zeros({tokens, heads, depth});
    auto reference = nk::tensor<result_t>::zeros({tokens, heads, depth});
    stats.expect_true(keys && values && queries && output && reference, "attention operands allocation failed");
    if (stats.failed_expectations) return stats;
    for (auto *input : {&keys.value, &values.value, &queries.value}) {
        auto const [storage, status] = input->values();
        if (!stats.expect_status(status)) return stats;
        nk::fill_uniform(generator, storage);
    }

    nk::attention_packed_matrix<value_type_> packed;
    auto const pack_status = packed.assign(keys.value.view(), values.value.view(), key_offsets, key_lengths);
    if (!stats.expect_status(pack_status)) return stats;
    auto const [shape, shape_status] = nk::attention_packed_shape(packed);
    stats.expect_status(shape_status);
    if (nk::failed(shape_status)) return stats;
    stats.expect_true(shape.heads == key_value_heads && shape.depth == depth && shape.segments == key_lengths.size(),
                      "packed attention shape mismatch");
    if (stats.failed_expectations) return stats;
    stats.expect_true(std::equal(std::begin(offsets), std::end(offsets), shape.key_offsets) &&
                          std::equal(std::begin(lengths), std::end(lengths), shape.key_lengths),
                      "packed attention must report the slots it was packed with");

    auto raw_packed = make_vector<nk::byte_t>(packed.size_bytes());
    std::size_t const key_value_stride = key_value_heads * depth * sizeof(value_type_),
                      query_stride = heads * depth * sizeof(value_type_),
                      output_stride = heads * depth * sizeof(result_t);
    auto const reference_attention = [&](auto pack_kernel, auto attention_kernel, std::size_t keys_before,
                                         std::size_t keys_after) {
        stats.expect_status(static_cast<nk::status_t>(pack_kernel(
            key_value_heads, depth, offsets, lengths, 2, &keys.value.data()->raw_, key_value_stride,
            &values.value.data()->raw_, key_value_stride, raw_packed.values_data(), 0, NUMKONG_SIZE_MAX, nullptr)));
        stats.expect_status(static_cast<nk::status_t>(attention_kernel(
            heads, key_value_heads, depth, offsets, tokens, scale, keys_before, keys_after, &queries.value.data()->raw_,
            query_stride, raw_packed.values_data(), reinterpret_cast<nk_f32_t *>(reference.value.data()), output_stride,
            nullptr, 0, NUMKONG_SIZE_MAX, nullptr, 0, nullptr)));
    };
    auto const reference_window = [&](std::size_t keys_before, std::size_t keys_after) {
        reference_attention(host_kernel<nk_attention_pack_punned_t, value_type_>(nk_kernel_attention_pack_k),
                            host_kernel<nk_attention_packed_punned_t, value_type_>(nk_kernel_attention_packed_k),
                            keys_before, keys_after);
    };

    reference_window(NUMKONG_SIZE_MAX, NUMKONG_SIZE_MAX);
    stats.expect_status(nk::attention_packed(queries.value.view(), packed, key_offsets, output.value.span(), {},
                                             key_value_heads, scale, NUMKONG_SIZE_MAX, NUMKONG_SIZE_MAX, {}));
    accumulate_elements(stats, output.value.view(), reference.value.view());

    // A sliding window of three keys, causal
    std::size_t const keys_before = 2, keys_after = 0;
    reference_window(keys_before, keys_after);
    stats.expect_status(nk::attention_packed(queries.value.view(), packed, key_offsets, output.value.span(), {},
                                             key_value_heads, scale, keys_before, keys_after, {}));
    accumulate_elements(stats, output.value.view(), reference.value.view());

    nk_u32_t const single_segment[] = {0, tokens};
    stats.expect_true(nk::attention_packed(queries.value.view(), packed, nk::vector_view<nk_u32_t>(single_segment, 2u),
                                           output.value.span(), {}, key_value_heads, scale, NUMKONG_SIZE_MAX,
                                           NUMKONG_SIZE_MAX, {}) == nk::status_t::unexpected_dimensions_k,
                      "a query directory missing a segment was accepted");
    nk_u32_t const extra_segment[] = {0, tokens, tokens, tokens};
    stats.expect_true(nk::attention_packed(queries.value.view(), packed, nk::vector_view<nk_u32_t>(extra_segment, 4u),
                                           output.value.span(), {}, key_value_heads, scale, NUMKONG_SIZE_MAX,
                                           NUMKONG_SIZE_MAX, {}) == nk::status_t::unexpected_dimensions_k,
                      "a query directory with an extra segment was accepted");
    auto narrow = nk::tensor<result_t>::zeros({tokens, heads, depth / 2});
    stats.expect_true(narrow && nk::attention_packed(queries.value.view(), packed, key_offsets, narrow.value.span(), {},
                                                     key_value_heads, scale, NUMKONG_SIZE_MAX, NUMKONG_SIZE_MAX,
                                                     {}) == nk::status_t::unexpected_dimensions_k,
                      "mismatched output shape must be rejected");
    stats.expect_true(packed.assign(keys.value.view(), values.value.view(), key_lengths, key_lengths) ==
                          nk::status_t::unexpected_dimensions_k,
                      "key offsets must hold one more entry than lengths");

    // Slots wider than their keys, as a decode cache with spare capacity has
    nk_u32_t const slot_offsets[] = {0, 6, 10}, slot_lengths[] = {4, 4}, overfull_lengths[] = {4, 5};
    nk::vector_view<nk_u32_t> const slot_offsets_view(slot_offsets, 3u), slot_lengths_view(slot_lengths, 2u);
    if (!stats.expect_status(
            packed.assign(keys.value.view(), values.value.view(), slot_offsets_view, slot_lengths_view)))
        return stats;
    auto const [spare_shape, spare_status] = nk::attention_packed_shape(packed);
    stats.expect_status(spare_status);
    stats.expect_true(nk::succeeded(spare_status) && spare_shape.segments == slot_lengths_view.size() &&
                          spare_shape.key_offsets[1] == 6 && spare_shape.key_lengths[0] == 4,
                      "spare slot capacity must survive the pack");
    stats.expect_true(
        packed.assign(keys.value.view(), values.value.view(), slot_offsets_view,
                      nk::vector_view<nk_u32_t>(overfull_lengths, 2u)) == nk::status_t::unexpected_dimensions_k,
        "keys must fit their slot");
    nk_u32_t const past_rows[] = {0, tokens + 1};
    stats.expect_true(packed.assign(keys.value.view(), values.value.view(), nk::vector_view<nk_u32_t>(past_rows, 2u),
                                    {}) == nk::status_t::unexpected_dimensions_k,
                      "slots must not run past the key rows");
    return stats;
}

void run_tensor_cases() {
    auto const serial = nk_cap_serial_k;

    run_kernel_case("test_tensor_ops<nk::f32_t>", test_tensor_ops<nk::f32_t>, serial);
    run_kernel_case("test_tensor_ops<nk::f64_t>", test_tensor_ops<nk::f64_t>, serial);
    run_kernel_case("test_tensor_ops<nk::f16_t>", test_tensor_ops<nk::f16_t>, serial);
    run_kernel_case("test_tensor_ops<nk::bf16_t>", test_tensor_ops<nk::bf16_t>, serial);
    run_kernel_case("test_tensor_ops<nk::i8_t>", test_tensor_ops<nk::i8_t>, serial);
    run_kernel_case("test_tensor_ops<nk::u8_t>", test_tensor_ops<nk::u8_t>, serial);

    run_kernel_case("test_tensor_trig<nk::f32_t>", test_tensor_trig<nk::f32_t>, serial);
    run_kernel_case("test_tensor_trig<nk::f64_t>", test_tensor_trig<nk::f64_t>, serial);
    run_kernel_case("test_tensor_trig<nk::f16_t>", test_tensor_trig<nk::f16_t>, serial);

    run_kernel_case("test_rank1_negative_stride_reductions", test_rank1_negative_stride_reductions, serial);
    run_kernel_case("test_rank1_axis_reductions", test_rank1_axis_reductions, serial);
    run_kernel_case("test_tensor_operator_indexing", test_tensor_operator_indexing, serial);
    run_kernel_case("test_packed_tensor_indexing", test_packed_tensor_indexing, serial);
    run_kernel_case("test_packed_tensor_fail_closed_views", test_packed_tensor_fail_closed_views, serial);
    run_kernel_case("test_tensor_iteration<float>", test_tensor_iteration<float>, serial);
    run_kernel_case("test_tensor_iteration<nk::f32c_t>", test_tensor_iteration<nk::f32c_t>, serial);
    run_kernel_case("test_tensor_iteration<nk::u1x8_t>", test_tensor_iteration<nk::u1x8_t>, serial);
    run_kernel_case("test_tensor_iteration<nk::e2m1x2_t>", test_tensor_iteration<nk::e2m1x2_t>, serial);

    run_kernel_case("test_tensor_symmetric<nk::f32_t>", test_tensor_symmetric<nk::f32_t>, serial);
    run_kernel_case("test_tensor_symmetric<nk::f64_t>", test_tensor_symmetric<nk::f64_t>, serial);
    run_kernel_case("test_tensor_symmetric<nk::f16_t>", test_tensor_symmetric<nk::f16_t>, serial);
    run_kernel_case("test_tensor_symmetric<nk::bf16_t>", test_tensor_symmetric<nk::bf16_t>, serial);
    run_kernel_case("test_tensor_symmetric<nk::i8_t>", test_tensor_symmetric<nk::i8_t>, serial);
    run_kernel_case("test_tensor_symmetric<nk::u8_t>", test_tensor_symmetric<nk::u8_t>, serial);

    run_kernel_case("test_tensor_packed<nk::f32_t>", test_tensor_packed<nk::f32_t>, serial);
    run_kernel_case("test_tensor_packed<nk::f64_t>", test_tensor_packed<nk::f64_t>, serial);
    run_kernel_case("test_tensor_packed<nk::f16_t>", test_tensor_packed<nk::f16_t>, serial);
    run_kernel_case("test_tensor_packed<nk::bf16_t>", test_tensor_packed<nk::bf16_t>, serial);
    run_kernel_case("test_tensor_packed<nk::i8_t>", test_tensor_packed<nk::i8_t>, serial);
    run_kernel_case("test_tensor_packed<nk::u8_t>", test_tensor_packed<nk::u8_t>, serial);

    run_kernel_case("test_tensor_maxsim<nk::bf16_t>", test_tensor_maxsim<nk::bf16_t>, serial);
    run_kernel_case("test_tensor_maxsim<nk::f32_t>", test_tensor_maxsim<nk::f32_t>, serial);
    run_kernel_case("test_tensor_maxsim<nk::f16_t>", test_tensor_maxsim<nk::f16_t>, serial);

    run_kernel_case("test_view_overloads", test_view_overloads, serial);
    run_kernel_case("test_custom_allocator_factories", test_custom_allocator_factories, serial);

    run_kernel_case("test_tensor_cast<nk::f32_t, nk::f16_t>", test_tensor_cast<nk::f32_t, nk::f16_t>, serial);
    run_kernel_case("test_tensor_cast<nk::f16_t, nk::f32_t>", test_tensor_cast<nk::f16_t, nk::f32_t>, serial);
    run_kernel_case("test_tensor_cast<nk::f32_t, nk::bf16_t>", test_tensor_cast<nk::f32_t, nk::bf16_t>, serial);
    run_kernel_case("test_tensor_cast<nk::bf16_t, nk::f32_t>", test_tensor_cast<nk::bf16_t, nk::f32_t>, serial);
    run_kernel_case("test_tensor_cast<nk::f32_t, nk::e4m3_t>", test_tensor_cast<nk::f32_t, nk::e4m3_t>, serial);
    run_kernel_case("test_tensor_cast<nk::e4m3_t, nk::f32_t>", test_tensor_cast<nk::e4m3_t, nk::f32_t>, serial);
    run_kernel_case("test_tensor_cast<nk::i8_t, nk::i32_t>", test_tensor_cast<nk::i8_t, nk::i32_t>, serial);
    run_kernel_case("test_tensor_cast<nk::f64_t, nk::f32_t>", test_tensor_cast<nk::f64_t, nk::f32_t>, serial);

    run_kernel_case("test_typed_pointer_ctors", test_typed_pointer_ctors, serial);
    run_kernel_case("test_raw_values_data", test_raw_values_data, serial);
    run_kernel_case("test_byte_views", test_byte_views, serial);
    run_kernel_case("test_operator_bool", test_operator_bool, serial);
    run_kernel_case("test_flatten_out_rank", test_flatten_out_rank, serial);
    run_kernel_case("test_resize_capacity", test_resize_capacity, serial);

    run_kernel_case("test_tensor_attention<nk::bf16_t>", test_tensor_attention<nk::bf16_t>, serial);
    run_kernel_case("test_tensor_attention<nk::e4m3_t>", test_tensor_attention<nk::e4m3_t>, serial);
    run_kernel_case("test_tensor_attention<nk::i8_t>", test_tensor_attention<nk::i8_t>, serial);
}

} // namespace ashvardanian::numkong::test
