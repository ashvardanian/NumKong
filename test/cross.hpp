/**
 *  @file test/cross.hpp
 *  @author Ash Vardanian
 *  @date January 14, 2025
 *  @brief Backend-neutral cross-kernel scenarios: batched dots, spatial and set distances, and
 *      ragged attention windows.
 *
 *  Every scenario is a template over the scalar type, its kernels, and a backend owning where
 *  kernel operands live, how a kernel is called, and when its results become readable: the backends
 *  of `harness.hpp`, @c host_backend_t by default. Every backend is held to the same
 *  `nk_*_error_bound` of each family. Set distances run on the host only. References always run the
 *  reference loops of this file on the host, or the serial kernels for attention. Outputs start
 *  filled with @c canary_k bytes, so any stray write shows up.
 */
#pragma once
#ifndef NUMKONG_TEST_CROSS_HPP
#define NUMKONG_TEST_CROSS_HPP

#include <cmath>   // `std::ldexp`, `std::nextafter`
#include <cstdint> // `std::int64_t`, `std::uint64_t`
#include <cstring> // `std::memset`, `std::memcmp`

#include <array>            // `std::array`
#include <bit>              // `std::popcount`
#include <initializer_list> // `std::initializer_list`
#include <random>           // `std::uniform_real_distribution`
#include <span>             // `std::span`
#include <vector>           // `std::vector`

#include "numkong/tensor.hpp" // `nk::matrix_view`, `nk::matrix_span`
#include "numkong/spatial.h"  // `nk_angular_error_bound`, `nk_euclidean_error_bound`
#include "numkong/spatials.h" // `nk_angulars_packed_*`, `nk_euclideans_packed_*`

#include "harness.hpp" // `error_stats_t`

namespace ashvardanian::numkong::test {

#pragma region Backend Policy

/** Significant bits of the softmax weights as the weighted values read them where a kernel
 *  rounds them coarser than @c nk_attention_weights_error_bound states. */
enum class attention_weights_t : unsigned {

    /** Judged by the scale threshold alone. */
    unquantized_k = 0,

    /** E2M1 weights. */
    bits_2_k = 2,

    /** E4M3 weights. */
    bits_4_k = 4,

    /** BF16 or U8 weights. */
    bits_8_k = 8,

    /** F16 weights. */
    bits_11_k = 11,
};

/** The bytes @p packed_size_fn asks to pack its @p arguments into, failing @p stats when it has no
 *  kernel. Pack sizes are host arithmetic on every backend, so they run here. */
template <typename packed_size_kernel_type_, typename... arguments_types_>
std::size_t pack_size_bytes(error_stats_t &stats, packed_size_kernel_type_ packed_size_fn,
                            arguments_types_... arguments) noexcept {
    nk_workspace_t workspace {{NUMKONG_SIZE_MAX, NUMKONG_SIZE_MAX, NUMKONG_SIZE_MAX},
                              {NUMKONG_SIZE_MAX, NUMKONG_SIZE_MAX, NUMKONG_SIZE_MAX}};
    if (!stats.expect_status(packed_size_fn(arguments..., &workspace))) return 0;
    stats.expect_true(
        workspace.host.fastest_bytes == 0 && workspace.host.smallest_bytes == 0 && workspace.host.bytes_per_slot == 0,
        "a pack size asked for host memory");
    stats.expect_true(
        workspace.device.smallest_bytes == workspace.device.fastest_bytes && workspace.device.bytes_per_slot == 0,
        "a pack size reported more than one fixed device block");
    return workspace.device.fastest_bytes;
}

/** Packs @p b, multiplies @p a by it into @p c, its rows @p c_pitch bytes apart, and waits for
 *  both; false when the backend failed, which @p stats records. */
template <typename scalar_type_, typename backend_type_, typename pack_size_kernel_type_, typename pack_kernel_type_,
          typename dots_kernel_type_, typename output_vector_type_>
bool multiply_packed(error_stats_t &stats, backend_type_ &backend, pack_size_kernel_type_ packed_size_fn,
                     pack_kernel_type_ pack_fn, dots_kernel_type_ dots_fn,
                     nk::block_scaled_matrix_view<scalar_type_> const &a,
                     nk::block_scaled_matrix_view<scalar_type_> const &b, output_vector_type_ &c, std::size_t c_pitch) {
    // A padded output pitch need not be a multiple of the result, so outputs may arrive as bytes
    auto *const output = reinterpret_cast<typename scalar_type_::dot_output_t::raw_t *>(c.raw_values_data());
    auto packed = make_vector<nk::byte_t>(backend, pack_size_bytes(stats, packed_size_fn, b.rows(), b.columns()));
    backend.call(pack_fn, &b.cref(), b.rows(), b.columns(), b.row_stride_bytes(), packed.raw_values_data(), 0,
                 b.rows());
    backend.call(kernel_of(dots_fn), &a.cref(), packed.raw_values_data(), output, a.rows(), b.rows(), a.columns(),
                 a.row_stride_bytes(), c_pitch, nullptr, 0);
    return stats.expect_status(backend.synchronize());
}

/** The workspace @p kernel reports for @p arguments on the stream of @p backend, all zero for a
 *  kernel without a query, like a BLAS adapter, which takes no scratch. */
template <typename backend_type_, typename kernel_type_, typename... arguments_types_>
nk_workspace_t workspace_of(error_stats_t &, backend_type_ &&, kernel_type_, arguments_types_...) noexcept {
    return {};
}

template <typename backend_type_, typename kernel_type_, typename workspace_kernel_type_, typename... arguments_types_>
nk_workspace_t workspace_of(error_stats_t &stats, backend_type_ &&backend,
                            scratch_kernel<kernel_type_, workspace_kernel_type_> scratch,
                            arguments_types_... arguments) noexcept {
    nk_workspace_t workspace {{NUMKONG_SIZE_MAX, NUMKONG_SIZE_MAX, NUMKONG_SIZE_MAX},
                              {NUMKONG_SIZE_MAX, NUMKONG_SIZE_MAX, NUMKONG_SIZE_MAX}};
    backend.call(scratch.workspace, arguments..., &workspace);
    if (!stats.expect_status(backend.synchronize())) return {};
    if (!stats.expect_true(workspace.device.fastest_bytes != NUMKONG_SIZE_MAX &&
                               workspace.device.smallest_bytes != NUMKONG_SIZE_MAX &&
                               workspace.device.bytes_per_slot != NUMKONG_SIZE_MAX,
                           "workspace query left a field unwritten") ||
        !stats.expect_true(workspace.host.fastest_bytes == 0 && workspace.host.smallest_bytes == 0 &&
                               workspace.host.bytes_per_slot == 0,
                           "workspace query asked for host scratch"))
        return {};
    return workspace;
}

#pragma endregion Backend Policy

#pragma region Tolerances

/** The angular distance of a reference @p dot and squared norms by the rule of `spatials.h`: 0 for
 *  two zero norms, 1 for one zero norm or a zero dot, else 1 − dot / s with s = ‖a‖ ‖b‖.
 *  A positive dot takes it in F118 as (s² − dot²) / (s² + dot · s), which cancels nothing, so
 *  integer inputs get it exact up to its final rounding. */
template <typename reference_type_>
reference_type_ angular_from_dot(reference_type_ dot, reference_type_ a_sumsq, reference_type_ b_sumsq) {
    reference_type_ const zero(0), one(1);
    if (a_sumsq == zero && b_sumsq == zero) return zero;
    if (dot == zero || a_sumsq == zero || b_sumsq == zero) return one;
    f118_t const dot_f118(dot), product = f118_t(a_sumsq) * f118_t(b_sumsq), root = square_root_reference(product);
    if (dot_f118 > f118_t(0)) return reference_type_((product - dot_f118 * dot_f118) / (product + dot_f118 * root));
    return reference_type_(f118_t(1) - dot_f118 / root);
}

/** The @p kind_ distance of two vectors from their @p dot and squared norms @p first and @p second:
 *  @c angular_from_dot for angular, √max(0, ‖a‖² + ‖b‖² − 2 · dot) for euclidean. */
template <nk_kernel_kind_t kind_, typename reference_type_>
reference_type_ spatial_distance(reference_type_ dot, reference_type_ first, reference_type_ second) {
    if constexpr (kind_ == nk_kernel_angular_k) return angular_from_dot(dot, first, second);
    else {
        reference_type_ const zero(0), squared = first + second - reference_type_(2) * dot;
        return squared > zero ? square_root_reference(squared) : zero;
    }
}

/** Folds one @p kind_ distance of @p scalar_type_ into @p stats, from the dot and both squared
 *  norms of @p depth terms beneath it. Angular holds to @c nk_angular_error_bound, whose magnitude
 *  is at most 1. Euclidean squares err by the three sums, per @c nk_spatial_sum_error_bound of the
 *  @p squared_norms of both vectors that bound each, and the two additions, which the root shrinks
 *  by the sum of the result and the reference, and the root rounds once more. */
template <typename scalar_type_, nk_kernel_kind_t kind_, typename result_type_, typename reference_type_>
void accumulate_spatial(error_stats_t &stats, result_type_ result, reference_type_ reference,
                        reference_type_ squared_norms, std::size_t depth) {
    double const expected = to_double(reference);
    if constexpr (kind_ == nk_kernel_angular_k) {
        nk_error_bound_t const bound = nk_angular_error_bound(scalar_type_::dtype(), depth);
        stats.accumulate_bounded(result, expected, bound.relative * std::fabs(expected) + bound.magnitude);
    }
    else {
        nk_error_bound_t const sums = nk_spatial_sum_error_bound(scalar_type_::dtype(), depth);
        nk_f64_t const unit = nk_accumulation_error_bound(nk_euclidean_output_dtype(scalar_type_::dtype()));
        double const scale = to_double(squared_norms) > 0 ? to_double(squared_norms) : 1;
        double const sum = nk::max_of(to_double(result) + expected, (std::numeric_limits<double>::min)());
        double const squared = (2 * (sums.relative + sums.magnitude) + 3 * unit) * scale;
        stats.accumulate_bounded(result, expected, unit * expected + squared / sum);
    }
}

/** Decodes as many rows as @p decoded holds, @p row_stride_values values apart, into F64; the
 *  stride is explicit, since a flat vector of packed sub-byte values carries no column stride. */
template <typename scalar_type_, typename allocator_type_>
void decode_rows(nk::vector<scalar_type_, allocator_type_> const &matrix, std::size_t row_stride_values,
                 nk::matrix_span<nk_f64_t> decoded) {
    std::size_t const depth = decoded.extent(1);
    for (std::size_t row = 0; row != decoded.extent(0); ++row)
        decode_values(matrix.values_data() + row * row_stride_values, depth, decoded.row(row).data());
}

/** Decodes rows like @c decode_rows, times their block scales and tensor scale for block-scaled
 *  formats. */
template <typename scalar_type_, typename codes_vector_type_, typename scales_type_>
void decode_scaled_rows(codes_vector_type_ const &codes, scales_type_ const &scales,
                        nk::matrix_span<nk_f64_t> decoded) {
    constexpr nk_block_scaled_format_t format = nk_block_scaled_format_of_dtype(scalar_type_::dtype());
    using scalar_t = typename nk::type_for<format.element_dtype>::type;
    std::size_t const width = decoded.extent(1);
    decode_rows(codes, width / nk::dimensions_per_value<scalar_t>(), decoded);
    if constexpr (format.block_size != 0) {
        nk_f64_t tensor_scale = 1;
        if constexpr (format.tensor_scale_dtype == nk_f32_k) tensor_scale = to_double(scales.tensor_scale[0]);
        for (std::size_t row = 0; row != decoded.extent(0); ++row) {
            nk_f64_t *const values = decoded.row(row).data();
            typename scales_type_::scale_t const *const block_scales = scales.blocks.row(row).data();
            for (std::size_t first = 0; first < width; first += format.block_size) {
                double const scale = tensor_scale * to_double(block_scales[first / format.block_size]);
                std::size_t const end = nk::min_of(width, first + std::size_t(format.block_size));
                for (std::size_t column = first; column < end; ++column) values[column] *= scale;
            }
        }
    }
}

/** Folds every attention output into @p stats: the scale threshold of the largest reference, or
 *  that threshold floored by what weights off by @p weights_error of their sum move a softmax mean
 *  of @p values by, and widened by what the entry of @p score_errors for its query token and head,
 *  shared by its @p depth channels, moves that mean by. */
template <typename output_vector_, typename reference_vector_>
void accumulate_attention(error_stats_t &stats, output_vector_ const &output, reference_vector_ const &reference,
                          nk::matrix_view<nk_f64_t> values, nk::matrix_view<nk_f64_t> score_errors, std::size_t depth,
                          double weights_error, nk::matrix_view<nk_f64_t> weight_errors = {}) {
    double largest_value = 0, largest_reference = 0;
    for (auto const [position, value] : values) largest_value = nk::max_of(largest_value, std::fabs(value));
    for (std::size_t index = 0; index < reference.size_values(); index++)
        largest_reference = nk::max_of(largest_reference, std::fabs(to_double(reference[index])));
    // Rounded weights move a mean by their errors times |value − mean|, at most 2 · max|value|
    double const weights_floor = 2 * weights_error * largest_value;
    double const floor = nk::max_of(test_run.settings.scale_threshold * largest_reference, weights_floor);
    for (std::size_t index = 0; index < output.size_values(); index++) {
        // Scores off by ε move the mean by (e^2ε − 1) · max|v|, and no mean leaves ±max|v|
        double const score_error = score_errors.empty() ? 0 : score_errors[index / depth];
        double const weight_error = weight_errors.empty() ? 0 : weight_errors[index];
        stats.accumulate_bounded(output[index], to_double(reference[index]),
                                 floor + nk::min_of(std::expm1(2 * score_error), 2.0) * largest_value + weight_error);
    }
}

#pragma endregion Tolerances

#pragma region Canaries

/** The byte outputs start as and stride padding holds: NaN in every 8- and 16-bit float, so a read
 *  past a row shows. */
constexpr unsigned char canary_k = 0xFF;

/** Fills every byte of @p vector with @c canary_k. */
template <typename vector_type_>
void fill_canary(vector_type_ &vector) noexcept {
    std::memset(vector.raw_values_data(), canary_k, vector.size_bytes());
}

/** Fills the bytes past @p row_bytes of each of @p rows rows, @p stride bytes apart, with
 *  @c canary_k. */
template <typename vector_type_>
void fill_padding_canary(vector_type_ &matrix, std::size_t rows, std::size_t row_bytes, std::size_t stride) noexcept {
    auto *bytes = reinterpret_cast<unsigned char *>(matrix.raw_values_data());
    for (std::size_t row = 0; row < rows; row++)
        std::memset(bytes + row * stride + row_bytes, canary_k, stride - row_bytes);
}

/** Count of bytes from @p begin up to @p end of @p vector whose value differs from @c canary_k. */
template <typename vector_type_>
std::size_t overwritten_bytes(vector_type_ const &vector, std::size_t begin, std::size_t end) noexcept {
    auto const *bytes = reinterpret_cast<unsigned char const *>(vector.raw_values_data());
    std::size_t overwritten = 0;
    for (std::size_t byte = begin; byte < end; byte++) overwritten += bytes[byte] != canary_k;
    return overwritten;
}

/** Expects the stride padding past @p row_bytes of each of @p rows output rows to still hold
 *  @c canary_k. */
template <typename vector_type_>
void expect_padding_untouched(error_stats_t &stats, vector_type_ const &output, std::size_t rows, std::size_t row_bytes,
                              std::size_t stride) noexcept {
    std::size_t overwritten = 0;
    for (std::size_t row = 0; row < rows; row++)
        overwritten += overwritten_bytes(output, row * stride + row_bytes, (row + 1) * stride);
    stats.expect_true(overwritten == 0, "wrote into the output stride padding");
}

/** Expects a Gram matrix of @p count rows to hold @c canary_k below the diagonal and outside the
 *  rows from @p rows_begin up to @p rows_end. */
template <typename result_type_, typename vector_type_>
void expect_symmetric_untouched(error_stats_t &stats, vector_type_ const &output, std::size_t count, std::size_t stride,
                                std::size_t rows_begin, std::size_t rows_end) noexcept {
    std::size_t below_diagonal = 0, outside_rows = 0;
    for (std::size_t row = 0; row < count; row++) {
        bool const computed = row >= rows_begin && row < rows_end;
        std::size_t const untouched_columns = computed ? row : count;
        (computed ? below_diagonal : outside_rows) += overwritten_bytes(
            output, row * stride, row * stride + untouched_columns * sizeof(result_type_));
    }
    stats.expect_true(below_diagonal == 0, "wrote below the diagonal");
    stats.expect_true(outside_rows == 0, "wrote rows outside [rows_begin, rows_end)");
    expect_padding_untouched(stats, output, count, count * sizeof(result_type_), stride);
}

#pragma endregion Canaries

#pragma region Operands

/** A ragged batch: keys per segment, the slot boundaries that hold them, and the exclusive prefix
 *  sums of query counts, all kernel-readable. */
template <typename backend_type_>
struct attention_segments {

    /** Keys per segment. */
    backend_vector<nk_u32_t, backend_type_> lengths;

    /** First key row of every segment's slot, then the rows across all slots. */
    backend_vector<nk_u32_t, backend_type_> key_offsets;

    /** First query row of every segment, then the query total. */
    backend_vector<nk_u32_t, backend_type_> query_offsets;

    /** Segments in the batch. */
    std::size_t count() const noexcept { return lengths.size(); }

    /** Key rows across every segment. */
    std::size_t key_tokens() const noexcept { return key_offsets[count()]; }

    /** Query rows across every segment. */
    std::size_t query_tokens() const noexcept { return query_offsets[count()]; }

    /** Query rows of @p segment. */
    std::size_t queries(std::size_t segment) const noexcept {
        return query_offsets[segment + 1] - query_offsets[segment];
    }
};

/** Lays out segments of @p lengths keys, matched with the entries of @p query_counts queries, in
 *  memory of @p backend. Each key slot is wider than its keys by the matching entry of
 *  @p spare_rows, as a decode cache with room to grow is. */
template <typename backend_type_>
attention_segments<backend_type_> make_attention_segments(backend_type_ const &backend,
                                                          std::vector<nk_u32_t> const &lengths,
                                                          std::vector<nk_u32_t> const &query_counts,
                                                          std::vector<nk_u32_t> const &spare_rows = {}) {
    attention_segments<backend_type_> segments {make_vector<nk_u32_t>(backend, lengths.size()),
                                                make_vector<nk_u32_t>(backend, lengths.size() + 1),
                                                make_vector<nk_u32_t>(backend, lengths.size() + 1)};
    std::size_t segment = 0;
    for (auto length = lengths.begin(), queries = query_counts.begin(); length != lengths.end();
         ++length, ++queries, ++segment) {
        nk_u32_t const spare = segment < spare_rows.size() ? spare_rows[segment] : 0;
        segments.lengths[segment] = *length;
        segments.key_offsets[segment + 1] = segments.key_offsets[segment] + *length + spare;
        segments.query_offsets[segment + 1] = segments.query_offsets[segment] + *queries;
    }
    return segments;
}

/** A hundred and fifty segments in runs of random length, of 17 keys and queries, then of 9 queries
 *  over 9 or 130 keys, so with a group of 8 two-tile items alternate unevenly within every block's
 *  schedule with single-tile items of one or two panels, whose second S shares tile 1's columns. */
template <typename backend_type_>
attention_segments<backend_type_> make_many_attention_segments(backend_type_ const &backend,
                                                               split_mix_generator_t &generator) {
    std::vector<nk_u32_t> lengths, query_counts;
    std::uniform_int_distribution<int> run_distribution(1, 4);
    std::bernoulli_distribution long_distribution(0.5);
    while (lengths.size() < 150) {
        int const wide = run_distribution(generator);
        lengths.insert(lengths.end(), wide, 17);
        query_counts.insert(query_counts.end(), wide, 17);
        if (lengths.size() >= 150) break;
        for (int run = run_distribution(generator); run > 0; --run) {
            lengths.push_back(long_distribution(generator) ? 130 : 9);
            query_counts.push_back(9);
        }
    }
    return make_attention_segments(backend, lengths, query_counts);
}

/** Head counts, depth, and softmax scale of one attention call. */
struct attention_layout_t {

    /** Query heads per token. */
    std::size_t head_count;

    /** Key and value heads per token, each shared by a group of query heads. */
    std::size_t key_value_head_count;

    /** Elements per head. */
    std::size_t depth;

    /** Logit multiplier ahead of the softmax. */
    nk_f32_t scale;

    /** Elements in one token's query or output row. */
    std::size_t query_width() const noexcept { return head_count * depth; }

    /** Elements in one token's key or value row. */
    std::size_t key_value_width() const noexcept { return key_value_head_count * depth; }
};

/** Key and value heads of every attention case; each case's group sets how many query heads share
 *  one. */
constexpr std::size_t attention_key_value_heads_k = 2;

/** Keys a query sees before and after its own position: every key, the default. */
constexpr std::size_t attention_all_keys_k = (std::numeric_limits<std::size_t>::max)();

/** The segments of one attention case's batch. */
enum class attention_batch_t {

    /** The long segment, then segments of other query-to-key offsets, one without keys. */
    mixed_segments_k,

    /** The ragged batch of @c make_many_attention_segments. */
    many_segments_k,

    /** One query against a lone segment of the main length, as one decode step makes. */
    decode_k,
};

/** The V tensor scale of one attention case, which NVFP4 values carry. */
enum class attention_value_scale_t {

    /** 1.25, under which the packed test also sets every UE4M3 V block to its smallest. */
    near_one_k,

    /** 2⁻¹⁴⁹, F32's smallest. */
    smallest_k,

    /** 3 · 2¹²⁶ / (6 · 448), so values reach 3 · 2¹²⁶, whose means fit F32 while sums of two
     *  do not. */
    largest_k,
};

inline std::string_view format_as(attention_batch_t batch) noexcept {
    constexpr std::string_view names[] = {"mixed segments", "many segments", "decode"};
    return names[static_cast<std::size_t>(batch)];
}

inline std::string_view format_as(attention_value_scale_t scale) noexcept {
    constexpr std::string_view names[] = {"near-one", "smallest", "largest"};
    return names[static_cast<std::size_t>(scale)];
}

enum class attention_gradient_input_t {
    ordinary_k,
    subnormal_bases_k,
    overflowing_multiplier_k,
    score_gradient_underflow_k,
    large_scale_k,
};

inline std::string_view format_as(attention_gradient_input_t input) noexcept {
    constexpr std::string_view names[] = {"ordinary", "subnormal plane bases", "overflowing score multiplier",
                                          "score gradient underflow", "large attention scale"};
    return names[static_cast<std::size_t>(input)];
}

/** One attention case: the long segment's key count, the GQA group, the head depth, the band of
 *  keys each query sees around its position, the batch, and the V tensor scale. */
struct attention_case_t {

    /** Keys of the long segment, which segments of other query-to-key offsets follow. */
    nk_u32_t main_length;

    /** Query heads per key-value head. */
    std::size_t heads_per_key_value_head;

    /** Elements per head. */
    std::size_t depth;

    /** Keys visible before each query's position. */
    std::size_t keys_before;

    /** Keys visible after each query's position. */
    std::size_t keys_after;

    /** The segments of the batch. */
    attention_batch_t batch = attention_batch_t::mixed_segments_k;

    /** The V tensor scale. */
    attention_value_scale_t value_scale = attention_value_scale_t::near_one_k;

    attention_gradient_input_t gradient_input = attention_gradient_input_t::ordinary_k;

    /** Whether every key of a segment is visible to all of its queries. */
    bool unmasked() const noexcept { return keys_before == attention_all_keys_k && keys_after == attention_all_keys_k; }
};

/** The row a failed attention case prints, like "1000 keys, GQA 2, depth 128, band 64/0, decode,
 *  near-one". */
inline std::string format_as(attention_case_t const &test_case) {
    auto const side = [](std::size_t keys) {
        return keys == attention_all_keys_k ? std::string("all") : fmt::format("{}", keys);
    };
    return fmt::format("{} keys, GQA {}, depth {}, band {}/{}, {}, {}", test_case.main_length,
                       test_case.heads_per_key_value_head, test_case.depth, side(test_case.keys_before),
                       side(test_case.keys_after), test_case.batch, test_case.value_scale);
}

/** Queries of the long segment: about half its keys, capped to keep the per-row reference cheap. */
inline nk_u32_t attention_main_queries(nk_u32_t main_length) noexcept {
    return nk::min_of<nk_u32_t>(main_length / 2 + 2, 24);
}

/** Bidirectional cases at depths on both sides of every panel edge and GQA 1:1, 4:1 and 8:1; then
 *  panel edges and a 1000-key prefill in the main length under causal, sliding-window, diagonal,
 *  upper-triangle and two-sided bands, at odd depths and GQA; then one query decoding 1000 keys.
 *  The V tensor scale rotates through near-one, smallest, near-one and largest, and a last query
 *  decodes 2 keys at the smallest. */
inline std::vector<attention_case_t> attention_cases() {
    std::size_t const all = attention_all_keys_k;
    std::vector<attention_case_t> cases;
    for (std::size_t depth : {1ul, 64ul, 65ul, 127ul, 128ul, 129ul, 255ul, 257ul})
        cases.push_back({1000, 2, depth, all, all});
    for (std::size_t group : {1ul, 4ul, 8ul}) cases.push_back({1000, group, 128, all, all});
    nk_diagonal_band_t const bands[] = {{all, 0}, {0, 0},   {6, 0}, {30, 0}, {32, 0},
                                        {510, 0}, {512, 0}, {3, 5}, {0, all}};
    for (nk_u32_t main_length : {1u, 31u, 32u, 33u, 513u, 1000u})
        for (std::size_t depth : {1ul, 65ul, 128ul, 257ul})
            for (nk_diagonal_band_t const band : bands)
                cases.push_back({main_length, 2, depth, band.subdiagonals, band.superdiagonals});
    for (std::size_t group : {1ul, 4ul, 8ul})
        for (std::size_t keys_before : {all, std::size_t(64)}) cases.push_back({1000, group, 128, keys_before, 0});
    for (std::size_t keys_after : {all, std::size_t(0)})
        cases.push_back({17, 8, 32, all, keys_after, attention_batch_t::many_segments_k});
    cases.push_back({1000, 2, 128, all, all, attention_batch_t::decode_k});
    for (std::size_t index = 0; index != cases.size(); ++index)
        cases[index].value_scale = index % 2   ? attention_value_scale_t::near_one_k
                                   : index % 4 ? attention_value_scale_t::smallest_k
                                               : attention_value_scale_t::largest_k;
    cases.push_back({2, 1, 16, all, all, attention_batch_t::decode_k, attention_value_scale_t::smallest_k});
    return cases;
}

/** Bytes of a tight row of @p width values of @p scalar_type_, sub-byte codes included. */
template <typename scalar_type_>
constexpr std::size_t attention_row_bytes(std::size_t width) noexcept {
    return width / nk::dimensions_per_value<scalar_type_>() * sizeof(scalar_type_);
}

/** Packs every segment through @p pack_fn in two task windows, the later one first so neither may
 *  rely on the other, that one clipped from past the grid. */
template <typename backend_type_, typename pack_kernel_type_, typename scalar_vector_type_, typename scales_type_,
          typename packed_vector_type_>
void pack_attention_in_two_windows(backend_type_ &backend, pack_kernel_type_ pack_fn, scalar_vector_type_ const &keys,
                                   scalar_vector_type_ const &values, scales_type_ &key_scales,
                                   scales_type_ &value_scales, attention_segments<backend_type_> const &segments,
                                   attention_layout_t const &layout, packed_vector_type_ &key_value_packed) {
    using scalar_t = typename scalar_vector_type_::value_type;
    std::size_t const stride = attention_row_bytes<scalar_t>(layout.key_value_width());
    std::size_t const tasks = segments.count() * layout.key_value_head_count;
    std::size_t const windows[2][2] = {{1, tasks + 7}, {0, 1}};
    nk_u32_t const *key_lengths = nullptr;
    for (std::size_t segment = 0; segment != segments.count(); ++segment)
        if (segments.key_offsets[segment + 1] - segments.key_offsets[segment] != segments.lengths[segment]) {
            key_lengths = segments.lengths.values_data();
            break;
        }
    for (auto const &window : windows)
        backend.call(pack_fn, layout.key_value_head_count, layout.depth, segments.key_offsets.values_data(),
                     key_lengths, segments.count(), key_scales.operand(keys.raw_values_data()), stride,
                     value_scales.operand(values.raw_values_data()), stride, key_value_packed.raw_values_data(),
                     window[0], window[1]);
}

/** Keys of one segment that one query row sees, from @c begin up to @c end. */
struct attention_key_range_t {
    std::size_t begin, end;
};

/** The keys of a segment of @p query_count queries aligned to the end of its @p key_count keys that
 *  query @p row sees, @p keys_before and @p keys_after around its position, or an empty range. */
inline attention_key_range_t attention_visible_keys(std::size_t row, std::size_t query_count, std::size_t key_count,
                                                    std::size_t keys_before, std::size_t keys_after) noexcept {
    // No position is more than every query and key away from another, so wider bands reach all keys
    std::size_t const reach = query_count + key_count;
    std::int64_t const position = static_cast<std::int64_t>(row + key_count) - static_cast<std::int64_t>(query_count);
    std::int64_t const before = static_cast<std::int64_t>(nk::min_of(keys_before, reach)),
                       after = static_cast<std::int64_t>(nk::min_of(keys_after, reach)),
                       length = static_cast<std::int64_t>(key_count);
    return {static_cast<std::size_t>(std::clamp<std::int64_t>(position - before, 0, length)),
            static_cast<std::size_t>(std::clamp<std::int64_t>(position + after + 1, 0, length))};
}

/** Attention and its gradients in F64 over dense rows: the output and natural log-sum-exp a forward
 *  pass hands its backward, −∞ for rows that see no keys, the query, key and value gradients of an
 *  output gradient, and the sums of the absolute values of each gradient's terms, which scale its
 *  rounding even where the terms cancel, as dP − D does for a row of one key. */
struct attention_gradients_t {
    nk::vector<nk_f64_t> output, log_sum_exp, query_gradient, key_gradient, value_gradient;
    nk::vector<nk_f64_t> query_magnitude, key_magnitude, value_magnitude;
};

/** Computes @c attention_gradients_t into @p gradients one row at a time, straight from the
 *  definition, sizing and resetting every member first; an empty @p output_gradient leaves the
 *  gradients zero and computes the forward pass alone. */
template <typename backend_type_>
void reference_attention_gradients(nk::matrix_view<nk_f64_t> queries, nk::matrix_view<nk_f64_t> keys,
                                   nk::matrix_view<nk_f64_t> values, nk::matrix_view<nk_f64_t> output_gradient,
                                   attention_segments<backend_type_> const &segments, attention_layout_t const &layout,
                                   std::size_t keys_before, std::size_t keys_after, attention_gradients_t &gradients) {
    std::size_t const depth = layout.depth, group = layout.head_count / layout.key_value_head_count;
    std::size_t const query_count = queries.numel(), key_count = keys.numel();
    for (nk::vector<nk_f64_t> *member : {&gradients.output, &gradients.query_gradient, &gradients.query_magnitude})
        resize_vector(*member, query_count), std::memset(member->values_data(), 0, member->size_bytes());
    for (nk::vector<nk_f64_t> *member :
         {&gradients.key_gradient, &gradients.value_gradient, &gradients.key_magnitude, &gradients.value_magnitude})
        resize_vector(*member, key_count), std::memset(member->values_data(), 0, member->size_bytes());
    resize_vector(gradients.log_sum_exp, segments.query_tokens() * layout.head_count);
    std::fill_n(gradients.log_sum_exp.values_data(), gradients.log_sum_exp.size(),
                -std::numeric_limits<nk_f64_t>::infinity());
    std::array const query_shape {queries.extent(0), layout.head_count, depth};
    std::array const key_shape {keys.extent(0), layout.key_value_head_count, depth};
    nk::tensor_span<nk_f64_t, 3> const outputs {gradients.output.data(), query_shape},
        query_gradient {gradients.query_gradient.data(), query_shape},
        key_gradient {gradients.key_gradient.data(), key_shape},
        value_gradient {gradients.value_gradient.data(), key_shape},
        query_magnitude {gradients.query_magnitude.data(), query_shape},
        key_magnitude {gradients.key_magnitude.data(), key_shape},
        value_magnitude {gradients.value_magnitude.data(), key_shape};
    nk::matrix_span<nk_f64_t> const log_sum_exp {gradients.log_sum_exp.data(), segments.query_tokens(),
                                                 layout.head_count};
    struct dot_t {
        nk_f64_t sum, magnitude;
    };
    auto const dot = [](nk::vector_view<nk_f64_t> a, nk::vector_view<nk_f64_t> b) {
        dot_t products {0, 0};
        for (std::size_t channel = 0; channel < a.size(); channel++)
            products.sum += a[channel] * b[channel], products.magnitude += std::fabs(a[channel] * b[channel]);
        return products;
    };
    std::vector<nk_f64_t> weights;
    for (std::size_t segment = 0; segment < segments.count(); segment++)
        for (std::size_t head = 0; head < layout.head_count; head++)
            for (std::size_t row = 0; row < segments.queries(segment); row++) {
                auto const [key_begin, key_end] = attention_visible_keys(
                    row, segments.queries(segment), segments.lengths[segment], keys_before, keys_after);
                if (key_begin == key_end) continue;
                std::size_t const token = segments.query_offsets[segment] + row,
                                  first_key = segments.key_offsets[segment] + key_begin;
                std::size_t const key_head = head / group, key_column = key_head * depth;
                nk::range_t const query_channels(head * depth, head * depth + depth),
                    key_channels(key_column, key_column + depth);
                nk::vector_view<nk_f64_t> const query =
                    queries.operator[](token, query_channels, nk::slice).as_vector();
                nk::vector_span<nk_f64_t> const output = outputs.operator[](token, head, nk::slice).as_vector();

                weights.resize(key_end - key_begin);
                for (std::size_t key = 0; key < weights.size(); key++)
                    weights[key] =
                        layout.scale *
                        dot(query, keys.operator[](first_key + key, key_channels, nk::slice).as_vector()).sum;
                nk_f64_t const maximum = *std::max_element(weights.begin(), weights.end());
                nk_f64_t sum = 0;
                for (nk_f64_t &weight : weights) weight = std::exp(weight - maximum), sum += weight;
                log_sum_exp.operator[](token, head) = maximum + std::log(sum);
                for (std::size_t key = 0; key < weights.size(); key++) {
                    weights[key] /= sum;
                    nk::vector_view<nk_f64_t> const value =
                        values.operator[](first_key + key, key_channels, nk::slice).as_vector();
                    for (std::size_t channel = 0; channel < depth; channel++)
                        output[channel] += weights[key] * value[channel];
                }

                // A forward-only call passes no output gradient
                if (output_gradient.empty()) continue;
                nk::vector_view<nk_f64_t> const gradient =
                    output_gradient.operator[](token, query_channels, nk::slice).as_vector();
                dot_t const output_products = dot(gradient, output);
                for (std::size_t key = 0; key < weights.size(); key++) {
                    nk::vector_view<nk_f64_t> const key_row =
                        keys.operator[](first_key + key, key_channels, nk::slice).as_vector();
                    dot_t const value_products = dot(
                        gradient, values.operator[](first_key + key, key_channels, nk::slice).as_vector());
                    nk_f64_t const score_gradient = weights[key] * (value_products.sum - output_products.sum) *
                                                    layout.scale;
                    nk_f64_t const score_magnitude = weights[key] *
                                                     (value_products.magnitude + output_products.magnitude) *
                                                     layout.scale;
                    for (std::size_t channel = 0; channel < depth; channel++) {
                        nk_f64_t const key_element = key_row[channel];
                        query_gradient.operator[](token, head, channel) += score_gradient * key_element;
                        key_gradient.operator[](first_key + key, key_head, channel) += score_gradient * query[channel];
                        value_gradient.operator[](first_key + key, key_head, channel) += weights[key] *
                                                                                         gradient[channel];
                        query_magnitude.operator[](token, head, channel) += score_magnitude * std::fabs(key_element);
                        key_magnitude.operator[](first_key + key, key_head, channel) += score_magnitude *
                                                                                        std::fabs(query[channel]);
                        value_magnitude.operator[](first_key + key, key_head, channel) += weights[key] *
                                                                                          std::fabs(gradient[channel]);
                    }
                }
            }
}

#pragma endregion Operands

#pragma region Block Scales

template <typename scalar_type_>
struct cref_of_ {
    struct none {};
    using type = none;
};

template <typename scalar_type_>
    requires(nk::a_block_scaled_dtype<scalar_type_>)
struct cref_of_<scalar_type_> {
    using type = typename scalar_type_::cref_t;
};

/** Bytes a padded row stride adds: 16, or a whole block of codes when that is more, keeping scale
 *  rows a whole number of blocks apart. */
template <typename scalar_type_>
constexpr std::size_t stride_padding_v = nk::max_of<std::size_t>(
    16, nk_block_scaled_format_of_dtype(scalar_type_::dtype()).block_bytes);

/** Bytes an odd row stride adds: one value, or a whole block of codes for block-scaled formats. */
template <typename scalar_type_>
constexpr std::size_t stride_step_v =
    nk_block_scaled_format_of_dtype(scalar_type_::dtype()).block_bytes
        ? nk_block_scaled_format_of_dtype(scalar_type_::dtype()).block_bytes
        : sizeof(typename nk::type_for<nk_block_scaled_format_of_dtype(scalar_type_::dtype()).element_dtype>::type);

/** The scales of one operand in @p backend_type_'s memory: one byte per block of each row, rows
 *  @c stride / block_bytes apart, using finite nonzero UE4M3 scales or UE8M0 powers of two within
 *  three binades of one, plus for NVFP4 one non-unit tensor scale. @c operand wraps codes into what
 *  kernels take: codes for plain dtypes, else a reference to them and these scales. */
template <typename scalar_type_, typename backend_type_>
struct operand_scales {
    static constexpr nk_block_scaled_format_t format = nk_block_scaled_format_of_dtype(scalar_type_::dtype());
    using scale_t = typename nk::type_for<format.block_size ? format.scale_dtype : nk_u8_k>::type;
    using blocks_t = nk::tensor<scale_t, typename backend_type_::template allocator<scale_t>, 2>;

    using cref_t = typename cref_of_<scalar_type_>::type;

    /** What a kernel takes for codes of @p codes_pointer_type_: the codes, or a reference to them
     *  and these scales. */
    template <typename codes_pointer_type_>
    using operand_t = std::conditional_t<format.block_size != 0, cref_t const *, codes_pointer_type_>;

    blocks_t blocks;
    backend_vector<f32_t, backend_type_> tensor_scale;
    std::size_t scale_stride = 0;
    cref_t reference {};

    /** The kernel operand for @p codes, valid until the next call. */
    template <typename codes_pointer_type_>
    operand_t<codes_pointer_type_> operand(codes_pointer_type_ codes) noexcept {
        if constexpr (!format.block_size) return codes;
        else {
            reference = cref_for(codes);
            return &reference;
        }
    }

    /** The rows of @p codes, @p stride bytes apart, as the reference reads them with these
     *  scales. */
    template <typename element_type_>
    std::conditional_t<format.block_size != 0, nk::block_scaled_matrix_view<scalar_type_>,
                       nk::matrix_view<scalar_type_>>
    view(element_type_ const *codes, std::size_t rows, std::size_t depth, std::size_t stride) const noexcept {
        if constexpr (format.block_size) return {cref_for(codes), rows, depth, stride};
        else
            return {codes, std::array {rows, depth},
                    std::array<std::ptrdiff_t, 2> {static_cast<std::ptrdiff_t>(stride), sizeof(scalar_type_)}};
    }

    /** The reference to @p codes and these scales. */
    template <typename codes_pointer_type_>
    cref_t cref_for(codes_pointer_type_ codes) const noexcept {
        cref_t result {};
        result.elements = reinterpret_cast<typename scalar_type_::element_t::raw_t const *>(codes);
        result.scales = reinterpret_cast<typename scalar_type_::scale_t::raw_t const *>(blocks.data());
        if constexpr (format.tensor_scale_dtype == nk_f32_k) result.tensor_scale = tensor_scale.raw_values_data();
        return result;
    }
};

/** Scales for @p rows rows of @p depth dimensions whose codes lie @p stride bytes apart, UE8M0 ones
 *  within @p exponent_limit binades of two to the power of @p exponent_center. */
template <typename scalar_type_, typename backend_type_>
operand_scales<scalar_type_, backend_type_> random_scales(backend_type_ &backend, split_mix_generator_t &generator,
                                                          std::size_t rows, std::size_t depth, std::size_t stride,
                                                          float tensor_scale, int exponent_limit = 3,
                                                          int exponent_center = 0) {
    using operand_t = operand_scales<scalar_type_, backend_type_>;
    using scale_t = typename operand_t::scale_t;
    operand_t operand;
    if constexpr (operand_t::format.block_size) {
        std::size_t const blocks = depth / operand_t::format.block_size,
                          scale_stride = stride / operand_t::format.block_bytes;
        operand.scale_stride = scale_stride;
        auto [scales, status] = operand_t::blocks_t::zeros({rows, scale_stride}, allocator_of<scale_t>(backend));
        if (nk::failed(status)) std::abort();
        operand.blocks = std::move(scales);
        std::uniform_int_distribution<int> exponents(exponent_center - exponent_limit,
                                                     exponent_center + exponent_limit),
            finite_scales(std::numeric_limits<scale_t>::denorm_min().raw_, scale_t::finite_max().raw_);
        for (std::size_t row = 0; row != rows; ++row)
            for (std::size_t block = 0; block != blocks; ++block) {
                if constexpr (operand_t::format.scale_dtype == nk_ue4m3_k)
                    operand.blocks.operator[](row, block) = scale_t::from_raw(finite_scales(generator));
                else operand.blocks.operator[](row, block) = narrow<scale_t>(std::ldexp(1.0f, exponents(generator)));
            }
        if constexpr (operand_t::format.tensor_scale_dtype == nk_f32_k) {
            operand.tensor_scale = make_vector<f32_t>(backend, 1);
            operand.tensor_scale[0] = f32_t(tensor_scale);
        }
    }
    return operand;
}

/** Rewrites the first block of @p rows rows of @p codes, @p stride_values values apart, into equal
 *  halves, but the last @p cancelling_rows rows into opposite halves under a 2²⁹ scale, at the edge
 *  of a 32-binade row beside three-binade blocks, or under UE4M3's largest, 448. Its products with
 *  any equal-halved block then sum to exactly zero, however large they are. */
template <typename scalar_type_, typename codes_vector_type_, typename scales_type_>
void fill_cancelling_blocks(codes_vector_type_ &codes, scales_type_ &scales, std::size_t rows,
                            std::size_t stride_values, std::size_t cancelling_rows) {
    constexpr nk_block_scaled_format_t format = nk_block_scaled_format_of_dtype(scalar_type_::dtype());
    using scalar_t = typename nk::type_for<format.element_dtype>::type;
    std::size_t const half = format.block_size / 2;
    std::array<double, format.block_size> block {};
    for (std::size_t row = 0; row != rows; ++row) {
        scalar_t *first = codes.values_data() + row * stride_values;
        bool const cancelling = row + cancelling_rows >= rows;
        decode_values(first, half, block.data());
        for (std::size_t index = 0; index != half; ++index)
            block[half + index] = cancelling ? -block[index] : block[index];
        encode_values(block.data(), 2 * half, first);
        if (cancelling) scales.blocks.operator[](row, 0) = narrow<typename scales_type_::scale_t>(0x1p29f);
    }
}

#pragma endregion Block Scales

#pragma region Reference Oracles

/** Σᵢ aᵢ · bᵢ over row @p row of A and row @p column of B in @p result_type_, non-finite terms
 *  summed apart in F64, so a finite partial sum past the range neither flips an infinity's sign
 *  nor hides a NaN. */
template <typename result_type_, typename in_type_>
result_type_ dot_rows_reference(nk::matrix_view<in_type_> a, std::size_t row, nk::matrix_view<in_type_> b,
                                std::size_t column) noexcept {
    auto const left = a.row(row).as_vector(), right = b.row(column).as_vector();
    auto const *x_values = left.data(), *y_values = right.data();
    result_type_ sum {};
    constexpr bool real_with_specials = nk::a_nan_capable_dtype<in_type_> && !nk::is_complex_dtype<in_type_>();
    [[maybe_unused]] double non_finite_sum = 0;
    for (std::size_t i = 0; i < left.size_values(); ++i) {
        auto const x = x_values[i], y = y_values[i];
        if constexpr (real_with_specials)
            if (!x.is_finite() || !y.is_finite()) {
                non_finite_sum += to_double(x) * to_double(y);
                continue;
            }
        sum = fma_reference(x, y, sum);
    }
    if constexpr (real_with_specials)
        if (non_finite_sum != 0) return widen<result_type_>(f64_t(non_finite_sum));
    return sum;
}

/** Σᵢ aᵢ · bᵢ over block-scaled rows, each element multiplied by its block's scale and the
 *  operand's tensor scale, a missing one reading as 1, before they are multiplied and summed. */
template <typename result_type_, typename in_type_>
result_type_ dot_rows_reference(nk::block_scaled_matrix_view<in_type_> a, std::size_t row,
                                nk::block_scaled_matrix_view<in_type_> b, std::size_t column) noexcept {
    auto const left = a.row(row), right = b.row(column);
    result_type_ sum {};
    for (std::size_t i = 0; i < a.columns(); ++i)
        sum = fma_reference(reference_for<in_type_>(block_scaled_value_at<in_type_>(left, i)),
                            reference_for<in_type_>(block_scaled_value_at<in_type_>(right, i)), sum);
    return sum;
}

/**
 *  @brief Unpacked GEMM in @p result_type_: C = A × Bᵀ, row-major A and B, as BLAS computes it with
 *      @c CblasNoTrans for A and @c CblasTrans for B.
 *  @param[in] a Row-major matrix A of shape @b [rows,depth], plain or block-scaled
 *  @param[in] b Row-major matrix B of shape @b [columns,depth], accessed as Bᵀ
 *  @param[out] c Row-major output matrix C of shape @b [rows,columns]
 *
 *  The scales of a block-scaled row sit at its code stride divided by the format's block bytes.
 *  Elements are multiplied by their block's scale and the operand's tensor scale, a missing one
 *  reading as 1, before they are multiplied and summed.
 */
template <typename matrix_type_, typename result_type_>
void dots_reference(matrix_type_ a, matrix_type_ b, nk::matrix_span<result_type_> c) noexcept {
    for (std::size_t row = 0; row < c.extent(0); ++row)
        for (std::size_t column = 0; column < c.extent(1); ++column)
            c.operator[](row, column) = dot_rows_reference<result_type_>(a, row, b, column);
}

/** @c dots_reference conjugating B: C = A × Bᴴ, the Hermitian inner product of
 *  <tt>cblas_{c,z}gemm</tt> with @c CblasConjTrans, identical to @c dots_reference for real types. */
template <typename in_type_, typename result_type_>
void dots_conjugated_reference(nk::matrix_view<in_type_> a, nk::matrix_view<in_type_> b,
                               nk::matrix_span<result_type_> c) noexcept {
    for (std::size_t row = 0; row < c.extent(0); ++row)
        for (std::size_t column = 0; column < c.extent(1); ++column) {
            result_type_ sum {};
            for (std::size_t i = 0; i < a.extent(1); ++i)
                sum = fcma_reference(b.operator[](column, i), a.operator[](row, i), sum);
            c.operator[](row, column) = sum;
        }
}

/** Rows @p rows_begin to @p rows_end, clamped to the vectors of A, of C = A × Aᵀ in
 *  @p result_type_, every column of each, through @c dot_rows_reference. */
template <typename matrix_type_, typename result_type_>
void dots_symmetric_reference(matrix_type_ a, nk::matrix_span<result_type_> c, std::size_t rows_begin,
                              std::size_t rows_end) noexcept {
    rows_end = nk::min_of(rows_end, c.extent(0));
    for (std::size_t row = rows_begin; row < rows_end; ++row)
        for (std::size_t column = 0; column < c.extent(1); ++column)
            c.operator[](row, column) = dot_rows_reference<result_type_>(a, row, a, column);
}

/** Hamming distances of every row of A to every row of B, as exact bit counts, |A ⊕ B|; A passed
 *  as B gives the symmetric case. */
template <typename in_type_>
void hammings_reference(nk::matrix_view<in_type_> a, nk::matrix_view<in_type_> b,
                        nk::matrix_span<typename in_type_::hamming_output_t> c) noexcept {
    using result_t = typename in_type_::hamming_output_t;
    for (std::size_t row = 0; row < c.extent(0); ++row) {
        auto const left = a.row(row).as_vector();
        for (std::size_t column = 0; column < c.extent(1); ++column) {
            auto const right = b.row(column).as_vector();
            auto const *x_values = left.raw_values_data(), *y_values = right.raw_values_data();
            typename result_t::raw_t distance = 0;
            for (std::size_t i = 0; i < left.size_values(); ++i)
                distance += std::popcount(static_cast<unsigned>(x_values[i] ^ y_values[i]));
            c.operator[](row, column) = result_t::from_raw(distance);
        }
    }
}

/** Jaccard distances of every row of A to every row of B, 1 − |A ∩ B| / |A ∪ B|, 0 for an empty
 *  union; A passed as B gives the symmetric case. */
template <typename in_type_>
void jaccards_reference(nk::matrix_view<in_type_> a, nk::matrix_view<in_type_> b,
                        nk::matrix_span<typename in_type_::jaccard_output_t> c) noexcept {
    using result_t = typename in_type_::jaccard_output_t;
    using raw_t = typename result_t::raw_t;
    for (std::size_t row = 0; row < c.extent(0); ++row) {
        auto const left = a.row(row).as_vector();
        for (std::size_t column = 0; column < c.extent(1); ++column) {
            auto const right = b.row(column).as_vector();
            auto const *x_values = left.raw_values_data(), *y_values = right.raw_values_data();
            unsigned intersection = 0, united = 0;
            for (std::size_t i = 0; i < left.size_values(); ++i) {
                auto const x = x_values[i], y = y_values[i];
                intersection += std::popcount(static_cast<unsigned>(x & y));
                united += std::popcount(static_cast<unsigned>(x | y));
            }
            c.operator[](
                row, column) = result_t::from_raw(united ? raw_t(1) - raw_t(intersection) / raw_t(united) : raw_t(0));
        }
    }
}

#pragma endregion Reference Oracles

#pragma region Dots

/** Row strides of one dots case: the tightest the backend takes, or every operand padded past its
 *  row. */
enum class dots_strides_t {

    /** A and vectors at the backend's row stride, B and C exactly one row. */
    tight_k,

    /** A and vectors 16 bytes past it, B one value past its row and off 16 bytes, C three results
     *  past. */
    padded_k,
};

/** The values one dots case multiplies. */
enum class dots_values_t {

    /** Drawn from the configured distribution. */
    random_k,

    /** F64 halves cancelling to ~2⁻³³ of Σ|a · b|, which plain F64 accumulation visibly misses. */
    ill_conditioned_k,

    /** Drawn from the configured distribution, with special F64 values no backend may lose: A's
     *  rows lead with +Inf, NaN, and +Inf against a later -Inf, and a fourth row of two 2¹⁰²³
     *  overflows; B's columns lead with 0 and -1, and its last one with NaN. */
    non_finite_k,

    /** Every A value at the type's largest finite value and every B value at its lowest, so each
     *  product takes the largest code against the most negative one. */
    largest_k,
};

/** The block scales of one dots case, which only block-scaled types read. */
enum class dots_scales_t {

    /** Scales of A near 1.5 and of B near 0.75, within 2³ of them. */
    near_one_k,

    /** UE8M0 scales of A near 2¹⁰⁰ and of B near 2⁻¹⁰⁰, so each operand leaves F32 range while
     *  products stay near one, and a first row spanning every finite exponent, so its outputs take
     *  the exact path; NVFP4 tensor scales near 2⁻⁷⁰ instead, whose product is an F32 subnormal. */
    wide_k,
};

inline std::string_view format_as(dots_strides_t strides) noexcept {
    return strides == dots_strides_t::tight_k ? "tight" : "padded";
}

inline std::string_view format_as(dots_values_t values) noexcept {
    constexpr std::string_view names[] = {"random", "ill-conditioned", "non-finite", "largest"};
    return names[static_cast<std::size_t>(values)];
}

inline std::string_view format_as(dots_scales_t scales) noexcept {
    return scales == dots_scales_t::near_one_k ? "near-one" : "wide";
}

/** One case: C shaped @b [rows,columns] equals A shaped @b [rows,depth] times B transposed,
 *  shaped @b [columns,depth]. */
struct dots_packed_case_t {

    /** Rows of A and C. */
    std::size_t rows;

    /** Rows of B and columns of C. */
    std::size_t columns;

    /** Dimensions per row, rounded up to whole values before use. */
    std::size_t depth;

    /** Tight or padded row strides. */
    dots_strides_t strides;

    /** The values A and B hold. */
    dots_values_t values;

    /** The block scales of A and B. */
    dots_scales_t scales = dots_scales_t::near_one_k;

    /** The special-values sweep case placed by @c place_dots_special, if any. */
    std::optional<special_case_t> special {};
};

/** The row a failed dots case prints, like "17×33×65, padded, random, near-one". */
inline std::string format_as(dots_packed_case_t const &test_case) {
    std::string row = fmt::format("{}×{}×{}, {}, {}, {}", test_case.rows, test_case.columns, test_case.depth,
                                  test_case.strides, test_case.values, test_case.scales);
    if (test_case.special) fmt::format_to(std::back_inserter(row), ", {}", *test_case.special);
    return row;
}

/** The configured shape, single cells, odd edges, exact tiles, a deep reduction, an
 *  ill-conditioned F64 product, and for the real float dtypes the special-values sweep over two
 *  rows by five columns, of full vectors or a tail past them. */
template <typename scalar_type_>
std::vector<dots_packed_case_t> dots_packed_cases() {
    dots_strides_t const tight = dots_strides_t::tight_k, padded = dots_strides_t::padded_k;
    dots_values_t const random = dots_values_t::random_k;
    std::vector<dots_packed_case_t> cases {
        {test_run.settings.matrix_height, test_run.settings.matrix_width, test_run.settings.matrix_depth, tight,
         random},
        {1, 1, 1, tight, random},
        {1, 7, 3, tight, random},
        {17, 33, 65, tight, random},
        {17, 33, 65, padded, random},
        // A full and a partial 32-row block, a column pair, a lone column tile and a column edge,
        // over no depth and over some
        {49, 51, 0, padded, random},
        {49, 51, 64, padded, random},
        {128, 128, 64, tight, random},
        {257, 129, 300, tight, random},
        {257, 129, 300, padded, random},
        {33, 100, 4096, tight, random},
        {48, 100, 1536, tight, random},
        // A short A over two column tiles, whose deep products device tiers split into depth slices
        {64, 256, 2048, tight, random},
        // Two depth panels and a tail with a three-row last block, then two rows with a depth tail,
        // both with a column remainder
        {67, 101, 4099, padded, random},
        {2, 9, 9, padded, random},
    };
    if constexpr (std::numeric_limits<scalar_type_>::max_exponent >= f64_t::max_exponent()) {
        cases.push_back({32, 48, 1536, tight, dots_values_t::ill_conditioned_k});
        cases.push_back({32, 48, 1536, padded, dots_values_t::non_finite_k});
    }
    if constexpr (nk_block_scaled_format_of_dtype(scalar_type_::dtype()).block_size != 0) {
        cases.push_back({48, 100, 8192, padded, random, dots_scales_t::wide_k});
        cases.push_back({1, 1, 1, tight, dots_values_t::largest_k});
    }
    if constexpr (holds_special_values<scalar_type_>())
        for (special_case_t const &sweep : special_cases())
            cases.push_back({2, 5, special_width(sweep), padded, random, dots_scales_t::near_one_k, sweep});
    return cases;
}

/** Places sweep case @p sweep through @c place_special in A of @p rows rows or B of @p columns,
 *  whichever its index picks, rows @p a_stride_values and @p b_stride_values apart: a masked value
 *  lands in B's stride padding and a padded one in A's, as neither operand has rows past the call.
 *  Returns whether the type holds the value. */
template <typename vector_type_>
bool place_dots_special(special_case_t const &sweep, vector_type_ &a, std::size_t a_stride_values, std::size_t rows,
                        vector_type_ &b, std::size_t b_stride_values, std::size_t columns, std::size_t depth) {
    bool const masked = sweep.position == special_position_t::masked_k;
    bool const in_b = masked || (sweep.position != special_position_t::padded_k && sweep.index % 2);
    special_case_t placed = sweep;
    if (masked) placed.position = special_position_t::padded_k;
    return in_b ? place_special(placed, b, columns, depth, b_stride_values)
                : place_special(placed, a, rows, depth, a_stride_values);
}

/** Fills A and B so every product cancels: B repeats its first half, A negates its first half up to
 *  a 2⁻³³ nudge. */
template <typename generator_type_>
void fill_ill_conditioned_f64(generator_type_ &generator, nk::matrix_span<f64_t> first, nk::matrix_span<f64_t> second) {
    std::size_t const rows = first.extent(0), columns = second.extent(0), depth = first.extent(1);
    std::uniform_real_distribution<double> unit(-1.0, 1.0);
    std::size_t const half = depth / 2;
    for (std::size_t row = 0; row < rows; row++) {
        auto values = first.row(row);
        for (std::size_t index = 0; index < half; index++) {
            values[index] = f64_t(unit(generator));
            double const value = to_double(values[index]);
            values[half + index] = f64_t(-value + value * 0x1p-33 * unit(generator));
        }
    }
    for (std::size_t row = 0; row < columns; row++) {
        auto values = second.row(row);
        for (std::size_t index = 0; index < half; index++)
            values[index] = values[half + index] = f64_t(unit(generator));
    }
}

/** Places the special F64 values no backend may lose: A's rows lead with +Inf, NaN, and +Inf
 *  against a later -Inf, and a fourth row of two 2¹⁰²³ overflows; B's columns lead with 0 and -1,
 *  and its last one with NaN. */
inline void fill_non_finite_f64(nk::matrix_span<f64_t> a, nk::matrix_span<f64_t> b) {
    std::size_t const columns = b.extent(0), depth = a.extent(1);
    a.operator[](0, 0) = f64_t::positive_infinity();
    a.operator[](1, 0) = f64_t::quiet_nan();
    a.operator[](2, 0) = f64_t::positive_infinity();
    a.operator[](2, depth / 2) = f64_t::negative_infinity();
    std::fill_n(a.row(3).data(), depth, f64_t(0.0));
    a.operator[](3, 0) = a.operator[](3, depth / 2) = f64_t(0x1p1023);
    for (std::size_t column = 0; column < columns; ++column) {
        b.operator[](column, 0) = f64_t(column == 0 ? 0.0 : column == 1 ? -1.0 : 1.0);
        b.operator[](column, depth / 2) = f64_t::one();
    }
    b.operator[](columns - 1, 0) = f64_t::quiet_nan();
}

/** Packs B of one @c test_dots_packed case from its transpose, rows of @p columns plus 3 values
 *  and one odd byte apart, in two column windows, and expects the pack to read back B's shape, to
 *  multiply A within the dots bound of @p c_reference, and to carry norms whose angulars stay
 *  within their bound of those of @p b_packed, the plain pack, which a device pack matches byte
 *  for byte. A @p special sweep case expects the products of the plain pack instead, special
 *  values included: @p c_plain, rows @p c_plain_stride_values apart. */
template <typename scalar_type_, typename backend_type_, typename pack_size_kernel_type_, typename dots_kernel_type_,
          typename packed_shape_kernel_type_, typename pack_transposed_kernel_type_, typename angulars_kernel_type_,
          typename vector_type_, typename packed_type_, typename reference_type_, typename result_vector_type_>
void expect_dots_pack_transposed(error_stats_t &stats, backend_type_ &backend, pack_size_kernel_type_ packed_size_fn,
                                 dots_kernel_type_ dots_fn, packed_shape_kernel_type_ packed_shape_fn,
                                 pack_transposed_kernel_type_ pack_transposed_fn, angulars_kernel_type_ angulars_fn,
                                 vector_type_ const &a, vector_type_ const &b, packed_type_ const &b_packed,
                                 std::vector<reference_type_> const &c_reference, std::size_t rows, std::size_t columns,
                                 std::size_t depth, std::size_t a_stride, std::size_t b_stride,
                                 special_case_t const *special, result_vector_type_ const &c_plain,
                                 std::size_t c_plain_stride_values) {
    using scalar_t = scalar_type_;
    using result_t = typename scalar_type_::dot_output_t;
    using angular_output_t = typename scalar_type_::angular_output_t;
    std::size_t const transposed_pitch = (columns + 3) * sizeof(scalar_t) + 1,
                      b_stride_values = b_stride / sizeof(scalar_t);
    auto b_transposed = make_vector<nk::byte_t>(backend, depth * transposed_pitch);
    auto packed = make_vector<nk::byte_t>(backend, pack_size_bytes(stats, packed_size_fn, columns, depth));
    auto c = make_vector<result_t>(backend, rows * columns);
    auto angulars = make_vector<angular_output_t>(backend, rows * columns),
         angulars_transposed = make_vector<angular_output_t>(backend, rows * columns);
    fill_canary(packed);
    nk::matrix_view<scalar_t> const source {b.data(), columns, b_stride_values};
    for (std::size_t column = 0; column < columns; ++column)
        for (std::size_t depth_index = 0; depth_index < depth; ++depth_index) {
            scalar_t const value = source.operator[](column, depth_index);
            std::memcpy(b_transposed.raw_values_data() + depth_index * transposed_pitch + column * sizeof(scalar_t),
                        &value, sizeof(scalar_t));
        }
    typename scalar_t::raw_t const *b_source = reinterpret_cast<typename scalar_t::raw_t const *>(
        b_transposed.raw_values_data());
    nk_size_t shape_columns = 0, shape_depth = 0;
    backend.call(pack_transposed_fn, b_source, columns, depth, transposed_pitch, packed.raw_values_data(), 0,
                 columns / 2);
    backend.call(pack_transposed_fn, b_source, columns, depth, transposed_pitch, packed.raw_values_data(), columns / 2,
                 columns);
    backend.call(packed_shape_fn, packed.raw_values_data(), &shape_columns, &shape_depth);
    backend.call(kernel_of(dots_fn), a.raw_values_data(), packed.raw_values_data(), c.raw_values_data(), rows, columns,
                 depth, a_stride, columns * sizeof(result_t), nullptr, 0);
    backend.call(kernel_of(angulars_fn), a.raw_values_data(), b_packed.raw_values_data(), angulars.raw_values_data(),
                 rows, columns, depth, a_stride, columns * sizeof(angular_output_t), nullptr, 0);
    backend.call(kernel_of(angulars_fn), a.raw_values_data(), packed.raw_values_data(),
                 angulars_transposed.raw_values_data(), rows, columns, depth, a_stride,
                 columns * sizeof(angular_output_t), nullptr, 0);
    if (!stats.expect_status(backend.synchronize())) return;
    stats.expect_true(shape_columns == columns && shape_depth == depth,
                      "packed_shape disagrees with the pack from the transpose");
    if constexpr (!std::is_same_v<backend_type_, host_backend_t>)
        stats.expect_true(std::memcmp(packed.raw_values_data(), b_packed.raw_values_data(), packed.size_bytes()) == 0,
                          "the pack from the transpose differs from the pack");
    nk::matrix_view<result_t> const plain_values {c_plain.data(), rows, c_plain_stride_values};
    for (std::size_t index = 0; special && index < rows * columns; ++index) {
        double const plain = to_double(plain_values.operator[](index / columns, index % columns));
        if (special_value_holds(c[index], plain, 0)) continue;
        report_special_failure("transposed-pack dots", *special, index, to_double(c[index]), plain);
        break;
    }
    if (!special)
        for (std::size_t index = 0; index < rows * columns; ++index) stats.accumulate(c[index], c_reference[index]);
    // Angulars sit within [0, 2], so a norm's relative error moves them by at most that, and NaN
    // norms of the sweep's non-finite rows are NaN in both packs
    nk_f64_t const norms_bound = 4 * (depth + 2) * nk_accumulation_error_bound(nk_f32_k);
    for (std::size_t index = 0; index < rows * columns; ++index) {
        double const plain = to_double(angulars[index]), transposed = to_double(angulars_transposed[index]);
        stats.expect_true(std::isnan(plain) ? std::isnan(transposed) : std::fabs(plain - transposed) <= norms_bound,
                          "the pack from the transpose carries different norms from the pack");
    }
}

/** The terms of a BF16 vector whose squares sum 1/8 ulp below FLT_MAX, 256 values apart to meet in
 *  one lane of every CPU and GPU reducer: F32 sums of them in this order round up to +Inf. */
inline constexpr std::array<double, 17> bf16_terms_near_max_k = {
    69 * 0x1p52, 246 * 0x1p52, 2032 * 0x1p52, 0x1.8p50, 0x1.8p50, 0x1.8p50, 0x1.8p50, 0x1.8p50, 0x1.8p50,
    0x1.8p50,    0x1.8p50,     0x1p51,        0x1p51,   0x1p51,   0x1p63,   0x1p63,   0x1p63};

/** Packs by @p pack the vector of @c bf16_terms_near_max_k and the same vector scaled by 2^-63 in
 *  turn, and expects the angular of the other against it within the published bound of 0, as only
 *  finite packed and query norms let it. Four 2^-75, whose squares flush in F32 although their norm
 *  2^-148 does not, against 1, 0, 0, 0 must give 0.5 either way round, and 1 had that norm flushed.
 *  A query of -2^-70, 0, 0, 0 against four 2^-70, both norms subnormal, must give 1.5. A query of
 *  +Inf and 0 against a packed -Inf and 0 must give NaN, as only infinite norms do. */
template <typename backend_type_, typename pack_type_, typename angulars_kernel_type_>
void expect_packed_norm_near_max_bf16(error_stats_t &stats, backend_type_ &backend, pack_type_ pack,
                                      angulars_kernel_type_ angulars_fn) {
    std::size_t const depth = 256 * (bf16_terms_near_max_k.size() - 1) + 1;
    std::size_t const a_stride = backend.row_stride(depth * sizeof(bf16_t));
    backend_vector<bf16_t::angular_output_t, backend_type_> angular = make_vector<bf16_t::angular_output_t>(backend, 1);
    constexpr double scales[][2] = {{0x1p-63, 1}, {1, 0x1p-63}};
    for (auto const &[query_scale, column_scale] : scales) {
        backend_vector<bf16_t, backend_type_> a = make_vector<bf16_t>(backend, a_stride / sizeof(bf16_t)),
                                              b = make_vector<bf16_t>(backend, depth);
        for (std::size_t index = 0; index < depth; ++index) a[index] = b[index] = narrow<bf16_t>(0.0);
        for (std::size_t term = 0; term < bf16_terms_near_max_k.size(); ++term) {
            a[256 * term] = narrow<bf16_t>(bf16_terms_near_max_k[term] * query_scale);
            b[256 * term] = narrow<bf16_t>(bf16_terms_near_max_k[term] * column_scale);
        }
        backend_vector<nk::byte_t, backend_type_> const packed = pack(b, depth);
        backend.call(kernel_of(angulars_fn), a.raw_values_data(), packed.raw_values_data(), angular.raw_values_data(),
                     1, 1, depth, a_stride, sizeof(bf16_t::angular_output_t), nullptr, 0);
        if (!stats.expect_status(backend.synchronize())) return;
        accumulate_spatial<bf16_t, nk_kernel_angular_k>(stats, angular[0], 0.0, 0.0, depth);
    }
    std::size_t const tiny_stride = backend.row_stride(4 * sizeof(bf16_t));
    struct tiny_case_t {
        double query[4], column[4], expected;
    };
    constexpr tiny_case_t cases[] = {{{1, 0, 0, 0}, {0x1p-75, 0x1p-75, 0x1p-75, 0x1p-75}, 0.5},
                                     {{0x1p-75, 0x1p-75, 0x1p-75, 0x1p-75}, {1, 0, 0, 0}, 0.5},
                                     {{-0x1p-70, 0, 0, 0}, {0x1p-70, 0x1p-70, 0x1p-70, 0x1p-70}, 1.5}};
    for (auto const &[query, column, expected] : cases) {
        auto a = make_vector<bf16_t>(backend, tiny_stride / sizeof(bf16_t)), b = make_vector<bf16_t>(backend, 4);
        for (std::size_t index = 0; index < 4; ++index)
            a[index] = narrow<bf16_t>(query[index]), b[index] = narrow<bf16_t>(column[index]);
        backend_vector<nk::byte_t, backend_type_> const packed = pack(b, 4);
        backend.call(kernel_of(angulars_fn), a.raw_values_data(), packed.raw_values_data(), angular.raw_values_data(),
                     1, 1, 4, tiny_stride, sizeof(bf16_t::angular_output_t), nullptr, 0);
        if (!stats.expect_status(backend.synchronize())) return;
        accumulate_spatial<bf16_t, nk_kernel_angular_k>(stats, angular[0], expected, 0.0, 4);
    }
    double const infinity = std::numeric_limits<double>::infinity();
    std::size_t const infinite_stride = backend.row_stride(2 * sizeof(bf16_t));
    backend_vector<bf16_t, backend_type_> a = make_vector<bf16_t>(backend, infinite_stride / sizeof(bf16_t)),
                                          b = make_vector<bf16_t>(backend, 2);
    a[0] = narrow<bf16_t>(infinity), b[0] = narrow<bf16_t>(-infinity), a[1] = b[1] = narrow<bf16_t>(0.0);
    backend_vector<nk::byte_t, backend_type_> const packed = pack(b, 2);
    backend.call(kernel_of(angulars_fn), a.raw_values_data(), packed.raw_values_data(), angular.raw_values_data(), 1, 1,
                 2, infinite_stride, sizeof(bf16_t::angular_output_t), nullptr, 0);
    if (!stats.expect_status(backend.synchronize())) return;
    stats.expect_true(std::isnan(to_double(angular[0])), "a BF16 norm of only infinities and zeros is not infinite");
}

/** @c expect_packed_norm_near_max_bf16 over the plain pack and the pack from the transpose. */
template <typename backend_type_, typename pack_size_kernel_type_, typename pack_kernel_type_,
          typename pack_transposed_kernel_type_, typename angulars_kernel_type_>
void expect_dots_pack_norms_near_max(error_stats_t &stats, backend_type_ &backend,
                                     pack_size_kernel_type_ packed_size_fn, pack_kernel_type_ pack_fn,
                                     pack_transposed_kernel_type_ pack_transposed_fn,
                                     angulars_kernel_type_ angulars_fn) {
    for (bool const transposed : {false, true})
        expect_packed_norm_near_max_bf16(
            stats, backend,
            [&](backend_vector<bf16_t, backend_type_> const &b,
                std::size_t depth) -> backend_vector<nk::byte_t, backend_type_> {
                backend_vector<nk::byte_t, backend_type_> packed = make_vector<nk::byte_t>(
                    backend, pack_size_bytes(stats, packed_size_fn, 1, depth));
                if (transposed)
                    backend.call(pack_transposed_fn, b.raw_values_data(), 1, depth, sizeof(bf16_t),
                                 packed.raw_values_data(), 0, 1);
                else
                    backend.call(pack_fn, b.raw_values_data(), 1, depth, depth * sizeof(bf16_t),
                                 packed.raw_values_data(), 0, 1);
                return packed;
            },
            angulars_fn);
}

/** The block-scale contract of a packed GEMM: packs within their budget per value, an empty dot NaN
 *  under an infinite tensor scale, each block scale reaching only its own block, row and column, a
 *  zero scale zeroing its block, and a NaN scale reaching every dot. */
template <typename scalar_type_, typename backend_type_, typename pack_size_kernel_type_, typename pack_kernel_type_,
          typename dots_kernel_type_>
void expect_dots_block_scales(error_stats_t &stats, backend_type_ &backend, pack_size_kernel_type_ packed_size_fn,
                              pack_kernel_type_ pack_fn, dots_kernel_type_ dots_fn) {
    constexpr nk_block_scaled_format_t format = nk_block_scaled_format_of_dtype(scalar_type_::dtype());
    using scalar_t = typename nk::type_for<format.element_dtype>::type;
    using result_t = typename scalar_type_::dot_output_t;
    using reference_t = bounded_reference_for<scalar_type_, result_t>;
    using scale_t = typename scalar_type_::scale_t;
    std::size_t const dimensions_per_value = nk::dimensions_per_value<scalar_t>();
    {
        // The 64-byte header, then per column its codes at up to 1 byte per sub-byte element and 2
        // per byte element, one scale per block and the 8-byte line, at a depth needing no padding
        constexpr std::size_t columns = 64, depth = 1536;
        constexpr std::size_t code_bytes = scalar_type_::bits_per_dimension() < 8 ? 1 : 2;
        std::size_t const scale_bytes = depth / scalar_type_::dimensions_per_value() *
                                        sizeof(typename scalar_type_::scale_t);
        std::size_t const budget = 64 + columns * (depth * code_bytes + scale_bytes + 8);
        stats.expect_true(pack_size_bytes(stats, packed_size_fn, columns, depth) <= budget,
                          "the pack takes more than its budgeted bytes per value");
    }
    if constexpr (format.tensor_scale_dtype == nk_f32_k) {
        // An empty dot under an infinite tensor scale is 0 × ∞, a NaN no sum of products expresses,
        // the reference's included, so the rule stands in for it; an odd output pitch on the host
        // gives the padding check bytes to watch
        constexpr std::size_t rows = 33, columns = 65, row_bytes = columns * sizeof(result_t);
        constexpr std::size_t pitch = row_bytes + backend_type_::output_padding(0);
        auto codes = make_vector<scalar_t>(backend, nk::dimensions_per_value<scalar_t>());
        auto scales = make_vector<scale_t>(backend, 1);
        auto tensor = make_vector<f32_t>(backend, 1);
        tensor[0] = f32_t(std::numeric_limits<float>::infinity());
        typename scalar_type_::cref_t const first {codes.raw_values_data(), scales.raw_values_data(),
                                                   tensor.raw_values_data()};
        nk::block_scaled_matrix_view<scalar_type_> const a {first, rows, 0, 0}, b {first, columns, 0, 0};
        backend_vector<nk::byte_t, backend_type_> result = make_vector<nk::byte_t>(backend, rows * pitch);
        fill_padding_canary(result, rows, row_bytes, pitch);
        if (!multiply_packed(stats, backend, packed_size_fn, pack_fn, dots_fn, a, b, result, pitch)) return;
        for (std::size_t row = 0; row < rows; ++row)
            for (std::size_t column = 0; column < columns; ++column) {
                result_t value;
                std::memcpy(&value, result.raw_values_data() + row * pitch + column * sizeof(value), sizeof(value));
                stats.expect_true(std::isnan(to_double(value)), "an empty dot loses an infinite tensor scale");
            }
        expect_padding_untouched(stats, result, rows, row_bytes, pitch);
    }
    {
        // Block j of every A row holds j + 1 sixes at even depths against B's threes there and
        // sixes at odd depths. One block of one A row or B column at a time is four times
        // larger, which the codec encodes as the same codes under four times the scale, so the
        // dots pin the scale order, the rows and columns each scale reaches, and that even and
        // odd depths pair alike
        constexpr std::size_t rows = 16, columns = 8, blocks = 8, block_size = scalar_type_::dimensions_per_value();
        constexpr std::size_t depth = blocks * block_size;
        std::size_t const row_bytes = depth / dimensions_per_value * sizeof(scalar_t);
        auto codes = make_vector<scalar_t>(backend, (rows + columns) * depth);
        auto scales = make_vector<scale_t>(backend, (rows + columns) * blocks);
        typename scalar_type_::ref_t target {codes.raw_values_data(), scales.raw_values_data()};
        nk::block_scaled_matrix_view<scalar_type_> const operands {{codes.raw_values_data(), scales.raw_values_data()},
                                                                   rows + columns,
                                                                   depth,
                                                                   row_bytes};
        nk::block_scaled_matrix_view<scalar_type_> const a {operands.cref(), rows, depth, row_bytes},
            b {operands.row(rows), columns, depth, row_bytes};
        auto result = make_vector<result_t>(backend, rows * columns);
        nk::matrix<nk_f32_t> values;
        nk::matrix_span<nk_f32_t> const values_view = resize_matrix(values, rows + columns, depth);
        // The tracked reference is no NumKong dtype, so it lives where the sweep below keeps it
        std::vector<reference_t> expected(rows * columns);
        for (std::size_t row = 0; row < rows + columns; ++row) {
            nk_f32_t *const row_values = values_view.row(row).data();
            for (std::size_t index = 0; index < depth; ++index) {
                std::size_t const block = index / block_size, offset = index % block_size;
                row_values[index] = row >= rows ? (offset % 2 ? 6.0f : 3.0f)
                                                : (offset % 2 == 0 && offset / 2 <= block ? 6.0f : 0.0f);
            }
        }
        for (std::size_t sentinel = 0; sentinel < (rows + columns) * blocks; ++sentinel) {
            std::size_t const owner = sentinel / blocks, sentinel_block = sentinel % blocks;
            std::span<nk_f32_t> const block_values(values_view.row(owner).data() + sentinel_block * block_size,
                                                   block_size);
            for (nk_f32_t &value : block_values) value *= 4;
            block_scaled_encode_reference<scalar_type_>(values.data(), values.numel(), target.elements, target.scales,
                                                        nullptr);
            for (nk_f32_t &value : block_values) value *= 0.25f;
            typename scalar_type_::cref_t const sentinel_row = operands.row(owner);
            stats.expect_true(to_double(scale_t::from_raw(sentinel_row.scales[sentinel_block])) ==
                                  4 * to_double(scale_t::from_raw(sentinel_row.scales[(sentinel_block + 1) % blocks])),
                              "the codec scales a sentinel block by other than four times its neighbor");
            if (!multiply_packed(stats, backend, packed_size_fn, pack_fn, dots_fn, a, b, result,
                                 columns * sizeof(result_t)))
                return;
            dots_reference(a, b, nk::matrix_span<reference_t> {expected.data(), rows, columns});
            stats.error_bound = nk_dot_error_bound(scalar_type_::dtype(), depth);
            for (std::size_t index = 0; index < rows * columns; ++index)
                stats.accumulate(result[index], expected[index]);
        }
    }
    {
        // Blocks at both ends of a deep row, in the first and last depth slices of a split,
        // multiply to sums near ±2²⁰⁰ that cancel to zero, past F32's range in either slice alone
        constexpr std::size_t blocks = 256, block_size = scalar_type_::dimensions_per_value();
        constexpr std::size_t depth = blocks * block_size;
        std::size_t const row_bytes = depth / dimensions_per_value * sizeof(scalar_t);
        auto codes = make_vector<scalar_t>(backend, 2 * depth);
        auto scales = make_vector<scale_t>(backend, 2 * blocks);
        auto tensor = make_vector<f32_t>(backend, 1);
        typename scalar_type_::ref_t target {codes.raw_values_data(), scales.raw_values_data()};
        nk::matrix<nk_f32_t> values;
        nk::matrix_span<nk_f32_t> const values_view = resize_matrix(values, 2, depth);
        std::fill_n(values.data(), values.numel(), 0.0f);
        for (std::size_t row = 0; row != 2; ++row) {
            std::fill_n(values_view.row(row).data(), block_size, 6.0f);
            std::fill_n(values_view.row(row).data() + depth - block_size, block_size, row ? 6.0f : -6.0f);
        }
        block_scaled_encode_reference<scalar_type_>(values.data(), values.numel(), target.elements, target.scales,
                                                    nullptr);
        // Every UE8M0 block takes the end blocks' scale times 2¹⁰⁰, so no spread sends the row to
        // an exact path, and NVFP4's tensor scale raises everything as much
        tensor[0] = f32_t(format.tensor_scale_dtype == nk_f32_k ? 0x1p100f : 1.0f);
        if constexpr (format.scale_dtype == nk_ue8m0_k) {
            nk_ue8m0_t *const exponents = scales.raw_values_data();
            for (std::size_t row = 0; row != 2; ++row)
                std::fill_n(exponents + row * blocks, blocks, static_cast<nk_ue8m0_t>(exponents[row * blocks] + 100));
        }
        typename scalar_type_::cref_t first {codes.raw_values_data(), scales.raw_values_data()};
        if constexpr (format.tensor_scale_dtype == nk_f32_k) first.tensor_scale = tensor.raw_values_data();
        nk::block_scaled_matrix_view<scalar_type_> const operands {first, 2, depth, row_bytes};
        nk::block_scaled_matrix_view<scalar_type_> const a {operands.row(0), 1, depth, row_bytes},
            b {operands.row(1), 1, depth, row_bytes};
        auto packed = make_vector<nk::byte_t>(backend, pack_size_bytes(stats, packed_size_fn, 1, depth));
        nk_workspace_t const workspace = workspace_of(stats, backend, dots_fn, 1, 1, depth);
        auto scratch = make_vector<nk::byte_t>(backend, workspace.device.fastest_bytes + 1);
        auto result = make_vector<result_t>(backend, 1);
        backend.call(pack_fn, &b.cref(), 1, depth, row_bytes, packed.raw_values_data(), 0, 1);
        backend.call(kernel_of(dots_fn), &a.cref(), packed.raw_values_data(), result.raw_values_data(), 1, 1, depth,
                     row_bytes, sizeof(result_t), scratch.raw_values_data(), workspace.device.fastest_bytes);
        if (!stats.expect_status(backend.synchronize())) return;
        std::vector<reference_t> expected(1);
        dots_reference(a, b, nk::matrix_span<reference_t> {expected.data(), 1, 1});
        stats.error_bound = nk_dot_error_bound(scalar_type_::dtype(), depth);
        stats.accumulate(result[0], expected[0]);
    }
    {
        // A zero block scale zeroes its block, though UE8M0 spells it as the exponent code 0,
        // against B's block under a scale of 256, so a zero decoded as 2⁻¹²⁷ leaves a nonzero dot
        constexpr std::size_t block_size = scalar_type_::dimensions_per_value();
        // Device launchers take codes in 16-byte rows, two NVFP4 blocks, whose second stays zero
        std::size_t const depth = nk::divide_round_up(16 / sizeof(scalar_t) * dimensions_per_value, block_size) *
                                  block_size;
        std::size_t const row_bytes = depth / dimensions_per_value * sizeof(scalar_t);
        auto codes = make_vector<scalar_t>(backend, 2 * depth);
        auto scales = make_vector<scale_t>(backend, 2 * depth / block_size);
        typename scalar_type_::ref_t target {codes.raw_values_data(), scales.raw_values_data()};
        nk::matrix<nk_f32_t> values;
        nk::matrix_span<nk_f32_t> const values_view = resize_matrix(values, 2, depth);
        std::fill_n(values.data(), values.numel(), 0.0f);
        std::fill_n(values_view.row(0).data(), block_size, 6.0f);
        std::fill_n(values_view.row(1).data(), block_size, 6.0f * 256);
        block_scaled_encode_reference<scalar_type_>(values.data(), values.numel(), target.elements, target.scales,
                                                    nullptr);
        scales[0] = scale_t::zero();
        nk::block_scaled_matrix_view<scalar_type_> const operands {{codes.raw_values_data(), scales.raw_values_data()},
                                                                   2,
                                                                   depth,
                                                                   row_bytes};
        nk::block_scaled_matrix_view<scalar_type_> const a {operands.cref(), 1, depth, row_bytes},
            b {operands.row(1), 1, depth, row_bytes};
        auto result = make_vector<result_t>(backend, 1);
        if (!multiply_packed(stats, backend, packed_size_fn, pack_fn, dots_fn, a, b, result, sizeof(result_t))) return;
        std::vector<reference_t> expected(1);
        dots_reference(a, b, nk::matrix_span<reference_t> {expected.data(), 1, 1});
        stats.error_bound = nk_dot_error_bound(scalar_type_::dtype(), depth);
        stats.accumulate(result[0], expected[0]);
    }
    {
        std::size_t const depth = 2 * format.block_size, columns = 3, row_bytes = 2 * format.block_bytes;
        auto codes = make_vector<scalar_t>(backend,
                                           4 * row_bytes / sizeof(scalar_t) * nk::dimensions_per_value<scalar_t>());
        std::memset(codes.raw_values_data(), 0x22, codes.size_bytes());
        auto scales = make_vector<scale_t>(backend, 8);
        auto tensor = make_vector<f32_t>(backend, 1);
        tensor[0] = f32_t(1.0f);
        nk_u8_t *raw_scales = reinterpret_cast<nk_u8_t *>(scales.raw_values_data());
        for (std::size_t index = 0; index < 8; ++index)
            raw_scales[index] = format.scale_dtype == nk_ue8m0_k ? 127 : 0x38;
        raw_scales[0] = format.scale_dtype == nk_ue8m0_k ? 255 : 127;
        typename scalar_type_::cref_t first {};
        first.elements = reinterpret_cast<typename scalar_type_::element_t::raw_t const *>(codes.raw_values_data());
        first.scales = reinterpret_cast<typename scalar_type_::scale_t::raw_t const *>(raw_scales);
        if constexpr (format.tensor_scale_dtype == nk_f32_k) first.tensor_scale = tensor.raw_values_data();
        nk::block_scaled_matrix_view<scalar_type_> const operands {first, 4, depth, row_bytes};
        nk::block_scaled_matrix_view<scalar_type_> const a {operands.row(0), 1, depth, row_bytes},
            b {operands.row(1), columns, depth, row_bytes};
        auto result = make_vector<result_t>(backend, columns);
        if (!multiply_packed(stats, backend, packed_size_fn, pack_fn, dots_fn, a, b, result,
                             columns * sizeof(result_t)))
            return;
        for (std::size_t column = 0; column < columns; ++column)
            stats.expect_true(std::isnan(static_cast<float>(result[column])),
                              "a NaN block scale does not reach the dot");
    }
}

/** BF16 edges of a packed GEMM over eight columns: a NaN and signed infinities reach their dots,
 *  opposing infinities and an infinity times zero give NaN, and zeros give zero; then the norms
 *  of both packs near F32's largest value. */
template <typename backend_type_, typename pack_size_kernel_type_, typename pack_kernel_type_,
          typename dots_kernel_type_, typename... transposed_kernel_types_>
void expect_dots_bf16_edges(error_stats_t &stats, backend_type_ &backend, pack_size_kernel_type_ packed_size_fn,
                            pack_kernel_type_ pack_fn, dots_kernel_type_ dots_fn,
                            transposed_kernel_types_... transposed_kernels) {
    using scalar_t = bf16_t;
    using result_t = bf16_t::dot_output_t;
    // Eight columns, so the eight-column tiles run: a NaN, a +∞ and a −∞ in the depth tail,
    // two finite columns, opposing infinities, an infinity times A's zero, and zeros
    constexpr std::size_t columns = 8, depth = 9, b_stride = depth * sizeof(scalar_t);
    std::size_t const a_stride = backend.row_stride(b_stride);
    constexpr double infinity = std::numeric_limits<double>::infinity();
    constexpr double nan = std::numeric_limits<double>::quiet_NaN();
    constexpr double operands[columns][depth] = {
        {0, 0, 0, 0, 0, 0, 0, 0, nan},
        {0, 0, 0, 0, 0, 0, 0, 0, infinity},
        {0, 0, 0, 0, 0, 0, 0, 0, -infinity},
        {0x1p127, 0x1p127, -0x1p103, -0x1p103},
        {0x1p127, 0x1p127, -0x1p127, -0x1p127, 1},
        {infinity, infinity, -infinity, -infinity},
        {0, 0, 0, 0, 0, 0, 0, infinity},
        {},
    };
    auto a = make_vector<scalar_t>(backend, a_stride / sizeof(scalar_t));
    auto b = make_vector<scalar_t>(backend, columns * depth);
    auto c = make_vector<result_t>(backend, columns);
    auto packed = make_vector<nk::byte_t>(backend, pack_size_bytes(stats, packed_size_fn, columns, depth));
    for (std::size_t index = 0; index < depth; ++index) a[index] = narrow<scalar_t>(index == 7 ? 0.0 : 1.0);
    nk::matrix_span<scalar_t> const inputs {b.data(), columns, depth};
    for (std::size_t column = 0; column < columns; ++column)
        for (std::size_t index = 0; index < depth; ++index)
            inputs.operator[](column, index) = narrow<scalar_t>(operands[column][index]);
    backend.call(pack_fn, b.raw_values_data(), columns, depth, b_stride, packed.raw_values_data(), 0, columns);
    backend.call(kernel_of(dots_fn), a.raw_values_data(), packed.raw_values_data(), c.raw_values_data(), 1, columns,
                 depth, a_stride, columns * sizeof(result_t), nullptr, 0);
    if (!stats.expect_status(backend.synchronize())) return;
    stats.expect_true(std::isnan(to_double(c[0])), "a BF16 NaN does not reach the packed dot");
    stats.expect_true(to_double(c[1]) == infinity && to_double(c[2]) == -infinity,
                      "a BF16 infinity loses its sign in the packed dot");
    stats.expect_true(std::isnan(to_double(c[5])) && std::isnan(to_double(c[6])),
                      "opposing BF16 infinities or an infinity times zero give a number");
    stats.accumulate_bounded(c[7], 0.0, 0.0);
    if constexpr (sizeof...(transposed_kernel_types_) != 0)
        expect_dots_pack_norms_near_max(stats, backend, packed_size_fn, pack_fn, transposed_kernels...);
}

/** One @c test_dots_packed case: packs B whole and in two column windows, which must match byte
 *  for byte and read back B's shape through @p packed_shape_fn, multiplies A against the pack at
 *  every workspace size against @c dots_reference with C's stride padding untouched, and expects
 *  a zeroed pack refused. Given a packer from the transpose and an angulars kernel, also checks
 *  the pack from the transpose through @c expect_dots_pack_transposed. */
template <typename scalar_type_, typename backend_type_, typename pack_size_kernel_type_,
          typename packed_shape_kernel_type_, typename pack_kernel_type_, typename dots_kernel_type_,
          typename... transposed_kernel_types_>
void check_dots_packed_case(error_stats_t &stats, backend_type_ &backend, pack_size_kernel_type_ packed_size_fn,
                            packed_shape_kernel_type_ packed_shape_fn, pack_kernel_type_ pack_fn,
                            dots_kernel_type_ dots_fn, split_mix_generator_t &generator,
                            dots_packed_case_t const &test_case, transposed_kernel_types_... transposed_kernels) {
    static constexpr nk_block_scaled_format_t format = nk_block_scaled_format_of_dtype(scalar_type_::dtype());
    using scalar_t = typename nk::type_for<format.element_dtype>::type;
    using result_t = typename scalar_type_::dot_output_t;
    using reference_t = bounded_reference_for<scalar_type_, result_t>;
    std::size_t const dimensions_per_value = nk::dimensions_per_value<scalar_t>();
    std::size_t const depth_multiple = nk::dimensions_per_value<scalar_type_>();
    std::size_t const rows = test_case.rows, columns = test_case.columns;
    std::size_t const depth = nk::divide_round_up(test_case.depth, depth_multiple) * depth_multiple;
    stats.error_bound = nk_dot_error_bound(scalar_type_::dtype(), depth);
    std::size_t const row_bytes = depth / dimensions_per_value * sizeof(scalar_t);
    bool const padded = test_case.strides == dots_strides_t::padded_k;
    bool const wide = test_case.scales == dots_scales_t::wide_k;
    special_case_t const *const special = test_case.special ? &*test_case.special : nullptr;
    std::size_t const a_stride = backend.row_stride(row_bytes) + (padded ? stride_padding_v<scalar_type_> : 0);
    std::size_t b_stride = row_bytes + (padded ? stride_step_v<scalar_type_> : 0);
    if (padded && b_stride % 16 == 0) b_stride += stride_step_v<scalar_type_>;
    // Sweep outputs are read as typed rows even on CPUs accepting odd byte strides.
    std::size_t const aligned_padding = 3 * sizeof(result_t);
    std::size_t const padding = special ? aligned_padding : backend_type_::output_padding(aligned_padding);
    std::size_t const c_stride = columns * sizeof(result_t) + (padded ? padding : 0);
    std::size_t const a_stride_values = a_stride / sizeof(scalar_t), b_stride_values = b_stride / sizeof(scalar_t);

    auto a = make_vector<scalar_t>(backend, rows * a_stride_values * dimensions_per_value),
         b = make_vector<scalar_t>(backend, columns * b_stride_values * dimensions_per_value);
    auto c = make_vector<result_t>(backend, nk::divide_round_up(rows * c_stride, sizeof(result_t)));
    std::size_t const packed_bytes = pack_size_bytes(stats, packed_size_fn, columns, depth);
    auto b_packed = make_vector<nk::byte_t>(backend, packed_bytes),
         b_windows = make_vector<nk::byte_t>(backend, packed_bytes);
    nk_workspace_t const workspace = workspace_of(stats, backend, dots_fn, rows, columns, depth);
    auto scratch = make_vector<nk::byte_t>(backend,
                                           workspace.device.fastest_bytes + (workspace.device.fastest_bytes != 0));

    fill_random(generator, a), fill_random(generator, b);
    if constexpr (std::numeric_limits<scalar_t>::max_exponent >= f64_t::max_exponent()) {
        auto const first = strided_matrix(a.data(), rows, depth, a_stride_values);
        auto const second = strided_matrix(b.data(), columns, depth, b_stride_values);
        if (test_case.values == dots_values_t::ill_conditioned_k) fill_ill_conditioned_f64(generator, first, second);
        if (test_case.values == dots_values_t::non_finite_k) fill_non_finite_f64(first, second);
    }
    if (test_case.values == dots_values_t::largest_k)
        std::fill_n(a.values_data(), a.size_values(), nk::finite_max<scalar_t>()),
            std::fill_n(b.values_data(), b.size_values(), nk::finite_min<scalar_t>());
    fill_padding_canary(a, rows, row_bytes, a_stride), fill_padding_canary(b, columns, row_bytes, b_stride);
    if (special && !place_dots_special(*special, a, a_stride_values, rows, b, b_stride_values, columns, depth)) return;
    int const exponent_limit = wide ? 20 : 3, exponent_center = wide ? 100 : 0;
    auto a_scales = random_scales<scalar_type_>(backend, generator, rows, depth, a_stride, wide ? 0x1.4p-70f : 1.5f,
                                                exponent_limit, exponent_center),
         b_scales = random_scales<scalar_type_>(backend, generator, columns, depth, b_stride, wide ? 0x1.bp-70f : 0.75f,
                                                exponent_limit, -exponent_center);
    if constexpr (format.scale_dtype == nk_ue8m0_k)
        if (wide && depth >= 2 * format.block_size) {
            a_scales.blocks.operator[](0, 0) = ue8m0_t::positive_min();
            a_scales.blocks.operator[](0, 1) = ue8m0_t::finite_max();
            // A row of unit scales keeps the edge columns' dots finite, so their bases show
            if (rows > 1)
                for (std::size_t block = 0; block != depth / format.block_size; ++block)
                    a_scales.blocks.operator[](1, block) = ue8m0_t::from_raw(127);
            // Columns at the edges of the rebased and folded windows, which the packs mark by their
            // codes: spans of 156 and 157 binades, zero and NaN scales alone, and SME's 46 and 47
            constexpr nk_u8_t edges[][2] = {{1, 157}, {1, 158}, {0, 255}, {100, 146}, {100, 147}};
            for (std::size_t column = 0; column != nk::min_of(columns, std::size(edges)); ++column)
                for (std::size_t block = 0; block != depth / format.block_size; ++block)
                    b_scales.blocks.operator[](column, block) = ue8m0_t::from_raw(edges[column][block % 2]);
        }

    // One pack of every column, one in two column windows, then the shape
    auto const b_operand = b_scales.operand(b.raw_values_data());
    nk_size_t shape_columns = 0, shape_depth = 0;
    fill_canary(b_packed), fill_canary(b_windows);
    backend.call(pack_fn, b_operand, columns, depth, b_stride, b_packed.raw_values_data(), 0, columns);
    backend.call(pack_fn, b_operand, columns, depth, b_stride, b_windows.raw_values_data(), 0, columns / 2);
    backend.call(pack_fn, b_operand, columns, depth, b_stride, b_windows.raw_values_data(), columns / 2, columns);
    backend.call(packed_shape_fn, b_packed.raw_values_data(), &shape_columns, &shape_depth);
    if (!stats.expect_status(backend.synchronize())) return;
    stats.expect_true(shape_columns == columns && shape_depth == depth, "packed_shape disagrees with the pack");
    stats.expect_true(std::memcmp(b_packed.raw_values_data(), b_windows.raw_values_data(), packed_bytes) == 0,
                      "two column windows pack differently from one pack of every column");

    std::vector<reference_t> c_reference(rows * columns);
    dots_reference(a_scales.view(a.values_data(), rows, depth, a_stride),
                   b_scales.view(b.values_data(), columns, depth, b_stride),
                   nk::matrix_span<reference_t> {c_reference.data(), rows, columns});
    auto const launch = [&](std::span<nk::byte_t> buffer) {
        fill_canary(c);
        backend.call(kernel_of(dots_fn), a_scales.operand(a.raw_values_data()), b_packed.raw_values_data(),
                     c.raw_values_data(), rows, columns, depth, a_stride, c_stride, buffer.data(), buffer.size());
        return backend.synchronize();
    };
    auto const check = [&] {
        nk::byte_t const *const c_bytes = reinterpret_cast<nk::byte_t const *>(c.raw_values_data());
        for (std::size_t cell = 0; !special && cell != rows * columns; ++cell) {
            result_t actual;
            std::memcpy(&actual, c_bytes + cell / columns * c_stride + cell % columns * sizeof(actual), sizeof(actual));
            stats.accumulate(actual, c_reference[cell]);
        }
        expect_padding_untouched(stats, c, rows, columns * sizeof(result_t), c_stride);
    };
    if (!expect_workspace_sizes(stats, workspace, scratch, launch, check)) return;

    check_host_contract(backend, [&] {
        auto const rejects = [&](std::size_t n, std::size_t k) {
            backend.call(kernel_of(dots_fn), a_scales.operand(a.raw_values_data()), b_packed.raw_values_data(),
                         c.raw_values_data(), rows, n, k, a_stride, c_stride, scratch.raw_values_data(),
                         workspace.device.fastest_bytes);
            return backend.synchronize() == nk_unexpected_dimensions_k;
        };
        stats.expect_true(rejects(columns + 1, depth), "packed dots accepted a different column count");
        stats.expect_true(rejects(columns, depth + 1), "packed dots accepted a different depth");
        stats.expect_true(kernel_of(dots_fn)(a_scales.operand(a.raw_values_data()), b_packed.raw_values_data(),
                                             c.raw_values_data(), rows, columns, depth, a_stride, c_stride,
                                             scratch.raw_values_data(), workspace.device.fastest_bytes,
                                             reinterpret_cast<nk_stream_t>(&stats)) == nk_device_memory_mismatch_k,
                          "a CPU packed call took a stream");
    });

    if constexpr (sizeof...(transposed_kernel_types_) != 0)
        expect_dots_pack_transposed<scalar_type_>(stats, backend, packed_size_fn, dots_fn, packed_shape_fn,
                                                  transposed_kernels..., a, b, b_packed, c_reference, rows, columns,
                                                  depth, a_stride, b_stride, special, c, c_stride / sizeof(result_t));
}

/** A tier's packed tile helper on blocks of C a caller stores itself, against @c dots_reference:
 *  blocks from unaligned rows and columns into rows wider than the block, whose padding stays
 *  untouched, and empty blocks, which write nothing, from rows of A and B one step past their
 *  depth, over no depth, a short depth whose tail holds infinities and a NaN, and one deeper than a
 *  depth chunk, whose partial sums the helper reloads. Stays out of line, as an always inlined
 *  helper would lose its target's instructions in the caller. */
template <typename scalar_type_, typename pack_size_kernel_type_, typename pack_kernel_type_,
          typename tile_kernel_type_>
[[gnu::noinline]] error_stats_t test_dots_packed_tile(pack_size_kernel_type_ packed_size_fn, pack_kernel_type_ pack_fn,
                                                      tile_kernel_type_ tile_fn) {
    static constexpr nk_block_scaled_format_t format = nk_block_scaled_format_of_dtype(scalar_type_::dtype());
    using scalar_t = typename nk::type_for<format.element_dtype>::type;
    using result_t = typename scalar_type_::dot_output_t;
    using reference_t = bounded_reference_for<scalar_type_, result_t>;
    error_stats_t stats(comparison_family_t::bounded_k);
    host_backend_t backend = make_backend<host_backend_t>();
    split_mix_generator_t generator(case_stream_key());
    std::size_t const dimensions_per_value = nk::dimensions_per_value<scalar_t>(),
                      depth_multiple = nk::dimensions_per_value<scalar_type_>();
    std::size_t const rows = 37, columns = 41, first_row = 5, first_column = 3;
    enum class tile_input_t { empty_k, tail_k, reload_k };
    struct tile_case_t {
        std::size_t dimensions;
        tile_input_t input;
    };
    constexpr tile_case_t cases[] = {{0, tile_input_t::empty_k},
                                     {67, tile_input_t::tail_k},
                                     {8259, tile_input_t::reload_k}};
    for (auto const &[dimensions, input] : cases) {
        std::size_t const depth = nk::divide_round_up(dimensions, depth_multiple) * depth_multiple;
        stats.row = fmt::format("{}×{}×{}", rows, columns, depth);
        stats.error_bound = nk_dot_error_bound(scalar_type_::dtype(), depth);
        std::size_t const stride = depth / dimensions_per_value * sizeof(scalar_t) + stride_step_v<scalar_type_>;
        std::size_t const stride_values = stride / sizeof(scalar_t);
        auto a = make_vector<scalar_t>(backend, rows * stride_values * dimensions_per_value),
             b = make_vector<scalar_t>(backend, columns * stride_values * dimensions_per_value);
        auto packed = make_vector<nk::byte_t>(backend, pack_size_bytes(stats, packed_size_fn, columns, depth));
        fill_random(generator, a), fill_random(generator, b);
        if constexpr (nk::an_infinity_capable_dtype<scalar_t>)
            if (input == tile_input_t::tail_k) {
                a[first_row * stride_values + depth - 1] = scalar_t::one();
                a[(first_row + 1) * stride_values + depth - 1] = scalar_t::zero();
                b[first_column * stride_values + depth - 1] = scalar_t::positive_infinity();
                b[(first_column + 1) * stride_values + depth - 1] = scalar_t::negative_infinity();
                b[(first_column + 2) * stride_values + depth - 1] = scalar_t::quiet_nan();
            }
        if constexpr (std::numeric_limits<scalar_type_>::max_exponent >= f64_t::max_exponent())
            if (input == tile_input_t::reload_k)
                fill_non_finite_f64(
                    strided_matrix(a.values_data() + first_row * stride_values, rows - first_row, depth, stride_values),
                    strided_matrix(b.values_data() + first_column * stride_values, columns - first_column, depth,
                                   stride_values));
        bool const wide_mx = format.scale_dtype == nk_ue8m0_k && input == tile_input_t::reload_k;
        auto a_scales = random_scales<scalar_type_>(backend, generator, rows, depth, stride, 1.0f, wide_mx ? 20 : 1,
                                                    wide_mx ? 100 : 0),
             b_scales = random_scales<scalar_type_>(backend, generator, columns, depth, stride, 1.0f, wide_mx ? 20 : 1,
                                                    wide_mx ? -100 : 0);
        if constexpr (format.scale_dtype == nk_ue8m0_k)
            if (wide_mx) {
                a_scales.blocks.operator[](first_row, 0) = ue8m0_t::positive_min();
                a_scales.blocks.operator[](first_row, 1) = ue8m0_t::finite_max();
            }
        backend.call(pack_fn, b_scales.operand(b.raw_values_data()), columns, depth, stride, packed.raw_values_data(),
                     0, columns);
        if (!stats.expect_status(backend.synchronize())) return stats;
        std::vector<reference_t> c_reference(rows * columns);
        dots_reference(a_scales.view(a.values_data(), rows, depth, stride),
                       b_scales.view(b.values_data(), columns, depth, stride),
                       nk::matrix_span<reference_t> {c_reference.data(), rows, columns});

        struct block_t {
            std::size_t first_row, rows, first_column, columns;
        };
        for (block_t const block : {block_t {first_row, 19, first_column, 21}, block_t {33, 4, 35, 6},
                                    block_t {1, 4, 5, 0}, block_t {5, 0, 3, 6}}) {
            std::size_t const tile_stride = (block.columns + 7) * sizeof(result_t);
            auto tile = make_vector<result_t>(backend, nk::max_of(block.rows, std::size_t {1}) * (block.columns + 7));
            fill_canary(tile);
            bool const empty = block.rows == 0 || block.columns == 0;
            tile_fn(empty ? nullptr : a_scales.operand(a.raw_values_data()), empty ? nullptr : packed.raw_values_data(),
                    stride, depth, block.first_row, block.rows, block.first_column, block.columns,
                    tile.raw_values_data(), tile_stride);
            nk::byte_t const *const tile_bytes = reinterpret_cast<nk::byte_t const *>(tile.raw_values_data());
            for (std::size_t cell = 0; cell != block.rows * block.columns; ++cell) {
                result_t actual;
                std::size_t const row = cell / block.columns, column = cell % block.columns;
                std::memcpy(&actual, tile_bytes + row * tile_stride + column * sizeof(actual), sizeof(actual));
                stats.accumulate(actual, c_reference[(block.first_row + row) * columns + block.first_column + column]);
            }
            expect_padding_untouched(stats, tile, nk::max_of(block.rows, std::size_t {1}),
                                     block.rows ? block.columns * sizeof(result_t) : 0, tile_stride);
        }
    }
    return stats;
}

/** Packed GEMM over @c dots_packed_cases through @c check_dots_packed_case, after the block-scale
 *  and BF16 edge contracts of the type. */
template <typename scalar_type_, typename backend_type_ = host_backend_t, typename pack_size_kernel_type_,
          typename packed_shape_kernel_type_, typename pack_kernel_type_, typename dots_kernel_type_,
          typename... transposed_kernel_types_>
    requires requires(backend_type_ backend) { backend.synchronize(); }
error_stats_t test_dots_packed(backend_type_ backend, pack_size_kernel_type_ packed_size_fn,
                               packed_shape_kernel_type_ packed_shape_fn, pack_kernel_type_ pack_fn,
                               dots_kernel_type_ dots_fn, transposed_kernel_types_... transposed_kernels) {
    error_stats_t stats(comparison_family_t::bounded_k);
    if constexpr (nk_block_scaled_format_of_dtype(scalar_type_::dtype()).block_size != 0)
        expect_dots_block_scales<scalar_type_>(stats, backend, packed_size_fn, pack_fn, dots_fn);
    if constexpr (std::numeric_limits<scalar_type_>::max_exponent == std::numeric_limits<float>::max_exponent &&
                  std::numeric_limits<scalar_type_>::digits < std::numeric_limits<float>::digits)
        expect_dots_bf16_edges(stats, backend, packed_size_fn, pack_fn, dots_fn, transposed_kernels...);
    split_mix_generator_t generator(case_stream_key());
    deadline_t const deadline = test_run.settings.deadline();
    std::vector<dots_packed_case_t> const cases = dots_packed_cases<scalar_type_>();
    for (std::size_t trial = 0; trial < cases.size() || deadline.ahead(); ++trial) {
        dots_packed_case_t const &test_case = cases[trial % cases.size()];
        stats.row = fmt::format("{}, trial {}", test_case, trial);
        check_dots_packed_case<scalar_type_>(stats, backend, packed_size_fn, packed_shape_fn, pack_fn, dots_fn,
                                             generator, test_case, transposed_kernels...);
    }
    return stats;
}

/** @c test_dots_packed on the backend of the device the cases run on. */
template <typename scalar_type_, typename backend_type_ = host_backend_t, typename pack_size_kernel_type_,
          typename packed_shape_kernel_type_, typename pack_kernel_type_, typename dots_kernel_type_,
          typename... transposed_kernel_types_>
error_stats_t test_dots_packed(pack_size_kernel_type_ packed_size_fn, packed_shape_kernel_type_ packed_shape_fn,
                               pack_kernel_type_ pack_fn, dots_kernel_type_ dots_fn,
                               transposed_kernel_types_... transposed_kernels) {
    return test_dots_packed<scalar_type_, backend_type_>(make_backend<backend_type_>(), packed_size_fn, packed_shape_fn,
                                                         pack_fn, dots_fn, transposed_kernels...);
}

/** One packed-gradients case: B's gradient shaped @b [columns,depth] from C's gradient shaped
 *  @b [rows,columns] and A shaped @b [rows,depth], all rows padded past their width. */
struct dots_gradients_case_t {

    /** Rows of C's gradient and of A. */
    std::size_t rows;

    /** Columns of C's gradient and rows of B's gradient. */
    std::size_t columns;

    /** Columns of A and of B's gradient. */
    std::size_t depth;

    /** The special-values sweep case placed in A or C's gradient, if any. */
    std::optional<special_case_t> special {};
};

/** The row a failed gradients case prints, like "7×9×13". */
inline std::string format_as(dots_gradients_case_t const &test_case) {
    std::string row = fmt::format("{}×{}×{}", test_case.rows, test_case.columns, test_case.depth);
    if (test_case.special) fmt::format_to(std::back_inserter(row), ", {}", *test_case.special);
    return row;
}

/** Single cells, odd edges, a full and a partial 256-row panel, outputs past one GPU tile, then
 *  the special-values sweep over two rows by four columns, of full vectors or a tail past them. */
inline std::vector<dots_gradients_case_t> dots_gradients_cases() {
    std::vector<dots_gradients_case_t> cases {{1, 1, 1}, {7, 9, 13}, {256, 16, 24}, {300, 97, 29}, {513, 25, 270}};
    for (special_case_t const &sweep : special_cases()) cases.push_back({2, 4, special_width(sweep), sweep});
    return cases;
}

/** One @c test_dots_packed_gradients case: random A and C's gradient against the tracked sum of
 *  their products, or a sweep case against its IEEE result, saturated at the gradient's largest
 *  value where finite, with B's gradient stride padding untouched. */
template <typename scalar_type_, typename backend_type_, typename gradients_kernel_type_>
void check_dots_gradients_case(error_stats_t &stats, backend_type_ &backend, gradients_kernel_type_ gradients_fn,
                               split_mix_generator_t &generator, dots_gradients_case_t const &test_case) {
    using scalar_t = scalar_type_;
    using gradient_t = typename scalar_type_::gradient_t;
    using raw_gradient_t = typename gradient_t::raw_t;
    using value_t = tracked<reference_for<scalar_t>>;
    std::size_t const rows = test_case.rows, columns = test_case.columns, depth = test_case.depth;
    std::size_t const c_values = columns + 3, a_values = depth + 5, b_values = depth + 7;
    std::size_t const input_rows = rows + test_case.special.has_value();
    double const bound = (rows + 2) * nk_accumulation_error_bound(gradient_t::dtype());
    double const largest = to_double(gradient_t::finite_max());
    std::uniform_real_distribution<raw_gradient_t> gradient_distribution(-1, 1);
    auto c_gradient = make_vector<gradient_t>(backend, input_rows * c_values);
    auto a = make_vector<scalar_t>(backend, input_rows * a_values);
    auto b_gradient = make_vector<gradient_t>(backend, columns * b_values);
    fill_random(generator, a), fill_canary(b_gradient);
    for (std::size_t index = 0; index < c_gradient.size(); ++index)
        c_gradient[index] = gradient_distribution(generator);
    if (test_case.special) {
        special_case_t const &sweep = *test_case.special;
        bool const placed = sweep.index % 2 == 0 ? place_special(sweep, a, rows, depth, a_values)
                                                 : place_special(sweep, c_gradient, rows, columns, c_values);
        if (!placed) return;
    }
    auto const inputs = strided_matrix(a.data(), rows, depth, a_values);
    auto const upstream = strided_matrix(c_gradient.data(), rows, columns, c_values);
    auto const results = strided_matrix(b_gradient.data(), columns, depth, b_values);
    nk_workspace_t const workspace = workspace_of(stats, backend, gradients_fn, rows, columns, depth);
    auto scratch = make_vector<nk::byte_t>(backend, workspace.device.fastest_bytes);
    backend.call(kernel_of(gradients_fn), upstream.raw_values_data(), inputs.raw_values_data(),
                 results.raw_values_data(), rows, columns, depth, upstream.stride_bytes(0), inputs.stride_bytes(0),
                 results.stride_bytes(0), scratch.raw_values_data(), workspace.device.fastest_bytes);
    if (!stats.expect_status(backend.synchronize())) return;
    expect_padding_untouched(stats, b_gradient, columns, depth * sizeof(gradient_t), results.stride_bytes(0));
    for (std::size_t column = 0; column < columns; ++column)
        for (std::size_t index = 0; index < depth; ++index) {
            value_t sum;
            for (std::size_t row = 0; row < rows; ++row)
                sum = sum + value_t(upstream.operator[](row, column)) * value_t(inputs.operator[](row, index));
            gradient_t const result = results.operator[](column, index);
            double const tolerance = bound * sum.magnitude + (rows + 1) * half_ulp<gradient_t>(0);
            if (!test_case.special) {
                stats.accumulate_bounded(result, sum.value, tolerance);
                continue;
            }
            double expected = to_double(sum.value);
            // A finite true gradient saturates at the gradient type's largest value.
            if (std::isfinite(expected)) expected = nk::min_of(nk::max_of(expected, -largest), largest);
            if (special_value_holds(result, expected, tolerance)) continue;
            report_special_failure("packed dots gradients", *test_case.special, column * depth + index,
                                   to_double(result), expected);
            return;
        }
}

/** The gradient of a packed B, the transposed product of C's gradient and A, against an F64
 *  reference within @c nk_accumulation_error_bound of F32 per row, plus two, of each sum's
 *  magnitude, plus (rows + 1) · 2⁻¹⁵⁰ for products that round to subnormals. The stride padding of
 *  the gradient stays untouched. Sums whose terms overflow F32 before they cancel, up to F32's
 *  largest value, come out finite and exact beside finite neighbours, infinities and NaNs follow
 *  IEEE, and a sum over no rows is zero. */
template <typename scalar_type_, typename backend_type_ = host_backend_t, typename gradients_kernel_type_>
error_stats_t test_dots_packed_gradients(gradients_kernel_type_ gradients_fn) {
    using scalar_t = scalar_type_;
    using gradient_t = typename scalar_type_::gradient_t;
    using raw_gradient_t = typename gradient_t::raw_t;
    struct special_t {
        std::vector<double> c_gradient, a;
        std::size_t depth;
        std::vector<double> expected;
        double bound = 0;
    };

    backend_type_ backend = make_backend<backend_type_>();
    error_stats_t stats(comparison_family_t::bounded_k);
    split_mix_generator_t generator(case_stream_key());
    auto const gradients = [&](auto const *c_gradient, auto const *a, raw_gradient_t *b_gradient, std::size_t rows,
                               std::size_t columns, std::size_t depth, std::size_t c_gradient_stride,
                               std::size_t a_stride, std::size_t b_gradient_stride) {
        nk_workspace_t const workspace = workspace_of(stats, backend, gradients_fn, rows, columns, depth);
        auto scratch = make_vector<nk::byte_t>(backend, workspace.device.fastest_bytes);
        backend.call(kernel_of(gradients_fn), c_gradient, a, b_gradient, rows, columns, depth, c_gradient_stride,
                     a_stride, b_gradient_stride, scratch.raw_values_data(), workspace.device.fastest_bytes);
        return backend.synchronize();
    };
    double const infinity = std::numeric_limits<double>::infinity(), nan = std::numeric_limits<double>::quiet_NaN();
    double const largest = to_double(gradient_t::finite_max());
    double const huge = nk::min_of(0x1p127, to_double(scalar_t::finite_max()));
    double const wide = std::ldexp(1.0, nk::min_of(100, std::ilogb(huge)));
    for (special_t const &values : {
             special_t {{0x1p127, -0x1p127}, {2, 2}, 1, {0}},
             special_t {{0x1p127, -0x1p127}, {2, 1}, 1, {0x1p127}},
             special_t {{infinity, 1}, {2, 2}, 1, {infinity}},
             special_t {{infinity, -infinity}, {2, 2}, 1, {nan}},
             special_t {{infinity, 1}, {0, 2}, 1, {nan}},
             special_t {{nan, 1}, {2, 2}, 1, {nan}},
             special_t {{largest, 0x1p103, -0x1p103}, {1, 1, 1}, 1, {largest}},
             special_t {{0x1p127, -0x1p127, 0x1p-20}, {huge, huge, infinity}, 1, {infinity}},
             special_t {{0x1p127, -0x1p127, 0x1p-30}, {huge, 0, huge, 0, 0, wide}, 2, {0, 0x1p-30 * wide}},
             // Two products that each round to zero sum to a subnormal within the absolute term
             special_t {{0x1p-149, 0x1p-149}, {0.5, 0.5}, 1, {0x1p-149}, 3 * 0x1p-150},
             // A full mantissa of dC far below A's scale, and one with bits in every BF16 third
             special_t {{0x1.fffffep-120}, {wide}, 1, {0x1.fffffep-120 * wide}},
             special_t {{0x1.00808p+0}, {1}, 1, {0x1.00808p+0}},
             // A sum over no rows is zero
             special_t {{}, {}, 1, {0}},
             // Four products cancelling to zero land anywhere up to the finite extremes, never past
             special_t {{0x1p127, 0x1p127, -0x1p127, -0x1p127}, {huge, 2, huge, 2}, 1, {0}, largest},
         }) {
        std::size_t const rows = values.c_gradient.size(), depth = values.depth;
        auto c_gradient = make_vector<gradient_t>(backend, rows);
        auto a = make_vector<scalar_t>(backend, rows * depth);
        auto b_gradient = make_vector<gradient_t>(backend, depth);
        for (std::size_t row = 0; row < rows; ++row) c_gradient[row] = narrow<gradient_t>(values.c_gradient[row]);
        for (std::size_t index = 0; index < rows * depth; ++index) a[index] = narrow<scalar_t>(values.a[index]);
        fill_canary(b_gradient);
        if (!stats.expect_status(gradients(c_gradient.raw_values_data(), a.raw_values_data(),
                                           b_gradient.raw_values_data(), rows, 1, depth, sizeof(raw_gradient_t),
                                           depth * sizeof(scalar_t), depth * sizeof(raw_gradient_t))))
            return stats;
        for (std::size_t depth_index = 0; depth_index < depth; ++depth_index) {
            stats.accumulate_bounded(b_gradient[depth_index], values.expected[depth_index], values.bound);
        }
    }
    {
        // Odd byte strides deliberately misalign typed reads and writes.
        constexpr std::size_t rows = 3, c_pitch = sizeof(gradient_t) + 1, a_pitch = sizeof(scalar_t) + 1,
                              b_pitch = c_pitch;
        auto c_gradient = make_vector<nk::byte_t>(backend, rows * c_pitch);
        auto a = make_vector<nk::byte_t>(backend, rows * a_pitch);
        auto b_gradient = make_vector<nk::byte_t>(backend, b_pitch + sizeof(raw_gradient_t));
        double expected = 0;
        for (std::size_t row = 0; row < rows; ++row) {
            gradient_t const gradient = narrow<gradient_t>(0.5 + row);
            scalar_t const value = narrow<scalar_t>(1.0 - 0.25 * row);
            std::memcpy(c_gradient.raw_values_data() + row * c_pitch, &gradient, sizeof(gradient));
            std::memcpy(a.raw_values_data() + row * a_pitch, &value, sizeof(value));
            expected += to_double(gradient) * to_double(value);
        }
        nk::byte_t *const output = b_gradient.raw_values_data() + 1;
        if (!stats.expect_status(gradients(reinterpret_cast<raw_gradient_t const *>(c_gradient.raw_values_data()),
                                           reinterpret_cast<typename scalar_t::raw_t const *>(a.raw_values_data()),
                                           reinterpret_cast<raw_gradient_t *>(output), rows, 1, 1, c_pitch, a_pitch,
                                           b_pitch)))
            return stats;
        gradient_t result;
        std::memcpy(&result, output, sizeof(result));
        stats.accumulate_bounded(result, expected,
                                 (rows + 2) * nk_accumulation_error_bound(gradient_t::dtype()) * expected);
    }
    deadline_t const deadline = test_run.settings.deadline();
    std::vector<dots_gradients_case_t> const cases = dots_gradients_cases();
    for (std::size_t trial = 0; trial < cases.size() || deadline.ahead(); ++trial) {
        dots_gradients_case_t const &test_case = cases[trial % cases.size()];
        stats.row = fmt::format("{}, trial {}", test_case, trial);
        check_dots_gradients_case<scalar_type_>(stats, backend, gradients_fn, generator, test_case);
    }
    return stats;
}

/** One Gram-matrix case over @c count vectors, computing rows [rows_begin, rows_end)
 *  clipped to @c count. */
struct dots_symmetric_case_t {

    /** Vectors, and rows and columns of the result. */
    std::size_t count;

    /** Dimensions per vector, rounded up to whole values before use. */
    std::size_t depth;

    /** First result row computed. */
    std::size_t rows_begin;

    /** Result row after the last computed, clipped at the last vector. */
    std::size_t rows_end;

    /** Tight or padded strides for the vectors and the result. */
    dots_strides_t strides;
};

/** The configured shape, then a single cell, whole matrices, a range cut through a tile, and one
 *  clipped at the end. */
inline std::vector<dots_symmetric_case_t> dots_symmetric_cases() {
    dots_strides_t const tight = dots_strides_t::tight_k, padded = dots_strides_t::padded_k;
    return {
        {test_run.settings.matrix_height, test_run.settings.matrix_depth, 0, test_run.settings.matrix_height, tight},
        {1, 1, 0, 1, tight},
        {17, 65, 0, 17, padded},
        {129, 300, 0, 129, padded},
        {129, 300, 5, 45, padded},
        {300, 1024, 256, 356, padded},
    };
}

/** The row a failed Gram-matrix case prints, like "129×300, rows 5..45, padded". */
inline std::string format_as(dots_symmetric_case_t const &test_case) {
    return fmt::format("{}×{}, rows {}..{}, {}", test_case.count, test_case.depth, test_case.rows_begin,
                       test_case.rows_end, test_case.strides);
}

/** One @c test_dots_symmetric case against @c dots_symmetric_reference at every workspace size, on
 *  and above the diagonal of the computed rows, with everything else in the output untouched. */
template <typename scalar_type_, typename backend_type_, typename symmetric_kernel_type_>
void check_dots_symmetric_case(error_stats_t &stats, backend_type_ &backend, symmetric_kernel_type_ symmetric_fn,
                               nk_f64_t baseline_unit, split_mix_generator_t &generator,
                               dots_symmetric_case_t const &test_case) {
    static constexpr nk_block_scaled_format_t format = nk_block_scaled_format_of_dtype(scalar_type_::dtype());
    using scalar_t = typename nk::type_for<format.element_dtype>::type;
    using result_t = typename scalar_type_::dot_output_t;
    using reference_t = bounded_reference_for<scalar_type_, result_t>;
    std::size_t const dimensions_per_value = nk::dimensions_per_value<scalar_t>();
    std::size_t const depth_multiple = nk::dimensions_per_value<scalar_type_>();
    std::size_t const count = test_case.count, rows_begin = test_case.rows_begin;
    std::size_t const rows_end = nk::min_of(count, test_case.rows_end);
    std::size_t const depth = nk::divide_round_up(test_case.depth, depth_multiple) * depth_multiple;
    stats.error_bound = baseline_unit == 0 ? nk_dot_error_bound(scalar_type_::dtype(), depth)
                                           : nk_error_bound_t {0, nk_error_gamma_(depth + 1, baseline_unit), 0};
    std::size_t const row_bytes = depth / dimensions_per_value * sizeof(scalar_t);
    bool const padded = test_case.strides == dots_strides_t::padded_k;
    std::size_t const stride = backend.row_stride(row_bytes) + (padded ? stride_padding_v<scalar_type_> : 0);
    // Padded output rows lie an odd number of bytes apart on the host
    std::size_t const c_stride = count * sizeof(result_t) +
                                 (padded ? backend_type_::output_padding(3 * sizeof(result_t)) : 0);
    std::size_t const stride_values = stride / sizeof(scalar_t);

    auto a = make_vector<scalar_t>(backend, count * stride_values * dimensions_per_value);
    backend_vector<nk::byte_t, backend_type_> c = make_vector<nk::byte_t>(backend, count * c_stride);
    fill_random(generator, a);
    // A NaN in a vector past an interior row window still reaches the window's last column
    if constexpr (std::numeric_limits<scalar_t>::has_quiet_NaN)
        if (rows_begin != 0 && rows_end < count)
            strided_matrix(a.data(), count, depth, stride_values).operator[](count - 1, 0) = scalar_t::quiet_nan();
    fill_padding_canary(a, count, row_bytes, stride);
    // An NVFP4 tensor scale whose square is an F32 subnormal, never rounded on the way
    operand_scales<scalar_type_, backend_type_> scales = random_scales<scalar_type_>(backend, generator, count, depth,
                                                                                     stride, 0x1.4p-66f);
    if constexpr (format.scale_dtype == nk_ue8m0_k)
        if (depth >= 2 * format.block_size) fill_cancelling_blocks<scalar_type_>(a, scales, count, stride_values, 1);

    nk_workspace_t const workspace = workspace_of(stats, backend, symmetric_fn, count, depth, rows_begin,
                                                  test_case.rows_end);
    auto scratch = make_vector<nk::byte_t>(backend,
                                           workspace.device.fastest_bytes + (workspace.device.fastest_bytes != 0));
    std::vector<reference_t> c_reference(count * count);
    dots_symmetric_reference(scales.view(a.values_data(), count, depth, stride),
                             nk::matrix_span<reference_t> {c_reference.data(), count, count}, rows_begin, rows_end);
    auto const launch = [&](std::span<nk::byte_t> buffer) {
        fill_canary(c);
        backend.call(kernel_of(symmetric_fn), scales.operand(a.raw_values_data()), count, depth, stride,
                     reinterpret_cast<typename result_t::raw_t *>(c.raw_values_data()), c_stride, rows_begin,
                     test_case.rows_end, buffer.data(), buffer.size());
        return backend.synchronize();
    };
    auto const check = [&] {
        nk::matrix_view<reference_t> const expected {c_reference.data(), count, count};
        for (std::size_t row = rows_begin; row < rows_end; row++)
            for (std::size_t column = row; column < count; column++) {
                result_t actual;
                std::memcpy(&actual, c.raw_values_data() + row * c_stride + column * sizeof(actual), sizeof(actual));
                stats.accumulate(actual, expected.operator[](row, column));
            }
        expect_symmetric_untouched<result_t>(stats, c, count, c_stride, rows_begin, rows_end);
    };
    [[maybe_unused]] bool const accepted = expect_workspace_sizes(stats, workspace, scratch, launch, check);
}

/** Symmetric GEMM, A × Aᵀ, over @c dots_symmetric_cases through @c check_dots_symmetric_case. MX
 *  vectors of two blocks or more pass through @c fill_cancelling_blocks, the last cancelling.
 *  External baselines summing plainly pass the unit roundoff they sum in as @p baseline_unit, and
 *  zero holds the kernel to @c nk_dot_error_bound. */
template <typename scalar_type_, typename backend_type_ = host_backend_t, typename symmetric_kernel_type_>
error_stats_t test_dots_symmetric(backend_type_ backend, symmetric_kernel_type_ symmetric_fn, nk_f64_t baseline_unit) {
    error_stats_t stats(comparison_family_t::bounded_k);
    split_mix_generator_t generator(case_stream_key());
    deadline_t const deadline = test_run.settings.deadline();
    std::vector<dots_symmetric_case_t> const cases = dots_symmetric_cases();
    for (std::size_t trial = 0; trial < cases.size() || deadline.ahead(); ++trial) {
        dots_symmetric_case_t const &test_case = cases[trial % cases.size()];
        stats.row = fmt::format("{}, trial {}", test_case, trial);
        check_dots_symmetric_case<scalar_type_>(stats, backend, symmetric_fn, baseline_unit, generator, test_case);
    }
    return stats;
}

/** @c test_dots_symmetric on @p backend, held to the @c nk_dot_error_bound of @p scalar_type_. */
template <typename scalar_type_, typename backend_type_, typename symmetric_kernel_type_>
error_stats_t test_dots_symmetric(backend_type_ backend, symmetric_kernel_type_ symmetric_fn) {
    return test_dots_symmetric<scalar_type_, backend_type_>(backend, symmetric_fn, 0);
}

/** @c test_dots_symmetric on a default-constructed @p backend_type_. */
template <typename scalar_type_, typename backend_type_ = host_backend_t, typename symmetric_kernel_type_>
error_stats_t test_dots_symmetric(symmetric_kernel_type_ symmetric_fn, nk_f64_t baseline_unit) {
    return test_dots_symmetric<scalar_type_, backend_type_>(make_backend<backend_type_>(), symmetric_fn, baseline_unit);
}

/** @c test_dots_symmetric held to the @c nk_dot_error_bound of @p scalar_type_. */
template <typename scalar_type_, typename backend_type_ = host_backend_t, typename symmetric_kernel_type_>
error_stats_t test_dots_symmetric(symmetric_kernel_type_ symmetric_fn) {
    return test_dots_symmetric<scalar_type_, backend_type_>(symmetric_fn, 0);
}

/** The launch contract of a backend refusing misaligned operands, which a CPU backend has no part
 *  in: pack sizes over @c dots_packed_cases hold a 64-byte header, every B row and one norm per
 *  column, and an A or vectors pointer or stride off 16 bytes, or a C stride off the result size,
 *  is refused before launch with its output untouched. A NaN input comes out NaN. */
template <typename scalar_type_, typename backend_type_, typename pack_size_kernel_type_, typename pack_kernel_type_,
          typename dots_kernel_type_, typename symmetric_kernel_type_>
error_stats_t test_dots_launch_contract(backend_type_ backend, pack_size_kernel_type_ packed_size_fn,
                                        pack_kernel_type_ pack_fn, dots_kernel_type_ dots_fn,
                                        symmetric_kernel_type_ symmetric_fn) {
    constexpr nk_block_scaled_format_t format = nk_block_scaled_format_of_dtype(scalar_type_::dtype());
    using scalar_t = typename nk::type_for<format.element_dtype>::type;
    using raw_t = typename scalar_t::raw_t;
    using result_t = typename scalar_type_::dot_output_t;
    using squared_norm_t = typename scalar_type_::squared_norm_t;

    error_stats_t stats(comparison_family_t::exact_k);
    std::size_t const dimensions_per_value = nk::dimensions_per_value<scalar_t>();
    std::size_t const depth_multiple = nk::dimensions_per_value<scalar_type_>();

    for (dots_packed_case_t const &test_case : dots_packed_cases<scalar_type_>()) {
        std::size_t const columns = test_case.columns;
        std::size_t const depth = nk::divide_round_up(test_case.depth, depth_multiple) * depth_multiple;
        std::size_t const row_bytes = depth / depth_multiple * sizeof(scalar_type_);
        stats.expect_true(pack_size_bytes(stats, packed_size_fn, columns, depth) >=
                              64 + columns * (row_bytes + sizeof(squared_norm_t)),
                          "pack size below a header, every row, and every norm");
    }

    std::size_t const count = 4,
                      depth = nk::divide_round_up(16 * dimensions_per_value, depth_multiple) * depth_multiple;
    std::size_t const row_bytes = depth / dimensions_per_value * sizeof(scalar_t);
    split_mix_generator_t generator(case_stream_key());
    std::size_t const aligned_stride = backend.row_stride(row_bytes), output_stride = count * sizeof(result_t);
    std::size_t const odd_stride = row_bytes % 16 == 15 ? row_bytes + 2 : row_bytes + 1;
    operand_scales<scalar_type_, backend_type_> scales = random_scales<scalar_type_>(backend, generator, count, depth,
                                                                                     aligned_stride, 1.5f);
    auto rows = make_vector<nk::byte_t>(backend, count * (aligned_stride + odd_stride) + 16);
    auto packed = make_vector<nk::byte_t>(backend, pack_size_bytes(stats, packed_size_fn, count, depth));
    auto output = make_vector<result_t>(backend, count * 2 * count);
    fill_canary(output);

    auto const *aligned = reinterpret_cast<raw_t const *>(rows.raw_values_data());
    auto const *shifted = reinterpret_cast<raw_t const *>(rows.raw_values_data() + 1);
    auto *cells = output.raw_values_data();
    void const *b_packed = packed.raw_values_data();
    // A pack of another capability is undefined, so dots_fn's own tier packs B
    backend.call(pack_fn, scales.operand(aligned), count, depth, aligned_stride, packed.raw_values_data(), 0, count);
    if (!stats.expect_status(backend.synchronize())) return stats;
    stats.expect_true(backend.refuses_misaligned(dots_fn, scales.operand(shifted), b_packed, cells, count, count, depth,
                                                 aligned_stride, output_stride, nullptr, 0),
                      "packed took an A off 16 bytes");
    stats.expect_true(backend.refuses_misaligned(dots_fn, scales.operand(aligned), b_packed, cells, count, count, depth,
                                                 odd_stride, output_stride, nullptr, 0),
                      "packed took an A stride off 16 bytes");
    stats.expect_true(backend.refuses_misaligned(symmetric_fn, scales.operand(shifted), count, depth, aligned_stride,
                                                 cells, output_stride, 0, count, nullptr, 0),
                      "symmetric took vectors off 16 bytes");
    stats.expect_true(backend.refuses_misaligned(symmetric_fn, scales.operand(aligned), count, depth, odd_stride, cells,
                                                 output_stride, 0, count, nullptr, 0),
                      "symmetric took a vectors stride off 16 bytes");
    // Four bytes of padding keep 4-byte results aligned, so only 8-byte results can be caught off their size
    if constexpr (sizeof(result_t) == 8) {
        std::size_t const word_stride = output_stride + 4;
        stats.expect_true(backend.refuses_misaligned(dots_fn, scales.operand(aligned), b_packed, cells, count, count,
                                                     depth, aligned_stride, word_stride, nullptr, 0),
                          "packed took a C stride off the result size");
        stats.expect_true(backend.refuses_misaligned(symmetric_fn, scales.operand(aligned), count, depth,
                                                     aligned_stride, cells, word_stride, 0, count, nullptr, 0),
                          "symmetric took a result stride off the result size");
    }
    if (!stats.expect_status(backend.synchronize())) return stats;
    stats.expect_true(overwritten_bytes(output, 0, output.size_bytes()) == 0, "a refused call wrote its output");

    // A NaN input reaches every sum it enters, however the capability widens its codes
    if constexpr (nk::a_nan_capable_dtype<scalar_t>) {
        *reinterpret_cast<scalar_t *>(rows.raw_values_data()) = scalar_t::quiet_nan();
        backend.call(symmetric_fn, scales.operand(aligned), count, depth, aligned_stride, cells, output_stride, 0,
                     count, nullptr, 0);
        if (!stats.expect_status(backend.synchronize())) return stats;
        stats.expect_true(std::isnan(to_double(cells[0])), "a NaN input summed to a finite dot");
    }
    return stats;
}

/** @c test_dots_launch_contract on a default-constructed @p backend_type_. */
template <typename scalar_type_, typename backend_type_, typename pack_size_kernel_type_, typename pack_kernel_type_,
          typename dots_kernel_type_, typename symmetric_kernel_type_>
error_stats_t test_dots_launch_contract(pack_size_kernel_type_ packed_size_fn, pack_kernel_type_ pack_fn,
                                        dots_kernel_type_ dots_fn, symmetric_kernel_type_ symmetric_fn) {
    return test_dots_launch_contract<scalar_type_, backend_type_>(make_backend<backend_type_>(), packed_size_fn,
                                                                  pack_fn, dots_fn, symmetric_fn);
}

#pragma endregion Dots

#pragma region Set Distances

/** Rows of A, rows of B, and dimensions per row of one set or spatial distance matrix. */
struct matrix_shape_t {
    std::size_t rows, columns, depth;
};

/** The row a failed distance-matrix case prints, like "17×33×523". */
inline std::string format_as(matrix_shape_t const &shape) {
    return fmt::format("{}×{}×{}", shape.rows, shape.columns, shape.depth);
}

/** The configured shape, then one to three rows and columns over depths off every vector width, and
 *  a depth past one 512-bit tile over odd tile edges. */
inline std::vector<matrix_shape_t> matrix_shapes() {
    return {{test_run.settings.matrix_height, test_run.settings.matrix_width, test_run.settings.matrix_depth},
            {1, 1, 3},
            {2, 3, 17},
            {3, 2, 33},
            {17, 33, 523}};
}

/** One @c test_sets_packed case against @c jaccards_reference or @c hammings_reference at every
 *  workspace size, after a different column count is refused. */
template <typename scalar_type_, nk_kernel_kind_t kind_, typename pack_size_kernel_type_, typename pack_kernel_type_,
          typename sets_kernel_type_>
void check_sets_packed_case(error_stats_t &stats, pack_size_kernel_type_ packed_size_fn, pack_kernel_type_ pack_fn,
                            sets_kernel_type_ sets_fn, split_mix_generator_t &generator, matrix_shape_t const &shape) {
    constexpr bool jaccard = kind_ == nk_kernel_jaccard_k;
    using scalar_t = scalar_type_;
    using result_t =
        std::conditional_t<jaccard, typename scalar_t::jaccard_output_t, typename scalar_t::hamming_output_t>;
    std::size_t const dimensions_per_value = nk::dimensions_per_value<scalar_t>();
    std::size_t const rows = shape.rows, columns = shape.columns;
    std::size_t const depth = nk::divide_round_up(shape.depth, dimensions_per_value) * dimensions_per_value;
    std::size_t const stride = nk::divide_round_up(depth, 8) * sizeof(scalar_t);
    std::size_t const stride_dimensions = stride / sizeof(scalar_t) * dimensions_per_value;
    std::size_t const c_stride = columns * sizeof(result_t);

    auto a = make_vector<scalar_t>(rows * stride_dimensions), b = make_vector<scalar_t>(columns * stride_dimensions);
    auto c = make_vector<result_t>(rows * columns), c_reference = make_vector<result_t>(rows * columns);
    nk::vector<nk::byte_t> b_packed = make_vector<nk::byte_t>(pack_size_bytes(stats, packed_size_fn, columns, depth));
    fill_random(generator, a);
    fill_random(generator, b);
    if constexpr (jaccard) std::memset(a.raw_values_data(), 0, stride), std::memset(b.raw_values_data(), 0, stride);

    if (!stats.expect_status(
            pack_fn(b.raw_values_data(), columns, depth, stride, b_packed.raw_values_data(), 0, columns, nullptr)))
        return;
    if constexpr (jaccard)
        jaccards_reference<scalar_t>({a.data(), rows, depth}, {b.data(), columns, depth},
                                     {c_reference.data(), rows, columns});
    else
        hammings_reference<scalar_t>({a.data(), rows, depth}, {b.data(), columns, depth},
                                     {c_reference.data(), rows, columns});

    nk_workspace_t const workspace = workspace_of(stats, host_backend_t {}, sets_fn, rows, columns, depth);
    auto scratch = make_vector<nk::byte_t>(workspace.device.fastest_bytes + (workspace.device.fastest_bytes != 0));
    stats.expect_true(kernel_of(sets_fn)(a.raw_values_data(), b_packed.raw_values_data(), c.raw_values_data(), rows,
                                         columns + 1, depth, stride, c_stride, scratch.raw_values_data(),
                                         workspace.device.fastest_bytes, nullptr) == nk_unexpected_dimensions_k,
                      "packed distances accepted a different column count");
    auto const launch = [&](std::span<nk::byte_t> buffer) {
        fill_canary(c);
        return kernel_of(sets_fn)(a.raw_values_data(), b_packed.raw_values_data(), c.raw_values_data(), rows, columns,
                                  depth, stride, c_stride, buffer.data(), buffer.size(), nullptr);
    };
    auto const check = [&] {
        for (std::size_t index = 0; index < rows * columns; index++) stats.accumulate(c[index], c_reference[index]);
    };
    [[maybe_unused]] bool const accepted = expect_workspace_sizes(stats, workspace, scratch, launch, check);
}

/** Batched Hamming or Jaccard distances, as @p kind_ picks, with a packed B matrix over
 *  @c matrix_shapes, exact for Hamming and within F32 rounding for Jaccard against the packed
 *  reference loops. Row 0 of A and column 0 of B are empty for Jaccard, so the union of cell
 *  (0, 0) is empty. */
template <typename scalar_type_, nk_kernel_kind_t kind_, typename pack_size_kernel_type_, typename pack_kernel_type_,
          typename sets_kernel_type_>
error_stats_t test_sets_packed(pack_size_kernel_type_ packed_size_fn, pack_kernel_type_ pack_fn,
                               sets_kernel_type_ sets_fn) {
    error_stats_t stats(kind_ == nk_kernel_jaccard_k ? nk_jaccard_error_bound(scalar_type_::dtype())
                                                     : nk_error_bound_t {0, 0, 0});
    split_mix_generator_t generator(case_stream_key());
    deadline_t const deadline = test_run.settings.deadline();
    std::vector<matrix_shape_t> const cases = matrix_shapes();
    for (std::size_t trial = 0; trial < cases.size() || deadline.ahead(); ++trial) {
        matrix_shape_t const &shape = cases[trial % cases.size()];
        stats.row = fmt::format("{}, trial {}", shape, trial);
        check_sets_packed_case<scalar_type_, kind_>(stats, packed_size_fn, pack_fn, sets_fn, generator, shape);
    }
    return stats;
}

/** One @c test_sets_symmetric case over @p shape's rows at every workspace size. */
template <typename scalar_type_, nk_kernel_kind_t kind_, typename symmetric_kernel_type_>
void check_sets_symmetric_case(error_stats_t &stats, symmetric_kernel_type_ symmetric_fn,
                               split_mix_generator_t &generator, matrix_shape_t const &shape) {
    constexpr bool jaccard = kind_ == nk_kernel_jaccard_k;
    using scalar_t = scalar_type_;
    using result_t =
        std::conditional_t<jaccard, typename scalar_t::jaccard_output_t, typename scalar_t::hamming_output_t>;
    std::size_t const dimensions_per_value = nk::dimensions_per_value<scalar_t>();
    std::size_t const count = shape.rows;
    std::size_t const depth = nk::divide_round_up(shape.depth, dimensions_per_value) * dimensions_per_value;
    std::size_t const stride = nk::divide_round_up(depth, 8) * sizeof(scalar_t);
    std::size_t const stride_dimensions = stride / sizeof(scalar_t) * dimensions_per_value;
    std::size_t const c_stride = count * sizeof(result_t);

    auto a = make_vector<scalar_t>(count * stride_dimensions);
    auto c = make_vector<result_t>(count * count), c_reference = make_vector<result_t>(count * count);
    fill_random(generator, a);
    if constexpr (jaccard) std::memset(a.raw_values_data(), 0, stride);

    if constexpr (jaccard)
        jaccards_reference<scalar_t>({a.data(), count, depth}, {a.data(), count, depth},
                                     {c_reference.data(), count, count});
    else
        hammings_reference<scalar_t>({a.data(), count, depth}, {a.data(), count, depth},
                                     {c_reference.data(), count, count});

    nk_workspace_t const workspace = workspace_of(stats, host_backend_t {}, symmetric_fn, count, depth, 0, count);
    auto scratch = make_vector<nk::byte_t>(workspace.device.fastest_bytes + (workspace.device.fastest_bytes != 0));
    auto const launch = [&](std::span<nk::byte_t> buffer) {
        fill_canary(c);
        return kernel_of(symmetric_fn)(a.raw_values_data(), count, depth, stride, c.raw_values_data(), c_stride, 0,
                                       count, buffer.data(), buffer.size(), nullptr);
    };
    auto const check = [&] {
        nk::matrix_view<result_t> const actual {c.data(), count, count}, expected {c_reference.data(), count, count};
        for (std::size_t row = 0; row < count; row++)
            for (std::size_t column = row; column < count; column++)
                stats.accumulate(actual.operator[](row, column), expected.operator[](row, column));
        expect_symmetric_untouched<result_t>(stats, c, count, c_stride, 0, count);
    };
    [[maybe_unused]] bool const accepted = expect_workspace_sizes(stats, workspace, scratch, launch, check);
}

/** Symmetric Hamming or Jaccard distances, as @p kind_ picks, over @c matrix_shapes, exact against
 *  the symmetric reference loops over the upper triangle, within F32 rounding for Jaccard, and
 *  untouched below it. Row 0 is empty for Jaccard, so the first diagonal cell's union is empty. */
template <typename scalar_type_, nk_kernel_kind_t kind_, typename symmetric_kernel_type_>
error_stats_t test_sets_symmetric(symmetric_kernel_type_ symmetric_fn) {
    error_stats_t stats(kind_ == nk_kernel_jaccard_k ? nk_jaccard_error_bound(scalar_type_::dtype())
                                                     : nk_error_bound_t {0, 0, 0});
    split_mix_generator_t generator(case_stream_key());
    deadline_t const deadline = test_run.settings.deadline();
    std::vector<matrix_shape_t> const cases = matrix_shapes();
    for (std::size_t trial = 0; trial < cases.size() || deadline.ahead(); ++trial) {
        matrix_shape_t const &shape = cases[trial % cases.size()];
        stats.row = fmt::format("{}, trial {}", shape, trial);
        check_sets_symmetric_case<scalar_type_, kind_>(stats, symmetric_fn, generator, shape);
    }
    return stats;
}

/** @c test_sets_packed over Hamming distances. */
template <typename scalar_type_, typename... kernels_types_>
error_stats_t test_hammings_packed(kernels_types_... kernels) {
    return test_sets_packed<scalar_type_, nk_kernel_hamming_k>(kernels...);
}

/** @c test_sets_symmetric over Hamming distances. */
template <typename scalar_type_, typename... kernels_types_>
error_stats_t test_hammings_symmetric(kernels_types_... kernels) {
    return test_sets_symmetric<scalar_type_, nk_kernel_hamming_k>(kernels...);
}

/** @c test_sets_packed over Jaccard distances. */
template <typename scalar_type_, typename... kernels_types_>
error_stats_t test_jaccards_packed(kernels_types_... kernels) {
    return test_sets_packed<scalar_type_, nk_kernel_jaccard_k>(kernels...);
}

/** @c test_sets_symmetric over Jaccard distances. */
template <typename scalar_type_, typename... kernels_types_>
error_stats_t test_jaccards_symmetric(kernels_types_... kernels) {
    return test_sets_symmetric<scalar_type_, nk_kernel_jaccard_k>(kernels...);
}

#pragma endregion Set Distances

#pragma region Spatial Distances

enum class spatial_layout_t { packed_k, symmetric_k };

template <typename scalar_type_, nk_kernel_kind_t kind_>
using spatial_result = std::conditional_t<kind_ == nk_kernel_angular_k, typename scalar_type_::angular_output_t,
                                          typename scalar_type_::euclidean_output_t>;

/** Finite distances when the dot or squared norms exceed their range, and non-finite inputs. */
template <typename scalar_type_, nk_kernel_kind_t kind_, spatial_layout_t layout_, typename backend_type_,
          typename launch_type_>
    requires(is_narrow_float<scalar_type_>() &&
             scalar_type_::max_exponent() >= scalar_type_::squared_norm_t::max_exponent())
void expect_spatial_range(error_stats_t &stats, backend_type_ &backend, launch_type_ launch) {
    constexpr bool angular = kind_ == nk_kernel_angular_k;
    using result_t = spatial_result<scalar_type_, kind_>;
    auto results = make_vector<result_t>(backend, 4);
    auto const check = [&](auto const &rows, std::size_t depth, std::size_t stride, double expected, double norms) {
        fill_canary(results);
        if (!stats.expect_status(
                launch(rows.raw_values_data(), 2, depth, stride, results.raw_values_data(), 2 * sizeof(result_t))))
            return;
        accumulate_spatial<scalar_type_, kind_>(stats, results[1], expected, norms, depth);
        if constexpr (layout_ == spatial_layout_t::packed_k)
            accumulate_spatial<scalar_type_, kind_>(stats, results[2], expected, norms, depth);
    };
    if constexpr (angular) {
        constexpr std::size_t depth = 256 * (bf16_terms_near_max_k.size() - 1) + 1;
        std::size_t const stride = backend.row_stride(depth * sizeof(scalar_type_));
        auto rows = make_vector<scalar_type_>(backend, 2 * stride / sizeof(scalar_type_));
        auto const inputs = strided_matrix(rows.data(), 2, depth, stride / sizeof(scalar_type_));
        for (std::size_t term = 0; term < bf16_terms_near_max_k.size(); ++term) {
            inputs.operator[](0, 256 * term) = narrow<scalar_type_>(bf16_terms_near_max_k[term]);
            inputs.operator[](1, 256 * term) = narrow<scalar_type_>(bf16_terms_near_max_k[term] * 0x1p-63);
        }
        check(rows, depth, stride, 0, 0);
    }

    struct range_case_t {
        double first[4], second[4];
        double angular, euclidean;
    };
    double const infinity = std::numeric_limits<double>::infinity(), nan = std::numeric_limits<double>::quiet_NaN();
    range_case_t const cases[] = {
        {{0x1p80, 0x1p80, 0, 0}, {0x1p80, -0x1p80, 0, 0}, 1, 0x1p81},
        {{0x1p64, 0, 0, 0}, {0x1p65, 0, 0, 0}, 0, 0x1p64},
        {{0x1p63, 0, 0, 0}, {-0x1p63, 0, 0, 0}, 2, 0x1p64},
        {{0x1p-75, 0x1p-75, 0x1p-75, 0x1p-75}, {-0x1p-75, -0x1p-75, -0x1p-75, -0x1p-75}, 2, 0x1p-73},
        {{0x1p-75, 0x1p-75, 0x1p-75, 0x1p-75}, {0x1p-76, 0x1p-76, 0x1p-76, 0x1p-76}, 0, 0x1p-75},
        {{1, 0, 0, 0}, {0x1p-75, 0x1p-75, 0x1p-75, 0x1p-75}, 0.5, 1},
        {{-0x1p-70, 0, 0, 0}, {0x1p-70, 0x1p-70, 0x1p-70, 0x1p-70}, 1.5, std::sqrt(7.0) * 0x1p-70},
        {{infinity, 0, 0, 0}, {-infinity, 0, 0, 0}, nan, infinity},
        {{infinity, 0, 0, 0}, {0x1p80, 0, 0, 0}, nan, infinity},
        {{nan, 0x1p80, 0, 0}, {0x1p80, 0, 0, 0}, nan, nan}};
    constexpr std::size_t depth = std::size(cases[0].first);
    std::size_t const stride = backend.row_stride(depth * sizeof(scalar_type_));
    auto rows = make_vector<scalar_type_>(backend, 2 * stride / sizeof(scalar_type_));
    auto const inputs = strided_matrix(rows.data(), 2, depth, stride / sizeof(scalar_type_));
    for (range_case_t const &range : cases) {
        double squared_norms = 0;
        for (std::size_t index = 0; index < depth; ++index) {
            inputs.operator[](0, index) = narrow<scalar_type_>(range.first[index]);
            inputs.operator[](1, index) = narrow<scalar_type_>(range.second[index]);
            squared_norms += range.first[index] * range.first[index] + range.second[index] * range.second[index];
        }
        check(rows, depth, stride, angular ? range.angular : range.euclidean, squared_norms);
    }
}

template <typename scalar_type_>
constexpr int widest_component() {
    if constexpr (nk::a_packed_dtype<scalar_type_>)
        return scalar_type_::is_signed() ? scalar_type_::component_min().raw() : scalar_type_::component_max().raw();
    else return scalar_type_::is_signed() ? scalar_type_::finite_min().raw() : scalar_type_::finite_max().raw();
}

/** Pair the first norm past the signed dot range with a row of −1 so the dot still fits. */
template <typename scalar_type_, nk_kernel_kind_t kind_, typename backend_type_, typename pack_size_kernel_type_,
          typename pack_kernel_type_, typename spatials_kernel_type_>
    requires std::signed_integral<typename scalar_type_::dot_output_t::raw_t>
void expect_packed_squared_norm(error_stats_t &stats, backend_type_ &backend, pack_size_kernel_type_ packed_size_fn,
                                pack_kernel_type_ pack_fn, spatials_kernel_type_ spatials_fn) {
    using dot_t = typename scalar_type_::dot_output_t;
    using squared_norm_t = typename scalar_type_::squared_norm_t;
    using result_t = spatial_result<scalar_type_, kind_>;
    using reference_t = reference_for<scalar_type_>;
    constexpr int lowest = widest_component<scalar_type_>();
    constexpr std::size_t depth = dot_t::finite_max().raw() / (lowest * lowest) + 1;
    constexpr squared_norm_t squared_norm {depth * (lowest * lowest)};
    constexpr std::size_t per_value = nk::dimensions_per_value<scalar_type_>();
    std::size_t const stride = backend.row_stride(depth / per_value * sizeof(scalar_type_));
    auto row = make_vector<scalar_type_>(backend, stride / sizeof(scalar_type_) * per_value);
    auto packed = make_vector<nk::byte_t>(backend, pack_size_bytes(stats, packed_size_fn, 1, depth));
    auto result = make_vector<result_t>(backend, 1);
    std::array<double, per_value> ones;
    ones.fill(-1);
    scalar_type_ query, column = scalar_type_::finite_min();
    encode_values(ones.data(), ones.size(), &query);
    reference_t const first(squared_norm.raw()), second(depth), dot(depth * -lowest);
    double const expected = to_double(spatial_distance<kind_>(dot, first, second));
    for (std::size_t order = 0; order != 2; ++order) {
        std::fill_n(row.values_data(), row.size_values(), column);
        backend.call(pack_fn, row.raw_values_data(), 1, depth, stride, packed.raw_values_data(), 0, 1);
        if (!stats.expect_status(backend.synchronize())) return;
        std::fill_n(row.values_data(), row.size_values(), query);
        fill_canary(result);
        backend.call(kernel_of(spatials_fn), row.raw_values_data(), packed.raw_values_data(), result.raw_values_data(),
                     1, 1, depth, stride, sizeof(result_t), nullptr, 0);
        if (!stats.expect_status(backend.synchronize())) return;
        // The integer sums are exact, so only the distance rounds.
        stats.accumulate_bounded(result[0], expected, result_t::epsilon().raw() * expected);
        std::swap(query, column);
    }
}

/** Launches @p launch, a @p kind_ kernel shaped as for @c expect_angular_edges, over rows x, y and
 *  x again of an integer @p scalar_type_: x repeats the type's widest value and y moves one element
 *  a step toward zero, at the first depth from 1024 up where ‖x‖² passes 2²⁴, so norms and dots no
 *  longer survive a cast to F32. Equal rows must be exactly 0 apart, and x and y within four F32
 *  ulps of their exact angular distance, or one ulp of their exact euclidean one, both relative. */
template <typename scalar_type_, nk_kernel_kind_t kind_, spatial_layout_t layout_, typename backend_type_,
          typename launch_type_>
    requires(nk::is_integral_dtype<scalar_type_>())
void expect_spatial_range(error_stats_t &stats, backend_type_ &backend, launch_type_ launch) {
    constexpr bool angular_ = kind_ == nk_kernel_angular_k;
    using result_t = spatial_result<scalar_type_, kind_>;
    constexpr int widest = widest_component<scalar_type_>();
    constexpr std::size_t rows = 3;
    std::size_t depth = 1024;
    while (widest * widest * to_double(depth) <= std::ldexp(1.0, std::numeric_limits<float>::digits)) depth *= 2;
    std::size_t const dimensions_per_value = nk::dimensions_per_value<scalar_type_>();
    std::size_t const stride = backend.row_stride(depth / dimensions_per_value * sizeof(scalar_type_));
    std::size_t const stride_values = stride / sizeof(scalar_type_);

    std::vector<double> storage(rows * depth, widest);
    nk::matrix_span<double> const values {storage.data(), rows, depth};
    values.operator[](1, depth / 3) -= widest > 0 ? 1 : -1;
    auto codes = make_vector<scalar_type_>(backend, rows * stride_values * dimensions_per_value);
    for (std::size_t row = 0; row != rows; ++row)
        encode_values(values.row(row).data(), depth, codes.values_data() + row * stride_values);
    auto results = make_vector<result_t>(backend, rows * rows);
    if (!stats.expect_status(
            launch(codes.raw_values_data(), rows, depth, stride, results.raw_values_data(), rows * sizeof(result_t))))
        return;

    auto const exact_dot = [&](std::size_t first, std::size_t second) {
        std::int64_t dot = 0;
        for (std::size_t i = 0; i != depth; ++i)
            dot += static_cast<std::int64_t>(values.operator[](first, i) * values.operator[](second, i));
        return dot;
    };
    nk::matrix_view<result_t> const distances {results.data(), rows, rows};
    for (std::size_t i = 0; i != rows; ++i)
        for (std::size_t j = layout_ == spatial_layout_t::symmetric_k ? i + 1 : 0; j != rows; ++j) {
            double const distance = to_double(distances.operator[](i, j));
            std::int64_t const dot = exact_dot(i, j), a_sumsq = exact_dot(i, i), b_sumsq = exact_dot(j, j);
            if (dot == a_sumsq && dot == b_sumsq) {
                stats.expect_true(distance == 0, "equal integer vectors are not exactly 0 apart");
                continue;
            }
            double const expected = to_double(spatial_distance<kind_>(f118_t(dot), f118_t(a_sumsq), f118_t(b_sumsq)));
            stats.expect_true(std::fabs(distance - expected) <=
                                  std::ldexp(expected, (angular_ ? 3 : 1) - std::numeric_limits<float>::digits),
                              "integer vectors one step apart miss their exact distance");
        }
}

/** An orthogonal pair with overflowing and vanishing squared norms, then three subnormal norms. */
template <nk::a_block_scaled_dtype scalar_type_, spatial_layout_t layout_, typename backend_type_,
          typename launch_type_>
    requires(scalar_type_::scale_t::max_exponent() >= scalar_type_::squared_norm_t::max_exponent())
void expect_scaled_angles(error_stats_t &stats, backend_type_ &backend, split_mix_generator_t &generator,
                          launch_type_ launch) {
    using element_t = typename scalar_type_::element_t;
    using scale_t = typename scalar_type_::scale_t;
    using result_t = typename scalar_type_::angular_output_t;
    using reference_t = reference_for<scalar_type_>;
    constexpr std::size_t rows = 3, depth = nk::dimensions_per_value<scalar_type_>();
    constexpr std::size_t per_value = nk::dimensions_per_value<element_t>();
    std::size_t const stride = backend.row_stride(depth / per_value * sizeof(element_t));
    std::size_t const stride_values = stride / sizeof(element_t);
    auto codes = make_vector<element_t>(backend, rows * stride_values * per_value);
    auto scales = random_scales<scalar_type_>(backend, generator, rows, depth, stride, 1.0f);
    auto angles = make_vector<result_t>(backend, rows * rows);
    std::array<double, depth> values;
    values.fill(1);
    encode_values(values.data(), depth, codes.values_data());
    if constexpr (holds_special_values<element_t>()) values.fill(to_double(element_t::positive_min()));
    values[0] = to_double(scalar_type_::component_max());
    encode_values(values.data(), depth, codes.values_data() + stride_values);
    fill_cancelling_blocks<scalar_type_>(codes, scales, 2, stride_values, 1);
    scales.blocks.operator[](0, 0) = narrow<scale_t>(1.0 / to_double(scale_t::positive_min()));
    scales.blocks.operator[](1, 0) = scale_t::positive_min();
    auto const check = [&](std::size_t count) {
        if (!stats.expect_status(launch(scales.operand(codes.raw_values_data()), count, depth, stride,
                                        angles.raw_values_data(), count * sizeof(result_t))))
            return;
        auto const inputs = scales.view(codes.values_data(), count, depth, stride);
        nk::matrix_view<result_t> const actual {angles.data(), count, count};
        for (std::size_t i = 0; i != count; ++i)
            for (std::size_t j = layout_ == spatial_layout_t::symmetric_k ? i + 1 : 0; j != count; ++j) {
                reference_t const first = dot_rows_reference<reference_t>(inputs, i, inputs, i);
                reference_t const second = dot_rows_reference<reference_t>(inputs, j, inputs, j);
                reference_t const dot = dot_rows_reference<reference_t>(inputs, i, inputs, j);
                stats.accumulate_bounded(actual.operator[](i, j), to_double(angular_from_dot(dot, first, second)),
                                         dot == reference_t(0) ? 0 : 8 * result_t::epsilon().raw());
            }
    };
    check(2);
    for (std::size_t row = 0; row != rows; ++row) {
        values.fill(1);
        if (row) std::fill_n(values.data() + (rows - row - 1) * depth / 2, depth / 2, 0.0);
        encode_values(values.data(), depth, codes.values_data() + row * stride_values);
        scales.blocks.operator[](row, 0) = narrow<scale_t>(0x1p-75);
    }
    check(rows);
}

/** Euclidean distances between ones under block scales of 2¹⁰⁰ and 2⁻¹⁰⁰ and a zero row, finite and
 *  nonzero though the squared norms overflow and vanish. */
template <nk::a_block_scaled_dtype scalar_type_, spatial_layout_t layout_, typename backend_type_,
          typename launch_type_>
    requires(scalar_type_::scale_t::max_exponent() >= scalar_type_::squared_norm_t::max_exponent())
void expect_scaled_euclideans(error_stats_t &stats, backend_type_ &backend, split_mix_generator_t &generator,
                              launch_type_ launch) {
    using element_t = typename scalar_type_::element_t;
    using scale_t = typename scalar_type_::scale_t;
    using result_t = typename scalar_type_::euclidean_output_t;
    constexpr std::size_t rows = 3, depth = nk::dimensions_per_value<scalar_type_>();
    constexpr std::size_t per_value = nk::dimensions_per_value<element_t>();
    std::size_t const stride = backend.row_stride(depth / per_value * sizeof(element_t));
    std::size_t const stride_values = stride / sizeof(element_t);
    auto codes = make_vector<element_t>(backend, rows * stride_values * per_value);
    auto scales = random_scales<scalar_type_>(backend, generator, rows, depth, stride, 1.0f);
    auto distances = make_vector<result_t>(backend, rows * rows);
    std::array<double, depth> values;
    values.fill(1);
    encode_values(values.data(), depth, codes.values_data());
    encode_values(values.data(), depth, codes.values_data() + stride_values);
    scales.blocks.operator[](0, 0) = narrow<scale_t>(0x1p100);
    scales.blocks.operator[](1, 0) = narrow<scale_t>(0x1p-100);
    if (!stats.expect_status(launch(scales.operand(codes.raw_values_data()), rows, depth, stride,
                                    distances.raw_values_data(), rows * sizeof(result_t))))
        return;
    nk::matrix_view<result_t> const actual {distances.data(), rows, rows};
    for (std::size_t i = 0; i != rows; ++i)
        for (std::size_t j = layout_ == spatial_layout_t::symmetric_k ? i + 1 : 0; j != rows; ++j) {
            double const expected = i == j ? 0 : std::ldexp(std::sqrt(double(depth)), i && j ? -100 : 100);
            stats.accumulate_bounded(actual.operator[](i, j), expected, 8 * result_t::epsilon().raw() * expected);
        }
}

/** Angles between zeros, ones and, where representable, a NaN value or block scale. */
template <typename scalar_type_, spatial_layout_t layout_, typename backend_type_, typename launch_type_>
void expect_angular_edges(error_stats_t &stats, backend_type_ &backend, split_mix_generator_t &generator,
                          launch_type_ launch) {
    if constexpr (requires { expect_scaled_angles<scalar_type_, layout_>(stats, backend, generator, launch); })
        expect_scaled_angles<scalar_type_, layout_>(stats, backend, generator, launch);
    constexpr nk_block_scaled_format_t format = nk_block_scaled_format_of_dtype(scalar_type_::dtype());
    using scalar_t = typename nk::type_for<format.element_dtype>::type;
    using result_t = typename scalar_type_::angular_output_t;
    constexpr std::size_t rows = format.block_size || nk::a_nan_capable_dtype<scalar_t> ? 4 : 3;
    std::size_t const dimensions_per_value = nk::dimensions_per_value<scalar_t>();
    std::size_t const depth_multiple = nk::dimensions_per_value<scalar_type_>();
    std::size_t const depth = nk::divide_round_up(64, depth_multiple) * depth_multiple;
    std::size_t const stride = backend.row_stride(nk::divide_round_up(depth, dimensions_per_value) * sizeof(scalar_t));
    std::size_t const stride_values = stride / sizeof(scalar_t);

    auto codes = make_vector<scalar_t>(backend, rows * stride_values * dimensions_per_value);
    std::vector<double> values(depth, 1.0);
    for (std::size_t row = 2; row != rows; ++row) {
        if (row == 3 && !format.block_size) values[depth / 2] = std::numeric_limits<double>::quiet_NaN();
        encode_values(values.data(), depth, codes.values_data() + row * stride_values);
    }
    auto scales = random_scales<scalar_type_>(backend, generator, rows, depth, stride, 1.0f);
    if constexpr (format.block_size != 0) scales.blocks.operator[](3, 0) = scalar_type_::scale_t::quiet_nan();
    auto results = make_vector<result_t>(backend, rows * rows);
    if (!stats.expect_status(launch(scales.operand(codes.raw_values_data()), rows, depth, stride,
                                    results.raw_values_data(), rows * sizeof(result_t))))
        return;

    nk::matrix_view<result_t> const distances {results.data(), rows, rows};
    for (std::size_t i = 0; i != rows; ++i)
        for (std::size_t j = layout_ == spatial_layout_t::symmetric_k ? i + 1 : 0; j != rows; ++j) {
            double const angle = to_double(distances.operator[](i, j));
            if (i == 3 || j == 3) stats.expect_true(std::isnan(angle), "a NaN input gives no NaN angle");
            else if (i < 2 && j < 2) stats.accumulate_bounded(distances.operator[](i, j), 0.0, 0.0);
            else if (i < 2 || j < 2) stats.accumulate_bounded(distances.operator[](i, j), 1.0, 0.0);
        }
}

template <typename scalar_type_, nk_kernel_kind_t kind_, spatial_layout_t layout_, typename backend_type_,
          typename launch_type_>
void expect_spatial_edges(error_stats_t &stats, backend_type_ &backend, split_mix_generator_t &generator,
                          launch_type_ launch) {
    if constexpr (kind_ == nk_kernel_angular_k)
        expect_angular_edges<scalar_type_, layout_>(stats, backend, generator, launch);
    else if constexpr (requires { expect_scaled_euclideans<scalar_type_, layout_>(stats, backend, generator, launch); })
        expect_scaled_euclideans<scalar_type_, layout_>(stats, backend, generator, launch);
    if constexpr (requires { expect_spatial_range<scalar_type_, kind_, layout_>(stats, backend, launch); })
        expect_spatial_range<scalar_type_, kind_, layout_>(stats, backend, launch);
}

/** One @c test_spatials_packed case: B packed in two column windows, the second's norms from a pack
 *  not starting at zero, against @c dots_reference and the squared norms of the rows at every
 *  workspace size, after a different column count is refused on the host. */
template <typename scalar_type_, nk_kernel_kind_t kind_, typename backend_type_, typename pack_size_kernel_type_,
          typename pack_kernel_type_, typename spatials_kernel_type_>
void check_spatials_packed_case(error_stats_t &stats, backend_type_ &backend, pack_size_kernel_type_ packed_size_fn,
                                pack_kernel_type_ pack_fn, spatials_kernel_type_ spatials_fn,
                                split_mix_generator_t &generator, matrix_shape_t const &shape) {
    constexpr bool angular = kind_ == nk_kernel_angular_k;
    static constexpr nk_block_scaled_format_t format = nk_block_scaled_format_of_dtype(scalar_type_::dtype());
    using scalar_t = typename nk::type_for<format.element_dtype>::type;
    using result_t = spatial_result<scalar_type_, kind_>;
    using reference_t = reference_for<scalar_type_>;
    std::size_t const dimensions_per_value = nk::dimensions_per_value<scalar_t>();
    std::size_t const depth_multiple = nk::dimensions_per_value<scalar_type_>();
    std::size_t const rows = shape.rows, columns = shape.columns;
    std::size_t const depth = nk::divide_round_up(shape.depth, depth_multiple) * depth_multiple;
    std::size_t const stride = backend.row_stride(nk::divide_round_up(depth, dimensions_per_value) * sizeof(scalar_t));
    std::size_t const stride_values = stride / sizeof(scalar_t);

    auto a = make_vector<scalar_t>(backend, rows * stride_values * dimensions_per_value),
         b = make_vector<scalar_t>(backend, columns * stride_values * dimensions_per_value);
    auto c = make_vector<result_t>(backend, rows * columns);
    auto b_packed = make_vector<nk::byte_t>(backend, pack_size_bytes(stats, packed_size_fn, columns, depth));
    fill_random(generator, a);
    fill_random(generator, b);
    if constexpr (!angular) std::memset(a.raw_values_data(), 0, stride);
    operand_scales<scalar_type_, backend_type_> a_scales = random_scales<scalar_type_>(backend, generator, rows, depth,
                                                                                       stride, 1.5f),
                                                b_scales = random_scales<scalar_type_>(backend, generator, columns,
                                                                                       depth, stride, 0.75f);
    if constexpr (format.scale_dtype == nk_ue8m0_k)
        if (depth >= 2 * format.block_size)
            fill_cancelling_blocks<scalar_type_>(a, a_scales, rows, stride_values, 1),
                fill_cancelling_blocks<scalar_type_>(b, b_scales, columns, stride_values, 0);

    // The norms of the second window's columns come from a pack not starting at zero
    backend.call(pack_fn, b_scales.operand(b.raw_values_data()), columns, depth, stride, b_packed.raw_values_data(), 0,
                 columns / 2);
    backend.call(pack_fn, b_scales.operand(b.raw_values_data()), columns, depth, stride, b_packed.raw_values_data(),
                 columns / 2, columns);
    if (!stats.expect_status(backend.synchronize())) return;
    nk_workspace_t const workspace = workspace_of(stats, backend, spatials_fn, rows, columns, depth);
    auto scratch = make_vector<nk::byte_t>(backend,
                                           workspace.device.fastest_bytes + (workspace.device.fastest_bytes != 0));
    auto dots_expected = make_vector<reference_t>(rows * columns);
    auto a_squared_norms = make_vector<reference_t>(rows), b_squared_norms = make_vector<reference_t>(columns);
    auto const a_rows = a_scales.view(a.values_data(), rows, depth, stride);
    auto const b_rows = b_scales.view(b.values_data(), columns, depth, stride);
    dots_reference(a_rows, b_rows, nk::matrix_span<reference_t> {dots_expected.data(), rows, columns});
    for (std::size_t row = 0; row < rows; ++row)
        a_squared_norms[row] = dot_rows_reference<reference_t>(a_rows, row, a_rows, row);
    for (std::size_t column = 0; column < columns; ++column)
        b_squared_norms[column] = dot_rows_reference<reference_t>(b_rows, column, b_rows, column);
    check_host_contract(backend, [&] {
        backend.call(kernel_of(spatials_fn), a_scales.operand(a.raw_values_data()), b_packed.raw_values_data(),
                     c.raw_values_data(), rows, columns + 1, depth, stride, columns * sizeof(result_t),
                     scratch.raw_values_data(), workspace.device.fastest_bytes);
        stats.expect_true(backend.synchronize() == nk_unexpected_dimensions_k,
                          "packed distances accepted a different column count");
    });
    auto const launch = [&](std::span<nk::byte_t> buffer) {
        fill_canary(c);
        backend.call(kernel_of(spatials_fn), a_scales.operand(a.raw_values_data()), b_packed.raw_values_data(),
                     c.raw_values_data(), rows, columns, depth, stride, columns * sizeof(result_t), buffer.data(),
                     buffer.size());
        return backend.synchronize();
    };
    auto const check = [&] {
        nk::matrix_view<result_t> const actual {c.data(), rows, columns};
        nk::matrix_view<reference_t> const dots {dots_expected.data(), rows, columns};
        for (std::size_t row = 0; row < rows; row++)
            for (std::size_t column = 0; column < columns; column++) {
                reference_t const first = a_squared_norms[row], second = b_squared_norms[column];
                accumulate_spatial<scalar_type_, kind_>(
                    stats, actual.operator[](row, column),
                    spatial_distance<kind_>(dots.operator[](row, column), first, second), reference_t(first + second),
                    depth);
            }
    };
    [[maybe_unused]] bool const accepted = expect_workspace_sizes(stats, workspace, scratch, launch, check);
}

/** Batched angular or euclidean distances, as @p kind_ picks, over @c matrix_shapes through
 *  @c check_spatials_packed_case, after the edge contracts of the type. Row 0 of A is zero for
 *  euclidean, so row 0 of C reads every packed norm back as √‖b‖². MX rows of two blocks or more
 *  pass through @c fill_cancelling_blocks, the last row of A cancelling. */
template <typename scalar_type_, typename backend_type_, nk_kernel_kind_t kind_, typename pack_size_kernel_type_,
          typename pack_kernel_type_, typename spatials_kernel_type_>
error_stats_t test_spatials_packed(pack_size_kernel_type_ packed_size_fn, pack_kernel_type_ pack_fn,
                                   spatials_kernel_type_ spatials_fn) {
    backend_type_ backend = make_backend<backend_type_>();
    error_stats_t stats(comparison_family_t::bounded_k);
    split_mix_generator_t generator(case_stream_key());
    auto const launch = [&](auto operand, std::size_t rows, std::size_t depth, std::size_t stride, auto c,
                            std::size_t c_stride) {
        auto packed = make_vector<nk::byte_t>(backend, pack_size_bytes(stats, packed_size_fn, rows, depth));
        backend.call(pack_fn, operand, rows, depth, stride, packed.raw_values_data(), 0, rows);
        backend.call(kernel_of(spatials_fn), operand, packed.raw_values_data(), c, rows, rows, depth, stride, c_stride,
                     nullptr, 0);
        return backend.synchronize();
    };
    expect_spatial_edges<scalar_type_, kind_, spatial_layout_t::packed_k>(stats, backend, generator, launch);
    if constexpr (requires {
                      expect_packed_squared_norm<scalar_type_, kind_>(stats, backend, packed_size_fn, pack_fn,
                                                                      spatials_fn);
                  })
        expect_packed_squared_norm<scalar_type_, kind_>(stats, backend, packed_size_fn, pack_fn, spatials_fn);
    deadline_t const deadline = test_run.settings.deadline();
    std::vector<matrix_shape_t> const cases = matrix_shapes();
    for (std::size_t trial = 0; trial < cases.size() || deadline.ahead(); ++trial) {
        matrix_shape_t const &shape = cases[trial % cases.size()];
        stats.row = fmt::format("{}, trial {}", shape, trial);
        check_spatials_packed_case<scalar_type_, kind_>(stats, backend, packed_size_fn, pack_fn, spatials_fn, generator,
                                                        shape);
    }
    return stats;
}

/** One @c test_spatials_symmetric case over @p shape's rows against @c dots_symmetric_reference at
 *  every workspace size. */
template <typename scalar_type_, nk_kernel_kind_t kind_, typename backend_type_, typename symmetric_kernel_type_>
void check_spatials_symmetric_case(error_stats_t &stats, backend_type_ &backend, symmetric_kernel_type_ symmetric_fn,
                                   split_mix_generator_t &generator, matrix_shape_t const &shape) {
    static constexpr nk_block_scaled_format_t format = nk_block_scaled_format_of_dtype(scalar_type_::dtype());
    using scalar_t = typename nk::type_for<format.element_dtype>::type;
    using result_t = spatial_result<scalar_type_, kind_>;
    using reference_t = reference_for<scalar_type_>;
    std::size_t const dimensions_per_value = nk::dimensions_per_value<scalar_t>();
    std::size_t const depth_multiple = nk::dimensions_per_value<scalar_type_>();
    std::size_t const count = shape.rows, c_stride = count * sizeof(result_t);
    std::size_t const depth = nk::divide_round_up(shape.depth, depth_multiple) * depth_multiple;
    std::size_t const stride = backend.row_stride(nk::divide_round_up(depth, dimensions_per_value) * sizeof(scalar_t));
    std::size_t const stride_values = stride / sizeof(scalar_t);

    auto a = make_vector<scalar_t>(backend, count * stride_values * dimensions_per_value);
    auto c = make_vector<result_t>(backend, count * count);
    fill_random(generator, a);
    operand_scales<scalar_type_, backend_type_> scales = random_scales<scalar_type_>(backend, generator, count, depth,
                                                                                     stride, 1.5f);
    if constexpr (format.scale_dtype == nk_ue8m0_k)
        if (depth >= 2 * format.block_size) fill_cancelling_blocks<scalar_type_>(a, scales, count, stride_values, 1);

    nk_workspace_t const workspace = workspace_of(stats, backend, symmetric_fn, count, depth, 0, count);
    auto scratch = make_vector<nk::byte_t>(backend,
                                           workspace.device.fastest_bytes + (workspace.device.fastest_bytes != 0));
    auto dots_expected = make_vector<reference_t>(count * count);
    dots_symmetric_reference(scales.view(a.values_data(), count, depth, stride),
                             nk::matrix_span<reference_t> {dots_expected.data(), count, count}, 0, count);
    auto const launch = [&](std::span<nk::byte_t> buffer) {
        fill_canary(c);
        backend.call(kernel_of(symmetric_fn), scales.operand(a.raw_values_data()), count, depth, stride,
                     c.raw_values_data(), c_stride, 0, count, buffer.data(), buffer.size());
        return backend.synchronize();
    };
    auto const check = [&] {
        nk::matrix_view<result_t> const actual {c.data(), count, count};
        nk::matrix_view<reference_t> const dots {dots_expected.data(), count, count};
        for (std::size_t row = 0; row < count; row++)
            for (std::size_t column = row; column < count; column++) {
                reference_t const first = dots.operator[](row, row), second = dots.operator[](column, column);
                reference_t const distance = row == column
                                                 ? reference_t(0)
                                                 : spatial_distance<kind_>(dots.operator[](row, column), first, second);
                accumulate_spatial<scalar_type_, kind_>(stats, actual.operator[](row, column), distance,
                                                        reference_t(first + second), depth);
            }
        expect_symmetric_untouched<result_t>(stats, c, count, c_stride, 0, count);
    };
    [[maybe_unused]] bool const accepted = expect_workspace_sizes(stats, workspace, scratch, launch, check);
}

/** Symmetric angular or euclidean distances, as @p kind_ picks, over @c matrix_shapes through
 *  @c check_spatials_symmetric_case: the upper triangle, zeros on the diagonal, and untouched below
 *  it. MX vectors of two blocks or more pass through @c fill_cancelling_blocks, the last of them
 *  cancelling its products. */
template <typename scalar_type_, typename backend_type_, nk_kernel_kind_t kind_, typename symmetric_kernel_type_>
error_stats_t test_spatials_symmetric(symmetric_kernel_type_ symmetric_fn) {
    backend_type_ backend = make_backend<backend_type_>();
    error_stats_t stats(comparison_family_t::bounded_k);
    split_mix_generator_t generator(case_stream_key());
    auto const launch = [&](auto operand, std::size_t rows, std::size_t depth, std::size_t stride, auto c,
                            std::size_t c_stride) {
        backend.call(kernel_of(symmetric_fn), operand, rows, depth, stride, c, c_stride, 0, rows, nullptr, 0);
        return backend.synchronize();
    };
    expect_spatial_edges<scalar_type_, kind_, spatial_layout_t::symmetric_k>(stats, backend, generator, launch);
    deadline_t const deadline = test_run.settings.deadline();
    std::vector<matrix_shape_t> const cases = matrix_shapes();
    for (std::size_t trial = 0; trial < cases.size() || deadline.ahead(); ++trial) {
        matrix_shape_t const &shape = cases[trial % cases.size()];
        stats.row = fmt::format("{}, trial {}", shape, trial);
        check_spatials_symmetric_case<scalar_type_, kind_>(stats, backend, symmetric_fn, generator, shape);
    }
    return stats;
}

/** @c test_spatials_packed over angular distances. */
template <typename scalar_type_, typename backend_type_ = host_backend_t, typename... kernels_types_>
error_stats_t test_angulars_packed(kernels_types_... kernels) {
    return test_spatials_packed<scalar_type_, backend_type_, nk_kernel_angular_k>(kernels...);
}

/** @c test_spatials_symmetric over angular distances. */
template <typename scalar_type_, typename backend_type_ = host_backend_t, typename... kernels_types_>
error_stats_t test_angulars_symmetric(kernels_types_... kernels) {
    return test_spatials_symmetric<scalar_type_, backend_type_, nk_kernel_angular_k>(kernels...);
}

/** @c test_spatials_packed over euclidean distances. */
template <typename scalar_type_, typename backend_type_ = host_backend_t, typename... kernels_types_>
error_stats_t test_euclideans_packed(kernels_types_... kernels) {
    return test_spatials_packed<scalar_type_, backend_type_, nk_kernel_euclidean_k>(kernels...);
}

/** @c test_spatials_symmetric over euclidean distances. */
template <typename scalar_type_, typename backend_type_ = host_backend_t, typename... kernels_types_>
error_stats_t test_euclideans_symmetric(kernels_types_... kernels) {
    return test_spatials_symmetric<scalar_type_, backend_type_, nk_kernel_euclidean_k>(kernels...);
}
#pragma endregion Spatial Distances

#pragma region Attention

/** Writes into @p errors the most a block-scaled score errs by per query token and head over the
 *  keys it sees: the largest Σ|qᵢ · kᵢ| of the decoded @p queries and @p keys, which bounds the
 *  score too, times the softmax scale and both parts of @c nk_attention_score_error_bound. */
template <typename scalar_type_, typename backend_type_>
void attention_score_errors(nk::matrix_view<nk_f64_t> queries, nk::matrix_view<nk_f64_t> keys,
                            attention_segments<backend_type_> const &segments, attention_layout_t const &layout,
                            std::size_t keys_before, std::size_t keys_after, nk::matrix_span<nk_f64_t> errors) {
    std::size_t const depth = layout.depth, group = layout.head_count / layout.key_value_head_count;
    nk_error_bound_t const score_bound = nk_attention_score_error_bound(scalar_type_::dtype(), depth);
    nk_f64_t const bound = layout.scale * (score_bound.relative + score_bound.magnitude);
    for (std::size_t segment = 0; segment < segments.count(); segment++)
        for (std::size_t row = 0; row < segments.queries(segment); row++) {
            auto const [key_begin, key_end] = attention_visible_keys(
                row, segments.queries(segment), segments.lengths[segment], keys_before, keys_after);
            std::size_t const token = segments.query_offsets[segment] + row;
            for (std::size_t head = 0; head < layout.head_count; head++) {
                nk::range_t const query_channels(head * depth, head * depth + depth),
                    key_channels(head / group * depth, head / group * depth + depth);
                nk::vector_view<nk_f64_t> const query =
                    queries.operator[](token, query_channels, nk::slice).as_vector();
                nk_f64_t largest = 0;
                for (std::size_t key = key_begin; key < key_end; key++) {
                    std::size_t const key_token = segments.key_offsets[segment] + key;
                    nk::vector_view<nk_f64_t> const key_row =
                        keys.operator[](key_token, key_channels, nk::slice).as_vector();
                    nk_f64_t magnitude = 0;
                    for (std::size_t channel = 0; channel < depth; channel++)
                        magnitude += std::fabs(query[channel] * key_row[channel]);
                    largest = nk::max_of(largest, magnitude);
                }
                errors.operator[](token, head) = bound * largest;
            }
        }
}

/** Writes into @p errors, laid out like the outputs, the most each output element errs by when
 *  every softmax weight times its V block scale, @c weight × v_scale, misses by up to a quarter of
 *  itself or a 24th of the largest in its block of 16 keys and 16 channels, as E2M1 weights folded
 *  with V's scales round under that block's scale: each bound over its V scale, times the value's
 *  code, over the weights' sum, so a single misplaced weight shows. */
template <typename backend_type_, typename scales_type_>
void attention_weight_errors(nk::matrix_view<nk_f64_t> queries, nk::matrix_view<nk_f64_t> keys,
                             nk::matrix_view<nk_f64_t> values, scales_type_ const &value_scales,
                             attention_segments<backend_type_> const &segments, attention_layout_t const &layout,
                             std::size_t keys_before, std::size_t keys_after, nk::matrix_span<nk_f64_t> errors) {
    std::size_t const depth = layout.depth, group = layout.head_count / layout.key_value_head_count;
    std::size_t const channel_blocks = depth / 16;
    std::vector<nk_f64_t> weights;
    nk::matrix<nk_f64_t> folded_values, maxima;
    for (std::size_t segment = 0; segment < segments.count(); segment++)
        for (std::size_t row = 0; row < segments.queries(segment); row++) {
            auto const [key_begin, key_end] = attention_visible_keys(
                row, segments.queries(segment), segments.lengths[segment], keys_before, keys_after);
            std::size_t const token = segments.query_offsets[segment] + row, first_key = segments.key_offsets[segment];
            for (std::size_t head = 0; head < layout.head_count; head++) {
                for (std::size_t channel = 0; channel < depth; channel++)
                    errors.operator[](token, head * depth + channel) = 0;
                if (key_begin == key_end) continue;
                std::size_t const key_column = head / group * depth;
                nk::range_t const query_channels(head * depth, head * depth + depth),
                    key_channels(key_column, key_column + depth);
                nk::vector_view<nk_f64_t> const query =
                    queries.operator[](token, query_channels, nk::slice).as_vector();
                // Keys count from the segment's first, so 16-key blocks align as the panels do
                weights.assign(key_end, 0.0);
                auto const folded = resize_matrix(folded_values, key_end, channel_blocks);
                auto const block_maxima = resize_matrix(maxima, nk::divide_round_up(key_end, 16), channel_blocks);
                std::fill_n(block_maxima.data(), block_maxima.numel(), 0.0);
                nk_f64_t maximum = -std::numeric_limits<nk_f64_t>::infinity(), sum = 0;
                for (std::size_t key = key_begin; key < key_end; key++) {
                    nk::vector_view<nk_f64_t> const key_row =
                        keys.operator[](first_key + key, key_channels, nk::slice).as_vector();
                    nk_f64_t score = 0;
                    for (std::size_t channel = 0; channel < depth; channel++)
                        score += query[channel] * key_row[channel];
                    weights[key] = layout.scale * score, maximum = nk::max_of(maximum, weights[key]);
                }
                for (std::size_t key = key_begin; key < key_end; key++) {
                    weights[key] = std::exp(weights[key] - maximum), sum += weights[key];
                    for (std::size_t block = 0; block != channel_blocks; ++block) {
                        nk_f64_t const v_scale = to_double(
                            value_scales.blocks.operator[](first_key + key, key_column / 16 + block));
                        nk_f64_t &largest = block_maxima.operator[](key / 16, block);
                        folded.operator[](key, block) = weights[key] * v_scale;
                        largest = nk::max_of(largest, folded.operator[](key, block));
                    }
                }
                for (std::size_t key = key_begin; key < key_end; key++) {
                    nk::vector_view<nk_f64_t> const value =
                        values.operator[](first_key + key, key_channels, nk::slice).as_vector();
                    for (std::size_t channel = 0; channel < depth; channel++) {
                        std::size_t const block = channel / 16;
                        nk_f64_t const weight_scale = folded.operator[](key, block);
                        if (value[channel] == 0 || weight_scale == 0) continue;
                        nk_f64_t const bound = nk::max_of(weight_scale / 4,
                                                          block_maxima.operator[](key / 16, block) / 24);
                        // The value over its V scale leaves the tensor scale and the code
                        errors.operator[](token, head * depth + channel) += bound / weight_scale * weights[key] *
                                                                            std::fabs(value[channel]) / sum;
                    }
                }
            }
        }
}

/** Expects every log-sum-exp within the scale threshold of its reference, relative to its magnitude
 *  past 1, or within what weights off by @p weights_error of their sum move it by, plus its entry
 *  of @p score_errors, and exactly the reference's −∞ on rows that see no keys. */
template <typename actual_vector_type_, typename expected_vector_type_>
void expect_log_sum_exp(error_stats_t &stats, actual_vector_type_ const &actual, expected_vector_type_ const &expected,
                        double weights_error, nk::matrix_view<nk_f64_t> score_errors = {}) {
    double const rounding = std::log1p(weights_error);
    bool held = true;
    for (std::size_t index = 0; index < actual.size_values(); index++) {
        double const reference = to_double(expected[index]);
        // Scores off by ε move a log-sum-exp by at most ε
        double const bound = nk::max_of(test_run.settings.scale_threshold * nk::max_of(1.0, std::fabs(reference)),
                                        rounding) +
                             (score_errors.empty() ? 0 : score_errors[index]);
        held = held && bound_ratio(actual[index], reference, bound) <= 1;
    }
    stats.expect_true(held, "log-sum-exp");
}

/** Give one segment a NaN scale in its first query, last key's last block and first value. */
template <nk::a_block_scaled_dtype scalar_type_, typename backend_type_>
void place_attention_nan_scales(operand_scales<scalar_type_, backend_type_> &queries,
                                operand_scales<scalar_type_, backend_type_> &keys,
                                operand_scales<scalar_type_, backend_type_> &values,
                                attention_segments<backend_type_> const &segments, std::size_t segment) {
    using scale_t = typename scalar_type_::scale_t;
    std::size_t const first = segments.key_offsets[segment], last = first + segments.lengths[segment] - 1;
    queries.blocks.operator[](segments.query_offsets[segment], 0) = scale_t::quiet_nan();
    keys.blocks.operator[](last, keys.blocks.extent(1) - 1) = scale_t::quiet_nan();
    values.blocks.operator[](first, 0) = scale_t::quiet_nan();
}

/** Separate weights by channel and vary the tensor scale to both extremes. */
template <nk::a_block_scaled_dtype scalar_type_, typename backend_type_>
    requires(scalar_type_::has_tensor_scale())
void fill_attention_scales(error_stats_t &stats, attention_case_t const &test_case,
                           attention_segments<backend_type_> const &segments, attention_layout_t const &layout,
                           backend_vector<typename scalar_type_::element_t, backend_type_> &queries,
                           backend_vector<typename scalar_type_::element_t, backend_type_> &keys,
                           backend_vector<typename scalar_type_::element_t, backend_type_> &values,
                           operand_scales<scalar_type_, backend_type_> &query_scales,
                           operand_scales<scalar_type_, backend_type_> &key_scales,
                           operand_scales<scalar_type_, backend_type_> &value_scales) {
    using element_t = typename scalar_type_::element_t;
    using scale_t = typename scalar_type_::scale_t;
    constexpr std::size_t block_size = scalar_type_::dimensions_per_value(),
                          per_value = element_t::dimensions_per_value();
    std::size_t const key_values = layout.key_value_width() / per_value;
    float const largest = static_cast<float>(element_t::component_max());
    fill_cancelling_blocks<scalar_type_>(queries, query_scales, segments.query_tokens(),
                                         layout.query_width() / per_value, 0);
    fill_cancelling_blocks<scalar_type_>(keys, key_scales, segments.key_tokens(), key_values, 1);
    if (test_case.value_scale == attention_value_scale_t::near_one_k) {
        // Each key's weight lands in a separate channel under the smallest block scale.
        stats.expect_status(values.fill_zeros());
        stats.expect_status(value_scales.blocks.fill(std::numeric_limits<scale_t>::denorm_min()));
        for (std::size_t segment = 0; segment != segments.count(); ++segment)
            for (std::size_t key = 0; key < nk::min_of<std::size_t>(segments.lengths[segment], layout.depth); ++key)
                for (std::size_t head = 0; head != layout.key_value_head_count; ++head) {
                    std::size_t const row = segments.key_offsets[segment] + key;
                    values[row * layout.key_value_width() + head * layout.depth + key] =
                        element_code_reference<element_t>(1.0f);
                }
        // Only separate rounding keeps the second weight beside the largest scale.
        if (test_case.unmasked() && segments.key_offsets[1] < segments.key_tokens() &&
            segments.lengths[0] > block_size && layout.depth >= 2 * block_size) {
            std::size_t const first = segments.key_offsets[0], second = first + block_size;
            std::fill_n(keys.values_data() + first * key_values, segments.lengths[0] * key_values, element_t {});
            for (std::size_t head = 0; head != layout.key_value_head_count; ++head) {
                std::size_t const channel = head * layout.depth, block = channel / block_size;
                keys[first * layout.key_value_width() + channel] = element_code_reference<element_t>(largest);
                keys[second * layout.key_value_width() + channel] = element_code_reference<element_t>(4.0f);
                key_scales.blocks.operator[](first, block) = scale_t::finite_max();
                key_scales.blocks.operator[](second, block) = scale_t::finite_max();
                value_scales.blocks.operator[](first, block + 1) = scale_t::finite_max();
            }
            // Equal halves still cancel against the last key row.
            for (std::size_t token = segments.query_offsets[0]; token != segments.query_offsets[1]; ++token)
                for (std::size_t head = 0; head != layout.head_count; ++head) {
                    std::size_t const channel = token * layout.query_width() + head * layout.depth;
                    std::fill_n(queries.values_data() + channel / per_value, block_size / per_value, element_t {});
                    queries[channel] = element_code_reference<element_t>(largest);
                    queries[channel + block_size / 2] = element_code_reference<element_t>(largest);
                    query_scales.blocks.operator[](token, head * layout.depth / block_size) = scale_t::finite_max();
                }
        }
    }
    else if (test_case.value_scale == attention_value_scale_t::largest_k)
        value_scales.tensor_scale[0] = f32_t(0x1.8p126f / (largest * narrow_to_f32(scale_t::finite_max())));
    else {
        value_scales.tensor_scale[0] = f32_t(std::numeric_limits<float>::denorm_min());
        if (test_case.batch != attention_batch_t::decode_k) return;
        // Two equally weighted values of 2 average to 2⁻¹⁴⁸ under the 2⁻¹⁴⁹ tensor scale.
        stats.expect_status(queries.fill_zeros());
        for (std::size_t channel = 0; channel != values.size(); ++channel)
            values[channel] = element_code_reference<element_t>(2.0f);
        stats.expect_status(value_scales.blocks.fill(narrow<scale_t>(1.0f)));
    }
}

/** Spread scales beyond one plane's rebasing window, then cross the high query and key blocks. */
template <nk::a_block_scaled_dtype scalar_type_, typename backend_type_>
    requires(!scalar_type_::has_tensor_scale())
void fill_attention_scales(error_stats_t &stats, attention_case_t const &test_case,
                           attention_segments<backend_type_> const &segments, attention_layout_t const &layout,
                           backend_vector<typename scalar_type_::element_t, backend_type_> &,
                           backend_vector<typename scalar_type_::element_t, backend_type_> &,
                           backend_vector<typename scalar_type_::element_t, backend_type_> &,
                           operand_scales<scalar_type_, backend_type_> &query_scales,
                           operand_scales<scalar_type_, backend_type_> &key_scales,
                           operand_scales<scalar_type_, backend_type_> &value_scales) {
    using scale_t = typename scalar_type_::scale_t;
    if (layout.depth >= 2 * scalar_type_::dimensions_per_value()) {
        for (auto row : {query_scales.blocks.row(0), key_scales.blocks.row(0), value_scales.blocks.row(0),
                         query_scales.blocks.row(segments.query_tokens() - 1)}) {
            row[0] = narrow<scale_t>(0x1p-90f);
            row[1] = narrow<scale_t>(0x1p3f);
        }
        // Crossed scales overflow the fourth segment's multipliers while its scores stay finite.
        if (segments.count() >= 4) {
            auto const cross = [&stats](auto &blocks, auto const &offsets, std::size_t high) {
                for (std::size_t row = offsets[3]; row != offsets[4]; ++row) {
                    stats.expect_status(blocks.row(row).fill(narrow<scale_t>(0x1p8f)));
                    blocks.operator[](row, high) = narrow<scale_t>(0x1p97f);
                }
            };
            cross(query_scales.blocks, segments.query_offsets, 0);
            cross(key_scales.blocks, segments.key_offsets, 1);
        }
    }
    if (test_case.batch == attention_batch_t::mixed_segments_k)
        place_attention_nan_scales(query_scales, key_scales, value_scales, segments, 4);
}

/** One @c test_attention_packed case: the whole query tokens × heads grid in one call and in
 *  shuffled windows, against @c reference_attention_gradients at every workspace size, after a
 *  segment count past the batch is refused on the host. */
template <typename scalar_type_, attention_weights_t weights_, typename backend_type_, typename pack_size_kernel_type_,
          typename pack_kernel_type_, typename attention_kernel_type_>
void check_attention_packed_case(error_stats_t &stats, backend_type_ &backend, pack_size_kernel_type_ packed_size_fn,
                                 pack_kernel_type_ pack_fn, attention_kernel_type_ attention_fn,
                                 split_mix_generator_t &generator, attention_case_t const &test_case) {
    static constexpr nk_block_scaled_format_t format = nk_block_scaled_format_of_dtype(scalar_type_::dtype());
    using scalar_t = typename nk::type_for<format.element_dtype>::type;
    using result_t = typename scalar_type_::attention_output_t;
    std::size_t const depth_multiple = nk::dimensions_per_value<scalar_type_>();
    attention_gradients_t reference;
    nk::matrix<nk_f64_t> value_values, query_values, key_values, score_errors, weight_errors;
    nk_error_bound_t const weights_bound = nk_attention_weights_error_bound(scalar_type_::dtype());
    // E2M1 weights are bounded one by one through `attention_weight_errors` instead
    double const weights_relative =
        weights_ == attention_weights_t::unquantized_k || weights_ == attention_weights_t::bits_2_k
            ? weights_bound.relative
            : nk::max_of(weights_bound.relative, std::ldexp(1.0, -static_cast<int>(weights_)));
    auto const segments = test_case.batch == attention_batch_t::decode_k
                              ? make_attention_segments(backend, {test_case.main_length}, {1})
                          : test_case.batch == attention_batch_t::many_segments_k
                              ? make_many_attention_segments(backend, generator)
                              : make_attention_segments(backend, {test_case.main_length, 0, 33, 5, 60},
                                                        {attention_main_queries(test_case.main_length), 2, 1, 9, 60},
                                                        {5, 2, 0, 3, 0});
    attention_layout_t const layout {attention_key_value_heads_k * test_case.heads_per_key_value_head,
                                     attention_key_value_heads_k,
                                     nk::divide_round_up(test_case.depth, depth_multiple) * depth_multiple, 0.05f};
    std::size_t const query_tokens = segments.query_tokens(), key_tokens = segments.key_tokens();
    // No row sees more keys than the batch holds, each off by the absolute term at most
    double const weights_error = weights_relative + key_tokens * weights_bound.absolute;
    std::size_t const query_stride = attention_row_bytes<scalar_t>(layout.query_width()),
                      key_value_stride = attention_row_bytes<scalar_t>(layout.key_value_width()),
                      output_stride = layout.query_width() * sizeof(result_t);
    std::vector<std::size_t> bounds {0, NUMKONG_SIZE_MAX}, windows {0, 1, 2, 3, 4, 5};
    std::uniform_int_distribution<std::size_t> bound_distribution(0, query_tokens * layout.head_count);
    while (bounds.size() < windows.size() + 1) bounds.push_back(bound_distribution(generator));
    std::sort(bounds.begin(), bounds.end());
    std::shuffle(windows.begin(), windows.end(), generator);

    auto queries = make_vector<scalar_t>(backend, query_tokens * layout.query_width());
    auto keys = make_vector<scalar_t>(backend, key_tokens * layout.key_value_width()),
         values = make_vector<scalar_t>(backend, key_tokens * layout.key_value_width());
    fill_random(generator, queries), fill_random(generator, keys), fill_random(generator, values);
    // Small tensor scales keep scores near one even at the largest block scale.
    auto query_scales = random_scales<scalar_type_>(backend, generator, query_tokens, layout.query_width(),
                                                    query_stride, 0x1.8p-8f);
    auto key_scales = random_scales<scalar_type_>(backend, generator, key_tokens, layout.key_value_width(),
                                                  key_value_stride, 0x1.8p-9f),
         value_scales = random_scales<scalar_type_>(backend, generator, key_tokens, layout.key_value_width(),
                                                    key_value_stride, 1.25f);
    if constexpr (nk::a_block_scaled_dtype<scalar_type_>) {
        fill_attention_scales(stats, test_case, segments, layout, queries, keys, values, query_scales, key_scales,
                              value_scales);
        // NaN V scales on the 60-token segment's last key, where the rows split runs, and on the
        // 33-key decode's key 16, where the positions split runs, each masked from some rows
        if (test_case.batch == attention_batch_t::mixed_segments_k) {
            value_scales.blocks.operator[](segments.key_offsets[4] + segments.lengths[4] - 1, 0) =
                scalar_type_::scale_t::quiet_nan();
            value_scales.blocks.operator[](segments.key_offsets[2] + 16, 0) = scalar_type_::scale_t::quiet_nan();
        }
    }
    auto key_value_packed = make_vector<nk::byte_t>(
        backend, pack_size_bytes(stats, packed_size_fn, layout.key_value_head_count, layout.depth, key_tokens,
                                 segments.count()));
    // Allocated before any launch: Windows faults on host writes to managed memory then
    auto output = make_vector<result_t>(backend, query_tokens * layout.query_width()),
         windowed_output = make_vector<result_t>(backend, query_tokens * layout.query_width());
    auto log_sum_exp = make_vector<result_t>(backend, query_tokens * layout.head_count),
         windowed_log_sum_exp = make_vector<result_t>(backend, query_tokens * layout.head_count);
    nk_workspace_t const workspace = workspace_of(stats, backend, attention_fn, layout.head_count,
                                                  layout.key_value_head_count, layout.depth, query_tokens,
                                                  test_case.keys_before, test_case.keys_after);
    auto scratch = make_vector<nk::byte_t>(backend,
                                           workspace.device.fastest_bytes + (workspace.device.fastest_bytes != 0));

    pack_attention_in_two_windows(backend, pack_fn, keys, values, key_scales, value_scales, segments, layout,
                                  key_value_packed);
    if (!stats.expect_status(backend.synchronize())) return;
    nk::matrix_span<nk_f64_t> const values_view = resize_matrix(value_values, key_tokens, layout.key_value_width());
    nk::matrix_span<nk_f64_t> const queries_view = resize_matrix(query_values, query_tokens, layout.query_width());
    nk::matrix_span<nk_f64_t> const keys_view = resize_matrix(key_values, key_tokens, layout.key_value_width());
    nk::matrix_span<nk_f64_t> const errors_view = resize_matrix(score_errors, format.block_size ? query_tokens : 0,
                                                                layout.head_count);
    nk::matrix_span<nk_f64_t> const weight_errors_view = resize_matrix(
        weight_errors, weights_ == attention_weights_t::bits_2_k ? query_tokens : 0, layout.query_width());
    decode_scaled_rows<scalar_type_>(values, value_scales, values_view);
    decode_scaled_rows<scalar_type_>(queries, query_scales, queries_view);
    decode_scaled_rows<scalar_type_>(keys, key_scales, keys_view);
    reference_attention_gradients(queries_view, keys_view, values_view, {}, segments, layout, test_case.keys_before,
                                  test_case.keys_after, reference);
    if constexpr (nk::a_block_scaled_dtype<scalar_type_>)
        attention_score_errors<scalar_type_>(queries_view, keys_view, segments, layout, test_case.keys_before,
                                             test_case.keys_after, errors_view);
    if constexpr (weights_ == attention_weights_t::bits_2_k)
        attention_weight_errors(queries_view, keys_view, values_view, value_scales, segments, layout,
                                test_case.keys_before, test_case.keys_after, weight_errors_view);
    auto const attend = [&](auto &into, auto &into_log_sum_exp, std::size_t token_count, std::size_t tasks_begin,
                            std::size_t tasks_end, std::span<nk::byte_t> buffer) {
        backend.call(kernel_of(attention_fn), layout.head_count, layout.key_value_head_count, layout.depth,
                     segments.query_offsets.values_data(), token_count, layout.scale, test_case.keys_before,
                     test_case.keys_after, query_scales.operand(queries.raw_values_data()), query_stride,
                     key_value_packed.raw_values_data(), into.raw_values_data(), output_stride,
                     into_log_sum_exp.raw_values_data(), tasks_begin, tasks_end, buffer.data(), buffer.size());
    };
    check_host_contract(backend, [&] {
        attend(output, log_sum_exp, query_tokens + 1, 0, NUMKONG_SIZE_MAX,
               {scratch.data(), workspace.device.fastest_bytes});
        stats.expect_true(backend.synchronize() == nk_unexpected_dimensions_k,
                          "attention accepted a query count its offsets do not end at");
    });
    auto const launch = [&](std::span<nk::byte_t> buffer) {
        fill_canary(output), fill_canary(windowed_output);
        fill_canary(log_sum_exp), fill_canary(windowed_log_sum_exp);
        attend(output, log_sum_exp, query_tokens, 0, NUMKONG_SIZE_MAX, buffer);
        for (std::size_t window : windows)
            attend(windowed_output, windowed_log_sum_exp, query_tokens, bounds[window], bounds[window + 1], buffer);
        return backend.synchronize();
    };
    auto const check = [&] {
        accumulate_attention(stats, output, reference.output, values_view, errors_view, layout.depth, weights_error,
                             weight_errors_view);
        accumulate_attention(stats, windowed_output, reference.output, values_view, errors_view, layout.depth,
                             weights_error, weight_errors_view);
        expect_log_sum_exp(stats, log_sum_exp, reference.log_sum_exp, weights_error, errors_view);
        expect_log_sum_exp(stats, windowed_log_sum_exp, reference.log_sum_exp, weights_error, errors_view);
    };
    [[maybe_unused]] bool const accepted = expect_workspace_sizes(stats, workspace, scratch, launch, check);
}

/** Ragged attention over @c attention_cases against the F64 forward of
 *  @c reference_attention_gradients, under every case's band. Every case's batch holds the long
 *  segment with about half as many queries, a pad of two queries without keys, a one-query
 *  decode, five keys under nine queries, and a 60-token prefill, so each segment offsets its
 *  queries differently. The main, pad and five-key segments keep spare rows in their key slots,
 *  which the pack must leave out. The pack runs in two task windows, and random windows of the
 *  query tokens × heads grid, run in shuffled order and clipped to it, must meet the same bounds as
 *  one call over the grid. Block-scaled formats round each depth up to a whole block, and MX
 *  queries, keys and values of two blocks or more spread their first two scales past the window
 *  an MX plane rebases across, as does the last query row against rebased planes. The fourth
 *  segment's MX query and key rows hold 2⁸ blocks but for a 2⁹⁷ first block in queries and second
 *  in keys, so its first head's score multiplier overflows while its scores stay finite. The
 *  60-token segment holds a NaN MX scale in its first query's and first value's head-0 block and in
 *  its last key's last block, and a NaN block scale of either kind in its last value's head-0
 *  block, as the 33-key segment does in its 17th value's, so the rows and channels that see one
 *  come out NaN and every other one as without it.
 *  Block-scaled outputs and log-sum-exps widen by @c attention_score_errors through the softmax,
 *  and every output by the weights rounding of @c nk_attention_weights_error_bound, or for E2M1
 *  weights by @c attention_weight_errors, weight by weight. */
template <typename scalar_type_, typename backend_type_ = host_backend_t,
          attention_weights_t weights_ = attention_weights_t::unquantized_k, typename pack_size_kernel_type_,
          typename pack_kernel_type_, typename attention_kernel_type_>
error_stats_t test_attention_packed(pack_size_kernel_type_ packed_size_fn, pack_kernel_type_ pack_fn,
                                    attention_kernel_type_ attention_fn) {
    backend_type_ backend = make_backend<backend_type_>();
    error_stats_t stats(comparison_family_t::bounded_k);
    split_mix_generator_t generator(case_stream_key());
    deadline_t const deadline = test_run.settings.deadline();
    std::vector<attention_case_t> const cases = attention_cases();
    for (std::size_t trial = 0; trial < cases.size() || deadline.ahead(); ++trial) {
        attention_case_t const &test_case = cases[trial % cases.size()];
        stats.row = fmt::format("{}, trial {}", test_case, trial);
        check_attention_packed_case<scalar_type_, weights_>(stats, backend, packed_size_fn, pack_fn, attention_fn,
                                                            generator, test_case);
    }
    return stats;
}

/** Refuses an append window that splits a segment's K/V heads. Then appends rows to a pack whose
 *  slots keep spare rows, in two windows of whole segments, and expects every byte of a fresh pack
 *  of the grown segments. Then appends five rows where four fit and expects the full slot's lengths
 *  and rows with only the header and directory apart: the overflow flag, which rewriting them from
 *  the full slot clears. MX rows appended to the first segment leave its planes' exponent window
 *  and those of the third raise their base, so both re-encode. NVFP4 rows under another key tensor
 *  scale than the pack's are left out, which @p packed_shape_fn reports past the next valid append
 *  and until the next pack, as it reports the overflow, and the byte comparison after shows they
 *  wrote nothing. Every step checks the shape it reads and the slots and key counts it locates. */
template <typename scalar_type_, typename backend_type_ = host_backend_t, typename pack_size_kernel_type_,
          typename packed_shape_kernel_type_, typename pack_kernel_type_, typename append_kernel_type_>
error_stats_t test_attention_append(pack_size_kernel_type_ packed_size_fn, packed_shape_kernel_type_ packed_shape_fn,
                                    pack_kernel_type_ pack_fn, append_kernel_type_ append_fn) {
    constexpr nk_block_scaled_format_t format = nk_block_scaled_format_of_dtype(scalar_type_::dtype());
    using scalar_t = typename nk::type_for<format.element_dtype>::type;
    using scale_t = typename operand_scales<scalar_type_, backend_type_>::scale_t;
    backend_type_ backend = make_backend<backend_type_>();
    error_stats_t stats(comparison_family_t::bounded_k);
    split_mix_generator_t generator(case_stream_key());
    attention_layout_t const layout {attention_key_value_heads_k, attention_key_value_heads_k, 128, 0.05f};
    std::size_t const width = layout.key_value_width(), stride = attention_row_bytes<scalar_t>(width);
    std::vector<nk_u32_t> const before {5, 0, 63, 7}, appended {3, 2, 1, 0}, after {8, 2, 64, 7}, full {12, 2, 64, 7},
        slots {12, 2, 66, 9};
    auto const spare = [&](std::vector<nk_u32_t> const &lengths) {
        std::vector<nk_u32_t> rows(lengths.size());
        for (std::size_t segment = 0; segment != lengths.size(); ++segment)
            rows[segment] = slots[segment] - lengths[segment];
        return rows;
    };
    std::vector<nk_u32_t> const queries(slots.size(), 1);
    auto const segments = make_attention_segments(backend, before, queries, spare(before));
    std::size_t const key_tokens = segments.key_tokens();
    auto keys = make_vector<scalar_t>(backend, key_tokens * width),
         values = make_vector<scalar_t>(backend, key_tokens * width);
    fill_random(generator, keys), fill_random(generator, values);
    float key_tensor_scale = 0x1.8p-9f;
    float const value_tensor_scale = 1.25f;
    auto key_scales = random_scales<scalar_type_>(backend, generator, key_tokens, width, stride, key_tensor_scale),
         value_scales = random_scales<scalar_type_>(backend, generator, key_tokens, width, stride, value_tensor_scale);
    if constexpr (std::numeric_limits<scale_t>::max_exponent == std::numeric_limits<float>::max_exponent) {
        for (auto *scales : {&key_scales, &value_scales}) {
            scales->blocks.operator[](segments.key_offsets[0] + before[0], 0) = narrow<scale_t>(0x1p90f);
            scales->blocks.operator[](segments.key_offsets[2] + before[2], 0) = narrow<scale_t>(0x1p20f);
        }
    }
    std::size_t const bytes = pack_size_bytes(stats, packed_size_fn, layout.key_value_head_count, layout.depth,
                                              key_tokens, segments.count());
    auto packed = make_vector<nk::byte_t>(backend, bytes), expected = make_vector<nk::byte_t>(backend, bytes);
    auto const pack = [&](std::vector<nk_u32_t> const &lengths, backend_vector<nk::byte_t, backend_type_> &into,
                          std::size_t tasks_end) {
        auto const grown = make_attention_segments(backend, lengths, queries, spare(lengths));
        backend.call(pack_fn, layout.key_value_head_count, layout.depth, grown.key_offsets.values_data(),
                     grown.lengths.values_data(), grown.count(), key_scales.operand(keys.raw_values_data()), stride,
                     value_scales.operand(values.raw_values_data()), stride, into.raw_values_data(), std::size_t(0),
                     tasks_end);
        return stats.expect_status(backend.synchronize());
    };
    // Each segment's new rows, copied from the pack's sources, the first `extra` past the slot
    auto const append = [&](std::vector<nk_u32_t> const &from, std::vector<nk_u32_t> const &counts, std::size_t extra,
                            std::vector<std::size_t> const &windows) {
        std::size_t rows = extra;
        for (nk_u32_t count : counts) rows += count;
        auto new_keys = make_vector<scalar_t>(backend, rows * width),
             new_values = make_vector<scalar_t>(backend, rows * width);
        auto new_key_scales = random_scales<scalar_type_>(backend, generator, rows, width, stride, key_tensor_scale),
             new_value_scales = random_scales<scalar_type_>(backend, generator, rows, width, stride,
                                                            value_tensor_scale);
        auto append_counts = make_vector<nk_u32_t>(backend, counts.size());
        fill_random(generator, new_keys), fill_random(generator, new_values);
        auto const copy_row = [&](auto const &source, auto &target, std::size_t source_row, std::size_t target_row) {
            std::memcpy(reinterpret_cast<char *>(target.raw_values_data()) + target_row * stride,
                        reinterpret_cast<char const *>(source.raw_values_data()) + source_row * stride, stride);
        };
        for (std::size_t segment = 0, row = 0; segment != counts.size(); ++segment) {
            append_counts[segment] = counts[segment] + (segment == 0 ? extra : 0);
            for (std::size_t added = 0; added != counts[segment]; ++added, ++row) {
                std::size_t const source = segments.key_offsets[segment] + from[segment] + added;
                copy_row(keys, new_keys, source, row), copy_row(values, new_values, source, row);
                if constexpr (nk::a_block_scaled_dtype<scalar_type_>) {
                    stats.expect_status(new_key_scales.blocks.row(row).copy_from(key_scales.blocks.row(source)));
                    stats.expect_status(new_value_scales.blocks.row(row).copy_from(value_scales.blocks.row(source)));
                }
            }
            row += segment == 0 ? extra : 0;
        }
        for (std::size_t window = 0; window + 1 != windows.size(); ++window)
            backend.call(append_fn, layout.key_value_head_count, layout.depth, append_counts.values_data(),
                         counts.size(), new_key_scales.operand(new_keys.raw_values_data()), stride,
                         new_value_scales.operand(new_values.raw_values_data()), stride, packed.raw_values_data(),
                         windows[window], windows[window + 1]);
        return backend.synchronize();
    };
    auto const same_bytes = [&] {
        return std::memcmp(packed.raw_values_data(), expected.raw_values_data(), bytes) == 0;
    };

    // The shape verb's status, and whether its shape and stored key counts match @p lengths
    auto const shape_reads = [&](nk_status_t status, std::vector<nk_u32_t> const &lengths) {
        nk_size_t shape_heads = 0, shape_depth = 0, shape_segments = 0;
        nk_u32_t const *key_offsets = nullptr, *key_lengths = nullptr;
        backend.call(packed_shape_fn, packed.raw_values_data(), &shape_heads, &shape_depth, &shape_segments,
                     &key_offsets, &key_lengths);
        return backend.synchronize() == status && shape_heads == layout.key_value_head_count &&
               shape_depth == layout.depth && shape_segments == lengths.size() &&
               std::equal(segments.key_offsets.values_data(), segments.key_offsets.values_data() + lengths.size() + 1,
                          key_offsets) &&
               std::equal(lengths.begin(), lengths.end(), key_lengths);
    };
    std::size_t const heads = layout.key_value_head_count;
    if (!pack(before, packed, NUMKONG_SIZE_MAX)) return stats;
    stats.expect_true(shape_reads(nk_success_k, before), "the shape verb reads the pack");
    stats.expect_true(append(before, appended, 0, {1, heads + 1}) == nk_unexpected_dimensions_k,
                      "windows splitting a segment's heads refused");
    bool const tensor_scaled = !key_scales.tensor_scale.empty();
    if (tensor_scaled) {
        // Rows under another tensor scale than the pack's would mis-score, so they are left out
        key_tensor_scale *= 2;
        nk_status_t const refused = append(before, appended, 0, {0, heads, NUMKONG_SIZE_MAX});
        key_tensor_scale /= 2;
        stats.expect_true((refused == nk_success_k || refused == nk_unexpected_dimensions_k) &&
                              shape_reads(nk_unexpected_dimensions_k, before),
                          "rows under another tensor scale reported and left out");
    }
    if (!stats.expect_status(append(before, appended, 0, {0, heads, NUMKONG_SIZE_MAX})) ||
        !pack(after, expected, NUMKONG_SIZE_MAX))
        return stats;
    // A clean append after the mismatched one leaves the flag set; a header-only pack clears it
    nk_status_t const flagged = tensor_scaled ? nk_unexpected_dimensions_k : nk_success_k;
    stats.expect_true(shape_reads(flagged, after), "the mismatch stays reported until the next pack");
    if (flagged != nk_success_k && !pack(after, packed, 0)) return stats;
    stats.expect_true(shape_reads(nk_success_k, after) && same_bytes(), "appended pack equals a fresh pack");

    std::vector<nk_u32_t> const overflowing {4, 0, 0, 0};
    if (!stats.expect_status(append(after, overflowing, 1, {0, NUMKONG_SIZE_MAX})) ||
        !pack(full, expected, NUMKONG_SIZE_MAX))
        return stats;
    stats.expect_true(shape_reads(nk_unexpected_dimensions_k, full), "overflow clamps at the slot and is reported");
    stats.expect_true(!same_bytes(), "overflow flagged");
    if (!pack(full, packed, 0)) return stats;
    stats.expect_true(shape_reads(nk_success_k, full) && same_bytes(),
                      "clamped pack equals a fresh pack of the full slot");
    return stats;
}

inline std::vector<attention_case_t> attention_gradients_cases() {
    using enum attention_gradient_input_t;
    std::size_t const all = attention_all_keys_k;
    std::vector<attention_case_t> cases;
    auto const unmasked = [&](std::size_t heads, std::size_t depth, attention_gradient_input_t input) {
        cases.push_back({600, heads, depth, all, all});
        cases.back().gradient_input = input;
    };
    for (std::size_t depth : {1ul, 64ul, 65ul, 128ul, 129ul, 256ul, 257ul})
        unmasked(2, depth, score_gradient_underflow_k);
    unmasked(1, 64, subnormal_bases_k);
    unmasked(4, 64, overflowing_multiplier_k);
    for (std::size_t keys_before : {all, std::size_t(0), std::size_t(32)})
        cases.push_back({600, 2, 65, keys_before, 0});
    cases.push_back({600, 2, 65, 3, 5});
    cases.push_back({600, 2, 64, 3, 5});
    cases.push_back({600, 2, 192, 32, 0});
    cases.push_back({600, 2, 257, 32, 0});
    unmasked(2, 64, large_scale_k);
    return cases;
}

template <nk::a_block_scaled_dtype scalar_type_, typename backend_type_>
void fill_attention_gradient_scales(error_stats_t &stats, attention_gradient_input_t input,
                                    attention_segments<backend_type_> const &segments, attention_layout_t const &layout,
                                    backend_vector<typename scalar_type_::element_t, backend_type_> &queries,
                                    backend_vector<typename scalar_type_::element_t, backend_type_> &keys,
                                    backend_vector<typename scalar_type_::element_t, backend_type_> &values,
                                    backend_vector<typename scalar_type_::gradient_t, backend_type_> &output_gradient,
                                    operand_scales<scalar_type_, backend_type_> &query_scales,
                                    operand_scales<scalar_type_, backend_type_> &key_scales,
                                    operand_scales<scalar_type_, backend_type_> &value_scales) {
    using enum attention_gradient_input_t;
    using element_t = typename scalar_type_::element_t;
    using scale_t = typename scalar_type_::scale_t;
    using gradient_t = typename scalar_type_::gradient_t;
    std::size_t const query_stride = attention_row_bytes<element_t>(layout.query_width()),
                      key_value_stride = attention_row_bytes<element_t>(layout.key_value_width());
    if (layout.depth >= 2 * scalar_type_::dimensions_per_value())
        for (auto *scales : {&key_scales, &value_scales}) {
            scales->blocks.operator[](0, 0) = narrow<scale_t>(0x1p-90f);
            scales->blocks.operator[](0, 1) = narrow<scale_t>(0x1p3f);
        }
    place_attention_nan_scales(query_scales, key_scales, value_scales, segments, 1);
    // A 2⁸⁰ output gradient keeps the gradients finite under subnormal plane bases.
    if (input == subnormal_bases_k)
        for (std::size_t segment : {3ul, 4ul}) {
            for (std::size_t key = segments.key_offsets[segment];
                 key != segments.key_offsets[segment] + segments.lengths[segment]; ++key) {
                stats.expect_status(key_scales.blocks.row(key).fill(narrow<scale_t>(0x1p-96f)));
                stats.expect_status(value_scales.blocks.row(key).fill(narrow<scale_t>(0x1p-120f)));
            }
            for (std::size_t token = segments.query_offsets[segment]; token != segments.query_offsets[segment + 1];
                 ++token) {
                int const spread = 7 * static_cast<int>(token - segments.query_offsets[segment]);
                stats.expect_status(
                    query_scales.blocks.row(token).fill(narrow<scale_t>(std::ldexp(1.0f, 96 - spread))));
                for (std::size_t channel = 0; channel != layout.query_width(); ++channel)
                    output_gradient[token * layout.query_width() + channel] = narrow<gradient_t>(
                        static_cast<float>(output_gradient[token * layout.query_width() + channel]) * 0x1p80f);
            }
        }
    // Both cases drive the score multiplier past F32's largest value over zero keys.
    if (input == large_scale_k || input == overflowing_multiplier_k) {
        for (std::size_t key = segments.key_offsets[3]; key != segments.key_offsets[3] + segments.lengths[3]; ++key)
            stats.expect_status(key_scales.blocks.row(key).fill(narrow<scale_t>(0x1p127f)));
        stats.expect_status(query_scales.blocks.row(segments.query_offsets[3]).fill(narrow<scale_t>(0x1p127f)));
    }
    if (input == overflowing_multiplier_k) {
        std::size_t const token = segments.query_offsets[3];
        std::memset(reinterpret_cast<nk_byte_t *>(keys.raw_values_data()) + segments.key_offsets[3] * key_value_stride,
                    0, segments.lengths[3] * key_value_stride);
        auto *const query_codes = reinterpret_cast<nk_u8_t *>(queries.raw_values_data()) + token * query_stride;
        for (std::size_t channel = 0; channel != layout.query_width(); ++channel)
            set_block_scaled_code<scalar_type_>(query_codes, channel, element_code_reference<element_t>(3.0f));
        for (std::size_t channel = 0; channel != layout.query_width(); ++channel)
            output_gradient[token * layout.query_width() + channel] = narrow<gradient_t>(
                static_cast<float>(output_gradient[token * layout.query_width() + channel]) * 0x1p-100f);
        for (std::size_t key = segments.key_offsets[4]; key != segments.key_offsets[4] + segments.lengths[4]; ++key)
            stats.expect_status(key_scales.blocks.row(key).fill(narrow<scale_t>(0x1p-45f)));
        for (std::size_t token = segments.query_offsets[4]; token != segments.query_offsets[5]; ++token)
            stats.expect_status(query_scales.blocks.row(token).fill(narrow<scale_t>(0x1p-45f)));
    }
    // The query base scales dS below F32 subnormals while dK stays normal near 2⁻¹²².
    if (input == score_gradient_underflow_k) {
        std::size_t const first_key = segments.key_offsets[4];
        std::memset(reinterpret_cast<nk_byte_t *>(keys.raw_values_data()) + first_key * key_value_stride, 0,
                    segments.lengths[4] * key_value_stride);
        for (std::size_t key = 0; key != segments.lengths[4]; ++key) {
            auto *const value_codes = reinterpret_cast<nk_u8_t *>(values.raw_values_data()) +
                                      (first_key + key) * key_value_stride;
            float const value = key == 4 ? 0.0f : key % 2 ? -1.0f : 1.0f;
            for (std::size_t channel = 0; channel != layout.key_value_width(); ++channel)
                set_block_scaled_code<scalar_type_>(value_codes, channel, element_code_reference<element_t>(value));
            stats.expect_status(value_scales.blocks.row(first_key + key).fill(narrow<scale_t>(1.0f)));
        }
        for (std::size_t token = segments.query_offsets[4]; token != segments.query_offsets[5]; ++token) {
            auto *const query_codes = reinterpret_cast<nk_u8_t *>(queries.raw_values_data()) + token * query_stride;
            for (std::size_t channel = 0; channel != layout.query_width(); ++channel) {
                set_block_scaled_code<scalar_type_>(query_codes, channel, element_code_reference<element_t>(1.0f));
                output_gradient[token * layout.query_width() + channel] = narrow<gradient_t>(0x1p-75f);
            }
            stats.expect_status(query_scales.blocks.row(token).fill(narrow<scale_t>(0x1p-50f)));
        }
    }
}

/** One @c test_attention_packed_gradients case over @p segments in two task windows, against
 *  @c reference_attention_gradients at every workspace size. */
template <typename scalar_type_, typename backend_type_, typename pack_size_kernel_type_, typename pack_kernel_type_,
          typename gradients_kernel_type_, typename segments_type_>
void check_attention_gradients_case(error_stats_t &stats, backend_type_ &backend, pack_size_kernel_type_ packed_size_fn,
                                    pack_kernel_type_ pack_fn, gradients_kernel_type_ gradients_fn,
                                    segments_type_ const &segments, split_mix_generator_t &generator,
                                    attention_case_t const &test_case) {
    using enum attention_gradient_input_t;
    attention_gradient_input_t const input = test_case.gradient_input;
    static constexpr nk_block_scaled_format_t format = nk_block_scaled_format_of_dtype(scalar_type_::dtype());
    using scalar_t = typename nk::type_for<format.element_dtype>::type;
    using result_t = typename scalar_type_::attention_output_t;
    using gradient_t = typename scalar_type_::gradient_t;
    using scale_t = typename operand_scales<scalar_type_, backend_type_>::scale_t;
    constexpr bool wide_scales = std::numeric_limits<scale_t>::max_exponent == std::numeric_limits<float>::max_exponent;
    bool const large_scale = input == large_scale_k;
    if (large_scale || (wide_scales && input != ordinary_k)) stats.row += fmt::format(", {}", input);
    std::size_t const depth_multiple = nk::dimensions_per_value<scalar_type_>();
    std::size_t const query_tokens = segments.query_tokens(), key_tokens = segments.key_tokens();
    attention_gradients_t reference;
    nk::matrix<nk_f64_t> query_values, key_values, value_values, output_gradient_values;
    attention_layout_t const layout {
        attention_key_value_heads_k * test_case.heads_per_key_value_head, attention_key_value_heads_k,
        nk::divide_round_up(test_case.depth, depth_multiple) * depth_multiple, large_scale ? 0x1p100f : 0.05f};
    // Query gradient rows sit in a wider buffer, so their stride differs from the output's
    std::size_t const query_gradient_width = layout.query_width() + 4;
    std::size_t const query_stride = attention_row_bytes<scalar_t>(layout.query_width()),
                      key_value_stride = attention_row_bytes<scalar_t>(layout.key_value_width()),
                      output_stride = layout.query_width() * sizeof(result_t),
                      query_gradient_stride = query_gradient_width * sizeof(gradient_t),
                      gradient_stride = layout.key_value_width() * sizeof(gradient_t);

    auto queries = make_vector<scalar_t>(backend, query_tokens * layout.query_width());
    auto keys = make_vector<scalar_t>(backend, key_tokens * layout.key_value_width()),
         values = make_vector<scalar_t>(backend, key_tokens * layout.key_value_width());
    auto output_gradient = make_vector<gradient_t>(backend, query_tokens * layout.query_width());
    fill_random(generator, queries), fill_random(generator, keys), fill_random(generator, values),
        fill_random(generator, output_gradient);
    // Small tensor scales keep scores near one even at the largest block scale.
    auto query_scales = random_scales<scalar_type_>(backend, generator, query_tokens, layout.query_width(),
                                                    query_stride, 0x1.8p-8f);
    auto key_scales = random_scales<scalar_type_>(backend, generator, key_tokens, layout.key_value_width(),
                                                  key_value_stride, 0x1.8p-9f),
         value_scales = random_scales<scalar_type_>(backend, generator, key_tokens, layout.key_value_width(),
                                                    key_value_stride, 1.25f);
    if constexpr (wide_scales)
        fill_attention_gradient_scales(stats, input, segments, layout, queries, keys, values, output_gradient,
                                       query_scales, key_scales, value_scales);
    // F32 logits at a large scale keep too few bits for the softmax, so that case zeroes Q and K
    if (large_scale)
        std::memset(queries.raw_values_data(), 0, query_tokens * query_stride),
            std::memset(keys.raw_values_data(), 0, key_tokens * key_value_stride);
    // Plain dtypes take a NaN and ∞ in the 600-key segment's last two keys and in its first four
    // queries' Q and dO, which banded rows elsewhere in their blocks and tiles never see
    if constexpr (!nk::a_block_scaled_dtype<scalar_type_> && scalar_t::has_infinity()) {
        std::size_t const last_key = segments.key_offsets[1] + segments.lengths[1] - 1;
        std::size_t const first_query = segments.query_offsets[1];
        keys[last_key * layout.key_value_width()] = scalar_t::quiet_nan();
        keys[(last_key - 1) * layout.key_value_width()] = scalar_t::positive_infinity();
        queries[first_query * layout.query_width()] = scalar_t::quiet_nan();
        queries[(first_query + 1) * layout.query_width()] = scalar_t::positive_infinity();
        output_gradient[(first_query + 2) * layout.query_width()] = gradient_t::quiet_nan();
        output_gradient[(first_query + 3) * layout.query_width()] = gradient_t::negative_infinity();
        // Causal rows before 32 miss key 513, just past the odd panel range [512, 513) of row 31
        keys[(segments.key_offsets[1] + 513) * layout.key_value_width()] = scalar_t::positive_infinity();
        // A finite dO past BF16's largest value over a constant value channel, so dP − D is finite,
        // in the 128-key segment, whose row sees all keys of whole panels on every tier, so neither
        // a non-finite value nor a padded key sends it to the masked path; a large scale would
        // carry the rounding of dP and D past F32's largest dS
        for (std::size_t key = 0; !large_scale && key < segments.lengths[5]; key++)
            values[(segments.key_offsets[5] + key) * layout.key_value_width()] = narrow<scalar_t>(0.25);
        if (!large_scale)
            output_gradient[segments.query_offsets[5] * layout.query_width()] = narrow<gradient_t>(3.4e38);
        // The 33-key segment's one query takes finite dS whose dP and D overflow F32, each dK
        // cell holding one query head's dS under a one-hot Q. The first K/V head's last key
        // weighs 0, so the other 32 weigh 2⁻⁵ and O stays exact: head 0 takes dO (2¹²⁷, 1)
        // over V (2, ±1), a residual of ±1; head 1 leaves ±2⁻²⁴ between cancelling overflowing
        // products and cancelling 2¹⁰⁰ corrections, which share lanes with them on AVX2. Head
        // 2 takes V = 1.5 · 2¹²⁷ over O of −1.40625 · 2¹²⁷; head 3 takes dO (2¹²⁷, 2²³) over V
        // = O = 2 in channels 20 and 21, no term surviving beside a zero channel 2⁻¹²⁸ off its
        // largest exponent. On the second K/V head, key 32 weighs 2⁻¹²⁰ of the rest and holds
        // V = 2¹⁰⁰ under dO = 2³⁰, so its dS is near 2¹⁰ times the scale
        std::size_t const depth = layout.depth, last = segments.lengths[3] - 1;
        std::size_t const group = test_case.heads_per_key_value_head;
        bool const wide = to_double(nk::finite_max<scalar_t>()) > 0x1p127;
        double const mute = 800.0 / layout.scale, light = 120.0 * std::log(2.0) / layout.scale;
        for (std::size_t key = 0; !large_scale && key <= last; key++)
            for (std::size_t channel = 0; channel != depth; ++channel) {
                std::size_t const row = (segments.key_offsets[3] + key) * layout.key_value_width() + channel;
                double const sign = key == last ? 0.0 : key < 16 ? 1.0 : -1.0;
                double const huge = wide && key != last ? (key == 31 ? 0x1.8p127 : -0x1.8p127) : 0.0;
                keys[row] = narrow<scalar_t>(key == last && channel < 4 ? -mute : 0.0);
                values[row] = narrow<scalar_t>(channel == 0                     ? 2.0 * (key != last)
                                               : channel == 1                   ? sign
                                               : channel == 2                   ? 4 * sign
                                               : channel == 5                   ? huge
                                               : channel == 3 || channel == 10  ? sign
                                               : channel == 6                   ? -4 * sign
                                               : channel == 14                  ? -sign
                                               : channel == 20 || channel == 21 ? 2.0 * (key != last)
                                                                                : 0.0);
                keys[row + depth] = narrow<scalar_t>(channel == 0 && key == last && wide ? -light : 0.0);
                values[row + depth] = narrow<scalar_t>(channel == 0 && key == last && wide ? 0x1p100 : 0.0);
            }
        if (!large_scale) {
            std::size_t const row = segments.query_offsets[3] * layout.query_width();
            for (std::size_t column = 0; column != layout.query_width(); column++)
                output_gradient[row + column] = narrow<gradient_t>(0.0), queries[row + column] = narrow<scalar_t>(0.0);
            for (std::size_t head = 0; head != nk::min_of<std::size_t>(group, nk::min_of<std::size_t>(depth, 4));
                 head++)
                queries[row + head * depth + head] = narrow<scalar_t>(1.0);
            output_gradient[row] = narrow<gradient_t>(0x1p127);
            if (depth > 1) output_gradient[row + 1] = narrow<gradient_t>(1.0);
            if (group > 1 && depth >= 20) {
                output_gradient[row + depth + 2] = output_gradient[row + depth + 6] = narrow<gradient_t>(0x1p127);
                output_gradient[row + depth + 10] = output_gradient[row + depth + 14] = narrow<gradient_t>(0x1p100);
                output_gradient[row + depth + 3] = narrow<gradient_t>(0x1p-24);
            }
            if (group > 3 && depth >= 22)
                output_gradient[row + 3 * depth + 20] = narrow<gradient_t>(0x1p127),
                                                  output_gradient[row + 3 * depth + 21] = narrow<gradient_t>(0x1p23);
            if (group > 2 && depth >= 6 && wide) output_gradient[row + 2 * depth + 5] = narrow<gradient_t>(1.0);
            if (wide) output_gradient[row + group * depth] = narrow<gradient_t>(0x1p30);
            queries[row + group * depth] = narrow<scalar_t>(1.0);
        }
        // The 9-query, 5-key segment's first row sits at position −4, seeing no key when causal
        queries[segments.query_offsets[4] * layout.query_width()] = scalar_t::quiet_nan();
    }
    nk::matrix_span<nk_f64_t> const queries_view = resize_matrix(query_values, query_tokens, layout.query_width());
    nk::matrix_span<nk_f64_t> const keys_view = resize_matrix(key_values, key_tokens, layout.key_value_width()),
                                    values_view = resize_matrix(value_values, key_tokens, layout.key_value_width());
    nk::matrix_span<nk_f64_t> const output_gradient_view = resize_matrix(output_gradient_values, query_tokens,
                                                                         layout.query_width());
    decode_scaled_rows<scalar_type_>(queries, query_scales, queries_view);
    decode_scaled_rows<scalar_type_>(keys, key_scales, keys_view);
    decode_scaled_rows<scalar_type_>(values, value_scales, values_view);
    decode_rows(output_gradient, layout.query_width(), output_gradient_view);
    reference_attention_gradients(queries_view, keys_view, values_view, output_gradient_view, segments, layout,
                                  test_case.keys_before, test_case.keys_after, reference);

    auto output = make_vector<result_t>(backend, query_tokens * layout.query_width());
    auto log_sum_exp = make_vector<f32_t>(backend, query_tokens * layout.head_count);
    for (std::size_t index = 0; index < reference.output.size(); index++)
        output[index] = narrow<result_t>(reference.output[index]);
    for (std::size_t index = 0; index < reference.log_sum_exp.size(); index++)
        log_sum_exp[index] = static_cast<float>(reference.log_sum_exp[index]);
    auto query_gradient = make_vector<gradient_t>(backend, query_tokens * query_gradient_width);
    auto key_gradient = make_vector<gradient_t>(backend, key_tokens * layout.key_value_width()),
         value_gradient = make_vector<gradient_t>(backend, key_tokens * layout.key_value_width());
    auto key_value_packed = make_vector<nk::byte_t>(
        backend, pack_size_bytes(stats, packed_size_fn, layout.key_value_head_count, layout.depth, key_tokens,
                                 segments.count()));
    nk_workspace_t const workspace = workspace_of(stats, backend, gradients_fn, layout.head_count,
                                                  layout.key_value_head_count, layout.depth, query_tokens,
                                                  test_case.keys_before, test_case.keys_after);
    auto scratch = make_vector<nk::byte_t>(backend,
                                           workspace.device.fastest_bytes + (workspace.device.fastest_bytes != 0));

    pack_attention_in_two_windows(backend, pack_fn, keys, values, key_scales, value_scales, segments, layout,
                                  key_value_packed);
    if (!stats.expect_status(backend.synchronize())) return;
    // Segments are independent problems, so each bounds its own rows by its largest finite term
    auto const accumulate_gradient = [&](nk::matrix_view<gradient_t> actual, nk::vector<nk_f64_t> const &expected,
                                         nk::vector<nk_f64_t> const &magnitudes, auto const &offsets,
                                         std::size_t width) {
        for (std::size_t segment = 0; segment != segments.count(); ++segment) {
            std::size_t const first = offsets[segment] * width, last = offsets[segment + 1] * width;
            // Non-finite terms make non-finite gradients, held to their exact class, and bound none
            double largest = 0;
            for (std::size_t index = first; index != last; index++)
                if (std::isfinite(magnitudes[index])) largest = nk::max_of(largest, magnitudes[index]);
            for (std::size_t index = first; index != last; index++)
                stats.accumulate_bounded(actual[index], expected[index], test_run.settings.scale_threshold * largest);
        }
    };
    // A workspace takes the single pass where a capability has one, and none the two passes
    std::size_t const windows[2][2] = {{0, 1}, {1, NUMKONG_SIZE_MAX}};
    auto const launch = [&](std::span<nk::byte_t> buffer) {
        fill_canary(query_gradient), fill_canary(key_gradient), fill_canary(value_gradient);
        for (auto const &window : windows)
            backend.call(kernel_of(gradients_fn), layout.head_count, layout.key_value_head_count, layout.depth,
                         segments.query_offsets.values_data(), query_tokens, layout.scale, test_case.keys_before,
                         test_case.keys_after, query_scales.operand(queries.raw_values_data()), query_stride,
                         key_value_packed.raw_values_data(), output.raw_values_data(),
                         output_gradient.raw_values_data(), output_stride, log_sum_exp.raw_values_data(),
                         query_gradient.raw_values_data(), query_gradient_stride, key_gradient.raw_values_data(),
                         value_gradient.raw_values_data(), gradient_stride, window[0], window[1], buffer.data(),
                         buffer.size());
        return backend.synchronize();
    };
    auto const check = [&] {
        accumulate_gradient(
            strided_matrix(query_gradient.data(), query_tokens, layout.query_width(), query_gradient_width),
            reference.query_gradient, reference.query_magnitude, segments.query_offsets, layout.query_width());
        accumulate_gradient({key_gradient.data(), key_tokens, layout.key_value_width()}, reference.key_gradient,
                            reference.key_magnitude, segments.key_offsets, layout.key_value_width());
        accumulate_gradient({value_gradient.data(), key_tokens, layout.key_value_width()}, reference.value_gradient,
                            reference.value_magnitude, segments.key_offsets, layout.key_value_width());
        expect_padding_untouched(stats, query_gradient, query_tokens, output_stride, query_gradient_stride);
        // Cells whose dK sit far below the terms bounding their segment bound themselves
        nk::matrix_view<gradient_t> const actual {key_gradient.data(), key_tokens, layout.key_value_width()};
        if constexpr (!nk::a_block_scaled_dtype<scalar_type_> && scalar_t::has_infinity())
            for (std::size_t key = 0; test_case.unmasked() && !large_scale && key != segments.lengths[3]; key++)
                for (std::size_t column = 0; column != layout.key_value_width(); column++) {
                    std::size_t const cell = (segments.key_offsets[3] + key) * layout.key_value_width() + column;
                    // F64 rounds the residual's dP = 2¹²⁸ ± 1; its dS is ±scale/32
                    double const residual = key + 1 == segments.lengths[3] || layout.depth == 1 ? 0.0
                                            : key < 16                                          ? 1.0
                                                                                                : -1.0;
                    double expected = reference.key_gradient[cell];
                    if (column == 0) expected = residual * layout.scale / 32;
                    if (column == 1 && test_case.heads_per_key_value_head > 1 && layout.depth >= 20)
                        expected = residual * 0x1p-24 * layout.scale / 32;
                    stats.accumulate_bounded(actual[cell], expected,
                                             test_run.settings.scale_threshold * std::abs(expected));
                }
        [[maybe_unused]] auto const expect_own_row = [&](std::size_t key, std::size_t head) {
            std::size_t const first = key * layout.key_value_width() + head * layout.depth;
            double largest = 0;
            for (std::size_t channel = 0; channel != layout.depth; channel++)
                largest = nk::max_of(largest, std::abs(reference.key_gradient[first + channel]));
            for (std::size_t channel = 0; largest != 0 && channel != layout.depth; channel++)
                stats.accumulate_bounded(actual[first + channel], reference.key_gradient[first + channel],
                                         test_run.settings.scale_threshold * largest);
        };
        if constexpr (wide_scales)
            for (std::size_t key = 0; input == score_gradient_underflow_k && key != segments.lengths[4]; key++)
                for (std::size_t head = 0; head != layout.key_value_head_count; head++)
                    expect_own_row(segments.key_offsets[4] + key, head);
    };
    [[maybe_unused]] bool const accepted = expect_workspace_sizes(stats, workspace, scratch, launch, check);
}

/** Attention gradients against @c reference_attention_gradients, fed that reference's own output
 *  and log-sum-exp, over ragged segments that offset their queries differently, one without keys.
 *  Unmasked cases cross panel-edge depths and GQA groups; masked ones cross causal, sliding-window,
 *  diagonal and two-sided bands. Gradients start as canaries, the query ones in rows wider than the
 *  output's, and two task windows cover the grid, the second relying on @c tasks_end clipping.
 *  Block-scaled formats round each depth up to a whole block, and MX keys and values of two blocks
 *  or more spread their first two scales past the window an MX plane rebases across. The 600-key
 *  segment crosses a 512-key panel and holds the NaN scales of @c check_attention_packed_case, and
 *  in plain dtypes a NaN and an infinity in its keys, queries and output gradients and an infinite
 *  key just past an odd panel range. Its 119 queries over four query heads fill more than one
 *  128-row block, and the 9-query segment's first, unseeing row holds a NaN query. The last
 *  segment's one query sees 128 keys, whole panels on every tier, and in plain dtypes takes a
 *  finite output gradient past BF16's largest value. In the 33-key segment, dP and D overflow F32
 *  around a unit residual, around exactly cancelling products, around opposite-sign V and O past
 *  1.7e38 and under a key 2¹²⁰ below the rest in weight, whose dK cells bound themselves, as do MX
 *  dK rows of the 5-key segment whose dS times 2 to the query base falls past F32's subnormals.
 *  Each segment bounds its own gradients. */
template <typename scalar_type_, typename backend_type_ = host_backend_t, typename pack_size_kernel_type_,
          typename pack_kernel_type_, typename gradients_kernel_type_>
error_stats_t test_attention_packed_gradients(pack_size_kernel_type_ packed_size_fn, pack_kernel_type_ pack_fn,
                                              gradients_kernel_type_ gradients_fn) {
    backend_type_ backend = make_backend<backend_type_>();
    error_stats_t stats(comparison_family_t::bounded_k);
    split_mix_generator_t generator(case_stream_key());
    auto const segments = make_attention_segments(backend, {60, 600, 0, 33, 5, 128}, {60, 119, 2, 1, 9, 1});
    deadline_t const deadline = test_run.settings.deadline();
    std::vector<attention_case_t> const cases = attention_gradients_cases();
    for (std::size_t trial = 0; trial < cases.size() || deadline.ahead(); ++trial) {
        attention_case_t const &test_case = cases[trial % cases.size()];
        stats.row = fmt::format("{}, trial {}", test_case, trial);
        check_attention_gradients_case<scalar_type_>(stats, backend, packed_size_fn, pack_fn, gradients_fn, segments,
                                                     generator, test_case);
    }
    return stats;
}

/** Where a RoPE case writes: into a separate output, or over its input. */
enum class rope_output_t { separate_k, in_place_k };

inline std::string_view format_as(rope_output_t output) noexcept {
    return output == rope_output_t::separate_k ? "separate" : "in place";
}

/** One @c test_attention_rope case over 33 rows of two 74-wide heads, padded by 8 values, against
 *  the tracked rotation of each channel and its partner half a head away. */
template <typename scalar_type_, typename backend_type_, typename rope_kernel_type_>
void check_attention_rope_case(error_stats_t &stats, backend_type_ &backend, rope_kernel_type_ rope_fn,
                               split_mix_generator_t &generator, rope_output_t output) {
    using scalar_t = scalar_type_;
    using value_t = tracked<reference_for<scalar_t>>;
    std::uniform_real_distribution<float> angle_distribution(-3.0f, 3.0f);
    std::size_t const rows = 33, head_count = 2, depth = 74, half_depth = depth / 2;
    std::size_t const row_values = head_count * depth + 8, row_bytes = row_values * sizeof(scalar_t);
    std::array const extents {rows, head_count, depth};
    std::array<std::ptrdiff_t, 3> const strides {row_bytes, depth * sizeof(scalar_t), sizeof(scalar_t)};
    auto x = make_vector<scalar_t>(backend, rows * row_values), y = make_vector<scalar_t>(backend, rows * row_values);
    auto cosines = make_vector<f32_t>(backend, rows * half_depth),
         sines = make_vector<f32_t>(backend, rows * half_depth);
    fill_random(generator, x);
    for (std::size_t index = 0; index < rows * half_depth; index++) {
        float const angle = angle_distribution(generator);
        cosines[index] = std::cos(angle), sines[index] = std::sin(angle);
    }
    bool const in_place = output == rope_output_t::in_place_k;
    if (in_place && !stats.expect_status(y.copy_from(x.view()))) return;
    backend.call(rope_fn, in_place ? y.raw_values_data() : x.raw_values_data(), cosines.raw_values_data(),
                 sines.raw_values_data(), y.raw_values_data(), rows, head_count, depth, row_bytes, row_bytes);
    if (!stats.expect_status(backend.synchronize())) return;
    nk::tensor_view<scalar_t, 3> const inputs {x.data(), extents, strides}, outputs {y.data(), extents, strides};
    nk::matrix_view<f32_t> const cosines_view {cosines.data(), rows, half_depth},
        sines_view {sines.data(), rows, half_depth};
    for (std::size_t row = 0; row < rows; row++)
        for (std::size_t head = 0; head < head_count; head++)
            for (std::size_t pair = 0; pair < half_depth; pair++) {
                value_t const low(inputs.operator[](row, head, pair)),
                    high(inputs.operator[](row, head, pair + half_depth));
                value_t const cosine(cosines_view.operator[](row, pair)), sine(sines_view.operator[](row, pair));
                stats.accumulate(outputs.operator[](row, head, pair), low * cosine - high * sine);
                stats.accumulate(outputs.operator[](row, head, pair + half_depth), low * sine + high * cosine);
            }
}

/** NeoX split-half RoPE on two heads over padded rows, into a separate output and then in place.
 *  The reference pairs each channel with its partner half a head away, applying the same
 *  per-token sine and cosine to both heads at the input's reference precision. */
template <typename scalar_type_, typename backend_type_ = host_backend_t, typename rope_kernel_type_>
error_stats_t test_attention_rope(rope_kernel_type_ rope_fn) {
    backend_type_ backend = make_backend<backend_type_>();
    error_stats_t stats(nk_attention_rope_error_bound(scalar_type_::dtype()));
    split_mix_generator_t generator(case_stream_key());
    deadline_t const deadline = test_run.settings.deadline();
    std::vector<rope_output_t> const cases {rope_output_t::separate_k, rope_output_t::in_place_k};
    for (std::size_t trial = 0; trial < cases.size() || deadline.ahead(); ++trial) {
        rope_output_t const &output = cases[trial % cases.size()];
        stats.row = fmt::format("{}, trial {}", output, trial);
        check_attention_rope_case<scalar_type_>(stats, backend, rope_fn, generator, output);
    }
    return stats;
}

#pragma endregion Attention

} // namespace ashvardanian::numkong::test

#endif // NUMKONG_TEST_CROSS_HPP
