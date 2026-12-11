/**
 *  @file test/cast.cpp
 *  @author Ash Vardanian
 *  @date February 6, 2026
 *  @brief Type cast tests.
 */
#undef NDEBUG // ! A test's oracle must stay live in every build

#include <cmath> // `std::isnan`, `std::signbit`

#include "harness.hpp"
#include "cast.hpp" // `test_cast`, `test_cast_pairs`, `test_cast_block_scaled`

#include "numkong/cast.hpp"    // `nk::cast`, `nk::encode_from`, `nk::decode_to`
#include "numkong/devices.hpp" // `nk::default_capabilities`
#include "numkong/tensor.hpp"  // `nk::scaled_tensor`

namespace ashvardanian::numkong::test {

error_stats_t test_block_scaled_composites() {
    error_stats_t stats(comparison_family_t::exact_k);
    // NVFP4: 9 bytes per 16 dims, 56 code bytes then 7 scales, for 112 logical dims.
    auto nvfp4_vec = make_vector<nk::nvfp4_t>(112);
    stats.expect_true(nvfp4_vec.size() == 112, "nvfp4_t size mismatch");
    stats.expect_true(nvfp4_vec.size_values() == 7, "nvfp4_t size_values mismatch (112/16)");
    stats.expect_true(nvfp4_vec.size_bytes() == 63, "nvfp4_t size_bytes mismatch (7 × 9)");

    // MXFP4: 17 bytes per block × 4 blocks for 128 logical dims.
    auto mxfp4_vec = make_vector<nk::mxfp4_t>(128);
    stats.expect_true(mxfp4_vec.size() == 128, "mxfp4_t size mismatch");
    stats.expect_true(mxfp4_vec.size_values() == 4, "mxfp4_t size_values mismatch (128/32)");
    stats.expect_true(mxfp4_vec.size_bytes() == 68, "mxfp4_t size_bytes mismatch (4 × 17)");

    // MXFP8 E4M3: 33 bytes per block × 4 blocks for 128 logical dims.
    auto mxfp8e4m3_vec = make_vector<nk::mxfp8e4m3_t>(128);
    stats.expect_true(mxfp8e4m3_vec.size() == 128, "mxfp8e4m3_t size mismatch");
    stats.expect_true(mxfp8e4m3_vec.size_values() == 4, "mxfp8e4m3_t size_values mismatch");
    stats.expect_true(mxfp8e4m3_vec.size_bytes() == 132, "mxfp8e4m3_t size_bytes mismatch (4 × 33)");

    // A row's planar reference from any block on reads what the kernels' own positioning reads
    nk_nvfp4_cref_t const nvfp4_row = nvfp4_vec.cref();
    nk_mxfp4_cref_t const mxfp4_row = mxfp4_vec.cref();
    for (std::size_t first = 0; first != 112; first += 16) {
        nk_nvfp4_cref_t const expected = nk_nvfp4_cref_at_(&nvfp4_row, first), positioned = nvfp4_vec.cref(first);
        stats.expect_true(positioned.elements == expected.elements && positioned.scales == expected.scales &&
                              nvfp4_vec.ref(first).scales == expected.scales,
                          "nvfp4_t row positioned off a block start");
    }
    for (std::size_t first = 0; first != 128; first += 32) {
        nk_mxfp4_cref_t const expected = nk_mxfp4_cref_at_(&mxfp4_row, first), positioned = mxfp4_vec.cref(first);
        stats.expect_true(positioned.elements == expected.elements && positioned.scales == expected.scales,
                          "mxfp4_t row positioned off a block start");
    }

    // Cast 16 f32s into a planar NVFP4 row at tensor scale 1 and back, bounding the error
    float const src[16] = {-5.3f, 2.1f,  0.5f, -0.1f, 3.7f,  -4.2f, 1.0f, 0.0f,
                           6.0f,  -6.0f, 2.5f, 1.25f, -3.5f, 0.75f, 4.0f, -1.5f};
    nk::vector<nk::nvfp4_t> row = make_vector<nk::nvfp4_t>(16);
    nk_nvfp4_ref_t row_ref = row.ref();
    nk_nvfp4_cref_t const row_cref = row.cref();
    float decoded[16];
    nk_capability_t const capabilities = nk::default_capabilities();
    if (!stats.expect_status(nk_cast_best(src, nk_f32_k, &row_ref, nk_nvfp4_k, 16, capabilities, nullptr)) ||
        !stats.expect_status(nk_cast_best(&row_cref, nk_nvfp4_k, decoded, nk_f32_k, 16, capabilities, nullptr)))
        return stats;
    for (unsigned i = 0; i < 16; ++i)
        stats.expect_true(std::fabs(decoded[i] - src[i]) <= 1.67f,
                          "nvfp4_t round-trip error exceeds quantisation bound");
    return stats;
}

/** One block-scaled type's dimensions: each reference reads its element under the block scale, as
 *  the block decoder does. */
template <typename block_type_>
error_stats_t test_block_scaled_dimension_access() {
    error_stats_t stats(comparison_family_t::exact_k);
    float const src[16] = {-5.3f, 2.1f,  0.5f, -0.1f, 3.7f,  -4.2f, 1.0f, 0.0f,
                           6.0f,  -6.0f, 2.5f, 1.25f, -3.5f, 0.75f, 4.0f, -1.5f};
    float values[32], expected[32];
    for (unsigned i = 0; i != block_type_::dimensions_per_value(); ++i) values[i] = src[i % 16] * float(i % 3 + 1);
    block_type_ block;
    if constexpr (std::is_same_v<block_type_, nk::nvfp4_t>)
        block = nk::encode_from<block_type_>(values, 1.0f), nk::decode_to(block, expected, 1.0f);
    else block = nk::encode_from<block_type_>(values), nk::decode_to(block, expected);
    for (unsigned i = 0; i != block_type_::dimensions_per_value(); ++i)
        stats.expect_true(nk::dimension_proxy<block_type_>(&block.raw_, i).get().raw() == expected[i],
                          "a block-scaled reference reads its decoded element");
    return stats;
}

/** Scales at both ends of UE8M0 and the non-finite E5M2 codes, which no encoded block holds. */
error_stats_t test_mxfp8e5m2_extremes() {
    error_stats_t stats(comparison_family_t::exact_k);
    nk::mxfp8e5m2_t extremes;
    extremes.raw_.scale_ = 0xFE, extremes.raw_.elements_[0] = 0x38, extremes.raw_.elements_[1] = 0xFC;
    extremes.raw_.elements_[2] = 0x7E;
    stats.expect_true(nk::dimension_proxy<nk::mxfp8e5m2_t>(&extremes.raw_, 0).get().raw() == 0x1p126f &&
                          nk::dimension_proxy<nk::mxfp8e5m2_t>(&extremes.raw_, 1).get().raw() == -INFINITY &&
                          std::isnan(nk::dimension_proxy<nk::mxfp8e5m2_t>(&extremes.raw_, 2).get().raw()),
                      "an E5M2 reference keeps its largest scale, infinity and NaN");
    extremes.raw_.scale_ = 0x01;
    stats.expect_true(nk::dimension_proxy<nk::mxfp8e5m2_t>(&extremes.raw_, 0).get().raw() == 0x1p-127f,
                      "an E5M2 reference scales into F32 subnormals exactly");
    return stats;
}

/** E2M1 decodes its signed zero and largest magnitude, and keeps their codes. */
error_stats_t test_e2m1x2_signed_zero() {
    error_stats_t stats(comparison_family_t::exact_k);
    nk::e2m1x2_t negative_zero {nk::e2m1x2_t::raw_t(0x78)};
    nk::dimension_proxy<nk::e2m1x2_t> const zero_ref(&negative_zero.raw_, 0), six_ref(&negative_zero.raw_, 1);
    stats.expect_true(std::signbit(zero_ref.get().raw()) && zero_ref.get().raw() == 0.0f && zero_ref.code() == 0x8 &&
                          six_ref.get().raw() == 6.0f && six_ref.code() == 0x7,
                      "an E2M1 reference decodes -0 and 6 and keeps their codes");
    return stats;
}

/**
 *  @brief Per-format bidirectional round-trip checks, one block, covering three regimes:
 *
 *  - B exactly-representable: a block of powers of two — amax = 2 is a power of two, no scale clip
 *    — must round-trip bit-exactly through UE8M0 formats; NVFP4's two-level f32 × UE4M3 scale only
 *    reaches it within the element resolution, so that case asserts the same relative bound as C.
 *  - C narrow range [1, 1.5): every value's mantissa is below each element format's max mantissa,
 *    so nothing clips and the relative error is bounded by the element resolution
 *    @p narrow_relative_bound.
 *  - D idempotence: re-quantizing an already-quantized block is a fixed point, bit-stable.
 */
template <typename format_>
error_stats_t test_scaled_roundtrip(float narrow_relative_bound) {
    error_stats_t stats(comparison_family_t::exact_k);
    using nk::f32_t;
    constexpr std::size_t block = format_::dimensions_per_value();
    auto abs_diff = [](float a, float b) { return a > b ? a - b : b - a; };

    auto encode_decode = [&stats](float const *input_values) {
        auto [input, input_status] = nk::tensor<f32_t>::uninitialized({std::size_t {1}, block});
        stats.expect_true(nk::succeeded(input_status), "input allocation failed");
        auto writable = input.span();
        for (std::size_t i = 0; i < block; ++i) writable[0, i] = f32_t(input_values[i]);
        auto [quantized, quantized_status] = nk::scaled_tensor<format_>::uninitialized({std::size_t {1}, block});
        stats.expect_true(nk::succeeded(quantized_status), "quantized allocation failed");
        stats.expect_status(nk::cast(input.view(), quantized.span()));
        auto restored = make_vector<f32_t>(block);
        stats.expect_status(nk::cast<format_>(quantized.row(0), restored.span()));
        return restored;
    };

    // B — powers of two: amax = 2.0 is a power of two so the scale is exact and nothing clips.
    {
        float values[32];
        for (std::size_t i = 0; i < block; ++i) values[i] = (i % 2 == 0) ? 2.0f : 1.0f;
        auto restored = encode_decode(values);
        for (std::size_t i = 0; i < block; ++i) {
            if constexpr (format_::has_tensor_scale())
                stats.expect_true(abs_diff(restored[i].raw(), values[i]) <= narrow_relative_bound * values[i],
                                  "NVFP4 power-of-two round-trip outside element resolution");
            else stats.expect_true(restored[i].raw() == values[i], "UE8M0 power-of-two round-trip is not bit-exact");
        }
    }
    // C — narrow range [1, 1.5): no clipping, relative error bounded by element resolution.
    {
        float values[32];
        for (std::size_t i = 0; i < block; ++i) values[i] = 1.0f + 0.5f * (static_cast<float>(i % 4) / 4.0f);
        auto restored = encode_decode(values);
        float max_relative_error = 0.0f;
        for (std::size_t i = 0; i < block; ++i) {
            float relative = abs_diff(restored[i].raw(), values[i]) / values[i];
            if (relative > max_relative_error) max_relative_error = relative;
        }
        stats.expect_true(max_relative_error <= narrow_relative_bound,
                          "narrow-range round-trip exceeds element resolution");
    }
    // D — idempotence: a second round-trip reproduces the first bit-for-bit.
    {
        float values[32];
        for (std::size_t i = 0; i < block; ++i)
            values[i] = static_cast<float>(static_cast<int>((i * 5) % 19) - 9) * 0.3f;
        auto first = encode_decode(values);
        auto second = encode_decode(first.raw_values_data());
        for (std::size_t i = 0; i < block; ++i)
            stats.expect_true(second[i].raw() == first[i].raw(), "round-trip is not idempotent");
    }
    return stats;
}

/** Degenerate-input handling: all-zero blocks decode to zero; a NaN poisons only its block. */
error_stats_t test_scaled_tensor_degenerate() {
    error_stats_t stats(comparison_family_t::exact_k);
    using nk::f32_t;
    auto abs_diff = [](float a, float b) { return a > b ? a - b : b - a; };
    constexpr std::size_t block = 32; // MXFP8 block size
    // All-zero block → zero scale → all-zero decode (no division-by-zero, no NaN).
    {
        auto [input, input_status] = nk::tensor<f32_t>::zeros({std::size_t {1}, block});
        auto [quantized,
              quantized_status] = nk::scaled_tensor<nk::mxfp8e4m3_t>::uninitialized({std::size_t {1}, block});
        stats.expect_true(nk::succeeded(input_status) && nk::succeeded(quantized_status), "allocation failed");
        stats.expect_status(nk::cast(input.view(), quantized.span()));
        auto restored = make_vector<f32_t>(block);
        stats.expect_status(nk::cast<nk::mxfp8e4m3_t>(quantized.row(0), restored.span()));
        for (std::size_t i = 0; i < block; ++i)
            stats.expect_true(restored[i].raw() == 0.0f, "all-zero block did not decode to zero");
    }
    // A NaN in one block sets that block's scale to the NaN sentinel; a clean block is unaffected.
    {
        auto [input, input_status] = nk::tensor<f32_t>::uninitialized({std::size_t {2}, block});
        stats.expect_true(nk::succeeded(input_status), "input allocation failed");
        auto writable = input.span();
        float const quiet_nan = std::numeric_limits<float>::quiet_NaN();
        for (std::size_t i = 0; i < block; ++i) {
            writable[0, i] = f32_t(i == 3 ? quiet_nan : 1.5f); // row 0 poisoned
            writable[1, i] = f32_t(1.5f);                      // row 1 clean
        }
        auto [quantized,
              quantized_status] = nk::scaled_tensor<nk::mxfp8e4m3_t>::uninitialized({std::size_t {2}, block});
        stats.expect_true(nk::succeeded(quantized_status), "quantized allocation failed");
        stats.expect_status(nk::cast(input.view(), quantized.span()));
        auto [restored, restored_status] = nk::tensor<f32_t>::uninitialized({std::size_t {2}, block});
        stats.expect_true(nk::succeeded(restored_status), "restored allocation failed");
        stats.expect_status(nk::cast<nk::mxfp8e4m3_t>(quantized.view(), restored.span()));
        auto const *clean_row = reinterpret_cast<float const *>(restored.data()) + block;
        for (std::size_t i = 0; i < block; ++i)
            stats.expect_true(abs_diff(clean_row[i], 1.5f) <= 0.1f, "clean block corrupted by a NaN in another block");
    }
    return stats;
}

/** Detects whether a @c scaled_tensor lookalike has the per-tensor @c tensor_scale accessor. */
template <typename scaled_type_>
concept a_tensor_with_scale_ = requires(scaled_type_ const &t) { t.tensor_scale(); };

/**
 *  @brief End-to-end test of the @c scaled_tensor family: encode via @c cast, inspect the SoA
 *      components, slice rows / block-aligned column tiles, materialize back to dense, and verify
 *      the per-tensor scale is exposed for NVFP4 but compile-time absent for the MX family.
 *
 *  Every numeric path is checked byte-for-byte against the cast references, which encode and decode
 *  element by element through the scalar conversions.
 */
error_stats_t test_scaled_tensor() {
    error_stats_t stats(comparison_family_t::exact_k);
    using nk::f32_t;
    using nk::u8_t;

    // 4 rows × 64 columns. 64 is a multiple of both the NVFP4 (16) and MX (32) block sizes.
    constexpr std::size_t rows = 4, columns = 64;
    auto [weights, weights_status] = nk::tensor<f32_t>::uninitialized({rows, columns});
    stats.expect_true(nk::succeeded(weights_status), "weights allocation failed");
    {
        auto writable = weights.span();
        for (std::size_t r = 0; r < rows; ++r)
            for (std::size_t c = 0; c < columns; ++c)
                writable[r, c] = f32_t(static_cast<float>(static_cast<int>((r * 7 + c * 3) % 17) - 8) * 0.6f);
    }

    // Encode (quantize) to NVFP4 into a preallocated scaled_tensor.
    auto [quantized, quantized_status] = nk::scaled_tensor<nk::nvfp4_t>::uninitialized({rows, columns});
    stats.expect_true(nk::succeeded(quantized_status), "quantized allocation failed");
    stats.expect_status(nk::cast(weights.view(), quantized.span()));
    stats.expect_true(!quantized.empty(), "encode produced an empty scaled_tensor");
    stats.expect_true(quantized.rank() == 2 && quantized.extent(0) == rows && quantized.extent(1) == columns,
                      "encoded shape mismatch");
    // elements() keeps the logical shape; block_scales() divides the last axis by block_size (16).
    stats.expect_true(quantized.elements().extent(0) == rows && quantized.elements().extent(1) == columns,
                      "elements() shape mismatch");
    stats.expect_true(quantized.block_scales().extent(0) == rows && quantized.block_scales().extent(1) == columns / 16,
                      "block_scales() shape mismatch");

    // Byte-identical to the serial C reference.
    nk_block_scaled_format_t const nvfp4_format = nk_nvfp4();
    auto reference_elements = make_vector<u8_t>(nk_block_scaled_elements_size(rows * columns, nvfp4_format));
    auto reference_scales = make_vector<u8_t>(nk_block_scaled_scales_size(rows * columns, nvfp4_format));
    nk_f32_t reference_tensor_scale = 0; // zero → derive, matching the C++ factory
    block_scaled_encode_reference<nk::nvfp4_t>(reinterpret_cast<float const *>(weights.data()), rows * columns,
                                               reference_elements.raw_values_data(), reference_scales.raw_values_data(),
                                               &reference_tensor_scale);

    auto const *encoded_elements = reinterpret_cast<unsigned char const *>(quantized.elements().byte_data());
    for (std::size_t i = 0; i < reference_elements.size_values(); ++i)
        stats.expect_true(encoded_elements[i] == reference_elements[i].raw(), "NVFP4 elements differ from reference");
    auto const *encoded_scales = reinterpret_cast<unsigned char const *>(quantized.block_scales().byte_data());
    for (std::size_t i = 0; i < reference_scales.size_values(); ++i)
        stats.expect_true(encoded_scales[i] == reference_scales[i].raw(), "NVFP4 scales differ from reference");
    stats.expect_true(quantized.tensor_scale().raw_ == reference_tensor_scale,
                      "derived tensor_scale differs from reference");

    std::size_t const row_element_bytes = nk_block_scaled_elements_size(columns, nvfp4_format); // 32
    nk::scaled_matrix_view<nk::nvfp4_t> const reference {
        {reinterpret_cast<nk_e2m1x2_t const *>(reference_elements.raw_values_data()),
         reinterpret_cast<nk_ue4m3_t const *>(reference_scales.raw_values_data()), &reference_tensor_scale},
        rows,
        columns,
        row_element_bytes};

    // Slice one row and materialize it to a dense f32 vector.
    auto restored_row = make_vector<f32_t>(columns);
    stats.expect_status(nk::cast<nk::nvfp4_t>(quantized.row(1), restored_row.span()));
    {
        auto reference_row = make_vector<f32_t>(columns);
        nk_f32_t tensor_scale = quantized.tensor_scale().raw_;
        nk_nvfp4_cref_t const row_reference = reference.row(1);
        for (std::size_t c = 0; c < columns; ++c)
            reference_row[c] = f32_t(
                block_scaled_value_at<nk::nvfp4_t>(row_reference.elements, row_reference.scales, tensor_scale, c));
        for (std::size_t c = 0; c < columns; ++c)
            stats.expect_true(restored_row[c].raw() == reference_row[c].raw(),
                              "row materialization differs from reference");
    }

    // Block-aligned column tile of the first two NVFP4 blocks, then materialize it.
    auto column_tile = quantized.columns(0, 32);
    stats.expect_true(column_tile.extent(0) == rows && column_tile.extent(1) == 32, "column tile shape mismatch");
    stats.expect_true(column_tile.block_scales().extent(1) == 32 / 16, "column tile block_scales extent mismatch");
    // A sub-block (non-aligned) range is rejected, not silently truncated.
    stats.expect_true(quantized.columns(0, 24).empty(), "sub-block column ranges must be rejected");
    auto [restored_tile, restored_tile_status] = nk::tensor<f32_t>::uninitialized({rows, std::size_t {32}});
    stats.expect_true(nk::succeeded(restored_tile_status), "restored tile allocation failed");
    stats.expect_status(nk::cast<nk::nvfp4_t>(column_tile, restored_tile.span()));
    {
        auto const *tile_raw = reinterpret_cast<float const *>(restored_tile.data());
        auto reference_tile_row = make_vector<f32_t>(32);
        for (std::size_t r = 0; r < rows; ++r) {
            nk_f32_t tensor_scale = quantized.tensor_scale().raw_;
            nk_nvfp4_cref_t const row_reference = reference.row(r);
            for (std::size_t c = 0; c < 32; ++c)
                reference_tile_row[c] = f32_t(
                    block_scaled_value_at<nk::nvfp4_t>(row_reference.elements, row_reference.scales, tensor_scale, c));
            for (std::size_t c = 0; c < 32; ++c)
                stats.expect_true(tile_raw[r * 32 + c] == reference_tile_row[c].raw(),
                                  "column-tile materialization differs from reference");
        }
    }

    // Iterate leading-axis rows.
    std::size_t iterated_rows = 0;
    for (nk::scaled_tensor_view<nk::nvfp4_t> row_view : quantized.rows()) {
        stats.expect_true(row_view.rank() == 1 && row_view.extent(0) == columns, "row view shape mismatch");
        stats.expect_true(row_view.block_scales().extent(0) == columns / 16, "row view block_scales extent mismatch");
        ++iterated_rows;
    }
    stats.expect_true(iterated_rows == rows, "rows() did not visit every row");

    // The per-tensor scale exists for NVFP4 and is compile-time absent for the MX family.
    static_assert(a_tensor_with_scale_<nk::scaled_tensor<nk::nvfp4_t>>,
                  "NVFP4 scales a whole tensor on top of its blocks, so its tensors carry that scale");
    static_assert(!a_tensor_with_scale_<nk::scaled_tensor<nk::mxfp8e4m3_t>>,
                  "MX formats scale by block alone, so their tensors carry no per-tensor scale");

    // Block-aligned column tile at a non-zero start exercises the element and scale byte offsets.
    {
        auto mid_tile = quantized.columns(16, 48); // two NVFP4 blocks starting at column 16
        stats.expect_true(mid_tile.extent(1) == 32 && mid_tile.block_scales().extent(1) == 32 / 16,
                          "mid tile shape mismatch");
        auto [restored_mid, restored_mid_status] = nk::tensor<f32_t>::uninitialized({rows, std::size_t {32}});
        stats.expect_true(nk::succeeded(restored_mid_status), "restored mid allocation failed");
        stats.expect_status(nk::cast<nk::nvfp4_t>(mid_tile, restored_mid.span()));
        auto const *mid_raw = reinterpret_cast<float const *>(restored_mid.data());
        auto reference_mid = make_vector<f32_t>(32);
        for (std::size_t r = 0; r < rows; ++r) {
            nk_f32_t tensor_scale = quantized.tensor_scale().raw_;
            nk_nvfp4_cref_t const row_reference = reference.row(r, 16);
            for (std::size_t c = 0; c < 32; ++c)
                reference_mid[c] = f32_t(
                    block_scaled_value_at<nk::nvfp4_t>(row_reference.elements, row_reference.scales, tensor_scale, c));
            for (std::size_t c = 0; c < 32; ++c)
                stats.expect_true(mid_raw[r * 32 + c] == reference_mid[c].raw(),
                                  "non-zero-start column tile differs from reference");
        }
    }

    // MXFP8 whole-tensor decode equals the serial reference byte-for-byte.
    auto [mx, mx_status] = nk::scaled_tensor<nk::mxfp8e4m3_t>::uninitialized({rows, columns});
    stats.expect_true(nk::succeeded(mx_status), "MXFP8 allocation failed");
    stats.expect_status(nk::cast(weights.view(), mx.span()));
    stats.expect_true(!mx.empty() && mx.block_scales().extent(0) == rows && mx.block_scales().extent(1) == columns / 32,
                      "MXFP8 encode shape mismatch");
    {
        auto [mx_restored, mx_restored_status] = nk::tensor<f32_t>::uninitialized({rows, columns});
        stats.expect_true(nk::succeeded(mx_restored_status), "MXFP8 restore allocation failed");
        stats.expect_status(nk::cast<nk::mxfp8e4m3_t>(mx.view(), mx_restored.span()));
        // Reference: decode the same bytes element by element and require bit-identical output
        nk_mxfp8e4m3_cref_t const mx_reference = {reinterpret_cast<nk_e4m3_t const *>(mx.elements().byte_data()),
                                                  reinterpret_cast<nk_ue8m0_t const *>(mx.block_scales().byte_data())};
        auto reference_restored = make_vector<f32_t>(rows * columns);
        for (std::size_t i = 0; i < rows * columns; ++i)
            reference_restored[i] = f32_t(
                block_scaled_value_at<nk::mxfp8e4m3_t>(mx_reference.elements, mx_reference.scales, 1.0f, i));
        auto const *restored_raw = reinterpret_cast<float const *>(mx_restored.data());
        for (std::size_t i = 0; i < rows * columns; ++i)
            stats.expect_true(restored_raw[i] == reference_restored[i].raw(),
                              "MXFP8 whole-tensor decode differs from serial reference");
    }

    // Transcode MXFP8 E4M3 to NVFP4 (block-scaled to block-scaled).
    {
        auto [transcoded, transcoded_status] = nk::scaled_tensor<nk::nvfp4_t>::uninitialized({rows, columns});
        stats.expect_true(nk::succeeded(transcoded_status), "transcode allocation failed");
        auto destination = transcoded.span();
        stats.expect_status(nk::cast(mx.view(), destination));
        // The transcode result must match decoding MXFP8 → dense then re-encoding to NVFP4
        auto [dense, dense_status] = nk::tensor<f32_t>::uninitialized({rows, columns});
        stats.expect_true(nk::succeeded(dense_status), "dense allocation failed");
        stats.expect_status(nk::cast<nk::mxfp8e4m3_t>(mx.view(), dense.span()));
        auto [reference_nvfp4, reference_nvfp4_status] = nk::scaled_tensor<nk::nvfp4_t>::uninitialized({rows, columns});
        stats.expect_true(nk::succeeded(reference_nvfp4_status), "reference allocation failed");
        stats.expect_status(nk::cast(dense.view(), reference_nvfp4.span()));
        auto const *transcoded_elements = reinterpret_cast<unsigned char const *>(transcoded.elements().byte_data());
        auto const *reference_nvfp4_elements = reinterpret_cast<unsigned char const *>(
            reference_nvfp4.elements().byte_data());
        std::size_t transcoded_byte_count = nk_block_scaled_elements_size(rows * columns, nvfp4_format);
        for (std::size_t i = 0; i < transcoded_byte_count; ++i)
            stats.expect_true(transcoded_elements[i] == reference_nvfp4_elements[i],
                              "transcode elements differ from decode-then-encode");
    }
    return stats;
}

void run_cast_cases() {
    auto const serial = nk_cap_serial_k;

    run_kernel_case("test_cast<bf16_t, f32_t>(nk_cast_serial)", test_cast<bf16_t, f32_t>, serial, nk_cast_serial);
    run_kernel_case("test_cast<f32_t, bf16_t>(nk_cast_serial)", test_cast<f32_t, bf16_t>, serial, nk_cast_serial);
    run_kernel_case("test_cast<e4m3_t, f32_t>(nk_cast_serial)", test_cast<e4m3_t, f32_t>, serial, nk_cast_serial);
    run_kernel_case("test_cast<f32_t, e4m3_t>(nk_cast_serial)", test_cast<f32_t, e4m3_t>, serial, nk_cast_serial);
    run_kernel_case("test_cast<e5m2_t, f32_t>(nk_cast_serial)", test_cast<e5m2_t, f32_t>, serial, nk_cast_serial);
    run_kernel_case("test_cast<f32_t, e5m2_t>(nk_cast_serial)", test_cast<f32_t, e5m2_t>, serial, nk_cast_serial);
    run_kernel_case("test_cast<e2m1x2_t, f32_t>(nk_cast_serial)", test_cast<e2m1x2_t, f32_t>, serial, nk_cast_serial);
    run_kernel_case("test_cast<f32_t, e2m1x2_t>(nk_cast_serial)", test_cast<f32_t, e2m1x2_t>, serial, nk_cast_serial);
    run_kernel_case("test_cast<ue8m0_t, f32_t>(nk_cast_serial)", test_cast<ue8m0_t, f32_t>, serial, nk_cast_serial);
    run_kernel_case("test_cast<f32_t, ue8m0_t>(nk_cast_serial)", test_cast<f32_t, ue8m0_t>, serial, nk_cast_serial);
    run_kernel_case("test_cast<ue4m3_t, f32_t>(nk_cast_serial)", test_cast<ue4m3_t, f32_t>, serial, nk_cast_serial);
    run_kernel_case("test_cast<f32_t, ue4m3_t>(nk_cast_serial)", test_cast<f32_t, ue4m3_t>, serial, nk_cast_serial);
    run_kernel_case("test_cast<f16_t, f32_t>(nk_cast_serial)", test_cast<f16_t, f32_t>, serial, nk_cast_serial);
    run_kernel_case("test_cast<f32_t, f16_t>(nk_cast_serial)", test_cast<f32_t, f16_t>, serial, nk_cast_serial);
    run_kernel_case("test_cast<f32_t, f64_t>(nk_cast_serial)", test_cast<f32_t, f64_t>, serial, nk_cast_serial);
    run_kernel_case("test_cast<f64_t, f32_t>(nk_cast_serial)", test_cast<f64_t, f32_t>, serial, nk_cast_serial);
    run_kernel_case("test_cast<f64_t, i32_t>(nk_cast_serial)", test_cast<f64_t, i32_t>, serial, nk_cast_serial);
    run_kernel_case("test_cast<i16_t, i64_t>(nk_cast_serial)", test_cast<i16_t, i64_t>, serial, nk_cast_serial);
    run_kernel_case("test_cast<i32_t, f64_t>(nk_cast_serial)", test_cast<i32_t, f64_t>, serial, nk_cast_serial);
    run_kernel_case("test_cast<i32_t, i8_t>(nk_cast_serial)", test_cast<i32_t, i8_t>, serial, nk_cast_serial);
    run_kernel_case("test_cast<i8_t, f64_t>(nk_cast_serial)", test_cast<i8_t, f64_t>, serial, nk_cast_serial);
    run_kernel_case("test_cast<i8_t, i32_t>(nk_cast_serial)", test_cast<i8_t, i32_t>, serial, nk_cast_serial);
    run_kernel_case("test_cast<u8_t, f32_t>(nk_cast_serial)", test_cast<u8_t, f32_t>, serial, nk_cast_serial);
    run_kernel_case("test_cast<f32_t, i4x2_t>(nk_cast_serial)", test_cast<f32_t, i4x2_t>, serial, nk_cast_serial);
    run_kernel_case("test_cast<f32_t, u4x2_t>(nk_cast_serial)", test_cast<f32_t, u4x2_t>, serial, nk_cast_serial);
    run_kernel_case("test_cast_pairs<>(nk_cast_serial)", test_cast_pairs<>, serial, nk_cast_serial);
    run_kernel_case("test_cast_packed_order<>(nk_cast_serial)", test_cast_packed_order<>, serial, nk_cast_serial);
    run_kernel_case("test_cast_block_scaled<>(nk_cast_serial)", test_cast_block_scaled<>, serial, nk_cast_serial);

    run_kernel_case("test_cast_pairs<>(cpu_best<nk_cast_best>)", test_cast_pairs<>, serial, cpu_best<nk_cast_best>);
    run_kernel_case("test_cast_block_scaled<>(cpu_best<nk_cast_best>)", test_cast_block_scaled<>, serial,
                    cpu_best<nk_cast_best>);
    run_kernel_case("test_cast_packed_order<>(cpu_best<nk_cast_best>)", test_cast_packed_order<>, serial,
                    cpu_best<nk_cast_best>);
    run_kernel_case("test_cast<f32_t, f16_t>(cpu_best<nk_cast_best>)", test_cast<f32_t, f16_t>, serial,
                    cpu_best<nk_cast_best>);
    run_kernel_case("test_cast<f16_t, f32_t>(cpu_best<nk_cast_best>)", test_cast<f16_t, f32_t>, serial,
                    cpu_best<nk_cast_best>);
    run_kernel_case("test_cast<f32_t, bf16_t>(cpu_best<nk_cast_best>)", test_cast<f32_t, bf16_t>, serial,
                    cpu_best<nk_cast_best>);
    run_kernel_case("test_cast<bf16_t, f32_t>(cpu_best<nk_cast_best>)", test_cast<bf16_t, f32_t>, serial,
                    cpu_best<nk_cast_best>);
    run_kernel_case("test_cast<f32_t, e4m3_t>(cpu_best<nk_cast_best>)", test_cast<f32_t, e4m3_t>, serial,
                    cpu_best<nk_cast_best>);
    run_kernel_case("test_cast<e4m3_t, f32_t>(cpu_best<nk_cast_best>)", test_cast<e4m3_t, f32_t>, serial,
                    cpu_best<nk_cast_best>);
    run_kernel_case("test_cast<f32_t, e5m2_t>(cpu_best<nk_cast_best>)", test_cast<f32_t, e5m2_t>, serial,
                    cpu_best<nk_cast_best>);
    run_kernel_case("test_cast<e5m2_t, f32_t>(cpu_best<nk_cast_best>)", test_cast<e5m2_t, f32_t>, serial,
                    cpu_best<nk_cast_best>);
    run_kernel_case("test_cast<f32_t, e2m3_t>(cpu_best<nk_cast_best>)", test_cast<f32_t, e2m3_t>, serial,
                    cpu_best<nk_cast_best>);
    run_kernel_case("test_cast<e2m3_t, f32_t>(cpu_best<nk_cast_best>)", test_cast<e2m3_t, f32_t>, serial,
                    cpu_best<nk_cast_best>);
    run_kernel_case("test_cast<f32_t, e3m2_t>(cpu_best<nk_cast_best>)", test_cast<f32_t, e3m2_t>, serial,
                    cpu_best<nk_cast_best>);
    run_kernel_case("test_cast<e3m2_t, f32_t>(cpu_best<nk_cast_best>)", test_cast<e3m2_t, f32_t>, serial,
                    cpu_best<nk_cast_best>);
    run_kernel_case("test_cast<f64_t, f32_t>(cpu_best<nk_cast_best>)", test_cast<f64_t, f32_t>, serial,
                    cpu_best<nk_cast_best>);
    run_kernel_case("test_cast<f32_t, f64_t>(cpu_best<nk_cast_best>)", test_cast<f32_t, f64_t>, serial,
                    cpu_best<nk_cast_best>);
    // Integer ↔ integer
    run_kernel_case("test_cast<i8_t, i32_t>(cpu_best<nk_cast_best>)", test_cast<i8_t, i32_t>, serial,
                    cpu_best<nk_cast_best>);
    run_kernel_case("test_cast<i32_t, i8_t>(cpu_best<nk_cast_best>)", test_cast<i32_t, i8_t>, serial,
                    cpu_best<nk_cast_best>);
    run_kernel_case("test_cast<u8_t, u32_t>(cpu_best<nk_cast_best>)", test_cast<u8_t, u32_t>, serial,
                    cpu_best<nk_cast_best>);
    run_kernel_case("test_cast<u32_t, u8_t>(cpu_best<nk_cast_best>)", test_cast<u32_t, u8_t>, serial,
                    cpu_best<nk_cast_best>);
    run_kernel_case("test_cast<i16_t, i64_t>(cpu_best<nk_cast_best>)", test_cast<i16_t, i64_t>, serial,
                    cpu_best<nk_cast_best>);
    run_kernel_case("test_cast<i64_t, i16_t>(cpu_best<nk_cast_best>)", test_cast<i64_t, i16_t>, serial,
                    cpu_best<nk_cast_best>);
    run_kernel_case("test_cast<i32_t, u32_t>(cpu_best<nk_cast_best>)", test_cast<i32_t, u32_t>, serial,
                    cpu_best<nk_cast_best>);
    // Integer ↔ float
    run_kernel_case("test_cast<i32_t, f64_t>(cpu_best<nk_cast_best>)", test_cast<i32_t, f64_t>, serial,
                    cpu_best<nk_cast_best>);
    run_kernel_case("test_cast<f64_t, i32_t>(cpu_best<nk_cast_best>)", test_cast<f64_t, i32_t>, serial,
                    cpu_best<nk_cast_best>);
    run_kernel_case("test_cast<i16_t, f32_t>(cpu_best<nk_cast_best>)", test_cast<i16_t, f32_t>, serial,
                    cpu_best<nk_cast_best>);
    run_kernel_case("test_cast<u8_t, f32_t>(cpu_best<nk_cast_best>)", test_cast<u8_t, f32_t>, serial,
                    cpu_best<nk_cast_best>);
    run_kernel_case("test_cast<f32_t, i8_t>(cpu_best<nk_cast_best>)", test_cast<f32_t, i8_t>, serial,
                    cpu_best<nk_cast_best>);
    run_kernel_case("test_cast<i8_t, f64_t>(cpu_best<nk_cast_best>)", test_cast<i8_t, f64_t>, serial,
                    cpu_best<nk_cast_best>);
    run_kernel_case("test_cast<f64_t, u8_t>(cpu_best<nk_cast_best>)", test_cast<f64_t, u8_t>, serial,
                    cpu_best<nk_cast_best>);
    // Verify serial fallbacks for rare paths
    run_kernel_case("test_cast<f64_t, f16_t>(cpu_best<nk_cast_best>)", test_cast<f64_t, f16_t>, serial,
                    cpu_best<nk_cast_best>);
    run_kernel_case("test_cast<f16_t, f64_t>(cpu_best<nk_cast_best>)", test_cast<f16_t, f64_t>, serial,
                    cpu_best<nk_cast_best>);
    run_kernel_case("test_cast<f64_t, bf16_t>(cpu_best<nk_cast_best>)", test_cast<f64_t, bf16_t>, serial,
                    cpu_best<nk_cast_best>);
    run_kernel_case("test_cast<bf16_t, f64_t>(cpu_best<nk_cast_best>)", test_cast<bf16_t, f64_t>, serial,
                    cpu_best<nk_cast_best>);

#if NUMKONG_TARGET_HASWELL
    auto const haswell = nk_cap_haswell_k;
    run_kernel_case("test_cast<f32_t, f16_t>(nk_cast_haswell)", test_cast<f32_t, f16_t>, haswell, nk_cast_haswell);
    run_kernel_case("test_cast<f16_t, f32_t>(nk_cast_haswell)", test_cast<f16_t, f32_t>, haswell, nk_cast_haswell);
    run_kernel_case("test_cast<f32_t, bf16_t>(nk_cast_haswell)", test_cast<f32_t, bf16_t>, haswell, nk_cast_haswell);
    run_kernel_case("test_cast<bf16_t, f32_t>(nk_cast_haswell)", test_cast<bf16_t, f32_t>, haswell, nk_cast_haswell);
    run_kernel_case("test_cast<f32_t, e4m3_t>(nk_cast_haswell)", test_cast<f32_t, e4m3_t>, haswell, nk_cast_haswell);
    run_kernel_case("test_cast<e4m3_t, f32_t>(nk_cast_haswell)", test_cast<e4m3_t, f32_t>, haswell, nk_cast_haswell);
    run_kernel_case("test_cast<f32_t, e5m2_t>(nk_cast_haswell)", test_cast<f32_t, e5m2_t>, haswell, nk_cast_haswell);
    run_kernel_case("test_cast<e5m2_t, f32_t>(nk_cast_haswell)", test_cast<e5m2_t, f32_t>, haswell, nk_cast_haswell);
    run_kernel_case("test_cast<e5m2_t, f16_t>(nk_cast_haswell)", test_cast<e5m2_t, f16_t>, haswell, nk_cast_haswell);
    run_kernel_case("test_cast<f32_t, e2m3_t>(nk_cast_haswell)", test_cast<f32_t, e2m3_t>, haswell, nk_cast_haswell);
    run_kernel_case("test_cast<e2m3_t, f32_t>(nk_cast_haswell)", test_cast<e2m3_t, f32_t>, haswell, nk_cast_haswell);
    run_kernel_case("test_cast<f32_t, e3m2_t>(nk_cast_haswell)", test_cast<f32_t, e3m2_t>, haswell, nk_cast_haswell);
    run_kernel_case("test_cast<e3m2_t, f32_t>(nk_cast_haswell)", test_cast<e3m2_t, f32_t>, haswell, nk_cast_haswell);
    run_kernel_case("test_cast<f32_t, e2m1x2_t>(nk_cast_haswell)", test_cast<f32_t, e2m1x2_t>, haswell,
                    nk_cast_haswell);
    run_kernel_case("test_cast<e2m1x2_t, f32_t>(nk_cast_haswell)", test_cast<e2m1x2_t, f32_t>, haswell,
                    nk_cast_haswell);
    run_kernel_case("test_cast<i8_t, f32_t>(nk_cast_haswell)", test_cast<i8_t, f32_t>, haswell, nk_cast_haswell);
    run_kernel_case("test_cast<f32_t, i8_t>(nk_cast_haswell)", test_cast<f32_t, i8_t>, haswell, nk_cast_haswell);
    run_kernel_case("test_cast<i16_t, f32_t>(nk_cast_haswell)", test_cast<i16_t, f32_t>, haswell, nk_cast_haswell);
    run_kernel_case("test_cast<f32_t, i16_t>(nk_cast_haswell)", test_cast<f32_t, i16_t>, haswell, nk_cast_haswell);
    run_kernel_case("test_cast<u16_t, f32_t>(nk_cast_haswell)", test_cast<u16_t, f32_t>, haswell, nk_cast_haswell);
    run_kernel_case("test_cast<f32_t, u16_t>(nk_cast_haswell)", test_cast<f32_t, u16_t>, haswell, nk_cast_haswell);
    run_kernel_case("test_cast<u8_t, f32_t>(nk_cast_haswell)", test_cast<u8_t, f32_t>, haswell, nk_cast_haswell);
    run_kernel_case("test_cast<f32_t, u8_t>(nk_cast_haswell)", test_cast<f32_t, u8_t>, haswell, nk_cast_haswell);
    run_kernel_case("test_cast<f32_t, i32_t>(nk_cast_haswell)", test_cast<f32_t, i32_t>, haswell, nk_cast_haswell);
    run_kernel_case("test_cast<f32_t, u32_t>(nk_cast_haswell)", test_cast<f32_t, u32_t>, haswell, nk_cast_haswell);
    // Verify serial fallbacks for rare paths
    run_kernel_case("test_cast<i32_t, f64_t>(nk_cast_haswell)", test_cast<i32_t, f64_t>, haswell, nk_cast_haswell);
    run_kernel_case("test_cast<f64_t, f32_t>(nk_cast_haswell)", test_cast<f64_t, f32_t>, haswell, nk_cast_haswell);
    run_kernel_case("test_cast_block_scaled<>(nk_cast_haswell)", test_cast_block_scaled<>, haswell, nk_cast_haswell);
    run_kernel_case("test_cast_packed_order<>(nk_cast_haswell)", test_cast_packed_order<>, haswell, nk_cast_haswell);
#endif // NUMKONG_TARGET_HASWELL

#if NUMKONG_TARGET_SKYLAKE
    auto const skylake = nk_cap_skylake_k;
    run_kernel_case("test_cast<f32_t, f16_t>(nk_cast_skylake)", test_cast<f32_t, f16_t>, skylake, nk_cast_skylake);
    run_kernel_case("test_cast<f16_t, f32_t>(nk_cast_skylake)", test_cast<f16_t, f32_t>, skylake, nk_cast_skylake);
    run_kernel_case("test_cast<f32_t, bf16_t>(nk_cast_skylake)", test_cast<f32_t, bf16_t>, skylake, nk_cast_skylake);
    run_kernel_case("test_cast<bf16_t, f32_t>(nk_cast_skylake)", test_cast<bf16_t, f32_t>, skylake, nk_cast_skylake);
    run_kernel_case("test_cast<f32_t, e4m3_t>(nk_cast_skylake)", test_cast<f32_t, e4m3_t>, skylake, nk_cast_skylake);
    run_kernel_case("test_cast<e4m3_t, f32_t>(nk_cast_skylake)", test_cast<e4m3_t, f32_t>, skylake, nk_cast_skylake);
    run_kernel_case("test_cast<f32_t, e5m2_t>(nk_cast_skylake)", test_cast<f32_t, e5m2_t>, skylake, nk_cast_skylake);
    run_kernel_case("test_cast<e5m2_t, f32_t>(nk_cast_skylake)", test_cast<e5m2_t, f32_t>, skylake, nk_cast_skylake);
    run_kernel_case("test_cast<f32_t, e2m3_t>(nk_cast_skylake)", test_cast<f32_t, e2m3_t>, skylake, nk_cast_skylake);
    run_kernel_case("test_cast<e2m3_t, f32_t>(nk_cast_skylake)", test_cast<e2m3_t, f32_t>, skylake, nk_cast_skylake);
    run_kernel_case("test_cast<f32_t, e3m2_t>(nk_cast_skylake)", test_cast<f32_t, e3m2_t>, skylake, nk_cast_skylake);
    run_kernel_case("test_cast<e3m2_t, f32_t>(nk_cast_skylake)", test_cast<e3m2_t, f32_t>, skylake, nk_cast_skylake);
    run_kernel_case("test_cast<f16_t, bf16_t>(nk_cast_skylake)", test_cast<f16_t, bf16_t>, skylake, nk_cast_skylake);
    run_kernel_case("test_cast<bf16_t, f16_t>(nk_cast_skylake)", test_cast<bf16_t, f16_t>, skylake, nk_cast_skylake);
    run_kernel_case("test_cast<e4m3_t, f16_t>(nk_cast_skylake)", test_cast<e4m3_t, f16_t>, skylake, nk_cast_skylake);
    run_kernel_case("test_cast<f16_t, e4m3_t>(nk_cast_skylake)", test_cast<f16_t, e4m3_t>, skylake, nk_cast_skylake);
    run_kernel_case("test_cast<e5m2_t, f16_t>(nk_cast_skylake)", test_cast<e5m2_t, f16_t>, skylake, nk_cast_skylake);
    run_kernel_case("test_cast<f16_t, e5m2_t>(nk_cast_skylake)", test_cast<f16_t, e5m2_t>, skylake, nk_cast_skylake);
    run_kernel_case("test_cast<e4m3_t, bf16_t>(nk_cast_skylake)", test_cast<e4m3_t, bf16_t>, skylake, nk_cast_skylake);
    run_kernel_case("test_cast<bf16_t, e4m3_t>(nk_cast_skylake)", test_cast<bf16_t, e4m3_t>, skylake, nk_cast_skylake);
    run_kernel_case("test_cast<e5m2_t, bf16_t>(nk_cast_skylake)", test_cast<e5m2_t, bf16_t>, skylake, nk_cast_skylake);
    run_kernel_case("test_cast<bf16_t, e5m2_t>(nk_cast_skylake)", test_cast<bf16_t, e5m2_t>, skylake, nk_cast_skylake);
    run_kernel_case("test_cast<f64_t, f32_t>(nk_cast_skylake)", test_cast<f64_t, f32_t>, skylake, nk_cast_skylake);
    run_kernel_case("test_cast<f32_t, f64_t>(nk_cast_skylake)", test_cast<f32_t, f64_t>, skylake, nk_cast_skylake);
    run_kernel_case("test_cast<i32_t, f64_t>(nk_cast_skylake)", test_cast<i32_t, f64_t>, skylake, nk_cast_skylake);
    run_kernel_case("test_cast<f64_t, i32_t>(nk_cast_skylake)", test_cast<f64_t, i32_t>, skylake, nk_cast_skylake);
    run_kernel_case("test_cast<i8_t, i32_t>(nk_cast_skylake)", test_cast<i8_t, i32_t>, skylake, nk_cast_skylake);
    run_kernel_case("test_cast<i32_t, i8_t>(nk_cast_skylake)", test_cast<i32_t, i8_t>, skylake, nk_cast_skylake);
    run_kernel_case("test_cast<i16_t, f32_t>(nk_cast_skylake)", test_cast<i16_t, f32_t>, skylake, nk_cast_skylake);
    run_kernel_case("test_cast<f32_t, i16_t>(nk_cast_skylake)", test_cast<f32_t, i16_t>, skylake, nk_cast_skylake);
    run_kernel_case("test_cast<u16_t, f32_t>(nk_cast_skylake)", test_cast<u16_t, f32_t>, skylake, nk_cast_skylake);
    run_kernel_case("test_cast<f32_t, u16_t>(nk_cast_skylake)", test_cast<f32_t, u16_t>, skylake, nk_cast_skylake);
    run_kernel_case("test_cast<u8_t, f32_t>(nk_cast_skylake)", test_cast<u8_t, f32_t>, skylake, nk_cast_skylake);
    run_kernel_case("test_cast<f32_t, u8_t>(nk_cast_skylake)", test_cast<f32_t, u8_t>, skylake, nk_cast_skylake);
    run_kernel_case("test_cast<i64_t, f64_t>(nk_cast_skylake)", test_cast<i64_t, f64_t>, skylake, nk_cast_skylake);
    run_kernel_case("test_cast<f64_t, i64_t>(nk_cast_skylake)", test_cast<f64_t, i64_t>, skylake, nk_cast_skylake);
    run_kernel_case("test_cast<u64_t, f64_t>(nk_cast_skylake)", test_cast<u64_t, f64_t>, skylake, nk_cast_skylake);
    run_kernel_case("test_cast<f64_t, u64_t>(nk_cast_skylake)", test_cast<f64_t, u64_t>, skylake, nk_cast_skylake);
    run_kernel_case("test_cast<u32_t, f64_t>(nk_cast_skylake)", test_cast<u32_t, f64_t>, skylake, nk_cast_skylake);
    run_kernel_case("test_cast<f64_t, u32_t>(nk_cast_skylake)", test_cast<f64_t, u32_t>, skylake, nk_cast_skylake);
    run_kernel_case("test_cast<u64_t, i64_t>(nk_cast_skylake)", test_cast<u64_t, i64_t>, skylake, nk_cast_skylake);
    run_kernel_case("test_cast<i64_t, u64_t>(nk_cast_skylake)", test_cast<i64_t, u64_t>, skylake, nk_cast_skylake);
    run_kernel_case("test_cast<u64_t, i32_t>(nk_cast_skylake)", test_cast<u64_t, i32_t>, skylake, nk_cast_skylake);
    // Verify serial fallbacks for rare paths
    run_kernel_case("test_cast<i8_t, f64_t>(nk_cast_skylake)", test_cast<i8_t, f64_t>, skylake, nk_cast_skylake);
    run_kernel_case("test_cast<f64_t, bf16_t>(nk_cast_skylake)", test_cast<f64_t, bf16_t>, skylake, nk_cast_skylake);
    run_kernel_case("test_cast_block_scaled<>(nk_cast_skylake)", test_cast_block_scaled<>, skylake, nk_cast_skylake);
    run_kernel_case("test_cast_packed_order<>(nk_cast_skylake)", test_cast_packed_order<>, skylake, nk_cast_skylake);
#endif // NUMKONG_TARGET_SKYLAKE

#if NUMKONG_TARGET_ICELAKE
    auto const icelake = nk_cap_icelake_k;
    run_kernel_case("test_cast<e4m3_t, bf16_t>(nk_cast_icelake)", test_cast<e4m3_t, bf16_t>, icelake, nk_cast_icelake);
    run_kernel_case("test_cast<bf16_t, e4m3_t>(nk_cast_icelake)", test_cast<bf16_t, e4m3_t>, icelake, nk_cast_icelake);
    run_kernel_case("test_cast<e5m2_t, bf16_t>(nk_cast_icelake)", test_cast<e5m2_t, bf16_t>, icelake, nk_cast_icelake);
    run_kernel_case("test_cast<bf16_t, e5m2_t>(nk_cast_icelake)", test_cast<bf16_t, e5m2_t>, icelake, nk_cast_icelake);
    run_kernel_case("test_cast<e4m3_t, f16_t>(nk_cast_icelake)", test_cast<e4m3_t, f16_t>, icelake, nk_cast_icelake);
    run_kernel_case("test_cast<e5m2_t, f16_t>(nk_cast_icelake)", test_cast<e5m2_t, f16_t>, icelake, nk_cast_icelake);
    run_kernel_case("test_cast<e4m3_t, f32_t>(nk_cast_icelake)", test_cast<e4m3_t, f32_t>, icelake, nk_cast_icelake);
    run_kernel_case("test_cast<f32_t, e4m3_t>(nk_cast_icelake)", test_cast<f32_t, e4m3_t>, icelake, nk_cast_icelake);
    run_kernel_case("test_cast<f16_t, f32_t>(nk_cast_icelake)", test_cast<f16_t, f32_t>, icelake, nk_cast_icelake);
    run_kernel_case("test_cast<f32_t, f16_t>(nk_cast_icelake)", test_cast<f32_t, f16_t>, icelake, nk_cast_icelake);
    run_kernel_case("test_cast<e2m3_t, f32_t>(nk_cast_icelake)", test_cast<e2m3_t, f32_t>, icelake, nk_cast_icelake);
    run_kernel_case("test_cast<f32_t, e2m3_t>(nk_cast_icelake)", test_cast<f32_t, e2m3_t>, icelake, nk_cast_icelake);
    run_kernel_case("test_cast<e3m2_t, f32_t>(nk_cast_icelake)", test_cast<e3m2_t, f32_t>, icelake, nk_cast_icelake);
    run_kernel_case("test_cast<f32_t, e3m2_t>(nk_cast_icelake)", test_cast<f32_t, e3m2_t>, icelake, nk_cast_icelake);
    run_kernel_case("test_cast<f32_t, e2m1x2_t>(nk_cast_icelake)", test_cast<f32_t, e2m1x2_t>, icelake,
                    nk_cast_icelake);
    run_kernel_case("test_cast<e2m1x2_t, f32_t>(nk_cast_icelake)", test_cast<e2m1x2_t, f32_t>, icelake,
                    nk_cast_icelake);
    run_kernel_case("test_cast_block_scaled<>(nk_cast_icelake)", test_cast_block_scaled<>, icelake, nk_cast_icelake);
    run_kernel_case("test_cast_packed_order<>(nk_cast_icelake)", test_cast_packed_order<>, icelake, nk_cast_icelake);
#endif // NUMKONG_TARGET_ICELAKE

#if NUMKONG_TARGET_SAPPHIRE
    auto const sapphire = nk_cap_sapphire_k;
    run_kernel_case("test_cast<e4m3_t, f16_t>(nk_cast_sapphire)", test_cast<e4m3_t, f16_t>, sapphire, nk_cast_sapphire);
    run_kernel_case("test_cast<f16_t, e4m3_t>(nk_cast_sapphire)", test_cast<f16_t, e4m3_t>, sapphire, nk_cast_sapphire);
    run_kernel_case("test_cast<e5m2_t, f16_t>(nk_cast_sapphire)", test_cast<e5m2_t, f16_t>, sapphire, nk_cast_sapphire);
    run_kernel_case("test_cast<f16_t, e5m2_t>(nk_cast_sapphire)", test_cast<f16_t, e5m2_t>, sapphire, nk_cast_sapphire);
    run_kernel_case("test_cast<f16_t, f32_t>(nk_cast_sapphire)", test_cast<f16_t, f32_t>, sapphire, nk_cast_sapphire);
    run_kernel_case("test_cast<f32_t, f16_t>(nk_cast_sapphire)", test_cast<f32_t, f16_t>, sapphire, nk_cast_sapphire);
#endif // NUMKONG_TARGET_SAPPHIRE

#if NUMKONG_TARGET_NEON
    run_kernel_case("test_cast<bf16_t, f32_t>(nk_cast_neon)", test_cast<bf16_t, f32_t>, nk_cap_neon_k, nk_cast_neon);
    run_kernel_case("test_cast<f32_t, bf16_t>(nk_cast_neon)", test_cast<f32_t, bf16_t>, nk_cap_neon_k, nk_cast_neon);
    run_kernel_case("test_cast<e4m3_t, f32_t>(nk_cast_neon)", test_cast<e4m3_t, f32_t>, nk_cap_neon_k, nk_cast_neon);
    run_kernel_case("test_cast<f32_t, e4m3_t>(nk_cast_neon)", test_cast<f32_t, e4m3_t>, nk_cap_neon_k, nk_cast_neon);
    run_kernel_case("test_cast<e5m2_t, f32_t>(nk_cast_neon)", test_cast<e5m2_t, f32_t>, nk_cap_neon_k, nk_cast_neon);
    run_kernel_case("test_cast<e5m2_t, f16_t>(nk_cast_neon)", test_cast<e5m2_t, f16_t>, nk_cap_neon_k, nk_cast_neon);
    run_kernel_case("test_cast<f32_t, e5m2_t>(nk_cast_neon)", test_cast<f32_t, e5m2_t>, nk_cap_neon_k, nk_cast_neon);
    run_kernel_case("test_cast<f32_t, i4x2_t>(nk_cast_neon)", test_cast<f32_t, i4x2_t>, nk_cap_neon_k, nk_cast_neon);
    run_kernel_case("test_cast<f32_t, u4x2_t>(nk_cast_neon)", test_cast<f32_t, u4x2_t>, nk_cap_neon_k, nk_cast_neon);
    run_kernel_case("test_cast<i4x2_t, f32_t>(nk_cast_neon)", test_cast<i4x2_t, f32_t>, nk_cap_neon_k, nk_cast_neon);
    run_kernel_case("test_cast<u4x2_t, f32_t>(nk_cast_neon)", test_cast<u4x2_t, f32_t>, nk_cap_neon_k, nk_cast_neon);
    run_kernel_case("test_cast<f32_t, e2m1x2_t>(nk_cast_neon)", test_cast<f32_t, e2m1x2_t>, nk_cap_neon_k,
                    nk_cast_neon);
    run_kernel_case("test_cast<e2m1x2_t, f32_t>(nk_cast_neon)", test_cast<e2m1x2_t, f32_t>, nk_cap_neon_k,
                    nk_cast_neon);
    run_kernel_case("test_cast_block_scaled<>(nk_cast_neon)", test_cast_block_scaled<>, nk_cap_neon_k, nk_cast_neon);
    run_kernel_case("test_cast_packed_order<>(nk_cast_neon)", test_cast_packed_order<>, nk_cap_neon_k, nk_cast_neon);
#endif // NUMKONG_TARGET_NEON

#if NUMKONG_TARGET_V128RELAXED
    auto const v128relaxed = nk_cap_v128relaxed_k;
    run_kernel_case("test_cast<f32_t, f16_t>(nk_cast_v128relaxed)", test_cast<f32_t, f16_t>, v128relaxed,
                    nk_cast_v128relaxed);
    run_kernel_case("test_cast<f16_t, f32_t>(nk_cast_v128relaxed)", test_cast<f16_t, f32_t>, v128relaxed,
                    nk_cast_v128relaxed);
    run_kernel_case("test_cast<f32_t, bf16_t>(nk_cast_v128relaxed)", test_cast<f32_t, bf16_t>, v128relaxed,
                    nk_cast_v128relaxed);
    run_kernel_case("test_cast<bf16_t, f32_t>(nk_cast_v128relaxed)", test_cast<bf16_t, f32_t>, v128relaxed,
                    nk_cast_v128relaxed);
    run_kernel_case("test_cast<f32_t, e4m3_t>(nk_cast_v128relaxed)", test_cast<f32_t, e4m3_t>, v128relaxed,
                    nk_cast_v128relaxed);
    run_kernel_case("test_cast<e4m3_t, f32_t>(nk_cast_v128relaxed)", test_cast<e4m3_t, f32_t>, v128relaxed,
                    nk_cast_v128relaxed);
    run_kernel_case("test_cast<f32_t, e5m2_t>(nk_cast_v128relaxed)", test_cast<f32_t, e5m2_t>, v128relaxed,
                    nk_cast_v128relaxed);
    run_kernel_case("test_cast<e5m2_t, f32_t>(nk_cast_v128relaxed)", test_cast<e5m2_t, f32_t>, v128relaxed,
                    nk_cast_v128relaxed);
    run_kernel_case("test_cast<e5m2_t, bf16_t>(nk_cast_v128relaxed)", test_cast<e5m2_t, bf16_t>, v128relaxed,
                    nk_cast_v128relaxed);
    run_kernel_case("test_cast<e5m2_t, f16_t>(nk_cast_v128relaxed)", test_cast<e5m2_t, f16_t>, v128relaxed,
                    nk_cast_v128relaxed);
    run_kernel_case("test_cast<f32_t, e2m3_t>(nk_cast_v128relaxed)", test_cast<f32_t, e2m3_t>, v128relaxed,
                    nk_cast_v128relaxed);
    run_kernel_case("test_cast<e2m3_t, f32_t>(nk_cast_v128relaxed)", test_cast<e2m3_t, f32_t>, v128relaxed,
                    nk_cast_v128relaxed);
    run_kernel_case("test_cast<f32_t, e3m2_t>(nk_cast_v128relaxed)", test_cast<f32_t, e3m2_t>, v128relaxed,
                    nk_cast_v128relaxed);
    run_kernel_case("test_cast<e3m2_t, f32_t>(nk_cast_v128relaxed)", test_cast<e3m2_t, f32_t>, v128relaxed,
                    nk_cast_v128relaxed);
    run_kernel_case("test_cast<i8_t, f32_t>(nk_cast_v128relaxed)", test_cast<i8_t, f32_t>, v128relaxed,
                    nk_cast_v128relaxed);
    run_kernel_case("test_cast<f32_t, i8_t>(nk_cast_v128relaxed)", test_cast<f32_t, i8_t>, v128relaxed,
                    nk_cast_v128relaxed);
    run_kernel_case("test_cast<u8_t, f32_t>(nk_cast_v128relaxed)", test_cast<u8_t, f32_t>, v128relaxed,
                    nk_cast_v128relaxed);
    run_kernel_case("test_cast<f32_t, u8_t>(nk_cast_v128relaxed)", test_cast<f32_t, u8_t>, v128relaxed,
                    nk_cast_v128relaxed);
#endif // NUMKONG_TARGET_V128RELAXED

#if NUMKONG_TARGET_RVV
    run_kernel_case("test_cast<bf16_t, f32_t>(nk_cast_rvv)", test_cast<bf16_t, f32_t>, nk_cap_rvv_k, nk_cast_rvv);
    run_kernel_case("test_cast<f32_t, bf16_t>(nk_cast_rvv)", test_cast<f32_t, bf16_t>, nk_cap_rvv_k, nk_cast_rvv);
    run_kernel_case("test_cast<e4m3_t, f32_t>(nk_cast_rvv)", test_cast<e4m3_t, f32_t>, nk_cap_rvv_k, nk_cast_rvv);
    run_kernel_case("test_cast<e5m2_t, f32_t>(nk_cast_rvv)", test_cast<e5m2_t, f32_t>, nk_cap_rvv_k, nk_cast_rvv);
    run_kernel_case("test_cast<e5m2_t, bf16_t>(nk_cast_rvv)", test_cast<e5m2_t, bf16_t>, nk_cap_rvv_k, nk_cast_rvv);
    run_kernel_case("test_cast_packed_order<>(nk_cast_rvv)", test_cast_packed_order<>, nk_cap_rvv_k, nk_cast_rvv);
#endif // NUMKONG_TARGET_RVV

#if NUMKONG_TARGET_POWERVSX
    auto const powervsx = nk_cap_powervsx_k;
    run_kernel_case("test_cast<f32_t, f16_t>(nk_cast_powervsx)", test_cast<f32_t, f16_t>, powervsx, nk_cast_powervsx);
    run_kernel_case("test_cast<f16_t, f32_t>(nk_cast_powervsx)", test_cast<f16_t, f32_t>, powervsx, nk_cast_powervsx);
    run_kernel_case("test_cast<f32_t, bf16_t>(nk_cast_powervsx)", test_cast<f32_t, bf16_t>, powervsx, nk_cast_powervsx);
    run_kernel_case("test_cast<bf16_t, f32_t>(nk_cast_powervsx)", test_cast<bf16_t, f32_t>, powervsx, nk_cast_powervsx);
    run_kernel_case("test_cast<i8_t, f32_t>(nk_cast_powervsx)", test_cast<i8_t, f32_t>, powervsx, nk_cast_powervsx);
    run_kernel_case("test_cast<f32_t, i8_t>(nk_cast_powervsx)", test_cast<f32_t, i8_t>, powervsx, nk_cast_powervsx);
    run_kernel_case("test_cast<u8_t, f32_t>(nk_cast_powervsx)", test_cast<u8_t, f32_t>, powervsx, nk_cast_powervsx);
    run_kernel_case("test_cast<f32_t, u8_t>(nk_cast_powervsx)", test_cast<f32_t, u8_t>, powervsx, nk_cast_powervsx);
    run_kernel_case("test_cast<i16_t, f32_t>(nk_cast_powervsx)", test_cast<i16_t, f32_t>, powervsx, nk_cast_powervsx);
    run_kernel_case("test_cast<f32_t, i16_t>(nk_cast_powervsx)", test_cast<f32_t, i16_t>, powervsx, nk_cast_powervsx);
    run_kernel_case("test_cast<u16_t, f32_t>(nk_cast_powervsx)", test_cast<u16_t, f32_t>, powervsx, nk_cast_powervsx);
    run_kernel_case("test_cast<f32_t, u16_t>(nk_cast_powervsx)", test_cast<f32_t, u16_t>, powervsx, nk_cast_powervsx);
#endif // NUMKONG_TARGET_POWERVSX

    run_kernel_case("test_e2m1x2_signed_zero", test_e2m1x2_signed_zero, serial);
    run_kernel_case("test_block_scaled_composites", test_block_scaled_composites, serial);
    run_kernel_case("test_block_scaled_dimension_access<nk::nvfp4_t>", test_block_scaled_dimension_access<nk::nvfp4_t>,
                    serial);
    run_kernel_case("test_block_scaled_dimension_access<nk::mxfp4_t>", test_block_scaled_dimension_access<nk::mxfp4_t>,
                    serial);
    run_kernel_case("test_block_scaled_dimension_access<nk::mxfp6e2m3_t>",
                    test_block_scaled_dimension_access<nk::mxfp6e2m3_t>, serial);
    run_kernel_case("test_block_scaled_dimension_access<nk::mxfp6e3m2_t>",
                    test_block_scaled_dimension_access<nk::mxfp6e3m2_t>, serial);
    run_kernel_case("test_block_scaled_dimension_access<nk::mxfp8e4m3_t>",
                    test_block_scaled_dimension_access<nk::mxfp8e4m3_t>, serial);
    run_kernel_case("test_block_scaled_dimension_access<nk::mxfp8e5m2_t>",
                    test_block_scaled_dimension_access<nk::mxfp8e5m2_t>, serial);
    run_kernel_case("test_block_scaled_dimension_access<nk::mxint8_t>",
                    test_block_scaled_dimension_access<nk::mxint8_t>, serial);
    run_kernel_case("test_mxfp8e5m2_extremes", test_mxfp8e5m2_extremes, serial);
    run_kernel_case("test_scaled_tensor", test_scaled_tensor, serial);
    run_kernel_case("test_scaled_tensor_degenerate", test_scaled_tensor_degenerate, serial);

    // Per-element resolution = 2^-mantissa_bits (E2M1:1, E3M2/E5M2:2, E2M3/E4M3:3 mantissa bits);
    // MXINT8 resolves to ~1/64 over the narrow band.
    run_kernel_case("test_scaled_roundtrip<nk::nvfp4_t>(0.5f)", test_scaled_roundtrip<nk::nvfp4_t>, serial, 0.5f);
    run_kernel_case("test_scaled_roundtrip<nk::mxfp4_t>(0.5f)", test_scaled_roundtrip<nk::mxfp4_t>, serial, 0.5f);
    run_kernel_case("test_scaled_roundtrip<nk::mxfp6e2m3_t>(0.125f)", test_scaled_roundtrip<nk::mxfp6e2m3_t>, serial,
                    0.125f);
    run_kernel_case("test_scaled_roundtrip<nk::mxfp6e3m2_t>(0.25f)", test_scaled_roundtrip<nk::mxfp6e3m2_t>, serial,
                    0.25f);
    run_kernel_case("test_scaled_roundtrip<nk::mxfp8e4m3_t>(0.125f)", test_scaled_roundtrip<nk::mxfp8e4m3_t>, serial,
                    0.125f);
    run_kernel_case("test_scaled_roundtrip<nk::mxfp8e5m2_t>(0.25f)", test_scaled_roundtrip<nk::mxfp8e5m2_t>, serial,
                    0.25f);
    run_kernel_case("test_scaled_roundtrip<nk::mxint8_t>(0.05f)", test_scaled_roundtrip<nk::mxint8_t>, serial, 0.05f);
}

} // namespace ashvardanian::numkong::test
