/**
 *  @file test/cast.hpp
 *  @author Ash Vardanian
 *  @date October 1, 2026
 *  @brief Backend-neutral conversion scenarios, run on the host and on devices alike.
 *
 *  Every scenario is a template over a backend owning where the operands live and when results
 *  become readable, @c host_backend_t by default, and checks its kernel against the serial one.
 */
#pragma once
#ifndef NUMKONG_TEST_CAST_HPP
#define NUMKONG_TEST_CAST_HPP

#include <cstring> // `std::memset`

#include <numeric> // `std::lcm`

#include "numkong/cast.h" // `nk_cast_serial`

#include "harness.hpp"

namespace ashvardanian::numkong::test {

using cast_t = nk_status_t (*)(void const *, nk_dtype_t, void *, nk_dtype_t, nk_size_t, nk_stream_t);

/**
 *  @brief Pull one logical element out of a vector as a primitive comparable value.
 *
 *  For sub-byte value types — i4x2, u4x2, u1x8, e2m1x2 — `vec[i]` returns a @c sub_byte_ref whose
 *  conversion operator upcasts the nibble/bit to its natural integer type, i8, u8 or bool; unary
 *  `+` triggers that conversion. For byte-sized types, the indexed wrapper struct exposes the
 *  primitive directly through `.raw_`.
 */
template <typename vec_type_>
static auto read_element_(vec_type_ const &v, std::size_t i) {
    if constexpr (nk::dimensions_per_value<typename vec_type_::value_type>() > 1) return +v[i];
    else return v[i].raw_;
}

/** The buffers of one side of a cast: elements, and for block-scaled dtypes their scales and the
 *  tensor scale, all in the memory of @p backend_type_. */
template <typename value_type_, typename backend_type_>
struct cast_operand {
    static constexpr nk_dtype_t dtype = value_type_::dtype();
    static constexpr bool scaled = nk_dtype_is_block_scaled(dtype);
    static constexpr bool has_tensor_scale = nk_block_scaled_format_of_dtype(dtype).tensor_scale_dtype == nk_f32_k;

    using bytes_t = backend_vector<u8_t, backend_type_>;
    using elements_t = std::conditional_t<scaled, bytes_t, backend_vector<value_type_, backend_type_>>;

    elements_t elements;
    bytes_t scales;
    bytes_t tensor_scale;

    cast_operand(std::size_t dimensions, backend_type_ const &backend)
        : elements(make_elements_(dimensions, backend)),
          scales(make_vector<u8_t>(
              backend, nk_block_scaled_scales_size(dimensions, nk_block_scaled_format_of_dtype(dtype)) + 1)),
          tensor_scale(make_vector<u8_t>(backend, sizeof(nk_f32_t))) {}

    nk_f32_t &tensor_scale_value() { return *reinterpret_cast<nk_f32_t *>(tensor_scale.raw_values_data()); }

    /** The reference a kernel takes for block-scaled dtypes, read-only or writable alike: every one
     *  starts as NVFP4's does, and MX formats never read the tensor scale. */
    struct reference_t {
        void *elements;
        void *scales;
        nk_f32_t *tensor_scale;
    };

    reference_t reference() {
        return {elements.raw_values_data(), scales.raw_values_data(),
                has_tensor_scale ? &tensor_scale_value() : nullptr};
    }

    /** What to pass as the kernel's operand: the reference for block-scaled dtypes, else the plain
     *  elements. */
    void *operand(reference_t &reference_storage) {
        if constexpr (scaled) return &reference_storage;
        else return elements.raw_values_data();
    }

    static elements_t make_elements_(std::size_t dimensions, backend_type_ const &backend) {
        if constexpr (scaled)
            return make_vector<u8_t>(backend,
                                     nk_block_scaled_elements_size(dimensions, nk_block_scaled_format_of_dtype(dtype)));
        else return make_vector<value_type_>(backend, dimensions);
    }
};

/** Tests a cast kernel against the serial kernel, byte for byte for block-scaled results and per
 *  logical element for plain ones. Either side may be plain or block-scaled: a block-scaled source
 *  is the serial encoding of random F32, a block-scaled destination with a tensor scale runs with a
 *  given scale and with one the kernel derives. */
template <typename from_type_, typename to_type_, typename backend_type_ = host_backend_t>
error_stats_t test_cast(cast_t kernel) {
    using source_t = cast_operand<from_type_, backend_type_>;
    using target_t = cast_operand<to_type_, backend_type_>;
    backend_type_ backend = make_backend<backend_type_>();
    error_stats_t stats(comparison_family_t::exact_k);
    split_mix_generator_t generator(case_stream_key());

    // Align to lcm(dims_per_value) so both buffers land on clean storage boundaries.
    std::size_t const aligned_dims = std::lcm(nk::dimensions_per_value<from_type_>(),
                                              nk::dimensions_per_value<to_type_>());
    std::size_t const dimensions = (test_run.settings.dense_dimensions / aligned_dims) * aligned_dims;

    source_t source(dimensions, backend);
    target_t target(dimensions, backend), reference(dimensions, backend);
    auto source_floats = make_vector<f32_t>(backend, dimensions);
    typename source_t::reference_t source_reference = source.reference();
    typename target_t::reference_t target_reference = target.reference(), reference_reference = reference.reference();
    void *source_operand = source.operand(source_reference);
    void *target_operand = target.operand(target_reference);
    void *reference_operand = reference.operand(reference_reference);

    auto compare_bytes = [&](auto &target_bytes, auto &reference_bytes) {
        for (std::size_t i = 0; i < target_bytes.size_bytes(); ++i)
            stats.accumulate(target_bytes[i], reference_bytes[i]);
    };

    // Halves pin the rounding of packed integers: ties to even, saturation, and NaN to zero
    if constexpr (from_type_::dtype() == nk_f32_k && (to_type_::dtype() == nk_i4_k || to_type_::dtype() == nk_u4_k))
        if (dimensions >= 16) {
            constexpr nk_f32_t halves[16] = {
                0.5f,  1.5f, 2.5f, 3.5f,  -0.5f, -1.5f, -2.5f,  0.9f,
                -0.9f, 6.5f, 7.5f, -7.5f, -8.5f, 20.0f, -20.0f, std::numeric_limits<nk_f32_t>::quiet_NaN()};
            constexpr int signed_codes[16] = {0, 2, 2, 4, 0, -2, -2, 1, -1, 6, 7, -8, -8, 7, -8, 0};
            constexpr int unsigned_codes[16] = {0, 2, 2, 4, 0, 0, 0, 1, 0, 6, 8, 0, 0, 15, 0, 0};
            for (std::size_t i = 0; i != 16; ++i) source.elements[i].raw_ = halves[i];
            backend.call(kernel, static_cast<void const *>(source_operand), from_type_::dtype(), target_operand,
                         to_type_::dtype(), nk_size_t(16));
            if (!stats.expect_status(backend.synchronize())) return stats;
            for (std::size_t i = 0; i != 16; ++i)
                stats.accumulate(int(read_element_(target.elements, i)),
                                 to_type_::dtype() == nk_i4_k ? signed_codes[i] : unsigned_codes[i]);
        }

    for (deadline_t const deadline = test_run.settings.deadline(); deadline.ahead();) {
        if constexpr (source_t::scaled) {
            fill_random(generator, source_floats);
            source.tensor_scale_value() = 0.0f;
            stats.expect_status(nk_cast_serial(source_floats.raw_values_data(), nk_f32_k, source_operand,
                                               from_type_::dtype(), dimensions, nullptr));
        }
        else if constexpr (target_t::scaled) fill_random(generator, source.elements);
        else fill_random_bits(generator, source.elements);
        // Midpoints of neighbouring target codes are ties, which random bits almost never meet
        if constexpr (from_type_::dtype() == nk_f32_k && !target_t::scaled)
            for (std::size_t i = 0; i < source.elements.size(); i += 2) {
                typename to_type_::raw_t const code = typename to_type_::raw_t(generator());
                typename to_type_::raw_t const codes[2] = {code, typename to_type_::raw_t(code + 1)};
                nk_f32_t neighbours[2];
                stats.expect_status(nk_cast_serial(codes, to_type_::dtype(), neighbours, nk_f32_k, 2, nullptr));
                source.elements[i].raw_ = (neighbours[0] + neighbours[1]) / 2;
            }

        for (float const tensor_scale : {1.0f, 0.0f}) {
            if (tensor_scale == 0.0f && !target_t::has_tensor_scale) continue;
            target.tensor_scale_value() = reference.tensor_scale_value() = tensor_scale;
            stats.expect_status(nk_cast_serial(source_operand, from_type_::dtype(), reference_operand,
                                               to_type_::dtype(), dimensions, nullptr));
            backend.call(kernel, static_cast<void const *>(source_operand), from_type_::dtype(), target_operand,
                         to_type_::dtype(), static_cast<nk_size_t>(dimensions));
            if (!stats.expect_status(backend.synchronize())) return stats;

            if constexpr (target_t::scaled) {
                compare_bytes(target.elements, reference.elements);
                compare_bytes(target.scales, reference.scales);
                if constexpr (target_t::has_tensor_scale) compare_bytes(target.tensor_scale, reference.tensor_scale);
            }
            else
                for (std::size_t i = 0; i < target.elements.size(); ++i)
                    stats.accumulate(read_element_(target.elements, i), read_element_(reference.elements, i));
        }
    }
    return stats;
}

/** Casts random bits between every pair of scalar types through @p kernel, matching the serial
 *  output byte for byte, NaN payloads included. U1 into signed integers is left out, as the serial
 *  I64 hub reads no U1 and converts whatever its buffers held. */
template <typename backend_type_ = host_backend_t>
error_stats_t test_cast_pairs(cast_t kernel) {
    nk_dtype_t const dtypes[] = {nk_f64_k,   nk_f32_k,  nk_f16_k,   nk_bf16_k,  nk_e4m3_k, nk_e5m2_k, nk_e2m3_k,
                                 nk_e3m2_k,  nk_e2m1_k, nk_ue8m0_k, nk_ue4m3_k, nk_f64c_k, nk_f32c_k, nk_f16c_k,
                                 nk_bf16c_k, nk_i64_k,  nk_i32_k,   nk_i16_k,   nk_i8_k,   nk_i4_k,   nk_u64_k,
                                 nk_u32_k,   nk_u16_k,  nk_u8_k,    nk_u4_k,    nk_u1_k};
    backend_type_ backend = make_backend<backend_type_>();
    error_stats_t stats(comparison_family_t::exact_k);
    split_mix_generator_t generator(case_stream_key());
    std::size_t const count = nk::divide_round_up(test_run.settings.dense_dimensions, 8) * 8, capacity = count * 16;
    auto source = make_vector<u8_t>(backend, capacity), target = make_vector<u8_t>(backend, capacity);
    auto reference = make_vector<u8_t>(capacity);

    for (deadline_t const deadline = test_run.settings.deadline(); deadline.ahead();)
        for (nk_dtype_t const from_type : dtypes) {
            fill_random_bits(generator, source);
            // Signaling NaNs, seldom drawn at random, keep payloads wherever serial does
            if (from_type == nk_bf16_k || from_type == nk_bf16c_k) {
                nk_u16_t const signaling[2] = {0x7F81, 0xFFBF};
                std::memcpy(source.raw_values_data(), signaling, sizeof(signaling));
            }
            for (nk_dtype_t const to_type : dtypes) {
                if (from_type == nk_u1_k && nk_dtype_family(to_type) == nk_dtype_family_int_k) continue;
                std::memset(target.raw_values_data(), 0, capacity);
                std::memset(reference.raw_values_data(), 0, capacity);
                stats.expect_status(nk_cast_serial(source.raw_values_data(), from_type, reference.raw_values_data(),
                                                   to_type, count, nullptr));
                backend.call(kernel, static_cast<void const *>(source.raw_values_data()), from_type,
                             static_cast<void *>(target.raw_values_data()), to_type, count);
                if (!stats.expect_status(backend.synchronize())) return stats;
                std::size_t const to_bytes = count * nk_dtype_bits(to_type) / NUMKONG_BITS_PER_BYTE;
                for (std::size_t i = 0; i < to_bytes; ++i) stats.accumulate(target[i], reference[i]);
            }
        }

    // BF16 widens by a shift to F32, and quieted with its payload to F64: signaling NaNs at both
    // payload ends and signs, a quiet NaN and infinity, 13 values for tails, aligned and one off
    nk_u16_t const codes[5] = {0x7F81, 0xFF81, 0x7FBF, 0x7FC1, 0x7F80};
    nk_u64_t const widened_f64[5] = {0x7FF8200000000000ull, 0xFFF8200000000000ull, 0x7FFFE00000000000ull,
                                     0x7FF8200000000000ull, 0x7FF0000000000000ull};
    std::size_t const codes_count = 13;
    for (std::size_t const shift : {std::size_t(0), std::size_t(1)})
        for (nk_dtype_t const from_type : {nk_bf16_k, nk_bf16c_k}) {
            std::size_t const lanes = from_type == nk_bf16c_k ? 2 : 1;
            nk_dtype_t const wides[2] = {lanes == 2 ? nk_f32c_k : nk_f32_k, lanes == 2 ? nk_f64c_k : nk_f64_k};
            for (nk_dtype_t const to_type : wides) {
                std::size_t const lane_bytes = nk_dtype_bits(to_type) / NUMKONG_BITS_PER_BYTE / lanes;
                std::byte *const from = reinterpret_cast<std::byte *>(source.raw_values_data()) + shift * 2 * lanes;
                std::byte *const to = reinterpret_cast<std::byte *>(target.raw_values_data()) +
                                      shift * lane_bytes * lanes;
                for (std::size_t lane = 0; lane < codes_count * lanes; ++lane)
                    std::memcpy(from + lane * 2, codes + lane % 5, 2);
                std::memset(target.raw_values_data(), 0, capacity);
                backend.call(kernel, static_cast<void const *>(from), from_type, static_cast<void *>(to), to_type,
                             codes_count);
                if (!stats.expect_status(backend.synchronize())) return stats;
                for (std::size_t lane = 0; lane < codes_count * lanes; ++lane) {
                    nk_u64_t widened = 0;
                    std::memcpy(&widened, to + lane * lane_bytes, lane_bytes);
                    nk_u64_t const expected = lane_bytes == 4 ? nk_u64_t(codes[lane % 5]) << 16 : widened_f64[lane % 5];
                    stats.expect_true(widened == expected, "a BF16 code widened to other bits than its constant");
                }
            }
        }
    return stats;
}

/** Casts F32 into every packed type and back through @p kernel, requiring element i of each byte in
 *  its bits i × b through (i + 1) × b − 1, b being the bits per element. */
template <typename backend_type_ = host_backend_t>
error_stats_t test_cast_packed_order(cast_t kernel) {
    constexpr std::size_t dimensions = 64;
    backend_type_ backend = make_backend<backend_type_>();
    error_stats_t stats(comparison_family_t::exact_k);
    auto values = make_vector<f32_t>(backend, dimensions), decoded = make_vector<f32_t>(backend, dimensions);
    auto packed = make_vector<u8_t>(backend, dimensions);
    auto packed_order = [&]<typename packed_type_>() {
        constexpr std::size_t per_byte = nk::dimensions_per_value<packed_type_>();
        constexpr unsigned bits = NUMKONG_BITS_PER_BYTE / per_byte, codes = 1u << bits;
        // A byte repeating one code decodes to that code's value in every order
        for (std::size_t i = 0; i != per_byte; ++i) packed[i].raw_ = nk_u8_t((i + 1) % codes * (0xFF / (codes - 1)));
        backend.call(kernel, static_cast<void const *>(packed.raw_values_data()), packed_type_::dtype(),
                     static_cast<void *>(decoded.raw_values_data()), nk_f32_k, nk_size_t(per_byte * per_byte));
        if (!stats.expect_status(backend.synchronize())) return;
        nk_u8_t expected = 0;
        for (std::size_t i = 0; i != per_byte; ++i) {
            expected |= nk_u8_t((i + 1) % codes << (i * bits));
            for (std::size_t j = i; j < dimensions; j += per_byte) values[j].raw_ = decoded[i * per_byte].raw_;
        }
        backend.call(kernel, static_cast<void const *>(values.raw_values_data()), nk_f32_k,
                     static_cast<void *>(packed.raw_values_data()), packed_type_::dtype(), nk_size_t(dimensions));
        if (!stats.expect_status(backend.synchronize())) return;
        for (std::size_t i = 0; i != dimensions / per_byte; ++i) stats.accumulate(int(packed[i].raw_), int(expected));
        backend.call(kernel, static_cast<void const *>(packed.raw_values_data()), packed_type_::dtype(),
                     static_cast<void *>(decoded.raw_values_data()), nk_f32_k, nk_size_t(dimensions));
        if (!stats.expect_status(backend.synchronize())) return;
        for (std::size_t i = 0; i != dimensions; ++i) stats.accumulate(decoded[i].raw_, values[i].raw_);
    };
    [&]<typename... packed_types_>(std::type_identity<packed_types_>...) {
        (packed_order.template operator()<packed_types_>(), ...);
    }(std::type_identity<e2m1x2_t> {}, std::type_identity<i4x2_t> {}, std::type_identity<u4x2_t> {},
      std::type_identity<u1x8_t> {});
    return stats;
}

/** Casts every block-scaled format from F32 and to F32, and three transcodes covering each distinct
 *  path, through @c test_cast: a 16-element block into a 32-element one, the reverse with a derived
 *  tensor scale, and a widening between two MX formats. The 17 pairs split one kernel's time limit,
 *  and the first pair to fail names the failure. */
template <typename backend_type_ = host_backend_t>
error_stats_t test_cast_block_scaled(cast_t kernel) {
    constexpr int pairs_count = 17;
    // Each pair runs its trials for its share of the case's time limit, restored once the pairs ran
    std::chrono::milliseconds const pair_share = test_run.settings.time_limit / pairs_count;
    std::chrono::milliseconds const time_limit = std::exchange(
        test_run.settings.time_limit,
        pair_share < std::chrono::milliseconds(1) ? std::chrono::milliseconds(1) : pair_share);
    error_stats_t stats(comparison_family_t::exact_k);
    auto pair = [&]<typename from_type_, typename to_type_>() {
        static std::string const name = fmt::format("{} → {}", from_type_::dtype_name(), to_type_::dtype_name());
        error_stats_t const pair_stats = test_cast<from_type_, to_type_, backend_type_>(kernel);
        stats.merge(pair_stats);
        if (should_fail(pair_stats)) stats.expect_true(false, name.c_str());
    };
    [&]<typename... format_types_>(std::type_identity<format_types_>...) {
        ((pair.template operator()<f32_t, format_types_>(), pair.template operator()<format_types_, f32_t>()), ...);
    }(std::type_identity<nvfp4_t> {}, std::type_identity<mxfp4_t> {}, std::type_identity<mxfp6e2m3_t> {},
      std::type_identity<mxfp6e3m2_t> {}, std::type_identity<mxfp8e4m3_t> {}, std::type_identity<mxfp8e5m2_t> {},
      std::type_identity<mxint8_t> {});
    pair.template operator()<nvfp4_t, mxfp8e4m3_t>();
    pair.template operator()<mxfp8e4m3_t, nvfp4_t>();
    pair.template operator()<mxfp4_t, mxfp8e5m2_t>();
    test_run.settings.time_limit = time_limit;
    return stats;
}

} // namespace ashvardanian::numkong::test

#endif // NUMKONG_TEST_CAST_HPP
