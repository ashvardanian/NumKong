/**
 *  @file test/cast.hpp
 *  @author Ash Vardanian
 *  @date October 1, 2026
 *  @brief Backend-neutral conversion scenarios, run on the host and on devices alike.
 *
 *  Every scenario is a template over a backend owning where the operands live and when results
 *  become readable, @c host_backend_t by default, and judges its kernel by elementwise references.
 */
#pragma once
#ifndef NUMKONG_TEST_CAST_HPP
#define NUMKONG_TEST_CAST_HPP

#include <cstring> // `std::memset`

#include <numeric> // `std::lcm`

#include "numkong/cast.h" // `nk_block_scaled_elements_size`, `nk_block_scaled_scales_size`

#include "harness.hpp" // `error_stats_t`, `dtype`

namespace ashvardanian::numkong::test {

using cast_t = nk_status_t (*)(void const *, nk_dtype_t, void *, nk_dtype_t, nk_size_t, nk_stream_t);

/**
 *  @brief Pull one logical element out of a vector as a primitive comparable value.
 *
 *  Packed value types, i4x2, u4x2, u1x8 and e2m1x2, compare their raw codes through @c code, so a
 *  cast is judged bit for bit; byte-sized types expose their primitive through @c raw_.
 */
template <typename vec_type_>
static auto read_element_(vec_type_ &v, std::size_t i) {
    if constexpr (nk::dimensions_per_value<typename vec_type_::value_type>() > 1) return v[i].code();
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

/** Dimension @p index of a buffer of @p scalar_type_, exact in the harness's complex wide type: a
 *  real dimension carries a zero imaginary part. */
template <typename scalar_type_>
f118c_t wide_dimension_reference(void const *buffer, std::size_t index) noexcept {
    auto const *const values = static_cast<scalar_type_ const *>(buffer);
    constexpr std::size_t per_value = nk::dimensions_per_value<scalar_type_>();
    if constexpr (scalar_type_::is_complex())
        return f118c_t(widen<f118_t>(values[index].real()), widen<f118_t>(values[index].imag()));
    else if constexpr (per_value > 1) {
        double decoded[per_value];
        decode_values(values + index / per_value, per_value, decoded);
        return f118c_t(decoded[index % per_value]);
    }
    else return f118c_t(widen<f118_t>(values[index]));
}

/** Writes @p value into dimension @p index of a buffer of @p scalar_type_, rounding as @c narrow
 *  and @c encode_values do, a real destination keeping the real part. */
template <typename scalar_type_>
void store_wide_reference(void *buffer, std::size_t index, f118c_t value) noexcept {
    auto *const values = static_cast<scalar_type_ *>(buffer);
    constexpr std::size_t per_value = nk::dimensions_per_value<scalar_type_>();
    if constexpr (scalar_type_::is_complex()) {
        using component_t = typename scalar_type_::component_t;
        values[index] = scalar_type_(narrow<component_t>(value.real()), narrow<component_t>(value.imag()));
    }
    else if constexpr (per_value > 1) {
        double decoded[per_value];
        decode_values(values + index / per_value, per_value, decoded);
        decoded[index % per_value] = static_cast<double>(value.real());
        encode_values(decoded, per_value, values + index / per_value);
    }
    else values[index] = narrow<scalar_type_>(value.real());
}

/** Casts @p count dimensions of @p source into @p target element by element through the scalar
 *  conversions, plain sides through the wide type and block-scaled ones through F32: the
 *  reference cast kernels are judged by. */
template <typename from_type_, typename to_type_, typename source_type_, typename target_type_>
void cast_reference(source_type_ &source, target_type_ &target, std::size_t count) {
    auto const read = [&](std::size_t index) {
        if constexpr (source_type_::scaled)
            return f118c_t(block_scaled_value_at<from_type_>(
                source.elements.raw_values_data(), source.scales.raw_values_data(),
                source_type_::has_tensor_scale ? source.tensor_scale_value() : 1.0f, index));
        else return wide_dimension_reference<from_type_>(source.elements.raw_values_data(), index);
    };
    if constexpr (target_type_::scaled) {
        std::vector<float> floats(count);
        for (std::size_t index = 0; index != count; ++index) floats[index] = static_cast<float>(read(index).real());
        block_scaled_encode_reference<to_type_>(floats.data(), count, target.elements.raw_values_data(),
                                                target.scales.raw_values_data(), &target.tensor_scale_value());
    }
    else
        for (std::size_t index = 0; index != count; ++index)
            store_wide_reference<to_type_>(target.elements.raw_values_data(), index, read(index));
}

/** Tests a cast kernel against @c cast_reference, byte for byte for block-scaled results and per
 *  logical element for plain ones. Either side may be plain or block-scaled: a block-scaled source
 *  is the reference encoding of random F32, a block-scaled destination with a tensor scale runs
 *  with a given scale and with one the kernel derives. */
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
    typename target_t::reference_t target_reference = target.reference();
    void *source_operand = source.operand(source_reference);
    void *target_operand = target.operand(target_reference);

    auto compare_bytes = [&](auto &target_bytes, auto &reference_bytes) {
        for (std::size_t i = 0; i < target_bytes.size_bytes(); ++i)
            stats.accumulate(target_bytes[i], reference_bytes[i]);
    };

    // Halves pin the rounding of packed integers: ties to even, saturation, and NaN to zero
    if constexpr (std::numeric_limits<from_type_>::digits == std::numeric_limits<float>::digits &&
                  std::numeric_limits<from_type_>::is_iec559 && nk::is_integral_dtype<to_type_>() &&
                  nk::dimensions_per_value<to_type_>() == 2)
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
                                 nk::is_signed_dtype<to_type_>() ? signed_codes[i] & 0x0F : unsigned_codes[i]);
        }

    for (deadline_t const deadline = test_run.settings.deadline(); deadline.ahead();) {
        if constexpr (source_t::scaled) {
            fill_random(generator, source_floats);
            source.tensor_scale_value() = 0.0f;
            block_scaled_encode_reference<from_type_>(source_floats.raw_values_data(), dimensions,
                                                      source.elements.raw_values_data(),
                                                      source.scales.raw_values_data(), &source.tensor_scale_value());
        }
        else if constexpr (target_t::scaled) fill_random(generator, source.elements);
        else fill_random_bits(generator, source.elements);
        // Midpoints of neighbouring target codes are ties, which random bits almost never meet
        if constexpr (std::numeric_limits<from_type_>::digits == std::numeric_limits<float>::digits &&
                      std::numeric_limits<from_type_>::is_iec559 && !target_t::scaled)
            for (std::size_t i = 0; i < source.elements.size(); i += 2) {
                typename to_type_::raw_t const code = typename to_type_::raw_t(generator());
                to_type_ const codes[2] = {to_type_::from_raw(code),
                                           to_type_::from_raw(typename to_type_::raw_t(code + 1))};
                double neighbours[2];
                decode_values(codes, 2, neighbours);
                source.elements[i].raw_ = static_cast<nk_f32_t>((neighbours[0] + neighbours[1]) / 2);
            }

        for (float const tensor_scale : {1.0f, 0.0f}) {
            if (tensor_scale == 0.0f && !target_t::has_tensor_scale) continue;
            target.tensor_scale_value() = reference.tensor_scale_value() = tensor_scale;
            cast_reference<from_type_, to_type_>(source, reference, dimensions);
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

/** How the pairs test reads and writes one dtype through the wide type. */
struct wide_codec_reference_t {
    nk_dtype_t dtype;
    f118c_t (*read)(void const *, std::size_t) noexcept;
    void (*write)(void *, std::size_t, f118c_t) noexcept;
};

template <typename scalar_type_>
constexpr wide_codec_reference_t wide_codec_reference() noexcept {
    return {scalar_type_::dtype(), &wide_dimension_reference<scalar_type_>, &store_wide_reference<scalar_type_>};
}

/** Whether @p actual and @p expected hold the same value with the same signs in both parts, any NaN
 *  matching a NaN of its sign, so NaN payloads may differ. */
inline bool same_dimension_reference(f118c_t actual, f118c_t expected) noexcept {
    auto const same_part = [](f118_t got, f118_t wanted) noexcept {
        double const got_double = static_cast<double>(got), wanted_double = static_cast<double>(wanted);
        bool const same_value = std::isnan(wanted_double) ? std::isnan(got_double) : got_double == wanted_double;
        return same_value && std::signbit(got_double) == std::signbit(wanted_double);
    };
    return same_part(actual.real(), expected.real()) && same_part(actual.imag(), expected.imag());
}

/** Casts random bits between every pair of scalar types through @p kernel, matching the wide
 *  references byte for byte, except that a NaN only keeps its sign. U1 into signed integers is
 *  left out, as the serial I64 hub reads no U1 and converts whatever its buffers held. */
template <typename backend_type_ = host_backend_t>
error_stats_t test_cast_pairs(cast_t kernel) {
    wide_codec_reference_t const codecs[] = {
        wide_codec_reference<f64_t>(),   wide_codec_reference<f32_t>(),   wide_codec_reference<f16_t>(),
        wide_codec_reference<bf16_t>(),  wide_codec_reference<e4m3_t>(),  wide_codec_reference<e5m2_t>(),
        wide_codec_reference<e2m3_t>(),  wide_codec_reference<e3m2_t>(),  wide_codec_reference<e2m1x2_t>(),
        wide_codec_reference<ue8m0_t>(), wide_codec_reference<ue4m3_t>(), wide_codec_reference<f64c_t>(),
        wide_codec_reference<f32c_t>(),  wide_codec_reference<f16c_t>(),  wide_codec_reference<bf16c_t>(),
        wide_codec_reference<i64_t>(),   wide_codec_reference<i32_t>(),   wide_codec_reference<i16_t>(),
        wide_codec_reference<i8_t>(),    wide_codec_reference<i4x2_t>(),  wide_codec_reference<u64_t>(),
        wide_codec_reference<u32_t>(),   wide_codec_reference<u16_t>(),   wide_codec_reference<u8_t>(),
        wide_codec_reference<u4x2_t>(),  wide_codec_reference<u1x8_t>()};
    backend_type_ backend = make_backend<backend_type_>();
    error_stats_t stats(comparison_family_t::exact_k);
    split_mix_generator_t generator(case_stream_key());
    nk_size_t alignment = 1, widest_bits = 0;
    for (auto const &codec : codecs) {
        alignment = std::lcm(alignment, nk_dimensions_per_value(codec.dtype));
        widest_bits = nk::max_of(widest_bits, nk_dtype_bits(codec.dtype));
    }
    std::size_t const count = nk::divide_round_up(test_run.settings.dense_dimensions, alignment) * alignment;
    std::size_t const bytes = count * widest_bits / NUMKONG_BITS_PER_BYTE;
    auto source = make_vector<nk::byte_t>(backend, bytes), target = make_vector<nk::byte_t>(backend, bytes);
    auto reference = make_vector<nk::byte_t>(bytes);

    auto const check_pair = [&](wide_codec_reference_t const &from, wide_codec_reference_t const &to) {
        if (from.dtype == nk_u1_k && nk_dtype_family(to.dtype) == nk_dtype_family_int_k) return true;
        for (std::size_t index = 0; index != count; ++index)
            to.write(reference.raw_values_data(), index, from.read(source.raw_values_data(), index));
        backend.call(kernel, static_cast<void const *>(source.raw_values_data()), from.dtype,
                     static_cast<void *>(target.raw_values_data()), to.dtype, count);
        if (!stats.expect_status(backend.synchronize())) return false;
        for (std::size_t index = 0; index != count; ++index)
            stats.expect_true(same_dimension_reference(to.read(target.raw_values_data(), index),
                                                       to.read(reference.raw_values_data(), index)),
                              "a cast differs from its wide reference");
        return true;
    };
    auto const check_pairs = [&] {
        for (wide_codec_reference_t const &from : codecs) {
            fill_random_bits(generator, source);
            for (wide_codec_reference_t const &to : codecs)
                if (!check_pair(from, to)) return false;
        }
        return true;
    };
    for (deadline_t const deadline = test_run.settings.deadline(); deadline.ahead();)
        if (!check_pairs()) return stats;

    // BF16 signaling NaNs keep their payload when widened, but only F64 quiets them.
    constexpr nk_u16_t codes[] = {0x7F81, 0xFF81, 0x7FBF, 0x7FC1, 0x7F80};
    constexpr nk_u64_t widened_f64[] = {0x7FF8200000000000ull, 0xFFF8200000000000ull, 0x7FFFE00000000000ull,
                                        0x7FF8200000000000ull, 0x7FF0000000000000ull};
    constexpr nk_dtype_t widenings[][2] = {{nk_bf16_k, nk_f32_k},
                                           {nk_bf16_k, nk_f64_k},
                                           {nk_bf16c_k, nk_f32c_k},
                                           {nk_bf16c_k, nk_f64c_k}};
    constexpr std::size_t tail_count = 13, max_shift = 1;
    for (auto const &[from_type, to_type] : widenings) {
        std::size_t const from_bytes = nk_dtype_bits(from_type) / NUMKONG_BITS_PER_BYTE;
        std::size_t const to_bytes = nk_dtype_bits(to_type) / NUMKONG_BITS_PER_BYTE;
        std::size_t const lanes = from_bytes / sizeof(codes[0]), lane_bytes = to_bytes / lanes;
        resize_vector(source, (tail_count + max_shift) * from_bytes);
        resize_vector(target, (tail_count + max_shift) * to_bytes);
        for (std::size_t shift = 0; shift <= max_shift; ++shift) {
            auto *from = source.raw_values_data() + shift * from_bytes;
            auto *to = target.raw_values_data() + shift * to_bytes;
            for (std::size_t lane = 0; lane < tail_count * lanes; ++lane)
                std::memcpy(from + lane * sizeof(codes[0]), &codes[lane % std::size(codes)], sizeof(codes[0]));
            std::memset(to, 0, tail_count * to_bytes);
            backend.call(kernel, static_cast<void const *>(from), from_type, static_cast<void *>(to), to_type,
                         tail_count);
            if (!stats.expect_status(backend.synchronize())) return stats;
            for (std::size_t lane = 0; lane < tail_count * lanes; ++lane) {
                nk_u64_t widened = 0;
                std::memcpy(&widened, to + lane * lane_bytes, lane_bytes);
                std::size_t const index = lane % std::size(codes);
                nk_u64_t const expected = lane_bytes == sizeof(nk_u32_t) ? nk_u64_t(codes[index]) << 16
                                                                         : widened_f64[index];
                stats.expect_true(widened == expected, "a BF16 code widened to other bits than its constant");
            }
        }
    }

    // Narrowing quiets a signaling NaN, even one whose payload F16 can't hold.
    constexpr nk_u32_t wide[] = {0x7F800001u, 0xFF800001u, 0x7FA02000u, 0x7FC00000u, 0x7F800000u};
    constexpr nk_u16_t narrowed[] = {0x7E00, 0xFE00, 0x7F01, 0x7E00, 0x7C00};
    resize_vector(source, tail_count * sizeof(wide[0]));
    resize_vector(target, tail_count * sizeof(narrowed[0]));
    for (std::size_t index = 0; index < tail_count; ++index)
        std::memcpy(source.raw_values_data() + index * sizeof(wide[0]), &wide[index % std::size(wide)],
                    sizeof(wide[0]));
    backend.call(kernel, static_cast<void const *>(source.raw_values_data()), nk_f32_k,
                 static_cast<void *>(target.raw_values_data()), nk_f16_k, tail_count);
    if (!stats.expect_status(backend.synchronize())) return stats;
    for (std::size_t index = 0; index < tail_count; ++index) {
        nk_u16_t actual = 0;
        std::memcpy(&actual, target.raw_values_data() + index * sizeof(actual), sizeof(actual));
        stats.expect_true(actual == narrowed[index % std::size(narrowed)], "an F32 narrowed to other F16 bits");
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
    for (nk_dtype_t const data_type : {nk_e2m1_k, nk_i4_k, nk_u4_k, nk_u1_k}) {
        std::size_t const per_byte = nk_dimensions_per_value(data_type);
        unsigned const bits = nk_dtype_bits(data_type), codes = 1u << bits;
        // A byte repeating one code decodes to that code's value in every order.
        for (std::size_t index = 0; index != per_byte; ++index)
            packed[index].raw_ = nk_u8_t((index + 1) % codes * (0xFF / (codes - 1)));
        backend.call(kernel, static_cast<void const *>(packed.raw_values_data()), data_type,
                     static_cast<void *>(decoded.raw_values_data()), nk_f32_k, nk_size_t(per_byte * per_byte));
        if (!stats.expect_status(backend.synchronize())) continue;
        nk_u8_t expected = 0;
        for (std::size_t index = 0; index != per_byte; ++index) {
            expected |= nk_u8_t((index + 1) % codes << (index * bits));
            for (std::size_t destination = index; destination < dimensions; destination += per_byte)
                values[destination].raw_ = decoded[index * per_byte].raw_;
        }
        backend.call(kernel, static_cast<void const *>(values.raw_values_data()), nk_f32_k,
                     static_cast<void *>(packed.raw_values_data()), data_type, nk_size_t(dimensions));
        if (!stats.expect_status(backend.synchronize())) continue;
        for (std::size_t index = 0; index != dimensions / per_byte; ++index)
            stats.accumulate(int(packed[index].raw_), int(expected));
        backend.call(kernel, static_cast<void const *>(packed.raw_values_data()), data_type,
                     static_cast<void *>(decoded.raw_values_data()), nk_f32_k, nk_size_t(dimensions));
        if (!stats.expect_status(backend.synchronize())) continue;
        for (std::size_t index = 0; index != dimensions; ++index)
            stats.accumulate(decoded[index].raw_, values[index].raw_);
    }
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
        static constexpr auto name = [] {
            constexpr std::string_view from = from_type_::dtype_name(), arrow = " → ", to = to_type_::dtype_name();
            std::array<char, from.size() + arrow.size() + to.size() + 1> text {};
            auto out = text.begin();
            for (auto part : {from, arrow, to}) out = std::copy(part.begin(), part.end(), out);
            return text;
        }();
        error_stats_t const pair_stats = test_cast<from_type_, to_type_, backend_type_>(kernel);
        stats.merge(pair_stats);
        if (should_fail(pair_stats)) stats.expect_true(false, name.data());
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

/** Every encoding of the float @p source_type_, 2^32 or 2^16 of them in 1M batches, into the FP8
 *  or FP6 @p destination_dtype through @p kernel and through @p convert, which @p run_on_device
 *  applies to @p device_source_type_ values, comparing the low @p mask bits. NaN inputs are
 *  skipped, as the device and NumKong pick different NaN codes. */
template <typename source_type_, typename device_source_type_, typename run_type_, typename convert_type_>
bool sweep_narrowing_(char const *label, nk_dtype_t destination_dtype, unsigned mask, cast_t kernel,
                      run_type_ run_on_device, convert_type_ convert) {
    using bits_t = typename source_type_::uint_t;
    constexpr std::uint64_t total = std::uint64_t(1) << (8 * sizeof(bits_t));
    constexpr std::size_t batch = static_cast<std::size_t>(nk::min_of<std::uint64_t>(total, 1u << 20));
    std::vector<bits_t> source(batch);
    std::vector<unsigned char> device(batch), numkong(batch);
    std::size_t mismatches = 0;
    for (std::uint64_t first = 0; first < total; first += batch) {
        for (std::size_t i = 0; i != batch; ++i) source[i] = static_cast<bits_t>(first + i);
        if (!run_on_device(reinterpret_cast<device_source_type_ const *>(source.data()), device.data(), batch, convert))
            return false;
        if (kernel(source.data(), source_type_::dtype(), numkong.data(), destination_dtype, batch, nullptr) !=
            nk_success_k)
            return false;
        for (std::size_t i = 0; i != batch; ++i) {
            if (source_type_::from_bits(source[i]).is_nan() || (device[i] & mask) == (numkong[i] & mask)) continue;
            if (mismatches++ < 4)
                fmt::println(stderr, "  [{}] input 0x{:x} → device 0x{:02x} NumKong 0x{:02x}", label, source[i],
                             device[i], numkong[i]);
        }
    }
    if (mismatches > 0) fmt::println(stderr, "  [{}] total mismatches: {}", label, mismatches);
    return mismatches == 0;
}

/** All @p codes FP8 or FP6 codes of @p source_dtype into the float @p destination_type_ through
 *  @p kernel and through @p convert, which @p run_on_device applies into values of
 *  @p device_destination_type_ , any NaN matching any other. */
template <typename destination_type_, typename device_destination_type_, typename run_type_, typename convert_type_>
bool sweep_widening_(char const *label, nk_dtype_t source_dtype, std::size_t codes, cast_t kernel,
                     run_type_ run_on_device, convert_type_ convert) {
    using bits_t = typename destination_type_::uint_t;
    std::vector<unsigned char> source(codes);
    std::vector<bits_t> device(codes), numkong(codes);
    for (std::size_t i = 0; i != codes; ++i) source[i] = static_cast<unsigned char>(i);
    if (!run_on_device(source.data(), reinterpret_cast<device_destination_type_ *>(device.data()), codes, convert))
        return false;
    if (kernel(source.data(), source_dtype, numkong.data(), destination_type_::dtype(), codes, nullptr) != nk_success_k)
        return false;
    std::size_t mismatches = 0;
    for (std::size_t i = 0; i != codes; ++i) {
        bool const both_nan = destination_type_::from_bits(device[i]).is_nan() &&
                              destination_type_::from_bits(numkong[i]).is_nan();
        if (both_nan || device[i] == numkong[i]) continue;
        if (mismatches++ < 4) fmt::println(stderr, "  [{}] input 0x{:02x} mismatch", label, i);
    }
    if (mismatches > 0) fmt::println(stderr, "  [{}] total mismatches: {}", label, mismatches);
    return mismatches == 0;
}

} // namespace ashvardanian::numkong::test

#endif // NUMKONG_TEST_CAST_HPP
