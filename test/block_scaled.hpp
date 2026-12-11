/**
 *  @file test/block_scaled.hpp
 *  @author Ash Vardanian
 *  @date December 10, 2026
 *  @brief Random planar block-scaled rows, shared by the test and benchmark harnesses.
 */
#pragma once
#ifndef NUMKONG_TEST_BLOCK_SCALED_HPP
#define NUMKONG_TEST_BLOCK_SCALED_HPP

#include <cstddef> // `std::size_t`

#include "numkong/types.hpp"
#include "numkong/vector.hpp" // `ashvardanian::numkong::vector`

namespace ashvardanian::numkong::test {

/** Bytes of element codes in a planar block-scaled row of @p dimensions. */
template <typename scalar_type_>
constexpr std::size_t block_scaled_code_bytes(std::size_t dimensions) noexcept {
    return dimensions * scalar_type_::bits_per_dimension() / 8;
}

/** Random planar block-scaled rows: random finite codes under scales within 2^±20 wherever the
 *  scale type reaches, so every distance stays finite in F32. */
template <typename scalar_type_, typename allocator_type_, typename generator_type_>
void fill_random_block_scaled(generator_type_ &generator,
                              ashvardanian::numkong::vector<scalar_type_, allocator_type_> &row) {
    using element_t = typename scalar_type_::element_t;
    using scale_t = typename scalar_type_::scale_t;
    constexpr unsigned code_bits = 1 + scalar_type_::exponent_bits() + scalar_type_::mantissa_bits();
    constexpr unsigned codes_per_byte = 8 / scalar_type_::bits_per_dimension();
    constexpr nk_u8_t byte_mask = static_cast<nk_u8_t>((1u << (code_bits * codes_per_byte)) - 1);
    constexpr nk_u8_t sign = static_cast<nk_u8_t>(1u << (code_bits - 1));
    constexpr int scale_bias = (1 << (scale_t::exponent_bits() - 1)) - 1;
    constexpr int scale_low = (scale_bias - 20) << scale_t::mantissa_bits();
    constexpr int scale_high = (scale_bias + 20) << scale_t::mantissa_bits();
    constexpr nk_u8_t lowest_scale = static_cast<nk_u8_t>(scale_low < 1 ? 1 : scale_low);
    constexpr nk_u8_t highest_scale = static_cast<nk_u8_t>(
        scale_high > scale_t::finite_max().raw_ ? scale_t::finite_max().raw_ : scale_high);
    nk_u8_t *const bytes = reinterpret_cast<nk_u8_t *>(row.values_data());
    std::size_t const dimensions = row.size(), code_bytes = block_scaled_code_bytes<scalar_type_>(dimensions);
    for (std::size_t i = 0; i != code_bytes; ++i) {
        nk_u8_t code = static_cast<nk_u8_t>(generator()) & byte_mask;
        // Magnitudes past the finite maximum encode NaN or infinity
        if constexpr (scalar_type_::has_nan() || scalar_type_::has_infinity())
            if ((code & (sign - 1)) > element_t::finite_max().raw_)
                code = static_cast<nk_u8_t>((code & sign) | element_t::finite_max().raw_);
        bytes[i] = code;
    }
    for (std::size_t i = 0; i != dimensions / scalar_type_::dimensions_per_value(); ++i)
        bytes[code_bytes + i] = static_cast<nk_u8_t>(lowest_scale + generator.below(highest_scale - lowest_scale + 1));
}

} // namespace ashvardanian::numkong::test

#endif // NUMKONG_TEST_BLOCK_SCALED_HPP
