/**
 *  @file cpp/numkong/cast.hpp
 *  @author Ash Vardanian
 *  @date March 20, 2026
 *  @brief C++ wrappers for SIMD-accelerated type casting, of runs and of single scalars.
 *
 *  The scalar verbs convert what the scalar types hold as storage alone: @c nk::cast converts
 *  one value, @c nk::to_f32 widens one, and @c nk::decode_to and @c nk::encode_from convert one
 *  block of a block-scaled format.
 *
 *  @code{.cpp}
 *  nk::f16_t half = nk::cast<nk::f32_t, nk::f16_t>(1.5f);
 *  float wide = nk::to_f32(half);
 *  auto [narrow, status] = nk::cast<nk::f32_t, nk::e4m3_t>(wide, nk::default_capabilities(), nullptr);
 *  @endcode
 */
#ifndef NUMKONG_CAST_HPP
#define NUMKONG_CAST_HPP

#if defined(NUMKONG_HEADER_ONLY) && NUMKONG_HEADER_ONLY
#error "The NumKong C++ SDK links the library; link numkong::cpp, not numkong::header"
#endif

#include <cstddef> // `std::size_t`

#include <span>        // `std::span`
#include <type_traits> // `std::is_same_v`

#include "numkong/cast.h" // `nk_cast_best`

#include "numkong/devices.hpp" // `default_capabilities`
#include "numkong/tensor.hpp"  // `data`
#include "numkong/types.hpp"   // `f32_t`
#include "numkong/vector.hpp"  // `data`

namespace ashvardanian::numkong {

/**
 *  @brief Elementwise type-cast from one numeric type to another.
 *  @param[in] from Source, a run or a tensor of any rank.
 *  @param[out] to Destination of the same dimensions.
 *  @param[in] capabilities Capabilities to pick from.
 *  @param[in] stream Null on the CPU, or the stream of the device @p capabilities describes.
 *  @return @c unexpected_dimensions_k when the shapes differ, or an operand is strided or ends
 *      mid-value; each row must contain whole storage values on both sides.
 *
 *  @tparam from_dtype_ The source type, when the storage is raw.
 *  @tparam to_dtype_ The destination type, when the storage is raw.
 */
template <typename from_dtype_ = void, typename to_dtype_ = void, a_vector_operand<from_dtype_> from_type_,
          typename to_type_, typename from_value_type_ = dtype_of<from_type_, from_dtype_>,
          a_numeric_dtype to_value_type_ = dtype_of<std::remove_cvref_t<to_type_>, to_dtype_>>
    requires a_mutable_vector_of<to_type_, to_value_type_> &&
             (!a_block_scaled_dtype<from_value_type_> && !a_block_scaled_dtype<to_value_type_>)
status_t cast(from_type_ const &from, to_type_ &&to, nk_capability_t capabilities = default_capabilities(),
              nk_stream_t stream = nullptr) noexcept {
    auto const [from_view, from_status] = view_of<from_value_type_>(from);
    auto const [to_span, to_status] = span_of<to_value_type_>(to);
    if (failed(from_status) || failed(to_status) || !shapes_match_out_(from_view, to_span))
        return status_t::unexpected_dimensions_k;
    auto const [source, source_status] = from_view.values();
    auto const [destination, destination_status] = to_span.values();
    if (failed(source_status) || failed(destination_status)) return status_t::unexpected_dimensions_k;
    return static_cast<status_t>(nk_cast_best(source.data(), from_value_type_::dtype(), destination.data(),
                                              to_value_type_::dtype(), from_view.numel(), capabilities, stream));
}

#pragma region Scalar Casts

/** Whether @p scalar_type_ widens to @c f32 and narrows from it through its own scalar kernels. */
template <typename scalar_type_>
constexpr bool has_f32_codec_() noexcept {
    return std::is_same_v<scalar_type_, f16_t> || std::is_same_v<scalar_type_, bf16_t> ||
           std::is_same_v<scalar_type_, e4m3_t> || std::is_same_v<scalar_type_, e5m2_t> ||
           std::is_same_v<scalar_type_, e2m3_t> || std::is_same_v<scalar_type_, e3m2_t> ||
           std::is_same_v<scalar_type_, ue8m0_t> || std::is_same_v<scalar_type_, ue4m3_t>;
}

template <typename scalar_type_>
float widen_to_f32_(scalar_type_ value, nk_capability_t capabilities) noexcept {
    float result;
    if constexpr (std::is_same_v<scalar_type_, f16_t>) nk_f16_to_f32_best(&value.raw_, &result, capabilities);
    else if constexpr (std::is_same_v<scalar_type_, bf16_t>) nk_bf16_to_f32_best(&value.raw_, &result, capabilities);
    else if constexpr (std::is_same_v<scalar_type_, e4m3_t>) nk_e4m3_to_f32_best(&value.raw_, &result, capabilities);
    else if constexpr (std::is_same_v<scalar_type_, e5m2_t>) nk_e5m2_to_f32_best(&value.raw_, &result, capabilities);
    else if constexpr (std::is_same_v<scalar_type_, e2m3_t>) nk_e2m3_to_f32_best(&value.raw_, &result, capabilities);
    else if constexpr (std::is_same_v<scalar_type_, e3m2_t>) nk_e3m2_to_f32_best(&value.raw_, &result, capabilities);
    else if constexpr (std::is_same_v<scalar_type_, ue8m0_t>) nk_ue8m0_to_f32_best(&value.raw_, &result, capabilities);
    else if constexpr (std::is_same_v<scalar_type_, ue4m3_t>) nk_ue4m3_to_f32_best(&value.raw_, &result, capabilities);
    else static_assert(false, "no scalar kernel widens this dtype");
    return result;
}

template <typename scalar_type_>
scalar_type_ narrow_from_f32_(float value, nk_capability_t capabilities) noexcept {
    scalar_type_ result;
    if constexpr (std::is_same_v<scalar_type_, f16_t>) nk_f32_to_f16_best(&value, &result.raw_, capabilities);
    else if constexpr (std::is_same_v<scalar_type_, bf16_t>) nk_f32_to_bf16_best(&value, &result.raw_, capabilities);
    else if constexpr (std::is_same_v<scalar_type_, e4m3_t>) nk_f32_to_e4m3_best(&value, &result.raw_, capabilities);
    else if constexpr (std::is_same_v<scalar_type_, e5m2_t>) nk_f32_to_e5m2_best(&value, &result.raw_, capabilities);
    else if constexpr (std::is_same_v<scalar_type_, e2m3_t>) nk_f32_to_e2m3_best(&value, &result.raw_, capabilities);
    else if constexpr (std::is_same_v<scalar_type_, e3m2_t>) nk_f32_to_e3m2_best(&value, &result.raw_, capabilities);
    else if constexpr (std::is_same_v<scalar_type_, ue8m0_t>) nk_f32_to_ue8m0_best(&value, &result.raw_, capabilities);
    else if constexpr (std::is_same_v<scalar_type_, ue4m3_t>) nk_f32_to_ue4m3_best(&value, &result.raw_, capabilities);
    else static_assert(false, "no scalar kernel narrows into this dtype");
    return result;
}

/**
 *  @brief Converts one scalar, rounding to nearest even and saturating integers, as bulk casts do.
 *  @param[in] value The scalar to convert.
 *  @return The converted scalar.
 *
 *  The narrow floats and the scale formats convert through their scalar kernels, by way of @c f32
 *  between two of them, and every other pair through @c nk_cast_best.
 *
 *  @tparam from_type_ The source type, with one dimension per value.
 *  @tparam to_type_ The destination type, with one dimension per value.
 */
template <a_numeric_dtype from_type_, a_numeric_dtype to_type_>
to_type_ cast(from_type_ value) noexcept {
    static_assert(dimensions_per_value<from_type_>() == 1 && dimensions_per_value<to_type_>() == 1,
                  "a scalar cast converts one dimension");
    nk_capability_t const capabilities = default_capabilities();
    if constexpr (std::is_same_v<from_type_, to_type_>) return value;
    else if constexpr (has_f32_codec_<from_type_>() && std::is_same_v<to_type_, f32_t>)
        return f32_t {widen_to_f32_(value, capabilities)};
    else if constexpr (std::is_same_v<from_type_, f32_t> && has_f32_codec_<to_type_>())
        return narrow_from_f32_<to_type_>(value.raw_, capabilities);
    else if constexpr (has_f32_codec_<from_type_>())
        return cast<f32_t, to_type_>(f32_t {widen_to_f32_(value, capabilities)});
    else {
        to_type_ result {};
        [[maybe_unused]] nk_status_t const status = nk_cast_best(&value, from_type_::dtype(), &result,
                                                                 to_type_::dtype(), 1, capabilities, nullptr);
        return result;
    }
}

/**
 *  @brief Converts one scalar through @c nk_cast_best, within @p capabilities and on @p stream.
 *  @param[in] value The scalar to convert.
 *  @param[in] capabilities Capabilities to pick from.
 *  @param[in] stream Null on the CPU, or the stream of the device @p capabilities describes.
 *  @return The converted scalar and the status of the cast.
 */
template <a_numeric_dtype from_type_, a_numeric_dtype to_type_>
expected<to_type_> cast(from_type_ value, nk_capability_t capabilities, nk_stream_t stream) noexcept {
    static_assert(dimensions_per_value<from_type_>() == 1 && dimensions_per_value<to_type_>() == 1,
                  "a scalar cast converts one dimension");
    to_type_ result {};
    status_t const status = static_cast<status_t>(
        nk_cast_best(&value, from_type_::dtype(), &result, to_type_::dtype(), 1, capabilities, stream));
    return {result, status};
}

/** The value of one scalar as a @c float, like <tt>nk::cast<scalar_type_, nk::f32_t>(value)</tt>. */
template <a_numeric_dtype scalar_type_>
float to_f32(scalar_type_ value) noexcept {
    return cast<scalar_type_, f32_t>(value).raw_;
}

/** Decodes the 32 elements of one MX block into @p destination, through @c nk_mxfp4_to_f32x32_best
 *  and its twins. */
template <a_numeric_dtype block_type_>
void decode_to(block_type_ const &block, std::span<float, 32> destination) noexcept {
    nk_capability_t const capabilities = default_capabilities();
    if constexpr (std::is_same_v<block_type_, mxfp4_t>)
        nk_mxfp4_to_f32x32_best(&block.raw_, destination.data(), capabilities);
    else if constexpr (std::is_same_v<block_type_, mxfp6e2m3_t>)
        nk_mxfp6e2m3_to_f32x32_best(&block.raw_, destination.data(), capabilities);
    else if constexpr (std::is_same_v<block_type_, mxfp6e3m2_t>)
        nk_mxfp6e3m2_to_f32x32_best(&block.raw_, destination.data(), capabilities);
    else if constexpr (std::is_same_v<block_type_, mxfp8e4m3_t>)
        nk_mxfp8e4m3_to_f32x32_best(&block.raw_, destination.data(), capabilities);
    else if constexpr (std::is_same_v<block_type_, mxfp8e5m2_t>)
        nk_mxfp8e5m2_to_f32x32_best(&block.raw_, destination.data(), capabilities);
    else if constexpr (std::is_same_v<block_type_, mxint8_t>)
        nk_mxint8_to_f32x32_best(&block.raw_, destination.data(), capabilities);
    else static_assert(false, "no MX block codec for this dtype");
}

/** Decodes the 16 elements of one NVFP4 block into @p destination, times @p tensor_scale. */
inline void decode_to(nvfp4_t const &block, float tensor_scale, std::span<float, 16> destination) noexcept {
    nk_nvfp4_to_f32x16_best(&block.raw_, tensor_scale, destination.data(), default_capabilities());
}

/** Encodes 32 values of @p source into one MX block, deriving its scale. */
template <a_numeric_dtype block_type_>
block_type_ encode_from(std::span<float const, 32> source) noexcept {
    nk_capability_t const capabilities = default_capabilities();
    block_type_ block;
    if constexpr (std::is_same_v<block_type_, mxfp4_t>)
        nk_f32x32_to_mxfp4_best(source.data(), &block.raw_, capabilities);
    else if constexpr (std::is_same_v<block_type_, mxfp6e2m3_t>)
        nk_f32x32_to_mxfp6e2m3_best(source.data(), &block.raw_, capabilities);
    else if constexpr (std::is_same_v<block_type_, mxfp6e3m2_t>)
        nk_f32x32_to_mxfp6e3m2_best(source.data(), &block.raw_, capabilities);
    else if constexpr (std::is_same_v<block_type_, mxfp8e4m3_t>)
        nk_f32x32_to_mxfp8e4m3_best(source.data(), &block.raw_, capabilities);
    else if constexpr (std::is_same_v<block_type_, mxfp8e5m2_t>)
        nk_f32x32_to_mxfp8e5m2_best(source.data(), &block.raw_, capabilities);
    else if constexpr (std::is_same_v<block_type_, mxint8_t>)
        nk_f32x32_to_mxint8_best(source.data(), &block.raw_, capabilities);
    else static_assert(false, "no MX block codec for this dtype");
    return block;
}

/** Encodes 16 values of @p source into one NVFP4 block under @p tensor_scale, deriving a scale. */
template <a_numeric_dtype block_type_>
    requires std::is_same_v<block_type_, nvfp4_t>
nvfp4_t encode_from(std::span<float const, 16> source, float tensor_scale) noexcept {
    nvfp4_t block;
    nk_f32x16_to_nvfp4_best(source.data(), tensor_scale, &block.raw_, default_capabilities());
    return block;
}

#pragma endregion Scalar Casts

#pragma region Block Scaled Casts

/**
 *  @brief Encode (quantize) a dense f32 run or tensor into a preallocated block-scaled tensor.
 *  @param[in] from Source, contiguous, with the extents of the destination.
 *  @param[out] to Destination, packed and contiguous.
 *  @param[in] capabilities Capabilities to pick from.
 *  @param[in] stream Null on the CPU, or the stream of the device @p capabilities describes.
 *  @return @c unexpected_dimensions_k when the extents differ,
 *      @c misaligned_k when an operand is strided.
 *
 *  Derives the per-tensor scale (NVFP4) over the whole tensor in one contiguous pass and writes it
 *  back through the destination's scale slot. Allocate the destination with
 *  <tt>scaled_tensor<format_>::uninitialized(...)</tt>, which reports the allocation's own status.
 *  For GPU work keep every plane and scale slot device-accessible until the stream finishes.
 *  Supply a zeroed tensor scale there to derive it, or a nonzero scale to use it unchanged.
 */
template <a_vector_operand<f32_t> from_type_, typename to_type_,
          a_block_scaled_dtype format_ = typename to_type_::format_type>
    requires std::is_same_v<to_type_, scaled_tensor_span<format_>>
status_t cast(from_type_ const &from, to_type_ to, nk_capability_t capabilities = default_capabilities(),
              nk_stream_t stream = nullptr) noexcept {
    auto const [from_view, from_status] = view_of<f32_t>(from);
    if (failed(from_status) || !shapes_match_out_(from_view, to.elements()) || !to.is_packed())
        return status_t::unexpected_dimensions_k;
    if (!from_view.is_contiguous() || !to.elements().is_contiguous() || !to.block_scales().is_contiguous())
        return status_t::misaligned_k;
    typename format_::ref_t destination = to.ref();
    if constexpr (format_::has_tensor_scale())
        if (destination.tensor_scale && !(capabilities & nk_cap_gpus_k)) *destination.tensor_scale = 0.0f;
    return static_cast<status_t>(
        nk_cast_best(from_view.data(), nk_f32_k, &destination, format_::dtype(), to.numel(), capabilities, stream));
}

/**
 *  @brief Decode (dequantize) a block-scaled tensor into a dense f32 run or tensor.
 *  @param[in] from Source, packed.
 *  @param[out] to Destination with the extents of @p from.
 *  @param[in] capabilities Capabilities to pick from.
 *  @param[in] stream Null on the CPU, or the stream of the device @p capabilities describes.
 *  @return @c unexpected_dimensions_k when the extents differ or the planes are not packed.
 *
 *  Contiguous tensors decode in a single kernel call; a strided view, such as a block-aligned
 *  column tile, decodes row by row, since each row is a contiguous run even when the tile is not.
 */
template <a_block_scaled_dtype format_, typename to_type_>
    requires a_mutable_vector_of<to_type_, f32_t>
status_t cast(scaled_tensor_view<format_> from, to_type_ &&to, nk_capability_t capabilities = default_capabilities(),
              nk_stream_t stream = nullptr) noexcept {
    auto const [to_span, to_status] = span_of<f32_t>(to);
    if (failed(to_status) || !shapes_match_out_(from.elements(), to_span) || !from.is_packed())
        return status_t::unexpected_dimensions_k;
    if (from.elements().is_contiguous() && from.block_scales().is_contiguous() && to_span.is_contiguous())
        return static_cast<status_t>(
            nk_cast_best(from.data(), format_::dtype(), to_span.data(), nk_f32_k, from.numel(), capabilities, stream));
    if (from.rank() <= 1) return status_t::misaligned_k;
    for (std::size_t i = 0; i < from.extent(0); ++i)
        if (status_t const status = cast(from.row(i), to_span.slice_leading(i), capabilities, stream); failed(status))
            return status;
    return status_t::success_k;
}

/**
 *  @brief Transcode one block-scaled tensor into another, such as MXFP8 → NVFP4.
 *  @param[in] from Source, packed and contiguous.
 *  @param[out] to Destination, packed and contiguous, with the extents of @p from.
 *  @param[in] capabilities Capabilities to pick from.
 *  @param[in] stream Null on the CPU, or the stream of the device @p capabilities describes.
 *  @return @c unexpected_dimensions_k when the extents differ or a plane is not packed,
 *      @c misaligned_k when an operand is strided.
 *
 *  One contiguous pass, so a per-tensor scale on the destination (NVFP4) is derived over the whole
 *  tensor and written back through its scale slot. As for encoding, every GPU scale slot must stay
 *  device-accessible until the stream finishes.
 */
template <typename from_type_, typename to_type_, a_block_scaled_dtype from_format_ = typename from_type_::value_type,
          a_block_scaled_dtype to_format_ = typename to_type_::format_type>
    requires std::is_same_v<from_type_, scaled_tensor_view<from_format_>> &&
             std::is_same_v<to_type_, scaled_tensor_span<to_format_>>
status_t cast(from_type_ from, to_type_ to, nk_capability_t capabilities = default_capabilities(),
              nk_stream_t stream = nullptr) noexcept {
    if (!shapes_match_out_(from.elements(), to.elements()) || !from.is_packed() || !to.is_packed())
        return status_t::unexpected_dimensions_k;
    if (!from.elements().is_contiguous() || !from.block_scales().is_contiguous() || !to.elements().is_contiguous() ||
        !to.block_scales().is_contiguous())
        return status_t::misaligned_k;
    typename to_format_::ref_t destination = to.ref();
    if constexpr (to_format_::has_tensor_scale())
        if (destination.tensor_scale && !(capabilities & nk_cap_gpus_k)) *destination.tensor_scale = 0.0f;
    return static_cast<status_t>(nk_cast_best(from.data(), from_format_::dtype(), &destination, to_format_::dtype(),
                                              to.numel(), capabilities, stream));
}

#pragma endregion Block Scaled Casts

} // namespace ashvardanian::numkong

#endif // NUMKONG_CAST_HPP
