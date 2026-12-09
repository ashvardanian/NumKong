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

#include <type_traits> // `std::is_same_v`, `std::remove_cvref_t`

#include "numkong/cast.h"

#include "numkong/devices.hpp" // `default_capabilities`
#include "numkong/tensor.hpp"
#include "numkong/types.hpp"
#include "numkong/vector.hpp"

namespace ashvardanian::numkong {

/**
 *  @brief Elementwise type-cast from one numeric type to another.
 *  @param[in] from Input array of @p n elements.
 *  @param[in] n Counts dimensions, a multiple of the values per byte.
 *  @param[out] to Output array of @p n elements.
 *  @param[in] capabilities Capabilities to pick from.
 *  @param[in] stream Null on the CPU, or the stream of the device @p capabilities describes.
 *
 *  @tparam from_type_ Source element type.
 *  @tparam to_type_ Destination element type.
 */
template <a_numeric_dtype from_type_, a_numeric_dtype to_type_>
status_t cast(from_type_ const *from, std::size_t n, to_type_ *to,
              nk_capability_t capabilities = default_capabilities(), nk_stream_t stream = nullptr) noexcept {
    return static_cast<status_t>(
        nk_cast_best(from, from_type_::dtype(), to, to_type_::dtype(), n, capabilities, stream));
}

/** Elementwise type-cast of two runs with equal dimensions.
 *  Byte-addressable CPU views can be strided; packed values and GPU runs must be contiguous. */
template <a_numeric_dtype from_type_, a_numeric_dtype to_type_, a_vector_of<from_type_> from_vector_type_,
          a_mutable_vector_of<to_type_> to_vector_type_>
status_t cast(from_vector_type_ const &from, to_vector_type_ &&to,
              nk_capability_t capabilities = default_capabilities(), nk_stream_t stream = nullptr) noexcept {
    if constexpr (std::is_same_v<from_vector_type_, vector_view<from_type_>> &&
                  std::is_same_v<std::remove_cvref_t<to_vector_type_>, vector_span<to_type_>>) {
        if (!from.is_contiguous() || !to.is_contiguous()) {
            if (from.size() != to.size() || stream || (capabilities & nk_cap_gpus_k))
                return status_t::unexpected_dimensions_k;
            return static_cast<status_t>(nk_cast_strided_(from.byte_data(), from_type_::dtype(), from.stride_bytes(),
                                                          to.byte_data(), to_type_::dtype(), to.stride_bytes(),
                                                          from.size(), capabilities));
        }
    }
    auto from_values = contiguous_values_<from_type_ const>(from);
    auto to_values = contiguous_values_<to_type_>(to);
    std::size_t const dimensions = from_values.value.size() * dimensions_per_value<from_type_>();
    if (!from_values || !to_values || dimensions != to_values.value.size() * dimensions_per_value<to_type_>())
        return status_t::unexpected_dimensions_k;
    return cast<from_type_, to_type_>(from_values.value.data(), dimensions, to_values.value.data(), capabilities,
                                      stream);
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
 *  @tparam from_type_ Source type, with one dimension per value.
 *  @tparam to_type_ Destination type, with one dimension per value.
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
    to_type_ result {};
    status_t const status = cast<from_type_, to_type_>(&value, 1, &result, capabilities, stream);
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
void decode_to(block_type_ const &block, float *destination) noexcept {
    nk_capability_t const capabilities = default_capabilities();
    if constexpr (std::is_same_v<block_type_, mxfp4_t>) nk_mxfp4_to_f32x32_best(&block.raw_, destination, capabilities);
    else if constexpr (std::is_same_v<block_type_, mxfp6e2m3_t>)
        nk_mxfp6e2m3_to_f32x32_best(&block.raw_, destination, capabilities);
    else if constexpr (std::is_same_v<block_type_, mxfp6e3m2_t>)
        nk_mxfp6e3m2_to_f32x32_best(&block.raw_, destination, capabilities);
    else if constexpr (std::is_same_v<block_type_, mxfp8e4m3_t>)
        nk_mxfp8e4m3_to_f32x32_best(&block.raw_, destination, capabilities);
    else if constexpr (std::is_same_v<block_type_, mxfp8e5m2_t>)
        nk_mxfp8e5m2_to_f32x32_best(&block.raw_, destination, capabilities);
    else if constexpr (std::is_same_v<block_type_, mxint8_t>)
        nk_mxint8_to_f32x32_best(&block.raw_, destination, capabilities);
    else static_assert(false, "no MX block codec for this dtype");
}

/** Decodes the 16 elements of one NVFP4 block into @p destination, times @p tensor_scale. */
inline void decode_to(nvfp4_t const &block, float *destination, float tensor_scale) noexcept {
    nk_nvfp4_to_f32x16_best(&block.raw_, tensor_scale, destination, default_capabilities());
}

/** Encodes 32 values of @p source into one MX block, deriving its scale. */
template <a_numeric_dtype block_type_>
block_type_ encode_from(float const *source) noexcept {
    nk_capability_t const capabilities = default_capabilities();
    block_type_ block;
    if constexpr (std::is_same_v<block_type_, mxfp4_t>) nk_f32x32_to_mxfp4_best(source, &block.raw_, capabilities);
    else if constexpr (std::is_same_v<block_type_, mxfp6e2m3_t>)
        nk_f32x32_to_mxfp6e2m3_best(source, &block.raw_, capabilities);
    else if constexpr (std::is_same_v<block_type_, mxfp6e3m2_t>)
        nk_f32x32_to_mxfp6e3m2_best(source, &block.raw_, capabilities);
    else if constexpr (std::is_same_v<block_type_, mxfp8e4m3_t>)
        nk_f32x32_to_mxfp8e4m3_best(source, &block.raw_, capabilities);
    else if constexpr (std::is_same_v<block_type_, mxfp8e5m2_t>)
        nk_f32x32_to_mxfp8e5m2_best(source, &block.raw_, capabilities);
    else if constexpr (std::is_same_v<block_type_, mxint8_t>)
        nk_f32x32_to_mxint8_best(source, &block.raw_, capabilities);
    else static_assert(false, "no MX block codec for this dtype");
    return block;
}

/** Encodes 16 values of @p source into one NVFP4 block under @p tensor_scale, deriving a scale. */
template <a_numeric_dtype block_type_>
    requires std::is_same_v<block_type_, nvfp4_t>
nvfp4_t encode_from(float const *source, float tensor_scale) noexcept {
    nvfp4_t block;
    nk_f32x16_to_nvfp4_best(source, tensor_scale, &block.raw_, default_capabilities());
    return block;
}

#pragma endregion Scalar Casts

#pragma region Block Scaled Casts

/**
 *  @brief One side of a block-scaled cast, already marshalled to C-ABI terms.
 *
 *  @c elements and @c scales are the byte buffers, with @c scales NULL for a plain f32 side.
 *  @c tensor_scale is a value carrier: seed it from the source on decode or transcode, or leave it
 *  zero on a destination so the kernel derives it and writes it back. Both buffers stay <tt>void *</tt>
 *  even for a source — the kernel only reads a source side, so the builders' const_cast is safe.
 */
struct block_scaled_operand_ {
    void *elements = nullptr;
    void *scales = nullptr;
    nk_f32_t tensor_scale = 0.0f;
    bool has_tensor_scale = false;
    nk_dtype_t dtype = nk_f32_k;
};

/** A plain contiguous f32 side. */
inline block_scaled_operand_ plain_f32_operand_(void const *bytes) noexcept {
    block_scaled_operand_ operand;
    operand.elements = const_cast<void *>(bytes);
    return operand;
}

/** A block-scaled side; @p tensor_scale seeds the value on a source, or is 0 to derive it on a
 *  destination. */
template <typename format_>
block_scaled_operand_ scaled_operand_(void const *elements, void const *scales, float tensor_scale) noexcept {
    block_scaled_operand_ operand;
    operand.elements = const_cast<void *>(elements);
    operand.scales = const_cast<void *>(scales);
    operand.tensor_scale = tensor_scale;
    operand.has_tensor_scale = format_::has_tensor_scale();
    operand.dtype = format_::dtype();
    return operand;
}

/** Every block-scaled reference starts as the NVFP4 one does; MX formats never read the scale. */
struct block_scaled_reference_ {
    void *elements;
    void *scales;
    nk_f32_t *tensor_scale;
};

/** The one place the cast kernel is invoked on block-scaled operands. */
inline status_t block_scaled_cast_(block_scaled_operand_ &source, block_scaled_operand_ &destination, std::size_t count,
                                   nk_capability_t capabilities, nk_stream_t stream) noexcept {
    block_scaled_reference_ source_reference = {source.elements, source.scales,
                                                source.has_tensor_scale ? &source.tensor_scale : nullptr};
    block_scaled_reference_ destination_reference = {
        destination.elements, destination.scales, destination.has_tensor_scale ? &destination.tensor_scale : nullptr};
    void const *from = source.scales ? static_cast<void const *>(&source_reference) : source.elements;
    void *to = destination.scales ? static_cast<void *>(&destination_reference) : destination.elements;
    return static_cast<status_t>(nk_cast_best(from, source.dtype, to, destination.dtype, count, capabilities, stream));
}

/** Writes a destination span's per-tensor scale slot from the derived value, NVFP4 only. */
template <typename format_>
void store_derived_tensor_scale_(scaled_tensor_span<format_> const &destination,
                                 block_scaled_operand_ const &operand) noexcept {
    if constexpr (format_::has_tensor_scale())
        if (destination.tensor_scale_slot()) *destination.tensor_scale_slot() = operand.tensor_scale;
}

/**
 *  @brief Encode (quantize) a dense f32 tensor into a preallocated block-scaled tensor.
 *
 *  Derives the per-tensor scale (NVFP4) over the whole tensor in one contiguous pass and writes it
 *  back through the destination's scale slot. The source must be contiguous (the scale is a
 *  whole-tensor reduction). Allocate the destination with
 *  <tt>scaled_tensor<format_>::uninitialized(...)</tt>, which reports the allocation's own status.
 */
template <typename format_, std::size_t max_rank_>
status_t cast(tensor_view<f32_t, max_rank_> from, scaled_tensor_span<format_, max_rank_> to,
              nk_capability_t capabilities = default_capabilities(), nk_stream_t stream = nullptr) noexcept {
    auto source = plain_f32_operand_(from.byte_data());
    auto destination = scaled_operand_<format_>(to.elements().byte_data(), to.block_scales().byte_data(),
                                                /*derive*/ 0.0f);
    status_t const status = block_scaled_cast_(source, destination, from.numel(), capabilities, stream);
    if (succeeded(status)) store_derived_tensor_scale_(to, destination);
    return status;
}

/** Encode, or quantize, a dense f32 vector into a preallocated single-row block-scaled tensor. */
template <typename format_>
status_t cast(vector_view<f32_t> from, scaled_tensor_span<format_> to,
              nk_capability_t capabilities = default_capabilities(), nk_stream_t stream = nullptr) noexcept {
    auto source = plain_f32_operand_(from.byte_data());
    auto destination = scaled_operand_<format_>(to.elements().byte_data(), to.block_scales().byte_data(),
                                                /*derive*/ 0.0f);
    status_t const status = block_scaled_cast_(source, destination, from.size(), capabilities, stream);
    if (succeeded(status)) store_derived_tensor_scale_(to, destination);
    return status;
}

/** Decode, or dequantize, one block-scaled row into a dense f32 vector. */
template <typename format_, std::size_t max_rank_>
status_t cast(scaled_tensor_view<format_, max_rank_> from, vector_span<f32_t> to,
              nk_capability_t capabilities = default_capabilities(), nk_stream_t stream = nullptr) noexcept {
    float tensor_scale = 0.0f;
    if constexpr (format_::has_tensor_scale()) tensor_scale = from.tensor_scale().raw_;
    auto source = scaled_operand_<format_>(from.elements().byte_data(), from.block_scales().byte_data(), tensor_scale);
    auto destination = plain_f32_operand_(to.data());
    std::size_t count = from.numel() < to.size() ? from.numel() : to.size();
    return block_scaled_cast_(source, destination, count, capabilities, stream);
}

/**
 *  @brief Decode (dequantize) a block-scaled tensor into a dense f32 tensor.
 *
 *  Contiguous tensors decode in a single kernel call; a strided view (e.g. a block-aligned column
 *  tile) decodes row by row, since each row is a contiguous run even when the tile is not.
 */
template <typename format_, std::size_t max_rank_>
status_t cast(scaled_tensor_view<format_, max_rank_> from, tensor_span<f32_t, max_rank_> to,
              nk_capability_t capabilities = default_capabilities(), nk_stream_t stream = nullptr) noexcept {
    bool const contiguous = from.elements().is_contiguous() && from.block_scales().is_contiguous() &&
                            to.is_contiguous();
    if (from.rank() <= 1 || contiguous) {
        float tensor_scale = 0.0f;
        if constexpr (format_::has_tensor_scale()) tensor_scale = from.tensor_scale().raw_;
        auto source = scaled_operand_<format_>(from.elements().byte_data(), from.block_scales().byte_data(),
                                               tensor_scale);
        auto destination = plain_f32_operand_(to.byte_data());
        std::size_t count = from.numel() < to.numel() ? from.numel() : to.numel();
        return block_scaled_cast_(source, destination, count, capabilities, stream);
    }
    std::size_t rows = from.extent(0) < to.extent(0) ? from.extent(0) : to.extent(0);
    for (std::size_t i = 0; i < rows; ++i)
        if (status_t const status = cast<format_, max_rank_>(from.row(i), to.slice_leading(i), capabilities, stream);
            failed(status))
            return status;
    return status_t::success_k;
}

/**
 *  @brief Transcode one block-scaled tensor into another (e.g. MXFP8 → NVFP4).
 *
 *  One contiguous pass, so a per-tensor scale on the destination (NVFP4) is derived over the whole
 *  tensor and written back through its scale slot. Both operands must be contiguous.
 */
template <typename from_format_, typename to_format_, std::size_t max_rank_>
status_t cast(scaled_tensor_view<from_format_, max_rank_> from, scaled_tensor_span<to_format_, max_rank_> to,
              nk_capability_t capabilities = default_capabilities(), nk_stream_t stream = nullptr) noexcept {
    float from_tensor_scale = 0.0f;
    if constexpr (from_format_::has_tensor_scale()) from_tensor_scale = from.tensor_scale().raw_;
    auto source = scaled_operand_<from_format_>(from.elements().byte_data(), from.block_scales().byte_data(),
                                                from_tensor_scale);
    auto destination = scaled_operand_<to_format_>(to.elements().byte_data(), to.block_scales().byte_data(),
                                                   /*derive*/ 0.0f);
    status_t const status = block_scaled_cast_(source, destination, from.numel(), capabilities, stream);
    if (succeeded(status)) store_derived_tensor_scale_(to, destination);
    return status;
}

#pragma endregion Block Scaled Casts

} // namespace ashvardanian::numkong

#endif // NUMKONG_CAST_HPP
