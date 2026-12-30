/**
 *  @file include/numkong/each/metal.metal
 *  @author Ash Vardanian
 *  @date October 5, 2026
 *  @brief Element-wise scales, sums, blends, FMAs, SwiGLU, grouped RMSNorm and its downcasting form
 *      on the SIMT cores of every Apple GPU.
 *
 *  @sa include/numkong/each/metal.h, which embeds and launches this source
 *  @sa include/numkong/each/simt.cuh, the CUDA and ROCm sibling
 *
 *  Scales, sums, blends and FMAs run a grid of 16-byte chunks, one per thread, in F32 steps that
 *  keep subnormals and round once to the stored type, while integer sums saturate exactly. The
 *  scales, blends and FMAs of 32-bit and wider integers stay out, as they compute in F64. SwiGLU
 *  runs a grid of 16-byte chunks by rows, each thread one chunk of one row. RMSNorm gives each
 *  normalized vector one threadgroup, in a grid of groups by rows, whose threads take 16-byte
 *  chunks of the output a threadgroup apart, reading the input twice rather than keeping it.
 *  Squares sum in plain F32, merged down each SIMD-group through shuffles and then across
 *  SIMD-groups. Only the RMSNorm of F32 stays out, as it reduces in F64, which no Apple GPU has,
 *  while the downcasts from F32 reduce in F32. The host picks the kernel for a missing @c up or
 *  @c gamma, so no thread branches on either.
 *
 *  Every kernel binds only its launch record, at buffer slot 0, and reads its operands through the
 *  GPU addresses that open it, so a caller holding its own heaps may fill the record directly.
 */

/** The launch record of SwiGLU, laid out as the C launcher's record of the same name. It opens
 *  with the GPU addresses of the operands, and @c up is 0 when absent, as only the ungated kernels
 *  take it, which run plain SiLU. */
struct nk_each_swiglu_arguments_metal_t {
    ulong gate, up, y;
    ulong gate_stride, up_stride, y_stride;
    uint columns;
    float gate_scale, output_scale;
};

/** The launch record of RMSNorm, laid out as the C launcher's record of the same name. It opens
 *  with the GPU addresses of the operands, and @c gamma is 0 when absent, as only the unscaled
 *  kernels take it, which run plain RMS. A block-scaled @c y also names its block scales, their row
 *  stride in bytes, and its tensor scale, 0 when absent. */
struct nk_each_rmsnorm_arguments_metal_t {
    ulong x, gamma, y;
    ulong x_stride, y_stride;
    uint columns;
    float epsilon;
    ulong y_scales, y_scales_stride, y_tensor_scale;
};

/** The element and scale types and the values of a block of a block-scaled RMSCast output, as
 *  @c nk_block_scaled_format_t of the C side names them. */
struct nk_each_block_format_metal_t {
    uint element, scale, block;
};

constant nk_each_block_format_metal_t nk_each_format_nvfp4_metal_k = {nk_e2m1_k, nk_ue4m3_k, 16};
constant nk_each_block_format_metal_t nk_each_format_mxfp4_metal_k = {nk_e2m1_k, nk_ue8m0_k, 32};
constant nk_each_block_format_metal_t nk_each_format_mxfp6e2m3_metal_k = {nk_e2m3_k, nk_ue8m0_k, 32};
constant nk_each_block_format_metal_t nk_each_format_mxfp6e3m2_metal_k = {nk_e3m2_k, nk_ue8m0_k, 32};
constant nk_each_block_format_metal_t nk_each_format_mxfp8e4m3_metal_k = {nk_e4m3_k, nk_ue8m0_k, 32};
constant nk_each_block_format_metal_t nk_each_format_mxfp8e5m2_metal_k = {nk_e5m2_k, nk_ue8m0_k, 32};
constant nk_each_block_format_metal_t nk_each_format_mxint8_metal_k = {nk_i8_k, nk_ue8m0_k, 32};

/** The launch record of an element-wise sum, scale, blend or FMA, laid out as the C launcher's
 *  record of the same name, with 0 for the address of an operand the verb doesn't take. */
struct nk_each_elementwise_arguments_metal_t {
    ulong a, b, c, alpha, beta, result;
    ulong count;
};

static_assert(sizeof(nk_each_swiglu_arguments_metal_t) == 64, "mirrors the C record in each/metal.h");
static_assert(sizeof(nk_each_rmsnorm_arguments_metal_t) == 72, "mirrors the C record in each/metal.h");
static_assert(sizeof(nk_each_elementwise_arguments_metal_t) == 56, "mirrors the C record in each/metal.h");

/** 2 to the power of @p reduced + @p reduced_low, for |reduced| ≤ ½, as a head and a low tail
 *  within about 2⁻⁴⁴, as @c nk_f32_exp2_compensated_serial_ . */
inline float nk_exp2_compensated_metal_(float reduced, float reduced_low, thread float &low) {
#pragma clang fp contract(off) reassociate(off)
    // (ln 2)ᵏ / k! as heads and tails; past k = 6 the tails fall under 2⁻⁴⁴
    float const heads[12] = {0x1p0f,        0x1.62e43p-1f,  0x1.ebfbep-3f,  0x1.c6b08ep-5f,
                                0x1.3b2ab6p-7f, 0x1.5d87fep-10f, 0x1.430912p-13f, 0x1.ffcbfcp-17f,
                                0x1.62c022p-20f, 0x1.b5253ep-24f, 0x1.e4cf52p-28f, 0x1.e8cac8p-32f};
    float const tails[7] = {0, -0x1.05c61p-29f, -0x1.f4e9c6p-33f, -0x1.1f6be8p-30f,
                               0x1.f749cep-32f, 0x1.e299ccp-36f, 0x1.f0d8fp-38f};
    float sum = heads[11], sum_low = 0;
    for (int degree = 10; degree >= 0; --degree) {
        float const product = sum * reduced;
        float const product_low = fma(sum, reduced, -product) + (sum * reduced_low + sum_low * reduced);
        float const next = heads[degree] + product;
        float const recovered = next - heads[degree];
        sum_low = ((heads[degree] - (next - recovered)) + (product - recovered)) +
                  ((degree < 7 ? tails[degree] : 0) + product_low);
        sum = next;
    }
    float const head = sum + sum_low;
    low = sum_low - (head - sum);
    return head;
}

/** The rest of @c nk_swiglu_scaled_metal_ , past its plain formula's limits: the gate, both scales,
 *  @p up and eᶻ's split keep their own exponents until one reconstruction, results past F32 are ±∞
 *  and those inside it finite, and −∞ gates give −0 times the rest. Out of line, so a caller
 *  unrolling the element keeps one copy. */
__attribute__((noinline)) float nk_swiglu_scaled_wide_metal_(float gate, float gate_scale, float up,
                                                             float output_scale) {
#pragma clang fp contract(off) reassociate(off)
    float const log2e_low = 1.925963033500011e-8f; // log₂e − M_LOG2E_F
    int gate_exponent, scale_exponent, up_exponent, output_exponent;
    float const gate_mantissa = nk_dots_float_mantissa_metal_(gate, gate_exponent),
                scale_mantissa = nk_dots_float_mantissa_metal_(gate_scale, scale_exponent),
                up_mantissa = nk_dots_float_mantissa_metal_(up, up_exponent),
                output_mantissa = nk_dots_float_mantissa_metal_(output_scale, output_exponent);
    // z rebuilt from its split, as a GPU flushing subnormal operands may have zeroed the product;
    // low parts matter only while eᶻ does
    float const gated = gate_mantissa * scale_mantissa;
    float const carried = nk_f32_scale_metal_(gated, gate_exponent + scale_exponent);
    if (as_type<uint>(carried) == 0xFF800000u)
        return isfinite(up) && isfinite(output_scale)
                   ? as_type<float>((as_type<uint>(up) ^ as_type<uint>(output_scale) ^ 0x80000000u) & 0x80000000u)
                   : as_type<float>(0x7FC00000u);
    bool const moderate = fabs(carried) < 0x1p64f;
    float const scaled_low = moderate ? nk_f32_scale_metal_(fma(gate_mantissa, scale_mantissa, -gated),
                                                            gate_exponent + scale_exponent)
                                      : 0.0f;
    bool const negative = gated < 0;
    float const falling = negative ? carried : -carried, falling_low = negative ? scaled_low : -scaled_low;
    float const power = falling * M_LOG2E_F;
    // Below 2⁻¹⁰²⁴ eˣ has left F32, and a correction to a clamped split could flip its sign
    float const power_low = moderate && power > -1024.0f
                                ? fma(falling_low, M_LOG2E_F, fma(falling, log2e_low, fma(falling, M_LOG2E_F, -power)))
                                : 0.0f;
    int decay_exponent;
    float decay = nk_exp2_split_metal_(power, decay_exponent);
    decay = fma(decay, power_low * M_LN2_F, decay);
    float const tail = nk_f32_scale_metal_(decay, decay_exponent);
    float const denominator = 1.0f + tail;
    float numerator = gated * up_mantissa * output_mantissa;
    int exponent = gate_exponent + scale_exponent + up_exponent + output_exponent;
    if (negative) numerator *= decay, exponent += decay_exponent;
    float const quotient = precise::divide(numerator, denominator);
    int quotient_exponent;
    float quotient_mantissa = nk_dots_float_mantissa_metal_(quotient, quotient_exponent);
    int total = exponent + quotient_exponent;
    // A rounded quotient can straddle FLT_MAX or the first subnormal's rounding midpoint
    bool const upper = total == 127 || total == 128, lower = total == -151 || total == -150;
    if (!(upper || lower) || quotient == 0 || (as_type<uint>(quotient) & 0x7F800000u) == 0x7F800000u)
        return nk_f32_scale_metal_(quotient, exponent);
    // eᶻ, the numerator and the quotient carry their errors into the classification; below
    // 2⁻¹⁰²⁴, ±∞ included, eᶻ is too small to move a result at either edge
    float decay_low = 0;
    float const decay_head = power > -1024.0f
                                 ? nk_exp2_compensated_metal_(power - float(decay_exponent), power_low, decay_low)
                                 : decay;
    float const tail_head = nk_f32_scale_metal_(decay_head, decay_exponent),
                tail_low = nk_f32_scale_metal_(decay_low, decay_exponent);
    float const compensated_denominator = 1.0f + tail_head;
    float const denominator_low = ((1.0f - compensated_denominator) + tail_head) + tail_low;
    float product = gated, product_low = fma(gate_mantissa, scale_mantissa, -gated);
    float const factors[3] = {up_mantissa, output_mantissa, negative ? decay_head : 1.0f};
    float const factor_lows[3] = {0, 0, negative ? decay_low : 0};
    for (int index = 0; index != 3; ++index) {
        float const next = product * factors[index];
        product_low = fma(product, factors[index], -next) +
                      (product_low * factors[index] + product * factor_lows[index]);
        product = next;
    }
    float const head = precise::divide(product, compensated_denominator);
    float const residual = fma(-head, compensated_denominator, product) + product_low - head * denominator_low;
    int head_exponent;
    quotient_mantissa = nk_dots_float_mantissa_metal_(head, head_exponent);
    float quotient_low = precise::divide(residual, compensated_denominator) *
                         as_type<float>(uint(127 - head_exponent) << 23);
    total = exponent + head_exponent;
    if (total == 128) total = 127, quotient_mantissa *= 2, quotient_low *= 2;
    if (total > 127) return quotient_mantissa * INFINITY;
    float const magnitude = fabs(quotient_mantissa);
    float const magnitude_low = quotient_mantissa < 0 ? -quotient_low : quotient_low;
    // Half of 2⁻¹⁴⁹ sits at 2 × 2⁻¹⁵¹ and 1 × 2⁻¹⁵⁰, and its ties go to the even zero
    if (total == -151 || total == -150)
        return as_type<float>((as_type<uint>(quotient_mantissa) & 0x80000000u) |
                              uint((magnitude - (total == -151 ? 2.0f : 1.0f)) + magnitude_low > 0));
    if (total < 127) return nk_f32_scale_metal_(quotient_mantissa + quotient_low, total);
    // The numerator meets the overflow midpoint times the denominator in its own scale, as
    // @c nk_f32_swiglu_scaled_serial_ does
    float const midpoint = nk_f32_scale_metal_(1.0f, 128 - exponent),
                midpoint_low = nk_f32_scale_metal_(1.0f, 103 - exponent);
    float const product_magnitude = fabs(product), product_magnitude_low = product < 0 ? -product_low : product_low;
    float const excess = (fma(-midpoint, compensated_denominator, product_magnitude) +
                          midpoint_low * compensated_denominator) +
                         product_magnitude_low;
    float const bound = midpoint * denominator_low - midpoint_low * denominator_low;
    if (excess > bound || (excess == bound && (bound != 0 || negative))) return quotient_mantissa * INFINITY;
    float const rounded = nk_f32_scale_metal_(quotient_mantissa + quotient_low, 127);
    return isfinite(rounded) ? rounded : as_type<float>((as_type<uint>(quotient_mantissa) & 0x80000000u) | 0x7F7FFFFFu);
}

/** SwiGLU's element, the SiLU of @p gate × @p gate_scale, times @p up × @p output_scale, as
 *  @c nk_f32_swiglu_scaled_serial_ : factors well inside F32 take the plain formula, inline, and
 *  the rest @c nk_swiglu_scaled_wide_metal_ . */
inline float nk_swiglu_scaled_metal_(float gate, float gate_scale, float up, float output_scale) {
#pragma clang fp contract(off) reassociate(off)
    float const scaled = gate * gate_scale;
    // Within these limits eᶻ, its argument and every product stay normal and within the error
    // bound; zeros go by their bits, since a GPU flushing subnormal operands calls those zero too
    float const scaled_magnitude = fabs(scaled), up_magnitude = fabs(up), output_magnitude = fabs(output_scale);
    if (scaled_magnitude <= 4.0f && (scaled_magnitude >= 0x1p-40f || (as_type<uint>(gate) << 1) == 0) &&
        ((up_magnitude >= 0x1p-40f && up_magnitude <= 0x1p40f) || (as_type<uint>(up) << 1) == 0) &&
        ((output_magnitude >= 0x1p-40f && output_magnitude <= 0x1p40f) || (as_type<uint>(output_scale) << 1) == 0))
        return precise::divide(scaled, 1.0f + precise::exp(-scaled)) * up * output_scale;
    return nk_swiglu_scaled_wide_metal_(gate, gate_scale, up, output_scale);
}

/** The columns of chunk @p chunk, @p chunk_values wide, of a row of @p columns, or none past it. */
inline uint2 nk_each_chunk_columns_metal_(uint columns, uint chunk, uint chunk_values) {
    if (chunk >= nk::divide_round_up(columns, chunk_values)) return uint2(0);
    uint const first = chunk * chunk_values;
    return uint2(first, first + min(columns - first, chunk_values));
}

/** @p value times 2^shift, @p inverse_rms and @p gain, keeping the subnormal operands and products
 *  that Metal's F32 arithmetic flushes to zero. */
inline float nk_each_rms_product_metal_(float value, int shift, float inverse_rms, float gain) {
#pragma METAL fp math_mode(safe)
    if (!shift && (as_type<uint>(value) & 0x7f800000u) && (as_type<uint>(gain) & 0x7f800000u)) {
        float const product = value * inverse_rms * gain;
        if (as_type<uint>(product) & 0x7f800000u) return product;
    }
    int value_exponent, gain_exponent;
    float const x = nk_dots_float_mantissa_metal_(value, value_exponent);
    float const g = nk_dots_float_mantissa_metal_(gain, gain_exponent);
    return nk_f32_scale_metal_(x * inverse_rms * g, shift + value_exponent + gain_exponent);
}

/** The inverse RMS of x · 2^shift. Each SIMD group contributes a partial sum, then the first
 *  group merges them. An extreme sum retries at one common power of two across all threads. */
template <typename input_type_>
inline float nk_each_inverse_rms_metal_(device uchar const *x, uint columns, uint chunk_values, float epsilon,
                                        uint lane, uint threads, threadgroup float *partials, thread int &shift) {
#pragma METAL fp math_mode(safe)
    uint const chunks = nk::divide_round_up(columns, chunk_values);
    uint const simd_lane = lane % 32, simd_group = lane / 32, simd_groups = threads / 32;
    shift = 0;
    for (;;) {
        float sum = 0;
        for (uint chunk = lane; chunk < chunks; chunk += threads) {
            uint2 const span = nk_each_chunk_columns_metal_(columns, chunk, chunk_values);
            for (uint column = span.x; column != span.y; ++column) {
                float const x_value = input_type_::load(x, column);
                float const value = shift ? nk_each_rms_product_metal_(x_value, shift, 1, 1) : x_value;
                sum += value * value;
            }
        }
        for (uint offset = 16; offset; offset >>= 1) sum += simd_shuffle_down(sum, offset);
        if (!simd_lane) partials[simd_group] = sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!simd_group) {
            sum = simd_lane < simd_groups ? partials[simd_lane] : 0;
            for (uint offset = 4; offset; offset >>= 1) sum += simd_shuffle_down(sum, offset);
            if (!simd_lane) partials[0] = sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sum = partials[0];
        if (!shift && (sum >= 0x1p126f || (sum < 0x1p-96f && epsilon < 0x1p-96f))) {
            shift = sum >= 0x1p126f ? -96 : 96;
            epsilon = nk_each_rms_product_metal_(epsilon, 2 * shift, 1, 1);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            continue;
        }
        return precise::divide(1.0f, precise::sqrt(precise::divide(sum, float(columns)) + epsilon));
    }
}

/** The first value of vector @p vector, its group and its row, in the RMSNorm operand at GPU
 *  address @p address, of @p columns values of @p value_bytes each per group. */
inline ulong nk_each_rmsnorm_vector_metal_(ulong address, ulong stride, uint2 vector, uint columns, uint value_bytes) {
    return address + vector.y * stride + ulong(vector.x) * columns * value_bytes;
}

/** a + b rounded once with subnormals, which Apple GPUs flush from every F32 operand. */
inline float nk_each_add_metal_(float a, float b) {
#pragma clang fp contract(off) reassociate(off)
    uint const a_bits = as_type<uint>(a), b_bits = as_type<uint>(b);
    bool const tiny = (a_bits & 0x7f800000) < 0x0d000000 && (b_bits & 0x7f800000) < 0x0d000000;
    if (!tiny || ((a_bits | b_bits) & 0x7fffffff) == 0) return a + b;
    int a_exponent, b_exponent;
    float const a_mantissa = nk_dots_float_mantissa_metal_(a, a_exponent);
    float const b_mantissa = nk_dots_float_mantissa_metal_(b, b_exponent);
    nk_dot_wide_sum_t state = {float2(0), 0};
    nk_dots_wide_add_metal_(&state, a_mantissa, a_exponent);
    nk_dots_wide_add_metal_(&state, b_mantissa, b_exponent);
    return as_type<float>(nk_dots_wide_bits_metal_(state.sum, state.exponent));
}

/** a · b rounded once with subnormals, which Apple GPUs flush from F32 operands and products. */
inline float nk_each_multiply_metal_(float a, float b) {
#pragma clang fp contract(off) reassociate(off)
    float const product = a * b;
    uint const exponent = as_type<uint>(product) & 0x7F800000u;
    if (exponent != 0 && exponent != 0x7F800000u) return product;
    return as_type<float>(nk_f32_multiply_metal_(as_type<uint>(a), as_type<uint>(b)));
}

/** The complex product of @p a and @p b, each part rounded as the serial one. */
inline float2 nk_each_multiply_metal_(float2 a, float2 b) {
    return float2(nk_each_add_metal_(nk_each_multiply_metal_(a.x, b.x), -nk_each_multiply_metal_(a.y, b.y)),
                  nk_each_add_metal_(nk_each_multiply_metal_(a.x, b.y), nk_each_multiply_metal_(a.y, b.x)));
}

inline float2 nk_each_add_metal_(float2 a, float2 b) {
    return float2(nk_each_add_metal_(a.x, b.x), nk_each_add_metal_(a.y, b.y));
}

/*  The element-wise verbs, each naming how many @c inputs it reads and computing one value from
 *  them, real as @c float or complex as @c float2 , in the serial kernels' order. */
struct nk_each_add_metal_t {
    static constant constexpr uint inputs = 2;
    template <typename number_type_>
    static number_type_ apply(number_type_ a, number_type_ b, number_type_, number_type_, number_type_) {
        return nk_each_add_metal_(a, b);
    }
};

struct nk_each_scale_metal_t {
    static constant constexpr uint inputs = 1;
    template <typename number_type_>
    static number_type_ apply(number_type_ a, number_type_, number_type_, number_type_ alpha, number_type_ beta) {
        return nk_each_add_metal_(nk_each_multiply_metal_(alpha, a), beta);
    }
};

struct nk_each_blend_metal_t {
    static constant constexpr uint inputs = 2;
    template <typename number_type_>
    static number_type_ apply(number_type_ a, number_type_ b, number_type_, number_type_ alpha, number_type_ beta) {
        return nk_each_add_metal_(nk_each_multiply_metal_(alpha, a), nk_each_multiply_metal_(beta, b));
    }
};

struct nk_each_fma_metal_t {
    static constant constexpr uint inputs = 3;
    template <typename number_type_>
    static number_type_ apply(number_type_ a, number_type_ b, number_type_ c, number_type_ alpha, number_type_ beta) {
        return nk_each_add_metal_(nk_each_multiply_metal_(alpha, nk_each_multiply_metal_(a, b)),
                                  nk_each_multiply_metal_(beta, c));
    }
};

/** Runs @p verb_type_ over values of @p value_type_ , with α and β of @p scale_type_ , one 16-byte
 *  chunk per thread, widened by the loads and rounded once by the store. */
template <typename verb_type_, typename value_type_, typename scale_type_ = nk::f32_t>
kernel void nk_each_elementwise_metal_(constant nk_each_elementwise_arguments_metal_t &arguments [[buffer(0)]],
                                       uint position [[thread_position_in_grid]]) {
    using number_t = typename scale_type_::number_t;
    uint const value_bytes = sizeof(typename value_type_::raw_t), chunk_values = 16 / value_bytes;
    ulong const first = ulong(position) * chunk_values, offset = first * value_bytes;
    if (first >= arguments.count) return;
    uint const count = uint(min(arguments.count - first, ulong(chunk_values)));
    device uchar const *a = (device uchar const *)arguments.a + offset;
    device uchar const *b = (device uchar const *)arguments.b + offset;
    device uchar const *c = (device uchar const *)arguments.c + offset;
    device uchar *result = (device uchar *)arguments.result + offset;
    device uchar const *alpha_address = (device uchar const *)arguments.alpha;
    device uchar const *beta_address = (device uchar const *)arguments.beta;
    number_t const alpha = arguments.alpha ? scale_type_::load(alpha_address, 0) : number_t(0);
    number_t const beta = arguments.beta ? scale_type_::load(beta_address, 0) : number_t(0);
    for (uint index = 0; index != count; ++index) {
        number_t const a_value = number_t(value_type_::load(a, index));
        number_t const b_value = verb_type_::inputs > 1 ? number_t(value_type_::load(b, index)) : number_t(0);
        number_t const c_value = verb_type_::inputs > 2 ? number_t(value_type_::load(c, index)) : number_t(0);
        value_type_::store(result, index, verb_type_::apply(a_value, b_value, c_value, alpha, beta));
    }
}

/** a + b clamped to the range of an integer type narrower than 64 bits. */
template <typename raw_type_>
inline raw_type_ nk_each_add_saturating_metal_(raw_type_ a, raw_type_ b) {
    return raw_type_(
        clamp(long(a) + long(b), long(numeric_limits<raw_type_>::min()), long(numeric_limits<raw_type_>::max())));
}
inline ulong nk_each_add_saturating_metal_(ulong a, ulong b) { return a + b < a ? ~0ul : a + b; }
inline long nk_each_add_saturating_metal_(long a, long b) {
    ulong const sum = ulong(a) + ulong(b);
    bool const overflows = ((ulong(a) ^ sum) & (ulong(b) ^ sum)) >> 63;
    return overflows ? long((ulong(a) >> 63) + 0x7FFFFFFFFFFFFFFFul) : long(sum);
}

/** Sums integers of @p raw_type_ exactly, saturating, one 16-byte chunk per thread. */
template <typename raw_type_>
kernel void nk_each_add_saturating_metal_kernel_(constant nk_each_elementwise_arguments_metal_t &arguments
                                                 [[buffer(0)]],
                                                 uint position [[thread_position_in_grid]]) {
    uint const chunk_values = 16 / sizeof(raw_type_);
    ulong const first = ulong(position) * chunk_values, last = min(arguments.count, first + chunk_values);
    device raw_type_ const *a = (device raw_type_ const *)arguments.a, *b = (device raw_type_ const *)arguments.b;
    device raw_type_ *result = (device raw_type_ *)arguments.result;
    for (ulong index = first; index < last; ++index) result[index] = nk_each_add_saturating_metal_(a[index], b[index]);
}

/** Stamps @p kernel_fn , SwiGLU of @p input_type as @c nk_define_each_swiglu_entries_simt_ stamps
 *  CUDA's: each thread takes one 16-byte chunk of one row and takes SwiGLU of the gate,
 *  @p up_value and both scales. The host picks the gated kernel or the ungated one, whose
 *  @p up_value is 1, so no thread branches on @c up. */
#define nk_define_each_swiglu_metal_(kernel_fn, input_type, up_value)                                             \
    kernel void kernel_fn(constant nk_each_swiglu_arguments_metal_t &arguments [[buffer(0)]],                     \
                          uint2 position [[thread_position_in_grid]]) {                                           \
        _Pragma("clang fp contract(off) reassociate(off)")                                                        \
            device uchar const *gate = (device uchar const *)arguments.gate + position.y * arguments.gate_stride; \
        device uchar const *up = (device uchar const *)arguments.up + position.y * arguments.up_stride;           \
        device uchar *y = (device uchar *)arguments.y + position.y * arguments.y_stride;                          \
        uint2 const span = nk_each_chunk_columns_metal_(arguments.columns, position.x, input_type::chunk_values); \
        for (uint column = span.x; column != span.y; ++column) {                                                  \
            input_type::store(y, column,                                                                          \
                              nk_swiglu_scaled_metal_(input_type::load(gate, column), arguments.gate_scale,       \
                                                      (up_value), arguments.output_scale));                       \
        }                                                                                                         \
    }

/** Stamps @p kernel_fn , the RMSNorm of @p input_type vectors into @p output_type ones, as
 *  @c nk_define_each_rmsnorm_entries_simt_ stamps CUDA's: one threadgroup per vector, whose
 *  threads take chunks of the output a threadgroup apart and read the input twice rather than
 *  keeping it, scaling every value by @p gain, its column's gamma or 1 without gains. */
#define nk_define_each_rmsnorm_metal_(kernel_fn, input_type, output_type, gain)                                       \
    kernel void kernel_fn(constant nk_each_rmsnorm_arguments_metal_t &arguments [[buffer(0)]],                        \
                          uint2 vector [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]],   \
                          uint2 threads [[threads_per_threadgroup]]) {                                                \
        _Pragma("clang fp contract(off) reassociate(off)") uint const columns = arguments.columns;                    \
        uint const chunk_values = output_type::chunk_values;                                                          \
        uint const chunks = nk::divide_round_up(columns, chunk_values);                                               \
        device uchar const *x = (device uchar const *)nk_each_rmsnorm_vector_metal_(                                  \
            arguments.x, arguments.x_stride, vector, columns, sizeof(input_type::raw_t));                             \
        device uchar *y = (device uchar *)nk_each_rmsnorm_vector_metal_(arguments.y, arguments.y_stride, vector,      \
                                                                        columns, sizeof(output_type::raw_t));         \
        device float const *gamma = (device float const *)arguments.gamma;                                            \
        threadgroup float partials[8];                                                                                \
        int shift;                                                                                                    \
        float const inverse_rms = nk_each_inverse_rms_metal_<input_type>(x, columns, chunk_values, arguments.epsilon, \
                                                                         lane, threads.x, partials, shift);           \
        for (uint chunk = lane; chunk < chunks; chunk += threads.x) {                                                 \
            uint2 const span = nk_each_chunk_columns_metal_(columns, chunk, chunk_values);                            \
            for (uint column = span.x; column != span.y; ++column) {                                                  \
                float const value = input_type::load(x, column);                                                      \
                output_type::store(y, column, nk_each_rms_product_metal_(value, shift, inverse_rms, gain));           \
            }                                                                                                         \
        }                                                                                                             \
    }

/** Stamps the RMSCast of F32 vectors into the block-scaled @p output_type named @p scaling , the
 *  sibling of @c nk_define_each_rmsnorm_metal_ that stores per block: one threadgroup per vector,
 *  whose threads take whole blocks of the output a threadgroup apart, scale every value by @p gain,
 *  and encode each block through @c nk_cast_block_scaled_encode_metal_. */
#define nk_define_each_rmscast_block_scaled_metal_(output_type, scaling, gain)                                       \
    kernel void nk_each_rmscast_##scaling##_##output_type##_metal_kernel_(                                           \
        constant nk_each_rmsnorm_arguments_metal_t &arguments [[buffer(0)]],                                         \
        uint2 vector [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]],                    \
        uint2 threads [[threads_per_threadgroup]]) {                                                                 \
        _Pragma("clang fp contract(off) reassociate(off)")                                                           \
            constant nk_each_block_format_metal_t &format = nk_each_format_##output_type##_metal_k;                  \
        uint const columns = arguments.columns, block = format.block;                                                \
        ulong const first = ulong(vector.x) * columns;                                                               \
        device float const *x = (device float const *)nk_each_rmsnorm_vector_metal_(arguments.x, arguments.x_stride, \
                                                                                    vector, columns, sizeof(float)); \
        device float const *gamma = (device float const *)arguments.gamma;                                           \
        device uchar *codes = (device uchar *)(arguments.y + vector.y * arguments.y_stride);                         \
        device uchar *scales = (device uchar *)(arguments.y_scales + vector.y * arguments.y_scales_stride);          \
        uint const tensor_scale = arguments.y_tensor_scale ? *(device uint const *)arguments.y_tensor_scale          \
                                                           : nk_f32_one_metal_k;                                     \
        threadgroup float partials[8];                                                                               \
        int shift;                                                                                                   \
        float const inverse_rms = nk_each_inverse_rms_metal_<nk::f32_t>(                                             \
            (device uchar const *)x, columns, 1, arguments.epsilon, lane, threads.x, partials, shift);               \
        uint values[32];                                                                                             \
        for (uint start = lane * block; start < columns; start += threads.x * block) {                               \
            for (uint column = start; column != start + block; ++column)                                             \
                values[column - start] = as_type<uint>(                                                              \
                    nk_each_rms_product_metal_(x[column], shift, inverse_rms, gain));                                \
            nk_cast_block_scaled_encode_metal_(values, block, format.element, format.scale, tensor_scale, codes,     \
                                               first + start, scales + (first + start) / block);                     \
        }                                                                                                            \
    }

template [[host_name("nk_each_add_f32_metal_kernel_")]] kernel void
nk_each_elementwise_metal_<nk_each_add_metal_t, nk::f32_t>(constant nk_each_elementwise_arguments_metal_t &, uint);
template [[host_name("nk_each_add_f16_metal_kernel_")]] kernel void
nk_each_elementwise_metal_<nk_each_add_metal_t, nk::f16_t>(constant nk_each_elementwise_arguments_metal_t &, uint);
template [[host_name("nk_each_add_bf16_metal_kernel_")]] kernel void
nk_each_elementwise_metal_<nk_each_add_metal_t, nk::bf16_t>(constant nk_each_elementwise_arguments_metal_t &, uint);
template [[host_name("nk_each_add_e4m3_metal_kernel_")]] kernel void
nk_each_elementwise_metal_<nk_each_add_metal_t, nk::e4m3_t>(constant nk_each_elementwise_arguments_metal_t &, uint);
template [[host_name("nk_each_add_e5m2_metal_kernel_")]] kernel void
nk_each_elementwise_metal_<nk_each_add_metal_t, nk::e5m2_t>(constant nk_each_elementwise_arguments_metal_t &, uint);
template [[host_name("nk_each_add_e2m3_metal_kernel_")]] kernel void
nk_each_elementwise_metal_<nk_each_add_metal_t, nk::e2m3_t>(constant nk_each_elementwise_arguments_metal_t &, uint);
template [[host_name("nk_each_add_e3m2_metal_kernel_")]] kernel void
nk_each_elementwise_metal_<nk_each_add_metal_t, nk::e3m2_t>(constant nk_each_elementwise_arguments_metal_t &, uint);
template [[host_name("nk_each_add_i8_metal_kernel_")]] kernel void nk_each_add_saturating_metal_kernel_<int8_t>(
    constant nk_each_elementwise_arguments_metal_t &, uint);
template [[host_name("nk_each_add_u8_metal_kernel_")]] kernel void nk_each_add_saturating_metal_kernel_<uchar>(
    constant nk_each_elementwise_arguments_metal_t &, uint);
template [[host_name("nk_each_add_i16_metal_kernel_")]] kernel void nk_each_add_saturating_metal_kernel_<short>(
    constant nk_each_elementwise_arguments_metal_t &, uint);
template [[host_name("nk_each_add_u16_metal_kernel_")]] kernel void nk_each_add_saturating_metal_kernel_<ushort>(
    constant nk_each_elementwise_arguments_metal_t &, uint);
template [[host_name("nk_each_add_i32_metal_kernel_")]] kernel void nk_each_add_saturating_metal_kernel_<int>(
    constant nk_each_elementwise_arguments_metal_t &, uint);
template [[host_name("nk_each_add_u32_metal_kernel_")]] kernel void nk_each_add_saturating_metal_kernel_<uint>(
    constant nk_each_elementwise_arguments_metal_t &, uint);
template [[host_name("nk_each_add_i64_metal_kernel_")]] kernel void nk_each_add_saturating_metal_kernel_<long>(
    constant nk_each_elementwise_arguments_metal_t &, uint);
template [[host_name("nk_each_add_u64_metal_kernel_")]] kernel void nk_each_add_saturating_metal_kernel_<ulong>(
    constant nk_each_elementwise_arguments_metal_t &, uint);
template [[host_name("nk_each_scale_f32_metal_kernel_")]] kernel void
nk_each_elementwise_metal_<nk_each_scale_metal_t, nk::f32_t>(constant nk_each_elementwise_arguments_metal_t &, uint);
template [[host_name("nk_each_scale_f16_metal_kernel_")]] kernel void
nk_each_elementwise_metal_<nk_each_scale_metal_t, nk::f16_t>(constant nk_each_elementwise_arguments_metal_t &, uint);
template [[host_name("nk_each_scale_bf16_metal_kernel_")]] kernel void
nk_each_elementwise_metal_<nk_each_scale_metal_t, nk::bf16_t>(constant nk_each_elementwise_arguments_metal_t &, uint);
template [[host_name("nk_each_scale_e4m3_metal_kernel_")]] kernel void
nk_each_elementwise_metal_<nk_each_scale_metal_t, nk::e4m3_t>(constant nk_each_elementwise_arguments_metal_t &, uint);
template [[host_name("nk_each_scale_e5m2_metal_kernel_")]] kernel void
nk_each_elementwise_metal_<nk_each_scale_metal_t, nk::e5m2_t>(constant nk_each_elementwise_arguments_metal_t &, uint);
template [[host_name("nk_each_scale_e2m3_metal_kernel_")]] kernel void
nk_each_elementwise_metal_<nk_each_scale_metal_t, nk::e2m3_t>(constant nk_each_elementwise_arguments_metal_t &, uint);
template [[host_name("nk_each_scale_e3m2_metal_kernel_")]] kernel void
nk_each_elementwise_metal_<nk_each_scale_metal_t, nk::e3m2_t>(constant nk_each_elementwise_arguments_metal_t &, uint);
template [[host_name("nk_each_scale_i8_metal_kernel_")]] kernel void
nk_each_elementwise_metal_<nk_each_scale_metal_t, nk::i8_t>(constant nk_each_elementwise_arguments_metal_t &, uint);
template [[host_name("nk_each_scale_u8_metal_kernel_")]] kernel void
nk_each_elementwise_metal_<nk_each_scale_metal_t, nk::u8_t>(constant nk_each_elementwise_arguments_metal_t &, uint);
template [[host_name("nk_each_scale_i16_metal_kernel_")]] kernel void
nk_each_elementwise_metal_<nk_each_scale_metal_t, nk::i16_t>(constant nk_each_elementwise_arguments_metal_t &, uint);
template [[host_name("nk_each_scale_u16_metal_kernel_")]] kernel void
nk_each_elementwise_metal_<nk_each_scale_metal_t, nk::u16_t>(constant nk_each_elementwise_arguments_metal_t &, uint);
template [[host_name("nk_each_scale_f32c_metal_kernel_")]] kernel void nk_each_elementwise_metal_<
    nk_each_scale_metal_t, nk::f32c_t, nk::f32c_t>(constant nk_each_elementwise_arguments_metal_t &, uint);
template [[host_name("nk_each_blend_f32_metal_kernel_")]] kernel void
nk_each_elementwise_metal_<nk_each_blend_metal_t, nk::f32_t>(constant nk_each_elementwise_arguments_metal_t &, uint);
template [[host_name("nk_each_blend_f16_metal_kernel_")]] kernel void
nk_each_elementwise_metal_<nk_each_blend_metal_t, nk::f16_t>(constant nk_each_elementwise_arguments_metal_t &, uint);
template [[host_name("nk_each_blend_bf16_metal_kernel_")]] kernel void
nk_each_elementwise_metal_<nk_each_blend_metal_t, nk::bf16_t>(constant nk_each_elementwise_arguments_metal_t &, uint);
template [[host_name("nk_each_blend_e4m3_metal_kernel_")]] kernel void
nk_each_elementwise_metal_<nk_each_blend_metal_t, nk::e4m3_t>(constant nk_each_elementwise_arguments_metal_t &, uint);
template [[host_name("nk_each_blend_e5m2_metal_kernel_")]] kernel void
nk_each_elementwise_metal_<nk_each_blend_metal_t, nk::e5m2_t>(constant nk_each_elementwise_arguments_metal_t &, uint);
template [[host_name("nk_each_blend_e2m3_metal_kernel_")]] kernel void
nk_each_elementwise_metal_<nk_each_blend_metal_t, nk::e2m3_t>(constant nk_each_elementwise_arguments_metal_t &, uint);
template [[host_name("nk_each_blend_e3m2_metal_kernel_")]] kernel void
nk_each_elementwise_metal_<nk_each_blend_metal_t, nk::e3m2_t>(constant nk_each_elementwise_arguments_metal_t &, uint);
template [[host_name("nk_each_blend_i8_metal_kernel_")]] kernel void
nk_each_elementwise_metal_<nk_each_blend_metal_t, nk::i8_t>(constant nk_each_elementwise_arguments_metal_t &, uint);
template [[host_name("nk_each_blend_u8_metal_kernel_")]] kernel void
nk_each_elementwise_metal_<nk_each_blend_metal_t, nk::u8_t>(constant nk_each_elementwise_arguments_metal_t &, uint);
template [[host_name("nk_each_blend_i16_metal_kernel_")]] kernel void
nk_each_elementwise_metal_<nk_each_blend_metal_t, nk::i16_t>(constant nk_each_elementwise_arguments_metal_t &, uint);
template [[host_name("nk_each_blend_u16_metal_kernel_")]] kernel void
nk_each_elementwise_metal_<nk_each_blend_metal_t, nk::u16_t>(constant nk_each_elementwise_arguments_metal_t &, uint);
template [[host_name("nk_each_blend_f32c_metal_kernel_")]] kernel void nk_each_elementwise_metal_<
    nk_each_blend_metal_t, nk::f32c_t, nk::f32c_t>(constant nk_each_elementwise_arguments_metal_t &, uint);
template [[host_name("nk_each_fma_f32_metal_kernel_")]] kernel void
nk_each_elementwise_metal_<nk_each_fma_metal_t, nk::f32_t>(constant nk_each_elementwise_arguments_metal_t &, uint);
template [[host_name("nk_each_fma_f16_metal_kernel_")]] kernel void
nk_each_elementwise_metal_<nk_each_fma_metal_t, nk::f16_t>(constant nk_each_elementwise_arguments_metal_t &, uint);
template [[host_name("nk_each_fma_bf16_metal_kernel_")]] kernel void
nk_each_elementwise_metal_<nk_each_fma_metal_t, nk::bf16_t>(constant nk_each_elementwise_arguments_metal_t &, uint);
template [[host_name("nk_each_fma_e4m3_metal_kernel_")]] kernel void
nk_each_elementwise_metal_<nk_each_fma_metal_t, nk::e4m3_t>(constant nk_each_elementwise_arguments_metal_t &, uint);
template [[host_name("nk_each_fma_e5m2_metal_kernel_")]] kernel void
nk_each_elementwise_metal_<nk_each_fma_metal_t, nk::e5m2_t>(constant nk_each_elementwise_arguments_metal_t &, uint);
template [[host_name("nk_each_fma_e2m3_metal_kernel_")]] kernel void
nk_each_elementwise_metal_<nk_each_fma_metal_t, nk::e2m3_t>(constant nk_each_elementwise_arguments_metal_t &, uint);
template [[host_name("nk_each_fma_e3m2_metal_kernel_")]] kernel void
nk_each_elementwise_metal_<nk_each_fma_metal_t, nk::e3m2_t>(constant nk_each_elementwise_arguments_metal_t &, uint);
template [[host_name("nk_each_fma_i8_metal_kernel_")]] kernel void
nk_each_elementwise_metal_<nk_each_fma_metal_t, nk::i8_t>(constant nk_each_elementwise_arguments_metal_t &, uint);
template [[host_name("nk_each_fma_u8_metal_kernel_")]] kernel void
nk_each_elementwise_metal_<nk_each_fma_metal_t, nk::u8_t>(constant nk_each_elementwise_arguments_metal_t &, uint);
template [[host_name("nk_each_fma_i16_metal_kernel_")]] kernel void
nk_each_elementwise_metal_<nk_each_fma_metal_t, nk::i16_t>(constant nk_each_elementwise_arguments_metal_t &, uint);
template [[host_name("nk_each_fma_u16_metal_kernel_")]] kernel void
nk_each_elementwise_metal_<nk_each_fma_metal_t, nk::u16_t>(constant nk_each_elementwise_arguments_metal_t &, uint);
template [[host_name("nk_each_fma_f32c_metal_kernel_")]] kernel void nk_each_elementwise_metal_<
    nk_each_fma_metal_t, nk::f32c_t, nk::f32c_t>(constant nk_each_elementwise_arguments_metal_t &, uint);
nk_define_each_swiglu_metal_(nk_each_swiglu_gated_f32_metal_kernel_, nk::f32_t, nk::f32_t::load(up, column))
nk_define_each_swiglu_metal_(nk_each_swiglu_ungated_f32_metal_kernel_, nk::f32_t, 1.0f)
nk_define_each_swiglu_metal_(nk_each_swiglu_gated_f16_metal_kernel_, nk::f16_t, nk::f16_t::load(up, column))
nk_define_each_swiglu_metal_(nk_each_swiglu_ungated_f16_metal_kernel_, nk::f16_t, 1.0f)
nk_define_each_swiglu_metal_(nk_each_swiglu_gated_bf16_metal_kernel_, nk::bf16_t, nk::bf16_t::load(up, column))
nk_define_each_swiglu_metal_(nk_each_swiglu_ungated_bf16_metal_kernel_, nk::bf16_t, 1.0f)
nk_define_each_swiglu_metal_(nk_each_swiglu_gated_e4m3_metal_kernel_, nk::e4m3_t, nk::e4m3_t::load(up, column))
nk_define_each_swiglu_metal_(nk_each_swiglu_ungated_e4m3_metal_kernel_, nk::e4m3_t, 1.0f)
nk_define_each_rmsnorm_metal_(nk_each_rmsnorm_scaled_f16_metal_kernel_, nk::f16_t, nk::f16_t, gamma[column])
nk_define_each_rmsnorm_metal_(nk_each_rmsnorm_unscaled_f16_metal_kernel_, nk::f16_t, nk::f16_t, 1.0f)
nk_define_each_rmsnorm_metal_(nk_each_rmsnorm_scaled_bf16_metal_kernel_, nk::bf16_t, nk::bf16_t, gamma[column])
nk_define_each_rmsnorm_metal_(nk_each_rmsnorm_unscaled_bf16_metal_kernel_, nk::bf16_t, nk::bf16_t, 1.0f)
nk_define_each_rmsnorm_metal_(nk_each_rmsnorm_scaled_e4m3_metal_kernel_, nk::e4m3_t, nk::e4m3_t, gamma[column])
nk_define_each_rmsnorm_metal_(nk_each_rmsnorm_unscaled_e4m3_metal_kernel_, nk::e4m3_t, nk::e4m3_t, 1.0f)
nk_define_each_rmsnorm_metal_(nk_each_rmscast_scaled_bf16_metal_kernel_, nk::f32_t, nk::bf16_t, gamma[column])
nk_define_each_rmsnorm_metal_(nk_each_rmscast_unscaled_bf16_metal_kernel_, nk::f32_t, nk::bf16_t, 1.0f)
nk_define_each_rmsnorm_metal_(nk_each_rmscast_scaled_f16_metal_kernel_, nk::f32_t, nk::f16_t, gamma[column])
nk_define_each_rmsnorm_metal_(nk_each_rmscast_unscaled_f16_metal_kernel_, nk::f32_t, nk::f16_t, 1.0f)
nk_define_each_rmsnorm_metal_(nk_each_rmscast_scaled_e4m3_metal_kernel_, nk::f32_t, nk::e4m3_t, gamma[column])
nk_define_each_rmsnorm_metal_(nk_each_rmscast_unscaled_e4m3_metal_kernel_, nk::f32_t, nk::e4m3_t, 1.0f)
nk_define_each_rmsnorm_metal_(nk_each_rmscast_scaled_e5m2_metal_kernel_, nk::f32_t, nk::e5m2_t, gamma[column])
nk_define_each_rmsnorm_metal_(nk_each_rmscast_unscaled_e5m2_metal_kernel_, nk::f32_t, nk::e5m2_t, 1.0f)
nk_define_each_rmsnorm_metal_(nk_each_rmscast_scaled_e2m3_metal_kernel_, nk::f32_t, nk::e2m3_t, gamma[column])
nk_define_each_rmsnorm_metal_(nk_each_rmscast_unscaled_e2m3_metal_kernel_, nk::f32_t, nk::e2m3_t, 1.0f)
nk_define_each_rmsnorm_metal_(nk_each_rmscast_scaled_e3m2_metal_kernel_, nk::f32_t, nk::e3m2_t, gamma[column])
nk_define_each_rmsnorm_metal_(nk_each_rmscast_unscaled_e3m2_metal_kernel_, nk::f32_t, nk::e3m2_t, 1.0f)
nk_define_each_rmsnorm_metal_(nk_each_rmscast_scaled_i8_metal_kernel_, nk::i32_t, nk::i8_t, gamma[column])
nk_define_each_rmsnorm_metal_(nk_each_rmscast_unscaled_i8_metal_kernel_, nk::i32_t, nk::i8_t, 1.0f)
nk_define_each_rmsnorm_metal_(nk_each_rmscast_scaled_u8_metal_kernel_, nk::u32_t, nk::u8_t, gamma[column])
nk_define_each_rmsnorm_metal_(nk_each_rmscast_unscaled_u8_metal_kernel_, nk::u32_t, nk::u8_t, 1.0f)
nk_define_each_rmscast_block_scaled_metal_(nvfp4, scaled, gamma[column])
nk_define_each_rmscast_block_scaled_metal_(nvfp4, unscaled, 1.0f)
nk_define_each_rmscast_block_scaled_metal_(mxfp4, scaled, gamma[column])
nk_define_each_rmscast_block_scaled_metal_(mxfp4, unscaled, 1.0f)
nk_define_each_rmscast_block_scaled_metal_(mxfp6e2m3, scaled, gamma[column])
nk_define_each_rmscast_block_scaled_metal_(mxfp6e2m3, unscaled, 1.0f)
nk_define_each_rmscast_block_scaled_metal_(mxfp6e3m2, scaled, gamma[column])
nk_define_each_rmscast_block_scaled_metal_(mxfp6e3m2, unscaled, 1.0f)
nk_define_each_rmscast_block_scaled_metal_(mxfp8e4m3, scaled, gamma[column])
nk_define_each_rmscast_block_scaled_metal_(mxfp8e4m3, unscaled, 1.0f)
nk_define_each_rmscast_block_scaled_metal_(mxfp8e5m2, scaled, gamma[column])
nk_define_each_rmscast_block_scaled_metal_(mxfp8e5m2, unscaled, 1.0f)
nk_define_each_rmscast_block_scaled_metal_(mxint8, scaled, gamma[column])
nk_define_each_rmscast_block_scaled_metal_(mxint8, unscaled, 1.0f)
