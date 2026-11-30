/**
 *  @file include/numkong/each/metal.metal
 *  @author Ash Vardanian
 *  @date October 5, 2026
 *  @brief Element-wise sums, SwiGLU, grouped RMSNorm and its downcasting form on the SIMT cores of
 *      every Apple GPU.
 *
 *  @sa include/numkong/each/metal.h, which embeds and launches this source
 *  @sa include/numkong/each/simt.cuh, the CUDA and ROCm sibling
 *
 *  Sums run a grid of 16-byte chunks, each thread adding one chunk in F32 and rounding once to the
 *  stored type. SwiGLU runs a grid of 16-byte chunks by rows, each thread one chunk of one row.
 *  RMSNorm gives each normalized vector one threadgroup, in a grid of groups by rows, whose threads
 *  take 16-byte chunks of the output a threadgroup apart, reading the input twice rather than
 *  keeping it. Squares sum in plain F32, merged down each SIMD-group through shuffles and then
 *  across SIMD-groups. Only the RMSNorm of F32 stays out, as it reduces in F64, which no Apple GPU
 *  has, while the downcasts from F32 reduce in F32. The host picks the kernel for a missing @c up
 *  or @c gamma, so no thread branches on either.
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
 *  kernels take it, which run plain RMS. */
struct nk_each_rmsnorm_arguments_metal_t {
    ulong x, gamma, y;
    ulong x_stride, y_stride;
    uint columns;
    float epsilon;
};

/** The launch record of a sum, laid out as the C launcher's record of the same name, opening with
 *  the GPU addresses of the operands. */
struct nk_each_sum_arguments_metal_t {
    ulong a, b, result;
    ulong count;
};

static_assert(sizeof(nk_each_swiglu_arguments_metal_t) == 64, "mirrors the C record in each/metal.h");
static_assert(sizeof(nk_each_rmsnorm_arguments_metal_t) == 48, "mirrors the C record in each/metal.h");
static_assert(sizeof(nk_each_sum_arguments_metal_t) == 32, "mirrors the C record in each/metal.h");

/** SiLU of @p value, x / (1 + e^-x), through @c precise::exp, within a few ULP as CUDA's @c expf
 *  is, keeping the subnormal precision of tiny reciprocals: −∞ gives −0, and below −87, where
 *  e^-x leaves F32, the reciprocal is e^x, so x · e^x forms 2¹²⁶ higher and rounds once, at the
 *  subnormal grid where it lands there. */
inline float nk_each_silu_metal_(float value) {
#pragma clang fp contract(off) reassociate(off)
    if (isinf(value)) return value > 0 ? value : -0.0f;
    if (value < -87.0f)
        return ldexp(rint(value * (precise::exp(value + 40.0f) * 0x1.397924p+68f) * 0x1p23f) * 0x1p-23f, -126);
    float const denominator = 1.0f + precise::exp(-value);
    // Scale subnormal reciprocals into integers before Metal flushes them
    return denominator > 0x1p126f
               ? ldexp(value * (rint(precise::divide(0x1p126f, denominator) * 0x1p23f) * 0x1p-23f), -126)
               : value * precise::divide(1.0f, denominator);
}

/** The columns of chunk @p chunk, @p chunk_values wide, of a row of @p columns, or none past it. */
inline uint2 nk_each_chunk_columns_metal_(uint columns, uint chunk, uint chunk_values) {
    if (chunk >= nk::divide_round_up(columns, chunk_values)) return uint2(0);
    uint const first = chunk * chunk_values;
    return uint2(first, first + min(columns - first, chunk_values));
}

/** The inverse RMS of @p count values from each thread's sum of their squares, the same in every
 *  thread: down each SIMD-group through shuffles, then across the SIMD-groups of @p threads through
 *  @p partials, one sum per SIMD-group. */
inline float nk_each_inverse_rms_metal_(float sum, uint count, float epsilon, uint lane, uint threads,
                                        threadgroup float *partials) {
    uint const simd_lane = lane % 32, simd_group = lane / 32, simd_groups = threads / 32;
    for (uint offset = 16; offset; offset >>= 1) sum += simd_shuffle_down(sum, offset);
    if (!simd_lane) partials[simd_group] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!simd_group) {
        sum = simd_lane < simd_groups ? partials[simd_lane] : 0;
        for (uint offset = 4; offset; offset >>= 1) sum += simd_shuffle_down(sum, offset);
        if (!simd_lane) partials[0] = precise::divide(sum, float(count));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return precise::divide(1.0f, precise::sqrt(partials[0] + epsilon));
}

/** The first value of vector @p vector, its group and its row, in the RMSNorm operand at GPU
 *  address @p address, of @p columns values of @p value_bytes each per group. */
inline ulong nk_each_rmsnorm_vector_metal_(ulong address, ulong stride, uint2 vector, uint columns, uint value_bytes) {
    return address + vector.y * stride + ulong(vector.x) * columns * value_bytes;
}

/** a + b rounded once with subnormals, which Apple GPUs flush from every F32 operand. */
inline float nk_each_add_metal_(float a, float b) {
    uint const a_bits = as_type<uint>(a), b_bits = as_type<uint>(b);
    bool const tiny = (a_bits & 0x7f800000) < 0x0d000000 && (b_bits & 0x7f800000) < 0x0d000000;
    if (!tiny || ((a_bits | b_bits) & 0x7fffffff) == 0) return a + b;
    int a_exponent, b_exponent;
    float const a_mantissa = nk_cross_float_mantissa_metal_(a, a_exponent);
    float const b_mantissa = nk_cross_float_mantissa_metal_(b, b_exponent);
    nk_cross_scaled_sum_metal_t state = {float2(0), 0};
    nk_cross_scaled_add_metal_(state, a_mantissa, a_exponent);
    nk_cross_scaled_add_metal_(state, b_mantissa, b_exponent);
    return as_type<float>(nk_cross_scaled_bits_metal_(state.sum, state.exponent));
}

/** Stamps the sum of @p input_type on the Metal capability @p isa_suffix, as
 *  @c nk_define_each_sum_cuda_ stamps CUDA's: each thread adds one 16-byte chunk, widened to F32
 *  and rounded once on store, in safe math, as fast math may flush the subnormal operands and
 *  sums that the serial sum keeps. */
#define nk_define_each_sum_metal_(input_type, isa_suffix)                                                          \
    kernel void nk_each_sum_##input_type##_##isa_suffix##_kernel_(                                                 \
        constant nk_each_sum_arguments_metal_t &arguments [[buffer(0)]], uint chunk [[thread_position_in_grid]]) { \
        _Pragma("METAL fp math_mode(safe)") ulong const first = ulong(chunk) * nk::input_type##_t::chunk_values;   \
        if (first >= arguments.count) return;                                                                      \
        uint const count = uint(min(arguments.count, first + nk::input_type##_t::chunk_values) - first);           \
        ulong const offset = first * sizeof(nk::input_type##_t::raw_t);                                            \
        device uchar const *a = (device uchar const *)arguments.a + offset;                                        \
        device uchar const *b = (device uchar const *)arguments.b + offset;                                        \
        device uchar *result = (device uchar *)arguments.result + offset;                                          \
        for (uint index = 0; index != count; ++index)                                                              \
            nk::input_type##_t::store(                                                                             \
                result, index,                                                                                     \
                nk_each_add_metal_(nk::input_type##_t::load(a, index), nk::input_type##_t::load(b, index)));       \
    }

/** Stamps the SwiGLU of @p input_type named @p gating on the Metal capability @p isa_suffix, as
 *  @c nk_define_each_swiglu_cuda_ stamps CUDA's: each thread takes one 16-byte chunk of one row
 *  and multiplies SiLU of the scaled gate by @p up_value and the output scale. The host picks the
 *  gated kernel or the ungated one, whose @p up_value is 1, so no thread branches on @c up. */
#define nk_define_each_swiglu_metal_(input_type, isa_suffix, gating, up_value)                                     \
    kernel void nk_each_swiglu_##input_type##_##gating##_##isa_suffix##_kernel_(                                   \
        constant nk_each_swiglu_arguments_metal_t &arguments [[buffer(0)]],                                        \
        uint2 position [[thread_position_in_grid]]) {                                                              \
        _Pragma("clang fp contract(off) reassociate(off)")                                                         \
            device uchar const *gate = (device uchar const *)arguments.gate + position.y * arguments.gate_stride;  \
        device uchar const *up = (device uchar const *)arguments.up + position.y * arguments.up_stride;            \
        device uchar *y = (device uchar *)arguments.y + position.y * arguments.y_stride;                           \
        uint2 const span = nk_each_chunk_columns_metal_(arguments.columns, position.x,                             \
                                                        nk::input_type##_t::chunk_values);                         \
        for (uint column = span.x; column != span.y; ++column) {                                                   \
            float const silu = nk_each_silu_metal_(nk::input_type##_t::load(gate, column) * arguments.gate_scale); \
            nk::input_type##_t::store(y, column, silu * (up_value) * arguments.output_scale);                      \
        }                                                                                                          \
    }

/** Stamps the RMSNorm @p verb of @p input_type vectors into @p output_type ones named @p scaling
 *  on the Metal capability @p isa_suffix, as @c nk_define_each_rmsnorm_simt_ stamps CUDA's: one
 *  threadgroup per vector, whose threads take chunks of the output a threadgroup apart and read
 *  the input twice rather than keeping it, scaling every value by @p gain, its column's gamma or
 *  1 without gains. */
#define nk_define_each_rmsnorm_metal_(verb, input_type, output_type, isa_suffix, scaling, gain)                       \
    kernel void nk_each_##verb##_##output_type##_##scaling##_##isa_suffix##_kernel_(                                  \
        constant nk_each_rmsnorm_arguments_metal_t &arguments [[buffer(0)]],                                          \
        uint2 vector [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]],                     \
        uint2 threads [[threads_per_threadgroup]]) {                                                                  \
        _Pragma("clang fp contract(off) reassociate(off)") uint const columns = arguments.columns;                    \
        uint const chunk_values = nk::output_type##_t::chunk_values;                                                  \
        uint const chunks = nk::divide_round_up(columns, chunk_values);                                               \
        device uchar const *x = (device uchar const *)nk_each_rmsnorm_vector_metal_(                                  \
            arguments.x, arguments.x_stride, vector, columns, sizeof(nk::input_type##_t::raw_t));                     \
        device uchar *y = (device uchar *)nk_each_rmsnorm_vector_metal_(arguments.y, arguments.y_stride, vector,      \
                                                                        columns, sizeof(nk::output_type##_t::raw_t)); \
        device float const *gamma = (device float const *)arguments.gamma;                                            \
        threadgroup float partials[8];                                                                                \
        float sum = 0;                                                                                                \
        for (uint chunk = lane; chunk < chunks; chunk += threads.x) {                                                 \
            uint2 const span = nk_each_chunk_columns_metal_(columns, chunk, chunk_values);                            \
            for (uint column = span.x; column != span.y; ++column) {                                                  \
                float const value = nk::input_type##_t::load(x, column);                                              \
                sum += value * value;                                                                                 \
            }                                                                                                         \
        }                                                                                                             \
        float const inverse_rms = nk_each_inverse_rms_metal_(sum, columns, arguments.epsilon, lane, threads.x,        \
                                                             partials);                                               \
        for (uint chunk = lane; chunk < chunks; chunk += threads.x) {                                                 \
            uint2 const span = nk_each_chunk_columns_metal_(columns, chunk, chunk_values);                            \
            for (uint column = span.x; column != span.y; ++column) {                                                  \
                float const value = nk::input_type##_t::load(x, column);                                              \
                nk::output_type##_t::store(y, column, value * inverse_rms * (gain));                                  \
            }                                                                                                         \
        }                                                                                                             \
    }

nk_define_each_sum_metal_(f32, metal)
nk_define_each_sum_metal_(f16, metal)
nk_define_each_sum_metal_(bf16, metal)
nk_define_each_swiglu_metal_(f32, metal, gated, nk::f32_t::load(up, column))
nk_define_each_swiglu_metal_(f32, metal, ungated, 1.0f)
nk_define_each_swiglu_metal_(f16, metal, gated, nk::f16_t::load(up, column))
nk_define_each_swiglu_metal_(f16, metal, ungated, 1.0f)
nk_define_each_swiglu_metal_(bf16, metal, gated, nk::bf16_t::load(up, column))
nk_define_each_swiglu_metal_(bf16, metal, ungated, 1.0f)
nk_define_each_swiglu_metal_(e4m3, metal, gated, nk::e4m3_t::load(up, column))
nk_define_each_swiglu_metal_(e4m3, metal, ungated, 1.0f)
nk_define_each_rmsnorm_metal_(rmsnorm, f16, f16, metal, scaled, gamma[column])
nk_define_each_rmsnorm_metal_(rmsnorm, f16, f16, metal, unscaled, 1.0f)
nk_define_each_rmsnorm_metal_(rmsnorm, bf16, bf16, metal, scaled, gamma[column])
nk_define_each_rmsnorm_metal_(rmsnorm, bf16, bf16, metal, unscaled, 1.0f)
nk_define_each_rmsnorm_metal_(rmsnorm, e4m3, e4m3, metal, scaled, gamma[column])
nk_define_each_rmsnorm_metal_(rmsnorm, e4m3, e4m3, metal, unscaled, 1.0f)
nk_define_each_rmsnorm_metal_(rmscast, f32, bf16, metal, scaled, gamma[column])
nk_define_each_rmsnorm_metal_(rmscast, f32, bf16, metal, unscaled, 1.0f)
nk_define_each_rmsnorm_metal_(rmscast, f32, f16, metal, scaled, gamma[column])
nk_define_each_rmsnorm_metal_(rmscast, f32, f16, metal, unscaled, 1.0f)
nk_define_each_rmsnorm_metal_(rmscast, f32, e4m3, metal, scaled, gamma[column])
nk_define_each_rmsnorm_metal_(rmscast, f32, e4m3, metal, unscaled, 1.0f)
nk_define_each_rmsnorm_metal_(rmscast, f32, e5m2, metal, scaled, gamma[column])
nk_define_each_rmsnorm_metal_(rmscast, f32, e5m2, metal, unscaled, 1.0f)
nk_define_each_rmsnorm_metal_(rmscast, f32, e2m3, metal, scaled, gamma[column])
nk_define_each_rmsnorm_metal_(rmscast, f32, e2m3, metal, unscaled, 1.0f)
nk_define_each_rmsnorm_metal_(rmscast, f32, e3m2, metal, scaled, gamma[column])
nk_define_each_rmsnorm_metal_(rmscast, f32, e3m2, metal, unscaled, 1.0f)
nk_define_each_rmsnorm_metal_(rmscast, i32, i8, metal, scaled, gamma[column])
nk_define_each_rmsnorm_metal_(rmscast, i32, i8, metal, unscaled, 1.0f)
nk_define_each_rmsnorm_metal_(rmscast, u32, u8, metal, scaled, gamma[column])
nk_define_each_rmsnorm_metal_(rmscast, u32, u8, metal, unscaled, 1.0f)
