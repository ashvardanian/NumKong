/**
 *  @file include/numkong/each/simt.cuh
 *  @author Ash Vardanian
 *  @date September 29, 2026
 *  @brief Element-wise scales, sums, blends, FMAs, RMSNorm and SwiGLU on the SIMT cores of every
 *      CUDA and ROCm device.
 *
 *  @sa c/numkong/each.h
 *  @sa include/numkong/cast/simt.cuh
 *
 *  Every kernel moves whole 16-byte chunks when its operands start on 16-byte boundaries, and the
 *  values past the last whole chunk, or every value otherwise, one at a time, each through the same
 *  helper. Each thread computes in the serial kernel's accumulator type and rounds like the serial
 *  casts, integers saturating, and reads α and β from device memory, so a launch never waits on the
 *  host. Scale, sum, blend and FMA walk their chunks a grid apart. SwiGLU gives each row to a team
 *  of 32 lanes and takes separate gate and up rows, so a fused @b [rows,2×ffn] buffer passes gate =
 *  base and up = base + ffn with one row stride, and a NULL @c up is plain SiLU.
 *
 *  RMSNorm, and its downcasting form, give each normalized vector one block, sized so that every
 *  thread keeps at most 8 16-byte pieces of it in registers between the two passes, reloading any
 *  beyond. A chunk there is 16 bytes of the narrower side, so every store moves 16 bytes. Squares
 *  sum plainly one tier above the narrower of the input and output: in F64 for the RMSNorm of F32
 *  and the downcast of F64 to F32, and in F32 for the rest, downcasts from F32 and 32-bit integers
 *  included. The sums merge through xor shuffles across a team's lanes and through shared memory
 *  across teams, and their inverse RMS comes out in that same tier, while every value scales in
 *  F32, but F64 ones in F64.
 *
 *  The kernels and their export generators live here, and each vendor launches them from its own
 *  host side, in <tt>cuda.cuh</tt> and <tt>rocm.cuh</tt> beside this file, whose rounded products and shuffles
 *  the RMSNorm kernels call.
 *
 *  @sa include/numkong/each/cuda.cuh
 *  @sa include/numkong/each/rocm.cuh
 */
#ifndef NUMKONG_EACH_SIMT_CUH
#define NUMKONG_EACH_SIMT_CUH

#if NUMKONG_ARCH_CUDA_ || NUMKONG_ARCH_ROCM_

#include "numkong/cast/simt.cuh"   // `nk_bf16_to_f32_simt_`
#include "numkong/each/serial.h"   // `nk_each_rmsnorm_arguments_t`
#include "numkong/scalar/serial.h" // `nk_saturating_add_i64_serial_`

#if defined(__cplusplus)
extern "C" {
#endif

/** Launch shapes the element-wise kernels share. */
enum {

    /** Threads of every block, and the most an RMSNorm block takes. */
    nk_each_threads_simt_k = 256,

    /** Lanes sharing one row or one vector: a warp on NVIDIA and half a wavefront on CDNA. */
    nk_each_team_lanes_simt_k = 32,

    /** 16-byte pieces of its vector each RMSNorm thread keeps in registers between both passes. */
    nk_each_kept_pieces_simt_k = 8,
};

/** Splits 2 raised to @p x into a polynomial mantissa in [2^−½, 2^½] and @p whole = round(x), for x
 *  clamped to ±100000, so 2ˣ = mantissa × 2^whole past F32's range: −∞ gives a zero mantissa, and
 *  +∞ and NaN return themselves, all with a zero exponent. */
NUMKONG_DEVICE nk_f32_t nk_exp2_split_simt_(nk_f32_t x, int *whole) {
    *whole = 0;
    if (!isfinite(x)) return x == __int_as_float(0xFF800000) ? 0.0f : x;
    nk_f32_t const clamped = fminf(fmaxf(x, -100000.0f), 100000.0f);
    nk_f32_t const rounded = rintf(clamped);
    nk_f32_t const reduced = clamped - rounded;
    nk_f32_t poly = 1.52527338e-5f;
    poly = fmaf(poly, reduced, 1.54035304e-4f);
    poly = fmaf(poly, reduced, 1.33335581e-3f);
    poly = fmaf(poly, reduced, 9.61812910e-3f);
    poly = fmaf(poly, reduced, 5.55041087e-2f);
    poly = fmaf(poly, reduced, 2.40226507e-1f);
    poly = fmaf(poly, reduced, 6.93147181e-1f);
    poly = fmaf(poly, reduced, 1.0f);
    *whole = (int)rounded;
    return poly;
}

/** Everything one SwiGLU launch shares, passed by value as the kernels' only argument. */
typedef struct {
    unsigned char const *gate;
    unsigned char const *up;
    unsigned char *y;
    nk_size_t rows;
    nk_size_t columns;
    nk_size_t gate_stride;
    nk_size_t up_stride;
    nk_size_t y_stride;
    nk_f32_t gate_scale;
    nk_f32_t output_scale;
} nk_each_swiglu_arguments_t;

/** Everything one element-wise scale, sum, blend or FMA shares, passed by value as the kernels'
 *  only argument, each verb reading the operands it takes. */
typedef struct {
    unsigned char const *a;
    unsigned char const *b;
    unsigned char const *c;
    void const *alpha;
    void const *beta;
    unsigned char *result;
    nk_size_t count;
} nk_each_elementwise_arguments_t;

/** Generates the kernel of the element-wise @p verb over @p operands inputs of @p input_type for
 *  @p isa_suffix, calling for every value the helper that the verb's own generator defines. Its
 *  chunk loop stays rolled, as unrolled copies cannot load before the stores they follow and only
 *  add registers, which cost the F64 kernels the occupancy that B300's FP64 pipe needs. */
#define nk_define_each_elementwise_kernel_simt_(verb, operands, input_type, accumulator_type, isa_suffix)         \
    static __global__ void __launch_bounds__(nk_each_threads_simt_k, 1)                                           \
        nk_each_##verb##_##input_type##_##isa_suffix##_kernel_(nk_each_elementwise_arguments_t arguments) {       \
        nk_##input_type##_t const *a = (nk_##input_type##_t const *)arguments.a;                                  \
        nk_##input_type##_t const *b = operands > 1 ? (nk_##input_type##_t const *)arguments.b : a;               \
        nk_##input_type##_t const *c = operands > 2 ? (nk_##input_type##_t const *)arguments.c : a;               \
        nk_##input_type##_t *result = (nk_##input_type##_t *)arguments.result;                                    \
        nk_##accumulator_type##_t const *alpha_address = (nk_##accumulator_type##_t const *)arguments.alpha;      \
        nk_##accumulator_type##_t const *beta_address = (nk_##accumulator_type##_t const *)arguments.beta;        \
        nk_##accumulator_type##_t const alpha = alpha_address ? *alpha_address : 0;                               \
        nk_##accumulator_type##_t const beta = beta_address ? *beta_address : 0;                                  \
        unsigned const chunk_values = 16 / sizeof(nk_##input_type##_t);                                           \
        nk_size_t const threads = (nk_size_t)gridDim.x * blockDim.x;                                              \
        nk_size_t const first = (nk_size_t)blockIdx.x * blockDim.x + threadIdx.x;                                 \
        int const aligned = !(((nk_size_t)a | (nk_size_t)b | (nk_size_t)c | (nk_size_t)result) & 15);             \
        nk_size_t const chunks = aligned ? arguments.count / chunk_values : 0;                                    \
        uint4 inputs[3], output;                                                                                  \
        nk_b128_vec_t const *const input_vectors = (nk_b128_vec_t const *)inputs;                                 \
        nk_b128_vec_t *const output_vector = (nk_b128_vec_t *)&output;                                            \
        uint4 const *a_chunks = (uint4 const *)a;                                                                 \
        uint4 const *b_chunks = (uint4 const *)b;                                                                 \
        uint4 const *c_chunks = (uint4 const *)c;                                                                 \
        uint4 *result_chunks = (uint4 *)result;                                                                   \
        _Pragma("unroll 1") for (nk_size_t chunk = first; chunk < chunks; chunk += threads) {                     \
            inputs[0] = a_chunks[chunk];                                                                          \
            inputs[1] = operands > 1 ? b_chunks[chunk] : inputs[0];                                               \
            inputs[2] = operands > 2 ? c_chunks[chunk] : inputs[0];                                               \
            _Pragma("unroll chunk_values") for (unsigned offset = 0; offset != chunk_values; ++offset)            \
                nk_each_##verb##_##input_type##_##isa_suffix##_value_(                                            \
                    input_vectors[0].input_type##s + offset, input_vectors[1].input_type##s + offset,             \
                    input_vectors[2].input_type##s + offset, alpha, beta, output_vector->input_type##s + offset); \
            result_chunks[chunk] = output;                                                                        \
        }                                                                                                         \
        for (nk_size_t index = chunks * chunk_values + first; index < arguments.count; index += threads)          \
            nk_each_##verb##_##input_type##_##isa_suffix##_value_(a + index, b + index, c + index, alpha, beta,   \
                                                                  result + index);                                \
    }

/** Generates SwiGLU of @p input_type for @p isa_suffix, launched through the host side of
 *  @p vendor, after @c nk_define_each_swiglu_ of the serial backend: the entry point, the kernel
 *  with one team per row, and the helper for every value. The helper multiplies SiLU of the scaled
 *  gate by the up value, unless @c up is NULL, and by the output scale. */
#define nk_define_each_swiglu_simt_(input_type, isa_suffix, vendor, load_and_convert, convert_and_store)               \
    NUMKONG_DEVICE void nk_each_swiglu_##input_type##_##isa_suffix##_value_(                                           \
        nk_##input_type##_t const *gate, nk_##input_type##_t const *up, nk_f32_t gate_scale, nk_f32_t output_scale,    \
        nk_##input_type##_t *y) {                                                                                      \
        nk_f32_t gate_value, up_value = 1.0f;                                                                          \
        load_and_convert(gate, &gate_value);                                                                           \
        if (up) load_and_convert(up, &up_value);                                                                       \
        nk_f32_t const result = nk_swiglu_scaled_##vendor##_(gate_value, gate_scale, up_value, output_scale);          \
        convert_and_store(&result, y);                                                                                 \
    }                                                                                                                  \
    static __global__ void __launch_bounds__(nk_each_threads_simt_k, 1)                                                \
        nk_each_swiglu_##input_type##_##isa_suffix##_kernel_(nk_each_swiglu_arguments_t arguments) {                   \
        unsigned const chunk_values = 16 / sizeof(nk_##input_type##_t),                                                \
                       lane = threadIdx.x % nk_each_team_lanes_simt_k;                                                 \
        nk_size_t const block_teams = blockDim.x / nk_each_team_lanes_simt_k, teams = gridDim.x * block_teams;         \
        nk_size_t const up_stride = arguments.up ? arguments.up_stride : 0;                                            \
        int const aligned = !(((nk_size_t)arguments.gate | arguments.gate_stride | (nk_size_t)arguments.up |           \
                               up_stride | (nk_size_t)arguments.y | arguments.y_stride) &                              \
                              15);                                                                                     \
        nk_size_t const chunks = aligned ? arguments.columns / chunk_values : 0;                                       \
        uint4 inputs[2], output;                                                                                       \
        nk_b128_vec_t const *const input_vectors = (nk_b128_vec_t const *)inputs;                                      \
        nk_b128_vec_t *const output_vector = (nk_b128_vec_t *)&output;                                                 \
        for (nk_size_t row = blockIdx.x * block_teams + threadIdx.x / nk_each_team_lanes_simt_k; row < arguments.rows; \
             row += teams) {                                                                                           \
            nk_byte_t const *gate_row = arguments.gate + row * arguments.gate_stride;                                  \
            nk_byte_t const *up_row = arguments.up ? arguments.up + row * arguments.up_stride : NUMKONG_NULL;          \
            nk_##input_type##_t const *gate = (nk_##input_type##_t const *)gate_row;                                   \
            nk_##input_type##_t const *up = (nk_##input_type##_t const *)up_row;                                       \
            nk_##input_type##_t *y = (nk_##input_type##_t *)(arguments.y + row * arguments.y_stride);                  \
            uint4 const *gate_chunks = (uint4 const *)gate;                                                            \
            uint4 const *up_chunks = (uint4 const *)up;                                                                \
            uint4 *y_chunks = (uint4 *)y;                                                                              \
            for (nk_size_t chunk = lane; chunk < chunks; chunk += nk_each_team_lanes_simt_k) {                         \
                inputs[0] = gate_chunks[chunk];                                                                        \
                if (up) inputs[1] = up_chunks[chunk];                                                                  \
                _Pragma("unroll chunk_values") for (unsigned offset = 0; offset != chunk_values; ++offset)             \
                    nk_each_swiglu_##input_type##_##isa_suffix##_value_(                                               \
                        input_vectors[0].input_type##s + offset,                                                       \
                        up ? input_vectors[1].input_type##s + offset : NUMKONG_NULL, arguments.gate_scale,             \
                        arguments.output_scale, output_vector->input_type##s + offset);                                \
                y_chunks[chunk] = output;                                                                              \
            }                                                                                                          \
            for (nk_size_t column = chunks * chunk_values + lane; column < arguments.columns;                          \
                 column += nk_each_team_lanes_simt_k)                                                                  \
                nk_each_swiglu_##input_type##_##isa_suffix##_value_(gate + column, up ? up + column : NUMKONG_NULL,    \
                                                                    arguments.gate_scale, arguments.output_scale,      \
                                                                    y + column);                                       \
        }                                                                                                              \
    }                                                                                                                  \
    NUMKONG_API nk_status_t nk_each_swiglu_##input_type##_##isa_suffix(                                                \
        nk_##input_type##_t const *gate, nk_##input_type##_t const *up, nk_##input_type##_t *y, nk_size_t rows,        \
        nk_size_t columns, nk_size_t gate_stride, nk_size_t up_stride, nk_size_t y_stride, nk_f32_t gate_scale,        \
        nk_f32_t output_scale, nk_stream_t stream) {                                                                   \
        return nk_each_swiglu_launch_##vendor##_((void const *)&nk_each_swiglu_##input_type##_##isa_suffix##_kernel_,  \
                                                 sizeof(nk_##input_type##_t), gate, up, y, rows, columns, gate_stride, \
                                                 up_stride, y_stride, gate_scale, output_scale, stream);               \
    }

/** Generates the element-wise sum of @p input_type for @p isa_suffix, after @c nk_define_each_sum_
 *  of the serial backend: the helper for every value, its kernel and the entry point. */
#define nk_define_each_sum_simt_(input_type, accumulator_type, isa_suffix, vendor, load_and_convert,                   \
                                 convert_and_store)                                                                    \
    NUMKONG_DEVICE void nk_each_sum_##input_type##_##isa_suffix##_value_(                                              \
        nk_##input_type##_t const *a, nk_##input_type##_t const *b, nk_##input_type##_t const *c,                      \
        nk_##accumulator_type##_t alpha, nk_##accumulator_type##_t beta, nk_##input_type##_t *result) {                \
        nk_##accumulator_type##_t a_value, b_value;                                                                    \
        nk_unused_(c), nk_unused_(alpha), nk_unused_(beta);                                                            \
        load_and_convert(a, &a_value), load_and_convert(b, &b_value);                                                  \
        nk_##accumulator_type##_t const sum = a_value + b_value;                                                       \
        convert_and_store(&sum, result);                                                                               \
    }                                                                                                                  \
    nk_define_each_elementwise_kernel_simt_(sum, 2, input_type, accumulator_type, isa_suffix)                          \
    NUMKONG_API nk_status_t nk_each_sum_##input_type##_##isa_suffix(nk_##input_type##_t const *a,                      \
                                                                    nk_##input_type##_t const *b, nk_size_t n,         \
                                                                    nk_##input_type##_t *result, nk_stream_t stream) { \
        return nk_each_elementwise_launch_##vendor##_(                                                                 \
            (void const *)&nk_each_sum_##input_type##_##isa_suffix##_kernel_, sizeof(nk_##input_type##_t), 1, a, b,    \
            NUMKONG_NULL, NUMKONG_NULL, NUMKONG_NULL, n, result, stream);                                              \
    }

/** Generates the element-wise scale of @p input_type, α · a + β, for @p isa_suffix, after
 *  @c nk_define_each_scale_ of the serial backend: the entry point, its kernel and the helper. */
#define nk_define_each_scale_simt_(input_type, accumulator_type, isa_suffix, vendor, load_and_convert,         \
                                   convert_and_store)                                                          \
    NUMKONG_DEVICE void nk_each_scale_##input_type##_##isa_suffix##_value_(                                    \
        nk_##input_type##_t const *a, nk_##input_type##_t const *b, nk_##input_type##_t const *c,              \
        nk_##accumulator_type##_t alpha, nk_##accumulator_type##_t beta, nk_##input_type##_t *result) {        \
        nk_##accumulator_type##_t a_value;                                                                     \
        nk_unused_(b), nk_unused_(c);                                                                          \
        load_and_convert(a, &a_value);                                                                         \
        nk_##accumulator_type##_t const scaled = alpha * a_value + beta;                                       \
        convert_and_store(&scaled, result);                                                                    \
    }                                                                                                          \
    nk_define_each_elementwise_kernel_simt_(scale, 1, input_type, accumulator_type, isa_suffix)                \
    NUMKONG_API nk_status_t nk_each_scale_##input_type##_##isa_suffix(                                         \
        nk_##input_type##_t const *a, nk_size_t n, nk_##accumulator_type##_t const *alpha,                     \
        nk_##accumulator_type##_t const *beta, nk_##input_type##_t *result, nk_stream_t stream) {              \
        return nk_each_elementwise_launch_##vendor##_(                                                         \
            (void const *)&nk_each_scale_##input_type##_##isa_suffix##_kernel_, sizeof(nk_##input_type##_t),   \
            sizeof(nk_##accumulator_type##_t), a, NUMKONG_NULL, NUMKONG_NULL, alpha, beta, n, result, stream); \
    }

/** Generates the element-wise blend of @p input_type, α · a + β · b, for @p isa_suffix, after
 *  @c nk_define_each_blend_ of the serial backend: the entry point, its kernel and the helper. */
#define nk_define_each_blend_simt_(input_type, accumulator_type, isa_suffix, vendor, load_and_convert,              \
                                   convert_and_store)                                                               \
    NUMKONG_DEVICE void nk_each_blend_##input_type##_##isa_suffix##_value_(                                         \
        nk_##input_type##_t const *a, nk_##input_type##_t const *b, nk_##input_type##_t const *c,                   \
        nk_##accumulator_type##_t alpha, nk_##accumulator_type##_t beta, nk_##input_type##_t *result) {             \
        nk_##accumulator_type##_t a_value, b_value;                                                                 \
        nk_unused_(c);                                                                                              \
        load_and_convert(a, &a_value), load_and_convert(b, &b_value);                                               \
        nk_##accumulator_type##_t const blended = a_value * alpha + b_value * beta;                                 \
        convert_and_store(&blended, result);                                                                        \
    }                                                                                                               \
    nk_define_each_elementwise_kernel_simt_(blend, 2, input_type, accumulator_type, isa_suffix)                     \
    NUMKONG_API nk_status_t nk_each_blend_##input_type##_##isa_suffix(                                              \
        nk_##input_type##_t const *a, nk_##input_type##_t const *b, nk_size_t n,                                    \
        nk_##accumulator_type##_t const *alpha, nk_##accumulator_type##_t const *beta, nk_##input_type##_t *result, \
        nk_stream_t stream) {                                                                                       \
        return nk_each_elementwise_launch_##vendor##_(                                                              \
            (void const *)&nk_each_blend_##input_type##_##isa_suffix##_kernel_, sizeof(nk_##input_type##_t),        \
            sizeof(nk_##accumulator_type##_t), a, b, NUMKONG_NULL, alpha, beta, n, result, stream);                 \
    }

/** Generates the element-wise FMA of @p input_type, α · a · b + β · c, for @p isa_suffix, after
 *  @c nk_define_each_fma_ of the serial backend: the entry point, its kernel and the helper. */
#define nk_define_each_fma_simt_(input_type, accumulator_type, isa_suffix, vendor, load_and_convert,                \
                                 convert_and_store)                                                                 \
    NUMKONG_DEVICE void nk_each_fma_##input_type##_##isa_suffix##_value_(                                           \
        nk_##input_type##_t const *a, nk_##input_type##_t const *b, nk_##input_type##_t const *c,                   \
        nk_##accumulator_type##_t alpha, nk_##accumulator_type##_t beta, nk_##input_type##_t *result) {             \
        nk_##accumulator_type##_t a_value, b_value, c_value;                                                        \
        load_and_convert(a, &a_value), load_and_convert(b, &b_value), load_and_convert(c, &c_value);                \
        nk_##accumulator_type##_t const fused = a_value * b_value * alpha + c_value * beta;                         \
        convert_and_store(&fused, result);                                                                          \
    }                                                                                                               \
    nk_define_each_elementwise_kernel_simt_(fma, 3, input_type, accumulator_type, isa_suffix)                       \
    NUMKONG_API nk_status_t nk_each_fma_##input_type##_##isa_suffix(                                                \
        nk_##input_type##_t const *a, nk_##input_type##_t const *b, nk_##input_type##_t const *c, nk_size_t n,      \
        nk_##accumulator_type##_t const *alpha, nk_##accumulator_type##_t const *beta, nk_##input_type##_t *result, \
        nk_stream_t stream) {                                                                                       \
        return nk_each_elementwise_launch_##vendor##_(                                                              \
            (void const *)&nk_each_fma_##input_type##_##isa_suffix##_kernel_, sizeof(nk_##input_type##_t),          \
            sizeof(nk_##accumulator_type##_t), a, b, c, alpha, beta, n, result, stream);                            \
    }

/** Generates the saturating element-wise sum of 64-bit @p input_type for @p isa_suffix, launched
 *  through the host side of @p vendor, as no wider accumulator holds the sums. */
#define nk_define_each_sum_saturating_simt_(input_type, isa_suffix, vendor)                                            \
    static __global__ void __launch_bounds__(nk_each_threads_simt_k, 1)                                                \
        nk_each_sum_##input_type##_##isa_suffix##_kernel_(nk_each_elementwise_arguments_t arguments) {                 \
        nk_##input_type##_t const *a = (nk_##input_type##_t const *)arguments.a,                                       \
                                  *b = (nk_##input_type##_t const *)arguments.b;                                       \
        nk_size_t const stride = (nk_size_t)gridDim.x * blockDim.x;                                                    \
        nk_##input_type##_t *result = (nk_##input_type##_t *)arguments.result;                                         \
        for (nk_size_t cell = (nk_size_t)blockIdx.x * blockDim.x + threadIdx.x; cell < arguments.count;                \
             cell += stride)                                                                                           \
            result[cell] = nk_saturating_add_##input_type##_serial_(a[cell], b[cell]);                                 \
    }                                                                                                                  \
    NUMKONG_API nk_status_t nk_each_sum_##input_type##_##isa_suffix(nk_##input_type##_t const *a,                      \
                                                                    nk_##input_type##_t const *b, nk_size_t n,         \
                                                                    nk_##input_type##_t *result, nk_stream_t stream) { \
        return nk_each_elementwise_launch_##vendor##_(                                                                 \
            (void const *)&nk_each_sum_##input_type##_##isa_suffix##_kernel_, sizeof(nk_##input_type##_t), 1, a, b,    \
            NUMKONG_NULL, NUMKONG_NULL, NUMKONG_NULL, n, result, stream);                                              \
    }

/** Generates the element-wise sum, scale, blend and FMA of @p complex_type, with @p real_type
 *  parts, for @p isa_suffix, launched through the host side of @p vendor. The sum runs the
 *  @p real_type kernel over twice the values, and the rest multiply as complex numbers. */
#define nk_define_each_complex_simt_(complex_type, real_type, isa_suffix, vendor)                                      \
    NUMKONG_API nk_status_t nk_each_sum_##complex_type##_##isa_suffix(                                                 \
        nk_##complex_type##_t const *a, nk_##complex_type##_t const *b, nk_size_t n, nk_##complex_type##_t *result,    \
        nk_stream_t stream) {                                                                                          \
        return nk_each_elementwise_launch_##vendor##_((void const *)&nk_each_sum_##real_type##_##isa_suffix##_kernel_, \
                                                      sizeof(nk_##real_type##_t), 1, a, b, NUMKONG_NULL, NUMKONG_NULL, \
                                                      NUMKONG_NULL, 2 * n, result, stream);                            \
    }                                                                                                                  \
    static __global__ void __launch_bounds__(nk_each_threads_simt_k, 1)                                                \
        nk_each_scale_##complex_type##_##isa_suffix##_kernel_(nk_each_elementwise_arguments_t arguments) {             \
        nk_##complex_type##_t const *a = (nk_##complex_type##_t const *)arguments.a,                                   \
                                    *alpha = (nk_##complex_type##_t const *)arguments.alpha;                           \
        nk_##complex_type##_t const *beta = (nk_##complex_type##_t const *)arguments.beta;                             \
        nk_##complex_type##_t *result = (nk_##complex_type##_t *)arguments.result;                                     \
        nk_##real_type##_t alpha_real = alpha->real, alpha_imag = alpha->imag;                                         \
        nk_##real_type##_t beta_real = beta->real, beta_imag = beta->imag;                                             \
        nk_size_t const stride = (nk_size_t)gridDim.x * blockDim.x;                                                    \
        for (nk_size_t i = (nk_size_t)blockIdx.x * blockDim.x + threadIdx.x; i < arguments.count; i += stride) {       \
            nk_##real_type##_t a_real = a[i].real, a_imag = a[i].imag;                                                 \
            result[i].real = alpha_real * a_real - alpha_imag * a_imag + beta_real;                                    \
            result[i].imag = alpha_real * a_imag + alpha_imag * a_real + beta_imag;                                    \
        }                                                                                                              \
    }                                                                                                                  \
    NUMKONG_API nk_status_t nk_each_scale_##complex_type##_##isa_suffix(                                               \
        nk_##complex_type##_t const *a, nk_size_t n, nk_##complex_type##_t const *alpha,                               \
        nk_##complex_type##_t const *beta, nk_##complex_type##_t *result, nk_stream_t stream) {                        \
        return nk_each_elementwise_launch_##vendor##_(                                                                 \
            (void const *)&nk_each_scale_##complex_type##_##isa_suffix##_kernel_, sizeof(nk_##real_type##_t),          \
            sizeof(nk_##real_type##_t), a, NUMKONG_NULL, NUMKONG_NULL, alpha, beta, n, result, stream);                \
    }                                                                                                                  \
    static __global__ void __launch_bounds__(nk_each_threads_simt_k, 1)                                                \
        nk_each_blend_##complex_type##_##isa_suffix##_kernel_(nk_each_elementwise_arguments_t arguments) {             \
        nk_##complex_type##_t const *a = (nk_##complex_type##_t const *)arguments.a,                                   \
                                    *b = (nk_##complex_type##_t const *)arguments.b;                                   \
        nk_##complex_type##_t const *alpha = (nk_##complex_type##_t const *)arguments.alpha,                           \
                                    *beta = (nk_##complex_type##_t const *)arguments.beta;                             \
        nk_##complex_type##_t *result = (nk_##complex_type##_t *)arguments.result;                                     \
        nk_##real_type##_t alpha_real = alpha->real, alpha_imag = alpha->imag;                                         \
        nk_##real_type##_t beta_real = beta->real, beta_imag = beta->imag;                                             \
        nk_size_t const stride = (nk_size_t)gridDim.x * blockDim.x;                                                    \
        for (nk_size_t i = (nk_size_t)blockIdx.x * blockDim.x + threadIdx.x; i < arguments.count; i += stride) {       \
            nk_##real_type##_t a_real = a[i].real, a_imag = a[i].imag;                                                 \
            nk_##real_type##_t b_real = b[i].real, b_imag = b[i].imag;                                                 \
            nk_##real_type##_t alpha_a_real = alpha_real * a_real - alpha_imag * a_imag;                               \
            nk_##real_type##_t alpha_a_imag = alpha_real * a_imag + alpha_imag * a_real;                               \
            nk_##real_type##_t beta_b_real = beta_real * b_real - beta_imag * b_imag;                                  \
            nk_##real_type##_t beta_b_imag = beta_real * b_imag + beta_imag * b_real;                                  \
            result[i].real = alpha_a_real + beta_b_real;                                                               \
            result[i].imag = alpha_a_imag + beta_b_imag;                                                               \
        }                                                                                                              \
    }                                                                                                                  \
    NUMKONG_API nk_status_t nk_each_blend_##complex_type##_##isa_suffix(                                               \
        nk_##complex_type##_t const *a, nk_##complex_type##_t const *b, nk_size_t n,                                   \
        nk_##complex_type##_t const *alpha, nk_##complex_type##_t const *beta, nk_##complex_type##_t *result,          \
        nk_stream_t stream) {                                                                                          \
        return nk_each_elementwise_launch_##vendor##_(                                                                 \
            (void const *)&nk_each_blend_##complex_type##_##isa_suffix##_kernel_, sizeof(nk_##real_type##_t),          \
            sizeof(nk_##real_type##_t), a, b, NUMKONG_NULL, alpha, beta, n, result, stream);                           \
    }                                                                                                                  \
    static __global__ void __launch_bounds__(nk_each_threads_simt_k, 1)                                                \
        nk_each_fma_##complex_type##_##isa_suffix##_kernel_(nk_each_elementwise_arguments_t arguments) {               \
        nk_##complex_type##_t const *a = (nk_##complex_type##_t const *)arguments.a,                                   \
                                    *b = (nk_##complex_type##_t const *)arguments.b;                                   \
        nk_##complex_type##_t const *c = (nk_##complex_type##_t const *)arguments.c;                                   \
        nk_##complex_type##_t const *alpha = (nk_##complex_type##_t const *)arguments.alpha,                           \
                                    *beta = (nk_##complex_type##_t const *)arguments.beta;                             \
        nk_##complex_type##_t *result = (nk_##complex_type##_t *)arguments.result;                                     \
        nk_##real_type##_t alpha_real = alpha->real, alpha_imag = alpha->imag;                                         \
        nk_##real_type##_t beta_real = beta->real, beta_imag = beta->imag;                                             \
        nk_size_t const stride = (nk_size_t)gridDim.x * blockDim.x;                                                    \
        for (nk_size_t i = (nk_size_t)blockIdx.x * blockDim.x + threadIdx.x; i < arguments.count; i += stride) {       \
            nk_##real_type##_t a_real = a[i].real, a_imag = a[i].imag;                                                 \
            nk_##real_type##_t b_real = b[i].real, b_imag = b[i].imag;                                                 \
            nk_##real_type##_t c_real = c[i].real, c_imag = c[i].imag;                                                 \
            nk_##real_type##_t product_real = a_real * b_real - a_imag * b_imag;                                       \
            nk_##real_type##_t product_imag = a_real * b_imag + a_imag * b_real;                                       \
            nk_##real_type##_t alpha_product_real = alpha_real * product_real - alpha_imag * product_imag;             \
            nk_##real_type##_t alpha_product_imag = alpha_real * product_imag + alpha_imag * product_real;             \
            nk_##real_type##_t beta_c_real = beta_real * c_real - beta_imag * c_imag;                                  \
            nk_##real_type##_t beta_c_imag = beta_real * c_imag + beta_imag * c_real;                                  \
            result[i].real = alpha_product_real + beta_c_real;                                                         \
            result[i].imag = alpha_product_imag + beta_c_imag;                                                         \
        }                                                                                                              \
    }                                                                                                                  \
    NUMKONG_API nk_status_t nk_each_fma_##complex_type##_##isa_suffix(                                                 \
        nk_##complex_type##_t const *a, nk_##complex_type##_t const *b, nk_##complex_type##_t const *c, nk_size_t n,   \
        nk_##complex_type##_t const *alpha, nk_##complex_type##_t const *beta, nk_##complex_type##_t *result,          \
        nk_stream_t stream) {                                                                                          \
        return nk_each_elementwise_launch_##vendor##_(                                                                 \
            (void const *)&nk_each_fma_##complex_type##_##isa_suffix##_kernel_, sizeof(nk_##real_type##_t),            \
            sizeof(nk_##real_type##_t), a, b, c, alpha, beta, n, result, stream);                                      \
    }

/** The unit @p scale and the F32 inverse RMS @p factor of @p count values from the merged F32 sum
 *  of their squares, all in F32, the inverse from the vendor's @c rsqrtf. */
NUMKONG_DEVICE void nk_each_inverse_rms_f32_simt_(nk_f32_t sum, nk_size_t count, nk_f32_t epsilon, nk_f32_t *scale,
                                                  nk_f32_t *factor) {
    *scale = 1.0f, *factor = rsqrtf(sum / (nk_f32_t)count + epsilon);
}

/** The unit @p scale and the F32 inverse RMS @p factor of @p count 32-bit integers from the merged
 *  F32 sum of their squares, whose mean divides in F32 before adding @p epsilon. */
NUMKONG_DEVICE void nk_each_inverse_rms_integer_simt_(nk_f32_t sum, nk_size_t count, nk_f32_t epsilon, nk_f32_t *scale,
                                                      nk_f32_t *factor) {
    nk_f32_t const mean_square = sum / (nk_f32_t)count;
    *scale = 1.0f, *factor = 1.0f / sqrtf(mean_square + epsilon);
}

/** The unit @p scale and the F64 inverse RMS @p factor of @p count values from the merged F64 sum
 *  of their squares, all in F64. */
NUMKONG_DEVICE void nk_each_inverse_rms_f64_simt_(nk_f64_t sum, nk_size_t count, nk_f32_t epsilon, nk_f64_t *scale,
                                                  nk_f64_t *factor) {
    *scale = 1.0, *factor = 1.0 / sqrt(sum / (nk_f64_t)count + (nk_f64_t)epsilon);
}

/** The F64 inverse RMS of @p count F32 values, from the merged F64 sum of their squares, as a power
 *  of two @p scale and the F32 @p factor rounded from the rest within 2⁶⁴ of one, which F32 values
 *  multiply by without leaving the F32 range, like @c nk_each_prescale_f32_serial_. */
NUMKONG_DEVICE void nk_each_inverse_rms_f64_to_f32_simt_(nk_f64_t sum, nk_size_t count, nk_f32_t epsilon,
                                                         nk_f32_t *scale, nk_f32_t *factor) {
    nk_f64_t unit, inverse_rms;
    nk_each_inverse_rms_f64_simt_(sum, count, epsilon, &unit, &inverse_rms);
    nk_u64_t const bits = (nk_u64_t)__double_as_longlong(inverse_rms);
    int const exponent = (int)((bits >> 52) & 0x7FFu) - 1023;
    int const shift = exponent > 64 ? exponent - 64 : exponent < -64 ? exponent + 64 : 0;
    nk_f64_t const power = __longlong_as_double((long long)((nk_u64_t)(1023 + shift) << 52));
    nk_f64_t const remainder = __longlong_as_double((long long)((nk_u64_t)(1023 - shift) << 52));
    *scale = (nk_f32_t)power, *factor = (nk_f32_t)(inverse_rms * remainder);
}

/** Generates the device bodies of @p verb for @p isa_suffix, an RMSNorm of @p input_type vectors
 *  into @p output_type ones after @c nk_define_each_rmsnorm_ of the serial backend: the helper that
 *  normalizes one chunk out of its 16-byte @c pieces, and the body that normalizes every vector of
 *  a launch, one block per vector, which @c nk_define_each_rmsnorm_kernel_simt_ launches.
 *  Squares sum in @p reduction_type, rounded and shuffled through the primitives of @p vendor,
 *  @c cuda or @c rocm, the @p inverse_rms helper turns them into a scale and a factor of
 *  @p element_type, and every value scales in that @p element_type. F64 vectors whose sum of
 *  squares leaves @c [2⁻⁹⁶⁸,2⁹⁶⁸] sum again scaled by the power of two of their largest
 *  magnitude, as @c nk_each_inverse_rms_f64_serial_ does. */
#define nk_define_each_rmsnorm_simt_(verb, input_type, output_type, reduction_type, element_type, inverse_rms,         \
                                     isa_suffix, vendor, load_and_convert, convert_and_store)                          \
    NUMKONG_DEVICE void nk_each_##verb##_##output_type##_##isa_suffix##_chunk_(                                        \
        nk_b128_vec_t const *pieces, nk_f32_t const *gamma, nk_##element_type##_t scale, nk_##element_type##_t factor, \
        nk_##output_type##_t *y) {                                                                                     \
        unsigned const piece_values = 16 / sizeof(nk_##input_type##_t);                                                \
        unsigned const chunk_values = 16 / sizeof(nk_##output_type##_t) < piece_values                                 \
                                          ? piece_values                                                               \
                                          : 16 / sizeof(nk_##output_type##_t);                                         \
        uint4 gains[4], normalized;                                                                                    \
        nk_b128_vec_t const *const gain_vectors = (nk_b128_vec_t const *)gains;                                        \
        nk_##output_type##_t *const outputs = ((nk_b128_vec_t *)&normalized)->output_type##s;                          \
        nk_##element_type##_t value, result;                                                                           \
        uint4 const *gamma_chunks = (uint4 const *)gamma;                                                              \
        if (gamma) {                                                                                                   \
            _Pragma("unroll chunk_values / 4") for (unsigned quad = 0; quad != chunk_values / 4; ++quad)               \
                gains[quad] = gamma_chunks[quad];                                                                      \
        }                                                                                                              \
        _Pragma("unroll chunk_values") for (unsigned offset = 0; offset != chunk_values; ++offset) {                   \
            load_and_convert(pieces[offset / piece_values].input_type##s + offset % piece_values, &value);             \
            result = value * scale * factor * (gamma ? gain_vectors[offset / 4].f32s[offset % 4] : 1.0f);              \
            convert_and_store(&result, outputs + offset);                                                              \
        }                                                                                                              \
        *(uint4 *)y = normalized;                                                                                      \
    }                                                                                                                  \
    NUMKONG_DEVICE void nk_each_##verb##_##output_type##_##isa_suffix##_vectors_(                                      \
        nk_each_rmsnorm_arguments_t arguments) {                                                                       \
        __shared__ nk_##reduction_type##_t partials[nk_each_threads_simt_k / nk_each_team_lanes_simt_k];               \
        unsigned const piece_values = 16 / sizeof(nk_##input_type##_t);                                                \
        unsigned const chunk_values = 16 / sizeof(nk_##output_type##_t) < piece_values                                 \
                                          ? piece_values                                                               \
                                          : 16 / sizeof(nk_##output_type##_t);                                         \
        unsigned const chunk_pieces = chunk_values / piece_values;                                                     \
        unsigned const kept_chunks = nk_each_kept_pieces_simt_k / chunk_pieces;                                        \
        unsigned const teams = blockDim.x / nk_each_team_lanes_simt_k;                                                 \
        nk_f32_t const *gamma = arguments.gamma;                                                                       \
        int const aligned = arguments.columns % chunk_values == 0 &&                                                   \
                            !(((nk_size_t)arguments.x | arguments.x_stride | (nk_size_t)arguments.y |                  \
                               arguments.y_stride | (nk_size_t)gamma) &                                                \
                              15);                                                                                     \
        nk_size_t const chunks = aligned ? arguments.columns / chunk_values : 0;                                       \
        nk_b128_vec_t kept[nk_each_kept_pieces_simt_k], loaded[4];                                                     \
        for (nk_size_t vector = blockIdx.x; vector < arguments.vectors; vector += gridDim.x) {                         \
            nk_size_t const row = vector / arguments.groups, first = vector % arguments.groups * arguments.columns;    \
            nk_##input_type##_t const *x = (nk_##input_type##_t const *)(arguments.x + row * arguments.x_stride) +     \
                                           first;                                                                      \
            nk_##output_type##_t *y = (nk_##output_type##_t *)(arguments.y + row * arguments.y_stride) + first;        \
            nk_##reduction_type##_t sum = 0;                                                                           \
            nk_##element_type##_t value;                                                                               \
            _Pragma("unroll nk_each_kept_pieces_simt_k") for (unsigned piece = 0; piece != nk_each_kept_pieces_simt_k; \
                                                              ++piece) {                                               \
                nk_size_t const chunk = threadIdx.x + piece / chunk_pieces * blockDim.x;                               \
                if (chunk >= chunks) continue;                                                                         \
                uint4 const bits = *(uint4 const *)(x + chunk * chunk_values + piece % chunk_pieces * piece_values);   \
                nk_b128_vec_t const vector = {.u32s = {bits.x, bits.y, bits.z, bits.w}};                               \
                kept[piece] = vector;                                                                                  \
            }                                                                                                          \
            _Pragma("unroll nk_each_kept_pieces_simt_k") for (unsigned piece = 0; piece != nk_each_kept_pieces_simt_k; \
                                                              ++piece) {                                               \
                if (threadIdx.x + piece / chunk_pieces * blockDim.x >= chunks) continue;                               \
                _Pragma("unroll piece_values") for (unsigned offset = 0; offset != piece_values; ++offset) {           \
                    load_and_convert(kept[piece].input_type##s + offset, &value);                                      \
                    sum += nk_##reduction_type##_mul_rn_##vendor##_(value, value);                                     \
                }                                                                                                      \
            }                                                                                                          \
            for (nk_size_t chunk = threadIdx.x + kept_chunks * blockDim.x; chunk < chunks; chunk += blockDim.x)        \
                _Pragma("unroll chunk_pieces") for (unsigned piece = 0; piece != chunk_pieces; ++piece) {              \
                    uint4 const bits = *(uint4 const *)(x + chunk * chunk_values + piece * piece_values);              \
                    nk_b128_vec_t const vector = {.u32s = {bits.x, bits.y, bits.z, bits.w}};                           \
                    loaded[0] = vector;                                                                                \
                    _Pragma("unroll piece_values") for (unsigned offset = 0; offset != piece_values; ++offset) {       \
                        load_and_convert(loaded[0].input_type##s + offset, &value);                                    \
                        sum += nk_##reduction_type##_mul_rn_##vendor##_(value, value);                                 \
                    }                                                                                                  \
                }                                                                                                      \
            for (nk_size_t column = chunks * chunk_values + threadIdx.x; column < arguments.columns;                   \
                 column += blockDim.x) {                                                                               \
                load_and_convert(x + column, &value);                                                                  \
                sum += nk_##reduction_type##_mul_rn_##vendor##_(value, value);                                         \
            }                                                                                                          \
            for (unsigned offset = nk_each_team_lanes_simt_k / 2; offset; offset >>= 1)                                \
                sum += nk_shuffle_xor_##reduction_type##_##vendor##_(sum, offset);                                     \
            if (teams > 1) {                                                                                           \
                if (threadIdx.x % nk_each_team_lanes_simt_k == 0)                                                      \
                    partials[threadIdx.x / nk_each_team_lanes_simt_k] = sum;                                           \
                __syncthreads();                                                                                       \
                sum = partials[0];                                                                                     \
                for (unsigned team = 1; team < teams; ++team) sum += partials[team];                                   \
                __syncthreads();                                                                                       \
            }                                                                                                          \
            nk_##element_type##_t scale, factor;                                                                       \
            inverse_rms(sum, arguments.columns, arguments.epsilon, &scale, &factor);                                   \
            if (sizeof(nk_##input_type##_t) == 8 && sum == sum &&                                                      \
                !(sum >= (nk_##reduction_type##_t)0x1p-968 && sum <= (nk_##reduction_type##_t)0x1p968)) {              \
                nk_##reduction_type##_t largest = 0, scaled_sum = 0;                                                   \
                for (nk_size_t column = threadIdx.x; column < arguments.columns; column += blockDim.x) {               \
                    load_and_convert(x + column, &value);                                                              \
                    largest = fmax(largest, fabs((nk_##reduction_type##_t)value));                                     \
                }                                                                                                      \
                for (unsigned offset = nk_each_team_lanes_simt_k / 2; offset; offset >>= 1)                            \
                    largest = fmax(largest, nk_shuffle_xor_##reduction_type##_##vendor##_(largest, offset));           \
                if (teams > 1) {                                                                                       \
                    if (threadIdx.x % nk_each_team_lanes_simt_k == 0)                                                  \
                        partials[threadIdx.x / nk_each_team_lanes_simt_k] = largest;                                   \
                    __syncthreads();                                                                                   \
                    largest = partials[0];                                                                             \
                    for (unsigned team = 1; team < teams; ++team) largest = fmax(largest, partials[team]);             \
                    __syncthreads();                                                                                   \
                }                                                                                                      \
                if (largest != 0 && largest != (nk_##reduction_type##_t)NUMKONG_F64_INF) {                             \
                    int exponent = (int)(((nk_u64_t)__double_as_longlong(largest) >> 52) & 0x7FFu) - 1023;             \
                    exponent = exponent < -1022 ? -1022 : exponent > 1022 ? 1022 : exponent;                           \
                    nk_##reduction_type##_t const power = __longlong_as_double(                                        \
                        (long long)((nk_u64_t)(1023 - exponent) << 52));                                               \
                    for (nk_size_t column = threadIdx.x; column < arguments.columns; column += blockDim.x) {           \
                        load_and_convert(x + column, &value);                                                          \
                        nk_##reduction_type##_t const scaled = (nk_##reduction_type##_t)value * power;                 \
                        scaled_sum += nk_##reduction_type##_mul_rn_##vendor##_(scaled, scaled);                        \
                    }                                                                                                  \
                    for (unsigned offset = nk_each_team_lanes_simt_k / 2; offset; offset >>= 1)                        \
                        scaled_sum += nk_shuffle_xor_##reduction_type##_##vendor##_(scaled_sum, offset);               \
                    if (teams > 1) {                                                                                   \
                        if (threadIdx.x % nk_each_team_lanes_simt_k == 0)                                              \
                            partials[threadIdx.x / nk_each_team_lanes_simt_k] = scaled_sum;                            \
                        __syncthreads();                                                                               \
                        scaled_sum = partials[0];                                                                      \
                        for (unsigned team = 1; team < teams; ++team) scaled_sum += partials[team];                    \
                        __syncthreads();                                                                               \
                    }                                                                                                  \
                    nk_##reduction_type##_t const scaled_epsilon = (nk_##reduction_type##_t)arguments.epsilon *        \
                                                                   power * power;                                      \
                    scale = 1;                                                                                         \
                    factor =                                                                                           \
                        scaled_epsilon == (nk_##reduction_type##_t)NUMKONG_F64_INF                                     \
                            ? 1 / sqrt((nk_##reduction_type##_t)arguments.epsilon)                                     \
                            : 1 / sqrt(scaled_sum / (nk_##reduction_type##_t)arguments.columns + scaled_epsilon) *     \
                                  power;                                                                               \
                }                                                                                                      \
            }                                                                                                          \
            _Pragma("unroll kept_chunks") for (unsigned slot = 0; slot != kept_chunks; ++slot) {                       \
                nk_size_t const chunk = threadIdx.x + slot * blockDim.x;                                               \
                if (chunk >= chunks) continue;                                                                         \
                nk_each_##verb##_##output_type##_##isa_suffix##_chunk_(                                                \
                    kept + slot * chunk_pieces, gamma ? gamma + chunk * chunk_values : NUMKONG_NULL, scale, factor,    \
                    y + chunk * chunk_values);                                                                         \
            }                                                                                                          \
            for (nk_size_t chunk = threadIdx.x + kept_chunks * blockDim.x; chunk < chunks; chunk += blockDim.x) {      \
                _Pragma("unroll chunk_pieces") for (unsigned piece = 0; piece != chunk_pieces; ++piece) {              \
                    uint4 const bits = *(uint4 const *)(x + chunk * chunk_values + piece * piece_values);              \
                    nk_b128_vec_t const vector = {.u32s = {bits.x, bits.y, bits.z, bits.w}};                           \
                    loaded[piece] = vector;                                                                            \
                }                                                                                                      \
                nk_each_##verb##_##output_type##_##isa_suffix##_chunk_(                                                \
                    loaded, gamma ? gamma + chunk * chunk_values : NUMKONG_NULL, scale, factor,                        \
                    y + chunk * chunk_values);                                                                         \
            }                                                                                                          \
            for (nk_size_t column = chunks * chunk_values + threadIdx.x; column < arguments.columns;                   \
                 column += blockDim.x) {                                                                               \
                load_and_convert(x + column, &value);                                                                  \
                nk_##element_type##_t const result = value * scale * factor * (gamma ? gamma[column] : 1.0f);          \
                convert_and_store(&result, y + column);                                                                \
            }                                                                                                          \
        }                                                                                                              \
    }

/** Generates the kernel of @p verb for @p isa_suffix over the body @c nk_define_each_rmsnorm_simt_
 *  defines, and the entry point that launches it through the host side of @p vendor. */
#define nk_define_each_rmsnorm_kernel_simt_(verb, input_type, output_type, isa_suffix, vendor)                      \
    static __global__ void __launch_bounds__(nk_each_threads_simt_k, 1)                                             \
        nk_each_##verb##_##output_type##_##isa_suffix##_kernel_(nk_each_rmsnorm_arguments_t arguments) {            \
        nk_each_##verb##_##output_type##_##isa_suffix##_vectors_(arguments);                                        \
    }                                                                                                               \
    NUMKONG_API nk_status_t nk_each_##verb##_##output_type##_##isa_suffix(                                          \
        nk_##input_type##_t const *x, nk_f32_t const *gamma, nk_##output_type##_t *y, nk_size_t rows,               \
        nk_size_t groups, nk_size_t columns, nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,              \
        nk_stream_t stream) {                                                                                       \
        return nk_each_rmsnorm_launch_##vendor##_(                                                                  \
            (void const *)&nk_each_##verb##_##output_type##_##isa_suffix##_kernel_, sizeof(nk_##input_type##_t),    \
            sizeof(nk_##output_type##_t), x, gamma, y, rows, groups, columns, x_stride, y_stride, epsilon, stream); \
    }

/** Generates the device body of RMSCast from F32 into the block-scaled @p output_type for
 *  @p isa_suffix, the sibling of @c nk_define_each_rmsnorm_simt_ that stores per block, not per
 *  element: one block of threads per vector sums its squares through the primitives of @p vendor,
 *  and each thread normalizes whole blocks of the output, encoding each through the block-scaled
 *  chunk encoder of @p vendor . */
#define nk_define_each_rmscast_block_scaled_simt_(output_type, isa_suffix, vendor)                                     \
    NUMKONG_DEVICE void nk_each_rmscast_##output_type##_##isa_suffix##_vectors_(                                       \
        nk_each_rmsnorm_arguments_t arguments) {                                                                       \
        __shared__ nk_f32_t partials[nk_each_threads_simt_k / nk_each_team_lanes_simt_k];                              \
        nk_block_scaled_format_t const format = nk_block_scaled_format_of_dtype(nk_##output_type##_k);                 \
        unsigned const teams = blockDim.x / nk_each_team_lanes_simt_k;                                                 \
        nk_size_t const blocks = arguments.columns / format.block_size;                                                \
        nk_f32_t normalized[32];                                                                                       \
        nk_cast_block_scaled_arguments_t encoding;                                                                     \
        encoding.from = (nk_byte_t const *)normalized, encoding.from_scales = NUMKONG_NULL;                            \
        encoding.from_tensor_scale = NUMKONG_NULL, encoding.to_tensor_scale = arguments.y_tensor_scale;                \
        encoding.count = format.block_size, encoding.chunks = 1, encoding.phase = nk_cast_block_scaled_chunks_k;       \
        encoding.from_dtype = nk_f32_k, encoding.from_scale_dtype = nk_dtype_unknown_k, encoding.from_block = 1;       \
        encoding.to_dtype = format.element_dtype, encoding.to_scale_dtype = format.scale_dtype;                        \
        encoding.to_block = (unsigned)format.block_size;                                                               \
        for (nk_size_t vector = blockIdx.x; vector < arguments.vectors; vector += gridDim.x) {                         \
            nk_size_t const row = vector / arguments.groups, first = vector % arguments.groups * arguments.columns;    \
            nk_f32_t const *x = (nk_f32_t const *)(arguments.x + row * arguments.x_stride) + first;                    \
            nk_f32_t sum = 0;                                                                                          \
            for (nk_size_t column = threadIdx.x; column < arguments.columns; column += blockDim.x)                     \
                sum += nk_f32_mul_rn_##vendor##_(x[column], x[column]);                                                \
            for (unsigned offset = nk_each_team_lanes_simt_k / 2; offset; offset >>= 1)                                \
                sum += nk_shuffle_xor_f32_##vendor##_(sum, offset);                                                    \
            if (teams > 1) {                                                                                           \
                if (threadIdx.x % nk_each_team_lanes_simt_k == 0)                                                      \
                    partials[threadIdx.x / nk_each_team_lanes_simt_k] = sum;                                           \
                __syncthreads();                                                                                       \
                sum = partials[0];                                                                                     \
                for (unsigned team = 1; team < teams; ++team) sum += partials[team];                                   \
                __syncthreads();                                                                                       \
            }                                                                                                          \
            nk_f32_t scale, factor;                                                                                    \
            nk_each_inverse_rms_f32_simt_(sum, arguments.columns, arguments.epsilon, &scale, &factor);                 \
            for (nk_size_t block = threadIdx.x; block < blocks; block += blockDim.x) {                                 \
                nk_size_t const column = block * format.block_size, value = first + column;                            \
                for (unsigned offset = 0; offset != format.block_size; ++offset)                                       \
                    normalized[offset] = x[column + offset] * scale * factor *                                         \
                                         (arguments.gamma ? arguments.gamma[column + offset] : 1.0f);                  \
                encoding.to = arguments.y + row * arguments.y_stride +                                                 \
                              value * nk_dtype_bits(format.element_dtype) / NUMKONG_BITS_PER_BYTE;                     \
                encoding.to_scales = arguments.y_scales + row * arguments.y_scales_stride + value / format.block_size; \
                nk_cast_block_scaled_chunk_simt_(&encoding, 0);                                                        \
            }                                                                                                          \
        }                                                                                                              \
    }

/** Generates the kernel over the body @c nk_define_each_rmscast_block_scaled_simt_ defines, and the
 *  entry point that launches it through the host side of @p vendor, reading the block scales and
 *  @p tensor_scale, a field of @c y or NULL, off the reference it takes and striding rows of scales
 *  as the planar layout does. */
#define nk_define_each_rmscast_block_scaled_kernel_simt_(output_type, isa_suffix, vendor, tensor_scale)                \
    static __global__ void __launch_bounds__(nk_each_threads_simt_k, 1)                                                \
        nk_each_rmscast_##output_type##_##isa_suffix##_kernel_(nk_each_rmsnorm_arguments_t arguments) {                \
        nk_each_rmscast_##output_type##_##isa_suffix##_vectors_(arguments);                                            \
    }                                                                                                                  \
    NUMKONG_API nk_status_t nk_each_rmscast_##output_type##_##isa_suffix(                                              \
        nk_f32_t const *x, nk_f32_t const *gamma, nk_##output_type##_ref_t const *y, nk_size_t rows, nk_size_t groups, \
        nk_size_t columns, nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon, nk_stream_t stream) {             \
        nk_block_scaled_format_t const format = nk_block_scaled_format_of_dtype(nk_##output_type##_k);                 \
        if (columns % format.block_size || y_stride % format.block_bytes) return nk_unexpected_dimensions_k;           \
        if ((((nk_size_t)x) | x_stride | (nk_size_t)gamma) & 3) return nk_misaligned_k;                                \
        nk_each_rmsnorm_arguments_t arguments;                                                                         \
        arguments.x = (nk_byte_t const *)x, arguments.gamma = gamma, arguments.y = (nk_byte_t *)y->elements;           \
        arguments.y_scales = (nk_byte_t *)y->scales, arguments.y_scales_stride = y_stride / format.block_bytes;        \
        arguments.y_tensor_scale = (tensor_scale);                                                                     \
        arguments.groups = groups, arguments.columns = columns, arguments.vectors = rows * groups;                     \
        arguments.x_stride = x_stride, arguments.y_stride = y_stride, arguments.epsilon = epsilon;                     \
        if (arguments.vectors == 0 || columns == 0) return nk_success_k;                                               \
        nk_size_t threads = nk_size_round_up_to_multiple_(columns / format.block_size, nk_each_team_lanes_simt_k);     \
        if (threads > nk_each_threads_simt_k) threads = nk_each_threads_simt_k;                                        \
        return nk_each_launch_##vendor##_((void const *)&nk_each_rmscast_##output_type##_##isa_suffix##_kernel_,       \
                                          (unsigned)threads, arguments.vectors, &arguments, stream);                   \
    }

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_CUDA_ || NUMKONG_ARCH_ROCM_
#endif // NUMKONG_EACH_SIMT_CUH
