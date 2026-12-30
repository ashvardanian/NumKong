/**
 *  @file include/numkong/types.metal
 *  @author Ash Vardanian
 *  @date October 5, 2026
 *  @brief Element types and arithmetic helpers shared by every Metal kernel.
 *
 *  @sa c/numkong/types.h
 *  @sa cpp/numkong/types.hpp, which names the element types the same way
 *
 *  Every Metal source is compiled with this one concatenated ahead of it. The element types read
 *  one value of a row as @c float, or exactly as an integer, and write one back the way the serial
 *  casts round: to nearest even, saturating where the format has no infinity, and keeping NaN
 *  payloads where it has room for them.
 */
#include <metal_stdlib> // `as_type`

using namespace metal;

namespace nk {

/** Divides rounding up without overflowing the numerator. */
template <typename number_type_, typename divisor_type_>
constexpr number_type_ divide_round_up(number_type_ number, divisor_type_ divisor) {
    return number / divisor + (number % divisor != 0);
}

/** Rounds up to a multiple of @p divisor; the rounded value must fit the result type. */
template <typename number_type_, typename divisor_type_>
constexpr number_type_ round_up_to_multiple(number_type_ number, divisor_type_ divisor) {
    return divide_round_up(number, divisor) * divisor;
}

} // namespace nk

/** Splits 2 raised to @p x into a polynomial mantissa in [2^−½, 2^½] and @p whole = round(x), for x
 *  clamped to ±100000, so 2ˣ = mantissa × 2^whole past F32's range: −∞ gives a zero mantissa, and
 *  +∞ and NaN return themselves, all with a zero exponent. */
inline float nk_exp2_split_metal_(float x, thread int &whole) {
#pragma clang fp contract(off) reassociate(off)
    uint const bits = as_type<uint>(x);
    whole = 0;
    if ((bits & 0x7F800000u) == 0x7F800000u) return bits == 0xFF800000u ? 0.0f : x;
    float const clamped = clamp(x, -100000.0f, 100000.0f);
    int const rounded = int(clamped >= 0 ? clamped + 0.5f : clamped - 0.5f);
    float const reduced = clamped - float(rounded);
    float poly = 1.52527338e-5f;
    poly = poly * reduced + 1.54035304e-4f;
    poly = poly * reduced + 1.33335581e-3f;
    poly = poly * reduced + 9.61812910e-3f;
    poly = poly * reduced + 5.55041087e-2f;
    poly = poly * reduced + 2.40226507e-1f;
    poly = poly * reduced + 6.93147181e-1f;
    poly = poly * reduced + 1.0f;
    whole = rounded;
    return poly;
}

/** The exponent of the largest power of two at or below the magnitude of @p value : −127 for zeros
 *  and subnormals, and 128 for infinities and NaNs. */
inline int nk_f32_exponent_metal_(float value) { return int((as_type<uint>(value) >> 23) & 0xFFu) - 127; }

/** @p mantissa times two to the power of @p exponent for a normal or zero mantissa, rounded once:
 *  its own exponent folds in, results past F32 are ±∞, and subnormal results form their bits as
 *  integers, as Apple GPUs flush subnormal products. Zeros, infinities and NaNs pass. */
inline float nk_f32_scale_metal_(float mantissa, int exponent) {
#pragma clang fp contract(off) reassociate(off)
    uint const bits = as_type<uint>(mantissa), sign = bits & 0x80000000u, biased = (bits >> 23) & 0xFFu;
    if (biased == 0 || biased == 0xFFu) return mantissa;
    int const total = clamp(exponent + int(biased) - 127, -152, 128);
    float const unit = as_type<float>((bits & 0x007FFFFFu) | 0x3F800000u);
    if (total > 127) return as_type<float>(sign | 0x7F800000u);
    if (total >= -126) return as_type<float>(sign | as_type<uint>(unit * as_type<float>(uint(total + 127) << 23)));
    return as_type<float>(sign | uint(rint(unit * as_type<float>(uint(total + 149 + 127) << 23))));
}

/** 2 raised to @p x with IEEE's edges: NaN stays NaN, 128 and up give +∞ and −150 and down
 *  0, and the rest reconstruct from @c nk_exp2_split_metal_ through @c nk_f32_scale_metal_
 *  and the scale. */
inline float nk_exp2_metal_(float x) {
    if (x >= 128.0f) return INFINITY;
    if (x <= -150.0f) return 0.0f;
    int whole;
    float const poly = nk_exp2_split_metal_(x, whole);
    return nk_f32_scale_metal_(poly, whole);
}

/** Rounds @p value to an integer from @p low to @p high, ties to even and NaN to zero. */
inline int nk_rint_saturated_metal_(float value, float low, float high) {
    // Fast math may fold a self-comparison away, so NaN is told apart by its bits
    return (as_type<uint>(value) & 0x7FFFFFFFu) > 0x7F800000u ? 0 : int(rint(clamp(value, low, high)));
}

/** The code of @p value in a float of @p mantissa_bits_ and exponent @p bias_, signed at bit
 *  @p sign_bit_, rounded to nearest even and clamped at @p largest_code_, or @p nan_code_ for NaN.
 *  Subnormal codes count steps of the smallest subnormal, so rounding up past them lands on the
 *  first normal code, and normal codes round on the F32 bits, carrying into the exponent. */
template <uint mantissa_bits_, uint bias_, uint sign_bit_, uint largest_code_, uint nan_code_>
inline uchar nk_minifloat_encode_metal_(float value) {
    uint const bits = as_type<uint>(value), magnitude = bits & 0x7FFFFFFFu, sign = (bits >> 31) << sign_bit_;
    uint const shift = 23 - mantissa_bits_;
    uint const code = magnitude < (128 - bias_) << 23
                          ? uint(rint(as_type<float>(magnitude) * float(1u << (bias_ - 1 + mantissa_bits_))))
                          : ((magnitude + (1u << (shift - 1)) - 1 + ((magnitude >> shift) & 1)) >> shift) -
                                ((127 - bias_) << mantissa_bits_);
    return uchar(sign | (magnitude > 0x7F800000u ? nan_code_ : min(code, largest_code_)));
}

/** The F32 bits of @p integer times 2 to the power of @p exponent, a normal number or zero. */
inline uint nk_f32_from_scaled_integer_metal_(uint integer, int exponent) {
    if (!integer) return 0;
    uint const top = 31 - clz(integer);
    return (uint(int(top) + exponent + 127) << 23) | ((integer << (23 - top)) & 0x7FFFFFu);
}

/** Widens one F16 code to F32 bits, exactly, keeping NaN payloads like the serial cast. */
inline uint nk_f16_to_f32_metal_(uint code) {
    // The hardware widening matches the serial cast elsewhere, subnormals included, but quiets NaNs
    return (code & 0x7FFFu) > 0x7C00u ? ((code & 0x8000u) << 16) | 0x7F800000u | ((code & 0x3FFu) << 13)
                                      : as_type<uint>(float(as_type<half>(ushort(code))));
}

/** Widens one E4M3FN code to F32 bits, its NaN to the quiet NaN of its sign. */
inline uint nk_e4m3_to_f32_metal_(uint code) {
    uint const sign = (code & 0x80u) << 24, exponent = (code >> 3) & 0xFu, mantissa = code & 7u;
    if (exponent == 0xF && mantissa == 7) return sign | 0x7FC00000u;
    if (exponent) return sign | ((exponent + 120) << 23) | (mantissa << 20);
    return sign | nk_f32_from_scaled_integer_metal_(mantissa, -9);
}

/** Widens one E5M2 code to F32 bits, a NaN to the quiet NaN of its sign. */
inline uint nk_e5m2_to_f32_metal_(uint code) {
    return (code & 0x7Fu) > 0x7Cu ? ((code & 0x80u) << 24) | 0x7FC00000u : nk_f16_to_f32_metal_(code << 8);
}

/** Widens one E2M3FN code, its low 6 bits, to F32 bits. */
inline uint nk_e2m3_to_f32_metal_(uint code) {
    uint const exponent = (code >> 3) & 3u, mantissa = code & 7u;
    uint const magnitude = exponent ? ((exponent + 126) << 23) | (mantissa << 20)
                                    : nk_f32_from_scaled_integer_metal_(mantissa, -3);
    return ((code & 0x20u) << 26) | magnitude;
}

/** Widens one E3M2FN code, its low 6 bits, to F32 bits. */
inline uint nk_e3m2_to_f32_metal_(uint code) {
    uint const exponent = (code >> 2) & 7u, mantissa = code & 3u;
    uint const magnitude = exponent ? ((exponent + 124) << 23) | (mantissa << 21)
                                    : nk_f32_from_scaled_integer_metal_(mantissa, -4);
    return ((code & 0x20u) << 26) | magnitude;
}

/** Widens the E2M1 code in the low 4 bits of @p nibble to F32 bits, keeping a signed zero. */
inline uint nk_e2m1_nibble_to_f32_metal_(uint nibble) {
    uint const exponent = (nibble >> 1) & 3u, mantissa = nibble & 1u;
    uint const magnitude = exponent ? ((exponent + 126) << 23) | (mantissa << 22) : mantissa * 0x3F000000u;
    return ((nibble & 8u) << 28) | magnitude;
}

/** Widens the E2M1 code in the low 4 bits of @p nibble to a @c half of value × 2⁸.
 *  Its product with @c nk_ue4m3_to_f16_shifted_metal_ needs no rescale. */
inline half nk_e2m1_nibble_to_f16_shifted_metal_(uint nibble) {
    uint const magnitude = nibble & 7u;
    return as_type<half>(
        ushort(((nibble & 8u) << 12) | (magnitude > 1 ? (magnitude << 9) + 0x5800u : magnitude * 0x5800u)));
}

/** Widens one UE8M0 scale to F32 bits: 0x00 to zero and 0xFF to a NaN. */
inline uint nk_ue8m0_to_f32_metal_(uint code) { return (code << 23) | (uint(code == 0xFF) << 22); }

/** Widens one UE4M3 scale to a @c half of value × 2⁻⁸, exactly, subnormals included.
 *  Its seven value bits shift under the sign, and 0x7F, marked all-ones first, stays a NaN. */
inline half nk_ue4m3_to_f16_shifted_metal_(uint code) {
    uint const magnitude = code & 0x7Fu;
    return as_type<half>(ushort((magnitude | (magnitude == 0x7Fu ? 0xFFu : 0u)) << 7));
}

/** Widens one UE4M3 scale to F32 bits, exactly, through @c nk_ue4m3_to_f16_shifted_metal_. */
inline uint nk_ue4m3_to_f32_metal_(uint code) {
    return as_type<uint>(float(nk_ue4m3_to_f16_shifted_metal_(code)) * 256.0f);
}

/*  Four codes widened to @c half for the matrix units, each exactly, through the integer decoders:
 *  every E4M3, E3M2, E2M3 and E2M1 value is a normal @c half, and E5M2 is the top byte of one. */

inline half4 nk_e4m3x4_to_f16x4_metal_(ushort4 codes) {
    return half4(as_type<float4>(uint4(nk_e4m3_to_f32_metal_(codes.x), nk_e4m3_to_f32_metal_(codes.y),
                                       nk_e4m3_to_f32_metal_(codes.z), nk_e4m3_to_f32_metal_(codes.w))));
}

inline half4 nk_e5m2x4_to_f16x4_metal_(ushort4 codes) { return as_type<half4>(codes << ushort(8)); }

inline half4 nk_e3m2x4_to_f16x4_metal_(ushort4 codes) {
    return half4(as_type<float4>(uint4(nk_e3m2_to_f32_metal_(codes.x), nk_e3m2_to_f32_metal_(codes.y),
                                       nk_e3m2_to_f32_metal_(codes.z), nk_e3m2_to_f32_metal_(codes.w))));
}

inline half4 nk_e2m3x4_to_f16x4_metal_(ushort4 codes) {
    return half4(as_type<float4>(uint4(nk_e2m3_to_f32_metal_(codes.x), nk_e2m3_to_f32_metal_(codes.y),
                                       nk_e2m3_to_f32_metal_(codes.z), nk_e2m3_to_f32_metal_(codes.w))));
}

inline half4 nk_e2m1x4_to_f16x4_metal_(ushort4 nibbles) {
    return half4(
        as_type<float4>(uint4(nk_e2m1_nibble_to_f32_metal_(nibbles.x), nk_e2m1_nibble_to_f32_metal_(nibbles.y),
                              nk_e2m1_nibble_to_f32_metal_(nibbles.z), nk_e2m1_nibble_to_f32_metal_(nibbles.w))));
}

/** One dimension's code of a row of nibble pairs, the low nibble first as in @c nk_i4x2_t, so
 *  dimensions 2k and 2k + 1 share byte k. */
inline ushort nk_b4_load_metal_(device uchar const *row, uint index) {
    return (ushort)((row[index >> 1] >> (index & 1) * 4) & 15);
}

/** The four nibble codes from dimension 4 × @p index of a 16-byte chunk, the low nibble first. */
inline ushort4 nk_b4x4_from_chunk_metal_(uint4 chunk, uint index) {
    uchar4 const bytes = as_type<uchar4>(chunk[index / 2]);
    uchar2 const pair = index & 1 ? bytes.zw : bytes.xy;
    return ushort4(pair.x & 15, pair.x >> 4, pair.y & 15, pair.y >> 4);
}

/*  One dimension of a row, as the @c simt loads of <tt>dots/simt.cuh</tt> read it: floats widen
 *  exactly to F32, integers to 32 bits. */

inline float nk_f16_load_f32_metal_(device uchar const *row, uint index) {
    device half const *values = (device half const *)row;
    return as_type<float>(nk_f16_to_f32_metal_(as_type<ushort>(values[index])));
}

inline float nk_bf16_load_f32_metal_(device uchar const *row, uint index) {
    device bfloat const *values = (device bfloat const *)row;
    return float(values[index]);
}

inline float nk_e4m3_load_f32_metal_(device uchar const *row, uint index) {
    return as_type<float>(nk_e4m3_to_f32_metal_(row[index]));
}

inline float nk_e5m2_load_f32_metal_(device uchar const *row, uint index) {
    return as_type<float>(nk_e5m2_to_f32_metal_(row[index]));
}

inline float nk_e3m2_load_f32_metal_(device uchar const *row, uint index) {
    return as_type<float>(nk_e3m2_to_f32_metal_(row[index]));
}

inline float nk_e2m3_load_f32_metal_(device uchar const *row, uint index) {
    return as_type<float>(nk_e2m3_to_f32_metal_(row[index]));
}

inline float nk_e2m1_load_f32_metal_(device uchar const *row, uint index) {
    return as_type<float>(nk_e2m1_nibble_to_f32_metal_(nk_b4_load_metal_(row, index)));
}

inline int nk_i8_load_i32_metal_(device uchar const *row, uint index) {
    device char const *values = (device char const *)row;
    return int(values[index]);
}

inline uint nk_u8_load_u32_metal_(device uchar const *row, uint index) { return row[index]; }

inline int nk_i4_load_i32_metal_(device uchar const *row, uint index) {
    return (int(nk_b4_load_metal_(row, index)) ^ 8) - 8;
}

inline uint nk_u4_load_u32_metal_(device uchar const *row, uint index) { return nk_b4_load_metal_(row, index); }

/*  How the kernels read each dtype, named as in `types.hpp`: its stored @c raw_t, the dimensions
 *  one value holds, the @c dot_output_t the @c metal tile sums it in, and @c squared_norm_t for
 *  squares. A float also names the @c stage_t its codes widen into for multiplying. Every dtype the
 *  tiles stage counts the dimensions of a 16-byte chunk in @c chunk_values and widens the four from
 *  dimension 4 × @c index of one with @c quad, and every dtype a kernel writes stores a single
 *  dimension through @c store. U1 and NVFP4 name only their storage and result types. */
namespace nk {

struct f32_t {
    using raw_t = float;
    using number_t = float;
    static constant constexpr uint chunk_values = 4;
    static float load(device uchar const *row, uint index) { return ((device float const *)row)[index]; }
    static void store(device uchar *row, uint index, float value) { ((device float *)row)[index] = value; }
};

/** Complex pairs of F32, aligned to one part. */
struct f32c_t {
    using raw_t = packed_float2;
    using number_t = float2;
    static float2 load(device uchar const *row, uint index) {
        device packed_float2 const *values = (device packed_float2 const *)row;
        return float2(values[index]);
    }
    static void store(device uchar *row, uint index, float2 value) {
        device packed_float2 *values = (device packed_float2 *)row;
        values[index] = packed_float2(value);
    }
};

struct i32_t {
    using raw_t = int;
    static constant constexpr uint chunk_values = 4;
    static int load(device uchar const *row, uint index) { return ((device int const *)row)[index]; }
};

struct u32_t {
    using raw_t = uint;
    static constant constexpr uint chunk_values = 4;
    static uint load(device uchar const *row, uint index) { return ((device uint const *)row)[index]; }
};

struct i16_t {
    using raw_t = short;
    static constant constexpr uint chunk_values = 8;
    static int load(device uchar const *row, uint index) {
        device short const *values = (device short const *)row;
        return values[index];
    }
    static void store(device uchar *row, uint index, float value) {
        device short *values = (device short *)row;
        values[index] = (short)nk_rint_saturated_metal_(value, -32768.0f, 32767.0f);
    }
};

struct u16_t {
    using raw_t = ushort;
    static constant constexpr uint chunk_values = 8;
    static uint load(device uchar const *row, uint index) {
        device ushort const *values = (device ushort const *)row;
        return values[index];
    }
    static void store(device uchar *row, uint index, float value) {
        device ushort *values = (device ushort *)row;
        values[index] = (ushort)nk_rint_saturated_metal_(value, 0.0f, 65535.0f);
    }
};

struct i8_t {
    using raw_t = int8_t;
    using dot_output_t = int;
    using squared_norm_t = uint;
    static constant constexpr uint dimensions_per_value = 1;
    static constant constexpr uint chunk_values = 16;
    static int load(device uchar const *row, uint index) { return nk_i8_load_i32_metal_(row, index); }
    static void store(device uchar *row, uint index, float value) {
        row[index] = (uchar)nk_rint_saturated_metal_(value, -128.0f, 127.0f);
    }
    static int4 quad(uint4 chunk, uint index) { return int4(as_type<char4>(chunk[index])); }
};

struct u8_t {
    using raw_t = uchar;
    using dot_output_t = uint;
    using squared_norm_t = uint;
    static constant constexpr uint dimensions_per_value = 1;
    static constant constexpr uint chunk_values = 16;
    static uint load(device uchar const *row, uint index) { return nk_u8_load_u32_metal_(row, index); }
    static void store(device uchar *row, uint index, float value) {
        row[index] = (uchar)nk_rint_saturated_metal_(value, 0.0f, 255.0f);
    }
    static uint4 quad(uint4 chunk, uint index) { return uint4(as_type<uchar4>(chunk[index])); }
};

struct i4x2_t {
    using raw_t = uchar;
    using dot_output_t = int;
    using squared_norm_t = uint;
    static constant constexpr uint dimensions_per_value = 2;
    static constant constexpr uint chunk_values = 32;
    static int load(device uchar const *row, uint index) { return nk_i4_load_i32_metal_(row, index); }
    static int4 quad(uint4 chunk, uint index) { return (int4(nk_b4x4_from_chunk_metal_(chunk, index)) ^ 8) - 8; }
};

struct u4x2_t {
    using raw_t = uchar;
    using dot_output_t = uint;
    using squared_norm_t = uint;
    static constant constexpr uint dimensions_per_value = 2;
    static constant constexpr uint chunk_values = 32;
    static uint load(device uchar const *row, uint index) { return nk_u4_load_u32_metal_(row, index); }
    static uint4 quad(uint4 chunk, uint index) { return uint4(nk_b4x4_from_chunk_metal_(chunk, index)); }
};

/** Eight bits to a byte, the lowest first, whose products and squared norms count set bits. */
struct u1x8_t {
    using raw_t = uchar;
    using dot_output_t = uint;
    using squared_norm_t = uint;
    static constant constexpr uint dimensions_per_value = 8;
};

struct f16_t {
    using raw_t = half;
    using stage_t = half;
    using dot_output_t = float;
    using squared_norm_t = float;
    static constant constexpr uint dimensions_per_value = 1;
    static constant constexpr uint chunk_values = 8;
    static float load(device uchar const *row, uint index) { return nk_f16_load_f32_metal_(row, index); }
    static void store(device uchar *row, uint index, float value) {
        uint const bits = as_type<uint>(value), payload = ((bits & 0x7FFFFFu) >> 13) | 0x200u;
        ((device ushort *)row)[index] = (bits & 0x7FFFFFFFu) > 0x7F800000u
                                            ? (ushort)(((bits >> 16) & 0x8000u) | 0x7C00u | payload)
                                            : as_type<ushort>((half)value);
    }
    static half4 quad(uint4 chunk, uint index) { return as_type<half4>(index ? chunk.zw : chunk.xy); }
};

struct bf16_t {
    using raw_t = bfloat;
    using stage_t = bfloat;
    using dot_output_t = float;
    using squared_norm_t = float;
    static constant constexpr uint dimensions_per_value = 1;
    static constant constexpr uint chunk_values = 8;
    static float load(device uchar const *row, uint index) { return nk_bf16_load_f32_metal_(row, index); }
    static void store(device uchar *row, uint index, float value) {
        uint const bits = as_type<uint>(value);
        // A NaN keeps its sign and top payload bits, as rounding could carry it into infinity
        ((device ushort *)row)[index] = (ushort)((bits & 0x7FFFFFFFu) > 0x7F800000u
                                                     ? (bits >> 16) | 0x40u
                                                     : (bits + 0x7FFFu + ((bits >> 16) & 1)) >> 16);
    }
    static bfloat4 quad(uint4 chunk, uint index) { return as_type<bfloat4>(index ? chunk.zw : chunk.xy); }
};

/** E4M3FN: bias 7, and the two all-ones codes are NaN rather than infinities. */
struct e4m3_t {
    using raw_t = uchar;
    using stage_t = half;
    using dot_output_t = float;
    using squared_norm_t = float;
    static constant constexpr uint dimensions_per_value = 1;
    static constant constexpr uint chunk_values = 16;
    static float load(device uchar const *row, uint index) { return nk_e4m3_load_f32_metal_(row, index); }
    static void store(device uchar *row, uint index, float value) {
        row[index] = nk_minifloat_encode_metal_<3, 7, 7, 0x7E, 0x7F>(value);
    }
    static half4 quad(uint4 chunk, uint index) {
        return nk_e4m3x4_to_f16x4_metal_(ushort4(as_type<uchar4>(chunk[index])));
    }
};

/** E5M2 is the top byte of an IEEE half, infinities and NaNs included. */
struct e5m2_t {
    using raw_t = uchar;
    using stage_t = half;
    using dot_output_t = float;
    using squared_norm_t = float;
    static constant constexpr uint dimensions_per_value = 1;
    static constant constexpr uint chunk_values = 16;
    static float load(device uchar const *row, uint index) { return nk_e5m2_load_f32_metal_(row, index); }
    static void store(device uchar *row, uint index, float value) {
        row[index] = nk_minifloat_encode_metal_<2, 15, 7, 0x7C, 0x7D>(value);
    }
    static half4 quad(uint4 chunk, uint index) {
        return nk_e5m2x4_to_f16x4_metal_(ushort4(as_type<uchar4>(chunk[index])));
    }
};

/** E3M2, OCP FP6 in the low six bits of a byte: bias 3, no infinities or NaNs. */
struct e3m2_t {
    using raw_t = uchar;
    using stage_t = half;
    using dot_output_t = float;
    using squared_norm_t = float;
    static constant constexpr uint dimensions_per_value = 1;
    static constant constexpr uint chunk_values = 16;
    static float load(device uchar const *row, uint index) { return nk_e3m2_load_f32_metal_(row, index); }
    static void store(device uchar *row, uint index, float value) {
        row[index] = nk_minifloat_encode_metal_<2, 3, 5, 0x1F, 0x1F>(value);
    }
    static half4 quad(uint4 chunk, uint index) {
        return nk_e3m2x4_to_f16x4_metal_(ushort4(as_type<uchar4>(chunk[index])));
    }
};

/** E2M3, OCP FP6 in the low six bits of a byte: bias 1, no infinities or NaNs. */
struct e2m3_t {
    using raw_t = uchar;
    using stage_t = half;
    using dot_output_t = float;
    using squared_norm_t = float;
    static constant constexpr uint dimensions_per_value = 1;
    static constant constexpr uint chunk_values = 16;
    static float load(device uchar const *row, uint index) { return nk_e2m3_load_f32_metal_(row, index); }
    static void store(device uchar *row, uint index, float value) {
        row[index] = nk_minifloat_encode_metal_<3, 1, 5, 0x1F, 0x1F>(value);
    }
    static half4 quad(uint4 chunk, uint index) {
        return nk_e2m3x4_to_f16x4_metal_(ushort4(as_type<uchar4>(chunk[index])));
    }
};

/** E2M1, OCP FP4, two to a byte with the low nibble first: bias 1, eight magnitudes up to 6. Its
 *  @c store rewrites the whole byte, so one thread writes both nibbles of a byte. */
struct e2m1x2_t {
    using raw_t = uchar;
    using stage_t = half;
    using dot_output_t = float;
    using squared_norm_t = float;
    static constant constexpr uint dimensions_per_value = 2;
    static constant constexpr uint chunk_values = 32;
    static float load(device uchar const *row, uint index) { return nk_e2m1_load_f32_metal_(row, index); }
    static void store(device uchar *row, uint index, float value) {
        uint const code = nk_minifloat_encode_metal_<1, 1, 3, 7, 7>(value), shift = (index & 1) * 4;
        row[index >> 1] = (uchar)((row[index >> 1] & ~(15u << shift)) | (code << shift));
    }
    static half4 quad(uint4 chunk, uint index) {
        return nk_e2m1x4_to_f16x4_metal_(nk_b4x4_from_chunk_metal_(chunk, index));
    }
};

/** NVFP4: E2M1 codes in blocks of 16 under a UE4M3 scale and an F32 tensor scale, as C++'s
 *  @c nk::nvfp4_t . */
struct nvfp4_t {

    /** 16 E2M1 codes two to a byte, then their UE4M3 scale, as @c nk_nvfp4_t . */
    struct raw_t {
        uchar elements_[8];
        uchar scale_;
    };
    using dot_output_t = float;
    using squared_norm_t = float;
    static constant constexpr uint dimensions_per_value = 16;
};

} // namespace nk

/** A compensated F32 pair scaled by 2 to the power of @c exponent, which block products of any
 *  scales add into, rounding once at the end. */
struct nk_dot_wide_sum_t {
    float2 sum;
    int exponent;
};

/** Splits @p value into a mantissa and its power of two, subnormals included; zeros, infinities and
 *  NaNs return themselves at exponent zero. */
float nk_dots_float_mantissa_metal_(float value, thread int &exponent) {
    uint const bits = as_type<uint>(value), fraction = bits & 0x7fffff, biased = (bits >> 23) & 255;
    if (biased == 255 || (biased == 0 && fraction == 0)) {
        exponent = 0;
        return value;
    }
    if (biased) {
        exponent = int(biased) - 127;
        return as_type<float>((bits & 0x807fffff) | 0x3f800000);
    }
    int shift;
    float const mantissa = frexp(float(fraction), shift);
    exponent = shift - 149;
    return bits & 0x80000000 ? -mantissa : mantissa;
}

/** Adds @p value times 2 to the power of @p exponent into @p state, keeping what the sum sheds in
 *  its low half; a non-finite term or sum leaves a plain F32 sum. */
void nk_dots_wide_add_metal_(thread nk_dot_wide_sum_t *state, float value, int exponent) {
#pragma clang fp contract(off) reassociate(off)
    if (!isfinite(value) || !isfinite(state->sum.x)) {
        state->sum = float2(state->sum.x + value, 0);
        state->exponent = 0;
        return;
    }
    if (value == 0) return;
    int shift;
    value = frexp(value, shift);
    exponent += shift;
    if (all(state->sum == float2(0))) {
        state->sum = float2(value, 0);
        state->exponent = exponent;
        return;
    }
    int const common = max(state->exponent, exponent);
    float const high = ldexp(state->sum.x, state->exponent - common);
    float const low = ldexp(state->sum.y, state->exponent - common);
    value = ldexp(value, exponent - common);
    float const sum = high + value, split = sum - high;
    float const error = (high - (sum - split)) + (value - split) + low;
    float const rounded = sum + error;
    state->sum = float2(rounded, error - (rounded - sum));
    state->exponent = common;
}

/** The bits of the F32 nearest @p sum times 2 to the power of @p exponent, rounded once, subnormals
 *  included. */
uint nk_dots_wide_bits_metal_(float2 sum, int exponent) {
#pragma clang fp contract(off) reassociate(off)
    if (!isfinite(sum.x) || all(sum == float2(0))) return as_type<uint>(sum.x);
    uint const sign = as_type<uint>(sum.x) & 0x80000000;
    if (sign) sum = -sum;
    int shift;
    float const high = frexp(sum.x, shift);
    sum = float2(high, ldexp(sum.y, -shift));
    exponent += shift;
    if (exponent >= -125) return as_type<uint>(ldexp(sum.x + sum.y, exponent)) | sign;
    if (exponent < -149) return sign;
    float const scaled = ldexp(sum.x, exponent + 149), error = ldexp(sum.y, exponent + 149);
    float rounded = rint(scaled);
    if (abs(scaled - rounded) == 0.5f && error != 0) rounded = error > 0 ? ceil(scaled) : floor(scaled);
    return sign | uint(rounded);
}

/** @p state rounded to F32, times the F32 whose bits are @p tensor_product, rounded again. */
float nk_dots_wide_dot_metal_(nk_dot_wide_sum_t state, uint tensor_product) {
#pragma clang fp contract(off) reassociate(off)
    uint const dot_bits = nk_dots_wide_bits_metal_(state.sum, state.exponent);
    if (tensor_product == 0x3f800000) return as_type<float>(dot_bits);
    int dot_exponent, tensor_exponent;
    float const dot = nk_dots_float_mantissa_metal_(as_type<float>(dot_bits), dot_exponent);
    float const tensor = nk_dots_float_mantissa_metal_(as_type<float>(tensor_product), tensor_exponent);
    float const product = dot * tensor;
    return as_type<float>(nk_dots_wide_bits_metal_(float2(product, isfinite(product) ? fma(dot, tensor, -product) : 0),
                                                   dot_exponent + tensor_exponent));
}

/** The product of the UE4M3 block scale codes @p a and @p b, the NVFP4 block scales, which
 *  multiply. UE4M3 is unsigned, so the top bit is ignored as the serial decoders do. */
float nk_dots_block_scale_ue4m3_metal_(uchar a, uchar b) {
#pragma clang fp contract(off) reassociate(off)
    return as_type<float>(nk_ue4m3_to_f32_metal_(a)) * as_type<float>(nk_ue4m3_to_f32_metal_(b));
}

/** The product of the UE8M0 block scale codes @p a and @p b, the MX block scales, as a mantissa
 *  and a power of two in @p exponent: exponents add, 0xFF giving a NaN and 0x00 a zero. */
float nk_dots_block_scale_ue8m0_metal_(uchar a, uchar b, thread int &exponent) {
    exponent = int(a) + int(b) - 254;
    return a == 255 || b == 255 ? NAN : a == 0 || b == 0 ? 0.0f : 1.0f;
}

/** Adds an NVFP4 block's F32 @p dot times its two UE4M3 scales into @p state. Block products fit
 *  in 20 significant bits and cannot overflow F32, so a plain compensated sum carries them. */
void nk_dots_wide_block_ue4m3_metal_(thread nk_dot_wide_sum_t *state, float dot, uchar a_scale, uchar b_scale) {
#pragma clang fp contract(off) reassociate(off)
    float const product = dot * nk_dots_block_scale_ue4m3_metal_(a_scale, b_scale);
    float const sum = state->sum.x + product, split = sum - state->sum.x;
    float const error = (state->sum.x - (sum - split)) + (product - split) + state->sum.y;
    float const rounded = sum + error;
    state->sum = isfinite(product) && isfinite(state->sum.x) ? float2(rounded, error - (rounded - sum))
                                                             : float2(state->sum.x + product, 0);
}

/** Adds an MX block's F32 @p dot times its two UE8M0 scales into @p state. */
void nk_dots_wide_block_ue8m0_metal_(thread nk_dot_wide_sum_t *state, float dot, uchar a_scale, uchar b_scale) {
#pragma clang fp contract(off) reassociate(off)
    int exponent;
    float const scale = nk_dots_block_scale_ue8m0_metal_(a_scale, b_scale, exponent);
    nk_dots_wide_add_metal_(state, dot * scale, exponent);
}
