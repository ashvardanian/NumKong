/**
 *  @file include/numkong/reduce/metal.metal
 *  @author Ash Vardanian
 *  @date December 29, 2026
 *  @brief Moments and min/max with indices on the SIMT cores of every Apple GPU.
 *
 *  @sa c/numkong/reduce.h
 *  @sa include/numkong/reduce/simt.cuh, the CUDA and ROCm sibling
 *
 *  Every thread walks values a grid apart, and each threadgroup merges its threads' partials in
 *  threadgroup memory. Metal has no 64-bit compare-and-swap to fold them into the outputs as CUDA
 *  does, so each group writes its partial into a private buffer, and one thread of the same kernel,
 *  launched after the grid, merges those and writes the outputs. Values sit any number of bytes
 *  apart; misaligned ones load byte by byte.
 *
 *  Floats of 8 and 16 bits sum in F32. E2M1, E2M3 and E3M2 sum fixed multiples of their values as
 *  exact integers. Signed integers sum exactly in 128 bits and saturate once into I64, and unsigned
 *  sums and all squares saturate in U64, so integer moments match the serial ones. BF16 moments are
 *  rescanned in fixed point by one threadgroup when their sum of squares nears either end of F32's
 *  range. F32 and F64 moments need F64 sums, which Apple GPUs lack.
 *
 *  Min/max orders every value by an integer key: the narrow floats by sign and magnitude, -0 below
 *  +0, and F32 by value, ±0 tied, all skipping NaNs. Ties go to the first index, and a side with no
 *  value keeps the serial sentinels and the largest index.
 */

/** The launch record, opening with the GPU addresses of the operands: @c first and @c second are
 *  the sum and sum of squares, or the minimum and maximum with their indices. The grid runs with no
 *  @c partials to merge, and the thread finishing it with the number the groups wrote. */
struct nk_reduce_arguments_metal_t {
    ulong data;
    ulong first, first_index;
    ulong second, second_index;
    ulong count, stride;
    uint aligned, partials;
};

/** The most threads a threadgroup takes. */
enum { nk_reduce_threads_metal_k = 256 };

#pragma region Inputs

/** Reads integers of @p bits_ bits, packed into @p raw_type_ and ordered as @p key_type_, whose
 *  sign is theirs. The outputs store them widened to @p raw_type_, and a side with no value stores
 *  the integer furthest from its own end. */
template <typename raw_type_, typename key_type_, uint bits_>
struct nk_reduce_integer_metal {
    using raw_t = raw_type_;
    using key_t = key_type_;
    static constant constexpr uint dimensions_per_value = sizeof(raw_type_) * 8 / bits_;
    static constant constexpr ulong field_mask = ~0ul >> (64 - bits_);
    static constant constexpr ulong sign_mask = key_type_(-1) < key_type_(0) ? 1ul << (bits_ - 1) : 0;
    static constant constexpr raw_type_ min_sentinel = raw_type_(field_mask ^ sign_mask);
    static constant constexpr raw_type_ max_sentinel = raw_type_(0ul - sign_mask);
    static raw_type_ unpack(raw_type_ raw, uint dimension) {
        return raw_type_((((ulong(raw) >> (dimension * bits_)) & field_mask) ^ sign_mask) - sign_mask);
    }
    static key_type_ key(raw_type_ bits) { return key_type_(bits); }
    static bool has_order(raw_type_) { return true; }
};

/** Reads each @p element_type_ of @p magnitude_bits_ bits under a sign out of @p raw_type_, ordered
 *  up to the magnitude @p last_ordered_ , past which lie NaNs. A side with no value stores @p
 *  largest_ or its negative. Negative floats sort by their flipped magnitudes, -0 below +0, except
 *  that F32 ties its zeros. */
template <typename element_type_, typename raw_type_, uint magnitude_bits_, uint largest_, uint last_ordered_>
struct nk_reduce_float_metal {
    using element_t = element_type_;
    using raw_t = raw_type_;
    using key_t = int;
    static constant constexpr uint dimensions_per_value = sizeof(raw_type_) * 8 / (magnitude_bits_ + 1);
    static constant constexpr uint magnitude_mask = (1u << magnitude_bits_) - 1;
    static constant constexpr raw_type_ min_sentinel = raw_type_(largest_);
    static constant constexpr raw_type_ max_sentinel = raw_type_(largest_ | 1u << magnitude_bits_);
    static raw_type_ unpack(raw_type_ raw, uint dimension) { return raw >> (dimension * (magnitude_bits_ + 1)); }
    static int key(raw_type_ bits) {
        int const magnitude = int(bits & magnitude_mask), negative = int(bits >> magnitude_bits_ & 1);
        return (magnitude ^ -negative) + (sizeof(raw_type_) == 4 ? negative : 0);
    }
    static bool has_order(raw_type_ bits) { return (bits & magnitude_mask) <= last_ordered_; }
};

using nk_reduce_i8_metal_t = nk_reduce_integer_metal<uchar, char, 8>;
using nk_reduce_u8_metal_t = nk_reduce_integer_metal<uchar, uchar, 8>;
using nk_reduce_i16_metal_t = nk_reduce_integer_metal<ushort, short, 16>;
using nk_reduce_u16_metal_t = nk_reduce_integer_metal<ushort, ushort, 16>;
using nk_reduce_i32_metal_t = nk_reduce_integer_metal<uint, int, 32>;
using nk_reduce_u32_metal_t = nk_reduce_integer_metal<uint, uint, 32>;
using nk_reduce_i64_metal_t = nk_reduce_integer_metal<ulong, long, 64>;
using nk_reduce_u64_metal_t = nk_reduce_integer_metal<ulong, ulong, 64>;
using nk_reduce_i4_metal_t = nk_reduce_integer_metal<uchar, char, 4>;
using nk_reduce_u4_metal_t = nk_reduce_integer_metal<uchar, uchar, 4>;
using nk_reduce_u1_metal_t = nk_reduce_integer_metal<uchar, uchar, 1>;
using nk_reduce_f32_metal_t = nk_reduce_float_metal<nk::f32_t, uint, 31, 0x7F800000u, 0x7F800000u>;
using nk_reduce_f16_metal_t = nk_reduce_float_metal<nk::f16_t, ushort, 15, 0x7BFFu, 0x7C00u>;
using nk_reduce_bf16_metal_t = nk_reduce_float_metal<nk::bf16_t, ushort, 15, 0x7F7Fu, 0x7F80u>;
using nk_reduce_e4m3_metal_t = nk_reduce_float_metal<nk::e4m3_t, uchar, 7, 0x7Eu, 0x7Eu>;
using nk_reduce_e5m2_metal_t = nk_reduce_float_metal<nk::e5m2_t, uchar, 7, 0x7Bu, 0x7Cu>;
using nk_reduce_e2m3_metal_t = nk_reduce_float_metal<nk::e2m3_t, uchar, 5, 0x1Fu, 0x1Fu>;
using nk_reduce_e3m2_metal_t = nk_reduce_float_metal<nk::e3m2_t, uchar, 5, 0x1Fu, 0x1Fu>;
using nk_reduce_e2m1_metal_t = nk_reduce_float_metal<nk::e2m1x2_t, uchar, 3, 0x7u, 0x7u>;

/** Widens the @p bits of one element to F32, exactly. */
inline float nk_reduce_widen_metal_(nk::f16_t, uint bits) { return as_type<float>(nk_f16_to_f32_metal_(bits)); }
inline float nk_reduce_widen_metal_(nk::bf16_t, uint bits) { return as_type<float>(bits << 16); }
inline float nk_reduce_widen_metal_(nk::e4m3_t, uint bits) { return as_type<float>(nk_e4m3_to_f32_metal_(bits)); }
inline float nk_reduce_widen_metal_(nk::e5m2_t, uint bits) { return as_type<float>(nk_e5m2_to_f32_metal_(bits)); }
inline float nk_reduce_widen_metal_(nk::e2m3_t, uint bits) { return as_type<float>(nk_e2m3_to_f32_metal_(bits)); }
inline float nk_reduce_widen_metal_(nk::e3m2_t, uint bits) { return as_type<float>(nk_e3m2_to_f32_metal_(bits)); }
inline float nk_reduce_widen_metal_(nk::e2m1x2_t, uint bits) {
    return as_type<float>(nk_e2m1_nibble_to_f32_metal_(bits));
}

/** The storage value at @p index, assembled byte by byte from a misaligned address. */
template <typename raw_type_>
inline raw_type_ nk_reduce_load_metal_(constant nk_reduce_arguments_metal_t &arguments, ulong index) {
    ulong const address = arguments.data + index * arguments.stride;
    if (arguments.aligned) return *(device raw_type_ const *)address;
    device uchar const *bytes = (device uchar const *)address;
    ulong bits = 0;
    for (uint byte = 0; byte != sizeof(raw_type_); ++byte) bits |= ulong(bytes[byte]) << (8 * byte);
    return raw_type_(bits);
}

#pragma endregion Inputs

#pragma region Kernels

/** Reduces @p state_type_::input_t with a state that starts zeroed, adds one dimension's bits at
 *  its position from 1, merges with another state, and stores its outputs. Each group leaves its
 *  threads' merged state in its slot of the partials, and the finishing thread merges those. */
template <typename state_type_>
kernel void nk_reduce_metal_(constant nk_reduce_arguments_metal_t &arguments [[buffer(0)]],
                             device uchar *partials_bytes [[buffer(1)]], uint group [[threadgroup_position_in_grid]],
                             uint groups [[threadgroups_per_grid]], uint lane [[thread_index_in_threadgroup]],
                             uint threads [[threads_per_threadgroup]]) {
    using input_t = typename state_type_::input_t;
    using raw_t = typename input_t::raw_t;
    device state_type_ *partials = (device state_type_ *)partials_bytes;
    threadgroup state_type_ states[nk_reduce_threads_metal_k];
    state_type_ state = {};
    if (arguments.partials) {
        for (uint index = 0; index != arguments.partials; ++index) state.merge(partials[index]);
        state.store(arguments);
        return;
    }

    uint const dimensions = input_t::dimensions_per_value;
    ulong const values = nk::divide_round_up(arguments.count, dimensions), lanes = ulong(groups) * threads;
    for (ulong index = ulong(group) * threads + lane; index < values; index += lanes) {
        raw_t const raw = nk_reduce_load_metal_<raw_t>(arguments, index);
        for (uint dimension = 0; dimension != dimensions; ++dimension)
            if (index * dimensions + dimension < arguments.count)
                state.add(input_t::unpack(raw, dimension), index * dimensions + dimension + 1);
    }
    states[lane] = state;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint width = threads, half_width; width > 1; width = half_width) {
        half_width = nk::divide_round_up(width, 2u);
        if (lane + half_width < width) state.merge(states[lane + half_width]), states[lane] = state;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (!lane) partials[group] = state;
}

#pragma endregion Kernels

#pragma region Moments

inline ulong nk_reduce_saturating_add_metal_(ulong a, ulong b) { return a + b < a ? ~0ul : a + b; }

/** Plain F32 sums, which narrow floats widen into exactly. */
template <typename input_type_>
struct nk_reduce_float_moments_metal {
    using input_t = input_type_;
    float sum, sumsq;

    void add(typename input_type_::raw_t bits, ulong) {
        float const value = nk_reduce_widen_metal_(typename input_type_::element_t {}, bits);
        sum += value, sumsq += value * value;
    }
    void merge(nk_reduce_float_moments_metal other) { sum += other.sum, sumsq += other.sumsq; }
    void store(constant nk_reduce_arguments_metal_t &arguments) {
        *(device float *)arguments.first = sum, *(device float *)arguments.second = sumsq;
    }
};

/** The exact sums of @p scale_ times every value and of the squares of those products, all
 *  integers. */
template <typename input_type_, uint scale_>
struct nk_reduce_fixed_moments_metal {
    using input_t = input_type_;
    long sum, sumsq;

    void add(typename input_type_::raw_t bits, ulong) {
        int const scaled = int(nk_reduce_widen_metal_(typename input_type_::element_t {}, bits) * float(scale_));
        sum += scaled, sumsq += scaled * scaled;
    }
    void merge(nk_reduce_fixed_moments_metal other) { sum += other.sum, sumsq += other.sumsq; }
    void store(constant nk_reduce_arguments_metal_t &arguments) {
        float const step = 1.0f / float(scale_);
        *(device float *)arguments.first = float(sum) * step;
        *(device float *)arguments.second = float(sumsq) * (step * step);
    }
};

/** A 128-bit sum, saturating once into I64, and a sum of squares saturating in U64, whose terms
 *  saturate at I64 like the serial kernels'. */
template <typename input_type_>
struct nk_reduce_signed_moments_metal {
    using input_t = input_type_;
    ulong sum_low;
    long sum_high;
    ulong sumsq;

    void add(typename input_type_::raw_t bits, ulong) {
        long const value = input_type_::key(bits);
        ulong const magnitude = value < 0 ? 0ul - ulong(value) : ulong(value), largest = 0x7FFFFFFFFFFFFFFFul;
        ulong const square = magnitude >> 32 ? largest : min(magnitude * magnitude, largest);
        merge({ulong(value), value >> 63, square});
    }
    void merge(nk_reduce_signed_moments_metal other) {
        sum_low += other.sum_low;
        sum_high += other.sum_high + long(sum_low < other.sum_low);
        sumsq = nk_reduce_saturating_add_metal_(sumsq, other.sumsq);
    }
    void store(constant nk_reduce_arguments_metal_t &arguments) {
        long const low = long(sum_low), largest = 0x7FFFFFFFFFFFFFFFl;
        *(device long *)arguments.first = sum_high == low >> 63 ? low : sum_high >= 0 ? largest : ~largest;
        *(device ulong *)arguments.second = sumsq;
    }
};

/** Sums saturating in U64, which no order of non-negative terms alters. */
template <typename input_type_>
struct nk_reduce_unsigned_moments_metal {
    using input_t = input_type_;
    ulong sum, sumsq;

    void add(typename input_type_::raw_t bits, ulong) {
        ulong const value = input_type_::key(bits);
        merge({value, value >> 32 ? ~0ul : value * value});
    }
    void merge(nk_reduce_unsigned_moments_metal other) {
        sum = nk_reduce_saturating_add_metal_(sum, other.sum);
        sumsq = nk_reduce_saturating_add_metal_(sumsq, other.sumsq);
    }
    void store(constant nk_reduce_arguments_metal_t &arguments) {
        *(device ulong *)arguments.first = sum, *(device ulong *)arguments.second = sumsq;
    }
};

template [[host_name("nk_reduce_moments_f16_metal_kernel_")]] kernel void
nk_reduce_metal_<nk_reduce_float_moments_metal<nk_reduce_f16_metal_t>>(constant nk_reduce_arguments_metal_t &,
                                                                       device uchar *, uint, uint, uint, uint);
template [[host_name("nk_reduce_moments_bf16_metal_kernel_")]] kernel void
nk_reduce_metal_<nk_reduce_float_moments_metal<nk_reduce_bf16_metal_t>>(constant nk_reduce_arguments_metal_t &,
                                                                        device uchar *, uint, uint, uint, uint);
template [[host_name("nk_reduce_moments_e4m3_metal_kernel_")]] kernel void
nk_reduce_metal_<nk_reduce_float_moments_metal<nk_reduce_e4m3_metal_t>>(constant nk_reduce_arguments_metal_t &,
                                                                        device uchar *, uint, uint, uint, uint);
template [[host_name("nk_reduce_moments_e5m2_metal_kernel_")]] kernel void
nk_reduce_metal_<nk_reduce_float_moments_metal<nk_reduce_e5m2_metal_t>>(constant nk_reduce_arguments_metal_t &,
                                                                        device uchar *, uint, uint, uint, uint);
template [[host_name("nk_reduce_moments_e2m3_metal_kernel_")]] kernel void
nk_reduce_metal_<nk_reduce_fixed_moments_metal<nk_reduce_e2m3_metal_t, 8>>(constant nk_reduce_arguments_metal_t &,
                                                                           device uchar *, uint, uint, uint, uint);
template [[host_name("nk_reduce_moments_e3m2_metal_kernel_")]] kernel void
nk_reduce_metal_<nk_reduce_fixed_moments_metal<nk_reduce_e3m2_metal_t, 16>>(constant nk_reduce_arguments_metal_t &,
                                                                            device uchar *, uint, uint, uint, uint);
template [[host_name("nk_reduce_moments_e2m1_metal_kernel_")]] kernel void
nk_reduce_metal_<nk_reduce_fixed_moments_metal<nk_reduce_e2m1_metal_t, 2>>(constant nk_reduce_arguments_metal_t &,
                                                                           device uchar *, uint, uint, uint, uint);
template [[host_name("nk_reduce_moments_i8_metal_kernel_")]] kernel void
nk_reduce_metal_<nk_reduce_signed_moments_metal<nk_reduce_i8_metal_t>>(constant nk_reduce_arguments_metal_t &,
                                                                       device uchar *, uint, uint, uint, uint);
template [[host_name("nk_reduce_moments_i16_metal_kernel_")]] kernel void
nk_reduce_metal_<nk_reduce_signed_moments_metal<nk_reduce_i16_metal_t>>(constant nk_reduce_arguments_metal_t &,
                                                                        device uchar *, uint, uint, uint, uint);
template [[host_name("nk_reduce_moments_i32_metal_kernel_")]] kernel void
nk_reduce_metal_<nk_reduce_signed_moments_metal<nk_reduce_i32_metal_t>>(constant nk_reduce_arguments_metal_t &,
                                                                        device uchar *, uint, uint, uint, uint);
template [[host_name("nk_reduce_moments_i64_metal_kernel_")]] kernel void
nk_reduce_metal_<nk_reduce_signed_moments_metal<nk_reduce_i64_metal_t>>(constant nk_reduce_arguments_metal_t &,
                                                                        device uchar *, uint, uint, uint, uint);
template [[host_name("nk_reduce_moments_i4_metal_kernel_")]] kernel void
nk_reduce_metal_<nk_reduce_signed_moments_metal<nk_reduce_i4_metal_t>>(constant nk_reduce_arguments_metal_t &,
                                                                       device uchar *, uint, uint, uint, uint);
template [[host_name("nk_reduce_moments_u8_metal_kernel_")]] kernel void
nk_reduce_metal_<nk_reduce_unsigned_moments_metal<nk_reduce_u8_metal_t>>(constant nk_reduce_arguments_metal_t &,
                                                                         device uchar *, uint, uint, uint, uint);
template [[host_name("nk_reduce_moments_u16_metal_kernel_")]] kernel void
nk_reduce_metal_<nk_reduce_unsigned_moments_metal<nk_reduce_u16_metal_t>>(constant nk_reduce_arguments_metal_t &,
                                                                          device uchar *, uint, uint, uint, uint);
template [[host_name("nk_reduce_moments_u32_metal_kernel_")]] kernel void
nk_reduce_metal_<nk_reduce_unsigned_moments_metal<nk_reduce_u32_metal_t>>(constant nk_reduce_arguments_metal_t &,
                                                                          device uchar *, uint, uint, uint, uint);
template [[host_name("nk_reduce_moments_u64_metal_kernel_")]] kernel void
nk_reduce_metal_<nk_reduce_unsigned_moments_metal<nk_reduce_u64_metal_t>>(constant nk_reduce_arguments_metal_t &,
                                                                          device uchar *, uint, uint, uint, uint);
template [[host_name("nk_reduce_moments_u4_metal_kernel_")]] kernel void
nk_reduce_metal_<nk_reduce_unsigned_moments_metal<nk_reduce_u4_metal_t>>(constant nk_reduce_arguments_metal_t &,
                                                                         device uchar *, uint, uint, uint, uint);
template [[host_name("nk_reduce_moments_u1_metal_kernel_")]] kernel void
nk_reduce_metal_<nk_reduce_unsigned_moments_metal<nk_reduce_u1_metal_t>>(constant nk_reduce_arguments_metal_t &,
                                                                         device uchar *, uint, uint, uint, uint);

/** Adds @p significand, shifted left by @p shift bits, to the 32-bit @p digits, or subtracts it if
 *  @p negative. */
inline void nk_reduce_digits_add_metal_(thread long *digits, ulong significand, uint shift, uint negative) {
    ulong const shifted = significand << (shift % 32);
    long const low = long(shifted & 0xFFFFFFFFul), high = long(shifted >> 32);
    digits[shift / 32] += negative ? -low : low, digits[shift / 32 + 1] += negative ? -high : high;
}

/** Carries @p count 32-bit @p digits, leaving all but the last in [0, 2³²) and the sign in the
 *  last. */
inline void nk_reduce_digits_carry_metal_(thread long *digits, uint count) {
    for (uint index = 0; index + 1 != count; ++index)
        digits[index + 1] += digits[index] >> 32, digits[index] &= 0xFFFFFFFFl;
}

/** The bits of the F32 nearest to @p count 32-bit @p digits, whose unit is 2 to the power of minus
 *  @p unit_exponent, ties to even, carrying and negating them in place. */
inline uint nk_reduce_digits_to_f32_metal_(thread long *digits, uint count, int unit_exponent) {
    uint sign = 0;
    nk_reduce_digits_carry_metal_(digits, count);
    if (digits[count - 1] < 0) {
        for (uint index = 0; index != count; ++index) digits[index] = -digits[index];
        nk_reduce_digits_carry_metal_(digits, count);
        sign = 0x80000000u;
    }
    uint top = count;
    while (top && !digits[top - 1]) --top;
    if (!top) return 0;
    int const top_bit = 32 * int(top) - 1 - int(clz(uint(digits[top - 1])));
    if (top_bit - unit_exponent >= 128) return sign | 0x7F800000u;
    // The last kept bit sits 23 below the leading one, or at F32's subnormal step 2⁻¹⁴⁹
    int const last_exponent = max(top_bit - unit_exponent - 23, -149), last_bit = last_exponent + unit_exponent;
    uint rounded = 0;
    if (last_bit <= 0) rounded = uint(digits[0]) << -last_bit;
    else {
        for (int bit = top_bit; bit >= last_bit; --bit)
            rounded = rounded << 1 | (uint(digits[bit / 32]) >> (bit % 32) & 1);
        int const guard_bit = last_bit - 1;
        uint const guard_digit = uint(digits[guard_bit / 32]), guard = guard_digit >> (guard_bit % 32) & 1;
        uint sticky = guard_digit & ((1u << (guard_bit % 32)) - 1);
        for (int index = 0; index < guard_bit / 32; ++index) sticky |= uint(digits[index]);
        rounded += guard & uint(sticky != 0 || (rounded & 1));
    }
    return sign | min((uint(last_exponent + 149) << 23) + rounded, 0x7F800000u);
}

/** Sums BF16 values again in fixed point when the F32 sum of squares nears either end of F32's
 *  range, and writes both moments, rounded once, over the outputs. The sum counts units of 2⁻¹³³
 *  in 11 digits and the sum of squares units of 2⁻²⁶⁶ in 19, as the serial rescan's do. One group
 *  merges them through 16-bit halves, whose sums over its threads fit 32-bit atomics, as Metal has
 *  no 64-bit ones. */
kernel void nk_reduce_moments_recompute_bf16_metal_kernel_(constant nk_reduce_arguments_metal_t &arguments
                                                           [[buffer(0)]],
                                                           uint lane [[thread_index_in_threadgroup]],
                                                           uint threads [[threads_per_threadgroup]]) {
    uint const sum_digits = 11, digits_count = 30, halves_count = 60;
    threadgroup atomic_uint halves[60];
    threadgroup atomic_uint specials;
    float const sumsq = *(device float const *)arguments.second;
    float const padding = 1 + (4.0f * float(arguments.count) + 256) * 0x1p-24f;
    if ((sumsq >= 0x1p-100f && sumsq * padding < 0x1p126f) || (as_type<uint>(sumsq) & 0x7FFFFFFFu) > 0x7F800000u)
        return;

    for (uint index = lane; index < halves_count; index += threads)
        atomic_store_explicit(&halves[index], 0u, memory_order_relaxed);
    if (!lane) atomic_store_explicit(&specials, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // A digit absorbs 2³¹ values per thread, more than any device holds, so it carries once
    long digits[30] = {};
    uint seen = 0;
    for (ulong index = lane; index < arguments.count; index += threads) {
        uint const bits = nk_reduce_load_metal_<ushort>(arguments, index);
        uint const exponent = bits >> 7 & 0xFFu, mantissa = bits & 0x7Fu, negative = bits >> 15;
        if (exponent == 0xFFu) {
            seen |= mantissa ? 1u : negative ? 2u : 4u;
            continue;
        }
        uint const significand = exponent ? 0x80u | mantissa : mantissa, shift = exponent ? exponent - 1 : 0;
        nk_reduce_digits_add_metal_(digits, significand, shift, negative);
        nk_reduce_digits_add_metal_(digits + sum_digits, significand * significand, 2 * shift, 0);
    }
    nk_reduce_digits_carry_metal_(digits, sum_digits);
    nk_reduce_digits_carry_metal_(digits + sum_digits, digits_count - sum_digits);
    for (uint index = 0; index != digits_count; ++index) {
        atomic_fetch_add_explicit(&halves[2 * index], uint(digits[index]) & 0xFFFFu, memory_order_relaxed);
        atomic_fetch_add_explicit(&halves[2 * index + 1], uint(digits[index] >> 16), memory_order_relaxed);
    }
    atomic_fetch_or_explicit(&specials, seen, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane) return;

    for (uint index = 0; index != digits_count; ++index) {
        // Only the last digits carry a sign, in their upper halves
        uint const low = atomic_load_explicit(&halves[2 * index], memory_order_relaxed);
        uint const high = atomic_load_explicit(&halves[2 * index + 1], memory_order_relaxed);
        digits[index] = long(int(high)) * 65536 + long(low);
    }
    uint sum_bits = nk_reduce_digits_to_f32_metal_(digits, sum_digits, 133);
    uint sumsq_bits = nk_reduce_digits_to_f32_metal_(digits + sum_digits, digits_count - sum_digits, 266);
    seen = atomic_load_explicit(&specials, memory_order_relaxed);
    if (seen) sum_bits = seen == 2 ? 0xFF800000u : seen == 4 ? 0x7F800000u : 0x7FC00000u;
    if (seen) sumsq_bits = seen & 1 ? 0x7FC00000u : 0x7F800000u;
    *(device uint *)arguments.first = sum_bits, *(device uint *)arguments.second = sumsq_bits;
}

#pragma endregion Moments

#pragma region Min and Max

/** The candidates for both extremes, by key and first position, 0 on a side with no value. */
template <typename input_type_>
struct nk_reduce_minmax_metal {
    using input_t = input_type_;
    using raw_t = typename input_type_::raw_t;
    typename input_type_::key_t min_key, max_key;
    ulong min_position, max_position;

    void add(raw_t bits, ulong position) {
        if (input_type_::has_order(bits)) merge({input_type_::key(bits), input_type_::key(bits), position, position});
    }

    /** Folds @p other in, keeping the first position among equal keys. */
    void merge(nk_reduce_minmax_metal other) {
        if (other.min_position && (!min_position || other.min_key < min_key ||
                                   (other.min_key == min_key && other.min_position < min_position)))
            min_key = other.min_key, min_position = other.min_position;
        if (other.max_position && (!max_position || other.max_key > max_key ||
                                   (other.max_key == max_key && other.max_position < max_position)))
            max_key = other.max_key, max_position = other.max_position;
    }

    /** The bits at @p position, or the @p sentinel if no value took part or the one there ties with
     *  it, as the serial kernels report. */
    static raw_t extreme(constant nk_reduce_arguments_metal_t &arguments, ulong position, raw_t sentinel) {
        if (!position) return sentinel;
        uint const dimensions = input_type_::dimensions_per_value;
        raw_t const raw = nk_reduce_load_metal_<raw_t>(arguments, (position - 1) / dimensions);
        raw_t const bits = input_type_::unpack(raw, uint((position - 1) % dimensions));
        return input_type_::key(bits) == input_type_::key(sentinel) ? sentinel : bits;
    }
    void store(constant nk_reduce_arguments_metal_t &arguments) {
        *(device raw_t *)arguments.first = extreme(arguments, min_position, input_type_::min_sentinel);
        *(device raw_t *)arguments.second = extreme(arguments, max_position, input_type_::max_sentinel);
        // The position 0 of a side with no value wraps into the largest index
        *(device ulong *)arguments.first_index = min_position - 1;
        *(device ulong *)arguments.second_index = max_position - 1;
    }
};

template [[host_name("nk_reduce_minmax_f32_metal_kernel_")]] kernel void
nk_reduce_metal_<nk_reduce_minmax_metal<nk_reduce_f32_metal_t>>(constant nk_reduce_arguments_metal_t &, device uchar *,
                                                                uint, uint, uint, uint);
template [[host_name("nk_reduce_minmax_f16_metal_kernel_")]] kernel void
nk_reduce_metal_<nk_reduce_minmax_metal<nk_reduce_f16_metal_t>>(constant nk_reduce_arguments_metal_t &, device uchar *,
                                                                uint, uint, uint, uint);
template [[host_name("nk_reduce_minmax_bf16_metal_kernel_")]] kernel void
nk_reduce_metal_<nk_reduce_minmax_metal<nk_reduce_bf16_metal_t>>(constant nk_reduce_arguments_metal_t &, device uchar *,
                                                                 uint, uint, uint, uint);
template [[host_name("nk_reduce_minmax_e4m3_metal_kernel_")]] kernel void
nk_reduce_metal_<nk_reduce_minmax_metal<nk_reduce_e4m3_metal_t>>(constant nk_reduce_arguments_metal_t &, device uchar *,
                                                                 uint, uint, uint, uint);
template [[host_name("nk_reduce_minmax_e5m2_metal_kernel_")]] kernel void
nk_reduce_metal_<nk_reduce_minmax_metal<nk_reduce_e5m2_metal_t>>(constant nk_reduce_arguments_metal_t &, device uchar *,
                                                                 uint, uint, uint, uint);
template [[host_name("nk_reduce_minmax_e2m3_metal_kernel_")]] kernel void
nk_reduce_metal_<nk_reduce_minmax_metal<nk_reduce_e2m3_metal_t>>(constant nk_reduce_arguments_metal_t &, device uchar *,
                                                                 uint, uint, uint, uint);
template [[host_name("nk_reduce_minmax_e3m2_metal_kernel_")]] kernel void
nk_reduce_metal_<nk_reduce_minmax_metal<nk_reduce_e3m2_metal_t>>(constant nk_reduce_arguments_metal_t &, device uchar *,
                                                                 uint, uint, uint, uint);
template [[host_name("nk_reduce_minmax_i8_metal_kernel_")]] kernel void
nk_reduce_metal_<nk_reduce_minmax_metal<nk_reduce_i8_metal_t>>(constant nk_reduce_arguments_metal_t &, device uchar *,
                                                               uint, uint, uint, uint);
template [[host_name("nk_reduce_minmax_u8_metal_kernel_")]] kernel void
nk_reduce_metal_<nk_reduce_minmax_metal<nk_reduce_u8_metal_t>>(constant nk_reduce_arguments_metal_t &, device uchar *,
                                                               uint, uint, uint, uint);
template [[host_name("nk_reduce_minmax_i16_metal_kernel_")]] kernel void
nk_reduce_metal_<nk_reduce_minmax_metal<nk_reduce_i16_metal_t>>(constant nk_reduce_arguments_metal_t &, device uchar *,
                                                                uint, uint, uint, uint);
template [[host_name("nk_reduce_minmax_u16_metal_kernel_")]] kernel void
nk_reduce_metal_<nk_reduce_minmax_metal<nk_reduce_u16_metal_t>>(constant nk_reduce_arguments_metal_t &, device uchar *,
                                                                uint, uint, uint, uint);
template [[host_name("nk_reduce_minmax_i32_metal_kernel_")]] kernel void
nk_reduce_metal_<nk_reduce_minmax_metal<nk_reduce_i32_metal_t>>(constant nk_reduce_arguments_metal_t &, device uchar *,
                                                                uint, uint, uint, uint);
template [[host_name("nk_reduce_minmax_u32_metal_kernel_")]] kernel void
nk_reduce_metal_<nk_reduce_minmax_metal<nk_reduce_u32_metal_t>>(constant nk_reduce_arguments_metal_t &, device uchar *,
                                                                uint, uint, uint, uint);
template [[host_name("nk_reduce_minmax_i64_metal_kernel_")]] kernel void
nk_reduce_metal_<nk_reduce_minmax_metal<nk_reduce_i64_metal_t>>(constant nk_reduce_arguments_metal_t &, device uchar *,
                                                                uint, uint, uint, uint);
template [[host_name("nk_reduce_minmax_u64_metal_kernel_")]] kernel void
nk_reduce_metal_<nk_reduce_minmax_metal<nk_reduce_u64_metal_t>>(constant nk_reduce_arguments_metal_t &, device uchar *,
                                                                uint, uint, uint, uint);
template [[host_name("nk_reduce_minmax_i4_metal_kernel_")]] kernel void
nk_reduce_metal_<nk_reduce_minmax_metal<nk_reduce_i4_metal_t>>(constant nk_reduce_arguments_metal_t &, device uchar *,
                                                               uint, uint, uint, uint);
template [[host_name("nk_reduce_minmax_u4_metal_kernel_")]] kernel void
nk_reduce_metal_<nk_reduce_minmax_metal<nk_reduce_u4_metal_t>>(constant nk_reduce_arguments_metal_t &, device uchar *,
                                                               uint, uint, uint, uint);
template [[host_name("nk_reduce_minmax_u1_metal_kernel_")]] kernel void
nk_reduce_metal_<nk_reduce_minmax_metal<nk_reduce_u1_metal_t>>(constant nk_reduce_arguments_metal_t &, device uchar *,
                                                               uint, uint, uint, uint);
#pragma endregion Min and Max
