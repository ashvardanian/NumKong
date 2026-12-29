/**
 *  @file include/numkong/cast/serial.h
 *  @author Ash Vardanian
 *  @date October 8, 2023
 *  @brief SWAR-accelerated type conversions for SIMD-free CPUs.
 */
#ifndef NUMKONG_CAST_SERIAL_H
#define NUMKONG_CAST_SERIAL_H

#include "numkong/types.h" // `nk_e4m3_t`

#if defined(__cplusplus)
extern "C" {
#endif

/*  GCC inlines a helper only into callers whose targets include its own, so serial code builds at
 *  the Armv8-A floor. */
#if defined(__GNUC__) && !defined(__clang__) && NUMKONG_ARCH_ARM64_
#pragma GCC push_options
#pragma GCC target("arch=armv8-a")
#endif

#pragma region Type Punned Loads and Stores

/** A native-order word at any address, may-alias on both sides to reach into vector unions. */
NUMKONG_INLINE void nk_load_u16_serial_(void const *src, nk_u16_t *dst) {
    *(nk_u16_unaligned_t *)dst = *(nk_u16_unaligned_t const *)src;
}
NUMKONG_INLINE void nk_load_u32_serial_(void const *src, nk_u32_t *dst) {
    *(nk_u32_unaligned_t *)dst = *(nk_u32_unaligned_t const *)src;
}
NUMKONG_INLINE void nk_load_u64_serial_(void const *src, nk_u64_t *dst) {
    *(nk_u64_unaligned_t *)dst = *(nk_u64_unaligned_t const *)src;
}
NUMKONG_INLINE void nk_store_u16_serial_(nk_u16_t const *src, void *dst) {
    *(nk_u16_unaligned_t *)dst = *(nk_u16_unaligned_t const *)src;
}
NUMKONG_INLINE void nk_store_u32_serial_(nk_u32_t const *src, void *dst) {
    *(nk_u32_unaligned_t *)dst = *(nk_u32_unaligned_t const *)src;
}
NUMKONG_INLINE void nk_store_u64_serial_(nk_u64_t const *src, void *dst) {
    *(nk_u64_unaligned_t *)dst = *(nk_u64_unaligned_t const *)src;
}

/** Reads the first @p bytes, at most 16, as two native words in memory order, zeros past them,
 *  never reading beyond. */
NUMKONG_INLINE void nk_partial_load_b128_words_serial_(void const *source, nk_u64_t *low, nk_u64_t *high,
                                                       nk_size_t bytes) {
    nk_byte_t const *s = (nk_byte_t const *)source;
    nk_u64_t first = 0, second = 0;
    nk_u32_t head_u32, tail_u32;
    nk_u16_t head_u16, tail_u16;
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
    if (bytes < 2) first = bytes ? (nk_u64_t)s[0] << 56 : 0;
    else if (bytes < 4)
        nk_load_u16_serial_(s, &head_u16), nk_load_u16_serial_(s + bytes - 2, &tail_u16),
            first = (nk_u64_t)head_u16 << 48 | (nk_u64_t)tail_u16 << (64 - 8 * bytes);
    else if (bytes <= 8)
        nk_load_u32_serial_(s, &head_u32), nk_load_u32_serial_(s + bytes - 4, &tail_u32),
            first = (nk_u64_t)head_u32 << 32 | (nk_u64_t)tail_u32 << (64 - 8 * bytes);
    else nk_load_u64_serial_(s, &first), nk_load_u64_serial_(s + bytes - 8, &second), second <<= 8 * (16 - bytes);
#else
    if (bytes < 2) first = bytes ? s[0] : 0;
    else if (bytes < 4)
        nk_load_u16_serial_(s, &head_u16), nk_load_u16_serial_(s + bytes - 2, &tail_u16),
            first = head_u16 | (nk_u64_t)tail_u16 << (8 * (bytes - 2));
    else if (bytes <= 8)
        nk_load_u32_serial_(s, &head_u32), nk_load_u32_serial_(s + bytes - 4, &tail_u32),
            first = head_u32 | (nk_u64_t)tail_u32 << (8 * (bytes - 4));
    else nk_load_u64_serial_(s, &first), nk_load_u64_serial_(s + bytes - 8, &second), second >>= 8 * (16 - bytes);
#endif
    *(nk_u64_unaligned_t *)low = first, *(nk_u64_unaligned_t *)high = second;
}

/** Writes the first @p bytes, at most 16, of two native words in memory order, never writing
 *  beyond. */
NUMKONG_INLINE void nk_partial_store_b128_words_serial_(nk_u64_t const *low, nk_u64_t const *high, void *destination,
                                                        nk_size_t bytes) {
    nk_byte_t *d = (nk_byte_t *)destination;
    nk_size_t const offset = bytes > 8 ? 8 : 0, rest = bytes - offset;
    nk_u64_t const word = offset ? *(nk_u64_unaligned_t const *)high : *(nk_u64_unaligned_t const *)low;
    nk_u32_t head_u32, tail_u32;
    nk_u16_t head_u16, tail_u16;
    if (offset) nk_store_u64_serial_(low, d), d += offset;
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
    if (rest == 8) nk_store_u64_serial_(&word, d);
    else if (rest >= 4)
        head_u32 = (nk_u32_t)(word >> 32), tail_u32 = (nk_u32_t)(word >> (64 - 8 * rest)),
        nk_store_u32_serial_(&head_u32, d), nk_store_u32_serial_(&tail_u32, d + rest - 4);
    else if (rest >= 2)
        head_u16 = (nk_u16_t)(word >> 48), tail_u16 = (nk_u16_t)(word >> (64 - 8 * rest)),
        nk_store_u16_serial_(&head_u16, d), nk_store_u16_serial_(&tail_u16, d + rest - 2);
    else if (rest) d[0] = (nk_byte_t)(word >> 56);
#else
    if (rest == 8) nk_store_u64_serial_(&word, d);
    else if (rest >= 4)
        head_u32 = (nk_u32_t)word, tail_u32 = (nk_u32_t)(word >> (8 * (rest - 4))), nk_store_u32_serial_(&head_u32, d),
        nk_store_u32_serial_(&tail_u32, d + rest - 4);
    else if (rest >= 2)
        head_u16 = (nk_u16_t)word, tail_u16 = (nk_u16_t)(word >> (8 * (rest - 2))), nk_store_u16_serial_(&head_u16, d),
        nk_store_u16_serial_(&tail_u16, d + rest - 2);
    else if (rest) d[0] = (nk_byte_t)word;
#endif
}

/** Type-agnostic 32-bit full load (scalar). */
NUMKONG_INLINE void nk_load_b32_serial_(void const *src, nk_b32_vec_t *dst) { nk_load_u32_serial_(src, &dst->u32); }

/** Type-agnostic 64-bit full load. */
NUMKONG_INLINE void nk_load_b64_serial_(void const *src, nk_b64_vec_t *dst) { nk_load_u64_serial_(src, &dst->u64); }

/** Type-agnostic 128-bit full load. */
NUMKONG_INLINE void nk_load_b128_serial_(void const *src, nk_b128_vec_t *dst) {
    nk_byte_t const *s = (nk_byte_t const *)src;
    nk_load_u64_serial_(s, &dst->u64s[0]), nk_load_u64_serial_(s + 8, &dst->u64s[1]);
}

/** Type-agnostic 256-bit full load. */
NUMKONG_INLINE void nk_load_b256_serial_(void const *src, nk_b256_vec_t *dst) {
    nk_byte_t const *s = (nk_byte_t const *)src;
    nk_load_u64_serial_(s, &dst->u64s[0]), nk_load_u64_serial_(s + 8, &dst->u64s[1]);
    nk_load_u64_serial_(s + 16, &dst->u64s[2]), nk_load_u64_serial_(s + 24, &dst->u64s[3]);
}

/** Type-agnostic 32-bit full store (scalar). */
NUMKONG_INLINE void nk_store_b32_serial_(nk_b32_vec_t const *src, void *dst) { nk_store_u32_serial_(&src->u32, dst); }

/** Type-agnostic 64-bit full store (scalar). */
NUMKONG_INLINE void nk_store_b64_serial_(nk_b64_vec_t const *src, void *dst) { nk_store_u64_serial_(&src->u64, dst); }

/** Type-agnostic 128-bit full store. */
NUMKONG_INLINE void nk_store_b128_serial_(nk_b128_vec_t const *src, void *dst) {
    nk_byte_t *d = (nk_byte_t *)dst;
    nk_store_u64_serial_(&src->u64s[0], d), nk_store_u64_serial_(&src->u64s[1], d + 8);
}

/** Type-agnostic 256-bit full store. */
NUMKONG_INLINE void nk_store_b256_serial_(nk_b256_vec_t const *src, void *dst) {
    nk_byte_t *d = (nk_byte_t *)dst;
    nk_store_u64_serial_(&src->u64s[0], d), nk_store_u64_serial_(&src->u64s[1], d + 8);
    nk_store_u64_serial_(&src->u64s[2], d + 16), nk_store_u64_serial_(&src->u64s[3], d + 24);
}

/** Partial load of @p n bytes, up to 16, into a 128-bit vector, zeros past them. */
NUMKONG_INLINE void nk_partial_load_b8x16_serial_(void const *src, nk_b128_vec_t *dst, nk_size_t n) {
    nk_partial_load_b128_words_serial_(src, &dst->u64s[0], &dst->u64s[1], n < 16 ? n : 16);
}

/** Partial store of @p n bytes, up to 16, from a 128-bit vector. */
NUMKONG_INLINE void nk_partial_store_b8x16_serial_(nk_b128_vec_t const *src, void *dst, nk_size_t n) {
    nk_byte_t *d = (nk_byte_t *)dst;
    switch (n) {
    default:
    case 16: d[15] = src->u8s[15]; // fallthrough
    case 15: d[14] = src->u8s[14]; // fallthrough
    case 14: d[13] = src->u8s[13]; // fallthrough
    case 13: d[12] = src->u8s[12]; // fallthrough
    case 12: d[11] = src->u8s[11]; // fallthrough
    case 11: d[10] = src->u8s[10]; // fallthrough
    case 10: d[9] = src->u8s[9];   // fallthrough
    case 9: d[8] = src->u8s[8];    // fallthrough
    case 8: d[7] = src->u8s[7];    // fallthrough
    case 7: d[6] = src->u8s[6];    // fallthrough
    case 6: d[5] = src->u8s[5];    // fallthrough
    case 5: d[4] = src->u8s[4];    // fallthrough
    case 4: d[3] = src->u8s[3];    // fallthrough
    case 3: d[2] = src->u8s[2];    // fallthrough
    case 2: d[1] = src->u8s[1];    // fallthrough
    case 1: d[0] = src->u8s[0];    // fallthrough
    case 0: break;
    }
}

/** Partial load of @p n bytes, up to 32, into a 256-bit vector, zeros past them. */
NUMKONG_INLINE void nk_partial_load_b8x32_serial_(void const *src, nk_b256_vec_t *dst, nk_size_t n) {
    nk_byte_t const *s = (nk_byte_t const *)src;
    nk_size_t const bytes = n < 32 ? n : 32, offset = bytes > 16 ? 16 : 0;
    nk_u64_t first = 0, second = 0, low, high;
    if (offset) nk_load_u64_serial_(s, &first), nk_load_u64_serial_(s + 8, &second);
    nk_partial_load_b128_words_serial_(s + offset, &low, &high, bytes - offset);
    dst->u64s[0] = offset ? first : low, dst->u64s[1] = offset ? second : high;
    dst->u64s[2] = offset ? low : 0, dst->u64s[3] = offset ? high : 0;
}

/** Partial store of @p n bytes, up to 32, from a 256-bit vector. */
NUMKONG_INLINE void nk_partial_store_b8x32_serial_(nk_b256_vec_t const *src, void *dst, nk_size_t n) {
    nk_byte_t *d = (nk_byte_t *)dst;
    switch (n) {
    default:
    case 32: d[31] = src->u8s[31]; // fallthrough
    case 31: d[30] = src->u8s[30]; // fallthrough
    case 30: d[29] = src->u8s[29]; // fallthrough
    case 29: d[28] = src->u8s[28]; // fallthrough
    case 28: d[27] = src->u8s[27]; // fallthrough
    case 27: d[26] = src->u8s[26]; // fallthrough
    case 26: d[25] = src->u8s[25]; // fallthrough
    case 25: d[24] = src->u8s[24]; // fallthrough
    case 24: d[23] = src->u8s[23]; // fallthrough
    case 23: d[22] = src->u8s[22]; // fallthrough
    case 22: d[21] = src->u8s[21]; // fallthrough
    case 21: d[20] = src->u8s[20]; // fallthrough
    case 20: d[19] = src->u8s[19]; // fallthrough
    case 19: d[18] = src->u8s[18]; // fallthrough
    case 18: d[17] = src->u8s[17]; // fallthrough
    case 17: d[16] = src->u8s[16]; // fallthrough
    case 16: d[15] = src->u8s[15]; // fallthrough
    case 15: d[14] = src->u8s[14]; // fallthrough
    case 14: d[13] = src->u8s[13]; // fallthrough
    case 13: d[12] = src->u8s[12]; // fallthrough
    case 12: d[11] = src->u8s[11]; // fallthrough
    case 11: d[10] = src->u8s[10]; // fallthrough
    case 10: d[9] = src->u8s[9];   // fallthrough
    case 9: d[8] = src->u8s[8];    // fallthrough
    case 8: d[7] = src->u8s[7];    // fallthrough
    case 7: d[6] = src->u8s[6];    // fallthrough
    case 6: d[5] = src->u8s[5];    // fallthrough
    case 5: d[4] = src->u8s[4];    // fallthrough
    case 4: d[3] = src->u8s[3];    // fallthrough
    case 3: d[2] = src->u8s[2];    // fallthrough
    case 2: d[1] = src->u8s[1];    // fallthrough
    case 1: d[0] = src->u8s[0];    // fallthrough
    case 0: break;
    }
}

/** Partial load of @p n bytes, up to 8, into a 64-bit vector, zeros past them. */
NUMKONG_INLINE void nk_partial_load_b8x8_serial_(void const *src, nk_b64_vec_t *dst, nk_size_t n) {
    nk_byte_t const *s = (nk_byte_t const *)src;
    dst->u64 = 0;
    switch (n) {
    default:
    case 8: dst->u8s[7] = s[7]; // fallthrough
    case 7: dst->u8s[6] = s[6]; // fallthrough
    case 6: dst->u8s[5] = s[5]; // fallthrough
    case 5: dst->u8s[4] = s[4]; // fallthrough
    case 4: dst->u8s[3] = s[3]; // fallthrough
    case 3: dst->u8s[2] = s[2]; // fallthrough
    case 2: dst->u8s[1] = s[1]; // fallthrough
    case 1: dst->u8s[0] = s[0]; // fallthrough
    case 0: break;
    }
}

/** Partial store of @p n bytes, up to 8, from a 64-bit vector. */
NUMKONG_INLINE void nk_partial_store_b8x8_serial_(nk_b64_vec_t const *src, void *dst, nk_size_t n) {
    nk_byte_t *d = (nk_byte_t *)dst;
    switch (n) {
    default:
    case 8: d[7] = src->u8s[7]; // fallthrough
    case 7: d[6] = src->u8s[6]; // fallthrough
    case 6: d[5] = src->u8s[5]; // fallthrough
    case 5: d[4] = src->u8s[4]; // fallthrough
    case 4: d[3] = src->u8s[3]; // fallthrough
    case 3: d[2] = src->u8s[2]; // fallthrough
    case 2: d[1] = src->u8s[1]; // fallthrough
    case 1: d[0] = src->u8s[0]; // fallthrough
    case 0: break;
    }
}

/** Partial load of @p n bytes, up to 4, into a 32-bit vector, zeros past them. */
NUMKONG_INLINE void nk_partial_load_b8x4_serial_(void const *src, nk_b32_vec_t *dst, nk_size_t n) {
    nk_byte_t const *s = (nk_byte_t const *)src;
    nk_b32_vec_t word = {0};
    switch (n) {
    default:
    case 4: word.u8s[3] = s[3]; // fallthrough
    case 3: word.u8s[2] = s[2]; // fallthrough
    case 2: word.u8s[1] = s[1]; // fallthrough
    case 1: word.u8s[0] = s[0]; // fallthrough
    case 0: break;
    }
    dst->u32 = word.u32;
}

/** Partial store of @p n bytes, up to 4, from a 32-bit vector. */
NUMKONG_INLINE void nk_partial_store_b8x4_serial_(nk_b32_vec_t const *src, void *dst, nk_size_t n) {
    nk_byte_t *d = (nk_byte_t *)dst;
    switch (n) {
    default:
    case 4: d[3] = src->u8s[3]; // fallthrough
    case 3: d[2] = src->u8s[2]; // fallthrough
    case 2: d[1] = src->u8s[1]; // fallthrough
    case 1: d[0] = src->u8s[0]; // fallthrough
    case 0: break;
    }
}

/** Partial load of @p n 16-bit values, up to 4, into a 64-bit vector, zeros past them. */
NUMKONG_INLINE void nk_partial_load_b16x4_serial_(void const *src, nk_b64_vec_t *dst, nk_size_t n) {
    nk_byte_t const *s = (nk_byte_t const *)src;
    dst->u64 = 0;
    switch (n) {
    default:
    case 4: nk_load_u16_serial_(s + 6, &dst->u16s[3]); // fallthrough
    case 3: nk_load_u16_serial_(s + 4, &dst->u16s[2]); // fallthrough
    case 2: nk_load_u16_serial_(s + 2, &dst->u16s[1]); // fallthrough
    case 1: nk_load_u16_serial_(s, &dst->u16s[0]);     // fallthrough
    case 0: break;
    }
}

/** Partial store of @p n 16-bit values, up to 4, from a 64-bit vector. */
NUMKONG_INLINE void nk_partial_store_b16x4_serial_(nk_b64_vec_t const *src, void *dst, nk_size_t n) {
    nk_byte_t *d = (nk_byte_t *)dst;
    switch (n) {
    default:
    case 4: nk_store_u16_serial_(&src->u16s[3], d + 6); // fallthrough
    case 3: nk_store_u16_serial_(&src->u16s[2], d + 4); // fallthrough
    case 2: nk_store_u16_serial_(&src->u16s[1], d + 2); // fallthrough
    case 1: nk_store_u16_serial_(&src->u16s[0], d);     // fallthrough
    case 0: break;
    }
}

/** Partial load of @p n 16-bit values, up to 8, into a 128-bit vector, zeros past them. */
NUMKONG_INLINE void nk_partial_load_b16x8_serial_(void const *src, nk_b128_vec_t *dst, nk_size_t n) {
    nk_partial_load_b128_words_serial_(src, &dst->u64s[0], &dst->u64s[1], (n < 8 ? n : 8) * sizeof(nk_u16_t));
}

/** Partial store of @p n 16-bit values, up to 8, from a 128-bit vector. */
NUMKONG_INLINE void nk_partial_store_b16x8_serial_(nk_b128_vec_t const *src, void *dst, nk_size_t n) {
    nk_byte_t *d = (nk_byte_t *)dst;
    switch (n) {
    default:
    case 8: nk_store_u16_serial_(&src->u16s[7], d + 14); // fallthrough
    case 7: nk_store_u16_serial_(&src->u16s[6], d + 12); // fallthrough
    case 6: nk_store_u16_serial_(&src->u16s[5], d + 10); // fallthrough
    case 5: nk_store_u16_serial_(&src->u16s[4], d + 8);  // fallthrough
    case 4: nk_store_u16_serial_(&src->u16s[3], d + 6);  // fallthrough
    case 3: nk_store_u16_serial_(&src->u16s[2], d + 4);  // fallthrough
    case 2: nk_store_u16_serial_(&src->u16s[1], d + 2);  // fallthrough
    case 1: nk_store_u16_serial_(&src->u16s[0], d);      // fallthrough
    case 0: break;
    }
}

/** Partial load of @p n 16-bit values, up to 16, into a 256-bit vector, zeros past them. */
NUMKONG_INLINE void nk_partial_load_b16x16_serial_(void const *src, nk_b256_vec_t *dst, nk_size_t n) {
    nk_partial_load_b8x32_serial_(src, dst, (n < 16 ? n : 16) * sizeof(nk_u16_t));
}

/** Partial store of @p n 16-bit values, up to 16, from a 256-bit vector. */
NUMKONG_INLINE void nk_partial_store_b16x16_serial_(nk_b256_vec_t const *src, void *dst, nk_size_t n) {
    nk_byte_t *d = (nk_byte_t *)dst;
    switch (n) {
    default:
    case 16: nk_store_u16_serial_(&src->u16s[15], d + 30); // fallthrough
    case 15: nk_store_u16_serial_(&src->u16s[14], d + 28); // fallthrough
    case 14: nk_store_u16_serial_(&src->u16s[13], d + 26); // fallthrough
    case 13: nk_store_u16_serial_(&src->u16s[12], d + 24); // fallthrough
    case 12: nk_store_u16_serial_(&src->u16s[11], d + 22); // fallthrough
    case 11: nk_store_u16_serial_(&src->u16s[10], d + 20); // fallthrough
    case 10: nk_store_u16_serial_(&src->u16s[9], d + 18);  // fallthrough
    case 9: nk_store_u16_serial_(&src->u16s[8], d + 16);   // fallthrough
    case 8: nk_store_u16_serial_(&src->u16s[7], d + 14);   // fallthrough
    case 7: nk_store_u16_serial_(&src->u16s[6], d + 12);   // fallthrough
    case 6: nk_store_u16_serial_(&src->u16s[5], d + 10);   // fallthrough
    case 5: nk_store_u16_serial_(&src->u16s[4], d + 8);    // fallthrough
    case 4: nk_store_u16_serial_(&src->u16s[3], d + 6);    // fallthrough
    case 3: nk_store_u16_serial_(&src->u16s[2], d + 4);    // fallthrough
    case 2: nk_store_u16_serial_(&src->u16s[1], d + 2);    // fallthrough
    case 1: nk_store_u16_serial_(&src->u16s[0], d);        // fallthrough
    case 0: break;
    }
}

/** Partial load of @p n 32-bit values, up to 2, into a 64-bit vector, zeros past them. */
NUMKONG_INLINE void nk_partial_load_b32x2_serial_(void const *src, nk_b64_vec_t *dst, nk_size_t n) {
    nk_byte_t const *s = (nk_byte_t const *)src;
    dst->u64 = 0;
    switch (n) {
    default:
    case 2: nk_load_u32_serial_(s + 4, &dst->u32s[1]); // fallthrough
    case 1: nk_load_u32_serial_(s, &dst->u32s[0]);     // fallthrough
    case 0: break;
    }
}

/** Partial load of @p n 32-bit values, up to 4, into a 128-bit vector, zeros past them. */
NUMKONG_INLINE void nk_partial_load_b32x4_serial_(void const *src, nk_b128_vec_t *dst, nk_size_t n) {
    nk_partial_load_b128_words_serial_(src, &dst->u64s[0], &dst->u64s[1], (n < 4 ? n : 4) * sizeof(nk_u32_t));
}

/** Partial store of @p n 32-bit values, up to 4, from a 128-bit vector. */
NUMKONG_INLINE void nk_partial_store_b32x4_serial_(nk_b128_vec_t const *src, void *dst, nk_size_t n) {
    nk_partial_store_b128_words_serial_(&src->u64s[0], &src->u64s[1], dst, (n < 4 ? n : 4) * sizeof(nk_u32_t));
}

/** Partial load of @p n 32-bit values, up to 8, into a 256-bit vector, zeros past them. */
NUMKONG_INLINE void nk_partial_load_b32x8_serial_(void const *src, nk_b256_vec_t *dst, nk_size_t n) {
    nk_partial_load_b8x32_serial_(src, dst, (n < 8 ? n : 8) * sizeof(nk_u32_t));
}

/** Partial store of @p n 32-bit values, up to 8, from a 256-bit vector. */
NUMKONG_INLINE void nk_partial_store_b32x8_serial_(nk_b256_vec_t const *src, void *dst, nk_size_t n) {
    nk_byte_t *d = (nk_byte_t *)dst;
    nk_size_t const bytes = (n < 8 ? n : 8) * sizeof(nk_u32_t), offset = bytes > 16 ? 16 : 0;
    nk_u64_t const first = src->u64s[0], second = src->u64s[1];
    nk_u64_t const low = offset ? src->u64s[2] : first, high = offset ? src->u64s[3] : second;
    if (offset) nk_store_u64_serial_(&first, d), nk_store_u64_serial_(&second, d + 8);
    nk_partial_store_b128_words_serial_(&low, &high, d + offset, bytes - offset);
}

/** Partial load of @p n 64-bit values, up to 2, into a 128-bit vector, zeros past them. */
NUMKONG_INLINE void nk_partial_load_b64x2_serial_(void const *src, nk_b128_vec_t *dst, nk_size_t n) {
    nk_byte_t const *s = (nk_byte_t const *)src;
    dst->u64s[0] = 0, dst->u64s[1] = 0;
    switch (n) {
    default:
    case 2: nk_load_u64_serial_(s + 8, &dst->u64s[1]); // fallthrough
    case 1: nk_load_u64_serial_(s, &dst->u64s[0]);     // fallthrough
    case 0: break;
    }
}

/** Partial store of @p n 64-bit values, up to 2, from a 128-bit vector. */
NUMKONG_INLINE void nk_partial_store_b64x2_serial_(nk_b128_vec_t const *src, void *dst, nk_size_t n) {
    nk_partial_store_b128_words_serial_(&src->u64s[0], &src->u64s[1], dst, (n < 2 ? n : 2) * sizeof(nk_u64_t));
}

/** Partial load of @p n 64-bit values, up to 4, into a 256-bit vector, zeros past them. */
NUMKONG_INLINE void nk_partial_load_b64x4_serial_(void const *src, nk_b256_vec_t *dst, nk_size_t n) {
    nk_byte_t const *s = (nk_byte_t const *)src;
    dst->u64s[0] = 0, dst->u64s[1] = 0, dst->u64s[2] = 0, dst->u64s[3] = 0;
    switch (n) {
    default:
    case 4: nk_load_u64_serial_(s + 24, &dst->u64s[3]); // fallthrough
    case 3: nk_load_u64_serial_(s + 16, &dst->u64s[2]); // fallthrough
    case 2: nk_load_u64_serial_(s + 8, &dst->u64s[1]);  // fallthrough
    case 1: nk_load_u64_serial_(s, &dst->u64s[0]);      // fallthrough
    case 0: break;
    }
}

/** Partial store of @p n 64-bit values, up to 4, from a 256-bit vector. */
NUMKONG_INLINE void nk_partial_store_b64x4_serial_(nk_b256_vec_t const *src, void *dst, nk_size_t n) {
    nk_partial_store_b32x8_serial_(src, dst, (n < 4 ? n : 4) * 2);
}

/** Partial load of @p n 4-bit nibbles, up to 16, into a 64-bit vector, in whole bytes. */
NUMKONG_INLINE void nk_partial_load_b4x16_serial_(void const *src, nk_b64_vec_t *dst, nk_size_t n) {
    nk_u64_t high;
    nk_partial_load_b128_words_serial_(src, &dst->u64, &high, (n < 16 ? n : 16) / NUMKONG_NIBBLES_PER_BYTE);
}

/** Partial load of @p n 4-bit nibbles, up to 32, into a 128-bit vector, in whole bytes. */
NUMKONG_INLINE void nk_partial_load_b4x32_serial_(void const *src, nk_b128_vec_t *dst, nk_size_t n) {
    nk_partial_load_b8x16_serial_(src, dst, n / NUMKONG_NIBBLES_PER_BYTE);
}

/** Partial load of @p n 4-bit nibbles, up to 64, into a 256-bit vector, in whole bytes. */
NUMKONG_INLINE void nk_partial_load_b4x64_serial_(void const *src, nk_b256_vec_t *dst, nk_size_t n) {
    nk_partial_load_b8x32_serial_(src, dst, n / NUMKONG_NIBBLES_PER_BYTE);
}

/** Partial load of @p n_bits bits, up to 128, into a 128-bit vector, in whole bytes. */
NUMKONG_INLINE void nk_partial_load_b1x128_serial_(void const *src, nk_b128_vec_t *dst, nk_size_t n_bits) {
    nk_partial_load_b8x16_serial_(src, dst, n_bits / NUMKONG_BITS_PER_BYTE);
}

/** Partial load of @p n_bits bits, up to 256, into a 256-bit vector, in whole bytes. */
NUMKONG_INLINE void nk_partial_load_b1x256_serial_(void const *src, nk_b256_vec_t *dst, nk_size_t n_bits) {
    nk_partial_load_b8x32_serial_(src, dst, n_bits / NUMKONG_BITS_PER_BYTE);
}

/** Strided partial load for 32-bit elements (4 max) into 128-bit vector. */
NUMKONG_INLINE void nk_strided_load_b32x4_serial_(void const *src, nk_size_t stride_elements, nk_b128_vec_t *dst,
                                                  nk_size_t n) {
    dst->u64s[0] = 0, dst->u64s[1] = 0;
    nk_byte_t const *s = (nk_byte_t const *)src;
    nk_size_t const stride_bytes = stride_elements * sizeof(nk_u32_t);
    for (nk_size_t i = 0; i < n && i < 4; ++i) nk_load_u32_serial_(s + i * stride_bytes, &dst->u32s[i]);
}

/** Strided partial load for 16-bit elements (8 max) into 128-bit vector. */
NUMKONG_INLINE void nk_strided_load_b16x8_serial_(void const *src, nk_size_t stride_elements, nk_b128_vec_t *dst,
                                                  nk_size_t n) {
    dst->u64s[0] = 0, dst->u64s[1] = 0;
    nk_byte_t const *s = (nk_byte_t const *)src;
    nk_size_t const stride_bytes = stride_elements * sizeof(nk_u16_t);
    for (nk_size_t i = 0; i < n && i < 8; ++i) nk_load_u16_serial_(s + i * stride_bytes, &dst->u16s[i]);
}

/** Strided partial load for 8-bit elements (16 max) into 128-bit vector. */
NUMKONG_INLINE void nk_strided_load_b8x16_serial_(void const *src, nk_size_t stride_elements, nk_b128_vec_t *dst,
                                                  nk_size_t n) {
    dst->u64s[0] = 0, dst->u64s[1] = 0;
    nk_u8_t const *s = (nk_u8_t const *)src;
    for (nk_size_t i = 0; i < n && i < 16; ++i) dst->u8s[i] = s[i * stride_elements];
}

#pragma endregion Type Punned Loads and Stores

/** Widens one F16 value to F32, exactly, keeping NaN payloads and subnormals. */
NUMKONG_INLINE void nk_f16_to_f32_serial_(nk_f16_t const *src, nk_f32_t *dest) NUMKONG_STREAMABLE_ {
#if NUMKONG_NATIVE_F16
    *dest = (nk_f32_t)(*src);
#else
    unsigned short x;
    nk_copy_bytes_(&x, src, 2);

    unsigned int sign = (x >> 15) & 1;
    unsigned int exponent = (x >> 10) & 0x1F;
    unsigned int mantissa = x & 0x03FF;

    nk_fui32_t conv;

    if (exponent == 0) {
        if (mantissa == 0) {
            // Zero (preserve sign)
            conv.u = sign << 31;
        }
        else {
            // Denormal: value = mantissa × 2⁻²⁴
            // Use FPU normalization, then subtract 24 from exponent
            nk_fui32_t temp;
            temp.f = (float)mantissa;
            conv.u = (sign << 31) | (temp.u - 0x0C000000);
        }
    }
    else if (exponent == 31) {
        // Infinity (mantissa=0) or NaN (mantissa!=0)
        conv.u = (sign << 31) | 0x7F800000 | (mantissa << 13);
    }
    else {
        // Normal: rebias exponent (127-15=112), shift mantissa
        conv.u = (sign << 31) | ((exponent + 112) << 23) | (mantissa << 13);
    }

    *dest = conv.f;
#endif
}

/*  Keep the serial conversions below scalar regardless of build type, as dots/serial.h does:
 *  they are the dispatch floor that runs on every CPU of the architecture. */
#if NUMKONG_TARGET_SERIAL
#if defined(__clang__)
#pragma clang attribute push(__attribute__((noinline)), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC optimize("no-tree-vectorize", "no-tree-slp-vectorize", "no-ipa-cp-clone", "no-inline")
#endif

NUMKONG_API void nk_f16_to_f32_serial(nk_f16_t const *src, nk_f32_t *dest) { nk_f16_to_f32_serial_(src, dest); }

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif
#endif // NUMKONG_TARGET_SERIAL

/** Load 4 × f16 from memory and upcast them to 4 × f32. */
NUMKONG_INLINE void nk_load_f16x4_to_f32x4_serial_(void const *src, nk_b128_vec_t *dst) {
    nk_f16_t const *scalars = (nk_f16_t const *)src;
    nk_f16_to_f32_serial_(scalars + 0, dst->f32s + 0);
    nk_f16_to_f32_serial_(scalars + 1, dst->f32s + 1);
    nk_f16_to_f32_serial_(scalars + 2, dst->f32s + 2);
    nk_f16_to_f32_serial_(scalars + 3, dst->f32s + 3);
}

/** Partial load for up to 4 × f16 with upcast to 4 × f32. */
NUMKONG_INLINE void nk_partial_load_f16x4_to_f32x4_serial_(nk_f16_t const *src, nk_b128_vec_t *dst, nk_size_t n) {
    dst->u64s[0] = 0, dst->u64s[1] = 0;
    switch (n) {
    default:
    case 4: nk_f16_to_f32_serial_(src + 3, dst->f32s + 3); // fallthrough
    case 3: nk_f16_to_f32_serial_(src + 2, dst->f32s + 2); // fallthrough
    case 2: nk_f16_to_f32_serial_(src + 1, dst->f32s + 1); // fallthrough
    case 1: nk_f16_to_f32_serial_(src + 0, dst->f32s + 0); // fallthrough
    case 0: break;
    }
}

/** Narrows one F32 value to F16, rounding to nearest even and keeping NaNs. */
NUMKONG_INLINE void nk_f32_to_f16_serial_(nk_f32_t const *src, nk_f16_t *dest) {
#if NUMKONG_NATIVE_F16
    *dest = (nk_f16_t)(*src);
#else
    nk_fui32_t conv;
    conv.f = *src;

    unsigned int sign = (conv.u >> 31) & 1;
    unsigned int exponent = (conv.u >> 23) & 0xFF;
    unsigned int mantissa = conv.u & 0x007FFFFF;

    unsigned short result;

    if (exponent == 0) {
        // Zero or f32 denormal → f16 zero
        result = (unsigned short)(sign << 15);
    }
    else if (exponent == 255) {
        // Infinity, or a NaN quieted as hardware does, which also keeps a truncated payload nonzero
        unsigned short payload = mantissa ? (unsigned short)((mantissa >> 13) | 0x200) : 0;
        result = (unsigned short)((sign << 15) | 0x7C00 | payload);
    }
    else if (exponent <= 102) {
        // Below or at f16 denormal threshold
        // exp=102 with mant=0 is exactly 2^-25 (tie point, rounds to 0 per round-to-even)
        // exp=102 with mant>0 is above tie point (rounds to smallest denormal 0x0001)
        if (exponent == 102 && mantissa > 0) result = (unsigned short)((sign << 15) | 0x0001);
        else result = (unsigned short)(sign << 15);
    }
    else if (exponent < 113) {
        // F16 denormal range (exp 103-112) with IEEE 754 round-to-nearest-even
        unsigned int shift = 113 - exponent;
        unsigned int shift_amount = shift + 13;
        unsigned long long full_mant = 0x00800000ULL | mantissa;

        // Extract result before rounding
        unsigned int mant = (unsigned int)(full_mant >> shift_amount);

        // IEEE 754 round-to-nearest-even: round up if round_bit is set and
        // (sticky_bits are nonzero OR result is odd)
        unsigned int round_bit = (full_mant >> (shift_amount - 1)) & 1;
        unsigned long long sticky_bits = full_mant & ((1ULL << (shift_amount - 1)) - 1);

        if (round_bit && (sticky_bits || (mant & 1))) mant++;

        result = (unsigned short)((sign << 15) | mant);
    }
    else if (exponent < 143) {
        // Normal f16 range with IEEE 754 round-to-nearest-even
        unsigned int f16_exp = exponent - 112;
        unsigned int f16_mant = mantissa >> 13;

        // IEEE 754 rounding: check round bit (bit 12) and sticky bits (bits 0-11)
        unsigned int round_bit = (mantissa >> 12) & 1;
        unsigned int sticky_bits = mantissa & 0xFFF;

        if (round_bit && (sticky_bits || (f16_mant & 1))) {
            f16_mant++;
            if (f16_mant > 0x3FF) f16_mant = 0, f16_exp++;
        }

        if (f16_exp > 30) result = (unsigned short)((sign << 15) | 0x7C00);
        else result = (unsigned short)((sign << 15) | (f16_exp << 10) | f16_mant);
    }
    else {
        // Overflow → infinity
        result = (unsigned short)((sign << 15) | 0x7C00);
    }

    nk_copy_bytes_(dest, &result, 2);
#endif
}

/** Widens one BF16 value to F32, exactly. */
NUMKONG_INLINE void nk_bf16_to_f32_serial_(nk_bf16_t const *src, nk_f32_t *dest) {
#if NUMKONG_NATIVE_BF16
    *dest = (nk_f32_t)(*src);
#else
    unsigned short x;
    nk_copy_bytes_(&x, src, 2);
    nk_fui32_t conv;
    conv.u = (nk_u32_t)x << 16; // Zero extends the mantissa
    *dest = conv.f;
#endif
}

/** Narrows one F32 value to BF16, rounding to nearest even and keeping NaNs. */
NUMKONG_INLINE void nk_f32_to_bf16_serial_(nk_f32_t const *src, nk_bf16_t *dest) {
#if NUMKONG_NATIVE_BF16
    *dest = (nk_bf16_t)(*src);
#else
    nk_fui32_t conv;
    conv.f = *src;
    // NaN keeps its sign and top payload bits, as rounding could carry it into infinity or zero
    if ((conv.u & 0x7FFFFFFFu) > 0x7F800000u) conv.u = (conv.u >> 16) | 0x0040u;
    else {
        // IEEE 754 round-to-nearest-even: add (0x7FFF + LSB)
        unsigned int lsb = (conv.u >> 16) & 1;
        conv.u += 0x7FFF + lsb;
        conv.u >>= 16;
    }
    // Use an intermediate variable to ensure correct behavior on big-endian systems.
    // Copying directly from `&conv.u` would copy the wrong bytes on big-endian,
    // since the lower 16 bits are at offset 2, not offset 0.
    unsigned short result = (unsigned short)conv.u;
    nk_copy_bytes_(dest, &result, 2);
#endif
}

/** Widens one E4M3FN value to F32, exactly. */
NUMKONG_CONSTEXPR void nk_e4m3_to_f32_serial_(nk_e4m3_t const *src, nk_f32_t *dest) NUMKONG_STREAMABLE_ {
    nk_u8_t raw = *src;
    nk_u32_t sign = (nk_u32_t)(raw & 0x80) << 24;
    nk_u32_t exponent = (raw >> 3) & 0x0Fu;
    nk_u32_t mantissa = raw & 0x07u;
    nk_fui32_t conv;

    if (exponent == 0) {
        if (mantissa == 0) {
            conv.u = sign;
            *dest = conv.f;
            return;
        }
        nk_f32_t value = (nk_f32_t)mantissa * (1.0f / 512.0f);
        *dest = sign ? -value : value;
        return;
    }
    // E4M3FN has no ∞. Only exp=15 && mant=7 is NaN.
    // exp=15 && mant=0..6 are normal values (256, 288, 320, 352, 384, 416, 448).
    if (exponent == 0x0Fu && mantissa == 7) {
        conv.u = sign | 0x7FC00000u; // F32 quiet NaN
        *dest = conv.f;
        return;
    }

    nk_u32_t f32_exponent = (exponent + 120u) << 23;
    nk_u32_t f32_mantissa = mantissa << 20;
    conv.u = sign | f32_exponent | f32_mantissa;
    *dest = conv.f;
}

/** Element @p index of a row of E4M3FN codes, exactly in F32. */
NUMKONG_INLINE nk_f32_t nk_e4m3_load_f32_serial_(nk_u8_t const *row, nk_size_t index) NUMKONG_STREAMABLE_ {
    nk_f32_t value;
    nk_e4m3_to_f32_serial_((nk_e4m3_t const *)row + index, &value);
    return value;
}

/** Narrows one F32 value to E4M3FN, rounding to nearest even and saturating at 448. */
NUMKONG_CONSTEXPR void nk_f32_to_e4m3_serial_(nk_f32_t const *src, nk_e4m3_t *dest) {
    nk_f32_t x = *src;
    nk_fui32_t conv;
    conv.f = x;
    nk_u32_t sign_bit = conv.u >> 31;
    nk_u32_t abs_bits = conv.u & 0x7FFFFFFFu;
    nk_u8_t sign = (nk_u8_t)(sign_bit << 7);

    // NaN → E4M3FN NaN (0x7F or 0xFF)
    if (abs_bits > 0x7F800000u) {
        *dest = (nk_e4m3_t)(sign | 0x7Fu);
        return;
    }
    // Infinity → saturate to max (0x7E or 0xFE), E4M3FN has no ∞
    if (abs_bits == 0x7F800000u) {
        *dest = (nk_e4m3_t)(sign | 0x7Eu);
        return;
    }

    if (abs_bits == 0) {
        *dest = (nk_e4m3_t)sign;
        return;
    }

    nk_f32_t abs_x = sign_bit ? -x : x;

    // Subnormal range: [0, 1/64). Use RNE rounding via scaled * 512.
    // The RNE boundary between 0 and 1/512 is at 0.5/512, not 1/512.
    if (abs_x < (1.0f / 64.0f)) {
        nk_f32_t scaled = abs_x * 512.0f;
        nk_i32_t mant = (nk_i32_t)scaled;
        nk_f32_t frac = scaled - (nk_f32_t)mant;
        if (frac > 0.5f || (frac == 0.5f && (mant & 1))) { ++mant; }
        // If rounds to 8, promote to first normal (exp_field=1, mantissa=0)
        if (mant > 7) {
            *dest = (nk_e4m3_t)(sign | 0x08u);
            return;
        }
        if (mant == 0) { *dest = (nk_e4m3_t)sign; }
        else { *dest = (nk_e4m3_t)(sign | (nk_u8_t)mant); }
        return;
    }

    nk_i32_t exp = (nk_i32_t)((abs_bits >> 23) & 0xFFu) - 127;
    nk_u32_t mantissa = abs_bits & 0x7FFFFFu;
    nk_u32_t significand = (1u << 23) | mantissa;
    nk_i32_t shift = 23 - 3;
    nk_u32_t remainder_mask = (1u << shift) - 1;
    nk_u32_t remainder = significand & remainder_mask;
    nk_u32_t halfway = 1u << (shift - 1);
    nk_u32_t significand_rounded = significand >> shift;
    if (remainder > halfway || (remainder == halfway && (significand_rounded & 1))) { ++significand_rounded; }
    if (significand_rounded == (1u << (3 + 1))) {
        significand_rounded >>= 1;
        ++exp;
    }
    if (exp > 8) {
        // Saturate to max value 448 = 0x7E (exp=15, mantissa=6). Note: 0x7F is NaN in e4m3FN.
        *dest = (nk_e4m3_t)(sign | 0x7Eu);
        return;
    }
    if (exp < -6) {
        nk_f32_t scaled = abs_x * 512.0f;
        nk_i32_t mant = (nk_i32_t)scaled;
        nk_f32_t frac = scaled - (nk_f32_t)mant;
        if (frac > 0.5f || (frac == 0.5f && (mant & 1))) { ++mant; }
        // If rounds to 8, promote to first normal (exp_field=1, mantissa=0)
        if (mant > 7) {
            *dest = (nk_e4m3_t)(sign | 0x08u);
            return;
        }
        if (mant == 0) { *dest = (nk_e4m3_t)sign; }
        else { *dest = (nk_e4m3_t)(sign | (nk_u8_t)mant); }
        return;
    }

    nk_u8_t exp_field = (nk_u8_t)(exp + 7);
    nk_u8_t mant_field = (nk_u8_t)(significand_rounded & 0x07u);
    // For exp_field=15, clamp mantissa to 6 to avoid NaN encoding (0x7F in e4m3FN)
    if (exp_field == 15 && mant_field > 6) { mant_field = 6; }
    *dest = (nk_e4m3_t)(sign | (exp_field << 3) | mant_field);
}

#if NUMKONG_TARGET_SERIAL
#if defined(__clang__)
#pragma clang attribute push(__attribute__((noinline)), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC optimize("no-tree-vectorize", "no-tree-slp-vectorize", "no-ipa-cp-clone", "no-inline")
#endif

NUMKONG_API void nk_f32_to_f16_serial(nk_f32_t const *src, nk_f16_t *dest) { nk_f32_to_f16_serial_(src, dest); }
NUMKONG_API void nk_bf16_to_f32_serial(nk_bf16_t const *src, nk_f32_t *dest) { nk_bf16_to_f32_serial_(src, dest); }
NUMKONG_API void nk_f32_to_bf16_serial(nk_f32_t const *src, nk_bf16_t *dest) { nk_f32_to_bf16_serial_(src, dest); }
NUMKONG_API void nk_e4m3_to_f32_serial(nk_e4m3_t const *src, nk_f32_t *dest) { nk_e4m3_to_f32_serial_(src, dest); }
NUMKONG_API void nk_f32_to_e4m3_serial(nk_f32_t const *src, nk_e4m3_t *dest) { nk_f32_to_e4m3_serial_(src, dest); }

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif
#endif // NUMKONG_TARGET_SERIAL

/**
 *  @brief Convert FP8 E4M3 to IEEE 754 half-precision float.
 *
 *  E4M3 format: 1 sign bit, 4 exponent bits (bias=7), 3 mantissa bits.
 *  F16 format:  1 sign bit, 5 exponent bits (bias=15), 10 mantissa bits.
 *
 *  Conversion notes:
 *  - Normal values: F16_exp = E4M3_exp + 8, mantissa shifted left by 7 bits
 *  - Subnormals: mant × 2⁻⁹ (where 2⁻⁹ = 0x1800 in F16)
 *  - NaN (0x7F): maps to F16 quiet NaN (0x7E00)
 */
NUMKONG_INLINE void nk_e4m3_to_f16_serial_(nk_e4m3_t const *src, nk_f16_t *dest) {
    nk_u8_t raw = *src;
    nk_u16_t sign = ((nk_u16_t)(raw & 0x80)) << 8;
    nk_u16_t mag = raw & 0x7F;
    nk_u16_t mant = raw & 0x07;
    nk_u16_t exp = (raw >> 3) & 0x0F;
    nk_fui16_t result;

    if (mag == 0x7F) {
        result.u = sign | 0x7E00; // NaN
    }
    else if (exp == 0) {
        // Subnormal: mant × 2⁻⁹, where 2⁻⁹ = 0x1800 in F16
        nk_fui16_t scale;
        scale.u = 0x1800;
        nk_fui16_t mant_f16;
        mant_f16.f = (nk_f16_t)mant;
        result.f = mant_f16.f * scale.f;
        result.u |= sign;
    }
    else {
        // Normal: F16 = sign | ((mag << 7) + 0x2000)
        result.u = sign | ((mag << 7) + 0x2000);
    }
    *dest = result.f;
}

/**
 *  @brief Convert FP8 E5M2 to IEEE 754 single-precision float.
 *
 *  E5M2 (FP8) format: 1 sign bit, 5 exponent bits (bias=15), 2 mantissa bits.
 *  Range: [-57344, +57344], supports infinity and NaN (IEEE 754 compatible).
 *  Subnormal values: (-1)ˢ × mantissa × 2⁻¹⁶ = mantissa / 65536.
 *
 *  Special value mappings from E5M2 to F32:
 *
 *  @verbatim
 *      Input        E5M2 Hex  F32 Hex       Description
 *      +0           0x00      0x00000000    Positive zero
 *      -0           0x80      0x80000000    Negative zero
 *      +inf         0x7C      0x7F800000    Positive infinity
 *      -inf         0xFC      0xFF800000    Negative infinity
 *      +NaN         0x7D-7F   0x7FC00000    Quiet NaN, exp = 31, mant ≠ 0
 *      -NaN         0xFD-FF   0xFFC00000    Quiet NaN, signed
 *      +57344 (max) 0x7B      0x47600000    Max normal
 *      1.0          0x3C      0x3F800000    Normal, exp = 15, mant = 0
 *      Min denorm   0x01      0x37800000    1/65536 = 2⁻¹⁶
 *      Max denorm   0x03      0x38000000    3/65536 = 3 × 2⁻¹⁶
 *  @endverbatim
 *
 *  @see FP8 Formats for Deep Learning: https://arxiv.org/pdf/2209.05433
 *  @see OCP 8-bit Floating Point Specification: https://www.opencompute.org/documents/ocp-8-bit-floating-point-specification-ofp8-revision-1-0-2023-12-01-pdf-1
 *  @see ONNX Float8 types: https://onnx.ai/onnx/technical/float8.html
 */
NUMKONG_INLINE void nk_e5m2_to_f32_serial_(nk_e5m2_t const *src, nk_f32_t *dest) NUMKONG_STREAMABLE_ {
    static nk_u32_t const lut[128] = {
        0x00000000, 0x37800000, 0x38000000, 0x38400000, // exp=0  sub
        0x38800000, 0x38A00000, 0x38C00000, 0x38E00000, // exp=1
        0x39000000, 0x39200000, 0x39400000, 0x39600000, // exp=2
        0x39800000, 0x39A00000, 0x39C00000, 0x39E00000, // exp=3
        0x3A000000, 0x3A200000, 0x3A400000, 0x3A600000, // exp=4
        0x3A800000, 0x3AA00000, 0x3AC00000, 0x3AE00000, // exp=5
        0x3B000000, 0x3B200000, 0x3B400000, 0x3B600000, // exp=6
        0x3B800000, 0x3BA00000, 0x3BC00000, 0x3BE00000, // exp=7
        0x3C000000, 0x3C200000, 0x3C400000, 0x3C600000, // exp=8
        0x3C800000, 0x3CA00000, 0x3CC00000, 0x3CE00000, // exp=9
        0x3D000000, 0x3D200000, 0x3D400000, 0x3D600000, // exp=10
        0x3D800000, 0x3DA00000, 0x3DC00000, 0x3DE00000, // exp=11
        0x3E000000, 0x3E200000, 0x3E400000, 0x3E600000, // exp=12
        0x3E800000, 0x3EA00000, 0x3EC00000, 0x3EE00000, // exp=13
        0x3F000000, 0x3F200000, 0x3F400000, 0x3F600000, // exp=14
        0x3F800000, 0x3FA00000, 0x3FC00000, 0x3FE00000, // exp=15
        0x40000000, 0x40200000, 0x40400000, 0x40600000, // exp=16
        0x40800000, 0x40A00000, 0x40C00000, 0x40E00000, // exp=17
        0x41000000, 0x41200000, 0x41400000, 0x41600000, // exp=18
        0x41800000, 0x41A00000, 0x41C00000, 0x41E00000, // exp=19
        0x42000000, 0x42200000, 0x42400000, 0x42600000, // exp=20
        0x42800000, 0x42A00000, 0x42C00000, 0x42E00000, // exp=21
        0x43000000, 0x43200000, 0x43400000, 0x43600000, // exp=22
        0x43800000, 0x43A00000, 0x43C00000, 0x43E00000, // exp=23
        0x44000000, 0x44200000, 0x44400000, 0x44600000, // exp=24
        0x44800000, 0x44A00000, 0x44C00000, 0x44E00000, // exp=25
        0x45000000, 0x45200000, 0x45400000, 0x45600000, // exp=26
        0x45800000, 0x45A00000, 0x45C00000, 0x45E00000, // exp=27
        0x46000000, 0x46200000, 0x46400000, 0x46600000, // exp=28
        0x46800000, 0x46A00000, 0x46C00000, 0x46E00000, // exp=29
        0x47000000, 0x47200000, 0x47400000, 0x47600000, // exp=30
        0x7F800000, 0x7FC00000, 0x7FC00000, 0x7FC00000, // inf, nan
    };
    nk_u8_t raw = *src;
    nk_u32_t sign = (nk_u32_t)(raw & 0x80) << 24;
    nk_fui32_t conv;
    conv.u = sign | lut[raw & 0x7F];
    *dest = conv.f;
}

/** Element @p index of a row of E5M2 codes, exactly in F32. */
NUMKONG_INLINE nk_f32_t nk_e5m2_load_f32_serial_(nk_u8_t const *row, nk_size_t index) NUMKONG_STREAMABLE_ {
    nk_f32_t value;
    nk_e5m2_to_f32_serial_((nk_e5m2_t const *)row + index, &value);
    return value;
}

/** Narrows one F32 value to E5M2, rounding to nearest even and keeping infinities and NaNs. */
NUMKONG_CONSTEXPR void nk_f32_to_e5m2_serial_(nk_f32_t const *src, nk_e5m2_t *dest) {
    nk_f32_t x = *src;
    nk_fui32_t conv;
    conv.f = x;
    nk_u32_t sign_bit = conv.u >> 31;
    nk_u32_t abs_bits = conv.u & 0x7FFFFFFFu;
    nk_u8_t sign = (nk_u8_t)(sign_bit << 7);

    if (abs_bits >= 0x7F800000u) {
        nk_u8_t mant = (abs_bits > 0x7F800000u) ? 0x01u : 0x00u;
        *dest = (nk_e5m2_t)(sign | 0x7Cu | mant);
        return;
    }

    if (abs_bits == 0) {
        *dest = (nk_e5m2_t)sign;
        return;
    }

    nk_f32_t abs_x = sign_bit ? -x : x;

    // Subnormal range: [0, 1/16384). Use RNE rounding via scaled * 65536.
    // The RNE boundary between 0 and 1/65536 is at 0.5/65536, not 1/65536.
    if (abs_x < (1.0f / 16384.0f)) {
        nk_f32_t scaled = abs_x * 65536.0f;
        nk_i32_t mant = (nk_i32_t)scaled;
        nk_f32_t frac = scaled - (nk_f32_t)mant;
        if (frac > 0.5f || (frac == 0.5f && (mant & 1))) { ++mant; }
        // If rounds to 4, promote to first normal (exp_field=1, mantissa=0)
        if (mant > 3) {
            *dest = (nk_e5m2_t)(sign | 0x04u);
            return;
        }
        if (mant == 0) { *dest = (nk_e5m2_t)sign; }
        else { *dest = (nk_e5m2_t)(sign | (nk_u8_t)mant); }
        return;
    }

    nk_i32_t exp = (nk_i32_t)((abs_bits >> 23) & 0xFFu) - 127;
    nk_u32_t mantissa = abs_bits & 0x7FFFFFu;
    nk_u32_t significand = (1u << 23) | mantissa;
    nk_i32_t shift = 23 - 2;
    nk_u32_t remainder_mask = (1u << shift) - 1;
    nk_u32_t remainder = significand & remainder_mask;
    nk_u32_t halfway = 1u << (shift - 1);
    nk_u32_t significand_rounded = significand >> shift;
    if (remainder > halfway || (remainder == halfway && (significand_rounded & 1))) { ++significand_rounded; }
    if (significand_rounded == (1u << (2 + 1))) {
        significand_rounded >>= 1;
        ++exp;
    }
    if (exp > 15) {
        *dest = (nk_e5m2_t)(sign | 0x7Cu);
        return;
    }
    if (exp < -14) {
        nk_f32_t scaled = abs_x * 65536.0f;
        nk_i32_t mant = (nk_i32_t)scaled;
        nk_f32_t frac = scaled - (nk_f32_t)mant;
        if (frac > 0.5f || (frac == 0.5f && (mant & 1))) { ++mant; }
        // If rounds to 4, promote to first normal (exp_field=1, mantissa=0)
        if (mant > 3) {
            *dest = (nk_e5m2_t)(sign | 0x04u);
            return;
        }
        if (mant == 0) { *dest = (nk_e5m2_t)sign; }
        else { *dest = (nk_e5m2_t)(sign | (nk_u8_t)mant); }
        return;
    }

    nk_u8_t exp_field = (nk_u8_t)(exp + 15);
    nk_u8_t mant_field = (nk_u8_t)(significand_rounded & 0x03u);
    *dest = (nk_e5m2_t)(sign | (exp_field << 2) | mant_field);
}

/**
 *  @brief Convert FP6 E2M3FN to IEEE 754 single-precision float.
 *
 *  E2M3FN (FP6) format: 1 sign bit, 2 exponent bits (bias=1), 3 mantissa bits.
 *  Range: [-7.5, +7.5], no infinity or NaN (OCP Microscaling FN format).
 *  Uses precomputed lookup table for all 64 possible values.
 *
 *  @see OCP Microscaling Formats Specification: https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf
 *  @see FP6-LLM: https://arxiv.org/abs/2401.14112
 */
NUMKONG_INLINE void nk_e2m3_to_f32_serial_(nk_e2m3_t const *src, nk_f32_t *dest) NUMKONG_STREAMABLE_ {
    static nk_u32_t const lut[32] = {
        0x00000000, 0x3E000000, 0x3E800000, 0x3EC00000, 0x3F000000, 0x3F200000, 0x3F400000, 0x3F600000, // exp=0 sub
        0x3F800000, 0x3F900000, 0x3FA00000, 0x3FB00000, 0x3FC00000, 0x3FD00000, 0x3FE00000, 0x3FF00000, // exp=1
        0x40000000, 0x40100000, 0x40200000, 0x40300000, 0x40400000, 0x40500000, 0x40600000, 0x40700000, // exp=2
        0x40800000, 0x40900000, 0x40A00000, 0x40B00000, 0x40C00000, 0x40D00000, 0x40E00000, 0x40F00000, // exp=3
    };
    nk_u8_t raw = *src;
    nk_u32_t sign = (nk_u32_t)((raw >> 5) & 0x01u) << 31;
    nk_fui32_t conv;
    conv.u = sign | lut[raw & 0x1F];
    *dest = conv.f;
}

/** Element @p index of a row of E2M3FN codes, exactly in F32. */
NUMKONG_INLINE nk_f32_t nk_e2m3_load_f32_serial_(nk_u8_t const *row, nk_size_t index) NUMKONG_STREAMABLE_ {
    nk_f32_t value;
    nk_e2m3_to_f32_serial_((nk_e2m3_t const *)row + index, &value);
    return value;
}

/** Narrows one F32 value to E2M3FN, rounding to nearest even and saturating at 7.5. */
NUMKONG_CONSTEXPR void nk_f32_to_e2m3_serial_(nk_f32_t const *src, nk_e2m3_t *dest) {
    nk_f32_t x = *src;
    nk_fui32_t conv;
    conv.f = x;
    nk_u32_t sign_bit = conv.u >> 31;
    nk_u32_t abs_bits = conv.u & 0x7FFFFFFFu;
    nk_u8_t sign = (nk_u8_t)(sign_bit << 5);

    // Zero
    if (abs_bits == 0) {
        *dest = (nk_e2m3_t)sign;
        return;
    }

    nk_f32_t abs_x = sign_bit ? -x : x;

    // Clamp to E2M3FN range [-7.5, 7.5]
    // Max value: exp=3, mant=7 → (1 + 7/8) * 2^(3-1) = 1.875 * 4 = 7.5
    if (abs_x >= 7.5f) {
        *dest = (nk_e2m3_t)(sign | 0x1Fu); // Max: 0b011111
        return;
    }

    // Subnormal range: [0, 1.0). exp=0, mant encodes value/0.125
    if (abs_x < 1.0f) {
        nk_f32_t scaled = abs_x * 8.0f; // Scale to mantissa range [0, 8)
        nk_i32_t mant = (nk_i32_t)scaled;
        nk_f32_t frac = scaled - (nk_f32_t)mant;
        // RNE rounding
        if (frac > 0.5f || (frac == 0.5f && (mant & 1))) { ++mant; }
        // If rounds to 8, promote to first normal (exp=1, mant=0)
        if (mant > 7) {
            *dest = (nk_e2m3_t)(sign | 0x08u);
            return;
        }
        *dest = (nk_e2m3_t)(sign | (nk_u8_t)mant);
        return;
    }

    // Normal range: extract exponent and mantissa
    nk_i32_t exp = (nk_i32_t)((abs_bits >> 23) & 0xFFu) - 127;
    nk_u32_t mantissa = abs_bits & 0x7FFFFFu;
    nk_u32_t significand = (1u << 23) | mantissa;

    // Round mantissa from 23 to 3 bits
    nk_i32_t shift = 23 - 3;
    nk_u32_t remainder_mask = (1u << shift) - 1;
    nk_u32_t remainder = significand & remainder_mask;
    nk_u32_t halfway = 1u << (shift - 1);
    nk_u32_t significand_rounded = significand >> shift;

    // RNE rounding
    if (remainder > halfway || (remainder == halfway && (significand_rounded & 1))) { ++significand_rounded; }

    // Handle carry into exponent
    if (significand_rounded == (1u << 4)) {
        significand_rounded >>= 1;
        ++exp;
    }

    // Rebias exponent: e2m3_exp = f32_exp + 1
    nk_i32_t e2m3_exp = exp + 1;

    // Clamp to valid range
    if (e2m3_exp > 3) {
        *dest = (nk_e2m3_t)(sign | 0x1Fu); // Max value
        return;
    }
    if (e2m3_exp < 0) {
        *dest = (nk_e2m3_t)sign; // Underflow to zero
        return;
    }

    nk_u8_t exp_field = (nk_u8_t)e2m3_exp;
    nk_u8_t mant_field = (nk_u8_t)(significand_rounded & 0x07u);
    *dest = (nk_e2m3_t)(sign | (exp_field << 3) | mant_field);
}

/**
 *  @brief Convert FP6 E3M2FN to IEEE 754 single-precision float.
 *
 *  E3M2FN (FP6) format: 1 sign bit, 3 exponent bits (bias=3), 2 mantissa bits.
 *  Range: [-28, +28], no infinity or NaN (OCP Microscaling FN format).
 */
NUMKONG_INLINE void nk_e3m2_to_f32_serial_(nk_e3m2_t const *src, nk_f32_t *dest) NUMKONG_STREAMABLE_ {
    static nk_u32_t const lut[32] = {
        0x00000000, 0x3D800000, 0x3E000000, 0x3E400000, // exp=0 sub
        0x3E800000, 0x3EA00000, 0x3EC00000, 0x3EE00000, // exp=1
        0x3F000000, 0x3F200000, 0x3F400000, 0x3F600000, // exp=2
        0x3F800000, 0x3FA00000, 0x3FC00000, 0x3FE00000, // exp=3
        0x40000000, 0x40200000, 0x40400000, 0x40600000, // exp=4
        0x40800000, 0x40A00000, 0x40C00000, 0x40E00000, // exp=5
        0x41000000, 0x41200000, 0x41400000, 0x41600000, // exp=6
        0x41800000, 0x41A00000, 0x41C00000, 0x41E00000, // exp=7
    };
    nk_u8_t raw = *src;
    nk_u32_t sign = (nk_u32_t)((raw >> 5) & 0x01u) << 31;
    nk_fui32_t conv;
    conv.u = sign | lut[raw & 0x1F];
    *dest = conv.f;
}

/** Element @p index of a row of E3M2FN codes, exactly in F32. */
NUMKONG_INLINE nk_f32_t nk_e3m2_load_f32_serial_(nk_u8_t const *row, nk_size_t index) NUMKONG_STREAMABLE_ {
    nk_f32_t value;
    nk_e3m2_to_f32_serial_((nk_e3m2_t const *)row + index, &value);
    return value;
}

/** Narrows one F32 value to E3M2FN, rounding to nearest even and saturating at 28. */
NUMKONG_CONSTEXPR void nk_f32_to_e3m2_serial_(nk_f32_t const *src, nk_e3m2_t *dest) {
    nk_f32_t x = *src;
    nk_fui32_t conv;
    conv.f = x;
    nk_u32_t sign_bit = conv.u >> 31;
    nk_u32_t abs_bits = conv.u & 0x7FFFFFFFu;
    nk_u8_t sign = (nk_u8_t)(sign_bit << 5);

    // Zero
    if (abs_bits == 0) {
        *dest = (nk_e3m2_t)sign;
        return;
    }

    nk_f32_t abs_x = sign_bit ? -x : x;

    // Clamp to E3M2FN range [-28, 28]
    // Max value: exp=7, mant=2 → (1 + 2/4) * 2^(7-3) = 1.5 * 16 = 24
    // Actually max is exp=7, mant=3 → (1 + 3/4) * 2⁴ = 1.75 * 16 = 28
    if (abs_x >= 28.0f) {
        *dest = (nk_e3m2_t)(sign | 0x1Fu); // Max: 0b011111 (exp=7, mant=3)
        return;
    }

    // Subnormal range: [0, 0.25). exp=0, mant encodes value/0.0625
    if (abs_x < 0.25f) {
        nk_f32_t scaled = abs_x * 16.0f; // Scale to mantissa range [0, 4)
        nk_i32_t mant = (nk_i32_t)scaled;
        nk_f32_t frac = scaled - (nk_f32_t)mant;
        // RNE rounding
        if (frac > 0.5f || (frac == 0.5f && (mant & 1))) { ++mant; }
        // If rounds to 4, promote to first normal (exp=1, mant=0)
        if (mant > 3) {
            *dest = (nk_e3m2_t)(sign | 0x04u);
            return;
        }
        *dest = (nk_e3m2_t)(sign | (nk_u8_t)mant);
        return;
    }

    // Normal range: extract exponent and mantissa
    nk_i32_t exp = (nk_i32_t)((abs_bits >> 23) & 0xFFu) - 127;
    nk_u32_t mantissa = abs_bits & 0x7FFFFFu;
    nk_u32_t significand = (1u << 23) | mantissa;

    // Round mantissa from 23 to 2 bits
    nk_i32_t shift = 23 - 2;
    nk_u32_t remainder_mask = (1u << shift) - 1;
    nk_u32_t remainder = significand & remainder_mask;
    nk_u32_t halfway = 1u << (shift - 1);
    nk_u32_t significand_rounded = significand >> shift;

    // RNE rounding
    if (remainder > halfway || (remainder == halfway && (significand_rounded & 1))) { ++significand_rounded; }

    // Handle carry into exponent
    if (significand_rounded == (1u << 3)) {
        significand_rounded >>= 1;
        ++exp;
    }

    // Rebias exponent: e3m2_exp = f32_exp + 3
    nk_i32_t e3m2_exp = exp + 3;

    // Clamp to valid range
    if (e3m2_exp > 7) {
        *dest = (nk_e3m2_t)(sign | 0x1Fu); // Max value
        return;
    }
    if (e3m2_exp < 0) {
        *dest = (nk_e3m2_t)sign; // Underflow to zero
        return;
    }

    nk_u8_t exp_field = (nk_u8_t)e3m2_exp;
    nk_u8_t mant_field = (nk_u8_t)(significand_rounded & 0x03u);
    *dest = (nk_e3m2_t)(sign | (exp_field << 2) | mant_field);
}

#if NUMKONG_TARGET_SERIAL
#if defined(__clang__)
#pragma clang attribute push(__attribute__((noinline)), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC optimize("no-tree-vectorize", "no-tree-slp-vectorize", "no-ipa-cp-clone", "no-inline")
#endif

NUMKONG_API void nk_e5m2_to_f32_serial(nk_e5m2_t const *src, nk_f32_t *dest) { nk_e5m2_to_f32_serial_(src, dest); }
NUMKONG_API void nk_f32_to_e5m2_serial(nk_f32_t const *src, nk_e5m2_t *dest) { nk_f32_to_e5m2_serial_(src, dest); }
NUMKONG_API void nk_e2m3_to_f32_serial(nk_e2m3_t const *src, nk_f32_t *dest) { nk_e2m3_to_f32_serial_(src, dest); }
NUMKONG_API void nk_f32_to_e2m3_serial(nk_f32_t const *src, nk_e2m3_t *dest) { nk_f32_to_e2m3_serial_(src, dest); }
NUMKONG_API void nk_e3m2_to_f32_serial(nk_e3m2_t const *src, nk_f32_t *dest) { nk_e3m2_to_f32_serial_(src, dest); }
NUMKONG_API void nk_f32_to_e3m2_serial(nk_f32_t const *src, nk_e3m2_t *dest) { nk_f32_to_e3m2_serial_(src, dest); }

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif
#endif // NUMKONG_TARGET_SERIAL

/** Convert a single E2M1 nibble (low 4 bits) to f32. E2M1 format: sign(1) + exponent(2) +
 *  mantissa(1), bias=1. Magnitudes indexed by bits 2..0: {0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}. No
 *  Inf or NaN. */
NUMKONG_INLINE void nk_e2m1_nibble_to_f32_serial_(nk_u8_t nibble, nk_f32_t *dest) {
    static nk_f32_t const magnitudes[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    nk_f32_t magnitude = magnitudes[nibble & 0x7];
    *dest = (nibble & 0x8) ? -magnitude : magnitude;
}

/** Twice a single E2M1 nibble (low 4 bits) as an exact i8 in [-12, +12]. */
NUMKONG_INLINE nk_i8_t nk_e2m1_nibble_to_i8x2_serial_(nk_u8_t nibble) NUMKONG_STREAMABLE_ {
    static nk_i8_t const doubled_values[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
    return doubled_values[nibble & 0x0F];
}

/** Element @p index of a row of E2M1 nibble pairs, element 0 in the low nibble, exactly in F32. */
NUMKONG_INLINE nk_f32_t nk_e2m1_load_f32_serial_(nk_u8_t const *row, nk_size_t index) NUMKONG_STREAMABLE_ {
    return 0.5f * nk_e2m1_nibble_to_i8x2_serial_((nk_u8_t)(row[index / 2] >> (index & 1 ? 4 : 0)));
}

/** Convert a single f32 to an E2M1 nibble (returned in low 4 bits of @p nibble_out). RNE rounding,
 *  saturation at ±6.0, NaN → ±6.0 with sign preserved (OCP MX: FP4 has no NaN). */
NUMKONG_CONSTEXPR void nk_f32_to_e2m1_nibble_serial_(nk_f32_t src, nk_u8_t *nibble_out) {
    nk_fui32_t conv;
    conv.f = src;
    nk_u8_t sign_bit = (nk_u8_t)((conv.u >> 31) << 3);
    nk_u32_t abs_bits = conv.u & 0x7FFFFFFFu;

    // NaN: saturate to ±6.0 with sign preserved (FP4 has no NaN encoding)
    if (abs_bits > 0x7F800000u) {
        *nibble_out = sign_bit | 0x7;
        return;
    }

    nk_f32_t abs_x = (sign_bit ? -src : src);

    // Saturate at +6.0 (magnitude 7)
    if (abs_x >= 6.0f) {
        *nibble_out = sign_bit | 0x7;
        return;
    }

    // Round to nearest of 8 magnitudes with tie-to-even:
    //   magnitudes {0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0} → mantissa LSB is (index & 1)
    //   midpoints {0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0} tie to the even-mantissa neighbor
    nk_u8_t mag;
    if (abs_x < 1.0f) {
        if (abs_x <= 0.25f) mag = 0; // tie at 0.25 → 0 (even)
        else if (abs_x < 0.75f) mag = 1;
        else mag = 2; // tie at 0.75 → 1.0 (even)
    }
    else if (abs_x < 2.0f) {
        if (abs_x <= 1.25f) mag = 2; // tie at 1.25 → 1.0 (even)
        else if (abs_x < 1.75f) mag = 3;
        else mag = 4; // tie at 1.75 → 2.0 (even)
    }
    else if (abs_x < 4.0f) {
        if (abs_x <= 2.5f) mag = 4; // tie at 2.5 → 2.0 (even)
        else if (abs_x < 3.5f) mag = 5;
        else mag = 6; // tie at 3.5 → 4.0 (even)
    }
    else {
        if (abs_x <= 5.0f) mag = 6; // tie at 5.0 → 4.0 (even)
        else mag = 7;
    }

    *nibble_out = sign_bit | mag;
}

/** Widens the two E2M1 nibbles of one byte to F32, the low nibble first. */
NUMKONG_INLINE void nk_e2m1x2_to_f32x2_serial_(nk_e2m1x2_t const *src, nk_f32_t *dest) {
    nk_u8_t byte = *(nk_u8_t const *)src;
    nk_e2m1_nibble_to_f32_serial_(byte & 0x0F, &dest[0]);
    nk_e2m1_nibble_to_f32_serial_(byte >> 4, &dest[1]);
}

/** Narrows two F32 values to the E2M1 nibbles of one byte, the first into the low nibble. */
NUMKONG_CONSTEXPR void nk_f32x2_to_e2m1x2_serial_(nk_f32_t const *src, nk_e2m1x2_t *dest) {
    nk_u8_t low_nibble, high_nibble;
    nk_f32_to_e2m1_nibble_serial_(src[0], &low_nibble);
    nk_f32_to_e2m1_nibble_serial_(src[1], &high_nibble);
    *(nk_u8_t *)dest = (nk_u8_t)((high_nibble << 4) | (low_nibble & 0x0F));
}

/** Decodes one UE8M0 power-of-two scale to F32, 0xFF to a NaN and 0x00 to zero. */
NUMKONG_CONSTEXPR void nk_ue8m0_to_f32_serial_(nk_ue8m0_t const *src, nk_f32_t *dest) {
    nk_u8_t raw = *src;
    nk_fui32_t conv;
    conv.u = ((nk_u32_t)raw << 23) | ((nk_u32_t)(raw == 0xFF) << 22);
    *dest = conv.f;
}

/** One UE8M0 scale @p code as a mantissa and a power of two: one at 2^(code − 127), zero for 0x00
 *  and a NaN for 0xFF, both at exponent zero. */
NUMKONG_INLINE nk_f32_t nk_ue8m0_split_serial_(nk_u8_t code, nk_i32_t *exponent) NUMKONG_STREAMABLE_ {
    nk_fui32_t mantissa;
    mantissa.u = code == 0 ? 0 : code == 0xFF ? 0x7FC00000u : 0x3F800000u;
    *exponent = code == 0 || code == 0xFF ? 0 : (nk_i32_t)code - 127;
    return mantissa.f;
}

/** Encodes one F32 magnitude as the nearest UE8M0 power of two, saturating at 0xFE. */
NUMKONG_CONSTEXPR void nk_f32_to_ue8m0_serial_(nk_f32_t const *src, nk_ue8m0_t *dest) {
    nk_fui32_t conv;
    conv.f = *src;
    nk_u32_t abs_bits = conv.u & 0x7FFFFFFFu;
    if (abs_bits > 0x7F800000u) {
        *dest = 0xFF;
        return;
    } // NaN
    if (abs_bits < 0x00800000u) {
        *dest = 0x00;
        return;
    } // zero or subnormal
    if (abs_bits == 0x7F800000u) {
        *dest = 0xFE;
        return;
    } // +Inf → saturate
    nk_u32_t exp_biased = abs_bits >> 23;
    nk_u32_t mantissa = abs_bits & 0x7FFFFFu;
    // Round exponent to nearest: midpoint is the mantissa fraction sqrt(2)-1 ≈ 0.41421356,
    // i.e. mantissa >= (sqrt(2)-1)*2^23 = 0x3504F4. (sqrt(2) is irrational → no exact tie.)
    if (mantissa >= 0x3504F4u) ++exp_biased;
    if (exp_biased > 0xFE) {
        *dest = 0xFE;
        return;
    } // saturate
    *dest = (nk_ue8m0_t)exp_biased;
}

#if NUMKONG_TARGET_SERIAL
#if defined(__clang__)
#pragma clang attribute push(__attribute__((noinline)), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC optimize("no-tree-vectorize", "no-tree-slp-vectorize", "no-ipa-cp-clone", "no-inline")
#endif

NUMKONG_API void nk_e2m1x2_to_f32x2_serial(nk_e2m1x2_t const *src, nk_f32_t *dest) {
    nk_e2m1x2_to_f32x2_serial_(src, dest);
}
NUMKONG_API void nk_f32x2_to_e2m1x2_serial(nk_f32_t const *src, nk_e2m1x2_t *dest) {
    nk_f32x2_to_e2m1x2_serial_(src, dest);
}
NUMKONG_API void nk_ue8m0_to_f32_serial(nk_ue8m0_t const *src, nk_f32_t *dest) { nk_ue8m0_to_f32_serial_(src, dest); }
NUMKONG_API void nk_f32_to_ue8m0_serial(nk_f32_t const *src, nk_ue8m0_t *dest) { nk_f32_to_ue8m0_serial_(src, dest); }

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif
#endif // NUMKONG_TARGET_SERIAL

/**
 *  @brief OCP MX v1.0 shared-scale byte for a block of abs-max @p amax whose element format has the
 *      largest magnitude @p element_max.
 *
 *  @verbatim
 *      X = 2^(⌊log2 amax⌋ - ⌊log2 element_max⌋)
 *  @endverbatim
 *
 *  This is the spec and reference formula, used by microxcaling and by NVIDIA and AMD hardware,
 *  computed on the f32 exponent fields directly, with no division and no rounding of the scale
 *  itself. Picking the scale on exponents alone keeps the element format's mantissa headroom as an
 *  anti-clip margin, E4M3 reaching 1.75 × 2^8:
 *
 *  @verbatim
 *      amax / X = mantissa(amax) × 2^emax_elem ∈ [2^emax_elem, 2^(emax_elem+1))
 *  @endverbatim
 *
 *  So only an amax whose mantissa exceeds the element's max mantissa saturates, by ≤ 12.5% on E4M3,
 *  versus the up to 2× clip from rounding the ratio of amax to @p element_max to the nearest power
 *  of two. A NaN amax maps to 0xFF as the block-NaN sentinel, an infinite one saturates to 0xFE,
 *  and a zero or subnormal one maps to 0x00.
 */
NUMKONG_CONSTEXPR nk_u8_t nk_f32_block_amax_to_ue8m0_serial_(nk_f32_t amax, nk_f32_t element_max) {
    nk_fui32_t amax_conv, element_conv;
    amax_conv.f = amax;
    element_conv.f = element_max;
    nk_u32_t amax_abs = amax_conv.u & 0x7FFFFFFFu;
    if (amax_abs > 0x7F800000u) return 0xFF;                           // NaN → block-NaN sentinel
    if (amax_abs == 0x7F800000u) return 0xFE;                          // Inf → saturate to the largest scale (OCP SAT)
    if (amax_abs < 0x00800000u) return 0x00;                           // zero or subnormal → smallest scale
    nk_i32_t amax_exp = (nk_i32_t)(amax_abs >> 23);                    // 127 + floor(log2 amax)
    nk_i32_t element_exp = (nk_i32_t)((element_conv.u >> 23) & 0xFFu); // 127 + floor(log2 element_max)
    nk_i32_t scale_byte = amax_exp - element_exp + 127;                // 127 + (floor log2 amax - floor log2 max)
    if (scale_byte < 0) scale_byte = 0;
    if (scale_byte > 0xFE) scale_byte = 0xFE; // 0xFF reserved for the NaN sentinel
    return (nk_u8_t)scale_byte;
}

/** Decodes one UE4M3 scale, an E4M3FN without the sign bit, to F32. */
NUMKONG_CONSTEXPR void nk_ue4m3_to_f32_serial_(nk_ue4m3_t const *src, nk_f32_t *dest) {
    nk_e4m3_t raw = (nk_e4m3_t)(*src & 0x7F);
    nk_e4m3_to_f32_serial_(&raw, dest);
}

/** One UE4M3 scale @p code as its value at exponent zero, a NaN for 0x7F. */
NUMKONG_INLINE nk_f32_t nk_ue4m3_split_serial_(nk_u8_t code, nk_i32_t *exponent) NUMKONG_STREAMABLE_ {
    nk_e4m3_t const magnitude = (nk_e4m3_t)(code & 0x7F);
    nk_f32_t value;
    nk_e4m3_to_f32_serial_(&magnitude, &value);
    *exponent = 0;
    return value;
}

/** Encodes the magnitude of one F32 value as UE4M3, rounding to nearest even, a NaN to 0x7F. */
NUMKONG_CONSTEXPR void nk_f32_to_ue4m3_serial_(nk_f32_t const *src, nk_ue4m3_t *dest) {
    nk_fui32_t conv;
    conv.f = *src;
    conv.u &= 0x7FFFFFFFu; // take absolute value before encoding
    if (conv.u > 0x7F800000u) {
        *dest = 0x7F;
        return;
    } // NaN → E4M3 NaN code
    nk_e4m3_t encoded;
    nk_f32_to_e4m3_serial_(&conv.f, &encoded); // RNE
    *dest = (nk_ue4m3_t)((nk_u8_t)encoded & 0x7F);
}

#if NUMKONG_TARGET_SERIAL
#if defined(__clang__)
#pragma clang attribute push(__attribute__((noinline)), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC optimize("no-tree-vectorize", "no-tree-slp-vectorize", "no-ipa-cp-clone", "no-inline")
#endif

NUMKONG_API void nk_ue4m3_to_f32_serial(nk_ue4m3_t const *src, nk_f32_t *dest) { nk_ue4m3_to_f32_serial_(src, dest); }
NUMKONG_API void nk_f32_to_ue4m3_serial(nk_f32_t const *src, nk_ue4m3_t *dest) { nk_f32_to_ue4m3_serial_(src, dest); }

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif
#endif // NUMKONG_TARGET_SERIAL

/*  Convert floating-point numbers to integers with the project-wide narrowing policy: finite values
 *  are clamped and rounded to nearest, ties to even, infinities saturate, and NaNs map to zero. */
NUMKONG_CONSTEXPR nk_i64_t nk_rint_even_f64_to_i64_serial_(nk_f64_t x) {
    nk_i64_t integer = (nk_i64_t)x;
    nk_f64_t fraction = x - (nk_f64_t)integer;
    if (fraction > 0.5 || (fraction == 0.5 && (integer & 1))) ++integer;
    else if (fraction < -0.5 || (fraction == -0.5 && (integer & 1))) --integer;
    return integer;
}

NUMKONG_CONSTEXPR nk_u64_t nk_rint_even_f64_to_u64_serial_(nk_f64_t x) {
    nk_u64_t integer = (nk_u64_t)x;
    nk_f64_t fraction = x - (nk_f64_t)integer;
    if (fraction > 0.5 || (fraction == 0.5 && (integer & 1))) ++integer;
    return integer;
}

/*  The F32 twin for values within ±2²⁴, whose integer part and fraction are exact in F32. */
NUMKONG_CONSTEXPR nk_i32_t nk_rint_even_f32_to_i32_serial_(nk_f32_t x) {
    nk_i32_t integer = (nk_i32_t)x;
    nk_f32_t fraction = x - (nk_f32_t)integer;
    if (fraction > 0.5f || (fraction == 0.5f && (integer & 1))) ++integer;
    else if (fraction < -0.5f || (fraction == -0.5f && (integer & 1))) --integer;
    return integer;
}

NUMKONG_CONSTEXPR void nk_i8_to_f32_serial_(nk_i8_t const *x, nk_f32_t *y) { *y = *x; }

NUMKONG_INLINE void nk_f32_to_i8_serial_(nk_f32_t const *x, nk_i8_t *y) {
    if (*x != *x) *y = 0; // For IEEE floating-point, NaN is the one value that is not equal to itself
    else *y = (nk_i8_t)nk_rint_even_f32_to_i32_serial_(*x > 127.0f ? 127.0f : (*x < -128.0f ? -128.0f : *x));
}

NUMKONG_INLINE void nk_f32_to_u8_serial_(nk_f32_t const *x, nk_u8_t *y) {
    if (*x != *x) *y = 0; // For IEEE floating-point, NaN is the one value that is not equal to itself
    else *y = (nk_u8_t)nk_rint_even_f32_to_i32_serial_(*x > 255.0f ? 255.0f : (*x < 0 ? 0.0f : *x));
}

NUMKONG_INLINE void nk_f32_to_i16_serial_(nk_f32_t const *x, nk_i16_t *y) {
    if (*x != *x) *y = 0; // For IEEE floating-point, NaN is the one value that is not equal to itself
    else *y = (nk_i16_t)nk_rint_even_f32_to_i32_serial_(*x > 32767.0f ? 32767.0f : (*x < -32768.0f ? -32768.0f : *x));
}

NUMKONG_INLINE void nk_f32_to_u16_serial_(nk_f32_t const *x, nk_u16_t *y) {
    if (*x != *x) *y = 0; // For IEEE floating-point, NaN is the one value that is not equal to itself
    else *y = (nk_u16_t)nk_rint_even_f32_to_i32_serial_(*x > 65535.0f ? 65535.0f : (*x < 0 ? 0.0f : *x));
}

NUMKONG_CONSTEXPR void nk_f64_to_i8_serial_(nk_f64_t const *x, nk_i8_t *y) {
    if (*x != *x) *y = 0; // For IEEE floating-point, NaN is the one value that is not equal to itself
    else *y = (nk_i8_t)nk_rint_even_f64_to_i64_serial_(*x > 127.0 ? 127.0 : (*x < -128.0 ? -128.0 : *x));
}

NUMKONG_CONSTEXPR void nk_f64_to_u8_serial_(nk_f64_t const *x, nk_u8_t *y) {
    if (*x != *x) *y = 0; // For IEEE floating-point, NaN is the one value that is not equal to itself
    else *y = (nk_u8_t)nk_rint_even_f64_to_u64_serial_(*x > 255.0 ? 255.0 : (*x < 0 ? 0.0 : *x));
}

NUMKONG_CONSTEXPR void nk_f64_to_i16_serial_(nk_f64_t const *x, nk_i16_t *y) {
    if (*x != *x) *y = 0; // For IEEE floating-point, NaN is the one value that is not equal to itself
    else *y = (nk_i16_t)nk_rint_even_f64_to_i64_serial_(*x > 32767.0 ? 32767.0 : (*x < -32768.0 ? -32768.0 : *x));
}

NUMKONG_CONSTEXPR void nk_f64_to_u16_serial_(nk_f64_t const *x, nk_u16_t *y) {
    if (*x != *x) *y = 0; // For IEEE floating-point, NaN is the one value that is not equal to itself
    else *y = (nk_u16_t)nk_rint_even_f64_to_u64_serial_(*x > 65535.0 ? 65535.0 : (*x < 0 ? 0.0 : *x));
}

NUMKONG_CONSTEXPR void nk_f64_to_i32_serial_(nk_f64_t const *x, nk_i32_t *y) {
    if (*x != *x) *y = 0; // For IEEE floating-point, NaN is the one value that is not equal to itself
    else
        *y = (nk_i32_t)nk_rint_even_f64_to_i64_serial_(*x > 2147483647.0 ? 2147483647.0
                                                                         : (*x < -2147483648.0 ? -2147483648.0 : *x));
}

NUMKONG_CONSTEXPR void nk_f64_to_u32_serial_(nk_f64_t const *x, nk_u32_t *y) {
    if (*x != *x) *y = 0; // For IEEE floating-point, NaN is the one value that is not equal to itself
    else *y = (nk_u32_t)nk_rint_even_f64_to_u64_serial_(*x > 4294967295.0 ? 4294967295.0 : (*x < 0 ? 0.0 : *x));
}

NUMKONG_CONSTEXPR void nk_f64_to_i64_serial_(nk_f64_t const *x, nk_i64_t *y) {
    if (*x != *x) *y = 0; // For IEEE floating-point, NaN is the one value that is not equal to itself
    else if (*x >= 9223372036854775808.0) *y = NUMKONG_I64_MAX; // 2⁶³ itself would overflow the cast
    else *y = nk_rint_even_f64_to_i64_serial_(*x < -9223372036854775808.0 ? -9223372036854775808.0 : *x);
}

NUMKONG_CONSTEXPR void nk_f64_to_u64_serial_(nk_f64_t const *x, nk_u64_t *y) {
    if (*x != *x) *y = 0; // For IEEE floating-point, NaN is the one value that is not equal to itself
    else if (*x >= 18446744073709551616.0) *y = NUMKONG_U64_MAX; // 2⁶⁴ itself would overflow the cast
    else *y = nk_rint_even_f64_to_u64_serial_(*x < 0 ? 0.0 : *x);
}

NUMKONG_CONSTEXPR void nk_i64_to_i8_serial_(nk_i64_t const *x, nk_i8_t *y) {
    *y = (nk_i8_t)(*x > 127ll ? 127ll : (*x < -128ll ? -128ll : *x));
}

NUMKONG_CONSTEXPR void nk_i64_to_u8_serial_(nk_i64_t const *x, nk_u8_t *y) {
    *y = (nk_u8_t)(*x > 255ll ? 255ll : (*x < 0ll ? 0ll : *x));
}

NUMKONG_CONSTEXPR void nk_i64_to_i16_serial_(nk_i64_t const *x, nk_i16_t *y) {
    *y = (nk_i16_t)(*x > 32767ll ? 32767ll : (*x < -32768ll ? -32768ll : *x));
}

NUMKONG_CONSTEXPR void nk_i64_to_u16_serial_(nk_i64_t const *x, nk_u16_t *y) {
    *y = (nk_u16_t)(*x > 65535ll ? 65535ll : (*x < 0ll ? 0ll : *x));
}

NUMKONG_CONSTEXPR void nk_i64_to_i32_serial_(nk_i64_t const *x, nk_i32_t *y) {
    *y = (nk_i32_t)(*x > 2147483647ll ? 2147483647ll : (*x < -2147483648ll ? -2147483648ll : *x));
}

NUMKONG_CONSTEXPR void nk_i64_to_u32_serial_(nk_i64_t const *x, nk_u32_t *y) {
    *y = (nk_u32_t)(*x > 4294967295ll ? 4294967295ll : (*x < 0ll ? 0ll : *x));
}

NUMKONG_INLINE void nk_u64_to_i8_serial_(nk_u64_t const *x, nk_i8_t *y) { *y = (nk_i8_t)(*x > 127ull ? 127ull : *x); }
NUMKONG_CONSTEXPR void nk_u64_to_u8_serial_(nk_u64_t const *x, nk_u8_t *y) {
    *y = (nk_u8_t)(*x > 255ull ? 255ull : *x);
}
NUMKONG_INLINE void nk_u64_to_i16_serial_(nk_u64_t const *x, nk_i16_t *y) {
    *y = (nk_i16_t)(*x > 32767ull ? 32767ull : *x);
}
NUMKONG_CONSTEXPR void nk_u64_to_u16_serial_(nk_u64_t const *x, nk_u16_t *y) {
    *y = (nk_u16_t)(*x > 65535ull ? 65535ull : *x);
}

NUMKONG_INLINE void nk_u64_to_i32_serial_(nk_u64_t const *x, nk_i32_t *y) {
    *y = (nk_i32_t)(*x > 2147483647ull ? 2147483647ull : *x);
}

NUMKONG_CONSTEXPR void nk_u64_to_u32_serial_(nk_u64_t const *x, nk_u32_t *y) {
    *y = (nk_u32_t)(*x > 4294967295ull ? 4294967295ull : *x);
}

NUMKONG_CONSTEXPR void nk_u64_to_i64_serial_(nk_u64_t const *x, nk_i64_t *y) {
    *y = (nk_i64_t)(*x >= 9223372036854775807ull ? 9223372036854775807ll : *x);
}

NUMKONG_CONSTEXPR void nk_i64_to_u64_serial_(nk_i64_t const *x, nk_u64_t *y) { *y = (nk_u64_t)(*x < 0 ? 0 : *x); }

NUMKONG_INLINE void nk_i4x2_to_i8x2_serial_(nk_i4x2_t const *src, nk_i8_t *dest) {
    // Each nibble is a signed 4-bit integer in [-8, 7]
    nk_u8_t byte = *(nk_u8_t const *)src;
    nk_u8_t low_nibble = byte & 0x0F;
    nk_u8_t high_nibble = byte >> 4;
    // Sign extend: 0-7 → 0-7, 8-15 → -8 to -1
    dest[0] = (nk_i8_t)((low_nibble ^ 8) - 8);
    dest[1] = (nk_i8_t)((high_nibble ^ 8) - 8);
}

NUMKONG_INLINE void nk_u4x2_to_u8x2_serial_(nk_u4x2_t const *src, nk_u8_t *dest) {
    // Each nibble is an unsigned 4-bit integer in [0, 15]
    nk_u8_t byte = *(nk_u8_t const *)src;
    dest[0] = byte & 0x0F;
    dest[1] = byte >> 4;
}

/** Widens one F32 value to F64 exactly, quieting a NaN and keeping its sign and payload on every
 *  ISA, as RISC-V's FCVT.D.S returns the canonical NaN instead. */
NUMKONG_INLINE void nk_f32_to_f64_serial_(nk_f32_t const *src, nk_f64_t *dest) {
    nk_fui32_t narrow;
    nk_fui64_t wide;
    narrow.f = *src;
    if ((narrow.u & 0x7FFFFFFFu) <= 0x7F800000u) {
        *dest = (nk_f64_t)*src;
        return;
    }
    wide.u = ((nk_u64_t)(narrow.u & 0x80000000u) << 32) | 0x7FF8000000000000ull |
             ((nk_u64_t)(narrow.u & 0x7FFFFFu) << 29);
    *dest = wide.f;
}

/** Narrows one F64 value to F32, rounding to nearest even, quieting a NaN and keeping its sign and
 *  the top of its payload on every ISA, as RISC-V's FCVT.S.D returns the canonical NaN instead. */
NUMKONG_INLINE void nk_f64_to_f32_serial_(nk_f64_t const *src, nk_f32_t *dest) {
    nk_fui64_t wide;
    nk_fui32_t narrow;
    wide.f = *src;
    if ((wide.u & 0x7FFFFFFFFFFFFFFFull) <= 0x7FF0000000000000ull) {
        *dest = (nk_f32_t)*src;
        return;
    }
    narrow.u = (nk_u32_t)((wide.u >> 32) & 0x80000000u) | 0x7FC00000u | (nk_u32_t)((wide.u >> 29) & 0x7FFFFFu);
    *dest = narrow.f;
}

/**
 *  @brief Reads a typed scalar from @p buf and writes the widened f64c into @p result.
 *
 *  Real types set <tt>.imag = 0</tt>. Safe when @p result aliases @p buf, for in-place conversion.
 *
 *  @return 1 on success, 0 for unsupported types, such as sub-byte or unknown ones.
 */
NUMKONG_INLINE int nk_scalar_buffer_to_f64c_serial_(nk_scalar_buffer_t const *buf, nk_dtype_t dtype,
                                                    nk_f64c_t *result) {
    // Snapshot input so `result` may alias `buf` (e.g. in-place conversion within a union).
    nk_scalar_buffer_t local;
    nk_f32_t real_f32, imag_f32;
    local.f64c = buf->f64c;
    result->real = 0, result->imag = 0;
    switch (dtype) {
    case nk_f64_k: result->real = local.f64; break;
    case nk_f32_k: nk_f32_to_f64_serial_(&local.f32, &result->real); break;
    case nk_f16_k:
        nk_f16_to_f32_serial_(&local.f16, &local.f32);
        nk_f32_to_f64_serial_(&local.f32, &result->real);
        break;
    case nk_bf16_k:
        nk_bf16_to_f32_serial_(&local.bf16, &local.f32);
        nk_f32_to_f64_serial_(&local.f32, &result->real);
        break;
    case nk_f64c_k: result->real = local.f64c.real, result->imag = local.f64c.imag; break;
    case nk_f32c_k:
        nk_f32_to_f64_serial_(&local.f32c.real, &result->real), nk_f32_to_f64_serial_(&local.f32c.imag, &result->imag);
        break;
    case nk_f16c_k:
        nk_f16_to_f32_serial_(&local.f16c.real, &real_f32), nk_f16_to_f32_serial_(&local.f16c.imag, &imag_f32);
        nk_f32_to_f64_serial_(&real_f32, &result->real), nk_f32_to_f64_serial_(&imag_f32, &result->imag);
        break;
    case nk_bf16c_k:
        nk_bf16_to_f32_serial_(&local.bf16c.real, &real_f32), nk_bf16_to_f32_serial_(&local.bf16c.imag, &imag_f32);
        nk_f32_to_f64_serial_(&real_f32, &result->real), nk_f32_to_f64_serial_(&imag_f32, &result->imag);
        break;
    case nk_i64_k: result->real = (nk_f64_t)local.i64; break;
    case nk_u64_k: result->real = (nk_f64_t)local.u64; break;
    case nk_i32_k: result->real = (nk_f64_t)local.i32; break;
    case nk_u32_k: result->real = (nk_f64_t)local.u32; break;
    case nk_i16_k: result->real = (nk_f64_t)local.i16; break;
    case nk_u16_k: result->real = (nk_f64_t)local.u16; break;
    case nk_i8_k: result->real = (nk_f64_t)local.i8; break;
    case nk_u8_k: result->real = (nk_f64_t)local.u8; break;
    case nk_e4m3_k:
        nk_e4m3_to_f32_serial_(&local.u8, &local.f32);
        nk_f32_to_f64_serial_(&local.f32, &result->real);
        break;
    case nk_e5m2_k:
        nk_e5m2_to_f32_serial_(&local.u8, &local.f32);
        nk_f32_to_f64_serial_(&local.f32, &result->real);
        break;
    case nk_e2m3_k:
        nk_e2m3_to_f32_serial_(&local.u8, &local.f32);
        nk_f32_to_f64_serial_(&local.f32, &result->real);
        break;
    case nk_e3m2_k:
        nk_e3m2_to_f32_serial_(&local.u8, &local.f32);
        nk_f32_to_f64_serial_(&local.f32, &result->real);
        break;
    case nk_ue8m0_k:
        nk_ue8m0_to_f32_serial_(&local.u8, &local.f32);
        nk_f32_to_f64_serial_(&local.f32, &result->real);
        break;
    case nk_ue4m3_k:
        nk_ue4m3_to_f32_serial_(&local.u8, &local.f32);
        nk_f32_to_f64_serial_(&local.f32, &result->real);
        break;
    default: return 0;
    }
    return 1;
}

/** Converts up to 8x values from @c from_ptr buffer into 8x puned buffer objects into a complex
 *  64-bit floating point representation. */
NUMKONG_INLINE void nk_scalar_buffers_to_f64c_serial_(                 //
    void const *from_ptr, nk_dtype_t from_dtype, nk_size_t from_count, //
    nk_scalar_buffer_t to_buffers[nk_at_least_(8)]) {

    nk_size_t i;
    switch (from_dtype) {
    // Sub-byte: u1 - 8 bits from 1 byte, LSB-first
    case nk_u1_k: {
        nk_u8_t byte = *(nk_u8_t const *)from_ptr;
        for (i = 0; i < 8; ++i) to_buffers[i].f64c.real = (byte >> i) & 1, to_buffers[i].f64c.imag = 0;
    } break;
    // Sub-byte: i4 - 8 nibbles from 4 bytes, low nibble = even index, sign-extended
    case nk_i4_k: {
        nk_i4x2_t const *pairs = (nk_i4x2_t const *)from_ptr;
        nk_i8_t unpacked[2];
        for (i = 0; i < from_count / NUMKONG_NIBBLES_PER_BYTE; ++i) {
            nk_i4x2_to_i8x2_serial_(&pairs[i], unpacked);
            to_buffers[i * 2].f64c.real = unpacked[0], to_buffers[i * 2].f64c.imag = 0;
            to_buffers[i * 2 + 1].f64c.real = unpacked[1], to_buffers[i * 2 + 1].f64c.imag = 0;
        }
    } break;
    // Sub-byte: u4 - 8 nibbles from 4 bytes, low nibble = even index
    case nk_u4_k: {
        nk_u4x2_t const *pairs = (nk_u4x2_t const *)from_ptr;
        nk_u8_t unpacked[2];
        for (i = 0; i < from_count / NUMKONG_NIBBLES_PER_BYTE; ++i) {
            nk_u4x2_to_u8x2_serial_(&pairs[i], unpacked);
            to_buffers[i * 2].f64c.real = unpacked[0], to_buffers[i * 2].f64c.imag = 0;
            to_buffers[i * 2 + 1].f64c.real = unpacked[1], to_buffers[i * 2 + 1].f64c.imag = 0;
        }
    } break;
    // Sub-byte: e2m1 - 8 nibbles from 4 bytes, low nibble = even index
    case nk_e2m1_k: {
        nk_e2m1x2_t const *pairs = (nk_e2m1x2_t const *)from_ptr;
        nk_f32_t unpacked[2];
        for (i = 0; i < from_count / NUMKONG_NIBBLES_PER_BYTE; ++i) {
            nk_e2m1x2_to_f32x2_serial_(&pairs[i], unpacked);
            to_buffers[i * 2].f64c.real = (nk_f64_t)unpacked[0], to_buffers[i * 2].f64c.imag = 0;
            to_buffers[i * 2 + 1].f64c.real = (nk_f64_t)unpacked[1], to_buffers[i * 2 + 1].f64c.imag = 0;
        }
    } break;
    // All byte-or-larger types: stage through a separate buffer to avoid
    // variable-length memcpy and type-punned read on the same union —
    // a pattern that triggers an ICE in MSVC's ARM64 optimizer (C1001).
    default: {
        nk_size_t stride = nk_size_divide_round_up_(nk_dtype_bits(from_dtype), NUMKONG_BITS_PER_BYTE);
        nk_scalar_buffer_t staged;
        for (i = 0; i < from_count; ++i) {
            staged.u64 = 0;
            nk_u8_t const *source = (nk_u8_t const *)from_ptr + i * stride;
            for (nk_size_t byte = 0; byte != stride; ++byte) staged.bytes[byte] = source[byte];
            nk_scalar_buffer_to_f64c_serial_(&staged, from_dtype, &to_buffers[i].f64c);
        }
    } break;
    }
}

/**
 *  @brief Narrows an f64c @p value into the appropriate typed member of @p buf.
 *
 *  Real types use only <tt>.real</tt>, complex types use both components. Safe when @p value aliases
 *  @p buf, for in-place conversion.
 *
 *  @note Integer targets, like i64 and i32, round through f64, losing precision beyond 2^53.
 *  @return 1 on success, 0 for unsupported types, such as sub-byte or unknown ones.
 */
NUMKONG_INLINE int nk_scalar_buffer_from_f64c_serial_(nk_f64c_t const *value, nk_scalar_buffer_t *buf,
                                                      nk_dtype_t dtype) {
    // Snapshot input so `value` may point into `buf` (e.g. in-place conversion within a union).
    nk_f64c_t local = *value;
    nk_f32_t temporary_f32;
    switch (dtype) {
    case nk_f64_k: buf->f64 = local.real; break;
    case nk_f32_k: nk_f64_to_f32_serial_(&local.real, &buf->f32); break;
    case nk_f16_k:
        nk_f64_to_f32_serial_(&local.real, &temporary_f32);
        nk_f32_to_f16_serial_(&temporary_f32, &buf->f16);
        break;
    case nk_bf16_k:
        nk_f64_to_f32_serial_(&local.real, &temporary_f32);
        nk_f32_to_bf16_serial_(&temporary_f32, &buf->bf16);
        break;
    case nk_f64c_k:
        buf->f64c.real = local.real;
        buf->f64c.imag = local.imag;
        break;
    case nk_f32c_k:
        nk_f64_to_f32_serial_(&local.real, &buf->f32c.real);
        nk_f64_to_f32_serial_(&local.imag, &buf->f32c.imag);
        break;
    case nk_f16c_k:
        nk_f64_to_f32_serial_(&local.real, &temporary_f32);
        nk_f32_to_f16_serial_(&temporary_f32, &buf->f16c.real);
        nk_f64_to_f32_serial_(&local.imag, &temporary_f32);
        nk_f32_to_f16_serial_(&temporary_f32, &buf->f16c.imag);
        break;
    case nk_bf16c_k:
        nk_f64_to_f32_serial_(&local.real, &temporary_f32);
        nk_f32_to_bf16_serial_(&temporary_f32, &buf->bf16c.real);
        nk_f64_to_f32_serial_(&local.imag, &temporary_f32);
        nk_f32_to_bf16_serial_(&temporary_f32, &buf->bf16c.imag);
        break;
    case nk_i64_k: nk_f64_to_i64_serial_(&local.real, &buf->i64); break;
    case nk_u64_k: nk_f64_to_u64_serial_(&local.real, &buf->u64); break;
    case nk_i32_k: nk_f64_to_i32_serial_(&local.real, &buf->i32); break;
    case nk_u32_k: nk_f64_to_u32_serial_(&local.real, &buf->u32); break;
    case nk_i16_k: nk_f64_to_i16_serial_(&local.real, &buf->i16); break;
    case nk_u16_k: nk_f64_to_u16_serial_(&local.real, &buf->u16); break;
    case nk_i8_k: nk_f64_to_i8_serial_(&local.real, &buf->i8); break;
    case nk_u8_k: nk_f64_to_u8_serial_(&local.real, &buf->u8); break;
    case nk_e4m3_k:
        nk_f64_to_f32_serial_(&local.real, &temporary_f32);
        nk_f32_to_e4m3_serial_(&temporary_f32, &buf->u8);
        break;
    case nk_e5m2_k:
        nk_f64_to_f32_serial_(&local.real, &temporary_f32);
        nk_f32_to_e5m2_serial_(&temporary_f32, &buf->u8);
        break;
    case nk_e2m3_k:
        nk_f64_to_f32_serial_(&local.real, &temporary_f32);
        nk_f32_to_e2m3_serial_(&temporary_f32, &buf->u8);
        break;
    case nk_e3m2_k:
        nk_f64_to_f32_serial_(&local.real, &temporary_f32);
        nk_f32_to_e3m2_serial_(&temporary_f32, &buf->u8);
        break;
    case nk_ue8m0_k:
        nk_f64_to_f32_serial_(&local.real, &temporary_f32);
        nk_f32_to_ue8m0_serial_(&temporary_f32, &buf->u8);
        break;
    case nk_ue4m3_k:
        nk_f64_to_f32_serial_(&local.real, &temporary_f32);
        nk_f32_to_ue4m3_serial_(&temporary_f32, &buf->u8);
        break;
    default: return 0;
    }
    return 1;
}

/** Converts up to 8x values from @c from_buffers buffer into 8x typed scalars. */
NUMKONG_INLINE void nk_scalar_buffers_from_f64c_serial_(    //
    nk_scalar_buffer_t const from_buffers[nk_at_least_(8)], //
    void *to_ptr, nk_dtype_t to_dtype, nk_size_t to_count) {

    nk_size_t i;
    switch (to_dtype) {
    // Sub-byte: u1 - 8 bits to 1 byte, LSB-first, non-zero → 1
    case nk_u1_k: {
        nk_u8_t *p = (nk_u8_t *)to_ptr;
        nk_u8_t byte = 0;
        for (i = 0; i < 8; ++i) byte |= (from_buffers[i].f64c.real != 0) << i;
        *p = byte;
    } break;
    // Sub-byte: i4 - 8 nibbles to 4 bytes, low nibble = even index
    case nk_i4_k: {
        nk_u8_t *p = (nk_u8_t *)to_ptr;
        for (i = 0; i < to_count / NUMKONG_NIBBLES_PER_BYTE; ++i) {
            nk_f64_t low = from_buffers[i * 2].f64c.real, high = from_buffers[i * 2 + 1].f64c.real;
            nk_i8_t high_code, low_code;
            high = high > 7 ? 7 : (high < -8 ? -8 : high);
            low = low > 7 ? 7 : (low < -8 ? -8 : low);
            nk_f64_to_i8_serial_(&high, &high_code), nk_f64_to_i8_serial_(&low, &low_code);
            p[i] = (nk_u8_t)(((high_code & 0x0F) << 4) | (low_code & 0x0F));
        }
    } break;
    // Sub-byte: u4 - 8 nibbles to 4 bytes, low nibble = even index
    case nk_u4_k: {
        nk_u8_t *p = (nk_u8_t *)to_ptr;
        for (i = 0; i < to_count / NUMKONG_NIBBLES_PER_BYTE; ++i) {
            nk_f64_t low = from_buffers[i * 2].f64c.real, high = from_buffers[i * 2 + 1].f64c.real;
            nk_u8_t high_code, low_code;
            high = high > 15 ? 15 : (high < 0 ? 0 : high);
            low = low > 15 ? 15 : (low < 0 ? 0 : low);
            nk_f64_to_u8_serial_(&high, &high_code), nk_f64_to_u8_serial_(&low, &low_code);
            p[i] = (nk_u8_t)((high_code << 4) | low_code);
        }
    } break;
    // Sub-byte: e2m1 - 8 nibbles to 4 bytes, low nibble = even index
    case nk_e2m1_k: {
        nk_e2m1x2_t *pairs = (nk_e2m1x2_t *)to_ptr;
        for (i = 0; i < to_count / NUMKONG_NIBBLES_PER_BYTE; ++i) {
            nk_f32_t paired[2];
            paired[0] = (nk_f32_t)from_buffers[i * 2].f64c.real;
            paired[1] = (i * 2 + 1 < to_count) ? (nk_f32_t)from_buffers[i * 2 + 1].f64c.real : 0.0f;
            nk_f32x2_to_e2m1x2_serial_(paired, &pairs[i]);
        }
    } break;
    // All byte-or-larger types: convert, then store relevant bytes
    default: {
        nk_size_t stride = nk_size_divide_round_up_(nk_dtype_bits(to_dtype), NUMKONG_BITS_PER_BYTE);
        nk_scalar_buffer_t tmp;
        for (i = 0; i < to_count; ++i) {
            nk_scalar_buffer_from_f64c_serial_(&from_buffers[i].f64c, &tmp, to_dtype);
            nk_u8_t *target = (nk_u8_t *)to_ptr + i * stride;
            for (nk_size_t byte = 0; byte != stride; ++byte) target[byte] = tmp.bytes[byte];
        }
    } break;
    }
}

/** Load 8 values from typed buffer into <tt>buf[i].i64</tt> (lossless widening for signed integers). */
NUMKONG_INLINE void nk_scalar_buffers_to_i64_serial_(                  //
    void const *from_ptr, nk_dtype_t from_dtype, nk_size_t from_count, //
    nk_scalar_buffer_t to_buffers[nk_at_least_(8)]) {                  //
    nk_size_t i;
    switch (from_dtype) {
    case nk_i64_k: {
        nk_i64_t const *p = (nk_i64_t const *)from_ptr;
        for (i = 0; i < from_count; ++i) to_buffers[i].i64 = p[i];
    } break;
    case nk_i32_k: {
        nk_i32_t const *p = (nk_i32_t const *)from_ptr;
        for (i = 0; i < from_count; ++i) to_buffers[i].i64 = p[i];
    } break;
    case nk_i16_k: {
        nk_i16_t const *p = (nk_i16_t const *)from_ptr;
        for (i = 0; i < from_count; ++i) to_buffers[i].i64 = p[i];
    } break;
    case nk_i8_k: {
        nk_i8_t const *p = (nk_i8_t const *)from_ptr;
        for (i = 0; i < from_count; ++i) to_buffers[i].i64 = p[i];
    } break;
    // Sub-byte: i4 - 4 bytes to 8 nibbles, sign-extend each nibble
    case nk_i4_k: {
        nk_i4x2_t const *pairs = (nk_i4x2_t const *)from_ptr;
        for (i = 0; i < from_count / NUMKONG_NIBBLES_PER_BYTE; ++i) {
            nk_i8_t unpacked[2];
            nk_i4x2_to_i8x2_serial_(&pairs[i], unpacked);
            to_buffers[i * 2].i64 = unpacked[0];
            to_buffers[i * 2 + 1].i64 = unpacked[1];
        }
    } break;
    case nk_u64_k: {
        nk_u64_t const *p = (nk_u64_t const *)from_ptr;
        for (i = 0; i < from_count; ++i) nk_u64_to_i64_serial_(&p[i], &to_buffers[i].i64);
    } break;
    case nk_u32_k: {
        nk_u32_t const *p = (nk_u32_t const *)from_ptr;
        for (i = 0; i < from_count; ++i) to_buffers[i].i64 = (nk_i64_t)p[i];
    } break;
    case nk_u16_k: {
        nk_u16_t const *p = (nk_u16_t const *)from_ptr;
        for (i = 0; i < from_count; ++i) to_buffers[i].i64 = (nk_i64_t)p[i];
    } break;
    case nk_u8_k: {
        nk_u8_t const *p = (nk_u8_t const *)from_ptr;
        for (i = 0; i < from_count; ++i) to_buffers[i].i64 = (nk_i64_t)p[i];
    } break;
    case nk_u4_k: {
        nk_u8_t const *p = (nk_u8_t const *)from_ptr;
        for (i = 0; i < from_count / NUMKONG_NIBBLES_PER_BYTE; ++i) {
            to_buffers[i * 2].i64 = (nk_i64_t)(p[i] & 0xF);
            to_buffers[i * 2 + 1].i64 = (nk_i64_t)(p[i] >> 4);
        }
    } break;
    // Sub-byte: u1 - 1 byte to 8 bits, LSB-first
    case nk_u1_k: {
        nk_u8_t byte = *(nk_u8_t const *)from_ptr;
        for (i = 0; i < 8; ++i) to_buffers[i].i64 = (byte >> i) & 1;
    } break;
    default: break;
    }
}

/**
 *  @brief Export 8 <tt>buf[i].i64</tt> values to typed buffer with saturation on downcast.
 *  @note Only handles integer and sub-byte targets. Float/complex targets are silently skipped.
 */
NUMKONG_INLINE void nk_scalar_buffers_from_i64_serial_(      //
    nk_scalar_buffer_t const from_buffers[nk_at_least_(8)],  //
    void *to_ptr, nk_dtype_t to_dtype, nk_size_t to_count) { //
    nk_size_t i;
    switch (to_dtype) {
    case nk_i64_k: {
        nk_i64_t *p = (nk_i64_t *)to_ptr;
        for (i = 0; i < to_count; ++i) p[i] = from_buffers[i].i64;
    } break;
    case nk_i32_k: {
        nk_i32_t *p = (nk_i32_t *)to_ptr;
        for (i = 0; i < to_count; ++i) nk_i64_to_i32_serial_(&from_buffers[i].i64, &p[i]);
    } break;
    case nk_i16_k: {
        nk_i16_t *p = (nk_i16_t *)to_ptr;
        for (i = 0; i < to_count; ++i) nk_i64_to_i16_serial_(&from_buffers[i].i64, &p[i]);
    } break;
    case nk_i8_k: {
        nk_i8_t *p = (nk_i8_t *)to_ptr;
        for (i = 0; i < to_count; ++i) nk_i64_to_i8_serial_(&from_buffers[i].i64, &p[i]);
    } break;
    // Unsigned targets: clamp negatives to 0
    case nk_u64_k: {
        nk_u64_t *p = (nk_u64_t *)to_ptr;
        for (i = 0; i < to_count; ++i) nk_i64_to_u64_serial_(&from_buffers[i].i64, &p[i]);
    } break;
    case nk_u32_k: {
        nk_u32_t *p = (nk_u32_t *)to_ptr;
        for (i = 0; i < to_count; ++i) nk_i64_to_u32_serial_(&from_buffers[i].i64, &p[i]);
    } break;
    case nk_u16_k: {
        nk_u16_t *p = (nk_u16_t *)to_ptr;
        for (i = 0; i < to_count; ++i) nk_i64_to_u16_serial_(&from_buffers[i].i64, &p[i]);
    } break;
    case nk_u8_k: {
        nk_u8_t *p = (nk_u8_t *)to_ptr;
        for (i = 0; i < to_count; ++i) nk_i64_to_u8_serial_(&from_buffers[i].i64, &p[i]);
    } break;
    // Sub-byte: i4 - 8 nibbles to 4 bytes, clamp [-8,7]
    case nk_i4_k: {
        nk_i4x2_t *p = (nk_i4x2_t *)to_ptr;
        for (i = 0; i < to_count / NUMKONG_NIBBLES_PER_BYTE; ++i) {
            nk_i64_t low = from_buffers[i * 2].i64;
            nk_i64_t high = (i * 2 + 1 < to_count) ? from_buffers[i * 2 + 1].i64 : 0;
            high = high > 7 ? 7 : (high < -8 ? -8 : high);
            low = low > 7 ? 7 : (low < -8 ? -8 : low);
            p[i] = (nk_u8_t)(((high & 0xF) << 4) | (low & 0xF));
        }
    } break;
    // Sub-byte: u4 - 8 nibbles to 4 bytes, clamp [0,15]
    case nk_u4_k: {
        nk_u4x2_t *p = (nk_u4x2_t *)to_ptr;
        for (i = 0; i < to_count / NUMKONG_NIBBLES_PER_BYTE; ++i) {
            nk_i64_t low = from_buffers[i * 2].i64;
            nk_i64_t high = (i * 2 + 1 < to_count) ? from_buffers[i * 2 + 1].i64 : 0;
            high = high < 0 ? 0 : (high > 15 ? 15 : high);
            low = low < 0 ? 0 : (low > 15 ? 15 : low);
            p[i] = (nk_u8_t)((high << 4) | low);
        }
    } break;
    // Sub-byte: u1 - 8 bits to 1 byte, LSB-first, non-zero becomes 1
    case nk_u1_k: {
        nk_u8_t byte = 0;
        for (i = 0; i < 8; ++i) byte |= (nk_u8_t)((from_buffers[i].i64 != 0) << i);
        *(nk_u8_t *)to_ptr = byte;
    } break;
    default: break;
    }
}

/** Load 8 values from typed buffer into <tt>buf[i].u64</tt> (lossless widening for unsigned integers). */
NUMKONG_INLINE void nk_scalar_buffers_to_u64_serial_(                  //
    void const *from_ptr, nk_dtype_t from_dtype, nk_size_t from_count, //
    nk_scalar_buffer_t to_buffers[nk_at_least_(8)]) {                  //
    nk_size_t i;
    switch (from_dtype) {
    case nk_u64_k: {
        nk_u64_t const *p = (nk_u64_t const *)from_ptr;
        for (i = 0; i < from_count; ++i) to_buffers[i].u64 = p[i];
    } break;
    case nk_u32_k: {
        nk_u32_t const *p = (nk_u32_t const *)from_ptr;
        for (i = 0; i < from_count; ++i) to_buffers[i].u64 = p[i];
    } break;
    case nk_u16_k: {
        nk_u16_t const *p = (nk_u16_t const *)from_ptr;
        for (i = 0; i < from_count; ++i) to_buffers[i].u64 = p[i];
    } break;
    case nk_u8_k: {
        nk_u8_t const *p = (nk_u8_t const *)from_ptr;
        for (i = 0; i < from_count; ++i) to_buffers[i].u64 = p[i];
    } break;
    // Sub-byte: u4 - 4 bytes to 8 nibbles, zero-extend
    case nk_u4_k: {
        nk_u4x2_t const *pairs = (nk_u4x2_t const *)from_ptr;
        for (i = 0; i < from_count / NUMKONG_NIBBLES_PER_BYTE; ++i) {
            nk_u8_t unpacked[2];
            nk_u4x2_to_u8x2_serial_(&pairs[i], unpacked);
            to_buffers[i * 2].u64 = unpacked[0];
            to_buffers[i * 2 + 1].u64 = unpacked[1];
        }
    } break;
    // Sub-byte: u1 - 1 byte to 8 bits, LSB-first
    case nk_u1_k: {
        nk_u8_t byte = *(nk_u8_t const *)from_ptr;
        for (i = 0; i < 8; ++i) to_buffers[i].u64 = (byte >> i) & 1;
    } break;
    default: break;
    }
}

/**
 *  @brief Export 8 <tt>buf[i].u64</tt> values to typed buffer with saturation on downcast.
 *  @note Only handles integer and sub-byte targets. Float/complex targets are silently skipped.
 */
NUMKONG_INLINE void nk_scalar_buffers_from_u64_serial_(      //
    nk_scalar_buffer_t const from_buffers[nk_at_least_(8)],  //
    void *to_ptr, nk_dtype_t to_dtype, nk_size_t to_count) { //
    nk_size_t i;
    switch (to_dtype) {
    case nk_u64_k: {
        nk_u64_t *p = (nk_u64_t *)to_ptr;
        for (i = 0; i < to_count; ++i) p[i] = from_buffers[i].u64;
    } break;
    case nk_u32_k: {
        nk_u32_t *p = (nk_u32_t *)to_ptr;
        for (i = 0; i < to_count; ++i) nk_u64_to_u32_serial_(&from_buffers[i].u64, &p[i]);
    } break;
    case nk_u16_k: {
        nk_u16_t *p = (nk_u16_t *)to_ptr;
        for (i = 0; i < to_count; ++i) nk_u64_to_u16_serial_(&from_buffers[i].u64, &p[i]);
    } break;
    case nk_u8_k: {
        nk_u8_t *p = (nk_u8_t *)to_ptr;
        for (i = 0; i < to_count; ++i) nk_u64_to_u8_serial_(&from_buffers[i].u64, &p[i]);
    } break;
    // Signed targets: clamp to i64_max
    case nk_i64_k: {
        nk_i64_t *p = (nk_i64_t *)to_ptr;
        for (i = 0; i < to_count; ++i) nk_u64_to_i64_serial_(&from_buffers[i].u64, &p[i]);
    } break;
    case nk_i32_k: {
        nk_i32_t *p = (nk_i32_t *)to_ptr;
        for (i = 0; i < to_count; ++i) nk_u64_to_i32_serial_(&from_buffers[i].u64, &p[i]);
    } break;
    case nk_i16_k: {
        nk_i16_t *p = (nk_i16_t *)to_ptr;
        for (i = 0; i < to_count; ++i) nk_u64_to_i16_serial_(&from_buffers[i].u64, &p[i]);
    } break;
    case nk_i8_k: {
        nk_i8_t *p = (nk_i8_t *)to_ptr;
        for (i = 0; i < to_count; ++i) nk_u64_to_i8_serial_(&from_buffers[i].u64, &p[i]);
    } break;
    // Sub-byte: u4 - 8 nibbles to 4 bytes, clamp [0,15]
    case nk_u4_k: {
        nk_u4x2_t *p = (nk_u4x2_t *)to_ptr;
        for (i = 0; i < to_count / NUMKONG_NIBBLES_PER_BYTE; ++i) {
            nk_u64_t low = from_buffers[i * 2].u64;
            nk_u64_t high = (i * 2 + 1 < to_count) ? from_buffers[i * 2 + 1].u64 : 0;
            high = high > 15 ? 15 : high;
            low = low > 15 ? 15 : low;
            p[i] = (nk_u8_t)((high << 4) | low);
        }
    } break;
    // Sub-byte: u1 - 8 bits to 1 byte, LSB-first, non-zero becomes 1
    case nk_u1_k: {
        nk_u8_t *p = (nk_u8_t *)to_ptr;
        nk_u8_t byte = 0;
        for (i = 0; i < 8; ++i) byte |= (from_buffers[i].u64 != 0) << i;
        *p = byte;
    } break;
    default: break;
    }
}

/** Widens a typed scalar from @p buf into @p result as f64, discarding the imaginary part. Safe
 *  when @p result aliases @p buf, for in-place conversion. */
NUMKONG_INLINE int nk_scalar_buffer_to_f64_serial_(nk_scalar_buffer_t const *buf, nk_dtype_t dtype, nk_f64_t *result) {
    nk_f64c_t temporary_f64c;
    int ok = nk_scalar_buffer_to_f64c_serial_(buf, dtype, &temporary_f64c);
    *result = temporary_f64c.real;
    return ok;
}

/**
 *  @brief Narrows an f64 @p value into the appropriate typed member of @p buf.
 *
 *  Safe when @p value aliases @p buf, for in-place use like
 *
 *  @code{.c}
 *  buf->f64 = x; from_f64(&buf->f64, buf, dtype)
 *  @endcode
 *
 *  @note Integer targets go through f64 rounding, so values beyond 2^53 may lose precision.
 */
NUMKONG_INLINE int nk_scalar_buffer_from_f64_serial_(nk_f64_t const *value, nk_scalar_buffer_t *buf, nk_dtype_t dtype) {
    nk_f64c_t temporary_f64c = {*value, 0};
    return nk_scalar_buffer_from_f64c_serial_(&temporary_f64c, buf, dtype);
}

#pragma region Public API

/** Converts @p n values of @p from_type into @p to_type, one at a time through the U64, I64 or
 *  F64C hub. */
NUMKONG_INLINE void nk_cast_elementwise_serial_(void const *from, nk_dtype_t from_type, nk_size_t n, void *to,
                                                nk_dtype_t to_type) {
    nk_assert_dims_(n, from_type);
    nk_assert_dims_(n, to_type);
    if (from_type == to_type) {
        nk_size_t size_bits = nk_dtype_bits(from_type);
        nk_size_t size_bytes = n * size_bits / NUMKONG_BITS_PER_BYTE;
        nk_u8_t const *source = (nk_u8_t const *)from;
        nk_u8_t *target = (nk_u8_t *)to;
        for (nk_size_t byte = 0; byte != size_bytes; ++byte) target[byte] = source[byte];
        return;
    }

    // F32 → BF16 skips the F64 hub, whose round trip may drop a NaN's sign and payload
    if ((from_type == nk_f32_k && to_type == nk_bf16_k) || (from_type == nk_f32c_k && to_type == nk_bf16c_k)) {
        nk_size_t const components = from_type == nk_f32c_k ? n * 2 : n;
        for (nk_size_t i = 0; i != components; ++i)
            nk_f32_to_bf16_serial_((nk_f32_t const *)from + i, (nk_bf16_t *)to + i);
        return;
    }

    // BF16 → F32 widens by the plain 16-bit shift, as the kernels do, so a signaling NaN stays one
    if ((from_type == nk_bf16_k && to_type == nk_f32_k) || (from_type == nk_bf16c_k && to_type == nk_f32c_k)) {
        nk_size_t const components = from_type == nk_bf16c_k ? n * 2 : n;
        for (nk_size_t i = 0; i != components; ++i)
            nk_bf16_to_f32_serial_((nk_bf16_t const *)from + i, (nk_f32_t *)to + i);
        return;
    }

    nk_size_t from_bits = nk_dtype_bits(from_type);
    nk_size_t to_bits = nk_dtype_bits(to_type);
    if (from_bits == 0 || to_bits == 0) return;

    // Byte steps per batch of NUMKONG_BITS_PER_BYTE elements
    nk_size_t from_step = from_bits;
    nk_size_t to_step = to_bits;

    nk_u8_t const *src = (nk_u8_t const *)from;
    nk_u8_t *dst = (nk_u8_t *)to;
    nk_dtype_family_t from_family = nk_dtype_family(from_type);
    nk_dtype_family_t to_family = nk_dtype_family(to_type);

    nk_size_t batches = n / NUMKONG_BITS_PER_BYTE;
    nk_size_t tail = n % NUMKONG_BITS_PER_BYTE;
    nk_scalar_buffer_t bufs[NUMKONG_BITS_PER_BYTE];

    // Both unsigned: u64 hub
    if (from_family == nk_dtype_family_uint_k && to_family == nk_dtype_family_uint_k) {
        for (nk_size_t b = 0; b < batches; ++b, src += from_step, dst += to_step) {
            nk_scalar_buffers_to_u64_serial_(src, from_type, NUMKONG_BITS_PER_BYTE, bufs);
            nk_scalar_buffers_from_u64_serial_(bufs, dst, to_type, NUMKONG_BITS_PER_BYTE);
        }
        if (tail) {
            nk_scalar_buffers_to_u64_serial_(src, from_type, tail, bufs);
            nk_scalar_buffers_from_u64_serial_(bufs, dst, to_type, tail);
        }
        return;
    }

    // Both integers, at least one signed: i64 hub
    if ((from_family == nk_dtype_family_int_k || from_family == nk_dtype_family_uint_k) &&
        (to_family == nk_dtype_family_int_k || to_family == nk_dtype_family_uint_k)) {
        for (nk_size_t b = 0; b < batches; ++b, src += from_step, dst += to_step) {
            nk_scalar_buffers_to_i64_serial_(src, from_type, NUMKONG_BITS_PER_BYTE, bufs);
            nk_scalar_buffers_from_i64_serial_(bufs, dst, to_type, NUMKONG_BITS_PER_BYTE);
        }
        if (tail) {
            nk_scalar_buffers_to_i64_serial_(src, from_type, tail, bufs);
            nk_scalar_buffers_from_i64_serial_(bufs, dst, to_type, tail);
        }
        return;
    }

    // Everything else: f64c hub (floats, complex, cross-category)
    for (nk_size_t b = 0; b < batches; ++b, src += from_step, dst += to_step) {
        nk_scalar_buffers_to_f64c_serial_(src, from_type, NUMKONG_BITS_PER_BYTE, bufs);
        nk_scalar_buffers_from_f64c_serial_(bufs, dst, to_type, NUMKONG_BITS_PER_BYTE);
    }
    if (tail) {
        nk_scalar_buffers_to_f64c_serial_(src, from_type, tail, bufs);
        nk_scalar_buffers_from_f64c_serial_(bufs, dst, to_type, tail);
    }
}

/*  The plans of the bulk casts on GPUs, walking the hubs the loop above picks. They are host code,
 *  shared by the Metal, CUDA and ROCm launchers and by a caller loading the SIMT kernels itself. */
#pragma region GPU Cast Plans

/** Whether F32 holds every value of @p dtype exactly, so a cast between two such types never
 *  needs the F64 hub. */
NUMKONG_CONSTEXPR int nk_dtype_f32_exact_serial_(nk_dtype_t dtype) {
    nk_dtype_family_t const family = nk_dtype_family(dtype);
    nk_size_t const bits = nk_dtype_bits(dtype);
    return dtype != nk_f64_k && dtype != nk_f64c_k &&
           (family == nk_dtype_family_int_k || family == nk_dtype_family_uint_k ? bits <= 16 : 1);
}

/** The alignment a device load or store of one @p dtype value needs: its component's size. */
NUMKONG_CONSTEXPR nk_size_t nk_dtype_alignment_serial_(nk_dtype_t dtype) {
    nk_size_t const bits = nk_dtype_bits(dtype);
    nk_size_t const component_bits = nk_dtype_family(dtype) == nk_dtype_family_complex_float_k ? bits / 2 : bits;
    return component_bits >= 8 ? component_bits / 8 : 1;
}

/** The hub a bulk cast converts through, as @c nk_cast_elementwise_serial_ picks it. */
typedef enum {

    /** The same type on both ends, copied as bytes. */
    nk_cast_hub_bytes_k = 0,

    /** F32 values or complex pairs narrowed straight to BF16, keeping NaN payloads. */
    nk_cast_hub_bf16_from_f32_k,

    /** BF16 values or complex pairs widened to F32 by the 16-bit shift, keeping NaN payloads. */
    nk_cast_hub_f32_from_bf16_k,

    /** Unsigned integers on both ends, through U64 with saturation. */
    nk_cast_hub_u64_k,

    /** Integers on both ends, one of them signed, through I64 with saturation. */
    nk_cast_hub_i64_k,

    /** Values that F32 holds exactly into types it narrows to, through a quieted F32 pair. */
    nk_cast_hub_f32c_k,

    /** Everything else, through an F64 pair. */
    nk_cast_hub_f64c_k,
} nk_cast_hub_t;

/** The plan of a bulk cast, everything but its two ends: Metal takes it after their addresses in
 *  @c nk_cast_plan_metal_t, and the SIMT kernels take it inside @c nk_cast_arguments_t. */
typedef struct {
    nk_u64_t count, units;
    nk_dtype_t from_dtype, to_dtype;
    nk_cast_hub_t hub;
    nk_u32_t unit_values;
} nk_cast_plan_t;

/** A bulk cast on the SIMT cores, passed by value as the kernel's only argument. */
typedef struct {
    unsigned char const *from;
    unsigned char *to;
    nk_cast_plan_t plan;
} nk_cast_arguments_t;

/** Plans the bulk cast of @p count values from @p from_dtype to @p to_dtype through the hub
 *  @c nk_cast_elementwise_serial_ would take, copying same-type bytes in the widest words the OR of
 *  both ends' @p addresses aligns. Returns zero when the serial cast writes nothing. */
NUMKONG_CONSTEXPR int nk_cast_plan_serial_(nk_dtype_t from_dtype, nk_dtype_t to_dtype, nk_size_t count,
                                           nk_size_t addresses, nk_cast_plan_t *plan) {
    nk_size_t const from_bits = nk_dtype_bits(from_dtype), to_bits = nk_dtype_bits(to_dtype);
    nk_dtype_family_t const from_family = nk_dtype_family(from_dtype), to_family = nk_dtype_family(to_dtype);
    int const from_integer = from_family == nk_dtype_family_int_k || from_family == nk_dtype_family_uint_k;
    int const to_integer = to_family == nk_dtype_family_int_k || to_family == nk_dtype_family_uint_k;
    nk_size_t const from_per_byte = from_bits && from_bits < NUMKONG_BITS_PER_BYTE ? NUMKONG_BITS_PER_BYTE / from_bits
                                                                                   : 1;
    nk_size_t const to_per_byte = to_bits && to_bits < NUMKONG_BITS_PER_BYTE ? NUMKONG_BITS_PER_BYTE / to_bits : 1;
    plan->count = count, plan->from_dtype = from_dtype, plan->to_dtype = to_dtype;
    plan->unit_values = (nk_u32_t)(from_per_byte > to_per_byte ? from_per_byte : to_per_byte);
    if (from_dtype == to_dtype) {
        plan->count = count * from_bits / NUMKONG_BITS_PER_BYTE;
        plan->hub = nk_cast_hub_bytes_k, plan->unit_values = 16;
        while ((addresses | plan->count) & (plan->unit_values - 1)) plan->unit_values /= 2;
    }
    else if (from_dtype == nk_f32_k && to_dtype == nk_bf16_k) { plan->hub = nk_cast_hub_bf16_from_f32_k; }
    else if (from_dtype == nk_f32c_k && to_dtype == nk_bf16c_k) {
        plan->hub = nk_cast_hub_bf16_from_f32_k, plan->count *= 2;
    }
    else if (from_dtype == nk_bf16_k && to_dtype == nk_f32_k) { plan->hub = nk_cast_hub_f32_from_bf16_k; }
    else if (from_dtype == nk_bf16c_k && to_dtype == nk_f32c_k) {
        plan->hub = nk_cast_hub_f32_from_bf16_k, plan->count *= 2;
    }
    else if (!from_bits || !to_bits) { return 0; }
    else if (from_family == nk_dtype_family_uint_k && to_family == nk_dtype_family_uint_k) {
        plan->hub = nk_cast_hub_u64_k;
    }
    else if (from_integer && to_integer) { plan->hub = nk_cast_hub_i64_k; }
    else if (nk_dtype_f32_exact_serial_(from_dtype) && nk_dtype_f32_exact_serial_(to_dtype)) {
        plan->hub = nk_cast_hub_f32c_k;
    }
    else { plan->hub = nk_cast_hub_f64c_k; }
    plan->units = nk_size_divide_round_up_(plan->count, plan->unit_values);
    return plan->units != 0;
}

#pragma endregion GPU Cast Plans

/** Maximum representable magnitude for each block-scaled element dtype (OCP MX / NVFP4 spec). */
NUMKONG_CONSTEXPR nk_f32_t nk_element_max_representable_serial_(nk_dtype_t element_dtype) {
    switch (element_dtype) {
    case nk_e5m2_k: return 57344.0f;
    case nk_e4m3_k: return 448.0f;
    case nk_e2m3_k: return 7.5f;
    case nk_e3m2_k: return 28.0f;
    case nk_e2m1_k: return 6.0f;
    case nk_i8_k: return 127.0f;
    default: return 1.0f;
    }
}

/** Block abs-max over n f32 values; propagates NaN so a NaN-containing block yields the scale
 *  dtype's NaN sentinel (0xFF for UE8M0) instead of silently dropping the NaN. */
NUMKONG_CONSTEXPR nk_f32_t nk_block_amax_f32_serial_(nk_f32_t const *src, nk_size_t n) {
    nk_f32_t amax = 0.0f;
    for (nk_size_t i = 0; i < n; ++i) {
        nk_f32_t a = src[i] < 0 ? -src[i] : src[i];
        if (a != a) return a; // NaN → scale becomes the format's NaN sentinel
        if (a > amax) amax = a;
    }
    return amax;
}

/** Decode a block's scale byte into f32 (UE8M0 or UE4M3). */
NUMKONG_CONSTEXPR nk_f32_t nk_block_scaled_decode_scale_serial_(nk_u8_t raw_scale, nk_dtype_t scale_dtype) {
    nk_f32_t result = 0.0f;
    if (scale_dtype == nk_ue8m0_k) nk_ue8m0_to_f32_serial_(&raw_scale, &result);
    else if (scale_dtype == nk_ue4m3_k) nk_ue4m3_to_f32_serial_(&raw_scale, &result);
    return result;
}

/**
 *  @brief Picks a block's scale byte from its abs-max @p block_amax, given the element format's
 *      max @p element_max, per-tensor multiplier @p tensor_scale, and scale dtype @p scale_dtype.
 *
 *  - UE8M0 (OCP MX): spec floor formula via @c nk_f32_block_amax_to_ue8m0_serial_ (MX carries no
 *    per-tensor scale, so @p tensor_scale is 1 here and unused).
 *  - UE4M3 (NVFP4): per-block scale relative to the per-tensor f32 scale, round-to-nearest-even
 *    (UE4M3's 3 mantissa bits make scale clipping negligible).
 */
NUMKONG_CONSTEXPR nk_u8_t nk_block_scaled_encode_scale_serial_(nk_f32_t block_amax, nk_f32_t element_max,
                                                               nk_f32_t tensor_scale, nk_dtype_t scale_dtype) {
    nk_u8_t raw = 0;
    if (scale_dtype == nk_ue8m0_k) { raw = nk_f32_block_amax_to_ue8m0_serial_(block_amax, element_max); }
    else if (scale_dtype == nk_ue4m3_k) {
        nk_f32_t scale_target = block_amax / element_max / tensor_scale;
        nk_f32_to_ue4m3_serial_(&scale_target, &raw);
    }
    return raw;
}

#if NUMKONG_TARGET_SERIAL
#if defined(__clang__)
#pragma clang attribute push(__attribute__((noinline)), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC optimize("no-tree-vectorize", "no-tree-slp-vectorize", "no-ipa-cp-clone", "no-inline")
#endif

NUMKONG_API void nk_nvfp4_to_f32x16_serial(nk_nvfp4_t const *src, nk_f32_t tensor_scale, nk_f32_t *dest) {
    nk_f32_t scale_f32;
    nk_ue4m3_to_f32_serial_(&src->scale_, &scale_f32);
    nk_f32_t effective_scale = scale_f32 * tensor_scale;
    for (nk_size_t i = 0; i < 16; i += 2) {
        nk_e2m1x2_to_f32x2_serial_(&src->elements_[i / 2], dest + i);
        dest[i] *= effective_scale;
        dest[i + 1] *= effective_scale;
    }
}

NUMKONG_API void nk_f32x16_to_nvfp4_serial(nk_f32_t const *src, nk_f32_t tensor_scale, nk_nvfp4_t *dest) {
    nk_f32_t block_amax = nk_block_amax_f32_serial_(src, 16);
    nk_f32_t scale_target = block_amax / 6.0f / (tensor_scale != 0.0f ? tensor_scale : 1.0f);
    nk_f32_to_ue4m3_serial_(&scale_target, &dest->scale_);
    nk_f32_t scale_f32;
    nk_ue4m3_to_f32_serial_(&dest->scale_, &scale_f32);
    nk_f32_t effective_scale = scale_f32 * tensor_scale;
    nk_f32_t reciprocal = effective_scale > 0.0f ? 1.0f / effective_scale : 0.0f;
    nk_f32_t scaled[2];
    for (nk_size_t i = 0; i < 16; i += 2) {
        scaled[0] = src[i] * reciprocal;
        scaled[1] = src[i + 1] * reciprocal;
        nk_f32x2_to_e2m1x2_serial_(scaled, &dest->elements_[i / 2]);
    }
}

NUMKONG_API void nk_mxfp4_to_f32x32_serial(nk_mxfp4_t const *src, nk_f32_t *dest) {
    nk_f32_t scale_f32;
    nk_ue8m0_to_f32_serial_(&src->scale_, &scale_f32);
    for (nk_size_t i = 0; i < 32; i += 2) {
        nk_e2m1x2_to_f32x2_serial_(&src->elements_[i / 2], dest + i);
        dest[i] *= scale_f32;
        dest[i + 1] *= scale_f32;
    }
}

NUMKONG_API void nk_f32x32_to_mxfp4_serial(nk_f32_t const *src, nk_mxfp4_t *dest) {
    nk_f32_t block_amax = nk_block_amax_f32_serial_(src, 32);
    dest->scale_ = nk_f32_block_amax_to_ue8m0_serial_(block_amax, 6.0f);
    nk_f32_t scale_f32;
    nk_ue8m0_to_f32_serial_(&dest->scale_, &scale_f32);
    nk_f32_t reciprocal = scale_f32 > 0.0f ? 1.0f / scale_f32 : 0.0f;
    nk_f32_t scaled[2];
    for (nk_size_t i = 0; i < 32; i += 2) {
        scaled[0] = src[i] * reciprocal;
        scaled[1] = src[i + 1] * reciprocal;
        nk_f32x2_to_e2m1x2_serial_(scaled, &dest->elements_[i / 2]);
    }
}

NUMKONG_API void nk_mxfp6e2m3_to_f32x32_serial(nk_mxfp6e2m3_t const *src, nk_f32_t *dest) {
    nk_f32_t scale_f32;
    nk_ue8m0_to_f32_serial_(&src->scale_, &scale_f32);
    for (nk_size_t i = 0; i < 32; ++i) {
        nk_e2m3_to_f32_serial_(&src->elements_[i], &dest[i]);
        dest[i] *= scale_f32;
    }
}

NUMKONG_API void nk_f32x32_to_mxfp6e2m3_serial(nk_f32_t const *src, nk_mxfp6e2m3_t *dest) {
    nk_f32_t block_amax = nk_block_amax_f32_serial_(src, 32);
    dest->scale_ = nk_f32_block_amax_to_ue8m0_serial_(block_amax, 7.5f);
    nk_f32_t scale_f32;
    nk_ue8m0_to_f32_serial_(&dest->scale_, &scale_f32);
    nk_f32_t reciprocal = scale_f32 > 0.0f ? 1.0f / scale_f32 : 0.0f;
    for (nk_size_t i = 0; i < 32; ++i) {
        nk_f32_t scaled = src[i] * reciprocal;
        nk_f32_to_e2m3_serial_(&scaled, &dest->elements_[i]);
    }
}

NUMKONG_API void nk_mxfp6e3m2_to_f32x32_serial(nk_mxfp6e3m2_t const *src, nk_f32_t *dest) {
    nk_f32_t scale_f32;
    nk_ue8m0_to_f32_serial_(&src->scale_, &scale_f32);
    for (nk_size_t i = 0; i < 32; ++i) {
        nk_e3m2_to_f32_serial_(&src->elements_[i], &dest[i]);
        dest[i] *= scale_f32;
    }
}

NUMKONG_API void nk_f32x32_to_mxfp6e3m2_serial(nk_f32_t const *src, nk_mxfp6e3m2_t *dest) {
    nk_f32_t block_amax = nk_block_amax_f32_serial_(src, 32);
    dest->scale_ = nk_f32_block_amax_to_ue8m0_serial_(block_amax, 28.0f);
    nk_f32_t scale_f32;
    nk_ue8m0_to_f32_serial_(&dest->scale_, &scale_f32);
    nk_f32_t reciprocal = scale_f32 > 0.0f ? 1.0f / scale_f32 : 0.0f;
    for (nk_size_t i = 0; i < 32; ++i) {
        nk_f32_t scaled = src[i] * reciprocal;
        nk_f32_to_e3m2_serial_(&scaled, &dest->elements_[i]);
    }
}

NUMKONG_API void nk_mxfp8e4m3_to_f32x32_serial(nk_mxfp8e4m3_t const *src, nk_f32_t *dest) {
    nk_f32_t scale_f32;
    nk_ue8m0_to_f32_serial_(&src->scale_, &scale_f32);
    for (nk_size_t i = 0; i < 32; ++i) {
        nk_e4m3_to_f32_serial_(&src->elements_[i], &dest[i]);
        dest[i] *= scale_f32;
    }
}

NUMKONG_API void nk_f32x32_to_mxfp8e4m3_serial(nk_f32_t const *src, nk_mxfp8e4m3_t *dest) {
    nk_f32_t block_amax = nk_block_amax_f32_serial_(src, 32);
    dest->scale_ = nk_f32_block_amax_to_ue8m0_serial_(block_amax, 448.0f);
    nk_f32_t scale_f32;
    nk_ue8m0_to_f32_serial_(&dest->scale_, &scale_f32);
    nk_f32_t reciprocal = scale_f32 > 0.0f ? 1.0f / scale_f32 : 0.0f;
    for (nk_size_t i = 0; i < 32; ++i) {
        nk_f32_t scaled = src[i] * reciprocal;
        nk_f32_to_e4m3_serial_(&scaled, &dest->elements_[i]);
    }
}

NUMKONG_API void nk_mxfp8e5m2_to_f32x32_serial(nk_mxfp8e5m2_t const *src, nk_f32_t *dest) {
    nk_f32_t scale_f32;
    nk_ue8m0_to_f32_serial_(&src->scale_, &scale_f32);
    for (nk_size_t i = 0; i < 32; ++i) {
        nk_e5m2_to_f32_serial_(&src->elements_[i], &dest[i]);
        dest[i] *= scale_f32;
    }
}

NUMKONG_API void nk_f32x32_to_mxfp8e5m2_serial(nk_f32_t const *src, nk_mxfp8e5m2_t *dest) {
    nk_f32_t block_amax = nk_block_amax_f32_serial_(src, 32);
    dest->scale_ = nk_f32_block_amax_to_ue8m0_serial_(block_amax, 57344.0f);
    nk_f32_t scale_f32;
    nk_ue8m0_to_f32_serial_(&dest->scale_, &scale_f32);
    nk_f32_t reciprocal = scale_f32 > 0.0f ? 1.0f / scale_f32 : 0.0f;
    for (nk_size_t i = 0; i < 32; ++i) {
        nk_f32_t scaled = src[i] * reciprocal;
        nk_f32_to_e5m2_serial_(&scaled, &dest->elements_[i]);
    }
}

NUMKONG_API void nk_mxint8_to_f32x32_serial(nk_mxint8_t const *src, nk_f32_t *dest) {
    nk_f32_t scale_f32;
    nk_ue8m0_to_f32_serial_(&src->scale_, &scale_f32);
    for (nk_size_t i = 0; i < 32; ++i) dest[i] = (nk_f32_t)src->elements_[i] * scale_f32;
}

NUMKONG_API void nk_f32x32_to_mxint8_serial(nk_f32_t const *src, nk_mxint8_t *dest) {
    nk_f32_t block_amax = nk_block_amax_f32_serial_(src, 32);
    dest->scale_ = nk_f32_block_amax_to_ue8m0_serial_(block_amax, 127.0f);
    nk_f32_t scale_f32;
    nk_ue8m0_to_f32_serial_(&dest->scale_, &scale_f32);
    nk_f32_t reciprocal = scale_f32 > 0.0f ? 1.0f / scale_f32 : 0.0f;
    for (nk_size_t i = 0; i < 32; ++i) {
        nk_f32_t scaled = src[i] * reciprocal;
        nk_f32_to_i8_serial_(&scaled, &dest->elements_[i]);
    }
}

NUMKONG_API nk_size_t nk_block_scaled_elements_size(nk_size_t count, nk_block_scaled_format_t format) {
    nk_size_t bits_per_element = nk_dtype_bits(format.element_dtype);
    return count * bits_per_element / NUMKONG_BITS_PER_BYTE;
}

NUMKONG_API nk_size_t nk_block_scaled_scales_size(nk_size_t count, nk_block_scaled_format_t format) {
    if (format.scale_dtype == nk_dtype_unknown_k || format.block_size == 0) return 0;
    return nk_size_divide_round_up_(count, format.block_size);
}

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif
#endif // NUMKONG_TARGET_SERIAL

/** The codes, scales and tensor scale behind @p operand of @p dtype, a plain pointer with none for
 *  plain dtypes. Every MX reference shares the layout of @c nk_mxfp4_cref_t, and the pointers are
 *  never read, only compared. */
typedef struct {
    void *codes;
    nk_u8_t *scales;
    nk_f32_t *tensor_scale;
} nk_cast_operand_t;

NUMKONG_INLINE nk_cast_operand_t nk_cast_operand_serial_(nk_dtype_t dtype, void const *operand) {
    nk_cast_operand_t unpacked = {(void *)operand, NUMKONG_NULL, NUMKONG_NULL};
    if (dtype == nk_nvfp4_k) {
        nk_nvfp4_ref_t const *reference = (nk_nvfp4_ref_t const *)operand;
        unpacked.codes = reference->elements, unpacked.scales = (nk_u8_t *)reference->scales;
        unpacked.tensor_scale = reference->tensor_scale;
    }
    else if (nk_dtype_is_block_scaled(dtype)) {
        nk_mxfp4_ref_t const *reference = (nk_mxfp4_ref_t const *)operand;
        unpacked.codes = reference->elements, unpacked.scales = (nk_u8_t *)reference->scales;
    }
    return unpacked;
}

/** Multiplies @p count @p values by @p scale in place. */
NUMKONG_INLINE void nk_block_scale_f32_serial_(nk_f32_t *values, nk_size_t count, nk_f32_t scale) {
    for (nk_size_t index = 0; index < count; ++index) values[index] *= scale;
}

/** Writes @p count @p values times @p multiplier into @p saturated, clamped to @p limit in
 *  magnitude so finite inputs never overflow to infinity, while infinities and NaN pass through. */
NUMKONG_INLINE void nk_block_saturate_f32_serial_(nk_f32_t const *values, nk_size_t count, nk_f32_t multiplier,
                                                  nk_f32_t limit, nk_f32_t *saturated) {
    for (nk_size_t index = 0; index < count; ++index) {
        nk_fui32_t value;
        value.f = values[index] * multiplier;
        // Bits, not a comparison, as header-only builds may enable fast math
        nk_u32_t const infinite = (value.u & 0x7FFFFFFFu) == 0x7F800000u;
        saturated[index] = infinite ? value.f : value.f > limit ? limit : (value.f < -limit ? -limit : value.f);
    }
}

/** Raises @p amax to the largest magnitude among @p count @p values, skipping NaNs. */
NUMKONG_INLINE nk_f32_t nk_tensor_amax_f32_serial_(nk_f32_t const *values, nk_size_t count, nk_f32_t amax) {
    for (nk_size_t index = 0; index < count; ++index) {
        nk_f32_t const magnitude = values[index] < 0 ? -values[index] : values[index];
        amax = magnitude > amax ? magnitude : amax;
    }
    return amax;
}

/** Multiplies @p count values of one MX block by its UE8M0 @p scale. */
NUMKONG_INLINE void nk_mx_block_to_f32_serial_(nk_f32_t *values, nk_size_t count, nk_u8_t const *scale) {
    nk_f32_t multiplier;
    nk_ue8m0_to_f32_serial_(scale, &multiplier);
    nk_block_scale_f32_serial_(values, count, multiplier);
}

/** Multiplies @p count values, at most two NVFP4 blocks, by each block's UE4M3 scale from @p scales
 *  and by @p tensor_scale. */
NUMKONG_INLINE void nk_nvfp4_blocks_to_f32_serial_(nk_f32_t *values, nk_size_t count, nk_u8_t const *scales,
                                                   nk_f32_t tensor_scale) {
    for (nk_size_t block = 0; block < count; block += 16) {
        nk_f32_t multiplier;
        nk_ue4m3_to_f32_serial_(scales + block / 16, &multiplier);
        nk_block_scale_f32_serial_(values + block, count - block < 16 ? count - block : 16, multiplier * tensor_scale);
    }
}

/** Picks the UE8M0 @p scale of one MX block from its amax and @p element_max, then writes the
 *  values over that scale into @p saturated, clamped to @p element_max in magnitude. */
NUMKONG_INLINE void nk_f32_to_mx_block_serial_(nk_f32_t const *values, nk_size_t count, nk_f32_t element_max,
                                               nk_u8_t *scale, nk_f32_t *saturated) {
    nk_f32_t effective_scale;
    *scale = nk_f32_block_amax_to_ue8m0_serial_(nk_block_amax_f32_serial_(values, count), element_max);
    nk_ue8m0_to_f32_serial_(scale, &effective_scale);
    nk_block_saturate_f32_serial_(values, count, effective_scale > 0 ? 1.0f / effective_scale : 0.0f, element_max,
                                  saturated);
}

/** Picks the UE4M3 scale of each of at most two NVFP4 blocks from its amax and @p tensor_scale,
 *  then writes the values over both scales into @p saturated, clamped to 6 in magnitude. */
NUMKONG_INLINE void nk_f32_to_nvfp4_blocks_serial_(nk_f32_t const *values, nk_size_t count, nk_f32_t tensor_scale,
                                                   nk_u8_t *scales, nk_f32_t *saturated) {
    for (nk_size_t block = 0; block < count; block += 16) {
        nk_size_t const block_count = count - block < 16 ? count - block : 16;
        nk_f32_t const target = nk_block_amax_f32_serial_(values + block, block_count) / 6.0f / tensor_scale;
        nk_f32_t effective_scale;
        nk_f32_to_ue4m3_serial_(&target, scales + block / 16);
        nk_ue4m3_to_f32_serial_(scales + block / 16, &effective_scale);
        effective_scale *= tensor_scale;
        nk_block_saturate_f32_serial_(values + block, block_count, effective_scale > 0 ? 1.0f / effective_scale : 0.0f,
                                      6.0f, saturated + block);
    }
}

NUMKONG_INLINE void nk_nvfp4_codes_to_f32_serial_(void const *codes, nk_u8_t const *scales, nk_f32_t tensor_scale,
                                                  nk_size_t start, nk_size_t valid, nk_f32_t *values) {
    for (nk_size_t index = 0; index + 2 <= valid; index += 2)
        nk_e2m1x2_to_f32x2_serial_((nk_e2m1x2_t const *)codes + (start + index) / 2, values + index);
    nk_nvfp4_blocks_to_f32_serial_(values, valid, scales + start / 16, tensor_scale);
}

NUMKONG_INLINE void nk_f32_to_nvfp4_codes_serial_(nk_f32_t const *values, nk_size_t start, nk_size_t valid, void *codes,
                                                  nk_u8_t *scales, nk_f32_t tensor_scale) {
    nk_f32_t saturated[32];
    nk_f32_to_nvfp4_blocks_serial_(values, valid, tensor_scale, scales + start / 16, saturated);
    for (nk_size_t index = 0; index + 2 <= valid; index += 2)
        nk_f32x2_to_e2m1x2_serial_(saturated + index, (nk_e2m1x2_t *)codes + (start + index) / 2);
}

NUMKONG_INLINE void nk_mxfp4_codes_to_f32_serial_(void const *codes, nk_u8_t const *scales, nk_size_t start,
                                                  nk_size_t valid, nk_f32_t *values) {
    for (nk_size_t index = 0; index + 2 <= valid; index += 2)
        nk_e2m1x2_to_f32x2_serial_((nk_e2m1x2_t const *)codes + (start + index) / 2, values + index);
    nk_mx_block_to_f32_serial_(values, valid, scales + start / 32);
}

NUMKONG_INLINE void nk_f32_to_mxfp4_codes_serial_(nk_f32_t const *values, nk_size_t start, nk_size_t valid, void *codes,
                                                  nk_u8_t *scales, nk_f32_t tensor_scale) {
    nk_unused_(tensor_scale);
    nk_f32_t saturated[32];
    nk_f32_to_mx_block_serial_(values, valid, 6.0f, scales + start / 32, saturated);
    for (nk_size_t index = 0; index + 2 <= valid; index += 2)
        nk_f32x2_to_e2m1x2_serial_(saturated + index, (nk_e2m1x2_t *)codes + (start + index) / 2);
}

NUMKONG_INLINE void nk_mxfp6e2m3_codes_to_f32_serial_(void const *codes, nk_u8_t const *scales, nk_size_t start,
                                                      nk_size_t valid, nk_f32_t *values) {
    for (nk_size_t index = 0; index < valid; ++index)
        nk_e2m3_to_f32_serial_((nk_e2m3_t const *)codes + start + index, values + index);
    nk_mx_block_to_f32_serial_(values, valid, scales + start / 32);
}

NUMKONG_INLINE void nk_f32_to_mxfp6e2m3_codes_serial_(nk_f32_t const *values, nk_size_t start, nk_size_t valid,
                                                      void *codes, nk_u8_t *scales, nk_f32_t tensor_scale) {
    nk_unused_(tensor_scale);
    nk_f32_t saturated[32];
    nk_f32_to_mx_block_serial_(values, valid, 7.5f, scales + start / 32, saturated);
    for (nk_size_t index = 0; index < valid; ++index)
        nk_f32_to_e2m3_serial_(saturated + index, (nk_e2m3_t *)codes + start + index);
}

NUMKONG_INLINE void nk_mxfp6e3m2_codes_to_f32_serial_(void const *codes, nk_u8_t const *scales, nk_size_t start,
                                                      nk_size_t valid, nk_f32_t *values) {
    for (nk_size_t index = 0; index < valid; ++index)
        nk_e3m2_to_f32_serial_((nk_e3m2_t const *)codes + start + index, values + index);
    nk_mx_block_to_f32_serial_(values, valid, scales + start / 32);
}

NUMKONG_INLINE void nk_f32_to_mxfp6e3m2_codes_serial_(nk_f32_t const *values, nk_size_t start, nk_size_t valid,
                                                      void *codes, nk_u8_t *scales, nk_f32_t tensor_scale) {
    nk_unused_(tensor_scale);
    nk_f32_t saturated[32];
    nk_f32_to_mx_block_serial_(values, valid, 28.0f, scales + start / 32, saturated);
    for (nk_size_t index = 0; index < valid; ++index)
        nk_f32_to_e3m2_serial_(saturated + index, (nk_e3m2_t *)codes + start + index);
}

NUMKONG_INLINE void nk_mxfp8e4m3_codes_to_f32_serial_(void const *codes, nk_u8_t const *scales, nk_size_t start,
                                                      nk_size_t valid, nk_f32_t *values) {
    for (nk_size_t index = 0; index < valid; ++index)
        nk_e4m3_to_f32_serial_((nk_e4m3_t const *)codes + start + index, values + index);
    nk_mx_block_to_f32_serial_(values, valid, scales + start / 32);
}

NUMKONG_INLINE void nk_f32_to_mxfp8e4m3_codes_serial_(nk_f32_t const *values, nk_size_t start, nk_size_t valid,
                                                      void *codes, nk_u8_t *scales, nk_f32_t tensor_scale) {
    nk_unused_(tensor_scale);
    nk_f32_t saturated[32];
    nk_f32_to_mx_block_serial_(values, valid, 448.0f, scales + start / 32, saturated);
    for (nk_size_t index = 0; index < valid; ++index)
        nk_f32_to_e4m3_serial_(saturated + index, (nk_e4m3_t *)codes + start + index);
}

NUMKONG_INLINE void nk_mxfp8e5m2_codes_to_f32_serial_(void const *codes, nk_u8_t const *scales, nk_size_t start,
                                                      nk_size_t valid, nk_f32_t *values) {
    for (nk_size_t index = 0; index < valid; ++index)
        nk_e5m2_to_f32_serial_((nk_e5m2_t const *)codes + start + index, values + index);
    nk_mx_block_to_f32_serial_(values, valid, scales + start / 32);
}

NUMKONG_INLINE void nk_f32_to_mxfp8e5m2_codes_serial_(nk_f32_t const *values, nk_size_t start, nk_size_t valid,
                                                      void *codes, nk_u8_t *scales, nk_f32_t tensor_scale) {
    nk_unused_(tensor_scale);
    nk_f32_t saturated[32];
    nk_f32_to_mx_block_serial_(values, valid, 57344.0f, scales + start / 32, saturated);
    for (nk_size_t index = 0; index < valid; ++index)
        nk_f32_to_e5m2_serial_(saturated + index, (nk_e5m2_t *)codes + start + index);
}

NUMKONG_INLINE void nk_mxint8_codes_to_f32_serial_(void const *codes, nk_u8_t const *scales, nk_size_t start,
                                                   nk_size_t valid, nk_f32_t *values) {
    for (nk_size_t index = 0; index < valid; ++index)
        nk_i8_to_f32_serial_((nk_i8_t const *)codes + start + index, values + index);
    nk_mx_block_to_f32_serial_(values, valid, scales + start / 32);
}

NUMKONG_INLINE void nk_f32_to_mxint8_codes_serial_(nk_f32_t const *values, nk_size_t start, nk_size_t valid,
                                                   void *codes, nk_u8_t *scales, nk_f32_t tensor_scale) {
    nk_unused_(tensor_scale);
    nk_f32_t saturated[32];
    nk_f32_to_mx_block_serial_(values, valid, 127.0f, scales + start / 32, saturated);
    for (nk_size_t index = 0; index < valid; ++index)
        nk_f32_to_i8_serial_(saturated + index, (nk_i8_t *)codes + start + index);
}

#if NUMKONG_TARGET_SERIAL
#if defined(__clang__)
#pragma clang attribute push(__attribute__((noinline)), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC optimize("no-tree-vectorize", "no-tree-slp-vectorize", "no-ipa-cp-clone", "no-inline")
#endif

NUMKONG_API nk_status_t nk_cast_serial(void const *from, nk_dtype_t from_dtype, void *to, nk_dtype_t to_dtype,
                                       nk_size_t count, nk_stream_t stream) {
    if (stream) return nk_device_memory_mismatch_k;
    if (!nk_dtype_is_block_scaled(from_dtype) && !nk_dtype_is_block_scaled(to_dtype)) {
        nk_cast_elementwise_serial_(from, from_dtype, count, to, to_dtype);
        return nk_success_k;
    }
    nk_cast_operand_t const source = nk_cast_operand_serial_(from_dtype, from),
                            target = nk_cast_operand_serial_(to_dtype, to);
    nk_f32_t const from_tensor_scale = source.tensor_scale != NUMKONG_NULL ? *source.tensor_scale : 1.0f;
    nk_f32_t to_tensor_scale = target.tensor_scale != NUMKONG_NULL ? *target.tensor_scale : 1.0f;
    nk_f32_t values[32], tensor_amax = 0.0f;
    // A zero NVFP4 tensor scale is derived first: the source amax over E2M1's 6 times UE4M3's 448
    for (int measuring = to_tensor_scale == 0.0f; measuring >= 0; --measuring) {
        for (nk_size_t start = 0; start < count; start += 32) {
            nk_size_t const valid = count - start < 32 ? count - start : 32;
            switch (from_dtype) {
            case nk_nvfp4_k:
                nk_nvfp4_codes_to_f32_serial_(source.codes, source.scales, from_tensor_scale, start, valid, values);
                break;
            case nk_mxfp4_k: nk_mxfp4_codes_to_f32_serial_(source.codes, source.scales, start, valid, values); break;
            case nk_mxfp6e2m3_k:
                nk_mxfp6e2m3_codes_to_f32_serial_(source.codes, source.scales, start, valid, values);
                break;
            case nk_mxfp6e3m2_k:
                nk_mxfp6e3m2_codes_to_f32_serial_(source.codes, source.scales, start, valid, values);
                break;
            case nk_mxfp8e4m3_k:
                nk_mxfp8e4m3_codes_to_f32_serial_(source.codes, source.scales, start, valid, values);
                break;
            case nk_mxfp8e5m2_k:
                nk_mxfp8e5m2_codes_to_f32_serial_(source.codes, source.scales, start, valid, values);
                break;
            case nk_mxint8_k: nk_mxint8_codes_to_f32_serial_(source.codes, source.scales, start, valid, values); break;
            default:
                nk_cast_elementwise_serial_(
                    (nk_u8_t const *)from + start * nk_dtype_bits(from_dtype) / NUMKONG_BITS_PER_BYTE, from_dtype,
                    valid, values, nk_f32_k);
                break;
            }
            if (measuring) {
                tensor_amax = nk_tensor_amax_f32_serial_(values, valid, tensor_amax);
                continue;
            }
            switch (to_dtype) {
            case nk_nvfp4_k:
                nk_f32_to_nvfp4_codes_serial_(values, start, valid, target.codes, target.scales, to_tensor_scale);
                break;
            case nk_mxfp4_k:
                nk_f32_to_mxfp4_codes_serial_(values, start, valid, target.codes, target.scales, to_tensor_scale);
                break;
            case nk_mxfp6e2m3_k:
                nk_f32_to_mxfp6e2m3_codes_serial_(values, start, valid, target.codes, target.scales, to_tensor_scale);
                break;
            case nk_mxfp6e3m2_k:
                nk_f32_to_mxfp6e3m2_codes_serial_(values, start, valid, target.codes, target.scales, to_tensor_scale);
                break;
            case nk_mxfp8e4m3_k:
                nk_f32_to_mxfp8e4m3_codes_serial_(values, start, valid, target.codes, target.scales, to_tensor_scale);
                break;
            case nk_mxfp8e5m2_k:
                nk_f32_to_mxfp8e5m2_codes_serial_(values, start, valid, target.codes, target.scales, to_tensor_scale);
                break;
            case nk_mxint8_k:
                nk_f32_to_mxint8_codes_serial_(values, start, valid, target.codes, target.scales, to_tensor_scale);
                break;
            default:
                nk_cast_elementwise_serial_(values, nk_f32_k, valid,
                                            (nk_u8_t *)to + start * nk_dtype_bits(to_dtype) / NUMKONG_BITS_PER_BYTE,
                                            to_dtype);
                break;
            }
        }
        if (measuring) to_tensor_scale = *target.tensor_scale = tensor_amax > 0 ? tensor_amax / (6.0f * 448.0f) : 1.0f;
    }
    return nk_success_k;
}

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif
#endif // NUMKONG_TARGET_SERIAL

#pragma endregion Public API

#if defined(__GNUC__) && !defined(__clang__) && NUMKONG_ARCH_ARM64_
#pragma GCC pop_options
#endif

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_CAST_SERIAL_H
