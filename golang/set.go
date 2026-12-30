// Hamming and Jaccard distances over bit vectors, bytes and set-hash signatures.
//
// File: golang/set.go
// Author: Ash Vardanian
// Date: March 14, 2026

package numkong

// #include "numkong/numkong.h"
import "C"

// HammingU8 counts the positions at which two U8 vectors differ.
// Both slices must have the same length.
func HammingU8(a, b []U8) (U32, error) {
	if len(a) != len(b) {
		return 0, statusError(C.nk_unexpected_dimensions_k)
	}
	if len(a) == 0 {
		return 0, nil
	}
	var result C.nk_u32_t
	status := C.nk_hamming_u8_best(
		(*C.nk_u8_t)(&a[0]), (*C.nk_u8_t)(&b[0]), C.nk_size_t(len(a)), &result, C.nk_cap_cpus_k, nil)
	return U32(result), statusError(status)
}

// HammingU1 computes the Hamming distance between two binary vectors of depth dimensions, a
// multiple of 8, and both slices hold at least [DimensionsToValues]("u1", depth) bytes.
func HammingU1(a, b []U1x8, depth int) (U32, error) {
	if err := checkRows(C.nk_u1_k, 1, depth, 0, min(len(a), len(b)), 0); err != nil {
		return 0, err
	}
	if depth == 0 {
		return 0, nil
	}
	var result C.nk_u32_t
	status := C.nk_hamming_u1_best(
		(*C.nk_u1x8_t)(&a[0]), (*C.nk_u1x8_t)(&b[0]), C.nk_size_t(depth), &result, C.nk_cap_cpus_k, nil)
	return U32(result), statusError(status)
}

// JaccardU1 computes the Jaccard distance between two binary vectors of depth dimensions, a
// multiple of 8, and both slices hold at least [DimensionsToValues]("u1", depth) bytes.
func JaccardU1(a, b []U1x8, depth int) (F32, error) {
	if err := checkRows(C.nk_u1_k, 1, depth, 0, min(len(a), len(b)), 0); err != nil {
		return 0, err
	}
	if depth == 0 {
		return 0, nil
	}
	var result C.nk_f32_t
	status := C.nk_jaccard_u1_best(
		(*C.nk_u1x8_t)(&a[0]), (*C.nk_u1x8_t)(&b[0]), C.nk_size_t(depth), &result, C.nk_cap_cpus_k, nil)
	return F32(result), statusError(status)
}

// JaccardU16 computes the Jaccard distance between two U16 set-hash vectors.
// Both slices must have the same length.
func JaccardU16(a, b []U16) (F32, error) {
	if len(a) != len(b) {
		return 0, statusError(C.nk_unexpected_dimensions_k)
	}
	if len(a) == 0 {
		return 0, nil
	}
	var result C.nk_f32_t
	status := C.nk_jaccard_u16_best(
		(*C.nk_u16_t)(&a[0]), (*C.nk_u16_t)(&b[0]), C.nk_size_t(len(a)), &result, C.nk_cap_cpus_k, nil)
	return F32(result), statusError(status)
}

// JaccardU32 computes the Jaccard distance between two U32 set-hash vectors.
// Both slices must have the same length.
func JaccardU32(a, b []U32) (F32, error) {
	if len(a) != len(b) {
		return 0, statusError(C.nk_unexpected_dimensions_k)
	}
	if len(a) == 0 {
		return 0, nil
	}
	var result C.nk_f32_t
	status := C.nk_jaccard_u32_best(
		(*C.nk_u32_t)(&a[0]), (*C.nk_u32_t)(&b[0]), C.nk_size_t(len(a)), &result, C.nk_cap_cpus_k, nil)
	return F32(result), statusError(status)
}
