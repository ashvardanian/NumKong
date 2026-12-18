// Hamming and Jaccard distances over bit vectors, bytes and set-hash signatures.
//
// File: golang/set.go
// Author: Ash Vardanian
// Date: March 14, 2026

package numkong

// #include "numkong/numkong.h"
import "C"

// HammingU8 counts the positions at which two uint8 vectors differ.
// Both slices must have the same length.
func HammingU8(a, b []uint8) (uint32, error) {
	if len(a) != len(b) {
		return 0, statusError(C.nk_unexpected_dimensions_k)
	}
	if len(a) == 0 {
		return 0, nil
	}
	var result C.nk_u32_t
	status := C.nk_hamming_u8_best(
		(*C.nk_u8_t)(&a[0]), (*C.nk_u8_t)(&b[0]), C.nk_size_t(len(a)), &result, C.nk_cap_cpus_k, nil)
	return uint32(result), statusError(status)
}

// HammingU1 computes the Hamming distance between two binary vectors of depth dimensions, a
// multiple of 8, and both slices hold at least [DimensionsToValues]("u1", depth) bytes.
func HammingU1(a, b []byte, depth int) (uint32, error) {
	if err := checkRows(C.nk_u1_k, 1, depth, 0, min(len(a), len(b)), 0); err != nil {
		return 0, err
	}
	if depth == 0 {
		return 0, nil
	}
	var result C.nk_u32_t
	status := C.nk_hamming_u1_best(
		(*C.nk_u1x8_t)(&a[0]), (*C.nk_u1x8_t)(&b[0]), C.nk_size_t(depth), &result, C.nk_cap_cpus_k, nil)
	return uint32(result), statusError(status)
}

// JaccardU1 computes the Jaccard distance between two binary vectors of depth dimensions, a
// multiple of 8, and both slices hold at least [DimensionsToValues]("u1", depth) bytes.
func JaccardU1(a, b []byte, depth int) (float32, error) {
	if err := checkRows(C.nk_u1_k, 1, depth, 0, min(len(a), len(b)), 0); err != nil {
		return 0, err
	}
	if depth == 0 {
		return 0, nil
	}
	var result C.nk_f32_t
	status := C.nk_jaccard_u1_best(
		(*C.nk_u1x8_t)(&a[0]), (*C.nk_u1x8_t)(&b[0]), C.nk_size_t(depth), &result, C.nk_cap_cpus_k, nil)
	return float32(result), statusError(status)
}

// JaccardU16 computes the Jaccard distance between two uint16 set-hash vectors.
// Both slices must have the same length.
func JaccardU16(a, b []uint16) (float32, error) {
	if len(a) != len(b) {
		return 0, statusError(C.nk_unexpected_dimensions_k)
	}
	if len(a) == 0 {
		return 0, nil
	}
	var result C.nk_f32_t
	status := C.nk_jaccard_u16_best(
		(*C.nk_u16_t)(&a[0]), (*C.nk_u16_t)(&b[0]), C.nk_size_t(len(a)), &result, C.nk_cap_cpus_k, nil)
	return float32(result), statusError(status)
}

// JaccardU32 computes the Jaccard distance between two uint32 set-hash vectors.
// Both slices must have the same length.
func JaccardU32(a, b []uint32) (float32, error) {
	if len(a) != len(b) {
		return 0, statusError(C.nk_unexpected_dimensions_k)
	}
	if len(a) == 0 {
		return 0, nil
	}
	var result C.nk_f32_t
	status := C.nk_jaccard_u32_best(
		(*C.nk_u32_t)(&a[0]), (*C.nk_u32_t)(&b[0]), C.nk_size_t(len(a)), &result, C.nk_cap_cpus_k, nil)
	return float32(result), statusError(status)
}
