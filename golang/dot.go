// Dot products of float and integer slices, backed by the dispatched nk_dot family.
//
// File: golang/dot.go
// Author: Ash Vardanian
// Date: March 14, 2026

package numkong

// #include "numkong/numkong.h"
import "C"

// DotF64 computes the dot product of two float64 vectors.
// Both slices must have the same length.
func DotF64(a, b []float64) (float64, error) {
	if len(a) != len(b) {
		return 0, statusError(C.nk_unexpected_dimensions_k)
	}
	if len(a) == 0 {
		return 0, nil
	}
	var result C.nk_f64_t
	status := C.nk_dot_f64_best(
		(*C.nk_f64_t)(&a[0]), (*C.nk_f64_t)(&b[0]), C.nk_size_t(len(a)), &result, C.nk_cap_cpus_k, nil)
	return float64(result), statusError(status)
}

// DotF32 computes the dot product of two float32 vectors.
// Both slices must have the same length.
func DotF32(a, b []float32) (float64, error) {
	if len(a) != len(b) {
		return 0, statusError(C.nk_unexpected_dimensions_k)
	}
	if len(a) == 0 {
		return 0, nil
	}
	var result C.nk_f64_t
	status := C.nk_dot_f32_best(
		(*C.nk_f32_t)(&a[0]), (*C.nk_f32_t)(&b[0]), C.nk_size_t(len(a)), &result, C.nk_cap_cpus_k, nil)
	return float64(result), statusError(status)
}

// DotI8 computes the dot product of two int8 vectors.
// Both slices must have the same length.
func DotI8(a, b []int8) (int32, error) {
	if len(a) != len(b) {
		return 0, statusError(C.nk_unexpected_dimensions_k)
	}
	if len(a) == 0 {
		return 0, nil
	}
	var result C.nk_i32_t
	status := C.nk_dot_i8_best(
		(*C.nk_i8_t)(&a[0]), (*C.nk_i8_t)(&b[0]), C.nk_size_t(len(a)), &result, C.nk_cap_cpus_k, nil)
	return int32(result), statusError(status)
}

// DotU8 computes the dot product of two uint8 vectors.
// Both slices must have the same length.
func DotU8(a, b []uint8) (uint32, error) {
	if len(a) != len(b) {
		return 0, statusError(C.nk_unexpected_dimensions_k)
	}
	if len(a) == 0 {
		return 0, nil
	}
	var result C.nk_u32_t
	status := C.nk_dot_u8_best(
		(*C.nk_u8_t)(&a[0]), (*C.nk_u8_t)(&b[0]), C.nk_size_t(len(a)), &result, C.nk_cap_cpus_k, nil)
	return uint32(result), statusError(status)
}
