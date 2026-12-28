// Angular, Euclidean and squared Euclidean distances of float, integer and binary slices.
//
// File: golang/spatial.go
// Author: Ash Vardanian
// Date: March 14, 2026

package numkong

// #include "numkong/numkong.h"
import "C"

// region Angular Cosine Distance

// AngularF64 computes the angular distance between two float64 vectors.
// Both slices must have the same length.
func AngularF64(a, b []float64) (float64, error) {
	if len(a) != len(b) {
		return 0, statusError(C.nk_unexpected_dimensions_k)
	}
	if len(a) == 0 {
		return 0, nil
	}
	var result C.nk_f64_t
	status := C.nk_angular_f64_best(
		(*C.nk_f64_t)(&a[0]), (*C.nk_f64_t)(&b[0]), C.nk_size_t(len(a)), &result, C.nk_cap_cpus_k, nil)
	return float64(result), statusError(status)
}

// AngularF32 computes the angular distance between two float32 vectors.
// Both slices must have the same length.
func AngularF32(a, b []float32) (float64, error) {
	if len(a) != len(b) {
		return 0, statusError(C.nk_unexpected_dimensions_k)
	}
	if len(a) == 0 {
		return 0, nil
	}
	var result C.nk_f64_t
	status := C.nk_angular_f32_best(
		(*C.nk_f32_t)(&a[0]), (*C.nk_f32_t)(&b[0]), C.nk_size_t(len(a)), &result, C.nk_cap_cpus_k, nil)
	return float64(result), statusError(status)
}

// AngularF16 computes the angular distance between two float16 vectors.
// Both slices must have the same length.
func AngularF16(a, b []Float16) (float32, error) {
	if len(a) != len(b) {
		return 0, statusError(C.nk_unexpected_dimensions_k)
	}
	if len(a) == 0 {
		return 0, nil
	}
	var result C.nk_f32_t
	status := C.nk_angular_f16_best(
		(*C.nk_f16_t)(&a[0]), (*C.nk_f16_t)(&b[0]), C.nk_size_t(len(a)), &result, C.nk_cap_cpus_k, nil)
	return float32(result), statusError(status)
}

// AngularBF16 computes the angular distance between two bfloat16 vectors.
// Both slices must have the same length.
func AngularBF16(a, b []BFloat16) (float32, error) {
	if len(a) != len(b) {
		return 0, statusError(C.nk_unexpected_dimensions_k)
	}
	if len(a) == 0 {
		return 0, nil
	}
	var result C.nk_f32_t
	status := C.nk_angular_bf16_best(
		(*C.nk_bf16_t)(&a[0]), (*C.nk_bf16_t)(&b[0]), C.nk_size_t(len(a)), &result, C.nk_cap_cpus_k, nil)
	return float32(result), statusError(status)
}

// AngularI8 computes the angular distance between two int8 vectors.
// Both slices must have the same length.
func AngularI8(a, b []int8) (float32, error) {
	if len(a) != len(b) {
		return 0, statusError(C.nk_unexpected_dimensions_k)
	}
	if len(a) == 0 {
		return 0, nil
	}
	var result C.nk_f32_t
	status := C.nk_angular_i8_best(
		(*C.nk_i8_t)(&a[0]), (*C.nk_i8_t)(&b[0]), C.nk_size_t(len(a)), &result, C.nk_cap_cpus_k, nil)
	return float32(result), statusError(status)
}

// AngularU8 computes the angular distance between two uint8 vectors.
// Both slices must have the same length.
func AngularU8(a, b []uint8) (float32, error) {
	if len(a) != len(b) {
		return 0, statusError(C.nk_unexpected_dimensions_k)
	}
	if len(a) == 0 {
		return 0, nil
	}
	var result C.nk_f32_t
	status := C.nk_angular_u8_best(
		(*C.nk_u8_t)(&a[0]), (*C.nk_u8_t)(&b[0]), C.nk_size_t(len(a)), &result, C.nk_cap_cpus_k, nil)
	return float32(result), statusError(status)
}

// endregion

// region Euclidean L2 Distance

// EuclideanF64 computes the Euclidean distance between two float64 vectors.
// Both slices must have the same length.
func EuclideanF64(a, b []float64) (float64, error) {
	if len(a) != len(b) {
		return 0, statusError(C.nk_unexpected_dimensions_k)
	}
	if len(a) == 0 {
		return 0, nil
	}
	var result C.nk_f64_t
	status := C.nk_euclidean_f64_best(
		(*C.nk_f64_t)(&a[0]), (*C.nk_f64_t)(&b[0]), C.nk_size_t(len(a)), &result, C.nk_cap_cpus_k, nil)
	return float64(result), statusError(status)
}

// EuclideanF32 computes the Euclidean distance between two float32 vectors.
// Both slices must have the same length.
func EuclideanF32(a, b []float32) (float64, error) {
	if len(a) != len(b) {
		return 0, statusError(C.nk_unexpected_dimensions_k)
	}
	if len(a) == 0 {
		return 0, nil
	}
	var result C.nk_f64_t
	status := C.nk_euclidean_f32_best(
		(*C.nk_f32_t)(&a[0]), (*C.nk_f32_t)(&b[0]), C.nk_size_t(len(a)), &result, C.nk_cap_cpus_k, nil)
	return float64(result), statusError(status)
}

// EuclideanF16 computes the Euclidean distance between two float16 vectors.
// Both slices must have the same length.
func EuclideanF16(a, b []Float16) (float32, error) {
	if len(a) != len(b) {
		return 0, statusError(C.nk_unexpected_dimensions_k)
	}
	if len(a) == 0 {
		return 0, nil
	}
	var result C.nk_f32_t
	status := C.nk_euclidean_f16_best(
		(*C.nk_f16_t)(&a[0]), (*C.nk_f16_t)(&b[0]), C.nk_size_t(len(a)), &result, C.nk_cap_cpus_k, nil)
	return float32(result), statusError(status)
}

// EuclideanBF16 computes the Euclidean distance between two bfloat16 vectors.
// Both slices must have the same length.
func EuclideanBF16(a, b []BFloat16) (float32, error) {
	if len(a) != len(b) {
		return 0, statusError(C.nk_unexpected_dimensions_k)
	}
	if len(a) == 0 {
		return 0, nil
	}
	var result C.nk_f32_t
	status := C.nk_euclidean_bf16_best(
		(*C.nk_bf16_t)(&a[0]), (*C.nk_bf16_t)(&b[0]), C.nk_size_t(len(a)), &result, C.nk_cap_cpus_k, nil)
	return float32(result), statusError(status)
}

// EuclideanI8 computes the Euclidean distance between two int8 vectors.
// Both slices must have the same length.
func EuclideanI8(a, b []int8) (float32, error) {
	if len(a) != len(b) {
		return 0, statusError(C.nk_unexpected_dimensions_k)
	}
	if len(a) == 0 {
		return 0, nil
	}
	var result C.nk_f32_t
	status := C.nk_euclidean_i8_best(
		(*C.nk_i8_t)(&a[0]), (*C.nk_i8_t)(&b[0]), C.nk_size_t(len(a)), &result, C.nk_cap_cpus_k, nil)
	return float32(result), statusError(status)
}

// EuclideanU8 computes the Euclidean distance between two uint8 vectors.
// Both slices must have the same length.
func EuclideanU8(a, b []uint8) (float32, error) {
	if len(a) != len(b) {
		return 0, statusError(C.nk_unexpected_dimensions_k)
	}
	if len(a) == 0 {
		return 0, nil
	}
	var result C.nk_f32_t
	status := C.nk_euclidean_u8_best(
		(*C.nk_u8_t)(&a[0]), (*C.nk_u8_t)(&b[0]), C.nk_size_t(len(a)), &result, C.nk_cap_cpus_k, nil)
	return float32(result), statusError(status)
}

// endregion

// region Squared Euclidean L2sq Distance

// SqEuclideanF64 computes the squared Euclidean distance between two float64 vectors.
// Both slices must have the same length.
func SqEuclideanF64(a, b []float64) (float64, error) {
	if len(a) != len(b) {
		return 0, statusError(C.nk_unexpected_dimensions_k)
	}
	if len(a) == 0 {
		return 0, nil
	}
	var result C.nk_f64_t
	status := C.nk_sqeuclidean_f64_best(
		(*C.nk_f64_t)(&a[0]), (*C.nk_f64_t)(&b[0]), C.nk_size_t(len(a)), &result, C.nk_cap_cpus_k, nil)
	return float64(result), statusError(status)
}

// SqEuclideanF32 computes the squared Euclidean distance between two float32 vectors.
// Both slices must have the same length.
func SqEuclideanF32(a, b []float32) (float64, error) {
	if len(a) != len(b) {
		return 0, statusError(C.nk_unexpected_dimensions_k)
	}
	if len(a) == 0 {
		return 0, nil
	}
	var result C.nk_f64_t
	status := C.nk_sqeuclidean_f32_best(
		(*C.nk_f32_t)(&a[0]), (*C.nk_f32_t)(&b[0]), C.nk_size_t(len(a)), &result, C.nk_cap_cpus_k, nil)
	return float64(result), statusError(status)
}

// SqEuclideanF16 computes the squared Euclidean distance between two float16 vectors.
// Both slices must have the same length.
func SqEuclideanF16(a, b []Float16) (float32, error) {
	if len(a) != len(b) {
		return 0, statusError(C.nk_unexpected_dimensions_k)
	}
	if len(a) == 0 {
		return 0, nil
	}
	var result C.nk_f32_t
	status := C.nk_sqeuclidean_f16_best(
		(*C.nk_f16_t)(&a[0]), (*C.nk_f16_t)(&b[0]), C.nk_size_t(len(a)), &result, C.nk_cap_cpus_k, nil)
	return float32(result), statusError(status)
}

// SqEuclideanBF16 computes the squared Euclidean distance between two bfloat16 vectors.
// Both slices must have the same length.
func SqEuclideanBF16(a, b []BFloat16) (float32, error) {
	if len(a) != len(b) {
		return 0, statusError(C.nk_unexpected_dimensions_k)
	}
	if len(a) == 0 {
		return 0, nil
	}
	var result C.nk_f32_t
	status := C.nk_sqeuclidean_bf16_best(
		(*C.nk_bf16_t)(&a[0]), (*C.nk_bf16_t)(&b[0]), C.nk_size_t(len(a)), &result, C.nk_cap_cpus_k, nil)
	return float32(result), statusError(status)
}

// SqEuclideanI8 computes the squared Euclidean distance between two int8 vectors.
// Both slices must have the same length.
func SqEuclideanI8(a, b []int8) (uint32, error) {
	if len(a) != len(b) {
		return 0, statusError(C.nk_unexpected_dimensions_k)
	}
	if len(a) == 0 {
		return 0, nil
	}
	var result C.nk_u32_t
	status := C.nk_sqeuclidean_i8_best(
		(*C.nk_i8_t)(&a[0]), (*C.nk_i8_t)(&b[0]), C.nk_size_t(len(a)), &result, C.nk_cap_cpus_k, nil)
	return uint32(result), statusError(status)
}

// SqEuclideanU8 computes the squared Euclidean distance between two uint8 vectors.
// Both slices must have the same length.
func SqEuclideanU8(a, b []uint8) (uint32, error) {
	if len(a) != len(b) {
		return 0, statusError(C.nk_unexpected_dimensions_k)
	}
	if len(a) == 0 {
		return 0, nil
	}
	var result C.nk_u32_t
	status := C.nk_sqeuclidean_u8_best(
		(*C.nk_u8_t)(&a[0]), (*C.nk_u8_t)(&b[0]), C.nk_size_t(len(a)), &result, C.nk_cap_cpus_k, nil)
	return uint32(result), statusError(status)
}

// SqEuclideanU1 counts the differing bits of two binary vectors of depth dimensions, a multiple of
// 8, and both slices hold at least [DimensionsToValues]("u1", depth) bytes.
func SqEuclideanU1(a, b []byte, depth int) (uint32, error) {
	if err := checkRows(C.nk_u1_k, 1, depth, 0, min(len(a), len(b)), 0); err != nil {
		return 0, err
	}
	if depth == 0 {
		return 0, nil
	}
	var result C.nk_u32_t
	status := C.nk_sqeuclidean_u1_best(
		(*C.nk_u1x8_t)(&a[0]), (*C.nk_u1x8_t)(&b[0]), C.nk_size_t(depth), &result, C.nk_cap_cpus_k, nil)
	return uint32(result), statusError(status)
}

// endregion
