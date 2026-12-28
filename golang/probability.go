// Kullback-Leibler and Jensen-Shannon divergences of float64 and float32 distributions.
//
// File: golang/probability.go
// Author: Ash Vardanian
// Date: March 14, 2026

package numkong

// #include "numkong/numkong.h"
import "C"

// KullbackLeiblerF64 computes the Kullback-Leibler divergence between two float64 distributions.
// Both slices must have the same length.
func KullbackLeiblerF64(a, b []float64) (float64, error) {
	if len(a) != len(b) {
		return 0, statusError(C.nk_unexpected_dimensions_k)
	}
	if len(a) == 0 {
		return 0, nil
	}
	var result C.nk_f64_t
	status := C.nk_kullbackleibler_f64_best(
		(*C.nk_f64_t)(&a[0]), (*C.nk_f64_t)(&b[0]), C.nk_size_t(len(a)), &result, C.nk_cap_cpus_k, nil)
	return float64(result), statusError(status)
}

// KullbackLeiblerF32 computes the Kullback-Leibler divergence between two float32 distributions.
// Both slices must have the same length.
func KullbackLeiblerF32(a, b []float32) (float64, error) {
	if len(a) != len(b) {
		return 0, statusError(C.nk_unexpected_dimensions_k)
	}
	if len(a) == 0 {
		return 0, nil
	}
	var result C.nk_f64_t
	status := C.nk_kullbackleibler_f32_best(
		(*C.nk_f32_t)(&a[0]), (*C.nk_f32_t)(&b[0]), C.nk_size_t(len(a)), &result, C.nk_cap_cpus_k, nil)
	return float64(result), statusError(status)
}

// JensenShannonF64 computes the Jensen-Shannon distance between two float64 distributions.
// Both slices must have the same length.
func JensenShannonF64(a, b []float64) (float64, error) {
	if len(a) != len(b) {
		return 0, statusError(C.nk_unexpected_dimensions_k)
	}
	if len(a) == 0 {
		return 0, nil
	}
	var result C.nk_f64_t
	status := C.nk_jensenshannon_f64_best(
		(*C.nk_f64_t)(&a[0]), (*C.nk_f64_t)(&b[0]), C.nk_size_t(len(a)), &result, C.nk_cap_cpus_k, nil)
	return float64(result), statusError(status)
}

// JensenShannonF32 computes the Jensen-Shannon distance between two float32 distributions.
// Both slices must have the same length.
func JensenShannonF32(a, b []float32) (float64, error) {
	if len(a) != len(b) {
		return 0, statusError(C.nk_unexpected_dimensions_k)
	}
	if len(a) == 0 {
		return 0, nil
	}
	var result C.nk_f64_t
	status := C.nk_jensenshannon_f32_best(
		(*C.nk_f32_t)(&a[0]), (*C.nk_f32_t)(&b[0]), C.nk_size_t(len(a)), &result, C.nk_cap_cpus_k, nil)
	return float64(result), statusError(status)
}
