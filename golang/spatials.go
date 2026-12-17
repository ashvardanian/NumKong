// Angular and Euclidean distances of many rows, against a packed matrix or within one set.
//
// File: golang/spatials.go
// Author: Ash Vardanian
// Date: March 14, 2026

package numkong

// #include "numkong/numkong.h"
import "C"
import "unsafe"

// region Packed Angulars / Euclideans

// AngularsPackedF64 writes the angular distances from a to every row of b into result. For columns
// and depth from [DotsPackedMatrix.Shape], a holds at least rows * depth values and result holds at
// least rows * columns values in row-major order. A short slice or a mismatched packed element type
// returns an error before any result is written.
func AngularsPackedF64(a []float64, b DotsPackedMatrix, result []float64, rows int) error {
	columns, depth, err := b.checkedShape(C.nk_f64_k, rows, len(a), len(result))
	if err != nil || rows == 0 {
		return err
	}
	return statusError(C.nk_angulars_packed_f64_best(
		(*C.nk_f64_t)(&a[0]),
		unsafe.Pointer(&b.data[0]),
		(*C.nk_f64_t)(&result[0]),
		C.nk_size_t(rows), C.nk_size_t(columns), C.nk_size_t(depth),
		C.nk_size_t(depth*8),
		C.nk_size_t(columns*8), nil, 0, C.nk_cap_cpus_k, nil))
}

// AngularsPackedF32 writes the angular distances from a to every row of b into result. For columns
// and depth from [DotsPackedMatrix.Shape], a holds at least rows * depth values and result holds at
// least rows * columns values in row-major order. A short slice or a mismatched packed element type
// returns an error before any result is written.
func AngularsPackedF32(a []float32, b DotsPackedMatrix, result []float64, rows int) error {
	columns, depth, err := b.checkedShape(C.nk_f32_k, rows, len(a), len(result))
	if err != nil || rows == 0 {
		return err
	}
	return statusError(C.nk_angulars_packed_f32_best(
		(*C.nk_f32_t)(&a[0]),
		unsafe.Pointer(&b.data[0]),
		(*C.nk_f64_t)(&result[0]),
		C.nk_size_t(rows), C.nk_size_t(columns), C.nk_size_t(depth),
		C.nk_size_t(depth*4),
		C.nk_size_t(columns*8), nil, 0, C.nk_cap_cpus_k, nil))
}

// AngularsPackedI8 writes the angular distances from a to every row of b into result. For columns
// and depth from [DotsPackedMatrix.Shape], a holds at least rows * depth values and result holds at
// least rows * columns values in row-major order. A short slice or a mismatched packed element type
// returns an error before any result is written.
func AngularsPackedI8(a []int8, b DotsPackedMatrix, result []float32, rows int) error {
	columns, depth, err := b.checkedShape(C.nk_i8_k, rows, len(a), len(result))
	if err != nil || rows == 0 {
		return err
	}
	return statusError(C.nk_angulars_packed_i8_best(
		(*C.nk_i8_t)(&a[0]),
		unsafe.Pointer(&b.data[0]),
		(*C.nk_f32_t)(&result[0]),
		C.nk_size_t(rows), C.nk_size_t(columns), C.nk_size_t(depth),
		C.nk_size_t(depth),
		C.nk_size_t(columns*4), nil, 0, C.nk_cap_cpus_k, nil))
}

// AngularsPackedU8 writes the angular distances from a to every row of b into result. For columns
// and depth from [DotsPackedMatrix.Shape], a holds at least rows * depth values and result holds at
// least rows * columns values in row-major order. A short slice or a mismatched packed element type
// returns an error before any result is written.
func AngularsPackedU8(a []uint8, b DotsPackedMatrix, result []float32, rows int) error {
	columns, depth, err := b.checkedShape(C.nk_u8_k, rows, len(a), len(result))
	if err != nil || rows == 0 {
		return err
	}
	return statusError(C.nk_angulars_packed_u8_best(
		(*C.nk_u8_t)(&a[0]),
		unsafe.Pointer(&b.data[0]),
		(*C.nk_f32_t)(&result[0]),
		C.nk_size_t(rows), C.nk_size_t(columns), C.nk_size_t(depth),
		C.nk_size_t(depth),
		C.nk_size_t(columns*4), nil, 0, C.nk_cap_cpus_k, nil))
}

// EuclideansPackedF64 writes the Euclidean distances from a to every row of b into result. For
// columns and depth from [DotsPackedMatrix.Shape], a holds at least rows * depth values and result
// holds at least rows * columns values in row-major order. A short slice or a mismatched packed
// element type returns an error before any result is written.
func EuclideansPackedF64(a []float64, b DotsPackedMatrix, result []float64, rows int) error {
	columns, depth, err := b.checkedShape(C.nk_f64_k, rows, len(a), len(result))
	if err != nil || rows == 0 {
		return err
	}
	return statusError(C.nk_euclideans_packed_f64_best(
		(*C.nk_f64_t)(&a[0]),
		unsafe.Pointer(&b.data[0]),
		(*C.nk_f64_t)(&result[0]),
		C.nk_size_t(rows), C.nk_size_t(columns), C.nk_size_t(depth),
		C.nk_size_t(depth*8),
		C.nk_size_t(columns*8), nil, 0, C.nk_cap_cpus_k, nil))
}

// EuclideansPackedF32 writes the Euclidean distances from a to every row of b into result. For
// columns and depth from [DotsPackedMatrix.Shape], a holds at least rows * depth values and result
// holds at least rows * columns values in row-major order. A short slice or a mismatched packed
// element type returns an error before any result is written.
func EuclideansPackedF32(a []float32, b DotsPackedMatrix, result []float64, rows int) error {
	columns, depth, err := b.checkedShape(C.nk_f32_k, rows, len(a), len(result))
	if err != nil || rows == 0 {
		return err
	}
	return statusError(C.nk_euclideans_packed_f32_best(
		(*C.nk_f32_t)(&a[0]),
		unsafe.Pointer(&b.data[0]),
		(*C.nk_f64_t)(&result[0]),
		C.nk_size_t(rows), C.nk_size_t(columns), C.nk_size_t(depth),
		C.nk_size_t(depth*4),
		C.nk_size_t(columns*8), nil, 0, C.nk_cap_cpus_k, nil))
}

// EuclideansPackedI8 writes the Euclidean distances from a to every row of b into result. For
// columns and depth from [DotsPackedMatrix.Shape], a holds at least rows * depth values and result
// holds at least rows * columns values in row-major order. A short slice or a mismatched packed
// element type returns an error before any result is written.
func EuclideansPackedI8(a []int8, b DotsPackedMatrix, result []float32, rows int) error {
	columns, depth, err := b.checkedShape(C.nk_i8_k, rows, len(a), len(result))
	if err != nil || rows == 0 {
		return err
	}
	return statusError(C.nk_euclideans_packed_i8_best(
		(*C.nk_i8_t)(&a[0]),
		unsafe.Pointer(&b.data[0]),
		(*C.nk_f32_t)(&result[0]),
		C.nk_size_t(rows), C.nk_size_t(columns), C.nk_size_t(depth),
		C.nk_size_t(depth),
		C.nk_size_t(columns*4), nil, 0, C.nk_cap_cpus_k, nil))
}

// EuclideansPackedU8 writes the Euclidean distances from a to every row of b into result. For
// columns and depth from [DotsPackedMatrix.Shape], a holds at least rows * depth values and result
// holds at least rows * columns values in row-major order. A short slice or a mismatched packed
// element type returns an error before any result is written.
func EuclideansPackedU8(a []uint8, b DotsPackedMatrix, result []float32, rows int) error {
	columns, depth, err := b.checkedShape(C.nk_u8_k, rows, len(a), len(result))
	if err != nil || rows == 0 {
		return err
	}
	return statusError(C.nk_euclideans_packed_u8_best(
		(*C.nk_u8_t)(&a[0]),
		unsafe.Pointer(&b.data[0]),
		(*C.nk_f32_t)(&result[0]),
		C.nk_size_t(rows), C.nk_size_t(columns), C.nk_size_t(depth),
		C.nk_size_t(depth),
		C.nk_size_t(columns*4), nil, 0, C.nk_cap_cpus_k, nil))
}

// endregion

// region Symmetric Angulars / Euclideans

// AngularsSymmetricF64 computes the angular distance between every pair of nVectors row-major
// float64 vectors of depth dimensions, writing only entries with row <= column into result, which
// holds at least nVectors * nVectors entries.
func AngularsSymmetricF64(vectors []float64, nVectors, depth int, result []float64) error {
	if err := checkRows(C.nk_f64_k, nVectors, depth, nVectors, len(vectors), len(result)); err != nil || nVectors == 0 {
		return err
	}
	return angularsSymmetricF64(vectors, nVectors, depth, result, 0, nVectors)
}

func angularsSymmetricF64(vectors []float64, nVectors, depth int, result []float64, rowsBegin, rowsEnd int) error {
	return statusError(C.nk_angulars_symmetric_f64_best(
		(*C.nk_f64_t)(&vectors[0]),
		C.nk_size_t(nVectors), C.nk_size_t(depth),
		C.nk_size_t(depth*8),
		(*C.nk_f64_t)(&result[0]),
		C.nk_size_t(nVectors*8),
		C.nk_size_t(rowsBegin), C.nk_size_t(rowsEnd), nil, 0, C.nk_cap_cpus_k, nil))
}

// AngularsSymmetricF32 computes the angular distance between every pair of nVectors row-major
// float32 vectors of depth dimensions, writing only entries with row <= column into result, which
// holds at least nVectors * nVectors entries.
func AngularsSymmetricF32(vectors []float32, nVectors, depth int, result []float64) error {
	if err := checkRows(C.nk_f32_k, nVectors, depth, nVectors, len(vectors), len(result)); err != nil || nVectors == 0 {
		return err
	}
	return angularsSymmetricF32(vectors, nVectors, depth, result, 0, nVectors)
}

func angularsSymmetricF32(vectors []float32, nVectors, depth int, result []float64, rowsBegin, rowsEnd int) error {
	return statusError(C.nk_angulars_symmetric_f32_best(
		(*C.nk_f32_t)(&vectors[0]),
		C.nk_size_t(nVectors), C.nk_size_t(depth),
		C.nk_size_t(depth*4),
		(*C.nk_f64_t)(&result[0]),
		C.nk_size_t(nVectors*8),
		C.nk_size_t(rowsBegin), C.nk_size_t(rowsEnd), nil, 0, C.nk_cap_cpus_k, nil))
}

// AngularsSymmetricI8 computes the angular distance between every pair of nVectors row-major int8
// vectors of depth dimensions, writing only entries with row <= column into result, which holds at
// least nVectors * nVectors entries.
func AngularsSymmetricI8(vectors []int8, nVectors, depth int, result []float32) error {
	if err := checkRows(C.nk_i8_k, nVectors, depth, nVectors, len(vectors), len(result)); err != nil || nVectors == 0 {
		return err
	}
	return angularsSymmetricI8(vectors, nVectors, depth, result, 0, nVectors)
}

func angularsSymmetricI8(vectors []int8, nVectors, depth int, result []float32, rowsBegin, rowsEnd int) error {
	return statusError(C.nk_angulars_symmetric_i8_best(
		(*C.nk_i8_t)(&vectors[0]),
		C.nk_size_t(nVectors), C.nk_size_t(depth),
		C.nk_size_t(depth),
		(*C.nk_f32_t)(&result[0]),
		C.nk_size_t(nVectors*4),
		C.nk_size_t(rowsBegin), C.nk_size_t(rowsEnd), nil, 0, C.nk_cap_cpus_k, nil))
}

// AngularsSymmetricU8 computes the angular distance between every pair of nVectors row-major uint8
// vectors of depth dimensions, writing only entries with row <= column into result, which holds at
// least nVectors * nVectors entries.
func AngularsSymmetricU8(vectors []uint8, nVectors, depth int, result []float32) error {
	if err := checkRows(C.nk_u8_k, nVectors, depth, nVectors, len(vectors), len(result)); err != nil || nVectors == 0 {
		return err
	}
	return angularsSymmetricU8(vectors, nVectors, depth, result, 0, nVectors)
}

func angularsSymmetricU8(vectors []uint8, nVectors, depth int, result []float32, rowsBegin, rowsEnd int) error {
	return statusError(C.nk_angulars_symmetric_u8_best(
		(*C.nk_u8_t)(&vectors[0]),
		C.nk_size_t(nVectors), C.nk_size_t(depth),
		C.nk_size_t(depth),
		(*C.nk_f32_t)(&result[0]),
		C.nk_size_t(nVectors*4),
		C.nk_size_t(rowsBegin), C.nk_size_t(rowsEnd), nil, 0, C.nk_cap_cpus_k, nil))
}

// EuclideansSymmetricF64 computes the Euclidean distance between every pair of nVectors row-major
// float64 vectors of depth dimensions, writing only entries with row <= column into result, which
// holds at least nVectors * nVectors entries.
func EuclideansSymmetricF64(vectors []float64, nVectors, depth int, result []float64) error {
	if err := checkRows(C.nk_f64_k, nVectors, depth, nVectors, len(vectors), len(result)); err != nil || nVectors == 0 {
		return err
	}
	return euclideansSymmetricF64(vectors, nVectors, depth, result, 0, nVectors)
}

func euclideansSymmetricF64(vectors []float64, nVectors, depth int, result []float64, rowsBegin, rowsEnd int) error {
	return statusError(C.nk_euclideans_symmetric_f64_best(
		(*C.nk_f64_t)(&vectors[0]),
		C.nk_size_t(nVectors), C.nk_size_t(depth),
		C.nk_size_t(depth*8),
		(*C.nk_f64_t)(&result[0]),
		C.nk_size_t(nVectors*8),
		C.nk_size_t(rowsBegin), C.nk_size_t(rowsEnd), nil, 0, C.nk_cap_cpus_k, nil))
}

// EuclideansSymmetricF32 computes the Euclidean distance between every pair of nVectors row-major
// float32 vectors of depth dimensions, writing only entries with row <= column into result, which
// holds at least nVectors * nVectors entries.
func EuclideansSymmetricF32(vectors []float32, nVectors, depth int, result []float64) error {
	if err := checkRows(C.nk_f32_k, nVectors, depth, nVectors, len(vectors), len(result)); err != nil || nVectors == 0 {
		return err
	}
	return euclideansSymmetricF32(vectors, nVectors, depth, result, 0, nVectors)
}

func euclideansSymmetricF32(vectors []float32, nVectors, depth int, result []float64, rowsBegin, rowsEnd int) error {
	return statusError(C.nk_euclideans_symmetric_f32_best(
		(*C.nk_f32_t)(&vectors[0]),
		C.nk_size_t(nVectors), C.nk_size_t(depth),
		C.nk_size_t(depth*4),
		(*C.nk_f64_t)(&result[0]),
		C.nk_size_t(nVectors*8),
		C.nk_size_t(rowsBegin), C.nk_size_t(rowsEnd), nil, 0, C.nk_cap_cpus_k, nil))
}

// EuclideansSymmetricI8 computes the Euclidean distance between every pair of nVectors row-major
// int8 vectors of depth dimensions, writing only entries with row <= column into result, which
// holds at least nVectors * nVectors entries.
func EuclideansSymmetricI8(vectors []int8, nVectors, depth int, result []float32) error {
	if err := checkRows(C.nk_i8_k, nVectors, depth, nVectors, len(vectors), len(result)); err != nil || nVectors == 0 {
		return err
	}
	return euclideansSymmetricI8(vectors, nVectors, depth, result, 0, nVectors)
}

func euclideansSymmetricI8(vectors []int8, nVectors, depth int, result []float32, rowsBegin, rowsEnd int) error {
	return statusError(C.nk_euclideans_symmetric_i8_best(
		(*C.nk_i8_t)(&vectors[0]),
		C.nk_size_t(nVectors), C.nk_size_t(depth),
		C.nk_size_t(depth),
		(*C.nk_f32_t)(&result[0]),
		C.nk_size_t(nVectors*4),
		C.nk_size_t(rowsBegin), C.nk_size_t(rowsEnd), nil, 0, C.nk_cap_cpus_k, nil))
}

// EuclideansSymmetricU8 computes the Euclidean distance between every pair of nVectors row-major
// uint8 vectors of depth dimensions, writing only entries with row <= column into result, which
// holds at least nVectors * nVectors entries.
func EuclideansSymmetricU8(vectors []uint8, nVectors, depth int, result []float32) error {
	if err := checkRows(C.nk_u8_k, nVectors, depth, nVectors, len(vectors), len(result)); err != nil || nVectors == 0 {
		return err
	}
	return euclideansSymmetricU8(vectors, nVectors, depth, result, 0, nVectors)
}

func euclideansSymmetricU8(vectors []uint8, nVectors, depth int, result []float32, rowsBegin, rowsEnd int) error {
	return statusError(C.nk_euclideans_symmetric_u8_best(
		(*C.nk_u8_t)(&vectors[0]),
		C.nk_size_t(nVectors), C.nk_size_t(depth),
		C.nk_size_t(depth),
		(*C.nk_f32_t)(&result[0]),
		C.nk_size_t(nVectors*4),
		C.nk_size_t(rowsBegin), C.nk_size_t(rowsEnd), nil, 0, C.nk_cap_cpus_k, nil))
}

// endregion
