// Hamming and Jaccard distances of many bit vectors, against a packed matrix or within one set.
//
// File: golang/sets.go
// Author: Ash Vardanian
// Date: March 14, 2026

package numkong

// #include "numkong/numkong.h"
import "C"
import "unsafe"

// HammingsPackedU1 writes the Hamming distances from a to every vector of bPacked into c. For
// columns and depth from [DotsPackedMatrix.Shape], a holds at least rows * (depth / 8) bytes.
// The row-major c holds at least rows * columns distances.
func HammingsPackedU1(a []U1x8, bPacked DotsPackedMatrix, c []U32, rows int) error {
	columns, depth, err := bPacked.checkedShape(C.nk_u1_k, rows, len(a), len(c))
	if err != nil || rows == 0 {
		return err
	}
	bytesPerVec := depth / int(C.nk_dimensions_per_value(C.nk_u1_k))
	return statusError(C.nk_hammings_packed_u1_best(
		(*C.nk_u1x8_t)(&a[0]),
		unsafe.Pointer(&bPacked.data[0]),
		(*C.nk_u32_t)(&c[0]),
		C.nk_size_t(rows), C.nk_size_t(columns), C.nk_size_t(depth),
		C.nk_size_t(bytesPerVec),
		C.nk_size_t(columns*4), nil, 0, C.nk_cap_cpus_k, nil))
}

// HammingsSymmetricU1 computes the Hamming distance between every pair of vectorCount binary
// vectors of depth dimensions. The depth is a multiple of 8, and only entries with row <= column
// are written into result, which holds at least vectorCount * vectorCount entries.
func HammingsSymmetricU1(vectors []U1x8, vectorCount, depth int, result []U32) error {
	if err := checkRows(C.nk_u1_k, vectorCount, depth, vectorCount, len(vectors), len(result)); err != nil || vectorCount == 0 {
		return err
	}
	return hammingsSymmetricU1(vectors, vectorCount, depth, result, 0, vectorCount)
}

func hammingsSymmetricU1(vectors []U1x8, vectorCount, depth int, result []U32, rowsBegin, rowsEnd int) error {
	bytesPerVec := DimensionsToValues("u1", depth)
	return statusError(C.nk_hammings_symmetric_u1_best(
		(*C.nk_u1x8_t)(&vectors[0]),
		C.nk_size_t(vectorCount), C.nk_size_t(depth),
		C.nk_size_t(bytesPerVec),
		(*C.nk_u32_t)(&result[0]),
		C.nk_size_t(vectorCount*4),
		C.nk_size_t(rowsBegin), C.nk_size_t(rowsEnd), nil, 0, C.nk_cap_cpus_k, nil))
}

// JaccardsPackedU1 writes the Jaccard distances from a to every vector of bPacked into c. For
// columns and depth from [DotsPackedMatrix.Shape], a holds at least rows * (depth / 8) bytes.
// The row-major c holds at least rows * columns distances.
func JaccardsPackedU1(a []U1x8, bPacked DotsPackedMatrix, c []F32, rows int) error {
	columns, depth, err := bPacked.checkedShape(C.nk_u1_k, rows, len(a), len(c))
	if err != nil || rows == 0 {
		return err
	}
	bytesPerVec := depth / int(C.nk_dimensions_per_value(C.nk_u1_k))
	return statusError(C.nk_jaccards_packed_u1_best(
		(*C.nk_u1x8_t)(&a[0]),
		unsafe.Pointer(&bPacked.data[0]),
		(*C.nk_f32_t)(&c[0]),
		C.nk_size_t(rows), C.nk_size_t(columns), C.nk_size_t(depth),
		C.nk_size_t(bytesPerVec),
		C.nk_size_t(columns*4), nil, 0, C.nk_cap_cpus_k, nil))
}

// JaccardsSymmetricU1 computes the Jaccard distance between every pair of vectorCount binary
// vectors of depth dimensions. The depth is a multiple of 8, and only entries with row <= column
// are written into result, which holds at least vectorCount * vectorCount entries.
func JaccardsSymmetricU1(vectors []U1x8, vectorCount, depth int, result []F32) error {
	if err := checkRows(C.nk_u1_k, vectorCount, depth, vectorCount, len(vectors), len(result)); err != nil || vectorCount == 0 {
		return err
	}
	return jaccardsSymmetricU1(vectors, vectorCount, depth, result, 0, vectorCount)
}

func jaccardsSymmetricU1(vectors []U1x8, vectorCount, depth int, result []F32, rowsBegin, rowsEnd int) error {
	bytesPerVec := DimensionsToValues("u1", depth)
	return statusError(C.nk_jaccards_symmetric_u1_best(
		(*C.nk_u1x8_t)(&vectors[0]),
		C.nk_size_t(vectorCount), C.nk_size_t(depth),
		C.nk_size_t(bytesPerVec),
		(*C.nk_f32_t)(&result[0]),
		C.nk_size_t(vectorCount*4),
		C.nk_size_t(rowsBegin), C.nk_size_t(rowsEnd), nil, 0, C.nk_cap_cpus_k, nil))
}
