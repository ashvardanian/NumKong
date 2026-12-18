// Late-interaction MaxSim scores between packed query and document token matrices.
//
// File: golang/maxsim.go
// Author: Ash Vardanian
// Date: March 14, 2026

package numkong

// #include "numkong/numkong.h"
import "C"
import "unsafe"

// MaxSimPackedMatrix holds a set of vectors packed once for [MaxSimF32].
// Construct it with [NewMaxSimPackedMatrixF32].
type MaxSimPackedMatrix struct {
	data []byte
}

// MaxSimPackedShape is the logical shape of a [MaxSimPackedMatrix].
type MaxSimPackedShape struct {
	// Vectors counts the packed query or document vectors.
	Vectors int
	// Depth counts the dimensions per vector.
	Depth int
}

// Bytes returns the underlying packed storage, including its header. Treat the returned slice
// as read-only while using the matrix or any copy of it.
func (p MaxSimPackedMatrix) Bytes() []byte { return p.data }

// Shape reads the vector count and depth from the pack. Query and document counts may differ.
// Their depths must match for [MaxSimF32]. The zero value of MaxSimPackedMatrix holds no pack and
// returns an error.
func (p MaxSimPackedMatrix) Shape() (MaxSimPackedShape, error) {
	if len(p.data) == 0 {
		return MaxSimPackedShape{}, statusError(C.nk_pack_mismatch_k)
	}
	var vectors, depth C.nk_size_t
	blob := unsafe.Pointer(&p.data[0])
	status := C.nk_maxsim_packed_shape_f32_best(blob, &vectors, &depth, C.nk_cap_cpus_k, nil)
	return MaxSimPackedShape{Vectors: int(vectors), Depth: int(depth)}, statusError(status)
}

// NewMaxSimPackedMatrixF32 packs vectorsCount float32 vectors of depth dimensions for [MaxSimF32].
// The slice vectorsData holds at least vectorsCount * depth values.
func NewMaxSimPackedMatrixF32(vectorsData []float32, vectorsCount, depth int) (MaxSimPackedMatrix, error) {
	if vectorsCount <= 0 || depth <= 0 ||
		checkRows(C.nk_f32_k, vectorsCount, depth, 0, len(vectorsData), 0) != nil {
		return MaxSimPackedMatrix{}, statusError(C.nk_unexpected_dimensions_k)
	}
	var size C.nk_size_t
	if err := statusError(C.nk_maxsim_pack_size_f32_best(
		C.nk_size_t(vectorsCount), C.nk_size_t(depth), C.nk_cap_cpus_k, &size)); err != nil {
		return MaxSimPackedMatrix{}, err
	}
	data := make([]byte, size)
	if err := statusError(C.nk_maxsim_pack_f32_best(
		(*C.nk_f32_t)(&vectorsData[0]),
		C.nk_size_t(vectorsCount), C.nk_size_t(depth),
		C.nk_size_t(depth*4),
		unsafe.Pointer(&data[0]), C.nk_cap_cpus_k, nil)); err != nil {
		return MaxSimPackedMatrix{}, err
	}
	return MaxSimPackedMatrix{data: data}, nil
}

// MaxSimF32 sums, over the query vectors, the angular distance from each to its nearest document
// vector. Both matrices must have the same depth.
func MaxSimF32(query, document MaxSimPackedMatrix) (float64, error) {
	queryShape, err := query.Shape()
	if err != nil {
		return 0, err
	}
	documentShape, err := document.Shape()
	if err != nil {
		return 0, err
	}
	var result C.nk_f64_t
	status := C.nk_maxsim_packed_f32_best(
		unsafe.Pointer(&query.data[0]),
		unsafe.Pointer(&document.data[0]),
		C.nk_size_t(queryShape.Vectors), C.nk_size_t(documentShape.Vectors), C.nk_size_t(queryShape.Depth),
		&result, C.nk_cap_cpus_k, nil)
	return float64(result), statusError(status)
}
