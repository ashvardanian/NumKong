// Late-interaction MaxSim scores between packed query and document token matrices.
//
// File: golang/maxsim.go
// Author: Ash Vardanian
// Date: March 14, 2026

package numkong

// #include "numkong/numkong.h"
import "C"
import "unsafe"

// MaxSimPackedMatrix holds a set of vectors packed once for [MaxSimPackedF32].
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
// Their depths must match for [MaxSimPackedF32]. The zero value of MaxSimPackedMatrix holds no pack
// and returns an error.
func (p MaxSimPackedMatrix) Shape() (MaxSimPackedShape, error) {
	if len(p.data) == 0 {
		return MaxSimPackedShape{}, statusError(C.nk_unexpected_dimensions_k)
	}
	var vectors, depth C.nk_size_t
	blob := unsafe.Pointer(&p.data[0])
	status := C.nk_maxsim_packed_shape_f32_best(blob, &vectors, &depth, C.nk_cap_cpus_k, nil)
	return MaxSimPackedShape{Vectors: int(vectors), Depth: int(depth)}, statusError(status)
}

// NewMaxSimPackedMatrixF32 packs vectorCount F32 vectors of depth dimensions for [MaxSimPackedF32].
// The slice vectors holds at least vectorCount * depth values.
func NewMaxSimPackedMatrixF32(vectors []F32, vectorCount, depth int) (MaxSimPackedMatrix, error) {
	var packed MaxSimPackedMatrix
	err := packed.AssignF32(vectors, vectorCount, depth)
	return packed, err
}

// AssignF32 repacks p from vectorCount F32 vectors of depth dimensions, as
// [NewMaxSimPackedMatrixF32] packs, reusing its storage when that is large enough. Copies of p
// share that storage.
func (p *MaxSimPackedMatrix) AssignF32(vectors []F32, vectorCount, depth int) error {
	if vectorCount <= 0 || depth <= 0 ||
		checkRows(C.nk_f32_k, vectorCount, depth, 0, len(vectors), 0) != nil {
		return statusError(C.nk_unexpected_dimensions_k)
	}
	var workspace C.nk_workspace_t
	if err := statusError(C.nk_maxsim_pack_size_f32_best(
		C.nk_size_t(vectorCount), C.nk_size_t(depth), &workspace, C.nk_cap_cpus_k)); err != nil {
		return err
	}
	if size := int(workspace.device.fastest_bytes); cap(p.data) < size {
		p.data = make([]byte, size)
	} else {
		p.data = p.data[:size]
	}
	if err := statusError(C.nk_maxsim_pack_f32_best(
		(*C.nk_f32_t)(&vectors[0]),
		C.nk_size_t(vectorCount), C.nk_size_t(depth),
		C.nk_size_t(depth*4),
		unsafe.Pointer(&p.data[0]), C.nk_cap_cpus_k, nil)); err != nil {
		p.data = p.data[:0]
		return err
	}
	return nil
}

// MaxSimPackedF32 sums, over the query vectors, the angular distance from each to its nearest
// document vector. Both matrices must have the same depth.
func MaxSimPackedF32(queryPacked, documentPacked MaxSimPackedMatrix) (F64, error) {
	if len(queryPacked.data) == 0 || len(documentPacked.data) == 0 {
		return 0, statusError(C.nk_unexpected_dimensions_k)
	}
	var result C.nk_f64_t
	status := C.nk_maxsim_packed_f32_best(unsafe.Pointer(&queryPacked.data[0]), unsafe.Pointer(&documentPacked.data[0]), &result,
		C.nk_cap_cpus_k, nil)
	return F64(result), statusError(status)
}
