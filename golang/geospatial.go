// Haversine and Vincenty distances in meters between the points of two packs.
//
// File: golang/geospatial.go
// Author: Ash Vardanian
// Date: March 14, 2026

package numkong

// #include "numkong/numkong.h"
import "C"
import "unsafe"

// GeospatialPackedShape is the logical shape of a [HaversinesPackedMatrix] or a
// [VincentysPackedMatrix].
type GeospatialPackedShape struct {
	// Points counts the packed points.
	Points int
}

// HaversinesPackedMatrix holds points packed once as unit vectors on the mean sphere for
// [HaversinesPackedF64]. Construct it with [NewHaversinesPackedMatrixF64].
type HaversinesPackedMatrix struct {
	data []byte
}

// VincentysPackedMatrix holds points packed once on the WGS-84 ellipsoid for [VincentysPackedF64].
// Construct it with [NewVincentysPackedMatrixF64].
type VincentysPackedMatrix struct {
	data []byte
}

// Bytes returns the underlying packed storage, including its header. Treat the returned slice
// as read-only while using the matrix or any copy of it.
func (p HaversinesPackedMatrix) Bytes() []byte { return p.data }

// Bytes returns the underlying packed storage, including its header. Treat the returned slice
// as read-only while using the matrix or any copy of it.
func (p VincentysPackedMatrix) Bytes() []byte { return p.data }

// Shape reads the point count from the pack. The zero value of HaversinesPackedMatrix holds no
// pack and returns an error.
func (p HaversinesPackedMatrix) Shape() (GeospatialPackedShape, error) {
	if len(p.data) == 0 {
		return GeospatialPackedShape{}, statusError(C.nk_unexpected_dimensions_k)
	}
	var points C.nk_size_t
	blob := unsafe.Pointer(&p.data[0])
	status := C.nk_haversines_packed_shape_f64_best(blob, &points, C.nk_cap_cpus_k, nil)
	return GeospatialPackedShape{Points: int(points)}, statusError(status)
}

// Shape reads the point count from the pack. The zero value of VincentysPackedMatrix holds no
// pack and returns an error.
func (p VincentysPackedMatrix) Shape() (GeospatialPackedShape, error) {
	if len(p.data) == 0 {
		return GeospatialPackedShape{}, statusError(C.nk_unexpected_dimensions_k)
	}
	var points C.nk_size_t
	blob := unsafe.Pointer(&p.data[0])
	status := C.nk_vincentys_packed_shape_f64_best(blob, &points, C.nk_cap_cpus_k, nil)
	return GeospatialPackedShape{Points: int(points)}, statusError(status)
}

// NewHaversinesPackedMatrixF64 packs the points at latitudes and longitudes, in radians, for
// [HaversinesPackedF64]. Both slices hold one value per point.
func NewHaversinesPackedMatrixF64(latitudes, longitudes []F64) (HaversinesPackedMatrix, error) {
	var packed HaversinesPackedMatrix
	err := packed.AssignF64(latitudes, longitudes)
	return packed, err
}

// AssignF64 repacks p from the points at latitudes and longitudes, as
// [NewHaversinesPackedMatrixF64] packs, reusing its storage when that is large enough. Copies of p
// share that storage.
func (p *HaversinesPackedMatrix) AssignF64(latitudes, longitudes []F64) error {
	if len(latitudes) == 0 || len(latitudes) != len(longitudes) {
		return statusError(C.nk_unexpected_dimensions_k)
	}
	var workspace C.nk_workspace_t
	if err := statusError(C.nk_haversines_pack_size_f64_best(
		C.nk_size_t(len(latitudes)), &workspace, C.nk_cap_cpus_k)); err != nil {
		return err
	}
	if size := int(workspace.device.fastest_bytes); cap(p.data) < size {
		p.data = alignedBytes(workspace.device.fastest_bytes)
	} else {
		p.data = p.data[:size]
	}
	if err := statusError(C.nk_haversines_pack_f64_best(
		(*C.nk_f64_t)(&latitudes[0]), (*C.nk_f64_t)(&longitudes[0]), C.nk_size_t(len(latitudes)),
		unsafe.Pointer(&p.data[0]), C.nk_cap_cpus_k, nil)); err != nil {
		p.data = p.data[:0]
		return err
	}
	return nil
}

// NewVincentysPackedMatrixF64 packs the points at latitudes and longitudes, in radians, for
// [VincentysPackedF64]. Both slices hold one value per point.
func NewVincentysPackedMatrixF64(latitudes, longitudes []F64) (VincentysPackedMatrix, error) {
	var packed VincentysPackedMatrix
	err := packed.AssignF64(latitudes, longitudes)
	return packed, err
}

// AssignF64 repacks p from the points at latitudes and longitudes, as
// [NewVincentysPackedMatrixF64] packs, reusing its storage when that is large enough. Copies of p
// share that storage.
func (p *VincentysPackedMatrix) AssignF64(latitudes, longitudes []F64) error {
	if len(latitudes) == 0 || len(latitudes) != len(longitudes) {
		return statusError(C.nk_unexpected_dimensions_k)
	}
	var workspace C.nk_workspace_t
	if err := statusError(C.nk_vincentys_pack_size_f64_best(
		C.nk_size_t(len(latitudes)), &workspace, C.nk_cap_cpus_k)); err != nil {
		return err
	}
	if size := int(workspace.device.fastest_bytes); cap(p.data) < size {
		p.data = alignedBytes(workspace.device.fastest_bytes)
	} else {
		p.data = p.data[:size]
	}
	if err := statusError(C.nk_vincentys_pack_f64_best(
		(*C.nk_f64_t)(&latitudes[0]), (*C.nk_f64_t)(&longitudes[0]), C.nk_size_t(len(latitudes)),
		unsafe.Pointer(&p.data[0]), C.nk_cap_cpus_k, nil)); err != nil {
		p.data = p.data[:0]
		return err
	}
	return nil
}

// HaversinesPackedF64 writes the great-circle distance in meters from each point of aPacked to
// each point of bPacked into results, row-major with one row per point of aPacked, holding at
// least aPacked's points times bPacked's points entries.
func HaversinesPackedF64(aPacked, bPacked HaversinesPackedMatrix, results []F64) error {
	aShape, err := aPacked.Shape()
	if err != nil {
		return err
	}
	bShape, err := bPacked.Shape()
	if err != nil {
		return err
	}
	if err := checkRows(C.nk_f64_k, aShape.Points, 0, bShape.Points, 0, len(results)); err != nil {
		return err
	}
	return statusError(C.nk_haversines_packed_f64_best(
		unsafe.Pointer(&aPacked.data[0]), C.nk_size_t(aShape.Points),
		unsafe.Pointer(&bPacked.data[0]), C.nk_size_t(bShape.Points),
		(*C.nk_f64_t)(&results[0]), C.nk_size_t(bShape.Points*8), C.nk_cap_cpus_k, nil))
}

// VincentysPackedF64 writes the ellipsoidal geodesic distance in meters from each point of
// aPacked to each point of bPacked into results, row-major with one row per point of aPacked,
// holding at least aPacked's points times bPacked's points entries.
func VincentysPackedF64(aPacked, bPacked VincentysPackedMatrix, results []F64) error {
	aShape, err := aPacked.Shape()
	if err != nil {
		return err
	}
	bShape, err := bPacked.Shape()
	if err != nil {
		return err
	}
	if err := checkRows(C.nk_f64_k, aShape.Points, 0, bShape.Points, 0, len(results)); err != nil {
		return err
	}
	return statusError(C.nk_vincentys_packed_f64_best(
		unsafe.Pointer(&aPacked.data[0]), C.nk_size_t(aShape.Points),
		unsafe.Pointer(&bPacked.data[0]), C.nk_size_t(bShape.Points),
		(*C.nk_f64_t)(&results[0]), C.nk_size_t(bShape.Points*8), C.nk_cap_cpus_k, nil))
}

// alignedBytes allocates size bytes starting on an nk_default_alignment_k boundary, as packs need.
func alignedBytes(size C.nk_size_t) []byte {
	alignment := int(C.nk_default_alignment_k)
	data := make([]byte, int(size)+alignment-1)
	misalignment := int(uintptr(unsafe.Pointer(&data[0])) % uintptr(alignment))
	offset := (alignment - misalignment) % alignment
	return data[offset : offset+int(size)]
}
