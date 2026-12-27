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
func NewHaversinesPackedMatrixF64(latitudes, longitudes []float64) (HaversinesPackedMatrix, error) {
	if len(latitudes) == 0 || len(latitudes) != len(longitudes) {
		return HaversinesPackedMatrix{}, statusError(C.nk_unexpected_dimensions_k)
	}
	var workspace C.nk_workspace_t
	if err := statusError(C.nk_haversines_pack_size_f64_best(
		C.nk_size_t(len(latitudes)), C.nk_cap_cpus_k, &workspace)); err != nil {
		return HaversinesPackedMatrix{}, err
	}
	data := alignedBytes(workspace.device.fastest_bytes)
	if err := statusError(C.nk_haversines_pack_f64_best(
		(*C.nk_f64_t)(&latitudes[0]), (*C.nk_f64_t)(&longitudes[0]), C.nk_size_t(len(latitudes)),
		unsafe.Pointer(&data[0]), C.nk_cap_cpus_k, nil)); err != nil {
		return HaversinesPackedMatrix{}, err
	}
	return HaversinesPackedMatrix{data: data}, nil
}

// NewVincentysPackedMatrixF64 packs the points at latitudes and longitudes, in radians, for
// [VincentysPackedF64]. Both slices hold one value per point.
func NewVincentysPackedMatrixF64(latitudes, longitudes []float64) (VincentysPackedMatrix, error) {
	if len(latitudes) == 0 || len(latitudes) != len(longitudes) {
		return VincentysPackedMatrix{}, statusError(C.nk_unexpected_dimensions_k)
	}
	var workspace C.nk_workspace_t
	if err := statusError(C.nk_vincentys_pack_size_f64_best(
		C.nk_size_t(len(latitudes)), C.nk_cap_cpus_k, &workspace)); err != nil {
		return VincentysPackedMatrix{}, err
	}
	data := alignedBytes(workspace.device.fastest_bytes)
	if err := statusError(C.nk_vincentys_pack_f64_best(
		(*C.nk_f64_t)(&latitudes[0]), (*C.nk_f64_t)(&longitudes[0]), C.nk_size_t(len(latitudes)),
		unsafe.Pointer(&data[0]), C.nk_cap_cpus_k, nil)); err != nil {
		return VincentysPackedMatrix{}, err
	}
	return VincentysPackedMatrix{data: data}, nil
}

// HaversinesPackedF64 writes the great-circle distance in meters from each point of a to each
// point of b into results, row-major with one row per point of a, holding at least a's points
// times b's points entries.
func HaversinesPackedF64(a, b HaversinesPackedMatrix, results []float64) error {
	aShape, err := a.Shape()
	if err != nil {
		return err
	}
	bShape, err := b.Shape()
	if err != nil {
		return err
	}
	if err := checkRows(C.nk_f64_k, aShape.Points, 0, bShape.Points, 0, len(results)); err != nil {
		return err
	}
	return statusError(C.nk_haversines_packed_f64_best(
		unsafe.Pointer(&a.data[0]), C.nk_size_t(aShape.Points),
		unsafe.Pointer(&b.data[0]), C.nk_size_t(bShape.Points),
		(*C.nk_f64_t)(&results[0]), C.nk_size_t(bShape.Points*8), C.nk_cap_cpus_k, nil))
}

// VincentysPackedF64 writes the ellipsoidal geodesic distance in meters from each point of a to
// each point of b into results, row-major with one row per point of a, holding at least a's
// points times b's points entries.
func VincentysPackedF64(a, b VincentysPackedMatrix, results []float64) error {
	aShape, err := a.Shape()
	if err != nil {
		return err
	}
	bShape, err := b.Shape()
	if err != nil {
		return err
	}
	if err := checkRows(C.nk_f64_k, aShape.Points, 0, bShape.Points, 0, len(results)); err != nil {
		return err
	}
	return statusError(C.nk_vincentys_packed_f64_best(
		unsafe.Pointer(&a.data[0]), C.nk_size_t(aShape.Points),
		unsafe.Pointer(&b.data[0]), C.nk_size_t(bShape.Points),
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
