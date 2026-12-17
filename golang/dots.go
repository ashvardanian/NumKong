// Dot products of many rows against a matrix packed once, or within one set of rows.
//
// File: golang/dots.go
// Author: Ash Vardanian
// Date: March 14, 2026

package numkong

// #include "numkong/numkong.h"
import "C"
import "unsafe"

// region Packing

// DotsPackedMatrix holds a matrix packed once for the Dots, Angulars, Euclideans, Hammings and
// Jaccards Packed kernels. Construct it with the constructor of the element type, such as
// [NewDotsPackedMatrixF32]. Each packed row contributes one column to a result. Reuse the same
// matrix across calls with the same element type, even when the number of input rows changes.
type DotsPackedMatrix struct {
	data  []byte
	dtype C.nk_dtype_t
}

// DotsPackedShape is the logical shape of a [DotsPackedMatrix].
type DotsPackedShape struct {
	// Columns counts the packed vectors, one per result column.
	Columns int
	// Depth counts the dimensions per vector, bits for binary vectors.
	Depth int
}

// DType returns the element type the matrix was packed from: "f64", "f32", "i8", "u8" or "u1".
func (p DotsPackedMatrix) DType() string {
	if p.dtype == C.nk_dtype_unknown_k {
		return ""
	}
	return C.GoString(C.nk_dtype_name(p.dtype))
}

// Bytes returns the underlying packed storage, including its header. Treat the returned slice
// as read-only while using the matrix or any copy of it.
func (p DotsPackedMatrix) Bytes() []byte { return p.data }

// Shape reads the packed columns and depth from the pack. The zero value of DotsPackedMatrix holds
// no pack and returns an error.
func (p DotsPackedMatrix) Shape() (DotsPackedShape, error) {
	if len(p.data) == 0 {
		return DotsPackedShape{}, statusError(C.nk_pack_mismatch_k)
	}
	var columns, depth C.nk_size_t
	blob := unsafe.Pointer(&p.data[0])
	status := C.nk_status_t(C.nk_pack_mismatch_k)
	switch p.dtype {
	case C.nk_f64_k:
		status = C.nk_dots_packed_shape_f64_best(blob, &columns, &depth, C.nk_cap_cpus_k, nil)
	case C.nk_f32_k:
		status = C.nk_dots_packed_shape_f32_best(blob, &columns, &depth, C.nk_cap_cpus_k, nil)
	case C.nk_i8_k:
		status = C.nk_dots_packed_shape_i8_best(blob, &columns, &depth, C.nk_cap_cpus_k, nil)
	case C.nk_u8_k:
		status = C.nk_dots_packed_shape_u8_best(blob, &columns, &depth, C.nk_cap_cpus_k, nil)
	case C.nk_u1_k:
		status = C.nk_dots_packed_shape_u1_best(blob, &columns, &depth, C.nk_cap_cpus_k, nil)
	}
	return DotsPackedShape{Columns: int(columns), Depth: int(depth)}, statusError(status)
}

// checkedShape reads the shape of a pack of dtype and checks that input holds rows rows of its
// depth and output holds rows rows of its columns.
func (p DotsPackedMatrix) checkedShape(dtype C.nk_dtype_t, rows, input, output int) (columns, depth int, err error) {
	if p.dtype != dtype {
		return 0, 0, statusError(C.nk_pack_mismatch_k)
	}
	shape, err := p.Shape()
	if err != nil {
		return 0, 0, err
	}
	return shape.Columns, shape.Depth, checkRows(dtype, rows, shape.Depth, shape.Columns, input, output)
}

// checkRows refuses a negative count, a depth that splits a stored value of dtype, an input shorter
// than rows rows of depth dimensions and an output shorter than rows rows of columns values.
func checkRows(dtype C.nk_dtype_t, rows, depth, columns, input, output int) error {
	perValue := int(C.nk_dimensions_per_value(dtype))
	if rows < 0 || depth < 0 || columns < 0 || depth%perValue != 0 ||
		rows > 0 && (depth/perValue > input/rows || columns > output/rows) {
		return statusError(C.nk_unexpected_dimensions_k)
	}
	return nil
}

// NewDotsPackedMatrixF64 packs columns float64 vectors of depth dimensions for the Packed kernels.
// The slice b holds at least columns * depth values.
func NewDotsPackedMatrixF64(b []float64, columns, depth int) (DotsPackedMatrix, error) {
	if columns <= 0 || depth <= 0 || checkRows(C.nk_f64_k, columns, depth, 0, len(b), 0) != nil {
		return DotsPackedMatrix{}, statusError(C.nk_unexpected_dimensions_k)
	}
	var size C.nk_size_t
	if err := statusError(C.nk_dots_pack_size_f64_best(
		C.nk_size_t(columns), C.nk_size_t(depth), C.nk_cap_cpus_k, &size)); err != nil {
		return DotsPackedMatrix{}, err
	}
	data := make([]byte, size)
	if err := statusError(C.nk_dots_pack_f64_best(
		(*C.nk_f64_t)(&b[0]),
		C.nk_size_t(columns), C.nk_size_t(depth),
		C.nk_size_t(depth*8),
		unsafe.Pointer(&data[0]), C.nk_size_t(0), C.nk_size_t(columns), C.nk_cap_cpus_k, nil)); err != nil {
		return DotsPackedMatrix{}, err
	}
	return DotsPackedMatrix{data: data, dtype: C.nk_f64_k}, nil
}

// NewDotsPackedMatrixF32 packs columns float32 vectors of depth dimensions for the Packed kernels.
// The slice b holds at least columns * depth values.
func NewDotsPackedMatrixF32(b []float32, columns, depth int) (DotsPackedMatrix, error) {
	if columns <= 0 || depth <= 0 || checkRows(C.nk_f32_k, columns, depth, 0, len(b), 0) != nil {
		return DotsPackedMatrix{}, statusError(C.nk_unexpected_dimensions_k)
	}
	var size C.nk_size_t
	if err := statusError(C.nk_dots_pack_size_f32_best(
		C.nk_size_t(columns), C.nk_size_t(depth), C.nk_cap_cpus_k, &size)); err != nil {
		return DotsPackedMatrix{}, err
	}
	data := make([]byte, size)
	if err := statusError(C.nk_dots_pack_f32_best(
		(*C.nk_f32_t)(&b[0]),
		C.nk_size_t(columns), C.nk_size_t(depth),
		C.nk_size_t(depth*4),
		unsafe.Pointer(&data[0]), C.nk_size_t(0), C.nk_size_t(columns), C.nk_cap_cpus_k, nil)); err != nil {
		return DotsPackedMatrix{}, err
	}
	return DotsPackedMatrix{data: data, dtype: C.nk_f32_k}, nil
}

// NewDotsPackedMatrixI8 packs columns int8 vectors of depth dimensions for the Packed kernels. The
// slice b holds at least columns * depth values.
func NewDotsPackedMatrixI8(b []int8, columns, depth int) (DotsPackedMatrix, error) {
	if columns <= 0 || depth <= 0 || checkRows(C.nk_i8_k, columns, depth, 0, len(b), 0) != nil {
		return DotsPackedMatrix{}, statusError(C.nk_unexpected_dimensions_k)
	}
	var size C.nk_size_t
	if err := statusError(C.nk_dots_pack_size_i8_best(
		C.nk_size_t(columns), C.nk_size_t(depth), C.nk_cap_cpus_k, &size)); err != nil {
		return DotsPackedMatrix{}, err
	}
	data := make([]byte, size)
	if err := statusError(C.nk_dots_pack_i8_best(
		(*C.nk_i8_t)(&b[0]),
		C.nk_size_t(columns), C.nk_size_t(depth),
		C.nk_size_t(depth),
		unsafe.Pointer(&data[0]), C.nk_size_t(0), C.nk_size_t(columns), C.nk_cap_cpus_k, nil)); err != nil {
		return DotsPackedMatrix{}, err
	}
	return DotsPackedMatrix{data: data, dtype: C.nk_i8_k}, nil
}

// NewDotsPackedMatrixU8 packs columns uint8 vectors of depth dimensions for the Packed kernels. The
// slice b holds at least columns * depth values.
func NewDotsPackedMatrixU8(b []uint8, columns, depth int) (DotsPackedMatrix, error) {
	if columns <= 0 || depth <= 0 || checkRows(C.nk_u8_k, columns, depth, 0, len(b), 0) != nil {
		return DotsPackedMatrix{}, statusError(C.nk_unexpected_dimensions_k)
	}
	var size C.nk_size_t
	if err := statusError(C.nk_dots_pack_size_u8_best(
		C.nk_size_t(columns), C.nk_size_t(depth), C.nk_cap_cpus_k, &size)); err != nil {
		return DotsPackedMatrix{}, err
	}
	data := make([]byte, size)
	if err := statusError(C.nk_dots_pack_u8_best(
		(*C.nk_u8_t)(&b[0]),
		C.nk_size_t(columns), C.nk_size_t(depth),
		C.nk_size_t(depth),
		unsafe.Pointer(&data[0]), C.nk_size_t(0), C.nk_size_t(columns), C.nk_cap_cpus_k, nil)); err != nil {
		return DotsPackedMatrix{}, err
	}
	return DotsPackedMatrix{data: data, dtype: C.nk_u8_k}, nil
}

// NewDotsPackedMatrixU1 packs columns binary vectors of depth dimensions for the Packed kernels.
// The depth is a multiple of 8, and b holds at least columns * [DimensionsToValues]("u1", depth)
// bytes.
func NewDotsPackedMatrixU1(b []byte, columns, depth int) (DotsPackedMatrix, error) {
	if columns <= 0 || depth <= 0 || checkRows(C.nk_u1_k, columns, depth, 0, len(b), 0) != nil {
		return DotsPackedMatrix{}, statusError(C.nk_unexpected_dimensions_k)
	}
	var size C.nk_size_t
	if err := statusError(C.nk_dots_pack_size_u1_best(
		C.nk_size_t(columns), C.nk_size_t(depth), C.nk_cap_cpus_k, &size)); err != nil {
		return DotsPackedMatrix{}, err
	}
	data := make([]byte, size)
	if err := statusError(C.nk_dots_pack_u1_best(
		(*C.nk_u1x8_t)(&b[0]),
		C.nk_size_t(columns), C.nk_size_t(depth),
		C.nk_size_t(depth/8),
		unsafe.Pointer(&data[0]), C.nk_size_t(0), C.nk_size_t(columns), C.nk_cap_cpus_k, nil)); err != nil {
		return DotsPackedMatrix{}, err
	}
	return DotsPackedMatrix{data: data, dtype: C.nk_u1_k}, nil
}

// endregion

// region Packed Dots

// DotsPackedF64 writes the dot products of the first rows of a with every row of b into c. For
// columns and depth from [DotsPackedMatrix.Shape], a holds at least rows * depth values and c holds
// at least rows * columns values in row-major order. A short slice or a mismatched packed element
// type returns an error before any result is written.
func DotsPackedF64(a []float64, b DotsPackedMatrix, c []float64, rows int) error {
	columns, depth, err := b.checkedShape(C.nk_f64_k, rows, len(a), len(c))
	if err != nil || rows == 0 {
		return err
	}
	return statusError(C.nk_dots_packed_f64_best(
		(*C.nk_f64_t)(&a[0]),
		unsafe.Pointer(&b.data[0]),
		(*C.nk_f64_t)(&c[0]),
		C.nk_size_t(rows), C.nk_size_t(columns), C.nk_size_t(depth),
		C.nk_size_t(depth*8),
		C.nk_size_t(columns*8), nil, 0, C.nk_cap_cpus_k, nil))
}

// DotsPackedF32 writes the dot products of the first rows of a with every row of b into c. For
// columns and depth from [DotsPackedMatrix.Shape], a holds at least rows * depth values and c holds
// at least rows * columns values in row-major order. A short slice or a mismatched packed element
// type returns an error before any result is written.
func DotsPackedF32(a []float32, b DotsPackedMatrix, c []float64, rows int) error {
	columns, depth, err := b.checkedShape(C.nk_f32_k, rows, len(a), len(c))
	if err != nil || rows == 0 {
		return err
	}
	return statusError(C.nk_dots_packed_f32_best(
		(*C.nk_f32_t)(&a[0]),
		unsafe.Pointer(&b.data[0]),
		(*C.nk_f64_t)(&c[0]),
		C.nk_size_t(rows), C.nk_size_t(columns), C.nk_size_t(depth),
		C.nk_size_t(depth*4),
		C.nk_size_t(columns*8), nil, 0, C.nk_cap_cpus_k, nil))
}

// DotsPackedI8 writes the dot products of the first rows of a with every row of b into c. For
// columns and depth from [DotsPackedMatrix.Shape], a holds at least rows * depth values and c holds
// at least rows * columns values in row-major order. A short slice or a mismatched packed element
// type returns an error before any result is written.
func DotsPackedI8(a []int8, b DotsPackedMatrix, c []int32, rows int) error {
	columns, depth, err := b.checkedShape(C.nk_i8_k, rows, len(a), len(c))
	if err != nil || rows == 0 {
		return err
	}
	return statusError(C.nk_dots_packed_i8_best(
		(*C.nk_i8_t)(&a[0]),
		unsafe.Pointer(&b.data[0]),
		(*C.nk_i32_t)(&c[0]),
		C.nk_size_t(rows), C.nk_size_t(columns), C.nk_size_t(depth),
		C.nk_size_t(depth),
		C.nk_size_t(columns*4), nil, 0, C.nk_cap_cpus_k, nil))
}

// DotsPackedU8 writes the dot products of the first rows of a with every row of b into c. For
// columns and depth from [DotsPackedMatrix.Shape], a holds at least rows * depth values and c holds
// at least rows * columns values in row-major order. A short slice or a mismatched packed element
// type returns an error before any result is written.
func DotsPackedU8(a []uint8, b DotsPackedMatrix, c []uint32, rows int) error {
	columns, depth, err := b.checkedShape(C.nk_u8_k, rows, len(a), len(c))
	if err != nil || rows == 0 {
		return err
	}
	return statusError(C.nk_dots_packed_u8_best(
		(*C.nk_u8_t)(&a[0]),
		unsafe.Pointer(&b.data[0]),
		(*C.nk_u32_t)(&c[0]),
		C.nk_size_t(rows), C.nk_size_t(columns), C.nk_size_t(depth),
		C.nk_size_t(depth),
		C.nk_size_t(columns*4), nil, 0, C.nk_cap_cpus_k, nil))
}

// endregion

// region Symmetric Dots

// DotsSymmetricF64 computes the dot product between every pair of nVectors float64 vectors of depth
// dimensions. The vectors are stored row-major, and only entries with row <= column are written
// into result, which holds at least nVectors * nVectors entries.
func DotsSymmetricF64(vectors []float64, nVectors, depth int, result []float64) error {
	if err := checkRows(C.nk_f64_k, nVectors, depth, nVectors, len(vectors), len(result)); err != nil || nVectors == 0 {
		return err
	}
	return dotsSymmetricF64(vectors, nVectors, depth, result, 0, nVectors)
}

func dotsSymmetricF64(vectors []float64, nVectors, depth int, result []float64, rowsBegin, rowsEnd int) error {
	return statusError(C.nk_dots_symmetric_f64_best(
		(*C.nk_f64_t)(&vectors[0]),
		C.nk_size_t(nVectors), C.nk_size_t(depth),
		C.nk_size_t(depth*8),
		(*C.nk_f64_t)(&result[0]),
		C.nk_size_t(nVectors*8),
		C.nk_size_t(rowsBegin), C.nk_size_t(rowsEnd), nil, 0, C.nk_cap_cpus_k, nil))
}

// DotsSymmetricF32 computes the dot product between every pair of nVectors float32 vectors of depth
// dimensions. The vectors are stored row-major, and only entries with row <= column are written
// into result, which holds at least nVectors * nVectors entries.
func DotsSymmetricF32(vectors []float32, nVectors, depth int, result []float64) error {
	if err := checkRows(C.nk_f32_k, nVectors, depth, nVectors, len(vectors), len(result)); err != nil || nVectors == 0 {
		return err
	}
	return dotsSymmetricF32(vectors, nVectors, depth, result, 0, nVectors)
}

func dotsSymmetricF32(vectors []float32, nVectors, depth int, result []float64, rowsBegin, rowsEnd int) error {
	return statusError(C.nk_dots_symmetric_f32_best(
		(*C.nk_f32_t)(&vectors[0]),
		C.nk_size_t(nVectors), C.nk_size_t(depth),
		C.nk_size_t(depth*4),
		(*C.nk_f64_t)(&result[0]),
		C.nk_size_t(nVectors*8),
		C.nk_size_t(rowsBegin), C.nk_size_t(rowsEnd), nil, 0, C.nk_cap_cpus_k, nil))
}

// DotsSymmetricI8 computes the dot product between every pair of nVectors int8 vectors of depth
// dimensions. The vectors are stored row-major, and only entries with row <= column are written
// into result, which holds at least nVectors * nVectors entries.
func DotsSymmetricI8(vectors []int8, nVectors, depth int, result []int32) error {
	if err := checkRows(C.nk_i8_k, nVectors, depth, nVectors, len(vectors), len(result)); err != nil || nVectors == 0 {
		return err
	}
	return dotsSymmetricI8(vectors, nVectors, depth, result, 0, nVectors)
}

func dotsSymmetricI8(vectors []int8, nVectors, depth int, result []int32, rowsBegin, rowsEnd int) error {
	return statusError(C.nk_dots_symmetric_i8_best(
		(*C.nk_i8_t)(&vectors[0]),
		C.nk_size_t(nVectors), C.nk_size_t(depth),
		C.nk_size_t(depth),
		(*C.nk_i32_t)(&result[0]),
		C.nk_size_t(nVectors*4),
		C.nk_size_t(rowsBegin), C.nk_size_t(rowsEnd), nil, 0, C.nk_cap_cpus_k, nil))
}

// DotsSymmetricU8 computes the dot product between every pair of nVectors uint8 vectors of depth
// dimensions. The vectors are stored row-major, and only entries with row <= column are written
// into result, which holds at least nVectors * nVectors entries.
func DotsSymmetricU8(vectors []uint8, nVectors, depth int, result []uint32) error {
	if err := checkRows(C.nk_u8_k, nVectors, depth, nVectors, len(vectors), len(result)); err != nil || nVectors == 0 {
		return err
	}
	return dotsSymmetricU8(vectors, nVectors, depth, result, 0, nVectors)
}

func dotsSymmetricU8(vectors []uint8, nVectors, depth int, result []uint32, rowsBegin, rowsEnd int) error {
	return statusError(C.nk_dots_symmetric_u8_best(
		(*C.nk_u8_t)(&vectors[0]),
		C.nk_size_t(nVectors), C.nk_size_t(depth),
		C.nk_size_t(depth),
		(*C.nk_u32_t)(&result[0]),
		C.nk_size_t(nVectors*4),
		C.nk_size_t(rowsBegin), C.nk_size_t(rowsEnd), nil, 0, C.nk_cap_cpus_k, nil))
}

// endregion
