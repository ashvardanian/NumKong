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

// DType returns the element type the matrix was packed from: "f64", "f32", "bf16", "f16", "i8",
// "u8" or "u1".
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
		return DotsPackedShape{}, statusError(C.nk_unexpected_dimensions_k)
	}
	var columns, depth C.nk_size_t
	blob := unsafe.Pointer(&p.data[0])
	status := C.nk_status_t(C.nk_missing_kernel_k)
	switch p.dtype {
	case C.nk_f64_k:
		status = C.nk_dots_packed_shape_f64_best(blob, &columns, &depth, C.nk_cap_cpus_k, nil)
	case C.nk_f32_k:
		status = C.nk_dots_packed_shape_f32_best(blob, &columns, &depth, C.nk_cap_cpus_k, nil)
	case C.nk_bf16_k:
		status = C.nk_dots_packed_shape_bf16_best(blob, &columns, &depth, C.nk_cap_cpus_k, nil)
	case C.nk_f16_k:
		status = C.nk_dots_packed_shape_f16_best(blob, &columns, &depth, C.nk_cap_cpus_k, nil)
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
		return 0, 0, statusError(C.nk_unexpected_dimensions_k)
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

// NewDotsPackedMatrixF64 packs columns F64 vectors of depth dimensions for the Packed kernels.
// The slice b holds at least columns * depth values.
func NewDotsPackedMatrixF64(b []F64, columns, depth int) (DotsPackedMatrix, error) {
	return newDotsPackedMatrix(C.nk_f64_k, unsafe.Pointer(unsafe.SliceData(b)), len(b), columns, depth)
}

// NewDotsPackedMatrixF32 packs columns F32 vectors of depth dimensions for the Packed kernels.
// The slice b holds at least columns * depth values.
func NewDotsPackedMatrixF32(b []F32, columns, depth int) (DotsPackedMatrix, error) {
	return newDotsPackedMatrix(C.nk_f32_k, unsafe.Pointer(unsafe.SliceData(b)), len(b), columns, depth)
}

// NewDotsPackedMatrixI8 packs columns I8 vectors of depth dimensions for the Packed kernels. The
// slice b holds at least columns * depth values.
func NewDotsPackedMatrixI8(b []I8, columns, depth int) (DotsPackedMatrix, error) {
	return newDotsPackedMatrix(C.nk_i8_k, unsafe.Pointer(unsafe.SliceData(b)), len(b), columns, depth)
}

// NewDotsPackedMatrixU8 packs columns U8 vectors of depth dimensions for the Packed kernels. The
// slice b holds at least columns * depth values.
func NewDotsPackedMatrixU8(b []U8, columns, depth int) (DotsPackedMatrix, error) {
	return newDotsPackedMatrix(C.nk_u8_k, unsafe.Pointer(unsafe.SliceData(b)), len(b), columns, depth)
}

// NewDotsPackedMatrixU1 packs columns binary vectors of depth dimensions for the Packed kernels.
// The depth is a multiple of 8, and b holds at least columns * [DimensionsToValues]("u1", depth)
// bytes.
func NewDotsPackedMatrixU1(b []U1x8, columns, depth int) (DotsPackedMatrix, error) {
	return newDotsPackedMatrix(C.nk_u1_k, unsafe.Pointer(unsafe.SliceData(b)), len(b), columns, depth)
}

func newDotsPackedMatrix(dtype C.nk_dtype_t, b unsafe.Pointer, length, columns, depth int) (DotsPackedMatrix, error) {
	var packed DotsPackedMatrix
	err := packed.assign(dtype, b, length, columns, depth)
	return packed, err
}

// AssignF64 repacks p from columns F64 vectors of depth dimensions, as [NewDotsPackedMatrixF64]
// packs, reusing its storage when that is large enough. Copies of p share that storage.
func (p *DotsPackedMatrix) AssignF64(b []F64, columns, depth int) error {
	return p.assign(C.nk_f64_k, unsafe.Pointer(unsafe.SliceData(b)), len(b), columns, depth)
}

// AssignF32 is [DotsPackedMatrix.AssignF64] for F32 vectors.
func (p *DotsPackedMatrix) AssignF32(b []F32, columns, depth int) error {
	return p.assign(C.nk_f32_k, unsafe.Pointer(unsafe.SliceData(b)), len(b), columns, depth)
}

// AssignI8 is [DotsPackedMatrix.AssignF64] for I8 vectors.
func (p *DotsPackedMatrix) AssignI8(b []I8, columns, depth int) error {
	return p.assign(C.nk_i8_k, unsafe.Pointer(unsafe.SliceData(b)), len(b), columns, depth)
}

// AssignU8 is [DotsPackedMatrix.AssignF64] for U8 vectors.
func (p *DotsPackedMatrix) AssignU8(b []U8, columns, depth int) error {
	return p.assign(C.nk_u8_k, unsafe.Pointer(unsafe.SliceData(b)), len(b), columns, depth)
}

// AssignU1 is [DotsPackedMatrix.AssignF64] for binary vectors, as [NewDotsPackedMatrixU1]
// packs.
func (p *DotsPackedMatrix) AssignU1(b []U1x8, columns, depth int) error {
	return p.assign(C.nk_u1_k, unsafe.Pointer(unsafe.SliceData(b)), len(b), columns, depth)
}

func (p *DotsPackedMatrix) assign(dtype C.nk_dtype_t, b unsafe.Pointer, length, columns, depth int) error {
	if columns <= 0 || depth <= 0 || checkRows(dtype, columns, depth, 0, length, 0) != nil {
		return statusError(C.nk_unexpected_dimensions_k)
	}
	n, k := C.nk_size_t(columns), C.nk_size_t(depth)
	stride := k * C.nk_size_t(C.nk_dtype_bits(dtype)) / 8
	var workspace C.nk_workspace_t
	status := C.nk_status_t(C.nk_missing_kernel_k)
	switch dtype {
	case C.nk_f64_k:
		status = C.nk_dots_pack_size_f64_best(n, k, &workspace, C.nk_cap_cpus_k)
	case C.nk_f32_k:
		status = C.nk_dots_pack_size_f32_best(n, k, &workspace, C.nk_cap_cpus_k)
	case C.nk_i8_k:
		status = C.nk_dots_pack_size_i8_best(n, k, &workspace, C.nk_cap_cpus_k)
	case C.nk_u8_k:
		status = C.nk_dots_pack_size_u8_best(n, k, &workspace, C.nk_cap_cpus_k)
	case C.nk_u1_k:
		status = C.nk_dots_pack_size_u1_best(n, k, &workspace, C.nk_cap_cpus_k)
	}
	if err := statusError(status); err != nil {
		return err
	}
	if size := int(workspace.device.fastest_bytes); cap(p.data) < size {
		p.data = make([]byte, size)
	} else {
		p.data = p.data[:size]
	}
	p.dtype = dtype
	packed := unsafe.Pointer(&p.data[0])
	switch dtype {
	case C.nk_f64_k:
		status = C.nk_dots_pack_f64_best((*C.nk_f64_t)(b), n, k, stride, packed, 0, n, C.nk_cap_cpus_k, nil)
	case C.nk_f32_k:
		status = C.nk_dots_pack_f32_best((*C.nk_f32_t)(b), n, k, stride, packed, 0, n, C.nk_cap_cpus_k, nil)
	case C.nk_i8_k:
		status = C.nk_dots_pack_i8_best((*C.nk_i8_t)(b), n, k, stride, packed, 0, n, C.nk_cap_cpus_k, nil)
	case C.nk_u8_k:
		status = C.nk_dots_pack_u8_best((*C.nk_u8_t)(b), n, k, stride, packed, 0, n, C.nk_cap_cpus_k, nil)
	case C.nk_u1_k:
		status = C.nk_dots_pack_u1_best((*C.nk_u1x8_t)(b), n, k, stride, packed, 0, n, C.nk_cap_cpus_k, nil)
	}
	if err := statusError(status); err != nil {
		p.data = p.data[:0]
		return err
	}
	return nil
}

// NewDotsPackedMatrixTransposedF32 packs the transpose of b, which holds depth rows of columns
// F32 values, so a weight W of y = x × Wᵀ packs straight from W for the gradient of x.
func NewDotsPackedMatrixTransposedF32(b []F32, columns, depth int) (DotsPackedMatrix, error) {
	return newDotsPackedMatrixTransposed(C.nk_f32_k, unsafe.Pointer(unsafe.SliceData(b)), len(b), columns, depth)
}

// NewDotsPackedMatrixTransposedBF16 is [NewDotsPackedMatrixTransposedF32] for bfloat16 values, the
// pack [DotsPackedGradientsBF16] takes.
func NewDotsPackedMatrixTransposedBF16(b []BF16, columns, depth int) (DotsPackedMatrix, error) {
	return newDotsPackedMatrixTransposed(C.nk_bf16_k, unsafe.Pointer(unsafe.SliceData(b)), len(b), columns, depth)
}

// NewDotsPackedMatrixTransposedF16 is [NewDotsPackedMatrixTransposedF32] for float16 values, the
// pack [DotsPackedGradientsF16] takes.
func NewDotsPackedMatrixTransposedF16(b []F16, columns, depth int) (DotsPackedMatrix, error) {
	return newDotsPackedMatrixTransposed(C.nk_f16_k, unsafe.Pointer(unsafe.SliceData(b)), len(b), columns, depth)
}

func newDotsPackedMatrixTransposed(dtype C.nk_dtype_t, b unsafe.Pointer, length, columns, depth int) (DotsPackedMatrix, error) {
	var packed DotsPackedMatrix
	err := packed.assignTransposed(dtype, b, length, columns, depth)
	return packed, err
}

// AssignTransposedF32 repacks p from the transpose of b, as [NewDotsPackedMatrixTransposedF32]
// packs, reusing its storage when that is large enough. Copies of p share that storage.
func (p *DotsPackedMatrix) AssignTransposedF32(b []F32, columns, depth int) error {
	return p.assignTransposed(C.nk_f32_k, unsafe.Pointer(unsafe.SliceData(b)), len(b), columns, depth)
}

// AssignTransposedBF16 is [DotsPackedMatrix.AssignTransposedF32] for bfloat16 values.
func (p *DotsPackedMatrix) AssignTransposedBF16(b []BF16, columns, depth int) error {
	return p.assignTransposed(C.nk_bf16_k, unsafe.Pointer(unsafe.SliceData(b)), len(b), columns, depth)
}

// AssignTransposedF16 is [DotsPackedMatrix.AssignTransposedF32] for float16 values.
func (p *DotsPackedMatrix) AssignTransposedF16(b []F16, columns, depth int) error {
	return p.assignTransposed(C.nk_f16_k, unsafe.Pointer(unsafe.SliceData(b)), len(b), columns, depth)
}

func (p *DotsPackedMatrix) assignTransposed(dtype C.nk_dtype_t, b unsafe.Pointer, length, columns, depth int) error {
	if columns <= 0 || depth <= 0 || checkRows(dtype, depth, columns, 0, length, 0) != nil {
		return statusError(C.nk_unexpected_dimensions_k)
	}
	n, k := C.nk_size_t(columns), C.nk_size_t(depth)
	stride := n * C.nk_size_t(C.nk_dtype_bits(dtype)/8)
	var workspace C.nk_workspace_t
	status := C.nk_status_t(C.nk_missing_kernel_k)
	switch dtype {
	case C.nk_f32_k:
		status = C.nk_dots_pack_size_f32_best(n, k, &workspace, C.nk_cap_cpus_k)
	case C.nk_bf16_k:
		status = C.nk_dots_pack_size_bf16_best(n, k, &workspace, C.nk_cap_cpus_k)
	case C.nk_f16_k:
		status = C.nk_dots_pack_size_f16_best(n, k, &workspace, C.nk_cap_cpus_k)
	}
	if err := statusError(status); err != nil {
		return err
	}
	if size := int(workspace.device.fastest_bytes); cap(p.data) < size {
		p.data = make([]byte, size)
	} else {
		p.data = p.data[:size]
	}
	p.dtype = dtype
	packed := unsafe.Pointer(&p.data[0])
	switch dtype {
	case C.nk_f32_k:
		status = C.nk_dots_pack_transposed_f32_best((*C.nk_f32_t)(b), n, k, stride, packed, 0, n, C.nk_cap_cpus_k, nil)
	case C.nk_bf16_k:
		status = C.nk_dots_pack_transposed_bf16_best((*C.nk_bf16_t)(b), n, k, stride, packed, 0, n, C.nk_cap_cpus_k, nil)
	case C.nk_f16_k:
		status = C.nk_dots_pack_transposed_f16_best((*C.nk_f16_t)(b), n, k, stride, packed, 0, n, C.nk_cap_cpus_k, nil)
	}
	if err := statusError(status); err != nil {
		p.data = p.data[:0]
		return err
	}
	return nil
}

// endregion

// region Packed Dots

// DotsPackedF64 writes the dot products of the first rows of a with every row of bPacked into c.
// For columns and depth from [DotsPackedMatrix.Shape], a holds at least rows * depth values and c
// holds at least rows * columns values in row-major order. A short slice or a mismatched packed
// element type returns an error before any result is written.
func DotsPackedF64(a []F64, bPacked DotsPackedMatrix, c []F64, rows int) error {
	return dotsPacked(C.nk_f64_k, unsafe.Pointer(unsafe.SliceData(a)), len(a), bPacked, unsafe.Pointer(unsafe.SliceData(c)),
		len(c), rows)
}

// DotsPackedF32 is [DotsPackedF64] for F32 rows, with F64 results.
func DotsPackedF32(a []F32, bPacked DotsPackedMatrix, c []F64, rows int) error {
	return dotsPacked(C.nk_f32_k, unsafe.Pointer(unsafe.SliceData(a)), len(a), bPacked, unsafe.Pointer(unsafe.SliceData(c)),
		len(c), rows)
}

// DotsPackedI8 is [DotsPackedF64] for I8 rows, with I32 results.
func DotsPackedI8(a []I8, bPacked DotsPackedMatrix, c []I32, rows int) error {
	return dotsPacked(C.nk_i8_k, unsafe.Pointer(unsafe.SliceData(a)), len(a), bPacked, unsafe.Pointer(unsafe.SliceData(c)),
		len(c), rows)
}

// DotsPackedU8 is [DotsPackedF64] for U8 rows, with U32 results.
func DotsPackedU8(a []U8, bPacked DotsPackedMatrix, c []U32, rows int) error {
	return dotsPacked(C.nk_u8_k, unsafe.Pointer(unsafe.SliceData(a)), len(a), bPacked, unsafe.Pointer(unsafe.SliceData(c)),
		len(c), rows)
}

func dotsPacked(dtype C.nk_dtype_t, a unsafe.Pointer, aLength int, b DotsPackedMatrix, c unsafe.Pointer,
	cLength, rows int) error {
	columns, depth, err := b.checkedShape(dtype, rows, aLength, cLength)
	if err != nil || rows == 0 {
		return err
	}
	packed := unsafe.Pointer(&b.data[0])
	m, n, k := C.nk_size_t(rows), C.nk_size_t(columns), C.nk_size_t(depth)
	status := C.nk_status_t(C.nk_missing_kernel_k)
	switch dtype {
	case C.nk_f64_k:
		status = C.nk_dots_packed_f64_best((*C.nk_f64_t)(a), packed, (*C.nk_f64_t)(c), m, n, k, k*8, n*8, nil, 0,
			C.nk_cap_cpus_k, nil)
	case C.nk_f32_k:
		status = C.nk_dots_packed_f32_best((*C.nk_f32_t)(a), packed, (*C.nk_f64_t)(c), m, n, k, k*4, n*8, nil, 0,
			C.nk_cap_cpus_k, nil)
	case C.nk_i8_k:
		status = C.nk_dots_packed_i8_best((*C.nk_i8_t)(a), packed, (*C.nk_i32_t)(c), m, n, k, k, n*4, nil, 0,
			C.nk_cap_cpus_k, nil)
	case C.nk_u8_k:
		status = C.nk_dots_packed_u8_best((*C.nk_u8_t)(a), packed, (*C.nk_u32_t)(c), m, n, k, k, n*4, nil, 0,
			C.nk_cap_cpus_k, nil)
	}
	return statusError(status)
}

// region Packed Gradients

// DotsPackedGradientsBF16 computes both F32 gradients of c = a × bᵀ, for rows rows of a and a
// bTransposed that [NewDotsPackedMatrixTransposedBF16] packed from b. Its [DotsPackedShape] Depth
// is the columns of c and its Columns the depth of a. The gradient of a narrows cGradient into
// bfloat16 and multiplies it by bTransposed, as mixed-precision training does, and the gradient of
// b sums cGradient times a over the rows in F32, overwriting bGradient. cGradient, aGradient and
// bGradient hold rows * columns, rows * depth and columns * depth values; a short slice or a
// mismatched pack returns an error before any result is written.
func DotsPackedGradientsBF16(a []BF16, bTransposed DotsPackedMatrix, cGradient, aGradient, bGradient []F32,
	rows int) error {
	return dotsPackedGradients(C.nk_bf16_k, unsafe.Pointer(unsafe.SliceData(a)), len(a), bTransposed, cGradient,
		aGradient, bGradient, rows)
}

// DotsPackedGradientsF16 is [DotsPackedGradientsBF16] for float16 values, with a bTransposed that
// [NewDotsPackedMatrixTransposedF16] packed.
func DotsPackedGradientsF16(a []F16, bTransposed DotsPackedMatrix, cGradient, aGradient, bGradient []F32,
	rows int) error {
	return dotsPackedGradients(C.nk_f16_k, unsafe.Pointer(unsafe.SliceData(a)), len(a), bTransposed, cGradient,
		aGradient, bGradient, rows)
}

func dotsPackedGradients(dtype C.nk_dtype_t, a unsafe.Pointer, length int, bTransposed DotsPackedMatrix,
	cGradient, aGradient, bGradient []F32, rows int) error {
	// The transposed pack holds depth vectors of columns values
	depth, columns, err := bTransposed.checkedShape(dtype, rows, len(cGradient), len(aGradient))
	if err == nil {
		err = checkRows(dtype, rows, depth, 0, length, 0)
	}
	if err == nil {
		err = checkRows(C.nk_f32_k, columns, depth, 0, len(bGradient), 0)
	}
	if err != nil {
		return err
	}
	narrowed := make([]U16, rows*columns)
	narrowedValues := unsafe.Pointer(unsafe.SliceData(narrowed))
	cGradientValues := (*C.nk_f32_t)(unsafe.SliceData(cGradient))
	aGradientValues := (*C.nk_f32_t)(unsafe.SliceData(aGradient))
	bGradientValues := (*C.nk_f32_t)(unsafe.SliceData(bGradient))
	packed := unsafe.Pointer(&bTransposed.data[0])
	m, n, k := C.nk_size_t(rows), C.nk_size_t(columns), C.nk_size_t(depth)
	if err := statusError(C.nk_cast_best(unsafe.Pointer(cGradientValues), C.nk_f32_k, narrowedValues, dtype, m*n,
		C.nk_cap_cpus_k, nil)); err != nil {
		return err
	}
	var workspace C.nk_workspace_t
	var scratch unsafe.Pointer
	switch dtype {
	case C.nk_bf16_k:
		if err := statusError(C.nk_dots_packed_bf16_best((*C.nk_bf16_t)(narrowedValues), packed, aGradientValues, m,
			k, n, n*2, k*4, nil, 0, C.nk_cap_cpus_k, nil)); err != nil {
			return err
		}
		if err := statusError(C.nk_dots_packed_gradients_workspace_bf16_best(m, n, k, &workspace, C.nk_cap_cpus_k,
			nil)); err != nil {
			return err
		}
		if workspace.device.fastest_bytes != 0 {
			scratch = unsafe.Pointer(unsafe.SliceData(alignedBytes(workspace.device.fastest_bytes)))
		}
		return statusError(C.nk_dots_packed_gradients_bf16_best(cGradientValues, (*C.nk_bf16_t)(a), bGradientValues,
			m, n, k, n*4, k*2, k*4, scratch, workspace.device.fastest_bytes, C.nk_cap_cpus_k, nil))
	case C.nk_f16_k:
		if err := statusError(C.nk_dots_packed_f16_best((*C.nk_f16_t)(narrowedValues), packed, aGradientValues, m,
			k, n, n*2, k*4, nil, 0, C.nk_cap_cpus_k, nil)); err != nil {
			return err
		}
		if err := statusError(C.nk_dots_packed_gradients_workspace_f16_best(m, n, k, &workspace, C.nk_cap_cpus_k,
			nil)); err != nil {
			return err
		}
		if workspace.device.fastest_bytes != 0 {
			scratch = unsafe.Pointer(unsafe.SliceData(alignedBytes(workspace.device.fastest_bytes)))
		}
		return statusError(C.nk_dots_packed_gradients_f16_best(cGradientValues, (*C.nk_f16_t)(a), bGradientValues,
			m, n, k, n*4, k*2, k*4, scratch, workspace.device.fastest_bytes, C.nk_cap_cpus_k, nil))
	}
	return statusError(C.nk_missing_kernel_k)
}

// endregion

// region Symmetric Dots

// DotsSymmetricF64 computes the dot product between every pair of vectorCount F64 vectors of depth
// dimensions. The vectors are stored row-major, and only entries with row <= column are written
// into result, which holds at least vectorCount * vectorCount entries.
func DotsSymmetricF64(vectors []F64, vectorCount, depth int, result []F64) error {
	if err := checkRows(C.nk_f64_k, vectorCount, depth, vectorCount, len(vectors), len(result)); err != nil || vectorCount == 0 {
		return err
	}
	return dotsSymmetricF64(vectors, vectorCount, depth, result, 0, vectorCount)
}

func dotsSymmetricF64(vectors []F64, vectorCount, depth int, result []F64, rowsBegin, rowsEnd int) error {
	return statusError(C.nk_dots_symmetric_f64_best(
		(*C.nk_f64_t)(&vectors[0]),
		C.nk_size_t(vectorCount), C.nk_size_t(depth),
		C.nk_size_t(depth*8),
		(*C.nk_f64_t)(&result[0]),
		C.nk_size_t(vectorCount*8),
		C.nk_size_t(rowsBegin), C.nk_size_t(rowsEnd), nil, 0, C.nk_cap_cpus_k, nil))
}

// DotsSymmetricF32 computes the dot product between every pair of vectorCount F32 vectors of depth
// dimensions. The vectors are stored row-major, and only entries with row <= column are written
// into result, which holds at least vectorCount * vectorCount entries.
func DotsSymmetricF32(vectors []F32, vectorCount, depth int, result []F64) error {
	if err := checkRows(C.nk_f32_k, vectorCount, depth, vectorCount, len(vectors), len(result)); err != nil || vectorCount == 0 {
		return err
	}
	return dotsSymmetricF32(vectors, vectorCount, depth, result, 0, vectorCount)
}

func dotsSymmetricF32(vectors []F32, vectorCount, depth int, result []F64, rowsBegin, rowsEnd int) error {
	return statusError(C.nk_dots_symmetric_f32_best(
		(*C.nk_f32_t)(&vectors[0]),
		C.nk_size_t(vectorCount), C.nk_size_t(depth),
		C.nk_size_t(depth*4),
		(*C.nk_f64_t)(&result[0]),
		C.nk_size_t(vectorCount*8),
		C.nk_size_t(rowsBegin), C.nk_size_t(rowsEnd), nil, 0, C.nk_cap_cpus_k, nil))
}

// DotsSymmetricI8 computes the dot product between every pair of vectorCount I8 vectors of depth
// dimensions. The vectors are stored row-major, and only entries with row <= column are written
// into result, which holds at least vectorCount * vectorCount entries.
func DotsSymmetricI8(vectors []I8, vectorCount, depth int, result []I32) error {
	if err := checkRows(C.nk_i8_k, vectorCount, depth, vectorCount, len(vectors), len(result)); err != nil || vectorCount == 0 {
		return err
	}
	return dotsSymmetricI8(vectors, vectorCount, depth, result, 0, vectorCount)
}

func dotsSymmetricI8(vectors []I8, vectorCount, depth int, result []I32, rowsBegin, rowsEnd int) error {
	return statusError(C.nk_dots_symmetric_i8_best(
		(*C.nk_i8_t)(&vectors[0]),
		C.nk_size_t(vectorCount), C.nk_size_t(depth),
		C.nk_size_t(depth),
		(*C.nk_i32_t)(&result[0]),
		C.nk_size_t(vectorCount*4),
		C.nk_size_t(rowsBegin), C.nk_size_t(rowsEnd), nil, 0, C.nk_cap_cpus_k, nil))
}

// DotsSymmetricU8 computes the dot product between every pair of vectorCount U8 vectors of depth
// dimensions. The vectors are stored row-major, and only entries with row <= column are written
// into result, which holds at least vectorCount * vectorCount entries.
func DotsSymmetricU8(vectors []U8, vectorCount, depth int, result []U32) error {
	if err := checkRows(C.nk_u8_k, vectorCount, depth, vectorCount, len(vectors), len(result)); err != nil || vectorCount == 0 {
		return err
	}
	return dotsSymmetricU8(vectors, vectorCount, depth, result, 0, vectorCount)
}

func dotsSymmetricU8(vectors []U8, vectorCount, depth int, result []U32, rowsBegin, rowsEnd int) error {
	return statusError(C.nk_dots_symmetric_u8_best(
		(*C.nk_u8_t)(&vectors[0]),
		C.nk_size_t(vectorCount), C.nk_size_t(depth),
		C.nk_size_t(depth),
		(*C.nk_u32_t)(&result[0]),
		C.nk_size_t(vectorCount*4),
		C.nk_size_t(rowsBegin), C.nk_size_t(rowsEnd), nil, 0, C.nk_cap_cpus_k, nil))
}

// endregion
