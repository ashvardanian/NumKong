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
// [NewDotsPackedMatrixF32].
type DotsPackedMatrix struct {
	data    []byte
	columns int
	depth   int
	dtype   string // "f64", "f32", "bf16", "f16", "i8", "u8", "u1"
}

// Columns returns the number of packed vectors.
func (p DotsPackedMatrix) Columns() int { return p.columns }

// Depth returns the number of dimensions per packed vector.
func (p DotsPackedMatrix) Depth() int { return p.depth }

// DType returns the element type the matrix was packed from: "f64", "f32", "bf16", "f16", "i8",
// "u8" or "u1".
func (p DotsPackedMatrix) DType() string { return p.dtype }

// Bytes returns the packed buffer.
func (p DotsPackedMatrix) Bytes() []byte { return p.data }

// Shape reads the columns and depth back from the header of the packed buffer.
func (p DotsPackedMatrix) Shape() (columns, depth int) {
	if len(p.data) == 0 {
		return 0, 0
	}
	var w, d C.nk_size_t
	blob := unsafe.Pointer(&p.data[0])
	switch p.dtype {
	case "f64":
		check(C.nk_dots_packed_shape_f64_best(blob, &w, &d, C.nk_cap_cpus_k, nil))
	case "f32":
		check(C.nk_dots_packed_shape_f32_best(blob, &w, &d, C.nk_cap_cpus_k, nil))
	case "bf16":
		check(C.nk_dots_packed_shape_bf16_best(blob, &w, &d, C.nk_cap_cpus_k, nil))
	case "f16":
		check(C.nk_dots_packed_shape_f16_best(blob, &w, &d, C.nk_cap_cpus_k, nil))
	case "i8":
		check(C.nk_dots_packed_shape_i8_best(blob, &w, &d, C.nk_cap_cpus_k, nil))
	case "u8":
		check(C.nk_dots_packed_shape_u8_best(blob, &w, &d, C.nk_cap_cpus_k, nil))
	case "u1":
		check(C.nk_dots_packed_shape_u1_best(blob, &w, &d, C.nk_cap_cpus_k, nil))
	}
	return int(w), int(d)
}

// NewDotsPackedMatrixF64 packs columns float64 vectors of depth dimensions for the Packed kernels.
// The slice b holds at least columns * depth values.
func NewDotsPackedMatrixF64(b []float64, columns, depth int) DotsPackedMatrix {
	if len(b) < columns*depth {
		panic("input slice too short for the given columns and depth")
	}
	var size C.nk_size_t
	check(C.nk_dots_pack_size_f64_best(C.nk_size_t(columns), C.nk_size_t(depth), C.nk_cap_cpus_k, &size))
	data := make([]byte, size)
	check(C.nk_dots_pack_f64_best(
		(*C.nk_f64_t)(&b[0]),
		C.nk_size_t(columns), C.nk_size_t(depth),
		C.nk_size_t(depth*8),
		unsafe.Pointer(&data[0]), C.nk_size_t(0), C.nk_size_t(columns), C.nk_cap_cpus_k, nil))
	return DotsPackedMatrix{data: data, columns: columns, depth: depth, dtype: "f64"}
}

// NewDotsPackedMatrixF32 packs columns float32 vectors of depth dimensions for the Packed kernels.
// The slice b holds at least columns * depth values.
func NewDotsPackedMatrixF32(b []float32, columns, depth int) DotsPackedMatrix {
	if len(b) < columns*depth {
		panic("input slice too short for the given columns and depth")
	}
	var size C.nk_size_t
	check(C.nk_dots_pack_size_f32_best(C.nk_size_t(columns), C.nk_size_t(depth), C.nk_cap_cpus_k, &size))
	data := make([]byte, size)
	check(C.nk_dots_pack_f32_best(
		(*C.nk_f32_t)(&b[0]),
		C.nk_size_t(columns), C.nk_size_t(depth),
		C.nk_size_t(depth*4),
		unsafe.Pointer(&data[0]), C.nk_size_t(0), C.nk_size_t(columns), C.nk_cap_cpus_k, nil))
	return DotsPackedMatrix{data: data, columns: columns, depth: depth, dtype: "f32"}
}

// NewDotsPackedMatrixI8 packs columns int8 vectors of depth dimensions for the Packed kernels. The
// slice b holds at least columns * depth values.
func NewDotsPackedMatrixI8(b []int8, columns, depth int) DotsPackedMatrix {
	if len(b) < columns*depth {
		panic("input slice too short for the given columns and depth")
	}
	var size C.nk_size_t
	check(C.nk_dots_pack_size_i8_best(C.nk_size_t(columns), C.nk_size_t(depth), C.nk_cap_cpus_k, &size))
	data := make([]byte, size)
	check(C.nk_dots_pack_i8_best(
		(*C.nk_i8_t)(&b[0]),
		C.nk_size_t(columns), C.nk_size_t(depth),
		C.nk_size_t(depth),
		unsafe.Pointer(&data[0]), C.nk_size_t(0), C.nk_size_t(columns), C.nk_cap_cpus_k, nil))
	return DotsPackedMatrix{data: data, columns: columns, depth: depth, dtype: "i8"}
}

// NewDotsPackedMatrixU8 packs columns uint8 vectors of depth dimensions for the Packed kernels. The
// slice b holds at least columns * depth values.
func NewDotsPackedMatrixU8(b []uint8, columns, depth int) DotsPackedMatrix {
	if len(b) < columns*depth {
		panic("input slice too short for the given columns and depth")
	}
	var size C.nk_size_t
	check(C.nk_dots_pack_size_u8_best(C.nk_size_t(columns), C.nk_size_t(depth), C.nk_cap_cpus_k, &size))
	data := make([]byte, size)
	check(C.nk_dots_pack_u8_best(
		(*C.nk_u8_t)(&b[0]),
		C.nk_size_t(columns), C.nk_size_t(depth),
		C.nk_size_t(depth),
		unsafe.Pointer(&data[0]), C.nk_size_t(0), C.nk_size_t(columns), C.nk_cap_cpus_k, nil))
	return DotsPackedMatrix{data: data, columns: columns, depth: depth, dtype: "u8"}
}

// NewDotsPackedMatrixU1 packs columns binary vectors of depth dimensions for the Packed kernels.
// The depth is a multiple of 8, and b holds at least columns * [DimensionsToValues]("u1", depth)
// bytes.
func NewDotsPackedMatrixU1(b []byte, columns, depth int) DotsPackedMatrix {
	validateDimensions("u1", depth)
	bytesPerVec := DimensionsToValues("u1", depth)
	if len(b) < columns*bytesPerVec {
		panic("input slice too short for the given columns and depth")
	}
	var size C.nk_size_t
	check(C.nk_dots_pack_size_u1_best(C.nk_size_t(columns), C.nk_size_t(depth), C.nk_cap_cpus_k, &size))
	data := make([]byte, size)
	check(C.nk_dots_pack_u1_best(
		(*C.nk_u1x8_t)(&b[0]),
		C.nk_size_t(columns), C.nk_size_t(depth),
		C.nk_size_t(bytesPerVec),
		unsafe.Pointer(&data[0]), C.nk_size_t(0), C.nk_size_t(columns), C.nk_cap_cpus_k, nil))
	return DotsPackedMatrix{data: data, columns: columns, depth: depth, dtype: "u1"}
}

// NewDotsPackedMatrixTransposedF32 packs the transpose of b, which holds depth rows of columns
// float32 values, so a weight W of y = x × Wᵀ packs straight from W for the gradient of x.
func NewDotsPackedMatrixTransposedF32(b []float32, columns, depth int) DotsPackedMatrix {
	return newDotsPackedMatrixTransposed("f32", unsafe.Pointer(unsafe.SliceData(b)), len(b), columns, depth)
}

// NewDotsPackedMatrixTransposedBF16 is [NewDotsPackedMatrixTransposedF32] for bfloat16 values, the
// pack [DotsPackedGradientsBF16] takes.
func NewDotsPackedMatrixTransposedBF16(b []BFloat16, columns, depth int) DotsPackedMatrix {
	return newDotsPackedMatrixTransposed("bf16", unsafe.Pointer(unsafe.SliceData(b)), len(b), columns, depth)
}

// NewDotsPackedMatrixTransposedF16 is [NewDotsPackedMatrixTransposedF32] for float16 values, the
// pack [DotsPackedGradientsF16] takes.
func NewDotsPackedMatrixTransposedF16(b []Float16, columns, depth int) DotsPackedMatrix {
	return newDotsPackedMatrixTransposed("f16", unsafe.Pointer(unsafe.SliceData(b)), len(b), columns, depth)
}

func newDotsPackedMatrixTransposed(dtype string, b unsafe.Pointer, length, columns, depth int) DotsPackedMatrix {
	if length < columns*depth {
		panic("input slice too short for the given columns and depth")
	}
	var size C.nk_size_t
	n, k := C.nk_size_t(columns), C.nk_size_t(depth)
	stride := n * C.nk_size_t(C.nk_dtype_bits(nativeDType(dtype))/8)
	switch dtype {
	case "f32":
		check(C.nk_dots_pack_size_f32_best(n, k, C.nk_cap_cpus_k, &size))
	case "bf16":
		check(C.nk_dots_pack_size_bf16_best(n, k, C.nk_cap_cpus_k, &size))
	case "f16":
		check(C.nk_dots_pack_size_f16_best(n, k, C.nk_cap_cpus_k, &size))
	}
	data := make([]byte, size)
	packed := unsafe.Pointer(&data[0])
	switch dtype {
	case "f32":
		check(C.nk_dots_pack_transposed_f32_best((*C.nk_f32_t)(b), n, k, stride, packed, 0, n, C.nk_cap_cpus_k, nil))
	case "bf16":
		check(C.nk_dots_pack_transposed_bf16_best((*C.nk_bf16_t)(b), n, k, stride, packed, 0, n, C.nk_cap_cpus_k, nil))
	case "f16":
		check(C.nk_dots_pack_transposed_f16_best((*C.nk_f16_t)(b), n, k, stride, packed, 0, n, C.nk_cap_cpus_k, nil))
	}
	return DotsPackedMatrix{data: data, columns: columns, depth: depth, dtype: dtype}
}

// endregion

// region Packed Dots

// DotsPackedF64 computes the dot product of each of rows float64 rows of a with every packed row
// of b. Each row has [DotsPackedMatrix.Depth] dimensions, and c holds at least rows *
// [DotsPackedMatrix.Columns] entries.
func DotsPackedF64(a []float64, b DotsPackedMatrix, c []float64, rows int) {
	if b.DType() != "f64" {
		panic("DotsPackedMatrix dtype must be f64")
	}
	if len(a) < rows*b.depth {
		panic("input slice too short for the given rows and depth")
	}
	if len(c) < rows*b.columns {
		panic("output slice too short for the given rows and columns")
	}
	check(C.nk_dots_packed_f64_best(
		(*C.nk_f64_t)(&a[0]),
		unsafe.Pointer(&b.data[0]),
		(*C.nk_f64_t)(&c[0]),
		C.nk_size_t(rows), C.nk_size_t(b.columns), C.nk_size_t(b.depth),
		C.nk_size_t(b.depth*8),
		C.nk_size_t(b.columns*8), nil, 0, C.nk_cap_cpus_k, nil))
}

// DotsPackedF32 computes the dot product of each of rows float32 rows of a with every packed row
// of b. Each row has [DotsPackedMatrix.Depth] dimensions, and c holds at least rows *
// [DotsPackedMatrix.Columns] entries.
func DotsPackedF32(a []float32, b DotsPackedMatrix, c []float64, rows int) {
	if b.DType() != "f32" {
		panic("DotsPackedMatrix dtype must be f32")
	}
	if len(a) < rows*b.depth {
		panic("input slice too short for the given rows and depth")
	}
	if len(c) < rows*b.columns {
		panic("output slice too short for the given rows and columns")
	}
	check(C.nk_dots_packed_f32_best(
		(*C.nk_f32_t)(&a[0]),
		unsafe.Pointer(&b.data[0]),
		(*C.nk_f64_t)(&c[0]),
		C.nk_size_t(rows), C.nk_size_t(b.columns), C.nk_size_t(b.depth),
		C.nk_size_t(b.depth*4),
		C.nk_size_t(b.columns*8), nil, 0, C.nk_cap_cpus_k, nil))
}

// DotsPackedI8 computes the dot product of each of rows int8 rows of a with every packed row of
// b. Each row has [DotsPackedMatrix.Depth] dimensions, and c holds at least rows *
// [DotsPackedMatrix.Columns] entries.
func DotsPackedI8(a []int8, b DotsPackedMatrix, c []int32, rows int) {
	if b.DType() != "i8" {
		panic("DotsPackedMatrix dtype must be i8")
	}
	if len(a) < rows*b.depth {
		panic("input slice too short for the given rows and depth")
	}
	if len(c) < rows*b.columns {
		panic("output slice too short for the given rows and columns")
	}
	check(C.nk_dots_packed_i8_best(
		(*C.nk_i8_t)(&a[0]),
		unsafe.Pointer(&b.data[0]),
		(*C.nk_i32_t)(&c[0]),
		C.nk_size_t(rows), C.nk_size_t(b.columns), C.nk_size_t(b.depth),
		C.nk_size_t(b.depth),
		C.nk_size_t(b.columns*4), nil, 0, C.nk_cap_cpus_k, nil))
}

// DotsPackedU8 computes the dot product of each of rows uint8 rows of a with every packed row of
// b. Each row has [DotsPackedMatrix.Depth] dimensions, and c holds at least rows *
// [DotsPackedMatrix.Columns] entries.
func DotsPackedU8(a []uint8, b DotsPackedMatrix, c []uint32, rows int) {
	if b.DType() != "u8" {
		panic("DotsPackedMatrix dtype must be u8")
	}
	if len(a) < rows*b.depth {
		panic("input slice too short for the given rows and depth")
	}
	if len(c) < rows*b.columns {
		panic("output slice too short for the given rows and columns")
	}
	check(C.nk_dots_packed_u8_best(
		(*C.nk_u8_t)(&a[0]),
		unsafe.Pointer(&b.data[0]),
		(*C.nk_u32_t)(&c[0]),
		C.nk_size_t(rows), C.nk_size_t(b.columns), C.nk_size_t(b.depth),
		C.nk_size_t(b.depth),
		C.nk_size_t(b.columns*4), nil, 0, C.nk_cap_cpus_k, nil))
}

// region Packed Gradients

// DotsPackedGradientsBF16 computes both float32 gradients of c = a × bᵀ, for rows rows of a and a
// bTransposed that [NewDotsPackedMatrixTransposedBF16] packed from b. Its [DotsPackedMatrix.Depth]
// is the columns of c and its [DotsPackedMatrix.Columns] the depth of a. The gradient of a narrows
// cGradient into bfloat16 and multiplies it by bTransposed, as mixed-precision training does, and
// the gradient of b sums cGradient times a over the rows in float32, overwriting bGradient.
// cGradient holds rows * columns values, aGradient rows * depth and bGradient columns * depth.
func DotsPackedGradientsBF16(a []BFloat16, bTransposed DotsPackedMatrix, cGradient, aGradient, bGradient []float32,
	rows int) {
	dotsPackedGradients("bf16", unsafe.Pointer(unsafe.SliceData(a)), len(a), bTransposed, cGradient, aGradient,
		bGradient, rows)
}

// DotsPackedGradientsF16 is [DotsPackedGradientsBF16] for float16 values, with a bTransposed that
// [NewDotsPackedMatrixTransposedF16] packed.
func DotsPackedGradientsF16(a []Float16, bTransposed DotsPackedMatrix, cGradient, aGradient, bGradient []float32,
	rows int) {
	dotsPackedGradients("f16", unsafe.Pointer(unsafe.SliceData(a)), len(a), bTransposed, cGradient, aGradient,
		bGradient, rows)
}

func dotsPackedGradients(dtype string, a unsafe.Pointer, length int, bTransposed DotsPackedMatrix,
	cGradient, aGradient, bGradient []float32, rows int) {
	if bTransposed.DType() != dtype {
		panic("DotsPackedMatrix dtype must be " + dtype)
	}
	columns, depth := bTransposed.depth, bTransposed.columns
	if length < rows*depth || len(cGradient) < rows*columns {
		panic("input slice too short for the given rows, columns and depth")
	}
	if len(aGradient) < rows*depth || len(bGradient) < columns*depth {
		panic("output slice too short for the given rows, columns and depth")
	}
	narrowed := make([]uint16, rows*columns)
	cGradientData := unsafe.Pointer(unsafe.SliceData(cGradient))
	narrowedData := unsafe.Pointer(unsafe.SliceData(narrowed))
	aGradientData := (*C.nk_f32_t)(unsafe.SliceData(aGradient))
	bGradientData := (*C.nk_f32_t)(unsafe.SliceData(bGradient))
	packed := unsafe.Pointer(&bTransposed.data[0])
	m, n, k := C.nk_size_t(rows), C.nk_size_t(columns), C.nk_size_t(depth)
	check(C.nk_cast_best(cGradientData, C.nk_f32_k, narrowedData, nativeDType(dtype), m*n, C.nk_cap_cpus_k, nil))
	var workspace C.nk_workspace_t
	var scratch unsafe.Pointer
	switch dtype {
	case "bf16":
		check(C.nk_dots_packed_bf16_best((*C.nk_bf16_t)(narrowedData), packed, aGradientData, m, k, n, n*2, k*4,
			nil, 0, C.nk_cap_cpus_k, nil))
		check(C.nk_dots_packed_gradients_workspace_bf16_best(m, n, k, &workspace, C.nk_cap_cpus_k, nil))
		if workspace.fastest_bytes != 0 {
			scratch = alignedBytes(workspace.fastest_bytes)
		}
		check(C.nk_dots_packed_gradients_bf16_best((*C.nk_f32_t)(cGradientData), (*C.nk_bf16_t)(a), bGradientData,
			m, n, k, n*4, k*2, k*4, scratch, workspace.fastest_bytes, C.nk_cap_cpus_k, nil))
	case "f16":
		check(C.nk_dots_packed_f16_best((*C.nk_f16_t)(narrowedData), packed, aGradientData, m, k, n, n*2, k*4,
			nil, 0, C.nk_cap_cpus_k, nil))
		check(C.nk_dots_packed_gradients_workspace_f16_best(m, n, k, &workspace, C.nk_cap_cpus_k, nil))
		if workspace.fastest_bytes != 0 {
			scratch = alignedBytes(workspace.fastest_bytes)
		}
		check(C.nk_dots_packed_gradients_f16_best((*C.nk_f32_t)(cGradientData), (*C.nk_f16_t)(a), bGradientData,
			m, n, k, n*4, k*2, k*4, scratch, workspace.fastest_bytes, C.nk_cap_cpus_k, nil))
	}
}

// endregion

// region Symmetric Dots

// DotsSymmetricF64 computes the dot product between every pair of nVectors float64 vectors of depth
// dimensions. The vectors are stored row-major, and only entries with row <= column are written
// into result, which holds at least nVectors * nVectors entries.
func DotsSymmetricF64(vectors []float64, nVectors, depth int, result []float64) {
	if len(vectors) < nVectors*depth {
		panic("input slice too short for the given nVectors and depth")
	}
	if len(result) < nVectors*nVectors {
		panic("result slice too short for nVectors × nVectors")
	}
	dotsSymmetricF64(vectors, nVectors, depth, result, 0, nVectors)
}

func dotsSymmetricF64(vectors []float64, nVectors, depth int, result []float64, rowsBegin, rowsEnd int) {
	check(C.nk_dots_symmetric_f64_best(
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
func DotsSymmetricF32(vectors []float32, nVectors, depth int, result []float64) {
	if len(vectors) < nVectors*depth {
		panic("input slice too short for the given nVectors and depth")
	}
	if len(result) < nVectors*nVectors {
		panic("result slice too short for nVectors × nVectors")
	}
	dotsSymmetricF32(vectors, nVectors, depth, result, 0, nVectors)
}

func dotsSymmetricF32(vectors []float32, nVectors, depth int, result []float64, rowsBegin, rowsEnd int) {
	check(C.nk_dots_symmetric_f32_best(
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
func DotsSymmetricI8(vectors []int8, nVectors, depth int, result []int32) {
	if len(vectors) < nVectors*depth {
		panic("input slice too short for the given nVectors and depth")
	}
	if len(result) < nVectors*nVectors {
		panic("result slice too short for nVectors × nVectors")
	}
	dotsSymmetricI8(vectors, nVectors, depth, result, 0, nVectors)
}

func dotsSymmetricI8(vectors []int8, nVectors, depth int, result []int32, rowsBegin, rowsEnd int) {
	check(C.nk_dots_symmetric_i8_best(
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
func DotsSymmetricU8(vectors []uint8, nVectors, depth int, result []uint32) {
	if len(vectors) < nVectors*depth {
		panic("input slice too short for the given nVectors and depth")
	}
	if len(result) < nVectors*nVectors {
		panic("result slice too short for nVectors × nVectors")
	}
	dotsSymmetricU8(vectors, nVectors, depth, result, 0, nVectors)
}

func dotsSymmetricU8(vectors []uint8, nVectors, depth int, result []uint32, rowsBegin, rowsEnd int) {
	check(C.nk_dots_symmetric_u8_best(
		(*C.nk_u8_t)(&vectors[0]),
		C.nk_size_t(nVectors), C.nk_size_t(depth),
		C.nk_size_t(depth),
		(*C.nk_u32_t)(&result[0]),
		C.nk_size_t(nVectors*4),
		C.nk_size_t(rowsBegin), C.nk_size_t(rowsEnd), nil, 0, C.nk_cap_cpus_k, nil))
}

// endregion
