// Packed and symmetric dot products against pairwise ones, and the sizes packing and calls reject.
//
// File: golang/dots_test.go
// Author: Ash Vardanian
// Date: September 25, 2026

package numkong_test

import (
	"bytes"
	"math"
	"testing"

	numkong "github.com/ashvardanian/NumKong/golang"
)

func TestPackedConstructorValidation(t *testing.T) {
	_, f64Short := numkong.NewDotsPackedMatrixF64([]numkong.F64{1, 2, 3}, 2, 3)
	_, f32Short := numkong.NewDotsPackedMatrixF32([]numkong.F32{1, 2}, 2, 2)
	_, i8Short := numkong.NewDotsPackedMatrixI8([]numkong.I8{1}, 2, 2)
	_, u8Short := numkong.NewDotsPackedMatrixU8([]numkong.U8{1}, 2, 2)
	_, u1Short := numkong.NewDotsPackedMatrixU1([]numkong.U1x8{0xFF}, 2, 16)
	_, u1PartialByte := numkong.NewDotsPackedMatrixU1([]numkong.U1x8{0xFF, 0xFF}, 2, 7)
	_, f32NoColumns := numkong.NewDotsPackedMatrixF32(nil, 0, 4)
	for name, err := range map[string]error{
		"F64 too short": f64Short, "F32 too short": f32Short, "I8 too short": i8Short,
		"U8 too short": u8Short, "U1 too short": u1Short, "U1 partial byte": u1PartialByte,
		"F32 no columns": f32NoColumns,
	} {
		if err == nil {
			t.Errorf("%s: expected an error", name)
		}
	}
}

func TestDotsPackedF64(t *testing.T) {
	// A: 2×3 matrix, B: 3×3 matrix → C: 2×3 result
	rows, columns, depth := 2, 3, 3
	a := []numkong.F64{1, 2, 3, 4, 5, 6}             // 2 rows of depth 3
	b := []numkong.F64{7, 8, 9, 10, 11, 12, 1, 0, 1} // 3 rows of depth 3

	bPacked, err := numkong.NewDotsPackedMatrixF64(b, columns, depth)
	if err != nil {
		t.Fatal(err)
	}
	if dtype := bPacked.DType(); dtype != "f64" {
		t.Errorf("DType: expected f64, got %q", dtype)
	}
	if shape, err := bPacked.Shape(); err != nil || shape != (numkong.DotsPackedShape{Columns: columns, Depth: depth}) {
		t.Errorf("Shape: expected %d × %d, got %+v, %v", columns, depth, shape, err)
	}

	c := make([]numkong.F64, rows*columns)
	if err := numkong.DotsPackedF64(a, bPacked, c, rows); err != nil {
		t.Fatal(err)
	}

	// Verify against scalar dot products
	for i := 0; i < rows; i++ {
		for j := 0; j < columns; j++ {
			aVec := a[i*depth : (i+1)*depth]
			bVec := b[j*depth : (j+1)*depth]
			expected, err := numkong.DotF64(aVec, bVec)
			if err != nil {
				t.Fatal(err)
			}
			got := c[i*columns+j]
			if math.Abs(got-expected) > 1e-6 {
				t.Errorf("DotsPackedF64[%d][%d]: expected %v, got %v", i, j, expected, got)
			}
		}
	}
}

func TestDotsPackedSizeMismatch(t *testing.T) {
	bPacked, err := numkong.NewDotsPackedMatrixF32(make([]numkong.F32, 6), 2, 3)
	if err != nil {
		t.Fatal(err)
	}
	if err := numkong.DotsPackedF32(nil, bPacked, nil, 0); err != nil {
		t.Errorf("zero rows: %v", err)
	}
	if err := numkong.DotsPackedF32(make([]numkong.F32, 4), bPacked, make([]numkong.F64, 3), 1); err != nil {
		t.Errorf("one row: %v", err)
	}
	for _, lengths := range [][2]int{{2, 2}, {3, 1}} {
		if numkong.DotsPackedF32(make([]numkong.F32, lengths[0]), bPacked, make([]numkong.F64, lengths[1]), 1) == nil {
			t.Errorf("Expected an error for %d inputs and %d outputs", lengths[0], lengths[1])
		}
	}
	if numkong.DotsPackedF64(nil, bPacked, nil, 0) == nil {
		t.Errorf("Expected an error for an F32 pack passed as F64")
	}
	if numkong.DotsPackedF32(nil, numkong.DotsPackedMatrix{}, nil, 0) == nil {
		t.Errorf("Expected an error for the zero DotsPackedMatrix")
	}
}

func TestDotsPackedF32(t *testing.T) {
	rows, columns, depth := 2, 3, 3
	a := []numkong.F32{1, 2, 3, 4, 5, 6}
	b := []numkong.F32{7, 8, 9, 10, 11, 12, 1, 0, 1}

	bPacked, err := numkong.NewDotsPackedMatrixF32(b, columns, depth)
	if err != nil {
		t.Fatal(err)
	}

	c := make([]numkong.F64, rows*columns)
	if err := numkong.DotsPackedF32(a, bPacked, c, rows); err != nil {
		t.Fatal(err)
	}

	for i := 0; i < rows; i++ {
		for j := 0; j < columns; j++ {
			aVec := a[i*depth : (i+1)*depth]
			bVec := b[j*depth : (j+1)*depth]
			expected, err := numkong.DotF32(aVec, bVec)
			if err != nil {
				t.Fatal(err)
			}
			got := c[i*columns+j]
			if math.Abs(got-expected) > 0.01 {
				t.Errorf("DotsPackedF32[%d][%d]: expected %v, got %v", i, j, expected, got)
			}
		}
	}
}

func TestDotsPackedI8(t *testing.T) {
	rows, columns, depth := 2, 2, 3
	a := []numkong.I8{1, 2, 3, 4, 5, 6}
	b := []numkong.I8{7, 8, 9, 10, 11, 12}

	bPacked, err := numkong.NewDotsPackedMatrixI8(b, columns, depth)
	if err != nil {
		t.Fatal(err)
	}

	c := make([]numkong.I32, rows*columns)
	if err := numkong.DotsPackedI8(a, bPacked, c, rows); err != nil {
		t.Fatal(err)
	}

	for i := 0; i < rows; i++ {
		for j := 0; j < columns; j++ {
			aVec := a[i*depth : (i+1)*depth]
			bVec := b[j*depth : (j+1)*depth]
			expected, err := numkong.DotI8(aVec, bVec)
			if err != nil {
				t.Fatal(err)
			}
			got := c[i*columns+j]
			if got != expected {
				t.Errorf("DotsPackedI8[%d][%d]: expected %v, got %v", i, j, expected, got)
			}
		}
	}
}

func TestDotsPackedU8(t *testing.T) {
	rows, columns, depth := 2, 2, 3
	a := []numkong.U8{1, 2, 3, 4, 5, 6}
	b := []numkong.U8{7, 8, 9, 10, 11, 12}

	bPacked, err := numkong.NewDotsPackedMatrixU8(b, columns, depth)
	if err != nil {
		t.Fatal(err)
	}

	c := make([]numkong.U32, rows*columns)
	if err := numkong.DotsPackedU8(a, bPacked, c, rows); err != nil {
		t.Fatal(err)
	}

	for i := 0; i < rows; i++ {
		for j := 0; j < columns; j++ {
			aVec := a[i*depth : (i+1)*depth]
			bVec := b[j*depth : (j+1)*depth]
			expected, err := numkong.DotU8(aVec, bVec)
			if err != nil {
				t.Fatal(err)
			}
			got := c[i*columns+j]
			if got != expected {
				t.Errorf("DotsPackedU8[%d][%d]: expected %v, got %v", i, j, expected, got)
			}
		}
	}
}

func TestDotsPackedTransposedF32(t *testing.T) {
	// W: 3×2 read as its transpose, so the pack multiplies a 2×3 A by W itself
	rows, columns, depth := 2, 2, 3
	a := []numkong.F32{1, 2, 3, 4, 5, 6}
	w := []numkong.F32{7, 8, 9, 10, 11, 12}

	wPacked, err := numkong.NewDotsPackedMatrixTransposedF32(w, columns, depth)
	if err != nil {
		t.Fatal(err)
	}
	if shape, err := wPacked.Shape(); err != nil || shape != (numkong.DotsPackedShape{Columns: columns, Depth: depth}) {
		t.Fatalf("Shape: expected (%d, %d), got %+v, %v", columns, depth, shape, err)
	}

	c := make([]numkong.F64, rows*columns)
	if err := numkong.DotsPackedF32(a, wPacked, c, rows); err != nil {
		t.Fatal(err)
	}
	for i := 0; i < rows; i++ {
		for j := 0; j < columns; j++ {
			expected := 0.0
			for l := 0; l < depth; l++ {
				expected += numkong.F64(a[i*depth+l]) * numkong.F64(w[l*columns+j])
			}
			if got := c[i*columns+j]; math.Abs(got-expected) > 1e-6 {
				t.Errorf("DotsPackedF32 over a transposed pack [%d][%d]: expected %v, got %v", i, j, expected, got)
			}
		}
	}

	// A refill of the same shape keeps the pack's memory, from rows as from the transpose
	address := &wPacked.Bytes()[0]
	if err := wPacked.AssignF32([]numkong.F32{7, 9, 11, 8, 10, 12}, columns, depth); err != nil {
		t.Fatal(err)
	}
	fromRows := append([]byte(nil), wPacked.Bytes()...)
	if err := wPacked.AssignTransposedF32(w, columns, depth); err != nil {
		t.Fatal(err)
	}
	if &wPacked.Bytes()[0] != address || !bytes.Equal(wPacked.Bytes(), fromRows) {
		t.Errorf("A refill moved the pack, or the transposed pack differs from the pack of the rows")
	}
}

func TestDotsPackedGradientsBF16(t *testing.T) {
	// C = A × Bᵀ with A: 2×2 and B: 3×2, so dA = dC × B and dB = dCᵀ × A
	rows, columns, depth := 2, 3, 2
	toBF16 := func(values []numkong.F32) []numkong.BF16 {
		bits := make([]numkong.BF16, len(values))
		for i, value := range values {
			bits[i] = numkong.BF16(math.Float32bits(value) >> 16)
		}
		return bits
	}
	a := []numkong.F32{1, 2, 3, 4}
	b := []numkong.F32{1, 0, 2, 1, -1, 3}
	cGradient := []numkong.F32{1, -2, 0.5, 3, 1, -1}

	bTransposed, err := numkong.NewDotsPackedMatrixTransposedBF16(toBF16(b), depth, columns)
	if err != nil {
		t.Fatal(err)
	}
	aGradient := make([]numkong.F32, rows*depth)
	bGradient := make([]numkong.F32, columns*depth)
	if err := numkong.DotsPackedGradientsBF16(toBF16(a), bTransposed, cGradient, aGradient, bGradient, rows); err != nil {
		t.Fatal(err)
	}

	for i := 0; i < rows; i++ {
		for l := 0; l < depth; l++ {
			expected := numkong.F32(0)
			for j := 0; j < columns; j++ {
				expected += cGradient[i*columns+j] * b[j*depth+l]
			}
			if got := aGradient[i*depth+l]; got != expected {
				t.Errorf("aGradient[%d][%d]: expected %v, got %v", i, l, expected, got)
			}
		}
	}
	for j := 0; j < columns; j++ {
		for l := 0; l < depth; l++ {
			expected := numkong.F32(0)
			for i := 0; i < rows; i++ {
				expected += cGradient[i*columns+j] * a[i*depth+l]
			}
			if got := bGradient[j*depth+l]; got != expected {
				t.Errorf("bGradient[%d][%d]: expected %v, got %v", j, l, expected, got)
			}
		}
	}
}

func TestDotsSymmetricF64(t *testing.T) {
	n, depth := 3, 3
	vectors := []numkong.F64{1, 2, 3, 4, 5, 6, 7, 8, 9}
	result := make([]numkong.F64, n*n)
	if err := numkong.DotsSymmetricF64(vectors, n, depth, result); err != nil {
		t.Fatal(err)
	}

	// Only upper triangle is filled (i <= j)
	for i := 0; i < n; i++ {
		for j := i; j < n; j++ {
			aVec := vectors[i*depth : (i+1)*depth]
			bVec := vectors[j*depth : (j+1)*depth]
			expected, err := numkong.DotF64(aVec, bVec)
			if err != nil {
				t.Fatal(err)
			}
			got := result[i*n+j]
			if math.Abs(got-expected) > 1e-6 {
				t.Errorf("DotsSymmetricF64[%d][%d]: expected %v, got %v", i, j, expected, got)
			}
		}
	}
}

func TestDotsSymmetricF32(t *testing.T) {
	n, depth := 3, 3
	vectors := []numkong.F32{1, 2, 3, 4, 5, 6, 7, 8, 9}
	result := make([]numkong.F64, n*n)
	if err := numkong.DotsSymmetricF32(vectors, n, depth, result); err != nil {
		t.Fatal(err)
	}

	for i := 0; i < n; i++ {
		for j := i; j < n; j++ {
			aVec := vectors[i*depth : (i+1)*depth]
			bVec := vectors[j*depth : (j+1)*depth]
			expected, err := numkong.DotF32(aVec, bVec)
			if err != nil {
				t.Fatal(err)
			}
			got := result[i*n+j]
			if math.Abs(got-expected) > 0.01 {
				t.Errorf("DotsSymmetricF32[%d][%d]: expected %v, got %v", i, j, expected, got)
			}
		}
	}
}

func TestDotsSymmetricI8(t *testing.T) {
	n, depth := 3, 3
	vectors := []numkong.I8{1, 2, 3, 4, 5, 6, 7, 8, 9}
	result := make([]numkong.I32, n*n)
	if err := numkong.DotsSymmetricI8(vectors, n, depth, result); err != nil {
		t.Fatal(err)
	}

	for i := 0; i < n; i++ {
		for j := i; j < n; j++ {
			aVec := vectors[i*depth : (i+1)*depth]
			bVec := vectors[j*depth : (j+1)*depth]
			expected, err := numkong.DotI8(aVec, bVec)
			if err != nil {
				t.Fatal(err)
			}
			got := result[i*n+j]
			if got != expected {
				t.Errorf("DotsSymmetricI8[%d][%d]: expected %v, got %v", i, j, expected, got)
			}
		}
	}
}

func TestDotsSymmetricU8(t *testing.T) {
	n, depth := 3, 3
	vectors := []numkong.U8{1, 2, 3, 4, 5, 6, 7, 8, 9}
	result := make([]numkong.U32, n*n)
	if err := numkong.DotsSymmetricU8(vectors, n, depth, result); err != nil {
		t.Fatal(err)
	}

	for i := 0; i < n; i++ {
		for j := i; j < n; j++ {
			aVec := vectors[i*depth : (i+1)*depth]
			bVec := vectors[j*depth : (j+1)*depth]
			expected, err := numkong.DotU8(aVec, bVec)
			if err != nil {
				t.Fatal(err)
			}
			got := result[i*n+j]
			if got != expected {
				t.Errorf("DotsSymmetricU8[%d][%d]: expected %v, got %v", i, j, expected, got)
			}
		}
	}
}
