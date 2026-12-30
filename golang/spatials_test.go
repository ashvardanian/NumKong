// Packed and symmetric angular and Euclidean distances against pairwise ones.
//
// File: golang/spatials_test.go
// Author: Ash Vardanian
// Date: September 25, 2026

package numkong_test

import (
	"math"
	"testing"

	numkong "github.com/ashvardanian/NumKong/golang"
)

func TestAngularsPackedF64(t *testing.T) {
	rows, columns, depth := 2, 2, 3
	a := []numkong.F64{1, 2, 3, 4, 5, 6}
	b := []numkong.F64{7, 8, 9, 1, 0, 1}

	bPacked, err := numkong.NewDotsPackedMatrixF64(b, columns, depth)
	if err != nil {
		t.Fatal(err)
	}

	result := make([]numkong.F64, rows*columns)
	if err := numkong.AngularsPackedF64(a, bPacked, result, rows); err != nil {
		t.Fatal(err)
	}

	for i := 0; i < rows; i++ {
		for j := 0; j < columns; j++ {
			aVec := a[i*depth : (i+1)*depth]
			bVec := b[j*depth : (j+1)*depth]
			expected, err := numkong.AngularF64(aVec, bVec)
			if err != nil {
				t.Fatal(err)
			}
			got := result[i*columns+j]
			if math.Abs(got-expected) > 0.01 {
				t.Errorf("AngularsPackedF64[%d][%d]: expected %v, got %v", i, j, expected, got)
			}
		}
	}
}

func TestAngularsPackedF32(t *testing.T) {
	rows, columns, depth := 2, 2, 3
	a := []numkong.F32{1, 2, 3, 4, 5, 6}
	b := []numkong.F32{7, 8, 9, 1, 0, 1}

	bPacked, err := numkong.NewDotsPackedMatrixF32(b, columns, depth)
	if err != nil {
		t.Fatal(err)
	}

	result := make([]numkong.F64, rows*columns)
	if err := numkong.AngularsPackedF32(a, bPacked, result, rows); err != nil {
		t.Fatal(err)
	}

	for i := 0; i < rows; i++ {
		for j := 0; j < columns; j++ {
			aVec := a[i*depth : (i+1)*depth]
			bVec := b[j*depth : (j+1)*depth]
			expected, err := numkong.AngularF32(aVec, bVec)
			if err != nil {
				t.Fatal(err)
			}
			got := result[i*columns+j]
			if math.Abs(got-expected) > 0.01 {
				t.Errorf("AngularsPackedF32[%d][%d]: expected %v, got %v", i, j, expected, got)
			}
		}
	}
}

func TestAngularsPackedI8(t *testing.T) {
	rows, columns, depth := 2, 2, 3
	a := []numkong.I8{1, 2, 3, 4, 5, 6}
	b := []numkong.I8{7, 8, 9, 1, 0, 1}

	bPacked, err := numkong.NewDotsPackedMatrixI8(b, columns, depth)
	if err != nil {
		t.Fatal(err)
	}

	result := make([]numkong.F32, rows*columns)
	if err := numkong.AngularsPackedI8(a, bPacked, result, rows); err != nil {
		t.Fatal(err)
	}

	for i := 0; i < rows; i++ {
		for j := 0; j < columns; j++ {
			aVec := a[i*depth : (i+1)*depth]
			bVec := b[j*depth : (j+1)*depth]
			expected, err := numkong.AngularI8(aVec, bVec)
			if err != nil {
				t.Fatal(err)
			}
			got := result[i*columns+j]
			if math.Abs(numkong.F64(got-expected)) > 0.01 {
				t.Errorf("AngularsPackedI8[%d][%d]: expected %v, got %v", i, j, expected, got)
			}
		}
	}
}

func TestAngularsPackedU8(t *testing.T) {
	rows, columns, depth := 2, 2, 3
	a := []numkong.U8{1, 2, 3, 4, 5, 6}
	b := []numkong.U8{7, 8, 9, 1, 0, 1}

	bPacked, err := numkong.NewDotsPackedMatrixU8(b, columns, depth)
	if err != nil {
		t.Fatal(err)
	}

	result := make([]numkong.F32, rows*columns)
	if err := numkong.AngularsPackedU8(a, bPacked, result, rows); err != nil {
		t.Fatal(err)
	}

	for i := 0; i < rows; i++ {
		for j := 0; j < columns; j++ {
			aVec := a[i*depth : (i+1)*depth]
			bVec := b[j*depth : (j+1)*depth]
			expected, err := numkong.AngularU8(aVec, bVec)
			if err != nil {
				t.Fatal(err)
			}
			got := result[i*columns+j]
			if math.Abs(numkong.F64(got-expected)) > 0.01 {
				t.Errorf("AngularsPackedU8[%d][%d]: expected %v, got %v", i, j, expected, got)
			}
		}
	}
}

func TestEuclideansPackedF64(t *testing.T) {
	rows, columns, depth := 2, 2, 3
	a := []numkong.F64{1, 2, 3, 4, 5, 6}
	b := []numkong.F64{7, 8, 9, 1, 0, 1}

	bPacked, err := numkong.NewDotsPackedMatrixF64(b, columns, depth)
	if err != nil {
		t.Fatal(err)
	}

	result := make([]numkong.F64, rows*columns)
	if err := numkong.EuclideansPackedF64(a, bPacked, result, rows); err != nil {
		t.Fatal(err)
	}

	for i := 0; i < rows; i++ {
		for j := 0; j < columns; j++ {
			aVec := a[i*depth : (i+1)*depth]
			bVec := b[j*depth : (j+1)*depth]
			expected, err := numkong.EuclideanF64(aVec, bVec)
			if err != nil {
				t.Fatal(err)
			}
			got := result[i*columns+j]
			if math.Abs(got-expected) > 0.01 {
				t.Errorf("EuclideansPackedF64[%d][%d]: expected %v, got %v", i, j, expected, got)
			}
		}
	}
}

func TestEuclideansPackedF32(t *testing.T) {
	rows, columns, depth := 2, 2, 3
	a := []numkong.F32{1, 2, 3, 4, 5, 6}
	b := []numkong.F32{7, 8, 9, 1, 0, 1}

	bPacked, err := numkong.NewDotsPackedMatrixF32(b, columns, depth)
	if err != nil {
		t.Fatal(err)
	}

	result := make([]numkong.F64, rows*columns)
	if err := numkong.EuclideansPackedF32(a, bPacked, result, rows); err != nil {
		t.Fatal(err)
	}

	for i := 0; i < rows; i++ {
		for j := 0; j < columns; j++ {
			aVec := a[i*depth : (i+1)*depth]
			bVec := b[j*depth : (j+1)*depth]
			expected, err := numkong.EuclideanF32(aVec, bVec)
			if err != nil {
				t.Fatal(err)
			}
			got := result[i*columns+j]
			if math.Abs(got-expected) > 0.01 {
				t.Errorf("EuclideansPackedF32[%d][%d]: expected %v, got %v", i, j, expected, got)
			}
		}
	}
}

func TestEuclideansPackedI8(t *testing.T) {
	rows, columns, depth := 2, 2, 3
	a := []numkong.I8{1, 2, 3, 4, 5, 6}
	b := []numkong.I8{7, 8, 9, 1, 0, 1}

	bPacked, err := numkong.NewDotsPackedMatrixI8(b, columns, depth)
	if err != nil {
		t.Fatal(err)
	}

	result := make([]numkong.F32, rows*columns)
	if err := numkong.EuclideansPackedI8(a, bPacked, result, rows); err != nil {
		t.Fatal(err)
	}

	for i := 0; i < rows; i++ {
		for j := 0; j < columns; j++ {
			aVec := a[i*depth : (i+1)*depth]
			bVec := b[j*depth : (j+1)*depth]
			expected, err := numkong.EuclideanI8(aVec, bVec)
			if err != nil {
				t.Fatal(err)
			}
			got := result[i*columns+j]
			if math.Abs(numkong.F64(got-expected)) > 0.01 {
				t.Errorf("EuclideansPackedI8[%d][%d]: expected %v, got %v", i, j, expected, got)
			}
		}
	}
}

func TestEuclideansPackedU8(t *testing.T) {
	rows, columns, depth := 2, 2, 3
	a := []numkong.U8{1, 2, 3, 4, 5, 6}
	b := []numkong.U8{7, 8, 9, 1, 0, 1}

	bPacked, err := numkong.NewDotsPackedMatrixU8(b, columns, depth)
	if err != nil {
		t.Fatal(err)
	}

	result := make([]numkong.F32, rows*columns)
	if err := numkong.EuclideansPackedU8(a, bPacked, result, rows); err != nil {
		t.Fatal(err)
	}

	for i := 0; i < rows; i++ {
		for j := 0; j < columns; j++ {
			aVec := a[i*depth : (i+1)*depth]
			bVec := b[j*depth : (j+1)*depth]
			expected, err := numkong.EuclideanU8(aVec, bVec)
			if err != nil {
				t.Fatal(err)
			}
			got := result[i*columns+j]
			if math.Abs(numkong.F64(got-expected)) > 0.01 {
				t.Errorf("EuclideansPackedU8[%d][%d]: expected %v, got %v", i, j, expected, got)
			}
		}
	}
}

func TestAngularsSymmetricF64(t *testing.T) {
	n, depth := 3, 3
	vectors := []numkong.F64{1, 0, 0, 0, 1, 0, 0, 0, 1}
	result := make([]numkong.F64, n*n)
	if err := numkong.AngularsSymmetricF64(vectors, n, depth, result); err != nil {
		t.Fatal(err)
	}

	// Diagonal should be 0, the distance to self
	for i := 0; i < n; i++ {
		if math.Abs(result[i*n+i]) > 0.01 {
			t.Errorf("AngularsSymmetricF64 diagonal[%d]: expected ~0, got %v", i, result[i*n+i])
		}
	}
	// Upper triangle off-diagonal should be 1, as the unit vectors are orthogonal
	for i := 0; i < n; i++ {
		for j := i + 1; j < n; j++ {
			if math.Abs(result[i*n+j]-1.0) > 0.01 {
				t.Errorf("AngularsSymmetricF64[%d][%d]: expected ~1, got %v", i, j, result[i*n+j])
			}
		}
	}
}

func TestAngularsSymmetricF32(t *testing.T) {
	n, depth := 3, 3
	vectors := []numkong.F32{1, 0, 0, 0, 1, 0, 0, 0, 1}
	result := make([]numkong.F64, n*n)
	if err := numkong.AngularsSymmetricF32(vectors, n, depth, result); err != nil {
		t.Fatal(err)
	}

	for i := 0; i < n; i++ {
		if math.Abs(result[i*n+i]) > 0.01 {
			t.Errorf("AngularsSymmetricF32 diagonal[%d]: expected ~0, got %v", i, result[i*n+i])
		}
	}
}

func TestAngularsSymmetricI8(t *testing.T) {
	n, depth := 3, 3
	vectors := []numkong.I8{1, 0, 0, 0, 1, 0, 0, 0, 1}
	result := make([]numkong.F32, n*n)
	if err := numkong.AngularsSymmetricI8(vectors, n, depth, result); err != nil {
		t.Fatal(err)
	}

	for i := 0; i < n; i++ {
		if math.Abs(numkong.F64(result[i*n+i])) > 0.01 {
			t.Errorf("AngularsSymmetricI8 diagonal[%d]: expected ~0, got %v", i, result[i*n+i])
		}
	}
}

func TestAngularsSymmetricU8(t *testing.T) {
	n, depth := 3, 3
	vectors := []numkong.U8{1, 0, 0, 0, 1, 0, 0, 0, 1}
	result := make([]numkong.F32, n*n)
	if err := numkong.AngularsSymmetricU8(vectors, n, depth, result); err != nil {
		t.Fatal(err)
	}

	for i := 0; i < n; i++ {
		if math.Abs(numkong.F64(result[i*n+i])) > 0.01 {
			t.Errorf("AngularsSymmetricU8 diagonal[%d]: expected ~0, got %v", i, result[i*n+i])
		}
	}
}

func TestEuclideansSymmetricF64(t *testing.T) {
	n, depth := 3, 3
	vectors := []numkong.F64{1, 0, 0, 0, 1, 0, 0, 0, 1}
	result := make([]numkong.F64, n*n)
	if err := numkong.EuclideansSymmetricF64(vectors, n, depth, result); err != nil {
		t.Fatal(err)
	}

	// Diagonal should be 0
	for i := 0; i < n; i++ {
		if math.Abs(result[i*n+i]) > 0.01 {
			t.Errorf("EuclideansSymmetricF64 diagonal[%d]: expected ~0, got %v", i, result[i*n+i])
		}
	}
	// Upper triangle off-diagonal: sqrt(2) ≈ 1.414
	for i := 0; i < n; i++ {
		for j := i + 1; j < n; j++ {
			expected := math.Sqrt(2)
			if math.Abs(result[i*n+j]-expected) > 0.01 {
				t.Errorf("EuclideansSymmetricF64[%d][%d]: expected %v, got %v", i, j, expected, result[i*n+j])
			}
		}
	}
}

func TestEuclideansSymmetricF32(t *testing.T) {
	n, depth := 3, 3
	vectors := []numkong.F32{1, 0, 0, 0, 1, 0, 0, 0, 1}
	result := make([]numkong.F64, n*n)
	if err := numkong.EuclideansSymmetricF32(vectors, n, depth, result); err != nil {
		t.Fatal(err)
	}

	for i := 0; i < n; i++ {
		if math.Abs(result[i*n+i]) > 0.01 {
			t.Errorf("EuclideansSymmetricF32 diagonal[%d]: expected ~0, got %v", i, result[i*n+i])
		}
	}
}

func TestEuclideansSymmetricI8(t *testing.T) {
	n, depth := 3, 3
	vectors := []numkong.I8{1, 0, 0, 0, 1, 0, 0, 0, 1}
	result := make([]numkong.F32, n*n)
	if err := numkong.EuclideansSymmetricI8(vectors, n, depth, result); err != nil {
		t.Fatal(err)
	}

	for i := 0; i < n; i++ {
		if math.Abs(numkong.F64(result[i*n+i])) > 0.01 {
			t.Errorf("EuclideansSymmetricI8 diagonal[%d]: expected ~0, got %v", i, result[i*n+i])
		}
	}
}

func TestEuclideansSymmetricU8(t *testing.T) {
	n, depth := 3, 3
	vectors := []numkong.U8{1, 0, 0, 0, 1, 0, 0, 0, 1}
	result := make([]numkong.F32, n*n)
	if err := numkong.EuclideansSymmetricU8(vectors, n, depth, result); err != nil {
		t.Fatal(err)
	}

	for i := 0; i < n; i++ {
		if math.Abs(numkong.F64(result[i*n+i])) > 0.01 {
			t.Errorf("EuclideansSymmetricU8 diagonal[%d]: expected ~0, got %v", i, result[i*n+i])
		}
	}
}
