// Angular, Euclidean and squared Euclidean distances of short slices against known values.
//
// File: golang/spatial_test.go
// Author: Ash Vardanian
// Date: September 25, 2026

package numkong_test

import (
	"math"
	"testing"

	numkong "github.com/ashvardanian/NumKong/golang"
)

func TestAngularI8(t *testing.T) {
	a := []int8{1, 0}
	b := []int8{0, 1}

	result, err := numkong.AngularI8(a, b)
	if err != nil {
		t.Fatal(err)
	}
	expected := float32(1.0) // Angular distance of orthogonal vectors is 1
	if math.Abs(float64(result-expected)) > 1e-3 {
		t.Errorf("Expected %v, got %v", expected, result)
	}
}

func TestAngularF32(t *testing.T) {
	a := []float32{1, 0}
	b := []float32{0, 1}

	result, err := numkong.AngularF32(a, b)
	if err != nil {
		t.Fatal(err)
	}
	expected := float64(1.0) // Angular distance of orthogonal vectors is 1
	if math.Abs(result-expected) > 1e-3 {
		t.Errorf("Expected %v, got %v", expected, result)
	}
}

func TestAngularF64(t *testing.T) {
	a := []float64{1, 0}
	b := []float64{0, 1}

	result, err := numkong.AngularF64(a, b)
	if err != nil {
		t.Fatal(err)
	}
	expected := float64(1.0)
	if math.Abs(result-expected) > 1e-6 {
		t.Errorf("Expected %v, got %v", expected, result)
	}
}

func TestAngularIdentical(t *testing.T) {
	a := []float32{1, 2, 3}
	b := []float32{1, 2, 3}

	result, err := numkong.AngularF32(a, b)
	if err != nil {
		t.Fatal(err)
	}
	// Cosine distance of identical vectors is 0
	if math.Abs(result) > 0.01 {
		t.Errorf("Expected ~0, got %v", result)
	}
}

func TestAngularU8(t *testing.T) {
	a := []uint8{1, 0}
	b := []uint8{0, 1}

	result, err := numkong.AngularU8(a, b)
	if err != nil {
		t.Fatal(err)
	}
	expected := float32(1.0)
	if math.Abs(float64(result-expected)) > 1e-3 {
		t.Errorf("Expected %v, got %v", expected, result)
	}
}

func TestEuclideanF64(t *testing.T) {
	a := []float64{1, 2, 3}
	b := []float64{4, 5, 6}
	result, err := numkong.EuclideanF64(a, b)
	if err != nil {
		t.Fatal(err)
	}
	// sqrt((4-1)^2 + (5-2)^2 + (6-3)^2) = sqrt(27) ≈ 5.196
	expected := math.Sqrt(27)
	if math.Abs(result-expected) > 0.01 {
		t.Errorf("Expected %v, got %v", expected, result)
	}
}

func TestEuclideanF32(t *testing.T) {
	a := []float32{1, 2, 3}
	b := []float32{4, 5, 6}
	result, err := numkong.EuclideanF32(a, b)
	if err != nil {
		t.Fatal(err)
	}
	expected := math.Sqrt(27)
	if math.Abs(result-expected) > 0.01 {
		t.Errorf("Expected %v, got %v", expected, result)
	}
}

func TestEuclideanI8(t *testing.T) {
	a := []int8{1, 2, 3}
	b := []int8{4, 5, 6}
	result, err := numkong.EuclideanI8(a, b)
	if err != nil {
		t.Fatal(err)
	}
	expected := float32(math.Sqrt(27))
	if math.Abs(float64(result-expected)) > 0.01 {
		t.Errorf("Expected %v, got %v", expected, result)
	}
}

func TestEuclideanU8(t *testing.T) {
	a := []uint8{1, 2, 3}
	b := []uint8{4, 5, 6}
	result, err := numkong.EuclideanU8(a, b)
	if err != nil {
		t.Fatal(err)
	}
	expected := float32(math.Sqrt(27))
	if math.Abs(float64(result-expected)) > 0.01 {
		t.Errorf("Expected %v, got %v", expected, result)
	}
}

func TestSqEuclideanF64(t *testing.T) {
	a := []float64{1, 2, 3}
	b := []float64{4, 5, 6}
	result, err := numkong.SqEuclideanF64(a, b)
	if err != nil {
		t.Fatal(err)
	}
	expected := float64(27) // (4-1)^2 + (5-2)^2 + (6-3)^2 = 27
	if math.Abs(result-expected) > 1e-6 {
		t.Errorf("Expected %v, got %v", expected, result)
	}
}

func TestSqEuclideanF32(t *testing.T) {
	a := []float32{1, 2, 3}
	b := []float32{4, 5, 6}
	result, err := numkong.SqEuclideanF32(a, b)
	if err != nil {
		t.Fatal(err)
	}
	expected := float64(27)
	if math.Abs(result-expected) > 1e-3 {
		t.Errorf("Expected %v, got %v", expected, result)
	}
}

func TestSqEuclideanI8(t *testing.T) {
	a := []int8{1, 2, 3}
	b := []int8{4, 5, 6}
	result, err := numkong.SqEuclideanI8(a, b)
	if err != nil {
		t.Fatal(err)
	}
	expected := uint32(27)
	if result != expected {
		t.Errorf("Expected %v, got %v", expected, result)
	}
}

func TestSqEuclideanU8(t *testing.T) {
	a := []uint8{1, 2, 3}
	b := []uint8{4, 5, 6}
	result, err := numkong.SqEuclideanU8(a, b)
	if err != nil {
		t.Fatal(err)
	}
	expected := uint32(27)
	if result != expected {
		t.Errorf("Expected %v, got %v", expected, result)
	}
}

// One is 0x3C00 in float16 and 0x3F80 in bfloat16, so both pairs are orthogonal unit vectors.
func TestSpatialHalfPrecision(t *testing.T) {
	f16s := [][]numkong.Float16{{0x3C00, 0}, {0, 0x3C00}}
	bf16s := [][]numkong.BFloat16{{0x3F80, 0}, {0, 0x3F80}}
	check := func(name string, result float32, err error, expected float64) {
		if err != nil || math.Abs(float64(result)-expected) > 1e-3 {
			t.Errorf("%s: expected %v, got %v, %v", name, expected, result, err)
		}
	}
	result, err := numkong.AngularF16(f16s[0], f16s[1])
	check("AngularF16", result, err, 1)
	result, err = numkong.AngularBF16(bf16s[0], bf16s[1])
	check("AngularBF16", result, err, 1)
	result, err = numkong.EuclideanF16(f16s[0], f16s[1])
	check("EuclideanF16", result, err, math.Sqrt2)
	result, err = numkong.EuclideanBF16(bf16s[0], bf16s[1])
	check("EuclideanBF16", result, err, math.Sqrt2)
	result, err = numkong.SqEuclideanF16(f16s[0], f16s[1])
	check("SqEuclideanF16", result, err, 2)
	result, err = numkong.SqEuclideanBF16(bf16s[0], bf16s[1])
	check("SqEuclideanBF16", result, err, 2)
}

func TestSqEuclideanU1(t *testing.T) {
	result, err := numkong.SqEuclideanU1([]byte{0x0F, 0x00}, []byte{0xFF, 0x01}, 16)
	if err != nil || result != 5 {
		t.Errorf("Expected 5 differing bits, got %v, %v", result, err)
	}
}

func TestVectorLengthMismatch(t *testing.T) {
	if _, err := numkong.AngularI8([]int8{1, 0}, []int8{0}); err == nil {
		t.Errorf("Expected an error for mismatched lengths")
	}
	if _, err := numkong.HammingU1([]byte{0xFF}, []byte{0xFF}, 7); err == nil {
		t.Errorf("Expected an error for a depth that splits a byte")
	}
	if _, err := numkong.SqEuclideanU1([]byte{0xFF}, []byte{0xFF}, 16); err == nil {
		t.Errorf("Expected an error for a depth past the bytes")
	}
}
