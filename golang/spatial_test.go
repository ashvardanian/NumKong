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

func TestVectorLengthMismatch(t *testing.T) {
	if _, err := numkong.AngularI8([]int8{1, 0}, []int8{0}); err == nil {
		t.Errorf("Expected an error for mismatched lengths")
	}
	if _, err := numkong.HammingU1([]byte{0xFF}, []byte{0xFF}, 7); err == nil {
		t.Errorf("Expected an error for a depth that splits a byte")
	}
}
