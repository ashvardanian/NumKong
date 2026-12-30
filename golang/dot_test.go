// Dot products of short slices against hand-computed sums, and of empty slices.
//
// File: golang/dot_test.go
// Author: Ash Vardanian
// Date: September 25, 2026

package numkong_test

import (
	"math"
	"testing"

	numkong "github.com/ashvardanian/NumKong/golang"
)

func TestDotF64(t *testing.T) {
	a := []numkong.F64{1, 2, 3}
	b := []numkong.F64{4, 5, 6}
	result, err := numkong.DotF64(a, b)
	if err != nil {
		t.Fatal(err)
	}
	expected := numkong.F64(32) // 1*4 + 2*5 + 3*6 = 32
	if math.Abs(result-expected) > 1e-6 {
		t.Errorf("Expected %v, got %v", expected, result)
	}
}

func TestDotF32(t *testing.T) {
	a := []numkong.F32{1, 2, 3}
	b := []numkong.F32{4, 5, 6}
	result, err := numkong.DotF32(a, b)
	if err != nil {
		t.Fatal(err)
	}
	expected := numkong.F64(32)
	if math.Abs(result-expected) > 1e-3 {
		t.Errorf("Expected %v, got %v", expected, result)
	}
}

func TestDotI8(t *testing.T) {
	a := []numkong.I8{1, 2, 3}
	b := []numkong.I8{4, 5, 6}
	result, err := numkong.DotI8(a, b)
	if err != nil {
		t.Fatal(err)
	}
	expected := numkong.I32(32)
	if result != expected {
		t.Errorf("Expected %v, got %v", expected, result)
	}
}

func TestDotU8(t *testing.T) {
	a := []numkong.U8{1, 2, 3}
	b := []numkong.U8{4, 5, 6}
	result, err := numkong.DotU8(a, b)
	if err != nil {
		t.Fatal(err)
	}
	expected := numkong.U32(32)
	if result != expected {
		t.Errorf("Expected %v, got %v", expected, result)
	}
}

func TestEmptyVectors(t *testing.T) {
	a := []numkong.F32{}
	b := []numkong.F32{}
	result, err := numkong.DotF32(a, b)
	if err != nil {
		t.Fatal(err)
	}
	// Negated so a NaN fails too
	if !(math.Abs(result) <= 1e-3) {
		t.Errorf("Expected 0 for empty vectors, got %v", result)
	}
}
