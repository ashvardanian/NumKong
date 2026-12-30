// Hamming and Jaccard distances over bit vectors, bytes and set-hash signatures.
//
// File: golang/set_test.go
// Author: Ash Vardanian
// Date: September 25, 2026

package numkong_test

import (
	"math"
	"testing"

	numkong "github.com/ashvardanian/NumKong/golang"
)

func TestHammingU8(t *testing.T) {
	a := []numkong.U8{1, 2, 3, 4}
	b := []numkong.U8{1, 0, 3, 5}
	result, err := numkong.HammingU8(a, b)
	if err != nil {
		t.Fatal(err)
	}
	// Positions 1 and 3 differ (values 2!=0 and 4!=5)
	expected := numkong.U32(2)
	if result != expected {
		t.Errorf("Expected %v, got %v", expected, result)
	}
}

func TestHammingU8Identical(t *testing.T) {
	a := []numkong.U8{10, 20, 30}
	b := []numkong.U8{10, 20, 30}
	result, err := numkong.HammingU8(a, b)
	if err != nil {
		t.Fatal(err)
	}
	if result != 0 {
		t.Errorf("Expected 0 for identical vectors, got %v", result)
	}
}

func TestHammingU1(t *testing.T) {
	// 0xFF = 11111111, 0x0F = 00001111 → 4 bits differ
	a := []numkong.U1x8{0xFF}
	b := []numkong.U1x8{0x0F}
	result, err := numkong.HammingU1(a, b, 8)
	if err != nil {
		t.Fatal(err)
	}
	if result != 4 {
		t.Errorf("Expected 4, got %v", result)
	}

	// All same → 0
	result, err = numkong.HammingU1(a, a, 8)
	if err != nil {
		t.Fatal(err)
	}
	if result != 0 {
		t.Errorf("Expected 0, got %v", result)
	}

	// All different → 8
	c := []numkong.U1x8{0x00}
	result, err = numkong.HammingU1(a, c, 8)
	if err != nil {
		t.Fatal(err)
	}
	if result != 8 {
		t.Errorf("Expected 8, got %v", result)
	}
}

func TestJaccardU1(t *testing.T) {
	// 0xFF vs 0x0F: intersection=4, union=8 → Jaccard distance = 1 - 4/8 = 0.5
	a := []numkong.U1x8{0xFF}
	b := []numkong.U1x8{0x0F}
	result, err := numkong.JaccardU1(a, b, 8)
	if err != nil {
		t.Fatal(err)
	}
	if math.Abs(numkong.F64(result)-0.5) > 0.01 {
		t.Errorf("Expected ~0.5, got %v", result)
	}

	// Identical → 0
	result, err = numkong.JaccardU1(a, a, 8)
	if err != nil {
		t.Fatal(err)
	}
	if math.Abs(numkong.F64(result)) > 0.01 {
		t.Errorf("Expected ~0 for identical, got %v", result)
	}

	// 0xFF vs 0x00: intersection=0, union=8 → Jaccard distance = 1
	c := []numkong.U1x8{0x00}
	result, err = numkong.JaccardU1(a, c, 8)
	if err != nil {
		t.Fatal(err)
	}
	if math.Abs(numkong.F64(result)-1.0) > 0.01 {
		t.Errorf("Expected ~1, got %v", result)
	}
}

func TestJaccardU16(t *testing.T) {
	// Identical vectors → Jaccard distance = 0
	a := []numkong.U16{1, 2, 3, 4}
	result, err := numkong.JaccardU16(a, a)
	if err != nil {
		t.Fatal(err)
	}
	if math.Abs(numkong.F64(result)) > 0.01 {
		t.Errorf("Expected ~0 for identical, got %v", result)
	}

	// Completely different → Jaccard distance = 1
	b := []numkong.U16{5, 6, 7, 8}
	result, err = numkong.JaccardU16(a, b)
	if err != nil {
		t.Fatal(err)
	}
	if math.Abs(numkong.F64(result)-1.0) > 0.01 {
		t.Errorf("Expected ~1, got %v", result)
	}
}

func TestJaccardU32(t *testing.T) {
	// Identical vectors → Jaccard distance = 0
	a := []numkong.U32{10, 20, 30, 40}
	result, err := numkong.JaccardU32(a, a)
	if err != nil {
		t.Fatal(err)
	}
	if math.Abs(numkong.F64(result)) > 0.01 {
		t.Errorf("Expected ~0 for identical, got %v", result)
	}

	// Completely different → Jaccard distance = 1
	b := []numkong.U32{50, 60, 70, 80}
	result, err = numkong.JaccardU32(a, b)
	if err != nil {
		t.Fatal(err)
	}
	if math.Abs(numkong.F64(result)-1.0) > 0.01 {
		t.Errorf("Expected ~1, got %v", result)
	}
}
