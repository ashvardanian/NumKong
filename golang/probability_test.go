// Kullback-Leibler and Jensen-Shannon divergences of identical and differing distributions.
//
// File: golang/probability_test.go
// Author: Ash Vardanian
// Date: September 25, 2026

package numkong_test

import (
	"math"
	"testing"

	numkong "github.com/ashvardanian/NumKong/golang"
)

func TestKullbackLeiblerF64(t *testing.T) {
	// Kullback-Leibler of identical distributions = 0
	a := []numkong.F64{0.25, 0.25, 0.25, 0.25}
	result, err := numkong.KullbackLeiblerF64(a, a)
	if err != nil {
		t.Fatal(err)
	}
	if math.Abs(result) > 1e-6 {
		t.Errorf("Expected ~0 for identical distributions, got %v", result)
	}

	// Kullback-Leibler is non-negative
	b := []numkong.F64{0.1, 0.2, 0.3, 0.4}
	result, err = numkong.KullbackLeiblerF64(a, b)
	if err != nil {
		t.Fatal(err)
	}
	if result < -1e-6 {
		t.Errorf("Expected non-negative Kullback-Leibler, got %v", result)
	}
}

func TestKullbackLeiblerF32(t *testing.T) {
	// Kullback-Leibler of identical distributions = 0
	a := []numkong.F32{0.25, 0.25, 0.25, 0.25}
	result, err := numkong.KullbackLeiblerF32(a, a)
	if err != nil {
		t.Fatal(err)
	}
	if math.Abs(result) > 1e-3 {
		t.Errorf("Expected ~0 for identical distributions, got %v", result)
	}

	// Kullback-Leibler is non-negative
	b := []numkong.F32{0.1, 0.2, 0.3, 0.4}
	result, err = numkong.KullbackLeiblerF32(a, b)
	if err != nil {
		t.Fatal(err)
	}
	if result < -1e-3 {
		t.Errorf("Expected non-negative Kullback-Leibler, got %v", result)
	}
}

func TestJensenShannonF64(t *testing.T) {
	// Jensen-Shannon of identical distributions = 0
	a := []numkong.F64{0.25, 0.25, 0.25, 0.25}
	result, err := numkong.JensenShannonF64(a, a)
	if err != nil {
		t.Fatal(err)
	}
	if math.Abs(result) > 1e-6 {
		t.Errorf("Expected ~0 for identical distributions, got %v", result)
	}

	// Jensen-Shannon is symmetric
	b := []numkong.F64{0.1, 0.2, 0.3, 0.4}
	ab, err := numkong.JensenShannonF64(a, b)
	if err != nil {
		t.Fatal(err)
	}
	ba, err := numkong.JensenShannonF64(b, a)
	if err != nil {
		t.Fatal(err)
	}
	if math.Abs(ab-ba) > 1e-6 {
		t.Errorf("Jensen-Shannon should be symmetric, got %v and %v", ab, ba)
	}

	// Jensen-Shannon is non-negative
	if ab < -1e-6 {
		t.Errorf("Expected non-negative Jensen-Shannon, got %v", ab)
	}
}

func TestJensenShannonF32(t *testing.T) {
	// Jensen-Shannon of identical distributions = 0
	a := []numkong.F32{0.25, 0.25, 0.25, 0.25}
	result, err := numkong.JensenShannonF32(a, a)
	if err != nil {
		t.Fatal(err)
	}
	if math.Abs(result) > 1e-3 {
		t.Errorf("Expected ~0 for identical distributions, got %v", result)
	}

	// Jensen-Shannon is symmetric
	b := []numkong.F32{0.1, 0.2, 0.3, 0.4}
	ab, err := numkong.JensenShannonF32(a, b)
	if err != nil {
		t.Fatal(err)
	}
	ba, err := numkong.JensenShannonF32(b, a)
	if err != nil {
		t.Fatal(err)
	}
	if math.Abs(ab-ba) > 1e-3 {
		t.Errorf("Jensen-Shannon should be symmetric, got %v and %v", ab, ba)
	}

	// Jensen-Shannon is non-negative
	if ab < -1e-3 {
		t.Errorf("Expected non-negative Jensen-Shannon, got %v", ab)
	}
}
