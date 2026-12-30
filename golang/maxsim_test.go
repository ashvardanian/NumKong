// MaxSim scores of matching and arbitrary tokens, and the short or mismatched inputs it rejects.
//
// File: golang/maxsim_test.go
// Author: Ash Vardanian
// Date: September 25, 2026

package numkong_test

import (
	"testing"

	numkong "github.com/ashvardanian/NumKong/golang"
)

func TestMaxSimConstructorValidation(t *testing.T) {
	if _, err := numkong.NewMaxSimPackedMatrixF32([]numkong.F32{1, 2, 3}, 2, 4); err == nil {
		t.Errorf("Expected an error for short input")
	}
	if _, err := numkong.NewMaxSimPackedMatrixF32(nil, 0, 4); err == nil {
		t.Errorf("Expected an error for zero vectors")
	}
	if _, err := numkong.MaxSimPackedF32(numkong.MaxSimPackedMatrix{}, numkong.MaxSimPackedMatrix{}); err == nil {
		t.Errorf("Expected an error for the zero MaxSimPackedMatrix")
	}
}

func TestMaxSimDepthMismatch(t *testing.T) {
	q, err := numkong.NewMaxSimPackedMatrixF32(make([]numkong.F32, 8), 1, 8)
	if err != nil {
		t.Fatal(err)
	}
	d, err := numkong.NewMaxSimPackedMatrixF32(make([]numkong.F32, 16), 1, 16)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := numkong.MaxSimPackedF32(q, d); err == nil {
		t.Errorf("Expected an error for depth mismatch")
	}
}

func TestMaxSimF32(t *testing.T) {
	// MaxSim computes sum of angular distances (1 - max_cosine) for each query.
	// With perfectly matching vectors, angular distance = 0.
	depth := 128
	queryCount, documentCount := 2, 3
	query := make([]numkong.F32, queryCount*depth)
	document := make([]numkong.F32, documentCount*depth)

	// q[0] along dim 0, q[1] along dim 1
	query[0] = 1.0
	query[depth+1] = 1.0
	// d[0] along dim 0 matches q[0], d[1] along dim 2 matches neither, d[2] along dim 1 matches q[1]
	document[0] = 1.0
	document[depth+2] = 1.0
	document[2*depth+1] = 1.0

	qPacked, err := numkong.NewMaxSimPackedMatrixF32(query, queryCount, depth)
	if err != nil {
		t.Fatal(err)
	}
	dPacked, err := numkong.NewMaxSimPackedMatrixF32(document, documentCount, depth)
	if err != nil {
		t.Fatal(err)
	}
	want := numkong.MaxSimPackedShape{Vectors: documentCount, Depth: depth}
	if shape, err := dPacked.Shape(); err != nil || shape != want {
		t.Errorf("Shape: expected %d × %d, got %+v, %v", documentCount, depth, shape, err)
	}

	result, err := numkong.MaxSimPackedF32(qPacked, dPacked)
	if err != nil {
		t.Fatal(err)
	}
	// Both queries have perfect matches → angular distance ≈ 0
	if result < 0 || result > 0.1 {
		t.Errorf("MaxSimPackedF32: expected ~0 for matching vectors, got %v", result)
	}

	address := &dPacked.Bytes()[0]
	if err := dPacked.AssignF32(document, documentCount, depth); err != nil {
		t.Fatal(err)
	}
	if &dPacked.Bytes()[0] != address {
		t.Errorf("A refill of the same shape moved the pack")
	}
}

func TestMaxSimF32NonNegative(t *testing.T) {
	queryCount, documentCount, depth := 3, 4, 8
	query := make([]numkong.F32, queryCount*depth)
	document := make([]numkong.F32, documentCount*depth)
	for i := range query {
		query[i] = numkong.F32(i) * 0.1
	}
	for i := range document {
		document[i] = numkong.F32(i) * 0.05
	}

	qPacked, err := numkong.NewMaxSimPackedMatrixF32(query, queryCount, depth)
	if err != nil {
		t.Fatal(err)
	}
	dPacked, err := numkong.NewMaxSimPackedMatrixF32(document, documentCount, depth)
	if err != nil {
		t.Fatal(err)
	}

	result, err := numkong.MaxSimPackedF32(qPacked, dPacked)
	if err != nil {
		t.Fatal(err)
	}
	if result < 0 {
		t.Errorf("MaxSimPackedF32: expected non-negative result, got %v", result)
	}
}
