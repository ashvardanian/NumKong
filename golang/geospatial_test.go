// Haversine and Vincenty distances between known cities, and the packs and results they reject.
//
// File: golang/geospatial_test.go
// Author: Ash Vardanian
// Date: September 25, 2026

package numkong_test

import (
	"math"
	"testing"

	numkong "github.com/ashvardanian/NumKong/golang"
)

// newYorkLondon returns New York and London as latitude and longitude slices in radians.
func newYorkLondon() (newYorkLatitudes, newYorkLongitudes, londonLatitudes, londonLongitudes []float64) {
	degToRad := math.Pi / 180.0
	return []float64{40.7128 * degToRad}, []float64{-74.0060 * degToRad},
		[]float64{51.5074 * degToRad}, []float64{-0.1278 * degToRad}
}

func TestHaversinesPackedF64(t *testing.T) {
	aLatitudes, aLongitudes, bLatitudes, bLongitudes := newYorkLondon()
	a, err := numkong.NewHaversinesPackedMatrixF64(aLatitudes, aLongitudes)
	if err != nil {
		t.Fatal(err)
	}
	b, err := numkong.NewHaversinesPackedMatrixF64(bLatitudes, bLongitudes)
	if err != nil {
		t.Fatal(err)
	}
	if shape, err := b.Shape(); err != nil || shape != (numkong.GeospatialPackedShape{Points: 1}) {
		t.Errorf("Shape: expected 1 point, got %+v, %v", shape, err)
	}
	results := make([]float64, 1)
	if err := numkong.HaversinesPackedF64(a, b, results); err != nil {
		t.Fatal(err)
	}
	// About 5,570 km on the mean sphere
	if expected := 5570000.0; math.Abs(results[0]-expected) > 5000 {
		t.Errorf("Expected ~%v m, got %v m", expected, results[0])
	}
}

func TestVincentysPackedF64(t *testing.T) {
	aLatitudes, aLongitudes, bLatitudes, bLongitudes := newYorkLondon()
	a, err := numkong.NewVincentysPackedMatrixF64(aLatitudes, aLongitudes)
	if err != nil {
		t.Fatal(err)
	}
	b, err := numkong.NewVincentysPackedMatrixF64(bLatitudes, bLongitudes)
	if err != nil {
		t.Fatal(err)
	}
	results := make([]float64, 1)
	if err := numkong.VincentysPackedF64(a, b, results); err != nil {
		t.Fatal(err)
	}
	// About 5,585 km on WGS-84
	if expected := 5585000.0; math.Abs(results[0]-expected) > 20000 {
		t.Errorf("Expected ~%v m, got %v m", expected, results[0])
	}
}

func TestGeospatialPackedValidation(t *testing.T) {
	if _, err := numkong.NewHaversinesPackedMatrixF64([]float64{1, 2}, []float64{1}); err == nil {
		t.Errorf("Expected an error for mismatched lengths")
	}
	if _, err := numkong.NewVincentysPackedMatrixF64(nil, nil); err == nil {
		t.Errorf("Expected an error for no points")
	}
	a, err := numkong.NewHaversinesPackedMatrixF64([]float64{1, 2}, []float64{1, 2})
	if err != nil {
		t.Fatal(err)
	}
	if numkong.HaversinesPackedF64(a, a, make([]float64, 3)) == nil {
		t.Errorf("Expected an error for results shorter than 2 × 2")
	}
	if numkong.HaversinesPackedF64(a, numkong.HaversinesPackedMatrix{}, make([]float64, 4)) == nil {
		t.Errorf("Expected an error for the zero HaversinesPackedMatrix")
	}
}
