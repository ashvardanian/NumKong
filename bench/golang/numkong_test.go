// Benchmarks the angular distance of F32 vectors against a pure Go cosine distance.
//
// File: bench/golang/numkong_test.go
// Author: Ash Vardanian
// Date: September 23, 2026

package numkong_test

import (
	"math"
	"math/rand/v2"
	"testing"

	numkong "github.com/ashvardanian/NumKong/golang"
)

func cosineDistance(a, b []numkong.F32) numkong.F32 {
	var dotProduct numkong.F32
	var normA, normB numkong.F32
	for i := range a {
		dotProduct += a[i] * b[i]
		normA += a[i] * a[i]
		normB += b[i] * b[i]
	}
	sim := dotProduct / (numkong.F32(math.Sqrt(numkong.F64(normA))) * numkong.F32(math.Sqrt(numkong.F64(normB))))
	return 1 - sim
}

func generateRandomVector(dim int) []numkong.F32 {
	vec := make([]numkong.F32, dim)
	for i := range vec {
		vec[i] = rand.Float32()
	}
	return vec
}

func BenchmarkCosineDistanceNative(b *testing.B) {
	first, second := generateRandomVector(1536), generateRandomVector(1536)
	for range b.N {
		cosineDistance(first, second)
	}
}

func BenchmarkAngularDistanceSIMD(b *testing.B) {
	first, second := generateRandomVector(1536), generateRandomVector(1536)
	for range b.N {
		numkong.AngularF32(first, second)
	}
}
