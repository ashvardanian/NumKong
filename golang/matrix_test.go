// Batch kernels split across the goroutine pool against their single-threaded results.
//
// File: golang/matrix_test.go
// Author: Ash Vardanian
// Date: September 25, 2026

package numkong_test

import (
	"math"
	"testing"

	numkong "github.com/ashvardanian/NumKong/golang"
)

func TestWorkerPool(t *testing.T) {
	pool := numkong.NewWorkerPool(4)
	if pool.Size() != 4 {
		t.Errorf("Expected pool size 4, got %d", pool.Size())
	}
	pool.Close()
	pool.Close()
}

func TestWorkerPoolDefault(t *testing.T) {
	pool := numkong.NewWorkerPool(0)
	if pool.Size() <= 0 {
		t.Errorf("Expected positive pool size, got %d", pool.Size())
	}
	pool.Close()
}

func TestPackedDotsF32WithPool(t *testing.T) {
	rows, columns, depth := 8, 3, 3
	a := make([]numkong.F32, rows*depth)
	for i := range a {
		a[i] = numkong.F32(i%7) + 1
	}
	b := []numkong.F32{7, 8, 9, 10, 11, 12, 1, 0, 1}
	bPacked, err := numkong.NewDotsPackedMatrixF32(b, columns, depth)
	if err != nil {
		t.Fatal(err)
	}

	// Single-threaded reference
	ref := make([]numkong.F64, rows*columns)
	if err := numkong.DotsPackedF32(a, bPacked, ref, rows); err != nil {
		t.Fatal(err)
	}

	// Pool-based
	pool := numkong.NewWorkerPool(4)
	defer pool.Close()
	got := make([]numkong.F64, rows*columns)
	if err := bPacked.DotsF32WithPool(a, got, rows, pool); err != nil {
		t.Fatal(err)
	}

	for i := range ref {
		if math.Abs(got[i]-ref[i]) > 1e-6 {
			t.Errorf("DotsF32WithPool[%d]: expected %v, got %v", i, ref[i], got[i])
		}
	}
}

func TestPackedAngularsF32WithPool(t *testing.T) {
	rows, columns, depth := 6, 2, 3
	a := make([]numkong.F32, rows*depth)
	for i := range a {
		a[i] = numkong.F32(i%5) + 1
	}
	b := []numkong.F32{1, 0, 0, 0, 1, 0}
	bPacked, err := numkong.NewDotsPackedMatrixF32(b, columns, depth)
	if err != nil {
		t.Fatal(err)
	}

	ref := make([]numkong.F64, rows*columns)
	if err := numkong.AngularsPackedF32(a, bPacked, ref, rows); err != nil {
		t.Fatal(err)
	}

	pool := numkong.NewWorkerPool(3)
	defer pool.Close()
	got := make([]numkong.F64, rows*columns)
	if err := bPacked.AngularsF32WithPool(a, got, rows, pool); err != nil {
		t.Fatal(err)
	}

	for i := range ref {
		if math.Abs(got[i]-ref[i]) > 0.01 {
			t.Errorf("AngularsF32WithPool[%d]: expected %v, got %v", i, ref[i], got[i])
		}
	}
}

func TestSymmetricDotsF32WithPool(t *testing.T) {
	n, depth := 6, 3
	vectors := make([]numkong.F32, n*depth)
	for i := range vectors {
		vectors[i] = numkong.F32(i%7) + 1
	}

	ref := make([]numkong.F64, n*n)
	if err := numkong.DotsSymmetricF32(vectors, n, depth, ref); err != nil {
		t.Fatal(err)
	}

	pool := numkong.NewWorkerPool(3)
	defer pool.Close()
	got := make([]numkong.F64, n*n)
	if err := numkong.DotsSymmetricF32WithPool(vectors, n, depth, got, pool); err != nil {
		t.Fatal(err)
	}

	// Only upper triangle is defined for symmetric operations
	for i := 0; i < n; i++ {
		for j := i; j < n; j++ {
			r, g := ref[i*n+j], got[i*n+j]
			if math.Abs(g-r) > 0.01 {
				t.Errorf("DotsSymmetricF32WithPool[%d][%d]: expected %v, got %v", i, j, r, g)
			}
		}
	}
}

func TestSymmetricAngularsF64WithPool(t *testing.T) {
	n, depth := 4, 3
	vectors := []numkong.F64{1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 1}

	ref := make([]numkong.F64, n*n)
	if err := numkong.AngularsSymmetricF64(vectors, n, depth, ref); err != nil {
		t.Fatal(err)
	}

	pool := numkong.NewWorkerPool(2)
	defer pool.Close()
	got := make([]numkong.F64, n*n)
	if err := numkong.AngularsSymmetricF64WithPool(vectors, n, depth, got, pool); err != nil {
		t.Fatal(err)
	}

	// Only upper triangle is defined for symmetric operations
	for i := 0; i < n; i++ {
		for j := i; j < n; j++ {
			r, g := ref[i*n+j], got[i*n+j]
			if math.Abs(g-r) > 0.01 {
				t.Errorf("AngularsSymmetricF64WithPool[%d][%d]: expected %v, got %v", i, j, r, g)
			}
		}
	}
}

func TestPoolEdgeCases(t *testing.T) {
	t.Run("rows less than pool size", func(t *testing.T) {
		pool := numkong.NewWorkerPool(8)
		defer pool.Close()
		rows, columns, depth := 2, 2, 3
		a := []numkong.F32{1, 2, 3, 4, 5, 6}
		b := []numkong.F32{7, 8, 9, 10, 11, 12}
		bPacked, err := numkong.NewDotsPackedMatrixF32(b, columns, depth)
		if err != nil {
			t.Fatal(err)
		}

		ref := make([]numkong.F64, rows*columns)
		if err := numkong.DotsPackedF32(a, bPacked, ref, rows); err != nil {
			t.Fatal(err)
		}

		got := make([]numkong.F64, rows*columns)
		if err := bPacked.DotsF32WithPool(a, got, rows, pool); err != nil {
			t.Fatal(err)
		}

		for i := range ref {
			if math.Abs(got[i]-ref[i]) > 1e-6 {
				t.Errorf("[%d]: expected %v, got %v", i, ref[i], got[i])
			}
		}
	})

	t.Run("rows equals 1", func(t *testing.T) {
		pool := numkong.NewWorkerPool(4)
		defer pool.Close()
		rows, columns, depth := 1, 2, 3
		a := []numkong.F32{1, 2, 3}
		b := []numkong.F32{7, 8, 9, 10, 11, 12}
		bPacked, err := numkong.NewDotsPackedMatrixF32(b, columns, depth)
		if err != nil {
			t.Fatal(err)
		}

		ref := make([]numkong.F64, rows*columns)
		if err := numkong.DotsPackedF32(a, bPacked, ref, rows); err != nil {
			t.Fatal(err)
		}

		got := make([]numkong.F64, rows*columns)
		if err := bPacked.DotsF32WithPool(a, got, rows, pool); err != nil {
			t.Fatal(err)
		}

		for i := range ref {
			if math.Abs(got[i]-ref[i]) > 1e-6 {
				t.Errorf("[%d]: expected %v, got %v", i, ref[i], got[i])
			}
		}
	})
}
