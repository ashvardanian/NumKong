// A goroutine pool that splits the packed and symmetric batch kernels into row ranges.
//
// File: golang/matrix.go
// Author: Ash Vardanian
// Date: March 14, 2026

package numkong

// #include "numkong/numkong.h"
import "C"
import (
	"errors"
	"runtime"
	"sync"
)

// WorkerPool runs batch kernels on goroutines pinned to OS threads, each configuring its SIMD state
// once. Create it with [NewWorkerPool], reuse it across calls, and release it with
// [WorkerPool.Close].
type WorkerPool struct {
	tasks   []chan func(configured error)
	done    sync.WaitGroup
	closing sync.Once
}

// NewWorkerPool starts n pinned workers, or GOMAXPROCS workers when n is not positive.
func NewWorkerPool(n int) *WorkerPool {
	if n <= 0 {
		n = runtime.GOMAXPROCS(0)
	}
	p := &WorkerPool{tasks: make([]chan func(error), n)}
	for i := range p.tasks {
		p.tasks[i] = make(chan func(error))
		p.done.Add(1)
		go func(ch chan func(error)) {
			defer p.done.Done()
			runtime.LockOSThread()
			defer runtime.UnlockOSThread()
			enabled, err := CPU().CapabilitiesEnabled()
			if err == nil {
				err = statusError(C.nk_configure_thread_cpu(C.nk_capability_t(enabled)))
			}
			for fn := range ch {
				fn(err)
			}
		}(p.tasks[i])
	}
	return p
}

// Size returns the number of workers in the pool.
func (p *WorkerPool) Size() int { return len(p.tasks) }

// Close stops every worker and waits for it to exit. Closing again does nothing.
func (p *WorkerPool) Close() {
	p.closing.Do(func() {
		for _, ch := range p.tasks {
			close(ch)
		}
	})
	p.done.Wait()
}

// run splits [0, totalRows) across pool workers, blocks until all complete and joins their errors.
func (p *WorkerPool) run(totalRows int, fn func(lo, hi int) error) error {
	workers := min(len(p.tasks), totalRows)
	if workers <= 0 {
		return fn(0, totalRows)
	}
	perWorker := divideRoundUp(totalRows, workers)
	errs := make([]error, workers)
	var wg sync.WaitGroup
	for w := 0; w < workers; w++ {
		lo, hi := w*perWorker, min((w+1)*perWorker, totalRows)
		if lo >= hi {
			break
		}
		wg.Add(1)
		p.tasks[w] <- func(configured error) {
			defer wg.Done()
			errs[w] = configured
			if configured == nil {
				errs[w] = fn(lo, hi)
			}
		}
	}
	wg.Wait()
	return errors.Join(errs...)
}

// divideRoundUp divides rounding up, for tile and thread counts only.
func divideRoundUp(dividend, divisor int) int { return (dividend + divisor - 1) / divisor }

// region DotsPackedMatrix WithPool methods

// DotsF64WithPool splits the input rows of [DotsPackedF64] across pool. For columns and depth from
// [DotsPackedMatrix.Shape], a holds at least rows * depth values and c holds at least rows *
// columns values. Each worker writes a disjoint range of rows.
func (pm DotsPackedMatrix) DotsF64WithPool(a []F64, c []F64, rows int, pool *WorkerPool) error {
	columns, depth, err := pm.checkedShape(C.nk_f64_k, rows, len(a), len(c))
	if err != nil || rows == 0 {
		return err
	}
	return pool.run(rows, func(lo, hi int) error {
		return DotsPackedF64(a[lo*depth:hi*depth], pm, c[lo*columns:hi*columns], hi-lo)
	})
}

// DotsF32WithPool splits the input rows of [DotsPackedF32] across pool. For columns and depth from
// [DotsPackedMatrix.Shape], a holds at least rows * depth values and c holds at least rows *
// columns values. Each worker writes a disjoint range of rows.
func (pm DotsPackedMatrix) DotsF32WithPool(a []F32, c []F64, rows int, pool *WorkerPool) error {
	columns, depth, err := pm.checkedShape(C.nk_f32_k, rows, len(a), len(c))
	if err != nil || rows == 0 {
		return err
	}
	return pool.run(rows, func(lo, hi int) error {
		return DotsPackedF32(a[lo*depth:hi*depth], pm, c[lo*columns:hi*columns], hi-lo)
	})
}

// DotsI8WithPool splits the input rows of [DotsPackedI8] across pool. For columns and depth from
// [DotsPackedMatrix.Shape], a holds at least rows * depth values and c holds at least rows *
// columns values. Each worker writes a disjoint range of rows.
func (pm DotsPackedMatrix) DotsI8WithPool(a []I8, c []I32, rows int, pool *WorkerPool) error {
	columns, depth, err := pm.checkedShape(C.nk_i8_k, rows, len(a), len(c))
	if err != nil || rows == 0 {
		return err
	}
	return pool.run(rows, func(lo, hi int) error {
		return DotsPackedI8(a[lo*depth:hi*depth], pm, c[lo*columns:hi*columns], hi-lo)
	})
}

// DotsU8WithPool splits the input rows of [DotsPackedU8] across pool. For columns and depth from
// [DotsPackedMatrix.Shape], a holds at least rows * depth values and c holds at least rows *
// columns values. Each worker writes a disjoint range of rows.
func (pm DotsPackedMatrix) DotsU8WithPool(a []U8, c []U32, rows int, pool *WorkerPool) error {
	columns, depth, err := pm.checkedShape(C.nk_u8_k, rows, len(a), len(c))
	if err != nil || rows == 0 {
		return err
	}
	return pool.run(rows, func(lo, hi int) error {
		return DotsPackedU8(a[lo*depth:hi*depth], pm, c[lo*columns:hi*columns], hi-lo)
	})
}

// AngularsF64WithPool splits the input rows of [AngularsPackedF64] across pool. For columns and
// depth from [DotsPackedMatrix.Shape], a holds at least rows * depth values and c holds at least
// rows * columns values. Each worker writes a disjoint range of rows.
func (pm DotsPackedMatrix) AngularsF64WithPool(a []F64, c []F64, rows int, pool *WorkerPool) error {
	columns, depth, err := pm.checkedShape(C.nk_f64_k, rows, len(a), len(c))
	if err != nil || rows == 0 {
		return err
	}
	return pool.run(rows, func(lo, hi int) error {
		return AngularsPackedF64(a[lo*depth:hi*depth], pm, c[lo*columns:hi*columns], hi-lo)
	})
}

// AngularsF32WithPool splits the input rows of [AngularsPackedF32] across pool. For columns and
// depth from [DotsPackedMatrix.Shape], a holds at least rows * depth values and c holds at least
// rows * columns values. Each worker writes a disjoint range of rows.
func (pm DotsPackedMatrix) AngularsF32WithPool(a []F32, c []F64, rows int, pool *WorkerPool) error {
	columns, depth, err := pm.checkedShape(C.nk_f32_k, rows, len(a), len(c))
	if err != nil || rows == 0 {
		return err
	}
	return pool.run(rows, func(lo, hi int) error {
		return AngularsPackedF32(a[lo*depth:hi*depth], pm, c[lo*columns:hi*columns], hi-lo)
	})
}

// AngularsI8WithPool splits the input rows of [AngularsPackedI8] across pool. For columns and depth
// from [DotsPackedMatrix.Shape], a holds at least rows * depth values and c holds at least rows *
// columns values. Each worker writes a disjoint range of rows.
func (pm DotsPackedMatrix) AngularsI8WithPool(a []I8, c []F32, rows int, pool *WorkerPool) error {
	columns, depth, err := pm.checkedShape(C.nk_i8_k, rows, len(a), len(c))
	if err != nil || rows == 0 {
		return err
	}
	return pool.run(rows, func(lo, hi int) error {
		return AngularsPackedI8(a[lo*depth:hi*depth], pm, c[lo*columns:hi*columns], hi-lo)
	})
}

// AngularsU8WithPool splits the input rows of [AngularsPackedU8] across pool. For columns and depth
// from [DotsPackedMatrix.Shape], a holds at least rows * depth values and c holds at least rows *
// columns values. Each worker writes a disjoint range of rows.
func (pm DotsPackedMatrix) AngularsU8WithPool(a []U8, c []F32, rows int, pool *WorkerPool) error {
	columns, depth, err := pm.checkedShape(C.nk_u8_k, rows, len(a), len(c))
	if err != nil || rows == 0 {
		return err
	}
	return pool.run(rows, func(lo, hi int) error {
		return AngularsPackedU8(a[lo*depth:hi*depth], pm, c[lo*columns:hi*columns], hi-lo)
	})
}

// EuclideansF64WithPool splits the input rows of [EuclideansPackedF64] across pool. For columns and
// depth from [DotsPackedMatrix.Shape], a holds at least rows * depth values and c holds at least
// rows * columns values. Each worker writes a disjoint range of rows.
func (pm DotsPackedMatrix) EuclideansF64WithPool(a []F64, c []F64, rows int, pool *WorkerPool) error {
	columns, depth, err := pm.checkedShape(C.nk_f64_k, rows, len(a), len(c))
	if err != nil || rows == 0 {
		return err
	}
	return pool.run(rows, func(lo, hi int) error {
		return EuclideansPackedF64(a[lo*depth:hi*depth], pm, c[lo*columns:hi*columns], hi-lo)
	})
}

// EuclideansF32WithPool splits the input rows of [EuclideansPackedF32] across pool. For columns and
// depth from [DotsPackedMatrix.Shape], a holds at least rows * depth values and c holds at least
// rows * columns values. Each worker writes a disjoint range of rows.
func (pm DotsPackedMatrix) EuclideansF32WithPool(a []F32, c []F64, rows int, pool *WorkerPool) error {
	columns, depth, err := pm.checkedShape(C.nk_f32_k, rows, len(a), len(c))
	if err != nil || rows == 0 {
		return err
	}
	return pool.run(rows, func(lo, hi int) error {
		return EuclideansPackedF32(a[lo*depth:hi*depth], pm, c[lo*columns:hi*columns], hi-lo)
	})
}

// EuclideansI8WithPool splits the input rows of [EuclideansPackedI8] across pool. For columns and
// depth from [DotsPackedMatrix.Shape], a holds at least rows * depth values and c holds at least
// rows * columns values. Each worker writes a disjoint range of rows.
func (pm DotsPackedMatrix) EuclideansI8WithPool(a []I8, c []F32, rows int, pool *WorkerPool) error {
	columns, depth, err := pm.checkedShape(C.nk_i8_k, rows, len(a), len(c))
	if err != nil || rows == 0 {
		return err
	}
	return pool.run(rows, func(lo, hi int) error {
		return EuclideansPackedI8(a[lo*depth:hi*depth], pm, c[lo*columns:hi*columns], hi-lo)
	})
}

// EuclideansU8WithPool splits the input rows of [EuclideansPackedU8] across pool. For columns and
// depth from [DotsPackedMatrix.Shape], a holds at least rows * depth values and c holds at least
// rows * columns values. Each worker writes a disjoint range of rows.
func (pm DotsPackedMatrix) EuclideansU8WithPool(a []U8, c []F32, rows int, pool *WorkerPool) error {
	columns, depth, err := pm.checkedShape(C.nk_u8_k, rows, len(a), len(c))
	if err != nil || rows == 0 {
		return err
	}
	return pool.run(rows, func(lo, hi int) error {
		return EuclideansPackedU8(a[lo*depth:hi*depth], pm, c[lo*columns:hi*columns], hi-lo)
	})
}

// HammingsU1WithPool splits the input rows of [HammingsPackedU1] across pool. For columns and depth
// from [DotsPackedMatrix.Shape], vectors holds at least rows * (depth / 8) bytes and c holds at
// least rows * columns values. Each worker writes a disjoint range of rows.
func (pm DotsPackedMatrix) HammingsU1WithPool(vectors []U1x8, c []U32, rows int, pool *WorkerPool) error {
	columns, depth, err := pm.checkedShape(C.nk_u1_k, rows, len(vectors), len(c))
	if err != nil || rows == 0 {
		return err
	}
	bytesPerVec := depth / int(C.nk_dimensions_per_value(C.nk_u1_k))
	return pool.run(rows, func(lo, hi int) error {
		return HammingsPackedU1(vectors[lo*bytesPerVec:hi*bytesPerVec], pm, c[lo*columns:hi*columns], hi-lo)
	})
}

// JaccardsU1WithPool splits the input rows of [JaccardsPackedU1] across pool. For columns and depth
// from [DotsPackedMatrix.Shape], vectors holds at least rows * (depth / 8) bytes and c holds at
// least rows * columns values. Each worker writes a disjoint range of rows.
func (pm DotsPackedMatrix) JaccardsU1WithPool(vectors []U1x8, c []F32, rows int, pool *WorkerPool) error {
	columns, depth, err := pm.checkedShape(C.nk_u1_k, rows, len(vectors), len(c))
	if err != nil || rows == 0 {
		return err
	}
	bytesPerVec := depth / int(C.nk_dimensions_per_value(C.nk_u1_k))
	return pool.run(rows, func(lo, hi int) error {
		return JaccardsPackedU1(vectors[lo*bytesPerVec:hi*bytesPerVec], pm, c[lo*columns:hi*columns], hi-lo)
	})
}

// endregion

// region Symmetric WithPool functions

// DotsSymmetricF64WithPool is [DotsSymmetricF64] with the vectorCount rows split across pool, the
// vectors stored row-major; only entries with row <= column are written into result, which holds at
// least vectorCount * vectorCount entries.
func DotsSymmetricF64WithPool(vectors []F64, vectorCount, depth int, result []F64, pool *WorkerPool) error {
	if err := checkRows(C.nk_f64_k, vectorCount, depth, vectorCount, len(vectors), len(result)); err != nil || vectorCount == 0 {
		return err
	}
	return pool.run(vectorCount, func(lo, hi int) error {
		return dotsSymmetricF64(vectors, vectorCount, depth, result, lo, hi)
	})
}

// DotsSymmetricF32WithPool is [DotsSymmetricF32] with the vectorCount rows split across pool, the
// vectors stored row-major; only entries with row <= column are written into result, which holds at
// least vectorCount * vectorCount entries.
func DotsSymmetricF32WithPool(vectors []F32, vectorCount, depth int, result []F64, pool *WorkerPool) error {
	if err := checkRows(C.nk_f32_k, vectorCount, depth, vectorCount, len(vectors), len(result)); err != nil || vectorCount == 0 {
		return err
	}
	return pool.run(vectorCount, func(lo, hi int) error {
		return dotsSymmetricF32(vectors, vectorCount, depth, result, lo, hi)
	})
}

// DotsSymmetricI8WithPool is [DotsSymmetricI8] with the vectorCount rows split across pool, the
// vectors stored row-major; only entries with row <= column are written into result, which holds at
// least vectorCount * vectorCount entries.
func DotsSymmetricI8WithPool(vectors []I8, vectorCount, depth int, result []I32, pool *WorkerPool) error {
	if err := checkRows(C.nk_i8_k, vectorCount, depth, vectorCount, len(vectors), len(result)); err != nil || vectorCount == 0 {
		return err
	}
	return pool.run(vectorCount, func(lo, hi int) error {
		return dotsSymmetricI8(vectors, vectorCount, depth, result, lo, hi)
	})
}

// DotsSymmetricU8WithPool is [DotsSymmetricU8] with the vectorCount rows split across pool, the
// vectors stored row-major; only entries with row <= column are written into result, which holds at
// least vectorCount * vectorCount entries.
func DotsSymmetricU8WithPool(vectors []U8, vectorCount, depth int, result []U32, pool *WorkerPool) error {
	if err := checkRows(C.nk_u8_k, vectorCount, depth, vectorCount, len(vectors), len(result)); err != nil || vectorCount == 0 {
		return err
	}
	return pool.run(vectorCount, func(lo, hi int) error {
		return dotsSymmetricU8(vectors, vectorCount, depth, result, lo, hi)
	})
}

// AngularsSymmetricF64WithPool is [AngularsSymmetricF64] with the vectorCount rows split across
// pool, the vectors stored row-major; only entries with row <= column are written into result,
// which holds at least vectorCount * vectorCount entries.
func AngularsSymmetricF64WithPool(vectors []F64, vectorCount, depth int, result []F64, pool *WorkerPool) error {
	if err := checkRows(C.nk_f64_k, vectorCount, depth, vectorCount, len(vectors), len(result)); err != nil || vectorCount == 0 {
		return err
	}
	return pool.run(vectorCount, func(lo, hi int) error {
		return angularsSymmetricF64(vectors, vectorCount, depth, result, lo, hi)
	})
}

// AngularsSymmetricF32WithPool is [AngularsSymmetricF32] with the vectorCount rows split across
// pool, the vectors stored row-major; only entries with row <= column are written into result,
// which holds at least vectorCount * vectorCount entries.
func AngularsSymmetricF32WithPool(vectors []F32, vectorCount, depth int, result []F64, pool *WorkerPool) error {
	if err := checkRows(C.nk_f32_k, vectorCount, depth, vectorCount, len(vectors), len(result)); err != nil || vectorCount == 0 {
		return err
	}
	return pool.run(vectorCount, func(lo, hi int) error {
		return angularsSymmetricF32(vectors, vectorCount, depth, result, lo, hi)
	})
}

// AngularsSymmetricI8WithPool is [AngularsSymmetricI8] with the vectorCount rows split across pool,
// the vectors stored row-major; only entries with row <= column are written into result, which
// holds at least vectorCount * vectorCount entries.
func AngularsSymmetricI8WithPool(vectors []I8, vectorCount, depth int, result []F32, pool *WorkerPool) error {
	if err := checkRows(C.nk_i8_k, vectorCount, depth, vectorCount, len(vectors), len(result)); err != nil || vectorCount == 0 {
		return err
	}
	return pool.run(vectorCount, func(lo, hi int) error {
		return angularsSymmetricI8(vectors, vectorCount, depth, result, lo, hi)
	})
}

// AngularsSymmetricU8WithPool is [AngularsSymmetricU8] with the vectorCount rows split across pool,
// the vectors stored row-major; only entries with row <= column are written into result, which
// holds at least vectorCount * vectorCount entries.
func AngularsSymmetricU8WithPool(vectors []U8, vectorCount, depth int, result []F32, pool *WorkerPool) error {
	if err := checkRows(C.nk_u8_k, vectorCount, depth, vectorCount, len(vectors), len(result)); err != nil || vectorCount == 0 {
		return err
	}
	return pool.run(vectorCount, func(lo, hi int) error {
		return angularsSymmetricU8(vectors, vectorCount, depth, result, lo, hi)
	})
}

// EuclideansSymmetricF64WithPool is [EuclideansSymmetricF64] with the vectorCount rows split across
// pool, the vectors stored row-major; only entries with row <= column are written into result,
// which holds at least vectorCount * vectorCount entries.
func EuclideansSymmetricF64WithPool(vectors []F64, vectorCount, depth int, result []F64, pool *WorkerPool) error {
	if err := checkRows(C.nk_f64_k, vectorCount, depth, vectorCount, len(vectors), len(result)); err != nil || vectorCount == 0 {
		return err
	}
	return pool.run(vectorCount, func(lo, hi int) error {
		return euclideansSymmetricF64(vectors, vectorCount, depth, result, lo, hi)
	})
}

// EuclideansSymmetricF32WithPool is [EuclideansSymmetricF32] with the vectorCount rows split across
// pool, the vectors stored row-major; only entries with row <= column are written into result,
// which holds at least vectorCount * vectorCount entries.
func EuclideansSymmetricF32WithPool(vectors []F32, vectorCount, depth int, result []F64, pool *WorkerPool) error {
	if err := checkRows(C.nk_f32_k, vectorCount, depth, vectorCount, len(vectors), len(result)); err != nil || vectorCount == 0 {
		return err
	}
	return pool.run(vectorCount, func(lo, hi int) error {
		return euclideansSymmetricF32(vectors, vectorCount, depth, result, lo, hi)
	})
}

// EuclideansSymmetricI8WithPool is [EuclideansSymmetricI8] with the vectorCount rows split across
// pool, the vectors stored row-major; only entries with row <= column are written into result,
// which holds at least vectorCount * vectorCount entries.
func EuclideansSymmetricI8WithPool(vectors []I8, vectorCount, depth int, result []F32, pool *WorkerPool) error {
	if err := checkRows(C.nk_i8_k, vectorCount, depth, vectorCount, len(vectors), len(result)); err != nil || vectorCount == 0 {
		return err
	}
	return pool.run(vectorCount, func(lo, hi int) error {
		return euclideansSymmetricI8(vectors, vectorCount, depth, result, lo, hi)
	})
}

// EuclideansSymmetricU8WithPool is [EuclideansSymmetricU8] with the vectorCount rows split across
// pool, the vectors stored row-major; only entries with row <= column are written into result,
// which holds at least vectorCount * vectorCount entries.
func EuclideansSymmetricU8WithPool(vectors []U8, vectorCount, depth int, result []F32, pool *WorkerPool) error {
	if err := checkRows(C.nk_u8_k, vectorCount, depth, vectorCount, len(vectors), len(result)); err != nil || vectorCount == 0 {
		return err
	}
	return pool.run(vectorCount, func(lo, hi int) error {
		return euclideansSymmetricU8(vectors, vectorCount, depth, result, lo, hi)
	})
}

// HammingsSymmetricU1WithPool is [HammingsSymmetricU1] with the vectorCount rows split across pool.
// The depth is a multiple of 8, and only entries with row <= column are written into result, which
// holds at least vectorCount * vectorCount entries.
func HammingsSymmetricU1WithPool(vectors []U1x8, vectorCount, depth int, result []U32, pool *WorkerPool) error {
	if err := checkRows(C.nk_u1_k, vectorCount, depth, vectorCount, len(vectors), len(result)); err != nil || vectorCount == 0 {
		return err
	}
	return pool.run(vectorCount, func(lo, hi int) error {
		return hammingsSymmetricU1(vectors, vectorCount, depth, result, lo, hi)
	})
}

// JaccardsSymmetricU1WithPool is [JaccardsSymmetricU1] with the vectorCount rows split across pool.
// The depth is a multiple of 8, and only entries with row <= column are written into result, which
// holds at least vectorCount * vectorCount entries.
func JaccardsSymmetricU1WithPool(vectors []U1x8, vectorCount, depth int, result []F32, pool *WorkerPool) error {
	if err := checkRows(C.nk_u1_k, vectorCount, depth, vectorCount, len(vectors), len(result)); err != nil || vectorCount == 0 {
		return err
	}
	return pool.run(vectorCount, func(lo, hi int) error {
		return jaccardsSymmetricU1(vectors, vectorCount, depth, result, lo, hi)
	})
}

// endregion
