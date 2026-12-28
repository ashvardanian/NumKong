// Package numkong provides SIMD-accelerated similarity measures and numeric kernels.
//
// # Operations
//
//   - Dot products: [DotF64], [DotF32], [DotI8], [DotU8]
//   - Angular distances: [AngularF64], [AngularF32], [AngularF16], [AngularBF16], [AngularI8],
//     [AngularU8]
//   - Euclidean distances: [EuclideanF64], [EuclideanF32], [EuclideanF16], [EuclideanBF16],
//     [EuclideanI8], [EuclideanU8]
//   - Squared Euclidean: [SqEuclideanF64], [SqEuclideanF32], [SqEuclideanF16], [SqEuclideanBF16],
//     [SqEuclideanI8], [SqEuclideanU8], [SqEuclideanU1]
//   - Set similarities: [HammingU8], [HammingU1], [JaccardU1], [JaccardU16], [JaccardU32]
//   - Divergences: [KullbackLeiblerF64], [KullbackLeiblerF32], [JensenShannonF64],
//     [JensenShannonF32]
//   - Geospatial distances: [HaversinesPackedF64], [VincentysPackedF64] over a
//     [HaversinesPackedMatrix] or a [VincentysPackedMatrix]
//
// # Batch Operations
//
// Packed kernels take a right-hand side packed once into a [DotsPackedMatrix]:
//
//   - Packed dot products: [DotsPackedF64], [DotsPackedF32], [DotsPackedI8], [DotsPackedU8]
//   - Packed angular: [AngularsPackedF64], [AngularsPackedF32], [AngularsPackedI8],
//     [AngularsPackedU8]
//   - Packed Euclidean: [EuclideansPackedF64], [EuclideansPackedF32], [EuclideansPackedI8],
//     [EuclideansPackedU8]
//   - Packed binary distances: [HammingsPackedU1], [JaccardsPackedU1]
//   - Packed gradients: [DotsPackedGradientsBF16], [DotsPackedGradientsF16] over a
//     [NewDotsPackedMatrixTransposedBF16] or [NewDotsPackedMatrixTransposedF16] pack
//   - Late interaction: [MaxSimF32] over a [MaxSimPackedMatrix]
//
// Symmetric kernels compare every pair within one set and write only the upper triangle.
//
//   - Symmetric dot: [DotsSymmetricF64], [DotsSymmetricF32], [DotsSymmetricI8], [DotsSymmetricU8]
//   - Symmetric angular: [AngularsSymmetricF64], [AngularsSymmetricF32], [AngularsSymmetricI8],
//     [AngularsSymmetricU8]
//   - Symmetric Euclidean: [EuclideansSymmetricF64], [EuclideansSymmetricF32],
//     [EuclideansSymmetricI8], [EuclideansSymmetricU8]
//   - Symmetric binary distances: [HammingsSymmetricU1], [JaccardsSymmetricU1]
//
// # Output Types
//
// Outputs are widened to prevent overflow: float32 inputs produce float64, int8 inputs produce
// int32 or float32, and uint8 inputs produce uint32 or float32.
//
// # Binary Vectors
//
// Binary vectors pack 8 dimensions per byte, least significant bit first. [DimensionsPerValue] and
// [DimensionsToValues] convert a dimension count into stored values for a dtype name such as "u1".
//
// # Threads
//
// [Device.ConfigureThread] pins the goroutine to an OS thread and configures its SIMD state. A
// [WorkerPool] keeps such threads alive, and the WithPool variants split a batch across them.
//
// # Errors
//
// Every kernel returns an error for mismatched or short slices, zero-sized packs and kernel
// failures. Scalar functions return zero for empty inputs.
//
// File: golang/numkong.go
// Author: Ash Vardanian
// Date: October 19, 2023
package numkong

// #cgo CFLAGS: -O3 -I${SRCDIR}/../c -I${SRCDIR}/../include
// #cgo LDFLAGS: -L${SRCDIR} -lnumkong_static
import "C"
