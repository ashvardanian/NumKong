/**
 *  @file swift/Scalar.swift
 *  @author Ash Vardanian
 *  @date March 14, 2026
 *  @brief Protocols for scalar dot, angular, and Euclidean distance operations.
 */

import NumKongC

// MARK: - Spatial Protocols

/// A type that can compute SIMD-accelerated dot products with output type widening.
public protocol Dot {
    /// The type the dot product is returned in, at least as wide as `Self`.
    associatedtype DotOutput
    /// Computes the dot product of two vectors.
    ///
    /// - Parameters:
    ///   - a: The first vector.
    ///   - b: The second vector, as long as `a`.
    /// - Returns: The dot product.
    /// - Throws: ``Error``, with ``Status/unexpectedDimensions`` when the sequences are empty or
    ///   differ in length.
    static func dot<A, B>(_ a: A, _ b: B) throws(Error) -> DotOutput
    where A: Sequence, B: Sequence, A.Element == Self, B.Element == Self
}

/// A type that can compute SIMD-accelerated angular distances, also known as cosine distances.
public protocol Angular {
    /// The type the angular distance is returned in.
    associatedtype AngularOutput
    /// Computes the angular distance between two vectors.
    ///
    /// - Parameters:
    ///   - a: The first vector.
    ///   - b: The second vector, as long as `a`.
    /// - Returns: The angular distance.
    /// - Throws: ``Error``, with ``Status/unexpectedDimensions`` when the sequences are empty or
    ///   differ in length.
    static func angular<A, B>(_ a: A, _ b: B) throws(Error) -> AngularOutput
    where A: Sequence, B: Sequence, A.Element == Self, B.Element == Self
}

/// A type that can compute SIMD-accelerated squared Euclidean distances.
public protocol SqEuclidean {
    /// The type the squared Euclidean distance is returned in.
    associatedtype SqEuclideanOutput
    /// Computes the squared Euclidean distance between two vectors.
    ///
    /// - Parameters:
    ///   - a: The first vector.
    ///   - b: The second vector, as long as `a`.
    /// - Returns: The squared Euclidean distance.
    /// - Throws: ``Error``, with ``Status/unexpectedDimensions`` when the sequences are empty or
    ///   differ in length.
    static func sqeuclidean<A, B>(_ a: A, _ b: B) throws(Error) -> SqEuclideanOutput
    where A: Sequence, B: Sequence, A.Element == Self, B.Element == Self
}

/// A type that can compute SIMD-accelerated Euclidean distances.
public protocol Euclidean {
    /// The type the Euclidean distance is returned in.
    associatedtype EuclideanOutput
    /// Computes the Euclidean distance between two vectors.
    ///
    /// - Parameters:
    ///   - a: The first vector.
    ///   - b: The second vector, as long as `a`.
    /// - Returns: The Euclidean distance.
    /// - Throws: ``Error``, with ``Status/unexpectedDimensions`` when the sequences are empty or
    ///   differ in length.
    static func euclidean<A, B>(_ a: A, _ b: B) throws(Error) -> EuclideanOutput
    where A: Sequence, B: Sequence, A.Element == Self, B.Element == Self
}

/// Convenience alias for types supporting all four spatial distance metrics.
public typealias SpatialSimilarity = Dot & Angular & Euclidean & SqEuclidean

// MARK: - Floating-Point Scalars

extension F64: Dot {
    public typealias DotOutput = F64

    @inlinable @inline(__always)
    public static func dot<A, B>(_ a: A, _ b: B) throws(Error) -> F64
    where A: Sequence, B: Sequence, A.Element == F64, B.Element == F64 {
        try _nkWithDensePair(a, b) { (ap, bp, n) throws(Error) in
            var result: F64 = 0
            try _nkCheck(nk_dot_f64_best(ap, bp, nk_size_t(n), &result, Capability.cpus.native, nil))
            return result
        }
    }
}

extension F64: Angular {
    public typealias AngularOutput = F64

    @inlinable @inline(__always)
    public static func angular<A, B>(_ a: A, _ b: B) throws(Error) -> F64
    where A: Sequence, B: Sequence, A.Element == F64, B.Element == F64 {
        try _nkWithDensePair(a, b) { (ap, bp, n) throws(Error) in
            var result: F64 = 0
            try _nkCheck(nk_angular_f64_best(ap, bp, nk_size_t(n), &result, Capability.cpus.native, nil))
            return result
        }
    }
}

extension F64: Euclidean {
    public typealias EuclideanOutput = F64

    @inlinable @inline(__always)
    public static func euclidean<A, B>(_ a: A, _ b: B) throws(Error) -> F64
    where A: Sequence, B: Sequence, A.Element == F64, B.Element == F64 {
        try _nkWithDensePair(a, b) { (ap, bp, n) throws(Error) in
            var result: F64 = 0
            try _nkCheck(nk_euclidean_f64_best(ap, bp, nk_size_t(n), &result, Capability.cpus.native, nil))
            return result
        }
    }
}

extension F64: SqEuclidean {
    public typealias SqEuclideanOutput = F64

    @inlinable @inline(__always)
    public static func sqeuclidean<A, B>(_ a: A, _ b: B) throws(Error) -> F64
    where A: Sequence, B: Sequence, A.Element == F64, B.Element == F64 {
        try _nkWithDensePair(a, b) { (ap, bp, n) throws(Error) in
            var result: F64 = 0
            try _nkCheck(nk_sqeuclidean_f64_best(ap, bp, nk_size_t(n), &result, Capability.cpus.native, nil))
            return result
        }
    }
}

extension F32: Dot {
    public typealias DotOutput = F64

    @inlinable @inline(__always)
    public static func dot<A, B>(_ a: A, _ b: B) throws(Error) -> F64
    where A: Sequence, B: Sequence, A.Element == F32, B.Element == F32 {
        try _nkWithDensePair(a, b) { (ap, bp, n) throws(Error) in
            var result: F64 = 0
            try _nkCheck(nk_dot_f32_best(ap, bp, nk_size_t(n), &result, Capability.cpus.native, nil))
            return result
        }
    }
}

extension F32: Angular {
    public typealias AngularOutput = F64

    @inlinable @inline(__always)
    public static func angular<A, B>(_ a: A, _ b: B) throws(Error) -> F64
    where A: Sequence, B: Sequence, A.Element == F32, B.Element == F32 {
        try _nkWithDensePair(a, b) { (ap, bp, n) throws(Error) in
            var result: F64 = 0
            try _nkCheck(nk_angular_f32_best(ap, bp, nk_size_t(n), &result, Capability.cpus.native, nil))
            return result
        }
    }
}

extension F32: Euclidean {
    public typealias EuclideanOutput = F64

    @inlinable @inline(__always)
    public static func euclidean<A, B>(_ a: A, _ b: B) throws(Error) -> F64
    where A: Sequence, B: Sequence, A.Element == F32, B.Element == F32 {
        try _nkWithDensePair(a, b) { (ap, bp, n) throws(Error) in
            var result: F64 = 0
            try _nkCheck(nk_euclidean_f32_best(ap, bp, nk_size_t(n), &result, Capability.cpus.native, nil))
            return result
        }
    }
}

extension F32: SqEuclidean {
    public typealias SqEuclideanOutput = F64

    @inlinable @inline(__always)
    public static func sqeuclidean<A, B>(_ a: A, _ b: B) throws(Error) -> F64
    where A: Sequence, B: Sequence, A.Element == F32, B.Element == F32 {
        try _nkWithDensePair(a, b) { (ap, bp, n) throws(Error) in
            var result: F64 = 0
            try _nkCheck(nk_sqeuclidean_f32_best(ap, bp, nk_size_t(n), &result, Capability.cpus.native, nil))
            return result
        }
    }
}

extension BF16: Dot {
    public typealias DotOutput = F32

    @inlinable @inline(__always)
    public static func dot<A, B>(_ a: A, _ b: B) throws(Error) -> F32
    where A: Sequence, B: Sequence, A.Element == BF16, B.Element == BF16 {
        try _nkWithDensePairRebound(a, b, to: nk_bf16_t.self) { (ap, bp, n) throws(Error) in
            var result: F32 = 0
            try _nkCheck(nk_dot_bf16_best(ap, bp, nk_size_t(n), &result, Capability.cpus.native, nil))
            return result
        }
    }
}

extension BF16: Angular {
    public typealias AngularOutput = F32

    @inlinable @inline(__always)
    public static func angular<A, B>(_ a: A, _ b: B) throws(Error) -> F32
    where A: Sequence, B: Sequence, A.Element == BF16, B.Element == BF16 {
        try _nkWithDensePairRebound(a, b, to: nk_bf16_t.self) { (ap, bp, n) throws(Error) in
            var result: F32 = 0
            try _nkCheck(nk_angular_bf16_best(ap, bp, nk_size_t(n), &result, Capability.cpus.native, nil))
            return result
        }
    }
}

extension BF16: Euclidean {
    public typealias EuclideanOutput = F32

    @inlinable @inline(__always)
    public static func euclidean<A, B>(_ a: A, _ b: B) throws(Error) -> F32
    where A: Sequence, B: Sequence, A.Element == BF16, B.Element == BF16 {
        try _nkWithDensePairRebound(a, b, to: nk_bf16_t.self) { (ap, bp, n) throws(Error) in
            var result: F32 = 0
            try _nkCheck(nk_euclidean_bf16_best(ap, bp, nk_size_t(n), &result, Capability.cpus.native, nil))
            return result
        }
    }
}

extension BF16: SqEuclidean {
    public typealias SqEuclideanOutput = F32

    @inlinable @inline(__always)
    public static func sqeuclidean<A, B>(_ a: A, _ b: B) throws(Error) -> F32
    where A: Sequence, B: Sequence, A.Element == BF16, B.Element == BF16 {
        try _nkWithDensePairRebound(a, b, to: nk_bf16_t.self) { (ap, bp, n) throws(Error) in
            var result: F32 = 0
            try _nkCheck(nk_sqeuclidean_bf16_best(ap, bp, nk_size_t(n), &result, Capability.cpus.native, nil))
            return result
        }
    }
}

// F16 is a type-level absence on Intel macOS and Mac Catalyst only — the compiler rejects it
// before @available applies, so the guard is compile-time. Linux, Windows and the Intel iOS
// simulator all have it. See: https://github.com/unum-cloud/USearch/pull/739
#if !((os(macOS) || targetEnvironment(macCatalyst)) && arch(x86_64))
extension F16: Dot {
    public typealias DotOutput = F32

    @inlinable @inline(__always)
    public static func dot<A, B>(_ a: A, _ b: B) throws(Error) -> F32
    where A: Sequence, B: Sequence, A.Element == F16, B.Element == F16 {
        try _nkWithDensePair(a, b) { (ap, bp, n) throws(Error) in
            let aPtr = UnsafeRawPointer(ap).assumingMemoryBound(to: nk_f16_t.self)
            let bPtr = UnsafeRawPointer(bp).assumingMemoryBound(to: nk_f16_t.self)
            var result: F32 = 0
            try _nkCheck(nk_dot_f16_best(aPtr, bPtr, nk_size_t(n), &result, Capability.cpus.native, nil))
            return result
        }
    }
}

extension F16: Angular {
    public typealias AngularOutput = F32

    @inlinable @inline(__always)
    public static func angular<A, B>(_ a: A, _ b: B) throws(Error) -> F32
    where A: Sequence, B: Sequence, A.Element == F16, B.Element == F16 {
        try _nkWithDensePair(a, b) { (ap, bp, n) throws(Error) in
            let aPtr = UnsafeRawPointer(ap).assumingMemoryBound(to: nk_f16_t.self)
            let bPtr = UnsafeRawPointer(bp).assumingMemoryBound(to: nk_f16_t.self)
            var result: F32 = 0
            try _nkCheck(nk_angular_f16_best(aPtr, bPtr, nk_size_t(n), &result, Capability.cpus.native, nil))
            return result
        }
    }
}

extension F16: Euclidean {
    public typealias EuclideanOutput = F32

    @inlinable @inline(__always)
    public static func euclidean<A, B>(_ a: A, _ b: B) throws(Error) -> F32
    where A: Sequence, B: Sequence, A.Element == F16, B.Element == F16 {
        try _nkWithDensePair(a, b) { (ap, bp, n) throws(Error) in
            let aPtr = UnsafeRawPointer(ap).assumingMemoryBound(to: nk_f16_t.self)
            let bPtr = UnsafeRawPointer(bp).assumingMemoryBound(to: nk_f16_t.self)
            var result: F32 = 0
            try _nkCheck(nk_euclidean_f16_best(aPtr, bPtr, nk_size_t(n), &result, Capability.cpus.native, nil))
            return result
        }
    }
}

extension F16: SqEuclidean {
    public typealias SqEuclideanOutput = F32

    @inlinable @inline(__always)
    public static func sqeuclidean<A, B>(_ a: A, _ b: B) throws(Error) -> F32
    where A: Sequence, B: Sequence, A.Element == F16, B.Element == F16 {
        try _nkWithDensePair(a, b) { (ap, bp, n) throws(Error) in
            let aPtr = UnsafeRawPointer(ap).assumingMemoryBound(to: nk_f16_t.self)
            let bPtr = UnsafeRawPointer(bp).assumingMemoryBound(to: nk_f16_t.self)
            var result: F32 = 0
            try _nkCheck(nk_sqeuclidean_f16_best(aPtr, bPtr, nk_size_t(n), &result, Capability.cpus.native, nil))
            return result
        }
    }
}
#endif  // F16

extension E5M2: Dot {
    public typealias DotOutput = F32

    @inlinable @inline(__always)
    public static func dot<A, B>(_ a: A, _ b: B) throws(Error) -> F32
    where A: Sequence, B: Sequence, A.Element == E5M2, B.Element == E5M2 {
        try _nkWithDensePairRebound(a, b, to: nk_e5m2_t.self) { (ap, bp, n) throws(Error) in
            var result: F32 = 0
            try _nkCheck(nk_dot_e5m2_best(ap, bp, nk_size_t(n), &result, Capability.cpus.native, nil))
            return result
        }
    }
}

extension E5M2: Angular {
    public typealias AngularOutput = F32

    @inlinable @inline(__always)
    public static func angular<A, B>(_ a: A, _ b: B) throws(Error) -> F32
    where A: Sequence, B: Sequence, A.Element == E5M2, B.Element == E5M2 {
        try _nkWithDensePairRebound(a, b, to: nk_e5m2_t.self) { (ap, bp, n) throws(Error) in
            var result: F32 = 0
            try _nkCheck(nk_angular_e5m2_best(ap, bp, nk_size_t(n), &result, Capability.cpus.native, nil))
            return result
        }
    }
}

extension E5M2: Euclidean {
    public typealias EuclideanOutput = F32

    @inlinable @inline(__always)
    public static func euclidean<A, B>(_ a: A, _ b: B) throws(Error) -> F32
    where A: Sequence, B: Sequence, A.Element == E5M2, B.Element == E5M2 {
        try _nkWithDensePairRebound(a, b, to: nk_e5m2_t.self) { (ap, bp, n) throws(Error) in
            var result: F32 = 0
            try _nkCheck(nk_euclidean_e5m2_best(ap, bp, nk_size_t(n), &result, Capability.cpus.native, nil))
            return result
        }
    }
}

extension E5M2: SqEuclidean {
    public typealias SqEuclideanOutput = F32

    @inlinable @inline(__always)
    public static func sqeuclidean<A, B>(_ a: A, _ b: B) throws(Error) -> F32
    where A: Sequence, B: Sequence, A.Element == E5M2, B.Element == E5M2 {
        try _nkWithDensePairRebound(a, b, to: nk_e5m2_t.self) { (ap, bp, n) throws(Error) in
            var result: F32 = 0
            try _nkCheck(nk_sqeuclidean_e5m2_best(ap, bp, nk_size_t(n), &result, Capability.cpus.native, nil))
            return result
        }
    }
}

extension E4M3: Dot {
    public typealias DotOutput = F32

    @inlinable @inline(__always)
    public static func dot<A, B>(_ a: A, _ b: B) throws(Error) -> F32
    where A: Sequence, B: Sequence, A.Element == E4M3, B.Element == E4M3 {
        try _nkWithDensePairRebound(a, b, to: nk_e4m3_t.self) { (ap, bp, n) throws(Error) in
            var result: F32 = 0
            try _nkCheck(nk_dot_e4m3_best(ap, bp, nk_size_t(n), &result, Capability.cpus.native, nil))
            return result
        }
    }
}

extension E4M3: Angular {
    public typealias AngularOutput = F32

    @inlinable @inline(__always)
    public static func angular<A, B>(_ a: A, _ b: B) throws(Error) -> F32
    where A: Sequence, B: Sequence, A.Element == E4M3, B.Element == E4M3 {
        try _nkWithDensePairRebound(a, b, to: nk_e4m3_t.self) { (ap, bp, n) throws(Error) in
            var result: F32 = 0
            try _nkCheck(nk_angular_e4m3_best(ap, bp, nk_size_t(n), &result, Capability.cpus.native, nil))
            return result
        }
    }
}

extension E4M3: Euclidean {
    public typealias EuclideanOutput = F32

    @inlinable @inline(__always)
    public static func euclidean<A, B>(_ a: A, _ b: B) throws(Error) -> F32
    where A: Sequence, B: Sequence, A.Element == E4M3, B.Element == E4M3 {
        try _nkWithDensePairRebound(a, b, to: nk_e4m3_t.self) { (ap, bp, n) throws(Error) in
            var result: F32 = 0
            try _nkCheck(nk_euclidean_e4m3_best(ap, bp, nk_size_t(n), &result, Capability.cpus.native, nil))
            return result
        }
    }
}

extension E4M3: SqEuclidean {
    public typealias SqEuclideanOutput = F32

    @inlinable @inline(__always)
    public static func sqeuclidean<A, B>(_ a: A, _ b: B) throws(Error) -> F32
    where A: Sequence, B: Sequence, A.Element == E4M3, B.Element == E4M3 {
        try _nkWithDensePairRebound(a, b, to: nk_e4m3_t.self) { (ap, bp, n) throws(Error) in
            var result: F32 = 0
            try _nkCheck(nk_sqeuclidean_e4m3_best(ap, bp, nk_size_t(n), &result, Capability.cpus.native, nil))
            return result
        }
    }
}

extension E3M2: Dot {
    public typealias DotOutput = F32

    @inlinable @inline(__always)
    public static func dot<A, B>(_ a: A, _ b: B) throws(Error) -> F32
    where A: Sequence, B: Sequence, A.Element == E3M2, B.Element == E3M2 {
        try _nkWithDensePairRebound(a, b, to: nk_e3m2_t.self) { (ap, bp, n) throws(Error) in
            var result: F32 = 0
            try _nkCheck(nk_dot_e3m2_best(ap, bp, nk_size_t(n), &result, Capability.cpus.native, nil))
            return result
        }
    }
}

extension E3M2: Angular {
    public typealias AngularOutput = F32

    @inlinable @inline(__always)
    public static func angular<A, B>(_ a: A, _ b: B) throws(Error) -> F32
    where A: Sequence, B: Sequence, A.Element == E3M2, B.Element == E3M2 {
        try _nkWithDensePairRebound(a, b, to: nk_e3m2_t.self) { (ap, bp, n) throws(Error) in
            var result: F32 = 0
            try _nkCheck(nk_angular_e3m2_best(ap, bp, nk_size_t(n), &result, Capability.cpus.native, nil))
            return result
        }
    }
}

extension E3M2: Euclidean {
    public typealias EuclideanOutput = F32

    @inlinable @inline(__always)
    public static func euclidean<A, B>(_ a: A, _ b: B) throws(Error) -> F32
    where A: Sequence, B: Sequence, A.Element == E3M2, B.Element == E3M2 {
        try _nkWithDensePairRebound(a, b, to: nk_e3m2_t.self) { (ap, bp, n) throws(Error) in
            var result: F32 = 0
            try _nkCheck(nk_euclidean_e3m2_best(ap, bp, nk_size_t(n), &result, Capability.cpus.native, nil))
            return result
        }
    }
}

extension E3M2: SqEuclidean {
    public typealias SqEuclideanOutput = F32

    @inlinable @inline(__always)
    public static func sqeuclidean<A, B>(_ a: A, _ b: B) throws(Error) -> F32
    where A: Sequence, B: Sequence, A.Element == E3M2, B.Element == E3M2 {
        try _nkWithDensePairRebound(a, b, to: nk_e3m2_t.self) { (ap, bp, n) throws(Error) in
            var result: F32 = 0
            try _nkCheck(nk_sqeuclidean_e3m2_best(ap, bp, nk_size_t(n), &result, Capability.cpus.native, nil))
            return result
        }
    }
}

extension E2M3: Dot {
    public typealias DotOutput = F32

    @inlinable @inline(__always)
    public static func dot<A, B>(_ a: A, _ b: B) throws(Error) -> F32
    where A: Sequence, B: Sequence, A.Element == E2M3, B.Element == E2M3 {
        try _nkWithDensePairRebound(a, b, to: nk_e2m3_t.self) { (ap, bp, n) throws(Error) in
            var result: F32 = 0
            try _nkCheck(nk_dot_e2m3_best(ap, bp, nk_size_t(n), &result, Capability.cpus.native, nil))
            return result
        }
    }
}

extension E2M3: Angular {
    public typealias AngularOutput = F32

    @inlinable @inline(__always)
    public static func angular<A, B>(_ a: A, _ b: B) throws(Error) -> F32
    where A: Sequence, B: Sequence, A.Element == E2M3, B.Element == E2M3 {
        try _nkWithDensePairRebound(a, b, to: nk_e2m3_t.self) { (ap, bp, n) throws(Error) in
            var result: F32 = 0
            try _nkCheck(nk_angular_e2m3_best(ap, bp, nk_size_t(n), &result, Capability.cpus.native, nil))
            return result
        }
    }
}

extension E2M3: Euclidean {
    public typealias EuclideanOutput = F32

    @inlinable @inline(__always)
    public static func euclidean<A, B>(_ a: A, _ b: B) throws(Error) -> F32
    where A: Sequence, B: Sequence, A.Element == E2M3, B.Element == E2M3 {
        try _nkWithDensePairRebound(a, b, to: nk_e2m3_t.self) { (ap, bp, n) throws(Error) in
            var result: F32 = 0
            try _nkCheck(nk_euclidean_e2m3_best(ap, bp, nk_size_t(n), &result, Capability.cpus.native, nil))
            return result
        }
    }
}

extension E2M3: SqEuclidean {
    public typealias SqEuclideanOutput = F32

    @inlinable @inline(__always)
    public static func sqeuclidean<A, B>(_ a: A, _ b: B) throws(Error) -> F32
    where A: Sequence, B: Sequence, A.Element == E2M3, B.Element == E2M3 {
        try _nkWithDensePairRebound(a, b, to: nk_e2m3_t.self) { (ap, bp, n) throws(Error) in
            var result: F32 = 0
            try _nkCheck(nk_sqeuclidean_e2m3_best(ap, bp, nk_size_t(n), &result, Capability.cpus.native, nil))
            return result
        }
    }
}

extension E2M1x2: SqEuclidean {
    public typealias SqEuclideanOutput = F32

    @inlinable @inline(__always)
    public static func sqeuclidean<A, B>(_ a: A, _ b: B) throws(Error) -> F32
    where A: Sequence, B: Sequence, A.Element == E2M1x2, B.Element == E2M1x2 {
        try _nkWithDensePair(a, b) { (ap, bp, n) throws(Error) in
            let aPtr = UnsafeRawPointer(ap).assumingMemoryBound(to: nk_e2m1x2_t.self)
            let bPtr = UnsafeRawPointer(bp).assumingMemoryBound(to: nk_e2m1x2_t.self)
            var result: F32 = 0
            try _nkCheck(
                nk_sqeuclidean_e2m1_best(
                    aPtr, bPtr, nk_size_t(valuesToDimensions(n, nk_e2m1_k)), &result, Capability.cpus.native, nil))
            return result
        }
    }
}

// MARK: - Signed Integer Scalars

extension I8: Dot {
    public typealias DotOutput = I32

    @inlinable @inline(__always)
    public static func dot<A, B>(_ a: A, _ b: B) throws(Error) -> I32
    where A: Sequence, B: Sequence, A.Element == I8, B.Element == I8 {
        try _nkWithDensePair(a, b) { (ap, bp, n) throws(Error) in
            var result: I32 = 0
            try _nkCheck(nk_dot_i8_best(ap, bp, nk_size_t(n), &result, Capability.cpus.native, nil))
            return result
        }
    }
}

extension I8: Angular {
    public typealias AngularOutput = F32

    @inlinable @inline(__always)
    public static func angular<A, B>(_ a: A, _ b: B) throws(Error) -> F32
    where A: Sequence, B: Sequence, A.Element == I8, B.Element == I8 {
        try _nkWithDensePair(a, b) { (ap, bp, n) throws(Error) in
            var result: F32 = 0
            try _nkCheck(nk_angular_i8_best(ap, bp, nk_size_t(n), &result, Capability.cpus.native, nil))
            return result
        }
    }
}

extension I8: Euclidean {
    public typealias EuclideanOutput = F32

    @inlinable @inline(__always)
    public static func euclidean<A, B>(_ a: A, _ b: B) throws(Error) -> F32
    where A: Sequence, B: Sequence, A.Element == I8, B.Element == I8 {
        try _nkWithDensePair(a, b) { (ap, bp, n) throws(Error) in
            var result: F32 = 0
            try _nkCheck(nk_euclidean_i8_best(ap, bp, nk_size_t(n), &result, Capability.cpus.native, nil))
            return result
        }
    }
}

extension I8: SqEuclidean {
    public typealias SqEuclideanOutput = U32

    @inlinable @inline(__always)
    public static func sqeuclidean<A, B>(_ a: A, _ b: B) throws(Error) -> U32
    where A: Sequence, B: Sequence, A.Element == I8, B.Element == I8 {
        try _nkWithDensePair(a, b) { (ap, bp, n) throws(Error) in
            var result: U32 = 0
            try _nkCheck(nk_sqeuclidean_i8_best(ap, bp, nk_size_t(n), &result, Capability.cpus.native, nil))
            return result
        }
    }
}

extension I4x2: Dot {
    public typealias DotOutput = I32

    @inlinable @inline(__always)
    public static func dot<A, B>(_ a: A, _ b: B) throws(Error) -> I32
    where A: Sequence, B: Sequence, A.Element == I4x2, B.Element == I4x2 {
        try _nkWithDensePair(a, b) { (ap, bp, n) throws(Error) in
            let aPtr = UnsafeRawPointer(ap).assumingMemoryBound(to: nk_i4x2_t.self)
            let bPtr = UnsafeRawPointer(bp).assumingMemoryBound(to: nk_i4x2_t.self)
            var result: I32 = 0
            try _nkCheck(
                nk_dot_i4_best(
                    aPtr, bPtr, nk_size_t(valuesToDimensions(n, nk_i4_k)), &result, Capability.cpus.native, nil))
            return result
        }
    }
}

extension I4x2: Angular {
    public typealias AngularOutput = F32

    @inlinable @inline(__always)
    public static func angular<A, B>(_ a: A, _ b: B) throws(Error) -> F32
    where A: Sequence, B: Sequence, A.Element == I4x2, B.Element == I4x2 {
        try _nkWithDensePair(a, b) { (ap, bp, n) throws(Error) in
            let aPtr = UnsafeRawPointer(ap).assumingMemoryBound(to: nk_i4x2_t.self)
            let bPtr = UnsafeRawPointer(bp).assumingMemoryBound(to: nk_i4x2_t.self)
            var result: F32 = 0
            try _nkCheck(
                nk_angular_i4_best(
                    aPtr, bPtr, nk_size_t(valuesToDimensions(n, nk_i4_k)), &result, Capability.cpus.native, nil))
            return result
        }
    }
}

extension I4x2: Euclidean {
    public typealias EuclideanOutput = F32

    @inlinable @inline(__always)
    public static func euclidean<A, B>(_ a: A, _ b: B) throws(Error) -> F32
    where A: Sequence, B: Sequence, A.Element == I4x2, B.Element == I4x2 {
        try _nkWithDensePair(a, b) { (ap, bp, n) throws(Error) in
            let aPtr = UnsafeRawPointer(ap).assumingMemoryBound(to: nk_i4x2_t.self)
            let bPtr = UnsafeRawPointer(bp).assumingMemoryBound(to: nk_i4x2_t.self)
            var result: F32 = 0
            try _nkCheck(
                nk_euclidean_i4_best(
                    aPtr, bPtr, nk_size_t(valuesToDimensions(n, nk_i4_k)), &result, Capability.cpus.native, nil))
            return result
        }
    }
}

extension I4x2: SqEuclidean {
    public typealias SqEuclideanOutput = U32

    @inlinable @inline(__always)
    public static func sqeuclidean<A, B>(_ a: A, _ b: B) throws(Error) -> U32
    where A: Sequence, B: Sequence, A.Element == I4x2, B.Element == I4x2 {
        try _nkWithDensePair(a, b) { (ap, bp, n) throws(Error) in
            let aPtr = UnsafeRawPointer(ap).assumingMemoryBound(to: nk_i4x2_t.self)
            let bPtr = UnsafeRawPointer(bp).assumingMemoryBound(to: nk_i4x2_t.self)
            var result: U32 = 0
            try _nkCheck(
                nk_sqeuclidean_i4_best(
                    aPtr, bPtr, nk_size_t(valuesToDimensions(n, nk_i4_k)), &result, Capability.cpus.native, nil))
            return result
        }
    }
}

// MARK: - Unsigned Integer Scalars

extension U8: Dot {
    public typealias DotOutput = U32

    @inlinable @inline(__always)
    public static func dot<A, B>(_ a: A, _ b: B) throws(Error) -> U32
    where A: Sequence, B: Sequence, A.Element == U8, B.Element == U8 {
        try _nkWithDensePair(a, b) { (ap, bp, n) throws(Error) in
            var result: U32 = 0
            try _nkCheck(nk_dot_u8_best(ap, bp, nk_size_t(n), &result, Capability.cpus.native, nil))
            return result
        }
    }
}

extension U8: Angular {
    public typealias AngularOutput = F32

    @inlinable @inline(__always)
    public static func angular<A, B>(_ a: A, _ b: B) throws(Error) -> F32
    where A: Sequence, B: Sequence, A.Element == U8, B.Element == U8 {
        try _nkWithDensePair(a, b) { (ap, bp, n) throws(Error) in
            var result: F32 = 0
            try _nkCheck(nk_angular_u8_best(ap, bp, nk_size_t(n), &result, Capability.cpus.native, nil))
            return result
        }
    }
}

extension U8: Euclidean {
    public typealias EuclideanOutput = F32

    @inlinable @inline(__always)
    public static func euclidean<A, B>(_ a: A, _ b: B) throws(Error) -> F32
    where A: Sequence, B: Sequence, A.Element == U8, B.Element == U8 {
        try _nkWithDensePair(a, b) { (ap, bp, n) throws(Error) in
            var result: F32 = 0
            try _nkCheck(nk_euclidean_u8_best(ap, bp, nk_size_t(n), &result, Capability.cpus.native, nil))
            return result
        }
    }
}

extension U8: SqEuclidean {
    public typealias SqEuclideanOutput = U32

    @inlinable @inline(__always)
    public static func sqeuclidean<A, B>(_ a: A, _ b: B) throws(Error) -> U32
    where A: Sequence, B: Sequence, A.Element == U8, B.Element == U8 {
        try _nkWithDensePair(a, b) { (ap, bp, n) throws(Error) in
            var result: U32 = 0
            try _nkCheck(nk_sqeuclidean_u8_best(ap, bp, nk_size_t(n), &result, Capability.cpus.native, nil))
            return result
        }
    }
}

extension U4x2: Dot {
    public typealias DotOutput = U32

    @inlinable @inline(__always)
    public static func dot<A, B>(_ a: A, _ b: B) throws(Error) -> U32
    where A: Sequence, B: Sequence, A.Element == U4x2, B.Element == U4x2 {
        try _nkWithDensePair(a, b) { (ap, bp, n) throws(Error) in
            let aPtr = UnsafeRawPointer(ap).assumingMemoryBound(to: nk_u4x2_t.self)
            let bPtr = UnsafeRawPointer(bp).assumingMemoryBound(to: nk_u4x2_t.self)
            var result: U32 = 0
            try _nkCheck(
                nk_dot_u4_best(
                    aPtr, bPtr, nk_size_t(valuesToDimensions(n, nk_u4_k)), &result, Capability.cpus.native, nil))
            return result
        }
    }
}

extension U4x2: Angular {
    public typealias AngularOutput = F32

    @inlinable @inline(__always)
    public static func angular<A, B>(_ a: A, _ b: B) throws(Error) -> F32
    where A: Sequence, B: Sequence, A.Element == U4x2, B.Element == U4x2 {
        try _nkWithDensePair(a, b) { (ap, bp, n) throws(Error) in
            let aPtr = UnsafeRawPointer(ap).assumingMemoryBound(to: nk_u4x2_t.self)
            let bPtr = UnsafeRawPointer(bp).assumingMemoryBound(to: nk_u4x2_t.self)
            var result: F32 = 0
            try _nkCheck(
                nk_angular_u4_best(
                    aPtr, bPtr, nk_size_t(valuesToDimensions(n, nk_u4_k)), &result, Capability.cpus.native, nil))
            return result
        }
    }
}

extension U4x2: Euclidean {
    public typealias EuclideanOutput = F32

    @inlinable @inline(__always)
    public static func euclidean<A, B>(_ a: A, _ b: B) throws(Error) -> F32
    where A: Sequence, B: Sequence, A.Element == U4x2, B.Element == U4x2 {
        try _nkWithDensePair(a, b) { (ap, bp, n) throws(Error) in
            let aPtr = UnsafeRawPointer(ap).assumingMemoryBound(to: nk_u4x2_t.self)
            let bPtr = UnsafeRawPointer(bp).assumingMemoryBound(to: nk_u4x2_t.self)
            var result: F32 = 0
            try _nkCheck(
                nk_euclidean_u4_best(
                    aPtr, bPtr, nk_size_t(valuesToDimensions(n, nk_u4_k)), &result, Capability.cpus.native, nil))
            return result
        }
    }
}

extension U4x2: SqEuclidean {
    public typealias SqEuclideanOutput = U32

    @inlinable @inline(__always)
    public static func sqeuclidean<A, B>(_ a: A, _ b: B) throws(Error) -> U32
    where A: Sequence, B: Sequence, A.Element == U4x2, B.Element == U4x2 {
        try _nkWithDensePair(a, b) { (ap, bp, n) throws(Error) in
            let aPtr = UnsafeRawPointer(ap).assumingMemoryBound(to: nk_u4x2_t.self)
            let bPtr = UnsafeRawPointer(bp).assumingMemoryBound(to: nk_u4x2_t.self)
            var result: U32 = 0
            try _nkCheck(
                nk_sqeuclidean_u4_best(
                    aPtr, bPtr, nk_size_t(valuesToDimensions(n, nk_u4_k)), &result, Capability.cpus.native, nil))
            return result
        }
    }
}

extension U1x8: Dot {
    public typealias DotOutput = U32

    @inlinable @inline(__always)
    public static func dot<A, B>(_ a: A, _ b: B) throws(Error) -> U32
    where A: Sequence, B: Sequence, A.Element == U1x8, B.Element == U1x8 {
        try _nkWithDensePair(a, b) { (ap, bp, n) throws(Error) in
            let aPtr = UnsafeRawPointer(ap).assumingMemoryBound(to: nk_u1x8_t.self)
            let bPtr = UnsafeRawPointer(bp).assumingMemoryBound(to: nk_u1x8_t.self)
            var result: U32 = 0
            try _nkCheck(
                nk_dot_u1_best(
                    aPtr, bPtr, nk_size_t(valuesToDimensions(n, nk_u1_k)), &result, Capability.cpus.native, nil))
            return result
        }
    }
}

extension U1x8: SqEuclidean {
    public typealias SqEuclideanOutput = U32

    @inlinable @inline(__always)
    public static func sqeuclidean<A, B>(_ a: A, _ b: B) throws(Error) -> U32
    where A: Sequence, B: Sequence, A.Element == U1x8, B.Element == U1x8 {
        try _nkWithDensePair(a, b) { (ap, bp, n) throws(Error) in
            let aPtr = UnsafeRawPointer(ap).assumingMemoryBound(to: nk_u1x8_t.self)
            let bPtr = UnsafeRawPointer(bp).assumingMemoryBound(to: nk_u1x8_t.self)
            var result: U32 = 0
            try _nkCheck(
                nk_sqeuclidean_u1_best(
                    aPtr, bPtr, nk_size_t(valuesToDimensions(n, nk_u1_k)), &result, Capability.cpus.native, nil))
            return result
        }
    }
}

// MARK: - Set Protocols

/// A type that can compute SIMD-accelerated Hamming distances over bit sets.
public protocol Hamming {
    /// The type the Hamming distance is returned in.
    associatedtype HammingOutput
    /// Computes the Hamming distance between two bit sets.
    ///
    /// - Parameters:
    ///   - a: The first bit set.
    ///   - b: The second bit set, as long as `a`.
    /// - Returns: The number of differing bits.
    /// - Throws: ``Error``, with ``Status/unexpectedDimensions`` when the sequences are empty or
    ///   differ in length.
    static func hamming<A, B>(_ a: A, _ b: B) throws(Error) -> HammingOutput
    where A: Sequence, B: Sequence, A.Element == Self, B.Element == Self
}

/// A type that can compute SIMD-accelerated Jaccard distances over bit sets.
public protocol Jaccard {
    /// The type the Jaccard distance is returned in.
    associatedtype JaccardOutput
    /// Computes the Jaccard distance between two bit sets.
    ///
    /// - Parameters:
    ///   - a: The first bit set.
    ///   - b: The second bit set, as long as `a`.
    /// - Returns: The Jaccard distance.
    /// - Throws: ``Error``, with ``Status/unexpectedDimensions`` when the sequences are empty or
    ///   differ in length.
    static func jaccard<A, B>(_ a: A, _ b: B) throws(Error) -> JaccardOutput
    where A: Sequence, B: Sequence, A.Element == Self, B.Element == Self
}

// MARK: - U1x8 Sets

extension U1x8: Hamming {
    @inlinable @inline(__always)
    public static func hamming<A, B>(_ a: A, _ b: B) throws(Error) -> U32
    where A: Sequence, B: Sequence, A.Element == U1x8, B.Element == U1x8 {
        try _nkWithDensePair(a, b) { (ap, bp, n) throws(Error) in
            let aPtr = UnsafeRawPointer(ap).assumingMemoryBound(to: nk_u1x8_t.self)
            let bPtr = UnsafeRawPointer(bp).assumingMemoryBound(to: nk_u1x8_t.self)
            var result: U32 = 0
            try _nkCheck(
                nk_hamming_u1_best(
                    aPtr, bPtr, nk_size_t(valuesToDimensions(n, nk_u1_k)), &result, Capability.cpus.native, nil))
            return result
        }
    }
}

extension U1x8: Jaccard {
    @inlinable @inline(__always)
    public static func jaccard<A, B>(_ a: A, _ b: B) throws(Error) -> F32
    where A: Sequence, B: Sequence, A.Element == U1x8, B.Element == U1x8 {
        try _nkWithDensePair(a, b) { (ap, bp, n) throws(Error) in
            let aPtr = UnsafeRawPointer(ap).assumingMemoryBound(to: nk_u1x8_t.self)
            let bPtr = UnsafeRawPointer(bp).assumingMemoryBound(to: nk_u1x8_t.self)
            var result: F32 = 0
            try _nkCheck(
                nk_jaccard_u1_best(
                    aPtr, bPtr, nk_size_t(valuesToDimensions(n, nk_u1_k)), &result, Capability.cpus.native, nil))
            return result
        }
    }
}

// MARK: - Collection Extensions

extension RandomAccessCollection where Element: Dot {
    /// Computes the SIMD-accelerated dot product with another sequence.
    @inlinable @inline(__always)
    public func dot<B>(_ b: B) throws(Error) -> Element.DotOutput
    where B: Sequence, B.Element == Element {
        try Element.dot(self, b)
    }
}

extension RandomAccessCollection where Element: Angular {
    /// Computes the SIMD-accelerated angular, or cosine, distance to another sequence.
    @inlinable @inline(__always)
    public func angular<B>(_ b: B) throws(Error) -> Element.AngularOutput
    where B: Sequence, B.Element == Element {
        try Element.angular(self, b)
    }
}

extension RandomAccessCollection where Element: Euclidean {
    /// Computes the SIMD-accelerated Euclidean distance to another sequence.
    @inlinable @inline(__always)
    public func euclidean<B>(_ b: B) throws(Error) -> Element.EuclideanOutput
    where B: Sequence, B.Element == Element {
        try Element.euclidean(self, b)
    }
}

extension RandomAccessCollection where Element: SqEuclidean {
    /// Computes the SIMD-accelerated squared Euclidean distance to another sequence.
    @inlinable @inline(__always)
    public func sqeuclidean<B>(_ b: B) throws(Error) -> Element.SqEuclideanOutput
    where B: Sequence, B.Element == Element {
        try Element.sqeuclidean(self, b)
    }
}

extension RandomAccessCollection where Element: Hamming {
    /// Computes the SIMD-accelerated Hamming distance to another sequence.
    @inlinable @inline(__always)
    public func hamming<B>(_ b: B) throws(Error) -> Element.HammingOutput
    where B: Sequence, B.Element == Element {
        try Element.hamming(self, b)
    }
}

extension RandomAccessCollection where Element: Jaccard {
    /// Computes the SIMD-accelerated Jaccard distance to another sequence.
    @inlinable @inline(__always)
    public func jaccard<B>(_ b: B) throws(Error) -> Element.JaccardOutput
    where B: Sequence, B.Element == Element {
        try Element.jaccard(self, b)
    }
}
