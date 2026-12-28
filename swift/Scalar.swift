/**
 *  @file swift/Scalar.swift
 *  @author Ash Vardanian
 *  @date March 14, 2026
 *  @brief Protocols for scalar dot, angular, and Euclidean distance operations.
 */

import NumKongC

// MARK: - Spatial Protocols

/// A type that can compute SIMD-accelerated dot products with output type widening.
public protocol NumKongDot {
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
public protocol NumKongAngular {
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
public protocol NumKongSqEuclidean {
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
public protocol NumKongEuclidean {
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
public typealias NumKongSpatial = NumKongDot & NumKongAngular & NumKongEuclidean & NumKongSqEuclidean

// MARK: - Floating-Point Scalars

extension Float64: NumKongDot {
    public typealias DotOutput = Float64

    @inlinable @inline(__always)
    public static func dot<A, B>(_ a: A, _ b: B) throws(Error) -> Float64
    where A: Sequence, B: Sequence, A.Element == Float64, B.Element == Float64 {
        try _nkWithDensePair(a, b) { (ap, bp, n) throws(Error) in
            var result: Float64 = 0
            try _nkCheck(nk_dot_f64_best(ap, bp, nk_size_t(n), &result, Capabilities.cpus.native, nil))
            return result
        }
    }
}

extension Float64: NumKongAngular {
    public typealias AngularOutput = Float64

    @inlinable @inline(__always)
    public static func angular<A, B>(_ a: A, _ b: B) throws(Error) -> Float64
    where A: Sequence, B: Sequence, A.Element == Float64, B.Element == Float64 {
        try _nkWithDensePair(a, b) { (ap, bp, n) throws(Error) in
            var result: Float64 = 0
            try _nkCheck(nk_angular_f64_best(ap, bp, nk_size_t(n), &result, Capabilities.cpus.native, nil))
            return result
        }
    }
}

extension Float64: NumKongEuclidean {
    public typealias EuclideanOutput = Float64

    @inlinable @inline(__always)
    public static func euclidean<A, B>(_ a: A, _ b: B) throws(Error) -> Float64
    where A: Sequence, B: Sequence, A.Element == Float64, B.Element == Float64 {
        try _nkWithDensePair(a, b) { (ap, bp, n) throws(Error) in
            var result: Float64 = 0
            try _nkCheck(nk_euclidean_f64_best(ap, bp, nk_size_t(n), &result, Capabilities.cpus.native, nil))
            return result
        }
    }
}

extension Float64: NumKongSqEuclidean {
    public typealias SqEuclideanOutput = Float64

    @inlinable @inline(__always)
    public static func sqeuclidean<A, B>(_ a: A, _ b: B) throws(Error) -> Float64
    where A: Sequence, B: Sequence, A.Element == Float64, B.Element == Float64 {
        try _nkWithDensePair(a, b) { (ap, bp, n) throws(Error) in
            var result: Float64 = 0
            try _nkCheck(nk_sqeuclidean_f64_best(ap, bp, nk_size_t(n), &result, Capabilities.cpus.native, nil))
            return result
        }
    }
}

extension Float32: NumKongDot {
    public typealias DotOutput = Float64

    @inlinable @inline(__always)
    public static func dot<A, B>(_ a: A, _ b: B) throws(Error) -> Float64
    where A: Sequence, B: Sequence, A.Element == Float32, B.Element == Float32 {
        try _nkWithDensePair(a, b) { (ap, bp, n) throws(Error) in
            var result: Float64 = 0
            try _nkCheck(nk_dot_f32_best(ap, bp, nk_size_t(n), &result, Capabilities.cpus.native, nil))
            return result
        }
    }
}

extension Float32: NumKongAngular {
    public typealias AngularOutput = Float64

    @inlinable @inline(__always)
    public static func angular<A, B>(_ a: A, _ b: B) throws(Error) -> Float64
    where A: Sequence, B: Sequence, A.Element == Float32, B.Element == Float32 {
        try _nkWithDensePair(a, b) { (ap, bp, n) throws(Error) in
            var result: Float64 = 0
            try _nkCheck(nk_angular_f32_best(ap, bp, nk_size_t(n), &result, Capabilities.cpus.native, nil))
            return result
        }
    }
}

extension Float32: NumKongEuclidean {
    public typealias EuclideanOutput = Float64

    @inlinable @inline(__always)
    public static func euclidean<A, B>(_ a: A, _ b: B) throws(Error) -> Float64
    where A: Sequence, B: Sequence, A.Element == Float32, B.Element == Float32 {
        try _nkWithDensePair(a, b) { (ap, bp, n) throws(Error) in
            var result: Float64 = 0
            try _nkCheck(nk_euclidean_f32_best(ap, bp, nk_size_t(n), &result, Capabilities.cpus.native, nil))
            return result
        }
    }
}

extension Float32: NumKongSqEuclidean {
    public typealias SqEuclideanOutput = Float64

    @inlinable @inline(__always)
    public static func sqeuclidean<A, B>(_ a: A, _ b: B) throws(Error) -> Float64
    where A: Sequence, B: Sequence, A.Element == Float32, B.Element == Float32 {
        try _nkWithDensePair(a, b) { (ap, bp, n) throws(Error) in
            var result: Float64 = 0
            try _nkCheck(nk_sqeuclidean_f32_best(ap, bp, nk_size_t(n), &result, Capabilities.cpus.native, nil))
            return result
        }
    }
}

extension BFloat16: NumKongDot {
    public typealias DotOutput = Float32

    @inlinable @inline(__always)
    public static func dot<A, B>(_ a: A, _ b: B) throws(Error) -> Float32
    where A: Sequence, B: Sequence, A.Element == BFloat16, B.Element == BFloat16 {
        try _nkWithDensePairRebound(a, b, to: nk_bf16_t.self) { (ap, bp, n) throws(Error) in
            var result: Float32 = 0
            try _nkCheck(nk_dot_bf16_best(ap, bp, nk_size_t(n), &result, Capabilities.cpus.native, nil))
            return result
        }
    }
}

extension BFloat16: NumKongAngular {
    public typealias AngularOutput = Float32

    @inlinable @inline(__always)
    public static func angular<A, B>(_ a: A, _ b: B) throws(Error) -> Float32
    where A: Sequence, B: Sequence, A.Element == BFloat16, B.Element == BFloat16 {
        try _nkWithDensePairRebound(a, b, to: nk_bf16_t.self) { (ap, bp, n) throws(Error) in
            var result: Float32 = 0
            try _nkCheck(nk_angular_bf16_best(ap, bp, nk_size_t(n), &result, Capabilities.cpus.native, nil))
            return result
        }
    }
}

extension BFloat16: NumKongEuclidean {
    public typealias EuclideanOutput = Float32

    @inlinable @inline(__always)
    public static func euclidean<A, B>(_ a: A, _ b: B) throws(Error) -> Float32
    where A: Sequence, B: Sequence, A.Element == BFloat16, B.Element == BFloat16 {
        try _nkWithDensePairRebound(a, b, to: nk_bf16_t.self) { (ap, bp, n) throws(Error) in
            var result: Float32 = 0
            try _nkCheck(nk_euclidean_bf16_best(ap, bp, nk_size_t(n), &result, Capabilities.cpus.native, nil))
            return result
        }
    }
}

extension BFloat16: NumKongSqEuclidean {
    public typealias SqEuclideanOutput = Float32

    @inlinable @inline(__always)
    public static func sqeuclidean<A, B>(_ a: A, _ b: B) throws(Error) -> Float32
    where A: Sequence, B: Sequence, A.Element == BFloat16, B.Element == BFloat16 {
        try _nkWithDensePairRebound(a, b, to: nk_bf16_t.self) { (ap, bp, n) throws(Error) in
            var result: Float32 = 0
            try _nkCheck(nk_sqeuclidean_bf16_best(ap, bp, nk_size_t(n), &result, Capabilities.cpus.native, nil))
            return result
        }
    }
}

// Float16 is a type-level absence on Intel macOS and Mac Catalyst only — the compiler rejects it
// before @available applies, so the guard is compile-time. Linux, Windows and the Intel iOS
// simulator all have it. See: https://github.com/unum-cloud/USearch/pull/739
#if !((os(macOS) || targetEnvironment(macCatalyst)) && arch(x86_64))
extension Float16: NumKongDot {
    public typealias DotOutput = Float32

    @inlinable @inline(__always)
    public static func dot<A, B>(_ a: A, _ b: B) throws(Error) -> Float32
    where A: Sequence, B: Sequence, A.Element == Float16, B.Element == Float16 {
        try _nkWithDensePair(a, b) { (ap, bp, n) throws(Error) in
            let aPtr = UnsafeRawPointer(ap).assumingMemoryBound(to: nk_f16_t.self)
            let bPtr = UnsafeRawPointer(bp).assumingMemoryBound(to: nk_f16_t.self)
            var result: Float32 = 0
            try _nkCheck(nk_dot_f16_best(aPtr, bPtr, nk_size_t(n), &result, Capabilities.cpus.native, nil))
            return result
        }
    }
}

extension Float16: NumKongAngular {
    public typealias AngularOutput = Float32

    @inlinable @inline(__always)
    public static func angular<A, B>(_ a: A, _ b: B) throws(Error) -> Float32
    where A: Sequence, B: Sequence, A.Element == Float16, B.Element == Float16 {
        try _nkWithDensePair(a, b) { (ap, bp, n) throws(Error) in
            let aPtr = UnsafeRawPointer(ap).assumingMemoryBound(to: nk_f16_t.self)
            let bPtr = UnsafeRawPointer(bp).assumingMemoryBound(to: nk_f16_t.self)
            var result: Float32 = 0
            try _nkCheck(nk_angular_f16_best(aPtr, bPtr, nk_size_t(n), &result, Capabilities.cpus.native, nil))
            return result
        }
    }
}

extension Float16: NumKongEuclidean {
    public typealias EuclideanOutput = Float32

    @inlinable @inline(__always)
    public static func euclidean<A, B>(_ a: A, _ b: B) throws(Error) -> Float32
    where A: Sequence, B: Sequence, A.Element == Float16, B.Element == Float16 {
        try _nkWithDensePair(a, b) { (ap, bp, n) throws(Error) in
            let aPtr = UnsafeRawPointer(ap).assumingMemoryBound(to: nk_f16_t.self)
            let bPtr = UnsafeRawPointer(bp).assumingMemoryBound(to: nk_f16_t.self)
            var result: Float32 = 0
            try _nkCheck(nk_euclidean_f16_best(aPtr, bPtr, nk_size_t(n), &result, Capabilities.cpus.native, nil))
            return result
        }
    }
}

extension Float16: NumKongSqEuclidean {
    public typealias SqEuclideanOutput = Float32

    @inlinable @inline(__always)
    public static func sqeuclidean<A, B>(_ a: A, _ b: B) throws(Error) -> Float32
    where A: Sequence, B: Sequence, A.Element == Float16, B.Element == Float16 {
        try _nkWithDensePair(a, b) { (ap, bp, n) throws(Error) in
            let aPtr = UnsafeRawPointer(ap).assumingMemoryBound(to: nk_f16_t.self)
            let bPtr = UnsafeRawPointer(bp).assumingMemoryBound(to: nk_f16_t.self)
            var result: Float32 = 0
            try _nkCheck(nk_sqeuclidean_f16_best(aPtr, bPtr, nk_size_t(n), &result, Capabilities.cpus.native, nil))
            return result
        }
    }
}
#endif  // Float16

extension E5M2: NumKongDot {
    public typealias DotOutput = Float32

    @inlinable @inline(__always)
    public static func dot<A, B>(_ a: A, _ b: B) throws(Error) -> Float32
    where A: Sequence, B: Sequence, A.Element == E5M2, B.Element == E5M2 {
        try _nkWithDensePairRebound(a, b, to: nk_e5m2_t.self) { (ap, bp, n) throws(Error) in
            var result: Float32 = 0
            try _nkCheck(nk_dot_e5m2_best(ap, bp, nk_size_t(n), &result, Capabilities.cpus.native, nil))
            return result
        }
    }
}

extension E5M2: NumKongAngular {
    public typealias AngularOutput = Float32

    @inlinable @inline(__always)
    public static func angular<A, B>(_ a: A, _ b: B) throws(Error) -> Float32
    where A: Sequence, B: Sequence, A.Element == E5M2, B.Element == E5M2 {
        try _nkWithDensePairRebound(a, b, to: nk_e5m2_t.self) { (ap, bp, n) throws(Error) in
            var result: Float32 = 0
            try _nkCheck(nk_angular_e5m2_best(ap, bp, nk_size_t(n), &result, Capabilities.cpus.native, nil))
            return result
        }
    }
}

extension E5M2: NumKongEuclidean {
    public typealias EuclideanOutput = Float32

    @inlinable @inline(__always)
    public static func euclidean<A, B>(_ a: A, _ b: B) throws(Error) -> Float32
    where A: Sequence, B: Sequence, A.Element == E5M2, B.Element == E5M2 {
        try _nkWithDensePairRebound(a, b, to: nk_e5m2_t.self) { (ap, bp, n) throws(Error) in
            var result: Float32 = 0
            try _nkCheck(nk_euclidean_e5m2_best(ap, bp, nk_size_t(n), &result, Capabilities.cpus.native, nil))
            return result
        }
    }
}

extension E5M2: NumKongSqEuclidean {
    public typealias SqEuclideanOutput = Float32

    @inlinable @inline(__always)
    public static func sqeuclidean<A, B>(_ a: A, _ b: B) throws(Error) -> Float32
    where A: Sequence, B: Sequence, A.Element == E5M2, B.Element == E5M2 {
        try _nkWithDensePairRebound(a, b, to: nk_e5m2_t.self) { (ap, bp, n) throws(Error) in
            var result: Float32 = 0
            try _nkCheck(nk_sqeuclidean_e5m2_best(ap, bp, nk_size_t(n), &result, Capabilities.cpus.native, nil))
            return result
        }
    }
}

extension E4M3: NumKongDot {
    public typealias DotOutput = Float32

    @inlinable @inline(__always)
    public static func dot<A, B>(_ a: A, _ b: B) throws(Error) -> Float32
    where A: Sequence, B: Sequence, A.Element == E4M3, B.Element == E4M3 {
        try _nkWithDensePairRebound(a, b, to: nk_e4m3_t.self) { (ap, bp, n) throws(Error) in
            var result: Float32 = 0
            try _nkCheck(nk_dot_e4m3_best(ap, bp, nk_size_t(n), &result, Capabilities.cpus.native, nil))
            return result
        }
    }
}

extension E4M3: NumKongAngular {
    public typealias AngularOutput = Float32

    @inlinable @inline(__always)
    public static func angular<A, B>(_ a: A, _ b: B) throws(Error) -> Float32
    where A: Sequence, B: Sequence, A.Element == E4M3, B.Element == E4M3 {
        try _nkWithDensePairRebound(a, b, to: nk_e4m3_t.self) { (ap, bp, n) throws(Error) in
            var result: Float32 = 0
            try _nkCheck(nk_angular_e4m3_best(ap, bp, nk_size_t(n), &result, Capabilities.cpus.native, nil))
            return result
        }
    }
}

extension E4M3: NumKongEuclidean {
    public typealias EuclideanOutput = Float32

    @inlinable @inline(__always)
    public static func euclidean<A, B>(_ a: A, _ b: B) throws(Error) -> Float32
    where A: Sequence, B: Sequence, A.Element == E4M3, B.Element == E4M3 {
        try _nkWithDensePairRebound(a, b, to: nk_e4m3_t.self) { (ap, bp, n) throws(Error) in
            var result: Float32 = 0
            try _nkCheck(nk_euclidean_e4m3_best(ap, bp, nk_size_t(n), &result, Capabilities.cpus.native, nil))
            return result
        }
    }
}

extension E4M3: NumKongSqEuclidean {
    public typealias SqEuclideanOutput = Float32

    @inlinable @inline(__always)
    public static func sqeuclidean<A, B>(_ a: A, _ b: B) throws(Error) -> Float32
    where A: Sequence, B: Sequence, A.Element == E4M3, B.Element == E4M3 {
        try _nkWithDensePairRebound(a, b, to: nk_e4m3_t.self) { (ap, bp, n) throws(Error) in
            var result: Float32 = 0
            try _nkCheck(nk_sqeuclidean_e4m3_best(ap, bp, nk_size_t(n), &result, Capabilities.cpus.native, nil))
            return result
        }
    }
}

extension E3M2: NumKongDot {
    public typealias DotOutput = Float32

    @inlinable @inline(__always)
    public static func dot<A, B>(_ a: A, _ b: B) throws(Error) -> Float32
    where A: Sequence, B: Sequence, A.Element == E3M2, B.Element == E3M2 {
        try _nkWithDensePairRebound(a, b, to: nk_e3m2_t.self) { (ap, bp, n) throws(Error) in
            var result: Float32 = 0
            try _nkCheck(nk_dot_e3m2_best(ap, bp, nk_size_t(n), &result, Capabilities.cpus.native, nil))
            return result
        }
    }
}

extension E3M2: NumKongAngular {
    public typealias AngularOutput = Float32

    @inlinable @inline(__always)
    public static func angular<A, B>(_ a: A, _ b: B) throws(Error) -> Float32
    where A: Sequence, B: Sequence, A.Element == E3M2, B.Element == E3M2 {
        try _nkWithDensePairRebound(a, b, to: nk_e3m2_t.self) { (ap, bp, n) throws(Error) in
            var result: Float32 = 0
            try _nkCheck(nk_angular_e3m2_best(ap, bp, nk_size_t(n), &result, Capabilities.cpus.native, nil))
            return result
        }
    }
}

extension E3M2: NumKongEuclidean {
    public typealias EuclideanOutput = Float32

    @inlinable @inline(__always)
    public static func euclidean<A, B>(_ a: A, _ b: B) throws(Error) -> Float32
    where A: Sequence, B: Sequence, A.Element == E3M2, B.Element == E3M2 {
        try _nkWithDensePairRebound(a, b, to: nk_e3m2_t.self) { (ap, bp, n) throws(Error) in
            var result: Float32 = 0
            try _nkCheck(nk_euclidean_e3m2_best(ap, bp, nk_size_t(n), &result, Capabilities.cpus.native, nil))
            return result
        }
    }
}

extension E3M2: NumKongSqEuclidean {
    public typealias SqEuclideanOutput = Float32

    @inlinable @inline(__always)
    public static func sqeuclidean<A, B>(_ a: A, _ b: B) throws(Error) -> Float32
    where A: Sequence, B: Sequence, A.Element == E3M2, B.Element == E3M2 {
        try _nkWithDensePairRebound(a, b, to: nk_e3m2_t.self) { (ap, bp, n) throws(Error) in
            var result: Float32 = 0
            try _nkCheck(nk_sqeuclidean_e3m2_best(ap, bp, nk_size_t(n), &result, Capabilities.cpus.native, nil))
            return result
        }
    }
}

extension E2M3: NumKongDot {
    public typealias DotOutput = Float32

    @inlinable @inline(__always)
    public static func dot<A, B>(_ a: A, _ b: B) throws(Error) -> Float32
    where A: Sequence, B: Sequence, A.Element == E2M3, B.Element == E2M3 {
        try _nkWithDensePairRebound(a, b, to: nk_e2m3_t.self) { (ap, bp, n) throws(Error) in
            var result: Float32 = 0
            try _nkCheck(nk_dot_e2m3_best(ap, bp, nk_size_t(n), &result, Capabilities.cpus.native, nil))
            return result
        }
    }
}

extension E2M3: NumKongAngular {
    public typealias AngularOutput = Float32

    @inlinable @inline(__always)
    public static func angular<A, B>(_ a: A, _ b: B) throws(Error) -> Float32
    where A: Sequence, B: Sequence, A.Element == E2M3, B.Element == E2M3 {
        try _nkWithDensePairRebound(a, b, to: nk_e2m3_t.self) { (ap, bp, n) throws(Error) in
            var result: Float32 = 0
            try _nkCheck(nk_angular_e2m3_best(ap, bp, nk_size_t(n), &result, Capabilities.cpus.native, nil))
            return result
        }
    }
}

extension E2M3: NumKongEuclidean {
    public typealias EuclideanOutput = Float32

    @inlinable @inline(__always)
    public static func euclidean<A, B>(_ a: A, _ b: B) throws(Error) -> Float32
    where A: Sequence, B: Sequence, A.Element == E2M3, B.Element == E2M3 {
        try _nkWithDensePairRebound(a, b, to: nk_e2m3_t.self) { (ap, bp, n) throws(Error) in
            var result: Float32 = 0
            try _nkCheck(nk_euclidean_e2m3_best(ap, bp, nk_size_t(n), &result, Capabilities.cpus.native, nil))
            return result
        }
    }
}

extension E2M3: NumKongSqEuclidean {
    public typealias SqEuclideanOutput = Float32

    @inlinable @inline(__always)
    public static func sqeuclidean<A, B>(_ a: A, _ b: B) throws(Error) -> Float32
    where A: Sequence, B: Sequence, A.Element == E2M3, B.Element == E2M3 {
        try _nkWithDensePairRebound(a, b, to: nk_e2m3_t.self) { (ap, bp, n) throws(Error) in
            var result: Float32 = 0
            try _nkCheck(nk_sqeuclidean_e2m3_best(ap, bp, nk_size_t(n), &result, Capabilities.cpus.native, nil))
            return result
        }
    }
}

extension E2M1x2: NumKongSqEuclidean {
    public typealias SqEuclideanOutput = Float32

    @inlinable @inline(__always)
    public static func sqeuclidean<A, B>(_ a: A, _ b: B) throws(Error) -> Float32
    where A: Sequence, B: Sequence, A.Element == E2M1x2, B.Element == E2M1x2 {
        try _nkWithDensePair(a, b) { (ap, bp, n) throws(Error) in
            let aPtr = UnsafeRawPointer(ap).assumingMemoryBound(to: nk_e2m1x2_t.self)
            let bPtr = UnsafeRawPointer(bp).assumingMemoryBound(to: nk_e2m1x2_t.self)
            var result: Float32 = 0
            try _nkCheck(
                nk_sqeuclidean_e2m1_best(
                    aPtr, bPtr, nk_size_t(valuesToDimensions(n, nk_e2m1_k)), &result, Capabilities.cpus.native, nil))
            return result
        }
    }
}

// MARK: - Signed Integer Scalars

extension Int8: NumKongDot {
    public typealias DotOutput = Int32

    @inlinable @inline(__always)
    public static func dot<A, B>(_ a: A, _ b: B) throws(Error) -> Int32
    where A: Sequence, B: Sequence, A.Element == Int8, B.Element == Int8 {
        try _nkWithDensePair(a, b) { (ap, bp, n) throws(Error) in
            var result: Int32 = 0
            try _nkCheck(nk_dot_i8_best(ap, bp, nk_size_t(n), &result, Capabilities.cpus.native, nil))
            return result
        }
    }
}

extension Int8: NumKongAngular {
    public typealias AngularOutput = Float32

    @inlinable @inline(__always)
    public static func angular<A, B>(_ a: A, _ b: B) throws(Error) -> Float32
    where A: Sequence, B: Sequence, A.Element == Int8, B.Element == Int8 {
        try _nkWithDensePair(a, b) { (ap, bp, n) throws(Error) in
            var result: Float32 = 0
            try _nkCheck(nk_angular_i8_best(ap, bp, nk_size_t(n), &result, Capabilities.cpus.native, nil))
            return result
        }
    }
}

extension Int8: NumKongEuclidean {
    public typealias EuclideanOutput = Float32

    @inlinable @inline(__always)
    public static func euclidean<A, B>(_ a: A, _ b: B) throws(Error) -> Float32
    where A: Sequence, B: Sequence, A.Element == Int8, B.Element == Int8 {
        try _nkWithDensePair(a, b) { (ap, bp, n) throws(Error) in
            var result: Float32 = 0
            try _nkCheck(nk_euclidean_i8_best(ap, bp, nk_size_t(n), &result, Capabilities.cpus.native, nil))
            return result
        }
    }
}

extension Int8: NumKongSqEuclidean {
    public typealias SqEuclideanOutput = UInt32

    @inlinable @inline(__always)
    public static func sqeuclidean<A, B>(_ a: A, _ b: B) throws(Error) -> UInt32
    where A: Sequence, B: Sequence, A.Element == Int8, B.Element == Int8 {
        try _nkWithDensePair(a, b) { (ap, bp, n) throws(Error) in
            var result: UInt32 = 0
            try _nkCheck(nk_sqeuclidean_i8_best(ap, bp, nk_size_t(n), &result, Capabilities.cpus.native, nil))
            return result
        }
    }
}

extension I4x2: NumKongDot {
    public typealias DotOutput = Int32

    @inlinable @inline(__always)
    public static func dot<A, B>(_ a: A, _ b: B) throws(Error) -> Int32
    where A: Sequence, B: Sequence, A.Element == I4x2, B.Element == I4x2 {
        try _nkWithDensePair(a, b) { (ap, bp, n) throws(Error) in
            let aPtr = UnsafeRawPointer(ap).assumingMemoryBound(to: nk_i4x2_t.self)
            let bPtr = UnsafeRawPointer(bp).assumingMemoryBound(to: nk_i4x2_t.self)
            var result: Int32 = 0
            try _nkCheck(
                nk_dot_i4_best(
                    aPtr, bPtr, nk_size_t(valuesToDimensions(n, nk_i4_k)), &result, Capabilities.cpus.native, nil))
            return result
        }
    }
}

extension I4x2: NumKongAngular {
    public typealias AngularOutput = Float32

    @inlinable @inline(__always)
    public static func angular<A, B>(_ a: A, _ b: B) throws(Error) -> Float32
    where A: Sequence, B: Sequence, A.Element == I4x2, B.Element == I4x2 {
        try _nkWithDensePair(a, b) { (ap, bp, n) throws(Error) in
            let aPtr = UnsafeRawPointer(ap).assumingMemoryBound(to: nk_i4x2_t.self)
            let bPtr = UnsafeRawPointer(bp).assumingMemoryBound(to: nk_i4x2_t.self)
            var result: Float32 = 0
            try _nkCheck(
                nk_angular_i4_best(
                    aPtr, bPtr, nk_size_t(valuesToDimensions(n, nk_i4_k)), &result, Capabilities.cpus.native, nil))
            return result
        }
    }
}

extension I4x2: NumKongEuclidean {
    public typealias EuclideanOutput = Float32

    @inlinable @inline(__always)
    public static func euclidean<A, B>(_ a: A, _ b: B) throws(Error) -> Float32
    where A: Sequence, B: Sequence, A.Element == I4x2, B.Element == I4x2 {
        try _nkWithDensePair(a, b) { (ap, bp, n) throws(Error) in
            let aPtr = UnsafeRawPointer(ap).assumingMemoryBound(to: nk_i4x2_t.self)
            let bPtr = UnsafeRawPointer(bp).assumingMemoryBound(to: nk_i4x2_t.self)
            var result: Float32 = 0
            try _nkCheck(
                nk_euclidean_i4_best(
                    aPtr, bPtr, nk_size_t(valuesToDimensions(n, nk_i4_k)), &result, Capabilities.cpus.native, nil))
            return result
        }
    }
}

extension I4x2: NumKongSqEuclidean {
    public typealias SqEuclideanOutput = UInt32

    @inlinable @inline(__always)
    public static func sqeuclidean<A, B>(_ a: A, _ b: B) throws(Error) -> UInt32
    where A: Sequence, B: Sequence, A.Element == I4x2, B.Element == I4x2 {
        try _nkWithDensePair(a, b) { (ap, bp, n) throws(Error) in
            let aPtr = UnsafeRawPointer(ap).assumingMemoryBound(to: nk_i4x2_t.self)
            let bPtr = UnsafeRawPointer(bp).assumingMemoryBound(to: nk_i4x2_t.self)
            var result: UInt32 = 0
            try _nkCheck(
                nk_sqeuclidean_i4_best(
                    aPtr, bPtr, nk_size_t(valuesToDimensions(n, nk_i4_k)), &result, Capabilities.cpus.native, nil))
            return result
        }
    }
}

// MARK: - Unsigned Integer Scalars

extension UInt8: NumKongDot {
    public typealias DotOutput = UInt32

    @inlinable @inline(__always)
    public static func dot<A, B>(_ a: A, _ b: B) throws(Error) -> UInt32
    where A: Sequence, B: Sequence, A.Element == UInt8, B.Element == UInt8 {
        try _nkWithDensePair(a, b) { (ap, bp, n) throws(Error) in
            var result: UInt32 = 0
            try _nkCheck(nk_dot_u8_best(ap, bp, nk_size_t(n), &result, Capabilities.cpus.native, nil))
            return result
        }
    }
}

extension UInt8: NumKongAngular {
    public typealias AngularOutput = Float32

    @inlinable @inline(__always)
    public static func angular<A, B>(_ a: A, _ b: B) throws(Error) -> Float32
    where A: Sequence, B: Sequence, A.Element == UInt8, B.Element == UInt8 {
        try _nkWithDensePair(a, b) { (ap, bp, n) throws(Error) in
            var result: Float32 = 0
            try _nkCheck(nk_angular_u8_best(ap, bp, nk_size_t(n), &result, Capabilities.cpus.native, nil))
            return result
        }
    }
}

extension UInt8: NumKongEuclidean {
    public typealias EuclideanOutput = Float32

    @inlinable @inline(__always)
    public static func euclidean<A, B>(_ a: A, _ b: B) throws(Error) -> Float32
    where A: Sequence, B: Sequence, A.Element == UInt8, B.Element == UInt8 {
        try _nkWithDensePair(a, b) { (ap, bp, n) throws(Error) in
            var result: Float32 = 0
            try _nkCheck(nk_euclidean_u8_best(ap, bp, nk_size_t(n), &result, Capabilities.cpus.native, nil))
            return result
        }
    }
}

extension UInt8: NumKongSqEuclidean {
    public typealias SqEuclideanOutput = UInt32

    @inlinable @inline(__always)
    public static func sqeuclidean<A, B>(_ a: A, _ b: B) throws(Error) -> UInt32
    where A: Sequence, B: Sequence, A.Element == UInt8, B.Element == UInt8 {
        try _nkWithDensePair(a, b) { (ap, bp, n) throws(Error) in
            var result: UInt32 = 0
            try _nkCheck(nk_sqeuclidean_u8_best(ap, bp, nk_size_t(n), &result, Capabilities.cpus.native, nil))
            return result
        }
    }
}

extension U4x2: NumKongDot {
    public typealias DotOutput = UInt32

    @inlinable @inline(__always)
    public static func dot<A, B>(_ a: A, _ b: B) throws(Error) -> UInt32
    where A: Sequence, B: Sequence, A.Element == U4x2, B.Element == U4x2 {
        try _nkWithDensePair(a, b) { (ap, bp, n) throws(Error) in
            let aPtr = UnsafeRawPointer(ap).assumingMemoryBound(to: nk_u4x2_t.self)
            let bPtr = UnsafeRawPointer(bp).assumingMemoryBound(to: nk_u4x2_t.self)
            var result: UInt32 = 0
            try _nkCheck(
                nk_dot_u4_best(
                    aPtr, bPtr, nk_size_t(valuesToDimensions(n, nk_u4_k)), &result, Capabilities.cpus.native, nil))
            return result
        }
    }
}

extension U4x2: NumKongAngular {
    public typealias AngularOutput = Float32

    @inlinable @inline(__always)
    public static func angular<A, B>(_ a: A, _ b: B) throws(Error) -> Float32
    where A: Sequence, B: Sequence, A.Element == U4x2, B.Element == U4x2 {
        try _nkWithDensePair(a, b) { (ap, bp, n) throws(Error) in
            let aPtr = UnsafeRawPointer(ap).assumingMemoryBound(to: nk_u4x2_t.self)
            let bPtr = UnsafeRawPointer(bp).assumingMemoryBound(to: nk_u4x2_t.self)
            var result: Float32 = 0
            try _nkCheck(
                nk_angular_u4_best(
                    aPtr, bPtr, nk_size_t(valuesToDimensions(n, nk_u4_k)), &result, Capabilities.cpus.native, nil))
            return result
        }
    }
}

extension U4x2: NumKongEuclidean {
    public typealias EuclideanOutput = Float32

    @inlinable @inline(__always)
    public static func euclidean<A, B>(_ a: A, _ b: B) throws(Error) -> Float32
    where A: Sequence, B: Sequence, A.Element == U4x2, B.Element == U4x2 {
        try _nkWithDensePair(a, b) { (ap, bp, n) throws(Error) in
            let aPtr = UnsafeRawPointer(ap).assumingMemoryBound(to: nk_u4x2_t.self)
            let bPtr = UnsafeRawPointer(bp).assumingMemoryBound(to: nk_u4x2_t.self)
            var result: Float32 = 0
            try _nkCheck(
                nk_euclidean_u4_best(
                    aPtr, bPtr, nk_size_t(valuesToDimensions(n, nk_u4_k)), &result, Capabilities.cpus.native, nil))
            return result
        }
    }
}

extension U4x2: NumKongSqEuclidean {
    public typealias SqEuclideanOutput = UInt32

    @inlinable @inline(__always)
    public static func sqeuclidean<A, B>(_ a: A, _ b: B) throws(Error) -> UInt32
    where A: Sequence, B: Sequence, A.Element == U4x2, B.Element == U4x2 {
        try _nkWithDensePair(a, b) { (ap, bp, n) throws(Error) in
            let aPtr = UnsafeRawPointer(ap).assumingMemoryBound(to: nk_u4x2_t.self)
            let bPtr = UnsafeRawPointer(bp).assumingMemoryBound(to: nk_u4x2_t.self)
            var result: UInt32 = 0
            try _nkCheck(
                nk_sqeuclidean_u4_best(
                    aPtr, bPtr, nk_size_t(valuesToDimensions(n, nk_u4_k)), &result, Capabilities.cpus.native, nil))
            return result
        }
    }
}

extension U1x8: NumKongDot {
    public typealias DotOutput = UInt32

    @inlinable @inline(__always)
    public static func dot<A, B>(_ a: A, _ b: B) throws(Error) -> UInt32
    where A: Sequence, B: Sequence, A.Element == U1x8, B.Element == U1x8 {
        try _nkWithDensePair(a, b) { (ap, bp, n) throws(Error) in
            let aPtr = UnsafeRawPointer(ap).assumingMemoryBound(to: nk_u1x8_t.self)
            let bPtr = UnsafeRawPointer(bp).assumingMemoryBound(to: nk_u1x8_t.self)
            var result: UInt32 = 0
            try _nkCheck(
                nk_dot_u1_best(
                    aPtr, bPtr, nk_size_t(valuesToDimensions(n, nk_u1_k)), &result, Capabilities.cpus.native, nil))
            return result
        }
    }
}

extension U1x8: NumKongSqEuclidean {
    public typealias SqEuclideanOutput = UInt32

    @inlinable @inline(__always)
    public static func sqeuclidean<A, B>(_ a: A, _ b: B) throws(Error) -> UInt32
    where A: Sequence, B: Sequence, A.Element == U1x8, B.Element == U1x8 {
        try _nkWithDensePair(a, b) { (ap, bp, n) throws(Error) in
            let aPtr = UnsafeRawPointer(ap).assumingMemoryBound(to: nk_u1x8_t.self)
            let bPtr = UnsafeRawPointer(bp).assumingMemoryBound(to: nk_u1x8_t.self)
            var result: UInt32 = 0
            try _nkCheck(
                nk_sqeuclidean_u1_best(
                    aPtr, bPtr, nk_size_t(valuesToDimensions(n, nk_u1_k)), &result, Capabilities.cpus.native, nil))
            return result
        }
    }
}

// MARK: - Set Protocols

/// A type that can compute SIMD-accelerated Hamming distances over bit sets.
public protocol NumKongHamming {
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
public protocol NumKongJaccard {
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

extension U1x8: NumKongHamming {
    @inlinable @inline(__always)
    public static func hamming<A, B>(_ a: A, _ b: B) throws(Error) -> UInt32
    where A: Sequence, B: Sequence, A.Element == U1x8, B.Element == U1x8 {
        try _nkWithDensePair(a, b) { (ap, bp, n) throws(Error) in
            let aPtr = UnsafeRawPointer(ap).assumingMemoryBound(to: nk_u1x8_t.self)
            let bPtr = UnsafeRawPointer(bp).assumingMemoryBound(to: nk_u1x8_t.self)
            var result: UInt32 = 0
            try _nkCheck(
                nk_hamming_u1_best(
                    aPtr, bPtr, nk_size_t(valuesToDimensions(n, nk_u1_k)), &result, Capabilities.cpus.native, nil))
            return result
        }
    }
}

extension U1x8: NumKongJaccard {
    @inlinable @inline(__always)
    public static func jaccard<A, B>(_ a: A, _ b: B) throws(Error) -> Float32
    where A: Sequence, B: Sequence, A.Element == U1x8, B.Element == U1x8 {
        try _nkWithDensePair(a, b) { (ap, bp, n) throws(Error) in
            let aPtr = UnsafeRawPointer(ap).assumingMemoryBound(to: nk_u1x8_t.self)
            let bPtr = UnsafeRawPointer(bp).assumingMemoryBound(to: nk_u1x8_t.self)
            var result: Float32 = 0
            try _nkCheck(
                nk_jaccard_u1_best(
                    aPtr, bPtr, nk_size_t(valuesToDimensions(n, nk_u1_k)), &result, Capabilities.cpus.native, nil))
            return result
        }
    }
}

// MARK: - Collection Extensions

extension RandomAccessCollection where Element: NumKongDot {
    /// Computes the SIMD-accelerated dot product with another sequence.
    @inlinable @inline(__always)
    public func dot<B>(_ b: B) throws(Error) -> Element.DotOutput
    where B: Sequence, B.Element == Element {
        try Element.dot(self, b)
    }
}

extension RandomAccessCollection where Element: NumKongAngular {
    /// Computes the SIMD-accelerated angular, or cosine, distance to another sequence.
    @inlinable @inline(__always)
    public func angular<B>(_ b: B) throws(Error) -> Element.AngularOutput
    where B: Sequence, B.Element == Element {
        try Element.angular(self, b)
    }
}

extension RandomAccessCollection where Element: NumKongEuclidean {
    /// Computes the SIMD-accelerated Euclidean distance to another sequence.
    @inlinable @inline(__always)
    public func euclidean<B>(_ b: B) throws(Error) -> Element.EuclideanOutput
    where B: Sequence, B.Element == Element {
        try Element.euclidean(self, b)
    }
}

extension RandomAccessCollection where Element: NumKongSqEuclidean {
    /// Computes the SIMD-accelerated squared Euclidean distance to another sequence.
    @inlinable @inline(__always)
    public func sqeuclidean<B>(_ b: B) throws(Error) -> Element.SqEuclideanOutput
    where B: Sequence, B.Element == Element {
        try Element.sqeuclidean(self, b)
    }
}

extension RandomAccessCollection where Element: NumKongHamming {
    /// Computes the SIMD-accelerated Hamming distance to another sequence.
    @inlinable @inline(__always)
    public func hamming<B>(_ b: B) throws(Error) -> Element.HammingOutput
    where B: Sequence, B.Element == Element {
        try Element.hamming(self, b)
    }
}

extension RandomAccessCollection where Element: NumKongJaccard {
    /// Computes the SIMD-accelerated Jaccard distance to another sequence.
    @inlinable @inline(__always)
    public func jaccard<B>(_ b: B) throws(Error) -> Element.JaccardOutput
    where B: Sequence, B.Element == Element {
        try Element.jaccard(self, b)
    }
}
