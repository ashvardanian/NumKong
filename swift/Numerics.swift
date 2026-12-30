/**
 *  @file swift/Numerics.swift
 *  @author Ash Vardanian
 *  @date March 14, 2026
 *  @brief Compact and narrow floating-point scalar types for the NumKong kernels.
 */

import NumKongC

// MARK: - Native Scalars

/// C's short names for Swift's scalars, so a list reads `F64`, `F32`, `F16`, `BF16`, `I8`, `U8`.
public typealias F64 = Float64
public typealias F32 = Float32
#if !((os(macOS) || targetEnvironment(macCatalyst)) && arch(x86_64))
public typealias F16 = Float16
#endif
public typealias I8 = Int8
public typealias I32 = Int32
public typealias U8 = UInt8
public typealias U16 = UInt16
public typealias U32 = UInt32

// MARK: - Shared Helpers: Sequence

/// Logical dimensions held by `values` storage values of `dtype`, mirroring
/// `nk_dimensions_per_value`.
@usableFromInline
internal func valuesToDimensions(_ values: Int, _ dtype: nk_dtype_t) -> Int {
    values * Int(nk_dimensions_per_value(dtype))
}

/// Storage values holding `dimensions` logical dimensions of `dtype`, a multiple of `dtype`'s
/// values per byte.
@usableFromInline
internal func dimensionsToValues(_ dimensions: Int, _ dtype: nk_dtype_t) -> Int {
    dimensions / Int(nk_dimensions_per_value(dtype))
}

@usableFromInline
package func _nkWithDensePair<A: Sequence, B: Sequence, T, R>(
    _ a: A,
    _ b: B,
    _ body: (UnsafePointer<T>, UnsafePointer<T>, Int) throws(Error) -> R
) throws(Error) -> R
where A.Element == T, B.Element == T {
    let lhs = Array(a)
    let rhs = Array(b)
    guard !lhs.isEmpty && lhs.count == rhs.count else {
        throw fail(.unexpectedDimensions, "both sequences must hold the same positive count")
    }
    return try lhs.withUnsafeBufferPointer { (lhsPtr) throws(Error) in
        try rhs.withUnsafeBufferPointer { (rhsPtr) throws(Error) in
            try body(lhsPtr.baseAddress!, rhsPtr.baseAddress!, lhs.count)
        }
    }
}

@usableFromInline
package func _nkWithDensePairRebound<A: Sequence, B: Sequence, E, T, R>(
    _ a: A,
    _ b: B,
    to: T.Type,
    _ body: (UnsafePointer<T>, UnsafePointer<T>, Int) throws(Error) -> R
) throws(Error) -> R
where A.Element == E, B.Element == E {
    try _nkWithDensePair(a, b) { (lhsPtr, rhsPtr, count) throws(Error) in
        let lhsRebound = UnsafeRawPointer(lhsPtr).assumingMemoryBound(to: T.self)
        let rhsRebound = UnsafeRawPointer(rhsPtr).assumingMemoryBound(to: T.self)
        return try body(lhsRebound, rhsRebound, count)
    }
}

@usableFromInline
package func _nkF32ToBf16Bits(_ value: F32) -> U16 {
    var src = value
    var dst: nk_bf16_t = 0
    nk_f32_to_bf16_best(&src, &dst, Capability.cpus.native)
    return U16(dst)
}

@usableFromInline
package func _nkBf16BitsToF32(_ bits: U16) -> F32 {
    var src = nk_bf16_t(bits)
    var dst: F32 = 0
    nk_bf16_to_f32_best(&src, &dst, Capability.cpus.native)
    return dst
}

@usableFromInline
package func _nkF32ToE4M3Bits(_ value: F32) -> U8 {
    var src = value
    var dst: nk_e4m3_t = 0
    nk_f32_to_e4m3_best(&src, &dst, Capability.cpus.native)
    return U8(dst)
}

@usableFromInline
package func _nkE4M3BitsToF32(_ bits: U8) -> F32 {
    var src = nk_e4m3_t(bits)
    var dst: F32 = 0
    nk_e4m3_to_f32_best(&src, &dst, Capability.cpus.native)
    return dst
}

@usableFromInline
package func _nkF32ToE5M2Bits(_ value: F32) -> U8 {
    var src = value
    var dst: nk_e5m2_t = 0
    nk_f32_to_e5m2_best(&src, &dst, Capability.cpus.native)
    return U8(dst)
}

@usableFromInline
package func _nkE5M2BitsToF32(_ bits: U8) -> F32 {
    var src = nk_e5m2_t(bits)
    var dst: F32 = 0
    nk_e5m2_to_f32_best(&src, &dst, Capability.cpus.native)
    return dst
}

@usableFromInline
package func _nkF32ToE2M3Bits(_ value: F32) -> U8 {
    var src = value
    var dst: nk_e2m3_t = 0
    nk_f32_to_e2m3_best(&src, &dst, Capability.cpus.native)
    return U8(dst)
}

@usableFromInline
package func _nkE2M3BitsToF32(_ bits: U8) -> F32 {
    var src = nk_e2m3_t(bits)
    var dst: F32 = 0
    nk_e2m3_to_f32_best(&src, &dst, Capability.cpus.native)
    return dst
}

@usableFromInline
package func _nkF32ToE3M2Bits(_ value: F32) -> U8 {
    var src = value
    var dst: nk_e3m2_t = 0
    nk_f32_to_e3m2_best(&src, &dst, Capability.cpus.native)
    return U8(dst)
}

@usableFromInline
package func _nkE3M2BitsToF32(_ bits: U8) -> F32 {
    var src = nk_e3m2_t(bits)
    var dst: F32 = 0
    nk_e3m2_to_f32_best(&src, &dst, Capability.cpus.native)
    return dst
}

// MARK: - Low-Precision Storage Types

/// Brain floating-point: 16-bit storage with 8-bit exponent, used in ML inference.
@frozen
public struct BF16: Equatable, Hashable, Sendable {
    public var bitPattern: U16

    @inlinable
    public init(bitPattern: U16) {
        self.bitPattern = bitPattern
    }

    @inlinable
    public init(float: F32) {
        self.bitPattern = _nkF32ToBf16Bits(float)
    }

    @inlinable
    public var float: F32 { _nkBf16BitsToF32(bitPattern) }
}

/// FP8 E5M2 format with 5-bit exponent and 2-bit mantissa, used in gradient storage.
@frozen
public struct E5M2: Equatable, Hashable, Sendable {
    public var bitPattern: U8

    @inlinable
    public init(bitPattern: U8) {
        self.bitPattern = bitPattern
    }

    @inlinable
    public init(float: F32) {
        self.bitPattern = _nkF32ToE5M2Bits(float)
    }

    @inlinable
    public var float: F32 { _nkE5M2BitsToF32(bitPattern) }
}

/// FP8 E4M3 format with 4-bit exponent and 3-bit mantissa, used in transformer inference.
@frozen
public struct E4M3: Equatable, Hashable, Sendable {
    public var bitPattern: U8

    @inlinable
    public init(bitPattern: U8) {
        self.bitPattern = bitPattern
    }

    @inlinable
    public init(float: F32) {
        self.bitPattern = _nkF32ToE4M3Bits(float)
    }

    @inlinable
    public var float: F32 { _nkE4M3BitsToF32(bitPattern) }
}

/// MX E3M2 format with 3-bit exponent and 2-bit mantissa.
@frozen
public struct E3M2: Equatable, Hashable, Sendable {
    public var bitPattern: U8

    @inlinable
    public init(bitPattern: U8) {
        self.bitPattern = bitPattern
    }

    @inlinable
    public init(float: F32) {
        self.bitPattern = _nkF32ToE3M2Bits(float)
    }

    @inlinable
    public var float: F32 { _nkE3M2BitsToF32(bitPattern) }
}

/// MX E2M3 format with 2-bit exponent and 3-bit mantissa.
@frozen
public struct E2M3: Equatable, Hashable, Sendable {
    public var bitPattern: U8

    @inlinable
    public init(bitPattern: U8) {
        self.bitPattern = bitPattern
    }

    @inlinable
    public init(float: F32) {
        self.bitPattern = _nkF32ToE2M3Bits(float)
    }

    @inlinable
    public var float: F32 { _nkE2M3BitsToF32(bitPattern) }
}

// MARK: - String Descriptions

private func _hexPad(_ value: some BinaryInteger, width: Int) -> String {
    let s = String(value, radix: 16, uppercase: false)
    return String(repeating: "0", count: max(0, width - s.count)) + s
}

extension BF16: CustomStringConvertible {
    public var description: String { "\(float) [0x\(_hexPad(bitPattern, width: 4))]" }
}

extension E5M2: CustomStringConvertible {
    public var description: String { "\(float) [0x\(_hexPad(bitPattern, width: 2))]" }
}

extension E4M3: CustomStringConvertible {
    public var description: String { "\(float) [0x\(_hexPad(bitPattern, width: 2))]" }
}

extension E3M2: CustomStringConvertible {
    public var description: String { "\(float) [0x\(_hexPad(bitPattern, width: 2))]" }
}

extension E2M3: CustomStringConvertible {
    public var description: String { "\(float) [0x\(_hexPad(bitPattern, width: 2))]" }
}

// MARK: - Float Literals

extension BF16: ExpressibleByFloatLiteral {
    public init(floatLiteral value: F64) {
        self.init(float: F32(value))
    }
}

extension E5M2: ExpressibleByFloatLiteral {
    public init(floatLiteral value: F64) {
        self.init(float: F32(value))
    }
}

extension E4M3: ExpressibleByFloatLiteral {
    public init(floatLiteral value: F64) {
        self.init(float: F32(value))
    }
}

extension E3M2: ExpressibleByFloatLiteral {
    public init(floatLiteral value: F64) {
        self.init(float: F32(value))
    }
}

extension E2M3: ExpressibleByFloatLiteral {
    public init(floatLiteral value: F64) {
        self.init(float: F32(value))
    }
}

// MARK: - Nibble Storage Types

/// Packed pair of 4-bit signed integers, the first in the low nibble, each in -8...7.
@frozen
public struct I4x2: Equatable, Hashable, Sendable {
    public var bitPattern: U8
    @inlinable public init(_ bits: U8) { self.bitPattern = bits }
    @inlinable public init(bitPattern: U8) { self.bitPattern = bitPattern }
    /// Packs two lanes, `first` into the low nibble, keeping the low four bits of each.
    @inlinable public init(first: I8, second: I8) {
        self.bitPattern = (U8(bitPattern: first) & 0x0F) | (U8(bitPattern: second) << 4)
    }
    /// The first lane, in the low nibble, sign-extended.
    @inlinable public var first: I8 { I8(bitPattern: bitPattern << 4) >> 4 }
    /// The second lane, in the high nibble, sign-extended.
    @inlinable public var second: I8 { I8(bitPattern: bitPattern) >> 4 }
}

/// Packed pair of 4-bit unsigned integers, the first in the low nibble, each in 0...15.
@frozen
public struct U4x2: Equatable, Hashable, Sendable {
    public var bitPattern: U8
    @inlinable public init(_ bits: U8) { self.bitPattern = bits }
    @inlinable public init(bitPattern: U8) { self.bitPattern = bitPattern }
    /// Packs two lanes, `first` into the low nibble, keeping the low four bits of each.
    @inlinable public init(first: U8, second: U8) { self.bitPattern = (first & 0x0F) | (second << 4) }
    /// The first lane, in the low nibble.
    @inlinable public var first: U8 { bitPattern & 0x0F }
    /// The second lane, in the high nibble.
    @inlinable public var second: U8 { bitPattern >> 4 }
}

/// Packed pair of 4-bit E2M1 floats, the first in the low nibble, each of 1 sign, 2 exponent and 1
/// mantissa bits.
@frozen
public struct E2M1x2: Equatable, Hashable, Sendable {
    public var bitPattern: U8
    @inlinable public init(_ bits: U8) { self.bitPattern = bits }
    @inlinable public init(bitPattern: U8) { self.bitPattern = bitPattern }
    /// Packs two lane codes, `first` into the low nibble, keeping the low four bits of each.
    @inlinable public init(first: U8, second: U8) { self.bitPattern = (first & 0x0F) | (second << 4) }
    /// The first lane code, in the low nibble.
    @inlinable public var first: U8 { bitPattern & 0x0F }
    /// The second lane code, in the high nibble.
    @inlinable public var second: U8 { bitPattern >> 4 }
}

extension I4x2: CustomStringConvertible {
    public var description: String { "(\(first), \(second)) [0x\(_hexPad(bitPattern, width: 2))]" }
}

extension U4x2: CustomStringConvertible {
    public var description: String { "(\(first), \(second)) [0x\(_hexPad(bitPattern, width: 2))]" }
}

extension E2M1x2: CustomStringConvertible {
    public var description: String { "E2M1x2(0x\(_hexPad(bitPattern, width: 2)))" }
}

// MARK: - Binary Storage Type

/// Packed 8-bit binary vector element for Hamming and Jaccard distance computations.
@frozen
public struct U1x8: Equatable, Hashable, Sendable {
    public var bitPattern: U8
    @inlinable public init(_ bits: U8) { self.bitPattern = bits }
    @inlinable public init(bitPattern: U8) { self.bitPattern = bitPattern }
    @inlinable public var popcount: Int { bitPattern.nonzeroBitCount }
}

extension U1x8: CustomStringConvertible {
    public var description: String {
        let binary = String(bitPattern, radix: 2)
        let padded = String(repeating: "0", count: max(0, 8 - binary.count)) + binary
        return "0b\(padded) [0x\(_hexPad(bitPattern, width: 2))]"
    }
}
