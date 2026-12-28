/**
 *  @file swift/MaxSim.swift
 *  @author Ash Vardanian
 *  @date March 14, 2026
 *  @brief Protocol and conformances for late-interaction MaxSim scoring over packed matrices.
 */

import NumKongC

// MARK: - MaxSim Protocol

/// Element type that supports late-interaction MaxSim scoring with packed representations.
public protocol NumKongMaxSimElement {
    /// The type of the score that `MaxSimPackedMatrix.score(_:)` returns.
    associatedtype MaxSimOutput: BinaryFloatingPoint
    static func _nkMaxsimPackSize(_ vectors: Int, _ depth: Int) throws(Error) -> Int
    static func _nkMaxsimPackedShape(_ packed: UnsafeRawPointer, _ vectors: inout Int, _ depth: inout Int) throws(Error)
    static func _nkMaxsimPack(
        _ vectorsData: UnsafePointer<Self>, _ vectorsCount: Int, _ depth: Int, _ stride: Int,
        _ packed: UnsafeMutableRawPointer) throws(Error)
    static func _nkMaxsimPacked(
        _ queryPacked: UnsafeRawPointer, _ docPacked: UnsafeRawPointer, _ result: UnsafeMutablePointer<MaxSimOutput>
    ) throws(Error)
}

// MARK: - MaxSimPackedMatrix

/// The logical shape of a ``MaxSimPackedMatrix``.
public struct MaxSimPackedShape: Equatable, Sendable {
    /// Packed vectors.
    public let vectors: Int
    /// Dimensions per packed vector.
    public let depth: Int
}

/// Owns a packed representation of multi-vector embeddings for MaxSim scoring.
public final class MaxSimPackedMatrix<Element: NumKongMaxSimElement>: @unchecked Sendable {
    @usableFromInline
    let storage: UnsafeMutableRawBufferPointer

    @usableFromInline
    init(storage: UnsafeMutableRawBufferPointer) {
        self.storage = storage
    }

    deinit {
        storage.deallocate()
    }

    /// Lends the packed bytes, header included, to `body`.
    public func withBytes<Result, Failure: Swift.Error>(
        _ body: (RawSpan) throws(Failure) -> Result
    ) throws(Failure) -> Result {
        try body(UnsafeRawBufferPointer(storage).bytes)
    }

    /// Packs a matrix view into the MaxSim-optimized layout.
    public convenience init(packing matrix: MatrixView<Element>) throws(Error) {
        try _nkValidateMatrixView(matrix)
        let bytes = try Element._nkMaxsimPackSize(matrix.rows, matrix.columns)
        guard bytes > 0 else { throw fail(.missingKernel, "no capability sized a pack") }
        self.init(storage: .allocate(byteCount: bytes, alignment: Int(nk_default_alignment_k)))
        try Element._nkMaxsimPack(
            matrix.baseAddress, matrix.rows, matrix.columns, matrix.rowStrideBytes, storage.baseAddress!)
    }

    /// Computes the MaxSim score between this query and a document's packed matrix.
    public func score(_ document: MaxSimPackedMatrix<Element>) throws(Error) -> Element.MaxSimOutput {
        var score: Element.MaxSimOutput = 0
        try Element._nkMaxsimPacked(storage.baseAddress!, document.storage.baseAddress!, &score)
        return score
    }

    /// The packed vector count and depth, read from the buffer's self-describing header.
    public var shape: MaxSimPackedShape {
        get throws(Error) {
            var vectors = 0
            var depth = 0
            try Element._nkMaxsimPackedShape(storage.baseAddress!, &vectors, &depth)
            return MaxSimPackedShape(vectors: vectors, depth: depth)
        }
    }
}

// MARK: - Float32 MaxSim Conformance

extension Float32: NumKongMaxSimElement {
    public typealias MaxSimOutput = Float64

    public static func _nkMaxsimPackSize(_ vectors: Int, _ depth: Int) throws(Error) -> Int {
        var workspace = nk_workspace_t()
        try _nkCheck(
            nk_maxsim_pack_size_f32_best(nk_size_t(vectors), nk_size_t(depth), &workspace, Capabilities.cpus.native))
        return Int(workspace.device.fastest_bytes)
    }

    public static func _nkMaxsimPackedShape(_ packed: UnsafeRawPointer, _ vectors: inout Int, _ depth: inout Int)
        throws(Error)
    {
        var v: nk_size_t = 0
        var d: nk_size_t = 0
        try _nkCheck(nk_maxsim_packed_shape_f32_best(packed, &v, &d, Capabilities.cpus.native, nil))
        vectors = Int(v)
        depth = Int(d)
    }

    public static func _nkMaxsimPack(
        _ vectorsData: UnsafePointer<Float32>, _ vectorsCount: Int, _ depth: Int, _ stride: Int,
        _ packed: UnsafeMutableRawPointer
    ) throws(Error) {
        try _nkCheck(
            nk_maxsim_pack_f32_best(
                vectorsData, nk_size_t(vectorsCount), nk_size_t(depth), nk_size_t(stride), packed,
                Capabilities.cpus.native, nil))
    }

    public static func _nkMaxsimPacked(
        _ queryPacked: UnsafeRawPointer, _ docPacked: UnsafeRawPointer, _ result: UnsafeMutablePointer<Float64>
    ) throws(Error) {
        try _nkCheck(
            nk_maxsim_packed_f32_best(
                queryPacked, docPacked, result, Capabilities.cpus.native, nil))
    }
}

// MARK: - BFloat16 MaxSim Conformance

extension BFloat16: NumKongMaxSimElement {
    public typealias MaxSimOutput = Float32

    public static func _nkMaxsimPackSize(_ vectors: Int, _ depth: Int) throws(Error) -> Int {
        var workspace = nk_workspace_t()
        try _nkCheck(
            nk_maxsim_pack_size_bf16_best(nk_size_t(vectors), nk_size_t(depth), &workspace, Capabilities.cpus.native))
        return Int(workspace.device.fastest_bytes)
    }

    public static func _nkMaxsimPackedShape(_ packed: UnsafeRawPointer, _ vectors: inout Int, _ depth: inout Int)
        throws(Error)
    {
        var v: nk_size_t = 0
        var d: nk_size_t = 0
        try _nkCheck(nk_maxsim_packed_shape_bf16_best(packed, &v, &d, Capabilities.cpus.native, nil))
        vectors = Int(v)
        depth = Int(d)
    }

    public static func _nkMaxsimPack(
        _ vectorsData: UnsafePointer<BFloat16>, _ vectorsCount: Int, _ depth: Int, _ stride: Int,
        _ packed: UnsafeMutableRawPointer
    ) throws(Error) {
        let cPtr = UnsafeRawPointer(vectorsData).assumingMemoryBound(to: nk_bf16_t.self)
        try _nkCheck(
            nk_maxsim_pack_bf16_best(
                cPtr, nk_size_t(vectorsCount), nk_size_t(depth), nk_size_t(stride), packed,
                Capabilities.cpus.native, nil))
    }

    public static func _nkMaxsimPacked(
        _ queryPacked: UnsafeRawPointer, _ docPacked: UnsafeRawPointer, _ result: UnsafeMutablePointer<Float32>
    ) throws(Error) {
        try _nkCheck(
            nk_maxsim_packed_bf16_best(
                queryPacked, docPacked, result, Capabilities.cpus.native, nil))
    }
}

// MARK: - Float16 MaxSim Conformance

#if !((os(macOS) || targetEnvironment(macCatalyst)) && arch(x86_64))
extension Float16: NumKongMaxSimElement {
    public typealias MaxSimOutput = Float32

    public static func _nkMaxsimPackSize(_ vectors: Int, _ depth: Int) throws(Error) -> Int {
        var workspace = nk_workspace_t()
        try _nkCheck(
            nk_maxsim_pack_size_f16_best(nk_size_t(vectors), nk_size_t(depth), &workspace, Capabilities.cpus.native))
        return Int(workspace.device.fastest_bytes)
    }

    public static func _nkMaxsimPackedShape(_ packed: UnsafeRawPointer, _ vectors: inout Int, _ depth: inout Int)
        throws(Error)
    {
        var v: nk_size_t = 0
        var d: nk_size_t = 0
        try _nkCheck(nk_maxsim_packed_shape_f16_best(packed, &v, &d, Capabilities.cpus.native, nil))
        vectors = Int(v)
        depth = Int(d)
    }

    public static func _nkMaxsimPack(
        _ vectorsData: UnsafePointer<Float16>, _ vectorsCount: Int, _ depth: Int, _ stride: Int,
        _ packed: UnsafeMutableRawPointer
    ) throws(Error) {
        let cPtr = UnsafeRawPointer(vectorsData).assumingMemoryBound(to: nk_f16_t.self)
        try _nkCheck(
            nk_maxsim_pack_f16_best(
                cPtr, nk_size_t(vectorsCount), nk_size_t(depth), nk_size_t(stride), packed,
                Capabilities.cpus.native, nil))
    }

    public static func _nkMaxsimPacked(
        _ queryPacked: UnsafeRawPointer, _ docPacked: UnsafeRawPointer, _ result: UnsafeMutablePointer<Float32>
    ) throws(Error) {
        try _nkCheck(
            nk_maxsim_packed_f16_best(
                queryPacked, docPacked, result, Capabilities.cpus.native, nil))
    }
}
#endif
