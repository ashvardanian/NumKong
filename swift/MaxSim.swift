/**
 *  @file swift/MaxSim.swift
 *  @author Ash Vardanian
 *  @date March 14, 2026
 *  @brief Protocol and conformances for late-interaction MaxSim scoring over packed matrices.
 */

import NumKongC

// MARK: - MaxSim Protocol

/// Element type that supports late-interaction MaxSim scoring with packed representations.
public protocol MaxSim {
    /// The type of the score that `MaxSimPackedMatrix.maxsimPacked(_:)` returns.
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
public final class MaxSimPackedMatrix<Element: MaxSim>: @unchecked Sendable {
    @usableFromInline
    var storage: UnsafeMutableRawBufferPointer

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
        self.init(storage: UnsafeMutableRawBufferPointer(start: nil, count: 0))
        try assign(matrix)
    }

    /// Repacks `matrix` into this pack, in place when the packed size is unchanged.
    /// A failed refill leaves the contents unspecified.
    public func assign(_ matrix: MatrixView<Element>) throws(Error) {
        try _nkValidateMatrixView(matrix)
        let bytes = try Element._nkMaxsimPackSize(matrix.rows, matrix.columns)
        guard bytes > 0 else { throw fail(.missingKernel, "no capability sized a pack") }
        _nkResizePack(&storage, bytes)
        try Element._nkMaxsimPack(
            matrix.baseAddress, matrix.rows, matrix.columns, matrix.rowStrideBytes, storage.baseAddress!)
    }

    /// Computes the MaxSim score between this query and a document's packed matrix.
    public func maxsimPacked(_ document: MaxSimPackedMatrix<Element>) throws(Error) -> Element.MaxSimOutput {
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

// MARK: - F32 MaxSim Conformance

extension F32: MaxSim {
    public typealias MaxSimOutput = F64

    public static func _nkMaxsimPackSize(_ vectors: Int, _ depth: Int) throws(Error) -> Int {
        var workspace = nk_workspace_t()
        try _nkCheck(
            nk_maxsim_pack_size_f32_best(nk_size_t(vectors), nk_size_t(depth), &workspace, Capability.cpus.native))
        return Int(workspace.device.fastest_bytes)
    }

    public static func _nkMaxsimPackedShape(_ packed: UnsafeRawPointer, _ vectors: inout Int, _ depth: inout Int)
        throws(Error)
    {
        var v: nk_size_t = 0
        var d: nk_size_t = 0
        try _nkCheck(nk_maxsim_packed_shape_f32_best(packed, &v, &d, Capability.cpus.native, nil))
        vectors = Int(v)
        depth = Int(d)
    }

    public static func _nkMaxsimPack(
        _ vectorsData: UnsafePointer<F32>, _ vectorsCount: Int, _ depth: Int, _ stride: Int,
        _ packed: UnsafeMutableRawPointer
    ) throws(Error) {
        try _nkCheck(
            nk_maxsim_pack_f32_best(
                vectorsData, nk_size_t(vectorsCount), nk_size_t(depth), nk_size_t(stride), packed,
                Capability.cpus.native, nil))
    }

    public static func _nkMaxsimPacked(
        _ queryPacked: UnsafeRawPointer, _ docPacked: UnsafeRawPointer, _ result: UnsafeMutablePointer<F64>
    ) throws(Error) {
        try _nkCheck(
            nk_maxsim_packed_f32_best(
                queryPacked, docPacked, result, Capability.cpus.native, nil))
    }
}

// MARK: - BF16 MaxSim Conformance

extension BF16: MaxSim {
    public typealias MaxSimOutput = F32

    public static func _nkMaxsimPackSize(_ vectors: Int, _ depth: Int) throws(Error) -> Int {
        var workspace = nk_workspace_t()
        try _nkCheck(
            nk_maxsim_pack_size_bf16_best(nk_size_t(vectors), nk_size_t(depth), &workspace, Capability.cpus.native))
        return Int(workspace.device.fastest_bytes)
    }

    public static func _nkMaxsimPackedShape(_ packed: UnsafeRawPointer, _ vectors: inout Int, _ depth: inout Int)
        throws(Error)
    {
        var v: nk_size_t = 0
        var d: nk_size_t = 0
        try _nkCheck(nk_maxsim_packed_shape_bf16_best(packed, &v, &d, Capability.cpus.native, nil))
        vectors = Int(v)
        depth = Int(d)
    }

    public static func _nkMaxsimPack(
        _ vectorsData: UnsafePointer<BF16>, _ vectorsCount: Int, _ depth: Int, _ stride: Int,
        _ packed: UnsafeMutableRawPointer
    ) throws(Error) {
        let cPtr = UnsafeRawPointer(vectorsData).assumingMemoryBound(to: nk_bf16_t.self)
        try _nkCheck(
            nk_maxsim_pack_bf16_best(
                cPtr, nk_size_t(vectorsCount), nk_size_t(depth), nk_size_t(stride), packed,
                Capability.cpus.native, nil))
    }

    public static func _nkMaxsimPacked(
        _ queryPacked: UnsafeRawPointer, _ docPacked: UnsafeRawPointer, _ result: UnsafeMutablePointer<F32>
    ) throws(Error) {
        try _nkCheck(
            nk_maxsim_packed_bf16_best(
                queryPacked, docPacked, result, Capability.cpus.native, nil))
    }
}

// MARK: - F16 MaxSim Conformance

#if !((os(macOS) || targetEnvironment(macCatalyst)) && arch(x86_64))
extension F16: MaxSim {
    public typealias MaxSimOutput = F32

    public static func _nkMaxsimPackSize(_ vectors: Int, _ depth: Int) throws(Error) -> Int {
        var workspace = nk_workspace_t()
        try _nkCheck(
            nk_maxsim_pack_size_f16_best(nk_size_t(vectors), nk_size_t(depth), &workspace, Capability.cpus.native))
        return Int(workspace.device.fastest_bytes)
    }

    public static func _nkMaxsimPackedShape(_ packed: UnsafeRawPointer, _ vectors: inout Int, _ depth: inout Int)
        throws(Error)
    {
        var v: nk_size_t = 0
        var d: nk_size_t = 0
        try _nkCheck(nk_maxsim_packed_shape_f16_best(packed, &v, &d, Capability.cpus.native, nil))
        vectors = Int(v)
        depth = Int(d)
    }

    public static func _nkMaxsimPack(
        _ vectorsData: UnsafePointer<F16>, _ vectorsCount: Int, _ depth: Int, _ stride: Int,
        _ packed: UnsafeMutableRawPointer
    ) throws(Error) {
        let cPtr = UnsafeRawPointer(vectorsData).assumingMemoryBound(to: nk_f16_t.self)
        try _nkCheck(
            nk_maxsim_pack_f16_best(
                cPtr, nk_size_t(vectorsCount), nk_size_t(depth), nk_size_t(stride), packed,
                Capability.cpus.native, nil))
    }

    public static func _nkMaxsimPacked(
        _ queryPacked: UnsafeRawPointer, _ docPacked: UnsafeRawPointer, _ result: UnsafeMutablePointer<F32>
    ) throws(Error) {
        try _nkCheck(
            nk_maxsim_packed_f16_best(
                queryPacked, docPacked, result, Capability.cpus.native, nil))
    }
}
#endif
