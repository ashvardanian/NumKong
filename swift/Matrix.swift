/**
 *  @file swift/Matrix.swift
 *  @author Ash Vardanian
 *  @date March 14, 2026
 *  @brief Views, spans, and protocols for row-major matrices and packed kernel right-hand sides.
 */

import NumKongC

/// Non-owning, immutable view over a row-major matrix stored in contiguous memory.
public struct MatrixView<Element> {
    public let baseAddress: UnsafePointer<Element>
    public let rows: Int
    public let columns: Int
    public let rowStrideBytes: Int

    @inlinable
    public init(
        baseAddress: UnsafePointer<Element>,
        rows: Int,
        columns: Int,
        rowStrideBytes: Int? = nil
    ) {
        self.baseAddress = baseAddress
        self.rows = rows
        self.columns = columns
        self.rowStrideBytes = rowStrideBytes ?? columns * MemoryLayout<Element>.stride
    }
}

/// Non-owning, mutable view over a row-major matrix stored in contiguous memory.
public struct MatrixSpan<Element> {
    public let baseAddress: UnsafeMutablePointer<Element>
    public let rows: Int
    public let columns: Int
    public let rowStrideBytes: Int

    @inlinable
    public init(
        baseAddress: UnsafeMutablePointer<Element>,
        rows: Int,
        columns: Int,
        rowStrideBytes: Int? = nil
    ) {
        self.baseAddress = baseAddress
        self.rows = rows
        self.columns = columns
        self.rowStrideBytes = rowStrideBytes ?? columns * MemoryLayout<Element>.stride
    }
}

// MARK: - DotsPackedMatrix

/// The logical shape of a ``DotsPackedMatrix``.
public struct DotsPackedShape: Equatable, Sendable {
    /// Packed rows, each a column of the product.
    public let columns: Int
    /// Dimensions per packed row.
    public let depth: Int
}

/// Owns a kernel-optimized packed copy of a matrix for batch distance computations.
public final class DotsPackedMatrix<Element>: @unchecked Sendable {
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
}

/// Keeps a pack's memory when its size is unchanged, so a refill of the same shape stays in place.
@usableFromInline
func _nkResizePack(_ storage: inout UnsafeMutableRawBufferPointer, _ bytes: Int) {
    guard storage.count != bytes else { return }
    storage.deallocate()
    storage = .allocate(byteCount: bytes, alignment: Int(nk_default_alignment_k))
}

// MARK: - Validation

@usableFromInline
func _nkValidateMatrixView<Element>(_ matrix: MatrixView<Element>) throws(Error) {
    guard matrix.rows > 0 && matrix.columns > 0 else {
        throw fail(.unexpectedDimensions, "rows and columns must be positive")
    }
    let minStride = matrix.columns * MemoryLayout<Element>.stride
    guard matrix.rowStrideBytes >= minStride else {
        throw fail(.unexpectedDimensions, "the row stride is shorter than a row")
    }
}

@usableFromInline
func _nkValidateMatrixSpan<Element>(_ matrix: MatrixSpan<Element>) throws(Error) {
    try _nkValidateMatrixView(
        MatrixView(
            baseAddress: matrix.baseAddress, rows: matrix.rows, columns: matrix.columns,
            rowStrideBytes: matrix.rowStrideBytes))
}

// MARK: - Dots Protocol

/// Element type that supports batch dot-product matrix operations.
public protocol Dots {
    /// The element type of the result matrices that `dotsPacked` and `dotsSymmetric` write.
    associatedtype DotsOutput

    static func _nkDotsPackSize(_ n: Int, _ k: Int) throws(Error) -> Int
    static func _nkDotsPackedShape(_ packed: UnsafeRawPointer, _ columns: inout Int, _ depth: inout Int) throws(Error)
    static func _nkDotsPack(
        _ b: UnsafePointer<Self>, _ n: Int, _ k: Int, _ bStride: Int, _ packed: UnsafeMutableRawPointer) throws(Error)
    static func _nkDotsPacked(
        _ a: UnsafePointer<Self>,
        _ bPacked: UnsafeRawPointer,
        _ c: UnsafeMutablePointer<DotsOutput>,
        _ m: Int,
        _ n: Int,
        _ k: Int,
        _ aStride: Int,
        _ cStride: Int
    ) throws(Error)
    static func _nkDotsSymmetric(
        _ vectors: UnsafePointer<Self>,
        _ result: UnsafeMutablePointer<DotsOutput>,
        _ nVectors: Int,
        _ depth: Int,
        _ stride: Int,
        _ resultStride: Int,
        _ rowsBegin: Int,
        _ rowsEnd: Int
    ) throws(Error)
}

// MARK: - Spatials Protocol

/// Element type that supports batch angular and Euclidean matrix operations.
public protocol Spatials: Dots {
    /// The element type of the result matrices of the angular and Euclidean batch functions.
    associatedtype SpatialOutput

    static func _nkAngularsPacked(
        _ a: UnsafePointer<Self>,
        _ bPacked: UnsafeRawPointer,
        _ result: UnsafeMutablePointer<SpatialOutput>,
        _ rows: Int,
        _ columns: Int,
        _ depth: Int,
        _ aStride: Int,
        _ rStride: Int
    ) throws(Error)
    static func _nkEuclideansPacked(
        _ a: UnsafePointer<Self>,
        _ bPacked: UnsafeRawPointer,
        _ result: UnsafeMutablePointer<SpatialOutput>,
        _ rows: Int,
        _ columns: Int,
        _ depth: Int,
        _ aStride: Int,
        _ rStride: Int
    ) throws(Error)
    static func _nkAngularsSymmetric(
        _ vectors: UnsafePointer<Self>,
        _ result: UnsafeMutablePointer<SpatialOutput>,
        _ nVectors: Int,
        _ depth: Int,
        _ stride: Int,
        _ resultStride: Int,
        _ rowsBegin: Int,
        _ rowsEnd: Int
    ) throws(Error)
    static func _nkEuclideansSymmetric(
        _ vectors: UnsafePointer<Self>,
        _ result: UnsafeMutablePointer<SpatialOutput>,
        _ nVectors: Int,
        _ depth: Int,
        _ stride: Int,
        _ resultStride: Int,
        _ rowsBegin: Int,
        _ rowsEnd: Int
    ) throws(Error)
}

// MARK: - Sets Protocol

/// Element type that supports batch Hamming and Jaccard matrix operations.
public protocol Sets: Dots {
    /// The element type of the result matrices that `hammingsPacked` and `hammingsSymmetric` write.
    associatedtype HammingOutput
    /// The element type of the result matrices that `jaccardsPacked` and `jaccardsSymmetric` write.
    associatedtype JaccardOutput

    static func _nkHammingsPacked(
        _ a: UnsafePointer<Self>,
        _ bPacked: UnsafeRawPointer,
        _ result: UnsafeMutablePointer<HammingOutput>,
        _ rows: Int,
        _ columns: Int,
        _ depth: Int,
        _ aStride: Int,
        _ rStride: Int
    ) throws(Error)
    static func _nkHammingsSymmetric(
        _ vectors: UnsafePointer<Self>,
        _ result: UnsafeMutablePointer<HammingOutput>,
        _ nVectors: Int,
        _ depth: Int,
        _ stride: Int,
        _ resultStride: Int,
        _ rowsBegin: Int,
        _ rowsEnd: Int
    ) throws(Error)
    static func _nkJaccardsPacked(
        _ a: UnsafePointer<Self>,
        _ bPacked: UnsafeRawPointer,
        _ result: UnsafeMutablePointer<JaccardOutput>,
        _ rows: Int,
        _ columns: Int,
        _ depth: Int,
        _ aStride: Int,
        _ rStride: Int
    ) throws(Error)
    static func _nkJaccardsSymmetric(
        _ vectors: UnsafePointer<Self>,
        _ result: UnsafeMutablePointer<JaccardOutput>,
        _ nVectors: Int,
        _ depth: Int,
        _ stride: Int,
        _ resultStride: Int,
        _ rowsBegin: Int,
        _ rowsEnd: Int
    ) throws(Error)
}

// MARK: - Gradients Protocols

/// Element type whose packs also build from a transpose, read as depth rows of columns values.
public protocol DotsTransposed: Dots {
    static func _nkDotsPackTransposed(
        _ b: UnsafePointer<Self>, _ n: Int, _ k: Int, _ bStride: Int, _ packed: UnsafeMutableRawPointer) throws(Error)
}

/// Element type with F32 gradients of its packed dot products.
public protocol DotsGradients: DotsTransposed where DotsOutput == F32 {
    static func _nkNarrow(_ values: UnsafePointer<F32>, _ narrowed: UnsafeMutablePointer<Self>, _ count: Int)
        throws(Error)
    static func _nkDotsPackedGradients(
        _ cGradient: UnsafePointer<F32>,
        _ a: UnsafePointer<Self>,
        _ bGradient: UnsafeMutablePointer<F32>,
        _ rows: Int,
        _ columns: Int,
        _ depth: Int,
        _ cGradientStride: Int,
        _ aStride: Int,
        _ bGradientStride: Int
    ) throws(Error)
}

// MARK: - DotsPackedMatrix Packing

extension DotsPackedMatrix where Element: Dots {
    /// Packs the given matrix view into a kernel-optimized layout for batch dot products.
    public convenience init(packing matrix: MatrixView<Element>) throws(Error) {
        self.init(storage: UnsafeMutableRawBufferPointer(start: nil, count: 0))
        try assign(matrix)
    }

    /// Repacks `matrix` into this pack, in place when the packed size is unchanged.
    /// A failed refill leaves the contents unspecified.
    public func assign(_ matrix: MatrixView<Element>) throws(Error) {
        try _nkValidateMatrixView(matrix)
        let bytes = try Element._nkDotsPackSize(matrix.rows, matrix.columns)
        guard bytes > 0 else { throw fail(.missingKernel, "no capability sized a pack") }
        _nkResizePack(&storage, bytes)
        try Element._nkDotsPack(
            matrix.baseAddress, matrix.rows, matrix.columns, matrix.rowStrideBytes, storage.baseAddress!)
    }

    /// The packed columns and depth, read from the buffer's self-describing header.
    public var shape: DotsPackedShape {
        get throws(Error) {
            var columns = 0
            var depth = 0
            try Element._nkDotsPackedShape(storage.baseAddress!, &columns, &depth)
            return DotsPackedShape(columns: columns, depth: depth)
        }
    }
}

extension DotsPackedMatrix where Element: DotsTransposed {
    /// Packs the transpose of `matrix`, read as __[depth,columns]__, so a weight W of y = x × Wᵀ
    /// packs straight from W for `dotsPackedGradients`.
    public convenience init(packingTransposed matrix: MatrixView<Element>) throws(Error) {
        self.init(storage: UnsafeMutableRawBufferPointer(start: nil, count: 0))
        try assignTransposed(matrix)
    }

    /// Repacks the transpose of `matrix` into this pack, as ``assign(_:)`` repacks its rows.
    public func assignTransposed(_ matrix: MatrixView<Element>) throws(Error) {
        try _nkValidateMatrixView(matrix)
        let bytes = try Element._nkDotsPackSize(matrix.columns, matrix.rows)
        guard bytes > 0 else { throw fail(.missingKernel, "no capability sized a pack") }
        _nkResizePack(&storage, bytes)
        try Element._nkDotsPackTransposed(
            matrix.baseAddress, matrix.columns, matrix.rows, matrix.rowStrideBytes, storage.baseAddress!)
    }
}

// MARK: - Dots Functions

/// Computes dot products between each row of `a` and every row packed in `bPacked`.
@inlinable
public func dotsPacked<Element: Dots>(
    _ a: MatrixView<Element>,
    _ bPacked: DotsPackedMatrix<Element>,
    _ result: inout MatrixSpan<Element.DotsOutput>
) throws(Error) {
    try _nkValidateMatrixView(a)
    try _nkValidateMatrixSpan(result)

    guard result.rows == a.rows else {
        throw fail(.unexpectedDimensions, "the result shape does not match the operands")
    }

    try Element._nkDotsPacked(
        a.baseAddress,
        bPacked.storage.baseAddress!,
        result.baseAddress,
        a.rows,
        result.columns,
        a.columns,
        a.rowStrideBytes,
        result.rowStrideBytes
    )
}

/// Computes both F32 gradients of c = a × bᵀ from `cGradient`, with `bTransposed` packed by
/// `DotsPackedMatrix(packingTransposed: b)`. The gradient of `a` narrows `cGradient` into `Element`
/// and multiplies it by `bTransposed`, as mixed-precision training does, and the gradient of `b`
/// sums `cGradient` times `a` over the rows in F32, overwriting `bGradient`.
@inlinable
public func dotsPackedGradients<Element: DotsGradients>(
    _ a: MatrixView<Element>,
    _ bTransposed: DotsPackedMatrix<Element>,
    _ cGradient: MatrixView<F32>,
    _ aGradient: inout MatrixSpan<F32>,
    _ bGradient: inout MatrixSpan<F32>
) throws(Error) {
    try _nkValidateMatrixView(a)
    try _nkValidateMatrixView(cGradient)
    try _nkValidateMatrixSpan(aGradient)
    try _nkValidateMatrixSpan(bGradient)

    let shape = try bTransposed.shape
    let (rows, columns, depth) = (a.rows, shape.depth, shape.columns)
    guard a.columns == depth && cGradient.rows == rows && cGradient.columns == columns else {
        throw fail(.unexpectedDimensions, "the operands do not match the transposed pack")
    }
    guard
        aGradient.rows == rows && aGradient.columns == depth && bGradient.rows == columns
            && bGradient.columns == depth
    else { throw fail(.unexpectedDimensions, "the gradient shapes do not match the operands") }

    let narrowed = UnsafeMutablePointer<Element>.allocate(capacity: columns)
    defer { narrowed.deallocate() }
    for row in 0..<rows {
        let cGradientRow = UnsafeRawPointer(cGradient.baseAddress) + row * cGradient.rowStrideBytes
        let aGradientRow = UnsafeMutableRawPointer(aGradient.baseAddress) + row * aGradient.rowStrideBytes
        try Element._nkNarrow(cGradientRow.assumingMemoryBound(to: F32.self), narrowed, columns)
        try Element._nkDotsPacked(
            UnsafePointer(narrowed),
            bTransposed.storage.baseAddress!,
            aGradientRow.assumingMemoryBound(to: F32.self),
            1,
            depth,
            columns,
            columns * MemoryLayout<Element>.stride,
            aGradient.rowStrideBytes
        )
    }
    try Element._nkDotsPackedGradients(
        cGradient.baseAddress,
        a.baseAddress,
        bGradient.baseAddress,
        rows,
        columns,
        depth,
        cGradient.rowStrideBytes,
        a.rowStrideBytes,
        bGradient.rowStrideBytes
    )
}

/// Computes the symmetric dot-product matrix for all row pairs in `vectors`.
@inlinable
public func dotsSymmetric<Element: Dots>(
    _ vectors: MatrixView<Element>,
    _ result: inout MatrixSpan<Element.DotsOutput>,
    rowsBegin: Int = 0,
    rowsEnd: Int? = nil
) throws(Error) {
    try _nkValidateMatrixView(vectors)
    try _nkValidateMatrixSpan(result)

    guard result.rows == vectors.rows && result.columns == vectors.rows else {
        throw fail(.unexpectedDimensions, "the result shape does not match the operands")
    }

    let resolvedRowsEnd = rowsEnd ?? vectors.rows
    guard rowsBegin >= 0 && rowsBegin <= resolvedRowsEnd && resolvedRowsEnd <= vectors.rows else {
        throw fail(.unexpectedDimensions, "the row window exceeds the matrix")
    }

    try Element._nkDotsSymmetric(
        vectors.baseAddress,
        result.baseAddress,
        vectors.rows,
        vectors.columns,
        vectors.rowStrideBytes,
        result.rowStrideBytes,
        rowsBegin,
        resolvedRowsEnd
    )
}

// MARK: - Spatials Functions

/// Computes angular distances between each row of `a` and every row packed in `bPacked`.
@inlinable
public func angularsPacked<Element: Spatials>(
    _ a: MatrixView<Element>,
    _ bPacked: DotsPackedMatrix<Element>,
    _ result: inout MatrixSpan<Element.SpatialOutput>
) throws(Error) {
    try _nkValidateMatrixView(a)
    try _nkValidateMatrixSpan(result)

    guard result.rows == a.rows else {
        throw fail(.unexpectedDimensions, "the result shape does not match the operands")
    }

    try Element._nkAngularsPacked(
        a.baseAddress,
        bPacked.storage.baseAddress!,
        result.baseAddress,
        a.rows,
        result.columns,
        a.columns,
        a.rowStrideBytes,
        result.rowStrideBytes
    )
}

/// Computes Euclidean distances between each row of `a` and every row packed in `bPacked`.
@inlinable
public func euclideansPacked<Element: Spatials>(
    _ a: MatrixView<Element>,
    _ bPacked: DotsPackedMatrix<Element>,
    _ result: inout MatrixSpan<Element.SpatialOutput>
) throws(Error) {
    try _nkValidateMatrixView(a)
    try _nkValidateMatrixSpan(result)

    guard result.rows == a.rows else {
        throw fail(.unexpectedDimensions, "the result shape does not match the operands")
    }

    try Element._nkEuclideansPacked(
        a.baseAddress,
        bPacked.storage.baseAddress!,
        result.baseAddress,
        a.rows,
        result.columns,
        a.columns,
        a.rowStrideBytes,
        result.rowStrideBytes
    )
}

/// Computes the symmetric angular-distance matrix for all row pairs in `vectors`.
@inlinable
public func angularsSymmetric<Element: Spatials>(
    _ vectors: MatrixView<Element>,
    _ result: inout MatrixSpan<Element.SpatialOutput>,
    rowsBegin: Int = 0,
    rowsEnd: Int? = nil
) throws(Error) {
    try _nkValidateMatrixView(vectors)
    try _nkValidateMatrixSpan(result)

    guard result.rows == vectors.rows && result.columns == vectors.rows else {
        throw fail(.unexpectedDimensions, "the result shape does not match the operands")
    }

    let resolvedRowsEnd = rowsEnd ?? vectors.rows
    guard rowsBegin >= 0 && rowsBegin <= resolvedRowsEnd && resolvedRowsEnd <= vectors.rows else {
        throw fail(.unexpectedDimensions, "the row window exceeds the matrix")
    }

    try Element._nkAngularsSymmetric(
        vectors.baseAddress,
        result.baseAddress,
        vectors.rows,
        vectors.columns,
        vectors.rowStrideBytes,
        result.rowStrideBytes,
        rowsBegin,
        resolvedRowsEnd
    )
}

/// Computes the symmetric Euclidean-distance matrix for all row pairs in `vectors`.
@inlinable
public func euclideansSymmetric<Element: Spatials>(
    _ vectors: MatrixView<Element>,
    _ result: inout MatrixSpan<Element.SpatialOutput>,
    rowsBegin: Int = 0,
    rowsEnd: Int? = nil
) throws(Error) {
    try _nkValidateMatrixView(vectors)
    try _nkValidateMatrixSpan(result)

    guard result.rows == vectors.rows && result.columns == vectors.rows else {
        throw fail(.unexpectedDimensions, "the result shape does not match the operands")
    }

    let resolvedRowsEnd = rowsEnd ?? vectors.rows
    guard rowsBegin >= 0 && rowsBegin <= resolvedRowsEnd && resolvedRowsEnd <= vectors.rows else {
        throw fail(.unexpectedDimensions, "the row window exceeds the matrix")
    }

    try Element._nkEuclideansSymmetric(
        vectors.baseAddress,
        result.baseAddress,
        vectors.rows,
        vectors.columns,
        vectors.rowStrideBytes,
        result.rowStrideBytes,
        rowsBegin,
        resolvedRowsEnd
    )
}

// MARK: - Sets Functions

/// Computes Hamming distances between each row of `a` and every row packed in `bPacked`.
@inlinable
public func hammingsPacked<Element: Sets>(
    _ a: MatrixView<Element>,
    _ bPacked: DotsPackedMatrix<Element>,
    _ result: inout MatrixSpan<Element.HammingOutput>
) throws(Error) {
    try _nkValidateMatrixView(a)
    try _nkValidateMatrixSpan(result)

    guard result.rows == a.rows else {
        throw fail(.unexpectedDimensions, "the result shape does not match the operands")
    }

    try Element._nkHammingsPacked(
        a.baseAddress,
        bPacked.storage.baseAddress!,
        result.baseAddress,
        a.rows,
        result.columns,
        a.columns,
        a.rowStrideBytes,
        result.rowStrideBytes
    )
}

/// Computes the symmetric Hamming-distance matrix for all row pairs in `vectors`.
@inlinable
public func hammingsSymmetric<Element: Sets>(
    _ vectors: MatrixView<Element>,
    _ result: inout MatrixSpan<Element.HammingOutput>,
    rowsBegin: Int = 0,
    rowsEnd: Int? = nil
) throws(Error) {
    try _nkValidateMatrixView(vectors)
    try _nkValidateMatrixSpan(result)

    guard result.rows == vectors.rows && result.columns == vectors.rows else {
        throw fail(.unexpectedDimensions, "the result shape does not match the operands")
    }

    let resolvedRowsEnd = rowsEnd ?? vectors.rows
    guard rowsBegin >= 0 && rowsBegin <= resolvedRowsEnd && resolvedRowsEnd <= vectors.rows else {
        throw fail(.unexpectedDimensions, "the row window exceeds the matrix")
    }

    try Element._nkHammingsSymmetric(
        vectors.baseAddress,
        result.baseAddress,
        vectors.rows,
        vectors.columns,
        vectors.rowStrideBytes,
        result.rowStrideBytes,
        rowsBegin,
        resolvedRowsEnd
    )
}

/// Computes Jaccard distances between each row of `a` and every row packed in `bPacked`.
@inlinable
public func jaccardsPacked<Element: Sets>(
    _ a: MatrixView<Element>,
    _ bPacked: DotsPackedMatrix<Element>,
    _ result: inout MatrixSpan<Element.JaccardOutput>
) throws(Error) {
    try _nkValidateMatrixView(a)
    try _nkValidateMatrixSpan(result)

    guard result.rows == a.rows else {
        throw fail(.unexpectedDimensions, "the result shape does not match the operands")
    }

    try Element._nkJaccardsPacked(
        a.baseAddress,
        bPacked.storage.baseAddress!,
        result.baseAddress,
        a.rows,
        result.columns,
        a.columns,
        a.rowStrideBytes,
        result.rowStrideBytes
    )
}

/// Computes the symmetric Jaccard-distance matrix for all row pairs in `vectors`.
@inlinable
public func jaccardsSymmetric<Element: Sets>(
    _ vectors: MatrixView<Element>,
    _ result: inout MatrixSpan<Element.JaccardOutput>,
    rowsBegin: Int = 0,
    rowsEnd: Int? = nil
) throws(Error) {
    try _nkValidateMatrixView(vectors)
    try _nkValidateMatrixSpan(result)

    guard result.rows == vectors.rows && result.columns == vectors.rows else {
        throw fail(.unexpectedDimensions, "the result shape does not match the operands")
    }

    let resolvedRowsEnd = rowsEnd ?? vectors.rows
    guard rowsBegin >= 0 && rowsBegin <= resolvedRowsEnd && resolvedRowsEnd <= vectors.rows else {
        throw fail(.unexpectedDimensions, "the row window exceeds the matrix")
    }

    try Element._nkJaccardsSymmetric(
        vectors.baseAddress,
        result.baseAddress,
        vectors.rows,
        vectors.columns,
        vectors.rowStrideBytes,
        result.rowStrideBytes,
        rowsBegin,
        resolvedRowsEnd
    )
}

// MARK: - Kernel Bindings: F64

extension F64: Dots {
    public typealias DotsOutput = F64

    public static func _nkDotsPackSize(_ n: Int, _ k: Int) throws(Error) -> Int {
        var workspace = nk_workspace_t()
        try _nkCheck(nk_dots_pack_size_f64_best(nk_size_t(n), nk_size_t(k), &workspace, Capability.cpus.native))
        return Int(workspace.device.fastest_bytes)
    }

    public static func _nkDotsPackedShape(_ packed: UnsafeRawPointer, _ columns: inout Int, _ depth: inout Int)
        throws(Error)
    {
        var w: nk_size_t = 0
        var d: nk_size_t = 0
        try _nkCheck(nk_dots_packed_shape_f64_best(packed, &w, &d, Capability.cpus.native, nil))
        columns = Int(w)
        depth = Int(d)
    }

    public static func _nkDotsPack(
        _ b: UnsafePointer<F64>, _ n: Int, _ k: Int, _ bStride: Int, _ packed: UnsafeMutableRawPointer
    ) throws(Error) {
        try _nkCheck(
            nk_dots_pack_f64_best(
                b,
                nk_size_t(n), nk_size_t(k), nk_size_t(bStride), packed, 0, nk_size_t(n),
                Capability.cpus.native, nil))
    }

    public static func _nkDotsPacked(
        _ a: UnsafePointer<F64>, _ bPacked: UnsafeRawPointer, _ c: UnsafeMutablePointer<F64>, _ m: Int,
        _ n: Int, _ k: Int, _ aStride: Int, _ cStride: Int
    ) throws(Error) {
        try _nkCheck(
            nk_dots_packed_f64_best(
                a,
                bPacked, c, nk_size_t(m), nk_size_t(n), nk_size_t(k), nk_size_t(aStride), nk_size_t(cStride),
                nil, 0, Capability.cpus.native, nil))
    }

    public static func _nkDotsSymmetric(
        _ vectors: UnsafePointer<F64>, _ result: UnsafeMutablePointer<F64>, _ nVectors: Int, _ depth: Int,
        _ stride: Int, _ resultStride: Int, _ rowsBegin: Int, _ rowsEnd: Int
    ) throws(Error) {
        try _nkCheck(
            nk_dots_symmetric_f64_best(
                vectors,
                nk_size_t(nVectors), nk_size_t(depth), nk_size_t(stride), result, nk_size_t(resultStride),
                nk_size_t(rowsBegin), nk_size_t(rowsEnd), nil, 0, Capability.cpus.native, nil))
    }
}

extension F64: Spatials {
    public typealias SpatialOutput = F64

    public static func _nkAngularsPacked(
        _ a: UnsafePointer<F64>, _ bPacked: UnsafeRawPointer, _ result: UnsafeMutablePointer<F64>, _ rows: Int,
        _ columns: Int, _ depth: Int, _ aStride: Int, _ rStride: Int
    ) throws(Error) {
        try _nkCheck(
            nk_angulars_packed_f64_best(
                a,
                bPacked, result, nk_size_t(rows), nk_size_t(columns), nk_size_t(depth), nk_size_t(aStride),
                nk_size_t(rStride), nil, 0, Capability.cpus.native, nil))
    }

    public static func _nkEuclideansPacked(
        _ a: UnsafePointer<F64>, _ bPacked: UnsafeRawPointer, _ result: UnsafeMutablePointer<F64>, _ rows: Int,
        _ columns: Int, _ depth: Int, _ aStride: Int, _ rStride: Int
    ) throws(Error) {
        try _nkCheck(
            nk_euclideans_packed_f64_best(
                a,
                bPacked, result, nk_size_t(rows), nk_size_t(columns), nk_size_t(depth), nk_size_t(aStride),
                nk_size_t(rStride), nil, 0, Capability.cpus.native, nil))
    }

    public static func _nkAngularsSymmetric(
        _ vectors: UnsafePointer<F64>, _ result: UnsafeMutablePointer<F64>, _ nVectors: Int, _ depth: Int,
        _ stride: Int, _ resultStride: Int, _ rowsBegin: Int, _ rowsEnd: Int
    ) throws(Error) {
        try _nkCheck(
            nk_angulars_symmetric_f64_best(
                vectors,
                nk_size_t(nVectors), nk_size_t(depth), nk_size_t(stride), result, nk_size_t(resultStride),
                nk_size_t(rowsBegin), nk_size_t(rowsEnd), nil, 0, Capability.cpus.native, nil))
    }

    public static func _nkEuclideansSymmetric(
        _ vectors: UnsafePointer<F64>, _ result: UnsafeMutablePointer<F64>, _ nVectors: Int, _ depth: Int,
        _ stride: Int, _ resultStride: Int, _ rowsBegin: Int, _ rowsEnd: Int
    ) throws(Error) {
        try _nkCheck(
            nk_euclideans_symmetric_f64_best(
                vectors,
                nk_size_t(nVectors), nk_size_t(depth), nk_size_t(stride), result, nk_size_t(resultStride),
                nk_size_t(rowsBegin), nk_size_t(rowsEnd), nil, 0, Capability.cpus.native, nil))
    }
}

// MARK: - Kernel Bindings: F32

extension F32: Dots {
    public typealias DotsOutput = F64

    public static func _nkDotsPackSize(_ n: Int, _ k: Int) throws(Error) -> Int {
        var workspace = nk_workspace_t()
        try _nkCheck(nk_dots_pack_size_f32_best(nk_size_t(n), nk_size_t(k), &workspace, Capability.cpus.native))
        return Int(workspace.device.fastest_bytes)
    }

    public static func _nkDotsPackedShape(_ packed: UnsafeRawPointer, _ columns: inout Int, _ depth: inout Int)
        throws(Error)
    {
        var w: nk_size_t = 0
        var d: nk_size_t = 0
        try _nkCheck(nk_dots_packed_shape_f32_best(packed, &w, &d, Capability.cpus.native, nil))
        columns = Int(w)
        depth = Int(d)
    }

    public static func _nkDotsPack(
        _ b: UnsafePointer<F32>, _ n: Int, _ k: Int, _ bStride: Int, _ packed: UnsafeMutableRawPointer
    ) throws(Error) {
        try _nkCheck(
            nk_dots_pack_f32_best(
                b,
                nk_size_t(n), nk_size_t(k), nk_size_t(bStride), packed, 0, nk_size_t(n),
                Capability.cpus.native, nil))
    }

    public static func _nkDotsPacked(
        _ a: UnsafePointer<F32>, _ bPacked: UnsafeRawPointer, _ c: UnsafeMutablePointer<F64>, _ m: Int,
        _ n: Int, _ k: Int, _ aStride: Int, _ cStride: Int
    ) throws(Error) {
        try _nkCheck(
            nk_dots_packed_f32_best(
                a,
                bPacked, c, nk_size_t(m), nk_size_t(n), nk_size_t(k), nk_size_t(aStride), nk_size_t(cStride),
                nil, 0, Capability.cpus.native, nil))
    }

    public static func _nkDotsSymmetric(
        _ vectors: UnsafePointer<F32>, _ result: UnsafeMutablePointer<F64>, _ nVectors: Int, _ depth: Int,
        _ stride: Int, _ resultStride: Int, _ rowsBegin: Int, _ rowsEnd: Int
    ) throws(Error) {
        try _nkCheck(
            nk_dots_symmetric_f32_best(
                vectors,
                nk_size_t(nVectors), nk_size_t(depth), nk_size_t(stride), result, nk_size_t(resultStride),
                nk_size_t(rowsBegin), nk_size_t(rowsEnd), nil, 0, Capability.cpus.native, nil))
    }
}

extension F32: Spatials {
    public typealias SpatialOutput = F64

    public static func _nkAngularsPacked(
        _ a: UnsafePointer<F32>, _ bPacked: UnsafeRawPointer, _ result: UnsafeMutablePointer<F64>, _ rows: Int,
        _ columns: Int, _ depth: Int, _ aStride: Int, _ rStride: Int
    ) throws(Error) {
        try _nkCheck(
            nk_angulars_packed_f32_best(
                a,
                bPacked, result, nk_size_t(rows), nk_size_t(columns), nk_size_t(depth), nk_size_t(aStride),
                nk_size_t(rStride), nil, 0, Capability.cpus.native, nil))
    }

    public static func _nkEuclideansPacked(
        _ a: UnsafePointer<F32>, _ bPacked: UnsafeRawPointer, _ result: UnsafeMutablePointer<F64>, _ rows: Int,
        _ columns: Int, _ depth: Int, _ aStride: Int, _ rStride: Int
    ) throws(Error) {
        try _nkCheck(
            nk_euclideans_packed_f32_best(
                a,
                bPacked, result, nk_size_t(rows), nk_size_t(columns), nk_size_t(depth), nk_size_t(aStride),
                nk_size_t(rStride), nil, 0, Capability.cpus.native, nil))
    }

    public static func _nkAngularsSymmetric(
        _ vectors: UnsafePointer<F32>, _ result: UnsafeMutablePointer<F64>, _ nVectors: Int, _ depth: Int,
        _ stride: Int, _ resultStride: Int, _ rowsBegin: Int, _ rowsEnd: Int
    ) throws(Error) {
        try _nkCheck(
            nk_angulars_symmetric_f32_best(
                vectors,
                nk_size_t(nVectors), nk_size_t(depth), nk_size_t(stride), result, nk_size_t(resultStride),
                nk_size_t(rowsBegin), nk_size_t(rowsEnd), nil, 0, Capability.cpus.native, nil))
    }

    public static func _nkEuclideansSymmetric(
        _ vectors: UnsafePointer<F32>, _ result: UnsafeMutablePointer<F64>, _ nVectors: Int, _ depth: Int,
        _ stride: Int, _ resultStride: Int, _ rowsBegin: Int, _ rowsEnd: Int
    ) throws(Error) {
        try _nkCheck(
            nk_euclideans_symmetric_f32_best(
                vectors,
                nk_size_t(nVectors), nk_size_t(depth), nk_size_t(stride), result, nk_size_t(resultStride),
                nk_size_t(rowsBegin), nk_size_t(rowsEnd), nil, 0, Capability.cpus.native, nil))
    }
}

// MARK: - Kernel Bindings: BF16

extension BF16: Dots {
    public typealias DotsOutput = F32

    public static func _nkDotsPackSize(_ n: Int, _ k: Int) throws(Error) -> Int {
        var workspace = nk_workspace_t()
        try _nkCheck(nk_dots_pack_size_bf16_best(nk_size_t(n), nk_size_t(k), &workspace, Capability.cpus.native))
        return Int(workspace.device.fastest_bytes)
    }

    public static func _nkDotsPackedShape(_ packed: UnsafeRawPointer, _ columns: inout Int, _ depth: inout Int)
        throws(Error)
    {
        var w: nk_size_t = 0
        var d: nk_size_t = 0
        try _nkCheck(nk_dots_packed_shape_bf16_best(packed, &w, &d, Capability.cpus.native, nil))
        columns = Int(w)
        depth = Int(d)
    }

    public static func _nkDotsPack(
        _ b: UnsafePointer<BF16>, _ n: Int, _ k: Int, _ bStride: Int, _ packed: UnsafeMutableRawPointer
    ) throws(Error) {
        let cPtr = UnsafeRawPointer(b).assumingMemoryBound(to: nk_bf16_t.self)
        try _nkCheck(
            nk_dots_pack_bf16_best(
                cPtr,
                nk_size_t(n), nk_size_t(k), nk_size_t(bStride), packed, 0, nk_size_t(n),
                Capability.cpus.native, nil))
    }

    public static func _nkDotsPacked(
        _ a: UnsafePointer<BF16>, _ bPacked: UnsafeRawPointer, _ c: UnsafeMutablePointer<F32>, _ m: Int,
        _ n: Int, _ k: Int, _ aStride: Int, _ cStride: Int
    ) throws(Error) {
        let cPtr = UnsafeRawPointer(a).assumingMemoryBound(to: nk_bf16_t.self)
        try _nkCheck(
            nk_dots_packed_bf16_best(
                cPtr,
                bPacked, c, nk_size_t(m), nk_size_t(n), nk_size_t(k), nk_size_t(aStride), nk_size_t(cStride),
                nil, 0, Capability.cpus.native, nil))
    }

    public static func _nkDotsSymmetric(
        _ vectors: UnsafePointer<BF16>, _ result: UnsafeMutablePointer<F32>, _ nVectors: Int, _ depth: Int,
        _ stride: Int, _ resultStride: Int, _ rowsBegin: Int, _ rowsEnd: Int
    ) throws(Error) {
        let cPtr = UnsafeRawPointer(vectors).assumingMemoryBound(to: nk_bf16_t.self)
        try _nkCheck(
            nk_dots_symmetric_bf16_best(
                cPtr,
                nk_size_t(nVectors), nk_size_t(depth), nk_size_t(stride), result, nk_size_t(resultStride),
                nk_size_t(rowsBegin), nk_size_t(rowsEnd), nil, 0, Capability.cpus.native, nil))
    }
}

extension BF16: Spatials {
    public typealias SpatialOutput = F32

    public static func _nkAngularsPacked(
        _ a: UnsafePointer<BF16>, _ bPacked: UnsafeRawPointer, _ result: UnsafeMutablePointer<F32>, _ rows: Int,
        _ columns: Int, _ depth: Int, _ aStride: Int, _ rStride: Int
    ) throws(Error) {
        let cPtr = UnsafeRawPointer(a).assumingMemoryBound(to: nk_bf16_t.self)
        try _nkCheck(
            nk_angulars_packed_bf16_best(
                cPtr,
                bPacked, result, nk_size_t(rows), nk_size_t(columns), nk_size_t(depth), nk_size_t(aStride),
                nk_size_t(rStride), nil, 0, Capability.cpus.native, nil))
    }

    public static func _nkEuclideansPacked(
        _ a: UnsafePointer<BF16>, _ bPacked: UnsafeRawPointer, _ result: UnsafeMutablePointer<F32>, _ rows: Int,
        _ columns: Int, _ depth: Int, _ aStride: Int, _ rStride: Int
    ) throws(Error) {
        let cPtr = UnsafeRawPointer(a).assumingMemoryBound(to: nk_bf16_t.self)
        try _nkCheck(
            nk_euclideans_packed_bf16_best(
                cPtr,
                bPacked, result, nk_size_t(rows), nk_size_t(columns), nk_size_t(depth), nk_size_t(aStride),
                nk_size_t(rStride), nil, 0, Capability.cpus.native, nil))
    }

    public static func _nkAngularsSymmetric(
        _ vectors: UnsafePointer<BF16>, _ result: UnsafeMutablePointer<F32>, _ nVectors: Int, _ depth: Int,
        _ stride: Int, _ resultStride: Int, _ rowsBegin: Int, _ rowsEnd: Int
    ) throws(Error) {
        let cPtr = UnsafeRawPointer(vectors).assumingMemoryBound(to: nk_bf16_t.self)
        try _nkCheck(
            nk_angulars_symmetric_bf16_best(
                cPtr,
                nk_size_t(nVectors), nk_size_t(depth), nk_size_t(stride), result, nk_size_t(resultStride),
                nk_size_t(rowsBegin), nk_size_t(rowsEnd), nil, 0, Capability.cpus.native, nil))
    }

    public static func _nkEuclideansSymmetric(
        _ vectors: UnsafePointer<BF16>, _ result: UnsafeMutablePointer<F32>, _ nVectors: Int, _ depth: Int,
        _ stride: Int, _ resultStride: Int, _ rowsBegin: Int, _ rowsEnd: Int
    ) throws(Error) {
        let cPtr = UnsafeRawPointer(vectors).assumingMemoryBound(to: nk_bf16_t.self)
        try _nkCheck(
            nk_euclideans_symmetric_bf16_best(
                cPtr,
                nk_size_t(nVectors), nk_size_t(depth), nk_size_t(stride), result, nk_size_t(resultStride),
                nk_size_t(rowsBegin), nk_size_t(rowsEnd), nil, 0, Capability.cpus.native, nil))
    }
}

// MARK: - Kernel Bindings: F16

#if !((os(macOS) || targetEnvironment(macCatalyst)) && arch(x86_64))
extension F16: Dots {
    public typealias DotsOutput = F32

    public static func _nkDotsPackSize(_ n: Int, _ k: Int) throws(Error) -> Int {
        var workspace = nk_workspace_t()
        try _nkCheck(nk_dots_pack_size_f16_best(nk_size_t(n), nk_size_t(k), &workspace, Capability.cpus.native))
        return Int(workspace.device.fastest_bytes)
    }

    public static func _nkDotsPackedShape(_ packed: UnsafeRawPointer, _ columns: inout Int, _ depth: inout Int)
        throws(Error)
    {
        var w: nk_size_t = 0
        var d: nk_size_t = 0
        try _nkCheck(nk_dots_packed_shape_f16_best(packed, &w, &d, Capability.cpus.native, nil))
        columns = Int(w)
        depth = Int(d)
    }

    public static func _nkDotsPack(
        _ b: UnsafePointer<F16>, _ n: Int, _ k: Int, _ bStride: Int, _ packed: UnsafeMutableRawPointer
    ) throws(Error) {
        let cPtr = UnsafeRawPointer(b).assumingMemoryBound(to: nk_f16_t.self)
        try _nkCheck(
            nk_dots_pack_f16_best(
                cPtr,
                nk_size_t(n), nk_size_t(k), nk_size_t(bStride), packed, 0, nk_size_t(n),
                Capability.cpus.native, nil))
    }

    public static func _nkDotsPacked(
        _ a: UnsafePointer<F16>, _ bPacked: UnsafeRawPointer, _ c: UnsafeMutablePointer<F32>, _ m: Int,
        _ n: Int, _ k: Int, _ aStride: Int, _ cStride: Int
    ) throws(Error) {
        let cPtr = UnsafeRawPointer(a).assumingMemoryBound(to: nk_f16_t.self)
        try _nkCheck(
            nk_dots_packed_f16_best(
                cPtr,
                bPacked, c, nk_size_t(m), nk_size_t(n), nk_size_t(k), nk_size_t(aStride), nk_size_t(cStride),
                nil, 0, Capability.cpus.native, nil))
    }

    public static func _nkDotsSymmetric(
        _ vectors: UnsafePointer<F16>, _ result: UnsafeMutablePointer<F32>, _ nVectors: Int, _ depth: Int,
        _ stride: Int, _ resultStride: Int, _ rowsBegin: Int, _ rowsEnd: Int
    ) throws(Error) {
        let cPtr = UnsafeRawPointer(vectors).assumingMemoryBound(to: nk_f16_t.self)
        try _nkCheck(
            nk_dots_symmetric_f16_best(
                cPtr,
                nk_size_t(nVectors), nk_size_t(depth), nk_size_t(stride), result, nk_size_t(resultStride),
                nk_size_t(rowsBegin), nk_size_t(rowsEnd), nil, 0, Capability.cpus.native, nil))
    }
}

extension F16: Spatials {
    public typealias SpatialOutput = F32

    public static func _nkAngularsPacked(
        _ a: UnsafePointer<F16>, _ bPacked: UnsafeRawPointer, _ result: UnsafeMutablePointer<F32>, _ rows: Int,
        _ columns: Int, _ depth: Int, _ aStride: Int, _ rStride: Int
    ) throws(Error) {
        let cPtr = UnsafeRawPointer(a).assumingMemoryBound(to: nk_f16_t.self)
        try _nkCheck(
            nk_angulars_packed_f16_best(
                cPtr,
                bPacked, result, nk_size_t(rows), nk_size_t(columns), nk_size_t(depth), nk_size_t(aStride),
                nk_size_t(rStride), nil, 0, Capability.cpus.native, nil))
    }

    public static func _nkEuclideansPacked(
        _ a: UnsafePointer<F16>, _ bPacked: UnsafeRawPointer, _ result: UnsafeMutablePointer<F32>, _ rows: Int,
        _ columns: Int, _ depth: Int, _ aStride: Int, _ rStride: Int
    ) throws(Error) {
        let cPtr = UnsafeRawPointer(a).assumingMemoryBound(to: nk_f16_t.self)
        try _nkCheck(
            nk_euclideans_packed_f16_best(
                cPtr,
                bPacked, result, nk_size_t(rows), nk_size_t(columns), nk_size_t(depth), nk_size_t(aStride),
                nk_size_t(rStride), nil, 0, Capability.cpus.native, nil))
    }

    public static func _nkAngularsSymmetric(
        _ vectors: UnsafePointer<F16>, _ result: UnsafeMutablePointer<F32>, _ nVectors: Int, _ depth: Int,
        _ stride: Int, _ resultStride: Int, _ rowsBegin: Int, _ rowsEnd: Int
    ) throws(Error) {
        let cPtr = UnsafeRawPointer(vectors).assumingMemoryBound(to: nk_f16_t.self)
        try _nkCheck(
            nk_angulars_symmetric_f16_best(
                cPtr,
                nk_size_t(nVectors), nk_size_t(depth), nk_size_t(stride), result, nk_size_t(resultStride),
                nk_size_t(rowsBegin), nk_size_t(rowsEnd), nil, 0, Capability.cpus.native, nil))
    }

    public static func _nkEuclideansSymmetric(
        _ vectors: UnsafePointer<F16>, _ result: UnsafeMutablePointer<F32>, _ nVectors: Int, _ depth: Int,
        _ stride: Int, _ resultStride: Int, _ rowsBegin: Int, _ rowsEnd: Int
    ) throws(Error) {
        let cPtr = UnsafeRawPointer(vectors).assumingMemoryBound(to: nk_f16_t.self)
        try _nkCheck(
            nk_euclideans_symmetric_f16_best(
                cPtr,
                nk_size_t(nVectors), nk_size_t(depth), nk_size_t(stride), result, nk_size_t(resultStride),
                nk_size_t(rowsBegin), nk_size_t(rowsEnd), nil, 0, Capability.cpus.native, nil))
    }
}
#endif

// MARK: - Kernel Bindings: Gradients

extension F32: DotsTransposed {
    public static func _nkDotsPackTransposed(
        _ b: UnsafePointer<F32>, _ n: Int, _ k: Int, _ bStride: Int, _ packed: UnsafeMutableRawPointer
    ) throws(Error) {
        try _nkCheck(
            nk_dots_pack_transposed_f32_best(
                b,
                nk_size_t(n), nk_size_t(k), nk_size_t(bStride), packed, 0, nk_size_t(n),
                Capability.cpus.native, nil))
    }
}

extension BF16: DotsGradients {
    public static func _nkDotsPackTransposed(
        _ b: UnsafePointer<BF16>, _ n: Int, _ k: Int, _ bStride: Int, _ packed: UnsafeMutableRawPointer
    ) throws(Error) {
        let cPtr = UnsafeRawPointer(b).assumingMemoryBound(to: nk_bf16_t.self)
        try _nkCheck(
            nk_dots_pack_transposed_bf16_best(
                cPtr,
                nk_size_t(n), nk_size_t(k), nk_size_t(bStride), packed, 0, nk_size_t(n),
                Capability.cpus.native, nil))
    }

    public static func _nkNarrow(
        _ values: UnsafePointer<F32>, _ narrowed: UnsafeMutablePointer<BF16>, _ count: Int
    ) throws(Error) {
        try _nkCheck(
            nk_cast_best(values, nk_f32_k, narrowed, nk_bf16_k, nk_size_t(count), Capability.cpus.native, nil))
    }

    public static func _nkDotsPackedGradients(
        _ cGradient: UnsafePointer<F32>, _ a: UnsafePointer<BF16>,
        _ bGradient: UnsafeMutablePointer<F32>, _ rows: Int, _ columns: Int, _ depth: Int,
        _ cGradientStride: Int, _ aStride: Int, _ bGradientStride: Int
    ) throws(Error) {
        let cPtr = UnsafeRawPointer(a).assumingMemoryBound(to: nk_bf16_t.self)
        var workspace = nk_workspace_t()
        try _nkCheck(
            nk_dots_packed_gradients_workspace_bf16_best(
                nk_size_t(rows), nk_size_t(columns), nk_size_t(depth), &workspace, Capability.cpus.native, nil))
        let scratch =
            workspace.device.fastest_bytes == 0
            ? nil
            : UnsafeMutableRawPointer.allocate(
                byteCount: Int(workspace.device.fastest_bytes), alignment: Int(nk_default_alignment_k))
        defer { scratch?.deallocate() }
        try _nkCheck(
            nk_dots_packed_gradients_bf16_best(
                cGradient, cPtr, bGradient, nk_size_t(rows), nk_size_t(columns), nk_size_t(depth),
                nk_size_t(cGradientStride), nk_size_t(aStride), nk_size_t(bGradientStride), scratch,
                workspace.device.fastest_bytes, Capability.cpus.native, nil))
    }
}

#if !((os(macOS) || targetEnvironment(macCatalyst)) && arch(x86_64))
extension F16: DotsGradients {
    public static func _nkDotsPackTransposed(
        _ b: UnsafePointer<F16>, _ n: Int, _ k: Int, _ bStride: Int, _ packed: UnsafeMutableRawPointer
    ) throws(Error) {
        let cPtr = UnsafeRawPointer(b).assumingMemoryBound(to: nk_f16_t.self)
        try _nkCheck(
            nk_dots_pack_transposed_f16_best(
                cPtr,
                nk_size_t(n), nk_size_t(k), nk_size_t(bStride), packed, 0, nk_size_t(n),
                Capability.cpus.native, nil))
    }

    public static func _nkNarrow(
        _ values: UnsafePointer<F32>, _ narrowed: UnsafeMutablePointer<F16>, _ count: Int
    ) throws(Error) {
        try _nkCheck(
            nk_cast_best(values, nk_f32_k, narrowed, nk_f16_k, nk_size_t(count), Capability.cpus.native, nil))
    }

    public static func _nkDotsPackedGradients(
        _ cGradient: UnsafePointer<F32>, _ a: UnsafePointer<F16>,
        _ bGradient: UnsafeMutablePointer<F32>, _ rows: Int, _ columns: Int, _ depth: Int,
        _ cGradientStride: Int, _ aStride: Int, _ bGradientStride: Int
    ) throws(Error) {
        let cPtr = UnsafeRawPointer(a).assumingMemoryBound(to: nk_f16_t.self)
        var workspace = nk_workspace_t()
        try _nkCheck(
            nk_dots_packed_gradients_workspace_f16_best(
                nk_size_t(rows), nk_size_t(columns), nk_size_t(depth), &workspace, Capability.cpus.native, nil))
        let scratch =
            workspace.device.fastest_bytes == 0
            ? nil
            : UnsafeMutableRawPointer.allocate(
                byteCount: Int(workspace.device.fastest_bytes), alignment: Int(nk_default_alignment_k))
        defer { scratch?.deallocate() }
        try _nkCheck(
            nk_dots_packed_gradients_f16_best(
                cGradient, cPtr, bGradient, nk_size_t(rows), nk_size_t(columns), nk_size_t(depth),
                nk_size_t(cGradientStride), nk_size_t(aStride), nk_size_t(bGradientStride), scratch,
                workspace.device.fastest_bytes, Capability.cpus.native, nil))
    }
}
#endif

// MARK: - Kernel Bindings: E5M2

extension E5M2: Dots {
    public typealias DotsOutput = F32

    public static func _nkDotsPackSize(_ n: Int, _ k: Int) throws(Error) -> Int {
        var workspace = nk_workspace_t()
        try _nkCheck(nk_dots_pack_size_e5m2_best(nk_size_t(n), nk_size_t(k), &workspace, Capability.cpus.native))
        return Int(workspace.device.fastest_bytes)
    }

    public static func _nkDotsPackedShape(_ packed: UnsafeRawPointer, _ columns: inout Int, _ depth: inout Int)
        throws(Error)
    {
        var w: nk_size_t = 0
        var d: nk_size_t = 0
        try _nkCheck(nk_dots_packed_shape_e5m2_best(packed, &w, &d, Capability.cpus.native, nil))
        columns = Int(w)
        depth = Int(d)
    }

    public static func _nkDotsPack(
        _ b: UnsafePointer<E5M2>, _ n: Int, _ k: Int, _ bStride: Int, _ packed: UnsafeMutableRawPointer
    ) throws(Error) {
        let cPtr = UnsafeRawPointer(b).assumingMemoryBound(to: nk_e5m2_t.self)
        try _nkCheck(
            nk_dots_pack_e5m2_best(
                cPtr,
                nk_size_t(n), nk_size_t(k), nk_size_t(bStride), packed, 0, nk_size_t(n),
                Capability.cpus.native, nil))
    }

    public static func _nkDotsPacked(
        _ a: UnsafePointer<E5M2>, _ bPacked: UnsafeRawPointer, _ c: UnsafeMutablePointer<F32>, _ m: Int, _ n: Int,
        _ k: Int, _ aStride: Int, _ cStride: Int
    ) throws(Error) {
        let cPtr = UnsafeRawPointer(a).assumingMemoryBound(to: nk_e5m2_t.self)
        try _nkCheck(
            nk_dots_packed_e5m2_best(
                cPtr,
                bPacked, c, nk_size_t(m), nk_size_t(n), nk_size_t(k), nk_size_t(aStride), nk_size_t(cStride),
                nil, 0, Capability.cpus.native, nil))
    }

    public static func _nkDotsSymmetric(
        _ vectors: UnsafePointer<E5M2>, _ result: UnsafeMutablePointer<F32>, _ nVectors: Int, _ depth: Int,
        _ stride: Int, _ resultStride: Int, _ rowsBegin: Int, _ rowsEnd: Int
    ) throws(Error) {
        let cPtr = UnsafeRawPointer(vectors).assumingMemoryBound(to: nk_e5m2_t.self)
        try _nkCheck(
            nk_dots_symmetric_e5m2_best(
                cPtr,
                nk_size_t(nVectors), nk_size_t(depth), nk_size_t(stride), result, nk_size_t(resultStride),
                nk_size_t(rowsBegin), nk_size_t(rowsEnd), nil, 0, Capability.cpus.native, nil))
    }
}

extension E5M2: Spatials {
    public typealias SpatialOutput = F32

    public static func _nkAngularsPacked(
        _ a: UnsafePointer<E5M2>, _ bPacked: UnsafeRawPointer, _ result: UnsafeMutablePointer<F32>, _ rows: Int,
        _ columns: Int, _ depth: Int, _ aStride: Int, _ rStride: Int
    ) throws(Error) {
        let cPtr = UnsafeRawPointer(a).assumingMemoryBound(to: nk_e5m2_t.self)
        try _nkCheck(
            nk_angulars_packed_e5m2_best(
                cPtr,
                bPacked, result, nk_size_t(rows), nk_size_t(columns), nk_size_t(depth), nk_size_t(aStride),
                nk_size_t(rStride), nil, 0, Capability.cpus.native, nil))
    }

    public static func _nkEuclideansPacked(
        _ a: UnsafePointer<E5M2>, _ bPacked: UnsafeRawPointer, _ result: UnsafeMutablePointer<F32>, _ rows: Int,
        _ columns: Int, _ depth: Int, _ aStride: Int, _ rStride: Int
    ) throws(Error) {
        let cPtr = UnsafeRawPointer(a).assumingMemoryBound(to: nk_e5m2_t.self)
        try _nkCheck(
            nk_euclideans_packed_e5m2_best(
                cPtr,
                bPacked, result, nk_size_t(rows), nk_size_t(columns), nk_size_t(depth), nk_size_t(aStride),
                nk_size_t(rStride), nil, 0, Capability.cpus.native, nil))
    }

    public static func _nkAngularsSymmetric(
        _ vectors: UnsafePointer<E5M2>, _ result: UnsafeMutablePointer<F32>, _ nVectors: Int, _ depth: Int,
        _ stride: Int, _ resultStride: Int, _ rowsBegin: Int, _ rowsEnd: Int
    ) throws(Error) {
        let cPtr = UnsafeRawPointer(vectors).assumingMemoryBound(to: nk_e5m2_t.self)
        try _nkCheck(
            nk_angulars_symmetric_e5m2_best(
                cPtr,
                nk_size_t(nVectors), nk_size_t(depth), nk_size_t(stride), result, nk_size_t(resultStride),
                nk_size_t(rowsBegin), nk_size_t(rowsEnd), nil, 0, Capability.cpus.native, nil))
    }

    public static func _nkEuclideansSymmetric(
        _ vectors: UnsafePointer<E5M2>, _ result: UnsafeMutablePointer<F32>, _ nVectors: Int, _ depth: Int,
        _ stride: Int, _ resultStride: Int, _ rowsBegin: Int, _ rowsEnd: Int
    ) throws(Error) {
        let cPtr = UnsafeRawPointer(vectors).assumingMemoryBound(to: nk_e5m2_t.self)
        try _nkCheck(
            nk_euclideans_symmetric_e5m2_best(
                cPtr,
                nk_size_t(nVectors), nk_size_t(depth), nk_size_t(stride), result, nk_size_t(resultStride),
                nk_size_t(rowsBegin), nk_size_t(rowsEnd), nil, 0, Capability.cpus.native, nil))
    }
}

// MARK: - Kernel Bindings: E4M3

extension E4M3: Dots {
    public typealias DotsOutput = F32

    public static func _nkDotsPackSize(_ n: Int, _ k: Int) throws(Error) -> Int {
        var workspace = nk_workspace_t()
        try _nkCheck(nk_dots_pack_size_e4m3_best(nk_size_t(n), nk_size_t(k), &workspace, Capability.cpus.native))
        return Int(workspace.device.fastest_bytes)
    }

    public static func _nkDotsPackedShape(_ packed: UnsafeRawPointer, _ columns: inout Int, _ depth: inout Int)
        throws(Error)
    {
        var w: nk_size_t = 0
        var d: nk_size_t = 0
        try _nkCheck(nk_dots_packed_shape_e4m3_best(packed, &w, &d, Capability.cpus.native, nil))
        columns = Int(w)
        depth = Int(d)
    }

    public static func _nkDotsPack(
        _ b: UnsafePointer<E4M3>, _ n: Int, _ k: Int, _ bStride: Int, _ packed: UnsafeMutableRawPointer
    ) throws(Error) {
        let cPtr = UnsafeRawPointer(b).assumingMemoryBound(to: nk_e4m3_t.self)
        try _nkCheck(
            nk_dots_pack_e4m3_best(
                cPtr,
                nk_size_t(n), nk_size_t(k), nk_size_t(bStride), packed, 0, nk_size_t(n),
                Capability.cpus.native, nil))
    }

    public static func _nkDotsPacked(
        _ a: UnsafePointer<E4M3>, _ bPacked: UnsafeRawPointer, _ c: UnsafeMutablePointer<F32>, _ m: Int, _ n: Int,
        _ k: Int, _ aStride: Int, _ cStride: Int
    ) throws(Error) {
        let cPtr = UnsafeRawPointer(a).assumingMemoryBound(to: nk_e4m3_t.self)
        try _nkCheck(
            nk_dots_packed_e4m3_best(
                cPtr,
                bPacked, c, nk_size_t(m), nk_size_t(n), nk_size_t(k), nk_size_t(aStride), nk_size_t(cStride),
                nil, 0, Capability.cpus.native, nil))
    }

    public static func _nkDotsSymmetric(
        _ vectors: UnsafePointer<E4M3>, _ result: UnsafeMutablePointer<F32>, _ nVectors: Int, _ depth: Int,
        _ stride: Int, _ resultStride: Int, _ rowsBegin: Int, _ rowsEnd: Int
    ) throws(Error) {
        let cPtr = UnsafeRawPointer(vectors).assumingMemoryBound(to: nk_e4m3_t.self)
        try _nkCheck(
            nk_dots_symmetric_e4m3_best(
                cPtr,
                nk_size_t(nVectors), nk_size_t(depth), nk_size_t(stride), result, nk_size_t(resultStride),
                nk_size_t(rowsBegin), nk_size_t(rowsEnd), nil, 0, Capability.cpus.native, nil))
    }
}

extension E4M3: Spatials {
    public typealias SpatialOutput = F32

    public static func _nkAngularsPacked(
        _ a: UnsafePointer<E4M3>, _ bPacked: UnsafeRawPointer, _ result: UnsafeMutablePointer<F32>, _ rows: Int,
        _ columns: Int, _ depth: Int, _ aStride: Int, _ rStride: Int
    ) throws(Error) {
        let cPtr = UnsafeRawPointer(a).assumingMemoryBound(to: nk_e4m3_t.self)
        try _nkCheck(
            nk_angulars_packed_e4m3_best(
                cPtr,
                bPacked, result, nk_size_t(rows), nk_size_t(columns), nk_size_t(depth), nk_size_t(aStride),
                nk_size_t(rStride), nil, 0, Capability.cpus.native, nil))
    }

    public static func _nkEuclideansPacked(
        _ a: UnsafePointer<E4M3>, _ bPacked: UnsafeRawPointer, _ result: UnsafeMutablePointer<F32>, _ rows: Int,
        _ columns: Int, _ depth: Int, _ aStride: Int, _ rStride: Int
    ) throws(Error) {
        let cPtr = UnsafeRawPointer(a).assumingMemoryBound(to: nk_e4m3_t.self)
        try _nkCheck(
            nk_euclideans_packed_e4m3_best(
                cPtr,
                bPacked, result, nk_size_t(rows), nk_size_t(columns), nk_size_t(depth), nk_size_t(aStride),
                nk_size_t(rStride), nil, 0, Capability.cpus.native, nil))
    }

    public static func _nkAngularsSymmetric(
        _ vectors: UnsafePointer<E4M3>, _ result: UnsafeMutablePointer<F32>, _ nVectors: Int, _ depth: Int,
        _ stride: Int, _ resultStride: Int, _ rowsBegin: Int, _ rowsEnd: Int
    ) throws(Error) {
        let cPtr = UnsafeRawPointer(vectors).assumingMemoryBound(to: nk_e4m3_t.self)
        try _nkCheck(
            nk_angulars_symmetric_e4m3_best(
                cPtr,
                nk_size_t(nVectors), nk_size_t(depth), nk_size_t(stride), result, nk_size_t(resultStride),
                nk_size_t(rowsBegin), nk_size_t(rowsEnd), nil, 0, Capability.cpus.native, nil))
    }

    public static func _nkEuclideansSymmetric(
        _ vectors: UnsafePointer<E4M3>, _ result: UnsafeMutablePointer<F32>, _ nVectors: Int, _ depth: Int,
        _ stride: Int, _ resultStride: Int, _ rowsBegin: Int, _ rowsEnd: Int
    ) throws(Error) {
        let cPtr = UnsafeRawPointer(vectors).assumingMemoryBound(to: nk_e4m3_t.self)
        try _nkCheck(
            nk_euclideans_symmetric_e4m3_best(
                cPtr,
                nk_size_t(nVectors), nk_size_t(depth), nk_size_t(stride), result, nk_size_t(resultStride),
                nk_size_t(rowsBegin), nk_size_t(rowsEnd), nil, 0, Capability.cpus.native, nil))
    }
}

// MARK: - Kernel Bindings: E3M2

extension E3M2: Dots {
    public typealias DotsOutput = F32

    public static func _nkDotsPackSize(_ n: Int, _ k: Int) throws(Error) -> Int {
        var workspace = nk_workspace_t()
        try _nkCheck(nk_dots_pack_size_e3m2_best(nk_size_t(n), nk_size_t(k), &workspace, Capability.cpus.native))
        return Int(workspace.device.fastest_bytes)
    }

    public static func _nkDotsPackedShape(_ packed: UnsafeRawPointer, _ columns: inout Int, _ depth: inout Int)
        throws(Error)
    {
        var w: nk_size_t = 0
        var d: nk_size_t = 0
        try _nkCheck(nk_dots_packed_shape_e3m2_best(packed, &w, &d, Capability.cpus.native, nil))
        columns = Int(w)
        depth = Int(d)
    }

    public static func _nkDotsPack(
        _ b: UnsafePointer<E3M2>, _ n: Int, _ k: Int, _ bStride: Int, _ packed: UnsafeMutableRawPointer
    ) throws(Error) {
        let cPtr = UnsafeRawPointer(b).assumingMemoryBound(to: nk_e3m2_t.self)
        try _nkCheck(
            nk_dots_pack_e3m2_best(
                cPtr,
                nk_size_t(n), nk_size_t(k), nk_size_t(bStride), packed, 0, nk_size_t(n),
                Capability.cpus.native, nil))
    }

    public static func _nkDotsPacked(
        _ a: UnsafePointer<E3M2>, _ bPacked: UnsafeRawPointer, _ c: UnsafeMutablePointer<F32>, _ m: Int, _ n: Int,
        _ k: Int, _ aStride: Int, _ cStride: Int
    ) throws(Error) {
        let cPtr = UnsafeRawPointer(a).assumingMemoryBound(to: nk_e3m2_t.self)
        try _nkCheck(
            nk_dots_packed_e3m2_best(
                cPtr,
                bPacked, c, nk_size_t(m), nk_size_t(n), nk_size_t(k), nk_size_t(aStride), nk_size_t(cStride),
                nil, 0, Capability.cpus.native, nil))
    }

    public static func _nkDotsSymmetric(
        _ vectors: UnsafePointer<E3M2>, _ result: UnsafeMutablePointer<F32>, _ nVectors: Int, _ depth: Int,
        _ stride: Int, _ resultStride: Int, _ rowsBegin: Int, _ rowsEnd: Int
    ) throws(Error) {
        let cPtr = UnsafeRawPointer(vectors).assumingMemoryBound(to: nk_e3m2_t.self)
        try _nkCheck(
            nk_dots_symmetric_e3m2_best(
                cPtr,
                nk_size_t(nVectors), nk_size_t(depth), nk_size_t(stride), result, nk_size_t(resultStride),
                nk_size_t(rowsBegin), nk_size_t(rowsEnd), nil, 0, Capability.cpus.native, nil))
    }
}

extension E3M2: Spatials {
    public typealias SpatialOutput = F32

    public static func _nkAngularsPacked(
        _ a: UnsafePointer<E3M2>, _ bPacked: UnsafeRawPointer, _ result: UnsafeMutablePointer<F32>, _ rows: Int,
        _ columns: Int, _ depth: Int, _ aStride: Int, _ rStride: Int
    ) throws(Error) {
        let cPtr = UnsafeRawPointer(a).assumingMemoryBound(to: nk_e3m2_t.self)
        try _nkCheck(
            nk_angulars_packed_e3m2_best(
                cPtr,
                bPacked, result, nk_size_t(rows), nk_size_t(columns), nk_size_t(depth), nk_size_t(aStride),
                nk_size_t(rStride), nil, 0, Capability.cpus.native, nil))
    }

    public static func _nkEuclideansPacked(
        _ a: UnsafePointer<E3M2>, _ bPacked: UnsafeRawPointer, _ result: UnsafeMutablePointer<F32>, _ rows: Int,
        _ columns: Int, _ depth: Int, _ aStride: Int, _ rStride: Int
    ) throws(Error) {
        let cPtr = UnsafeRawPointer(a).assumingMemoryBound(to: nk_e3m2_t.self)
        try _nkCheck(
            nk_euclideans_packed_e3m2_best(
                cPtr,
                bPacked, result, nk_size_t(rows), nk_size_t(columns), nk_size_t(depth), nk_size_t(aStride),
                nk_size_t(rStride), nil, 0, Capability.cpus.native, nil))
    }

    public static func _nkAngularsSymmetric(
        _ vectors: UnsafePointer<E3M2>, _ result: UnsafeMutablePointer<F32>, _ nVectors: Int, _ depth: Int,
        _ stride: Int, _ resultStride: Int, _ rowsBegin: Int, _ rowsEnd: Int
    ) throws(Error) {
        let cPtr = UnsafeRawPointer(vectors).assumingMemoryBound(to: nk_e3m2_t.self)
        try _nkCheck(
            nk_angulars_symmetric_e3m2_best(
                cPtr,
                nk_size_t(nVectors), nk_size_t(depth), nk_size_t(stride), result, nk_size_t(resultStride),
                nk_size_t(rowsBegin), nk_size_t(rowsEnd), nil, 0, Capability.cpus.native, nil))
    }

    public static func _nkEuclideansSymmetric(
        _ vectors: UnsafePointer<E3M2>, _ result: UnsafeMutablePointer<F32>, _ nVectors: Int, _ depth: Int,
        _ stride: Int, _ resultStride: Int, _ rowsBegin: Int, _ rowsEnd: Int
    ) throws(Error) {
        let cPtr = UnsafeRawPointer(vectors).assumingMemoryBound(to: nk_e3m2_t.self)
        try _nkCheck(
            nk_euclideans_symmetric_e3m2_best(
                cPtr,
                nk_size_t(nVectors), nk_size_t(depth), nk_size_t(stride), result, nk_size_t(resultStride),
                nk_size_t(rowsBegin), nk_size_t(rowsEnd), nil, 0, Capability.cpus.native, nil))
    }
}

// MARK: - Kernel Bindings: E2M3

extension E2M3: Dots {
    public typealias DotsOutput = F32

    public static func _nkDotsPackSize(_ n: Int, _ k: Int) throws(Error) -> Int {
        var workspace = nk_workspace_t()
        try _nkCheck(nk_dots_pack_size_e2m3_best(nk_size_t(n), nk_size_t(k), &workspace, Capability.cpus.native))
        return Int(workspace.device.fastest_bytes)
    }

    public static func _nkDotsPackedShape(_ packed: UnsafeRawPointer, _ columns: inout Int, _ depth: inout Int)
        throws(Error)
    {
        var w: nk_size_t = 0
        var d: nk_size_t = 0
        try _nkCheck(nk_dots_packed_shape_e2m3_best(packed, &w, &d, Capability.cpus.native, nil))
        columns = Int(w)
        depth = Int(d)
    }

    public static func _nkDotsPack(
        _ b: UnsafePointer<E2M3>, _ n: Int, _ k: Int, _ bStride: Int, _ packed: UnsafeMutableRawPointer
    ) throws(Error) {
        let cPtr = UnsafeRawPointer(b).assumingMemoryBound(to: nk_e2m3_t.self)
        try _nkCheck(
            nk_dots_pack_e2m3_best(
                cPtr,
                nk_size_t(n), nk_size_t(k), nk_size_t(bStride), packed, 0, nk_size_t(n),
                Capability.cpus.native, nil))
    }

    public static func _nkDotsPacked(
        _ a: UnsafePointer<E2M3>, _ bPacked: UnsafeRawPointer, _ c: UnsafeMutablePointer<F32>, _ m: Int, _ n: Int,
        _ k: Int, _ aStride: Int, _ cStride: Int
    ) throws(Error) {
        let cPtr = UnsafeRawPointer(a).assumingMemoryBound(to: nk_e2m3_t.self)
        try _nkCheck(
            nk_dots_packed_e2m3_best(
                cPtr,
                bPacked, c, nk_size_t(m), nk_size_t(n), nk_size_t(k), nk_size_t(aStride), nk_size_t(cStride),
                nil, 0, Capability.cpus.native, nil))
    }

    public static func _nkDotsSymmetric(
        _ vectors: UnsafePointer<E2M3>, _ result: UnsafeMutablePointer<F32>, _ nVectors: Int, _ depth: Int,
        _ stride: Int, _ resultStride: Int, _ rowsBegin: Int, _ rowsEnd: Int
    ) throws(Error) {
        let cPtr = UnsafeRawPointer(vectors).assumingMemoryBound(to: nk_e2m3_t.self)
        try _nkCheck(
            nk_dots_symmetric_e2m3_best(
                cPtr,
                nk_size_t(nVectors), nk_size_t(depth), nk_size_t(stride), result, nk_size_t(resultStride),
                nk_size_t(rowsBegin), nk_size_t(rowsEnd), nil, 0, Capability.cpus.native, nil))
    }
}

extension E2M3: Spatials {
    public typealias SpatialOutput = F32

    public static func _nkAngularsPacked(
        _ a: UnsafePointer<E2M3>, _ bPacked: UnsafeRawPointer, _ result: UnsafeMutablePointer<F32>, _ rows: Int,
        _ columns: Int, _ depth: Int, _ aStride: Int, _ rStride: Int
    ) throws(Error) {
        let cPtr = UnsafeRawPointer(a).assumingMemoryBound(to: nk_e2m3_t.self)
        try _nkCheck(
            nk_angulars_packed_e2m3_best(
                cPtr,
                bPacked, result, nk_size_t(rows), nk_size_t(columns), nk_size_t(depth), nk_size_t(aStride),
                nk_size_t(rStride), nil, 0, Capability.cpus.native, nil))
    }

    public static func _nkEuclideansPacked(
        _ a: UnsafePointer<E2M3>, _ bPacked: UnsafeRawPointer, _ result: UnsafeMutablePointer<F32>, _ rows: Int,
        _ columns: Int, _ depth: Int, _ aStride: Int, _ rStride: Int
    ) throws(Error) {
        let cPtr = UnsafeRawPointer(a).assumingMemoryBound(to: nk_e2m3_t.self)
        try _nkCheck(
            nk_euclideans_packed_e2m3_best(
                cPtr,
                bPacked, result, nk_size_t(rows), nk_size_t(columns), nk_size_t(depth), nk_size_t(aStride),
                nk_size_t(rStride), nil, 0, Capability.cpus.native, nil))
    }

    public static func _nkAngularsSymmetric(
        _ vectors: UnsafePointer<E2M3>, _ result: UnsafeMutablePointer<F32>, _ nVectors: Int, _ depth: Int,
        _ stride: Int, _ resultStride: Int, _ rowsBegin: Int, _ rowsEnd: Int
    ) throws(Error) {
        let cPtr = UnsafeRawPointer(vectors).assumingMemoryBound(to: nk_e2m3_t.self)
        try _nkCheck(
            nk_angulars_symmetric_e2m3_best(
                cPtr,
                nk_size_t(nVectors), nk_size_t(depth), nk_size_t(stride), result, nk_size_t(resultStride),
                nk_size_t(rowsBegin), nk_size_t(rowsEnd), nil, 0, Capability.cpus.native, nil))
    }

    public static func _nkEuclideansSymmetric(
        _ vectors: UnsafePointer<E2M3>, _ result: UnsafeMutablePointer<F32>, _ nVectors: Int, _ depth: Int,
        _ stride: Int, _ resultStride: Int, _ rowsBegin: Int, _ rowsEnd: Int
    ) throws(Error) {
        let cPtr = UnsafeRawPointer(vectors).assumingMemoryBound(to: nk_e2m3_t.self)
        try _nkCheck(
            nk_euclideans_symmetric_e2m3_best(
                cPtr,
                nk_size_t(nVectors), nk_size_t(depth), nk_size_t(stride), result, nk_size_t(resultStride),
                nk_size_t(rowsBegin), nk_size_t(rowsEnd), nil, 0, Capability.cpus.native, nil))
    }
}

// MARK: - Kernel Bindings: E2M1x2

extension E2M1x2: Dots {
    public typealias DotsOutput = F32

    public static func _nkDotsPackSize(_ n: Int, _ k: Int) throws(Error) -> Int {
        var workspace = nk_workspace_t()
        try _nkCheck(
            nk_dots_pack_size_e2m1_best(
                nk_size_t(n), nk_size_t(valuesToDimensions(k, nk_e2m1_k)), &workspace, Capability.cpus.native))
        return Int(workspace.device.fastest_bytes)
    }

    public static func _nkDotsPackedShape(_ packed: UnsafeRawPointer, _ columns: inout Int, _ depth: inout Int)
        throws(Error)
    {
        var w: nk_size_t = 0
        var d: nk_size_t = 0
        try _nkCheck(nk_dots_packed_shape_e2m1_best(packed, &w, &d, Capability.cpus.native, nil))
        columns = Int(w)
        depth = dimensionsToValues(Int(d), nk_e2m1_k)
    }

    public static func _nkDotsPack(
        _ b: UnsafePointer<E2M1x2>, _ n: Int, _ k: Int, _ bStride: Int, _ packed: UnsafeMutableRawPointer
    ) throws(Error) {
        let cPtr = UnsafeRawPointer(b).assumingMemoryBound(to: nk_e2m1x2_t.self)
        try _nkCheck(
            nk_dots_pack_e2m1_best(
                cPtr,
                nk_size_t(n), nk_size_t(valuesToDimensions(k, nk_e2m1_k)), nk_size_t(bStride), packed, 0,
                nk_size_t(n),
                Capability.cpus.native, nil
            ))
    }

    public static func _nkDotsPacked(
        _ a: UnsafePointer<E2M1x2>, _ bPacked: UnsafeRawPointer, _ c: UnsafeMutablePointer<F32>, _ m: Int, _ n: Int,
        _ k: Int, _ aStride: Int, _ cStride: Int
    ) throws(Error) {
        let cPtr = UnsafeRawPointer(a).assumingMemoryBound(to: nk_e2m1x2_t.self)
        try _nkCheck(
            nk_dots_packed_e2m1_best(
                cPtr,
                bPacked, c, nk_size_t(m), nk_size_t(n), nk_size_t(valuesToDimensions(k, nk_e2m1_k)),
                nk_size_t(aStride),
                nk_size_t(cStride), nil, 0, Capability.cpus.native, nil))
    }

    public static func _nkDotsSymmetric(
        _ vectors: UnsafePointer<E2M1x2>, _ result: UnsafeMutablePointer<F32>, _ nVectors: Int, _ depth: Int,
        _ stride: Int, _ resultStride: Int, _ rowsBegin: Int, _ rowsEnd: Int
    ) throws(Error) {
        let cPtr = UnsafeRawPointer(vectors).assumingMemoryBound(to: nk_e2m1x2_t.self)
        try _nkCheck(
            nk_dots_symmetric_e2m1_best(
                cPtr,
                nk_size_t(nVectors), nk_size_t(valuesToDimensions(depth, nk_e2m1_k)), nk_size_t(stride), result,
                nk_size_t(resultStride), nk_size_t(rowsBegin), nk_size_t(rowsEnd), nil, 0, Capability.cpus.native, nil
            ))
    }
}

extension E2M1x2: Spatials {
    public typealias SpatialOutput = F32

    public static func _nkAngularsPacked(
        _ a: UnsafePointer<E2M1x2>, _ bPacked: UnsafeRawPointer, _ result: UnsafeMutablePointer<F32>, _ rows: Int,
        _ columns: Int, _ depth: Int, _ aStride: Int, _ rStride: Int
    ) throws(Error) {
        let cPtr = UnsafeRawPointer(a).assumingMemoryBound(to: nk_e2m1x2_t.self)
        try _nkCheck(
            nk_angulars_packed_e2m1_best(
                cPtr,
                bPacked, result, nk_size_t(rows), nk_size_t(columns),
                nk_size_t(valuesToDimensions(depth, nk_e2m1_k)),
                nk_size_t(aStride),
                nk_size_t(rStride), nil, 0, Capability.cpus.native, nil))
    }

    public static func _nkEuclideansPacked(
        _ a: UnsafePointer<E2M1x2>, _ bPacked: UnsafeRawPointer, _ result: UnsafeMutablePointer<F32>, _ rows: Int,
        _ columns: Int, _ depth: Int, _ aStride: Int, _ rStride: Int
    ) throws(Error) {
        let cPtr = UnsafeRawPointer(a).assumingMemoryBound(to: nk_e2m1x2_t.self)
        try _nkCheck(
            nk_euclideans_packed_e2m1_best(
                cPtr,
                bPacked, result, nk_size_t(rows), nk_size_t(columns),
                nk_size_t(valuesToDimensions(depth, nk_e2m1_k)),
                nk_size_t(aStride),
                nk_size_t(rStride), nil, 0, Capability.cpus.native, nil))
    }

    public static func _nkAngularsSymmetric(
        _ vectors: UnsafePointer<E2M1x2>, _ result: UnsafeMutablePointer<F32>, _ nVectors: Int, _ depth: Int,
        _ stride: Int, _ resultStride: Int, _ rowsBegin: Int, _ rowsEnd: Int
    ) throws(Error) {
        let cPtr = UnsafeRawPointer(vectors).assumingMemoryBound(to: nk_e2m1x2_t.self)
        try _nkCheck(
            nk_angulars_symmetric_e2m1_best(
                cPtr,
                nk_size_t(nVectors), nk_size_t(valuesToDimensions(depth, nk_e2m1_k)), nk_size_t(stride), result,
                nk_size_t(resultStride), nk_size_t(rowsBegin), nk_size_t(rowsEnd), nil, 0, Capability.cpus.native, nil
            ))
    }

    public static func _nkEuclideansSymmetric(
        _ vectors: UnsafePointer<E2M1x2>, _ result: UnsafeMutablePointer<F32>, _ nVectors: Int, _ depth: Int,
        _ stride: Int, _ resultStride: Int, _ rowsBegin: Int, _ rowsEnd: Int
    ) throws(Error) {
        let cPtr = UnsafeRawPointer(vectors).assumingMemoryBound(to: nk_e2m1x2_t.self)
        try _nkCheck(
            nk_euclideans_symmetric_e2m1_best(
                cPtr,
                nk_size_t(nVectors), nk_size_t(valuesToDimensions(depth, nk_e2m1_k)), nk_size_t(stride), result,
                nk_size_t(resultStride), nk_size_t(rowsBegin), nk_size_t(rowsEnd), nil, 0, Capability.cpus.native, nil
            ))
    }
}

// MARK: - Kernel Bindings: I8

extension I8: Dots {
    public typealias DotsOutput = I32

    public static func _nkDotsPackSize(_ n: Int, _ k: Int) throws(Error) -> Int {
        var workspace = nk_workspace_t()
        try _nkCheck(nk_dots_pack_size_i8_best(nk_size_t(n), nk_size_t(k), &workspace, Capability.cpus.native))
        return Int(workspace.device.fastest_bytes)
    }

    public static func _nkDotsPackedShape(_ packed: UnsafeRawPointer, _ columns: inout Int, _ depth: inout Int)
        throws(Error)
    {
        var w: nk_size_t = 0
        var d: nk_size_t = 0
        try _nkCheck(nk_dots_packed_shape_i8_best(packed, &w, &d, Capability.cpus.native, nil))
        columns = Int(w)
        depth = Int(d)
    }

    public static func _nkDotsPack(
        _ b: UnsafePointer<I8>, _ n: Int, _ k: Int, _ bStride: Int, _ packed: UnsafeMutableRawPointer
    ) throws(Error) {
        try _nkCheck(
            nk_dots_pack_i8_best(
                b,
                nk_size_t(n), nk_size_t(k), nk_size_t(bStride), packed, 0, nk_size_t(n),
                Capability.cpus.native, nil))
    }

    public static func _nkDotsPacked(
        _ a: UnsafePointer<I8>, _ bPacked: UnsafeRawPointer, _ c: UnsafeMutablePointer<I32>, _ m: Int, _ n: Int,
        _ k: Int, _ aStride: Int, _ cStride: Int
    ) throws(Error) {
        try _nkCheck(
            nk_dots_packed_i8_best(
                a,
                bPacked, c, nk_size_t(m), nk_size_t(n), nk_size_t(k), nk_size_t(aStride), nk_size_t(cStride),
                nil, 0, Capability.cpus.native, nil))
    }

    public static func _nkDotsSymmetric(
        _ vectors: UnsafePointer<I8>, _ result: UnsafeMutablePointer<I32>, _ nVectors: Int, _ depth: Int,
        _ stride: Int, _ resultStride: Int, _ rowsBegin: Int, _ rowsEnd: Int
    ) throws(Error) {
        try _nkCheck(
            nk_dots_symmetric_i8_best(
                vectors,
                nk_size_t(nVectors), nk_size_t(depth), nk_size_t(stride), result, nk_size_t(resultStride),
                nk_size_t(rowsBegin), nk_size_t(rowsEnd), nil, 0, Capability.cpus.native, nil))
    }
}

extension I8: Spatials {
    public typealias SpatialOutput = F32

    public static func _nkAngularsPacked(
        _ a: UnsafePointer<I8>, _ bPacked: UnsafeRawPointer, _ result: UnsafeMutablePointer<F32>, _ rows: Int,
        _ columns: Int, _ depth: Int, _ aStride: Int, _ rStride: Int
    ) throws(Error) {
        try _nkCheck(
            nk_angulars_packed_i8_best(
                a,
                bPacked, result, nk_size_t(rows), nk_size_t(columns), nk_size_t(depth), nk_size_t(aStride),
                nk_size_t(rStride), nil, 0, Capability.cpus.native, nil))
    }

    public static func _nkEuclideansPacked(
        _ a: UnsafePointer<I8>, _ bPacked: UnsafeRawPointer, _ result: UnsafeMutablePointer<F32>, _ rows: Int,
        _ columns: Int, _ depth: Int, _ aStride: Int, _ rStride: Int
    ) throws(Error) {
        try _nkCheck(
            nk_euclideans_packed_i8_best(
                a,
                bPacked, result, nk_size_t(rows), nk_size_t(columns), nk_size_t(depth), nk_size_t(aStride),
                nk_size_t(rStride), nil, 0, Capability.cpus.native, nil))
    }

    public static func _nkAngularsSymmetric(
        _ vectors: UnsafePointer<I8>, _ result: UnsafeMutablePointer<F32>, _ nVectors: Int, _ depth: Int,
        _ stride: Int, _ resultStride: Int, _ rowsBegin: Int, _ rowsEnd: Int
    ) throws(Error) {
        try _nkCheck(
            nk_angulars_symmetric_i8_best(
                vectors,
                nk_size_t(nVectors), nk_size_t(depth), nk_size_t(stride), result, nk_size_t(resultStride),
                nk_size_t(rowsBegin), nk_size_t(rowsEnd), nil, 0, Capability.cpus.native, nil))
    }

    public static func _nkEuclideansSymmetric(
        _ vectors: UnsafePointer<I8>, _ result: UnsafeMutablePointer<F32>, _ nVectors: Int, _ depth: Int,
        _ stride: Int, _ resultStride: Int, _ rowsBegin: Int, _ rowsEnd: Int
    ) throws(Error) {
        try _nkCheck(
            nk_euclideans_symmetric_i8_best(
                vectors,
                nk_size_t(nVectors), nk_size_t(depth), nk_size_t(stride), result, nk_size_t(resultStride),
                nk_size_t(rowsBegin), nk_size_t(rowsEnd), nil, 0, Capability.cpus.native, nil))
    }
}

// MARK: - Kernel Bindings: I4x2

extension I4x2: Dots {
    public typealias DotsOutput = I32

    public static func _nkDotsPackSize(_ n: Int, _ k: Int) throws(Error) -> Int {
        var workspace = nk_workspace_t()
        try _nkCheck(
            nk_dots_pack_size_i4_best(
                nk_size_t(n), nk_size_t(valuesToDimensions(k, nk_i4_k)), &workspace, Capability.cpus.native))
        return Int(workspace.device.fastest_bytes)
    }

    public static func _nkDotsPackedShape(_ packed: UnsafeRawPointer, _ columns: inout Int, _ depth: inout Int)
        throws(Error)
    {
        var w: nk_size_t = 0
        var d: nk_size_t = 0
        try _nkCheck(nk_dots_packed_shape_i4_best(packed, &w, &d, Capability.cpus.native, nil))
        columns = Int(w)
        depth = dimensionsToValues(Int(d), nk_i4_k)
    }

    public static func _nkDotsPack(
        _ b: UnsafePointer<I4x2>, _ n: Int, _ k: Int, _ bStride: Int, _ packed: UnsafeMutableRawPointer
    ) throws(Error) {
        let cPtr = UnsafeRawPointer(b).assumingMemoryBound(to: nk_i4x2_t.self)
        try _nkCheck(
            nk_dots_pack_i4_best(
                cPtr,
                nk_size_t(n), nk_size_t(valuesToDimensions(k, nk_i4_k)), nk_size_t(bStride), packed, 0,
                nk_size_t(n), Capability.cpus.native, nil))
    }

    public static func _nkDotsPacked(
        _ a: UnsafePointer<I4x2>, _ bPacked: UnsafeRawPointer, _ c: UnsafeMutablePointer<I32>, _ m: Int, _ n: Int,
        _ k: Int, _ aStride: Int, _ cStride: Int
    ) throws(Error) {
        let cPtr = UnsafeRawPointer(a).assumingMemoryBound(to: nk_i4x2_t.self)
        try _nkCheck(
            nk_dots_packed_i4_best(
                cPtr,
                bPacked, c, nk_size_t(m), nk_size_t(n), nk_size_t(valuesToDimensions(k, nk_i4_k)),
                nk_size_t(aStride),
                nk_size_t(cStride), nil, 0, Capability.cpus.native, nil))
    }

    public static func _nkDotsSymmetric(
        _ vectors: UnsafePointer<I4x2>, _ result: UnsafeMutablePointer<I32>, _ nVectors: Int, _ depth: Int,
        _ stride: Int, _ resultStride: Int, _ rowsBegin: Int, _ rowsEnd: Int
    ) throws(Error) {
        let cPtr = UnsafeRawPointer(vectors).assumingMemoryBound(to: nk_i4x2_t.self)
        try _nkCheck(
            nk_dots_symmetric_i4_best(
                cPtr,
                nk_size_t(nVectors), nk_size_t(valuesToDimensions(depth, nk_i4_k)), nk_size_t(stride), result,
                nk_size_t(resultStride), nk_size_t(rowsBegin), nk_size_t(rowsEnd), nil, 0, Capability.cpus.native, nil
            ))
    }
}

extension I4x2: Spatials {
    public typealias SpatialOutput = F32

    public static func _nkAngularsPacked(
        _ a: UnsafePointer<I4x2>, _ bPacked: UnsafeRawPointer, _ result: UnsafeMutablePointer<F32>, _ rows: Int,
        _ columns: Int, _ depth: Int, _ aStride: Int, _ rStride: Int
    ) throws(Error) {
        let cPtr = UnsafeRawPointer(a).assumingMemoryBound(to: nk_i4x2_t.self)
        try _nkCheck(
            nk_angulars_packed_i4_best(
                cPtr,
                bPacked, result, nk_size_t(rows), nk_size_t(columns), nk_size_t(valuesToDimensions(depth, nk_i4_k)),
                nk_size_t(aStride),
                nk_size_t(rStride), nil, 0, Capability.cpus.native, nil))
    }

    public static func _nkEuclideansPacked(
        _ a: UnsafePointer<I4x2>, _ bPacked: UnsafeRawPointer, _ result: UnsafeMutablePointer<F32>, _ rows: Int,
        _ columns: Int, _ depth: Int, _ aStride: Int, _ rStride: Int
    ) throws(Error) {
        let cPtr = UnsafeRawPointer(a).assumingMemoryBound(to: nk_i4x2_t.self)
        try _nkCheck(
            nk_euclideans_packed_i4_best(
                cPtr,
                bPacked, result, nk_size_t(rows), nk_size_t(columns), nk_size_t(valuesToDimensions(depth, nk_i4_k)),
                nk_size_t(aStride),
                nk_size_t(rStride), nil, 0, Capability.cpus.native, nil))
    }

    public static func _nkAngularsSymmetric(
        _ vectors: UnsafePointer<I4x2>, _ result: UnsafeMutablePointer<F32>, _ nVectors: Int, _ depth: Int,
        _ stride: Int, _ resultStride: Int, _ rowsBegin: Int, _ rowsEnd: Int
    ) throws(Error) {
        let cPtr = UnsafeRawPointer(vectors).assumingMemoryBound(to: nk_i4x2_t.self)
        try _nkCheck(
            nk_angulars_symmetric_i4_best(
                cPtr,
                nk_size_t(nVectors), nk_size_t(valuesToDimensions(depth, nk_i4_k)), nk_size_t(stride), result,
                nk_size_t(resultStride), nk_size_t(rowsBegin), nk_size_t(rowsEnd), nil, 0, Capability.cpus.native, nil
            ))
    }

    public static func _nkEuclideansSymmetric(
        _ vectors: UnsafePointer<I4x2>, _ result: UnsafeMutablePointer<F32>, _ nVectors: Int, _ depth: Int,
        _ stride: Int, _ resultStride: Int, _ rowsBegin: Int, _ rowsEnd: Int
    ) throws(Error) {
        let cPtr = UnsafeRawPointer(vectors).assumingMemoryBound(to: nk_i4x2_t.self)
        try _nkCheck(
            nk_euclideans_symmetric_i4_best(
                cPtr,
                nk_size_t(nVectors), nk_size_t(valuesToDimensions(depth, nk_i4_k)), nk_size_t(stride), result,
                nk_size_t(resultStride), nk_size_t(rowsBegin), nk_size_t(rowsEnd), nil, 0, Capability.cpus.native, nil
            ))
    }
}

// MARK: - Kernel Bindings: U8

extension U8: Dots {
    public typealias DotsOutput = U32

    public static func _nkDotsPackSize(_ n: Int, _ k: Int) throws(Error) -> Int {
        var workspace = nk_workspace_t()
        try _nkCheck(nk_dots_pack_size_u8_best(nk_size_t(n), nk_size_t(k), &workspace, Capability.cpus.native))
        return Int(workspace.device.fastest_bytes)
    }

    public static func _nkDotsPackedShape(_ packed: UnsafeRawPointer, _ columns: inout Int, _ depth: inout Int)
        throws(Error)
    {
        var w: nk_size_t = 0
        var d: nk_size_t = 0
        try _nkCheck(nk_dots_packed_shape_u8_best(packed, &w, &d, Capability.cpus.native, nil))
        columns = Int(w)
        depth = Int(d)
    }

    public static func _nkDotsPack(
        _ b: UnsafePointer<U8>, _ n: Int, _ k: Int, _ bStride: Int, _ packed: UnsafeMutableRawPointer
    ) throws(Error) {
        try _nkCheck(
            nk_dots_pack_u8_best(
                b,
                nk_size_t(n), nk_size_t(k), nk_size_t(bStride), packed, 0, nk_size_t(n),
                Capability.cpus.native, nil))
    }

    public static func _nkDotsPacked(
        _ a: UnsafePointer<U8>, _ bPacked: UnsafeRawPointer, _ c: UnsafeMutablePointer<U32>, _ m: Int, _ n: Int,
        _ k: Int, _ aStride: Int, _ cStride: Int
    ) throws(Error) {
        try _nkCheck(
            nk_dots_packed_u8_best(
                a,
                bPacked, c, nk_size_t(m), nk_size_t(n), nk_size_t(k), nk_size_t(aStride), nk_size_t(cStride),
                nil, 0, Capability.cpus.native, nil))
    }

    public static func _nkDotsSymmetric(
        _ vectors: UnsafePointer<U8>, _ result: UnsafeMutablePointer<U32>, _ nVectors: Int, _ depth: Int,
        _ stride: Int, _ resultStride: Int, _ rowsBegin: Int, _ rowsEnd: Int
    ) throws(Error) {
        try _nkCheck(
            nk_dots_symmetric_u8_best(
                vectors,
                nk_size_t(nVectors), nk_size_t(depth), nk_size_t(stride), result, nk_size_t(resultStride),
                nk_size_t(rowsBegin), nk_size_t(rowsEnd), nil, 0, Capability.cpus.native, nil))
    }
}

extension U8: Spatials {
    public typealias SpatialOutput = F32

    public static func _nkAngularsPacked(
        _ a: UnsafePointer<U8>, _ bPacked: UnsafeRawPointer, _ result: UnsafeMutablePointer<F32>, _ rows: Int,
        _ columns: Int, _ depth: Int, _ aStride: Int, _ rStride: Int
    ) throws(Error) {
        try _nkCheck(
            nk_angulars_packed_u8_best(
                a,
                bPacked, result, nk_size_t(rows), nk_size_t(columns), nk_size_t(depth), nk_size_t(aStride),
                nk_size_t(rStride), nil, 0, Capability.cpus.native, nil))
    }

    public static func _nkEuclideansPacked(
        _ a: UnsafePointer<U8>, _ bPacked: UnsafeRawPointer, _ result: UnsafeMutablePointer<F32>, _ rows: Int,
        _ columns: Int, _ depth: Int, _ aStride: Int, _ rStride: Int
    ) throws(Error) {
        try _nkCheck(
            nk_euclideans_packed_u8_best(
                a,
                bPacked, result, nk_size_t(rows), nk_size_t(columns), nk_size_t(depth), nk_size_t(aStride),
                nk_size_t(rStride), nil, 0, Capability.cpus.native, nil))
    }

    public static func _nkAngularsSymmetric(
        _ vectors: UnsafePointer<U8>, _ result: UnsafeMutablePointer<F32>, _ nVectors: Int, _ depth: Int,
        _ stride: Int, _ resultStride: Int, _ rowsBegin: Int, _ rowsEnd: Int
    ) throws(Error) {
        try _nkCheck(
            nk_angulars_symmetric_u8_best(
                vectors,
                nk_size_t(nVectors), nk_size_t(depth), nk_size_t(stride), result, nk_size_t(resultStride),
                nk_size_t(rowsBegin), nk_size_t(rowsEnd), nil, 0, Capability.cpus.native, nil))
    }

    public static func _nkEuclideansSymmetric(
        _ vectors: UnsafePointer<U8>, _ result: UnsafeMutablePointer<F32>, _ nVectors: Int, _ depth: Int,
        _ stride: Int, _ resultStride: Int, _ rowsBegin: Int, _ rowsEnd: Int
    ) throws(Error) {
        try _nkCheck(
            nk_euclideans_symmetric_u8_best(
                vectors,
                nk_size_t(nVectors), nk_size_t(depth), nk_size_t(stride), result, nk_size_t(resultStride),
                nk_size_t(rowsBegin), nk_size_t(rowsEnd), nil, 0, Capability.cpus.native, nil))
    }
}

// MARK: - Kernel Bindings: U4x2

extension U4x2: Dots {
    public typealias DotsOutput = U32

    public static func _nkDotsPackSize(_ n: Int, _ k: Int) throws(Error) -> Int {
        var workspace = nk_workspace_t()
        try _nkCheck(
            nk_dots_pack_size_u4_best(
                nk_size_t(n), nk_size_t(valuesToDimensions(k, nk_u4_k)), &workspace, Capability.cpus.native))
        return Int(workspace.device.fastest_bytes)
    }

    public static func _nkDotsPackedShape(_ packed: UnsafeRawPointer, _ columns: inout Int, _ depth: inout Int)
        throws(Error)
    {
        var w: nk_size_t = 0
        var d: nk_size_t = 0
        try _nkCheck(nk_dots_packed_shape_u4_best(packed, &w, &d, Capability.cpus.native, nil))
        columns = Int(w)
        depth = dimensionsToValues(Int(d), nk_u4_k)
    }

    public static func _nkDotsPack(
        _ b: UnsafePointer<U4x2>, _ n: Int, _ k: Int, _ bStride: Int, _ packed: UnsafeMutableRawPointer
    ) throws(Error) {
        let cPtr = UnsafeRawPointer(b).assumingMemoryBound(to: nk_u4x2_t.self)
        try _nkCheck(
            nk_dots_pack_u4_best(
                cPtr,
                nk_size_t(n), nk_size_t(valuesToDimensions(k, nk_u4_k)), nk_size_t(bStride), packed, 0,
                nk_size_t(n), Capability.cpus.native, nil))
    }

    public static func _nkDotsPacked(
        _ a: UnsafePointer<U4x2>, _ bPacked: UnsafeRawPointer, _ c: UnsafeMutablePointer<U32>, _ m: Int, _ n: Int,
        _ k: Int, _ aStride: Int, _ cStride: Int
    ) throws(Error) {
        let cPtr = UnsafeRawPointer(a).assumingMemoryBound(to: nk_u4x2_t.self)
        try _nkCheck(
            nk_dots_packed_u4_best(
                cPtr,
                bPacked, c, nk_size_t(m), nk_size_t(n), nk_size_t(valuesToDimensions(k, nk_u4_k)),
                nk_size_t(aStride),
                nk_size_t(cStride), nil, 0, Capability.cpus.native, nil))
    }

    public static func _nkDotsSymmetric(
        _ vectors: UnsafePointer<U4x2>, _ result: UnsafeMutablePointer<U32>, _ nVectors: Int, _ depth: Int,
        _ stride: Int, _ resultStride: Int, _ rowsBegin: Int, _ rowsEnd: Int
    ) throws(Error) {
        let cPtr = UnsafeRawPointer(vectors).assumingMemoryBound(to: nk_u4x2_t.self)
        try _nkCheck(
            nk_dots_symmetric_u4_best(
                cPtr,
                nk_size_t(nVectors), nk_size_t(valuesToDimensions(depth, nk_u4_k)), nk_size_t(stride), result,
                nk_size_t(resultStride), nk_size_t(rowsBegin), nk_size_t(rowsEnd), nil, 0, Capability.cpus.native, nil
            ))
    }
}

extension U4x2: Spatials {
    public typealias SpatialOutput = F32

    public static func _nkAngularsPacked(
        _ a: UnsafePointer<U4x2>, _ bPacked: UnsafeRawPointer, _ result: UnsafeMutablePointer<F32>, _ rows: Int,
        _ columns: Int, _ depth: Int, _ aStride: Int, _ rStride: Int
    ) throws(Error) {
        let cPtr = UnsafeRawPointer(a).assumingMemoryBound(to: nk_u4x2_t.self)
        try _nkCheck(
            nk_angulars_packed_u4_best(
                cPtr,
                bPacked, result, nk_size_t(rows), nk_size_t(columns), nk_size_t(valuesToDimensions(depth, nk_u4_k)),
                nk_size_t(aStride),
                nk_size_t(rStride), nil, 0, Capability.cpus.native, nil))
    }

    public static func _nkEuclideansPacked(
        _ a: UnsafePointer<U4x2>, _ bPacked: UnsafeRawPointer, _ result: UnsafeMutablePointer<F32>, _ rows: Int,
        _ columns: Int, _ depth: Int, _ aStride: Int, _ rStride: Int
    ) throws(Error) {
        let cPtr = UnsafeRawPointer(a).assumingMemoryBound(to: nk_u4x2_t.self)
        try _nkCheck(
            nk_euclideans_packed_u4_best(
                cPtr,
                bPacked, result, nk_size_t(rows), nk_size_t(columns), nk_size_t(valuesToDimensions(depth, nk_u4_k)),
                nk_size_t(aStride),
                nk_size_t(rStride), nil, 0, Capability.cpus.native, nil))
    }

    public static func _nkAngularsSymmetric(
        _ vectors: UnsafePointer<U4x2>, _ result: UnsafeMutablePointer<F32>, _ nVectors: Int, _ depth: Int,
        _ stride: Int, _ resultStride: Int, _ rowsBegin: Int, _ rowsEnd: Int
    ) throws(Error) {
        let cPtr = UnsafeRawPointer(vectors).assumingMemoryBound(to: nk_u4x2_t.self)
        try _nkCheck(
            nk_angulars_symmetric_u4_best(
                cPtr,
                nk_size_t(nVectors), nk_size_t(valuesToDimensions(depth, nk_u4_k)), nk_size_t(stride), result,
                nk_size_t(resultStride), nk_size_t(rowsBegin), nk_size_t(rowsEnd), nil, 0, Capability.cpus.native, nil
            ))
    }

    public static func _nkEuclideansSymmetric(
        _ vectors: UnsafePointer<U4x2>, _ result: UnsafeMutablePointer<F32>, _ nVectors: Int, _ depth: Int,
        _ stride: Int, _ resultStride: Int, _ rowsBegin: Int, _ rowsEnd: Int
    ) throws(Error) {
        let cPtr = UnsafeRawPointer(vectors).assumingMemoryBound(to: nk_u4x2_t.self)
        try _nkCheck(
            nk_euclideans_symmetric_u4_best(
                cPtr,
                nk_size_t(nVectors), nk_size_t(valuesToDimensions(depth, nk_u4_k)), nk_size_t(stride), result,
                nk_size_t(resultStride), nk_size_t(rowsBegin), nk_size_t(rowsEnd), nil, 0, Capability.cpus.native, nil
            ))
    }
}

// MARK: - Kernel Bindings: U1x8 Dots

extension U1x8: Dots {
    public typealias DotsOutput = U32

    public static func _nkDotsPackSize(_ n: Int, _ k: Int) throws(Error) -> Int {
        var workspace = nk_workspace_t()
        try _nkCheck(
            nk_dots_pack_size_u1_best(
                nk_size_t(n), nk_size_t(valuesToDimensions(k, nk_u1_k)), &workspace, Capability.cpus.native))
        return Int(workspace.device.fastest_bytes)
    }

    public static func _nkDotsPackedShape(_ packed: UnsafeRawPointer, _ columns: inout Int, _ depth: inout Int)
        throws(Error)
    {
        var w: nk_size_t = 0
        var d: nk_size_t = 0
        try _nkCheck(nk_dots_packed_shape_u1_best(packed, &w, &d, Capability.cpus.native, nil))
        columns = Int(w)
        depth = dimensionsToValues(Int(d), nk_u1_k)
    }

    public static func _nkDotsPack(
        _ b: UnsafePointer<U1x8>, _ n: Int, _ k: Int, _ bStride: Int, _ packed: UnsafeMutableRawPointer
    ) throws(Error) {
        let cPtr = UnsafeRawPointer(b).assumingMemoryBound(to: nk_u1x8_t.self)
        try _nkCheck(
            nk_dots_pack_u1_best(
                cPtr,
                nk_size_t(n), nk_size_t(valuesToDimensions(k, nk_u1_k)), nk_size_t(bStride), packed, 0,
                nk_size_t(n), Capability.cpus.native, nil))
    }

    public static func _nkDotsPacked(
        _ a: UnsafePointer<U1x8>, _ bPacked: UnsafeRawPointer, _ c: UnsafeMutablePointer<U32>, _ m: Int, _ n: Int,
        _ k: Int, _ aStride: Int, _ cStride: Int
    ) throws(Error) {
        let cPtr = UnsafeRawPointer(a).assumingMemoryBound(to: nk_u1x8_t.self)
        try _nkCheck(
            nk_dots_packed_u1_best(
                cPtr,
                bPacked, c, nk_size_t(m), nk_size_t(n), nk_size_t(valuesToDimensions(k, nk_u1_k)),
                nk_size_t(aStride),
                nk_size_t(cStride), nil, 0, Capability.cpus.native, nil))
    }

    public static func _nkDotsSymmetric(
        _ vectors: UnsafePointer<U1x8>, _ result: UnsafeMutablePointer<U32>, _ nVectors: Int, _ depth: Int,
        _ stride: Int, _ resultStride: Int, _ rowsBegin: Int, _ rowsEnd: Int
    ) throws(Error) {
        let cPtr = UnsafeRawPointer(vectors).assumingMemoryBound(to: nk_u1x8_t.self)
        try _nkCheck(
            nk_dots_symmetric_u1_best(
                cPtr,
                nk_size_t(nVectors), nk_size_t(valuesToDimensions(depth, nk_u1_k)), nk_size_t(stride), result,
                nk_size_t(resultStride), nk_size_t(rowsBegin), nk_size_t(rowsEnd), nil, 0, Capability.cpus.native, nil
            ))
    }
}

// MARK: - Kernel Bindings: U1x8 Sets

extension U1x8: Sets {
    public typealias HammingOutput = U32
    public typealias JaccardOutput = F32

    public static func _nkHammingsPacked(
        _ a: UnsafePointer<U1x8>, _ bPacked: UnsafeRawPointer, _ result: UnsafeMutablePointer<U32>, _ rows: Int,
        _ columns: Int, _ depth: Int, _ aStride: Int, _ rStride: Int
    ) throws(Error) {
        let cPtr = UnsafeRawPointer(a).assumingMemoryBound(to: nk_u1x8_t.self)
        try _nkCheck(
            nk_hammings_packed_u1_best(
                cPtr, bPacked, result, nk_size_t(rows), nk_size_t(columns),
                nk_size_t(valuesToDimensions(depth, nk_u1_k)),
                nk_size_t(aStride), nk_size_t(rStride), nil, 0, Capability.cpus.native, nil))
    }

    public static func _nkHammingsSymmetric(
        _ vectors: UnsafePointer<U1x8>, _ result: UnsafeMutablePointer<U32>, _ nVectors: Int, _ depth: Int,
        _ stride: Int, _ resultStride: Int, _ rowsBegin: Int, _ rowsEnd: Int
    ) throws(Error) {
        let cPtr = UnsafeRawPointer(vectors).assumingMemoryBound(to: nk_u1x8_t.self)
        try _nkCheck(
            nk_hammings_symmetric_u1_best(
                cPtr, nk_size_t(nVectors), nk_size_t(valuesToDimensions(depth, nk_u1_k)), nk_size_t(stride), result,
                nk_size_t(resultStride), nk_size_t(rowsBegin), nk_size_t(rowsEnd), nil, 0, Capability.cpus.native, nil
            ))
    }

    public static func _nkJaccardsPacked(
        _ a: UnsafePointer<U1x8>, _ bPacked: UnsafeRawPointer, _ result: UnsafeMutablePointer<F32>, _ rows: Int,
        _ columns: Int, _ depth: Int, _ aStride: Int, _ rStride: Int
    ) throws(Error) {
        let cPtr = UnsafeRawPointer(a).assumingMemoryBound(to: nk_u1x8_t.self)
        try _nkCheck(
            nk_jaccards_packed_u1_best(
                cPtr, bPacked, result, nk_size_t(rows), nk_size_t(columns),
                nk_size_t(valuesToDimensions(depth, nk_u1_k)),
                nk_size_t(aStride), nk_size_t(rStride), nil, 0, Capability.cpus.native, nil))
    }

    public static func _nkJaccardsSymmetric(
        _ vectors: UnsafePointer<U1x8>, _ result: UnsafeMutablePointer<F32>, _ nVectors: Int, _ depth: Int,
        _ stride: Int, _ resultStride: Int, _ rowsBegin: Int, _ rowsEnd: Int
    ) throws(Error) {
        let cPtr = UnsafeRawPointer(vectors).assumingMemoryBound(to: nk_u1x8_t.self)
        try _nkCheck(
            nk_jaccards_symmetric_u1_best(
                cPtr, nk_size_t(nVectors), nk_size_t(valuesToDimensions(depth, nk_u1_k)), nk_size_t(stride), result,
                nk_size_t(resultStride), nk_size_t(rowsBegin), nk_size_t(rowsEnd), nil, 0, Capability.cpus.native, nil
            ))
    }
}
