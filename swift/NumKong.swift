/**
 *  @file swift/NumKong.swift
 *  @author Ash Vardanian
 *  @date March 14, 2026
 *  @brief Geospatial packs, capability detection, and thread configuration.
 */

import NumKongC

// MARK: - Geospatial Packs

/// The logical shape of a ``HaversinesPackedMatrix`` or a ``VincentysPackedMatrix``.
public struct GeospatialPackedShape: Equatable, Sendable {
    /// Packed points.
    public let points: Int
}

/// Owns points packed once as unit vectors on the mean sphere, for great-circle distances.
public final class HaversinesPackedMatrix: @unchecked Sendable {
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

    /// Packs the points at `latitudes` and `longitudes`, in radians, one value per point in each.
    public convenience init(latitudes: Span<F64>, longitudes: Span<F64>) throws(Error) {
        self.init(storage: UnsafeMutableRawBufferPointer(start: nil, count: 0))
        try assign(latitudes: latitudes, longitudes: longitudes)
    }

    /// Repacks the points at `latitudes` and `longitudes` into this pack, in place when the packed
    /// size is unchanged. A failed refill leaves the contents unspecified.
    public func assign(latitudes: Span<F64>, longitudes: Span<F64>) throws(Error) {
        guard latitudes.count > 0 && latitudes.count == longitudes.count else {
            throw fail(.unexpectedDimensions, "latitudes and longitudes must hold the same positive count")
        }
        let capabilities = Capability.cpus.native
        var workspace = nk_workspace_t()
        try _nkCheck(nk_haversines_pack_size_f64_best(nk_size_t(latitudes.count), &workspace, capabilities))
        _nkResizePack(&storage, Int(workspace.device.fastest_bytes))
        try latitudes.withUnsafeBufferPointer { (latitudes) throws(Error) in
            try longitudes.withUnsafeBufferPointer { (longitudes) throws(Error) in
                try _nkCheck(
                    nk_haversines_pack_f64_best(
                        latitudes.baseAddress, longitudes.baseAddress, nk_size_t(latitudes.count),
                        storage.baseAddress, capabilities, nil))
            }
        }
    }

    /// The packed point count, read from the buffer's self-describing header.
    public var shape: GeospatialPackedShape {
        get throws(Error) {
            var points: nk_size_t = 0
            try _nkCheck(
                nk_haversines_packed_shape_f64_best(storage.baseAddress, &points, Capability.cpus.native, nil))
            return GeospatialPackedShape(points: Int(points))
        }
    }

    /// Computes great-circle distances in meters from every point of `self` to every point of
    /// `columns`, owning the result.
    public func haversinesPacked(_ columns: HaversinesPackedMatrix) throws(Error) -> Tensor<F64> {
        let result = try Tensor<F64>._zeroInitialized(rows: shape.points, columns: columns.shape.points)
        var resultSpan = result.span
        try NumKong.haversinesPacked(self, columns, &resultSpan)
        return result
    }
}

/// Computes great-circle distances in meters from every point of `rows` to every point of `columns`
/// into `result`, one row per point of `rows`.
public func haversinesPacked(
    _ rows: HaversinesPackedMatrix, _ columns: HaversinesPackedMatrix, _ result: inout MatrixSpan<F64>
) throws(Error) {
    try _nkValidateMatrixSpan(result)
    try _nkCheck(
        nk_haversines_packed_f64_best(
            rows.storage.baseAddress, nk_size_t(result.rows),
            columns.storage.baseAddress, nk_size_t(result.columns),
            result.baseAddress, nk_size_t(result.rowStrideBytes), Capability.cpus.native, nil))
}

/// Owns points packed once on the WGS-84 ellipsoid, for Vincenty geodesic distances.
public final class VincentysPackedMatrix: @unchecked Sendable {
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

    /// Packs the points at `latitudes` and `longitudes`, in radians, one value per point in each.
    public convenience init(latitudes: Span<F64>, longitudes: Span<F64>) throws(Error) {
        self.init(storage: UnsafeMutableRawBufferPointer(start: nil, count: 0))
        try assign(latitudes: latitudes, longitudes: longitudes)
    }

    /// Repacks the points at `latitudes` and `longitudes` into this pack, in place when the packed
    /// size is unchanged. A failed refill leaves the contents unspecified.
    public func assign(latitudes: Span<F64>, longitudes: Span<F64>) throws(Error) {
        guard latitudes.count > 0 && latitudes.count == longitudes.count else {
            throw fail(.unexpectedDimensions, "latitudes and longitudes must hold the same positive count")
        }
        let capabilities = Capability.cpus.native
        var workspace = nk_workspace_t()
        try _nkCheck(nk_vincentys_pack_size_f64_best(nk_size_t(latitudes.count), &workspace, capabilities))
        _nkResizePack(&storage, Int(workspace.device.fastest_bytes))
        try latitudes.withUnsafeBufferPointer { (latitudes) throws(Error) in
            try longitudes.withUnsafeBufferPointer { (longitudes) throws(Error) in
                try _nkCheck(
                    nk_vincentys_pack_f64_best(
                        latitudes.baseAddress, longitudes.baseAddress, nk_size_t(latitudes.count),
                        storage.baseAddress, capabilities, nil))
            }
        }
    }

    /// The packed point count, read from the buffer's self-describing header.
    public var shape: GeospatialPackedShape {
        get throws(Error) {
            var points: nk_size_t = 0
            try _nkCheck(
                nk_vincentys_packed_shape_f64_best(storage.baseAddress, &points, Capability.cpus.native, nil))
            return GeospatialPackedShape(points: Int(points))
        }
    }

    /// Computes Vincenty geodesic distances in meters from every point of `self` to every point of
    /// `columns`, owning the result.
    public func vincentysPacked(_ columns: VincentysPackedMatrix) throws(Error) -> Tensor<F64> {
        let result = try Tensor<F64>._zeroInitialized(rows: shape.points, columns: columns.shape.points)
        var resultSpan = result.span
        try NumKong.vincentysPacked(self, columns, &resultSpan)
        return result
    }
}

/// Computes Vincenty geodesic distances in meters from every point of `rows` to every point of
/// `columns` into `result`, one row per point of `rows`.
public func vincentysPacked(
    _ rows: VincentysPackedMatrix, _ columns: VincentysPackedMatrix, _ result: inout MatrixSpan<F64>
) throws(Error) {
    try _nkValidateMatrixSpan(result)
    try _nkCheck(
        nk_vincentys_packed_f64_best(
            rows.storage.baseAddress, nk_size_t(result.rows),
            columns.storage.baseAddress, nk_size_t(result.columns),
            result.baseAddress, nk_size_t(result.rowStrideBytes), Capability.cpus.native, nil))
}

// MARK: - Capabilities and Devices

/// A set of capabilities of a CPU or a GPU, as a ``Device`` reports them.
public struct Capability: OptionSet, Sendable, CustomStringConvertible {
    public let rawValue: UInt64
    public init(rawValue: UInt64) { self.rawValue = rawValue }

    /// The C API's mask: `UInt` on Linux arm64, where `nk_capability_t` is `unsigned long`.
    @usableFromInline var native: nk_capability_t { nk_capability_t(rawValue) }

    public static let serial = Capability(rawValue: 1 << 0)
    public static let neon = Capability(rawValue: 1 << 1)
    public static let neonHalf = Capability(rawValue: 1 << 2)
    public static let neonBFDot = Capability(rawValue: 1 << 3)
    public static let neonFHM = Capability(rawValue: 1 << 4)
    public static let neonSDot = Capability(rawValue: 1 << 5)
    public static let neonFP8 = Capability(rawValue: 1 << 6)
    public static let sve = Capability(rawValue: 1 << 7)
    public static let sveHalf = Capability(rawValue: 1 << 8)
    public static let sveSDot = Capability(rawValue: 1 << 9)
    public static let sveBFDot = Capability(rawValue: 1 << 10)
    public static let sve2 = Capability(rawValue: 1 << 11)
    public static let sme = Capability(rawValue: 1 << 12)
    public static let smeF64 = Capability(rawValue: 1 << 13)
    public static let smeBI32 = Capability(rawValue: 1 << 14)
    public static let haswell = Capability(rawValue: 1 << 15)
    public static let alder = Capability(rawValue: 1 << 16)
    public static let sierra = Capability(rawValue: 1 << 17)
    public static let skylake = Capability(rawValue: 1 << 18)
    public static let iceLake = Capability(rawValue: 1 << 19)
    public static let genoa = Capability(rawValue: 1 << 20)
    public static let turin = Capability(rawValue: 1 << 21)
    public static let sapphire = Capability(rawValue: 1 << 22)
    public static let diamond = Capability(rawValue: 1 << 23)
    public static let sapphireAMX = Capability(rawValue: 1 << 24)
    public static let graniteAMX = Capability(rawValue: 1 << 25)
    public static let diamondAMX = Capability(rawValue: 1 << 26)
    public static let rvv = Capability(rawValue: 1 << 27)
    public static let rvvBF16 = Capability(rawValue: 1 << 28)
    public static let rvvHalf = Capability(rawValue: 1 << 29)
    public static let rvvBB = Capability(rawValue: 1 << 30)
    public static let v128 = Capability(rawValue: 1 << 31)
    public static let v128Relaxed = Capability(rawValue: 1 << 32)
    public static let powerVSX = Capability(rawValue: 1 << 33)
    public static let loongsonASX = Capability(rawValue: 1 << 34)
    public static let powerMMA = Capability(rawValue: 1 << 35)

    public static let cuda = Capability(rawValue: 1 << 48)
    public static let ampere = Capability(rawValue: 1 << 49)
    public static let ada = Capability(rawValue: 1 << 50)
    public static let hopper = Capability(rawValue: 1 << 51)
    public static let blackwell = Capability(rawValue: 1 << 52)
    public static let blackwellRTX = Capability(rawValue: 1 << 53)
    public static let blackwellUltra = Capability(rawValue: 1 << 54)
    public static let rocm = Capability(rawValue: 1 << 56)
    public static let cdna3 = Capability(rawValue: 1 << 57)
    public static let cdna4 = Capability(rawValue: 1 << 58)
    public static let cdna5 = Capability(rawValue: 1 << 59)
    public static let metal = Capability(rawValue: 1 << 60)
    public static let apple9 = Capability(rawValue: 1 << 61)
    public static let apple10 = Capability(rawValue: 1 << 62)

    /// Every CPU capability, the bits below the first GPU vendor's, which every CPU kernel call
    /// passes, as the library clamps it to ``Device/capabilitiesEnabled``.
    public static let cpus = Capability(rawValue: (1 << 48) - 1)
    /// Every GPU capability.
    public static let gpus: Capability = [
        .cuda, .ampere, .ada, .hopper, .blackwell, .blackwellRTX, .blackwellUltra, .rocm, .cdna3, .cdna4, .cdna5,
        .metal, .apple9, .apple10,
    ]
    /// Every capability.
    public static let any = Capability(rawValue: .max)

    /// The capability names, comma-separated, like "serial,haswell".
    public var description: String {
        String(unsafeUninitializedCapacity: Int(NUMKONG_CAPABILITIES_NAME_CAPACITY)) { names in
            names.withMemoryRebound(to: CChar.self) {
                Int(nk_capabilities_name(native, $0.baseAddress, nk_size_t($0.count)))
            }
        }
    }
}

/// Which runtime a device belongs to, as the `nk_<kind>_*` C functions name it.
public enum DeviceKind: Sendable {
    case cpu, cuda, rocm, metal
}

/// Why a call failed, one case per failing `nk_status_t`, which `nk_status_name` spells.
public enum Status: I32, Sendable {
    case badAlloc = -10
    case unexpectedDimensions = -15
    case missingGPU = -16
    case deviceCodeMismatch = -17
    case deviceMemoryMismatch = -18
    case missingKernel = -19
    case misaligned = -20
    case missingLibrary = -22
    case unsupported = -23

    /// The C spelling, like "unexpected_dimensions".
    public var name: String { String(cString: nk_status_name(nk_status_t(rawValue: rawValue))) }
}

/// One failed call: a status every caller can branch on, and the detail the status cannot
/// carry.
public struct Error: Swift.Error, CustomStringConvertible, Equatable, Sendable {
    /// The failure identity, shared with the C library.
    public let status: Status
    /// This binding's detail when it rejected the call itself, else empty.
    public let message: String

    public var description: String {
        message.isEmpty ? "numkong: \(status.name)" : "numkong: \(status.name): \(message)"
    }
}

/// Builds the failure this binding reports for a fault it caught before the boundary.
@usableFromInline
func fail(_ status: Status, _ message: String) -> Error { Error(status: status, message: message) }

/// One device NumKong can run kernels on: the host CPU, or a GPU by its runtime's own ordinal, the
/// one `cudaSetDevice` or `hipSetDevice` takes, or the position in Metal's device list.
///
/// Prefer ``capabilitiesEnabled`` unless you specifically mean one of the raw axes:
/// ``capabilitiesDetected`` describes the device and says nothing about whether a kernel was
/// compiled into this binary, so selecting on it alone claims support for code that may not exist.
public struct Device: Sendable, Equatable {
    public let kind: DeviceKind
    public let ordinal: Int

    /// The host CPU, which every build has.
    public static let cpu = Device(kind: .cpu, unchecked: 0)

    private init(kind: DeviceKind, unchecked ordinal: Int) {
        self.kind = kind
        self.ordinal = ordinal
    }

    /// Device `ordinal` of `kind`.
    /// - Throws: ``Error`` past the last device of `kind`.
    public init(kind: DeviceKind, ordinal: Int) throws(Error) {
        guard ordinal >= 0, ordinal < (try Device.countDevices(kind)) else {
            throw fail(.missingGPU, "no \(kind) device \(ordinal)")
        }
        self.init(kind: kind, unchecked: ordinal)
    }

    /// How many devices of `kind` the process sees: one CPU, or the GPUs its runtime counts,
    /// zero without one.
    /// - Throws: ``Error`` when the runtime can't be queried.
    public static func countDevices(_ kind: DeviceKind) throws(Error) -> Int {
        var count: nk_size_t = 1
        var status = nk_success_k
        switch kind {
        case .cpu: break
        case .cuda: status = nk_count_devices_cuda(&count)
        case .rocm: status = nk_count_devices_rocm(&count)
        case .metal: status = nk_count_devices_metal(&count)
        }
        if status == nk_missing_gpu_k { return 0 }
        try _nkCheck(status)
        return Int(count)
    }

    /// The mask that the query of this device's kind writes.
    private func query(
        _ cpu: (UnsafeMutablePointer<nk_capability_t>?) -> nk_status_t, _ cuda: GPUQuery, _ rocm: GPUQuery,
        _ metal: GPUQuery
    ) throws(Error) -> Capability {
        var mask: nk_capability_t = 0
        let device = nk_size_t(ordinal)
        switch kind {
        case .cpu: try _nkCheck(cpu(&mask))
        case .cuda: try _nkCheck(cuda(device, &mask))
        case .rocm: try _nkCheck(rocm(device, &mask))
        case .metal: try _nkCheck(metal(device, &mask))
        }
        return Capability(rawValue: UInt64(mask))
    }

    private typealias GPUQuery = (nk_size_t, UnsafeMutablePointer<nk_capability_t>?) -> nk_status_t

    /// What this device runs, whether or not this binary holds kernels for it.
    public var capabilitiesDetected: Capability {
        get throws(Error) {
            try query(
                nk_capabilities_detected_cpu, nk_capabilities_detected_cuda,
                nk_capabilities_detected_rocm, nk_capabilities_detected_metal)
        }
    }

    /// What this binary holds kernels for, on a GPU only the code this one runs, whether or not it
    /// offers them.
    public var capabilitiesCompiled: Capability {
        get throws(Error) {
            try query(
                nk_capabilities_compiled_cpu, nk_capabilities_compiled_cuda,
                nk_capabilities_compiled_rocm, nk_capabilities_compiled_metal)
        }
    }

    /// What this device's kernel calls run within: ``capabilitiesDetected`` and
    /// ``capabilitiesCompiled`` at once. On the CPU the library settles it as it loads, and it always
    /// contains ``Capability/serial``.
    public var capabilitiesEnabled: Capability {
        get throws(Error) {
            try query(
                nk_capabilities_enabled_cpu, nk_capabilities_enabled_cuda,
                nk_capabilities_enabled_rocm, nk_capabilities_enabled_metal)
        }
    }

    /// Configures the current thread for `capabilities`, usually ``capabilitiesEnabled``, e.g. AMX
    /// tile state on x86. Must be called once per thread before using AMX operations.
    /// - Throws: ``Error`` on a GPU, which has no thread state to configure.
    public func configureThread(_ capabilities: Capability) throws(Error) {
        guard kind == .cpu else { throw fail(.missingKernel, "GPUs have no thread state to configure") }
        try _nkCheck(nk_configure_thread_cpu(capabilities.native))
    }

}

/// Throws the ``Error`` a C call reports, if any.
@usableFromInline
func _nkCheck(_ status: nk_status_t) throws(Error) {
    guard status != nk_success_k else { return }
    throw Error(status: Status(rawValue: status.rawValue) ?? .deviceCodeMismatch, message: "")
}
