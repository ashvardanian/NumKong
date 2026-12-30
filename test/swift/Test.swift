/**
 *  @file test/swift/Test.swift
 *  @author Ash Vardanian
 *  @date March 14, 2026
 *  @brief Swift Testing correctness tests for the NumKong Swift bindings.
 */

import Testing

@testable import NumKong

/// One kernel call on fixed inputs, and the value it must land within `tolerance` of.
struct Kernel: Sendable, CustomTestStringConvertible {
    let testDescription: String
    let expected: F64
    let tolerance: F64
    let run: @Sendable () throws -> F64

    init(
        _ name: String, _ expected: F64, within tolerance: F64 = 0.01,
        _ run: @escaping @Sendable () throws -> F64
    ) {
        self.testDescription = name
        self.expected = expected
        self.tolerance = tolerance
        self.run = run
    }
}

/// New York then London, as latitude and longitude in radians.
let newYorkLondon: [F64] = [40.7128, -74.0060, 51.5074, -0.1278].map { $0 * .pi / 180 }

let kernels: [Kernel] = {
    var kernels = [
        Kernel("I8 angular", 0) { try F64([I8](arrayLiteral: 3, 97, 127).angular([3, 97, 127])) },
        Kernel("F32 angular", 0) { try [F32](arrayLiteral: 1, 2, 3).angular([1, 2, 3]) },
        Kernel("F64 angular", 0) { try [F64](arrayLiteral: 1, 2, 3).angular([1, 2, 3]) },
        Kernel("I8 dot", 32, within: 0) { try F64([I8](arrayLiteral: 1, 2, 3).dot([4, 5, 6])) },
        Kernel("F32 dot", 32) { try [F32](arrayLiteral: 1, 2, 3).dot([4, 5, 6]) },
        Kernel("F64 dot", 32) { try [F64](arrayLiteral: 1, 2, 3).dot([4, 5, 6]) },
        Kernel("I8 euclidean", 27.0.squareRoot()) { try F64([I8](arrayLiteral: 1, 2, 3).euclidean([4, 5, 6])) },
        Kernel("F32 euclidean", 27.0.squareRoot()) { try [F32](arrayLiteral: 1, 2, 3).euclidean([4, 5, 6]) },
        Kernel("F64 euclidean", 27.0.squareRoot()) { try [F64](arrayLiteral: 1, 2, 3).euclidean([4, 5, 6]) },
        Kernel("I8 sqeuclidean", 27, within: 0) { try F64([I8](arrayLiteral: 1, 2, 3).sqeuclidean([4, 5, 6])) },
        Kernel("F32 sqeuclidean", 27) { try [F32](arrayLiteral: 1, 2, 3).sqeuclidean([4, 5, 6]) },
        Kernel("F64 sqeuclidean", 27) { try [F64](arrayLiteral: 1, 2, 3).sqeuclidean([4, 5, 6]) },
        Kernel("E4M3 dot", 32, within: 1.5) {
            try F64(
                [E4M3(float: 1), E4M3(float: 2), E4M3(float: 3)].dot([E4M3(float: 4), E4M3(float: 5), E4M3(float: 6)]))
        },
        // Lanes (1, 2, 3, 4) . (4, 5, 6, 7) = 4 + 10 + 18 + 28
        Kernel("I4x2 dot", 60, within: 0) {
            try F64(
                [I4x2(first: 1, second: 2), I4x2(first: 3, second: 4)].dot([
                    I4x2(first: 4, second: 5), I4x2(first: 6, second: 7),
                ]))
        },
        // Lanes (15, 15, 0, 1) . (15, 1, 15, 15) = 225 + 15 + 0 + 15
        Kernel("U4x2 dot", 255, within: 0) {
            try F64(
                [U4x2(first: 15, second: 15), U4x2(first: 0, second: 1)].dot([
                    U4x2(first: 15, second: 1), U4x2(first: 15, second: 15),
                ]))
        },
        Kernel("I4x2 angular", 0) {
            let a = [I4x2(first: -5, second: 3), I4x2(first: 1, second: 7)]
            return try F64(a.angular(a))
        },
        Kernel("U1x8 hamming", 16, within: 0) {
            try F64([U1x8(0xFF), U1x8(0xFF)].hamming([U1x8(0x00), U1x8(0x00)]))
        },
        Kernel("U1x8 jaccard", 0) { try F64([U1x8(0xFF)].jaccard([U1x8(0xFF)])) },
        // E2M1 codes 0x7 and 0xF are 6 and -6, so both lanes differ by 12
        Kernel("E2M1x2 sqeuclidean", 288, within: 0) { try F64([E2M1x2(0xFF)].sqeuclidean([E2M1x2(0x77)])) },
        Kernel("U1x8 sqeuclidean", 8, within: 0) { try F64([U1x8(0x00)].sqeuclidean([U1x8(0xFF)])) },
    ]
    #if !((os(macOS) || targetEnvironment(macCatalyst)) && arch(x86_64))
    kernels += [
        Kernel("F16 angular", 0) { try F64([F16](arrayLiteral: 1, 2, 3).angular([1, 2, 3])) },
        Kernel("F16 dot", 32) { try F64([F16](arrayLiteral: 1, 2, 3).dot([4, 5, 6])) },
        Kernel("F16 euclidean", 27.0.squareRoot()) {
            try F64([F16](arrayLiteral: 1, 2, 3).euclidean([4, 5, 6]))
        },
        Kernel("F16 sqeuclidean", 27) { try F64([F16](arrayLiteral: 1, 2, 3).sqeuclidean([4, 5, 6])) },
    ]
    #endif
    return kernels
}()

@Test func capabilities() throws {
    let cpu = Device.cpu
    let enabled = try cpu.capabilitiesEnabled
    print("Capability: \(enabled)")
    let names: [(Capability, String)] = [
        (.serial, "serial"), (.neon, "neon"), (.neonHalf, "neonhalf"), (.neonBFDot, "neonbfdot"),
        (.neonFHM, "neonfhm"), (.neonSDot, "neonsdot"), (.neonFP8, "neonfp8"), (.sve, "sve"),
        (.sveHalf, "svehalf"), (.sveSDot, "svesdot"), (.sveBFDot, "svebfdot"), (.sve2, "sve2"),
        (.sme, "sme"), (.smeF64, "smef64"), (.smeBI32, "smebi32"), (.haswell, "haswell"),
        (.alder, "alder"), (.sierra, "sierra"), (.skylake, "skylake"), (.iceLake, "icelake"),
        (.genoa, "genoa"), (.turin, "turin"), (.sapphire, "sapphire"), (.diamond, "diamond"),
        (.sapphireAMX, "sapphireamx"), (.graniteAMX, "graniteamx"), (.diamondAMX, "diamondamx"), (.rvv, "rvv"),
        (.rvvBF16, "rvvbf16"), (.rvvHalf, "rvvhalf"), (.rvvBB, "rvvbb"), (.v128, "v128"),
        (.v128Relaxed, "v128relaxed"), (.powerVSX, "powervsx"), (.loongsonASX, "loongsonasx"), (.powerMMA, "powermma"),
        (.cuda, "cuda"),
        (.ampere, "ampere"), (.ada, "ada"), (.hopper, "hopper"), (.blackwell, "blackwell"),
        (.blackwellRTX, "blackwellrtx"), (.blackwellUltra, "blackwellultra"), (.rocm, "rocm"), (.cdna3, "cdna3"),
        (.cdna4, "cdna4"), (.cdna5, "cdna5"), (.metal, "metal"), (.apple9, "apple9"), (.apple10, "apple10"),
    ]
    for (capability, name) in names { #expect(capability.description == name) }
    #expect(Capability.cpus.union(.gpus).isSubset(of: .any))
    #expect(Capability.cpus.intersection(.gpus).isEmpty)
    #expect(enabled.contains(.serial))
    #expect(enabled.isSubset(of: try cpu.capabilitiesDetected.union(cpu.capabilitiesCompiled)))
    #expect(try Device.countDevices(.cpu) == 1)
    #expect(throws: NumKong.Error.self) { try Device(kind: .cpu, ordinal: 1) }
    for kind in [DeviceKind.cuda, .rocm, .metal] {
        let count = try Device.countDevices(kind)
        #expect(throws: NumKong.Error.self) { try Device(kind: kind, ordinal: count) }
    }
}

@Test(arguments: kernels)
func kernel(_ kernel: Kernel) throws {
    let result = try kernel.run()
    #expect(abs(result - kernel.expected) <= kernel.tolerance)
}

@Test(arguments: [([], []), ([1, 2], [1]), ([1, 2], [1, 2, 3])] as [([F32], [F32])])
func mismatchedLengthsThrow(_ a: [F32], _ b: [F32]) {
    #expect { try a.dot(b) } throws: { ($0 as? NumKong.Error)?.status == .unexpectedDimensions }
}

@Test func bf16Roundtrip() {
    #expect(BF16(float: 1.5).float == 1.5)
}

@Test func i4x2Lanes() {
    let x = I4x2(first: 7, second: -8)
    #expect(x.bitPattern == 0x87)
    #expect((x.first, x.second) == (7, -8))
    #expect((I4x2(bitPattern: 0xFF).first, I4x2(bitPattern: 0xFF).second) == (-1, -1))
}

@Test func u4x2Lanes() {
    let x = U4x2(first: 1, second: 15)
    #expect(x.bitPattern == 0xF1)
    #expect((x.first, x.second) == (1, 15))
}

@Test func u1x8Lanes() {
    let x = U1x8(0b10110011)
    #expect(x.bitPattern == 0b10110011)
    #expect(x.popcount == 5)
}

@Test func tensorFromArray() throws {
    let t = try Tensor<F32>.fromArray([1, 2, 3, 4, 5, 6], rows: 2, columns: 3)
    #expect((t.rows, t.columns, t.count) == (2, 3, 6))
    #expect([t[0, 0], t[0, 2], t[1, 0], t[1, 2]] == [1, 3, 4, 6])
}

@Test func tensorZeros() throws {
    let t = try Tensor<F32>.zeros(rows: 3, columns: 4)
    #expect((t.rows, t.columns) == (3, 4))
    #expect((0..<3).allSatisfy { t.row($0).allSatisfy { $0 == 0 } })
}

@Test func tensorRejectsEmpty() {
    #expect { try Tensor<F32>.zeros(rows: 0, columns: 4) } throws: {
        ($0 as? NumKong.Error)?.status == .unexpectedDimensions
    }
}

@Test func tensorResizeWithinCapacity() throws {
    let t = try Tensor<F32>.fromArray([1, 2, 3, 4, 5, 6, 7, 8], rows: 2, columns: 4)
    #expect(t.resize(rows: 2, columns: 2))
    #expect((t.rows, t.columns, t.count, t.capacity) == (2, 2, 4, 8))
    #expect((t[0, 0], t[1, 1]) == (1, 4))  // storage never moves within capacity
    #expect(!t.resize(rows: 3, columns: 4))  // 12 > 8, left unchanged
    #expect((t.rows, t.columns) == (2, 2))
}

@Test func tensorReserveAndClear() throws {
    let t = try Tensor<F32>.fromArray([1, 2, 3, 4], rows: 1, columns: 4)
    t.reserve(64)
    #expect(t.capacity >= 64)
    #expect(t.count == 4)  // reserve grows capacity, it does not reshape
    #expect((t[0, 0], t[0, 3]) == (1, 4))
    #expect(t.resize(rows: 8, columns: 8))
    #expect(t.count == 64)
    t.clear()
    #expect(t.count == 0)
    #expect(t.capacity >= 64)
}

@Test func tensorDotsPacked() throws {
    let a = try Tensor<F32>.fromArray([1, 2, 3, 4, 5, 6], rows: 2, columns: 3)
    let b = try Tensor<F32>.fromArray([7, 8, 9, 1, 0, 1], rows: 2, columns: 3)
    let packed = try DotsPackedMatrix(packing: b)
    #expect(try packed.shape == DotsPackedShape(columns: 2, depth: 3))
    #expect(packed.withBytes { $0.byteCount } > 0)
    let result = try a.dotsPacked(packed)
    #expect((result.rows, result.columns) == (2, 2))
    for (row, column, expected) in [(0, 0, 50.0), (0, 1, 4.0), (1, 0, 122.0), (1, 1, 10.0)] {
        #expect(abs(F64(result[row, column]) - expected) <= 0.01)
    }
    let address = packed.withBytes { $0.withUnsafeBytes { $0.baseAddress } }
    try packed.assign(a.view)
    #expect(packed.withBytes { $0.withUnsafeBytes { $0.baseAddress } } == address)
    #expect(try a.dotsPacked(packed)[0, 0] == 14)
}

@Test func tensorDotsPackedTransposed() throws {
    let a = try Tensor<F32>.fromArray([1, 2, 3, 4, 5, 6], rows: 2, columns: 3)
    let w = try Tensor<F32>.fromArray([7, 8, 9, 10, 11, 12], rows: 3, columns: 2)
    let packed = try DotsPackedMatrix(packingTransposed: w.view)
    let address = packed.withBytes { $0.withUnsafeBytes { $0.baseAddress } }
    try packed.assignTransposed(w.view)
    #expect(packed.withBytes { $0.withUnsafeBytes { $0.baseAddress } } == address)
    let result = try a.dotsPacked(packed)  // a × w, read through wᵀ
    #expect((result.rows, result.columns) == (2, 2))
    for (row, column, expected) in [(0, 0, 58.0), (0, 1, 64.0), (1, 0, 139.0), (1, 1, 154.0)] {
        #expect(abs(F64(result[row, column]) - expected) <= 0.01)
    }
}

@Test func tensorDotsPackedGradients() throws {
    // c = a × bᵀ with a: 2×2 and b: 3×2, so dA = dC × b and dB = dCᵀ × a
    let a = try Tensor<BF16>.fromArray([1.0, 2.0, 3.0, 4.0], rows: 2, columns: 2)
    let b = try Tensor<BF16>.fromArray([1.0, 0.0, 2.0, 1.0, -1.0, 3.0], rows: 3, columns: 2)
    let cGradient = try Tensor<F32>.fromArray([1, -2, 0.5, 3, 1, -1], rows: 2, columns: 3)
    let (aGradient, bGradient) = try a.dotsPackedGradients(DotsPackedMatrix(packingTransposed: b.view), cGradient)
    #expect([aGradient[0, 0], aGradient[0, 1], aGradient[1, 0], aGradient[1, 1]] == [-3.5, -0.5, 6, -2])
    #expect((bGradient.rows, bGradient.columns) == (3, 2))
    #expect([bGradient[0, 0], bGradient[0, 1], bGradient[2, 0], bGradient[2, 1]] == [10, 14, -2.5, -3])
}

@Test func packedSizeMismatchThrows() throws {
    let packed = try DotsPackedMatrix(packing: Tensor<F32>.zeros(rows: 2, columns: 3))
    for (depth, columns) in [(4, 2), (3, 3)] {
        let a = try Tensor<F32>.zeros(rows: 1, columns: depth)
        var span = try Tensor<F64>.zeros(rows: 1, columns: columns).span
        #expect { try dotsPacked(a.view, packed, &span) } throws: {
            ($0 as? NumKong.Error)?.status == .unexpectedDimensions
        }
    }
}

@Test func tensorAngularsPacked() throws {
    let a = try Tensor<F32>.fromArray([1, 0, 0, 0, 1, 0], rows: 2, columns: 3)
    let result = try a.angularsPacked(DotsPackedMatrix(packing: a))
    #expect(abs(result[0, 0]) <= 0.01)
    #expect(abs(result[0, 1] - 1) <= 0.05)
    #expect(abs(result[1, 0] - 1) <= 0.05)
    #expect(abs(result[1, 1]) <= 0.01)
}

@Test func hammingsPacked() throws {
    let a = try Tensor<U1x8>.fromArray([U1x8(0xFF), U1x8(0x00), U1x8(0x00), U1x8(0xFF)], rows: 2, columns: 2)
    let b = try Tensor<U1x8>.fromArray([U1x8(0xFF), U1x8(0xFF)], rows: 1, columns: 2)
    let result = try a.hammingsPacked(DotsPackedMatrix(packing: b))
    #expect((result.rows, result.columns) == (2, 1))
    #expect([result[0, 0], result[1, 0]] == [8, 8])  // each row misses one full byte of all-ones
}

@Test func hammingsSymmetric() throws {
    let t = try Tensor<U1x8>.fromArray([U1x8(0xFF), U1x8(0x00), U1x8(0x0F)], rows: 3, columns: 1)
    let result = try t.hammingsSymmetric()
    #expect((result.rows, result.columns) == (3, 3))
    #expect([result[0, 0], result[1, 1], result[2, 2], result[0, 1]] == [0, 0, 0, 8])
}

@Test func jaccardsPacked() throws {
    let a = try Tensor<U1x8>.fromArray([U1x8(0xFF), U1x8(0x00)], rows: 1, columns: 2)
    let result = try a.jaccardsPacked(DotsPackedMatrix(packing: a))
    #expect((result.rows, result.columns) == (1, 1))
    #expect(abs(result[0, 0]) <= 0.01)  // identical sets, and NaN fails this too
}

@Test func jaccardsSymmetric() throws {
    let t = try Tensor<U1x8>.fromArray([U1x8(0xFF), U1x8(0xFF), U1x8(0x00)], rows: 3, columns: 1)
    let result = try t.jaccardsSymmetric()
    #expect((result.rows, result.columns) == (3, 3))
    #expect(abs(result[0, 1]) <= 0.01)
}

@Test func maxsimF32() throws {
    let t = try Tensor<F32>.fromArray([1, 0, 0, 0, 0, 1, 0, 0], rows: 2, columns: 4)
    let packed = try MaxSimPackedMatrix(packing: t.view)
    #expect(try packed.shape == MaxSimPackedShape(vectors: 2, depth: 4))
    #expect(packed.withBytes { $0.byteCount } > 0)
    #expect(try packed.maxsimPacked(packed).isFinite)
    let address = packed.withBytes { $0.withUnsafeBytes { $0.baseAddress } }
    try packed.assign(t.view)
    #expect(packed.withBytes { $0.withUnsafeBytes { $0.baseAddress } } == address)
}

@Test func geospatialPacked() throws {
    let c = newYorkLondon
    let newYork = try HaversinesPackedMatrix(latitudes: [c[0]].span, longitudes: [c[1]].span)
    let london = try HaversinesPackedMatrix(latitudes: [c[2]].span, longitudes: [c[3]].span)
    #expect(try london.shape == GeospatialPackedShape(points: 1))
    let greatCircle = try newYork.haversinesPacked(london)
    #expect(abs(greatCircle[0, 0] - 5_570_000) <= 5_000)
    let address = london.withBytes { $0.withUnsafeBytes { $0.baseAddress } }
    try london.assign(latitudes: [c[0]].span, longitudes: [c[1]].span)
    #expect(london.withBytes { $0.withUnsafeBytes { $0.baseAddress } } == address)
    #expect(try newYork.haversinesPacked(london)[0, 0] <= 1)
    let newYorkEllipsoid = try VincentysPackedMatrix(latitudes: [c[0]].span, longitudes: [c[1]].span)
    let londonEllipsoid = try VincentysPackedMatrix(latitudes: [c[2]].span, longitudes: [c[3]].span)
    let geodesic = try newYorkEllipsoid.vincentysPacked(londonEllipsoid)
    #expect(abs(geodesic[0, 0] - 5_585_000) <= 20_000)
    try londonEllipsoid.assign(latitudes: [c[0]].span, longitudes: [c[1]].span)
    #expect(try newYorkEllipsoid.vincentysPacked(londonEllipsoid)[0, 0] <= 1)
    var refused = false
    do { _ = try HaversinesPackedMatrix(latitudes: [c[0]].span, longitudes: [F64]().span) } catch { refused = true }
    #expect(refused)
}

@Test func maxsimBF16() throws {
    let t = try Tensor<BF16>.fromArray([1, 0, 0, 0, 0, 1, 0, 0].map { BF16(float: $0) }, rows: 2, columns: 4)
    #expect(try MaxSimPackedMatrix(packing: t.view).maxsimPacked(MaxSimPackedMatrix(packing: t.view)).isFinite)
}
