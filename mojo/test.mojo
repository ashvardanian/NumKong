"""The Mojo binding's tests, registered in `main` since Mojo has no test discovery.

Every verb is compared with a plain loop over whole numbers small enough for every kind to hold.
Tests that need a GPU are skipped where none answers.

File: mojo/test.mojo
Author: Ash Vardanian
Date: December 28, 2026
"""

from std.complex import ComplexScalar
from std import math
from std.testing import TestSuite, assert_almost_equal, assert_equal, assert_false, assert_true

from numkong import (
    EVERY_KEY,
    NO_POSITION,
    AttentionPackedMatrix,
    BlockScaledMatrix,
    BlockScaledMatrixSpan,
    BlockScaledMatrixView,
    Capabilities,
    CPUStream,
    CUDADeviceAllocator,
    CUDAPinnedAllocator,
    CUDAStream,
    CUDAUnifiedAllocator,
    DotsPackedMatrix,
    HaversinesPackedMatrix,
    HeapAllocator,
    Library,
    Matrix,
    MatrixSpan,
    MatrixView,
    MaxSimPackedMatrix,
    ScalarKind,
    ShapesPackedMatrix,
    Status,
    TerrainPackedMatrix,
    Vector,
    VincentysPackedMatrix,
    add,
    add_inplace,
    alignment,
    alignment_workspace,
    angular,
    angulars_packed,
    angulars_packed_workspace,
    angulars_symmetric,
    angulars_symmetric_workspace,
    atan,
    atan_inplace,
    attention_append,
    attention_pack,
    attention_packed,
    attention_packed_gradients,
    attention_packed_gradients_workspace,
    attention_packed_shape,
    attention_packed_workspace,
    attention_rope,
    bilinear,
    blend,
    blend_inplace,
    cast,
    chamfers_packed,
    chamfers_packed_workspace,
    clearances_packed,
    copy,
    cos,
    crossentropy,
    decode_to,
    dot,
    dot_result,
    dots_pack,
    dots_pack_size,
    dots_pack_transposed,
    dots_packed,
    dots_packed_gradients,
    dots_packed_gradients_workspace,
    dots_packed_shape,
    dots_packed_workspace,
    dots_symmetric,
    dots_symmetric_workspace,
    encode_from,
    euclidean,
    euclideans_packed,
    euclideans_packed_workspace,
    euclideans_symmetric,
    euclideans_symmetric_workspace,
    fma,
    fma_inplace,
    from_f32,
    gromovwassersteins_packed,
    gromovwassersteins_packed_workspace,
    hamming,
    hammings_packed,
    hammings_packed_workspace,
    hammings_symmetric,
    hammings_symmetric_workspace,
    hausdorffs_packed,
    haversines_pack,
    haversines_packed,
    jaccard,
    jaccards_packed,
    jaccards_packed_workspace,
    jaccards_symmetric,
    jaccards_symmetric_workspace,
    jensenshannon,
    kullbackleibler,
    mahalanobis,
    maxsim,
    maxsim_pack,
    maxsim_pack_size,
    maxsim_packed_shape,
    minmax,
    minmax_result,
    moments,
    order,
    rmscast,
    rmsds_packed,
    rmsnorm,
    rmsnorm_gradients,
    rsqrt,
    saturating_add,
    saturating_mul,
    scale,
    scale_inplace,
    shapes_pack,
    shapes_pack_normalized,
    shapes_packed_poses,
    shapes_packed_shape,
    shapes_unpack,
    sin,
    sparse_dot,
    sparse_intersect,
    sqeuclidean,
    sqeuclideans3d,
    sqrt,
    squares_result,
    sum_result,
    superposition,
    swiglu,
    swiglu_gradients,
    terrain_heights_packed,
    terrain_pack,
    to_f32,
    vdot,
    vincentys_pack,
    vincentys_packed,
    warping,
    warping_workspace,
    warpingprocrustes_packed,
    warpingprocrustes_packed_workspace,
    wassersteinprocrustes_packed,
    wassersteinprocrustes_packed_workspace,
    widened,
)
from numkong.types import _ReadableMatrix


# region Shared Testing
def _skipped(reason: String):
    """Announces a skipped test, so a run shows what it left out rather than passing in silence."""
    print("skipped:", reason)


def _split_mix_bits(value: UInt64) -> UInt64:
    """SplitMix64's finalizer, a bijection that spreads every input bit over all 64 output bits."""
    var mixed = (value ^ (value >> 30)) * 0xBF58476D1CE4E5B9
    mixed = (mixed ^ (mixed >> 27)) * 0x94D049BB133111EB
    return mixed ^ (mixed >> 31)


def _stream_key(seed: UInt64, name: String, index: UInt64 = 0) -> UInt64:
    """The `index`-th stream of the family `name` under `seed`, identical in C, C++, Rust and Python."""
    var hashed: UInt64 = 0xCBF29CE484222325
    for byte in name.as_bytes():
        hashed = (hashed ^ UInt64(byte)) * 0x100000001B3
    return _split_mix_bits(_split_mix_bits(seed ^ hashed) + index)


# endregion Shared Testing


comptime CUDA_MISSING = "no CUDA device answers"
comptime PLAIN_KINDS: List[ScalarKind] = [
    ScalarKind.F64,
    ScalarKind.F32,
    ScalarKind.BF16,
    ScalarKind.F16,
    ScalarKind.E5M2,
    ScalarKind.E4M3,
    ScalarKind.E3M2,
    ScalarKind.E2M3,
    ScalarKind.E2M1X2,
    ScalarKind.I8,
    ScalarKind.U8,
    ScalarKind.I4X2,
    ScalarKind.U4X2,
]
comptime BLOCK_SCALED_KINDS: List[ScalarKind] = [
    ScalarKind.NVFP4,
    ScalarKind.MXFP8E5M2,
    ScalarKind.MXFP8E4M3,
    ScalarKind.MXFP6E3M2,
    ScalarKind.MXFP6E2M3,
    ScalarKind.MXFP4,
]


def _whole_numbers(kind: ScalarKind, count: Int, stream: UInt64) -> List[Float32]:
    """Numbers every kind stores exactly: bits, or up to 3 in magnitude."""
    var unsigned = kind == ScalarKind.U8 or kind == ScalarKind.U4X2
    var values = List[Float32](capacity=count)
    for index in range(count):
        var bits = _split_mix_bits(stream + UInt64(index))
        if kind == ScalarKind.U1X8:
            values.append(Float32(bits % 2))
        else:
            values.append(Float32(bits % 4) if unsigned else Float32(Int(bits % 7) - 3))
    return values^


def _encoded[kind: ScalarKind](values: List[Float32], columns: Int, cpu: CPUStream) raises -> List[UInt8]:
    var codes = List[UInt8](length=kind.bytes_for(len(values)), fill=0)
    cast(MatrixView.of(values, columns), MatrixSpan.of[stored=kind](codes, columns), cpu)
    return codes^


def _product(a: List[Float32], b: List[Float32], row: Int, column: Int, depth: Int) -> Float64:
    var sum = Float64(0)
    for index in range(depth):
        sum += Float64(a[row * depth + index]) * Float64(b[column * depth + index])
    return sum


def _unified[
    dtype: DType, //
](values: List[Scalar[dtype]], cuda: CUDAStream) raises -> Vector[dtype, CUDAUnifiedAllocator]:
    """The values where both the host and the device reach them."""
    var vector = Vector[dtype](CUDAUnifiedAllocator(cuda), len(values))
    var span = vector.span()
    for index in range(len(values)):
        span[index] = values[index]
    return vector^


def _check_close[
    dtype: DType, found_origin: ImmOrigin, //
](found: Span[Scalar[dtype], found_origin], expected: List[Scalar[dtype]], tolerance: Float64) raises:
    assert_equal(len(found), len(expected))
    for index in range(len(expected)):
        assert_almost_equal(Float64(found[index]), Float64(expected[index]), atol=tolerance)


def _check_upper[
    origin: ImmOrigin, //
](found: Span[Float64, origin], expected: List[Float64], count: Int, tolerance: Float64) raises:
    for row in range(count):
        for column in range(row, count):
            var cell = row * count + column
            assert_almost_equal(found[cell], expected[cell], atol=tolerance)


def _scratch(bytes: Int) raises -> Vector[DType.uint8, HeapAllocator]:
    return Vector[DType.uint8](HeapAllocator(), bytes)


# region Types and Streams


def test_scalar_kinds_follow_their_element_types() raises:
    """Each Mojo element type maps to the kind that stores it, and sizes round up to whole bytes."""
    assert_true(ScalarKind.of[DType.bfloat16]() == ScalarKind.BF16)
    assert_true(ScalarKind.of[DType.uint8]() == ScalarKind.U8)
    assert_true(ScalarKind.of[DType.bool]() == ScalarKind.UNKNOWN)
    assert_true(ScalarKind.of_complex[DType.float16]() == ScalarKind.F16C)
    assert_equal(ScalarKind.U1X8.bytes_for(9), 2)
    assert_equal(ScalarKind.U4X2.dimensions_in(3), 6)
    assert_equal(ScalarKind.NVFP4.block_dimensions(), 16)
    assert_equal(ScalarKind.UE8M0.block_dimensions(), 0)


def test_streams_follow_their_vendor() raises:
    """A CPU stream always opens and keeps the mask it was given, and a GPU's only where one answers."""
    var library = Library()
    var serial = CPUStream(library, capabilities=Capabilities.SERIAL)
    assert_true(serial.capabilities() == Capabilities.SERIAL)
    serial.configure_thread()
    serial.synchronize()
    var devices = library.device_count[Capabilities.CUDA]()
    var status = Status.SUCCESS
    try:
        _ = CUDAStream(library)
    except error:
        status = error.status
    assert_true(status == (Status.SUCCESS if devices else Status.MISSING_GPU))


def test_allocators_follow_their_vendor() raises:
    """The host reads pinned and unified memory a CUDA stream wrote, and device memory through a copy."""
    var library = Library()
    if not library.device_count[Capabilities.CUDA]():
        return _skipped(CUDA_MISSING)
    var cuda = CUDAStream(library)
    var source: List[Float32] = [1, 2, 3]
    var pinned = Vector[DType.float32](CUDAPinnedAllocator(cuda), 3)
    var unified = Vector[DType.float32](CUDAUnifiedAllocator(cuda), 3)
    copy(pinned.span(), source, cuda)
    copy(unified.span(), pinned.span(), cuda)
    cuda.synchronize()
    var adopted = CUDAStream.adopt(library, 0, 0)
    copy(pinned.span(), unified.span(), adopted)
    adopted.synchronize()
    var from_pinned = pinned.span()
    var from_unified = unified.span()
    for index in range(3):
        assert_equal(from_pinned[index], source[index])
        assert_equal(from_unified[index], source[index])


def test_copies_round_trip_through_device_memory() raises:
    """What a CUDA device receives comes back, though its memory is freed before the copies have run."""
    var library = Library()
    if not library.device_count[Capabilities.CUDA]():
        return _skipped(CUDA_MISSING)
    var cuda = CUDAStream(library)
    comptime count = 1 << 22
    var source = List[Float32](length=count, fill=0)
    for index in range(count):
        source[index] = Float32(index)
    var target = List[Float32](length=count, fill=0)
    for _ in range(4):
        var device = Vector[DType.float32](CUDADeviceAllocator(cuda), count)
        copy(device.device_span(), source, cuda)
        copy(target, device.device_span(), cuda)
    cuda.synchronize()
    assert_equal(target, source)


def test_vectors_resize_and_move() raises:
    """A vector keeps its elements when moved, and empties and grows again."""
    var vector = Vector[DType.int32](HeapAllocator(), 3)
    var numbers = vector.span()
    for index in range(3):
        numbers[index] = Int32(index)
    var moved = vector^
    var kept = moved.span()
    assert_equal(kept[2], 2)
    moved.resize_uninitialized(0)
    assert_equal(len(moved), 0)
    moved.resize_uninitialized(1000)
    var grown = moved.span()
    grown[999] = 7
    assert_equal(grown[999], 7)


def test_views_refuse_partial_rows_and_blocks() raises:
    """Three values make no row of two, and two scales are too many for one block of 32."""
    var values: List[Float32] = [1, 2, 3]
    var status = Status.SUCCESS
    try:
        _ = MatrixView.of(values, 2)
    except error:
        status = error.status
    assert_true(status == Status.UNEXPECTED_DIMENSIONS)

    var codes = List[UInt8](length=32, fill=0)
    var scales = List[UInt8](length=2, fill=0)
    status = Status.SUCCESS
    try:
        _ = BlockScaledMatrixView[ScalarKind.MXFP8E4M3].of(codes, scales, 32)
    except error:
        status = error.status
    assert_true(status == Status.UNEXPECTED_DIMENSIONS)

    assert_equal(MatrixView.of(values, 1).rows_between(1, 3).rows, 2)
    status = Status.SUCCESS
    try:
        _ = MatrixView.of(values, 1).rows_between(2, 4)
    except error:
        status = error.status
    assert_true(status == Status.UNEXPECTED_DIMENSIONS)


def test_casts_refuse_rows_ending_inside_a_byte() raises:
    """Three E2M1 values leave half a byte, which C would read as the next row's first value."""
    var cpu = CPUStream(Library())
    var codes = List[UInt8](length=4, fill=0)
    var values = List[Float32](length=6, fill=0)
    var status = Status.SUCCESS
    try:
        cast(MatrixView.of[stored=ScalarKind.E2M1X2](codes, 3), MatrixSpan.of(values, 3), cpu)
    except error:
        status = error.status
    assert_true(status == Status.UNEXPECTED_DIMENSIONS)


def test_moments_refuse_a_stride_of_zero() raises:
    """A stride of zero never moves past the first value."""
    var cpu = CPUStream(Library())
    var values: List[Float32] = [1, 2, 3]
    var status = Status.SUCCESS
    try:
        _ = moments(values, cpu, stride=0)
    except error:
        status = error.status
    assert_true(status == Status.UNEXPECTED_DIMENSIONS)


# endregion Types and Streams

# region Vectors


def test_distances_match_a_loop_across_kinds() raises:
    """Dot products and distances of every plain kind equal those of the numbers they store."""
    var cpu = CPUStream(Library())
    comptime for index in range(len(PLAIN_KINDS)):
        comptime kind = PLAIN_KINDS[index]
        var a = _whole_numbers(kind, 34, _stream_key(42, "distances", 0))
        var b = _whole_numbers(kind, 34, _stream_key(42, "distances", 1))
        var a_codes = _encoded[kind](a, 34, cpu)
        var b_codes = _encoded[kind](b, 34, cpu)
        var product = _product(a, b, 0, 0, 34)
        var norms = _product(a, a, 0, 0, 34) + _product(b, b, 0, 0, 34)
        assert_equal(Float64(dot[kind=kind](a_codes, b_codes, cpu)), product)
        assert_equal(Float64(sqeuclidean[kind=kind](a_codes, b_codes, cpu)), norms - 2 * product)
        comptime if kind != ScalarKind.E2M1X2:
            var cosine = product / math.sqrt(_product(a, a, 0, 0, 34) * _product(b, b, 0, 0, 34))
            assert_almost_equal(Float64(angular[kind=kind](a_codes, b_codes, cpu)), 1 - cosine, atol=1e-5)
            assert_almost_equal(
                Float64(euclidean[kind=kind](a_codes, b_codes, cpu)), math.sqrt(norms - 2 * product), atol=1e-5
            )


def test_block_scaled_distances_read_codes_and_scales() raises:
    """Block-scaled vectors multiply as the numbers their codes and scales stand for."""
    var cpu = CPUStream(Library())
    comptime for index in range(len(BLOCK_SCALED_KINDS)):
        comptime kind = BLOCK_SCALED_KINDS[index]
        var values = _whole_numbers(kind, 128, _stream_key(42, "scaled", 0))
        var codes = List[UInt8](length=kind.bytes_for(128), fill=0)
        var scales = List[UInt8](length=128 // kind.block_dimensions(), fill=0)
        cast(MatrixView.of(values, 64), BlockScaledMatrixSpan[kind].of(codes, scales, 64), cpu)
        var half = len(codes) // 2
        var a = BlockScaledMatrixView[kind].of(codes[:half], scales[: len(scales) // 2], 64)
        var b = BlockScaledMatrixView[kind].of(codes[half:], scales[len(scales) // 2 :], 64)
        var product = _product(values, values, 0, 1, 64)
        var norm_a = _product(values, values, 0, 0, 64)
        var norm_b = _product(values, values, 1, 1, 64)
        var squared = norm_a + norm_b - 2 * product
        assert_almost_equal(Float64(dot(a, b, cpu)), product, atol=1e-3)
        assert_almost_equal(Float64(sqeuclidean(a, b, cpu)), squared, atol=1e-3)
        assert_almost_equal(Float64(euclidean(a, b, cpu)), math.sqrt(squared), atol=1e-4)
        assert_almost_equal(Float64(angular(a, b, cpu)), 1 - product / math.sqrt(norm_a * norm_b), atol=1e-5)


def test_complex_dot_vdot_and_bilinear_match_their_closed_forms() raises:
    """`vdot` conjugates its first side, while `dot` and `bilinear` conjugate neither."""
    var cpu = CPUStream(Library())
    comptime Complex = ComplexScalar[DType.float32]
    var a: List[Complex] = [Complex(1, 2), Complex(3, -1)]
    var b: List[Complex] = [Complex(2, 0), Complex(1, 1)]
    var product = dot(a, b, cpu)
    assert_equal(Float64(product.re), 6)
    assert_equal(Float64(product.im), 6)
    var conjugated = vdot(a, b, cpu)
    assert_equal(Float64(conjugated.re), 4)
    assert_equal(Float64(conjugated.im), 0)
    var swap: List[Complex] = [Complex(0, 0), Complex(0, 1), Complex(1, 0), Complex(0, 0)]
    var weighed = bilinear(a, b, swap, cpu)
    assert_equal(Float64(weighed.re), 3)
    assert_equal(Float64(weighed.im), -3)


def test_curved_distances_weigh_dimensions() raises:
    """A diagonal metric scales each dimension, and one of another size is refused."""
    var cpu = CPUStream(Library())
    var a: List[Float32] = [3, 1]
    var b: List[Float32] = [0, 5]
    var metric: List[Float32] = [1, 0, 0, 2]
    assert_equal(Float64(bilinear(a, b, metric, cpu)), 10)
    assert_almost_equal(Float64(mahalanobis(a, b, metric, cpu)), math.sqrt(Float64(41)))
    var status = Status.SUCCESS
    try:
        _ = mahalanobis(a, b, metric[:3], cpu)
    except error:
        status = error.status
    assert_true(status == Status.UNEXPECTED_DIMENSIONS)


def test_sets_count_bits_bytes_and_hashes() raises:
    """`U1X8` compares bits, `U8` whole bytes, and `U32` hashes at equal positions."""
    var cpu = CPUStream(Library())
    var a: List[UInt8] = [0b1010_1010, 0xFF]
    var b: List[UInt8] = [0b1010_0000, 0x0F]
    assert_equal(UInt32(dot[kind=ScalarKind.U1X8](a, b, cpu)), 6)
    assert_equal(hamming[kind=ScalarKind.U1X8](a, b, cpu), 6)
    assert_equal(hamming(a, b, cpu), 2)
    assert_equal(jaccard[kind=ScalarKind.U1X8](a, b, cpu), 0.5)
    var signature: List[UInt32] = [1, 2, 3, 4]
    var other: List[UInt32] = [1, 2, 3, 9]
    assert_equal(jaccard(signature, other, cpu), 0.25)


def test_divergences_match_their_closed_forms() raises:
    """Kullback-Leibler is asymmetric, and Jensen-Shannon is the root of its symmetric mean."""
    var cpu = CPUStream(Library())
    var p: List[Float64] = [0.5, 0.5]
    var q: List[Float64] = [0.25, 0.75]
    var forward = 0.5 * math.log(Float64(2)) + 0.5 * math.log(Float64(2) / 3)
    assert_almost_equal(Float64(kullbackleibler(p, q, cpu)), forward, atol=1e-6)
    var to_mean = 0.5 * math.log(0.5 / 0.375) + 0.5 * math.log(0.5 / 0.625)
    var from_mean = 0.25 * math.log(0.25 / 0.375) + 0.75 * math.log(0.75 / 0.625)
    assert_almost_equal(Float64(jensenshannon(p, q, cpu)), math.sqrt((to_mean + from_mean) / 2), atol=1e-6)


def test_sparse_intersection_counts_and_writes_shared_indices() raises:
    """Lists without a common length meet at 3 and 7, and a room too short is refused."""
    var cpu = CPUStream(Library())
    var a: List[UInt32] = [1, 3, 5, 7]
    var b: List[UInt32] = [3, 4, 7, 9, 11]
    var shared = List[UInt32](length=4, fill=0)
    assert_equal(sparse_intersect(a, b, cpu), 2)
    assert_equal(sparse_intersect(a, b, shared, cpu), 2)
    assert_equal(shared[0], 3)
    assert_equal(shared[1], 7)
    assert_equal(sparse_intersect(a, List[UInt32](), cpu), 0)
    var a_weights: List[Float32] = [1, 2, 3, 4]
    var b_weights: List[Float32] = [10, 20, 30, 40, 50]
    assert_equal(sparse_dot(a, b, a_weights, b_weights, cpu), 140)
    var status = Status.SUCCESS
    try:
        _ = sparse_intersect(a, b, shared[:3], cpu)
    except error:
        status = error.status
    assert_true(status == Status.UNEXPECTED_DIMENSIONS)

    var short: List[UInt16] = [1, 7]
    var long: List[UInt16] = [7, 8]
    var weights: List[BFloat16] = [2, 3]
    assert_equal(sparse_dot(short, long, weights, weights, cpu), 6)


# endregion Vectors

# region Elements


def test_reductions_hold_along_axes_and_strided_views() raises:
    """A stride of 2 reads every other element, and positions count only those read."""
    var cpu = CPUStream(Library())
    var values: List[Int32] = [5, 100, -3, 200, 9, 300, 4]
    var sums = moments(values, cpu, 2)
    assert_equal(Int64(sums.sum), 15)
    assert_equal(UInt64(sums.sumsq), 131)
    var extrema = minmax(values, cpu, 2)
    assert_equal(Int32(extrema.min_value), -3)
    assert_equal(extrema.min_index.value(), 1)
    assert_equal(Int32(extrema.max_value), 9)
    assert_equal(extrema.max_index.value(), 2)


def test_packed_reductions_read_every_dimension() raises:
    """Bits are counted, nibbles keep their sign, and block-scaled vectors add up as their values."""
    var cpu = CPUStream(Library())
    var bytes: List[UInt8] = [0x1F, 0x72]
    assert_equal(UInt64(moments[kind=ScalarKind.U1X8](bytes, cpu).sum), 9)
    var nibbles = minmax[kind=ScalarKind.I4X2](bytes, cpu)
    assert_equal(Int8(nibbles.min_value), -1)
    assert_equal(nibbles.min_index.value(), 0)
    assert_equal(Int8(nibbles.max_value), 7)
    assert_equal(nibbles.max_index.value(), 3)

    var values = _whole_numbers(ScalarKind.NVFP4, 32, _stream_key(42, "moments"))
    var codes = List[UInt8](length=16, fill=0)
    var scales = List[UInt8](length=2, fill=0)
    cast(MatrixView.of(values, 32), BlockScaledMatrixSpan[ScalarKind.NVFP4].of(codes, scales, 32), cpu)
    var sums = moments(BlockScaledMatrixView[ScalarKind.NVFP4].of(codes, scales, 32), cpu)
    var sum = Float32(0)
    for value in values:
        sum += value
    assert_almost_equal(sums.sum, sum, atol=1e-4)
    assert_almost_equal(Float64(sums.sumsq), _product(values, values, 0, 0, 32), atol=1e-3)


def test_minmax_of_all_nan_inputs_is_none() raises:
    """NaNs never compare, so a vector of them has no extrema, like an empty one."""
    var cpu = CPUStream(Library())
    var missing = math.nan[DType.float32]()
    var values: List[Float32] = [missing, missing]
    assert_false(minmax(values, cpu).min_index)
    assert_false(minmax(List[Float32](), cpu).max_index)
    values.append(2)
    assert_equal(minmax(values, cpu).max_index.value(), 2)


def test_reductions_write_into_the_given_memory() raises:
    """Results land in the caller's spans as the returned ones do, and a span without room is refused."""
    var cpu = CPUStream(Library())
    var values: List[UInt8] = [5, 100, 3, 200, 9, 250]
    var sum: List[UInt64] = [77]
    var sumsq: List[UInt64] = [77]
    moments(values, sum, sumsq, cpu, stride=2)
    assert_equal(sum[0], 17)
    assert_equal(sumsq[0], 115)
    var least: List[UInt8] = [77]
    var greatest: List[UInt8] = [77]
    var least_index: List[Int] = [77]
    var greatest_index: List[Int] = [77]
    minmax(values, least, least_index, greatest, greatest_index, cpu)
    assert_equal(least[0], 3)
    assert_equal(least_index[0], 2)
    assert_equal(greatest[0], 250)
    assert_equal(greatest_index[0], 5)
    minmax(values[:0], least, least_index, greatest, greatest_index, cpu)
    assert_equal(least_index[0], NO_POSITION)
    var status = Status.SUCCESS
    try:
        moments(values, sum[:0], sumsq, cpu)
    except error:
        status = error.status
    assert_true(status == Status.UNEXPECTED_DIMENSIONS)


def test_weighted_sums_match_a_loop() raises:
    """Factors cross as `Float64` for `Int64`, as `Float32` for the rest, and integers saturate."""
    var cpu = CPUStream(Library())
    var wide: List[Int64] = [Int64(1) << 53, -7]
    var wide_output = List[Int64](length=2, fill=0)
    scale(wide, 2, 0, wide_output, cpu)
    assert_equal(wide_output, [Int64(1) << 54, -14])
    var bytes: List[UInt8] = [250, 5]
    var byte_output = List[UInt8](length=2, fill=0)
    add(bytes, bytes, byte_output, cpu)
    assert_equal(byte_output, [255, 10])
    var a: List[Float16] = [1, 2]
    var b: List[Float16] = [3, 4]
    var output = List[Float16](length=2, fill=0)
    blend(a, b, 2, 0.5, output, cpu)
    assert_equal(output, [3.5, 6])
    fma(a, b, a, 2, -1, output, cpu)
    assert_equal(output, [5, 14])


def test_complex_factors_rotate_and_shift() raises:
    """Both parts of a complex factor cross, in every weighted sum."""
    var cpu = CPUStream(Library())
    comptime Complex = ComplexScalar[DType.float32]
    comptime Factor = ComplexScalar[DType.float64]
    var a: List[Complex] = [Complex(1, 2)]
    var b: List[Complex] = [Complex(3, -1)]
    var output: List[Complex] = [Complex(0, 0)]
    scale(a, Factor(0, 1), Factor(10, 20), output, cpu)
    assert_equal(output[0].re, 8)
    assert_equal(output[0].im, 21)
    blend(a, b, Factor(0, 1), Factor(2, 0), output, cpu)
    assert_equal(output[0].re, 4)
    assert_equal(output[0].im, -1)
    fma(a, b, a, Factor(0, 1), Factor(1, 0), output, cpu)
    assert_equal(output[0].re, -4)
    assert_equal(output[0].im, 7)
    var alpha: List[Complex] = [Complex(0, 1)]
    var beta: List[Complex] = [Complex(1, 0)]
    fma(a, b, a, alpha, beta, output, cpu)
    assert_equal(output[0].re, -4)
    assert_equal(output[0].im, 7)
    scale_inplace(output, Factor(0, 1), Factor(0, 0), cpu)
    assert_equal(output[0].re, -7)
    assert_equal(output[0].im, -4)


def test_inplace_scale_matches_out_of_place() raises:
    """A factor read from memory, or a sum written over its input, gives the results of the plain verbs."""
    var cpu = CPUStream(Library())
    var a: List[Int32] = [1, -2, 100]
    var b: List[Int32] = [3, 4, 5]
    var alpha: List[Float64] = [2]
    var beta: List[Float64] = [-1]
    var by_value = List[Int32](length=3, fill=0)
    var by_reference = List[Int32](length=3, fill=0)

    scale(a, 2, -1, by_value, cpu)
    scale(a, alpha, beta, by_reference, cpu)
    var data = a.copy()
    scale_inplace(data, 2, -1, cpu)
    assert_equal(by_value, [1, -5, 199])
    assert_equal(by_reference, by_value)
    assert_equal(data, by_value)

    blend(a, b, 2, -1, by_value, cpu)
    blend(a, b, alpha, beta, by_reference, cpu)
    data = a.copy()
    blend_inplace(data, b, 2, -1, cpu)
    assert_equal(by_value, [-1, -8, 195])
    assert_equal(by_reference, by_value)
    assert_equal(data, by_value)

    fma(a, b, a, 2, -1, by_value, cpu)
    fma(a, b, a, alpha, beta, by_reference, cpu)
    data = a.copy()
    fma_inplace(data, b, 2, -1, cpu)
    assert_equal(by_value, [5, -14, 900])
    assert_equal(by_reference, by_value)
    assert_equal(data, by_value)

    add_inplace(data, b, cpu)
    assert_equal(data, [8, -10, 905])


def test_swiglu_and_silu_match_their_reference() raises:
    """SiLU gates the values, alone without them, and its gradients follow the chain rule."""
    var cpu = CPUStream(Library())
    var gate: List[Float32] = [1, -2]
    var up: List[Float32] = [3, 5]
    var output = List[Float32](length=2, fill=0)
    var gate_view = MatrixView.of(gate, 2)
    var up_view = MatrixView.of(up, 2)
    swiglu(gate_view, up_view, MatrixSpan.of(output, 2), 1, 1, cpu)
    var sigmoid = 1 / (1 + math.exp(-gate[1]))
    assert_almost_equal(output[1], -2 * sigmoid * 5, atol=1e-5)
    var absent = List[Float32]()
    swiglu(gate_view, MatrixView.of(absent, 2), MatrixSpan.of(output, 2), 1, 1, cpu)
    assert_almost_equal(output[1], -2 * sigmoid, atol=1e-5)

    var ones: List[Float32] = [1, 1]
    var gate_gradient = List[Float32](length=2, fill=0)
    var up_gradient = List[Float32](length=2, fill=0)
    swiglu_gradients(
        gate_view,
        up_view,
        MatrixView.of(ones, 2),
        MatrixSpan.of(gate_gradient, 2),
        MatrixSpan.of(up_gradient, 2),
        1,
        1,
        cpu,
    )
    assert_almost_equal(up_gradient[1], -2 * sigmoid, atol=1e-5)
    assert_almost_equal(gate_gradient[1], 5 * sigmoid * (1 - 2 * (1 - sigmoid)), atol=1e-5)

    var no_gradient = List[Float32]()
    swiglu_gradients(
        gate_view,
        MatrixView.of(absent, 2),
        MatrixView.of(ones, 2),
        MatrixSpan.of(gate_gradient, 2),
        MatrixSpan.of(no_gradient, 2),
        1,
        1,
        cpu,
    )
    assert_almost_equal(gate_gradient[1], sigmoid * (1 - 2 * (1 - sigmoid)), atol=1e-5)


def test_rmsnorm_normalizes_each_group() raises:
    """Groups of a row are divided apart, and the gains get a gradient of their own."""
    var cpu = CPUStream(Library())
    var input: List[Float32] = [3, 4, 6, 8]
    var gamma: List[Float32] = [1, 2]
    var output = List[Float32](length=4, fill=0)
    var view = MatrixView.of(input, 4)
    rmsnorm(view, gamma, MatrixSpan.of(output, 4), 2, 1e-6, cpu)
    var root = math.sqrt(Float32(12.5))
    assert_almost_equal(output[0], 3 / root, atol=1e-5)
    assert_almost_equal(output[3], 2 * 8 / (2 * root), atol=1e-5)

    var ones: List[Float32] = [1, 1, 1, 1]
    var input_gradient = List[Float32](length=4, fill=0)
    var gamma_gradient = List[Float32](length=2, fill=0)
    rmsnorm_gradients(
        view,
        gamma,
        MatrixView.of(ones, 4),
        MatrixSpan.of(input_gradient, 4),
        gamma_gradient,
        2,
        1e-6,
        cpu,
    )
    assert_almost_equal(gamma_gradient[0], 6 / root, atol=1e-5)
    assert_almost_equal(input_gradient[0], (1 - 3 / root * (3 + 8) / root / 2) / root, atol=1e-5)


def test_rmscast_reads_what_products_add_up_in() raises:
    """`F32` comes from `F64` rows, `I8` from `I32` ones, and `NVFP4` from `F32`."""
    var cpu = CPUStream(Library())
    var none = List[Float32]()
    var doubles: List[Float64] = [3, 4, 0, 0]
    var floats = List[Float32](length=4, fill=0)
    rmscast(MatrixView.of(doubles, 4), none, MatrixSpan.of(floats, 4), 1, 1e-6, cpu)
    assert_almost_equal(floats[0], 1.2, atol=1e-6)
    assert_almost_equal(floats[1], 1.6, atol=1e-6)

    var integers: List[Int32] = [3, 4, 0, 0]
    var gains: List[Float32] = [10, 10, 10, 10]
    var bytes = List[Int8](length=4, fill=0)
    rmscast(MatrixView.of(integers, 4), gains, MatrixSpan.of(bytes, 4), 1, 1e-6, cpu)
    assert_equal(bytes, [12, 16, 0, 0])

    var row = List[Float32](length=32, fill=5)
    gains = List[Float32](length=32, fill=1.5)
    var quantized = BlockScaledMatrix[ScalarKind.NVFP4](HeapAllocator(), 1, 32)
    rmscast(MatrixView.of(row, 32), gains, quantized.span(), 1, 1e-6, cpu)
    cast(quantized.view(), MatrixSpan.of(row, 32), cpu)
    assert_equal(row[31], 1.5)


def test_crossentropy_matches_its_softmax() raises:
    """The gradient is the softmax less its target, and any output may be left out."""
    var cpu = CPUStream(Library())
    var logits: List[Float32] = [0, math.log(Float32(3))]
    var targets: List[UInt32] = [1]
    var losses: List[Float32] = [0]
    var skipped = List[Float32]()
    var gradient = List[Float32](length=2, fill=0)
    crossentropy(
        MatrixView.of(logits, 2),
        targets,
        losses,
        skipped,
        MatrixSpan.of(gradient, 2),
        2,
        cpu,
    )
    assert_almost_equal(losses[0], math.log(Float32(4) / 3), atol=1e-5)
    assert_almost_equal(gradient[0], 0.5, atol=1e-5)
    assert_almost_equal(gradient[1], -0.5, atol=1e-5)


def test_trigonometry_matches_the_standard_library() raises:
    """Every element is answered in its own place."""
    var cpu = CPUStream(Library())
    var angles: List[Float64] = [-1, 0.5, 2]
    var output = List[Float64](length=3, fill=0)
    sin(angles, output, cpu)
    assert_almost_equal(output[0], math.sin(angles[0]), atol=1e-12)
    cos(angles, output, cpu)
    assert_almost_equal(output[1], math.cos(angles[1]), atol=1e-12)
    atan(angles, output, cpu)
    assert_almost_equal(output[2], math.atan(angles[2]), atol=1e-12)
    atan_inplace(angles, cpu)
    assert_equal(angles, output)


def test_scalars_agree_with_their_kernels() raises:
    """Bits of `Float16` cross whole, and nibbles saturate apart."""
    var cpu = CPUStream(Library())
    assert_equal(sqrt(Float16(4), cpu), 2)
    assert_equal(rsqrt(Float16(4), cpu), 0.5)
    assert_equal(fma(Float16(2), Float16(3), Float16(0.5), cpu), 6.5)
    assert_true(order(Float16(-1), Float16(0.5), cpu) < 0)
    assert_equal(order(BFloat16(2), BFloat16(2), cpu), 0)
    assert_equal(saturating_add(Int8(100), Int8(100), cpu), 127)
    assert_equal(saturating_mul(UInt64.max, UInt64(2), cpu), UInt64.max)
    assert_equal(saturating_add[kind=ScalarKind.U4X2](UInt8(0x9F), UInt8(0x91), cpu), 0xFF)


# endregion Elements

# region Casts


def test_casts_round_trip_through_every_narrow_float() raises:
    """Small numbers survive every kind, and one float crosses as a whole matrix does."""
    var cpu = CPUStream(Library())
    comptime for index in range(len(PLAIN_KINDS)):
        comptime kind = PLAIN_KINDS[index]
        var values = _whole_numbers(kind, 34, _stream_key(42, "casts"))
        var codes = _encoded[kind](values, 34, cpu)
        var back = List[Float32](length=34, fill=9)
        cast[from_kind=kind](codes, back, cpu)
        assert_equal(back, values)
    var code = UInt8(0)
    from_f32[kind=ScalarKind.E3M2](2.5, code, cpu)
    assert_equal(to_f32[kind=ScalarKind.E3M2](code, cpu), 2.5)


def test_block_scaled_bytes_match_the_c_kernel() raises:
    """One block encodes to the codes and the scale a whole matrix does, and decodes back."""
    var cpu = CPUStream(Library())
    var values = _whole_numbers(ScalarKind.MXFP8E4M3, 32, _stream_key(42, "blocks"))
    var codes = List[UInt8](length=32, fill=0)
    var scales = List[UInt8](length=1, fill=0)
    cast(MatrixView.of(values, 32), BlockScaledMatrixSpan[ScalarKind.MXFP8E4M3].of(codes, scales, 32), cpu)
    var owned = BlockScaledMatrix[ScalarKind.MXFP8E4M3](HeapAllocator(), 1, 32)
    cast(MatrixView.of(values, 32), owned.span(), cpu)
    var back = Matrix[ScalarKind.F32](HeapAllocator(), 1, 32)
    cast(owned.view(), back.span(), cpu)
    var source = Array[Float32, 32](fill=0)
    for index in range(32):
        source[index] = values[index]
    var block = encode_from[ScalarKind.MXFP8E4M3](source, cpu)
    assert_equal(block.scale, scales[0])
    var decoded = Array[Float32, 32](fill=9)
    decode_to(block, decoded, cpu)
    for index in range(32):
        assert_equal(block.elements[index], codes[index])
        assert_equal(back.elements[DType.float32]()[index], values[index])
        assert_equal(decoded[index], values[index])


def test_transcode_equals_decode_then_encode() raises:
    """`MXFP8E4M3` becomes `NVFP4` without a stop in floats, deriving the scale of the tensor."""
    var cpu = CPUStream(Library())
    var values = _whole_numbers(ScalarKind.NVFP4, 64, _stream_key(42, "transcoding"))
    var codes = List[UInt8](length=64, fill=0)
    var scales = List[UInt8](length=2, fill=0)
    cast(MatrixView.of(values, 64), BlockScaledMatrixSpan[ScalarKind.MXFP8E4M3].of(codes, scales, 64), cpu)
    var halves = List[UInt8](length=32, fill=0)
    var half_scales = List[UInt8](length=4, fill=0)
    var tensor_scale: List[Float32] = [77]
    cast(
        BlockScaledMatrixView[ScalarKind.MXFP8E4M3].of(codes, scales, 64),
        BlockScaledMatrixSpan[ScalarKind.NVFP4].of(halves, half_scales, 64).with_tensor_scale(tensor_scale),
        cpu,
    )
    assert_true(0 < tensor_scale[0] < 77)
    var back = List[Float32](length=64, fill=9)
    cast(
        BlockScaledMatrixView[ScalarKind.NVFP4].of(halves, half_scales, 64).with_tensor_scale(tensor_scale),
        MatrixSpan.of(back, 64),
        cpu,
    )
    for index in range(64):
        assert_almost_equal(back[index], values[index], atol=1e-4)


# endregion Casts

# region Matrices


def _check_products[
    Rows: _ReadableMatrix, Columns: _ReadableMatrix, //
](a: Rows, b: Columns, a_values: List[Float32], b_values: List[Float32], cpu: CPUStream,) raises:
    comptime kind = Rows.stored
    var rows = a._shape().rows
    var columns = b._shape().rows
    var depth = a._shape().columns
    var packed = DotsPackedMatrix[kind](HeapAllocator())
    dots_pack(b, packed, cpu)
    var shape = dots_packed_shape(packed, cpu)
    assert_equal(shape.columns, columns)
    assert_equal(shape.depth, depth)
    var products = List[Scalar[dot_result(kind)]](length=rows * columns, fill=0)
    var workspace = _scratch(dots_packed_workspace[kind](rows, columns, depth, cpu).device.fastest_bytes)
    dots_packed(a, packed, MatrixSpan.of(products, columns), workspace.span(), cpu)
    var angles = List[Scalar[widened(kind)]](length=rows * columns, fill=0)
    workspace = _scratch(angulars_packed_workspace[kind](rows, columns, depth, cpu).device.fastest_bytes)
    angulars_packed(a, packed, MatrixSpan.of(angles, columns), workspace.span(), cpu)
    var distances = List[Scalar[widened(kind)]](length=rows * columns, fill=0)
    workspace = _scratch(euclideans_packed_workspace[kind](rows, columns, depth, cpu).device.fastest_bytes)
    euclideans_packed(a, packed, MatrixSpan.of(distances, columns), workspace.span(), cpu)
    for row in range(rows):
        for column in range(columns):
            var product = _product(a_values, b_values, row, column, depth)
            var norm_a = _product(a_values, a_values, row, row, depth)
            var norm_b = _product(b_values, b_values, column, column, depth)
            var cell = row * columns + column
            assert_almost_equal(Float64(products[cell]), product, atol=1e-3)
            assert_almost_equal(Float64(angles[cell]), 1 - product / math.sqrt(norm_a * norm_b), atol=1e-5)
            assert_almost_equal(Float64(distances[cell]), math.sqrt(norm_a + norm_b - 2 * product), atol=1e-4)


def test_packed_products_match_a_loop_across_kinds() raises:
    """Products and distances with one pack equal those of the numbers behind it, for every kind."""
    var cpu = CPUStream(Library())
    cpu.configure_thread()
    comptime for index in range(len(PLAIN_KINDS)):
        comptime kind = PLAIN_KINDS[index]
        var a = _whole_numbers(kind, 3 * 34, _stream_key(42, "packed", 0))
        var b = _whole_numbers(kind, 5 * 34, _stream_key(42, "packed", 1))
        var a_codes = _encoded[kind](a, 34, cpu)
        var b_codes = _encoded[kind](b, 34, cpu)
        _check_products(MatrixView.of[stored=kind](a_codes, 34), MatrixView.of[stored=kind](b_codes, 34), a, b, cpu)
    comptime for index in range(len(BLOCK_SCALED_KINDS)):
        comptime kind = BLOCK_SCALED_KINDS[index]
        var values = _whole_numbers(kind, 5 * 64, _stream_key(42, "packed", 2))
        var quantized = BlockScaledMatrix[kind](HeapAllocator(), 5, 64)
        cast(MatrixView.of(values, 64), quantized.span(), cpu)
        var view = quantized.view()
        _check_products(view, view, values, values, cpu)
        var rest = List[Float32](values[2 * 64 :])
        _check_products(view.rows_between(2, 5), view, rest, values, cpu)


def _check_symmetric[Vectors: _ReadableMatrix, //](vectors: Vectors, values: List[Float32], cpu: CPUStream) raises:
    """Two calls split the rows and share scratch, the first leaving the second's rows alone."""
    comptime kind = Vectors.stored
    comptime Product = Scalar[dot_result(kind)]
    comptime Distance = Scalar[widened(kind)]
    var count = vectors._shape().rows
    var depth = vectors._shape().columns
    var products = List[Product](length=count * count, fill=77)
    var angles = List[Distance](length=count * count, fill=77)
    var distances = List[Distance](length=count * count, fill=77)
    var dots_bytes = dots_symmetric_workspace[kind](count, depth, cpu).device.fastest_bytes
    var angulars_bytes = angulars_symmetric_workspace[kind](count, depth, cpu).device.fastest_bytes
    var euclideans_bytes = euclideans_symmetric_workspace[kind](count, depth, cpu).device.fastest_bytes
    var workspace = _scratch(max(dots_bytes, angulars_bytes, euclideans_bytes))
    var starts: List[Int] = [0, 2, count]
    for part in range(2):
        var begin = starts[part]
        var end = starts[part + 1]
        assert_equal(Float64(products[begin * count + begin]), 77)
        dots_symmetric(vectors, MatrixSpan.of(products, count), workspace.span(), cpu, rows_begin=begin, rows_end=end)
        angulars_symmetric(vectors, MatrixSpan.of(angles, count), workspace.span(), cpu, rows_begin=begin, rows_end=end)
        euclideans_symmetric(
            vectors, MatrixSpan.of(distances, count), workspace.span(), cpu, rows_begin=begin, rows_end=end
        )
    for row in range(count):
        for column in range(row, count):
            var product = _product(values, values, row, column, depth)
            var norm_a = _product(values, values, row, row, depth)
            var norm_b = _product(values, values, column, column, depth)
            var cell = row * count + column
            assert_almost_equal(Float64(products[cell]), product, atol=1e-3)
            assert_almost_equal(Float64(angles[cell]), 1 - product / math.sqrt(norm_a * norm_b), atol=1e-5)
            assert_almost_equal(Float64(distances[cell]), math.sqrt(norm_a + norm_b - 2 * product), atol=1e-4)


def test_symmetric_products_split_by_rows_across_kinds() raises:
    """Ranges of rows fill the diagonal and what is right of it, for every kind."""
    var cpu = CPUStream(Library())
    cpu.configure_thread()
    comptime for index in range(len(PLAIN_KINDS)):
        comptime kind = PLAIN_KINDS[index]
        var values = _whole_numbers(kind, 5 * 34, _stream_key(42, "symmetric", 0))
        var codes = _encoded[kind](values, 34, cpu)
        _check_symmetric(MatrixView.of[stored=kind](codes, 34), values, cpu)
    comptime for index in range(len(BLOCK_SCALED_KINDS)):
        comptime kind = BLOCK_SCALED_KINDS[index]
        var values = _whole_numbers(kind, 5 * 64, _stream_key(42, "symmetric", 1))
        var codes = List[UInt8](length=kind.bytes_for(5 * 64), fill=0)
        var scales = List[UInt8](length=5 * 64 // kind.block_dimensions(), fill=0)
        cast(MatrixView.of(values, 64), BlockScaledMatrixSpan[kind].of(codes, scales, 64), cpu)
        _check_symmetric(BlockScaledMatrixView[kind].of(codes, scales, 64), values, cpu)


def test_binary_matrices_match_a_loop() raises:
    """Bits multiply, differ and overlap alike in packed and symmetric verbs."""
    comptime kind = ScalarKind.U1X8
    var cpu = CPUStream(Library())
    var values = _whole_numbers(kind, 3 * 40, _stream_key(42, "bits"))
    var codes = _encoded[kind](values, 40, cpu)
    var rows = MatrixView.of[stored=kind](codes, 40)
    var packed = DotsPackedMatrix[kind](HeapAllocator())
    dots_pack(rows, packed, cpu)
    var products = List[UInt32](length=9, fill=0)
    var differing = List[UInt32](length=9, fill=0)
    var upper = List[UInt32](length=9, fill=0)
    var distances = List[Float32](length=9, fill=0)
    var upper_distances = List[Float32](length=9, fill=0)
    var workspace = _scratch(dots_packed_workspace[kind](3, 3, 40, cpu).device.fastest_bytes)
    dots_packed(rows, packed, MatrixSpan.of(products, 3), workspace.span(), cpu)
    workspace = _scratch(hammings_packed_workspace[kind](3, 3, 40, cpu).device.fastest_bytes)
    hammings_packed(rows, packed, MatrixSpan.of(differing, 3), workspace.span(), cpu)
    workspace = _scratch(jaccards_packed_workspace[kind](3, 3, 40, cpu).device.fastest_bytes)
    jaccards_packed(rows, packed, MatrixSpan.of(distances, 3), workspace.span(), cpu)
    workspace = _scratch(hammings_symmetric_workspace[kind](3, 40, cpu).device.fastest_bytes)
    hammings_symmetric(rows, MatrixSpan.of(upper, 3), workspace.span(), cpu)
    workspace = _scratch(jaccards_symmetric_workspace[kind](3, 40, cpu).device.fastest_bytes)
    jaccards_symmetric(rows, MatrixSpan.of(upper_distances, 3), workspace.span(), cpu)
    for row in range(3):
        for column in range(3):
            var shared = _product(values, values, row, column, 40)
            var either = _product(values, values, row, row, 40) + _product(values, values, column, column, 40) - shared
            var cell = row * 3 + column
            assert_equal(Float64(products[cell]), shared)
            assert_equal(Float64(differing[cell]), either - shared)
            assert_almost_equal(Float64(distances[cell]), 1 - shared / either, atol=1e-6)
            if column >= row:
                assert_equal(upper[cell], differing[cell])
                assert_almost_equal(upper_distances[cell], distances[cell], atol=1e-6)


def test_packs_join_from_ranges_and_columns() raises:
    """A pack made in two ranges, or from the transposed matrix, holds the bytes of a whole one."""
    var cpu = CPUStream(Library())
    var rows: List[Float32] = [1, 2, 3, 4, 5, 6]
    var columns: List[Float32] = [1, 3, 5, 2, 4, 6]
    var view = MatrixView.of(rows, 2)
    var whole = DotsPackedMatrix[ScalarKind.F32](HeapAllocator())
    dots_pack(view, whole, cpu)
    var joined = DotsPackedMatrix[ScalarKind.F32](HeapAllocator())
    joined.resize_uninitialized(dots_pack_size[ScalarKind.F32](3, 2, cpu))
    dots_pack(view, joined, 0, 1, cpu)
    dots_pack(view, joined, 1, 3, cpu)
    var turned = DotsPackedMatrix[ScalarKind.F32](HeapAllocator())
    dots_pack_transposed(MatrixView.of(columns, 3), turned, cpu)
    var ones: List[Float32] = [1, 1]
    var workspace = _scratch(dots_packed_workspace[ScalarKind.F32](1, 3, 2, cpu).device.fastest_bytes)
    var products = List[Float64](length=3, fill=0)
    dots_packed(MatrixView.of(ones, 2), whole, MatrixSpan.of(products, 3), workspace.span(), cpu)
    assert_equal(products, [3, 7, 11])
    dots_packed(MatrixView.of(ones, 2), joined, MatrixSpan.of(products, 3), workspace.span(), cpu)
    assert_equal(products, [3, 7, 11])
    dots_packed(MatrixView.of(ones, 2), turned, MatrixSpan.of(products, 3), workspace.span(), cpu)
    assert_equal(products, [3, 7, 11])
    for begin in [0, 2]:
        var status = Status.SUCCESS
        try:
            dots_pack(view, joined, begin, begin - 1, cpu)
        except error:
            status = error.status
        assert_true(status == Status.UNEXPECTED_DIMENSIONS)


def test_packs_refuse_streams_of_other_capabilities() raises:
    """A narrowed stream reads another layout, so it can use no pack in heap memory, and leaves none half made."""
    var library = Library()
    var cpu = CPUStream(library)
    var serial = CPUStream(library, capabilities=Capabilities.SERIAL)
    if cpu.capabilities() == serial.capabilities():
        return _skipped("the CPU has nothing beyond the serial kernels")
    var rows: List[Float32] = [1, 2, 3, 4]
    var view = MatrixView.of(rows, 2)
    var packed = DotsPackedMatrix[ScalarKind.F32](HeapAllocator())
    dots_pack(view, packed, cpu)
    var products = List[Float64](length=4, fill=0)
    var workspace = _scratch(dots_packed_workspace[ScalarKind.F32](2, 2, 2, serial).device.fastest_bytes)
    var status = Status.SUCCESS
    try:
        dots_packed(view, packed, MatrixSpan.of(products, 2), workspace.span(), serial)
    except error:
        status = error.status
    assert_true(status == Status.MISSING_KERNEL)
    status = Status.SUCCESS
    try:
        dots_pack(view, packed, serial)
    except error:
        status = error.status
    assert_true(status == Status.MISSING_KERNEL)
    assert_equal(len(packed.bytes()), 0)


def test_dots_packed_gradients_match_the_reference() raises:
    """The gradient of the packed side adds up the rows, weighed by an `F32` gradient."""
    var cpu = CPUStream(Library())
    var a: List[BFloat16] = [1, 2, 3, 4]
    var products_gradient: List[Float32] = [1, 1]
    var b_gradient = List[Float32](length=2, fill=0)
    var bytes = dots_packed_gradients_workspace[ScalarKind.BF16](2, 1, 2, cpu).device.fastest_bytes
    var workspace = _scratch(bytes)
    dots_packed_gradients(
        MatrixView.of(products_gradient, 1),
        MatrixView.of(a, 2),
        MatrixSpan.of(b_gradient, 2),
        workspace.span(),
        cpu,
    )
    assert_equal(b_gradient, [4, 6])


def test_matrices_refuse_results_of_another_shape() raises:
    """Results with fewer rows than the left side, and an empty pack, are refused."""
    var cpu = CPUStream(Library())
    var values: List[Float32] = [1, 2, 3, 4]
    var results = List[Float64](length=2, fill=0)
    var view = MatrixView.of(values, 2)
    var workspace = _scratch(0)
    var packed = DotsPackedMatrix[ScalarKind.F32](HeapAllocator())
    var status = Status.SUCCESS
    try:
        _ = dots_packed_shape(packed, cpu)
    except error:
        status = error.status
    assert_true(status == Status.UNEXPECTED_DIMENSIONS)
    dots_pack(view, packed, cpu)
    status = Status.SUCCESS
    try:
        dots_packed(view, packed, MatrixSpan.of(results, 2), workspace.span(), cpu)
    except error:
        status = error.status
    assert_true(status == Status.UNEXPECTED_DIMENSIONS)


def test_maxsim_adds_up_the_nearest_documents() raises:
    """A document holding every query scores zero, and an orthogonal one scores one per query."""
    var cpu = CPUStream(Library())
    var queries: List[Float32] = [1, 0, 0, 0, 1, 0]
    var orthogonal: List[Float32] = [0, 0, 1]
    var query = MaxSimPackedMatrix[ScalarKind.F32](HeapAllocator())
    var document = MaxSimPackedMatrix[ScalarKind.F32](HeapAllocator())
    maxsim_pack(MatrixView.of(queries, 3), query, cpu)
    maxsim_pack(MatrixView.of(orthogonal, 3), document, cpu)
    assert_equal(maxsim_packed_shape(query, cpu).vectors, 2)
    assert_almost_equal(Float64(maxsim(query, query, cpu)), 0, atol=1e-6)
    assert_almost_equal(Float64(maxsim(query, document, cpu)), 2, atol=1e-6)


# endregion Matrices


# region Shapes and Chains


def test_shapes_rigid_copies_vanish() raises:
    """A cloud and its turned copy are at distance zero under every measure, and another cloud is not."""
    var cpu = CPUStream(Library())
    var points: List[Float32] = [0, 0, 0, 3, 0, 0, 0, 2, 0, 0, 0, 1, 1, 4, 2]
    for index in range(5):
        points.extend([10 - points[index * 3 + 1], points[index * 3], points[index * 3 + 2] + 5])
    points.extend([0, 0, 0, 5, 1, 0, 0, 2, 1, 3, 0, 1, 1, 7, 2])
    var offsets: List[UInt32] = [0, 5, 10, 15]
    var packed = ShapesPackedMatrix[ScalarKind.F32](HeapAllocator())
    shapes_pack(points, offsets, packed, cpu)
    var shape = shapes_packed_shape(packed, cpu)
    assert_equal(shape.clouds, 3)
    assert_equal(shape.largest_points, 5)
    var chamfers_bytes = chamfers_packed_workspace[ScalarKind.F32](5, 5, cpu).device.fastest_bytes
    var transport_bytes = wassersteinprocrustes_packed_workspace[ScalarKind.F32](5, 5, cpu).device.fastest_bytes
    var gromov_bytes = gromovwassersteins_packed_workspace[ScalarKind.F32](5, 5, cpu).device.fastest_bytes
    var warping_bytes = warpingprocrustes_packed_workspace[ScalarKind.F32](5, 5, cpu).device.fastest_bytes
    var workspace = _scratch(max(chamfers_bytes, transport_bytes, gromov_bytes, warping_bytes))
    var rotations = List[Float32]()
    var results = List[List[Float64]]()
    for _ in range(6):
        results.append(List[Float64](length=9, fill=77))
    rmsds_packed(packed, packed, MatrixSpan.of(results[0], 3), cpu)
    hausdorffs_packed(packed, packed, MatrixSpan.of(results[1], 3), rotations, Float64.max, cpu)
    chamfers_packed(packed, packed, MatrixSpan.of(results[2], 3), rotations, Float64.max, workspace.span(), cpu)
    wassersteinprocrustes_packed(packed, packed, MatrixSpan.of(results[3], 3), rotations, workspace.span(), cpu)
    gromovwassersteins_packed(packed, packed, MatrixSpan.of(results[4], 3), rotations, workspace.span(), cpu)
    warpingprocrustes_packed(packed, packed, MatrixSpan.of(results[5], 3), rotations, workspace.span(), cpu)
    for measure in results:
        assert_almost_equal(measure[1], 0, atol=1e-5)
        assert_almost_equal(measure[2], measure[6], atol=1e-5)
        assert_true(0.1 < measure[2] < 77)

    var ranged = List[Float64](length=9, fill=77)
    rmsds_packed(packed, packed, MatrixSpan.of(ranged, 3), cpu, rows_begin=1, rows_end=2)
    assert_equal(ranged[2], 77)
    assert_equal(ranged[5], results[0][5])
    assert_equal(ranged[6], 77)


def test_shapes_unpack_round_trips() raises:
    """Points come back from a normalized pack, and a cloud the pack does not hold is refused."""
    var cpu = CPUStream(Library())
    var points: List[Float32] = [0, 0, 0, 3, 0, 0, 0, 2, 0, 0, 0, 1]
    var offsets: List[UInt32] = [0, 4]
    var packed = ShapesPackedMatrix[ScalarKind.F32](HeapAllocator())
    shapes_pack_normalized(points, offsets, packed, cpu)
    assert_equal(shapes_packed_poses(packed, 0, cpu).points, 4)
    var restored = List[Float32](length=12, fill=77)
    shapes_unpack(packed, 0, restored, cpu)
    for index in range(12):
        assert_almost_equal(restored[index], points[index], atol=1e-5)
    var status = Status.SUCCESS
    try:
        shapes_unpack(packed, 1, restored, cpu)
    except error:
        status = error.status
    assert_true(status == Status.UNEXPECTED_DIMENSIONS)


def test_alignment_skips_a_bad_row() raises:
    """Opening one gap costs less than the bad row, and only good pairs are listed."""
    var cpu = CPUStream(Library())
    var scores: List[Float32] = [5, -9, -9, -9, -9, 5]
    var path_rows = List[UInt32](length=5, fill=77)
    var path_columns = List[UInt32](length=5, fill=77)
    var count = 0
    var score = Float64(0)
    var workspace = _scratch(alignment_workspace[ScalarKind.F32](3, 2, cpu).device.fastest_bytes)
    var bands = List[UInt32]()
    alignment(
        MatrixView.of(scores, 2), bands, bands, 2, 1, path_rows, path_columns, count, score, workspace.span(), cpu
    )
    assert_equal(score, 8)
    assert_equal(count, 2)
    assert_equal(path_rows[1], 2)
    assert_equal(path_columns[1], 1)


def test_warping_walks_the_cheap_diagonal() raises:
    """The free diagonal is taken, unless a band closes it."""
    var cpu = CPUStream(Library())
    var costs: List[Float32] = [0, 9, 9, 4, 0, 9, 4, 4, 0]
    var path_rows = List[UInt32](length=6, fill=77)
    var path_columns = List[UInt32](length=6, fill=77)
    var count = 0
    var cost = Float64(77)
    var workspace = _scratch(warping_workspace[ScalarKind.F32](3, 3, cpu).device.fastest_bytes)
    var view = MatrixView.of(costs, 3)
    var bands = List[UInt32]()
    warping(view, bands, bands, path_rows, path_columns, count, cost, workspace.span(), cpu)
    assert_equal(cost, 0)
    assert_equal(count, 3)
    var begins: List[UInt32] = [0, 0, 0]
    var ends: List[UInt32] = [3, 1, 3]
    warping(
        view,
        begins,
        ends,
        path_rows,
        path_columns,
        count,
        cost,
        workspace.span(),
        cpu,
    )
    assert_equal(cost, 8)


def test_superposition_recovers_a_quarter_turn() raises:
    """The rotation and the translation that moved the points come back, with nothing left over."""
    var cpu = CPUStream(Library())
    var a: List[Float64] = [0, 0, 0, 2, 0, 0, 0, 3, 0, 1, 1, 4]
    var b = List[Float64]()
    for index in range(4):
        b.extend([5 - a[index * 3 + 1], a[index * 3] - 2, a[index * 3 + 2] + 1])
    var pairs: List[UInt32] = [0, 1, 2, 3]
    var rotation = Array[Float64, 9](fill=0)
    var translation = Array[Float64, 3](fill=0)
    var rmsd = Float64(77)
    superposition(a, b, pairs, pairs, rotation, translation, rmsd, cpu)
    assert_almost_equal(rmsd, 0, atol=1e-7)
    assert_almost_equal(rotation[1], -1, atol=1e-9)
    assert_almost_equal(rotation[3], 1, atol=1e-9)
    assert_almost_equal(translation[0], 5, atol=1e-9)


# endregion Shapes and Chains

# region Geography


def test_sqeuclideans3d_stay_exact_past_two_to_the_53() raises:
    """Integer coordinates add up in `UInt64`, keeping the last unit `Float64` drops."""
    var cpu = CPUStream(Library())
    var a: List[Int32] = [1_000_000_000, 0, 0]
    var b: List[Int32] = [-1_000_000_000, 1, 0, 1_000_000_000, 0, 3]
    var squares = List[UInt64](length=2, fill=0)
    sqeuclideans3d(a, b, MatrixSpan.of(squares, 2), cpu)
    assert_equal(squares, [4_000_000_000_000_000_001, 9])


def test_geospatial_haversines_match_unit_vectors() raises:
    """A quarter of the equator is a quarter of the great circle."""
    var cpu = CPUStream(Library())
    var latitudes: List[Float64] = [0]
    var longitudes: List[Float64] = [0]
    var east: List[Float64] = [math.pi / 2]
    var a = HaversinesPackedMatrix(HeapAllocator())
    var b = HaversinesPackedMatrix(HeapAllocator())
    haversines_pack(latitudes, longitudes, a, cpu)
    haversines_pack(latitudes, east, b, cpu)
    var meters = List[Float64](length=1, fill=0)
    haversines_packed(a, b, MatrixSpan.of(meters, 1), cpu)
    assert_almost_equal(meters[0], math.pi / 2 * 6371008.8, atol=1e-3)


def test_vincentys_matches_the_flinders_peak_to_buninyong_survey() raises:
    """The ellipsoid gives the length of a surveyed line."""
    var cpu = CPUStream(Library())
    var meters = List[Float64](length=1, fill=0)
    var flinders_latitude: List[Float64] = [-37.951033416666664 * math.pi / 180]
    var flinders_longitude: List[Float64] = [144.42486788888888 * math.pi / 180]
    var buninyong_latitude: List[Float64] = [-37.65282113888889 * math.pi / 180]
    var buninyong_longitude: List[Float64] = [143.92649552777777 * math.pi / 180]
    var flinders = VincentysPackedMatrix(HeapAllocator())
    var buninyong = VincentysPackedMatrix(HeapAllocator())
    vincentys_pack(flinders_latitude, flinders_longitude, flinders, cpu)
    vincentys_pack(buninyong_latitude, buninyong_longitude, buninyong, cpu)
    vincentys_packed(flinders, buninyong, MatrixSpan.of(meters, 1), cpu)
    assert_almost_equal(meters[0], 54972.271, atol=1e-2)


def test_terrain_blocks_the_low_sight() raises:
    """Heights are bilinear between cells, and a ridge of 20 hides a target seen from 40."""
    var cpu = CPUStream(Library())
    var heights: List[Float32] = [0, 20, 0, 0, 20, 0, 0, 20, 0]
    var view = MatrixView.of(heights, 3)
    var terrain = TerrainPackedMatrix(HeapAllocator())
    terrain_pack(view, 30, 30, terrain, cpu)
    var ground = List[Float32](length=1, fill=0)
    var point: List[Float32] = [0.5, 1]
    terrain_heights_packed(view, terrain, point, ground, cpu)
    assert_almost_equal(ground[0], 10, atol=1e-5)
    var viewpoints: List[Float32] = [0, 1, 10, 0, 1, 40]
    var targets: List[Float32] = [2, 1, 10]
    var clearances = List[Float32](length=2, fill=0)
    var views = List[Float32]()
    clearances_packed(view, terrain, viewpoints, views, targets, 0, MatrixSpan.of(clearances, 1), cpu)
    assert_almost_equal(clearances[0], -10, atol=1e-2)
    assert_almost_equal(clearances[1], 5, atol=1e-2)


# endregion Geography

# region Attention


def test_bands_select_visible_keys() raises:
    """A zero query weighs every key alike: all of them, those in a band, and one appended later."""
    var cpu = CPUStream(Library())
    cpu.configure_thread()
    var keys: List[BFloat16] = [1, 2, 3, 4, 5, 6, 7, 8]
    var values: List[BFloat16] = [1, 1, 1, 1, 3, 3, 3, 3]
    var slots: List[UInt32] = [0, 3]
    var lengths: List[UInt32] = [2]
    var packed = AttentionPackedMatrix[ScalarKind.BF16](HeapAllocator())
    var spare = List[BFloat16](length=4, fill=0)
    keys.extend(spare.copy())
    values.extend(spare.copy())
    attention_pack(MatrixView.of(keys, 4), MatrixView.of(values, 4), 1, 4, slots, lengths, packed, cpu)
    assert_equal(attention_packed_shape(packed, cpu).key_lengths[0], 2)

    var query = List[BFloat16](length=4, fill=0)
    var query_offsets: List[UInt32] = [0, 1]
    var output = List[Float32](length=4, fill=77)
    var log_sum_exp = List[Float32](length=1, fill=77)
    var bytes = attention_packed_workspace[ScalarKind.BF16](1, 1, 4, 1, EVERY_KEY, EVERY_KEY, cpu).device.fastest_bytes
    var workspace = _scratch(bytes)
    var queries = MatrixView.of(query, 4)
    attention_packed(
        queries,
        packed,
        query_offsets,
        MatrixSpan.of(output, 4),
        log_sum_exp,
        1,
        1,
        4,
        1,
        EVERY_KEY,
        EVERY_KEY,
        workspace.span(),
        cpu,
    )
    assert_almost_equal(output[3], 2, atol=4e-3)
    assert_almost_equal(log_sum_exp[0], math.log(Float32(2)), atol=1e-3)

    var gradient_bytes = attention_packed_gradients_workspace[ScalarKind.BF16](
        1, 1, 4, 1, EVERY_KEY, EVERY_KEY, cpu
    ).device.fastest_bytes
    var gradient_workspace = _scratch(gradient_bytes)
    var output_gradient: List[Float32] = [1, 0, 0, 0]
    var query_gradient = List[Float32](length=4, fill=0)
    var key_gradient = List[Float32](length=12, fill=0)
    var value_gradient = List[Float32](length=12, fill=0)
    attention_packed_gradients(
        queries,
        packed,
        query_offsets,
        MatrixView.of(output, 4),
        MatrixView.of(output_gradient, 4),
        log_sum_exp,
        MatrixSpan.of(query_gradient, 4),
        MatrixSpan.of(key_gradient, 4),
        MatrixSpan.of(value_gradient, 4),
        1,
        1,
        4,
        1,
        EVERY_KEY,
        EVERY_KEY,
        gradient_workspace.span(),
        cpu,
    )
    assert_almost_equal(value_gradient[0], 0.5, atol=4e-3)
    assert_almost_equal(value_gradient[4], 0.5, atol=4e-3)
    assert_almost_equal(query_gradient[0], 2, atol=2e-2)

    var skipped = List[Float32]()
    attention_packed(
        queries, packed, query_offsets, MatrixSpan.of(output, 4), skipped, 1, 1, 4, 1, 0, 0, workspace.span(), cpu
    )
    assert_almost_equal(output[3], 3, atol=4e-3)

    var counts: List[UInt32] = [1]
    var fives = List[BFloat16](length=4, fill=5)
    attention_append(MatrixView.of(fives, 4), MatrixView.of(fives, 4), 1, 4, counts, packed, cpu)
    attention_packed(
        queries,
        packed,
        query_offsets,
        MatrixSpan.of(output, 4),
        skipped,
        1,
        1,
        4,
        1,
        EVERY_KEY,
        EVERY_KEY,
        workspace.span(),
        cpu,
    )
    assert_almost_equal(output[3], 3, atol=6e-3)


def test_rope_rotates_split_halves_as_the_reference_does() raises:
    """A quarter turn moves the second half of a head, negated, onto its first."""
    var cpu = CPUStream(Library())
    var input: List[Float32] = [3, 4]
    var cosines: List[Float32] = [0, 0]
    var sines: List[Float32] = [1, 1]
    var output = List[Float32](length=2, fill=0)
    attention_rope(MatrixView.of(input, 2), cosines, sines, MatrixSpan.of(output, 2), 1, 2, cpu)
    assert_equal(output, [-4, 3])


# endregion Attention


# region Streams


def test_each_verbs_on_a_stream_match() raises:
    """Factors in unified memory give what the CPU gets from the same ones."""
    var library = Library()
    if not library.device_count[Capabilities.CUDA]():
        return _skipped(CUDA_MISSING)
    var cpu = CPUStream(library)
    var cuda = CUDAStream(library)
    var values = _whole_numbers(ScalarKind.F32, 36, _stream_key(42, "each"))
    var alpha: List[Float32] = [1.5]
    var beta: List[Float32] = [-0.25]
    var expected = List[Float32](length=36, fill=0)
    var a = _unified(values, cuda)
    var on_alpha = _unified(alpha, cuda)
    var on_beta = _unified(beta, cuda)
    var found = _unified(expected, cuda)
    scale(values, alpha, beta, expected, cpu)
    scale(a.span(), on_alpha.span(), on_beta.span(), found.span(), cuda)
    cuda.synchronize()
    _check_close(found.span(), expected, 1e-6)
    fma(values, values, values, alpha, beta, expected, cpu)
    fma(a.span(), a.span(), a.span(), on_alpha.span(), on_beta.span(), found.span(), cuda)
    cuda.synchronize()
    _check_close(found.span(), expected, 1e-5)


def _check_reductions[
    dtype: DType, //, kind: ScalarKind
](values: List[Scalar[dtype]], cpu: CPUStream, cuda: CUDAStream) raises:
    var a = _unified(values, cuda)
    var sum = _unified(List[Scalar[sum_result(kind)]](length=1, fill=77), cuda)
    var sumsq = _unified(List[Scalar[squares_result(kind)]](length=1, fill=77), cuda)
    var unset = List[Scalar[minmax_result(kind, dtype)]](length=1, fill=77)
    var least = _unified(unset, cuda)
    var greatest = _unified(unset, cuda)
    var least_index = Vector[DType.int](CUDAUnifiedAllocator(cuda), 1)
    var greatest_index = Vector[DType.int](CUDAUnifiedAllocator(cuda), 1)
    moments[kind=kind](a.span(), sum.span(), sumsq.span(), cuda)
    minmax[kind=kind](a.span(), least.span(), least_index.span(), greatest.span(), greatest_index.span(), cuda)
    cuda.synchronize()
    var sums = moments[kind=kind](values, cpu)
    var expected = minmax[kind=kind](values, cpu)
    _check_close(sum.span(), [sums.sum], 1e-3)
    _check_close(sumsq.span(), [sums.sumsq], 1e-3)
    _check_close(least.span(), [expected.min_value], 0)
    _check_close(greatest.span(), [expected.max_value], 0)
    _check_close(least_index.span(), [expected.min_index.value()], 0)
    _check_close(greatest_index.span(), [expected.max_index.value()], 0)


def test_reductions_on_a_stream_match() raises:
    """Sums and extrema a device writes into unified memory equal the CPU's."""
    var library = Library()
    if not library.device_count[Capabilities.CUDA]():
        return _skipped(CUDA_MISSING)
    var cpu = CPUStream(library)
    var cuda = CUDAStream(library)
    var values = _whole_numbers(ScalarKind.F32, 1000, _stream_key(42, "reductions"))
    _check_reductions[ScalarKind.F32](values, cpu, cuda)
    var bytes = List[UInt8](capacity=1000)
    for index in range(1000):
        bytes.append(UInt8(_split_mix_bits(UInt64(index)) & 0xFF))
    _check_reductions[ScalarKind.U8](bytes, cpu, cuda)
    _check_reductions[ScalarKind.U1X8](bytes, cpu, cuda)


def test_dots_verbs_on_a_stream_match() raises:
    """Products and distances of a pack in device memory, and of rows with each other, equal the CPU's."""
    var library = Library()
    if not library.device_count[Capabilities.CUDA]():
        return _skipped(CUDA_MISSING)
    comptime kind = ScalarKind.F32
    var cpu = CPUStream(library)
    cpu.configure_thread()
    var cuda = CUDAStream(library)
    var values = _whole_numbers(kind, 33 * 64, _stream_key(42, "stream"))
    var rows = _unified(values, cuda)
    var host = MatrixView.of(values, 64)
    var device = MatrixView.of(rows.span(), 64)
    var host_packed = DotsPackedMatrix[kind](HeapAllocator())
    var packed = DotsPackedMatrix[kind](CUDADeviceAllocator(cuda))
    dots_pack(host, host_packed, cpu)
    dots_pack(device, packed, cuda)
    var shape = dots_packed_shape(packed, cuda)
    assert_equal(shape.columns, 33)

    var zeros = List[Float64](length=33 * 33, fill=0)
    var expected = zeros.copy()
    var found = _unified(zeros, cuda)
    var expected_view = MatrixSpan.of(expected, 33)
    var found_view = MatrixSpan.of(found.span(), 33)
    var bytes = max(
        dots_packed_workspace[kind](33, 33, 64, cpu).device.fastest_bytes,
        angulars_packed_workspace[kind](33, 33, 64, cpu).device.fastest_bytes,
        dots_symmetric_workspace[kind](33, 64, cpu).device.fastest_bytes,
        euclideans_symmetric_workspace[kind](33, 64, cpu).device.fastest_bytes,
    )
    var workspace = _scratch(bytes)
    bytes = max(
        dots_packed_workspace[kind](33, 33, 64, cuda).device.fastest_bytes,
        angulars_packed_workspace[kind](33, 33, 64, cuda).device.fastest_bytes,
        dots_symmetric_workspace[kind](33, 64, cuda).device.fastest_bytes,
        euclideans_symmetric_workspace[kind](33, 64, cuda).device.fastest_bytes,
    )
    var device_workspace = Vector[DType.uint8](CUDADeviceAllocator(cuda), bytes)

    dots_packed(host, host_packed, expected_view, workspace.span(), cpu)
    dots_packed(device, packed, found_view, device_workspace.device_span(), cuda)
    cuda.synchronize()
    _check_close(found.span(), expected, 1e-3)
    angulars_packed(host, host_packed, expected_view, workspace.span(), cpu)
    angulars_packed(device, packed, found_view, device_workspace.device_span(), cuda)
    cuda.synchronize()
    _check_close(found.span(), expected, 1e-5)

    dots_symmetric(host, expected_view, workspace.span(), cpu)
    dots_symmetric(device, found_view, device_workspace.device_span(), cuda)
    cuda.synchronize()
    _check_upper(found.span(), expected, 33, 1e-3)
    euclideans_symmetric(host, expected_view, workspace.span(), cpu)
    euclideans_symmetric(device, found_view, device_workspace.device_span(), cuda)
    cuda.synchronize()
    _check_upper(found.span(), expected, 33, 1e-4)


def test_shapes_verbs_on_a_stream_match() raises:
    """A pack whose poses land in pinned memory measures as the heap's does."""
    var library = Library()
    if not library.device_count[Capabilities.CUDA]():
        return _skipped(CUDA_MISSING)
    comptime kind = ScalarKind.F32
    var cpu = CPUStream(library)
    var cuda = CUDAStream(library)
    var points: List[Float32] = [0, 0, 0, 3, 0, 0, 0, 2, 0, 0, 0, 1, 0, 0, 0, 5, 1, 0, 0, 2, 1, 3, 0, 1]
    var offsets: List[UInt32] = [0, 4, 8]
    var on_points = _unified(points, cuda)
    var on_offsets = _unified(offsets, cuda)
    var host_packed = ShapesPackedMatrix[kind](HeapAllocator())
    var packed = ShapesPackedMatrix[kind, _, _](CUDADeviceAllocator(cuda), CUDAPinnedAllocator(cuda))
    shapes_pack(points, offsets, host_packed, cpu)
    shapes_pack(on_points.span(), on_offsets.span(), packed, cuda)
    cuda.synchronize()
    assert_equal(shapes_packed_poses(packed, 1, cuda).points, 4)

    var expected = List[Float64](length=4, fill=0)
    var found = _unified(expected, cuda)
    rmsds_packed(host_packed, host_packed, MatrixSpan.of(expected, 2), cpu)
    rmsds_packed(packed, packed, MatrixSpan.of(found.span(), 2), cuda)
    cuda.synchronize()
    _check_close(found.span(), expected, 1e-5)
    var workspace = _scratch(chamfers_packed_workspace[kind](4, 4, cpu).device.fastest_bytes)
    var bytes = chamfers_packed_workspace[kind](4, 4, cuda).device.fastest_bytes
    var device_workspace = Vector[DType.uint8](CUDADeviceAllocator(cuda), bytes)
    var rotations = List[Float32]()
    chamfers_packed(host_packed, host_packed, MatrixSpan.of(expected, 2), rotations, Float64.max, workspace.span(), cpu)
    chamfers_packed(
        packed, packed, MatrixSpan.of(found.span(), 2), rotations, Float64.max, device_workspace.device_span(), cuda
    )
    cuda.synchronize()
    _check_close(found.span(), expected, 1e-5)


def test_attention_on_a_stream_matches() raises:
    """A cache in device memory answers as the one on the heap."""
    var library = Library()
    if not library.device_count[Capabilities.CUDA]():
        return _skipped(CUDA_MISSING)
    comptime kind = ScalarKind.BF16
    var cpu = CPUStream(library)
    cpu.configure_thread()
    var cuda = CUDAStream(library)
    var tokens = List[BFloat16](length=12 * 128, fill=0)
    cast(_whole_numbers(kind, 12 * 128, _stream_key(42, "attention")), tokens, cpu)
    var offsets: List[UInt32] = [0, 5, 12]
    var on_tokens = _unified(tokens, cuda)
    var on_offsets = _unified(offsets, cuda)
    var rows = MatrixView.of(tokens, 128)
    var on_rows = MatrixView.of(on_tokens.span(), 128)
    var host_packed = AttentionPackedMatrix[kind](HeapAllocator())
    var packed = AttentionPackedMatrix[kind](CUDADeviceAllocator(cuda))
    var lengths = List[UInt32]()
    attention_pack(rows, rows, 2, 64, offsets, lengths, host_packed, cpu)
    attention_pack(on_rows, on_rows, 2, 64, on_offsets.span(), lengths, packed, cuda)
    var skipped = List[Float32]()
    var expected = List[Float32](length=12 * 128, fill=0)
    var found = _unified(expected, cuda)
    var bytes = attention_packed_workspace[kind](2, 2, 64, 12, EVERY_KEY, 0, cpu).device.fastest_bytes
    var workspace = _scratch(bytes)
    bytes = attention_packed_workspace[kind](2, 2, 64, 12, EVERY_KEY, 0, cuda).device.fastest_bytes
    var device_workspace = Vector[DType.uint8](CUDADeviceAllocator(cuda), bytes)
    attention_packed(
        rows,
        host_packed,
        offsets,
        MatrixSpan.of(expected, 128),
        skipped,
        2,
        2,
        64,
        0.125,
        EVERY_KEY,
        0,
        workspace.span(),
        cpu,
    )
    attention_packed(
        on_rows,
        packed,
        on_offsets.span(),
        MatrixSpan.of(found.span(), 128),
        skipped,
        2,
        2,
        64,
        0.125,
        EVERY_KEY,
        0,
        device_workspace.device_span(),
        cuda,
    )
    cuda.synchronize()
    _check_close(found.span(), expected, 2e-2)


def test_maxsim_on_a_stream_is_refused() raises:
    """No GPU has MaxSim kernels, and the CPU ones never stand in for them."""
    var library = Library()
    if not library.device_count[Capabilities.CUDA]():
        return _skipped(CUDA_MISSING)
    var cuda = CUDAStream(library)
    var status = Status.SUCCESS
    try:
        _ = maxsim_pack_size[ScalarKind.F32](2, 2, cuda)
    except error:
        status = error.status
    assert_true(status == Status.MISSING_KERNEL)


# endregion Streams


def main() raises:
    var suite = TestSuite()
    suite.test[test_scalar_kinds_follow_their_element_types]()
    suite.test[test_streams_follow_their_vendor]()
    suite.test[test_allocators_follow_their_vendor]()
    suite.test[test_copies_round_trip_through_device_memory]()
    suite.test[test_vectors_resize_and_move]()
    suite.test[test_views_refuse_partial_rows_and_blocks]()
    suite.test[test_casts_refuse_rows_ending_inside_a_byte]()
    suite.test[test_moments_refuse_a_stride_of_zero]()
    suite.test[test_distances_match_a_loop_across_kinds]()
    suite.test[test_block_scaled_distances_read_codes_and_scales]()
    suite.test[test_complex_dot_vdot_and_bilinear_match_their_closed_forms]()
    suite.test[test_curved_distances_weigh_dimensions]()
    suite.test[test_sets_count_bits_bytes_and_hashes]()
    suite.test[test_divergences_match_their_closed_forms]()
    suite.test[test_sparse_intersection_counts_and_writes_shared_indices]()
    suite.test[test_reductions_hold_along_axes_and_strided_views]()
    suite.test[test_packed_reductions_read_every_dimension]()
    suite.test[test_minmax_of_all_nan_inputs_is_none]()
    suite.test[test_reductions_write_into_the_given_memory]()
    suite.test[test_weighted_sums_match_a_loop]()
    suite.test[test_complex_factors_rotate_and_shift]()
    suite.test[test_inplace_scale_matches_out_of_place]()
    suite.test[test_swiglu_and_silu_match_their_reference]()
    suite.test[test_rmsnorm_normalizes_each_group]()
    suite.test[test_rmscast_reads_what_products_add_up_in]()
    suite.test[test_crossentropy_matches_its_softmax]()
    suite.test[test_trigonometry_matches_the_standard_library]()
    suite.test[test_scalars_agree_with_their_kernels]()
    suite.test[test_casts_round_trip_through_every_narrow_float]()
    suite.test[test_block_scaled_bytes_match_the_c_kernel]()
    suite.test[test_transcode_equals_decode_then_encode]()
    suite.test[test_packed_products_match_a_loop_across_kinds]()
    suite.test[test_symmetric_products_split_by_rows_across_kinds]()
    suite.test[test_binary_matrices_match_a_loop]()
    suite.test[test_packs_join_from_ranges_and_columns]()
    suite.test[test_packs_refuse_streams_of_other_capabilities]()
    suite.test[test_dots_packed_gradients_match_the_reference]()
    suite.test[test_matrices_refuse_results_of_another_shape]()
    suite.test[test_maxsim_adds_up_the_nearest_documents]()
    suite.test[test_shapes_rigid_copies_vanish]()
    suite.test[test_shapes_unpack_round_trips]()
    suite.test[test_alignment_skips_a_bad_row]()
    suite.test[test_warping_walks_the_cheap_diagonal]()
    suite.test[test_superposition_recovers_a_quarter_turn]()
    suite.test[test_sqeuclideans3d_stay_exact_past_two_to_the_53]()
    suite.test[test_geospatial_haversines_match_unit_vectors]()
    suite.test[test_vincentys_matches_the_flinders_peak_to_buninyong_survey]()
    suite.test[test_terrain_blocks_the_low_sight]()
    suite.test[test_bands_select_visible_keys]()
    suite.test[test_rope_rotates_split_halves_as_the_reference_does]()
    suite.test[test_each_verbs_on_a_stream_match]()
    suite.test[test_reductions_on_a_stream_match]()
    suite.test[test_dots_verbs_on_a_stream_match]()
    suite.test[test_shapes_verbs_on_a_stream_match]()
    suite.test[test_attention_on_a_stream_matches]()
    suite.test[test_maxsim_on_a_stream_is_refused]()
    suite^.run()
