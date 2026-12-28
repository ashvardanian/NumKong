"""Sums, sums of squares and extrema of one vector.

File: mojo/numkong/reduce.mojo
Author: Ash Vardanian
Date: December 28, 2026
"""

from std.ffi import c_int
from std.sys.info import size_of

from numkong.devices import CPUStream, Stream
from numkong.library import KernelName
from numkong.types import (
    Capabilities,
    Error,
    Input,
    BlockScaledMatrixView,
    Output,
    ScalarKind,
    Size,
    StreamHandle,
    widened,
    _check,
    _input,
    _is_signed_integer,
    _is_unsigned_integer,
    _output,
    _output_slot,
    _require,
    _slot,
    _stores,
)

comptime ReduceMomentsKernel = def(Input, Size, Size, Output, Output, Capabilities, StreamHandle) thin abi("C") -> c_int
"""The elements, their dimensions, the bytes between them, their sum, and the sum of their squares."""

comptime ReduceMinMaxKernel = def(
    Input,
    Size,
    Size,
    Output,
    Pointer[Size, MutAnyOrigin],
    Output,
    Pointer[Size, MutAnyOrigin],
    Capabilities,
    StreamHandle,
) thin abi("C") -> c_int
"""The elements, their dimensions, the bytes between them, then the least and the greatest with their positions."""

comptime REDUCE_MOMENTS_KERNELS: List[KernelName] = [
    KernelName(ScalarKind.F64, "nk_reduce_moments_f64_best"),
    KernelName(ScalarKind.F32, "nk_reduce_moments_f32_best"),
    KernelName(ScalarKind.BF16, "nk_reduce_moments_bf16_best"),
    KernelName(ScalarKind.F16, "nk_reduce_moments_f16_best"),
    KernelName(ScalarKind.E5M2, "nk_reduce_moments_e5m2_best"),
    KernelName(ScalarKind.E4M3, "nk_reduce_moments_e4m3_best"),
    KernelName(ScalarKind.E3M2, "nk_reduce_moments_e3m2_best"),
    KernelName(ScalarKind.E2M3, "nk_reduce_moments_e2m3_best"),
    KernelName(ScalarKind.E2M1X2, "nk_reduce_moments_e2m1_best"),
    KernelName(ScalarKind.NVFP4, "nk_reduce_moments_nvfp4_best"),
    KernelName(ScalarKind.I64, "nk_reduce_moments_i64_best"),
    KernelName(ScalarKind.U64, "nk_reduce_moments_u64_best"),
    KernelName(ScalarKind.I32, "nk_reduce_moments_i32_best"),
    KernelName(ScalarKind.U32, "nk_reduce_moments_u32_best"),
    KernelName(ScalarKind.I16, "nk_reduce_moments_i16_best"),
    KernelName(ScalarKind.U16, "nk_reduce_moments_u16_best"),
    KernelName(ScalarKind.I8, "nk_reduce_moments_i8_best"),
    KernelName(ScalarKind.U8, "nk_reduce_moments_u8_best"),
    KernelName(ScalarKind.I4X2, "nk_reduce_moments_i4_best"),
    KernelName(ScalarKind.U4X2, "nk_reduce_moments_u4_best"),
    KernelName(ScalarKind.U1X8, "nk_reduce_moments_u1_best"),
]
"""`nk_reduce_moments_*_best`."""

comptime REDUCE_MINMAX_KERNELS: List[KernelName] = [
    KernelName(ScalarKind.F64, "nk_reduce_minmax_f64_best"),
    KernelName(ScalarKind.F32, "nk_reduce_minmax_f32_best"),
    KernelName(ScalarKind.BF16, "nk_reduce_minmax_bf16_best"),
    KernelName(ScalarKind.F16, "nk_reduce_minmax_f16_best"),
    KernelName(ScalarKind.E5M2, "nk_reduce_minmax_e5m2_best"),
    KernelName(ScalarKind.E4M3, "nk_reduce_minmax_e4m3_best"),
    KernelName(ScalarKind.E3M2, "nk_reduce_minmax_e3m2_best"),
    KernelName(ScalarKind.E2M3, "nk_reduce_minmax_e2m3_best"),
    KernelName(ScalarKind.I64, "nk_reduce_minmax_i64_best"),
    KernelName(ScalarKind.U64, "nk_reduce_minmax_u64_best"),
    KernelName(ScalarKind.I32, "nk_reduce_minmax_i32_best"),
    KernelName(ScalarKind.U32, "nk_reduce_minmax_u32_best"),
    KernelName(ScalarKind.I16, "nk_reduce_minmax_i16_best"),
    KernelName(ScalarKind.U16, "nk_reduce_minmax_u16_best"),
    KernelName(ScalarKind.I8, "nk_reduce_minmax_i8_best"),
    KernelName(ScalarKind.U8, "nk_reduce_minmax_u8_best"),
    KernelName(ScalarKind.I4X2, "nk_reduce_minmax_i4_best"),
    KernelName(ScalarKind.U4X2, "nk_reduce_minmax_u4_best"),
    KernelName(ScalarKind.U1X8, "nk_reduce_minmax_u1_best"),
]
"""`nk_reduce_minmax_*_best`."""


def sum_result(kind: ScalarKind) -> DType:
    """What elements of `kind` add up in: 64 bits for integers.

    Args:
        kind: The kind of the elements.

    Returns:
        The type of the sum.
    """
    if _is_signed_integer(kind):
        return DType.int64
    if _is_unsigned_integer(kind):
        return DType.uint64
    return widened(kind)


def squares_result(kind: ScalarKind) -> DType:
    """What squares of `kind` add up in.

    Args:
        kind: The kind of the elements.

    Returns:
        The type of the sum.
    """
    return DType.uint64 if _is_signed_integer(kind) else sum_result(kind)


@fieldwise_init
struct MomentsResult[sum_dtype: DType, squares_dtype: DType](ImplicitlyCopyable):
    """The first two moments of a vector, not yet divided by its length.

    Parameters:
        sum_dtype: The type of the sum.
        squares_dtype: The type of the sum of squares.
    """

    var sum: Scalar[Self.sum_dtype]
    """The sum of the elements."""
    var sumsq: Scalar[Self.squares_dtype]
    """The sum of their squares."""


@fieldwise_init
struct MinMaxResult[dtype: DType](ImplicitlyCopyable):
    """The least and the greatest element of a vector.

    Parameters:
        dtype: The type the elements are stored in.
    """

    var min_value: Scalar[Self.dtype]
    """The least element."""
    var min_index: Optional[Int]
    """Its first position, or `None` when no element compares, as in an empty vector or one of NaNs."""
    var max_value: Scalar[Self.dtype]
    """The greatest element."""
    var max_index: Optional[Int]
    """Its first position, or `None` when no element compares."""


def moments[
    dtype: DType, origin: ImmOrigin, //, kind: ScalarKind = ScalarKind.of[dtype]()
](values: Span[Scalar[dtype], origin], stream: CPUStream, stride: Int = 1) raises Error -> MomentsResult[
    sum_result(kind), squares_result(kind)
]:
    """Adds up the elements and their squares. Calls `nk_reduce_moments_*_best`.

    Parameters:
        dtype: The type the elements are stored in, inferred.
        origin: Where they live, inferred.
        kind: The kind they stand for, like `U1X8` to count set bits.

    Args:
        values: The elements.
        stream: The CPU to compute on, as the answer is a local value.
        stride: Reads every `stride`-th element from the first, as down a column of a matrix.

    Returns:
        Both sums.
    """
    comptime assert _stores[dtype, kind](), "elements of this type do not store the kind"
    var sum = Scalar[sum_result(kind)](0)
    var sumsq = Scalar[squares_result(kind)](0)
    _require(stride > 0, "nk_reduce_moments")
    var elements = (len(values) + stride - 1) // stride
    _check(
        stream.library()
        .symbols()
        .reduce_moments.kernel[kind]()(
            _input(values),
            kind.dimensions_in(elements * size_of[Scalar[dtype]]()),
            stride * size_of[Scalar[dtype]](),
            _output_slot(sum),
            _output_slot(sumsq),
            stream.capabilities(),
            stream.handle(),
        ),
        "nk_reduce_moments",
    )
    return MomentsResult(sum, sumsq)


def moments[
    kind: ScalarKind, origin: ImmOrigin, //
](values: BlockScaledMatrixView[kind, origin], stream: CPUStream) raises Error -> MomentsResult[
    DType.float32, DType.float32
]:
    """Adds up the elements of a block-scaled vector and their squares. Calls `nk_reduce_moments_nvfp4_best`.

    Parameters:
        kind: The block-scaled kind, inferred.
        origin: Where the vector lives, inferred.

    Args:
        values: A view of one row.
        stream: The CPU to compute on, as the answer is a local value.

    Returns:
        Both sums.
    """
    _require(values.rows == 1, "nk_reduce_moments")
    var sum = Float32(0)
    var sumsq = Float32(0)
    _check(
        stream.library()
        .symbols()
        .reduce_moments.kernel[kind]()(
            values._address(),
            values.columns,
            kind.bytes_for(kind.block_dimensions()),
            _output_slot(sum),
            _output_slot(sumsq),
            stream.capabilities(),
            stream.handle(),
        ),
        "nk_reduce_moments",
    )
    return MomentsResult(sum, sumsq)


def moments[
    dtype: DType,
    sum_dtype: DType,
    sumsq_dtype: DType,
    origin: ImmOrigin,
    sum_origin: MutOrigin,
    sumsq_origin: MutOrigin,
    //,
    kind: ScalarKind = ScalarKind.of[dtype](),
](
    values: Span[Scalar[dtype], origin],
    sum: Span[Scalar[sum_dtype], sum_origin],
    sumsq: Span[Scalar[sumsq_dtype], sumsq_origin],
    stream: Stream[_],
    stride: Int = 1,
) raises Error:
    """Writes the sum of the elements and of their squares. Calls `nk_reduce_moments_*_best`.

    Parameters:
        dtype: The type the elements are stored in, inferred.
        sum_dtype: The type of the sum, as `sum_result` answers, inferred.
        sumsq_dtype: The type of the sum of squares, as `squares_result` answers, inferred.
        origin: Where the elements live, inferred.
        sum_origin: Where the sum lives, inferred.
        sumsq_origin: Where the sum of squares lives, inferred.
        kind: The kind they stand for, like `U1X8` to count set bits.

    Args:
        values: The elements.
        sum: One result the stream reaches until it is done.
        sumsq: One more, kept as long.
        stream: Where to compute.
        stride: Reads every `stride`-th element from the first, as down a column of a matrix.

    Raises:
        `UNEXPECTED_DIMENSIONS` unless each result is one value.
    """
    comptime assert _stores[dtype, kind](), "elements of this type do not store the kind"
    comptime assert sum_dtype == sum_result(kind), "the sum is of another type"
    comptime assert sumsq_dtype == squares_result(kind), "the sum of squares is of another type"
    _require(stride > 0 and len(sum) == 1 and len(sumsq) == 1, "nk_reduce_moments")
    var elements = (len(values) + stride - 1) // stride
    _check(
        stream.library()
        .symbols()
        .reduce_moments.kernel[kind]()(
            _input(values),
            kind.dimensions_in(elements * size_of[Scalar[dtype]]()),
            stride * size_of[Scalar[dtype]](),
            _output(sum),
            _output(sumsq),
            stream.capabilities(),
            stream.handle(),
        ),
        "nk_reduce_moments",
    )


def minmax_result(kind: ScalarKind, stored: DType) -> DType:
    """What an extremum of `kind` is returned in: a byte for kinds that pack several into one.

    Args:
        kind: The kind of the elements.
        stored: The type they are stored in.

    Returns:
        The type of the extrema.
    """
    return DType.int8 if kind == ScalarKind.I4X2 else stored


def minmax[
    dtype: DType, origin: ImmOrigin, //, kind: ScalarKind = ScalarKind.of[dtype]()
](values: Span[Scalar[dtype], origin], stream: CPUStream, stride: Int = 1) raises Error -> MinMaxResult[
    minmax_result(kind, dtype)
]:
    """Finds the least and the greatest element. Calls `nk_reduce_minmax_*_best`.

    Parameters:
        dtype: The type the elements are stored in, inferred.
        origin: Where they live, inferred.
        kind: The kind they stand for.

    Args:
        values: The elements.
        stream: The CPU to compute on, as the answer is a local value.
        stride: Reads every `stride`-th element from the first, as down a column of a matrix.

    Returns:
        Both, with their positions among the elements read.
    """
    comptime assert _stores[dtype, kind](), "elements of this type do not store the kind"
    comptime result_dtype = minmax_result(kind, dtype)
    var min_value = Scalar[result_dtype](0)
    var max_value = Scalar[result_dtype](0)
    var min_index = NO_POSITION
    var max_index = NO_POSITION
    _require(stride > 0, "nk_reduce_minmax")
    var elements = (len(values) + stride - 1) // stride
    _check(
        stream.library()
        .symbols()
        .reduce_minmax.kernel[kind]()(
            _input(values),
            kind.dimensions_in(elements * size_of[Scalar[dtype]]()),
            stride * size_of[Scalar[dtype]](),
            _output_slot(min_value),
            _slot(min_index),
            _output_slot(max_value),
            _slot(max_index),
            stream.capabilities(),
            stream.handle(),
        ),
        "nk_reduce_minmax",
    )
    return MinMaxResult(min_value, _position(min_index), max_value, _position(max_index))


def minmax[
    dtype: DType,
    value_dtype: DType,
    origin: ImmOrigin,
    min_value_origin: MutOrigin,
    min_index_origin: MutOrigin,
    max_value_origin: MutOrigin,
    max_index_origin: MutOrigin,
    //,
    kind: ScalarKind = ScalarKind.of[dtype](),
](
    values: Span[Scalar[dtype], origin],
    min_value: Span[Scalar[value_dtype], min_value_origin],
    min_index: Span[Size, min_index_origin],
    max_value: Span[Scalar[value_dtype], max_value_origin],
    max_index: Span[Size, max_index_origin],
    stream: Stream[_],
    stride: Int = 1,
) raises Error:
    """Writes the least and the greatest element with their positions. Calls `nk_reduce_minmax_*_best`.

    Parameters:
        dtype: The type the elements are stored in, inferred.
        value_dtype: The type of both extrema, as `minmax_result` answers, inferred.
        origin: Where the elements live, inferred.
        min_value_origin: Where the least element goes, inferred.
        min_index_origin: Where its position goes, inferred.
        max_value_origin: Where the greatest element goes, inferred.
        max_index_origin: Where its position goes, inferred.
        kind: The kind they stand for.

    Args:
        values: The elements.
        min_value: One result the stream reaches until it is done, as are the other three.
        min_index: Its first position, or `NO_POSITION` when no element compares.
        max_value: The greatest element.
        max_index: Its first position, or `NO_POSITION` when no element compares.
        stream: Where to compute.
        stride: Reads every `stride`-th element from the first, as down a column of a matrix.

    Raises:
        `UNEXPECTED_DIMENSIONS` unless each result is one value.
    """
    comptime assert _stores[dtype, kind](), "elements of this type do not store the kind"
    comptime assert value_dtype == minmax_result(kind, dtype), "the extrema are of another type"
    _require(
        stride > 0 and len(min_value) == 1 and len(min_index) == 1 and len(max_value) == 1 and len(max_index) == 1,
        "nk_reduce_minmax",
    )
    var elements = (len(values) + stride - 1) // stride
    _check(
        stream.library()
        .symbols()
        .reduce_minmax.kernel[kind]()(
            _input(values),
            kind.dimensions_in(elements * size_of[Scalar[dtype]]()),
            stride * size_of[Scalar[dtype]](),
            _output(min_value),
            _slot(min_index[0]),
            _output(max_value),
            _slot(max_index[0]),
            stream.capabilities(),
            stream.handle(),
        ),
        "nk_reduce_minmax",
    )


comptime NO_POSITION = -1
"""`NUMKONG_SIZE_MAX`, which C answers when no element compares."""


def _position(index: Size) -> Optional[Int]:
    if index == NO_POSITION:
        return None
    return index
