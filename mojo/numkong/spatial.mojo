"""Distances between two dense vectors.

File: mojo/numkong/spatial.mojo
Author: Ash Vardanian
Date: December 28, 2026
"""

from std.sys.info import size_of

from numkong.devices import CPUStream
from numkong.dot import PairwiseKernel
from numkong.library import KernelName
from numkong.types import (
    Error,
    BlockScaledMatrixView,
    ScalarKind,
    widened_output,
    _check,
    _input,
    _is_signed_integer,
    _is_unsigned_integer,
    _output_slot,
    _require,
    _is_plain,
)

comptime ANGULAR_KERNELS: List[KernelName] = [
    KernelName(ScalarKind.F64, "nk_angular_f64_best"),
    KernelName(ScalarKind.F32, "nk_angular_f32_best"),
    KernelName(ScalarKind.BF16, "nk_angular_bf16_best"),
    KernelName(ScalarKind.F16, "nk_angular_f16_best"),
    KernelName(ScalarKind.E5M2, "nk_angular_e5m2_best"),
    KernelName(ScalarKind.E4M3, "nk_angular_e4m3_best"),
    KernelName(ScalarKind.E3M2, "nk_angular_e3m2_best"),
    KernelName(ScalarKind.E2M3, "nk_angular_e2m3_best"),
    KernelName(ScalarKind.NVFP4, "nk_angular_nvfp4_best"),
    KernelName(ScalarKind.MXFP8E5M2, "nk_angular_mxfp8e5m2_best"),
    KernelName(ScalarKind.MXFP8E4M3, "nk_angular_mxfp8e4m3_best"),
    KernelName(ScalarKind.MXFP6E3M2, "nk_angular_mxfp6e3m2_best"),
    KernelName(ScalarKind.MXFP6E2M3, "nk_angular_mxfp6e2m3_best"),
    KernelName(ScalarKind.MXFP4, "nk_angular_mxfp4_best"),
    KernelName(ScalarKind.I8, "nk_angular_i8_best"),
    KernelName(ScalarKind.U8, "nk_angular_u8_best"),
    KernelName(ScalarKind.I4X2, "nk_angular_i4_best"),
    KernelName(ScalarKind.U4X2, "nk_angular_u4_best"),
]
"""`nk_angular_*_best`."""

comptime EUCLIDEAN_KERNELS: List[KernelName] = [
    KernelName(ScalarKind.F64, "nk_euclidean_f64_best"),
    KernelName(ScalarKind.F32, "nk_euclidean_f32_best"),
    KernelName(ScalarKind.BF16, "nk_euclidean_bf16_best"),
    KernelName(ScalarKind.F16, "nk_euclidean_f16_best"),
    KernelName(ScalarKind.E5M2, "nk_euclidean_e5m2_best"),
    KernelName(ScalarKind.E4M3, "nk_euclidean_e4m3_best"),
    KernelName(ScalarKind.E3M2, "nk_euclidean_e3m2_best"),
    KernelName(ScalarKind.E2M3, "nk_euclidean_e2m3_best"),
    KernelName(ScalarKind.NVFP4, "nk_euclidean_nvfp4_best"),
    KernelName(ScalarKind.MXFP8E5M2, "nk_euclidean_mxfp8e5m2_best"),
    KernelName(ScalarKind.MXFP8E4M3, "nk_euclidean_mxfp8e4m3_best"),
    KernelName(ScalarKind.MXFP6E3M2, "nk_euclidean_mxfp6e3m2_best"),
    KernelName(ScalarKind.MXFP6E2M3, "nk_euclidean_mxfp6e2m3_best"),
    KernelName(ScalarKind.MXFP4, "nk_euclidean_mxfp4_best"),
    KernelName(ScalarKind.I8, "nk_euclidean_i8_best"),
    KernelName(ScalarKind.U8, "nk_euclidean_u8_best"),
    KernelName(ScalarKind.I4X2, "nk_euclidean_i4_best"),
    KernelName(ScalarKind.U4X2, "nk_euclidean_u4_best"),
]
"""`nk_euclidean_*_best`."""

comptime SQEUCLIDEAN_KERNELS: List[KernelName] = [
    KernelName(ScalarKind.F64, "nk_sqeuclidean_f64_best"),
    KernelName(ScalarKind.F32, "nk_sqeuclidean_f32_best"),
    KernelName(ScalarKind.BF16, "nk_sqeuclidean_bf16_best"),
    KernelName(ScalarKind.F16, "nk_sqeuclidean_f16_best"),
    KernelName(ScalarKind.E5M2, "nk_sqeuclidean_e5m2_best"),
    KernelName(ScalarKind.E4M3, "nk_sqeuclidean_e4m3_best"),
    KernelName(ScalarKind.E3M2, "nk_sqeuclidean_e3m2_best"),
    KernelName(ScalarKind.E2M3, "nk_sqeuclidean_e2m3_best"),
    KernelName(ScalarKind.E2M1X2, "nk_sqeuclidean_e2m1_best"),
    KernelName(ScalarKind.NVFP4, "nk_sqeuclidean_nvfp4_best"),
    KernelName(ScalarKind.MXFP8E5M2, "nk_sqeuclidean_mxfp8e5m2_best"),
    KernelName(ScalarKind.MXFP8E4M3, "nk_sqeuclidean_mxfp8e4m3_best"),
    KernelName(ScalarKind.MXFP6E3M2, "nk_sqeuclidean_mxfp6e3m2_best"),
    KernelName(ScalarKind.MXFP6E2M3, "nk_sqeuclidean_mxfp6e2m3_best"),
    KernelName(ScalarKind.MXFP4, "nk_sqeuclidean_mxfp4_best"),
    KernelName(ScalarKind.I8, "nk_sqeuclidean_i8_best"),
    KernelName(ScalarKind.U8, "nk_sqeuclidean_u8_best"),
    KernelName(ScalarKind.I4X2, "nk_sqeuclidean_i4_best"),
    KernelName(ScalarKind.U4X2, "nk_sqeuclidean_u4_best"),
    KernelName(ScalarKind.U1X8, "nk_sqeuclidean_u1_best"),
]
"""`nk_sqeuclidean_*_best`."""


def sqeuclidean_output(kind: ScalarKind) -> DType:
    """What squared distances of `kind` add up in: exact `UInt32` for integers.

    Args:
        kind: The kind of the inputs.

    Returns:
        The type of the distances.
    """
    if _is_signed_integer(kind) or _is_unsigned_integer(kind):
        return DType.uint32
    return widened_output(kind)


def angular[
    dtype: DType, a_origin: ImmOrigin, b_origin: ImmOrigin, //, kind: ScalarKind = ScalarKind.of[dtype]()
](a: Span[Scalar[dtype], a_origin], b: Span[Scalar[dtype], b_origin], stream: CPUStream) raises Error -> Scalar[
    widened_output(kind)
]:
    """Measures one minus the cosine of two vectors. Calls `nk_angular_*_best`.

    Parameters:
        dtype: The type the elements are stored in, inferred.
        a_origin: Where the first vector lives, inferred.
        b_origin: Where the second vector lives, inferred.
        kind: The kind they stand for, like `E3M2` for FP6 kept in bytes.

    Args:
        a: The first vector.
        b: The second vector, as long.
        stream: Where to compute, answering on the host.

    Returns:
        The distance.

    Raises:
        `UNEXPECTED_DIMENSIONS` when the lengths differ.
    """
    comptime assert _is_plain(kind), "complex and block-scaled vectors have overloads of their own"
    _require(len(a) == len(b), "nk_angular")
    var result = Scalar[widened_output(kind)](0)
    _check(
        stream.library()
        .symbols()
        .angular.kernel[kind]()(
            _input(a),
            _input(b),
            kind.dimensions_in(len(a) * size_of[Scalar[dtype]]()),
            _output_slot(result),
            stream.capabilities(),
            stream.handle(),
        ),
        "nk_angular",
    )
    return result


def angular[
    kind: ScalarKind, a_origin: ImmOrigin, b_origin: ImmOrigin, //
](
    a: BlockScaledMatrixView[kind, a_origin], b: BlockScaledMatrixView[kind, b_origin], stream: CPUStream
) raises Error -> Scalar[DType.float32]:
    """Measures one minus the cosine of two vectors. Takes block-scaled vectors, each a view of one row.

    Parameters:
        kind: The block-scaled kind, inferred.
        a_origin: Where the first vector lives, inferred.
        b_origin: Where the second vector lives, inferred.

    Args:
        a: The first vector.
        b: The second vector, as long.
        stream: Where to compute, answering on the host.

    Returns:
        The result.

    Raises:
        `UNEXPECTED_DIMENSIONS` unless both are one row of equal length.
    """
    _require(a.rows == 1 and b.rows == 1 and a.columns == b.columns, "nk_angular")
    var result = Scalar[DType.float32](0)
    _check(
        stream.library()
        .symbols()
        .angular.kernel[kind]()(
            a._address(),
            b._address(),
            a.columns,
            _output_slot(result),
            stream.capabilities(),
            stream.handle(),
        ),
        "nk_angular",
    )
    return result


def euclidean[
    dtype: DType, a_origin: ImmOrigin, b_origin: ImmOrigin, //, kind: ScalarKind = ScalarKind.of[dtype]()
](a: Span[Scalar[dtype], a_origin], b: Span[Scalar[dtype], b_origin], stream: CPUStream) raises Error -> Scalar[
    widened_output(kind)
]:
    """Measures the distance between two points. Calls `nk_euclidean_*_best`.

    Parameters:
        dtype: The type the elements are stored in, inferred.
        a_origin: Where the first vector lives, inferred.
        b_origin: Where the second vector lives, inferred.
        kind: The kind they stand for, like `E3M2` for FP6 kept in bytes.

    Args:
        a: The first vector.
        b: The second vector, as long.
        stream: Where to compute, answering on the host.

    Returns:
        The distance.

    Raises:
        `UNEXPECTED_DIMENSIONS` when the lengths differ.
    """
    comptime assert _is_plain(kind), "complex and block-scaled vectors have overloads of their own"
    _require(len(a) == len(b), "nk_euclidean")
    var result = Scalar[widened_output(kind)](0)
    _check(
        stream.library()
        .symbols()
        .euclidean.kernel[kind]()(
            _input(a),
            _input(b),
            kind.dimensions_in(len(a) * size_of[Scalar[dtype]]()),
            _output_slot(result),
            stream.capabilities(),
            stream.handle(),
        ),
        "nk_euclidean",
    )
    return result


def euclidean[
    kind: ScalarKind, a_origin: ImmOrigin, b_origin: ImmOrigin, //
](
    a: BlockScaledMatrixView[kind, a_origin], b: BlockScaledMatrixView[kind, b_origin], stream: CPUStream
) raises Error -> Scalar[DType.float32]:
    """Measures the distance between two points. Takes block-scaled vectors, each a view of one row.

    Parameters:
        kind: The block-scaled kind, inferred.
        a_origin: Where the first vector lives, inferred.
        b_origin: Where the second vector lives, inferred.

    Args:
        a: The first vector.
        b: The second vector, as long.
        stream: Where to compute, answering on the host.

    Returns:
        The result.

    Raises:
        `UNEXPECTED_DIMENSIONS` unless both are one row of equal length.
    """
    _require(a.rows == 1 and b.rows == 1 and a.columns == b.columns, "nk_euclidean")
    var result = Scalar[DType.float32](0)
    _check(
        stream.library()
        .symbols()
        .euclidean.kernel[kind]()(
            a._address(),
            b._address(),
            a.columns,
            _output_slot(result),
            stream.capabilities(),
            stream.handle(),
        ),
        "nk_euclidean",
    )
    return result


def sqeuclidean[
    dtype: DType, a_origin: ImmOrigin, b_origin: ImmOrigin, //, kind: ScalarKind = ScalarKind.of[dtype]()
](a: Span[Scalar[dtype], a_origin], b: Span[Scalar[dtype], b_origin], stream: CPUStream) raises Error -> Scalar[
    sqeuclidean_output(kind)
]:
    """Measures the squared distance between two points. Calls `nk_sqeuclidean_*_best`.

    Parameters:
        dtype: The type the elements are stored in, inferred.
        a_origin: Where the first vector lives, inferred.
        b_origin: Where the second vector lives, inferred.
        kind: The kind they stand for, like `E3M2` for FP6 kept in bytes.

    Args:
        a: The first vector.
        b: The second vector, as long.
        stream: Where to compute, answering on the host.

    Returns:
        The distance.

    Raises:
        `UNEXPECTED_DIMENSIONS` when the lengths differ.
    """
    comptime assert _is_plain(kind), "complex and block-scaled vectors have overloads of their own"
    _require(len(a) == len(b), "nk_sqeuclidean")
    var result = Scalar[sqeuclidean_output(kind)](0)
    _check(
        stream.library()
        .symbols()
        .sqeuclidean.kernel[kind]()(
            _input(a),
            _input(b),
            kind.dimensions_in(len(a) * size_of[Scalar[dtype]]()),
            _output_slot(result),
            stream.capabilities(),
            stream.handle(),
        ),
        "nk_sqeuclidean",
    )
    return result


def sqeuclidean[
    kind: ScalarKind, a_origin: ImmOrigin, b_origin: ImmOrigin, //
](
    a: BlockScaledMatrixView[kind, a_origin], b: BlockScaledMatrixView[kind, b_origin], stream: CPUStream
) raises Error -> Scalar[DType.float32]:
    """Measures the squared distance between two points.

    Takes block-scaled vectors, each a view of one row.

    Parameters:
        kind: The block-scaled kind, inferred.
        a_origin: Where the first vector lives, inferred.
        b_origin: Where the second vector lives, inferred.

    Args:
        a: The first vector.
        b: The second vector, as long.
        stream: Where to compute, answering on the host.

    Returns:
        The result.

    Raises:
        `UNEXPECTED_DIMENSIONS` unless both are one row of equal length.
    """
    _require(a.rows == 1 and b.rows == 1 and a.columns == b.columns, "nk_sqeuclidean")
    var result = Scalar[DType.float32](0)
    _check(
        stream.library()
        .symbols()
        .sqeuclidean.kernel[kind]()(
            a._address(),
            b._address(),
            a.columns,
            _output_slot(result),
            stream.capabilities(),
            stream.handle(),
        ),
        "nk_sqeuclidean",
    )
    return result
