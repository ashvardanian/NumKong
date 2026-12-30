"""Dot products of two vectors, real and complex.

File: mojo/numkong/dot.mojo
Author: Ash Vardanian
Date: December 28, 2026
"""

from std.complex import ComplexScalar
from std.ffi import c_int
from std.sys.info import size_of

from numkong.devices import CPUStream
from numkong.library import KernelName
from numkong.types import (
    Capability,
    Error,
    Input,
    BlockScaledMatrixView,
    Output,
    ScalarKind,
    Size,
    StreamHandle,
    dot_output,
    widened_output,
    _check,
    _input,
    _output_slot,
    _require,
    _is_plain,
)

comptime PairwiseKernel = def(Input, Input, Size, Output, Capability, StreamHandle) thin abi("C") -> c_int
"""Every verb over two vectors of one length: `a`, `b`, their dimensions, and where the result lands."""

comptime DOT_KERNELS: List[KernelName] = [
    KernelName(ScalarKind.F64C, "nk_dot_f64c_best"),
    KernelName(ScalarKind.F32C, "nk_dot_f32c_best"),
    KernelName(ScalarKind.BF16C, "nk_dot_bf16c_best"),
    KernelName(ScalarKind.F16C, "nk_dot_f16c_best"),
    KernelName(ScalarKind.F64, "nk_dot_f64_best"),
    KernelName(ScalarKind.F32, "nk_dot_f32_best"),
    KernelName(ScalarKind.BF16, "nk_dot_bf16_best"),
    KernelName(ScalarKind.F16, "nk_dot_f16_best"),
    KernelName(ScalarKind.E5M2, "nk_dot_e5m2_best"),
    KernelName(ScalarKind.E4M3, "nk_dot_e4m3_best"),
    KernelName(ScalarKind.E3M2, "nk_dot_e3m2_best"),
    KernelName(ScalarKind.E2M3, "nk_dot_e2m3_best"),
    KernelName(ScalarKind.E2M1X2, "nk_dot_e2m1_best"),
    KernelName(ScalarKind.NVFP4, "nk_dot_nvfp4_best"),
    KernelName(ScalarKind.MXFP8E5M2, "nk_dot_mxfp8e5m2_best"),
    KernelName(ScalarKind.MXFP8E4M3, "nk_dot_mxfp8e4m3_best"),
    KernelName(ScalarKind.MXFP6E3M2, "nk_dot_mxfp6e3m2_best"),
    KernelName(ScalarKind.MXFP6E2M3, "nk_dot_mxfp6e2m3_best"),
    KernelName(ScalarKind.MXFP4, "nk_dot_mxfp4_best"),
    KernelName(ScalarKind.I8, "nk_dot_i8_best"),
    KernelName(ScalarKind.U8, "nk_dot_u8_best"),
    KernelName(ScalarKind.I4X2, "nk_dot_i4_best"),
    KernelName(ScalarKind.U4X2, "nk_dot_u4_best"),
    KernelName(ScalarKind.U1X8, "nk_dot_u1_best"),
]
"""`nk_dot_*_best`."""

comptime VDOT_KERNELS: List[KernelName] = [
    KernelName(ScalarKind.F64C, "nk_vdot_f64c_best"),
    KernelName(ScalarKind.F32C, "nk_vdot_f32c_best"),
    KernelName(ScalarKind.BF16C, "nk_vdot_bf16c_best"),
    KernelName(ScalarKind.F16C, "nk_vdot_f16c_best"),
]
"""`nk_vdot_*_best`."""


def dot[
    dtype: DType, a_origin: ImmOrigin, b_origin: ImmOrigin, //, kind: ScalarKind = ScalarKind.of[dtype]()
](a: Span[Scalar[dtype], a_origin], b: Span[Scalar[dtype], b_origin], stream: CPUStream) raises Error -> Scalar[
    dot_output(kind)
]:
    """Adds up the products of two vectors, widened as `dot_output` says. Calls `nk_dot_*_best`.

    Parameters:
        dtype: The type the elements are stored in, inferred.
        a_origin: Where the first vector lives, inferred.
        b_origin: Where the second vector lives, inferred.
        kind: The kind they stand for, like `U1X8` for bits kept in bytes.

    Args:
        a: The first vector.
        b: The second vector, as long.
        stream: Where to compute, answering on the host.

    Returns:
        The product, as `Float64(dot(a, b, cpu))` where a named type is needed.

    Raises:
        `UNEXPECTED_DIMENSIONS` when the lengths differ.
    """
    comptime assert _is_plain(kind), "complex and block-scaled vectors have overloads of their own"
    _require(len(a) == len(b), "nk_dot")
    var result = Scalar[dot_output(kind)](0)
    _check(
        stream.library()
        .symbols()
        .dot.kernel[kind]()(
            _input(a),
            _input(b),
            kind.dimensions_in(len(a) * size_of[Scalar[dtype]]()),
            _output_slot(result),
            stream.capabilities(),
            stream.handle(),
        ),
        "nk_dot",
    )
    return result


def dot[
    kind: ScalarKind, a_origin: ImmOrigin, b_origin: ImmOrigin, //
](
    a: BlockScaledMatrixView[kind, a_origin], b: BlockScaledMatrixView[kind, b_origin], stream: CPUStream
) raises Error -> Scalar[DType.float32]:
    """Adds up the products of two vectors. Takes block-scaled vectors, each a view of one row.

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
    _require(a.rows == 1 and b.rows == 1 and a.columns == b.columns, "nk_dot")
    var result = Scalar[DType.float32](0)
    _check(
        stream.library()
        .symbols()
        .dot.kernel[kind]()(
            a._address(),
            b._address(),
            a.columns,
            _output_slot(result),
            stream.capabilities(),
            stream.handle(),
        ),
        "nk_dot",
    )
    return result


def dot[
    dtype: DType, a_origin: ImmOrigin, b_origin: ImmOrigin, //
](
    a: Span[ComplexScalar[dtype], a_origin], b: Span[ComplexScalar[dtype], b_origin], stream: CPUStream
) raises Error -> ComplexScalar[widened_output(ScalarKind.of_complex[dtype]())]:
    """Adds up the products of two complex vectors. Calls `nk_dot_*_best`.

    Parameters:
        dtype: The type of either part, inferred.
        a_origin: Where the first vector lives, inferred.
        b_origin: Where the second vector lives, inferred.

    Args:
        a: The first vector.
        b: The second vector, as long.
        stream: Where to compute, answering on the host.

    Returns:
        The product.

    Raises:
        `UNEXPECTED_DIMENSIONS` when the lengths differ.
    """
    comptime kind = ScalarKind.of_complex[dtype]()
    _require(len(a) == len(b), "nk_dot")
    var result = ComplexScalar[widened_output(kind)](0, 0)
    _check(
        stream.library()
        .symbols()
        .dot.kernel[kind]()(_input(a), _input(b), len(a), _output_slot(result), stream.capabilities(), stream.handle()),
        "nk_dot",
    )
    return result


def vdot[
    dtype: DType, a_origin: ImmOrigin, b_origin: ImmOrigin, //
](
    a: Span[ComplexScalar[dtype], a_origin], b: Span[ComplexScalar[dtype], b_origin], stream: CPUStream
) raises Error -> ComplexScalar[widened_output(ScalarKind.of_complex[dtype]())]:
    """Adds up the products of two complex vectors, conjugating the first. Calls `nk_vdot_*_best`.

    Parameters:
        dtype: The type of either part, inferred.
        a_origin: Where the first vector lives, inferred.
        b_origin: Where the second vector lives, inferred.

    Args:
        a: The first vector.
        b: The second vector, as long.
        stream: Where to compute, answering on the host.

    Returns:
        The product.

    Raises:
        `UNEXPECTED_DIMENSIONS` when the lengths differ.
    """
    comptime kind = ScalarKind.of_complex[dtype]()
    _require(len(a) == len(b), "nk_vdot")
    var result = ComplexScalar[widened_output(kind)](0, 0)
    _check(
        stream.library()
        .symbols()
        .vdot.kernel[kind]()(
            _input(a), _input(b), len(a), _output_slot(result), stream.capabilities(), stream.handle()
        ),
        "nk_vdot",
    )
    return result
