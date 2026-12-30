"""Distances under a metric of the caller, a square matrix.

File: mojo/numkong/curved.mojo
Author: Ash Vardanian
Date: December 28, 2026
"""

from std.complex import ComplexScalar
from std.ffi import c_int

from numkong.devices import CPUStream
from numkong.library import KernelName
from numkong.types import (
    Capability,
    Error,
    Input,
    Output,
    ScalarKind,
    Size,
    StreamHandle,
    widened_output,
    _check,
    _input,
    _output_slot,
    _require,
)

comptime CurvedKernel = def(Input, Input, Input, Size, Output, Capability, StreamHandle) thin abi("C") -> c_int
"""`a`, `b`, the metric, the dimensions, and where the result lands."""

comptime BILINEAR_KERNELS: List[KernelName] = [
    KernelName(ScalarKind.F64C, "nk_bilinear_f64c_best"),
    KernelName(ScalarKind.F32C, "nk_bilinear_f32c_best"),
    KernelName(ScalarKind.BF16C, "nk_bilinear_bf16c_best"),
    KernelName(ScalarKind.F16C, "nk_bilinear_f16c_best"),
    KernelName(ScalarKind.F64, "nk_bilinear_f64_best"),
    KernelName(ScalarKind.F32, "nk_bilinear_f32_best"),
    KernelName(ScalarKind.BF16, "nk_bilinear_bf16_best"),
    KernelName(ScalarKind.F16, "nk_bilinear_f16_best"),
]
"""`nk_bilinear_*_best`."""

comptime MAHALANOBIS_KERNELS: List[KernelName] = [
    KernelName(ScalarKind.F64, "nk_mahalanobis_f64_best"),
    KernelName(ScalarKind.F32, "nk_mahalanobis_f32_best"),
    KernelName(ScalarKind.BF16, "nk_mahalanobis_bf16_best"),
    KernelName(ScalarKind.F16, "nk_mahalanobis_f16_best"),
]
"""`nk_mahalanobis_*_best`."""


def bilinear[
    dtype: DType, a_origin: ImmOrigin, b_origin: ImmOrigin, metric_origin: ImmOrigin, //
](
    a: Span[Scalar[dtype], a_origin],
    b: Span[Scalar[dtype], b_origin],
    metric: Span[Scalar[dtype], metric_origin],
    stream: CPUStream,
) raises Error -> Scalar[widened_output(ScalarKind.of[dtype]())]:
    """Weighs the products of two vectors by a metric: aᵀ × C × b. Calls `nk_bilinear_*_best`.

    Parameters:
        dtype: The type of the elements, inferred.
        a_origin: Where the first vector lives, inferred.
        b_origin: Where the second vector lives, inferred.
        metric_origin: Where the metric lives, inferred.

    Args:
        a: The first vector.
        b: The second vector, as long.
        metric: A square matrix, row after row.
        stream: Where to compute, answering on the host.

    Returns:
        The result.

    Raises:
        `UNEXPECTED_DIMENSIONS` when the shapes disagree.
    """
    comptime kind = ScalarKind.of[dtype]()
    _require(len(a) == len(b) and len(metric) == len(a) * len(a), "nk_bilinear")
    var result = Scalar[widened_output(kind)](0)
    _check(
        stream.library()
        .symbols()
        .bilinear.kernel[kind]()(
            _input(a), _input(b), _input(metric), len(a), _output_slot(result), stream.capabilities(), stream.handle()
        ),
        "nk_bilinear",
    )
    return result


def mahalanobis[
    dtype: DType, a_origin: ImmOrigin, b_origin: ImmOrigin, metric_origin: ImmOrigin, //
](
    a: Span[Scalar[dtype], a_origin],
    b: Span[Scalar[dtype], b_origin],
    metric: Span[Scalar[dtype], metric_origin],
    stream: CPUStream,
) raises Error -> Scalar[widened_output(ScalarKind.of[dtype]())]:
    """Measures the distance between two points under a metric: √((a − b)ᵀ × C × (a − b)).

    Calls `nk_mahalanobis_*_best`.

    Parameters:
        dtype: The type of the elements, inferred.
        a_origin: Where the first vector lives, inferred.
        b_origin: Where the second vector lives, inferred.
        metric_origin: Where the metric lives, inferred.

    Args:
        a: The first vector.
        b: The second vector, as long.
        metric: A square matrix, row after row.
        stream: Where to compute, answering on the host.

    Returns:
        The result.

    Raises:
        `UNEXPECTED_DIMENSIONS` when the shapes disagree.
    """
    comptime kind = ScalarKind.of[dtype]()
    _require(len(a) == len(b) and len(metric) == len(a) * len(a), "nk_mahalanobis")
    var result = Scalar[widened_output(kind)](0)
    _check(
        stream.library()
        .symbols()
        .mahalanobis.kernel[kind]()(
            _input(a), _input(b), _input(metric), len(a), _output_slot(result), stream.capabilities(), stream.handle()
        ),
        "nk_mahalanobis",
    )
    return result


def bilinear[
    dtype: DType, a_origin: ImmOrigin, b_origin: ImmOrigin, metric_origin: ImmOrigin, //
](
    a: Span[ComplexScalar[dtype], a_origin],
    b: Span[ComplexScalar[dtype], b_origin],
    metric: Span[ComplexScalar[dtype], metric_origin],
    stream: CPUStream,
) raises Error -> ComplexScalar[widened_output(ScalarKind.of_complex[dtype]())]:
    """Weighs the products of two complex vectors by a metric, conjugating neither. Calls `nk_bilinear_*_best`.

    Parameters:
        dtype: The type of either part, inferred.
        a_origin: Where the first vector lives, inferred.
        b_origin: Where the second vector lives, inferred.
        metric_origin: Where the metric lives, inferred.

    Args:
        a: The first vector.
        b: The second vector, as long.
        metric: A square matrix, row after row.
        stream: Where to compute, answering on the host.

    Returns:
        The result.

    Raises:
        `UNEXPECTED_DIMENSIONS` when the shapes disagree.
    """
    comptime kind = ScalarKind.of_complex[dtype]()
    _require(len(a) == len(b) and len(metric) == len(a) * len(a), "nk_bilinear")
    var result = ComplexScalar[widened_output(kind)](0, 0)
    _check(
        stream.library()
        .symbols()
        .bilinear.kernel[kind]()(
            _input(a), _input(b), _input(metric), len(a), _output_slot(result), stream.capabilities(), stream.handle()
        ),
        "nk_bilinear",
    )
    return result
