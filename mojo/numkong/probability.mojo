"""Divergences between two distributions.

File: mojo/numkong/probability.mojo
Author: Ash Vardanian
Date: December 28, 2026
"""

from std.sys.info import size_of

from numkong.devices import CPUStream
from numkong.dot import PairwiseKernel
from numkong.library import KernelName
from numkong.types import (
    Error,
    ScalarKind,
    _check,
    _input,
    _output_slot,
    _require,
    _is_plain,
    widened_output,
)

comptime KULLBACKLEIBLER_KERNELS: List[KernelName] = [
    KernelName(ScalarKind.F64, "nk_kullbackleibler_f64_best"),
    KernelName(ScalarKind.F32, "nk_kullbackleibler_f32_best"),
    KernelName(ScalarKind.BF16, "nk_kullbackleibler_bf16_best"),
    KernelName(ScalarKind.F16, "nk_kullbackleibler_f16_best"),
]
"""`nk_kullbackleibler_*_best`."""

comptime JENSENSHANNON_KERNELS: List[KernelName] = [
    KernelName(ScalarKind.F64, "nk_jensenshannon_f64_best"),
    KernelName(ScalarKind.F32, "nk_jensenshannon_f32_best"),
    KernelName(ScalarKind.BF16, "nk_jensenshannon_bf16_best"),
    KernelName(ScalarKind.F16, "nk_jensenshannon_f16_best"),
]
"""`nk_jensenshannon_*_best`."""


def kullbackleibler[
    dtype: DType, a_origin: ImmOrigin, b_origin: ImmOrigin, //, kind: ScalarKind = ScalarKind.of[dtype]()
](a: Span[Scalar[dtype], a_origin], b: Span[Scalar[dtype], b_origin], stream: CPUStream) raises Error -> Scalar[
    widened_output(kind)
]:
    """Measures the Kullback-Leibler divergence of `a` from `b`. Calls `nk_kullbackleibler_*_best`.

    Parameters:
        dtype: The type the elements are stored in, inferred.
        a_origin: Where the first vector lives, inferred.
        b_origin: Where the second vector lives, inferred.
        kind: The kind they stand for.

    Args:
        a: The first vector.
        b: The second vector, as long.
        stream: Where to compute, answering on the host.

    Returns:
        The divergence.

    Raises:
        `UNEXPECTED_DIMENSIONS` when the lengths differ.
    """
    comptime assert _is_plain(kind), "complex and block-scaled vectors have overloads of their own"
    _require(len(a) == len(b), "nk_kullbackleibler")
    var result = Scalar[widened_output(kind)](0)
    _check(
        stream.library()
        .symbols()
        .kullbackleibler.kernel[kind]()(
            _input(a),
            _input(b),
            kind.dimensions_in(len(a) * size_of[Scalar[dtype]]()),
            _output_slot(result),
            stream.capabilities(),
            stream.handle(),
        ),
        "nk_kullbackleibler",
    )
    return result


def jensenshannon[
    dtype: DType, a_origin: ImmOrigin, b_origin: ImmOrigin, //, kind: ScalarKind = ScalarKind.of[dtype]()
](a: Span[Scalar[dtype], a_origin], b: Span[Scalar[dtype], b_origin], stream: CPUStream) raises Error -> Scalar[
    widened_output(kind)
]:
    """Measures the Jensen-Shannon distance between two distributions. Calls `nk_jensenshannon_*_best`.

    Parameters:
        dtype: The type the elements are stored in, inferred.
        a_origin: Where the first vector lives, inferred.
        b_origin: Where the second vector lives, inferred.
        kind: The kind they stand for.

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
    _require(len(a) == len(b), "nk_jensenshannon")
    var result = Scalar[widened_output(kind)](0)
    _check(
        stream.library()
        .symbols()
        .jensenshannon.kernel[kind]()(
            _input(a),
            _input(b),
            kind.dimensions_in(len(a) * size_of[Scalar[dtype]]()),
            _output_slot(result),
            stream.capabilities(),
            stream.handle(),
        ),
        "nk_jensenshannon",
    )
    return result
