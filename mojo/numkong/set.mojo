"""Distances between two sets, as bits or as signatures.

File: mojo/numkong/set.mojo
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
)

comptime HAMMING_KERNELS: List[KernelName] = [
    KernelName(ScalarKind.U8, "nk_hamming_u8_best"),
    KernelName(ScalarKind.U1X8, "nk_hamming_u1_best"),
]
"""`nk_hamming_*_best`."""

comptime JACCARD_KERNELS: List[KernelName] = [
    KernelName(ScalarKind.U32, "nk_jaccard_u32_best"),
    KernelName(ScalarKind.U16, "nk_jaccard_u16_best"),
    KernelName(ScalarKind.U1X8, "nk_jaccard_u1_best"),
]
"""`nk_jaccard_*_best`."""


def hamming[
    dtype: DType, a_origin: ImmOrigin, b_origin: ImmOrigin, //, kind: ScalarKind = ScalarKind.of[dtype]()
](a: Span[Scalar[dtype], a_origin], b: Span[Scalar[dtype], b_origin], stream: CPUStream) raises Error -> Scalar[
    DType.uint32
]:
    """Counts the positions where two vectors differ: bits of `U1X8`, bytes of `U8`. Calls `nk_hamming_*_best`.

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
        The count.

    Raises:
        `UNEXPECTED_DIMENSIONS` when the lengths differ.
    """
    comptime assert _is_plain(kind), "complex and block-scaled vectors have overloads of their own"
    _require(len(a) == len(b), "nk_hamming")
    var result = Scalar[DType.uint32](0)
    _check(
        stream.library()
        .symbols()
        .hamming.kernel[kind]()(
            _input(a),
            _input(b),
            kind.dimensions_in(len(a) * size_of[Scalar[dtype]]()),
            _output_slot(result),
            stream.capabilities(),
            stream.handle(),
        ),
        "nk_hamming",
    )
    return result


def jaccard[
    dtype: DType, a_origin: ImmOrigin, b_origin: ImmOrigin, //, kind: ScalarKind = ScalarKind.of[dtype]()
](a: Span[Scalar[dtype], a_origin], b: Span[Scalar[dtype], b_origin], stream: CPUStream) raises Error -> Scalar[
    DType.float32
]:
    """Measures one minus the share two sets have in common: bits of `U1X8`, equal hashes of `U16` or `U32`.

    Calls `nk_jaccard_*_best`.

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
        The distance.

    Raises:
        `UNEXPECTED_DIMENSIONS` when the lengths differ.
    """
    comptime assert _is_plain(kind), "complex and block-scaled vectors have overloads of their own"
    _require(len(a) == len(b), "nk_jaccard")
    var result = Scalar[DType.float32](0)
    _check(
        stream.library()
        .symbols()
        .jaccard.kernel[kind]()(
            _input(a),
            _input(b),
            kind.dimensions_in(len(a) * size_of[Scalar[dtype]]()),
            _output_slot(result),
            stream.capabilities(),
            stream.handle(),
        ),
        "nk_jaccard",
    )
    return result
