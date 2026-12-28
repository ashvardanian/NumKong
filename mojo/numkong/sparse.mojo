"""Intersections and dot products of sorted indices.

File: mojo/numkong/sparse.mojo
Author: Ash Vardanian
Date: December 28, 2026
"""

from std.ffi import c_int

from numkong.devices import CPUStream
from numkong.library import KernelName
from numkong.types import (
    Capabilities,
    Error,
    Input,
    Output,
    ScalarKind,
    Size,
    StreamHandle,
    _check,
    _input,
    _optional_output,
    _output_slot,
    _require,
    _slot,
)

comptime SparseIntersectKernel = def(
    Input,
    Input,
    Size,
    Size,
    Optional[Output],
    Pointer[Size, MutAnyOrigin],
    Capabilities,
    StreamHandle,
) thin abi("C") -> c_int
"""`a`, `b`, both lengths, the shared indices or null to only count them, and their count."""

comptime SparseDotKernel = def(Input, Input, Input, Input, Size, Size, Output, Capabilities, StreamHandle) thin abi(
    "C"
) -> c_int
"""Both sides' indices, both sides' weights, both lengths, and where the product lands."""

comptime SPARSE_INTERSECT_KERNELS: List[KernelName] = [
    KernelName(ScalarKind.U64, "nk_sparse_intersect_u64_best"),
    KernelName(ScalarKind.U32, "nk_sparse_intersect_u32_best"),
    KernelName(ScalarKind.U16, "nk_sparse_intersect_u16_best"),
]
"""`nk_sparse_intersect_*_best`."""


def sparse_intersect[
    dtype: DType, a_origin: ImmOrigin, b_origin: ImmOrigin, //
](a: Span[Scalar[dtype], a_origin], b: Span[Scalar[dtype], b_origin], stream: CPUStream) raises Error -> Int:
    """Counts the indices two ascending lists share. Calls `nk_sparse_intersect_*_best`.

    Parameters:
        dtype: The type of the indices, inferred.
        a_origin: Where the first list lives, inferred.
        b_origin: Where the second list lives, inferred.

    Args:
        a: The first list, without repeats.
        b: The second list, without repeats.
        stream: Where to compute, answering on the host.

    Returns:
        The count.
    """
    var count = Int(0)
    _check(
        stream.library()
        .symbols()
        .sparse_intersect.kernel[ScalarKind.of[dtype]()]()(
            _input(a), _input(b), len(a), len(b), None, _slot(count), stream.capabilities(), stream.handle()
        ),
        "nk_sparse_intersect",
    )
    return count


def sparse_intersect[
    dtype: DType, a_origin: ImmOrigin, b_origin: ImmOrigin, output_origin: MutOrigin, //
](
    a: Span[Scalar[dtype], a_origin],
    b: Span[Scalar[dtype], b_origin],
    output: Span[Scalar[dtype], output_origin],
    stream: CPUStream,
) raises Error -> Int:
    """Lists the indices two ascending lists share. Calls `nk_sparse_intersect_*_best`.

    Parameters:
        dtype: The type of the indices, inferred.
        a_origin: Where the first list lives, inferred.
        b_origin: Where the second list lives, inferred.
        output_origin: Where the shared indices land, inferred.

    Args:
        a: The first list, without repeats.
        b: The second list, without repeats.
        output: Room for as many indices as the shorter list has.
        stream: Where to compute, answering on the host.

    Returns:
        How many indices landed.

    Raises:
        `UNEXPECTED_DIMENSIONS` when the room is shorter than the shorter list.
    """
    _require(len(output) >= min(len(a), len(b)), "nk_sparse_intersect")
    var count = Int(0)
    _check(
        stream.library()
        .symbols()
        .sparse_intersect.kernel[ScalarKind.of[dtype]()]()(
            _input(a),
            _input(b),
            len(a),
            len(b),
            _optional_output(output),
            _slot(count),
            stream.capabilities(),
            stream.handle(),
        ),
        "nk_sparse_intersect",
    )
    return count


def sparse_dot[
    a_origin: ImmOrigin, b_origin: ImmOrigin, a_weights_origin: ImmOrigin, b_weights_origin: ImmOrigin, //
](
    a: Span[UInt32, a_origin],
    b: Span[UInt32, b_origin],
    a_weights: Span[Float32, a_weights_origin],
    b_weights: Span[Float32, b_weights_origin],
    stream: CPUStream,
) raises Error -> Float64:
    """Adds up the products of the weights at shared indices. Calls `nk_sparse_dot_u32f32_best`.

    Parameters:
        a_origin: Where the first indices live, inferred.
        b_origin: Where the second indices live, inferred.
        a_weights_origin: Where the first weights live, inferred.
        b_weights_origin: Where the second weights live, inferred.

    Args:
        a: The first ascending indices, without repeats.
        b: The second ascending indices, without repeats.
        a_weights: One weight per index of `a`.
        b_weights: One weight per index of `b`.
        stream: Where to compute, answering on the host.

    Returns:
        The product.

    Raises:
        `UNEXPECTED_DIMENSIONS` when a side has more or fewer weights than indices.
    """
    _require(len(a) == len(a_weights) and len(b) == len(b_weights), "nk_sparse_dot")
    var product = Float64(0)
    _check(
        stream.library()
        .symbols()
        .sparse_dot_u32f32(
            _input(a),
            _input(b),
            _input(a_weights),
            _input(b_weights),
            len(a),
            len(b),
            _output_slot(product),
            stream.capabilities(),
            stream.handle(),
        ),
        "nk_sparse_dot",
    )
    return product


def sparse_dot[
    a_origin: ImmOrigin, b_origin: ImmOrigin, a_weights_origin: ImmOrigin, b_weights_origin: ImmOrigin, //
](
    a: Span[UInt16, a_origin],
    b: Span[UInt16, b_origin],
    a_weights: Span[BFloat16, a_weights_origin],
    b_weights: Span[BFloat16, b_weights_origin],
    stream: CPUStream,
) raises Error -> Float32:
    """Adds up the products of the weights at shared indices. Calls `nk_sparse_dot_u16bf16_best`.

    Parameters:
        a_origin: Where the first indices live, inferred.
        b_origin: Where the second indices live, inferred.
        a_weights_origin: Where the first weights live, inferred.
        b_weights_origin: Where the second weights live, inferred.

    Args:
        a: The first ascending indices, without repeats.
        b: The second ascending indices, without repeats.
        a_weights: One weight per index of `a`.
        b_weights: One weight per index of `b`.
        stream: Where to compute, answering on the host.

    Returns:
        The product.

    Raises:
        `UNEXPECTED_DIMENSIONS` when a side has more or fewer weights than indices.
    """
    _require(len(a) == len(a_weights) and len(b) == len(b_weights), "nk_sparse_dot")
    var product = Float32(0)
    _check(
        stream.library()
        .symbols()
        .sparse_dot_u16bf16(
            _input(a),
            _input(b),
            _input(a_weights),
            _input(b_weights),
            len(a),
            len(b),
            _output_slot(product),
            stream.capabilities(),
            stream.handle(),
        ),
        "nk_sparse_dot",
    )
    return product
