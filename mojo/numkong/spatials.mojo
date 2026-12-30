"""Distances between every row of one matrix and every row of another, packed once.

File: mojo/numkong/spatials.mojo
Author: Ash Vardanian
Date: December 28, 2026
"""

from numkong.devices import Allocator, Stream, _require_packed
from numkong.dots import (
    DotsPackedMatrix,
    PackedKernel,
    PackedWorkspaceKernel,
    SymmetricKernel,
    SymmetricWorkspaceKernel,
)
from numkong.library import KernelName
from numkong.types import (
    Error,
    MatrixSpan,
    ScalarKind,
    Workspace,
    widened_output,
    _ReadableMatrix,
    _check,
    _input,
    _output,
    _require,
    _slot,
)

comptime ANGULARS_PACKED_WORKSPACE_KERNELS: List[KernelName] = [
    KernelName(ScalarKind.F64, "nk_angulars_packed_workspace_f64_best"),
    KernelName(ScalarKind.F32, "nk_angulars_packed_workspace_f32_best"),
    KernelName(ScalarKind.BF16, "nk_angulars_packed_workspace_bf16_best"),
    KernelName(ScalarKind.F16, "nk_angulars_packed_workspace_f16_best"),
    KernelName(ScalarKind.E5M2, "nk_angulars_packed_workspace_e5m2_best"),
    KernelName(ScalarKind.E4M3, "nk_angulars_packed_workspace_e4m3_best"),
    KernelName(ScalarKind.E3M2, "nk_angulars_packed_workspace_e3m2_best"),
    KernelName(ScalarKind.E2M3, "nk_angulars_packed_workspace_e2m3_best"),
    KernelName(ScalarKind.E2M1X2, "nk_angulars_packed_workspace_e2m1_best"),
    KernelName(ScalarKind.NVFP4, "nk_angulars_packed_workspace_nvfp4_best"),
    KernelName(ScalarKind.MXFP8E5M2, "nk_angulars_packed_workspace_mxfp8e5m2_best"),
    KernelName(ScalarKind.MXFP8E4M3, "nk_angulars_packed_workspace_mxfp8e4m3_best"),
    KernelName(ScalarKind.MXFP6E3M2, "nk_angulars_packed_workspace_mxfp6e3m2_best"),
    KernelName(ScalarKind.MXFP6E2M3, "nk_angulars_packed_workspace_mxfp6e2m3_best"),
    KernelName(ScalarKind.MXFP4, "nk_angulars_packed_workspace_mxfp4_best"),
    KernelName(ScalarKind.I8, "nk_angulars_packed_workspace_i8_best"),
    KernelName(ScalarKind.U8, "nk_angulars_packed_workspace_u8_best"),
    KernelName(ScalarKind.I4X2, "nk_angulars_packed_workspace_i4_best"),
    KernelName(ScalarKind.U4X2, "nk_angulars_packed_workspace_u4_best"),
]
"""`nk_angulars_packed_workspace_*_best`."""

comptime ANGULARS_PACKED_KERNELS: List[KernelName] = [
    KernelName(ScalarKind.F64, "nk_angulars_packed_f64_best"),
    KernelName(ScalarKind.F32, "nk_angulars_packed_f32_best"),
    KernelName(ScalarKind.BF16, "nk_angulars_packed_bf16_best"),
    KernelName(ScalarKind.F16, "nk_angulars_packed_f16_best"),
    KernelName(ScalarKind.E5M2, "nk_angulars_packed_e5m2_best"),
    KernelName(ScalarKind.E4M3, "nk_angulars_packed_e4m3_best"),
    KernelName(ScalarKind.E3M2, "nk_angulars_packed_e3m2_best"),
    KernelName(ScalarKind.E2M3, "nk_angulars_packed_e2m3_best"),
    KernelName(ScalarKind.E2M1X2, "nk_angulars_packed_e2m1_best"),
    KernelName(ScalarKind.NVFP4, "nk_angulars_packed_nvfp4_best"),
    KernelName(ScalarKind.MXFP8E5M2, "nk_angulars_packed_mxfp8e5m2_best"),
    KernelName(ScalarKind.MXFP8E4M3, "nk_angulars_packed_mxfp8e4m3_best"),
    KernelName(ScalarKind.MXFP6E3M2, "nk_angulars_packed_mxfp6e3m2_best"),
    KernelName(ScalarKind.MXFP6E2M3, "nk_angulars_packed_mxfp6e2m3_best"),
    KernelName(ScalarKind.MXFP4, "nk_angulars_packed_mxfp4_best"),
    KernelName(ScalarKind.I8, "nk_angulars_packed_i8_best"),
    KernelName(ScalarKind.U8, "nk_angulars_packed_u8_best"),
    KernelName(ScalarKind.I4X2, "nk_angulars_packed_i4_best"),
    KernelName(ScalarKind.U4X2, "nk_angulars_packed_u4_best"),
]
"""`nk_angulars_packed_*_best`."""

comptime ANGULARS_SYMMETRIC_WORKSPACE_KERNELS: List[KernelName] = [
    KernelName(ScalarKind.F64, "nk_angulars_symmetric_workspace_f64_best"),
    KernelName(ScalarKind.F32, "nk_angulars_symmetric_workspace_f32_best"),
    KernelName(ScalarKind.BF16, "nk_angulars_symmetric_workspace_bf16_best"),
    KernelName(ScalarKind.F16, "nk_angulars_symmetric_workspace_f16_best"),
    KernelName(ScalarKind.E5M2, "nk_angulars_symmetric_workspace_e5m2_best"),
    KernelName(ScalarKind.E4M3, "nk_angulars_symmetric_workspace_e4m3_best"),
    KernelName(ScalarKind.E3M2, "nk_angulars_symmetric_workspace_e3m2_best"),
    KernelName(ScalarKind.E2M3, "nk_angulars_symmetric_workspace_e2m3_best"),
    KernelName(ScalarKind.E2M1X2, "nk_angulars_symmetric_workspace_e2m1_best"),
    KernelName(ScalarKind.NVFP4, "nk_angulars_symmetric_workspace_nvfp4_best"),
    KernelName(ScalarKind.MXFP8E5M2, "nk_angulars_symmetric_workspace_mxfp8e5m2_best"),
    KernelName(ScalarKind.MXFP8E4M3, "nk_angulars_symmetric_workspace_mxfp8e4m3_best"),
    KernelName(ScalarKind.MXFP6E3M2, "nk_angulars_symmetric_workspace_mxfp6e3m2_best"),
    KernelName(ScalarKind.MXFP6E2M3, "nk_angulars_symmetric_workspace_mxfp6e2m3_best"),
    KernelName(ScalarKind.MXFP4, "nk_angulars_symmetric_workspace_mxfp4_best"),
    KernelName(ScalarKind.I8, "nk_angulars_symmetric_workspace_i8_best"),
    KernelName(ScalarKind.U8, "nk_angulars_symmetric_workspace_u8_best"),
    KernelName(ScalarKind.I4X2, "nk_angulars_symmetric_workspace_i4_best"),
    KernelName(ScalarKind.U4X2, "nk_angulars_symmetric_workspace_u4_best"),
]
"""`nk_angulars_symmetric_workspace_*_best`."""

comptime ANGULARS_SYMMETRIC_KERNELS: List[KernelName] = [
    KernelName(ScalarKind.F64, "nk_angulars_symmetric_f64_best"),
    KernelName(ScalarKind.F32, "nk_angulars_symmetric_f32_best"),
    KernelName(ScalarKind.BF16, "nk_angulars_symmetric_bf16_best"),
    KernelName(ScalarKind.F16, "nk_angulars_symmetric_f16_best"),
    KernelName(ScalarKind.E5M2, "nk_angulars_symmetric_e5m2_best"),
    KernelName(ScalarKind.E4M3, "nk_angulars_symmetric_e4m3_best"),
    KernelName(ScalarKind.E3M2, "nk_angulars_symmetric_e3m2_best"),
    KernelName(ScalarKind.E2M3, "nk_angulars_symmetric_e2m3_best"),
    KernelName(ScalarKind.E2M1X2, "nk_angulars_symmetric_e2m1_best"),
    KernelName(ScalarKind.NVFP4, "nk_angulars_symmetric_nvfp4_best"),
    KernelName(ScalarKind.MXFP8E5M2, "nk_angulars_symmetric_mxfp8e5m2_best"),
    KernelName(ScalarKind.MXFP8E4M3, "nk_angulars_symmetric_mxfp8e4m3_best"),
    KernelName(ScalarKind.MXFP6E3M2, "nk_angulars_symmetric_mxfp6e3m2_best"),
    KernelName(ScalarKind.MXFP6E2M3, "nk_angulars_symmetric_mxfp6e2m3_best"),
    KernelName(ScalarKind.MXFP4, "nk_angulars_symmetric_mxfp4_best"),
    KernelName(ScalarKind.I8, "nk_angulars_symmetric_i8_best"),
    KernelName(ScalarKind.U8, "nk_angulars_symmetric_u8_best"),
    KernelName(ScalarKind.I4X2, "nk_angulars_symmetric_i4_best"),
    KernelName(ScalarKind.U4X2, "nk_angulars_symmetric_u4_best"),
]
"""`nk_angulars_symmetric_*_best`."""

comptime EUCLIDEANS_PACKED_WORKSPACE_KERNELS: List[KernelName] = [
    KernelName(ScalarKind.F64, "nk_euclideans_packed_workspace_f64_best"),
    KernelName(ScalarKind.F32, "nk_euclideans_packed_workspace_f32_best"),
    KernelName(ScalarKind.BF16, "nk_euclideans_packed_workspace_bf16_best"),
    KernelName(ScalarKind.F16, "nk_euclideans_packed_workspace_f16_best"),
    KernelName(ScalarKind.E5M2, "nk_euclideans_packed_workspace_e5m2_best"),
    KernelName(ScalarKind.E4M3, "nk_euclideans_packed_workspace_e4m3_best"),
    KernelName(ScalarKind.E3M2, "nk_euclideans_packed_workspace_e3m2_best"),
    KernelName(ScalarKind.E2M3, "nk_euclideans_packed_workspace_e2m3_best"),
    KernelName(ScalarKind.E2M1X2, "nk_euclideans_packed_workspace_e2m1_best"),
    KernelName(ScalarKind.NVFP4, "nk_euclideans_packed_workspace_nvfp4_best"),
    KernelName(ScalarKind.MXFP8E5M2, "nk_euclideans_packed_workspace_mxfp8e5m2_best"),
    KernelName(ScalarKind.MXFP8E4M3, "nk_euclideans_packed_workspace_mxfp8e4m3_best"),
    KernelName(ScalarKind.MXFP6E3M2, "nk_euclideans_packed_workspace_mxfp6e3m2_best"),
    KernelName(ScalarKind.MXFP6E2M3, "nk_euclideans_packed_workspace_mxfp6e2m3_best"),
    KernelName(ScalarKind.MXFP4, "nk_euclideans_packed_workspace_mxfp4_best"),
    KernelName(ScalarKind.I8, "nk_euclideans_packed_workspace_i8_best"),
    KernelName(ScalarKind.U8, "nk_euclideans_packed_workspace_u8_best"),
    KernelName(ScalarKind.I4X2, "nk_euclideans_packed_workspace_i4_best"),
    KernelName(ScalarKind.U4X2, "nk_euclideans_packed_workspace_u4_best"),
]
"""`nk_euclideans_packed_workspace_*_best`."""

comptime EUCLIDEANS_PACKED_KERNELS: List[KernelName] = [
    KernelName(ScalarKind.F64, "nk_euclideans_packed_f64_best"),
    KernelName(ScalarKind.F32, "nk_euclideans_packed_f32_best"),
    KernelName(ScalarKind.BF16, "nk_euclideans_packed_bf16_best"),
    KernelName(ScalarKind.F16, "nk_euclideans_packed_f16_best"),
    KernelName(ScalarKind.E5M2, "nk_euclideans_packed_e5m2_best"),
    KernelName(ScalarKind.E4M3, "nk_euclideans_packed_e4m3_best"),
    KernelName(ScalarKind.E3M2, "nk_euclideans_packed_e3m2_best"),
    KernelName(ScalarKind.E2M3, "nk_euclideans_packed_e2m3_best"),
    KernelName(ScalarKind.E2M1X2, "nk_euclideans_packed_e2m1_best"),
    KernelName(ScalarKind.NVFP4, "nk_euclideans_packed_nvfp4_best"),
    KernelName(ScalarKind.MXFP8E5M2, "nk_euclideans_packed_mxfp8e5m2_best"),
    KernelName(ScalarKind.MXFP8E4M3, "nk_euclideans_packed_mxfp8e4m3_best"),
    KernelName(ScalarKind.MXFP6E3M2, "nk_euclideans_packed_mxfp6e3m2_best"),
    KernelName(ScalarKind.MXFP6E2M3, "nk_euclideans_packed_mxfp6e2m3_best"),
    KernelName(ScalarKind.MXFP4, "nk_euclideans_packed_mxfp4_best"),
    KernelName(ScalarKind.I8, "nk_euclideans_packed_i8_best"),
    KernelName(ScalarKind.U8, "nk_euclideans_packed_u8_best"),
    KernelName(ScalarKind.I4X2, "nk_euclideans_packed_i4_best"),
    KernelName(ScalarKind.U4X2, "nk_euclideans_packed_u4_best"),
]
"""`nk_euclideans_packed_*_best`."""

comptime EUCLIDEANS_SYMMETRIC_WORKSPACE_KERNELS: List[KernelName] = [
    KernelName(ScalarKind.F64, "nk_euclideans_symmetric_workspace_f64_best"),
    KernelName(ScalarKind.F32, "nk_euclideans_symmetric_workspace_f32_best"),
    KernelName(ScalarKind.BF16, "nk_euclideans_symmetric_workspace_bf16_best"),
    KernelName(ScalarKind.F16, "nk_euclideans_symmetric_workspace_f16_best"),
    KernelName(ScalarKind.E5M2, "nk_euclideans_symmetric_workspace_e5m2_best"),
    KernelName(ScalarKind.E4M3, "nk_euclideans_symmetric_workspace_e4m3_best"),
    KernelName(ScalarKind.E3M2, "nk_euclideans_symmetric_workspace_e3m2_best"),
    KernelName(ScalarKind.E2M3, "nk_euclideans_symmetric_workspace_e2m3_best"),
    KernelName(ScalarKind.E2M1X2, "nk_euclideans_symmetric_workspace_e2m1_best"),
    KernelName(ScalarKind.NVFP4, "nk_euclideans_symmetric_workspace_nvfp4_best"),
    KernelName(ScalarKind.MXFP8E5M2, "nk_euclideans_symmetric_workspace_mxfp8e5m2_best"),
    KernelName(ScalarKind.MXFP8E4M3, "nk_euclideans_symmetric_workspace_mxfp8e4m3_best"),
    KernelName(ScalarKind.MXFP6E3M2, "nk_euclideans_symmetric_workspace_mxfp6e3m2_best"),
    KernelName(ScalarKind.MXFP6E2M3, "nk_euclideans_symmetric_workspace_mxfp6e2m3_best"),
    KernelName(ScalarKind.MXFP4, "nk_euclideans_symmetric_workspace_mxfp4_best"),
    KernelName(ScalarKind.I8, "nk_euclideans_symmetric_workspace_i8_best"),
    KernelName(ScalarKind.U8, "nk_euclideans_symmetric_workspace_u8_best"),
    KernelName(ScalarKind.I4X2, "nk_euclideans_symmetric_workspace_i4_best"),
    KernelName(ScalarKind.U4X2, "nk_euclideans_symmetric_workspace_u4_best"),
]
"""`nk_euclideans_symmetric_workspace_*_best`."""

comptime EUCLIDEANS_SYMMETRIC_KERNELS: List[KernelName] = [
    KernelName(ScalarKind.F64, "nk_euclideans_symmetric_f64_best"),
    KernelName(ScalarKind.F32, "nk_euclideans_symmetric_f32_best"),
    KernelName(ScalarKind.BF16, "nk_euclideans_symmetric_bf16_best"),
    KernelName(ScalarKind.F16, "nk_euclideans_symmetric_f16_best"),
    KernelName(ScalarKind.E5M2, "nk_euclideans_symmetric_e5m2_best"),
    KernelName(ScalarKind.E4M3, "nk_euclideans_symmetric_e4m3_best"),
    KernelName(ScalarKind.E3M2, "nk_euclideans_symmetric_e3m2_best"),
    KernelName(ScalarKind.E2M3, "nk_euclideans_symmetric_e2m3_best"),
    KernelName(ScalarKind.E2M1X2, "nk_euclideans_symmetric_e2m1_best"),
    KernelName(ScalarKind.NVFP4, "nk_euclideans_symmetric_nvfp4_best"),
    KernelName(ScalarKind.MXFP8E5M2, "nk_euclideans_symmetric_mxfp8e5m2_best"),
    KernelName(ScalarKind.MXFP8E4M3, "nk_euclideans_symmetric_mxfp8e4m3_best"),
    KernelName(ScalarKind.MXFP6E3M2, "nk_euclideans_symmetric_mxfp6e3m2_best"),
    KernelName(ScalarKind.MXFP6E2M3, "nk_euclideans_symmetric_mxfp6e2m3_best"),
    KernelName(ScalarKind.MXFP4, "nk_euclideans_symmetric_mxfp4_best"),
    KernelName(ScalarKind.I8, "nk_euclideans_symmetric_i8_best"),
    KernelName(ScalarKind.U8, "nk_euclideans_symmetric_u8_best"),
    KernelName(ScalarKind.I4X2, "nk_euclideans_symmetric_i4_best"),
    KernelName(ScalarKind.U4X2, "nk_euclideans_symmetric_u4_best"),
]
"""`nk_euclideans_symmetric_*_best`."""


def angulars_packed_workspace[
    kind: ScalarKind
](rows: Int, columns: Int, depth: Int, stream: Stream[_]) raises Error -> Workspace:
    """Sizes the scratch of `angulars_packed`. Calls `nk_angulars_packed_workspace_*_best`.

    Parameters:
        kind: The kind of the inputs.

    Args:
        rows: The rows to multiply.
        columns: The packed rows.
        depth: The dimensions of each.
        stream: Where the call will compute.

    Returns:
        The bytes the call takes; all zero when it takes none.
    """
    var workspace = Workspace()
    _check(
        stream.library()
        .symbols()
        .angulars_packed_workspace.kernel[kind]()(
            rows, columns, depth, _slot(workspace), stream.capabilities(), stream.handle()
        ),
        "nk_angulars_packed_workspace",
    )
    return workspace


def angulars_packed[
    Rows: _ReadableMatrix, kind: ScalarKind, A: Allocator, result_kind: ScalarKind, workspace_origin: MutOrigin, //
](
    a: Rows,
    packed: DotsPackedMatrix[kind, A],
    results: MatrixSpan[result_kind, _],
    workspace: Span[UInt8, workspace_origin],
    stream: Stream[A.vendor],
) raises Error:
    """Measures one minus the cosine of every row and every packed row. Calls `nk_angulars_packed_*_best`.

    Parameters:
        Rows: A plain or block-scaled view, inferred.
        kind: The kind of the inputs, inferred.
        A: Where the pack lives, inferred.
        result_kind: The kind of the results, inferred.
        workspace_origin: Where the scratch lives, inferred.

    Args:
        a: The rows, of the pack's depth.
        packed: The columns, packed by `assign`.
        results: One row per row of `a`, and one column per packed row.
        workspace: Scratch as `angulars_packed_workspace` sizes it, aligned as every allocator here aligns.
        stream: Where to compute.

    Raises:
        `UNEXPECTED_DIMENSIONS` when the shapes disagree.
        `MISSING_KERNEL` for a pack made for other capabilities.
    """
    comptime assert Rows.stored == kind, "the rows and the pack hold different kinds"
    comptime assert result_kind == ScalarKind.of[widened_output(kind)](), "the results are of another kind"
    var shape = a._shape()
    _require_packed(packed._storage, stream, "nk_angulars_packed")
    _require(shape.rows == results.rows, "nk_angulars_packed")
    _check(
        stream.library()
        .symbols()
        .angulars_packed.kernel[kind]()(
            a._address(),
            _input(packed._storage.device_span()),
            results._output(),
            shape.rows,
            results.columns,
            shape.columns,
            shape.stride_bytes,
            results.stride_bytes,
            _output(workspace),
            len(workspace),
            stream.capabilities(),
            stream.handle(),
        ),
        "nk_angulars_packed",
    )


def angulars_symmetric_workspace[
    kind: ScalarKind
](count: Int, depth: Int, stream: Stream[_], *, rows_begin: Int = 0, rows_end: Int = Int.max) raises Error -> Workspace:
    """Sizes the scratch of `angulars_symmetric`. Calls `nk_angulars_symmetric_workspace_*_best`.

    Parameters:
        kind: The kind of the inputs.

    Args:
        count: The number of vectors.
        depth: The dimensions of each.
        stream: Where the call will compute.
        rows_begin: The first row to write.
        rows_end: The row after the last, clamped to the rows there are.

    Returns:
        The bytes the call takes; all zero when it takes none.
    """
    var workspace = Workspace()
    _check(
        stream.library()
        .symbols()
        .angulars_symmetric_workspace.kernel[kind]()(
            count, depth, rows_begin, rows_end, _slot(workspace), stream.capabilities(), stream.handle()
        ),
        "nk_angulars_symmetric_workspace",
    )
    return workspace


def angulars_symmetric[
    Vectors: _ReadableMatrix, result_kind: ScalarKind, workspace_origin: MutOrigin, //
](
    vectors: Vectors,
    results: MatrixSpan[result_kind, _],
    workspace: Span[UInt8, workspace_origin],
    stream: Stream[_],
    *,
    rows_begin: Int = 0,
    rows_end: Int = Int.max,
) raises Error:
    """Measures one minus the cosine of every two vectors.

    Writes the diagonal and what is right of it in some rows. Calls `nk_angulars_symmetric_*_best`.

    Parameters:
        Vectors: A plain or block-scaled view, inferred.
        result_kind: The kind of the results, inferred.
        workspace_origin: Where the scratch lives, inferred.

    Args:
        vectors: The vectors.
        results: A square matrix over them, whole even when only some rows are written.
        workspace: Scratch as `angulars_symmetric_workspace` sizes it, aligned as every allocator here aligns.
        stream: Where to compute.
        rows_begin: The first row to write.
        rows_end: The row after the last, clamped to the rows there are.

    Raises:
        `UNEXPECTED_DIMENSIONS` when the shapes disagree.
    """
    comptime kind = Vectors.stored
    comptime assert result_kind == ScalarKind.of[widened_output(kind)](), "the results are of another kind"
    var shape = vectors._shape()
    _require(results.rows == shape.rows and results.columns == shape.rows, "nk_angulars_symmetric")
    _check(
        stream.library()
        .symbols()
        .angulars_symmetric.kernel[kind]()(
            vectors._address(),
            shape.rows,
            shape.columns,
            shape.stride_bytes,
            results._output(),
            results.stride_bytes,
            rows_begin,
            rows_end,
            _output(workspace),
            len(workspace),
            stream.capabilities(),
            stream.handle(),
        ),
        "nk_angulars_symmetric",
    )


def euclideans_packed_workspace[
    kind: ScalarKind
](rows: Int, columns: Int, depth: Int, stream: Stream[_]) raises Error -> Workspace:
    """Sizes the scratch of `euclideans_packed`. Calls `nk_euclideans_packed_workspace_*_best`.

    Parameters:
        kind: The kind of the inputs.

    Args:
        rows: The rows to multiply.
        columns: The packed rows.
        depth: The dimensions of each.
        stream: Where the call will compute.

    Returns:
        The bytes the call takes; all zero when it takes none.
    """
    var workspace = Workspace()
    _check(
        stream.library()
        .symbols()
        .euclideans_packed_workspace.kernel[kind]()(
            rows, columns, depth, _slot(workspace), stream.capabilities(), stream.handle()
        ),
        "nk_euclideans_packed_workspace",
    )
    return workspace


def euclideans_packed[
    Rows: _ReadableMatrix, kind: ScalarKind, A: Allocator, result_kind: ScalarKind, workspace_origin: MutOrigin, //
](
    a: Rows,
    packed: DotsPackedMatrix[kind, A],
    results: MatrixSpan[result_kind, _],
    workspace: Span[UInt8, workspace_origin],
    stream: Stream[A.vendor],
) raises Error:
    """Measures the distance from every row to every packed row. Calls `nk_euclideans_packed_*_best`.

    Parameters:
        Rows: A plain or block-scaled view, inferred.
        kind: The kind of the inputs, inferred.
        A: Where the pack lives, inferred.
        result_kind: The kind of the results, inferred.
        workspace_origin: Where the scratch lives, inferred.

    Args:
        a: The rows, of the pack's depth.
        packed: The columns, packed by `assign`.
        results: One row per row of `a`, and one column per packed row.
        workspace: Scratch as `euclideans_packed_workspace` sizes it, aligned as every allocator here aligns.
        stream: Where to compute.

    Raises:
        `UNEXPECTED_DIMENSIONS` when the shapes disagree.
        `MISSING_KERNEL` for a pack made for other capabilities.
    """
    comptime assert Rows.stored == kind, "the rows and the pack hold different kinds"
    comptime assert result_kind == ScalarKind.of[widened_output(kind)](), "the results are of another kind"
    var shape = a._shape()
    _require_packed(packed._storage, stream, "nk_euclideans_packed")
    _require(shape.rows == results.rows, "nk_euclideans_packed")
    _check(
        stream.library()
        .symbols()
        .euclideans_packed.kernel[kind]()(
            a._address(),
            _input(packed._storage.device_span()),
            results._output(),
            shape.rows,
            results.columns,
            shape.columns,
            shape.stride_bytes,
            results.stride_bytes,
            _output(workspace),
            len(workspace),
            stream.capabilities(),
            stream.handle(),
        ),
        "nk_euclideans_packed",
    )


def euclideans_symmetric_workspace[
    kind: ScalarKind
](count: Int, depth: Int, stream: Stream[_], *, rows_begin: Int = 0, rows_end: Int = Int.max) raises Error -> Workspace:
    """Sizes the scratch of `euclideans_symmetric`. Calls `nk_euclideans_symmetric_workspace_*_best`.

    Parameters:
        kind: The kind of the inputs.

    Args:
        count: The number of vectors.
        depth: The dimensions of each.
        stream: Where the call will compute.
        rows_begin: The first row to write.
        rows_end: The row after the last, clamped to the rows there are.

    Returns:
        The bytes the call takes; all zero when it takes none.
    """
    var workspace = Workspace()
    _check(
        stream.library()
        .symbols()
        .euclideans_symmetric_workspace.kernel[kind]()(
            count, depth, rows_begin, rows_end, _slot(workspace), stream.capabilities(), stream.handle()
        ),
        "nk_euclideans_symmetric_workspace",
    )
    return workspace


def euclideans_symmetric[
    Vectors: _ReadableMatrix, result_kind: ScalarKind, workspace_origin: MutOrigin, //
](
    vectors: Vectors,
    results: MatrixSpan[result_kind, _],
    workspace: Span[UInt8, workspace_origin],
    stream: Stream[_],
    *,
    rows_begin: Int = 0,
    rows_end: Int = Int.max,
) raises Error:
    """Measures the distance between every two vectors.

    Writes the diagonal and what is right of it in some rows. Calls `nk_euclideans_symmetric_*_best`.

    Parameters:
        Vectors: A plain or block-scaled view, inferred.
        result_kind: The kind of the results, inferred.
        workspace_origin: Where the scratch lives, inferred.

    Args:
        vectors: The vectors.
        results: A square matrix over them, whole even when only some rows are written.
        workspace: Scratch as `euclideans_symmetric_workspace` sizes it, aligned as every allocator here aligns.
        stream: Where to compute.
        rows_begin: The first row to write.
        rows_end: The row after the last, clamped to the rows there are.

    Raises:
        `UNEXPECTED_DIMENSIONS` when the shapes disagree.
    """
    comptime kind = Vectors.stored
    comptime assert result_kind == ScalarKind.of[widened_output(kind)](), "the results are of another kind"
    var shape = vectors._shape()
    _require(results.rows == shape.rows and results.columns == shape.rows, "nk_euclideans_symmetric")
    _check(
        stream.library()
        .symbols()
        .euclideans_symmetric.kernel[kind]()(
            vectors._address(),
            shape.rows,
            shape.columns,
            shape.stride_bytes,
            results._output(),
            results.stride_bytes,
            rows_begin,
            rows_end,
            _output(workspace),
            len(workspace),
            stream.capabilities(),
            stream.handle(),
        ),
        "nk_euclideans_symmetric",
    )
