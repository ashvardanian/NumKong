"""Dot products of every row of one matrix with every row of another, packed once.

File: mojo/numkong/dots.mojo
Author: Ash Vardanian
Date: December 28, 2026
"""

from std.ffi import c_int

from numkong.devices import Allocator, Stream, Vector, _require_packed
from numkong.library import KernelName
from numkong.types import (
    Capability,
    Error,
    Input,
    MatrixSpan,
    MatrixView,
    Output,
    ScalarKind,
    Size,
    StreamHandle,
    Workspace,
    dot_output,
    _ReadableMatrix,
    _check,
    _input,
    _output,
    _require,
    _slot,
)

# region Signatures

comptime DotsPackSizeKernel = def(Size, Size, Pointer[Workspace, MutAnyOrigin], Capability) thin abi("C") -> c_int
"""The rows, their depth, and the size of their pack as its device part."""

comptime DotsPackedShapeKernel = def(
    Input, Pointer[Size, MutAnyOrigin], Pointer[Size, MutAnyOrigin], Capability, StreamHandle
) thin abi("C") -> c_int
"""A pack, its rows, and their depth."""

comptime DotsPackKernel = def(Input, Size, Size, Size, Output, Size, Size, Capability, StreamHandle) thin abi(
    "C"
) -> c_int
"""The rows, their count, depth and stride, the pack, and the range of rows to pack."""

comptime PackedWorkspaceKernel = def(
    Size, Size, Size, Pointer[Workspace, MutAnyOrigin], Capability, StreamHandle
) thin abi("C") -> c_int
"""The rows, the packed rows, their depth, and the scratch they take."""

comptime PackedKernel = def(
    Input,
    Input,
    Output,
    Size,
    Size,
    Size,
    Size,
    Size,
    Output,
    Size,
    Capability,
    StreamHandle,
) thin abi("C") -> c_int
"""The rows, the pack, the results, the shape, both strides, and the scratch with its bytes."""

comptime SymmetricWorkspaceKernel = def(
    Size, Size, Size, Size, Pointer[Workspace, MutAnyOrigin], Capability, StreamHandle
) thin abi("C") -> c_int
"""The vectors, their depth, the range of rows, and the scratch they take."""

comptime SymmetricKernel = def(
    Input,
    Size,
    Size,
    Size,
    Output,
    Size,
    Size,
    Size,
    Output,
    Size,
    Capability,
    StreamHandle,
) thin abi("C") -> c_int
"""The vectors, their count, depth and stride, the results and their stride, the range of rows, and the scratch."""

comptime DotsPackedGradientsKernel = def(
    Input,
    Input,
    Output,
    Size,
    Size,
    Size,
    Size,
    Size,
    Size,
    Output,
    Size,
    Capability,
    StreamHandle,
) thin abi("C") -> c_int
"""The products' gradient, the rows, the packed side's gradient, the shape, three strides, and the scratch."""

# endregion Signatures

comptime DOTS_PACK_SIZE_KERNELS: List[KernelName] = [
    KernelName(ScalarKind.F64, "nk_dots_pack_size_f64_best"),
    KernelName(ScalarKind.F32, "nk_dots_pack_size_f32_best"),
    KernelName(ScalarKind.BF16, "nk_dots_pack_size_bf16_best"),
    KernelName(ScalarKind.F16, "nk_dots_pack_size_f16_best"),
    KernelName(ScalarKind.E5M2, "nk_dots_pack_size_e5m2_best"),
    KernelName(ScalarKind.E4M3, "nk_dots_pack_size_e4m3_best"),
    KernelName(ScalarKind.E3M2, "nk_dots_pack_size_e3m2_best"),
    KernelName(ScalarKind.E2M3, "nk_dots_pack_size_e2m3_best"),
    KernelName(ScalarKind.E2M1X2, "nk_dots_pack_size_e2m1_best"),
    KernelName(ScalarKind.NVFP4, "nk_dots_pack_size_nvfp4_best"),
    KernelName(ScalarKind.MXFP8E5M2, "nk_dots_pack_size_mxfp8e5m2_best"),
    KernelName(ScalarKind.MXFP8E4M3, "nk_dots_pack_size_mxfp8e4m3_best"),
    KernelName(ScalarKind.MXFP6E3M2, "nk_dots_pack_size_mxfp6e3m2_best"),
    KernelName(ScalarKind.MXFP6E2M3, "nk_dots_pack_size_mxfp6e2m3_best"),
    KernelName(ScalarKind.MXFP4, "nk_dots_pack_size_mxfp4_best"),
    KernelName(ScalarKind.I8, "nk_dots_pack_size_i8_best"),
    KernelName(ScalarKind.U8, "nk_dots_pack_size_u8_best"),
    KernelName(ScalarKind.I4X2, "nk_dots_pack_size_i4_best"),
    KernelName(ScalarKind.U4X2, "nk_dots_pack_size_u4_best"),
    KernelName(ScalarKind.U1X8, "nk_dots_pack_size_u1_best"),
]
"""`nk_dots_pack_size_*_best`."""

comptime DOTS_PACKED_SHAPE_KERNELS: List[KernelName] = [
    KernelName(ScalarKind.F64, "nk_dots_packed_shape_f64_best"),
    KernelName(ScalarKind.F32, "nk_dots_packed_shape_f32_best"),
    KernelName(ScalarKind.BF16, "nk_dots_packed_shape_bf16_best"),
    KernelName(ScalarKind.F16, "nk_dots_packed_shape_f16_best"),
    KernelName(ScalarKind.E5M2, "nk_dots_packed_shape_e5m2_best"),
    KernelName(ScalarKind.E4M3, "nk_dots_packed_shape_e4m3_best"),
    KernelName(ScalarKind.E3M2, "nk_dots_packed_shape_e3m2_best"),
    KernelName(ScalarKind.E2M3, "nk_dots_packed_shape_e2m3_best"),
    KernelName(ScalarKind.E2M1X2, "nk_dots_packed_shape_e2m1_best"),
    KernelName(ScalarKind.NVFP4, "nk_dots_packed_shape_nvfp4_best"),
    KernelName(ScalarKind.MXFP8E5M2, "nk_dots_packed_shape_mxfp8e5m2_best"),
    KernelName(ScalarKind.MXFP8E4M3, "nk_dots_packed_shape_mxfp8e4m3_best"),
    KernelName(ScalarKind.MXFP6E3M2, "nk_dots_packed_shape_mxfp6e3m2_best"),
    KernelName(ScalarKind.MXFP6E2M3, "nk_dots_packed_shape_mxfp6e2m3_best"),
    KernelName(ScalarKind.MXFP4, "nk_dots_packed_shape_mxfp4_best"),
    KernelName(ScalarKind.I8, "nk_dots_packed_shape_i8_best"),
    KernelName(ScalarKind.U8, "nk_dots_packed_shape_u8_best"),
    KernelName(ScalarKind.I4X2, "nk_dots_packed_shape_i4_best"),
    KernelName(ScalarKind.U4X2, "nk_dots_packed_shape_u4_best"),
    KernelName(ScalarKind.U1X8, "nk_dots_packed_shape_u1_best"),
]
"""`nk_dots_packed_shape_*_best`."""

comptime DOTS_PACK_KERNELS: List[KernelName] = [
    KernelName(ScalarKind.F64, "nk_dots_pack_f64_best"),
    KernelName(ScalarKind.F32, "nk_dots_pack_f32_best"),
    KernelName(ScalarKind.BF16, "nk_dots_pack_bf16_best"),
    KernelName(ScalarKind.F16, "nk_dots_pack_f16_best"),
    KernelName(ScalarKind.E5M2, "nk_dots_pack_e5m2_best"),
    KernelName(ScalarKind.E4M3, "nk_dots_pack_e4m3_best"),
    KernelName(ScalarKind.E3M2, "nk_dots_pack_e3m2_best"),
    KernelName(ScalarKind.E2M3, "nk_dots_pack_e2m3_best"),
    KernelName(ScalarKind.E2M1X2, "nk_dots_pack_e2m1_best"),
    KernelName(ScalarKind.NVFP4, "nk_dots_pack_nvfp4_best"),
    KernelName(ScalarKind.MXFP8E5M2, "nk_dots_pack_mxfp8e5m2_best"),
    KernelName(ScalarKind.MXFP8E4M3, "nk_dots_pack_mxfp8e4m3_best"),
    KernelName(ScalarKind.MXFP6E3M2, "nk_dots_pack_mxfp6e3m2_best"),
    KernelName(ScalarKind.MXFP6E2M3, "nk_dots_pack_mxfp6e2m3_best"),
    KernelName(ScalarKind.MXFP4, "nk_dots_pack_mxfp4_best"),
    KernelName(ScalarKind.I8, "nk_dots_pack_i8_best"),
    KernelName(ScalarKind.U8, "nk_dots_pack_u8_best"),
    KernelName(ScalarKind.I4X2, "nk_dots_pack_i4_best"),
    KernelName(ScalarKind.U4X2, "nk_dots_pack_u4_best"),
    KernelName(ScalarKind.U1X8, "nk_dots_pack_u1_best"),
]
"""`nk_dots_pack_*_best`."""

comptime DOTS_PACK_TRANSPOSED_KERNELS: List[KernelName] = [
    KernelName(ScalarKind.F32, "nk_dots_pack_transposed_f32_best"),
    KernelName(ScalarKind.BF16, "nk_dots_pack_transposed_bf16_best"),
    KernelName(ScalarKind.F16, "nk_dots_pack_transposed_f16_best"),
]
"""`nk_dots_pack_transposed_*_best`."""

comptime DOTS_PACKED_WORKSPACE_KERNELS: List[KernelName] = [
    KernelName(ScalarKind.F64, "nk_dots_packed_workspace_f64_best"),
    KernelName(ScalarKind.F32, "nk_dots_packed_workspace_f32_best"),
    KernelName(ScalarKind.BF16, "nk_dots_packed_workspace_bf16_best"),
    KernelName(ScalarKind.F16, "nk_dots_packed_workspace_f16_best"),
    KernelName(ScalarKind.E5M2, "nk_dots_packed_workspace_e5m2_best"),
    KernelName(ScalarKind.E4M3, "nk_dots_packed_workspace_e4m3_best"),
    KernelName(ScalarKind.E3M2, "nk_dots_packed_workspace_e3m2_best"),
    KernelName(ScalarKind.E2M3, "nk_dots_packed_workspace_e2m3_best"),
    KernelName(ScalarKind.E2M1X2, "nk_dots_packed_workspace_e2m1_best"),
    KernelName(ScalarKind.NVFP4, "nk_dots_packed_workspace_nvfp4_best"),
    KernelName(ScalarKind.MXFP8E5M2, "nk_dots_packed_workspace_mxfp8e5m2_best"),
    KernelName(ScalarKind.MXFP8E4M3, "nk_dots_packed_workspace_mxfp8e4m3_best"),
    KernelName(ScalarKind.MXFP6E3M2, "nk_dots_packed_workspace_mxfp6e3m2_best"),
    KernelName(ScalarKind.MXFP6E2M3, "nk_dots_packed_workspace_mxfp6e2m3_best"),
    KernelName(ScalarKind.MXFP4, "nk_dots_packed_workspace_mxfp4_best"),
    KernelName(ScalarKind.I8, "nk_dots_packed_workspace_i8_best"),
    KernelName(ScalarKind.U8, "nk_dots_packed_workspace_u8_best"),
    KernelName(ScalarKind.I4X2, "nk_dots_packed_workspace_i4_best"),
    KernelName(ScalarKind.U4X2, "nk_dots_packed_workspace_u4_best"),
    KernelName(ScalarKind.U1X8, "nk_dots_packed_workspace_u1_best"),
]
"""`nk_dots_packed_workspace_*_best`."""

comptime DOTS_PACKED_KERNELS: List[KernelName] = [
    KernelName(ScalarKind.F64, "nk_dots_packed_f64_best"),
    KernelName(ScalarKind.F32, "nk_dots_packed_f32_best"),
    KernelName(ScalarKind.BF16, "nk_dots_packed_bf16_best"),
    KernelName(ScalarKind.F16, "nk_dots_packed_f16_best"),
    KernelName(ScalarKind.E5M2, "nk_dots_packed_e5m2_best"),
    KernelName(ScalarKind.E4M3, "nk_dots_packed_e4m3_best"),
    KernelName(ScalarKind.E3M2, "nk_dots_packed_e3m2_best"),
    KernelName(ScalarKind.E2M3, "nk_dots_packed_e2m3_best"),
    KernelName(ScalarKind.E2M1X2, "nk_dots_packed_e2m1_best"),
    KernelName(ScalarKind.NVFP4, "nk_dots_packed_nvfp4_best"),
    KernelName(ScalarKind.MXFP8E5M2, "nk_dots_packed_mxfp8e5m2_best"),
    KernelName(ScalarKind.MXFP8E4M3, "nk_dots_packed_mxfp8e4m3_best"),
    KernelName(ScalarKind.MXFP6E3M2, "nk_dots_packed_mxfp6e3m2_best"),
    KernelName(ScalarKind.MXFP6E2M3, "nk_dots_packed_mxfp6e2m3_best"),
    KernelName(ScalarKind.MXFP4, "nk_dots_packed_mxfp4_best"),
    KernelName(ScalarKind.I8, "nk_dots_packed_i8_best"),
    KernelName(ScalarKind.U8, "nk_dots_packed_u8_best"),
    KernelName(ScalarKind.I4X2, "nk_dots_packed_i4_best"),
    KernelName(ScalarKind.U4X2, "nk_dots_packed_u4_best"),
    KernelName(ScalarKind.U1X8, "nk_dots_packed_u1_best"),
]
"""`nk_dots_packed_*_best`."""

comptime DOTS_PACKED_GRADIENTS_WORKSPACE_KERNELS: List[KernelName] = [
    KernelName(ScalarKind.BF16, "nk_dots_packed_gradients_workspace_bf16_best"),
    KernelName(ScalarKind.F16, "nk_dots_packed_gradients_workspace_f16_best"),
]
"""`nk_dots_packed_gradients_workspace_*_best`."""

comptime DOTS_PACKED_GRADIENTS_KERNELS: List[KernelName] = [
    KernelName(ScalarKind.BF16, "nk_dots_packed_gradients_bf16_best"),
    KernelName(ScalarKind.F16, "nk_dots_packed_gradients_f16_best"),
]
"""`nk_dots_packed_gradients_*_best`."""

comptime DOTS_SYMMETRIC_WORKSPACE_KERNELS: List[KernelName] = [
    KernelName(ScalarKind.F64, "nk_dots_symmetric_workspace_f64_best"),
    KernelName(ScalarKind.F32, "nk_dots_symmetric_workspace_f32_best"),
    KernelName(ScalarKind.BF16, "nk_dots_symmetric_workspace_bf16_best"),
    KernelName(ScalarKind.F16, "nk_dots_symmetric_workspace_f16_best"),
    KernelName(ScalarKind.E5M2, "nk_dots_symmetric_workspace_e5m2_best"),
    KernelName(ScalarKind.E4M3, "nk_dots_symmetric_workspace_e4m3_best"),
    KernelName(ScalarKind.E3M2, "nk_dots_symmetric_workspace_e3m2_best"),
    KernelName(ScalarKind.E2M3, "nk_dots_symmetric_workspace_e2m3_best"),
    KernelName(ScalarKind.E2M1X2, "nk_dots_symmetric_workspace_e2m1_best"),
    KernelName(ScalarKind.NVFP4, "nk_dots_symmetric_workspace_nvfp4_best"),
    KernelName(ScalarKind.MXFP8E5M2, "nk_dots_symmetric_workspace_mxfp8e5m2_best"),
    KernelName(ScalarKind.MXFP8E4M3, "nk_dots_symmetric_workspace_mxfp8e4m3_best"),
    KernelName(ScalarKind.MXFP6E3M2, "nk_dots_symmetric_workspace_mxfp6e3m2_best"),
    KernelName(ScalarKind.MXFP6E2M3, "nk_dots_symmetric_workspace_mxfp6e2m3_best"),
    KernelName(ScalarKind.MXFP4, "nk_dots_symmetric_workspace_mxfp4_best"),
    KernelName(ScalarKind.I8, "nk_dots_symmetric_workspace_i8_best"),
    KernelName(ScalarKind.U8, "nk_dots_symmetric_workspace_u8_best"),
    KernelName(ScalarKind.I4X2, "nk_dots_symmetric_workspace_i4_best"),
    KernelName(ScalarKind.U4X2, "nk_dots_symmetric_workspace_u4_best"),
    KernelName(ScalarKind.U1X8, "nk_dots_symmetric_workspace_u1_best"),
]
"""`nk_dots_symmetric_workspace_*_best`."""

comptime DOTS_SYMMETRIC_KERNELS: List[KernelName] = [
    KernelName(ScalarKind.F64, "nk_dots_symmetric_f64_best"),
    KernelName(ScalarKind.F32, "nk_dots_symmetric_f32_best"),
    KernelName(ScalarKind.BF16, "nk_dots_symmetric_bf16_best"),
    KernelName(ScalarKind.F16, "nk_dots_symmetric_f16_best"),
    KernelName(ScalarKind.E5M2, "nk_dots_symmetric_e5m2_best"),
    KernelName(ScalarKind.E4M3, "nk_dots_symmetric_e4m3_best"),
    KernelName(ScalarKind.E3M2, "nk_dots_symmetric_e3m2_best"),
    KernelName(ScalarKind.E2M3, "nk_dots_symmetric_e2m3_best"),
    KernelName(ScalarKind.E2M1X2, "nk_dots_symmetric_e2m1_best"),
    KernelName(ScalarKind.NVFP4, "nk_dots_symmetric_nvfp4_best"),
    KernelName(ScalarKind.MXFP8E5M2, "nk_dots_symmetric_mxfp8e5m2_best"),
    KernelName(ScalarKind.MXFP8E4M3, "nk_dots_symmetric_mxfp8e4m3_best"),
    KernelName(ScalarKind.MXFP6E3M2, "nk_dots_symmetric_mxfp6e3m2_best"),
    KernelName(ScalarKind.MXFP6E2M3, "nk_dots_symmetric_mxfp6e2m3_best"),
    KernelName(ScalarKind.MXFP4, "nk_dots_symmetric_mxfp4_best"),
    KernelName(ScalarKind.I8, "nk_dots_symmetric_i8_best"),
    KernelName(ScalarKind.U8, "nk_dots_symmetric_u8_best"),
    KernelName(ScalarKind.I4X2, "nk_dots_symmetric_i4_best"),
    KernelName(ScalarKind.U4X2, "nk_dots_symmetric_u4_best"),
    KernelName(ScalarKind.U1X8, "nk_dots_symmetric_u1_best"),
]
"""`nk_dots_symmetric_*_best`."""

# region Packs


struct DotsPackedMatrix[kind: ScalarKind, A: Allocator](Movable):
    """The right side of many-to-many products, packed in panels for the device of its allocator's stream.

    Parameters:
        kind: The kind of its elements.
        A: Where it lives.
    """

    var _storage: Vector[DType.uint8, Self.A]

    def __init__(out self, var allocator: Self.A):
        """A pack `assign` fills.

        Args:
            allocator: Where its bytes live.
        """
        self._storage = Vector[DType.uint8](allocator^)

    def __init__[
        Rows: _ReadableMatrix, //
    ](out self, b: Rows, var allocator: Self.A, stream: Stream[Self.A.vendor]) raises Error:
        """A pack of every row. Calls `nk_dots_pack_*_best`.

        Parameters:
            Rows: A plain or block-scaled view, inferred.

        Args:
            b: The rows, not needed once the stream is done.
            allocator: Where its bytes live.
            stream: Where the pack will be used.
        """
        self = Self(allocator^)
        self.assign(b, stream)

    def bytes(ref self) -> Span[UInt8, origin_of(self._storage)]:
        """The pack itself, to save or to send.

        Returns:
            Its bytes, for allocators whose memory the host reads.
        """
        return self._storage.span()

    def resize_uninitialized(mut self, bytes: Int) raises Error:
        """Makes room for the bytes of another pack, or for `assign` over ranges of rows.

        Args:
            bytes: The size of the pack.
        """
        self._storage.resize_uninitialized(bytes)

    def assign[Rows: _ReadableMatrix, //](mut self, b: Rows, stream: Stream[Self.A.vendor]) raises Error:
        """Packs every row, resizing the pack to fit. Calls `nk_dots_pack_*_best`.

        Parameters:
            Rows: A plain or block-scaled view, inferred.

        Args:
            b: The rows, not needed once the stream is done.
            stream: Where the pack will be used.
        """
        var shape = b._shape()
        self.resize_uninitialized(dots_pack_size[Self.kind](shape.rows, shape.columns, stream))
        try:
            self.assign(b, 0, shape.rows, stream)
        except error:
            self.resize_uninitialized(0)
            raise error

    def assign[
        Rows: _ReadableMatrix, //
    ](self, b: Rows, columns_begin: Int, columns_end: Int, stream: Stream[Self.A.vendor]) raises Error:
        """Packs some rows, as each thread does over a range of its own. Calls `nk_dots_pack_*_best`.

        Parameters:
            Rows: A plain or block-scaled view, inferred.

        Args:
            b: Every row of the pack, which is already of `dots_pack_size` bytes.
            columns_begin: The first row to pack.
            columns_end: The row after the last.
            stream: Where the pack will be used.
        """
        comptime assert Rows.stored == Self.kind, "the rows and the pack hold different kinds"
        var shape = b._shape()
        _require_packed(self._storage, stream, "nk_dots_pack")
        _require(0 <= columns_begin <= columns_end <= shape.rows, "nk_dots_pack")
        _check(
            stream.library()
            .symbols()
            .dots_pack.kernel[Self.kind]()(
                b._address(),
                shape.rows,
                shape.columns,
                shape.stride_bytes,
                _pack_output(self),
                columns_begin,
                columns_end,
                stream.capabilities(),
                stream.handle(),
            ),
            "nk_dots_pack",
        )

    def assign_transposed[
        stored: ScalarKind, //
    ](mut self, b: MatrixView[stored, _], stream: Stream[Self.A.vendor]) raises Error:
        """Packs every column instead of every row, resizing the pack to fit. Calls `nk_dots_pack_transposed_*_best`.

        Parameters:
            stored: The kind of the rows, inferred.

        Args:
            b: The matrix whose columns to pack, as many dimensions deep as it has rows.
            stream: Where the pack will be used.
        """
        comptime assert stored == Self.kind, "the rows and the pack hold different kinds"
        self.resize_uninitialized(dots_pack_size[Self.kind](b.columns, b.rows, stream))
        try:
            _require_packed(self._storage, stream, "nk_dots_pack_transposed")
            _check(
                stream.library()
                .symbols()
                .dots_pack_transposed.kernel[Self.kind]()(
                    b._address(),
                    b.columns,
                    b.rows,
                    b.stride_bytes,
                    _pack_output(self),
                    0,
                    b.columns,
                    stream.capabilities(),
                    stream.handle(),
                ),
                "nk_dots_pack_transposed",
            )
        except error:
            self.resize_uninitialized(0)
            raise error


@fieldwise_init
struct DotsPackedShape(ImplicitlyCopyable, TrivialRegisterPassable):
    """What a pack records about itself."""

    var columns: Int
    """The packed rows, which are the columns of the products."""
    var depth: Int
    """The dimensions of each."""


def dots_pack_size[kind: ScalarKind](columns: Int, depth: Int, stream: Stream[_]) raises Error -> Int:
    """Sizes the pack of a matrix. Calls `nk_dots_pack_size_*_best`.

    Parameters:
        kind: The kind of the elements.

    Args:
        columns: The rows to pack.
        depth: The dimensions of each.
        stream: Where the pack will be used.

    Returns:
        Its bytes.
    """
    var workspace = Workspace()
    _check(
        stream.library()
        .symbols()
        .dots_pack_size.kernel[kind]()(columns, depth, _slot(workspace), stream.capabilities()),
        "nk_dots_pack_size",
    )
    return workspace.device.fastest_bytes


def dots_packed_shape[
    kind: ScalarKind, A: Allocator, //
](packed: DotsPackedMatrix[kind, A], stream: Stream[A.vendor]) raises Error -> DotsPackedShape:
    """Reads the shape a pack records, waiting for a GPU stream. Calls `nk_dots_packed_shape_*_best`.

    Parameters:
        kind: The kind of the pack, inferred.
        A: Where the pack lives, inferred.

    Args:
        packed: The pack.
        stream: One of its vendor's.

    Returns:
        The shape.

    Raises:
        `UNEXPECTED_DIMENSIONS` before the first `assign`.
        `MISSING_KERNEL` for a pack made for other capabilities.
    """
    _require_packed(packed._storage, stream, "nk_dots_packed_shape")
    var columns = Int(0)
    var depth = Int(0)
    _check(
        stream.library()
        .symbols()
        .dots_packed_shape.kernel[kind]()(
            _input(packed._storage.device_span()), _slot(columns), _slot(depth), stream.capabilities(), stream.handle()
        ),
        "nk_dots_packed_shape",
    )
    return DotsPackedShape(Int(columns), Int(depth))


@inline(.always)
def _pack_output(packed: DotsPackedMatrix[_, _]) -> Output:
    """Threads pack disjoint ranges of one pack, so it is written through a shared reference."""
    return _input(packed._storage.device_span()).unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]()


# endregion Packs

# region Products


def dots_packed_workspace[
    kind: ScalarKind
](rows: Int, columns: Int, depth: Int, stream: Stream[_]) raises Error -> Workspace:
    """Sizes the scratch of `dots_packed`. Calls `nk_dots_packed_workspace_*_best`.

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
        .dots_packed_workspace.kernel[kind]()(
            rows, columns, depth, _slot(workspace), stream.capabilities(), stream.handle()
        ),
        "nk_dots_packed_workspace",
    )
    return workspace


def dots_packed[
    Rows: _ReadableMatrix, kind: ScalarKind, A: Allocator, result_kind: ScalarKind, workspace_origin: MutOrigin, //
](
    a: Rows,
    packed: DotsPackedMatrix[kind, A],
    results: MatrixSpan[result_kind, _],
    workspace: Span[UInt8, workspace_origin],
    stream: Stream[A.vendor],
) raises Error:
    """Multiplies every row by every packed row. Calls `nk_dots_packed_*_best`.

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
        workspace: Scratch as `dots_packed_workspace` sizes it, aligned as every allocator here aligns.
        stream: Where to compute.

    Raises:
        `UNEXPECTED_DIMENSIONS` when the shapes disagree.
        `MISSING_KERNEL` for a pack made for other capabilities.
    """
    comptime assert Rows.stored == kind, "the rows and the pack hold different kinds"
    comptime assert result_kind == ScalarKind.of[dot_output(kind)](), "the results are of another kind"
    var shape = a._shape()
    _require_packed(packed._storage, stream, "nk_dots_packed")
    _require(shape.rows == results.rows, "nk_dots_packed")
    _check(
        stream.library()
        .symbols()
        .dots_packed.kernel[kind]()(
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
        "nk_dots_packed",
    )


def dots_symmetric_workspace[
    kind: ScalarKind
](count: Int, depth: Int, stream: Stream[_], *, rows_begin: Int = 0, rows_end: Int = Int.max) raises Error -> Workspace:
    """Sizes the scratch of `dots_symmetric`. Calls `nk_dots_symmetric_workspace_*_best`.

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
        .dots_symmetric_workspace.kernel[kind]()(
            count, depth, rows_begin, rows_end, _slot(workspace), stream.capabilities(), stream.handle()
        ),
        "nk_dots_symmetric_workspace",
    )
    return workspace


def dots_symmetric[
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
    """Multiplies every vector by every other.

    Writes the diagonal and what is right of it in some rows. Calls `nk_dots_symmetric_*_best`.

    Parameters:
        Vectors: A plain or block-scaled view, inferred.
        result_kind: The kind of the results, inferred.
        workspace_origin: Where the scratch lives, inferred.

    Args:
        vectors: The vectors.
        results: A square matrix over them, whole even when only some rows are written.
        workspace: Scratch as `dots_symmetric_workspace` sizes it, aligned as every allocator here aligns.
        stream: Where to compute.
        rows_begin: The first row to write.
        rows_end: The row after the last, clamped to the rows there are.

    Raises:
        `UNEXPECTED_DIMENSIONS` when the shapes disagree.
    """
    comptime kind = Vectors.stored
    comptime assert result_kind == ScalarKind.of[dot_output(kind)](), "the results are of another kind"
    var shape = vectors._shape()
    _require(results.rows == shape.rows and results.columns == shape.rows, "nk_dots_symmetric")
    _check(
        stream.library()
        .symbols()
        .dots_symmetric.kernel[kind]()(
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
        "nk_dots_symmetric",
    )


def dots_packed_gradients_workspace[
    kind: ScalarKind
](rows: Int, columns: Int, depth: Int, stream: Stream[_]) raises Error -> Workspace:
    """Sizes the scratch of `dots_packed_gradients`. Calls `nk_dots_packed_gradients_workspace_*_best`.

    Parameters:
        kind: The kind of the inputs.

    Args:
        rows: The rows that were multiplied.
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
        .dots_packed_gradients_workspace.kernel[kind]()(
            rows, columns, depth, _slot(workspace), stream.capabilities(), stream.handle()
        ),
        "nk_dots_packed_gradients_workspace",
    )
    return workspace


def dots_packed_gradients[
    kind: ScalarKind, products_kind: ScalarKind, gradient_kind: ScalarKind, workspace_origin: MutOrigin, //
](
    products_gradient: MatrixView[products_kind, _],
    a: MatrixView[kind, _],
    b_gradient: MatrixSpan[gradient_kind, _],
    workspace: Span[UInt8, workspace_origin],
    stream: Stream[_],
) raises Error:
    """Writes the gradient of `dots_packed` in its packed side. Calls `nk_dots_packed_gradients_*_best`.

    Parameters:
        kind: The kind of the rows, inferred.
        products_kind: `F32`, inferred.
        gradient_kind: `F32`, inferred.
        workspace_origin: Where the scratch lives, inferred.

    Args:
        products_gradient: The gradient of the products, one row per row of `a`.
        a: The rows that were multiplied.
        b_gradient: One row per column of the products, of the depth of `a`.
        workspace: Scratch as `dots_packed_gradients_workspace` sizes it.
        stream: Where to compute.

    Raises:
        `UNEXPECTED_DIMENSIONS` when the shapes disagree.
    """
    comptime assert products_kind == ScalarKind.F32 and gradient_kind == ScalarKind.F32, "gradients are F32"
    _require(
        products_gradient.rows == a.rows
        and products_gradient.columns == b_gradient.rows
        and a.columns == b_gradient.columns,
        "nk_dots_packed_gradients",
    )
    _check(
        stream.library()
        .symbols()
        .dots_packed_gradients.kernel[kind]()(
            products_gradient._address(),
            a._address(),
            b_gradient._output(),
            a.rows,
            b_gradient.rows,
            a.columns,
            products_gradient.stride_bytes,
            a.stride_bytes,
            b_gradient.stride_bytes,
            _output(workspace),
            len(workspace),
            stream.capabilities(),
            stream.handle(),
        ),
        "nk_dots_packed_gradients",
    )


# endregion Products
