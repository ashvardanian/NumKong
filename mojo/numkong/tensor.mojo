"""Matrices that own their rows through an allocator, plain or block-scaled.

File: mojo/numkong/tensor.mojo
Author: Ash Vardanian
Date: December 28, 2026
"""

from std.sys.info import size_of

from numkong.devices import Allocator, Vector
from numkong.types import (
    BlockScaledMatrixSpan,
    BlockScaledMatrixView,
    Error,
    MatrixSpan,
    MatrixView,
    ScalarKind,
    _advanced,
    _require,
    _stores,
)


struct Matrix[kind: ScalarKind, A: Allocator](Movable):
    """Rows of a plain kind laid back to back, uninitialized until a verb or the caller writes them.

    Parameters:
        kind: The plain kind of its elements.
        A: Where they live.
    """

    var _storage: Vector[DType.uint8, Self.A]
    var rows: Int
    """The number of rows."""
    var columns: Int
    """The dimensions of each row."""

    def __init__(out self, var allocator: Self.A, rows: Int, columns: Int) raises Error:
        """Allocates rows, back to back.

        Args:
            allocator: Where they live.
            rows: The number of rows.
            columns: The dimensions of each row.

        Raises:
            `UNEXPECTED_DIMENSIONS` for negative rows or no columns.
        """
        comptime assert not Self.kind.block_dimensions(), "block-scaled rows take a `BlockScaledMatrix`"
        _require(rows >= 0 and columns > 0, "Matrix")
        self._storage = Vector[DType.uint8](allocator^, rows * Self.kind.bytes_for(columns))
        self.rows = rows
        self.columns = columns

    def elements[dtype: DType](ref self) -> Span[Scalar[dtype], origin_of(self._storage)]:
        """Every element, where Mojo may read and write them.

        Parameters:
            dtype: The type the kind is stored in.

        Returns:
            A view, which refuses to compile over device memory.
        """
        comptime assert _stores[dtype, Self.kind](), "elements of this type do not store the kind"
        var bytes = self._storage.span()
        return Span[Scalar[dtype], origin_of(self._storage)](
            unsafe_ptr=bytes.unsafe_ptr().unsafe_bitcast[Scalar[dtype]](),
            length=len(bytes) // size_of[Scalar[dtype]](),
        )

    def view(self) -> MatrixView[Self.kind, origin_of(self._storage)]:
        """The rows to read.

        Returns:
            A view of this memory.
        """
        return MatrixView[Self.kind, origin_of(self._storage)](
            unsafe_elements=self._storage.device_span().unsafe_ptr().unsafe_bitcast[NoneType](),
            rows=self.rows,
            columns=self.columns,
            stride_bytes=Self.kind.bytes_for(self.columns),
        )

    def span(mut self) -> MatrixSpan[Self.kind, origin_of(self._storage)]:
        """The rows to write.

        Returns:
            A span of this memory.
        """
        return MatrixSpan[Self.kind, origin_of(self._storage)](
            unsafe_elements=self._storage.device_span().unsafe_ptr().unsafe_bitcast[NoneType](),
            rows=self.rows,
            columns=self.columns,
            stride_bytes=Self.kind.bytes_for(self.columns),
        )


struct BlockScaledMatrix[kind: ScalarKind, A: Allocator](Movable):
    """Rows of codes with a scale per block, uninitialized until a verb writes them.

    Where the host reaches the memory, NVFP4 also keeps a scale of the whole tensor, which starts at 1 and
    which a CPU `cast` derives. A GPU `cast` keeps it, and in memory only a device reaches it stays 1.

    Parameters:
        kind: The block-scaled kind.
        A: Where codes and scales live.
    """

    comptime _tensor_scale_bytes = 4 if Self.kind == ScalarKind.NVFP4 and Self.A.host_accessible else 0

    var _storage: Vector[DType.uint8, Self.A]
    var rows: Int
    """The number of rows."""
    var columns: Int
    """The dimensions of each row, in whole blocks."""

    def __init__(out self, var allocator: Self.A, rows: Int, columns: Int) raises Error:
        """Allocates rows, back to back.

        Args:
            allocator: Where they live.
            rows: The number of rows.
            columns: The dimensions of each row, in whole blocks.

        Raises:
            `UNEXPECTED_DIMENSIONS` for negative rows, no columns, or part of a block.
        """
        comptime block = Self.kind.block_dimensions()
        comptime assert block > 0, "plain rows take a `Matrix`"
        _require(rows >= 0 and columns > 0 and columns % block == 0, "BlockScaledMatrix")
        var codes_bytes = rows * Self.kind.bytes_for(columns)
        self._storage = Vector[DType.uint8](
            allocator^, codes_bytes + Self._tensor_scale_bytes + rows * columns // block
        )
        self.rows = rows
        self.columns = columns
        comptime if Self._tensor_scale_bytes > 0:
            _advanced(self._storage.span().unsafe_ptr().unsafe_bitcast[NoneType](), codes_bytes).unsafe_bitcast[
                Float32
            ]()[] = 1

    def view(self) -> BlockScaledMatrixView[Self.kind, origin_of(self._storage)]:
        """The rows to read.

        Returns:
            A view of this memory.
        """
        comptime origin = origin_of(self._storage)
        var codes = self._storage.device_span().unsafe_ptr().unsafe_bitcast[NoneType]()
        var codes_bytes = self.rows * Self.kind.bytes_for(self.columns)
        var scales = _advanced(codes, codes_bytes).unsafe_origin_cast[ImmUntrackedOrigin]()
        return BlockScaledMatrixView[Self.kind, origin](
            unsafe_codes=codes,
            unsafe_scales=_advanced(scales, Self._tensor_scale_bytes),
            unsafe_tensor_scale=Optional(scales) if Self._tensor_scale_bytes else None,
            rows=self.rows,
            columns=self.columns,
            stride_bytes=Self.kind.bytes_for(self.columns),
        )

    def span(mut self) -> BlockScaledMatrixSpan[Self.kind, origin_of(self._storage)]:
        """The rows to write.

        Returns:
            A span of this memory.
        """
        comptime origin = origin_of(self._storage)
        var codes = self._storage.device_span().unsafe_ptr().unsafe_bitcast[NoneType]()
        var codes_bytes = self.rows * Self.kind.bytes_for(self.columns)
        var scales = _advanced(codes, codes_bytes).unsafe_origin_cast[MutUntrackedOrigin]()
        return BlockScaledMatrixSpan[Self.kind, origin](
            unsafe_codes=codes,
            unsafe_scales=_advanced(scales, Self._tensor_scale_bytes),
            unsafe_tensor_scale=Optional(scales) if Self._tensor_scale_bytes else None,
            rows=self.rows,
            columns=self.columns,
            stride_bytes=Self.kind.bytes_for(self.columns),
        )
