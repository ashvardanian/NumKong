"""Late interaction: how far every vector of a query is from its nearest vector of a document.

File: mojo/numkong/maxsim.mojo
Author: Ash Vardanian
Date: December 28, 2026
"""

from std.ffi import c_int

from numkong.devices import Allocator, CPUStream, Stream, Vector, _require_packed
from numkong.library import KernelName
from numkong.types import (
    Capability,
    Error,
    Input,
    MatrixView,
    Output,
    ScalarKind,
    Size,
    StreamHandle,
    Workspace,
    widened_output,
    _check,
    _input,
    _output,
    _output_slot,
    _require,
    _slot,
)

comptime MaxSimPackSizeKernel = def(Size, Size, Pointer[Workspace, MutAnyOrigin], Capability) thin abi("C") -> c_int
"""The vectors, their depth, and the size of their pack as its device part."""

comptime MaxSimPackedShapeKernel = def(
    Input, Pointer[Size, MutAnyOrigin], Pointer[Size, MutAnyOrigin], Capability, StreamHandle
) thin abi("C") -> c_int
"""A pack, its vectors, and their depth."""

comptime MaxSimPackKernel = def(Input, Size, Size, Size, Output, Capability, StreamHandle) thin abi("C") -> c_int
"""The vectors, their count, depth and stride, and the pack."""

comptime MaxSimPackedKernel = def(Input, Input, Output, Capability, StreamHandle) thin abi("C") -> c_int
"""The packed query, the packed document, and where the score lands."""

comptime MAXSIM_PACK_SIZE_KERNELS: List[KernelName] = [
    KernelName(ScalarKind.F32, "nk_maxsim_pack_size_f32_best"),
    KernelName(ScalarKind.BF16, "nk_maxsim_pack_size_bf16_best"),
    KernelName(ScalarKind.F16, "nk_maxsim_pack_size_f16_best"),
]
"""`nk_maxsim_pack_size_*_best`."""

comptime MAXSIM_PACKED_SHAPE_KERNELS: List[KernelName] = [
    KernelName(ScalarKind.F32, "nk_maxsim_packed_shape_f32_best"),
    KernelName(ScalarKind.BF16, "nk_maxsim_packed_shape_bf16_best"),
    KernelName(ScalarKind.F16, "nk_maxsim_packed_shape_f16_best"),
]
"""`nk_maxsim_packed_shape_*_best`."""

comptime MAXSIM_PACK_KERNELS: List[KernelName] = [
    KernelName(ScalarKind.F32, "nk_maxsim_pack_f32_best"),
    KernelName(ScalarKind.BF16, "nk_maxsim_pack_bf16_best"),
    KernelName(ScalarKind.F16, "nk_maxsim_pack_f16_best"),
]
"""`nk_maxsim_pack_*_best`."""

comptime MAXSIM_PACKED_KERNELS: List[KernelName] = [
    KernelName(ScalarKind.F32, "nk_maxsim_packed_f32_best"),
    KernelName(ScalarKind.BF16, "nk_maxsim_packed_bf16_best"),
    KernelName(ScalarKind.F16, "nk_maxsim_packed_f16_best"),
]
"""`nk_maxsim_packed_*_best`."""


struct MaxSimPackedMatrix[kind: ScalarKind, A: Allocator](Movable):
    """The vectors of one query or document, packed for the device of its allocator's stream.

    Parameters:
        kind: `BF16`, `F32` or `F16`.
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
        stored: ScalarKind, //
    ](out self, vectors: MatrixView[stored, _], var allocator: Self.A, stream: Stream[Self.A.vendor]) raises Error:
        """A pack of the vectors of a query or a document. Calls `nk_maxsim_pack_*_best`.

        Parameters:
            stored: The kind of the vectors, inferred.

        Args:
            vectors: One vector per row, not needed once the stream is done.
            allocator: Where its bytes live.
            stream: Where the pack will be used.
        """
        self = Self(allocator^)
        self.assign(vectors, stream)

    def assign[
        stored: ScalarKind, //
    ](mut self, vectors: MatrixView[stored, _], stream: Stream[Self.A.vendor]) raises Error:
        """Packs the vectors of a query or a document, resizing the pack to fit. Calls `nk_maxsim_pack_*_best`.

        Parameters:
            stored: The kind of the vectors, inferred.

        Args:
            vectors: One vector per row, not needed once the stream is done.
            stream: Where the pack will be used.
        """
        comptime assert stored == Self.kind, "the vectors and the pack hold different kinds"
        self._storage.resize_uninitialized(maxsim_pack_size[Self.kind](vectors.rows, vectors.columns, stream))
        try:
            _require_packed(self._storage, stream, "nk_maxsim_pack")
            _check(
                stream.library()
                .symbols()
                .maxsim_pack.kernel[Self.kind]()(
                    vectors._address(),
                    vectors.rows,
                    vectors.columns,
                    vectors.stride_bytes,
                    _output(self._storage.device_span()),
                    stream.capabilities(),
                    stream.handle(),
                ),
                "nk_maxsim_pack",
            )
        except error:
            self._storage.resize_uninitialized(0)
            raise error


@fieldwise_init
struct MaxSimPackedShape(ImplicitlyCopyable, TrivialRegisterPassable):
    """What a pack records about itself."""

    var vectors: Int
    """The packed vectors."""
    var depth: Int
    """The dimensions of each."""


def maxsim_pack_size[kind: ScalarKind](vectors: Int, depth: Int, stream: Stream[_]) raises Error -> Int:
    """Sizes the pack of a query or a document. Calls `nk_maxsim_pack_size_*_best`.

    Parameters:
        kind: The kind of the elements.

    Args:
        vectors: The vectors to pack.
        depth: The dimensions of each.
        stream: Where the pack will be used.

    Returns:
        Its bytes.
    """
    var workspace = Workspace()
    _check(
        stream.library()
        .symbols()
        .maxsim_pack_size.kernel[kind]()(vectors, depth, _slot(workspace), stream.capabilities()),
        "nk_maxsim_pack_size",
    )
    return workspace.device.fastest_bytes


def maxsim_packed_shape[
    kind: ScalarKind, A: Allocator, //
](packed: MaxSimPackedMatrix[kind, A], stream: Stream[A.vendor]) raises Error -> MaxSimPackedShape:
    """Reads the shape a pack records, waiting for a GPU stream. Calls `nk_maxsim_packed_shape_*_best`.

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
    _require_packed(packed._storage, stream, "nk_maxsim_packed_shape")
    var vectors = Int(0)
    var depth = Int(0)
    _check(
        stream.library()
        .symbols()
        .maxsim_packed_shape.kernel[kind]()(
            _input(packed._storage.device_span()),
            _slot(vectors),
            _slot(depth),
            stream.capabilities(),
            stream.handle(),
        ),
        "nk_maxsim_packed_shape",
    )
    return MaxSimPackedShape(Int(vectors), Int(depth))


def maxsim_packed[
    kind: ScalarKind, QueryAllocator: Allocator, DocumentAllocator: Allocator, //
](
    query: MaxSimPackedMatrix[kind, QueryAllocator],
    document: MaxSimPackedMatrix[kind, DocumentAllocator],
    stream: CPUStream,
) raises Error -> Scalar[widened_output(kind)]:
    """Adds up the angular distance from every query vector to its nearest document vector. Calls
    `nk_maxsim_packed_*_best`.

    Parameters:
        kind: The kind of both packs, inferred.
        QueryAllocator: Where the query lives, inferred.
        DocumentAllocator: Where the document lives, inferred.

    Args:
        query: The packed query.
        document: The packed document, of the same depth.
        stream: Where to compute, answering on the host.

    Returns:
        The sum, zero for a document holding every query vector.

    Raises:
        `UNEXPECTED_DIMENSIONS` before both are packed, or when their depths differ.
        `MISSING_KERNEL` for a pack made for other capabilities.
    """
    comptime assert (
        QueryAllocator.vendor == Capability.CPUS and DocumentAllocator.vendor == Capability.CPUS
    ), "only the CPU compares token by token"
    _require_packed(query._storage, stream, "nk_maxsim_packed")
    _require_packed(document._storage, stream, "nk_maxsim_packed")
    var result = Scalar[widened_output(kind)](0)
    _check(
        stream.library()
        .symbols()
        .maxsim_packed.kernel[kind]()(
            _input(query._storage.device_span()),
            _input(document._storage.device_span()),
            _output_slot(result),
            stream.capabilities(),
            stream.handle(),
        ),
        "nk_maxsim_packed",
    )
    return result
