"""Scaled dot-product attention over a ragged batch of segments, whose keys and values are packed once.

File: mojo/numkong/attention.mojo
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
    _ReadableMatrix,
    _check,
    _input,
    _optional_input,
    _optional_output,
    _output,
    _require,
    _slot,
)

comptime EVERY_KEY: Int = -1
"""The `keys_before` or `keys_after` of a side without a limit: C's `NUMKONG_SIZE_MAX`."""

# region Signatures

comptime AttentionPackSizeKernel = def(Size, Size, Size, Size, Pointer[Workspace, MutAnyOrigin], Capability) thin abi(
    "C"
) -> c_int
"""The key-value heads, their depth, the key rows, the segments, and the size of their pack as its device part."""

comptime AttentionPackKernel = def(
    Size, Size, Input, Optional[Input], Size, Input, Size, Input, Size, Output, Size, Size, Capability, StreamHandle
) thin abi("C") -> c_int
"""The key-value heads and their depth, the offsets, lengths and count of segments, the keys and the values with their
strides, the pack, and the range of tasks."""

comptime AttentionAppendKernel = def(
    Size, Size, Input, Size, Input, Size, Input, Size, Output, Size, Size, Capability, StreamHandle
) thin abi("C") -> c_int
"""The key-value heads and their depth, the new rows per segment and the segments, the keys and the values with their
strides, the pack, and the range of tasks."""

comptime AttentionPackedShapeKernel = def(
    Input,
    Pointer[Size, MutAnyOrigin],
    Pointer[Size, MutAnyOrigin],
    Pointer[Size, MutAnyOrigin],
    Pointer[Optional[Pointer[UInt32, ImmUntrackedOrigin]], MutAnyOrigin],
    Pointer[Optional[Pointer[UInt32, ImmUntrackedOrigin]], MutAnyOrigin],
    Capability,
    StreamHandle,
) thin abi("C") -> c_int
"""A pack, its heads, depth and segments, and where it keeps its offsets and lengths."""

comptime AttentionPackedWorkspaceKernel = def(
    Size, Size, Size, Size, Size, Size, Pointer[Workspace, MutAnyOrigin], Capability, StreamHandle
) thin abi("C") -> c_int
"""The query heads, the key-value heads, their depth, the query rows, the keys seen on both sides, and the scratch."""

comptime AttentionPackedKernel = def(
    Size,
    Size,
    Size,
    Input,
    Size,
    Float32,
    Size,
    Size,
    Input,
    Size,
    Input,
    Output,
    Size,
    Optional[Output],
    Size,
    Size,
    Output,
    Size,
    Capability,
    StreamHandle,
) thin abi("C") -> c_int
"""The heads and their depth, the query offsets and rows, the scale, the keys seen on both sides, the queries and their
stride, the pack, the output and its stride, the log-sum-exp, the range of tasks, and the scratch."""

comptime AttentionPackedGradientsKernel = def(
    Size,
    Size,
    Size,
    Input,
    Size,
    Float32,
    Size,
    Size,
    Input,
    Size,
    Input,
    Input,
    Input,
    Size,
    Input,
    Output,
    Size,
    Output,
    Output,
    Size,
    Size,
    Size,
    Output,
    Size,
    Capability,
    StreamHandle,
) thin abi("C") -> c_int
"""What the forward pass read and wrote, the gradient of its output, the gradients of the queries, keys and values with
their strides, the range of tasks, and the scratch."""

comptime AttentionRopeKernel = def(
    Input, Input, Input, Output, Size, Size, Size, Size, Size, Capability, StreamHandle
) thin abi("C") -> c_int
"""The rows, the cosines and sines, the results, the rows, heads and depth, and both strides."""

# endregion Signatures

comptime ATTENTION_PACK_SIZE_KERNELS: List[KernelName] = [
    KernelName(ScalarKind.BF16, "nk_attention_pack_size_bf16_best"),
    KernelName(ScalarKind.F16, "nk_attention_pack_size_f16_best"),
    KernelName(ScalarKind.E4M3, "nk_attention_pack_size_e4m3_best"),
    KernelName(ScalarKind.NVFP4, "nk_attention_pack_size_nvfp4_best"),
    KernelName(ScalarKind.MXFP8E5M2, "nk_attention_pack_size_mxfp8e5m2_best"),
    KernelName(ScalarKind.MXFP8E4M3, "nk_attention_pack_size_mxfp8e4m3_best"),
    KernelName(ScalarKind.MXFP6E3M2, "nk_attention_pack_size_mxfp6e3m2_best"),
    KernelName(ScalarKind.MXFP6E2M3, "nk_attention_pack_size_mxfp6e2m3_best"),
    KernelName(ScalarKind.MXFP4, "nk_attention_pack_size_mxfp4_best"),
    KernelName(ScalarKind.I8, "nk_attention_pack_size_i8_best"),
]
"""`nk_attention_pack_size_*_best`."""

comptime ATTENTION_PACK_KERNELS: List[KernelName] = [
    KernelName(ScalarKind.BF16, "nk_attention_pack_bf16_best"),
    KernelName(ScalarKind.F16, "nk_attention_pack_f16_best"),
    KernelName(ScalarKind.E4M3, "nk_attention_pack_e4m3_best"),
    KernelName(ScalarKind.NVFP4, "nk_attention_pack_nvfp4_best"),
    KernelName(ScalarKind.MXFP8E5M2, "nk_attention_pack_mxfp8e5m2_best"),
    KernelName(ScalarKind.MXFP8E4M3, "nk_attention_pack_mxfp8e4m3_best"),
    KernelName(ScalarKind.MXFP6E3M2, "nk_attention_pack_mxfp6e3m2_best"),
    KernelName(ScalarKind.MXFP6E2M3, "nk_attention_pack_mxfp6e2m3_best"),
    KernelName(ScalarKind.MXFP4, "nk_attention_pack_mxfp4_best"),
    KernelName(ScalarKind.I8, "nk_attention_pack_i8_best"),
]
"""`nk_attention_pack_*_best`."""

comptime ATTENTION_APPEND_KERNELS: List[KernelName] = [
    KernelName(ScalarKind.BF16, "nk_attention_append_bf16_best"),
    KernelName(ScalarKind.F16, "nk_attention_append_f16_best"),
    KernelName(ScalarKind.E4M3, "nk_attention_append_e4m3_best"),
    KernelName(ScalarKind.NVFP4, "nk_attention_append_nvfp4_best"),
    KernelName(ScalarKind.MXFP8E5M2, "nk_attention_append_mxfp8e5m2_best"),
    KernelName(ScalarKind.MXFP8E4M3, "nk_attention_append_mxfp8e4m3_best"),
    KernelName(ScalarKind.MXFP6E3M2, "nk_attention_append_mxfp6e3m2_best"),
    KernelName(ScalarKind.MXFP6E2M3, "nk_attention_append_mxfp6e2m3_best"),
    KernelName(ScalarKind.MXFP4, "nk_attention_append_mxfp4_best"),
    KernelName(ScalarKind.I8, "nk_attention_append_i8_best"),
]
"""`nk_attention_append_*_best`."""

comptime ATTENTION_PACKED_SHAPE_KERNELS: List[KernelName] = [
    KernelName(ScalarKind.BF16, "nk_attention_packed_shape_bf16_best"),
    KernelName(ScalarKind.F16, "nk_attention_packed_shape_f16_best"),
    KernelName(ScalarKind.E4M3, "nk_attention_packed_shape_e4m3_best"),
    KernelName(ScalarKind.NVFP4, "nk_attention_packed_shape_nvfp4_best"),
    KernelName(ScalarKind.MXFP8E5M2, "nk_attention_packed_shape_mxfp8e5m2_best"),
    KernelName(ScalarKind.MXFP8E4M3, "nk_attention_packed_shape_mxfp8e4m3_best"),
    KernelName(ScalarKind.MXFP6E3M2, "nk_attention_packed_shape_mxfp6e3m2_best"),
    KernelName(ScalarKind.MXFP6E2M3, "nk_attention_packed_shape_mxfp6e2m3_best"),
    KernelName(ScalarKind.MXFP4, "nk_attention_packed_shape_mxfp4_best"),
    KernelName(ScalarKind.I8, "nk_attention_packed_shape_i8_best"),
]
"""`nk_attention_packed_shape_*_best`."""

comptime ATTENTION_PACKED_WORKSPACE_KERNELS: List[KernelName] = [
    KernelName(ScalarKind.BF16, "nk_attention_packed_workspace_bf16_best"),
    KernelName(ScalarKind.F16, "nk_attention_packed_workspace_f16_best"),
    KernelName(ScalarKind.E4M3, "nk_attention_packed_workspace_e4m3_best"),
    KernelName(ScalarKind.NVFP4, "nk_attention_packed_workspace_nvfp4_best"),
    KernelName(ScalarKind.MXFP8E5M2, "nk_attention_packed_workspace_mxfp8e5m2_best"),
    KernelName(ScalarKind.MXFP8E4M3, "nk_attention_packed_workspace_mxfp8e4m3_best"),
    KernelName(ScalarKind.MXFP6E3M2, "nk_attention_packed_workspace_mxfp6e3m2_best"),
    KernelName(ScalarKind.MXFP6E2M3, "nk_attention_packed_workspace_mxfp6e2m3_best"),
    KernelName(ScalarKind.MXFP4, "nk_attention_packed_workspace_mxfp4_best"),
    KernelName(ScalarKind.I8, "nk_attention_packed_workspace_i8_best"),
]
"""`nk_attention_packed_workspace_*_best`."""

comptime ATTENTION_PACKED_KERNELS: List[KernelName] = [
    KernelName(ScalarKind.BF16, "nk_attention_packed_bf16_best"),
    KernelName(ScalarKind.F16, "nk_attention_packed_f16_best"),
    KernelName(ScalarKind.E4M3, "nk_attention_packed_e4m3_best"),
    KernelName(ScalarKind.NVFP4, "nk_attention_packed_nvfp4_best"),
    KernelName(ScalarKind.MXFP8E5M2, "nk_attention_packed_mxfp8e5m2_best"),
    KernelName(ScalarKind.MXFP8E4M3, "nk_attention_packed_mxfp8e4m3_best"),
    KernelName(ScalarKind.MXFP6E3M2, "nk_attention_packed_mxfp6e3m2_best"),
    KernelName(ScalarKind.MXFP6E2M3, "nk_attention_packed_mxfp6e2m3_best"),
    KernelName(ScalarKind.MXFP4, "nk_attention_packed_mxfp4_best"),
    KernelName(ScalarKind.I8, "nk_attention_packed_i8_best"),
]
"""`nk_attention_packed_*_best`."""

comptime ATTENTION_PACKED_GRADIENTS_WORKSPACE_KERNELS: List[KernelName] = [
    KernelName(ScalarKind.BF16, "nk_attention_packed_gradients_workspace_bf16_best"),
    KernelName(ScalarKind.NVFP4, "nk_attention_packed_gradients_workspace_nvfp4_best"),
    KernelName(ScalarKind.MXFP8E5M2, "nk_attention_packed_gradients_workspace_mxfp8e5m2_best"),
    KernelName(ScalarKind.MXFP8E4M3, "nk_attention_packed_gradients_workspace_mxfp8e4m3_best"),
    KernelName(ScalarKind.MXFP6E3M2, "nk_attention_packed_gradients_workspace_mxfp6e3m2_best"),
    KernelName(ScalarKind.MXFP6E2M3, "nk_attention_packed_gradients_workspace_mxfp6e2m3_best"),
    KernelName(ScalarKind.MXFP4, "nk_attention_packed_gradients_workspace_mxfp4_best"),
]
"""`nk_attention_packed_gradients_workspace_*_best`."""

comptime ATTENTION_PACKED_GRADIENTS_KERNELS: List[KernelName] = [
    KernelName(ScalarKind.BF16, "nk_attention_packed_gradients_bf16_best"),
    KernelName(ScalarKind.NVFP4, "nk_attention_packed_gradients_nvfp4_best"),
    KernelName(ScalarKind.MXFP8E5M2, "nk_attention_packed_gradients_mxfp8e5m2_best"),
    KernelName(ScalarKind.MXFP8E4M3, "nk_attention_packed_gradients_mxfp8e4m3_best"),
    KernelName(ScalarKind.MXFP6E3M2, "nk_attention_packed_gradients_mxfp6e3m2_best"),
    KernelName(ScalarKind.MXFP6E2M3, "nk_attention_packed_gradients_mxfp6e2m3_best"),
    KernelName(ScalarKind.MXFP4, "nk_attention_packed_gradients_mxfp4_best"),
]
"""`nk_attention_packed_gradients_*_best`."""

comptime ATTENTION_ROPE_KERNELS: List[KernelName] = [
    KernelName(ScalarKind.F32, "nk_attention_rope_f32_best"),
    KernelName(ScalarKind.BF16, "nk_attention_rope_bf16_best"),
    KernelName(ScalarKind.E4M3, "nk_attention_rope_e4m3_best"),
]
"""`nk_attention_rope_*_best`."""

# region Packs


struct AttentionPackedMatrix[kind: ScalarKind, A: Allocator](Movable):
    """The keys and values of a batch of segments, which decoding appends to within the slot of each.

    Parameters:
        kind: The kind of the keys, values and queries.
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
        Keys: _ReadableMatrix,
        Values: _ReadableMatrix,
        offsets_origin: ImmOrigin,
        lengths_origin: ImmOrigin,
        //,
    ](
        out self,
        keys: Keys,
        values: Values,
        key_value_head_count: Int,
        depth: Int,
        key_offsets: Span[UInt32, offsets_origin],
        key_lengths: Span[UInt32, lengths_origin],
        var allocator: Self.A,
        stream: Stream[Self.A.vendor],
    ) raises Error:
        """A pack of the keys and values of every segment. Calls `nk_attention_pack_*_best`.

        Parameters:
            Keys: A plain or block-scaled view, inferred.
            Values: A view of the same kind, inferred.
            offsets_origin: Where the offsets live, inferred.
            lengths_origin: Where the lengths live, inferred.

        Args:
            keys: One row per token, holding every key-value head back to back.
            values: As many rows, laid out like `keys`.
            key_value_head_count: The key-value heads, which divide the query heads.
            depth: The dimensions of each head.
            key_offsets: The first row of every segment's slot, and the end of the last, in host memory.
            key_lengths: The keys each segment holds at the start of its slot, or none for full slots.
            allocator: Where its bytes live.
            stream: Where the pack will be used.

        Raises:
            `UNEXPECTED_DIMENSIONS` when the shapes disagree.
        """
        self = Self(allocator^)
        self.assign(keys, values, key_value_head_count, depth, key_offsets, key_lengths, stream)

    def resize_uninitialized(mut self, bytes: Int) raises Error:
        """Makes room for `assign` over ranges of tasks.

        Args:
            bytes: The size of the pack, as `attention_pack_size` reports it.
        """
        self._storage.resize_uninitialized(bytes)

    def assign[
        Keys: _ReadableMatrix,
        Values: _ReadableMatrix,
        offsets_origin: ImmOrigin,
        lengths_origin: ImmOrigin,
        //,
    ](
        mut self,
        keys: Keys,
        values: Values,
        key_value_head_count: Int,
        depth: Int,
        key_offsets: Span[UInt32, offsets_origin],
        key_lengths: Span[UInt32, lengths_origin],
        stream: Stream[Self.A.vendor],
    ) raises Error:
        """Packs the keys and values of every segment, resizing the pack to fit. Calls `nk_attention_pack_*_best`.

        Parameters:
            Keys: A plain or block-scaled view, inferred.
            Values: A view of the same kind, inferred.
            offsets_origin: Where the offsets live, inferred.
            lengths_origin: Where the lengths live, inferred.

        Args:
            keys: One row per token, holding every key-value head back to back.
            values: As many rows, laid out like `keys`.
            key_value_head_count: The key-value heads, which divide the query heads.
            depth: The dimensions of each head.
            key_offsets: The first row of every segment's slot, and the end of the last, in host memory.
            key_lengths: The keys each segment holds at the start of its slot, or none for full slots.
            stream: Where the pack will be used.

        Raises:
            `UNEXPECTED_DIMENSIONS` when the shapes disagree.
            `MISSING_KERNEL` when the pack was made for other capabilities than the stream's.
        """
        _require(len(key_offsets) > 0 and key_offsets[0] <= key_offsets[len(key_offsets) - 1], "nk_attention_pack")
        self.resize_uninitialized(
            attention_pack_size[Self.kind](
                key_value_head_count,
                depth,
                Int(key_offsets[len(key_offsets) - 1] - key_offsets[0]),
                len(key_offsets) - 1,
                stream,
            )
        )
        try:
            self.assign(keys, values, key_value_head_count, depth, key_offsets, key_lengths, 0, Int.max, stream)
        except error:
            self.resize_uninitialized(0)
            raise error

    def assign[
        Keys: _ReadableMatrix,
        Values: _ReadableMatrix,
        offsets_origin: ImmOrigin,
        lengths_origin: ImmOrigin,
        //,
    ](
        self,
        keys: Keys,
        values: Values,
        key_value_head_count: Int,
        depth: Int,
        key_offsets: Span[UInt32, offsets_origin],
        key_lengths: Span[UInt32, lengths_origin],
        tasks_begin: Int,
        tasks_end: Int,
        stream: Stream[Self.A.vendor],
    ) raises Error:
        """Packs some heads of some segments, as each thread does over a range of its own. Calls
        `nk_attention_pack_*_best`.

        Parameters:
            Keys: A plain or block-scaled view, inferred.
            Values: A view of the same kind, inferred.
            offsets_origin: Where the offsets live, inferred.
            lengths_origin: Where the lengths live, inferred.

        Args:
            keys: One row per token, holding every key-value head back to back.
            values: As many rows, laid out like `keys`.
            key_value_head_count: The key-value heads, which divide the query heads.
            depth: The dimensions of each head.
            key_offsets: The first row of every segment's slot, and the end of the last.
            key_lengths: The keys each segment holds at the start of its slot, or none for full slots.
            tasks_begin: The first task, where task `s * key_value_head_count + h` is head `h` of segment `s`.
            tasks_end: The task after the last, clamped to the grid.
            stream: Where the pack, already of `attention_pack_size` bytes, will be used.

        Raises:
            `UNEXPECTED_DIMENSIONS` when the shapes disagree.
            `MISSING_KERNEL` for a pack made for other capabilities.
        """
        comptime assert (
            Keys.stored == Self.kind and Values.stored == Self.kind
        ), "the tokens and the pack hold different kinds"
        var keys_shape = keys._shape()
        var values_shape = values._shape()
        _require_packed(self._storage, stream, "nk_attention_pack")
        _require(
            keys_shape.rows == values_shape.rows
            and keys_shape.columns == key_value_head_count * depth
            and values_shape.columns == keys_shape.columns
            and len(key_offsets) > 0
            and (len(key_lengths) == 0 or len(key_lengths) == len(key_offsets) - 1),
            "nk_attention_pack",
        )
        comptime if Self.A.vendor == Capability.CPUS:
            _require(Int(key_offsets[len(key_offsets) - 1]) <= keys_shape.rows, "nk_attention_pack")
        _check(
            stream.library()
            .symbols()
            .attention_pack.kernel[Self.kind]()(
                key_value_head_count,
                depth,
                _input(key_offsets),
                _optional_input(key_lengths),
                len(key_offsets) - 1,
                keys._address(),
                keys_shape.stride_bytes,
                values._address(),
                values_shape.stride_bytes,
                _pack_output(self),
                tasks_begin,
                tasks_end,
                stream.capabilities(),
                stream.handle(),
            ),
            "nk_attention_pack",
        )


@fieldwise_init
struct AttentionPackedShape[origin: ImmOrigin](ImplicitlyCopyable):
    """What a pack records about itself.

    Parameters:
        origin: The pack, which holds the offsets and lengths.
    """

    var heads: Int
    """The key-value heads."""
    var depth: Int
    """The dimensions of each head."""
    var segments: Int
    """The packed segments."""
    var key_offsets: Span[UInt32, Self.origin]
    """The first row of every slot, and the end of the last."""
    var key_lengths: Span[UInt32, Self.origin]
    """The keys every segment holds."""


def attention_pack_size[
    kind: ScalarKind
](key_value_head_count: Int, depth: Int, token_count: Int, segment_count: Int, stream: Stream[_]) raises Error -> Int:
    """Sizes the pack of a batch, however its rows split into segments. Calls `nk_attention_pack_size_*_best`.

    Parameters:
        kind: The kind of the keys and values.

    Args:
        key_value_head_count: The key-value heads, which divide the query heads.
        depth: The dimensions of each head.
        token_count: The rows of all slots, spare ones included.
        segment_count: The segments.
        stream: Where the pack will be used.

    Returns:
        Its bytes.
    """
    var workspace = Workspace()
    _check(
        stream.library()
        .symbols()
        .attention_pack_size.kernel[kind]()(
            key_value_head_count, depth, token_count, segment_count, _slot(workspace), stream.capabilities()
        ),
        "nk_attention_pack_size",
    )
    return workspace.device.fastest_bytes


def attention_packed_shape[
    kind: ScalarKind, A: Allocator, pack_origin: ImmOrigin, //
](
    ref[pack_origin] packed: AttentionPackedMatrix[kind, A], stream: Stream[A.vendor]
) raises Error -> AttentionPackedShape[pack_origin]:
    """Reads the shape a pack records, waiting for a GPU stream. Calls `nk_attention_packed_shape_*_best`.

    Parameters:
        kind: The kind of the pack, inferred.
        A: Where the pack lives, inferred.
        pack_origin: The pack, inferred.

    Args:
        packed: The pack, in memory the host reads.
        stream: One of its vendor's.

    Returns:
        The shape, with views into the pack.

    Raises:
        `UNEXPECTED_DIMENSIONS` before the first `assign`, or once an append ran past a slot.
        `MISSING_KERNEL` for a pack made for other capabilities.
    """
    comptime assert A.host_accessible, "the host cannot read device memory"
    var heads = Int(0)
    var depth = Int(0)
    var segments = Int(0)
    var key_offsets: Optional[Pointer[UInt32, ImmUntrackedOrigin]] = None
    var key_lengths: Optional[Pointer[UInt32, ImmUntrackedOrigin]] = None
    _require_packed(packed._storage, stream, "nk_attention_packed_shape")
    _check(
        stream.library()
        .symbols()
        .attention_packed_shape.kernel[kind]()(
            _input(packed._storage.span()),
            _slot(heads),
            _slot(depth),
            _slot(segments),
            _slot(key_offsets),
            _slot(key_lengths),
            stream.capabilities(),
            stream.handle(),
        ),
        "nk_attention_packed_shape",
    )
    return AttentionPackedShape[pack_origin](
        heads,
        depth,
        segments,
        Span[UInt32, pack_origin](
            unsafe_ptr=key_offsets.value().unsafe_origin_cast[pack_origin](), length=segments + 1
        ),
        Span[UInt32, pack_origin](unsafe_ptr=key_lengths.value().unsafe_origin_cast[pack_origin](), length=segments),
    )


def attention_append[
    kind: ScalarKind,
    Keys: _ReadableMatrix,
    Values: _ReadableMatrix,
    A: Allocator,
    counts_origin: ImmOrigin,
    //,
](
    keys: Keys,
    values: Values,
    key_value_head_count: Int,
    depth: Int,
    append_counts: Span[UInt32, counts_origin],
    packed: AttentionPackedMatrix[kind, A],
    stream: Stream[A.vendor],
    *,
    tasks_begin: Int = 0,
    tasks_end: Int = Int.max,
) raises Error:
    """Writes new keys and values after those each segment holds, dropping what runs past its slot.

    Calls `nk_attention_append_*_best`.

    Parameters:
        kind: The kind of the pack, inferred.
        Keys: A plain or block-scaled view, inferred.
        Values: A view of the same kind, inferred.
        A: Where the pack lives, inferred.
        counts_origin: Where the counts live, inferred.

    Args:
        keys: The new rows, segment after segment, laid out as `assign` takes them.
        values: As many rows, laid out like `keys`.
        key_value_head_count: The key-value heads, as packed.
        depth: The dimensions of each head, as packed.
        append_counts: How many rows each segment takes.
        packed: The pack, of the same capabilities.
        stream: Where the pack is used.
        tasks_begin: The first task, as `assign` counts them, on the first head of a segment.
        tasks_end: The task after the last, on such a boundary too, clamped to the grid.

    Raises:
        `UNEXPECTED_DIMENSIONS` when the shapes disagree.
        `MISSING_KERNEL` for a pack made for other capabilities.
    """
    comptime assert Keys.stored == kind and Values.stored == kind, "the tokens and the pack hold different kinds"
    var keys_shape = keys._shape()
    var values_shape = values._shape()
    var appended = 0
    comptime if A.vendor == Capability.CPUS:
        for count in append_counts:
            appended += Int(count)
    _require_packed(packed._storage, stream, "nk_attention_append")
    _require(
        keys_shape.rows == values_shape.rows
        and appended <= keys_shape.rows
        and keys_shape.columns == key_value_head_count * depth
        and values_shape.columns == keys_shape.columns,
        "nk_attention_append",
    )
    _check(
        stream.library()
        .symbols()
        .attention_append.kernel[kind]()(
            key_value_head_count,
            depth,
            _input(append_counts),
            len(append_counts),
            keys._address(),
            keys_shape.stride_bytes,
            values._address(),
            values_shape.stride_bytes,
            _pack_output(packed),
            tasks_begin,
            tasks_end,
            stream.capabilities(),
            stream.handle(),
        ),
        "nk_attention_append",
    )


@inline(.always)
def _pack_output(packed: AttentionPackedMatrix[_, _]) -> Output:
    """Threads write disjoint ranges of one pack, so it is written through a shared reference."""
    return _input(packed._storage.device_span()).unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]()


# endregion Packs

# region Attention


def attention_packed_workspace[
    kind: ScalarKind
](
    head_count: Int,
    key_value_head_count: Int,
    depth: Int,
    query_token_count: Int,
    keys_before: Int,
    keys_after: Int,
    stream: Stream[_],
) raises Error -> Workspace:
    """Sizes the scratch of `attention_packed`. Calls `nk_attention_packed_workspace_*_best`.

    Parameters:
        kind: The kind of the queries and the pack.

    Args:
        head_count: The query heads.
        key_value_head_count: The key-value heads.
        depth: The dimensions of each head.
        query_token_count: The query rows.
        keys_before: The keys seen before each query, or `EVERY_KEY`.
        keys_after: The keys seen after each query, or `EVERY_KEY`.
        stream: Where the call will compute.

    Returns:
        The bytes the call takes; all zero when it takes none.
    """
    var workspace = Workspace()
    _check(
        stream.library()
        .symbols()
        .attention_packed_workspace.kernel[kind]()(
            head_count,
            key_value_head_count,
            depth,
            query_token_count,
            keys_before,
            keys_after,
            _slot(workspace),
            stream.capabilities(),
            stream.handle(),
        ),
        "nk_attention_packed_workspace",
    )
    return workspace


def attention_packed[
    kind: ScalarKind,
    Queries: _ReadableMatrix,
    A: Allocator,
    output_kind: ScalarKind,
    offsets_origin: ImmOrigin,
    log_sum_exp_origin: MutOrigin,
    workspace_origin: MutOrigin,
    //,
](
    queries: Queries,
    key_value_packed: AttentionPackedMatrix[kind, A],
    query_offsets: Span[UInt32, offsets_origin],
    output: MatrixSpan[output_kind, _],
    log_sum_exp: Span[Float32, log_sum_exp_origin],
    head_count: Int,
    key_value_head_count: Int,
    depth: Int,
    scale: Float32,
    keys_before: Int,
    keys_after: Int,
    workspace: Span[UInt8, workspace_origin],
    stream: Stream[A.vendor],
    *,
    tasks_begin: Int = 0,
    tasks_end: Int = Int.max,
) raises Error:
    """Averages the values of every segment by how well its keys answer each query. Calls `nk_attention_packed_*_best`.

    Parameters:
        kind: The kind of the pack, inferred.
        Queries: A plain or block-scaled view, inferred.
        A: Where the pack lives, inferred.
        output_kind: `F32`, inferred.
        offsets_origin: Where the offsets live, inferred.
        log_sum_exp_origin: Where the log-sum-exp land, inferred.
        workspace_origin: Where the scratch lives, inferred.

    Args:
        queries: One row per token, holding every query head back to back.
        key_value_packed: The keys and values, packed by the same capabilities.
        query_offsets: The first query of every segment, and the count of queries.
        output: As many rows and columns as `queries`.
        log_sum_exp: One value per query and head, which the gradients take, or none.
        head_count: The query heads.
        key_value_head_count: The key-value heads, as packed, which divide the query heads.
        depth: The dimensions of each head, as packed.
        scale: Multiplies the scores, typically one over the square root of the depth.
        keys_before: The keys seen before each query, which align to the end of its segment, or `EVERY_KEY`.
        keys_after: The keys seen after each query, 0 for causal attention, or `EVERY_KEY`.
        workspace: Scratch as `attention_packed_workspace` sizes it.
        stream: Where to compute.
        tasks_begin: The first task, where task `t * head_count + h` is head `h` of query `t`.
        tasks_end: The task after the last, clamped to the grid.

    Raises:
        `UNEXPECTED_DIMENSIONS` when the shapes disagree.
        `MISSING_KERNEL` for a pack made for other capabilities.
    """
    comptime assert Queries.stored == kind, "the queries and the pack hold different kinds"
    comptime assert output_kind == ScalarKind.F32, "the output is F32"
    var shape = queries._shape()
    _require_packed(key_value_packed._storage, stream, "nk_attention_packed")
    _require(
        len(query_offsets) > 0
        and shape.columns == head_count * depth
        and output.rows == shape.rows
        and output.columns == shape.columns
        and (len(log_sum_exp) == 0 or len(log_sum_exp) == shape.rows * head_count),
        "nk_attention_packed",
    )
    _check(
        stream.library()
        .symbols()
        .attention_packed.kernel[kind]()(
            head_count,
            key_value_head_count,
            depth,
            _input(query_offsets),
            shape.rows,
            scale,
            keys_before,
            keys_after,
            queries._address(),
            shape.stride_bytes,
            _input(key_value_packed._storage.device_span()),
            output._output(),
            output.stride_bytes,
            _optional_output(log_sum_exp),
            tasks_begin,
            tasks_end,
            _output(workspace),
            len(workspace),
            stream.capabilities(),
            stream.handle(),
        ),
        "nk_attention_packed",
    )


def attention_packed_gradients_workspace[
    kind: ScalarKind
](
    head_count: Int,
    key_value_head_count: Int,
    depth: Int,
    query_token_count: Int,
    keys_before: Int,
    keys_after: Int,
    stream: Stream[_],
) raises Error -> Workspace:
    """Sizes the scratch of `attention_packed_gradients`. Calls `nk_attention_packed_gradients_workspace_*_best`.

    Parameters:
        kind: The kind of the queries and the pack.

    Args:
        head_count: The query heads.
        key_value_head_count: The key-value heads.
        depth: The dimensions of each head.
        query_token_count: The query rows.
        keys_before: The keys seen before each query, or `EVERY_KEY`.
        keys_after: The keys seen after each query, or `EVERY_KEY`.
        stream: Where the call will compute.

    Returns:
        The bytes the call takes; all zero when it takes none.
    """
    var workspace = Workspace()
    _check(
        stream.library()
        .symbols()
        .attention_packed_gradients_workspace.kernel[kind]()(
            head_count,
            key_value_head_count,
            depth,
            query_token_count,
            keys_before,
            keys_after,
            _slot(workspace),
            stream.capabilities(),
            stream.handle(),
        ),
        "nk_attention_packed_gradients_workspace",
    )
    return workspace


def attention_packed_gradients[
    kind: ScalarKind,
    Queries: _ReadableMatrix,
    A: Allocator,
    output_kind: ScalarKind,
    output_gradient_kind: ScalarKind,
    query_gradient_kind: ScalarKind,
    key_gradient_kind: ScalarKind,
    value_gradient_kind: ScalarKind,
    offsets_origin: ImmOrigin,
    log_sum_exp_origin: ImmOrigin,
    workspace_origin: MutOrigin,
    //,
](
    queries: Queries,
    key_value_packed: AttentionPackedMatrix[kind, A],
    query_offsets: Span[UInt32, offsets_origin],
    output: MatrixView[output_kind, _],
    output_gradient: MatrixView[output_gradient_kind, _],
    log_sum_exp: Span[Float32, log_sum_exp_origin],
    query_gradient: MatrixSpan[query_gradient_kind, _],
    key_gradient: MatrixSpan[key_gradient_kind, _],
    value_gradient: MatrixSpan[value_gradient_kind, _],
    head_count: Int,
    key_value_head_count: Int,
    depth: Int,
    scale: Float32,
    keys_before: Int,
    keys_after: Int,
    workspace: Span[UInt8, workspace_origin],
    stream: Stream[A.vendor],
    *,
    tasks_begin: Int = 0,
    tasks_end: Int = Int.max,
) raises Error:
    """Writes the gradients of `attention_packed` in its queries, keys and values. Calls
    `nk_attention_packed_gradients_*_best`.

    Parameters:
        kind: The kind of the pack, inferred.
        Queries: A plain or block-scaled view, inferred.
        A: Where the pack lives, inferred.
        output_kind: `F32`, inferred.
        output_gradient_kind: `F32`, inferred.
        query_gradient_kind: `F32`, inferred.
        key_gradient_kind: `F32`, inferred.
        value_gradient_kind: `F32`, inferred.
        offsets_origin: Where the offsets live, inferred.
        log_sum_exp_origin: Where the log-sum-exp live, inferred.
        workspace_origin: Where the scratch lives, inferred.

    Args:
        queries: The queries of the forward pass.
        key_value_packed: Its pack.
        query_offsets: Its query offsets.
        output: Its output.
        output_gradient: The gradient of the output, of its shape and stride.
        log_sum_exp: The log-sum-exp it wrote.
        query_gradient: The gradient of the queries, of their shape.
        key_gradient: The gradient of the keys, one row per packed row, left unwritten past the keys of a segment.
        value_gradient: The gradient of the values, of the shape and stride of `key_gradient`.
        head_count: The query heads.
        key_value_head_count: The key-value heads, as packed, which divide the query heads.
        depth: The dimensions of each head, as packed.
        scale: Multiplies the scores, typically one over the square root of the depth.
        keys_before: The keys seen before each query, which align to the end of its segment, or `EVERY_KEY`.
        keys_after: The keys seen after each query, 0 for causal attention, or `EVERY_KEY`.
        workspace: Scratch as `attention_packed_gradients_workspace` sizes it.
        stream: Where to compute.
        tasks_begin: The first task, where task `s * key_value_head_count + h` is head `h` of segment `s`.
        tasks_end: The task after the last, clamped to the grid.

    Raises:
        `UNEXPECTED_DIMENSIONS` when the shapes disagree.
        `MISSING_KERNEL` for a pack made for other capabilities.
    """
    comptime assert Queries.stored == kind, "the queries and the pack hold different kinds"
    comptime assert output_kind == ScalarKind.F32 and output_gradient_kind == ScalarKind.F32, "the output is F32"
    comptime assert (
        query_gradient_kind == ScalarKind.F32
        and key_gradient_kind == ScalarKind.F32
        and value_gradient_kind == ScalarKind.F32
    ), "gradients are F32"
    var shape = queries._shape()
    _require_packed(key_value_packed._storage, stream, "nk_attention_packed_gradients")
    _require(
        len(query_offsets) > 0
        and shape.columns == head_count * depth
        and output.rows == shape.rows
        and output.columns == shape.columns
        and output_gradient.rows == shape.rows
        and output_gradient.columns == shape.columns
        and output_gradient.stride_bytes == output.stride_bytes
        and len(log_sum_exp) == shape.rows * head_count
        and query_gradient.rows == shape.rows
        and query_gradient.columns == shape.columns
        and key_gradient.columns == key_value_head_count * depth
        and value_gradient.rows == key_gradient.rows
        and value_gradient.columns == key_gradient.columns
        and value_gradient.stride_bytes == key_gradient.stride_bytes,
        "nk_attention_packed_gradients",
    )
    _check(
        stream.library()
        .symbols()
        .attention_packed_gradients.kernel[kind]()(
            head_count,
            key_value_head_count,
            depth,
            _input(query_offsets),
            shape.rows,
            scale,
            keys_before,
            keys_after,
            queries._address(),
            shape.stride_bytes,
            _input(key_value_packed._storage.device_span()),
            output._address(),
            output_gradient._address(),
            output.stride_bytes,
            _input(log_sum_exp),
            query_gradient._output(),
            query_gradient.stride_bytes,
            key_gradient._output(),
            value_gradient._output(),
            key_gradient.stride_bytes,
            tasks_begin,
            tasks_end,
            _output(workspace),
            len(workspace),
            stream.capabilities(),
            stream.handle(),
        ),
        "nk_attention_packed_gradients",
    )


def attention_rope[
    kind: ScalarKind, y_kind: ScalarKind, cos_origin: ImmOrigin, sin_origin: ImmOrigin, //
](
    x: MatrixView[kind, _],
    cos: Span[Float32, cos_origin],
    sin: Span[Float32, sin_origin],
    y: MatrixSpan[y_kind, _],
    head_count: Int,
    depth: Int,
    stream: Stream[_],
) raises Error:
    """Turns the halves of every head by the angles of its token. Calls `nk_attention_rope_*_best`.

    Parameters:
        kind: `F32`, `BF16` or `E4M3`, inferred.
        y_kind: The same kind, inferred.
        cos_origin: Where the cosines live, inferred.
        sin_origin: Where the sines live, inferred.

    Args:
        x: One row per token, holding every head back to back.
        cos: The cosines of every token, half a depth of them, shared by its heads.
        sin: The sines, laid out like `cos`.
        y: The results, of the shape of `x`; may be `x` itself.
        head_count: The heads.
        depth: The even dimensions of each head.
        stream: Where to compute.

    Raises:
        `UNEXPECTED_DIMENSIONS` when the shapes disagree.
    """
    comptime assert kind == y_kind, "the input and the output are of one kind"
    _require(
        x.rows == y.rows
        and x.columns == y.columns
        and depth > 0
        and depth % 2 == 0
        and x.columns == head_count * depth
        and len(cos) >= x.rows * (depth // 2)
        and len(sin) >= x.rows * (depth // 2),
        "nk_attention_rope",
    )
    _check(
        stream.library()
        .symbols()
        .attention_rope.kernel[kind]()(
            x._address(),
            _input(cos),
            _input(sin),
            y._output(),
            x.rows,
            head_count,
            depth,
            x.stride_bytes,
            y.stride_bytes,
            stream.capabilities(),
            stream.handle(),
        ),
        "nk_attention_rope",
    )


# endregion Attention
