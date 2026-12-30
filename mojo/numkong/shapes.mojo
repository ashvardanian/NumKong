"""Distances between 3D point clouds, each packed once with its centroid and principal axes.

File: mojo/numkong/shapes.mojo
Author: Ash Vardanian
Date: December 28, 2026
"""

from std.ffi import c_int

from numkong.devices import Allocator, CPUStream, HeapAllocator, Stream, Vector, _require_packed
from numkong.library import KernelName
from numkong.types import (
    Capability,
    Error,
    Input,
    MatrixSpan,
    Output,
    ScalarKind,
    Size,
    StreamHandle,
    Workspace,
    widened_output,
    _check,
    _input,
    _optional_output,
    _output,
    _output_slot,
    _require,
    _slot,
)

# region Signatures

comptime ShapesPackSizeKernel = def(Input, Size, Pointer[Workspace, MutAnyOrigin], Capability) thin abi("C") -> c_int
"""The offsets of the clouds, their count, and the sizes of both blocks as the host and the device part."""

comptime ShapesPackKernel = def(Input, Input, Size, Output, Output, Size, Size, Capability, StreamHandle) thin abi(
    "C"
) -> c_int
"""The points, the offsets of the clouds, their count, both blocks, and the range of clouds to pack."""

comptime ShapesPackedShapeKernel = def(
    Input, Pointer[Size, MutAnyOrigin], Pointer[Size, MutAnyOrigin], Pointer[Size, MutAnyOrigin]
) thin abi("C") -> None
"""A host block, its clouds, the most points in one, and the points of all."""

comptime ShapesPackedPosesKernel = def(
    Input, Pointer[Size, MutAnyOrigin], Output, Output, Output, Output, Output, Size, Size
) thin abi("C") -> c_int
"""A host block, the points, centroids, frames, scales, spreads and largest radii, and the range of clouds."""

comptime ShapesUnpackKernel = def(Input, Input, Size, Output, Capability, StreamHandle) thin abi("C") -> c_int
"""Both blocks, the cloud, and where its points land."""

comptime ShapesPackedWorkspaceKernel = def(
    Size, Size, Pointer[Workspace, MutAnyOrigin], Capability, StreamHandle
) thin abi("C") -> c_int
"""The most points in a row cloud and in a column cloud, and the scratch they take."""

comptime RmsdsPackedKernel = def(
    Input, Input, Input, Input, Output, Size, Size, Size, Capability, StreamHandle
) thin abi("C") -> c_int
"""Both blocks of the rows and of the columns, the results and their stride, and the range of rows."""

comptime HausdorffsPackedKernel = def(
    Input, Input, Input, Input, Output, Size, Size, Size, Optional[Output], Input, Capability, StreamHandle
) thin abi("C") -> c_int
"""Both packs, the results and their stride, the range of rows, the rotations, and the limit."""

comptime ChamfersPackedKernel = def(
    Input,
    Input,
    Input,
    Input,
    Output,
    Size,
    Size,
    Size,
    Optional[Output],
    Input,
    Output,
    Size,
    Capability,
    StreamHandle,
) thin abi("C") -> c_int
"""Both packs, the results and their stride, the range of rows, the rotations, the limit, and the scratch."""

comptime TransportsPackedKernel = def(
    Input,
    Input,
    Input,
    Input,
    Output,
    Size,
    Size,
    Size,
    Optional[Output],
    Output,
    Size,
    Capability,
    StreamHandle,
) thin abi("C") -> c_int
"""Both packs, the results and their stride, the range of rows, the rotations, and the scratch."""

# endregion Signatures

comptime SHAPES_PACK_SIZE_KERNELS: List[KernelName] = [
    KernelName(ScalarKind.F64, "nk_shapes_pack_size_f64_best"),
    KernelName(ScalarKind.F32, "nk_shapes_pack_size_f32_best"),
    KernelName(ScalarKind.F16, "nk_shapes_pack_size_f16_best"),
]
"""`nk_shapes_pack_size_*_best`."""

comptime SHAPES_PACK_KERNELS: List[KernelName] = [
    KernelName(ScalarKind.F64, "nk_shapes_pack_f64_best"),
    KernelName(ScalarKind.F32, "nk_shapes_pack_f32_best"),
    KernelName(ScalarKind.F16, "nk_shapes_pack_f16_best"),
]
"""`nk_shapes_pack_*_best`."""

comptime SHAPES_PACK_NORMALIZED_KERNELS: List[KernelName] = [
    KernelName(ScalarKind.F64, "nk_shapes_pack_normalized_f64_best"),
    KernelName(ScalarKind.F32, "nk_shapes_pack_normalized_f32_best"),
    KernelName(ScalarKind.F16, "nk_shapes_pack_normalized_f16_best"),
]
"""`nk_shapes_pack_normalized_*_best`."""

comptime SHAPES_PACKED_POSES_KERNELS: List[KernelName] = [
    KernelName(ScalarKind.F64, "nk_shapes_packed_poses_f64_best"),
    KernelName(ScalarKind.F32, "nk_shapes_packed_poses_f32_best"),
    KernelName(ScalarKind.F16, "nk_shapes_packed_poses_f16_best"),
]
"""`nk_shapes_packed_poses_*_best`."""

comptime SHAPES_UNPACK_KERNELS: List[KernelName] = [
    KernelName(ScalarKind.F64, "nk_shapes_unpack_f64_best"),
    KernelName(ScalarKind.F32, "nk_shapes_unpack_f32_best"),
    KernelName(ScalarKind.F16, "nk_shapes_unpack_f16_best"),
]
"""`nk_shapes_unpack_*_best`."""

comptime RMSDS_PACKED_KERNELS: List[KernelName] = [
    KernelName(ScalarKind.F64, "nk_rmsds_packed_f64_best"),
    KernelName(ScalarKind.F32, "nk_rmsds_packed_f32_best"),
    KernelName(ScalarKind.F16, "nk_rmsds_packed_f16_best"),
]
"""`nk_rmsds_packed_*_best`."""

comptime HAUSDORFFS_PACKED_KERNELS: List[KernelName] = [
    KernelName(ScalarKind.F64, "nk_hausdorffs_packed_f64_best"),
    KernelName(ScalarKind.F32, "nk_hausdorffs_packed_f32_best"),
    KernelName(ScalarKind.F16, "nk_hausdorffs_packed_f16_best"),
]
"""`nk_hausdorffs_packed_*_best`."""

comptime CHAMFERS_PACKED_KERNELS: List[KernelName] = [
    KernelName(ScalarKind.F64, "nk_chamfers_packed_f64_best"),
    KernelName(ScalarKind.F32, "nk_chamfers_packed_f32_best"),
    KernelName(ScalarKind.F16, "nk_chamfers_packed_f16_best"),
]
"""`nk_chamfers_packed_*_best`."""

comptime CHAMFERS_PACKED_WORKSPACE_KERNELS: List[KernelName] = [
    KernelName(ScalarKind.F64, "nk_chamfers_packed_workspace_f64_best"),
    KernelName(ScalarKind.F32, "nk_chamfers_packed_workspace_f32_best"),
    KernelName(ScalarKind.F16, "nk_chamfers_packed_workspace_f16_best"),
]
"""`nk_chamfers_packed_workspace_*_best`."""

comptime WASSERSTEINPROCRUSTES_PACKED_KERNELS: List[KernelName] = [
    KernelName(ScalarKind.F64, "nk_wassersteinprocrustes_packed_f64_best"),
    KernelName(ScalarKind.F32, "nk_wassersteinprocrustes_packed_f32_best"),
    KernelName(ScalarKind.F16, "nk_wassersteinprocrustes_packed_f16_best"),
]
"""`nk_wassersteinprocrustes_packed_*_best`."""

comptime WASSERSTEINPROCRUSTES_PACKED_WORKSPACE_KERNELS: List[KernelName] = [
    KernelName(ScalarKind.F64, "nk_wassersteinprocrustes_packed_workspace_f64_best"),
    KernelName(ScalarKind.F32, "nk_wassersteinprocrustes_packed_workspace_f32_best"),
    KernelName(ScalarKind.F16, "nk_wassersteinprocrustes_packed_workspace_f16_best"),
]
"""`nk_wassersteinprocrustes_packed_workspace_*_best`."""

comptime GROMOVWASSERSTEINS_PACKED_KERNELS: List[KernelName] = [
    KernelName(ScalarKind.F64, "nk_gromovwassersteins_packed_f64_best"),
    KernelName(ScalarKind.F32, "nk_gromovwassersteins_packed_f32_best"),
    KernelName(ScalarKind.F16, "nk_gromovwassersteins_packed_f16_best"),
]
"""`nk_gromovwassersteins_packed_*_best`."""

comptime GROMOVWASSERSTEINS_PACKED_WORKSPACE_KERNELS: List[KernelName] = [
    KernelName(ScalarKind.F64, "nk_gromovwassersteins_packed_workspace_f64_best"),
    KernelName(ScalarKind.F32, "nk_gromovwassersteins_packed_workspace_f32_best"),
    KernelName(ScalarKind.F16, "nk_gromovwassersteins_packed_workspace_f16_best"),
]
"""`nk_gromovwassersteins_packed_workspace_*_best`."""

comptime WARPINGPROCRUSTES_PACKED_KERNELS: List[KernelName] = [
    KernelName(ScalarKind.F64, "nk_warpingprocrustes_packed_f64_best"),
    KernelName(ScalarKind.F32, "nk_warpingprocrustes_packed_f32_best"),
    KernelName(ScalarKind.F16, "nk_warpingprocrustes_packed_f16_best"),
]
"""`nk_warpingprocrustes_packed_*_best`."""

comptime WARPINGPROCRUSTES_PACKED_WORKSPACE_KERNELS: List[KernelName] = [
    KernelName(ScalarKind.F64, "nk_warpingprocrustes_packed_workspace_f64_best"),
    KernelName(ScalarKind.F32, "nk_warpingprocrustes_packed_workspace_f32_best"),
    KernelName(ScalarKind.F16, "nk_warpingprocrustes_packed_workspace_f16_best"),
]
"""`nk_warpingprocrustes_packed_workspace_*_best`."""

# region Packs


struct ShapesPackedMatrix[kind: ScalarKind, A: Allocator, HostA: Allocator = HeapAllocator](Movable):
    """Point clouds packed for the device of their allocators' stream, in a device block and a host block.

    The host block holds the sizes and poses, and a GPU writes the poses, so there it takes a pinned allocator.

    Parameters:
        kind: `F64`, `F32` or `F16`.
        A: Where the device block lives.
        HostA: Where the host block lives.
    """

    var _device: Vector[DType.uint8, Self.A]
    var _host: Vector[DType.uint8, Self.HostA]

    def __init__(out self, var allocator: Self.A, var host_allocator: Self.HostA):
        """A pack `assign` fills.

        Args:
            allocator: Where the device block lives.
            host_allocator: Where the host block lives: the heap on the CPU, pinned memory on a GPU.
        """
        comptime assert Self.A.vendor == Self.HostA.vendor, "both blocks are reached by one device"
        comptime assert Self.HostA.host_accessible, "the host reads the host block"
        self._device = Vector[DType.uint8](allocator^)
        self._host = Vector[DType.uint8](host_allocator^)

    def __init__(out self: ShapesPackedMatrix[Self.kind, HeapAllocator, HeapAllocator], allocator: HeapAllocator):
        """A pack `assign` fills, for the CPU.

        Args:
            allocator: Where both blocks live.
        """
        self = {allocator, allocator}

    def __init__[
        dtype: DType, points_origin: ImmOrigin, offsets_origin: ImmOrigin, //
    ](
        out self,
        points: Span[Scalar[dtype], points_origin],
        offsets: Span[UInt32, offsets_origin],
        var allocator: Self.A,
        var host_allocator: Self.HostA,
        stream: Stream[Self.A.vendor],
    ) raises Error:
        """A pack of every cloud, centered and turned onto its principal axes. Calls `nk_shapes_pack_*_best`.

        Parameters:
            dtype: The type of the coordinates, inferred.
            points_origin: Where the points live, inferred.
            offsets_origin: Where the offsets live, inferred.

        Args:
            points: Every cloud back to back, three interleaved coordinates a point, not needed once the stream is
                done.
            offsets: The first point of every cloud from zero, and the count of points, in host memory.
            allocator: Where the device block lives.
            host_allocator: Where the host block lives: the heap on the CPU, pinned memory on a GPU.
            stream: Where the pack will be used.

        Raises:
            `UNEXPECTED_DIMENSIONS` when the offsets decrease or end elsewhere than the points.
        """
        self = Self(allocator^, host_allocator^)
        self.assign(points, offsets, stream)

    def __init__[
        dtype: DType, points_origin: ImmOrigin, offsets_origin: ImmOrigin, //
    ](
        out self: ShapesPackedMatrix[Self.kind, HeapAllocator, HeapAllocator],
        points: Span[Scalar[dtype], points_origin],
        offsets: Span[UInt32, offsets_origin],
        allocator: HeapAllocator,
        stream: CPUStream,
    ) raises Error:
        """A pack of every cloud, centered and turned onto its principal axes, for the CPU. Calls
        `nk_shapes_pack_*_best`.

        Parameters:
            dtype: The type of the coordinates, inferred.
            points_origin: Where the points live, inferred.
            offsets_origin: Where the offsets live, inferred.

        Args:
            points: Every cloud back to back, three interleaved coordinates a point.
            offsets: The first point of every cloud from zero, and the count of points.
            allocator: Where both blocks live.
            stream: Where the pack will be used.

        Raises:
            `UNEXPECTED_DIMENSIONS` when the offsets decrease or end elsewhere than the points.
        """
        self = {allocator, allocator}
        self.assign(points, offsets, stream)

    def resize_uninitialized(mut self, workspace: Workspace) raises Error:
        """Makes room for `assign` over ranges of clouds.

        Args:
            workspace: Both sizes, as `shapes_pack_size` reports them.
        """
        self._device.resize_uninitialized(workspace.device.fastest_bytes)
        try:
            self._host.resize_uninitialized(workspace.host.fastest_bytes)
        except error:
            self._device.resize_uninitialized(0)
            raise error

    def assign[
        dtype: DType, points_origin: ImmOrigin, offsets_origin: ImmOrigin, //
    ](
        mut self,
        points: Span[Scalar[dtype], points_origin],
        offsets: Span[UInt32, offsets_origin],
        stream: Stream[Self.A.vendor],
    ) raises Error:
        """Centers every cloud and turns it onto its principal axes, resizing the pack to fit. Calls
        `nk_shapes_pack_*_best`.

        Parameters:
            dtype: The type of the coordinates, inferred.
            points_origin: Where the points live, inferred.
            offsets_origin: Where the offsets live, inferred.

        Args:
            points: Every cloud back to back, three interleaved coordinates a point, not needed once the stream is
                done.
            offsets: The first point of every cloud from zero, and the count of points, in host memory.
            stream: Where the pack will be used.

        Raises:
            `UNEXPECTED_DIMENSIONS` when the offsets decrease or end elsewhere than the points.
            `MISSING_KERNEL` when the pack was made for other capabilities than the stream's.
        """
        self.resize_uninitialized(shapes_pack_size[Self.kind](offsets, stream))
        try:
            self.assign(points, offsets, 0, len(offsets) - 1, stream)
        except error:
            self.resize_uninitialized(Workspace())
            raise error

    def assign[
        dtype: DType, points_origin: ImmOrigin, offsets_origin: ImmOrigin, //
    ](
        self,
        points: Span[Scalar[dtype], points_origin],
        offsets: Span[UInt32, offsets_origin],
        clouds_begin: Int,
        clouds_end: Int,
        stream: Stream[Self.A.vendor],
    ) raises Error:
        """Packs some clouds like the other `assign`, as each thread does over a range of its own. Calls
        `nk_shapes_pack_*_best`.

        Parameters:
            dtype: The type of the coordinates, inferred.
            points_origin: Where the points live, inferred.
            offsets_origin: Where the offsets live, inferred.

        Args:
            points: Every cloud of the pack, which is already of `shapes_pack_size` bytes.
            offsets: The first point of every cloud from zero, and the count of points, in host memory.
            clouds_begin: The first cloud to pack.
            clouds_end: The cloud after the last.
            stream: Where the pack will be used.

        Raises:
            `UNEXPECTED_DIMENSIONS` when the offsets end elsewhere than the points.
            `MISSING_KERNEL` for a pack made for other capabilities.
        """
        comptime points_kind = ScalarKind.of[dtype]()
        comptime assert points_kind == Self.kind, "the points and the pack hold different kinds"
        _require_packed(self._host, stream, "nk_shapes_pack")
        _require_packed(self._device, stream, "nk_shapes_pack")
        _require(len(offsets) > 0 and len(points) == Int(offsets[len(offsets) - 1]) * 3, "nk_shapes_pack")
        _check(
            stream.library()
            .symbols()
            .shapes_pack.kernel[Self.kind]()(
                _input(points),
                _input(offsets),
                len(offsets) - 1,
                _block_output(self._host),
                _block_output(self._device),
                clouds_begin,
                clouds_end,
                stream.capabilities(),
                stream.handle(),
            ),
            "nk_shapes_pack",
        )

    def assign_normalized[
        dtype: DType, points_origin: ImmOrigin, offsets_origin: ImmOrigin, //
    ](
        mut self,
        points: Span[Scalar[dtype], points_origin],
        offsets: Span[UInt32, offsets_origin],
        stream: Stream[Self.A.vendor],
    ) raises Error:
        """Centers every cloud and turns it onto its principal axes, divided by its root mean square radius, resizing
        the pack to fit. Calls `nk_shapes_pack_normalized_*_best`.

        Parameters:
            dtype: The type of the coordinates, inferred.
            points_origin: Where the points live, inferred.
            offsets_origin: Where the offsets live, inferred.

        Args:
            points: Every cloud back to back, three interleaved coordinates a point, not needed once the stream is
                done.
            offsets: The first point of every cloud from zero, and the count of points, in host memory.
            stream: Where the pack will be used.

        Raises:
            `UNEXPECTED_DIMENSIONS` when the offsets decrease or end elsewhere than the points.
            `MISSING_KERNEL` when the pack was made for other capabilities than the stream's.
        """
        self.resize_uninitialized(shapes_pack_size[Self.kind](offsets, stream))
        try:
            self.assign_normalized(points, offsets, 0, len(offsets) - 1, stream)
        except error:
            self.resize_uninitialized(Workspace())
            raise error

    def assign_normalized[
        dtype: DType, points_origin: ImmOrigin, offsets_origin: ImmOrigin, //
    ](
        self,
        points: Span[Scalar[dtype], points_origin],
        offsets: Span[UInt32, offsets_origin],
        clouds_begin: Int,
        clouds_end: Int,
        stream: Stream[Self.A.vendor],
    ) raises Error:
        """Packs some clouds like the other `assign_normalized`, as each thread does over a range of its own. Calls
        `nk_shapes_pack_normalized_*_best`.

        Parameters:
            dtype: The type of the coordinates, inferred.
            points_origin: Where the points live, inferred.
            offsets_origin: Where the offsets live, inferred.

        Args:
            points: Every cloud of the pack, which is already of `shapes_pack_size` bytes.
            offsets: The first point of every cloud from zero, and the count of points, in host memory.
            clouds_begin: The first cloud to pack.
            clouds_end: The cloud after the last.
            stream: Where the pack will be used.

        Raises:
            `UNEXPECTED_DIMENSIONS` when the offsets end elsewhere than the points.
            `MISSING_KERNEL` for a pack made for other capabilities.
        """
        comptime points_kind = ScalarKind.of[dtype]()
        comptime assert points_kind == Self.kind, "the points and the pack hold different kinds"
        _require_packed(self._host, stream, "nk_shapes_pack_normalized")
        _require_packed(self._device, stream, "nk_shapes_pack_normalized")
        _require(len(offsets) > 0 and len(points) == Int(offsets[len(offsets) - 1]) * 3, "nk_shapes_pack_normalized")
        _check(
            stream.library()
            .symbols()
            .shapes_pack_normalized.kernel[Self.kind]()(
                _input(points),
                _input(offsets),
                len(offsets) - 1,
                _block_output(self._host),
                _block_output(self._device),
                clouds_begin,
                clouds_end,
                stream.capabilities(),
                stream.handle(),
            ),
            "nk_shapes_pack_normalized",
        )


@fieldwise_init
struct ShapesPackedShape(ImplicitlyCopyable, TrivialRegisterPassable):
    """What a pack records about itself."""

    var clouds: Int
    """The packed clouds."""
    var largest_points: Int
    """The most points in any of them, which sizes workspaces."""
    var points: Int
    """The points of all of them."""


struct ShapesPackedPose[dtype: DType](Copyable):
    """What a pack records about one cloud.

    Parameters:
        dtype: `Float64` for packs of `F64` and `F32`, `Float32` for `F16`.
    """

    var points: Int
    """Its points."""
    var centroid: Array[Scalar[Self.dtype], 3]
    """The mean input point."""
    var frame: Array[Scalar[Self.dtype], 4]
    """The unit quaternion (x, y, z, w) rotating centered inputs onto the principal axes."""
    var scale: Scalar[Self.dtype]
    """What the rotated inputs were divided by."""
    var spreads: Array[Scalar[Self.dtype], 3]
    """The descending eigenvalues of the second moments."""
    var max_radius: Scalar[Self.dtype]
    """The largest distance from the centroid, as packed."""

    def __init__(out self):
        """A pose no call has filled."""
        self.points = 0
        self.centroid = Array[Scalar[Self.dtype], 3](fill=0)
        self.frame = Array[Scalar[Self.dtype], 4](fill=0)
        self.scale = 0
        self.spreads = Array[Scalar[Self.dtype], 3](fill=0)
        self.max_radius = 0


def shapes_pack_size[
    offsets_origin: ImmOrigin, //, kind: ScalarKind
](offsets: Span[UInt32, offsets_origin], stream: Stream[_]) raises Error -> Workspace:
    """Sizes both blocks of a pack. Calls `nk_shapes_pack_size_*_best`.

    Parameters:
        offsets_origin: Where the offsets live, inferred.
        kind: The kind of the points.

    Args:
        offsets: The first point of every cloud from zero, and the count of points.
        stream: Where the pack will be used.

    Returns:
        The bytes of the host block as the host part, and of the device block as the device part.
    """
    _require(len(offsets) > 0, "nk_shapes_pack_size")
    var workspace = Workspace()
    _check(
        stream.library()
        .symbols()
        .shapes_pack_size.kernel[kind]()(_input(offsets), len(offsets) - 1, _slot(workspace), stream.capabilities()),
        "nk_shapes_pack_size",
    )
    return workspace


def shapes_packed_shape(packed: ShapesPackedMatrix[_, _, _], stream: Stream[_]) raises Error -> ShapesPackedShape:
    """Reads the shape a pack records, from its host block without waiting. Calls `nk_shapes_packed_shape`.

    Args:
        packed: The pack.
        stream: Any stream of the library.

    Returns:
        The shape.

    Raises:
        `UNEXPECTED_DIMENSIONS` before the first `assign`.
    """
    _require(len(packed._host) > 0, "nk_shapes_packed_shape")
    var clouds = Int(0)
    var largest_points = Int(0)
    var points = Int(0)
    stream.library().symbols().shapes_packed_shape(
        _input(packed._host.span()), _slot(clouds), _slot(largest_points), _slot(points)
    )
    return ShapesPackedShape(clouds, largest_points, points)


def shapes_packed_poses[
    kind: ScalarKind, //
](packed: ShapesPackedMatrix[kind, _, _], index: Int, stream: Stream[_]) raises Error -> ShapesPackedPose[
    widened_output(kind)
]:
    """Reads one cloud's points and constants from the host block. Calls `nk_shapes_packed_poses_*_best`.

    Parameters:
        kind: The kind of the pack, inferred.

    Args:
        packed: The pack, whose own stream is done when that is a GPU's.
        index: The cloud.
        stream: Any stream of the library.

    Returns:
        The pose.

    Raises:
        `UNEXPECTED_DIMENSIONS` past the last cloud, or before the first `assign`.
    """
    _require(0 <= index < shapes_packed_shape(packed, stream).clouds, "nk_shapes_packed_poses")
    var pose = ShapesPackedPose[widened_output(kind)]()
    _check(
        stream.library()
        .symbols()
        .shapes_packed_poses.kernel[kind]()(
            _input(packed._host.span()),
            _slot(pose.points),
            _output_slot(pose.centroid),
            _output_slot(pose.frame),
            _output_slot(pose.scale),
            _output_slot(pose.spreads),
            _output_slot(pose.max_radius),
            index,
            index + 1,
        ),
        "nk_shapes_packed_poses",
    )
    return pose^


def shapes_unpack[
    dtype: DType, kind: ScalarKind, A: Allocator, HostA: Allocator, points_origin: MutOrigin, //
](
    packed: ShapesPackedMatrix[kind, A, HostA],
    index: Int,
    points: Span[Scalar[dtype], points_origin],
    stream: CPUStream,
) raises Error:
    """Restores one cloud at its place and scale. Calls `nk_shapes_unpack_*_best`, or `nk_shapes_unpack_f16_to_f32_best`
    for `Float32` points of an `F16` pack.

    Parameters:
        dtype: The type of the restored points, inferred.
        kind: The kind of the pack, inferred.
        A: Where the device block lives, inferred.
        HostA: Where the host block lives, inferred.
        points_origin: Where the points land, inferred.

    Args:
        packed: The pack, whose own stream is done when that is a GPU's.
        index: The cloud.
        points: Three interleaved coordinates for every point of the cloud.
        stream: A CPU stream, the only place packs unpack.

    Raises:
        `UNEXPECTED_DIMENSIONS` past the last cloud or when `points` is of another size.
    """
    comptime assert A.host_accessible, "the host cannot read device memory"
    comptime target = ScalarKind.of[dtype]()
    comptime widens = kind == ScalarKind.F16 and target == ScalarKind.F32
    comptime assert target == kind or widens, "the points and the pack hold different kinds"
    _require(len(points) == shapes_packed_poses(packed, index, stream).points * 3, "nk_shapes_unpack")
    ref symbols = stream.library().symbols()
    var host = _input(packed._host.span())
    var device = _input(packed._device.span())
    comptime if widens:
        _check(
            symbols.shapes_unpack_f16_to_f32(
                host, device, index, _output(points), stream.capabilities(), stream.handle()
            ),
            "nk_shapes_unpack_f16_to_f32",
        )
    else:
        _check(
            symbols.shapes_unpack.kernel[kind]()(
                host, device, index, _output(points), stream.capabilities(), stream.handle()
            ),
            "nk_shapes_unpack",
        )


@inline(.always)
def _block_output(block: Vector[DType.uint8, _]) -> Output:
    """Threads pack disjoint ranges of one pack, so it is written through a shared reference."""
    return _input(block.device_span()).unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]()


# endregion Packs

# region Shared Calls


@inline(.always)
def _limit[T: AnyType, origin: ImmOrigin, //](ref[origin] value: T) -> Input:
    return Pointer(to=value).unsafe_bitcast[NoneType]().unsafe_origin_cast[ImmAnyOrigin]()


# endregion Shared Calls

# region Distances


def rmsds_packed[
    A: Allocator,
    B: Allocator,
    kind: ScalarKind,
    result_kind: ScalarKind,
    //,
](
    a: ShapesPackedMatrix[kind, A, _],
    b: ShapesPackedMatrix[kind, B, _],
    results: MatrixSpan[result_kind, _],
    stream: Stream[A.vendor],
    *,
    rows_begin: Int = 0,
    rows_end: Int = Int.max,
) raises Error:
    """Measures the root mean square deviation of matched points after the best rotation.

    Calls `nk_rmsds_packed_*_best`.

    Parameters:
        A: Where the first pack lives, inferred.
        B: Where the second lives, on the same vendor, inferred.
        kind: The kind of both packs, inferred.
        result_kind: The kind of the results, inferred.

    Args:
        a: The row clouds.
        b: The column clouds, of as many points each as the row clouds.
        results: One row per row cloud and one column per column cloud, whole even when only some rows are written.
        stream: Where to compute.
        rows_begin: The first row to write, as each thread takes a range of its own.
        rows_end: The row after the last, clamped to the row clouds.

    Raises:
        `UNEXPECTED_DIMENSIONS` when the shapes disagree.
        `MISSING_KERNEL` for a pack made for other capabilities.
    """
    comptime assert A.vendor == B.vendor, "both packs belong to one vendor"
    comptime distance_kind = ScalarKind.of[widened_output(kind)]()
    comptime assert result_kind == distance_kind, "the results are of another kind"
    _require_packed(a._device, stream, "nk_rmsds_packed")
    _require_packed(b._device, stream, "nk_rmsds_packed")
    var rows = shapes_packed_shape(a, stream).clouds
    var columns = shapes_packed_shape(b, stream).clouds
    _require(results.rows == rows and results.columns == columns, "nk_rmsds_packed")
    _check(
        stream.library()
        .symbols()
        .rmsds_packed.kernel[kind]()(
            _input(a._host.span()),
            _input(a._device.device_span()),
            _input(b._host.span()),
            _input(b._device.device_span()),
            results._output(),
            results.stride_bytes,
            rows_begin,
            rows_end,
            stream.capabilities(),
            stream.handle(),
        ),
        "nk_rmsds_packed",
    )


def hausdorffs_packed[
    A: Allocator,
    B: Allocator,
    kind: ScalarKind,
    result_kind: ScalarKind,
    limit_dtype: DType,
    rotations_origin: MutOrigin,
    //,
](
    a: ShapesPackedMatrix[kind, A, _],
    b: ShapesPackedMatrix[kind, B, _],
    results: MatrixSpan[result_kind, _],
    rotations: Span[Float32, rotations_origin],
    limit: Scalar[limit_dtype],
    stream: Stream[A.vendor],
    *,
    rows_begin: Int = 0,
    rows_end: Int = Int.max,
) raises Error:
    """Measures the largest distance from a point to its nearest one in the other cloud, over 8 axis flips.

    Calls `nk_hausdorffs_packed_*_best`.

    Parameters:
        A: Where the first pack lives, inferred.
        B: Where the second lives, on the same vendor, inferred.
        kind: The kind of both packs, inferred.
        result_kind: The kind of the results, inferred.
        limit_dtype: The type of the results, inferred.
        rotations_origin: Where the rotations land, inferred.

    Args:
        a: The row clouds.
        b: The column clouds.
        results: One row per row cloud and one column per column cloud, whole even when only some rows are written.
        rotations: Nine row-major values for every row and column, taking the column's cloud onto the row's, or none.
        limit: Distances past it may stop early at a lower bound that is also past it.
        stream: Where to compute.
        rows_begin: The first row to write, as each thread takes a range of its own.
        rows_end: The row after the last, clamped to the row clouds.

    Raises:
        `UNEXPECTED_DIMENSIONS` when the shapes disagree.
        `MISSING_KERNEL` for a pack made for other capabilities.
    """
    comptime assert A.vendor == B.vendor, "both packs belong to one vendor"
    comptime distance_kind = ScalarKind.of[widened_output(kind)]()
    comptime assert result_kind == distance_kind, "the results are of another kind"
    comptime assert limit_dtype == widened_output(kind), "the limit is of another type than the results"
    _require_packed(a._device, stream, "nk_hausdorffs_packed")
    _require_packed(b._device, stream, "nk_hausdorffs_packed")
    var rows = shapes_packed_shape(a, stream).clouds
    var columns = shapes_packed_shape(b, stream).clouds
    _require(
        results.rows == rows
        and results.columns == columns
        and (len(rotations) == 0 or len(rotations) == rows * columns * 9),
        "nk_hausdorffs_packed",
    )
    _check(
        stream.library()
        .symbols()
        .hausdorffs_packed.kernel[kind]()(
            _input(a._host.span()),
            _input(a._device.device_span()),
            _input(b._host.span()),
            _input(b._device.device_span()),
            results._output(),
            results.stride_bytes,
            rows_begin,
            rows_end,
            _optional_output(rotations),
            _limit(limit),
            stream.capabilities(),
            stream.handle(),
        ),
        "nk_hausdorffs_packed",
    )


def chamfers_packed_workspace[
    kind: ScalarKind
](row_points: Int, column_points: Int, stream: Stream[_]) raises Error -> Workspace:
    """Sizes the scratch of `chamfers_packed`. Calls `nk_chamfers_packed_workspace_*_best`.

    Parameters:
        kind: The kind of the packs.

    Args:
        row_points: The most points in a row cloud, as `shapes_packed_shape` reports.
        column_points: The most points in a column cloud.
        stream: Where the call will compute.

    Returns:
        The bytes one call takes; all zero when it takes none.
    """
    var workspace = Workspace()
    _check(
        stream.library()
        .symbols()
        .chamfers_packed_workspace.kernel[kind]()(
            row_points, column_points, _slot(workspace), stream.capabilities(), stream.handle()
        ),
        "nk_chamfers_packed_workspace",
    )
    return workspace


def chamfers_packed[
    A: Allocator,
    B: Allocator,
    kind: ScalarKind,
    result_kind: ScalarKind,
    limit_dtype: DType,
    workspace_origin: MutOrigin,
    rotations_origin: MutOrigin,
    //,
](
    a: ShapesPackedMatrix[kind, A, _],
    b: ShapesPackedMatrix[kind, B, _],
    results: MatrixSpan[result_kind, _],
    rotations: Span[Float32, rotations_origin],
    limit: Scalar[limit_dtype],
    workspace: Span[UInt8, workspace_origin],
    stream: Stream[A.vendor],
    *,
    rows_begin: Int = 0,
    rows_end: Int = Int.max,
) raises Error:
    """Measures the mean distance from a point to its nearest one in the other cloud, over 8 axis flips.

    Calls `nk_chamfers_packed_*_best`.

    Parameters:
        A: Where the first pack lives, inferred.
        B: Where the second lives, on the same vendor, inferred.
        kind: The kind of both packs, inferred.
        result_kind: The kind of the results, inferred.
        limit_dtype: The type of the results, inferred.
        workspace_origin: Where the scratch lives, inferred.
        rotations_origin: Where the rotations land, inferred.

    Args:
        a: The row clouds.
        b: The column clouds.
        results: One row per row cloud and one column per column cloud, whole even when only some rows are written.
        rotations: Nine row-major values for every row and column, taking the column's cloud onto the row's, or none.
        limit: Distances past it may stop early at a lower bound that is also past it.
        workspace: Scratch of this call alone, as `chamfers_packed_workspace` sizes it.
        stream: Where to compute.
        rows_begin: The first row to write, as each thread takes a range of its own.
        rows_end: The row after the last, clamped to the row clouds.

    Raises:
        `UNEXPECTED_DIMENSIONS` when the shapes disagree.
        `MISSING_KERNEL` for a pack made for other capabilities.
    """
    comptime assert A.vendor == B.vendor, "both packs belong to one vendor"
    comptime distance_kind = ScalarKind.of[widened_output(kind)]()
    comptime assert result_kind == distance_kind, "the results are of another kind"
    comptime assert limit_dtype == widened_output(kind), "the limit is of another type than the results"
    _require_packed(a._device, stream, "nk_chamfers_packed")
    _require_packed(b._device, stream, "nk_chamfers_packed")
    var rows = shapes_packed_shape(a, stream).clouds
    var columns = shapes_packed_shape(b, stream).clouds
    _require(
        results.rows == rows
        and results.columns == columns
        and (len(rotations) == 0 or len(rotations) == rows * columns * 9),
        "nk_chamfers_packed",
    )
    _check(
        stream.library()
        .symbols()
        .chamfers_packed.kernel[kind]()(
            _input(a._host.span()),
            _input(a._device.device_span()),
            _input(b._host.span()),
            _input(b._device.device_span()),
            results._output(),
            results.stride_bytes,
            rows_begin,
            rows_end,
            _optional_output(rotations),
            _limit(limit),
            _output(workspace),
            len(workspace),
            stream.capabilities(),
            stream.handle(),
        ),
        "nk_chamfers_packed",
    )


def wassersteinprocrustes_packed_workspace[
    kind: ScalarKind
](row_points: Int, column_points: Int, stream: Stream[_]) raises Error -> Workspace:
    """Sizes the scratch of `wassersteinprocrustes_packed`. Calls `nk_wassersteinprocrustes_packed_workspace_*_best`.

    Parameters:
        kind: The kind of the packs.

    Args:
        row_points: The most points in a row cloud, as `shapes_packed_shape` reports.
        column_points: The most points in a column cloud.
        stream: Where the call will compute.

    Returns:
        The bytes one call takes; all zero when it takes none.
    """
    var workspace = Workspace()
    _check(
        stream.library()
        .symbols()
        .wassersteinprocrustes_packed_workspace.kernel[kind]()(
            row_points, column_points, _slot(workspace), stream.capabilities(), stream.handle()
        ),
        "nk_wassersteinprocrustes_packed_workspace",
    )
    return workspace


def wassersteinprocrustes_packed[
    A: Allocator,
    B: Allocator,
    kind: ScalarKind,
    result_kind: ScalarKind,
    workspace_origin: MutOrigin,
    rotations_origin: MutOrigin,
    //,
](
    a: ShapesPackedMatrix[kind, A, _],
    b: ShapesPackedMatrix[kind, B, _],
    results: MatrixSpan[result_kind, _],
    rotations: Span[Float32, rotations_origin],
    workspace: Span[UInt8, workspace_origin],
    stream: Stream[A.vendor],
    *,
    rows_begin: Int = 0,
    rows_end: Int = Int.max,
) raises Error:
    """Measures the cost of transporting one cloud onto the other after the best rotation or reflection.

    Calls `nk_wassersteinprocrustes_packed_*_best`.

    Parameters:
        A: Where the first pack lives, inferred.
        B: Where the second lives, on the same vendor, inferred.
        kind: The kind of both packs, inferred.
        result_kind: The kind of the results, inferred.
        workspace_origin: Where the scratch lives, inferred.
        rotations_origin: Where the rotations land, inferred.

    Args:
        a: The row clouds.
        b: The column clouds.
        results: One row per row cloud and one column per column cloud, whole even when only some rows are written.
        rotations: Nine row-major values for every row and column, taking the column's cloud onto the row's, or none.
        workspace: Scratch of this call alone, as `wassersteinprocrustes_packed_workspace` sizes it.
        stream: Where to compute.
        rows_begin: The first row to write, as each thread takes a range of its own.
        rows_end: The row after the last, clamped to the row clouds.

    Raises:
        `UNEXPECTED_DIMENSIONS` when the shapes disagree.
        `MISSING_KERNEL` for a pack made for other capabilities.
    """
    comptime assert A.vendor == B.vendor, "both packs belong to one vendor"
    comptime distance_kind = ScalarKind.of[widened_output(kind)]()
    comptime assert result_kind == distance_kind, "the results are of another kind"
    _require_packed(a._device, stream, "nk_wassersteinprocrustes_packed")
    _require_packed(b._device, stream, "nk_wassersteinprocrustes_packed")
    var rows = shapes_packed_shape(a, stream).clouds
    var columns = shapes_packed_shape(b, stream).clouds
    _require(
        results.rows == rows
        and results.columns == columns
        and (len(rotations) == 0 or len(rotations) == rows * columns * 9),
        "nk_wassersteinprocrustes_packed",
    )
    _check(
        stream.library()
        .symbols()
        .wassersteinprocrustes_packed.kernel[kind]()(
            _input(a._host.span()),
            _input(a._device.device_span()),
            _input(b._host.span()),
            _input(b._device.device_span()),
            results._output(),
            results.stride_bytes,
            rows_begin,
            rows_end,
            _optional_output(rotations),
            _output(workspace),
            len(workspace),
            stream.capabilities(),
            stream.handle(),
        ),
        "nk_wassersteinprocrustes_packed",
    )


def gromovwassersteins_packed_workspace[
    kind: ScalarKind
](row_points: Int, column_points: Int, stream: Stream[_]) raises Error -> Workspace:
    """Sizes the scratch of `gromovwassersteins_packed`. Calls `nk_gromovwassersteins_packed_workspace_*_best`.

    Parameters:
        kind: The kind of the packs.

    Args:
        row_points: The most points in a row cloud, as `shapes_packed_shape` reports.
        column_points: The most points in a column cloud.
        stream: Where the call will compute.

    Returns:
        The bytes one call takes; all zero when it takes none.
    """
    var workspace = Workspace()
    _check(
        stream.library()
        .symbols()
        .gromovwassersteins_packed_workspace.kernel[kind]()(
            row_points, column_points, _slot(workspace), stream.capabilities(), stream.handle()
        ),
        "nk_gromovwassersteins_packed_workspace",
    )
    return workspace


def gromovwassersteins_packed[
    A: Allocator,
    B: Allocator,
    kind: ScalarKind,
    result_kind: ScalarKind,
    workspace_origin: MutOrigin,
    rotations_origin: MutOrigin,
    //,
](
    a: ShapesPackedMatrix[kind, A, _],
    b: ShapesPackedMatrix[kind, B, _],
    results: MatrixSpan[result_kind, _],
    rotations: Span[Float32, rotations_origin],
    workspace: Span[UInt8, workspace_origin],
    stream: Stream[A.vendor],
    *,
    rows_begin: Int = 0,
    rows_end: Int = Int.max,
) raises Error:
    """Measures the cost of transporting between the distance matrices of the two clouds.

    Calls `nk_gromovwassersteins_packed_*_best`.

    Parameters:
        A: Where the first pack lives, inferred.
        B: Where the second lives, on the same vendor, inferred.
        kind: The kind of both packs, inferred.
        result_kind: The kind of the results, inferred.
        workspace_origin: Where the scratch lives, inferred.
        rotations_origin: Where the rotations land, inferred.

    Args:
        a: The row clouds.
        b: The column clouds.
        results: One row per row cloud and one column per column cloud, whole even when only some rows are written.
        rotations: Nine row-major values for every row and column, taking the column's cloud onto the row's, or none.
        workspace: Scratch of this call alone, as `gromovwassersteins_packed_workspace` sizes it.
        stream: Where to compute.
        rows_begin: The first row to write, as each thread takes a range of its own.
        rows_end: The row after the last, clamped to the row clouds.

    Raises:
        `UNEXPECTED_DIMENSIONS` when the shapes disagree.
        `MISSING_KERNEL` for a pack made for other capabilities.
    """
    comptime assert A.vendor == B.vendor, "both packs belong to one vendor"
    comptime distance_kind = ScalarKind.of[widened_output(kind)]()
    comptime assert result_kind == distance_kind, "the results are of another kind"
    _require_packed(a._device, stream, "nk_gromovwassersteins_packed")
    _require_packed(b._device, stream, "nk_gromovwassersteins_packed")
    var rows = shapes_packed_shape(a, stream).clouds
    var columns = shapes_packed_shape(b, stream).clouds
    _require(
        results.rows == rows
        and results.columns == columns
        and (len(rotations) == 0 or len(rotations) == rows * columns * 9),
        "nk_gromovwassersteins_packed",
    )
    _check(
        stream.library()
        .symbols()
        .gromovwassersteins_packed.kernel[kind]()(
            _input(a._host.span()),
            _input(a._device.device_span()),
            _input(b._host.span()),
            _input(b._device.device_span()),
            results._output(),
            results.stride_bytes,
            rows_begin,
            rows_end,
            _optional_output(rotations),
            _output(workspace),
            len(workspace),
            stream.capabilities(),
            stream.handle(),
        ),
        "nk_gromovwassersteins_packed",
    )


def warpingprocrustes_packed_workspace[
    kind: ScalarKind
](row_points: Int, column_points: Int, stream: Stream[_]) raises Error -> Workspace:
    """Sizes the scratch of `warpingprocrustes_packed`. Calls `nk_warpingprocrustes_packed_workspace_*_best`.

    Parameters:
        kind: The kind of the packs.

    Args:
        row_points: The most points in a row cloud, as `shapes_packed_shape` reports.
        column_points: The most points in a column cloud.
        stream: Where the call will compute.

    Returns:
        The bytes one call takes; all zero when it takes none.
    """
    var workspace = Workspace()
    _check(
        stream.library()
        .symbols()
        .warpingprocrustes_packed_workspace.kernel[kind]()(
            row_points, column_points, _slot(workspace), stream.capabilities(), stream.handle()
        ),
        "nk_warpingprocrustes_packed_workspace",
    )
    return workspace


def warpingprocrustes_packed[
    A: Allocator,
    B: Allocator,
    kind: ScalarKind,
    result_kind: ScalarKind,
    workspace_origin: MutOrigin,
    rotations_origin: MutOrigin,
    //,
](
    a: ShapesPackedMatrix[kind, A, _],
    b: ShapesPackedMatrix[kind, B, _],
    results: MatrixSpan[result_kind, _],
    rotations: Span[Float32, rotations_origin],
    workspace: Span[UInt8, workspace_origin],
    stream: Stream[A.vendor],
    *,
    rows_begin: Int = 0,
    rows_end: Int = Int.max,
) raises Error:
    """Measures the cost of warping one ordered chain onto the other after the best rigid fit.

    Calls `nk_warpingprocrustes_packed_*_best`.

    Parameters:
        A: Where the first pack lives, inferred.
        B: Where the second lives, on the same vendor, inferred.
        kind: The kind of both packs, inferred.
        result_kind: The kind of the results, inferred.
        workspace_origin: Where the scratch lives, inferred.
        rotations_origin: Where the rotations land, inferred.

    Args:
        a: The row clouds.
        b: The column clouds.
        results: One row per row cloud and one column per column cloud, whole even when only some rows are written.
        rotations: Nine row-major values for every row and column, taking the column's cloud onto the row's, or none.
        workspace: Scratch of this call alone, as `warpingprocrustes_packed_workspace` sizes it.
        stream: Where to compute.
        rows_begin: The first row to write, as each thread takes a range of its own.
        rows_end: The row after the last, clamped to the row clouds.

    Raises:
        `UNEXPECTED_DIMENSIONS` when the shapes disagree.
        `MISSING_KERNEL` for a pack made for other capabilities.
    """
    comptime assert A.vendor == B.vendor, "both packs belong to one vendor"
    comptime distance_kind = ScalarKind.of[widened_output(kind)]()
    comptime assert result_kind == distance_kind, "the results are of another kind"
    _require_packed(a._device, stream, "nk_warpingprocrustes_packed")
    _require_packed(b._device, stream, "nk_warpingprocrustes_packed")
    var rows = shapes_packed_shape(a, stream).clouds
    var columns = shapes_packed_shape(b, stream).clouds
    _require(
        results.rows == rows
        and results.columns == columns
        and (len(rotations) == 0 or len(rotations) == rows * columns * 9),
        "nk_warpingprocrustes_packed",
    )
    _check(
        stream.library()
        .symbols()
        .warpingprocrustes_packed.kernel[kind]()(
            _input(a._host.span()),
            _input(a._device.device_span()),
            _input(b._host.span()),
            _input(b._device.device_span()),
            results._output(),
            results.stride_bytes,
            rows_begin,
            rows_end,
            _optional_output(rotations),
            _output(workspace),
            len(workspace),
            stream.capabilities(),
            stream.handle(),
        ),
        "nk_warpingprocrustes_packed",
    )


# endregion Distances
