"""Distances between points on the Earth, and lines of sight over its terrain.

File: mojo/numkong/geospatial.mojo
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
    _check,
    _input,
    _optional_input,
    _output,
    _require,
    _slot,
)

# region Signatures

comptime Sqeuclideans3dKernel = def(Input, Size, Input, Size, Output, Size, Capability, StreamHandle) thin abi(
    "C"
) -> c_int
"""The row points and their count, the column points and theirs, and the results and their stride."""

comptime GeodesicsPackSizeKernel = def(Size, Pointer[Workspace, MutAnyOrigin], Capability) thin abi("C") -> c_int
"""The points, and the size of their pack as its device part."""

comptime GeodesicsPackKernel = def(Input, Input, Size, Output, Capability, StreamHandle) thin abi("C") -> c_int
"""The latitudes, the longitudes, their count, and the pack."""

comptime GeodesicsPackedShapeKernel = def(Input, Pointer[Size, MutAnyOrigin], Capability, StreamHandle) thin abi(
    "C"
) -> c_int
"""A pack and its points."""

comptime GeodesicsPackedKernel = def(Input, Size, Input, Size, Output, Size, Capability, StreamHandle) thin abi(
    "C"
) -> c_int
"""The packed rows and their count, the packed columns and theirs, and the results and their stride."""

comptime TerrainPackSizeKernel = def(Size, Size, Pointer[Workspace, MutAnyOrigin], Capability) thin abi("C") -> c_int
"""The rows and columns of the grid, and the size of its pack as its device part."""

comptime TerrainPackKernel = def(Input, Size, Size, Size, Float64, Float64, Output, Capability, StreamHandle) thin abi(
    "C"
) -> c_int
"""The heights, their rows, columns and stride, the metres of a row and of a column, and the pack."""

comptime TerrainPackedShapeKernel = def(
    Input, Pointer[Size, MutAnyOrigin], Pointer[Size, MutAnyOrigin], Capability, StreamHandle
) thin abi("C") -> c_int
"""A pack, and the rows and columns of its grid."""

comptime TerrainHeightsPackedKernel = def(Input, Input, Input, Size, Output, Capability, StreamHandle) thin abi(
    "C"
) -> c_int
"""The heights, their pack, the points, their count, and the results."""

comptime ClearancesPackedKernel = def(
    Input, Input, Input, Optional[Input], Size, Input, Size, Float64, Output, Size, Capability, StreamHandle
) thin abi("C") -> c_int
"""The heights, their pack, the viewpoints, their views and count, the targets and theirs, the refraction, and the
results and their stride."""

# endregion Signatures

comptime SQEUCLIDEANS3D_KERNELS: List[KernelName] = [
    KernelName(ScalarKind.F64, "nk_sqeuclideans3d_f64_best"),
    KernelName(ScalarKind.I32, "nk_sqeuclideans3d_i32_best"),
]
"""`nk_sqeuclideans3d_*_best`."""

# region Points


def sqeuclideans3d[
    dtype: DType, result_kind: ScalarKind, a_origin: ImmOrigin, b_origin: ImmOrigin, //
](
    a: Span[Scalar[dtype], a_origin],
    b: Span[Scalar[dtype], b_origin],
    results: MatrixSpan[result_kind, _],
    stream: Stream[_],
) raises Error:
    """Measures the squared distance between every two points in space. Calls `nk_sqeuclideans3d_*_best`.

    Parameters:
        dtype: `Int32` or `Float64`, inferred.
        result_kind: `U64` for `Int32` points and `F64` for `Float64` ones, inferred.
        a_origin: Where the row points live, inferred.
        b_origin: Where the column points live, inferred.

    Args:
        a: The row points, three interleaved coordinates each.
        b: The column points, three interleaved coordinates each.
        results: One row per point of `a`, and one column per point of `b`.
        stream: Where to compute.

    Raises:
        `UNEXPECTED_DIMENSIONS` when the shapes disagree.
    """
    comptime kind = ScalarKind.of[dtype]()
    comptime square_kind = ScalarKind.U64 if kind == ScalarKind.I32 else ScalarKind.F64
    comptime assert result_kind == square_kind, "the results are of another kind"
    _require(len(a) == results.rows * 3 and len(b) == results.columns * 3, "nk_sqeuclideans3d")
    _check(
        stream.library()
        .symbols()
        .sqeuclideans3d.kernel[kind]()(
            _input(a),
            results.rows,
            _input(b),
            results.columns,
            results._output(),
            results.stride_bytes,
            stream.capabilities(),
            stream.handle(),
        ),
        "nk_sqeuclideans3d",
    )


@fieldwise_init
struct GeospatialPackedShape(ImplicitlyCopyable, TrivialRegisterPassable):
    """What a Haversine or Vincenty pack records about itself."""

    var points: Int
    """The packed points."""


struct HaversinesPackedMatrix[A: Allocator](Movable):
    """Points packed as unit vectors on the mean sphere of the Earth.

    Parameters:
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
        latitudes_origin: ImmOrigin, longitudes_origin: ImmOrigin, //
    ](
        out self,
        latitudes: Span[Float64, latitudes_origin],
        longitudes: Span[Float64, longitudes_origin],
        var allocator: Self.A,
        stream: Stream[Self.A.vendor],
    ) raises Error:
        """A pack of points given in radians. Calls `nk_haversines_pack_f64_best`.

        Parameters:
            latitudes_origin: Where the latitudes live, inferred.
            longitudes_origin: Where the longitudes live, inferred.

        Args:
            latitudes: The latitudes, not needed once the stream is done.
            longitudes: The longitude of each.
            allocator: Where its bytes live.
            stream: Where the pack will be used.

        Raises:
            `UNEXPECTED_DIMENSIONS` when the lengths differ.
        """
        self = Self(allocator^)
        self.assign(latitudes, longitudes, stream)

    def assign[
        latitudes_origin: ImmOrigin, longitudes_origin: ImmOrigin, //
    ](
        mut self,
        latitudes: Span[Float64, latitudes_origin],
        longitudes: Span[Float64, longitudes_origin],
        stream: Stream[Self.A.vendor],
    ) raises Error:
        """Packs points given in radians, resizing the pack to fit. Calls `nk_haversines_pack_f64_best`.

        Parameters:
            latitudes_origin: Where the latitudes live, inferred.
            longitudes_origin: Where the longitudes live, inferred.

        Args:
            latitudes: The latitudes, not needed once the stream is done.
            longitudes: The longitude of each.
            stream: Where the pack will be used.

        Raises:
            `UNEXPECTED_DIMENSIONS` when the lengths differ.
            `MISSING_KERNEL` for a pack made for other capabilities.
        """
        _require(len(latitudes) == len(longitudes), "nk_haversines_pack")
        self._storage.resize_uninitialized(haversines_pack_size(len(latitudes), stream))
        try:
            _require_packed(self._storage, stream, "nk_haversines_pack")
            _check(
                stream.library()
                .symbols()
                .haversines_pack(
                    _input(latitudes),
                    _input(longitudes),
                    len(latitudes),
                    _output(self._storage.device_span()),
                    stream.capabilities(),
                    stream.handle(),
                ),
                "nk_haversines_pack",
            )
        except error:
            self._storage.resize_uninitialized(0)
            raise error


def haversines_pack_size(points: Int, stream: Stream[_]) raises Error -> Int:
    """Sizes the pack of some points. Calls `nk_haversines_pack_size_f64_best`.

    Args:
        points: The points to pack.
        stream: Where the pack will be used.

    Returns:
        Its bytes.
    """
    var workspace = Workspace()
    _check(
        stream.library().symbols().haversines_pack_size(points, _slot(workspace), stream.capabilities()),
        "nk_haversines_pack_size",
    )
    return workspace.device.fastest_bytes


def haversines_packed_shape[
    A: Allocator, //
](packed: HaversinesPackedMatrix[A], stream: Stream[A.vendor]) raises Error -> GeospatialPackedShape:
    """Reads the shape a pack records, waiting for a GPU stream. Calls `nk_haversines_packed_shape_f64_best`.

    Parameters:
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
    _require_packed(packed._storage, stream, "nk_haversines_packed_shape")
    var points = Int(0)
    _check(
        stream.library()
        .symbols()
        .haversines_packed_shape(
            _input(packed._storage.device_span()), _slot(points), stream.capabilities(), stream.handle()
        ),
        "nk_haversines_packed_shape",
    )
    return GeospatialPackedShape(points)


def haversines_packed[
    A: Allocator, B: Allocator, result_kind: ScalarKind, //
](
    a: HaversinesPackedMatrix[A],
    b: HaversinesPackedMatrix[B],
    results: MatrixSpan[result_kind, _],
    stream: Stream[A.vendor],
) raises Error:
    """Measures great-circle metres on the mean sphere between every two points.

    Calls `nk_haversines_packed_f64_best`.

    Parameters:
        A: Where the first pack lives, inferred.
        B: Where the second lives, on the same vendor, inferred.
        result_kind: `F64`, inferred.

    Args:
        a: The row points.
        b: The column points.
        results: One row per row point, and one column per column point, which a GPU trusts.
        stream: Where to compute.

    Raises:
        `UNEXPECTED_DIMENSIONS` before both are packed.
        `MISSING_KERNEL` for a pack made for other capabilities.
    """
    comptime assert A.vendor == B.vendor, "both packs belong to one vendor"
    comptime assert result_kind == ScalarKind.F64, "the results are F64"
    _require_packed(a._storage, stream, "nk_haversines_packed")
    _require_packed(b._storage, stream, "nk_haversines_packed")
    _check(
        stream.library()
        .symbols()
        .haversines_packed(
            _input(a._storage.device_span()),
            results.rows,
            _input(b._storage.device_span()),
            results.columns,
            results._output(),
            results.stride_bytes,
            stream.capabilities(),
            stream.handle(),
        ),
        "nk_haversines_packed",
    )


struct VincentysPackedMatrix[A: Allocator](Movable):
    """Points packed for geodesics on the WGS-84 ellipsoid.

    Parameters:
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
        latitudes_origin: ImmOrigin, longitudes_origin: ImmOrigin, //
    ](
        out self,
        latitudes: Span[Float64, latitudes_origin],
        longitudes: Span[Float64, longitudes_origin],
        var allocator: Self.A,
        stream: Stream[Self.A.vendor],
    ) raises Error:
        """A pack of points given in radians. Calls `nk_vincentys_pack_f64_best`.

        Parameters:
            latitudes_origin: Where the latitudes live, inferred.
            longitudes_origin: Where the longitudes live, inferred.

        Args:
            latitudes: The latitudes, not needed once the stream is done.
            longitudes: The longitude of each.
            allocator: Where its bytes live.
            stream: Where the pack will be used.

        Raises:
            `UNEXPECTED_DIMENSIONS` when the lengths differ.
        """
        self = Self(allocator^)
        self.assign(latitudes, longitudes, stream)

    def assign[
        latitudes_origin: ImmOrigin, longitudes_origin: ImmOrigin, //
    ](
        mut self,
        latitudes: Span[Float64, latitudes_origin],
        longitudes: Span[Float64, longitudes_origin],
        stream: Stream[Self.A.vendor],
    ) raises Error:
        """Packs points given in radians, resizing the pack to fit. Calls `nk_vincentys_pack_f64_best`.

        Parameters:
            latitudes_origin: Where the latitudes live, inferred.
            longitudes_origin: Where the longitudes live, inferred.

        Args:
            latitudes: The latitudes, not needed once the stream is done.
            longitudes: The longitude of each.
            stream: Where the pack will be used.

        Raises:
            `UNEXPECTED_DIMENSIONS` when the lengths differ.
            `MISSING_KERNEL` for a pack made for other capabilities.
        """
        _require(len(latitudes) == len(longitudes), "nk_vincentys_pack")
        self._storage.resize_uninitialized(vincentys_pack_size(len(latitudes), stream))
        try:
            _require_packed(self._storage, stream, "nk_vincentys_pack")
            _check(
                stream.library()
                .symbols()
                .vincentys_pack(
                    _input(latitudes),
                    _input(longitudes),
                    len(latitudes),
                    _output(self._storage.device_span()),
                    stream.capabilities(),
                    stream.handle(),
                ),
                "nk_vincentys_pack",
            )
        except error:
            self._storage.resize_uninitialized(0)
            raise error


def vincentys_pack_size(points: Int, stream: Stream[_]) raises Error -> Int:
    """Sizes the pack of some points. Calls `nk_vincentys_pack_size_f64_best`.

    Args:
        points: The points to pack.
        stream: Where the pack will be used.

    Returns:
        Its bytes.
    """
    var workspace = Workspace()
    _check(
        stream.library().symbols().vincentys_pack_size(points, _slot(workspace), stream.capabilities()),
        "nk_vincentys_pack_size",
    )
    return workspace.device.fastest_bytes


def vincentys_packed_shape[
    A: Allocator, //
](packed: VincentysPackedMatrix[A], stream: Stream[A.vendor]) raises Error -> GeospatialPackedShape:
    """Reads the shape a pack records, waiting for a GPU stream. Calls `nk_vincentys_packed_shape_f64_best`.

    Parameters:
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
    _require_packed(packed._storage, stream, "nk_vincentys_packed_shape")
    var points = Int(0)
    _check(
        stream.library()
        .symbols()
        .vincentys_packed_shape(
            _input(packed._storage.device_span()), _slot(points), stream.capabilities(), stream.handle()
        ),
        "nk_vincentys_packed_shape",
    )
    return GeospatialPackedShape(points)


def vincentys_packed[
    A: Allocator, B: Allocator, result_kind: ScalarKind, //
](
    a: VincentysPackedMatrix[A],
    b: VincentysPackedMatrix[B],
    results: MatrixSpan[result_kind, _],
    stream: Stream[A.vendor],
) raises Error:
    """Measures geodesic metres on the WGS-84 ellipsoid between every two points.

    Calls `nk_vincentys_packed_f64_best`.

    Parameters:
        A: Where the first pack lives, inferred.
        B: Where the second lives, on the same vendor, inferred.
        result_kind: `F64`, inferred.

    Args:
        a: The row points.
        b: The column points.
        results: One row per row point, and one column per column point, which a GPU trusts.
        stream: Where to compute.

    Raises:
        `UNEXPECTED_DIMENSIONS` before both are packed.
        `MISSING_KERNEL` for a pack made for other capabilities.
    """
    comptime assert A.vendor == B.vendor, "both packs belong to one vendor"
    comptime assert result_kind == ScalarKind.F64, "the results are F64"
    _require_packed(a._storage, stream, "nk_vincentys_packed")
    _require_packed(b._storage, stream, "nk_vincentys_packed")
    _check(
        stream.library()
        .symbols()
        .vincentys_packed(
            _input(a._storage.device_span()),
            results.rows,
            _input(b._storage.device_span()),
            results.columns,
            results._output(),
            results.stride_bytes,
            stream.capabilities(),
            stream.handle(),
        ),
        "nk_vincentys_packed",
    )


# endregion Points

# region Terrain


struct TerrainPackedMatrix[A: Allocator](Movable):
    """The highest points of every square block of a height grid, without the heights themselves.

    Parameters:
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
        kind: ScalarKind, //
    ](
        out self,
        heights: MatrixView[kind, _],
        row_metres: Float64,
        column_metres: Float64,
        var allocator: Self.A,
        stream: Stream[Self.A.vendor],
    ) raises Error:
        """A pack of the highest point of every square block of a grid. Calls `nk_terrain_pack_f32_best`.

        Parameters:
            kind: `F32`, inferred.

        Args:
            heights: The heights in metres, north row first and NaN where missing, which every later call takes again.
            row_metres: The metres from one row to the next.
            column_metres: The metres from one column to the next.
            allocator: Where its bytes live.
            stream: Where the pack will be used.
        """
        self = Self(allocator^)
        self.assign(heights, row_metres, column_metres, stream)

    def assign[
        kind: ScalarKind, //
    ](
        mut self,
        heights: MatrixView[kind, _],
        row_metres: Float64,
        column_metres: Float64,
        stream: Stream[Self.A.vendor],
    ) raises Error:
        """Packs the highest point of every square block of a grid, resizing the pack to fit. Calls
        `nk_terrain_pack_f32_best`.

        Parameters:
            kind: `F32`, inferred.

        Args:
            heights: The heights in metres, north row first and NaN where missing, which every later call takes again.
            row_metres: The metres from one row to the next.
            column_metres: The metres from one column to the next.
            stream: Where the pack will be used.
        """
        comptime assert kind == ScalarKind.F32, "heights are F32"
        self._storage.resize_uninitialized(terrain_pack_size(heights.rows, heights.columns, stream))
        try:
            _require_packed(self._storage, stream, "nk_terrain_pack")
            _check(
                stream.library()
                .symbols()
                .terrain_pack(
                    heights._address(),
                    heights.rows,
                    heights.columns,
                    heights.stride_bytes,
                    row_metres,
                    column_metres,
                    _output(self._storage.device_span()),
                    stream.capabilities(),
                    stream.handle(),
                ),
                "nk_terrain_pack",
            )
        except error:
            self._storage.resize_uninitialized(0)
            raise error


@fieldwise_init
struct TerrainPackedShape(ImplicitlyCopyable, TrivialRegisterPassable):
    """What a terrain pack records about its grid."""

    var rows: Int
    """The rows of the grid."""
    var columns: Int
    """The columns of the grid."""


def terrain_pack_size(rows: Int, columns: Int, stream: Stream[_]) raises Error -> Int:
    """Sizes the pack of a height grid. Calls `nk_terrain_pack_size_f32_best`.

    Args:
        rows: The rows of the grid.
        columns: The columns of the grid.
        stream: Where the pack will be used.

    Returns:
        Its bytes.
    """
    var workspace = Workspace()
    _check(
        stream.library().symbols().terrain_pack_size(rows, columns, _slot(workspace), stream.capabilities()),
        "nk_terrain_pack_size",
    )
    return workspace.device.fastest_bytes


def terrain_packed_shape[
    A: Allocator, //
](packed: TerrainPackedMatrix[A], stream: Stream[A.vendor]) raises Error -> TerrainPackedShape:
    """Reads the shape a pack records, waiting for a GPU stream. Calls `nk_terrain_packed_shape_f32_best`.

    Parameters:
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
    _require_packed(packed._storage, stream, "nk_terrain_packed_shape")
    var rows = Int(0)
    var columns = Int(0)
    _check(
        stream.library()
        .symbols()
        .terrain_packed_shape(
            _input(packed._storage.device_span()),
            _slot(rows),
            _slot(columns),
            stream.capabilities(),
            stream.handle(),
        ),
        "nk_terrain_packed_shape",
    )
    return TerrainPackedShape(rows, columns)


def terrain_heights_packed[
    A: Allocator, kind: ScalarKind, points_origin: ImmOrigin, results_origin: MutOrigin, //
](
    heights: MatrixView[kind, _],
    packed: TerrainPackedMatrix[A],
    points: Span[Float32, points_origin],
    results: Span[Float32, results_origin],
    stream: Stream[A.vendor],
) raises Error:
    """Interpolates the height of the ground under every point. Calls `nk_terrain_heights_packed_f32_best`.

    Parameters:
        kind: `F32`, inferred.
        points_origin: Where the points live, inferred.
        results_origin: Where the heights land, inferred.

    Args:
        heights: The grid the pack was made from, unchecked.
        packed: Its pack.
        points: The column and row of every point, interleaved and fractional.
        results: One height per point, NaN off the grid or beside a missing cell.
        stream: Where to compute.

    Raises:
        `UNEXPECTED_DIMENSIONS` when the lengths disagree or before the first `assign`.
        `MISSING_KERNEL` for a pack made for other capabilities.
    """
    comptime assert kind == ScalarKind.F32, "heights are F32"
    _require_packed(packed._storage, stream, "nk_terrain_heights_packed")
    _require(len(points) == len(results) * 2, "nk_terrain_heights_packed")
    _check(
        stream.library()
        .symbols()
        .terrain_heights_packed(
            heights._address(),
            _input(packed._storage.device_span()),
            _input(points),
            len(results),
            _output(results),
            stream.capabilities(),
            stream.handle(),
        ),
        "nk_terrain_heights_packed",
    )


def clearances_packed[
    A: Allocator,
    kind: ScalarKind,
    result_kind: ScalarKind,
    viewpoints_origin: ImmOrigin,
    views_origin: ImmOrigin,
    targets_origin: ImmOrigin,
    //,
](
    heights: MatrixView[kind, _],
    packed: TerrainPackedMatrix[A],
    viewpoints: Span[Float32, viewpoints_origin],
    views: Span[Float32, views_origin],
    targets: Span[Float32, targets_origin],
    refraction: Float64,
    results: MatrixSpan[result_kind, _],
    stream: Stream[A.vendor],
) raises Error:
    """Measures by how many metres every line of sight clears the ground, negative where it is blocked.

    Calls `nk_clearances_packed_f32_best`.

    Parameters:
        kind: `F32`, inferred.
        result_kind: `F32`, inferred.
        viewpoints_origin: Where the viewpoints live, inferred.
        views_origin: Where the views live, inferred.
        targets_origin: Where the targets live, inferred.

    Args:
        heights: The grid the pack was made from, unchecked.
        packed: Its pack.
        viewpoints: The column, row and height of every viewpoint, interleaved.
        views: The azimuth, elevation, field and range of every viewpoint, interleaved, or none to see everywhere.
        targets: The column, row and height of every target, interleaved.
        refraction: How far the air bends the line: 1/7 for light, 0.25 for radio, 0 for none.
        results: One row per viewpoint, and one column per target.
        stream: Where to compute.

    Raises:
        `UNEXPECTED_DIMENSIONS` when the shapes disagree or before the first `assign`.
        `MISSING_KERNEL` for a pack made for other capabilities.
    """
    comptime assert kind == ScalarKind.F32 and result_kind == ScalarKind.F32, "heights and clearances are F32"
    _require_packed(packed._storage, stream, "nk_clearances_packed")
    _require(
        len(viewpoints) == results.rows * 3
        and len(targets) == results.columns * 3
        and (len(views) == 0 or len(views) == results.rows * 4),
        "nk_clearances_packed",
    )
    _check(
        stream.library()
        .symbols()
        .clearances_packed(
            heights._address(),
            _input(packed._storage.device_span()),
            _input(viewpoints),
            _optional_input(views),
            results.rows,
            _input(targets),
            results.columns,
            refraction,
            results._output(),
            results.stride_bytes,
            stream.capabilities(),
            stream.handle(),
        ),
        "nk_clearances_packed",
    )


# endregion Terrain
