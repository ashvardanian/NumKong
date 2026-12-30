"""Conversions between every kind, one block or a whole matrix at a time.

File: mojo/numkong/cast.mojo
Author: Ash Vardanian
Date: December 28, 2026
"""

from std.ffi import c_float, c_int
from std.sys.info import size_of

from numkong.devices import CPUStream, Stream
from numkong.library import KernelName, Kernels
from numkong.types import (
    Capability,
    Error,
    Input,
    Output,
    ScalarKind,
    Size,
    StreamHandle,
    _WritableMatrix,
    _ReadableMatrix,
    _BlockScaledReference,
    _check,
    _input,
    _input_slot,
    _output,
    _output_slot,
    _require,
    _stores,
)

comptime CastKernel = def(Input, c_int, Output, c_int, Size, Capability, StreamHandle) thin abi("C") -> c_int
"""`nk_cast_best`: the source and its kind, the target and its kind, and the dimensions."""

comptime ConvertKernel = def(Input, Output, Capability) thin abi("C") -> None
"""One value, pair or block, and its conversion."""

comptime ConvertScaledKernel = def(Input, c_float, Output, Capability) thin abi("C") -> None
"""One NVFP4 block, the scale of its tensor, and its conversion."""

comptime DECODE_KERNELS: List[KernelName] = [
    KernelName(ScalarKind.BF16, "nk_bf16_to_f32_best"),
    KernelName(ScalarKind.F16, "nk_f16_to_f32_best"),
    KernelName(ScalarKind.E5M2, "nk_e5m2_to_f32_best"),
    KernelName(ScalarKind.E4M3, "nk_e4m3_to_f32_best"),
    KernelName(ScalarKind.E3M2, "nk_e3m2_to_f32_best"),
    KernelName(ScalarKind.E2M3, "nk_e2m3_to_f32_best"),
    KernelName(ScalarKind.E2M1X2, "nk_e2m1x2_to_f32x2_best"),
    KernelName(ScalarKind.UE8M0, "nk_ue8m0_to_f32_best"),
    KernelName(ScalarKind.UE4M3, "nk_ue4m3_to_f32_best"),
    KernelName(ScalarKind.MXFP8E5M2, "nk_mxfp8e5m2_to_f32x32_best"),
    KernelName(ScalarKind.MXFP8E4M3, "nk_mxfp8e4m3_to_f32x32_best"),
    KernelName(ScalarKind.MXFP6E3M2, "nk_mxfp6e3m2_to_f32x32_best"),
    KernelName(ScalarKind.MXFP6E2M3, "nk_mxfp6e2m3_to_f32x32_best"),
    KernelName(ScalarKind.MXFP4, "nk_mxfp4_to_f32x32_best"),
    KernelName(ScalarKind.MXINT8, "nk_mxint8_to_f32x32_best"),
]
"""`nk_*_to_f32_best` and its blocks of 2 and 32."""

comptime ENCODE_KERNELS: List[KernelName] = [
    KernelName(ScalarKind.BF16, "nk_f32_to_bf16_best"),
    KernelName(ScalarKind.F16, "nk_f32_to_f16_best"),
    KernelName(ScalarKind.E5M2, "nk_f32_to_e5m2_best"),
    KernelName(ScalarKind.E4M3, "nk_f32_to_e4m3_best"),
    KernelName(ScalarKind.E3M2, "nk_f32_to_e3m2_best"),
    KernelName(ScalarKind.E2M3, "nk_f32_to_e2m3_best"),
    KernelName(ScalarKind.E2M1X2, "nk_f32x2_to_e2m1x2_best"),
    KernelName(ScalarKind.UE8M0, "nk_f32_to_ue8m0_best"),
    KernelName(ScalarKind.UE4M3, "nk_f32_to_ue4m3_best"),
    KernelName(ScalarKind.MXFP8E5M2, "nk_f32x32_to_mxfp8e5m2_best"),
    KernelName(ScalarKind.MXFP8E4M3, "nk_f32x32_to_mxfp8e4m3_best"),
    KernelName(ScalarKind.MXFP6E3M2, "nk_f32x32_to_mxfp6e3m2_best"),
    KernelName(ScalarKind.MXFP6E2M3, "nk_f32x32_to_mxfp6e2m3_best"),
    KernelName(ScalarKind.MXFP4, "nk_f32x32_to_mxfp4_best"),
    KernelName(ScalarKind.MXINT8, "nk_f32x32_to_mxint8_best"),
]
"""`nk_f32_to_*_best` and its blocks of 2 and 32."""


def cast[
    from_dtype: DType,
    to_dtype: DType,
    from_origin: ImmOrigin,
    to_origin: MutOrigin,
    //,
    from_kind: ScalarKind = ScalarKind.of[from_dtype](),
    to_kind: ScalarKind = ScalarKind.of[to_dtype](),
](
    source: Span[Scalar[from_dtype], from_origin], target: Span[Scalar[to_dtype], to_origin], stream: Stream[_]
) raises Error:
    """Converts every element, rounding to nearest. Calls `nk_cast_best`.

    Parameters:
        from_dtype: The type the source is stored in, inferred.
        to_dtype: The type the target is stored in, inferred.
        from_origin: Where the source lives, inferred.
        to_origin: Where the target lives, inferred.
        from_kind: The kind the source stands for.
        to_kind: The kind the target stands for.

    Args:
        source: The elements to read.
        target: Room for as many dimensions.
        stream: Where to compute.

    Raises:
        `UNEXPECTED_DIMENSIONS` when the dimensions differ.
    """
    comptime assert not from_kind.block_dimensions() and not to_kind.block_dimensions(), "block scales take a matrix"
    var dimensions = from_kind.dimensions_in(len(source) * size_of[Scalar[from_dtype]]())
    _require(dimensions == to_kind.dimensions_in(len(target) * size_of[Scalar[to_dtype]]()), "nk_cast")
    _check(
        stream.library()
        .symbols()
        .cast(
            _input(source),
            from_kind.code,
            _output(target),
            to_kind.code,
            dimensions,
            stream.capabilities(),
            stream.handle(),
        ),
        "nk_cast",
    )


def cast[
    Source: _ReadableMatrix, Target: _WritableMatrix, vendor: Capability, //
](source: Source, target: Target, stream: Stream[vendor]) raises Error:
    """Converts rows laid back to back, encoding, decoding or transcoding block-scaled kinds. Calls `nk_cast_best`.

    Parameters:
        Source: A plain or block-scaled view, inferred.
        Target: A plain or block-scaled span, inferred.
        vendor: The vendor of the stream, inferred.

    Args:
        source: The rows to read.
        target: Room of the same shape. The CPU derives NVFP4's scale of the tensor from these rows, so it takes a
            tensor whole, and a GPU derives only one that holds zero.
        stream: Where to compute.

    Raises:
        `UNEXPECTED_DIMENSIONS` when the shapes differ or rows have gaps.
    """
    comptime from_kind = Source.stored
    comptime to_kind = Target.stored
    var from_shape = source._shape()
    var to_shape = target._shape()
    _require(
        from_shape.rows == to_shape.rows
        and from_shape.columns == to_shape.columns
        and from_kind.dimensions_in(from_shape.stride_bytes) == from_shape.columns
        and to_kind.dimensions_in(to_shape.stride_bytes) == to_shape.columns,
        "nk_cast",
    )
    comptime if to_kind == ScalarKind.NVFP4 and vendor == Capability.CPUS:
        comptime Reference = _BlockScaledReference[MutAnyOrigin, MutAnyOrigin]
        var tensor_scale = target._output().unsafe_bitcast[Reference]()[].tensor_scale
        if tensor_scale:
            tensor_scale.value().unsafe_bitcast[Float32]()[] = 0
    _check(
        stream.library()
        .symbols()
        .cast(
            source._address(),
            from_kind.code,
            target._output(),
            to_kind.code,
            from_shape.rows * from_shape.columns,
            stream.capabilities(),
            stream.handle(),
        ),
        "nk_cast",
    )


struct Block[kind: ScalarKind](Copyable, Defaultable):
    """One block of codes and the scale they share: `nk_nvfp4_t`, `nk_mxfp4_t` and their siblings.

    Parameters:
        kind: The block-scaled kind.
    """

    var elements: Array[UInt8, Self.kind.bytes_for(Self.kind.block_dimensions())]
    """The codes."""
    var scale: UInt8
    """Their scale."""

    def __init__(out self):
        """A block of zeros."""
        self.elements = Array[UInt8, Self.kind.bytes_for(Self.kind.block_dimensions())](fill=0)
        self.scale = 0


def to_f32x32[kind: ScalarKind, //](block: Block[kind], mut destination: Array[Float32, 32], stream: CPUStream):
    """Decodes one MX block. Calls `nk_*_to_f32x32_best`.

    Parameters:
        kind: The kind of the block, inferred.

    Args:
        block: The block.
        destination: Its values.
        stream: The CPU whose capabilities to use.
    """
    comptime assert kind.block_dimensions() == 32, "MX blocks hold 32 values"
    stream.library().symbols().decode.kernel[kind]()(
        _input_slot(block), _output_slot(destination), stream.capabilities()
    )


def nvfp4_to_f32x16(
    block: Block[ScalarKind.NVFP4],
    tensor_scale: Float32,
    mut destination: Array[Float32, 16],
    stream: CPUStream,
):
    """Decodes one NVFP4 block. Calls `nk_nvfp4_to_f32x16_best`.

    Args:
        block: The block.
        tensor_scale: Multiplies every value.
        destination: Its values.
        stream: The CPU whose capabilities to use.
    """
    stream.library().symbols().decode_nvfp4(
        _input_slot(block), tensor_scale, _output_slot(destination), stream.capabilities()
    )


def f32x32_to[kind: ScalarKind](source: Array[Float32, 32], stream: CPUStream) -> Block[kind]:
    """Encodes one MX block, deriving its scale. Calls `nk_f32x32_to_*_best`.

    Parameters:
        kind: The kind of the block.

    Args:
        source: Its values.
        stream: The CPU whose capabilities to use.

    Returns:
        The block.
    """
    comptime assert kind.block_dimensions() == 32, "MX blocks hold 32 values"
    var block = Block[kind]()
    stream.library().symbols().encode.kernel[kind]()(_input_slot(source), _output_slot(block), stream.capabilities())
    return block^


def f32x16_to_nvfp4(source: Array[Float32, 16], tensor_scale: Float32, stream: CPUStream) -> Block[ScalarKind.NVFP4]:
    """Encodes one NVFP4 block, deriving its scale. Calls `nk_f32x16_to_nvfp4_best`.

    Args:
        source: Its values.
        tensor_scale: Divides every value.
        stream: The CPU whose capabilities to use.

    Returns:
        The block.
    """
    var block = Block[ScalarKind.NVFP4]()
    stream.library().symbols().encode_nvfp4(
        _input_slot(source), tensor_scale, _output_slot(block), stream.capabilities()
    )
    return block^


def to_f32[
    dtype: DType, //, kind: ScalarKind = ScalarKind.of[dtype]()
](value: Scalar[dtype], stream: CPUStream) -> Float32:
    """Widens one small float. Calls `nk_*_to_f32_best`.

    Parameters:
        dtype: The type it is stored in, inferred.
        kind: The kind it stands for, like `E3M2` for FP6 kept in a byte.

    Args:
        value: The number.
        stream: The CPU whose capabilities to use.

    Returns:
        The same number.
    """
    comptime assert _stores[dtype, kind](), "elements of this type do not store the kind"
    comptime assert kind != ScalarKind.E2M1X2 and not kind.block_dimensions(), "a scalar holds one value"
    var result = Float32(0)
    stream.library().symbols().decode.kernel[kind]()(_input_slot(value), _output_slot(result), stream.capabilities())
    return result


def f32_to[
    dtype: DType, //, kind: ScalarKind = ScalarKind.of[dtype]()
](value: Float32, mut result: Scalar[dtype], stream: CPUStream):
    """Rounds into one small float. Calls `nk_f32_to_*_best`.

    Parameters:
        dtype: The type it is stored in, inferred.
        kind: The kind it stands for, like `E3M2` for FP6 kept in a byte.

    Args:
        value: The number.
        result: The nearest one of the kind.
        stream: The CPU whose capabilities to use.
    """
    comptime assert _stores[dtype, kind](), "elements of this type do not store the kind"
    comptime assert kind != ScalarKind.E2M1X2 and not kind.block_dimensions(), "a scalar holds one value"
    stream.library().symbols().encode.kernel[kind]()(_input_slot(value), _output_slot(result), stream.capabilities())


def e2m1x2_to_f32x2(pair: UInt8, mut destination: Array[Float32, 2], stream: CPUStream):
    """Decodes two E2M1 values. Calls `nk_e2m1x2_to_f32x2_best`.

    Args:
        pair: Both codes.
        destination: Their values.
        stream: The CPU whose capabilities to use.
    """
    stream.library().symbols().decode.kernel[ScalarKind.E2M1X2]()(
        _input_slot(pair), _output_slot(destination), stream.capabilities()
    )


def f32x2_to_e2m1x2(source: Array[Float32, 2], stream: CPUStream) -> UInt8:
    """Encodes two E2M1 values. Calls `nk_f32x2_to_e2m1x2_best`.

    Args:
        source: Both values.
        stream: The CPU whose capabilities to use.

    Returns:
        Both codes.
    """
    var pair = UInt8(0)
    stream.library().symbols().encode.kernel[ScalarKind.E2M1X2]()(
        _input_slot(source), _output_slot(pair), stream.capabilities()
    )
    return pair
