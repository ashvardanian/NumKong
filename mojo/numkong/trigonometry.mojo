"""Sines, cosines and arctangents of every element.

File: mojo/numkong/trigonometry.mojo
Author: Ash Vardanian
Date: December 28, 2026
"""

from std.ffi import c_int

from numkong.devices import Stream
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
    _output,
    _require,
)

comptime TrigonometryKernel = def(Input, Size, Output, Capabilities, StreamHandle) thin abi("C") -> c_int
"""The angles or ratios, their count, and as many results."""

comptime TRIG_SIN_KERNELS: List[KernelName] = [
    KernelName(ScalarKind.F64, "nk_trig_sin_f64_best"),
    KernelName(ScalarKind.F32, "nk_trig_sin_f32_best"),
    KernelName(ScalarKind.F16, "nk_trig_sin_f16_best"),
]
"""`nk_trig_sin_*_best`."""

comptime TRIG_COS_KERNELS: List[KernelName] = [
    KernelName(ScalarKind.F64, "nk_trig_cos_f64_best"),
    KernelName(ScalarKind.F32, "nk_trig_cos_f32_best"),
    KernelName(ScalarKind.F16, "nk_trig_cos_f16_best"),
]
"""`nk_trig_cos_*_best`."""

comptime TRIG_ATAN_KERNELS: List[KernelName] = [
    KernelName(ScalarKind.F64, "nk_trig_atan_f64_best"),
    KernelName(ScalarKind.F32, "nk_trig_atan_f32_best"),
    KernelName(ScalarKind.F16, "nk_trig_atan_f16_best"),
]
"""`nk_trig_atan_*_best`."""


def sin[
    dtype: DType, input_origin: ImmOrigin, output_origin: MutOrigin, //
](input: Span[Scalar[dtype], input_origin], output: Span[Scalar[dtype], output_origin], stream: Stream[_]) raises Error:
    """Writes the sine of every angle in radians. Calls `nk_trig_sin_*_best`.

    Parameters:
        dtype: The type of the elements, inferred.
        input_origin: Where the inputs live, inferred.
        output_origin: Where the results land, inferred.

    Args:
        input: The inputs.
        output: As many results.
        stream: Where to compute.

    Raises:
        `UNEXPECTED_DIMENSIONS` when the lengths differ.
    """
    _require(len(input) == len(output), "nk_trig_sin")
    _check(
        stream.library()
        .symbols()
        .trig_sin.kernel[ScalarKind.of[dtype]()]()(
            _input(input), len(input), _output(output), stream.capabilities(), stream.handle()
        ),
        "nk_trig_sin",
    )


def sin_inplace[
    dtype: DType, data_origin: MutOrigin, //
](data: Span[Scalar[dtype], data_origin], stream: Stream[_]) raises Error:
    """Writes the sine of every angle in radians, in place. Calls `nk_trig_sin_*_best`.

    Parameters:
        dtype: The type of the elements, inferred.
        data_origin: Where the results land, inferred.

    Args:
        data: The elements, overwritten by the results.
        stream: Where to compute.

    Raises:
        `MISSING_KERNEL` when no capability of the stream has the kernel.
    """
    _check(
        stream.library()
        .symbols()
        .trig_sin.kernel[ScalarKind.of[dtype]()]()(
            _input(data), len(data), _output(data), stream.capabilities(), stream.handle()
        ),
        "nk_trig_sin",
    )


def cos[
    dtype: DType, input_origin: ImmOrigin, output_origin: MutOrigin, //
](input: Span[Scalar[dtype], input_origin], output: Span[Scalar[dtype], output_origin], stream: Stream[_]) raises Error:
    """Writes the cosine of every angle in radians. Calls `nk_trig_cos_*_best`.

    Parameters:
        dtype: The type of the elements, inferred.
        input_origin: Where the inputs live, inferred.
        output_origin: Where the results land, inferred.

    Args:
        input: The inputs.
        output: As many results.
        stream: Where to compute.

    Raises:
        `UNEXPECTED_DIMENSIONS` when the lengths differ.
    """
    _require(len(input) == len(output), "nk_trig_cos")
    _check(
        stream.library()
        .symbols()
        .trig_cos.kernel[ScalarKind.of[dtype]()]()(
            _input(input), len(input), _output(output), stream.capabilities(), stream.handle()
        ),
        "nk_trig_cos",
    )


def cos_inplace[
    dtype: DType, data_origin: MutOrigin, //
](data: Span[Scalar[dtype], data_origin], stream: Stream[_]) raises Error:
    """Writes the cosine of every angle in radians, in place. Calls `nk_trig_cos_*_best`.

    Parameters:
        dtype: The type of the elements, inferred.
        data_origin: Where the results land, inferred.

    Args:
        data: The elements, overwritten by the results.
        stream: Where to compute.

    Raises:
        `MISSING_KERNEL` when no capability of the stream has the kernel.
    """
    _check(
        stream.library()
        .symbols()
        .trig_cos.kernel[ScalarKind.of[dtype]()]()(
            _input(data), len(data), _output(data), stream.capabilities(), stream.handle()
        ),
        "nk_trig_cos",
    )


def atan[
    dtype: DType, input_origin: ImmOrigin, output_origin: MutOrigin, //
](input: Span[Scalar[dtype], input_origin], output: Span[Scalar[dtype], output_origin], stream: Stream[_]) raises Error:
    """Writes the arctangent of every ratio, in radians. Calls `nk_trig_atan_*_best`.

    Parameters:
        dtype: The type of the elements, inferred.
        input_origin: Where the inputs live, inferred.
        output_origin: Where the results land, inferred.

    Args:
        input: The inputs.
        output: As many results.
        stream: Where to compute.

    Raises:
        `UNEXPECTED_DIMENSIONS` when the lengths differ.
    """
    _require(len(input) == len(output), "nk_trig_atan")
    _check(
        stream.library()
        .symbols()
        .trig_atan.kernel[ScalarKind.of[dtype]()]()(
            _input(input), len(input), _output(output), stream.capabilities(), stream.handle()
        ),
        "nk_trig_atan",
    )


def atan_inplace[
    dtype: DType, data_origin: MutOrigin, //
](data: Span[Scalar[dtype], data_origin], stream: Stream[_]) raises Error:
    """Writes the arctangent of every ratio, in radians, in place. Calls `nk_trig_atan_*_best`.

    Parameters:
        dtype: The type of the elements, inferred.
        data_origin: Where the results land, inferred.

    Args:
        data: The elements, overwritten by the results.
        stream: Where to compute.

    Raises:
        `MISSING_KERNEL` when no capability of the stream has the kernel.
    """
    _check(
        stream.library()
        .symbols()
        .trig_atan.kernel[ScalarKind.of[dtype]()]()(
            _input(data), len(data), _output(data), stream.capabilities(), stream.handle()
        ),
        "nk_trig_atan",
    )
