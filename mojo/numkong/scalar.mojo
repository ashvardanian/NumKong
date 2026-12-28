"""Math on single numbers.

File: mojo/numkong/scalar.mojo
Author: Ash Vardanian
Date: December 28, 2026
"""

from std.ffi import c_int
from std.memory import bitcast

from numkong.devices import CPUStream
from numkong.types import (
    Capabilities,
    ScalarKind,
    _stores,
)

comptime UnaryFloat64Kernel = def(Float64, Capabilities) thin abi("C") -> Float64
"""One `Float64`."""

comptime TernaryFloat64Kernel = def(Float64, Float64, Float64, Capabilities) thin abi("C") -> Float64
"""Three `Float64`: both factors and the addend."""

comptime UnaryFloat32Kernel = def(Float32, Capabilities) thin abi("C") -> Float32
"""One `Float32`."""

comptime TernaryFloat32Kernel = def(Float32, Float32, Float32, Capabilities) thin abi("C") -> Float32
"""Three `Float32`: both factors and the addend."""

comptime UnaryUInt16Kernel = def(UInt16, Capabilities) thin abi("C") -> UInt16
"""One `UInt16`, the bits of an `F16`."""

comptime TernaryUInt16Kernel = def(UInt16, UInt16, UInt16, Capabilities) thin abi("C") -> UInt16
"""Three `UInt16`: both factors and the addend."""

comptime SaturatingKernel[T: TrivialRegisterPassable] = def(T, T, Capabilities) thin abi("C") -> T
"""Two integers, clamped to their range instead of wrapping."""

comptime OrderKernel[T: TrivialRegisterPassable] = def(T, T, Capabilities) thin abi("C") -> c_int
"""The bits of two floats Mojo cannot compare: negative, zero or positive as `a` is less, equal or greater."""


def sqrt[dtype: DType, //](value: Scalar[dtype], stream: CPUStream) -> Scalar[dtype]:
    """The square root of `value`, rounded as the kernels do. Calls `nk_{f64,f32,f16}_sqrt_best`.

    Parameters:
        dtype: `Float64`, `Float32` or `Float16`, inferred.

    Args:
        value: The number.
        stream: The CPU whose capabilities to use.

    Returns:
        The result.
    """
    ref symbols = stream.library().symbols()
    comptime if dtype == DType.float64:
        return Scalar[dtype](symbols.f64_sqrt(Float64(value), stream.capabilities()))
    elif dtype == DType.float32:
        return Scalar[dtype](symbols.f32_sqrt(Float32(value), stream.capabilities()))
    else:
        comptime assert dtype == DType.float16, "no kernel for this type"
        return bitcast[dtype, 1](symbols.f16_sqrt(bitcast[DType.uint16, 1](value), stream.capabilities()))


def rsqrt[dtype: DType, //](value: Scalar[dtype], stream: CPUStream) -> Scalar[dtype]:
    """One over the square root of `value`. Calls `nk_{f64,f32,f16}_rsqrt_best`.

    Parameters:
        dtype: `Float64`, `Float32` or `Float16`, inferred.

    Args:
        value: The number.
        stream: The CPU whose capabilities to use.

    Returns:
        The result.
    """
    ref symbols = stream.library().symbols()
    comptime if dtype == DType.float64:
        return Scalar[dtype](symbols.f64_rsqrt(Float64(value), stream.capabilities()))
    elif dtype == DType.float32:
        return Scalar[dtype](symbols.f32_rsqrt(Float32(value), stream.capabilities()))
    else:
        comptime assert dtype == DType.float16, "no kernel for this type"
        return bitcast[dtype, 1](symbols.f16_rsqrt(bitcast[DType.uint16, 1](value), stream.capabilities()))


def saturating_add[
    dtype: DType, //, kind: ScalarKind = ScalarKind.of[dtype]()
](a: Scalar[dtype], b: Scalar[dtype], stream: CPUStream) -> Scalar[dtype]:
    """Adds two integers, clamping to their range. Calls `nk_*_saturating_add_best`.

    Parameters:
        dtype: The type they are stored in, inferred.
        kind: The kind they stand for, like `U4X2` for two pairs of nibbles.

    Args:
        a: The first integer.
        b: The second integer.
        stream: The CPU whose capabilities to use.

    Returns:
        The result.
    """
    comptime assert _stores[dtype, kind](), "elements of this type do not store the kind"
    ref symbols = stream.library().symbols()
    var mask = stream.capabilities()
    comptime if kind == ScalarKind.U64:
        return Scalar[dtype](symbols.u64_saturating_add(UInt64(a), UInt64(b), mask))
    elif kind == ScalarKind.I64:
        return Scalar[dtype](symbols.i64_saturating_add(Int64(a), Int64(b), mask))
    elif kind == ScalarKind.U32:
        return Scalar[dtype](symbols.u32_saturating_add(UInt32(a), UInt32(b), mask))
    elif kind == ScalarKind.I32:
        return Scalar[dtype](symbols.i32_saturating_add(Int32(a), Int32(b), mask))
    elif kind == ScalarKind.U16:
        return Scalar[dtype](symbols.u16_saturating_add(UInt16(a), UInt16(b), mask))
    elif kind == ScalarKind.I16:
        return Scalar[dtype](symbols.i16_saturating_add(Int16(a), Int16(b), mask))
    elif kind == ScalarKind.U8:
        return Scalar[dtype](symbols.u8_saturating_add(UInt8(a), UInt8(b), mask))
    elif kind == ScalarKind.I8:
        return Scalar[dtype](symbols.i8_saturating_add(Int8(a), Int8(b), mask))
    elif kind == ScalarKind.I4X2:
        return Scalar[dtype](symbols.i4x2_saturating_add(UInt8(a), UInt8(b), mask))
    elif kind == ScalarKind.U4X2:
        return Scalar[dtype](symbols.u4x2_saturating_add(UInt8(a), UInt8(b), mask))
    else:
        comptime assert False, "no kernel for this kind"


def saturating_mul[
    dtype: DType, //, kind: ScalarKind = ScalarKind.of[dtype]()
](a: Scalar[dtype], b: Scalar[dtype], stream: CPUStream) -> Scalar[dtype]:
    """Multiplies two integers, clamping to their range. Calls `nk_*_saturating_mul_best`.

    Parameters:
        dtype: The type they are stored in, inferred.
        kind: The kind they stand for, like `U4X2` for two pairs of nibbles.

    Args:
        a: The first integer.
        b: The second integer.
        stream: The CPU whose capabilities to use.

    Returns:
        The result.
    """
    comptime assert _stores[dtype, kind](), "elements of this type do not store the kind"
    ref symbols = stream.library().symbols()
    var mask = stream.capabilities()
    comptime if kind == ScalarKind.U64:
        return Scalar[dtype](symbols.u64_saturating_mul(UInt64(a), UInt64(b), mask))
    elif kind == ScalarKind.I64:
        return Scalar[dtype](symbols.i64_saturating_mul(Int64(a), Int64(b), mask))
    elif kind == ScalarKind.U32:
        return Scalar[dtype](symbols.u32_saturating_mul(UInt32(a), UInt32(b), mask))
    elif kind == ScalarKind.I32:
        return Scalar[dtype](symbols.i32_saturating_mul(Int32(a), Int32(b), mask))
    elif kind == ScalarKind.U16:
        return Scalar[dtype](symbols.u16_saturating_mul(UInt16(a), UInt16(b), mask))
    elif kind == ScalarKind.I16:
        return Scalar[dtype](symbols.i16_saturating_mul(Int16(a), Int16(b), mask))
    elif kind == ScalarKind.U8:
        return Scalar[dtype](symbols.u8_saturating_mul(UInt8(a), UInt8(b), mask))
    elif kind == ScalarKind.I8:
        return Scalar[dtype](symbols.i8_saturating_mul(Int8(a), Int8(b), mask))
    elif kind == ScalarKind.I4X2:
        return Scalar[dtype](symbols.i4x2_saturating_mul(UInt8(a), UInt8(b), mask))
    elif kind == ScalarKind.U4X2:
        return Scalar[dtype](symbols.u4x2_saturating_mul(UInt8(a), UInt8(b), mask))
    else:
        comptime assert False, "no kernel for this kind"


def order[
    dtype: DType, //, kind: ScalarKind = ScalarKind.of[dtype]()
](a: Scalar[dtype], b: Scalar[dtype], stream: CPUStream) -> Int:
    """Compares two small floats. Calls `nk_*_order_best`.

    Parameters:
        dtype: The type they are stored in, inferred.
        kind: The kind they stand for, like `E3M2` for FP6 kept in bytes.

    Args:
        a: The first number.
        b: The second number.
        stream: The CPU whose capabilities to use.

    Returns:
        Negative, zero or positive as `a` is less than, equal to or greater than `b`.
    """
    comptime assert _stores[dtype, kind](), "elements of this type do not store the kind"
    ref symbols = stream.library().symbols()
    var mask = stream.capabilities()
    comptime if kind == ScalarKind.BF16:
        return Int(symbols.bf16_order(bitcast[DType.uint16, 1](a), bitcast[DType.uint16, 1](b), mask))
    elif kind == ScalarKind.F16:
        return Int(symbols.f16_order(bitcast[DType.uint16, 1](a), bitcast[DType.uint16, 1](b), mask))
    elif kind == ScalarKind.E5M2:
        return Int(symbols.e5m2_order(bitcast[DType.uint8, 1](a), bitcast[DType.uint8, 1](b), mask))
    elif kind == ScalarKind.E4M3:
        return Int(symbols.e4m3_order(bitcast[DType.uint8, 1](a), bitcast[DType.uint8, 1](b), mask))
    elif kind == ScalarKind.E3M2:
        return Int(symbols.e3m2_order(bitcast[DType.uint8, 1](a), bitcast[DType.uint8, 1](b), mask))
    elif kind == ScalarKind.E2M3:
        return Int(symbols.e2m3_order(bitcast[DType.uint8, 1](a), bitcast[DType.uint8, 1](b), mask))
    else:
        comptime assert False, "no kernel for this kind"
