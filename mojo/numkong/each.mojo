"""Elementwise verbs: weighted sums, products, and the gated and normalized layers of neural networks.

File: mojo/numkong/each.mojo
Author: Ash Vardanian
Date: December 28, 2026
"""

from std.complex import ComplexScalar
from std.ffi import c_float, c_int
from std.memory import bitcast
from std.sys.info import size_of

from numkong.devices import CPUStream, Stream
from numkong.library import KernelName
from numkong.types import (
    Capabilities,
    Error,
    Input,
    MatrixSpan,
    MatrixView,
    Output,
    ScalarKind,
    Size,
    StreamHandle,
    dot_result,
    _WritableMatrix,
    _check,
    _input,
    _is_plain,
    _optional_input,
    _optional_output,
    _output,
    _require,
)

# region Signatures

comptime EachScaleKernel = def(Input, Size, Input, Input, Output, Capabilities, StreamHandle) thin abi("C") -> c_int
"""The elements, their count, the factor, the addend, and as many results."""

comptime EachSumKernel = def(Input, Input, Size, Output, Capabilities, StreamHandle) thin abi("C") -> c_int
"""Both sides, their count, and as many results."""

comptime EachBlendKernel = def(Input, Input, Size, Input, Input, Output, Capabilities, StreamHandle) thin abi(
    "C"
) -> c_int
"""Both sides, their count, both factors, and as many results."""

comptime EachFMAKernel = def(Input, Input, Input, Size, Input, Input, Output, Capabilities, StreamHandle) thin abi(
    "C"
) -> c_int
"""Both sides, the addend, their count, both factors, and as many results."""

comptime EachSwiGLUKernel = def(
    Input,
    Optional[Input],
    Output,
    Size,
    Size,
    Size,
    Size,
    Size,
    c_float,
    c_float,
    Capabilities,
    StreamHandle,
) thin abi("C") -> c_int
"""The gate, the values or null, the output, the shape, three strides, and both scales."""

comptime EachSwiGLUGradientsKernel = def(
    Input,
    Optional[Input],
    Input,
    Output,
    Optional[Output],
    Size,
    Size,
    Size,
    Size,
    Size,
    Size,
    Size,
    c_float,
    c_float,
    Capabilities,
    StreamHandle,
) thin abi("C") -> c_int
"""The gate, the values or null, the output's gradient, both gradients to write, the shape, five strides, and both
scales."""

comptime EachRMSNormKernel = def(
    Input,
    Optional[Input],
    Output,
    Size,
    Size,
    Size,
    Size,
    Size,
    c_float,
    Capabilities,
    StreamHandle,
) thin abi("C") -> c_int
"""The input, the gains or null, the output, the rows, groups and columns, both strides, and the epsilon."""

comptime EachRMSNormGradientsKernel = def(
    Input,
    Optional[Input],
    Input,
    Output,
    Optional[Output],
    Size,
    Size,
    Size,
    Size,
    Size,
    Size,
    c_float,
    Capabilities,
    StreamHandle,
) thin abi("C") -> c_int
"""The input, the gains or null, the output's gradient, both gradients to write, the rows, groups and columns, three
strides, and the epsilon."""

comptime EachCrossentropyKernel = def(
    Input,
    Input,
    Optional[Output],
    Optional[Output],
    Optional[Output],
    Size,
    Size,
    Size,
    Size,
    c_float,
    Capabilities,
    StreamHandle,
) thin abi("C") -> c_int
"""The logits, the targets, the losses, the log-sum-exp and the gradient, each or null, the shape, both strides, and
the gradient's scale."""

# endregion Signatures

comptime EACH_SCALE_KERNELS: List[KernelName] = [
    KernelName(ScalarKind.F64C, "nk_each_scale_f64c_best"),
    KernelName(ScalarKind.F32C, "nk_each_scale_f32c_best"),
    KernelName(ScalarKind.F64, "nk_each_scale_f64_best"),
    KernelName(ScalarKind.F32, "nk_each_scale_f32_best"),
    KernelName(ScalarKind.BF16, "nk_each_scale_bf16_best"),
    KernelName(ScalarKind.F16, "nk_each_scale_f16_best"),
    KernelName(ScalarKind.E5M2, "nk_each_scale_e5m2_best"),
    KernelName(ScalarKind.E4M3, "nk_each_scale_e4m3_best"),
    KernelName(ScalarKind.E3M2, "nk_each_scale_e3m2_best"),
    KernelName(ScalarKind.E2M3, "nk_each_scale_e2m3_best"),
    KernelName(ScalarKind.I64, "nk_each_scale_i64_best"),
    KernelName(ScalarKind.U64, "nk_each_scale_u64_best"),
    KernelName(ScalarKind.I32, "nk_each_scale_i32_best"),
    KernelName(ScalarKind.U32, "nk_each_scale_u32_best"),
    KernelName(ScalarKind.I16, "nk_each_scale_i16_best"),
    KernelName(ScalarKind.U16, "nk_each_scale_u16_best"),
    KernelName(ScalarKind.I8, "nk_each_scale_i8_best"),
    KernelName(ScalarKind.U8, "nk_each_scale_u8_best"),
]
"""`nk_each_scale_*_best`."""

comptime EACH_SUM_KERNELS: List[KernelName] = [
    KernelName(ScalarKind.F64C, "nk_each_sum_f64c_best"),
    KernelName(ScalarKind.F32C, "nk_each_sum_f32c_best"),
    KernelName(ScalarKind.F64, "nk_each_sum_f64_best"),
    KernelName(ScalarKind.F32, "nk_each_sum_f32_best"),
    KernelName(ScalarKind.BF16, "nk_each_sum_bf16_best"),
    KernelName(ScalarKind.F16, "nk_each_sum_f16_best"),
    KernelName(ScalarKind.E5M2, "nk_each_sum_e5m2_best"),
    KernelName(ScalarKind.E4M3, "nk_each_sum_e4m3_best"),
    KernelName(ScalarKind.E3M2, "nk_each_sum_e3m2_best"),
    KernelName(ScalarKind.E2M3, "nk_each_sum_e2m3_best"),
    KernelName(ScalarKind.I64, "nk_each_sum_i64_best"),
    KernelName(ScalarKind.U64, "nk_each_sum_u64_best"),
    KernelName(ScalarKind.I32, "nk_each_sum_i32_best"),
    KernelName(ScalarKind.U32, "nk_each_sum_u32_best"),
    KernelName(ScalarKind.I16, "nk_each_sum_i16_best"),
    KernelName(ScalarKind.U16, "nk_each_sum_u16_best"),
    KernelName(ScalarKind.I8, "nk_each_sum_i8_best"),
    KernelName(ScalarKind.U8, "nk_each_sum_u8_best"),
]
"""`nk_each_sum_*_best`."""

comptime EACH_BLEND_KERNELS: List[KernelName] = [
    KernelName(ScalarKind.F64C, "nk_each_blend_f64c_best"),
    KernelName(ScalarKind.F32C, "nk_each_blend_f32c_best"),
    KernelName(ScalarKind.F64, "nk_each_blend_f64_best"),
    KernelName(ScalarKind.F32, "nk_each_blend_f32_best"),
    KernelName(ScalarKind.BF16, "nk_each_blend_bf16_best"),
    KernelName(ScalarKind.F16, "nk_each_blend_f16_best"),
    KernelName(ScalarKind.E5M2, "nk_each_blend_e5m2_best"),
    KernelName(ScalarKind.E4M3, "nk_each_blend_e4m3_best"),
    KernelName(ScalarKind.E3M2, "nk_each_blend_e3m2_best"),
    KernelName(ScalarKind.E2M3, "nk_each_blend_e2m3_best"),
    KernelName(ScalarKind.I64, "nk_each_blend_i64_best"),
    KernelName(ScalarKind.U64, "nk_each_blend_u64_best"),
    KernelName(ScalarKind.I32, "nk_each_blend_i32_best"),
    KernelName(ScalarKind.U32, "nk_each_blend_u32_best"),
    KernelName(ScalarKind.I16, "nk_each_blend_i16_best"),
    KernelName(ScalarKind.U16, "nk_each_blend_u16_best"),
    KernelName(ScalarKind.I8, "nk_each_blend_i8_best"),
    KernelName(ScalarKind.U8, "nk_each_blend_u8_best"),
]
"""`nk_each_blend_*_best`."""

comptime EACH_FMA_KERNELS: List[KernelName] = [
    KernelName(ScalarKind.F64C, "nk_each_fma_f64c_best"),
    KernelName(ScalarKind.F32C, "nk_each_fma_f32c_best"),
    KernelName(ScalarKind.F64, "nk_each_fma_f64_best"),
    KernelName(ScalarKind.F32, "nk_each_fma_f32_best"),
    KernelName(ScalarKind.BF16, "nk_each_fma_bf16_best"),
    KernelName(ScalarKind.F16, "nk_each_fma_f16_best"),
    KernelName(ScalarKind.E5M2, "nk_each_fma_e5m2_best"),
    KernelName(ScalarKind.E4M3, "nk_each_fma_e4m3_best"),
    KernelName(ScalarKind.E3M2, "nk_each_fma_e3m2_best"),
    KernelName(ScalarKind.E2M3, "nk_each_fma_e2m3_best"),
    KernelName(ScalarKind.I64, "nk_each_fma_i64_best"),
    KernelName(ScalarKind.U64, "nk_each_fma_u64_best"),
    KernelName(ScalarKind.I32, "nk_each_fma_i32_best"),
    KernelName(ScalarKind.U32, "nk_each_fma_u32_best"),
    KernelName(ScalarKind.I16, "nk_each_fma_i16_best"),
    KernelName(ScalarKind.U16, "nk_each_fma_u16_best"),
    KernelName(ScalarKind.I8, "nk_each_fma_i8_best"),
    KernelName(ScalarKind.U8, "nk_each_fma_u8_best"),
]
"""`nk_each_fma_*_best`."""

comptime EACH_SWIGLU_KERNELS: List[KernelName] = [
    KernelName(ScalarKind.F32, "nk_each_swiglu_f32_best"),
    KernelName(ScalarKind.BF16, "nk_each_swiglu_bf16_best"),
    KernelName(ScalarKind.F16, "nk_each_swiglu_f16_best"),
    KernelName(ScalarKind.E4M3, "nk_each_swiglu_e4m3_best"),
]
"""`nk_each_swiglu_*_best`."""

comptime EACH_SWIGLU_GRADIENTS_KERNELS: List[KernelName] = [
    KernelName(ScalarKind.F32, "nk_each_swiglu_gradients_f32_best"),
    KernelName(ScalarKind.BF16, "nk_each_swiglu_gradients_bf16_best"),
    KernelName(ScalarKind.F16, "nk_each_swiglu_gradients_f16_best"),
]
"""`nk_each_swiglu_gradients_*_best`."""

comptime EACH_RMSNORM_KERNELS: List[KernelName] = [
    KernelName(ScalarKind.F32, "nk_each_rmsnorm_f32_best"),
    KernelName(ScalarKind.BF16, "nk_each_rmsnorm_bf16_best"),
    KernelName(ScalarKind.F16, "nk_each_rmsnorm_f16_best"),
    KernelName(ScalarKind.E4M3, "nk_each_rmsnorm_e4m3_best"),
]
"""`nk_each_rmsnorm_*_best`."""

comptime EACH_RMSNORM_GRADIENTS_KERNELS: List[KernelName] = [
    KernelName(ScalarKind.F32, "nk_each_rmsnorm_gradients_f32_best"),
    KernelName(ScalarKind.BF16, "nk_each_rmsnorm_gradients_bf16_best"),
    KernelName(ScalarKind.F16, "nk_each_rmsnorm_gradients_f16_best"),
]
"""`nk_each_rmsnorm_gradients_*_best`."""

comptime EACH_RMSCAST_KERNELS: List[KernelName] = [
    KernelName(ScalarKind.F32, "nk_each_rmscast_f32_best"),
    KernelName(ScalarKind.BF16, "nk_each_rmscast_bf16_best"),
    KernelName(ScalarKind.F16, "nk_each_rmscast_f16_best"),
    KernelName(ScalarKind.E5M2, "nk_each_rmscast_e5m2_best"),
    KernelName(ScalarKind.E4M3, "nk_each_rmscast_e4m3_best"),
    KernelName(ScalarKind.E3M2, "nk_each_rmscast_e3m2_best"),
    KernelName(ScalarKind.E2M3, "nk_each_rmscast_e2m3_best"),
    KernelName(ScalarKind.NVFP4, "nk_each_rmscast_nvfp4_best"),
    KernelName(ScalarKind.MXFP8E5M2, "nk_each_rmscast_mxfp8e5m2_best"),
    KernelName(ScalarKind.MXFP8E4M3, "nk_each_rmscast_mxfp8e4m3_best"),
    KernelName(ScalarKind.MXFP6E3M2, "nk_each_rmscast_mxfp6e3m2_best"),
    KernelName(ScalarKind.MXFP6E2M3, "nk_each_rmscast_mxfp6e2m3_best"),
    KernelName(ScalarKind.MXFP4, "nk_each_rmscast_mxfp4_best"),
    KernelName(ScalarKind.MXINT8, "nk_each_rmscast_mxint8_best"),
    KernelName(ScalarKind.I8, "nk_each_rmscast_i8_best"),
    KernelName(ScalarKind.U8, "nk_each_rmscast_u8_best"),
]
"""`nk_each_rmscast_*_best`."""

comptime EACH_CROSSENTROPY_KERNELS: List[KernelName] = [
    KernelName(ScalarKind.F32, "nk_each_crossentropy_f32_best"),
    KernelName(ScalarKind.BF16, "nk_each_crossentropy_bf16_best"),
]
"""`nk_each_crossentropy_*_best`."""


def factor_of(kind: ScalarKind) -> DType:
    """What the factors of `kind` cross in: `Float64` for doubles and integers of 32 bits or more.

    Args:
        kind: The kind of the elements.

    Returns:
        The type C reads.
    """
    match kind:
        case == ScalarKind.F64 | ScalarKind.F64C | ScalarKind.I64 | ScalarKind.U64 | ScalarKind.I32 | ScalarKind.U32:
            return DType.float64
        case _:
            return DType.float32


# region Weighted Sums


@inline(.always)
def _factor[T: AnyType, origin: MutOrigin, //](ref[origin] value: T) -> Input:
    return Pointer(to=value).unsafe_mut_cast[False]().unsafe_origin_cast[ImmAnyOrigin]().unsafe_bitcast[NoneType]()


def scale[
    dtype: DType, input_origin: ImmOrigin, output_origin: MutOrigin, //, kind: ScalarKind = ScalarKind.of[dtype]()
](
    input: Span[Scalar[dtype], input_origin],
    alpha: Float64,
    beta: Float64,
    output: Span[Scalar[dtype], output_origin],
    stream: CPUStream,
) raises Error:
    """Writes α × inputᵢ + β. Calls `nk_each_scale_*_best`.

    Parameters:
        dtype: The type the elements are stored in, inferred.
        input_origin: Where the first elements live, inferred.
        output_origin: Where the results live, inferred.
        kind: The kind they stand for, like `E3M2` for FP6 kept in bytes.

    Args:
        input: The first elements.
        alpha: Multiplies every element.
        beta: Is added to every product.
        output: As many results.
        stream: The CPU to compute on.

    Raises:
        `UNEXPECTED_DIMENSIONS` when the lengths differ.
    """
    comptime assert _is_plain(kind), "complex and block-scaled vectors have overloads of their own"
    _require(len(input) == len(output), "nk_each_scale")
    var alpha_crossed = Scalar[factor_of(kind)](alpha)
    var beta_crossed = Scalar[factor_of(kind)](beta)
    _check(
        stream.library()
        .symbols()
        .each_scale.kernel[kind]()(
            _input(input),
            kind.dimensions_in(len(output) * size_of[Scalar[dtype]]()),
            _factor(alpha_crossed),
            _factor(beta_crossed),
            _output(output),
            stream.capabilities(),
            stream.handle(),
        ),
        "nk_each_scale",
    )


def scale[
    dtype: DType,
    factor_dtype: DType,
    input_origin: ImmOrigin,
    alpha_origin: ImmOrigin,
    beta_origin: ImmOrigin,
    output_origin: MutOrigin,
    //,
    kind: ScalarKind = ScalarKind.of[dtype](),
](
    input: Span[Scalar[dtype], input_origin],
    alpha: Span[Scalar[factor_dtype], alpha_origin],
    beta: Span[Scalar[factor_dtype], beta_origin],
    output: Span[Scalar[dtype], output_origin],
    stream: Stream[_],
) raises Error:
    """Writes α × inputᵢ + β. Calls `nk_each_scale_*_best`.

    Parameters:
        dtype: The type the elements are stored in, inferred.
        factor_dtype: The type of both factors, `Float64` or `Float32` as `factor_of` answers, inferred.
        input_origin: Where the first elements live, inferred.
        alpha_origin: Where the first factor lives, inferred.
        beta_origin: Where the second factor lives, inferred.
        output_origin: Where the results live, inferred.
        kind: The kind they stand for, like `E3M2` for FP6 kept in bytes.

    Args:
        input: The first elements.
        alpha: One factor the stream reaches until it is done. Multiplies every element.
        beta: One more, kept as long. Is added to every product.
        output: As many results.
        stream: Where to compute.

    Raises:
        `UNEXPECTED_DIMENSIONS` when the lengths differ.
    """
    comptime assert _is_plain(kind), "complex and block-scaled vectors have overloads of their own"
    comptime assert factor_dtype == factor_of(kind), "the factors are of another type"
    _require(
        len(input) == len(output) and len(alpha) == 1 and len(beta) == 1,
        "nk_each_scale",
    )
    _check(
        stream.library()
        .symbols()
        .each_scale.kernel[kind]()(
            _input(input),
            kind.dimensions_in(len(output) * size_of[Scalar[dtype]]()),
            _input(alpha),
            _input(beta),
            _output(output),
            stream.capabilities(),
            stream.handle(),
        ),
        "nk_each_scale",
    )


def scale_inplace[
    dtype: DType, data_origin: MutOrigin, //, kind: ScalarKind = ScalarKind.of[dtype]()
](data: Span[Scalar[dtype], data_origin], alpha: Float64, beta: Float64, stream: CPUStream,) raises Error:
    """Writes α × dataᵢ + β, in place. Calls `nk_each_scale_*_best`.

    Parameters:
        dtype: The type the elements are stored in, inferred.
        data_origin: Where the results live, inferred.
        kind: The kind they stand for, like `E3M2` for FP6 kept in bytes.

    Args:
        data: The elements, overwritten by the results.
        alpha: Multiplies every element.
        beta: Is added to every product.
        stream: The CPU to compute on.

    Raises:
        `MISSING_KERNEL` when no capability of the stream has the kernel.
    """
    comptime assert _is_plain(kind), "complex and block-scaled vectors have overloads of their own"
    var alpha_crossed = Scalar[factor_of(kind)](alpha)
    var beta_crossed = Scalar[factor_of(kind)](beta)
    _check(
        stream.library()
        .symbols()
        .each_scale.kernel[kind]()(
            _input(data),
            kind.dimensions_in(len(data) * size_of[Scalar[dtype]]()),
            _factor(alpha_crossed),
            _factor(beta_crossed),
            _output(data),
            stream.capabilities(),
            stream.handle(),
        ),
        "nk_each_scale",
    )


def scale[
    dtype: DType, input_origin: ImmOrigin, output_origin: MutOrigin, //
](
    input: Span[ComplexScalar[dtype], input_origin],
    alpha: ComplexScalar[DType.float64],
    beta: ComplexScalar[DType.float64],
    output: Span[ComplexScalar[dtype], output_origin],
    stream: CPUStream,
) raises Error:
    """Writes α × inputᵢ + β of complex numbers. Calls `nk_each_scale_*_best`.

    Parameters:
        dtype: The type of either part, inferred.
        input_origin: Where the first elements live, inferred.
        output_origin: Where the results live, inferred.

    Args:
        input: The first elements.
        alpha: Multiplies every element.
        beta: Is added to every product.
        output: As many results.
        stream: The CPU to compute on.

    Raises:
        `UNEXPECTED_DIMENSIONS` when the lengths differ.
    """
    comptime kind = ScalarKind.of_complex[dtype]()
    _require(len(input) == len(output), "nk_each_scale")
    var alpha_crossed = ComplexScalar[factor_of(kind)](
        Scalar[factor_of(kind)](alpha.re), Scalar[factor_of(kind)](alpha.im)
    )
    var beta_crossed = ComplexScalar[factor_of(kind)](
        Scalar[factor_of(kind)](beta.re), Scalar[factor_of(kind)](beta.im)
    )
    _check(
        stream.library()
        .symbols()
        .each_scale.kernel[kind]()(
            _input(input),
            len(output),
            _factor(alpha_crossed),
            _factor(beta_crossed),
            _output(output),
            stream.capabilities(),
            stream.handle(),
        ),
        "nk_each_scale",
    )


def scale[
    dtype: DType,
    factor_dtype: DType,
    input_origin: ImmOrigin,
    alpha_origin: ImmOrigin,
    beta_origin: ImmOrigin,
    output_origin: MutOrigin,
    //,
](
    input: Span[ComplexScalar[dtype], input_origin],
    alpha: Span[ComplexScalar[factor_dtype], alpha_origin],
    beta: Span[ComplexScalar[factor_dtype], beta_origin],
    output: Span[ComplexScalar[dtype], output_origin],
    stream: Stream[_],
) raises Error:
    """Writes α × inputᵢ + β of complex numbers. Calls `nk_each_scale_*_best`.

    Parameters:
        dtype: The type of either part, inferred.
        factor_dtype: The type of both factors, `Float64` or `Float32` as `factor_of` answers, inferred.
        input_origin: Where the first elements live, inferred.
        alpha_origin: Where the first factor lives, inferred.
        beta_origin: Where the second factor lives, inferred.
        output_origin: Where the results live, inferred.

    Args:
        input: The first elements.
        alpha: One factor the stream reaches until it is done. Multiplies every element.
        beta: One more, kept as long. Is added to every product.
        output: As many results.
        stream: Where to compute.

    Raises:
        `UNEXPECTED_DIMENSIONS` when the lengths differ.
    """
    comptime kind = ScalarKind.of_complex[dtype]()
    comptime assert factor_dtype == factor_of(kind), "the factors are of another type"
    _require(
        len(input) == len(output) and len(alpha) == 1 and len(beta) == 1,
        "nk_each_scale",
    )
    _check(
        stream.library()
        .symbols()
        .each_scale.kernel[kind]()(
            _input(input),
            len(output),
            _input(alpha),
            _input(beta),
            _output(output),
            stream.capabilities(),
            stream.handle(),
        ),
        "nk_each_scale",
    )


def scale_inplace[
    dtype: DType, data_origin: MutOrigin, //
](
    data: Span[ComplexScalar[dtype], data_origin],
    alpha: ComplexScalar[DType.float64],
    beta: ComplexScalar[DType.float64],
    stream: CPUStream,
) raises Error:
    """Writes α × dataᵢ + β of complex numbers in place. Calls `nk_each_scale_*_best`.

    Parameters:
        dtype: The type of either part, inferred.
        data_origin: Where the results live, inferred.

    Args:
        data: The elements, overwritten by the results.
        alpha: Multiplies every element.
        beta: Is added to every product.
        stream: The CPU to compute on.

    Raises:
        `MISSING_KERNEL` when no capability of the stream has the kernel.
    """
    comptime kind = ScalarKind.of_complex[dtype]()
    var alpha_crossed = ComplexScalar[factor_of(kind)](
        Scalar[factor_of(kind)](alpha.re), Scalar[factor_of(kind)](alpha.im)
    )
    var beta_crossed = ComplexScalar[factor_of(kind)](
        Scalar[factor_of(kind)](beta.re), Scalar[factor_of(kind)](beta.im)
    )
    _check(
        stream.library()
        .symbols()
        .each_scale.kernel[kind]()(
            _input(data),
            len(data),
            _factor(alpha_crossed),
            _factor(beta_crossed),
            _output(data),
            stream.capabilities(),
            stream.handle(),
        ),
        "nk_each_scale",
    )


def add[
    dtype: DType,
    lhs_origin: ImmOrigin,
    rhs_origin: ImmOrigin,
    output_origin: MutOrigin,
    //,
    kind: ScalarKind = ScalarKind.of[dtype](),
](
    lhs: Span[Scalar[dtype], lhs_origin],
    rhs: Span[Scalar[dtype], rhs_origin],
    output: Span[Scalar[dtype], output_origin],
    stream: Stream[_],
) raises Error:
    """Writes lhsᵢ + rhsᵢ, saturating integers. Calls `nk_each_sum_*_best`.

    Parameters:
        dtype: The type the elements are stored in, inferred.
        lhs_origin: Where the first elements live, inferred.
        rhs_origin: Where the second elements live, inferred.
        output_origin: Where the results live, inferred.
        kind: The kind they stand for, like `E3M2` for FP6 kept in bytes.

    Args:
        lhs: The first elements.
        rhs: As many second elements.
        output: As many results.
        stream: Where to compute.

    Raises:
        `UNEXPECTED_DIMENSIONS` when the lengths differ.
    """
    comptime assert _is_plain(kind), "complex and block-scaled vectors have overloads of their own"
    _require(len(lhs) == len(output) and len(rhs) == len(output), "nk_each_sum")
    _check(
        stream.library()
        .symbols()
        .each_sum.kernel[kind]()(
            _input(lhs),
            _input(rhs),
            kind.dimensions_in(len(output) * size_of[Scalar[dtype]]()),
            _output(output),
            stream.capabilities(),
            stream.handle(),
        ),
        "nk_each_sum",
    )


def add_inplace[
    dtype: DType, rhs_origin: ImmOrigin, data_origin: MutOrigin, //, kind: ScalarKind = ScalarKind.of[dtype]()
](data: Span[Scalar[dtype], data_origin], rhs: Span[Scalar[dtype], rhs_origin], stream: Stream[_],) raises Error:
    """Writes dataᵢ + rhsᵢ, saturating integers, in place. Calls `nk_each_sum_*_best`.

    Parameters:
        dtype: The type the elements are stored in, inferred.
        rhs_origin: Where the second elements live, inferred.
        data_origin: Where the results live, inferred.
        kind: The kind they stand for, like `E3M2` for FP6 kept in bytes.

    Args:
        data: The elements, overwritten by the results.
        rhs: As many second elements.
        stream: Where to compute.

    Raises:
        `UNEXPECTED_DIMENSIONS` when the lengths differ.
    """
    comptime assert _is_plain(kind), "complex and block-scaled vectors have overloads of their own"
    _require(len(data) == len(rhs), "nk_each_sum")
    _check(
        stream.library()
        .symbols()
        .each_sum.kernel[kind]()(
            _input(data),
            _input(rhs),
            kind.dimensions_in(len(data) * size_of[Scalar[dtype]]()),
            _output(data),
            stream.capabilities(),
            stream.handle(),
        ),
        "nk_each_sum",
    )


def add[
    dtype: DType, lhs_origin: ImmOrigin, rhs_origin: ImmOrigin, output_origin: MutOrigin, //
](
    lhs: Span[ComplexScalar[dtype], lhs_origin],
    rhs: Span[ComplexScalar[dtype], rhs_origin],
    output: Span[ComplexScalar[dtype], output_origin],
    stream: Stream[_],
) raises Error:
    """Writes lhsᵢ + rhsᵢ of complex numbers. Calls `nk_each_sum_*_best`.

    Parameters:
        dtype: The type of either part, inferred.
        lhs_origin: Where the first elements live, inferred.
        rhs_origin: Where the second elements live, inferred.
        output_origin: Where the results live, inferred.

    Args:
        lhs: The first elements.
        rhs: As many second elements.
        output: As many results.
        stream: Where to compute.

    Raises:
        `UNEXPECTED_DIMENSIONS` when the lengths differ.
    """
    comptime kind = ScalarKind.of_complex[dtype]()
    _require(len(lhs) == len(output) and len(rhs) == len(output), "nk_each_sum")
    _check(
        stream.library()
        .symbols()
        .each_sum.kernel[kind]()(
            _input(lhs),
            _input(rhs),
            len(output),
            _output(output),
            stream.capabilities(),
            stream.handle(),
        ),
        "nk_each_sum",
    )


def add_inplace[
    dtype: DType, rhs_origin: ImmOrigin, data_origin: MutOrigin, //
](
    data: Span[ComplexScalar[dtype], data_origin],
    rhs: Span[ComplexScalar[dtype], rhs_origin],
    stream: Stream[_],
) raises Error:
    """Writes dataᵢ + rhsᵢ of complex numbers in place. Calls `nk_each_sum_*_best`.

    Parameters:
        dtype: The type of either part, inferred.
        rhs_origin: Where the second elements live, inferred.
        data_origin: Where the results live, inferred.

    Args:
        data: The elements, overwritten by the results.
        rhs: As many second elements.
        stream: Where to compute.

    Raises:
        `UNEXPECTED_DIMENSIONS` when the lengths differ.
    """
    comptime kind = ScalarKind.of_complex[dtype]()
    _require(len(data) == len(rhs), "nk_each_sum")
    _check(
        stream.library()
        .symbols()
        .each_sum.kernel[kind]()(
            _input(data),
            _input(rhs),
            len(data),
            _output(data),
            stream.capabilities(),
            stream.handle(),
        ),
        "nk_each_sum",
    )


def blend[
    dtype: DType,
    lhs_origin: ImmOrigin,
    rhs_origin: ImmOrigin,
    output_origin: MutOrigin,
    //,
    kind: ScalarKind = ScalarKind.of[dtype](),
](
    lhs: Span[Scalar[dtype], lhs_origin],
    rhs: Span[Scalar[dtype], rhs_origin],
    alpha: Float64,
    beta: Float64,
    output: Span[Scalar[dtype], output_origin],
    stream: CPUStream,
) raises Error:
    """Writes α × lhsᵢ + β × rhsᵢ. Calls `nk_each_blend_*_best`.

    Parameters:
        dtype: The type the elements are stored in, inferred.
        lhs_origin: Where the first elements live, inferred.
        rhs_origin: Where the second elements live, inferred.
        output_origin: Where the results live, inferred.
        kind: The kind they stand for, like `E3M2` for FP6 kept in bytes.

    Args:
        lhs: The first elements.
        rhs: As many second elements.
        alpha: Multiplies the first side.
        beta: Multiplies the second side.
        output: As many results.
        stream: The CPU to compute on.

    Raises:
        `UNEXPECTED_DIMENSIONS` when the lengths differ.
    """
    comptime assert _is_plain(kind), "complex and block-scaled vectors have overloads of their own"
    _require(len(lhs) == len(output) and len(rhs) == len(output), "nk_each_blend")
    var alpha_crossed = Scalar[factor_of(kind)](alpha)
    var beta_crossed = Scalar[factor_of(kind)](beta)
    _check(
        stream.library()
        .symbols()
        .each_blend.kernel[kind]()(
            _input(lhs),
            _input(rhs),
            kind.dimensions_in(len(output) * size_of[Scalar[dtype]]()),
            _factor(alpha_crossed),
            _factor(beta_crossed),
            _output(output),
            stream.capabilities(),
            stream.handle(),
        ),
        "nk_each_blend",
    )


def blend[
    dtype: DType,
    factor_dtype: DType,
    lhs_origin: ImmOrigin,
    rhs_origin: ImmOrigin,
    alpha_origin: ImmOrigin,
    beta_origin: ImmOrigin,
    output_origin: MutOrigin,
    //,
    kind: ScalarKind = ScalarKind.of[dtype](),
](
    lhs: Span[Scalar[dtype], lhs_origin],
    rhs: Span[Scalar[dtype], rhs_origin],
    alpha: Span[Scalar[factor_dtype], alpha_origin],
    beta: Span[Scalar[factor_dtype], beta_origin],
    output: Span[Scalar[dtype], output_origin],
    stream: Stream[_],
) raises Error:
    """Writes α × lhsᵢ + β × rhsᵢ. Calls `nk_each_blend_*_best`.

    Parameters:
        dtype: The type the elements are stored in, inferred.
        factor_dtype: The type of both factors, `Float64` or `Float32` as `factor_of` answers, inferred.
        lhs_origin: Where the first elements live, inferred.
        rhs_origin: Where the second elements live, inferred.
        alpha_origin: Where the first factor lives, inferred.
        beta_origin: Where the second factor lives, inferred.
        output_origin: Where the results live, inferred.
        kind: The kind they stand for, like `E3M2` for FP6 kept in bytes.

    Args:
        lhs: The first elements.
        rhs: As many second elements.
        alpha: One factor the stream reaches until it is done. Multiplies the first side.
        beta: One more, kept as long. Multiplies the second side.
        output: As many results.
        stream: Where to compute.

    Raises:
        `UNEXPECTED_DIMENSIONS` when the lengths differ.
    """
    comptime assert _is_plain(kind), "complex and block-scaled vectors have overloads of their own"
    comptime assert factor_dtype == factor_of(kind), "the factors are of another type"
    _require(
        len(lhs) == len(output) and len(rhs) == len(output) and len(alpha) == 1 and len(beta) == 1,
        "nk_each_blend",
    )
    _check(
        stream.library()
        .symbols()
        .each_blend.kernel[kind]()(
            _input(lhs),
            _input(rhs),
            kind.dimensions_in(len(output) * size_of[Scalar[dtype]]()),
            _input(alpha),
            _input(beta),
            _output(output),
            stream.capabilities(),
            stream.handle(),
        ),
        "nk_each_blend",
    )


def blend_inplace[
    dtype: DType, rhs_origin: ImmOrigin, data_origin: MutOrigin, //, kind: ScalarKind = ScalarKind.of[dtype]()
](
    data: Span[Scalar[dtype], data_origin],
    rhs: Span[Scalar[dtype], rhs_origin],
    alpha: Float64,
    beta: Float64,
    stream: CPUStream,
) raises Error:
    """Writes α × dataᵢ + β × rhsᵢ, in place. Calls `nk_each_blend_*_best`.

    Parameters:
        dtype: The type the elements are stored in, inferred.
        rhs_origin: Where the second elements live, inferred.
        data_origin: Where the results live, inferred.
        kind: The kind they stand for, like `E3M2` for FP6 kept in bytes.

    Args:
        data: The elements, overwritten by the results.
        rhs: As many second elements.
        alpha: Multiplies the first side.
        beta: Multiplies the second side.
        stream: The CPU to compute on.

    Raises:
        `UNEXPECTED_DIMENSIONS` when the lengths differ.
    """
    comptime assert _is_plain(kind), "complex and block-scaled vectors have overloads of their own"
    _require(len(data) == len(rhs), "nk_each_blend")
    var alpha_crossed = Scalar[factor_of(kind)](alpha)
    var beta_crossed = Scalar[factor_of(kind)](beta)
    _check(
        stream.library()
        .symbols()
        .each_blend.kernel[kind]()(
            _input(data),
            _input(rhs),
            kind.dimensions_in(len(data) * size_of[Scalar[dtype]]()),
            _factor(alpha_crossed),
            _factor(beta_crossed),
            _output(data),
            stream.capabilities(),
            stream.handle(),
        ),
        "nk_each_blend",
    )


def blend[
    dtype: DType, lhs_origin: ImmOrigin, rhs_origin: ImmOrigin, output_origin: MutOrigin, //
](
    lhs: Span[ComplexScalar[dtype], lhs_origin],
    rhs: Span[ComplexScalar[dtype], rhs_origin],
    alpha: ComplexScalar[DType.float64],
    beta: ComplexScalar[DType.float64],
    output: Span[ComplexScalar[dtype], output_origin],
    stream: CPUStream,
) raises Error:
    """Writes α × lhsᵢ + β × rhsᵢ of complex numbers. Calls `nk_each_blend_*_best`.

    Parameters:
        dtype: The type of either part, inferred.
        lhs_origin: Where the first elements live, inferred.
        rhs_origin: Where the second elements live, inferred.
        output_origin: Where the results live, inferred.

    Args:
        lhs: The first elements.
        rhs: As many second elements.
        alpha: Multiplies the first side.
        beta: Multiplies the second side.
        output: As many results.
        stream: The CPU to compute on.

    Raises:
        `UNEXPECTED_DIMENSIONS` when the lengths differ.
    """
    comptime kind = ScalarKind.of_complex[dtype]()
    _require(len(lhs) == len(output) and len(rhs) == len(output), "nk_each_blend")
    var alpha_crossed = ComplexScalar[factor_of(kind)](
        Scalar[factor_of(kind)](alpha.re), Scalar[factor_of(kind)](alpha.im)
    )
    var beta_crossed = ComplexScalar[factor_of(kind)](
        Scalar[factor_of(kind)](beta.re), Scalar[factor_of(kind)](beta.im)
    )
    _check(
        stream.library()
        .symbols()
        .each_blend.kernel[kind]()(
            _input(lhs),
            _input(rhs),
            len(output),
            _factor(alpha_crossed),
            _factor(beta_crossed),
            _output(output),
            stream.capabilities(),
            stream.handle(),
        ),
        "nk_each_blend",
    )


def blend[
    dtype: DType,
    factor_dtype: DType,
    lhs_origin: ImmOrigin,
    rhs_origin: ImmOrigin,
    alpha_origin: ImmOrigin,
    beta_origin: ImmOrigin,
    output_origin: MutOrigin,
    //,
](
    lhs: Span[ComplexScalar[dtype], lhs_origin],
    rhs: Span[ComplexScalar[dtype], rhs_origin],
    alpha: Span[ComplexScalar[factor_dtype], alpha_origin],
    beta: Span[ComplexScalar[factor_dtype], beta_origin],
    output: Span[ComplexScalar[dtype], output_origin],
    stream: Stream[_],
) raises Error:
    """Writes α × lhsᵢ + β × rhsᵢ of complex numbers. Calls `nk_each_blend_*_best`.

    Parameters:
        dtype: The type of either part, inferred.
        factor_dtype: The type of both factors, `Float64` or `Float32` as `factor_of` answers, inferred.
        lhs_origin: Where the first elements live, inferred.
        rhs_origin: Where the second elements live, inferred.
        alpha_origin: Where the first factor lives, inferred.
        beta_origin: Where the second factor lives, inferred.
        output_origin: Where the results live, inferred.

    Args:
        lhs: The first elements.
        rhs: As many second elements.
        alpha: One factor the stream reaches until it is done. Multiplies the first side.
        beta: One more, kept as long. Multiplies the second side.
        output: As many results.
        stream: Where to compute.

    Raises:
        `UNEXPECTED_DIMENSIONS` when the lengths differ.
    """
    comptime kind = ScalarKind.of_complex[dtype]()
    comptime assert factor_dtype == factor_of(kind), "the factors are of another type"
    _require(
        len(lhs) == len(output) and len(rhs) == len(output) and len(alpha) == 1 and len(beta) == 1,
        "nk_each_blend",
    )
    _check(
        stream.library()
        .symbols()
        .each_blend.kernel[kind]()(
            _input(lhs),
            _input(rhs),
            len(output),
            _input(alpha),
            _input(beta),
            _output(output),
            stream.capabilities(),
            stream.handle(),
        ),
        "nk_each_blend",
    )


def blend_inplace[
    dtype: DType, rhs_origin: ImmOrigin, data_origin: MutOrigin, //
](
    data: Span[ComplexScalar[dtype], data_origin],
    rhs: Span[ComplexScalar[dtype], rhs_origin],
    alpha: ComplexScalar[DType.float64],
    beta: ComplexScalar[DType.float64],
    stream: CPUStream,
) raises Error:
    """Writes α × dataᵢ + β × rhsᵢ of complex numbers in place. Calls `nk_each_blend_*_best`.

    Parameters:
        dtype: The type of either part, inferred.
        rhs_origin: Where the second elements live, inferred.
        data_origin: Where the results live, inferred.

    Args:
        data: The elements, overwritten by the results.
        rhs: As many second elements.
        alpha: Multiplies the first side.
        beta: Multiplies the second side.
        stream: The CPU to compute on.

    Raises:
        `UNEXPECTED_DIMENSIONS` when the lengths differ.
    """
    comptime kind = ScalarKind.of_complex[dtype]()
    _require(len(data) == len(rhs), "nk_each_blend")
    var alpha_crossed = ComplexScalar[factor_of(kind)](
        Scalar[factor_of(kind)](alpha.re), Scalar[factor_of(kind)](alpha.im)
    )
    var beta_crossed = ComplexScalar[factor_of(kind)](
        Scalar[factor_of(kind)](beta.re), Scalar[factor_of(kind)](beta.im)
    )
    _check(
        stream.library()
        .symbols()
        .each_blend.kernel[kind]()(
            _input(data),
            _input(rhs),
            len(data),
            _factor(alpha_crossed),
            _factor(beta_crossed),
            _output(data),
            stream.capabilities(),
            stream.handle(),
        ),
        "nk_each_blend",
    )


def fma[
    dtype: DType, //
](lhs: Scalar[dtype], rhs: Scalar[dtype], addend: Scalar[dtype], stream: CPUStream) -> Scalar[dtype]:
    """`lhs` × `rhs` + `addend`, rounded once. Calls `nk_{f64,f32,f16}_fma_best`.

    Parameters:
        dtype: `Float64`, `Float32` or `Float16`, inferred.

    Args:
        lhs: The first factor.
        rhs: The second factor.
        addend: The addend.
        stream: The CPU whose capabilities to use.

    Returns:
        The result.
    """
    ref symbols = stream.library().symbols()
    comptime if dtype == DType.float64:
        return Scalar[dtype](symbols.f64_fma(Float64(lhs), Float64(rhs), Float64(addend), stream.capabilities()))
    elif dtype == DType.float32:
        return Scalar[dtype](symbols.f32_fma(Float32(lhs), Float32(rhs), Float32(addend), stream.capabilities()))
    else:
        comptime assert dtype == DType.float16, "no kernel for this type"
        return bitcast[dtype, 1](
            symbols.f16_fma(
                bitcast[DType.uint16, 1](lhs),
                bitcast[DType.uint16, 1](rhs),
                bitcast[DType.uint16, 1](addend),
                stream.capabilities(),
            )
        )


def fma[
    dtype: DType,
    lhs_origin: ImmOrigin,
    rhs_origin: ImmOrigin,
    addend_origin: ImmOrigin,
    output_origin: MutOrigin,
    //,
    kind: ScalarKind = ScalarKind.of[dtype](),
](
    lhs: Span[Scalar[dtype], lhs_origin],
    rhs: Span[Scalar[dtype], rhs_origin],
    addend: Span[Scalar[dtype], addend_origin],
    alpha: Float64,
    beta: Float64,
    output: Span[Scalar[dtype], output_origin],
    stream: CPUStream,
) raises Error:
    """Writes α × lhsᵢ × rhsᵢ + β × addendᵢ. Calls `nk_each_fma_*_best`.

    Parameters:
        dtype: The type the elements are stored in, inferred.
        lhs_origin: Where the first elements live, inferred.
        rhs_origin: Where the second elements live, inferred.
        addend_origin: Where the addends live, inferred.
        output_origin: Where the results live, inferred.
        kind: The kind they stand for, like `E3M2` for FP6 kept in bytes.

    Args:
        lhs: The first elements.
        rhs: As many second elements.
        addend: As many addends.
        alpha: Multiplies every product.
        beta: Multiplies every addend.
        output: As many results.
        stream: The CPU to compute on.

    Raises:
        `UNEXPECTED_DIMENSIONS` when the lengths differ.
    """
    comptime assert _is_plain(kind), "complex and block-scaled vectors have overloads of their own"
    _require(len(lhs) == len(output) and len(rhs) == len(output) and len(addend) == len(output), "nk_each_fma")
    var alpha_crossed = Scalar[factor_of(kind)](alpha)
    var beta_crossed = Scalar[factor_of(kind)](beta)
    _check(
        stream.library()
        .symbols()
        .each_fma.kernel[kind]()(
            _input(lhs),
            _input(rhs),
            _input(addend),
            kind.dimensions_in(len(output) * size_of[Scalar[dtype]]()),
            _factor(alpha_crossed),
            _factor(beta_crossed),
            _output(output),
            stream.capabilities(),
            stream.handle(),
        ),
        "nk_each_fma",
    )


def fma[
    dtype: DType,
    factor_dtype: DType,
    lhs_origin: ImmOrigin,
    rhs_origin: ImmOrigin,
    addend_origin: ImmOrigin,
    alpha_origin: ImmOrigin,
    beta_origin: ImmOrigin,
    output_origin: MutOrigin,
    //,
    kind: ScalarKind = ScalarKind.of[dtype](),
](
    lhs: Span[Scalar[dtype], lhs_origin],
    rhs: Span[Scalar[dtype], rhs_origin],
    addend: Span[Scalar[dtype], addend_origin],
    alpha: Span[Scalar[factor_dtype], alpha_origin],
    beta: Span[Scalar[factor_dtype], beta_origin],
    output: Span[Scalar[dtype], output_origin],
    stream: Stream[_],
) raises Error:
    """Writes α × lhsᵢ × rhsᵢ + β × addendᵢ. Calls `nk_each_fma_*_best`.

    Parameters:
        dtype: The type the elements are stored in, inferred.
        factor_dtype: The type of both factors, `Float64` or `Float32` as `factor_of` answers, inferred.
        lhs_origin: Where the first elements live, inferred.
        rhs_origin: Where the second elements live, inferred.
        addend_origin: Where the addends live, inferred.
        alpha_origin: Where the first factor lives, inferred.
        beta_origin: Where the second factor lives, inferred.
        output_origin: Where the results live, inferred.
        kind: The kind they stand for, like `E3M2` for FP6 kept in bytes.

    Args:
        lhs: The first elements.
        rhs: As many second elements.
        addend: As many addends.
        alpha: One factor the stream reaches until it is done. Multiplies every product.
        beta: One more, kept as long. Multiplies every addend.
        output: As many results.
        stream: Where to compute.

    Raises:
        `UNEXPECTED_DIMENSIONS` when the lengths differ.
    """
    comptime assert _is_plain(kind), "complex and block-scaled vectors have overloads of their own"
    comptime assert factor_dtype == factor_of(kind), "the factors are of another type"
    _require(
        len(lhs) == len(output)
        and len(rhs) == len(output)
        and len(addend) == len(output)
        and len(alpha) == 1
        and len(beta) == 1,
        "nk_each_fma",
    )
    _check(
        stream.library()
        .symbols()
        .each_fma.kernel[kind]()(
            _input(lhs),
            _input(rhs),
            _input(addend),
            kind.dimensions_in(len(output) * size_of[Scalar[dtype]]()),
            _input(alpha),
            _input(beta),
            _output(output),
            stream.capabilities(),
            stream.handle(),
        ),
        "nk_each_fma",
    )


def fma_inplace[
    dtype: DType, rhs_origin: ImmOrigin, data_origin: MutOrigin, //, kind: ScalarKind = ScalarKind.of[dtype]()
](
    data: Span[Scalar[dtype], data_origin],
    rhs: Span[Scalar[dtype], rhs_origin],
    alpha: Float64,
    beta: Float64,
    stream: CPUStream,
) raises Error:
    """Writes α × dataᵢ × rhsᵢ + β × dataᵢ, in place. Calls `nk_each_fma_*_best`.

    Parameters:
        dtype: The type the elements are stored in, inferred.
        rhs_origin: Where the second elements live, inferred.
        data_origin: Where the results live, inferred.
        kind: The kind they stand for, like `E3M2` for FP6 kept in bytes.

    Args:
        data: The elements, overwritten by the results.
        rhs: As many second elements.
        alpha: Multiplies every product.
        beta: Multiplies every addend.
        stream: The CPU to compute on.

    Raises:
        `UNEXPECTED_DIMENSIONS` when the lengths differ.
    """
    comptime assert _is_plain(kind), "complex and block-scaled vectors have overloads of their own"
    _require(len(data) == len(rhs), "nk_each_fma")
    var alpha_crossed = Scalar[factor_of(kind)](alpha)
    var beta_crossed = Scalar[factor_of(kind)](beta)
    _check(
        stream.library()
        .symbols()
        .each_fma.kernel[kind]()(
            _input(data),
            _input(rhs),
            _input(data),
            kind.dimensions_in(len(data) * size_of[Scalar[dtype]]()),
            _factor(alpha_crossed),
            _factor(beta_crossed),
            _output(data),
            stream.capabilities(),
            stream.handle(),
        ),
        "nk_each_fma",
    )


def fma[
    dtype: DType, lhs_origin: ImmOrigin, rhs_origin: ImmOrigin, addend_origin: ImmOrigin, output_origin: MutOrigin, //
](
    lhs: Span[ComplexScalar[dtype], lhs_origin],
    rhs: Span[ComplexScalar[dtype], rhs_origin],
    addend: Span[ComplexScalar[dtype], addend_origin],
    alpha: ComplexScalar[DType.float64],
    beta: ComplexScalar[DType.float64],
    output: Span[ComplexScalar[dtype], output_origin],
    stream: CPUStream,
) raises Error:
    """Writes α × lhsᵢ × rhsᵢ + β × addendᵢ of complex numbers. Calls `nk_each_fma_*_best`.

    Parameters:
        dtype: The type of either part, inferred.
        lhs_origin: Where the first elements live, inferred.
        rhs_origin: Where the second elements live, inferred.
        addend_origin: Where the addends live, inferred.
        output_origin: Where the results live, inferred.

    Args:
        lhs: The first elements.
        rhs: As many second elements.
        addend: As many addends.
        alpha: Multiplies every product.
        beta: Multiplies every addend.
        output: As many results.
        stream: The CPU to compute on.

    Raises:
        `UNEXPECTED_DIMENSIONS` when the lengths differ.
    """
    comptime kind = ScalarKind.of_complex[dtype]()
    _require(len(lhs) == len(output) and len(rhs) == len(output) and len(addend) == len(output), "nk_each_fma")
    var alpha_crossed = ComplexScalar[factor_of(kind)](
        Scalar[factor_of(kind)](alpha.re), Scalar[factor_of(kind)](alpha.im)
    )
    var beta_crossed = ComplexScalar[factor_of(kind)](
        Scalar[factor_of(kind)](beta.re), Scalar[factor_of(kind)](beta.im)
    )
    _check(
        stream.library()
        .symbols()
        .each_fma.kernel[kind]()(
            _input(lhs),
            _input(rhs),
            _input(addend),
            len(output),
            _factor(alpha_crossed),
            _factor(beta_crossed),
            _output(output),
            stream.capabilities(),
            stream.handle(),
        ),
        "nk_each_fma",
    )


def fma[
    dtype: DType,
    factor_dtype: DType,
    lhs_origin: ImmOrigin,
    rhs_origin: ImmOrigin,
    addend_origin: ImmOrigin,
    alpha_origin: ImmOrigin,
    beta_origin: ImmOrigin,
    output_origin: MutOrigin,
    //,
](
    lhs: Span[ComplexScalar[dtype], lhs_origin],
    rhs: Span[ComplexScalar[dtype], rhs_origin],
    addend: Span[ComplexScalar[dtype], addend_origin],
    alpha: Span[ComplexScalar[factor_dtype], alpha_origin],
    beta: Span[ComplexScalar[factor_dtype], beta_origin],
    output: Span[ComplexScalar[dtype], output_origin],
    stream: Stream[_],
) raises Error:
    """Writes α × lhsᵢ × rhsᵢ + β × addendᵢ of complex numbers. Calls `nk_each_fma_*_best`.

    Parameters:
        dtype: The type of either part, inferred.
        factor_dtype: The type of both factors, `Float64` or `Float32` as `factor_of` answers, inferred.
        lhs_origin: Where the first elements live, inferred.
        rhs_origin: Where the second elements live, inferred.
        addend_origin: Where the addends live, inferred.
        alpha_origin: Where the first factor lives, inferred.
        beta_origin: Where the second factor lives, inferred.
        output_origin: Where the results live, inferred.

    Args:
        lhs: The first elements.
        rhs: As many second elements.
        addend: As many addends.
        alpha: One factor the stream reaches until it is done. Multiplies every product.
        beta: One more, kept as long. Multiplies every addend.
        output: As many results.
        stream: Where to compute.

    Raises:
        `UNEXPECTED_DIMENSIONS` when the lengths differ.
    """
    comptime kind = ScalarKind.of_complex[dtype]()
    comptime assert factor_dtype == factor_of(kind), "the factors are of another type"
    _require(
        len(lhs) == len(output)
        and len(rhs) == len(output)
        and len(addend) == len(output)
        and len(alpha) == 1
        and len(beta) == 1,
        "nk_each_fma",
    )
    _check(
        stream.library()
        .symbols()
        .each_fma.kernel[kind]()(
            _input(lhs),
            _input(rhs),
            _input(addend),
            len(output),
            _input(alpha),
            _input(beta),
            _output(output),
            stream.capabilities(),
            stream.handle(),
        ),
        "nk_each_fma",
    )


def fma_inplace[
    dtype: DType, rhs_origin: ImmOrigin, data_origin: MutOrigin, //
](
    data: Span[ComplexScalar[dtype], data_origin],
    rhs: Span[ComplexScalar[dtype], rhs_origin],
    alpha: ComplexScalar[DType.float64],
    beta: ComplexScalar[DType.float64],
    stream: CPUStream,
) raises Error:
    """Writes α × dataᵢ × rhsᵢ + β × dataᵢ of complex numbers in place. Calls `nk_each_fma_*_best`.

    Parameters:
        dtype: The type of either part, inferred.
        rhs_origin: Where the second elements live, inferred.
        data_origin: Where the results live, inferred.

    Args:
        data: The elements, overwritten by the results.
        rhs: As many second elements.
        alpha: Multiplies every product.
        beta: Multiplies every addend.
        stream: The CPU to compute on.

    Raises:
        `UNEXPECTED_DIMENSIONS` when the lengths differ.
    """
    comptime kind = ScalarKind.of_complex[dtype]()
    _require(len(data) == len(rhs), "nk_each_fma")
    var alpha_crossed = ComplexScalar[factor_of(kind)](
        Scalar[factor_of(kind)](alpha.re), Scalar[factor_of(kind)](alpha.im)
    )
    var beta_crossed = ComplexScalar[factor_of(kind)](
        Scalar[factor_of(kind)](beta.re), Scalar[factor_of(kind)](beta.im)
    )
    _check(
        stream.library()
        .symbols()
        .each_fma.kernel[kind]()(
            _input(data),
            _input(rhs),
            _input(data),
            len(data),
            _factor(alpha_crossed),
            _factor(beta_crossed),
            _output(data),
            stream.capabilities(),
            stream.handle(),
        ),
        "nk_each_fma",
    )


# endregion Weighted Sums

# region Layers


def swiglu[
    kind: ScalarKind, up_kind: ScalarKind, output_kind: ScalarKind, gate_origin: ImmOrigin, up_origin: ImmOrigin, //
](
    gate: MatrixView[kind, gate_origin],
    up: MatrixView[up_kind, up_origin],
    output: MatrixSpan[output_kind, _],
    gate_scale: Float32,
    output_scale: Float32,
    stream: Stream[_],
) raises Error:
    """Writes SiLU(gate) × up, or SiLU(gate) alone when `up` has no rows. Calls `nk_each_swiglu_*_best`.

    Parameters:
        kind: The kind of the gate, inferred.
        up_kind: The same kind, inferred.
        output_kind: The same kind, inferred.
        gate_origin: Where the gate lives, inferred.
        up_origin: Where the values live, inferred.

    Args:
        gate: The gate, before its activation.
        up: The values it lets through, of the same shape, or no rows for the activation alone.
        output: The results, of the same shape.
        gate_scale: Multiplies the gate before its activation.
        output_scale: Multiplies every result.
        stream: Where to compute.

    Raises:
        `UNEXPECTED_DIMENSIONS` when the shapes differ.
    """
    comptime assert kind == up_kind and kind == output_kind, "the gate, the values and the output are of one kind"
    _require(
        gate.rows == output.rows
        and gate.columns == output.columns
        and (not up.rows or (up.rows == gate.rows and up.columns == gate.columns)),
        "nk_each_swiglu",
    )
    _check(
        stream.library()
        .symbols()
        .each_swiglu.kernel[kind]()(
            gate._address(),
            Optional(up._address()) if up.rows else None,
            output._output(),
            gate.rows,
            gate.columns,
            gate.stride_bytes,
            up.stride_bytes if up.rows else 0,
            output.stride_bytes,
            gate_scale,
            output_scale,
            stream.capabilities(),
            stream.handle(),
        ),
        "nk_each_swiglu",
    )


def swiglu_gradients[
    kind: ScalarKind, up_kind: ScalarKind, gradient_kind: ScalarKind, gate_origin: ImmOrigin, up_origin: ImmOrigin, //
](
    gate: MatrixView[kind, gate_origin],
    up: MatrixView[up_kind, up_origin],
    output_gradient: MatrixView[gradient_kind, _],
    gate_gradient: MatrixSpan[gradient_kind, _],
    up_gradient: MatrixSpan[gradient_kind, _],
    gate_scale: Float32,
    output_scale: Float32,
    stream: Stream[_],
) raises Error:
    """Writes the gradients of `swiglu` in both inputs. Calls `nk_each_swiglu_gradients_*_best`.

    Parameters:
        kind: The kind of the gate, inferred.
        up_kind: The same kind, inferred.
        gradient_kind: `F32`, inferred.
        gate_origin: Where the gate lives, inferred.
        up_origin: Where the values live, inferred.

    Args:
        gate: The gate, before its activation.
        up: The values it let through, of the same shape.
        output_gradient: The gradient of the output, of the same shape.
        gate_gradient: The gradient of the gate, of the same shape.
        up_gradient: The gradient of the values, of the same shape.
        gate_scale: As in the forward call.
        output_scale: As in the forward call.
        stream: Where to compute.

    Raises:
        `UNEXPECTED_DIMENSIONS` when the shapes differ.
    """
    comptime assert kind == up_kind, "the gate and the values are of one kind"
    comptime assert gradient_kind == ScalarKind.F32, "gradients are F32"
    _require(
        gate.rows == output_gradient.rows
        and gate.rows == gate_gradient.rows
        and gate.columns == output_gradient.columns
        and gate.columns == gate_gradient.columns
        and up.rows == up_gradient.rows
        and (
            not up.rows or (up.rows == gate.rows and up.columns == gate.columns and up_gradient.columns == gate.columns)
        ),
        "nk_each_swiglu_gradients",
    )
    _check(
        stream.library()
        .symbols()
        .each_swiglu_gradients.kernel[kind]()(
            gate._address(),
            Optional(up._address()) if up.rows else None,
            output_gradient._address(),
            gate_gradient._output(),
            Optional(up_gradient._output()) if up.rows else None,
            gate.rows,
            gate.columns,
            gate.stride_bytes,
            up.stride_bytes if up.rows else 0,
            output_gradient.stride_bytes,
            gate_gradient.stride_bytes,
            up_gradient.stride_bytes if up.rows else 0,
            gate_scale,
            output_scale,
            stream.capabilities(),
            stream.handle(),
        ),
        "nk_each_swiglu_gradients",
    )


def rmsnorm[
    kind: ScalarKind, output_kind: ScalarKind, gamma_origin: ImmOrigin, //
](
    input: MatrixView[kind, _],
    gamma: Span[Float32, gamma_origin],
    output: MatrixSpan[output_kind, _],
    groups: Int,
    epsilon: Float32,
    stream: Stream[_],
) raises Error:
    """Divides every group of a row by its root mean square, times a gain per column. Calls `nk_each_rmsnorm_*_best`.

    Parameters:
        kind: The kind of the input, inferred.
        output_kind: The same kind, inferred.
        gamma_origin: Where the gains live, inferred.

    Args:
        input: The rows to normalize.
        gamma: One gain per column of a group, or none for ones.
        output: The results, of the same shape.
        groups: How many equal groups each row holds, normalized apart.
        epsilon: Is added to the mean square.
        stream: Where to compute.

    Raises:
        `UNEXPECTED_DIMENSIONS` when the shapes differ.
    """
    comptime assert kind == output_kind, "the input and the output are of one kind"
    _require(
        input.rows == output.rows
        and input.columns == output.columns
        and groups > 0
        and input.columns % groups == 0
        and (not len(gamma) or len(gamma) == input.columns // groups),
        "nk_each_rmsnorm",
    )
    _check(
        stream.library()
        .symbols()
        .each_rmsnorm.kernel[kind]()(
            input._address(),
            _optional_input(gamma),
            output._output(),
            input.rows,
            groups,
            input.columns // groups,
            input.stride_bytes,
            output.stride_bytes,
            epsilon,
            stream.capabilities(),
            stream.handle(),
        ),
        "nk_each_rmsnorm",
    )


def rmscast[
    kind: ScalarKind, Results: _WritableMatrix, gamma_origin: ImmOrigin, //
](
    input: MatrixView[kind, _],
    gamma: Span[Float32, gamma_origin],
    output: Results,
    groups: Int,
    epsilon: Float32,
    stream: Stream[_],
) raises Error:
    """Normalizes products like `rmsnorm` and rounds once into any kind. Calls `nk_each_rmscast_*_best`.

    Parameters:
        kind: What products of the output's kind add up in, as `dot_result` answers, inferred.
        Results: A plain or block-scaled span of the kind to store, inferred.
        gamma_origin: Where the gains live, inferred.

    Args:
        input: The rows to normalize.
        gamma: One gain per column of a group, or none for ones.
        output: The results, of the same shape.
        groups: How many equal groups each row holds, normalized apart.
        epsilon: Is added to the mean square.
        stream: Where to compute.

    Raises:
        `UNEXPECTED_DIMENSIONS` when the shapes differ.
    """
    comptime output_kind = Results.stored
    comptime assert kind == ScalarKind.of[dot_result(output_kind)](), "the input is of the kind products add up in"
    var output_shape = output._shape()
    _require(
        input.rows == output_shape.rows
        and input.columns == output_shape.columns
        and groups > 0
        and input.columns % groups == 0
        and (not len(gamma) or len(gamma) == input.columns // groups),
        "nk_each_rmscast",
    )
    _check(
        stream.library()
        .symbols()
        .each_rmscast.kernel[output_kind]()(
            input._address(),
            _optional_input(gamma),
            output._output(),
            input.rows,
            groups,
            input.columns // groups,
            input.stride_bytes,
            output_shape.stride_bytes,
            epsilon,
            stream.capabilities(),
            stream.handle(),
        ),
        "nk_each_rmscast",
    )


def rmsnorm_gradients[
    kind: ScalarKind, gradient_kind: ScalarKind, gamma_origin: ImmOrigin, gamma_gradient_origin: MutOrigin, //
](
    input: MatrixView[kind, _],
    gamma: Span[Float32, gamma_origin],
    output_gradient: MatrixView[gradient_kind, _],
    input_gradient: MatrixSpan[gradient_kind, _],
    gamma_gradient: Span[Float32, gamma_gradient_origin],
    groups: Int,
    epsilon: Float32,
    stream: Stream[_],
) raises Error:
    """Writes the gradients of `rmsnorm` in its input and its gains. Calls `nk_each_rmsnorm_gradients_*_best`.

    Parameters:
        kind: The kind of the input, inferred.
        gradient_kind: `F32`, inferred.
        gamma_origin: Where the gains live, inferred.
        gamma_gradient_origin: Where their gradient lands, inferred.

    Args:
        input: The rows the forward call normalized.
        gamma: The gains of the forward call, or none for ones.
        output_gradient: The gradient of the output, of the same shape.
        input_gradient: The gradient of the input, of the same shape.
        gamma_gradient: The gradient of the gains over these rows, or none to skip it.
        groups: As in the forward call.
        epsilon: As in the forward call.
        stream: Where to compute.

    Raises:
        `UNEXPECTED_DIMENSIONS` when the shapes differ.
    """
    comptime assert gradient_kind == ScalarKind.F32, "gradients are F32"
    _require(
        input.rows == input_gradient.rows
        and input.columns == input_gradient.columns
        and groups > 0
        and input.columns % groups == 0
        and (not len(gamma) or len(gamma) == input.columns // groups)
        and input.rows == output_gradient.rows
        and input.columns == output_gradient.columns
        and (not len(gamma_gradient) or len(gamma_gradient) == input.columns // groups),
        "nk_each_rmsnorm_gradients",
    )
    _check(
        stream.library()
        .symbols()
        .each_rmsnorm_gradients.kernel[kind]()(
            input._address(),
            _optional_input(gamma),
            output_gradient._address(),
            input_gradient._output(),
            _optional_output(gamma_gradient),
            input.rows,
            groups,
            input.columns // groups,
            input.stride_bytes,
            output_gradient.stride_bytes,
            input_gradient.stride_bytes,
            epsilon,
            stream.capabilities(),
            stream.handle(),
        ),
        "nk_each_rmsnorm_gradients",
    )


def crossentropy[
    kind: ScalarKind,
    gradient_kind: ScalarKind,
    targets_origin: ImmOrigin,
    losses_origin: MutOrigin,
    log_sum_exp_origin: MutOrigin,
    gradient_origin: MutOrigin,
    //,
](
    logits: MatrixView[kind, _],
    targets: Span[UInt32, targets_origin],
    losses: Span[Float32, losses_origin],
    log_sum_exp: Span[Float32, log_sum_exp_origin],
    logits_gradient: MatrixSpan[gradient_kind, gradient_origin],
    gradient_scale: Float32,
    stream: Stream[_],
) raises Error:
    """Writes the cross-entropy of every row against one target class, and its gradient. Calls
    `nk_each_crossentropy_*_best`.

    Parameters:
        kind: The kind of the logits, inferred.
        gradient_kind: `F32`, inferred.
        targets_origin: Where the targets live, inferred.
        losses_origin: Where the losses land, inferred.
        log_sum_exp_origin: Where the log-sum-exp land, inferred.
        gradient_origin: Where the gradient lands, inferred.

    Args:
        logits: One row of classes per target.
        targets: The class of each row.
        losses: One loss per row, or none to skip them.
        log_sum_exp: One log-sum-exp per row, or none to skip them.
        logits_gradient: The gradient of the logits, of their shape, or no rows to skip it.
        gradient_scale: Multiplies the gradient, like one over the rows for the mean loss.
        stream: Where to compute.

    Raises:
        `UNEXPECTED_DIMENSIONS` when the shapes differ.
    """
    comptime assert gradient_kind == ScalarKind.F32, "gradients are F32"
    _require(
        logits.rows == len(targets)
        and (not len(losses) or len(losses) == logits.rows)
        and (not len(log_sum_exp) or len(log_sum_exp) == logits.rows)
        and (
            not logits_gradient.rows
            or (logits_gradient.rows == logits.rows and logits_gradient.columns == logits.columns)
        ),
        "nk_each_crossentropy",
    )
    _check(
        stream.library()
        .symbols()
        .each_crossentropy.kernel[kind]()(
            logits._address(),
            _input(targets),
            _optional_output(losses),
            _optional_output(log_sum_exp),
            Optional(logits_gradient._output()) if logits_gradient.rows else None,
            logits.rows,
            logits.columns,
            logits.stride_bytes,
            logits_gradient.stride_bytes if logits_gradient.rows else 0,
            gradient_scale,
            stream.capabilities(),
            stream.handle(),
        ),
        "nk_each_crossentropy",
    )


# endregion Layers
