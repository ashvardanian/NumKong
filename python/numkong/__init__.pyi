"""Type stubs for the NumKong Python bindings.

File: python/numkong/__init__.pyi
Author: Ash Vardanian
Date: August 3, 2024
"""

from collections.abc import Buffer, Callable, Sequence
from enum import IntEnum, IntFlag
from typing import Any, Literal, TypedDict, Unpack, overload

# Many annotation features depend on the Python version:
# - `typing.TypeAlias` type aliases are supported in Python 3.10-3.11.
# - `type` statements are supported from Python 3.12, replacing `typing.TypeAlias`.
# - `typing.Literal` literal types are supported from Python 3.8.
#
# We cannot maintain a separate `.pyi` file for every Python version, so assume Python 3.12 with
# NumPy available.
from numpy import dtype as _DType
from numpy.typing import NDArray

# region Forward Declarations and Shared Types

_IntegralTypeName = Literal[
    "u1",
    "uint1",
    # Sub-byte integers
    "i4",
    "int4",
    "u4",
    "uint4",
    # Signed integers
    "i64",
    "int64",
    "i32",
    "int32",
    "i16",
    "int16",
    "i8",
    "int8",
    # Unsigned integers
    "u64",
    "uint64",
    "u32",
    "uint32",
    "u16",
    "uint16",
    "u8",
    "uint8",
]
_FloatTypeName = Literal[
    "f64",
    "float64",
    "f32",
    "float32",
    "bf16",  #! Not supported by NumPy
    "bfloat16",  #! Not supported by NumPy
    "f16",
    "float16",
    "e4m3",  #! FP8 E4M3 format
    "float8_e4m3",  #! FP8 E4M3 format (long-form)
    "e5m2",  #! FP8 E5M2 format
    "float8_e5m2",  #! FP8 E5M2 format (long-form)
    "e2m3",  #! FP6 E2M3 format
    "float6_e2m3",  #! FP6 E2M3 format (long-form)
    "e3m2",  #! FP6 E3M2 format
    "float6_e3m2",  #! FP6 E3M2 format (long-form)
]
_ComplexTypeName = Literal[
    "f64c",
    "complex128",
    "f32c",
    "complex64",
    "bf16c",  #! Not supported by NumPy
    "bfloat16c",  #! Not supported by NumPy
    "bcomplex32",  #! Not supported by NumPy
    "f16c",  #! Not supported by NumPy
    "complex32",  #! Not supported by NumPy
]
_BlockScaledTypeName = Literal[
    "nvfp4",
    "mxfp4",
    "mxfp6e2m3",
    "mxfp6e3m2",
    "mxfp8e4m3",
    "mxfp8e5m2",
    "mxint8",
]
_MetricName = Literal[
    "euclidean",
    "sqeuclidean",
    "dot",
    "vdot",
    "angular",
    "hamming",
    "jaccard",
    "kullbackleibler",
    "jensenshannon",
    "bilinear",
    "mahalanobis",
    "fma",
    "blend",
]

# Scalar type classes for custom float formats, registered on the module at runtime by types.c.

class bf16:
    @property
    def dtype(self) -> Any: ...
    def __new__(cls, value: float | int = 0, /) -> bf16: ...
    def __repr__(self) -> str: ...
    def __float__(self) -> float: ...
    def __hash__(self) -> int: ...
    def __eq__(self, other: object) -> bool: ...
    def __ne__(self, other: object) -> bool: ...
    def __lt__(self, other: object) -> bool: ...
    def __le__(self, other: object) -> bool: ...
    def __gt__(self, other: object) -> bool: ...
    def __ge__(self, other: object) -> bool: ...
    def __add__(self, other: float | int | bf16) -> bf16: ...
    def __sub__(self, other: float | int | bf16) -> bf16: ...
    def __mul__(self, other: float | int | bf16) -> bf16: ...
    def __truediv__(self, other: float | int | bf16) -> bf16: ...
    def __neg__(self) -> bf16: ...
    def __abs__(self) -> bf16: ...

class f16:
    @property
    def dtype(self) -> Any: ...
    def __new__(cls, value: float | int = 0, /) -> f16: ...
    def __repr__(self) -> str: ...
    def __float__(self) -> float: ...
    def __hash__(self) -> int: ...
    def __eq__(self, other: object) -> bool: ...
    def __ne__(self, other: object) -> bool: ...
    def __lt__(self, other: object) -> bool: ...
    def __le__(self, other: object) -> bool: ...
    def __gt__(self, other: object) -> bool: ...
    def __ge__(self, other: object) -> bool: ...
    def __add__(self, other: float | int | f16) -> f16: ...
    def __sub__(self, other: float | int | f16) -> f16: ...
    def __mul__(self, other: float | int | f16) -> f16: ...
    def __truediv__(self, other: float | int | f16) -> f16: ...
    def __neg__(self) -> f16: ...
    def __abs__(self) -> f16: ...

class e4m3:
    @property
    def dtype(self) -> Any: ...
    def __new__(cls, value: float | int = 0, /) -> e4m3: ...
    def __repr__(self) -> str: ...
    def __float__(self) -> float: ...
    def __hash__(self) -> int: ...
    def __eq__(self, other: object) -> bool: ...
    def __ne__(self, other: object) -> bool: ...
    def __lt__(self, other: object) -> bool: ...
    def __le__(self, other: object) -> bool: ...
    def __gt__(self, other: object) -> bool: ...
    def __ge__(self, other: object) -> bool: ...
    def __add__(self, other: float | int | e4m3) -> e4m3: ...
    def __sub__(self, other: float | int | e4m3) -> e4m3: ...
    def __mul__(self, other: float | int | e4m3) -> e4m3: ...
    def __truediv__(self, other: float | int | e4m3) -> e4m3: ...
    def __neg__(self) -> e4m3: ...
    def __abs__(self) -> e4m3: ...

class e5m2:
    @property
    def dtype(self) -> Any: ...
    def __new__(cls, value: float | int = 0, /) -> e5m2: ...
    def __repr__(self) -> str: ...
    def __float__(self) -> float: ...
    def __hash__(self) -> int: ...
    def __eq__(self, other: object) -> bool: ...
    def __ne__(self, other: object) -> bool: ...
    def __lt__(self, other: object) -> bool: ...
    def __le__(self, other: object) -> bool: ...
    def __gt__(self, other: object) -> bool: ...
    def __ge__(self, other: object) -> bool: ...
    def __add__(self, other: float | int | e5m2) -> e5m2: ...
    def __sub__(self, other: float | int | e5m2) -> e5m2: ...
    def __mul__(self, other: float | int | e5m2) -> e5m2: ...
    def __truediv__(self, other: float | int | e5m2) -> e5m2: ...
    def __neg__(self) -> e5m2: ...
    def __abs__(self) -> e5m2: ...

class e2m3:
    @property
    def dtype(self) -> Any: ...
    def __new__(cls, value: float | int = 0, /) -> e2m3: ...
    def __repr__(self) -> str: ...
    def __float__(self) -> float: ...
    def __hash__(self) -> int: ...
    def __eq__(self, other: object) -> bool: ...
    def __ne__(self, other: object) -> bool: ...
    def __lt__(self, other: object) -> bool: ...
    def __le__(self, other: object) -> bool: ...
    def __gt__(self, other: object) -> bool: ...
    def __ge__(self, other: object) -> bool: ...
    def __add__(self, other: float | int | e2m3) -> e2m3: ...
    def __sub__(self, other: float | int | e2m3) -> e2m3: ...
    def __mul__(self, other: float | int | e2m3) -> e2m3: ...
    def __truediv__(self, other: float | int | e2m3) -> e2m3: ...
    def __neg__(self) -> e2m3: ...
    def __abs__(self) -> e2m3: ...

class e3m2:
    @property
    def dtype(self) -> Any: ...
    def __new__(cls, value: float | int = 0, /) -> e3m2: ...
    def __repr__(self) -> str: ...
    def __float__(self) -> float: ...
    def __hash__(self) -> int: ...
    def __eq__(self, other: object) -> bool: ...
    def __ne__(self, other: object) -> bool: ...
    def __lt__(self, other: object) -> bool: ...
    def __le__(self, other: object) -> bool: ...
    def __gt__(self, other: object) -> bool: ...
    def __ge__(self, other: object) -> bool: ...
    def __add__(self, other: float | int | e3m2) -> e3m2: ...
    def __sub__(self, other: float | int | e3m2) -> e3m2: ...
    def __mul__(self, other: float | int | e3m2) -> e3m2: ...
    def __truediv__(self, other: float | int | e3m2) -> e3m2: ...
    def __neg__(self) -> e3m2: ...
    def __abs__(self) -> e3m2: ...

type _MiniFloatType = type[bf16] | type[f16] | type[e4m3] | type[e5m2] | type[e2m3] | type[e3m2]

# Names of the dtypes whose values stand alone, beside `_BlockScaledTypeName`.
type _PlainTypeName = _IntegralTypeName | _FloatTypeName | _ComplexTypeName
# What `dtype=` takes for plain operands.
type _PlainDTypeLike = _PlainTypeName | _MiniFloatType
# What `dtype=` takes for block-scaled operands.
type _BlockScaledDTypeLike = _BlockScaledTypeName
# Plain operands and outputs: anything that exports a buffer.
type _PlainTensorLike = NDArray[Any] | Buffer
# Block-scaled operands, whose codes and scales no one buffer holds.
type _BlockScaledTensorLike = BlockScaledTensor

class MemoryKind(IntEnum):
    PINNED = ...
    DEVICE = ...
    UNIFIED = ...

class Tensor:
    def __new__(cls, array_like: _PlainTensorLike, /, *, dtype: str | _MiniFloatType | None = None) -> Tensor: ...
    @property
    def shape(self) -> tuple[int, ...]: ...
    @property
    def dtype(self) -> _PlainTypeName: ...
    @property
    def ndim(self) -> int: ...
    @property
    def size(self) -> int: ...
    @property
    def nbytes(self) -> int: ...
    @property
    def strides(self) -> tuple[int, ...]: ...
    @property
    def itemsize(self) -> int: ...
    def __len__(self) -> int: ...
    def __iter__(self) -> Any: ...
    @overload
    def __getitem__(self, key: slice, /) -> Tensor: ...
    @overload
    def __getitem__(self, key: int | tuple[int | slice, ...], /) -> float | Tensor: ...
    def __buffer__(self, flags: int, /) -> memoryview: ...
    def __repr__(self) -> str: ...
    def __float__(self) -> float: ...
    def __int__(self) -> int: ...
    def __str__(self) -> str: ...
    def __eq__(self, other: Any) -> bool: ...
    def __ne__(self, other: Any) -> bool: ...
    def __add__(self, other: Tensor | float | int) -> Tensor: ...
    def __sub__(self, other: Tensor | float | int) -> Tensor: ...
    def __mul__(self, other: Tensor | float | int) -> Tensor: ...
    def __matmul__(self, other: DotsPackedMatrix) -> Tensor: ...
    def __neg__(self) -> Tensor: ...
    def __pos__(self) -> Tensor: ...
    @property
    def __array_interface__(self) -> dict[str, Any]: ...
    def __dlpack__(
        self,
        *,
        stream: Any | None = None,
        max_version: tuple[int, int] | None = None,
        dl_device: tuple[int, int] | None = None,
        copy: bool | None = None,
    ) -> Any: ...
    def __dlpack_device__(self) -> tuple[int, int]: ...
    def __array__(self, dtype: str | None = None, *, copy: bool | None = None) -> Any: ...
    @property
    def T(self) -> Tensor: ...
    def copy(
        self,
        *,
        out: Tensor | None = None,
        capabilities: Capability | int | None = None,
        memory: MemoryKind | None = MemoryKind.PINNED,
        stream: Stream | None = None,
    ) -> Tensor: ...
    def reshape(self, *shape: int) -> Tensor: ...
    def flatten(self, *, out: Tensor | None = None) -> Tensor: ...
    def squeeze(self, /, *axes: int) -> Tensor: ...
    @overload
    def cast(
        self,
        dtype: _BlockScaledDTypeLike,
        /,
        *,
        capabilities: Capability | int | None = None,
        stream: Stream | None = None,
    ) -> BlockScaledTensor: ...
    @overload
    def cast(
        self,
        dtype: _PlainDTypeLike,
        /,
        *,
        out: Tensor | None = None,
        capabilities: Capability | int | None = None,
        stream: Stream | None = None,
    ) -> Tensor: ...
    @property
    def is_contiguous(self) -> bool: ...
    @property
    def data_ptr(self) -> int: ...
    @property
    def capacity(self) -> int: ...
    def resize(self, *shape: int) -> Tensor: ...
    def reserve(self, capacity: int, /) -> None: ...
    def clear(self) -> None: ...
    def moments(
        self,
        axis: int | tuple[int, ...] | None = None,
        *,
        keepdims: bool = False,
        out: tuple[Tensor, Tensor] | None = None,
        dtype: _FloatTypeName | _IntegralTypeName | _MiniFloatType | None = None,
        **dispatch: Unpack[_Dispatch],
    ) -> tuple[float | int, float | int] | tuple[Tensor, Tensor]: ...
    def minmax(
        self,
        axis: int | tuple[int, ...] | None = None,
        *,
        keepdims: bool = False,
        out: tuple[Tensor, Tensor, Tensor, Tensor] | None = None,
        dtype: _FloatTypeName | _IntegralTypeName | _MiniFloatType | None = None,
        **dispatch: Unpack[_Dispatch],
    ) -> tuple[float, int, float, int] | tuple[Tensor, Tensor, Tensor, Tensor] | None: ...
    def sum(
        self,
        axis: int | tuple[int, ...] | None = None,
        *,
        keepdims: bool = False,
        out: Tensor | None = None,
        dtype: _FloatTypeName | _IntegralTypeName | _MiniFloatType | None = None,
        **dispatch: Unpack[_Dispatch],
    ) -> float | int | Tensor: ...
    def norm(
        self,
        axis: int | tuple[int, ...] | None = None,
        *,
        keepdims: bool = False,
        out: Tensor | None = None,
        dtype: _FloatTypeName | _IntegralTypeName | _MiniFloatType | None = None,
        **dispatch: Unpack[_Dispatch],
    ) -> float | Tensor: ...
    def min(
        self,
        axis: int | tuple[int, ...] | None = None,
        *,
        keepdims: bool = False,
        out: Tensor | None = None,
        dtype: _FloatTypeName | _IntegralTypeName | _MiniFloatType | None = None,
        **dispatch: Unpack[_Dispatch],
    ) -> float | int | Tensor | None: ...
    def max(
        self,
        axis: int | tuple[int, ...] | None = None,
        *,
        keepdims: bool = False,
        out: Tensor | None = None,
        dtype: _FloatTypeName | _IntegralTypeName | _MiniFloatType | None = None,
        **dispatch: Unpack[_Dispatch],
    ) -> float | int | Tensor | None: ...
    def argmin(
        self,
        axis: int | None = None,
        *,
        keepdims: bool = False,
        out: Tensor | None = None,
        dtype: _FloatTypeName | _IntegralTypeName | _MiniFloatType | None = None,
        **dispatch: Unpack[_Dispatch],
    ) -> int | Tensor | None: ...
    def argmax(
        self,
        axis: int | None = None,
        *,
        keepdims: bool = False,
        out: Tensor | None = None,
        dtype: _FloatTypeName | _IntegralTypeName | _MiniFloatType | None = None,
        **dispatch: Unpack[_Dispatch],
    ) -> int | Tensor | None: ...

class BlockScaledTensor:
    @property
    def elements(self) -> Tensor: ...
    @property
    def block_scales(self) -> Tensor: ...
    @property
    def tensor_scale(self) -> float | None: ...
    @property
    def block_size(self) -> int: ...
    @property
    def dtype(self) -> _BlockScaledTypeName: ...
    @property
    def shape(self) -> tuple[int, ...]: ...
    @property
    def capacity(self) -> int: ...
    @overload
    def cast(self, dtype: _BlockScaledDTypeLike, /) -> BlockScaledTensor: ...
    @overload
    def cast(self, dtype: _PlainDTypeLike, /) -> Tensor: ...
    def copy(
        self,
        *,
        capabilities: Capability | int | None = None,
        memory: MemoryKind | None = MemoryKind.PINNED,
        stream: Stream | None = None,
    ) -> BlockScaledTensor: ...
    def resize(self, *shape: int) -> BlockScaledTensor: ...
    def __getitem__(self, key: int | slice | tuple[int | slice, ...]) -> BlockScaledTensor: ...
    def __repr__(self) -> str: ...

class Generator:
    def __init__(self, seed: int | None = None, *, array_factory: Callable[..., _PlainTensorLike] | None = None) -> None: ...
    @property
    def state(self) -> int: ...
    @state.setter
    def state(self, value: int) -> None: ...
    def random(
        self,
        size: int | tuple[int, ...] | None = None,
        dtype: str | type | _DType = "float64",
        out: _PlainTensorLike | None = None,
    ) -> float | Tensor | _PlainTensorLike | None: ...
    def standard_normal(
        self,
        size: int | tuple[int, ...] | None = None,
        dtype: str | type | _DType = "float64",
        out: _PlainTensorLike | None = None,
    ) -> float | Tensor | _PlainTensorLike | None: ...
    def uniform(
        self,
        low: float | _PlainTensorLike = 0.0,
        high: float | _PlainTensorLike = 1.0,
        size: int | tuple[int, ...] | None = None,
        *,
        dtype: str | type | _DType = "float64",
        out: _PlainTensorLike | None = None,
    ) -> float | Tensor | _PlainTensorLike | None: ...
    def normal(
        self,
        loc: float | _PlainTensorLike = 0.0,
        scale: float | _PlainTensorLike = 1.0,
        size: int | tuple[int, ...] | None = None,
        *,
        dtype: str | type | _DType = "float64",
        out: _PlainTensorLike | None = None,
    ) -> float | Tensor | _PlainTensorLike | None: ...
    def laplace(
        self,
        loc: float | _PlainTensorLike = 0.0,
        scale: float | _PlainTensorLike = 1.0,
        size: int | tuple[int, ...] | None = None,
        *,
        dtype: str | type | _DType = "float64",
        out: _PlainTensorLike | None = None,
    ) -> float | Tensor | _PlainTensorLike | None: ...
    def beta(
        self,
        a: float | _PlainTensorLike,
        b: float | _PlainTensorLike,
        size: int | tuple[int, ...] | None = None,
        *,
        dtype: str | type | _DType = "float64",
        out: _PlainTensorLike | None = None,
    ) -> float | Tensor | _PlainTensorLike | None: ...
    def poisson(
        self,
        lam: float | _PlainTensorLike = 1.0,
        size: int | tuple[int, ...] | None = None,
        *,
        out: _PlainTensorLike | None = None,
    ) -> int | Tensor | _PlainTensorLike | None: ...
    def integers(
        self,
        low: int | _PlainTensorLike,
        high: int | _PlainTensorLike | None = None,
        size: int | tuple[int, ...] | None = None,
        dtype: str | type | _DType = "int64",
        endpoint: bool = False,
        *,
        out: _PlainTensorLike | None = None,
    ) -> int | Tensor | _PlainTensorLike | None: ...
    def choice(
        self,
        a: int | Sequence[object] | _PlainTensorLike,
        size: int | tuple[int, ...] | None = None,
        replace: bool = True,
        p: Sequence[float] | _PlainTensorLike | None = None,
        axis: int = 0,
        shuffle: bool = True,
    ) -> object: ...
    def shuffle(self, x: list[object] | _PlainTensorLike, axis: int = 0) -> None: ...

class DotsPackedMatrix:
    def __new__(
        cls,
        b: _PlainTensorLike,
        /,
        dtype: _PlainDTypeLike | None = None,
        *,
        out: Tensor | None = None,
        **dispatch: Unpack[_Dispatch],
    ) -> DotsPackedMatrix: ...
    @classmethod
    def transposed(
        cls,
        b: _PlainTensorLike,
        /,
        dtype: _PlainDTypeLike | None = None,
        *,
        out: Tensor | None = None,
        **dispatch: Unpack[_Dispatch],
    ) -> DotsPackedMatrix: ...
    def assign(self, b: _PlainTensorLike, /, **dispatch: Unpack[_Dispatch]) -> None: ...
    def assign_transposed(self, b: _PlainTensorLike, /, **dispatch: Unpack[_Dispatch]) -> None: ...
    @property
    def dtype(self) -> _PlainTypeName: ...
    @property
    def nbytes(self) -> int: ...
    @property
    def shape(self) -> DotsPackedShape: ...
    @classmethod
    def pack_size(
        cls,
        columns: int,
        depth: int,
        /,
        dtype: _PlainDTypeLike,
        *,
        capabilities: Capability | int | None = None,
    ) -> int: ...
    def __repr__(self) -> str: ...

class DotsPackedShape(tuple[int, int]):
    @property
    def columns(self) -> int: ...
    @property
    def depth(self) -> int: ...

class MaxSimPackedShape(tuple[int, int]):
    @property
    def vectors(self) -> int: ...
    @property
    def depth(self) -> int: ...

class AttentionPackedShape(tuple[int, int, int]):
    @property
    def heads(self) -> int: ...
    @property
    def depth(self) -> int: ...
    @property
    def segments(self) -> int: ...

class GeospatialPackedShape(tuple[int]):
    @property
    def points(self) -> int: ...

class WorkspaceShape(tuple[int, int, int]):
    @property
    def fastest_bytes(self) -> int: ...
    @property
    def smallest_bytes(self) -> int: ...
    @property
    def bytes_per_slot(self) -> int: ...

class Workspace(tuple[WorkspaceShape, WorkspaceShape]):
    @property
    def host(self) -> WorkspaceShape: ...
    @property
    def device(self) -> WorkspaceShape: ...

class MaxSimPackedMatrix:
    def __new__(
        cls,
        b: _PlainTensorLike,
        /,
        dtype: _FloatTypeName | _MiniFloatType | None = None,
        **dispatch: Unpack[_Dispatch],
    ) -> MaxSimPackedMatrix: ...
    def assign(self, b: _PlainTensorLike, /, **dispatch: Unpack[_Dispatch]) -> None: ...
    @property
    def dtype(self) -> _PlainTypeName: ...
    @property
    def nbytes(self) -> int: ...
    @property
    def shape(self) -> MaxSimPackedShape: ...
    @classmethod
    def pack_size(
        cls,
        vectors: int,
        depth: int,
        /,
        dtype: _FloatTypeName | _MiniFloatType,
        *,
        capabilities: Capability | int | None = None,
    ) -> int: ...
    def __repr__(self) -> str: ...

class AttentionPackedMatrix:
    def __new__(
        cls,
        k: _PlainTensorLike,
        v: _PlainTensorLike,
        /,
        key_offsets: _PlainTensorLike,
        *,
        key_lengths: _PlainTensorLike | None = None,
        depth: int | None = None,
        out: Tensor | None = None,
        **dispatch: Unpack[_Dispatch],
    ) -> AttentionPackedMatrix: ...
    def assign(
        self,
        k: _PlainTensorLike,
        v: _PlainTensorLike,
        /,
        key_offsets: _PlainTensorLike,
        *,
        key_lengths: _PlainTensorLike | None = None,
        depth: int | None = None,
        **dispatch: Unpack[_Dispatch],
    ) -> None: ...
    @property
    def tokens(self) -> int: ...
    @property
    def shape(self) -> AttentionPackedShape: ...
    @property
    def dtype(self) -> _PlainTypeName: ...
    @property
    def nbytes(self) -> int: ...
    @classmethod
    def pack_size(
        cls,
        key_value_head_count: int,
        depth: int,
        tokens: int,
        segments: int,
        /,
        dtype: _IntegralTypeName | _FloatTypeName | _MiniFloatType,
        *,
        capabilities: Capability | int | None = None,
    ) -> int: ...
    def __repr__(self) -> str: ...

# endregion Forward Declarations and Shared Types

# region Capabilities

class Capability(IntFlag):
    SERIAL = ...
    NEON = ...
    NEONHALF = ...
    NEONBFDOT = ...
    NEONFHM = ...
    NEONSDOT = ...
    NEONFP8 = ...
    SVE = ...
    SVEHALF = ...
    SVESDOT = ...
    SVEBFDOT = ...
    SVE2 = ...
    SME = ...
    SMEF64 = ...
    SMEBI32 = ...
    HASWELL = ...
    ALDER = ...
    SIERRA = ...
    SKYLAKE = ...
    ICELAKE = ...
    GENOA = ...
    TURIN = ...
    SAPPHIRE = ...
    DIAMOND = ...
    SAPPHIREAMX = ...
    GRANITEAMX = ...
    DIAMONDAMX = ...
    RVV = ...
    RVVBF16 = ...
    RVVHALF = ...
    RVVBB = ...
    V128 = ...
    V128RELAXED = ...
    POWERVSX = ...
    LOONGSONASX = ...
    POWERMMA = ...

class MissingKernelError(LookupError): ...

class _Dispatch(TypedDict, total=False):
    capabilities: Capability | int | None
    stream: Stream | None

class Stream:
    @classmethod
    def cpu(cls, threads: int = 0, /) -> Stream: ...
    @classmethod
    def cuda(cls, ordinal: int, /) -> Stream: ...
    @classmethod
    def rocm(cls, ordinal: int, /) -> Stream: ...
    @classmethod
    def metal(cls, ordinal: int, /) -> Stream: ...
    @classmethod
    def adopt_cuda(cls, ordinal: int, handle: int, /) -> Stream: ...
    @classmethod
    def adopt_rocm(cls, ordinal: int, handle: int, /) -> Stream: ...
    @classmethod
    def adopt_metal(cls, ordinal: int, handle: int, /) -> Stream: ...

# Capabilities of the CPU and each GPU.
capabilities_detected_cpu: Capability

capabilities_compiled_cpu: Capability

capabilities_enabled_cpu: Capability

def configure_thread_cpu(capabilities: Capability, /) -> None: ...
def count_devices_cuda() -> int: ...
def capabilities_detected_cuda(ordinal: int, /) -> Capability: ...
def capabilities_compiled_cuda(ordinal: int, /) -> Capability: ...
def capabilities_enabled_cuda(ordinal: int, /) -> Capability: ...
def count_devices_rocm() -> int: ...
def capabilities_detected_rocm(ordinal: int, /) -> Capability: ...
def capabilities_compiled_rocm(ordinal: int, /) -> Capability: ...
def capabilities_enabled_rocm(ordinal: int, /) -> Capability: ...
def count_devices_metal() -> int: ...
def capabilities_detected_metal(ordinal: int, /) -> Capability: ...
def capabilities_compiled_metal(ordinal: int, /) -> Capability: ...
def capabilities_enabled_metal(ordinal: int, /) -> Capability: ...
def stream_synchronize(capabilities: Capability | int, stream: Stream | None = None) -> None: ...

# Kernel pointer accessors, to the CPU's enabled capabilities.
# Each takes a trailing `nk_stream_t stream`, null on the CPU, and returns an `nk_status_t`.
def pointer_to_euclidean(dtype: _IntegralTypeName | _FloatTypeName | _MiniFloatType, /) -> int: ...
def pointer_to_sqeuclidean(dtype: _IntegralTypeName | _FloatTypeName | _MiniFloatType, /) -> int: ...
def pointer_to_angular(dtype: _IntegralTypeName | _FloatTypeName | _MiniFloatType, /) -> int: ...
def pointer_to_dot(dtype: _FloatTypeName | _ComplexTypeName | _MiniFloatType, /) -> int: ...
def pointer_to_vdot(dtype: _FloatTypeName | _ComplexTypeName | _MiniFloatType, /) -> int: ...
def pointer_to_jensenshannon(dtype: _FloatTypeName | _MiniFloatType, /) -> int: ...
def pointer_to_kullbackleibler(dtype: _FloatTypeName | _MiniFloatType, /) -> int: ...

# endregion Capabilities

# region Pairwise Distances

@overload
def cdist(
    a: _PlainTensorLike,
    b: _PlainTensorLike,
    /,
    metric: _MetricName = "euclidean",
    *,
    dtype: _PlainDTypeLike | None = None,
    out: None = None,
    out_dtype: _FloatTypeName | _ComplexTypeName | _MiniFloatType | None = None,
    **dispatch: Unpack[_Dispatch],
) -> float | complex | Tensor: ...
@overload
def cdist(
    a: _PlainTensorLike,
    b: _PlainTensorLike,
    /,
    metric: _MetricName = "euclidean",
    *,
    dtype: _PlainDTypeLike | None = None,
    out: _PlainTensorLike,
    out_dtype: _FloatTypeName | _ComplexTypeName | _MiniFloatType | None = None,
    **dispatch: Unpack[_Dispatch],
) -> None: ...

# endregion Pairwise Distances

# region Vector Dot Products
# Vector-vector dot products for real and complex numbers.

@overload
def dot(
    a: _BlockScaledTensorLike,
    b: _BlockScaledTensorLike,
    /,
    dtype: _BlockScaledDTypeLike | None = None,
    *,
    out: None = None,
    out_dtype: _FloatTypeName | _MiniFloatType | None = None,
    **dispatch: Unpack[_Dispatch],
) -> float | Tensor: ...
@overload
def dot(
    a: _BlockScaledTensorLike,
    b: _BlockScaledTensorLike,
    /,
    dtype: _BlockScaledDTypeLike | None = None,
    *,
    out: _PlainTensorLike,
    out_dtype: _FloatTypeName | _MiniFloatType | None = None,
    **dispatch: Unpack[_Dispatch],
) -> None: ...
@overload
def dot(
    a: _PlainTensorLike,
    b: _PlainTensorLike,
    /,
    dtype: _PlainDTypeLike | None = None,
    *,
    out: None = None,
    out_dtype: _FloatTypeName | _ComplexTypeName | _MiniFloatType | None = None,
    **dispatch: Unpack[_Dispatch],
) -> float | complex | Tensor: ...
@overload
def dot(
    a: _PlainTensorLike,
    b: _PlainTensorLike,
    /,
    dtype: _PlainDTypeLike | None = None,
    *,
    out: _PlainTensorLike,
    out_dtype: _FloatTypeName | _ComplexTypeName | _MiniFloatType | None = None,
    **dispatch: Unpack[_Dispatch],
) -> None: ...
@overload
def vdot(
    a: _PlainTensorLike,
    b: _PlainTensorLike,
    /,
    dtype: _ComplexTypeName | _MiniFloatType | None = None,
    *,
    out: None = None,
    out_dtype: _ComplexTypeName | _MiniFloatType | None = None,
    **dispatch: Unpack[_Dispatch],
) -> complex | Tensor: ...
@overload
def vdot(
    a: _PlainTensorLike,
    b: _PlainTensorLike,
    /,
    dtype: _ComplexTypeName | _MiniFloatType | None = None,
    *,
    out: _PlainTensorLike,
    out_dtype: _ComplexTypeName | _MiniFloatType | None = None,
    **dispatch: Unpack[_Dispatch],
) -> None: ...

# endregion Vector Dot Products

# region Spatial Distance Metrics
# Vector-vector spatial distance metrics for real and integer numbers.

@overload
def sqeuclidean(
    a: _BlockScaledTensorLike,
    b: _BlockScaledTensorLike,
    /,
    dtype: _BlockScaledDTypeLike | None = None,
    *,
    out: None = None,
    out_dtype: _FloatTypeName | _MiniFloatType | None = None,
    **dispatch: Unpack[_Dispatch],
) -> float | Tensor: ...
@overload
def sqeuclidean(
    a: _BlockScaledTensorLike,
    b: _BlockScaledTensorLike,
    /,
    dtype: _BlockScaledDTypeLike | None = None,
    *,
    out: _PlainTensorLike,
    out_dtype: _FloatTypeName | _MiniFloatType | None = None,
    **dispatch: Unpack[_Dispatch],
) -> None: ...
@overload
def sqeuclidean(
    a: _PlainTensorLike,
    b: _PlainTensorLike,
    /,
    dtype: _PlainDTypeLike | None = None,
    *,
    out: None = None,
    out_dtype: _FloatTypeName | _MiniFloatType | None = None,
    **dispatch: Unpack[_Dispatch],
) -> float | Tensor: ...
@overload
def sqeuclidean(
    a: _PlainTensorLike,
    b: _PlainTensorLike,
    /,
    dtype: _PlainDTypeLike | None = None,
    *,
    out: _PlainTensorLike,
    out_dtype: _FloatTypeName | _MiniFloatType | None = None,
    **dispatch: Unpack[_Dispatch],
) -> None: ...
@overload
def angular(
    a: _BlockScaledTensorLike,
    b: _BlockScaledTensorLike,
    /,
    dtype: _BlockScaledDTypeLike | None = None,
    *,
    out: None = None,
    out_dtype: _FloatTypeName | _MiniFloatType | None = None,
    **dispatch: Unpack[_Dispatch],
) -> float | Tensor: ...
@overload
def angular(
    a: _BlockScaledTensorLike,
    b: _BlockScaledTensorLike,
    /,
    dtype: _BlockScaledDTypeLike | None = None,
    *,
    out: _PlainTensorLike,
    out_dtype: _FloatTypeName | _MiniFloatType | None = None,
    **dispatch: Unpack[_Dispatch],
) -> None: ...
@overload
def angular(
    a: _PlainTensorLike,
    b: _PlainTensorLike,
    /,
    dtype: _PlainDTypeLike | None = None,
    *,
    out: None = None,
    out_dtype: _FloatTypeName | _MiniFloatType | None = None,
    **dispatch: Unpack[_Dispatch],
) -> float | Tensor: ...
@overload
def angular(
    a: _PlainTensorLike,
    b: _PlainTensorLike,
    /,
    dtype: _PlainDTypeLike | None = None,
    *,
    out: _PlainTensorLike,
    out_dtype: _FloatTypeName | _MiniFloatType | None = None,
    **dispatch: Unpack[_Dispatch],
) -> None: ...
@overload
def euclidean(
    a: _BlockScaledTensorLike,
    b: _BlockScaledTensorLike,
    /,
    dtype: _BlockScaledDTypeLike | None = None,
    *,
    out: None = None,
    out_dtype: _FloatTypeName | _MiniFloatType | None = None,
    **dispatch: Unpack[_Dispatch],
) -> float | Tensor: ...
@overload
def euclidean(
    a: _BlockScaledTensorLike,
    b: _BlockScaledTensorLike,
    /,
    dtype: _BlockScaledDTypeLike | None = None,
    *,
    out: _PlainTensorLike,
    out_dtype: _FloatTypeName | _MiniFloatType | None = None,
    **dispatch: Unpack[_Dispatch],
) -> None: ...
@overload
def euclidean(
    a: _PlainTensorLike,
    b: _PlainTensorLike,
    /,
    dtype: _PlainDTypeLike | None = None,
    *,
    out: None = None,
    out_dtype: _FloatTypeName | _MiniFloatType | None = None,
    **dispatch: Unpack[_Dispatch],
) -> float | Tensor: ...
@overload
def euclidean(
    a: _PlainTensorLike,
    b: _PlainTensorLike,
    /,
    dtype: _PlainDTypeLike | None = None,
    *,
    out: _PlainTensorLike,
    out_dtype: _FloatTypeName | _MiniFloatType | None = None,
    **dispatch: Unpack[_Dispatch],
) -> None: ...

# endregion Spatial Distance Metrics

# region Binary Similarity
# Vector-vector similarity functions for binary vectors.

@overload
def hamming(
    a: _PlainTensorLike,
    b: _PlainTensorLike,
    /,
    dtype: _IntegralTypeName | _MiniFloatType | None = None,
    *,
    out: None = None,
    out_dtype: _FloatTypeName | _MiniFloatType | None = None,
    **dispatch: Unpack[_Dispatch],
) -> float | Tensor: ...
@overload
def hamming(
    a: _PlainTensorLike,
    b: _PlainTensorLike,
    /,
    dtype: _IntegralTypeName | _MiniFloatType | None = None,
    *,
    out: _PlainTensorLike,
    out_dtype: _FloatTypeName | _MiniFloatType | None = None,
    **dispatch: Unpack[_Dispatch],
) -> None: ...
@overload
def jaccard(
    a: _PlainTensorLike,
    b: _PlainTensorLike,
    /,
    dtype: _IntegralTypeName | _MiniFloatType | None = None,
    *,
    out: None = None,
    out_dtype: _FloatTypeName | _MiniFloatType | None = None,
    **dispatch: Unpack[_Dispatch],
) -> float | Tensor: ...
@overload
def jaccard(
    a: _PlainTensorLike,
    b: _PlainTensorLike,
    /,
    dtype: _IntegralTypeName | _MiniFloatType | None = None,
    *,
    out: _PlainTensorLike,
    out_dtype: _FloatTypeName | _MiniFloatType | None = None,
    **dispatch: Unpack[_Dispatch],
) -> None: ...

# endregion Binary Similarity

# region Probability Distances
# Vector-vector similarity between probability distributions.

@overload
def jensenshannon(
    a: _PlainTensorLike,
    b: _PlainTensorLike,
    /,
    dtype: _FloatTypeName | _MiniFloatType | None = None,
    *,
    out: None = None,
    out_dtype: _FloatTypeName | _MiniFloatType | None = None,
    **dispatch: Unpack[_Dispatch],
) -> float | Tensor: ...
@overload
def jensenshannon(
    a: _PlainTensorLike,
    b: _PlainTensorLike,
    /,
    dtype: _FloatTypeName | _MiniFloatType | None = None,
    *,
    out: _PlainTensorLike,
    out_dtype: _FloatTypeName | _MiniFloatType | None = None,
    **dispatch: Unpack[_Dispatch],
) -> None: ...
@overload
def kullbackleibler(
    a: _PlainTensorLike,
    b: _PlainTensorLike,
    /,
    dtype: _FloatTypeName | _MiniFloatType | None = None,
    *,
    out: None = None,
    out_dtype: _FloatTypeName | _MiniFloatType | None = None,
    **dispatch: Unpack[_Dispatch],
) -> float | Tensor: ...
@overload
def kullbackleibler(
    a: _PlainTensorLike,
    b: _PlainTensorLike,
    /,
    dtype: _FloatTypeName | _MiniFloatType | None = None,
    *,
    out: _PlainTensorLike,
    out_dtype: _FloatTypeName | _MiniFloatType | None = None,
    **dispatch: Unpack[_Dispatch],
) -> None: ...

# endregion Probability Distances

# region Curved Space Metrics
# Vector-vector similarity between vectors in curved spaces.

def bilinear(
    a: _PlainTensorLike,
    b: _PlainTensorLike,
    metric_tensor: _PlainTensorLike,
    /,
    dtype: _FloatTypeName | _ComplexTypeName | _MiniFloatType | None = None,
    **dispatch: Unpack[_Dispatch],
) -> float | complex: ...
def mahalanobis(
    a: _PlainTensorLike,
    b: _PlainTensorLike,
    inverse_covariance: _PlainTensorLike,
    /,
    dtype: _FloatTypeName | _MiniFloatType | None = None,
    **dispatch: Unpack[_Dispatch],
) -> float: ...

# endregion Curved Space Metrics

# region Geospatial

# Squared distances between every row and every column point in 3D, exact on int32 whenever every
# axis difference fits 32 bits, as Earth-fixed centimetres below 4,359 km of altitude do.
def sqeuclideans3d(a: _PlainTensorLike, b: _PlainTensorLike, /, **dispatch: Unpack[_Dispatch]) -> Tensor: ...

class HaversinesPackedMatrix:
    def __new__(
        cls, latitudes: _PlainTensorLike, longitudes: _PlainTensorLike, /, **dispatch: Unpack[_Dispatch]
    ) -> HaversinesPackedMatrix: ...
    def assign(
        self, latitudes: _PlainTensorLike, longitudes: _PlainTensorLike, /, **dispatch: Unpack[_Dispatch]
    ) -> None: ...
    @property
    def shape(self) -> GeospatialPackedShape: ...
    @property
    def nbytes(self) -> int: ...
    @classmethod
    def pack_size(cls, points: int, /, *, capabilities: Capability | int | None = None) -> int: ...
    def copy(self, capabilities: Capability | int, *, stream: Stream | None = None) -> HaversinesPackedMatrix: ...
    def __len__(self) -> int: ...
    def __repr__(self) -> str: ...

class VincentysPackedMatrix:
    def __new__(
        cls, latitudes: _PlainTensorLike, longitudes: _PlainTensorLike, /, **dispatch: Unpack[_Dispatch]
    ) -> VincentysPackedMatrix: ...
    def assign(
        self, latitudes: _PlainTensorLike, longitudes: _PlainTensorLike, /, **dispatch: Unpack[_Dispatch]
    ) -> None: ...
    @property
    def shape(self) -> GeospatialPackedShape: ...
    @property
    def nbytes(self) -> int: ...
    @classmethod
    def pack_size(cls, points: int, /, *, capabilities: Capability | int | None = None) -> int: ...
    def copy(self, capabilities: Capability | int, *, stream: Stream | None = None) -> VincentysPackedMatrix: ...
    def __len__(self) -> int: ...
    def __repr__(self) -> str: ...

# The many-to-many geodesics return [rows,columns] float64 distances in metres.
def haversines_packed(
    a: HaversinesPackedMatrix,
    b: HaversinesPackedMatrix,
    /,
    *,
    out: _PlainTensorLike | None = None,
    **dispatch: Unpack[_Dispatch],
) -> Tensor: ...
def vincentys_packed(
    a: VincentysPackedMatrix,
    b: VincentysPackedMatrix,
    /,
    *,
    out: _PlainTensorLike | None = None,
    **dispatch: Unpack[_Dispatch],
) -> Tensor: ...

# endregion Geospatial

# region Sparse Similarity
# Vector-vector similarity between sparse vectors.

def sparse_intersect(a: _PlainTensorLike, b: _PlainTensorLike, /, **dispatch: Unpack[_Dispatch]) -> int: ...
def sparse_dot(
    a_indices: _PlainTensorLike,
    a_weights: _PlainTensorLike,
    b_indices: _PlainTensorLike,
    b_weights: _PlainTensorLike,
    /,
    **dispatch: Unpack[_Dispatch],
) -> float: ...

# endregion Sparse Similarity

# region Tensor Constructors

def from_pointer(
    address: int,
    shape: int | tuple[int, ...],
    dtype: _PlainDTypeLike,
    /,
    *,
    strides: tuple[int, ...] | None = None,
    owner: Any = None,
) -> Tensor: ...
def from_dlpack(obj: Any, /) -> Tensor: ...
def empty(
    shape: int | tuple[int, ...],
    /,
    *,
    dtype: _PlainDTypeLike = "float32",
    capabilities: Capability | int | None = None,
    memory: MemoryKind | None = MemoryKind.PINNED,
    stream: Stream | None = None,
) -> Tensor: ...
def zeros(
    shape: int | tuple[int, ...],
    /,
    *,
    dtype: _PlainDTypeLike = "float32",
    capabilities: Capability | int | None = None,
    memory: MemoryKind | None = MemoryKind.PINNED,
    stream: Stream | None = None,
) -> Tensor: ...
def ones(
    shape: int | tuple[int, ...],
    /,
    *,
    dtype: _PlainDTypeLike = "float32",
    capabilities: Capability | int | None = None,
    memory: MemoryKind | None = MemoryKind.PINNED,
    stream: Stream | None = None,
) -> Tensor: ...
def full(
    shape: int | tuple[int, ...],
    fill_value: int | float,
    /,
    *,
    dtype: _PlainDTypeLike = "float32",
    capabilities: Capability | int | None = None,
    memory: MemoryKind | None = MemoryKind.PINNED,
    stream: Stream | None = None,
) -> Tensor: ...
def iota(
    shape: int | tuple[int, ...],
    /,
    seed: int = 0,
    *,
    dtype: _PlainDTypeLike = "float32",
) -> Tensor: ...
def diagonal(
    n: int,
    /,
    seed: int = 1,
    *,
    dtype: _PlainDTypeLike = "float32",
) -> Tensor: ...
def hash(
    shape: int | tuple[int, ...],
    /,
    seed: int = 0,
    *,
    dtype: _PlainDTypeLike = "float32",
) -> Tensor: ...
def cast(
    a: _PlainTensorLike,
    dtype: _PlainDTypeLike,
    /,
    *,
    out: _PlainTensorLike | None = None,
    **dispatch: Unpack[_Dispatch],
) -> Tensor: ...

# endregion Tensor Constructors

# region Reductions

def moments(
    a: _PlainTensorLike,
    /,
    axis: int | tuple[int, ...] | None = None,
    *,
    keepdims: bool = False,
    out: tuple[Tensor, Tensor] | None = None,
    dtype: _FloatTypeName | _IntegralTypeName | _MiniFloatType | None = None,
    **dispatch: Unpack[_Dispatch],
) -> tuple[float | int, float | int] | tuple[Tensor, Tensor]: ...
def minmax(
    a: _PlainTensorLike,
    /,
    axis: int | tuple[int, ...] | None = None,
    *,
    keepdims: bool = False,
    out: tuple[Tensor, Tensor, Tensor, Tensor] | None = None,
    dtype: _FloatTypeName | _IntegralTypeName | _MiniFloatType | None = None,
    **dispatch: Unpack[_Dispatch],
) -> tuple[float, int, float, int] | tuple[Tensor, Tensor, Tensor, Tensor] | None: ...
def sum(
    a: _PlainTensorLike,
    /,
    axis: int | tuple[int, ...] | None = None,
    *,
    keepdims: bool = False,
    out: Tensor | None = None,
    dtype: _FloatTypeName | _IntegralTypeName | _MiniFloatType | None = None,
    **dispatch: Unpack[_Dispatch],
) -> float | int | Tensor: ...
def norm(
    a: _PlainTensorLike,
    /,
    axis: int | tuple[int, ...] | None = None,
    *,
    keepdims: bool = False,
    out: Tensor | None = None,
    dtype: _FloatTypeName | _IntegralTypeName | _MiniFloatType | None = None,
    **dispatch: Unpack[_Dispatch],
) -> float | Tensor: ...
def min(
    a: _PlainTensorLike,
    /,
    axis: int | tuple[int, ...] | None = None,
    *,
    keepdims: bool = False,
    out: Tensor | None = None,
    dtype: _FloatTypeName | _IntegralTypeName | _MiniFloatType | None = None,
    **dispatch: Unpack[_Dispatch],
) -> float | int | Tensor | None: ...
def max(
    a: _PlainTensorLike,
    /,
    axis: int | tuple[int, ...] | None = None,
    *,
    keepdims: bool = False,
    out: Tensor | None = None,
    dtype: _FloatTypeName | _IntegralTypeName | _MiniFloatType | None = None,
    **dispatch: Unpack[_Dispatch],
) -> float | int | Tensor | None: ...
def argmin(
    a: _PlainTensorLike,
    /,
    axis: int | None = None,
    *,
    keepdims: bool = False,
    out: Tensor | None = None,
    dtype: _FloatTypeName | _IntegralTypeName | _MiniFloatType | None = None,
    **dispatch: Unpack[_Dispatch],
) -> int | Tensor | None: ...
def argmax(
    a: _PlainTensorLike,
    /,
    axis: int | None = None,
    *,
    keepdims: bool = False,
    out: Tensor | None = None,
    dtype: _FloatTypeName | _IntegralTypeName | _MiniFloatType | None = None,
    **dispatch: Unpack[_Dispatch],
) -> int | Tensor | None: ...

# endregion Reductions

# region Vector Math

@overload
def fma(
    a: _PlainTensorLike,
    b: _PlainTensorLike,
    c: _PlainTensorLike,
    /,
    dtype: _FloatTypeName | _IntegralTypeName | _MiniFloatType | None = None,
    *,
    alpha: float | Tensor = 1,
    beta: float | Tensor = 1,
    out: None = None,
    **dispatch: Unpack[_Dispatch],
) -> Tensor: ...
@overload
def fma(
    a: _PlainTensorLike,
    b: _PlainTensorLike,
    c: _PlainTensorLike,
    /,
    dtype: _FloatTypeName | _IntegralTypeName | _MiniFloatType | None = None,
    *,
    alpha: float | Tensor = 1,
    beta: float | Tensor = 1,
    out: _PlainTensorLike,
    **dispatch: Unpack[_Dispatch],
) -> None: ...
@overload
def blend(
    a: _PlainTensorLike,
    b: _PlainTensorLike,
    /,
    dtype: _FloatTypeName | _IntegralTypeName | _MiniFloatType | None = None,
    *,
    alpha: float | Tensor = 1,
    beta: float | Tensor = 1,
    out: None = None,
    **dispatch: Unpack[_Dispatch],
) -> Tensor: ...
@overload
def blend(
    a: _PlainTensorLike,
    b: _PlainTensorLike,
    /,
    dtype: _FloatTypeName | _IntegralTypeName | _MiniFloatType | None = None,
    *,
    alpha: float | Tensor = 1,
    beta: float | Tensor = 1,
    out: _PlainTensorLike,
    **dispatch: Unpack[_Dispatch],
) -> None: ...

# endregion Vector Math

# region Trigonometry

@overload
def sin(
    a: _PlainTensorLike,
    /,
    dtype: _FloatTypeName | _MiniFloatType | None = None,
    *,
    out: None = None,
    **dispatch: Unpack[_Dispatch],
) -> Tensor: ...
@overload
def sin(
    a: _PlainTensorLike,
    /,
    dtype: _FloatTypeName | _MiniFloatType | None = None,
    *,
    out: _PlainTensorLike,
    **dispatch: Unpack[_Dispatch],
) -> None: ...
@overload
def cos(
    a: _PlainTensorLike,
    /,
    dtype: _FloatTypeName | _MiniFloatType | None = None,
    *,
    out: None = None,
    **dispatch: Unpack[_Dispatch],
) -> Tensor: ...
@overload
def cos(
    a: _PlainTensorLike,
    /,
    dtype: _FloatTypeName | _MiniFloatType | None = None,
    *,
    out: _PlainTensorLike,
    **dispatch: Unpack[_Dispatch],
) -> None: ...
@overload
def atan(
    a: _PlainTensorLike,
    /,
    dtype: _FloatTypeName | _MiniFloatType | None = None,
    *,
    out: None = None,
    **dispatch: Unpack[_Dispatch],
) -> Tensor: ...
@overload
def atan(
    a: _PlainTensorLike,
    /,
    dtype: _FloatTypeName | _MiniFloatType | None = None,
    *,
    out: _PlainTensorLike,
    **dispatch: Unpack[_Dispatch],
) -> None: ...

# endregion Trigonometry

# region Elementwise Arithmetic

@overload
def scale(
    a: _PlainTensorLike,
    /,
    dtype: _FloatTypeName | _IntegralTypeName | _MiniFloatType | None = None,
    *,
    alpha: float | Tensor = 1,
    beta: float | Tensor = 0,
    out: None = None,
    **dispatch: Unpack[_Dispatch],
) -> Tensor: ...
@overload
def scale(
    a: _PlainTensorLike,
    /,
    dtype: _FloatTypeName | _IntegralTypeName | _MiniFloatType | None = None,
    *,
    alpha: float | Tensor = 1,
    beta: float | Tensor = 0,
    out: _PlainTensorLike,
    **dispatch: Unpack[_Dispatch],
) -> None: ...
@overload
def add(
    a: _PlainTensorLike | float | int,
    b: _PlainTensorLike | float | int,
    /,
    *,
    out: None = None,
    a_dtype: _FloatTypeName | _IntegralTypeName | _MiniFloatType | None = None,
    b_dtype: _FloatTypeName | _IntegralTypeName | _MiniFloatType | None = None,
    out_dtype: _FloatTypeName | _IntegralTypeName | _MiniFloatType | None = None,
    **dispatch: Unpack[_Dispatch],
) -> Tensor: ...
@overload
def add(
    a: _PlainTensorLike | float | int,
    b: _PlainTensorLike | float | int,
    /,
    *,
    out: _PlainTensorLike,
    a_dtype: _FloatTypeName | _IntegralTypeName | _MiniFloatType | None = None,
    b_dtype: _FloatTypeName | _IntegralTypeName | _MiniFloatType | None = None,
    out_dtype: _FloatTypeName | _IntegralTypeName | _MiniFloatType | None = None,
    **dispatch: Unpack[_Dispatch],
) -> None: ...
@overload
def multiply(
    a: _PlainTensorLike | float | int,
    b: _PlainTensorLike | float | int,
    /,
    *,
    out: None = None,
    a_dtype: _FloatTypeName | _IntegralTypeName | _MiniFloatType | None = None,
    b_dtype: _FloatTypeName | _IntegralTypeName | _MiniFloatType | None = None,
    out_dtype: _FloatTypeName | _IntegralTypeName | _MiniFloatType | None = None,
    **dispatch: Unpack[_Dispatch],
) -> Tensor: ...
@overload
def multiply(
    a: _PlainTensorLike | float | int,
    b: _PlainTensorLike | float | int,
    /,
    *,
    out: _PlainTensorLike,
    a_dtype: _FloatTypeName | _IntegralTypeName | _MiniFloatType | None = None,
    b_dtype: _FloatTypeName | _IntegralTypeName | _MiniFloatType | None = None,
    out_dtype: _FloatTypeName | _IntegralTypeName | _MiniFloatType | None = None,
    **dispatch: Unpack[_Dispatch],
) -> None: ...

# endregion Elementwise Arithmetic

# region Fused Neural Primitives

@overload
def rmsnorm(
    x: _PlainTensorLike,
    /,
    gamma: _PlainTensorLike | None = None,
    *,
    out: None = None,
    groups: int = 1,
    epsilon: float = 1e-6,
    **dispatch: Unpack[_Dispatch],
) -> Tensor: ...
@overload
def rmsnorm(
    x: _PlainTensorLike,
    /,
    gamma: _PlainTensorLike | None = None,
    *,
    out: _PlainTensorLike,
    groups: int = 1,
    epsilon: float = 1e-6,
    **dispatch: Unpack[_Dispatch],
) -> None: ...
@overload
def rmscast(
    x: _PlainTensorLike,
    /,
    gamma: _PlainTensorLike | None = None,
    *,
    dtype: _IntegralTypeName | _FloatTypeName | _MiniFloatType,
    out: None = None,
    groups: int = 1,
    epsilon: float = 1e-6,
    **dispatch: Unpack[_Dispatch],
) -> Tensor: ...
@overload
def rmscast(
    x: _PlainTensorLike,
    /,
    gamma: _PlainTensorLike | None = None,
    *,
    dtype: _IntegralTypeName | _FloatTypeName | _MiniFloatType,
    out: _PlainTensorLike,
    groups: int = 1,
    epsilon: float = 1e-6,
    **dispatch: Unpack[_Dispatch],
) -> None: ...
@overload
def swiglu(
    gate: _PlainTensorLike,
    /,
    up: _PlainTensorLike | None = None,
    *,
    out: None = None,
    gate_scale: float = 1.0,
    output_scale: float = 1.0,
    **dispatch: Unpack[_Dispatch],
) -> Tensor: ...
@overload
def swiglu(
    gate: _PlainTensorLike,
    /,
    up: _PlainTensorLike | None = None,
    *,
    out: _PlainTensorLike,
    gate_scale: float = 1.0,
    output_scale: float = 1.0,
    **dispatch: Unpack[_Dispatch],
) -> None: ...
def swiglu_gradients(
    gate: _PlainTensorLike,
    up: _PlainTensorLike | None,
    y_gradient: _PlainTensorLike,
    /,
    *,
    gate_gradient: _PlainTensorLike | None = None,
    up_gradient: _PlainTensorLike | None = None,
    gate_scale: float = 1.0,
    output_scale: float = 1.0,
    **dispatch: Unpack[_Dispatch],
) -> tuple[Tensor, Tensor | None]: ...
def rmsnorm_gradients(
    x: _PlainTensorLike,
    gamma: _PlainTensorLike | None,
    y_gradient: _PlainTensorLike,
    /,
    *,
    out: _PlainTensorLike | None = None,
    gamma_gradient: _PlainTensorLike | None = None,
    groups: int = 1,
    epsilon: float = 1e-6,
    **dispatch: Unpack[_Dispatch],
) -> tuple[Tensor, Tensor | None]: ...
@overload
def crossentropy(
    logits: _PlainTensorLike,
    targets: _PlainTensorLike,
    /,
    *,
    out: None = None,
    log_sum_exp: _PlainTensorLike | None = None,
    **dispatch: Unpack[_Dispatch],
) -> Tensor: ...
@overload
def crossentropy(
    logits: _PlainTensorLike,
    targets: _PlainTensorLike,
    /,
    *,
    out: _PlainTensorLike,
    log_sum_exp: _PlainTensorLike | None = None,
    **dispatch: Unpack[_Dispatch],
) -> None: ...
@overload
def crossentropy_gradients(
    logits: _PlainTensorLike,
    targets: _PlainTensorLike,
    /,
    *,
    out: None = None,
    losses: _PlainTensorLike | None = None,
    log_sum_exp: _PlainTensorLike | None = None,
    scale: float = 1.0,
    **dispatch: Unpack[_Dispatch],
) -> Tensor: ...
@overload
def crossentropy_gradients(
    logits: _PlainTensorLike,
    targets: _PlainTensorLike,
    /,
    *,
    out: _PlainTensorLike,
    losses: _PlainTensorLike | None = None,
    log_sum_exp: _PlainTensorLike | None = None,
    scale: float = 1.0,
    **dispatch: Unpack[_Dispatch],
) -> None: ...

# endregion Fused Neural Primitives

# region Symmetric Pairwise Operations
def dots_symmetric(
    vectors: _PlainTensorLike,
    /,
    *,
    dtype: _FloatTypeName | _IntegralTypeName | _MiniFloatType | None = None,
    out: _PlainTensorLike | None = None,
    workspace: _PlainTensorLike | None = None,
    rows_begin: int | None = None,
    rows_end: int | None = None,
    **dispatch: Unpack[_Dispatch],
) -> Tensor: ...
def hammings_symmetric(
    vectors: _PlainTensorLike,
    /,
    *,
    dtype: _IntegralTypeName | _MiniFloatType | None = None,
    out: _PlainTensorLike | None = None,
    workspace: _PlainTensorLike | None = None,
    rows_begin: int | None = None,
    rows_end: int | None = None,
    **dispatch: Unpack[_Dispatch],
) -> Tensor: ...
def jaccards_symmetric(
    vectors: _PlainTensorLike,
    /,
    *,
    dtype: _IntegralTypeName | _MiniFloatType | None = None,
    out: _PlainTensorLike | None = None,
    workspace: _PlainTensorLike | None = None,
    rows_begin: int | None = None,
    rows_end: int | None = None,
    **dispatch: Unpack[_Dispatch],
) -> Tensor: ...
def angulars_symmetric(
    vectors: _PlainTensorLike,
    /,
    *,
    dtype: _FloatTypeName | _IntegralTypeName | _MiniFloatType | None = None,
    out: _PlainTensorLike | None = None,
    workspace: _PlainTensorLike | None = None,
    rows_begin: int | None = None,
    rows_end: int | None = None,
    **dispatch: Unpack[_Dispatch],
) -> Tensor: ...
def euclideans_symmetric(
    vectors: _PlainTensorLike,
    /,
    *,
    dtype: _FloatTypeName | _IntegralTypeName | _MiniFloatType | None = None,
    out: _PlainTensorLike | None = None,
    workspace: _PlainTensorLike | None = None,
    rows_begin: int | None = None,
    rows_end: int | None = None,
    **dispatch: Unpack[_Dispatch],
) -> Tensor: ...
def dots_symmetric_workspace(
    vectors: _PlainTensorLike,
    /,
    *,
    dtype: _FloatTypeName | _IntegralTypeName | _MiniFloatType | None = None,
    rows_begin: int | None = None,
    rows_end: int | None = None,
    **dispatch: Unpack[_Dispatch],
) -> Workspace: ...
def hammings_symmetric_workspace(
    vectors: _PlainTensorLike,
    /,
    *,
    dtype: _IntegralTypeName | _MiniFloatType | None = None,
    rows_begin: int | None = None,
    rows_end: int | None = None,
    **dispatch: Unpack[_Dispatch],
) -> Workspace: ...
def jaccards_symmetric_workspace(
    vectors: _PlainTensorLike,
    /,
    *,
    dtype: _IntegralTypeName | _MiniFloatType | None = None,
    rows_begin: int | None = None,
    rows_end: int | None = None,
    **dispatch: Unpack[_Dispatch],
) -> Workspace: ...
def angulars_symmetric_workspace(
    vectors: _PlainTensorLike,
    /,
    *,
    dtype: _FloatTypeName | _IntegralTypeName | _MiniFloatType | None = None,
    rows_begin: int | None = None,
    rows_end: int | None = None,
    **dispatch: Unpack[_Dispatch],
) -> Workspace: ...
def euclideans_symmetric_workspace(
    vectors: _PlainTensorLike,
    /,
    *,
    dtype: _FloatTypeName | _IntegralTypeName | _MiniFloatType | None = None,
    rows_begin: int | None = None,
    rows_end: int | None = None,
    **dispatch: Unpack[_Dispatch],
) -> Workspace: ...

# endregion Symmetric Pairwise Operations

# region Packed Matrix Operations

def dots_packed(
    a: _PlainTensorLike,
    b: DotsPackedMatrix,
    /,
    *,
    out: _PlainTensorLike | None = None,
    workspace: _PlainTensorLike | None = None,
    rows_begin: int | None = None,
    rows_end: int | None = None,
    **dispatch: Unpack[_Dispatch],
) -> Tensor: ...
def dots_packed_gradients(
    a: _PlainTensorLike,
    b_transposed: DotsPackedMatrix,
    c_gradient: _PlainTensorLike,
    /,
    *,
    a_gradient: _PlainTensorLike | None = None,
    b_gradient: _PlainTensorLike | None = None,
    workspace: _PlainTensorLike | None = None,
    **dispatch: Unpack[_Dispatch],
) -> tuple[Tensor, Tensor]: ...
def dots_packed_gradients_workspace(
    a: _PlainTensorLike,
    b_transposed: DotsPackedMatrix,
    /,
    *,
    columns: int | None = None,
    **dispatch: Unpack[_Dispatch],
) -> Workspace: ...
def hammings_packed(
    a: _PlainTensorLike,
    b: DotsPackedMatrix,
    /,
    *,
    out: _PlainTensorLike | None = None,
    workspace: _PlainTensorLike | None = None,
    rows_begin: int | None = None,
    rows_end: int | None = None,
    **dispatch: Unpack[_Dispatch],
) -> Tensor: ...
def jaccards_packed(
    a: _PlainTensorLike,
    b: DotsPackedMatrix,
    /,
    *,
    out: _PlainTensorLike | None = None,
    workspace: _PlainTensorLike | None = None,
    rows_begin: int | None = None,
    rows_end: int | None = None,
    **dispatch: Unpack[_Dispatch],
) -> Tensor: ...
def angulars_packed(
    a: _PlainTensorLike,
    b: DotsPackedMatrix,
    /,
    *,
    out: _PlainTensorLike | None = None,
    workspace: _PlainTensorLike | None = None,
    rows_begin: int | None = None,
    rows_end: int | None = None,
    **dispatch: Unpack[_Dispatch],
) -> Tensor: ...
def euclideans_packed(
    a: _PlainTensorLike,
    b: DotsPackedMatrix,
    /,
    *,
    out: _PlainTensorLike | None = None,
    workspace: _PlainTensorLike | None = None,
    rows_begin: int | None = None,
    rows_end: int | None = None,
    **dispatch: Unpack[_Dispatch],
) -> Tensor: ...
def dots_packed_workspace(
    a: _PlainTensorLike,
    b: DotsPackedMatrix,
    /,
    *,
    columns: int | None = None,
    rows_begin: int | None = None,
    rows_end: int | None = None,
    **dispatch: Unpack[_Dispatch],
) -> Workspace: ...
def hammings_packed_workspace(
    a: _PlainTensorLike,
    b: DotsPackedMatrix,
    /,
    *,
    columns: int | None = None,
    rows_begin: int | None = None,
    rows_end: int | None = None,
    **dispatch: Unpack[_Dispatch],
) -> Workspace: ...
def jaccards_packed_workspace(
    a: _PlainTensorLike,
    b: DotsPackedMatrix,
    /,
    *,
    columns: int | None = None,
    rows_begin: int | None = None,
    rows_end: int | None = None,
    **dispatch: Unpack[_Dispatch],
) -> Workspace: ...
def angulars_packed_workspace(
    a: _PlainTensorLike,
    b: DotsPackedMatrix,
    /,
    *,
    columns: int | None = None,
    rows_begin: int | None = None,
    rows_end: int | None = None,
    **dispatch: Unpack[_Dispatch],
) -> Workspace: ...
def euclideans_packed_workspace(
    a: _PlainTensorLike,
    b: DotsPackedMatrix,
    /,
    *,
    columns: int | None = None,
    rows_begin: int | None = None,
    rows_end: int | None = None,
    **dispatch: Unpack[_Dispatch],
) -> Workspace: ...

# endregion Packed Matrix Operations

# region MaxSim
def maxsim_packed(
    queries: MaxSimPackedMatrix, documents: MaxSimPackedMatrix, /, **dispatch: Unpack[_Dispatch]
) -> float: ...
def attention_packed(
    q: _PlainTensorLike,
    kv: AttentionPackedMatrix,
    /,
    query_offsets: _PlainTensorLike,
    *,
    key_value_head_count: int,
    depth: int | None = None,
    out: Tensor | None = None,
    scale: float | None = None,
    keys_before: int | None = None,
    keys_after: int | None = None,
    log_sum_exp: _PlainTensorLike | None = None,
    workspace: _PlainTensorLike | None = None,
    **dispatch: Unpack[_Dispatch],
) -> Tensor: ...
def attention_packed_workspace(
    q: _PlainTensorLike,
    kv: AttentionPackedMatrix,
    /,
    query_offsets: _PlainTensorLike,
    *,
    key_value_head_count: int,
    depth: int | None = None,
    keys_before: int | None = None,
    keys_after: int | None = None,
    **dispatch: Unpack[_Dispatch],
) -> Workspace: ...
def attention_packed_gradients(
    q: _PlainTensorLike,
    kv: AttentionPackedMatrix,
    /,
    *,
    query_offsets: _PlainTensorLike,
    key_value_head_count: int,
    depth: int | None = None,
    output: _PlainTensorLike,
    output_gradient: _PlainTensorLike,
    log_sum_exp: _PlainTensorLike,
    scale: float | None = None,
    keys_before: int | None = None,
    keys_after: int | None = None,
    query_gradient: Tensor | None = None,
    key_gradient: Tensor | None = None,
    value_gradient: Tensor | None = None,
    workspace: _PlainTensorLike | None = None,
    **dispatch: Unpack[_Dispatch],
) -> tuple[Tensor, Tensor, Tensor]: ...
def attention_packed_gradients_workspace(
    q: _PlainTensorLike,
    kv: AttentionPackedMatrix,
    /,
    query_offsets: _PlainTensorLike,
    *,
    key_value_head_count: int,
    depth: int | None = None,
    keys_before: int | None = None,
    keys_after: int | None = None,
    **dispatch: Unpack[_Dispatch],
) -> Workspace: ...

# NeoX split-half rotary position embedding.
def attention_rope(
    x: _PlainTensorLike,
    cos: _PlainTensorLike,
    sin: _PlainTensorLike,
    /,
    head_count: int,
    depth: int,
    *,
    out: _PlainTensorLike | None = None,
    **dispatch: Unpack[_Dispatch],
) -> None: ...

# endregion MaxSim

# region Shapes

class ShapesPackedMatrix:
    def __new__(
        cls,
        points: _PlainTensorLike,
        offsets: _PlainTensorLike,
        /,
        dtype: Literal["f16", "float16", "f32", "float32", "f64", "float64"] | type[f16] | None = None,
        **dispatch: Unpack[_Dispatch],
    ) -> ShapesPackedMatrix: ...
    @classmethod
    def normalized(
        cls,
        points: _PlainTensorLike,
        offsets: _PlainTensorLike,
        /,
        dtype: Literal["f16", "float16", "f32", "float32", "f64", "float64"] | type[f16] | None = None,
        **dispatch: Unpack[_Dispatch],
    ) -> ShapesPackedMatrix: ...
    def assign(self, points: _PlainTensorLike, offsets: _PlainTensorLike, /, **dispatch: Unpack[_Dispatch]) -> None: ...
    def assign_normalized(
        self, points: _PlainTensorLike, offsets: _PlainTensorLike, /, **dispatch: Unpack[_Dispatch]
    ) -> None: ...
    @property
    def clouds(self) -> int: ...
    @property
    def points(self) -> int: ...
    @property
    def shape(self) -> tuple[int, int]: ...
    @property
    def centroids(self) -> Tensor: ...
    @property
    def frames(self) -> Tensor: ...
    @property
    def spreads(self) -> Tensor: ...
    @property
    def scales(self) -> Tensor: ...
    @property
    def max_radii(self) -> Tensor: ...
    @property
    def dtype(self) -> Literal["float16", "float32", "float64"]: ...
    @property
    def nbytes(self) -> int: ...
    def unpack(self, index: int, /) -> Tensor: ...
    def copy(self, capabilities: Capability | int, *, stream: Stream | None = None) -> ShapesPackedMatrix: ...
    def __len__(self) -> int: ...
    def __repr__(self) -> str: ...

# The many-to-many distances return [rows,columns] distances, float32 for float16 packs and float64
# for the others. A `rotations` buffer, writable C-contiguous float32 of shape [rows,columns,3,3],
# receives the rotations taking each column cloud onto each row cloud:
# aᵢ ≈ (scale_a / scale_b) × R × (bⱼ − b̄) + ā.
def rmsds_packed(
    a: ShapesPackedMatrix,
    b: ShapesPackedMatrix,
    /,
    *,
    out: _PlainTensorLike | None = None,
    rows_begin: int = 0,
    rows_end: int | None = None,
    **dispatch: Unpack[_Dispatch],
) -> Tensor: ...
def hausdorffs_packed(
    a: ShapesPackedMatrix,
    b: ShapesPackedMatrix,
    /,
    *,
    rotations: _PlainTensorLike | None = None,
    limit: float | None = None,
    out: _PlainTensorLike | None = None,
    rows_begin: int = 0,
    rows_end: int | None = None,
    **dispatch: Unpack[_Dispatch],
) -> Tensor: ...
def chamfers_packed(
    a: ShapesPackedMatrix,
    b: ShapesPackedMatrix,
    /,
    *,
    rotations: _PlainTensorLike | None = None,
    limit: float | None = None,
    workspace: _PlainTensorLike | None = None,
    out: _PlainTensorLike | None = None,
    rows_begin: int = 0,
    rows_end: int | None = None,
    **dispatch: Unpack[_Dispatch],
) -> Tensor: ...
def wassersteinprocrustes_packed(
    a: ShapesPackedMatrix,
    b: ShapesPackedMatrix,
    /,
    *,
    rotations: _PlainTensorLike | None = None,
    workspace: _PlainTensorLike | None = None,
    out: _PlainTensorLike | None = None,
    rows_begin: int = 0,
    rows_end: int | None = None,
    **dispatch: Unpack[_Dispatch],
) -> Tensor: ...
def gromovwassersteins_packed(
    a: ShapesPackedMatrix,
    b: ShapesPackedMatrix,
    /,
    *,
    rotations: _PlainTensorLike | None = None,
    workspace: _PlainTensorLike | None = None,
    out: _PlainTensorLike | None = None,
    rows_begin: int = 0,
    rows_end: int | None = None,
    **dispatch: Unpack[_Dispatch],
) -> Tensor: ...
def warpingprocrustes_packed(
    a: ShapesPackedMatrix,
    b: ShapesPackedMatrix,
    /,
    *,
    rotations: _PlainTensorLike | None = None,
    workspace: _PlainTensorLike | None = None,
    out: _PlainTensorLike | None = None,
    rows_begin: int = 0,
    rows_end: int | None = None,
    **dispatch: Unpack[_Dispatch],
) -> Tensor: ...
def chamfers_packed_workspace(
    a: ShapesPackedMatrix,
    b: ShapesPackedMatrix,
    /,
    **dispatch: Unpack[_Dispatch],
) -> Workspace: ...
def wassersteinprocrustes_packed_workspace(
    a: ShapesPackedMatrix,
    b: ShapesPackedMatrix,
    /,
    **dispatch: Unpack[_Dispatch],
) -> Workspace: ...
def gromovwassersteins_packed_workspace(
    a: ShapesPackedMatrix,
    b: ShapesPackedMatrix,
    /,
    **dispatch: Unpack[_Dispatch],
) -> Workspace: ...
def warpingprocrustes_packed_workspace(
    a: ShapesPackedMatrix,
    b: ShapesPackedMatrix,
    /,
    **dispatch: Unpack[_Dispatch],
) -> Workspace: ...

# endregion Shapes

# region Alignments

def alignment(
    similarities: _PlainTensorLike,
    /,
    *,
    gap_open: float = 0.0,
    gap_extend: float = 0.0,
    out: tuple[_PlainTensorLike, _PlainTensorLike, _PlainTensorLike, _PlainTensorLike] | None = None,
    workspace: _PlainTensorLike | None = None,
    **dispatch: Unpack[_Dispatch],
) -> tuple[Tensor, Tensor, float] | tuple[_PlainTensorLike, _PlainTensorLike, _PlainTensorLike, _PlainTensorLike]: ...
def warping(
    costs: _PlainTensorLike,
    /,
    *,
    out: tuple[_PlainTensorLike, _PlainTensorLike, _PlainTensorLike, _PlainTensorLike] | None = None,
    workspace: _PlainTensorLike | None = None,
    **dispatch: Unpack[_Dispatch],
) -> tuple[Tensor, Tensor, float] | tuple[_PlainTensorLike, _PlainTensorLike, _PlainTensorLike, _PlainTensorLike]: ...
def alignment_workspace(
    rows: int,
    columns: int,
    dtype: _FloatTypeName,
    /,
    **dispatch: Unpack[_Dispatch],
) -> Workspace: ...
def superposition(
    a: _PlainTensorLike,
    b: _PlainTensorLike,
    pairs_a: _PlainTensorLike,
    pairs_b: _PlainTensorLike,
    /,
    *,
    out: tuple[_PlainTensorLike, _PlainTensorLike, _PlainTensorLike] | None = None,
    **dispatch: Unpack[_Dispatch],
) -> tuple[Tensor, Tensor, float] | tuple[_PlainTensorLike, _PlainTensorLike, _PlainTensorLike]: ...

# endregion Alignments
