"""Type stubs for the NumKong Python bindings.

File: python/numkong/__init__.pyi
Author: Ash Vardanian
Date: August 3, 2024
"""

from collections.abc import Buffer
from enum import IntEnum, IntFlag
from typing import Any, Literal, TypedDict, Unpack, overload

# Many annotation features depend on the Python version:
# - `typing.TypeAlias` type aliases are supported in Python 3.10-3.11.
# - `type` statements are supported from Python 3.12, replacing `typing.TypeAlias`.
# - `typing.Literal` literal types are supported from Python 3.8.
#
# We cannot maintain a separate `.pyi` file for every Python version, so assume Python 3.12 with
# NumPy available.
from numpy.typing import NDArray

# region Forward Declarations and Shared Types

_IntegralTypeName = Literal[
    "uint1",
    # Sub-byte integers
    "int4",
    "uint4",
    # Signed integers
    "int64",
    "int32",
    "int16",
    "int8",
    # Unsigned integers
    "uint64",
    "uint32",
    "uint16",
    "uint8",
]
"""Integer dtype names, the first of the scalar dtype literals used throughout the API."""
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
    "complex128",
    "complex64",
    "bfloat16c",  #! Not supported by NumPy
    "bf16c",  #! Not supported by NumPy
    "bcomplex32",  #! Not supported by NumPy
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
    "inner",
    "dot",
    "vdot",
    "angular",
    "hamming",
    "jaccard",
    "kullbackleibler",
    "kld",
    "jensenshannon",
    "jsd",
    "bilinear",
    "mahalanobis",
    "fma",
    "blend",
]

# Scalar type classes for custom float formats, registered on the module at runtime by types.c.

class bfloat16:
    """BFloat16 scalar (sign + 8-bit exponent + 7-bit mantissa)."""

    def __new__(cls, value: float | int = 0, /) -> bfloat16: ...
    def __repr__(self) -> str: ...
    def __float__(self) -> float: ...
    def __hash__(self) -> int: ...
    def __eq__(self, other: object) -> bool: ...
    def __ne__(self, other: object) -> bool: ...
    def __lt__(self, other: object) -> bool: ...
    def __le__(self, other: object) -> bool: ...
    def __gt__(self, other: object) -> bool: ...
    def __ge__(self, other: object) -> bool: ...
    def __add__(self, other: float | int | bfloat16) -> bfloat16: ...
    def __sub__(self, other: float | int | bfloat16) -> bfloat16: ...
    def __mul__(self, other: float | int | bfloat16) -> bfloat16: ...
    def __truediv__(self, other: float | int | bfloat16) -> bfloat16: ...
    def __neg__(self) -> bfloat16: ...
    def __abs__(self) -> bfloat16: ...

class float16:
    """IEEE 754 half-precision scalar."""

    def __new__(cls, value: float | int = 0, /) -> float16: ...
    def __repr__(self) -> str: ...
    def __float__(self) -> float: ...
    def __hash__(self) -> int: ...
    def __eq__(self, other: object) -> bool: ...
    def __ne__(self, other: object) -> bool: ...
    def __lt__(self, other: object) -> bool: ...
    def __le__(self, other: object) -> bool: ...
    def __gt__(self, other: object) -> bool: ...
    def __ge__(self, other: object) -> bool: ...
    def __add__(self, other: float | int | float16) -> float16: ...
    def __sub__(self, other: float | int | float16) -> float16: ...
    def __mul__(self, other: float | int | float16) -> float16: ...
    def __truediv__(self, other: float | int | float16) -> float16: ...
    def __neg__(self) -> float16: ...
    def __abs__(self) -> float16: ...

class float8_e4m3:
    """FP8 E4M3 scalar."""

    def __new__(cls, value: float | int = 0, /) -> float8_e4m3: ...
    def __repr__(self) -> str: ...
    def __float__(self) -> float: ...
    def __hash__(self) -> int: ...
    def __eq__(self, other: object) -> bool: ...
    def __ne__(self, other: object) -> bool: ...
    def __lt__(self, other: object) -> bool: ...
    def __le__(self, other: object) -> bool: ...
    def __gt__(self, other: object) -> bool: ...
    def __ge__(self, other: object) -> bool: ...
    def __add__(self, other: float | int | float8_e4m3) -> float8_e4m3: ...
    def __sub__(self, other: float | int | float8_e4m3) -> float8_e4m3: ...
    def __mul__(self, other: float | int | float8_e4m3) -> float8_e4m3: ...
    def __truediv__(self, other: float | int | float8_e4m3) -> float8_e4m3: ...
    def __neg__(self) -> float8_e4m3: ...
    def __abs__(self) -> float8_e4m3: ...

class float8_e5m2:
    """FP8 E5M2 scalar."""

    def __new__(cls, value: float | int = 0, /) -> float8_e5m2: ...
    def __repr__(self) -> str: ...
    def __float__(self) -> float: ...
    def __hash__(self) -> int: ...
    def __eq__(self, other: object) -> bool: ...
    def __ne__(self, other: object) -> bool: ...
    def __lt__(self, other: object) -> bool: ...
    def __le__(self, other: object) -> bool: ...
    def __gt__(self, other: object) -> bool: ...
    def __ge__(self, other: object) -> bool: ...
    def __add__(self, other: float | int | float8_e5m2) -> float8_e5m2: ...
    def __sub__(self, other: float | int | float8_e5m2) -> float8_e5m2: ...
    def __mul__(self, other: float | int | float8_e5m2) -> float8_e5m2: ...
    def __truediv__(self, other: float | int | float8_e5m2) -> float8_e5m2: ...
    def __neg__(self) -> float8_e5m2: ...
    def __abs__(self) -> float8_e5m2: ...

class float6_e2m3:
    """FP6 E2M3 scalar."""

    def __new__(cls, value: float | int = 0, /) -> float6_e2m3: ...
    def __repr__(self) -> str: ...
    def __float__(self) -> float: ...
    def __hash__(self) -> int: ...
    def __eq__(self, other: object) -> bool: ...
    def __ne__(self, other: object) -> bool: ...
    def __lt__(self, other: object) -> bool: ...
    def __le__(self, other: object) -> bool: ...
    def __gt__(self, other: object) -> bool: ...
    def __ge__(self, other: object) -> bool: ...
    def __add__(self, other: float | int | float6_e2m3) -> float6_e2m3: ...
    def __sub__(self, other: float | int | float6_e2m3) -> float6_e2m3: ...
    def __mul__(self, other: float | int | float6_e2m3) -> float6_e2m3: ...
    def __truediv__(self, other: float | int | float6_e2m3) -> float6_e2m3: ...
    def __neg__(self) -> float6_e2m3: ...
    def __abs__(self) -> float6_e2m3: ...

class float6_e3m2:
    """FP6 E3M2 scalar."""

    def __new__(cls, value: float | int = 0, /) -> float6_e3m2: ...
    def __repr__(self) -> str: ...
    def __float__(self) -> float: ...
    def __hash__(self) -> int: ...
    def __eq__(self, other: object) -> bool: ...
    def __ne__(self, other: object) -> bool: ...
    def __lt__(self, other: object) -> bool: ...
    def __le__(self, other: object) -> bool: ...
    def __gt__(self, other: object) -> bool: ...
    def __ge__(self, other: object) -> bool: ...
    def __add__(self, other: float | int | float6_e3m2) -> float6_e3m2: ...
    def __sub__(self, other: float | int | float6_e3m2) -> float6_e3m2: ...
    def __mul__(self, other: float | int | float6_e3m2) -> float6_e3m2: ...
    def __truediv__(self, other: float | int | float6_e3m2) -> float6_e3m2: ...
    def __neg__(self) -> float6_e3m2: ...
    def __abs__(self) -> float6_e3m2: ...

type _MiniFloatType = (
    type[bfloat16] | type[float16] | type[float8_e4m3] | type[float8_e5m2] | type[float6_e2m3] | type[float6_e3m2]
)

type _PlainTypeName = _IntegralTypeName | _FloatTypeName | _ComplexTypeName
"""Names of the dtypes whose values stand alone, beside `_BlockScaledTypeName`."""
type _PlainDTypeLike = _PlainTypeName | _MiniFloatType
"""What `dtype=` takes for plain operands."""
type _BlockScaledDTypeLike = _BlockScaledTypeName
"""What `dtype=` takes for block-scaled operands."""
type _PlainTensorLike = NDArray[Any] | Buffer
"""Plain operands and outputs: anything that exports a buffer."""
type _BlockScaledTensorLike = BlockScaledTensor
"""Block-scaled operands, whose codes and scales no one buffer holds."""

class MemoryKind(IntEnum):
    """The memory a copy or a new Tensor takes for a GPU mask, or the heap for a CPU one."""

    PINNED = ...
    """Host memory the device reads and copies without staging, for results the host reads."""
    DEVICE = ...
    """Memory only the device addresses, for inputs uploaded once and scratch."""
    UNIFIED = ...
    """Memory both address, whose pages migrate to whichever side touches them."""

class Tensor:
    """N-dimensional tensor type returned by NumKong operations.

    Supports NumPy-like properties and buffer protocol for interoperability.
    Packed dtypes 'uint1', 'int4', 'uint4', and 'e2m1' count logical dimensions in `shape`;
    the last dimension must be a multiple of the values per byte, and the buffer protocol,
    `__array_interface__`, `nbytes`, and DLPack expose whole bytes.
    """

    def __new__(cls, array_like: _PlainTensorLike, /, *, dtype: str | _MiniFloatType | None = None) -> Tensor:
        """Construct a Tensor by copying data from a buffer-protocol object; packed dtypes read its bytes."""
        ...

    @property
    def shape(self) -> tuple[int, ...]:
        """Shape of the tensor as a tuple of logical dimensions."""
        ...

    @property
    def dtype(self) -> _PlainTypeName:
        """Data type of the tensor elements (e.g., 'float64')."""
        ...

    @property
    def ndim(self) -> int:
        """Number of dimensions."""
        ...

    @property
    def size(self) -> int:
        """Total number of elements."""
        ...

    @property
    def nbytes(self) -> int:
        """Total number of bytes."""
        ...

    @property
    def strides(self) -> tuple[int, ...]:
        """Strides of the tensor in bytes."""
        ...

    @property
    def itemsize(self) -> int:
        """Size of each element in bytes."""
        ...

    def __len__(self) -> int:
        """Return the length of the first dimension."""
        ...

    def __iter__(self) -> Any:
        """Iterate over the first dimension."""
        ...

    @overload
    def __getitem__(self, key: slice, /) -> Tensor: ...
    @overload
    def __getitem__(self, key: int | tuple[int | slice, ...], /) -> float | Tensor:
        """Get an element or sub-tensor by index or slice."""
        ...

    def __buffer__(self, flags: int, /) -> memoryview:
        """View the tensor's bytes where its allocation allows host access."""
        ...

    def __repr__(self) -> str:
        """Return a string representation."""
        ...

    def __float__(self) -> float:
        """Convert 0D tensor to Python float."""
        ...

    def __int__(self) -> int:
        """Convert 0D tensor to Python int."""
        ...

    def __str__(self) -> str:
        """Return a pretty-printed string representation."""
        ...

    def __eq__(self, other: Any) -> bool:
        """Compare tensors for equality."""
        ...

    def __ne__(self, other: Any) -> bool:
        """Compare tensors for inequality."""
        ...

    def __add__(self, other: Tensor | float | int) -> Tensor:
        """Element-wise sum with another same-shape Tensor, or a broadcast scalar."""
        ...

    def __sub__(self, other: Tensor | float | int) -> Tensor:
        """Element-wise difference with another same-shape Tensor, or a broadcast scalar."""
        ...

    def __mul__(self, other: Tensor | float | int) -> Tensor:
        """Element-wise product with another same-shape Tensor, or a broadcast scalar."""
        ...

    def __matmul__(self, other: DotsPackedMatrix) -> Tensor:
        """Dot-product matrix multiplication against a pre-packed matrix; see `dots_packed`."""
        ...

    def __neg__(self) -> Tensor:
        """Return the element-wise negation."""
        ...

    def __pos__(self) -> Tensor:
        """Return a copy of the tensor."""
        ...

    @property
    def __array_interface__(self) -> dict[str, Any]:
        """NumPy array interface dict for legacy interoperability."""
        ...

    def __dlpack__(
        self,
        *,
        stream: Any | None = None,
        max_version: tuple[int, int] | None = None,
        dl_device: tuple[int, int] | None = None,
        copy: bool | None = None,
    ) -> Any:
        """Return a DLPack capsule for zero-copy exchange with PyTorch, JAX, NumPy, etc."""
        ...

    def __dlpack_device__(self) -> tuple[int, int]:
        """Return the DLPack device tuple. Always (1, 0) (kDLCPU)."""
        ...

    def __array__(self, dtype: str | None = None, *, copy: bool | None = None) -> Any:
        """Convert to a NumPy array, sharing data when possible."""
        ...

    @property
    def T(self) -> Tensor:
        """Transpose of the tensor."""
        ...

    def copy(
        self,
        *,
        out: Tensor | None = None,
        capabilities: Capability | int | None = None,
        memory: MemoryKind | None = MemoryKind.PINNED,
        stream: Stream | int | None = None,
    ) -> Tensor:
        """Return a deep copy of the tensor, or write it into `out` and return `out`.

        A copy a GPU's tensor takes part in is queued on `stream`, so keep both tensors alive until `synchronize`, then
        read it. One of strides, or into a tensor without `capabilities`, finishes before it returns.
        """
        ...

    def reshape(self, *shape: int) -> Tensor:
        """Return tensor reshaped to given dimensions."""
        ...

    def flatten(self, *, out: Tensor | None = None) -> Tensor:
        """Return a flattened 1D view, or a copy if non-contiguous or `out` is given."""
        ...

    def squeeze(self, /, *axes: int) -> Tensor:
        """Remove the given size-1 dimensions, or every size-1 dimension when `axes` is empty."""
        ...

    @overload
    def astype(
        self,
        dtype: _BlockScaledDTypeLike,
        /,
        *,
        capabilities: Capability | int | None = None,
        stream: Stream | int | None = None,
    ) -> BlockScaledTensor: ...
    @overload
    def astype(
        self,
        dtype: _PlainDTypeLike,
        /,
        *,
        out: Tensor | None = None,
        capabilities: Capability | int | None = None,
        stream: Stream | int | None = None,
    ) -> Tensor:
        """Return a copy cast to the given dtype, quantizing to a BlockScaledTensor for a block-scaled target.

        A GPU mask, or a CUDA or ROCm tensor, casts on that GPU into `out=`, both C-contiguous, and returns
        before the cast finishes.
        """
        ...

    @property
    def is_contiguous(self) -> bool:
        """Whether the tensor is C-contiguous in memory."""
        ...

    @property
    def data_ptr(self) -> int:
        """Integer address of the underlying data buffer."""
        ...

    @property
    def capacity(self) -> int:
        """Allocated element capacity of the owned buffer (>= size)."""
        ...

    def resize(self, *shape: int) -> Tensor:
        """Reshape in place within capacity without moving storage; returns self."""
        ...

    def reserve(self, capacity: int) -> None:
        """Grow the allocated capacity to at least `capacity` elements (may move); preserves contents."""
        ...

    def clear(self) -> None:
        """Reset to an empty shape (size 0) while keeping the allocated capacity."""
        ...

    def moments(
        self,
        axis: int | tuple[int, ...] | None = None,
        *,
        keepdims: bool = False,
        out: tuple[Tensor, Tensor] | None = None,
        **dispatch: Unpack[_Dispatch],
    ) -> tuple[float | int, float | int] | tuple[Tensor, Tensor]:
        """Return the sum and the sum of squares of all elements."""
        ...

    def minmax(
        self,
        axis: int | tuple[int, ...] | None = None,
        *,
        keepdims: bool = False,
        out: tuple[Tensor, Tensor, Tensor, Tensor] | None = None,
        **dispatch: Unpack[_Dispatch],
    ) -> tuple[float, int, float, int] | tuple[Tensor, Tensor, Tensor, Tensor] | None:
        """Return `(min_value, min_index, max_value, max_index)`, or None when every element is NaN."""
        ...

    def sum(
        self,
        axis: int | tuple[int, ...] | None = None,
        *,
        keepdims: bool = False,
        out: Tensor | None = None,
        **dispatch: Unpack[_Dispatch],
    ) -> float | int | Tensor:
        """Return the sum of all elements."""
        ...

    def norm(
        self,
        axis: int | tuple[int, ...] | None = None,
        *,
        keepdims: bool = False,
        out: Tensor | None = None,
        **dispatch: Unpack[_Dispatch],
    ) -> float | Tensor:
        """Return the L2 norm."""
        ...

    def min(
        self,
        axis: int | tuple[int, ...] | None = None,
        *,
        keepdims: bool = False,
        out: Tensor | None = None,
        **dispatch: Unpack[_Dispatch],
    ) -> float | int | Tensor | None:
        """Return the minimum element, or None if all elements are NaN."""
        ...

    def max(
        self,
        axis: int | tuple[int, ...] | None = None,
        *,
        keepdims: bool = False,
        out: Tensor | None = None,
        **dispatch: Unpack[_Dispatch],
    ) -> float | int | Tensor | None:
        """Return the maximum element, or None if all elements are NaN."""
        ...

    def argmin(
        self,
        axis: int | None = None,
        *,
        keepdims: bool = False,
        out: Tensor | None = None,
        **dispatch: Unpack[_Dispatch],
    ) -> int | Tensor | None:
        """Return the index of the minimum element, or None if all elements are NaN."""
        ...

    def argmax(
        self,
        axis: int | None = None,
        *,
        keepdims: bool = False,
        out: Tensor | None = None,
        **dispatch: Unpack[_Dispatch],
    ) -> int | Tensor | None:
        """Return the index of the maximum element, or None if all elements are NaN."""
        ...

class BlockScaledTensor:
    """Block-scaled tensor: the OCP MX family plus NVIDIA NVFP4.

    Holds packed elements, per-block scales, and an optional per-tensor scale.
    Produced by `Tensor.astype('nvfp4')`, `Tensor.astype('mxfp4')`, and similar block-scaled targets.
    """

    @property
    def elements(self) -> Tensor:
        """Packed sub-byte element Tensor, DLPack-exportable."""
        ...

    @property
    def block_scales(self) -> Tensor:
        """Per-block scale Tensor, DLPack-exportable."""
        ...

    @property
    def tensor_scale(self) -> float | None:
        """Per-tensor float multiplier, None for MX formats."""
        ...

    @property
    def block_size(self) -> int:
        """Number of elements per block."""
        ...

    @property
    def dtype(self) -> _BlockScaledTypeName:
        """Composite block-scaled dtype name."""
        ...

    @property
    def shape(self) -> tuple[int, ...]:
        """Logical, dense shape of the quantized tensor."""
        ...

    @property
    def capacity(self) -> int:
        """Allocated element capacity of the packed elements buffer."""
        ...

    @overload
    def astype(self, dtype: _BlockScaledDTypeLike, /) -> BlockScaledTensor: ...
    @overload
    def astype(self, dtype: _PlainDTypeLike, /) -> Tensor:
        """Materialize to a dense dtype, or transcode to another block-scaled dtype."""
        ...

    def copy(
        self,
        *,
        capabilities: Capability | int | None = None,
        memory: MemoryKind | None = MemoryKind.PINNED,
        stream: Stream | int | None = None,
    ) -> BlockScaledTensor:
        """Return a deep copy, its elements and block scales copied as Tensor.copy() copies each."""
        ...

    def resize(self, *shape: int) -> BlockScaledTensor:
        """Resize the packed elements and block scales in lockstep, within capacity; returns self."""
        ...

    def __getitem__(self, key: int | slice | tuple[int | slice, ...]) -> BlockScaledTensor:
        """Slice elements and block_scales in lockstep; the last axis must stay block-aligned."""
        ...

    def __repr__(self) -> str:
        """Return a string representation."""
        ...

class DotsPackedMatrix:
    """Opaque pre-packed matrix for repeated cross operations.

    Created by dots_pack() or hammings_pack() and used with
    dots_packed(), hammings_packed(), jaccards_packed(), angulars_packed(),
    euclideans_packed(), or the @ operator.
    """

    @property
    def dtype(self) -> _PlainTypeName:
        """Data type of the packed matrix (like 'bf16' or 'i8')."""
        ...

    @property
    def nbytes(self) -> int:
        """Size of the packed buffer in bytes."""
        ...

    @property
    def shape(self) -> DotsPackedShape:
        """Dimensions (columns, depth) read on the pack's own device."""
        ...

    @classmethod
    def pack_size(
        cls,
        columns: int,
        depth: int,
        /,
        dtype: _PlainDTypeLike,
        capabilities: Capability | int | None = None,
    ) -> int:
        """Return packed buffer size in bytes for given dimensions, dtype and capabilities, GPU ones included."""
        ...

    def __repr__(self) -> str:
        """Return a string representation."""
        ...

class DotsPackedShape(tuple[int, int]):
    """Logical dimensions of a packed right operand."""

    @property
    def columns(self) -> int:
        """Packed vectors, one output column each."""
        ...

    @property
    def depth(self) -> int:
        """Values per vector."""
        ...

class MaxSimPackedShape(tuple[int, int]):
    """Logical dimensions of a packed query or document set."""

    @property
    def vectors(self) -> int:
        """Packed vectors."""
        ...

    @property
    def depth(self) -> int:
        """Values per vector."""
        ...

class AttentionPackedShape(tuple[int, int, int]):
    """Geometry of a packed key and value cache."""

    @property
    def heads(self) -> int:
        """Key and value heads."""
        ...

    @property
    def depth(self) -> int:
        """Values per head."""
        ...

    @property
    def segments(self) -> int:
        """Segments packed together."""
        ...

class GeospatialPackedShape(tuple[int]):
    """Logical dimensions of a Haversine or Vincenty pack."""

    @property
    def points(self) -> int:
        """Packed points."""
        ...

class Workspace(tuple[int, int, int]):
    """The scratch a call accepts, as returned by every workspace query.

    A call takes `smallest_bytes`, any size from `fastest_bytes` up, and, when `bytes_per_slot` is not
    0, every size between them. Allocating `fastest_bytes` runs at full speed.
    """

    @property
    def fastest_bytes(self) -> int:
        """The default to allocate; 0 when the call never takes scratch."""
        ...

    @property
    def smallest_bytes(self) -> int:
        """The least accepted; 0 when a slower path runs without scratch."""
        ...

    @property
    def bytes_per_slot(self) -> int:
        """Bytes per additional unit of concurrent work, or 0 for fixed scratch sizes."""
        ...

class MaxSimPackedMatrix:
    """Opaque pre-packed matrix for MaxSim late-interaction scoring."""

    @property
    def dtype(self) -> _PlainTypeName:
        """Data type of the packed vectors."""
        ...

    @property
    def nbytes(self) -> int:
        """Size of the packed buffer in bytes."""
        ...

    @property
    def shape(self) -> MaxSimPackedShape:
        """Dimensions (vectors, depth) read from the packed buffer header."""
        ...

    @classmethod
    def pack_size(
        cls,
        vectors: int,
        depth: int,
        /,
        dtype: _FloatTypeName | _MiniFloatType,
        *,
        capabilities: Capability | int | None = None,
    ) -> int:
        """Return packed buffer size in bytes for given dimensions and dtype."""
        ...

    def __repr__(self) -> str:
        """Return a string representation."""
        ...

class AttentionPackedMatrix:
    """Opaque pre-packed ragged KV-cache for scaled-dot-product attention.

    Created by attention_pack() and used with attention_packed().
    """

    @property
    def tokens(self) -> int:
        """Stored keys across all segments, excluding unused slots."""
        ...

    @property
    def shape(self) -> AttentionPackedShape:
        """Geometry (heads, depth, segments) read on the pack's own device."""
        ...

    @property
    def dtype(self) -> _PlainTypeName:
        """Data type of the packed KV-cache."""
        ...

    @property
    def nbytes(self) -> int:
        """Size of the packed buffer in bytes."""
        ...

    @classmethod
    def pack_size(
        cls,
        key_value_head_count: int,
        depth: int,
        tokens: int,
        segments: int,
        /,
        dtype: _IntegralTypeName | _FloatTypeName | _MiniFloatType,
        capabilities: Capability | int | None = None,
    ) -> int:
        """Return packed buffer size in bytes for given dimensions, dtype and capabilities, GPU ones included."""
        ...

    def __repr__(self) -> str:
        """Return a string representation."""
        ...

# endregion Forward Declarations and Shared Types

# region Capabilities

class Capability(IntFlag):
    """CPU SIMD capabilities, one bit each, as the `capabilities_*` functions report and set them."""

    SERIAL = ...
    """Serial code without SIMD, available on every CPU."""
    NEON = ...
    """Arm NEON, the AArch64 Advanced SIMD baseline."""
    NEONHALF = ...
    """NEON with half-precision arithmetic, FEAT_FP16."""
    NEONBFDOT = ...
    """NEON with BFloat16 dot products, FEAT_BF16."""
    NEONFHM = ...
    """NEON with half-precision multiply-accumulate into single precision, FEAT_FHM."""
    NEONSDOT = ...
    """NEON with 8-bit integer dot products, FEAT_DotProd."""
    NEONFP8 = ...
    """NEON with FP8 dot products, FEAT_FP8DOT4."""
    SVE = ...
    """Arm Scalable Vector Extension."""
    SVEHALF = ...
    """SVE with half-precision arithmetic."""
    SVESDOT = ...
    """SVE with 8-bit integer matrix multiplies, FEAT_I8MM."""
    SVEBFDOT = ...
    """SVE with BFloat16 dot products."""
    SVE2 = ...
    """Arm SVE2."""
    SME = ...
    """Arm Scalable Matrix Extension."""
    SMEF64 = ...
    """SME with double-precision outer products, FEAT_SME_F64F64."""
    SMEBI32 = ...
    """SME with binary outer products into 32-bit integers, SME_BI32I32."""
    HASWELL = ...
    """x86 AVX2, FMA, F16C, BMI1 and BMI2, as on Intel Haswell."""
    ALDER = ...
    """`HASWELL` plus AVX-VNNI, as on Intel Alder Lake."""
    SIERRA = ...
    """`ALDER` plus AVX-VNNI-INT8, as on Intel Sierra Forest."""
    SKYLAKE = ...
    """`HASWELL` plus AVX-512 F, DQ, BW and VL, as on Intel Skylake-X."""
    ICELAKE = ...
    """`SKYLAKE` plus AVX-512 VNNI, IFMA, BITALG, VBMI, VBMI2 and VPOPCNTDQ, as on Ice Lake."""
    GENOA = ...
    """`SKYLAKE` plus AVX-512 BF16 and VNNI, as on AMD Genoa."""
    TURIN = ...
    """`GENOA` plus AVX-512 VBMI2 and VP2INTERSECT, as on AMD Turin."""
    SAPPHIRE = ...
    """`SKYLAKE` plus AVX-512 FP16, as on Intel Sapphire Rapids."""
    DIAMOND = ...
    """`SAPPHIRE` plus AVX10.2, as on Intel Diamond Rapids."""
    SAPPHIREAMX = ...
    """`SAPPHIRE` and `GENOA` plus AMX tiles with BF16 and INT8, as on Intel Sapphire Rapids."""
    GRANITEAMX = ...
    """`SAPPHIREAMX` plus AMX-FP16, as on Intel Granite Rapids."""
    DIAMONDAMX = ...
    """`SAPPHIREAMX` plus AMX-FP8 and AMX-AVX512, as on Intel Diamond Rapids."""
    RVV = ...
    """RISC-V Vector extension."""
    RVVBF16 = ...
    """RVV with BFloat16 widening multiply-accumulate, Zvfbfwma."""
    RVVHALF = ...
    """RVV with half-precision arithmetic, Zvfh."""
    RVVBB = ...
    """RVV with basic bit manipulation, Zvbb."""
    V128 = ...
    """WebAssembly 128-bit SIMD."""
    V128RELAXED = ...
    """WebAssembly Relaxed SIMD."""
    POWERVSX = ...
    """IBM Power VSX at ISA 3.0, as on POWER9."""
    LOONGSONASX = ...
    """LoongArch LASX 256-bit SIMD."""
    POWERMMA = ...
    """IBM Power VSX plus the ISA 3.1 Matrix-Multiply Assist, as on POWER10."""

class MissingKernelError(LookupError):
    """Raised when no kernel serves the call under the capabilities it may use.

    A build without multiversioning keeps only its best kernel for each entry, so a narrower
    mask may find none.
    Derives from `LookupError`, as the kernel lookup came back empty.

    Example:
      >>> issubclass(nk.MissingKernelError, LookupError)
      True
    """

class _Dispatch(TypedDict, total=False):
    """Keywords every function that runs kernels accepts, after its own."""

    capabilities: Capability | int | None
    """Capabilities to run within, every CPU one by default.

    A GPU mask runs a function with GPU kernels on that GPU, which needs `out=` there, and a function without
    them keeps its CPU bits. Dots, attention and MaxSim packs have a layout per tier, so packing them and the
    functions over them raise ValueError for a mask selecting another pack kernel than the pack's device does.
    """
    stream: Stream | int | None
    """A `Stream`, or a GPU stream pointer, left None on the CPU."""

class Stream:
    """A stream on one device, freed with this object once its work is done, for every `stream=`."""

    @classmethod
    def cuda(cls, ordinal: int, /) -> Stream:
        """A new stream on the CUDA device `ordinal`."""
        ...

    @classmethod
    def rocm(cls, ordinal: int, /) -> Stream:
        """A new stream on the ROCm device `ordinal`."""
        ...

    @classmethod
    def metal(cls, ordinal: int, /) -> Stream:
        """A new stream on the Metal device `ordinal`."""
        ...

# Capabilities of the CPU and each GPU, and GPU streams, the only calls taking a device ordinal.
capabilities_detected_cpu: Capability
"""What this CPU can execute, whether or not its kernels were compiled in."""

capabilities_compiled_cpu: Capability
"""What this binary holds CPU kernels for, whether or not this CPU runs them."""

capabilities_enabled_cpu: Capability
"""What CPU kernels run within: both of the above, settled as the library loads."""

def configure_thread_cpu(capabilities: Capability, /) -> None:
    """Prepare the calling thread for the CPU kernels of `capabilities`."""
    ...

def count_devices_cuda() -> int:
    """How many CUDA devices this process sees, zero without the runtime or its kernels."""
    ...

def capabilities_detected_cuda(ordinal: int, /) -> Capability:
    """What CUDA device `ordinal` can execute, raising ValueError past the last one."""
    ...

def capabilities_compiled_cuda(ordinal: int, /) -> Capability:
    """What this binary holds CUDA code for that device `ordinal` runs, raising ValueError past the last one."""
    ...

def capabilities_enabled_cuda(ordinal: int, /) -> Capability:
    """The mask CUDA device `ordinal` dispatches with, raising ValueError past the last one."""
    ...

def stream_init_cuda(ordinal: int, /) -> int:
    """A new `cudaStream_t` on CUDA device `ordinal` as an integer, raising ValueError past the last one."""
    ...

def stream_free_cuda(stream: int, /) -> None:
    """Free a stream `stream_init_cuda` made, once `synchronize` joined its work."""
    ...

def count_devices_rocm() -> int:
    """How many ROCm devices this process sees, zero without the runtime or its kernels."""
    ...

def capabilities_detected_rocm(ordinal: int, /) -> Capability:
    """What ROCm device `ordinal` can execute, raising ValueError past the last one."""
    ...

def capabilities_compiled_rocm(ordinal: int, /) -> Capability:
    """What this binary holds ROCm code for that device `ordinal` runs, raising ValueError past the last one."""
    ...

def capabilities_enabled_rocm(ordinal: int, /) -> Capability:
    """The mask ROCm device `ordinal` dispatches with, raising ValueError past the last one."""
    ...

def stream_init_rocm(ordinal: int, /) -> int:
    """A new `hipStream_t` on ROCm device `ordinal` as an integer, raising ValueError past the last one."""
    ...

def stream_free_rocm(stream: int, /) -> None:
    """Free a stream `stream_init_rocm` made, once `synchronize` joined its work."""
    ...

def count_devices_metal() -> int:
    """How many Metal devices this process sees, zero without the runtime or its kernels."""
    ...

def capabilities_detected_metal(ordinal: int, /) -> Capability:
    """What Metal device `ordinal` can execute, raising ValueError past the last one."""
    ...

def capabilities_compiled_metal(ordinal: int, /) -> Capability:
    """What this binary holds Metal code for that device `ordinal` runs, raising ValueError past the last one."""
    ...

def capabilities_enabled_metal(ordinal: int, /) -> Capability:
    """The mask Metal device `ordinal` dispatches with, raising ValueError past the last one."""
    ...

def stream_init_metal(ordinal: int, /) -> int:
    """A new `id<MTLCommandQueue>` on Metal device `ordinal` as an integer, raising ValueError past the last one."""
    ...

def stream_free_metal(stream: int, /) -> None:
    """Free a stream `stream_init_metal` made, once `synchronize` joined its work."""
    ...

def synchronize(capabilities: Capability | int, stream: Stream | int | None = None) -> None:
    """Wait for everything queued on `stream` of the device `capabilities` describes, None for its default."""
    ...

# Kernel pointer accessors, to the CPU's enabled capabilities.
# Each takes a trailing `nk_stream_t stream`, null on the CPU, and returns an `nk_status_t`.
def pointer_to_euclidean(dtype: _IntegralTypeName | _FloatTypeName | _MiniFloatType, /) -> int:
    """Return the address of the `euclidean` kernel for `dtype`, as an integer."""
    ...

def pointer_to_sqeuclidean(dtype: _IntegralTypeName | _FloatTypeName | _MiniFloatType, /) -> int:
    """Return the address of the `sqeuclidean` kernel for `dtype`, as an integer."""
    ...

def pointer_to_angular(dtype: _IntegralTypeName | _FloatTypeName | _MiniFloatType, /) -> int:
    """Return the address of the `angular` kernel for `dtype`, as an integer."""
    ...

def pointer_to_inner(dtype: _FloatTypeName | _ComplexTypeName | _MiniFloatType, /) -> int:
    """Return the address of the `inner` kernel for `dtype`, as an integer."""
    ...

def pointer_to_dot(dtype: _FloatTypeName | _ComplexTypeName | _MiniFloatType, /) -> int:
    """Return the address of the `dot` kernel for `dtype`, as an integer."""
    ...

def pointer_to_vdot(dtype: _FloatTypeName | _ComplexTypeName | _MiniFloatType, /) -> int:
    """Return the address of the `vdot` kernel for `dtype`, as an integer."""
    ...

def pointer_to_jensenshannon(dtype: _FloatTypeName | _MiniFloatType, /) -> int:
    """Return the address of the `jensenshannon` kernel for `dtype`, as an integer."""
    ...

def pointer_to_kullbackleibler(dtype: _FloatTypeName | _MiniFloatType, /) -> int:
    """Return the address of the `kullbackleibler` kernel for `dtype`, as an integer."""
    ...

# endregion Capabilities

# region Pairwise Distances

def cdist(
    a: _PlainTensorLike,
    b: _PlainTensorLike,
    /,
    metric: _MetricName = "euclidean",
    *,
    threads: int = 1,
    dtype: _PlainDTypeLike | None = None,
    out: _PlainTensorLike | None = None,
    out_dtype: _FloatTypeName | _ComplexTypeName | _MiniFloatType | None = None,
    **dispatch: Unpack[_Dispatch],
) -> float | complex | Tensor | None:
    """Compute distances between every row of `a` and every row of `b`.

    Similar to `scipy.spatial.distance.cdist`. Two vectors give a scalar. Matrices give a
    [rows,columns] Tensor with a row per row of `a` and a column per row of `b`, or fill `out` and
    return None. GPU tensors raise BufferError; pack `b` with dots_pack() and call the `_packed`
    functions instead.

    Args:
      a: First vector or matrix.
      b: Second vector or matrix, of the dtype of `a`.
      metric: Name of the distance, 'euclidean' by default.
      threads: Worker threads.
      dtype: Input dtype to read both buffers as, overriding the one they report.
      out: Output matrix for the distances.
      out_dtype: Result dtype, by default that of `out`, else float64, complex128 for complex input.
    """
    ...

# endregion Pairwise Distances

# region Vector Dot Products
# Vector-vector dot products for real and complex numbers.

@overload
def inner(
    a: _BlockScaledTensorLike,
    b: _BlockScaledTensorLike,
    /,
    dtype: _BlockScaledDTypeLike | None = None,
    *,
    out: _PlainTensorLike | None = None,
    out_dtype: _FloatTypeName | _MiniFloatType | None = None,
    **dispatch: Unpack[_Dispatch],
) -> float | Tensor | None: ...
@overload
def inner(
    a: _PlainTensorLike,
    b: _PlainTensorLike,
    /,
    dtype: _PlainDTypeLike | None = None,
    *,
    out: _PlainTensorLike | None = None,
    out_dtype: _FloatTypeName | _ComplexTypeName | _MiniFloatType | None = None,
    **dispatch: Unpack[_Dispatch],
) -> float | complex | Tensor | None:
    """Compute the inner product of two real or complex vectors.

    Similar to `numpy.inner`. Two vectors give a scalar. Matrices pair row i of `a` with row i of
    `b`, a single row pairing with every row of the other, into a new Tensor of one result per pair,
    or into `out`, returning None.

    Args:
      a: First real or complex vector or matrix, plain or block-scaled.
      b: Second real or complex vector or matrix, of the dtype of `a`.
      dtype: Input dtype to read both buffers as, overriding the one they report.
      out: Output vector for the results.
      out_dtype: Result dtype, by default that of `out`, else float64, complex128 for complex input.
    """
    ...

@overload
def dot(
    a: _BlockScaledTensorLike,
    b: _BlockScaledTensorLike,
    /,
    dtype: _BlockScaledDTypeLike | None = None,
    *,
    out: _PlainTensorLike | None = None,
    out_dtype: _FloatTypeName | _MiniFloatType | None = None,
    **dispatch: Unpack[_Dispatch],
) -> float | Tensor | None: ...
@overload
def dot(
    a: _PlainTensorLike,
    b: _PlainTensorLike,
    /,
    dtype: _PlainDTypeLike | None = None,
    *,
    out: _PlainTensorLike | None = None,
    out_dtype: _FloatTypeName | _ComplexTypeName | _MiniFloatType | None = None,
    **dispatch: Unpack[_Dispatch],
) -> float | complex | Tensor | None:
    """Compute the dot product of two real or complex vectors.

    Similar to `numpy.dot`. Two vectors give a scalar. Matrices pair row i of `a` with row i of `b`,
    a single row pairing with every row of the other, into a new Tensor of one result per pair, or
    into `out`, returning None.

    Args:
      a: First real or complex vector or matrix, plain or block-scaled.
      b: Second real or complex vector or matrix, of the dtype of `a`.
      dtype: Input dtype to read both buffers as, overriding the one they report.
      out: Output vector for the results.
      out_dtype: Result dtype, by default that of `out`, else float64, complex128 for complex input.
    """
    ...

def vdot(
    a: _PlainTensorLike,
    b: _PlainTensorLike,
    /,
    dtype: _ComplexTypeName | _MiniFloatType | None = None,
    *,
    out: _PlainTensorLike | None = None,
    out_dtype: _ComplexTypeName | _MiniFloatType | None = None,
    **dispatch: Unpack[_Dispatch],
) -> complex | Tensor | None:
    """Compute the dot product of two complex vectors, conjugating the first.

    Similar to `numpy.vdot`. Two vectors give a scalar. Matrices pair row i of `a` with row i of
    `b`, a single row pairing with every row of the other, into a new Tensor of one result per pair,
    or into `out`, returning None.

    Args:
      a: First complex vector or matrix.
      b: Second complex vector or matrix, of the dtype of `a`.
      dtype: Input dtype to read both buffers as, overriding the one they report.
      out: Output vector for the results.
      out_dtype: Result dtype, by default that of `out`, else complex128.
    """
    ...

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
    out: _PlainTensorLike | None = None,
    out_dtype: _FloatTypeName | _MiniFloatType | None = None,
    **dispatch: Unpack[_Dispatch],
) -> float | Tensor | None: ...
@overload
def sqeuclidean(
    a: _PlainTensorLike,
    b: _PlainTensorLike,
    /,
    dtype: _PlainDTypeLike | None = None,
    *,
    out: _PlainTensorLike | None = None,
    out_dtype: _FloatTypeName | _MiniFloatType | None = None,
    **dispatch: Unpack[_Dispatch],
) -> float | Tensor | None:
    """Compute the squared Euclidean distance between two vectors.

    Similar to `scipy.spatial.distance.sqeuclidean`. Two vectors give a scalar. Matrices pair row i
    of `a` with row i of `b`, a single row pairing with every row of the other, into a new Tensor of
    one result per pair, or into `out`, returning None.

    Args:
      a: First real or integer vector or matrix, plain or block-scaled.
      b: Second real or integer vector or matrix, of the dtype of `a`.
      dtype: Input dtype to read both buffers as, overriding the one they report.
      out: Output vector for the results.
      out_dtype: Result dtype, by default that of `out`, else float64.
    """
    ...

@overload
def angular(
    a: _BlockScaledTensorLike,
    b: _BlockScaledTensorLike,
    /,
    dtype: _BlockScaledDTypeLike | None = None,
    *,
    out: _PlainTensorLike | None = None,
    out_dtype: _FloatTypeName | _MiniFloatType | None = None,
    **dispatch: Unpack[_Dispatch],
) -> float | Tensor | None: ...
@overload
def angular(
    a: _PlainTensorLike,
    b: _PlainTensorLike,
    /,
    dtype: _PlainDTypeLike | None = None,
    *,
    out: _PlainTensorLike | None = None,
    out_dtype: _FloatTypeName | _MiniFloatType | None = None,
    **dispatch: Unpack[_Dispatch],
) -> float | Tensor | None:
    """Compute the angular distance, also known as cosine distance, between two vectors.

    Similar to `scipy.spatial.distance.cosine`. Two vectors give a scalar. Matrices pair row i of
    `a` with row i of `b`, a single row pairing with every row of the other, into a new Tensor of
    one result per pair, or into `out`, returning None.

    Args:
      a: First real or integer vector or matrix, plain or block-scaled.
      b: Second real or integer vector or matrix, of the dtype of `a`.
      dtype: Input dtype to read both buffers as, overriding the one they report.
      out: Output vector for the results.
      out_dtype: Result dtype, by default that of `out`, else float64.
    """
    ...

@overload
def euclidean(
    a: _BlockScaledTensorLike,
    b: _BlockScaledTensorLike,
    /,
    dtype: _BlockScaledDTypeLike | None = None,
    *,
    out: _PlainTensorLike | None = None,
    out_dtype: _FloatTypeName | _MiniFloatType | None = None,
    **dispatch: Unpack[_Dispatch],
) -> float | Tensor | None: ...
@overload
def euclidean(
    a: _PlainTensorLike,
    b: _PlainTensorLike,
    /,
    dtype: _PlainDTypeLike | None = None,
    *,
    out: _PlainTensorLike | None = None,
    out_dtype: _FloatTypeName | _MiniFloatType | None = None,
    **dispatch: Unpack[_Dispatch],
) -> float | Tensor | None:
    """Compute the Euclidean distance between two vectors.

    Similar to `scipy.spatial.distance.euclidean`. Two vectors give a scalar. Matrices pair row i of
    `a` with row i of `b`, a single row pairing with every row of the other, into a new Tensor of
    one result per pair, or into `out`, returning None.

    Args:
      a: First real or integer vector or matrix, plain or block-scaled.
      b: Second real or integer vector or matrix, of the dtype of `a`.
      dtype: Input dtype to read both buffers as, overriding the one they report.
      out: Output vector for the results.
      out_dtype: Result dtype, by default that of `out`, else float64.
    """
    ...

# endregion Spatial Distance Metrics

# region Binary Similarity
# Vector-vector similarity functions for binary vectors.

def hamming(
    a: _PlainTensorLike,
    b: _PlainTensorLike,
    /,
    dtype: _IntegralTypeName | _MiniFloatType | None = None,
    *,
    out: _PlainTensorLike | None = None,
    out_dtype: _FloatTypeName | _MiniFloatType | None = None,
    **dispatch: Unpack[_Dispatch],
) -> float | Tensor | None:
    """Compute the Hamming distance between two binary vectors.

    Similar to `scipy.spatial.distance.hamming`. Two vectors give a scalar. Matrices pair row i of
    `a` with row i of `b`, a single row pairing with every row of the other, into a new Tensor of
    one result per pair, or into `out`, returning None.

    Args:
      a: First binary vector or matrix.
      b: Second binary vector or matrix, of the dtype of `a`.
      dtype: Input dtype to read both buffers as, overriding the one they report.
      out: Output vector for the results.
      out_dtype: Result dtype, by default that of `out`, else float64.
    """
    ...

def jaccard(
    a: _PlainTensorLike,
    b: _PlainTensorLike,
    /,
    dtype: _IntegralTypeName | _MiniFloatType | None = None,
    *,
    out: _PlainTensorLike | None = None,
    out_dtype: _FloatTypeName | _MiniFloatType | None = None,
    **dispatch: Unpack[_Dispatch],
) -> float | Tensor | None:
    """Compute the Jaccard distance, the bitwise Tanimoto metric, between two binary vectors.

    Similar to `scipy.spatial.distance.jaccard`. Two vectors give a scalar. Matrices pair row i of
    `a` with row i of `b`, a single row pairing with every row of the other, into a new Tensor of
    one result per pair, or into `out`, returning None.

    Args:
      a: First binary vector or matrix.
      b: Second binary vector or matrix, of the dtype of `a`.
      dtype: Input dtype to read both buffers as, overriding the one they report.
      out: Output vector for the results.
      out_dtype: Result dtype, by default that of `out`, else float64.
    """
    ...

# endregion Binary Similarity

# region Probability Distances
# Vector-vector similarity between probability distributions.

def jensenshannon(
    a: _PlainTensorLike,
    b: _PlainTensorLike,
    /,
    dtype: _FloatTypeName | _MiniFloatType | None = None,
    *,
    out: _PlainTensorLike | None = None,
    out_dtype: _FloatTypeName | _MiniFloatType | None = None,
    **dispatch: Unpack[_Dispatch],
) -> float | Tensor | None:
    """Compute the Jensen-Shannon distance between two probability distributions.

    Similar to `scipy.spatial.distance.jensenshannon`. Two vectors give a scalar. Matrices pair row
    i of `a` with row i of `b`, a single row pairing with every row of the other, into a new Tensor
    of one result per pair, or into `out`, returning None.

    Args:
      a: First probability vector or matrix.
      b: Second probability vector or matrix, of the dtype of `a`.
      dtype: Input dtype to read both buffers as, overriding the one they report.
      out: Output vector for the results.
      out_dtype: Result dtype, by default that of `out`, else float64.
    """
    ...

def jsd(
    a: _PlainTensorLike,
    b: _PlainTensorLike,
    /,
    dtype: _FloatTypeName | _MiniFloatType | None = None,
    *,
    out: _PlainTensorLike | None = None,
    out_dtype: _FloatTypeName | _MiniFloatType | None = None,
    **dispatch: Unpack[_Dispatch],
) -> float | Tensor | None:
    """Alias of `jensenshannon`."""
    ...

def kullbackleibler(
    a: _PlainTensorLike,
    b: _PlainTensorLike,
    /,
    dtype: _FloatTypeName | _MiniFloatType | None = None,
    *,
    out: _PlainTensorLike | None = None,
    out_dtype: _FloatTypeName | _MiniFloatType | None = None,
    **dispatch: Unpack[_Dispatch],
) -> float | Tensor | None:
    """Compute the Kullback-Leibler divergence between two probability distributions.

    Similar to `scipy.special.kl_div`. Two vectors give a scalar. Matrices pair row i of `a` with
    row i of `b`, a single row pairing with every row of the other, into a new Tensor of one result
    per pair, or into `out`, returning None.

    Args:
      a: First probability vector or matrix.
      b: Second probability vector or matrix, of the dtype of `a`.
      dtype: Input dtype to read both buffers as, overriding the one they report.
      out: Output vector for the results.
      out_dtype: Result dtype, by default that of `out`, else float64.
    """
    ...

def kld(
    a: _PlainTensorLike,
    b: _PlainTensorLike,
    /,
    dtype: _FloatTypeName | _MiniFloatType | None = None,
    *,
    out: _PlainTensorLike | None = None,
    out_dtype: _FloatTypeName | _MiniFloatType | None = None,
    **dispatch: Unpack[_Dispatch],
) -> float | Tensor | None:
    """Alias of `kullbackleibler`."""
    ...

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
) -> float | complex:
    """Compute the bilinear form aᵀ × M × b of two vectors under a metric tensor M.

    Like `numpy.dot(a, metric_tensor @ b)`, this returns a complex number for complex inputs
    and does not conjugate the first vector.

    Args:
      a: First contiguous vector of length d.
      b: Second contiguous vector of length d.
      metric_tensor: C-contiguous [d,d] matrix M defining the bilinear form.
      dtype: Interpret all three buffers as this dtype without changing element size.
    """
    ...

def mahalanobis(
    a: _PlainTensorLike,
    b: _PlainTensorLike,
    inverse_covariance: _PlainTensorLike,
    /,
    dtype: _FloatTypeName | _MiniFloatType | None = None,
    **dispatch: Unpack[_Dispatch],
) -> float:
    """Compute the Mahalanobis distance between two vectors given an inverse covariance matrix.

    Similar to `scipy.spatial.distance.mahalanobis`.

    Args:
      a: First contiguous vector of length d.
      b: Second contiguous vector of length d.
      inverse_covariance: C-contiguous [d,d] inverse covariance matrix.
      dtype: Interpret all three buffers as this dtype without changing element size.
    """
    ...

# endregion Curved Space Metrics

# region Geospatial

# Squared distances between every row and every column point in 3D, exact on int32 whenever every
# axis difference fits 32 bits, as Earth-fixed centimetres below 4,359 km of altitude do.
def sqeuclideans3d(
    a: _PlainTensorLike, b: _PlainTensorLike, /, *, threads: int = 1, **dispatch: Unpack[_Dispatch]
) -> Tensor:
    """Compute [rows,columns] squared distances of [rows,3] and [columns,3] points, both int32 or both float64."""
    ...

class HaversinesPackedMatrix:
    """Points packed by haversines_pack() as unit vectors on the mean sphere.

    The kernels read the point count from a header ahead of the planar arrays, so the only view is
    the whole pack, and a key selecting fewer points raises ValueError.
    """

    @property
    def shape(self) -> GeospatialPackedShape:
        """Dimensions (points,) read on the pack's own device."""
        ...

    @property
    def nbytes(self) -> int:
        """Size of the pack in bytes."""
        ...

    @classmethod
    def pack_size(cls, points: int, /, *, capabilities: Capability | int | None = None) -> int:
        """Return the bytes a pack of the given number of points takes for `capabilities`."""
        ...

    def copy(self, capabilities: Capability | int, *, stream: Stream | int | None = None) -> HaversinesPackedMatrix:
        """Copy the pack into the unified memory of `capabilities`, for GPU haversines_packed() calls."""
        ...

    def __len__(self) -> int:
        """Return the number of packed points."""
        ...

    def __repr__(self) -> str:
        """Return a string representation."""
        ...

class VincentysPackedMatrix:
    """Points packed by vincentys_pack() as longitudes and reduced latitudes on the WGS-84 ellipsoid.

    The kernels read the point count from a header ahead of the planar arrays, so the only view is
    the whole pack, and a key selecting fewer points raises ValueError.
    """

    @property
    def shape(self) -> GeospatialPackedShape:
        """Dimensions (points,) read on the pack's own device."""
        ...

    @property
    def nbytes(self) -> int:
        """Size of the pack in bytes."""
        ...

    @classmethod
    def pack_size(cls, points: int, /, *, capabilities: Capability | int | None = None) -> int:
        """Return the bytes a pack of the given number of points takes for `capabilities`."""
        ...

    def copy(self, capabilities: Capability | int, *, stream: Stream | int | None = None) -> VincentysPackedMatrix:
        """Copy the pack into the unified memory of `capabilities`, for GPU vincentys_packed() calls."""
        ...

    def __len__(self) -> int:
        """Return the number of packed points."""
        ...

    def __repr__(self) -> str:
        """Return a string representation."""
        ...

# Pack [points] latitudes and longitudes in radians, cast to float64, in the same layout on every
# machine.
def haversines_pack(
    latitudes: _PlainTensorLike, longitudes: _PlainTensorLike, /, **dispatch: Unpack[_Dispatch]
) -> HaversinesPackedMatrix:
    """Pack every point as a unit vector on the mean sphere, for haversines_packed().

    On a GPU, the contiguous float64 points live in memory the device reaches, and the pack lands in
    unified memory of its own, as copy() places one.
    """
    ...

def vincentys_pack(
    latitudes: _PlainTensorLike, longitudes: _PlainTensorLike, /, **dispatch: Unpack[_Dispatch]
) -> VincentysPackedMatrix:
    """Pack every point as its longitude and reduced latitude on the WGS-84 ellipsoid, for vincentys_packed().

    On a GPU, the points and the pack live as in haversines_pack().
    """
    ...

# The many-to-many geodesics return [rows,columns] float64 distances in metres.
def haversines_packed(
    a: HaversinesPackedMatrix,
    b: HaversinesPackedMatrix,
    /,
    *,
    out: _PlainTensorLike | None = None,
    **dispatch: Unpack[_Dispatch],
) -> Tensor:
    """Compute great-circle distances on the sphere of the IUGG mean Earth radius, 6,371,008.8 m.

    Packs copied to a GPU by copy() run there under that GPU's `capabilities=`, into `out=`, which the call returns
    before the kernel finishes.
    """
    ...

def vincentys_packed(
    a: VincentysPackedMatrix,
    b: VincentysPackedMatrix,
    /,
    *,
    out: _PlainTensorLike | None = None,
    **dispatch: Unpack[_Dispatch],
) -> Tensor:
    """Compute geodesic distances on the WGS-84 ellipsoid with Vincenty's inverse formula.

    Packs copied to a GPU by copy() run there under that GPU's `capabilities=`, into `out=`, which the call returns
    before the kernel finishes.
    """
    ...

# endregion Geospatial

# region Sparse Similarity
# Vector-vector similarity between sparse vectors.

def intersect(a: _PlainTensorLike, b: _PlainTensorLike, /, **dispatch: Unpack[_Dispatch]) -> int:
    """Count the elements two sorted integer arrays share.

    Similar to `numpy.intersect1d`, returning the size of the intersection rather than its elements.
    """
    ...

def sparse_dot(
    a_indices: _PlainTensorLike,
    a_values: _PlainTensorLike,
    b_indices: _PlainTensorLike,
    b_values: _PlainTensorLike,
    /,
    **dispatch: Unpack[_Dispatch],
) -> float:
    """Compute the weighted dot product of two sparse vectors over their shared indices.

    Args:
      a_indices: First sorted index array, uint16 or uint32.
      a_values: Weights of `a_indices`, bfloat16 or float32.
      b_indices: Second sorted index array, of the dtype of `a_indices`.
      b_values: Weights of `b_indices`, of the dtype of `a_values`.
    """
    ...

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
) -> Tensor:
    """Create a zero-copy Tensor view over memory at a raw address.

    Args:
      address: Integer address of the data buffer.
      shape: Shape of the view, an int or a tuple of ints.
      dtype: Element dtype, like 'float32' or 'bf16'.
      strides: Byte strides, C-contiguous when None.
      owner: Object the view keeps alive, so the memory it owns is not collected.
    """
    ...

def from_dlpack(obj: Any, /) -> Tensor:
    """Zero-copy import a tensor from any DLPack-compatible producer.

    Accepts a PyCapsule named 'dltensor' or 'dltensor_versioned', or any object
    with a ``__dlpack__`` method (e.g. ``torch.Tensor``, ``numpy.ndarray``,
    ``jax.Array``). Only CPU tensors are supported.
    """
    ...

def empty(
    shape: int | tuple[int, ...],
    /,
    *,
    dtype: _PlainDTypeLike = "float32",
    capabilities: Capability | int | None = None,
    memory: MemoryKind | None = MemoryKind.PINNED,
    stream: Stream | int | None = None,
) -> Tensor:
    """Create an uninitialized Tensor of the given shape and dtype.

    A GPU mask in `capabilities` allocates it in the `memory` of that GPU, as `Tensor.copy` does, on the device
    `stream` names. `DEVICE` memory of CUDA and ROCm needs a `Stream`.
    """
    ...

def zeros(
    shape: int | tuple[int, ...],
    /,
    *,
    dtype: _PlainDTypeLike = "float32",
    capabilities: Capability | int | None = None,
    memory: MemoryKind | None = MemoryKind.PINNED,
    stream: Stream | int | None = None,
) -> Tensor:
    """Create a Tensor of the given shape and dtype filled with zeros.

    `capabilities` places it as in `empty`, but the CPU writes the values, so `DEVICE` memory of CUDA and
    ROCm raises BufferError.
    """
    ...

def ones(
    shape: int | tuple[int, ...],
    /,
    *,
    dtype: _PlainDTypeLike = "float32",
    capabilities: Capability | int | None = None,
    memory: MemoryKind | None = MemoryKind.PINNED,
    stream: Stream | int | None = None,
) -> Tensor:
    """Create a Tensor of the given shape and dtype filled with ones.

    `capabilities` places it as in `empty`, but the CPU writes the values, so `DEVICE` memory of CUDA and
    ROCm raises BufferError.
    """
    ...

def full(
    shape: int | tuple[int, ...],
    fill_value: int | float,
    /,
    *,
    dtype: _PlainDTypeLike = "float32",
    capabilities: Capability | int | None = None,
    memory: MemoryKind | None = MemoryKind.PINNED,
    stream: Stream | int | None = None,
) -> Tensor:
    """Create a Tensor of the given shape and dtype filled with `fill_value`.

    `capabilities` places it as in `empty`, but the CPU writes the values, so `DEVICE` memory of CUDA and
    ROCm raises BufferError.
    """
    ...

def iota(
    shape: int | tuple[int, ...],
    /,
    seed: int | float = 0,
    *,
    dtype: _PlainDTypeLike = "float32",
) -> Tensor:
    """Tensor filled with ``seed, seed+1, seed+2, ...`` reshaped to ``shape``."""
    ...

def diagonal(
    n: int,
    /,
    seed: int | float = 1,
    *,
    dtype: _PlainDTypeLike = "float32",
) -> Tensor:
    """Square ``n x n`` tensor with ``seed`` on the main diagonal and zeros elsewhere."""
    ...

def hash(
    shape: int | tuple[int, ...],
    /,
    seed: int = 0,
    *,
    dtype: _PlainDTypeLike = "float32",
) -> Tensor:
    """Tensor filled with deterministic pseudo-random bits (shape, dtype, seed → reproducible bytes)."""
    ...

def astype(
    a: _PlainTensorLike,
    dtype: _PlainDTypeLike,
    /,
    *,
    out: _PlainTensorLike | None = None,
    **dispatch: Unpack[_Dispatch],
) -> Tensor:
    """Cast an N-D buffer to ``dtype`` without first copying it into a Tensor.

    A supplied ``out`` must be writable, C-contiguous, have the exact input
    shape and requested dtype, and must not overlap ``a``. Returns ``out`` when
    provided, otherwise a new Tensor.

    On a GPU, `out=` is required and `a` is C-contiguous.
    """
    ...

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
) -> tuple[float | int, float | int] | tuple[Tensor, Tensor]:
    """Return the sum and the sum of squares, or per-slice pairs along one or more axes.

    Args:
      a: Input Tensor, NumPy array or any buffer-protocol object.
      axis: Axis or axes to reduce along, or None to reduce every element to a pair of scalars.
      keepdims: Keep each reduced axis as a size-1 dimension.
      out: Preallocated pair of Tensors for the sums and the sums of squares.
      dtype: Input dtype to read `a` as, overriding the one it reports.

    On a GPU, `a` is a C-contiguous Tensor reduced whole, into `out=` of two 0-D Tensors there.
    """
    ...

def minmax(
    a: _PlainTensorLike,
    /,
    axis: int | tuple[int, ...] | None = None,
    *,
    keepdims: bool = False,
    out: tuple[Tensor, Tensor, Tensor, Tensor] | None = None,
    dtype: _FloatTypeName | _IntegralTypeName | _MiniFloatType | None = None,
    **dispatch: Unpack[_Dispatch],
) -> tuple[float, int, float, int] | tuple[Tensor, Tensor, Tensor, Tensor] | None:
    """Find the smallest and largest elements with their indices, or per-slice ones along axes.

    Returns `(min_value, min_index, max_value, max_index)`, or None when every element is NaN.
    With an axis, returns four Tensors whose `uint64` indices count within each slice, and an
    all-NaN slice reports `2**64 - 1` as both indices.

    Args:
      a: Input Tensor, NumPy array or any buffer-protocol object.
      axis: Axis or axes to reduce along, or None to reduce every element to four scalars.
      keepdims: Keep each reduced axis as a size-1 dimension.
      out: Preallocated four Tensors for the minimums, their indices, the maximums and theirs.
      dtype: Input dtype to read `a` as, overriding the one it reports.

    On a GPU, `a` is a C-contiguous Tensor reduced whole, into `out=` of four 0-D Tensors there,
    where an all-NaN input reports `2**64 - 1` as both indices.
    """
    ...

def sum(
    a: _PlainTensorLike,
    /,
    axis: int | tuple[int, ...] | None = None,
    *,
    keepdims: bool = False,
    out: Tensor | None = None,
    dtype: _FloatTypeName | _IntegralTypeName | _MiniFloatType | None = None,
    **dispatch: Unpack[_Dispatch],
) -> float | int | Tensor:
    """Return the sum of all elements, or per-slice sums along one or more axes.

    Args:
      a: Input Tensor, NumPy array or any buffer-protocol object.
      axis: Axis or axes to reduce along, or None to reduce every element to a scalar.
      keepdims: Keep each reduced axis as a size-1 dimension.
      out: Preallocated output Tensor for the result.
      dtype: Input dtype to read `a` as, overriding the one it reports.
    """
    ...

def norm(
    a: _PlainTensorLike,
    /,
    axis: int | tuple[int, ...] | None = None,
    *,
    keepdims: bool = False,
    out: Tensor | None = None,
    dtype: _FloatTypeName | _IntegralTypeName | _MiniFloatType | None = None,
    **dispatch: Unpack[_Dispatch],
) -> float | Tensor:
    """Return the L2 norm of all elements, or per-slice norms along one or more axes.

    Args:
      a: Input Tensor, NumPy array or any buffer-protocol object.
      axis: Axis or axes to reduce along, or None to reduce every element to a scalar.
      keepdims: Keep each reduced axis as a size-1 dimension.
      out: Preallocated output Tensor for the result.
      dtype: Input dtype to read `a` as, overriding the one it reports.
    """
    ...

def min(
    a: _PlainTensorLike,
    /,
    axis: int | tuple[int, ...] | None = None,
    *,
    keepdims: bool = False,
    out: Tensor | None = None,
    dtype: _FloatTypeName | _IntegralTypeName | _MiniFloatType | None = None,
    **dispatch: Unpack[_Dispatch],
) -> float | int | Tensor | None:
    """Return the minimum element, or per-slice minimums along one or more axes.

    The scalar result is None when every element is NaN.

    Args:
      a: Input Tensor, NumPy array or any buffer-protocol object.
      axis: Axis or axes to reduce along, or None to reduce every element to a scalar.
      keepdims: Keep each reduced axis as a size-1 dimension.
      out: Preallocated output Tensor for the result.
      dtype: Input dtype to read `a` as, overriding the one it reports.
    """
    ...

def max(
    a: _PlainTensorLike,
    /,
    axis: int | tuple[int, ...] | None = None,
    *,
    keepdims: bool = False,
    out: Tensor | None = None,
    dtype: _FloatTypeName | _IntegralTypeName | _MiniFloatType | None = None,
    **dispatch: Unpack[_Dispatch],
) -> float | int | Tensor | None:
    """Return the maximum element, or per-slice maximums along one or more axes.

    The scalar result is None when every element is NaN.

    Args:
      a: Input Tensor, NumPy array or any buffer-protocol object.
      axis: Axis or axes to reduce along, or None to reduce every element to a scalar.
      keepdims: Keep each reduced axis as a size-1 dimension.
      out: Preallocated output Tensor for the result.
      dtype: Input dtype to read `a` as, overriding the one it reports.
    """
    ...

def argmin(
    a: _PlainTensorLike,
    /,
    axis: int | None = None,
    *,
    keepdims: bool = False,
    out: Tensor | None = None,
    dtype: _FloatTypeName | _IntegralTypeName | _MiniFloatType | None = None,
    **dispatch: Unpack[_Dispatch],
) -> int | Tensor | None:
    """Return the index of the minimum element, or per-slice indices along one axis.

    The scalar result is None when every element is NaN.

    Args:
      a: Input Tensor, NumPy array or any buffer-protocol object.
      axis: Axis to reduce along, or None to reduce every element to a scalar.
      keepdims: Keep each reduced axis as a size-1 dimension.
      out: Preallocated output Tensor for the result.
      dtype: Input dtype to read `a` as, overriding the one it reports.
    """
    ...

def argmax(
    a: _PlainTensorLike,
    /,
    axis: int | None = None,
    *,
    keepdims: bool = False,
    out: Tensor | None = None,
    dtype: _FloatTypeName | _IntegralTypeName | _MiniFloatType | None = None,
    **dispatch: Unpack[_Dispatch],
) -> int | Tensor | None:
    """Return the index of the maximum element, or per-slice indices along one axis.

    The scalar result is None when every element is NaN.

    Args:
      a: Input Tensor, NumPy array or any buffer-protocol object.
      axis: Axis to reduce along, or None to reduce every element to a scalar.
      keepdims: Keep each reduced axis as a size-1 dimension.
      out: Preallocated output Tensor for the result.
      dtype: Input dtype to read `a` as, overriding the one it reports.
    """
    ...

# endregion Reductions

# region Vector Math

def fma(
    a: _PlainTensorLike,
    b: _PlainTensorLike,
    c: _PlainTensorLike,
    /,
    dtype: _FloatTypeName | _IntegralTypeName | _MiniFloatType | None = None,
    *,
    alpha: float | Tensor = 1,
    beta: float | Tensor = 1,
    out: _PlainTensorLike | None = None,
    threads: int = 1,
    **dispatch: Unpack[_Dispatch],
) -> Tensor | None:
    """Compute alpha × a × b + beta × c element-wise over three tensors of one shape.

    Returns a new Tensor, or None after writing into `out`.

    Args:
      a: First tensor, of any rank.
      b: Second tensor, of the shape of `a`.
      c: Third tensor, of the shape of `a`.
      dtype: Input dtype to read every buffer as, overriding the one they report.
      alpha: Scale of the product of `a` and `b`.
      beta: Scale of `c`.
      out: Output tensor for the result.
      threads: Threads over tiles of rows, 0 for every core the affinity mask allows.

    On a GPU, `out=` is required and `alpha` and `beta` are 0-D Tensors of the scale dtype the device reads.
    """
    ...

def blend(
    a: _PlainTensorLike,
    b: _PlainTensorLike,
    /,
    dtype: _FloatTypeName | _IntegralTypeName | _MiniFloatType | None = None,
    *,
    alpha: float | Tensor = 1,
    beta: float | Tensor = 1,
    out: _PlainTensorLike | None = None,
    threads: int = 1,
    **dispatch: Unpack[_Dispatch],
) -> Tensor | None:
    """Compute alpha × a + beta × b element-wise over two tensors of one shape.

    Returns a new Tensor, or None after writing into `out`.

    Args:
      a: First tensor, of any rank.
      b: Second tensor, of the shape of `a`.
      dtype: Input dtype to read both buffers as, overriding the one they report.
      alpha: Scale of `a`.
      beta: Scale of `b`.
      out: Output tensor for the result.
      threads: Threads over tiles of rows, 0 for every core the affinity mask allows.

    On a GPU, `out=` is required and `alpha` and `beta` are 0-D Tensors of the scale dtype the device reads.
    """
    ...

# endregion Vector Math

# region Trigonometry

def sin(
    a: _PlainTensorLike,
    /,
    dtype: _FloatTypeName | _MiniFloatType | None = None,
    *,
    out: _PlainTensorLike | None = None,
    **dispatch: Unpack[_Dispatch],
) -> Tensor | None:
    """Compute the sine of every element.

    Returns a new Tensor, or None after writing into `out`.

    Args:
      a: Input tensor of any rank, angles in radians.
      dtype: Input dtype to read `a` as, overriding the one it reports.
      out: Output tensor for the result.
    """
    ...

def cos(
    a: _PlainTensorLike,
    /,
    dtype: _FloatTypeName | _MiniFloatType | None = None,
    *,
    out: _PlainTensorLike | None = None,
    **dispatch: Unpack[_Dispatch],
) -> Tensor | None:
    """Compute the cosine of every element.

    Returns a new Tensor, or None after writing into `out`.

    Args:
      a: Input tensor of any rank, angles in radians.
      dtype: Input dtype to read `a` as, overriding the one it reports.
      out: Output tensor for the result.
    """
    ...

def atan(
    a: _PlainTensorLike,
    /,
    dtype: _FloatTypeName | _MiniFloatType | None = None,
    *,
    out: _PlainTensorLike | None = None,
    **dispatch: Unpack[_Dispatch],
) -> Tensor | None:
    """Compute the arctangent of every element, in radians.

    Returns a new Tensor, or None after writing into `out`.

    Args:
      a: Input tensor of any rank.
      dtype: Input dtype to read `a` as, overriding the one it reports.
      out: Output tensor for the result.
    """
    ...

# endregion Trigonometry

# region Elementwise Arithmetic

def scale(
    a: _PlainTensorLike,
    /,
    dtype: _FloatTypeName | _IntegralTypeName | _MiniFloatType | None = None,
    *,
    alpha: float | Tensor = 1,
    beta: float | Tensor = 0,
    out: _PlainTensorLike | None = None,
    threads: int = 1,
    **dispatch: Unpack[_Dispatch],
) -> Tensor | None:
    """Compute alpha × a + beta element-wise over a tensor of any rank.

    Returns a new Tensor, or None after writing into `out`.

    Args:
      a: Input tensor of any rank.
      dtype: Input dtype to read `a` as, overriding the one it reports.
      alpha: Multiplicative scale.
      beta: Additive offset.
      out: Output tensor for the result.
      threads: Threads over tiles of rows, 0 for every core the affinity mask allows.

    On a GPU, `out=` is required and `alpha` and `beta` are 0-D Tensors of the scale dtype the device reads.
    """
    ...

def add(
    a: _PlainTensorLike | float | int,
    b: _PlainTensorLike | float | int,
    /,
    *,
    out: _PlainTensorLike | None = None,
    a_dtype: _FloatTypeName | _IntegralTypeName | _MiniFloatType | None = None,
    b_dtype: _FloatTypeName | _IntegralTypeName | _MiniFloatType | None = None,
    out_dtype: _FloatTypeName | _IntegralTypeName | _MiniFloatType | None = None,
    threads: int = 1,
    **dispatch: Unpack[_Dispatch],
) -> Tensor | None:
    """Add two tensors, or a tensor and a scalar, element-wise with NumPy broadcasting.

    Equivalent to `a + b`. Returns a new Tensor, or None after writing into `out`.

    Args:
      a: First operand, a tensor or a scalar.
      b: Second operand, a tensor or a scalar.
      out: Output buffer for the result.
      a_dtype: Override of the dtype of `a`.
      b_dtype: Override of the dtype of `b`.
      out_dtype: Override of the dtype of the result.
      threads: Threads over tiles of rows, 0 for every core the affinity mask allows.

    On a GPU, `out=` is required, and `add` takes two contiguous tensors of the dtype of `out`.
    """
    ...

def multiply(
    a: _PlainTensorLike | float | int,
    b: _PlainTensorLike | float | int,
    /,
    *,
    out: _PlainTensorLike | None = None,
    a_dtype: _FloatTypeName | _IntegralTypeName | _MiniFloatType | None = None,
    b_dtype: _FloatTypeName | _IntegralTypeName | _MiniFloatType | None = None,
    out_dtype: _FloatTypeName | _IntegralTypeName | _MiniFloatType | None = None,
    threads: int = 1,
    **dispatch: Unpack[_Dispatch],
) -> Tensor | None:
    """Multiply two tensors, or a tensor and a scalar, element-wise with NumPy broadcasting.

    Equivalent to `a * b`. Returns a new Tensor, or None after writing into `out`.

    Args:
      a: First operand, a tensor or a scalar.
      b: Second operand, a tensor or a scalar.
      out: Output buffer for the result.
      a_dtype: Override of the dtype of `a`.
      b_dtype: Override of the dtype of `b`.
      out_dtype: Override of the dtype of the result.
      threads: Threads over tiles of rows, 0 for every core the affinity mask allows.
    """
    ...

# endregion Elementwise Arithmetic

# region Fused Neural Primitives

def rmsnorm(
    x: _PlainTensorLike,
    /,
    gamma: _PlainTensorLike | None = None,
    *,
    out: _PlainTensorLike | None = None,
    groups: int = 1,
    epsilon: float = 1e-6,
    threads: int = 1,
    **dispatch: Unpack[_Dispatch],
) -> Tensor | None:
    """Grouped RMSNorm, `y = x * rsqrt(mean(x^2) + epsilon) * gamma`, in place unless `out` is given.

    Each row, spanning all axes but the last, holds `groups` independent sub-vectors of length
    `x.shape[-1] // groups`, normalized separately.

    Args:
      x: Input of dtype float32, bfloat16, or e4m3, with a contiguous last axis.
      gamma: Per-column float32 gain of length `columns`, defaulting to unit scale.
      out: Output buffer, same shape and dtype as `x`, may alias `x`.
      groups: Independent sub-vectors per row.
      epsilon: Variance epsilon. For e4m3, pass it in code units and fold the output scale into `gamma`.
      threads: Threads over tiles of rows, 0 for every core the affinity mask allows.

    On a GPU, `out=` is required and every operand lives in memory the device reaches.
    """
    ...

def rmscast(
    x: _PlainTensorLike,
    /,
    gamma: _PlainTensorLike | None = None,
    *,
    dtype: _IntegralTypeName | _FloatTypeName | _MiniFloatType,
    out: _PlainTensorLike | None = None,
    groups: int = 1,
    epsilon: float = 1e-6,
    threads: int = 1,
    **dispatch: Unpack[_Dispatch],
) -> Tensor | None:
    """Grouped RMSNorm of dot products back into the `dtype` they multiplied, rounding like the cast.

    Each row, spanning all axes but the last, holds `groups` independent sub-vectors of length
    `x.shape[-1] // groups`, normalized separately.

    Args:
      x: Dot products with a contiguous last axis: float32 for bfloat16, float16, e4m3, e5m2, e2m3
        and e3m2 outputs, float64 for float32, int32 for int8 and uint32 for uint8.
      gamma: Per-column float32 gain of length `columns`, defaulting to unit scale.
      dtype: Output dtype, which names the dtype `x` must have.
      out: Output buffer of the shape of `x` and of `dtype`.
      groups: Independent sub-vectors per row.
      epsilon: Variance epsilon, added to the mean square of the raw input.
      threads: Threads over tiles of rows, 0 for every core the affinity mask allows.

    Integer outputs round to nearest even and saturate, with `gamma` carrying the quantization
    scale; uint8 suits only non-negative activations.

    On a GPU, `out=` is required and every operand lives in memory the device reaches.
    """
    ...

def swiglu(
    gate: _PlainTensorLike,
    /,
    up: _PlainTensorLike | None = None,
    *,
    out: _PlainTensorLike | None = None,
    gate_scale: float = 1.0,
    output_scale: float = 1.0,
    threads: int = 1,
    **dispatch: Unpack[_Dispatch],
) -> Tensor | None:
    """Fused SwiGLU, `y = silu(gate) * up`, in place unless `out` is given.

    The gate is read at `gate_scale * gate` and the result is multiplied by `output_scale`.
    With `up` omitted this reduces to plain SiLU.

    Args:
      gate: Gate input of dtype float32, bfloat16, or e4m3, with a contiguous last axis.
      up: Up input, same shape and dtype as `gate`, defaulting to plain SiLU.
      out: Output buffer, same shape and dtype as `gate`, may alias `gate`.
      gate_scale: Tensor scale of `gate`.
      output_scale: Multiplier on the result.
      threads: Threads over tiles of rows, 0 for every core the affinity mask allows.

    On a GPU, `out=` is required and every operand lives in memory the device reaches.
    """
    ...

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
    threads: int = 1,
    **dispatch: Unpack[_Dispatch],
) -> tuple[Tensor, Tensor | None]:
    """Gradients of swiglu() for `gate` and `up`, in float32, recomputed from the forward's inputs.

    Args:
      gate: The forward's gate of dtype float32, float16, or bfloat16, with a contiguous last axis.
      up: The forward's up, same shape and dtype as `gate`, or None for plain SiLU.
      y_gradient: float32 gradient of the forward's output, shaped like `gate`.
      gate_gradient: float32 output shaped like `gate`, such as a slice of a fused buffer.
      up_gradient: float32 output shaped like `up`.
      gate_scale: The forward's gate scale.
      output_scale: The forward's output scale.
      threads: Threads over tiles of rows, 0 for every core the affinity mask allows.

    Returns:
      The gate and up gradients, the given ones or new ones, with None for `up` under plain SiLU.
    """
    ...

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
    threads: int = 1,
    **dispatch: Unpack[_Dispatch],
) -> tuple[Tensor, Tensor | None]:
    """Gradients of rmsnorm() for `x` and `gamma`, in float32, recomputed from the forward's input.

    The gamma gradient sums partials of 256 rows, within the float32 accumulation bound on any
    thread count.

    Args:
      x: The forward's input of dtype float32, float16, or bfloat16, with a contiguous last axis.
      gamma: The forward's float32 gain of length `columns`, or None for unit scale.
      y_gradient: float32 gradient of the forward's output, shaped like `x`.
      out: float32 gradient of `x`, shaped like `x`, such as a slice of a fused buffer.
      gamma_gradient: float32 vector of `columns` values, overwritten with the sum over all rows.
      groups: Independent sub-vectors per row.
      epsilon: The forward's variance epsilon.
      threads: Threads over tiles of rows, 0 for every core the affinity mask allows.

    Returns:
      The gradients of `x` and `gamma`, the given ones or new ones, with None for `gamma` when it is None.
    """
    ...

def cross_entropy(
    logits: _PlainTensorLike,
    targets: _PlainTensorLike,
    /,
    *,
    out: _PlainTensorLike | None = None,
    log_sum_exp: _PlainTensorLike | None = None,
    threads: int = 1,
    **dispatch: Unpack[_Dispatch],
) -> Tensor | None:
    """Softmax cross-entropy of each row of `logits` against its target class, in float32.

    Args:
      logits: Rows of class logits of dtype float32 or bfloat16, with a contiguous last axis.
      targets: Contiguous uint32 or int32 target class per row; targets outside the classes are
        ignored with a zero loss.
      out: Contiguous float32 vector of the losses, one per row.
      log_sum_exp: Contiguous float32 vector receiving each row's log-sum-exp.
      threads: Threads over tiles of rows, 0 for every core the affinity mask allows.
    """
    ...

def cross_entropy_gradients(
    logits: _PlainTensorLike,
    targets: _PlainTensorLike,
    /,
    *,
    out: _PlainTensorLike | None = None,
    losses: _PlainTensorLike | None = None,
    log_sum_exp: _PlainTensorLike | None = None,
    scale: float = 1.0,
    threads: int = 1,
    **dispatch: Unpack[_Dispatch],
) -> Tensor | None:
    """Gradient of cross_entropy() for `logits`, `scale * (softmax(logits) - one_hot(targets))`, in float32.

    The same single pass per row also writes the losses and the log-sum-exp when asked.

    Args:
      logits: Rows of class logits of dtype float32 or bfloat16, with a contiguous last axis.
      targets: Contiguous uint32 or int32 target class per row; rows of ignored targets get zeros.
      out: float32 gradient shaped like `logits`, which may be float32 `logits` themselves.
      losses: Contiguous float32 vector receiving each row's loss.
      log_sum_exp: Contiguous float32 vector receiving each row's log-sum-exp.
      scale: Multiplies every gradient, like `1 / rows` for the mean loss.
      threads: Threads over tiles of rows, 0 for every core the affinity mask allows.
    """
    ...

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
    threads: int = 1,
    **dispatch: Unpack[_Dispatch],
) -> Tensor:
    """Compute the Gram matrix, the symmetric all-pairs dot products, of the rows of `vectors`.

    Only the upper triangle of the [count,count] result is guaranteed to be initialized. Returns a
    new Tensor, or `out` when given. On a GPU the call returns before the kernel finishes.

    Args:
      vectors: Input matrix of shape [count,depth], or a CUDA or ROCm Tensor from from_dlpack() to
        run on that GPU.
      dtype: Input dtype to read `vectors` as, overriding the one it reports.
      out: C-contiguous [count,count] output, required on the same GPU for GPU `vectors`.
      workspace: Writable contiguous scratch the call's device reaches, at least `smallest_bytes` of
        `dots_symmetric_workspace(vectors)`. With it the call allocates nothing and, on a GPU, enqueues
        and returns; without it the call allocates `fastest_bytes` itself, and on a GPU waits on the
        device to free it.
      rows_begin: First row to compute, 0 when None.
      rows_end: One past the last row to compute, `count` when None; only the upper triangle
        overlapping the rows in range is filled.
      threads: Worker threads, ignored on a GPU.
    """
    ...

def hammings_symmetric(
    vectors: _PlainTensorLike,
    /,
    *,
    dtype: _IntegralTypeName | _MiniFloatType | None = None,
    out: _PlainTensorLike | None = None,
    workspace: _PlainTensorLike | None = None,
    rows_begin: int | None = None,
    rows_end: int | None = None,
    threads: int = 1,
    **dispatch: Unpack[_Dispatch],
) -> Tensor:
    """Compute the symmetric all-pairs Hamming-distance matrix of the rows of `vectors`.

    Only the upper triangle of the [count,count] uint32 result is guaranteed to be initialized.
    Returns a new Tensor, or `out` when given.

    Args:
      vectors: Input matrix of shape [count,depth], with 'uint1' bits packed into uint8 bytes.
      dtype: Input dtype to read `vectors` as, overriding the one it reports.
      out: C-contiguous [count,count] output of dtype uint32.
      workspace: Writable contiguous scratch the call's device reaches, at least `smallest_bytes` of
        `hammings_symmetric_workspace(vectors)`. With it the call allocates nothing and, on a GPU,
        enqueues and returns; without it the call allocates `fastest_bytes` itself, and on a GPU waits
        on the device to free it.
      rows_begin: First row to compute, 0 when None.
      rows_end: One past the last row to compute, `count` when None; only the upper triangle
        overlapping the rows in range is filled.
      threads: Worker threads.
    """
    ...

def jaccards_symmetric(
    vectors: _PlainTensorLike,
    /,
    *,
    dtype: _IntegralTypeName | _MiniFloatType | None = None,
    out: _PlainTensorLike | None = None,
    workspace: _PlainTensorLike | None = None,
    rows_begin: int | None = None,
    rows_end: int | None = None,
    threads: int = 1,
    **dispatch: Unpack[_Dispatch],
) -> Tensor:
    """Compute the symmetric all-pairs Jaccard-distance matrix of the rows of `vectors`.

    Only the upper triangle of the [count,count] result is guaranteed to be initialized. Returns a
    new Tensor, or `out` when given.

    Args:
      vectors: Input matrix of shape [count,depth], with 'uint1' bits packed into uint8 bytes.
      dtype: Input dtype to read `vectors` as, overriding the one it reports.
      out: C-contiguous [count,count] output.
      workspace: Writable contiguous scratch the call's device reaches, at least `smallest_bytes` of
        `jaccards_symmetric_workspace(vectors)`. With it the call allocates nothing and, on a GPU,
        enqueues and returns; without it the call allocates `fastest_bytes` itself, and on a GPU waits
        on the device to free it.
      rows_begin: First row to compute, 0 when None.
      rows_end: One past the last row to compute, `count` when None; only the upper triangle
        overlapping the rows in range is filled.
      threads: Worker threads.
    """
    ...

def angulars_symmetric(
    vectors: _PlainTensorLike,
    /,
    *,
    dtype: _FloatTypeName | _IntegralTypeName | _MiniFloatType | None = None,
    out: _PlainTensorLike | None = None,
    workspace: _PlainTensorLike | None = None,
    rows_begin: int | None = None,
    rows_end: int | None = None,
    threads: int = 1,
    **dispatch: Unpack[_Dispatch],
) -> Tensor:
    """Compute the symmetric all-pairs angular-distance matrix of the rows of `vectors`.

    Only the upper triangle of the [count,count] result is guaranteed to be initialized. Returns a
    new Tensor, or `out` when given. On a GPU the call returns before the kernel finishes.

    Args:
      vectors: Input matrix of shape [count,depth], or a CUDA or ROCm Tensor from from_dlpack() to
        run on that GPU.
      dtype: Input dtype to read `vectors` as, overriding the one it reports.
      out: C-contiguous [count,count] output, required on the same GPU for GPU `vectors`.
      workspace: Writable contiguous scratch the call's device reaches, at least `smallest_bytes` of
        `angulars_symmetric_workspace(vectors)`. With it the call allocates nothing and, on a GPU,
        enqueues and returns; without it the call allocates `fastest_bytes` itself, and on a GPU waits
        on the device to free it.
      rows_begin: First row to compute, 0 when None.
      rows_end: One past the last row to compute, `count` when None; only the upper triangle
        overlapping the rows in range is filled.
      threads: Worker threads, ignored on a GPU.
    """
    ...

def euclideans_symmetric(
    vectors: _PlainTensorLike,
    /,
    *,
    dtype: _FloatTypeName | _IntegralTypeName | _MiniFloatType | None = None,
    out: _PlainTensorLike | None = None,
    workspace: _PlainTensorLike | None = None,
    rows_begin: int | None = None,
    rows_end: int | None = None,
    threads: int = 1,
    **dispatch: Unpack[_Dispatch],
) -> Tensor:
    """Compute the symmetric all-pairs Euclidean-distance matrix of the rows of `vectors`.

    Only the upper triangle of the [count,count] result is guaranteed to be initialized. Returns a
    new Tensor, or `out` when given. On a GPU the call returns before the kernel finishes.

    Args:
      vectors: Input matrix of shape [count,depth], or a CUDA or ROCm Tensor from from_dlpack() to
        run on that GPU.
      dtype: Input dtype to read `vectors` as, overriding the one it reports.
      out: C-contiguous [count,count] output, required on the same GPU for GPU `vectors`.
      workspace: Writable contiguous scratch the call's device reaches, at least `smallest_bytes` of
        `euclideans_symmetric_workspace(vectors)`. With it the call allocates nothing and, on a GPU,
        enqueues and returns; without it the call allocates `fastest_bytes` itself, and on a GPU waits
        on the device to free it.
      rows_begin: First row to compute, 0 when None.
      rows_end: One past the last row to compute, `count` when None; only the upper triangle
        overlapping the rows in range is filled.
      threads: Worker threads, ignored on a GPU.
    """
    ...

def dots_symmetric_workspace(
    vectors: _PlainTensorLike,
    /,
    *,
    dtype: _FloatTypeName | _IntegralTypeName | _MiniFloatType | None = None,
    rows_begin: int | None = None,
    rows_end: int | None = None,
    **dispatch: Unpack[_Dispatch],
) -> Workspace:
    """Return the `workspace` dots_symmetric() takes for these rows, on the mask it would run."""
    ...

def hammings_symmetric_workspace(
    vectors: _PlainTensorLike,
    /,
    *,
    dtype: _IntegralTypeName | _MiniFloatType | None = None,
    rows_begin: int | None = None,
    rows_end: int | None = None,
    **dispatch: Unpack[_Dispatch],
) -> Workspace:
    """Return the `workspace` hammings_symmetric() takes for these rows, on the mask it would run."""
    ...

def jaccards_symmetric_workspace(
    vectors: _PlainTensorLike,
    /,
    *,
    dtype: _IntegralTypeName | _MiniFloatType | None = None,
    rows_begin: int | None = None,
    rows_end: int | None = None,
    **dispatch: Unpack[_Dispatch],
) -> Workspace:
    """Return the `workspace` jaccards_symmetric() takes for these rows, on the mask it would run."""
    ...

def angulars_symmetric_workspace(
    vectors: _PlainTensorLike,
    /,
    *,
    dtype: _FloatTypeName | _IntegralTypeName | _MiniFloatType | None = None,
    rows_begin: int | None = None,
    rows_end: int | None = None,
    **dispatch: Unpack[_Dispatch],
) -> Workspace:
    """Return the `workspace` angulars_symmetric() takes for these rows, on the mask it would run."""
    ...

def euclideans_symmetric_workspace(
    vectors: _PlainTensorLike,
    /,
    *,
    dtype: _FloatTypeName | _IntegralTypeName | _MiniFloatType | None = None,
    rows_begin: int | None = None,
    rows_end: int | None = None,
    **dispatch: Unpack[_Dispatch],
) -> Workspace:
    """Return the `workspace` euclideans_symmetric() takes for these rows, on the mask it would run."""
    ...

# endregion Symmetric Pairwise Operations

# region Packed Matrix Operations

def dots_pack(
    b: _PlainTensorLike,
    /,
    dtype: _PlainDTypeLike | None = None,
    *,
    out: Tensor | None = None,
    transposed: bool = False,
    threads: int = 1,
    **dispatch: Unpack[_Dispatch],
) -> DotsPackedMatrix:
    """Pack a matrix with contiguous rows for repeated dot-product cross operations.

    The pack serves dots_packed(), angulars_packed(), euclideans_packed() and the `@` operator of
    Tensor. With `transposed`, `b` is read as [depth,columns] and `b.T` is packed without a copy.

    Args:
      b: Source matrix of shape [columns,depth], or a CUDA or ROCm Tensor from from_dlpack() to pack
        on that GPU.
      dtype: Packing dtype, inferred from `b` when None.
      out: C-contiguous Tensor on the GPU of `b` holding the pack, required for a GPU `b`, of at
        least DotsPackedMatrix.pack_size() bytes.
      transposed: Read `b` as [depth,columns], packing its transpose, as dots_packed_gradients() needs
        for a weight `w` of `y = x @ w.T`; CPU only.
      threads: Worker threads, ignored on a GPU.
    """
    ...

def dots_packed(
    a: _PlainTensorLike,
    b: DotsPackedMatrix,
    /,
    *,
    out: _PlainTensorLike | None = None,
    workspace: _PlainTensorLike | None = None,
    rows_begin: int | None = None,
    rows_end: int | None = None,
    threads: int = 1,
    **dispatch: Unpack[_Dispatch],
) -> Tensor:
    """Compute dot products between rows of `a` and a matrix packed by dots_pack(), like `a @ b.T`.

    Returns a [rows,columns] Tensor, or `out` when given. On a GPU the call returns before the
    kernel finishes.

    Args:
      a: Query matrix of shape [rows,depth], on the device of `b`.
      b: Matrix packed by dots_pack(), of shape [columns,depth].
      out: C-contiguous [rows,columns] output, required on the same GPU for a GPU-packed `b`.
      workspace: Writable contiguous scratch the call's device reaches, at least `smallest_bytes` of
        `dots_packed_workspace(a, b)`. With it the call allocates nothing and, on a GPU, enqueues and
        returns; without it the call allocates `fastest_bytes` itself, and on a GPU waits on the device
        to free it.
      rows_begin: First row of `a` to process, 0 when None.
      rows_end: One past the last row of `a` to process, every row when None.
      threads: Worker threads, ignored on a GPU.
    """
    ...

def dots_packed_gradients(
    a: _PlainTensorLike,
    b_transposed: DotsPackedMatrix,
    c_gradient: _PlainTensorLike,
    /,
    *,
    a_gradient: _PlainTensorLike | None = None,
    b_gradient: _PlainTensorLike | None = None,
    workspace: _PlainTensorLike | None = None,
    threads: int = 1,
    **dispatch: Unpack[_Dispatch],
) -> tuple[Tensor, Tensor]:
    """Gradients of `c = a @ b.T` for `a` and for `b`, in float32.

    The gradient of `a` narrows `c_gradient` into the dtype of `a`, as mixed-precision training does,
    a few rows at a time on each worker's stack, or one row per worker in one allocation when
    `c_gradient` rows outgrow it, and is `dots_packed` of that narrowed gradient. The gradient of
    `b` sums the float32 `c_gradient` in row order in float32, within `(rows + 2) * 2**-22` of the
    sum of magnitudes of its terms, plus `(rows + 1) * 2**-150` for products that round to
    subnormals, on any thread count, and an output that leaves float32 sums again below its
    largest exponent. A finite true gradient past float32's range saturates at its largest value.
    Inputs and outputs are aligned to their dtype, and outputs are writable, with rows apart from
    the inputs and from each other.

    The gradient of `b` and the cast run on the CPU tiers of `capabilities`, every enabled one by
    default, while the gradient of `a` runs on the tier that packed `b_transposed`, which
    `capabilities` must select too.

    Args:
      a: The forward's [rows,depth] bfloat16 or float16 input with contiguous rows.
      b_transposed: `b` packed by `dots_pack(b, transposed=True)` in the dtype of `a`.
      c_gradient: float32 [rows,columns] gradient of `c` with contiguous rows.
      a_gradient: float32 [rows,depth] output, such as a slice of a fused buffer.
      b_gradient: float32 [columns,depth] output, overwritten.
      workspace: Writable contiguous scratch the call's device reaches, at least `smallest_bytes` of
        `dots_packed_gradients_workspace(a, b_transposed, threads=threads)`. With it the call allocates
        nothing and, on a GPU, enqueues and returns; without it the call allocates `fastest_bytes`
        itself, and on a GPU waits on the device to free it.
      threads: Worker threads, 0 for every core the affinity mask allows.

    Returns:
      The gradients of `a` and `b`, the given ones or new ones.
    """
    ...

def dots_packed_gradients_workspace(
    a: _PlainTensorLike,
    b_transposed: DotsPackedMatrix,
    /,
    *,
    threads: int = 1,
    **dispatch: Unpack[_Dispatch],
) -> Workspace:
    """Return the `workspace` dots_packed_gradients() takes for these operands and threads."""
    ...

def hammings_pack(
    b: _PlainTensorLike,
    /,
    dtype: _PlainDTypeLike | None = None,
    *,
    out: Tensor | None = None,
    threads: int = 1,
    **dispatch: Unpack[_Dispatch],
) -> DotsPackedMatrix:
    """Pack a matrix for repeated Hamming and Jaccard cross operations.

    The pack serves hammings_packed() and jaccards_packed().

    Args:
      b: Source matrix of shape [columns,depth], with 'uint1' bits packed into uint8 bytes.
      dtype: Packing dtype, 'uint1' when None.
      out: C-contiguous Tensor on the GPU of `b` holding the pack, required for a GPU `b`, of at
        least DotsPackedMatrix.pack_size() bytes.
      threads: Worker threads, ignored on a GPU.
    """
    ...

def hammings_packed(
    a: _PlainTensorLike,
    b: DotsPackedMatrix,
    /,
    *,
    out: _PlainTensorLike | None = None,
    workspace: _PlainTensorLike | None = None,
    rows_begin: int | None = None,
    rows_end: int | None = None,
    threads: int = 1,
    **dispatch: Unpack[_Dispatch],
) -> Tensor:
    """Compute Hamming distances between rows of `a` and a matrix packed by hammings_pack().

    Returns a [rows,columns] uint32 Tensor, or `out` when given.

    Args:
      a: Query matrix of shape [rows,depth].
      b: Matrix packed by hammings_pack(), of shape [columns,depth].
      out: C-contiguous [rows,columns] output of dtype uint32.
      workspace: Writable contiguous scratch the call's device reaches, at least `smallest_bytes` of
        `hammings_packed_workspace(a, b)`. With it the call allocates nothing and, on a GPU, enqueues
        and returns; without it the call allocates `fastest_bytes` itself, and on a GPU waits on the
        device to free it.
      rows_begin: First row of `a` to process, 0 when None.
      rows_end: One past the last row of `a` to process, every row when None.
      threads: Worker threads.
    """
    ...

def jaccards_packed(
    a: _PlainTensorLike,
    b: DotsPackedMatrix,
    /,
    *,
    out: _PlainTensorLike | None = None,
    workspace: _PlainTensorLike | None = None,
    rows_begin: int | None = None,
    rows_end: int | None = None,
    threads: int = 1,
    **dispatch: Unpack[_Dispatch],
) -> Tensor:
    """Compute Jaccard distances between rows of `a` and a matrix packed by hammings_pack().

    Returns a [rows,columns] Tensor, or `out` when given.

    Args:
      a: Query matrix of shape [rows,depth].
      b: Matrix packed by hammings_pack(), of shape [columns,depth].
      out: C-contiguous [rows,columns] output.
      workspace: Writable contiguous scratch the call's device reaches, at least `smallest_bytes` of
        `jaccards_packed_workspace(a, b)`. With it the call allocates nothing and, on a GPU, enqueues
        and returns; without it the call allocates `fastest_bytes` itself, and on a GPU waits on the
        device to free it.
      rows_begin: First row of `a` to process, 0 when None.
      rows_end: One past the last row of `a` to process, every row when None.
      threads: Worker threads.
    """
    ...

def angulars_packed(
    a: _PlainTensorLike,
    b: DotsPackedMatrix,
    /,
    *,
    out: _PlainTensorLike | None = None,
    workspace: _PlainTensorLike | None = None,
    rows_begin: int | None = None,
    rows_end: int | None = None,
    threads: int = 1,
    **dispatch: Unpack[_Dispatch],
) -> Tensor:
    """Compute angular distances between rows of `a` and a matrix packed by dots_pack().

    Returns a [rows,columns] Tensor, or `out` when given. On a GPU the call returns before the
    kernel finishes.

    Args:
      a: Query matrix of shape [rows,depth], on the device of `b`.
      b: Matrix packed by dots_pack(), of shape [columns,depth].
      out: C-contiguous [rows,columns] output, required on the same GPU for a GPU-packed `b`.
      workspace: Writable contiguous scratch the call's device reaches, at least `smallest_bytes` of
        `angulars_packed_workspace(a, b)`. With it the call allocates nothing and, on a GPU, enqueues
        and returns; without it the call allocates `fastest_bytes` itself, and on a GPU waits on the
        device to free it.
      rows_begin: First row of `a` to process, 0 when None.
      rows_end: One past the last row of `a` to process, every row when None.
      threads: Worker threads, ignored on a GPU.
    """
    ...

def euclideans_packed(
    a: _PlainTensorLike,
    b: DotsPackedMatrix,
    /,
    *,
    out: _PlainTensorLike | None = None,
    workspace: _PlainTensorLike | None = None,
    rows_begin: int | None = None,
    rows_end: int | None = None,
    threads: int = 1,
    **dispatch: Unpack[_Dispatch],
) -> Tensor:
    """Compute Euclidean distances between rows of `a` and a matrix packed by dots_pack().

    Returns a [rows,columns] Tensor, or `out` when given. On a GPU the call returns before the
    kernel finishes.

    Args:
      a: Query matrix of shape [rows,depth], on the device of `b`.
      b: Matrix packed by dots_pack(), of shape [columns,depth].
      out: C-contiguous [rows,columns] output, required on the same GPU for a GPU-packed `b`.
      workspace: Writable contiguous scratch the call's device reaches, at least `smallest_bytes` of
        `euclideans_packed_workspace(a, b)`. With it the call allocates nothing and, on a GPU, enqueues
        and returns; without it the call allocates `fastest_bytes` itself, and on a GPU waits on the
        device to free it.
      rows_begin: First row of `a` to process, 0 when None.
      rows_end: One past the last row of `a` to process, every row when None.
      threads: Worker threads, ignored on a GPU.
    """
    ...

def dots_packed_workspace(
    a: _PlainTensorLike,
    b: DotsPackedMatrix,
    /,
    *,
    columns: int | None = None,
    rows_begin: int | None = None,
    rows_end: int | None = None,
    **dispatch: Unpack[_Dispatch],
) -> Workspace:
    """Return the `workspace` dots_packed() takes for these rows of `a`, on the mask it would run.

    On a GPU, `columns` is required, as the query never reads a device pack.
    """
    ...

def hammings_packed_workspace(
    a: _PlainTensorLike,
    b: DotsPackedMatrix,
    /,
    *,
    columns: int | None = None,
    rows_begin: int | None = None,
    rows_end: int | None = None,
    **dispatch: Unpack[_Dispatch],
) -> Workspace:
    """Return the `workspace` hammings_packed() takes for these rows of `a`, on the mask it would run.

    On a GPU, `columns` is required, as the query never reads a device pack.
    """
    ...

def jaccards_packed_workspace(
    a: _PlainTensorLike,
    b: DotsPackedMatrix,
    /,
    *,
    columns: int | None = None,
    rows_begin: int | None = None,
    rows_end: int | None = None,
    **dispatch: Unpack[_Dispatch],
) -> Workspace:
    """Return the `workspace` jaccards_packed() takes for these rows of `a`, on the mask it would run.

    On a GPU, `columns` is required, as the query never reads a device pack.
    """
    ...

def angulars_packed_workspace(
    a: _PlainTensorLike,
    b: DotsPackedMatrix,
    /,
    *,
    columns: int | None = None,
    rows_begin: int | None = None,
    rows_end: int | None = None,
    **dispatch: Unpack[_Dispatch],
) -> Workspace:
    """Return the `workspace` angulars_packed() takes for these rows of `a`, on the mask it would run.

    On a GPU, `columns` is required, as the query never reads a device pack.
    """
    ...

def euclideans_packed_workspace(
    a: _PlainTensorLike,
    b: DotsPackedMatrix,
    /,
    *,
    columns: int | None = None,
    rows_begin: int | None = None,
    rows_end: int | None = None,
    **dispatch: Unpack[_Dispatch],
) -> Workspace:
    """Return the `workspace` euclideans_packed() takes for these rows of `a`, on the mask it would run.

    On a GPU, `columns` is required, as the query never reads a device pack.
    """
    ...

# endregion Packed Matrix Operations

# region MaxSim
def maxsim_pack(
    b: _PlainTensorLike, /, dtype: _FloatTypeName | _MiniFloatType | None = None, **dispatch: Unpack[_Dispatch]
) -> MaxSimPackedMatrix:
    """Pack a matrix for MaxSim late-interaction scoring with maxsim_packed().

    Packing fuses no transposition, so transpose a depth-major matrix into a contiguous copy first.

    Args:
      b: Source matrix of shape [vectors,depth] with contiguous rows.
      dtype: Packing dtype, inferred from `b` when None.
    """
    ...

def maxsim_packed(
    queries: MaxSimPackedMatrix, documents: MaxSimPackedMatrix, /, **dispatch: Unpack[_Dispatch]
) -> float:
    """Compute the MaxSim late-interaction score of two packed matrices.

    Returns the sum of per-query minimum angular distances.

    Args:
      queries: Query vectors packed by maxsim_pack().
      documents: Document vectors packed by maxsim_pack().
    """
    ...

def attention_pack(
    k: _PlainTensorLike,
    v: _PlainTensorLike,
    /,
    key_offsets: _PlainTensorLike,
    key_lengths: _PlainTensorLike | None = None,
    depth: int | None = None,
    out: Tensor | None = None,
    threads: int = 1,
    **dispatch: Unpack[_Dispatch],
) -> AttentionPackedMatrix:
    """Pack ragged K/V token matrices into a backend-opaque KV-cache blob.

    Segment s keeps its `key_lengths[s]` keys, by default the whole slot, from row
    `key_offsets[s]`.
    """
    ...

def attention_packed(
    q: _PlainTensorLike,
    kv: AttentionPackedMatrix,
    /,
    query_offsets: _PlainTensorLike,
    key_value_head_count: int,
    depth: int | None = None,
    out: Tensor | None = None,
    scale: float | None = None,
    keys_before: int | None = None,
    keys_after: int | None = None,
    log_sum_exp: _PlainTensorLike | None = None,
    workspace: _PlainTensorLike | None = None,
    threads: int = 1,
    **dispatch: Unpack[_Dispatch],
) -> Tensor:
    """Ragged scaled-dot-product attention against a pre-packed KV-cache, under a band of keys.

    Query row r of q queries over k keys sees the keys from `r + k - q - keys_before` through
    `r + k - q + keys_after`, each side unbounded at None. `key_value_head_count` names the K/V heads
    kv was packed with, and `depth` splits the rows of a 2-D q; the call never reads the cache, whose
    CPU kernels check them against its header, while a GPU launch relies on the caller to match it.

    Args:
      workspace: Writable contiguous scratch the call's device reaches, at least `smallest_bytes` of
        `attention_packed_workspace(q, kv, query_offsets)`. With it the call allocates nothing and, on a
        GPU, enqueues and returns; without it the call allocates `fastest_bytes` itself, and on a GPU
        waits on the device to free it.
    """
    ...

def attention_packed_workspace(
    q: _PlainTensorLike,
    kv: AttentionPackedMatrix,
    /,
    query_offsets: _PlainTensorLike,
    key_value_head_count: int,
    depth: int | None = None,
    keys_before: int | None = None,
    keys_after: int | None = None,
    threads: int = 1,
    **dispatch: Unpack[_Dispatch],
) -> Workspace:
    """Return the `workspace` attention_packed() takes for these operands, band and threads."""
    ...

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
    threads: int = 1,
    **dispatch: Unpack[_Dispatch],
) -> tuple[Tensor, Tensor, Tensor]:
    """Compute the float32 query, key and value gradients of `attention_packed` under the same band.

    The KV-cache must be bfloat16, the one dtype `attention_pack` takes with a gradients kernel.
    On a GPU, `query_gradient`, `key_gradient` and `value_gradient` are required.

    Args:
      workspace: Writable contiguous scratch the call's device reaches, at least `smallest_bytes` of
        `attention_packed_gradients_workspace(q, kv, query_offsets)`. With it the call allocates nothing
        and, on a GPU, enqueues and returns; without it the call allocates `fastest_bytes` itself, and
        on a GPU waits on the device to free it.
    """
    ...

def attention_packed_gradients_workspace(
    q: _PlainTensorLike,
    kv: AttentionPackedMatrix,
    /,
    query_offsets: _PlainTensorLike,
    key_value_head_count: int,
    depth: int | None = None,
    keys_before: int | None = None,
    keys_after: int | None = None,
    threads: int = 1,
    **dispatch: Unpack[_Dispatch],
) -> Workspace:
    """Return the `workspace` attention_packed_gradients() takes for these operands, band and threads."""
    ...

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
) -> None:
    """Rotate every channel pair of each head by the per-token angle grids, in place unless `out` is given.

    Args:
      x: `[rows,head_count*depth]`, float32, bfloat16, or e4m3.
      cos: `[rows,depth/2]` float32 angle grid, shared across heads.
      sin: `[rows,depth/2]` float32 angle grid, shared across heads.
      head_count: Number of heads per token.
      depth: Even number of channels per head.
      out: Output, same shape and dtype as `x`, may alias `x`, defaulting to `x`.

    On a GPU, every operand lives in memory the device reaches.
    """
    ...

def maxsim(
    queries: _PlainTensorLike,
    documents: _PlainTensorLike,
    /,
    dtype: _FloatTypeName | _MiniFloatType | None = None,
    **dispatch: Unpack[_Dispatch],
) -> float:
    """Pack both matrices and compute their MaxSim late-interaction score in one call.

    Returns the sum of per-query minimum angular distances.

    Args:
      queries: Query matrix of shape [query_count,depth].
      documents: Document matrix of shape [document_count,depth].
      dtype: Packing dtype, inferred from the inputs when None.
    """
    ...

# endregion MaxSim

# region Shapes

class ShapesPackedMatrix:
    """Point clouds packed by shapes_pack() or shapes_pack_normalized(), centered and rotated onto principal axes.

    chamfers_packed() and its siblings score them as rows or columns. The pack layout is private:
    the properties report every cloud's pose and bounds, and unpack() returns any cloud in its
    original pose.
    """

    @property
    def clouds(self) -> int:
        """Number of packed clouds."""
        ...

    @property
    def points(self) -> int:
        """Total points across the packed clouds."""
        ...

    @property
    def shape(self) -> tuple[int, int]:
        """Dimensions (clouds, points) of the packed set."""
        ...

    @property
    def centroids(self) -> Tensor:
        """Mean input point of every cloud, [clouds,3], float32 for float16 packs and float64 for float32 ones."""
        ...

    @property
    def frames(self) -> Tensor:
        """Unit quaternions (x, y, z, w) of Q rotating every centered cloud onto its principal axes, [clouds,4]."""
        ...

    @property
    def spreads(self) -> Tensor:
        """Descending eigenvalues of every packed cloud's second moments, [clouds,3]."""
        ...

    @property
    def scales(self) -> Tensor:
        """What every rotated cloud was divided by, its RMS distance from the centroid or 1, [clouds]."""
        ...

    @property
    def max_radii(self) -> Tensor:
        """Largest packed point norm of every cloud, [clouds]."""
        ...

    @property
    def dtype(self) -> Literal["float16", "float32"]:
        """Data type of the packed points."""
        ...

    @property
    def nbytes(self) -> int:
        """Size of the host and device blocks in bytes."""
        ...

    def unpack(self, index: int, /) -> Tensor:
        """Return one cloud as [points,3] in the pack dtype and its original pose and scale, within one rounding."""
        ...

    def copy(self, capabilities: Capability | int, *, stream: Stream | int | None = None) -> ShapesPackedMatrix:
        """Copy the device block into the unified memory of `capabilities`, for GPU shape functions."""
        ...

    def __len__(self) -> int:
        """Return the number of packed clouds."""
        ...

    def __repr__(self) -> str:
        """Return a string representation."""
        ...

# Pack the clouds `offsets` cuts the [points,3] rows into, one more offset than clouds, from 0 up.
def shapes_pack(
    points: _PlainTensorLike,
    offsets: _PlainTensorLike,
    /,
    dtype: Literal["f16", "float16", "f32", "float32", "f64", "float64"] | type[float16] | None = None,
    *,
    threads: int = 1,
    **dispatch: Unpack[_Dispatch],
) -> ShapesPackedMatrix:
    """Center every cloud and rotate it onto its principal axes on the host, float16 input as float16, else
    float32. Packing takes no `stream=`, raising ValueError for one."""
    ...

# Pack like shapes_pack(), dividing each cloud by its RMS radius, which `scales` keeps.
def shapes_pack_normalized(
    points: _PlainTensorLike,
    offsets: _PlainTensorLike,
    /,
    dtype: Literal["f16", "float16", "f32", "float32", "f64", "float64"] | type[float16] | None = None,
    *,
    threads: int = 1,
    **dispatch: Unpack[_Dispatch],
) -> ShapesPackedMatrix:
    """Pack every cloud like shapes_pack() and divide it by its RMS radius, so every kind ignores its size."""
    ...

# The many-to-many distances return [rows,columns] distances, float32 for float16 packs and float64
# for float32 ones. A `rotations` buffer, writable C-contiguous float32 of shape [rows,columns,3,3],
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
    threads: int = 1,
    **dispatch: Unpack[_Dispatch],
) -> Tensor:
    """Compute superposed RMSDs of clouds with equally many points, point i matching point i."""
    ...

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
    threads: int = 1,
    **dispatch: Unpack[_Dispatch],
) -> Tensor:
    """Compute Hausdorff distances, the worst nearest-partner distance either way, best of 8 axis flips."""
    ...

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
    threads: int = 1,
    **dispatch: Unpack[_Dispatch],
) -> Tensor:
    """Compute Chamfer distances, the mean nearest-partner distance both ways, halved, best of 8 axis flips.

    Args:
      workspace: Writable contiguous scratch the call's device reaches, at least `smallest_bytes` of
        `chamfers_packed_workspace(a, b, threads=threads)`. With it the call allocates nothing and, on a
        GPU, enqueues and returns; without it the call allocates `fastest_bytes` itself, and on a GPU
        waits on the device to free it.
    """
    ...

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
    threads: int = 1,
    **dispatch: Unpack[_Dispatch],
) -> Tensor:
    """Compute Wasserstein-Procrustes distances, the exact transport RMSD after the best rotation or reflection.

    Args:
      workspace: Writable contiguous scratch the call's device reaches, at least `smallest_bytes` of
        `wassersteinprocrustes_packed_workspace(a, b, threads=threads)`. With it the call allocates
        nothing and, on a GPU, enqueues and returns; without it the call allocates `fastest_bytes`
        itself, and on a GPU waits on the device to free it.
    """
    ...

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
    threads: int = 1,
    **dispatch: Unpack[_Dispatch],
) -> Tensor:
    """Compute Gromov-Wasserstein distances between the clouds' own distance matrices.

    Args:
      workspace: Writable contiguous scratch the call's device reaches, at least `smallest_bytes` of
        `gromovwassersteins_packed_workspace(a, b, threads=threads)`. With it the call allocates nothing
        and, on a GPU, enqueues and returns; without it the call allocates `fastest_bytes` itself, and
        on a GPU waits on the device to free it.
    """
    ...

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
    threads: int = 1,
    **dispatch: Unpack[_Dispatch],
) -> Tensor:
    """Compute Warping-Procrustes distances between ordered chains, the path residual after the best proper fit.

    Args:
      workspace: Writable contiguous scratch the call's device reaches, at least `smallest_bytes` of
        `warpingprocrustes_packed_workspace(a, b, threads=threads)`. With it the call allocates nothing
        and, on a GPU, enqueues and returns; without it the call allocates `fastest_bytes` itself, and
        on a GPU waits on the device to free it.
    """
    ...

def chamfers_packed_workspace(
    a: ShapesPackedMatrix,
    b: ShapesPackedMatrix,
    /,
    *,
    threads: int = 1,
    **dispatch: Unpack[_Dispatch],
) -> Workspace:
    """Return the `workspace` chamfers_packed() takes for these threads, any alignment included."""
    ...

def wassersteinprocrustes_packed_workspace(
    a: ShapesPackedMatrix,
    b: ShapesPackedMatrix,
    /,
    *,
    threads: int = 1,
    **dispatch: Unpack[_Dispatch],
) -> Workspace:
    """Return the `workspace` wassersteinprocrustes_packed() takes for these threads, any alignment included."""
    ...

def gromovwassersteins_packed_workspace(
    a: ShapesPackedMatrix,
    b: ShapesPackedMatrix,
    /,
    *,
    threads: int = 1,
    **dispatch: Unpack[_Dispatch],
) -> Workspace:
    """Return the `workspace` gromovwassersteins_packed() takes for these threads, any alignment included."""
    ...

def warpingprocrustes_packed_workspace(
    a: ShapesPackedMatrix,
    b: ShapesPackedMatrix,
    /,
    *,
    threads: int = 1,
    **dispatch: Unpack[_Dispatch],
) -> Workspace:
    """Return the `workspace` warpingprocrustes_packed() takes for these threads, any alignment included."""
    ...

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
) -> tuple[Tensor, Tensor, float] | tuple[_PlainTensorLike, _PlainTensorLike, _PlainTensorLike, _PlainTensorLike]:
    """Align the rows and columns of a similarity matrix semiglobally, with affine gaps and free end gaps.

    Ties prefer the diagonal, then the row gap, then the column gap.

    Args:
      similarities: The [rows,columns] float64 or float32 scores, with contiguous rows.
      gap_open: The cost of a gap's first step.
      gap_extend: The cost of each further step of a gap.
      out: The uint32 path rows and path columns, each of at least rows + columns values, a uint64
        count and a float64 score, which the kernel fills in place, as it lays them out.
      workspace: Writable contiguous scratch the call's device reaches, at least `smallest_bytes` of
        `alignment_workspace(rows, columns, dtype)`. With it the call allocates nothing and, on a GPU,
        enqueues and returns; without it the call allocates `fastest_bytes` itself, and on a GPU waits
        on the device to free it.

    Returns:
      The uint32 rows and the uint32 columns of the matched pairs, and the score: the best cell of
      the last row or column, or zero. With `out=`, `out` itself.

    On a GPU, `out=` and `workspace=` are required in memory the device reaches.
    """
    ...

def warping(
    costs: _PlainTensorLike,
    /,
    *,
    out: tuple[_PlainTensorLike, _PlainTensorLike, _PlainTensorLike, _PlainTensorLike] | None = None,
    workspace: _PlainTensorLike | None = None,
    **dispatch: Unpack[_Dispatch],
) -> tuple[Tensor, Tensor, float] | tuple[_PlainTensorLike, _PlainTensorLike, _PlainTensorLike, _PlainTensorLike]:
    """Warp the rows onto the columns of a cost matrix, anchored at both corners.

    Args:
      costs: The [rows,columns] float64 or float32 costs, with contiguous rows.
      out: As in alignment(), with the cost in place of the score.
      workspace: Writable contiguous scratch the call's device reaches, at least `smallest_bytes` of
        `alignment_workspace(rows, columns, dtype)`. With it the call allocates nothing and, on a GPU,
        enqueues and returns; without it the call allocates `fastest_bytes` itself, and on a GPU waits
        on the device to free it.

    Returns:
      The uint32 rows and the uint32 columns of the warping path, and its cost. With `out=`, `out`
      itself.
    """
    ...

def alignment_workspace(
    rows: int,
    columns: int,
    dtype: _FloatTypeName,
    /,
    **dispatch: Unpack[_Dispatch],
) -> Workspace:
    """Return the `workspace` alignment() and warping() take for a [rows,columns] matrix of `dtype`, any buffer alignment included."""
    ...

def superposition(
    a: _PlainTensorLike,
    b: _PlainTensorLike,
    pairs_a: _PlainTensorLike,
    pairs_b: _PlainTensorLike,
    /,
    *,
    out: tuple[_PlainTensorLike, _PlainTensorLike, _PlainTensorLike] | None = None,
    **dispatch: Unpack[_Dispatch],
) -> tuple[Tensor, Tensor, float] | tuple[_PlainTensorLike, _PlainTensorLike, _PlainTensorLike]:
    """Fit the proper rotation and translation taking the paired points of `a` onto `b`, b ≈ R × a + t.

    Args:
      a: The [a_count,3] moving points, C-contiguous float64 or float32.
      b: The [b_count,3] target points, of the same dtype.
      pairs_a: The uint32 index into `a` of each pair, like the path rows alignment() returns.
      pairs_b: The uint32 index into `b` of each pair, as many as `pairs_a`.
      out: The float64 rotation of 9 values, translation of 3 and RMSD, filled in place.

    Returns:
      The [3,3] float64 rotation, the [3] float64 translation and the RMSD of the paired points.
      With `out=`, `out` itself.

    On a GPU, `out=` is required in memory the device reaches.
    """
    ...

# endregion Alignments
