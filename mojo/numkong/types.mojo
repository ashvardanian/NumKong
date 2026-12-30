"""The vocabulary every family shares: scalar kinds, capabilities, statuses, and the views verbs read.

Views borrow through an origin, so the compiler keeps the viewed values alive until the call returns.
Pointers cross into C with an `Any` origin, as Mojo folds a read of a narrower one back to the value
stored before the call.

File: mojo/numkong/types.mojo
Author: Ash Vardanian
Date: December 28, 2026
"""

from std.ffi import c_int
from std.sys.info import size_of

# region Pointers

comptime CString = Pointer[Int8, ImmUntrackedOrigin]
"""A null-terminated string the library owns."""

comptime Input = Pointer[NoneType, ImmAnyOrigin]
"""Elements C only reads, their type named by the symbol."""

comptime Output = Pointer[NoneType, MutAnyOrigin]
"""Elements C writes, their type named by the symbol."""

comptime Size = Int
"""C's `nk_size_t`, signed here because every length in Mojo is, and of the same width and register."""

comptime StreamHandle = Int
"""A vendor's stream by address, zero on the CPU or for the vendor's default one."""


@inline(.always)
def _input[T: AnyType, origin: ImmOrigin, //](values: Span[T, origin]) -> Input:
    return values.unsafe_ptr().unsafe_bitcast[NoneType]().unsafe_origin_cast[ImmAnyOrigin]()


@inline(.always)
def _output[T: AnyType, origin: MutOrigin, //](values: Span[T, origin]) -> Output:
    return values.unsafe_ptr().unsafe_bitcast[NoneType]().unsafe_origin_cast[MutAnyOrigin]()


@inline(.always)
def _optional_input[T: AnyType, origin: ImmOrigin, //](values: Span[T, origin]) -> Optional[Input]:
    """Null for an empty span, as C spells an argument left out."""
    if not len(values):
        return None
    return _input(values)


@inline(.always)
def _optional_output[T: AnyType, origin: MutOrigin, //](values: Span[T, origin]) -> Optional[Output]:
    """Null for an empty span, as C spells an argument left out."""
    if not len(values):
        return None
    return _output(values)


@inline(.always)
def _slot[T: AnyType, origin: MutOrigin, //](ref[origin] value: T) -> Pointer[T, MutAnyOrigin]:
    """A local C writes one value into."""
    return Pointer(to=value).unsafe_origin_cast[MutAnyOrigin]()


@inline(.always)
def _output_slot[T: AnyType, origin: MutOrigin, //](ref[origin] value: T) -> Output:
    """A local C writes one value of the type its symbol names into."""
    return _slot(value).unsafe_bitcast[NoneType]()


@inline(.always)
def _input_slot[T: AnyType, origin: ImmOrigin, //](ref[origin] value: T) -> Input:
    """A record C reads by address."""
    return Pointer(to=value).unsafe_bitcast[NoneType]().unsafe_origin_cast[ImmAnyOrigin]()


# endregion Pointers

# region Statuses


@fieldwise_init
struct Status(Equatable, ImplicitlyCopyable, TrivialRegisterPassable):
    """What a call reports: `nk_status_t`, and three codes of the binding's own."""

    var code: c_int
    """The raw code, kept even when this build does not name it."""
    comptime SUCCESS = Self(0)
    """Finished on the CPU, or queued on a GPU stream."""
    comptime BAD_ALLOC = Self(-10)
    """An allocation failed, or the stream could not record more work."""
    comptime UNEXPECTED_DIMENSIONS = Self(-15)
    """Operand shapes contradict each other."""
    comptime MISSING_GPU = Self(-16)
    """No GPU of the vendor answers, or the build left the vendor out."""
    comptime DEVICE_CODE_MISMATCH = Self(-17)
    """The device code lacks the kernel, or failed to run."""
    comptime DEVICE_MEMORY_MISMATCH = Self(-18)
    """An operand lies in memory the device cannot address."""
    comptime MISSING_KERNEL = Self(-19)
    """No capability in the stream's mask has the kernel."""
    comptime MISALIGNED = Self(-20)
    """An operand or stride breaks the alignment contract."""
    comptime MISSING_LIBRARY = Self(-22)
    """A dispatched verb was called in a build without the library."""
    comptime UNSUPPORTED = Self(-23)
    """The build's `NUMKONG_FAMILIES` or `NUMKONG_DTYPES` leave the kernel out."""
    comptime LIBRARY_MISSING = Self(-1001)
    """Nothing to `dlopen`."""
    comptime SYMBOL_MISSING = Self(-1002)
    """The library loaded but lacks a symbol the binding needs."""
    comptime VERSION_MISMATCH = Self(-1003)
    """The library loaded but is of another major version."""


@fieldwise_init
struct Error(Copyable, ImplicitlyCopyable, Writable):
    """Why a call failed, and the verb it was about."""

    var status: Status
    """Which class of failure it is."""
    var detail: StaticString
    """The verb or symbol it was about."""

    def write_to(self, mut writer: Some[Writer]):
        """Writes the status and the verb.

        Args:
            writer: The sink the message is appended to.
        """
        writer.write("NumKong: ")
        match self.status:
            case == Status.BAD_ALLOC:
                writer.write("out of memory")
            case == Status.UNEXPECTED_DIMENSIONS:
                writer.write("unexpected dimensions")
            case == Status.MISSING_GPU:
                writer.write("missing GPU")
            case == Status.DEVICE_CODE_MISMATCH:
                writer.write("device code mismatch")
            case == Status.DEVICE_MEMORY_MISMATCH:
                writer.write("device memory mismatch")
            case == Status.MISSING_KERNEL:
                writer.write("missing kernel")
            case == Status.MISALIGNED:
                writer.write("misaligned operand")
            case == Status.MISSING_LIBRARY:
                writer.write("header-only build")
            case == Status.UNSUPPORTED:
                writer.write("left out of this build")
            case == Status.LIBRARY_MISSING:
                writer.write("missing library")
            case == Status.SYMBOL_MISSING:
                writer.write("missing symbol")
            case == Status.VERSION_MISMATCH:
                writer.write("another major version")
            case _:
                writer.write("status ", self.status.code)
        writer.write(" [", self.detail, "]")


@inline(.always)
def _check(code: c_int, verb: StaticString) raises Error:
    if code != 0:
        raise Error(Status(code), verb)


@inline(.always)
def _require(holds: Bool, verb: StaticString) raises Error:
    """Refuses shapes that contradict each other, which C cannot see from pointers."""
    if not holds:
        raise Error(Status.UNEXPECTED_DIMENSIONS, verb)


# endregion Statuses

# region Kinds


@fieldwise_init
struct ScalarKind(Equatable, ImplicitlyCopyable, TrivialRegisterPassable):
    """The type of numbers a verb reads or writes, coded as `nk_dtype_t`.

    Kinds Mojo has no `DType` for are stored in `UInt8`: `U1X8`, `U4X2`, `I4X2`, `E2M1X2`, `E2M3`,
    `E3M2` and the codes of block-scaled formats. Name them as `dot[kind=ScalarKind.U1X8](a, b, cpu)`.
    """

    var code: c_int
    """The `nk_dtype_t` value."""
    comptime UNKNOWN = Self(0)
    """No kind at all."""
    comptime F64C = Self(1 << 20)
    """Complex pairs of `F64`."""
    comptime F32C = Self(1 << 21)
    """Complex pairs of `F32`."""
    comptime BF16C = Self(1 << 23)
    """Complex pairs of `BF16`."""
    comptime F16C = Self(1 << 22)
    """Complex pairs of `F16`."""
    comptime F64 = Self(1 << 10)
    """Double precision."""
    comptime F32 = Self(1 << 11)
    """Single precision."""
    comptime BF16 = Self(1 << 13)
    """Brain floats of 8 exponent bits."""
    comptime F16 = Self(1 << 12)
    """Half precision."""
    comptime E5M2 = Self(1 << 15)
    """FP8 of 5 exponent bits."""
    comptime E4M3 = Self(1 << 14)
    """FP8 of 4 exponent bits, without infinities."""
    comptime E3M2 = Self(1 << 19)
    """FP6 of 3 exponent bits, one per byte."""
    comptime E2M3 = Self(1 << 18)
    """FP6 of 2 exponent bits, one per byte."""
    comptime E2M1X2 = Self(1 << 24)
    """Two FP4 codes of 2 exponent bits per byte."""
    comptime UE8M0 = Self(1 << 25)
    """Unsigned power-of-two scales of the MX formats."""
    comptime UE4M3 = Self(1 << 26)
    """Unsigned scales of NVFP4."""
    comptime NVFP4 = Self(1 << 24 | 1 << 26)
    """`E2M1X2` codes in blocks of 16, under `UE4M3` scales and one `F32` scale."""
    comptime MXFP8E5M2 = Self(1 << 15 | 1 << 25)
    """`E5M2` codes in blocks of 32, under `UE8M0` scales."""
    comptime MXFP8E4M3 = Self(1 << 14 | 1 << 25)
    """`E4M3` codes in blocks of 32, under `UE8M0` scales."""
    comptime MXFP6E3M2 = Self(1 << 19 | 1 << 25)
    """`E3M2` codes in blocks of 32, under `UE8M0` scales."""
    comptime MXFP6E2M3 = Self(1 << 18 | 1 << 25)
    """`E2M3` codes in blocks of 32, under `UE8M0` scales."""
    comptime MXFP4 = Self(1 << 24 | 1 << 25)
    """`E2M1X2` codes in blocks of 32, under `UE8M0` scales."""
    comptime MXINT8 = Self(1 << 2 | 1 << 25)
    """`I8` codes in blocks of 32, under `UE8M0` scales."""
    comptime I64 = Self(1 << 5)
    """Signed 64-bit integers."""
    comptime U64 = Self(1 << 9)
    """Unsigned 64-bit integers."""
    comptime I32 = Self(1 << 4)
    """Signed 32-bit integers."""
    comptime U32 = Self(1 << 8)
    """Unsigned 32-bit integers."""
    comptime I16 = Self(1 << 3)
    """Signed 16-bit integers."""
    comptime U16 = Self(1 << 7)
    """Unsigned 16-bit integers."""
    comptime I8 = Self(1 << 2)
    """Signed bytes."""
    comptime U8 = Self(1 << 6)
    """Unsigned bytes."""
    comptime I4X2 = Self(1 << 16)
    """Two signed 4-bit integers per byte."""
    comptime U4X2 = Self(1 << 17)
    """Two unsigned 4-bit integers per byte."""
    comptime U1X8 = Self(1 << 1)
    """Eight bits per byte."""

    @staticmethod
    def of[dtype: DType]() -> Self:
        """The kind that stores `dtype`, or `UNKNOWN` for one no kernel reads.

        Parameters:
            dtype: The element type, whose bytes stand for one value each.

        Returns:
            The matching kind.
        """
        match dtype:
            case == DType.float64:
                return Self.F64
            case == DType.float32:
                return Self.F32
            case == DType.bfloat16:
                return Self.BF16
            case == DType.float16:
                return Self.F16
            case == DType.float8_e5m2:
                return Self.E5M2
            case == DType.float8_e4m3fn:
                return Self.E4M3
            case == DType.int64:
                return Self.I64
            case == DType.uint64:
                return Self.U64
            case == DType.int32:
                return Self.I32
            case == DType.uint32:
                return Self.U32
            case == DType.int16:
                return Self.I16
            case == DType.uint16:
                return Self.U16
            case == DType.int8:
                return Self.I8
            case == DType.uint8:
                return Self.U8
            case _:
                return Self.UNKNOWN

    @staticmethod
    def of_complex[dtype: DType]() -> Self:
        """The kind that stores complex pairs of `dtype`, or `UNKNOWN`.

        Parameters:
            dtype: The type of the real and the imaginary part.

        Returns:
            The matching kind.
        """
        match dtype:
            case == DType.float64:
                return Self.F64C
            case == DType.float32:
                return Self.F32C
            case == DType.bfloat16:
                return Self.BF16C
            case == DType.float16:
                return Self.F16C
            case _:
                return Self.UNKNOWN

    def block_dimensions(self) -> Int:
        """Dimensions sharing one scale, zero for kinds without scales."""
        if self == Self.NVFP4:
            return 16
        var scaled = self.code & Self.UE8M0.code and self != Self.UE8M0
        return 32 if scaled else 0

    def bits_per_dimension(self) -> Int:
        """Bits one dimension takes, its share of a block's scale left out."""
        if self.block_dimensions():
            return 4 if self.code & Self.E2M1X2.code else 8
        match self:
            case == Self.F64C:
                return 128
            case == Self.F32C | Self.F64 | Self.I64 | Self.U64:
                return 64
            case == Self.F16C | Self.BF16C | Self.F32 | Self.I32 | Self.U32:
                return 32
            case == Self.F16 | Self.BF16 | Self.I16 | Self.U16:
                return 16
            case == Self.I4X2 | Self.U4X2 | Self.E2M1X2:
                return 4
            case == Self.U1X8:
                return 1
            case _:
                return 8

    def dimensions_in(self, bytes: Int) -> Int:
        """Dimensions `bytes` of this kind's elements hold.

        Args:
            bytes: The size of the elements.

        Returns:
            The count every verb of C takes.
        """
        return bytes * 8 // self.bits_per_dimension()

    def bytes_for(self, dimensions: Int) -> Int:
        """Bytes that hold `dimensions` of this kind, rounded up to whole ones.

        Args:
            dimensions: The count of dimensions.

        Returns:
            The size of their elements.
        """
        return (dimensions * self.bits_per_dimension() + 7) // 8


def _is_plain(kind: ScalarKind) -> Bool:
    """Whether elements lie back to back and are real, unlike complex pairs and block-scaled planes."""
    var paired = (
        kind == ScalarKind.F64C or kind == ScalarKind.F32C or kind == ScalarKind.F16C or kind == ScalarKind.BF16C
    )
    return not paired and not kind.block_dimensions()


def _stores[dtype: DType, kind: ScalarKind]() -> Bool:
    """Whether each element of `dtype` holds one value of a plain `kind`, or one byte of packed ones."""
    return _is_plain(kind) and size_of[Scalar[dtype]]() * 8 == max(kind.bits_per_dimension(), 8)


def _is_double(kind: ScalarKind) -> Bool:
    return kind == ScalarKind.F64 or kind == ScalarKind.F32 or kind == ScalarKind.F64C or kind == ScalarKind.F32C


def _is_signed_integer(kind: ScalarKind) -> Bool:
    match kind:
        case == ScalarKind.I64 | ScalarKind.I32 | ScalarKind.I16 | ScalarKind.I8 | ScalarKind.I4X2:
            return True
        case _:
            return False


def _is_unsigned_integer(kind: ScalarKind) -> Bool:
    match kind:
        case == ScalarKind.U64 | ScalarKind.U32 | ScalarKind.U16 | ScalarKind.U8 | ScalarKind.U4X2 | ScalarKind.U1X8:
            return True
        case _:
            return False


def widened_output(kind: ScalarKind) -> DType:
    """What distances of `kind` are measured in: `Float64` for `F64` and `F32`, `Float32` for the rest.

    Args:
        kind: The kind of the inputs.

    Returns:
        The type of the results.
    """
    return DType.float64 if _is_double(kind) else DType.float32


def dot_output(kind: ScalarKind) -> DType:
    """What dot products of `kind` add up in, as C's `nk_dot_output_dtype` answers.

    Args:
        kind: The kind of the inputs.

    Returns:
        The type of the products.
    """
    if _is_signed_integer(kind):
        return DType.int32
    if _is_unsigned_integer(kind):
        return DType.uint32
    return widened_output(kind)


# endregion Kinds

# region Capabilities


@fieldwise_init
struct Capability(Equatable, ImplicitlyCopyable, TrivialRegisterPassable):
    """A mask of instruction sets and GPU generations: `nk_capability_t`."""

    var bits: UInt64
    """One bit per capability."""
    comptime ANY = Self(UInt64.max)
    """Every capability."""
    comptime CPUS = Self((1 << 48) - 1)
    """Every CPU capability."""
    comptime SERIAL = Self(1 << 0)
    """Serial (non-SIMD) fallback capability. Always available."""
    comptime NEON = Self(1 << 1)
    """Arm NEON, the AArch64 Advanced SIMD baseline."""
    comptime NEONHALF = Self(1 << 2)
    """NEON with half-precision arithmetic, FEAT_FP16."""
    comptime NEONBFDOT = Self(1 << 3)
    """NEON with BFloat16 dot products, FEAT_BF16."""
    comptime NEONFHM = Self(1 << 4)
    """NEON with half-precision multiply-accumulate into single precision, FEAT_FHM."""
    comptime NEONSDOT = Self(1 << 5)
    """NEON with 8-bit integer dot products, FEAT_DotProd."""
    comptime NEONFP8 = Self(1 << 6)
    """NEON with FP8 dot products, FEAT_FP8DOT4."""
    comptime SVE = Self(1 << 7)
    """Arm Scalable Vector Extension."""
    comptime SVEHALF = Self(1 << 8)
    """SVE with half-precision arithmetic."""
    comptime SVESDOT = Self(1 << 9)
    """SVE with 8-bit integer matrix multiplies, FEAT_I8MM."""
    comptime SVEBFDOT = Self(1 << 10)
    """SVE with BFloat16 dot products."""
    comptime SVE2 = Self(1 << 11)
    """Arm SVE2."""
    comptime SME = Self(1 << 12)
    """Arm Scalable Matrix Extension."""
    comptime SMEF64 = Self(1 << 13)
    """SME with double-precision outer products, FEAT_SME_F64F64."""
    comptime SMEBI32 = Self(1 << 14)
    """SME with binary outer products into 32-bit integers, SME_BI32I32."""
    comptime HASWELL = Self(1 << 15)
    """AVX2, FMA, F16C, BMI1 and BMI2, as on Intel Haswell."""
    comptime ALDER = Self(1 << 16)
    """`HASWELL` plus AVX-VNNI, as on Intel Alder Lake."""
    comptime SIERRA = Self(1 << 17)
    """`ALDER` plus AVX-VNNI-INT8, as on Intel Sierra Forest."""
    comptime SKYLAKE = Self(1 << 18)
    """`HASWELL` plus AVX-512 F, DQ, BW and VL, as on Intel Skylake-X."""
    comptime ICELAKE = Self(1 << 19)
    """`SKYLAKE` plus AVX-512 VNNI, IFMA, BITALG, VBMI, VBMI2 and VPOPCNTDQ."""
    comptime GENOA = Self(1 << 20)
    """`SKYLAKE` plus AVX-512 BF16 and VNNI, as on AMD Genoa."""
    comptime TURIN = Self(1 << 21)
    """`GENOA` plus AVX-512 VBMI2 and VP2INTERSECT, as on AMD Turin."""
    comptime SAPPHIRE = Self(1 << 22)
    """`SKYLAKE` plus AVX-512 FP16, as on Intel Sapphire Rapids."""
    comptime DIAMOND = Self(1 << 23)
    """`SAPPHIRE` plus AVX10.2, as on Intel Diamond Rapids."""
    comptime SAPPHIREAMX = Self(1 << 24)
    """`SAPPHIRE` and `GENOA` plus AMX tiles with BF16 and INT8."""
    comptime GRANITEAMX = Self(1 << 25)
    """`SAPPHIREAMX` plus AMX-FP16, as on Intel Granite Rapids."""
    comptime DIAMONDAMX = Self(1 << 26)
    """`SAPPHIREAMX` plus AMX-FP8 and AMX-AVX512, as on Intel Diamond Rapids."""
    comptime RVV = Self(1 << 27)
    """RISC-V Vector extension."""
    comptime RVVBF16 = Self(1 << 28)
    """RVV with BFloat16 widening multiply-accumulate, Zvfbfwma."""
    comptime RVVHALF = Self(1 << 29)
    """RVV with half-precision arithmetic, Zvfh."""
    comptime RVVBB = Self(1 << 30)
    """RVV with basic bit manipulation, Zvbb."""
    comptime V128 = Self(1 << 31)
    """WebAssembly 128-bit SIMD."""
    comptime V128RELAXED = Self(1 << 32)
    """WebAssembly Relaxed SIMD."""
    comptime POWERVSX = Self(1 << 33)
    """IBM Power VSX at ISA 3.0, as on POWER9."""
    comptime LOONGSONASX = Self(1 << 34)
    """LoongArch LASX 256-bit SIMD."""
    comptime POWERMMA = Self(1 << 35)
    """`POWERVSX` plus the ISA 3.1 Matrix-Multiply Assist accumulators, as on POWER10."""
    comptime CUDA = Self(1 << 48)
    """NVIDIA baseline, which runs on every CUDA device."""
    comptime AMPERE = Self(1 << 49)
    """NVIDIA `mma.sync` tensor cores, as on A100, RTX 30 and every later GPU."""
    comptime ADA = Self(1 << 50)
    """NVIDIA FP8 `mma.sync`, as on L4, L40S, RTX 40 and every later GPU."""
    comptime HOPPER = Self(1 << 51)
    """NVIDIA Hopper `wgmma`, as on H100, H200 and GH200."""
    comptime BLACKWELL = Self(1 << 52)
    """NVIDIA datacenter Blackwell `tcgen05`, as on B200, GB200, B300 and GB300."""
    comptime BLACKWELLRTX = Self(1 << 53)
    """NVIDIA FP6 and FP4 `mma.sync` of compute capability 12.x, as on RTX 50 and DGX Spark."""
    comptime BLACKWELLULTRA = Self(1 << 54)
    """NVIDIA Blackwell Ultra `tcgen05.ld.red`, as on B300 and GB300."""
    comptime ROCM = Self(1 << 56)
    """AMD baseline, which runs on every ROCm device."""
    comptime CDNA3 = Self(1 << 57)
    """AMD MFMA over BF16, F16 and I8, as on MI300X, MI300A and MI325X."""
    comptime CDNA4 = Self(1 << 58)
    """AMD MFMA over FP8, FP6 and FP4, as on MI350X and MI355X."""
    comptime CDNA5 = Self(1 << 59)
    """AMD WMMA over FP8, FP6 and FP4, as on MI450X, MI455X and MI430X."""
    comptime METAL = Self(1 << 60)
    """Apple baseline, which runs on every Metal device."""
    comptime APPLE9 = Self(1 << 61)
    """Apple GPU family 9, as on M3 and M4."""
    comptime APPLE10 = Self(1 << 62)
    """Apple GPU family 10, as on M5."""

    def __or__(self, other: Self) -> Self:
        """Every capability of either mask.

        Args:
            other: The other mask.

        Returns:
            Their union.
        """
        return Self(self.bits | other.bits)

    def __and__(self, other: Self) -> Self:
        """The capabilities both masks hold.

        Args:
            other: The other mask.

        Returns:
            Their intersection.
        """
        return Self(self.bits & other.bits)

    def contains(self, other: Self) -> Bool:
        """Whether this mask holds every capability of `other`.

        Args:
            other: The capabilities to look for.

        Returns:
            True when none is missing.
        """
        return self.bits & other.bits == other.bits


# endregion Capabilities

# region Workspaces


@fieldwise_init
struct WorkspaceShape(Defaultable, Equatable, ImplicitlyCopyable, TrivialRegisterPassable):
    """How many bytes of one kind of memory a call takes: `nk_workspace_shape_t`."""

    var fastest_bytes: Size
    """The size to allocate by default; zero when the call takes none."""
    var smallest_bytes: Size
    """The least accepted; zero when a slower path runs without it."""
    var bytes_per_slot: Size
    """Bytes per additional unit of concurrent work, zero for a fixed size."""

    def __init__(out self):
        """A block no call takes."""
        self.fastest_bytes = 0
        self.smallest_bytes = 0
        self.bytes_per_slot = 0


@fieldwise_init
struct Workspace(Defaultable, Equatable, ImplicitlyCopyable, TrivialRegisterPassable):
    """The scratch or pack a call sizes, one shape per side of its stream: `nk_workspace_t`."""

    var host: WorkspaceShape
    """Pages the calling thread uses without waiting for the stream."""
    var device: WorkspaceShape
    """Memory where the stream computes, host pages on the CPU."""

    def __init__(out self):
        """A record no call has filled."""
        self.host = WorkspaceShape()
        self.device = WorkspaceShape()


# endregion Workspaces

# region Views


@fieldwise_init
struct _MatrixShape(ImplicitlyCopyable, TrivialRegisterPassable):
    """The shape of a view of either family."""

    var rows: Int
    var columns: Int
    var stride_bytes: Int


trait _ReadableMatrix(ImplicitlyCopyable):
    """A plain or a block-scaled view, for the verbs that read both."""

    comptime stored: ScalarKind

    def _shape(self) -> _MatrixShape:
        ...

    def _address(ref self) -> Input:
        """What C takes: the first element, or the reference a block-scaled view holds."""
        ...


trait _WritableMatrix(ImplicitlyCopyable):
    """A plain or a block-scaled span, for the verbs that write both."""

    comptime stored: ScalarKind

    def _shape(self) -> _MatrixShape:
        ...

    def _output(ref self) -> Output:
        """What C takes: the first element, or the reference a block-scaled span holds."""
        ...


@fieldwise_init
struct _BlockScaledReference[mut: Bool, //, origin: Origin[mut=mut], untracked: Origin[mut=mut]](ImplicitlyCopyable):
    """C's `nk_nvfp4_cref_t`, whose first two fields are every MX format's reference.

    The codes alone carry the origin, as Mojo refuses to pass one mutable origin twice.
    """

    var elements: Pointer[NoneType, Self.origin]
    var scales: Pointer[NoneType, Self.untracked]
    var tensor_scale: Optional[Pointer[NoneType, Self.untracked]]


struct MatrixView[kind: ScalarKind = ScalarKind.UNKNOWN, origin: ImmOrigin = ImmUntrackedOrigin](_ReadableMatrix):
    """Rows of a plain kind to read, a stride of bytes apart.

    Parameters:
        kind: The plain kind of the elements.
        origin: Where they live.
    """

    comptime stored = Self.kind

    var _elements: Pointer[NoneType, Self.origin]
    var rows: Int
    """The number of rows."""
    var columns: Int
    """The dimensions of each row."""
    var stride_bytes: Int
    """Bytes from one row to the next."""

    def __init__(
        out self,
        *,
        unsafe_elements: Pointer[NoneType, Self.origin],
        rows: Int,
        columns: Int,
        stride_bytes: Int,
    ):
        """Views rows by address, as for device memory another library allocated.

        Args:
            unsafe_elements: The first row.
            rows: The number of rows.
            columns: The dimensions of each row.
            stride_bytes: Bytes from one row to the next.
        """
        comptime assert not Self.kind.block_dimensions(), "block-scaled rows take a `BlockScaledMatrixView`"
        self._elements = unsafe_elements
        self.rows = rows
        self.columns = columns
        self.stride_bytes = stride_bytes

    @staticmethod
    def of[
        dtype: DType, values_origin: ImmOrigin, //, stored: ScalarKind = ScalarKind.of[dtype]()
    ](values: Span[Scalar[dtype], values_origin], columns: Int) raises Error -> MatrixView[stored, values_origin]:
        """Views rows laid back to back.

        Parameters:
            dtype: The type the elements are stored in, inferred.
            values_origin: Where they live, inferred.
            stored: The kind they stand for, like `U1X8` for bits kept in bytes.

        Args:
            values: Every row.
            columns: The dimensions of each row.

        Returns:
            The view.

        Raises:
            `UNEXPECTED_DIMENSIONS` unless the values divide into whole rows.
        """
        var stride_bytes = stored.bytes_for(columns)
        var bytes = len(values) * size_of[Scalar[dtype]]()
        _require(columns > 0 and bytes % stride_bytes == 0, "MatrixView.of")
        return MatrixView[stored, values_origin](
            unsafe_elements=values.unsafe_ptr().unsafe_bitcast[NoneType](),
            rows=bytes // stride_bytes,
            columns=columns,
            stride_bytes=stride_bytes,
        )

    def rows_between(self, begin: Int, end: Int) raises Error -> Self:
        """The rows from `begin` up to `end`, as threads split a matrix.

        Args:
            begin: The first row.
            end: The row after the last.

        Returns:
            A view of the same memory.

        Raises:
            `UNEXPECTED_DIMENSIONS` for a range past the rows.
        """
        _require(0 <= begin and begin <= end and end <= self.rows, "MatrixView.rows_between")
        return Self(
            unsafe_elements=_advanced(self._elements, begin * self.stride_bytes),
            rows=end - begin,
            columns=self.columns,
            stride_bytes=self.stride_bytes,
        )

    @inline(.always)
    def _shape(self) -> _MatrixShape:
        return _MatrixShape(self.rows, self.columns, self.stride_bytes)

    @inline(.always)
    def _address(ref self) -> Input:
        return self._elements.unsafe_origin_cast[ImmAnyOrigin]()


struct BlockScaledMatrixView[kind: ScalarKind, origin: ImmOrigin = ImmUntrackedOrigin](_ReadableMatrix):
    """Rows of codes to read, with a scale per block. A vector is a matrix of one row.

    Parameters:
        kind: The block-scaled kind.
        origin: Where codes and scales live.
    """

    comptime stored = Self.kind

    var _reference: _BlockScaledReference[Self.origin, ImmUntrackedOrigin]
    var rows: Int
    """The number of rows."""
    var columns: Int
    """The dimensions of each row, in whole blocks."""
    var stride_bytes: Int
    """Bytes from the codes of one row to the next, where scales advance by as many blocks."""

    def __init__(
        out self,
        *,
        unsafe_codes: Pointer[NoneType, Self.origin],
        unsafe_scales: Pointer[NoneType, ImmUntrackedOrigin],
        unsafe_tensor_scale: Optional[Pointer[NoneType, ImmUntrackedOrigin]] = None,
        rows: Int,
        columns: Int,
        stride_bytes: Int,
    ):
        """Views rows by address, as for device memory another library allocated.

        Args:
            unsafe_codes: The codes of the first row.
            unsafe_scales: Its scales, one per block.
            unsafe_tensor_scale: NVFP4's scale of the whole tensor, 1 without it.
            rows: The number of rows.
            columns: The dimensions of each row, in whole blocks.
            stride_bytes: Bytes from the codes of one row to the next.
        """
        comptime assert Self.kind.block_dimensions() > 0, "only block-scaled kinds have scales"
        self._reference = _BlockScaledReference(unsafe_codes, unsafe_scales, unsafe_tensor_scale)
        self.rows = rows
        self.columns = columns
        self.stride_bytes = stride_bytes

    @staticmethod
    def of[
        dtype: DType, codes_origin: ImmOrigin, scales_origin: ImmOrigin, //
    ](
        codes: Span[Scalar[dtype], codes_origin],
        scales: Span[UInt8, scales_origin],
        columns: Int,
    ) raises Error -> BlockScaledMatrixView[Self.kind, origin_of(codes_origin, scales_origin)]:
        """Views rows whose codes and scales each lie back to back.

        Parameters:
            dtype: The type the codes are stored in, inferred.
            codes_origin: Where the codes live, inferred.
            scales_origin: Where the scales live, inferred.

        Args:
            codes: The codes of every row.
            scales: The scales of every row, one per block.
            columns: The dimensions of each row, in whole blocks.

        Returns:
            The view.

        Raises:
            `UNEXPECTED_DIMENSIONS` unless both divide into the same whole rows of whole blocks.
        """
        comptime block = Self.kind.block_dimensions()
        var stride_bytes = Self.kind.bytes_for(columns)
        var bytes = len(codes) * size_of[Scalar[dtype]]()
        _require(columns > 0 and columns % block == 0 and bytes % stride_bytes == 0, "BlockScaledMatrixView.of")
        _require(Self.kind.dimensions_in(bytes) == len(scales) * block, "BlockScaledMatrixView.of")
        comptime both = origin_of(codes_origin, scales_origin)
        return BlockScaledMatrixView[Self.kind, both](
            unsafe_codes=codes.unsafe_ptr().unsafe_bitcast[NoneType]().unsafe_origin_cast[both](),
            unsafe_scales=scales.unsafe_ptr().unsafe_bitcast[NoneType]().unsafe_origin_cast[ImmUntrackedOrigin](),
            rows=bytes // stride_bytes,
            columns=columns,
            stride_bytes=stride_bytes,
        )

    def with_tensor_scale[
        scale_origin: ImmOrigin, //
    ](self, tensor_scale: Span[Float32, scale_origin]) raises Error -> BlockScaledMatrixView[
        Self.kind, origin_of(Self.origin, scale_origin)
    ]:
        """Adds NVFP4's scale of the whole tensor, which multiplies every value, and is 1 without this call.

        Parameters:
            scale_origin: Where the scale lives, inferred.

        Args:
            tensor_scale: That one number.

        Returns:
            The same rows, borrowing the scale too.

        Raises:
            `UNEXPECTED_DIMENSIONS` unless the span holds one number.
        """
        comptime assert Self.kind == ScalarKind.NVFP4, "only NVFP4 scales a whole tensor"
        _require(len(tensor_scale) == 1, "BlockScaledMatrixView.with_tensor_scale")
        comptime both = origin_of(Self.origin, scale_origin)
        return BlockScaledMatrixView[Self.kind, both](
            unsafe_codes=self._reference.elements.unsafe_origin_cast[both](),
            unsafe_scales=self._reference.scales,
            unsafe_tensor_scale=tensor_scale.unsafe_ptr()
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[ImmUntrackedOrigin](),
            rows=self.rows,
            columns=self.columns,
            stride_bytes=self.stride_bytes,
        )

    def rows_between(self, begin: Int, end: Int) raises Error -> Self:
        """The rows from `begin` up to `end`, as threads split a matrix.

        Args:
            begin: The first row.
            end: The row after the last.

        Returns:
            A view of the same codes, scales and scale of the tensor.

        Raises:
            `UNEXPECTED_DIMENSIONS` for a range past the rows.
        """
        _require(0 <= begin and begin <= end and end <= self.rows, "BlockScaledMatrixView.rows_between")
        var codes_bytes = begin * self.stride_bytes
        var blocks = Self.kind.dimensions_in(codes_bytes) // Self.kind.block_dimensions()
        return Self(
            unsafe_codes=_advanced(self._reference.elements, codes_bytes),
            unsafe_scales=_advanced(self._reference.scales, blocks),
            unsafe_tensor_scale=self._reference.tensor_scale,
            rows=end - begin,
            columns=self.columns,
            stride_bytes=self.stride_bytes,
        )

    @inline(.always)
    def _shape(self) -> _MatrixShape:
        return _MatrixShape(self.rows, self.columns, self.stride_bytes)

    @inline(.always)
    def _address(ref self) -> Input:
        return _input_slot(self._reference)


struct MatrixSpan[kind: ScalarKind = ScalarKind.UNKNOWN, origin: MutOrigin = MutUntrackedOrigin](_WritableMatrix):
    """Rows of a plain kind to write, a stride of bytes apart.

    Parameters:
        kind: The plain kind of the elements.
        origin: Where they live.
    """

    comptime stored = Self.kind

    var _elements: Pointer[NoneType, Self.origin]
    var rows: Int
    """The number of rows."""
    var columns: Int
    """The dimensions of each row."""
    var stride_bytes: Int
    """Bytes from one row to the next."""

    def __init__(
        out self,
        *,
        unsafe_elements: Pointer[NoneType, Self.origin],
        rows: Int,
        columns: Int,
        stride_bytes: Int,
    ):
        """Views rows by address, as for device memory another library allocated.

        Args:
            unsafe_elements: The first row.
            rows: The number of rows.
            columns: The dimensions of each row.
            stride_bytes: Bytes from one row to the next.
        """
        comptime assert not Self.kind.block_dimensions(), "block-scaled rows take a `BlockScaledMatrixSpan`"
        self._elements = unsafe_elements
        self.rows = rows
        self.columns = columns
        self.stride_bytes = stride_bytes

    @staticmethod
    def of[
        dtype: DType, values_origin: MutOrigin, //, stored: ScalarKind = ScalarKind.of[dtype]()
    ](values: Span[Scalar[dtype], values_origin], columns: Int) raises Error -> MatrixSpan[stored, values_origin]:
        """Views rows laid back to back.

        Parameters:
            dtype: The type the elements are stored in, inferred.
            values_origin: Where they live, inferred.
            stored: The kind they stand for, like `U1X8` for bits kept in bytes.

        Args:
            values: Every row.
            columns: The dimensions of each row.

        Returns:
            The span.

        Raises:
            `UNEXPECTED_DIMENSIONS` unless the values divide into whole rows.
        """
        var stride_bytes = stored.bytes_for(columns)
        var bytes = len(values) * size_of[Scalar[dtype]]()
        _require(columns > 0 and bytes % stride_bytes == 0, "MatrixSpan.of")
        return MatrixSpan[stored, values_origin](
            unsafe_elements=values.unsafe_ptr().unsafe_bitcast[NoneType](),
            rows=bytes // stride_bytes,
            columns=columns,
            stride_bytes=stride_bytes,
        )

    def rows_between(self, begin: Int, end: Int) raises Error -> Self:
        """The rows from `begin` up to `end`, as threads split a matrix.

        Args:
            begin: The first row.
            end: The row after the last.

        Returns:
            A span of the same memory.

        Raises:
            `UNEXPECTED_DIMENSIONS` for a range past the rows.
        """
        _require(0 <= begin and begin <= end and end <= self.rows, "MatrixSpan.rows_between")
        return Self(
            unsafe_elements=_advanced(self._elements, begin * self.stride_bytes),
            rows=end - begin,
            columns=self.columns,
            stride_bytes=self.stride_bytes,
        )

    @inline(.always)
    def _shape(self) -> _MatrixShape:
        return _MatrixShape(self.rows, self.columns, self.stride_bytes)

    @inline(.always)
    def _output(ref self) -> Output:
        return self._elements.unsafe_origin_cast[MutAnyOrigin]()


struct BlockScaledMatrixSpan[kind: ScalarKind, origin: MutOrigin = MutUntrackedOrigin](_WritableMatrix):
    """Rows of codes to write, with a scale per block.

    Parameters:
        kind: The block-scaled kind.
        origin: Where codes and scales live.
    """

    comptime stored = Self.kind

    var _reference: _BlockScaledReference[Self.origin, MutUntrackedOrigin]
    var rows: Int
    """The number of rows."""
    var columns: Int
    """The dimensions of each row, in whole blocks."""
    var stride_bytes: Int
    """Bytes from the codes of one row to the next, where scales advance by as many blocks."""

    def __init__(
        out self,
        *,
        unsafe_codes: Pointer[NoneType, Self.origin],
        unsafe_scales: Pointer[NoneType, MutUntrackedOrigin],
        unsafe_tensor_scale: Optional[Pointer[NoneType, MutUntrackedOrigin]] = None,
        rows: Int,
        columns: Int,
        stride_bytes: Int,
    ):
        """Views rows by address, as for device memory another library allocated.

        Args:
            unsafe_codes: The codes of the first row.
            unsafe_scales: Its scales, one per block.
            unsafe_tensor_scale: NVFP4's scale of the whole tensor, 1 without it.
            rows: The number of rows.
            columns: The dimensions of each row, in whole blocks.
            stride_bytes: Bytes from the codes of one row to the next.
        """
        comptime assert Self.kind.block_dimensions() > 0, "only block-scaled kinds have scales"
        self._reference = _BlockScaledReference(unsafe_codes, unsafe_scales, unsafe_tensor_scale)
        self.rows = rows
        self.columns = columns
        self.stride_bytes = stride_bytes

    @staticmethod
    def of[
        dtype: DType, codes_origin: MutOrigin, scales_origin: MutOrigin, //
    ](
        codes: Span[Scalar[dtype], codes_origin],
        scales: Span[UInt8, scales_origin],
        columns: Int,
    ) raises Error -> BlockScaledMatrixSpan[Self.kind, origin_of(codes_origin, scales_origin)]:
        """Views rows whose codes and scales each lie back to back.

        Parameters:
            dtype: The type the codes are stored in, inferred.
            codes_origin: Where the codes live, inferred.
            scales_origin: Where the scales live, inferred.

        Args:
            codes: The codes of every row.
            scales: The scales of every row, one per block.
            columns: The dimensions of each row, in whole blocks.

        Returns:
            The span.

        Raises:
            `UNEXPECTED_DIMENSIONS` unless both divide into the same whole rows of whole blocks.
        """
        comptime block = Self.kind.block_dimensions()
        var stride_bytes = Self.kind.bytes_for(columns)
        var bytes = len(codes) * size_of[Scalar[dtype]]()
        _require(columns > 0 and columns % block == 0 and bytes % stride_bytes == 0, "BlockScaledMatrixSpan.of")
        _require(Self.kind.dimensions_in(bytes) == len(scales) * block, "BlockScaledMatrixSpan.of")
        comptime both = origin_of(codes_origin, scales_origin)
        return BlockScaledMatrixSpan[Self.kind, both](
            unsafe_codes=codes.unsafe_ptr().unsafe_bitcast[NoneType]().unsafe_origin_cast[both](),
            unsafe_scales=scales.unsafe_ptr().unsafe_bitcast[NoneType]().unsafe_origin_cast[MutUntrackedOrigin](),
            rows=bytes // stride_bytes,
            columns=columns,
            stride_bytes=stride_bytes,
        )

    def with_tensor_scale[
        scale_origin: MutOrigin, //
    ](self, tensor_scale: Span[Float32, scale_origin]) raises Error -> BlockScaledMatrixSpan[
        Self.kind, origin_of(Self.origin, scale_origin)
    ]:
        """Adds NVFP4's scale of the whole tensor, which a CPU `cast` derives and `rmscast` reads, and is 1 without it.

        Parameters:
            scale_origin: Where the scale lives, inferred.

        Args:
            tensor_scale: That one number.

        Returns:
            The same rows, borrowing the scale too.

        Raises:
            `UNEXPECTED_DIMENSIONS` unless the span holds one number.
        """
        comptime assert Self.kind == ScalarKind.NVFP4, "only NVFP4 scales a whole tensor"
        _require(len(tensor_scale) == 1, "BlockScaledMatrixSpan.with_tensor_scale")
        comptime both = origin_of(Self.origin, scale_origin)
        return BlockScaledMatrixSpan[Self.kind, both](
            unsafe_codes=self._reference.elements.unsafe_origin_cast[both](),
            unsafe_scales=self._reference.scales,
            unsafe_tensor_scale=tensor_scale.unsafe_ptr()
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUntrackedOrigin](),
            rows=self.rows,
            columns=self.columns,
            stride_bytes=self.stride_bytes,
        )

    def rows_between(self, begin: Int, end: Int) raises Error -> Self:
        """The rows from `begin` up to `end`, as threads split a matrix.

        A CPU `cast` into NVFP4 rows derives the scale all rows share, so cast a tensor in one call.

        Args:
            begin: The first row.
            end: The row after the last.

        Returns:
            A span of the same codes, scales and scale of the tensor.

        Raises:
            `UNEXPECTED_DIMENSIONS` for a range past the rows.
        """
        _require(0 <= begin and begin <= end and end <= self.rows, "BlockScaledMatrixSpan.rows_between")
        var codes_bytes = begin * self.stride_bytes
        var blocks = Self.kind.dimensions_in(codes_bytes) // Self.kind.block_dimensions()
        return Self(
            unsafe_codes=_advanced(self._reference.elements, codes_bytes),
            unsafe_scales=_advanced(self._reference.scales, blocks),
            unsafe_tensor_scale=self._reference.tensor_scale,
            rows=end - begin,
            columns=self.columns,
            stride_bytes=self.stride_bytes,
        )

    @inline(.always)
    def _shape(self) -> _MatrixShape:
        return _MatrixShape(self.rows, self.columns, self.stride_bytes)

    @inline(.always)
    def _output(ref self) -> Output:
        return _input_slot(self._reference).unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]()


@inline(.always)
def _advanced[
    mut: Bool, //, origin: Origin[mut=mut]
](pointer: Pointer[NoneType, origin], bytes: Int) -> Pointer[NoneType, origin]:
    return pointer.unsafe_bitcast[UInt8]().unsafe_offset(bytes).unsafe_bitcast[NoneType]()


# endregion Views
