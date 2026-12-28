"""The loaded shared object, and every entry point resolved once into a typed function pointer.

The library is opened by name rather than linked, so a consumer builds without a linker flag. Each family
lists its symbols as literals, one per kind, beside the verb that calls them.

File: mojo/numkong/library.mojo
Author: Ash Vardanian
Date: December 28, 2026
"""

from std.ffi import OwnedDLHandle, RTLD, __fn_type_is_cabi, c_int, default_rtld
from std.memory import ArcPointer
from std.sys.info import CompilationTarget

from numkong.alignments import (
    ALIGNMENT_KERNELS,
    ALIGNMENT_WORKSPACE_KERNELS,
    AlignmentKernel,
    AlignmentWorkspaceKernel,
    SUPERPOSITION_KERNELS,
    SuperpositionKernel,
    WARPING_KERNELS,
    WARPING_WORKSPACE_KERNELS,
    WarpingKernel,
)
from numkong.attention import (
    ATTENTION_APPEND_KERNELS,
    ATTENTION_PACKED_GRADIENTS_KERNELS,
    ATTENTION_PACKED_GRADIENTS_WORKSPACE_KERNELS,
    ATTENTION_PACKED_KERNELS,
    ATTENTION_PACKED_SHAPE_KERNELS,
    ATTENTION_PACKED_WORKSPACE_KERNELS,
    ATTENTION_PACK_KERNELS,
    ATTENTION_PACK_SIZE_KERNELS,
    ATTENTION_ROPE_KERNELS,
    AttentionAppendKernel,
    AttentionPackKernel,
    AttentionPackSizeKernel,
    AttentionPackedGradientsKernel,
    AttentionPackedKernel,
    AttentionPackedShapeKernel,
    AttentionPackedWorkspaceKernel,
    AttentionRopeKernel,
)
from numkong.cast import CastKernel, ConvertKernel, ConvertScaledKernel, DECODE_KERNELS, ENCODE_KERNELS
from numkong.curved import BILINEAR_KERNELS, CurvedKernel, MAHALANOBIS_KERNELS
from numkong.devices import (
    AllocatorInit,
    ConfigureThread,
    CountDevices,
    DeviceCapabilities,
    HostCapabilities,
    MemoryCopy,
    StreamFree,
    StreamInit,
    StreamSynchronize,
)
from numkong.dot import DOT_KERNELS, PairwiseKernel, VDOT_KERNELS
from numkong.dots import (
    DOTS_PACKED_GRADIENTS_KERNELS,
    DOTS_PACKED_GRADIENTS_WORKSPACE_KERNELS,
    DOTS_PACKED_KERNELS,
    DOTS_PACKED_SHAPE_KERNELS,
    DOTS_PACKED_WORKSPACE_KERNELS,
    DOTS_PACK_KERNELS,
    DOTS_PACK_SIZE_KERNELS,
    DOTS_PACK_TRANSPOSED_KERNELS,
    DOTS_SYMMETRIC_KERNELS,
    DOTS_SYMMETRIC_WORKSPACE_KERNELS,
    DotsPackKernel,
    DotsPackSizeKernel,
    DotsPackedGradientsKernel,
    DotsPackedShapeKernel,
    PackedKernel,
    PackedWorkspaceKernel,
    SymmetricKernel,
    SymmetricWorkspaceKernel,
)
from numkong.each import (
    EACH_BLEND_KERNELS,
    EACH_CROSSENTROPY_KERNELS,
    EACH_FMA_KERNELS,
    EACH_RMSCAST_KERNELS,
    EACH_RMSNORM_GRADIENTS_KERNELS,
    EACH_RMSNORM_KERNELS,
    EACH_SCALE_KERNELS,
    EACH_SUM_KERNELS,
    EACH_SWIGLU_GRADIENTS_KERNELS,
    EACH_SWIGLU_KERNELS,
    EachBlendKernel,
    EachCrossentropyKernel,
    EachFMAKernel,
    EachRMSNormGradientsKernel,
    EachRMSNormKernel,
    EachScaleKernel,
    EachSumKernel,
    EachSwiGLUGradientsKernel,
    EachSwiGLUKernel,
)
from numkong.geospatial import (
    ClearancesPackedKernel,
    GeodesicsPackKernel,
    GeodesicsPackSizeKernel,
    GeodesicsPackedKernel,
    GeodesicsPackedShapeKernel,
    SQEUCLIDEANS3D_KERNELS,
    Sqeuclideans3dKernel,
    TerrainHeightsPackedKernel,
    TerrainPackKernel,
    TerrainPackSizeKernel,
    TerrainPackedShapeKernel,
)
from numkong.maxsim import (
    MAXSIM_PACKED_KERNELS,
    MAXSIM_PACKED_SHAPE_KERNELS,
    MAXSIM_PACK_KERNELS,
    MAXSIM_PACK_SIZE_KERNELS,
    MaxSimPackKernel,
    MaxSimPackSizeKernel,
    MaxSimPackedKernel,
    MaxSimPackedShapeKernel,
)
from numkong.probability import JENSENSHANNON_KERNELS, KULLBACKLEIBLER_KERNELS, PairwiseKernel
from numkong.reduce import (
    REDUCE_MINMAX_KERNELS,
    REDUCE_MOMENTS_KERNELS,
    ReduceMinMaxKernel,
    ReduceMomentsKernel,
)
from numkong.scalar import (
    OrderKernel,
    SaturatingKernel,
    TernaryFloat32Kernel,
    TernaryFloat64Kernel,
    TernaryUInt16Kernel,
    UnaryFloat32Kernel,
    UnaryFloat64Kernel,
    UnaryUInt16Kernel,
)
from numkong.set import HAMMING_KERNELS, JACCARD_KERNELS, PairwiseKernel
from numkong.sets import (
    HAMMINGS_PACKED_KERNELS,
    HAMMINGS_PACKED_WORKSPACE_KERNELS,
    HAMMINGS_SYMMETRIC_KERNELS,
    HAMMINGS_SYMMETRIC_WORKSPACE_KERNELS,
    JACCARDS_PACKED_KERNELS,
    JACCARDS_PACKED_WORKSPACE_KERNELS,
    JACCARDS_SYMMETRIC_KERNELS,
    JACCARDS_SYMMETRIC_WORKSPACE_KERNELS,
    PackedKernel,
    PackedWorkspaceKernel,
    SymmetricKernel,
    SymmetricWorkspaceKernel,
)
from numkong.shapes import (
    CHAMFERS_PACKED_KERNELS,
    CHAMFERS_PACKED_WORKSPACE_KERNELS,
    ChamfersPackedKernel,
    GROMOVWASSERSTEINS_PACKED_KERNELS,
    GROMOVWASSERSTEINS_PACKED_WORKSPACE_KERNELS,
    HAUSDORFFS_PACKED_KERNELS,
    HausdorffsPackedKernel,
    RMSDS_PACKED_KERNELS,
    RmsdsPackedKernel,
    SHAPES_PACKED_POSES_KERNELS,
    SHAPES_PACK_KERNELS,
    SHAPES_PACK_NORMALIZED_KERNELS,
    SHAPES_PACK_SIZE_KERNELS,
    SHAPES_UNPACK_KERNELS,
    ShapesPackKernel,
    ShapesPackSizeKernel,
    ShapesPackedPosesKernel,
    ShapesPackedShapeKernel,
    ShapesPackedWorkspaceKernel,
    ShapesUnpackKernel,
    TransportsPackedKernel,
    WARPINGPROCRUSTES_PACKED_KERNELS,
    WARPINGPROCRUSTES_PACKED_WORKSPACE_KERNELS,
    WASSERSTEINPROCRUSTES_PACKED_KERNELS,
    WASSERSTEINPROCRUSTES_PACKED_WORKSPACE_KERNELS,
)
from numkong.sparse import SPARSE_INTERSECT_KERNELS, SparseDotKernel, SparseIntersectKernel
from numkong.spatial import ANGULAR_KERNELS, EUCLIDEAN_KERNELS, PairwiseKernel, SQEUCLIDEAN_KERNELS
from numkong.spatials import (
    ANGULARS_PACKED_KERNELS,
    ANGULARS_PACKED_WORKSPACE_KERNELS,
    ANGULARS_SYMMETRIC_KERNELS,
    ANGULARS_SYMMETRIC_WORKSPACE_KERNELS,
    EUCLIDEANS_PACKED_KERNELS,
    EUCLIDEANS_PACKED_WORKSPACE_KERNELS,
    EUCLIDEANS_SYMMETRIC_KERNELS,
    EUCLIDEANS_SYMMETRIC_WORKSPACE_KERNELS,
    PackedKernel,
    PackedWorkspaceKernel,
    SymmetricKernel,
    SymmetricWorkspaceKernel,
)
from numkong.trigonometry import TRIG_ATAN_KERNELS, TRIG_COS_KERNELS, TRIG_SIN_KERNELS, TrigonometryKernel
from numkong.types import CString, Capabilities, Error, ScalarKind, Size, Status, _check, _require, _slot

comptime LIBRARY_FILE = StaticString(
    "libnumkong_shared.dylib" if CompilationTarget.is_macos() else "libnumkong_shared.so"
)
"""The name the loader searches for, in the environment's library folder first."""

comptime BINDING_MAJOR = 8
"""The major version this binding was written against; another one is refused at load."""

# region Signatures

comptime VersionPart = def() thin abi("C") -> c_int
"""`nk_version_major` and its minor and patch twins."""

comptime StatusName = def(c_int) thin abi("C") -> CString
"""`nk_status_name`."""

comptime CapabilitiesName = def(Capabilities, Pointer[UInt8, MutAnyOrigin], Size) thin abi("C") -> Size
"""`nk_capabilities_name`: the mask, and a buffer with its size."""

comptime DtypeCompiled = def(c_int) thin abi("C") -> c_int
"""`nk_dtype_compiled`."""

# endregion Signatures

# region Kernels


@fieldwise_init
struct KernelName(ImplicitlyCopyable):
    """The symbol serving one kind."""

    var kind: ScalarKind
    """The kind of the inputs, or of the output where only that varies."""
    var name: StaticString
    """The exported name."""


def _index_of(names: List[KernelName], kind: ScalarKind) -> Int:
    for index in range(len(names)):
        if names[index].kind == kind:
            return index
    return -1


@inline(.always)
def _resolve[
    Signature: TrivialRegisterPassable
](ref handle: OwnedDLHandle, name: StaticString) raises Error -> Signature:
    comptime assert __fn_type_is_cabi[Signature](), 'the signature must hold abi("C")'
    guard case .some(address) = handle.get_symbol[NoneType](name) else:
        raise Error(Status.SYMBOL_MISSING, name)
    return Pointer(to=address).unsafe_bitcast[Signature]()[]


struct Kernels[Signature: TrivialRegisterPassable, names: List[KernelName]](Movable):
    """The kernels of one verb, one per kind, all of one signature.

    Parameters:
        Signature: The C signature they share.
        names: The symbols, one per kind.
    """

    var _addresses: List[Int]

    def __init__(out self, ref handle: OwnedDLHandle) raises Error:
        """Resolves every name, or raises `SYMBOL_MISSING` for the first one missing.

        Args:
            handle: The open library.
        """
        comptime assert __fn_type_is_cabi[Self.Signature](), 'the signature must hold abi("C")'
        comptime count = len(Self.names)
        self._addresses = List[Int](capacity=count)
        comptime for index in range(len(Self.names)):
            comptime entry = Self.names[index]
            guard case .some(address) = handle.get_symbol[NoneType](entry.name) else:
                raise Error(Status.SYMBOL_MISSING, entry.name)
            self._addresses.append(Int(address))

    @inline(.always)
    def kernel[kind: ScalarKind](self) -> Self.Signature:
        """The kernel of one kind, which must be listed for the call to compile.

        Parameters:
            kind: The kind.

        Returns:
            Its address, typed.
        """
        comptime index = _index_of(Self.names, kind)
        comptime assert index >= 0, "no kernel for this kind"
        return Pointer(to=self._addresses[index]).unsafe_bitcast[Self.Signature]()[]


# endregion Kernels


struct Symbols(Movable):
    """Every entry point the binding calls, resolved when the library loads."""

    var version_major: VersionPart
    """`nk_version_major`."""
    var version_minor: VersionPart
    """`nk_version_minor`."""
    var version_patch: VersionPart
    """`nk_version_patch`."""
    var status_name: StatusName
    """`nk_status_name`."""
    var capabilities_name: CapabilitiesName
    """`nk_capabilities_name`."""
    var dtype_compiled: DtypeCompiled
    """`nk_dtype_compiled`."""
    var capabilities_detected_cpu: HostCapabilities
    """`nk_capabilities_detected_cpu`."""
    var capabilities_compiled_cpu: HostCapabilities
    """`nk_capabilities_compiled_cpu`."""
    var capabilities_enabled_cpu: HostCapabilities
    """`nk_capabilities_enabled_cpu`."""
    var count_devices_cuda: CountDevices
    """`nk_count_devices_cuda`."""
    var capabilities_detected_cuda: DeviceCapabilities
    """`nk_capabilities_detected_cuda`."""
    var capabilities_compiled_cuda: DeviceCapabilities
    """`nk_capabilities_compiled_cuda`."""
    var capabilities_enabled_cuda: DeviceCapabilities
    """`nk_capabilities_enabled_cuda`."""
    var stream_init_cuda: StreamInit
    """`nk_stream_init_cuda`."""
    var stream_free_cuda: StreamFree
    """`nk_stream_free_cuda`."""
    var count_devices_rocm: CountDevices
    """`nk_count_devices_rocm`."""
    var capabilities_detected_rocm: DeviceCapabilities
    """`nk_capabilities_detected_rocm`."""
    var capabilities_compiled_rocm: DeviceCapabilities
    """`nk_capabilities_compiled_rocm`."""
    var capabilities_enabled_rocm: DeviceCapabilities
    """`nk_capabilities_enabled_rocm`."""
    var stream_init_rocm: StreamInit
    """`nk_stream_init_rocm`."""
    var stream_free_rocm: StreamFree
    """`nk_stream_free_rocm`."""
    var count_devices_metal: CountDevices
    """`nk_count_devices_metal`."""
    var capabilities_detected_metal: DeviceCapabilities
    """`nk_capabilities_detected_metal`."""
    var capabilities_compiled_metal: DeviceCapabilities
    """`nk_capabilities_compiled_metal`."""
    var capabilities_enabled_metal: DeviceCapabilities
    """`nk_capabilities_enabled_metal`."""
    var stream_init_metal: StreamInit
    """`nk_stream_init_metal`."""
    var stream_free_metal: StreamFree
    """`nk_stream_free_metal`."""
    var stream_synchronize: StreamSynchronize
    """`nk_stream_synchronize_best`."""
    var configure_thread: ConfigureThread
    """`nk_configure_thread_cpu`."""
    var allocator_init_device: AllocatorInit
    """`nk_allocator_init_device_best`."""
    var allocator_init_pinned: AllocatorInit
    """`nk_allocator_init_pinned_best`."""
    var allocator_init_unified: AllocatorInit
    """`nk_allocator_init_unified_best`."""
    var memory_copy: MemoryCopy
    """`nk_memory_copy_best`."""
    var dot: Kernels[PairwiseKernel, DOT_KERNELS]
    """`nk_dot_*_best`."""
    var vdot: Kernels[PairwiseKernel, VDOT_KERNELS]
    """`nk_vdot_*_best`."""
    var angular: Kernels[PairwiseKernel, ANGULAR_KERNELS]
    """`nk_angular_*_best`."""
    var euclidean: Kernels[PairwiseKernel, EUCLIDEAN_KERNELS]
    """`nk_euclidean_*_best`."""
    var sqeuclidean: Kernels[PairwiseKernel, SQEUCLIDEAN_KERNELS]
    """`nk_sqeuclidean_*_best`."""
    var hamming: Kernels[PairwiseKernel, HAMMING_KERNELS]
    """`nk_hamming_*_best`."""
    var jaccard: Kernels[PairwiseKernel, JACCARD_KERNELS]
    """`nk_jaccard_*_best`."""
    var kullbackleibler: Kernels[PairwiseKernel, KULLBACKLEIBLER_KERNELS]
    """`nk_kullbackleibler_*_best`."""
    var jensenshannon: Kernels[PairwiseKernel, JENSENSHANNON_KERNELS]
    """`nk_jensenshannon_*_best`."""
    var bilinear: Kernels[CurvedKernel, BILINEAR_KERNELS]
    """`nk_bilinear_*_best`."""
    var mahalanobis: Kernels[CurvedKernel, MAHALANOBIS_KERNELS]
    """`nk_mahalanobis_*_best`."""
    var sparse_intersect: Kernels[SparseIntersectKernel, SPARSE_INTERSECT_KERNELS]
    """`nk_sparse_intersect_*_best`."""
    var sparse_dot_u32f32: SparseDotKernel
    """`nk_sparse_dot_u32f32_best`."""
    var sparse_dot_u16bf16: SparseDotKernel
    """`nk_sparse_dot_u16bf16_best`."""
    var each_scale: Kernels[EachScaleKernel, EACH_SCALE_KERNELS]
    """`nk_each_scale_*_best`."""
    var each_sum: Kernels[EachSumKernel, EACH_SUM_KERNELS]
    """`nk_each_sum_*_best`."""
    var each_blend: Kernels[EachBlendKernel, EACH_BLEND_KERNELS]
    """`nk_each_blend_*_best`."""
    var each_fma: Kernels[EachFMAKernel, EACH_FMA_KERNELS]
    """`nk_each_fma_*_best`."""
    var each_swiglu: Kernels[EachSwiGLUKernel, EACH_SWIGLU_KERNELS]
    """`nk_each_swiglu_*_best`."""
    var each_swiglu_gradients: Kernels[EachSwiGLUGradientsKernel, EACH_SWIGLU_GRADIENTS_KERNELS]
    """`nk_each_swiglu_gradients_*_best`."""
    var each_rmsnorm: Kernels[EachRMSNormKernel, EACH_RMSNORM_KERNELS]
    """`nk_each_rmsnorm_*_best`."""
    var each_rmsnorm_gradients: Kernels[EachRMSNormGradientsKernel, EACH_RMSNORM_GRADIENTS_KERNELS]
    """`nk_each_rmsnorm_gradients_*_best`."""
    var each_rmscast: Kernels[EachRMSNormKernel, EACH_RMSCAST_KERNELS]
    """`nk_each_rmscast_*_best`."""
    var each_crossentropy: Kernels[EachCrossentropyKernel, EACH_CROSSENTROPY_KERNELS]
    """`nk_each_crossentropy_*_best`."""
    var reduce_moments: Kernels[ReduceMomentsKernel, REDUCE_MOMENTS_KERNELS]
    """`nk_reduce_moments_*_best`."""
    var reduce_minmax: Kernels[ReduceMinMaxKernel, REDUCE_MINMAX_KERNELS]
    """`nk_reduce_minmax_*_best`."""
    var trig_sin: Kernels[TrigonometryKernel, TRIG_SIN_KERNELS]
    """`nk_trig_sin_*_best`."""
    var trig_cos: Kernels[TrigonometryKernel, TRIG_COS_KERNELS]
    """`nk_trig_cos_*_best`."""
    var trig_atan: Kernels[TrigonometryKernel, TRIG_ATAN_KERNELS]
    """`nk_trig_atan_*_best`."""
    var decode_nvfp4: ConvertScaledKernel
    """`nk_nvfp4_to_f32x16_best`."""
    var encode_nvfp4: ConvertScaledKernel
    """`nk_f32x16_to_nvfp4_best`."""
    var cast: CastKernel
    """`nk_cast_best`."""
    var decode: Kernels[ConvertKernel, DECODE_KERNELS]
    """`DECODE_KERNELS`."""
    var encode: Kernels[ConvertKernel, ENCODE_KERNELS]
    """`ENCODE_KERNELS`."""
    var f64_sqrt: UnaryFloat64Kernel
    """`nk_f64_sqrt_best`."""
    var f32_sqrt: UnaryFloat32Kernel
    """`nk_f32_sqrt_best`."""
    var f16_sqrt: UnaryUInt16Kernel
    """`nk_f16_sqrt_best`."""
    var f64_rsqrt: UnaryFloat64Kernel
    """`nk_f64_rsqrt_best`."""
    var f32_rsqrt: UnaryFloat32Kernel
    """`nk_f32_rsqrt_best`."""
    var f16_rsqrt: UnaryUInt16Kernel
    """`nk_f16_rsqrt_best`."""
    var f64_fma: TernaryFloat64Kernel
    """`nk_f64_fma_best`."""
    var f32_fma: TernaryFloat32Kernel
    """`nk_f32_fma_best`."""
    var f16_fma: TernaryUInt16Kernel
    """`nk_f16_fma_best`."""
    var u64_saturating_add: SaturatingKernel[UInt64]
    """`nk_u64_saturating_add_best`."""
    var i64_saturating_add: SaturatingKernel[Int64]
    """`nk_i64_saturating_add_best`."""
    var u32_saturating_add: SaturatingKernel[UInt32]
    """`nk_u32_saturating_add_best`."""
    var i32_saturating_add: SaturatingKernel[Int32]
    """`nk_i32_saturating_add_best`."""
    var u16_saturating_add: SaturatingKernel[UInt16]
    """`nk_u16_saturating_add_best`."""
    var i16_saturating_add: SaturatingKernel[Int16]
    """`nk_i16_saturating_add_best`."""
    var u8_saturating_add: SaturatingKernel[UInt8]
    """`nk_u8_saturating_add_best`."""
    var i8_saturating_add: SaturatingKernel[Int8]
    """`nk_i8_saturating_add_best`."""
    var i4x2_saturating_add: SaturatingKernel[UInt8]
    """`nk_i4x2_saturating_add_best`."""
    var u4x2_saturating_add: SaturatingKernel[UInt8]
    """`nk_u4x2_saturating_add_best`."""
    var u64_saturating_mul: SaturatingKernel[UInt64]
    """`nk_u64_saturating_mul_best`."""
    var i64_saturating_mul: SaturatingKernel[Int64]
    """`nk_i64_saturating_mul_best`."""
    var u32_saturating_mul: SaturatingKernel[UInt32]
    """`nk_u32_saturating_mul_best`."""
    var i32_saturating_mul: SaturatingKernel[Int32]
    """`nk_i32_saturating_mul_best`."""
    var u16_saturating_mul: SaturatingKernel[UInt16]
    """`nk_u16_saturating_mul_best`."""
    var i16_saturating_mul: SaturatingKernel[Int16]
    """`nk_i16_saturating_mul_best`."""
    var u8_saturating_mul: SaturatingKernel[UInt8]
    """`nk_u8_saturating_mul_best`."""
    var i8_saturating_mul: SaturatingKernel[Int8]
    """`nk_i8_saturating_mul_best`."""
    var i4x2_saturating_mul: SaturatingKernel[UInt8]
    """`nk_i4x2_saturating_mul_best`."""
    var u4x2_saturating_mul: SaturatingKernel[UInt8]
    """`nk_u4x2_saturating_mul_best`."""
    var bf16_order: OrderKernel[UInt16]
    """`nk_bf16_order_best`."""
    var f16_order: OrderKernel[UInt16]
    """`nk_f16_order_best`."""
    var e5m2_order: OrderKernel[UInt8]
    """`nk_e5m2_order_best`."""
    var e4m3_order: OrderKernel[UInt8]
    """`nk_e4m3_order_best`."""
    var e3m2_order: OrderKernel[UInt8]
    """`nk_e3m2_order_best`."""
    var e2m3_order: OrderKernel[UInt8]
    """`nk_e2m3_order_best`."""
    var dots_pack_size: Kernels[DotsPackSizeKernel, DOTS_PACK_SIZE_KERNELS]
    """`nk_dots_pack_size_*_best`."""
    var dots_packed_shape: Kernels[DotsPackedShapeKernel, DOTS_PACKED_SHAPE_KERNELS]
    """`nk_dots_packed_shape_*_best`."""
    var dots_pack: Kernels[DotsPackKernel, DOTS_PACK_KERNELS]
    """`nk_dots_pack_*_best`."""
    var dots_pack_transposed: Kernels[DotsPackKernel, DOTS_PACK_TRANSPOSED_KERNELS]
    """`nk_dots_pack_transposed_*_best`."""
    var dots_packed_workspace: Kernels[PackedWorkspaceKernel, DOTS_PACKED_WORKSPACE_KERNELS]
    """`nk_dots_packed_workspace_*_best`."""
    var dots_packed: Kernels[PackedKernel, DOTS_PACKED_KERNELS]
    """`nk_dots_packed_*_best`."""
    var dots_packed_gradients_workspace: Kernels[PackedWorkspaceKernel, DOTS_PACKED_GRADIENTS_WORKSPACE_KERNELS]
    """`nk_dots_packed_gradients_workspace_*_best`."""
    var dots_packed_gradients: Kernels[DotsPackedGradientsKernel, DOTS_PACKED_GRADIENTS_KERNELS]
    """`nk_dots_packed_gradients_*_best`."""
    var dots_symmetric_workspace: Kernels[SymmetricWorkspaceKernel, DOTS_SYMMETRIC_WORKSPACE_KERNELS]
    """`nk_dots_symmetric_workspace_*_best`."""
    var dots_symmetric: Kernels[SymmetricKernel, DOTS_SYMMETRIC_KERNELS]
    """`nk_dots_symmetric_*_best`."""
    var angulars_packed_workspace: Kernels[PackedWorkspaceKernel, ANGULARS_PACKED_WORKSPACE_KERNELS]
    """`nk_angulars_packed_workspace_*_best`."""
    var angulars_packed: Kernels[PackedKernel, ANGULARS_PACKED_KERNELS]
    """`nk_angulars_packed_*_best`."""
    var angulars_symmetric_workspace: Kernels[SymmetricWorkspaceKernel, ANGULARS_SYMMETRIC_WORKSPACE_KERNELS]
    """`nk_angulars_symmetric_workspace_*_best`."""
    var angulars_symmetric: Kernels[SymmetricKernel, ANGULARS_SYMMETRIC_KERNELS]
    """`nk_angulars_symmetric_*_best`."""
    var euclideans_packed_workspace: Kernels[PackedWorkspaceKernel, EUCLIDEANS_PACKED_WORKSPACE_KERNELS]
    """`nk_euclideans_packed_workspace_*_best`."""
    var euclideans_packed: Kernels[PackedKernel, EUCLIDEANS_PACKED_KERNELS]
    """`nk_euclideans_packed_*_best`."""
    var euclideans_symmetric_workspace: Kernels[SymmetricWorkspaceKernel, EUCLIDEANS_SYMMETRIC_WORKSPACE_KERNELS]
    """`nk_euclideans_symmetric_workspace_*_best`."""
    var euclideans_symmetric: Kernels[SymmetricKernel, EUCLIDEANS_SYMMETRIC_KERNELS]
    """`nk_euclideans_symmetric_*_best`."""
    var hammings_packed_workspace: Kernels[PackedWorkspaceKernel, HAMMINGS_PACKED_WORKSPACE_KERNELS]
    """`nk_hammings_packed_workspace_*_best`."""
    var hammings_packed: Kernels[PackedKernel, HAMMINGS_PACKED_KERNELS]
    """`nk_hammings_packed_*_best`."""
    var hammings_symmetric_workspace: Kernels[SymmetricWorkspaceKernel, HAMMINGS_SYMMETRIC_WORKSPACE_KERNELS]
    """`nk_hammings_symmetric_workspace_*_best`."""
    var hammings_symmetric: Kernels[SymmetricKernel, HAMMINGS_SYMMETRIC_KERNELS]
    """`nk_hammings_symmetric_*_best`."""
    var jaccards_packed_workspace: Kernels[PackedWorkspaceKernel, JACCARDS_PACKED_WORKSPACE_KERNELS]
    """`nk_jaccards_packed_workspace_*_best`."""
    var jaccards_packed: Kernels[PackedKernel, JACCARDS_PACKED_KERNELS]
    """`nk_jaccards_packed_*_best`."""
    var jaccards_symmetric_workspace: Kernels[SymmetricWorkspaceKernel, JACCARDS_SYMMETRIC_WORKSPACE_KERNELS]
    """`nk_jaccards_symmetric_workspace_*_best`."""
    var jaccards_symmetric: Kernels[SymmetricKernel, JACCARDS_SYMMETRIC_KERNELS]
    """`nk_jaccards_symmetric_*_best`."""
    var sqeuclideans3d: Kernels[Sqeuclideans3dKernel, SQEUCLIDEANS3D_KERNELS]
    """`nk_sqeuclideans3d_*_best`."""
    var haversines_pack_size: GeodesicsPackSizeKernel
    """`nk_haversines_pack_size_f64_best`."""
    var haversines_pack: GeodesicsPackKernel
    """`nk_haversines_pack_f64_best`."""
    var haversines_packed_shape: GeodesicsPackedShapeKernel
    """`nk_haversines_packed_shape_f64_best`."""
    var haversines_packed: GeodesicsPackedKernel
    """`nk_haversines_packed_f64_best`."""
    var vincentys_pack_size: GeodesicsPackSizeKernel
    """`nk_vincentys_pack_size_f64_best`."""
    var vincentys_pack: GeodesicsPackKernel
    """`nk_vincentys_pack_f64_best`."""
    var vincentys_packed_shape: GeodesicsPackedShapeKernel
    """`nk_vincentys_packed_shape_f64_best`."""
    var vincentys_packed: GeodesicsPackedKernel
    """`nk_vincentys_packed_f64_best`."""
    var terrain_pack_size: TerrainPackSizeKernel
    """`nk_terrain_pack_size_f32_best`."""
    var terrain_pack: TerrainPackKernel
    """`nk_terrain_pack_f32_best`."""
    var terrain_packed_shape: TerrainPackedShapeKernel
    """`nk_terrain_packed_shape_f32_best`."""
    var terrain_heights_packed: TerrainHeightsPackedKernel
    """`nk_terrain_heights_packed_f32_best`."""
    var clearances_packed: ClearancesPackedKernel
    """`nk_clearances_packed_f32_best`."""
    var maxsim_pack_size: Kernels[MaxSimPackSizeKernel, MAXSIM_PACK_SIZE_KERNELS]
    """`nk_maxsim_pack_size_*_best`."""
    var maxsim_packed_shape: Kernels[MaxSimPackedShapeKernel, MAXSIM_PACKED_SHAPE_KERNELS]
    """`nk_maxsim_packed_shape_*_best`."""
    var maxsim_pack: Kernels[MaxSimPackKernel, MAXSIM_PACK_KERNELS]
    """`nk_maxsim_pack_*_best`."""
    var maxsim_packed: Kernels[MaxSimPackedKernel, MAXSIM_PACKED_KERNELS]
    """`nk_maxsim_packed_*_best`."""
    var shapes_pack_size: Kernels[ShapesPackSizeKernel, SHAPES_PACK_SIZE_KERNELS]
    """`nk_shapes_pack_size_*_best`."""
    var shapes_pack: Kernels[ShapesPackKernel, SHAPES_PACK_KERNELS]
    """`nk_shapes_pack_*_best`."""
    var shapes_pack_normalized: Kernels[ShapesPackKernel, SHAPES_PACK_NORMALIZED_KERNELS]
    """`nk_shapes_pack_normalized_*_best`."""
    var shapes_packed_poses: Kernels[ShapesPackedPosesKernel, SHAPES_PACKED_POSES_KERNELS]
    """`nk_shapes_packed_poses_*_best`."""
    var shapes_unpack: Kernels[ShapesUnpackKernel, SHAPES_UNPACK_KERNELS]
    """`nk_shapes_unpack_*_best`."""
    var rmsds_packed: Kernels[RmsdsPackedKernel, RMSDS_PACKED_KERNELS]
    """`nk_rmsds_packed_*_best`."""
    var hausdorffs_packed: Kernels[HausdorffsPackedKernel, HAUSDORFFS_PACKED_KERNELS]
    """`nk_hausdorffs_packed_*_best`."""
    var chamfers_packed: Kernels[ChamfersPackedKernel, CHAMFERS_PACKED_KERNELS]
    """`nk_chamfers_packed_*_best`."""
    var chamfers_packed_workspace: Kernels[ShapesPackedWorkspaceKernel, CHAMFERS_PACKED_WORKSPACE_KERNELS]
    """`nk_chamfers_packed_workspace_*_best`."""
    var wassersteinprocrustes_packed: Kernels[TransportsPackedKernel, WASSERSTEINPROCRUSTES_PACKED_KERNELS]
    """`nk_wassersteinprocrustes_packed_*_best`."""
    var wassersteinprocrustes_packed_workspace: Kernels[
        ShapesPackedWorkspaceKernel, WASSERSTEINPROCRUSTES_PACKED_WORKSPACE_KERNELS
    ]
    """`nk_wassersteinprocrustes_packed_workspace_*_best`."""
    var gromovwassersteins_packed: Kernels[TransportsPackedKernel, GROMOVWASSERSTEINS_PACKED_KERNELS]
    """`nk_gromovwassersteins_packed_*_best`."""
    var gromovwassersteins_packed_workspace: Kernels[
        ShapesPackedWorkspaceKernel, GROMOVWASSERSTEINS_PACKED_WORKSPACE_KERNELS
    ]
    """`nk_gromovwassersteins_packed_workspace_*_best`."""
    var warpingprocrustes_packed: Kernels[TransportsPackedKernel, WARPINGPROCRUSTES_PACKED_KERNELS]
    """`nk_warpingprocrustes_packed_*_best`."""
    var warpingprocrustes_packed_workspace: Kernels[
        ShapesPackedWorkspaceKernel, WARPINGPROCRUSTES_PACKED_WORKSPACE_KERNELS
    ]
    """`nk_warpingprocrustes_packed_workspace_*_best`."""
    var shapes_packed_shape: ShapesPackedShapeKernel
    """`nk_shapes_packed_shape`."""
    var shapes_unpack_f16_to_f32: ShapesUnpackKernel
    """`nk_shapes_unpack_f16_to_f32_best`."""
    var attention_pack_size: Kernels[AttentionPackSizeKernel, ATTENTION_PACK_SIZE_KERNELS]
    """`nk_attention_pack_size_*_best`."""
    var attention_pack: Kernels[AttentionPackKernel, ATTENTION_PACK_KERNELS]
    """`nk_attention_pack_*_best`."""
    var attention_append: Kernels[AttentionAppendKernel, ATTENTION_APPEND_KERNELS]
    """`nk_attention_append_*_best`."""
    var attention_packed_shape: Kernels[AttentionPackedShapeKernel, ATTENTION_PACKED_SHAPE_KERNELS]
    """`nk_attention_packed_shape_*_best`."""
    var attention_packed_workspace: Kernels[AttentionPackedWorkspaceKernel, ATTENTION_PACKED_WORKSPACE_KERNELS]
    """`nk_attention_packed_workspace_*_best`."""
    var attention_packed: Kernels[AttentionPackedKernel, ATTENTION_PACKED_KERNELS]
    """`nk_attention_packed_*_best`."""
    var attention_packed_gradients_workspace: Kernels[
        AttentionPackedWorkspaceKernel, ATTENTION_PACKED_GRADIENTS_WORKSPACE_KERNELS
    ]
    """`nk_attention_packed_gradients_workspace_*_best`."""
    var attention_packed_gradients: Kernels[AttentionPackedGradientsKernel, ATTENTION_PACKED_GRADIENTS_KERNELS]
    """`nk_attention_packed_gradients_*_best`."""
    var attention_rope: Kernels[AttentionRopeKernel, ATTENTION_ROPE_KERNELS]
    """`nk_attention_rope_*_best`."""
    var alignment_workspace: Kernels[AlignmentWorkspaceKernel, ALIGNMENT_WORKSPACE_KERNELS]
    """`nk_alignment_workspace_*_best`."""
    var alignment: Kernels[AlignmentKernel, ALIGNMENT_KERNELS]
    """`nk_alignment_*_best`."""
    var warping_workspace: Kernels[AlignmentWorkspaceKernel, WARPING_WORKSPACE_KERNELS]
    """`nk_warping_workspace_*_best`."""
    var warping: Kernels[WarpingKernel, WARPING_KERNELS]
    """`nk_warping_*_best`."""
    var superposition: Kernels[SuperpositionKernel, SUPERPOSITION_KERNELS]
    """`nk_superposition_*_best`."""

    def __init__(out self, ref handle: OwnedDLHandle) raises Error:
        """Resolves every symbol, or raises `SYMBOL_MISSING` for the first one missing.

        Args:
            handle: The open library.
        """
        self.version_major = _resolve[VersionPart](handle, "nk_version_major")
        self.version_minor = _resolve[VersionPart](handle, "nk_version_minor")
        self.version_patch = _resolve[VersionPart](handle, "nk_version_patch")
        self.status_name = _resolve[StatusName](handle, "nk_status_name")
        self.capabilities_name = _resolve[CapabilitiesName](handle, "nk_capabilities_name")
        self.dtype_compiled = _resolve[DtypeCompiled](handle, "nk_dtype_compiled")
        self.capabilities_detected_cpu = _resolve[HostCapabilities](handle, "nk_capabilities_detected_cpu")
        self.capabilities_compiled_cpu = _resolve[HostCapabilities](handle, "nk_capabilities_compiled_cpu")
        self.capabilities_enabled_cpu = _resolve[HostCapabilities](handle, "nk_capabilities_enabled_cpu")
        self.count_devices_cuda = _resolve[CountDevices](handle, "nk_count_devices_cuda")
        self.capabilities_detected_cuda = _resolve[DeviceCapabilities](handle, "nk_capabilities_detected_cuda")
        self.capabilities_compiled_cuda = _resolve[DeviceCapabilities](handle, "nk_capabilities_compiled_cuda")
        self.capabilities_enabled_cuda = _resolve[DeviceCapabilities](handle, "nk_capabilities_enabled_cuda")
        self.stream_init_cuda = _resolve[StreamInit](handle, "nk_stream_init_cuda")
        self.stream_free_cuda = _resolve[StreamFree](handle, "nk_stream_free_cuda")
        self.count_devices_rocm = _resolve[CountDevices](handle, "nk_count_devices_rocm")
        self.capabilities_detected_rocm = _resolve[DeviceCapabilities](handle, "nk_capabilities_detected_rocm")
        self.capabilities_compiled_rocm = _resolve[DeviceCapabilities](handle, "nk_capabilities_compiled_rocm")
        self.capabilities_enabled_rocm = _resolve[DeviceCapabilities](handle, "nk_capabilities_enabled_rocm")
        self.stream_init_rocm = _resolve[StreamInit](handle, "nk_stream_init_rocm")
        self.stream_free_rocm = _resolve[StreamFree](handle, "nk_stream_free_rocm")
        self.count_devices_metal = _resolve[CountDevices](handle, "nk_count_devices_metal")
        self.capabilities_detected_metal = _resolve[DeviceCapabilities](handle, "nk_capabilities_detected_metal")
        self.capabilities_compiled_metal = _resolve[DeviceCapabilities](handle, "nk_capabilities_compiled_metal")
        self.capabilities_enabled_metal = _resolve[DeviceCapabilities](handle, "nk_capabilities_enabled_metal")
        self.stream_init_metal = _resolve[StreamInit](handle, "nk_stream_init_metal")
        self.stream_free_metal = _resolve[StreamFree](handle, "nk_stream_free_metal")
        self.stream_synchronize = _resolve[StreamSynchronize](handle, "nk_stream_synchronize_best")
        self.configure_thread = _resolve[ConfigureThread](handle, "nk_configure_thread_cpu")
        self.allocator_init_device = _resolve[AllocatorInit](handle, "nk_allocator_init_device_best")
        self.allocator_init_pinned = _resolve[AllocatorInit](handle, "nk_allocator_init_pinned_best")
        self.allocator_init_unified = _resolve[AllocatorInit](handle, "nk_allocator_init_unified_best")
        self.memory_copy = _resolve[MemoryCopy](handle, "nk_memory_copy_best")
        self.dot = Kernels[PairwiseKernel, DOT_KERNELS](handle)
        self.vdot = Kernels[PairwiseKernel, VDOT_KERNELS](handle)
        self.angular = Kernels[PairwiseKernel, ANGULAR_KERNELS](handle)
        self.euclidean = Kernels[PairwiseKernel, EUCLIDEAN_KERNELS](handle)
        self.sqeuclidean = Kernels[PairwiseKernel, SQEUCLIDEAN_KERNELS](handle)
        self.hamming = Kernels[PairwiseKernel, HAMMING_KERNELS](handle)
        self.jaccard = Kernels[PairwiseKernel, JACCARD_KERNELS](handle)
        self.kullbackleibler = Kernels[PairwiseKernel, KULLBACKLEIBLER_KERNELS](handle)
        self.jensenshannon = Kernels[PairwiseKernel, JENSENSHANNON_KERNELS](handle)
        self.bilinear = Kernels[CurvedKernel, BILINEAR_KERNELS](handle)
        self.mahalanobis = Kernels[CurvedKernel, MAHALANOBIS_KERNELS](handle)
        self.sparse_intersect = Kernels[SparseIntersectKernel, SPARSE_INTERSECT_KERNELS](handle)
        self.sparse_dot_u32f32 = _resolve[SparseDotKernel](handle, "nk_sparse_dot_u32f32_best")
        self.sparse_dot_u16bf16 = _resolve[SparseDotKernel](handle, "nk_sparse_dot_u16bf16_best")
        self.each_scale = Kernels[EachScaleKernel, EACH_SCALE_KERNELS](handle)
        self.each_sum = Kernels[EachSumKernel, EACH_SUM_KERNELS](handle)
        self.each_blend = Kernels[EachBlendKernel, EACH_BLEND_KERNELS](handle)
        self.each_fma = Kernels[EachFMAKernel, EACH_FMA_KERNELS](handle)
        self.each_swiglu = Kernels[EachSwiGLUKernel, EACH_SWIGLU_KERNELS](handle)
        self.each_swiglu_gradients = Kernels[EachSwiGLUGradientsKernel, EACH_SWIGLU_GRADIENTS_KERNELS](handle)
        self.each_rmsnorm = Kernels[EachRMSNormKernel, EACH_RMSNORM_KERNELS](handle)
        self.each_rmsnorm_gradients = Kernels[EachRMSNormGradientsKernel, EACH_RMSNORM_GRADIENTS_KERNELS](handle)
        self.each_rmscast = Kernels[EachRMSNormKernel, EACH_RMSCAST_KERNELS](handle)
        self.each_crossentropy = Kernels[EachCrossentropyKernel, EACH_CROSSENTROPY_KERNELS](handle)
        self.reduce_moments = Kernels[ReduceMomentsKernel, REDUCE_MOMENTS_KERNELS](handle)
        self.reduce_minmax = Kernels[ReduceMinMaxKernel, REDUCE_MINMAX_KERNELS](handle)
        self.trig_sin = Kernels[TrigonometryKernel, TRIG_SIN_KERNELS](handle)
        self.trig_cos = Kernels[TrigonometryKernel, TRIG_COS_KERNELS](handle)
        self.trig_atan = Kernels[TrigonometryKernel, TRIG_ATAN_KERNELS](handle)
        self.decode_nvfp4 = _resolve[ConvertScaledKernel](handle, "nk_nvfp4_to_f32x16_best")
        self.encode_nvfp4 = _resolve[ConvertScaledKernel](handle, "nk_f32x16_to_nvfp4_best")
        self.cast = _resolve[CastKernel](handle, "nk_cast_best")
        self.decode = Kernels[ConvertKernel, DECODE_KERNELS](handle)
        self.encode = Kernels[ConvertKernel, ENCODE_KERNELS](handle)
        self.f64_sqrt = _resolve[UnaryFloat64Kernel](handle, "nk_f64_sqrt_best")
        self.f32_sqrt = _resolve[UnaryFloat32Kernel](handle, "nk_f32_sqrt_best")
        self.f16_sqrt = _resolve[UnaryUInt16Kernel](handle, "nk_f16_sqrt_best")
        self.f64_rsqrt = _resolve[UnaryFloat64Kernel](handle, "nk_f64_rsqrt_best")
        self.f32_rsqrt = _resolve[UnaryFloat32Kernel](handle, "nk_f32_rsqrt_best")
        self.f16_rsqrt = _resolve[UnaryUInt16Kernel](handle, "nk_f16_rsqrt_best")
        self.f64_fma = _resolve[TernaryFloat64Kernel](handle, "nk_f64_fma_best")
        self.f32_fma = _resolve[TernaryFloat32Kernel](handle, "nk_f32_fma_best")
        self.f16_fma = _resolve[TernaryUInt16Kernel](handle, "nk_f16_fma_best")
        self.u64_saturating_add = _resolve[SaturatingKernel[UInt64]](handle, "nk_u64_saturating_add_best")
        self.i64_saturating_add = _resolve[SaturatingKernel[Int64]](handle, "nk_i64_saturating_add_best")
        self.u32_saturating_add = _resolve[SaturatingKernel[UInt32]](handle, "nk_u32_saturating_add_best")
        self.i32_saturating_add = _resolve[SaturatingKernel[Int32]](handle, "nk_i32_saturating_add_best")
        self.u16_saturating_add = _resolve[SaturatingKernel[UInt16]](handle, "nk_u16_saturating_add_best")
        self.i16_saturating_add = _resolve[SaturatingKernel[Int16]](handle, "nk_i16_saturating_add_best")
        self.u8_saturating_add = _resolve[SaturatingKernel[UInt8]](handle, "nk_u8_saturating_add_best")
        self.i8_saturating_add = _resolve[SaturatingKernel[Int8]](handle, "nk_i8_saturating_add_best")
        self.i4x2_saturating_add = _resolve[SaturatingKernel[UInt8]](handle, "nk_i4x2_saturating_add_best")
        self.u4x2_saturating_add = _resolve[SaturatingKernel[UInt8]](handle, "nk_u4x2_saturating_add_best")
        self.u64_saturating_mul = _resolve[SaturatingKernel[UInt64]](handle, "nk_u64_saturating_mul_best")
        self.i64_saturating_mul = _resolve[SaturatingKernel[Int64]](handle, "nk_i64_saturating_mul_best")
        self.u32_saturating_mul = _resolve[SaturatingKernel[UInt32]](handle, "nk_u32_saturating_mul_best")
        self.i32_saturating_mul = _resolve[SaturatingKernel[Int32]](handle, "nk_i32_saturating_mul_best")
        self.u16_saturating_mul = _resolve[SaturatingKernel[UInt16]](handle, "nk_u16_saturating_mul_best")
        self.i16_saturating_mul = _resolve[SaturatingKernel[Int16]](handle, "nk_i16_saturating_mul_best")
        self.u8_saturating_mul = _resolve[SaturatingKernel[UInt8]](handle, "nk_u8_saturating_mul_best")
        self.i8_saturating_mul = _resolve[SaturatingKernel[Int8]](handle, "nk_i8_saturating_mul_best")
        self.i4x2_saturating_mul = _resolve[SaturatingKernel[UInt8]](handle, "nk_i4x2_saturating_mul_best")
        self.u4x2_saturating_mul = _resolve[SaturatingKernel[UInt8]](handle, "nk_u4x2_saturating_mul_best")
        self.bf16_order = _resolve[OrderKernel[UInt16]](handle, "nk_bf16_order_best")
        self.f16_order = _resolve[OrderKernel[UInt16]](handle, "nk_f16_order_best")
        self.e5m2_order = _resolve[OrderKernel[UInt8]](handle, "nk_e5m2_order_best")
        self.e4m3_order = _resolve[OrderKernel[UInt8]](handle, "nk_e4m3_order_best")
        self.e3m2_order = _resolve[OrderKernel[UInt8]](handle, "nk_e3m2_order_best")
        self.e2m3_order = _resolve[OrderKernel[UInt8]](handle, "nk_e2m3_order_best")
        self.dots_pack_size = Kernels[DotsPackSizeKernel, DOTS_PACK_SIZE_KERNELS](handle)
        self.dots_packed_shape = Kernels[DotsPackedShapeKernel, DOTS_PACKED_SHAPE_KERNELS](handle)
        self.dots_pack = Kernels[DotsPackKernel, DOTS_PACK_KERNELS](handle)
        self.dots_pack_transposed = Kernels[DotsPackKernel, DOTS_PACK_TRANSPOSED_KERNELS](handle)
        self.dots_packed_workspace = Kernels[PackedWorkspaceKernel, DOTS_PACKED_WORKSPACE_KERNELS](handle)
        self.dots_packed = Kernels[PackedKernel, DOTS_PACKED_KERNELS](handle)
        self.dots_packed_gradients_workspace = Kernels[PackedWorkspaceKernel, DOTS_PACKED_GRADIENTS_WORKSPACE_KERNELS](
            handle
        )
        self.dots_packed_gradients = Kernels[DotsPackedGradientsKernel, DOTS_PACKED_GRADIENTS_KERNELS](handle)
        self.dots_symmetric_workspace = Kernels[SymmetricWorkspaceKernel, DOTS_SYMMETRIC_WORKSPACE_KERNELS](handle)
        self.dots_symmetric = Kernels[SymmetricKernel, DOTS_SYMMETRIC_KERNELS](handle)
        self.angulars_packed_workspace = Kernels[PackedWorkspaceKernel, ANGULARS_PACKED_WORKSPACE_KERNELS](handle)
        self.angulars_packed = Kernels[PackedKernel, ANGULARS_PACKED_KERNELS](handle)
        self.angulars_symmetric_workspace = Kernels[SymmetricWorkspaceKernel, ANGULARS_SYMMETRIC_WORKSPACE_KERNELS](
            handle
        )
        self.angulars_symmetric = Kernels[SymmetricKernel, ANGULARS_SYMMETRIC_KERNELS](handle)
        self.euclideans_packed_workspace = Kernels[PackedWorkspaceKernel, EUCLIDEANS_PACKED_WORKSPACE_KERNELS](handle)
        self.euclideans_packed = Kernels[PackedKernel, EUCLIDEANS_PACKED_KERNELS](handle)
        self.euclideans_symmetric_workspace = Kernels[SymmetricWorkspaceKernel, EUCLIDEANS_SYMMETRIC_WORKSPACE_KERNELS](
            handle
        )
        self.euclideans_symmetric = Kernels[SymmetricKernel, EUCLIDEANS_SYMMETRIC_KERNELS](handle)
        self.hammings_packed_workspace = Kernels[PackedWorkspaceKernel, HAMMINGS_PACKED_WORKSPACE_KERNELS](handle)
        self.hammings_packed = Kernels[PackedKernel, HAMMINGS_PACKED_KERNELS](handle)
        self.hammings_symmetric_workspace = Kernels[SymmetricWorkspaceKernel, HAMMINGS_SYMMETRIC_WORKSPACE_KERNELS](
            handle
        )
        self.hammings_symmetric = Kernels[SymmetricKernel, HAMMINGS_SYMMETRIC_KERNELS](handle)
        self.jaccards_packed_workspace = Kernels[PackedWorkspaceKernel, JACCARDS_PACKED_WORKSPACE_KERNELS](handle)
        self.jaccards_packed = Kernels[PackedKernel, JACCARDS_PACKED_KERNELS](handle)
        self.jaccards_symmetric_workspace = Kernels[SymmetricWorkspaceKernel, JACCARDS_SYMMETRIC_WORKSPACE_KERNELS](
            handle
        )
        self.jaccards_symmetric = Kernels[SymmetricKernel, JACCARDS_SYMMETRIC_KERNELS](handle)
        self.sqeuclideans3d = Kernels[Sqeuclideans3dKernel, SQEUCLIDEANS3D_KERNELS](handle)
        self.haversines_pack_size = _resolve[GeodesicsPackSizeKernel](handle, "nk_haversines_pack_size_f64_best")
        self.haversines_pack = _resolve[GeodesicsPackKernel](handle, "nk_haversines_pack_f64_best")
        self.haversines_packed_shape = _resolve[GeodesicsPackedShapeKernel](
            handle, "nk_haversines_packed_shape_f64_best"
        )
        self.haversines_packed = _resolve[GeodesicsPackedKernel](handle, "nk_haversines_packed_f64_best")
        self.vincentys_pack_size = _resolve[GeodesicsPackSizeKernel](handle, "nk_vincentys_pack_size_f64_best")
        self.vincentys_pack = _resolve[GeodesicsPackKernel](handle, "nk_vincentys_pack_f64_best")
        self.vincentys_packed_shape = _resolve[GeodesicsPackedShapeKernel](handle, "nk_vincentys_packed_shape_f64_best")
        self.vincentys_packed = _resolve[GeodesicsPackedKernel](handle, "nk_vincentys_packed_f64_best")
        self.terrain_pack_size = _resolve[TerrainPackSizeKernel](handle, "nk_terrain_pack_size_f32_best")
        self.terrain_pack = _resolve[TerrainPackKernel](handle, "nk_terrain_pack_f32_best")
        self.terrain_packed_shape = _resolve[TerrainPackedShapeKernel](handle, "nk_terrain_packed_shape_f32_best")
        self.terrain_heights_packed = _resolve[TerrainHeightsPackedKernel](handle, "nk_terrain_heights_packed_f32_best")
        self.clearances_packed = _resolve[ClearancesPackedKernel](handle, "nk_clearances_packed_f32_best")
        self.maxsim_pack_size = Kernels[MaxSimPackSizeKernel, MAXSIM_PACK_SIZE_KERNELS](handle)
        self.maxsim_packed_shape = Kernels[MaxSimPackedShapeKernel, MAXSIM_PACKED_SHAPE_KERNELS](handle)
        self.maxsim_pack = Kernels[MaxSimPackKernel, MAXSIM_PACK_KERNELS](handle)
        self.maxsim_packed = Kernels[MaxSimPackedKernel, MAXSIM_PACKED_KERNELS](handle)
        self.shapes_pack_size = Kernels[ShapesPackSizeKernel, SHAPES_PACK_SIZE_KERNELS](handle)
        self.shapes_pack = Kernels[ShapesPackKernel, SHAPES_PACK_KERNELS](handle)
        self.shapes_pack_normalized = Kernels[ShapesPackKernel, SHAPES_PACK_NORMALIZED_KERNELS](handle)
        self.shapes_packed_poses = Kernels[ShapesPackedPosesKernel, SHAPES_PACKED_POSES_KERNELS](handle)
        self.shapes_unpack = Kernels[ShapesUnpackKernel, SHAPES_UNPACK_KERNELS](handle)
        self.rmsds_packed = Kernels[RmsdsPackedKernel, RMSDS_PACKED_KERNELS](handle)
        self.hausdorffs_packed = Kernels[HausdorffsPackedKernel, HAUSDORFFS_PACKED_KERNELS](handle)
        self.chamfers_packed = Kernels[ChamfersPackedKernel, CHAMFERS_PACKED_KERNELS](handle)
        self.chamfers_packed_workspace = Kernels[ShapesPackedWorkspaceKernel, CHAMFERS_PACKED_WORKSPACE_KERNELS](handle)
        self.wassersteinprocrustes_packed = Kernels[TransportsPackedKernel, WASSERSTEINPROCRUSTES_PACKED_KERNELS](
            handle
        )
        self.wassersteinprocrustes_packed_workspace = Kernels[
            ShapesPackedWorkspaceKernel, WASSERSTEINPROCRUSTES_PACKED_WORKSPACE_KERNELS
        ](handle)
        self.gromovwassersteins_packed = Kernels[TransportsPackedKernel, GROMOVWASSERSTEINS_PACKED_KERNELS](handle)
        self.gromovwassersteins_packed_workspace = Kernels[
            ShapesPackedWorkspaceKernel, GROMOVWASSERSTEINS_PACKED_WORKSPACE_KERNELS
        ](handle)
        self.warpingprocrustes_packed = Kernels[TransportsPackedKernel, WARPINGPROCRUSTES_PACKED_KERNELS](handle)
        self.warpingprocrustes_packed_workspace = Kernels[
            ShapesPackedWorkspaceKernel, WARPINGPROCRUSTES_PACKED_WORKSPACE_KERNELS
        ](handle)
        self.shapes_packed_shape = _resolve[ShapesPackedShapeKernel](handle, "nk_shapes_packed_shape")
        self.shapes_unpack_f16_to_f32 = _resolve[ShapesUnpackKernel](handle, "nk_shapes_unpack_f16_to_f32_best")
        self.attention_pack_size = Kernels[AttentionPackSizeKernel, ATTENTION_PACK_SIZE_KERNELS](handle)
        self.attention_pack = Kernels[AttentionPackKernel, ATTENTION_PACK_KERNELS](handle)
        self.attention_append = Kernels[AttentionAppendKernel, ATTENTION_APPEND_KERNELS](handle)
        self.attention_packed_shape = Kernels[AttentionPackedShapeKernel, ATTENTION_PACKED_SHAPE_KERNELS](handle)
        self.attention_packed_workspace = Kernels[AttentionPackedWorkspaceKernel, ATTENTION_PACKED_WORKSPACE_KERNELS](
            handle
        )
        self.attention_packed = Kernels[AttentionPackedKernel, ATTENTION_PACKED_KERNELS](handle)
        self.attention_packed_gradients_workspace = Kernels[
            AttentionPackedWorkspaceKernel, ATTENTION_PACKED_GRADIENTS_WORKSPACE_KERNELS
        ](handle)
        self.attention_packed_gradients = Kernels[AttentionPackedGradientsKernel, ATTENTION_PACKED_GRADIENTS_KERNELS](
            handle
        )
        self.attention_rope = Kernels[AttentionRopeKernel, ATTENTION_ROPE_KERNELS](handle)
        self.alignment_workspace = Kernels[AlignmentWorkspaceKernel, ALIGNMENT_WORKSPACE_KERNELS](handle)
        self.alignment = Kernels[AlignmentKernel, ALIGNMENT_KERNELS](handle)
        self.warping_workspace = Kernels[AlignmentWorkspaceKernel, WARPING_WORKSPACE_KERNELS](handle)
        self.warping = Kernels[WarpingKernel, WARPING_KERNELS](handle)
        self.superposition = Kernels[SuperpositionKernel, SUPERPOSITION_KERNELS](handle)


struct _Loaded(Movable):
    """The handle and its symbols, kept together so neither outlives the other."""

    var handle: OwnedDLHandle
    var symbols: Symbols

    def __init__(out self) raises Error:
        try:
            # Stays mapped, as pending GPU work may still run its code after the last handle goes.
            self.handle = OwnedDLHandle(String(LIBRARY_FILE), default_rtld | RTLD.NODELETE)
        except:
            raise Error(Status.LIBRARY_MISSING, LIBRARY_FILE)
        if _resolve[VersionPart](self.handle, "nk_version_major")() != BINDING_MAJOR:
            raise Error(Status.VERSION_MISMATCH, "nk_version_major")
        self.symbols = Symbols(self.handle)


struct Library(ImplicitlyCopyable):
    """A reference to the loaded library, cheap to copy and shared by every stream."""

    var _shared: ArcPointer[_Loaded]

    def __init__(out self) raises Error:
        """Opens the library and resolves it.

        Raises:
            `LIBRARY_MISSING` when nothing is on the loader's path, `VERSION_MISMATCH` when what loaded is of
            another major version, or `SYMBOL_MISSING` when it lacks an entry point.
        """
        self._shared = ArcPointer(_Loaded())

    @inline(.always)
    def symbols(self) -> ref[origin_of(self._shared[].symbols)] Symbols:
        """The resolved entry points.

        Returns:
            A reference valid while this library is held.
        """
        return self._shared[].symbols

    def version(self) -> Tuple[Int, Int, Int]:
        """The version of the loaded library. Calls `nk_version_major` and its twins.

        Returns:
            Its major, minor and patch parts.
        """
        ref symbols = self.symbols()
        return (Int(symbols.version_major()), Int(symbols.version_minor()), Int(symbols.version_patch()))

    def status_name(self, status: Status) -> String:
        """C's spelling of a status. Calls `nk_status_name`.

        Args:
            status: The status.

        Returns:
            The name.
        """
        return String(unsafe_from_utf8_ptr=self.symbols().status_name(status.code).unsafe_bitcast[UInt8]())

    def capabilities_name(self, capabilities: Capabilities) -> String:
        """C's spelling of every capability in a mask. Calls `nk_capabilities_name`.

        Args:
            capabilities: The mask.

        Returns:
            The names, separated by commas.
        """
        var buffer = List[UInt8](length=1024, fill=0)
        var length = self.symbols().capabilities_name(
            capabilities, buffer.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), len(buffer)
        )
        var name = Span(buffer)
        return String(unsafe_from_utf8=name[:length])

    def compiled(self, kind: ScalarKind) -> Bool:
        """Whether this build kept the kernels of a kind. Calls `nk_dtype_compiled`.

        Args:
            kind: The kind.

        Returns:
            False when `NUMKONG_DTYPES` left it out.
        """
        return self.symbols().dtype_compiled(kind.code) != 0

    def device_count[vendor: Capabilities](self) raises Error -> Int:
        """How many GPUs of a vendor answer, zero where there is none. Calls `nk_count_devices_*`.

        Parameters:
            vendor: `Capabilities.CUDA`, `ROCM` or `METAL`.

        Returns:
            The count.
        """
        ref symbols = self.symbols()
        var count = Int(0)
        var code: c_int
        comptime if vendor == Capabilities.CUDA:
            code = symbols.count_devices_cuda(_slot(count))
        elif vendor == Capabilities.ROCM:
            code = symbols.count_devices_rocm(_slot(count))
        else:
            comptime assert vendor == Capabilities.METAL, "only GPUs are counted"
            code = symbols.count_devices_metal(_slot(count))
        if Status(code) != Status.MISSING_GPU:
            _check(code, "nk_count_devices")
        return count

    def capabilities_detected[vendor: Capabilities](self, ordinal: Int = 0) raises Error -> Capabilities:
        """The capabilities of a device, whether or not this build has kernels for them.

        Calls `nk_capabilities_detected_*`.

        Parameters:
            vendor: `Capabilities.CPUS`, `CUDA`, `ROCM` or `METAL`.

        Args:
            ordinal: The device, as its vendor numbers them; zero on the CPU.

        Returns:
            The mask.
        """
        ref symbols = self.symbols()
        var capabilities = Capabilities(0)
        comptime if vendor == Capabilities.CPUS:
            _check(symbols.capabilities_detected_cpu(_slot(capabilities)), "nk_capabilities_detected_cpu")
        elif vendor == Capabilities.CUDA:
            _check(symbols.capabilities_detected_cuda(ordinal, _slot(capabilities)), "nk_capabilities_detected_cuda")
        elif vendor == Capabilities.ROCM:
            _check(symbols.capabilities_detected_rocm(ordinal, _slot(capabilities)), "nk_capabilities_detected_rocm")
        else:
            comptime assert vendor == Capabilities.METAL, "the vendor is one of the four"
            _check(symbols.capabilities_detected_metal(ordinal, _slot(capabilities)), "nk_capabilities_detected_metal")
        return capabilities

    def capabilities_compiled[vendor: Capabilities](self, ordinal: Int = 0) raises Error -> Capabilities:
        """The capabilities this build has kernels for. Calls `nk_capabilities_compiled_*`.

        Parameters:
            vendor: `Capabilities.CPUS`, `CUDA`, `ROCM` or `METAL`.

        Args:
            ordinal: The device, as its vendor numbers them; zero on the CPU.

        Returns:
            The mask.
        """
        ref symbols = self.symbols()
        var capabilities = Capabilities(0)
        comptime if vendor == Capabilities.CPUS:
            _check(symbols.capabilities_compiled_cpu(_slot(capabilities)), "nk_capabilities_compiled_cpu")
        elif vendor == Capabilities.CUDA:
            _check(symbols.capabilities_compiled_cuda(ordinal, _slot(capabilities)), "nk_capabilities_compiled_cuda")
        elif vendor == Capabilities.ROCM:
            _check(symbols.capabilities_compiled_rocm(ordinal, _slot(capabilities)), "nk_capabilities_compiled_rocm")
        else:
            comptime assert vendor == Capabilities.METAL, "the vendor is one of the four"
            _check(symbols.capabilities_compiled_metal(ordinal, _slot(capabilities)), "nk_capabilities_compiled_metal")
        return capabilities

    def capabilities_enabled[vendor: Capabilities](self, ordinal: Int = 0) raises Error -> Capabilities:
        """The capabilities both the device and this build have. Calls `nk_capabilities_enabled_*`.

        Parameters:
            vendor: `Capabilities.CPUS`, `CUDA`, `ROCM` or `METAL`.

        Args:
            ordinal: The device, as its vendor numbers them; zero on the CPU.

        Returns:
            The mask.
        """
        ref symbols = self.symbols()
        var capabilities = Capabilities(0)
        comptime if vendor == Capabilities.CPUS:
            _check(symbols.capabilities_enabled_cpu(_slot(capabilities)), "nk_capabilities_enabled_cpu")
        elif vendor == Capabilities.CUDA:
            _check(symbols.capabilities_enabled_cuda(ordinal, _slot(capabilities)), "nk_capabilities_enabled_cuda")
        elif vendor == Capabilities.ROCM:
            _check(symbols.capabilities_enabled_rocm(ordinal, _slot(capabilities)), "nk_capabilities_enabled_rocm")
        else:
            comptime assert vendor == Capabilities.METAL, "the vendor is one of the four"
            _check(symbols.capabilities_enabled_metal(ordinal, _slot(capabilities)), "nk_capabilities_enabled_metal")
        return capabilities
