"""NumKong for Mojo: mixed-precision vector, matrix, set and geospatial math, bound over its C interface.

File: mojo/numkong/__init__.mojo
Author: Ash Vardanian
Date: December 28, 2026
"""

from numkong.alignments import (
    alignment,
    alignment_workspace,
    superposition,
    warping,
    warping_workspace,
)
from numkong.attention import (
    AttentionPackedMatrix,
    AttentionPackedShape,
    EVERY_KEY,
    attention_append,
    attention_pack_size,
    attention_packed,
    attention_packed_gradients,
    attention_packed_gradients_workspace,
    attention_packed_shape,
    attention_packed_workspace,
    attention_rope,
)
from numkong.cast import (
    Block,
    cast,
    e2m1x2_to_f32x2,
    f32_to,
    f32x16_to_nvfp4,
    f32x2_to_e2m1x2,
    f32x32_to,
    nvfp4_to_f32x16,
    to_f32,
    to_f32x32,
)
from numkong.curved import (
    bilinear,
    mahalanobis,
)
from numkong.devices import (
    Allocator,
    AllocatorCallbacks,
    CPUStream,
    CUDADeviceAllocator,
    CUDAPinnedAllocator,
    CUDAStream,
    CUDAUnifiedAllocator,
    HeapAllocator,
    HIPDeviceAllocator,
    HIPPinnedAllocator,
    HIPStream,
    HIPUnifiedAllocator,
    MetalDeviceAllocator,
    MetalPinnedAllocator,
    MetalStream,
    MetalUnifiedAllocator,
    Stream,
    Vector,
    memory_copy,
)
from numkong.dot import (
    dot,
    vdot,
)
from numkong.dots import (
    DotsPackedMatrix,
    DotsPackedShape,
    dots_pack_size,
    dots_packed,
    dots_packed_gradients,
    dots_packed_gradients_workspace,
    dots_packed_shape,
    dots_packed_workspace,
    dots_symmetric,
    dots_symmetric_workspace,
)
from numkong.each import (
    add,
    add_inplace,
    blend,
    blend_inplace,
    crossentropy,
    factor_of,
    fma,
    fma_inplace,
    rmscast,
    rmsnorm,
    rmsnorm_gradients,
    scale,
    scale_inplace,
    swiglu,
    swiglu_gradients,
)
from numkong.geospatial import (
    GeospatialPackedShape,
    HaversinesPackedMatrix,
    TerrainPackedMatrix,
    TerrainPackedShape,
    VincentysPackedMatrix,
    clearances_packed,
    haversines_pack_size,
    haversines_packed,
    haversines_packed_shape,
    sqeuclideans3d,
    terrain_heights_packed,
    terrain_pack_size,
    terrain_packed_shape,
    vincentys_pack_size,
    vincentys_packed,
    vincentys_packed_shape,
)
from numkong.library import (
    BINDING_MAJOR,
    Library,
)
from numkong.tensor import BlockScaledMatrix, Matrix
from numkong.maxsim import (
    MaxSimPackedMatrix,
    MaxSimPackedShape,
    maxsim_pack_size,
    maxsim_packed,
    maxsim_packed_shape,
)
from numkong.probability import (
    jensenshannon,
    kullbackleibler,
)
from numkong.reduce import (
    MinMaxResult,
    MomentsResult,
    NO_POSITION,
    minmax,
    minmax_output,
    moments,
    sum_output,
    sumsq_output,
)
from numkong.scalar import (
    order,
    rsqrt,
    saturating_add,
    saturating_mul,
    sqrt,
)
from numkong.set import (
    hamming,
    jaccard,
)
from numkong.sets import (
    hammings_packed,
    hammings_packed_workspace,
    hammings_symmetric,
    hammings_symmetric_workspace,
    jaccards_packed,
    jaccards_packed_workspace,
    jaccards_symmetric,
    jaccards_symmetric_workspace,
)
from numkong.shapes import (
    ShapesPackedMatrix,
    ShapesPackedPose,
    ShapesPackedShape,
    chamfers_packed,
    chamfers_packed_workspace,
    gromovwassersteins_packed,
    gromovwassersteins_packed_workspace,
    hausdorffs_packed,
    rmsds_packed,
    shapes_pack_size,
    shapes_packed_poses,
    shapes_packed_shape,
    shapes_unpack,
    warpingprocrustes_packed,
    warpingprocrustes_packed_workspace,
    wassersteinprocrustes_packed,
    wassersteinprocrustes_packed_workspace,
)
from numkong.sparse import (
    sparse_dot,
    sparse_intersect,
)
from numkong.spatial import (
    angular,
    euclidean,
    sqeuclidean,
    sqeuclidean_output,
)
from numkong.spatials import (
    angulars_packed,
    angulars_packed_workspace,
    angulars_symmetric,
    angulars_symmetric_workspace,
    euclideans_packed,
    euclideans_packed_workspace,
    euclideans_symmetric,
    euclideans_symmetric_workspace,
)
from numkong.trigonometry import (
    atan,
    atan_inplace,
    cos,
    cos_inplace,
    sin,
    sin_inplace,
)
from numkong.types import (
    BlockScaledMatrixSpan,
    BlockScaledMatrixView,
    Capability,
    Error,
    MatrixSpan,
    MatrixView,
    ScalarKind,
    Status,
    Workspace,
    WorkspaceShape,
    dot_output,
    widened_output,
)
