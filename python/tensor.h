/**
 *  @file python/tensor.h
 *  @author Ash Vardanian
 *  @date December 30, 2025
 *  @brief NumKong Tensor Type, constructors, reductions, and stride utilities for Python.
 *
 *  Declares the Tensor N-dimensional array type, its iterator, and supporting helpers:
 *  - Factory functions: empty, zeros, ones, full.
 *  - Reduction operations: moments, minmax.
 *  - Stride-walking utilities: linearize_cast_into, ensure_contiguous_buffer,
 *    shared_contiguous_tail_dimensions.
 *  - Recursive elementwise dispatch helpers: each_add_recursive, each_scale_recursive,
 *    each_fma_recursive, each_blend_recursive.
 */
#ifndef NUMKONG_PYTHON_TENSOR_H
#define NUMKONG_PYTHON_TENSOR_H

#include "numkong.h"    // `nk_buffer_backing_t`
#include "dlpack_abi.h" // `DLDevice`

/** Extra bytes appended to every SIMD-facing heap allocation: promoted buffers, cast-staging
 *  buffers, Tensor inline storage. MSVC versions before 19.30 can mis-compile AVX-512 masked
 *  stores, @c _mm256_mask_storeu_epi32 and friends, emitting a full-width store that writes past
 *  the logical buffer end. Adding one ZMM register, 64 bytes, of padding absorbs any such spill;
 *  GCC and Clang emit the masked instructions correctly, so zero padding suffices there. */
#if defined(_MSC_VER)
#define NUMKONG_TENSOR_PADDING_ 64
#else
#define NUMKONG_TENSOR_PADDING_ 0
#endif

#ifdef __cplusplus
extern "C" {
#endif

/**
 *  @brief N-dimensional array type with NumPy-like interface.
 *
 *  Supports arbitrary strides for views and slices, reference counting for memory management, and
 *  NumKong's extended type system.
 *
 *  Memory layout:
 *  - If parent == NULL: owns a @c data buffer holding @c capacity elements, on the heap, or in
 *    unified, pinned or device memory after @c copy with @c capabilities
 *  - If parent != NULL: view into parent's memory, @c data points there
 *
 *  Storage lives in a separately heap-allocated buffer, not inline in the object, so `reserve()`
 *  can grow it in place; `resize()` reshapes within @c capacity without moving @c data.
 */
typedef struct Tensor {
    PyObject_HEAD

    /** Logical dtype (f32, f64, bf16, etc.). */
    nk_dtype_t dtype;

    /** Number of dimensions (0 for scalar). */
    size_t rank;

    /** Extent along each dimension. */
    Py_ssize_t shape[NUMKONG_TENSOR_MAX_RANK];

    /** Stride in bytes for each dimension. */
    Py_ssize_t strides[NUMKONG_TENSOR_MAX_RANK];

    /** Reference to parent (NULL if owns data). */
    PyObject *parent;

    /** Data pointer: owned heap buffer when `parent == NULL`, else into parent's memory. */
    nk_byte_t *data;

    /** Allocated element capacity of the owned buffer (>= numel); equals numel for views. */
    size_t capacity;

    /** Live views, buffers, capsules and packs of @c data ; while any is alive, @c resize ,
     *  @c reserve and @c clear raise @c BufferError. */
    Py_ssize_t exports;

    /** @c kDLCUDA or @c kDLROCM for GPU memory from @c from_dlpack or a device copy, else
     *  @c kDLCPU. */
    DLDevice device;

    /** The mask @c data came from, which a view takes from its source, or 0 on the heap. */
    nk_capability_t capabilities;

    /** The policy, like @c nk_allocator_init_pinned_best , that handed out @c data for
     *  @c capabilities ; set only with them. */
    nk_status_t (*memory)(nk_allocator_t *allocator, nk_capability_t capabilities);
} Tensor;

/**
 *  @brief Storage for a packed right operand or a ragged key and value cache.
 *
 *  The owning Python type selects the operation family. The header inside the packed bytes
 *  describes its dimensions and layout. A caller-provided tensor can have spare capacity, so
 *  its allocation size need not equal the size of the pack.
 */
typedef struct PackedBuffer {
    PyObject_VAR_HEAD

    /** Input dtype selecting the packer and the matching shape reader. */
    nk_dtype_t dtype;

    /** Bytes occupied by the pack, including its header and any layout padding. */
    nk_size_t bytes;

    /** The caller's @c out tensor or a unified copy, strongly referenced, or NULL inline. */
    Tensor *storage;

    /** Inline bytes of a host pack, aligned for the 64-bit fields of its header, empty when
     *  @ref storage owns the allocation. */
    nk_align_(8) nk_byte_t start[];
} PackedBuffer;

PackedBuffer *PackedBuffer_new(PyTypeObject *type, nk_dtype_t dtype, nk_size_t bytes, Tensor *storage);
void PackedBuffer_dealloc(PyObject *self);

/** A new reference to @p packed where the memory it holds fits a pack of @p bytes, which the caller
 *  records once packed, or NULL with a @c ValueError. */
PackedBuffer *PackedBuffer_refill(PackedBuffer *packed, nk_size_t bytes);

/** What a packing call returns: the new @p packed , or None once it @p refilled one. */
static inline PyObject *packing_result(PyObject *packed, int refilled) {
    if (!packed || !refilled) return packed;
    Py_DECREF(packed);
    Py_RETURN_NONE;
}

/** Find the capabilities of the device holding @p packed, returning 0 with a Python error set. */
int PackedBuffer_capabilities(PackedBuffer const *packed, nk_capability_t *capabilities);
PyObject *PackedBuffer_get_dtype(PyObject *self, void *closure);
PyObject *PackedBuffer_get_nbytes(PyObject *self, void *closure);

static inline void *PackedBuffer_data(PackedBuffer const *packed) {
    return packed->storage ? (void *)packed->storage->data : (void *)packed->start;
}

static inline DLDevice PackedBuffer_device(PackedBuffer const *packed) {
    return packed->storage ? packed->storage->device : (DLDevice) {kDLCPU, 0};
}

/**
 *  @brief Iterator for Tensor.
 *
 *  Iterates over the first dimension of a Tensor, yielding views (for rank > 1) or scalars (for
 *  rank == 1).
 */
typedef struct TensorIter {
    PyObject_HEAD

    /** Tensor being iterated. */
    Tensor *array;

    /** Current position. */
    Py_ssize_t index;
} TensorIter;

/**
 *  @brief Block-scaled tensor (OCP MX family + NVIDIA NVFP4).
 *
 *  Wraps two ordinary @ref Tensor objects — the packed sub-byte @ref elements and the per-block
 *  @ref block_scales — plus a composite @c dtype, the @c block_size, and an optional per-tensor
 *  @c tensor_scale (NVFP4 only; absent for the MX family).
 *
 *  Quantization is always along the last axis: @ref elements keeps the logical dense shape, and the
 *  last dimension of @ref block_scales counts blocks, last_dim ÷ block_size. Leading dimensions
 *  match the dense source. Both child tensors own their storage and DLPack-export zero-copy
 *  (e2m1/e8m0/ue4m3 codes), so a BlockScaledTensor is fully self-contained and caller-free.
 *
 *  Produced by <tt>dense_tensor.cast("nvfp4")</tt> and materialized back via
 *  <tt>scaled.cast("float32")</tt>.
 */
typedef struct BlockScaledTensor {
    PyObject_HEAD

    /** Packed sub-byte element bytes (Tensor of element dtype, e.g. e2m1). */
    Tensor *elements;

    /** Per-block scale bytes (Tensor of scale dtype, e.g. ue4m3 / ue8m0). */
    Tensor *block_scales;

    /** Composite block-scaled dtype enum (e.g. nk_nvfp4_k) — drives `.dtype`. */
    nk_dtype_t dtype;

    /** Per-tensor f32 multiplier (NVFP4). Ignored when @ref has_tensor_scale is 0. */
    float tensor_scale;

    /** 1 when @ref tensor_scale is meaningful (NVFP4); 0 for the MX family, where
     *  `.tensor_scale is None`. */
    int has_tensor_scale;
} BlockScaledTensor;

/** Room for the reference of any block-scaled dtype, which cast kernels read by its own type. */
typedef union {
    nk_nvfp4_cref_t nvfp4_source;
    nk_nvfp4_ref_t nvfp4_target;
    nk_mxfp4_cref_t mxfp4_source;
    nk_mxfp4_ref_t mxfp4_target;
    nk_mxfp6e2m3_cref_t mxfp6e2m3_source;
    nk_mxfp6e2m3_ref_t mxfp6e2m3_target;
    nk_mxfp6e3m2_cref_t mxfp6e3m2_source;
    nk_mxfp6e3m2_ref_t mxfp6e3m2_target;
    nk_mxfp8e4m3_cref_t mxfp8e4m3_source;
    nk_mxfp8e4m3_ref_t mxfp8e4m3_target;
    nk_mxfp8e5m2_cref_t mxfp8e5m2_source;
    nk_mxfp8e5m2_ref_t mxfp8e5m2_target;
    nk_mxint8_cref_t mxint8_source;
    nk_mxint8_ref_t mxint8_target;
} block_scaled_reference_t;

/** The @c nk_<format>_cref_t of @p dtype over @p elements and @p scales, built in @p storage. */
void const *block_scaled_source(nk_dtype_t dtype, void const *elements, void const *scales,
                                nk_f32_t const *tensor_scale, block_scaled_reference_t *storage);

/** Tensor Python type object. */
extern PyTypeObject *TensorType;
extern PyType_Spec Tensor_spec;

/** Block-scaled tensor Python type object. */
extern PyTypeObject *BlockScaledTensorType;
extern PyType_Spec BlockScaledTensor_spec;

/** Tensor iterator Python type object. */
extern PyTypeObject *TensorIterType;
extern PyType_Spec TensorIter_spec;

/**
 *  @brief Allocate a new Tensor with uninitialized data.
 *  @param[in] dtype Logical dtype for elements.
 *  @param[in] rank Number of dimensions.
 *  @param[in] shape Array of dimension sizes.
 *  @return New Tensor, or NULL on allocation failure.
 */
Tensor *Tensor_new(nk_dtype_t dtype, size_t rank, Py_ssize_t const *shape);

/** Reference @p owner, the object a view or capsule borrows memory from, returning it, and count
 *  the export when it's a Tensor, which then can't move its data. */
PyObject *tensor_export_(PyObject *owner);

/** Undo one @c tensor_export_ of @p owner. */
void tensor_release_(PyObject *owner);

/** Allocate an uninitialized Tensor in the unified memory of @p capabilities on @p stream. */
Tensor *Tensor_new_unified(nk_dtype_t dtype, size_t rank, Py_ssize_t const *shape, nk_capability_t capabilities,
                           nk_stream_t stream);

/**
 *  @brief Create a view into an existing Tensor.
 *
 *  The view shares memory and the device with @p source, and holds a reference to whatever owns
 *  that memory: @p source itself, or the owner @p source already views.
 *
 *  @param[in] source Tensor whose memory the view reads.
 *  @param[in] offset Bytes from the data of @p source to the first element of the view.
 *  @param[in] dtype Logical dtype (usually same as source).
 *  @param[in] rank Number of dimensions.
 *  @param[in] shape Array of dimension sizes.
 *  @param[in] strides Array of byte strides.
 *  @return New Tensor view, or NULL on failure.
 */
Tensor *Tensor_view(Tensor *source, Py_ssize_t offset, nk_dtype_t dtype, size_t rank, Py_ssize_t const *shape,
                    Py_ssize_t const *strides);

/** The device @p object's memory lives on: a Tensor's own, the CPU for any other object. */
DLDevice py_object_device(PyObject *object);

/** Whether @p first and @p second name the same device. */
static inline int same_device(DLDevice first, DLDevice second) {
    return first.device_type == second.device_type && first.device_id == second.device_id;
}

/** The baseline capability of the GPU vendor leading @p capabilities, or 0 for the CPU's. */
static inline nk_capability_t gpu_vendor(nk_capability_t capabilities) {
    return capabilities >= nk_cap_metal_k  ? nk_cap_metal_k
           : capabilities >= nk_cap_rocm_k ? nk_cap_rocm_k
           : capabilities >= nk_cap_cuda_k ? nk_cap_cuda_k
                                           : 0;
}

/** The vendor whose device, pinned or unified memory holds @p tensor, as @c gpu_vendor names it. */
static inline nk_capability_t tensor_vendor(Tensor const *tensor) {
    return tensor->device.device_type == kDLCUDA   ? nk_cap_cuda_k
           : tensor->device.device_type == kDLROCM ? nk_cap_rocm_k
                                                   : gpu_vendor(tensor->capabilities);
}

/** The Tensor holding a pack, or the pack itself, whose memory is on the heap then. */
static inline PyObject *PackedBuffer_memory(PackedBuffer const *packed) {
    return packed->storage ? (PyObject *)packed->storage : (PyObject *)packed;
}

/**
 *  @brief Find the one GPU holding any of @p count @p operands or @p out, or the CPU for none.
 *
 *  That GPU also reaches the pinned and unified Tensors of its vendor. Any operand, as well as
 *  @p out , may be NULL or None.
 *
 *  @return 1 on success, 0, without a Python exception, where @p device can't reach them all.
 */
int operands_device(PyObject *const *operands, size_t count, PyObject *out, DLDevice *device);

/**
 *  @brief Refuse a Tensor in GPU memory, which host code cannot read.
 *  @return 1 for host memory, 0 with a @c BufferError for a CUDA or ROCm tensor.
 */
int tensor_on_host(Tensor const *tensor);

/**
 *  @brief Fill @p view for @p tensor as the buffer protocol does, but in GPU memory too.
 *
 *  Only a GPU kernel may read a GPU tensor's buffer; @c PyBuffer_Release releases it as usual.
 *
 *  @return 0 on success, -1 with a @c BufferError when @p flags ask for a layout it lacks.
 */
int tensor_export_buffer(Tensor *tensor, Py_buffer *view, int flags);

/**
 *  @brief Find the capabilities @c nk_capabilities_enabled_cuda or @c nk_capabilities_enabled_rocm
 *      reports for GPU @p device.
 *  @return 1 on success, 0 with a @c ValueError when that device has none.
 */
int device_capabilities(DLDevice device, nk_capability_t *capabilities);

/**
 *  @brief Resolve where a verb over @p count @p operands and @p out runs: the GPU
 *      @c operands_device finds or that of a GPU @p capabilities, keeping its GPU bits and needing
 *      @p out, or else the CPU, keeping @c nk_cap_cpus_k. Operands and @p out may be NULL or None.
 *      Settles @p stream too.
 *  @return 1 on a GPU, 0 on the CPU, -1 with a Python error set.
 */
int dispatch_device(PyObject *const *operands, size_t count, PyObject *out, char const *name,
                    nk_capability_t *capabilities, nk_stream_or_threads_t *stream);

/** Drain the recycled view-header free-list; call once at interpreter teardown. */
void nk_tensor_view_freelist_clear(void);

/** Copy the tensor. */
PyObject *Tensor_copy(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames);

/** Reshape the tensor (returns view if possible). */
PyObject *Tensor_reshape(PyObject *self, PyObject *const *args, Py_ssize_t nargs);

/** Compute moments (sum, sum-of-squares). Returns (sum, sumsq) tuple. */
PyObject *Tensor_moments(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames);

/** Find min and max with indices. Returns (min_val, min_idx, max_val, max_idx) tuple. */
PyObject *Tensor_minmax(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames);

/** Cast tensor to a different dtype. Returns a new tensor. */
PyObject *Tensor_cast(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames);

/** Compute C-contiguous strides for a tensor shape. */
void compute_contiguous_strides(size_t rank, Py_ssize_t const *shape, nk_dtype_t dtype, Py_ssize_t *strides_out);

/** Storage values holding @p dimensions logical dimensions of @p dtype. */
size_t dimensions_to_values(nk_dtype_t dtype, size_t dimensions);

/** Storage values along `shape[dimension]`; a packed dtype's last axis holds several per value. */
Py_ssize_t storage_extent(nk_dtype_t dtype, size_t rank, Py_ssize_t const *shape, size_t dimension);

/** Reject a packed-dtype shape whose last dimension is not a multiple of the values per byte. */
int validate_packed_dimensions(nk_dtype_t dtype, size_t rank, Py_ssize_t const *shape);

/** Whether byte @p strides lay out a logical @p shape of @p dtype densely in row-major order. */
int strides_are_c_contiguous(nk_dtype_t dtype, size_t rank, Py_ssize_t const *shape, Py_ssize_t const *strides);

/**
 *  @brief Linearize strided source data into a contiguous destination, with optional dtype cast.
 *
 *  Walks the source tensor's strides recursively. For each contiguous inner slice, calls
 *  nk_cast_best, or memcpy if same dtype, directly into @p dest_data. Zero allocations.
 */
void linearize_cast_into(nk_byte_t const *src_data, nk_dtype_t src_dtype, nk_byte_t *dest_data, nk_dtype_t dest_dtype,
                         size_t rank, Py_ssize_t const *shape, Py_ssize_t const *strides, size_t total_elements);

/**
 *  @brief Convert a dense source into an arbitrarily-strided destination — the mirror of
 *      linearize_cast_into, for writing results back into a caller's non-contiguous buffer.
 *
 *  Collapses to a single nk_cast_best when the destination is fully packed. Zero allocations.
 */
void cast_into_strided(nk_byte_t const *src_data, nk_dtype_t src_dtype, nk_byte_t *dest_data, nk_dtype_t dest_dtype,
                       size_t rank, Py_ssize_t const *shape, Py_ssize_t const *dest_strides);

/**
 *  @brief Produce a contiguous buffer in the target dtype from arbitrary-strided input.
 *  @return Contiguous data pointer, or NULL on error. The caller must PyMem_Free it
 *      whenever @p needs_free is set.
 */
nk_byte_t *ensure_contiguous_buffer(nk_byte_t const *src_data, nk_dtype_t src_dtype, nk_dtype_t target_dtype,
                                    size_t rank, Py_ssize_t const *shape, Py_ssize_t const *strides,
                                    size_t total_elements);

/**
 *  @brief Validate that two buffers have identical shapes (element-wise compatibility).
 *  @return 1 if shapes match, 0 otherwise (with Python exception set).
 */
int buffers_shapes_match(Py_buffer const *first, Py_buffer const *second);

/**
 *  @brief Validate a caller-supplied @c out buffer for an operation that writes it densely.
 *
 *  Requires the expected dtype, C-contiguity — the layout linearize_cast_into writes, as it
 *  derives destination offsets from shape alone — writability, and no address overlap with
 *  @p input_buffer. Both buffers still carry byte shapes; the caller compares logical shapes.
 *
 *  @return The output base pointer, or NULL on error with a Python exception set.
 */
nk_byte_t *validate_out_py_buffer(Py_buffer const *out_buffer, Py_buffer const *input_buffer,
                                  nk_dtype_t expected_dtype);

/** Compute the number of trailing contiguous dimensions shared across multiple buffers. */
size_t shared_contiguous_tail_dimensions(Py_buffer const *buffers[], size_t buffer_count, size_t rank);

/** Recursively apply a binary sum kernel to N-D tensors, stopping at the first failure. */
nk_status_t each_add_recursive(                                               //
    nk_each_add_punned_t kernel, nk_stream_t stream,                          //
    nk_byte_t const *a_data, nk_byte_t const *b_data, nk_byte_t *result_data, //
    Py_ssize_t const *shape, Py_ssize_t const *a_strides,                     //
    Py_ssize_t const *b_strides, Py_ssize_t const *result_strides,            //
    size_t remaining_dims, size_t contiguous_tail_dims);

/** Recursively apply a unary scale kernel to an N-D tensor, stopping at the first failure. */
nk_status_t each_scale_recursive(                                    //
    nk_each_scale_punned_t kernel, nk_stream_t stream,               //
    nk_byte_t const *a_data, nk_byte_t *result_data,                 //
    nk_scalar_buffer_t const *alpha, nk_scalar_buffer_t const *beta, //
    Py_ssize_t const *shape, Py_ssize_t const *a_strides,            //
    Py_ssize_t const *result_strides,                                //
    size_t remaining_dims, size_t contiguous_tail_dims);

/** Recursively apply a ternary FMA kernel to N-D tensors, stopping at the first failure. */
nk_status_t each_fma_recursive(                                                                        //
    nk_each_fma_punned_t kernel, nk_stream_t stream,                                                   //
    nk_byte_t const *a_data, nk_byte_t const *b_data, nk_byte_t const *c_data, nk_byte_t *result_data, //
    nk_scalar_buffer_t const *alpha, nk_scalar_buffer_t const *beta,                                   //
    Py_ssize_t const *shape, Py_ssize_t const *a_strides,                                              //
    Py_ssize_t const *b_strides, Py_ssize_t const *c_strides,                                          //
    Py_ssize_t const *result_strides,                                                                  //
    size_t remaining_dims, size_t contiguous_tail_dims);

/** Recursively apply a binary blend kernel to N-D tensors, stopping at the first failure. */
nk_status_t each_blend_recursive(                                             //
    nk_each_blend_punned_t kernel, nk_stream_t stream,                        //
    nk_byte_t const *a_data, nk_byte_t const *b_data, nk_byte_t *result_data, //
    nk_scalar_buffer_t const *alpha, nk_scalar_buffer_t const *beta,          //
    Py_ssize_t const *shape, Py_ssize_t const *a_strides,                     //
    Py_ssize_t const *b_strides, Py_ssize_t const *result_strides,            //
    size_t remaining_dims, size_t contiguous_tail_dims);

/** Recursively apply a trigonometric kernel to an N-D tensor, stopping at the first failure. */
nk_status_t each_unary_recursive(                         //
    nk_kernel_trig_punned_t kernel, nk_stream_t stream,   //
    nk_byte_t const *a_data, nk_byte_t *result_data,      //
    Py_ssize_t const *shape, Py_ssize_t const *a_strides, //
    Py_ssize_t const *result_strides,                     //
    size_t remaining_dims, size_t contiguous_tail_dims);

PyObject *api_from_pointer(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames);
PyObject *api_empty(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames);
PyObject *api_zeros(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames);
PyObject *api_ones(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames);
PyObject *api_full(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames);
PyObject *api_iota(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames);
PyObject *api_diagonal(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames);
PyObject *api_hash(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames);
PyObject *api_cast(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames);

PyObject *api_moments(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames);
PyObject *api_minmax(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames);
PyObject *api_sum(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames);
PyObject *api_norm(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames);
PyObject *api_min(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames);
PyObject *api_max(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames);
PyObject *api_argmin(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames);
PyObject *api_argmax(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames);

int elementwise_prepare_out(                                                    //
    PyObject *out_obj, Py_buffer *out_buffer, nk_buffer_backing_t *out_backing, //
    Py_buffer const **inputs, size_t input_count, nk_dtype_t dtype,             //
    nk_byte_t **result_data, Py_ssize_t *result_strides, int *contiguous_tail,  //
    PyObject **return_obj, int on_gpu);

extern char const doc_from_pointer[];
extern char const doc_empty[];
extern char const doc_zeros[];
extern char const doc_ones[];
extern char const doc_full[];
extern char const doc_iota[];
extern char const doc_diagonal[];
extern char const doc_hash[];
extern char const doc_cast[];

extern char const doc_reduce_moments[];
extern char const doc_reduce_minmax[];
extern char const doc_reduce_sum[];
extern char const doc_reduce_norm[];
extern char const doc_reduce_min[];
extern char const doc_reduce_max[];
extern char const doc_reduce_argmin[];
extern char const doc_reduce_argmax[];

#ifdef __cplusplus
}
#endif

#endif // NUMKONG_PYTHON_TENSOR_H
