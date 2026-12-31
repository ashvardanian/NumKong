/**
 *  @file python/numkong.h
 *  @author Ash Vardanian
 *  @date December 30, 2025
 *  @brief NumKong Python Bindings.
 *
 *  This header provides common data types, buffer protocol helpers, and dtype conversion utilities
 *  used across the NumKong Python extension modules.
 */
#ifndef NUMKONG_PYTHON_NUMKONG_H
#define NUMKONG_PYTHON_NUMKONG_H

/** Sizes arguments as @c Py_ssize_t; set before @c Python.h, which precedes every system header,
 *  as its configuration fixes the feature macros they read. */
#define PY_SSIZE_T_CLEAN
#include <Python.h> // `PyObject`

#include <math.h>   // `sqrt`
#include <string.h> // `memcmp`

#include "numkong/numkong.h" // `nk_dtype_t`, `nk_capability_t`

#include "parallel.h" // `nk_stream_or_threads_t`
#include "types.h"    // `nk_py_dtype_from_object`

#ifdef __cplusplus
extern "C" {
#endif

/**
 *  @brief Lightweight view for stride-aware operations.
 *
 *  Used by impl_reduce_* functions to traverse N-dimensional tensors with arbitrary strides.
 */
typedef struct {

    /** Logical dtype. */
    nk_dtype_t dtype;

    /** Number of dimensions. */
    size_t rank;

    /** Shape array, a borrowed pointer. */
    Py_ssize_t const *shape;

    /** Strides array in bytes, a borrowed pointer. */
    Py_ssize_t const *strides;

    /** Data pointer. */
    nk_byte_t *data;
} nk_tensor_view_t;

/** Backing storage for shape/strides when synthesizing a Py_buffer from __array_interface__. */
typedef struct {
    Py_ssize_t shape[NUMKONG_TENSOR_MAX_RANK];
    Py_ssize_t strides[NUMKONG_TENSOR_MAX_RANK];
} nk_buffer_backing_t;

/**
 *  @brief Acquire a Py_buffer, falling back to __array_interface__ if needed.
 *
 *  Tries PyObject_GetBuffer first. If that fails, reads __array_interface__ and synthesizes a
 *  Py_buffer with shape/strides pointing into @p backing. When the fallback path is taken,
 *  `buffer->obj` is NULL, so @c PyBuffer_Release is a no-op.
 *
 *  @param[in] object Python object.
 *  @param[in] flags @c PyBUF_RECORDS_RO to read, @c PyBUF_RECORDS to write.
 *  @param[in] on_gpu Whether a GPU kernel receives the buffer, which can then be of a GPU Tensor.
 *  @param[out] buffer Output Py_buffer.
 *  @param[out] backing Storage for shape/strides (used only on fallback path).
 *  @return 1 on success, 0 on failure (with Python exception set).
 */
int nk_py_buffer_from_object(PyObject *object, int flags, int on_gpu, Py_buffer *buffer, nk_buffer_backing_t *backing);

/** The bytes that hold @p slots aligned slots of @p bytes wherever a buffer starts, saturating. */
nk_size_t nk_py_workspace_span(nk_size_t bytes, nk_size_t slots);

/** The <tt>numkong.Workspace</tt> a <tt>workspace=</tt> of @p slots aligned @p workspace slots spans,
 *  or NULL with a Python exception set. */
PyObject *workspace_from_record(nk_workspace_t const *workspace, nk_size_t slots);

/** A call's scratch: its <tt>workspace=</tt> view, or the block it allocated, cut into aligned slots. */
typedef struct {
    Py_buffer view;
    nk_byte_t *data;
    void *allocated;
    nk_size_t allocated_bytes, slot_bytes;

    /** The mask @c nk_py_workspace_begin allocated with, and @c nk_py_workspace_end frees with. */
    nk_capability_t capabilities;
} nk_py_workspace_t;

/** Takes @p object, or nothing for NULL, as a buffer of at least @p needed bytes the devices of
 *  @p capabilities reach; with the GIL, 0 raises. */
int nk_py_workspace_open(nk_py_workspace_t *scratch, PyObject *object, nk_size_t needed, nk_capability_t capabilities);

/** Cuts @p slots of @p workspace from the opened buffer, or allocates them, without the GIL. */
nk_status_t nk_py_workspace_begin(nk_py_workspace_t *scratch, nk_workspace_t workspace, nk_size_t slots,
                                  nk_capability_t capabilities, nk_stream_t stream);

/** Frees what @c nk_py_workspace_begin allocated, in @p stream order; without the GIL. */
void nk_py_workspace_end(nk_py_workspace_t *scratch, nk_stream_t stream);

/** Releases the view @c nk_py_workspace_open took; holds the GIL. */
void nk_py_workspace_close(nk_py_workspace_t *scratch);

/**
 *  @brief Re-express the last axis of a packed-dtype buffer in logical dimensions.
 *
 *  A buffer holds whole bytes, so for @c u1, @c i4, @c u4, and @c e2m1 its last-axis extent counts
 *  storage values; this multiplies it by the values per byte, pointing `buffer->shape` into
 *  @p backing. Strides stay in bytes, and @c len and @c PyBuffer_IsContiguous do not apply.
 *
 *  @return 1 on success, 0 with a Python error when the packed last axis is strided.
 */
int nk_buffer_logical_shape(Py_buffer *buffer, nk_dtype_t dtype, nk_buffer_backing_t *backing);

/**
 *  @brief Validate that two buffers have identical shapes (element-wise compatibility).
 *  @return 1 if shapes match, 0 otherwise (with Python exception set).
 */
int buffers_shapes_match(Py_buffer const *first, Py_buffer const *second);

/**
 *  @brief Parse the <tt>capabilities=</tt> value of a function whose GPU bits pick the device it
 *      runs on, like @c copy and the packs, keeping every bit; None keeps the default.
 *  @return 1 on success, 0 on failure (Python exception set).
 */
int parse_capabilities_keyword(PyObject *value, nk_capability_t *capabilities);

/** A C function filling an allocator for the vendor of a capability mask. */
typedef nk_status_t (*nk_py_allocator_init_t)(nk_allocator_t *, nk_capability_t);

/**
 *  @brief Parse the <tt>memory=</tt> value of @c copy, a @c numkong.MemoryKind; None keeps the
 *      default, and any other object raises @c TypeError.
 *  @return 1 on success, 0 on failure (Python exception set).
 */
int parse_memory_keyword(PyObject *value, nk_py_allocator_init_t *initialize);

/**
 *  @brief Parse the `capabilities=` or `stream=` keyword of every kernel-running function.
 *  @param[in] key Keyword name; any other than these two raises @c TypeError.
 *  @param[in] value A @c Capability mask, or a @c numkong.Stream; None keeps a default.
 *  @param[in,out] capabilities Mask to find kernels with, GPU bits included, which a verb without
 *      GPU kernels refuses by @c check_cpu_dispatch and any other resolves by @c dispatch_device.
 *  @param[in,out] stream Stream of the call, of 0 threads unless of the CPU, until settled.
 *  @return 1 on success, 0 on failure (Python exception set).
 */
int parse_dispatch_keyword(PyObject *key, PyObject *value, nk_capability_t *capabilities,
                           nk_stream_or_threads_t *stream);

/**
 *  @brief Settle @p stream once @p capabilities name the device of its call, which runs on one
 *      thread unless the stream is of the CPU.
 *  @return 1 on success, 0 with a @c BufferError when a CPU stream meets a GPU, or the reverse.
 */
int settle_stream(nk_capability_t capabilities, nk_stream_or_threads_t *stream);

/** Whether a verb with only CPU kernels can serve @p capabilities on @p stream ; a GPU mask or
 *  stream raises @c BufferError. Settles @p stream too. */
int check_cpu_dispatch(nk_capability_t capabilities, nk_stream_or_threads_t *stream);

/** Parse a non-negative count; a negative one raises. */
int parse_count_keyword(PyObject *value, nk_size_t *count);

/** The ordinal of the device of @p stream , a @c numkong.Stream of the vendor of @p capabilities ,
 *  or −1 for any other object. */
int32_t stream_ordinal(PyObject *stream, nk_capability_t capabilities);

/** The named tuples a pack's @c shape returns, built at import. */
extern PyTypeObject *DotsPackedShapeType;
extern PyTypeObject *MaxSimPackedShapeType;
extern PyTypeObject *AttentionPackedShapeType;
extern PyTypeObject *GeospatialPackedShapeType;

/** Fill a named tuple of @p type with @p fields, or return NULL with a Python exception set. */
PyObject *named_sizes(PyTypeObject *type, nk_size_t const *fields);

/** Exception type raised when no kernel serves a call under its capability mask. */
extern PyObject *MissingKernelError;

/**
 *  @brief Raise an exception named by @c nk_status_name unless @p status is a success:
 *      @c ValueError when the arguments are at fault, @c MemoryError when allocation failed,
 *      @c MissingKernelError when no kernel serves the mask, else @c RuntimeError.
 *  @return 1 on success, 0 with a Python exception set.
 */
int check_status(nk_status_t status);

/** Whether @p capabilities select the @p pack_kind kernel that @p pack_capabilities do, the mask of
 *  the device holding the pack, as every tier has its own layout; raises @c MissingKernelError when
 *  they do not. */
int check_pack_capability(nk_kernel_kind_t pack_kind, nk_dtype_t dtype, nk_capability_t pack_capabilities,
                          nk_capability_t capabilities);

/** A @c METH_FASTCALL | @c METH_KEYWORDS function. */
typedef PyObject *(*fastcall_function_t)(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames);

/** Calls @p function on @p type with the tuple and dictionary a @c tp_new receives, as the stable
 *  ABI has no @c tp_vectorcall before Python 3.14 and packs construct through FASTCALL bodies. */
PyObject *new_through_fastcall(fastcall_function_t function, PyTypeObject *type, PyObject *args, PyObject *kwds);

#ifdef __cplusplus
}
#endif

#endif // NUMKONG_PYTHON_NUMKONG_H
