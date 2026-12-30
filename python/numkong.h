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

#ifdef __cplusplus
extern "C" {
#endif

/**
 *  @brief Parsed 1D/2D tensor argument from Python buffer protocol.
 *
 *  This structure holds the essential information extracted from a Python object that supports the
 *  buffer protocol, NumPy arrays, PyTorch tensors, etc. Only used for distance/metric APIs that
 *  expect 1D or 2D inputs.
 */
typedef struct {

    /** Pointer to the first element. */
    nk_byte_t *data;

    /** Vector size for 1D, or column count for 2D. */
    size_t columns;

    /** Number of vectors, 1 for 1D, num rows for 2D. */
    size_t rows;

    /** Stride between rows in bytes, 0 for 1D. */
    size_t row_stride;

    /** Number of dimensions, 1 or 2. */
    size_t rank;

    /** Logical dtype. */
    nk_dtype_t dtype;

    /** Scales of the first row's blocks, null unless @c dtype is block-scaled. */
    nk_byte_t const *scales;

    /** Stride between the scales of neighbouring rows in bytes, 0 for 1D. */
    size_t scales_row_stride;

    /** The NVFP4 multiplier, null without one. */
    nk_f32_t const *tensor_scale;
} nk_matrix_or_vector_view_t;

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

/** Metadata for a single dtype. */
typedef struct {

    /** Logical dtype enum value. */
    nk_dtype_t dtype;

    /** Human-readable name, e.g. "float32". */
    char const *name;

    /** Python buffer protocol format string. */
    char const *pybuffer_typestr;

    /** NumPy array interface typestr. */
    char const *numpy_typestr;

    /** Size in bytes per element. */
    size_t item_size;
} nk_dtype_conversion_info_t;

/** Backing storage for shape/strides when synthesizing a Py_buffer from __array_interface__. */
typedef struct {
    Py_ssize_t shape[NUMKONG_TENSOR_MAX_RANK];
    Py_ssize_t strides[NUMKONG_TENSOR_MAX_RANK];
} nk_buffer_backing_t;

/** Global dtype metadata table. */
extern nk_dtype_conversion_info_t const nk_dtype_conversion_infos[];
extern size_t const nk_dtype_table_size;

/**
 *  @brief Look up metadata for a dtype.
 *  @param[in] dtype Logical dtype.
 *  @return Pointer to metadata, or NULL if not found.
 */
nk_dtype_conversion_info_t const *nk_dtype_conversion_info(nk_dtype_t dtype);

/**
 *  @brief Get byte size of a dtype.
 *  @param[in] dtype Logical dtype.
 *  @return Size in bytes, or 0 if unknown.
 */
size_t nk_dtype_bytes_per_value(nk_dtype_t dtype);

/**
 *  @brief Get human-readable name of a dtype.
 *  @param[in] dtype Logical dtype.
 *  @return Name string (e.g., "float32"), or "unknown" if not found.
 */
char const *nk_dtype_python_name(nk_dtype_t dtype);

/**
 *  @brief Get NumPy array interface typestr for a dtype.
 *  @param[in] dtype Logical dtype.
 *  @return Typestr (e.g., "<f4"), or "|V1" if not found.
 */
char const *nk_dtype_to_numpy_typestr(nk_dtype_t dtype);

/**
 *  @brief Get Python buffer protocol format string for a dtype.
 *  @param[in] dtype Logical dtype.
 *  @return Format string (e.g., "f"), or "unknown" if not found.
 */
char const *nk_dtype_to_pybuffer_typestr(nk_dtype_t dtype);

/** Promotes two dtypes to a common type following NumPy-like rules. */
nk_dtype_t nk_dtype_promote(nk_dtype_t a, nk_dtype_t b);

/**
 *  @brief Convert Python-style dtype string to logical dtype.
 *
 *  Handles NumPy format strings, Python struct format characters, and NumKong-specific names like
 *  "bfloat16" and "e4m3".
 *
 *  @param[in] name Format string from buffer protocol or user input.
 *  @return Logical dtype, or nk_dtype_unknown_k if not recognized.
 *  @see https://docs.python.org/3/library/struct.html#format-characters
 *  @see https://numpy.org/doc/stable/reference/arrays.interface.html
 */
nk_dtype_t py_string_to_nk_dtype(char const *name, Py_ssize_t len);

/**
 *  @brief Convert a Python object (type object or string) to logical dtype.
 *
 *  Accepts NumKong scalar type objects, e.g. nk.bf16, for O(1) pointer comparison, or falls
 *  back to string parsing via py_string_to_nk_dtype().
 *
 *  @param[in] obj Python type object or string.
 *  @return Logical dtype, or nk_dtype_unknown_k if not recognized.
 */
nk_dtype_t py_object_to_nk_dtype(PyObject *obj);

/** Whether a plain buffer can hold @p dtype, raising @c TypeError for a block-scaled one, whose
 *  kernels read scales the buffer does not have. */
int check_plain_dtype(nk_dtype_t dtype);

/** Resolve dtype from a Py_buffer, preferring the Tensor's dtype over the PEP 3118 format string,
 *  which may be a placeholder for exotic types. */
nk_dtype_t resolve_nk_dtype_in_py_buffer(Py_buffer const *buffer);

/**
 *  @brief Convert metric name string to kernel kind.
 *  @param[in] name Metric name (e.g., "l2", "dot", "angular").
 *  @param[in] len Length of the name string.
 *  @return Kernel kind, or nk_kernel_unknown_k if not recognized.
 */
nk_kernel_kind_t py_string_to_nk_kernel_kind(char const *name, Py_ssize_t len);

/**
 *  @brief Check string equality.
 *  @param[in] a First string.
 *  @param[in] b Second string.
 *  @return 1 if equal, 0 otherwise.
 */
int same_string(char const *a, char const *b);

/**
 *  @brief Check string equality with known lengths (memcmp-based).
 *  @param[in] input Input string.
 *  @param[in] input_len Length of input string.
 *  @param[in] literal Literal string to compare against.
 *  @param[in] literal_len Length of literal string.
 *  @return 1 if equal, 0 otherwise.
 */
int same_string_n(char const *input, Py_ssize_t input_len, char const *literal, Py_ssize_t literal_len);

/** Convert a scalar buffer to the appropriate Python number type. */
PyObject *nk_scalar_buffer_to_py_number(nk_scalar_buffer_t const *buf, nk_dtype_t dtype);

/**
 *  @brief Store a Python number (float, int, or complex) into a scalar buffer.
 *  @return 1 on success, 0 on error (with Python exception set).
 */
int py_number_to_nk_scalar_buffer(PyObject *obj, nk_scalar_buffer_t *buf, nk_dtype_t dtype);

/**
 *  @brief Write a scalar buffer result (including complex) to a NumPy output array element.
 *  @return 1 on success, 0 on error.
 */
int nk_scalar_buffer_export(nk_scalar_buffer_t const *source, nk_dtype_t source_dtype, void *target,
                            nk_dtype_t target_dtype);

/**
 *  @brief Acquire a Py_buffer, falling back to __array_interface__ if needed.
 *
 *  Tries PyObject_GetBuffer first. If that fails, reads __array_interface__ and synthesizes a
 *  Py_buffer with shape/strides pointing into @p backing. When the fallback path is taken,
 *  `buffer->obj` is NULL, so @c PyBuffer_Release is a no-op.
 *
 *  @param[in] obj Python object.
 *  @param[out] buffer Output Py_buffer.
 *  @param[in] flags PyBUF_* flags for PyObject_GetBuffer.
 *  @param[out] backing Storage for shape/strides (used only on fallback path).
 *  @return 1 on success, 0 on failure (with Python exception set).
 */
int nk_get_buffer(PyObject *obj, Py_buffer *buffer, int flags, nk_buffer_backing_t *backing);

/**
 *  @brief Acquire a buffer as @c nk_get_buffer does, but for a GPU kernel, which alone reads it,
 *      also describe a GPU Tensor.
 *  @param[in] on_gpu Whether a GPU kernel receives the buffer.
 *  @return 1 on success, 0 on failure (with Python exception set).
 */
int nk_get_device_buffer(PyObject *object, Py_buffer *buffer, int flags, nk_buffer_backing_t *backing, int on_gpu);

/** @c nk_get_device_buffer of a writable buffer. */
int nk_get_writable_buffer(PyObject *object, Py_buffer *buffer, nk_buffer_backing_t *backing, int on_gpu);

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
 *  @brief Parse a Python tensor object into nk_matrix_or_vector_view_t.
 *
 *  Extracts buffer information from any Python object supporting the buffer protocol or
 *  __array_interface__. Validates that the tensor is 1D or 2D with contiguous rows.
 *
 *  @param[in] tensor Python object supporting buffer protocol.
 *  @param[out] buffer Output Py_buffer (caller must release with PyBuffer_Release).
 *  @param[out] parsed Output nk_matrix_or_vector_view_t with extracted metadata.
 *  @param[out] backing Backing storage for shape/strides.
 *  @return 1 on success, 0 on failure (Python exception set).
 */
int parse_tensor(PyObject *tensor, Py_buffer *buffer, nk_matrix_or_vector_view_t *parsed, nk_buffer_backing_t *backing,
                 nk_dtype_t dtype_hint);

/**
 *  @brief Build a nk_tensor_view_t from any buffer-protocol object.
 *
 *  N-dimensional sibling of parse_tensor, which is limited to 1D/2D. Caller must call
 *  PyBuffer_Release(buffer) when done with the view.
 *
 *  @param[in] obj Python object exposing buffer protocol or __array_interface__.
 *  @param[out] buffer Output Py_buffer (caller must release with PyBuffer_Release).
 *  @param[out] view Output nk_tensor_view_t with borrowed pointers into buffer.
 *  @param[out] backing Backing storage for shape/strides (used by __array_interface__ fallback).
 *  @param[in] dtype_hint Override dtype; nk_dtype_unknown_k to infer from buffer format.
 *  @return 1 on success, 0 on failure (Python exception set).
 */
int parse_tensor_nd(PyObject *obj, Py_buffer *buffer, nk_tensor_view_t *view, nk_buffer_backing_t *backing,
                    nk_dtype_t dtype_hint);

/**
 *  @brief Check if a Python object is a numeric scalar.
 *  @param[in] obj Python object.
 *  @return 1 if int or float, 0 otherwise.
 */
int py_object_is_scalar(PyObject *obj);

/**
 *  @brief Extract f64 value from a Python numeric scalar.
 *  @param[in] obj Python int or float.
 *  @param[out] value Output f64 value.
 *  @return 1 on success, 0 on failure.
 */
int py_number_to_f64(PyObject *obj, nk_f64_t *value);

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
