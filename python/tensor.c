/**
 *  @file python/tensor.c
 *  @author Ash Vardanian
 *  @date December 30, 2025
 *  @brief Tensor implementation for NumKong Python bindings.
 *
 *  This file implements the Tensor N-dimensional array type with NumPy-like interface and the
 *  TensorIter iterator.
 *
 *  Features:
 *  - Support for all NumKong dtypes: f32, f64, f16, bf16, i8, complex, etc.
 *  - Arbitrary strides for views and slices
 *  - Zero-copy views with reference counting
 *  - Python buffer protocol for interoperability
 *  - Arithmetic operators: +, -, *, @.
 *  - Reduction operations: sum, min, max, argmin, argmax.
 */
#define PY_SSIZE_T_CLEAN
#include <Python.h> // `PyObject`

#include <math.h> // `sqrt`

#include <float.h>  // `DBL_MAX`
#include <stdint.h> // `uint64_t`, `SIZE_MAX`

#include "tensor.h"         // `Tensor`, `Tensor_new`
#include "matrix.h"         // `Tensor_matmul`
#include "dlpack_interop.h" // `Tensor_dlpack`, `Tensor_dlpack_device`

/**
 *  @brief Build a nk_tensor_view_t from any buffer-protocol object.
 *
 *  N-dimensional sibling of matrix_or_vector_from_object, which is limited to 1D/2D.
 *  Caller must call PyBuffer_Release(buffer) when done with the view.
 *
 *  @param[in] object Python object exposing buffer protocol or __array_interface__.
 *  @param[in] dtype_hint Override dtype; nk_dtype_unknown_k to infer from buffer format.
 *  @param[out] buffer Output Py_buffer (caller must release with PyBuffer_Release).
 *  @param[out] backing Backing storage for shape/strides (used by __array_interface__ fallback).
 *  @param[out] view Output nk_tensor_view_t with borrowed pointers into buffer.
 *  @return 1 on success, 0 on failure (Python exception set).
 */
static int tensor_view_from_object(PyObject *object, nk_dtype_t dtype_hint, Py_buffer *buffer,
                                   nk_buffer_backing_t *backing, nk_tensor_view_t *view) {
    if (!nk_py_buffer_from_object(object, PyBUF_RECORDS_RO, 0, buffer, backing)) return 0;
    if ((size_t)buffer->ndim > NUMKONG_TENSOR_MAX_RANK) {
        PyErr_Format(PyExc_ValueError, "rank %d exceeds maximum %d", buffer->ndim, NUMKONG_TENSOR_MAX_RANK);
        PyBuffer_Release(buffer);
        return 0;
    }
    if (!check_item_size(dtype_hint, buffer->itemsize)) {
        PyBuffer_Release(buffer);
        return 0;
    }
    view->data = buffer->buf;
    if (dtype_hint != nk_dtype_unknown_k) { view->dtype = dtype_hint; }
    else {
        view->dtype = resolve_nk_dtype_in_py_buffer(buffer);
        if (view->dtype == nk_dtype_unknown_k) {
            PyErr_Format(PyExc_ValueError, "Unsupported '%s' dtype specifier", buffer->format);
            PyBuffer_Release(buffer);
            return 0;
        }
    }
    if (!nk_buffer_logical_shape(buffer, view->dtype, backing)) {
        PyBuffer_Release(buffer);
        return 0;
    }
    view->rank = (size_t)buffer->ndim;
    view->shape = buffer->shape;
    view->strides = buffer->strides;
    return 1;
}

/**
 *  @brief Conservatively report whether two strided buffers share any byte of address range.
 *
 *  Accumulates the per-dimension extents into signed minimum and maximum byte offsets, so a
 *  reversed view with negative strides widens the range below its base pointer rather than above.
 */
static int py_buffers_may_overlap(Py_buffer const *first, Py_buffer const *second) {
    if (!first->len || !second->len) return 0;

    Py_ssize_t first_min_offset = 0, first_max_offset = 0;
    for (int dimension = 0; dimension < first->ndim; ++dimension) {
        Py_ssize_t const extent = (first->shape[dimension] - 1) * first->strides[dimension];
        if (extent < 0) first_min_offset += extent;
        else first_max_offset += extent;
    }
    Py_ssize_t second_min_offset = 0, second_max_offset = 0;
    for (int dimension = 0; dimension < second->ndim; ++dimension) {
        Py_ssize_t const extent = (second->shape[dimension] - 1) * second->strides[dimension];
        if (extent < 0) second_min_offset += extent;
        else second_max_offset += extent;
    }

    nk_byte_t const *first_begin = first->buf + first_min_offset;
    nk_byte_t const *first_end = first->buf + first_max_offset + first->itemsize;
    nk_byte_t const *second_begin = second->buf + second_min_offset;
    nk_byte_t const *second_end = second->buf + second_max_offset + second->itemsize;
    return first_begin < second_end && second_begin < first_end;
}

/**
 *  @brief Validate a caller-supplied @c out buffer for an operation that writes it densely.
 *
 *  Requires the expected dtype, C-contiguity — the layout linearize_cast_into writes, as it
 *  derives destination offsets from shape alone — writability, and no address overlap with
 *  @p input_buffer. Both buffers still carry byte shapes; the caller compares logical shapes.
 *
 *  @return The output base pointer, or NULL on error with a Python exception set.
 */
static nk_byte_t *validate_out_py_buffer(Py_buffer const *out_buffer, Py_buffer const *input_buffer,
                                         nk_dtype_t expected_dtype) {
    nk_dtype_t const out_dtype = resolve_nk_dtype_in_py_buffer(out_buffer);
    if (out_dtype != expected_dtype) {
        PyErr_Format(PyExc_TypeError, "out dtype '%s' does not match expected '%s'", nk_dtype_python_name(out_dtype),
                     nk_dtype_python_name(expected_dtype));
        return NULL;
    }
    if (!PyBuffer_IsContiguous(out_buffer, 'C')) {
        PyErr_SetString(PyExc_ValueError, "out must be C-contiguous");
        return NULL;
    }
    if (out_buffer->readonly) {
        PyErr_SetString(PyExc_ValueError, "out must be writable");
        return NULL;
    }
    if (py_buffers_may_overlap(input_buffer, out_buffer)) {
        PyErr_SetString(PyExc_ValueError, "out must not overlap the input");
        return NULL;
    }
    return out_buffer->buf;
}

size_t shared_contiguous_tail_dimensions(Py_buffer const *buffers[], size_t buffer_count, size_t rank) {
    size_t num_contiguous_dims = 0;
    for (size_t dimension = rank; dimension-- > 0;) {
        // Compute the expected stride for this dimension if it were packed
        int all_packed = 1;
        for (size_t buffer_idx = 0; buffer_idx < buffer_count; ++buffer_idx) {
            Py_ssize_t expected_stride = buffers[buffer_idx]->itemsize;
            for (size_t inner_dim = rank - 1; inner_dim > dimension; --inner_dim)
                expected_stride *= buffers[buffer_idx]->shape[inner_dim];
            if (buffers[buffer_idx]->strides[dimension] != expected_stride) {
                all_packed = 0;
                break;
            }
        }
        if (!all_packed) break;
        ++num_contiguous_dims;
    }
    return num_contiguous_dims;
}

nk_status_t each_add_recursive(                                               //
    nk_each_add_punned_t kernel, nk_stream_t stream,                          //
    nk_byte_t const *a_data, nk_byte_t const *b_data, nk_byte_t *result_data, //
    Py_ssize_t const *shape, Py_ssize_t const *a_strides,                     //
    Py_ssize_t const *b_strides, Py_ssize_t const *result_strides,            //
    size_t remaining_dims, size_t contiguous_tail_dims) {

    // Base case: all remaining dimensions are contiguous — one kernel call
    if (remaining_dims <= contiguous_tail_dims) {
        size_t contiguous_elements = 1;
        for (size_t dimension = 0; dimension < remaining_dims; ++dimension)
            contiguous_elements *= (size_t)shape[dimension];
        return kernel(a_data, b_data, contiguous_elements, result_data, stream);
    }

    // Iterate over the outermost non-contiguous dimension, then recurse
    size_t const dim_extent = (size_t)shape[0];
    nk_status_t status = nk_success_k;
    for (size_t position = 0; position < dim_extent && status == nk_success_k; ++position) {
        Py_ssize_t const signed_position = (Py_ssize_t)position;
        status = each_add_recursive(kernel, stream,                                    //
                                    a_data + signed_position * a_strides[0],           //
                                    b_data + signed_position * b_strides[0],           //
                                    result_data + signed_position * result_strides[0], //
                                    shape + 1, a_strides + 1,                          //
                                    b_strides + 1, result_strides + 1,                 //
                                    remaining_dims - 1, contiguous_tail_dims);
    }
    return status;
}

nk_status_t each_scale_recursive(                                    //
    nk_each_scale_punned_t kernel, nk_stream_t stream,               //
    nk_byte_t const *a_data, nk_byte_t *result_data,                 //
    nk_scalar_buffer_t const *alpha, nk_scalar_buffer_t const *beta, //
    Py_ssize_t const *shape, Py_ssize_t const *a_strides,            //
    Py_ssize_t const *result_strides,                                //
    size_t remaining_dims, size_t contiguous_tail_dims) {

    if (remaining_dims <= contiguous_tail_dims) {
        size_t contiguous_elements = 1;
        for (size_t dimension = 0; dimension < remaining_dims; ++dimension)
            contiguous_elements *= (size_t)shape[dimension];
        return kernel(a_data, contiguous_elements, alpha, beta, result_data, stream);
    }

    size_t const dim_extent = (size_t)shape[0];
    nk_status_t status = nk_success_k;
    for (size_t position = 0; position < dim_extent && status == nk_success_k; ++position) {
        Py_ssize_t const signed_position = (Py_ssize_t)position;
        status = each_scale_recursive(kernel, stream,                                    //
                                      a_data + signed_position * a_strides[0],           //
                                      result_data + signed_position * result_strides[0], //
                                      alpha, beta,                                       //
                                      shape + 1, a_strides + 1,                          //
                                      result_strides + 1,                                //
                                      remaining_dims - 1, contiguous_tail_dims);
    }
    return status;
}

nk_status_t each_fma_recursive(                                                                        //
    nk_each_fma_punned_t kernel, nk_stream_t stream,                                                   //
    nk_byte_t const *a_data, nk_byte_t const *b_data, nk_byte_t const *c_data, nk_byte_t *result_data, //
    nk_scalar_buffer_t const *alpha, nk_scalar_buffer_t const *beta,                                   //
    Py_ssize_t const *shape, Py_ssize_t const *a_strides,                                              //
    Py_ssize_t const *b_strides, Py_ssize_t const *c_strides,                                          //
    Py_ssize_t const *result_strides,                                                                  //
    size_t remaining_dims, size_t contiguous_tail_dims) {

    if (remaining_dims <= contiguous_tail_dims) {
        size_t contiguous_elements = 1;
        for (size_t dimension = 0; dimension < remaining_dims; ++dimension)
            contiguous_elements *= (size_t)shape[dimension];
        return kernel(a_data, b_data, c_data, contiguous_elements, alpha, beta, result_data, stream);
    }

    size_t const dim_extent = (size_t)shape[0];
    nk_status_t status = nk_success_k;
    for (size_t position = 0; position < dim_extent && status == nk_success_k; ++position) {
        Py_ssize_t const signed_position = (Py_ssize_t)position;
        status = each_fma_recursive(kernel, stream,                                    //
                                    a_data + signed_position * a_strides[0],           //
                                    b_data + signed_position * b_strides[0],           //
                                    c_data + signed_position * c_strides[0],           //
                                    result_data + signed_position * result_strides[0], //
                                    alpha, beta,                                       //
                                    shape + 1, a_strides + 1,                          //
                                    b_strides + 1, c_strides + 1,                      //
                                    result_strides + 1,                                //
                                    remaining_dims - 1, contiguous_tail_dims);
    }
    return status;
}

nk_status_t each_blend_recursive(                                             //
    nk_each_blend_punned_t kernel, nk_stream_t stream,                        //
    nk_byte_t const *a_data, nk_byte_t const *b_data, nk_byte_t *result_data, //
    nk_scalar_buffer_t const *alpha, nk_scalar_buffer_t const *beta,          //
    Py_ssize_t const *shape, Py_ssize_t const *a_strides,                     //
    Py_ssize_t const *b_strides, Py_ssize_t const *result_strides,            //
    size_t remaining_dims, size_t contiguous_tail_dims) {

    if (remaining_dims <= contiguous_tail_dims) {
        size_t contiguous_elements = 1;
        for (size_t dimension = 0; dimension < remaining_dims; ++dimension)
            contiguous_elements *= (size_t)shape[dimension];
        return kernel(a_data, b_data, contiguous_elements, alpha, beta, result_data, stream);
    }

    size_t const dim_extent = (size_t)shape[0];
    nk_status_t status = nk_success_k;
    for (size_t position = 0; position < dim_extent && status == nk_success_k; ++position) {
        Py_ssize_t const signed_position = (Py_ssize_t)position;
        status = each_blend_recursive(kernel, stream,                                    //
                                      a_data + signed_position * a_strides[0],           //
                                      b_data + signed_position * b_strides[0],           //
                                      result_data + signed_position * result_strides[0], //
                                      alpha, beta,                                       //
                                      shape + 1, a_strides + 1,                          //
                                      b_strides + 1, result_strides + 1,                 //
                                      remaining_dims - 1, contiguous_tail_dims);
    }
    return status;
}

nk_status_t each_unary_recursive(                         //
    nk_kernel_trig_punned_t kernel, nk_stream_t stream,   //
    nk_byte_t const *a_data, nk_byte_t *result_data,      //
    Py_ssize_t const *shape, Py_ssize_t const *a_strides, //
    Py_ssize_t const *result_strides,                     //
    size_t remaining_dims, size_t contiguous_tail_dims) {

    if (remaining_dims <= contiguous_tail_dims) {
        size_t contiguous_elements = 1;
        for (size_t dimension = 0; dimension < remaining_dims; ++dimension)
            contiguous_elements *= (size_t)shape[dimension];
        return kernel(a_data, contiguous_elements, result_data, stream);
    }

    size_t const dim_extent = (size_t)shape[0];
    nk_status_t status = nk_success_k;
    for (size_t position = 0; position < dim_extent && status == nk_success_k; ++position) {
        Py_ssize_t const signed_position = (Py_ssize_t)position;
        status = each_unary_recursive(kernel, stream,                                    //
                                      a_data + signed_position * a_strides[0],           //
                                      result_data + signed_position * result_strides[0], //
                                      shape + 1, a_strides + 1,                          //
                                      result_strides + 1,                                //
                                      remaining_dims - 1, contiguous_tail_dims);
    }
    return status;
}

/** Return a Python scalar from a tensor byte offset using nk_scalar_buffer_to_py_number. */
static PyObject *tensor_read_scalar(Tensor *tensor, size_t byte_offset) {
    size_t elem_size = nk_dtype_bytes_per_value(tensor->dtype);
    if (!elem_size) {
        PyErr_SetString(PyExc_TypeError, "unsupported dtype for indexing");
        return NULL;
    }
    if (!tensor_on_host(tensor)) return NULL;
    nk_scalar_buffer_t buf;
    memset(&buf, 0, sizeof(buf));
    memcpy(&buf, tensor->data + byte_offset, elem_size);
    return nk_scalar_buffer_to_py_number(&buf, tensor->dtype);
}

size_t dimensions_to_values(nk_dtype_t dtype, size_t dimensions) {
    return dimensions / (size_t)nk_dimensions_per_value(dtype);
}

Py_ssize_t storage_extent(nk_dtype_t dtype, size_t rank, Py_ssize_t const *shape, size_t dimension) {
    if (dimension + 1 != rank) return shape[dimension];
    return (Py_ssize_t)dimensions_to_values(dtype, (size_t)shape[dimension]);
}

int validate_packed_dimensions(nk_dtype_t dtype, size_t rank, Py_ssize_t const *shape) {
    nk_size_t const dimensions_per_value = nk_dimensions_per_value(dtype);
    if (dimensions_per_value <= 1) return 1;
    if (rank == 0) {
        PyErr_Format(PyExc_ValueError, "packed dtype '%s' needs at least one dimension", nk_dtype_python_name(dtype));
        return 0;
    }
    if ((nk_size_t)shape[rank - 1] % dimensions_per_value == 0) return 1;
    PyErr_Format(PyExc_ValueError, "last dimension %zd must be a multiple of %zu for dtype '%s'", shape[rank - 1],
                 (size_t)dimensions_per_value, nk_dtype_python_name(dtype));
    return 0;
}

int strides_are_c_contiguous(nk_dtype_t dtype, size_t rank, Py_ssize_t const *shape, Py_ssize_t const *strides) {
    Py_ssize_t expected = (Py_ssize_t)nk_dtype_bytes_per_value(dtype);
    for (size_t dimension = rank; dimension-- > 0;) {
        if (strides[dimension] != expected) return 0;
        expected *= storage_extent(dtype, rank, shape, dimension);
    }
    return 1;
}

/** Check if a tensor is C-contiguous, row-major. */
static int tensor_is_c_contig(Tensor *tensor) {
    return strides_are_c_contiguous(tensor->dtype, tensor->rank, tensor->shape, tensor->strides);
}

/** Check if a tensor is Fortran-contiguous, column-major. */
static int tensor_is_f_contig(Tensor *tensor) {
    Py_ssize_t expected = (Py_ssize_t)nk_dtype_bytes_per_value(tensor->dtype);
    for (size_t dimension = 0; dimension < tensor->rank; dimension++) {
        if (tensor->strides[dimension] != expected) return 0;
        expected *= storage_extent(tensor->dtype, tensor->rank, tensor->shape, dimension);
    }
    return 1;
}

/** Read dimension @p lane of the packed value at @p byte_offset as a Python number. */
static PyObject *tensor_read_packed_scalar(Tensor *tensor, size_t byte_offset, size_t lane) {
    if (!tensor_on_host(tensor)) return NULL;
    nk_f64_t lanes[NUMKONG_BITS_PER_BYTE];
    if (!check_status(nk_cast_best(tensor->data + byte_offset, tensor->dtype, lanes, nk_f64_k,
                                   nk_dimensions_per_value(tensor->dtype), nk_cap_cpus_k, NULL)))
        return NULL;
    if (nk_dtype_family(tensor->dtype) == nk_dtype_family_float_k) return PyFloat_FromDouble(lanes[lane]);
    return PyLong_FromLongLong((long long)lanes[lane]);
}

/**
 *  @brief Bounded free-list of dead view headers, recycled to skip PyObject_New / tp_free churn.
 *
 *  Views, `parent != NULL`, borrowing the parent's storage, churn heavily: every slice, integer
 *  index, `.T`, @c flatten, and iteration step mints a fixed-size header torn down moments later.
 *  Rather than round-trip each header through the allocator, @c Tensor_dealloc parks a dead view on
 *  this intrusive list — the @c parent field doubles as the next-link — and the view constructors
 *  pop one back, reviving it with @c PyObject_Init. Legal because Tensor is a non-GC,
 *  fixed-basicsize type. Owning tensors are never pooled: their `parent == NULL` sentinel would
 *  collide with the link, and their @c data buffer must be freed.
 */
#define NUMKONG_VIEW_FREELIST_CAP 64

static Tensor *g_view_freelist_head = NULL;
static size_t g_view_freelist_count = 0;

#ifdef Py_GIL_DISABLED
static PyMutex g_view_freelist_mutex = {0};
#endif

/** Take the free-list mutex in free-threaded builds; elsewhere the GIL serializes callers. */
static void tensor_view_freelist_lock(void) {
#ifdef Py_GIL_DISABLED
    PyMutex_Lock(&g_view_freelist_mutex);
#endif
}

/** Release the free-list mutex taken by @c tensor_view_freelist_lock. */
static void tensor_view_freelist_unlock(void) {
#ifdef Py_GIL_DISABLED
    PyMutex_Unlock(&g_view_freelist_mutex);
#endif
}

/** Park a dead view header for reuse. Returns 1 if pooled, 0 if the caller must free it. */
static int tensor_view_freelist_push(Tensor *view) {
    int pooled = 0;
    tensor_view_freelist_lock();
    if (g_view_freelist_count < NUMKONG_VIEW_FREELIST_CAP) {
        view->parent = (PyObject *)g_view_freelist_head; // reuse `parent` as the intrusive next-link
        g_view_freelist_head = view;
        g_view_freelist_count++;
        pooled = 1;
    }
    tensor_view_freelist_unlock();
    return pooled;
}

/** Pop and revive a pooled view header, or NULL when the pool is empty. */
static Tensor *tensor_view_freelist_pop(void) {
    Tensor *view = NULL;
    tensor_view_freelist_lock();
    if (g_view_freelist_head) {
        view = g_view_freelist_head;
        g_view_freelist_head = (Tensor *)view->parent; // unlink
        g_view_freelist_count--;
    }
    tensor_view_freelist_unlock();
    if (view) PyObject_Init((PyObject *)view, TensorType); // dead header → live, refcount 1
    return view;
}

/** Allocate a view header, preferring a recycled one over a fresh PyObject_New. */
static Tensor *tensor_view_header_new(void) {
    Tensor *view = tensor_view_freelist_pop();
    if (view) return view;
    return PyObject_New(Tensor, TensorType);
}

/** Drain the view free-list at interpreter teardown, wired as the module's m_free. */
void nk_tensor_view_freelist_clear(void) {
    tensor_view_freelist_lock();
    Tensor *node = g_view_freelist_head;
    while (node) {
        Tensor *next = (Tensor *)node->parent;
        PyObject_Free(node);
        node = next;
    }
    g_view_freelist_head = NULL;
    g_view_freelist_count = 0;
    tensor_view_freelist_unlock();
}

/* The limited API lacks critical sections, and there the GIL already serializes these blocks. */
#ifndef Py_BEGIN_CRITICAL_SECTION
#define Py_BEGIN_CRITICAL_SECTION(object)         {
#define Py_END_CRITICAL_SECTION()                 }
#define Py_BEGIN_CRITICAL_SECTION2(first, second) {
#define Py_END_CRITICAL_SECTION2()                }
#endif

PyObject *tensor_export_(PyObject *owner) {
    Py_INCREF(owner);
    if (!PyObject_TypeCheck(owner, TensorType)) return owner;
    Py_BEGIN_CRITICAL_SECTION(owner);
    ((Tensor *)owner)->exports++;
    Py_END_CRITICAL_SECTION();
    return owner;
}

void tensor_release_(PyObject *owner) {
    if (PyObject_TypeCheck(owner, TensorType)) {
        Py_BEGIN_CRITICAL_SECTION(owner);
        ((Tensor *)owner)->exports--;
        Py_END_CRITICAL_SECTION();
    }
    Py_DECREF(owner);
}

static void Tensor_dealloc(PyObject *self) {
    Tensor *tensor = (Tensor *)self;
    Py_DECREF(Py_TYPE(self)); // also for pooled headers, as `PyObject_Init` takes the reference again
    if (tensor->parent == NULL) {
        // The stream it was made on may be gone by now, so naming none waits for the device instead
        if (tensor->memory) {
            size_t const bytes = dimensions_to_values(tensor->dtype, tensor->capacity) *
                                 nk_dtype_bytes_per_value(tensor->dtype);
            nk_allocator_t allocator;
            if (tensor->memory(&allocator, tensor->capabilities) == nk_success_k) {
                Py_BEGIN_ALLOW_THREADS;
                allocator.free(tensor->data, bytes, allocator.handle, NULL);
                Py_END_ALLOW_THREADS;
            }
        }
        else PyMem_Free(tensor->data); // owns the buffer; PyMem_Free(NULL) is a no-op
        PyObject_Free(self);
        return;
    }
    // View: let its owner go, then park the header for reuse.
    tensor_release_(tensor->parent);
    if (tensor_view_freelist_push(tensor)) return;
    PyObject_Free(self);
}

/** Counts the elements of @p shape and their bytes. */
static int shape_element_and_byte_counts_checked_(nk_dtype_t dtype, size_t rank, Py_ssize_t const *shape,
                                                  size_t *total_items, size_t *total_bytes) {
    size_t const item_size = nk_dtype_bytes_per_value(dtype);
    *total_items = 1;
    for (size_t i = 0; i < rank; i++) {
        if (shape[i] > 0 && *total_items > SIZE_MAX / (size_t)shape[i]) {
            PyErr_SetString(PyExc_OverflowError, "Tensor shape too large");
            return 0;
        }
        *total_items *= (size_t)shape[i];
    }
    size_t const total_values = dimensions_to_values(dtype, *total_items);
    if (item_size > 0 && total_values > (SIZE_MAX - NUMKONG_TENSOR_PADDING_) / item_size) {
        PyErr_SetString(PyExc_OverflowError, "Tensor allocation too large");
        return 0;
    }
    *total_bytes = total_values * item_size;
    return 1;
}

/** An owning Tensor of @p shape with no storage yet, @c capacity elements of @p total_bytes. */
static Tensor *tensor_header_new(nk_dtype_t dtype, size_t rank, Py_ssize_t const *shape, size_t *total_bytes) {
    if (rank > NUMKONG_TENSOR_MAX_RANK) {
        PyErr_Format(PyExc_ValueError, "Tensor rank %zu exceeds maximum %d", rank, NUMKONG_TENSOR_MAX_RANK);
        return NULL;
    }

    if (!validate_packed_dimensions(dtype, rank, shape)) return NULL;

    size_t total_items;
    if (!shape_element_and_byte_counts_checked_(dtype, rank, shape, &total_items, total_bytes)) return NULL;

    Tensor *tensor = PyObject_New(Tensor, TensorType);
    if (!tensor) {
        PyErr_NoMemory();
        return NULL;
    }

    tensor->dtype = dtype;
    tensor->rank = rank;
    tensor->parent = NULL;
    tensor->data = NULL;
    tensor->capacity = total_items;
    tensor->exports = 0;
    tensor->device = (DLDevice) {kDLCPU, 0};
    tensor->capabilities = 0;
    tensor->memory = NULL;

    for (size_t i = 0; i < NUMKONG_TENSOR_MAX_RANK; i++) {
        tensor->shape[i] = (i < rank) ? shape[i] : 0;
        tensor->strides[i] = 0;
    }
    compute_contiguous_strides(rank, shape, dtype, tensor->strides);
    return tensor;
}

Tensor *Tensor_new(nk_dtype_t dtype, size_t rank, Py_ssize_t const *shape) {
    size_t total_bytes = 0;
    Tensor *tensor = tensor_header_new(dtype, rank, shape, &total_bytes);
    if (!tensor) return NULL;

    // Storage lives in a separate heap buffer so `reserve()` can grow it in place. A zero-element
    // tensor keeps `data == NULL`; `Tensor_dealloc` frees the buffer only when this owns it.
    if (total_bytes > 0) {
        tensor->data = PyMem_Malloc(total_bytes + NUMKONG_TENSOR_PADDING_);
        if (!tensor->data) {
            Py_DECREF(tensor);
            PyErr_NoMemory();
            return NULL;
        }
    }
    return tensor;
}

/** An owning Tensor of @p shape in the memory @p initialize hands out for @p capabilities on
 *  @p stream, which frees it the way it came. Only a @c numkong.Stream as @p stream_object , the
 *  call's <tt>stream=</tt>, names the device of CUDA or ROCm device memory. */
static Tensor *Tensor_new_in(nk_dtype_t dtype, size_t rank, Py_ssize_t const *shape, nk_capability_t capabilities,
                             nk_stream_t stream, PyObject *stream_object, nk_py_allocator_init_t initialize) {
    DLDevice device = {kDLCPU, 0};
    nk_capability_t const vendor = gpu_vendor(capabilities);
    // Device memory of the CPU and Metal is the host's
    if (initialize == nk_allocator_init_device_best && vendor && vendor != nk_cap_metal_k) {
        device = (DLDevice) {vendor == nk_cap_rocm_k ? kDLROCM : kDLCUDA, stream_ordinal(stream_object, capabilities)};
        if (device.device_id < 0) {
            PyErr_SetString(PyExc_ValueError, "MemoryKind.DEVICE needs stream=, a Stream on the device to allocate on");
            return NULL;
        }
    }
    size_t total_bytes = 0;
    Tensor *tensor = tensor_header_new(dtype, rank, shape, &total_bytes);
    if (!tensor) return NULL;
    nk_allocator_t allocator;
    if (!check_status(initialize(&allocator, capabilities))) {
        Py_DECREF(tensor);
        return NULL;
    }
    tensor->device = device, tensor->capabilities = capabilities, tensor->memory = initialize;
    Py_BEGIN_ALLOW_THREADS;
    tensor->data = allocator.allocate(total_bytes, allocator.handle, stream);
    Py_END_ALLOW_THREADS;
    if (tensor->data || !total_bytes) return tensor;
    Py_DECREF(tensor);
    PyErr_NoMemory();
    return NULL;
}

Tensor *Tensor_new_unified(nk_dtype_t dtype, size_t rank, Py_ssize_t const *shape, nk_capability_t capabilities,
                           nk_stream_t stream) {
    return Tensor_new_in(dtype, rank, shape, capabilities, stream, NULL, nk_allocator_init_unified_best);
}

Tensor *Tensor_view(Tensor *source, Py_ssize_t offset, nk_dtype_t dtype, size_t rank, Py_ssize_t const *shape,
                    Py_ssize_t const *strides) {
    if (rank > NUMKONG_TENSOR_MAX_RANK) {
        PyErr_Format(PyExc_ValueError, "View rank %zu exceeds maximum %d", rank, NUMKONG_TENSOR_MAX_RANK);
        return NULL;
    }

    Tensor *view = tensor_view_header_new();
    if (!view) {
        PyErr_NoMemory();
        return NULL;
    }

    view->dtype = dtype;
    view->rank = rank;
    view->exports = 0;
    view->device = source->device;
    view->capabilities = source->capabilities;

    size_t numel = 1;
    for (size_t i = 0; i < NUMKONG_TENSOR_MAX_RANK; i++) {
        view->shape[i] = (i < rank) ? shape[i] : 0;
        view->strides[i] = (i < rank) ? strides[i] : 0;
        if (i < rank) numel *= (size_t)shape[i];
    }
    view->capacity = numel; // a view owns no storage; capacity == numel (informational)

    // Counted first, so no other thread's `reserve` moves the data read after it
    view->parent = tensor_export_(source->parent ? source->parent : (PyObject *)source);
    view->data = source->data + offset;

    return view;
}

PackedBuffer *PackedBuffer_new(PyTypeObject *type, nk_dtype_t dtype, nk_size_t bytes, Tensor *storage) {
    PackedBuffer *packed = PyObject_NewVar(PackedBuffer, type, storage ? 0 : (Py_ssize_t)bytes);
    if (!packed) return NULL;
    packed->dtype = dtype;
    packed->bytes = bytes;
    packed->storage = storage ? (Tensor *)tensor_export_((PyObject *)storage) : NULL;
    return packed;
}

PackedBuffer *PackedBuffer_refill(PackedBuffer *packed, nk_size_t bytes) {
    Tensor const *const storage = packed->storage;
    size_t capacity = storage ? nk_dtype_bytes_per_value(storage->dtype) : (size_t)Py_SIZE((PyObject *)packed);
    for (size_t axis = 0; storage && axis < storage->rank; axis++)
        capacity *= (size_t)storage_extent(storage->dtype, storage->rank, storage->shape, axis);
    if (bytes > capacity) {
        PyErr_Format(PyExc_ValueError, "the pack holds %zu bytes, and these operands take %zu", capacity,
                     (size_t)bytes);
        return NULL;
    }
    Py_INCREF((PyObject *)packed);
    return packed;
}

void PackedBuffer_dealloc(PyObject *self) {
    PackedBuffer *packed = (PackedBuffer *)self;
    if (packed->storage) tensor_release_((PyObject *)packed->storage);
    Py_DECREF(Py_TYPE(self));
    PyObject_Free(self);
}

int device_capabilities(DLDevice device, nk_capability_t *capabilities) {
    if (device.device_type != kDLCUDA && device.device_type != kDLROCM) {
        PyErr_Format(PyExc_ValueError, "NumKong has no kernels for DLPack device type %d", (int)device.device_type);
        return 0;
    }
    nk_status_t const status = device.device_type == kDLROCM
                                   ? nk_capabilities_enabled_rocm((nk_size_t)device.device_id, capabilities)
                                   : nk_capabilities_enabled_cuda((nk_size_t)device.device_id, capabilities);
    if (status == nk_success_k && *capabilities) return 1;
    PyErr_Format(PyExc_ValueError, "NumKong has no kernels for %s device %d: %s",
                 device.device_type == kDLROCM ? "ROCm" : "CUDA", (int)device.device_id,
                 status == nk_success_k ? "this build lacks its capabilities" : nk_status_name(status));
    return 0;
}

int dispatch_device(PyObject *const *operands, size_t count, PyObject *out, char const *name,
                    nk_capability_t *capabilities, nk_stream_or_threads_t *stream) {
    DLDevice device;
    if (!operands_device(operands, count, out, &device))
        return PyErr_Format(PyExc_ValueError, "%s needs every operand and out on one device", name), -1;
    if (device.device_type != kDLCPU && !device_capabilities(device, capabilities)) return -1;
    if (!settle_stream(*capabilities, stream)) return -1;
    if (!(*capabilities & nk_cap_gpus_k)) return *capabilities &= nk_cap_cpus_k, 0;
    *capabilities &= nk_cap_gpus_k;
    if (!out || out == Py_None)
        return PyErr_Format(PyExc_ValueError, "%s on a GPU needs out=, a Tensor its device reaches", name), -1;
    return 1;
}

PyObject *PackedBuffer_get_dtype(PyObject *self, void *closure) {
    nk_unused_(closure);
    return PyUnicode_FromString(nk_dtype_python_name(((PackedBuffer *)self)->dtype));
}

PyObject *PackedBuffer_get_nbytes(PyObject *self, void *closure) {
    nk_unused_(closure);
    return PyLong_FromSize_t(((PackedBuffer *)self)->bytes);
}

int PackedBuffer_capabilities(PackedBuffer const *packed, nk_capability_t *capabilities) {
    DLDevice const device = PackedBuffer_device(packed);
    if (device.device_type != kDLCPU) return device_capabilities(device, capabilities);
    *capabilities = packed->storage && packed->storage->capabilities ? packed->storage->capabilities : nk_cap_cpus_k;
    return 1;
}

DLDevice py_object_device(PyObject *object) {
    return PyObject_TypeCheck(object, TensorType) ? ((Tensor *)object)->device : (DLDevice) {kDLCPU, 0};
}

int operands_device(PyObject *const *operands, size_t count, PyObject *out, DLDevice *device) {
    Tensor const *local = NULL;
    for (size_t index = 0; index <= count; ++index) {
        PyObject *const operand = index < count ? operands[index] : out;
        if (!local && operand && py_object_device(operand).device_type != kDLCPU) local = (Tensor *)operand;
    }
    *device = local ? local->device : (DLDevice) {kDLCPU, 0};
    for (size_t index = 0; local && index <= count; ++index) {
        PyObject *const operand = index < count ? operands[index] : out;
        if (!operand || operand == Py_None || same_device(py_object_device(operand), *device)) continue;
        if (!PyObject_TypeCheck(operand, TensorType) || py_object_device(operand).device_type != kDLCPU ||
            tensor_vendor((Tensor *)operand) != tensor_vendor(local))
            return 0;
    }
    return 1;
}

int tensor_on_host(Tensor const *tensor) {
    if (tensor->device.device_type == kDLCPU) return 1;
    PyErr_Format(PyExc_BufferError,
                 "Tensor lives on %s device %d, which host code cannot read; only GPU paths, given out=, run on it",
                 tensor->device.device_type == kDLCUDA ? "CUDA" : "ROCm", (int)tensor->device.device_id);
    return 0;
}

/** Create a 0D scalar tensor. */
static Tensor *Tensor_scalar(nk_dtype_t dtype, void const *value) {
    size_t const item_size = nk_dtype_bytes_per_value(dtype);
    Tensor *tensor = PyObject_New(Tensor, TensorType);
    if (!tensor) {
        PyErr_NoMemory();
        return NULL;
    }

    tensor->dtype = dtype;
    tensor->rank = 0;
    tensor->parent = NULL;
    tensor->data = NULL;
    tensor->capacity = 1;
    tensor->capabilities = 0;
    tensor->memory = NULL;
    tensor->exports = 0;
    tensor->device = (DLDevice) {kDLCPU, 0};
    for (size_t i = 0; i < NUMKONG_TENSOR_MAX_RANK; i++) {
        tensor->shape[i] = 0;
        tensor->strides[i] = 0;
    }

    tensor->data = PyMem_Malloc(item_size + NUMKONG_TENSOR_PADDING_);
    if (!tensor->data) {
        Py_DECREF(tensor);
        PyErr_NoMemory();
        return NULL;
    }
    memcpy(tensor->data, value, item_size);

    return tensor;
}

/** Convert a 0D Tensor to a Python float. */
static PyObject *Tensor_float(PyObject *self) {
    Tensor *tensor = (Tensor *)self;
    if (tensor->rank != 0) {
        PyErr_SetString(PyExc_TypeError, "only 0-dimensional tensors can be converted to float");
        return NULL;
    }
    PyObject *scalar = tensor_read_scalar(tensor, 0);
    if (!scalar) return NULL;
    PyObject *result = PyNumber_Float(scalar);
    Py_DECREF(scalar);
    return result;
}

/** Convert a 0D Tensor to a Python int. */
static PyObject *Tensor_int(PyObject *self) {
    Tensor *tensor = (Tensor *)self;
    if (tensor->rank != 0) {
        PyErr_SetString(PyExc_TypeError, "only 0-dimensional tensors can be converted to int");
        return NULL;
    }
    PyObject *scalar = tensor_read_scalar(tensor, 0);
    if (!scalar) return NULL;
    PyObject *result = PyNumber_Long(scalar);
    Py_DECREF(scalar);
    return result;
}

static PyObject *Tensor_positive(PyObject *self) { return Tensor_copy(self, NULL, 0, NULL); }

/** Compute C-contiguous strides for a tensor shape. */
void compute_contiguous_strides(size_t rank, Py_ssize_t const *shape, nk_dtype_t dtype, Py_ssize_t *strides_out) {
    if (rank == 0) return;
    strides_out[rank - 1] = (Py_ssize_t)nk_dtype_bytes_per_value(dtype);
    for (size_t d = rank - 1; d > 0; --d) strides_out[d - 1] = strides_out[d] * storage_extent(dtype, rank, shape, d);
}

#if NUMKONG_TARGET_NEON

/** Gathers reversed or every-other values 16 bytes at a time, returning how many; scalar loads
 *  move one value each, which the casts outrun. */
NUMKONG_INLINE size_t gather_blocks_neon_(nk_byte_t *to, nk_byte_t const *from, Py_ssize_t from_stride_bytes,
                                          size_t count, size_t width) {
    size_t const lanes = 16 / width;
    size_t done = 0;
    if (from_stride_bytes == -(Py_ssize_t)width)
        for (; done + lanes <= count; done += lanes) {
            uint8x16_t block = vld1q_u8(from - (done + lanes - 1) * width);
            if (width == 1) block = vrev64q_u8(block);
            else if (width == 2) block = vreinterpretq_u8_u16(vrev64q_u16(vreinterpretq_u16_u8(block)));
            else if (width == 4) block = vreinterpretq_u8_u32(vrev64q_u32(vreinterpretq_u32_u8(block)));
            vst1q_u8(to + done * width, vextq_u8(block, block, 8));
        }
    else if (from_stride_bytes == 2 * (Py_ssize_t)width)
        // The second register ends in a skipped value, so a following value must exist
        for (; done + lanes < count; done += lanes) {
            uint8x16_t const low = vld1q_u8(from + 2 * done * width), high = vld1q_u8(from + 2 * done * width + 16);
            uint8x16_t block;
            if (width == 1) block = vuzp1q_u8(low, high);
            else if (width == 2)
                block = vreinterpretq_u8_u16(vuzp1q_u16(vreinterpretq_u16_u8(low), vreinterpretq_u16_u8(high)));
            else if (width == 4)
                block = vreinterpretq_u8_u32(vuzp1q_u32(vreinterpretq_u32_u8(low), vreinterpretq_u32_u8(high)));
            else block = vreinterpretq_u8_u64(vuzp1q_u64(vreinterpretq_u64_u8(low), vreinterpretq_u64_u8(high)));
            vst1q_u8(to + done * width, block);
        }
    return done;
}

/** Transposes the square block of @p width -byte lanes held in @p registers. */
NUMKONG_INLINE void transpose_block_neon_(uint8x16_t *registers, size_t width) {
    // Swap off-diagonal squares of lanes, doubling their side until it spans half a register
    for (size_t half = 1, bytes = width; bytes < 16; half *= 2, bytes *= 2)
        for (size_t i = 0; i < 16 / width; ++i) {
            if (i & half) continue;
            uint8x16_t const a = registers[i], b = registers[i + half];
            if (bytes == 1) registers[i] = vtrn1q_u8(a, b), registers[i + half] = vtrn2q_u8(a, b);
            else if (bytes == 2) {
                uint16x8_t const x = vreinterpretq_u16_u8(a), y = vreinterpretq_u16_u8(b);
                registers[i] = vreinterpretq_u8_u16(vtrn1q_u16(x, y));
                registers[i + half] = vreinterpretq_u8_u16(vtrn2q_u16(x, y));
            }
            else if (bytes == 4) {
                uint32x4_t const x = vreinterpretq_u32_u8(a), y = vreinterpretq_u32_u8(b);
                registers[i] = vreinterpretq_u8_u32(vtrn1q_u32(x, y));
                registers[i + half] = vreinterpretq_u8_u32(vtrn2q_u32(x, y));
            }
            else {
                uint64x2_t const x = vreinterpretq_u64_u8(a), y = vreinterpretq_u64_u8(b);
                registers[i] = vreinterpretq_u8_u64(vtrn1q_u64(x, y));
                registers[i + half] = vreinterpretq_u8_u64(vtrn2q_u64(x, y));
            }
        }
}

/** Gathers a tile whose rows are contiguous in the source, as transposed square blocks; returns
 *  how many leading columns of the first @p block_rows rows it filled. */
NUMKONG_INLINE size_t transpose_tile_neon_(nk_byte_t *tile, nk_byte_t const *corner, Py_ssize_t column_stride_bytes,
                                           size_t block_rows, size_t columns, size_t width) {
    size_t const lanes = 16 / width;
    size_t const block_columns = columns - columns % lanes;
    for (size_t row = 0; row < block_rows; row += lanes)
        for (size_t column = 0; column < block_columns; column += lanes) {
            uint8x16_t registers[16];
            for (size_t i = 0; i < lanes; ++i)
                registers[i] = vld1q_u8(corner + (Py_ssize_t)(column + i) * column_stride_bytes + row * width);
            transpose_block_neon_(registers, width);
            for (size_t i = 0; i < lanes; ++i) vst1q_u8(tile + ((row + i) * columns + column) * width, registers[i]);
        }
    return block_columns;
}
#endif

/** Copies values between strided runs, with @p width bytes known where this inlines. */
NUMKONG_INLINE void copy_values_(nk_byte_t *to, Py_ssize_t to_stride_bytes, nk_byte_t const *from,
                                 Py_ssize_t from_stride_bytes, size_t count, size_t width) {
    size_t i = 0;
#if NUMKONG_TARGET_NEON
    if (to_stride_bytes == (Py_ssize_t)width && width <= 8)
        i = gather_blocks_neon_(to, from, from_stride_bytes, count, width);
#endif
#if NUMKONG_TARGET_NEON
    // Four values per step, as far apart values are bound by the loop otherwise, and only on Arm:
    // GCC turns the plain loop into better x86 code
    for (; i + 4 <= count; i += 4)
        for (size_t j = i; j < i + 4; ++j)
            nk_copy_bytes_(to + (Py_ssize_t)j * to_stride_bytes, from + (Py_ssize_t)j * from_stride_bytes, width);
#endif
    for (; i < count; ++i)
        nk_copy_bytes_(to + (Py_ssize_t)i * to_stride_bytes, from + (Py_ssize_t)i * from_stride_bytes, width);
}

/** Dispatches on the value width, so that each one compiles to plain loads and stores. */
static void copy_strided_values_(nk_byte_t *to, Py_ssize_t to_stride_bytes, nk_byte_t const *from,
                                 Py_ssize_t from_stride_bytes, size_t count, size_t width) {
    switch (width) {
    case 1: copy_values_(to, to_stride_bytes, from, from_stride_bytes, count, 1); break;
    case 2: copy_values_(to, to_stride_bytes, from, from_stride_bytes, count, 2); break;
    case 4: copy_values_(to, to_stride_bytes, from, from_stride_bytes, count, 4); break;
    case 8: copy_values_(to, to_stride_bytes, from, from_stride_bytes, count, 8); break;
    default: copy_values_(to, to_stride_bytes, from, from_stride_bytes, count, width); break;
    }
}

/** Copies a tile of a plane into @p tile, row by row, with @p width bytes known where inlined. */
NUMKONG_INLINE void gather_rows_(nk_byte_t *tile, nk_byte_t const *corner, Py_ssize_t const *strides, size_t rows,
                                 size_t columns, size_t width) {
    size_t block_rows = 0, block_columns = 0;
#if NUMKONG_TARGET_NEON
    if (width <= 8 && strides[0] == (Py_ssize_t)width) {
        block_rows = rows - rows % (16 / width);
        block_columns = transpose_tile_neon_(tile, corner, strides[1], block_rows, columns, width);
    }
#endif
    // The rows and columns that whole blocks leave
    for (size_t i = 0; i < rows; ++i) {
        size_t const done = i < block_rows ? block_columns : 0;
        nk_byte_t *row = tile + (i * columns + done) * width;
        nk_byte_t const *source = corner + (Py_ssize_t)i * strides[0] + (Py_ssize_t)done * strides[1];
        if (strides[1] == (Py_ssize_t)width) memcpy(row, source, (columns - done) * width);
        else copy_values_(row, (Py_ssize_t)width, source, strides[1], columns - done, width);
    }
}

/** Dispatches @ref gather_rows_ on the value width, once for all the rows. */
static void gather_tile_(nk_byte_t *tile, nk_byte_t const *corner, Py_ssize_t const *strides, size_t rows,
                         size_t columns, size_t width) {
    switch (width) {
    case 1: gather_rows_(tile, corner, strides, rows, columns, 1); break;
    case 2: gather_rows_(tile, corner, strides, rows, columns, 2); break;
    case 4: gather_rows_(tile, corner, strides, rows, columns, 4); break;
    case 8: gather_rows_(tile, corner, strides, rows, columns, 8); break;
    default: gather_rows_(tile, corner, strides, rows, columns, width); break;
    }
}

/** Casts a strided run in contiguous batches; packed values are @c unexpected_dimensions_k. */
static nk_status_t cast_strided_run_(nk_byte_t const *from, nk_dtype_t from_dtype, Py_ssize_t from_stride_bytes,
                                     nk_byte_t *to, nk_dtype_t to_dtype, Py_ssize_t to_stride_bytes, size_t count) {
    size_t const from_bytes = nk_dtype_bits(from_dtype) / NUMKONG_BITS_PER_BYTE;
    size_t const to_bytes = nk_dtype_bits(to_dtype) / NUMKONG_BITS_PER_BYTE;
    if (!from_bytes || !to_bytes || nk_dimensions_per_value(from_dtype) != 1 || nk_dimensions_per_value(to_dtype) != 1)
        return nk_unexpected_dimensions_k;

    // A spare cache line accommodates older MSVC masked-store lowering.
    enum { batch_bytes = 1024, padding_bytes = 64 };
    nk_align_(64) nk_byte_t gathered[batch_bytes + padding_bytes];
    nk_align_(64) nk_byte_t converted[batch_bytes + padding_bytes];
    size_t const batch_count = batch_bytes / (from_bytes > to_bytes ? from_bytes : to_bytes);
    for (size_t offset = 0; offset < count;) {
        size_t const batch = count - offset < batch_count ? count - offset : batch_count;
        nk_byte_t const *source = from + (Py_ssize_t)offset * from_stride_bytes;
        nk_byte_t *destination = to + (Py_ssize_t)offset * to_stride_bytes;
        if (from_stride_bytes != (Py_ssize_t)from_bytes) {
            copy_strided_values_(gathered, (Py_ssize_t)from_bytes, source, from_stride_bytes, batch, from_bytes);
            source = gathered;
        }
        nk_byte_t *output = to_stride_bytes == (Py_ssize_t)to_bytes ? destination : converted;
        nk_status_t const status = nk_cast_best(source, from_dtype, output, to_dtype, batch, nk_cap_cpus_k, NULL);
        if (status != nk_success_k) return status;
        if (to_stride_bytes != (Py_ssize_t)to_bytes)
            copy_strided_values_(destination, to_stride_bytes, converted, (Py_ssize_t)to_bytes, batch, to_bytes);
        offset += batch;
    }
    return nk_success_k;
}

/** Whether two axes are faster cast in tiles than as runs of @p extent_b values along @c b, which
 *  lie farther apart than those of axis @c a: when SIMD can transpose the tiles, or when the runs
 *  lie far apart and are either too short to batch or too long to stay cached until the next one,
 *  which power-of-two strides bring on early. */
static int cast_tiles_(Py_ssize_t extent_a, Py_ssize_t extent_b, Py_ssize_t source_stride_a, Py_ssize_t source_stride_b,
                       nk_dtype_t source_dtype, nk_dtype_t dest_dtype) {
    size_t const far_stride_bytes = 1024, short_run = 128;
    // Measured on Apple M4, whose L1 has 8 ways of 16 KiB; runs past `longest_run` fall out anyway,
    // though 8-byte outputs gain nothing from tiles there, as their writes dominate
    size_t const ways = 8, way_bytes = 16384;
    size_t const longest_run = nk_dtype_bits(dest_dtype) < 64 ? 1600 : (size_t)-1;
    size_t const a = (size_t)(source_stride_a < 0 ? -source_stride_a : source_stride_a);
    size_t const b = (size_t)(source_stride_b < 0 ? -source_stride_b : source_stride_b);
    if (extent_a < 8 || a == 0 || a >= b) return 0;
#if NUMKONG_TARGET_NEON
    // Transposing registers beats gathering one value per load, once those lie a cache line apart
    size_t const width = nk_dtype_bits(source_dtype) / NUMKONG_BITS_PER_BYTE, line_bytes = 128;
    if (source_stride_a == (Py_ssize_t)width && b >= line_bytes && extent_a >= 16 && extent_b >= 16) return 1;
#else
    nk_unused_(source_dtype);
#endif
    if (b < far_stride_bytes) return 0;

    size_t const alignment = b & (~b + 1);
    size_t const in_one_way = way_bytes / (alignment < way_bytes ? alignment : way_bytes);
    size_t const cached = ways * in_one_way < longest_run ? ways * in_one_way : longest_run;
    return (size_t)extent_b <= short_run || (size_t)extent_b > cached;
}

/** Casts a plane in blocks gathered in the destination's order: square tiles when @p tiled, as the
 *  source runs fastest along axis 0 and the destination along axis 1, else whole short rows. */
static nk_status_t cast_strided_plane_(nk_byte_t const *from, nk_dtype_t from_dtype, Py_ssize_t const *from_strides,
                                       nk_byte_t *to, nk_dtype_t to_dtype, Py_ssize_t const *to_strides,
                                       Py_ssize_t const *shape, int tiled) {
    enum { side = 32, widest_value_bytes = 8 };
    size_t const from_bytes = nk_dtype_bits(from_dtype) / NUMKONG_BITS_PER_BYTE;
    size_t const to_bytes = nk_dtype_bits(to_dtype) / NUMKONG_BITS_PER_BYTE;
    if (!from_bytes || from_bytes > widest_value_bytes || !to_bytes || to_bytes > widest_value_bytes ||
        nk_dimensions_per_value(from_dtype) != 1 || nk_dimensions_per_value(to_dtype) != 1)
        return nk_unexpected_dimensions_k;

    // The kernel takes a whole block at once: dispatching once per row costs more than a short row
    Py_ssize_t const block_columns = tiled ? side : shape[1];
    Py_ssize_t const block_rows = tiled ? side : side * side / shape[1];
    int const packed = to_strides[1] == (Py_ssize_t)to_bytes && to_strides[0] == shape[1] * (Py_ssize_t)to_bytes;
    nk_align_(64) nk_byte_t tile[side * side * widest_value_bytes];
    nk_align_(64) nk_byte_t converted[side * side * widest_value_bytes];
    for (Py_ssize_t row = 0; row < shape[0]; row += block_rows) {
        size_t const rows = (size_t)(shape[0] - row < block_rows ? shape[0] - row : block_rows);
        for (Py_ssize_t column = 0; column < shape[1]; column += block_columns) {
            size_t const columns = (size_t)(shape[1] - column < block_columns ? shape[1] - column : block_columns);
            nk_byte_t const *corner = from + row * from_strides[0] + column * from_strides[1];
            gather_tile_(tile, corner, from_strides, rows, columns, from_bytes);
            nk_byte_t *destination = to + row * to_strides[0] + column * to_strides[1];
            nk_status_t const status = nk_cast_best(tile, from_dtype, packed && !tiled ? destination : converted,
                                                    to_dtype, rows * columns, nk_cap_cpus_k, NULL);
            if (status != nk_success_k) return status;
            if (packed && !tiled) continue;
            for (size_t i = 0; i < rows; ++i) {
                nk_byte_t *row_start = destination + (Py_ssize_t)i * to_strides[0];
                nk_byte_t const *values = converted + i * columns * to_bytes;
                if (to_strides[1] == (Py_ssize_t)to_bytes) memcpy(row_start, values, columns * to_bytes);
                else copy_strided_values_(row_start, to_strides[1], values, (Py_ssize_t)to_bytes, columns, to_bytes);
            }
        }
    }
    return nk_success_k;
}

/**
 *  @brief Recursive stride walker shared by linearize_cast_into and cast_into_strided.
 *
 *  Both sides carry explicit strides, matching each_scale_recursive. Walks the outer dimensions
 *  that either side leaves unpacked; once only jointly contiguous tail dimensions remain, converts
 *  the whole slice with one memcpy or nk_cast_best, which the default mask keeps from failing.
 */
static void cast_strided_recursive(                                                 //
    nk_byte_t const *src_data, nk_dtype_t src_dtype, Py_ssize_t const *src_strides, //
    nk_byte_t *dest_data, nk_dtype_t dest_dtype, Py_ssize_t const *dest_strides,    //
    size_t element_size, Py_ssize_t const *shape,                                   //
    size_t remaining_dims, size_t contiguous_tail_dims) {

    // Base case: both sides pack the remaining dimensions — one operation
    if (remaining_dims <= contiguous_tail_dims) {
        size_t slice_elements = 1;
        for (size_t dimension = 0; dimension < remaining_dims; ++dimension) slice_elements *= (size_t)shape[dimension];
        if (src_dtype == dest_dtype)
            memcpy(dest_data, src_data, dimensions_to_values(src_dtype, slice_elements) * element_size);
        else nk_cast_best(src_data, src_dtype, dest_data, dest_dtype, (nk_size_t)slice_elements, nk_cap_cpus_k, NULL);
        return;
    }

    if (remaining_dims == 1 && src_dtype != dest_dtype &&
        cast_strided_run_(src_data, src_dtype, src_strides[0], dest_data, dest_dtype, dest_strides[0],
                          (size_t)shape[0]) == nk_success_k)
        return;

    if (remaining_dims == 2 && src_dtype != dest_dtype) {
        // Rows of up to `short_row` values share a kernel call
        Py_ssize_t const short_row = 256;
        int const tiled = cast_tiles_(shape[0], shape[1], src_strides[0], src_strides[1], src_dtype, dest_dtype);
        if ((tiled || (shape[1] > 0 && shape[1] <= short_row)) &&
            cast_strided_plane_(src_data, src_dtype, src_strides, dest_data, dest_dtype, dest_strides, shape, tiled) ==
                nk_success_k)
            return;
    }

    // Recursive case: iterate the outermost dimension that is not jointly packed
    size_t const dim_extent = (size_t)shape[0];
    for (size_t position = 0; position < dim_extent; ++position) {
        Py_ssize_t const signed_position = (Py_ssize_t)position;
        cast_strided_recursive(                                                      //
            src_data + signed_position * src_strides[0], src_dtype, src_strides + 1, //
            dest_data + signed_position * dest_strides[0], dest_dtype,               //
            dest_strides + 1, element_size, shape + 1,                               //
            remaining_dims - 1, contiguous_tail_dims);
    }
}

/** Count trailing dimensions that both stride arrays pack at their own element width. */
static size_t jointly_contiguous_tail_dimensions(size_t rank, Py_ssize_t const *shape, nk_dtype_t src_dtype,
                                                 Py_ssize_t const *src_strides, nk_dtype_t dest_dtype,
                                                 Py_ssize_t const *dest_strides) {
    size_t contiguous_tail_dims = 0;
    Py_ssize_t expected_src_stride = (Py_ssize_t)nk_dtype_bytes_per_value(src_dtype);
    Py_ssize_t expected_dest_stride = (Py_ssize_t)nk_dtype_bytes_per_value(dest_dtype);
    for (size_t dimension = rank; dimension-- > 0;) {
        if (src_strides[dimension] != expected_src_stride) break;
        if (dest_strides[dimension] != expected_dest_stride) break;
        expected_src_stride *= storage_extent(src_dtype, rank, shape, dimension);
        expected_dest_stride *= storage_extent(dest_dtype, rank, shape, dimension);
        contiguous_tail_dims++;
    }
    return contiguous_tail_dims;
}

/** Runs @ref cast_strided_recursive, first moving the destination's fastest axis last and the
 *  source's before it when @ref cast_tiles_ holds for them; values map one to one in any order. */
static void cast_strided_(nk_byte_t const *src_data, nk_dtype_t src_dtype, Py_ssize_t const *src_strides,
                          nk_byte_t *dest_data, nk_dtype_t dest_dtype, Py_ssize_t const *dest_strides, size_t rank,
                          Py_ssize_t const *shape) {
    size_t fast_dest = rank, fast_src = rank;
    for (size_t d = 0; d < rank; ++d)
        if (shape[d] > 1 && (fast_dest == rank || Py_ABS(dest_strides[d]) <= Py_ABS(dest_strides[fast_dest])))
            fast_dest = d;
    for (size_t d = 0; d < rank && fast_dest != rank && src_dtype != dest_dtype; ++d)
        if (d != fast_dest &&
            cast_tiles_(shape[d], shape[fast_dest], src_strides[d], src_strides[fast_dest], src_dtype, dest_dtype) &&
            (fast_src == rank || Py_ABS(src_strides[d]) <= Py_ABS(src_strides[fast_src])))
            fast_src = d;

    Py_ssize_t ordered_shape[NUMKONG_TENSOR_MAX_RANK];
    Py_ssize_t ordered_src[NUMKONG_TENSOR_MAX_RANK], ordered_dest[NUMKONG_TENSOR_MAX_RANK];
    if (fast_src != rank) {
        size_t next = 0;
        for (size_t d = 0; d < rank; ++d) {
            if (d == fast_src || d == fast_dest) continue;
            ordered_shape[next] = shape[d], ordered_src[next] = src_strides[d];
            ordered_dest[next++] = dest_strides[d];
        }
        ordered_shape[next] = shape[fast_src], ordered_src[next] = src_strides[fast_src];
        ordered_dest[next++] = dest_strides[fast_src];
        ordered_shape[next] = shape[fast_dest], ordered_src[next] = src_strides[fast_dest];
        ordered_dest[next] = dest_strides[fast_dest];
        shape = ordered_shape, src_strides = ordered_src, dest_strides = ordered_dest;
    }

    size_t const contiguous_tail_dims = jointly_contiguous_tail_dimensions(rank, shape, src_dtype, src_strides,
                                                                           dest_dtype, dest_strides);
    cast_strided_recursive(src_data, src_dtype, src_strides, dest_data, dest_dtype, dest_strides,
                           nk_dtype_bytes_per_value(dest_dtype), shape, rank, contiguous_tail_dims);
}

void linearize_cast_into(nk_byte_t const *src_data, nk_dtype_t src_dtype, nk_byte_t *dest_data, nk_dtype_t dest_dtype,
                         size_t rank, Py_ssize_t const *shape, Py_ssize_t const *strides, size_t total_elements) {
    nk_unused_(total_elements);
    Py_ssize_t dense_dest_strides[NUMKONG_TENSOR_MAX_RANK];
    compute_contiguous_strides(rank, shape, dest_dtype, dense_dest_strides);
    cast_strided_(src_data, src_dtype, strides, dest_data, dest_dtype, dense_dest_strides, rank, shape);
}

void cast_into_strided(nk_byte_t const *src_data, nk_dtype_t src_dtype, nk_byte_t *dest_data, nk_dtype_t dest_dtype,
                       size_t rank, Py_ssize_t const *shape, Py_ssize_t const *dest_strides) {
    Py_ssize_t dense_src_strides[NUMKONG_TENSOR_MAX_RANK];
    compute_contiguous_strides(rank, shape, src_dtype, dense_src_strides);
    cast_strided_(src_data, src_dtype, dense_src_strides, dest_data, dest_dtype, dest_strides, rank, shape);
}

nk_byte_t *ensure_contiguous_buffer(nk_byte_t const *src_data, nk_dtype_t src_dtype, nk_dtype_t target_dtype,
                                    size_t rank, Py_ssize_t const *shape, Py_ssize_t const *strides,
                                    size_t total_elements) {
    // Zero-copy: contiguous + same dtype
    if (src_dtype == target_dtype && strides_are_c_contiguous(src_dtype, rank, shape, strides)) {
        return (nk_byte_t *)src_data;
    }

    // Single allocation, delegate
    size_t const output_bytes = dimensions_to_values(target_dtype, total_elements) *
                                nk_dtype_bytes_per_value(target_dtype);
    nk_byte_t *output = PyMem_Malloc(output_bytes + NUMKONG_TENSOR_PADDING_);
    if (!output) {
        PyErr_NoMemory();
        return NULL;
    }
    linearize_cast_into(src_data, src_dtype, output, target_dtype, rank, shape, strides, total_elements);
    return output;
}

/** Shared helper for tensor-scalar elementwise operations via scale kernel. Computes: result =
 *  alpha * a + beta. */
static PyObject *tensor_elementwise_scalar(Tensor *a, double alpha_value, double beta_value) {
    if (!tensor_on_host(a)) return NULL;
    nk_each_scale_punned_t kernel = NULL;
    nk_capability_t cap = nk_cap_serial_k;
    if (!check_status(nk_find_kernel_punned(nk_kernel_each_scale_k, a->dtype, nk_cap_cpus_k,
                                            (nk_kernel_punned_t *)&kernel, &cap)))
        return NULL;

    Tensor *r = Tensor_new(a->dtype, a->rank, a->shape);
    if (!r) return NULL;

    size_t item_size = nk_dtype_bytes_per_value(a->dtype);
    Py_ssize_t r_strides[NUMKONG_TENSOR_MAX_RANK];
    compute_contiguous_strides(a->rank, a->shape, a->dtype, r_strides);

    Py_buffer a_buf = {.ndim = (int)a->rank,
                       .itemsize = (Py_ssize_t)item_size,
                       .shape = a->shape,
                       .strides = a->strides};
    Py_buffer const *bufs[] = {&a_buf};
    size_t contiguous_tail = shared_contiguous_tail_dimensions(bufs, 1, a->rank);

    nk_scalar_buffer_t alpha_buf, beta_buf;
    nk_dtype_t scalar_dtype = nk_each_scale_input_dtype(a->dtype);
    alpha_buf.f64 = alpha_value, beta_buf.f64 = beta_value;
    nk_unused_(nk_scalar_buffer_cast(&alpha_buf, nk_f64_k, &alpha_buf, scalar_dtype));
    nk_unused_(nk_scalar_buffer_cast(&beta_buf, nk_f64_k, &beta_buf, scalar_dtype));
    PyThreadState *gil = PyEval_SaveThread();
    nk_status_t const status = each_scale_recursive(kernel, NULL, a->data, r->data, &alpha_buf, &beta_buf, a->shape,
                                                    a->strides, r_strides, a->rank, contiguous_tail);
    PyEval_RestoreThread(gil);
    if (!check_status(status)) {
        Py_DECREF(r);
        return NULL;
    }
    return (PyObject *)r;
}

static PyObject *Tensor_negative(PyObject *self) { return tensor_elementwise_scalar((Tensor *)self, -1.0, -0.0); }

static PyObject *Tensor_add(PyObject *self, PyObject *other) {
    if (!PyObject_TypeCheck(self, TensorType)) { Py_RETURN_NOTIMPLEMENTED; }
    Tensor *a = (Tensor *)self;

    // Tensor([1,2,3]) + Tensor([4,5,6]) → element-wise sum via sum kernel
    if (PyObject_TypeCheck(other, TensorType)) {
        Tensor *b = (Tensor *)other;
        if (!tensor_on_host(a) || !tensor_on_host(b)) return NULL;
        if (a->rank != b->rank || a->dtype != b->dtype) {
            PyErr_SetString(PyExc_ValueError, "shape/dtype mismatch");
            return NULL;
        }
        for (size_t i = 0; i < a->rank; i++)
            if (a->shape[i] != b->shape[i]) {
                PyErr_SetString(PyExc_ValueError, "shape mismatch");
                return NULL;
            }

        nk_each_add_punned_t kernel = NULL;
        nk_capability_t cap = nk_cap_serial_k;
        if (!check_status(nk_find_kernel_punned(nk_kernel_each_add_k, a->dtype, nk_cap_cpus_k,
                                                (nk_kernel_punned_t *)&kernel, &cap)))
            return NULL;

        Tensor *r = Tensor_new(a->dtype, a->rank, a->shape);
        if (!r) return NULL;

        size_t item_size = nk_dtype_bytes_per_value(a->dtype);
        Py_ssize_t r_strides[NUMKONG_TENSOR_MAX_RANK];
        compute_contiguous_strides(a->rank, a->shape, a->dtype, r_strides);

        Py_buffer a_buf = {.ndim = (int)a->rank,
                           .itemsize = (Py_ssize_t)item_size,
                           .shape = a->shape,
                           .strides = a->strides};
        Py_buffer b_buf = {.ndim = (int)b->rank,
                           .itemsize = (Py_ssize_t)item_size,
                           .shape = b->shape,
                           .strides = b->strides};
        Py_buffer const *bufs[] = {&a_buf, &b_buf};
        size_t contiguous_tail = shared_contiguous_tail_dimensions(bufs, 2, a->rank);

        PyThreadState *gil = PyEval_SaveThread();
        nk_status_t const status = each_add_recursive(kernel, NULL, a->data, b->data, r->data, a->shape, a->strides,
                                                      b->strides, r_strides, a->rank, contiguous_tail);
        PyEval_RestoreThread(gil);
        if (!check_status(status)) {
            Py_DECREF(r);
            return NULL;
        }
        return (PyObject *)r;
    }

    // Tensor([1,2,3]) + 5.0 → broadcast scalar addition via scale kernel (α=1, β=scalar)
    if (PyFloat_Check(other) || PyLong_Check(other)) {
        double sc = PyFloat_Check(other) ? PyFloat_AsDouble(other) : (double)PyLong_AsLong(other);
        return tensor_elementwise_scalar(a, 1.0, sc);
    }

    Py_RETURN_NOTIMPLEMENTED;
}

static PyObject *Tensor_subtract(PyObject *self, PyObject *other) {
    if (!PyObject_TypeCheck(self, TensorType)) { Py_RETURN_NOTIMPLEMENTED; }
    Tensor *a = (Tensor *)self;

    // Tensor([4,5,6]) - Tensor([1,2,3]) → element-wise difference via blend kernel (α=1, β=−1)
    if (PyObject_TypeCheck(other, TensorType)) {
        Tensor *b = (Tensor *)other;
        if (!tensor_on_host(a) || !tensor_on_host(b)) return NULL;
        if (a->rank != b->rank || a->dtype != b->dtype) {
            PyErr_SetString(PyExc_ValueError, "shape/dtype mismatch");
            return NULL;
        }
        for (size_t i = 0; i < a->rank; i++)
            if (a->shape[i] != b->shape[i]) {
                PyErr_SetString(PyExc_ValueError, "shape mismatch");
                return NULL;
            }

        // Single-pass subtract via blend: result = 1 · a + (−1) · b
        nk_each_blend_punned_t kernel = NULL;
        nk_capability_t cap = nk_cap_serial_k;
        if (!check_status(nk_find_kernel_punned(nk_kernel_each_blend_k, a->dtype, nk_cap_cpus_k,
                                                (nk_kernel_punned_t *)&kernel, &cap)))
            return NULL;

        Tensor *r = Tensor_new(a->dtype, a->rank, a->shape);
        if (!r) return NULL;

        size_t item_size = nk_dtype_bytes_per_value(a->dtype);
        Py_ssize_t r_strides[NUMKONG_TENSOR_MAX_RANK];
        compute_contiguous_strides(a->rank, a->shape, a->dtype, r_strides);

        Py_buffer a_buf = {.ndim = (int)a->rank,
                           .itemsize = (Py_ssize_t)item_size,
                           .shape = a->shape,
                           .strides = a->strides};
        Py_buffer b_buf = {.ndim = (int)b->rank,
                           .itemsize = (Py_ssize_t)item_size,
                           .shape = b->shape,
                           .strides = b->strides};
        Py_buffer const *bufs[] = {&a_buf, &b_buf};
        size_t contiguous_tail = shared_contiguous_tail_dimensions(bufs, 2, a->rank);

        nk_scalar_buffer_t alpha_buf, beta_buf;
        alpha_buf.f64 = 1.0, beta_buf.f64 = -1.0;
        nk_dtype_t scalar_dtype = nk_each_scale_input_dtype(a->dtype);
        nk_unused_(nk_scalar_buffer_cast(&alpha_buf, nk_f64_k, &alpha_buf, scalar_dtype));
        nk_unused_(nk_scalar_buffer_cast(&beta_buf, nk_f64_k, &beta_buf, scalar_dtype));
        PyThreadState *gil = PyEval_SaveThread();
        nk_status_t const status = each_blend_recursive(kernel, NULL, a->data, b->data, r->data, &alpha_buf, &beta_buf,
                                                        a->shape, a->strides, b->strides, r_strides, a->rank,
                                                        contiguous_tail);
        PyEval_RestoreThread(gil);
        if (!check_status(status)) {
            Py_DECREF(r);
            return NULL;
        }
        return (PyObject *)r;
    }

    // Tensor([4,5,6]) - 1.0 → broadcast scalar subtraction via scale kernel (α=1, β=−scalar)
    if (PyFloat_Check(other) || PyLong_Check(other)) {
        double sc = PyFloat_Check(other) ? PyFloat_AsDouble(other) : (double)PyLong_AsLong(other);
        return tensor_elementwise_scalar(a, 1.0, -sc);
    }

    Py_RETURN_NOTIMPLEMENTED;
}

static PyObject *Tensor_multiply(PyObject *self, PyObject *other) {
    if (!PyObject_TypeCheck(self, TensorType)) { Py_RETURN_NOTIMPLEMENTED; }
    Tensor *a = (Tensor *)self;

    // Tensor([1,2,3]) × Tensor([4,5,6]) → element-wise product via fma kernel (α=1, β=0)
    if (PyObject_TypeCheck(other, TensorType)) {
        Tensor *b = (Tensor *)other;
        if (!tensor_on_host(a) || !tensor_on_host(b)) return NULL;
        if (a->rank != b->rank || a->dtype != b->dtype) {
            PyErr_SetString(PyExc_ValueError, "shape/dtype mismatch");
            return NULL;
        }
        for (size_t i = 0; i < a->rank; i++)
            if (a->shape[i] != b->shape[i]) {
                PyErr_SetString(PyExc_ValueError, "shape mismatch");
                return NULL;
            }

        nk_each_fma_punned_t kernel = NULL;
        nk_capability_t cap = nk_cap_serial_k;
        if (!check_status(nk_find_kernel_punned(nk_kernel_each_fma_k, a->dtype, nk_cap_cpus_k,
                                                (nk_kernel_punned_t *)&kernel, &cap)))
            return NULL;

        Tensor *r = Tensor_new(a->dtype, a->rank, a->shape);
        if (!r) return NULL;

        size_t item_size = nk_dtype_bytes_per_value(a->dtype);
        size_t total_items = 1;
        for (size_t i = 0; i < a->rank; i++) total_items *= (size_t)a->shape[i];
        memset(r->data, 0, total_items * item_size); // prevent 0*NaN=NaN from uninitialized memory

        Py_ssize_t r_strides[NUMKONG_TENSOR_MAX_RANK];
        compute_contiguous_strides(a->rank, a->shape, a->dtype, r_strides);

        Py_buffer a_buf = {.ndim = (int)a->rank,
                           .itemsize = (Py_ssize_t)item_size,
                           .shape = a->shape,
                           .strides = a->strides};
        Py_buffer b_buf = {.ndim = (int)b->rank,
                           .itemsize = (Py_ssize_t)item_size,
                           .shape = b->shape,
                           .strides = b->strides};
        Py_buffer const *bufs[] = {&a_buf, &b_buf};
        size_t contiguous_tail = shared_contiguous_tail_dimensions(bufs, 2, a->rank);

        // fma(a, b, dummy, n, α=1, β=0) → 1 · a · b + 0 · dummy
        nk_scalar_buffer_t alpha_buf, beta_buf;
        alpha_buf.f64 = 1.0, beta_buf.f64 = -0.0;
        nk_dtype_t scalar_dtype = nk_each_scale_input_dtype(a->dtype);
        nk_unused_(nk_scalar_buffer_cast(&alpha_buf, nk_f64_k, &alpha_buf, scalar_dtype));
        nk_unused_(nk_scalar_buffer_cast(&beta_buf, nk_f64_k, &beta_buf, scalar_dtype));
        PyThreadState *gil = PyEval_SaveThread();
        nk_status_t const status = each_fma_recursive(kernel, NULL, a->data, b->data, r->data, r->data, &alpha_buf,
                                                      &beta_buf, a->shape, a->strides, b->strides, r_strides, r_strides,
                                                      a->rank, contiguous_tail);
        PyEval_RestoreThread(gil);
        if (!check_status(status)) {
            Py_DECREF(r);
            return NULL;
        }
        return (PyObject *)r;
    }

    // Tensor([1,2,3]) × 5.0 → broadcast scalar multiply via scale kernel (α=scalar, β=0)
    if (PyFloat_Check(other) || PyLong_Check(other)) {
        double sc = PyFloat_Check(other) ? PyFloat_AsDouble(other) : (double)PyLong_AsLong(other);
        return tensor_elementwise_scalar(a, sc, -0.0);
    }

    Py_RETURN_NOTIMPLEMENTED;
}

static PyObject *Tensor_get_shape(PyObject *self, void *closure) {
    nk_unused_(closure);
    Tensor *tensor = (Tensor *)self;
    PyObject *shape_tuple = PyTuple_New(tensor->rank);
    if (!shape_tuple) return NULL;
    for (size_t i = 0; i < tensor->rank; i++) { PyTuple_SetItem(shape_tuple, i, PyLong_FromSsize_t(tensor->shape[i])); }
    return shape_tuple;
}

static PyObject *Tensor_get_dtype(PyObject *self, void *closure) {
    nk_unused_(closure);
    Tensor *tensor = (Tensor *)self;
    return PyUnicode_FromString(nk_dtype_python_name(tensor->dtype));
}

static PyObject *Tensor_get_ndim(PyObject *self, void *closure) {
    nk_unused_(closure);
    Tensor *tensor = (Tensor *)self;
    return PyLong_FromSize_t(tensor->rank);
}

static PyObject *Tensor_get_size(PyObject *self, void *closure) {
    nk_unused_(closure);
    Tensor *tensor = (Tensor *)self;
    Py_ssize_t total = 1;
    for (size_t i = 0; i < tensor->rank; i++) total *= tensor->shape[i];
    return PyLong_FromSsize_t(total);
}

static PyObject *Tensor_get_nbytes(PyObject *self, void *closure) {
    nk_unused_(closure);
    Tensor *tensor = (Tensor *)self;
    size_t total = 1;
    for (size_t i = 0; i < tensor->rank; i++) total *= (size_t)tensor->shape[i];
    return PyLong_FromSize_t(dimensions_to_values(tensor->dtype, total) * nk_dtype_bytes_per_value(tensor->dtype));
}

static PyObject *Tensor_get_strides(PyObject *self, void *closure) {
    nk_unused_(closure);
    Tensor *tensor = (Tensor *)self;
    PyObject *strides_tuple = PyTuple_New(tensor->rank);
    if (!strides_tuple) return NULL;
    for (size_t i = 0; i < tensor->rank; i++) {
        PyTuple_SetItem(strides_tuple, i, PyLong_FromSsize_t(tensor->strides[i]));
    }
    return strides_tuple;
}

static PyObject *Tensor_get_itemsize(PyObject *self, void *closure) {
    nk_unused_(closure);
    Tensor *tensor = (Tensor *)self;
    return PyLong_FromSize_t(nk_dtype_bytes_per_value(tensor->dtype));
}

static PyObject *Tensor_get_T(PyObject *self, void *closure) {
    nk_unused_(closure);
    Tensor *tensor = (Tensor *)self;

    if (tensor->rank < 2) {
        // 0D or 1D: transpose is a view of itself
        Py_INCREF(self);
        return self;
    }
    if (nk_dimensions_per_value(tensor->dtype) > 1) {
        PyErr_Format(PyExc_ValueError, "cannot transpose packed dtype '%s' away from its last axis",
                     nk_dtype_python_name(tensor->dtype));
        return NULL;
    }

    // Reverse shape and strides
    Py_ssize_t new_shape[NUMKONG_TENSOR_MAX_RANK];
    Py_ssize_t new_strides[NUMKONG_TENSOR_MAX_RANK];
    for (size_t i = 0; i < tensor->rank; i++) {
        new_shape[i] = tensor->shape[tensor->rank - 1 - i];
        new_strides[i] = tensor->strides[tensor->rank - 1 - i];
    }

    return (PyObject *)Tensor_view(tensor, 0, tensor->dtype, tensor->rank, new_shape, new_strides);
}

static PyObject *Tensor_get_array_interface(PyObject *self, void *closure) {
    nk_unused_(closure);
    Tensor *tensor = (Tensor *)self;
    if (!tensor_on_host(tensor)) return NULL;

    PyObject *dict = PyDict_New();
    if (!dict) return NULL;

    // The interface describes whole bytes, so a packed dtype reports its storage extents.
    PyObject *shape = PyTuple_New(tensor->rank);
    if (!shape) {
        Py_DECREF(dict);
        return NULL;
    }
    for (size_t i = 0; i < tensor->rank; i++)
        PyTuple_SetItem(shape, i, PyLong_FromSsize_t(storage_extent(tensor->dtype, tensor->rank, tensor->shape, i)));
    PyDict_SetItemString(dict, "shape", shape);
    Py_DECREF(shape);

    char const *typestr = nk_dtype_to_numpy_typestr(tensor->dtype);
    PyObject *typestr_obj = PyUnicode_FromString(typestr);
    if (!typestr_obj) {
        Py_DECREF(dict);
        return NULL;
    }
    PyDict_SetItemString(dict, "typestr", typestr_obj);
    Py_DECREF(typestr_obj);

    PyObject *data_ptr = PyLong_FromVoidPtr(tensor->data);
    if (!data_ptr) {
        Py_DECREF(dict);
        return NULL;
    }
    PyObject *data_tuple = PyTuple_Pack(2, data_ptr, Py_False);
    Py_DECREF(data_ptr);
    if (!data_tuple) {
        Py_DECREF(dict);
        return NULL;
    }
    PyDict_SetItemString(dict, "data", data_tuple);
    Py_DECREF(data_tuple);

    PyObject *strides = Tensor_get_strides(self, NULL);
    if (!strides) {
        Py_DECREF(dict);
        return NULL;
    }
    PyDict_SetItemString(dict, "strides", strides);
    Py_DECREF(strides);

    PyObject *version = PyLong_FromLong(3);
    if (!version) {
        Py_DECREF(dict);
        return NULL;
    }
    PyDict_SetItemString(dict, "version", version);
    Py_DECREF(version);

    return dict;
}

static PyObject *Tensor_get_is_contiguous(PyObject *self, void *closure) {
    nk_unused_(closure);
    Tensor *tensor = (Tensor *)self;
    return PyBool_FromLong(tensor_is_c_contig(tensor));
}

static PyObject *Tensor_get_data_ptr(PyObject *self, void *closure) {
    nk_unused_(closure);
    return PyLong_FromVoidPtr(((Tensor *)self)->data);
}

static PyObject *Tensor_get_capacity(PyObject *self, void *closure) {
    nk_unused_(closure);
    return PyLong_FromSize_t(((Tensor *)self)->capacity);
}

/** Product of a shape's extents, the element count. */
static size_t shape_element_count_(size_t rank, Py_ssize_t const *shape) {
    size_t numel = 1;
    for (size_t i = 0; i < rank; i++) numel *= (size_t)shape[i];
    return numel;
}

/** Overwrite a tensor's rank/shape/contiguous-strides in place. Caller guarantees capacity. */
static void tensor_set_contiguous_shape_(Tensor *tensor, size_t rank, Py_ssize_t const *shape) {
    tensor->rank = rank;
    for (size_t i = 0; i < NUMKONG_TENSOR_MAX_RANK; i++) {
        tensor->shape[i] = (i < rank) ? shape[i] : 0;
        tensor->strides[i] = 0;
    }
    compute_contiguous_strides(rank, shape, tensor->dtype, tensor->strides);
}

/** Parse integers, or one tuple of them, into an extents array. */
static int shape_from_arguments_(PyObject *const *args, Py_ssize_t nargs, Py_ssize_t *out_shape, size_t *out_rank) {
    int const from_tuple = (nargs == 1 && PyTuple_Check(args[0]));
    size_t const rank = from_tuple ? (size_t)PyTuple_Size(args[0]) : (size_t)nargs;
    if (rank > NUMKONG_TENSOR_MAX_RANK) {
        PyErr_Format(PyExc_ValueError, "too many dimensions (%zu > %d)", rank, NUMKONG_TENSOR_MAX_RANK);
        return 0;
    }
    for (size_t i = 0; i < rank; i++) {
        PyObject *item = from_tuple ? PyTuple_GetItem(args[0], (Py_ssize_t)i) : args[i];
        if (!PyLong_Check(item)) {
            PyErr_SetString(PyExc_TypeError, "shape dimensions must be integers");
            return 0;
        }
        Py_ssize_t const value = PyLong_AsSsize_t(item);
        if (value < 0) {
            PyErr_SetString(PyExc_ValueError, "negative dimensions not supported");
            return 0;
        }
        out_shape[i] = value;
    }
    *out_rank = rank;
    return 1;
}

char const doc_method_resize[] =                                                                      //
    "resize($self, /, *shape)\n--\n\n"                                                                //
    "Reshape in place within the allocated capacity, without moving the data buffer.\n\n"             //
    "Unlike reshape(), this mutates the tensor in place and keeps data_ptr stable. It fails if the\n" //
    "new element count exceeds `capacity` (call reserve() to grow first), if the tensor is a view\n"  //
    "or in memory capabilities= placed, or while a view, memoryview, NumPy array or DLPack capsule\n" //
    "of it is alive.\n\n"                                                                             //
    "Args:\n"                                                                                         //
    "  *shape: New dimensions, ints or a single shape tuple.\n\n"                                     //
    "Returns:\n"                                                                                      //
    "  Tensor: self.";

static PyObject *Tensor_resize(PyObject *self, PyObject *const *args, Py_ssize_t nargs) {
    Tensor *tensor = (Tensor *)self;
    if (tensor->parent != NULL) {
        PyErr_SetString(PyExc_ValueError, "cannot resize a view; only owning tensors are resizable");
        return NULL;
    }
    if (tensor->memory) {
        PyErr_SetString(PyExc_BufferError, "cannot resize memory that capabilities= placed");
        return NULL;
    }
    Py_ssize_t new_shape[NUMKONG_TENSOR_MAX_RANK];
    size_t new_rank = 0;
    if (!shape_from_arguments_(args, nargs, new_shape, &new_rank)) return NULL;

    if (!validate_packed_dimensions(tensor->dtype, new_rank, new_shape)) return NULL;
    size_t new_total, new_bytes;
    if (!shape_element_and_byte_counts_checked_(tensor->dtype, new_rank, new_shape, &new_total, &new_bytes))
        return NULL;
    size_t capacity;
    Py_ssize_t exports;
    Py_BEGIN_CRITICAL_SECTION(self);
    capacity = tensor->capacity, exports = tensor->exports;
    if (!exports && new_total <= capacity) tensor_set_contiguous_shape_(tensor, new_rank, new_shape);
    Py_END_CRITICAL_SECTION();
    if (exports) {
        PyErr_SetString(PyExc_BufferError, "cannot resize a tensor while its views, buffers or capsules are alive");
        return NULL;
    }
    if (new_total > capacity) {
        PyErr_Format(PyExc_ValueError, "resize to %zu elements exceeds capacity %zu; use reserve() to grow first",
                     new_total, capacity);
        return NULL;
    }
    return Py_NewRef(self);
}

char const doc_method_reserve[] =                                                                          //
    "reserve($self, capacity, /)\n--\n\n"                                                                  //
    "Grow the allocated capacity to at least `capacity` elements, reallocating if needed.\n\n"             //
    "Preserves the current contents; a no-op when `capacity` is already large enough. May move the data\n" //
    "buffer, so it fails while a view, memoryview, NumPy array or DLPack capsule of it is alive. Fails\n"  //
    "on a view and in memory capabilities= placed, too.\n\n"                                               //
    "Args:\n"                                                                                              //
    "  capacity: Minimum element capacity to guarantee.\n\n"                                               //
    "Returns:\n"                                                                                           //
    "  None.";

static PyObject *Tensor_reserve(PyObject *self, PyObject *const *args, Py_ssize_t nargs) {
    Tensor *tensor = (Tensor *)self;
    if (tensor->parent != NULL) {
        PyErr_SetString(PyExc_ValueError, "cannot reserve on a view; only owning tensors own storage");
        return NULL;
    }
    if (tensor->memory) {
        PyErr_SetString(PyExc_BufferError, "cannot reserve memory that capabilities= placed");
        return NULL;
    }
    if (nargs != 1 || !PyLong_Check(args[0])) {
        PyErr_SetString(PyExc_TypeError, "reserve() takes a single integer capacity");
        return NULL;
    }
    Py_ssize_t const requested = PyLong_AsSsize_t(args[0]);
    if (requested < 0) {
        PyErr_SetString(PyExc_ValueError, "capacity must be non-negative");
        return NULL;
    }
    Py_ssize_t const requested_shape[1] = {requested};
    if ((size_t)requested > tensor->capacity && !validate_packed_dimensions(tensor->dtype, 1, requested_shape))
        return NULL;
    size_t requested_items, requested_bytes;
    if (!shape_element_and_byte_counts_checked_(tensor->dtype, 1, requested_shape, &requested_items, &requested_bytes))
        return NULL;
    nk_byte_t *data;
    Py_ssize_t exports;
    Py_BEGIN_CRITICAL_SECTION(self);
    data = tensor->data, exports = tensor->exports;
    if (!exports && (size_t)requested > tensor->capacity) {
        data = PyMem_Realloc(data, requested_bytes + NUMKONG_TENSOR_PADDING_);
        if (data) tensor->data = data, tensor->capacity = (size_t)requested;
    }
    Py_END_CRITICAL_SECTION();
    if (exports) {
        PyErr_SetString(PyExc_BufferError, "cannot reserve while views, buffers or capsules are alive");
        return NULL;
    }
    if (!data && requested) return PyErr_NoMemory();
    Py_RETURN_NONE;
}

char const doc_method_clear[] =                                                                   //
    "clear($self, /)\n--\n\n"                                                                     //
    "Reset to an empty shape, size 0, while keeping the allocated capacity.\n\n"                  //
    "The buffer can be refilled via resize() without reallocating. Fails on a view, in memory\n"  //
    "capabilities= placed, or while a view, memoryview, NumPy array or DLPack capsule of it is\n" //
    "alive.\n\n"                                                                                  //
    "Returns:\n"                                                                                  //
    "  None.";

static PyObject *Tensor_clear(PyObject *self, PyObject *ignored) {
    nk_unused_(ignored);
    Tensor *tensor = (Tensor *)self;
    if (tensor->parent != NULL) {
        PyErr_SetString(PyExc_ValueError, "cannot clear a view");
        return NULL;
    }
    if (tensor->memory) {
        PyErr_SetString(PyExc_BufferError, "cannot clear memory that capabilities= placed");
        return NULL;
    }
    Py_ssize_t const empty_shape[1] = {0};
    Py_ssize_t exports;
    Py_BEGIN_CRITICAL_SECTION(self);
    exports = tensor->exports;
    if (!exports) tensor_set_contiguous_shape_(tensor, 1, empty_shape);
    Py_END_CRITICAL_SECTION();
    if (exports) {
        PyErr_SetString(PyExc_BufferError, "cannot clear a tensor while its views, buffers or capsules are alive");
        return NULL;
    }
    Py_RETURN_NONE;
}

static Tensor *Tensor_view_object(PyObject *owner, nk_byte_t *data_ptr, nk_dtype_t dtype, size_t rank,
                                  Py_ssize_t const *shape, Py_ssize_t const *strides) {
    if (rank > NUMKONG_TENSOR_MAX_RANK) {
        PyErr_Format(PyExc_ValueError, "View rank %zu exceeds maximum %d", rank, NUMKONG_TENSOR_MAX_RANK);
        return NULL;
    }

    Tensor *view = tensor_view_header_new();
    if (!view) {
        PyErr_NoMemory();
        return NULL;
    }

    view->dtype = dtype;
    view->rank = rank;
    view->exports = 0;
    view->device = (DLDevice) {kDLCPU, 0};
    view->capabilities = 0;

    size_t numel = 1;
    for (size_t i = 0; i < NUMKONG_TENSOR_MAX_RANK; i++) {
        view->shape[i] = (i < rank) ? shape[i] : 0;
        view->strides[i] = (i < rank) ? strides[i] : 0;
        if (i < rank) numel *= (size_t)shape[i];
    }
    view->capacity = numel; // a view owns no storage; capacity == numel (informational)

    view->parent = tensor_export_(owner);
    view->data = data_ptr;

    return view;
}

static PyGetSetDef Tensor_getset[] = {
    {"shape", Tensor_get_shape, NULL, "Shape of the tensor as a tuple of logical dimensions", NULL},
    {"dtype", Tensor_get_dtype, NULL, "Data type of the tensor elements, such as 'float64'", NULL},
    {"ndim", Tensor_get_ndim, NULL, "Number of dimensions", NULL},
    {"size", Tensor_get_size, NULL, "Total number of elements", NULL},
    {"nbytes", Tensor_get_nbytes, NULL, "Total bytes of data", NULL},
    {"strides", Tensor_get_strides, NULL, "Strides in bytes", NULL},
    {"itemsize", Tensor_get_itemsize, NULL, "Size of one element in bytes", NULL},
    {"T", Tensor_get_T, NULL, "Transposed view of the tensor", NULL},
    {"__array_interface__", Tensor_get_array_interface, NULL,
     "NumPy array interface dictionary for legacy interoperability", NULL},
    {"is_contiguous", Tensor_get_is_contiguous, NULL, "Whether the tensor is C-contiguous in memory", NULL},
    {"data_ptr", Tensor_get_data_ptr, NULL, "Integer address of the data buffer", NULL},
    {"capacity", Tensor_get_capacity, NULL, "Allocated element capacity of the owned buffer (>= size)", NULL},
    {NULL, NULL, NULL, NULL, NULL},
};

/**
 *  @brief Validate a user-supplied `out=` Tensor for an into-buffer op and return its data pointer.
 *
 *  Requires @c out to be a Tensor of exactly @p out_dtype, matching @p rank / @p shape, sharing no
 *  bytes with @p source, and C-contiguous — the layout @c linearize_cast_into writes. Sets a Python
 *  error and returns NULL on any mismatch. Shared by @c cast, @c copy, and @c flatten.
 */
static nk_byte_t *validate_out_buffer(Tensor *source, PyObject *out_obj, nk_dtype_t out_dtype, size_t rank,
                                      Py_ssize_t const *shape, int on_gpu) {
    if (!PyObject_TypeCheck(out_obj, TensorType)) {
        PyErr_SetString(PyExc_TypeError, "out must be a Tensor");
        return NULL;
    }
    Tensor *out = (Tensor *)out_obj;
    if (!on_gpu && !tensor_on_host(out)) return NULL;
    if (out->dtype != out_dtype) {
        PyErr_Format(PyExc_TypeError, "out dtype '%s' does not match expected '%s'",
                     nk_dtype_to_pybuffer_typestr(out->dtype), nk_dtype_to_pybuffer_typestr(out_dtype));
        return NULL;
    }
    if (out->rank != rank) {
        PyErr_Format(PyExc_ValueError, "out rank %zu does not match expected %zu", out->rank, rank);
        return NULL;
    }
    for (size_t i = 0; i < rank; i++)
        if (out->shape[i] != shape[i]) {
            PyErr_SetString(PyExc_ValueError, "out shape does not match expected shape");
            return NULL;
        }
    if (!tensor_is_c_contig(out)) {
        PyErr_SetString(PyExc_ValueError, "out must be C-contiguous");
        return NULL;
    }
    Py_buffer source_buffer, out_buffer;
    if (tensor_export_buffer(source, &source_buffer, PyBUF_STRIDES) != 0) return NULL;
    if (tensor_export_buffer(out, &out_buffer, PyBUF_STRIDES) != 0) {
        PyBuffer_Release(&source_buffer);
        return NULL;
    }
    int const overlap = py_buffers_may_overlap(&source_buffer, &out_buffer);
    PyBuffer_Release(&out_buffer);
    PyBuffer_Release(&source_buffer);
    if (overlap) {
        PyErr_SetString(PyExc_ValueError, "out must not overlap the input");
        return NULL;
    }
    return out->data;
}

char const doc_method_copy[] =                                                                              //
    "copy($self, /, *, out=None, capabilities=None, memory=numkong.MemoryKind.PINNED, stream=None)\n--\n\n" //
    "Return a deep copy of the tensor.\n\n"                                                                 //
    "Args:\n"                                                                                               //
    "  out (Tensor, optional): Pre-allocated destination of the same dtype\n"                               //
    "    and shape, C-contiguous, sharing no bytes with this one. When given,\n"                            //
    "    the copy writes into it with no allocation and returns `out`.\n"                                   //
    "  capabilities (Capability, optional): A producer's mask, like\n"                                      //
    "    nk.capabilities_enabled_cuda(0), placing the copy in the `memory` of that\n"                       //
    "    device. It then refuses resize(), reserve() and clear(), and frees with the\n"                     //
    "    tensor and its views. Takes no `out`.\n"                                                           //
    "  memory (MemoryKind, optional): `PINNED`, the default, host memory the\n"                             //
    "    device reads and copies without staging; `DEVICE`, which only the device\n"                        //
    "    addresses; or `UNIFIED`, whose pages migrate to whichever side touches\n"                          //
    "    them. Metal and the CPU address all three from the host.\n"                                        //
    "  stream (Stream, optional): A stream of that vendor, naming the device, or\n"                         //
    "    None for the default. `DEVICE` memory of CUDA and ROCm needs one. The copy\n"                      //
    "    follows the work queued on it and finishes before the call returns.\n\n"                           //
    "Returns:\n"                                                                                            //
    "  Tensor: Independent copy, or `out` when provided.";

PyObject *Tensor_copy(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    Tensor *tensor = (Tensor *)self;

    PyObject *out_obj = NULL;
    nk_capability_t capabilities = 0;
    nk_stream_or_threads_t stream = {NULL, 0};
    PyObject *stream_object = NULL;
    nk_py_allocator_init_t initialize = NULL;
    Py_ssize_t nkw = kwnames ? PyTuple_Size(kwnames) : 0;
    if (nargs != 0) {
        PyErr_SetString(PyExc_TypeError, "copy(*, out=None) takes no positional arguments");
        return NULL;
    }
    for (Py_ssize_t i = 0; i < nkw; i++) {
        PyObject *name = PyTuple_GetItem(kwnames, i);
        if (PyUnicode_CompareWithASCIIString(name, "out") == 0) out_obj = args[nargs + i];
        else if (PyUnicode_CompareWithASCIIString(name, "capabilities") == 0) {
            if (!parse_capabilities_keyword(args[nargs + i], &capabilities)) return NULL;
        }
        else if (PyUnicode_CompareWithASCIIString(name, "stream") == 0) {
            stream_object = args[nargs + i];
            if (!parse_dispatch_keyword(name, stream_object, &capabilities, &stream)) return NULL;
        }
        else if (PyUnicode_CompareWithASCIIString(name, "memory") == 0) {
            if (!parse_memory_keyword(args[nargs + i], &initialize)) return NULL;
        }
        else {
            PyErr_Format(PyExc_TypeError, "copy() got unexpected keyword argument '%S'", name);
            return NULL;
        }
    }
    int const into_out = out_obj && out_obj != Py_None;
    if (capabilities && into_out) {
        PyErr_SetString(PyExc_TypeError, "copy() takes `out` or `capabilities`, not both");
        return NULL;
    }
    if (initialize && !capabilities) {
        PyErr_SetString(PyExc_TypeError, "copy() takes `memory` only with `capabilities`");
        return NULL;
    }
    nk_capability_t const out_vendor = into_out && PyObject_TypeCheck(out_obj, TensorType)
                                           ? tensor_vendor((Tensor *)out_obj)
                                           : 0;
    if (!settle_stream(capabilities | tensor_vendor(tensor) | out_vendor, &stream)) return NULL;

    size_t total_elements = 1;
    for (size_t i = 0; i < tensor->rank; i++) total_elements *= (size_t)tensor->shape[i];

    Tensor *result = NULL;
    if (into_out) {
        if (!validate_out_buffer(tensor, out_obj, tensor->dtype, tensor->rank, tensor->shape, 1)) return NULL;
        result = (Tensor *)Py_NewRef(out_obj);
    }
    else if (capabilities)
        result = Tensor_new_in(tensor->dtype, tensor->rank, tensor->shape, capabilities, stream.handle, stream_object,
                               initialize ? initialize : nk_allocator_init_pinned_best);
    else result = Tensor_new(tensor->dtype, tensor->rank, tensor->shape);
    if (!result) return NULL;

    nk_capability_t const source_vendor = tensor_vendor(tensor), target_vendor = tensor_vendor(result);
    nk_capability_t const vendor = source_vendor ? source_vendor : target_vendor;
    int const contiguous = tensor_is_c_contig(tensor);
    if (source_vendor && target_vendor && source_vendor != target_vendor) {
        PyErr_SetString(PyExc_ValueError,
                        "copy() between the memory of two GPU vendors needs a host copy between them");
        Py_DECREF(result);
        return NULL;
    }
    if (!contiguous && (tensor->device.device_type != kDLCPU || result->device.device_type != kDLCPU)) {
        PyErr_SetString(PyExc_ValueError, "copy() to or from device memory needs a C-contiguous tensor");
        Py_DECREF(result);
        return NULL;
    }
    if (vendor) {
        size_t const bytes = dimensions_to_values(tensor->dtype, total_elements) *
                             nk_dtype_bytes_per_value(tensor->dtype);
        nk_status_t status = nk_success_k;
        Py_BEGIN_ALLOW_THREADS;
        if (contiguous) status = nk_memory_copy_best(result->data, tensor->data, bytes, vendor, stream.handle);
        if (status == nk_success_k) status = nk_stream_synchronize_best(vendor, stream.handle);
        Py_END_ALLOW_THREADS;
        if (!check_status(status)) Py_CLEAR(result);
    }
    if (result && (!vendor || !contiguous))
        linearize_cast_into(tensor->data, tensor->dtype, result->data, tensor->dtype, tensor->rank, tensor->shape,
                            tensor->strides, total_elements);
    return (PyObject *)result;
}

char const doc_method_reshape[] =                                                      //
    "reshape($self, /, *shape)\n--\n\n"                                                //
    "Return a tensor reshaped to the given dimensions.\n\n"                            //
    "Args:\n"                                                                          //
    "  *shape (int): New dimensions. Total element count must match the original.\n\n" //
    "Returns:\n"                                                                       //
    "  Tensor: Reshaped view, or a copy if the layout requires it.";

PyObject *Tensor_reshape(PyObject *self, PyObject *const *args, Py_ssize_t nargs) {
    Tensor *tensor = (Tensor *)self;

    Py_ssize_t new_shape[NUMKONG_TENSOR_MAX_RANK];
    size_t new_rank = 0;

    if (nargs == 1 && PyTuple_Check(args[0])) {
        PyObject *shape_tuple = args[0];
        new_rank = PyTuple_Size(shape_tuple);
        if (new_rank > NUMKONG_TENSOR_MAX_RANK) {
            PyErr_Format(PyExc_ValueError, "reshape: too many dimensions (%zu > %d)", new_rank,
                         NUMKONG_TENSOR_MAX_RANK);
            return NULL;
        }
        for (size_t i = 0; i < new_rank; i++) {
            PyObject *item = PyTuple_GetItem(shape_tuple, i);
            if (!PyLong_Check(item)) {
                PyErr_SetString(PyExc_TypeError, "reshape: shape dimensions must be integers");
                return NULL;
            }
            new_shape[i] = PyLong_AsSsize_t(item);
            if (new_shape[i] < 0) {
                PyErr_SetString(PyExc_ValueError, "reshape: negative dimensions not supported");
                return NULL;
            }
        }
    }
    else {
        new_rank = (size_t)nargs;
        if (new_rank > NUMKONG_TENSOR_MAX_RANK) {
            PyErr_Format(PyExc_ValueError, "reshape: too many dimensions (%zu > %d)", new_rank,
                         NUMKONG_TENSOR_MAX_RANK);
            return NULL;
        }
        for (size_t i = 0; i < new_rank; i++) {
            PyObject *item = args[i];
            if (!PyLong_Check(item)) {
                PyErr_SetString(PyExc_TypeError, "reshape: shape dimensions must be integers");
                return NULL;
            }
            new_shape[i] = PyLong_AsSsize_t(item);
            if (new_shape[i] < 0) {
                PyErr_SetString(PyExc_ValueError, "reshape: negative dimensions not supported");
                return NULL;
            }
        }
    }

    Py_ssize_t new_total = 1;
    for (size_t i = 0; i < new_rank; i++) new_total *= new_shape[i];

    Py_ssize_t old_total = 1;
    for (size_t i = 0; i < tensor->rank; i++) old_total *= tensor->shape[i];

    if (new_total != old_total) {
        PyErr_Format(PyExc_ValueError, "reshape: cannot reshape tensor of size %zd into shape with size %zd", old_total,
                     new_total);
        return NULL;
    }

    if (!validate_packed_dimensions(tensor->dtype, new_rank, new_shape)) return NULL;

    if (tensor_is_c_contig(tensor)) {
        Py_ssize_t new_strides[NUMKONG_TENSOR_MAX_RANK];
        compute_contiguous_strides(new_rank, new_shape, tensor->dtype, new_strides);
        return (PyObject *)Tensor_view(tensor, 0, tensor->dtype, new_rank, new_shape, new_strides);
    }

    // Non-contiguous: must copy
    if (!tensor_on_host(tensor)) return NULL;
    Tensor *result = Tensor_new(tensor->dtype, new_rank, new_shape);
    if (!result) return NULL;

    linearize_cast_into(tensor->data, tensor->dtype, result->data, tensor->dtype, tensor->rank, tensor->shape,
                        tensor->strides, (size_t)old_total);
    return (PyObject *)result;
}

char const doc_method_flatten[] =                                                        //
    "flatten($self, /, *, out=None)\n--\n\n"                                             //
    "Return a flattened 1D view of the tensor.\n\n"                                      //
    "Args:\n"                                                                            //
    "  out (Tensor, optional): Pre-allocated 1D destination of the same dtype, length\n" //
    "    `size`, C-contiguous, filled with no allocation, never a view; `out` is\n"      //
    "    returned.\n\n"                                                                  //
    "Returns:\n"                                                                         //
    "  Tensor: 1D view when contiguous and `out` is omitted; otherwise a 1D copy, or\n"  //
    "    the provided `out`.";

PyObject *Tensor_flatten(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    Tensor *tensor = (Tensor *)self;

    PyObject *out_obj = NULL;
    Py_ssize_t nkw = kwnames ? PyTuple_Size(kwnames) : 0;
    if (nargs != 0) {
        PyErr_SetString(PyExc_TypeError, "flatten(*, out=None) takes no positional arguments");
        return NULL;
    }
    for (Py_ssize_t i = 0; i < nkw; i++) {
        PyObject *name = PyTuple_GetItem(kwnames, i);
        if (PyUnicode_CompareWithASCIIString(name, "out") == 0) out_obj = args[nargs + i];
        else {
            PyErr_Format(PyExc_TypeError, "flatten() got unexpected keyword argument '%S'", name);
            return NULL;
        }
    }

    Py_ssize_t total_elements = 1;
    for (size_t i = 0; i < tensor->rank; i++) total_elements *= tensor->shape[i];

    // Into a caller buffer: always materialize (copy), never return a view.
    if (out_obj && out_obj != Py_None) {
        if (!tensor_on_host(tensor)) return NULL;
        Py_ssize_t flat_shape[1] = {total_elements};
        nk_byte_t *out_data = validate_out_buffer(tensor, out_obj, tensor->dtype, 1, flat_shape, 0);
        if (!out_data) return NULL;
        linearize_cast_into(tensor->data, tensor->dtype, out_data, tensor->dtype, tensor->rank, tensor->shape,
                            tensor->strides, (size_t)total_elements);
        Py_INCREF(out_obj);
        return out_obj;
    }

    if (tensor_is_c_contig(tensor)) {
        Py_ssize_t flat_shape[1] = {total_elements};
        Py_ssize_t flat_strides[1] = {(Py_ssize_t)nk_dtype_bytes_per_value(tensor->dtype)};
        return (PyObject *)Tensor_view(tensor, 0, tensor->dtype, 1, flat_shape, flat_strides);
    }

    // Non-contiguous: must copy then flatten
    if (!tensor_on_host(tensor)) return NULL;
    Py_ssize_t flat_shape[1] = {total_elements};
    Tensor *result = Tensor_new(tensor->dtype, 1, flat_shape);
    if (!result) return NULL;

    linearize_cast_into(tensor->data, tensor->dtype, result->data, tensor->dtype, tensor->rank, tensor->shape,
                        tensor->strides, (size_t)total_elements);
    return (PyObject *)result;
}

char const doc_method_squeeze[] =                                                            //
    "squeeze($self, /, *axes)\n--\n\n"                                                       //
    "Remove dimensions of size 1.\n\n"                                                       //
    "Args:\n"                                                                                //
    "  *axes (int, optional): At most one axis to squeeze. If omitted, all size-1 axes.\n\n" //
    "Returns:\n"                                                                             //
    "  Tensor: View with the specified size-1 dimensions removed.";

PyObject *Tensor_squeeze(PyObject *self, PyObject *const *args, Py_ssize_t nargs) {
    Tensor *tensor = (Tensor *)self;

    if (nargs > 1) {
        PyErr_SetString(PyExc_TypeError, "squeeze() takes at most 1 argument");
        return NULL;
    }

    Py_ssize_t new_shape[NUMKONG_TENSOR_MAX_RANK];
    Py_ssize_t new_strides[NUMKONG_TENSOR_MAX_RANK];
    size_t new_rank = 0;

    if (nargs == 1) {
        // Squeeze a specific axis
        Py_ssize_t axis = PyLong_AsSsize_t(args[0]);
        if (axis == -1 && PyErr_Occurred()) return NULL;
        if (axis < 0) axis += (Py_ssize_t)tensor->rank;
        if (axis < 0 || (size_t)axis >= tensor->rank) {
            PyErr_Format(PyExc_ValueError, "squeeze: axis %zd out of range for tensor with %zu dimensions", axis,
                         tensor->rank);
            return NULL;
        }
        if (tensor->shape[axis] != 1) {
            // Axis is not size 1, return a view of the same tensor
            return (PyObject *)Tensor_view(tensor, 0, tensor->dtype, tensor->rank, tensor->shape, tensor->strides);
        }
        for (size_t i = 0; i < tensor->rank; i++) {
            if ((size_t)i != (size_t)axis) {
                new_shape[new_rank] = tensor->shape[i];
                new_strides[new_rank] = tensor->strides[i];
                new_rank++;
            }
        }
    }
    else {
        // Squeeze all size-1 dimensions
        for (size_t i = 0; i < tensor->rank; i++) {
            if (tensor->shape[i] != 1) {
                new_shape[new_rank] = tensor->shape[i];
                new_strides[new_rank] = tensor->strides[i];
                new_rank++;
            }
        }
    }

    if (new_rank == 0) {
        new_rank = 1;
        new_shape[0] = 1;
        new_strides[0] = (Py_ssize_t)nk_dtype_bytes_per_value(tensor->dtype);
    }

    return (PyObject *)Tensor_view(tensor, 0, tensor->dtype, new_rank, new_shape, new_strides);
}

/** Add a partial sum value into a running accumulator, using the accumulator dtype. */
static void accum_add(void *accum, void const *partial, nk_dtype_t accum_dtype) {
    switch (accum_dtype) {
    case nk_f64_k: *(nk_f64_t *)accum += *(nk_f64_t const *)partial; break;
    case nk_f32_k: *(nk_f32_t *)accum += *(nk_f32_t const *)partial; break;
    case nk_i64_k:
        *(nk_i64_t *)accum = nk_i64_saturating_add_best(*(nk_i64_t const *)accum, *(nk_i64_t const *)partial,
                                                        nk_cap_cpus_k);
        break;
    case nk_u64_k:
        *(nk_u64_t *)accum = nk_u64_saturating_add_best(*(nk_u64_t const *)accum, *(nk_u64_t const *)partial,
                                                        nk_cap_cpus_k);
        break;
    default: break;
    }
}

/** Detect trailing dimensions that form a single arithmetic progression. Returns how many rightmost
 *  dims satisfy stride[i] == stride[i+1] * extent[i+1], where a packed @p dtype counts its
 *  innermost extent in storage values. When all dims collapse, the tensor forms one strided run. */
static size_t uniform_stride_tail_dims(nk_dtype_t dtype, Py_ssize_t const *shape, Py_ssize_t const *strides,
                                       size_t rank, size_t *out_count, Py_ssize_t *out_stride) {
    if (rank == 0) {
        *out_count = 1;
        *out_stride = 0;
        return 0;
    }
    size_t tail = 1;
    Py_ssize_t innermost = strides[rank - 1];
    Py_ssize_t expected = innermost;
    for (size_t i = rank - 1; i > 0; --i) {
        expected = expected * storage_extent(dtype, rank, shape, i);
        if (strides[i - 1] != expected) break;
        ++tail;
    }
    size_t count = 1;
    for (size_t i = rank - tail; i < rank; ++i) count *= (size_t)shape[i];
    *out_count = count;
    *out_stride = innermost;
    return tail;
}

/** Normalize a strided pointer for SIMD kernel consumption. For negative strides, flips the base
 *  pointer to the last element so the kernel walks forward. */
static nk_byte_t const *normalize_strided_base(nk_byte_t const *data, size_t count, Py_ssize_t stride,
                                               Py_ssize_t *out_stride_magnitude) {
    if (stride < 0) {
        *out_stride_magnitude = -stride;
        return data + (Py_ssize_t)(count - 1) * stride;
    }
    *out_stride_magnitude = stride;
    return data;
}

/**
 *  @brief Collapse trailing uniform-stride dims, writing the result into caller-provided arrays.
 *  @return The new rank after collapsing, @p remaining_dims - @p tail_dims + 1.
 */
static size_t build_collapsed_shape(Py_ssize_t const *shape, Py_ssize_t const *strides, size_t dim, size_t tail_dims,
                                    size_t collapsed_count, Py_ssize_t collapsed_stride, Py_ssize_t *out_shape,
                                    Py_ssize_t *out_strides, size_t remaining_dims) {
    size_t collapsed_rank = remaining_dims - tail_dims + 1;
    for (size_t i = 0; i < collapsed_rank - 1; i++) {
        out_shape[i] = shape[dim + i];
        out_strides[i] = strides[dim + i];
    }
    out_shape[collapsed_rank - 1] = (Py_ssize_t)collapsed_count;
    out_strides[collapsed_rank - 1] = collapsed_stride;
    return collapsed_rank;
}

/** Recursively reduce moments over an N-D tensor using a SIMD kernel. Re-analyzes remaining
 *  dimensions at each level to collapse uniform-stride tails, and stops at the first failure. */
static nk_status_t reduce_moments_recursive(                                 //
    nk_reduce_moments_punned_t kernel, nk_stream_t stream, nk_dtype_t dtype, //
    nk_dtype_t sum_dtype, nk_dtype_t sumsq_dtype,                            //
    nk_byte_t const *data, Py_ssize_t const *shape,                          //
    Py_ssize_t const *strides, size_t rank, size_t dim,                      //
    nk_scalar_buffer_t *sum_accum, nk_scalar_buffer_t *sumsq_accum) {

    size_t remaining = rank - dim;
    if (remaining >= 2) {
        size_t collapsed_count;
        Py_ssize_t collapsed_stride;
        size_t tail = uniform_stride_tail_dims(dtype, shape + dim, strides + dim, remaining, &collapsed_count,
                                               &collapsed_stride);
        if (tail == remaining) {
            Py_ssize_t stride_magnitude;
            nk_byte_t const *base = normalize_strided_base(data, collapsed_count, collapsed_stride, &stride_magnitude);
            nk_scalar_buffer_t partial_sum, partial_sumsq;
            memset(&partial_sum, 0, sizeof(partial_sum));
            memset(&partial_sumsq, 0, sizeof(partial_sumsq));
            nk_status_t const status = kernel(base, (nk_size_t)collapsed_count, (nk_size_t)stride_magnitude,
                                              &partial_sum, &partial_sumsq, stream);
            accum_add(sum_accum, &partial_sum, sum_dtype);
            accum_add(sumsq_accum, &partial_sumsq, sumsq_dtype);
            return status;
        }
        if (tail >= 2) {
            Py_ssize_t collapsed_shape[NUMKONG_TENSOR_MAX_RANK], collapsed_strides[NUMKONG_TENSOR_MAX_RANK];
            size_t collapsed_rank = build_collapsed_shape(shape, strides, dim, tail, collapsed_count, collapsed_stride,
                                                          collapsed_shape, collapsed_strides, remaining);
            return reduce_moments_recursive(kernel, stream, dtype, sum_dtype, sumsq_dtype, data, collapsed_shape,
                                            collapsed_strides, collapsed_rank, 0, sum_accum, sumsq_accum);
        }
    }
    if (remaining == 1) {
        nk_scalar_buffer_t partial_sum, partial_sumsq;
        memset(&partial_sum, 0, sizeof(partial_sum));
        memset(&partial_sumsq, 0, sizeof(partial_sumsq));
        nk_status_t const status = kernel(data, (nk_size_t)shape[dim], (nk_size_t)strides[dim], &partial_sum,
                                          &partial_sumsq, stream);
        accum_add(sum_accum, &partial_sum, sum_dtype);
        accum_add(sumsq_accum, &partial_sumsq, sumsq_dtype);
        return status;
    }
    size_t const n = (size_t)shape[dim];
    Py_ssize_t const stride = strides[dim];
    nk_status_t status = nk_success_k;
    for (size_t i = 0; i < n && status == nk_success_k; i++)
        status = reduce_moments_recursive(kernel, stream, dtype, sum_dtype, sumsq_dtype, data + i * stride, shape,
                                          strides, rank, dim + 1, sum_accum, sumsq_accum);
    return status;
}

/** Reduce moments over an N-D tensor into typed scalar buffers; -1 sets a Python error. */
static int impl_reduce_moments(nk_tensor_view_t const *view, nk_capability_t capabilities, nk_stream_t stream,
                               nk_scalar_buffer_t *sum_out, nk_dtype_t *sum_dtype_out, nk_scalar_buffer_t *sumsq_out,
                               nk_dtype_t *sumsq_dtype_out) {

    nk_reduce_moments_punned_t kernel = NULL;
    nk_capability_t cap = nk_cap_serial_k;
    if (!check_status(nk_find_kernel_punned(nk_kernel_reduce_moments_k, view->dtype, capabilities,
                                            (nk_kernel_punned_t *)&kernel, &cap)))
        return -1;

    nk_dtype_t sum_dtype = nk_reduce_moments_sum_dtype(view->dtype);
    nk_dtype_t sumsq_dtype = nk_reduce_moments_sumsq_dtype(view->dtype);

    nk_scalar_buffer_t sum_buf, sumsq_buf;
    memset(&sum_buf, 0, sizeof(sum_buf));
    memset(&sumsq_buf, 0, sizeof(sumsq_buf));

    // A 0-D tensor holds a single contiguous element: pass the element size as the stride so the
    // SIMD strided paths never see a zero stride (which would make their step computation loop forever).
    nk_status_t const status =
        view->rank == 0 ? kernel(view->data, 1, nk_dtype_bytes_per_value(view->dtype), &sum_buf, &sumsq_buf, stream)
                        : reduce_moments_recursive(kernel, stream, view->dtype, sum_dtype, sumsq_dtype, view->data,
                                                   view->shape, view->strides, view->rank, 0, &sum_buf, &sumsq_buf);
    if (!check_status(status)) return -1;

    *sum_out = sum_buf;
    *sumsq_out = sumsq_buf;
    *sum_dtype_out = sum_dtype;
    *sumsq_dtype_out = sumsq_dtype;
    return 0;
}

/** Type-aware less-than comparison for scalar buffers. Uses native comparisons for standard types
 *  and sign-magnitude comparators for mini-floats. */
static int minmax_less_than(nk_scalar_buffer_t const *a, nk_scalar_buffer_t const *b, nk_dtype_t dtype) {
    switch (dtype) {
    case nk_f64_k: return a->f64 < b->f64;
    case nk_f32_k: return a->f32 < b->f32;
    case nk_i64_k: return a->i64 < b->i64;
    case nk_u64_k: return a->u64 < b->u64;
    case nk_i32_k: return a->i32 < b->i32;
    case nk_u32_k: return a->u32 < b->u32;
    case nk_i16_k: return a->i16 < b->i16;
    case nk_u16_k: return a->u16 < b->u16;
    case nk_i8_k: return a->i8 < b->i8;
    case nk_u8_k: return a->u8 < b->u8;
    case nk_f16_k: return nk_f16_order_best(a->f16, b->f16, nk_cap_cpus_k) < 0;
    case nk_bf16_k: return nk_bf16_order_best(a->bf16, b->bf16, nk_cap_cpus_k) < 0;
    case nk_e4m3_k: return nk_e4m3_order_best(a->u8, b->u8, nk_cap_cpus_k) < 0;
    case nk_e5m2_k: return nk_e5m2_order_best(a->u8, b->u8, nk_cap_cpus_k) < 0;
    case nk_e2m3_k: return nk_e2m3_order_best(a->u8, b->u8, nk_cap_cpus_k) < 0;
    case nk_e3m2_k: return nk_e3m2_order_best(a->u8, b->u8, nk_cap_cpus_k) < 0;
    default: return 0;
    }
}

/** Update minmax accumulators with partial results from a SIMD kernel call. The SIMD kernel returns
 *  min/max values in the value dtype and indices relative to the slice. We compare against the
 *  running accumulators and update if better. */
static void minmax_update(nk_scalar_buffer_t *running_min, nk_size_t *running_min_idx, nk_scalar_buffer_t *running_max,
                          nk_size_t *running_max_idx, nk_scalar_buffer_t const *partial_min, nk_size_t partial_min_idx,
                          nk_scalar_buffer_t const *partial_max, nk_size_t partial_max_idx, nk_dtype_t value_dtype,
                          size_t flat_offset) {
    if (minmax_less_than(partial_min, running_min, value_dtype)) {
        memcpy(running_min, partial_min, sizeof(*running_min));
        *running_min_idx = flat_offset + partial_min_idx;
    }
    if (minmax_less_than(running_max, partial_max, value_dtype)) {
        memcpy(running_max, partial_max, sizeof(*running_max));
        *running_max_idx = flat_offset + partial_max_idx;
    }
}

/** Recursively reduce minmax over an N-D tensor using a SIMD kernel. Re-analyzes remaining
 *  dimensions at each level to collapse uniform-stride tails. */
static nk_status_t reduce_minmax_recursive(                                 //
    nk_reduce_minmax_punned_t kernel, nk_stream_t stream, nk_dtype_t dtype, //
    nk_dtype_t value_dtype,                                                 //
    nk_byte_t const *data, Py_ssize_t const *shape,                         //
    Py_ssize_t const *strides, size_t rank, size_t dim,                     //
    size_t flat_offset,                                                     //
    nk_scalar_buffer_t *min_accum, nk_size_t *min_idx_accum,                //
    nk_scalar_buffer_t *max_accum, nk_size_t *max_idx_accum) {

    size_t remaining = rank - dim;
    if (remaining >= 2) {
        size_t collapsed_count;
        Py_ssize_t collapsed_stride;
        size_t tail = uniform_stride_tail_dims(dtype, shape + dim, strides + dim, remaining, &collapsed_count,
                                               &collapsed_stride);
        if (tail == remaining) {
            Py_ssize_t stride_magnitude;
            nk_byte_t const *base = normalize_strided_base(data, collapsed_count, collapsed_stride, &stride_magnitude);
            nk_scalar_buffer_t partial_min, partial_max;
            memset(&partial_min, 0, sizeof(partial_min));
            memset(&partial_max, 0, sizeof(partial_max));
            nk_size_t partial_min_idx = 0, partial_max_idx = 0;
            nk_status_t const status = kernel(base, (nk_size_t)collapsed_count, (nk_size_t)stride_magnitude,
                                              &partial_min, &partial_min_idx, &partial_max, &partial_max_idx, stream);
            if (collapsed_stride < 0) {
                partial_min_idx = (nk_size_t)(collapsed_count - 1) - partial_min_idx;
                partial_max_idx = (nk_size_t)(collapsed_count - 1) - partial_max_idx;
            }
            minmax_update(min_accum, min_idx_accum, max_accum, max_idx_accum, &partial_min, partial_min_idx,
                          &partial_max, partial_max_idx, value_dtype, flat_offset);
            return status;
        }
        if (tail >= 2) {
            Py_ssize_t collapsed_shape[NUMKONG_TENSOR_MAX_RANK], collapsed_strides[NUMKONG_TENSOR_MAX_RANK];
            size_t collapsed_rank = build_collapsed_shape(shape, strides, dim, tail, collapsed_count, collapsed_stride,
                                                          collapsed_shape, collapsed_strides, remaining);
            return reduce_minmax_recursive(kernel, stream, dtype, value_dtype, data, collapsed_shape, collapsed_strides,
                                           collapsed_rank, 0, flat_offset, min_accum, min_idx_accum, max_accum,
                                           max_idx_accum);
        }
    }
    if (remaining == 1) {
        nk_scalar_buffer_t partial_min, partial_max;
        memset(&partial_min, 0, sizeof(partial_min));
        memset(&partial_max, 0, sizeof(partial_max));
        nk_size_t partial_min_idx = 0, partial_max_idx = 0;
        nk_status_t const status = kernel(data, (nk_size_t)shape[dim], (nk_size_t)strides[dim], &partial_min,
                                          &partial_min_idx, &partial_max, &partial_max_idx, stream);
        minmax_update(min_accum, min_idx_accum, max_accum, max_idx_accum, &partial_min, partial_min_idx, &partial_max,
                      partial_max_idx, value_dtype, flat_offset);
        return status;
    }
    size_t const n = (size_t)shape[dim];
    Py_ssize_t const stride = strides[dim];
    size_t inner_size = 1;
    for (size_t d = dim + 1; d < rank; d++) inner_size *= (size_t)shape[d];
    nk_status_t status = nk_success_k;
    for (size_t i = 0; i < n && status == nk_success_k; i++)
        status = reduce_minmax_recursive(kernel, stream, dtype, value_dtype, data + i * stride, shape, strides, rank,
                                         dim + 1, flat_offset + i * inner_size, min_accum, min_idx_accum, max_accum,
                                         max_idx_accum);
    return status;
}

/** Reduce minmax over an N-D tensor into typed scalar buffers; -1 sets a Python error. */
static int impl_reduce_minmax(nk_tensor_view_t const *view, nk_capability_t capabilities, nk_stream_t stream,
                              nk_scalar_buffer_t *min_out, nk_dtype_t *min_dtype_out, size_t *min_index_out,
                              nk_scalar_buffer_t *max_out, nk_dtype_t *max_dtype_out, size_t *max_index_out) {

    nk_reduce_minmax_punned_t kernel = NULL;
    nk_capability_t cap = nk_cap_serial_k;
    if (!check_status(nk_find_kernel_punned(nk_kernel_reduce_minmax_k, view->dtype, capabilities,
                                            (nk_kernel_punned_t *)&kernel, &cap)))
        return -1;

    nk_dtype_t value_dtype = nk_reduce_minmax_value_dtype(view->dtype);

    // For minmax, the SIMD kernel already initializes from the data it processes.
    // For multi-dimensional tensors, we need extreme initial values for the running accumulators.
    // Use the first element as initialization by calling the kernel on the first element,
    // then let the full recursive traversal find the real min/max.
    nk_scalar_buffer_t min_buf, max_buf;
    memset(&min_buf, 0, sizeof(min_buf));
    memset(&max_buf, 0, sizeof(max_buf));
    nk_size_t min_idx = 0, max_idx = 0;

    // An empty tensor has no element to prime the running min/max from; reading element [0] would be
    // an out-of-bounds access on the zero-length allocation. Return the zeroed result instead.
    nk_size_t element_count = 1;
    for (size_t d = 0; d < view->rank; ++d) element_count *= (nk_size_t)view->shape[d];
    if (element_count == 0) {
        *min_out = min_buf, *max_out = max_buf;
        *min_dtype_out = value_dtype, *max_dtype_out = value_dtype;
        *min_index_out = 0, *max_index_out = 0;
        return 0;
    }

    // See the moments path: a 0-D tensor is one contiguous element, so use the element size as the
    // stride rather than zero to keep the SIMD strided loops well-formed.
    nk_status_t status;
    if (view->rank == 0) {
        status = kernel(view->data, 1, nk_dtype_bytes_per_value(view->dtype), &min_buf, &min_idx, &max_buf, &max_idx,
                        stream);
    }
    else {
        size_t elem_size = nk_dtype_bytes_per_value(value_dtype);
        status = kernel(view->data, 1, (nk_size_t)elem_size, &min_buf, &min_idx, &max_buf, &max_idx, stream);
        if (status == nk_success_k)
            status = reduce_minmax_recursive(kernel, stream, view->dtype, value_dtype, view->data, view->shape,
                                             view->strides, view->rank, 0, 0, &min_buf, &min_idx, &max_buf, &max_idx);
    }
    if (!check_status(status)) return -1;

    *min_out = min_buf;
    *max_out = max_buf;
    *min_dtype_out = value_dtype;
    *max_dtype_out = value_dtype;
    *min_index_out = (size_t)min_idx;
    *max_index_out = (size_t)max_idx;
    return 0;
}

static PyObject *impl_moments_from_view(nk_tensor_view_t const *view, nk_capability_t capabilities,
                                        nk_stream_t stream) {
    nk_scalar_buffer_t sum_buf, sumsq_buf;
    nk_dtype_t sum_dtype, sumsq_dtype;
    if (impl_reduce_moments(view, capabilities, stream, &sum_buf, &sum_dtype, &sumsq_buf, &sumsq_dtype) < 0)
        return NULL;
    PyObject *sum_obj = nk_scalar_buffer_to_py_number(&sum_buf, sum_dtype);
    if (!sum_obj) return NULL;
    PyObject *sumsq_obj = nk_scalar_buffer_to_py_number(&sumsq_buf, sumsq_dtype);
    if (!sumsq_obj) {
        Py_DECREF(sum_obj);
        return NULL;
    }
    PyObject *tuple = PyTuple_Pack(2, sum_obj, sumsq_obj);
    Py_DECREF(sum_obj);
    Py_DECREF(sumsq_obj);
    return tuple;
}

static PyObject *impl_minmax_from_view(nk_tensor_view_t const *view, nk_capability_t capabilities, nk_stream_t stream) {
    nk_scalar_buffer_t min_buf, max_buf;
    nk_dtype_t min_dtype, max_dtype;
    size_t min_index = 0, max_index = 0;
    if (impl_reduce_minmax(view, capabilities, stream, &min_buf, &min_dtype, &min_index, &max_buf, &max_dtype,
                           &max_index) < 0)
        return NULL;
    if (min_index == NUMKONG_SIZE_MAX) { Py_RETURN_NONE; }
    PyObject *min_obj = nk_scalar_buffer_to_py_number(&min_buf, min_dtype);
    if (!min_obj) return NULL;
    PyObject *min_idx_obj = PyLong_FromSsize_t((Py_ssize_t)min_index);
    if (!min_idx_obj) {
        Py_DECREF(min_obj);
        return NULL;
    }
    PyObject *max_obj = nk_scalar_buffer_to_py_number(&max_buf, max_dtype);
    if (!max_obj) {
        Py_DECREF(min_obj);
        Py_DECREF(min_idx_obj);
        return NULL;
    }
    PyObject *max_idx_obj = PyLong_FromSsize_t((Py_ssize_t)max_index);
    if (!max_idx_obj) {
        Py_DECREF(min_obj);
        Py_DECREF(min_idx_obj);
        Py_DECREF(max_obj);
        return NULL;
    }
    PyObject *tuple = PyTuple_Pack(4, min_obj, min_idx_obj, max_obj, max_idx_obj);
    Py_DECREF(min_obj);
    Py_DECREF(min_idx_obj);
    Py_DECREF(max_obj);
    Py_DECREF(max_idx_obj);
    return tuple;
}

/** The most outputs one axis reduction writes per slice, as minmax does. */
enum { reduce_outputs_max_k = 4 };

typedef struct {

    /** Sorted, normalized axes to reduce. */
    Py_ssize_t axes[NUMKONG_TENSOR_MAX_RANK];

    /** Zero to reduce everything, for `axis=None`, otherwise 1 to rank. */
    size_t axis_count;

    /** Zero or one. */
    int keepdims;

    /** The user-provided outputs: one Tensor, or a tuple for moments and minmax. */
    Tensor *out[reduce_outputs_max_k];

    /** Zero without @c out, otherwise how many Tensors it holds. */
    size_t out_count;

    /** @c nk_dtype_unknown_k keeps the source dtype. */
    nk_dtype_t dtype_override;

    /** @c nk_cap_cpus_k unless overridden. */
    nk_capability_t capabilities;

    nk_stream_or_threads_t stream;
} reduce_args_t;

/** Parse an integer axis, tuple of axes, or None. Returns -1 on error. */
static int parse_axis_value(PyObject *value, reduce_args_t *parsed) {
    if (value == Py_None) {
        parsed->axis_count = 0;
        return 0;
    }
    if (PyLong_Check(value)) {
        parsed->axes[0] = PyLong_AsSsize_t(value);
        if (parsed->axes[0] == -1 && PyErr_Occurred()) return -1;
        parsed->axis_count = 1;
        return 0;
    }
    if (PyTuple_Check(value)) {
        Py_ssize_t const len = PyTuple_Size(value);
        if (len == 0) return (PyErr_SetString(PyExc_ValueError, "empty axis tuple"), -1);
        if ((size_t)len > NUMKONG_TENSOR_MAX_RANK) return (PyErr_SetString(PyExc_ValueError, "too many axes"), -1);
        for (Py_ssize_t i = 0; i < len; i++) {
            PyObject *item = PyTuple_GetItem(value, i);
            if (!PyLong_Check(item))
                return (PyErr_SetString(PyExc_TypeError, "axis tuple elements must be integers"), -1);
            parsed->axes[i] = PyLong_AsSsize_t(item);
            if (parsed->axes[i] == -1 && PyErr_Occurred()) return -1;
        }
        parsed->axis_count = (size_t)len;
        return 0;
    }
    PyErr_SetString(PyExc_TypeError, "axis must be None, an integer, or a tuple of integers");
    return -1;
}

/** Normalize, sort, and validate the axes array against tensor rank. */
static int normalize_axes(reduce_args_t *parsed, size_t tensor_rank) {
    // Normalize negative indices and range-check
    for (size_t i = 0; i < parsed->axis_count; i++) {
        Py_ssize_t ax = parsed->axes[i];
        if (ax < 0) ax += (Py_ssize_t)tensor_rank;
        if (ax < 0 || (size_t)ax >= tensor_rank)
            return (PyErr_Format(PyExc_ValueError, "axis %zd out of range for rank %zu", parsed->axes[i], tensor_rank),
                    -1);
        parsed->axes[i] = ax;
    }
    // Insertion sort (axis_count <= 64)
    for (size_t i = 1; i < parsed->axis_count; i++) {
        Py_ssize_t key = parsed->axes[i];
        size_t j = i;
        while (j > 0 && parsed->axes[j - 1] > key) {
            parsed->axes[j] = parsed->axes[j - 1];
            j--;
        }
        parsed->axes[j] = key;
    }
    // Check for duplicates (adjacent after sort)
    for (size_t i = 1; i < parsed->axis_count; i++)
        if (parsed->axes[i] == parsed->axes[i - 1])
            return (PyErr_Format(PyExc_ValueError, "duplicate axis %zd", parsed->axes[i]), -1);
    return 0;
}

/** Parse axis, keepdims, out, dtype, capabilities and stream from FASTCALL kwargs. */
static int parse_reduce_options(PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames, reduce_args_t *parsed) {
    parsed->axis_count = 0;
    parsed->keepdims = 0;
    parsed->out_count = 0;
    parsed->dtype_override = nk_dtype_unknown_k;
    parsed->capabilities = nk_cap_cpus_k;
    parsed->stream = (nk_stream_or_threads_t) {NULL, 0};
    if (nargs >= 1 && parse_axis_value(args[0], parsed) < 0) return -1;
    if (nargs > 1) {
        PyErr_SetString(PyExc_TypeError, "at most 1 positional argument");
        return -1;
    }

    Py_ssize_t const keyword_count = kwnames ? PyTuple_Size(kwnames) : 0;
    for (Py_ssize_t i = 0; i < keyword_count; i++) {
        PyObject *name = PyTuple_GetItem(kwnames, i);
        PyObject *value = args[nargs + i];
        if (PyUnicode_CompareWithASCIIString(name, "axis") == 0) {
            if (parse_axis_value(value, parsed) < 0) return -1;
        }
        else if (PyUnicode_CompareWithASCIIString(name, "keepdims") == 0) {
            parsed->keepdims = PyObject_IsTrue(value);
            if (parsed->keepdims < 0) return -1;
        }
        else if (PyUnicode_CompareWithASCIIString(name, "out") == 0) {
            Py_ssize_t const tuple_size = PyTuple_Check(value) ? PyTuple_Size(value) : 0;
            if (tuple_size > reduce_outputs_max_k)
                return (PyErr_SetString(PyExc_TypeError, "out holds too many Tensors"), -1);
            parsed->out_count = value == Py_None ? 0 : tuple_size ? (size_t)tuple_size : 1;
            for (size_t j = 0; j < parsed->out_count; ++j) {
                PyObject *item = tuple_size ? PyTuple_GetItem(value, j) : value;
                if (!PyObject_TypeCheck(item, TensorType))
                    return (PyErr_SetString(PyExc_TypeError, "out must be a Tensor or a tuple of Tensors"), -1);
                parsed->out[j] = (Tensor *)item;
            }
        }
        else if (PyUnicode_CompareWithASCIIString(name, "dtype") == 0) {
            if (value != Py_None) {
                parsed->dtype_override = nk_py_dtype_from_object(value);
                if (parsed->dtype_override == nk_dtype_unknown_k || !check_plain_dtype(parsed->dtype_override))
                    return -1;
            }
        }
        else if (!parse_dispatch_keyword(name, value, &parsed->capabilities, &parsed->stream)) return -1;
    }
    return 0;
}

/** Parse the options of a reduction without GPU kernels, which refuses a GPU mask or stream. */
static int parse_reduce_kwargs(PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames, size_t tensor_rank,
                               reduce_args_t *parsed) {
    if (parse_reduce_options(args, nargs, kwnames, parsed) < 0) return -1;
    for (size_t i = 0; i != parsed->out_count; ++i)
        if (!tensor_on_host(parsed->out[i])) return -1;
    if (!check_cpu_dispatch(parsed->capabilities, &parsed->stream)) return -1;
    return normalize_axes(parsed, tensor_rank);
}

/** Reads the bytes of @p view as @p dtype, as Tensor() does, and its shape into @p shape. */
static int reduce_view_as_dtype(nk_tensor_view_t *view, nk_dtype_t dtype, Py_ssize_t *shape) {
    if (dtype == nk_dtype_unknown_k || dtype == view->dtype) return 1;
    Py_ssize_t const item_size = (Py_ssize_t)nk_dtype_bytes_per_value(view->dtype);
    if (!check_item_size(dtype, item_size)) return 0;
    for (size_t i = 0; i != view->rank; ++i) shape[i] = storage_extent(view->dtype, view->rank, view->shape, i);
    size_t const dimensions_per_value = nk_dimensions_per_value(dtype);
    if (view->rank && dimensions_per_value > 1) {
        size_t const last = view->rank - 1;
        if (shape[last] > 1 && view->strides[last] != item_size)
            return (PyErr_Format(PyExc_ValueError, "packed dtype '%s' needs a contiguous last axis",
                                 nk_dtype_python_name(dtype)),
                    0);
        shape[last] *= (Py_ssize_t)dimensions_per_value;
    }
    view->dtype = dtype, view->shape = shape;
    return 1;
}

/**
 *  @brief Compute output shape for multi-axis reduction. Returns output rank.
 *  @param[in] axes Sorted array of axes to reduce, length @p axis_count.
 */
static size_t reduce_output_shape(Py_ssize_t const *in_shape, size_t in_rank, Py_ssize_t const *axes, size_t axis_count,
                                  int keepdims, Py_ssize_t *out_shape) {
    size_t j = 0, a = 0;
    for (size_t i = 0; i < in_rank; i++) {
        if (a < axis_count && (size_t)axes[a] == i) {
            a++;
            if (keepdims) out_shape[j++] = 1;
        }
        else { out_shape[j++] = in_shape[i]; }
    }
    return j;
}

/** Validate user-provided out tensor. */
static int validate_reduce_out(Tensor *out, Py_ssize_t const *expected_shape, size_t expected_rank,
                               nk_dtype_t expected_dtype) {
    if (out->dtype != expected_dtype)
        return (PyErr_Format(PyExc_TypeError, "out dtype mismatch: expected '%s'",
                             nk_dtype_to_pybuffer_typestr(expected_dtype)),
                -1);
    if (out->rank != expected_rank)
        return (PyErr_Format(PyExc_ValueError, "out rank mismatch: expected %zu", expected_rank), -1);
    for (size_t i = 0; i < expected_rank; i++)
        if (out->shape[i] != expected_shape[i]) return (PyErr_SetString(PyExc_ValueError, "out shape mismatch"), -1);
    if (!tensor_is_c_contig(out)) return (PyErr_SetString(PyExc_ValueError, "out must be C-contiguous"), -1);
    return 0;
}

/** Callback reducing one slice into one scalar buffer per output; -1 sets a Python error. */
typedef int (*reduce_slice_fn_t)(nk_tensor_view_t const *slice, reduce_args_t const *parsed, nk_scalar_buffer_t *out);

/**
 *  @brief Walk all positions except the reduced axes, calling @p on_slice for each sub-view.
 *  @param[in] axes Sorted array of axes to reduce, length @p axis_count.
 *  @param[in] next_ax Current scan position into the axes array.
 *  @return 0 on success, -1 with a Python error set by the first failing slice.
 */
static int reduce_along_axes(nk_byte_t const *data, Py_ssize_t const *shape, Py_ssize_t const *strides, size_t rank,
                             size_t dim, reduce_args_t const *parsed, size_t next_ax, nk_dtype_t dtype,
                             Tensor *const *outputs, size_t output_count, reduce_slice_fn_t on_slice,
                             size_t *out_index) {
    Py_ssize_t const *axes = parsed->axes;
    size_t const axis_count = parsed->axis_count;
    if (dim >= rank) {
        // Build sub-view over the reduced axes only
        Py_ssize_t sub_shape[NUMKONG_TENSOR_MAX_RANK];
        Py_ssize_t sub_strides[NUMKONG_TENSOR_MAX_RANK];
        for (size_t i = 0; i < axis_count; i++) {
            sub_shape[i] = shape[axes[i]];
            sub_strides[i] = strides[axes[i]];
        }
        nk_tensor_view_t slice = {dtype, axis_count, sub_shape, sub_strides, (nk_byte_t *)data};
        nk_scalar_buffer_t elements[reduce_outputs_max_k] = {0};
        if (on_slice(&slice, parsed, elements) < 0) return -1;
        for (size_t i = 0; i < output_count; ++i) {
            size_t const element_size = nk_dtype_bytes_per_value(outputs[i]->dtype);
            memcpy(outputs[i]->data + (*out_index) * element_size, elements + i, element_size);
        }
        (*out_index)++;
        return 0;
    }
    // Skip a reduced dimension, which becomes part of the sub-view
    if (next_ax < axis_count && (size_t)axes[next_ax] == dim)
        return reduce_along_axes(data, shape, strides, rank, dim + 1, parsed, next_ax + 1, dtype, outputs, output_count,
                                 on_slice, out_index);
    // Iterate over a non-reduced dimension
    for (size_t i = 0; i < (size_t)shape[dim]; i++)
        if (reduce_along_axes(data + i * strides[dim], shape, strides, rank, dim + 1, parsed, next_ax, dtype, outputs,
                              output_count, on_slice, out_index) < 0)
            return -1;
    return 0;
}

/** Dispatch axis reduction: build or validate one output per dtype, walk slices, and return one
 *  Tensor or a tuple. For single-axis reductions on tensors where the non-axis dims are uniformly
 *  strided, uses a pointer-increment fast path instead of the recursive coordinate walker. */
static PyObject *reduce_axis_dispatch(nk_tensor_view_t const *view, reduce_args_t const *parsed,
                                      nk_dtype_t const *out_dtypes, size_t out_count, reduce_slice_fn_t on_slice) {
    // Packed kernels walk whole bytes of the last axis, so every slice must span it.
    if (parsed->axis_count && nk_dimensions_per_value(view->dtype) > 1 &&
        (size_t)parsed->axes[parsed->axis_count - 1] + 1 != view->rank) {
        PyErr_Format(PyExc_NotImplementedError, "packed dtype '%s' can only reduce along axes that include the last",
                     nk_dtype_python_name(view->dtype));
        return NULL;
    }
    if (parsed->out_count && parsed->out_count != out_count) {
        if (out_count == 1) PyErr_SetString(PyExc_TypeError, "out must be a Tensor");
        else PyErr_Format(PyExc_TypeError, "out must be a tuple of %zu Tensors", out_count);
        return NULL;
    }
    Py_ssize_t out_shape[NUMKONG_TENSOR_MAX_RANK];
    size_t out_rank = 0;
    if (parsed->axis_count)
        out_rank = reduce_output_shape(view->shape, view->rank, parsed->axes, parsed->axis_count, parsed->keepdims,
                                       out_shape);
    else if (parsed->keepdims)
        for (; out_rank != view->rank; ++out_rank) out_shape[out_rank] = 1;
    Tensor *results[reduce_outputs_max_k] = {NULL};
    int failed = 0;
    for (size_t i = 0; i < out_count && !failed; ++i) {
        if (!parsed->out_count) failed = !(results[i] = Tensor_new(out_dtypes[i], out_rank, out_shape));
        else if (!(failed = validate_reduce_out(parsed->out[i], out_shape, out_rank, out_dtypes[i]) < 0))
            Py_INCREF((PyObject *)(results[i] = parsed->out[i]));
    }
    if (failed) goto finish;

    if (!parsed->axis_count) {
        nk_scalar_buffer_t elements[reduce_outputs_max_k] = {0};
        failed = on_slice(view, parsed, elements) < 0;
        for (size_t j = 0; j < out_count && !failed; ++j)
            memcpy(results[j]->data, elements + j, nk_dtype_bytes_per_value(out_dtypes[j]));
        goto finish;
    }

    // Fast path: single-axis reduction with contiguous non-axis dims → pointer-increment loop.
    if (parsed->axis_count == 1 && view->rank >= 2) {
        size_t axis = (size_t)parsed->axes[0];
        Py_ssize_t other_shapes[NUMKONG_TENSOR_MAX_RANK], other_strides[NUMKONG_TENSOR_MAX_RANK];
        size_t other_count = 0;
        for (size_t i = 0; i < view->rank; i++) {
            if (i != axis) {
                other_shapes[other_count] = view->shape[i];
                other_strides[other_count] = view->strides[i];
                other_count++;
            }
        }
        size_t collapsed_count;
        Py_ssize_t collapsed_stride;
        // The reduced axis includes any packed last axis, so the remaining ones count plain elements.
        size_t tail = uniform_stride_tail_dims(nk_dtype_unknown_k, other_shapes, other_strides, other_count,
                                               &collapsed_count, &collapsed_stride);
        if (tail == other_count) {
            Py_ssize_t lane_shape = view->shape[axis];
            Py_ssize_t lane_stride = view->strides[axis];
            size_t element_sizes[reduce_outputs_max_k];
            for (size_t j = 0; j < out_count; ++j) element_sizes[j] = nk_dtype_bytes_per_value(out_dtypes[j]);
            nk_byte_t const *ptr = view->data;
            for (size_t i = 0; i < collapsed_count && !failed; i++, ptr += collapsed_stride) {
                nk_tensor_view_t slice = {view->dtype, 1, &lane_shape, &lane_stride, (nk_byte_t *)ptr};
                nk_scalar_buffer_t elements[reduce_outputs_max_k] = {0};
                failed = on_slice(&slice, parsed, elements) < 0;
                for (size_t j = 0; j < out_count; ++j)
                    memcpy(results[j]->data + i * element_sizes[j], elements + j, element_sizes[j]);
            }
            goto finish;
        }
    }

    size_t out_index = 0;
    failed = reduce_along_axes(view->data, view->shape, view->strides, view->rank, 0, parsed, 0, view->dtype, results,
                               out_count, on_slice, &out_index) < 0;
finish:
    if (failed) {
        for (size_t i = 0; i < out_count; ++i) Py_XDECREF((PyObject *)results[i]);
        return NULL;
    }
    if (out_count == 1) return (PyObject *)results[0];
    PyObject *tuple = PyTuple_New((Py_ssize_t)out_count);
    for (size_t i = 0; i < out_count; ++i) {
        if (tuple) PyTuple_SetItem(tuple, (Py_ssize_t)i, (PyObject *)results[i]);
        else Py_DECREF(results[i]);
    }
    return tuple;
}

/** @c dispatch_device over @p input and the out= Tensors of @p parsed. */
static int reduce_dispatch_device(PyObject *input, reduce_args_t *parsed, char const *name) {
    PyObject *operands[1 + reduce_outputs_max_k] = {input};
    for (size_t i = 0; i != parsed->out_count; ++i) operands[i + 1] = (PyObject *)parsed->out[i];
    return dispatch_device(operands, 1 + parsed->out_count, parsed->out_count ? operands[1] : NULL, name,
                           &parsed->capabilities, &parsed->stream);
}

/** Reduces all of @p tensor read as @p view in one launch of the @p kind kernel, into the 0-D
 *  Tensors of out=, as a GPU writes its results only where it reaches, and returns them. */
static PyObject *reduce_on_gpu(Tensor *tensor, nk_tensor_view_t const *view, reduce_args_t const *parsed,
                               nk_kernel_kind_t kind, nk_dtype_t const *out_dtypes, size_t out_count) {
    char const *name = nk_kernel_name(kind);
    // The kernel reduces one strided lane per call, so per-axis slices would each take a launch
    if (parsed->axis_count || parsed->out_count != out_count)
        return PyErr_Format(PyExc_ValueError, "%s on a GPU reduces every element into out=, %zu 0-D Tensors", name,
                            out_count);
    if (tensor->rank > 1 ? !tensor_is_c_contig(tensor) : tensor->rank && tensor->strides[0] < 0)
        return PyErr_Format(PyExc_ValueError, "%s on a GPU needs a C-contiguous tensor", name);
    for (size_t i = 0; i != out_count; ++i)
        if (validate_reduce_out(parsed->out[i], NULL, 0, out_dtypes[i]) < 0) return NULL;
    nk_kernel_punned_t kernel = NULL;
    nk_capability_t capability = 0;
    if (!check_status(nk_find_kernel_punned(kind, view->dtype, parsed->capabilities, &kernel, &capability)))
        return NULL;
    nk_size_t count = 1;
    for (size_t i = 0; i != view->rank; ++i) count *= (nk_size_t)view->shape[i];
    nk_size_t const stride = view->rank ? (nk_size_t)view->strides[view->rank - 1]
                                        : nk_dtype_bytes_per_value(view->dtype);
    Tensor *const *out = parsed->out;
    nk_status_t const status = kind == nk_kernel_reduce_moments_k
                                   ? ((nk_reduce_moments_punned_t)kernel)(tensor->data, count, stride, out[0]->data,
                                                                          out[1]->data, parsed->stream.handle)
                                   : ((nk_reduce_minmax_punned_t)kernel)(
                                         tensor->data, count, stride, out[0]->data, (nk_size_t *)out[1]->data,
                                         out[2]->data, (nk_size_t *)out[3]->data, parsed->stream.handle);
    if (!check_status(status)) return NULL;
    PyObject *tuple = PyTuple_New((Py_ssize_t)out_count);
    for (size_t i = 0; tuple && i != out_count; ++i)
        PyTuple_SetItem(tuple, (Py_ssize_t)i, Py_NewRef((PyObject *)parsed->out[i]));
    return tuple;
}

static int moments_slice(nk_tensor_view_t const *slice, reduce_args_t const *parsed, nk_scalar_buffer_t *out) {
    nk_dtype_t sum_dtype, sumsq_dtype;
    return impl_reduce_moments(slice, parsed->capabilities, parsed->stream.handle, out, &sum_dtype, out + 1,
                               &sumsq_dtype);
}

char const doc_method_moments[] =                                                                        //
    "moments($self, /, axis=None, *, keepdims=False, out=None, dtype=None, capabilities=None, "          //
    "stream=None)\n--\n\n"                                                                               //
    "Return the sum and sum-of-squares, or per-slice pairs along one or more axes.\n\n"                  //
    "Args:\n"                                                                                            //
    "  axis (int or tuple of ints, optional): Axis or axes to reduce along, defaulting to None,\n"       //
    "    which reduces all elements.\n"                                                                  //
    "  keepdims (bool, optional): Keep the reduced axis as a size-1 dimension. Default False.\n"         //
    "  out (tuple of Tensors, optional): Pre-allocated sum and sum-of-squares outputs.\n"                //
    "  dtype (str or scalar type, optional): Input dtype to read the tensor as, overriding its own.\n\n" //
    "Returns:\n"                                                                                         //
    "  Pair of scalars when axis is None; `out` if given.\n"                                             //
    "  Pair of Tensors with per-slice sums and sums of squares when axis is given.\n\n"                  //
    "On a GPU, the tensor is C-contiguous and reduced whole, into `out=` of two 0-D Tensors there.";

PyObject *Tensor_moments(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    Tensor *t = (Tensor *)self;
    reduce_args_t parsed;
    if (parse_reduce_options(args, nargs, kwnames, &parsed) < 0) return NULL;
    nk_tensor_view_t view = {t->dtype, t->rank, t->shape, t->strides, t->data};
    Py_ssize_t shape[NUMKONG_TENSOR_MAX_RANK];
    if (!reduce_view_as_dtype(&view, parsed.dtype_override, shape)) return NULL;
    nk_dtype_t const out_dtypes[2] = {nk_reduce_moments_sum_dtype(view.dtype),
                                      nk_reduce_moments_sumsq_dtype(view.dtype)};
    int const on_gpu = reduce_dispatch_device(self, &parsed, "moments");
    if (on_gpu) return on_gpu < 0 ? NULL : reduce_on_gpu(t, &view, &parsed, nk_kernel_reduce_moments_k, out_dtypes, 2);
    if (normalize_axes(&parsed, t->rank) < 0) return NULL;
    if (!parsed.axis_count && !parsed.out_count)
        return impl_moments_from_view(&view, parsed.capabilities, parsed.stream.handle);
    return reduce_axis_dispatch(&view, &parsed, out_dtypes, 2, moments_slice);
}

static int minmax_slice(nk_tensor_view_t const *slice, reduce_args_t const *parsed, nk_scalar_buffer_t *out) {
    nk_dtype_t min_dtype, max_dtype;
    size_t min_index, max_index;
    int const result = impl_reduce_minmax(slice, parsed->capabilities, parsed->stream.handle, out, &min_dtype,
                                          &min_index, out + 2, &max_dtype, &max_index);
    out[1].u64 = (nk_u64_t)min_index;
    out[3].u64 = (nk_u64_t)max_index;
    return result;
}

char const doc_method_minmax[] =                                                                         //
    "minmax($self, /, axis=None, *, keepdims=False, out=None, dtype=None, capabilities=None, "           //
    "stream=None)\n--\n\n"                                                                               //
    "Return the extremes with their indices, or per-slice ones along one or more axes.\n\n"              //
    "Args:\n"                                                                                            //
    "  axis (int or tuple of ints, optional): Axis or axes to reduce along, defaulting to None,\n"       //
    "    which reduces all elements.\n"                                                                  //
    "  keepdims (bool, optional): Keep the reduced axis as a size-1 dimension. Default False.\n"         //
    "  out (tuple of Tensors, optional): Pre-allocated min, argmin, max and argmax outputs.\n"           //
    "  dtype (str or scalar type, optional): Input dtype to read the tensor as, overriding its own.\n\n" //
    "Returns:\n"                                                                                         //
    "  (min_val, min_index, max_val, max_index) when axis is None, or None if all are NaN;\n"            //
    "    `out` if given.\n"                                                                              //
    "  Four Tensors with per-slice extremes and uint64 indices within each slice when axis is\n"         //
    "    given; an all-NaN slice reports 2**64 - 1 as both indices.\n\n"                                 //
    "On a GPU, the tensor is C-contiguous and reduced whole, into `out=` of four 0-D Tensors\n"          //
    "there, where an all-NaN input reports 2**64 - 1 as both indices.";

PyObject *Tensor_minmax(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    Tensor *t = (Tensor *)self;
    reduce_args_t parsed;
    if (parse_reduce_options(args, nargs, kwnames, &parsed) < 0) return NULL;
    nk_tensor_view_t view = {t->dtype, t->rank, t->shape, t->strides, t->data};
    Py_ssize_t shape[NUMKONG_TENSOR_MAX_RANK];
    if (!reduce_view_as_dtype(&view, parsed.dtype_override, shape)) return NULL;
    nk_dtype_t const value_dtype = nk_reduce_minmax_value_dtype(view.dtype);
    nk_dtype_t const out_dtypes[4] = {value_dtype, nk_u64_k, value_dtype, nk_u64_k};
    int const on_gpu = reduce_dispatch_device(self, &parsed, "minmax");
    if (on_gpu) return on_gpu < 0 ? NULL : reduce_on_gpu(t, &view, &parsed, nk_kernel_reduce_minmax_k, out_dtypes, 4);
    if (normalize_axes(&parsed, t->rank) < 0) return NULL;
    if (!parsed.axis_count && !parsed.out_count)
        return impl_minmax_from_view(&view, parsed.capabilities, parsed.stream.handle);
    return reduce_axis_dispatch(&view, &parsed, out_dtypes, 4, minmax_slice);
}

static int sum_slice(nk_tensor_view_t const *slice, reduce_args_t const *parsed, nk_scalar_buffer_t *out) {
    nk_scalar_buffer_t sumsq_buf;
    nk_dtype_t sum_dtype, sumsq_dtype;
    return impl_reduce_moments(slice, parsed->capabilities, parsed->stream.handle, out, &sum_dtype, &sumsq_buf,
                               &sumsq_dtype);
}

static int min_slice(nk_tensor_view_t const *slice, reduce_args_t const *parsed, nk_scalar_buffer_t *out) {
    nk_scalar_buffer_t max_val;
    nk_dtype_t min_dtype, max_dtype;
    size_t min_idx, max_idx;
    return impl_reduce_minmax(slice, parsed->capabilities, parsed->stream.handle, out, &min_dtype, &min_idx, &max_val,
                              &max_dtype, &max_idx);
}

static int max_slice(nk_tensor_view_t const *slice, reduce_args_t const *parsed, nk_scalar_buffer_t *out) {
    nk_scalar_buffer_t min_val;
    nk_dtype_t min_dtype, max_dtype;
    size_t min_idx, max_idx;
    return impl_reduce_minmax(slice, parsed->capabilities, parsed->stream.handle, &min_val, &min_dtype, &min_idx, out,
                              &max_dtype, &max_idx);
}

static int argmin_slice(nk_tensor_view_t const *slice, reduce_args_t const *parsed, nk_scalar_buffer_t *out) {
    nk_scalar_buffer_t min_val, max_val;
    nk_dtype_t min_dtype, max_dtype;
    size_t min_idx, max_idx;
    int const result = impl_reduce_minmax(slice, parsed->capabilities, parsed->stream.handle, &min_val, &min_dtype,
                                          &min_idx, &max_val, &max_dtype, &max_idx);
    out->i64 = (nk_i64_t)min_idx;
    return result;
}

static int argmax_slice(nk_tensor_view_t const *slice, reduce_args_t const *parsed, nk_scalar_buffer_t *out) {
    nk_scalar_buffer_t min_val, max_val;
    nk_dtype_t min_dtype, max_dtype;
    size_t min_idx, max_idx;
    int const result = impl_reduce_minmax(slice, parsed->capabilities, parsed->stream.handle, &min_val, &min_dtype,
                                          &min_idx, &max_val, &max_dtype, &max_idx);
    out->i64 = (nk_i64_t)max_idx;
    return result;
}

static int norm_slice(nk_tensor_view_t const *slice, reduce_args_t const *parsed, nk_scalar_buffer_t *out) {
    nk_scalar_buffer_t sum_buf, sumsq_buf;
    nk_dtype_t sum_dtype, sumsq_dtype;
    int const result = impl_reduce_moments(slice, parsed->capabilities, parsed->stream.handle, &sum_buf, &sum_dtype,
                                           &sumsq_buf, &sumsq_dtype);
    nk_unused_(nk_scalar_buffer_cast(&sumsq_buf, sumsq_dtype, out, nk_f64_k));
    out->f64 = nk_f64_sqrt_best(out->f64, parsed->capabilities);
    return result;
}

char const doc_method_sum[] =                                                                            //
    "sum($self, /, axis=None, *, keepdims=False, out=None, dtype=None, capabilities=None, "              //
    "stream=None)\n--\n\n"                                                                               //
    "Return the sum of all elements, or per-slice sums along one or more axes.\n\n"                      //
    "Args:\n"                                                                                            //
    "  axis (int or tuple of ints, optional): Axis or axes to reduce along, defaulting to None,\n"       //
    "    which reduces all elements.\n"                                                                  //
    "  keepdims (bool, optional): Keep the reduced axis as a size-1 dimension. Default False.\n"         //
    "  out (Tensor, optional): Pre-allocated output tensor for the result.\n"                            //
    "  dtype (str or scalar type, optional): Input dtype to read the tensor as, overriding its own.\n\n" //
    "Returns:\n"                                                                                         //
    "  Scalar sum when axis is None; `out` if given.\n"                                                  //
    "  Tensor of per-slice sums when axis is given.";

static PyObject *Tensor_sum(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    Tensor *tensor = (Tensor *)self;
    nk_tensor_view_t view = {tensor->dtype, tensor->rank, tensor->shape, tensor->strides, tensor->data};
    reduce_args_t parsed;
    if (!tensor_on_host(tensor) || parse_reduce_kwargs(args, nargs, kwnames, view.rank, &parsed) < 0) return NULL;
    Py_ssize_t shape[NUMKONG_TENSOR_MAX_RANK];
    if (!reduce_view_as_dtype(&view, parsed.dtype_override, shape)) return NULL;
    if (!parsed.axis_count && !parsed.out_count) {
        nk_scalar_buffer_t sum_buf, sumsq_buf;
        nk_dtype_t sum_dtype, sumsq_dtype;
        if (impl_reduce_moments(&view, parsed.capabilities, parsed.stream.handle, &sum_buf, &sum_dtype, &sumsq_buf,
                                &sumsq_dtype) < 0)
            return NULL;
        return nk_scalar_buffer_to_py_number(&sum_buf, sum_dtype);
    }
    nk_dtype_t const out_dtype = nk_reduce_moments_sum_dtype(view.dtype);
    return reduce_axis_dispatch(&view, &parsed, &out_dtype, 1, sum_slice);
}

char const doc_method_norm[] =                                                                           //
    "norm($self, /, axis=None, *, keepdims=False, out=None, dtype=None, capabilities=None, "             //
    "stream=None)\n--\n\n"                                                                               //
    "Return the L2 norm, or per-slice norms along one or more axes.\n\n"                                 //
    "Args:\n"                                                                                            //
    "  axis (int or tuple of ints, optional): Axis or axes to reduce along, defaulting to None,\n"       //
    "    which reduces all elements.\n"                                                                  //
    "  keepdims (bool, optional): Keep the reduced axis as a size-1 dimension. Default False.\n"         //
    "  out (Tensor, optional): Pre-allocated output tensor for the result.\n"                            //
    "  dtype (str or scalar type, optional): Input dtype to read the tensor as, overriding its own.\n\n" //
    "Returns:\n"                                                                                         //
    "  Scalar L2 norm when axis is None; `out` if given.\n"                                              //
    "  Tensor of per-slice norms when axis is given.";

static PyObject *Tensor_norm(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    Tensor *tensor = (Tensor *)self;
    nk_tensor_view_t view = {tensor->dtype, tensor->rank, tensor->shape, tensor->strides, tensor->data};
    reduce_args_t parsed;
    if (!tensor_on_host(tensor) || parse_reduce_kwargs(args, nargs, kwnames, view.rank, &parsed) < 0) return NULL;
    Py_ssize_t shape[NUMKONG_TENSOR_MAX_RANK];
    if (!reduce_view_as_dtype(&view, parsed.dtype_override, shape)) return NULL;
    if (!parsed.axis_count && !parsed.out_count) {
        nk_scalar_buffer_t sum_buf, sumsq_buf;
        nk_dtype_t sum_dtype, sumsq_dtype;
        if (impl_reduce_moments(&view, parsed.capabilities, parsed.stream.handle, &sum_buf, &sum_dtype, &sumsq_buf,
                                &sumsq_dtype) < 0)
            return NULL;
        nk_unused_(nk_scalar_buffer_cast(&sumsq_buf, sumsq_dtype, &sumsq_buf, nk_f64_k));
        return PyFloat_FromDouble(nk_f64_sqrt_best(sumsq_buf.f64, parsed.capabilities));
    }
    nk_dtype_t const out_dtype = nk_f64_k;
    return reduce_axis_dispatch(&view, &parsed, &out_dtype, 1, norm_slice);
}

char const doc_method_min[] =                                                                            //
    "min($self, /, axis=None, *, keepdims=False, out=None, dtype=None, capabilities=None, "              //
    "stream=None)\n--\n\n"                                                                               //
    "Return the minimum element, or per-slice minimums along one or more axes.\n\n"                      //
    "Args:\n"                                                                                            //
    "  axis (int or tuple of ints, optional): Axis or axes to reduce along, defaulting to None,\n"       //
    "    which reduces all elements.\n"                                                                  //
    "  keepdims (bool, optional): Keep the reduced axis as a size-1 dimension. Default False.\n"         //
    "  out (Tensor, optional): Pre-allocated output tensor for the result.\n"                            //
    "  dtype (str or scalar type, optional): Input dtype to read the tensor as, overriding its own.\n\n" //
    "Returns:\n"                                                                                         //
    "  Scalar minimum when axis is None; None if all elements are NaN; `out` if given.\n"                //
    "  Tensor of per-slice minimums when axis is given.";

static PyObject *Tensor_min(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    Tensor *tensor = (Tensor *)self;
    nk_tensor_view_t view = {tensor->dtype, tensor->rank, tensor->shape, tensor->strides, tensor->data};
    reduce_args_t parsed;
    if (!tensor_on_host(tensor) || parse_reduce_kwargs(args, nargs, kwnames, view.rank, &parsed) < 0) return NULL;
    Py_ssize_t shape[NUMKONG_TENSOR_MAX_RANK];
    if (!reduce_view_as_dtype(&view, parsed.dtype_override, shape)) return NULL;
    if (!parsed.axis_count && !parsed.out_count) {
        nk_scalar_buffer_t min_buf, max_buf;
        nk_dtype_t min_dtype, max_dtype;
        size_t min_idx, max_idx;
        if (impl_reduce_minmax(&view, parsed.capabilities, parsed.stream.handle, &min_buf, &min_dtype, &min_idx,
                               &max_buf, &max_dtype, &max_idx) < 0)
            return NULL;
        if (min_idx == NUMKONG_SIZE_MAX) Py_RETURN_NONE;
        return nk_scalar_buffer_to_py_number(&min_buf, min_dtype);
    }
    nk_dtype_t const out_dtype = nk_reduce_minmax_value_dtype(view.dtype);
    return reduce_axis_dispatch(&view, &parsed, &out_dtype, 1, min_slice);
}

char const doc_method_max[] =                                                                            //
    "max($self, /, axis=None, *, keepdims=False, out=None, dtype=None, capabilities=None, "              //
    "stream=None)\n--\n\n"                                                                               //
    "Return the maximum element, or per-slice maximums along one or more axes.\n\n"                      //
    "Args:\n"                                                                                            //
    "  axis (int or tuple of ints, optional): Axis or axes to reduce along, defaulting to None,\n"       //
    "    which reduces all elements.\n"                                                                  //
    "  keepdims (bool, optional): Keep the reduced axis as a size-1 dimension. Default False.\n"         //
    "  out (Tensor, optional): Pre-allocated output tensor for the result.\n"                            //
    "  dtype (str or scalar type, optional): Input dtype to read the tensor as, overriding its own.\n\n" //
    "Returns:\n"                                                                                         //
    "  Scalar maximum when axis is None; None if all elements are NaN; `out` if given.\n"                //
    "  Tensor of per-slice maximums when axis is given.";

static PyObject *Tensor_max(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    Tensor *tensor = (Tensor *)self;
    nk_tensor_view_t view = {tensor->dtype, tensor->rank, tensor->shape, tensor->strides, tensor->data};
    reduce_args_t parsed;
    if (!tensor_on_host(tensor) || parse_reduce_kwargs(args, nargs, kwnames, view.rank, &parsed) < 0) return NULL;
    Py_ssize_t shape[NUMKONG_TENSOR_MAX_RANK];
    if (!reduce_view_as_dtype(&view, parsed.dtype_override, shape)) return NULL;
    if (!parsed.axis_count && !parsed.out_count) {
        nk_scalar_buffer_t min_buf, max_buf;
        nk_dtype_t min_dtype, max_dtype;
        size_t min_idx, max_idx;
        if (impl_reduce_minmax(&view, parsed.capabilities, parsed.stream.handle, &min_buf, &min_dtype, &min_idx,
                               &max_buf, &max_dtype, &max_idx) < 0)
            return NULL;
        if (max_idx == NUMKONG_SIZE_MAX) Py_RETURN_NONE;
        return nk_scalar_buffer_to_py_number(&max_buf, max_dtype);
    }
    nk_dtype_t const out_dtype = nk_reduce_minmax_value_dtype(view.dtype);
    return reduce_axis_dispatch(&view, &parsed, &out_dtype, 1, max_slice);
}

char const doc_method_argmin[] =                                                                         //
    "argmin($self, /, axis=None, *, keepdims=False, out=None, dtype=None, capabilities=None, "           //
    "stream=None)\n--\n\n"                                                                               //
    "Return the index of the minimum element, or per-slice indices along an axis.\n\n"                   //
    "Args:\n"                                                                                            //
    "  axis (int, optional): Axis to reduce along, defaulting to None, which reduces all elements.\n"    //
    "  keepdims (bool, optional): Keep the reduced axis as a size-1 dimension. Default False.\n"         //
    "  out (Tensor, optional): Pre-allocated output tensor for the result.\n"                            //
    "  dtype (str or scalar type, optional): Input dtype to read the tensor as, overriding its own.\n\n" //
    "Returns:\n"                                                                                         //
    "  Integer index when axis is None; None if all elements are NaN; `out` if given.\n"                 //
    "  Tensor of per-slice indices when axis is given.";

static PyObject *Tensor_argmin(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    Tensor *tensor = (Tensor *)self;
    nk_tensor_view_t view = {tensor->dtype, tensor->rank, tensor->shape, tensor->strides, tensor->data};
    reduce_args_t parsed;
    if (!tensor_on_host(tensor) || parse_reduce_kwargs(args, nargs, kwnames, view.rank, &parsed) < 0) return NULL;
    Py_ssize_t shape[NUMKONG_TENSOR_MAX_RANK];
    if (!reduce_view_as_dtype(&view, parsed.dtype_override, shape)) return NULL;
    if (parsed.axis_count > 1) return (PyErr_SetString(PyExc_TypeError, "argmin does not support tuple axis"), NULL);
    if (!parsed.axis_count && !parsed.out_count) {
        nk_scalar_buffer_t min_buf, max_buf;
        nk_dtype_t min_dtype, max_dtype;
        size_t min_idx, max_idx;
        if (impl_reduce_minmax(&view, parsed.capabilities, parsed.stream.handle, &min_buf, &min_dtype, &min_idx,
                               &max_buf, &max_dtype, &max_idx) < 0)
            return NULL;
        if (min_idx == NUMKONG_SIZE_MAX) Py_RETURN_NONE;
        return PyLong_FromSsize_t((Py_ssize_t)min_idx);
    }
    nk_dtype_t const out_dtype = nk_i64_k;
    return reduce_axis_dispatch(&view, &parsed, &out_dtype, 1, argmin_slice);
}

char const doc_method_argmax[] =                                                                         //
    "argmax($self, /, axis=None, *, keepdims=False, out=None, dtype=None, capabilities=None, "           //
    "stream=None)\n--\n\n"                                                                               //
    "Return the index of the maximum element, or per-slice indices along an axis.\n\n"                   //
    "Args:\n"                                                                                            //
    "  axis (int, optional): Axis to reduce along, defaulting to None, which reduces all elements.\n"    //
    "  keepdims (bool, optional): Keep the reduced axis as a size-1 dimension. Default False.\n"         //
    "  out (Tensor, optional): Pre-allocated output tensor for the result.\n"                            //
    "  dtype (str or scalar type, optional): Input dtype to read the tensor as, overriding its own.\n\n" //
    "Returns:\n"                                                                                         //
    "  Integer index when axis is None; None if all elements are NaN; `out` if given.\n"                 //
    "  Tensor of per-slice indices when axis is given.";

static PyObject *Tensor_argmax(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    Tensor *tensor = (Tensor *)self;
    nk_tensor_view_t view = {tensor->dtype, tensor->rank, tensor->shape, tensor->strides, tensor->data};
    reduce_args_t parsed;
    if (!tensor_on_host(tensor) || parse_reduce_kwargs(args, nargs, kwnames, view.rank, &parsed) < 0) return NULL;
    Py_ssize_t shape[NUMKONG_TENSOR_MAX_RANK];
    if (!reduce_view_as_dtype(&view, parsed.dtype_override, shape)) return NULL;
    if (parsed.axis_count > 1) return (PyErr_SetString(PyExc_TypeError, "argmax does not support tuple axis"), NULL);
    if (!parsed.axis_count && !parsed.out_count) {
        nk_scalar_buffer_t min_buf, max_buf;
        nk_dtype_t min_dtype, max_dtype;
        size_t min_idx, max_idx;
        if (impl_reduce_minmax(&view, parsed.capabilities, parsed.stream.handle, &min_buf, &min_dtype, &min_idx,
                               &max_buf, &max_dtype, &max_idx) < 0)
            return NULL;
        if (max_idx == NUMKONG_SIZE_MAX) Py_RETURN_NONE;
        return PyLong_FromSsize_t((Py_ssize_t)max_idx);
    }
    nk_dtype_t const out_dtype = nk_i64_k;
    return reduce_axis_dispatch(&view, &parsed, &out_dtype, 1, argmax_slice);
}

void const *block_scaled_source(nk_dtype_t dtype, void const *elements, void const *scales,
                                nk_f32_t const *tensor_scale, block_scaled_reference_t *storage) {
    switch (dtype) {
    case nk_nvfp4_k:
        storage->nvfp4_source = (nk_nvfp4_cref_t) {(nk_e2m1x2_t const *)elements, (nk_ue4m3_t const *)scales,
                                                   tensor_scale};
        return &storage->nvfp4_source;
    case nk_mxfp4_k:
        storage->mxfp4_source = (nk_mxfp4_cref_t) {(nk_e2m1x2_t const *)elements, (nk_ue8m0_t const *)scales};
        return &storage->mxfp4_source;
    case nk_mxfp6e2m3_k:
        storage->mxfp6e2m3_source = (nk_mxfp6e2m3_cref_t) {(nk_e2m3_t const *)elements, (nk_ue8m0_t const *)scales};
        return &storage->mxfp6e2m3_source;
    case nk_mxfp6e3m2_k:
        storage->mxfp6e3m2_source = (nk_mxfp6e3m2_cref_t) {(nk_e3m2_t const *)elements, (nk_ue8m0_t const *)scales};
        return &storage->mxfp6e3m2_source;
    case nk_mxfp8e4m3_k:
        storage->mxfp8e4m3_source = (nk_mxfp8e4m3_cref_t) {(nk_e4m3_t const *)elements, (nk_ue8m0_t const *)scales};
        return &storage->mxfp8e4m3_source;
    case nk_mxfp8e5m2_k:
        storage->mxfp8e5m2_source = (nk_mxfp8e5m2_cref_t) {(nk_e5m2_t const *)elements, (nk_ue8m0_t const *)scales};
        return &storage->mxfp8e5m2_source;
    case nk_mxint8_k:
        storage->mxint8_source = (nk_mxint8_cref_t) {(nk_i8_t const *)elements, (nk_ue8m0_t const *)scales};
        return &storage->mxint8_source;
    default: return NULL;
    }
}

/** The @c nk_<format>_ref_t of @p dtype over @p elements and @p scales, built in @p storage. */
static void *block_scaled_target_(nk_dtype_t dtype, void *elements, void *scales, nk_f32_t *tensor_scale,
                                  block_scaled_reference_t *storage) {
    switch (dtype) {
    case nk_nvfp4_k:
        storage->nvfp4_target = (nk_nvfp4_ref_t) {(nk_e2m1x2_t *)elements, (nk_ue4m3_t *)scales, tensor_scale};
        return &storage->nvfp4_target;
    case nk_mxfp4_k:
        storage->mxfp4_target = (nk_mxfp4_ref_t) {(nk_e2m1x2_t *)elements, (nk_ue8m0_t *)scales};
        return &storage->mxfp4_target;
    case nk_mxfp6e2m3_k:
        storage->mxfp6e2m3_target = (nk_mxfp6e2m3_ref_t) {(nk_e2m3_t *)elements, (nk_ue8m0_t *)scales};
        return &storage->mxfp6e2m3_target;
    case nk_mxfp6e3m2_k:
        storage->mxfp6e3m2_target = (nk_mxfp6e3m2_ref_t) {(nk_e3m2_t *)elements, (nk_ue8m0_t *)scales};
        return &storage->mxfp6e3m2_target;
    case nk_mxfp8e4m3_k:
        storage->mxfp8e4m3_target = (nk_mxfp8e4m3_ref_t) {(nk_e4m3_t *)elements, (nk_ue8m0_t *)scales};
        return &storage->mxfp8e4m3_target;
    case nk_mxfp8e5m2_k:
        storage->mxfp8e5m2_target = (nk_mxfp8e5m2_ref_t) {(nk_e5m2_t *)elements, (nk_ue8m0_t *)scales};
        return &storage->mxfp8e5m2_target;
    case nk_mxint8_k:
        storage->mxint8_target = (nk_mxint8_ref_t) {(nk_i8_t *)elements, (nk_ue8m0_t *)scales};
        return &storage->mxint8_target;
    default: return NULL;
    }
}

/**
 *  @brief Build a @c BlockScaledTensor by quantizing a dense tensor into @p target_dtype.
 *
 *  The dense source is linearized into a contiguous f32 staging buffer — quantization is on the
 *  last axis, the last dim must be a multiple of the format's block size. The element and scale
 *  buffers are sized via @c nk_block_scaled_elements_size and @c nk_block_scaled_scales_size,
 *  allocated as child Tensors, and filled by a single @c nk_cast_best call over the flattened
 *  element count — blocks never span rows because the last dim is block-aligned.
 *
 *  For NVFP4, `tensor_scale_dtype == f32`, the per-tensor scale is auto-derived by handing the
 *  kernel a zero-initialised @c tensor_scale and reading the result back into `.tensor_scale`.
 *  The MX family carries no per-tensor scale, `.tensor_scale is None`.
 */
static PyObject *Tensor_encode_block_scaled(Tensor *tensor, nk_dtype_t target_dtype) {
    nk_block_scaled_format_t to_format = nk_block_scaled_format_of_dtype(target_dtype);
    size_t block_size = to_format.block_size;

    if (tensor->rank == 0) {
        PyErr_SetString(PyExc_ValueError, "cannot block-quantize a 0-dimensional tensor");
        return NULL;
    }

    Py_ssize_t last_dim = tensor->shape[tensor->rank - 1];
    if (block_size == 0 || (size_t)last_dim % block_size != 0) {
        PyErr_Format(PyExc_ValueError, "last dimension %zd must be a multiple of block size %zu for '%s'", last_dim,
                     block_size, nk_dtype_python_name(target_dtype));
        return NULL;
    }

    size_t total = 1;
    for (size_t i = 0; i < tensor->rank; i++) total *= (size_t)tensor->shape[i];

    // Linearize the (possibly strided) source into a contiguous f32 staging buffer.
    nk_byte_t *staging = ensure_contiguous_buffer(tensor->data, tensor->dtype, nk_f32_k, tensor->rank, tensor->shape,
                                                  tensor->strides, total);
    if (!staging) return NULL;

    // Child tensor shapes: elements keep the dense shape, scales count blocks along the last axis.
    Py_ssize_t scales_shape[NUMKONG_TENSOR_MAX_RANK];
    for (size_t i = 0; i + 1 < tensor->rank; i++) scales_shape[i] = tensor->shape[i];
    scales_shape[tensor->rank - 1] = (Py_ssize_t)nk_block_scaled_scales_size((nk_size_t)last_dim, to_format);

    Tensor *elements = Tensor_new(to_format.element_dtype, tensor->rank, tensor->shape);
    Tensor *block_scales = Tensor_new(to_format.scale_dtype, tensor->rank, scales_shape);
    BlockScaledTensor *result = elements && block_scales ? PyObject_New(BlockScaledTensor, BlockScaledTensorType)
                                                         : NULL;
    if (!result) {
        Py_XDECREF((PyObject *)elements);
        Py_XDECREF((PyObject *)block_scales);
        if (staging != tensor->data) PyMem_Free(staging);
        return NULL;
    }

    int has_tensor_scale = (to_format.tensor_scale_dtype == nk_f32_k);
    nk_f32_t to_tensor_scale = 0.0f; // zero → kernel derives the per-tensor scale (NVFP4)
    block_scaled_reference_t to_storage;
    void *to_operand = block_scaled_target_(target_dtype, elements->data, block_scales->data,
                                            has_tensor_scale ? &to_tensor_scale : NULL, &to_storage);

    PyThreadState *gil = PyEval_SaveThread();
    nk_status_t const status = nk_cast_best(staging, nk_f32_k, to_operand, target_dtype, (nk_size_t)total,
                                            nk_cap_cpus_k, NULL);
    PyEval_RestoreThread(gil);

    if (staging != tensor->data) PyMem_Free(staging);

    result->elements = elements;
    result->block_scales = block_scales;
    if (!check_status(status)) {
        Py_DECREF(result);
        return NULL;
    }
    result->dtype = target_dtype;
    result->tensor_scale = has_tensor_scale ? to_tensor_scale : 1.0f;
    result->has_tensor_scale = has_tensor_scale;
    return (PyObject *)result;
}

char const doc_method_cast[] =                                                                        //
    "cast($self, dtype, /, *, out=None, capabilities=None, stream=None)\n--\n\n"                      //
    "Cast the tensor to a different dtype.\n\n"                                                       //
    "Args:\n"                                                                                         //
    "  dtype (str or scalar type): Target data type. Standard dtypes, such as 'float32' or 'bf16',\n" //
    "    return a Tensor; block-scaled dtypes ('nvfp4', 'mxfp4', 'mxfp8e4m3',\n"                      //
    "    ...) quantize along the last axis and return a BlockScaledTensor.\n"                         //
    "  out (Tensor, optional): Pre-allocated destination. When given, conversion writes\n"            //
    "    into it with no allocation; must match the target dtype and source shape.\n"                 //
    "    Unsupported for block-scaled targets; returns `out`.\n"                                      //
    "  capabilities (Capability, optional): A GPU mask, like\n"                                       //
    "    nk.capabilities_enabled_cuda(0), casts on that GPU into the required out=, as does a\n"      //
    "    CUDA or ROCm tensor from from_dlpack(); both the tensor and `out` must be C-contiguous\n"    //
    "    in memory the device reaches. The call returns before the cast finishes.\n"                  //
    "  stream (Stream, optional): The GPU stream to queue on, or a Stream.cpu(),\n"                   //
    "    which runs on one thread whatever its count.\n\n"                                            //
    "Returns:\n"                                                                                      //
    "  Tensor or BlockScaledTensor: Converted result, or `out` when provided.";

PyObject *Tensor_cast(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    Tensor *tensor = (Tensor *)self;

    PyObject *dtype_arg = NULL;
    PyObject *out_obj = NULL;
    nk_capability_t capabilities = nk_cap_cpus_k;
    nk_stream_or_threads_t stream = {NULL, 0};

    Py_ssize_t nkw = kwnames ? PyTuple_Size(kwnames) : 0;
    if (nargs != 1) {
        PyErr_SetString(PyExc_TypeError, "cast(dtype, /, *, out=None) requires exactly one positional argument");
        return NULL;
    }
    dtype_arg = args[0];
    for (Py_ssize_t i = 0; i < nkw; i++) {
        PyObject *name = PyTuple_GetItem(kwnames, i);
        if (PyUnicode_CompareWithASCIIString(name, "out") == 0) out_obj = args[nargs + i];
        else if (!parse_dispatch_keyword(name, args[nargs + i], &capabilities, &stream)) return NULL;
    }
    int const on_gpu = dispatch_device(&self, 1, out_obj, "cast", &capabilities, &stream);
    if (on_gpu < 0 || (!on_gpu && !tensor_on_host(tensor))) return NULL;

    // Parse target dtype from argument
    nk_dtype_t target_dtype = nk_py_dtype_from_object(dtype_arg);
    if (target_dtype == nk_dtype_unknown_k) return NULL;

    // Cast into a caller-provided buffer — the allocation-free path.
    if (out_obj && out_obj != Py_None) {
        if (nk_dtype_is_block_scaled(target_dtype)) {
            PyErr_SetString(PyExc_TypeError, "cast(out=...) does not support block-scaled target dtypes");
            return NULL;
        }
        nk_byte_t *out_data = validate_out_buffer(tensor, out_obj, target_dtype, tensor->rank, tensor->shape, on_gpu);
        if (!out_data) return NULL;
        Py_ssize_t out_total = 1;
        for (size_t i = 0; i < tensor->rank; i++) out_total *= tensor->shape[i];
        // One launch casts the whole buffer, which strides would split into many
        if (on_gpu) {
            if (!tensor_is_c_contig(tensor)) {
                PyErr_SetString(PyExc_ValueError, "cast on a GPU needs a C-contiguous tensor");
                return NULL;
            }
            if (!check_status(nk_cast_best(tensor->data, tensor->dtype, out_data, target_dtype, (nk_size_t)out_total,
                                           capabilities, stream.handle)))
                return NULL;
            return Py_NewRef(out_obj);
        }
        linearize_cast_into(tensor->data, tensor->dtype, out_data, target_dtype, tensor->rank, tensor->shape,
                            tensor->strides, (size_t)out_total);
        Py_INCREF(out_obj);
        return out_obj;
    }

    // Block-scaled target → quantize into a BlockScaledTensor.
    if (nk_dtype_is_block_scaled(target_dtype)) return Tensor_encode_block_scaled(tensor, target_dtype);

    // Same dtype → return copy
    if (target_dtype == tensor->dtype) return Tensor_copy(self, NULL, 0, NULL);

    // Compute total elements
    Py_ssize_t total = 1;
    for (size_t i = 0; i < tensor->rank; i++) total *= tensor->shape[i];

    // Allocate result tensor
    Tensor *result = Tensor_new(target_dtype, tensor->rank, tensor->shape);
    if (!result) return NULL;

    linearize_cast_into(tensor->data, tensor->dtype, result->data, target_dtype, tensor->rank, tensor->shape,
                        tensor->strides, (size_t)total);
    return (PyObject *)result;
}

char const doc_cast[] =                                                                   //
    "cast($module, a, dtype, /, *, out=None, capabilities=None, stream=None)\n--\n\n"     //
    "Cast an N-D buffer to `dtype` without first copying it into a Tensor.\n\n"           //
    "Args:\n"                                                                             //
    "  a: Input buffer with arbitrary rank and strides, C-contiguous on a GPU.\n"         //
    "  dtype: Target NumKong dtype name.\n"                                               //
    "  out: Optional writable C-contiguous output buffer with the exact input shape\n"    //
    "    and requested dtype. It must not overlap `a`, and a GPU needs it.\n"             //
    "  stream (Stream, optional): The GPU stream to queue on, or a Stream.cpu(), which\n" //
    "    runs on one thread whatever its count.\n\n"                                      //
    "Returns:\n"                                                                          //
    "  Tensor: A new tensor with the input shape and requested dtype, or `out` itself\n"  //
    "    when provided.\n\n"                                                              //
    "Notes:\n"                                                                            //
    "  Unlike `Tensor(a).cast(dtype)`, the input is never staged through a Tensor.\n"     //
    "  Narrower floating formats round ties to even. Float-to-integer casts round\n"      //
    "  ties to even, saturate overflow and infinity, and map NaN to zero.";

PyObject *api_cast(PyObject *self, PyObject *const *args, Py_ssize_t const nargs, PyObject *kwnames) {
    nk_unused_(self);
    if (nargs != 2) {
        PyErr_SetString(PyExc_TypeError, "cast(a, dtype, /, *, out=None) requires exactly two positional arguments");
        return NULL;
    }

    PyObject *out_obj = NULL;
    nk_capability_t capabilities = nk_cap_cpus_k;
    nk_stream_or_threads_t stream = {NULL, 0};
    Py_ssize_t const keyword_count = kwnames ? PyTuple_Size(kwnames) : 0;
    for (Py_ssize_t i = 0; i < keyword_count; ++i) {
        PyObject *name = PyTuple_GetItem(kwnames, i);
        if (PyUnicode_CompareWithASCIIString(name, "out") == 0) out_obj = args[nargs + i];
        else if (!parse_dispatch_keyword(name, args[nargs + i], &capabilities, &stream)) return NULL;
    }
    if (out_obj == Py_None) out_obj = NULL;
    int const on_gpu = dispatch_device(args, 1, out_obj, "cast", &capabilities, &stream);
    if (on_gpu < 0) return NULL;

    PyObject *return_obj = NULL;
    Py_buffer input_buffer, out_buffer;
    nk_buffer_backing_t input_backing, out_backing;
    memset(&input_buffer, 0, sizeof(input_buffer));
    memset(&out_buffer, 0, sizeof(out_buffer));

    if (!nk_py_buffer_from_object(args[0], PyBUF_RECORDS_RO, on_gpu, &input_buffer, &input_backing)) return NULL;
    if (input_buffer.ndim > NUMKONG_TENSOR_MAX_RANK) {
        PyErr_Format(PyExc_ValueError, "Tensor rank %d exceeds maximum supported rank %d", input_buffer.ndim,
                     NUMKONG_TENSOR_MAX_RANK);
        goto cleanup;
    }

    nk_dtype_t const input_dtype = resolve_nk_dtype_in_py_buffer(&input_buffer);
    if (input_dtype == nk_dtype_unknown_k) {
        PyErr_Format(PyExc_TypeError, "Unsupported input dtype '%s'", input_buffer.format);
        goto cleanup;
    }
    nk_dtype_t const output_dtype = nk_py_dtype_from_object(args[1]);
    if (output_dtype == nk_dtype_unknown_k || !check_plain_dtype(output_dtype)) goto cleanup;

    nk_byte_t *result_data = NULL;
    if (!out_obj) {
        if (!nk_buffer_logical_shape(&input_buffer, input_dtype, &input_backing)) goto cleanup;
        Tensor *result = Tensor_new(output_dtype, (size_t)input_buffer.ndim, input_buffer.shape);
        if (!result) goto cleanup;
        return_obj = (PyObject *)result;
        result_data = result->data;
    }
    else {
        if (!nk_py_buffer_from_object(out_obj, PyBUF_RECORDS, on_gpu, &out_buffer, &out_backing)) goto cleanup;
        result_data = validate_out_py_buffer(&out_buffer, &input_buffer, output_dtype);
        if (!result_data) goto cleanup;
        if (!nk_buffer_logical_shape(&input_buffer, input_dtype, &input_backing) ||
            !nk_buffer_logical_shape(&out_buffer, output_dtype, &out_backing) ||
            !buffers_shapes_match(&input_buffer, &out_buffer))
            goto cleanup;
        return_obj = out_obj;
        Py_INCREF(out_obj);
    }

    size_t total_elements = 1;
    for (int dim = 0; dim < input_buffer.ndim; ++dim) total_elements *= (size_t)input_buffer.shape[dim];

    // One launch casts the whole buffer, which strides would split into many
    if (on_gpu) {
        if (!PyBuffer_IsContiguous(&input_buffer, 'C'))
            PyErr_SetString(PyExc_ValueError, "cast on a GPU needs a C-contiguous input");
        else
            check_status(nk_cast_best(input_buffer.buf, input_dtype, result_data, output_dtype,
                                      (nk_size_t)total_elements, capabilities, stream.handle));
        if (PyErr_Occurred()) Py_CLEAR(return_obj);
        goto cleanup;
    }
    PyThreadState *gil = PyEval_SaveThread();
    linearize_cast_into(input_buffer.buf, input_dtype, result_data, output_dtype, (size_t)input_buffer.ndim,
                        input_buffer.shape, input_buffer.strides, total_elements);
    PyEval_RestoreThread(gil);

cleanup:
    PyBuffer_Release(&input_buffer);
    PyBuffer_Release(&out_buffer);
    return return_obj;
}

char const doc_method___array__[] =                                                       //
    "__array__($self, /, dtype=None, *, copy=None)\n--\n\n"                               //
    "Convert to a NumPy array.\n\n"                                                       //
    "Args:\n"                                                                             //
    "  dtype (str, optional): Desired NumPy dtype, defaulting to None, which preserves\n" //
    "    the original.\n"                                                                 //
    "  copy (bool, optional): Accepted and ignored.\n\n"                                  //
    "Returns:\n"                                                                          //
    "  numpy.ndarray: Array sharing data when possible.";

static PyObject *Tensor___array__(PyObject *self_obj, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    PyObject *dtype_arg = NULL;

    Py_ssize_t nkw = kwnames ? PyTuple_Size(kwnames) : 0;
    if (nargs > 1 || nargs + nkw > 2) {
        PyErr_SetString(PyExc_TypeError, "__array__(dtype=None, copy=None)");
        return NULL;
    }
    if (nargs >= 1) dtype_arg = args[0];
    for (Py_ssize_t i = 0; i < nkw; i++) {
        PyObject *name = PyTuple_GetItem(kwnames, i);
        PyObject *value = args[nargs + i];
        if (PyUnicode_CompareWithASCIIString(name, "dtype") == 0) dtype_arg = value;
        else if (PyUnicode_CompareWithASCIIString(name, "copy") == 0) { /* ignored */ }
        else {
            PyErr_Format(PyExc_TypeError, "__array__() unexpected keyword: %S", name);
            return NULL;
        }
    }

    Tensor *self = (Tensor *)self_obj;
    if (!tensor_on_host(self)) return NULL;
    nk_dtype_conversion_info_t const *info = nk_dtype_conversion_info(self->dtype);
    if (!info) {
        PyErr_SetString(PyExc_TypeError, "Unknown dtype");
        return NULL;
    }
    // Reject exotic dtypes that NumPy can't represent natively
    char const *fmt = info->pybuffer_typestr;
    if (same_string(fmt, "e2m3") || same_string(fmt, "e3m2") ||       //
        same_string(fmt, "e4m3") || same_string(fmt, "e5m2") ||       //
        same_string(fmt, "bf16") || same_string(fmt, "bcomplex32") || //
        same_string(fmt, "Ze") || same_string(fmt, "i4") ||           //
        same_string(fmt, "u4") || same_string(fmt, "?")) {
        PyErr_Format(PyExc_TypeError,
                     "Cannot convert NumKong tensor of dtype '%s' to NumPy array. Use .cast('float32') first.",
                     info->name);
        return NULL;
    }

    // Cache numpy.asarray to avoid repeated import overhead
    static PyObject *cached_asarray = NULL;
    if (!cached_asarray) {
        PyObject *numpy = PyImport_ImportModule("numpy");
        if (!numpy) return NULL;
        cached_asarray = PyObject_GetAttrString(numpy, "asarray");
        Py_DECREF(numpy);
        if (!cached_asarray) return NULL;
    }

    PyObject *result;
    if (dtype_arg && dtype_arg != Py_None)
        result = PyObject_CallFunctionObjArgs(cached_asarray, self_obj, dtype_arg, NULL);
    else result = PyObject_CallFunctionObjArgs(cached_asarray, self_obj, NULL);
    return result;
}

static PyMethodDef Tensor_methods[] = {
    {"copy", (PyCFunction)Tensor_copy, METH_FASTCALL | METH_KEYWORDS, doc_method_copy},
    {"reshape", (PyCFunction)Tensor_reshape, METH_FASTCALL, doc_method_reshape},
    {"moments", (PyCFunction)Tensor_moments, METH_FASTCALL | METH_KEYWORDS, doc_method_moments},
    {"minmax", (PyCFunction)Tensor_minmax, METH_FASTCALL | METH_KEYWORDS, doc_method_minmax},
    {"sum", (PyCFunction)Tensor_sum, METH_FASTCALL | METH_KEYWORDS, doc_method_sum},
    {"norm", (PyCFunction)Tensor_norm, METH_FASTCALL | METH_KEYWORDS, doc_method_norm},
    {"min", (PyCFunction)Tensor_min, METH_FASTCALL | METH_KEYWORDS, doc_method_min},
    {"max", (PyCFunction)Tensor_max, METH_FASTCALL | METH_KEYWORDS, doc_method_max},
    {"argmin", (PyCFunction)Tensor_argmin, METH_FASTCALL | METH_KEYWORDS, doc_method_argmin},
    {"argmax", (PyCFunction)Tensor_argmax, METH_FASTCALL | METH_KEYWORDS, doc_method_argmax},
    {"cast", (PyCFunction)Tensor_cast, METH_FASTCALL | METH_KEYWORDS, doc_method_cast},
    {"flatten", (PyCFunction)Tensor_flatten, METH_FASTCALL | METH_KEYWORDS, doc_method_flatten},
    {"squeeze", (PyCFunction)Tensor_squeeze, METH_FASTCALL, doc_method_squeeze},
    {"resize", (PyCFunction)Tensor_resize, METH_FASTCALL, doc_method_resize},
    {"reserve", (PyCFunction)Tensor_reserve, METH_FASTCALL, doc_method_reserve},
    {"clear", Tensor_clear, METH_NOARGS, doc_method_clear},
    {"__array__", (PyCFunction)Tensor___array__, METH_FASTCALL | METH_KEYWORDS, doc_method___array__},
    {"__dlpack__", (PyCFunction)Tensor_dlpack, METH_FASTCALL | METH_KEYWORDS, doc_dlpack},
    {"__dlpack_device__", (PyCFunction)Tensor_dlpack_device, METH_NOARGS, doc_dlpack_device},
    {NULL, NULL, 0, NULL},
};

int tensor_export_buffer(Tensor *tensor, Py_buffer *view, int flags) {
    size_t const item_size = nk_dtype_bytes_per_value(tensor->dtype);
    int c_contig = tensor_is_c_contig(tensor);
    int f_contig = tensor_is_f_contig(tensor);

    if ((flags & PyBUF_C_CONTIGUOUS) == PyBUF_C_CONTIGUOUS && !c_contig) {
        PyErr_SetString(PyExc_BufferError, "buffer is not C-contiguous");
        view->obj = NULL;
        return -1;
    }
    if ((flags & PyBUF_F_CONTIGUOUS) == PyBUF_F_CONTIGUOUS && !f_contig) {
        PyErr_SetString(PyExc_BufferError, "buffer is not Fortran-contiguous");
        view->obj = NULL;
        return -1;
    }
    if ((flags & PyBUF_ANY_CONTIGUOUS) == PyBUF_ANY_CONTIGUOUS && !c_contig && !f_contig) {
        PyErr_SetString(PyExc_BufferError, "buffer is not contiguous");
        view->obj = NULL;
        return -1;
    }

    // A buffer addresses whole bytes, so a packed dtype exports its storage extents.
    Py_ssize_t *storage_shape = NULL;
    if (nk_dimensions_per_value(tensor->dtype) > 1) {
        storage_shape = PyMem_Malloc(tensor->rank * sizeof(Py_ssize_t));
        if (!storage_shape) {
            PyErr_NoMemory();
            view->obj = NULL;
            return -1;
        }
        for (size_t i = 0; i < tensor->rank; i++)
            storage_shape[i] = storage_extent(tensor->dtype, tensor->rank, tensor->shape, i);
    }
    Py_ssize_t const *exported_shape = storage_shape ? storage_shape : tensor->shape;

    size_t total_items = 1;
    for (size_t i = 0; i < tensor->rank; i++) total_items *= (size_t)exported_shape[i];

    view->obj = (PyObject *)tensor;
    view->len = item_size * total_items;
    view->readonly = 0;
    view->itemsize = (Py_ssize_t)item_size;

    if ((flags & PyBUF_FORMAT) == PyBUF_FORMAT) {
        // Exotic types that numpy can't represent via PEP 3118: emit a valid
        // unsigned-integer format whose item size matches nk_dtype_bytes_per_value.
        // Internal callers needing the real dtype should check isinstance(obj, Tensor)
        // and read .dtype directly.
        switch (tensor->dtype) {
        case nk_bf16_k: view->format = "H"; break;  // 2 bytes → uint16
        case nk_e4m3_k: view->format = "B"; break;  // 1 byte  → uint8
        case nk_e5m2_k: view->format = "B"; break;  // 1 byte  → uint8
        case nk_e2m3_k: view->format = "B"; break;  // 1 byte  → uint8
        case nk_e3m2_k: view->format = "B"; break;  // 1 byte  → uint8
        case nk_i4_k: view->format = "B"; break;    // 1 byte  → uint8
        case nk_u4_k: view->format = "B"; break;    // 1 byte  → uint8
        case nk_u1_k: view->format = "B"; break;    // 1 byte  → uint8
        case nk_bf16c_k: view->format = "I"; break; // 4 bytes → uint32
        case nk_f16c_k: view->format = "I"; break;  // 4 bytes → uint32
        default: view->format = (char *)nk_dtype_to_pybuffer_typestr(tensor->dtype); break;
        }
    }
    else view->format = NULL;

    if ((flags & PyBUF_ND) == PyBUF_ND) {
        view->ndim = tensor->rank;
        view->shape = tensor->rank > 0 ? (Py_ssize_t *)exported_shape : NULL;
    }
    else {
        view->ndim = 0;
        view->shape = NULL;
    }

    if ((flags & PyBUF_STRIDES) == PyBUF_STRIDES) view->strides = tensor->rank > 0 ? &tensor->strides[0] : NULL;
    else view->strides = NULL;

    view->suboffsets = NULL;
    view->internal = storage_shape;

    tensor_export_((PyObject *)tensor);
    view->buf = tensor->data;
    return 0;
}

static int Tensor_getbuffer(PyObject *export_from, Py_buffer *view, int flags) {
    if (tensor_on_host((Tensor *)export_from)) return tensor_export_buffer((Tensor *)export_from, view, flags);
    view->obj = NULL;
    return -1;
}

static void Tensor_releasebuffer(PyObject *export_from, Py_buffer *view) {
    PyMem_Free(view->internal);
    // `PyBuffer_Release` drops the reference itself
    Py_BEGIN_CRITICAL_SECTION(export_from);
    ((Tensor *)export_from)->exports--;
    Py_END_CRITICAL_SECTION();
}

static Py_ssize_t Tensor_length(PyObject *self) {
    Tensor *tensor = (Tensor *)self;
    if (tensor->rank == 0) {
        PyErr_SetString(PyExc_TypeError, "len() of 0-dimensional tensor");
        return -1;
    }
    return tensor->shape[0];
}

static int parse_slice(PyObject *slice, Py_ssize_t dim_size, Py_ssize_t *start, Py_ssize_t *stop, Py_ssize_t *step,
                       Py_ssize_t *slice_length) {
    if (PySlice_Unpack(slice, start, stop, step) < 0) return -1;
    *slice_length = PySlice_AdjustIndices(dim_size, start, stop, *step);
    return 0;
}

/** Whether @p dimension of @p tensor packs several logical dimensions per storage value. */
static int tensor_axis_is_packed(Tensor const *tensor, size_t dimension) {
    return dimension + 1 == tensor->rank && nk_dimensions_per_value(tensor->dtype) > 1;
}

/**
 *  @brief Byte offset and stride of a slice along @p dimension.
 *
 *  A packed last axis addresses whole storage values only, so it needs step 1 and bounds that are
 *  multiples of the values per byte. Returns 0 with a Python error otherwise.
 */
static int tensor_axis_slice(Tensor const *tensor, size_t dimension, Py_ssize_t start, Py_ssize_t step,
                             Py_ssize_t slice_length, Py_ssize_t *byte_offset, Py_ssize_t *stride) {
    if (!tensor_axis_is_packed(tensor, dimension)) {
        *byte_offset = start * tensor->strides[dimension];
        *stride = tensor->strides[dimension] * step;
        return 1;
    }
    Py_ssize_t const dimensions_per_value = (Py_ssize_t)nk_dimensions_per_value(tensor->dtype);
    if ((step != 1 && slice_length > 1) || start % dimensions_per_value != 0 ||
        slice_length % dimensions_per_value != 0) {
        PyErr_Format(PyExc_IndexError, "packed dtype '%s' slices its last axis in whole bytes of %zd with step 1",
                     nk_dtype_python_name(tensor->dtype), dimensions_per_value);
        return 0;
    }
    *byte_offset = (start / dimensions_per_value) * tensor->strides[dimension];
    *stride = tensor->strides[dimension];
    return 1;
}

/** Reads the element at @p byte_offset, position @p last_index along the last logical axis. */
static PyObject *tensor_read_element(Tensor *tensor, size_t byte_offset, Py_ssize_t last_index) {
    nk_size_t const dimensions_per_value = nk_dimensions_per_value(tensor->dtype);
    if (dimensions_per_value <= 1) return tensor_read_scalar(tensor, byte_offset);
    return tensor_read_packed_scalar(tensor, byte_offset, (size_t)last_index % dimensions_per_value);
}

/** Byte offset of logical position @p index along @p dimension. */
static Py_ssize_t tensor_axis_offset(Tensor const *tensor, size_t dimension, Py_ssize_t index) {
    if (!tensor_axis_is_packed(tensor, dimension)) return index * tensor->strides[dimension];
    return (index / (Py_ssize_t)nk_dimensions_per_value(tensor->dtype)) * tensor->strides[dimension];
}

static PyObject *Tensor_subscript(PyObject *self, PyObject *key) {
    Tensor *tensor = (Tensor *)self;

    if (tensor->rank == 0) {
        PyErr_SetString(PyExc_IndexError, "0-dimensional tensor cannot be indexed");
        return NULL;
    }

    // Single slice
    if (PySlice_Check(key)) {
        Py_ssize_t start, stop, step, slice_length;
        if (parse_slice(key, tensor->shape[0], &start, &stop, &step, &slice_length) < 0) return NULL;

        Py_ssize_t new_shape[NUMKONG_TENSOR_MAX_RANK];
        Py_ssize_t new_strides[NUMKONG_TENSOR_MAX_RANK];
        Py_ssize_t byte_offset;

        new_shape[0] = slice_length;
        if (!tensor_axis_slice(tensor, 0, start, step, slice_length, &byte_offset, &new_strides[0])) return NULL;

        for (size_t i = 1; i < tensor->rank; i++) {
            new_shape[i] = tensor->shape[i];
            new_strides[i] = tensor->strides[i];
        }

        return (PyObject *)Tensor_view(tensor, byte_offset, tensor->dtype, tensor->rank, new_shape, new_strides);
    }

    // Single integer
    if (PyLong_Check(key)) {
        Py_ssize_t idx = PyLong_AsSsize_t(key);
        if (idx == -1 && PyErr_Occurred()) return NULL;

        if (idx < 0) idx += tensor->shape[0];
        if (idx < 0 || idx >= tensor->shape[0]) {
            PyErr_SetString(PyExc_IndexError, "index out of bounds");
            return NULL;
        }

        if (tensor->rank == 1) return tensor_read_element(tensor, (size_t)tensor_axis_offset(tensor, 0, idx), idx);

        // Return a view with reduced rank
        return (PyObject *)Tensor_view(tensor, idx * tensor->strides[0], tensor->dtype, tensor->rank - 1,
                                       tensor->shape + 1, tensor->strides + 1);
    }

    // Tuple of indices/slices
    if (PyTuple_Check(key)) {
        Py_ssize_t ntuple = PyTuple_Size(key);
        if ((size_t)ntuple > tensor->rank) {
            PyErr_SetString(PyExc_IndexError, "too many indices for tensor");
            return NULL;
        }

        // Build the result view by processing each index element against its corresponding dimension
        Py_ssize_t new_shape[NUMKONG_TENSOR_MAX_RANK];
        Py_ssize_t new_strides[NUMKONG_TENSOR_MAX_RANK];
        Py_ssize_t view_offset = 0;
        size_t new_rank = 0;
        Py_ssize_t last_index = -1;

        // Track which source dimension each tuple element addresses
        size_t src_dim = 0;
        for (Py_ssize_t i = 0; i < ntuple; i++, src_dim++) {
            PyObject *idx = PyTuple_GetItem(key, i);

            if (PyLong_Check(idx)) {
                // Integer index: select one position, reduce rank
                Py_ssize_t index = PyLong_AsSsize_t(idx);
                if (index == -1 && PyErr_Occurred()) return NULL;
                if (index < 0) index += tensor->shape[src_dim];
                if (index < 0 || index >= tensor->shape[src_dim]) {
                    PyErr_SetString(PyExc_IndexError, "index out of bounds");
                    return NULL;
                }
                view_offset += tensor_axis_offset(tensor, src_dim, index);
                if (tensor_axis_is_packed(tensor, src_dim)) last_index = index;
                // Dimension is consumed, rank reduced
            }
            else if (PySlice_Check(idx)) {
                // Slice: select a range, keep dimension
                Py_ssize_t start, stop, step, slice_length, byte_offset;
                if (parse_slice(idx, tensor->shape[src_dim], &start, &stop, &step, &slice_length) < 0) return NULL;
                if (!tensor_axis_slice(tensor, src_dim, start, step, slice_length, &byte_offset,
                                       &new_strides[new_rank]))
                    return NULL;
                view_offset += byte_offset;
                new_shape[new_rank] = slice_length;
                new_rank++;
            }
            else {
                PyErr_SetString(PyExc_TypeError, "indices must be integers or slices");
                return NULL;
            }
        }

        // Copy remaining dimensions that weren't indexed
        for (size_t d = src_dim; d < tensor->rank; d++) {
            new_shape[new_rank] = tensor->shape[d];
            new_strides[new_rank] = tensor->strides[d];
            new_rank++;
        }

        // If all dims consumed by integer indices, return scalar
        if (new_rank == 0) return tensor_read_element(tensor, (size_t)view_offset, last_index);
        if (last_index >= 0) {
            PyErr_Format(PyExc_IndexError, "packed dtype '%s' cannot drop its last axis while keeping others",
                         nk_dtype_python_name(tensor->dtype));
            return NULL;
        }

        return (PyObject *)Tensor_view(tensor, view_offset, tensor->dtype, new_rank, new_shape, new_strides);
    }

    PyErr_SetString(PyExc_TypeError, "indices must be integers, slices, or tuples");
    return NULL;
}

static PyObject *Tensor_repr(PyObject *self) {
    Tensor *tensor = (Tensor *)self;

    PyObject *shape_str = Tensor_get_shape(self, NULL);
    if (!shape_str) return NULL;

    PyObject *repr = PyUnicode_FromFormat("Tensor(shape=%R, dtype='%s')", shape_str,
                                          nk_dtype_python_name(tensor->dtype));
    Py_DECREF(shape_str);
    return repr;
}

static PyObject *Tensor_str(PyObject *self) {
    // Try numpy formatting for standard dtypes
    PyObject *np_arr = Tensor___array__(self, NULL, 0, NULL);
    if (np_arr) {
        PyObject *s = PyObject_Str(np_arr);
        Py_DECREF(np_arr);
        if (s) return s;
        PyErr_Clear();
    }
    PyErr_Clear();
    return Tensor_repr(self);
}

static PyObject *Tensor_richcompare(PyObject *self, PyObject *other, int op) {
    if (op != Py_EQ && op != Py_NE) Py_RETURN_NOTIMPLEMENTED;
    if (!PyObject_TypeCheck(other, TensorType)) Py_RETURN_NOTIMPLEMENTED;
    Tensor *a = (Tensor *)self, *b = (Tensor *)other;

    // Check dtype and rank match
    int equal = 1;
    if (a->rank != b->rank || a->dtype != b->dtype) { equal = 0; }
    else {
        for (size_t i = 0; i < a->rank; i++) {
            if (a->shape[i] != b->shape[i]) {
                equal = 0;
                break;
            }
        }
    }

    if (equal) {
        if (!tensor_on_host(a) || !tensor_on_host(b)) return NULL;
        size_t total = 1;
        for (size_t i = 0; i < a->rank; i++) total *= (size_t)a->shape[i];
        size_t item_size = nk_dtype_bytes_per_value(a->dtype);
        nk_byte_t *a_buffer = ensure_contiguous_buffer(a->data, a->dtype, a->dtype, a->rank, a->shape, a->strides,
                                                       total);
        nk_byte_t *b_buffer = ensure_contiguous_buffer(b->data, b->dtype, b->dtype, b->rank, b->shape, b->strides,
                                                       total);
        if (!a_buffer || !b_buffer) {
            if (a_buffer != a->data) PyMem_Free(a_buffer);
            if (b_buffer != b->data) PyMem_Free(b_buffer);
            return NULL;
        }
        equal = memcmp(a_buffer, b_buffer, dimensions_to_values(a->dtype, total) * item_size) == 0;
        if (a_buffer != a->data) PyMem_Free(a_buffer);
        if (b_buffer != b->data) PyMem_Free(b_buffer);
    }

    if (op == Py_EQ) { return PyBool_FromLong(equal); }
    else { return PyBool_FromLong(!equal); }
}

static PyObject *TensorIter_next(PyObject *self) {
    TensorIter *iter = (TensorIter *)self;
    Tensor *array = iter->array;

    if (iter->index >= array->shape[0]) {
        return NULL; // StopIteration
    }

    PyObject *item;
    if (array->rank == 1)
        item = tensor_read_element(array, (size_t)tensor_axis_offset(array, 0, iter->index), iter->index);
    else {
        item = (PyObject *)Tensor_view(array, iter->index * array->strides[0], array->dtype, array->rank - 1,
                                       array->shape + 1, array->strides + 1);
    }

    iter->index++;
    return item;
}

static void TensorIter_dealloc(PyObject *self) {
    TensorIter *iter = (TensorIter *)self;
    Py_XDECREF((PyObject *)iter->array);
    Py_DECREF(Py_TYPE(self));
    PyObject_Free(self);
}

PyTypeObject *TensorIterType;

static PyType_Slot TensorIter_slots[] = {
    {Py_tp_dealloc, (void *)TensorIter_dealloc},
    {Py_tp_iter, (void *)PyObject_SelfIter},
    {Py_tp_iternext, (void *)TensorIter_next},
    {0, NULL},
};

PyType_Spec TensorIter_spec = {
    .name = "numkong.TensorIter",
    .basicsize = sizeof(TensorIter),
    .flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_IMMUTABLETYPE | Py_TPFLAGS_DISALLOW_INSTANTIATION,
    .slots = TensorIter_slots,
};

static PyObject *Tensor_iter(PyObject *self) {
    Tensor *array = (Tensor *)self;
    if (array->rank == 0) {
        PyErr_SetString(PyExc_TypeError, "cannot iterate over 0-dimensional tensor");
        return NULL;
    }

    TensorIter *iter = PyObject_New(TensorIter, TensorIterType);
    if (!iter) return NULL;

    iter->array = array;
    Py_INCREF((PyObject *)array);
    iter->index = 0;

    return (PyObject *)iter;
}

static PyObject *Tensor_tp_new(PyTypeObject *type, PyObject *args, PyObject *kwds) {
    nk_unused_(type);
    if (PyTuple_Size(args) != 1) {
        PyErr_Format(PyExc_TypeError, "Tensor() takes exactly 1 positional argument, got %zd", PyTuple_Size(args));
        return NULL;
    }
    PyObject *source = PyTuple_GetItem(args, 0);
    PyObject *dtype_obj = NULL;
    Py_ssize_t position = 0;
    PyObject *key, *value;
    while (kwds && PyDict_Next(kwds, &position, &key, &value)) {
        if (PyUnicode_CompareWithASCIIString(key, "dtype") != 0)
            return PyErr_Format(PyExc_TypeError, "Tensor() got an unexpected keyword argument '%S'", key);
        dtype_obj = value;
    }

    Py_buffer view;
    nk_buffer_backing_t backing;
    if (!nk_py_buffer_from_object(source, PyBUF_FULL_RO, 0, &view, &backing)) {
        if (!PyErr_Occurred())
            PyErr_SetString(PyExc_TypeError,
                            "Tensor() requires an object supporting the buffer protocol or __array_interface__");
        return NULL;
    }

    nk_dtype_t dtype;
    if (dtype_obj && dtype_obj != Py_None) {
        dtype = nk_py_dtype_from_object(dtype_obj);
        if (dtype == nk_dtype_unknown_k || !check_item_size(dtype, view.itemsize)) {
            PyBuffer_Release(&view);
            return NULL;
        }
    }
    else {
        dtype = resolve_nk_dtype_in_py_buffer(&view);
        if (dtype == nk_dtype_unknown_k) {
            char const *fmt = view.format ? view.format : "(null)";
            PyBuffer_Release(&view);
            PyErr_Format(PyExc_TypeError, "Cannot determine dtype from buffer format '%s'", fmt);
            return NULL;
        }
    }

    // Whole-byte buffers carry storage extents; a packed dtype re-expresses them as logical dimensions.
    int const is_contiguous = PyBuffer_IsContiguous(&view, 'C');
    if (!nk_buffer_logical_shape(&view, dtype, &backing)) {
        PyBuffer_Release(&view);
        return NULL;
    }
    Tensor *tensor = Tensor_new(dtype, (size_t)view.ndim, view.shape);
    if (!tensor) {
        PyBuffer_Release(&view);
        return NULL;
    }

    if (is_contiguous) { memcpy(tensor->data, view.buf, (size_t)view.len); }
    else {
        // Non-C-contiguous input (Fortran-order, transposed, or strided): walk every axis' stride.
        // Same dtype on both sides — `linearize_cast_into` compacts the strided bytes without a cast.
        size_t total_elements = 1;
        for (int d = 0; d < view.ndim; d++) total_elements *= (size_t)view.shape[d];
        linearize_cast_into(view.buf, dtype, tensor->data, dtype, (size_t)view.ndim, view.shape, view.strides,
                            total_elements);
    }

    PyBuffer_Release(&view);
    return (PyObject *)tensor;
}

PyTypeObject *TensorType;

static char const doc_Tensor[] =                                                                           //
    "Tensor(array_like, /, *, dtype=None)\n--\n\n"                                                         //
    "N-dimensional tensor with a NumPy-like API over NumKong's type system and the buffer protocol.\n\n"   //
    "Packed dtypes 'uint1', 'int4', 'uint4', and 'e2m1' count logical dimensions in `shape`; the last\n"   //
    "dimension must be a multiple of the values per byte, and the buffer protocol,\n"                      //
    "`__array_interface__`, `nbytes`, and DLPack expose whole bytes.\n\n"                                  //
    "The `+`, `-` and `*` operators take another Tensor of the same shape and dtype or a scalar, and\n"    //
    "`@` takes a DotsPackedMatrix. float() and int() take a 0-D tensor, and unary + copies.\n\n"           //
    "Args:\n"                                                                                              //
    "  array_like (array_like): Buffer-protocol object whose data to copy.\n"                              //
    "  dtype (str or scalar type, optional): Input dtype of the same item size to read `array_like` as,\n" //
    "    overriding the one it reports. Packed dtypes read its bytes.";

static PyType_Slot Tensor_slots[] = {
    {Py_tp_doc, (void *)doc_Tensor},
    {Py_tp_dealloc, (void *)Tensor_dealloc},
    {Py_tp_new, (void *)Tensor_tp_new},
    {Py_bf_getbuffer, (void *)Tensor_getbuffer},
    {Py_bf_releasebuffer, (void *)Tensor_releasebuffer},
    {Py_nb_add, (void *)Tensor_add},
    {Py_nb_subtract, (void *)Tensor_subtract},
    {Py_nb_multiply, (void *)Tensor_multiply},
    {Py_nb_matrix_multiply, (void *)Tensor_matmul},
    {Py_nb_negative, (void *)Tensor_negative},
    {Py_nb_positive, (void *)Tensor_positive},
    {Py_nb_float, (void *)Tensor_float},
    {Py_nb_int, (void *)Tensor_int},
    {Py_sq_length, (void *)Tensor_length},
    {Py_mp_length, (void *)Tensor_length},
    {Py_mp_subscript, (void *)Tensor_subscript},
    {Py_tp_getset, Tensor_getset},
    {Py_tp_methods, Tensor_methods},
    {Py_tp_repr, (void *)Tensor_repr},
    {Py_tp_str, (void *)Tensor_str},
    {Py_tp_richcompare, (void *)Tensor_richcompare},
    {Py_tp_iter, (void *)Tensor_iter},
    {0, NULL},
};

PyType_Spec Tensor_spec = {
    .name = "numkong.Tensor",
    .basicsize = sizeof(Tensor),
    .flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_IMMUTABLETYPE,
    .slots = Tensor_slots,
};

#pragma region Block Scaled Tensor

static void BlockScaledTensor_dealloc(PyObject *self) {
    BlockScaledTensor *scaled = (BlockScaledTensor *)self;
    Py_XDECREF((PyObject *)scaled->elements);
    Py_XDECREF((PyObject *)scaled->block_scales);
    Py_DECREF(Py_TYPE(self));
    PyObject_Free(self);
}

static PyObject *BlockScaledTensor_get_elements(PyObject *self, void *closure) {
    nk_unused_(closure);
    BlockScaledTensor *scaled = (BlockScaledTensor *)self;
    Py_INCREF((PyObject *)scaled->elements);
    return (PyObject *)scaled->elements;
}

static PyObject *BlockScaledTensor_get_block_scales(PyObject *self, void *closure) {
    nk_unused_(closure);
    BlockScaledTensor *scaled = (BlockScaledTensor *)self;
    Py_INCREF((PyObject *)scaled->block_scales);
    return (PyObject *)scaled->block_scales;
}

static PyObject *BlockScaledTensor_get_tensor_scale(PyObject *self, void *closure) {
    nk_unused_(closure);
    BlockScaledTensor *scaled = (BlockScaledTensor *)self;
    if (!scaled->has_tensor_scale) Py_RETURN_NONE;
    return PyFloat_FromDouble((double)scaled->tensor_scale);
}

static PyObject *BlockScaledTensor_get_block_size(PyObject *self, void *closure) {
    nk_unused_(closure);
    return PyLong_FromSize_t(nk_block_scaled_format_of_dtype(((BlockScaledTensor *)self)->dtype).block_size);
}

/** Canonical name for a composite block-scaled dtype, the parser-accepted spelling. */
static char const *scaled_dtype_name(nk_dtype_t dtype) {
    switch (dtype) {
    case nk_nvfp4_k: return "nvfp4";
    case nk_mxfp4_k: return "mxfp4";
    case nk_mxfp6e2m3_k: return "mxfp6e2m3";
    case nk_mxfp6e3m2_k: return "mxfp6e3m2";
    case nk_mxfp8e4m3_k: return "mxfp8e4m3";
    case nk_mxfp8e5m2_k: return "mxfp8e5m2";
    case nk_mxint8_k: return "mxint8";
    default: return nk_dtype_python_name(dtype);
    }
}

static PyObject *BlockScaledTensor_get_dtype(PyObject *self, void *closure) {
    nk_unused_(closure);
    return PyUnicode_FromString(scaled_dtype_name(((BlockScaledTensor *)self)->dtype));
}

static PyObject *BlockScaledTensor_get_shape(PyObject *self, void *closure) {
    nk_unused_(closure);
    BlockScaledTensor *scaled = (BlockScaledTensor *)self;
    Tensor *block_scales = scaled->block_scales;
    PyObject *shape_tuple = PyTuple_New(block_scales->rank);
    if (!shape_tuple) return NULL;
    // Logical shape = scales shape with the last axis multiplied back out to elements.
    for (size_t i = 0; i < block_scales->rank; i++) {
        Py_ssize_t dim = block_scales->shape[i];
        if (i + 1 == block_scales->rank) dim *= (Py_ssize_t)nk_block_scaled_format_of_dtype(scaled->dtype).block_size;
        PyTuple_SetItem(shape_tuple, i, PyLong_FromSsize_t(dim));
    }
    return shape_tuple;
}

static PyObject *BlockScaledTensor_get_capacity(PyObject *self, void *closure) {
    nk_unused_(closure);
    return PyLong_FromSize_t(((BlockScaledTensor *)self)->elements->capacity);
}

char const doc_method_scaled_resize[] =                                                               //
    "resize($self, /, *shape)\n--\n\n"                                                                //
    "Resize the packed elements and per-block scales in lockstep, within capacity, without moving\n"  //
    "either buffer.\n\n"                                                                              //
    "Atomic: fails, unchanged, if either child would exceed capacity, if the last axis is not a\n"    //
    "multiple of block_size, or while a view of a child is alive. Takes the dense logical shape.\n\n" //
    "Args:\n"                                                                                         //
    "  *shape: New logical dimensions, ints or a single shape tuple.\n\n"                             //
    "Returns:\n"                                                                                      //
    "  BlockScaledTensor: self.";

static PyObject *BlockScaledTensor_resize(PyObject *self, PyObject *const *args, Py_ssize_t nargs) {
    BlockScaledTensor *scaled = (BlockScaledTensor *)self;
    Tensor *elements = scaled->elements;
    Tensor *block_scales = scaled->block_scales;
    Py_ssize_t logical[NUMKONG_TENSOR_MAX_RANK];
    size_t rank = 0;
    if (!shape_from_arguments_(args, nargs, logical, &rank)) return NULL;
    if (rank == 0) {
        PyErr_SetString(PyExc_ValueError, "block-scaled tensors require at least one dimension");
        return NULL;
    }
    size_t const last_dim = (size_t)logical[rank - 1];
    nk_block_scaled_format_t const format = nk_block_scaled_format_of_dtype(scaled->dtype);
    if (last_dim % format.block_size != 0) {
        PyErr_Format(PyExc_ValueError, "last axis (%zu) must be a multiple of block_size (%zu)", last_dim,
                     (size_t)format.block_size);
        return NULL;
    }

    Py_ssize_t scales_shape[NUMKONG_TENSOR_MAX_RANK];
    for (size_t i = 0; i + 1 < rank; i++) scales_shape[i] = logical[i];
    scales_shape[rank - 1] = (Py_ssize_t)nk_block_scaled_scales_size((nk_size_t)last_dim, format);

    // Scales never outnumber elements, so their count cannot overflow either
    size_t elements_total, elements_bytes;
    if (!shape_element_and_byte_counts_checked_(elements->dtype, rank, logical, &elements_total, &elements_bytes))
        return NULL;

    // Judge both children before changing either, so a refusal leaves the pair unchanged.
    int exported, roomy;
    Py_BEGIN_CRITICAL_SECTION2(elements, block_scales);
    exported = elements->exports || block_scales->exports;
    roomy = elements_total <= elements->capacity && shape_element_count_(rank, scales_shape) <= block_scales->capacity;
    if (!exported && roomy) {
        tensor_set_contiguous_shape_(elements, rank, logical);
        tensor_set_contiguous_shape_(block_scales, rank, scales_shape);
    }
    Py_END_CRITICAL_SECTION2();
    if (exported) {
        PyErr_SetString(PyExc_BufferError, "cannot resize a scaled tensor while views or buffers of it are alive");
        return NULL;
    }
    if (!roomy) {
        PyErr_SetString(PyExc_ValueError, "resize exceeds element or scale capacity; grow the source first");
        return NULL;
    }
    return Py_NewRef(self);
}

static PyGetSetDef BlockScaledTensor_getset[] = {
    {"elements", BlockScaledTensor_get_elements, NULL, "Packed sub-byte element Tensor (DLPack-exportable)", NULL},
    {"block_scales", BlockScaledTensor_get_block_scales, NULL, "Per-block scale Tensor (DLPack-exportable)", NULL},
    {"tensor_scale", BlockScaledTensor_get_tensor_scale, NULL, "Per-tensor float multiplier (None for MX formats)",
     NULL},
    {"block_size", BlockScaledTensor_get_block_size, NULL, "Number of elements per block", NULL},
    {"dtype", BlockScaledTensor_get_dtype, NULL, "Composite block-scaled dtype name", NULL},
    {"shape", BlockScaledTensor_get_shape, NULL, "Logical (dense) shape of the quantized tensor", NULL},
    {"capacity", BlockScaledTensor_get_capacity, NULL, "Allocated element capacity of the packed elements buffer",
     NULL},
    {NULL, NULL, NULL, NULL, NULL},
};

char const doc_method_scaled_cast[] =                                                           //
    "cast($self, dtype, /)\n--\n\n"                                                             //
    "Materialize to a dense dtype, or transcode to another block-scaled dtype.\n\n"             //
    "Args:\n"                                                                                   //
    "  dtype (str or scalar type): Target dtype, for example 'float32', 'bf16' or 'mxfp4'.\n\n" //
    "Returns:\n"                                                                                //
    "  Tensor: Dequantized dense tensor of the requested dtype.\n"                              //
    "  BlockScaledTensor: Requantized tensor for a block-scaled dtype.";

/** Transcode a @c BlockScaledTensor into another block-scaled format, e.g. NVFP4 → MXFP8. */
static PyObject *BlockScaledTensor_transcode(BlockScaledTensor *scaled, nk_dtype_t target_dtype) {
    nk_block_scaled_format_t to_format = nk_block_scaled_format_of_dtype(target_dtype);
    size_t to_block_size = to_format.block_size;

    Tensor *src_elements = scaled->elements;
    Tensor *src_scales = scaled->block_scales;
    size_t rank = src_scales->rank;

    // Logical shape: leading dims from the scales tensor, last dim = blocks * source block_size.
    Py_ssize_t out_shape[NUMKONG_TENSOR_MAX_RANK];
    size_t total = 1;
    for (size_t i = 0; i < rank; i++) {
        Py_ssize_t dim = src_scales->shape[i];
        if (i + 1 == rank) dim *= (Py_ssize_t)nk_block_scaled_format_of_dtype(scaled->dtype).block_size;
        out_shape[i] = dim;
        total *= (size_t)dim;
    }
    Py_ssize_t last_dim = rank ? out_shape[rank - 1] : 0;
    if (to_block_size == 0 || (size_t)last_dim % to_block_size != 0) {
        PyErr_Format(PyExc_ValueError, "last dimension %zd must be a multiple of block size %zu for '%s'", last_dim,
                     to_block_size, nk_dtype_python_name(target_dtype));
        return NULL;
    }

    // Compact the (possibly strided) source child tensors for the flat-buffer kernel.
    size_t elem_total = 1, scale_total = 1;
    for (size_t i = 0; i < rank; i++) {
        elem_total *= (size_t)src_elements->shape[i];
        scale_total *= (size_t)src_scales->shape[i];
    }
    nk_byte_t *elem_buf = ensure_contiguous_buffer(src_elements->data, src_elements->dtype, src_elements->dtype, rank,
                                                   src_elements->shape, src_elements->strides, elem_total);
    nk_byte_t *scale_buf = scale_total
                               ? ensure_contiguous_buffer(src_scales->data, src_scales->dtype, src_scales->dtype, rank,
                                                          src_scales->shape, src_scales->strides, scale_total)
                               : src_scales->data;
    if (!elem_buf || (scale_total && !scale_buf)) {
        if (elem_buf != src_elements->data) PyMem_Free(elem_buf);
        if (scale_buf != src_scales->data) PyMem_Free(scale_buf);
        return NULL;
    }

    // Destination child shapes: elements keep the dense shape, scales count blocks along the last axis.
    Py_ssize_t dst_scales_shape[NUMKONG_TENSOR_MAX_RANK];
    for (size_t i = 0; i + 1 < rank; i++) dst_scales_shape[i] = out_shape[i];
    dst_scales_shape[rank - 1] = (Py_ssize_t)nk_block_scaled_scales_size((nk_size_t)last_dim, to_format);

    Tensor *dst_elements = Tensor_new(to_format.element_dtype, rank, out_shape);
    Tensor *dst_scales = Tensor_new(to_format.scale_dtype, rank, dst_scales_shape);
    BlockScaledTensor *result = dst_elements && dst_scales ? PyObject_New(BlockScaledTensor, BlockScaledTensorType)
                                                           : NULL;
    if (!result) {
        Py_XDECREF((PyObject *)dst_elements);
        Py_XDECREF((PyObject *)dst_scales);
        if (elem_buf != src_elements->data) PyMem_Free(elem_buf);
        if (scale_buf != src_scales->data) PyMem_Free(scale_buf);
        return NULL;
    }

    int to_has_tensor_scale = (to_format.tensor_scale_dtype == nk_f32_k);
    nk_f32_t from_tensor_scale = scaled->tensor_scale;
    nk_f32_t to_tensor_scale = 0.0f; // zero → kernel derives the destination per-tensor scale (NVFP4)
    block_scaled_reference_t from_storage, to_storage;
    void const *from_operand = block_scaled_source(scaled->dtype, elem_buf, scale_buf,
                                                   scaled->has_tensor_scale ? &from_tensor_scale : NULL, &from_storage);
    void *to_operand = block_scaled_target_(target_dtype, dst_elements->data, dst_scales->data,
                                            to_has_tensor_scale ? &to_tensor_scale : NULL, &to_storage);

    PyThreadState *gil = PyEval_SaveThread();
    nk_status_t const status = nk_cast_best(from_operand, scaled->dtype, to_operand, target_dtype, (nk_size_t)total,
                                            nk_cap_cpus_k, NULL);
    PyEval_RestoreThread(gil);

    if (elem_buf != src_elements->data) PyMem_Free(elem_buf);
    if (scale_buf != src_scales->data) PyMem_Free(scale_buf);

    result->elements = dst_elements;
    result->block_scales = dst_scales;
    if (!check_status(status)) {
        Py_DECREF(result);
        return NULL;
    }
    result->dtype = target_dtype;
    result->tensor_scale = to_has_tensor_scale ? to_tensor_scale : 1.0f;
    result->has_tensor_scale = to_has_tensor_scale;
    return (PyObject *)result;
}

/** Decode a @c BlockScaledTensor into a dense @c Tensor of @p target_dtype, or transcode to another
 *  block-scaled format when @p target_dtype is itself block-scaled. */
static PyObject *BlockScaledTensor_cast(PyObject *self, PyObject *dtype_arg) {
    BlockScaledTensor *scaled = (BlockScaledTensor *)self;

    nk_dtype_t target_dtype = nk_py_dtype_from_object(dtype_arg);
    if (target_dtype == nk_dtype_unknown_k) return NULL;
    if (!tensor_on_host(scaled->elements) || !tensor_on_host(scaled->block_scales)) return NULL;
    if (nk_dtype_is_block_scaled(target_dtype)) return BlockScaledTensor_transcode(scaled, target_dtype);

    Tensor *elements = scaled->elements;
    Tensor *block_scales = scaled->block_scales;
    size_t rank = block_scales->rank;

    // Logical shape: leading dims from the scales tensor, last dim = blocks * block_size.
    Py_ssize_t out_shape[NUMKONG_TENSOR_MAX_RANK];
    size_t total = 1;
    for (size_t i = 0; i < rank; i++) {
        Py_ssize_t dim = block_scales->shape[i];
        if (i + 1 == rank) dim *= (Py_ssize_t)nk_block_scaled_format_of_dtype(scaled->dtype).block_size;
        out_shape[i] = dim;
        total *= (size_t)dim;
    }

    // Decode into f32 first (the block-scaled kernel's plain side), then cast to the target.
    Tensor *f32_result = Tensor_new(nk_f32_k, rank, out_shape);
    if (!f32_result) return NULL;

    // The kernel reads packed element/scale bytes as flat contiguous buffers indexed by logical
    // position; a sliced view may be strided, so compact both child tensors first.
    size_t elem_total = 1, scale_total = 1;
    for (size_t i = 0; i < rank; i++) {
        elem_total *= (size_t)elements->shape[i];
        scale_total *= (size_t)block_scales->shape[i];
    }
    nk_byte_t *elem_buf = ensure_contiguous_buffer(elements->data, elements->dtype, elements->dtype, rank,
                                                   elements->shape, elements->strides, elem_total);
    nk_byte_t *scale_buf = scale_total
                               ? ensure_contiguous_buffer(block_scales->data, block_scales->dtype, block_scales->dtype,
                                                          rank, block_scales->shape, block_scales->strides, scale_total)
                               : block_scales->data;
    if (!elem_buf || (scale_total && !scale_buf)) {
        if (elem_buf != elements->data) PyMem_Free(elem_buf);
        if (scale_buf != block_scales->data) PyMem_Free(scale_buf);
        Py_DECREF(f32_result);
        return NULL;
    }

    nk_f32_t from_tensor_scale = scaled->tensor_scale;
    block_scaled_reference_t from_storage;
    void const *from_operand = block_scaled_source(scaled->dtype, elem_buf, scale_buf,
                                                   scaled->has_tensor_scale ? &from_tensor_scale : NULL, &from_storage);

    PyThreadState *gil = PyEval_SaveThread();
    nk_status_t const status = nk_cast_best(from_operand, scaled->dtype, f32_result->data, nk_f32_k, (nk_size_t)total,
                                            nk_cap_cpus_k, NULL);
    PyEval_RestoreThread(gil);

    if (elem_buf != elements->data) PyMem_Free(elem_buf);
    if (scale_buf != block_scales->data) PyMem_Free(scale_buf);
    if (!check_status(status)) {
        Py_DECREF(f32_result);
        return NULL;
    }

    if (target_dtype == nk_f32_k) return (PyObject *)f32_result;

    // Cast the dense f32 result to the requested dtype.
    Tensor *result = Tensor_new(target_dtype, rank, out_shape);
    if (!result) {
        Py_DECREF(f32_result);
        return NULL;
    }
    nk_status_t const target_status = nk_cast_best(f32_result->data, nk_f32_k, result->data, target_dtype,
                                                   (nk_size_t)total, nk_cap_cpus_k, NULL);
    Py_DECREF(f32_result);
    if (!check_status(target_status)) {
        Py_DECREF(result);
        return NULL;
    }
    return (PyObject *)result;
}

/** Build a sliced @c BlockScaledTensor view sharing @p source's metadata. */
static PyObject *BlockScaledTensor_view_from(BlockScaledTensor *source, Tensor *elements_view,
                                             Tensor *block_scales_view) {
    BlockScaledTensor *view = PyObject_New(BlockScaledTensor, BlockScaledTensorType);
    if (!view) {
        Py_XDECREF((PyObject *)elements_view);
        Py_XDECREF((PyObject *)block_scales_view);
        return NULL;
    }
    view->elements = elements_view;         // reference stolen
    view->block_scales = block_scales_view; // reference stolen
    view->dtype = source->dtype;
    view->tensor_scale = source->tensor_scale;
    view->has_tensor_scale = source->has_tensor_scale;
    return (PyObject *)view;
}

/**
 *  @brief `scaled[row]` / `scaled[:, start:stop]` — slice elements and block_scales in lockstep.
 *
 *  Integer / slice indices address logical, dense, positions. The last-axis slice must be
 *  block-aligned, start and stop multiples of @c block_size, so it maps cleanly onto both the
 *  packed element bytes and the per-block scale bytes. The result is a BlockScaledTensor view
 *  sharing storage with the source.
 */
static PyObject *BlockScaledTensor_subscript(PyObject *self, PyObject *key) {
    BlockScaledTensor *scaled = (BlockScaledTensor *)self;
    Tensor *elements = scaled->elements;
    Tensor *block_scales = scaled->block_scales;
    size_t rank = block_scales->rank;
    size_t block_size = nk_block_scaled_format_of_dtype(scaled->dtype).block_size;

    // Normalize the key into a tuple of per-dimension operations.
    PyObject *items = NULL; // borrowed list of per-dim keys
    PyObject *owned_tuple = NULL;
    Py_ssize_t nkeys;
    if (PyTuple_Check(key)) {
        owned_tuple = key;
        Py_INCREF(owned_tuple);
        nkeys = PyTuple_Size(owned_tuple);
        items = owned_tuple;
    }
    else {
        owned_tuple = PyTuple_Pack(1, key);
        if (!owned_tuple) return NULL;
        nkeys = 1;
        items = owned_tuple;
    }
    if ((size_t)nkeys > rank) {
        Py_DECREF(owned_tuple);
        PyErr_SetString(PyExc_IndexError, "too many indices for BlockScaledTensor");
        return NULL;
    }

    // Walk each addressed dimension, accumulating element-byte and scale-byte offsets and the
    // sliced shapes for the two child tensors. Dimensions beyond `nkeys` are kept whole.
    Py_ssize_t elem_shape[NUMKONG_TENSOR_MAX_RANK], elem_strides[NUMKONG_TENSOR_MAX_RANK];
    Py_ssize_t scale_shape[NUMKONG_TENSOR_MAX_RANK], scale_strides[NUMKONG_TENSOR_MAX_RANK];
    Py_ssize_t elements_offset = 0;
    Py_ssize_t scales_offset = 0;
    size_t out_rank = 0;

    for (size_t d = 0; d < rank; d++) {
        int is_last = (d + 1 == rank);
        PyObject *idx = (Py_ssize_t)d < nkeys ? PyTuple_GetItem(items, (Py_ssize_t)d) : NULL;

        if (idx == NULL) {
            // Dimension not addressed by the key: keep whole.
            elem_shape[out_rank] = elements->shape[d];
            elem_strides[out_rank] = elements->strides[d];
            scale_shape[out_rank] = block_scales->shape[d];
            scale_strides[out_rank] = block_scales->strides[d];
            out_rank++;
            continue;
        }

        if (PyLong_Check(idx)) {
            Py_ssize_t logical = is_last ? (block_scales->shape[d] * (Py_ssize_t)block_size) : block_scales->shape[d];
            Py_ssize_t i = PyLong_AsSsize_t(idx);
            if (i == -1 && PyErr_Occurred()) {
                Py_DECREF(owned_tuple);
                return NULL;
            }
            if (i < 0) i += logical;
            if (i < 0 || i >= logical) {
                Py_DECREF(owned_tuple);
                PyErr_SetString(PyExc_IndexError, "index out of bounds");
                return NULL;
            }
            if (is_last) {
                Py_DECREF(owned_tuple);
                PyErr_SetString(PyExc_IndexError,
                                "scalar indexing of the quantized (last) axis is not supported; slice instead");
                return NULL;
            }
            // Reduce this dimension (integer index): advance both child pointers.
            elements_offset += i * elements->strides[d];
            scales_offset += i * block_scales->strides[d];
            continue;
        }

        if (PySlice_Check(idx)) {
            Py_ssize_t logical = is_last ? (block_scales->shape[d] * (Py_ssize_t)block_size) : block_scales->shape[d];
            Py_ssize_t start, stop, step, slice_length;
            if (parse_slice(idx, logical, &start, &stop, &step, &slice_length) < 0) {
                Py_DECREF(owned_tuple);
                return NULL;
            }
            if (step != 1) {
                Py_DECREF(owned_tuple);
                PyErr_SetString(PyExc_IndexError, "BlockScaledTensor slicing requires step == 1");
                return NULL;
            }
            if (is_last) {
                // Last (quantized) axis: slice must be block-aligned.
                if ((size_t)start % block_size != 0 || (size_t)slice_length % block_size != 0) {
                    Py_DECREF(owned_tuple);
                    PyErr_Format(PyExc_IndexError, "last-axis slice [%zd:%zd] must be aligned to block size %zu", start,
                                 start + slice_length, block_size);
                    return NULL;
                }
                size_t start_blocks = (size_t)start / block_size;
                size_t len_blocks = (size_t)slice_length / block_size;
                elements_offset += (Py_ssize_t)dimensions_to_values(elements->dtype, (size_t)start) *
                                   elements->strides[d];
                elem_shape[out_rank] = slice_length;
                elem_strides[out_rank] = elements->strides[d];
                scales_offset += (Py_ssize_t)start_blocks * block_scales->strides[d];
                scale_shape[out_rank] = (Py_ssize_t)len_blocks;
                scale_strides[out_rank] = block_scales->strides[d];
            }
            else {
                elements_offset += start * elements->strides[d];
                elem_shape[out_rank] = slice_length;
                elem_strides[out_rank] = elements->strides[d];
                scales_offset += start * block_scales->strides[d];
                scale_shape[out_rank] = slice_length;
                scale_strides[out_rank] = block_scales->strides[d];
            }
            out_rank++;
            continue;
        }

        Py_DECREF(owned_tuple);
        PyErr_SetString(PyExc_TypeError, "BlockScaledTensor indices must be integers or slices");
        return NULL;
    }
    Py_DECREF(owned_tuple);

    Tensor *elem_view = Tensor_view(elements, elements_offset, elements->dtype, out_rank, elem_shape, elem_strides);
    if (!elem_view) return NULL;
    Tensor *scale_view = Tensor_view(block_scales, scales_offset, block_scales->dtype, out_rank, scale_shape,
                                     scale_strides);
    if (!scale_view) {
        Py_DECREF(elem_view);
        return NULL;
    }
    return BlockScaledTensor_view_from(scaled, elem_view, scale_view);
}

char const doc_method_scaled_copy[] =                                                             //
    "copy($self, /, *, capabilities=None, memory=numkong.MemoryKind.PINNED, stream=None)\n--\n\n" //
    "Return a deep copy of the packed elements and per-block scales, as Tensor.copy() copies\n"   //
    "each, keeping the dtype, block size and tensor scale.\n\n"                                   //
    "Args:\n"                                                                                     //
    "  capabilities (Capability, optional): A producer's mask, like\n"                            //
    "    nk.capabilities_enabled_metal(0), placing both copies in the `memory` of\n"              //
    "    that device.\n"                                                                          //
    "  memory (MemoryKind, optional): `PINNED`, the default, `DEVICE` or `UNIFIED`.\n"            //
    "  stream (Stream, optional): A stream of that vendor, naming the device,\n"                  //
    "    or None for the default.\n\n"                                                            //
    "Returns:\n"                                                                                  //
    "  BlockScaledTensor: Independent copy.";

static PyObject *BlockScaledTensor_copy(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    BlockScaledTensor *scaled = (BlockScaledTensor *)self;
    Py_ssize_t const nkw = kwnames ? PyTuple_Size(kwnames) : 0;
    for (Py_ssize_t i = 0; i < nkw; i++)
        if (PyUnicode_CompareWithASCIIString(PyTuple_GetItem(kwnames, i), "out") == 0) {
            PyErr_SetString(PyExc_TypeError,
                            "BlockScaledTensor.copy() takes no `out`, as one cannot hold codes and scales");
            return NULL;
        }
    PyObject *elements = Tensor_copy((PyObject *)scaled->elements, args, nargs, kwnames);
    PyObject *block_scales = elements ? Tensor_copy((PyObject *)scaled->block_scales, args, nargs, kwnames) : NULL;
    if (!block_scales) {
        Py_XDECREF(elements);
        return NULL;
    }
    return BlockScaledTensor_view_from(scaled, (Tensor *)elements, (Tensor *)block_scales);
}

static PyObject *BlockScaledTensor_repr(PyObject *self) {
    BlockScaledTensor *scaled = (BlockScaledTensor *)self;
    PyObject *shape = BlockScaledTensor_get_shape(self, NULL);
    if (!shape) return NULL;
    PyObject *tensor_scale = BlockScaledTensor_get_tensor_scale(self, NULL); // float or None
    if (!tensor_scale) {
        Py_DECREF(shape);
        return NULL;
    }
    PyObject *repr = PyUnicode_FromFormat("BlockScaledTensor(shape=%R, dtype='%s', block_size=%zu, tensor_scale=%R)",
                                          shape, scaled_dtype_name(scaled->dtype),
                                          (size_t)nk_block_scaled_format_of_dtype(scaled->dtype).block_size,
                                          tensor_scale);
    Py_DECREF(shape);
    Py_DECREF(tensor_scale);
    return repr;
}

static PyMethodDef BlockScaledTensor_methods[] = {
    {"cast", BlockScaledTensor_cast, METH_O, doc_method_scaled_cast},
    {"copy", (PyCFunction)BlockScaledTensor_copy, METH_FASTCALL | METH_KEYWORDS, doc_method_scaled_copy},
    {"resize", (PyCFunction)BlockScaledTensor_resize, METH_FASTCALL, doc_method_scaled_resize},
    {NULL, NULL, 0, NULL},
};

PyTypeObject *BlockScaledTensorType;

static char const doc_BlockScaledTensor[] =                                                               //
    "Block-scaled tensor: the OCP MX family plus NVIDIA NVFP4.\n\n"                                       //
    "Holds packed elements, per-block scales, and an optional per-tensor scale. Produced by\n"            //
    "`Tensor.cast('nvfp4')`, `Tensor.cast('mxfp4')`, and similar block-scaled targets. Indexing slices\n" //
    "elements and block scales in lockstep, so the last axis must stay block-aligned.";

static PyType_Slot BlockScaledTensor_slots[] = {
    {Py_tp_doc, (void *)doc_BlockScaledTensor},
    {Py_tp_dealloc, (void *)BlockScaledTensor_dealloc},
    {Py_mp_subscript, (void *)BlockScaledTensor_subscript},
    {Py_tp_getset, BlockScaledTensor_getset},
    {Py_tp_methods, BlockScaledTensor_methods},
    {Py_tp_repr, (void *)BlockScaledTensor_repr},
    {0, NULL},
};

PyType_Spec BlockScaledTensor_spec = {
    .name = "numkong.BlockScaledTensor",
    .basicsize = sizeof(BlockScaledTensor),
    .flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_IMMUTABLETYPE | Py_TPFLAGS_DISALLOW_INSTANTIATION,
    .slots = BlockScaledTensor_slots,
};

#pragma endregion Block Scaled Tensor

/**
 *  @brief Fill a fresh contiguous tensor with `first + index * step` in row-major order.
 *
 *  A packed dtype shares bytes between elements, so it converts an f64 staging row with
 *  @c nk_cast_best. Returns 0 and releases @p tensor on failure.
 */
static int tensor_fill_affine(Tensor *tensor, nk_f64_t first, nk_f64_t step) {
    size_t const total = shape_element_count_(tensor->rank, tensor->shape);
    if (nk_dimensions_per_value(tensor->dtype) > 1) {
        nk_f64_t *staging = PyMem_Malloc(total * sizeof(nk_f64_t) + NUMKONG_TENSOR_PADDING_);
        if (!staging) {
            Py_DECREF(tensor);
            PyErr_NoMemory();
            return 0;
        }
        for (size_t i = 0; i < total; i++) staging[i] = first + step * (nk_f64_t)i;
        nk_status_t const status = nk_cast_best(staging, nk_f64_k, tensor->data, tensor->dtype, (nk_size_t)total,
                                                nk_cap_cpus_k, NULL);
        PyMem_Free(staging);
        if (!check_status(status)) {
            Py_DECREF(tensor);
            return 0;
        }
        return 1;
    }
    size_t const element_size = nk_dtype_bytes_per_value(tensor->dtype);
    nk_scalar_buffer_t value;
    value.f64 = first;
    nk_unused_(nk_scalar_buffer_cast(&value, nk_f64_k, &value, tensor->dtype));
    for (size_t i = 0; i < total; i++) {
        if (step != 0.0 && i != 0) {
            value.f64 = first + step * (nk_f64_t)i;
            nk_unused_(nk_scalar_buffer_cast(&value, nk_f64_k, &value, tensor->dtype));
        }
        memcpy(tensor->data + i * element_size, &value, element_size);
    }
    return 1;
}

char const doc_from_pointer[] =                                                            //
    "from_pointer($module, address, shape, dtype, /, *, strides=None, owner=None)\n--\n\n" //
    "Create a zero-copy Tensor view from a raw memory address.\n\n"                        //
    "Args:\n"                                                                              //
    "  address: Integer memory address of the data buffer.\n"                              //
    "  shape: Shape of the array, an int or a tuple of ints.\n"                            //
    "  dtype: Data type string, for example 'float32' or 'bf16'.\n"                        //
    "  strides: Optional byte strides, defaulting to C-contiguous.\n"                      //
    "  owner: Optional Python object to prevent garbage collection of the source.\n\n"     //
    "Returns:\n"                                                                           //
    "  Tensor: Non-owning view into the given memory.";

PyObject *api_from_pointer(PyObject *self, PyObject *const *args, Py_ssize_t const nargs, PyObject *kwnames) {
    nk_unused_(self);
    PyObject *address_obj = NULL, *shape_obj = NULL, *dtype_obj = NULL;
    PyObject *strides_obj = NULL, *owner_obj = NULL;
    Py_ssize_t nkw = kwnames ? PyTuple_Size(kwnames) : 0;

    // Positional: address, shape, dtype. Keyword-only: strides, owner.
    if (nargs < 3 || nargs > 3) {
        PyErr_SetString(PyExc_TypeError, "from_pointer(address, shape, dtype, *, strides=None, owner=None)");
        return NULL;
    }

    address_obj = args[0];
    shape_obj = args[1];
    dtype_obj = args[2];

    for (Py_ssize_t i = 0; i < nkw; i++) {
        PyObject *key = PyTuple_GetItem(kwnames, i);
        PyObject *val = args[nargs + i];
        if (PyUnicode_CompareWithASCIIString(key, "strides") == 0) strides_obj = val;
        else if (PyUnicode_CompareWithASCIIString(key, "owner") == 0) owner_obj = val;
        else {
            PyErr_Format(PyExc_TypeError, "from_pointer() unexpected keyword: %S", key);
            return NULL;
        }
    }

    // Parse address
    void *data = PyLong_AsVoidPtr(address_obj);
    if (!data && PyErr_Occurred()) return NULL;
    if (!data) {
        PyErr_SetString(PyExc_ValueError, "address must be a non-zero integer pointer");
        return NULL;
    }

    // Parse shape
    Py_ssize_t shape[NUMKONG_TENSOR_MAX_RANK];
    size_t rank;
    if (!shape_from_arguments_(&shape_obj, 1, shape, &rank)) return NULL;

    // Parse dtype
    nk_dtype_t dtype = nk_py_dtype_from_object(dtype_obj);
    if (dtype == nk_dtype_unknown_k || !check_plain_dtype(dtype)) return NULL;
    if (!validate_packed_dimensions(dtype, rank, shape)) return NULL;

    // Compute or parse strides
    Py_ssize_t strides[NUMKONG_TENSOR_MAX_RANK];
    if (strides_obj && strides_obj != Py_None) {
        if (!PyTuple_Check(strides_obj)) {
            PyErr_SetString(PyExc_TypeError, "strides must be a tuple of ints");
            return NULL;
        }
        if ((size_t)PyTuple_Size(strides_obj) != rank) {
            PyErr_SetString(PyExc_ValueError, "strides length must match shape length");
            return NULL;
        }
        for (size_t i = 0; i < rank; i++) {
            PyObject *s = PyTuple_GetItem(strides_obj, (Py_ssize_t)i);
            if (!PyLong_Check(s)) {
                PyErr_SetString(PyExc_TypeError, "strides must be integers");
                return NULL;
            }
            strides[i] = PyLong_AsSsize_t(s);
            if (strides[i] == -1 && PyErr_Occurred()) return NULL;
        }
    }
    else { compute_contiguous_strides(rank, shape, dtype, strides); }

    // Use a sentinel owner if none provided — a non-NULL parent makes Tensor_dealloc treat this
    // as a view and not free the caller's external data buffer.
    if (!owner_obj || owner_obj == Py_None) owner_obj = Py_None;

    return (PyObject *)Tensor_view_object(owner_obj, data, dtype, rank, shape, strides);
}

/** Allocates the uninitialized Tensor that @p verb , like @c nk.empty , takes from its shape and
 *  keywords. */
static Tensor *tensor_from_keywords(char const *verb, PyObject *shape_obj, PyObject *const *values, PyObject *kwnames) {
    nk_dtype_t dtype = nk_f32_k;
    nk_capability_t capabilities = 0;
    nk_stream_or_threads_t stream = {NULL, 0};
    PyObject *stream_object = NULL;
    nk_py_allocator_init_t initialize = NULL;
    Py_ssize_t const nkw = kwnames ? PyTuple_Size(kwnames) : 0;
    for (Py_ssize_t i = 0; i < nkw; i++) {
        PyObject *name = PyTuple_GetItem(kwnames, i);
        if (PyUnicode_CompareWithASCIIString(name, "dtype") == 0) {
            dtype = nk_py_dtype_from_object(values[i]);
            if (dtype == nk_dtype_unknown_k || !check_plain_dtype(dtype)) return NULL;
        }
        else if (PyUnicode_CompareWithASCIIString(name, "memory") == 0) {
            if (!parse_memory_keyword(values[i], &initialize)) return NULL;
        }
        else if (PyUnicode_CompareWithASCIIString(name, "stream") == 0) {
            if (values[i] != Py_None) stream_object = values[i];
            if (!parse_dispatch_keyword(name, values[i], &capabilities, &stream)) return NULL;
        }
        else if (!parse_dispatch_keyword(name, values[i], &capabilities, &stream)) return NULL;
    }
    if (!capabilities && (initialize || (stream_object && !stream.threads))) {
        PyErr_Format(PyExc_TypeError, "%s() takes `memory` and a GPU `stream` only with `capabilities`", verb);
        return NULL;
    }
    if (!settle_stream(capabilities, &stream)) return NULL;

    Py_ssize_t shape[NUMKONG_TENSOR_MAX_RANK];
    size_t rank;
    if (!shape_from_arguments_(&shape_obj, 1, shape, &rank)) return NULL;
    if (!capabilities) return Tensor_new(dtype, rank, shape);
    return Tensor_new_in(dtype, rank, shape, capabilities, stream.handle, stream_object,
                         initialize ? initialize : nk_allocator_init_pinned_best);
}

/** As @ref tensor_from_keywords , but refuses memory only a GPU reaches, for the CPU to fill. */
static Tensor *tensor_to_fill_from_keywords(char const *verb, PyObject *shape_obj, PyObject *const *values,
                                            PyObject *kwnames) {
    Tensor *tensor = tensor_from_keywords(verb, shape_obj, values, kwnames);
    if (!tensor || tensor->device.device_type == kDLCPU) return tensor;
    Py_DECREF(tensor);
    PyErr_Format(PyExc_BufferError,
                 "%s() fills on the CPU, which can't write device memory; copy() a host tensor there", verb);
    return NULL;
}

char const doc_empty[] =                                                                                 //
    "empty($module, shape, /, *, dtype='float32', capabilities=None, memory=numkong.MemoryKind.PINNED, " //
    "stream=None)\n--\n\n"                                                                               //
    "Create an uninitialized Tensor with the given shape.\n\n"                                           //
    "Args:\n"                                                                                            //
    "  shape: Shape of the array.\n"                                                                     //
    "  dtype: Data type, defaulting to 'float32'.\n"                                                     //
    "  capabilities (Capability, optional): A producer's mask, like\n"                                   //
    "    nk.capabilities_enabled_cuda(0), allocating in the `memory` of that device\n"                   //
    "    as Tensor.copy() does, and refusing resize() and reserve().\n"                                  //
    "  memory (MemoryKind, optional): `PINNED`, the default, `DEVICE` or `UNIFIED`.\n"                   //
    "  stream (Stream, optional): A stream of that vendor, naming the device,\n"                         //
    "    or None for the default. `DEVICE` memory of CUDA and ROCm is allocated in\n"                    //
    "    its order, and raises ValueError without one.\n\n"                                              //
    "Returns:\n"                                                                                         //
    "  Tensor: Uninitialized array.";

PyObject *api_empty(PyObject *self, PyObject *const *args, Py_ssize_t const nargs, PyObject *kwnames) {
    nk_unused_(self);
    if (nargs != 1)
        return PyErr_Format(PyExc_TypeError, "empty() takes a shape and keywords, got %zd arguments", nargs);
    return (PyObject *)tensor_from_keywords("empty", args[0], args + nargs, kwnames);
}

char const doc_zeros[] =                                                                                 //
    "zeros($module, shape, /, *, dtype='float32', capabilities=None, memory=numkong.MemoryKind.PINNED, " //
    "stream=None)\n--\n\n"                                                                               //
    "Create a Tensor filled with zeros.\n\n"                                                             //
    "Args:\n"                                                                                            //
    "  shape: Shape of the array.\n"                                                                     //
    "  dtype: Data type, defaulting to 'float32'.\n"                                                     //
    "  capabilities, memory, stream: As in empty(), but the CPU writes the\n"                            //
    "    values, so CUDA and ROCm `DEVICE` memory raises BufferError.\n\n"                               //
    "Returns:\n"                                                                                         //
    "  Tensor: Array of zeros.";

PyObject *api_zeros(PyObject *self, PyObject *const *args, Py_ssize_t const nargs, PyObject *kwnames) {
    nk_unused_(self);
    if (nargs != 1)
        return PyErr_Format(PyExc_TypeError, "zeros() takes a shape and keywords, got %zd arguments", nargs);
    Tensor *result = tensor_to_fill_from_keywords("zeros", args[0], args + nargs, kwnames);
    if (!result) return NULL;

    size_t const total = shape_element_count_(result->rank, result->shape);
    if (total)
        memset(result->data, 0, dimensions_to_values(result->dtype, total) * nk_dtype_bytes_per_value(result->dtype));

    return (PyObject *)result;
}

char const doc_ones[] =                                                                                 //
    "ones($module, shape, /, *, dtype='float32', capabilities=None, memory=numkong.MemoryKind.PINNED, " //
    "stream=None)\n--\n\n"                                                                              //
    "Create a Tensor filled with ones.\n\n"                                                             //
    "Args:\n"                                                                                           //
    "  shape: Shape of the array.\n"                                                                    //
    "  dtype: Data type, defaulting to 'float32'.\n"                                                    //
    "  capabilities, memory, stream: As in empty(), but the CPU writes the\n"                           //
    "    values, so CUDA and ROCm `DEVICE` memory raises BufferError.\n\n"                              //
    "Returns:\n"                                                                                        //
    "  Tensor: Array of ones.";

PyObject *api_ones(PyObject *self, PyObject *const *args, Py_ssize_t const nargs, PyObject *kwnames) {
    nk_unused_(self);
    if (nargs != 1) return PyErr_Format(PyExc_TypeError, "ones() takes a shape and keywords, got %zd arguments", nargs);
    Tensor *result = tensor_to_fill_from_keywords("ones", args[0], args + nargs, kwnames);
    if (!result || !tensor_fill_affine(result, 1.0, 0.0)) return NULL;
    return (PyObject *)result;
}

char const doc_full[] =                                                           //
    "full($module, shape, fill_value, /, *, dtype='float32', capabilities=None, " //
    "memory=numkong.MemoryKind.PINNED, stream=None)\n--\n\n"                      //
    "Create a Tensor filled with a given value.\n\n"                              //
    "Args:\n"                                                                     //
    "  shape: Shape of the array.\n"                                              //
    "  fill_value: Value to fill the array with.\n"                               //
    "  dtype: Data type, defaulting to 'float32'.\n"                              //
    "  capabilities, memory, stream: As in empty(), but the CPU writes the\n"     //
    "    values, so CUDA and ROCm `DEVICE` memory raises BufferError.\n\n"        //
    "Returns:\n"                                                                  //
    "  Tensor: Array filled with fill_value.";

PyObject *api_full(PyObject *self, PyObject *const *args, Py_ssize_t const nargs, PyObject *kwnames) {
    nk_unused_(self);
    if (nargs != 2)
        return PyErr_Format(PyExc_TypeError, "full() takes a shape, a value and keywords, got %zd arguments", nargs);
    nk_f64_t fill_value;
    if (!nk_py_f64_from_object(args[1], &fill_value)) {
        PyErr_SetString(PyExc_TypeError, "fill_value must be a number");
        return NULL;
    }
    Tensor *result = tensor_to_fill_from_keywords("full", args[0], args + nargs, kwnames);
    if (!result || !tensor_fill_affine(result, fill_value, 0.0)) return NULL;
    return (PyObject *)result;
}

char const doc_iota[] =                                           //
    "iota($module, shape, /, seed=0, *, dtype='float32')\n--\n\n" //
    "Create a Tensor with incrementing values.\n\n"               //
    "Args:\n"                                                     //
    "  shape: Shape of the array.\n"                              //
    "  seed: Starting value, defaulting to 0.\n"                  //
    "  dtype: Data type, defaulting to 'float32'.\n\n"            //
    "Returns:\n"                                                  //
    "  Tensor: Array with elements seed, seed+1, seed+2, ...";

PyObject *api_iota(PyObject *self, PyObject *const *args, Py_ssize_t const nargs, PyObject *kwnames) {
    nk_unused_(self);
    PyObject *shape_obj = NULL, *dtype_obj = NULL;
    long long seed = 0;
    Py_ssize_t nkw = kwnames ? PyTuple_Size(kwnames) : 0;

    if (nargs + nkw < 1 || nargs + nkw > 3 || nargs > 2) {
        PyErr_SetString(PyExc_TypeError, "iota(shape, seed=0, *, dtype='float32')");
        return NULL;
    }

    shape_obj = args[0];
    if (nargs >= 2) seed = PyLong_AsLongLong(args[1]);
    for (Py_ssize_t i = 0; i < nkw; i++) {
        PyObject *key = PyTuple_GetItem(kwnames, i);
        if (PyUnicode_CompareWithASCIIString(key, "seed") == 0) seed = PyLong_AsLongLong(args[nargs + i]);
        else if (PyUnicode_CompareWithASCIIString(key, "dtype") == 0) dtype_obj = args[nargs + i];
        else {
            PyErr_Format(PyExc_TypeError, "iota() unexpected keyword: %S", key);
            return NULL;
        }
    }
    if (PyErr_Occurred()) return NULL;

    Py_ssize_t shape[NUMKONG_TENSOR_MAX_RANK];
    size_t rank;
    if (!shape_from_arguments_(&shape_obj, 1, shape, &rank)) return NULL;

    nk_dtype_t dtype = nk_f32_k;
    if (dtype_obj) {
        dtype = nk_py_dtype_from_object(dtype_obj);
        if (dtype == nk_dtype_unknown_k || !check_plain_dtype(dtype)) return NULL;
    }

    Tensor *result = Tensor_new(dtype, rank, shape);
    if (!result) return NULL;

    if (!tensor_fill_affine(result, (nk_f64_t)seed, 1.0)) return NULL;
    return (PyObject *)result;
}

char const doc_diagonal[] =                                       //
    "diagonal($module, n, /, seed=1, *, dtype='float32')\n--\n\n" //
    "Create an [n,n] Tensor with seed on the main diagonal.\n\n"  //
    "Args:\n"                                                     //
    "  n: Size of the square matrix.\n"                           //
    "  seed: Diagonal value, defaulting to 1.\n"                  //
    "  dtype: Data type, defaulting to 'float32'.\n\n"            //
    "Returns:\n"                                                  //
    "  Tensor: [n,n] matrix with seed on diagonal, 0 elsewhere.";

PyObject *api_diagonal(PyObject *self, PyObject *const *args, Py_ssize_t const nargs, PyObject *kwnames) {
    nk_unused_(self);
    PyObject *dtype_obj = NULL;
    long long seed = 1;
    Py_ssize_t nkw = kwnames ? PyTuple_Size(kwnames) : 0;

    if (nargs + nkw < 1 || nargs + nkw > 3 || nargs > 2) {
        PyErr_SetString(PyExc_TypeError, "diagonal(n, seed=1, *, dtype='float32')");
        return NULL;
    }

    Py_ssize_t n = PyLong_AsSsize_t(args[0]);
    if (n == -1 && PyErr_Occurred()) return NULL;
    if (n < 0) {
        PyErr_SetString(PyExc_ValueError, "n must be non-negative");
        return NULL;
    }

    if (nargs >= 2) seed = PyLong_AsLongLong(args[1]);
    for (Py_ssize_t i = 0; i < nkw; i++) {
        PyObject *key = PyTuple_GetItem(kwnames, i);
        if (PyUnicode_CompareWithASCIIString(key, "seed") == 0) seed = PyLong_AsLongLong(args[nargs + i]);
        else if (PyUnicode_CompareWithASCIIString(key, "dtype") == 0) dtype_obj = args[nargs + i];
        else {
            PyErr_Format(PyExc_TypeError, "diagonal() unexpected keyword: %S", key);
            return NULL;
        }
    }
    if (PyErr_Occurred()) return NULL;

    nk_dtype_t dtype = nk_f32_k;
    if (dtype_obj) {
        dtype = nk_py_dtype_from_object(dtype_obj);
        if (dtype == nk_dtype_unknown_k || !check_plain_dtype(dtype)) return NULL;
    }

    Py_ssize_t shape[2] = {n, n};
    Tensor *result = Tensor_new(dtype, 2, shape);
    if (!result) return NULL;

    size_t const total = (size_t)n * (size_t)n;
    if (nk_dimensions_per_value(dtype) > 1) {
        nk_f64_t *staging = PyMem_Calloc(total + 1, sizeof(nk_f64_t));
        if (!staging) {
            Py_DECREF(result);
            return PyErr_NoMemory();
        }
        for (Py_ssize_t i = 0; i < n; i++) staging[(size_t)i * ((size_t)n + 1)] = (nk_f64_t)seed;
        nk_status_t const status = nk_cast_best(staging, nk_f64_k, result->data, dtype, (nk_size_t)total, nk_cap_cpus_k,
                                                NULL);
        PyMem_Free(staging);
        if (!check_status(status)) {
            Py_DECREF(result);
            return NULL;
        }
        return (PyObject *)result;
    }

    size_t elem_size = nk_dtype_bytes_per_value(dtype);
    memset(result->data, 0, total * elem_size);

    {
        nk_scalar_buffer_t val;
        val.f64 = (nk_f64_t)seed;
        nk_unused_(nk_scalar_buffer_cast(&val, nk_f64_k, &val, dtype));
        for (Py_ssize_t i = 0; i < n; i++) {
            memcpy(result->data + (size_t)i * ((size_t)n + 1) * elem_size, &val, elem_size);
        }
    }

    return (PyObject *)result;
}

static inline uint64_t splitmix64(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}

char const doc_hash[] =                                                                                  //
    "hash($module, shape, /, seed=0, *, dtype='float32')\n--\n\n"                                        //
    "Create a Tensor filled with deterministic pseudo-random bits, the same bytes for the same shape,\n" //
    "dtype and seed.\n\n"                                                                                //
    "Args:\n"                                                                                            //
    "  shape: Shape of the array.\n"                                                                     //
    "  seed: Hash seed, defaulting to 0.\n"                                                              //
    "  dtype: Data type, defaulting to 'float32'.\n\n"                                                   //
    "Returns:\n"                                                                                         //
    "  Tensor: Array with hashed bit patterns reinterpreted as dtype.";

PyObject *api_hash(PyObject *self, PyObject *const *args, Py_ssize_t const nargs, PyObject *kwnames) {
    nk_unused_(self);
    PyObject *shape_obj = NULL, *dtype_obj = NULL;
    long long seed = 0;
    Py_ssize_t nkw = kwnames ? PyTuple_Size(kwnames) : 0;

    if (nargs + nkw < 1 || nargs + nkw > 3 || nargs > 2) {
        PyErr_SetString(PyExc_TypeError, "hash(shape, seed=0, *, dtype='float32')");
        return NULL;
    }

    shape_obj = args[0];
    if (nargs >= 2) seed = PyLong_AsLongLong(args[1]);
    for (Py_ssize_t i = 0; i < nkw; i++) {
        PyObject *key = PyTuple_GetItem(kwnames, i);
        if (PyUnicode_CompareWithASCIIString(key, "seed") == 0) seed = PyLong_AsLongLong(args[nargs + i]);
        else if (PyUnicode_CompareWithASCIIString(key, "dtype") == 0) dtype_obj = args[nargs + i];
        else {
            PyErr_Format(PyExc_TypeError, "hash() unexpected keyword: %S", key);
            return NULL;
        }
    }
    if (PyErr_Occurred()) return NULL;

    Py_ssize_t shape[NUMKONG_TENSOR_MAX_RANK];
    size_t rank;
    if (!shape_from_arguments_(&shape_obj, 1, shape, &rank)) return NULL;

    nk_dtype_t dtype = nk_f32_k;
    if (dtype_obj) {
        dtype = nk_py_dtype_from_object(dtype_obj);
        if (dtype == nk_dtype_unknown_k || !check_plain_dtype(dtype)) return NULL;
    }

    Tensor *result = Tensor_new(dtype, rank, shape);
    if (!result) return NULL;

    size_t total = 1;
    for (size_t i = 0; i < rank; i++) total *= (size_t)shape[i];

    {
        size_t elem_size = nk_dtype_bytes_per_value(dtype);
        uint64_t seed_hash = splitmix64((uint64_t)seed ^ 0x9E3779B97F4A7C15ULL);
        for (size_t i = 0; i < total; i++) {
            uint64_t bits = splitmix64(seed_hash + (uint64_t)i);
            memcpy(result->data + i * elem_size, &bits, elem_size);
        }
    }

    return (PyObject *)result;
}

char const doc_reduce_moments[] =                                                                            //
    "moments($module, a, /, axis=None, *, keepdims=False, out=None, dtype=None, capabilities=None, "         //
    "stream=None)\n--\n\n"                                                                                   //
    "Return the sum and sum-of-squares, or per-slice pairs along one or more axes.\n\n"                      //
    "Args:\n"                                                                                                //
    "  a: Input array, a Tensor, NumPy array, or any buffer-protocol object.\n"                              //
    "  axis (int or tuple of ints, optional): Axis or axes to reduce along, defaulting to None,\n"           //
    "    which reduces all elements.\n"                                                                      //
    "  keepdims (bool, optional): Keep the reduced axis as a size-1 dimension. Default False.\n"             //
    "  out (tuple of Tensors, optional): Pre-allocated sum and sum-of-squares outputs.\n"                    //
    "  dtype (str or scalar type, optional): Input dtype to read `a` as, overriding the one it reports.\n\n" //
    "Returns:\n"                                                                                             //
    "  Pair of scalars when axis is None; `out` if given.\n"                                                 //
    "  Pair of Tensors with per-slice sums and sums of squares when axis is given.\n\n"                      //
    "On a GPU, `a` is a C-contiguous Tensor reduced whole, into `out=` of two 0-D Tensors there.";

PyObject *api_moments(PyObject *self, PyObject *const *args, Py_ssize_t const nargs, PyObject *kwnames) {
    nk_unused_(self);
    if (nargs < 1) return (PyErr_SetString(PyExc_TypeError, "moments() requires at least 1 argument"), NULL);
    if (PyObject_TypeCheck(args[0], TensorType)) return Tensor_moments(args[0], args + 1, nargs - 1, kwnames);

    reduce_args_t parsed;
    if (parse_reduce_options(args + 1, nargs - 1, kwnames, &parsed) < 0) return NULL;
    int const on_gpu = reduce_dispatch_device(args[0], &parsed, "moments");
    if (on_gpu) return on_gpu < 0 ? NULL : PyErr_Format(PyExc_ValueError, "moments on a GPU needs a Tensor");
    Py_buffer buffer;
    nk_buffer_backing_t backing;
    nk_tensor_view_t view;
    if (!tensor_view_from_object(args[0], parsed.dtype_override, &buffer, &backing, &view)) return NULL;
    PyObject *result = NULL;
    if (normalize_axes(&parsed, view.rank) < 0) {}
    else if (!parsed.axis_count && !parsed.out_count)
        result = impl_moments_from_view(&view, parsed.capabilities, parsed.stream.handle);
    else {
        nk_dtype_t const out_dtypes[2] = {nk_reduce_moments_sum_dtype(view.dtype),
                                          nk_reduce_moments_sumsq_dtype(view.dtype)};
        result = reduce_axis_dispatch(&view, &parsed, out_dtypes, 2, moments_slice);
    }
    PyBuffer_Release(&buffer);
    return result;
}

char const doc_reduce_minmax[] =                                                                             //
    "minmax($module, a, /, axis=None, *, keepdims=False, out=None, dtype=None, capabilities=None, "          //
    "stream=None)\n--\n\n"                                                                                   //
    "Return the extremes with their indices, or per-slice ones along one or more axes.\n\n"                  //
    "Args:\n"                                                                                                //
    "  a: Input array, a Tensor, NumPy array, or any buffer-protocol object.\n"                              //
    "  axis (int or tuple of ints, optional): Axis or axes to reduce along, defaulting to None,\n"           //
    "    which reduces all elements.\n"                                                                      //
    "  keepdims (bool, optional): Keep the reduced axis as a size-1 dimension. Default False.\n"             //
    "  out (tuple of Tensors, optional): Pre-allocated min, argmin, max and argmax outputs.\n"               //
    "  dtype (str or scalar type, optional): Input dtype to read `a` as, overriding the one it reports.\n\n" //
    "Returns:\n"                                                                                             //
    "  (min_val, min_index, max_val, max_index) when axis is None, or None if all are NaN;\n"                //
    "    `out` if given.\n"                                                                                  //
    "  Four Tensors with per-slice extremes and uint64 indices within each slice when axis is\n"             //
    "    given; an all-NaN slice reports 2**64 - 1 as both indices.\n\n"                                     //
    "On a GPU, `a` is a C-contiguous Tensor reduced whole, into `out=` of four 0-D Tensors\n"                //
    "there, where an all-NaN input reports 2**64 - 1 as both indices.";

PyObject *api_minmax(PyObject *self, PyObject *const *args, Py_ssize_t const nargs, PyObject *kwnames) {
    nk_unused_(self);
    if (nargs < 1) return (PyErr_SetString(PyExc_TypeError, "minmax() requires at least 1 argument"), NULL);
    if (PyObject_TypeCheck(args[0], TensorType)) return Tensor_minmax(args[0], args + 1, nargs - 1, kwnames);

    reduce_args_t parsed;
    if (parse_reduce_options(args + 1, nargs - 1, kwnames, &parsed) < 0) return NULL;
    int const on_gpu = reduce_dispatch_device(args[0], &parsed, "minmax");
    if (on_gpu) return on_gpu < 0 ? NULL : PyErr_Format(PyExc_ValueError, "minmax on a GPU needs a Tensor");
    Py_buffer buffer;
    nk_buffer_backing_t backing;
    nk_tensor_view_t view;
    if (!tensor_view_from_object(args[0], parsed.dtype_override, &buffer, &backing, &view)) return NULL;
    PyObject *result = NULL;
    if (normalize_axes(&parsed, view.rank) < 0) {}
    else if (!parsed.axis_count && !parsed.out_count)
        result = impl_minmax_from_view(&view, parsed.capabilities, parsed.stream.handle);
    else {
        nk_dtype_t const value_dtype = nk_reduce_minmax_value_dtype(view.dtype);
        nk_dtype_t const out_dtypes[4] = {value_dtype, nk_u64_k, value_dtype, nk_u64_k};
        result = reduce_axis_dispatch(&view, &parsed, out_dtypes, 4, minmax_slice);
    }
    PyBuffer_Release(&buffer);
    return result;
}

char const doc_reduce_sum[] =                                                                              //
    "sum($module, a, /, axis=None, *, keepdims=False, out=None, dtype=None, capabilities=None, "           //
    "stream=None)\n--\n\n"                                                                                 //
    "Return the sum of all elements, or per-slice sums along one or more axes.\n\n"                        //
    "Args:\n"                                                                                              //
    "  a: Input array, a Tensor, NumPy array, or any buffer-protocol object.\n"                            //
    "  axis (int or tuple of ints, optional): Axis or axes to reduce along, defaulting to None,\n"         //
    "    which reduces all elements.\n"                                                                    //
    "  keepdims (bool, optional): Keep the reduced axis as a size-1 dimension. Default False.\n"           //
    "  out (Tensor, optional): Pre-allocated output tensor for the result.\n"                              //
    "  dtype (str or scalar type, optional): Input dtype to read `a` as, overriding the one it reports.\n" //
    "  stream (Stream, optional): A Stream.cpu(), which runs on one thread whatever its count.\n\n"        //
    "Returns:\n"                                                                                           //
    "  Scalar sum when axis is None; `out` if given.\n"                                                    //
    "  Tensor of per-slice sums when axis is given.";
char const doc_reduce_norm[] =                                                                             //
    "norm($module, a, /, axis=None, *, keepdims=False, out=None, dtype=None, capabilities=None, "          //
    "stream=None)\n--\n\n"                                                                                 //
    "Return the L2 norm, or per-slice norms along one or more axes.\n\n"                                   //
    "Args:\n"                                                                                              //
    "  a: Input array, a Tensor, NumPy array, or any buffer-protocol object.\n"                            //
    "  axis (int or tuple of ints, optional): Axis or axes to reduce along, defaulting to None,\n"         //
    "    which reduces all elements.\n"                                                                    //
    "  keepdims (bool, optional): Keep the reduced axis as a size-1 dimension. Default False.\n"           //
    "  out (Tensor, optional): Pre-allocated output tensor for the result.\n"                              //
    "  dtype (str or scalar type, optional): Input dtype to read `a` as, overriding the one it reports.\n" //
    "  stream (Stream, optional): A Stream.cpu(), which runs on one thread whatever its count.\n\n"        //
    "Returns:\n"                                                                                           //
    "  Scalar L2 norm when axis is None; `out` if given.\n"                                                //
    "  Tensor of per-slice norms when axis is given.";
char const doc_reduce_min[] =                                                                                //
    "min($module, a, /, axis=None, *, keepdims=False, out=None, dtype=None, capabilities=None, "             //
    "stream=None)\n--\n\n"                                                                                   //
    "Return the minimum element, or per-slice minimums along one or more axes.\n\n"                          //
    "Args:\n"                                                                                                //
    "  a: Input array, a Tensor, NumPy array, or any buffer-protocol object.\n"                              //
    "  axis (int or tuple of ints, optional): Axis or axes to reduce along, defaulting to None,\n"           //
    "    which reduces all elements.\n"                                                                      //
    "  keepdims (bool, optional): Keep the reduced axis as a size-1 dimension. Default False.\n"             //
    "  out (Tensor, optional): Pre-allocated output tensor for the result.\n"                                //
    "  dtype (str or scalar type, optional): Input dtype to read `a` as, overriding the one it reports.\n\n" //
    "Returns:\n"                                                                                             //
    "  Scalar minimum when axis is None; None if all elements are NaN; `out` if given.\n"                    //
    "  Tensor of per-slice minimums when axis is given.";
char const doc_reduce_max[] =                                                                                //
    "max($module, a, /, axis=None, *, keepdims=False, out=None, dtype=None, capabilities=None, "             //
    "stream=None)\n--\n\n"                                                                                   //
    "Return the maximum element, or per-slice maximums along one or more axes.\n\n"                          //
    "Args:\n"                                                                                                //
    "  a: Input array, a Tensor, NumPy array, or any buffer-protocol object.\n"                              //
    "  axis (int or tuple of ints, optional): Axis or axes to reduce along, defaulting to None,\n"           //
    "    which reduces all elements.\n"                                                                      //
    "  keepdims (bool, optional): Keep the reduced axis as a size-1 dimension. Default False.\n"             //
    "  out (Tensor, optional): Pre-allocated output tensor for the result.\n"                                //
    "  dtype (str or scalar type, optional): Input dtype to read `a` as, overriding the one it reports.\n\n" //
    "Returns:\n"                                                                                             //
    "  Scalar maximum when axis is None; None if all elements are NaN; `out` if given.\n"                    //
    "  Tensor of per-slice maximums when axis is given.";
char const doc_reduce_argmin[] =                                                                             //
    "argmin($module, a, /, axis=None, *, keepdims=False, out=None, dtype=None, capabilities=None, "          //
    "stream=None)\n--\n\n"                                                                                   //
    "Return the index of the minimum element, or per-slice indices along an axis.\n\n"                       //
    "Args:\n"                                                                                                //
    "  a: Input array, a Tensor, NumPy array, or any buffer-protocol object.\n"                              //
    "  axis (int, optional): Axis to reduce along, defaulting to None, which reduces all elements.\n"        //
    "  keepdims (bool, optional): Keep the reduced axis as a size-1 dimension. Default False.\n"             //
    "  out (Tensor, optional): Pre-allocated output tensor for the result.\n"                                //
    "  dtype (str or scalar type, optional): Input dtype to read `a` as, overriding the one it reports.\n\n" //
    "Returns:\n"                                                                                             //
    "  Integer index when axis is None; None if all elements are NaN; `out` if given.\n"                     //
    "  Tensor of per-slice indices when axis is given.";
char const doc_reduce_argmax[] =                                                                             //
    "argmax($module, a, /, axis=None, *, keepdims=False, out=None, dtype=None, capabilities=None, "          //
    "stream=None)\n--\n\n"                                                                                   //
    "Return the index of the maximum element, or per-slice indices along an axis.\n\n"                       //
    "Args:\n"                                                                                                //
    "  a: Input array, a Tensor, NumPy array, or any buffer-protocol object.\n"                              //
    "  axis (int, optional): Axis to reduce along, defaulting to None, which reduces all elements.\n"        //
    "  keepdims (bool, optional): Keep the reduced axis as a size-1 dimension. Default False.\n"             //
    "  out (Tensor, optional): Pre-allocated output tensor for the result.\n"                                //
    "  dtype (str or scalar type, optional): Input dtype to read `a` as, overriding the one it reports.\n\n" //
    "Returns:\n"                                                                                             //
    "  Integer index when axis is None; None if all elements are NaN; `out` if given.\n"                     //
    "  Tensor of per-slice indices when axis is given.";

PyObject *api_sum(PyObject *self, PyObject *const *args, Py_ssize_t const nargs, PyObject *kwnames) {
    nk_unused_(self);
    if (nargs < 1) return (PyErr_SetString(PyExc_TypeError, "sum() requires at least 1 argument"), NULL);
    if (PyObject_TypeCheck(args[0], TensorType)) return Tensor_sum(args[0], args + 1, nargs - 1, kwnames);

    Py_buffer buffer;
    nk_buffer_backing_t backing;
    nk_tensor_view_t view;
    if (!tensor_view_from_object(args[0], nk_dtype_unknown_k, &buffer, &backing, &view)) return NULL;
    reduce_args_t parsed;
    if (parse_reduce_kwargs(args + 1, nargs - 1, kwnames, view.rank, &parsed) < 0) {
        PyBuffer_Release(&buffer);
        return NULL;
    }
    Py_ssize_t shape[NUMKONG_TENSOR_MAX_RANK];
    if (!reduce_view_as_dtype(&view, parsed.dtype_override, shape)) {
        PyBuffer_Release(&buffer);
        return NULL;
    }

    nk_dtype_t const out_dtype = nk_reduce_moments_sum_dtype(view.dtype);
    PyObject *result;
    if (!parsed.axis_count && !parsed.out_count) {
        nk_scalar_buffer_t sum_buf, sumsq_buf;
        nk_dtype_t sum_dtype, sumsq_dtype;
        if (impl_reduce_moments(&view, parsed.capabilities, parsed.stream.handle, &sum_buf, &sum_dtype, &sumsq_buf,
                                &sumsq_dtype) < 0)
            result = NULL;
        else result = nk_scalar_buffer_to_py_number(&sum_buf, sum_dtype);
    }
    else result = reduce_axis_dispatch(&view, &parsed, &out_dtype, 1, sum_slice);
    PyBuffer_Release(&buffer);
    return result;
}

PyObject *api_norm(PyObject *self, PyObject *const *args, Py_ssize_t const nargs, PyObject *kwnames) {
    nk_unused_(self);
    if (nargs < 1) return (PyErr_SetString(PyExc_TypeError, "norm() requires at least 1 argument"), NULL);
    if (PyObject_TypeCheck(args[0], TensorType)) return Tensor_norm(args[0], args + 1, nargs - 1, kwnames);

    Py_buffer buffer;
    nk_buffer_backing_t backing;
    nk_tensor_view_t view;
    if (!tensor_view_from_object(args[0], nk_dtype_unknown_k, &buffer, &backing, &view)) return NULL;
    reduce_args_t parsed;
    if (parse_reduce_kwargs(args + 1, nargs - 1, kwnames, view.rank, &parsed) < 0) {
        PyBuffer_Release(&buffer);
        return NULL;
    }
    Py_ssize_t shape[NUMKONG_TENSOR_MAX_RANK];
    if (!reduce_view_as_dtype(&view, parsed.dtype_override, shape)) {
        PyBuffer_Release(&buffer);
        return NULL;
    }

    nk_dtype_t const out_dtype = nk_f64_k;
    PyObject *result;
    if (!parsed.axis_count && !parsed.out_count) {
        nk_scalar_buffer_t sum_buf, sumsq_buf;
        nk_dtype_t sum_dtype, sumsq_dtype;
        if (impl_reduce_moments(&view, parsed.capabilities, parsed.stream.handle, &sum_buf, &sum_dtype, &sumsq_buf,
                                &sumsq_dtype) < 0)
            result = NULL;
        else {
            nk_unused_(nk_scalar_buffer_cast(&sumsq_buf, sumsq_dtype, &sumsq_buf, nk_f64_k));
            result = PyFloat_FromDouble(nk_f64_sqrt_best(sumsq_buf.f64, parsed.capabilities));
        }
    }
    else result = reduce_axis_dispatch(&view, &parsed, &out_dtype, 1, norm_slice);
    PyBuffer_Release(&buffer);
    return result;
}

PyObject *api_min(PyObject *self, PyObject *const *args, Py_ssize_t const nargs, PyObject *kwnames) {
    nk_unused_(self);
    if (nargs < 1) return (PyErr_SetString(PyExc_TypeError, "min() requires at least 1 argument"), NULL);
    if (PyObject_TypeCheck(args[0], TensorType)) return Tensor_min(args[0], args + 1, nargs - 1, kwnames);

    Py_buffer buffer;
    nk_buffer_backing_t backing;
    nk_tensor_view_t view;
    if (!tensor_view_from_object(args[0], nk_dtype_unknown_k, &buffer, &backing, &view)) return NULL;
    reduce_args_t parsed;
    if (parse_reduce_kwargs(args + 1, nargs - 1, kwnames, view.rank, &parsed) < 0) {
        PyBuffer_Release(&buffer);
        return NULL;
    }
    Py_ssize_t shape[NUMKONG_TENSOR_MAX_RANK];
    if (!reduce_view_as_dtype(&view, parsed.dtype_override, shape)) {
        PyBuffer_Release(&buffer);
        return NULL;
    }

    nk_dtype_t const out_dtype = nk_reduce_minmax_value_dtype(view.dtype);
    PyObject *result;
    if (!parsed.axis_count && !parsed.out_count) {
        nk_scalar_buffer_t min_buf, max_buf;
        nk_dtype_t min_dtype, max_dtype;
        size_t min_idx, max_idx;
        if (impl_reduce_minmax(&view, parsed.capabilities, parsed.stream.handle, &min_buf, &min_dtype, &min_idx,
                               &max_buf, &max_dtype, &max_idx) < 0)
            result = NULL;
        else if (min_idx == NUMKONG_SIZE_MAX) {
            Py_INCREF(Py_None);
            result = Py_None;
        }
        else result = nk_scalar_buffer_to_py_number(&min_buf, min_dtype);
    }
    else result = reduce_axis_dispatch(&view, &parsed, &out_dtype, 1, min_slice);
    PyBuffer_Release(&buffer);
    return result;
}

PyObject *api_max(PyObject *self, PyObject *const *args, Py_ssize_t const nargs, PyObject *kwnames) {
    nk_unused_(self);
    if (nargs < 1) return (PyErr_SetString(PyExc_TypeError, "max() requires at least 1 argument"), NULL);
    if (PyObject_TypeCheck(args[0], TensorType)) return Tensor_max(args[0], args + 1, nargs - 1, kwnames);

    Py_buffer buffer;
    nk_buffer_backing_t backing;
    nk_tensor_view_t view;
    if (!tensor_view_from_object(args[0], nk_dtype_unknown_k, &buffer, &backing, &view)) return NULL;
    reduce_args_t parsed;
    if (parse_reduce_kwargs(args + 1, nargs - 1, kwnames, view.rank, &parsed) < 0) {
        PyBuffer_Release(&buffer);
        return NULL;
    }
    Py_ssize_t shape[NUMKONG_TENSOR_MAX_RANK];
    if (!reduce_view_as_dtype(&view, parsed.dtype_override, shape)) {
        PyBuffer_Release(&buffer);
        return NULL;
    }

    nk_dtype_t const out_dtype = nk_reduce_minmax_value_dtype(view.dtype);
    PyObject *result;
    if (!parsed.axis_count && !parsed.out_count) {
        nk_scalar_buffer_t min_buf, max_buf;
        nk_dtype_t min_dtype, max_dtype;
        size_t min_idx, max_idx;
        if (impl_reduce_minmax(&view, parsed.capabilities, parsed.stream.handle, &min_buf, &min_dtype, &min_idx,
                               &max_buf, &max_dtype, &max_idx) < 0)
            result = NULL;
        else if (max_idx == NUMKONG_SIZE_MAX) {
            Py_INCREF(Py_None);
            result = Py_None;
        }
        else result = nk_scalar_buffer_to_py_number(&max_buf, max_dtype);
    }
    else result = reduce_axis_dispatch(&view, &parsed, &out_dtype, 1, max_slice);
    PyBuffer_Release(&buffer);
    return result;
}

PyObject *api_argmin(PyObject *self, PyObject *const *args, Py_ssize_t const nargs, PyObject *kwnames) {
    nk_unused_(self);
    if (nargs < 1) return (PyErr_SetString(PyExc_TypeError, "argmin() requires at least 1 argument"), NULL);
    if (PyObject_TypeCheck(args[0], TensorType)) return Tensor_argmin(args[0], args + 1, nargs - 1, kwnames);

    Py_buffer buffer;
    nk_buffer_backing_t backing;
    nk_tensor_view_t view;
    if (!tensor_view_from_object(args[0], nk_dtype_unknown_k, &buffer, &backing, &view)) return NULL;
    reduce_args_t parsed;
    if (parse_reduce_kwargs(args + 1, nargs - 1, kwnames, view.rank, &parsed) < 0) {
        PyBuffer_Release(&buffer);
        return NULL;
    }
    if (parsed.axis_count > 1) {
        PyBuffer_Release(&buffer);
        return (PyErr_SetString(PyExc_TypeError, "argmin does not support tuple axis"), NULL);
    }
    Py_ssize_t shape[NUMKONG_TENSOR_MAX_RANK];
    if (!reduce_view_as_dtype(&view, parsed.dtype_override, shape)) {
        PyBuffer_Release(&buffer);
        return NULL;
    }

    nk_dtype_t const out_dtype = nk_i64_k;
    PyObject *result;
    if (!parsed.axis_count && !parsed.out_count) {
        nk_scalar_buffer_t min_buf, max_buf;
        nk_dtype_t min_dtype, max_dtype;
        size_t min_idx, max_idx;
        if (impl_reduce_minmax(&view, parsed.capabilities, parsed.stream.handle, &min_buf, &min_dtype, &min_idx,
                               &max_buf, &max_dtype, &max_idx) < 0)
            result = NULL;
        else if (min_idx == NUMKONG_SIZE_MAX) {
            Py_INCREF(Py_None);
            result = Py_None;
        }
        else result = PyLong_FromSsize_t((Py_ssize_t)min_idx);
    }
    else result = reduce_axis_dispatch(&view, &parsed, &out_dtype, 1, argmin_slice);
    PyBuffer_Release(&buffer);
    return result;
}

PyObject *api_argmax(PyObject *self, PyObject *const *args, Py_ssize_t const nargs, PyObject *kwnames) {
    nk_unused_(self);
    if (nargs < 1) return (PyErr_SetString(PyExc_TypeError, "argmax() requires at least 1 argument"), NULL);
    if (PyObject_TypeCheck(args[0], TensorType)) return Tensor_argmax(args[0], args + 1, nargs - 1, kwnames);

    Py_buffer buffer;
    nk_buffer_backing_t backing;
    nk_tensor_view_t view;
    if (!tensor_view_from_object(args[0], nk_dtype_unknown_k, &buffer, &backing, &view)) return NULL;
    reduce_args_t parsed;
    if (parse_reduce_kwargs(args + 1, nargs - 1, kwnames, view.rank, &parsed) < 0) {
        PyBuffer_Release(&buffer);
        return NULL;
    }
    if (parsed.axis_count > 1) {
        PyBuffer_Release(&buffer);
        return (PyErr_SetString(PyExc_TypeError, "argmax does not support tuple axis"), NULL);
    }
    Py_ssize_t shape[NUMKONG_TENSOR_MAX_RANK];
    if (!reduce_view_as_dtype(&view, parsed.dtype_override, shape)) {
        PyBuffer_Release(&buffer);
        return NULL;
    }

    nk_dtype_t const out_dtype = nk_i64_k;
    PyObject *result;
    if (!parsed.axis_count && !parsed.out_count) {
        nk_scalar_buffer_t min_buf, max_buf;
        nk_dtype_t min_dtype, max_dtype;
        size_t min_idx, max_idx;
        if (impl_reduce_minmax(&view, parsed.capabilities, parsed.stream.handle, &min_buf, &min_dtype, &min_idx,
                               &max_buf, &max_dtype, &max_idx) < 0)
            result = NULL;
        else if (max_idx == NUMKONG_SIZE_MAX) {
            Py_INCREF(Py_None);
            result = Py_None;
        }
        else result = PyLong_FromSsize_t((Py_ssize_t)max_idx);
    }
    else result = reduce_axis_dispatch(&view, &parsed, &out_dtype, 1, argmax_slice);
    PyBuffer_Release(&buffer);
    return result;
}

int elementwise_prepare_out(                                                    //
    PyObject *out_obj, Py_buffer *out_buffer, nk_buffer_backing_t *out_backing, //
    Py_buffer const **inputs, size_t input_count, nk_dtype_t dtype,             //
    nk_byte_t **result_data, Py_ssize_t *result_strides, int *contiguous_tail,  //
    PyObject **return_obj, int on_gpu) {

    Py_buffer const *a = inputs[0];
    int const rank = a->ndim;

    // Fresh allocation: output is fully contiguous, so the input operands bound the tail.
    if (!out_obj || out_obj == Py_None) {
        Tensor *result_tensor = Tensor_new(dtype, (size_t)rank, a->shape);
        if (!result_tensor) return 0;
        *return_obj = (PyObject *)result_tensor;
        *result_data = result_tensor->data;
        compute_contiguous_strides((size_t)rank, a->shape, dtype, result_strides);
        *contiguous_tail = (int)shared_contiguous_tail_dimensions(inputs, input_count, (size_t)rank);
        return 1;
    }

    // In-place: the (possibly strided) out buffer joins the operand set that bounds the tail.
    if (!nk_py_buffer_from_object(out_obj, PyBUF_RECORDS, on_gpu, out_buffer, out_backing)) return 0;
    if (!buffers_shapes_match(a, out_buffer)) return 0;
    nk_dtype_t out_dtype = resolve_nk_dtype_in_py_buffer(out_buffer);
    if (out_dtype != dtype) {
        PyErr_Format(PyExc_TypeError, "out dtype '%s' must match the compute dtype '%s'",
                     nk_dtype_to_pybuffer_typestr(out_dtype), nk_dtype_to_pybuffer_typestr(dtype));
        return 0;
    }
    *result_data = out_buffer->buf;
    for (int dim = 0; dim < rank; ++dim) result_strides[dim] = out_buffer->strides[dim];

    Py_buffer const *operands[4]; // inputs (≤3) + out
    for (size_t i = 0; i < input_count; ++i) operands[i] = inputs[i];
    operands[input_count] = out_buffer;
    *contiguous_tail = (int)shared_contiguous_tail_dimensions(operands, input_count + 1, (size_t)rank);

    *return_obj = Py_None;
    Py_INCREF(Py_None);
    return 1;
}
