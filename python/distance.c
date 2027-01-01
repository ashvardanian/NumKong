/**
 *  @file python/distance.c
 *  @author Ash Vardanian
 *  @date September 1, 2024
 *  @brief Distance metric implementations for NumKong Python bindings.
 *
 *  Extracted from numkong.c. Contains all distance-metric API functions, pointer-access wrappers,
 *  cdist, and supporting implement_* helpers.
 */
#include "distance.h" // `api_euclidean`
#include "each.h"     // `each_split_run`, `each_rows_shared`
#include "parallel.h" // `nk_parallel_dots_pack`, `nk_parallel_dots_packed`, `nk_parallel_dots_symmetric`
#include "tensor.h"   // `Tensor`, `Tensor_new`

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
 *  @brief Parse a Python tensor object into nk_matrix_or_vector_view_t.
 *
 *  Extracts buffer information from any Python object supporting the buffer protocol or
 *  __array_interface__. Validates that the tensor is 1D or 2D with contiguous rows.
 *
 *  @param[in] object Python object supporting buffer protocol.
 *  @param[in] flags As in @c nk_py_buffer_from_object.
 *  @param[in] dtype_hint Override dtype; nk_dtype_unknown_k to infer from buffer format.
 *  @param[out] buffer Output Py_buffer (caller must release with PyBuffer_Release).
 *  @param[out] backing Backing storage for shape/strides.
 *  @param[out] parsed Output nk_matrix_or_vector_view_t with extracted metadata.
 *  @return 1 on success, 0 on failure (Python exception set).
 */
static int matrix_or_vector_from_object(PyObject *object, int flags, nk_dtype_t dtype_hint, Py_buffer *buffer,
                                        nk_buffer_backing_t *backing, nk_matrix_or_vector_view_t *parsed) {
    if (!nk_py_buffer_from_object(object, flags, 0, buffer, backing)) return 0;

    if (buffer->ndim > NUMKONG_TENSOR_MAX_RANK) {
        PyErr_Format(PyExc_ValueError, "Tensor rank %d exceeds maximum supported rank %d", buffer->ndim,
                     NUMKONG_TENSOR_MAX_RANK);
        PyBuffer_Release(buffer);
        return 0;
    }

    // Real storage also holds complex values as interleaved components, two stored elements each
    int const interleaved = nk_dtype_family(dtype_hint) == nk_dtype_family_complex_float_k &&
                            (Py_ssize_t)nk_dtype_bytes_per_value(dtype_hint) == 2 * buffer->itemsize;
    if (!interleaved && !check_item_size(dtype_hint, buffer->itemsize)) {
        PyBuffer_Release(buffer);
        return 0;
    }

    parsed->data = buffer->buf;
    parsed->scales = NULL, parsed->scales_row_stride = 0, parsed->tensor_scale = NULL;
    if (dtype_hint != nk_dtype_unknown_k) { parsed->dtype = dtype_hint; }
    else {
        parsed->dtype = resolve_nk_dtype_in_py_buffer(buffer);
        if (parsed->dtype == nk_dtype_unknown_k) {
            PyErr_Format(PyExc_ValueError, "Unsupported '%s' dtype specifier", buffer->format);
            PyBuffer_Release(buffer);
            return 0;
        }
    }

    parsed->rank = buffer->ndim;
    if (buffer->ndim == 1) {
        // `!=` also rejects negative or zero strides, which would walk off the buffer
        if (buffer->shape[0] > 1 && buffer->strides[0] != buffer->itemsize) {
            PyErr_SetString(PyExc_ValueError, "Input vectors must be contiguous, check with `X.__array_interface__`");
            PyBuffer_Release(buffer);
            return 0;
        }
        parsed->columns = buffer->shape[0];
        parsed->rows = 1;
        parsed->row_stride = 0;
    }
    else if (buffer->ndim == 2) {
        // The inner axis must be contiguous, and the row stride, walked forward, non-negative
        int const inner_non_contiguous = buffer->shape[1] > 1 && buffer->strides[1] != buffer->itemsize;
        int const row_stride_negative = buffer->shape[0] > 1 && buffer->strides[0] < 0;
        if (inner_non_contiguous || row_stride_negative) {
            PyErr_SetString(PyExc_ValueError, "Input vectors must be contiguous, check with `X.__array_interface__`");
            PyBuffer_Release(buffer);
            return 0;
        }
        parsed->columns = buffer->shape[1];
        parsed->rows = buffer->shape[0];
        parsed->row_stride = buffer->strides[0];
    }
    // Only an output can hold its one value without dimensions
    else if (buffer->ndim == 0 && (flags & PyBUF_WRITABLE)) {
        parsed->columns = parsed->rows = 1;
        parsed->row_stride = 0;
    }
    else {
        PyErr_SetString(PyExc_ValueError, "Input tensors must be 1D or 2D");
        PyBuffer_Release(buffer);
        return 0;
    }

    return 1;
}

/** The rows of a pairwise kernel, which can also be block-scaled. */
static int distance_operand_from_object(PyObject *object, nk_dtype_t dtype_hint, Py_buffer *buffer,
                                        nk_buffer_backing_t *backing, nk_matrix_or_vector_view_t *parsed) {
    if (!PyObject_TypeCheck(object, BlockScaledTensorType))
        return check_plain_dtype(dtype_hint) &&
               matrix_or_vector_from_object(object, PyBUF_RECORDS_RO, dtype_hint, buffer, backing, parsed);
    BlockScaledTensor const *const scaled = (BlockScaledTensor const *)object;
    Tensor const *const elements = scaled->elements, *const scales = scaled->block_scales;
    if (!tensor_on_host(elements) || !tensor_on_host(scales)) return 0;
    if (elements->rank != 1 && elements->rank != 2) {
        PyErr_SetString(PyExc_ValueError, "Input tensors must be 1D or 2D");
        return 0;
    }
    if (dtype_hint != nk_dtype_unknown_k && dtype_hint != scaled->dtype) {
        PyErr_SetString(PyExc_TypeError, "dtype= cannot reinterpret a BlockScaledTensor");
        return 0;
    }
    int const matrix = elements->rank == 2;
    parsed->data = elements->data, parsed->dtype = scaled->dtype, parsed->rank = elements->rank;
    parsed->rows = matrix ? (size_t)elements->shape[0] : 1, parsed->columns = (size_t)elements->shape[matrix];
    parsed->row_stride = matrix ? (size_t)elements->strides[0] : 0;
    parsed->scales = scales->data, parsed->scales_row_stride = matrix ? (size_t)scales->strides[0] : 0;
    parsed->tensor_scale = scaled->has_tensor_scale ? &scaled->tensor_scale : NULL;
    return 1;
}

/** Row @p row as its kernel reads it: its first element, or both planes held by @p storage. */
static void const *row_operand(nk_matrix_or_vector_view_t const *rows, size_t row, block_scaled_reference_t *storage) {
    nk_byte_t const *const elements = rows->data + row * rows->row_stride;
    if (!rows->scales) return elements;
    return block_scaled_source(rows->dtype, elements, rows->scales + row * rows->scales_row_stride, rows->tensor_scale,
                               storage);
}

/** Bytes a row of @p view spans, read as @p columns values of @p dtype. */
static each_rows_span_t rows_span_(nk_matrix_or_vector_view_t const *view, size_t columns, nk_dtype_t dtype) {
    nk_size_t const width = nk_size_divide_round_up_(columns * nk_dtype_bits(dtype), NUMKONG_BITS_PER_BYTE);
    return (each_rows_span_t) {view->data, view->rows, width, (Py_ssize_t)view->row_stride};
}

/** Bytes of block scales behind @p view, at most one for each of @p columns elements. */
static each_rows_span_t scales_span_(nk_matrix_or_vector_view_t const *view, size_t columns) {
    return (each_rows_span_t) {view->scales, view->rows, columns, (Py_ssize_t)view->scales_row_stride};
}

/** One distance per row, sliced by rows, where a one-row operand pairs with all of the other. */
typedef struct {
    each_split_t split;
    nk_metric_dense_punned_t metric;
    nk_matrix_or_vector_view_t const *a, *b;
    nk_size_t columns;
    nk_dtype_t kernel_out_dtype, out_dtype;
    nk_byte_t *out;
    nk_size_t out_stride;
    nk_stream_t stream;
} row_distances_t;

static nk_status_t row_distances_slice_(each_split_t const *split, nk_size_t begin, nk_size_t end) {
    row_distances_t const *call = (row_distances_t const *)split;
    block_scaled_reference_t a_reference, b_reference;
    for (nk_size_t i = begin; i < end; ++i) {
        nk_scalar_buffer_t result;
        nk_status_t const status = call->metric(row_operand(call->a, call->a->rows == 1 ? 0 : i, &a_reference),
                                                row_operand(call->b, call->b->rows == 1 ? 0 : i, &b_reference),
                                                call->columns, &result, call->stream);
        if (status != nk_success_k) return status;
        nk_scalar_buffer_export(&result, call->kernel_out_dtype, call->out + i * call->out_stride, call->out_dtype);
    }
    return nk_success_k;
}

static PyObject *implement_dense_metric( //
    nk_kernel_kind_t metric_kind,        //
    PyObject *const *args, Py_ssize_t const positional_args_count, PyObject *args_names_tuple) {

    PyObject *return_obj = NULL;

    // This function accepts up to 7 arguments:
    PyObject *a_obj = NULL;         // Required object, positional-only
    PyObject *b_obj = NULL;         // Required object, positional-only
    PyObject *dtype_obj = NULL;     // Optional object, "dtype" keyword or positional
    PyObject *out_obj = NULL;       // Optional object, "out" keyword-only
    PyObject *out_dtype_obj = NULL; // Optional object, "out_dtype" keyword-only

    // Once parsed, the arguments will be stored in these variables:
    nk_dtype_t dtype = nk_dtype_unknown_k, out_dtype = nk_dtype_unknown_k;
    nk_capability_t capabilities = nk_cap_cpus_k;
    nk_stream_or_threads_t stream = {NULL, 0};
    Py_buffer a_buffer, b_buffer, out_buffer;
    nk_matrix_or_vector_view_t a_parsed, b_parsed, out_parsed;
    memset(&a_buffer, 0, sizeof(Py_buffer));
    memset(&b_buffer, 0, sizeof(Py_buffer));
    memset(&out_buffer, 0, sizeof(Py_buffer));

    // Parse the arguments
    Py_ssize_t const args_names_count = args_names_tuple ? PyTuple_Size(args_names_tuple) : 0;
    Py_ssize_t const args_count = positional_args_count + args_names_count;
    if (args_count < 2 || args_count > 7) {
        PyErr_Format(PyExc_TypeError, "Function expects 2-7 arguments, got %zd", args_count);
        return NULL;
    }
    if (positional_args_count > 3) {
        PyErr_Format(PyExc_TypeError, "Only first 3 arguments can be positional, received %zd", positional_args_count);
        return NULL;
    }

    // Positional-only arguments (first and second matrix)
    a_obj = args[0];
    b_obj = args[1];

    // Positional or keyword arguments (dtype)
    if (positional_args_count == 3) dtype_obj = args[2];

    // The rest of the arguments must be checked in the keyword dictionary:
    for (Py_ssize_t args_names_tuple_progress = 0, args_progress = positional_args_count;
         args_names_tuple_progress < args_names_count; ++args_progress, ++args_names_tuple_progress) {
        PyObject *const key = PyTuple_GetItem(args_names_tuple, args_names_tuple_progress);
        PyObject *const value = args[args_progress];
        if (PyUnicode_CompareWithASCIIString(key, "dtype") == 0 && !dtype_obj) { dtype_obj = value; }
        else if (PyUnicode_CompareWithASCIIString(key, "out") == 0 && !out_obj) { out_obj = value; }
        else if (PyUnicode_CompareWithASCIIString(key, "out_dtype") == 0 && !out_dtype_obj) { out_dtype_obj = value; }
        else if (!parse_dispatch_keyword(key, value, &capabilities, &stream)) return NULL;
    }
    if (out_obj == Py_None) out_obj = NULL;
    if (!check_cpu_dispatch(capabilities, &stream)) return NULL;

    // Convert `dtype_obj` to `dtype`
    if (dtype_obj && dtype_obj != Py_None) {
        dtype = nk_py_dtype_from_object(dtype_obj);
        if (dtype == nk_dtype_unknown_k) return NULL;
    }

    // Convert `out_dtype_obj` to `out_dtype`
    if (out_dtype_obj && out_dtype_obj != Py_None) {
        out_dtype = nk_py_dtype_from_object(out_dtype_obj);
        if (out_dtype == nk_dtype_unknown_k) return NULL;
    }

    // Convert `a_obj` to `a_buffer` and to `a_parsed`. Same for `b_obj` and `out_obj`.
    nk_buffer_backing_t a_backing, b_backing, out_backing;
    if (!distance_operand_from_object(a_obj, dtype, &a_buffer, &a_backing, &a_parsed) ||
        !distance_operand_from_object(b_obj, dtype, &b_buffer, &b_backing, &b_parsed))
        goto cleanup;
    if (out_obj && !matrix_or_vector_from_object(out_obj, PyBUF_RECORDS, nk_dtype_unknown_k, &out_buffer, &out_backing,
                                                 &out_parsed))
        goto cleanup;

    // Check dimensions
    if (a_parsed.columns != b_parsed.columns) {
        PyErr_SetString(PyExc_ValueError, "Vector dimensions don't match");
        goto cleanup;
    }
    if (a_parsed.rows == 0 || b_parsed.rows == 0) {
        PyErr_SetString(PyExc_ValueError, "Collections can't be empty");
        goto cleanup;
    }
    if (a_parsed.rows > 1 && b_parsed.rows > 1 && a_parsed.rows != b_parsed.rows) {
        PyErr_SetString(PyExc_ValueError, "Collections must have the same number of elements or just one element");
        goto cleanup;
    }

    // Check data types
    if (a_parsed.dtype != b_parsed.dtype || //
        a_parsed.dtype == nk_dtype_unknown_k || b_parsed.dtype == nk_dtype_unknown_k) {
        PyErr_SetString(PyExc_TypeError, "Input tensors must have matching dtypes, check with `X.__array_interface__`");
        goto cleanup;
    }
    if (dtype == nk_dtype_unknown_k) dtype = a_parsed.dtype;

    // When a dtype override reinterprets elements at a different width, rescale dimensions.
    size_t a_columns = a_parsed.columns, b_columns = b_parsed.columns;
    {
        nk_size_t from_bits = (nk_size_t)a_buffer.itemsize * NUMKONG_BITS_PER_BYTE;
        nk_size_t to_bits = nk_dtype_bits(dtype);
        if (from_bits && to_bits && from_bits != to_bits) {
            a_columns = a_columns * from_bits / to_bits;
            b_columns = b_columns * from_bits / to_bits;
        }
    }

    // Inference order for the output type:
    // 1. `out_dtype` named argument, if defined
    // 2. `out.dtype` attribute, if `out` is passed
    // 3. double precision float (or its complex variant)
    if (out_dtype == nk_dtype_unknown_k) {
        if (out_obj) { out_dtype = out_parsed.dtype; }
        else { out_dtype = (nk_dtype_family(dtype) == nk_dtype_family_complex_float_k) ? nk_f64c_k : nk_f64_k; }
    }

    // Make sure the return dtype is complex if the input dtype is complex, and the same for real numbers
    if (out_dtype != nk_dtype_unknown_k) {
        if ((nk_dtype_family(dtype) == nk_dtype_family_complex_float_k) !=
            (nk_dtype_family(out_dtype) == nk_dtype_family_complex_float_k)) {
            PyErr_SetString(PyExc_ValueError,
                            "If the input dtype is complex, the return dtype must be complex, and same for real.");
            goto cleanup;
        }
    }

    // Check if the downcasting to provided dtype is supported
    {
        nk_scalar_buffer_t probe;
        probe.f64c.real = 0, probe.f64c.imag = 0;
        if (nk_scalar_buffer_cast(&probe, nk_f64c_k, &probe, out_dtype) != nk_success_k) {
            PyErr_SetString(PyExc_ValueError, "Exporting to the provided dtype is not supported");
            goto cleanup;
        }
    }

    // Look up the metric and the capability
    nk_metric_dense_punned_t metric = NULL;
    nk_capability_t capability = nk_cap_serial_k;
    nk_status_t const found = nk_find_kernel_punned(metric_kind, dtype, capabilities, (nk_kernel_punned_t *)&metric,
                                                    &capability);
    if (!check_status(found)) goto cleanup;

    // If the distance is computed between two vectors, rather than matrices, return a scalar
    nk_dtype_t const kernel_out_dtype = nk_kernel_output_dtype(metric_kind, dtype);
    block_scaled_reference_t a_reference, b_reference;
    int const two_vectors = a_parsed.rank == 1 && b_parsed.rank == 1;
    if (two_vectors && !out_obj) {
        nk_scalar_buffer_t distance;
        if (check_status(metric(row_operand(&a_parsed, 0, &a_reference), row_operand(&b_parsed, 0, &b_reference),
                                a_columns, &distance, stream.handle)))
            return_obj = nk_scalar_buffer_to_py_number(&distance, kernel_out_dtype);
        goto cleanup;
    }

    // We take the maximum of the two counts, because if only one entry is present in one of the arrays,
    // all distances will be computed against that single entry.
    size_t const count_pairs = a_parsed.rows > b_parsed.rows ? a_parsed.rows : b_parsed.rows;
    nk_byte_t *distances_start = NULL;
    size_t distances_stride = 0;

    // Allocate the output matrix if it wasn't provided
    if (!out_obj) {
        Py_ssize_t dense_shape[1] = {(Py_ssize_t)count_pairs};
        Tensor *distances_obj = Tensor_new(out_dtype, 1, dense_shape);
        if (!distances_obj) { goto cleanup; }
        return_obj = (PyObject *)distances_obj;
        distances_start = distances_obj->data;
        distances_stride = distances_obj->strides[0];
    }
    else {
        if (two_vectors && (out_parsed.rows != 1 || out_parsed.columns != 1)) {
            PyErr_SetString(PyExc_ValueError, "Output tensor for two vectors must hold exactly one element");
            goto cleanup;
        }
        // The result is `count_pairs` values written along axis 0; reject an output that is rank-0
        // (no `strides[0]`/`shape[0]`) or too small to hold them, rather than overflowing its buffer.
        if (!two_vectors && (out_buffer.ndim < 1 || (size_t)out_buffer.shape[0] < count_pairs)) {
            PyErr_Format(PyExc_ValueError, "Output tensor must be at least 1-D with %zu or more elements along axis 0",
                         count_pairs);
            goto cleanup;
        }
        if (nk_dtype_bytes_per_value(out_parsed.dtype) != nk_dtype_bytes_per_value(out_dtype)) {
            PyErr_Format( //
                PyExc_LookupError,
                "Output tensor scalar type must be compatible with the output type ('%s' and '%s'/'%s')",
                nk_dtype_to_pybuffer_typestr(out_dtype), out_buffer.format ? out_buffer.format : "nil",
                nk_dtype_to_pybuffer_typestr(out_parsed.dtype));
            goto cleanup;
        }
        distances_start = out_parsed.data;
        distances_stride = two_vectors ? 0 : out_buffer.strides[0];
        //? Logic suggests to return `None` in in-place mode...
        //? SciPy decided differently.
        return_obj = Py_None;
        Py_INCREF(Py_None);
    }

    row_distances_t const call = {
        .split = {row_distances_slice_, count_pairs, each_rows_tile(a_columns)},
        .metric = metric,
        .a = &a_parsed,
        .b = &b_parsed,
        .columns = a_columns,
        .kernel_out_dtype = kernel_out_dtype,
        .out_dtype = out_dtype,
        .out = distances_start,
        .out_stride = distances_stride,
        .stream = stream.handle,
    };
    each_rows_span_t const distances = {distances_start, count_pairs, nk_dtype_bytes_per_value(out_dtype),
                                        (Py_ssize_t)distances_stride};
    each_rows_span_t const inputs[] = {rows_span_(&a_parsed, a_columns, dtype), rows_span_(&b_parsed, b_columns, dtype),
                                       scales_span_(&a_parsed, a_columns), scales_span_(&b_parsed, b_columns)};
    PyThreadState *save = PyEval_SaveThread();
    nk_status_t const status = each_split_run(&call.split, each_rows_shared(distances, inputs, 4) ? 1 : stream.threads);
    PyEval_RestoreThread(save);
    if (!check_status(status)) Py_CLEAR(return_obj);

cleanup:
    PyBuffer_Release(&a_buffer);
    PyBuffer_Release(&b_buffer);
    PyBuffer_Release(&out_buffer);
    return return_obj;
}

static PyObject *implement_curved_metric( //
    nk_kernel_kind_t metric_kind,         //
    PyObject *const *args, Py_ssize_t const positional_args_count, PyObject *args_names_tuple) {

    PyObject *return_obj = NULL;

    // This function accepts up to 6 arguments:
    PyObject *a_obj = NULL;     // Required object, positional-only
    PyObject *b_obj = NULL;     // Required object, positional-only
    PyObject *c_obj = NULL;     // Required object, positional-only
    PyObject *dtype_obj = NULL; // Optional object, "dtype" keyword or positional

    // Once parsed, the arguments will be stored in these variables:
    nk_dtype_t dtype = nk_dtype_unknown_k;
    nk_capability_t capabilities = nk_cap_cpus_k;
    nk_stream_or_threads_t stream = {NULL, 0};
    Py_buffer a_buffer, b_buffer, c_buffer;
    nk_matrix_or_vector_view_t a_parsed, b_parsed, c_parsed;
    memset(&a_buffer, 0, sizeof(Py_buffer));
    memset(&b_buffer, 0, sizeof(Py_buffer));
    memset(&c_buffer, 0, sizeof(Py_buffer));

    // Parse the arguments
    Py_ssize_t const args_names_count = args_names_tuple ? PyTuple_Size(args_names_tuple) : 0;
    Py_ssize_t const args_count = positional_args_count + args_names_count;
    if (positional_args_count < 3 || args_count > 6) {
        PyErr_Format(PyExc_TypeError, "Expected three positional operands and up to three options, got %zd arguments",
                     args_count);
        return NULL;
    }
    if (positional_args_count > 4) {
        PyErr_Format(PyExc_TypeError, "Only first 4 arguments can be positional, received %zd", positional_args_count);
        return NULL;
    }

    // Positional-only arguments (first, second, and third matrix)
    a_obj = args[0];
    b_obj = args[1];
    c_obj = args[2];

    // Positional or keyword arguments (dtype)
    if (positional_args_count == 4) dtype_obj = args[3];

    // The rest of the arguments must be checked in the keyword dictionary:
    for (Py_ssize_t args_names_tuple_progress = 0, args_progress = positional_args_count;
         args_names_tuple_progress < args_names_count; ++args_progress, ++args_names_tuple_progress) {
        PyObject *const key = PyTuple_GetItem(args_names_tuple, args_names_tuple_progress);
        PyObject *const value = args[args_progress];
        if (PyUnicode_CompareWithASCIIString(key, "dtype") == 0 && !dtype_obj) { dtype_obj = value; }
        else if (!parse_dispatch_keyword(key, value, &capabilities, &stream)) return NULL;
    }
    if (!check_cpu_dispatch(capabilities, &stream)) return NULL;

    // Convert `dtype_obj` to `dtype`
    if (dtype_obj && dtype_obj != Py_None) {
        dtype = nk_py_dtype_from_object(dtype_obj);
        if (dtype == nk_dtype_unknown_k) return NULL;
    }

    // Convert `a_obj` to `a_buffer` and to `a_parsed`. Same for `b_obj` and `c_obj`.
    nk_buffer_backing_t a_backing, b_backing, c_backing;
    if (!matrix_or_vector_from_object(a_obj, PyBUF_RECORDS_RO, dtype, &a_buffer, &a_backing, &a_parsed) ||
        !matrix_or_vector_from_object(b_obj, PyBUF_RECORDS_RO, dtype, &b_buffer, &b_backing, &b_parsed) ||
        !matrix_or_vector_from_object(c_obj, PyBUF_RECORDS_RO, dtype, &c_buffer, &c_backing, &c_parsed))
        goto cleanup;

    // Check dimensions
    if (a_parsed.rank != 1 || b_parsed.rank != 1) {
        PyErr_SetString(PyExc_ValueError, "First and second argument must be vectors");
        goto cleanup;
    }
    if (c_parsed.rank != 2) {
        PyErr_SetString(PyExc_ValueError, "Third argument must be a matrix (rank-2 tensor)");
        goto cleanup;
    }
    nk_size_t const depth = a_parsed.columns;
    if (!depth || b_parsed.columns != depth || c_parsed.rows != depth || c_parsed.columns != depth) {
        PyErr_SetString(PyExc_ValueError, "Expected two nonempty vectors of length d and a d by d matrix");
        goto cleanup;
    }
    if (!PyBuffer_IsContiguous(&c_buffer, 'C')) {
        PyErr_SetString(PyExc_ValueError, "The metric matrix must be C-contiguous");
        goto cleanup;
    }

    // Check data types
    if (a_parsed.dtype != b_parsed.dtype || a_parsed.dtype != c_parsed.dtype || a_parsed.dtype == nk_dtype_unknown_k ||
        b_parsed.dtype == nk_dtype_unknown_k || c_parsed.dtype == nk_dtype_unknown_k) {
        PyErr_SetString(PyExc_TypeError, "Input tensors must have matching dtypes, check with `X.__array_interface__`");
        goto cleanup;
    }
    if (dtype == nk_dtype_unknown_k) dtype = a_parsed.dtype;

    if (!check_item_size(dtype, a_buffer.itemsize) || !check_item_size(dtype, b_buffer.itemsize) ||
        !check_item_size(dtype, c_buffer.itemsize))
        goto cleanup;

    // Look up the metric and the capability
    nk_metric_curved_punned_t metric = NULL;
    nk_capability_t capability = nk_cap_serial_k;
    nk_status_t const found = nk_find_kernel_punned(metric_kind, dtype, capabilities, (nk_kernel_punned_t *)&metric,
                                                    &capability);
    if (!check_status(found)) goto cleanup;

    // Return a scalar
    nk_dtype_t const kernel_out_dtype = nk_kernel_output_dtype(metric_kind, dtype);
    nk_scalar_buffer_t distance;
    if (check_status(metric(a_parsed.data, b_parsed.data, c_parsed.data, depth, &distance, stream.handle)))
        return_obj = nk_scalar_buffer_to_py_number(&distance, kernel_out_dtype);

cleanup:
    PyBuffer_Release(&a_buffer);
    PyBuffer_Release(&b_buffer);
    PyBuffer_Release(&c_buffer);
    return return_obj;
}

static PyObject *implement_sparse_metric( //
    nk_kernel_kind_t metric_kind,         //
    PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    if (nargs != 2) {
        PyErr_SetString(PyExc_TypeError, "Function expects only 2 positional arguments");
        return NULL;
    }
    nk_capability_t capabilities = nk_cap_cpus_k;
    nk_stream_or_threads_t stream = {NULL, 0};
    Py_ssize_t const kwnames_count = kwnames ? PyTuple_Size(kwnames) : 0;
    for (Py_ssize_t i = 0; i < kwnames_count; ++i)
        if (!parse_dispatch_keyword(PyTuple_GetItem(kwnames, i), args[nargs + i], &capabilities, &stream)) return NULL;
    if (!check_cpu_dispatch(capabilities, &stream)) return NULL;

    PyObject *return_obj = NULL;
    PyObject *a_obj = args[0];
    PyObject *b_obj = args[1];

    Py_buffer a_buffer, b_buffer;
    nk_matrix_or_vector_view_t a_parsed, b_parsed;
    nk_buffer_backing_t a_backing, b_backing;
    memset(&a_buffer, 0, sizeof(Py_buffer));
    memset(&b_buffer, 0, sizeof(Py_buffer));
    if (!matrix_or_vector_from_object(a_obj, PyBUF_RECORDS_RO, nk_dtype_unknown_k, &a_buffer, &a_backing, &a_parsed) ||
        !matrix_or_vector_from_object(b_obj, PyBUF_RECORDS_RO, nk_dtype_unknown_k, &b_buffer, &b_backing, &b_parsed))
        goto cleanup;

    // Check dimensions
    if (a_parsed.rank != 1 || b_parsed.rank != 1) {
        PyErr_SetString(PyExc_ValueError, "First and second argument must be vectors");
        goto cleanup;
    }

    // Check data types
    if (a_parsed.dtype != b_parsed.dtype && a_parsed.dtype != nk_dtype_unknown_k &&
        b_parsed.dtype != nk_dtype_unknown_k) {
        PyErr_SetString(PyExc_TypeError, "Input tensors must have matching dtypes, check with `X.__array_interface__`");
        goto cleanup;
    }

    nk_dtype_t dtype = a_parsed.dtype;
    nk_sparse_intersect_punned_t metric = NULL;
    nk_capability_t capability = nk_cap_serial_k;
    nk_status_t const found = nk_find_kernel_punned(metric_kind, dtype, capabilities, (nk_kernel_punned_t *)&metric,
                                                    &capability);
    if (!check_status(found)) goto cleanup;

    nk_size_t count = 0;
    if (check_status(
            metric(a_parsed.data, b_parsed.data, a_parsed.columns, b_parsed.columns, NULL, &count, stream.handle)))
        return_obj = PyLong_FromSize_t(count);

cleanup:
    PyBuffer_Release(&a_buffer);
    PyBuffer_Release(&b_buffer);
    return return_obj;
}

/**
 *  @brief Map a pairwise metric kind to its batch (packed + symmetric) kernel kinds.
 *  @return 1 if batch kernels exist for this metric, 0 otherwise.
 */
static int metric_to_batch_kinds( //
    nk_kernel_kind_t metric_kind, //
    nk_kernel_kind_t *packed_kind, nk_kernel_kind_t *symmetric_kind) {
    switch (metric_kind) {
    case nk_kernel_dot_k:
        *packed_kind = nk_kernel_dots_packed_k;
        *symmetric_kind = nk_kernel_dots_symmetric_k;
        return 1;
    case nk_kernel_angular_k:
        *packed_kind = nk_kernel_angulars_packed_k;
        *symmetric_kind = nk_kernel_angulars_symmetric_k;
        return 1;
    case nk_kernel_euclidean_k:
        *packed_kind = nk_kernel_euclideans_packed_k;
        *symmetric_kind = nk_kernel_euclideans_symmetric_k;
        return 1;
    case nk_kernel_hamming_k:
        *packed_kind = nk_kernel_hammings_packed_k;
        *symmetric_kind = nk_kernel_hammings_symmetric_k;
        return 1;
    case nk_kernel_jaccard_k:
        *packed_kind = nk_kernel_jaccards_packed_k;
        *symmetric_kind = nk_kernel_jaccards_symmetric_k;
        return 1;
    default: return 0;
    }
}

/** Every pair of rows through a scalar metric, sliced by rows of A. */
typedef struct {
    each_split_t split;
    nk_metric_dense_punned_t metric;
    nk_byte_t const *a, *b;
    nk_size_t a_stride, b_stride, b_count, columns;
    nk_dtype_t kernel_out_dtype, out_dtype;
    nk_byte_t *out;
    nk_size_t out_row_stride, out_column_stride;
    int is_symmetric;
    nk_stream_t stream;
} pairwise_distances_t;

static nk_status_t pairwise_distances_slice_(each_split_t const *split, nk_size_t begin, nk_size_t end) {
    pairwise_distances_t const *call = (pairwise_distances_t const *)split;
    for (nk_size_t i = begin; i < end; ++i)
        for (nk_size_t j = call->is_symmetric ? i : 0; j < call->b_count; ++j) {
            nk_scalar_buffer_t result;
            nk_status_t const status = call->metric(call->a + i * call->a_stride, call->b + j * call->b_stride,
                                                    call->columns, &result, call->stream);
            if (status != nk_success_k) return status;
            nk_scalar_buffer_export(&result, call->kernel_out_dtype,
                                    call->out + i * call->out_row_stride + j * call->out_column_stride,
                                    call->out_dtype);
            // The pair's slice alone writes both of its values, so slices never share one
            if (call->is_symmetric)
                nk_scalar_buffer_export(&result, call->kernel_out_dtype,
                                        call->out + j * call->out_row_stride + i * call->out_column_stride,
                                        call->out_dtype);
        }
    return nk_success_k;
}

/** Batch symmetric path: compute C = A × Aᵀ via a SIMD-optimized symmetric kernel. */
static nk_status_t cdist_batch_symmetric(                              //
    nk_kernel_kind_t symmetric_kind, nk_dtype_t dtype,                 //
    nk_capability_t capabilities, nk_stream_or_threads_t stream,       //
    nk_byte_t const *vectors, nk_size_t vector_count, nk_size_t depth, //
    nk_size_t vectors_stride, nk_byte_t *result, nk_size_t result_stride) {
    nk_dots_symmetric_punned_t kernel = NULL;
    nk_capability_t cap = nk_cap_serial_k;
    nk_status_t const status = nk_find_kernel_punned(symmetric_kind, dtype, capabilities, (nk_kernel_punned_t *)&kernel,
                                                     &cap);
    if (status != nk_success_k) return status;

    nk_dots_symmetric_task_t const task = {.kernel = kernel,
                                           .vectors = vectors,
                                           .vector_count = vector_count,
                                           .depth = depth,
                                           .vectors_stride = vectors_stride,
                                           .result = result,
                                           .result_stride = result_stride,
                                           .rows_begin = 0,
                                           .rows_end = vector_count,
                                           .threads = stream.threads};
    return nk_parallel_dots_symmetric(&task);
}

/** Batch packed path: pack B, then compute C = A × Bᵀ via a SIMD-optimized kernel. */
static nk_status_t cdist_batch_packed(                                          //
    nk_kernel_kind_t packed_kind, nk_dtype_t dtype,                             //
    nk_capability_t capabilities, nk_stream_or_threads_t stream,                //
    nk_byte_t const *a, nk_size_t rows, nk_size_t a_stride,                     //
    nk_byte_t const *b, nk_size_t columns, nk_size_t b_stride, nk_size_t depth, //
    nk_byte_t *c, nk_size_t c_stride) {

    // All metric families reuse the dots pack_size / pack kernels
    nk_dots_pack_size_punned_t size_fn = NULL;
    nk_dots_pack_punned_t pack_fn = NULL;
    nk_dots_packed_punned_t kernel = NULL;
    nk_capability_t cap = nk_cap_serial_k;

    nk_workspace_t workspace;
    nk_status_t status = nk_find_kernel_punned(nk_kernel_dots_pack_size_k, dtype, capabilities,
                                               (nk_kernel_punned_t *)&size_fn, &cap);
    if (status == nk_success_k)
        status = nk_find_kernel_punned(nk_kernel_dots_pack_k, dtype, capabilities, (nk_kernel_punned_t *)&pack_fn,
                                       &cap);
    if (status == nk_success_k)
        status = nk_find_kernel_punned(packed_kind, dtype, capabilities, (nk_kernel_punned_t *)&kernel, &cap);
    if (status == nk_success_k) status = size_fn(columns, depth, &workspace);
    if (status != nk_success_k) return status;
    void *b_packed = malloc(workspace.device.fastest_bytes);
    if (!b_packed) return nk_bad_alloc_k;

    nk_dots_pack_task_t const pack_task = {.kernel = pack_fn,
                                           .b = b,
                                           .columns = columns,
                                           .depth = depth,
                                           .b_stride = b_stride,
                                           .b_packed = b_packed,
                                           .threads = stream.threads};
    nk_dots_packed_task_t const task = {.kernel = kernel,
                                        .a = a,
                                        .b_packed = b_packed,
                                        .c = c,
                                        .rows = rows,
                                        .columns = columns,
                                        .depth = depth,
                                        .a_stride = a_stride,
                                        .c_stride = c_stride,
                                        .threads = stream.threads};
    status = nk_parallel_dots_pack(&pack_task);
    if (status == nk_success_k) status = nk_parallel_dots_packed(&task);

    free(b_packed);
    return status;
}

static PyObject *implement_cdist(                        //
    PyObject *a_obj, PyObject *b_obj, PyObject *out_obj, //
    nk_kernel_kind_t metric_kind,                        //
    nk_dtype_t dtype, nk_dtype_t out_dtype,              //
    nk_capability_t capabilities, nk_stream_or_threads_t stream) {

    PyObject *return_obj = NULL;

    Py_buffer a_buffer, b_buffer, out_buffer;
    nk_matrix_or_vector_view_t a_parsed, b_parsed, out_parsed;
    nk_buffer_backing_t a_backing, b_backing, out_backing;
    memset(&a_buffer, 0, sizeof(Py_buffer));
    memset(&b_buffer, 0, sizeof(Py_buffer));
    memset(&out_buffer, 0, sizeof(Py_buffer));

    if (!matrix_or_vector_from_object(a_obj, PyBUF_RECORDS_RO, dtype, &a_buffer, &a_backing, &a_parsed) ||
        !matrix_or_vector_from_object(b_obj, PyBUF_RECORDS_RO, dtype, &b_buffer, &b_backing, &b_parsed))
        goto cleanup;
    if (out_obj && !matrix_or_vector_from_object(out_obj, PyBUF_RECORDS, nk_dtype_unknown_k, &out_buffer, &out_backing,
                                                 &out_parsed))
        goto cleanup;

    // Check dimensions
    if (a_parsed.columns != b_parsed.columns) {
        PyErr_Format(PyExc_ValueError, "Vector dimensions don't match (%zu != %zu)", a_parsed.columns,
                     b_parsed.columns);
        goto cleanup;
    }
    if (a_parsed.rows == 0 || b_parsed.rows == 0) {
        PyErr_SetString(PyExc_ValueError, "Collections can't be empty");
        goto cleanup;
    }
    int const two_vectors = a_parsed.rank == 1 && b_parsed.rank == 1;
    if (out_obj && two_vectors && (out_parsed.rows != 1 || out_parsed.columns != 1)) {
        PyErr_SetString(PyExc_ValueError, "Output tensor for two vectors must hold exactly one element");
        goto cleanup;
    }
    if (out_obj && !two_vectors &&
        (out_parsed.rank != 2 || out_buffer.shape[0] != a_parsed.rows || out_buffer.shape[1] != b_parsed.rows)) {
        PyErr_Format(PyExc_ValueError, "Output tensor must have shape (%zu, %zu)", a_parsed.rows, b_parsed.rows);
        goto cleanup;
    }

    // Check data types
    if (a_parsed.dtype != b_parsed.dtype || //
        a_parsed.dtype == nk_dtype_unknown_k || b_parsed.dtype == nk_dtype_unknown_k) {
        PyErr_SetString(PyExc_TypeError, "Input tensors must have matching dtypes, check with `X.__array_interface__`");
        goto cleanup;
    }
    if (dtype == nk_dtype_unknown_k) dtype = a_parsed.dtype;

    // When a dtype override reinterprets elements at a different width, rescale dimensions.
    size_t a_columns = a_parsed.columns, b_columns = b_parsed.columns;
    {
        nk_size_t from_bits = (nk_size_t)a_buffer.itemsize * NUMKONG_BITS_PER_BYTE;
        nk_size_t to_bits = nk_dtype_bits(dtype);
        if (from_bits && to_bits && from_bits != to_bits) {
            a_columns = a_columns * from_bits / to_bits;
            b_columns = b_columns * from_bits / to_bits;
        }
    }

    // Inference order for the output type:
    // 1. `out_dtype` named argument, if defined
    // 2. `out.dtype` attribute, if `out` is passed
    // 3. double precision float (or its complex variant)
    if (out_dtype == nk_dtype_unknown_k) {
        if (out_obj) { out_dtype = out_parsed.dtype; }
        else { out_dtype = (nk_dtype_family(dtype) == nk_dtype_family_complex_float_k) ? nk_f64c_k : nk_f64_k; }
    }

    // Make sure the return dtype is complex if the input dtype is complex, and the same for real numbers
    if (out_dtype != nk_dtype_unknown_k) {
        if ((nk_dtype_family(dtype) == nk_dtype_family_complex_float_k) !=
            (nk_dtype_family(out_dtype) == nk_dtype_family_complex_float_k)) {
            PyErr_SetString(PyExc_ValueError,
                            "If the input dtype is complex, the return dtype must be complex, and same for real.");
            goto cleanup;
        }
    }

    // Check if the downcasting to provided dtype is supported
    {
        nk_scalar_buffer_t probe;
        probe.f64c.real = 0, probe.f64c.imag = 0;
        if (nk_scalar_buffer_cast(&probe, nk_f64c_k, &probe, out_dtype) != nk_success_k) {
            PyErr_SetString(PyExc_ValueError, "Exporting to the provided dtype is not supported");
            goto cleanup;
        }
    }

    // Look up the metric and the capability
    nk_metric_dense_punned_t metric = NULL;
    nk_capability_t capability = nk_cap_serial_k;
    nk_status_t const found = nk_find_kernel_punned(metric_kind, dtype, capabilities, (nk_kernel_punned_t *)&metric,
                                                    &capability);
    if (!check_status(found)) goto cleanup;

    if (out_obj && nk_dtype_bytes_per_value(out_parsed.dtype) != nk_dtype_bytes_per_value(out_dtype)) {
        PyErr_Format( //
            PyExc_LookupError, "Output tensor scalar type must be compatible with the output type ('%s' and '%s'/'%s')",
            nk_dtype_to_pybuffer_typestr(out_dtype), out_buffer.format ? out_buffer.format : "nil",
            nk_dtype_to_pybuffer_typestr(out_parsed.dtype));
        goto cleanup;
    }

    // If the distance is computed between two vectors, return a scalar or write it into `out`
    nk_dtype_t const kernel_out_dtype = nk_kernel_output_dtype(metric_kind, dtype);
    if (two_vectors) {
        nk_scalar_buffer_t distance;
        if (!check_status(metric(a_parsed.data, b_parsed.data, a_columns, &distance, stream.handle))) goto cleanup;
        if (out_obj) {
            nk_scalar_buffer_export(&distance, kernel_out_dtype, out_parsed.data, out_dtype);
            return_obj = Py_NewRef(Py_None);
        }
        else return_obj = nk_scalar_buffer_to_py_number(&distance, kernel_out_dtype);
        goto cleanup;
    }

    nk_size_t count_pairs;
    if (!nk_size_mul_checked_(a_parsed.rows, b_parsed.rows, &count_pairs)) {
        PyErr_SetString(PyExc_OverflowError, "cdist result size (a_rows * b_rows) overflows size_t");
        goto cleanup;
    }
    nk_byte_t *distances_start = NULL;
    size_t distances_rows_stride = 0;
    size_t distances_columns_stride = 0;

    // Allocate the output matrix if it wasn't provided
    if (!out_obj) {

        Py_ssize_t cdist_shape[2] = {(Py_ssize_t)a_parsed.rows, (Py_ssize_t)b_parsed.rows};
        Tensor *distances_obj = Tensor_new(out_dtype, 2, cdist_shape);
        if (!distances_obj) { goto cleanup; }
        return_obj = (PyObject *)distances_obj;
        distances_start = distances_obj->data;
        distances_rows_stride = distances_obj->strides[0];
        distances_columns_stride = distances_obj->strides[1];
    }
    else {
        distances_start = out_parsed.data;
        distances_rows_stride = out_buffer.strides[0];
        distances_columns_stride = out_buffer.strides[1];
        //? Logic suggests to return `None` in in-place mode...
        //? SciPy decided differently.
        return_obj = Py_None;
        Py_INCREF(Py_None);
    }

    // Release the GIL for the compute-intensive section.
    PyThreadState *save = PyEval_SaveThread();

    int const is_symmetric = nk_kernel_is_commutative(metric_kind) && a_parsed.data == b_parsed.data &&
                             a_parsed.row_stride == b_parsed.row_stride && a_parsed.rows == b_parsed.rows;

    // Batch kernels write rows of their own output dtype, so any other dtype needs the loop
    nk_kernel_kind_t packed_kind = nk_kernel_unknown_k, symmetric_kind = nk_kernel_unknown_k;
    int const has_batch = metric_to_batch_kinds(metric_kind, &packed_kind, &symmetric_kind) &&
                          out_dtype == kernel_out_dtype;
    nk_status_t status = nk_missing_kernel_k;

    // Try symmetric batch path first (A x A^T, no packing needed)
    if (has_batch && is_symmetric)
        status = cdist_batch_symmetric(symmetric_kind, dtype, capabilities, stream, a_parsed.data, a_parsed.rows,
                                       a_columns, a_parsed.row_stride, distances_start, distances_rows_stride);

    // Symmetric kernel only writes upper triangle; mirror to lower.
    if (status == nk_success_k && is_symmetric) {
        size_t const elem_size = nk_dtype_bytes_per_value(out_dtype);
        for (size_t i = 1; i < a_parsed.rows; ++i)
            for (size_t j = 0; j < i; ++j)
                memcpy(distances_start + i * distances_rows_stride + j * distances_columns_stride,
                       distances_start + j * distances_rows_stride + i * distances_columns_stride, elem_size);
    }

    // Try packed batch path (A x B_packed)
    if (has_batch && !is_symmetric)
        status = cdist_batch_packed(packed_kind, dtype, capabilities, stream, a_parsed.data, a_parsed.rows,
                                    a_parsed.row_stride, b_parsed.data, b_parsed.rows, b_parsed.row_stride, a_columns,
                                    distances_start, distances_rows_stride);

    if (status == nk_missing_kernel_k || status == nk_unsupported_k) {
        pairwise_distances_t const call = {
            .split = {pairwise_distances_slice_, a_parsed.rows, each_rows_tile(b_parsed.rows * a_columns)},
            .metric = metric,
            .a = a_parsed.data,
            .b = b_parsed.data,
            .a_stride = a_parsed.row_stride,
            .b_stride = b_parsed.row_stride,
            .b_count = b_parsed.rows,
            .columns = a_columns,
            .kernel_out_dtype = kernel_out_dtype,
            .out_dtype = out_dtype,
            .out = distances_start,
            .out_row_stride = distances_rows_stride,
            .out_column_stride = distances_columns_stride,
            .is_symmetric = is_symmetric,
            .stream = stream.handle,
        };
        nk_size_t const value_bytes = nk_dtype_bytes_per_value(out_dtype);
        each_rows_span_t const distances = {distances_start, a_parsed.rows,
                                            (b_parsed.rows - 1) * distances_columns_stride + value_bytes,
                                            (Py_ssize_t)distances_rows_stride};
        // Every slice reads all of B, and a mirrored value lands in another slice's row
        int const is_shared = each_rows_shared(distances, NULL, 0) ||
                              each_rows_overlap(distances, rows_span_(&a_parsed, a_columns, dtype)) ||
                              each_rows_overlap(distances, rows_span_(&b_parsed, b_columns, dtype));
        status = each_split_run(&call.split, is_shared ? 1 : stream.threads);
    }

    PyEval_RestoreThread(save);
    if (!check_status(status)) Py_CLEAR(return_obj);

cleanup:
    PyBuffer_Release(&a_buffer);
    PyBuffer_Release(&b_buffer);
    PyBuffer_Release(&out_buffer);
    return return_obj;
}

static PyObject *implement_pointer_access(nk_kernel_kind_t metric_kind, PyObject *dtype_obj) {
    nk_dtype_t dtype = nk_py_dtype_from_object(dtype_obj);
    if (!dtype) return NULL;

    nk_kernel_punned_t metric = NULL;
    nk_capability_t capability = nk_cap_serial_k;
    if (!check_status(nk_find_kernel_punned(metric_kind, dtype, nk_cap_cpus_k, &metric, &capability))) return NULL;

    return PyLong_FromUnsignedLongLong((unsigned long long)metric);
}

/**
 *  @brief Convert metric name string to kernel kind.
 *  @param[in] name Metric name (e.g., "l2", "dot", "angular").
 *  @param[in] length Length of the name string.
 *  @return Kernel kind, or nk_kernel_unknown_k if not recognized.
 */
static nk_kernel_kind_t py_string_to_nk_kernel_kind(char const *name, Py_ssize_t length) {
    switch (length) {
    case 3:
        if (same_literal_(name, length, "dot")) return nk_kernel_dot_k;
        if (same_literal_(name, length, "fma")) return nk_kernel_each_fma_k;
        break;
    case 4:
        if (same_literal_(name, length, "vdot")) return nk_kernel_vdot_k;
        break;
    case 5:
        if (same_literal_(name, length, "blend")) return nk_kernel_each_blend_k;
        break;
    case 7:
        if (same_literal_(name, length, "angular")) return nk_kernel_angular_k;
        if (same_literal_(name, length, "hamming")) return nk_kernel_hamming_k;
        if (same_literal_(name, length, "jaccard")) return nk_kernel_jaccard_k;
        break;
    case 8:
        if (same_literal_(name, length, "bilinear")) return nk_kernel_bilinear_k;
        break;
    case 9:
        if (same_literal_(name, length, "euclidean")) return nk_kernel_euclidean_k;
        break;
    case 11:
        if (same_literal_(name, length, "mahalanobis")) return nk_kernel_mahalanobis_k;
        if (same_literal_(name, length, "sqeuclidean")) return nk_kernel_sqeuclidean_k;
        break;
    case 13:
        if (same_literal_(name, length, "jensenshannon")) return nk_kernel_jensenshannon_k;
        break;
    case 15:
        if (same_literal_(name, length, "kullbackleibler")) return nk_kernel_kullbackleibler_k;
        break;
    }
    return nk_kernel_unknown_k;
}

char const doc_cdist[] =                                                                                   //
    "cdist($module, a, b, /, metric='euclidean', *, dtype=None, out=None, out_dtype=None, "                //
    "capabilities=None, stream=None)\n--\n\n"                                                              //
    "Compute distances between every row of `a` and every row of `b`.\n\n"                                 //
    "Args:\n"                                                                                              //
    "  a (Tensor): First vector or matrix.\n"                                                              //
    "  b (Tensor): Second vector or matrix, of the dtype of `a`.\n"                                        //
    "  metric (str, optional): Name of the distance, like 'euclidean', 'sqeuclidean', 'angular' or\n"      //
    "    'dot', defaulting to 'euclidean'.\n"                                                              //
    "  dtype (str or scalar type, optional): Input dtype to read both buffers as, overriding the one\n"    //
    "    they report.\n"                                                                                   //
    "  out (Tensor, optional): Output matrix for the distances, or one element for two vectors.\n"         //
    "  out_dtype (str or scalar type, optional): Result dtype, by default that of `out`, else\n"           //
    "    'float64', or 'complex128' for complex input.\n"                                                  //
    "  stream (Stream, optional): A Stream.cpu() of threads to share the call, or None for one.\n\n"       //
    "Returns:\n"                                                                                           //
    "  float, int or complex: The distance between two vectors if `out` is not provided.\n"                //
    "  Tensor: The [rows,columns] distances, a row per row of `a` and a column per row of `b`, if `out`\n" //
    "    is not provided.\n"                                                                               //
    "  None: If `out` is provided.\n\n"                                                                    //
    "Equivalent to: `scipy.spatial.distance.cdist`.\n\n"                                                   //
    "GPU tensors raise BufferError, as packing b and mirroring a symmetric result both need device\n"      //
    "memory NumKong cannot allocate: use DotsPackedMatrix(b, out=...) with the _packed functions\n"        //
    "instead.";

PyObject *api_cdist( //
    PyObject *self, PyObject *const *args, Py_ssize_t const positional_args_count, PyObject *args_names_tuple) {

    // This function accepts up to eight arguments, more than SciPy:
    // https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.distance.cdist.html
    PyObject *a_obj = NULL;         // Required object, positional-only
    PyObject *b_obj = NULL;         // Required object, positional-only
    PyObject *metric_obj = NULL;    // Optional string, "metric" keyword or positional
    PyObject *out_obj = NULL;       // Optional object, "out" keyword-only
    PyObject *dtype_obj = NULL;     // Optional string, "dtype" keyword-only
    PyObject *out_dtype_obj = NULL; // Optional string, "out_dtype" keyword-only

    // Once parsed, the arguments will be stored in these variables:
    nk_dtype_t dtype = nk_dtype_unknown_k, out_dtype = nk_dtype_unknown_k;
    nk_capability_t capabilities = nk_cap_cpus_k;
    nk_stream_or_threads_t stream = {NULL, 0};

    /** Same default as in SciPy:
     *  https://docs.scipy.org/doc/scipy-1.11.4/reference/generated/scipy.spatial.distance.cdist.html */
    nk_kernel_kind_t metric_kind = nk_kernel_euclidean_k;
    char const *metric_str = NULL;

    // Parse the arguments
    Py_ssize_t const args_names_count = args_names_tuple ? PyTuple_Size(args_names_tuple) : 0;
    Py_ssize_t const args_count = positional_args_count + args_names_count;
    if (args_count < 2 || args_count > 8) {
        PyErr_Format(PyExc_TypeError, "Function expects 2-8 arguments, got %zd", args_count);
        return NULL;
    }
    if (positional_args_count > 3) {
        PyErr_Format(PyExc_TypeError, "Only first 3 arguments can be positional, received %zd", positional_args_count);
        return NULL;
    }

    // Positional-only arguments (first and second matrix)
    a_obj = args[0];
    b_obj = args[1];

    // Positional or keyword arguments (metric)
    if (positional_args_count == 3) metric_obj = args[2];

    // The rest of the arguments must be checked in the keyword dictionary:
    for (Py_ssize_t args_names_tuple_progress = 0, args_progress = positional_args_count;
         args_names_tuple_progress < args_names_count; ++args_progress, ++args_names_tuple_progress) {
        PyObject *const key = PyTuple_GetItem(args_names_tuple, args_names_tuple_progress);
        PyObject *const value = args[args_progress];
        if (PyUnicode_CompareWithASCIIString(key, "dtype") == 0 && !dtype_obj) { dtype_obj = value; }
        else if (PyUnicode_CompareWithASCIIString(key, "out") == 0 && !out_obj) { out_obj = value; }
        else if (PyUnicode_CompareWithASCIIString(key, "out_dtype") == 0 && !out_dtype_obj) { out_dtype_obj = value; }
        else if (PyUnicode_CompareWithASCIIString(key, "metric") == 0 && !metric_obj) { metric_obj = value; }
        else if (!parse_dispatch_keyword(key, value, &capabilities, &stream)) return NULL;
    }
    if (out_obj == Py_None) out_obj = NULL;
    if (!check_cpu_dispatch(capabilities, &stream)) return NULL;

    // Convert `metric_obj` to `metric_str` and to `metric_kind`
    if (metric_obj) {
        Py_ssize_t metric_len = 0;
        metric_str = PyUnicode_AsUTF8AndSize(metric_obj, &metric_len);
        if (!metric_str && PyErr_Occurred()) {
            PyErr_SetString(PyExc_TypeError, "Expected 'metric' to be a string");
            return NULL;
        }
        metric_kind = py_string_to_nk_kernel_kind(metric_str, metric_len);
        if (metric_kind == nk_kernel_unknown_k) {
            PyErr_SetString(PyExc_LookupError, "Unsupported metric");
            return NULL;
        }
    }

    // Convert `dtype_obj` to `dtype`
    if (dtype_obj && dtype_obj != Py_None) {
        dtype = nk_py_dtype_from_object(dtype_obj);
        if (dtype == nk_dtype_unknown_k || !check_plain_dtype(dtype)) return NULL;
    }

    // Convert `out_dtype_obj` to `out_dtype`
    if (out_dtype_obj && out_dtype_obj != Py_None) {
        out_dtype = nk_py_dtype_from_object(out_dtype_obj);
        if (out_dtype == nk_dtype_unknown_k) return NULL;
    }

    return implement_cdist(a_obj, b_obj, out_obj, metric_kind, dtype, out_dtype, capabilities, stream);
}

char const doc_euclidean_pointer[] =                  //
    "pointer_to_euclidean($module, dtype, /)\n--\n\n" //
    "Return the address of the `euclidean` kernel for `dtype`, as an integer.";
PyObject *api_euclidean_pointer(PyObject *self, PyObject *dtype_obj) {
    return implement_pointer_access(nk_kernel_euclidean_k, dtype_obj);
}
char const doc_sqeuclidean_pointer[] =                  //
    "pointer_to_sqeuclidean($module, dtype, /)\n--\n\n" //
    "Return the address of the `sqeuclidean` kernel for `dtype`, as an integer.";
PyObject *api_sqeuclidean_pointer(PyObject *self, PyObject *dtype_obj) {
    return implement_pointer_access(nk_kernel_sqeuclidean_k, dtype_obj);
}
char const doc_angular_pointer[] =                  //
    "pointer_to_angular($module, dtype, /)\n--\n\n" //
    "Return the address of the `angular` kernel for `dtype`, as an integer.";
PyObject *api_angular_pointer(PyObject *self, PyObject *dtype_obj) {
    return implement_pointer_access(nk_kernel_angular_k, dtype_obj);
}
char const doc_dot_pointer[] =                  //
    "pointer_to_dot($module, dtype, /)\n--\n\n" //
    "Return the address of the `dot` kernel for `dtype`, as an integer.";
PyObject *api_dot_pointer(PyObject *self, PyObject *dtype_obj) {
    return implement_pointer_access(nk_kernel_dot_k, dtype_obj);
}
char const doc_vdot_pointer[] =                  //
    "pointer_to_vdot($module, dtype, /)\n--\n\n" //
    "Return the address of the `vdot` kernel for `dtype`, as an integer.";
PyObject *api_vdot_pointer(PyObject *self, PyObject *dtype_obj) {
    return implement_pointer_access(nk_kernel_vdot_k, dtype_obj);
}
char const doc_kullbackleibler_pointer[] =                  //
    "pointer_to_kullbackleibler($module, dtype, /)\n--\n\n" //
    "Return the address of the `kullbackleibler` kernel for `dtype`, as an integer.";
PyObject *api_kullbackleibler_pointer(PyObject *self, PyObject *dtype_obj) {
    return implement_pointer_access(nk_kernel_kullbackleibler_k, dtype_obj);
}
char const doc_jensenshannon_pointer[] =                  //
    "pointer_to_jensenshannon($module, dtype, /)\n--\n\n" //
    "Return the address of the `jensenshannon` kernel for `dtype`, as an integer.";
PyObject *api_jensenshannon_pointer(PyObject *self, PyObject *dtype_obj) {
    return implement_pointer_access(nk_kernel_jensenshannon_k, dtype_obj);
}
char const doc_hamming_pointer[] = "Return the address of the `hamming` kernel for `dtype`, as an integer.";
PyObject *api_hamming_pointer(PyObject *self, PyObject *dtype_obj) {
    return implement_pointer_access(nk_kernel_hamming_k, dtype_obj);
}
char const doc_jaccard_pointer[] = "Return the address of the `jaccard` kernel for `dtype`, as an integer.";
PyObject *api_jaccard_pointer(PyObject *self, PyObject *dtype_obj) {
    return implement_pointer_access(nk_kernel_jaccard_k, dtype_obj);
}

char const doc_euclidean[] =                                                                             //
    "euclidean($module, a, b, /, dtype=None, *, out=None, out_dtype=None, capabilities=None, "           //
    "stream=None)\n--\n\n"                                                                               //
    "Compute the Euclidean distance between two vectors.\n\n"                                            //
    "Two vectors give a scalar, or fill the one element of `out`. Matrices pair row i of `a` with\n"     //
    "row i of `b`, a single row pairing with every row of the other.\n\n"                                //
    "Args:\n"                                                                                            //
    "  a (Tensor or BlockScaledTensor): First real or integer vector or matrix.\n"                       //
    "  b (Tensor or BlockScaledTensor): Second real or integer vector or matrix, of the dtype of `a`.\n" //
    "  dtype (str or scalar type, optional): Input dtype to read both buffers as, overriding the one\n"  //
    "    they report. Supported values: 'f64', 'f32', 'f16', 'bf16', 'e4m3', 'e5m2', 'e2m3', 'e3m2',\n"  //
    "    'i8', 'u8', 'i4', 'u4'.\n"                                                                      //
    "  out (Tensor, optional): Output vector for the results. Allocates a new tensor by default.\n"      //
    "  out_dtype (str or scalar type, optional): Result dtype, by default that of `out`, else\n"         //
    "    'float64'.\n\n"                                                                                 //
    "Returns:\n"                                                                                         //
    "  float: The distance of two vectors if `out` is not provided.\n"                                   //
    "  Tensor: One distance per pair of rows if `out` is not provided.\n"                                //
    "  None: If `out` is provided.\n\n"                                                                  //
    "Equivalent to: `scipy.spatial.distance.euclidean`.";

PyObject *api_euclidean(PyObject *self, PyObject *const *args, Py_ssize_t const positional_args_count,
                        PyObject *args_names_tuple) {
    return implement_dense_metric(nk_kernel_euclidean_k, args, positional_args_count, args_names_tuple);
}

char const doc_sqeuclidean[] =                                                                           //
    "sqeuclidean($module, a, b, /, dtype=None, *, out=None, out_dtype=None, capabilities=None, "         //
    "stream=None)\n--\n\n"                                                                               //
    "Compute the squared Euclidean distance between two vectors.\n\n"                                    //
    "Two vectors give a scalar, or fill the one element of `out`. Matrices pair row i of `a` with\n"     //
    "row i of `b`, a single row pairing with every row of the other.\n\n"                                //
    "Args:\n"                                                                                            //
    "  a (Tensor or BlockScaledTensor): First real or integer vector or matrix.\n"                       //
    "  b (Tensor or BlockScaledTensor): Second real or integer vector or matrix, of the dtype of `a`.\n" //
    "  dtype (str or scalar type, optional): Input dtype to read both buffers as, overriding the one\n"  //
    "    they report. Supported values: 'f64', 'f32', 'f16', 'bf16', 'e4m3', 'e5m2', 'e2m3', 'e3m2',\n"  //
    "    'e2m1', 'i8', 'u8', 'i4', 'u4', 'u1'.\n"                                                        //
    "  out (Tensor, optional): Output vector for the results. Allocates a new tensor by default.\n"      //
    "  out_dtype (str or scalar type, optional): Result dtype, by default that of `out`, else\n"         //
    "    'float64'.\n\n"                                                                                 //
    "Returns:\n"                                                                                         //
    "  float or int: The distance of two vectors if `out` is not provided.\n"                            //
    "  Tensor: One distance per pair of rows if `out` is not provided.\n"                                //
    "  None: If `out` is provided.\n\n"                                                                  //
    "Equivalent to: `scipy.spatial.distance.sqeuclidean`.";

PyObject *api_sqeuclidean(PyObject *self, PyObject *const *args, Py_ssize_t const positional_args_count,
                          PyObject *args_names_tuple) {
    return implement_dense_metric(nk_kernel_sqeuclidean_k, args, positional_args_count, args_names_tuple);
}

char const doc_angular[] =                                                                               //
    "angular($module, a, b, /, dtype=None, *, out=None, out_dtype=None, capabilities=None, "             //
    "stream=None)\n--\n\n"                                                                               //
    "Compute the angular distance, also known as cosine distance, between two vectors.\n\n"              //
    "Two vectors give a scalar, or fill the one element of `out`. Matrices pair row i of `a` with\n"     //
    "row i of `b`, a single row pairing with every row of the other.\n\n"                                //
    "Args:\n"                                                                                            //
    "  a (Tensor or BlockScaledTensor): First real or integer vector or matrix.\n"                       //
    "  b (Tensor or BlockScaledTensor): Second real or integer vector or matrix, of the dtype of `a`.\n" //
    "  dtype (str or scalar type, optional): Input dtype to read both buffers as, overriding the one\n"  //
    "    they report. Supported values: 'f64', 'f32', 'f16', 'bf16', 'e4m3', 'e5m2', 'e2m3', 'e3m2',\n"  //
    "    'i8', 'u8', 'i4', 'u4'.\n"                                                                      //
    "  out (Tensor, optional): Output vector for the results. Allocates a new tensor by default.\n"      //
    "  out_dtype (str or scalar type, optional): Result dtype, by default that of `out`, else\n"         //
    "    'float64'.\n\n"                                                                                 //
    "Returns:\n"                                                                                         //
    "  float: The distance of two vectors if `out` is not provided.\n"                                   //
    "  Tensor: One distance per pair of rows if `out` is not provided.\n"                                //
    "  None: If `out` is provided.\n\n"                                                                  //
    "Equivalent to: `scipy.spatial.distance.cosine`.";

PyObject *api_angular(PyObject *self, PyObject *const *args, Py_ssize_t const positional_args_count,
                      PyObject *args_names_tuple) {
    return implement_dense_metric(nk_kernel_angular_k, args, positional_args_count, args_names_tuple);
}

char const doc_dot[] =                                                                                       //
    "dot($module, a, b, /, dtype=None, *, out=None, out_dtype=None, capabilities=None, stream=None)\n--\n\n" //
    "Compute the dot product of two real or complex vectors.\n\n"                                            //
    "Two vectors give a scalar, or fill the one element of `out`. Matrices pair row i of `a` with\n"         //
    "row i of `b`, a single row pairing with every row of the other.\n\n"                                    //
    "Args:\n"                                                                                                //
    "  a (Tensor or BlockScaledTensor): First real or complex vector or matrix.\n"                           //
    "  b (Tensor or BlockScaledTensor): Second real or complex vector or matrix, of the dtype of `a`.\n"     //
    "  dtype (str or scalar type, optional): Input dtype to read both buffers as, overriding the one\n"      //
    "    they report. Supported values: 'f64', 'f32', 'f16', 'bf16', 'e4m3', 'e5m2', 'e2m3', 'e3m2',\n"      //
    "    'i8', 'u8', 'e2m1', 'i4', 'u4', 'u1', 'complex64', 'complex128', 'complex32', 'bcomplex32'.\n"      //
    "  out (Tensor, optional): Output vector for the results. Allocates a new tensor by default.\n"          //
    "  out_dtype (str or scalar type, optional): Result dtype, by default that of `out`, else\n"             //
    "    'float64', or 'complex128' for complex input.\n\n"                                                  //
    "Returns:\n"                                                                                             //
    "  float, int or complex: The product of two vectors if `out` is not provided.\n"                        //
    "  Tensor: One product per pair of rows if `out` is not provided.\n"                                     //
    "  None: If `out` is provided.\n\n"                                                                      //
    "Similar to `numpy.dot`, but pairing the rows of matrices.";

PyObject *api_dot(PyObject *self, PyObject *const *args, Py_ssize_t const positional_args_count,
                  PyObject *args_names_tuple) {
    return implement_dense_metric(nk_kernel_dot_k, args, positional_args_count, args_names_tuple);
}

char const doc_vdot[] =                                                                                 //
    "vdot($module, a, b, /, dtype=None, *, out=None, out_dtype=None, capabilities=None, "               //
    "stream=None)\n--\n\n"                                                                              //
    "Compute the dot product of two complex vectors, conjugating the first.\n\n"                        //
    "Two vectors give a scalar, or fill the one element of `out`. Matrices pair row i of `a` with\n"    //
    "row i of `b`, a single row pairing with every row of the other.\n\n"                               //
    "Args:\n"                                                                                           //
    "  a (Tensor): First complex vector or matrix.\n"                                                   //
    "  b (Tensor): Second complex vector or matrix, of the dtype of `a`.\n"                             //
    "  dtype (str or scalar type, optional): Input dtype to read both buffers as, overriding the one\n" //
    "    they report. Supported values: 'complex64', 'complex128', 'complex32', 'bcomplex32'.\n"        //
    "  out (Tensor, optional): Output vector for the results. Allocates a new tensor by default.\n"     //
    "  out_dtype (str or scalar type, optional): Result dtype, by default that of `out`, else\n"        //
    "    'complex128'.\n\n"                                                                             //
    "Returns:\n"                                                                                        //
    "  complex: The product of two vectors if `out` is not provided.\n"                                 //
    "  Tensor: One product per pair of rows if `out` is not provided.\n"                                //
    "  None: If `out` is provided.\n\n"                                                                 //
    "Equivalent to: `numpy.vdot`.";

PyObject *api_vdot(PyObject *self, PyObject *const *args, Py_ssize_t const positional_args_count,
                   PyObject *args_names_tuple) {
    return implement_dense_metric(nk_kernel_vdot_k, args, positional_args_count, args_names_tuple);
}

char const doc_kullbackleibler[] =                                                                      //
    "kullbackleibler($module, a, b, /, dtype=None, *, out=None, out_dtype=None, capabilities=None, "    //
    "stream=None)\n--\n\n"                                                                              //
    "Compute the Kullback-Leibler divergence between two probability distributions.\n\n"                //
    "Two vectors give a scalar, or fill the one element of `out`. Matrices pair row i of `a` with\n"    //
    "row i of `b`, a single row pairing with every row of the other.\n\n"                               //
    "Args:\n"                                                                                           //
    "  a (Tensor): First probability vector or matrix.\n"                                               //
    "  b (Tensor): Second probability vector or matrix, of the dtype of `a`.\n"                         //
    "  dtype (str or scalar type, optional): Input dtype to read both buffers as, overriding the one\n" //
    "    they report. Supported values: 'f64', 'f32', 'f16', 'bf16'.\n"                                 //
    "  out (Tensor, optional): Output vector for the results. Allocates a new tensor by default.\n"     //
    "  out_dtype (str or scalar type, optional): Result dtype, by default that of `out`, else\n"        //
    "    'float64'.\n\n"                                                                                //
    "Returns:\n"                                                                                        //
    "  float: The divergence of two vectors if `out` is not provided.\n"                                //
    "  Tensor: One divergence per pair of rows if `out` is not provided.\n"                             //
    "  None: If `out` is provided.\n\n"                                                                 //
    "Similar to: `scipy.special.kl_div`, summed over the elements.";

PyObject *api_kullbackleibler(PyObject *self, PyObject *const *args, Py_ssize_t const positional_args_count,
                              PyObject *args_names_tuple) {
    return implement_dense_metric(nk_kernel_kullbackleibler_k, args, positional_args_count, args_names_tuple);
}

char const doc_jensenshannon[] =                                                                        //
    "jensenshannon($module, a, b, /, dtype=None, *, out=None, out_dtype=None, capabilities=None, "      //
    "stream=None)\n--\n\n"                                                                              //
    "Compute the Jensen-Shannon distance between two probability distributions.\n\n"                    //
    "Two vectors give a scalar, or fill the one element of `out`. Matrices pair row i of `a` with\n"    //
    "row i of `b`, a single row pairing with every row of the other.\n\n"                               //
    "Args:\n"                                                                                           //
    "  a (Tensor): First probability vector or matrix.\n"                                               //
    "  b (Tensor): Second probability vector or matrix, of the dtype of `a`.\n"                         //
    "  dtype (str or scalar type, optional): Input dtype to read both buffers as, overriding the one\n" //
    "    they report. Supported values: 'f64', 'f32', 'f16', 'bf16'.\n"                                 //
    "  out (Tensor, optional): Output vector for the results. Allocates a new tensor by default.\n"     //
    "  out_dtype (str or scalar type, optional): Result dtype, by default that of `out`, else\n"        //
    "    'float64'.\n\n"                                                                                //
    "Returns:\n"                                                                                        //
    "  float: The distance of two vectors if `out` is not provided.\n"                                  //
    "  Tensor: One distance per pair of rows if `out` is not provided.\n"                               //
    "  None: If `out` is provided.\n\n"                                                                 //
    "Equivalent to: `scipy.spatial.distance.jensenshannon`.";

PyObject *api_jensenshannon(PyObject *self, PyObject *const *args, Py_ssize_t const positional_args_count,
                            PyObject *args_names_tuple) {
    return implement_dense_metric(nk_kernel_jensenshannon_k, args, positional_args_count, args_names_tuple);
}

char const doc_hamming[] =                                                                              //
    "hamming($module, a, b, /, dtype=None, *, out=None, out_dtype=None, capabilities=None, "            //
    "stream=None)\n--\n\n"                                                                              //
    "Compute the Hamming distance between two binary vectors.\n\n"                                      //
    "Two vectors give a scalar, or fill the one element of `out`. Matrices pair row i of `a` with\n"    //
    "row i of `b`, a single row pairing with every row of the other.\n\n"                               //
    "Args:\n"                                                                                           //
    "  a (Tensor): First binary vector or matrix.\n"                                                    //
    "  b (Tensor): Second binary vector or matrix, of the dtype of `a`.\n"                              //
    "  dtype (str or scalar type, optional): Input dtype to read both buffers as, overriding the one\n" //
    "    they report. Supported values: 'u1', 'u8'.\n"                                                  //
    "  out (Tensor, optional): Output vector for the results. Allocates a new tensor by default.\n"     //
    "  out_dtype (str or scalar type, optional): Result dtype, by default that of `out`, else\n"        //
    "    'float64'.\n\n"                                                                                //
    "Returns:\n"                                                                                        //
    "  int: The distance of two vectors if `out` is not provided.\n"                                    //
    "  Tensor: One distance per pair of rows if `out` is not provided.\n"                               //
    "  None: If `out` is provided.\n\n"                                                                 //
    "Similar to: `scipy.spatial.distance.hamming`.";

PyObject *api_hamming(PyObject *self, PyObject *const *args, Py_ssize_t const positional_args_count,
                      PyObject *args_names_tuple) {
    return implement_dense_metric(nk_kernel_hamming_k, args, positional_args_count, args_names_tuple);
}

char const doc_jaccard[] =                                                                              //
    "jaccard($module, a, b, /, dtype=None, *, out=None, out_dtype=None, capabilities=None, "            //
    "stream=None)\n--\n\n"                                                                              //
    "Compute the Jaccard distance, the bitwise Tanimoto metric, between two binary vectors.\n\n"        //
    "Two vectors give a scalar, or fill the one element of `out`. Matrices pair row i of `a` with\n"    //
    "row i of `b`, a single row pairing with every row of the other.\n\n"                               //
    "Args:\n"                                                                                           //
    "  a (Tensor): First binary vector or matrix.\n"                                                    //
    "  b (Tensor): Second binary vector or matrix, of the dtype of `a`.\n"                              //
    "  dtype (str or scalar type, optional): Input dtype to read both buffers as, overriding the one\n" //
    "    they report. Supported values: 'u1', 'u16', 'u32'.\n"                                          //
    "  out (Tensor, optional): Output vector for the results. Allocates a new tensor by default.\n"     //
    "  out_dtype (str or scalar type, optional): Result dtype, by default that of `out`, else\n"        //
    "    'float64'.\n\n"                                                                                //
    "Returns:\n"                                                                                        //
    "  float: The distance of two vectors if `out` is not provided.\n"                                  //
    "  Tensor: One distance per pair of rows if `out` is not provided.\n"                               //
    "  None: If `out` is provided.\n\n"                                                                 //
    "Similar to: `scipy.spatial.distance.jaccard`.";

PyObject *api_jaccard(PyObject *self, PyObject *const *args, Py_ssize_t const positional_args_count,
                      PyObject *args_names_tuple) {
    return implement_dense_metric(nk_kernel_jaccard_k, args, positional_args_count, args_names_tuple);
}

char const doc_bilinear[] =                                                                            //
    "bilinear($module, a, b, metric_tensor, /, dtype=None, *, capabilities=None, stream=None)\n--\n\n" //
    "Compute the bilinear form aᵀ × M × b of two vectors under a metric tensor M.\n\n"                 //
    "Args:\n"                                                                                          //
    "  a (Tensor): First contiguous vector of length d.\n"                                             //
    "  b (Tensor): Second contiguous vector of length d.\n"                                            //
    "  metric_tensor (Tensor): C-contiguous [d,d] matrix M defining the bilinear form.\n"              //
    "  dtype (str or scalar type, optional): Interpret all three buffers as this dtype without\n"      //
    "    changing element size.\n\n"                                                                   //
    "Returns:\n"                                                                                       //
    "  float or complex: The bilinear form.\n\n"                                                       //
    "Like `numpy.dot(a, metric_tensor @ b)`, it does not conjugate the first vector of a complex pair.";

PyObject *api_bilinear(PyObject *self, PyObject *const *args, Py_ssize_t const positional_args_count,
                       PyObject *args_names_tuple) {
    return implement_curved_metric(nk_kernel_bilinear_k, args, positional_args_count, args_names_tuple);
}

char const doc_mahalanobis[] =                                                                     //
    "mahalanobis($module, a, b, inverse_covariance, /, dtype=None, *, capabilities=None, "         //
    "stream=None)\n--\n\n"                                                                         //
    "Compute the Mahalanobis distance between two vectors given an inverse covariance matrix.\n\n" //
    "Args:\n"                                                                                      //
    "  a (Tensor): First contiguous vector of length d.\n"                                         //
    "  b (Tensor): Second contiguous vector of length d.\n"                                        //
    "  inverse_covariance (Tensor): C-contiguous [d,d] inverse covariance matrix.\n"               //
    "  dtype (str or scalar type, optional): Interpret all three buffers as this dtype without\n"  //
    "    changing element size.\n\n"                                                               //
    "Returns:\n"                                                                                   //
    "  float: The Mahalanobis distance.\n\n"                                                       //
    "Equivalent to: `scipy.spatial.distance.mahalanobis`.";

PyObject *api_mahalanobis(PyObject *self, PyObject *const *args, Py_ssize_t const positional_args_count,
                          PyObject *args_names_tuple) {
    return implement_curved_metric(nk_kernel_mahalanobis_k, args, positional_args_count, args_names_tuple);
}

char const doc_sparse_intersect[] =                                                 //
    "sparse_intersect($module, a, b, /, *, capabilities=None, stream=None)\n--\n\n" //
    "Count the elements two sorted integer arrays share.\n\n"                       //
    "Args:\n"                                                                       //
    "  a (Tensor): First sorted integer array.\n"                                   //
    "  b (Tensor): Second sorted integer array.\n\n"                                //
    "Returns:\n"                                                                    //
    "  int: The number of intersecting elements.\n\n"                               //
    "Similar to: `numpy.intersect1d`, returning the size of the intersection rather than its elements.";

PyObject *api_sparse_intersect(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    return implement_sparse_metric(nk_kernel_sparse_intersect_k, args, nargs, kwnames);
}

char const doc_sparse_dot[] =                                                                       //
    "sparse_dot($module, a_indices, a_weights, b_indices, b_weights, /, *, capabilities=None, "     //
    "stream=None)\n--\n\n"                                                                          //
    "Compute the weighted dot product of two sparse vectors over their shared indices.\n\n"         //
    "Args:\n"                                                                                       //
    "  a_indices (Tensor): First sorted index array, uint16 or uint32.\n"                           //
    "  a_weights (Tensor): Weight array corresponding to a_indices, bf16 or float32.\n"             //
    "  b_indices (Tensor): Second sorted index array, matching a_indices' dtype.\n"                 //
    "  b_weights (Tensor): Weight array corresponding to b_indices, matching a_weights' dtype.\n\n" //
    "Returns:\n"                                                                                    //
    "  float: The weighted dot product of intersecting indices.";

PyObject *api_sparse_dot(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    nk_unused_(self);
    if (nargs != 4) {
        PyErr_SetString(PyExc_TypeError,
                        "sparse_dot() expects exactly 4 arguments: a_indices, a_weights, b_indices, b_weights");
        return NULL;
    }
    nk_capability_t capabilities = nk_cap_cpus_k;
    nk_stream_or_threads_t stream = {NULL, 0};
    Py_ssize_t const kwnames_count = kwnames ? PyTuple_Size(kwnames) : 0;
    for (Py_ssize_t i = 0; i < kwnames_count; ++i)
        if (!parse_dispatch_keyword(PyTuple_GetItem(kwnames, i), args[nargs + i], &capabilities, &stream)) return NULL;
    if (!check_cpu_dispatch(capabilities, &stream)) return NULL;

    Py_buffer a_idx_buf, a_val_buf, b_idx_buf, b_val_buf;
    nk_matrix_or_vector_view_t a_idx, a_val, b_idx, b_val;
    nk_buffer_backing_t a_idx_backing, a_val_backing, b_idx_backing, b_val_backing;
    memset(&a_idx_buf, 0, sizeof(Py_buffer));
    memset(&a_val_buf, 0, sizeof(Py_buffer));
    memset(&b_idx_buf, 0, sizeof(Py_buffer));
    memset(&b_val_buf, 0, sizeof(Py_buffer));

    PyObject *return_obj = NULL;

    if (!matrix_or_vector_from_object(args[0], PyBUF_RECORDS_RO, nk_dtype_unknown_k, &a_idx_buf, &a_idx_backing,
                                      &a_idx) ||
        !matrix_or_vector_from_object(args[1], PyBUF_RECORDS_RO, nk_dtype_unknown_k, &a_val_buf, &a_val_backing,
                                      &a_val) ||
        !matrix_or_vector_from_object(args[2], PyBUF_RECORDS_RO, nk_dtype_unknown_k, &b_idx_buf, &b_idx_backing,
                                      &b_idx) ||
        !matrix_or_vector_from_object(args[3], PyBUF_RECORDS_RO, nk_dtype_unknown_k, &b_val_buf, &b_val_backing,
                                      &b_val)) {
        // Already uses goto-safe cleanup since buffers are zero-initialized and
        // PyBuffer_Release checks .buf before releasing.
        goto cleanup;
    }

    // All must be 1D
    if (a_idx.rank != 1 || a_val.rank != 1 || b_idx.rank != 1 || b_val.rank != 1) {
        PyErr_SetString(PyExc_ValueError, "All arguments must be 1D vectors");
        goto cleanup;
    }
    // Index lengths must match their value lengths
    if (a_idx.columns != a_val.columns || b_idx.columns != b_val.columns) {
        PyErr_SetString(PyExc_ValueError, "Index and weight arrays must have the same length");
        goto cleanup;
    }
    // Index dtypes must match
    if (a_idx.dtype != b_idx.dtype) {
        PyErr_SetString(PyExc_TypeError, "Index arrays must have the same dtype");
        goto cleanup;
    }
    // Value dtypes must match
    if (a_val.dtype != b_val.dtype) {
        PyErr_SetString(PyExc_TypeError, "Weight arrays must have the same dtype");
        goto cleanup;
    }

    // Determine the variant by combining index + value dtypes into the dispatch dtype
    // nk_sparse_dot_u32f32: u32 indices + f32 weights
    // nk_sparse_dot_u16bf16: u16 indices + bf16 weights
    nk_dtype_t dispatch_dtype = nk_dtype_unknown_k;
    if (a_idx.dtype == nk_u32_k && a_val.dtype == nk_f32_k) dispatch_dtype = nk_f32_k;
    else if (a_idx.dtype == nk_u16_k && a_val.dtype == nk_bf16_k) dispatch_dtype = nk_bf16_k;
    else {
        PyErr_SetString(
            PyExc_TypeError,
            "sparse_dot supports (uint32 indices + float32 weights) or (uint16 indices + bfloat16 weights)");
        goto cleanup;
    }

    nk_sparse_dot_punned_t kernel = NULL;
    nk_capability_t capability = nk_cap_serial_k;
    if (!check_status(nk_find_kernel_punned(nk_kernel_sparse_dot_k, dispatch_dtype, capabilities,
                                            (nk_kernel_punned_t *)&kernel, &capability)))
        goto cleanup;

    nk_scalar_buffer_t product = {0};
    nk_dtype_t product_dtype = nk_kernel_output_dtype(nk_kernel_sparse_dot_k, dispatch_dtype);
    if (check_status(kernel(a_idx.data, b_idx.data, a_val.data, b_val.data, a_idx.columns, b_idx.columns, &product,
                            stream.handle)))
        return_obj = nk_scalar_buffer_to_py_number(&product, product_dtype);

cleanup:
    if (a_idx_buf.buf) PyBuffer_Release(&a_idx_buf);
    if (a_val_buf.buf) PyBuffer_Release(&a_val_buf);
    if (b_idx_buf.buf) PyBuffer_Release(&b_idx_buf);
    if (b_val_buf.buf) PyBuffer_Release(&b_val_buf);
    return return_obj;
}
