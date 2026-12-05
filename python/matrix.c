/**
 *  @file python/matrix.c
 *  @author Ash Vardanian
 *  @date December 24, 2025
 *  @brief Packed-matrix cross operations for NumKong Python bindings.
 *
 *  This module owns:
 *  - @c PackedMatrix: the opaque pre-packed right-hand-side matrix.
 *  - @c dots_pack and @c hammings_pack: pack a matrix into it.
 *  - @c dots_packed and its hammings, jaccards, angulars and euclideans siblings: cross metrics.
 *  - @c dots_symmetric and its siblings for the same families: all-pairs metrics within one matrix.
 *  - @c Tensor times @c PackedMatrix through the `@` operator: equivalent to @c dots_packed.
 *
 *  Shape naming convention used in docs and errors:
 *  - @c a: @b [rows,depth]
 *  - packed @c b: @b [columns,depth]
 *  - result: @b [rows,columns]
 */
#include "matrix.h"
#include "parallel.h" // `nk_parallel_dots_pack`, `nk_parallel_dots_packed`, `nk_parallel_dots_symmetric`
#include "tensor.h"
#include "numkong/dots.h"

static void PackedMatrix_dealloc(PyObject *self) {
    Py_XDECREF(((PackedMatrix *)self)->storage);
    Py_DECREF(Py_TYPE(self));
    PyObject_Free(self);
}

/** @c nk_get_buffer that also describes a GPU Tensor, for the GPU kernels that alone read it. */
static int matrix_get_buffer(PyObject *object, Py_buffer *buffer, nk_buffer_backing_t *backing) {
    if (py_object_device(object).device_type == kDLCPU)
        return nk_get_buffer(object, buffer, PyBUF_STRIDES | PyBUF_FORMAT, backing);
    return tensor_export_buffer((Tensor *)object, buffer, PyBUF_STRIDES | PyBUF_FORMAT) == 0;
}

/** Compute packed buffer size for a PackedMatrix, or 0 if no kernel sizes it. */
static size_t packed_matrix_nbytes(PackedMatrix *mm) {
    nk_dots_pack_size_punned_t size_fn = NULL;
    nk_capability_t cap = nk_cap_serial_k;
    nk_find_kernel_punned(nk_kernel_dots_pack_size_k, mm->dtype, mm->capabilities, (nk_kernel_punned_t *)&size_fn,
                          &cap);
    nk_size_t bytes = 0;
    if (size_fn) size_fn(mm->columns, mm->depth, &bytes);
    return bytes;
}

static PyObject *PackedMatrix_repr(PyObject *self) {
    PackedMatrix *mm = (PackedMatrix *)self;
    size_t packed_size = packed_matrix_nbytes(mm);
    return PyUnicode_FromFormat("<PackedMatrix columns=%zu depth=%zu dtype='%s' nbytes=%zu>", (size_t)mm->columns,
                                (size_t)mm->depth, nk_dtype_python_name(mm->dtype), packed_size);
}

static PyObject *PackedMatrix_get_columns(PyObject *self, void *closure) {
    nk_unused_(closure);
    return PyLong_FromSize_t(((PackedMatrix *)self)->columns);
}

static PyObject *PackedMatrix_get_depth(PyObject *self, void *closure) {
    nk_unused_(closure);
    return PyLong_FromSize_t(((PackedMatrix *)self)->depth);
}

static PyObject *PackedMatrix_get_dtype(PyObject *self, void *closure) {
    nk_unused_(closure);
    return PyUnicode_FromString(nk_dtype_python_name(((PackedMatrix *)self)->dtype));
}

static PyObject *PackedMatrix_get_nbytes(PyObject *self, void *closure) {
    nk_unused_(closure);
    return PyLong_FromSize_t(packed_matrix_nbytes((PackedMatrix *)self));
}

static PyObject *PackedMatrix_get_shape(PyObject *self, void *closure) {
    nk_unused_(closure);
    PackedMatrix *mm = (PackedMatrix *)self;
    nk_dots_packed_shape_punned_t shape_fn = NULL;
    nk_capability_t cap = nk_cap_serial_k;
    nk_find_kernel_punned(nk_kernel_dots_packed_shape_k, mm->dtype, mm->capabilities, (nk_kernel_punned_t *)&shape_fn,
                          &cap);
    if (!shape_fn || !cap) {
        PyErr_Format(PyExc_LookupError, "No packed_shape kernel for dtype '%s'",
                     nk_dtype_to_pybuffer_typestr(mm->dtype));
        return NULL;
    }
    nk_size_t columns = 0, depth = 0;
    if (!check_status(shape_fn(mm->data, &columns, &depth, NULL))) return NULL;
    PyObject *columns_integer = PyLong_FromSsize_t((Py_ssize_t)columns);
    PyObject *depth_integer = PyLong_FromSsize_t((Py_ssize_t)depth);
    PyObject *shape = columns_integer && depth_integer ? PyTuple_Pack(2, columns_integer, depth_integer) : NULL;
    Py_XDECREF(columns_integer);
    Py_XDECREF(depth_integer);
    return shape;
}

static PyGetSetDef PackedMatrix_getset[] = {
    {"columns", PackedMatrix_get_columns, NULL, "Number of packed vectors, the columns of the result", NULL},
    {"depth", PackedMatrix_get_depth, NULL, "Number of columns in the original matrix", NULL},
    {"dtype", PackedMatrix_get_dtype, NULL, "Data type of the matrix elements", NULL},
    {"nbytes", PackedMatrix_get_nbytes, NULL, "Size of the packed buffer in bytes", NULL},
    {"shape", PackedMatrix_get_shape, NULL, "Dimensions (columns, depth) read from the packed buffer header", NULL},
    {NULL, NULL, NULL, NULL, NULL},
};

static PyObject *PackedMatrix_pack_size(PyObject *cls, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    nk_unused_(cls);

    PyObject *width_obj = NULL, *depth_obj = NULL, *dtype_obj = NULL;
    nk_capability_t capabilities = nk_cap_cpus_k;
    Py_ssize_t nkw = kwnames ? PyTuple_Size(kwnames) : 0;
    Py_ssize_t total = nargs + nkw;

    if (nargs < 2 || total > 4 || nargs > 3) {
        PyErr_SetString(PyExc_TypeError, "pack_size(columns, depth, /, dtype='bf16', *, capabilities=None)");
        return NULL;
    }

    width_obj = args[0];
    depth_obj = args[1];
    if (nargs >= 3) dtype_obj = args[2];

    for (Py_ssize_t i = 0; i < nkw; i++) {
        PyObject *name = PyTuple_GetItem(kwnames, i);
        PyObject *value = args[nargs + i];
        if (PyUnicode_CompareWithASCIIString(name, "dtype") == 0) {
            if (dtype_obj) {
                PyErr_SetString(PyExc_TypeError, "pack_size() got multiple values for argument 'dtype'");
                return NULL;
            }
            dtype_obj = value;
        }
        // Sizes are computed on the host, so unlike `parse_dispatch_keyword` it keeps GPU bits
        else if (PyUnicode_CompareWithASCIIString(name, "capabilities") == 0) {
            if (value == Py_None) continue;
            capabilities = (nk_capability_t)PyLong_AsUnsignedLongLong(value);
            if (capabilities == (nk_capability_t)-1 && PyErr_Occurred()) return NULL;
        }
        else {
            PyErr_Format(PyExc_TypeError, "pack_size() got unexpected keyword argument '%S'", name);
            return NULL;
        }
    }

    if (!dtype_obj) {
        PyErr_SetString(PyExc_TypeError, "pack_size() requires 'dtype' argument");
        return NULL;
    }

    nk_size_t columns = (nk_size_t)PyLong_AsSize_t(width_obj);
    if (columns == (nk_size_t)-1 && PyErr_Occurred()) return NULL;
    nk_size_t depth = (nk_size_t)PyLong_AsSize_t(depth_obj);
    if (depth == (nk_size_t)-1 && PyErr_Occurred()) return NULL;

    nk_dtype_t dtype = py_object_to_nk_dtype(dtype_obj);
    if (dtype == nk_dtype_unknown_k) return NULL;
    Py_ssize_t const depth_shape[1] = {(Py_ssize_t)depth};
    if (!validate_packed_dimensions(dtype, 1, depth_shape)) return NULL;

    nk_dots_pack_size_punned_t size_fn = NULL;
    nk_capability_t cap = nk_cap_serial_k;
    nk_find_kernel_punned(nk_kernel_dots_pack_size_k, dtype, capabilities, (nk_kernel_punned_t *)&size_fn, &cap);
    if (!size_fn || !cap) {
        PyErr_Format(PyExc_LookupError, "No pack_size kernel for dtype '%s'", nk_dtype_to_pybuffer_typestr(dtype));
        return NULL;
    }

    nk_size_t bytes = 0;
    if (!check_status(size_fn(columns, depth, &bytes))) return NULL;
    return PyLong_FromSize_t(bytes);
}

static PyMethodDef PackedMatrix_methods[] = {
    {"pack_size", (PyCFunction)PackedMatrix_pack_size, METH_CLASS | METH_FASTCALL | METH_KEYWORDS,
     "Return packed buffer size in bytes for a matrix shape and dtype, under the CPU's enabled capabilities\n" //
     "or the `capabilities=` mask, like `capabilities_enabled_cuda(0)` to size a GPU `dots_pack(b, out=...)`."},
    {NULL, NULL, 0, NULL},
};

PyTypeObject *PackedMatrixType;

static PyType_Slot PackedMatrix_slots[] = {
    {Py_tp_doc, (void *)"Opaque pre-packed matrix for repeated cross operations"},
    {Py_tp_dealloc, (void *)PackedMatrix_dealloc},
    {Py_tp_getset, PackedMatrix_getset},
    {Py_tp_methods, PackedMatrix_methods},
    {Py_tp_repr, (void *)PackedMatrix_repr},
    {0, NULL},
};

PyType_Spec PackedMatrix_spec = {
    .name = "numkong.PackedMatrix",
    .basicsize = sizeof(PackedMatrix),
    .itemsize = sizeof(char),
    .flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_IMMUTABLETYPE | Py_TPFLAGS_DISALLOW_INSTANTIATION,
    .slots = PackedMatrix_slots,
};

/** Matrix multiplication operator for Tensor @ PackedMatrix. */
PyObject *Tensor_matmul(PyObject *self, PyObject *other) {
    if (!PyObject_TypeCheck(self, TensorType)) { Py_RETURN_NOTIMPLEMENTED; }
    Tensor *a = (Tensor *)self;

    if (!PyObject_TypeCheck(other, PackedMatrixType)) {
        PyErr_SetString(PyExc_TypeError, "matmul requires PackedMatrix as right operand (use nk.dots_pack() first)");
        return NULL;
    }

    PackedMatrix *packed = (PackedMatrix *)other;
    if (a->device.device_type != kDLCPU || (packed->capabilities & nk_cap_gpus_k)) {
        PyErr_SetString(PyExc_ValueError, "`@` cannot allocate a GPU result; call dots_packed(a, b, out=...)");
        return NULL;
    }

    if (a->rank != 2) {
        PyErr_SetString(PyExc_ValueError, "matmul requires 2D array as left operand");
        return NULL;
    }

    nk_size_t rows = (nk_size_t)a->shape[0];
    nk_size_t depth_a = (nk_size_t)a->shape[1];

    if (depth_a != packed->depth) {
        PyErr_Format(PyExc_ValueError, "Dimension mismatch: array has depth=%zu but packed matrix has depth=%zu",
                     depth_a, packed->depth);
        return NULL;
    }

    if (a->strides[0] < 0 || a->strides[1] < 0) {
        PyErr_SetString(PyExc_ValueError, "matmul does not support negative strides");
        return NULL;
    }

    nk_size_t n = packed->columns;
    nk_size_t k = packed->depth;
    nk_size_t row_stride = (nk_size_t)a->strides[0];
    nk_size_t col_stride = (nk_size_t)a->strides[1];

    // Require matching dtype and row-contiguous input
    if (a->dtype != packed->dtype) {
        PyErr_Format(PyExc_TypeError,
                     "dtype mismatch: tensor is '%s' but packed matrix is '%s'. Use .astype('%s') to convert first.",
                     nk_dtype_to_pybuffer_typestr(a->dtype), nk_dtype_to_pybuffer_typestr(packed->dtype),
                     nk_dtype_to_pybuffer_typestr(packed->dtype));
        return NULL;
    }
    if (col_stride != (nk_size_t)nk_dtype_bytes_per_value(packed->dtype)) {
        PyErr_SetString(PyExc_ValueError, "matmul requires row-contiguous left operand");
        return NULL;
    }

    // Determine output dtype
    nk_dtype_t out_dtype = nk_kernel_output_dtype(nk_kernel_dots_packed_k, packed->dtype);
    if (out_dtype == nk_dtype_unknown_k) {
        PyErr_SetString(PyExc_ValueError, "Unsupported packed matrix dtype");
        return NULL;
    }

    // Find matmul kernel via punned dispatch
    nk_dots_packed_punned_t matmul_fn = NULL;
    nk_capability_t cap = nk_cap_serial_k;
    nk_find_kernel_punned(nk_kernel_dots_packed_k, packed->dtype, packed->capabilities,
                          (nk_kernel_punned_t *)&matmul_fn, &cap);
    if (!matmul_fn || !cap) {
        PyErr_SetString(PyExc_LookupError, "No matmul kernel for this dtype");
        return NULL;
    }

    // Allocate output tensor
    Py_ssize_t out_shape[2] = {(Py_ssize_t)rows, (Py_ssize_t)n};
    Tensor *result = Tensor_new(out_dtype, 2, out_shape);
    if (!result) return NULL;

    nk_size_t c_stride = n * nk_dtype_bytes_per_value(out_dtype);
    // `@` takes no `threads`: every core once nk_parallel_worthwhile() clears the product, else inline.
    // Explicit control lives in dots_packed(a, packed, threads=N), which honors the caller literally.
    nk_size_t const available_threads = nk_parallel_concurrency();
    nk_size_t const threads = nk_parallel_worthwhile(rows * n * k, available_threads) ? available_threads : 1;
    nk_dots_packed_task_t const task = {.kernel = matmul_fn,
                                        .a = a->data,
                                        .b_packed = packed->data,
                                        .c = result->data,
                                        .rows = rows,
                                        .columns = n,
                                        .depth = k,
                                        .a_stride = row_stride,
                                        .c_stride = c_stride};
    PyThreadState *save = PyEval_SaveThread();
    nk_status_t const status = nk_parallel_dots_packed(&task, threads);
    PyEval_RestoreThread(save);
    if (!check_status(status)) {
        Py_DECREF(result);
        return NULL;
    }
    return (PyObject *)result;
}

typedef struct matrix_metric_spec_t {
    char const *name;
    char const *pack_name;
    nk_kernel_kind_t packed_kind;
    nk_kernel_kind_t symmetric_kind;
    nk_kernel_kind_t packed_workspace_kind;
    nk_kernel_kind_t symmetric_workspace_kind;
    nk_kernel_kind_t metric_kind;
} matrix_metric_spec_t;

static matrix_metric_spec_t const spec_dots = {
    .name = "dots",
    .pack_name = "dots_pack",
    .packed_kind = nk_kernel_dots_packed_k,
    .symmetric_kind = nk_kernel_dots_symmetric_k,
    .packed_workspace_kind = nk_kernel_dots_packed_workspace_k,
    .symmetric_workspace_kind = nk_kernel_dots_symmetric_workspace_k,
    .metric_kind = nk_kernel_dot_k,
};

static matrix_metric_spec_t const spec_angulars = {
    .name = "angulars",
    .pack_name = "dots_pack",
    .packed_kind = nk_kernel_angulars_packed_k,
    .symmetric_kind = nk_kernel_angulars_symmetric_k,
    .packed_workspace_kind = nk_kernel_angulars_packed_workspace_k,
    .symmetric_workspace_kind = nk_kernel_angulars_symmetric_workspace_k,
    .metric_kind = nk_kernel_angular_k,
};

static matrix_metric_spec_t const spec_euclideans = {
    .name = "euclideans",
    .pack_name = "dots_pack",
    .packed_kind = nk_kernel_euclideans_packed_k,
    .symmetric_kind = nk_kernel_euclideans_symmetric_k,
    .packed_workspace_kind = nk_kernel_euclideans_packed_workspace_k,
    .symmetric_workspace_kind = nk_kernel_euclideans_symmetric_workspace_k,
    .metric_kind = nk_kernel_euclidean_k,
};

static matrix_metric_spec_t const spec_hammings = {
    .name = "hammings",
    .pack_name = "hammings_pack",
    .packed_kind = nk_kernel_hammings_packed_k,
    .symmetric_kind = nk_kernel_hammings_symmetric_k,
    .packed_workspace_kind = nk_kernel_hammings_packed_workspace_k,
    .symmetric_workspace_kind = nk_kernel_hammings_symmetric_workspace_k,
    .metric_kind = nk_kernel_hamming_k,
};

static matrix_metric_spec_t const spec_jaccards = {
    .name = "jaccards",
    .pack_name = "hammings_pack",
    .packed_kind = nk_kernel_jaccards_packed_k,
    .symmetric_kind = nk_kernel_jaccards_symmetric_k,
    .packed_workspace_kind = nk_kernel_jaccards_packed_workspace_k,
    .symmetric_workspace_kind = nk_kernel_jaccards_symmetric_workspace_k,
    .metric_kind = nk_kernel_jaccard_k,
};

static int resolve_output_tensor(                                               //
    PyObject *out_obj, nk_size_t rows, nk_size_t columns, nk_dtype_t out_dtype, //
    Tensor **result, char **out_data, nk_size_t *row_stride, int *owns_result) {

    if (out_obj && out_obj != Py_None) {
        if (!PyObject_TypeCheck(out_obj, TensorType)) {
            PyErr_SetString(PyExc_TypeError, "out must be a Tensor");
            return 0;
        }
        *result = (Tensor *)out_obj;

        if ((*result)->rank != 2 || (*result)->shape[0] != (Py_ssize_t)rows ||
            (*result)->shape[1] != (Py_ssize_t)columns) {
            PyErr_Format(PyExc_ValueError, "out has wrong shape: expected (%zu, %zu), got (%zd, %zd)", rows, columns,
                         (*result)->shape[0], (*result)->shape[1]);
            return 0;
        }

        if ((*result)->dtype != out_dtype) {
            PyErr_Format(PyExc_TypeError, "out dtype '%s' does not match expected '%s'",
                         nk_dtype_to_pybuffer_typestr((*result)->dtype), nk_dtype_to_pybuffer_typestr(out_dtype));
            return 0;
        }

        size_t out_item_size = nk_dtype_bytes_per_value(out_dtype);
        if ((*result)->strides[1] != (Py_ssize_t)out_item_size ||
            (*result)->strides[0] != (Py_ssize_t)(columns * out_item_size)) {
            PyErr_SetString(PyExc_ValueError, "out must be C-contiguous");
            return 0;
        }

        *out_data = (*result)->data;
        *row_stride = (nk_size_t)(*result)->strides[0];
        *owns_result = 0;
        return 1;
    }

    Py_ssize_t out_shape[2] = {(Py_ssize_t)rows, (Py_ssize_t)columns};
    *result = Tensor_new(out_dtype, 2, out_shape);
    if (!*result) return 0;

    *out_data = (*result)->data;
    *row_stride = columns * nk_dtype_bytes_per_value(out_dtype);
    *owns_result = 1;
    return 1;
}

static PyObject *api_packed_common( //
    PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames, matrix_metric_spec_t const *spec) {

    PyObject *a_obj = NULL;
    PyObject *b_obj = NULL;
    PyObject *out_obj = NULL;
    PyObject *workspace_object = NULL;
    Py_ssize_t rows_begin = -1, rows_end = -1;
    nk_size_t threads = 1;

    Py_ssize_t nkw = kwnames ? PyTuple_Size(kwnames) : 0;
    if (nargs != 2) {
        PyErr_Format(PyExc_TypeError, "%s_packed() requires exactly 2 positional arguments: a, b", spec->name);
        return NULL;
    }

    a_obj = args[0];
    b_obj = args[1];
    if (!PyObject_TypeCheck(b_obj, PackedMatrixType)) {
        PyErr_Format(PyExc_TypeError, "b must be a PackedMatrix (use %s() first)", spec->pack_name);
        return NULL;
    }
    PackedMatrix *packed = (PackedMatrix *)b_obj;
    nk_capability_t capabilities = packed->capabilities;
    nk_stream_t stream = NULL;

    for (Py_ssize_t i = 0; i < nkw; i++) {
        PyObject *name = PyTuple_GetItem(kwnames, i);
        if (PyUnicode_CompareWithASCIIString(name, "out") == 0) { out_obj = args[nargs + i]; }
        else if (PyUnicode_CompareWithASCIIString(name, "workspace") == 0) { workspace_object = args[nargs + i]; }
        else if (PyUnicode_CompareWithASCIIString(name, "rows_begin") == 0) {
            if (args[nargs + i] != Py_None) rows_begin = PyLong_AsSsize_t(args[nargs + i]);
            if (rows_begin == -1 && PyErr_Occurred()) return NULL;
        }
        else if (PyUnicode_CompareWithASCIIString(name, "rows_end") == 0) {
            if (args[nargs + i] != Py_None) rows_end = PyLong_AsSsize_t(args[nargs + i]);
            if (rows_end == -1 && PyErr_Occurred()) return NULL;
        }
        else if (PyUnicode_CompareWithASCIIString(name, "threads") == 0) {
            Py_ssize_t t = PyLong_AsSsize_t(args[nargs + i]);
            if (t == -1 && PyErr_Occurred()) return NULL;
            threads = (nk_size_t)(t >= 0 ? t : 0);
        }
        else if (!parse_dispatch_keyword(name, args[nargs + i], &capabilities, &stream)) return NULL;
    }

    if (out_obj == Py_None) out_obj = NULL;
    if (workspace_object == Py_None) workspace_object = NULL;
    if (!same_device(py_object_device(a_obj), packed->device) ||
        (out_obj && !same_device(py_object_device(out_obj), packed->device))) {
        PyErr_Format(PyExc_ValueError, "%s_packed needs a, b and out on one device", spec->name);
        return NULL;
    }
    nk_capability_t const gpu = packed->capabilities & nk_cap_gpus_k;
    int const on_gpu = gpu != 0;
    if (on_gpu && !out_obj) {
        PyErr_Format(PyExc_ValueError, "%s_packed on a GPU needs out=, a Tensor its device reaches", spec->name);
        return NULL;
    }
    // `capabilities=` narrows the CPU dispatch only, while a GPU runs the mask it packed with
    if (on_gpu) capabilities = gpu;

    Py_buffer a_buffer;
    nk_buffer_backing_t a_backing;
    if (!matrix_get_buffer(a_obj, &a_buffer, &a_backing)) {
        PyErr_SetString(PyExc_TypeError, "a must support buffer protocol or __array_interface__");
        return NULL;
    }

    if (a_buffer.ndim != 2) {
        PyBuffer_Release(&a_buffer);
        PyErr_SetString(PyExc_ValueError, "a must be a 2D matrix");
        return NULL;
    }

    nk_dtype_t src_dtype = resolve_nk_dtype_in_py_buffer(&a_buffer);
    if (src_dtype == nk_dtype_unknown_k) {
        PyErr_Format(PyExc_TypeError, "Unsupported buffer format '%s'", a_buffer.format);
        PyBuffer_Release(&a_buffer);
        return NULL;
    }
    if (a_buffer.strides[0] < 0 || a_buffer.strides[1] < 0) {
        PyBuffer_Release(&a_buffer);
        PyErr_Format(PyExc_ValueError, "%s_packed does not support negative strides", spec->name);
        return NULL;
    }

    nk_size_t rows = (nk_size_t)a_buffer.shape[0];
    nk_size_t depth = (nk_size_t)a_buffer.shape[1];
    nk_size_t input_row_stride = (nk_size_t)a_buffer.strides[0];
    nk_size_t input_col_stride = (nk_size_t)a_buffer.strides[1];
    int is_subbyte = nk_dimensions_per_value(packed->dtype) > 1;
    if (is_subbyte) depth *= nk_dimensions_per_value(packed->dtype);

    if (depth != packed->depth) {
        PyBuffer_Release(&a_buffer);
        PyErr_Format(PyExc_ValueError, "Depth mismatch: a has depth=%zu but packed matrix has depth=%zu", depth,
                     packed->depth);
        return NULL;
    }

    if (src_dtype != packed->dtype && !(is_subbyte && src_dtype == nk_u8_k)) {
        PyBuffer_Release(&a_buffer);
        PyErr_Format(PyExc_TypeError, "dtype mismatch: input is '%s' but packed matrix is '%s'",
                     nk_dtype_to_pybuffer_typestr(src_dtype), nk_dtype_to_pybuffer_typestr(packed->dtype));
        return NULL;
    }

    if (input_col_stride != (nk_size_t)a_buffer.itemsize) {
        PyBuffer_Release(&a_buffer);
        PyErr_SetString(PyExc_ValueError, "left operand must be row-contiguous");
        return NULL;
    }

    nk_dtype_t out_dtype = nk_kernel_output_dtype(spec->packed_kind, packed->dtype);
    if (out_dtype == nk_dtype_unknown_k) {
        PyBuffer_Release(&a_buffer);
        PyErr_Format(PyExc_ValueError, "Cannot determine output dtype for %s_packed", spec->name);
        return NULL;
    }

    nk_dots_packed_punned_t kernel = NULL;
    nk_capability_t cap = nk_cap_serial_k;
    nk_find_kernel_punned(spec->packed_kind, packed->dtype, capabilities, (nk_kernel_punned_t *)&kernel, &cap);
    if (!kernel || !cap) {
        PyBuffer_Release(&a_buffer);
        PyErr_Format(PyExc_LookupError, "No %s_packed kernel for this dtype", spec->name);
        return NULL;
    }

    nk_size_t columns = packed->columns;
    nk_size_t depth_packed = packed->depth;

    Tensor *result = NULL;
    int owns_result = 0;
    char *out_data = NULL;
    nk_size_t output_row_stride = 0;
    if (!resolve_output_tensor(out_obj, rows, columns, out_dtype, &result, &out_data, &output_row_stride,
                               &owns_result)) {
        PyBuffer_Release(&a_buffer);
        return NULL;
    }

    PyObject *return_obj = NULL;
    Py_buffer workspace_buffer = {.buf = NULL, .obj = NULL, .len = 0};
    nk_buffer_backing_t workspace_backing;

    // Apply row-range slicing
    if (rows_begin < 0) rows_begin = 0;
    if (rows_end < 0) rows_end = (Py_ssize_t)rows;
    if (rows_begin > (Py_ssize_t)rows || rows_end > (Py_ssize_t)rows || rows_begin > rows_end) {
        PyErr_Format(PyExc_ValueError, "Invalid row range [%zd, %zd) for matrix with %zu rows", rows_begin, rows_end,
                     (size_t)rows);
        goto cleanup;
    }
    {
        char *a_ptr = (char *)a_buffer.buf + rows_begin * (Py_ssize_t)input_row_stride;
        char *out_ptr = out_data + rows_begin * (Py_ssize_t)output_row_stride;
        nk_size_t slice_height = (nk_size_t)(rows_end - rows_begin);
        if (on_gpu && workspace_object &&
            !nk_get_writable_buffer(workspace_object, &workspace_buffer, &workspace_backing, on_gpu)) {
            workspace_buffer.obj = NULL;
            goto cleanup;
        }
        if (on_gpu && workspace_object && !PyBuffer_IsContiguous(&workspace_buffer, 'C')) {
            PyErr_SetString(PyExc_ValueError, "workspace must be C-contiguous");
            goto cleanup;
        }
        PyThreadState *save = PyEval_SaveThread();
        nk_dots_packed_task_t const task = {.kernel = kernel,
                                            .a = a_ptr,
                                            .b_packed = packed->data,
                                            .c = out_ptr,
                                            .rows = slice_height,
                                            .columns = columns,
                                            .depth = depth_packed,
                                            .a_stride = input_row_stride,
                                            .c_stride = output_row_stride,
                                            .stream = stream};
        // A GPU parallelizes the whole slice itself, in one launch rather than the thread pool
        nk_status_t const status = on_gpu ? kernel(task.a, task.b_packed, task.c, task.rows, task.columns, task.depth,
                                                   task.a_stride, task.c_stride, workspace_buffer.buf,
                                                   (nk_size_t)workspace_buffer.len, stream)
                                          : nk_parallel_dots_packed(&task, threads);
        PyEval_RestoreThread(save);
        if (!check_status(status)) goto cleanup;
    }
    return_obj = (PyObject *)result;
    if (!owns_result) Py_INCREF((PyObject *)result);

cleanup:
    PyBuffer_Release(&workspace_buffer);
    PyBuffer_Release(&a_buffer);
    if (!return_obj && owns_result) Py_DECREF(result);
    return return_obj;
}

static PyObject *api_symmetric_common( //
    PyObject *const *args, Py_ssize_t positional_args_count, PyObject *args_names_tuple,
    matrix_metric_spec_t const *spec) {

    PyObject *vectors_obj = NULL;
    PyObject *dtype_obj = NULL;
    PyObject *out_obj = NULL;
    PyObject *workspace_object = NULL;
    Py_ssize_t rows_begin = -1, rows_end = -1;
    nk_size_t threads = 1;
    nk_capability_t capabilities = nk_cap_cpus_k;
    nk_stream_t stream = NULL;

    Py_ssize_t const args_names_count = args_names_tuple ? PyTuple_Size(args_names_tuple) : 0;
    Py_ssize_t const args_count = positional_args_count + args_names_count;
    if (args_count < 1 || args_count > 9 || positional_args_count > 1) {
        PyErr_Format(PyExc_TypeError,
                     "%s_symmetric(vectors, *, dtype=None, out=None, workspace=None, rows_begin=None, " //
                     "rows_end=None, threads=1, capabilities=None, stream=None)",
                     spec->name);
        return NULL;
    }

    vectors_obj = args[0];
    for (Py_ssize_t i = 0, j = positional_args_count; i < args_names_count; ++i, ++j) {
        PyObject *key = PyTuple_GetItem(args_names_tuple, i);
        PyObject *value = args[j];
        if (PyUnicode_CompareWithASCIIString(key, "dtype") == 0) dtype_obj = value;
        else if (PyUnicode_CompareWithASCIIString(key, "out") == 0) out_obj = value;
        else if (PyUnicode_CompareWithASCIIString(key, "workspace") == 0) workspace_object = value;
        else if (PyUnicode_CompareWithASCIIString(key, "rows_begin") == 0) {
            rows_begin = PyLong_AsSsize_t(value);
            if (rows_begin == -1 && PyErr_Occurred()) return NULL;
        }
        else if (PyUnicode_CompareWithASCIIString(key, "rows_end") == 0) {
            rows_end = PyLong_AsSsize_t(value);
            if (rows_end == -1 && PyErr_Occurred()) return NULL;
        }
        else if (PyUnicode_CompareWithASCIIString(key, "threads") == 0) {
            Py_ssize_t t = PyLong_AsSsize_t(value);
            if (t == -1 && PyErr_Occurred()) return NULL;
            threads = (nk_size_t)(t >= 0 ? t : 0);
        }
        else if (PyUnicode_CompareWithASCIIString(key, "capabilities") == 0) {
            if (!parse_capabilities_keyword(value, &capabilities)) return NULL;
        }
        else if (!parse_dispatch_keyword(key, value, &capabilities, &stream)) return NULL;
    }

    if (out_obj == Py_None) out_obj = NULL;
    if (workspace_object == Py_None) workspace_object = NULL;
    DLDevice const device = py_object_device(vectors_obj);
    if (out_obj && !same_device(py_object_device(out_obj), device)) {
        PyErr_Format(PyExc_ValueError, "%s_symmetric needs vectors and out on one device", spec->name);
        return NULL;
    }
    if (device.device_type != kDLCPU && !device_capabilities(device, &capabilities)) return NULL;
    int const on_gpu = (capabilities & nk_cap_gpus_k) != 0;
    if (on_gpu) capabilities &= nk_cap_gpus_k;
    if (on_gpu && !out_obj) {
        PyErr_Format(PyExc_ValueError, "%s_symmetric on a GPU needs out=, a Tensor its device reaches", spec->name);
        return NULL;
    }

    Py_buffer vec_buf;
    nk_buffer_backing_t vec_backing;
    if (!matrix_get_buffer(vectors_obj, &vec_buf, &vec_backing)) {
        PyErr_SetString(PyExc_TypeError, "vectors must support buffer protocol or __array_interface__");
        return NULL;
    }

    PyObject *return_obj = NULL;
    Py_buffer workspace_buffer = {.buf = NULL, .obj = NULL, .len = 0};
    nk_buffer_backing_t workspace_backing;
    if (vec_buf.ndim != 2) {
        PyErr_SetString(PyExc_ValueError, "vectors must be a 2D matrix");
        goto cleanup;
    }

    if (vec_buf.strides[1] != vec_buf.itemsize) {
        PyErr_SetString(PyExc_ValueError, "Input rows must be contiguous");
        goto cleanup;
    }

    nk_dtype_t dtype = resolve_nk_dtype_in_py_buffer(&vec_buf);
    if (dtype == nk_dtype_unknown_k) {
        PyErr_Format(PyExc_TypeError, "Unsupported buffer format '%s'", vec_buf.format);
        goto cleanup;
    }

    if (dtype_obj) {
        dtype = py_object_to_nk_dtype(dtype_obj);
        if (dtype == nk_dtype_unknown_k) goto cleanup;
    }

    nk_dots_symmetric_punned_t kernel = NULL;
    nk_capability_t cap = nk_cap_serial_k;
    nk_find_kernel_punned(spec->symmetric_kind, dtype, capabilities, (nk_kernel_punned_t *)&kernel, &cap);
    if (!kernel || !cap) {
        PyErr_Format(PyExc_LookupError, "No %s_symmetric kernel for dtype '%s'", spec->name,
                     nk_dtype_to_pybuffer_typestr(dtype));
        goto cleanup;
    }

    nk_dtype_t out_dtype = nk_kernel_output_dtype(spec->symmetric_kind, dtype);
    if (out_dtype == nk_dtype_unknown_k) {
        PyErr_Format(PyExc_ValueError, "Cannot determine output dtype for %s_symmetric", spec->name);
        goto cleanup;
    }

    nk_size_t vector_count = (nk_size_t)vec_buf.shape[0];
    nk_size_t depth = (nk_size_t)vec_buf.shape[1];
    depth *= nk_dimensions_per_value(dtype);
    nk_size_t stride = (nk_size_t)vec_buf.strides[0];

    Tensor *result = NULL;
    int owns_result = 0;
    char *out_data = NULL;
    nk_size_t result_stride = 0;
    if (!resolve_output_tensor(out_obj, vector_count, vector_count, out_dtype, &result, &out_data, &result_stride,
                               &owns_result))
        goto cleanup;

    // Apply row-range slicing
    {
        nk_size_t const window_begin = (rows_begin >= 0) ? (nk_size_t)rows_begin : 0;
        nk_size_t const window_end = (rows_end >= 0) ? (nk_size_t)rows_end : vector_count;
        if (window_begin > vector_count || window_end > vector_count || window_begin > window_end) {
            PyErr_Format(PyExc_ValueError, "Invalid row range [%zu, %zu) for %zu vectors", (size_t)window_begin,
                         (size_t)window_end, (size_t)vector_count);
            if (owns_result) Py_DECREF(result);
            goto cleanup;
        }
        // A GPU call takes out=, so these refusals own no result to release
        if (on_gpu && workspace_object &&
            !nk_get_writable_buffer(workspace_object, &workspace_buffer, &workspace_backing, on_gpu)) {
            workspace_buffer.obj = NULL;
            goto cleanup;
        }
        if (on_gpu && workspace_object && !PyBuffer_IsContiguous(&workspace_buffer, 'C')) {
            PyErr_SetString(PyExc_ValueError, "workspace must be C-contiguous");
            goto cleanup;
        }
        PyThreadState *save = PyEval_SaveThread();
        nk_dots_symmetric_task_t const task = {.kernel = kernel,
                                               .vectors = vec_buf.buf,
                                               .vector_count = vector_count,
                                               .depth = depth,
                                               .vectors_stride = stride,
                                               .result = out_data,
                                               .result_stride = result_stride,
                                               .rows_begin = window_begin,
                                               .rows_end = window_end,
                                               .stream = stream};
        nk_status_t const status = on_gpu ? kernel(task.vectors, task.vector_count, task.depth, task.vectors_stride,
                                                   task.result, task.result_stride, task.rows_begin, task.rows_end,
                                                   workspace_buffer.buf, (nk_size_t)workspace_buffer.len, stream)
                                          : nk_parallel_dots_symmetric(&task, threads);
        PyEval_RestoreThread(save);
        if (!check_status(status)) {
            if (owns_result) Py_DECREF(result);
            goto cleanup;
        }
    }

    if (owns_result) return_obj = (PyObject *)result;
    else {
        Py_INCREF((PyObject *)result);
        return_obj = (PyObject *)result;
    }

cleanup:
    PyBuffer_Release(&workspace_buffer);
    PyBuffer_Release(&vec_buf);
    return return_obj;
}

static PyObject *packed_workspace_common( //
    PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames, matrix_metric_spec_t const *spec) {

    if (nargs != 2) {
        PyErr_Format(PyExc_TypeError, "%s_packed_workspace() requires exactly 2 positional arguments: a, b",
                     spec->name);
        return NULL;
    }
    if (!PyObject_TypeCheck(args[1], PackedMatrixType)) {
        PyErr_Format(PyExc_TypeError, "b must be a PackedMatrix (use %s() first)", spec->pack_name);
        return NULL;
    }
    PackedMatrix *packed = (PackedMatrix *)args[1];
    nk_capability_t const gpu = packed->capabilities & nk_cap_gpus_k;
    nk_capability_t capabilities = gpu ? gpu : packed->capabilities;
    nk_stream_t stream = NULL;
    Py_ssize_t rows_begin = -1, rows_end = -1;

    Py_ssize_t const nkw = kwnames ? PyTuple_Size(kwnames) : 0;
    for (Py_ssize_t i = 0; i < nkw; i++) {
        PyObject *name = PyTuple_GetItem(kwnames, i);
        if (PyUnicode_CompareWithASCIIString(name, "rows_begin") == 0) {
            if (args[nargs + i] != Py_None) rows_begin = PyLong_AsSsize_t(args[nargs + i]);
            if (rows_begin == -1 && PyErr_Occurred()) return NULL;
        }
        else if (PyUnicode_CompareWithASCIIString(name, "rows_end") == 0) {
            if (args[nargs + i] != Py_None) rows_end = PyLong_AsSsize_t(args[nargs + i]);
            if (rows_end == -1 && PyErr_Occurred()) return NULL;
        }
        else if (!parse_dispatch_keyword(name, args[nargs + i], &capabilities, &stream)) return NULL;
    }
    // A GPU pack runs the mask it packed with, whatever `capabilities=` asks, as its verb does
    if (gpu) capabilities = gpu;

    Py_buffer a_buffer;
    nk_buffer_backing_t a_backing;
    if (!matrix_get_buffer(args[0], &a_buffer, &a_backing)) {
        PyErr_SetString(PyExc_TypeError, "a must support buffer protocol or __array_interface__");
        return NULL;
    }
    Py_ssize_t const rows = a_buffer.ndim == 2 ? a_buffer.shape[0] : -1;
    PyBuffer_Release(&a_buffer);
    if (rows < 0) {
        PyErr_SetString(PyExc_ValueError, "a must be a 2D matrix");
        return NULL;
    }
    if (rows_begin < 0) rows_begin = 0;
    if (rows_end < 0) rows_end = rows;
    if (rows_begin > rows || rows_end > rows || rows_begin > rows_end) {
        PyErr_Format(PyExc_ValueError, "Invalid row range [%zd, %zd) for matrix with %zd rows", rows_begin, rows_end,
                     rows);
        return NULL;
    }

    nk_dots_packed_workspace_punned_t query = NULL;
    nk_capability_t cap = nk_cap_serial_k;
    nk_find_kernel_punned(spec->packed_workspace_kind, packed->dtype, capabilities, (nk_kernel_punned_t *)&query, &cap);
    if (!query || !cap) {
        PyErr_Format(PyExc_LookupError, "No %s kernel for dtype '%s'", nk_kernel_name(spec->packed_workspace_kind),
                     nk_dtype_to_pybuffer_typestr(packed->dtype));
        return NULL;
    }
    nk_workspace_t workspace = {0, 0, 0};
    if (!check_status(query((nk_size_t)(rows_end - rows_begin), packed->columns, packed->depth, &workspace, stream)))
        return NULL;
    return workspace_from_record(&workspace);
}

static PyObject *symmetric_workspace_common( //
    PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames, matrix_metric_spec_t const *spec) {

    if (nargs != 1) {
        PyErr_Format(PyExc_TypeError,
                     "%s_symmetric_workspace(vectors, /, *, dtype=None, rows_begin=None, rows_end=None, " //
                     "capabilities=None, stream=None)",
                     spec->name);
        return NULL;
    }
    PyObject *dtype_obj = NULL;
    Py_ssize_t rows_begin = -1, rows_end = -1;
    nk_capability_t capabilities = nk_cap_cpus_k;
    nk_stream_t stream = NULL;

    Py_ssize_t const nkw = kwnames ? PyTuple_Size(kwnames) : 0;
    for (Py_ssize_t i = 0; i < nkw; i++) {
        PyObject *name = PyTuple_GetItem(kwnames, i);
        if (PyUnicode_CompareWithASCIIString(name, "dtype") == 0) {
            if (args[nargs + i] != Py_None) dtype_obj = args[nargs + i];
        }
        else if (PyUnicode_CompareWithASCIIString(name, "rows_begin") == 0) {
            if (args[nargs + i] != Py_None) rows_begin = PyLong_AsSsize_t(args[nargs + i]);
            if (rows_begin == -1 && PyErr_Occurred()) return NULL;
        }
        else if (PyUnicode_CompareWithASCIIString(name, "rows_end") == 0) {
            if (args[nargs + i] != Py_None) rows_end = PyLong_AsSsize_t(args[nargs + i]);
            if (rows_end == -1 && PyErr_Occurred()) return NULL;
        }
        else if (PyUnicode_CompareWithASCIIString(name, "capabilities") == 0) {
            if (!parse_capabilities_keyword(args[nargs + i], &capabilities)) return NULL;
        }
        else if (!parse_dispatch_keyword(name, args[nargs + i], &capabilities, &stream)) return NULL;
    }

    DLDevice const device = py_object_device(args[0]);
    if (device.device_type != kDLCPU && !device_capabilities(device, &capabilities)) return NULL;
    if (capabilities & nk_cap_gpus_k) capabilities &= nk_cap_gpus_k;

    Py_buffer vectors_buffer;
    nk_buffer_backing_t vectors_backing;
    if (!matrix_get_buffer(args[0], &vectors_buffer, &vectors_backing)) {
        PyErr_SetString(PyExc_TypeError, "vectors must support buffer protocol or __array_interface__");
        return NULL;
    }
    nk_dtype_t dtype = resolve_nk_dtype_in_py_buffer(&vectors_buffer);
    int const is_matrix = vectors_buffer.ndim == 2;
    nk_size_t const vector_count = is_matrix ? (nk_size_t)vectors_buffer.shape[0] : 0;
    nk_size_t depth = is_matrix ? (nk_size_t)vectors_buffer.shape[1] : 0;
    PyBuffer_Release(&vectors_buffer);
    if (!is_matrix) {
        PyErr_SetString(PyExc_ValueError, "vectors must be a 2D matrix");
        return NULL;
    }
    if (dtype == nk_dtype_unknown_k) {
        PyErr_SetString(PyExc_TypeError, "Unsupported buffer format of vectors");
        return NULL;
    }
    if (dtype_obj && (dtype = py_object_to_nk_dtype(dtype_obj)) == nk_dtype_unknown_k) return NULL;
    depth *= nk_dimensions_per_value(dtype);

    nk_size_t const window_begin = rows_begin >= 0 ? (nk_size_t)rows_begin : 0;
    nk_size_t const window_end = rows_end >= 0 ? (nk_size_t)rows_end : vector_count;
    if (window_begin > vector_count || window_end > vector_count || window_begin > window_end) {
        PyErr_Format(PyExc_ValueError, "Invalid row range [%zu, %zu) for %zu vectors", (size_t)window_begin,
                     (size_t)window_end, (size_t)vector_count);
        return NULL;
    }

    nk_dots_symmetric_workspace_punned_t query = NULL;
    nk_capability_t cap = nk_cap_serial_k;
    nk_find_kernel_punned(spec->symmetric_workspace_kind, dtype, capabilities, (nk_kernel_punned_t *)&query, &cap);
    if (!query || !cap) {
        PyErr_Format(PyExc_LookupError, "No %s kernel for dtype '%s'", nk_kernel_name(spec->symmetric_workspace_kind),
                     nk_dtype_to_pybuffer_typestr(dtype));
        return NULL;
    }
    nk_workspace_t workspace = {0, 0, 0};
    if (!check_status(query(vector_count, depth, window_begin, window_end, &workspace, stream))) return NULL;
    return workspace_from_record(&workspace);
}

char const doc_dots_pack[] =                                                                     //
    "dots_pack(b, /, dtype=None, *, out=None, transposed=False, threads=1, capabilities=None,\n" //
    "stream=None) -> PackedMatrix\n\n"                                                           //
    "Pack a 2D matrix for repeated dot-product style cross operations.\n\n"                      //
    "Args:\n"                                                                                    //
    "  b (array_like): Source matrix with shape [columns,depth] and contiguous rows,\n"          //
    "    or a CUDA or ROCm Tensor from from_dlpack() to pack on that GPU.\n"                     //
    "  dtype (str, optional): Packing dtype. Default: inferred from input.\n"                    //
    "    Supported values: 'bf16', 'f16', 'f32', 'f64', 'i8', 'u8',\n"                           //
    "    'e4m3', 'e5m2', 'e3m2', 'e2m3', 'e2m1', 'i4', 'u4', 'u1'.\n"                            //
    "  out (Tensor, optional): Required for a GPU b: a C-contiguous Tensor on its GPU,\n"        //
    "    of PackedMatrix.pack_size(..., capabilities=capabilities_enabled_cuda(0))\n"            //
    "    bytes or more, holding the packed bytes for the PackedMatrix's lifetime.\n"             //
    "  threads (int, optional): Worker threads, defaulting to 1; ignored on a GPU.\n"            //
    "  capabilities (Capability, optional): A GPU mask, like\n"                                  //
    "    nk.capabilities_enabled_metal(0), packs on that GPU from memory it reaches,\n"          //
    "    such as a Tensor.copy(capabilities=...), and needs out= there too.\n"                   //
    "  stream (int, optional): The GPU stream handle to queue on, defaulting to 0,\n"            //
    "    the legacy stream. The call returns before the packing finishes.\n\n"                   //
    "Returns:\n"                                                                                 //
    "  PackedMatrix: Opaque packed matrix accepted by dots_packed(),\n"                          //
    "    angulars_packed(), euclideans_packed(), and Tensor @ PackedMatrix.\n"                   //
    "    A GPU one keeps its device and that device's capabilities.\n\n"                         //
    "Example:\n"                                                                                 //
    "  >>> b_packed = nk.dots_pack(b, dtype=nk.bfloat16)\n"                                      //
    "  >>> distances = nk.dots_packed(a, b_packed)  # shape: [100,200]\n\n"                      //
    "With transposed=True, b is read as [depth,columns], packing b.T for the same products\n"    //
    "without a copy, like a weight W of y = x @ W.T for dots_packed_gradients().\n\n"            //
    "Signature:\n"                                                                               //
    "  >>> def dots_pack(b, /, dtype=None, *, out=None, transposed=False, threads=1,\n"          //
    "  ...               capabilities=None, stream=None) -> PackedMatrix: ...";

static PyObject *api_pack_common(PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames, nk_dtype_t default_dtype) {

    PyObject *b_obj = NULL;
    PyObject *dtype_obj = NULL;
    PyObject *out_obj = NULL;
    nk_size_t threads = 1;
    int transposed = 0;
    nk_capability_t capabilities = nk_cap_cpus_k;
    nk_stream_t stream = NULL;

    Py_ssize_t nkw = kwnames ? PyTuple_Size(kwnames) : 0;
    Py_ssize_t total = nargs + nkw;

    if (nargs < 1 || nargs > 2 || total > 7) {
        PyErr_SetString(PyExc_TypeError, "pack requires 1-2 arguments: b, dtype");
        return NULL;
    }

    b_obj = args[0];

    for (Py_ssize_t i = 0; i < nkw; i++) {
        PyObject *name = PyTuple_GetItem(kwnames, i);
        if (PyUnicode_CompareWithASCIIString(name, "dtype") == 0) {
            if (nargs >= 2) {
                PyErr_SetString(PyExc_TypeError, "got multiple values for argument 'dtype'");
                return NULL;
            }
            dtype_obj = args[nargs + i];
        }
        else if (PyUnicode_CompareWithASCIIString(name, "out") == 0) {
            if (args[nargs + i] != Py_None) out_obj = args[nargs + i];
        }
        // Only dots_pack, whose dtype has no default, packs a transpose
        else if (default_dtype == nk_dtype_unknown_k && PyUnicode_CompareWithASCIIString(name, "transposed") == 0) {
            transposed = PyObject_IsTrue(args[nargs + i]);
            if (transposed < 0) return NULL;
        }
        else if (PyUnicode_CompareWithASCIIString(name, "threads") == 0) {
            Py_ssize_t t = PyLong_AsSsize_t(args[nargs + i]);
            if (t == -1 && PyErr_Occurred()) return NULL;
            threads = (nk_size_t)(t >= 0 ? t : 0);
        }
        else if (PyUnicode_CompareWithASCIIString(name, "capabilities") == 0) {
            if (!parse_capabilities_keyword(args[nargs + i], &capabilities)) return NULL;
        }
        else if (!parse_dispatch_keyword(name, args[nargs + i], &capabilities, &stream)) return NULL;
    }
    if (nargs >= 2) dtype_obj = args[1];

    nk_dtype_t target_dtype = dtype_obj ? py_object_to_nk_dtype(dtype_obj) : default_dtype;
    if (dtype_obj && target_dtype == nk_dtype_unknown_k) return NULL;

    DLDevice const device = py_object_device(b_obj);
    if (device.device_type != kDLCPU && !device_capabilities(device, &capabilities)) return NULL;
    // A GPU pack runs the GPU bits of the mask, from the device of b or from `capabilities=`
    int const on_gpu = (capabilities & nk_cap_gpus_k) != 0;
    if (on_gpu) capabilities &= nk_cap_gpus_k;
    if (out_obj && !PyObject_TypeCheck(out_obj, TensorType)) {
        PyErr_SetString(PyExc_TypeError, "out must be a Tensor");
        return NULL;
    }
    if (out_obj && (!on_gpu || !same_device(((Tensor *)out_obj)->device, device))) {
        PyErr_SetString(PyExc_ValueError, "out must be on the device of b, as packing on the host allocates its own");
        return NULL;
    }
    if (on_gpu && !out_obj) {
        PyErr_SetString(PyExc_ValueError, "packing on a GPU needs out=, a Tensor its device reaches of " //
                                          "PackedMatrix.pack_size(columns, depth, dtype, capabilities=...) bytes");
        return NULL;
    }

    Py_buffer b_buffer;
    nk_buffer_backing_t b_backing;
    if (!matrix_get_buffer(b_obj, &b_buffer, &b_backing)) {
        PyErr_SetString(PyExc_TypeError, "b must support buffer protocol or __array_interface__");
        return NULL;
    }

    if (b_buffer.ndim != 2) {
        PyBuffer_Release(&b_buffer);
        PyErr_SetString(PyExc_ValueError, "b must be a 2D matrix");
        return NULL;
    }

    nk_dtype_t src_dtype = resolve_nk_dtype_in_py_buffer(&b_buffer);
    if (src_dtype == nk_dtype_unknown_k) {
        PyErr_Format(PyExc_TypeError, "Unsupported buffer format '%s'", b_buffer.format);
        PyBuffer_Release(&b_buffer);
        return NULL;
    }
    // Auto-infer target dtype from input when no explicit dtype was provided
    if (target_dtype == nk_dtype_unknown_k) target_dtype = src_dtype;
    if (b_buffer.strides[0] < 0 || b_buffer.strides[1] < 0) {
        PyBuffer_Release(&b_buffer);
        PyErr_SetString(PyExc_ValueError, "packing does not support negative strides");
        return NULL;
    }

    // A transposed b holds depth rows of columns values
    nk_size_t columns = (nk_size_t)b_buffer.shape[transposed];
    nk_size_t depth = (nk_size_t)b_buffer.shape[!transposed];
    // A whole-byte buffer counts storage values; `depth` counts dimensions, a multiple of the values per byte.
    depth *= nk_dimensions_per_value(target_dtype);
    nk_size_t row_stride = (nk_size_t)b_buffer.strides[0];
    nk_size_t col_stride = (nk_size_t)b_buffer.strides[1];

    // Allow uint8 input when target is a sub-byte type like uint1 (bits stored as uint8 bytes)
    int is_subbyte = nk_dimensions_per_value(target_dtype) > 1;
    if (src_dtype != target_dtype && !(is_subbyte && src_dtype == nk_u8_k)) {
        PyBuffer_Release(&b_buffer);
        PyErr_Format(PyExc_TypeError, "Input dtype '%s' does not match target dtype '%s'.",
                     nk_dtype_to_pybuffer_typestr(src_dtype), nk_dtype_to_pybuffer_typestr(target_dtype));
        return NULL;
    }
    if (col_stride != (nk_size_t)b_buffer.itemsize) {
        PyBuffer_Release(&b_buffer);
        PyErr_SetString(PyExc_ValueError, "Input matrix must be row-contiguous");
        return NULL;
    }

    // Get packed size via punned dispatch
    nk_dots_pack_size_punned_t size_fn = NULL;
    nk_capability_t cap = nk_cap_serial_k;
    nk_find_kernel_punned(nk_kernel_dots_pack_size_k, target_dtype, capabilities, (nk_kernel_punned_t *)&size_fn, &cap);
    if (!size_fn || !cap) {
        PyBuffer_Release(&b_buffer);
        PyErr_Format(PyExc_LookupError, "No packing kernel for dtype '%s'", nk_dtype_to_pybuffer_typestr(target_dtype));
        return NULL;
    }
    nk_size_t packed_size = 0;
    if (!check_status(size_fn(columns, depth, &packed_size))) {
        PyBuffer_Release(&b_buffer);
        return NULL;
    }

    Tensor *out = (Tensor *)out_obj;
    if (out) {
        size_t out_bytes = nk_dtype_bytes_per_value(out->dtype);
        for (size_t i = 0; i < out->rank; i++)
            out_bytes *= (size_t)storage_extent(out->dtype, out->rank, out->shape, i);
        if (!strides_are_c_contiguous(out->dtype, out->rank, out->shape, out->strides) || out_bytes < packed_size) {
            PyBuffer_Release(&b_buffer);
            PyErr_Format(PyExc_ValueError, "out must be a C-contiguous Tensor of at least %zu bytes",
                         (size_t)packed_size);
            return NULL;
        }
    }

    PackedMatrix *packed = PyObject_NewVar(PackedMatrix, PackedMatrixType, out ? 0 : (Py_ssize_t)packed_size);
    if (!packed) {
        PyBuffer_Release(&b_buffer);
        PyErr_NoMemory();
        return NULL;
    }

    packed->dtype = target_dtype;
    packed->columns = columns;
    packed->depth = depth;
    packed->capabilities = capabilities;
    packed->device = device;
    packed->storage = (PyObject *)out;
    Py_XINCREF(packed->storage);
    packed->data = out ? out->data : packed->start;

    nk_dots_pack_punned_t pack_fn = NULL;
    cap = nk_cap_serial_k;
    nk_find_kernel_punned(transposed ? nk_kernel_dots_pack_transposed_k : nk_kernel_dots_pack_k, target_dtype,
                          capabilities, (nk_kernel_punned_t *)&pack_fn, &cap);
    if (!pack_fn || !cap) {
        Py_DECREF(packed);
        PyBuffer_Release(&b_buffer);
        PyErr_Format(PyExc_LookupError, "No pack kernel for dtype '%s'", nk_dtype_to_pybuffer_typestr(target_dtype));
        return NULL;
    }

    nk_dots_pack_task_t const task = {.kernel = pack_fn,
                                      .b = b_buffer.buf,
                                      .columns = columns,
                                      .depth = depth,
                                      .b_stride = row_stride,
                                      .b_packed = packed->data,
                                      .stream = stream};
    PyThreadState *save = PyEval_SaveThread();
    // A GPU packs every column itself, in one launch rather than the thread pool
    nk_status_t const status = on_gpu ? pack_fn(task.b, columns, depth, row_stride, task.b_packed, 0, columns, stream)
                                      : nk_parallel_dots_pack(&task, threads);
    PyEval_RestoreThread(save);

    PyBuffer_Release(&b_buffer);
    if (!check_status(status)) {
        Py_DECREF(packed);
        return NULL;
    }
    return (PyObject *)packed;
}

PyObject *api_dots_pack(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    nk_unused_(self);
    return api_pack_common(args, nargs, kwnames, nk_dtype_unknown_k);
}

char const doc_dots_packed[] =                                                             //
    "dots_packed(a, b, /, *, out=None, workspace=None, rows_begin=None, rows_end=None,\n"  //
    "threads=1) -> Tensor\n\n"                                                             //
    "Compute row-wise dot products between matrix a and pre-packed matrix b.\n\n"          //
    "Args:\n"                                                                              //
    "  a (array_like): Query matrix with shape [rows,depth], on the device of b.\n"        //
    "  b (PackedMatrix): Matrix packed with dots_pack(); shape [columns,depth].\n"         //
    "  out (Tensor, optional): C-contiguous output tensor with shape\n"                    //
    "    [rows,columns] and matching output dtype. Required, on the same GPU,\n"           //
    "    when b was packed on a GPU.\n"                                                    //
    "  workspace (buffer, optional): Scratch the GPU of b reaches, sized by\n"             //
    "    dots_packed_workspace(a, b), and required where its smallest_bytes is not 0.\n"   //
    "    Every CPU kernel reports 0, so the CPU accepts and ignores it.\n"                 //
    "  rows_begin (int, optional): First row of a to process, defaulting to 0.\n"          //
    "  rows_end (int, optional): One-past-last row of a to process, defaulting to rows.\n" //
    "  threads (int, optional): Worker threads, defaulting to 1; ignored on a GPU.\n"      //
    "  stream (int, optional): The GPU stream handle to queue on, defaulting to 0.\n\n"    //
    "Returns:\n"                                                                           //
    "  Tensor: Dot-product matrix with shape [rows,columns].\n"                            //
    "  Returns out when provided.\n\n"                                                     //
    "Note:\n"                                                                              //
    "  Equivalent to A @ B.T where B is the original unpacked matrix.\n"                   //
    "  On a GPU it runs the device's kernel and returns before it finishes.\n\n"           //
    "Signature:\n"                                                                         //
    "  >>> def dots_packed(a, b, /, *, out=None, workspace=None, rows_begin=None,\n"       //
    "  ...                 rows_end=None, threads=1) -> Tensor: ...";

PyObject *api_dots_packed(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    nk_unused_(self);
    return api_packed_common(args, nargs, kwnames, &spec_dots);
}

/** dB tile shapes as columns by depth, largest first: multiples of the micro-kernels' 8 and 12
 *  columns and 12 and 32 depth values, then whole 96-deep NEON blocks. */
static nk_size_t const dots_gradients_b_shapes_[4][2] = {{96, 256}, {96, 96}, {48, 96}, {24, 96}};

/** Bytes of narrowed dC a dA tile keeps on its worker's stack, within macOS's 512 KiB stacks. */
enum { dots_gradients_narrowed_bytes_k = 256 * 1024 };

/** Both gradients of C = A × Bᵀ: the first @c b_tiles tiles are 2D tiles of dB, each summing every
 *  row, and the rest narrow 64 rows of dC into the pack's dtype, as many at a time as the stack
 *  buffer holds, and multiply them by the transposed pack for dA, filling in around them. Rows too
 *  wide for the stack narrow one at a time into @c wide_rows, one row per worker. */
typedef struct {
    nk_dots_packed_punned_t a_kernel;
    nk_dots_packed_gradients_punned_t b_kernel;
    nk_kernel_cast_punned_t cast_kernel;
    void const *b_transposed_packed;
    char const *a;
    char const *c_gradient;
    char *a_gradient;
    char *b_gradient;
    nk_byte_t *wide_rows;
    nk_dtype_t dtype;
    nk_size_t rows, columns, depth;
    nk_size_t a_stride, c_gradient_stride, a_gradient_stride, b_gradient_stride;
    nk_size_t b_tiles, b_column_tiles, b_tile_columns, b_tile_depth;
    nk_stream_t stream;
} dots_gradients_task_t;

/** Whether all @p count F32 values at @p values are finite. */
static int dots_gradients_finite_(nk_f32_t const *values, nk_size_t count) {
    nk_u32_t specials = 0;
    for (nk_size_t index = 0; index < count; ++index) {
        nk_fui32_t bits;
        bits.f = values[index];
        specials |= (bits.u & 0x7F800000u) == 0x7F800000u;
    }
    return !specials;
}

/** Buffers for summing one dA row again: a narrowed band of dC, the band's products, the products
 *  of a probe row, and their F64 sums. */
typedef struct {
    nk_byte_t *narrowed;
    nk_f32_t *products;
    nk_f32_t *probes;
    nk_f64_t *sums;
} dots_gradients_rescue_t;

/** Multiplies @p narrowed, a narrowed row of dC, by the transposed pack into @p products. */
static nk_status_t dots_gradients_multiply_row_(dots_gradients_task_t const *task, nk_byte_t const *narrowed,
                                                nk_f32_t *products) {
    return task->a_kernel(narrowed, task->b_transposed_packed, products, 1, task->depth, task->columns,
                          task->columns * nk_dtype_bytes_per_value(task->dtype), task->depth * sizeof(nk_f32_t), NULL,
                          0, task->stream);
}

/** Narrows the gradients of a finite dC row with exponents from @p exponent_low to
 *  @p exponent_high, scaled by 2^-shift, into @p narrowed, toward zero, and the rest to zero. */
static nk_status_t dots_gradients_narrow_band_(dots_gradients_task_t const *task, nk_f32_t const *gradients,
                                               nk_i32_t exponent_low, nk_i32_t exponent_high, nk_i32_t shift,
                                               nk_byte_t *narrowed) {
    // F16 keeps 10 of F32's 23 mantissa bits and BF16 7, so clearing the rest rounds toward zero
    nk_u32_t const kept_bits = task->dtype == nk_f16_k ? 0xFFFFE000u : 0xFFFF0000u;
    nk_size_t const value_bytes = nk_dtype_bytes_per_value(task->dtype);
    nk_f32_t scaled[256];
    for (nk_size_t begin = 0; begin < task->columns; begin += 256) {
        nk_size_t const count = nk_min_of_two((nk_size_t)256, task->columns - begin);
        for (nk_size_t column = 0; column < count; ++column) {
            int exponent;
            nk_f32_t const gradient = gradients[begin + column];
            frexpf(gradient, &exponent);
            nk_fui32_t bits;
            bits.f = gradient != 0 && exponent - 1 >= exponent_low && exponent - 1 <= exponent_high
                         ? ldexpf(gradient, -shift)
                         : 0;
            bits.u &= kept_bits;
            scaled[column] = bits.f;
        }
        nk_status_t const status = task->cast_kernel(scaled, nk_f32_k, narrowed + begin * value_bytes, task->dtype,
                                                     count, task->stream);
        if (status != nk_success_k) return status;
    }
    return nk_success_k;
}

/** Sums dA row @p a_gradient again where its narrowed product came out infinite or NaN. A probe row
 *  keeps dC's zeros, infinities and NaNs and puts a tiny value of the same sign in place of every
 *  other gradient, so its product with the pack is infinite or NaN exactly where the true gradient
 *  is, and with the same value. Other outputs, which only a finite row of dC has, sum the row again
 *  in exponent bands, each narrowed toward zero under its own power of two so its products with the
 *  pack stay in range, add the bands in F64, and saturate at F32's largest value. */
static nk_status_t dots_gradients_rescue_row_(dots_gradients_task_t const *task, nk_f32_t const *gradients,
                                              nk_f32_t *a_gradient, dots_gradients_rescue_t const *rescue) {
    // F16 bands of 28 binades top out at 2^14 and BF16 bands of 64 at 2^-40, far from overflow
    int const f16 = task->dtype == nk_f16_k;
    nk_i32_t const band_width = f16 ? 28 : 64, band_top = f16 ? 14 : -40;
    nk_f32_t const probe = f16 ? 0x1p-14f : 0x1p-64f;
    nk_size_t const value_bytes = nk_dtype_bytes_per_value(task->dtype);
    nk_f32_t probes[256];
    int const finite_row = dots_gradients_finite_(gradients, task->columns);
    nk_status_t status = nk_success_k;
    for (nk_size_t begin = 0; begin < task->columns && status == nk_success_k; begin += 256) {
        nk_size_t const count = nk_min_of_two((nk_size_t)256, task->columns - begin);
        for (nk_size_t index = 0; index < count; ++index) {
            nk_f32_t const gradient = gradients[begin + index];
            probes[index] = !dots_gradients_finite_(&gradient, 1) || gradient == 0 ? gradient
                                                                                   : copysignf(probe, gradient);
        }
        status = task->cast_kernel(probes, nk_f32_k, rescue->narrowed + begin * value_bytes, task->dtype, count,
                                   task->stream);
    }
    if (status == nk_success_k) status = dots_gradients_multiply_row_(task, rescue->narrowed, rescue->probes);
    if (status != nk_success_k) return status;
    if (!finite_row) {
        memcpy(a_gradient, rescue->probes, task->depth * sizeof(nk_f32_t));
        return nk_success_k;
    }
    int highest = INT_MIN, lowest = INT_MAX;
    for (nk_size_t column = 0; column < task->columns; ++column) {
        int exponent;
        if (gradients[column] == 0) continue;
        frexpf(gradients[column], &exponent);
        if (exponent - 1 > highest) highest = exponent - 1;
        if (exponent - 1 < lowest) lowest = exponent - 1;
    }
    for (nk_size_t column = 0; column < task->depth; ++column) rescue->sums[column] = 0;
    for (nk_i32_t band_high = highest; highest != INT_MIN && band_high >= lowest; band_high -= band_width) {
        nk_i32_t const shift = band_high - band_top;
        status = dots_gradients_narrow_band_(task, gradients, band_high - band_width + 1, band_high, shift,
                                             rescue->narrowed);
        if (status != nk_success_k) return status;
        status = dots_gradients_multiply_row_(task, rescue->narrowed, rescue->products);
        if (status != nk_success_k) return status;
        for (nk_size_t column = 0; column < task->depth; ++column)
            rescue->sums[column] += ldexp((nk_f64_t)rescue->products[column], shift);
    }
    nk_f32_t const largest = 3.40282347e+38f;
    for (nk_size_t column = 0; column < task->depth; ++column) {
        nk_f64_t const sum = rescue->sums[column];
        a_gradient[column] = !dots_gradients_finite_(rescue->probes + column, 1) ? rescue->probes[column]
                             : sum > largest                                     ? largest
                             : sum < -largest                                    ? -largest
                                                                                 : (nk_f32_t)sum;
    }
    return nk_success_k;
}

/** Sums again every row of a block of dA whose narrowed product came out infinite or NaN,
 *  allocating the rescue buffers the first time a tile needs them. */
static nk_status_t dots_gradients_rescue_block_(dots_gradients_task_t const *task, nk_size_t begin, nk_size_t count,
                                                dots_gradients_rescue_t *rescue) {
    for (nk_size_t row = 0; row < count; ++row) {
        nk_f32_t const *gradients = (nk_f32_t const *)(task->c_gradient + (begin + row) * task->c_gradient_stride);
        nk_f32_t *a_gradient = (nk_f32_t *)(task->a_gradient + (begin + row) * task->a_gradient_stride);
        if (dots_gradients_finite_(a_gradient, task->depth)) continue;
        if (!rescue->narrowed) {
            rescue->narrowed = (nk_byte_t *)malloc(task->columns * nk_dtype_bytes_per_value(task->dtype));
            rescue->products = (nk_f32_t *)malloc(task->depth * sizeof(nk_f32_t));
            rescue->probes = (nk_f32_t *)malloc(task->depth * sizeof(nk_f32_t));
            rescue->sums = (nk_f64_t *)malloc(task->depth * sizeof(nk_f64_t));
            if (!rescue->narrowed || !rescue->products || !rescue->probes || !rescue->sums) return nk_bad_alloc_k;
        }
        nk_status_t const status = dots_gradients_rescue_row_(task, gradients, a_gradient, rescue);
        if (status != nk_success_k) return status;
    }
    return nk_success_k;
}

static nk_status_t dots_gradients_tile_(nk_size_t tile_index, nk_size_t worker_index, void *context) {
    dots_gradients_task_t const *task = (dots_gradients_task_t const *)context;
    nk_size_t const value_bytes = nk_dtype_bytes_per_value(task->dtype);
    if (tile_index >= task->b_tiles) {
        nk_size_t const a_tile = tile_index - task->b_tiles;
        nk_size_t const tile_begin = a_tile * NUMKONG_PARALLEL_PACKED_TILE;
        nk_size_t const tile_end = nk_min_of_two(tile_begin + NUMKONG_PARALLEL_PACKED_TILE, task->rows);
        if (!task->depth) return nk_success_k;
        // A product over no columns is zero
        if (!task->columns) {
            for (nk_size_t row = tile_begin; row < tile_end; ++row)
                memset(task->a_gradient + row * task->a_gradient_stride, 0, task->depth * sizeof(nk_f32_t));
            return nk_success_k;
        }
        nk_byte_t stack_rows[dots_gradients_narrowed_bytes_k];
        nk_size_t const narrowed_stride = task->columns * value_bytes;
        nk_size_t const fitting_rows = dots_gradients_narrowed_bytes_k / narrowed_stride;
        nk_byte_t *narrowed = task->wide_rows ? task->wide_rows + worker_index * narrowed_stride : stack_rows;
        // Whole groups of 4 rows feed the 4-row micro-kernels
        nk_size_t const step = task->wide_rows ? 1
                                               : nk_min_of_two(NUMKONG_PARALLEL_PACKED_TILE,
                                                               fitting_rows < 4 ? fitting_rows : fitting_rows / 4 * 4);
        dots_gradients_rescue_t rescue = {NULL, NULL, NULL, NULL};
        nk_status_t status = nk_success_k;
        for (nk_size_t begin = tile_begin; begin < tile_end && status == nk_success_k; begin += step) {
            nk_size_t const count = nk_min_of_two(step, tile_end - begin);
            for (nk_size_t row = 0; row < count && status == nk_success_k; ++row)
                status = task->cast_kernel(task->c_gradient + (begin + row) * task->c_gradient_stride, nk_f32_k,
                                           narrowed + row * narrowed_stride, task->dtype, task->columns, task->stream);
            if (status == nk_success_k)
                status = task->a_kernel(narrowed, task->b_transposed_packed,
                                        task->a_gradient + begin * task->a_gradient_stride, count, task->depth,
                                        task->columns, narrowed_stride, task->a_gradient_stride, NULL, 0, task->stream);
            if (status == nk_success_k) status = dots_gradients_rescue_block_(task, begin, count, &rescue);
        }
        free(rescue.narrowed), free(rescue.products), free(rescue.probes), free(rescue.sums);
        return status;
    }
    nk_size_t const column_begin = (tile_index % task->b_column_tiles) * task->b_tile_columns;
    nk_size_t const depth_begin = (tile_index / task->b_column_tiles) * task->b_tile_depth;
    return task->b_kernel(
        (nk_f32_t const *)(task->c_gradient + column_begin * sizeof(nk_f32_t)), task->a + depth_begin * value_bytes,
        (nk_f32_t *)(task->b_gradient + column_begin * task->b_gradient_stride + depth_begin * sizeof(nk_f32_t)),
        task->rows, nk_min_of_two(task->b_tile_columns, task->columns - column_begin),
        nk_min_of_two(task->b_tile_depth, task->depth - depth_begin), task->c_gradient_stride, task->a_stride,
        task->b_gradient_stride, task->stream);
}

/** Checks @p view is a row-contiguous @p dtype matrix of @p rows by @p columns, or raises. */
static int dots_gradients_matrix_(Py_buffer const *view, nk_dtype_t dtype, nk_size_t rows, nk_size_t columns,
                                  char const *name) {
    if (view->ndim != 2 || resolve_nk_dtype_in_py_buffer(view) != dtype || (nk_size_t)view->shape[0] != rows ||
        (nk_size_t)view->shape[1] != columns || view->strides[1] != (Py_ssize_t)nk_dtype_bytes_per_value(dtype) ||
        view->strides[0] < 0 || (uintptr_t)view->buf % nk_dtype_bytes_per_value(dtype) ||
        (nk_size_t)view->strides[0] % nk_dtype_bytes_per_value(dtype)) {
        PyErr_Format(PyExc_ValueError, "%s must be an aligned row-contiguous %s matrix of shape (%zu, %zu)", name,
                     nk_dtype_python_name(dtype), (size_t)rows, (size_t)columns);
        return 0;
    }
    return 1;
}

/** Whether two checked matrices share a byte in any pair of their rows, comparing addresses as
 *  integers, so column slices of one buffer side by side stay apart. */
static int dots_gradients_overlap_(Py_buffer const *first, Py_buffer const *second) {
    if (!first->len || !second->len) return 0;
    uintptr_t const first_begin = (uintptr_t)first->buf, second_begin = (uintptr_t)second->buf;
    uintptr_t const first_width = (uintptr_t)(first->shape[1] * first->strides[1]),
                    second_width = (uintptr_t)(second->shape[1] * second->strides[1]);
    uintptr_t const first_stride = (uintptr_t)first->strides[0], second_stride = (uintptr_t)second->strides[0];
    uintptr_t const first_rows = (uintptr_t)first->shape[0], second_rows = (uintptr_t)second->shape[0];
    if (first_begin + (first_rows - 1) * first_stride + first_width <= second_begin ||
        second_begin + (second_rows - 1) * second_stride + second_width <= first_begin)
        return 0;
    for (uintptr_t row = 0; row < second_rows; ++row) {
        uintptr_t const low = second_begin + row * second_stride, high = low + second_width;
        // Only the first row of the first matrix ending past this row's start can overlap it
        uintptr_t candidate = 0;
        if (low >= first_begin + first_width)
            candidate = first_stride ? (low - first_begin - first_width) / first_stride + 1 : first_rows;
        if (candidate < first_rows && first_begin + candidate * first_stride < high) return 1;
    }
    return 0;
}

/** Acquires @p given as a writable f32 output of @p rows by @p columns, or allocates one. */
static int dots_gradients_out_(PyObject *given, nk_size_t rows, nk_size_t columns, char const *name, Py_buffer *view,
                               nk_buffer_backing_t *backing, PyObject **object, char **data, nk_size_t *stride) {
    if (given && given != Py_None) {
        if (!nk_get_buffer(given, view, PyBUF_WRITABLE | PyBUF_STRIDES | PyBUF_FORMAT, backing) ||
            !dots_gradients_matrix_(view, nk_f32_k, rows, columns, name))
            return 0;
        // Tiles write rows in parallel, so no row may reach into the next
        if (rows > 1 && (nk_size_t)view->strides[0] < columns * sizeof(nk_f32_t)) {
            PyErr_Format(PyExc_ValueError, "%s rows must not overlap", name);
            return 0;
        }
        Py_INCREF(given);
        *object = given;
        *data = (char *)view->buf;
        *stride = (nk_size_t)view->strides[0];
        return 1;
    }
    Py_ssize_t const shape[2] = {(Py_ssize_t)rows, (Py_ssize_t)columns};
    Tensor *tensor = Tensor_new(nk_f32_k, 2, shape);
    if (!tensor) return 0;
    *object = (PyObject *)tensor;
    *data = tensor->data;
    *stride = columns * sizeof(nk_f32_t);
    return 1;
}

char const doc_dots_packed_gradients[] =                                                              //
    "dots_packed_gradients(a, b_transposed, c_gradient, /, *, a_gradient=None, b_gradient=None,\n"    //
    "threads=1, capabilities=None) -> tuple\n\n"                                                      //
    "Gradients of c = a @ b.T for a and for b, in float32.\n\n"                                       //
    "Args:\n"                                                                                         //
    "  a (array_like): The forward's [rows,depth] bfloat16 or float16 input with contiguous rows.\n"  //
    "  b_transposed (PackedMatrix): b packed by dots_pack(b, transposed=True) in the dtype of a.\n"   //
    "  c_gradient (array_like): float32 [rows,columns] gradient of c with contiguous rows.\n"         //
    "  a_gradient (Tensor, optional): float32 [rows,depth] output, such as a slice of a wider one.\n" //
    "  b_gradient (Tensor, optional): float32 [columns,depth] output, overwritten.\n"                 //
    "  threads (int, optional): Worker threads, defaulting to 1, 0 for every allowed core.\n"         //
    "  capabilities (Capability, optional): CPU tiers for the gradient of b and the cast, every\n"    //
    "    enabled one by default. The gradient of a runs on the tier that packed b_transposed.\n\n"    //
    "Notes:\n"                                                                                        //
    "  The gradient of a narrows c_gradient into the dtype of a, as mixed-precision training does,\n" //
    "  a few rows at a time on each worker's stack, or one row per worker in one allocation when\n"   //
    "  c_gradient rows outgrow it. An infinite or NaN output takes the infinity or NaN of its true\n" //
    "  gradient, or, when that is finite, sums a finite row again in float64 over bands of its\n"     //
    "  gradients, each narrowed under its own power of two. The gradient of b sums the float32\n"     //
    "  c_gradient in row order in float32, within (rows + 2) * 2**-22 of the sum of magnitudes of\n"  //
    "  its terms, plus (rows + 1) * 2**-150 for products that round to subnormals, and an output\n"   //
    "  that leaves float32 sums again in float64. A finite true gradient past float32's range\n"      //
    "  saturates at its largest value. Inputs and outputs are aligned to their dtype, and outputs\n"  //
    "  are writable, with rows apart from the inputs and from each other.\n\n"                        //
    "Returns:\n"                                                                                      //
    "  tuple[Tensor, Tensor]: The gradients of a and b, the given ones or new ones.\n\n"              //
    "Signature:\n"                                                                                    //
    "  >>> def dots_packed_gradients(a, b_transposed, c_gradient, /, *, a_gradient=None,\n"           //
    "  ...                           b_gradient=None, threads=1, capabilities=None) -> tuple: ...";

PyObject *api_dots_packed_gradients(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    nk_unused_(self);
    PyObject *result = NULL, *a_gradient_object = NULL, *b_gradient_object = NULL;
    PyObject *a_gradient_given = NULL, *b_gradient_given = NULL;
    nk_size_t threads = 1;
    nk_stream_t stream = NULL;
    if (nargs != 3) {
        PyErr_SetString(PyExc_TypeError, "dots_packed_gradients() takes a, b_transposed and c_gradient positionally");
        return NULL;
    }
    if (!PyObject_TypeCheck(args[1], PackedMatrixType)) {
        PyErr_SetString(PyExc_TypeError, "b_transposed must be a PackedMatrix from dots_pack(b, transposed=True)");
        return NULL;
    }
    PackedMatrix const *packed = (PackedMatrix const *)args[1];
    nk_capability_t capabilities = nk_cap_cpus_k;
    Py_ssize_t const nkw = kwnames ? PyTuple_Size(kwnames) : 0;
    for (Py_ssize_t i = 0; i < nkw; i++) {
        PyObject *name = PyTuple_GetItem(kwnames, i);
        PyObject *value = args[nargs + i];
        if (PyUnicode_CompareWithASCIIString(name, "a_gradient") == 0) a_gradient_given = value;
        else if (PyUnicode_CompareWithASCIIString(name, "b_gradient") == 0) b_gradient_given = value;
        else if (PyUnicode_CompareWithASCIIString(name, "threads") == 0) {
            Py_ssize_t t = PyLong_AsSsize_t(value);
            if (t == -1 && PyErr_Occurred()) return NULL;
            threads = (nk_size_t)(t >= 0 ? t : 0);
        }
        else if (!parse_dispatch_keyword(name, value, &capabilities, &stream)) return NULL;
    }

    if ((packed->capabilities & nk_cap_gpus_k) || stream) {
        PyErr_SetString(PyExc_ValueError, "dots_packed_gradients() runs on CPUs, from a CPU pack and no stream");
        return NULL;
    }
    capabilities &= nk_cap_cpus_k;
    dots_gradients_task_t task = {.b_transposed_packed = packed->data,
                                  .dtype = packed->dtype,
                                  .depth = packed->columns,
                                  .columns = packed->depth};
    Py_buffer a_buffer = {0}, c_gradient_buffer = {0}, a_gradient_buffer = {0}, b_gradient_buffer = {0};
    nk_buffer_backing_t a_backing, c_gradient_backing, a_gradient_backing, b_gradient_backing;
    if (!nk_get_buffer(args[0], &a_buffer, PyBUF_STRIDES | PyBUF_FORMAT, &a_backing)) goto cleanup;
    task.rows = a_buffer.ndim == 2 ? (nk_size_t)a_buffer.shape[0] : 0;
    if (!dots_gradients_matrix_(&a_buffer, task.dtype, task.rows, task.depth, "a") ||
        !nk_get_buffer(args[2], &c_gradient_buffer, PyBUF_STRIDES | PyBUF_FORMAT, &c_gradient_backing) ||
        !dots_gradients_matrix_(&c_gradient_buffer, nk_f32_k, task.rows, task.columns, "c_gradient"))
        goto cleanup;
    task.a = (char const *)a_buffer.buf;
    task.a_stride = (nk_size_t)a_buffer.strides[0];
    task.c_gradient = (char const *)c_gradient_buffer.buf;
    task.c_gradient_stride = (nk_size_t)c_gradient_buffer.strides[0];

    // dA runs on the tier whose stamp the pack carries, and `capabilities=` picks dB and the cast
    nk_kernel_punned_t pack_kernel = NULL;
    nk_capability_t pack_capability = 0, a_capability = 0, b_capability = 0, cast_capability = 0;
    nk_find_kernel_punned(nk_kernel_dots_pack_transposed_k, task.dtype, packed->capabilities, &pack_kernel,
                          &pack_capability);
    nk_find_kernel_punned(nk_kernel_dots_packed_k, task.dtype, pack_capability, (nk_kernel_punned_t *)&task.a_kernel,
                          &a_capability);
    nk_find_kernel_punned(nk_kernel_dots_packed_gradients_k, task.dtype, capabilities,
                          (nk_kernel_punned_t *)&task.b_kernel, &b_capability);
    nk_cast_find_kernel(nk_kernel_cast_k, nk_dtype_unknown_k, capabilities, (nk_kernel_punned_t *)&task.cast_kernel,
                        &cast_capability);
    if (!task.a_kernel || !task.b_kernel || !task.cast_kernel ||
        nk_kernel_output_dtype(nk_kernel_dots_packed_k, task.dtype) != nk_f32_k) {
        PyErr_Format(PyExc_LookupError, "No dots_packed_gradients kernels for dtype '%s'",
                     nk_dtype_python_name(task.dtype));
        goto cleanup;
    }
    if (!dots_gradients_out_(a_gradient_given, task.rows, task.depth, "a_gradient", &a_gradient_buffer,
                             &a_gradient_backing, &a_gradient_object, &task.a_gradient, &task.a_gradient_stride) ||
        !dots_gradients_out_(b_gradient_given, task.columns, task.depth, "b_gradient", &b_gradient_buffer,
                             &b_gradient_backing, &b_gradient_object, &task.b_gradient, &task.b_gradient_stride))
        goto cleanup;
    if (dots_gradients_overlap_(&a_gradient_buffer, &a_buffer) ||
        dots_gradients_overlap_(&a_gradient_buffer, &c_gradient_buffer) ||
        dots_gradients_overlap_(&b_gradient_buffer, &a_buffer) ||
        dots_gradients_overlap_(&b_gradient_buffer, &c_gradient_buffer) ||
        dots_gradients_overlap_(&a_gradient_buffer, &b_gradient_buffer)) {
        PyErr_SetString(PyExc_ValueError, "a_gradient and b_gradient must be disjoint from the inputs and each other");
        goto cleanup;
    }
    nk_size_t const workers = threads ? threads : nk_parallel_concurrency();
    // The largest dB tiles that still give every worker one, as each sums every row
    nk_size_t const shapes = sizeof(dots_gradients_b_shapes_) / sizeof(dots_gradients_b_shapes_[0]);
    for (nk_size_t shape = 0; shape != shapes; ++shape) {
        task.b_tile_columns = dots_gradients_b_shapes_[shape][0];
        task.b_tile_depth = dots_gradients_b_shapes_[shape][1];
        task.b_column_tiles = nk_size_divide_round_up_(task.columns, task.b_tile_columns);
        task.b_tiles = task.b_column_tiles * nk_size_divide_round_up_(task.depth, task.b_tile_depth);
        if (task.b_tiles >= workers) break;
    }
    nk_size_t const a_tiles = nk_size_divide_round_up_(task.rows, NUMKONG_PARALLEL_PACKED_TILE);
    nk_size_t const narrowed_stride = task.columns * nk_dtype_bytes_per_value(task.dtype);
    if (a_tiles && narrowed_stride > dots_gradients_narrowed_bytes_k) {
        // No more workers run than there are tiles
        nk_size_t wide_bytes;
        if (!nk_size_mul_checked_(nk_min_of_two(workers, task.b_tiles + a_tiles), narrowed_stride, &wide_bytes)) {
            PyErr_SetString(PyExc_OverflowError, "dots_packed_gradients() scratch rows overflow the address space");
            goto cleanup;
        }
        task.wide_rows = (nk_byte_t *)PyMem_Malloc(wide_bytes);
        if (!task.wide_rows) {
            PyErr_NoMemory();
            goto cleanup;
        }
    }
    {
        PyThreadState *save = PyEval_SaveThread();
        nk_status_t const status = nk_parallel_for_tiles(task.b_tiles + a_tiles, workers, dots_gradients_tile_, &task);
        PyEval_RestoreThread(save);
        if (check_status(status)) result = PyTuple_Pack(2, a_gradient_object, b_gradient_object);
    }
cleanup:
    PyMem_Free(task.wide_rows);
    Py_XDECREF(a_gradient_object);
    Py_XDECREF(b_gradient_object);
    PyBuffer_Release(&a_buffer);
    PyBuffer_Release(&c_gradient_buffer);
    PyBuffer_Release(&a_gradient_buffer);
    PyBuffer_Release(&b_gradient_buffer);
    return result;
}

char const doc_hammings_pack[] =                                           //
    "hammings_pack(b, /, dtype='uint1', *, threads=1) -> PackedMatrix\n\n" //
    "Pack a 2D matrix for repeated set-distance cross operations.\n\n"     //
    "Args:\n"                                                              //
    "  b (array_like): Source matrix with shape [columns,depth].\n"        //
    "  dtype (str, optional): Packing dtype. Default: 'uint1'.\n"          //
    "    For 'uint1', packed bits are represented as uint8 bytes.\n"       //
    "  threads (int, optional): Worker threads, defaulting to 1.\n\n"      //
    "Returns:\n"                                                           //
    "  PackedMatrix: Opaque packed matrix accepted by hammings_packed()\n" //
    "    and jaccards_packed().\n\n"                                       //
    "Signature:\n"                                                         //
    "  >>> def hammings_pack(b, /, dtype='uint1', *, threads=1) -> PackedMatrix: ...";

PyObject *api_hammings_pack(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    nk_unused_(self);
    return api_pack_common(args, nargs, kwnames, nk_u1_k);
}

char const doc_hammings_packed[] =                                                            //
    "hammings_packed(a, b, /, *, out=None, workspace=None, rows_begin=None, rows_end=None,\n" //
    "threads=1) -> Tensor\n\n"                                                                //
    "Compute row-wise Hamming distances between matrix a and pre-packed b.\n\n"               //
    "Args:\n"                                                                                 //
    "  a (array_like): Query matrix with shape [rows,depth].\n"                               //
    "  b (PackedMatrix): Matrix packed with hammings_pack();\n"                               //
    "    shape [columns,depth].\n"                                                            //
    "  out (Tensor, optional): C-contiguous output tensor with shape\n"                       //
    "    [rows,columns] and dtype uint32.\n"                                                  //
    "  workspace (buffer, optional): Scratch the GPU of b reaches, sized by\n"                //
    "    hammings_packed_workspace(a, b), and required where its smallest_bytes is not 0.\n"  //
    "    Every CPU kernel reports 0, so the CPU accepts and ignores it.\n"                    //
    "  rows_begin (int, optional): First row of a to process, defaulting to 0.\n"             //
    "  rows_end (int, optional): One-past-last row of a to process, defaulting to rows.\n"    //
    "  threads (int, optional): Worker threads, defaulting to 1.\n\n"                         //
    "Returns:\n"                                                                              //
    "  Tensor: Hamming-distance matrix with shape [rows,columns].\n"                          //
    "  Returns out when provided.\n\n"                                                        //
    "Note:\n"                                                                                 //
    "  Output dtype is uint32; Hamming distances are unsigned integer counts.\n\n"            //
    "Signature:\n"                                                                            //
    "  >>> def hammings_packed(a, b, /, *, out=None, workspace=None, rows_begin=None,\n"      //
    "  ...                     rows_end=None, threads=1) -> Tensor: ...";

PyObject *api_hammings_packed(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    nk_unused_(self);
    return api_packed_common(args, nargs, kwnames, &spec_hammings);
}

char const doc_jaccards_packed[] =                                                            //
    "jaccards_packed(a, b, /, *, out=None, workspace=None, rows_begin=None, rows_end=None,\n" //
    "threads=1) -> Tensor\n\n"                                                                //
    "Compute row-wise Jaccard distances between matrix a and pre-packed b.\n\n"               //
    "Args:\n"                                                                                 //
    "  a (array_like): Query matrix with shape [rows,depth].\n"                               //
    "  b (PackedMatrix): Matrix packed with hammings_pack();\n"                               //
    "    shape [columns,depth].\n"                                                            //
    "  out (Tensor, optional): C-contiguous output tensor with\n"                             //
    "    shape [rows,columns] and matching output dtype.\n"                                   //
    "  workspace (buffer, optional): Scratch the GPU of b reaches, sized by\n"                //
    "    jaccards_packed_workspace(a, b), and required where its smallest_bytes is not 0.\n"  //
    "    Every CPU kernel reports 0, so the CPU accepts and ignores it.\n"                    //
    "  rows_begin (int, optional): First row of a to process, defaulting to 0.\n"             //
    "  rows_end (int, optional): One-past-last row of a to process, defaulting to rows.\n"    //
    "  threads (int, optional): Worker threads, defaulting to 1.\n\n"                         //
    "Returns:\n"                                                                              //
    "  Tensor: Jaccard-distance matrix with shape [rows,columns].\n"                          //
    "  Returns out when provided.\n\n"                                                        //
    "Note:\n"                                                                                 //
    "  Jaccard distances reuse the Hamming packing format.\n"                                 //
    "  Use hammings_pack() to prepare the packed matrix.\n\n"                                 //
    "Signature:\n"                                                                            //
    "  >>> def jaccards_packed(a, b, /, *, out=None, workspace=None, rows_begin=None,\n"      //
    "  ...                     rows_end=None, threads=1) -> Tensor: ...";

PyObject *api_jaccards_packed(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    nk_unused_(self);
    return api_packed_common(args, nargs, kwnames, &spec_jaccards);
}

char const doc_angulars_packed[] =                                                            //
    "angulars_packed(a, b, /, *, out=None, workspace=None, rows_begin=None, rows_end=None,\n" //
    "threads=1) -> Tensor\n\n"                                                                //
    "Compute row-wise angular distances between matrix a and pre-packed b.\n\n"               //
    "Args:\n"                                                                                 //
    "  a (array_like): Query matrix with shape [rows,depth], on the device of b.\n"           //
    "  b (PackedMatrix): Matrix packed with dots_pack();\n"                                   //
    "    shape [columns,depth].\n"                                                            //
    "  out (Tensor, optional): C-contiguous output tensor with\n"                             //
    "    shape [rows,columns] and matching output dtype. Required, on the\n"                  //
    "    same GPU, when b was packed on a GPU.\n"                                             //
    "  workspace (buffer, optional): Scratch the GPU of b reaches, sized by\n"                //
    "    angulars_packed_workspace(a, b), and required where its smallest_bytes is not 0.\n"  //
    "    Every CPU kernel reports 0, so the CPU accepts and ignores it.\n"                    //
    "  rows_begin (int, optional): First row of a to process, defaulting to 0.\n"             //
    "  rows_end (int, optional): One-past-last row of a to process, defaulting to rows.\n"    //
    "  threads (int, optional): Worker threads, defaulting to 1; ignored on a GPU.\n"         //
    "  stream (int, optional): The GPU stream handle to queue on, defaulting to 0.\n\n"       //
    "Returns:\n"                                                                              //
    "  Tensor: Angular-distance matrix with shape [rows,columns].\n"                          //
    "  Returns out when provided.\n\n"                                                        //
    "Note:\n"                                                                                 //
    "  Use dots_pack() to prepare the packed matrix — angular\n"                              //
    "  distances reuse the dot-product packing layout.\n\n"                                   //
    "Signature:\n"                                                                            //
    "  >>> def angulars_packed(a, b, /, *, out=None, workspace=None, rows_begin=None,\n"      //
    "  ...                     rows_end=None, threads=1) -> Tensor: ...";

PyObject *api_angulars_packed(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    nk_unused_(self);
    return api_packed_common(args, nargs, kwnames, &spec_angulars);
}

char const doc_euclideans_packed[] =                                                            //
    "euclideans_packed(a, b, /, *, out=None, workspace=None, rows_begin=None, rows_end=None,\n" //
    "threads=1) -> Tensor\n\n"                                                                  //
    "Compute row-wise Euclidean distances between matrix a and pre-packed b.\n\n"               //
    "Args:\n"                                                                                   //
    "  a (array_like): Query matrix with shape [rows,depth], on the device of b.\n"             //
    "  b (PackedMatrix): Matrix packed with dots_pack();\n"                                     //
    "    shape [columns,depth].\n"                                                              //
    "  out (Tensor, optional): C-contiguous output tensor with\n"                               //
    "    shape [rows,columns] and matching output dtype. Required, on the\n"                    //
    "    same GPU, when b was packed on a GPU.\n"                                               //
    "  workspace (buffer, optional): Scratch the GPU of b reaches, sized by\n"                  //
    "    euclideans_packed_workspace(a, b), and required where its smallest_bytes is not 0.\n"  //
    "    Every CPU kernel reports 0, so the CPU accepts and ignores it.\n"                      //
    "  rows_begin (int, optional): First row of a to process, defaulting to 0.\n"               //
    "  rows_end (int, optional): One-past-last row of a to process, defaulting to rows.\n"      //
    "  threads (int, optional): Worker threads, defaulting to 1; ignored on a GPU.\n"           //
    "  stream (int, optional): The GPU stream handle to queue on, defaulting to 0.\n\n"         //
    "Returns:\n"                                                                                //
    "  Tensor: Euclidean-distance matrix with shape [rows,columns].\n"                          //
    "  Returns out when provided.\n\n"                                                          //
    "Note:\n"                                                                                   //
    "  Use dots_pack() to prepare the packed matrix — Euclidean\n"                              //
    "  distances reuse the dot-product packing layout.\n\n"                                     //
    "Signature:\n"                                                                              //
    "  >>> def euclideans_packed(a, b, /, *, out=None, workspace=None, rows_begin=None,\n"      //
    "  ...                       rows_end=None, threads=1) -> Tensor: ...";

PyObject *api_euclideans_packed(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    nk_unused_(self);
    return api_packed_common(args, nargs, kwnames, &spec_euclideans);
}

char const doc_dots_packed_workspace[] =                                                 //
    "dots_packed_workspace(a, b, /, *, rows_begin=None, rows_end=None,\n"                //
    "capabilities=None, stream=None) -> Workspace\n\n"                                   //
    "The workspace= that dots_packed(a, b) takes for the same rows, as a Workspace of\n" //
    "fastest_bytes, smallest_bytes and bytes_per_slot, reading only the shape of a.\n"   //
    "capabilities= narrows a CPU pack's mask; a GPU pack sizes for its own mask, as\n"   //
    "dots_packed() runs. Every CPU kernel reports Workspace(0, 0, 0).\n\n"               //
    "Signature:\n"                                                                       //
    "  >>> def dots_packed_workspace(a, b, /, *, rows_begin=None, rows_end=None,\n"      //
    "  ...                           capabilities=None, stream=None) -> Workspace: ...";

PyObject *api_dots_packed_workspace(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    nk_unused_(self);
    return packed_workspace_common(args, nargs, kwnames, &spec_dots);
}

char const doc_angulars_packed_workspace[] =                                              //
    "angulars_packed_workspace(a, b, /, *, rows_begin=None, rows_end=None,\n"             //
    "capabilities=None, stream=None) -> Workspace\n\n"                                    //
    "The workspace= that angulars_packed(a, b) takes, as in dots_packed_workspace().\n\n" //
    "Signature:\n"                                                                        //
    "  >>> def angulars_packed_workspace(a, b, /, *, rows_begin=None, rows_end=None,\n"   //
    "  ...                               capabilities=None, stream=None) -> Workspace: ...";

PyObject *api_angulars_packed_workspace(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    nk_unused_(self);
    return packed_workspace_common(args, nargs, kwnames, &spec_angulars);
}

char const doc_euclideans_packed_workspace[] =                                              //
    "euclideans_packed_workspace(a, b, /, *, rows_begin=None, rows_end=None,\n"             //
    "capabilities=None, stream=None) -> Workspace\n\n"                                      //
    "The workspace= that euclideans_packed(a, b) takes, as in dots_packed_workspace().\n\n" //
    "Signature:\n"                                                                          //
    "  >>> def euclideans_packed_workspace(a, b, /, *, rows_begin=None, rows_end=None,\n"   //
    "  ...                                 capabilities=None, stream=None) -> Workspace: ...";

PyObject *api_euclideans_packed_workspace(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    nk_unused_(self);
    return packed_workspace_common(args, nargs, kwnames, &spec_euclideans);
}

char const doc_hammings_packed_workspace[] =                                              //
    "hammings_packed_workspace(a, b, /, *, rows_begin=None, rows_end=None,\n"             //
    "capabilities=None, stream=None) -> Workspace\n\n"                                    //
    "The workspace= that hammings_packed(a, b) takes, as in dots_packed_workspace().\n\n" //
    "Signature:\n"                                                                        //
    "  >>> def hammings_packed_workspace(a, b, /, *, rows_begin=None, rows_end=None,\n"   //
    "  ...                               capabilities=None, stream=None) -> Workspace: ...";

PyObject *api_hammings_packed_workspace(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    nk_unused_(self);
    return packed_workspace_common(args, nargs, kwnames, &spec_hammings);
}

char const doc_jaccards_packed_workspace[] =                                              //
    "jaccards_packed_workspace(a, b, /, *, rows_begin=None, rows_end=None,\n"             //
    "capabilities=None, stream=None) -> Workspace\n\n"                                    //
    "The workspace= that jaccards_packed(a, b) takes, as in dots_packed_workspace().\n\n" //
    "Signature:\n"                                                                        //
    "  >>> def jaccards_packed_workspace(a, b, /, *, rows_begin=None, rows_end=None,\n"   //
    "  ...                               capabilities=None, stream=None) -> Workspace: ...";

PyObject *api_jaccards_packed_workspace(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    nk_unused_(self);
    return packed_workspace_common(args, nargs, kwnames, &spec_jaccards);
}

char const doc_dots_symmetric[] =                                                                       //
    "dots_symmetric(vectors, /, *, dtype=None, out=None, workspace=None, rows_begin=None,\n"            //
    "rows_end=None, threads=1) -> Tensor\n\n"                                                           //
    "Compute the symmetric all-pairs dot-product matrix, the Gram matrix. Only the upper triangle of\n" //
    "the output is guaranteed to be initialized.\n\n"                                                   //
    "Args:\n"                                                                                           //
    "  vectors (array_like): Input matrix with shape [count,depth], or a CUDA or ROCm Tensor\n"         //
    "    from from_dlpack() to run on that GPU with its capabilities.\n"                                //
    "  dtype (str, optional): Optional dtype override for kernel dispatch.\n"                           //
    "  out (Tensor, optional): C-contiguous output tensor with shape\n"                                 //
    "    [count,count] and matching output dtype. Required, on the same GPU, for GPU vectors.\n"        //
    "  workspace (buffer, optional): Scratch the GPU of vectors reaches, sized by\n"                    //
    "    dots_symmetric_workspace(vectors), and required where its smallest_bytes is not 0.\n"          //
    "    Every CPU kernel reports 0, so the CPU accepts and ignores it.\n"                              //
    "  rows_begin (int, optional): First row to compute, defaulting to 0.\n"                            //
    "  rows_end (int, optional): One-past-last row to compute, defaulting to count.\n"                  //
    "    Only the upper triangle overlapping with the specified row range is filled.\n"                 //
    "  threads (int, optional): Worker threads, defaulting to 1; ignored on a GPU.\n"                   //
    "  capabilities (Capability, optional): A GPU mask, like nk.capabilities_enabled_metal(0),\n"       //
    "    runs on that GPU from memory it reaches, such as a Tensor.copy(capabilities=...),\n"           //
    "    and needs out= there too.\n"                                                                   //
    "  stream (int, optional): The GPU stream handle to queue on, defaulting to 0. A GPU call\n"        //
    "    returns before the kernel finishes.\n\n"                                                       //
    "Returns:\n"                                                                                        //
    "  Tensor: Symmetric dot-product matrix with shape [count,count].\n"                                //
    "  Returns out when provided.\n\n"                                                                  //
    "Example:\n"                                                                                        //
    "  >>> gram = nk.dots_symmetric(vectors)  # shape: [N,N]\n\n"                                       //
    "Signature:\n"                                                                                      //
    "  >>> def dots_symmetric(vectors, /, *, dtype=None, out=None, workspace=None,\n"                   //
    "  ...                    rows_begin=None, rows_end=None, threads=1) -> Tensor: ...";

PyObject *api_dots_symmetric( //
    PyObject *self, PyObject *const *args, Py_ssize_t const positional_args_count, PyObject *args_names_tuple) {
    nk_unused_(self);
    return api_symmetric_common(args, positional_args_count, args_names_tuple, &spec_dots);
}

char const doc_hammings_symmetric[] =                                                                     //
    "hammings_symmetric(vectors, /, *, dtype=None, out=None, workspace=None, rows_begin=None,\n"          //
    "rows_end=None, threads=1) -> Tensor\n\n"                                                             //
    "Compute the symmetric all-pairs Hamming-distance matrix. Only the upper triangle of the output is\n" //
    "guaranteed to be initialized.\n\n"                                                                   //
    "Args:\n"                                                                                             //
    "  vectors (array_like): Input matrix with shape [count,depth].\n"                                    //
    "    For dtype='uint1', packed bits are represented as uint8 bytes.\n"                                //
    "  dtype (str, optional): Optional dtype override for kernel dispatch.\n"                             //
    "  out (Tensor, optional): C-contiguous output tensor with shape\n"                                   //
    "    [count,count] and dtype uint32.\n"                                                               //
    "  workspace (buffer, optional): Scratch the GPU of vectors reaches, sized by\n"                      //
    "    hammings_symmetric_workspace(vectors), and required where its smallest_bytes is not 0.\n"        //
    "    Every CPU kernel reports 0, so the CPU accepts and ignores it.\n"                                //
    "  rows_begin (int, optional): First row to compute, defaulting to 0.\n"                              //
    "  rows_end (int, optional): One-past-last row to compute, defaulting to count.\n"                    //
    "    Only the upper triangle overlapping with the specified row range is filled.\n"                   //
    "  threads (int, optional): Worker threads, defaulting to 1.\n\n"                                     //
    "Returns:\n"                                                                                          //
    "  Tensor: Symmetric Hamming-distance matrix with shape [count,count].\n"                             //
    "  Returns out when provided.\n\n"                                                                    //
    "Example:\n"                                                                                          //
    "  >>> gram = nk.hammings_symmetric(vectors)  # shape: [N,N]\n\n"                                     //
    "Signature:\n"                                                                                        //
    "  >>> def hammings_symmetric(vectors, /, *, dtype=None, out=None, workspace=None,\n"                 //
    "  ...                        rows_begin=None, rows_end=None, threads=1) -> Tensor: ...";

PyObject *api_hammings_symmetric( //
    PyObject *self, PyObject *const *args, Py_ssize_t const positional_args_count, PyObject *args_names_tuple) {
    nk_unused_(self);
    return api_symmetric_common(args, positional_args_count, args_names_tuple, &spec_hammings);
}

char const doc_jaccards_symmetric[] =                                                                     //
    "jaccards_symmetric(vectors, /, *, dtype=None, out=None, workspace=None, rows_begin=None,\n"          //
    "rows_end=None, threads=1) -> Tensor\n\n"                                                             //
    "Compute the symmetric all-pairs Jaccard-distance matrix. Only the upper triangle of the output is\n" //
    "guaranteed to be initialized.\n\n"                                                                   //
    "Args:\n"                                                                                             //
    "  vectors (array_like): Input matrix with shape [count,depth].\n"                                    //
    "    For dtype='uint1', packed bits are represented as uint8 bytes.\n"                                //
    "  dtype (str, optional): Optional dtype override for kernel dispatch.\n"                             //
    "  out (Tensor, optional): C-contiguous output tensor with shape\n"                                   //
    "    [count,count] and matching output dtype.\n"                                                      //
    "  workspace (buffer, optional): Scratch the GPU of vectors reaches, sized by\n"                      //
    "    jaccards_symmetric_workspace(vectors), and required where its smallest_bytes is not 0.\n"        //
    "    Every CPU kernel reports 0, so the CPU accepts and ignores it.\n"                                //
    "  rows_begin (int, optional): First row to compute, defaulting to 0.\n"                              //
    "  rows_end (int, optional): One-past-last row to compute, defaulting to count.\n"                    //
    "    Only the upper triangle overlapping with the specified row range is filled.\n"                   //
    "  threads (int, optional): Worker threads, defaulting to 1.\n\n"                                     //
    "Returns:\n"                                                                                          //
    "  Tensor: Symmetric Jaccard-distance matrix with shape [count,count].\n"                             //
    "  Returns out when provided.\n\n"                                                                    //
    "Example:\n"                                                                                          //
    "  >>> gram = nk.jaccards_symmetric(vectors)  # shape: [N,N]\n\n"                                     //
    "Signature:\n"                                                                                        //
    "  >>> def jaccards_symmetric(vectors, /, *, dtype=None, out=None, workspace=None,\n"                 //
    "  ...                        rows_begin=None, rows_end=None, threads=1) -> Tensor: ...";

PyObject *api_jaccards_symmetric( //
    PyObject *self, PyObject *const *args, Py_ssize_t const positional_args_count, PyObject *args_names_tuple) {
    nk_unused_(self);
    return api_symmetric_common(args, positional_args_count, args_names_tuple, &spec_jaccards);
}

char const doc_angulars_symmetric[] =                                                                     //
    "angulars_symmetric(vectors, /, *, dtype=None, out=None, workspace=None, rows_begin=None,\n"          //
    "rows_end=None, threads=1) -> Tensor\n\n"                                                             //
    "Compute the symmetric all-pairs angular-distance matrix. Only the upper triangle of the output is\n" //
    "guaranteed to be initialized.\n\n"                                                                   //
    "Args:\n"                                                                                             //
    "  vectors (array_like): Input matrix with shape [count,depth], or a CUDA or ROCm Tensor\n"           //
    "    from from_dlpack() to run on that GPU with its capabilities.\n"                                  //
    "  dtype (str, optional): Optional dtype override for kernel dispatch.\n"                             //
    "  out (Tensor, optional): C-contiguous output tensor with shape\n"                                   //
    "    [count,count] and matching output dtype. Required, on the same GPU, for GPU vectors.\n"          //
    "  workspace (buffer, optional): Scratch the GPU of vectors reaches, sized by\n"                      //
    "    angulars_symmetric_workspace(vectors), and required where its smallest_bytes is not 0.\n"        //
    "    Every CPU kernel reports 0, so the CPU accepts and ignores it.\n"                                //
    "  rows_begin (int, optional): First row to compute, defaulting to 0.\n"                              //
    "  rows_end (int, optional): One-past-last row to compute, defaulting to count.\n"                    //
    "    Only the upper triangle overlapping with the specified row range is filled.\n"                   //
    "  threads (int, optional): Worker threads, defaulting to 1; ignored on a GPU.\n"                     //
    "  capabilities (Capability, optional): A GPU mask, like nk.capabilities_enabled_metal(0),\n"         //
    "    runs on that GPU from memory it reaches, such as a Tensor.copy(capabilities=...),\n"             //
    "    and needs out= there too.\n"                                                                     //
    "  stream (int, optional): The GPU stream handle to queue on, defaulting to 0. A GPU call\n"          //
    "    returns before the kernel finishes.\n\n"                                                         //
    "Returns:\n"                                                                                          //
    "  Tensor: Symmetric angular-distance matrix with shape [count,count].\n"                             //
    "  Returns out when provided.\n\n"                                                                    //
    "Example:\n"                                                                                          //
    "  >>> gram = nk.angulars_symmetric(vectors)  # shape: [N,N]\n\n"                                     //
    "Signature:\n"                                                                                        //
    "  >>> def angulars_symmetric(vectors, /, *, dtype=None, out=None, workspace=None,\n"                 //
    "  ...                        rows_begin=None, rows_end=None, threads=1) -> Tensor: ...";

PyObject *api_angulars_symmetric( //
    PyObject *self, PyObject *const *args, Py_ssize_t const positional_args_count, PyObject *args_names_tuple) {
    nk_unused_(self);
    return api_symmetric_common(args, positional_args_count, args_names_tuple, &spec_angulars);
}

char const doc_euclideans_symmetric[] =                                                                  //
    "euclideans_symmetric(vectors, /, *, dtype=None, out=None, workspace=None, rows_begin=None,\n"       //
    "rows_end=None, threads=1) -> Tensor\n\n"                                                            //
    "Compute the symmetric all-pairs Euclidean-distance matrix. Only the upper triangle of the output\n" //
    "is guaranteed to be initialized.\n\n"                                                               //
    "Args:\n"                                                                                            //
    "  vectors (array_like): Input matrix with shape [count,depth], or a CUDA or ROCm Tensor\n"          //
    "    from from_dlpack() to run on that GPU with its capabilities.\n"                                 //
    "  dtype (str, optional): Optional dtype override for kernel dispatch.\n"                            //
    "  out (Tensor, optional): C-contiguous output tensor with shape\n"                                  //
    "    [count,count] and matching output dtype. Required, on the same GPU, for GPU vectors.\n"         //
    "  workspace (buffer, optional): Scratch the GPU of vectors reaches, sized by\n"                     //
    "    euclideans_symmetric_workspace(vectors), and required where its smallest_bytes is not 0.\n"     //
    "    Every CPU kernel reports 0, so the CPU accepts and ignores it.\n"                               //
    "  rows_begin (int, optional): First row to compute, defaulting to 0.\n"                             //
    "  rows_end (int, optional): One-past-last row to compute, defaulting to count.\n"                   //
    "    Only the upper triangle overlapping with the specified row range is filled.\n"                  //
    "  threads (int, optional): Worker threads, defaulting to 1; ignored on a GPU.\n"                    //
    "  capabilities (Capability, optional): A GPU mask, like nk.capabilities_enabled_metal(0),\n"        //
    "    runs on that GPU from memory it reaches, such as a Tensor.copy(capabilities=...),\n"            //
    "    and needs out= there too.\n"                                                                    //
    "  stream (int, optional): The GPU stream handle to queue on, defaulting to 0. A GPU call\n"         //
    "    returns before the kernel finishes.\n\n"                                                        //
    "Returns:\n"                                                                                         //
    "  Tensor: Symmetric Euclidean-distance matrix with shape [count,count].\n"                          //
    "  Returns out when provided.\n\n"                                                                   //
    "Example:\n"                                                                                         //
    "  >>> gram = nk.euclideans_symmetric(vectors)  # shape: [N,N]\n\n"                                  //
    "Signature:\n"                                                                                       //
    "  >>> def euclideans_symmetric(vectors, /, *, dtype=None, out=None, workspace=None,\n"              //
    "  ...                          rows_begin=None, rows_end=None, threads=1) -> Tensor: ...";

PyObject *api_euclideans_symmetric( //
    PyObject *self, PyObject *const *args, Py_ssize_t const positional_args_count, PyObject *args_names_tuple) {
    nk_unused_(self);
    return api_symmetric_common(args, positional_args_count, args_names_tuple, &spec_euclideans);
}

char const doc_dots_symmetric_workspace[] =                                                    //
    "dots_symmetric_workspace(vectors, /, *, dtype=None, rows_begin=None, rows_end=None,\n"    //
    "capabilities=None, stream=None) -> Workspace\n\n"                                         //
    "The workspace= that dots_symmetric(vectors) takes for the same rows, as a Workspace of\n" //
    "fastest_bytes, smallest_bytes and bytes_per_slot, reading only the shape and dtype of\n"  //
    "vectors. Its device or capabilities= picks the mask, as in dots_symmetric(). Every CPU\n" //
    "kernel reports Workspace(0, 0, 0).\n\n"                                                   //
    "Signature:\n"                                                                             //
    "  >>> def dots_symmetric_workspace(vectors, /, *, dtype=None, rows_begin=None,\n"         //
    "  ...                              rows_end=None, capabilities=None,\n"                   //
    "  ...                              stream=None) -> Workspace: ...";

PyObject *api_dots_symmetric_workspace(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    nk_unused_(self);
    return symmetric_workspace_common(args, nargs, kwnames, &spec_dots);
}

char const doc_angulars_symmetric_workspace[] =                                                    //
    "angulars_symmetric_workspace(vectors, /, *, dtype=None, rows_begin=None, rows_end=None,\n"    //
    "capabilities=None, stream=None) -> Workspace\n\n"                                             //
    "The workspace= that angulars_symmetric(vectors) takes, as in dots_symmetric_workspace().\n\n" //
    "Signature:\n"                                                                                 //
    "  >>> def angulars_symmetric_workspace(vectors, /, *, dtype=None, rows_begin=None,\n"         //
    "  ...                                  rows_end=None, capabilities=None,\n"                   //
    "  ...                                  stream=None) -> Workspace: ...";

PyObject *api_angulars_symmetric_workspace(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    nk_unused_(self);
    return symmetric_workspace_common(args, nargs, kwnames, &spec_angulars);
}

char const doc_euclideans_symmetric_workspace[] =                                                    //
    "euclideans_symmetric_workspace(vectors, /, *, dtype=None, rows_begin=None, rows_end=None,\n"    //
    "capabilities=None, stream=None) -> Workspace\n\n"                                               //
    "The workspace= that euclideans_symmetric(vectors) takes, as in dots_symmetric_workspace().\n\n" //
    "Signature:\n"                                                                                   //
    "  >>> def euclideans_symmetric_workspace(vectors, /, *, dtype=None, rows_begin=None,\n"         //
    "  ...                                    rows_end=None, capabilities=None,\n"                   //
    "  ...                                    stream=None) -> Workspace: ...";

PyObject *api_euclideans_symmetric_workspace(PyObject *self, PyObject *const *args, Py_ssize_t nargs,
                                             PyObject *kwnames) {
    nk_unused_(self);
    return symmetric_workspace_common(args, nargs, kwnames, &spec_euclideans);
}

char const doc_hammings_symmetric_workspace[] =                                                    //
    "hammings_symmetric_workspace(vectors, /, *, dtype=None, rows_begin=None, rows_end=None,\n"    //
    "capabilities=None, stream=None) -> Workspace\n\n"                                             //
    "The workspace= that hammings_symmetric(vectors) takes, as in dots_symmetric_workspace().\n\n" //
    "Signature:\n"                                                                                 //
    "  >>> def hammings_symmetric_workspace(vectors, /, *, dtype=None, rows_begin=None,\n"         //
    "  ...                                  rows_end=None, capabilities=None,\n"                   //
    "  ...                                  stream=None) -> Workspace: ...";

PyObject *api_hammings_symmetric_workspace(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    nk_unused_(self);
    return symmetric_workspace_common(args, nargs, kwnames, &spec_hammings);
}

char const doc_jaccards_symmetric_workspace[] =                                                    //
    "jaccards_symmetric_workspace(vectors, /, *, dtype=None, rows_begin=None, rows_end=None,\n"    //
    "capabilities=None, stream=None) -> Workspace\n\n"                                             //
    "The workspace= that jaccards_symmetric(vectors) takes, as in dots_symmetric_workspace().\n\n" //
    "Signature:\n"                                                                                 //
    "  >>> def jaccards_symmetric_workspace(vectors, /, *, dtype=None, rows_begin=None,\n"         //
    "  ...                                  rows_end=None, capabilities=None,\n"                   //
    "  ...                                  stream=None) -> Workspace: ...";

PyObject *api_jaccards_symmetric_workspace(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    nk_unused_(self);
    return symmetric_workspace_common(args, nargs, kwnames, &spec_jaccards);
}
