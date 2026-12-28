/**
 *  @file python/matrix.c
 *  @author Ash Vardanian
 *  @date December 24, 2025
 *  @brief Packed-matrix cross operations for NumKong Python bindings.
 *
 *  This module owns:
 *  - @c DotsPackedMatrix: the opaque pre-packed right-hand-side matrix.
 *  - @c dots_pack and @c hammings_pack: pack a matrix into it.
 *  - @c dots_packed and its hammings, jaccards, angulars and euclideans siblings: cross metrics.
 *  - @c dots_symmetric and its siblings for the same families: all-pairs metrics within one matrix.
 *  - @c Tensor times @c DotsPackedMatrix through the matmul operator.
 *
 *  Shape naming convention used in docs and errors:
 *  - @c a: @b [rows,depth]
 *  - packed @c b: @b [columns,depth]
 *  - result: @b [rows,columns]
 */
#include "matrix.h"   // `nk_parallel_worthwhile`
#include "parallel.h" // `nk_parallel_dots_pack`, `nk_parallel_dots_packed`, `nk_parallel_dots_symmetric`
#include "tensor.h"   // `PackedBuffer`
#include "numkong/dots.h" // `nk_dots_packed_f32_best`

static PyObject *DotsPackedMatrix_repr(PyObject *self) {
    PackedBuffer *mm = (PackedBuffer *)self;
    return PyUnicode_FromFormat("<DotsPackedMatrix dtype='%s' nbytes=%zu>", nk_dtype_python_name(mm->dtype),
                                (size_t)mm->bytes);
}

static int dots_packed_shape(PackedBuffer const *mm, nk_capability_t capabilities, nk_stream_t stream,
                             nk_size_t *columns, nk_size_t *depth) {
    nk_dots_packed_shape_punned_t shape_fn = NULL;
    nk_capability_t cap = 0;
    nk_find_kernel_punned(nk_kernel_dots_packed_shape_k, mm->dtype, capabilities, (nk_kernel_punned_t *)&shape_fn,
                          &cap);
    if (!shape_fn || !cap) {
        PyErr_Format(MissingKernelError, "No dots_packed_shape kernel for dtype '%s'", nk_dtype_python_name(mm->dtype));
        return 0;
    }
    return check_status(shape_fn(PackedBuffer_data(mm), columns, depth, stream));
}

static PyObject *DotsPackedMatrix_get_shape(PyObject *self, void *closure) {
    nk_unused_(closure);
    PackedBuffer *packed = (PackedBuffer *)self;
    nk_capability_t capabilities;
    nk_size_t shape[2];
    if (!PackedBuffer_capabilities(packed, &capabilities) ||
        !dots_packed_shape(packed, capabilities, NULL, &shape[0], &shape[1]))
        return NULL;
    return named_sizes(DotsPackedShapeType, shape);
}

static int dots_pack_size(nk_dtype_t dtype, nk_size_t columns, nk_size_t depth, nk_capability_t capabilities,
                          nk_workspace_t *workspace) {
    nk_dots_pack_size_punned_t size_fn = NULL;
    nk_capability_t cap = nk_cap_serial_k;
    nk_find_kernel_punned(nk_kernel_dots_pack_size_k, dtype, capabilities, (nk_kernel_punned_t *)&size_fn, &cap);
    if (!size_fn || !cap) {
        PyErr_Format(MissingKernelError, "No pack_size kernel for dtype '%s'", nk_dtype_to_pybuffer_typestr(dtype));
        return 0;
    }
    return check_status(size_fn(columns, depth, workspace));
}

static PyObject *DotsPackedMatrix_pack_size(PyObject *cls, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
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
        else if (PyUnicode_CompareWithASCIIString(name, "capabilities") == 0) {
            if (!parse_capabilities_keyword(value, &capabilities)) return NULL;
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

    nk_workspace_t workspace;
    if (!dots_pack_size(dtype, columns, depth, capabilities, &workspace)) return NULL;
    return PyLong_FromSize_t(workspace.device.fastest_bytes);
}

static PyGetSetDef DotsPackedMatrix_getset[] = {
    {"dtype", PackedBuffer_get_dtype, NULL, "Data type of the packed elements", NULL},
    {"nbytes", PackedBuffer_get_nbytes, NULL, "Size of the packed buffer in bytes", NULL},
    {"shape", DotsPackedMatrix_get_shape, NULL, "DotsPackedShape (columns, depth) read on the pack's own device.",
     NULL},
    {NULL, NULL, NULL, NULL, NULL},
};

static PyMethodDef DotsPackedMatrix_methods[] = {
    {"pack_size", (PyCFunction)DotsPackedMatrix_pack_size, METH_CLASS | METH_FASTCALL | METH_KEYWORDS,
     "Return packed buffer size in bytes for a matrix shape and dtype, under the CPU's enabled capabilities\n" //
     "or the `capabilities=` mask, like `capabilities_enabled_cuda(0)` to size a GPU `dots_pack(b, out=...)`."},
    {NULL, NULL, 0, NULL},
};

PyTypeObject *DotsPackedMatrixType;

static PyType_Slot DotsPackedMatrix_slots[] = {
    {Py_tp_doc, (void *)"Opaque pre-packed matrix for repeated cross operations"},
    {Py_tp_dealloc, (void *)PackedBuffer_dealloc},
    {Py_tp_getset, DotsPackedMatrix_getset},
    {Py_tp_methods, DotsPackedMatrix_methods},
    {Py_tp_repr, (void *)DotsPackedMatrix_repr},
    {0, NULL},
};

PyType_Spec DotsPackedMatrix_spec = {
    .name = "numkong.DotsPackedMatrix",
    .basicsize = sizeof(PackedBuffer),
    .itemsize = sizeof(nk_byte_t),
    .flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_IMMUTABLETYPE | Py_TPFLAGS_DISALLOW_INSTANTIATION,
    .slots = DotsPackedMatrix_slots,
};

/** Matrix multiplication operator for Tensor @ DotsPackedMatrix. */
PyObject *Tensor_matmul(PyObject *self, PyObject *other) {
    if (!PyObject_TypeCheck(self, TensorType)) { Py_RETURN_NOTIMPLEMENTED; }
    Tensor *a = (Tensor *)self;

    if (!PyObject_TypeCheck(other, DotsPackedMatrixType)) {
        PyErr_SetString(PyExc_TypeError,
                        "matmul requires DotsPackedMatrix as right operand (use nk.dots_pack() first)");
        return NULL;
    }

    PackedBuffer *packed = (PackedBuffer *)other;
    if (a->device.device_type != kDLCPU || PackedBuffer_device(packed).device_type != kDLCPU) {
        PyErr_SetString(PyExc_ValueError, "`@` cannot allocate a GPU result; call dots_packed(a, b, out=...)");
        return NULL;
    }
    nk_capability_t pack_capabilities;
    if (!PackedBuffer_capabilities(packed, &pack_capabilities) ||
        !check_pack_capability(nk_kernel_dots_pack_k, packed->dtype, pack_capabilities, nk_cap_cpus_k))
        return NULL;

    if (a->rank != 2) {
        PyErr_SetString(PyExc_ValueError, "matmul requires 2D array as left operand");
        return NULL;
    }

    nk_size_t rows = (nk_size_t)a->shape[0];
    nk_size_t depth_a = (nk_size_t)a->shape[1];

    if (a->strides[0] < 0 || a->strides[1] < 0) {
        PyErr_SetString(PyExc_ValueError, "matmul does not support negative strides");
        return NULL;
    }

    nk_size_t n, packed_depth;
    if (!dots_packed_shape(packed, nk_cap_cpus_k, NULL, &n, &packed_depth)) return NULL;
    nk_size_t k = depth_a;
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
    nk_find_kernel_punned(nk_kernel_dots_packed_k, packed->dtype, nk_cap_cpus_k, (nk_kernel_punned_t *)&matmul_fn,
                          &cap);
    if (!matmul_fn || !cap) {
        PyErr_SetString(MissingKernelError, "No matmul kernel for this dtype");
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
                                        .b_packed = PackedBuffer_data(packed),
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
    Tensor **result, nk_byte_t **out_data, nk_size_t *row_stride, int *owns_result) {

    if (out_obj && out_obj != Py_None) {
        if (!PyObject_TypeCheck(out_obj, TensorType)) {
            PyErr_SetString(PyExc_TypeError, "out must be a Tensor");
            return 0;
        }
        *result = (Tensor *)out_obj;

        if ((*result)->rank != 2) {
            PyErr_SetString(PyExc_ValueError, "out must be a 2D matrix");
            return 0;
        }
        if ((*result)->shape[0] != (Py_ssize_t)rows || (*result)->shape[1] != (Py_ssize_t)columns) {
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
    if (!PyObject_TypeCheck(b_obj, DotsPackedMatrixType)) {
        PyErr_Format(PyExc_TypeError, "b must be a DotsPackedMatrix (use %s() first)", spec->pack_name);
        return NULL;
    }
    PackedBuffer *packed = (PackedBuffer *)b_obj;
    nk_capability_t capabilities = nk_cap_cpus_k;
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
    PyObject *const operands[] = {PackedBuffer_memory(packed), a_obj};
    DLDevice device;
    if (!operands_device(operands, 2, out_obj, &device)) {
        PyErr_Format(PyExc_ValueError, "%s_packed needs a, b and out on one device", spec->name);
        return NULL;
    }
    if (device.device_type != kDLCPU && !device_capabilities(device, &capabilities)) return NULL;
    nk_capability_t const gpu = capabilities & nk_cap_gpus_k;
    int const on_gpu = gpu != 0;
    if (on_gpu && !out_obj) {
        PyErr_Format(PyExc_ValueError, "%s_packed on a GPU needs out=, a Tensor its device reaches", spec->name);
        return NULL;
    }
    capabilities = on_gpu ? gpu : capabilities & nk_cap_cpus_k;
    nk_capability_t pack_capabilities;
    if (!PackedBuffer_capabilities(packed, &pack_capabilities) ||
        !check_pack_capability(nk_kernel_dots_pack_k, packed->dtype, pack_capabilities, capabilities))
        return NULL;

    Py_buffer a_buffer;
    nk_buffer_backing_t a_backing;
    if (!nk_get_device_buffer(a_obj, &a_buffer, PyBUF_STRIDES | PyBUF_FORMAT, &a_backing, on_gpu)) {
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
        PyErr_Format(MissingKernelError, "No %s_packed kernel for this dtype", spec->name);
        return NULL;
    }

    nk_size_t columns, packed_depth;
    if (!on_gpu && packed->storage && !tensor_on_host(packed->storage)) {
        PyBuffer_Release(&a_buffer);
        return NULL;
    }
    if (out_obj) {
        if (!PyObject_TypeCheck(out_obj, TensorType)) {
            PyBuffer_Release(&a_buffer);
            PyErr_SetString(PyExc_TypeError, "out must be a Tensor");
            return NULL;
        }
        if (((Tensor *)out_obj)->rank != 2) {
            PyBuffer_Release(&a_buffer);
            PyErr_SetString(PyExc_ValueError, "out must be a 2D Tensor");
            return NULL;
        }
        columns = (nk_size_t)((Tensor *)out_obj)->shape[1];
    }
    else if (!dots_packed_shape(packed, capabilities, stream, &columns, &packed_depth)) {
        PyBuffer_Release(&a_buffer);
        return NULL;
    }

    Tensor *result = NULL;
    int owns_result = 0;
    nk_byte_t *out_data = NULL;
    nk_size_t output_row_stride = 0;
    if (!resolve_output_tensor(out_obj, rows, columns, out_dtype, &result, &out_data, &output_row_stride,
                               &owns_result)) {
        PyBuffer_Release(&a_buffer);
        return NULL;
    }

    PyObject *return_obj = NULL;
    nk_py_workspace_t scratch = {.data = NULL};

    // Apply row-range slicing
    if (rows_begin < 0) rows_begin = 0;
    if (rows_end < 0) rows_end = (Py_ssize_t)rows;
    if (rows_begin > (Py_ssize_t)rows || rows_end > (Py_ssize_t)rows || rows_begin > rows_end) {
        PyErr_Format(PyExc_ValueError, "Invalid row range [%zd, %zd) for matrix with %zu rows", rows_begin, rows_end,
                     (size_t)rows);
        goto cleanup;
    }
    {
        nk_byte_t *a_ptr = a_buffer.buf + rows_begin * (Py_ssize_t)input_row_stride;
        nk_byte_t *out_ptr = out_data + rows_begin * (Py_ssize_t)output_row_stride;
        nk_size_t slice_height = (nk_size_t)(rows_end - rows_begin);
        nk_dots_packed_workspace_punned_t query = NULL;
        nk_capability_t query_capability = nk_cap_serial_k;
        if (on_gpu)
            nk_find_kernel_punned(spec->packed_workspace_kind, packed->dtype, capabilities,
                                  (nk_kernel_punned_t *)&query, &query_capability);
        nk_workspace_t workspace = {0};
        if ((query && !check_status(query(slice_height, columns, depth, &workspace, stream))) ||
            !nk_py_workspace_open(&scratch, workspace_object, nk_py_workspace_span(workspace.device.smallest_bytes, 1),
                                  capabilities))
            goto cleanup;
        PyThreadState *save = PyEval_SaveThread();
        nk_status_t status = nk_py_workspace_begin(&scratch, workspace, 1, capabilities, stream);
        nk_dots_packed_task_t const task = {.kernel = kernel,
                                            .a = a_ptr,
                                            .b_packed = PackedBuffer_data(packed),
                                            .c = out_ptr,
                                            .rows = slice_height,
                                            .columns = columns,
                                            .depth = depth,
                                            .a_stride = input_row_stride,
                                            .c_stride = output_row_stride,
                                            .stream = stream};
        // A GPU parallelizes the whole slice itself, in one launch rather than the thread pool
        if (status == nk_success_k)
            status = on_gpu ? kernel(task.a, task.b_packed, task.c, task.rows, task.columns, task.depth, task.a_stride,
                                     task.c_stride, scratch.data, scratch.slot_bytes, stream)
                            : nk_parallel_dots_packed(&task, threads);
        nk_py_workspace_end(&scratch, stream);
        PyEval_RestoreThread(save);
        if (!check_status(status)) goto cleanup;
    }
    return_obj = (PyObject *)result;
    if (!owns_result) Py_INCREF((PyObject *)result);

cleanup:
    nk_py_workspace_close(&scratch);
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
        else if (!parse_dispatch_keyword(key, value, &capabilities, &stream)) return NULL;
    }

    if (out_obj == Py_None) out_obj = NULL;
    if (workspace_object == Py_None) workspace_object = NULL;
    int const on_gpu = dispatch_device(&vectors_obj, 1, out_obj, spec->name, &capabilities);
    if (on_gpu < 0) return NULL;

    Py_buffer vec_buf;
    nk_buffer_backing_t vec_backing;
    if (!nk_get_device_buffer(vectors_obj, &vec_buf, PyBUF_STRIDES | PyBUF_FORMAT, &vec_backing, on_gpu)) {
        PyErr_SetString(PyExc_TypeError, "vectors must support buffer protocol or __array_interface__");
        return NULL;
    }

    PyObject *return_obj = NULL;
    nk_py_workspace_t scratch = {.data = NULL};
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

    if (dtype_obj && dtype_obj != Py_None) {
        dtype = py_object_to_nk_dtype(dtype_obj);
        if (dtype == nk_dtype_unknown_k || !check_plain_dtype(dtype)) goto cleanup;
    }

    nk_dots_symmetric_punned_t kernel = NULL;
    nk_capability_t cap = nk_cap_serial_k;
    nk_find_kernel_punned(spec->symmetric_kind, dtype, capabilities, (nk_kernel_punned_t *)&kernel, &cap);
    if (!kernel || !cap) {
        PyErr_Format(MissingKernelError, "No %s_symmetric kernel for dtype '%s'", spec->name,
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
    nk_byte_t *out_data = NULL;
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
        nk_dots_symmetric_workspace_punned_t query = NULL;
        nk_capability_t query_capability = nk_cap_serial_k;
        if (on_gpu)
            nk_find_kernel_punned(spec->symmetric_workspace_kind, dtype, capabilities, (nk_kernel_punned_t *)&query,
                                  &query_capability);
        nk_workspace_t workspace = {0};
        if ((query && !check_status(query(vector_count, depth, window_begin, window_end, &workspace, stream))) ||
            !nk_py_workspace_open(&scratch, workspace_object, nk_py_workspace_span(workspace.device.smallest_bytes, 1),
                                  capabilities)) {
            if (owns_result) Py_DECREF(result);
            goto cleanup;
        }
        PyThreadState *save = PyEval_SaveThread();
        nk_status_t status = nk_py_workspace_begin(&scratch, workspace, 1, capabilities, stream);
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
        if (status == nk_success_k)
            status = on_gpu ? kernel(task.vectors, task.vector_count, task.depth, task.vectors_stride, task.result,
                                     task.result_stride, task.rows_begin, task.rows_end, scratch.data,
                                     scratch.slot_bytes, stream)
                            : nk_parallel_dots_symmetric(&task, threads);
        nk_py_workspace_end(&scratch, stream);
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
    nk_py_workspace_close(&scratch);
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
    if (!PyObject_TypeCheck(args[1], DotsPackedMatrixType)) {
        PyErr_Format(PyExc_TypeError, "b must be a DotsPackedMatrix (use %s() first)", spec->pack_name);
        return NULL;
    }
    PackedBuffer *packed = (PackedBuffer *)args[1];
    PyObject *columns_object = NULL;
    nk_capability_t capabilities = nk_cap_cpus_k;
    nk_stream_t stream = NULL;
    Py_ssize_t rows_begin = -1, rows_end = -1;

    Py_ssize_t const nkw = kwnames ? PyTuple_Size(kwnames) : 0;
    for (Py_ssize_t i = 0; i < nkw; i++) {
        PyObject *name = PyTuple_GetItem(kwnames, i);
        if (PyUnicode_CompareWithASCIIString(name, "columns") == 0) columns_object = args[nargs + i];
        else if (PyUnicode_CompareWithASCIIString(name, "rows_begin") == 0) {
            if (args[nargs + i] != Py_None) rows_begin = PyLong_AsSsize_t(args[nargs + i]);
            if (rows_begin == -1 && PyErr_Occurred()) return NULL;
        }
        else if (PyUnicode_CompareWithASCIIString(name, "rows_end") == 0) {
            if (args[nargs + i] != Py_None) rows_end = PyLong_AsSsize_t(args[nargs + i]);
            if (rows_end == -1 && PyErr_Occurred()) return NULL;
        }
        else if (!parse_dispatch_keyword(name, args[nargs + i], &capabilities, &stream)) return NULL;
    }
    PyObject *const operands[] = {PackedBuffer_memory(packed), args[0]};
    DLDevice device;
    if (!operands_device(operands, 2, NULL, &device)) {
        PyErr_Format(PyExc_ValueError, "%s_packed_workspace needs a and b on one device", spec->name);
        return NULL;
    }
    if (device.device_type != kDLCPU && !device_capabilities(device, &capabilities)) return NULL;
    nk_capability_t const gpu = capabilities & nk_cap_gpus_k;
    capabilities = gpu ? gpu : capabilities & nk_cap_cpus_k;

    Py_buffer a_buffer;
    nk_buffer_backing_t a_backing;
    if (!nk_get_device_buffer(args[0], &a_buffer, PyBUF_STRIDES | PyBUF_FORMAT, &a_backing, gpu != 0)) {
        PyErr_SetString(PyExc_TypeError, "a must support buffer protocol or __array_interface__");
        return NULL;
    }
    Py_ssize_t const rows = a_buffer.ndim == 2 ? a_buffer.shape[0] : -1;
    nk_size_t const depth = rows < 0 ? 0 : (nk_size_t)a_buffer.shape[1] * nk_dimensions_per_value(packed->dtype);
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
        PyErr_Format(MissingKernelError, "No %s kernel for dtype '%s'", nk_kernel_name(spec->packed_workspace_kind),
                     nk_dtype_to_pybuffer_typestr(packed->dtype));
        return NULL;
    }
    nk_workspace_t workspace = {0};
    nk_size_t columns, packed_depth;
    if (columns_object && columns_object != Py_None) {
        columns = PyLong_AsSize_t(columns_object);
        if (PyErr_Occurred()) return NULL;
    }
    else if (gpu) {
        PyErr_Format(PyExc_ValueError, "%s_packed_workspace on a GPU needs columns=, the packed vector count",
                     spec->name);
        return NULL;
    }
    else if (!dots_packed_shape(packed, capabilities, stream, &columns, &packed_depth)) return NULL;
    if (!check_status(query((nk_size_t)(rows_end - rows_begin), columns, depth, &workspace, stream))) return NULL;
    return workspace_from_record(&workspace, 1);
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
        else if (!parse_dispatch_keyword(name, args[nargs + i], &capabilities, &stream)) return NULL;
    }

    DLDevice const device = py_object_device(args[0]);
    if (device.device_type != kDLCPU && !device_capabilities(device, &capabilities)) return NULL;
    if (capabilities & nk_cap_gpus_k) capabilities &= nk_cap_gpus_k;

    Py_buffer vectors_buffer;
    nk_buffer_backing_t vectors_backing;
    if (!nk_get_device_buffer(args[0], &vectors_buffer, PyBUF_STRIDES | PyBUF_FORMAT, &vectors_backing,
                              (capabilities & nk_cap_gpus_k) != 0)) {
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
    if (!check_plain_dtype(dtype)) return NULL;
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
        PyErr_Format(MissingKernelError, "No %s kernel for dtype '%s'", nk_kernel_name(spec->symmetric_workspace_kind),
                     nk_dtype_to_pybuffer_typestr(dtype));
        return NULL;
    }
    nk_workspace_t workspace = {0};
    if (!check_status(query(vector_count, depth, window_begin, window_end, &workspace, stream))) return NULL;
    return workspace_from_record(&workspace, 1);
}

char const doc_dots_pack[] =                                                                     //
    "dots_pack(b, /, dtype=None, *, out=None, transposed=False, threads=1, capabilities=None,\n" //
    "stream=None) -> DotsPackedMatrix\n\n"                                                       //
    "Pack a 2D matrix for repeated dot-product style cross operations.\n\n"                      //
    "Args:\n"                                                                                    //
    "  b (array_like): Source matrix with shape [columns,depth] and contiguous rows,\n"          //
    "    or a CUDA or ROCm Tensor from from_dlpack() to pack on that GPU.\n"                     //
    "  dtype (str, optional): Packing dtype. Default: inferred from input.\n"                    //
    "    Supported values: 'bf16', 'f16', 'f32', 'f64', 'i8', 'u8',\n"                           //
    "    'e4m3', 'e5m2', 'e3m2', 'e2m3', 'e2m1', 'i4', 'u4', 'u1'.\n"                            //
    "  out (Tensor, optional): Required for a GPU b: a C-contiguous Tensor on its GPU,\n"        //
    "    of DotsPackedMatrix.pack_size(..., capabilities=capabilities_enabled_cuda(0))\n"        //
    "    bytes or more, holding the packed bytes for the DotsPackedMatrix's lifetime.\n"         //
    "  threads (int, optional): Worker threads, defaulting to 1; ignored on a GPU.\n"            //
    "  capabilities (Capability, optional): A GPU mask, like\n"                                  //
    "    nk.capabilities_enabled_metal(0), packs on that GPU from memory it reaches,\n"          //
    "    such as a Tensor.copy(capabilities=...), and needs out= there too. A CPU mask\n"        //
    "    that selects another pack kernel than the default raises ValueError.\n"                 //
    "  stream (int, optional): The GPU stream handle to queue on, defaulting to 0,\n"            //
    "    the legacy stream. The call returns before the packing finishes.\n\n"                   //
    "Returns:\n"                                                                                 //
    "  DotsPackedMatrix: Opaque packed matrix accepted by dots_packed(),\n"                      //
    "    angulars_packed(), euclideans_packed(), and Tensor @ DotsPackedMatrix.\n"               //
    "    A GPU pack borrows the storage of out until the pack is released.\n\n"                  //
    "Example:\n"                                                                                 //
    "  >>> b_packed = nk.dots_pack(b, dtype=nk.bfloat16)\n"                                      //
    "  >>> distances = nk.dots_packed(a, b_packed)  # shape: [100,200]\n\n"                      //
    "With transposed=True, b is read as [depth,columns], packing b.T for the same products\n"    //
    "without a copy, like a weight W of y = x @ W.T for dots_packed_gradients().\n\n"            //
    "Signature:\n"                                                                               //
    "  >>> def dots_pack(b, /, dtype=None, *, out=None, transposed=False, threads=1,\n"          //
    "  ...               capabilities=None, stream=None) -> DotsPackedMatrix: ...";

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
        else if (!parse_dispatch_keyword(name, args[nargs + i], &capabilities, &stream)) return NULL;
    }
    if (nargs >= 2) dtype_obj = args[1];
    if (dtype_obj == Py_None) dtype_obj = NULL;

    nk_dtype_t target_dtype = dtype_obj ? py_object_to_nk_dtype(dtype_obj) : default_dtype;
    if (dtype_obj && target_dtype == nk_dtype_unknown_k) return NULL;

    DLDevice device;
    int const reached = operands_device(&b_obj, 1, out_obj, &device);
    if (reached && device.device_type != kDLCPU && !device_capabilities(device, &capabilities)) return NULL;
    // A GPU pack runs the GPU bits of the mask, from the device of b or out or from `capabilities=`
    int const on_gpu = (capabilities & nk_cap_gpus_k) != 0;
    if (on_gpu) capabilities &= nk_cap_gpus_k;
    if (out_obj && !PyObject_TypeCheck(out_obj, TensorType)) {
        PyErr_SetString(PyExc_TypeError, "out must be a Tensor");
        return NULL;
    }
    if (out_obj && (!on_gpu || !reached)) {
        PyErr_SetString(PyExc_ValueError, "out must be on the device of b, as packing on the host allocates its own");
        return NULL;
    }
    if (on_gpu && !out_obj) {
        PyErr_SetString(PyExc_ValueError, "packing on a GPU needs out=, a Tensor its device reaches of " //
                                          "DotsPackedMatrix.pack_size(columns, depth, dtype, capabilities=...) bytes");
        return NULL;
    }

    Py_buffer b_buffer;
    nk_buffer_backing_t b_backing;
    if (!nk_get_device_buffer(b_obj, &b_buffer, PyBUF_STRIDES | PyBUF_FORMAT, &b_backing, on_gpu)) {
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

    nk_workspace_t workspace;
    if (!dots_pack_size(target_dtype, columns, depth, capabilities, &workspace)) {
        PyBuffer_Release(&b_buffer);
        return NULL;
    }

    Tensor *out = (Tensor *)out_obj;
    if (out) {
        size_t out_bytes = nk_dtype_bytes_per_value(out->dtype);
        for (size_t i = 0; i < out->rank; i++)
            out_bytes *= (size_t)storage_extent(out->dtype, out->rank, out->shape, i);
        if (!strides_are_c_contiguous(out->dtype, out->rank, out->shape, out->strides) ||
            out_bytes < workspace.device.fastest_bytes) {
            PyBuffer_Release(&b_buffer);
            PyErr_Format(PyExc_ValueError, "out must be a C-contiguous Tensor of at least %zu bytes",
                         (size_t)workspace.device.fastest_bytes);
            return NULL;
        }
    }

    PackedBuffer *packed = PackedBuffer_new(DotsPackedMatrixType, target_dtype, workspace.device.fastest_bytes, out);
    if (!packed) {
        PyBuffer_Release(&b_buffer);
        return NULL;
    }

    nk_dots_pack_punned_t pack_fn = NULL;
    nk_capability_t cap = nk_cap_serial_k;
    nk_find_kernel_punned(transposed ? nk_kernel_dots_pack_transposed_k : nk_kernel_dots_pack_k, target_dtype,
                          capabilities, (nk_kernel_punned_t *)&pack_fn, &cap);
    if (!pack_fn || !cap) {
        Py_DECREF(packed);
        PyBuffer_Release(&b_buffer);
        PyErr_Format(MissingKernelError, "No pack kernel for dtype '%s'", nk_dtype_to_pybuffer_typestr(target_dtype));
        return NULL;
    }
    nk_capability_t pack_capabilities;
    if (!PackedBuffer_capabilities(packed, &pack_capabilities) ||
        !check_pack_capability(nk_kernel_dots_pack_k, target_dtype, pack_capabilities, capabilities)) {
        Py_DECREF(packed);
        PyBuffer_Release(&b_buffer);
        return NULL;
    }

    nk_dots_pack_task_t const task = {.kernel = pack_fn,
                                      .b = b_buffer.buf,
                                      .columns = columns,
                                      .depth = depth,
                                      .b_stride = row_stride,
                                      .b_packed = PackedBuffer_data(packed),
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

char const doc_dots_packed[] =                                                                    //
    "dots_packed(a, b, /, *, out=None, workspace=None, rows_begin=None, rows_end=None,\n"         //
    "threads=1, capabilities=None, stream=None) -> Tensor\n\n"                                    //
    "Compute row-wise dot products between matrix a and pre-packed matrix b.\n\n"                 //
    "Args:\n"                                                                                     //
    "  a (array_like): Query matrix with shape [rows,depth], on the device of b.\n"               //
    "  b (DotsPackedMatrix): Matrix packed with dots_pack(); shape [columns,depth].\n"            //
    "  out (Tensor, optional): C-contiguous output tensor with shape\n"                           //
    "    [rows,columns] and matching output dtype. Required, on the same GPU,\n"                  //
    "    when b was packed on a GPU.\n"                                                           //
    "  workspace (buffer, optional): Writable contiguous scratch the call's device reaches, at\n" //
    "    least `smallest_bytes` of `dots_packed_workspace(a, b)`. With it the call allocates\n"   //
    "    nothing and, on a GPU, enqueues and returns; without it the call allocates\n"            //
    "    `fastest_bytes` itself, and on a GPU waits on the device to free it.\n"                  //
    "  rows_begin (int, optional): First row of a to process, defaulting to 0.\n"                 //
    "  rows_end (int, optional): One-past-last row of a to process, defaulting to rows.\n"        //
    "  threads (int, optional): Worker threads, defaulting to 1; ignored on a GPU.\n"             //
    "  capabilities (Capability, optional): The mask of the device of b by default; one that\n"   //
    "    selects another pack kernel than it does raises ValueError.\n"                           //
    "  stream (int, optional): The GPU stream handle to queue on, defaulting to 0.\n\n"           //
    "Returns:\n"                                                                                  //
    "  Tensor: Dot-product matrix with shape [rows,columns].\n"                                   //
    "  Returns out when provided.\n\n"                                                            //
    "Note:\n"                                                                                     //
    "  Equivalent to A @ B.T where B is the original unpacked matrix.\n"                          //
    "  On a GPU it runs the device's kernel and returns before it finishes.\n\n"                  //
    "Signature:\n"                                                                                //
    "  >>> def dots_packed(a, b, /, *, out=None, workspace=None, rows_begin=None,\n"              //
    "  ...                 rows_end=None, threads=1, capabilities=None,\n"                        //
    "  ...                 stream=None) -> Tensor: ...";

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
    nk_dots_packed_gradients_workspace_punned_t b_workspace_kernel;
    nk_kernel_cast_punned_t cast_kernel;
    void const *b_transposed_packed;
    nk_byte_t const *a;
    nk_byte_t const *c_gradient;
    nk_byte_t *a_gradient;
    nk_byte_t *b_gradient;
    nk_byte_t *wide_rows;
    nk_byte_t *b_workspace;
    nk_size_t b_workspace_bytes;
    nk_dtype_t dtype;
    nk_size_t rows, columns, depth;
    nk_size_t a_stride, c_gradient_stride, a_gradient_stride, b_gradient_stride;
    nk_size_t b_tiles, b_column_tiles, b_tile_columns, b_tile_depth;
    nk_stream_t stream;
} dots_gradients_task_t;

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
        }
        return status;
    }
    nk_size_t const column_begin = (tile_index % task->b_column_tiles) * task->b_tile_columns;
    nk_size_t const depth_begin = (tile_index / task->b_column_tiles) * task->b_tile_depth;
    return task->b_kernel(
        (nk_f32_t const *)(task->c_gradient + column_begin * sizeof(nk_f32_t)), task->a + depth_begin * value_bytes,
        (nk_f32_t *)(task->b_gradient + column_begin * task->b_gradient_stride + depth_begin * sizeof(nk_f32_t)),
        task->rows, nk_min_of_two(task->b_tile_columns, task->columns - column_begin),
        nk_min_of_two(task->b_tile_depth, task->depth - depth_begin), task->c_gradient_stride, task->a_stride,
        task->b_gradient_stride,
        task->b_workspace_bytes ? task->b_workspace + worker_index * task->b_workspace_bytes : NULL,
        task->b_workspace_bytes, task->stream);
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
                               nk_buffer_backing_t *backing, PyObject **object, nk_byte_t **data, nk_size_t *stride) {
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
        *data = view->buf;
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

/** Picks the largest dB tiles that still give each of @p workers one, as each sums every row, and
 *  reports the @p slots workers that run at once, each in a slot sized for the largest tile by the
 *  @p slice_workspace it fills. */
static int dots_gradients_plan_(dots_gradients_task_t *task, nk_size_t workers, nk_workspace_t *slice_workspace,
                                nk_size_t *slots) {
    nk_workspace_fill_device_(slice_workspace, 0, 0, 0);
    nk_size_t const shapes = sizeof(dots_gradients_b_shapes_) / sizeof(dots_gradients_b_shapes_[0]);
    for (nk_size_t shape = 0; shape != shapes; ++shape) {
        task->b_tile_columns = dots_gradients_b_shapes_[shape][0];
        task->b_tile_depth = dots_gradients_b_shapes_[shape][1];
        task->b_column_tiles = nk_size_divide_round_up_(task->columns, task->b_tile_columns);
        task->b_tiles = task->b_column_tiles * nk_size_divide_round_up_(task->depth, task->b_tile_depth);
        if (task->b_tiles >= workers) break;
    }
    *slots = nk_min_of_two(workers, task->b_tiles + nk_size_divide_round_up_(task->rows, NUMKONG_PARALLEL_PACKED_TILE));
    if (!check_status(task->b_workspace_kernel(task->rows, nk_min_of_two(task->b_tile_columns, task->columns),
                                               nk_min_of_two(task->b_tile_depth, task->depth), slice_workspace, NULL)))
        return 0;
    // Edge tiles share the slot size, which only the largest tile's fastest size fits for all
    slice_workspace->device.smallest_bytes = slice_workspace->device.fastest_bytes,
    slice_workspace->device.bytes_per_slot = 0;
    return 1;
}

char const doc_dots_packed_gradients[] =                                                                //
    "dots_packed_gradients(a, b_transposed, c_gradient, /, *, a_gradient=None, b_gradient=None,\n"      //
    "workspace=None, threads=1, capabilities=None) -> tuple\n\n"                                        //
    "Gradients of c = a @ b.T for a and for b, in float32.\n\n"                                         //
    "Args:\n"                                                                                           //
    "  a (array_like): The forward's [rows,depth] bfloat16 or float16 input with contiguous rows.\n"    //
    "  b_transposed (DotsPackedMatrix): b packed by dots_pack(b, transposed=True) in the dtype of a.\n" //
    "  c_gradient (array_like): float32 [rows,columns] gradient of c with contiguous rows.\n"           //
    "  a_gradient (Tensor, optional): float32 [rows,depth] output, such as a slice of a wider one.\n"   //
    "  b_gradient (Tensor, optional): float32 [columns,depth] output, overwritten.\n"                   //
    "  workspace (buffer, optional): Writable contiguous scratch the call's device reaches, at\n"       //
    "    least `smallest_bytes` of `dots_packed_gradients_workspace(a, b_transposed,\n"                 //
    "    threads=threads)`. With it the call allocates nothing and, on a GPU, enqueues and\n"           //
    "    returns; without it the call allocates `fastest_bytes` itself, and on a GPU waits on\n"        //
    "    the device to free it.\n"                                                                      //
    "  threads (int, optional): Worker threads, defaulting to 1, 0 for every allowed core.\n"           //
    "  capabilities (Capability, optional): CPU tiers for the gradient of b and the cast, every\n"      //
    "    enabled one by default. The gradient of a runs on the tier that packed b_transposed,\n"        //
    "    and a mask that selects another raises ValueError.\n\n"                                        //
    "Notes:\n"                                                                                          //
    "  The gradient of a narrows c_gradient into the dtype of a, as mixed-precision training does,\n"   //
    "  a few rows at a time on each worker's stack, or one row per worker in one allocation when\n"     //
    "  c_gradient rows outgrow it, and is dots_packed() of that narrowed gradient. The gradient of\n"   //
    "  b sums the float32 c_gradient in row order in float32, within (rows + 2) * 2**-22 of the sum\n"  //
    "  of magnitudes of its terms, plus (rows + 1) * 2**-150 for products that round to subnormals,\n"  //
    "  and an output that leaves float32 sums again below its largest exponent. A finite true\n"        //
    "  gradient past float32's range saturates at its largest value. Inputs and outputs are\n"          //
    "  aligned to their dtype, and outputs are writable, with rows apart from the inputs and from\n"    //
    "  each other.\n\n"                                                                                 //
    "Returns:\n"                                                                                        //
    "  tuple[Tensor, Tensor]: The gradients of a and b, the given ones or new ones.\n\n"                //
    "Signature:\n"                                                                                      //
    "  >>> def dots_packed_gradients(a, b_transposed, c_gradient, /, *, a_gradient=None,\n"             //
    "  ...                           b_gradient=None, workspace=None, threads=1,\n"                     //
    "  ...                           capabilities=None) -> tuple: ...";

PyObject *api_dots_packed_gradients(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    nk_unused_(self);
    PyObject *result = NULL, *a_gradient_object = NULL, *b_gradient_object = NULL;
    PyObject *a_gradient_given = NULL, *b_gradient_given = NULL, *workspace_given = NULL;
    nk_size_t threads = 1;
    nk_stream_t stream = NULL;
    if (nargs != 3) {
        PyErr_SetString(PyExc_TypeError, "dots_packed_gradients() takes a, b_transposed and c_gradient positionally");
        return NULL;
    }
    if (!PyObject_TypeCheck(args[1], DotsPackedMatrixType)) {
        PyErr_SetString(PyExc_TypeError, "b_transposed must be a DotsPackedMatrix from dots_pack(b, transposed=True)");
        return NULL;
    }
    PackedBuffer const *packed = (PackedBuffer const *)args[1];
    nk_capability_t capabilities = nk_cap_cpus_k;
    Py_ssize_t const nkw = kwnames ? PyTuple_Size(kwnames) : 0;
    for (Py_ssize_t i = 0; i < nkw; i++) {
        PyObject *name = PyTuple_GetItem(kwnames, i);
        PyObject *value = args[nargs + i];
        if (PyUnicode_CompareWithASCIIString(name, "a_gradient") == 0) a_gradient_given = value;
        else if (PyUnicode_CompareWithASCIIString(name, "b_gradient") == 0) b_gradient_given = value;
        else if (PyUnicode_CompareWithASCIIString(name, "workspace") == 0) {
            if (value != Py_None) workspace_given = value;
        }
        else if (PyUnicode_CompareWithASCIIString(name, "threads") == 0) {
            Py_ssize_t t = PyLong_AsSsize_t(value);
            if (t == -1 && PyErr_Occurred()) return NULL;
            threads = (nk_size_t)(t >= 0 ? t : 0);
        }
        else if (!parse_dispatch_keyword(name, value, &capabilities, &stream)) return NULL;
    }

    if ((capabilities & nk_cap_gpus_k) || packed->storage || stream) {
        PyErr_SetString(PyExc_ValueError, "dots_packed_gradients() runs on CPUs, from a CPU pack and no stream");
        return NULL;
    }
    capabilities &= nk_cap_cpus_k;
    dots_gradients_task_t task = {.b_transposed_packed = PackedBuffer_data(packed), .dtype = packed->dtype};
    Py_buffer a_buffer = {0}, c_gradient_buffer = {0}, a_gradient_buffer = {0}, b_gradient_buffer = {0};
    nk_buffer_backing_t a_backing, c_gradient_backing, a_gradient_backing, b_gradient_backing;
    nk_py_workspace_t scratch = {.data = NULL};
    if (!nk_get_buffer(args[0], &a_buffer, PyBUF_STRIDES | PyBUF_FORMAT, &a_backing)) goto cleanup;
    if (!nk_get_buffer(args[2], &c_gradient_buffer, PyBUF_STRIDES | PyBUF_FORMAT, &c_gradient_backing)) goto cleanup;
    if (a_buffer.ndim != 2 || c_gradient_buffer.ndim != 2) {
        PyErr_SetString(PyExc_ValueError, "a and c_gradient must be matrices");
        goto cleanup;
    }
    task.rows = (nk_size_t)a_buffer.shape[0];
    task.depth = (nk_size_t)a_buffer.shape[1];
    task.columns = (nk_size_t)c_gradient_buffer.shape[1];
    if (!dots_gradients_matrix_(&a_buffer, task.dtype, task.rows, task.depth, "a") ||
        !dots_gradients_matrix_(&c_gradient_buffer, nk_f32_k, task.rows, task.columns, "c_gradient"))
        goto cleanup;
    task.a = a_buffer.buf;
    task.a_stride = (nk_size_t)a_buffer.strides[0];
    task.c_gradient = c_gradient_buffer.buf;
    task.c_gradient_stride = (nk_size_t)c_gradient_buffer.strides[0];

    // dA reads the pack, so it runs on the tier that packed it
    nk_kernel_punned_t pack_kernel = NULL;
    nk_capability_t pack_capability = 0, a_capability = 0, b_capability = 0, cast_capability = 0;
    nk_find_kernel_punned(nk_kernel_dots_pack_transposed_k, task.dtype, capabilities, &pack_kernel,
                          &pack_capability);
    nk_find_kernel_punned(nk_kernel_dots_packed_k, task.dtype, pack_capability, (nk_kernel_punned_t *)&task.a_kernel,
                          &a_capability);
    nk_find_kernel_punned(nk_kernel_dots_packed_gradients_k, task.dtype, capabilities,
                          (nk_kernel_punned_t *)&task.b_kernel, &b_capability);
    nk_find_kernel_punned(nk_kernel_dots_packed_gradients_workspace_k, task.dtype, b_capability,
                          (nk_kernel_punned_t *)&task.b_workspace_kernel, &b_capability);
    nk_cast_find_kernel(nk_kernel_cast_k, nk_dtype_unknown_k, capabilities, (nk_kernel_punned_t *)&task.cast_kernel,
                        &cast_capability);
    if (!task.a_kernel || !task.b_kernel || !task.b_workspace_kernel || !task.cast_kernel ||
        nk_kernel_output_dtype(nk_kernel_dots_packed_k, task.dtype) != nk_f32_k) {
        PyErr_Format(MissingKernelError, "No dots_packed_gradients kernels for dtype '%s'",
                     nk_dtype_python_name(task.dtype));
        goto cleanup;
    }
    if (!check_pack_capability(nk_kernel_dots_pack_transposed_k, task.dtype, nk_cap_cpus_k, capabilities)) goto cleanup;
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
    nk_size_t const a_tiles = nk_size_divide_round_up_(task.rows, NUMKONG_PARALLEL_PACKED_TILE);
    nk_workspace_t b_slice_workspace;
    nk_size_t b_slots;
    if (!dots_gradients_plan_(&task, workers, &b_slice_workspace, &b_slots) ||
        !nk_py_workspace_open(&scratch, workspace_given,
                              nk_py_workspace_span(b_slice_workspace.device.smallest_bytes, b_slots), capabilities))
        goto cleanup;
    nk_size_t const narrowed_stride = task.columns * nk_dtype_bytes_per_value(task.dtype);
    if (a_tiles && narrowed_stride > dots_gradients_narrowed_bytes_k) {
        // No more workers run than there are tiles
        nk_size_t wide_bytes;
        if (!nk_size_mul_checked_(nk_min_of_two(workers, task.b_tiles + a_tiles), narrowed_stride, &wide_bytes)) {
            PyErr_SetString(PyExc_OverflowError, "dots_packed_gradients() scratch rows overflow the address space");
            goto cleanup;
        }
        task.wide_rows = PyMem_Malloc(wide_bytes);
        if (!task.wide_rows) {
            PyErr_NoMemory();
            goto cleanup;
        }
    }
    {
        PyThreadState *save = PyEval_SaveThread();
        nk_status_t status = nk_py_workspace_begin(&scratch, b_slice_workspace, b_slots, capabilities, NULL);
        task.b_workspace = scratch.data, task.b_workspace_bytes = scratch.slot_bytes;
        if (status == nk_success_k)
            status = nk_parallel_for_tiles(task.b_tiles + a_tiles, workers, dots_gradients_tile_, &task);
        nk_py_workspace_end(&scratch, NULL);
        PyEval_RestoreThread(save);
        if (check_status(status)) result = PyTuple_Pack(2, a_gradient_object, b_gradient_object);
    }
cleanup:
    PyMem_Free(task.wide_rows);
    nk_py_workspace_close(&scratch);
    Py_XDECREF(a_gradient_object);
    Py_XDECREF(b_gradient_object);
    PyBuffer_Release(&a_buffer);
    PyBuffer_Release(&c_gradient_buffer);
    PyBuffer_Release(&a_gradient_buffer);
    PyBuffer_Release(&b_gradient_buffer);
    return result;
}

char const doc_dots_packed_gradients_workspace[] =                                           //
    "dots_packed_gradients_workspace(a, b_transposed, /, *, threads=1, capabilities=None)\n" //
    "-> Workspace\n\n"                                                                       //
    "The workspace dots_packed_gradients() takes for these operands and threads.\n"          //
    "Every CPU kernel reports Workspace(0, 0, 0).\n\n"                                       //
    "Signature:\n"                                                                           //
    "  >>> def dots_packed_gradients_workspace(a, b_transposed, /, *, threads=1,\n"          //
    "  ...                                     capabilities=None) -> Workspace: ...";

PyObject *api_dots_packed_gradients_workspace(PyObject *self, PyObject *const *args, Py_ssize_t nargs,
                                              PyObject *kwnames) {
    nk_unused_(self);
    if (nargs != 2 || !PyObject_TypeCheck(args[1], DotsPackedMatrixType)) {
        PyErr_SetString(PyExc_TypeError, "dots_packed_gradients_workspace() takes a and b_transposed positionally");
        return NULL;
    }
    PackedBuffer const *packed = (PackedBuffer const *)args[1];
    nk_size_t threads = 1;
    nk_capability_t capabilities = nk_cap_cpus_k;
    nk_stream_t stream = NULL;
    Py_ssize_t const nkw = kwnames ? PyTuple_Size(kwnames) : 0;
    for (Py_ssize_t i = 0; i < nkw; i++) {
        PyObject *name = PyTuple_GetItem(kwnames, i);
        PyObject *value = args[nargs + i];
        if (PyUnicode_CompareWithASCIIString(name, "threads") == 0) {
            Py_ssize_t t = PyLong_AsSsize_t(value);
            if (t == -1 && PyErr_Occurred()) return NULL;
            threads = (nk_size_t)(t >= 0 ? t : 0);
        }
        else if (!parse_dispatch_keyword(name, value, &capabilities, &stream)) return NULL;
    }
    Py_buffer a_buffer;
    nk_buffer_backing_t a_backing;
    if (!nk_get_buffer(args[0], &a_buffer, PyBUF_STRIDES | PyBUF_FORMAT, &a_backing)) return NULL;
    Py_ssize_t const rows = a_buffer.ndim == 2 ? a_buffer.shape[0] : -1;
    PyBuffer_Release(&a_buffer);
    if (rows < 0) {
        PyErr_SetString(PyExc_ValueError, "a must be a 2D matrix");
        return NULL;
    }
    if (packed->storage) {
        PyErr_SetString(PyExc_ValueError, "dots_packed_gradients_workspace() takes a CPU pack");
        return NULL;
    }
    dots_gradients_task_t task = {.dtype = packed->dtype, .rows = (nk_size_t)rows};
    // A transposed pack holds depth vectors of columns values
    if (!dots_packed_shape(packed, nk_cap_cpus_k, NULL, &task.depth, &task.columns)) return NULL;
    nk_capability_t b_capability = 0;
    nk_find_kernel_punned(nk_kernel_dots_packed_gradients_k, task.dtype, capabilities & nk_cap_cpus_k,
                          (nk_kernel_punned_t *)&task.b_kernel, &b_capability);
    nk_find_kernel_punned(nk_kernel_dots_packed_gradients_workspace_k, task.dtype, b_capability,
                          (nk_kernel_punned_t *)&task.b_workspace_kernel, &b_capability);
    if (!task.b_kernel || !task.b_workspace_kernel) {
        PyErr_Format(MissingKernelError, "No dots_packed_gradients kernels for dtype '%s'",
                     nk_dtype_python_name(task.dtype));
        return NULL;
    }
    nk_workspace_t slice_workspace;
    nk_size_t slots;
    if (!dots_gradients_plan_(&task, threads ? threads : nk_parallel_concurrency(), &slice_workspace, &slots))
        return NULL;
    return workspace_from_record(&slice_workspace, slots);
}

char const doc_hammings_pack[] =                                                                        //
    "hammings_pack(b, /, dtype=None, *, out=None, threads=1, capabilities=None, stream=None)\n"         //
    "-> DotsPackedMatrix\n\n"                                                                           //
    "Pack a matrix for repeated Hamming and Jaccard cross operations.\n\n"                              //
    "Args:\n"                                                                                           //
    "  b (array_like): Source matrix of shape [columns,depth], with eight bits per uint8 byte.\n"       //
    "  dtype (str, optional): Packing dtype, 'uint1' when None.\n"                                      //
    "  out (Tensor, optional): Required for GPU packing, on the same device as b and holding\n"         //
    "    at least DotsPackedMatrix.pack_size() bytes. CPU packing allocates its own storage.\n"         //
    "  threads (int, optional): Worker threads, defaulting to 1 and ignored on a GPU.\n"                //
    "  capabilities (Capability, optional): Select the kernels used to pack b.\n"                       //
    "  stream (int, optional): GPU stream on which to queue the pack.\n\n"                              //
    "Returns:\n"                                                                                        //
    "  DotsPackedMatrix: Opaque packed matrix accepted by hammings_packed() and jaccards_packed().\n\n" //
    "Signature:\n"                                                                                      //
    "  >>> def hammings_pack(b, /, dtype=None, *, out=None, threads=1, capabilities=None,\n"            //
    "  ...                   stream=None) -> DotsPackedMatrix: ...";

PyObject *api_hammings_pack(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    nk_unused_(self);
    return api_pack_common(args, nargs, kwnames, nk_u1_k);
}

char const doc_hammings_packed[] =                                                                //
    "hammings_packed(a, b, /, *, out=None, workspace=None, rows_begin=None, rows_end=None,\n"     //
    "threads=1) -> Tensor\n\n"                                                                    //
    "Compute row-wise Hamming distances between matrix a and pre-packed b.\n\n"                   //
    "Args:\n"                                                                                     //
    "  a (array_like): Query matrix with shape [rows,depth].\n"                                   //
    "  b (DotsPackedMatrix): Matrix packed with hammings_pack();\n"                               //
    "    shape [columns,depth].\n"                                                                //
    "  out (Tensor, optional): C-contiguous output tensor with shape\n"                           //
    "    [rows,columns] and dtype uint32.\n"                                                      //
    "  workspace (buffer, optional): Writable contiguous scratch the call's device reaches, at\n" //
    "    least `smallest_bytes` of `hammings_packed_workspace(a, b)`. With it the call\n"         //
    "    allocates nothing and, on a GPU, enqueues and returns; without it the call allocates\n"  //
    "    `fastest_bytes` itself, and on a GPU waits on the device to free it.\n"                  //
    "  rows_begin (int, optional): First row of a to process, defaulting to 0.\n"                 //
    "  rows_end (int, optional): One-past-last row of a to process, defaulting to rows.\n"        //
    "  threads (int, optional): Worker threads, defaulting to 1.\n\n"                             //
    "Returns:\n"                                                                                  //
    "  Tensor: Hamming-distance matrix with shape [rows,columns].\n"                              //
    "  Returns out when provided.\n\n"                                                            //
    "Note:\n"                                                                                     //
    "  Output dtype is uint32; Hamming distances are unsigned integer counts.\n\n"                //
    "Signature:\n"                                                                                //
    "  >>> def hammings_packed(a, b, /, *, out=None, workspace=None, rows_begin=None,\n"          //
    "  ...                     rows_end=None, threads=1) -> Tensor: ...";

PyObject *api_hammings_packed(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    nk_unused_(self);
    return api_packed_common(args, nargs, kwnames, &spec_hammings);
}

char const doc_jaccards_packed[] =                                                                //
    "jaccards_packed(a, b, /, *, out=None, workspace=None, rows_begin=None, rows_end=None,\n"     //
    "threads=1) -> Tensor\n\n"                                                                    //
    "Compute row-wise Jaccard distances between matrix a and pre-packed b.\n\n"                   //
    "Args:\n"                                                                                     //
    "  a (array_like): Query matrix with shape [rows,depth].\n"                                   //
    "  b (DotsPackedMatrix): Matrix packed with hammings_pack();\n"                               //
    "    shape [columns,depth].\n"                                                                //
    "  out (Tensor, optional): C-contiguous output tensor with\n"                                 //
    "    shape [rows,columns] and matching output dtype.\n"                                       //
    "  workspace (buffer, optional): Writable contiguous scratch the call's device reaches, at\n" //
    "    least `smallest_bytes` of `jaccards_packed_workspace(a, b)`. With it the call\n"         //
    "    allocates nothing and, on a GPU, enqueues and returns; without it the call allocates\n"  //
    "    `fastest_bytes` itself, and on a GPU waits on the device to free it.\n"                  //
    "  rows_begin (int, optional): First row of a to process, defaulting to 0.\n"                 //
    "  rows_end (int, optional): One-past-last row of a to process, defaulting to rows.\n"        //
    "  threads (int, optional): Worker threads, defaulting to 1.\n\n"                             //
    "Returns:\n"                                                                                  //
    "  Tensor: Jaccard-distance matrix with shape [rows,columns].\n"                              //
    "  Returns out when provided.\n\n"                                                            //
    "Note:\n"                                                                                     //
    "  Jaccard distances reuse the Hamming packing format.\n"                                     //
    "  Use hammings_pack() to prepare the packed matrix.\n\n"                                     //
    "Signature:\n"                                                                                //
    "  >>> def jaccards_packed(a, b, /, *, out=None, workspace=None, rows_begin=None,\n"          //
    "  ...                     rows_end=None, threads=1) -> Tensor: ...";

PyObject *api_jaccards_packed(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    nk_unused_(self);
    return api_packed_common(args, nargs, kwnames, &spec_jaccards);
}

char const doc_angulars_packed[] =                                                                //
    "angulars_packed(a, b, /, *, out=None, workspace=None, rows_begin=None, rows_end=None,\n"     //
    "threads=1, capabilities=None, stream=None) -> Tensor\n\n"                                    //
    "Compute row-wise angular distances between matrix a and pre-packed b.\n\n"                   //
    "Args:\n"                                                                                     //
    "  a (array_like): Query matrix with shape [rows,depth], on the device of b.\n"               //
    "  b (DotsPackedMatrix): Matrix packed with dots_pack();\n"                                   //
    "    shape [columns,depth].\n"                                                                //
    "  out (Tensor, optional): C-contiguous output tensor with\n"                                 //
    "    shape [rows,columns] and matching output dtype. Required, on the\n"                      //
    "    same GPU, when b was packed on a GPU.\n"                                                 //
    "  workspace (buffer, optional): Writable contiguous scratch the call's device reaches, at\n" //
    "    least `smallest_bytes` of `angulars_packed_workspace(a, b)`. With it the call\n"         //
    "    allocates nothing and, on a GPU, enqueues and returns; without it the call allocates\n"  //
    "    `fastest_bytes` itself, and on a GPU waits on the device to free it.\n"                  //
    "  rows_begin (int, optional): First row of a to process, defaulting to 0.\n"                 //
    "  rows_end (int, optional): One-past-last row of a to process, defaulting to rows.\n"        //
    "  threads (int, optional): Worker threads, defaulting to 1; ignored on a GPU.\n"             //
    "  capabilities (Capability, optional): The mask of the device of b by default; one that\n"   //
    "    selects another pack kernel than it does raises ValueError.\n"                           //
    "  stream (int, optional): The GPU stream handle to queue on, defaulting to 0.\n\n"           //
    "Returns:\n"                                                                                  //
    "  Tensor: Angular-distance matrix with shape [rows,columns].\n"                              //
    "  Returns out when provided.\n\n"                                                            //
    "Note:\n"                                                                                     //
    "  Use dots_pack() to prepare the packed matrix — angular\n"                                  //
    "  distances reuse the dot-product packing layout.\n\n"                                       //
    "Signature:\n"                                                                                //
    "  >>> def angulars_packed(a, b, /, *, out=None, workspace=None, rows_begin=None,\n"          //
    "  ...                     rows_end=None, threads=1, capabilities=None,\n"                    //
    "  ...                     stream=None) -> Tensor: ...";

PyObject *api_angulars_packed(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    nk_unused_(self);
    return api_packed_common(args, nargs, kwnames, &spec_angulars);
}

char const doc_euclideans_packed[] =                                                              //
    "euclideans_packed(a, b, /, *, out=None, workspace=None, rows_begin=None, rows_end=None,\n"   //
    "threads=1, capabilities=None, stream=None) -> Tensor\n\n"                                    //
    "Compute row-wise Euclidean distances between matrix a and pre-packed b.\n\n"                 //
    "Args:\n"                                                                                     //
    "  a (array_like): Query matrix with shape [rows,depth], on the device of b.\n"               //
    "  b (DotsPackedMatrix): Matrix packed with dots_pack();\n"                                   //
    "    shape [columns,depth].\n"                                                                //
    "  out (Tensor, optional): C-contiguous output tensor with\n"                                 //
    "    shape [rows,columns] and matching output dtype. Required, on the\n"                      //
    "    same GPU, when b was packed on a GPU.\n"                                                 //
    "  workspace (buffer, optional): Writable contiguous scratch the call's device reaches, at\n" //
    "    least `smallest_bytes` of `euclideans_packed_workspace(a, b)`. With it the call\n"       //
    "    allocates nothing and, on a GPU, enqueues and returns; without it the call allocates\n"  //
    "    `fastest_bytes` itself, and on a GPU waits on the device to free it.\n"                  //
    "  rows_begin (int, optional): First row of a to process, defaulting to 0.\n"                 //
    "  rows_end (int, optional): One-past-last row of a to process, defaulting to rows.\n"        //
    "  threads (int, optional): Worker threads, defaulting to 1; ignored on a GPU.\n"             //
    "  capabilities (Capability, optional): The mask of the device of b by default; one that\n"   //
    "    selects another pack kernel than it does raises ValueError.\n"                           //
    "  stream (int, optional): The GPU stream handle to queue on, defaulting to 0.\n\n"           //
    "Returns:\n"                                                                                  //
    "  Tensor: Euclidean-distance matrix with shape [rows,columns].\n"                            //
    "  Returns out when provided.\n\n"                                                            //
    "Note:\n"                                                                                     //
    "  Use dots_pack() to prepare the packed matrix — Euclidean\n"                                //
    "  distances reuse the dot-product packing layout.\n\n"                                       //
    "Signature:\n"                                                                                //
    "  >>> def euclideans_packed(a, b, /, *, out=None, workspace=None, rows_begin=None,\n"        //
    "  ...                       rows_end=None, threads=1, capabilities=None,\n"                  //
    "  ...                       stream=None) -> Tensor: ...";

PyObject *api_euclideans_packed(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    nk_unused_(self);
    return api_packed_common(args, nargs, kwnames, &spec_euclideans);
}

char const doc_dots_packed_workspace[] =                                                                //
    "dots_packed_workspace(a, b, /, *, columns=None, rows_begin=None, rows_end=None,\n"                 //
    "capabilities=None, stream=None) -> Workspace\n\n"                                                  //
    "The workspace= that dots_packed(a, b) takes for the same rows, as a Workspace of fastest_bytes,\n" //
    "smallest_bytes and bytes_per_slot. Pass columns= on a GPU, or to skip reading b.\n"                //
    "capabilities= is the mask dots_packed() takes, of the device of b by default.\n"                   //
    "Every CPU kernel reports Workspace(0, 0, 0).\n\n"                                                  //
    "Signature:\n"                                                                                      //
    "  >>> def dots_packed_workspace(a, b, /, *, columns=None, rows_begin=None, rows_end=None,\n"       //
    "  ...                           capabilities=None, stream=None) -> Workspace: ...";

PyObject *api_dots_packed_workspace(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    nk_unused_(self);
    return packed_workspace_common(args, nargs, kwnames, &spec_dots);
}

char const doc_angulars_packed_workspace[] =                                                          //
    "angulars_packed_workspace(a, b, /, *, columns=None, rows_begin=None, rows_end=None,\n"           //
    "capabilities=None, stream=None) -> Workspace\n\n"                                                //
    "The workspace= that angulars_packed(a, b) takes, as in dots_packed_workspace().\n\n"             //
    "Signature:\n"                                                                                    //
    "  >>> def angulars_packed_workspace(a, b, /, *, columns=None, rows_begin=None, rows_end=None,\n" //
    "  ...                               capabilities=None, stream=None) -> Workspace: ...";

PyObject *api_angulars_packed_workspace(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    nk_unused_(self);
    return packed_workspace_common(args, nargs, kwnames, &spec_angulars);
}

char const doc_euclideans_packed_workspace[] =                                                          //
    "euclideans_packed_workspace(a, b, /, *, columns=None, rows_begin=None, rows_end=None,\n"           //
    "capabilities=None, stream=None) -> Workspace\n\n"                                                  //
    "The workspace= that euclideans_packed(a, b) takes, as in dots_packed_workspace().\n\n"             //
    "Signature:\n"                                                                                      //
    "  >>> def euclideans_packed_workspace(a, b, /, *, columns=None, rows_begin=None, rows_end=None,\n" //
    "  ...                                 capabilities=None, stream=None) -> Workspace: ...";

PyObject *api_euclideans_packed_workspace(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    nk_unused_(self);
    return packed_workspace_common(args, nargs, kwnames, &spec_euclideans);
}

char const doc_hammings_packed_workspace[] =                                                          //
    "hammings_packed_workspace(a, b, /, *, columns=None, rows_begin=None, rows_end=None,\n"           //
    "capabilities=None, stream=None) -> Workspace\n\n"                                                //
    "The workspace= that hammings_packed(a, b) takes, as in dots_packed_workspace().\n\n"             //
    "Signature:\n"                                                                                    //
    "  >>> def hammings_packed_workspace(a, b, /, *, columns=None, rows_begin=None, rows_end=None,\n" //
    "  ...                               capabilities=None, stream=None) -> Workspace: ...";

PyObject *api_hammings_packed_workspace(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    nk_unused_(self);
    return packed_workspace_common(args, nargs, kwnames, &spec_hammings);
}

char const doc_jaccards_packed_workspace[] =                                                          //
    "jaccards_packed_workspace(a, b, /, *, columns=None, rows_begin=None, rows_end=None,\n"           //
    "capabilities=None, stream=None) -> Workspace\n\n"                                                //
    "The workspace= that jaccards_packed(a, b) takes, as in dots_packed_workspace().\n\n"             //
    "Signature:\n"                                                                                    //
    "  >>> def jaccards_packed_workspace(a, b, /, *, columns=None, rows_begin=None, rows_end=None,\n" //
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
    "  workspace (buffer, optional): Writable contiguous scratch the call's device reaches, at\n"       //
    "    least `smallest_bytes` of `dots_symmetric_workspace(vectors)`. With it the call\n"             //
    "    allocates nothing and, on a GPU, enqueues and returns; without it the call allocates\n"        //
    "    `fastest_bytes` itself, and on a GPU waits on the device to free it.\n"                        //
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
    "  workspace (buffer, optional): Writable contiguous scratch the call's device reaches, at\n"         //
    "    least `smallest_bytes` of `hammings_symmetric_workspace(vectors)`. With it the call\n"           //
    "    allocates nothing and, on a GPU, enqueues and returns; without it the call allocates\n"          //
    "    `fastest_bytes` itself, and on a GPU waits on the device to free it.\n"                          //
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
    "  workspace (buffer, optional): Writable contiguous scratch the call's device reaches, at\n"         //
    "    least `smallest_bytes` of `jaccards_symmetric_workspace(vectors)`. With it the call\n"           //
    "    allocates nothing and, on a GPU, enqueues and returns; without it the call allocates\n"          //
    "    `fastest_bytes` itself, and on a GPU waits on the device to free it.\n"                          //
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
    "  workspace (buffer, optional): Writable contiguous scratch the call's device reaches, at\n"         //
    "    least `smallest_bytes` of `angulars_symmetric_workspace(vectors)`. With it the call\n"           //
    "    allocates nothing and, on a GPU, enqueues and returns; without it the call allocates\n"          //
    "    `fastest_bytes` itself, and on a GPU waits on the device to free it.\n"                          //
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
    "  workspace (buffer, optional): Writable contiguous scratch the call's device reaches, at\n"        //
    "    least `smallest_bytes` of `euclideans_symmetric_workspace(vectors)`. With it the call\n"        //
    "    allocates nothing and, on a GPU, enqueues and returns; without it the call allocates\n"         //
    "    `fastest_bytes` itself, and on a GPU waits on the device to free it.\n"                         //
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
