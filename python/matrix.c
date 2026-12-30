/**
 *  @file python/matrix.c
 *  @author Ash Vardanian
 *  @date December 24, 2025
 *  @brief Packed-matrix cross operations for NumKong Python bindings.
 *
 *  This module owns:
 *  - @c DotsPackedMatrix: the opaque pre-packed right-hand-side matrix, which packs a matrix as
 *    it is made and again in @c assign.
 *  - @c dots_packed and its hammings, jaccards, angulars and euclideans siblings: cross metrics.
 *  - @c dots_symmetric and its siblings for the same families: all-pairs metrics within one matrix.
 *  - @c Tensor times @c DotsPackedMatrix through the matmul operator.
 *
 *  Shape naming convention used in docs and errors:
 *  - @c a: @b [rows,depth]
 *  - packed @c b: @b [columns,depth]
 *  - result: @b [rows,columns]
 */
#include "matrix.h"       // `nk_parallel_worthwhile`
#include "parallel.h"     // `nk_parallel_dots_pack`, `nk_parallel_dots_packed`, `nk_parallel_dots_symmetric`
#include "tensor.h"       // `PackedBuffer`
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
    if (!check_status(nk_find_kernel_punned(nk_kernel_dots_packed_shape_k, mm->dtype, capabilities,
                                            (nk_kernel_punned_t *)&shape_fn, &cap)))
        return 0;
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
    if (!check_status(nk_find_kernel_punned(nk_kernel_dots_pack_size_k, dtype, capabilities,
                                            (nk_kernel_punned_t *)&size_fn, &cap)))
        return 0;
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

static PyObject *dots_pack_common(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames,
                                  nk_kernel_kind_t pack_kind);

static PyObject *DotsPackedMatrix_pack(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    return dots_pack_common(self, args, nargs, kwnames, nk_kernel_dots_pack_k);
}

static PyObject *DotsPackedMatrix_pack_transposed(PyObject *self, PyObject *const *args, Py_ssize_t nargs,
                                                  PyObject *kwnames) {
    return dots_pack_common(self, args, nargs, kwnames, nk_kernel_dots_pack_transposed_k);
}

static PyObject *DotsPackedMatrix_tp_new(PyTypeObject *type, PyObject *args, PyObject *kwds) {
    return new_through_fastcall(DotsPackedMatrix_pack, type, args, kwds);
}

static char const doc_DotsPackedMatrix[] =                                                         //
    "Pack a 2D matrix for repeated dot-product style cross operations.\n\n"                        //
    "Args:\n"                                                                                      //
    "  b (array_like): Source matrix with shape [columns,depth] and contiguous rows,\n"            //
    "    or a CUDA or ROCm Tensor from from_dlpack() to pack on that GPU.\n"                       //
    "  dtype (str, optional): Packing dtype. Default: inferred from input.\n"                      //
    "    Supported values: 'bf16', 'f16', 'f32', 'f64', 'i8', 'u8',\n"                             //
    "    'e4m3', 'e5m2', 'e3m2', 'e2m3', 'e2m1', 'i4', 'u4', 'u1'. Bits come eight per\n"          //
    "    uint8 byte, so they take dtype='uint1' for hammings_packed() and jaccards_packed().\n"    //
    "  out (Tensor, optional): Required for a GPU b: a C-contiguous Tensor on its GPU,\n"          //
    "    of DotsPackedMatrix.pack_size(..., capabilities=capabilities_enabled_cuda(0))\n"          //
    "    bytes or more, holding the packed bytes for the DotsPackedMatrix's lifetime.\n"           //
    "  capabilities (Capability, optional): A GPU mask, like\n"                                    //
    "    nk.capabilities_enabled_metal(0), packs on that GPU from memory it reaches,\n"            //
    "    such as a Tensor.copy(capabilities=...), and needs out= there too. A CPU mask\n"          //
    "    that selects another pack kernel than the default raises MissingKernelError.\n"           //
    "  stream (Stream, optional): A GPU stream to queue on, a Stream.cpu() of threads, or None.\n" //
    "    A GPU call returns before the packing finishes.\n\n"                                      //
    "Returns:\n"                                                                                   //
    "  DotsPackedMatrix: Opaque packed matrix accepted by dots_packed(),\n"                        //
    "    angulars_packed(), euclideans_packed(), and Tensor @ DotsPackedMatrix.\n"                 //
    "    A GPU pack borrows the storage of out until the pack is released.\n\n"                    //
    "Example:\n"                                                                                   //
    "  >>> b_packed = nk.DotsPackedMatrix(b, dtype=nk.bf16)\n"                                     //
    "  >>> distances = nk.dots_packed(a, b_packed)  # shape: [100,200]\n\n"                        //
    "Signature:\n"                                                                                 //
    "  >>> def __new__(cls, b, /, dtype=None, *, out=None, capabilities=None,\n"                   //
    "  ...             stream=None) -> DotsPackedMatrix: ...";

static char const doc_DotsPackedMatrix_transposed[] =                                              //
    "Pack b.T of a matrix read as [depth,columns], for the same products without a copy, like a\n" //
    "weight W of y = x @ W.T for dots_packed_gradients(). Takes what DotsPackedMatrix() does.\n\n" //
    "Signature:\n"                                                                                 //
    "  >>> def transposed(cls, b, /, dtype=None, *, out=None, capabilities=None,\n"                //
    "  ...                stream=None) -> DotsPackedMatrix: ...";

static char const doc_DotsPackedMatrix_assign[] =                                                    //
    "Pack another matrix of the pack's dtype into the memory the pack holds, which must fit it.\n\n" //
    "Signature:\n"                                                                                   //
    "  >>> def assign(self, b, /, *, capabilities=None, stream=None) -> None: ...";

static char const doc_DotsPackedMatrix_assign_transposed[] =                                //
    "Pack b.T of another matrix, as transposed() does, into the memory the pack holds.\n\n" //
    "Signature:\n"                                                                          //
    "  >>> def assign_transposed(self, b, /, *, capabilities=None, stream=None) -> None: ...";

static PyMethodDef DotsPackedMatrix_methods[] = {
    {"pack_size", (PyCFunction)DotsPackedMatrix_pack_size, METH_CLASS | METH_FASTCALL | METH_KEYWORDS,
     "Return packed buffer size in bytes for a matrix shape and dtype, under the CPU's enabled capabilities\n" //
     "or the `capabilities=` mask, like `capabilities_enabled_cuda(0)` to size a GPU\n"                        //
     "`DotsPackedMatrix(b, out=...)`."},
    {"transposed", (PyCFunction)DotsPackedMatrix_pack_transposed, METH_CLASS | METH_FASTCALL | METH_KEYWORDS,
     doc_DotsPackedMatrix_transposed},
    {"assign", (PyCFunction)DotsPackedMatrix_pack, METH_FASTCALL | METH_KEYWORDS, doc_DotsPackedMatrix_assign},
    {"assign_transposed", (PyCFunction)DotsPackedMatrix_pack_transposed, METH_FASTCALL | METH_KEYWORDS,
     doc_DotsPackedMatrix_assign_transposed},
    {NULL, NULL, 0, NULL},
};

PyTypeObject *DotsPackedMatrixType;

static PyType_Slot DotsPackedMatrix_slots[] = {
    {Py_tp_doc, (void *)doc_DotsPackedMatrix},
    {Py_tp_new, (void *)DotsPackedMatrix_tp_new},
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
    .flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_IMMUTABLETYPE,
    .slots = DotsPackedMatrix_slots,
};

/** Matrix multiplication operator for Tensor @ DotsPackedMatrix. */
PyObject *Tensor_matmul(PyObject *self, PyObject *other) {
    if (!PyObject_TypeCheck(self, TensorType)) { Py_RETURN_NOTIMPLEMENTED; }
    Tensor *a = (Tensor *)self;

    if (!PyObject_TypeCheck(other, DotsPackedMatrixType)) {
        PyErr_SetString(PyExc_TypeError, "matmul requires DotsPackedMatrix as right operand");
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
                     "dtype mismatch: tensor is '%s' but packed matrix is '%s'. Use .cast('%s') to convert first.",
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
    if (!check_status(nk_find_kernel_punned(nk_kernel_dots_packed_k, packed->dtype, nk_cap_cpus_k,
                                            (nk_kernel_punned_t *)&matmul_fn, &cap)))
        return NULL;

    // Allocate output tensor
    Py_ssize_t out_shape[2] = {(Py_ssize_t)rows, (Py_ssize_t)n};
    Tensor *result = Tensor_new(out_dtype, 2, out_shape);
    if (!result) return NULL;

    nk_size_t c_stride = n * nk_dtype_bytes_per_value(out_dtype);
    // `@` takes no `stream`: every core once nk_parallel_worthwhile() clears the product, or one.
    // A caller picks the threads of dots_packed(a, packed, stream=) instead.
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
                                        .c_stride = c_stride,
                                        .threads = threads};
    PyThreadState *save = PyEval_SaveThread();
    nk_status_t const status = nk_parallel_dots_packed(&task);
    PyEval_RestoreThread(save);
    if (!check_status(status)) {
        Py_DECREF(result);
        return NULL;
    }
    return (PyObject *)result;
}

typedef struct matrix_metric_spec_t {
    char const *name;
    nk_kernel_kind_t packed_kind;
    nk_kernel_kind_t symmetric_kind;
    nk_kernel_kind_t packed_workspace_kind;
    nk_kernel_kind_t symmetric_workspace_kind;
    nk_kernel_kind_t metric_kind;
} matrix_metric_spec_t;

static matrix_metric_spec_t const spec_dots = {
    .name = "dots",
    .packed_kind = nk_kernel_dots_packed_k,
    .symmetric_kind = nk_kernel_dots_symmetric_k,
    .packed_workspace_kind = nk_kernel_dots_packed_workspace_k,
    .symmetric_workspace_kind = nk_kernel_dots_symmetric_workspace_k,
    .metric_kind = nk_kernel_dot_k,
};

static matrix_metric_spec_t const spec_angulars = {
    .name = "angulars",
    .packed_kind = nk_kernel_angulars_packed_k,
    .symmetric_kind = nk_kernel_angulars_symmetric_k,
    .packed_workspace_kind = nk_kernel_angulars_packed_workspace_k,
    .symmetric_workspace_kind = nk_kernel_angulars_symmetric_workspace_k,
    .metric_kind = nk_kernel_angular_k,
};

static matrix_metric_spec_t const spec_euclideans = {
    .name = "euclideans",
    .packed_kind = nk_kernel_euclideans_packed_k,
    .symmetric_kind = nk_kernel_euclideans_symmetric_k,
    .packed_workspace_kind = nk_kernel_euclideans_packed_workspace_k,
    .symmetric_workspace_kind = nk_kernel_euclideans_symmetric_workspace_k,
    .metric_kind = nk_kernel_euclidean_k,
};

static matrix_metric_spec_t const spec_hammings = {
    .name = "hammings",
    .packed_kind = nk_kernel_hammings_packed_k,
    .symmetric_kind = nk_kernel_hammings_symmetric_k,
    .packed_workspace_kind = nk_kernel_hammings_packed_workspace_k,
    .symmetric_workspace_kind = nk_kernel_hammings_symmetric_workspace_k,
    .metric_kind = nk_kernel_hamming_k,
};

static matrix_metric_spec_t const spec_jaccards = {
    .name = "jaccards",
    .packed_kind = nk_kernel_jaccards_packed_k,
    .symmetric_kind = nk_kernel_jaccards_symmetric_k,
    .packed_workspace_kind = nk_kernel_jaccards_packed_workspace_k,
    .symmetric_workspace_kind = nk_kernel_jaccards_symmetric_workspace_k,
    .metric_kind = nk_kernel_jaccard_k,
};

/** Points @p result at a new reference to @p out_obj, checked, or to a new Tensor of that shape. */
static int resolve_output_tensor(                                               //
    PyObject *out_obj, nk_size_t rows, nk_size_t columns, nk_dtype_t out_dtype, //
    Tensor **result, nk_byte_t **out_data, nk_size_t *row_stride) {

    if (out_obj && out_obj != Py_None) {
        if (!PyObject_TypeCheck(out_obj, TensorType)) {
            PyErr_SetString(PyExc_TypeError, "out must be a Tensor");
            return 0;
        }
        Tensor const *const out = (Tensor const *)out_obj;

        if (out->rank != 2) {
            PyErr_SetString(PyExc_ValueError, "out must be a 2D matrix");
            return 0;
        }
        if (out->shape[0] != (Py_ssize_t)rows || out->shape[1] != (Py_ssize_t)columns) {
            PyErr_Format(PyExc_ValueError, "out has wrong shape: expected (%zu, %zu), got (%zd, %zd)", rows, columns,
                         out->shape[0], out->shape[1]);
            return 0;
        }

        if (out->dtype != out_dtype) {
            PyErr_Format(PyExc_TypeError, "out dtype '%s' does not match expected '%s'",
                         nk_dtype_to_pybuffer_typestr(out->dtype), nk_dtype_to_pybuffer_typestr(out_dtype));
            return 0;
        }

        size_t out_item_size = nk_dtype_bytes_per_value(out_dtype);
        if (out->strides[1] != (Py_ssize_t)out_item_size || out->strides[0] != (Py_ssize_t)(columns * out_item_size)) {
            PyErr_SetString(PyExc_ValueError, "out must be C-contiguous");
            return 0;
        }

        *out_data = out->data;
        *row_stride = (nk_size_t)out->strides[0];
        *result = (Tensor *)Py_NewRef(out_obj);
        return 1;
    }

    Py_ssize_t out_shape[2] = {(Py_ssize_t)rows, (Py_ssize_t)columns};
    *result = Tensor_new(out_dtype, 2, out_shape);
    if (!*result) return 0;

    *out_data = (*result)->data;
    *row_stride = columns * nk_dtype_bytes_per_value(out_dtype);
    return 1;
}

static PyObject *api_packed_common( //
    PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames, matrix_metric_spec_t const *spec) {

    PyObject *a_obj = NULL;
    PyObject *b_obj = NULL;
    PyObject *out_obj = NULL;
    PyObject *workspace_object = NULL;
    Py_ssize_t rows_begin = -1, rows_end = -1;

    Py_ssize_t nkw = kwnames ? PyTuple_Size(kwnames) : 0;
    if (nargs != 2) {
        PyErr_Format(PyExc_TypeError, "%s_packed() requires exactly 2 positional arguments: a, b", spec->name);
        return NULL;
    }

    a_obj = args[0];
    b_obj = args[1];
    if (!PyObject_TypeCheck(b_obj, DotsPackedMatrixType)) {
        PyErr_SetString(PyExc_TypeError, "b must be a DotsPackedMatrix");
        return NULL;
    }
    PackedBuffer *packed = (PackedBuffer *)b_obj;
    nk_capability_t capabilities = nk_cap_cpus_k;
    nk_stream_or_threads_t stream = {NULL, 0};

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
    if (!settle_stream(capabilities, &stream)) return NULL;
    nk_capability_t pack_capabilities;
    if (!PackedBuffer_capabilities(packed, &pack_capabilities) ||
        !check_pack_capability(nk_kernel_dots_pack_k, packed->dtype, pack_capabilities, capabilities))
        return NULL;

    PyObject *return_obj = NULL;
    Tensor *result = NULL;
    nk_py_workspace_t scratch = {.data = NULL};
    Py_buffer a_buffer;
    nk_buffer_backing_t a_backing;
    if (!nk_get_device_buffer(a_obj, &a_buffer, PyBUF_STRIDES | PyBUF_FORMAT, &a_backing, on_gpu)) {
        PyErr_SetString(PyExc_TypeError, "a must support buffer protocol or __array_interface__");
        return NULL;
    }

    if (a_buffer.ndim != 2) {
        PyErr_SetString(PyExc_ValueError, "a must be a 2D matrix");
        goto cleanup;
    }

    nk_dtype_t src_dtype = resolve_nk_dtype_in_py_buffer(&a_buffer);
    if (src_dtype == nk_dtype_unknown_k) {
        PyErr_Format(PyExc_TypeError, "Unsupported buffer format '%s'", a_buffer.format);
        goto cleanup;
    }
    if (a_buffer.strides[0] < 0 || a_buffer.strides[1] < 0) {
        PyErr_Format(PyExc_ValueError, "%s_packed does not support negative strides", spec->name);
        goto cleanup;
    }

    nk_size_t rows = (nk_size_t)a_buffer.shape[0];
    nk_size_t depth = (nk_size_t)a_buffer.shape[1];
    nk_size_t input_row_stride = (nk_size_t)a_buffer.strides[0];
    nk_size_t input_col_stride = (nk_size_t)a_buffer.strides[1];
    int is_subbyte = nk_dimensions_per_value(packed->dtype) > 1;
    if (is_subbyte) depth *= nk_dimensions_per_value(packed->dtype);

    if (src_dtype != packed->dtype && !(is_subbyte && src_dtype == nk_u8_k)) {
        PyErr_Format(PyExc_TypeError, "dtype mismatch: input is '%s' but packed matrix is '%s'",
                     nk_dtype_to_pybuffer_typestr(src_dtype), nk_dtype_to_pybuffer_typestr(packed->dtype));
        goto cleanup;
    }

    if (input_col_stride != (nk_size_t)a_buffer.itemsize) {
        PyErr_SetString(PyExc_ValueError, "left operand must be row-contiguous");
        goto cleanup;
    }

    nk_dtype_t out_dtype = nk_kernel_output_dtype(spec->packed_kind, packed->dtype);
    if (out_dtype == nk_dtype_unknown_k) {
        PyErr_Format(PyExc_ValueError, "Cannot determine output dtype for %s_packed", spec->name);
        goto cleanup;
    }

    nk_dots_packed_punned_t kernel = NULL;
    nk_capability_t cap = nk_cap_serial_k;
    nk_status_t const found = nk_find_kernel_punned(spec->packed_kind, packed->dtype, capabilities,
                                                    (nk_kernel_punned_t *)&kernel, &cap);
    if (!check_status(found)) goto cleanup;

    nk_size_t columns, packed_depth;
    if (!on_gpu && packed->storage && !tensor_on_host(packed->storage)) goto cleanup;
    if (out_obj) {
        if (!PyObject_TypeCheck(out_obj, TensorType)) {
            PyErr_SetString(PyExc_TypeError, "out must be a Tensor");
            goto cleanup;
        }
        if (((Tensor *)out_obj)->rank != 2) {
            PyErr_SetString(PyExc_ValueError, "out must be a 2D Tensor");
            goto cleanup;
        }
        columns = (nk_size_t)((Tensor *)out_obj)->shape[1];
    }
    else if (!dots_packed_shape(packed, capabilities, stream.handle, &columns, &packed_depth)) goto cleanup;

    nk_byte_t *out_data = NULL;
    nk_size_t output_row_stride = 0;
    if (!resolve_output_tensor(out_obj, rows, columns, out_dtype, &result, &out_data, &output_row_stride)) goto cleanup;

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
        nk_workspace_t workspace = {0};
        if ((on_gpu && (!check_status(nk_find_kernel_punned(spec->packed_workspace_kind, packed->dtype, capabilities,
                                                            (nk_kernel_punned_t *)&query, &query_capability)) ||
                        !check_status(query(slice_height, columns, depth, &workspace, stream.handle)))) ||
            !nk_py_workspace_open(&scratch, workspace_object, nk_py_workspace_span(workspace.device.smallest_bytes, 1),
                                  capabilities))
            goto cleanup;
        PyThreadState *save = PyEval_SaveThread();
        nk_status_t status = nk_py_workspace_begin(&scratch, workspace, 1, capabilities, stream.handle);
        nk_dots_packed_task_t const task = {.kernel = kernel,
                                            .a = a_ptr,
                                            .b_packed = PackedBuffer_data(packed),
                                            .c = out_ptr,
                                            .rows = slice_height,
                                            .columns = columns,
                                            .depth = depth,
                                            .a_stride = input_row_stride,
                                            .c_stride = output_row_stride,
                                            .threads = stream.threads};
        // A GPU parallelizes the whole slice itself, in one launch rather than the thread pool
        if (status == nk_success_k)
            status = on_gpu ? kernel(task.a, task.b_packed, task.c, task.rows, task.columns, task.depth, task.a_stride,
                                     task.c_stride, scratch.data, scratch.slot_bytes, stream.handle)
                            : nk_parallel_dots_packed(&task);
        nk_py_workspace_end(&scratch, stream.handle);
        PyEval_RestoreThread(save);
        if (!check_status(status)) goto cleanup;
    }
    return_obj = Py_NewRef((PyObject *)result);

cleanup:
    nk_py_workspace_close(&scratch);
    PyBuffer_Release(&a_buffer);
    Py_XDECREF((PyObject *)result);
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
    nk_capability_t capabilities = nk_cap_cpus_k;
    nk_stream_or_threads_t stream = {NULL, 0};

    Py_ssize_t const args_names_count = args_names_tuple ? PyTuple_Size(args_names_tuple) : 0;
    Py_ssize_t const args_count = positional_args_count + args_names_count;
    if (args_count < 1 || args_count > 8 || positional_args_count > 1) {
        PyErr_Format(PyExc_TypeError,
                     "%s_symmetric(vectors, *, dtype=None, out=None, workspace=None, rows_begin=None, " //
                     "rows_end=None, capabilities=None, stream=None)",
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
        else if (!parse_dispatch_keyword(key, value, &capabilities, &stream)) return NULL;
    }

    if (out_obj == Py_None) out_obj = NULL;
    if (workspace_object == Py_None) workspace_object = NULL;
    int const on_gpu = dispatch_device(&vectors_obj, 1, out_obj, spec->name, &capabilities, &stream);
    if (on_gpu < 0) return NULL;

    Py_buffer vec_buf;
    nk_buffer_backing_t vec_backing;
    if (!nk_get_device_buffer(vectors_obj, &vec_buf, PyBUF_STRIDES | PyBUF_FORMAT, &vec_backing, on_gpu)) {
        PyErr_SetString(PyExc_TypeError, "vectors must support buffer protocol or __array_interface__");
        return NULL;
    }

    PyObject *return_obj = NULL;
    Tensor *result = NULL;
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
    nk_status_t const found = nk_find_kernel_punned(spec->symmetric_kind, dtype, capabilities,
                                                    (nk_kernel_punned_t *)&kernel, &cap);
    if (!check_status(found)) goto cleanup;

    nk_dtype_t out_dtype = nk_kernel_output_dtype(spec->symmetric_kind, dtype);
    if (out_dtype == nk_dtype_unknown_k) {
        PyErr_Format(PyExc_ValueError, "Cannot determine output dtype for %s_symmetric", spec->name);
        goto cleanup;
    }

    nk_size_t vector_count = (nk_size_t)vec_buf.shape[0];
    nk_size_t depth = (nk_size_t)vec_buf.shape[1];
    depth *= nk_dimensions_per_value(dtype);
    nk_size_t stride = (nk_size_t)vec_buf.strides[0];

    nk_byte_t *out_data = NULL;
    nk_size_t result_stride = 0;
    if (!resolve_output_tensor(out_obj, vector_count, vector_count, out_dtype, &result, &out_data, &result_stride))
        goto cleanup;

    // Apply row-range slicing
    {
        nk_size_t const window_begin = (rows_begin >= 0) ? (nk_size_t)rows_begin : 0;
        nk_size_t const window_end = (rows_end >= 0) ? (nk_size_t)rows_end : vector_count;
        if (window_begin > vector_count || window_end > vector_count || window_begin > window_end) {
            PyErr_Format(PyExc_ValueError, "Invalid row range [%zu, %zu) for %zu vectors", (size_t)window_begin,
                         (size_t)window_end, (size_t)vector_count);
            goto cleanup;
        }
        nk_dots_symmetric_workspace_punned_t query = NULL;
        nk_capability_t query_capability = nk_cap_serial_k;
        nk_workspace_t workspace = {0};
        if ((on_gpu &&
             (!check_status(nk_find_kernel_punned(spec->symmetric_workspace_kind, dtype, capabilities,
                                                  (nk_kernel_punned_t *)&query, &query_capability)) ||
              !check_status(query(vector_count, depth, window_begin, window_end, &workspace, stream.handle)))) ||
            !nk_py_workspace_open(&scratch, workspace_object, nk_py_workspace_span(workspace.device.smallest_bytes, 1),
                                  capabilities))
            goto cleanup;
        PyThreadState *save = PyEval_SaveThread();
        nk_status_t status = nk_py_workspace_begin(&scratch, workspace, 1, capabilities, stream.handle);
        nk_dots_symmetric_task_t const task = {.kernel = kernel,
                                               .vectors = vec_buf.buf,
                                               .vector_count = vector_count,
                                               .depth = depth,
                                               .vectors_stride = stride,
                                               .result = out_data,
                                               .result_stride = result_stride,
                                               .rows_begin = window_begin,
                                               .rows_end = window_end,
                                               .threads = stream.threads};
        if (status == nk_success_k)
            status = on_gpu ? kernel(task.vectors, task.vector_count, task.depth, task.vectors_stride, task.result,
                                     task.result_stride, task.rows_begin, task.rows_end, scratch.data,
                                     scratch.slot_bytes, stream.handle)
                            : nk_parallel_dots_symmetric(&task);
        nk_py_workspace_end(&scratch, stream.handle);
        PyEval_RestoreThread(save);
        if (!check_status(status)) goto cleanup;
    }

    return_obj = Py_NewRef((PyObject *)result);

cleanup:
    nk_py_workspace_close(&scratch);
    PyBuffer_Release(&vec_buf);
    Py_XDECREF((PyObject *)result);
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
        PyErr_SetString(PyExc_TypeError, "b must be a DotsPackedMatrix");
        return NULL;
    }
    PackedBuffer *packed = (PackedBuffer *)args[1];
    PyObject *columns_object = NULL;
    nk_capability_t capabilities = nk_cap_cpus_k;
    nk_stream_or_threads_t stream = {NULL, 0};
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
    if (!settle_stream(capabilities, &stream)) return NULL;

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
    if (!check_status(nk_find_kernel_punned(spec->packed_workspace_kind, packed->dtype, capabilities,
                                            (nk_kernel_punned_t *)&query, &cap)))
        return NULL;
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
    else if (!dots_packed_shape(packed, capabilities, stream.handle, &columns, &packed_depth)) return NULL;
    if (!check_status(query((nk_size_t)(rows_end - rows_begin), columns, depth, &workspace, stream.handle)))
        return NULL;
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
    nk_stream_or_threads_t stream = {NULL, 0};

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
    if (!settle_stream(capabilities, &stream)) return NULL;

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
    if (!check_status(nk_find_kernel_punned(spec->symmetric_workspace_kind, dtype, capabilities,
                                            (nk_kernel_punned_t *)&query, &cap)))
        return NULL;
    nk_workspace_t workspace = {0};
    if (!check_status(query(vector_count, depth, window_begin, window_end, &workspace, stream.handle))) return NULL;
    return workspace_from_record(&workspace, 1);
}

/** Packs a matrix with the kernel of @p pack_kind into a new DotsPackedMatrix, when @p self is the
 *  type, or again into the pack @p self is, which keeps its dtype and its storage. */
static PyObject *dots_pack_common(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames,
                                  nk_kernel_kind_t pack_kind) {
    PackedBuffer *const into = PyType_Check(self) ? NULL : (PackedBuffer *)self;
    PyObject *dtype_obj = NULL;
    PyObject *out_obj = NULL;
    nk_capability_t capabilities = nk_cap_cpus_k;
    nk_stream_or_threads_t stream = {NULL, 0};

    Py_ssize_t nkw = kwnames ? PyTuple_Size(kwnames) : 0;
    if (nargs < 1 || nargs > (into ? 1 : 2)) {
        PyErr_SetString(PyExc_TypeError, into ? "packing into a pack takes 1 positional argument: b"
                                              : "packing takes 1-2 positional arguments: b, dtype");
        return NULL;
    }

    PyObject *b_obj = args[0];

    for (Py_ssize_t i = 0; i < nkw; i++) {
        PyObject *name = PyTuple_GetItem(kwnames, i);
        if (!into && PyUnicode_CompareWithASCIIString(name, "dtype") == 0) {
            if (nargs >= 2) {
                PyErr_SetString(PyExc_TypeError, "got multiple values for argument 'dtype'");
                return NULL;
            }
            dtype_obj = args[nargs + i];
        }
        else if (!into && PyUnicode_CompareWithASCIIString(name, "out") == 0) {
            if (args[nargs + i] != Py_None) out_obj = args[nargs + i];
        }
        else if (!parse_dispatch_keyword(name, args[nargs + i], &capabilities, &stream)) return NULL;
    }
    if (nargs >= 2) dtype_obj = args[1];
    if (dtype_obj == Py_None) dtype_obj = NULL;

    nk_dtype_t target_dtype = into ? into->dtype : dtype_obj ? py_object_to_nk_dtype(dtype_obj) : nk_dtype_unknown_k;
    if (dtype_obj && target_dtype == nk_dtype_unknown_k) return NULL;

    PyObject *const memory = into ? PackedBuffer_memory(into) : out_obj;
    DLDevice device;
    int const reached = operands_device(&b_obj, 1, memory, &device);
    if (reached && device.device_type != kDLCPU && !device_capabilities(device, &capabilities)) return NULL;
    // A GPU pack runs the GPU bits of the mask, from the device of b or out or from `capabilities=`
    int const on_gpu = (capabilities & nk_cap_gpus_k) != 0;
    if (on_gpu) capabilities &= nk_cap_gpus_k;
    if (!settle_stream(capabilities, &stream)) return NULL;
    if (into && !reached) {
        PyErr_SetString(PyExc_ValueError, "b must be on the device of the pack");
        return NULL;
    }
    if (out_obj && !PyObject_TypeCheck(out_obj, TensorType)) {
        PyErr_SetString(PyExc_TypeError, "out must be a Tensor");
        return NULL;
    }
    if (out_obj && (!on_gpu || !reached)) {
        PyErr_SetString(PyExc_ValueError, "out must be on the device of b, as packing on the host allocates its own");
        return NULL;
    }
    if (on_gpu && !memory) {
        PyErr_SetString(PyExc_ValueError, "packing on a GPU needs out=, a Tensor its device reaches of " //
                                          "DotsPackedMatrix.pack_size(columns, depth, dtype, capabilities=...) bytes");
        return NULL;
    }

    PackedBuffer *packed = NULL;
    Py_buffer b_buffer;
    nk_buffer_backing_t b_backing;
    if (!nk_get_device_buffer(b_obj, &b_buffer, PyBUF_STRIDES | PyBUF_FORMAT, &b_backing, on_gpu)) {
        PyErr_SetString(PyExc_TypeError, "b must support buffer protocol or __array_interface__");
        return NULL;
    }

    if (b_buffer.ndim != 2) {
        PyErr_SetString(PyExc_ValueError, "b must be a 2D matrix");
        goto cleanup;
    }

    nk_dtype_t src_dtype = resolve_nk_dtype_in_py_buffer(&b_buffer);
    if (src_dtype == nk_dtype_unknown_k) {
        PyErr_Format(PyExc_TypeError, "Unsupported buffer format '%s'", b_buffer.format);
        goto cleanup;
    }
    // Auto-infer target dtype from input when no explicit dtype was provided
    if (target_dtype == nk_dtype_unknown_k) target_dtype = src_dtype;
    if (b_buffer.strides[0] < 0 || b_buffer.strides[1] < 0) {
        PyErr_SetString(PyExc_ValueError, "packing does not support negative strides");
        goto cleanup;
    }

    // A transposed b holds depth rows of columns values
    int const transposed = pack_kind == nk_kernel_dots_pack_transposed_k;
    nk_size_t columns = (nk_size_t)b_buffer.shape[transposed];
    nk_size_t depth = (nk_size_t)b_buffer.shape[!transposed];
    // A whole-byte buffer counts storage values; `depth` counts dimensions, a multiple of the values per byte.
    depth *= nk_dimensions_per_value(target_dtype);
    nk_size_t row_stride = (nk_size_t)b_buffer.strides[0];
    nk_size_t col_stride = (nk_size_t)b_buffer.strides[1];

    // Allow uint8 input when target is a sub-byte type like uint1 (bits stored as uint8 bytes)
    int is_subbyte = nk_dimensions_per_value(target_dtype) > 1;
    if (src_dtype != target_dtype && !(is_subbyte && src_dtype == nk_u8_k)) {
        PyErr_Format(PyExc_TypeError, "Input dtype '%s' does not match target dtype '%s'.",
                     nk_dtype_to_pybuffer_typestr(src_dtype), nk_dtype_to_pybuffer_typestr(target_dtype));
        goto cleanup;
    }
    if (col_stride != (nk_size_t)b_buffer.itemsize) {
        PyErr_SetString(PyExc_ValueError, "Input matrix must be row-contiguous");
        goto cleanup;
    }

    nk_workspace_t workspace;
    if (!dots_pack_size(target_dtype, columns, depth, capabilities, &workspace)) goto cleanup;

    Tensor *out = (Tensor *)out_obj;
    if (out) {
        size_t out_bytes = nk_dtype_bytes_per_value(out->dtype);
        for (size_t i = 0; i < out->rank; i++)
            out_bytes *= (size_t)storage_extent(out->dtype, out->rank, out->shape, i);
        if (!strides_are_c_contiguous(out->dtype, out->rank, out->shape, out->strides) ||
            out_bytes < workspace.device.fastest_bytes) {
            PyErr_Format(PyExc_ValueError, "out must be a C-contiguous Tensor of at least %zu bytes",
                         (size_t)workspace.device.fastest_bytes);
            goto cleanup;
        }
    }

    nk_dots_pack_punned_t pack_fn = NULL;
    nk_capability_t cap = nk_cap_serial_k;
    if (!check_status(
            nk_find_kernel_punned(pack_kind, target_dtype, capabilities, (nk_kernel_punned_t *)&pack_fn, &cap)))
        goto cleanup;
    packed = into ? PackedBuffer_refill(into, workspace.device.fastest_bytes)
                  : PackedBuffer_new(DotsPackedMatrixType, target_dtype, workspace.device.fastest_bytes, out);
    nk_capability_t pack_capabilities;
    if (!packed || !PackedBuffer_capabilities(packed, &pack_capabilities) ||
        !check_pack_capability(nk_kernel_dots_pack_k, target_dtype, pack_capabilities, capabilities)) {
        Py_CLEAR(packed);
        goto cleanup;
    }

    nk_dots_pack_task_t const task = {.kernel = pack_fn,
                                      .b = b_buffer.buf,
                                      .columns = columns,
                                      .depth = depth,
                                      .b_stride = row_stride,
                                      .b_packed = PackedBuffer_data(packed),
                                      .threads = stream.threads};
    PyThreadState *save = PyEval_SaveThread();
    // A GPU packs every column itself, in one launch rather than the thread pool
    nk_status_t const status = on_gpu ? pack_fn(task.b, columns, depth, row_stride, task.b_packed, 0, columns,
                                                stream.handle)
                                      : nk_parallel_dots_pack(&task);
    PyEval_RestoreThread(save);
    if (check_status(status)) packed->bytes = workspace.device.fastest_bytes;
    else Py_CLEAR(packed);

cleanup:
    PyBuffer_Release(&b_buffer);
    return packing_result((PyObject *)packed, into != NULL);
}

char const doc_dots_packed[] =                                                                         //
    "dots_packed(a, b, /, *, out=None, workspace=None, rows_begin=None, rows_end=None,\n"              //
    "capabilities=None, stream=None) -> Tensor\n\n"                                                    //
    "Compute row-wise dot products between matrix a and pre-packed matrix b.\n\n"                      //
    "Args:\n"                                                                                          //
    "  a (array_like): Query matrix with shape [rows,depth], on the device of b.\n"                    //
    "  b (DotsPackedMatrix): Matrix packed by DotsPackedMatrix(); shape [columns,depth].\n"            //
    "  out (Tensor, optional): C-contiguous output tensor with shape\n"                                //
    "    [rows,columns] and matching output dtype. Required, on the same GPU,\n"                       //
    "    when b was packed on a GPU.\n"                                                                //
    "  workspace (buffer, optional): Writable contiguous scratch the call's device reaches, at\n"      //
    "    least `device.smallest_bytes` of `dots_packed_workspace(a, b)`. With it the call allocates\n" //
    "    nothing and, on a GPU, enqueues and returns; without it the call allocates\n"                 //
    "    `device.fastest_bytes` itself, and on a GPU waits on the device to free it.\n"                //
    "  rows_begin (int, optional): First row of a to process, defaulting to 0.\n"                      //
    "  rows_end (int, optional): One-past-last row of a to process, defaulting to rows.\n"             //
    "  capabilities (Capability, optional): The mask of the device of b by default; one that\n"        //
    "    selects another pack kernel than it does raises MissingKernelError.\n"                        //
    "  stream (Stream, optional): A GPU stream to queue on, a Stream.cpu() of threads, or None.\n\n"   //
    "Returns:\n"                                                                                       //
    "  Tensor: Dot-product matrix with shape [rows,columns].\n"                                        //
    "  Returns out when provided.\n\n"                                                                 //
    "Note:\n"                                                                                          //
    "  Equivalent to A @ B.T where B is the original unpacked matrix.\n"                               //
    "  On a GPU it runs the device's kernel and returns before it finishes.\n\n"                       //
    "Signature:\n"                                                                                     //
    "  >>> def dots_packed(a, b, /, *, out=None, workspace=None, rows_begin=None,\n"                   //
    "  ...                 rows_end=None, capabilities=None,\n"                                        //
    "  ...                 stream=None) -> Tensor: ...";

PyObject *api_dots_packed(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    nk_unused_(self);
    return api_packed_common(args, nargs, kwnames, &spec_dots);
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
static int dots_gradients_out_(PyObject *given, nk_size_t rows, nk_size_t columns, char const *name, int on_gpu,
                               Py_buffer *view, nk_buffer_backing_t *backing, PyObject **object, nk_byte_t **data,
                               nk_size_t *stride) {
    if (given && given != Py_None) {
        if (!nk_get_writable_buffer(given, view, backing, on_gpu) ||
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

/** The scratch a GPU call takes: dC in the pack's dtype, every @p narrowed_stride bytes as GPU
 *  products need 16-byte rows, then dA's own. */
static int dots_gradients_gpu_workspace_(nk_dots_packed_gradients_task_t const *task, nk_capability_t capabilities,
                                         nk_stream_t stream, nk_size_t *narrowed_stride, nk_workspace_t *workspace) {
    nk_dots_packed_workspace_punned_t query = NULL;
    nk_capability_t query_capability = 0;
    if (!check_status(nk_find_kernel_punned(nk_kernel_dots_packed_workspace_k, task->dtype, capabilities,
                                            (nk_kernel_punned_t *)&query, &query_capability)) ||
        !check_status(query(task->rows, task->depth, task->columns, workspace, stream)))
        return 0;
    *narrowed_stride = nk_size_round_up_to_multiple_(task->columns * nk_dtype_bytes_per_value(task->dtype), 16);
    workspace->device.fastest_bytes += task->rows * *narrowed_stride;
    workspace->device.smallest_bytes += task->rows * *narrowed_stride;
    return 1;
}

/** Queues on @p stream the narrowing of dC into the scratch, then dA and dB. */
static nk_status_t dots_gradients_launch_(nk_dots_packed_gradients_task_t const *task, nk_size_t narrowed_stride,
                                          nk_stream_t stream) {
    nk_size_t const narrowed_bytes = task->rows * narrowed_stride;
    int const is_contiguous = task->c_gradient_stride == task->columns * sizeof(nk_f32_t) &&
                              narrowed_stride == task->columns * nk_dtype_bytes_per_value(task->dtype);
    nk_size_t const casts = is_contiguous ? 1 : task->rows, count = is_contiguous ? task->rows : 1;
    nk_status_t status = nk_success_k;
    for (nk_size_t cast = 0; cast < casts && status == nk_success_k; ++cast)
        status = task->cast_kernel(task->c_gradient + cast * task->c_gradient_stride, nk_f32_k,
                                   task->b_workspace + cast * narrowed_stride, task->dtype, count * task->columns,
                                   stream);
    if (status == nk_success_k)
        status = task->a_kernel(task->b_workspace, task->b_transposed_packed, task->a_gradient, task->rows, task->depth,
                                task->columns, narrowed_stride, task->a_gradient_stride,
                                task->b_workspace + narrowed_bytes, task->b_workspace_bytes - narrowed_bytes, stream);
    if (status != nk_success_k) return status;
    return task->b_kernel((nk_f32_t const *)task->c_gradient, task->a, (nk_f32_t *)task->b_gradient, task->rows,
                          task->columns, task->depth, task->c_gradient_stride, task->a_stride, task->b_gradient_stride,
                          NULL, 0, stream);
}

char const doc_dots_packed_gradients[] =                                                                 //
    "dots_packed_gradients(a, b_transposed, c_gradient, /, *, a_gradient=None, b_gradient=None,\n"       //
    "workspace=None, stream=None, capabilities=None) -> tuple\n\n"                                       //
    "Gradients of c = a @ b.T for a and for b, in float32.\n\n"                                          //
    "Args:\n"                                                                                            //
    "  a (array_like): The forward's [rows,depth] bfloat16 or float16 input with contiguous rows.\n"     //
    "  b_transposed (DotsPackedMatrix): b packed by DotsPackedMatrix.transposed(b) in the dtype of a.\n" //
    "  c_gradient (array_like): float32 [rows,columns] gradient of c with contiguous rows.\n"            //
    "  a_gradient (Tensor, optional): float32 [rows,depth] output, such as a slice of a wider one.\n"    //
    "  b_gradient (Tensor, optional): float32 [columns,depth] output, overwritten. A GPU needs both.\n"  //
    "  workspace (buffer, optional): Writable contiguous scratch the call's device reaches, at\n"        //
    "    least `device.smallest_bytes` of `dots_packed_gradients_workspace(a, b_transposed,\n"           //
    "    stream=stream)`. With it the call allocates nothing and, on a GPU, enqueues and\n"              //
    "    returns; without it the call allocates `device.fastest_bytes` itself, and on a GPU waits on\n"  //
    "    the device to free it.\n"                                                                       //
    "  stream (Stream, optional): A GPU stream to queue on, a Stream.cpu() of threads, or None.\n"       //
    "  capabilities (Capability, optional): Tiers for the gradient of b and the cast, every\n"           //
    "    enabled one by default. The gradient of a runs on the tier that packed b_transposed,\n"         //
    "    and a mask that selects another raises MissingKernelError.\n\n"                                 //
    "Notes:\n"                                                                                           //
    "  The gradient of a narrows c_gradient into the dtype of a, as mixed-precision training does,\n"    //
    "  a few rows at a time on each worker's stack, or one row per worker in one allocation when\n"      //
    "  c_gradient rows outgrow it, or whole in the workspace on a GPU, and is dots_packed() of that\n"   //
    "  narrowed gradient. The gradient of b sums the float32 c_gradient in row order in float32,\n"      //
    "  within (rows + 2) * 2**-22 of the sum of magnitudes of its terms, plus (rows + 1) * 2**-150\n"    //
    "  for products that round to subnormals, and an output that leaves float32 sums again without\n"    //
    "  overflow. A finite true gradient past float32's range saturates at its largest value. Inputs\n"   //
    "  and outputs are aligned to their dtype, and outputs are writable, with rows apart from the\n"     //
    "  inputs and from each other.\n\n"                                                                  //
    "Returns:\n"                                                                                         //
    "  tuple[Tensor, Tensor]: The gradients of a and b, the given ones or new ones.\n\n"                 //
    "Signature:\n"                                                                                       //
    "  >>> def dots_packed_gradients(a, b_transposed, c_gradient, /, *, a_gradient=None,\n"              //
    "  ...                           b_gradient=None, workspace=None, stream=None,\n"                    //
    "  ...                           capabilities=None) -> tuple: ...";

PyObject *api_dots_packed_gradients(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    nk_unused_(self);
    PyObject *result = NULL, *a_gradient_object = NULL, *b_gradient_object = NULL;
    PyObject *a_gradient_given = NULL, *b_gradient_given = NULL, *workspace_given = NULL;
    nk_stream_or_threads_t stream = {NULL, 0};
    if (nargs != 3) {
        PyErr_SetString(PyExc_TypeError, "dots_packed_gradients() takes a, b_transposed and c_gradient positionally");
        return NULL;
    }
    if (!PyObject_TypeCheck(args[1], DotsPackedMatrixType)) {
        PyErr_SetString(PyExc_TypeError, "b_transposed must be a DotsPackedMatrix from DotsPackedMatrix.transposed(b)");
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
        else if (!parse_dispatch_keyword(name, value, &capabilities, &stream)) return NULL;
    }

    PyObject *const operands[] = {PackedBuffer_memory(packed), args[0], args[2], a_gradient_given, b_gradient_given};
    // A GPU call needs both outputs, so whichever is missing stands for them
    int const on_gpu = dispatch_device(operands, 5, a_gradient_given ? b_gradient_given : NULL, "dots_packed_gradients",
                                       &capabilities, &stream);
    if (on_gpu < 0) return NULL;
    nk_capability_t pack_capabilities;
    if (!PackedBuffer_capabilities(packed, &pack_capabilities)) return NULL;
    nk_dots_packed_gradients_task_t task = {.b_transposed_packed = PackedBuffer_data(packed),
                                            .dtype = packed->dtype,
                                            .threads = stream.threads};
    Py_buffer a_buffer = {0}, c_gradient_buffer = {0}, a_gradient_buffer = {0}, b_gradient_buffer = {0};
    nk_buffer_backing_t a_backing, c_gradient_backing, a_gradient_backing, b_gradient_backing;
    nk_py_workspace_t scratch = {.data = NULL};
    if (!nk_get_device_buffer(args[0], &a_buffer, PyBUF_STRIDES | PyBUF_FORMAT, &a_backing, on_gpu) ||
        !nk_get_device_buffer(args[2], &c_gradient_buffer, PyBUF_STRIDES | PyBUF_FORMAT, &c_gradient_backing, on_gpu))
        goto cleanup;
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
    if (!check_status(nk_find_kernel_punned(nk_kernel_dots_packed_gradients_k, task.dtype, capabilities,
                                            (nk_kernel_punned_t *)&task.b_kernel, &b_capability)) ||
        !check_status(nk_find_kernel_punned(nk_kernel_dots_packed_gradients_workspace_k, task.dtype, b_capability,
                                            (nk_kernel_punned_t *)&task.b_workspace_kernel, &b_capability)) ||
        !check_status(nk_find_kernel_punned(nk_kernel_dots_pack_transposed_k, task.dtype, capabilities, &pack_kernel,
                                            &pack_capability)) ||
        !check_status(nk_find_kernel_punned(nk_kernel_dots_packed_k, task.dtype, pack_capability,
                                            (nk_kernel_punned_t *)&task.a_kernel, &a_capability)) ||
        !check_status(nk_cast_find_kernel(nk_kernel_cast_k, nk_dtype_unknown_k, capabilities,
                                          (nk_kernel_punned_t *)&task.cast_kernel, &cast_capability)))
        goto cleanup;
    if (!check_pack_capability(nk_kernel_dots_pack_transposed_k, task.dtype, pack_capabilities, capabilities))
        goto cleanup;
    if (!dots_gradients_out_(a_gradient_given, task.rows, task.depth, "a_gradient", on_gpu, &a_gradient_buffer,
                             &a_gradient_backing, &a_gradient_object, &task.a_gradient, &task.a_gradient_stride) ||
        !dots_gradients_out_(b_gradient_given, task.columns, task.depth, "b_gradient", on_gpu, &b_gradient_buffer,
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
    nk_workspace_t workspace;
    nk_size_t slots = 1, wide_bytes = 0, narrowed_stride = 0;
    if (!(on_gpu ? dots_gradients_gpu_workspace_(&task, a_capability, stream.handle, &narrowed_stride, &workspace)
                 : check_status(nk_parallel_dots_packed_gradients_plan(&task, &workspace, &slots, &wide_bytes))) ||
        !nk_py_workspace_open(&scratch, workspace_given, nk_py_workspace_span(workspace.device.smallest_bytes, slots),
                              capabilities))
        goto cleanup;
    if (wide_bytes && !(task.wide_rows = PyMem_Malloc(wide_bytes))) {
        PyErr_NoMemory();
        goto cleanup;
    }
    {
        PyThreadState *save = PyEval_SaveThread();
        nk_status_t status = nk_py_workspace_begin(&scratch, workspace, slots, capabilities, stream.handle);
        task.b_workspace = scratch.data, task.b_workspace_bytes = scratch.slot_bytes;
        if (status == nk_success_k)
            status = on_gpu ? dots_gradients_launch_(&task, narrowed_stride, stream.handle)
                            : nk_parallel_dots_packed_gradients(&task);
        nk_py_workspace_end(&scratch, stream.handle);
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

char const doc_dots_packed_gradients_workspace[] =                                        //
    "dots_packed_gradients_workspace(a, b_transposed, /, *, columns=None, stream=None,\n" //
    "capabilities=None) -> Workspace\n\n"                                                 //
    "The workspace dots_packed_gradients() takes for these operands and stream.\n"        //
    "Every CPU kernel reports a Workspace of zeros. Pass columns= of c on a GPU.\n\n"     //
    "Signature:\n"                                                                        //
    "  >>> def dots_packed_gradients_workspace(a, b_transposed, /, *, columns=None,\n"    //
    "  ...                                     stream=None, capabilities=None) -> Workspace: ...";

PyObject *api_dots_packed_gradients_workspace(PyObject *self, PyObject *const *args, Py_ssize_t nargs,
                                              PyObject *kwnames) {
    nk_unused_(self);
    if (nargs != 2 || !PyObject_TypeCheck(args[1], DotsPackedMatrixType)) {
        PyErr_SetString(PyExc_TypeError, "dots_packed_gradients_workspace() takes a and b_transposed positionally");
        return NULL;
    }
    PackedBuffer const *packed = (PackedBuffer const *)args[1];
    PyObject *columns_object = NULL;
    nk_capability_t capabilities = nk_cap_cpus_k;
    nk_stream_or_threads_t stream = {NULL, 0};
    Py_ssize_t const nkw = kwnames ? PyTuple_Size(kwnames) : 0;
    for (Py_ssize_t i = 0; i < nkw; i++) {
        PyObject *name = PyTuple_GetItem(kwnames, i);
        PyObject *value = args[nargs + i];
        if (PyUnicode_CompareWithASCIIString(name, "columns") == 0) {
            if (value != Py_None) columns_object = value;
        }
        else if (!parse_dispatch_keyword(name, value, &capabilities, &stream)) return NULL;
    }
    PyObject *const operands[] = {PackedBuffer_memory(packed), args[0]};
    DLDevice device;
    if (!operands_device(operands, 2, NULL, &device)) {
        PyErr_SetString(PyExc_ValueError, "dots_packed_gradients_workspace needs a and b_transposed on one device");
        return NULL;
    }
    if (device.device_type != kDLCPU && !device_capabilities(device, &capabilities)) return NULL;
    nk_capability_t const gpu = capabilities & nk_cap_gpus_k;
    capabilities = gpu ? gpu : capabilities & nk_cap_cpus_k;
    if (!settle_stream(capabilities, &stream)) return NULL;
    if (gpu && !columns_object) {
        PyErr_SetString(PyExc_ValueError,
                        "dots_packed_gradients_workspace on a GPU needs columns=, the packed vector size");
        return NULL;
    }
    Py_buffer a_buffer;
    nk_buffer_backing_t a_backing;
    if (!nk_get_device_buffer(args[0], &a_buffer, PyBUF_STRIDES | PyBUF_FORMAT, &a_backing, gpu != 0)) return NULL;
    Py_ssize_t const rows = a_buffer.ndim == 2 ? a_buffer.shape[0] : -1;
    nk_size_t const depth = rows < 0 ? 0 : (nk_size_t)a_buffer.shape[1];
    PyBuffer_Release(&a_buffer);
    if (rows < 0) {
        PyErr_SetString(PyExc_ValueError, "a must be a 2D matrix");
        return NULL;
    }
    nk_dots_packed_gradients_task_t task = {.dtype = packed->dtype, .rows = (nk_size_t)rows, .threads = stream.threads};
    nk_size_t slots = 1, wide_bytes, narrowed_stride;
    nk_workspace_t workspace;
    if (gpu) {
        task.depth = depth, task.columns = PyLong_AsSize_t(columns_object);
        if (PyErr_Occurred() ||
            !dots_gradients_gpu_workspace_(&task, capabilities, stream.handle, &narrowed_stride, &workspace))
            return NULL;
        return workspace_from_record(&workspace, slots);
    }
    nk_capability_t pack_capabilities;
    if (!PackedBuffer_capabilities(packed, &pack_capabilities) ||
        !check_pack_capability(nk_kernel_dots_pack_transposed_k, task.dtype, pack_capabilities, capabilities))
        return NULL;
    // A transposed pack holds depth vectors of columns values
    if (!dots_packed_shape(packed, nk_cap_cpus_k, NULL, &task.depth, &task.columns)) return NULL;
    nk_capability_t b_capability = 0;
    if (!check_status(nk_find_kernel_punned(nk_kernel_dots_packed_gradients_k, task.dtype, capabilities,
                                            (nk_kernel_punned_t *)&task.b_kernel, &b_capability)) ||
        !check_status(nk_find_kernel_punned(nk_kernel_dots_packed_gradients_workspace_k, task.dtype, b_capability,
                                            (nk_kernel_punned_t *)&task.b_workspace_kernel, &b_capability)))
        return NULL;
    if (!check_status(nk_parallel_dots_packed_gradients_plan(&task, &workspace, &slots, &wide_bytes))) return NULL;
    return workspace_from_record(&workspace, slots);
}

char const doc_hammings_packed[] =                                                                   //
    "hammings_packed(a, b, /, *, out=None, workspace=None, rows_begin=None, rows_end=None,\n"        //
    "stream=None) -> Tensor\n\n"                                                                     //
    "Compute row-wise Hamming distances between matrix a and pre-packed b.\n\n"                      //
    "Args:\n"                                                                                        //
    "  a (array_like): Query matrix with shape [rows,depth].\n"                                      //
    "  b (DotsPackedMatrix): Matrix packed by DotsPackedMatrix(b, 'uint1');\n"                       //
    "    shape [columns,depth].\n"                                                                   //
    "  out (Tensor, optional): C-contiguous output tensor with shape\n"                              //
    "    [rows,columns] and dtype uint32.\n"                                                         //
    "  workspace (buffer, optional): Writable contiguous scratch the call's device reaches, at\n"    //
    "    least `device.smallest_bytes` of `hammings_packed_workspace(a, b)`. With it the call\n"     //
    "    allocates nothing and, on a GPU, enqueues and returns; without it the call allocates\n"     //
    "    `device.fastest_bytes` itself, and on a GPU waits on the device to free it.\n"              //
    "  rows_begin (int, optional): First row of a to process, defaulting to 0.\n"                    //
    "  rows_end (int, optional): One-past-last row of a to process, defaulting to rows.\n"           //
    "  stream (Stream, optional): A Stream.cpu() of threads to share the call, or None for one.\n\n" //
    "Returns:\n"                                                                                     //
    "  Tensor: Hamming-distance matrix with shape [rows,columns].\n"                                 //
    "  Returns out when provided.\n\n"                                                               //
    "Note:\n"                                                                                        //
    "  Output dtype is uint32; Hamming distances are unsigned integer counts.\n\n"                   //
    "Signature:\n"                                                                                   //
    "  >>> def hammings_packed(a, b, /, *, out=None, workspace=None, rows_begin=None,\n"             //
    "  ...                     rows_end=None, stream=None) -> Tensor: ...";

PyObject *api_hammings_packed(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    nk_unused_(self);
    return api_packed_common(args, nargs, kwnames, &spec_hammings);
}

char const doc_jaccards_packed[] =                                                                   //
    "jaccards_packed(a, b, /, *, out=None, workspace=None, rows_begin=None, rows_end=None,\n"        //
    "stream=None) -> Tensor\n\n"                                                                     //
    "Compute row-wise Jaccard distances between matrix a and pre-packed b.\n\n"                      //
    "Args:\n"                                                                                        //
    "  a (array_like): Query matrix with shape [rows,depth].\n"                                      //
    "  b (DotsPackedMatrix): Matrix packed by DotsPackedMatrix(b, 'uint1');\n"                       //
    "    shape [columns,depth].\n"                                                                   //
    "  out (Tensor, optional): C-contiguous output tensor with\n"                                    //
    "    shape [rows,columns] and matching output dtype.\n"                                          //
    "  workspace (buffer, optional): Writable contiguous scratch the call's device reaches, at\n"    //
    "    least `device.smallest_bytes` of `jaccards_packed_workspace(a, b)`. With it the call\n"     //
    "    allocates nothing and, on a GPU, enqueues and returns; without it the call allocates\n"     //
    "    `device.fastest_bytes` itself, and on a GPU waits on the device to free it.\n"              //
    "  rows_begin (int, optional): First row of a to process, defaulting to 0.\n"                    //
    "  rows_end (int, optional): One-past-last row of a to process, defaulting to rows.\n"           //
    "  stream (Stream, optional): A Stream.cpu() of threads to share the call, or None for one.\n\n" //
    "Returns:\n"                                                                                     //
    "  Tensor: Jaccard-distance matrix with shape [rows,columns].\n"                                 //
    "  Returns out when provided.\n\n"                                                               //
    "Note:\n"                                                                                        //
    "  Jaccard distances reuse the Hamming packing format.\n"                                        //
    "  Use DotsPackedMatrix(b, 'uint1') to prepare the packed matrix.\n\n"                           //
    "Signature:\n"                                                                                   //
    "  >>> def jaccards_packed(a, b, /, *, out=None, workspace=None, rows_begin=None,\n"             //
    "  ...                     rows_end=None, stream=None) -> Tensor: ...";

PyObject *api_jaccards_packed(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    nk_unused_(self);
    return api_packed_common(args, nargs, kwnames, &spec_jaccards);
}

char const doc_angulars_packed[] =                                                                   //
    "angulars_packed(a, b, /, *, out=None, workspace=None, rows_begin=None, rows_end=None,\n"        //
    "capabilities=None, stream=None) -> Tensor\n\n"                                                  //
    "Compute row-wise angular distances between matrix a and pre-packed b.\n\n"                      //
    "Args:\n"                                                                                        //
    "  a (array_like): Query matrix with shape [rows,depth], on the device of b.\n"                  //
    "  b (DotsPackedMatrix): Matrix packed by DotsPackedMatrix();\n"                                 //
    "    shape [columns,depth].\n"                                                                   //
    "  out (Tensor, optional): C-contiguous output tensor with\n"                                    //
    "    shape [rows,columns] and matching output dtype. Required, on the\n"                         //
    "    same GPU, when b was packed on a GPU.\n"                                                    //
    "  workspace (buffer, optional): Writable contiguous scratch the call's device reaches, at\n"    //
    "    least `device.smallest_bytes` of `angulars_packed_workspace(a, b)`. With it the call\n"     //
    "    allocates nothing and, on a GPU, enqueues and returns; without it the call allocates\n"     //
    "    `device.fastest_bytes` itself, and on a GPU waits on the device to free it.\n"              //
    "  rows_begin (int, optional): First row of a to process, defaulting to 0.\n"                    //
    "  rows_end (int, optional): One-past-last row of a to process, defaulting to rows.\n"           //
    "  capabilities (Capability, optional): The mask of the device of b by default; one that\n"      //
    "    selects another pack kernel than it does raises MissingKernelError.\n"                      //
    "  stream (Stream, optional): A GPU stream to queue on, a Stream.cpu() of threads, or None.\n\n" //
    "Returns:\n"                                                                                     //
    "  Tensor: Angular-distance matrix with shape [rows,columns].\n"                                 //
    "  Returns out when provided.\n\n"                                                               //
    "Note:\n"                                                                                        //
    "  Use DotsPackedMatrix() to prepare the packed matrix — angular\n"                              //
    "  distances reuse the dot-product packing layout.\n\n"                                          //
    "Signature:\n"                                                                                   //
    "  >>> def angulars_packed(a, b, /, *, out=None, workspace=None, rows_begin=None,\n"             //
    "  ...                     rows_end=None, capabilities=None,\n"                                  //
    "  ...                     stream=None) -> Tensor: ...";

PyObject *api_angulars_packed(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    nk_unused_(self);
    return api_packed_common(args, nargs, kwnames, &spec_angulars);
}

char const doc_euclideans_packed[] =                                                                 //
    "euclideans_packed(a, b, /, *, out=None, workspace=None, rows_begin=None, rows_end=None,\n"      //
    "capabilities=None, stream=None) -> Tensor\n\n"                                                  //
    "Compute row-wise Euclidean distances between matrix a and pre-packed b.\n\n"                    //
    "Args:\n"                                                                                        //
    "  a (array_like): Query matrix with shape [rows,depth], on the device of b.\n"                  //
    "  b (DotsPackedMatrix): Matrix packed by DotsPackedMatrix();\n"                                 //
    "    shape [columns,depth].\n"                                                                   //
    "  out (Tensor, optional): C-contiguous output tensor with\n"                                    //
    "    shape [rows,columns] and matching output dtype. Required, on the\n"                         //
    "    same GPU, when b was packed on a GPU.\n"                                                    //
    "  workspace (buffer, optional): Writable contiguous scratch the call's device reaches, at\n"    //
    "    least `device.smallest_bytes` of `euclideans_packed_workspace(a, b)`. With it the call\n"   //
    "    allocates nothing and, on a GPU, enqueues and returns; without it the call allocates\n"     //
    "    `device.fastest_bytes` itself, and on a GPU waits on the device to free it.\n"              //
    "  rows_begin (int, optional): First row of a to process, defaulting to 0.\n"                    //
    "  rows_end (int, optional): One-past-last row of a to process, defaulting to rows.\n"           //
    "  capabilities (Capability, optional): The mask of the device of b by default; one that\n"      //
    "    selects another pack kernel than it does raises MissingKernelError.\n"                      //
    "  stream (Stream, optional): A GPU stream to queue on, a Stream.cpu() of threads, or None.\n\n" //
    "Returns:\n"                                                                                     //
    "  Tensor: Euclidean-distance matrix with shape [rows,columns].\n"                               //
    "  Returns out when provided.\n\n"                                                               //
    "Note:\n"                                                                                        //
    "  Use DotsPackedMatrix() to prepare the packed matrix — Euclidean\n"                            //
    "  distances reuse the dot-product packing layout.\n\n"                                          //
    "Signature:\n"                                                                                   //
    "  >>> def euclideans_packed(a, b, /, *, out=None, workspace=None, rows_begin=None,\n"           //
    "  ...                       rows_end=None, capabilities=None,\n"                                //
    "  ...                       stream=None) -> Tensor: ...";

PyObject *api_euclideans_packed(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    nk_unused_(self);
    return api_packed_common(args, nargs, kwnames, &spec_euclideans);
}

char const doc_dots_packed_workspace[] =                                                          //
    "dots_packed_workspace(a, b, /, *, columns=None, rows_begin=None, rows_end=None,\n"           //
    "capabilities=None, stream=None) -> Workspace\n\n"                                            //
    "The workspace= that dots_packed(a, b) takes for the same rows.\n"                            //
    "Pass columns= on a GPU, or to skip reading b.\n"                                             //
    "capabilities= is the mask dots_packed() takes, of the device of b by default.\n"             //
    "Every CPU kernel reports a Workspace of zeros.\n\n"                                          //
    "Signature:\n"                                                                                //
    "  >>> def dots_packed_workspace(a, b, /, *, columns=None, rows_begin=None, rows_end=None,\n" //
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
    "rows_end=None, stream=None) -> Tensor\n\n"                                                         //
    "Compute the symmetric all-pairs dot-product matrix, the Gram matrix. Only the upper triangle of\n" //
    "the output is guaranteed to be initialized.\n\n"                                                   //
    "Args:\n"                                                                                           //
    "  vectors (array_like): Input matrix with shape [count,depth], or a CUDA or ROCm Tensor\n"         //
    "    from from_dlpack() to run on that GPU with its capabilities.\n"                                //
    "  dtype (str, optional): Optional dtype override for kernel dispatch.\n"                           //
    "  out (Tensor, optional): C-contiguous output tensor with shape\n"                                 //
    "    [count,count] and matching output dtype. Required, on the same GPU, for GPU vectors.\n"        //
    "  workspace (buffer, optional): Writable contiguous scratch the call's device reaches, at\n"       //
    "    least `device.smallest_bytes` of `dots_symmetric_workspace(vectors)`. With it the call\n"      //
    "    allocates nothing and, on a GPU, enqueues and returns; without it the call allocates\n"        //
    "    `device.fastest_bytes` itself, and on a GPU waits on the device to free it.\n"                 //
    "  rows_begin (int, optional): First row to compute, defaulting to 0.\n"                            //
    "  rows_end (int, optional): One-past-last row to compute, defaulting to count.\n"                  //
    "    Only the upper triangle overlapping with the specified row range is filled.\n"                 //
    "  capabilities (Capability, optional): A GPU mask, like nk.capabilities_enabled_metal(0),\n"       //
    "    runs on that GPU from memory it reaches, such as a Tensor.copy(capabilities=...),\n"           //
    "    and needs out= there too.\n"                                                                   //
    "  stream (Stream, optional): A GPU stream to queue on, a Stream.cpu() of threads, or None.\n"      //
    "    A GPU call returns before the kernel finishes.\n\n"                                            //
    "Returns:\n"                                                                                        //
    "  Tensor: Symmetric dot-product matrix with shape [count,count].\n"                                //
    "  Returns out when provided.\n\n"                                                                  //
    "Example:\n"                                                                                        //
    "  >>> gram = nk.dots_symmetric(vectors)  # shape: [N,N]\n\n"                                       //
    "Signature:\n"                                                                                      //
    "  >>> def dots_symmetric(vectors, /, *, dtype=None, out=None, workspace=None,\n"                   //
    "  ...                    rows_begin=None, rows_end=None, stream=None) -> Tensor: ...";

PyObject *api_dots_symmetric( //
    PyObject *self, PyObject *const *args, Py_ssize_t const positional_args_count, PyObject *args_names_tuple) {
    nk_unused_(self);
    return api_symmetric_common(args, positional_args_count, args_names_tuple, &spec_dots);
}

char const doc_hammings_symmetric[] =                                                                     //
    "hammings_symmetric(vectors, /, *, dtype=None, out=None, workspace=None, rows_begin=None,\n"          //
    "rows_end=None, stream=None) -> Tensor\n\n"                                                           //
    "Compute the symmetric all-pairs Hamming-distance matrix. Only the upper triangle of the output is\n" //
    "guaranteed to be initialized.\n\n"                                                                   //
    "Args:\n"                                                                                             //
    "  vectors (array_like): Input matrix with shape [count,depth].\n"                                    //
    "    For dtype='uint1', packed bits are represented as uint8 bytes.\n"                                //
    "  dtype (str, optional): Optional dtype override for kernel dispatch.\n"                             //
    "  out (Tensor, optional): C-contiguous output tensor with shape\n"                                   //
    "    [count,count] and dtype uint32.\n"                                                               //
    "  workspace (buffer, optional): Writable contiguous scratch the call's device reaches, at\n"         //
    "    least `device.smallest_bytes` of `hammings_symmetric_workspace(vectors)`. With it the call\n"    //
    "    allocates nothing and, on a GPU, enqueues and returns; without it the call allocates\n"          //
    "    `device.fastest_bytes` itself, and on a GPU waits on the device to free it.\n"                   //
    "  rows_begin (int, optional): First row to compute, defaulting to 0.\n"                              //
    "  rows_end (int, optional): One-past-last row to compute, defaulting to count.\n"                    //
    "    Only the upper triangle overlapping with the specified row range is filled.\n"                   //
    "  stream (Stream, optional): A Stream.cpu() of threads to share the call, or None for one.\n\n"      //
    "Returns:\n"                                                                                          //
    "  Tensor: Symmetric Hamming-distance matrix with shape [count,count].\n"                             //
    "  Returns out when provided.\n\n"                                                                    //
    "Example:\n"                                                                                          //
    "  >>> gram = nk.hammings_symmetric(vectors)  # shape: [N,N]\n\n"                                     //
    "Signature:\n"                                                                                        //
    "  >>> def hammings_symmetric(vectors, /, *, dtype=None, out=None, workspace=None,\n"                 //
    "  ...                        rows_begin=None, rows_end=None, stream=None) -> Tensor: ...";

PyObject *api_hammings_symmetric( //
    PyObject *self, PyObject *const *args, Py_ssize_t const positional_args_count, PyObject *args_names_tuple) {
    nk_unused_(self);
    return api_symmetric_common(args, positional_args_count, args_names_tuple, &spec_hammings);
}

char const doc_jaccards_symmetric[] =                                                                     //
    "jaccards_symmetric(vectors, /, *, dtype=None, out=None, workspace=None, rows_begin=None,\n"          //
    "rows_end=None, stream=None) -> Tensor\n\n"                                                           //
    "Compute the symmetric all-pairs Jaccard-distance matrix. Only the upper triangle of the output is\n" //
    "guaranteed to be initialized.\n\n"                                                                   //
    "Args:\n"                                                                                             //
    "  vectors (array_like): Input matrix with shape [count,depth].\n"                                    //
    "    For dtype='uint1', packed bits are represented as uint8 bytes.\n"                                //
    "  dtype (str, optional): Optional dtype override for kernel dispatch.\n"                             //
    "  out (Tensor, optional): C-contiguous output tensor with shape\n"                                   //
    "    [count,count] and matching output dtype.\n"                                                      //
    "  workspace (buffer, optional): Writable contiguous scratch the call's device reaches, at\n"         //
    "    least `device.smallest_bytes` of `jaccards_symmetric_workspace(vectors)`. With it the call\n"    //
    "    allocates nothing and, on a GPU, enqueues and returns; without it the call allocates\n"          //
    "    `device.fastest_bytes` itself, and on a GPU waits on the device to free it.\n"                   //
    "  rows_begin (int, optional): First row to compute, defaulting to 0.\n"                              //
    "  rows_end (int, optional): One-past-last row to compute, defaulting to count.\n"                    //
    "    Only the upper triangle overlapping with the specified row range is filled.\n"                   //
    "  stream (Stream, optional): A Stream.cpu() of threads to share the call, or None for one.\n\n"      //
    "Returns:\n"                                                                                          //
    "  Tensor: Symmetric Jaccard-distance matrix with shape [count,count].\n"                             //
    "  Returns out when provided.\n\n"                                                                    //
    "Example:\n"                                                                                          //
    "  >>> gram = nk.jaccards_symmetric(vectors)  # shape: [N,N]\n\n"                                     //
    "Signature:\n"                                                                                        //
    "  >>> def jaccards_symmetric(vectors, /, *, dtype=None, out=None, workspace=None,\n"                 //
    "  ...                        rows_begin=None, rows_end=None, stream=None) -> Tensor: ...";

PyObject *api_jaccards_symmetric( //
    PyObject *self, PyObject *const *args, Py_ssize_t const positional_args_count, PyObject *args_names_tuple) {
    nk_unused_(self);
    return api_symmetric_common(args, positional_args_count, args_names_tuple, &spec_jaccards);
}

char const doc_angulars_symmetric[] =                                                                     //
    "angulars_symmetric(vectors, /, *, dtype=None, out=None, workspace=None, rows_begin=None,\n"          //
    "rows_end=None, stream=None) -> Tensor\n\n"                                                           //
    "Compute the symmetric all-pairs angular-distance matrix. Only the upper triangle of the output is\n" //
    "guaranteed to be initialized.\n\n"                                                                   //
    "Args:\n"                                                                                             //
    "  vectors (array_like): Input matrix with shape [count,depth], or a CUDA or ROCm Tensor\n"           //
    "    from from_dlpack() to run on that GPU with its capabilities.\n"                                  //
    "  dtype (str, optional): Optional dtype override for kernel dispatch.\n"                             //
    "  out (Tensor, optional): C-contiguous output tensor with shape\n"                                   //
    "    [count,count] and matching output dtype. Required, on the same GPU, for GPU vectors.\n"          //
    "  workspace (buffer, optional): Writable contiguous scratch the call's device reaches, at\n"         //
    "    least `device.smallest_bytes` of `angulars_symmetric_workspace(vectors)`. With it the call\n"    //
    "    allocates nothing and, on a GPU, enqueues and returns; without it the call allocates\n"          //
    "    `device.fastest_bytes` itself, and on a GPU waits on the device to free it.\n"                   //
    "  rows_begin (int, optional): First row to compute, defaulting to 0.\n"                              //
    "  rows_end (int, optional): One-past-last row to compute, defaulting to count.\n"                    //
    "    Only the upper triangle overlapping with the specified row range is filled.\n"                   //
    "  capabilities (Capability, optional): A GPU mask, like nk.capabilities_enabled_metal(0),\n"         //
    "    runs on that GPU from memory it reaches, such as a Tensor.copy(capabilities=...),\n"             //
    "    and needs out= there too.\n"                                                                     //
    "  stream (Stream, optional): A GPU stream to queue on, a Stream.cpu() of threads, or None.\n"        //
    "    A GPU call returns before the kernel finishes.\n\n"                                              //
    "Returns:\n"                                                                                          //
    "  Tensor: Symmetric angular-distance matrix with shape [count,count].\n"                             //
    "  Returns out when provided.\n\n"                                                                    //
    "Example:\n"                                                                                          //
    "  >>> gram = nk.angulars_symmetric(vectors)  # shape: [N,N]\n\n"                                     //
    "Signature:\n"                                                                                        //
    "  >>> def angulars_symmetric(vectors, /, *, dtype=None, out=None, workspace=None,\n"                 //
    "  ...                        rows_begin=None, rows_end=None, stream=None) -> Tensor: ...";

PyObject *api_angulars_symmetric( //
    PyObject *self, PyObject *const *args, Py_ssize_t const positional_args_count, PyObject *args_names_tuple) {
    nk_unused_(self);
    return api_symmetric_common(args, positional_args_count, args_names_tuple, &spec_angulars);
}

char const doc_euclideans_symmetric[] =                                                                  //
    "euclideans_symmetric(vectors, /, *, dtype=None, out=None, workspace=None, rows_begin=None,\n"       //
    "rows_end=None, stream=None) -> Tensor\n\n"                                                          //
    "Compute the symmetric all-pairs Euclidean-distance matrix. Only the upper triangle of the output\n" //
    "is guaranteed to be initialized.\n\n"                                                               //
    "Args:\n"                                                                                            //
    "  vectors (array_like): Input matrix with shape [count,depth], or a CUDA or ROCm Tensor\n"          //
    "    from from_dlpack() to run on that GPU with its capabilities.\n"                                 //
    "  dtype (str, optional): Optional dtype override for kernel dispatch.\n"                            //
    "  out (Tensor, optional): C-contiguous output tensor with shape\n"                                  //
    "    [count,count] and matching output dtype. Required, on the same GPU, for GPU vectors.\n"         //
    "  workspace (buffer, optional): Writable contiguous scratch the call's device reaches, at\n"        //
    "    least `device.smallest_bytes` of `euclideans_symmetric_workspace(vectors)`. With it the call\n" //
    "    allocates nothing and, on a GPU, enqueues and returns; without it the call allocates\n"         //
    "    `device.fastest_bytes` itself, and on a GPU waits on the device to free it.\n"                  //
    "  rows_begin (int, optional): First row to compute, defaulting to 0.\n"                             //
    "  rows_end (int, optional): One-past-last row to compute, defaulting to count.\n"                   //
    "    Only the upper triangle overlapping with the specified row range is filled.\n"                  //
    "  capabilities (Capability, optional): A GPU mask, like nk.capabilities_enabled_metal(0),\n"        //
    "    runs on that GPU from memory it reaches, such as a Tensor.copy(capabilities=...),\n"            //
    "    and needs out= there too.\n"                                                                    //
    "  stream (Stream, optional): A GPU stream to queue on, a Stream.cpu() of threads, or None.\n"       //
    "    A GPU call returns before the kernel finishes.\n\n"                                             //
    "Returns:\n"                                                                                         //
    "  Tensor: Symmetric Euclidean-distance matrix with shape [count,count].\n"                          //
    "  Returns out when provided.\n\n"                                                                   //
    "Example:\n"                                                                                         //
    "  >>> gram = nk.euclideans_symmetric(vectors)  # shape: [N,N]\n\n"                                  //
    "Signature:\n"                                                                                       //
    "  >>> def euclideans_symmetric(vectors, /, *, dtype=None, out=None, workspace=None,\n"              //
    "  ...                          rows_begin=None, rows_end=None, stream=None) -> Tensor: ...";

PyObject *api_euclideans_symmetric( //
    PyObject *self, PyObject *const *args, Py_ssize_t const positional_args_count, PyObject *args_names_tuple) {
    nk_unused_(self);
    return api_symmetric_common(args, positional_args_count, args_names_tuple, &spec_euclideans);
}

char const doc_dots_symmetric_workspace[] =                                                         //
    "dots_symmetric_workspace(vectors, /, *, dtype=None, rows_begin=None, rows_end=None,\n"         //
    "capabilities=None, stream=None) -> Workspace\n\n"                                              //
    "The workspace= that dots_symmetric(vectors) takes for the same rows, reading only the shape\n" //
    "and dtype of vectors. Its device or capabilities= picks the mask, as in dots_symmetric().\n"   //
    "Every CPU kernel reports a Workspace of zeros.\n\n"                                            //
    "Signature:\n"                                                                                  //
    "  >>> def dots_symmetric_workspace(vectors, /, *, dtype=None, rows_begin=None,\n"              //
    "  ...                              rows_end=None, capabilities=None,\n"                        //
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
