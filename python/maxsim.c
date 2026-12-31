/**
 *  @file python/maxsim.c
 *  @author Ash Vardanian
 *  @date March 9, 2026
 *  @brief MaxSim late-interaction operations for NumKong Python bindings.
 *
 *  This module owns:
 *  - @c MaxSimPackedMatrix: the opaque pre-packed matrix for MaxSim scoring, which packs a matrix
 *    as it is made and again in @c assign.
 *  - @c maxsim_packed: scores two packed matrices.
 */
#include "maxsim.h" // `MaxSimPackedMatrixType`
#include "tensor.h" // `PackedBuffer`, `validate_packed_dimensions`

#include "numkong/maxsim.h" // `nk_maxsim_output_dtype`

static PyObject *MaxSimPackedMatrix_repr(PyObject *self) {
    PackedBuffer *mm = (PackedBuffer *)self;
    return PyUnicode_FromFormat("<MaxSimPackedMatrix dtype='%s' nbytes=%zu>", nk_dtype_python_name(mm->dtype),
                                (size_t)mm->bytes);
}

static int maxsim_packed_shape(PackedBuffer const *mm, nk_capability_t capabilities, nk_stream_t stream,
                               nk_size_t *vectors, nk_size_t *depth) {
    nk_dots_packed_shape_punned_t shape_fn = NULL;
    nk_capability_t cap = 0;
    if (!check_status(nk_find_kernel_punned(nk_kernel_maxsim_packed_shape_k, mm->dtype, capabilities,
                                            (nk_kernel_punned_t *)&shape_fn, &cap)))
        return 0;
    return check_status(shape_fn(PackedBuffer_data(mm), vectors, depth, stream));
}

static PyObject *MaxSimPackedMatrix_get_shape(PyObject *self, void *closure) {
    nk_unused_(closure);
    nk_size_t shape[2];
    if (!maxsim_packed_shape((PackedBuffer *)self, nk_cap_cpus_k, NULL, &shape[0], &shape[1])) return NULL;
    return named_sizes(MaxSimPackedShapeType, shape);
}

static PyGetSetDef MaxSimPackedMatrix_getset[] = {
    {"shape", MaxSimPackedMatrix_get_shape, NULL,
     "MaxSimPackedShape (vectors, depth) read from the packed buffer header.", NULL},
    {"dtype", PackedBuffer_get_dtype, NULL, "Data type of the packed vectors", NULL},
    {"nbytes", PackedBuffer_get_nbytes, NULL, "Size of the packed buffer in bytes", NULL},
    {NULL, NULL, NULL, NULL, NULL},
};

static PyObject *MaxSimPackedMatrix_pack_size(PyObject *cls, PyObject *const *args, Py_ssize_t nargs,
                                              PyObject *kwnames) {
    nk_unused_(cls);

    PyObject *vector_count_obj = NULL, *depth_obj = NULL, *dtype_obj = NULL;
    nk_capability_t capabilities = nk_cap_cpus_k;
    Py_ssize_t nkw = kwnames ? PyTuple_Size(kwnames) : 0;
    Py_ssize_t total = nargs + nkw;

    if (nargs < 2 || total > 4 || nargs > 3) {
        PyErr_SetString(PyExc_TypeError, "pack_size(vectors, depth, /, dtype, *, capabilities=None)");
        return NULL;
    }

    vector_count_obj = args[0];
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

    nk_stream_or_threads_t stream = {NULL, 0};
    if (!check_cpu_dispatch(capabilities, &stream)) return NULL;
    if (!dtype_obj) {
        PyErr_SetString(PyExc_TypeError, "pack_size() requires 'dtype' argument");
        return NULL;
    }

    nk_size_t vectors = (nk_size_t)PyLong_AsSize_t(vector_count_obj);
    if (vectors == (nk_size_t)-1 && PyErr_Occurred()) return NULL;
    nk_size_t depth = (nk_size_t)PyLong_AsSize_t(depth_obj);
    if (depth == (nk_size_t)-1 && PyErr_Occurred()) return NULL;

    nk_dtype_t dtype = nk_py_dtype_from_object(dtype_obj);
    if (dtype == nk_dtype_unknown_k) return NULL;
    Py_ssize_t const depth_shape[1] = {(Py_ssize_t)depth};
    if (!validate_packed_dimensions(dtype, 1, depth_shape)) return NULL;

    nk_dots_pack_size_punned_t size_fn = NULL;
    nk_capability_t cap = nk_cap_serial_k;
    if (!check_status(nk_find_kernel_punned(nk_kernel_maxsim_pack_size_k, dtype, capabilities,
                                            (nk_kernel_punned_t *)&size_fn, &cap)))
        return NULL;

    nk_workspace_t workspace;
    if (!check_status(size_fn(vectors, depth, &workspace))) return NULL;
    return PyLong_FromSize_t(workspace.device.fastest_bytes);
}

static PyObject *MaxSimPackedMatrix_pack(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames);

static PyObject *MaxSimPackedMatrix_tp_new(PyTypeObject *type, PyObject *args, PyObject *kwds) {
    return new_through_fastcall(MaxSimPackedMatrix_pack, type, args, kwds);
}

static char const doc_MaxSimPackedMatrix[] =                                  //
    "Pack a 2D matrix for MaxSim late-interaction scoring.\n\n"               //
    "Args:\n"                                                                 //
    "  b (array_like): Source matrix with shape [vectors,depth] and\n"        //
    "    contiguous rows. Packing fuses no transposition: transpose a\n"      //
    "    depth-major matrix into a contiguous copy first.\n"                  //
    "  dtype (str, optional): Packing dtype. Default: inferred from input.\n" //
    "    Supported values: 'bf16', 'f16', 'f32'.\n\n"                         //
    "Returns:\n"                                                              //
    "  MaxSimPackedMatrix: Opaque packed matrix for maxsim_packed().\n\n"     //
    "Signature:\n"                                                            //
    "  >>> def __new__(cls, b, /, dtype=None) -> MaxSimPackedMatrix: ...";

static char const doc_MaxSimPackedMatrix_assign[] =                                                  //
    "Pack another matrix of the pack's dtype into the memory the pack holds, which must fit it.\n\n" //
    "Signature:\n"                                                                                   //
    "  >>> def assign(self, b, /) -> None: ...";

static PyMethodDef MaxSimPackedMatrix_methods[] = {
    {"pack_size", (PyCFunction)MaxSimPackedMatrix_pack_size, METH_CLASS | METH_FASTCALL | METH_KEYWORDS,
     "Return packed buffer size in bytes for given dimensions and dtype."},
    {"assign", (PyCFunction)MaxSimPackedMatrix_pack, METH_FASTCALL | METH_KEYWORDS, doc_MaxSimPackedMatrix_assign},
    {NULL, NULL, 0, NULL},
};

PyTypeObject *MaxSimPackedMatrixType;

static PyType_Slot MaxSimPackedMatrix_slots[] = {
    {Py_tp_doc, (void *)doc_MaxSimPackedMatrix},
    {Py_tp_new, (void *)MaxSimPackedMatrix_tp_new},
    {Py_tp_dealloc, (void *)PackedBuffer_dealloc},
    {Py_tp_getset, MaxSimPackedMatrix_getset},
    {Py_tp_methods, MaxSimPackedMatrix_methods},
    {Py_tp_repr, (void *)MaxSimPackedMatrix_repr},
    {0, NULL},
};

PyType_Spec MaxSimPackedMatrix_spec = {
    .name = "numkong.MaxSimPackedMatrix",
    .basicsize = sizeof(PackedBuffer),
    .itemsize = sizeof(nk_byte_t),
    .flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_IMMUTABLETYPE,
    .slots = MaxSimPackedMatrix_slots,
};

/** Packs a matrix into a new MaxSimPackedMatrix, when @p self is the type, or again into the pack
 *  @p self is, which keeps its dtype. */
static PyObject *MaxSimPackedMatrix_pack(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    PackedBuffer *const into = PyType_Check(self) ? NULL : (PackedBuffer *)self;
    PyObject *b_obj = NULL;
    PyObject *dtype_obj = NULL;
    nk_capability_t capabilities = nk_cap_cpus_k;
    nk_stream_or_threads_t stream = {NULL, 0};

    Py_ssize_t nkw = kwnames ? PyTuple_Size(kwnames) : 0;

    if (nargs < 1 || nargs > (into ? 1 : 2)) {
        PyErr_SetString(PyExc_TypeError, into ? "packing into a pack takes 1 positional argument: b"
                                              : "packing takes 1-2 positional arguments: b, dtype");
        return NULL;
    }

    b_obj = args[0];

    for (Py_ssize_t i = 0; i < nkw; i++) {
        PyObject *name = PyTuple_GetItem(kwnames, i);
        if (!into && PyUnicode_CompareWithASCIIString(name, "dtype") == 0) {
            if (nargs >= 2) {
                PyErr_SetString(PyExc_TypeError, "got multiple values for argument 'dtype'");
                return NULL;
            }
            dtype_obj = args[nargs + i];
        }
        else if (!parse_dispatch_keyword(name, args[nargs + i], &capabilities, &stream)) return NULL;
    }
    if (!check_cpu_dispatch(capabilities, &stream)) return NULL;
    if (nargs >= 2) dtype_obj = args[1];
    if (dtype_obj == Py_None) dtype_obj = NULL;

    nk_dtype_t target_dtype = into ? into->dtype : dtype_obj ? nk_py_dtype_from_object(dtype_obj) : nk_dtype_unknown_k;
    if (dtype_obj && target_dtype == nk_dtype_unknown_k) return NULL;

    if (target_dtype != nk_dtype_unknown_k && nk_maxsim_output_dtype(target_dtype) == nk_dtype_unknown_k) {
        PyErr_Format(PyExc_ValueError, "Unsupported maxsim dtype '%s'", nk_dtype_to_pybuffer_typestr(target_dtype));
        return NULL;
    }

    PackedBuffer *packed = NULL;
    Py_buffer b_buffer;
    nk_buffer_backing_t b_backing;
    if (!nk_py_buffer_from_object(b_obj, PyBUF_RECORDS_RO, 0, &b_buffer, &b_backing)) {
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
    if (target_dtype == nk_dtype_unknown_k) {
        target_dtype = src_dtype;
        if (nk_maxsim_output_dtype(target_dtype) == nk_dtype_unknown_k) {
            PyErr_Format(PyExc_ValueError, "Unsupported maxsim dtype '%s' inferred from input",
                         nk_dtype_to_pybuffer_typestr(target_dtype));
            goto cleanup;
        }
    }

    if (b_buffer.strides[0] < 0 || b_buffer.strides[1] < 0) {
        PyErr_SetString(PyExc_ValueError, "maxsim packing does not support negative strides");
        goto cleanup;
    }

    nk_size_t vectors = (nk_size_t)b_buffer.shape[0];
    nk_size_t depth = (nk_size_t)b_buffer.shape[1];
    nk_size_t row_stride = (nk_size_t)b_buffer.strides[0];
    nk_size_t col_stride = (nk_size_t)b_buffer.strides[1];

    if (src_dtype != target_dtype) {
        PyErr_Format(PyExc_TypeError, "Input dtype '%s' does not match target dtype '%s'. Cast the input first.",
                     nk_dtype_to_pybuffer_typestr(src_dtype), nk_dtype_to_pybuffer_typestr(target_dtype));
        goto cleanup;
    }
    if (col_stride != (nk_size_t)nk_dtype_bytes_per_value(target_dtype)) {
        PyErr_SetString(PyExc_ValueError, "Input matrix must be row-contiguous");
        goto cleanup;
    }

    nk_dots_pack_size_punned_t size_fn = NULL;
    nk_capability_t cap = nk_cap_serial_k;
    if (!check_status(nk_find_kernel_punned(nk_kernel_maxsim_pack_size_k, target_dtype, capabilities,
                                            (nk_kernel_punned_t *)&size_fn, &cap)))
        goto cleanup;
    nk_workspace_t workspace;
    if (!check_status(size_fn(vectors, depth, &workspace))) goto cleanup;

    nk_maxsim_pack_punned_t pack_fn = NULL;
    cap = nk_cap_serial_k;
    if (!check_status(nk_find_kernel_punned(nk_kernel_maxsim_pack_k, target_dtype, capabilities,
                                            (nk_kernel_punned_t *)&pack_fn, &cap)))
        goto cleanup;

    if (!check_pack_capability(nk_kernel_maxsim_pack_k, target_dtype, nk_cap_cpus_k, capabilities)) goto cleanup;

    packed = into ? PackedBuffer_refill(into, workspace.device.fastest_bytes)
                  : PackedBuffer_new(MaxSimPackedMatrixType, target_dtype, workspace.device.fastest_bytes, NULL);
    if (!packed) goto cleanup;

    PyThreadState *save = PyEval_SaveThread();
    nk_status_t const status = pack_fn(b_buffer.buf, vectors, depth, row_stride, PackedBuffer_data(packed),
                                       stream.handle);
    PyEval_RestoreThread(save);
    if (check_status(status)) packed->bytes = workspace.device.fastest_bytes;
    else Py_CLEAR(packed);

cleanup:
    PyBuffer_Release(&b_buffer);
    return packing_result((PyObject *)packed, into != NULL);
}

char const doc_maxsim_packed[] =                                                                    //
    "maxsim_packed(queries, documents, /, *, stream=None) -> float\n\n"                             //
    "Compute MaxSim late-interaction score between two packed matrices.\n\n"                        //
    "Args:\n"                                                                                       //
    "  queries (MaxSimPackedMatrix): Packed query vectors.\n"                                       //
    "  documents (MaxSimPackedMatrix): Packed document vectors.\n"                                  //
    "  stream (Stream, optional): A Stream.cpu(), which runs on one thread whatever its count.\n\n" //
    "Returns:\n"                                                                                    //
    "  float: Sum of per-query minimum angular distances.\n\n"                                      //
    "Signature:\n"                                                                                  //
    "  >>> def maxsim_packed(queries, documents, /, *, stream=None) -> float: ...";

static PyObject *maxsim_result_to_py_number(                                      //
    nk_maxsim_packed_punned_t kernel, nk_stream_t stream, nk_dtype_t input_dtype, //
    void const *queries, void const *documents) {

    nk_dtype_t out_dtype = nk_kernel_output_dtype(nk_kernel_maxsim_packed_k, input_dtype);
    if (out_dtype != nk_f64_k && out_dtype != nk_f32_k) {
        PyErr_Format(PyExc_ValueError, "Unsupported maxsim_packed output dtype '%s' for '%s'",
                     nk_dtype_to_pybuffer_typestr(out_dtype), nk_dtype_to_pybuffer_typestr(input_dtype));
        return NULL;
    }

    nk_scalar_buffer_t result = {0};
    PyThreadState *save = PyEval_SaveThread();
    nk_status_t const status = kernel(queries, documents, &result, stream);
    PyEval_RestoreThread(save);
    if (!check_status(status)) return NULL;

    return nk_scalar_buffer_to_py_number(&result, out_dtype);
}

PyObject *api_maxsim_packed(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    nk_unused_(self);

    if (nargs != 2) {
        PyErr_SetString(PyExc_TypeError, "maxsim_packed() requires exactly 2 positional arguments: queries, documents");
        return NULL;
    }

    if (!PyObject_TypeCheck(args[0], MaxSimPackedMatrixType)) {
        PyErr_SetString(PyExc_TypeError, "queries must be a MaxSimPackedMatrix");
        return NULL;
    }
    if (!PyObject_TypeCheck(args[1], MaxSimPackedMatrixType)) {
        PyErr_SetString(PyExc_TypeError, "documents must be a MaxSimPackedMatrix");
        return NULL;
    }

    PackedBuffer *queries = (PackedBuffer *)args[0];
    PackedBuffer *documents = (PackedBuffer *)args[1];
    nk_capability_t capabilities = nk_cap_cpus_k;
    nk_stream_or_threads_t stream = {NULL, 0};
    Py_ssize_t const kwnames_count = kwnames ? PyTuple_Size(kwnames) : 0;
    for (Py_ssize_t i = 0; i < kwnames_count; ++i)
        if (!parse_dispatch_keyword(PyTuple_GetItem(kwnames, i), args[nargs + i], &capabilities, &stream)) return NULL;
    if (!check_cpu_dispatch(capabilities, &stream)) return NULL;

    if (queries->dtype != documents->dtype) {
        PyErr_Format(PyExc_TypeError, "dtype mismatch: queries is '%s' but documents is '%s'",
                     nk_dtype_to_pybuffer_typestr(queries->dtype), nk_dtype_to_pybuffer_typestr(documents->dtype));
        return NULL;
    }
    nk_maxsim_packed_punned_t kernel = NULL;
    nk_capability_t cap = nk_cap_serial_k;
    if (!check_status(nk_find_kernel_punned(nk_kernel_maxsim_packed_k, queries->dtype, capabilities,
                                            (nk_kernel_punned_t *)&kernel, &cap)))
        return NULL;
    if (!check_pack_capability(nk_kernel_maxsim_pack_k, queries->dtype, nk_cap_cpus_k, capabilities)) return NULL;

    return maxsim_result_to_py_number(kernel, stream.handle, queries->dtype, PackedBuffer_data(queries),
                                      PackedBuffer_data(documents));
}
