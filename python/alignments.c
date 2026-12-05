/**
 *  @file python/alignments.c
 *  @author Ash Vardanian
 *  @date November 30, 2026
 *  @brief Python bindings for alignments, dynamic time warping and superpositions of chains.
 */
#include "alignments.h"
#include "tensor.h"

/** Acquires @p object as a @b [rows,columns] f64 or f32 buffer with contiguous rows and a
 *  nonnegative row stride, or sets a Python error. The @p backing outlives the buffer. */
static int alignments_matrix_buffer(PyObject *object, Py_ssize_t columns_required, char const *name, Py_buffer *buffer,
                                    nk_dtype_t *dtype, nk_buffer_backing_t *backing) {
    if (!nk_get_buffer(object, buffer, PyBUF_STRIDES | PyBUF_FORMAT, backing)) {
        PyErr_Format(PyExc_TypeError, "%s must support buffer protocol or __array_interface__", name);
        return 0;
    }
    *dtype = resolve_nk_dtype_in_py_buffer(buffer);
    if (buffer->ndim != 2 || (columns_required && buffer->shape[1] != columns_required))
        PyErr_Format(PyExc_ValueError, "%s must be a matrix of %s columns", name, columns_required ? "3" : "any");
    else if (*dtype != nk_f64_k && *dtype != nk_f32_k)
        PyErr_Format(PyExc_TypeError, "%s must hold float64 or float32, not '%s'", name, buffer->format);
    else if (buffer->shape[1] > 1 && buffer->strides[1] != (Py_ssize_t)nk_dtype_bytes_per_value(*dtype))
        PyErr_Format(PyExc_ValueError, "%s must have contiguous rows", name);
    else if (buffer->shape[0] > 1 && buffer->strides[0] < 0)
        PyErr_Format(PyExc_ValueError, "%s must have a nonnegative row stride", name);
    else if (columns_required && buffer->shape[0] > 1 && buffer->strides[0] != 3 * buffer->strides[1])
        PyErr_Format(PyExc_ValueError, "%s must be C-contiguous", name);
    else return 1;
    PyBuffer_Release(buffer);
    return 0;
}

/** Runs @c alignment or @c warping over one matrix and returns @b (path,result) . */
static PyObject *alignments_program_common(PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames,
                                           nk_kernel_kind_t kind) {
    char const *name = nk_kernel_name(kind);
    if (nargs != 1) {
        PyErr_Format(PyExc_TypeError, "%s() requires exactly 1 positional argument", name);
        return NULL;
    }
    nk_f64_t gap_open = 0, gap_extend = 0;
    nk_capability_t capabilities = nk_cap_cpus_k;
    nk_stream_t stream = NULL;
    Py_ssize_t const nkw = kwnames ? PyTuple_Size(kwnames) : 0;
    for (Py_ssize_t i = 0; i < nkw; i++) {
        PyObject *key = PyTuple_GetItem(kwnames, i);
        if (kind == nk_kernel_alignment_k && PyUnicode_CompareWithASCIIString(key, "gap_open") == 0) {
            gap_open = PyFloat_AsDouble(args[nargs + i]);
            if (PyErr_Occurred()) return NULL;
        }
        else if (kind == nk_kernel_alignment_k && PyUnicode_CompareWithASCIIString(key, "gap_extend") == 0) {
            gap_extend = PyFloat_AsDouble(args[nargs + i]);
            if (PyErr_Occurred()) return NULL;
        }
        else if (!parse_dispatch_keyword(key, args[nargs + i], &capabilities, &stream)) return NULL;
    }
    Py_buffer matrix;
    nk_dtype_t dtype;
    nk_buffer_backing_t backing;
    if (!alignments_matrix_buffer(args[0], 0, "matrix", &matrix, &dtype, &backing)) return NULL;
    nk_size_t const rows = (nk_size_t)matrix.shape[0], columns = (nk_size_t)matrix.shape[1];
    nk_size_t const stride = rows > 1 ? (nk_size_t)matrix.strides[0] : columns * nk_dtype_bytes_per_value(dtype);
    PyObject *returned = NULL, *score = NULL;
    Tensor *path = NULL;
    void *workspace = NULL;
    nk_u32_t *pairs = NULL;
    nk_kernel_punned_t kernel = NULL, workspace_kernel = NULL;
    nk_capability_t capability = 0;
    nk_find_kernel_punned(kind, dtype, capabilities, &kernel, &capability);
    nk_find_kernel_punned(nk_kernel_alignment_workspace_k, dtype, capabilities, &workspace_kernel, &capability);
    if (!kernel || !workspace_kernel) {
        PyErr_Format(PyExc_LookupError, "No %s kernel for dtype '%s'", name, nk_dtype_to_pybuffer_typestr(dtype));
        goto cleanup;
    }
    nk_workspace_t record;
    if (!check_status(((nk_alignment_workspace_punned_t)workspace_kernel)(rows, columns, &record, stream)))
        goto cleanup;
    workspace = PyMem_Malloc(record.fastest_bytes + nk_default_alignment_k);
    pairs = PyMem_Malloc(2 * (rows + columns + 1) * sizeof(nk_u32_t));
    if (!workspace || !pairs) {
        PyErr_NoMemory();
        goto cleanup;
    }
    char *aligned = (char *)workspace +
                    (nk_default_alignment_k - (uintptr_t)workspace % nk_default_alignment_k) % nk_default_alignment_k;
    nk_u32_t *path_rows = pairs, *path_columns = pairs + rows + columns + 1;
    nk_size_t count = 0;
    nk_f64_t result = 0;
    nk_status_t status;
    PyThreadState *save = PyEval_SaveThread();
    if (kind == nk_kernel_alignment_k)
        status = ((nk_alignment_punned_t)kernel)(matrix.buf, rows, columns, stride, NULL, NULL, gap_open, gap_extend,
                                                 path_rows, path_columns, rows + columns, &count, &result, aligned,
                                                 record.fastest_bytes, stream);
    else
        status = ((nk_warping_punned_t)kernel)(matrix.buf, rows, columns, stride, NULL, NULL, path_rows, path_columns,
                                               rows + columns, &count, &result, aligned, record.fastest_bytes, stream);
    PyEval_RestoreThread(save);
    if (!check_status(status)) goto cleanup;
    Py_ssize_t const shape[2] = {(Py_ssize_t)count, 2};
    path = Tensor_new(nk_u32_k, 2, shape);
    if (!path) goto cleanup;
    nk_u32_t *path_pairs = (nk_u32_t *)path->data;
    for (nk_size_t index = 0; index != count; ++index)
        path_pairs[2 * index] = path_rows[index], path_pairs[2 * index + 1] = path_columns[index];
    score = PyFloat_FromDouble(result);
    if (score) returned = PyTuple_Pack(2, (PyObject *)path, score);

cleanup:
    PyMem_Free(workspace);
    PyMem_Free(pairs);
    Py_XDECREF(score);
    Py_XDECREF((PyObject *)path);
    PyBuffer_Release(&matrix);
    return returned;
}

char const doc_alignment[] =                                                                 //
    "alignment(similarities, /, *, gap_open=0.0, gap_extend=0.0, capabilities=None)\n"       //
    "    -> tuple[Tensor, float]\n\n"                                                        //
    "Semiglobal alignment of a similarity matrix with affine gaps, by Gotoh's states.\n\n"   //
    "Leading and trailing gaps are free, so the score is the best cell of the last row or\n" //
    "column, or zero. Ties prefer the diagonal, then the row gap, then the column gap.\n\n"  //
    "Args:\n"                                                                                //
    "  similarities (array_like): The [rows,columns] float64 or float32 scores.\n"           //
    "  gap_open (float, optional): The cost of a gap's first step.\n"                        //
    "  gap_extend (float, optional): The cost of each further step of a gap.\n\n"            //
    "Returns:\n"                                                                             //
    "  tuple: The [matches,2] uint32 matched (row, column) pairs and the score.\n\n"         //
    "Signature:\n"                                                                           //
    "  >>> def alignment(similarities, /, *, gap_open=0.0, gap_extend=0.0)\n"                //
    "  ...     -> tuple[Tensor, float]: ...";

PyObject *api_alignment(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    nk_unused_(self);
    return alignments_program_common(args, nargs, kwnames, nk_kernel_alignment_k);
}

char const doc_warping[] =                                                       //
    "warping(costs, /, *, capabilities=None) -> tuple[Tensor, float]\n\n"        //
    "Dynamic time warping of a cost matrix, anchored at both corners.\n\n"       //
    "Args:\n"                                                                    //
    "  costs (array_like): The [rows,columns] float64 or float32 costs.\n\n"     //
    "Returns:\n"                                                                 //
    "  tuple: The [cells,2] uint32 (row, column) warping path and its cost.\n\n" //
    "Signature:\n"                                                               //
    "  >>> def warping(costs, /) -> tuple[Tensor, float]: ...";

PyObject *api_warping(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    nk_unused_(self);
    return alignments_program_common(args, nargs, kwnames, nk_kernel_warping_k);
}

char const doc_superposition[] =                                                                      //
    "superposition(a, b, path, /, *, capabilities=None) -> tuple[Tensor, Tensor, float]\n\n"          //
    "The proper rotation and translation taking the paired points of a onto b, b ~ R a + t.\n\n"      //
    "Args:\n"                                                                                         //
    "  a (array_like): The [a_count,3] moving points, float64 or float32.\n"                          //
    "  b (array_like): The [b_count,3] target points, of the same dtype.\n"                           //
    "  path (array_like): The [pairs,2] uint32 index pairs into a and b, like alignment() gives.\n\n" //
    "Returns:\n"                                                                                      //
    "  tuple: The [3,3] float64 rotation, the [3] translation and the RMSD.\n\n"                      //
    "Signature:\n"                                                                                    //
    "  >>> def superposition(a, b, path, /) -> tuple[Tensor, Tensor, float]: ...";

PyObject *api_superposition(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    nk_unused_(self);
    if (nargs != 3) {
        PyErr_SetString(PyExc_TypeError, "superposition() requires exactly 3 positional arguments: a, b, path");
        return NULL;
    }
    nk_capability_t capabilities = nk_cap_cpus_k;
    nk_stream_t stream = NULL;
    Py_ssize_t const nkw = kwnames ? PyTuple_Size(kwnames) : 0;
    for (Py_ssize_t i = 0; i < nkw; i++)
        if (!parse_dispatch_keyword(PyTuple_GetItem(kwnames, i), args[nargs + i], &capabilities, &stream)) return NULL;
    Py_buffer a, b, path;
    nk_dtype_t a_dtype, b_dtype;
    nk_buffer_backing_t a_backing, b_backing, path_backing;
    if (!alignments_matrix_buffer(args[0], 3, "a", &a, &a_dtype, &a_backing)) return NULL;
    if (!alignments_matrix_buffer(args[1], 3, "b", &b, &b_dtype, &b_backing)) {
        PyBuffer_Release(&a);
        return NULL;
    }
    path.obj = NULL;
    PyObject *returned = NULL, *deviation = NULL;
    Tensor *rotation = NULL, *translation = NULL;
    nk_u32_t *pairs = NULL;
    if (a_dtype != b_dtype) {
        PyErr_SetString(PyExc_TypeError, "a and b must share a dtype");
        goto cleanup;
    }
    if (!nk_get_buffer(args[2], &path, PyBUF_STRIDES | PyBUF_FORMAT, &path_backing)) {
        path.obj = NULL;
        PyErr_SetString(PyExc_TypeError, "path must support buffer protocol or __array_interface__");
        goto cleanup;
    }
    if (path.ndim != 2 || path.shape[1] != 2 || resolve_nk_dtype_in_py_buffer(&path) != nk_u32_k) {
        PyErr_SetString(PyExc_ValueError, "path must be a [pairs,2] uint32 matrix");
        goto cleanup;
    }
    nk_size_t const count = (nk_size_t)path.shape[0];
    pairs = PyMem_Malloc((2 * count + 1) * sizeof(nk_u32_t));
    if (!pairs) {
        PyErr_NoMemory();
        goto cleanup;
    }
    for (nk_size_t index = 0; index != count; ++index) {
        char const *row = (char const *)path.buf + index * path.strides[0];
        pairs[index] = *(nk_u32_t const *)row, pairs[count + index] = *(nk_u32_t const *)(row + path.strides[1]);
    }
    nk_kernel_punned_t kernel = NULL;
    nk_capability_t capability = 0;
    nk_find_kernel_punned(nk_kernel_superposition_k, a_dtype, capabilities, &kernel, &capability);
    if (!kernel) {
        PyErr_Format(PyExc_LookupError, "No superposition kernel for dtype '%s'",
                     nk_dtype_to_pybuffer_typestr(a_dtype));
        goto cleanup;
    }
    Py_ssize_t const rotation_shape[2] = {3, 3}, translation_shape[1] = {3};
    rotation = Tensor_new(nk_f64_k, 2, rotation_shape);
    translation = Tensor_new(nk_f64_k, 1, translation_shape);
    if (!rotation || !translation) goto cleanup;
    nk_f64_t rmsd = 0;
    nk_status_t const status = ((nk_superposition_punned_t)kernel)(a.buf, (nk_size_t)a.shape[0], b.buf,
                                                                   (nk_size_t)b.shape[0], pairs, pairs + count, count,
                                                                   rotation->data, translation->data, &rmsd, stream);
    if (check_status(status) && (deviation = PyFloat_FromDouble(rmsd)))
        returned = PyTuple_Pack(3, (PyObject *)rotation, (PyObject *)translation, deviation);

cleanup:
    PyMem_Free(pairs);
    Py_XDECREF(deviation);
    Py_XDECREF((PyObject *)rotation);
    Py_XDECREF((PyObject *)translation);
    if (path.obj) PyBuffer_Release(&path);
    PyBuffer_Release(&a);
    PyBuffer_Release(&b);
    return returned;
}
