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
                                    nk_dtype_t *dtype, nk_buffer_backing_t *backing, int on_gpu) {
    if (!nk_get_device_buffer(object, buffer, PyBUF_STRIDES | PyBUF_FORMAT, backing, on_gpu)) {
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

/** Acquires @p object as a C-contiguous buffer of at least @p values @p dtype values, writable when
 *  @p writable, returning how many it holds, or -1 with a Python error. */
static Py_ssize_t alignments_vector_buffer(PyObject *object, nk_dtype_t dtype, Py_ssize_t values, char const *name,
                                           int writable, Py_buffer *buffer, nk_buffer_backing_t *backing, int on_gpu) {
    int const flags = PyBUF_STRIDES | PyBUF_FORMAT | (writable ? PyBUF_WRITABLE : 0);
    if (!nk_get_device_buffer(object, buffer, flags, backing, on_gpu)) return buffer->obj = NULL, -1;
    Py_ssize_t const held = buffer->len / (Py_ssize_t)nk_dtype_bytes_per_value(dtype);
    if (resolve_nk_dtype_in_py_buffer(buffer) == dtype && PyBuffer_IsContiguous(buffer, 'C') && held >= values)
        return held;
    PyErr_Format(PyExc_ValueError, "%s must be a C-contiguous '%s' buffer of at least %zd values", name,
                 nk_dtype_python_name(dtype), values);
    PyBuffer_Release(buffer);
    return -1;
}

/** Borrows the @p count items of the tuple @p object into @p items, or raises naming @p name. */
static int alignments_tuple_items(PyObject *object, Py_ssize_t count, PyObject **items, char const *name) {
    if (!PyTuple_Check(object) || PyTuple_Size(object) != count) {
        PyErr_Format(PyExc_TypeError, "%s must be a tuple of %zd items", name, count);
        return 0;
    }
    for (Py_ssize_t i = 0; i != count; ++i) items[i] = PyTuple_GetItem(object, i);
    return 1;
}

/** Runs @c alignment or @c warping over one matrix and returns @b (path,result), or the four
 *  buffers of out=, which the kernel fills as C lays them out. */
static PyObject *alignments_program_common(PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames,
                                           nk_kernel_kind_t kind) {
    char const *name = nk_kernel_name(kind);
    if (nargs != 1) {
        PyErr_Format(PyExc_TypeError, "%s() requires exactly 1 positional argument", name);
        return NULL;
    }
    nk_f64_t gap_open = 0, gap_extend = 0;
    PyObject *out_object = NULL, *workspace_object = NULL, *outputs[4] = {NULL, NULL, NULL, NULL};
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
        else if (PyUnicode_CompareWithASCIIString(key, "out") == 0) {
            if (args[nargs + i] != Py_None) out_object = args[nargs + i];
        }
        else if (PyUnicode_CompareWithASCIIString(key, "workspace") == 0) {
            if (args[nargs + i] != Py_None) workspace_object = args[nargs + i];
        }
        else if (!parse_dispatch_keyword(key, args[nargs + i], &capabilities, &stream)) return NULL;
    }
    if (out_object && !alignments_tuple_items(out_object, 4, outputs, "out")) return NULL;
    PyObject *const operands[] = {args[0], outputs[1], outputs[2], outputs[3], workspace_object};
    int const on_gpu = dispatch_device(operands, 5, outputs[0], name, &capabilities);
    if (on_gpu < 0) return NULL;
    Py_buffer matrix, workspace_view, views[4];
    nk_dtype_t dtype;
    nk_buffer_backing_t backing, workspace_backing, backings[4];
    if (!alignments_matrix_buffer(args[0], 0, "matrix", &matrix, &dtype, &backing, on_gpu)) return NULL;
    workspace_view.obj = views[0].obj = views[1].obj = views[2].obj = views[3].obj = NULL;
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
    char *aligned = NULL;
    nk_size_t workspace_bytes = record.fastest_bytes + nk_default_alignment_k - 1;
    if (workspace_object) {
        Py_ssize_t const held = alignments_vector_buffer(workspace_object, nk_u8_k, (Py_ssize_t)record.smallest_bytes,
                                                         "workspace", 1, &workspace_view, &workspace_backing, on_gpu);
        if (held < 0) goto cleanup;
        aligned = workspace_view.buf, workspace_bytes = (nk_size_t)held;
    }
    else if (on_gpu) {
        PyErr_Format(PyExc_ValueError, "%s on a GPU needs workspace=, as alignment_workspace() sizes it", name);
        goto cleanup;
    }
    else {
        workspace = PyMem_Malloc(workspace_bytes);
        if (!workspace) {
            PyErr_NoMemory();
            goto cleanup;
        }
        aligned = workspace;
    }
    nk_size_t const padding =
        (nk_default_alignment_k - (uintptr_t)aligned % nk_default_alignment_k) % nk_default_alignment_k;
    if (workspace_bytes < padding + record.smallest_bytes) {
        PyErr_Format(PyExc_ValueError, "workspace must span %zu bytes past its alignment padding of %zu",
                     (size_t)record.smallest_bytes, (size_t)padding);
        goto cleanup;
    }
    aligned += padding, workspace_bytes -= padding;
    nk_u32_t *path_rows, *path_columns;
    nk_size_t capacity = rows + columns, count = 0, *count_pointer = &count;
    nk_f64_t result = 0, *result_pointer = &result;
    if (out_object) {
        nk_dtype_t const dtypes[4] = {nk_u32_k, nk_u32_k, nk_u64_k, nk_f64_k};
        char const *names[4] = {"path_rows", "path_columns", "count", "score"};
        for (int i = 0; i != 4; ++i) {
            Py_ssize_t const held = alignments_vector_buffer(outputs[i], dtypes[i], i < 2 ? (Py_ssize_t)capacity : 1,
                                                             names[i], 1, views + i, backings + i, on_gpu);
            if (held < 0) goto cleanup;
            if (i < 2 && (nk_size_t)held < capacity) capacity = (nk_size_t)held;
        }
        path_rows = views[0].buf, path_columns = views[1].buf;
        count_pointer = views[2].buf, result_pointer = views[3].buf;
    }
    else {
        pairs = PyMem_Malloc(2 * (capacity + 1) * sizeof(nk_u32_t));
        if (!pairs) {
            PyErr_NoMemory();
            goto cleanup;
        }
        path_rows = pairs, path_columns = pairs + capacity + 1;
    }
    nk_status_t status;
    PyThreadState *save = PyEval_SaveThread();
    if (kind == nk_kernel_alignment_k)
        status = ((nk_alignment_punned_t)kernel)(matrix.buf, rows, columns, stride, NULL, NULL, gap_open, gap_extend,
                                                 path_rows, path_columns, capacity, count_pointer, result_pointer,
                                                 aligned, workspace_bytes, stream);
    else
        status = ((nk_warping_punned_t)kernel)(matrix.buf, rows, columns, stride, NULL, NULL, path_rows, path_columns,
                                               capacity, count_pointer, result_pointer, aligned, workspace_bytes,
                                               stream);
    PyEval_RestoreThread(save);
    if (!check_status(status)) goto cleanup;
    if (out_object) {
        returned = Py_NewRef(out_object);
        goto cleanup;
    }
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
    for (int i = 0; i != 4; ++i) PyBuffer_Release(views + i);
    PyBuffer_Release(&workspace_view);
    PyBuffer_Release(&matrix);
    return returned;
}

char const doc_alignment[] =                                                                    //
    "alignment(similarities, /, *, gap_open=0.0, gap_extend=0.0, out=None, workspace=None,\n"  //
    "          capabilities=None, stream=None) -> tuple\n\n"                                    //
    "Semiglobal alignment of a similarity matrix with affine gaps, by Gotoh's states.\n\n"      //
    "Leading and trailing gaps are free, so the score is the best cell of the last row or\n"    //
    "column, or zero. Ties prefer the diagonal, then the row gap, then the column gap.\n\n"     //
    "Args:\n"                                                                                   //
    "  similarities (array_like): The [rows,columns] float64 or float32 scores.\n"              //
    "  gap_open (float, optional): The cost of a gap's first step.\n"                           //
    "  gap_extend (float, optional): The cost of each further step of a gap.\n"                 //
    "  out (tuple, optional): The uint32 path rows and path columns, each of at least\n"        //
    "    rows + columns values, a uint64 count and a float64 score, filled in place.\n"         //
    "  workspace (buffer, optional): Scratch of alignment_workspace() bytes.\n\n"               //
    "Returns:\n"                                                                                //
    "  tuple: The [matches,2] uint32 matched (row, column) pairs and the score, or out.\n\n"    //
    "On a GPU, out= and workspace= are required in memory the device reaches.\n\n"             //
    "Signature:\n"                                                                              //
    "  >>> def alignment(similarities, /, *, gap_open=0.0, gap_extend=0.0, out=None,\n"         //
    "  ...               workspace=None, capabilities=None, stream=None) -> tuple: ...";

PyObject *api_alignment(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    nk_unused_(self);
    return alignments_program_common(args, nargs, kwnames, nk_kernel_alignment_k);
}

char const doc_warping[] =                                                                    //
    "warping(costs, /, *, out=None, workspace=None, capabilities=None, stream=None) -> tuple\n\n" //
    "Dynamic time warping of a cost matrix, anchored at both corners.\n\n"                       //
    "Args:\n"                                                                                    //
    "  costs (array_like): The [rows,columns] float64 or float32 costs.\n"                       //
    "  out, workspace: As in alignment().\n\n"                                                   //
    "Returns:\n"                                                                                 //
    "  tuple: The [cells,2] uint32 (row, column) warping path and its cost, or out.\n\n"         //
    "Signature:\n"                                                                               //
    "  >>> def warping(costs, /, *, out=None, workspace=None, capabilities=None,\n"              //
    "  ...             stream=None) -> tuple: ...";

PyObject *api_warping(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    nk_unused_(self);
    return alignments_program_common(args, nargs, kwnames, nk_kernel_warping_k);
}

char const doc_superposition[] =                                                                      //
    "superposition(a, b, path, /, *, out=None, capabilities=None, stream=None) -> tuple\n\n"            //
    "The proper rotation and translation taking the paired points of a onto b, b ~ R a + t.\n\n"      //
    "Args:\n"                                                                                         //
    "  a (array_like): The [a_count,3] moving points, float64 or float32.\n"                          //
    "  b (array_like): The [b_count,3] target points, of the same dtype.\n"                           //
    "  path (array_like): The [pairs,2] uint32 index pairs into a and b, like alignment() gives,\n"   //
    "    or a tuple of the uint32 indices into a and those into b, like its out= holds.\n"            //
    "  out (tuple, optional): The float64 rotation of 9 values, translation of 3 and RMSD.\n\n"      //
    "Returns:\n"                                                                                      //
    "  tuple: The [3,3] float64 rotation, the [3] translation and the RMSD, or out.\n\n"             //
    "On a GPU, out= and a tuple path are required in memory the device reaches.\n\n"                //
    "Signature:\n"                                                                                    //
    "  >>> def superposition(a, b, path, /, *, out=None, capabilities=None, stream=None) -> tuple: ...";

PyObject *api_superposition(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    nk_unused_(self);
    if (nargs != 3) {
        PyErr_SetString(PyExc_TypeError, "superposition() requires exactly 3 positional arguments: a, b, path");
        return NULL;
    }
    PyObject *out_object = NULL, *outputs[3] = {NULL, NULL, NULL}, *indices[2] = {NULL, NULL};
    nk_capability_t capabilities = nk_cap_cpus_k;
    nk_stream_t stream = NULL;
    Py_ssize_t const nkw = kwnames ? PyTuple_Size(kwnames) : 0;
    for (Py_ssize_t i = 0; i < nkw; i++) {
        PyObject *key = PyTuple_GetItem(kwnames, i);
        if (PyUnicode_CompareWithASCIIString(key, "out") == 0) {
            if (args[nargs + i] != Py_None) out_object = args[nargs + i];
        }
        else if (!parse_dispatch_keyword(key, args[nargs + i], &capabilities, &stream)) return NULL;
    }
    if (out_object && !alignments_tuple_items(out_object, 3, outputs, "out")) return NULL;
    // A tuple names the two index vectors the kernel reads in place, as a GPU cannot gather them
    int const split_path = PyTuple_Check(args[2]);
    if (split_path && !alignments_tuple_items(args[2], 2, indices, "path")) return NULL;
    PyObject *const operands[] = {args[0], args[1], split_path ? indices[0] : args[2], indices[1], outputs[1],
                                  outputs[2]};
    int const on_gpu = dispatch_device(operands, 6, outputs[0], "superposition", &capabilities);
    if (on_gpu < 0) return NULL;
    if (on_gpu && !split_path) {
        PyErr_SetString(PyExc_ValueError, "superposition on a GPU needs path as a tuple of its two index vectors");
        return NULL;
    }
    Py_buffer a, b, path, views[2], out_views[3];
    nk_dtype_t a_dtype, b_dtype;
    nk_buffer_backing_t a_backing, b_backing, path_backing, backings[2], out_backings[3];
    if (!alignments_matrix_buffer(args[0], 3, "a", &a, &a_dtype, &a_backing, on_gpu)) return NULL;
    if (!alignments_matrix_buffer(args[1], 3, "b", &b, &b_dtype, &b_backing, on_gpu)) {
        PyBuffer_Release(&a);
        return NULL;
    }
    path.obj = views[0].obj = views[1].obj = out_views[0].obj = out_views[1].obj = out_views[2].obj = NULL;
    PyObject *returned = NULL, *deviation = NULL;
    Tensor *rotation = NULL, *translation = NULL;
    nk_u32_t *pairs = NULL, *pairs_a, *pairs_b;
    nk_size_t count;
    if (a_dtype != b_dtype) {
        PyErr_SetString(PyExc_TypeError, "a and b must share a dtype");
        goto cleanup;
    }
    if (split_path) {
        Py_ssize_t const held_a = alignments_vector_buffer(indices[0], nk_u32_k, 0, "path[0]", 0, views, backings,
                                                           on_gpu);
        Py_ssize_t const held_b = held_a < 0 ? -1
                                             : alignments_vector_buffer(indices[1], nk_u32_k, held_a, "path[1]", 0,
                                                                        views + 1, backings + 1, on_gpu);
        if (held_b < 0) goto cleanup;
        pairs_a = views[0].buf, pairs_b = views[1].buf, count = (nk_size_t)held_a;
    }
    else {
        if (!nk_get_buffer(args[2], &path, PyBUF_STRIDES | PyBUF_FORMAT, &path_backing)) {
            path.obj = NULL;
            PyErr_SetString(PyExc_TypeError, "path must support buffer protocol or __array_interface__");
            goto cleanup;
        }
        if (path.ndim != 2 || path.shape[1] != 2 || resolve_nk_dtype_in_py_buffer(&path) != nk_u32_k) {
            PyErr_SetString(PyExc_ValueError, "path must be a [pairs,2] uint32 matrix");
            goto cleanup;
        }
        count = (nk_size_t)path.shape[0];
        pairs = PyMem_Malloc((2 * count + 1) * sizeof(nk_u32_t));
        if (!pairs) {
            PyErr_NoMemory();
            goto cleanup;
        }
        for (nk_size_t index = 0; index != count; ++index) {
            char const *row = (char const *)path.buf + index * path.strides[0];
            pairs[index] = *(nk_u32_t const *)row, pairs[count + index] = *(nk_u32_t const *)(row + path.strides[1]);
        }
        pairs_a = pairs, pairs_b = pairs + count;
    }
    nk_kernel_punned_t kernel = NULL;
    nk_capability_t capability = 0;
    nk_find_kernel_punned(nk_kernel_superposition_k, a_dtype, capabilities, &kernel, &capability);
    if (!kernel) {
        PyErr_Format(PyExc_LookupError, "No superposition kernel for dtype '%s'",
                     nk_dtype_to_pybuffer_typestr(a_dtype));
        goto cleanup;
    }
    nk_f64_t rmsd = 0, *rmsd_pointer = &rmsd;
    void *rotation_data, *translation_data;
    if (out_object) {
        Py_ssize_t const values[3] = {9, 3, 1};
        char const *names[3] = {"rotation", "translation", "rmsd"};
        for (int i = 0; i != 3; ++i)
            if (alignments_vector_buffer(outputs[i], nk_f64_k, values[i], names[i], 1, out_views + i, out_backings + i,
                                         on_gpu) < 0)
                goto cleanup;
        rotation_data = out_views[0].buf, translation_data = out_views[1].buf, rmsd_pointer = out_views[2].buf;
    }
    else {
        Py_ssize_t const rotation_shape[2] = {3, 3}, translation_shape[1] = {3};
        rotation = Tensor_new(nk_f64_k, 2, rotation_shape);
        translation = Tensor_new(nk_f64_k, 1, translation_shape);
        if (!rotation || !translation) goto cleanup;
        rotation_data = rotation->data, translation_data = translation->data;
    }
    nk_status_t const status = ((nk_superposition_punned_t)kernel)(a.buf, (nk_size_t)a.shape[0], b.buf,
                                                                   (nk_size_t)b.shape[0], pairs_a, pairs_b, count,
                                                                   rotation_data, translation_data, rmsd_pointer,
                                                                   stream);
    if (!check_status(status)) goto cleanup;
    if (out_object) returned = Py_NewRef(out_object);
    else if ((deviation = PyFloat_FromDouble(rmsd)))
        returned = PyTuple_Pack(3, (PyObject *)rotation, (PyObject *)translation, deviation);

cleanup:
    PyMem_Free(pairs);
    Py_XDECREF(deviation);
    Py_XDECREF((PyObject *)rotation);
    Py_XDECREF((PyObject *)translation);
    PyBuffer_Release(&path);
    for (int i = 0; i != 2; ++i) PyBuffer_Release(views + i);
    for (int i = 0; i != 3; ++i) PyBuffer_Release(out_views + i);
    PyBuffer_Release(&a);
    PyBuffer_Release(&b);
    return returned;
}

char const doc_alignment_workspace[] =                                                                   //
    "alignment_workspace(rows, columns, dtype, /, *, capabilities=None, stream=None) -> Workspace\n\n" //
    "The workspace alignment() and warping() take for a [rows,columns] matrix of dtype,\n"             //
    "any buffer alignment included.\n\n"                                                               //
    "Signature:\n"                                                                                      //
    "  >>> def alignment_workspace(rows, columns, dtype, /, *, capabilities=None,\n"                    //
    "  ...                         stream=None) -> Workspace: ...";

PyObject *api_alignment_workspace(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    nk_unused_(self);
    if (nargs != 3) {
        PyErr_SetString(PyExc_TypeError, "alignment_workspace() requires exactly 3 positional arguments");
        return NULL;
    }
    nk_capability_t capabilities = nk_cap_cpus_k;
    nk_stream_t stream = NULL;
    Py_ssize_t const nkw = kwnames ? PyTuple_Size(kwnames) : 0;
    for (Py_ssize_t i = 0; i < nkw; i++)
        if (!parse_dispatch_keyword(PyTuple_GetItem(kwnames, i), args[nargs + i], &capabilities, &stream)) return NULL;
    size_t const rows = PyLong_AsSize_t(args[0]), columns = PyLong_AsSize_t(args[1]);
    if (PyErr_Occurred()) return NULL;
    nk_dtype_t const dtype = py_object_to_nk_dtype(args[2]);
    if (dtype == nk_dtype_unknown_k) return NULL;
    nk_kernel_punned_t kernel = NULL;
    nk_capability_t capability = 0;
    nk_find_kernel_punned(nk_kernel_alignment_workspace_k, dtype, capabilities, &kernel, &capability);
    if (!kernel)
        return PyErr_Format(PyExc_LookupError, "No alignment_workspace kernel for dtype '%s'",
                            nk_dtype_python_name(dtype));
    nk_workspace_t record;
    if (!check_status(((nk_alignment_workspace_punned_t)kernel)(rows, columns, &record, stream))) return NULL;
    // A caller's buffer may start anywhere, so the sizes include the padding up to an aligned start
    if (record.fastest_bytes) record.fastest_bytes += nk_default_alignment_k - 1;
    if (record.smallest_bytes) record.smallest_bytes += nk_default_alignment_k - 1;
    return workspace_from_record(&record);
}
