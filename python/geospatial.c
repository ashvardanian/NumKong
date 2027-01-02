/**
 *  @file python/geospatial.c
 *  @author Ash Vardanian
 *  @date December 22, 2025
 *  @brief Many-to-many geospatial distances for NumKong Python bindings.
 *
 *  This module owns:
 *  - @c sqeuclideans3d: squared distances between every row point and every column point in 3D.
 *  - @c HaversinesPackedMatrix and @c VincentysPackedMatrix: latitude and longitude pairs packed
 *    for the sphere and for the ellipsoid, as each is made and again in @c assign.
 *  - @c haversines_packed and @c vincentys_packed: the metres from every row to every column point.
 *
 *  Shape naming convention used in docs and errors:
 *  - @c a: @b [rows] points, @b [rows,3] for @c sqeuclideans3d
 *  - @c b: @b [columns] points, @b [columns,3] for @c sqeuclideans3d
 *  - distances: @b [rows,columns]
 */
#include "geospatial.h" // `HaversinesPackedMatrixType`, `VincentysPackedMatrixType`
#include "parallel.h"   // `nk_parallel_for_tiles`
#include "tensor.h"     // `PackedBuffer`, `PackedBuffer_data`

#include "numkong/geospatial.h" // `nk_haversines_packed_shape_f64_best`, `nk_vincentys_packed_shape_f64_best`

static int geospatial_points(PackedBuffer const *packed, nk_size_t *points) {
    nk_capability_t capabilities;
    if (!PackedBuffer_capabilities(packed, &capabilities)) return 0;
    void const *pack = PackedBuffer_data(packed);
    return check_status(Py_TYPE((PyObject *)packed) == VincentysPackedMatrixType
                            ? nk_vincentys_packed_shape_f64_best(pack, points, capabilities, NULL)
                            : nk_haversines_packed_shape_f64_best(pack, points, capabilities, NULL));
}

static PyObject *GeospatialPackedMatrix_repr(PyObject *self) {
    PackedBuffer *packed = (PackedBuffer *)self;
    nk_size_t points;
    if (!geospatial_points(packed, &points)) return NULL;
    PyObject *name = PyType_GetName(Py_TYPE(self));
    if (!name) return NULL;
    PyObject *repr = PyUnicode_FromFormat("<numkong.%U points=%zu nbytes=%zu>", name, (size_t)points,
                                          (size_t)packed->bytes);
    Py_DECREF(name);
    return repr;
}

static Py_ssize_t GeospatialPackedMatrix_length(PyObject *self) {
    nk_size_t points;
    return geospatial_points((PackedBuffer *)self, &points) ? (Py_ssize_t)points : -1;
}

static PyObject *GeospatialPackedMatrix_get_shape(PyObject *self, void *closure) {
    nk_unused_(closure);
    nk_size_t points;
    if (!geospatial_points((PackedBuffer *)self, &points)) return NULL;
    return named_sizes(GeospatialPackedShapeType, &points);
}

static PyGetSetDef GeospatialPackedMatrix_getset[] = {
    {"shape", GeospatialPackedMatrix_get_shape, NULL, "GeospatialPackedShape (points,) read on the pack's own device",
     NULL},
    {"nbytes", PackedBuffer_get_nbytes, NULL, "Size of the pack in bytes", NULL},
    {NULL, NULL, NULL, NULL, NULL},
};

static PyObject *GeospatialPackedMatrix_pack_size(PyObject *cls, PyObject *const *args, Py_ssize_t nargs,
                                                  PyObject *kwnames) {
    nk_kernel_kind_t const size_kind = cls == (PyObject *)VincentysPackedMatrixType ? nk_kernel_vincentys_pack_size_k
                                                                                    : nk_kernel_haversines_pack_size_k;
    nk_capability_t capabilities = nk_cap_cpus_k;
    Py_ssize_t const nkw = kwnames ? PyTuple_Size(kwnames) : 0;
    if (nargs != 1 || nkw > 1 ||
        (nkw && PyUnicode_CompareWithASCIIString(PyTuple_GetItem(kwnames, 0), "capabilities"))) {
        PyErr_SetString(PyExc_TypeError, "pack_size(points, /, *, capabilities=None)");
        return NULL;
    }
    if (nkw && !parse_capabilities_keyword(args[1], &capabilities)) return NULL;
    nk_size_t const points = (nk_size_t)PyLong_AsSize_t(args[0]);
    if (points == (nk_size_t)-1 && PyErr_Occurred()) return NULL;

    nk_geospatial_pack_size_punned_t size_fn = NULL;
    nk_capability_t cap = nk_cap_serial_k;
    if (!check_status(nk_find_kernel_punned(size_kind, nk_f64_k, capabilities, (nk_kernel_punned_t *)&size_fn, &cap)))
        return NULL;
    nk_workspace_t workspace;
    if (!check_status(size_fn(points, &workspace))) return NULL;
    return PyLong_FromSize_t(workspace.device.fastest_bytes);
}

static char const doc_GeospatialPackedMatrix_copy[] =                                            //
    "copy($self, /, capabilities, *, stream=None)\n--\n\n"                                       //
    "Copy the pack into the unified memory of `capabilities`, which the packed functions of\n"   //
    "those capabilities read in place and the host reads as usual. The copy lives until it is\n" //
    "gone, so keep it past nk.stream_synchronize().\n\n"                                         //
    "Args:\n"                                                                                    //
    "  capabilities (Capability): A producer's mask, like nk.capabilities_enabled_cuda(0).\n"    //
    "  stream (Stream, optional): A stream of that vendor, naming the device the copy is made\n" //
    "    on, or None for the default.\n\n"                                                       //
    "Returns:\n"                                                                                 //
    "  The same points, as the same type, owning that copy.";

static PyObject *GeospatialPackedMatrix_copy(PyObject *self, PyObject *const *args, Py_ssize_t nargs,
                                             PyObject *kwnames) {
    PackedBuffer *source = (PackedBuffer *)self;
    PyObject *capabilities_object = nargs == 1 ? args[0] : NULL;
    nk_capability_t capabilities = 0;
    nk_stream_or_threads_t stream = {NULL, 0};
    if (nargs > 1) {
        PyErr_SetString(PyExc_TypeError, "copy() takes 1 positional argument: capabilities");
        return NULL;
    }
    Py_ssize_t const nkw = kwnames ? PyTuple_Size(kwnames) : 0;
    for (Py_ssize_t i = 0; i < nkw; i++) {
        PyObject *key = PyTuple_GetItem(kwnames, i);
        if (PyUnicode_CompareWithASCIIString(key, "capabilities") == 0 && !capabilities_object)
            capabilities_object = args[nargs + i];
        else if (PyUnicode_CompareWithASCIIString(key, "capabilities") == 0) {
            PyErr_SetString(PyExc_TypeError, "copy() got multiple values for argument 'capabilities'");
            return NULL;
        }
        else if (!parse_dispatch_keyword(key, args[nargs + i], &capabilities, &stream)) return NULL;
    }
    if (!capabilities_object || capabilities_object == Py_None) {
        PyErr_SetString(PyExc_TypeError, "copy() missing required argument 'capabilities'");
        return NULL;
    }
    if (!parse_capabilities_keyword(capabilities_object, &capabilities)) return NULL;
    if (!settle_stream(capabilities, &stream)) return NULL;

    Py_ssize_t const bytes = (Py_ssize_t)source->bytes;
    Tensor *storage = Tensor_new_unified(nk_u8_k, 1, &bytes, capabilities, stream.handle);
    if (!storage) return NULL;
    PackedBuffer *copy = PackedBuffer_new(Py_TYPE(self), source->dtype, source->bytes, storage);
    Py_DECREF(storage);
    if (!copy) return NULL;
    PyThreadState *save = PyEval_SaveThread();
    memcpy(PackedBuffer_data(copy), PackedBuffer_data(source), source->bytes);
    PyEval_RestoreThread(save);
    return (PyObject *)copy;
}

static PyObject *GeospatialPackedMatrix_pack(PyObject *self, PyObject *const *args, Py_ssize_t nargs,
                                             PyObject *kwnames);

static PyObject *GeospatialPackedMatrix_tp_new(PyTypeObject *type, PyObject *args, PyObject *kwds) {
    return new_through_fastcall(GeospatialPackedMatrix_pack, type, args, kwds);
}

static char const doc_HaversinesPackedMatrix[] =                                                       //
    "HaversinesPackedMatrix(latitudes, longitudes, /, *, capabilities=None, stream=None)\n--\n\n"      //
    "Pack points as unit vectors on the mean sphere for haversines_packed().\n\n"                      //
    "One serial routine packs for every CPU capability, so a pack is in the same layout\n"             //
    "on every machine.\n\n"                                                                            //
    "The kernels read the point count from a header ahead of the planar arrays, so a pack cannot be\n" //
    "indexed or sliced. On a GPU, the contiguous float64 points live in memory the device reaches,\n"  //
    "and the pack lands in unified memory of its own, as copy() places one.\n\n"                       //
    "Args:\n"                                                                                          //
    "  latitudes (array_like): Latitudes of shape [points] in radians, cast to float64.\n"             //
    "  longitudes (array_like): Longitudes of shape [points] in radians, cast to\n"                    //
    "    float64.\n\n"                                                                                 //
    "Returns:\n"                                                                                       //
    "  HaversinesPackedMatrix: The packed points.";

static char const doc_VincentysPackedMatrix[] =                                                        //
    "VincentysPackedMatrix(latitudes, longitudes, /, *, capabilities=None, stream=None)\n--\n\n"       //
    "Pack points as their longitudes and the sines and cosines of their reduced\n"                     //
    "latitudes on the WGS-84 ellipsoid for vincentys_packed().\n\n"                                    //
    "One serial routine packs for every CPU capability, so a pack is in the same layout\n"             //
    "on every machine.\n\n"                                                                            //
    "The kernels read the point count from a header ahead of the planar arrays, so a pack cannot be\n" //
    "indexed or sliced. On a GPU, the contiguous float64 points live in memory the device reaches,\n"  //
    "and the pack lands in unified memory of its own, as copy() places one.\n\n"                       //
    "Args:\n"                                                                                          //
    "  latitudes (array_like): Latitudes of shape [points] in radians, cast to float64.\n"             //
    "  longitudes (array_like): Longitudes of shape [points] in radians, cast to\n"                    //
    "    float64.\n\n"                                                                                 //
    "Returns:\n"                                                                                       //
    "  VincentysPackedMatrix: The packed points.";

static char const doc_GeospatialPackedMatrix_assign[] =                                  //
    "assign($self, latitudes, longitudes, /, *, capabilities=None, stream=None)\n--\n\n" //
    "Pack other points into the memory the pack holds, which must fit them.";

static PyMethodDef GeospatialPackedMatrix_methods[] = {
    {"pack_size", (PyCFunction)GeospatialPackedMatrix_pack_size, METH_CLASS | METH_FASTCALL | METH_KEYWORDS,
     "pack_size($type, points, /, *, capabilities=None)\n--\n\n" //
     "Return the bytes a pack of the given number of points takes for `capabilities`."},
    {"assign", (PyCFunction)GeospatialPackedMatrix_pack, METH_FASTCALL | METH_KEYWORDS,
     doc_GeospatialPackedMatrix_assign},
    {"copy", (PyCFunction)GeospatialPackedMatrix_copy, METH_FASTCALL | METH_KEYWORDS, doc_GeospatialPackedMatrix_copy},
    {NULL, NULL, 0, NULL},
};

PyTypeObject *HaversinesPackedMatrixType;

static PyType_Slot HaversinesPackedMatrix_slots[] = {
    {Py_tp_doc, (void *)doc_HaversinesPackedMatrix},       {Py_tp_new, (void *)GeospatialPackedMatrix_tp_new},
    {Py_tp_dealloc, (void *)PackedBuffer_dealloc},         {Py_tp_getset, GeospatialPackedMatrix_getset},
    {Py_tp_methods, GeospatialPackedMatrix_methods},       {Py_tp_repr, (void *)GeospatialPackedMatrix_repr},
    {Py_sq_length, (void *)GeospatialPackedMatrix_length}, {0, NULL},
};

PyType_Spec HaversinesPackedMatrix_spec = {
    .name = "numkong.HaversinesPackedMatrix",
    .basicsize = sizeof(PackedBuffer),
    .itemsize = sizeof(nk_byte_t),
    .flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_IMMUTABLETYPE,
    .slots = HaversinesPackedMatrix_slots,
};

PyTypeObject *VincentysPackedMatrixType;

static PyType_Slot VincentysPackedMatrix_slots[] = {
    {Py_tp_doc, (void *)doc_VincentysPackedMatrix},        {Py_tp_new, (void *)GeospatialPackedMatrix_tp_new},
    {Py_tp_dealloc, (void *)PackedBuffer_dealloc},         {Py_tp_getset, GeospatialPackedMatrix_getset},
    {Py_tp_methods, GeospatialPackedMatrix_methods},       {Py_tp_repr, (void *)GeospatialPackedMatrix_repr},
    {Py_sq_length, (void *)GeospatialPackedMatrix_length}, {0, NULL},
};

PyType_Spec VincentysPackedMatrix_spec = {
    .name = "numkong.VincentysPackedMatrix",
    .basicsize = sizeof(PackedBuffer),
    .itemsize = sizeof(nk_byte_t),
    .flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_IMMUTABLETYPE,
    .slots = VincentysPackedMatrix_slots,
};

/** Acquires @p object as a @b [points] buffer when @p rank is 1, or a @b [points,3] one when it is
 *  2, of a known dtype, or sets a Python error. */
static int geospatial_points_buffer(PyObject *object, int rank, Py_buffer *buffer, nk_buffer_backing_t *backing,
                                    nk_dtype_t *dtype, int on_gpu) {
    if (!nk_py_buffer_from_object(object, PyBUF_RECORDS_RO, on_gpu, buffer, backing)) {
        PyErr_SetString(PyExc_TypeError, "coordinates must support buffer protocol or __array_interface__");
        return 0;
    }
    *dtype = resolve_nk_dtype_in_py_buffer(buffer);
    if (buffer->ndim != rank || (rank == 2 && buffer->shape[1] != 3))
        PyErr_SetString(PyExc_ValueError, rank == 1 ? "latitudes and longitudes must be [points] vectors"
                                                    : "points must be [points,3] matrices");
    else if (*dtype == nk_dtype_unknown_k)
        PyErr_Format(PyExc_TypeError, "Unsupported buffer format '%s'", buffer->format);
    else return 1;
    PyBuffer_Release(buffer);
    return 0;
}

/** Packs latitudes and longitudes, cast to f64, into a new pack, when @p self is its type, or
 *  again into the pack @p self is. */
static PyObject *GeospatialPackedMatrix_pack(PyObject *self, PyObject *const *args, Py_ssize_t nargs,
                                             PyObject *kwnames) {
    PackedBuffer *const into = PyType_Check(self) ? NULL : (PackedBuffer *)self;
    PyTypeObject *const type = into ? Py_TYPE(self) : (PyTypeObject *)self;
    int const is_vincenty = type == VincentysPackedMatrixType;
    nk_kernel_kind_t const size_kind = is_vincenty ? nk_kernel_vincentys_pack_size_k : nk_kernel_haversines_pack_size_k;
    nk_kernel_kind_t const pack_kind = is_vincenty ? nk_kernel_vincentys_pack_k : nk_kernel_haversines_pack_k;
    char const *name = nk_kernel_name(pack_kind);
    if (nargs != 2) {
        PyErr_Format(PyExc_TypeError, "%s requires exactly 2 positional arguments: latitudes, longitudes", name);
        return NULL;
    }
    nk_capability_t capabilities = nk_cap_cpus_k;
    nk_stream_or_threads_t stream = {NULL, 0};
    Py_ssize_t const nkw = kwnames ? PyTuple_Size(kwnames) : 0;
    for (Py_ssize_t i = 0; i < nkw; i++)
        if (!parse_dispatch_keyword(PyTuple_GetItem(kwnames, i), args[nargs + i], &capabilities, &stream)) return NULL;
    DLDevice device;
    if (!operands_device(args, 2, into ? PackedBuffer_memory(into) : NULL, &device)) {
        PyErr_Format(PyExc_ValueError, "%s needs latitudes and longitudes on one device%s", name,
                     into ? ", the pack's" : "");
        return NULL;
    }
    if (device.device_type != kDLCPU && !device_capabilities(device, &capabilities)) return NULL;
    // A GPU pack lives in unified memory of its own, as copy() places one, so it needs no out=
    int const on_gpu = (capabilities & nk_cap_gpus_k) != 0;
    capabilities &= on_gpu ? nk_cap_gpus_k : nk_cap_cpus_k;
    if (!settle_stream(capabilities, &stream)) return NULL;
    nk_capability_t pack_capabilities;
    if (into && (!PackedBuffer_capabilities(into, &pack_capabilities) ||
                 !check_pack_capability(pack_kind, nk_f64_k, pack_capabilities, capabilities)))
        return NULL;

    nk_geospatial_pack_size_punned_t size_fn = NULL;
    nk_geospatial_pack_punned_t pack_fn = NULL;
    nk_capability_t cap = nk_cap_serial_k;
    if (!check_status(nk_find_kernel_punned(size_kind, nk_f64_k, capabilities, (nk_kernel_punned_t *)&size_fn, &cap)) ||
        !check_status(nk_find_kernel_punned(pack_kind, nk_f64_k, capabilities, (nk_kernel_punned_t *)&pack_fn, &cap)))
        return NULL;

    Py_buffer latitudes = {0}, longitudes = {0};
    nk_buffer_backing_t latitudes_backing, longitudes_backing;
    nk_dtype_t latitudes_dtype, longitudes_dtype;
    PackedBuffer *packed = NULL;
    nk_byte_t *latitudes_data = NULL, *longitudes_data = NULL;
    if (!geospatial_points_buffer(args[0], 1, &latitudes, &latitudes_backing, &latitudes_dtype, on_gpu) ||
        !geospatial_points_buffer(args[1], 1, &longitudes, &longitudes_backing, &longitudes_dtype, on_gpu))
        goto cleanup;
    nk_size_t const count = (nk_size_t)latitudes.shape[0];
    nk_workspace_t workspace;
    if (longitudes.shape[0] != latitudes.shape[0]) {
        PyErr_SetString(PyExc_ValueError, "latitudes and longitudes must have the same length");
        goto cleanup;
    }
    if (!check_status(size_fn(count, &workspace))) goto cleanup;
    // Casts and strided gathers stage in host memory a GPU cannot read
    if (on_gpu &&
        (latitudes_dtype != nk_f64_k || longitudes_dtype != nk_f64_k ||
         (count > 1 && (latitudes.strides[0] != sizeof(nk_f64_t) || longitudes.strides[0] != sizeof(nk_f64_t))))) {
        PyErr_Format(PyExc_ValueError, "%s on a GPU needs contiguous float64 latitudes and longitudes", name);
        goto cleanup;
    }
    // The inputs are converted on the host, whichever device packs them
    nk_capability_t const staging_capabilities = on_gpu ? nk_cap_cpus_k : capabilities;
    latitudes_data = ensure_contiguous_buffer(latitudes.buf, latitudes_dtype, nk_f64_k, 1, latitudes.shape,
                                              latitudes.strides, count, staging_capabilities);
    if (!latitudes_data) goto cleanup;
    longitudes_data = ensure_contiguous_buffer(longitudes.buf, longitudes_dtype, nk_f64_k, 1, longitudes.shape,
                                               longitudes.strides, count, staging_capabilities);
    if (!longitudes_data) goto cleanup;

    Py_ssize_t const storage_bytes = (Py_ssize_t)workspace.device.fastest_bytes;
    Tensor *storage = on_gpu && !into ? Tensor_new_unified(nk_u8_k, 1, &storage_bytes, capabilities, stream.handle)
                                      : NULL;
    if (on_gpu && !into && !storage) goto cleanup;
    packed = into ? PackedBuffer_refill(into, workspace.device.fastest_bytes)
                  : PackedBuffer_new(type, nk_f64_k, workspace.device.fastest_bytes, storage);
    Py_XDECREF((PyObject *)storage);
    if (!packed) goto cleanup;
    PyThreadState *save = PyEval_SaveThread();
    nk_status_t const status = pack_fn(latitudes_data, longitudes_data, count, PackedBuffer_data(packed),
                                       stream.handle);
    PyEval_RestoreThread(save);
    if (check_status(status)) packed->bytes = workspace.device.fastest_bytes;
    else Py_CLEAR(packed);

cleanup:
    if (latitudes_data != latitudes.buf) PyMem_Free(latitudes_data);
    if (longitudes_data != longitudes.buf) PyMem_Free(longitudes_data);
    PyBuffer_Release(&latitudes);
    PyBuffer_Release(&longitudes);
    return packing_result((PyObject *)packed, into != NULL);
}

/** Scores every point of pack @p a against every point of pack @p b, both of @p type, with the
 *  kernel of @p kind. */
static PyObject *geospatial_packed_common(PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames,
                                          PyTypeObject *type, nk_kernel_kind_t kind) {
    char const *name = nk_kernel_name(kind);
    if (nargs != 2) {
        PyErr_Format(PyExc_TypeError, "%s() requires exactly 2 positional arguments: a, b", name);
        return NULL;
    }
    if (!PyObject_TypeCheck(args[0], type) || !PyObject_TypeCheck(args[1], type)) {
        PyObject *type_name = PyType_GetName(type);
        if (type_name) PyErr_Format(PyExc_TypeError, "%s() takes a and b as numkong.%U", name, type_name);
        Py_XDECREF(type_name);
        return NULL;
    }
    PackedBuffer *a = (PackedBuffer *)args[0];
    PackedBuffer *b = (PackedBuffer *)args[1];

    nk_capability_t capabilities = nk_cap_cpus_k;
    nk_stream_or_threads_t stream = {NULL, 0};
    PyObject *out_object = NULL;
    Py_ssize_t const nkw = kwnames ? PyTuple_Size(kwnames) : 0;
    for (Py_ssize_t i = 0; i < nkw; i++) {
        PyObject *key = PyTuple_GetItem(kwnames, i);
        if (PyUnicode_CompareWithASCIIString(key, "out") == 0) {
            if (args[nargs + i] != Py_None) out_object = args[nargs + i];
        }
        else if (!parse_dispatch_keyword(key, args[nargs + i], &capabilities, &stream)) return NULL;
    }
    nk_capability_t const gpu = capabilities & nk_cap_gpus_k;
    int const on_gpu = gpu != 0;
    if (on_gpu && !out_object) {
        PyErr_Format(PyExc_ValueError, "%s on a GPU needs out=, a Tensor its device reaches", name);
        return NULL;
    }
    capabilities = on_gpu ? gpu : capabilities & nk_cap_cpus_k;
    if (!settle_stream(capabilities, &stream)) return NULL;

    nk_geospatial_packed_punned_t kernel = NULL;
    nk_capability_t cap = nk_cap_serial_k;
    if (!check_status(nk_find_kernel_punned(kind, nk_f64_k, capabilities, (nk_kernel_punned_t *)&kernel, &cap)))
        return NULL;

    nk_status_t status = nk_success_k;
    nk_size_t rows = 0, columns = 0;
    if (!out_object && (!geospatial_points(a, &rows) || !geospatial_points(b, &columns))) return NULL;
    Py_buffer out = {.obj = NULL};
    nk_buffer_backing_t out_backing;
    PyObject *distances = NULL;
    nk_byte_t *results = NULL;
    nk_size_t results_stride = columns * sizeof(nk_f64_t);
    if (out_object) {
        if (!nk_py_buffer_from_object(out_object, PyBUF_RECORDS, on_gpu, &out, &out_backing)) return NULL;
        if (resolve_nk_dtype_in_py_buffer(&out) != nk_f64_k || out.ndim != 2 ||
            (out.shape[1] > 1 && out.strides[1] != sizeof(nk_f64_t)) || out.strides[0] < 0) {
            PyErr_SetString(PyExc_ValueError, "out must be a writable 2D float64 buffer with contiguous rows");
            PyBuffer_Release(&out);
            return NULL;
        }
        rows = (nk_size_t)out.shape[0], columns = (nk_size_t)out.shape[1];
        distances = Py_NewRef(out_object), results = out.buf, results_stride = (nk_size_t)out.strides[0];
    }
    else {
        Py_ssize_t const shape[2] = {(Py_ssize_t)rows, (Py_ssize_t)columns};
        distances = (PyObject *)Tensor_new(nk_f64_k, 2, shape);
        if (!distances) return NULL;
        results = ((Tensor *)distances)->data;
    }
    // An empty Tensor holds no data pointer for the kernel to write through
    if (rows && columns) {
        PyThreadState *save = PyEval_SaveThread();
        status = kernel(PackedBuffer_data(a), rows, PackedBuffer_data(b), columns, results, results_stride,
                        stream.handle);
        PyEval_RestoreThread(save);
    }
    if (out.obj) PyBuffer_Release(&out);
    if (check_status(status)) return distances;
    Py_DECREF(distances);
    return NULL;
}

char const doc_haversines_packed[] =                                                           //
    "haversines_packed($module, a, b, /, *, out=None, capabilities=None, stream=None)\n--\n\n" //
    "Great-circle distances in metres between every point of a and every point of b,\n"        //
    "on the sphere of the IUGG mean Earth radius, 6,371,008.8 m.\n\n"                          //
    "Each is 2R · atan2(‖a − b‖, ‖a + b‖) over unit vectors, which stays conditioned at\n"     //
    "every separation from a millimetre to the antipode, and reads within 0.5% of the\n"       //
    "ellipsoidal geodesic.\n\n"                                                                //
    "Args:\n"                                                                                  //
    "  a (HaversinesPackedMatrix): Row points, copied to a GPU's unified memory by\n"          //
    "    a.copy(capabilities) to run there.\n"                                                 //
    "  b (HaversinesPackedMatrix): Column points, copied as a is.\n"                           //
    "  out (Tensor, optional): The [rows,columns] float64 output with contiguous rows,\n"      //
    "    required in memory the device reaches for packs on a GPU.\n"                          //
    "  capabilities (Capability, optional): The CPUs by default, or the GPU of the packs.\n"   //
    "  stream (Stream, optional): The GPU stream to queue on, or a Stream.cpu(), which\n"      //
    "    runs on one thread whatever its count. On a GPU the call returns early.\n\n"          //
    "Returns:\n"                                                                               //
    "  Tensor: The [rows,columns] float64 distances, or `out` when given.";

PyObject *api_haversines_packed(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    nk_unused_(self);
    return geospatial_packed_common(args, nargs, kwnames, HaversinesPackedMatrixType, nk_kernel_haversines_packed_k);
}

char const doc_vincentys_packed[] =                                                           //
    "vincentys_packed($module, a, b, /, *, out=None, capabilities=None, stream=None)\n--\n\n" //
    "Geodesic distances in metres between every point of a and every point of b, on\n"        //
    "the WGS-84 ellipsoid.\n\n"                                                               //
    "Vincenty's inverse formula iterates until the longitude settles within 1e-12\n"          //
    "radians. A pair still unsettled after 100 iterations, which happens only near the\n"     //
    "antipode, reports its last iterate.\n\n"                                                 //
    "Args:\n"                                                                                 //
    "  a (VincentysPackedMatrix): Row points, copied to a GPU's unified memory by\n"          //
    "    a.copy(capabilities) to run there.\n"                                                //
    "  b (VincentysPackedMatrix): Column points, copied as a is.\n"                           //
    "  out (Tensor, optional): The [rows,columns] float64 output with contiguous rows,\n"     //
    "    required in memory the device reaches for packs on a GPU.\n"                         //
    "  capabilities (Capability, optional): The CPUs by default, or the GPU of the packs.\n"  //
    "  stream (Stream, optional): The GPU stream to queue on, or a Stream.cpu(), which\n"     //
    "    runs on one thread whatever its count. On a GPU the call returns early.\n\n"         //
    "Returns:\n"                                                                              //
    "  Tensor: The [rows,columns] float64 distances, or `out` when given.";

PyObject *api_vincentys_packed(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    nk_unused_(self);
    return geospatial_packed_common(args, nargs, kwnames, VincentysPackedMatrixType, nk_kernel_vincentys_packed_k);
}

/** Squared distances in tiles of @c NUMKONG_PARALLEL_PACKED_TILE rows of @c a, named as in
 *  `nk_sqeuclideans3d_*`, with @c a_stride the bytes of one row point. */
typedef struct sqeuclideans3d_task_t {
    nk_sqeuclideans3d_punned_t kernel;
    nk_byte_t const *a;
    nk_size_t rows;
    nk_size_t a_stride;
    nk_byte_t const *b;
    nk_size_t columns;
    nk_byte_t *results;
    nk_size_t results_stride;
    nk_stream_t stream;
} sqeuclideans3d_task_t;

static nk_status_t sqeuclideans3d_tile_(nk_size_t tile_index, nk_size_t worker_index, void *context) {
    nk_unused_(worker_index);
    sqeuclideans3d_task_t const *task = (sqeuclideans3d_task_t const *)context;
    nk_size_t const first_row = tile_index * NUMKONG_PARALLEL_PACKED_TILE;
    nk_size_t const rows = nk_min_of_two((nk_size_t)NUMKONG_PARALLEL_PACKED_TILE, task->rows - first_row);
    return task->kernel(task->a + first_row * task->a_stride, rows, task->b, task->columns,
                        task->results + first_row * task->results_stride, task->results_stride, task->stream);
}

char const doc_sqeuclideans3d[] =                                                                    //
    "sqeuclideans3d($module, a, b, /, *, capabilities=None, stream=None)\n--\n\n"                    //
    "Squared Euclidean distances between every point of a and every point of b in 3D.\n\n"           //
    "Integer results are exact whenever every axis difference fits 32 bits, which\n"                 //
    "Earth-fixed centimetres below 4,359 km of altitude always satisfy. Float64 inputs\n"            //
    "sum their three squares in Dot2.\n\n"                                                           //
    "Args:\n"                                                                                        //
    "  a (array_like): Row points of shape [rows,3], int32 or float64.\n"                            //
    "  b (array_like): Column points of shape [columns,3], in the same dtype.\n"                     //
    "  stream (Stream, optional): A Stream.cpu() of threads to share the call, or None for one.\n\n" //
    "Returns:\n"                                                                                     //
    "  Tensor: The [rows,columns] squared distances, uint64 for int32 points and\n"                  //
    "    float64 for float64 ones.";

PyObject *api_sqeuclideans3d(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    nk_unused_(self);
    if (nargs != 2) {
        PyErr_SetString(PyExc_TypeError, "sqeuclideans3d() requires exactly 2 positional arguments: a, b");
        return NULL;
    }
    nk_capability_t capabilities = nk_cap_cpus_k;
    nk_stream_or_threads_t stream = {NULL, 0};
    Py_ssize_t const nkw = kwnames ? PyTuple_Size(kwnames) : 0;
    for (Py_ssize_t i = 0; i < nkw; i++) {
        PyObject *key = PyTuple_GetItem(kwnames, i);
        if (!parse_dispatch_keyword(key, args[nargs + i], &capabilities, &stream)) return NULL;
    }
    if (!check_cpu_dispatch(capabilities, &stream)) return NULL;

    Py_buffer a = {0}, b = {0};
    nk_buffer_backing_t a_backing, b_backing;
    nk_dtype_t dtype, b_dtype;
    Tensor *distances = NULL;
    nk_byte_t *a_data = NULL, *b_data = NULL;
    if (!geospatial_points_buffer(args[0], 2, &a, &a_backing, &dtype, 0) ||
        !geospatial_points_buffer(args[1], 2, &b, &b_backing, &b_dtype, 0))
        goto cleanup;
    nk_size_t const rows = (nk_size_t)a.shape[0], columns = (nk_size_t)b.shape[0];
    nk_sqeuclideans3d_punned_t kernel = NULL;
    nk_capability_t cap = nk_cap_serial_k;
    if (dtype != b_dtype) {
        PyErr_Format(PyExc_TypeError, "dtype mismatch: a is '%s' but b is '%s'", nk_dtype_to_pybuffer_typestr(dtype),
                     nk_dtype_to_pybuffer_typestr(b_dtype));
        goto cleanup;
    }
    if (!check_status(nk_find_kernel_punned(nk_kernel_sqeuclideans3d_k, dtype, capabilities,
                                            (nk_kernel_punned_t *)&kernel, &cap)))
        goto cleanup;
    a_data = ensure_contiguous_buffer(a.buf, dtype, dtype, 2, a.shape, a.strides, rows * 3, nk_cap_cpus_k);
    if (!a_data) goto cleanup;
    b_data = ensure_contiguous_buffer(b.buf, dtype, dtype, 2, b.shape, b.strides, columns * 3, nk_cap_cpus_k);
    if (!b_data) goto cleanup;

    nk_dtype_t const out_dtype = nk_kernel_output_dtype(nk_kernel_sqeuclideans3d_k, dtype);
    Py_ssize_t const shape[2] = {(Py_ssize_t)rows, (Py_ssize_t)columns};
    distances = Tensor_new(out_dtype, 2, shape);
    // An empty Tensor holds no data pointer for the kernel to write through
    if (distances && rows && columns) {
        sqeuclideans3d_task_t const task = {.kernel = kernel,
                                            .a = a_data,
                                            .rows = rows,
                                            .a_stride = 3 * nk_dtype_bytes_per_value(dtype),
                                            .b = b_data,
                                            .columns = columns,
                                            .results = distances->data,
                                            .results_stride = columns * nk_dtype_bytes_per_value(out_dtype),
                                            .stream = stream.handle};
        PyThreadState *save = PyEval_SaveThread();
        nk_status_t const status = nk_parallel_for_tiles(nk_size_divide_round_up_(rows, NUMKONG_PARALLEL_PACKED_TILE),
                                                         stream.threads, sqeuclideans3d_tile_, (void *)&task);
        PyEval_RestoreThread(save);
        if (!check_status(status)) Py_CLEAR(distances);
    }

cleanup:
    if (a_data != a.buf) PyMem_Free(a_data);
    if (b_data != b.buf) PyMem_Free(b_data);
    PyBuffer_Release(&a);
    PyBuffer_Release(&b);
    return (PyObject *)distances;
}
