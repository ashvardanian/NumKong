/**
 *  @file python/shapes.c
 *  @author Ash Vardanian
 *  @date December 24, 2025
 *  @brief Many-to-many shape distances for NumKong Python bindings.
 *
 *  This module owns:
 *  - @c ShapesPackedMatrix: point clouds packed onto their principal axes, and @c copy, which
 *    copies the device block into the unified memory a GPU reads.
 *  - Calling it and @c assign: pack the clouds an offsets array cuts a points matrix into.
 *  - @c normalized and @c assign_normalized: pack them the same way, each divided by its RMS
 *    radius.
 *  - @c rmsds_packed and its hausdorffs, chamfers, wassersteinprocrustes, gromovwassersteins and
 *    warpingprocrustes siblings: the distance between every row cloud and every column cloud.
 *  - @c chamfers_packed_workspace and its transport siblings: the @c Workspace record of the
 *    sizes a @c workspace= may hold.
 *
 *  Shape naming convention used in docs and errors:
 *  - packed @c a: @b [rows] clouds
 *  - packed @c b: @b [columns] clouds
 *  - distances: @b [rows,columns], rotations: @b [rows,columns,3,3]
 */
#include "shapes.h"   // `ShapesPackedMatrix`
#include "parallel.h" // `nk_parallel_for_tiles`
#include "tensor.h"   // `Tensor`, `Tensor_new`

#include "numkong/shapes.h" // `nk_shapes_packed_poses_f64_best`

/** Reads the points, poses and bounds of clouds @p clouds_begin up to @p clouds_end into every
 *  non-null output, f32 for f16 packs and f64 for the others. */
static nk_status_t shapes_packed_poses(ShapesPackedMatrix const *packed, nk_size_t *points, void *centroids,
                                       void *frames, void *scales, void *spreads, void *max_radii,
                                       nk_size_t clouds_begin, nk_size_t clouds_end) {
    void const *host = packed->host;
    return packed->dtype == nk_f64_k ? nk_shapes_packed_poses_f64_best(host, points, centroids, frames, scales, spreads,
                                                                       max_radii, clouds_begin, clouds_end)
           : packed->dtype == nk_f16_k ? nk_shapes_packed_poses_f16_best(host, points, centroids, frames, scales,
                                                                         spreads, max_radii, clouds_begin, clouds_end)
                                       : nk_shapes_packed_poses_f32_best(host, points, centroids, frames, scales,
                                                                         spreads, max_radii, clouds_begin, clouds_end);
}

/** The clouds @p packed holds, read from its host block. */
static nk_size_t shapes_packed_clouds(ShapesPackedMatrix const *packed) {
    nk_size_t clouds;
    nk_shapes_packed_shape(packed->host, &clouds, NULL, NULL);
    return clouds;
}

/** The device block, the whole Tensor in @c storage. */
static void *shapes_device(ShapesPackedMatrix const *packed) { return ((Tensor *)packed->storage)->data; }

/** The bytes of the device block. */
static Py_ssize_t shapes_device_bytes(ShapesPackedMatrix const *packed) {
    return ((Tensor *)packed->storage)->shape[0];
}

static PyObject *ShapesPackedMatrix_get_nbytes(PyObject *self, void *closure) {
    nk_unused_(closure);
    return PyLong_FromSsize_t(Py_SIZE((PyObject *)self) - (nk_default_alignment_k - 1) +
                              shapes_device_bytes((ShapesPackedMatrix *)self));
}

/** Reads @p key as a position in @p packed, counting negative ones from the end. */
static int shapes_packed_index(ShapesPackedMatrix const *packed, PyObject *key, nk_size_t *index) {
    Py_ssize_t const clouds = (Py_ssize_t)shapes_packed_clouds(packed);
    Py_ssize_t position = PyNumber_AsSsize_t(key, PyExc_IndexError);
    if (position == -1 && PyErr_Occurred()) return 0;
    if (position < 0) position += clouds;
    if (position < 0 || position >= clouds) {
        PyErr_SetString(PyExc_IndexError, "ShapesPackedMatrix index out of range");
        return 0;
    }
    *index = (nk_size_t)position;
    return 1;
}

static void ShapesPackedMatrix_dealloc(PyObject *self) {
    Py_XDECREF(((ShapesPackedMatrix *)self)->storage);
    Py_DECREF(Py_TYPE(self));
    PyObject_Free(self);
}

static PyObject *ShapesPackedMatrix_repr(PyObject *self) {
    ShapesPackedMatrix *packed = (ShapesPackedMatrix *)self;
    return PyUnicode_FromFormat("<ShapesPackedMatrix clouds=%zu dtype='%s'>", (size_t)shapes_packed_clouds(packed),
                                nk_dtype_python_name(packed->dtype));
}

static Py_ssize_t ShapesPackedMatrix_length(PyObject *self) {
    return (Py_ssize_t)shapes_packed_clouds((ShapesPackedMatrix *)self);
}

static PyObject *ShapesPackedMatrix_get_clouds(PyObject *self, void *closure) {
    nk_unused_(closure);
    return PyLong_FromSize_t(shapes_packed_clouds((ShapesPackedMatrix *)self));
}

static PyObject *ShapesPackedMatrix_get_points(PyObject *self, void *closure) {
    nk_unused_(closure);
    nk_size_t points;
    nk_shapes_packed_shape(((ShapesPackedMatrix *)self)->host, NULL, NULL, &points);
    return PyLong_FromSize_t(points);
}

static PyObject *ShapesPackedMatrix_get_shape(PyObject *self, void *closure) {
    nk_unused_(closure);
    nk_size_t clouds, points;
    nk_shapes_packed_shape(((ShapesPackedMatrix *)self)->host, &clouds, NULL, &points);
    PyObject *clouds_integer = PyLong_FromSize_t(clouds), *points_integer = PyLong_FromSize_t(points);
    PyObject *shape = clouds_integer && points_integer ? PyTuple_Pack(2, clouds_integer, points_integer) : NULL;
    Py_XDECREF(clouds_integer);
    Py_XDECREF(points_integer);
    return shape;
}

static PyObject *ShapesPackedMatrix_get_dtype(PyObject *self, void *closure) {
    nk_unused_(closure);
    return PyUnicode_FromString(nk_dtype_python_name(((ShapesPackedMatrix *)self)->dtype));
}

/** The pose and bounds exposed one row per pack, or one value per pack for the scales and radii,
 *  in the order @c nk_shapes_packed_poses_f16_best takes them. */
typedef enum {
    shapes_centroids_k,
    shapes_frames_k,
    shapes_scales_k,
    shapes_spreads_k,
    shapes_max_radii_k,
} shapes_packed_field_t;

/** The @p field of every pack in @p packed, f32 for f16 packs and f64 for the others. */
static PyObject *shapes_packed_tensor(ShapesPackedMatrix const *packed, shapes_packed_field_t field) {
    int const scalar = field == shapes_scales_k || field == shapes_max_radii_k;
    nk_dtype_t const field_dtype = packed->dtype == nk_f16_k ? nk_f32_k : nk_f64_k;
    Py_ssize_t const width = field == shapes_frames_k ? 4 : scalar ? 1 : 3;
    nk_size_t const clouds = shapes_packed_clouds(packed);
    Py_ssize_t const shape[2] = {(Py_ssize_t)clouds, width};
    Tensor *values = Tensor_new(field_dtype, scalar ? 1 : 2, shape);
    if (!values) return NULL;
    // An empty Tensor holds no data pointer for the reader to write through
    if (!clouds) return (PyObject *)values;
    void *outputs[5] = {NULL, NULL, NULL, NULL, NULL};
    outputs[field] = values->data;
    nk_status_t const status = shapes_packed_poses(packed, NULL, outputs[0], outputs[1], outputs[2], outputs[3],
                                                   outputs[4], 0, clouds);
    if (check_status(status)) return (PyObject *)values;
    Py_DECREF(values);
    return NULL;
}

static PyObject *ShapesPackedMatrix_get_centroids(PyObject *self, void *closure) {
    nk_unused_(closure);
    return shapes_packed_tensor((ShapesPackedMatrix *)self, shapes_centroids_k);
}

static PyObject *ShapesPackedMatrix_get_frames(PyObject *self, void *closure) {
    nk_unused_(closure);
    return shapes_packed_tensor((ShapesPackedMatrix *)self, shapes_frames_k);
}

static PyObject *ShapesPackedMatrix_get_spreads(PyObject *self, void *closure) {
    nk_unused_(closure);
    return shapes_packed_tensor((ShapesPackedMatrix *)self, shapes_spreads_k);
}

static PyObject *ShapesPackedMatrix_get_scales(PyObject *self, void *closure) {
    nk_unused_(closure);
    return shapes_packed_tensor((ShapesPackedMatrix *)self, shapes_scales_k);
}

static PyObject *ShapesPackedMatrix_get_max_radii(PyObject *self, void *closure) {
    nk_unused_(closure);
    return shapes_packed_tensor((ShapesPackedMatrix *)self, shapes_max_radii_k);
}

static PyGetSetDef ShapesPackedMatrix_getset[] = {
    {"clouds", ShapesPackedMatrix_get_clouds, NULL, "Number of packed clouds", NULL},
    {"points", ShapesPackedMatrix_get_points, NULL, "Total points across the packed clouds", NULL},
    {"shape", ShapesPackedMatrix_get_shape, NULL, "Dimensions (clouds, points) of the packed set", NULL},
    {"centroids", ShapesPackedMatrix_get_centroids, NULL, "Mean input point of every cloud, [clouds,3]", NULL},
    {"frames", ShapesPackedMatrix_get_frames, NULL,
     "Unit quaternions (x, y, z, w) rotating every centered cloud onto its principal axes, [clouds,4]", NULL},
    {"spreads", ShapesPackedMatrix_get_spreads, NULL,
     "Descending eigenvalues of every packed cloud's moments, [clouds,3]", NULL},
    {"scales", ShapesPackedMatrix_get_scales, NULL,
     "What every rotated cloud was divided by: its RMS distance from the centroid, or 1, [clouds]", NULL},
    {"max_radii", ShapesPackedMatrix_get_max_radii, NULL, "Largest packed point norm of every cloud, [clouds]", NULL},
    {"dtype", ShapesPackedMatrix_get_dtype, NULL, "Data type of the packed points", NULL},
    {"nbytes", ShapesPackedMatrix_get_nbytes, NULL, "Size of the packs in bytes", NULL},
    {NULL, NULL, NULL, NULL, NULL},
};

static PyObject *ShapesPackedMatrix_unpack(PyObject *self, PyObject *key) {
    ShapesPackedMatrix *packed = (ShapesPackedMatrix *)self;
    nk_size_t index;
    if (!shapes_packed_index(packed, key, &index)) return NULL;
    nk_size_t points;
    if (!check_status(shapes_packed_poses(packed, &points, NULL, NULL, NULL, NULL, NULL, index, index + 1)))
        return NULL;
    Py_ssize_t const shape[2] = {(Py_ssize_t)points, 3};
    Tensor *cloud = Tensor_new(packed->dtype, 2, shape);
    if (!cloud) return NULL;
    void const *host = packed->host, *device = shapes_device(packed);
    nk_status_t status = nk_success_k;
    // An empty Tensor holds no data pointer for the kernel to write through
    if (shape[0])
        status = packed->dtype == nk_f64_k
                     ? nk_shapes_unpack_f64_best(host, device, index, (nk_f64_t *)cloud->data, nk_cap_cpus_k, NULL)
                 : packed->dtype == nk_f16_k
                     ? nk_shapes_unpack_f16_best(host, device, index, (nk_f16_t *)cloud->data, nk_cap_cpus_k, NULL)
                     : nk_shapes_unpack_f32_best(host, device, index, (nk_f32_t *)cloud->data, nk_cap_cpus_k, NULL);
    if (check_status(status)) return (PyObject *)cloud;
    Py_DECREF(cloud);
    return NULL;
}

static char const doc_ShapesPackedMatrix_copy[] =                                                 //
    "copy(capabilities, *, stream=None) -> ShapesPackedMatrix\n\n"                                //
    "Copy the device block into the unified memory of `capabilities`, which shape\n"              //
    "functions of those capabilities read in place, and the host block beside it. The\n"          //
    "block lives until the copy is gone, so keep it past nk.stream_synchronize().\n\n"            //
    "Args:\n"                                                                                     //
    "  capabilities (int): A producer's mask, like nk.capabilities_enabled_cuda(0).\n"            //
    "  stream (Stream, optional): A stream of that vendor, naming the device the block is made\n" //
    "    on, or None for the default.\n\n"                                                        //
    "Returns:\n"                                                                                  //
    "  ShapesPackedMatrix: The same clouds, owning that block.";

static PyObject *ShapesPackedMatrix_copy(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    ShapesPackedMatrix *source = (ShapesPackedMatrix *)self;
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

    Py_ssize_t const device_bytes = shapes_device_bytes(source);
    Tensor *storage = Tensor_new_unified(nk_u8_k, 1, &device_bytes, capabilities, stream.handle);
    if (!storage) return NULL;
    ShapesPackedMatrix *copy = PyObject_NewVar(ShapesPackedMatrix, ShapesPackedMatrixType, Py_SIZE((PyObject *)source));
    if (!copy) {
        Py_DECREF(storage);
        return NULL;
    }
    copy->dtype = source->dtype;
    copy->storage = (PyObject *)storage;
    copy->host = (nk_byte_t *)nk_size_round_up_to_multiple_((nk_size_t)copy->bytes, nk_default_alignment_k);
    memcpy(copy->host, source->host, (size_t)Py_SIZE((PyObject *)source) - (nk_default_alignment_k - 1));
    Py_BEGIN_ALLOW_THREADS;
    memcpy(storage->data, shapes_device(source), (size_t)device_bytes);
    Py_END_ALLOW_THREADS;
    return (PyObject *)copy;
}

static PyObject *shapes_pack_common(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames,
                                    nk_kernel_kind_t pack_kind);

static PyObject *ShapesPackedMatrix_pack(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    return shapes_pack_common(self, args, nargs, kwnames, nk_kernel_shapes_pack_k);
}

static PyObject *ShapesPackedMatrix_pack_normalized(PyObject *self, PyObject *const *args, Py_ssize_t nargs,
                                                    PyObject *kwnames) {
    return shapes_pack_common(self, args, nargs, kwnames, nk_kernel_shapes_pack_normalized_k);
}

static PyObject *ShapesPackedMatrix_tp_new(PyTypeObject *type, PyObject *args, PyObject *kwds) {
    return new_through_fastcall(ShapesPackedMatrix_pack, type, args, kwds);
}

static char const doc_ShapesPackedMatrix[] =                                                         //
    "Pack 3D point clouds for the many-to-many shape distances.\n\n"                                 //
    "Each cloud is packed on its own: centered on its centroid and rotated onto its\n"               //
    "principal axes, so a pack is in the same layout on every machine.\n\n"                          //
    "Args:\n"                                                                                        //
    "  points (array_like): Every cloud back to back, of shape [points,3].\n"                        //
    "  offsets (array_like): The first row of each cloud, one more entry than there\n"               //
    "    are clouds, rising from 0 to the number of points.\n"                                       //
    "  dtype (string, optional): Packing dtype, 'float16', 'float32' or 'float64'.\n"                //
    "    Default: float16 for float16 points, float32 otherwise.\n"                                  //
    "  stream (Stream, optional): A Stream.cpu() of threads to share the call, or None for one.\n\n" //
    "Returns:\n"                                                                                     //
    "  ShapesPackedMatrix: The packed clouds, for hausdorffs_packed(),\n"                            //
    "    chamfers_packed(), wassersteinprocrustes_packed(),\n"                                       //
    "    gromovwassersteins_packed() and warpingprocrustes_packed().\n\n"                            //
    "Signature:\n"                                                                                   //
    "  >>> def __new__(cls, points, offsets, /, dtype=None, *,\n"                                    //
    "  ...             stream=None) -> ShapesPackedMatrix: ...";

static char const doc_ShapesPackedMatrix_normalized[] =                                     //
    "Pack 3D point clouds as ShapesPackedMatrix() does, each also divided by its RMS\n"     //
    "distance from the centroid, which the `scales` property keeps, so every kind\n"        //
    "compares shapes regardless of size. A cloud with no spread keeps a scale of 1.\n"      //
    "Between normalized packs, each rotation takes column cloud b onto row cloud a as:\n\n" //
    "    aᵢ ≈ (scale_a / scale_b) × R × (bⱼ − b̄) + ā\n\n"                                   //
    "Args:\n"                                                                               //
    "  points, offsets, dtype, stream: As in ShapesPackedMatrix().\n\n"                     //
    "Returns:\n"                                                                            //
    "  ShapesPackedMatrix: The packed clouds, for the same functions.\n\n"                  //
    "Signature:\n"                                                                          //
    "  >>> def normalized(cls, points, offsets, /, dtype=None, *,\n"                        //
    "  ...                stream=None) -> ShapesPackedMatrix: ...";

static char const doc_ShapesPackedMatrix_assign[] =                                          //
    "Pack other clouds in the pack's dtype into the memory the pack holds, which must fit\n" //
    "them.\n\n"                                                                              //
    "Signature:\n"                                                                           //
    "  >>> def assign(self, points, offsets, /, *, stream=None) -> None: ...";

static char const doc_ShapesPackedMatrix_assign_normalized[] =                     //
    "Pack other clouds, as normalized() does, into the memory the pack holds.\n\n" //
    "Signature:\n"                                                                 //
    "  >>> def assign_normalized(self, points, offsets, /, *, stream=None) -> None: ...";

static PyMethodDef ShapesPackedMatrix_methods[] = {
    {"normalized", (PyCFunction)ShapesPackedMatrix_pack_normalized, METH_CLASS | METH_FASTCALL | METH_KEYWORDS,
     doc_ShapesPackedMatrix_normalized},
    {"assign", (PyCFunction)ShapesPackedMatrix_pack, METH_FASTCALL | METH_KEYWORDS, doc_ShapesPackedMatrix_assign},
    {"assign_normalized", (PyCFunction)ShapesPackedMatrix_pack_normalized, METH_FASTCALL | METH_KEYWORDS,
     doc_ShapesPackedMatrix_assign_normalized},
    {"copy", (PyCFunction)ShapesPackedMatrix_copy, METH_FASTCALL | METH_KEYWORDS, doc_ShapesPackedMatrix_copy},
    {"unpack", ShapesPackedMatrix_unpack, METH_O,
     "Return one cloud as [points,3] in the pack dtype and its original pose and scale, within one storage rounding."},
    {NULL, NULL, 0, NULL},
};

PyTypeObject *ShapesPackedMatrixType;

static PyType_Slot ShapesPackedMatrix_slots[] = {
    {Py_tp_doc, (void *)doc_ShapesPackedMatrix},
    {Py_tp_new, (void *)ShapesPackedMatrix_tp_new},
    {Py_tp_dealloc, (void *)ShapesPackedMatrix_dealloc},
    {Py_tp_getset, ShapesPackedMatrix_getset},
    {Py_tp_methods, ShapesPackedMatrix_methods},
    {Py_tp_repr, (void *)ShapesPackedMatrix_repr},
    {Py_sq_length, (void *)ShapesPackedMatrix_length},
    {Py_mp_length, (void *)ShapesPackedMatrix_length},
    {0, NULL},
};

PyType_Spec ShapesPackedMatrix_spec = {
    .name = "numkong.ShapesPackedMatrix",
    .basicsize = sizeof(ShapesPackedMatrix),
    .itemsize = sizeof(nk_byte_t),
    .flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_IMMUTABLETYPE,
    .slots = ShapesPackedMatrix_slots,
};

/** Acquires @p object as a buffer of @p rank, with 3 columns when @p rank is 2, of a known dtype,
 *  or sets a Python error naming it @p name. */
static int shapes_input_buffer(PyObject *object, int rank, char const *name, Py_buffer *buffer,
                               nk_buffer_backing_t *backing, nk_dtype_t *dtype) {
    if (!nk_py_buffer_from_object(object, PyBUF_RECORDS_RO, 0, buffer, backing)) {
        PyErr_Format(PyExc_TypeError, "%s must support buffer protocol or __array_interface__", name);
        return 0;
    }
    *dtype = resolve_nk_dtype_in_py_buffer(buffer);
    if (buffer->ndim != rank || (rank == 2 && buffer->shape[1] != 3))
        PyErr_Format(PyExc_ValueError, "%s must be a %s", name, rank == 2 ? "[points,3] matrix" : "vector");
    else if (*dtype == nk_dtype_unknown_k)
        PyErr_Format(PyExc_TypeError, "Unsupported buffer format '%s'", buffer->format);
    else return 1;
    PyBuffer_Release(buffer);
    return 0;
}

/** A pack split into windows of clouds, named as in @c nk_shapes_pack_*. */
typedef struct shapes_pack_task_t {
    nk_shapes_pack_punned_t kernel;
    void const *points;
    nk_u32_t const *offsets;
    nk_size_t clouds;
    void *host;
    void *device;
    nk_size_t windows;
    nk_stream_t stream;
} shapes_pack_task_t;

static nk_status_t shapes_pack_tile_(nk_size_t tile_index, nk_size_t worker_index, void *context) {
    nk_unused_(worker_index);
    shapes_pack_task_t const *task = (shapes_pack_task_t const *)context;
    nk_size_t const begin = tile_index * task->clouds / task->windows;
    nk_size_t const end = (tile_index + 1) * task->clouds / task->windows;
    return task->kernel(task->points, task->offsets, task->clouds, task->host, task->device, begin, end, task->stream);
}

/** Packs the clouds @p offsets cuts the points into with the packing kernel of @p pack_kind, into
 *  a new ShapesPackedMatrix, when @p self is the type, or again into the pack @p self is, which
 *  keeps its dtype and both of its blocks. */
static PyObject *shapes_pack_common(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames,
                                    nk_kernel_kind_t pack_kind) {
    ShapesPackedMatrix *const into = PyType_Check(self) ? NULL : (ShapesPackedMatrix *)self;
    char const *name = nk_kernel_name(pack_kind);
    PyObject *dtype_argument = NULL;
    nk_capability_t capabilities = nk_cap_cpus_k;
    nk_stream_or_threads_t stream = {NULL, 0};

    if (nargs < 2 || nargs > (into ? 2 : 3)) {
        PyErr_Format(PyExc_TypeError,
                     into ? "%s into a pack requires 2 arguments: points, offsets"
                          : "%s requires 2-3 arguments: points, offsets, dtype=None",
                     name);
        return NULL;
    }
    if (nargs == 3) dtype_argument = args[2];

    Py_ssize_t const nkw = kwnames ? PyTuple_Size(kwnames) : 0;
    for (Py_ssize_t i = 0; i < nkw; i++) {
        PyObject *key = PyTuple_GetItem(kwnames, i);
        if (!into && PyUnicode_CompareWithASCIIString(key, "dtype") == 0) {
            if (nargs == 3) {
                PyErr_Format(PyExc_TypeError, "%s got multiple values for argument 'dtype'", name);
                return NULL;
            }
            dtype_argument = args[nargs + i];
        }
        else if (!parse_dispatch_keyword(key, args[nargs + i], &capabilities, &stream)) return NULL;
    }
    if (!check_cpu_dispatch(capabilities, &stream)) return NULL;
    if (dtype_argument == Py_None) dtype_argument = NULL;

    nk_dtype_t dtype = into             ? into->dtype
                       : dtype_argument ? nk_py_dtype_from_object(dtype_argument)
                                        : nk_dtype_unknown_k;
    if (dtype_argument && dtype == nk_dtype_unknown_k) return NULL;
    if (dtype_argument && nk_shapes_output_dtype(dtype) == nk_dtype_unknown_k) {
        PyErr_Format(PyExc_ValueError, "Unsupported shapes dtype '%s'", nk_dtype_to_pybuffer_typestr(dtype));
        return NULL;
    }

    // Buffers held to the end keep the inputs fixed while the GIL is released
    Py_buffer points_buffer = {0}, offsets_buffer = {0};
    nk_buffer_backing_t points_backing, offsets_backing;
    nk_dtype_t points_dtype, offsets_dtype;
    nk_byte_t *points = NULL;
    nk_u32_t *offsets = NULL;
    ShapesPackedMatrix *packed = NULL;
    Tensor *storage = NULL;
    if (!shapes_input_buffer(args[0], 2, "points", &points_buffer, &points_backing, &points_dtype) ||
        !shapes_input_buffer(args[1], 1, "offsets", &offsets_buffer, &offsets_backing, &offsets_dtype))
        goto cleanup;
    if (dtype == nk_dtype_unknown_k) dtype = points_dtype == nk_f16_k ? nk_f16_k : nk_f32_k;
    if (offsets_dtype != nk_u32_k || !offsets_buffer.shape[0]) {
        PyErr_SetString(PyExc_ValueError, "offsets must be uint32, one more entry than there are clouds");
        goto cleanup;
    }

    nk_size_t const count = (nk_size_t)points_buffer.shape[0], clouds = (nk_size_t)offsets_buffer.shape[0] - 1;
    points = ensure_contiguous_buffer(points_buffer.buf, points_dtype, dtype, 2, points_buffer.shape,
                                      points_buffer.strides, count * 3);
    offsets = (nk_u32_t *)ensure_contiguous_buffer(offsets_buffer.buf, offsets_dtype, nk_u32_k, 1, offsets_buffer.shape,
                                                   offsets_buffer.strides, clouds + 1);
    if (PyErr_Occurred()) goto cleanup;
    // The kernels read as many points as the last offset names
    if (offsets[clouds] != count) {
        PyErr_Format(PyExc_ValueError, "offsets must end at the %zu points", (size_t)count);
        goto cleanup;
    }

    nk_shapes_pack_size_punned_t size_fn = NULL;
    nk_shapes_pack_punned_t pack_fn = NULL;
    nk_capability_t cap = nk_cap_serial_k;
    if (!check_status(nk_find_kernel_punned(nk_kernel_shapes_pack_size_k, dtype, capabilities,
                                            (nk_kernel_punned_t *)&size_fn, &cap)) ||
        !check_status(nk_find_kernel_punned(pack_kind, dtype, capabilities, (nk_kernel_punned_t *)&pack_fn, &cap)))
        goto cleanup;
    nk_workspace_t workspace;
    if (!check_status(size_fn(offsets, clouds, &workspace))) goto cleanup;
    Py_ssize_t const storage_bytes = (Py_ssize_t)workspace.device.fastest_bytes;
    Py_ssize_t const host_bytes = (Py_ssize_t)(workspace.host.fastest_bytes + nk_default_alignment_k - 1);
    if (into) {
        if (Py_SIZE((PyObject *)into) < host_bytes || shapes_device_bytes(into) < storage_bytes) {
            PyErr_SetString(PyExc_ValueError, "the pack holds fewer bytes than these clouds take");
            goto cleanup;
        }
        packed = into;
        Py_INCREF((PyObject *)packed);
    }
    else {
        storage = Tensor_new_unified(nk_u8_k, 1, &storage_bytes, nk_cap_cpus_k, NULL);
        if (!storage) goto cleanup;
        packed = PyObject_NewVar(ShapesPackedMatrix, ShapesPackedMatrixType, host_bytes);
        if (!packed) goto cleanup;
        packed->host = (nk_byte_t *)nk_size_round_up_to_multiple_((nk_size_t)packed->bytes, nk_default_alignment_k);
        packed->dtype = dtype;
        packed->storage = (PyObject *)storage;
        storage = NULL;
    }

    // At least one window, so a pack of no clouds still writes its host block
    nk_size_t const windows = clouds ? nk_min_of_two(stream.threads, clouds) : 1;
    shapes_pack_task_t const task = {.kernel = pack_fn,
                                     .points = points,
                                     .offsets = offsets,
                                     .clouds = clouds,
                                     .host = packed->host,
                                     .device = shapes_device(packed),
                                     .windows = windows,
                                     .stream = stream.handle};
    PyThreadState *save = PyEval_SaveThread();
    nk_status_t const status = nk_parallel_for_tiles(windows, stream.threads, shapes_pack_tile_, (void *)&task);
    PyEval_RestoreThread(save);
    if (!check_status(status)) Py_CLEAR(packed);

cleanup:
    Py_XDECREF((PyObject *)storage);
    if (points != points_buffer.buf) PyMem_Free(points);
    if (offsets != offsets_buffer.buf) PyMem_Free(offsets);
    PyBuffer_Release(&points_buffer);
    PyBuffer_Release(&offsets_buffer);
    return packing_result((PyObject *)packed, into != NULL);
}

/** Acquires @p object as a writable C-contiguous @p dtype buffer of @p rank and @p shape, or sets a
 *  Python error naming it @p name. */
static int shapes_output_buffer(PyObject *object, nk_dtype_t dtype, int rank, Py_ssize_t const *shape, char const *name,
                                Py_buffer *buffer, nk_buffer_backing_t *backing, int on_gpu) {
    if (!nk_py_buffer_from_object(object, PyBUF_RECORDS, on_gpu, buffer, backing)) {
        buffer->obj = NULL;
        return 0;
    }
    int valid = resolve_nk_dtype_in_py_buffer(buffer) == dtype && buffer->ndim == rank &&
                strides_are_c_contiguous(dtype, rank, buffer->shape, buffer->strides);
    for (int axis = 0; valid && axis != rank; ++axis) valid = buffer->shape[axis] == shape[axis];
    if (valid) return 1;
    PyBuffer_Release(buffer);
    PyErr_Format(PyExc_ValueError, "%s must be a writable C-contiguous %s buffer of shape [%zd,%zd%s", name,
                 nk_dtype_python_name(dtype), shape[0], shape[1], rank == 4 ? ",3,3]" : "]");
    return 0;
}

static int shapes_workspace_record(nk_kernel_kind_t workspace_kind, nk_dtype_t dtype, nk_size_t row_points,
                                   nk_size_t column_points, nk_capability_t capabilities, nk_stream_t stream,
                                   nk_workspace_t *workspace) {
    nk_shapes_packed_workspace_punned_t workspace_fn = NULL;
    nk_capability_t cap = nk_cap_serial_k;
    nk_status_t const found = nk_find_kernel_punned(workspace_kind, dtype, capabilities,
                                                    (nk_kernel_punned_t *)&workspace_fn, &cap);
    if (!check_status(found)) return 0;
    return check_status(workspace_fn(row_points, column_points, workspace, stream));
}

/** A many-to-many shape call cut into windows of rows, named as in @c nk_*_packed_*: window @c w
 *  scores the rows from rows_begin + w × rows ÷ windows up to rows_begin + (w + 1) × rows ÷ windows
 *  against every column, in its own @c workspace_stride bytes of @c workspace, within any @c limit
 *  its kind takes. */
typedef struct shapes_packed_task_t {
    nk_kernel_punned_t kernel;
    nk_kernel_kind_t kind;
    nk_scalar_buffer_t limit;
    ShapesPackedMatrix const *a;
    ShapesPackedMatrix const *b;
    nk_size_t rows_begin;
    nk_size_t rows;
    nk_byte_t *results;
    nk_size_t results_stride;
    nk_f32_t *rotations;
    nk_byte_t *workspace;
    nk_size_t workspace_bytes;
    nk_size_t workspace_stride;
    nk_size_t windows;
    nk_stream_t stream;
} shapes_packed_task_t;

static nk_status_t shapes_packed_tile_(nk_size_t tile_index, nk_size_t worker_index, void *context) {
    nk_unused_(worker_index);
    shapes_packed_task_t const *task = (shapes_packed_task_t const *)context;
    void const *a_host = task->a->host, *a_device = shapes_device(task->a);
    void const *b_host = task->b->host, *b_device = shapes_device(task->b);
    nk_size_t const begin = task->rows_begin + tile_index * task->rows / task->windows,
                    end = task->rows_begin + (tile_index + 1) * task->rows / task->windows;
    nk_size_t const stride = task->results_stride;
    void *workspace = task->workspace + tile_index * task->workspace_stride;
    if (task->kind == nk_kernel_rmsds_packed_k)
        return ((nk_rmsds_packed_punned_t)task->kernel)(a_host, a_device, b_host, b_device, task->results, stride,
                                                        begin, end, task->stream);
    if (task->kind == nk_kernel_hausdorffs_packed_k)
        return ((nk_hausdorffs_packed_punned_t)task->kernel)(a_host, a_device, b_host, b_device, task->results, stride,
                                                             begin, end, task->rotations, &task->limit, task->stream);
    if (task->kind == nk_kernel_chamfers_packed_k)
        return ((nk_chamfers_packed_punned_t)task->kernel)(a_host, a_device, b_host, b_device, task->results, stride,
                                                           begin, end, task->rotations, &task->limit, workspace,
                                                           task->workspace_bytes, task->stream);
    return ((nk_wassersteinprocrustes_packed_punned_t)task->kernel)(a_host, a_device, b_host, b_device, task->results,
                                                                    stride, begin, end, task->rotations, workspace,
                                                                    task->workspace_bytes, task->stream);
}

/** Scores every row cloud against every column cloud with the many-to-many kernel of @p kind, in a
 *  workspace sized by @p workspace_kind, or none when that is @c nk_kernel_unknown_k. */
static PyObject *shapes_packed_common(PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames, nk_kernel_kind_t kind,
                                      nk_kernel_kind_t workspace_kind) {
    char const *name = nk_kernel_name(kind);
    if (nargs != 2) {
        PyErr_Format(PyExc_TypeError, "%s() requires exactly 2 positional arguments: a, b", name);
        return NULL;
    }
    if (!PyObject_TypeCheck(args[0], ShapesPackedMatrixType) || !PyObject_TypeCheck(args[1], ShapesPackedMatrixType)) {
        PyErr_SetString(PyExc_TypeError, "a and b must be ShapesPackedMatrix");
        return NULL;
    }
    ShapesPackedMatrix *a = (ShapesPackedMatrix *)args[0];
    ShapesPackedMatrix *b = (ShapesPackedMatrix *)args[1];

    int const takes_limit = kind == nk_kernel_chamfers_packed_k || kind == nk_kernel_hausdorffs_packed_k;
    int const takes_workspace = workspace_kind != nk_kernel_unknown_k;
    int const takes_rotations = kind != nk_kernel_rmsds_packed_k;
    PyObject *rotations_object = NULL, *limit_object = NULL, *workspace_object = NULL, *out_object = NULL;
    PyObject *rows_begin_object = NULL, *rows_end_object = NULL;
    nk_capability_t capabilities = nk_cap_cpus_k;
    nk_stream_or_threads_t stream = {NULL, 0};
    Py_ssize_t const nkw = kwnames ? PyTuple_Size(kwnames) : 0;
    for (Py_ssize_t i = 0; i < nkw; i++) {
        PyObject *key = PyTuple_GetItem(kwnames, i);
        if (takes_rotations && PyUnicode_CompareWithASCIIString(key, "rotations") == 0) {
            if (args[nargs + i] != Py_None) rotations_object = args[nargs + i];
        }
        else if (takes_limit && PyUnicode_CompareWithASCIIString(key, "limit") == 0) {
            if (args[nargs + i] != Py_None) limit_object = args[nargs + i];
        }
        else if (takes_workspace && PyUnicode_CompareWithASCIIString(key, "workspace") == 0) {
            if (args[nargs + i] != Py_None) workspace_object = args[nargs + i];
        }
        else if (PyUnicode_CompareWithASCIIString(key, "out") == 0) {
            if (args[nargs + i] != Py_None) out_object = args[nargs + i];
        }
        else if (PyUnicode_CompareWithASCIIString(key, "rows_begin") == 0) {
            if (args[nargs + i] != Py_None) rows_begin_object = args[nargs + i];
        }
        else if (PyUnicode_CompareWithASCIIString(key, "rows_end") == 0) {
            if (args[nargs + i] != Py_None) rows_end_object = args[nargs + i];
        }
        else if (!parse_dispatch_keyword(key, args[nargs + i], &capabilities, &stream)) return NULL;
    }

    if (a->dtype != b->dtype) {
        PyErr_Format(PyExc_TypeError, "dtype mismatch: a is '%s' but b is '%s'", nk_dtype_to_pybuffer_typestr(a->dtype),
                     nk_dtype_to_pybuffer_typestr(b->dtype));
        return NULL;
    }
    nk_capability_t const gpu = capabilities & nk_cap_gpus_k;
    int const on_gpu = gpu != 0;
    capabilities = on_gpu ? gpu : capabilities & nk_cap_cpus_k;
    if (!settle_stream(capabilities, &stream)) return NULL;
    nk_dtype_t const dtype = a->dtype;
    nk_dtype_t const out_dtype = nk_kernel_output_dtype(kind, dtype);

    nk_kernel_punned_t kernel = NULL;
    nk_capability_t cap = nk_cap_serial_k;
    if (!check_status(nk_find_kernel_punned(kind, dtype, capabilities, &kernel, &cap))) return NULL;

    nk_f64_t const requested_limit = limit_object ? PyFloat_AsDouble(limit_object) : NUMKONG_F64_INF;
    if (limit_object && PyErr_Occurred()) return NULL;

    nk_size_t rows, columns, row_points, column_points;
    nk_shapes_packed_shape(a->host, &rows, &row_points, NULL);
    nk_shapes_packed_shape(b->host, &columns, &column_points, NULL);
    Py_ssize_t const rows_begin = rows_begin_object ? PyLong_AsSsize_t(rows_begin_object) : 0;
    if (rows_begin == -1 && PyErr_Occurred()) return NULL;
    Py_ssize_t const rows_end = rows_end_object ? PyLong_AsSsize_t(rows_end_object) : (Py_ssize_t)rows;
    if (rows_end == -1 && PyErr_Occurred()) return NULL;
    if (rows_begin < 0 || rows_begin > rows_end || rows_end > (Py_ssize_t)rows) {
        PyErr_Format(PyExc_IndexError, "%s needs 0 <= rows_begin <= rows_end <= %zu", name, (size_t)rows);
        return NULL;
    }
    nk_size_t const ranged = (nk_size_t)(rows_end - rows_begin);
    nk_workspace_t workspace = {0};
    if (takes_workspace && !shapes_workspace_record(workspace_kind, a->dtype, row_points, column_points, capabilities,
                                                    stream.handle, &workspace))
        return NULL;
    if (on_gpu && !out_object) {
        PyErr_Format(PyExc_ValueError, "%s on a GPU needs out=, a buffer its device reaches", name);
        return NULL;
    }

    Py_ssize_t const shape[4] = {(Py_ssize_t)rows, (Py_ssize_t)columns, 3, 3};
    Py_buffer rotations, out;
    nk_buffer_backing_t rotations_backing, out_backing;
    rotations.obj = out.obj = NULL;
    nk_py_workspace_t scratch = {.data = NULL};
    Tensor *distances = NULL;
    PyObject *returned = NULL;
    nk_status_t status = nk_success_k;
    if (rotations_object && !shapes_output_buffer(rotations_object, nk_f32_k, 4, shape, "rotations", &rotations,
                                                  &rotations_backing, on_gpu))
        goto cleanup;
    if (out_object && !shapes_output_buffer(out_object, out_dtype, 2, shape, "out", &out, &out_backing, on_gpu))
        goto cleanup;
    if (!out_object) distances = Tensor_new(out_dtype, 2, shape);
    if (!out_object && !distances) goto cleanup;
    if (distances && ranged != rows) memset(distances->data, 0, rows * columns * nk_dtype_bytes_per_value(out_dtype));

    // Each window solves in its own workspace, so there are no more windows than workers, and a
    // GPU parallelizes every pair itself in one launch rather than the thread pool
    nk_size_t const windows = on_gpu ? 1 : nk_min_of_two(stream.threads, ranged);
    if (!nk_py_workspace_open(&scratch, workspace_object,
                              nk_py_workspace_span(workspace.device.smallest_bytes, windows), capabilities))
        goto cleanup;

    // An empty Tensor holds no data pointer for the kernel to write through
    if (ranged && columns) {
        nk_scalar_buffer_t limit;
        if (out_dtype == nk_f32_k) limit.f32 = (nk_f32_t)requested_limit;
        else limit.f64 = requested_limit;
        shapes_packed_task_t task = {.kernel = kernel,
                                     .kind = kind,
                                     .limit = limit,
                                     .a = a,
                                     .b = b,
                                     .rows_begin = (nk_size_t)rows_begin,
                                     .rows = ranged,
                                     .results = out_object ? out.buf : distances->data,
                                     .results_stride = columns * nk_dtype_bytes_per_value(out_dtype),
                                     .rotations = rotations_object ? rotations.buf : NULL,
                                     .windows = windows,
                                     .stream = stream.handle};
        PyThreadState *save = PyEval_SaveThread();
        status = nk_py_workspace_begin(&scratch, workspace, windows, capabilities, stream.handle);
        task.workspace = scratch.data, task.workspace_bytes = task.workspace_stride = scratch.slot_bytes;
        if (status == nk_success_k)
            status = on_gpu ? shapes_packed_tile_(0, 0, &task)
                            : nk_parallel_for_tiles(windows, stream.threads, shapes_packed_tile_, &task);
        nk_py_workspace_end(&scratch, stream.handle);
        PyEval_RestoreThread(save);
    }
    if (check_status(status)) returned = out_object ? out_object : (PyObject *)distances;
    Py_XINCREF(returned);

cleanup:
    nk_py_workspace_close(&scratch);
    PyBuffer_Release(&rotations);
    PyBuffer_Release(&out);
    Py_XDECREF((PyObject *)distances);
    return returned;
}

/** Answers the @c Workspace a @c workspace= takes between the clouds of two packed sets, across the
 *  min(threads, rows) aligned windows a CPU @c stream= cuts the rows into. */
static PyObject *shapes_packed_workspace_common(PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames,
                                                nk_kernel_kind_t workspace_kind) {
    if (nargs != 2) {
        PyErr_Format(PyExc_TypeError, "%s() requires exactly 2 positional arguments: a, b",
                     nk_kernel_name(workspace_kind));
        return NULL;
    }
    if (!PyObject_TypeCheck(args[0], ShapesPackedMatrixType) || !PyObject_TypeCheck(args[1], ShapesPackedMatrixType)) {
        PyErr_SetString(PyExc_TypeError, "a and b must be ShapesPackedMatrix");
        return NULL;
    }
    ShapesPackedMatrix *a = (ShapesPackedMatrix *)args[0];
    ShapesPackedMatrix *b = (ShapesPackedMatrix *)args[1];
    nk_capability_t capabilities = nk_cap_cpus_k;
    nk_stream_or_threads_t stream = {NULL, 0};
    Py_ssize_t const nkw = kwnames ? PyTuple_Size(kwnames) : 0;
    for (Py_ssize_t i = 0; i < nkw; i++) {
        PyObject *key = PyTuple_GetItem(kwnames, i);
        if (!parse_dispatch_keyword(key, args[nargs + i], &capabilities, &stream)) return NULL;
    }
    nk_capability_t const gpu = capabilities & nk_cap_gpus_k;
    capabilities = gpu ? gpu : capabilities & nk_cap_cpus_k;
    if (!settle_stream(capabilities, &stream)) return NULL;
    if (a->dtype != b->dtype) {
        PyErr_Format(PyExc_TypeError, "dtype mismatch: a is '%s' but b is '%s'", nk_dtype_to_pybuffer_typestr(a->dtype),
                     nk_dtype_to_pybuffer_typestr(b->dtype));
        return NULL;
    }
    nk_size_t rows, row_points, column_points;
    nk_shapes_packed_shape(a->host, &rows, &row_points, NULL);
    nk_shapes_packed_shape(b->host, NULL, &column_points, NULL);
    nk_workspace_t workspace;
    if (!shapes_workspace_record(workspace_kind, a->dtype, row_points, column_points, capabilities, stream.handle,
                                 &workspace))
        return NULL;
    nk_size_t const windows = capabilities & nk_cap_gpus_k ? 1 : nk_min_of_two(stream.threads, rows);
    return workspace_from_record(&workspace, windows);
}

char const doc_chamfers_packed_workspace[] =                                                         //
    "chamfers_packed_workspace(a, b, /, *, stream=None) -> Workspace\n\n"                            //
    "The workspace= that chamfers_packed(a, b, stream=stream) takes, sized for the largest clouds\n" //
    "of a and b, any buffer alignment included, and a Workspace of zeros when it takes none.\n"      //
    "capabilities= sizes it for that mask, defaulting to the CPUs.\n\n"                              //
    "Signature:\n"                                                                                   //
    "  >>> def chamfers_packed_workspace(a, b, /, *, stream=None) -> Workspace: ...";

PyObject *api_chamfers_packed_workspace(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    nk_unused_(self);
    return shapes_packed_workspace_common(args, nargs, kwnames, nk_kernel_chamfers_packed_workspace_k);
}

char const doc_wassersteinprocrustes_packed_workspace[] =                              //
    "wassersteinprocrustes_packed_workspace(a, b, /, *, stream=None) -> Workspace\n\n" //
    "The workspace= wassersteinprocrustes_packed() takes, as in\n"                     //
    "chamfers_packed_workspace().\n\n"                                                 //
    "Signature:\n"                                                                     //
    "  >>> def wassersteinprocrustes_packed_workspace(a, b, /, *, stream=None) -> Workspace: ...";

PyObject *api_wassersteinprocrustes_packed_workspace(PyObject *self, PyObject *const *args, Py_ssize_t nargs,
                                                     PyObject *kwnames) {
    nk_unused_(self);
    return shapes_packed_workspace_common(args, nargs, kwnames, nk_kernel_wassersteinprocrustes_packed_workspace_k);
}

char const doc_gromovwassersteins_packed_workspace[] =                              //
    "gromovwassersteins_packed_workspace(a, b, /, *, stream=None) -> Workspace\n\n" //
    "The workspace= gromovwassersteins_packed() takes, as in\n"                     //
    "chamfers_packed_workspace().\n\n"                                              //
    "Signature:\n"                                                                  //
    "  >>> def gromovwassersteins_packed_workspace(a, b, /, *, stream=None) -> Workspace: ...";

PyObject *api_gromovwassersteins_packed_workspace(PyObject *self, PyObject *const *args, Py_ssize_t nargs,
                                                  PyObject *kwnames) {
    nk_unused_(self);
    return shapes_packed_workspace_common(args, nargs, kwnames, nk_kernel_gromovwassersteins_packed_workspace_k);
}

char const doc_warpingprocrustes_packed_workspace[] =                              //
    "warpingprocrustes_packed_workspace(a, b, /, *, stream=None) -> Workspace\n\n" //
    "The workspace= warpingprocrustes_packed() takes, as in\n"                     //
    "chamfers_packed_workspace().\n\n"                                             //
    "Signature:\n"                                                                 //
    "  >>> def warpingprocrustes_packed_workspace(a, b, /, *, stream=None) -> Workspace: ...";

PyObject *api_warpingprocrustes_packed_workspace(PyObject *self, PyObject *const *args, Py_ssize_t nargs,
                                                 PyObject *kwnames) {
    nk_unused_(self);
    return shapes_packed_workspace_common(args, nargs, kwnames, nk_kernel_warpingprocrustes_packed_workspace_k);
}

char const doc_rmsds_packed[] =                                                                      //
    "rmsds_packed(a, b, /, *, out=None, rows_begin=0, rows_end=None, stream=None) -> Tensor\n\n"     //
    "Superposed RMSDs between every cloud of a and every cloud of b, point i matching\n"             //
    "point i under the best rotation. Every pack must hold the same number of points.\n\n"           //
    "Args:\n"                                                                                        //
    "  a (ShapesPackedMatrix): Row clouds.\n"                                                        //
    "  b (ShapesPackedMatrix): Column clouds, packed in the same dtype.\n"                           //
    "  out (array_like, optional): Writable C-contiguous [rows,columns] buffer of the\n"             //
    "    output dtype, returned in place of a new Tensor.\n"                                         //
    "  rows_begin (int, optional): First row cloud to score, defaulting to 0.\n"                     //
    "  rows_end (int, optional): Row cloud to stop before, defaulting to every row. The\n"           //
    "    rows outside the range keep what out= held, or zeros in a new Tensor.\n"                    //
    "  stream (Stream, optional): A GPU stream to queue on, a Stream.cpu() of threads, or None.\n\n" //
    "With capabilities=gpu, packs from a.copy(capabilities=gpu) run on that GPU in one\n"            //
    "launch. There out= is required, and the outputs are Tensor.copy(capabilities=gpu),\n"           //
    "DLPack GPU Tensors or buffers over managed or pinned memory; Metal takes only the\n"            //
    "first, and float16 packs only. The runtime checks each per call, raising\n"                     //
    "BufferError for memory the device cannot reach.\n\n"                                            //
    "Returns:\n"                                                                                     //
    "  Tensor: The [rows,columns] distances, float32 for float16 packs and float64\n"                //
    "    for the others.\n\n"                                                                        //
    "Signature:\n"                                                                                   //
    "  >>> def rmsds_packed(a, b, /, *, out=None, rows_begin=0, rows_end=None,\n"                    //
    "  ...                  stream=None) -> Tensor: ...";

PyObject *api_rmsds_packed(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    nk_unused_(self);
    return shapes_packed_common(args, nargs, kwnames, nk_kernel_rmsds_packed_k, nk_kernel_unknown_k);
}

char const doc_hausdorffs_packed[] =                                                                 //
    "hausdorffs_packed(a, b, /, *, rotations=None, limit=None, out=None, "                           //
    "rows_begin=0, rows_end=None, stream=None) -> Tensor\n\n"                                        //
    "Hausdorff distances between every cloud of a and every cloud of b.\n\n"                         //
    "Each is max(maxᵢ minⱼ ‖aᵢ − S·bⱼ‖, maxⱼ minᵢ ‖aᵢ − S·bⱼ‖), the best of the 8\n"                 //
    "sign flips S of the principal axes, zero between two empty clouds and infinite\n"               //
    "between an empty and a non-empty one.\n\n"                                                      //
    "Args:\n"                                                                                        //
    "  a (ShapesPackedMatrix): Row clouds.\n"                                                        //
    "  b (ShapesPackedMatrix): Column clouds, packed in the same dtype.\n"                           //
    "  rotations (array_like, optional): Writable C-contiguous float32 buffer of\n"                  //
    "    shape [rows,columns,3,3] that receives the rotations taking each column\n"                  //
    "    cloud onto each row cloud, aᵢ ≈ R × (bⱼ − b̄) + ā.\n"                                        //
    "  limit (float, optional): Distances up to it are exact; past it, a pair may stop\n"            //
    "    early and report a lower bound that also lies past it, with that bound's flip\n"            //
    "    in rotations. None scores every pair exactly.\n"                                            //
    "  out (array_like, optional): As in rmsds_packed().\n"                                          //
    "  rows_begin, rows_end (int, optional): As in rmsds_packed().\n"                                //
    "  stream (Stream, optional): A GPU stream to queue on, a Stream.cpu() of threads, or None.\n\n" //
    "Returns:\n"                                                                                     //
    "  Tensor: The [rows,columns] distances, float32 for float16 packs and float64\n"                //
    "    for the others.\n\n"                                                                        //
    "Signature:\n"                                                                                   //
    "  >>> def hausdorffs_packed(a, b, /, *, rotations=None, limit=None, out=None,\n"                //
    "  ...                       rows_begin=0, rows_end=None,\n"                                     //
    "  ...                       stream=None) -> Tensor: ...";

PyObject *api_hausdorffs_packed(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    nk_unused_(self);
    return shapes_packed_common(args, nargs, kwnames, nk_kernel_hausdorffs_packed_k, nk_kernel_unknown_k);
}

char const doc_chamfers_packed[] =                                                                     //
    "chamfers_packed(a, b, /, *, rotations=None, limit=None, workspace=None, out=None, "               //
    "rows_begin=0, rows_end=None, stream=None) -> Tensor\n\n"                                          //
    "Chamfer distances between every cloud of a and every cloud of b.\n\n"                             //
    "Each is ½ × (meanᵢ minⱼ ‖aᵢ − S·bⱼ‖ + meanⱼ minᵢ ‖aᵢ − S·bⱼ‖), the best of the 8\n"               //
    "sign flips S of the principal axes, with the empty-cloud convention of\n"                         //
    "hausdorffs_packed().\n\n"                                                                         //
    "Args:\n"                                                                                          //
    "  a (ShapesPackedMatrix): Row clouds.\n"                                                          //
    "  b (ShapesPackedMatrix): Column clouds, packed in the same dtype.\n"                             //
    "  rotations (array_like, optional): As in hausdorffs_packed().\n"                                 //
    "  limit (float, optional): As in hausdorffs_packed().\n"                                          //
    "  workspace (buffer, optional): Writable contiguous scratch the call's device reaches, at\n"      //
    "    least `device.smallest_bytes` of `chamfers_packed_workspace(a, b, stream=stream)`. With it\n" //
    "    the call allocates nothing and, on a GPU, enqueues and returns; without it the call\n"        //
    "    allocates `device.fastest_bytes` itself, and on a GPU waits on the device to free it.\n"      //
    "  out (array_like, optional): As in rmsds_packed().\n"                                            //
    "  rows_begin, rows_end (int, optional): As in rmsds_packed().\n"                                  //
    "  stream (Stream, optional): A GPU stream to queue on, a Stream.cpu() of threads, or None.\n\n"   //
    "Returns:\n"                                                                                       //
    "  Tensor: The [rows,columns] distances, float32 for float16 packs and float64\n"                  //
    "    for the others.\n\n"                                                                          //
    "Signature:\n"                                                                                     //
    "  >>> def chamfers_packed(a, b, /, *, rotations=None, limit=None, workspace=None,\n"              //
    "  ...                     out=None, rows_begin=0, rows_end=None,\n"                               //
    "  ...                     stream=None) -> Tensor: ...";

PyObject *api_chamfers_packed(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    nk_unused_(self);
    return shapes_packed_common(args, nargs, kwnames, nk_kernel_chamfers_packed_k,
                                nk_kernel_chamfers_packed_workspace_k);
}

char const doc_wassersteinprocrustes_packed[] =                                                         //
    "wassersteinprocrustes_packed(a, b, /, *, rotations=None, workspace=None, "                         //
    "out=None, rows_begin=0, rows_end=None, stream=None) -> Tensor\n\n"                                 //
    "Wasserstein-Procrustes distances between every cloud of a and every cloud of b.\n\n"               //
    "Each is the root mean squared distance of the exact optimal transport plan\n"                      //
    "between uniform weights, after the rotation or reflection minimizing it,\n"                        //
    "alternated from each of the 8 sign flips of the principal axes. On equal sizes\n"                  //
    "it is at most the Kabsch RMSD of a known correspondence, and equals it when\n"                     //
    "that correspondence is an optimal plan. The empty-cloud convention matches\n"                      //
    "chamfers_packed(), and workspace= or the call supplies each window's scratch.\n\n"                 //
    "Args:\n"                                                                                           //
    "  a (ShapesPackedMatrix): Row clouds.\n"                                                           //
    "  b (ShapesPackedMatrix): Column clouds, packed in the same dtype.\n"                              //
    "  rotations (array_like, optional): As in hausdorffs_packed().\n"                                  //
    "  workspace (buffer, optional): Writable contiguous scratch the call's device reaches, at\n"       //
    "    least `device.smallest_bytes` of `wassersteinprocrustes_packed_workspace(a, b,\n"              //
    "    stream=stream)`. With it the call allocates nothing and, on a GPU, enqueues and\n"             //
    "    returns; without it the call allocates `device.fastest_bytes` itself, and on a GPU waits on\n" //
    "    the device to free it.\n"                                                                      //
    "  out (array_like, optional): As in rmsds_packed().\n"                                             //
    "  rows_begin, rows_end (int, optional): As in rmsds_packed().\n"                                   //
    "  stream (Stream, optional): A GPU stream to queue on, a Stream.cpu() of threads, or None.\n\n"    //
    "Returns:\n"                                                                                        //
    "  Tensor: The [rows,columns] distances, float32 for float16 packs and float64\n"                   //
    "    for the others.\n\n"                                                                           //
    "Signature:\n"                                                                                      //
    "  >>> def wassersteinprocrustes_packed(a, b, /, *, rotations=None, workspace=None,\n"              //
    "  ...     out=None, rows_begin=0, rows_end=None,\n"                                                //
    "  ...     stream=None) -> Tensor: ...";

PyObject *api_wassersteinprocrustes_packed(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    nk_unused_(self);
    return shapes_packed_common(args, nargs, kwnames, nk_kernel_wassersteinprocrustes_packed_k,
                                nk_kernel_wassersteinprocrustes_packed_workspace_k);
}

char const doc_gromovwassersteins_packed[] =                                                            //
    "gromovwassersteins_packed(a, b, /, *, rotations=None, workspace=None, "                            //
    "out=None, rows_begin=0, rows_end=None, stream=None) -> Tensor\n\n"                                 //
    "Gromov-Wasserstein distances between every cloud of a and every cloud of b.\n\n"                   //
    "Each compares the two clouds' own distance matrices under the best transport\n"                    //
    "plan a fixed budget of Frank-Wolfe steps finds from the Wasserstein-Procrustes\n"                  //
    "plans and the product plan, ½ · √Σᵢⱼₖₗ (‖aᵢ − aₖ‖ − ‖bⱼ − bₗ‖)² · Pᵢⱼ · Pₖₗ. The\n"                //
    "rotation is the orthogonal Procrustes fit of that plan. The empty-cloud\n"                         //
    "convention matches chamfers_packed(), and every window's workspace comes from\n"                   //
    "workspace= or the call.\n\n"                                                                       //
    "Args:\n"                                                                                           //
    "  a (ShapesPackedMatrix): Row clouds.\n"                                                           //
    "  b (ShapesPackedMatrix): Column clouds, packed in the same dtype.\n"                              //
    "  rotations (array_like, optional): As in hausdorffs_packed().\n"                                  //
    "  workspace (buffer, optional): Writable contiguous scratch the call's device reaches, at\n"       //
    "    least `device.smallest_bytes` of `gromovwassersteins_packed_workspace(a, b,\n"                 //
    "    stream=stream)`. With it the call allocates nothing and, on a GPU, enqueues and\n"             //
    "    returns; without it the call allocates `device.fastest_bytes` itself, and on a GPU waits on\n" //
    "    the device to free it.\n"                                                                      //
    "  out (array_like, optional): As in rmsds_packed().\n"                                             //
    "  rows_begin, rows_end (int, optional): As in rmsds_packed().\n"                                   //
    "  stream (Stream, optional): A GPU stream to queue on, a Stream.cpu() of threads, or None.\n\n"    //
    "Returns:\n"                                                                                        //
    "  Tensor: The [rows,columns] distances, float32 for float16 packs and float64\n"                   //
    "    for the others.\n\n"                                                                           //
    "Signature:\n"                                                                                      //
    "  >>> def gromovwassersteins_packed(a, b, /, *, rotations=None, workspace=None,\n"                 //
    "  ...     out=None, rows_begin=0, rows_end=None,\n"                                                //
    "  ...     stream=None) -> Tensor: ...";

PyObject *api_gromovwassersteins_packed(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    nk_unused_(self);
    return shapes_packed_common(args, nargs, kwnames, nk_kernel_gromovwassersteins_packed_k,
                                nk_kernel_gromovwassersteins_packed_workspace_k);
}

char const doc_warpingprocrustes_packed[] =                                                             //
    "warpingprocrustes_packed(a, b, /, *, rotations=None, workspace=None, "                             //
    "out=None, rows_begin=0, rows_end=None, stream=None) -> Tensor\n\n"                                 //
    "Warping-Procrustes distances between every chain of a and every chain of b.\n\n"                   //
    "Each pair, taken in its canonical order so the result is symmetric, starts from\n"                 //
    "the 4 proper axis flips of the packed frames, and each start runs 3 rounds of an\n"                //
    "anchored warping path over the squared residuals and a proper rigid fit over it.\n"                //
    "The distance is the root of the least residual, zero between two empty chains\n"                   //
    "and infinite between an empty and a non-empty one.\n\n"                                            //
    "Args:\n"                                                                                           //
    "  a (ShapesPackedMatrix): Row chains, packed by ShapesPackedMatrix() in point order.\n"            //
    "  b (ShapesPackedMatrix): Column chains, packed in the same dtype.\n"                              //
    "  rotations (array_like, optional): As in hausdorffs_packed().\n"                                  //
    "  workspace (buffer, optional): Writable contiguous scratch the call's device reaches, at\n"       //
    "    least `device.smallest_bytes` of `warpingprocrustes_packed_workspace(a, b, stream=stream)`.\n" //
    "    With it the call allocates nothing and, on a GPU, enqueues and returns; without it the\n"      //
    "    call allocates `device.fastest_bytes` itself, and on a GPU waits on the device to free it.\n"  //
    "  out (array_like, optional): As in rmsds_packed().\n"                                             //
    "  rows_begin, rows_end (int, optional): As in rmsds_packed().\n"                                   //
    "  stream (Stream, optional): A GPU stream to queue on, a Stream.cpu() of threads, or None.\n\n"    //
    "Returns:\n"                                                                                        //
    "  Tensor: The [rows,columns] distances, float32 for float16 packs and float64\n"                   //
    "    for the others.\n\n"                                                                           //
    "Signature:\n"                                                                                      //
    "  >>> def warpingprocrustes_packed(a, b, /, *, rotations=None, workspace=None,\n"                  //
    "  ...     out=None, rows_begin=0, rows_end=None,\n"                                                //
    "  ...     stream=None) -> Tensor: ...";

PyObject *api_warpingprocrustes_packed(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    nk_unused_(self);
    return shapes_packed_common(args, nargs, kwnames, nk_kernel_warpingprocrustes_packed_k,
                                nk_kernel_warpingprocrustes_packed_workspace_k);
}
