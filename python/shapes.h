/**
 *  @file python/shapes.h
 *  @author Ash Vardanian
 *  @date February 19, 2026
 *  @brief Many-to-many shape distance declarations for NumKong Python bindings.
 *
 *  Declares the ShapesPackedMatrix type and the API functions packing point clouds and scoring
 *  every packed cloud of one set against every packed cloud of another.
 */
#ifndef NUMKONG_PYTHON_SHAPES_H
#define NUMKONG_PYTHON_SHAPES_H

#include "numkong.h" // `PyObject`

#ifdef __cplusplus
extern "C" {
#endif

/** Point clouds packed onto their principal axes. */
typedef struct ShapesPackedMatrix {
    PyObject_VAR_HEAD

    /** Input dtype of every pack, f16, f32 or f64. */
    nk_dtype_t dtype;

    /** The Tensor holding the device block, which kernels read. */
    PyObject *storage;

    /** The host block of sizes and poses, on an @c nk_default_alignment_k boundary in @c bytes. */
    nk_byte_t *host;

    /** The object's variable size, one byte short of an alignment past the host block. */
    nk_byte_t bytes[];
} ShapesPackedMatrix;

extern PyTypeObject *ShapesPackedMatrixType;
extern PyType_Spec ShapesPackedMatrix_spec;

PyObject *api_shapes_pack(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames);
PyObject *api_shapes_pack_normalized(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames);
PyObject *api_rmsds_packed(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames);
PyObject *api_hausdorffs_packed(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames);
PyObject *api_chamfers_packed(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames);
PyObject *api_wassersteinprocrustes_packed(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames);
PyObject *api_gromovwassersteins_packed(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames);
PyObject *api_warpingprocrustes_packed(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames);
PyObject *api_chamfers_packed_workspace(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames);
PyObject *api_wassersteinprocrustes_packed_workspace(PyObject *self, PyObject *const *args, Py_ssize_t nargs,
                                                     PyObject *kwnames);
PyObject *api_gromovwassersteins_packed_workspace(PyObject *self, PyObject *const *args, Py_ssize_t nargs,
                                                  PyObject *kwnames);
PyObject *api_warpingprocrustes_packed_workspace(PyObject *self, PyObject *const *args, Py_ssize_t nargs,
                                                 PyObject *kwnames);

extern char const doc_shapes_pack[];
extern char const doc_shapes_pack_normalized[];
extern char const doc_rmsds_packed[];
extern char const doc_hausdorffs_packed[];
extern char const doc_chamfers_packed[];
extern char const doc_wassersteinprocrustes_packed[];
extern char const doc_gromovwassersteins_packed[];
extern char const doc_warpingprocrustes_packed[];
extern char const doc_chamfers_packed_workspace[];
extern char const doc_wassersteinprocrustes_packed_workspace[];
extern char const doc_gromovwassersteins_packed_workspace[];
extern char const doc_warpingprocrustes_packed_workspace[];

#ifdef __cplusplus
}
#endif

#endif // NUMKONG_PYTHON_SHAPES_H
