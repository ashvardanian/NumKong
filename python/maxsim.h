/**
 *  @file python/maxsim.h
 *  @author Ash Vardanian
 *  @date March 9, 2026
 *  @brief MaxSim late-interaction declarations for NumKong Python bindings.
 *
 *  Declares the MaxSimPackedMatrix type and API functions for MaxSim, ColBERT late-interaction
 *  scoring, used by the Python module.
 */
#ifndef NUMKONG_PYTHON_MAXSIM_H
#define NUMKONG_PYTHON_MAXSIM_H

#include "numkong.h"

#ifdef __cplusplus
extern "C" {
#endif

/** Pre-packed matrix for MaxSim late-interaction scoring. */
typedef struct MaxSimPackedMatrix {
    PyObject_HEAD nk_dtype_t dtype;
    nk_size_t vectors;
    nk_size_t depth;

    /** The mask that packed it; later calls default to it, as only that mask reads the layout. */
    nk_capability_t capabilities;
    char start[];
} MaxSimPackedMatrix;

extern PyTypeObject *MaxSimPackedMatrixType;
extern PyType_Spec MaxSimPackedMatrix_spec;

PyObject *api_maxsim_pack(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames);
PyObject *api_maxsim_packed(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames);
PyObject *api_maxsim(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames);

extern char const doc_maxsim_pack[];
extern char const doc_maxsim_packed[];
extern char const doc_maxsim[];

#ifdef __cplusplus
}
#endif

#endif // NUMKONG_PYTHON_MAXSIM_H
