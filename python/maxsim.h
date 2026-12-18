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

#include "numkong.h" // `PyObject`

#ifdef __cplusplus
extern "C" {
#endif

/** Query or document vectors packed for late-interaction scoring. The packed header supplies
 *  the vector count and depth. The variable-sized Python object owns @c Py_SIZE bytes of pack
 *  storage, including the header and the data used to screen and refine candidate matches. */
typedef struct MaxSimPackedMatrix {
    PyObject_VAR_HEAD

    /** Element type of the original vectors, selecting the matching shape reader. */
    nk_dtype_t dtype;

    /** Inline storage aligned for the header's 64-bit fields. */
    nk_align_(8) nk_byte_t start[];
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
