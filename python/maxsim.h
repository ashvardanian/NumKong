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

extern PyTypeObject *MaxSimPackedMatrixType;
extern PyType_Spec MaxSimPackedMatrix_spec;

PyObject *api_maxsim_packed(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames);

extern char const doc_maxsim_packed[];

#ifdef __cplusplus
}
#endif

#endif // NUMKONG_PYTHON_MAXSIM_H
