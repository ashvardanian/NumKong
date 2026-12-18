/**
 *  @file python/alignments.h
 *  @author Ash Vardanian
 *  @date November 30, 2026
 *  @brief Python bindings for alignments, dynamic time warping and superpositions of chains.
 */
#ifndef NUMKONG_PYTHON_ALIGNMENTS_H
#define NUMKONG_PYTHON_ALIGNMENTS_H

#include "numkong.h" // `PyObject`

#ifdef __cplusplus
extern "C" {
#endif

PyObject *api_alignment(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames);
PyObject *api_warping(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames);
PyObject *api_superposition(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames);
PyObject *api_alignment_workspace(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames);

extern char const doc_alignment[];
extern char const doc_warping[];
extern char const doc_superposition[];
extern char const doc_alignment_workspace[];

#ifdef __cplusplus
}
#endif

#endif // NUMKONG_PYTHON_ALIGNMENTS_H
