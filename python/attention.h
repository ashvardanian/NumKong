/**
 *  @file python/attention.h
 *  @author Ash Vardanian
 *  @date July 6, 2026
 *  @brief Ragged attention API declarations for NumKong Python bindings.
 */
#ifndef NUMKONG_PYTHON_ATTENTION_H
#define NUMKONG_PYTHON_ATTENTION_H

#include "numkong.h" // `PyObject`

/**
 *  @brief Key and value cache for ragged scaled dot-product attention.
 *
 *  @c attention_pack creates a @c PackedBuffer whose header records the KV head count, depth
 *  and segment directory. A segment's offsets delimit its reserved slots and its length counts
 *  the keys in use. The gradients span the reserved slots, including space left for appends.
 */
extern PyTypeObject *AttentionPackedMatrixType;
extern PyType_Spec AttentionPackedMatrix_spec;

/** Pack ragged K/V token matrices into a backend-opaque KV-cache blob. */
PyObject *api_attention_pack(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames);

/** Ragged scaled-dot-product attention against a pre-packed KV-cache, under a band of keys. */
PyObject *api_attention_packed(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames);

/** Gradients of ragged attention with respect to its queries, keys and values. */
PyObject *api_attention_packed_gradients(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames);

/** The workspace= of @c attention_packed for these operands. */
PyObject *api_attention_packed_workspace(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames);

/** The workspace= of @c attention_packed_gradients for these operands. */
PyObject *api_attention_packed_gradients_workspace(PyObject *self, PyObject *const *args, Py_ssize_t nargs,
                                                   PyObject *kwnames);

/** NeoX split-half rotary position embedding, RoPE, separate aliasable output. */
PyObject *api_attention_rope(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames);

extern char const doc_attention_pack[];
extern char const doc_attention_packed[];
extern char const doc_attention_packed_gradients[];
extern char const doc_attention_packed_workspace[];
extern char const doc_attention_packed_gradients_workspace[];
extern char const doc_attention_rope[];

#endif // NUMKONG_PYTHON_ATTENTION_H
