/**
 *  @file python/each.h
 *  @author Ash Vardanian
 *  @date February 19, 2026
 *  @brief Elementwise operation declarations for NumKong Python bindings.
 *
 *  Forward declarations for all api_* elementwise functions and their documentation strings.
 */
#ifndef NUMKONG_PYTHON_EACH_H
#define NUMKONG_PYTHON_EACH_H

#include "numkong.h" // `PyObject`

#ifdef __cplusplus
extern "C" {
#endif

/** Compute fused multiply-add: alpha*a*b + beta*c. */
PyObject *api_fma(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames);

/** Compute blend: alpha*a + beta*b. */
PyObject *api_blend(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames);

/** Scale a tensor: alpha*a + beta. */
PyObject *api_scale(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames);

/** Elementwise addition of two tensors or a tensor and a scalar. */
PyObject *api_add(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames);

/** Elementwise multiplication of two tensors or a tensor and a scalar. */
PyObject *api_multiply(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames);

/** Grouped RMSNorm: y = x * rsqrt(mean(x^2) + epsilon) * gamma. */
PyObject *api_rmsnorm(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames);

/** Grouped RMSNorm of dot products into the dtype they multiplied. */
PyObject *api_rmscast(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames);

/** Fused SwiGLU: y = silu(gate) * up, up=None gives plain SiLU. */
PyObject *api_swiglu(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames);

/** Gradients of the fused SwiGLU for its gate and up, in F32. */
PyObject *api_swiglu_gradients(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames);

/** Gradients of the grouped RMSNorm for its input and gain, in F32. */
PyObject *api_rmsnorm_gradients(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames);

/** Softmax cross-entropy losses of rows of logits against their targets. */
PyObject *api_cross_entropy(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames);

/** Gradient of the softmax cross-entropy for its logits, with the losses in the same pass. */
PyObject *api_cross_entropy_gradients(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames);

extern char const doc_fma[];
extern char const doc_blend[];
extern char const doc_scale[];
extern char const doc_add[];
extern char const doc_multiply[];
extern char const doc_rmsnorm[];
extern char const doc_rmscast[];
extern char const doc_swiglu[];
extern char const doc_swiglu_gradients[];
extern char const doc_rmsnorm_gradients[];
extern char const doc_cross_entropy[];
extern char const doc_cross_entropy_gradients[];

#ifdef __cplusplus
}
#endif

#endif // NUMKONG_PYTHON_EACH_H
