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

/** Leading member of every split call: its slices cover [0, @c count) in steps of @c tile. */
typedef struct each_split_t each_split_t;
typedef nk_status_t (*each_slice_t)(each_split_t const *split, nk_size_t begin, nk_size_t end);
struct each_split_t {
    each_slice_t slice;
    nk_size_t count;
    nk_size_t tile;
};

/** Runs the slices of @p split on @p threads workers, 0 for the affinity mask, inline on one. */
nk_status_t each_split_run(each_split_t const *split, nk_size_t threads);

/** An operand of a row-tiled call: @c rows rows of @c width bytes, @c stride bytes apart. */
typedef struct {
    nk_byte_t const *data;
    nk_size_t rows, width;
    Py_ssize_t stride;
} each_rows_span_t;

/** Whether @p first and @p second share any byte, where an empty span shares none. */
int each_rows_overlap(each_rows_span_t first, each_rows_span_t second);

/** Whether tiles of different rows can share bytes of @p output: its own rows overlap or run in
 *  reverse, or a row of one of @p count @p others overlaps an output row at another index.
 *  Same-row aliases, like an output written over its input or two column slices of one fused
 *  buffer, share none. */
int each_rows_shared(each_rows_span_t output, each_rows_span_t const *others, nk_size_t count);

/** Rows in a tile of about 8192 values, for rows of @p row_values values. */
nk_size_t each_rows_tile(nk_size_t row_values);

/** Runs a unary @p kernel over every value of @p a, splitting the outer axis between threads. */
nk_status_t each_unary_run(nk_kernel_trig_punned_t kernel, nk_dtype_t dtype, Py_buffer const *a, nk_byte_t *result,
                           Py_ssize_t const *result_strides, nk_size_t contiguous_tail, nk_stream_or_threads_t stream);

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
PyObject *api_crossentropy(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames);

/** Gradient of the softmax cross-entropy for its logits, with the losses in the same pass. */
PyObject *api_crossentropy_gradients(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames);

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
extern char const doc_crossentropy[];
extern char const doc_crossentropy_gradients[];

#ifdef __cplusplus
}
#endif

#endif // NUMKONG_PYTHON_EACH_H
