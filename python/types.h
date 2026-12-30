/**
 *  @file python/types.h
 *  @author Ash Vardanian
 *  @date December 30, 2025
 *  @brief Low-Precision Scalar Wrappers for Python.
 *
 *  Pure Python C API scalar types for bf16, e4m3, and e5m2. These work without NumPy, as
 *  standalone Python objects:
 *
 *  @code{.py}
 *  nk.bf16(3.14)                # create a bf16 scalar
 *  float(nk.bf16(3.14))         # convert back to a Python float
 *  nk.bf16(3.14) == 3.14        # compare with other numbers
 *  nk.bf16(1.0) + nk.bf16(2.0)  # arithmetic
 *  @endcode
 */
#ifndef NUMKONG_PYTHON_SCALARS_H
#define NUMKONG_PYTHON_SCALARS_H

#define PY_SSIZE_T_CLEAN
#include <Python.h> // `PyObject_HEAD`

#include "numkong/types.h"  // `nk_e4m3_t`
#include "numkong/cast.h"   // `nk_bf16_to_f32_best`
#include "numkong/scalar.h" // `nk_bf16_order_best`

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    PyObject_HEAD

    /** Stored value. */
    nk_f16_t value;
} NkF16ScalarObject;

typedef struct {
    PyObject_HEAD

    /** Stored value. */
    nk_bf16_t value;
} NkBF16ScalarObject;

typedef struct {
    PyObject_HEAD

    /** Stored value. */
    nk_e4m3_t value;
} NkE4M3ScalarObject;

typedef struct {
    PyObject_HEAD

    /** Stored value. */
    nk_e5m2_t value;
} NkE5M2ScalarObject;

typedef struct {
    PyObject_HEAD

    /** Stored value. */
    nk_e2m3_t value;
} NkE2M3ScalarObject;

typedef struct {
    PyObject_HEAD

    /** Stored value. */
    nk_e3m2_t value;
} NkE3M2ScalarObject;

extern PyTypeObject *NkF16Scalar_Type;
extern PyTypeObject *NkBF16Scalar_Type;
extern PyTypeObject *NkE4M3Scalar_Type;
extern PyTypeObject *NkE5M2Scalar_Type;
extern PyTypeObject *NkE2M3Scalar_Type;
extern PyTypeObject *NkE3M2Scalar_Type;

/**
 *  @brief Register NumKong scalar types with Python.
 *  @param[in] module The numkong module object.
 *  @return 0 on success, -1 on failure (with Python exception set).
 *
 *  This function should be called from PyInit_numkong(). It adds bf16, f16, e4m3, e5m2, e2m3, and
 *  e3m2 scalar types to the module.
 */
int nk_register_scalar_types(PyObject *module);

#ifdef __cplusplus
}
#endif

#endif // NUMKONG_PYTHON_SCALARS_H
