/**
 *  @file python/types.h
 *  @author Ash Vardanian
 *  @date December 30, 2025
 *  @brief Dtypes & Low-Precision Scalar Wrappers for Python.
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

/** Metadata for a single dtype. */
typedef struct {

    /** Logical dtype enum value. */
    nk_dtype_t dtype;

    /** Human-readable name, e.g. "float32". */
    char const *name;

    /** Python buffer protocol format string. */
    char const *pybuffer_typestr;

    /** NumPy array interface typestr. */
    char const *numpy_typestr;

    /** Size in bytes per element. */
    size_t item_size;
} nk_dtype_conversion_info_t;

/** Global dtype metadata table. */
extern nk_dtype_conversion_info_t const nk_dtype_conversion_infos[];
extern size_t const nk_dtype_table_size;

/**
 *  @brief Look up metadata for a dtype.
 *  @param[in] dtype Logical dtype.
 *  @return Pointer to metadata, or NULL if not found.
 */
nk_dtype_conversion_info_t const *nk_dtype_conversion_info(nk_dtype_t dtype);

/**
 *  @brief Get byte size of a dtype.
 *  @param[in] dtype Logical dtype.
 *  @return Size in bytes, or 0 if unknown.
 */
size_t nk_dtype_bytes_per_value(nk_dtype_t dtype);

/**
 *  @brief Get human-readable name of a dtype.
 *  @param[in] dtype Logical dtype.
 *  @return Name string (e.g., "float32"), or "unknown" if not found.
 */
char const *nk_dtype_python_name(nk_dtype_t dtype);

/**
 *  @brief Get NumPy array interface typestr for a dtype.
 *  @param[in] dtype Logical dtype.
 *  @return Typestr (e.g., "<f4"), or "|V1" if not found.
 */
char const *nk_dtype_to_numpy_typestr(nk_dtype_t dtype);

/**
 *  @brief Get Python buffer protocol format string for a dtype.
 *  @param[in] dtype Logical dtype.
 *  @return Format string (e.g., "f"), or "unknown" if not found.
 */
char const *nk_dtype_to_pybuffer_typestr(nk_dtype_t dtype);

/** Promotes two dtypes to a common type following NumPy-like rules. */
nk_dtype_t nk_dtype_promote(nk_dtype_t a, nk_dtype_t b);

/**
 *  @brief Convert Python-style dtype string to logical dtype.
 *
 *  Handles NumPy format strings, Python struct format characters, and NumKong-specific names like
 *  "bfloat16" and "e4m3".
 *
 *  @param[in] name Format string from buffer protocol or user input.
 *  @return Logical dtype, or nk_dtype_unknown_k if not recognized.
 *  @see https://docs.python.org/3/library/struct.html#format-characters
 *  @see https://numpy.org/doc/stable/reference/arrays.interface.html
 */
nk_dtype_t py_string_to_nk_dtype(char const *name, Py_ssize_t length);

/**
 *  @brief Convert a Python object (type object or string) to logical dtype.
 *
 *  Accepts NumKong scalar type objects, e.g. nk.bf16, for O(1) pointer comparison, or falls
 *  back to string parsing via py_string_to_nk_dtype().
 *
 *  @param[in] object Python type object or string.
 *  @return Logical dtype, or nk_dtype_unknown_k if not recognized.
 */
nk_dtype_t nk_py_dtype_from_object(PyObject *object);

/** Whether a plain buffer can hold @p dtype, raising @c TypeError for a block-scaled one, whose
 *  kernels read scales the buffer does not have. */
int check_plain_dtype(nk_dtype_t dtype);

/** Whether a plain buffer of @p item_size bytes per element can be read as @p dtype, raising what
 *  @c check_plain_dtype does, or @c ValueError for another size. Unknown dtypes read any buffer. */
int check_item_size(nk_dtype_t dtype, Py_ssize_t item_size);

/** Resolve dtype from a Py_buffer, preferring the Tensor's dtype over the PEP 3118 format string,
 *  which may be a placeholder for exotic types. */
nk_dtype_t resolve_nk_dtype_in_py_buffer(Py_buffer const *buffer);

/**
 *  @brief Check string equality.
 *  @param[in] a First string.
 *  @param[in] b Second string.
 *  @return 1 if equal, 0 otherwise.
 */
int same_string(char const *a, char const *b);

/**
 *  @brief Check string equality with known lengths (memcmp-based).
 *  @param[in] input Input string.
 *  @param[in] input_length Length of input string.
 *  @param[in] literal Literal string to compare against.
 *  @param[in] literal_length Length of literal string.
 *  @return 1 if equal, 0 otherwise.
 */
int same_string_n(char const *input, Py_ssize_t input_length, char const *literal, Py_ssize_t literal_length);

/** Convenience macro: compare input of known length against a string literal. */
#define same_literal_(input, length, literal) \
    same_string_n((input), (length), (literal), (Py_ssize_t)(sizeof(literal) - 1))

/** Convert a scalar buffer to the appropriate Python number type. */
PyObject *nk_scalar_buffer_to_py_number(nk_scalar_buffer_t const *buffer, nk_dtype_t dtype);

/**
 *  @brief Store a Python number (float, int, or complex) into a scalar buffer.
 *  @return 1 on success, 0 on error (with Python exception set).
 */
int nk_py_scalar_buffer_from_object(PyObject *object, nk_dtype_t dtype, nk_scalar_buffer_t *buffer);

/**
 *  @brief Write a scalar buffer result (including complex) to a NumPy output array element.
 *  @return 1 on success, 0 on error.
 */
int nk_scalar_buffer_export(nk_scalar_buffer_t const *source, nk_dtype_t source_dtype, void *target,
                            nk_dtype_t target_dtype);

/**
 *  @brief Check if a Python object is a numeric scalar.
 *  @param[in] object Python object.
 *  @return 1 if int or float, 0 otherwise.
 */
int py_object_is_scalar(PyObject *object);

/**
 *  @brief Extract f64 value from a Python numeric scalar.
 *  @param[in] object Python int or float.
 *  @param[out] value Output f64 value.
 *  @return 1 on success, 0 on failure.
 */
int nk_py_f64_from_object(PyObject *object, nk_f64_t *value);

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
