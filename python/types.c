/**
 *  @file python/types.c
 *  @author Ash Vardanian
 *  @date December 30, 2025
 *  @brief Scalar types for NumKong low-precision types.
 *
 *  Pure Python C API implementation of bf16, e4m3, and e5m2. These work without NumPy, as
 *  standalone Python objects. All arithmetic is performed through float32 using the conversion
 *  functions from numkong/types.h.
 *
 *  @code{.py}
 *  nk.bf16(3.14)                # create a bf16 scalar
 *  float(nk.bf16(3.14))         # convert back to a Python float
 *  nk.bf16(1.0) + nk.bf16(2.0)  # arithmetic
 *  @endcode
 */

#define PY_SSIZE_T_CLEAN
#include <Python.h> // `PyObject`

#include <stdio.h> // `snprintf`

#include <structmember.h> // `PyMemberDef`

#include "types.h"         // `NkBF16ScalarObject`
#include "numpy_interop.h" // `nk_scalar_dtype`
#include "tensor.h"        // `TensorType`

nk_dtype_conversion_info_t const nk_dtype_conversion_infos[] = {
    {nk_f64_k, "float64", "d", "<f8", sizeof(nk_f64_t)},
    {nk_f32_k, "float32", "f", "<f4", sizeof(nk_f32_t)},
    {nk_f16_k, "float16", "e", "<f2", sizeof(nk_f16_t)},
    {nk_bf16_k, "bfloat16", "bf16", "<V2", sizeof(nk_bf16_t)},
    {nk_e4m3_k, "e4m3", "e4m3", "|V1", sizeof(nk_e4m3_t)},
    {nk_e5m2_k, "e5m2", "e5m2", "|V1", sizeof(nk_e5m2_t)},
    {nk_e2m3_k, "e2m3", "e2m3", "|V1", sizeof(nk_e2m3_t)},
    {nk_e3m2_k, "e3m2", "e3m2", "|V1", sizeof(nk_e3m2_t)},
    {nk_i4_k, "int4", "i4", "|V1", sizeof(nk_i4x2_t)},
    {nk_u4_k, "uint4", "u4", "|V1", sizeof(nk_u4x2_t)},
    // Block-scaled building blocks: packed FP4 element nibble + the two scale-byte formats.
    // E2M1 is a 4-bit nibble packed 2/byte, mirroring the int4/uint4 "|V1" byte-container view.
    // UE8M0, MX pow-2 scale, and UE4M3, NVFP4 scale, are whole bytes viewed as opaque "|u1".
    {nk_e2m1_k, "float4_e2m1", "e2m1", "|V1", sizeof(nk_e2m1x2_t)},
    {nk_ue8m0_k, "float8_e8m0", "e8m0", "|u1", sizeof(nk_ue8m0_t)},
    {nk_ue4m3_k, "ue4m3", "ue4m3", "|u1", sizeof(nk_ue4m3_t)},
    {nk_f64c_k, "complex128", "Zd", "<c16", sizeof(nk_f64_t) * 2},
    {nk_f32c_k, "complex64", "Zf", "<c8", sizeof(nk_f32_t) * 2},
    {nk_f16c_k, "complex32", "Ze", "|V4", sizeof(nk_f16_t) * 2},
    {nk_bf16c_k, "bfloat16c", "bcomplex32", "|V4", sizeof(nk_bf16_t) * 2},
    {nk_u1_k, "uint1", "?", "|V1", sizeof(nk_u1x8_t)},
    {nk_i8_k, "int8", "b", "|i1", sizeof(nk_i8_t)},
    {nk_u8_k, "uint8", "B", "|u1", sizeof(nk_u8_t)},
    {nk_i16_k, "int16", "h", "<i2", sizeof(nk_i16_t)},
    {nk_u16_k, "uint16", "H", "<u2", sizeof(nk_u16_t)},
#if SIZEOF_LONG == 4
    // PEP 3118 format characters for integers depend on sizeof(long):
    //     ILP32 / LLP64 — Windows, i386, WASM:    long = 4 bytes → 'l'/'L' = int32/uint32
    //     LP64 — Linux x86_64, macOS arm64:       long = 8 bytes → 'l'/'L' = int64/uint64
    // CPython's pyconfig.h provides SIZEOF_LONG on all platforms, and these must match
    // `py_string_to_nk_dtype` so round-tripping through the buffer protocol works correctly.
    {nk_i32_k, "int32", "l", "<i4", sizeof(nk_i32_t)},
    {nk_u32_k, "uint32", "L", "<u4", sizeof(nk_u32_t)},
    {nk_i64_k, "int64", "q", "<i8", sizeof(nk_i64_t)},
    {nk_u64_k, "uint64", "Q", "<u8", sizeof(nk_u64_t)},
#else
    {nk_i32_k, "int32", "i", "<i4", sizeof(nk_i32_t)},
    {nk_u32_k, "uint32", "I", "<u4", sizeof(nk_u32_t)},
    {nk_i64_k, "int64", "l", "<i8", sizeof(nk_i64_t)},
    {nk_u64_k, "uint64", "L", "<u8", sizeof(nk_u64_t)},
#endif
};

size_t const nk_dtype_table_size = sizeof(nk_dtype_conversion_infos) / sizeof(nk_dtype_conversion_infos[0]);

nk_dtype_conversion_info_t const *nk_dtype_conversion_info(nk_dtype_t dtype) {
    for (size_t i = 0; i < nk_dtype_table_size; i++) {
        if (nk_dtype_conversion_infos[i].dtype == dtype) return &nk_dtype_conversion_infos[i];
    }
    return NULL;
}

size_t nk_dtype_bytes_per_value(nk_dtype_t dtype) {
    nk_dtype_conversion_info_t const *info = nk_dtype_conversion_info(dtype);
    return info ? info->item_size : 0;
}

char const *nk_dtype_python_name(nk_dtype_t dtype) {
    nk_dtype_conversion_info_t const *info = nk_dtype_conversion_info(dtype);
    return info ? info->name : "unknown";
}

char const *nk_dtype_to_numpy_typestr(nk_dtype_t dtype) {
    nk_dtype_conversion_info_t const *info = nk_dtype_conversion_info(dtype);
    return info ? info->numpy_typestr : "|V1";
}

char const *nk_dtype_to_pybuffer_typestr(nk_dtype_t dtype) {
    nk_dtype_conversion_info_t const *info = nk_dtype_conversion_info(dtype);
    return info ? info->pybuffer_typestr : "unknown";
}

nk_dtype_t resolve_nk_dtype_in_py_buffer(Py_buffer const *buffer) {
    if (buffer->obj && PyObject_TypeCheck(buffer->obj, TensorType)) return ((Tensor *)buffer->obj)->dtype;
    return buffer->format ? py_string_to_nk_dtype(buffer->format, (Py_ssize_t)strlen(buffer->format))
                          : nk_dtype_unknown_k;
}

/** Per-component bit width: for complex types returns the width of one component. */
nk_size_t nk_dtype_component_bits_(nk_dtype_t dtype) {
    nk_size_t bits = nk_dtype_bits(dtype);
    if (nk_dtype_family(dtype) == nk_dtype_family_complex_float_k) bits /= 2;
    return bits;
}

/** Returns the signed integer dtype at the given bit width, or nk_dtype_unknown_k. */
nk_dtype_t nk_signed_int_at_bits_(nk_size_t bits) {
    switch (bits) {
    case 4: return nk_i4_k;
    case 8: return nk_i8_k;
    case 16: return nk_i16_k;
    case 32: return nk_i32_k;
    case 64: return nk_i64_k;
    default: return nk_dtype_unknown_k;
    }
}

/** Returns the unsigned integer dtype at the given bit width, or nk_dtype_unknown_k. */
nk_dtype_t nk_unsigned_int_at_bits_(nk_size_t bits) {
    switch (bits) {
    case 4: return nk_u4_k;
    case 8: return nk_u8_k;
    case 16: return nk_u16_k;
    case 32: return nk_u32_k;
    case 64: return nk_u64_k;
    default: return nk_dtype_unknown_k;
    }
}

/** Returns the next power-of-two bit width, doubling from the given width. */
nk_size_t nk_next_int_bits_(nk_size_t bits) {
    if (bits < 8) return 8;
    if (bits < 16) return 16;
    if (bits < 32) return 32;
    if (bits < 64) return 64;
    return 0; // overflow
}

/** Returns the IEEE float dtype at the given bit width, or nk_dtype_unknown_k. */
nk_dtype_t nk_float_at_bits_(nk_size_t bits) {
    switch (bits) {
    case 16: return nk_f16_k;
    case 32: return nk_f32_k;
    case 64: return nk_f64_k;
    default: return nk_dtype_unknown_k;
    }
}

/** Returns the complex dtype with components of the given bit width, or nk_dtype_unknown_k. */
nk_dtype_t nk_complex_at_bits_(nk_size_t bits) {
    switch (bits) {
    case 16: return nk_f16c_k;
    case 32: return nk_f32c_k;
    case 64: return nk_f64c_k;
    default: return nk_dtype_unknown_k;
    }
}

/** Bit width of the narrowest IEEE float holding every value of a component of @p dtype, or 0. */
nk_size_t nk_float_bits_holding_(nk_dtype_t dtype) {
    nk_size_t const bits = nk_dtype_component_bits_(dtype);
    switch (nk_dtype_family(dtype)) {
    case nk_dtype_family_float_k: return nk_float_at_bits_(bits) == dtype ? bits : 32;
    case nk_dtype_family_complex_float_k: return nk_complex_at_bits_(bits) == dtype ? bits : 32;
    case nk_dtype_family_int_k:
    case nk_dtype_family_uint_k: return bits >= 32 ? 64 : nk_next_int_bits_(bits < 8 ? 8 : bits);
    default: return 0;
    }
}

nk_dtype_t nk_dtype_promote(nk_dtype_t a, nk_dtype_t b) {
    if (a == b) return a;

    nk_dtype_family_t family_a = nk_dtype_family(a), family_b = nk_dtype_family(b);
    nk_size_t bits_a = nk_dtype_component_bits_(a), bits_b = nk_dtype_component_bits_(b);
    if (bits_a == 0 || bits_b == 0) return nk_dtype_unknown_k;

    // Same integer family: return wider
    if (family_a == family_b && family_a == nk_dtype_family_int_k)
        return nk_signed_int_at_bits_(bits_a >= bits_b ? bits_a : bits_b);
    if (family_a == family_b && family_a == nk_dtype_family_uint_k)
        return nk_unsigned_int_at_bits_(bits_a >= bits_b ? bits_a : bits_b);

    // Signed + unsigned → next wider signed if needed
    if ((family_a == nk_dtype_family_int_k && family_b == nk_dtype_family_uint_k) ||
        (family_a == nk_dtype_family_uint_k && family_b == nk_dtype_family_int_k)) {
        nk_size_t unsigned_bits = (family_a == nk_dtype_family_uint_k) ? bits_a : bits_b;
        nk_size_t signed_bits = (family_a == nk_dtype_family_int_k) ? bits_a : bits_b;
        if (unsigned_bits >= signed_bits) return nk_signed_int_at_bits_(nk_next_int_bits_(unsigned_bits));
        return nk_signed_int_at_bits_(signed_bits >= unsigned_bits ? signed_bits : unsigned_bits);
    }

    // Any float or complex operand → the narrowest IEEE float holding both, complex if either is
    nk_size_t const float_bits_a = nk_float_bits_holding_(a), float_bits_b = nk_float_bits_holding_(b);
    if (float_bits_a == 0 || float_bits_b == 0) return nk_dtype_unknown_k;
    nk_size_t const float_bits = float_bits_a >= float_bits_b ? float_bits_a : float_bits_b;
    int const either_complex = family_a == nk_dtype_family_complex_float_k ||
                               family_b == nk_dtype_family_complex_float_k;
    return either_complex ? nk_complex_at_bits_(float_bits) : nk_float_at_bits_(float_bits);
}

int same_string(char const *a, char const *b) { return strcmp(a, b) == 0; }

int same_string_n(char const *input, Py_ssize_t input_length, char const *literal, Py_ssize_t literal_length) {
    return input_length == literal_length && memcmp(input, literal, (size_t)input_length) == 0;
}

nk_dtype_t py_string_to_nk_dtype(char const *name, Py_ssize_t length) {
    switch (length) {
    case 1:
        switch (name[0]) {
        // Floating-point
        case 'f': return nk_f32_k;
        case 'e': return nk_f16_k;
        case 'd': return nk_f64_k;
        // Complex
        case 'F': return nk_f32c_k;
        case 'D': return nk_f64c_k;
        case 'E': return nk_f16c_k;
        // Boolean
        case '?': return nk_u1_k;
        // Signed integers
        case 'b': return nk_i8_k;
        case 'h': return nk_i16_k;
        // Unsigned integers
        case 'B': return nk_u8_k;
        case 'H': return nk_u16_k;
        // `int` is 32 bits and `long long` 64 everywhere; only `long` follows the platform
        case 'i': return nk_i32_k;
        case 'I': return nk_u32_k;
        case 'q': return nk_i64_k;
        case 'Q': return nk_u64_k;
#if SIZEOF_LONG == 4
        case 'l': return nk_i32_k;
        case 'L': return nk_u32_k;
#else
        case 'l': return nk_i64_k;
        case 'L': return nk_u64_k;
#endif
        }
        break;

    case 2:
        // Complex: "Zf" → f32c, "Zd" → f64c, "Ze" → f16c
        if (same_literal_(name, length, "Zf")) return nk_f32c_k;
        if (same_literal_(name, length, "Zd")) return nk_f64c_k;
        if (same_literal_(name, length, "Ze")) return nk_f16c_k;
        // Buffer protocol shorthand
        if (same_literal_(name, length, "<f")) return nk_f32_k;
        if (same_literal_(name, length, "<e")) return nk_f16_k;
        if (same_literal_(name, length, "<d")) return nk_f64_k;
        if (same_literal_(name, length, "<F")) return nk_f32c_k;
        if (same_literal_(name, length, "<D")) return nk_f64c_k;
        if (same_literal_(name, length, "<E")) return nk_f16c_k;
        if (same_literal_(name, length, "<b")) return nk_i8_k;
        if (same_literal_(name, length, "<B")) return nk_u8_k;
        if (same_literal_(name, length, "<h")) return nk_i16_k;
        if (same_literal_(name, length, "<H")) return nk_u16_k;
        if (same_literal_(name, length, "<i")) return nk_i32_k;
        if (same_literal_(name, length, "<I")) return nk_u32_k;
        if (same_literal_(name, length, "<q")) return nk_i64_k;
        if (same_literal_(name, length, "<Q")) return nk_u64_k;
#if SIZEOF_LONG == 4
        if (same_literal_(name, length, "<l")) return nk_i32_k;
        if (same_literal_(name, length, "<L")) return nk_u32_k;
#else
        if (same_literal_(name, length, "<l")) return nk_i64_k;
        if (same_literal_(name, length, "<L")) return nk_u64_k;
#endif
        break;

    case 3:
        // Floating-point: "f16", "f32", "f64"
        if (same_literal_(name, length, "f16")) return nk_f16_k;
        if (same_literal_(name, length, "f32")) return nk_f32_k;
        if (same_literal_(name, length, "f64")) return nk_f64_k;
        // NumPy array interface typestr: "<f2", "<f4", "<f8"
        if (same_literal_(name, length, "<f2")) return nk_f16_k;
        if (same_literal_(name, length, "<f4")) return nk_f32_k;
        if (same_literal_(name, length, "<f8")) return nk_f64_k;
        // Complex typestr: "<F2", "<F4", "<F8"
        if (same_literal_(name, length, "<F2")) return nk_f16c_k;
        if (same_literal_(name, length, "<F4")) return nk_f32c_k;
        if (same_literal_(name, length, "<F8")) return nk_f64c_k;
        // Signed integers: "<i1", "<i2", "|i1", "|i2"
        if (same_literal_(name, length, "<i1")) return nk_i8_k;
        if (same_literal_(name, length, "|i1")) return nk_i8_k;
        if (same_literal_(name, length, "<i2")) return nk_i16_k;
        if (same_literal_(name, length, "|i2")) return nk_i16_k;
        if (same_literal_(name, length, "<i4")) return nk_i32_k;
        if (same_literal_(name, length, "|i4")) return nk_i32_k;
        if (same_literal_(name, length, "<i8")) return nk_i64_k;
        if (same_literal_(name, length, "|i8")) return nk_i64_k;
        // Unsigned integers: "<u1", "<u2", "|u1", "|u2"
        if (same_literal_(name, length, "<u1")) return nk_u8_k;
        if (same_literal_(name, length, "|u1")) return nk_u8_k;
        if (same_literal_(name, length, "<u2")) return nk_u16_k;
        if (same_literal_(name, length, "|u2")) return nk_u16_k;
        if (same_literal_(name, length, "<u4")) return nk_u32_k;
        if (same_literal_(name, length, "|u4")) return nk_u32_k;
        if (same_literal_(name, length, "<u8")) return nk_u64_k;
        if (same_literal_(name, length, "|u8")) return nk_u64_k;
        break;

    case 4:
        // Floating-point: "bf16", "e4m3", "e5m2", "e2m3", "e3m2", "int4"
        if (same_literal_(name, length, "bf16")) return nk_bf16_k;
        if (same_literal_(name, length, "e4m3")) return nk_e4m3_k;
        if (same_literal_(name, length, "e5m2")) return nk_e5m2_k;
        if (same_literal_(name, length, "e2m3")) return nk_e2m3_k;
        if (same_literal_(name, length, "e3m2")) return nk_e3m2_k;
        // Block-scaled element & scale singletons
        if (same_literal_(name, length, "e2m1")) return nk_e2m1_k;
        if (same_literal_(name, length, "e8m0")) return nk_ue8m0_k;
        // Sub-byte integers
        if (same_literal_(name, length, "int4")) return nk_i4_k;
        if (same_literal_(name, length, "int8")) return nk_i8_k;
        // Buffer protocol: "<c8" → f32c, "<c8" is 3 chars actually... no
        // Complex: "<c8"=3 already handled above
        break;

    case 5:
        if (same_literal_(name, length, "int16")) return nk_i16_k;
        if (same_literal_(name, length, "int32")) return nk_i32_k;
        if (same_literal_(name, length, "int64")) return nk_i64_k;
        if (same_literal_(name, length, "uint1")) return nk_u1_k;
        if (same_literal_(name, length, "uint4")) return nk_u4_k;
        if (same_literal_(name, length, "uint8")) return nk_u8_k;
        if (same_literal_(name, length, "bf16c")) return nk_bf16c_k;
        // Composite block-scaled formats (block size implied by the scale dtype)
        if (same_literal_(name, length, "nvfp4")) return nk_nvfp4_k;
        if (same_literal_(name, length, "mxfp4")) return nk_mxfp4_k;
        break;

    case 6:
        if (same_literal_(name, length, "uint16")) return nk_u16_k;
        if (same_literal_(name, length, "uint32")) return nk_u32_k;
        if (same_literal_(name, length, "uint64")) return nk_u64_k;
        if (same_literal_(name, length, "mxint8")) return nk_mxint8_k;
        break;

    case 7:
        if (same_literal_(name, length, "float16")) return nk_f16_k;
        if (same_literal_(name, length, "float32")) return nk_f32_k;
        if (same_literal_(name, length, "float64")) return nk_f64_k;
        break;

    case 8:
        if (same_literal_(name, length, "bfloat16")) return nk_bf16_k;
        break;

    case 9:
        if (same_literal_(name, length, "complex32")) return nk_f16c_k;
        if (same_literal_(name, length, "complex64")) return nk_f32c_k;
        if (same_literal_(name, length, "bfloat16c")) return nk_bf16c_k;
        break;

    case 10:
        if (same_literal_(name, length, "complex128")) return nk_f64c_k;
        if (same_literal_(name, length, "bcomplex32")) return nk_bf16c_k;
        // Composite block-scaled MXFP6 / MXFP8 variants
        if (same_literal_(name, length, "mxfp6e2m3")) return nk_mxfp6e2m3_k;
        if (same_literal_(name, length, "mxfp6e3m2")) return nk_mxfp6e3m2_k;
        if (same_literal_(name, length, "mxfp8e4m3")) return nk_mxfp8e4m3_k;
        if (same_literal_(name, length, "mxfp8e5m2")) return nk_mxfp8e5m2_k;
        break;

    case 11:
        if (same_literal_(name, length, "float8_e4m3")) return nk_e4m3_k;
        if (same_literal_(name, length, "float8_e5m2")) return nk_e5m2_k;
        if (same_literal_(name, length, "float6_e2m3")) return nk_e2m3_k;
        if (same_literal_(name, length, "float6_e3m2")) return nk_e3m2_k;
        // ml_dtypes element/scale typestrings for block-scaled buffers
        if (same_literal_(name, length, "float4_e2m1")) return nk_e2m1_k;
        if (same_literal_(name, length, "float8_e8m0")) return nk_ue8m0_k;
        break;

    case 13:
        if (same_literal_(name, length, "float8_e4m3fn")) return nk_e4m3_k;
        if (same_literal_(name, length, "float6_e2m3fn")) return nk_e2m3_k;
        if (same_literal_(name, length, "float6_e3m2fn")) return nk_e3m2_k;
        // ml_dtypes canonical FP4 element name
        if (same_literal_(name, length, "float4_e2m1fn")) return nk_e2m1_k;
        break;

    case 14:
        // ml_dtypes canonical UE8M0 MX scale name
        if (same_literal_(name, length, "float8_e8m0fnu")) return nk_ue8m0_k;
        break;

    default: break;
    }
    // No byte-order prefix: a NumKong name, counting bits where NumPy's typestrings count bytes
    return nk_dtype_named(name, (nk_size_t)length);
}

/**
 *  @brief A type's fully qualified name, as Python 3.13's <tt>%T</tt> format prints it.
 *
 *  That is <tt>module.qualname</tt>, or the bare @c __qualname__ for @c builtins and @c __main__.
 */
static PyObject *nk_type_name(PyTypeObject *type) {
    PyObject *qualname = PyType_GetQualName(type);
    if (!qualname) return NULL;
    PyObject *module = PyObject_GetAttrString((PyObject *)type, "__module__");
    if (!module) PyErr_Clear();
    if (!module || !PyUnicode_Check(module) || PyUnicode_CompareWithASCIIString(module, "builtins") == 0 ||
        PyUnicode_CompareWithASCIIString(module, "__main__") == 0) {
        Py_XDECREF(module);
        return qualname;
    }
    PyObject *name = PyUnicode_FromFormat("%U.%U", module, qualname);
    Py_DECREF(module);
    Py_DECREF(qualname);
    return name;
}

nk_dtype_t nk_py_dtype_from_object(PyObject *object) {
    if (PyType_Check(object)) {
        PyTypeObject *type = (PyTypeObject *)object;
        if (type == NkBF16Scalar_Type) return nk_bf16_k;
        if (type == NkF16Scalar_Type) return nk_f16_k;
        if (type == NkE4M3Scalar_Type) return nk_e4m3_k;
        if (type == NkE5M2Scalar_Type) return nk_e5m2_k;
        if (type == NkE2M3Scalar_Type) return nk_e2m3_k;
        if (type == NkE3M2Scalar_Type) return nk_e3m2_k;
        PyObject *name = nk_type_name(type);
        if (name) PyErr_Format(PyExc_ValueError, "Unsupported dtype type: %U", name);
        Py_XDECREF(name);
        return nk_dtype_unknown_k;
    }
    if (PyUnicode_Check(object)) {
        Py_ssize_t name_length = 0;
        char const *s = PyUnicode_AsUTF8AndSize(object, &name_length);
        nk_dtype_t dtype = s ? py_string_to_nk_dtype(s, name_length) : nk_dtype_unknown_k;
        if (dtype == nk_dtype_unknown_k) PyErr_Format(PyExc_ValueError, "Unsupported dtype: '%s'", s ? s : "");
        return dtype;
    }
    PyObject *name = nk_type_name(Py_TYPE(object));
    if (name) PyErr_Format(PyExc_TypeError, "Expected a string or type for 'dtype', got %U", name);
    Py_XDECREF(name);
    return nk_dtype_unknown_k;
}

int check_plain_dtype(nk_dtype_t dtype) {
    if (!nk_dtype_is_block_scaled(dtype)) return 1;
    PyErr_SetString(PyExc_TypeError, "a plain buffer has no block scales, use Tensor.cast() for a BlockScaledTensor");
    return 0;
}

int check_item_size(nk_dtype_t dtype, Py_ssize_t item_size) {
    if (!check_plain_dtype(dtype)) return 0;
    if (dtype == nk_dtype_unknown_k || (Py_ssize_t)nk_dtype_bytes_per_value(dtype) == item_size) return 1;
    PyErr_Format(PyExc_ValueError, "dtype has itemsize %zu but buffer has itemsize %zd",
                 nk_dtype_bytes_per_value(dtype), item_size);
    return 0;
}

PyObject *nk_scalar_buffer_to_py_number(nk_scalar_buffer_t const *buffer, nk_dtype_t dtype) {
    switch (dtype) {
    case nk_f64_k: return PyFloat_FromDouble(buffer->f64);
    case nk_f32_k: return PyFloat_FromDouble((double)buffer->f32);
    case nk_f64c_k: return PyComplex_FromDoubles(buffer->f64c.real, buffer->f64c.imag);
    case nk_f32c_k: return PyComplex_FromDoubles((double)buffer->f32c.real, (double)buffer->f32c.imag);
    case nk_i64_k: return PyLong_FromLongLong(buffer->i64);
    case nk_u64_k: return PyLong_FromUnsignedLongLong(buffer->u64);
    case nk_i32_k: return PyLong_FromLong(buffer->i32);
    case nk_u32_k: return PyLong_FromUnsignedLong(buffer->u32);
    case nk_i16_k: return PyLong_FromLong(buffer->i16);
    case nk_u16_k: return PyLong_FromUnsignedLong(buffer->u16);
    case nk_i8_k: return PyLong_FromLong(buffer->i8);
    case nk_u8_k: return PyLong_FromUnsignedLong(buffer->u8);
    default: {
        nk_scalar_buffer_t converted;
        converted.f64 = 0;
        nk_unused_(nk_scalar_buffer_cast(buffer, dtype, &converted, nk_f64_k));
        return PyFloat_FromDouble(converted.f64);
    }
    }
}

int nk_py_scalar_buffer_from_object(PyObject *object, nk_dtype_t dtype, nk_scalar_buffer_t *buffer) {
    memset(buffer, 0, sizeof(*buffer));
    if ((nk_dtype_family(dtype) == nk_dtype_family_complex_float_k) && PyComplex_Check(object)) {
        double const real = PyComplex_RealAsDouble(object), imag = PyComplex_ImagAsDouble(object);
        switch (dtype) {
        case nk_f64c_k:
            buffer->f64c.real = real;
            buffer->f64c.imag = imag;
            return 1;
        case nk_f32c_k:
            buffer->f32c.real = (float)real;
            buffer->f32c.imag = (float)imag;
            return 1;
        default: break;
        }
    }
    nk_f64_t value;
    if (!nk_py_f64_from_object(object, &value)) return 0;
    buffer->f64 = value;
    nk_unused_(nk_scalar_buffer_cast(buffer, nk_f64_k, buffer, dtype));
    return 1;
}

int nk_scalar_buffer_export(                                   //
    nk_scalar_buffer_t const *source, nk_dtype_t source_dtype, //
    void *target, nk_dtype_t target_dtype) {                   //
    nk_scalar_buffer_t converted;
    if (nk_scalar_buffer_cast(source, source_dtype, &converted, target_dtype) != nk_success_k) return 0;
    nk_size_t target_size = nk_dtype_bits(target_dtype) / NUMKONG_BITS_PER_BYTE;
    nk_copy_bytes_(target, &converted, target_size);
    return 1;
}

int py_object_is_scalar(PyObject *object) {
    if (PyFloat_Check(object) || PyLong_Check(object)) return 1;
    // Check for NumPy scalar types (0D arrays or numpy.generic subclasses)
    if (PyNumber_Check(object)) {
        // 0D NumPy arrays and scalars (e.g. np.int8(-11)) support the buffer protocol
        // but have ndim == 0. Check if the object has an ndim attribute of 0.
        PyObject *ndim_object = PyObject_GetAttrString(object, "ndim");
        if (ndim_object) {
            long rank = PyLong_AsLong(ndim_object);
            Py_DECREF(ndim_object);
            if (rank == 0) return 1;
        }
        else { PyErr_Clear(); }
    }
    return 0;
}

int nk_py_f64_from_object(PyObject *object, nk_f64_t *value) {
    if (PyFloat_Check(object)) {
        *value = PyFloat_AsDouble(object);
        return !PyErr_Occurred();
    }
    else if (PyLong_Check(object)) {
        *value = PyLong_AsDouble(object);
        return !PyErr_Occurred();
    }
    // Handle NumPy scalars and 0D arrays via PyNumber_Float
    PyObject *as_float = PyNumber_Float(object);
    if (as_float) {
        *value = PyFloat_AsDouble(as_float);
        Py_DECREF(as_float);
        return !PyErr_Occurred();
    }
    PyErr_Clear();
    return 0;
}

static inline PyObject *richcompare_from_int(int comparison_result, int python_opcode) {
    int r;
    switch (python_opcode) {
    case Py_LT: r = comparison_result < 0; break;
    case Py_LE: r = comparison_result <= 0; break;
    case Py_EQ: r = comparison_result == 0; break;
    case Py_NE: r = comparison_result != 0; break;
    case Py_GT: r = comparison_result > 0; break;
    case Py_GE: r = comparison_result >= 0; break;
    default: Py_RETURN_NOTIMPLEMENTED;
    }
    if (r) Py_RETURN_TRUE;
    Py_RETURN_FALSE;
}

/** Hashes as a Python float of @p value does, and a NaN to 0, as @c _Py_HashDouble does. */
static Py_hash_t hash_double(double value) {
    if (isnan(value)) return 0;
    PyObject *boxed = PyFloat_FromDouble(value);
    if (!boxed) return -1;
    Py_hash_t const hash = PyObject_Hash(boxed);
    Py_DECREF(boxed);
    return hash;
}

static PyObject *NkBF16Scalar_new(PyTypeObject *type, PyObject *args, PyObject *kwds) {
    NkBF16ScalarObject *self = (NkBF16ScalarObject *)PyType_GenericAlloc(type, 0);
    if (self == NULL) return NULL;

    double value = 0.0;
    Py_ssize_t nargs = PyTuple_Size(args);
    if (nargs > 1 || (kwds && PyDict_Size(kwds))) {
        Py_DECREF(self);
        PyErr_SetString(PyExc_TypeError, "bf16() takes at most 1 argument, by position");
        return NULL;
    }
    if (nargs == 1) {
        value = PyFloat_AsDouble(PyTuple_GetItem(args, 0));
        if (value == -1.0 && PyErr_Occurred()) {
            Py_DECREF(self);
            return NULL;
        }
    }

    nk_f32_t f32_val = (nk_f32_t)value;
    nk_f32_to_bf16_best(&f32_val, &self->value, nk_cap_cpus_k);
    return (PyObject *)self;
}

static PyObject *NkBF16Scalar_repr(NkBF16ScalarObject *self) {
    nk_f32_t f32_val;
    nk_bf16_to_f32_best(&self->value, &f32_val, nk_cap_cpus_k);
    char buf[64];
    snprintf(buf, sizeof(buf), "bf16(%.6g)", (double)f32_val);
    return PyUnicode_FromString(buf);
}

static PyObject *NkBF16Scalar_string(NkBF16ScalarObject *self) {
    nk_f32_t f32_val;
    nk_bf16_to_f32_best(&self->value, &f32_val, nk_cap_cpus_k);
    char buf[32];
    snprintf(buf, sizeof(buf), "%.6g", (double)f32_val);
    return PyUnicode_FromString(buf);
}

static PyObject *NkBF16Scalar_float(NkBF16ScalarObject *self) {
    nk_f32_t f32_val;
    nk_bf16_to_f32_best(&self->value, &f32_val, nk_cap_cpus_k);
    return PyFloat_FromDouble((double)f32_val);
}

static PyObject *NkBF16Scalar_int(NkBF16ScalarObject *self) {
    nk_f32_t f32_val;
    nk_bf16_to_f32_best(&self->value, &f32_val, nk_cap_cpus_k);
    return PyLong_FromDouble((double)f32_val);
}

static Py_hash_t NkBF16Scalar_hash(NkBF16ScalarObject *self) {
    nk_f32_t f32_val;
    nk_bf16_to_f32_best(&self->value, &f32_val, nk_cap_cpus_k);
    return hash_double((double)f32_val);
}

static PyObject *NkBF16Scalar_richcompare(PyObject *self, PyObject *other, int op) {
    if (Py_TYPE(self) == NkBF16Scalar_Type && Py_TYPE(other) == NkBF16Scalar_Type)
        return richcompare_from_int(nk_bf16_order_best(((NkBF16ScalarObject *)self)->value,
                                                       ((NkBF16ScalarObject *)other)->value, nk_cap_cpus_k),
                                    op);

    nk_fui64_t a_fui64, b_fui64;
    nk_f32_t temporary_f32;

    if (Py_TYPE(self) == NkBF16Scalar_Type)
        nk_bf16_to_f32_best(&((NkBF16ScalarObject *)self)->value, &temporary_f32, nk_cap_cpus_k),
            a_fui64.f = temporary_f32;
    else if (PyFloat_Check(self)) a_fui64.f = PyFloat_AsDouble(self);
    else if (PyLong_Check(self)) a_fui64.f = PyLong_AsDouble(self);
    else Py_RETURN_NOTIMPLEMENTED;

    if (Py_TYPE(other) == NkBF16Scalar_Type)
        nk_bf16_to_f32_best(&((NkBF16ScalarObject *)other)->value, &temporary_f32, nk_cap_cpus_k),
            b_fui64.f = temporary_f32;
    else if (PyFloat_Check(other)) b_fui64.f = PyFloat_AsDouble(other);
    else if (PyLong_Check(other)) b_fui64.f = PyLong_AsDouble(other);
    else Py_RETURN_NOTIMPLEMENTED;

    return richcompare_from_int((a_fui64.f > b_fui64.f) - (a_fui64.f < b_fui64.f), op);
}

static PyObject *NkBF16Scalar_add(PyObject *self, PyObject *other) {
    nk_f32_t a, b, result;

    if (Py_TYPE(self) == NkBF16Scalar_Type)
        nk_bf16_to_f32_best(&((NkBF16ScalarObject *)self)->value, &a, nk_cap_cpus_k);
    else if (PyFloat_Check(self)) a = (nk_f32_t)PyFloat_AsDouble(self);
    else if (PyLong_Check(self)) a = (nk_f32_t)PyLong_AsDouble(self);
    else Py_RETURN_NOTIMPLEMENTED;

    if (Py_TYPE(other) == NkBF16Scalar_Type)
        nk_bf16_to_f32_best(&((NkBF16ScalarObject *)other)->value, &b, nk_cap_cpus_k);
    else if (PyFloat_Check(other)) b = (nk_f32_t)PyFloat_AsDouble(other);
    else if (PyLong_Check(other)) b = (nk_f32_t)PyLong_AsDouble(other);
    else Py_RETURN_NOTIMPLEMENTED;

    result = a + b;
    NkBF16ScalarObject *res = PyObject_New(NkBF16ScalarObject, NkBF16Scalar_Type);
    if (res == NULL) return NULL;
    nk_f32_to_bf16_best(&result, &res->value, nk_cap_cpus_k);
    return (PyObject *)res;
}

static PyObject *NkBF16Scalar_sub(PyObject *self, PyObject *other) {
    nk_f32_t a, b, result;

    if (Py_TYPE(self) == NkBF16Scalar_Type)
        nk_bf16_to_f32_best(&((NkBF16ScalarObject *)self)->value, &a, nk_cap_cpus_k);
    else if (PyFloat_Check(self)) a = (nk_f32_t)PyFloat_AsDouble(self);
    else if (PyLong_Check(self)) a = (nk_f32_t)PyLong_AsDouble(self);
    else Py_RETURN_NOTIMPLEMENTED;

    if (Py_TYPE(other) == NkBF16Scalar_Type)
        nk_bf16_to_f32_best(&((NkBF16ScalarObject *)other)->value, &b, nk_cap_cpus_k);
    else if (PyFloat_Check(other)) b = (nk_f32_t)PyFloat_AsDouble(other);
    else if (PyLong_Check(other)) b = (nk_f32_t)PyLong_AsDouble(other);
    else Py_RETURN_NOTIMPLEMENTED;

    result = a - b;
    NkBF16ScalarObject *res = PyObject_New(NkBF16ScalarObject, NkBF16Scalar_Type);
    if (res == NULL) return NULL;
    nk_f32_to_bf16_best(&result, &res->value, nk_cap_cpus_k);
    return (PyObject *)res;
}

static PyObject *NkBF16Scalar_mul(PyObject *self, PyObject *other) {
    nk_f32_t a, b, result;

    if (Py_TYPE(self) == NkBF16Scalar_Type)
        nk_bf16_to_f32_best(&((NkBF16ScalarObject *)self)->value, &a, nk_cap_cpus_k);
    else if (PyFloat_Check(self)) a = (nk_f32_t)PyFloat_AsDouble(self);
    else if (PyLong_Check(self)) a = (nk_f32_t)PyLong_AsDouble(self);
    else Py_RETURN_NOTIMPLEMENTED;

    if (Py_TYPE(other) == NkBF16Scalar_Type)
        nk_bf16_to_f32_best(&((NkBF16ScalarObject *)other)->value, &b, nk_cap_cpus_k);
    else if (PyFloat_Check(other)) b = (nk_f32_t)PyFloat_AsDouble(other);
    else if (PyLong_Check(other)) b = (nk_f32_t)PyLong_AsDouble(other);
    else Py_RETURN_NOTIMPLEMENTED;

    result = a * b;
    NkBF16ScalarObject *res = PyObject_New(NkBF16ScalarObject, NkBF16Scalar_Type);
    if (res == NULL) return NULL;
    nk_f32_to_bf16_best(&result, &res->value, nk_cap_cpus_k);
    return (PyObject *)res;
}

static PyObject *NkBF16Scalar_div(PyObject *self, PyObject *other) {
    nk_f32_t a, b, result;

    if (Py_TYPE(self) == NkBF16Scalar_Type)
        nk_bf16_to_f32_best(&((NkBF16ScalarObject *)self)->value, &a, nk_cap_cpus_k);
    else if (PyFloat_Check(self)) a = (nk_f32_t)PyFloat_AsDouble(self);
    else if (PyLong_Check(self)) a = (nk_f32_t)PyLong_AsDouble(self);
    else Py_RETURN_NOTIMPLEMENTED;

    if (Py_TYPE(other) == NkBF16Scalar_Type)
        nk_bf16_to_f32_best(&((NkBF16ScalarObject *)other)->value, &b, nk_cap_cpus_k);
    else if (PyFloat_Check(other)) b = (nk_f32_t)PyFloat_AsDouble(other);
    else if (PyLong_Check(other)) b = (nk_f32_t)PyLong_AsDouble(other);
    else Py_RETURN_NOTIMPLEMENTED;

    if (b == 0.0f) {
        PyErr_SetString(PyExc_ZeroDivisionError, "bf16 division by zero");
        return NULL;
    }

    result = a / b;
    NkBF16ScalarObject *res = PyObject_New(NkBF16ScalarObject, NkBF16Scalar_Type);
    if (res == NULL) return NULL;
    nk_f32_to_bf16_best(&result, &res->value, nk_cap_cpus_k);
    return (PyObject *)res;
}

static PyObject *NkBF16Scalar_neg(NkBF16ScalarObject *self) {
    nk_f32_t f32_val;
    nk_bf16_to_f32_best(&self->value, &f32_val, nk_cap_cpus_k);
    f32_val = -f32_val;

    NkBF16ScalarObject *res = PyObject_New(NkBF16ScalarObject, NkBF16Scalar_Type);
    if (res == NULL) return NULL;
    nk_f32_to_bf16_best(&f32_val, &res->value, nk_cap_cpus_k);
    return (PyObject *)res;
}

static PyObject *NkBF16Scalar_pos(NkBF16ScalarObject *self) {
    Py_INCREF((PyObject *)self);
    return (PyObject *)self;
}

static PyObject *NkBF16Scalar_abs(NkBF16ScalarObject *self) {
    nk_f32_t f32_val;
    nk_bf16_to_f32_best(&self->value, &f32_val, nk_cap_cpus_k);
    if (f32_val < 0) f32_val = -f32_val;

    NkBF16ScalarObject *res = PyObject_New(NkBF16ScalarObject, NkBF16Scalar_Type);
    if (res == NULL) return NULL;
    nk_f32_to_bf16_best(&f32_val, &res->value, nk_cap_cpus_k);
    return (PyObject *)res;
}

static int NkBF16Scalar_bool(NkBF16ScalarObject *self) {
    nk_f32_t f32_val;
    nk_bf16_to_f32_best(&self->value, &f32_val, nk_cap_cpus_k);
    return f32_val != 0.0f;
}

static char const doc_bf16[] =                                                      //
    "bf16(value=0, /)\n--\n\n"                                                      //
    "BFloat16 (16-bit) floating-point scalar.\n\n"                                  //
    "Layout: sign(1) + exponent(8) + mantissa(7), bias=127.\n\n"                    //
    "Range: ±3.39e38, the same dynamic range as f32, epsilon at 1.0: ~7.81e-3.\n\n" //
    "32,514 of 65,280 finite values (49.8%) fall in [-1, +1].\n\n"                  //
    "Wider dynamic range than f16 but lower precision (7 vs 10 mantissa bits).";

PyTypeObject *NkBF16Scalar_Type;

static PyObject *nk_scalar_type_dtype(PyObject *type, void *closure) {
    nk_unused_(closure);
    return nk_scalar_dtype((PyTypeObject *)type);
}

static PyObject *nk_scalar_instance_dtype(PyObject *self, void *closure) {
    nk_unused_(closure);
    return nk_scalar_dtype(Py_TYPE(self));
}

static PyGetSetDef nk_scalar_getset[] = {
    {"dtype", nk_scalar_instance_dtype, NULL, "The NumPy dtype registered for this scalar type.", NULL},
    {NULL, NULL, NULL, NULL, NULL},
};

/** NumPy reads @c dtype off the class, which on an immutable type only a metaclass answers. */
static PyGetSetDef nk_scalar_meta_getset[] = {
    {"dtype", nk_scalar_type_dtype, NULL, "The NumPy dtype registered for this scalar type.", NULL},
    {NULL, NULL, NULL, NULL, NULL},
};

static PyType_Slot nk_scalar_meta_slots[] = {
    {Py_tp_getset, nk_scalar_meta_getset},
    {0, NULL},
};

static PyType_Spec nk_scalar_meta_spec = {
    .name = "numkong._ScalarType",
    .flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_IMMUTABLETYPE,
    .slots = nk_scalar_meta_slots,
};

static PyType_Slot NkBF16Scalar_slots[] = {
    {Py_tp_new, (void *)NkBF16Scalar_new},
    {Py_tp_repr, (void *)NkBF16Scalar_repr},
    {Py_tp_str, (void *)NkBF16Scalar_string},
    {Py_tp_hash, (void *)NkBF16Scalar_hash},
    {Py_tp_richcompare, (void *)NkBF16Scalar_richcompare},
    {Py_nb_add, (void *)NkBF16Scalar_add},
    {Py_nb_subtract, (void *)NkBF16Scalar_sub},
    {Py_nb_multiply, (void *)NkBF16Scalar_mul},
    {Py_nb_true_divide, (void *)NkBF16Scalar_div},
    {Py_nb_negative, (void *)NkBF16Scalar_neg},
    {Py_nb_positive, (void *)NkBF16Scalar_pos},
    {Py_nb_absolute, (void *)NkBF16Scalar_abs},
    {Py_nb_bool, (void *)NkBF16Scalar_bool},
    {Py_nb_float, (void *)NkBF16Scalar_float},
    {Py_nb_int, (void *)NkBF16Scalar_int},
    {Py_tp_doc, (void *)doc_bf16},
    {Py_tp_getset, nk_scalar_getset},
    {0, NULL},
};

static PyType_Spec NkBF16Scalar_spec = {
    .name = "numkong.bf16",
    .basicsize = sizeof(NkBF16ScalarObject),
    .flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_IMMUTABLETYPE,
    .slots = NkBF16Scalar_slots,
};

static PyObject *NkE4M3Scalar_new(PyTypeObject *type, PyObject *args, PyObject *kwds) {
    NkE4M3ScalarObject *self = (NkE4M3ScalarObject *)PyType_GenericAlloc(type, 0);
    if (self == NULL) return NULL;

    double value = 0.0;
    Py_ssize_t nargs = PyTuple_Size(args);
    if (nargs > 1 || (kwds && PyDict_Size(kwds))) {
        Py_DECREF(self);
        PyErr_SetString(PyExc_TypeError, "e4m3() takes at most 1 argument, by position");
        return NULL;
    }
    if (nargs == 1) {
        value = PyFloat_AsDouble(PyTuple_GetItem(args, 0));
        if (value == -1.0 && PyErr_Occurred()) {
            Py_DECREF(self);
            return NULL;
        }
    }

    nk_f32_t f32_val = (nk_f32_t)value;
    nk_f32_to_e4m3_best(&f32_val, &self->value, nk_cap_cpus_k);
    return (PyObject *)self;
}

static PyObject *NkE4M3Scalar_repr(NkE4M3ScalarObject *self) {
    nk_f32_t f32_val;
    nk_e4m3_to_f32_best(&self->value, &f32_val, nk_cap_cpus_k);
    char buf[64];
    snprintf(buf, sizeof(buf), "e4m3(%.6g)", (double)f32_val);
    return PyUnicode_FromString(buf);
}

static PyObject *NkE4M3Scalar_string(NkE4M3ScalarObject *self) {
    nk_f32_t f32_val;
    nk_e4m3_to_f32_best(&self->value, &f32_val, nk_cap_cpus_k);
    char buf[32];
    snprintf(buf, sizeof(buf), "%.6g", (double)f32_val);
    return PyUnicode_FromString(buf);
}

static PyObject *NkE4M3Scalar_float(NkE4M3ScalarObject *self) {
    nk_f32_t f32_val;
    nk_e4m3_to_f32_best(&self->value, &f32_val, nk_cap_cpus_k);
    return PyFloat_FromDouble((double)f32_val);
}

static PyObject *NkE4M3Scalar_int(NkE4M3ScalarObject *self) {
    nk_f32_t f32_val;
    nk_e4m3_to_f32_best(&self->value, &f32_val, nk_cap_cpus_k);
    return PyLong_FromDouble((double)f32_val);
}

static Py_hash_t NkE4M3Scalar_hash(NkE4M3ScalarObject *self) {
    nk_f32_t f32_val;
    nk_e4m3_to_f32_best(&self->value, &f32_val, nk_cap_cpus_k);
    return hash_double((double)f32_val);
}

static PyObject *NkE4M3Scalar_richcompare(PyObject *self, PyObject *other, int op) {
    if (Py_TYPE(self) == NkE4M3Scalar_Type && Py_TYPE(other) == NkE4M3Scalar_Type)
        return richcompare_from_int(nk_e4m3_order_best(((NkE4M3ScalarObject *)self)->value,
                                                       ((NkE4M3ScalarObject *)other)->value, nk_cap_cpus_k),
                                    op);

    nk_fui64_t a_fui64, b_fui64;
    nk_f32_t temporary_f32;

    if (Py_TYPE(self) == NkE4M3Scalar_Type)
        nk_e4m3_to_f32_best(&((NkE4M3ScalarObject *)self)->value, &temporary_f32, nk_cap_cpus_k),
            a_fui64.f = temporary_f32;
    else if (PyFloat_Check(self)) a_fui64.f = PyFloat_AsDouble(self);
    else if (PyLong_Check(self)) a_fui64.f = PyLong_AsDouble(self);
    else Py_RETURN_NOTIMPLEMENTED;

    if (Py_TYPE(other) == NkE4M3Scalar_Type)
        nk_e4m3_to_f32_best(&((NkE4M3ScalarObject *)other)->value, &temporary_f32, nk_cap_cpus_k),
            b_fui64.f = temporary_f32;
    else if (PyFloat_Check(other)) b_fui64.f = PyFloat_AsDouble(other);
    else if (PyLong_Check(other)) b_fui64.f = PyLong_AsDouble(other);
    else Py_RETURN_NOTIMPLEMENTED;

    return richcompare_from_int((a_fui64.f > b_fui64.f) - (a_fui64.f < b_fui64.f), op);
}

static PyObject *NkE4M3Scalar_add(PyObject *self, PyObject *other) {
    nk_f32_t a, b, result;

    if (Py_TYPE(self) == NkE4M3Scalar_Type)
        nk_e4m3_to_f32_best(&((NkE4M3ScalarObject *)self)->value, &a, nk_cap_cpus_k);
    else if (PyFloat_Check(self)) a = (nk_f32_t)PyFloat_AsDouble(self);
    else if (PyLong_Check(self)) a = (nk_f32_t)PyLong_AsDouble(self);
    else Py_RETURN_NOTIMPLEMENTED;

    if (Py_TYPE(other) == NkE4M3Scalar_Type)
        nk_e4m3_to_f32_best(&((NkE4M3ScalarObject *)other)->value, &b, nk_cap_cpus_k);
    else if (PyFloat_Check(other)) b = (nk_f32_t)PyFloat_AsDouble(other);
    else if (PyLong_Check(other)) b = (nk_f32_t)PyLong_AsDouble(other);
    else Py_RETURN_NOTIMPLEMENTED;

    result = a + b;
    NkE4M3ScalarObject *res = PyObject_New(NkE4M3ScalarObject, NkE4M3Scalar_Type);
    if (res == NULL) return NULL;
    nk_f32_to_e4m3_best(&result, &res->value, nk_cap_cpus_k);
    return (PyObject *)res;
}

static PyObject *NkE4M3Scalar_sub(PyObject *self, PyObject *other) {
    nk_f32_t a, b, result;

    if (Py_TYPE(self) == NkE4M3Scalar_Type)
        nk_e4m3_to_f32_best(&((NkE4M3ScalarObject *)self)->value, &a, nk_cap_cpus_k);
    else if (PyFloat_Check(self)) a = (nk_f32_t)PyFloat_AsDouble(self);
    else if (PyLong_Check(self)) a = (nk_f32_t)PyLong_AsDouble(self);
    else Py_RETURN_NOTIMPLEMENTED;

    if (Py_TYPE(other) == NkE4M3Scalar_Type)
        nk_e4m3_to_f32_best(&((NkE4M3ScalarObject *)other)->value, &b, nk_cap_cpus_k);
    else if (PyFloat_Check(other)) b = (nk_f32_t)PyFloat_AsDouble(other);
    else if (PyLong_Check(other)) b = (nk_f32_t)PyLong_AsDouble(other);
    else Py_RETURN_NOTIMPLEMENTED;

    result = a - b;
    NkE4M3ScalarObject *res = PyObject_New(NkE4M3ScalarObject, NkE4M3Scalar_Type);
    if (res == NULL) return NULL;
    nk_f32_to_e4m3_best(&result, &res->value, nk_cap_cpus_k);
    return (PyObject *)res;
}

static PyObject *NkE4M3Scalar_mul(PyObject *self, PyObject *other) {
    nk_f32_t a, b, result;

    if (Py_TYPE(self) == NkE4M3Scalar_Type)
        nk_e4m3_to_f32_best(&((NkE4M3ScalarObject *)self)->value, &a, nk_cap_cpus_k);
    else if (PyFloat_Check(self)) a = (nk_f32_t)PyFloat_AsDouble(self);
    else if (PyLong_Check(self)) a = (nk_f32_t)PyLong_AsDouble(self);
    else Py_RETURN_NOTIMPLEMENTED;

    if (Py_TYPE(other) == NkE4M3Scalar_Type)
        nk_e4m3_to_f32_best(&((NkE4M3ScalarObject *)other)->value, &b, nk_cap_cpus_k);
    else if (PyFloat_Check(other)) b = (nk_f32_t)PyFloat_AsDouble(other);
    else if (PyLong_Check(other)) b = (nk_f32_t)PyLong_AsDouble(other);
    else Py_RETURN_NOTIMPLEMENTED;

    result = a * b;
    NkE4M3ScalarObject *res = PyObject_New(NkE4M3ScalarObject, NkE4M3Scalar_Type);
    if (res == NULL) return NULL;
    nk_f32_to_e4m3_best(&result, &res->value, nk_cap_cpus_k);
    return (PyObject *)res;
}

static PyObject *NkE4M3Scalar_div(PyObject *self, PyObject *other) {
    nk_f32_t a, b, result;

    if (Py_TYPE(self) == NkE4M3Scalar_Type)
        nk_e4m3_to_f32_best(&((NkE4M3ScalarObject *)self)->value, &a, nk_cap_cpus_k);
    else if (PyFloat_Check(self)) a = (nk_f32_t)PyFloat_AsDouble(self);
    else if (PyLong_Check(self)) a = (nk_f32_t)PyLong_AsDouble(self);
    else Py_RETURN_NOTIMPLEMENTED;

    if (Py_TYPE(other) == NkE4M3Scalar_Type)
        nk_e4m3_to_f32_best(&((NkE4M3ScalarObject *)other)->value, &b, nk_cap_cpus_k);
    else if (PyFloat_Check(other)) b = (nk_f32_t)PyFloat_AsDouble(other);
    else if (PyLong_Check(other)) b = (nk_f32_t)PyLong_AsDouble(other);
    else Py_RETURN_NOTIMPLEMENTED;

    if (b == 0.0f) {
        PyErr_SetString(PyExc_ZeroDivisionError, "e4m3 division by zero");
        return NULL;
    }

    result = a / b;
    NkE4M3ScalarObject *res = PyObject_New(NkE4M3ScalarObject, NkE4M3Scalar_Type);
    if (res == NULL) return NULL;
    nk_f32_to_e4m3_best(&result, &res->value, nk_cap_cpus_k);
    return (PyObject *)res;
}

static PyObject *NkE4M3Scalar_neg(NkE4M3ScalarObject *self) {
    nk_f32_t f32_val;
    nk_e4m3_to_f32_best(&self->value, &f32_val, nk_cap_cpus_k);
    f32_val = -f32_val;

    NkE4M3ScalarObject *res = PyObject_New(NkE4M3ScalarObject, NkE4M3Scalar_Type);
    if (res == NULL) return NULL;
    nk_f32_to_e4m3_best(&f32_val, &res->value, nk_cap_cpus_k);
    return (PyObject *)res;
}

static PyObject *NkE4M3Scalar_pos(NkE4M3ScalarObject *self) {
    Py_INCREF((PyObject *)self);
    return (PyObject *)self;
}

static PyObject *NkE4M3Scalar_abs(NkE4M3ScalarObject *self) {
    nk_f32_t f32_val;
    nk_e4m3_to_f32_best(&self->value, &f32_val, nk_cap_cpus_k);
    if (f32_val < 0) f32_val = -f32_val;

    NkE4M3ScalarObject *res = PyObject_New(NkE4M3ScalarObject, NkE4M3Scalar_Type);
    if (res == NULL) return NULL;
    nk_f32_to_e4m3_best(&f32_val, &res->value, nk_cap_cpus_k);
    return (PyObject *)res;
}

static int NkE4M3Scalar_bool(NkE4M3ScalarObject *self) {
    nk_f32_t f32_val;
    nk_e4m3_to_f32_best(&self->value, &f32_val, nk_cap_cpus_k);
    return f32_val != 0.0f;
}

static char const doc_e4m3[] =                                   //
    "e4m3(value=0, /)\n--\n\n"                                   //
    "8-bit E4M3, an OCP FP8 format, floating-point scalar.\n\n"  //
    "Layout: sign(1) + exponent(4) + mantissa(3), bias=7.\n\n"   //
    "Range: ±448, no infinities, NaN only as 0x7F and 0xFF.\n\n" //
    "114 of 254 finite values (44.9%) fall in [-1, +1].\n\n"     //
    "Exact integer dot products via exponent-sum binning (29 bins).";

PyTypeObject *NkE4M3Scalar_Type;

static PyType_Slot NkE4M3Scalar_slots[] = {
    {Py_tp_new, (void *)NkE4M3Scalar_new},
    {Py_tp_repr, (void *)NkE4M3Scalar_repr},
    {Py_tp_str, (void *)NkE4M3Scalar_string},
    {Py_tp_hash, (void *)NkE4M3Scalar_hash},
    {Py_tp_richcompare, (void *)NkE4M3Scalar_richcompare},
    {Py_nb_add, (void *)NkE4M3Scalar_add},
    {Py_nb_subtract, (void *)NkE4M3Scalar_sub},
    {Py_nb_multiply, (void *)NkE4M3Scalar_mul},
    {Py_nb_true_divide, (void *)NkE4M3Scalar_div},
    {Py_nb_negative, (void *)NkE4M3Scalar_neg},
    {Py_nb_positive, (void *)NkE4M3Scalar_pos},
    {Py_nb_absolute, (void *)NkE4M3Scalar_abs},
    {Py_nb_bool, (void *)NkE4M3Scalar_bool},
    {Py_nb_float, (void *)NkE4M3Scalar_float},
    {Py_nb_int, (void *)NkE4M3Scalar_int},
    {Py_tp_doc, (void *)doc_e4m3},
    {Py_tp_getset, nk_scalar_getset},
    {0, NULL},
};

static PyType_Spec NkE4M3Scalar_spec = {
    .name = "numkong.e4m3",
    .basicsize = sizeof(NkE4M3ScalarObject),
    .flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_IMMUTABLETYPE,
    .slots = NkE4M3Scalar_slots,
};

static PyObject *NkE5M2Scalar_new(PyTypeObject *type, PyObject *args, PyObject *kwds) {
    NkE5M2ScalarObject *self = (NkE5M2ScalarObject *)PyType_GenericAlloc(type, 0);
    if (self == NULL) return NULL;

    double value = 0.0;
    Py_ssize_t nargs = PyTuple_Size(args);
    if (nargs > 1 || (kwds && PyDict_Size(kwds))) {
        Py_DECREF(self);
        PyErr_SetString(PyExc_TypeError, "e5m2() takes at most 1 argument, by position");
        return NULL;
    }
    if (nargs == 1) {
        value = PyFloat_AsDouble(PyTuple_GetItem(args, 0));
        if (value == -1.0 && PyErr_Occurred()) {
            Py_DECREF(self);
            return NULL;
        }
    }

    nk_f32_t f32_val = (nk_f32_t)value;
    nk_f32_to_e5m2_best(&f32_val, &self->value, nk_cap_cpus_k);
    return (PyObject *)self;
}

static PyObject *NkE5M2Scalar_repr(NkE5M2ScalarObject *self) {
    nk_f32_t f32_val;
    nk_e5m2_to_f32_best(&self->value, &f32_val, nk_cap_cpus_k);
    char buf[64];
    snprintf(buf, sizeof(buf), "e5m2(%.6g)", (double)f32_val);
    return PyUnicode_FromString(buf);
}

static PyObject *NkE5M2Scalar_string(NkE5M2ScalarObject *self) {
    nk_f32_t f32_val;
    nk_e5m2_to_f32_best(&self->value, &f32_val, nk_cap_cpus_k);
    char buf[32];
    snprintf(buf, sizeof(buf), "%.6g", (double)f32_val);
    return PyUnicode_FromString(buf);
}

static PyObject *NkE5M2Scalar_float(NkE5M2ScalarObject *self) {
    nk_f32_t f32_val;
    nk_e5m2_to_f32_best(&self->value, &f32_val, nk_cap_cpus_k);
    return PyFloat_FromDouble((double)f32_val);
}

static PyObject *NkE5M2Scalar_int(NkE5M2ScalarObject *self) {
    nk_f32_t f32_val;
    nk_e5m2_to_f32_best(&self->value, &f32_val, nk_cap_cpus_k);
    return PyLong_FromDouble((double)f32_val);
}

static Py_hash_t NkE5M2Scalar_hash(NkE5M2ScalarObject *self) {
    nk_f32_t f32_val;
    nk_e5m2_to_f32_best(&self->value, &f32_val, nk_cap_cpus_k);
    return hash_double((double)f32_val);
}

static PyObject *NkE5M2Scalar_richcompare(PyObject *self, PyObject *other, int op) {
    if (Py_TYPE(self) == NkE5M2Scalar_Type && Py_TYPE(other) == NkE5M2Scalar_Type)
        return richcompare_from_int(nk_e5m2_order_best(((NkE5M2ScalarObject *)self)->value,
                                                       ((NkE5M2ScalarObject *)other)->value, nk_cap_cpus_k),
                                    op);

    nk_fui64_t a_fui64, b_fui64;
    nk_f32_t temporary_f32;

    if (Py_TYPE(self) == NkE5M2Scalar_Type)
        nk_e5m2_to_f32_best(&((NkE5M2ScalarObject *)self)->value, &temporary_f32, nk_cap_cpus_k),
            a_fui64.f = temporary_f32;
    else if (PyFloat_Check(self)) a_fui64.f = PyFloat_AsDouble(self);
    else if (PyLong_Check(self)) a_fui64.f = PyLong_AsDouble(self);
    else Py_RETURN_NOTIMPLEMENTED;

    if (Py_TYPE(other) == NkE5M2Scalar_Type)
        nk_e5m2_to_f32_best(&((NkE5M2ScalarObject *)other)->value, &temporary_f32, nk_cap_cpus_k),
            b_fui64.f = temporary_f32;
    else if (PyFloat_Check(other)) b_fui64.f = PyFloat_AsDouble(other);
    else if (PyLong_Check(other)) b_fui64.f = PyLong_AsDouble(other);
    else Py_RETURN_NOTIMPLEMENTED;

    return richcompare_from_int((a_fui64.f > b_fui64.f) - (a_fui64.f < b_fui64.f), op);
}

static PyObject *NkE5M2Scalar_add(PyObject *self, PyObject *other) {
    nk_f32_t a, b, result;

    if (Py_TYPE(self) == NkE5M2Scalar_Type)
        nk_e5m2_to_f32_best(&((NkE5M2ScalarObject *)self)->value, &a, nk_cap_cpus_k);
    else if (PyFloat_Check(self)) a = (nk_f32_t)PyFloat_AsDouble(self);
    else if (PyLong_Check(self)) a = (nk_f32_t)PyLong_AsDouble(self);
    else Py_RETURN_NOTIMPLEMENTED;

    if (Py_TYPE(other) == NkE5M2Scalar_Type)
        nk_e5m2_to_f32_best(&((NkE5M2ScalarObject *)other)->value, &b, nk_cap_cpus_k);
    else if (PyFloat_Check(other)) b = (nk_f32_t)PyFloat_AsDouble(other);
    else if (PyLong_Check(other)) b = (nk_f32_t)PyLong_AsDouble(other);
    else Py_RETURN_NOTIMPLEMENTED;

    result = a + b;
    NkE5M2ScalarObject *res = PyObject_New(NkE5M2ScalarObject, NkE5M2Scalar_Type);
    if (res == NULL) return NULL;
    nk_f32_to_e5m2_best(&result, &res->value, nk_cap_cpus_k);
    return (PyObject *)res;
}

static PyObject *NkE5M2Scalar_sub(PyObject *self, PyObject *other) {
    nk_f32_t a, b, result;

    if (Py_TYPE(self) == NkE5M2Scalar_Type)
        nk_e5m2_to_f32_best(&((NkE5M2ScalarObject *)self)->value, &a, nk_cap_cpus_k);
    else if (PyFloat_Check(self)) a = (nk_f32_t)PyFloat_AsDouble(self);
    else if (PyLong_Check(self)) a = (nk_f32_t)PyLong_AsDouble(self);
    else Py_RETURN_NOTIMPLEMENTED;

    if (Py_TYPE(other) == NkE5M2Scalar_Type)
        nk_e5m2_to_f32_best(&((NkE5M2ScalarObject *)other)->value, &b, nk_cap_cpus_k);
    else if (PyFloat_Check(other)) b = (nk_f32_t)PyFloat_AsDouble(other);
    else if (PyLong_Check(other)) b = (nk_f32_t)PyLong_AsDouble(other);
    else Py_RETURN_NOTIMPLEMENTED;

    result = a - b;
    NkE5M2ScalarObject *res = PyObject_New(NkE5M2ScalarObject, NkE5M2Scalar_Type);
    if (res == NULL) return NULL;
    nk_f32_to_e5m2_best(&result, &res->value, nk_cap_cpus_k);
    return (PyObject *)res;
}

static PyObject *NkE5M2Scalar_mul(PyObject *self, PyObject *other) {
    nk_f32_t a, b, result;

    if (Py_TYPE(self) == NkE5M2Scalar_Type)
        nk_e5m2_to_f32_best(&((NkE5M2ScalarObject *)self)->value, &a, nk_cap_cpus_k);
    else if (PyFloat_Check(self)) a = (nk_f32_t)PyFloat_AsDouble(self);
    else if (PyLong_Check(self)) a = (nk_f32_t)PyLong_AsDouble(self);
    else Py_RETURN_NOTIMPLEMENTED;

    if (Py_TYPE(other) == NkE5M2Scalar_Type)
        nk_e5m2_to_f32_best(&((NkE5M2ScalarObject *)other)->value, &b, nk_cap_cpus_k);
    else if (PyFloat_Check(other)) b = (nk_f32_t)PyFloat_AsDouble(other);
    else if (PyLong_Check(other)) b = (nk_f32_t)PyLong_AsDouble(other);
    else Py_RETURN_NOTIMPLEMENTED;

    result = a * b;
    NkE5M2ScalarObject *res = PyObject_New(NkE5M2ScalarObject, NkE5M2Scalar_Type);
    if (res == NULL) return NULL;
    nk_f32_to_e5m2_best(&result, &res->value, nk_cap_cpus_k);
    return (PyObject *)res;
}

static PyObject *NkE5M2Scalar_div(PyObject *self, PyObject *other) {
    nk_f32_t a, b, result;

    if (Py_TYPE(self) == NkE5M2Scalar_Type)
        nk_e5m2_to_f32_best(&((NkE5M2ScalarObject *)self)->value, &a, nk_cap_cpus_k);
    else if (PyFloat_Check(self)) a = (nk_f32_t)PyFloat_AsDouble(self);
    else if (PyLong_Check(self)) a = (nk_f32_t)PyLong_AsDouble(self);
    else Py_RETURN_NOTIMPLEMENTED;

    if (Py_TYPE(other) == NkE5M2Scalar_Type)
        nk_e5m2_to_f32_best(&((NkE5M2ScalarObject *)other)->value, &b, nk_cap_cpus_k);
    else if (PyFloat_Check(other)) b = (nk_f32_t)PyFloat_AsDouble(other);
    else if (PyLong_Check(other)) b = (nk_f32_t)PyLong_AsDouble(other);
    else Py_RETURN_NOTIMPLEMENTED;

    if (b == 0.0f) {
        PyErr_SetString(PyExc_ZeroDivisionError, "e5m2 division by zero");
        return NULL;
    }

    result = a / b;
    NkE5M2ScalarObject *res = PyObject_New(NkE5M2ScalarObject, NkE5M2Scalar_Type);
    if (res == NULL) return NULL;
    nk_f32_to_e5m2_best(&result, &res->value, nk_cap_cpus_k);
    return (PyObject *)res;
}

static PyObject *NkE5M2Scalar_neg(NkE5M2ScalarObject *self) {
    nk_f32_t f32_val;
    nk_e5m2_to_f32_best(&self->value, &f32_val, nk_cap_cpus_k);
    f32_val = -f32_val;

    NkE5M2ScalarObject *res = PyObject_New(NkE5M2ScalarObject, NkE5M2Scalar_Type);
    if (res == NULL) return NULL;
    nk_f32_to_e5m2_best(&f32_val, &res->value, nk_cap_cpus_k);
    return (PyObject *)res;
}

static PyObject *NkE5M2Scalar_pos(NkE5M2ScalarObject *self) {
    Py_INCREF((PyObject *)self);
    return (PyObject *)self;
}

static PyObject *NkE5M2Scalar_abs(NkE5M2ScalarObject *self) {
    nk_f32_t f32_val;
    nk_e5m2_to_f32_best(&self->value, &f32_val, nk_cap_cpus_k);
    if (f32_val < 0) f32_val = -f32_val;

    NkE5M2ScalarObject *res = PyObject_New(NkE5M2ScalarObject, NkE5M2Scalar_Type);
    if (res == NULL) return NULL;
    nk_f32_to_e5m2_best(&f32_val, &res->value, nk_cap_cpus_k);
    return (PyObject *)res;
}

static int NkE5M2Scalar_bool(NkE5M2ScalarObject *self) {
    nk_f32_t f32_val;
    nk_e5m2_to_f32_best(&self->value, &f32_val, nk_cap_cpus_k);
    return f32_val != 0.0f;
}

static char const doc_e5m2[] =                                                      //
    "e5m2(value=0, /)\n--\n\n"                                                      //
    "8-bit E5M2, an OCP FP8 format, floating-point scalar.\n\n"                     //
    "Layout: sign(1) + exponent(5) + mantissa(2), bias=15.\n\n"                     //
    "Range: ±57,344, supports infinities. Only 4 mantissa levels per exponent.\n\n" //
    "122 of 248 finite values (49.2%) fall in [-1, +1].\n\n"                        //
    "High cancellation risk in dot products.";

PyTypeObject *NkE5M2Scalar_Type;

static PyType_Slot NkE5M2Scalar_slots[] = {
    {Py_tp_new, (void *)NkE5M2Scalar_new},
    {Py_tp_repr, (void *)NkE5M2Scalar_repr},
    {Py_tp_str, (void *)NkE5M2Scalar_string},
    {Py_tp_hash, (void *)NkE5M2Scalar_hash},
    {Py_tp_richcompare, (void *)NkE5M2Scalar_richcompare},
    {Py_nb_add, (void *)NkE5M2Scalar_add},
    {Py_nb_subtract, (void *)NkE5M2Scalar_sub},
    {Py_nb_multiply, (void *)NkE5M2Scalar_mul},
    {Py_nb_true_divide, (void *)NkE5M2Scalar_div},
    {Py_nb_negative, (void *)NkE5M2Scalar_neg},
    {Py_nb_positive, (void *)NkE5M2Scalar_pos},
    {Py_nb_absolute, (void *)NkE5M2Scalar_abs},
    {Py_nb_bool, (void *)NkE5M2Scalar_bool},
    {Py_nb_float, (void *)NkE5M2Scalar_float},
    {Py_nb_int, (void *)NkE5M2Scalar_int},
    {Py_tp_doc, (void *)doc_e5m2},
    {Py_tp_getset, nk_scalar_getset},
    {0, NULL},
};

static PyType_Spec NkE5M2Scalar_spec = {
    .name = "numkong.e5m2",
    .basicsize = sizeof(NkE5M2ScalarObject),
    .flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_IMMUTABLETYPE,
    .slots = NkE5M2Scalar_slots,
};

static PyObject *NkF16Scalar_new(PyTypeObject *type, PyObject *args, PyObject *kwds) {
    NkF16ScalarObject *self = (NkF16ScalarObject *)PyType_GenericAlloc(type, 0);
    if (self == NULL) return NULL;

    double value = 0.0;
    Py_ssize_t nargs = PyTuple_Size(args);
    if (nargs > 1 || (kwds && PyDict_Size(kwds))) {
        Py_DECREF(self);
        PyErr_SetString(PyExc_TypeError, "f16() takes at most 1 argument, by position");
        return NULL;
    }
    if (nargs == 1) {
        value = PyFloat_AsDouble(PyTuple_GetItem(args, 0));
        if (value == -1.0 && PyErr_Occurred()) {
            Py_DECREF(self);
            return NULL;
        }
    }

    nk_f32_t f32_val = (nk_f32_t)value;
    nk_f32_to_f16_best(&f32_val, &self->value, nk_cap_cpus_k);
    return (PyObject *)self;
}

static PyObject *NkF16Scalar_repr(NkF16ScalarObject *self) {
    nk_f32_t f32_val;
    nk_f16_to_f32_best(&self->value, &f32_val, nk_cap_cpus_k);
    char buf[64];
    snprintf(buf, sizeof(buf), "f16(%.6g)", (double)f32_val);
    return PyUnicode_FromString(buf);
}

static PyObject *NkF16Scalar_string(NkF16ScalarObject *self) {
    nk_f32_t f32_val;
    nk_f16_to_f32_best(&self->value, &f32_val, nk_cap_cpus_k);
    char buf[32];
    snprintf(buf, sizeof(buf), "%.6g", (double)f32_val);
    return PyUnicode_FromString(buf);
}

static PyObject *NkF16Scalar_float(NkF16ScalarObject *self) {
    nk_f32_t f32_val;
    nk_f16_to_f32_best(&self->value, &f32_val, nk_cap_cpus_k);
    return PyFloat_FromDouble((double)f32_val);
}

static PyObject *NkF16Scalar_int(NkF16ScalarObject *self) {
    nk_f32_t f32_val;
    nk_f16_to_f32_best(&self->value, &f32_val, nk_cap_cpus_k);
    return PyLong_FromDouble((double)f32_val);
}

static Py_hash_t NkF16Scalar_hash(NkF16ScalarObject *self) {
    nk_f32_t f32_val;
    nk_f16_to_f32_best(&self->value, &f32_val, nk_cap_cpus_k);
    return hash_double((double)f32_val);
}

static PyObject *NkF16Scalar_richcompare(PyObject *self, PyObject *other, int op) {
    if (Py_TYPE(self) == NkF16Scalar_Type && Py_TYPE(other) == NkF16Scalar_Type)
        return richcompare_from_int(
            nk_f16_order_best(((NkF16ScalarObject *)self)->value, ((NkF16ScalarObject *)other)->value, nk_cap_cpus_k),
            op);

    nk_fui64_t a_fui64, b_fui64;
    nk_f32_t temporary_f32;

    if (Py_TYPE(self) == NkF16Scalar_Type)
        nk_f16_to_f32_best(&((NkF16ScalarObject *)self)->value, &temporary_f32, nk_cap_cpus_k),
            a_fui64.f = temporary_f32;
    else if (PyFloat_Check(self)) a_fui64.f = PyFloat_AsDouble(self);
    else if (PyLong_Check(self)) a_fui64.f = PyLong_AsDouble(self);
    else Py_RETURN_NOTIMPLEMENTED;

    if (Py_TYPE(other) == NkF16Scalar_Type)
        nk_f16_to_f32_best(&((NkF16ScalarObject *)other)->value, &temporary_f32, nk_cap_cpus_k),
            b_fui64.f = temporary_f32;
    else if (PyFloat_Check(other)) b_fui64.f = PyFloat_AsDouble(other);
    else if (PyLong_Check(other)) b_fui64.f = PyLong_AsDouble(other);
    else Py_RETURN_NOTIMPLEMENTED;

    return richcompare_from_int((a_fui64.f > b_fui64.f) - (a_fui64.f < b_fui64.f), op);
}

static PyObject *NkF16Scalar_add(PyObject *self, PyObject *other) {
    nk_f32_t a, b, result;

    if (Py_TYPE(self) == NkF16Scalar_Type) nk_f16_to_f32_best(&((NkF16ScalarObject *)self)->value, &a, nk_cap_cpus_k);
    else if (PyFloat_Check(self)) a = (nk_f32_t)PyFloat_AsDouble(self);
    else if (PyLong_Check(self)) a = (nk_f32_t)PyLong_AsDouble(self);
    else Py_RETURN_NOTIMPLEMENTED;

    if (Py_TYPE(other) == NkF16Scalar_Type) nk_f16_to_f32_best(&((NkF16ScalarObject *)other)->value, &b, nk_cap_cpus_k);
    else if (PyFloat_Check(other)) b = (nk_f32_t)PyFloat_AsDouble(other);
    else if (PyLong_Check(other)) b = (nk_f32_t)PyLong_AsDouble(other);
    else Py_RETURN_NOTIMPLEMENTED;

    result = a + b;
    NkF16ScalarObject *res = PyObject_New(NkF16ScalarObject, NkF16Scalar_Type);
    if (res == NULL) return NULL;
    nk_f32_to_f16_best(&result, &res->value, nk_cap_cpus_k);
    return (PyObject *)res;
}

static PyObject *NkF16Scalar_sub(PyObject *self, PyObject *other) {
    nk_f32_t a, b, result;

    if (Py_TYPE(self) == NkF16Scalar_Type) nk_f16_to_f32_best(&((NkF16ScalarObject *)self)->value, &a, nk_cap_cpus_k);
    else if (PyFloat_Check(self)) a = (nk_f32_t)PyFloat_AsDouble(self);
    else if (PyLong_Check(self)) a = (nk_f32_t)PyLong_AsDouble(self);
    else Py_RETURN_NOTIMPLEMENTED;

    if (Py_TYPE(other) == NkF16Scalar_Type) nk_f16_to_f32_best(&((NkF16ScalarObject *)other)->value, &b, nk_cap_cpus_k);
    else if (PyFloat_Check(other)) b = (nk_f32_t)PyFloat_AsDouble(other);
    else if (PyLong_Check(other)) b = (nk_f32_t)PyLong_AsDouble(other);
    else Py_RETURN_NOTIMPLEMENTED;

    result = a - b;
    NkF16ScalarObject *res = PyObject_New(NkF16ScalarObject, NkF16Scalar_Type);
    if (res == NULL) return NULL;
    nk_f32_to_f16_best(&result, &res->value, nk_cap_cpus_k);
    return (PyObject *)res;
}

static PyObject *NkF16Scalar_mul(PyObject *self, PyObject *other) {
    nk_f32_t a, b, result;

    if (Py_TYPE(self) == NkF16Scalar_Type) nk_f16_to_f32_best(&((NkF16ScalarObject *)self)->value, &a, nk_cap_cpus_k);
    else if (PyFloat_Check(self)) a = (nk_f32_t)PyFloat_AsDouble(self);
    else if (PyLong_Check(self)) a = (nk_f32_t)PyLong_AsDouble(self);
    else Py_RETURN_NOTIMPLEMENTED;

    if (Py_TYPE(other) == NkF16Scalar_Type) nk_f16_to_f32_best(&((NkF16ScalarObject *)other)->value, &b, nk_cap_cpus_k);
    else if (PyFloat_Check(other)) b = (nk_f32_t)PyFloat_AsDouble(other);
    else if (PyLong_Check(other)) b = (nk_f32_t)PyLong_AsDouble(other);
    else Py_RETURN_NOTIMPLEMENTED;

    result = a * b;
    NkF16ScalarObject *res = PyObject_New(NkF16ScalarObject, NkF16Scalar_Type);
    if (res == NULL) return NULL;
    nk_f32_to_f16_best(&result, &res->value, nk_cap_cpus_k);
    return (PyObject *)res;
}

static PyObject *NkF16Scalar_div(PyObject *self, PyObject *other) {
    nk_f32_t a, b, result;

    if (Py_TYPE(self) == NkF16Scalar_Type) nk_f16_to_f32_best(&((NkF16ScalarObject *)self)->value, &a, nk_cap_cpus_k);
    else if (PyFloat_Check(self)) a = (nk_f32_t)PyFloat_AsDouble(self);
    else if (PyLong_Check(self)) a = (nk_f32_t)PyLong_AsDouble(self);
    else Py_RETURN_NOTIMPLEMENTED;

    if (Py_TYPE(other) == NkF16Scalar_Type) nk_f16_to_f32_best(&((NkF16ScalarObject *)other)->value, &b, nk_cap_cpus_k);
    else if (PyFloat_Check(other)) b = (nk_f32_t)PyFloat_AsDouble(other);
    else if (PyLong_Check(other)) b = (nk_f32_t)PyLong_AsDouble(other);
    else Py_RETURN_NOTIMPLEMENTED;

    if (b == 0.0f) {
        PyErr_SetString(PyExc_ZeroDivisionError, "f16 division by zero");
        return NULL;
    }

    result = a / b;
    NkF16ScalarObject *res = PyObject_New(NkF16ScalarObject, NkF16Scalar_Type);
    if (res == NULL) return NULL;
    nk_f32_to_f16_best(&result, &res->value, nk_cap_cpus_k);
    return (PyObject *)res;
}

static PyObject *NkF16Scalar_neg(NkF16ScalarObject *self) {
    nk_f32_t f32_val;
    nk_f16_to_f32_best(&self->value, &f32_val, nk_cap_cpus_k);
    f32_val = -f32_val;

    NkF16ScalarObject *res = PyObject_New(NkF16ScalarObject, NkF16Scalar_Type);
    if (res == NULL) return NULL;
    nk_f32_to_f16_best(&f32_val, &res->value, nk_cap_cpus_k);
    return (PyObject *)res;
}

static PyObject *NkF16Scalar_pos(NkF16ScalarObject *self) {
    Py_INCREF((PyObject *)self);
    return (PyObject *)self;
}

static PyObject *NkF16Scalar_abs(NkF16ScalarObject *self) {
    nk_f32_t f32_val;
    nk_f16_to_f32_best(&self->value, &f32_val, nk_cap_cpus_k);
    if (f32_val < 0) f32_val = -f32_val;

    NkF16ScalarObject *res = PyObject_New(NkF16ScalarObject, NkF16Scalar_Type);
    if (res == NULL) return NULL;
    nk_f32_to_f16_best(&f32_val, &res->value, nk_cap_cpus_k);
    return (PyObject *)res;
}

static int NkF16Scalar_bool(NkF16ScalarObject *self) {
    nk_f32_t f32_val;
    nk_f16_to_f32_best(&self->value, &f32_val, nk_cap_cpus_k);
    return f32_val != 0.0f;
}

static char const doc_f16[] =                                      //
    "f16(value=0, /)\n--\n\n"                                      //
    "IEEE 754 half-precision (16-bit) floating-point scalar.\n\n"  //
    "Layout: sign(1) + exponent(5) + mantissa(10), bias=15.\n\n"   //
    "Range: ±65,504, epsilon at 1.0: ~9.77e-4.\n\n"                //
    "30,722 of 63,488 finite values (48.4%) fall in [-1, +1].\n\n" //
    "All arithmetic via f32 upcast/downcast.";

PyTypeObject *NkF16Scalar_Type;

static PyType_Slot NkF16Scalar_slots[] = {
    {Py_tp_new, (void *)NkF16Scalar_new},
    {Py_tp_repr, (void *)NkF16Scalar_repr},
    {Py_tp_str, (void *)NkF16Scalar_string},
    {Py_tp_hash, (void *)NkF16Scalar_hash},
    {Py_tp_richcompare, (void *)NkF16Scalar_richcompare},
    {Py_nb_add, (void *)NkF16Scalar_add},
    {Py_nb_subtract, (void *)NkF16Scalar_sub},
    {Py_nb_multiply, (void *)NkF16Scalar_mul},
    {Py_nb_true_divide, (void *)NkF16Scalar_div},
    {Py_nb_negative, (void *)NkF16Scalar_neg},
    {Py_nb_positive, (void *)NkF16Scalar_pos},
    {Py_nb_absolute, (void *)NkF16Scalar_abs},
    {Py_nb_bool, (void *)NkF16Scalar_bool},
    {Py_nb_float, (void *)NkF16Scalar_float},
    {Py_nb_int, (void *)NkF16Scalar_int},
    {Py_tp_doc, (void *)doc_f16},
    {Py_tp_getset, nk_scalar_getset},
    {0, NULL},
};

static PyType_Spec NkF16Scalar_spec = {
    .name = "numkong.f16",
    .basicsize = sizeof(NkF16ScalarObject),
    .flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_IMMUTABLETYPE,
    .slots = NkF16Scalar_slots,
};

static PyObject *NkE2M3Scalar_new(PyTypeObject *type, PyObject *args, PyObject *kwds) {
    NkE2M3ScalarObject *self = (NkE2M3ScalarObject *)PyType_GenericAlloc(type, 0);
    if (self == NULL) return NULL;

    double value = 0.0;
    Py_ssize_t nargs = PyTuple_Size(args);
    if (nargs > 1 || (kwds && PyDict_Size(kwds))) {
        Py_DECREF(self);
        PyErr_SetString(PyExc_TypeError, "e2m3() takes at most 1 argument, by position");
        return NULL;
    }
    if (nargs == 1) {
        value = PyFloat_AsDouble(PyTuple_GetItem(args, 0));
        if (value == -1.0 && PyErr_Occurred()) {
            Py_DECREF(self);
            return NULL;
        }
    }

    nk_f32_t f32_val = (nk_f32_t)value;
    nk_f32_to_e2m3_best(&f32_val, &self->value, nk_cap_cpus_k);
    return (PyObject *)self;
}

static PyObject *NkE2M3Scalar_repr(NkE2M3ScalarObject *self) {
    nk_f32_t f32_val;
    nk_e2m3_to_f32_best(&self->value, &f32_val, nk_cap_cpus_k);
    char buf[64];
    snprintf(buf, sizeof(buf), "e2m3(%.6g)", (double)f32_val);
    return PyUnicode_FromString(buf);
}

static PyObject *NkE2M3Scalar_string(NkE2M3ScalarObject *self) {
    nk_f32_t f32_val;
    nk_e2m3_to_f32_best(&self->value, &f32_val, nk_cap_cpus_k);
    char buf[32];
    snprintf(buf, sizeof(buf), "%.6g", (double)f32_val);
    return PyUnicode_FromString(buf);
}

static PyObject *NkE2M3Scalar_float(NkE2M3ScalarObject *self) {
    nk_f32_t f32_val;
    nk_e2m3_to_f32_best(&self->value, &f32_val, nk_cap_cpus_k);
    return PyFloat_FromDouble((double)f32_val);
}

static PyObject *NkE2M3Scalar_int(NkE2M3ScalarObject *self) {
    nk_f32_t f32_val;
    nk_e2m3_to_f32_best(&self->value, &f32_val, nk_cap_cpus_k);
    return PyLong_FromDouble((double)f32_val);
}

static Py_hash_t NkE2M3Scalar_hash(NkE2M3ScalarObject *self) {
    nk_f32_t f32_val;
    nk_e2m3_to_f32_best(&self->value, &f32_val, nk_cap_cpus_k);
    return hash_double((double)f32_val);
}

static PyObject *NkE2M3Scalar_richcompare(PyObject *self, PyObject *other, int op) {
    if (Py_TYPE(self) == NkE2M3Scalar_Type && Py_TYPE(other) == NkE2M3Scalar_Type)
        return richcompare_from_int(nk_e2m3_order_best(((NkE2M3ScalarObject *)self)->value,
                                                       ((NkE2M3ScalarObject *)other)->value, nk_cap_cpus_k),
                                    op);

    nk_fui64_t a_fui64, b_fui64;
    nk_f32_t temporary_f32;

    if (Py_TYPE(self) == NkE2M3Scalar_Type)
        nk_e2m3_to_f32_best(&((NkE2M3ScalarObject *)self)->value, &temporary_f32, nk_cap_cpus_k),
            a_fui64.f = temporary_f32;
    else if (PyFloat_Check(self)) a_fui64.f = PyFloat_AsDouble(self);
    else if (PyLong_Check(self)) a_fui64.f = PyLong_AsDouble(self);
    else Py_RETURN_NOTIMPLEMENTED;

    if (Py_TYPE(other) == NkE2M3Scalar_Type)
        nk_e2m3_to_f32_best(&((NkE2M3ScalarObject *)other)->value, &temporary_f32, nk_cap_cpus_k),
            b_fui64.f = temporary_f32;
    else if (PyFloat_Check(other)) b_fui64.f = PyFloat_AsDouble(other);
    else if (PyLong_Check(other)) b_fui64.f = PyLong_AsDouble(other);
    else Py_RETURN_NOTIMPLEMENTED;

    return richcompare_from_int((a_fui64.f > b_fui64.f) - (a_fui64.f < b_fui64.f), op);
}

static PyObject *NkE2M3Scalar_add(PyObject *self, PyObject *other) {
    nk_f32_t a, b, result;

    if (Py_TYPE(self) == NkE2M3Scalar_Type)
        nk_e2m3_to_f32_best(&((NkE2M3ScalarObject *)self)->value, &a, nk_cap_cpus_k);
    else if (PyFloat_Check(self)) a = (nk_f32_t)PyFloat_AsDouble(self);
    else if (PyLong_Check(self)) a = (nk_f32_t)PyLong_AsDouble(self);
    else Py_RETURN_NOTIMPLEMENTED;

    if (Py_TYPE(other) == NkE2M3Scalar_Type)
        nk_e2m3_to_f32_best(&((NkE2M3ScalarObject *)other)->value, &b, nk_cap_cpus_k);
    else if (PyFloat_Check(other)) b = (nk_f32_t)PyFloat_AsDouble(other);
    else if (PyLong_Check(other)) b = (nk_f32_t)PyLong_AsDouble(other);
    else Py_RETURN_NOTIMPLEMENTED;

    result = a + b;
    NkE2M3ScalarObject *res = PyObject_New(NkE2M3ScalarObject, NkE2M3Scalar_Type);
    if (res == NULL) return NULL;
    nk_f32_to_e2m3_best(&result, &res->value, nk_cap_cpus_k);
    return (PyObject *)res;
}

static PyObject *NkE2M3Scalar_sub(PyObject *self, PyObject *other) {
    nk_f32_t a, b, result;

    if (Py_TYPE(self) == NkE2M3Scalar_Type)
        nk_e2m3_to_f32_best(&((NkE2M3ScalarObject *)self)->value, &a, nk_cap_cpus_k);
    else if (PyFloat_Check(self)) a = (nk_f32_t)PyFloat_AsDouble(self);
    else if (PyLong_Check(self)) a = (nk_f32_t)PyLong_AsDouble(self);
    else Py_RETURN_NOTIMPLEMENTED;

    if (Py_TYPE(other) == NkE2M3Scalar_Type)
        nk_e2m3_to_f32_best(&((NkE2M3ScalarObject *)other)->value, &b, nk_cap_cpus_k);
    else if (PyFloat_Check(other)) b = (nk_f32_t)PyFloat_AsDouble(other);
    else if (PyLong_Check(other)) b = (nk_f32_t)PyLong_AsDouble(other);
    else Py_RETURN_NOTIMPLEMENTED;

    result = a - b;
    NkE2M3ScalarObject *res = PyObject_New(NkE2M3ScalarObject, NkE2M3Scalar_Type);
    if (res == NULL) return NULL;
    nk_f32_to_e2m3_best(&result, &res->value, nk_cap_cpus_k);
    return (PyObject *)res;
}

static PyObject *NkE2M3Scalar_mul(PyObject *self, PyObject *other) {
    nk_f32_t a, b, result;

    if (Py_TYPE(self) == NkE2M3Scalar_Type)
        nk_e2m3_to_f32_best(&((NkE2M3ScalarObject *)self)->value, &a, nk_cap_cpus_k);
    else if (PyFloat_Check(self)) a = (nk_f32_t)PyFloat_AsDouble(self);
    else if (PyLong_Check(self)) a = (nk_f32_t)PyLong_AsDouble(self);
    else Py_RETURN_NOTIMPLEMENTED;

    if (Py_TYPE(other) == NkE2M3Scalar_Type)
        nk_e2m3_to_f32_best(&((NkE2M3ScalarObject *)other)->value, &b, nk_cap_cpus_k);
    else if (PyFloat_Check(other)) b = (nk_f32_t)PyFloat_AsDouble(other);
    else if (PyLong_Check(other)) b = (nk_f32_t)PyLong_AsDouble(other);
    else Py_RETURN_NOTIMPLEMENTED;

    result = a * b;
    NkE2M3ScalarObject *res = PyObject_New(NkE2M3ScalarObject, NkE2M3Scalar_Type);
    if (res == NULL) return NULL;
    nk_f32_to_e2m3_best(&result, &res->value, nk_cap_cpus_k);
    return (PyObject *)res;
}

static PyObject *NkE2M3Scalar_div(PyObject *self, PyObject *other) {
    nk_f32_t a, b, result;

    if (Py_TYPE(self) == NkE2M3Scalar_Type)
        nk_e2m3_to_f32_best(&((NkE2M3ScalarObject *)self)->value, &a, nk_cap_cpus_k);
    else if (PyFloat_Check(self)) a = (nk_f32_t)PyFloat_AsDouble(self);
    else if (PyLong_Check(self)) a = (nk_f32_t)PyLong_AsDouble(self);
    else Py_RETURN_NOTIMPLEMENTED;

    if (Py_TYPE(other) == NkE2M3Scalar_Type)
        nk_e2m3_to_f32_best(&((NkE2M3ScalarObject *)other)->value, &b, nk_cap_cpus_k);
    else if (PyFloat_Check(other)) b = (nk_f32_t)PyFloat_AsDouble(other);
    else if (PyLong_Check(other)) b = (nk_f32_t)PyLong_AsDouble(other);
    else Py_RETURN_NOTIMPLEMENTED;

    if (b == 0.0f) {
        PyErr_SetString(PyExc_ZeroDivisionError, "e2m3 division by zero");
        return NULL;
    }

    result = a / b;
    NkE2M3ScalarObject *res = PyObject_New(NkE2M3ScalarObject, NkE2M3Scalar_Type);
    if (res == NULL) return NULL;
    nk_f32_to_e2m3_best(&result, &res->value, nk_cap_cpus_k);
    return (PyObject *)res;
}

static PyObject *NkE2M3Scalar_neg(NkE2M3ScalarObject *self) {
    nk_f32_t f32_val;
    nk_e2m3_to_f32_best(&self->value, &f32_val, nk_cap_cpus_k);
    f32_val = -f32_val;

    NkE2M3ScalarObject *res = PyObject_New(NkE2M3ScalarObject, NkE2M3Scalar_Type);
    if (res == NULL) return NULL;
    nk_f32_to_e2m3_best(&f32_val, &res->value, nk_cap_cpus_k);
    return (PyObject *)res;
}

static PyObject *NkE2M3Scalar_pos(NkE2M3ScalarObject *self) {
    Py_INCREF((PyObject *)self);
    return (PyObject *)self;
}

static PyObject *NkE2M3Scalar_abs(NkE2M3ScalarObject *self) {
    nk_f32_t f32_val;
    nk_e2m3_to_f32_best(&self->value, &f32_val, nk_cap_cpus_k);
    if (f32_val < 0) f32_val = -f32_val;

    NkE2M3ScalarObject *res = PyObject_New(NkE2M3ScalarObject, NkE2M3Scalar_Type);
    if (res == NULL) return NULL;
    nk_f32_to_e2m3_best(&f32_val, &res->value, nk_cap_cpus_k);
    return (PyObject *)res;
}

static int NkE2M3Scalar_bool(NkE2M3ScalarObject *self) {
    nk_f32_t f32_val;
    nk_e2m3_to_f32_best(&self->value, &f32_val, nk_cap_cpus_k);
    return f32_val != 0.0f;
}

static char const doc_e2m3[] =                                                             //
    "e2m3(value=0, /)\n--\n\n"                                                             //
    "6-bit E2M3 micro-float scalar, padded to 8-bit storage.\n\n"                          //
    "Layout: sign(1) + exponent(2) + mantissa(3), bias=1.\n\n"                             //
    "Range: ±7.5, no infinities. Only 64 total codes.\n\n"                                 //
    "18 of 64 codes (28.1%) fall in [-1, +1]; poor resolution for normalized vectors.\n\n" //
    "Exact integer dot products, as every value times 16 is an integer.";

PyTypeObject *NkE2M3Scalar_Type;

static PyType_Slot NkE2M3Scalar_slots[] = {
    {Py_tp_new, (void *)NkE2M3Scalar_new},
    {Py_tp_repr, (void *)NkE2M3Scalar_repr},
    {Py_tp_str, (void *)NkE2M3Scalar_string},
    {Py_tp_hash, (void *)NkE2M3Scalar_hash},
    {Py_tp_richcompare, (void *)NkE2M3Scalar_richcompare},
    {Py_nb_add, (void *)NkE2M3Scalar_add},
    {Py_nb_subtract, (void *)NkE2M3Scalar_sub},
    {Py_nb_multiply, (void *)NkE2M3Scalar_mul},
    {Py_nb_true_divide, (void *)NkE2M3Scalar_div},
    {Py_nb_negative, (void *)NkE2M3Scalar_neg},
    {Py_nb_positive, (void *)NkE2M3Scalar_pos},
    {Py_nb_absolute, (void *)NkE2M3Scalar_abs},
    {Py_nb_bool, (void *)NkE2M3Scalar_bool},
    {Py_nb_float, (void *)NkE2M3Scalar_float},
    {Py_nb_int, (void *)NkE2M3Scalar_int},
    {Py_tp_doc, (void *)doc_e2m3},
    {Py_tp_getset, nk_scalar_getset},
    {0, NULL},
};

static PyType_Spec NkE2M3Scalar_spec = {
    .name = "numkong.e2m3",
    .basicsize = sizeof(NkE2M3ScalarObject),
    .flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_IMMUTABLETYPE,
    .slots = NkE2M3Scalar_slots,
};

static PyObject *NkE3M2Scalar_new(PyTypeObject *type, PyObject *args, PyObject *kwds) {
    NkE3M2ScalarObject *self = (NkE3M2ScalarObject *)PyType_GenericAlloc(type, 0);
    if (self == NULL) return NULL;

    double value = 0.0;
    Py_ssize_t nargs = PyTuple_Size(args);
    if (nargs > 1 || (kwds && PyDict_Size(kwds))) {
        Py_DECREF(self);
        PyErr_SetString(PyExc_TypeError, "e3m2() takes at most 1 argument, by position");
        return NULL;
    }
    if (nargs == 1) {
        value = PyFloat_AsDouble(PyTuple_GetItem(args, 0));
        if (value == -1.0 && PyErr_Occurred()) {
            Py_DECREF(self);
            return NULL;
        }
    }

    nk_f32_t f32_val = (nk_f32_t)value;
    nk_f32_to_e3m2_best(&f32_val, &self->value, nk_cap_cpus_k);
    return (PyObject *)self;
}

static PyObject *NkE3M2Scalar_repr(NkE3M2ScalarObject *self) {
    nk_f32_t f32_val;
    nk_e3m2_to_f32_best(&self->value, &f32_val, nk_cap_cpus_k);
    char buf[64];
    snprintf(buf, sizeof(buf), "e3m2(%.6g)", (double)f32_val);
    return PyUnicode_FromString(buf);
}

static PyObject *NkE3M2Scalar_string(NkE3M2ScalarObject *self) {
    nk_f32_t f32_val;
    nk_e3m2_to_f32_best(&self->value, &f32_val, nk_cap_cpus_k);
    char buf[32];
    snprintf(buf, sizeof(buf), "%.6g", (double)f32_val);
    return PyUnicode_FromString(buf);
}

static PyObject *NkE3M2Scalar_float(NkE3M2ScalarObject *self) {
    nk_f32_t f32_val;
    nk_e3m2_to_f32_best(&self->value, &f32_val, nk_cap_cpus_k);
    return PyFloat_FromDouble((double)f32_val);
}

static PyObject *NkE3M2Scalar_int(NkE3M2ScalarObject *self) {
    nk_f32_t f32_val;
    nk_e3m2_to_f32_best(&self->value, &f32_val, nk_cap_cpus_k);
    return PyLong_FromDouble((double)f32_val);
}

static Py_hash_t NkE3M2Scalar_hash(NkE3M2ScalarObject *self) {
    nk_f32_t f32_val;
    nk_e3m2_to_f32_best(&self->value, &f32_val, nk_cap_cpus_k);
    return hash_double((double)f32_val);
}

static PyObject *NkE3M2Scalar_richcompare(PyObject *self, PyObject *other, int op) {
    if (Py_TYPE(self) == NkE3M2Scalar_Type && Py_TYPE(other) == NkE3M2Scalar_Type)
        return richcompare_from_int(nk_e3m2_order_best(((NkE3M2ScalarObject *)self)->value,
                                                       ((NkE3M2ScalarObject *)other)->value, nk_cap_cpus_k),
                                    op);

    nk_fui64_t a_fui64, b_fui64;
    nk_f32_t temporary_f32;

    if (Py_TYPE(self) == NkE3M2Scalar_Type)
        nk_e3m2_to_f32_best(&((NkE3M2ScalarObject *)self)->value, &temporary_f32, nk_cap_cpus_k),
            a_fui64.f = temporary_f32;
    else if (PyFloat_Check(self)) a_fui64.f = PyFloat_AsDouble(self);
    else if (PyLong_Check(self)) a_fui64.f = PyLong_AsDouble(self);
    else Py_RETURN_NOTIMPLEMENTED;

    if (Py_TYPE(other) == NkE3M2Scalar_Type)
        nk_e3m2_to_f32_best(&((NkE3M2ScalarObject *)other)->value, &temporary_f32, nk_cap_cpus_k),
            b_fui64.f = temporary_f32;
    else if (PyFloat_Check(other)) b_fui64.f = PyFloat_AsDouble(other);
    else if (PyLong_Check(other)) b_fui64.f = PyLong_AsDouble(other);
    else Py_RETURN_NOTIMPLEMENTED;

    return richcompare_from_int((a_fui64.f > b_fui64.f) - (a_fui64.f < b_fui64.f), op);
}

static PyObject *NkE3M2Scalar_add(PyObject *self, PyObject *other) {
    nk_f32_t a, b, result;

    if (Py_TYPE(self) == NkE3M2Scalar_Type)
        nk_e3m2_to_f32_best(&((NkE3M2ScalarObject *)self)->value, &a, nk_cap_cpus_k);
    else if (PyFloat_Check(self)) a = (nk_f32_t)PyFloat_AsDouble(self);
    else if (PyLong_Check(self)) a = (nk_f32_t)PyLong_AsDouble(self);
    else Py_RETURN_NOTIMPLEMENTED;

    if (Py_TYPE(other) == NkE3M2Scalar_Type)
        nk_e3m2_to_f32_best(&((NkE3M2ScalarObject *)other)->value, &b, nk_cap_cpus_k);
    else if (PyFloat_Check(other)) b = (nk_f32_t)PyFloat_AsDouble(other);
    else if (PyLong_Check(other)) b = (nk_f32_t)PyLong_AsDouble(other);
    else Py_RETURN_NOTIMPLEMENTED;

    result = a + b;
    NkE3M2ScalarObject *res = PyObject_New(NkE3M2ScalarObject, NkE3M2Scalar_Type);
    if (res == NULL) return NULL;
    nk_f32_to_e3m2_best(&result, &res->value, nk_cap_cpus_k);
    return (PyObject *)res;
}

static PyObject *NkE3M2Scalar_sub(PyObject *self, PyObject *other) {
    nk_f32_t a, b, result;

    if (Py_TYPE(self) == NkE3M2Scalar_Type)
        nk_e3m2_to_f32_best(&((NkE3M2ScalarObject *)self)->value, &a, nk_cap_cpus_k);
    else if (PyFloat_Check(self)) a = (nk_f32_t)PyFloat_AsDouble(self);
    else if (PyLong_Check(self)) a = (nk_f32_t)PyLong_AsDouble(self);
    else Py_RETURN_NOTIMPLEMENTED;

    if (Py_TYPE(other) == NkE3M2Scalar_Type)
        nk_e3m2_to_f32_best(&((NkE3M2ScalarObject *)other)->value, &b, nk_cap_cpus_k);
    else if (PyFloat_Check(other)) b = (nk_f32_t)PyFloat_AsDouble(other);
    else if (PyLong_Check(other)) b = (nk_f32_t)PyLong_AsDouble(other);
    else Py_RETURN_NOTIMPLEMENTED;

    result = a - b;
    NkE3M2ScalarObject *res = PyObject_New(NkE3M2ScalarObject, NkE3M2Scalar_Type);
    if (res == NULL) return NULL;
    nk_f32_to_e3m2_best(&result, &res->value, nk_cap_cpus_k);
    return (PyObject *)res;
}

static PyObject *NkE3M2Scalar_mul(PyObject *self, PyObject *other) {
    nk_f32_t a, b, result;

    if (Py_TYPE(self) == NkE3M2Scalar_Type)
        nk_e3m2_to_f32_best(&((NkE3M2ScalarObject *)self)->value, &a, nk_cap_cpus_k);
    else if (PyFloat_Check(self)) a = (nk_f32_t)PyFloat_AsDouble(self);
    else if (PyLong_Check(self)) a = (nk_f32_t)PyLong_AsDouble(self);
    else Py_RETURN_NOTIMPLEMENTED;

    if (Py_TYPE(other) == NkE3M2Scalar_Type)
        nk_e3m2_to_f32_best(&((NkE3M2ScalarObject *)other)->value, &b, nk_cap_cpus_k);
    else if (PyFloat_Check(other)) b = (nk_f32_t)PyFloat_AsDouble(other);
    else if (PyLong_Check(other)) b = (nk_f32_t)PyLong_AsDouble(other);
    else Py_RETURN_NOTIMPLEMENTED;

    result = a * b;
    NkE3M2ScalarObject *res = PyObject_New(NkE3M2ScalarObject, NkE3M2Scalar_Type);
    if (res == NULL) return NULL;
    nk_f32_to_e3m2_best(&result, &res->value, nk_cap_cpus_k);
    return (PyObject *)res;
}

static PyObject *NkE3M2Scalar_div(PyObject *self, PyObject *other) {
    nk_f32_t a, b, result;

    if (Py_TYPE(self) == NkE3M2Scalar_Type)
        nk_e3m2_to_f32_best(&((NkE3M2ScalarObject *)self)->value, &a, nk_cap_cpus_k);
    else if (PyFloat_Check(self)) a = (nk_f32_t)PyFloat_AsDouble(self);
    else if (PyLong_Check(self)) a = (nk_f32_t)PyLong_AsDouble(self);
    else Py_RETURN_NOTIMPLEMENTED;

    if (Py_TYPE(other) == NkE3M2Scalar_Type)
        nk_e3m2_to_f32_best(&((NkE3M2ScalarObject *)other)->value, &b, nk_cap_cpus_k);
    else if (PyFloat_Check(other)) b = (nk_f32_t)PyFloat_AsDouble(other);
    else if (PyLong_Check(other)) b = (nk_f32_t)PyLong_AsDouble(other);
    else Py_RETURN_NOTIMPLEMENTED;

    if (b == 0.0f) {
        PyErr_SetString(PyExc_ZeroDivisionError, "e3m2 division by zero");
        return NULL;
    }

    result = a / b;
    NkE3M2ScalarObject *res = PyObject_New(NkE3M2ScalarObject, NkE3M2Scalar_Type);
    if (res == NULL) return NULL;
    nk_f32_to_e3m2_best(&result, &res->value, nk_cap_cpus_k);
    return (PyObject *)res;
}

static PyObject *NkE3M2Scalar_neg(NkE3M2ScalarObject *self) {
    nk_f32_t f32_val;
    nk_e3m2_to_f32_best(&self->value, &f32_val, nk_cap_cpus_k);
    f32_val = -f32_val;

    NkE3M2ScalarObject *res = PyObject_New(NkE3M2ScalarObject, NkE3M2Scalar_Type);
    if (res == NULL) return NULL;
    nk_f32_to_e3m2_best(&f32_val, &res->value, nk_cap_cpus_k);
    return (PyObject *)res;
}

static PyObject *NkE3M2Scalar_pos(NkE3M2ScalarObject *self) {
    Py_INCREF((PyObject *)self);
    return (PyObject *)self;
}

static PyObject *NkE3M2Scalar_abs(NkE3M2ScalarObject *self) {
    nk_f32_t f32_val;
    nk_e3m2_to_f32_best(&self->value, &f32_val, nk_cap_cpus_k);
    if (f32_val < 0) f32_val = -f32_val;

    NkE3M2ScalarObject *res = PyObject_New(NkE3M2ScalarObject, NkE3M2Scalar_Type);
    if (res == NULL) return NULL;
    nk_f32_to_e3m2_best(&f32_val, &res->value, nk_cap_cpus_k);
    return (PyObject *)res;
}

static int NkE3M2Scalar_bool(NkE3M2ScalarObject *self) {
    nk_f32_t f32_val;
    nk_e3m2_to_f32_best(&self->value, &f32_val, nk_cap_cpus_k);
    return f32_val != 0.0f;
}

static char const doc_e3m2[] =                                    //
    "e3m2(value=0, /)\n--\n\n"                                    //
    "6-bit E3M2 micro-float scalar, padded to 8-bit storage.\n\n" //
    "Layout: sign(1) + exponent(3) + mantissa(2), bias=3.\n\n"    //
    "Range: ±28, no infinities or NaNs. Only 64 total codes.\n\n" //
    "26 of 64 codes (40.6%) fall in [-1, +1].\n\n"                //
    "Exact integer dot products, as every value times 16 is an integer.";

PyTypeObject *NkE3M2Scalar_Type;

static PyType_Slot NkE3M2Scalar_slots[] = {
    {Py_tp_new, (void *)NkE3M2Scalar_new},
    {Py_tp_repr, (void *)NkE3M2Scalar_repr},
    {Py_tp_str, (void *)NkE3M2Scalar_string},
    {Py_tp_hash, (void *)NkE3M2Scalar_hash},
    {Py_tp_richcompare, (void *)NkE3M2Scalar_richcompare},
    {Py_nb_add, (void *)NkE3M2Scalar_add},
    {Py_nb_subtract, (void *)NkE3M2Scalar_sub},
    {Py_nb_multiply, (void *)NkE3M2Scalar_mul},
    {Py_nb_true_divide, (void *)NkE3M2Scalar_div},
    {Py_nb_negative, (void *)NkE3M2Scalar_neg},
    {Py_nb_positive, (void *)NkE3M2Scalar_pos},
    {Py_nb_absolute, (void *)NkE3M2Scalar_abs},
    {Py_nb_bool, (void *)NkE3M2Scalar_bool},
    {Py_nb_float, (void *)NkE3M2Scalar_float},
    {Py_nb_int, (void *)NkE3M2Scalar_int},
    {Py_tp_doc, (void *)doc_e3m2},
    {Py_tp_getset, nk_scalar_getset},
    {0, NULL},
};

static PyType_Spec NkE3M2Scalar_spec = {
    .name = "numkong.e3m2",
    .basicsize = sizeof(NkE3M2ScalarObject),
    .flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_IMMUTABLETYPE,
    .slots = NkE3M2Scalar_slots,
};

int nk_register_scalar_types(PyObject *module) {
    struct {
        PyTypeObject **type;
        PyType_Spec *spec;
        char const *name;
    } scalar_types[] = {
        {&NkBF16Scalar_Type, &NkBF16Scalar_spec, "bf16"}, {&NkF16Scalar_Type, &NkF16Scalar_spec, "f16"},
        {&NkE4M3Scalar_Type, &NkE4M3Scalar_spec, "e4m3"}, {&NkE5M2Scalar_Type, &NkE5M2Scalar_spec, "e5m2"},
        {&NkE2M3Scalar_Type, &NkE2M3Scalar_spec, "e2m3"}, {&NkE3M2Scalar_Type, &NkE3M2Scalar_spec, "e3m2"},
    };
    PyObject *meta = PyType_FromSpecWithBases(&nk_scalar_meta_spec, (PyObject *)&PyType_Type);
    if (!meta) return -1;
    for (size_t i = 0; i < sizeof(scalar_types) / sizeof(scalar_types[0]); i++) {
        PyTypeObject *type = (PyTypeObject *)PyType_FromMetaclass((PyTypeObject *)meta, module, scalar_types[i].spec,
                                                                  NULL);
        if (!type) {
            Py_DECREF(meta);
            return -1;
        }
        *scalar_types[i].type = type;
        Py_INCREF((PyObject *)type);
        if (PyModule_AddObject(module, scalar_types[i].name, (PyObject *)type) < 0) {
            Py_DECREF(type);
            Py_DECREF(meta);
            return -1;
        }
    }
    Py_DECREF(meta); // Each type holds its metaclass
    return 0;
}
