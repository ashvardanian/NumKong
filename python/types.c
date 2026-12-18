/**
 *  @file python/types.c
 *  @author Ash Vardanian
 *  @date December 30, 2025
 *  @brief Scalar types for NumKong low-precision types.
 *
 *  Pure Python C API implementation of bfloat16, float8_e4m3, and float8_e5m2. These work without
 *  NumPy, as standalone Python objects. All arithmetic is performed through float32 using the
 *  conversion functions from numkong/types.h.
 *
 *  @code{.py}
 *  nk.bfloat16(3.14)                    # create a bfloat16 scalar
 *  float(nk.bfloat16(3.14))             # convert back to a Python float
 *  nk.bfloat16(1.0) + nk.bfloat16(2.0)  # arithmetic
 *  @endcode
 */

#define PY_SSIZE_T_CLEAN
#include <Python.h> // `PyObject`

#include <stdio.h> // `snprintf`

#include <structmember.h> // `PyMemberDef`

#include "types.h"         // `NkBFloat16ScalarObject`
#include "numpy_interop.h" // `nk_scalar_dtype`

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

static PyObject *NkBFloat16Scalar_new(PyTypeObject *type, PyObject *args, PyObject *kwds) {
    NkBFloat16ScalarObject *self = (NkBFloat16ScalarObject *)PyType_GenericAlloc(type, 0);
    if (self == NULL) return NULL;

    double value = 0.0;
    Py_ssize_t nargs = PyTuple_Size(args);
    if (nargs > 1) {
        Py_DECREF(self);
        PyErr_SetString(PyExc_TypeError, "bfloat16() takes at most 1 argument");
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

static PyObject *NkBFloat16Scalar_repr(NkBFloat16ScalarObject *self) {
    nk_f32_t f32_val;
    nk_bf16_to_f32_best(&self->value, &f32_val, nk_cap_cpus_k);
    char buf[64];
    snprintf(buf, sizeof(buf), "bfloat16(%.6g)", (double)f32_val);
    return PyUnicode_FromString(buf);
}

static PyObject *NkBFloat16Scalar_str(NkBFloat16ScalarObject *self) {
    nk_f32_t f32_val;
    nk_bf16_to_f32_best(&self->value, &f32_val, nk_cap_cpus_k);
    char buf[32];
    snprintf(buf, sizeof(buf), "%.6g", (double)f32_val);
    return PyUnicode_FromString(buf);
}

static PyObject *NkBFloat16Scalar_float(NkBFloat16ScalarObject *self) {
    nk_f32_t f32_val;
    nk_bf16_to_f32_best(&self->value, &f32_val, nk_cap_cpus_k);
    return PyFloat_FromDouble((double)f32_val);
}

static PyObject *NkBFloat16Scalar_int(NkBFloat16ScalarObject *self) {
    nk_f32_t f32_val;
    nk_bf16_to_f32_best(&self->value, &f32_val, nk_cap_cpus_k);
    return PyLong_FromDouble((double)f32_val);
}

static Py_hash_t NkBFloat16Scalar_hash(NkBFloat16ScalarObject *self) {
    nk_f32_t f32_val;
    nk_bf16_to_f32_best(&self->value, &f32_val, nk_cap_cpus_k);
    return hash_double((double)f32_val);
}

static PyObject *NkBFloat16Scalar_richcompare(PyObject *self, PyObject *other, int op) {
    if (Py_TYPE(self) == NkBFloat16Scalar_Type && Py_TYPE(other) == NkBFloat16Scalar_Type)
        return richcompare_from_int(nk_bf16_order_best(((NkBFloat16ScalarObject *)self)->value,
                                                       ((NkBFloat16ScalarObject *)other)->value, nk_cap_cpus_k),
                                    op);

    nk_fui64_t a_fui64, b_fui64;
    nk_f32_t temporary_f32;

    if (Py_TYPE(self) == NkBFloat16Scalar_Type)
        nk_bf16_to_f32_best(&((NkBFloat16ScalarObject *)self)->value, &temporary_f32, nk_cap_cpus_k),
            a_fui64.f = temporary_f32;
    else if (PyFloat_Check(self)) a_fui64.f = PyFloat_AsDouble(self);
    else if (PyLong_Check(self)) a_fui64.f = PyLong_AsDouble(self);
    else Py_RETURN_NOTIMPLEMENTED;

    if (Py_TYPE(other) == NkBFloat16Scalar_Type)
        nk_bf16_to_f32_best(&((NkBFloat16ScalarObject *)other)->value, &temporary_f32, nk_cap_cpus_k),
            b_fui64.f = temporary_f32;
    else if (PyFloat_Check(other)) b_fui64.f = PyFloat_AsDouble(other);
    else if (PyLong_Check(other)) b_fui64.f = PyLong_AsDouble(other);
    else Py_RETURN_NOTIMPLEMENTED;

    return richcompare_from_int((a_fui64.f > b_fui64.f) - (a_fui64.f < b_fui64.f), op);
}

static PyObject *NkBFloat16Scalar_add(PyObject *self, PyObject *other) {
    nk_f32_t a, b, result;

    if (Py_TYPE(self) == NkBFloat16Scalar_Type)
        nk_bf16_to_f32_best(&((NkBFloat16ScalarObject *)self)->value, &a, nk_cap_cpus_k);
    else if (PyFloat_Check(self)) a = (nk_f32_t)PyFloat_AsDouble(self);
    else if (PyLong_Check(self)) a = (nk_f32_t)PyLong_AsDouble(self);
    else Py_RETURN_NOTIMPLEMENTED;

    if (Py_TYPE(other) == NkBFloat16Scalar_Type)
        nk_bf16_to_f32_best(&((NkBFloat16ScalarObject *)other)->value, &b, nk_cap_cpus_k);
    else if (PyFloat_Check(other)) b = (nk_f32_t)PyFloat_AsDouble(other);
    else if (PyLong_Check(other)) b = (nk_f32_t)PyLong_AsDouble(other);
    else Py_RETURN_NOTIMPLEMENTED;

    result = a + b;
    NkBFloat16ScalarObject *res = PyObject_New(NkBFloat16ScalarObject, NkBFloat16Scalar_Type);
    if (res == NULL) return NULL;
    nk_f32_to_bf16_best(&result, &res->value, nk_cap_cpus_k);
    return (PyObject *)res;
}

static PyObject *NkBFloat16Scalar_sub(PyObject *self, PyObject *other) {
    nk_f32_t a, b, result;

    if (Py_TYPE(self) == NkBFloat16Scalar_Type)
        nk_bf16_to_f32_best(&((NkBFloat16ScalarObject *)self)->value, &a, nk_cap_cpus_k);
    else if (PyFloat_Check(self)) a = (nk_f32_t)PyFloat_AsDouble(self);
    else if (PyLong_Check(self)) a = (nk_f32_t)PyLong_AsDouble(self);
    else Py_RETURN_NOTIMPLEMENTED;

    if (Py_TYPE(other) == NkBFloat16Scalar_Type)
        nk_bf16_to_f32_best(&((NkBFloat16ScalarObject *)other)->value, &b, nk_cap_cpus_k);
    else if (PyFloat_Check(other)) b = (nk_f32_t)PyFloat_AsDouble(other);
    else if (PyLong_Check(other)) b = (nk_f32_t)PyLong_AsDouble(other);
    else Py_RETURN_NOTIMPLEMENTED;

    result = a - b;
    NkBFloat16ScalarObject *res = PyObject_New(NkBFloat16ScalarObject, NkBFloat16Scalar_Type);
    if (res == NULL) return NULL;
    nk_f32_to_bf16_best(&result, &res->value, nk_cap_cpus_k);
    return (PyObject *)res;
}

static PyObject *NkBFloat16Scalar_mul(PyObject *self, PyObject *other) {
    nk_f32_t a, b, result;

    if (Py_TYPE(self) == NkBFloat16Scalar_Type)
        nk_bf16_to_f32_best(&((NkBFloat16ScalarObject *)self)->value, &a, nk_cap_cpus_k);
    else if (PyFloat_Check(self)) a = (nk_f32_t)PyFloat_AsDouble(self);
    else if (PyLong_Check(self)) a = (nk_f32_t)PyLong_AsDouble(self);
    else Py_RETURN_NOTIMPLEMENTED;

    if (Py_TYPE(other) == NkBFloat16Scalar_Type)
        nk_bf16_to_f32_best(&((NkBFloat16ScalarObject *)other)->value, &b, nk_cap_cpus_k);
    else if (PyFloat_Check(other)) b = (nk_f32_t)PyFloat_AsDouble(other);
    else if (PyLong_Check(other)) b = (nk_f32_t)PyLong_AsDouble(other);
    else Py_RETURN_NOTIMPLEMENTED;

    result = a * b;
    NkBFloat16ScalarObject *res = PyObject_New(NkBFloat16ScalarObject, NkBFloat16Scalar_Type);
    if (res == NULL) return NULL;
    nk_f32_to_bf16_best(&result, &res->value, nk_cap_cpus_k);
    return (PyObject *)res;
}

static PyObject *NkBFloat16Scalar_div(PyObject *self, PyObject *other) {
    nk_f32_t a, b, result;

    if (Py_TYPE(self) == NkBFloat16Scalar_Type)
        nk_bf16_to_f32_best(&((NkBFloat16ScalarObject *)self)->value, &a, nk_cap_cpus_k);
    else if (PyFloat_Check(self)) a = (nk_f32_t)PyFloat_AsDouble(self);
    else if (PyLong_Check(self)) a = (nk_f32_t)PyLong_AsDouble(self);
    else Py_RETURN_NOTIMPLEMENTED;

    if (Py_TYPE(other) == NkBFloat16Scalar_Type)
        nk_bf16_to_f32_best(&((NkBFloat16ScalarObject *)other)->value, &b, nk_cap_cpus_k);
    else if (PyFloat_Check(other)) b = (nk_f32_t)PyFloat_AsDouble(other);
    else if (PyLong_Check(other)) b = (nk_f32_t)PyLong_AsDouble(other);
    else Py_RETURN_NOTIMPLEMENTED;

    if (b == 0.0f) {
        PyErr_SetString(PyExc_ZeroDivisionError, "bfloat16 division by zero");
        return NULL;
    }

    result = a / b;
    NkBFloat16ScalarObject *res = PyObject_New(NkBFloat16ScalarObject, NkBFloat16Scalar_Type);
    if (res == NULL) return NULL;
    nk_f32_to_bf16_best(&result, &res->value, nk_cap_cpus_k);
    return (PyObject *)res;
}

static PyObject *NkBFloat16Scalar_neg(NkBFloat16ScalarObject *self) {
    nk_f32_t f32_val;
    nk_bf16_to_f32_best(&self->value, &f32_val, nk_cap_cpus_k);
    f32_val = -f32_val;

    NkBFloat16ScalarObject *res = PyObject_New(NkBFloat16ScalarObject, NkBFloat16Scalar_Type);
    if (res == NULL) return NULL;
    nk_f32_to_bf16_best(&f32_val, &res->value, nk_cap_cpus_k);
    return (PyObject *)res;
}

static PyObject *NkBFloat16Scalar_pos(NkBFloat16ScalarObject *self) {
    Py_INCREF((PyObject *)self);
    return (PyObject *)self;
}

static PyObject *NkBFloat16Scalar_abs(NkBFloat16ScalarObject *self) {
    nk_f32_t f32_val;
    nk_bf16_to_f32_best(&self->value, &f32_val, nk_cap_cpus_k);
    if (f32_val < 0) f32_val = -f32_val;

    NkBFloat16ScalarObject *res = PyObject_New(NkBFloat16ScalarObject, NkBFloat16Scalar_Type);
    if (res == NULL) return NULL;
    nk_f32_to_bf16_best(&f32_val, &res->value, nk_cap_cpus_k);
    return (PyObject *)res;
}

static int NkBFloat16Scalar_bool(NkBFloat16ScalarObject *self) {
    nk_f32_t f32_val;
    nk_bf16_to_f32_best(&self->value, &f32_val, nk_cap_cpus_k);
    return f32_val != 0.0f;
}

static char const doc_bfloat16[] =                                                  //
    "BFloat16 (16-bit) floating-point scalar.\n"                                    //
    "\n"                                                                            //
    "Layout: sign(1) + exponent(8) + mantissa(7), bias=127.\n\n"                    //
    "Range: ±3.39e38, the same dynamic range as f32, epsilon at 1.0: ~7.81e-3.\n\n" //
    "32,514 of 65,280 finite values (49.8%%) fall in [-1, +1].\n\n"                 //
    "Wider dynamic range than float16 but lower precision (7 vs 10 mantissa bits).";

PyTypeObject *NkBFloat16Scalar_Type;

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

static PyType_Slot NkBFloat16Scalar_slots[] = {
    {Py_tp_new, (void *)NkBFloat16Scalar_new},
    {Py_tp_repr, (void *)NkBFloat16Scalar_repr},
    {Py_tp_str, (void *)NkBFloat16Scalar_str},
    {Py_tp_hash, (void *)NkBFloat16Scalar_hash},
    {Py_tp_richcompare, (void *)NkBFloat16Scalar_richcompare},
    {Py_nb_add, (void *)NkBFloat16Scalar_add},
    {Py_nb_subtract, (void *)NkBFloat16Scalar_sub},
    {Py_nb_multiply, (void *)NkBFloat16Scalar_mul},
    {Py_nb_true_divide, (void *)NkBFloat16Scalar_div},
    {Py_nb_negative, (void *)NkBFloat16Scalar_neg},
    {Py_nb_positive, (void *)NkBFloat16Scalar_pos},
    {Py_nb_absolute, (void *)NkBFloat16Scalar_abs},
    {Py_nb_bool, (void *)NkBFloat16Scalar_bool},
    {Py_nb_float, (void *)NkBFloat16Scalar_float},
    {Py_nb_int, (void *)NkBFloat16Scalar_int},
    {Py_tp_doc, (void *)doc_bfloat16},
    {Py_tp_getset, nk_scalar_getset},
    {0, NULL},
};

static PyType_Spec NkBFloat16Scalar_spec = {
    .name = "numkong.bfloat16",
    .basicsize = sizeof(NkBFloat16ScalarObject),
    .flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_IMMUTABLETYPE,
    .slots = NkBFloat16Scalar_slots,
};

static PyObject *NkFloat8E4M3Scalar_new(PyTypeObject *type, PyObject *args, PyObject *kwds) {
    NkFloat8E4M3ScalarObject *self = (NkFloat8E4M3ScalarObject *)PyType_GenericAlloc(type, 0);
    if (self == NULL) return NULL;

    double value = 0.0;
    Py_ssize_t nargs = PyTuple_Size(args);
    if (nargs > 1) {
        Py_DECREF(self);
        PyErr_SetString(PyExc_TypeError, "float8_e4m3() takes at most 1 argument");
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

static PyObject *NkFloat8E4M3Scalar_repr(NkFloat8E4M3ScalarObject *self) {
    nk_f32_t f32_val;
    nk_e4m3_to_f32_best(&self->value, &f32_val, nk_cap_cpus_k);
    char buf[64];
    snprintf(buf, sizeof(buf), "float8_e4m3(%.6g)", (double)f32_val);
    return PyUnicode_FromString(buf);
}

static PyObject *NkFloat8E4M3Scalar_str(NkFloat8E4M3ScalarObject *self) {
    nk_f32_t f32_val;
    nk_e4m3_to_f32_best(&self->value, &f32_val, nk_cap_cpus_k);
    char buf[32];
    snprintf(buf, sizeof(buf), "%.6g", (double)f32_val);
    return PyUnicode_FromString(buf);
}

static PyObject *NkFloat8E4M3Scalar_float(NkFloat8E4M3ScalarObject *self) {
    nk_f32_t f32_val;
    nk_e4m3_to_f32_best(&self->value, &f32_val, nk_cap_cpus_k);
    return PyFloat_FromDouble((double)f32_val);
}

static PyObject *NkFloat8E4M3Scalar_int(NkFloat8E4M3ScalarObject *self) {
    nk_f32_t f32_val;
    nk_e4m3_to_f32_best(&self->value, &f32_val, nk_cap_cpus_k);
    return PyLong_FromDouble((double)f32_val);
}

static Py_hash_t NkFloat8E4M3Scalar_hash(NkFloat8E4M3ScalarObject *self) {
    nk_f32_t f32_val;
    nk_e4m3_to_f32_best(&self->value, &f32_val, nk_cap_cpus_k);
    return hash_double((double)f32_val);
}

static PyObject *NkFloat8E4M3Scalar_richcompare(PyObject *self, PyObject *other, int op) {
    if (Py_TYPE(self) == NkFloat8E4M3Scalar_Type && Py_TYPE(other) == NkFloat8E4M3Scalar_Type)
        return richcompare_from_int(nk_e4m3_order_best(((NkFloat8E4M3ScalarObject *)self)->value,
                                                       ((NkFloat8E4M3ScalarObject *)other)->value, nk_cap_cpus_k),
                                    op);

    nk_fui64_t a_fui64, b_fui64;
    nk_f32_t temporary_f32;

    if (Py_TYPE(self) == NkFloat8E4M3Scalar_Type)
        nk_e4m3_to_f32_best(&((NkFloat8E4M3ScalarObject *)self)->value, &temporary_f32, nk_cap_cpus_k),
            a_fui64.f = temporary_f32;
    else if (PyFloat_Check(self)) a_fui64.f = PyFloat_AsDouble(self);
    else if (PyLong_Check(self)) a_fui64.f = PyLong_AsDouble(self);
    else Py_RETURN_NOTIMPLEMENTED;

    if (Py_TYPE(other) == NkFloat8E4M3Scalar_Type)
        nk_e4m3_to_f32_best(&((NkFloat8E4M3ScalarObject *)other)->value, &temporary_f32, nk_cap_cpus_k),
            b_fui64.f = temporary_f32;
    else if (PyFloat_Check(other)) b_fui64.f = PyFloat_AsDouble(other);
    else if (PyLong_Check(other)) b_fui64.f = PyLong_AsDouble(other);
    else Py_RETURN_NOTIMPLEMENTED;

    return richcompare_from_int((a_fui64.f > b_fui64.f) - (a_fui64.f < b_fui64.f), op);
}

static PyObject *NkFloat8E4M3Scalar_add(PyObject *self, PyObject *other) {
    nk_f32_t a, b, result;

    if (Py_TYPE(self) == NkFloat8E4M3Scalar_Type)
        nk_e4m3_to_f32_best(&((NkFloat8E4M3ScalarObject *)self)->value, &a, nk_cap_cpus_k);
    else if (PyFloat_Check(self)) a = (nk_f32_t)PyFloat_AsDouble(self);
    else if (PyLong_Check(self)) a = (nk_f32_t)PyLong_AsDouble(self);
    else Py_RETURN_NOTIMPLEMENTED;

    if (Py_TYPE(other) == NkFloat8E4M3Scalar_Type)
        nk_e4m3_to_f32_best(&((NkFloat8E4M3ScalarObject *)other)->value, &b, nk_cap_cpus_k);
    else if (PyFloat_Check(other)) b = (nk_f32_t)PyFloat_AsDouble(other);
    else if (PyLong_Check(other)) b = (nk_f32_t)PyLong_AsDouble(other);
    else Py_RETURN_NOTIMPLEMENTED;

    result = a + b;
    NkFloat8E4M3ScalarObject *res = PyObject_New(NkFloat8E4M3ScalarObject, NkFloat8E4M3Scalar_Type);
    if (res == NULL) return NULL;
    nk_f32_to_e4m3_best(&result, &res->value, nk_cap_cpus_k);
    return (PyObject *)res;
}

static PyObject *NkFloat8E4M3Scalar_sub(PyObject *self, PyObject *other) {
    nk_f32_t a, b, result;

    if (Py_TYPE(self) == NkFloat8E4M3Scalar_Type)
        nk_e4m3_to_f32_best(&((NkFloat8E4M3ScalarObject *)self)->value, &a, nk_cap_cpus_k);
    else if (PyFloat_Check(self)) a = (nk_f32_t)PyFloat_AsDouble(self);
    else if (PyLong_Check(self)) a = (nk_f32_t)PyLong_AsDouble(self);
    else Py_RETURN_NOTIMPLEMENTED;

    if (Py_TYPE(other) == NkFloat8E4M3Scalar_Type)
        nk_e4m3_to_f32_best(&((NkFloat8E4M3ScalarObject *)other)->value, &b, nk_cap_cpus_k);
    else if (PyFloat_Check(other)) b = (nk_f32_t)PyFloat_AsDouble(other);
    else if (PyLong_Check(other)) b = (nk_f32_t)PyLong_AsDouble(other);
    else Py_RETURN_NOTIMPLEMENTED;

    result = a - b;
    NkFloat8E4M3ScalarObject *res = PyObject_New(NkFloat8E4M3ScalarObject, NkFloat8E4M3Scalar_Type);
    if (res == NULL) return NULL;
    nk_f32_to_e4m3_best(&result, &res->value, nk_cap_cpus_k);
    return (PyObject *)res;
}

static PyObject *NkFloat8E4M3Scalar_mul(PyObject *self, PyObject *other) {
    nk_f32_t a, b, result;

    if (Py_TYPE(self) == NkFloat8E4M3Scalar_Type)
        nk_e4m3_to_f32_best(&((NkFloat8E4M3ScalarObject *)self)->value, &a, nk_cap_cpus_k);
    else if (PyFloat_Check(self)) a = (nk_f32_t)PyFloat_AsDouble(self);
    else if (PyLong_Check(self)) a = (nk_f32_t)PyLong_AsDouble(self);
    else Py_RETURN_NOTIMPLEMENTED;

    if (Py_TYPE(other) == NkFloat8E4M3Scalar_Type)
        nk_e4m3_to_f32_best(&((NkFloat8E4M3ScalarObject *)other)->value, &b, nk_cap_cpus_k);
    else if (PyFloat_Check(other)) b = (nk_f32_t)PyFloat_AsDouble(other);
    else if (PyLong_Check(other)) b = (nk_f32_t)PyLong_AsDouble(other);
    else Py_RETURN_NOTIMPLEMENTED;

    result = a * b;
    NkFloat8E4M3ScalarObject *res = PyObject_New(NkFloat8E4M3ScalarObject, NkFloat8E4M3Scalar_Type);
    if (res == NULL) return NULL;
    nk_f32_to_e4m3_best(&result, &res->value, nk_cap_cpus_k);
    return (PyObject *)res;
}

static PyObject *NkFloat8E4M3Scalar_div(PyObject *self, PyObject *other) {
    nk_f32_t a, b, result;

    if (Py_TYPE(self) == NkFloat8E4M3Scalar_Type)
        nk_e4m3_to_f32_best(&((NkFloat8E4M3ScalarObject *)self)->value, &a, nk_cap_cpus_k);
    else if (PyFloat_Check(self)) a = (nk_f32_t)PyFloat_AsDouble(self);
    else if (PyLong_Check(self)) a = (nk_f32_t)PyLong_AsDouble(self);
    else Py_RETURN_NOTIMPLEMENTED;

    if (Py_TYPE(other) == NkFloat8E4M3Scalar_Type)
        nk_e4m3_to_f32_best(&((NkFloat8E4M3ScalarObject *)other)->value, &b, nk_cap_cpus_k);
    else if (PyFloat_Check(other)) b = (nk_f32_t)PyFloat_AsDouble(other);
    else if (PyLong_Check(other)) b = (nk_f32_t)PyLong_AsDouble(other);
    else Py_RETURN_NOTIMPLEMENTED;

    if (b == 0.0f) {
        PyErr_SetString(PyExc_ZeroDivisionError, "float8_e4m3 division by zero");
        return NULL;
    }

    result = a / b;
    NkFloat8E4M3ScalarObject *res = PyObject_New(NkFloat8E4M3ScalarObject, NkFloat8E4M3Scalar_Type);
    if (res == NULL) return NULL;
    nk_f32_to_e4m3_best(&result, &res->value, nk_cap_cpus_k);
    return (PyObject *)res;
}

static PyObject *NkFloat8E4M3Scalar_neg(NkFloat8E4M3ScalarObject *self) {
    nk_f32_t f32_val;
    nk_e4m3_to_f32_best(&self->value, &f32_val, nk_cap_cpus_k);
    f32_val = -f32_val;

    NkFloat8E4M3ScalarObject *res = PyObject_New(NkFloat8E4M3ScalarObject, NkFloat8E4M3Scalar_Type);
    if (res == NULL) return NULL;
    nk_f32_to_e4m3_best(&f32_val, &res->value, nk_cap_cpus_k);
    return (PyObject *)res;
}

static PyObject *NkFloat8E4M3Scalar_pos(NkFloat8E4M3ScalarObject *self) {
    Py_INCREF((PyObject *)self);
    return (PyObject *)self;
}

static PyObject *NkFloat8E4M3Scalar_abs(NkFloat8E4M3ScalarObject *self) {
    nk_f32_t f32_val;
    nk_e4m3_to_f32_best(&self->value, &f32_val, nk_cap_cpus_k);
    if (f32_val < 0) f32_val = -f32_val;

    NkFloat8E4M3ScalarObject *res = PyObject_New(NkFloat8E4M3ScalarObject, NkFloat8E4M3Scalar_Type);
    if (res == NULL) return NULL;
    nk_f32_to_e4m3_best(&f32_val, &res->value, nk_cap_cpus_k);
    return (PyObject *)res;
}

static int NkFloat8E4M3Scalar_bool(NkFloat8E4M3ScalarObject *self) {
    nk_f32_t f32_val;
    nk_e4m3_to_f32_best(&self->value, &f32_val, nk_cap_cpus_k);
    return f32_val != 0.0f;
}

static char const doc_float8_e4m3[] =                           //
    "8-bit E4M3, an OCP FP8 format, floating-point scalar.\n"   //
    "\n"                                                        //
    "Layout: sign(1) + exponent(4) + mantissa(3), bias=7.\n\n"  //
    "Range: ±448, no infinities (all-ones exponent = NaN).\n\n" //
    "114 of 254 finite values (44.9%%) fall in [-1, +1].\n\n"   //
    "Exact integer dot products via exponent-sum binning (29 bins).";

PyTypeObject *NkFloat8E4M3Scalar_Type;

static PyType_Slot NkFloat8E4M3Scalar_slots[] = {
    {Py_tp_new, (void *)NkFloat8E4M3Scalar_new},
    {Py_tp_repr, (void *)NkFloat8E4M3Scalar_repr},
    {Py_tp_str, (void *)NkFloat8E4M3Scalar_str},
    {Py_tp_hash, (void *)NkFloat8E4M3Scalar_hash},
    {Py_tp_richcompare, (void *)NkFloat8E4M3Scalar_richcompare},
    {Py_nb_add, (void *)NkFloat8E4M3Scalar_add},
    {Py_nb_subtract, (void *)NkFloat8E4M3Scalar_sub},
    {Py_nb_multiply, (void *)NkFloat8E4M3Scalar_mul},
    {Py_nb_true_divide, (void *)NkFloat8E4M3Scalar_div},
    {Py_nb_negative, (void *)NkFloat8E4M3Scalar_neg},
    {Py_nb_positive, (void *)NkFloat8E4M3Scalar_pos},
    {Py_nb_absolute, (void *)NkFloat8E4M3Scalar_abs},
    {Py_nb_bool, (void *)NkFloat8E4M3Scalar_bool},
    {Py_nb_float, (void *)NkFloat8E4M3Scalar_float},
    {Py_nb_int, (void *)NkFloat8E4M3Scalar_int},
    {Py_tp_doc, (void *)doc_float8_e4m3},
    {Py_tp_getset, nk_scalar_getset},
    {0, NULL},
};

static PyType_Spec NkFloat8E4M3Scalar_spec = {
    .name = "numkong.float8_e4m3",
    .basicsize = sizeof(NkFloat8E4M3ScalarObject),
    .flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_IMMUTABLETYPE,
    .slots = NkFloat8E4M3Scalar_slots,
};

static PyObject *NkFloat8E5M2Scalar_new(PyTypeObject *type, PyObject *args, PyObject *kwds) {
    NkFloat8E5M2ScalarObject *self = (NkFloat8E5M2ScalarObject *)PyType_GenericAlloc(type, 0);
    if (self == NULL) return NULL;

    double value = 0.0;
    Py_ssize_t nargs = PyTuple_Size(args);
    if (nargs > 1) {
        Py_DECREF(self);
        PyErr_SetString(PyExc_TypeError, "float8_e5m2() takes at most 1 argument");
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

static PyObject *NkFloat8E5M2Scalar_repr(NkFloat8E5M2ScalarObject *self) {
    nk_f32_t f32_val;
    nk_e5m2_to_f32_best(&self->value, &f32_val, nk_cap_cpus_k);
    char buf[64];
    snprintf(buf, sizeof(buf), "float8_e5m2(%.6g)", (double)f32_val);
    return PyUnicode_FromString(buf);
}

static PyObject *NkFloat8E5M2Scalar_str(NkFloat8E5M2ScalarObject *self) {
    nk_f32_t f32_val;
    nk_e5m2_to_f32_best(&self->value, &f32_val, nk_cap_cpus_k);
    char buf[32];
    snprintf(buf, sizeof(buf), "%.6g", (double)f32_val);
    return PyUnicode_FromString(buf);
}

static PyObject *NkFloat8E5M2Scalar_float(NkFloat8E5M2ScalarObject *self) {
    nk_f32_t f32_val;
    nk_e5m2_to_f32_best(&self->value, &f32_val, nk_cap_cpus_k);
    return PyFloat_FromDouble((double)f32_val);
}

static PyObject *NkFloat8E5M2Scalar_int(NkFloat8E5M2ScalarObject *self) {
    nk_f32_t f32_val;
    nk_e5m2_to_f32_best(&self->value, &f32_val, nk_cap_cpus_k);
    return PyLong_FromDouble((double)f32_val);
}

static Py_hash_t NkFloat8E5M2Scalar_hash(NkFloat8E5M2ScalarObject *self) {
    nk_f32_t f32_val;
    nk_e5m2_to_f32_best(&self->value, &f32_val, nk_cap_cpus_k);
    return hash_double((double)f32_val);
}

static PyObject *NkFloat8E5M2Scalar_richcompare(PyObject *self, PyObject *other, int op) {
    if (Py_TYPE(self) == NkFloat8E5M2Scalar_Type && Py_TYPE(other) == NkFloat8E5M2Scalar_Type)
        return richcompare_from_int(nk_e5m2_order_best(((NkFloat8E5M2ScalarObject *)self)->value,
                                                       ((NkFloat8E5M2ScalarObject *)other)->value, nk_cap_cpus_k),
                                    op);

    nk_fui64_t a_fui64, b_fui64;
    nk_f32_t temporary_f32;

    if (Py_TYPE(self) == NkFloat8E5M2Scalar_Type)
        nk_e5m2_to_f32_best(&((NkFloat8E5M2ScalarObject *)self)->value, &temporary_f32, nk_cap_cpus_k),
            a_fui64.f = temporary_f32;
    else if (PyFloat_Check(self)) a_fui64.f = PyFloat_AsDouble(self);
    else if (PyLong_Check(self)) a_fui64.f = PyLong_AsDouble(self);
    else Py_RETURN_NOTIMPLEMENTED;

    if (Py_TYPE(other) == NkFloat8E5M2Scalar_Type)
        nk_e5m2_to_f32_best(&((NkFloat8E5M2ScalarObject *)other)->value, &temporary_f32, nk_cap_cpus_k),
            b_fui64.f = temporary_f32;
    else if (PyFloat_Check(other)) b_fui64.f = PyFloat_AsDouble(other);
    else if (PyLong_Check(other)) b_fui64.f = PyLong_AsDouble(other);
    else Py_RETURN_NOTIMPLEMENTED;

    return richcompare_from_int((a_fui64.f > b_fui64.f) - (a_fui64.f < b_fui64.f), op);
}

static PyObject *NkFloat8E5M2Scalar_add(PyObject *self, PyObject *other) {
    nk_f32_t a, b, result;

    if (Py_TYPE(self) == NkFloat8E5M2Scalar_Type)
        nk_e5m2_to_f32_best(&((NkFloat8E5M2ScalarObject *)self)->value, &a, nk_cap_cpus_k);
    else if (PyFloat_Check(self)) a = (nk_f32_t)PyFloat_AsDouble(self);
    else if (PyLong_Check(self)) a = (nk_f32_t)PyLong_AsDouble(self);
    else Py_RETURN_NOTIMPLEMENTED;

    if (Py_TYPE(other) == NkFloat8E5M2Scalar_Type)
        nk_e5m2_to_f32_best(&((NkFloat8E5M2ScalarObject *)other)->value, &b, nk_cap_cpus_k);
    else if (PyFloat_Check(other)) b = (nk_f32_t)PyFloat_AsDouble(other);
    else if (PyLong_Check(other)) b = (nk_f32_t)PyLong_AsDouble(other);
    else Py_RETURN_NOTIMPLEMENTED;

    result = a + b;
    NkFloat8E5M2ScalarObject *res = PyObject_New(NkFloat8E5M2ScalarObject, NkFloat8E5M2Scalar_Type);
    if (res == NULL) return NULL;
    nk_f32_to_e5m2_best(&result, &res->value, nk_cap_cpus_k);
    return (PyObject *)res;
}

static PyObject *NkFloat8E5M2Scalar_sub(PyObject *self, PyObject *other) {
    nk_f32_t a, b, result;

    if (Py_TYPE(self) == NkFloat8E5M2Scalar_Type)
        nk_e5m2_to_f32_best(&((NkFloat8E5M2ScalarObject *)self)->value, &a, nk_cap_cpus_k);
    else if (PyFloat_Check(self)) a = (nk_f32_t)PyFloat_AsDouble(self);
    else if (PyLong_Check(self)) a = (nk_f32_t)PyLong_AsDouble(self);
    else Py_RETURN_NOTIMPLEMENTED;

    if (Py_TYPE(other) == NkFloat8E5M2Scalar_Type)
        nk_e5m2_to_f32_best(&((NkFloat8E5M2ScalarObject *)other)->value, &b, nk_cap_cpus_k);
    else if (PyFloat_Check(other)) b = (nk_f32_t)PyFloat_AsDouble(other);
    else if (PyLong_Check(other)) b = (nk_f32_t)PyLong_AsDouble(other);
    else Py_RETURN_NOTIMPLEMENTED;

    result = a - b;
    NkFloat8E5M2ScalarObject *res = PyObject_New(NkFloat8E5M2ScalarObject, NkFloat8E5M2Scalar_Type);
    if (res == NULL) return NULL;
    nk_f32_to_e5m2_best(&result, &res->value, nk_cap_cpus_k);
    return (PyObject *)res;
}

static PyObject *NkFloat8E5M2Scalar_mul(PyObject *self, PyObject *other) {
    nk_f32_t a, b, result;

    if (Py_TYPE(self) == NkFloat8E5M2Scalar_Type)
        nk_e5m2_to_f32_best(&((NkFloat8E5M2ScalarObject *)self)->value, &a, nk_cap_cpus_k);
    else if (PyFloat_Check(self)) a = (nk_f32_t)PyFloat_AsDouble(self);
    else if (PyLong_Check(self)) a = (nk_f32_t)PyLong_AsDouble(self);
    else Py_RETURN_NOTIMPLEMENTED;

    if (Py_TYPE(other) == NkFloat8E5M2Scalar_Type)
        nk_e5m2_to_f32_best(&((NkFloat8E5M2ScalarObject *)other)->value, &b, nk_cap_cpus_k);
    else if (PyFloat_Check(other)) b = (nk_f32_t)PyFloat_AsDouble(other);
    else if (PyLong_Check(other)) b = (nk_f32_t)PyLong_AsDouble(other);
    else Py_RETURN_NOTIMPLEMENTED;

    result = a * b;
    NkFloat8E5M2ScalarObject *res = PyObject_New(NkFloat8E5M2ScalarObject, NkFloat8E5M2Scalar_Type);
    if (res == NULL) return NULL;
    nk_f32_to_e5m2_best(&result, &res->value, nk_cap_cpus_k);
    return (PyObject *)res;
}

static PyObject *NkFloat8E5M2Scalar_div(PyObject *self, PyObject *other) {
    nk_f32_t a, b, result;

    if (Py_TYPE(self) == NkFloat8E5M2Scalar_Type)
        nk_e5m2_to_f32_best(&((NkFloat8E5M2ScalarObject *)self)->value, &a, nk_cap_cpus_k);
    else if (PyFloat_Check(self)) a = (nk_f32_t)PyFloat_AsDouble(self);
    else if (PyLong_Check(self)) a = (nk_f32_t)PyLong_AsDouble(self);
    else Py_RETURN_NOTIMPLEMENTED;

    if (Py_TYPE(other) == NkFloat8E5M2Scalar_Type)
        nk_e5m2_to_f32_best(&((NkFloat8E5M2ScalarObject *)other)->value, &b, nk_cap_cpus_k);
    else if (PyFloat_Check(other)) b = (nk_f32_t)PyFloat_AsDouble(other);
    else if (PyLong_Check(other)) b = (nk_f32_t)PyLong_AsDouble(other);
    else Py_RETURN_NOTIMPLEMENTED;

    if (b == 0.0f) {
        PyErr_SetString(PyExc_ZeroDivisionError, "float8_e5m2 division by zero");
        return NULL;
    }

    result = a / b;
    NkFloat8E5M2ScalarObject *res = PyObject_New(NkFloat8E5M2ScalarObject, NkFloat8E5M2Scalar_Type);
    if (res == NULL) return NULL;
    nk_f32_to_e5m2_best(&result, &res->value, nk_cap_cpus_k);
    return (PyObject *)res;
}

static PyObject *NkFloat8E5M2Scalar_neg(NkFloat8E5M2ScalarObject *self) {
    nk_f32_t f32_val;
    nk_e5m2_to_f32_best(&self->value, &f32_val, nk_cap_cpus_k);
    f32_val = -f32_val;

    NkFloat8E5M2ScalarObject *res = PyObject_New(NkFloat8E5M2ScalarObject, NkFloat8E5M2Scalar_Type);
    if (res == NULL) return NULL;
    nk_f32_to_e5m2_best(&f32_val, &res->value, nk_cap_cpus_k);
    return (PyObject *)res;
}

static PyObject *NkFloat8E5M2Scalar_pos(NkFloat8E5M2ScalarObject *self) {
    Py_INCREF((PyObject *)self);
    return (PyObject *)self;
}

static PyObject *NkFloat8E5M2Scalar_abs(NkFloat8E5M2ScalarObject *self) {
    nk_f32_t f32_val;
    nk_e5m2_to_f32_best(&self->value, &f32_val, nk_cap_cpus_k);
    if (f32_val < 0) f32_val = -f32_val;

    NkFloat8E5M2ScalarObject *res = PyObject_New(NkFloat8E5M2ScalarObject, NkFloat8E5M2Scalar_Type);
    if (res == NULL) return NULL;
    nk_f32_to_e5m2_best(&f32_val, &res->value, nk_cap_cpus_k);
    return (PyObject *)res;
}

static int NkFloat8E5M2Scalar_bool(NkFloat8E5M2ScalarObject *self) {
    nk_f32_t f32_val;
    nk_e5m2_to_f32_best(&self->value, &f32_val, nk_cap_cpus_k);
    return f32_val != 0.0f;
}

static char const doc_float8_e5m2[] =                                               //
    "8-bit E5M2, an OCP FP8 format, floating-point scalar.\n"                       //
    "\n"                                                                            //
    "Layout: sign(1) + exponent(5) + mantissa(2), bias=15.\n\n"                     //
    "Range: ±57,344, supports infinities. Only 4 mantissa levels per exponent.\n\n" //
    "122 of 248 finite values (49.2%%) fall in [-1, +1].\n\n"                       //
    "High cancellation risk in dot products.";

PyTypeObject *NkFloat8E5M2Scalar_Type;

static PyType_Slot NkFloat8E5M2Scalar_slots[] = {
    {Py_tp_new, (void *)NkFloat8E5M2Scalar_new},
    {Py_tp_repr, (void *)NkFloat8E5M2Scalar_repr},
    {Py_tp_str, (void *)NkFloat8E5M2Scalar_str},
    {Py_tp_hash, (void *)NkFloat8E5M2Scalar_hash},
    {Py_tp_richcompare, (void *)NkFloat8E5M2Scalar_richcompare},
    {Py_nb_add, (void *)NkFloat8E5M2Scalar_add},
    {Py_nb_subtract, (void *)NkFloat8E5M2Scalar_sub},
    {Py_nb_multiply, (void *)NkFloat8E5M2Scalar_mul},
    {Py_nb_true_divide, (void *)NkFloat8E5M2Scalar_div},
    {Py_nb_negative, (void *)NkFloat8E5M2Scalar_neg},
    {Py_nb_positive, (void *)NkFloat8E5M2Scalar_pos},
    {Py_nb_absolute, (void *)NkFloat8E5M2Scalar_abs},
    {Py_nb_bool, (void *)NkFloat8E5M2Scalar_bool},
    {Py_nb_float, (void *)NkFloat8E5M2Scalar_float},
    {Py_nb_int, (void *)NkFloat8E5M2Scalar_int},
    {Py_tp_doc, (void *)doc_float8_e5m2},
    {Py_tp_getset, nk_scalar_getset},
    {0, NULL},
};

static PyType_Spec NkFloat8E5M2Scalar_spec = {
    .name = "numkong.float8_e5m2",
    .basicsize = sizeof(NkFloat8E5M2ScalarObject),
    .flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_IMMUTABLETYPE,
    .slots = NkFloat8E5M2Scalar_slots,
};

static PyObject *NkFloat16Scalar_new(PyTypeObject *type, PyObject *args, PyObject *kwds) {
    NkFloat16ScalarObject *self = (NkFloat16ScalarObject *)PyType_GenericAlloc(type, 0);
    if (self == NULL) return NULL;

    double value = 0.0;
    Py_ssize_t nargs = PyTuple_Size(args);
    if (nargs > 1) {
        Py_DECREF(self);
        PyErr_SetString(PyExc_TypeError, "float16() takes at most 1 argument");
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

static PyObject *NkFloat16Scalar_repr(NkFloat16ScalarObject *self) {
    nk_f32_t f32_val;
    nk_f16_to_f32_best(&self->value, &f32_val, nk_cap_cpus_k);
    char buf[64];
    snprintf(buf, sizeof(buf), "float16(%.6g)", (double)f32_val);
    return PyUnicode_FromString(buf);
}

static PyObject *NkFloat16Scalar_str(NkFloat16ScalarObject *self) {
    nk_f32_t f32_val;
    nk_f16_to_f32_best(&self->value, &f32_val, nk_cap_cpus_k);
    char buf[32];
    snprintf(buf, sizeof(buf), "%.6g", (double)f32_val);
    return PyUnicode_FromString(buf);
}

static PyObject *NkFloat16Scalar_float(NkFloat16ScalarObject *self) {
    nk_f32_t f32_val;
    nk_f16_to_f32_best(&self->value, &f32_val, nk_cap_cpus_k);
    return PyFloat_FromDouble((double)f32_val);
}

static PyObject *NkFloat16Scalar_int(NkFloat16ScalarObject *self) {
    nk_f32_t f32_val;
    nk_f16_to_f32_best(&self->value, &f32_val, nk_cap_cpus_k);
    return PyLong_FromDouble((double)f32_val);
}

static Py_hash_t NkFloat16Scalar_hash(NkFloat16ScalarObject *self) {
    nk_f32_t f32_val;
    nk_f16_to_f32_best(&self->value, &f32_val, nk_cap_cpus_k);
    return hash_double((double)f32_val);
}

static PyObject *NkFloat16Scalar_richcompare(PyObject *self, PyObject *other, int op) {
    if (Py_TYPE(self) == NkFloat16Scalar_Type && Py_TYPE(other) == NkFloat16Scalar_Type)
        return richcompare_from_int(nk_f16_order_best(((NkFloat16ScalarObject *)self)->value,
                                                      ((NkFloat16ScalarObject *)other)->value, nk_cap_cpus_k),
                                    op);

    nk_fui64_t a_fui64, b_fui64;
    nk_f32_t temporary_f32;

    if (Py_TYPE(self) == NkFloat16Scalar_Type)
        nk_f16_to_f32_best(&((NkFloat16ScalarObject *)self)->value, &temporary_f32, nk_cap_cpus_k),
            a_fui64.f = temporary_f32;
    else if (PyFloat_Check(self)) a_fui64.f = PyFloat_AsDouble(self);
    else if (PyLong_Check(self)) a_fui64.f = PyLong_AsDouble(self);
    else Py_RETURN_NOTIMPLEMENTED;

    if (Py_TYPE(other) == NkFloat16Scalar_Type)
        nk_f16_to_f32_best(&((NkFloat16ScalarObject *)other)->value, &temporary_f32, nk_cap_cpus_k),
            b_fui64.f = temporary_f32;
    else if (PyFloat_Check(other)) b_fui64.f = PyFloat_AsDouble(other);
    else if (PyLong_Check(other)) b_fui64.f = PyLong_AsDouble(other);
    else Py_RETURN_NOTIMPLEMENTED;

    return richcompare_from_int((a_fui64.f > b_fui64.f) - (a_fui64.f < b_fui64.f), op);
}

static PyObject *NkFloat16Scalar_add(PyObject *self, PyObject *other) {
    nk_f32_t a, b, result;

    if (Py_TYPE(self) == NkFloat16Scalar_Type)
        nk_f16_to_f32_best(&((NkFloat16ScalarObject *)self)->value, &a, nk_cap_cpus_k);
    else if (PyFloat_Check(self)) a = (nk_f32_t)PyFloat_AsDouble(self);
    else if (PyLong_Check(self)) a = (nk_f32_t)PyLong_AsDouble(self);
    else Py_RETURN_NOTIMPLEMENTED;

    if (Py_TYPE(other) == NkFloat16Scalar_Type)
        nk_f16_to_f32_best(&((NkFloat16ScalarObject *)other)->value, &b, nk_cap_cpus_k);
    else if (PyFloat_Check(other)) b = (nk_f32_t)PyFloat_AsDouble(other);
    else if (PyLong_Check(other)) b = (nk_f32_t)PyLong_AsDouble(other);
    else Py_RETURN_NOTIMPLEMENTED;

    result = a + b;
    NkFloat16ScalarObject *res = PyObject_New(NkFloat16ScalarObject, NkFloat16Scalar_Type);
    if (res == NULL) return NULL;
    nk_f32_to_f16_best(&result, &res->value, nk_cap_cpus_k);
    return (PyObject *)res;
}

static PyObject *NkFloat16Scalar_sub(PyObject *self, PyObject *other) {
    nk_f32_t a, b, result;

    if (Py_TYPE(self) == NkFloat16Scalar_Type)
        nk_f16_to_f32_best(&((NkFloat16ScalarObject *)self)->value, &a, nk_cap_cpus_k);
    else if (PyFloat_Check(self)) a = (nk_f32_t)PyFloat_AsDouble(self);
    else if (PyLong_Check(self)) a = (nk_f32_t)PyLong_AsDouble(self);
    else Py_RETURN_NOTIMPLEMENTED;

    if (Py_TYPE(other) == NkFloat16Scalar_Type)
        nk_f16_to_f32_best(&((NkFloat16ScalarObject *)other)->value, &b, nk_cap_cpus_k);
    else if (PyFloat_Check(other)) b = (nk_f32_t)PyFloat_AsDouble(other);
    else if (PyLong_Check(other)) b = (nk_f32_t)PyLong_AsDouble(other);
    else Py_RETURN_NOTIMPLEMENTED;

    result = a - b;
    NkFloat16ScalarObject *res = PyObject_New(NkFloat16ScalarObject, NkFloat16Scalar_Type);
    if (res == NULL) return NULL;
    nk_f32_to_f16_best(&result, &res->value, nk_cap_cpus_k);
    return (PyObject *)res;
}

static PyObject *NkFloat16Scalar_mul(PyObject *self, PyObject *other) {
    nk_f32_t a, b, result;

    if (Py_TYPE(self) == NkFloat16Scalar_Type)
        nk_f16_to_f32_best(&((NkFloat16ScalarObject *)self)->value, &a, nk_cap_cpus_k);
    else if (PyFloat_Check(self)) a = (nk_f32_t)PyFloat_AsDouble(self);
    else if (PyLong_Check(self)) a = (nk_f32_t)PyLong_AsDouble(self);
    else Py_RETURN_NOTIMPLEMENTED;

    if (Py_TYPE(other) == NkFloat16Scalar_Type)
        nk_f16_to_f32_best(&((NkFloat16ScalarObject *)other)->value, &b, nk_cap_cpus_k);
    else if (PyFloat_Check(other)) b = (nk_f32_t)PyFloat_AsDouble(other);
    else if (PyLong_Check(other)) b = (nk_f32_t)PyLong_AsDouble(other);
    else Py_RETURN_NOTIMPLEMENTED;

    result = a * b;
    NkFloat16ScalarObject *res = PyObject_New(NkFloat16ScalarObject, NkFloat16Scalar_Type);
    if (res == NULL) return NULL;
    nk_f32_to_f16_best(&result, &res->value, nk_cap_cpus_k);
    return (PyObject *)res;
}

static PyObject *NkFloat16Scalar_div(PyObject *self, PyObject *other) {
    nk_f32_t a, b, result;

    if (Py_TYPE(self) == NkFloat16Scalar_Type)
        nk_f16_to_f32_best(&((NkFloat16ScalarObject *)self)->value, &a, nk_cap_cpus_k);
    else if (PyFloat_Check(self)) a = (nk_f32_t)PyFloat_AsDouble(self);
    else if (PyLong_Check(self)) a = (nk_f32_t)PyLong_AsDouble(self);
    else Py_RETURN_NOTIMPLEMENTED;

    if (Py_TYPE(other) == NkFloat16Scalar_Type)
        nk_f16_to_f32_best(&((NkFloat16ScalarObject *)other)->value, &b, nk_cap_cpus_k);
    else if (PyFloat_Check(other)) b = (nk_f32_t)PyFloat_AsDouble(other);
    else if (PyLong_Check(other)) b = (nk_f32_t)PyLong_AsDouble(other);
    else Py_RETURN_NOTIMPLEMENTED;

    if (b == 0.0f) {
        PyErr_SetString(PyExc_ZeroDivisionError, "float16 division by zero");
        return NULL;
    }

    result = a / b;
    NkFloat16ScalarObject *res = PyObject_New(NkFloat16ScalarObject, NkFloat16Scalar_Type);
    if (res == NULL) return NULL;
    nk_f32_to_f16_best(&result, &res->value, nk_cap_cpus_k);
    return (PyObject *)res;
}

static PyObject *NkFloat16Scalar_neg(NkFloat16ScalarObject *self) {
    nk_f32_t f32_val;
    nk_f16_to_f32_best(&self->value, &f32_val, nk_cap_cpus_k);
    f32_val = -f32_val;

    NkFloat16ScalarObject *res = PyObject_New(NkFloat16ScalarObject, NkFloat16Scalar_Type);
    if (res == NULL) return NULL;
    nk_f32_to_f16_best(&f32_val, &res->value, nk_cap_cpus_k);
    return (PyObject *)res;
}

static PyObject *NkFloat16Scalar_pos(NkFloat16ScalarObject *self) {
    Py_INCREF((PyObject *)self);
    return (PyObject *)self;
}

static PyObject *NkFloat16Scalar_abs(NkFloat16ScalarObject *self) {
    nk_f32_t f32_val;
    nk_f16_to_f32_best(&self->value, &f32_val, nk_cap_cpus_k);
    if (f32_val < 0) f32_val = -f32_val;

    NkFloat16ScalarObject *res = PyObject_New(NkFloat16ScalarObject, NkFloat16Scalar_Type);
    if (res == NULL) return NULL;
    nk_f32_to_f16_best(&f32_val, &res->value, nk_cap_cpus_k);
    return (PyObject *)res;
}

static int NkFloat16Scalar_bool(NkFloat16ScalarObject *self) {
    nk_f32_t f32_val;
    nk_f16_to_f32_best(&self->value, &f32_val, nk_cap_cpus_k);
    return f32_val != 0.0f;
}

static char const doc_float16[] =                                   //
    "IEEE 754 half-precision (16-bit) floating-point scalar.\n"     //
    "\n"                                                            //
    "Layout: sign(1) + exponent(5) + mantissa(10), bias=15.\n\n"    //
    "Range: ±65,504, epsilon at 1.0: ~9.77e-4.\n\n"                 //
    "30,722 of 63,488 finite values (48.4%%) fall in [-1, +1].\n\n" //
    "All arithmetic via f32 upcast/downcast.";

PyTypeObject *NkFloat16Scalar_Type;

static PyType_Slot NkFloat16Scalar_slots[] = {
    {Py_tp_new, (void *)NkFloat16Scalar_new},
    {Py_tp_repr, (void *)NkFloat16Scalar_repr},
    {Py_tp_str, (void *)NkFloat16Scalar_str},
    {Py_tp_hash, (void *)NkFloat16Scalar_hash},
    {Py_tp_richcompare, (void *)NkFloat16Scalar_richcompare},
    {Py_nb_add, (void *)NkFloat16Scalar_add},
    {Py_nb_subtract, (void *)NkFloat16Scalar_sub},
    {Py_nb_multiply, (void *)NkFloat16Scalar_mul},
    {Py_nb_true_divide, (void *)NkFloat16Scalar_div},
    {Py_nb_negative, (void *)NkFloat16Scalar_neg},
    {Py_nb_positive, (void *)NkFloat16Scalar_pos},
    {Py_nb_absolute, (void *)NkFloat16Scalar_abs},
    {Py_nb_bool, (void *)NkFloat16Scalar_bool},
    {Py_nb_float, (void *)NkFloat16Scalar_float},
    {Py_nb_int, (void *)NkFloat16Scalar_int},
    {Py_tp_doc, (void *)doc_float16},
    {Py_tp_getset, nk_scalar_getset},
    {0, NULL},
};

static PyType_Spec NkFloat16Scalar_spec = {
    .name = "numkong.float16",
    .basicsize = sizeof(NkFloat16ScalarObject),
    .flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_IMMUTABLETYPE,
    .slots = NkFloat16Scalar_slots,
};

static PyObject *NkFloat6E2M3Scalar_new(PyTypeObject *type, PyObject *args, PyObject *kwds) {
    NkFloat6E2M3ScalarObject *self = (NkFloat6E2M3ScalarObject *)PyType_GenericAlloc(type, 0);
    if (self == NULL) return NULL;

    double value = 0.0;
    Py_ssize_t nargs = PyTuple_Size(args);
    if (nargs > 1) {
        Py_DECREF(self);
        PyErr_SetString(PyExc_TypeError, "float6_e2m3() takes at most 1 argument");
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

static PyObject *NkFloat6E2M3Scalar_repr(NkFloat6E2M3ScalarObject *self) {
    nk_f32_t f32_val;
    nk_e2m3_to_f32_best(&self->value, &f32_val, nk_cap_cpus_k);
    char buf[64];
    snprintf(buf, sizeof(buf), "float6_e2m3(%.6g)", (double)f32_val);
    return PyUnicode_FromString(buf);
}

static PyObject *NkFloat6E2M3Scalar_str(NkFloat6E2M3ScalarObject *self) {
    nk_f32_t f32_val;
    nk_e2m3_to_f32_best(&self->value, &f32_val, nk_cap_cpus_k);
    char buf[32];
    snprintf(buf, sizeof(buf), "%.6g", (double)f32_val);
    return PyUnicode_FromString(buf);
}

static PyObject *NkFloat6E2M3Scalar_float(NkFloat6E2M3ScalarObject *self) {
    nk_f32_t f32_val;
    nk_e2m3_to_f32_best(&self->value, &f32_val, nk_cap_cpus_k);
    return PyFloat_FromDouble((double)f32_val);
}

static PyObject *NkFloat6E2M3Scalar_int(NkFloat6E2M3ScalarObject *self) {
    nk_f32_t f32_val;
    nk_e2m3_to_f32_best(&self->value, &f32_val, nk_cap_cpus_k);
    return PyLong_FromDouble((double)f32_val);
}

static Py_hash_t NkFloat6E2M3Scalar_hash(NkFloat6E2M3ScalarObject *self) {
    nk_f32_t f32_val;
    nk_e2m3_to_f32_best(&self->value, &f32_val, nk_cap_cpus_k);
    return hash_double((double)f32_val);
}

static PyObject *NkFloat6E2M3Scalar_richcompare(PyObject *self, PyObject *other, int op) {
    if (Py_TYPE(self) == NkFloat6E2M3Scalar_Type && Py_TYPE(other) == NkFloat6E2M3Scalar_Type)
        return richcompare_from_int(nk_e2m3_order_best(((NkFloat6E2M3ScalarObject *)self)->value,
                                                       ((NkFloat6E2M3ScalarObject *)other)->value, nk_cap_cpus_k),
                                    op);

    nk_fui64_t a_fui64, b_fui64;
    nk_f32_t temporary_f32;

    if (Py_TYPE(self) == NkFloat6E2M3Scalar_Type)
        nk_e2m3_to_f32_best(&((NkFloat6E2M3ScalarObject *)self)->value, &temporary_f32, nk_cap_cpus_k),
            a_fui64.f = temporary_f32;
    else if (PyFloat_Check(self)) a_fui64.f = PyFloat_AsDouble(self);
    else if (PyLong_Check(self)) a_fui64.f = PyLong_AsDouble(self);
    else Py_RETURN_NOTIMPLEMENTED;

    if (Py_TYPE(other) == NkFloat6E2M3Scalar_Type)
        nk_e2m3_to_f32_best(&((NkFloat6E2M3ScalarObject *)other)->value, &temporary_f32, nk_cap_cpus_k),
            b_fui64.f = temporary_f32;
    else if (PyFloat_Check(other)) b_fui64.f = PyFloat_AsDouble(other);
    else if (PyLong_Check(other)) b_fui64.f = PyLong_AsDouble(other);
    else Py_RETURN_NOTIMPLEMENTED;

    return richcompare_from_int((a_fui64.f > b_fui64.f) - (a_fui64.f < b_fui64.f), op);
}

static PyObject *NkFloat6E2M3Scalar_add(PyObject *self, PyObject *other) {
    nk_f32_t a, b, result;

    if (Py_TYPE(self) == NkFloat6E2M3Scalar_Type)
        nk_e2m3_to_f32_best(&((NkFloat6E2M3ScalarObject *)self)->value, &a, nk_cap_cpus_k);
    else if (PyFloat_Check(self)) a = (nk_f32_t)PyFloat_AsDouble(self);
    else if (PyLong_Check(self)) a = (nk_f32_t)PyLong_AsDouble(self);
    else Py_RETURN_NOTIMPLEMENTED;

    if (Py_TYPE(other) == NkFloat6E2M3Scalar_Type)
        nk_e2m3_to_f32_best(&((NkFloat6E2M3ScalarObject *)other)->value, &b, nk_cap_cpus_k);
    else if (PyFloat_Check(other)) b = (nk_f32_t)PyFloat_AsDouble(other);
    else if (PyLong_Check(other)) b = (nk_f32_t)PyLong_AsDouble(other);
    else Py_RETURN_NOTIMPLEMENTED;

    result = a + b;
    NkFloat6E2M3ScalarObject *res = PyObject_New(NkFloat6E2M3ScalarObject, NkFloat6E2M3Scalar_Type);
    if (res == NULL) return NULL;
    nk_f32_to_e2m3_best(&result, &res->value, nk_cap_cpus_k);
    return (PyObject *)res;
}

static PyObject *NkFloat6E2M3Scalar_sub(PyObject *self, PyObject *other) {
    nk_f32_t a, b, result;

    if (Py_TYPE(self) == NkFloat6E2M3Scalar_Type)
        nk_e2m3_to_f32_best(&((NkFloat6E2M3ScalarObject *)self)->value, &a, nk_cap_cpus_k);
    else if (PyFloat_Check(self)) a = (nk_f32_t)PyFloat_AsDouble(self);
    else if (PyLong_Check(self)) a = (nk_f32_t)PyLong_AsDouble(self);
    else Py_RETURN_NOTIMPLEMENTED;

    if (Py_TYPE(other) == NkFloat6E2M3Scalar_Type)
        nk_e2m3_to_f32_best(&((NkFloat6E2M3ScalarObject *)other)->value, &b, nk_cap_cpus_k);
    else if (PyFloat_Check(other)) b = (nk_f32_t)PyFloat_AsDouble(other);
    else if (PyLong_Check(other)) b = (nk_f32_t)PyLong_AsDouble(other);
    else Py_RETURN_NOTIMPLEMENTED;

    result = a - b;
    NkFloat6E2M3ScalarObject *res = PyObject_New(NkFloat6E2M3ScalarObject, NkFloat6E2M3Scalar_Type);
    if (res == NULL) return NULL;
    nk_f32_to_e2m3_best(&result, &res->value, nk_cap_cpus_k);
    return (PyObject *)res;
}

static PyObject *NkFloat6E2M3Scalar_mul(PyObject *self, PyObject *other) {
    nk_f32_t a, b, result;

    if (Py_TYPE(self) == NkFloat6E2M3Scalar_Type)
        nk_e2m3_to_f32_best(&((NkFloat6E2M3ScalarObject *)self)->value, &a, nk_cap_cpus_k);
    else if (PyFloat_Check(self)) a = (nk_f32_t)PyFloat_AsDouble(self);
    else if (PyLong_Check(self)) a = (nk_f32_t)PyLong_AsDouble(self);
    else Py_RETURN_NOTIMPLEMENTED;

    if (Py_TYPE(other) == NkFloat6E2M3Scalar_Type)
        nk_e2m3_to_f32_best(&((NkFloat6E2M3ScalarObject *)other)->value, &b, nk_cap_cpus_k);
    else if (PyFloat_Check(other)) b = (nk_f32_t)PyFloat_AsDouble(other);
    else if (PyLong_Check(other)) b = (nk_f32_t)PyLong_AsDouble(other);
    else Py_RETURN_NOTIMPLEMENTED;

    result = a * b;
    NkFloat6E2M3ScalarObject *res = PyObject_New(NkFloat6E2M3ScalarObject, NkFloat6E2M3Scalar_Type);
    if (res == NULL) return NULL;
    nk_f32_to_e2m3_best(&result, &res->value, nk_cap_cpus_k);
    return (PyObject *)res;
}

static PyObject *NkFloat6E2M3Scalar_div(PyObject *self, PyObject *other) {
    nk_f32_t a, b, result;

    if (Py_TYPE(self) == NkFloat6E2M3Scalar_Type)
        nk_e2m3_to_f32_best(&((NkFloat6E2M3ScalarObject *)self)->value, &a, nk_cap_cpus_k);
    else if (PyFloat_Check(self)) a = (nk_f32_t)PyFloat_AsDouble(self);
    else if (PyLong_Check(self)) a = (nk_f32_t)PyLong_AsDouble(self);
    else Py_RETURN_NOTIMPLEMENTED;

    if (Py_TYPE(other) == NkFloat6E2M3Scalar_Type)
        nk_e2m3_to_f32_best(&((NkFloat6E2M3ScalarObject *)other)->value, &b, nk_cap_cpus_k);
    else if (PyFloat_Check(other)) b = (nk_f32_t)PyFloat_AsDouble(other);
    else if (PyLong_Check(other)) b = (nk_f32_t)PyLong_AsDouble(other);
    else Py_RETURN_NOTIMPLEMENTED;

    if (b == 0.0f) {
        PyErr_SetString(PyExc_ZeroDivisionError, "float6_e2m3 division by zero");
        return NULL;
    }

    result = a / b;
    NkFloat6E2M3ScalarObject *res = PyObject_New(NkFloat6E2M3ScalarObject, NkFloat6E2M3Scalar_Type);
    if (res == NULL) return NULL;
    nk_f32_to_e2m3_best(&result, &res->value, nk_cap_cpus_k);
    return (PyObject *)res;
}

static PyObject *NkFloat6E2M3Scalar_neg(NkFloat6E2M3ScalarObject *self) {
    nk_f32_t f32_val;
    nk_e2m3_to_f32_best(&self->value, &f32_val, nk_cap_cpus_k);
    f32_val = -f32_val;

    NkFloat6E2M3ScalarObject *res = PyObject_New(NkFloat6E2M3ScalarObject, NkFloat6E2M3Scalar_Type);
    if (res == NULL) return NULL;
    nk_f32_to_e2m3_best(&f32_val, &res->value, nk_cap_cpus_k);
    return (PyObject *)res;
}

static PyObject *NkFloat6E2M3Scalar_pos(NkFloat6E2M3ScalarObject *self) {
    Py_INCREF((PyObject *)self);
    return (PyObject *)self;
}

static PyObject *NkFloat6E2M3Scalar_abs(NkFloat6E2M3ScalarObject *self) {
    nk_f32_t f32_val;
    nk_e2m3_to_f32_best(&self->value, &f32_val, nk_cap_cpus_k);
    if (f32_val < 0) f32_val = -f32_val;

    NkFloat6E2M3ScalarObject *res = PyObject_New(NkFloat6E2M3ScalarObject, NkFloat6E2M3Scalar_Type);
    if (res == NULL) return NULL;
    nk_f32_to_e2m3_best(&f32_val, &res->value, nk_cap_cpus_k);
    return (PyObject *)res;
}

static int NkFloat6E2M3Scalar_bool(NkFloat6E2M3ScalarObject *self) {
    nk_f32_t f32_val;
    nk_e2m3_to_f32_best(&self->value, &f32_val, nk_cap_cpus_k);
    return f32_val != 0.0f;
}

static char const doc_float6_e2m3[] =                                                       //
    "6-bit E2M3 micro-float scalar, padded to 8-bit storage.\n"                             //
    "\n"                                                                                    //
    "Layout: sign(1) + exponent(2) + mantissa(3), bias=1.\n\n"                              //
    "Range: ±7.5, no infinities. Only 64 total codes.\n\n"                                  //
    "18 of 64 codes (28.1%%) fall in [-1, +1]; poor resolution for normalized vectors.\n\n" //
    "Exact integer dot products via exponent-sum binning (15 bins).";

PyTypeObject *NkFloat6E2M3Scalar_Type;

static PyType_Slot NkFloat6E2M3Scalar_slots[] = {
    {Py_tp_new, (void *)NkFloat6E2M3Scalar_new},
    {Py_tp_repr, (void *)NkFloat6E2M3Scalar_repr},
    {Py_tp_str, (void *)NkFloat6E2M3Scalar_str},
    {Py_tp_hash, (void *)NkFloat6E2M3Scalar_hash},
    {Py_tp_richcompare, (void *)NkFloat6E2M3Scalar_richcompare},
    {Py_nb_add, (void *)NkFloat6E2M3Scalar_add},
    {Py_nb_subtract, (void *)NkFloat6E2M3Scalar_sub},
    {Py_nb_multiply, (void *)NkFloat6E2M3Scalar_mul},
    {Py_nb_true_divide, (void *)NkFloat6E2M3Scalar_div},
    {Py_nb_negative, (void *)NkFloat6E2M3Scalar_neg},
    {Py_nb_positive, (void *)NkFloat6E2M3Scalar_pos},
    {Py_nb_absolute, (void *)NkFloat6E2M3Scalar_abs},
    {Py_nb_bool, (void *)NkFloat6E2M3Scalar_bool},
    {Py_nb_float, (void *)NkFloat6E2M3Scalar_float},
    {Py_nb_int, (void *)NkFloat6E2M3Scalar_int},
    {Py_tp_doc, (void *)doc_float6_e2m3},
    {Py_tp_getset, nk_scalar_getset},
    {0, NULL},
};

static PyType_Spec NkFloat6E2M3Scalar_spec = {
    .name = "numkong.float6_e2m3",
    .basicsize = sizeof(NkFloat6E2M3ScalarObject),
    .flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_IMMUTABLETYPE,
    .slots = NkFloat6E2M3Scalar_slots,
};

static PyObject *NkFloat6E3M2Scalar_new(PyTypeObject *type, PyObject *args, PyObject *kwds) {
    NkFloat6E3M2ScalarObject *self = (NkFloat6E3M2ScalarObject *)PyType_GenericAlloc(type, 0);
    if (self == NULL) return NULL;

    double value = 0.0;
    Py_ssize_t nargs = PyTuple_Size(args);
    if (nargs > 1) {
        Py_DECREF(self);
        PyErr_SetString(PyExc_TypeError, "float6_e3m2() takes at most 1 argument");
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

static PyObject *NkFloat6E3M2Scalar_repr(NkFloat6E3M2ScalarObject *self) {
    nk_f32_t f32_val;
    nk_e3m2_to_f32_best(&self->value, &f32_val, nk_cap_cpus_k);
    char buf[64];
    snprintf(buf, sizeof(buf), "float6_e3m2(%.6g)", (double)f32_val);
    return PyUnicode_FromString(buf);
}

static PyObject *NkFloat6E3M2Scalar_str(NkFloat6E3M2ScalarObject *self) {
    nk_f32_t f32_val;
    nk_e3m2_to_f32_best(&self->value, &f32_val, nk_cap_cpus_k);
    char buf[32];
    snprintf(buf, sizeof(buf), "%.6g", (double)f32_val);
    return PyUnicode_FromString(buf);
}

static PyObject *NkFloat6E3M2Scalar_float(NkFloat6E3M2ScalarObject *self) {
    nk_f32_t f32_val;
    nk_e3m2_to_f32_best(&self->value, &f32_val, nk_cap_cpus_k);
    return PyFloat_FromDouble((double)f32_val);
}

static PyObject *NkFloat6E3M2Scalar_int(NkFloat6E3M2ScalarObject *self) {
    nk_f32_t f32_val;
    nk_e3m2_to_f32_best(&self->value, &f32_val, nk_cap_cpus_k);
    return PyLong_FromDouble((double)f32_val);
}

static Py_hash_t NkFloat6E3M2Scalar_hash(NkFloat6E3M2ScalarObject *self) {
    nk_f32_t f32_val;
    nk_e3m2_to_f32_best(&self->value, &f32_val, nk_cap_cpus_k);
    return hash_double((double)f32_val);
}

static PyObject *NkFloat6E3M2Scalar_richcompare(PyObject *self, PyObject *other, int op) {
    if (Py_TYPE(self) == NkFloat6E3M2Scalar_Type && Py_TYPE(other) == NkFloat6E3M2Scalar_Type)
        return richcompare_from_int(nk_e3m2_order_best(((NkFloat6E3M2ScalarObject *)self)->value,
                                                       ((NkFloat6E3M2ScalarObject *)other)->value, nk_cap_cpus_k),
                                    op);

    nk_fui64_t a_fui64, b_fui64;
    nk_f32_t temporary_f32;

    if (Py_TYPE(self) == NkFloat6E3M2Scalar_Type)
        nk_e3m2_to_f32_best(&((NkFloat6E3M2ScalarObject *)self)->value, &temporary_f32, nk_cap_cpus_k),
            a_fui64.f = temporary_f32;
    else if (PyFloat_Check(self)) a_fui64.f = PyFloat_AsDouble(self);
    else if (PyLong_Check(self)) a_fui64.f = PyLong_AsDouble(self);
    else Py_RETURN_NOTIMPLEMENTED;

    if (Py_TYPE(other) == NkFloat6E3M2Scalar_Type)
        nk_e3m2_to_f32_best(&((NkFloat6E3M2ScalarObject *)other)->value, &temporary_f32, nk_cap_cpus_k),
            b_fui64.f = temporary_f32;
    else if (PyFloat_Check(other)) b_fui64.f = PyFloat_AsDouble(other);
    else if (PyLong_Check(other)) b_fui64.f = PyLong_AsDouble(other);
    else Py_RETURN_NOTIMPLEMENTED;

    return richcompare_from_int((a_fui64.f > b_fui64.f) - (a_fui64.f < b_fui64.f), op);
}

static PyObject *NkFloat6E3M2Scalar_add(PyObject *self, PyObject *other) {
    nk_f32_t a, b, result;

    if (Py_TYPE(self) == NkFloat6E3M2Scalar_Type)
        nk_e3m2_to_f32_best(&((NkFloat6E3M2ScalarObject *)self)->value, &a, nk_cap_cpus_k);
    else if (PyFloat_Check(self)) a = (nk_f32_t)PyFloat_AsDouble(self);
    else if (PyLong_Check(self)) a = (nk_f32_t)PyLong_AsDouble(self);
    else Py_RETURN_NOTIMPLEMENTED;

    if (Py_TYPE(other) == NkFloat6E3M2Scalar_Type)
        nk_e3m2_to_f32_best(&((NkFloat6E3M2ScalarObject *)other)->value, &b, nk_cap_cpus_k);
    else if (PyFloat_Check(other)) b = (nk_f32_t)PyFloat_AsDouble(other);
    else if (PyLong_Check(other)) b = (nk_f32_t)PyLong_AsDouble(other);
    else Py_RETURN_NOTIMPLEMENTED;

    result = a + b;
    NkFloat6E3M2ScalarObject *res = PyObject_New(NkFloat6E3M2ScalarObject, NkFloat6E3M2Scalar_Type);
    if (res == NULL) return NULL;
    nk_f32_to_e3m2_best(&result, &res->value, nk_cap_cpus_k);
    return (PyObject *)res;
}

static PyObject *NkFloat6E3M2Scalar_sub(PyObject *self, PyObject *other) {
    nk_f32_t a, b, result;

    if (Py_TYPE(self) == NkFloat6E3M2Scalar_Type)
        nk_e3m2_to_f32_best(&((NkFloat6E3M2ScalarObject *)self)->value, &a, nk_cap_cpus_k);
    else if (PyFloat_Check(self)) a = (nk_f32_t)PyFloat_AsDouble(self);
    else if (PyLong_Check(self)) a = (nk_f32_t)PyLong_AsDouble(self);
    else Py_RETURN_NOTIMPLEMENTED;

    if (Py_TYPE(other) == NkFloat6E3M2Scalar_Type)
        nk_e3m2_to_f32_best(&((NkFloat6E3M2ScalarObject *)other)->value, &b, nk_cap_cpus_k);
    else if (PyFloat_Check(other)) b = (nk_f32_t)PyFloat_AsDouble(other);
    else if (PyLong_Check(other)) b = (nk_f32_t)PyLong_AsDouble(other);
    else Py_RETURN_NOTIMPLEMENTED;

    result = a - b;
    NkFloat6E3M2ScalarObject *res = PyObject_New(NkFloat6E3M2ScalarObject, NkFloat6E3M2Scalar_Type);
    if (res == NULL) return NULL;
    nk_f32_to_e3m2_best(&result, &res->value, nk_cap_cpus_k);
    return (PyObject *)res;
}

static PyObject *NkFloat6E3M2Scalar_mul(PyObject *self, PyObject *other) {
    nk_f32_t a, b, result;

    if (Py_TYPE(self) == NkFloat6E3M2Scalar_Type)
        nk_e3m2_to_f32_best(&((NkFloat6E3M2ScalarObject *)self)->value, &a, nk_cap_cpus_k);
    else if (PyFloat_Check(self)) a = (nk_f32_t)PyFloat_AsDouble(self);
    else if (PyLong_Check(self)) a = (nk_f32_t)PyLong_AsDouble(self);
    else Py_RETURN_NOTIMPLEMENTED;

    if (Py_TYPE(other) == NkFloat6E3M2Scalar_Type)
        nk_e3m2_to_f32_best(&((NkFloat6E3M2ScalarObject *)other)->value, &b, nk_cap_cpus_k);
    else if (PyFloat_Check(other)) b = (nk_f32_t)PyFloat_AsDouble(other);
    else if (PyLong_Check(other)) b = (nk_f32_t)PyLong_AsDouble(other);
    else Py_RETURN_NOTIMPLEMENTED;

    result = a * b;
    NkFloat6E3M2ScalarObject *res = PyObject_New(NkFloat6E3M2ScalarObject, NkFloat6E3M2Scalar_Type);
    if (res == NULL) return NULL;
    nk_f32_to_e3m2_best(&result, &res->value, nk_cap_cpus_k);
    return (PyObject *)res;
}

static PyObject *NkFloat6E3M2Scalar_div(PyObject *self, PyObject *other) {
    nk_f32_t a, b, result;

    if (Py_TYPE(self) == NkFloat6E3M2Scalar_Type)
        nk_e3m2_to_f32_best(&((NkFloat6E3M2ScalarObject *)self)->value, &a, nk_cap_cpus_k);
    else if (PyFloat_Check(self)) a = (nk_f32_t)PyFloat_AsDouble(self);
    else if (PyLong_Check(self)) a = (nk_f32_t)PyLong_AsDouble(self);
    else Py_RETURN_NOTIMPLEMENTED;

    if (Py_TYPE(other) == NkFloat6E3M2Scalar_Type)
        nk_e3m2_to_f32_best(&((NkFloat6E3M2ScalarObject *)other)->value, &b, nk_cap_cpus_k);
    else if (PyFloat_Check(other)) b = (nk_f32_t)PyFloat_AsDouble(other);
    else if (PyLong_Check(other)) b = (nk_f32_t)PyLong_AsDouble(other);
    else Py_RETURN_NOTIMPLEMENTED;

    if (b == 0.0f) {
        PyErr_SetString(PyExc_ZeroDivisionError, "float6_e3m2 division by zero");
        return NULL;
    }

    result = a / b;
    NkFloat6E3M2ScalarObject *res = PyObject_New(NkFloat6E3M2ScalarObject, NkFloat6E3M2Scalar_Type);
    if (res == NULL) return NULL;
    nk_f32_to_e3m2_best(&result, &res->value, nk_cap_cpus_k);
    return (PyObject *)res;
}

static PyObject *NkFloat6E3M2Scalar_neg(NkFloat6E3M2ScalarObject *self) {
    nk_f32_t f32_val;
    nk_e3m2_to_f32_best(&self->value, &f32_val, nk_cap_cpus_k);
    f32_val = -f32_val;

    NkFloat6E3M2ScalarObject *res = PyObject_New(NkFloat6E3M2ScalarObject, NkFloat6E3M2Scalar_Type);
    if (res == NULL) return NULL;
    nk_f32_to_e3m2_best(&f32_val, &res->value, nk_cap_cpus_k);
    return (PyObject *)res;
}

static PyObject *NkFloat6E3M2Scalar_pos(NkFloat6E3M2ScalarObject *self) {
    Py_INCREF((PyObject *)self);
    return (PyObject *)self;
}

static PyObject *NkFloat6E3M2Scalar_abs(NkFloat6E3M2ScalarObject *self) {
    nk_f32_t f32_val;
    nk_e3m2_to_f32_best(&self->value, &f32_val, nk_cap_cpus_k);
    if (f32_val < 0) f32_val = -f32_val;

    NkFloat6E3M2ScalarObject *res = PyObject_New(NkFloat6E3M2ScalarObject, NkFloat6E3M2Scalar_Type);
    if (res == NULL) return NULL;
    nk_f32_to_e3m2_best(&f32_val, &res->value, nk_cap_cpus_k);
    return (PyObject *)res;
}

static int NkFloat6E3M2Scalar_bool(NkFloat6E3M2ScalarObject *self) {
    nk_f32_t f32_val;
    nk_e3m2_to_f32_best(&self->value, &f32_val, nk_cap_cpus_k);
    return f32_val != 0.0f;
}

static char const doc_float6_e3m2[] =                           //
    "6-bit E3M2 micro-float scalar, padded to 8-bit storage.\n" //
    "\n"                                                        //
    "Layout: sign(1) + exponent(3) + mantissa(2), bias=3.\n\n"  //
    "Range: ±28, supports infinities. Only 64 total codes.\n\n" //
    "26 of 64 codes (40.6%%) fall in [-1, +1].\n\n"             //
    "Exact integer dot products via exponent-sum binning (15 bins).";

PyTypeObject *NkFloat6E3M2Scalar_Type;

static PyType_Slot NkFloat6E3M2Scalar_slots[] = {
    {Py_tp_new, (void *)NkFloat6E3M2Scalar_new},
    {Py_tp_repr, (void *)NkFloat6E3M2Scalar_repr},
    {Py_tp_str, (void *)NkFloat6E3M2Scalar_str},
    {Py_tp_hash, (void *)NkFloat6E3M2Scalar_hash},
    {Py_tp_richcompare, (void *)NkFloat6E3M2Scalar_richcompare},
    {Py_nb_add, (void *)NkFloat6E3M2Scalar_add},
    {Py_nb_subtract, (void *)NkFloat6E3M2Scalar_sub},
    {Py_nb_multiply, (void *)NkFloat6E3M2Scalar_mul},
    {Py_nb_true_divide, (void *)NkFloat6E3M2Scalar_div},
    {Py_nb_negative, (void *)NkFloat6E3M2Scalar_neg},
    {Py_nb_positive, (void *)NkFloat6E3M2Scalar_pos},
    {Py_nb_absolute, (void *)NkFloat6E3M2Scalar_abs},
    {Py_nb_bool, (void *)NkFloat6E3M2Scalar_bool},
    {Py_nb_float, (void *)NkFloat6E3M2Scalar_float},
    {Py_nb_int, (void *)NkFloat6E3M2Scalar_int},
    {Py_tp_doc, (void *)doc_float6_e3m2},
    {Py_tp_getset, nk_scalar_getset},
    {0, NULL},
};

static PyType_Spec NkFloat6E3M2Scalar_spec = {
    .name = "numkong.float6_e3m2",
    .basicsize = sizeof(NkFloat6E3M2ScalarObject),
    .flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_IMMUTABLETYPE,
    .slots = NkFloat6E3M2Scalar_slots,
};

int nk_register_scalar_types(PyObject *module) {
    struct {
        PyTypeObject **type;
        PyType_Spec *spec;
        char const *name;
    } scalar_types[] = {
        {&NkBFloat16Scalar_Type, &NkBFloat16Scalar_spec, "bfloat16"},
        {&NkFloat16Scalar_Type, &NkFloat16Scalar_spec, "float16"},
        {&NkFloat8E4M3Scalar_Type, &NkFloat8E4M3Scalar_spec, "float8_e4m3"},
        {&NkFloat8E5M2Scalar_Type, &NkFloat8E5M2Scalar_spec, "float8_e5m2"},
        {&NkFloat6E2M3Scalar_Type, &NkFloat6E2M3Scalar_spec, "float6_e2m3"},
        {&NkFloat6E3M2Scalar_Type, &NkFloat6E3M2Scalar_spec, "float6_e3m2"},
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
