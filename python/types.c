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
    if (nargs > 1) {
        Py_DECREF(self);
        PyErr_SetString(PyExc_TypeError, "bf16() takes at most 1 argument");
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
    "BFloat16 (16-bit) floating-point scalar.\n"                                    //
    "\n"                                                                            //
    "Layout: sign(1) + exponent(8) + mantissa(7), bias=127.\n\n"                    //
    "Range: ±3.39e38, the same dynamic range as f32, epsilon at 1.0: ~7.81e-3.\n\n" //
    "32,514 of 65,280 finite values (49.8%%) fall in [-1, +1].\n\n"                 //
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
    if (nargs > 1) {
        Py_DECREF(self);
        PyErr_SetString(PyExc_TypeError, "e4m3() takes at most 1 argument");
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

static char const doc_e4m3[] =                                  //
    "8-bit E4M3, an OCP FP8 format, floating-point scalar.\n"   //
    "\n"                                                        //
    "Layout: sign(1) + exponent(4) + mantissa(3), bias=7.\n\n"  //
    "Range: ±448, no infinities (all-ones exponent = NaN).\n\n" //
    "114 of 254 finite values (44.9%%) fall in [-1, +1].\n\n"   //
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
    if (nargs > 1) {
        Py_DECREF(self);
        PyErr_SetString(PyExc_TypeError, "e5m2() takes at most 1 argument");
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
    "8-bit E5M2, an OCP FP8 format, floating-point scalar.\n"                       //
    "\n"                                                                            //
    "Layout: sign(1) + exponent(5) + mantissa(2), bias=15.\n\n"                     //
    "Range: ±57,344, supports infinities. Only 4 mantissa levels per exponent.\n\n" //
    "122 of 248 finite values (49.2%%) fall in [-1, +1].\n\n"                       //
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
    if (nargs > 1) {
        Py_DECREF(self);
        PyErr_SetString(PyExc_TypeError, "f16() takes at most 1 argument");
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

static char const doc_f16[] =                                       //
    "IEEE 754 half-precision (16-bit) floating-point scalar.\n"     //
    "\n"                                                            //
    "Layout: sign(1) + exponent(5) + mantissa(10), bias=15.\n\n"    //
    "Range: ±65,504, epsilon at 1.0: ~9.77e-4.\n\n"                 //
    "30,722 of 63,488 finite values (48.4%%) fall in [-1, +1].\n\n" //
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
    if (nargs > 1) {
        Py_DECREF(self);
        PyErr_SetString(PyExc_TypeError, "e2m3() takes at most 1 argument");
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

static char const doc_e2m3[] =                                                              //
    "6-bit E2M3 micro-float scalar, padded to 8-bit storage.\n"                             //
    "\n"                                                                                    //
    "Layout: sign(1) + exponent(2) + mantissa(3), bias=1.\n\n"                              //
    "Range: ±7.5, no infinities. Only 64 total codes.\n\n"                                  //
    "18 of 64 codes (28.1%%) fall in [-1, +1]; poor resolution for normalized vectors.\n\n" //
    "Exact integer dot products via exponent-sum binning (15 bins).";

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
    if (nargs > 1) {
        Py_DECREF(self);
        PyErr_SetString(PyExc_TypeError, "e3m2() takes at most 1 argument");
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

static char const doc_e3m2[] =                                  //
    "6-bit E3M2 micro-float scalar, padded to 8-bit storage.\n" //
    "\n"                                                        //
    "Layout: sign(1) + exponent(3) + mantissa(2), bias=3.\n\n"  //
    "Range: ±28, supports infinities. Only 64 total codes.\n\n" //
    "26 of 64 codes (40.6%%) fall in [-1, +1].\n\n"             //
    "Exact integer dot products via exponent-sum binning (15 bins).";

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
