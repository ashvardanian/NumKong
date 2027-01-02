/**
 *  @file python/numkong.c
 *  @author Ash Vardanian
 *  @date January 1, 2023
 *  @brief Pure CPython bindings for NumKong.
 *
 *  @section numkong_latency_quality_arguments Latency, Quality, and Arguments Parsing
 *
 *  The complexity of implementing high-quality CPython bindings is often underestimated, so avoid
 *  high-level wrappers like PyBind11 and NanoBind, and SWIG-like toolchains. Most of them map
 *  callbacks to object or module properties through expensive dynamic data structures rather than
 *  the CPython API, making them too slow for low-latency operations such as checking container
 *  lengths, handling vectors, or processing strings.
 *
 *  Once you work directly with the CPython API, there is substantial boilerplate code to write, and
 *  it is common to use @c PyArg_ParseTupleAndKeywords or @c PyArg_ParseTuple. Those functions parse
 *  format specifier strings at runtime, which @b cannot be fast by design. Moreover, they do not
 *  support the Python "Fast Calling Convention". In a typical scenario, a function is defined with
 *  `METH_VARARGS | METH_KEYWORDS`. The signature looks like this:
 *
 *  @code{.c}
 *      static PyObject* cdist(
 *          PyObject * self,
 *          PyObject * positional_args_tuple,
 *          PyObject * named_args_dict) {
 *          PyObject * a_obj, b_obj, metric_obj, out_obj, dtype_obj, out_dtype_obj;
 *          static char* names[] = {"a", "b", "metric", "dtype", "out_dtype", NULL};
 *          if (!PyArg_ParseTupleAndKeywords(
 *              positional_args_tuple, named_args_dict, "OO|s$ss", names,
 *              &a_obj, &b_obj, &metric_str, &dtype_str, &out_dtype_str))
 *              return NULL;
 *          ...
 *  @endcode
 *
 *  This @c cdist example takes 2 positional, 1 positional or named, and 3 named-only arguments.
 *  An alternative with @c METH_FASTCALL uses a function signature like:
 *
 *  @code{.c}
 *     static PyObject* cdist(
 *          PyObject * self,
 *          PyObject * const * args_c_array,         //! C array of `args_count` pointers
 *          Py_ssize_t const positional_args_count,  //! The `args_c_array` may be larger than this
 *          PyObject * args_names_tuple) {           //! May be smaller than `args_count`
 *          Py_ssize_t args_names_count = args_names_tuple ? PyTuple_Size(args_names_tuple) : 0;
 *          Py_ssize_t args_count = positional_args_count + args_names_count;
 *          ...
 *  @endcode
 *
 *  The positional elements are easy to access in that C array, but parsing the named arguments is
 *  tricky, and some ill-formed calls provide more positional arguments than expected.
 *
 *  @code{.py}
 *  cdist(a, b, "cos", "dos")                # positional_args_count == 4, args_names_count == 0
 *  cdist(a, b, "cos", metric="dos")         # positional_args_count == 3, args_names_count == 1
 *  cdist(a, b, metric="cos", metric="dos")  # positional_args_count == 2, args_names_count == 2
 *  @endcode
 *
 *  If the same argument is provided twice, a @c TypeError is raised. If the argument is not found,
 *  a @c KeyError is raised.
 *
 *  @see Discount on keyword arguments in Python: https://ashvardanian.com/posts/discount-on-keyword-arguments-in-python/
 *
 *  @section numkong_buffer_protocol_numpy Buffer Protocol and NumPy Compatibility
 *
 *  Most modern machine learning frameworks struggle with buffer protocol compatibility, providing
 *  at best zero-copy NumPy views of the underlying data, which introduces an unnecessary dependency
 *  on NumPy, an allocation for the wrapper, and constraints on the supported numeric types, a
 *  limitation because PyTorch and TensorFlow have richer type systems than NumPy.
 *
 *  A PyTorch @c Tensor cannot be converted to a @c memoryview object.
 *  Converting a @c bf16 TensorFlow @c Tensor to a @c memoryview raises:
 *
 *      ! ValueError: cannot include dtype 'E' in a buffer
 *
 *  Moreover, the CPython and NumPy documentation diverge on format specifiers for the @c typestr
 *  and @c format data type descriptor strings, which makes development error-prone. NumKong is
 *  @b one of the few packages that attempts to provide interoperability.
 *
 *  @see NumPy array interface: https://numpy.org/doc/stable/reference/arrays.interface.html
 *  @see Array interfaces in PyTorch: https://pearu.github.io/array_interface_pytorch.html
 *  @see PyTorch buffer protocol issue: https://github.com/pytorch/pytorch/issues/54138
 *  @see pybind11 buffer protocol issue: https://github.com/pybind/pybind11/issues/1908
 */
#define PY_SSIZE_T_CLEAN
#include <Python.h> // `PyObject`

#include <ctype.h> // `toupper`
#include <stdio.h> // `snprintf`

#include <structmember.h> // `PyMemberDef`

#include "numkong/numkong.h" // `nk_find_kernel_punned`, `nk_capability_t`

#include "numkong.h"        // `nk_buffer_backing_t`
#include "parallel.h"       // `nk_parallel_concurrency`
#include "tensor.h"         // `Tensor`
#include "matrix.h"         // `api_dots_packed`
#include "types.h"          // `nk_register_scalar_types`
#include "distance.h"       // `api_dot`
#include "each.h"           // `api_fma`
#include "trigonometry.h"   // `api_sin`
#include "geospatial.h"     // `api_sqeuclideans3d`
#include "shapes.h"         // `api_rmsds_packed`
#include "alignments.h"     // `api_alignment`
#include "attention.h"      // `api_attention_packed`
#include "maxsim.h"         // `api_maxsim_packed`
#include "random.h"         // `RandomGenerator_spec`
#include "numpy_interop.h"  // `nk_register_numpy_dtypes`
#include "dlpack_interop.h" // `api_from_dlpack`

PyObject *new_through_fastcall(fastcall_function_t function, PyTypeObject *type, PyObject *args, PyObject *kwds) {
    PyObject *stack[16];
    Py_ssize_t const nargs = PyTuple_Size(args), nkw = kwds ? PyDict_Size(kwds) : 0;
    if (nargs + nkw > (Py_ssize_t)(sizeof(stack) / sizeof(stack[0]))) {
        PyErr_SetString(PyExc_TypeError, "too many arguments");
        return NULL;
    }
    PyObject *kwnames = nkw ? PyTuple_New(nkw) : NULL;
    if (nkw && !kwnames) return NULL;
    for (Py_ssize_t index = 0; index < nargs; ++index) stack[index] = PyTuple_GetItem(args, index);
    PyObject *key, *value;
    for (Py_ssize_t position = 0, index = 0; nkw && PyDict_Next(kwds, &position, &key, &value); ++index) {
        Py_INCREF(key);
        PyTuple_SetItem(kwnames, index, key);
        stack[nargs + index] = value;
    }
    PyObject *const result = function((PyObject *)type, stack, nargs, kwnames);
    Py_XDECREF(kwnames);
    return result;
}

/** Fallback: synthesize a Py_buffer from __array_interface__. */
static int nk_py_buffer_from_array_interface(PyObject *obj, Py_buffer *buffer, nk_buffer_backing_t *backing) {
    PyObject *iface = PyObject_GetAttrString(obj, "__array_interface__");
    if (!iface) {
        PyErr_Clear();
        return 0;
    }
    if (!PyDict_Check(iface)) {
        Py_DECREF(iface);
        return 0;
    }

    // Extract data pointer from dict["data"][0].
    PyObject *data_tuple = PyDict_GetItemString(iface, "data");
    if (!data_tuple || !PyTuple_Check(data_tuple) || PyTuple_Size(data_tuple) < 1) {
        Py_DECREF(iface);
        PyErr_SetString(PyExc_TypeError, "__array_interface__['data'] must be a tuple of (ptr, readonly)");
        return 0;
    }
    void *data_ptr = PyLong_AsVoidPtr(PyTuple_GetItem(data_tuple, 0));
    if (!data_ptr && PyErr_Occurred()) {
        Py_DECREF(iface);
        return 0;
    }

    // The second element of the tuple, when present, marks the buffer as read-only.
    int readonly = 0;
    if (PyTuple_Size(data_tuple) > 1) {
        readonly = PyObject_IsTrue(PyTuple_GetItem(data_tuple, 1));
        if (readonly < 0) {
            Py_DECREF(iface);
            return 0;
        }
    }

    // Extract shape tuple.
    PyObject *shape_obj = PyDict_GetItemString(iface, "shape");
    if (!shape_obj || !PyTuple_Check(shape_obj)) {
        Py_DECREF(iface);
        PyErr_SetString(PyExc_TypeError, "__array_interface__['shape'] must be a tuple");
        return 0;
    }
    Py_ssize_t rank = PyTuple_Size(shape_obj);
    if (rank < 1 || rank > NUMKONG_TENSOR_MAX_RANK) {
        Py_DECREF(iface);
        PyErr_Format(PyExc_ValueError, "Tensor rank %zd exceeds maximum supported rank %d", rank,
                     NUMKONG_TENSOR_MAX_RANK);
        return 0;
    }
    for (Py_ssize_t i = 0; i < rank; i++) {
        backing->shape[i] = PyLong_AsSsize_t(PyTuple_GetItem(shape_obj, i));
        if (backing->shape[i] == -1 && PyErr_Occurred()) {
            Py_DECREF(iface);
            return 0;
        }
        if (backing->shape[i] < 0) {
            Py_DECREF(iface);
            PyErr_Format(PyExc_ValueError, "Negative dimension %zd in __array_interface__['shape']", backing->shape[i]);
            return 0;
        }
    }

    // Resolve dtype: try obj.dtype.name first, then dict["typestr"].
    nk_dtype_t dtype = nk_dtype_unknown_k;
    PyObject *dtype_attr = PyObject_GetAttrString(obj, "dtype");
    if (dtype_attr) {
        PyObject *name_attr = PyObject_GetAttrString(dtype_attr, "name");
        if (name_attr) {
            Py_ssize_t name_len = 0;
            char const *name_str = PyUnicode_AsUTF8AndSize(name_attr, &name_len);
            if (name_str) dtype = py_string_to_nk_dtype(name_str, name_len);
            Py_DECREF(name_attr);
        }
        else { PyErr_Clear(); }
        Py_DECREF(dtype_attr);
    }
    else { PyErr_Clear(); }

    if (dtype == nk_dtype_unknown_k) {
        PyObject *typestr_obj = PyDict_GetItemString(iface, "typestr");
        if (typestr_obj) {
            Py_ssize_t typestr_len = 0;
            char const *typestr = PyUnicode_AsUTF8AndSize(typestr_obj, &typestr_len);
            if (typestr) dtype = py_string_to_nk_dtype(typestr, typestr_len);
        }
    }
    if (dtype == nk_dtype_unknown_k) {
        Py_DECREF(iface);
        PyErr_SetString(PyExc_ValueError, "Cannot determine dtype from __array_interface__");
        return 0;
    }

    nk_dtype_conversion_info_t const *info = nk_dtype_conversion_info(dtype);
    if (!info) {
        Py_DECREF(iface);
        PyErr_SetString(PyExc_ValueError, "Unsupported dtype from __array_interface__");
        return 0;
    }
    Py_ssize_t itemsize = (Py_ssize_t)info->item_size;

    // Extract strides (may be None for C-contiguous arrays).
    PyObject *strides_obj = PyDict_GetItemString(iface, "strides");
    if (strides_obj && PyTuple_Check(strides_obj) && PyTuple_Size(strides_obj) == rank) {
        for (Py_ssize_t i = 0; i < rank; i++) {
            backing->strides[i] = PyLong_AsSsize_t(PyTuple_GetItem(strides_obj, i));
            if (backing->strides[i] == -1 && PyErr_Occurred()) {
                Py_DECREF(iface);
                return 0;
            }
        }
    }
    else {
        // C-contiguous: compute strides from shape x itemsize. Accumulate in nk_size_t with
        // overflow detection so a hostile shape cannot wrap the byte stride into the buffer.
        nk_size_t stride = (nk_size_t)itemsize;
        for (Py_ssize_t i = rank - 1; i >= 0; i--) {
            backing->strides[i] = (Py_ssize_t)stride;
            if (!nk_size_mul_checked_(stride, (nk_size_t)backing->shape[i], &stride)) {
                Py_DECREF(iface);
                PyErr_SetString(PyExc_OverflowError, "tensor stride overflows size_t");
                return 0;
            }
        }
    }
    Py_DECREF(iface);

    // Populate the Py_buffer so callers can read shape/strides/itemsize uniformly.
    memset(buffer, 0, sizeof(*buffer));
    buffer->buf = data_ptr;
    buffer->readonly = readonly;
    buffer->itemsize = itemsize;
    buffer->format = (char *)info->pybuffer_typestr;
    buffer->ndim = (int)rank;
    nk_size_t total_bytes = (nk_size_t)itemsize;
    for (Py_ssize_t i = 0; i < rank; i++) {
        if (!nk_size_mul_checked_(total_bytes, (nk_size_t)backing->shape[i], &total_bytes)) {
            PyErr_SetString(PyExc_OverflowError, "tensor byte length overflows size_t");
            return 0;
        }
    }
    if (total_bytes > (nk_size_t)PY_SSIZE_T_MAX) {
        PyErr_SetString(PyExc_OverflowError, "tensor byte length overflows Py_ssize_t");
        return 0;
    }
    buffer->len = (Py_ssize_t)total_bytes;
    buffer->shape = backing->shape;
    buffer->strides = backing->strides;
    buffer->obj = NULL; // Makes PyBuffer_Release a no-op.
    return 1;
}

int nk_py_buffer_from_object(PyObject *object, int flags, int on_gpu, Py_buffer *buffer, nk_buffer_backing_t *backing) {
    if (on_gpu && py_object_device(object).device_type != kDLCPU)
        return tensor_export_buffer((Tensor *)object, buffer, flags) == 0;
    // Checked first, as the `__array_interface__` fallback below would blur the refusal
    if (PyObject_TypeCheck(object, TensorType) && !tensor_on_host((Tensor *)object)) return 0;
    if (PyObject_GetBuffer(object, buffer, flags) == 0) return 1;
    PyErr_Clear();
    int const writes = flags & PyBUF_WRITABLE;
    int const described = nk_py_buffer_from_array_interface(object, buffer, backing);
    if (described && !(writes && buffer->readonly)) return 1;
    if (described) PyBuffer_Release(buffer);
    if (described || (writes && PyObject_CheckBuffer(object)))
        PyErr_SetString(PyExc_BufferError, "Object is not writable");
    else if (!PyErr_Occurred())
        PyErr_SetString(PyExc_TypeError, "argument must support buffer protocol or __array_interface__");
    return 0;
}

int nk_buffer_logical_shape(Py_buffer *buffer, nk_dtype_t dtype, nk_buffer_backing_t *backing) {
    nk_size_t const dimensions_per_value = nk_dimensions_per_value(dtype);
    if (dimensions_per_value <= 1 || buffer->ndim == 0) return 1;
    int const last = buffer->ndim - 1;
    if (buffer->shape[last] > 1 && buffer->strides[last] != buffer->itemsize) {
        PyErr_Format(PyExc_ValueError, "packed dtype '%s' needs a contiguous last axis", nk_dtype_python_name(dtype));
        return 0;
    }
    if (buffer->shape != backing->shape)
        memcpy(backing->shape, buffer->shape, (size_t)buffer->ndim * sizeof(Py_ssize_t));
    backing->shape[last] *= (Py_ssize_t)dimensions_per_value;
    buffer->shape = backing->shape;
    return 1;
}

int buffers_shapes_match(Py_buffer const *first, Py_buffer const *second) {
    if (first->ndim != second->ndim) {
        PyErr_SetString(PyExc_ValueError, "Input tensor ranks don't match");
        return 0;
    }
    for (int dimension = 0; dimension < first->ndim; ++dimension) {
        if (first->shape[dimension] != second->shape[dimension]) {
            PyErr_Format( //
                PyExc_ValueError,
                "Input tensor shapes don't match at dimension %d (%zd vs %zd). " //
                "NumKong does not support implicit shape broadcasting.",
                dimension, first->shape[dimension], second->shape[dimension]);
            return 0;
        }
    }
    return 1;
}

/** The `numkong.Capability` flags class, built at import, that every capability query speaks. */
static PyObject *capability_type = NULL;

/** The @c numkong.MemoryKind enum of every <tt>memory=</tt> argument, built at import. */
static PyObject *memory_kind_type = NULL;
static char const *const memory_kind_names[] = {"PINNED", "DEVICE", "UNIFIED"};
static char const *const memory_kind_docs[] = {
    "Host memory the device reads and copies without staging, for results the host reads.",
    "Memory only the device addresses, for inputs uploaded once and scratch.",
    "Memory both address, whose pages migrate to whichever side touches them.",
};
static nk_py_allocator_init_t const memory_kind_allocators[] = {
    nk_allocator_init_pinned_best, nk_allocator_init_device_best, nk_allocator_init_unified_best};
enum { memory_kinds_count_k = sizeof(memory_kind_names) / sizeof(memory_kind_names[0]) };

int parse_capabilities_keyword(PyObject *value, nk_capability_t *capabilities) {
    if (value == Py_None) return 1;
    unsigned long long const bits = PyLong_AsUnsignedLongLong(value);
    if (bits == (unsigned long long)-1 && PyErr_Occurred()) return 0;
    *capabilities = (nk_capability_t)bits;
    return 1;
}

int parse_memory_keyword(PyObject *value, nk_py_allocator_init_t *initialize) {
    if (value == Py_None) return 1;
    int const is_memory_kind = PyObject_IsInstance(value, memory_kind_type);
    if (is_memory_kind < 0) return 0;
    long const kind = is_memory_kind ? PyLong_AsLong(value) : -1;
    if (kind < 0 || kind >= memory_kinds_count_k) {
        if (!PyErr_Occurred()) PyErr_Format(PyExc_TypeError, "memory= must be a MemoryKind, got %R", value);
        return 0;
    }
    *initialize = memory_kind_allocators[kind];
    return 1;
}

/** A stream that frees its handle with @c free , or, adopted with a null one, leaves it alone. Only
 *  one of the CPU has threads. */
typedef struct {
    PyObject_HEAD nk_capability_t capabilities;
    nk_stream_t handle;
    nk_size_t threads;
    void (*free)(nk_stream_t);
    int32_t ordinal;
} Stream;

static PyTypeObject *StreamType = NULL;

/** Reads @p value, a @c numkong.Stream, or None for the default; 0 raises. */
static int parse_stream(PyObject *value, nk_stream_or_threads_t *stream) {
    if (value != Py_None && !PyObject_TypeCheck(value, StreamType)) {
        PyErr_SetString(PyExc_TypeError, "stream must be a Stream or None");
        return 0;
    }
    Stream const *const given = value == Py_None ? NULL : (Stream *)value;
    stream->handle = given ? given->handle : NULL, stream->threads = given ? given->threads : 0;
    return 1;
}

int32_t stream_ordinal(PyObject *stream, nk_capability_t capabilities) {
    if (!stream || !PyObject_TypeCheck(stream, StreamType)) return -1;
    return gpu_vendor(((Stream *)stream)->capabilities) == gpu_vendor(capabilities) ? ((Stream *)stream)->ordinal : -1;
}

int parse_dispatch_keyword(PyObject *key, PyObject *value, nk_capability_t *capabilities,
                           nk_stream_or_threads_t *stream) {
    if (PyUnicode_CompareWithASCIIString(key, "capabilities") == 0)
        return parse_capabilities_keyword(value, capabilities);
    if (PyUnicode_CompareWithASCIIString(key, "stream") == 0) return parse_stream(value, stream);
    PyErr_Format(PyExc_TypeError, "Got unexpected keyword argument: %S", key);
    return 0;
}

int settle_stream(nk_capability_t capabilities, nk_stream_or_threads_t *stream) {
    int const on_gpu = (capabilities & nk_cap_gpus_k) != 0;
    if (on_gpu ? stream->threads != 0 : stream->handle != NULL) {
        PyErr_SetString(PyExc_BufferError,
                        on_gpu ? "a CPU stream can't run a call on a GPU" : "a GPU stream can't run a call on the CPU");
        return 0;
    }
    if (!stream->threads) stream->threads = 1;
    return 1;
}

int check_cpu_dispatch(nk_capability_t capabilities, nk_stream_or_threads_t *stream) {
    if (!(capabilities & nk_cap_gpus_k) && !stream->handle) return settle_stream(capabilities, stream);
    PyErr_SetString(PyExc_BufferError, "this function has only CPU kernels, so it takes no GPU mask or stream");
    return 0;
}

int parse_count_keyword(PyObject *value, nk_size_t *count) {
    Py_ssize_t const parsed = PyLong_AsSsize_t(value);
    if (parsed == -1 && PyErr_Occurred()) return 0;
    if (parsed < 0) {
        PyErr_SetString(PyExc_ValueError, "expected a non-negative count");
        return 0;
    }
    *count = (nk_size_t)parsed;
    return 1;
}

PyObject *MissingKernelError = NULL;

static char const doc_MissingKernelError[] =                                                     //
    "Raised when no kernel serves the call under the capabilities it may use.\n"                 //
    "\n"                                                                                         //
    "A build without multiversioning keeps only its best kernel for each entry, so a narrower\n" //
    "mask may find none.\n"                                                                      //
    "Derives from `LookupError`, as the kernel lookup came back empty.\n"                        //
    "\n"                                                                                         //
    "Example:\n"                                                                                 //
    "  >>> issubclass(nk.MissingKernelError, LookupError)\n"                                     //
    "  True";

int check_status(nk_status_t status) {
    PyObject *type = PyExc_RuntimeError;
    switch (status) {
    case nk_success_k: return 1;
    case nk_bad_alloc_k: type = PyExc_MemoryError; break;
    case nk_missing_kernel_k: type = MissingKernelError; break;
    case nk_device_memory_mismatch_k: type = PyExc_BufferError; break;
    case nk_unexpected_dimensions_k:
    case nk_misaligned_k: type = PyExc_ValueError; break;
    case nk_unsupported_k: type = PyExc_NotImplementedError; break;
    default: break;
    }
    PyErr_SetString(type, nk_status_name(status));
    return 0;
}

int check_pack_capability(nk_kernel_kind_t pack_kind, nk_dtype_t dtype, nk_capability_t pack_capabilities,
                          nk_capability_t capabilities) {
    nk_kernel_punned_t kernel = NULL;
    nk_capability_t pack_capability = 0, capability = 0;
    if (!check_status(nk_find_kernel_punned(pack_kind, dtype, capabilities, &kernel, &capability)) ||
        !check_status(nk_find_kernel_punned(pack_kind, dtype, pack_capabilities, &kernel, &pack_capability)))
        return 0;
    if (capability == pack_capability) return 1;
    PyErr_SetString(MissingKernelError, "capabilities= must select the pack kernel of the device holding the pack");
    return 0;
}

static PyStructSequence_Field workspace_shape_fields[] = {
    {"fastest_bytes", "The default to allocate, 0 when the call never takes this block."},
    {"smallest_bytes", "The least accepted, 0 when a slower path runs without it."},
    {"bytes_per_slot", "Bytes per additional unit of concurrent work, or 0 for fixed sizes."},
    {NULL, NULL},
};

static PyStructSequence_Desc workspace_shape_description = {
    "numkong.WorkspaceShape",
    "The sizes one block of scratch accepts: `smallest_bytes`, any size from `fastest_bytes` up,\n" //
    "and, when `bytes_per_slot` is not 0, every size between them. Both sizes already hold the\n"   //
    "alignment slack of a buffer starting anywhere. Allocating `fastest_bytes` runs at full speed.",
    workspace_shape_fields,
    3,
};

static PyStructSequence_Field workspace_fields[] = {
    {"host", "Pages the calling thread reads and writes without waiting for the stream, which NumKong allocates."},
    {"device",
     "Memory where the stream computes, which `workspace=` takes: host pages on the CPU, else device memory."},
    {NULL, NULL},
};

static PyStructSequence_Desc workspace_description = {
    "numkong.Workspace",
    "The scratch a call can use, one `WorkspaceShape` per side of its stream, as every workspace query reports.",
    workspace_fields,
    2,
};

static PyStructSequence_Field dots_packed_shape_fields[] = {
    {"columns", "Packed vectors, one output column each"},
    {"depth", "Values per vector"},
    {NULL, NULL},
};

static PyStructSequence_Desc dots_packed_shape_description = {
    "numkong.DotsPackedShape", "Logical dimensions of a packed right operand.", dots_packed_shape_fields, 2};

static PyStructSequence_Field maxsim_packed_shape_fields[] = {
    {"vectors", "Packed vectors"},
    {"depth", "Values per vector"},
    {NULL, NULL},
};

static PyStructSequence_Desc maxsim_packed_shape_description = {"numkong.MaxSimPackedShape",
                                                                "Logical dimensions of a packed query or document set.",
                                                                maxsim_packed_shape_fields, 2};

static PyStructSequence_Field attention_packed_shape_fields[] = {
    {"heads", "Key and value heads"},
    {"depth", "Values per head"},
    {"segments", "Segments packed together"},
    {NULL, NULL},
};

static PyStructSequence_Desc attention_packed_shape_description = {
    "numkong.AttentionPackedShape", "Geometry of a packed key and value cache.", attention_packed_shape_fields, 3};

static PyStructSequence_Field geospatial_packed_shape_fields[] = {
    {"points", "Packed points"},
    {NULL, NULL},
};

static PyStructSequence_Desc geospatial_packed_shape_description = {
    "numkong.GeospatialPackedShape", "Logical dimensions of a Haversine or Vincenty pack.",
    geospatial_packed_shape_fields, 1};

/** The <tt>numkong.WorkspaceShape</tt> named tuple of @c nk_workspace_shape_t fields. */
static PyTypeObject *WorkspaceShapeType = NULL;

/** The <tt>numkong.Workspace</tt> named tuple of @c nk_workspace_t parts, built at import. */
static PyTypeObject *WorkspaceType = NULL;
PyTypeObject *DotsPackedShapeType = NULL;
PyTypeObject *MaxSimPackedShapeType = NULL;
PyTypeObject *AttentionPackedShapeType = NULL;
PyTypeObject *GeospatialPackedShapeType = NULL;

PyObject *named_sizes(PyTypeObject *type, nk_size_t const *fields) {
    PyObject *record = PyStructSequence_New(type);
    for (Py_ssize_t i = 0; record && i != Py_SIZE(record); ++i) {
        PyObject *size = PyLong_FromSize_t(fields[i]);
        if (size) PyStructSequence_SetItem(record, i, size);
        else Py_CLEAR(record);
    }
    return record;
}

nk_size_t nk_py_workspace_span(nk_size_t bytes, nk_size_t slots) {
    nk_size_t span;
    if (!bytes || !slots) return 0;
    if (!nk_size_mul_checked_(slots, nk_size_round_up_to_multiple_(bytes, nk_default_alignment_k), &span) ||
        span > NUMKONG_SIZE_MAX - nk_default_alignment_k)
        return NUMKONG_SIZE_MAX;
    return span + nk_default_alignment_k - 1;
}

PyObject *workspace_from_record(nk_workspace_t const *workspace, nk_size_t slots) {
    nk_workspace_shape_t const *const parts[2] = {&workspace->host, &workspace->device};
    PyObject *record = PyStructSequence_New(WorkspaceType);
    for (Py_ssize_t index = 0; record && index != 2; ++index) {
        nk_size_t const fields[3] = {nk_py_workspace_span(parts[index]->fastest_bytes, slots),
                                     nk_py_workspace_span(parts[index]->smallest_bytes, slots),
                                     slots * parts[index]->bytes_per_slot};
        PyObject *const shape = named_sizes(WorkspaceShapeType, fields);
        if (shape) PyStructSequence_SetItem(record, index, shape);
        else Py_CLEAR(record);
    }
    return record;
}

int nk_py_workspace_open(nk_py_workspace_t *scratch, PyObject *object, nk_size_t needed, nk_capability_t capabilities) {
    nk_buffer_backing_t backing;
    scratch->view.obj = NULL, scratch->data = scratch->allocated = NULL;
    scratch->allocated_bytes = scratch->slot_bytes = 0;
    scratch->capabilities = capabilities;
    if (!object) return 1;
    Tensor const *tensor = PyObject_TypeCheck(object, TensorType) ? (Tensor const *)object : NULL;
    if ((capabilities & nk_cap_gpus_k) &&
        (!tensor || (tensor->device.device_type == kDLCPU && !(tensor->capabilities & nk_cap_gpus_k)))) {
        PyErr_SetString(PyExc_ValueError, "workspace on a GPU must be a Tensor its device reaches");
        return 0;
    }
    if (!nk_py_buffer_from_object(object, PyBUF_RECORDS, (capabilities & nk_cap_gpus_k) != 0, &scratch->view,
                                  &backing)) {
        scratch->view.obj = NULL;
        return 0;
    }
    if (!PyBuffer_IsContiguous(&scratch->view, 'C')) {
        PyBuffer_Release(&scratch->view);
        PyErr_SetString(PyExc_ValueError, "workspace must be a writable contiguous buffer");
        return 0;
    }
    scratch->data = scratch->view.buf;
    if ((nk_size_t)scratch->view.len >= needed) return 1;
    PyErr_Format(PyExc_ValueError, "workspace needs at least %zu bytes, got %zd", (size_t)needed, scratch->view.len);
    nk_py_workspace_close(scratch);
    return 0;
}

nk_status_t nk_py_workspace_begin(nk_py_workspace_t *scratch, nk_workspace_t workspace, nk_size_t slots,
                                  nk_capability_t capabilities, nk_stream_t stream) {
    nk_size_t const stride = nk_size_round_up_to_multiple_(workspace.device.fastest_bytes, nk_default_alignment_k);
    scratch->capabilities = capabilities;
    if (!workspace.device.fastest_bytes || !slots) {
        scratch->data = NULL, scratch->slot_bytes = 0;
        return nk_success_k;
    }
    if (!scratch->data) {
        nk_allocator_t policy;
        if (!nk_size_mul_checked_(slots, stride, &scratch->allocated_bytes)) return nk_bad_alloc_k;
        nk_status_t const status = nk_allocator_init_device_best(&policy, capabilities);
        if (status != nk_success_k) return status;
        scratch->allocated = policy.allocate(scratch->allocated_bytes, policy.handle, stream);
        scratch->data = scratch->allocated, scratch->slot_bytes = stride;
        return scratch->allocated ? nk_success_k : nk_bad_alloc_k;
    }
    nk_size_t const padding = (nk_default_alignment_k - (uintptr_t)scratch->data % nk_default_alignment_k) %
                              nk_default_alignment_k;
    nk_size_t const bytes = (nk_size_t)scratch->view.len, usable = bytes > padding ? bytes - padding : 0;
    scratch->data += padding;
    scratch->slot_bytes = slots == 1 ? usable : usable / slots / nk_default_alignment_k * nk_default_alignment_k;
    return nk_success_k;
}

void nk_py_workspace_end(nk_py_workspace_t *scratch, nk_stream_t stream) {
    nk_allocator_t policy;
    // A null stream would wait, so name the default one, `cudaStreamLegacy` or `hipStreamLegacy`
    if (!stream && (scratch->capabilities & nk_cap_gpus_k & (nk_cap_metal_k - 1))) stream = (nk_stream_t)1;
    if (scratch->allocated && nk_allocator_init_device_best(&policy, scratch->capabilities) == nk_success_k)
        policy.free(scratch->allocated, scratch->allocated_bytes, policy.handle, stream);
    scratch->allocated = NULL;
}

void nk_py_workspace_close(nk_py_workspace_t *scratch) { PyBuffer_Release(&scratch->view); }

static PyObject *capability_from_mask(nk_capability_t capabilities) {
    PyObject *bits = PyLong_FromUnsignedLongLong((unsigned long long)capabilities);
    if (!bits) return NULL;
    PyObject *capability = PyObject_CallFunctionObjArgs(capability_type, bits, NULL);
    Py_DECREF(bits);
    return capability;
}

/** Counts what @p count_devices sees, zero rather than an error without its runtime or kernels. */
static PyObject *devices_counted(nk_status_t (*count_devices)(nk_size_t *count)) {
    nk_size_t count = 0;
    nk_status_t const status = count_devices(&count);
    if (status != nk_missing_gpu_k && !check_status(status)) return NULL;
    return PyLong_FromSize_t(status == nk_success_k ? count : 0);
}

/** Reads what @p query reports for the device numbered @p ordinal_object, raising ValueError past
 *  the devices this process sees and returning a negative ordinal on any failure. */
static Py_ssize_t device_queried(nk_status_t (*query)(nk_size_t ordinal, nk_capability_t *capabilities),
                                 PyObject *ordinal_object, nk_capability_t *capabilities) {
    Py_ssize_t const ordinal = PyLong_AsSsize_t(ordinal_object);
    if (ordinal == -1 && PyErr_Occurred()) return -1;
    nk_status_t const status = ordinal < 0 ? nk_missing_gpu_k : query((nk_size_t)ordinal, capabilities);
    if (status == nk_missing_gpu_k) PyErr_Format(PyExc_ValueError, "no device %zd in this process", ordinal);
    else if (check_status(status)) return ordinal;
    return -1;
}

/** What @p query reports for the device numbered @p ordinal_object. */
static PyObject *device_capabilities_reported(nk_status_t (*query)(nk_size_t ordinal, nk_capability_t *capabilities),
                                              PyObject *ordinal_object) {
    nk_capability_t capabilities = 0;
    return device_queried(query, ordinal_object, &capabilities) < 0 ? NULL : capability_from_mask(capabilities);
}

/** What @p query reports, which needs no device. */
static PyObject *capabilities_reported(nk_status_t (*query)(nk_capability_t *capabilities)) {
    nk_capability_t capabilities = 0;
    if (!check_status(query(&capabilities))) return NULL;
    return capability_from_mask(capabilities);
}

static char const doc_configure_thread_cpu[] =                                                       //
    "configure_thread_cpu($module, capabilities, /)\n--\n\n"                                         //
    "Prepare the calling thread for kernels of `capabilities`, like Arm's FPCR or AMX tiles.\n\n"    //
    "The library already asks for AMX tiles for the whole process as it loads; call this on every\n" //
    "thread whose kernels need more.\n\n"                                                            //
    "Args:\n"                                                                                        //
    "  capabilities (Capability): The mask kernels on this thread run with.";

static PyObject *api_configure_thread_cpu(PyObject *self, PyObject *capabilities) {
    nk_unused_(self);
    unsigned long long const bits = PyLong_AsUnsignedLongLong(capabilities);
    if (bits == (unsigned long long)-1 && PyErr_Occurred()) return NULL;
    if (!check_status(nk_configure_thread_cpu((nk_capability_t)bits))) return NULL;
    Py_RETURN_NONE;
}

static char const doc_count_devices_cuda[] =              //
    "count_devices_cuda($module, /)\n--\n\n"              //
    "Count the GPUs of one vendor this process sees.\n\n" //
    "Returns:\n"                                          //
    "  int: Zero without that runtime or without its kernels in this build.";

static char const doc_count_devices_rocm[] =              //
    "count_devices_rocm($module, /)\n--\n\n"              //
    "Count the GPUs of one vendor this process sees.\n\n" //
    "Returns:\n"                                          //
    "  int: Zero without that runtime or without its kernels in this build.";

static char const doc_count_devices_metal[] =             //
    "count_devices_metal($module, /)\n--\n\n"             //
    "Count the GPUs of one vendor this process sees.\n\n" //
    "Returns:\n"                                          //
    "  int: Zero without that runtime or without its kernels in this build.";

static char const doc_capabilities_detected_cuda[] =                                               //
    "capabilities_detected_cuda($module, ordinal, /)\n--\n\n"                                      //
    "Get the capabilities one GPU can execute, from its runtime.\n\n"                              //
    "Args:\n"                                                                                      //
    "  ordinal (int): The device's index, as its vendor's runtime numbers them.\n\n"               //
    "Returns:\n"                                                                                   //
    "  Capability: One flag per capability; GPU bits sit above every member, so they print as a\n" //
    "    number. Raises ValueError past the devices this process sees.";

static char const doc_capabilities_detected_rocm[] =                                               //
    "capabilities_detected_rocm($module, ordinal, /)\n--\n\n"                                      //
    "Get the capabilities one GPU can execute, from its runtime.\n\n"                              //
    "Args:\n"                                                                                      //
    "  ordinal (int): The device's index, as its vendor's runtime numbers them.\n\n"               //
    "Returns:\n"                                                                                   //
    "  Capability: One flag per capability; GPU bits sit above every member, so they print as a\n" //
    "    number. Raises ValueError past the devices this process sees.";

static char const doc_capabilities_detected_metal[] =                                              //
    "capabilities_detected_metal($module, ordinal, /)\n--\n\n"                                     //
    "Get the capabilities one GPU can execute, from its runtime.\n\n"                              //
    "Args:\n"                                                                                      //
    "  ordinal (int): The device's index, as its vendor's runtime numbers them.\n\n"               //
    "Returns:\n"                                                                                   //
    "  Capability: One flag per capability; GPU bits sit above every member, so they print as a\n" //
    "    number. Raises ValueError past the devices this process sees.";

static char const doc_capabilities_compiled_cuda[] =                                 //
    "capabilities_compiled_cuda($module, ordinal, /)\n--\n\n"                        //
    "Get the GPU capabilities this binary holds code for that one GPU runs.\n\n"     //
    "Args:\n"                                                                        //
    "  ordinal (int): The device's index, as its vendor's runtime numbers them.\n\n" //
    "Returns:\n"                                                                     //
    "  Capability: Raises ValueError past the devices this process sees.";

static char const doc_capabilities_compiled_rocm[] =                                 //
    "capabilities_compiled_rocm($module, ordinal, /)\n--\n\n"                        //
    "Get the GPU capabilities this binary holds code for that one GPU runs.\n\n"     //
    "Args:\n"                                                                        //
    "  ordinal (int): The device's index, as its vendor's runtime numbers them.\n\n" //
    "Returns:\n"                                                                     //
    "  Capability: Raises ValueError past the devices this process sees.";

static char const doc_capabilities_compiled_metal[] =                                //
    "capabilities_compiled_metal($module, ordinal, /)\n--\n\n"                       //
    "Get the GPU capabilities this binary holds code for that one GPU runs.\n\n"     //
    "Args:\n"                                                                        //
    "  ordinal (int): The device's index, as its vendor's runtime numbers them.\n\n" //
    "Returns:\n"                                                                     //
    "  Capability: Raises ValueError past the devices this process sees.";

static char const doc_capabilities_enabled_cuda[] =                                                   //
    "capabilities_enabled_cuda($module, ordinal, /)\n--\n\n"                                          //
    "Get the mask one GPU dispatches with: what it executes and this binary holds kernels for.\n\n"   //
    "Pass it as `capabilities=` with a stream of that device, to `stream_synchronize`, and to the\n"  //
    "`copy` methods placing tensors and packs in memory the device reaches. Raises ValueError past\n" //
    "the devices this process sees.";

static char const doc_capabilities_enabled_rocm[] =                                                   //
    "capabilities_enabled_rocm($module, ordinal, /)\n--\n\n"                                          //
    "Get the mask one GPU dispatches with: what it executes and this binary holds kernels for.\n\n"   //
    "Pass it as `capabilities=` with a stream of that device, to `stream_synchronize`, and to the\n"  //
    "`copy` methods placing tensors and packs in memory the device reaches. Raises ValueError past\n" //
    "the devices this process sees.";

static char const doc_capabilities_enabled_metal[] =                                                  //
    "capabilities_enabled_metal($module, ordinal, /)\n--\n\n"                                         //
    "Get the mask one GPU dispatches with: what it executes and this binary holds kernels for.\n\n"   //
    "Pass it as `capabilities=` with a stream of that device, to `stream_synchronize`, and to the\n"  //
    "`copy` methods placing tensors and packs in memory the device reaches. Raises ValueError past\n" //
    "the devices this process sees.";

static PyObject *api_count_devices_cuda(PyObject *self, PyObject *unused) {
    nk_unused_(self), nk_unused_(unused);
    return devices_counted(nk_count_devices_cuda);
}
static PyObject *api_capabilities_detected_cuda(PyObject *self, PyObject *ordinal) {
    nk_unused_(self);
    return device_capabilities_reported(nk_capabilities_detected_cuda, ordinal);
}
static PyObject *api_capabilities_compiled_cuda(PyObject *self, PyObject *ordinal) {
    nk_unused_(self);
    return device_capabilities_reported(nk_capabilities_compiled_cuda, ordinal);
}
static PyObject *api_capabilities_enabled_cuda(PyObject *self, PyObject *ordinal) {
    nk_unused_(self);
    return device_capabilities_reported(nk_capabilities_enabled_cuda, ordinal);
}
static PyObject *api_count_devices_rocm(PyObject *self, PyObject *unused) {
    nk_unused_(self), nk_unused_(unused);
    return devices_counted(nk_count_devices_rocm);
}
static PyObject *api_capabilities_detected_rocm(PyObject *self, PyObject *ordinal) {
    nk_unused_(self);
    return device_capabilities_reported(nk_capabilities_detected_rocm, ordinal);
}
static PyObject *api_capabilities_compiled_rocm(PyObject *self, PyObject *ordinal) {
    nk_unused_(self);
    return device_capabilities_reported(nk_capabilities_compiled_rocm, ordinal);
}
static PyObject *api_capabilities_enabled_rocm(PyObject *self, PyObject *ordinal) {
    nk_unused_(self);
    return device_capabilities_reported(nk_capabilities_enabled_rocm, ordinal);
}
static PyObject *api_count_devices_metal(PyObject *self, PyObject *unused) {
    nk_unused_(self), nk_unused_(unused);
    return devices_counted(nk_count_devices_metal);
}
static PyObject *api_capabilities_detected_metal(PyObject *self, PyObject *ordinal) {
    nk_unused_(self);
    return device_capabilities_reported(nk_capabilities_detected_metal, ordinal);
}
static PyObject *api_capabilities_compiled_metal(PyObject *self, PyObject *ordinal) {
    nk_unused_(self);
    return device_capabilities_reported(nk_capabilities_compiled_metal, ordinal);
}
static PyObject *api_capabilities_enabled_metal(PyObject *self, PyObject *ordinal) {
    nk_unused_(self);
    return device_capabilities_reported(nk_capabilities_enabled_metal, ordinal);
}

static char const doc_stream_synchronize[] =                                             //
    "stream_synchronize($module, /, capabilities, stream=None)\n--\n\n"                  //
    "Wait for everything queued on a stream of the device `capabilities` describes.\n\n" //
    "Args:\n"                                                                            //
    "  capabilities (Capability): A mask like `capabilities_enabled_cuda(0)` reports.\n" //
    "  stream (Stream, optional): The stream, or None for the default one.";

static PyObject *api_stream_synchronize(PyObject *self, PyObject *const *args, Py_ssize_t const positional_count,
                                        PyObject *keywords) {
    nk_unused_(self);
    Py_ssize_t const keywords_count = keywords ? PyTuple_Size(keywords) : 0;
    PyObject *capabilities_object = positional_count > 0 ? args[0] : NULL;
    PyObject *stream_object = positional_count > 1 ? args[1] : NULL;
    int accepted = positional_count <= 2;
    for (Py_ssize_t index = 0; accepted && index < keywords_count; ++index) {
        PyObject *const key = PyTuple_GetItem(keywords, index);
        PyObject **const slot = PyUnicode_CompareWithASCIIString(key, "capabilities") == 0 ? &capabilities_object
                                : PyUnicode_CompareWithASCIIString(key, "stream") == 0     ? &stream_object
                                                                                           : NULL;
        accepted = slot && !*slot;
        if (accepted) *slot = args[positional_count + index];
    }
    if (!accepted || !capabilities_object) {
        PyErr_SetString(PyExc_TypeError, "stream_synchronize() takes `capabilities` and an optional `stream`");
        return NULL;
    }
    unsigned long long const bits = PyLong_AsUnsignedLongLong(capabilities_object);
    if (bits == (unsigned long long)-1 && PyErr_Occurred()) return NULL;
    nk_stream_or_threads_t stream = {NULL, 0};
    if (stream_object && !parse_stream(stream_object, &stream)) return NULL;
    if (!settle_stream((nk_capability_t)bits, &stream)) return NULL;
    nk_status_t status;
    Py_BEGIN_ALLOW_THREADS;
    status = nk_stream_synchronize_best((nk_capability_t)bits, stream.handle);
    Py_END_ALLOW_THREADS;
    if (!check_status(status)) return NULL;
    Py_RETURN_NONE;
}

static char const doc_Stream[] =                                                                       //
    "A stream on one device, for every `stream=`: one this object opens and frees once its work is\n"  //
    "done, or one it adopts, which stays its owner's. One of the CPU holds only a thread count, and\n" //
    "without a stream a CPU call runs on the calling thread alone, and a GPU call on its default\n"    //
    "stream. A CPU stream for a GPU call, or a GPU stream for a CPU one, raises BufferError.\n\n"      //
    "The thread count never changes the bytes of a result. `maxsim_packed`, `haversines_packed`,\n"    //
    "`vincentys_packed`, `sum`, `norm` and `cast` run on one thread whatever it is.";

static char const doc_Stream_cpu[] =                                                              //
    "cpu($type, threads=0, /)\n--\n\n"                                                            //
    "Share CPU calls between threads, the calling one included, as their `stream=`.\n\n"          //
    "Args:\n"                                                                                     //
    "  threads (int): How many, where 0 is every core this process's affinity mask allows now.\n" //
    "    A negative count raises ValueError.";

static char const doc_Stream_cuda[] =                                                       //
    "cuda($type, ordinal, /)\n--\n\n"                                                       //
    "Open a stream on one device of this vendor, raising ValueError past the last one.\n\n" //
    "Args:\n"                                                                               //
    "  ordinal (int): The device's index, as its vendor's runtime numbers them.";

static char const doc_Stream_rocm[] =                                                       //
    "rocm($type, ordinal, /)\n--\n\n"                                                       //
    "Open a stream on one device of this vendor, raising ValueError past the last one.\n\n" //
    "Args:\n"                                                                               //
    "  ordinal (int): The device's index, as its vendor's runtime numbers them.";

static char const doc_Stream_metal[] =                                                      //
    "metal($type, ordinal, /)\n--\n\n"                                                      //
    "Open a stream on one device of this vendor, raising ValueError past the last one.\n\n" //
    "Args:\n"                                                                               //
    "  ordinal (int): The device's index, as its vendor's runtime numbers them.";

static char const doc_Stream_adopt_cuda[] =                                                         //
    "adopt_cuda($type, ordinal, handle, /)\n--\n\n"                                                 //
    "Wrap a stream another library made, which stays its owner's and must outlive this object.\n\n" //
    "Raises ValueError past the last device of this vendor.\n\n"                                    //
    "Args:\n"                                                                                       //
    "  ordinal (int): The device the stream belongs to, as its vendor's runtime numbers them.\n"    //
    "  handle (int): The `cudaStream_t`, `hipStream_t` or `id<MTLCommandQueue>` pointer, where 0\n" //
    "    is the vendor's default stream.\n\n"                                                       //
    "Example:\n"                                                                                    //
    "  >>> nk.Stream.adopt_cuda(0, torch.cuda.current_stream().cuda_stream)";

static char const doc_Stream_adopt_rocm[] =                                                         //
    "adopt_rocm($type, ordinal, handle, /)\n--\n\n"                                                 //
    "Wrap a stream another library made, which stays its owner's and must outlive this object.\n\n" //
    "Raises ValueError past the last device of this vendor.\n\n"                                    //
    "Args:\n"                                                                                       //
    "  ordinal (int): The device the stream belongs to, as its vendor's runtime numbers them.\n"    //
    "  handle (int): The `cudaStream_t`, `hipStream_t` or `id<MTLCommandQueue>` pointer, where 0\n" //
    "    is the vendor's default stream.\n\n"                                                       //
    "Example:\n"                                                                                    //
    "  >>> nk.Stream.adopt_cuda(0, torch.cuda.current_stream().cuda_stream)";

static char const doc_Stream_adopt_metal[] =                                                        //
    "adopt_metal($type, ordinal, handle, /)\n--\n\n"                                                //
    "Wrap a stream another library made, which stays its owner's and must outlive this object.\n\n" //
    "Raises ValueError past the last device of this vendor.\n\n"                                    //
    "Args:\n"                                                                                       //
    "  ordinal (int): The device the stream belongs to, as its vendor's runtime numbers them.\n"    //
    "  handle (int): The `cudaStream_t`, `hipStream_t` or `id<MTLCommandQueue>` pointer, where 0\n" //
    "    is the vendor's default stream.\n\n"                                                       //
    "Example:\n"                                                                                    //
    "  >>> nk.Stream.adopt_cuda(0, torch.cuda.current_stream().cuda_stream)";

/** A @c numkong.Stream over @p handle , which a null @p release leaves to its owner. */
static PyObject *stream_new(PyObject *type, nk_capability_t capability, Py_ssize_t ordinal, nk_stream_t handle,
                            void (*release)(nk_stream_t stream)) {
    Stream *const stream = PyObject_New(Stream, (PyTypeObject *)type);
    if (!stream) {
        if (release) release(handle);
        return NULL;
    }
    stream->capabilities = capability, stream->handle = handle, stream->threads = 0;
    stream->free = release, stream->ordinal = (int32_t)ordinal;
    return (PyObject *)stream;
}

/** A @c numkong.Stream @p init opens on the device numbered @p ordinal_object. */
static PyObject *stream_owned(PyObject *type, PyObject *ordinal_object, nk_capability_t capability,
                              nk_status_t (*init)(nk_size_t ordinal, nk_stream_t *stream),
                              void (*release)(nk_stream_t stream)) {
    nk_stream_t handle = NULL;
    Py_ssize_t const ordinal = PyLong_AsSsize_t(ordinal_object);
    if (ordinal == -1 && PyErr_Occurred()) return NULL;
    nk_status_t const status = ordinal < 0 ? nk_missing_gpu_k : init((nk_size_t)ordinal, &handle);
    if (status == nk_missing_gpu_k) return PyErr_Format(PyExc_ValueError, "no device %zd in this process", ordinal);
    if (!check_status(status)) return NULL;
    return stream_new(type, capability, ordinal, handle, release);
}

/** A @c numkong.Stream over the handle @p args name after the ordinal of its device. */
static PyObject *stream_adopted(PyObject *type, PyObject *const *args, Py_ssize_t nargs, nk_capability_t capability,
                                nk_status_t (*query)(nk_size_t ordinal, nk_capability_t *capabilities)) {
    if (nargs != 2) return PyErr_Format(PyExc_TypeError, "expected an ordinal and a handle, got %zd arguments", nargs);
    nk_stream_t handle = PyLong_AsVoidPtr(args[1]);
    if (PyErr_Occurred()) return NULL;
    // CUDA and ROCm name their default stream 1 too, which no verb takes for a missing `stream=`
    if (!handle && capability != nk_cap_metal_k) handle = (nk_stream_t)1;
    nk_capability_t capabilities = 0;
    Py_ssize_t const ordinal = device_queried(query, args[0], &capabilities);
    return ordinal < 0 ? NULL : stream_new(type, capability, ordinal, handle, NULL);
}

static PyObject *Stream_cpu(PyObject *type, PyObject *const *args, Py_ssize_t nargs) {
    nk_size_t threads = 0;
    if (nargs > 1) return PyErr_Format(PyExc_TypeError, "expected at most a thread count, got %zd arguments", nargs);
    if (nargs && !parse_count_keyword(args[0], &threads)) return NULL;
    PyObject *const stream = stream_new(type, nk_cap_cpus_k, 0, NULL, NULL);
    if (stream) ((Stream *)stream)->threads = threads ? threads : nk_parallel_concurrency();
    return stream;
}

static PyObject *Stream_cuda(PyObject *type, PyObject *ordinal) {
    return stream_owned(type, ordinal, nk_cap_cuda_k, nk_stream_init_cuda, nk_stream_free_cuda);
}
static PyObject *Stream_rocm(PyObject *type, PyObject *ordinal) {
    return stream_owned(type, ordinal, nk_cap_rocm_k, nk_stream_init_rocm, nk_stream_free_rocm);
}
static PyObject *Stream_metal(PyObject *type, PyObject *ordinal) {
    return stream_owned(type, ordinal, nk_cap_metal_k, nk_stream_init_metal, nk_stream_free_metal);
}

static PyObject *Stream_adopt_cuda(PyObject *type, PyObject *const *args, Py_ssize_t nargs) {
    return stream_adopted(type, args, nargs, nk_cap_cuda_k, nk_capabilities_enabled_cuda);
}
static PyObject *Stream_adopt_rocm(PyObject *type, PyObject *const *args, Py_ssize_t nargs) {
    return stream_adopted(type, args, nargs, nk_cap_rocm_k, nk_capabilities_enabled_rocm);
}
static PyObject *Stream_adopt_metal(PyObject *type, PyObject *const *args, Py_ssize_t nargs) {
    return stream_adopted(type, args, nargs, nk_cap_metal_k, nk_capabilities_enabled_metal);
}

static void Stream_dealloc(PyObject *self) {
    Stream *const stream = (Stream *)self;
    PyTypeObject *const type = Py_TYPE(self);
    if (stream->free) {
        Py_BEGIN_ALLOW_THREADS;
        stream->free(stream->handle);
        Py_END_ALLOW_THREADS;
    }
    PyObject_Free(self);
    Py_DECREF(type);
}

static PyMethodDef Stream_methods[] = {
    {"cpu", (PyCFunction)Stream_cpu, METH_CLASS | METH_FASTCALL, doc_Stream_cpu},
    {"cuda", Stream_cuda, METH_CLASS | METH_O, doc_Stream_cuda},
    {"rocm", Stream_rocm, METH_CLASS | METH_O, doc_Stream_rocm},
    {"metal", Stream_metal, METH_CLASS | METH_O, doc_Stream_metal},
    {"adopt_cuda", (PyCFunction)Stream_adopt_cuda, METH_CLASS | METH_FASTCALL, doc_Stream_adopt_cuda},
    {"adopt_rocm", (PyCFunction)Stream_adopt_rocm, METH_CLASS | METH_FASTCALL, doc_Stream_adopt_rocm},
    {"adopt_metal", (PyCFunction)Stream_adopt_metal, METH_CLASS | METH_FASTCALL, doc_Stream_adopt_metal},
    {NULL, NULL, 0, NULL},
};

static PyType_Slot Stream_slots[] = {
    {Py_tp_doc, (void *)doc_Stream},
    {Py_tp_methods, Stream_methods},
    {Py_tp_dealloc, (void *)Stream_dealloc},
    {0, NULL},
};

static PyType_Spec Stream_spec = {
    .name = "numkong.Stream",
    .basicsize = sizeof(Stream),
    .flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_IMMUTABLETYPE | Py_TPFLAGS_DISALLOW_INSTANTIATION,
    .slots = Stream_slots,
};

static PyMethodDef nk_methods[] = {
    // NumPy and SciPy compatible interfaces for dense vector representations. Each function can
    // compute distances between:
    //  - A pair of vectors
    //  - A batch of vector pairs (two matrices of identical shape)
    //  - A matrix of vectors and a single vector
    {"euclidean", (PyCFunction)api_euclidean, METH_FASTCALL | METH_KEYWORDS, doc_euclidean},
    {"sqeuclidean", (PyCFunction)api_sqeuclidean, METH_FASTCALL | METH_KEYWORDS, doc_sqeuclidean},
    {"kullbackleibler", (PyCFunction)api_kullbackleibler, METH_FASTCALL | METH_KEYWORDS, doc_kullbackleibler},
    {"jensenshannon", (PyCFunction)api_jensenshannon, METH_FASTCALL | METH_KEYWORDS, doc_jensenshannon},
    {"angular", (PyCFunction)api_angular, METH_FASTCALL | METH_KEYWORDS, doc_angular},
    {"dot", (PyCFunction)api_dot, METH_FASTCALL | METH_KEYWORDS, doc_dot},
    {"vdot", (PyCFunction)api_vdot, METH_FASTCALL | METH_KEYWORDS, doc_vdot},
    {"hamming", (PyCFunction)api_hamming, METH_FASTCALL | METH_KEYWORDS, doc_hamming},
    {"jaccard", (PyCFunction)api_jaccard, METH_FASTCALL | METH_KEYWORDS, doc_jaccard},

    // Conventional `cdist` interface for pairwise distances
    {"cdist", (PyCFunction)api_cdist, METH_FASTCALL | METH_KEYWORDS, doc_cdist},

    // Exposing underlying API for USearch `CompiledMetric`
    {"pointer_to_euclidean", (PyCFunction)api_euclidean_pointer, METH_O, doc_euclidean_pointer},
    {"pointer_to_sqeuclidean", (PyCFunction)api_sqeuclidean_pointer, METH_O, doc_sqeuclidean_pointer},
    {"pointer_to_angular", (PyCFunction)api_angular_pointer, METH_O, doc_angular_pointer},
    {"pointer_to_dot", (PyCFunction)api_dot_pointer, METH_O, doc_dot_pointer},
    {"pointer_to_vdot", (PyCFunction)api_vdot_pointer, METH_O, doc_vdot_pointer},
    {"pointer_to_kullbackleibler", (PyCFunction)api_kullbackleibler_pointer, METH_O, doc_kullbackleibler_pointer},
    {"pointer_to_jensenshannon", (PyCFunction)api_jensenshannon_pointer, METH_O, doc_jensenshannon_pointer},

    // Set operations
    {"sparse_intersect", (PyCFunction)api_sparse_intersect, METH_FASTCALL | METH_KEYWORDS, doc_sparse_intersect},
    {"sparse_dot", (PyCFunction)api_sparse_dot, METH_FASTCALL | METH_KEYWORDS, doc_sparse_dot},

    // Symmetric pairwise operations
    {"dots_symmetric", (PyCFunction)api_dots_symmetric, METH_FASTCALL | METH_KEYWORDS, doc_dots_symmetric},
    {"hammings_symmetric", (PyCFunction)api_hammings_symmetric, METH_FASTCALL | METH_KEYWORDS, doc_hammings_symmetric},
    {"jaccards_symmetric", (PyCFunction)api_jaccards_symmetric, METH_FASTCALL | METH_KEYWORDS, doc_jaccards_symmetric},
    {"angulars_symmetric", (PyCFunction)api_angulars_symmetric, METH_FASTCALL | METH_KEYWORDS, doc_angulars_symmetric},
    {"euclideans_symmetric", (PyCFunction)api_euclideans_symmetric, METH_FASTCALL | METH_KEYWORDS,
     doc_euclideans_symmetric},
    {"dots_symmetric_workspace", (PyCFunction)api_dots_symmetric_workspace, METH_FASTCALL | METH_KEYWORDS,
     doc_dots_symmetric_workspace},
    {"angulars_symmetric_workspace", (PyCFunction)api_angulars_symmetric_workspace, METH_FASTCALL | METH_KEYWORDS,
     doc_angulars_symmetric_workspace},
    {"euclideans_symmetric_workspace", (PyCFunction)api_euclideans_symmetric_workspace, METH_FASTCALL | METH_KEYWORDS,
     doc_euclideans_symmetric_workspace},
    {"hammings_symmetric_workspace", (PyCFunction)api_hammings_symmetric_workspace, METH_FASTCALL | METH_KEYWORDS,
     doc_hammings_symmetric_workspace},
    {"jaccards_symmetric_workspace", (PyCFunction)api_jaccards_symmetric_workspace, METH_FASTCALL | METH_KEYWORDS,
     doc_jaccards_symmetric_workspace},

    // Curved spaces
    {"bilinear", (PyCFunction)api_bilinear, METH_FASTCALL | METH_KEYWORDS, doc_bilinear},
    {"mahalanobis", (PyCFunction)api_mahalanobis, METH_FASTCALL | METH_KEYWORDS, doc_mahalanobis},

    // Many-to-many geospatial distances, over packed points on the Earth
    {"sqeuclideans3d", (PyCFunction)api_sqeuclideans3d, METH_FASTCALL | METH_KEYWORDS, doc_sqeuclideans3d},
    {"haversines_packed", (PyCFunction)api_haversines_packed, METH_FASTCALL | METH_KEYWORDS, doc_haversines_packed},
    {"vincentys_packed", (PyCFunction)api_vincentys_packed, METH_FASTCALL | METH_KEYWORDS, doc_vincentys_packed},

    // Tensor constructors
    {"from_pointer", (PyCFunction)api_from_pointer, METH_FASTCALL | METH_KEYWORDS, doc_from_pointer},
    {"from_dlpack", (PyCFunction)api_from_dlpack, METH_O, doc_from_dlpack},
    {"empty", (PyCFunction)api_empty, METH_FASTCALL | METH_KEYWORDS, doc_empty},
    {"zeros", (PyCFunction)api_zeros, METH_FASTCALL | METH_KEYWORDS, doc_zeros},
    {"ones", (PyCFunction)api_ones, METH_FASTCALL | METH_KEYWORDS, doc_ones},
    {"full", (PyCFunction)api_full, METH_FASTCALL | METH_KEYWORDS, doc_full},
    {"iota", (PyCFunction)api_iota, METH_FASTCALL | METH_KEYWORDS, doc_iota},
    {"diagonal", (PyCFunction)api_diagonal, METH_FASTCALL | METH_KEYWORDS, doc_diagonal},
    {"hash", (PyCFunction)api_hash, METH_FASTCALL | METH_KEYWORDS, doc_hash},
    {"cast", (PyCFunction)api_cast, METH_FASTCALL | METH_KEYWORDS, doc_cast},

    // Tensor reductions
    {"moments", (PyCFunction)api_moments, METH_FASTCALL | METH_KEYWORDS, doc_reduce_moments},
    {"minmax", (PyCFunction)api_minmax, METH_FASTCALL | METH_KEYWORDS, doc_reduce_minmax},
    {"rmsnorm", (PyCFunction)api_rmsnorm, METH_FASTCALL | METH_KEYWORDS, doc_rmsnorm},
    {"rmscast", (PyCFunction)api_rmscast, METH_FASTCALL | METH_KEYWORDS, doc_rmscast},
    {"sum", (PyCFunction)api_sum, METH_FASTCALL | METH_KEYWORDS, doc_reduce_sum},
    {"norm", (PyCFunction)api_norm, METH_FASTCALL | METH_KEYWORDS, doc_reduce_norm},
    {"min", (PyCFunction)api_min, METH_FASTCALL | METH_KEYWORDS, doc_reduce_min},
    {"max", (PyCFunction)api_max, METH_FASTCALL | METH_KEYWORDS, doc_reduce_max},
    {"argmin", (PyCFunction)api_argmin, METH_FASTCALL | METH_KEYWORDS, doc_reduce_argmin},
    {"argmax", (PyCFunction)api_argmax, METH_FASTCALL | METH_KEYWORDS, doc_reduce_argmax},

    // Vectorized operations
    {"fma", (PyCFunction)api_fma, METH_FASTCALL | METH_KEYWORDS, doc_fma},
    {"blend", (PyCFunction)api_blend, METH_FASTCALL | METH_KEYWORDS, doc_blend},
    {"scale", (PyCFunction)api_scale, METH_FASTCALL | METH_KEYWORDS, doc_scale},
    {"swiglu", (PyCFunction)api_swiglu, METH_FASTCALL | METH_KEYWORDS, doc_swiglu},
    {"swiglu_gradients", (PyCFunction)api_swiglu_gradients, METH_FASTCALL | METH_KEYWORDS, doc_swiglu_gradients},
    {"rmsnorm_gradients", (PyCFunction)api_rmsnorm_gradients, METH_FASTCALL | METH_KEYWORDS, doc_rmsnorm_gradients},
    {"crossentropy", (PyCFunction)api_crossentropy, METH_FASTCALL | METH_KEYWORDS, doc_crossentropy},
    {"crossentropy_gradients", (PyCFunction)api_crossentropy_gradients, METH_FASTCALL | METH_KEYWORDS,
     doc_crossentropy_gradients},
    {"add", (PyCFunction)api_add, METH_FASTCALL | METH_KEYWORDS, doc_add},
    {"multiply", (PyCFunction)api_multiply, METH_FASTCALL | METH_KEYWORDS, doc_multiply},

    // Block-scaled, OCP MX family + NVIDIA NVFP4, encode / decode / transcode, allocation-free as
    // the caller sizes element/scale buffers with the size helpers.

    // Element-wise trigonometric functions
    {"sin", (PyCFunction)api_sin, METH_FASTCALL | METH_KEYWORDS, doc_sin},
    {"cos", (PyCFunction)api_cos, METH_FASTCALL | METH_KEYWORDS, doc_cos},
    {"atan", (PyCFunction)api_atan, METH_FASTCALL | METH_KEYWORDS, doc_atan},

    // Many-to-many shape distances over packed point clouds
    {"rmsds_packed", (PyCFunction)api_rmsds_packed, METH_FASTCALL | METH_KEYWORDS, doc_rmsds_packed},
    {"hausdorffs_packed", (PyCFunction)api_hausdorffs_packed, METH_FASTCALL | METH_KEYWORDS, doc_hausdorffs_packed},
    {"chamfers_packed", (PyCFunction)api_chamfers_packed, METH_FASTCALL | METH_KEYWORDS, doc_chamfers_packed},
    {"alignment", (PyCFunction)api_alignment, METH_FASTCALL | METH_KEYWORDS, doc_alignment},
    {"warping", (PyCFunction)api_warping, METH_FASTCALL | METH_KEYWORDS, doc_warping},
    {"superposition", (PyCFunction)api_superposition, METH_FASTCALL | METH_KEYWORDS, doc_superposition},
    {"alignment_workspace", (PyCFunction)api_alignment_workspace, METH_FASTCALL | METH_KEYWORDS,
     doc_alignment_workspace},
    {"wassersteinprocrustes_packed", (PyCFunction)api_wassersteinprocrustes_packed, METH_FASTCALL | METH_KEYWORDS,
     doc_wassersteinprocrustes_packed},
    {"gromovwassersteins_packed", (PyCFunction)api_gromovwassersteins_packed, METH_FASTCALL | METH_KEYWORDS,
     doc_gromovwassersteins_packed},
    {"warpingprocrustes_packed", (PyCFunction)api_warpingprocrustes_packed, METH_FASTCALL | METH_KEYWORDS,
     doc_warpingprocrustes_packed},
    {"chamfers_packed_workspace", (PyCFunction)api_chamfers_packed_workspace, METH_FASTCALL | METH_KEYWORDS,
     doc_chamfers_packed_workspace},
    {"wassersteinprocrustes_packed_workspace", (PyCFunction)api_wassersteinprocrustes_packed_workspace,
     METH_FASTCALL | METH_KEYWORDS, doc_wassersteinprocrustes_packed_workspace},
    {"gromovwassersteins_packed_workspace", (PyCFunction)api_gromovwassersteins_packed_workspace,
     METH_FASTCALL | METH_KEYWORDS, doc_gromovwassersteins_packed_workspace},
    {"warpingprocrustes_packed_workspace", (PyCFunction)api_warpingprocrustes_packed_workspace,
     METH_FASTCALL | METH_KEYWORDS, doc_warpingprocrustes_packed_workspace},

    // Matrix multiplication with pre-packed matrices
    {"dots_packed", (PyCFunction)api_dots_packed, METH_FASTCALL | METH_KEYWORDS, doc_dots_packed},
    {"dots_packed_gradients", (PyCFunction)api_dots_packed_gradients, METH_FASTCALL | METH_KEYWORDS,
     doc_dots_packed_gradients},
    {"dots_packed_gradients_workspace", (PyCFunction)api_dots_packed_gradients_workspace, METH_FASTCALL | METH_KEYWORDS,
     doc_dots_packed_gradients_workspace},
    {"hammings_packed", (PyCFunction)api_hammings_packed, METH_FASTCALL | METH_KEYWORDS, doc_hammings_packed},
    {"jaccards_packed", (PyCFunction)api_jaccards_packed, METH_FASTCALL | METH_KEYWORDS, doc_jaccards_packed},
    {"angulars_packed", (PyCFunction)api_angulars_packed, METH_FASTCALL | METH_KEYWORDS, doc_angulars_packed},
    {"euclideans_packed", (PyCFunction)api_euclideans_packed, METH_FASTCALL | METH_KEYWORDS, doc_euclideans_packed},
    {"dots_packed_workspace", (PyCFunction)api_dots_packed_workspace, METH_FASTCALL | METH_KEYWORDS,
     doc_dots_packed_workspace},
    {"angulars_packed_workspace", (PyCFunction)api_angulars_packed_workspace, METH_FASTCALL | METH_KEYWORDS,
     doc_angulars_packed_workspace},
    {"euclideans_packed_workspace", (PyCFunction)api_euclideans_packed_workspace, METH_FASTCALL | METH_KEYWORDS,
     doc_euclideans_packed_workspace},
    {"hammings_packed_workspace", (PyCFunction)api_hammings_packed_workspace, METH_FASTCALL | METH_KEYWORDS,
     doc_hammings_packed_workspace},
    {"jaccards_packed_workspace", (PyCFunction)api_jaccards_packed_workspace, METH_FASTCALL | METH_KEYWORDS,
     doc_jaccards_packed_workspace},

    // MaxSim (ColBERT late-interaction)
    {"maxsim_packed", (PyCFunction)api_maxsim_packed, METH_FASTCALL | METH_KEYWORDS, doc_maxsim_packed},
    {"attention_packed", (PyCFunction)api_attention_packed, METH_FASTCALL | METH_KEYWORDS, doc_attention_packed},
    {"attention_packed_gradients", (PyCFunction)api_attention_packed_gradients, METH_FASTCALL | METH_KEYWORDS,
     doc_attention_packed_gradients},
    {"attention_packed_workspace", (PyCFunction)api_attention_packed_workspace, METH_FASTCALL | METH_KEYWORDS,
     doc_attention_packed_workspace},
    {"attention_packed_gradients_workspace", (PyCFunction)api_attention_packed_gradients_workspace,
     METH_FASTCALL | METH_KEYWORDS, doc_attention_packed_gradients_workspace},
    {"attention_rope", (PyCFunction)api_attention_rope, METH_FASTCALL | METH_KEYWORDS, doc_attention_rope},

    // Capabilities of the CPU and each GPU, which take a device ordinal, and the stream join
    {"configure_thread_cpu", api_configure_thread_cpu, METH_O, doc_configure_thread_cpu},
    {"count_devices_cuda", api_count_devices_cuda, METH_NOARGS, doc_count_devices_cuda},
    {"capabilities_detected_cuda", api_capabilities_detected_cuda, METH_O, doc_capabilities_detected_cuda},
    {"capabilities_compiled_cuda", api_capabilities_compiled_cuda, METH_O, doc_capabilities_compiled_cuda},
    {"capabilities_enabled_cuda", api_capabilities_enabled_cuda, METH_O, doc_capabilities_enabled_cuda},
    {"count_devices_rocm", api_count_devices_rocm, METH_NOARGS, doc_count_devices_rocm},
    {"capabilities_detected_rocm", api_capabilities_detected_rocm, METH_O, doc_capabilities_detected_rocm},
    {"capabilities_compiled_rocm", api_capabilities_compiled_rocm, METH_O, doc_capabilities_compiled_rocm},
    {"capabilities_enabled_rocm", api_capabilities_enabled_rocm, METH_O, doc_capabilities_enabled_rocm},
    {"count_devices_metal", api_count_devices_metal, METH_NOARGS, doc_count_devices_metal},
    {"capabilities_detected_metal", api_capabilities_detected_metal, METH_O, doc_capabilities_detected_metal},
    {"capabilities_compiled_metal", api_capabilities_compiled_metal, METH_O, doc_capabilities_compiled_metal},
    {"capabilities_enabled_metal", api_capabilities_enabled_metal, METH_O, doc_capabilities_enabled_metal},
    {"stream_synchronize", (PyCFunction)api_stream_synchronize, METH_FASTCALL | METH_KEYWORDS, doc_stream_synchronize},

    // Sentinel
    {NULL, NULL, 0, NULL}};

/** Module teardown hook: release the recycled Tensor-view headers. */
static void nk_module_free(void *unused) {
    nk_unused_(unused);
    nk_tensor_view_freelist_clear();
}

static char const doc_module[] =                                                                          //
    "Portable mixed-precision BLAS-like vector math library for x86 and Arm.\n"                           //
    "\n"                                                                                                  //
    "Performance Recommendations:\n"                                                                      //
    " - Avoid converting to NumPy arrays. NumKong works with any tensor implementation\n"                 //
    "   compatible with the Python buffer protocol, including PyTorch and TensorFlow.\n"                  //
    " - In low-latency environments, provide the output array with the `out=` parameter\n"                //
    "   to avoid expensive memory allocations on the hot path.\n"                                         //
    " - When the application allows, prefer low-precision numeric types.\n"                               //
    "   Whenever possible, use 'bf16' and 'f16' over 'f32'. Consider quantizing to 'i8'\n"                //
    "   and 'u8' for highest hardware compatibility and performance.\n"                                   //
    " - If you only need relative proximity rather than absolute distance, prefer simpler\n"              //
    "   kernels such as squared Euclidean distance over Euclidean distance.\n"                            //
    " - Use row-major contiguous matrix representations. Strides between rows do not have\n"              //
    "   a significant impact on performance, but most HPC packages explicitly ban\n"                      //
    "   non-contiguous rows where nearby cells within a row have multi-byte gaps.\n"                      //
    " - The CPython runtime has noticeable overhead for function calls, so consider batching\n"           //
    "   kernel invocations. Many kernels compute 1-to-1 distances between vectors, as well as\n"          //
    "   1-to-N and N-to-N distances between batches of vectors packed into matrices.\n"                   //
    "\n"                                                                                                  //
    "Dispatch:\n"                                                                                         //
    " - Kernel-running functions take `capabilities=`, a `Capability` mask defaulting to\n"               //
    "   `capabilities_enabled_cpu`, which a packed operand must have been packed with.\n"                 //
    " - They also take `stream=`, a `Stream` to queue on a GPU or share a CPU call between threads.\n"    //
    " - CUDA and ROCm tensors from `from_dlpack` run `DotsPackedMatrix` and the dots, angulars and\n"     //
    "   euclideans `_packed` and `_symmetric` functions with `capabilities_enabled_cuda(ordinal)`\n"      //
    "   of their device, into an `out=` on the same device. Functions without GPU kernels refuse them.\n" //
    "\n"                                                                                                  //
    "Example:\n"                                                                                          //
    "  >>> import numkong\n"                                                                              //
    "  >>> numkong.euclidean(a, b)\n"                                                                     //
    "\n"                                                                                                  //
    "Mixed-precision 1-to-N example with numeric types missing in NumPy, but present in PyTorch:\n"       //
    "  >>> import numkong\n"                                                                              //
    "  >>> import torch\n"                                                                                //
    "  >>> a = torch.randn(1536, dtype=torch.bfloat16)\n"                                                 //
    "  >>> b = torch.randn((100, 1536), dtype=torch.bfloat16)\n"                                          //
    "  >>> c = torch.zeros(100, dtype=torch.float32)\n"                                                   //
    "  >>> numkong.euclidean(a, b, dtype='bfloat16', out=c)\n";

static PyModuleDef nk_module = {
    PyModuleDef_HEAD_INIT, .m_name = "numkong",     .m_doc = doc_module,
    .m_size = -1,          .m_methods = nk_methods, .m_free = nk_module_free,
};

static char const doc_Capability[] =                                                                      //
    "CPU SIMD capabilities, one bit each, as the `capabilities_*` functions report and set them.\n\n"     //
    "As `capabilities=` a mask bounds what a call may run, every CPU one by default. A GPU mask runs\n"   //
    "it on that GPU, which needs `out=` there, and raises BufferError in a function without GPU\n"        //
    "kernels. Dots, attention and MaxSim packs have a layout per tier, so packing them and the\n"         //
    "functions over them raise MissingKernelError for a mask selecting another pack kernel than the\n"    //
    "pack's device does.\n\n"                                                                             //
    "Three masks describe this CPU:\n"                                                                    //
    " - `capabilities_detected_cpu`: What it can execute, whether or not its kernels were compiled in.\n" //
    " - `capabilities_compiled_cpu`: What this binary holds kernels for, whether or not it runs them.\n"  //
    " - `capabilities_enabled_cpu`: What kernels run within, both of the above, settled at load.";

static char const doc_MemoryKind[] = //
    "The memory a copy or a new Tensor takes for a GPU mask, or the heap for a CPU one.";

/** What each @c Capability member means. */
static struct {
    char const *name, *doc;
} const capability_docs[] = {
    {"SERIAL", "Serial code without SIMD, available on every CPU."},
    {"NEON", "Arm NEON, the AArch64 Advanced SIMD baseline."},
    {"NEONHALF", "NEON with half-precision arithmetic, FEAT_FP16."},
    {"NEONBFDOT", "NEON with BFloat16 dot products, FEAT_BF16."},
    {"NEONFHM", "NEON with half-precision multiply-accumulate into single precision, FEAT_FHM."},
    {"NEONSDOT", "NEON with 8-bit integer dot products, FEAT_DotProd."},
    {"NEONFP8", "NEON with FP8 dot products, FEAT_FP8DOT4."},
    {"SVE", "Arm Scalable Vector Extension."},
    {"SVEHALF", "SVE with half-precision arithmetic."},
    {"SVESDOT", "SVE with 8-bit integer matrix multiplies, FEAT_I8MM."},
    {"SVEBFDOT", "SVE with BFloat16 dot products."},
    {"SVE2", "Arm SVE2."},
    {"SME", "Arm Scalable Matrix Extension."},
    {"SMEF64", "SME with double-precision outer products, FEAT_SME_F64F64."},
    {"SMEBI32", "SME with binary outer products into 32-bit integers, SME_BI32I32."},
    {"HASWELL", "x86 AVX2, FMA, F16C, BMI1 and BMI2, as on Intel Haswell."},
    {"ALDER", "`HASWELL` plus AVX-VNNI, as on Intel Alder Lake."},
    {"SIERRA", "`ALDER` plus AVX-VNNI-INT8, as on Intel Sierra Forest."},
    {"SKYLAKE", "`HASWELL` plus AVX-512 F, DQ, BW and VL, as on Intel Skylake-X."},
    {"ICELAKE", "`SKYLAKE` plus AVX-512 VNNI, IFMA, BITALG, VBMI, VBMI2 and VPOPCNTDQ, as on Ice Lake."},
    {"GENOA", "`SKYLAKE` plus AVX-512 BF16 and VNNI, as on AMD Genoa."},
    {"TURIN", "`GENOA` plus AVX-512 VBMI2 and VP2INTERSECT, as on AMD Turin."},
    {"SAPPHIRE", "`SKYLAKE` plus AVX-512 FP16, as on Intel Sapphire Rapids."},
    {"DIAMOND", "`SAPPHIRE` plus AVX10.2, as on Intel Diamond Rapids."},
    {"SAPPHIREAMX", "`SAPPHIRE` and `GENOA` plus AMX tiles with BF16 and INT8, as on Intel Sapphire Rapids."},
    {"GRANITEAMX", "`SAPPHIREAMX` plus AMX-FP16, as on Intel Granite Rapids."},
    {"DIAMONDAMX", "`SAPPHIREAMX` plus AMX-FP8 and AMX-AVX512, as on Intel Diamond Rapids."},
    {"RVV", "RISC-V Vector extension."},
    {"RVVBF16", "RVV with BFloat16 widening multiply-accumulate, Zvfbfwma."},
    {"RVVHALF", "RVV with half-precision arithmetic, Zvfh."},
    {"RVVBB", "RVV with basic bit manipulation, Zvbb."},
    {"V128", "WebAssembly 128-bit SIMD."},
    {"V128RELAXED", "WebAssembly Relaxed SIMD."},
    {"POWERVSX", "IBM Power VSX at ISA 3.0, as on POWER9."},
    {"LOONGSONASX", "LoongArch LASX 256-bit SIMD."},
    {"POWERMMA", "IBM Power VSX plus the ISA 3.1 Matrix-Multiply Assist, as on POWER10."},
};

/** Sets the @c __doc__ of @p object , or of its @p member unless NULL; 0 raises. */
static int enum_document(PyObject *object, char const *member, char const *doc) {
    PyObject *const target = member ? PyObject_GetAttrString(object, member) : Py_NewRef(object);
    PyObject *const text = target ? PyUnicode_FromString(doc) : NULL;
    int const documented = text && PyObject_SetAttrString(target, "__doc__", text) == 0;
    Py_XDECREF(text);
    Py_XDECREF(target);
    return documented;
}

/** Builds the @c numkong enum @p name over the @p base of Python's @c enum module, stealing
 *  @p members, or returns NULL with a Python exception set. */
static PyObject *enum_type_new(char const *base, char const *name, char const *doc, PyObject *members) {
    PyObject *enum_module = members ? PyImport_ImportModule("enum") : NULL;
    PyObject *enum_base = enum_module ? PyObject_GetAttrString(enum_module, base) : NULL;
    PyObject *enum_name = enum_base ? PyUnicode_FromString(name) : NULL;
    PyObject *enum_args = enum_name ? PyTuple_Pack(2, enum_name, members) : NULL;
    // Without `module`, the enum takes the import machinery's module name and cannot unpickle
    PyObject *module_name = enum_args ? PyUnicode_FromString("numkong") : NULL;
    PyObject *enum_kwargs = module_name ? PyDict_New() : NULL;
    if (enum_kwargs && PyDict_SetItemString(enum_kwargs, "module", module_name) < 0) Py_CLEAR(enum_kwargs);
    PyObject *type = enum_kwargs ? PyObject_Call(enum_base, enum_args, enum_kwargs) : NULL;
    Py_XDECREF(enum_kwargs);
    Py_XDECREF(module_name);
    Py_XDECREF(enum_args);
    Py_XDECREF(enum_name);
    Py_XDECREF(enum_base);
    Py_XDECREF(enum_module);
    Py_XDECREF(members);
    if (type && !enum_document(type, NULL, doc)) Py_CLEAR(type);
    return type;
}

/** Builds the @c Capability IntFlag, one member per CPU capability, spelled as in the C library. */
static PyObject *capability_type_new(void) {
    PyObject *members = PyDict_New();
    for (unsigned bit = 0; members && bit != 64; ++bit) {
        nk_capability_t const flag = (nk_capability_t)1 << bit;
        char name[NUMKONG_CAPABILITIES_NAME_CAPACITY];
        if ((flag & nk_cap_gpus_k) || !nk_capabilities_name(flag, name, sizeof(name))) continue;
        for (char *letter = name; *letter; ++letter) *letter = (char)toupper((unsigned char)*letter);
        PyObject *value = PyLong_FromUnsignedLongLong(flag);
        if (!value || PyDict_SetItemString(members, name, value) < 0) Py_CLEAR(members);
        Py_XDECREF(value);
    }
    PyObject *type = enum_type_new("IntFlag", "Capability", doc_Capability, members);
    for (size_t i = 0; type && i != sizeof(capability_docs) / sizeof(capability_docs[0]); ++i)
        if (!enum_document(type, capability_docs[i].name, capability_docs[i].doc)) Py_CLEAR(type);
    return type;
}

/** Builds the @c MemoryKind IntEnum, each member an index into @c memory_kind_allocators. */
static PyObject *memory_kind_type_new(void) {
    PyObject *members = PyDict_New();
    for (long kind = 0; members && kind != memory_kinds_count_k; ++kind) {
        PyObject *value = PyLong_FromLong(kind);
        if (!value || PyDict_SetItemString(members, memory_kind_names[kind], value) < 0) Py_CLEAR(members);
        Py_XDECREF(value);
    }
    PyObject *type = enum_type_new("IntEnum", "MemoryKind", doc_MemoryKind, members);
    for (long kind = 0; type && kind != memory_kinds_count_k; ++kind)
        if (!enum_document(type, memory_kind_names[kind], memory_kind_docs[kind])) Py_CLEAR(type);
    return type;
}

PyMODINIT_FUNC PyInit__numkong(void) {
    PyObject *m;

    if (!(TensorType = (PyTypeObject *)PyType_FromSpec(&Tensor_spec))) return NULL;
    if (!(StreamType = (PyTypeObject *)PyType_FromSpec(&Stream_spec))) return NULL;
    if (!(BlockScaledTensorType = (PyTypeObject *)PyType_FromSpec(&BlockScaledTensor_spec))) return NULL;
    if (!(TensorIterType = (PyTypeObject *)PyType_FromSpec(&TensorIter_spec))) return NULL;
    if (!(DotsPackedMatrixType = (PyTypeObject *)PyType_FromSpec(&DotsPackedMatrix_spec))) return NULL;
    if (!(MaxSimPackedMatrixType = (PyTypeObject *)PyType_FromSpec(&MaxSimPackedMatrix_spec))) return NULL;
    if (!(AttentionPackedMatrixType = (PyTypeObject *)PyType_FromSpec(&AttentionPackedMatrix_spec))) return NULL;
    if (!(ShapesPackedMatrixType = (PyTypeObject *)PyType_FromSpec(&ShapesPackedMatrix_spec))) return NULL;
    if (!(HaversinesPackedMatrixType = (PyTypeObject *)PyType_FromSpec(&HaversinesPackedMatrix_spec))) return NULL;
    if (!(VincentysPackedMatrixType = (PyTypeObject *)PyType_FromSpec(&VincentysPackedMatrix_spec))) return NULL;
    if (!(RandomGeneratorType = (PyTypeObject *)PyType_FromSpec(&RandomGenerator_spec))) return NULL;

    m = PyModule_Create(&nk_module);
    if (m == NULL) return NULL;

    if (nk_dlpack_init(m) < 0) {
        Py_DECREF(m);
        return NULL;
    }

#ifdef Py_GIL_DISABLED
    PyUnstable_Module_SetGIL(m, Py_MOD_GIL_NOT_USED);
#endif

    // Add version metadata
    {
        char version_str[64];
        snprintf(version_str, sizeof(version_str), "%d.%d.%d", NUMKONG_VERSION_MAJOR, NUMKONG_VERSION_MINOR,
                 NUMKONG_VERSION_PATCH);
        PyModule_AddStringConstant(m, "__version__", version_str);
    }

    // Register Tensor type
    Py_INCREF((PyObject *)TensorType);
    if (PyModule_AddObject(m, "Tensor", (PyObject *)TensorType) < 0) {
        Py_XDECREF((PyObject *)TensorType);
        Py_XDECREF(m);
        return NULL;
    }

    // Register BlockScaledTensor type
    Py_INCREF((PyObject *)BlockScaledTensorType);
    if (PyModule_AddObject(m, "BlockScaledTensor", (PyObject *)BlockScaledTensorType) < 0) {
        Py_XDECREF((PyObject *)BlockScaledTensorType);
        Py_XDECREF(m);
        return NULL;
    }

    Py_INCREF((PyObject *)StreamType);
    if (PyModule_AddObject(m, "Stream", (PyObject *)StreamType) < 0) {
        Py_XDECREF((PyObject *)StreamType);
        Py_XDECREF(m);
        return NULL;
    }

    // Register DotsPackedMatrix type
    Py_INCREF((PyObject *)DotsPackedMatrixType);
    if (PyModule_AddObject(m, "DotsPackedMatrix", (PyObject *)DotsPackedMatrixType) < 0) {
        Py_XDECREF((PyObject *)DotsPackedMatrixType);
        Py_XDECREF(m);
        return NULL;
    }

    // Register MaxSimPackedMatrix type
    Py_INCREF((PyObject *)MaxSimPackedMatrixType);
    if (PyModule_AddObject(m, "MaxSimPackedMatrix", (PyObject *)MaxSimPackedMatrixType) < 0) {
        Py_XDECREF((PyObject *)MaxSimPackedMatrixType);
        Py_XDECREF(m);
        return NULL;
    }

    // Register AttentionPackedMatrix type
    Py_INCREF((PyObject *)AttentionPackedMatrixType);
    if (PyModule_AddObject(m, "AttentionPackedMatrix", (PyObject *)AttentionPackedMatrixType) < 0) {
        Py_XDECREF((PyObject *)AttentionPackedMatrixType);
        Py_XDECREF(m);
        return NULL;
    }

    // Register ShapesPackedMatrix type
    Py_INCREF((PyObject *)ShapesPackedMatrixType);
    if (PyModule_AddObject(m, "ShapesPackedMatrix", (PyObject *)ShapesPackedMatrixType) < 0) {
        Py_XDECREF((PyObject *)ShapesPackedMatrixType);
        Py_XDECREF(m);
        return NULL;
    }

    // Register HaversinesPackedMatrix type
    Py_INCREF((PyObject *)HaversinesPackedMatrixType);
    if (PyModule_AddObject(m, "HaversinesPackedMatrix", (PyObject *)HaversinesPackedMatrixType) < 0) {
        Py_XDECREF((PyObject *)HaversinesPackedMatrixType);
        Py_XDECREF(m);
        return NULL;
    }

    // Register VincentysPackedMatrix type
    Py_INCREF((PyObject *)VincentysPackedMatrixType);
    if (PyModule_AddObject(m, "VincentysPackedMatrix", (PyObject *)VincentysPackedMatrixType) < 0) {
        Py_XDECREF((PyObject *)VincentysPackedMatrixType);
        Py_XDECREF(m);
        return NULL;
    }

    if (PyModule_AddObjectRef(m, "Generator", (PyObject *)RandomGeneratorType) < 0) {
        Py_DECREF(m);
        return NULL;
    }

    // Register the Capability flags and the MemoryKind enum
    struct {
        PyObject **type;
        PyObject *(*build)(void);
        char const *name;
    } const enums[] = {
        {&capability_type, capability_type_new, "Capability"},
        {&memory_kind_type, memory_kind_type_new, "MemoryKind"},
    };
    for (size_t i = 0; i != sizeof(enums) / sizeof(enums[0]); ++i) {
        *enums[i].type = enums[i].build();
        Py_XINCREF(*enums[i].type);
        if (!*enums[i].type || PyModule_AddObject(m, enums[i].name, *enums[i].type) < 0) {
            Py_XDECREF(*enums[i].type);
            Py_XDECREF(m);
            return NULL;
        }
    }

    // Attributes, as the library settles them once, while it loads
    struct {
        char const *name;
        nk_status_t (*query)(nk_capability_t *capabilities);
    } const masks[] = {
        {"capabilities_detected_cpu", nk_capabilities_detected_cpu},
        {"capabilities_compiled_cpu", nk_capabilities_compiled_cpu},
        {"capabilities_enabled_cpu", nk_capabilities_enabled_cpu},
    };
    for (size_t i = 0; i != sizeof(masks) / sizeof(masks[0]); ++i) {
        PyObject *mask = capabilities_reported(masks[i].query);
        if (!mask || PyModule_AddObject(m, masks[i].name, mask) < 0) {
            Py_XDECREF(mask);
            Py_XDECREF(m);
            return NULL;
        }
    }

    MissingKernelError = PyErr_NewExceptionWithDoc("numkong.MissingKernelError", doc_MissingKernelError,
                                                   PyExc_LookupError, NULL);
    Py_XINCREF(MissingKernelError);
    if (!MissingKernelError || PyModule_AddObject(m, "MissingKernelError", MissingKernelError) < 0) {
        Py_XDECREF(MissingKernelError);
        Py_XDECREF(m);
        return NULL;
    }

    // Register the Workspace record that every workspace query returns, and the shapes packs report
    struct {
        PyTypeObject **type;
        PyStructSequence_Desc *description;
        char const *name;
    } const records[] = {
        {&WorkspaceShapeType, &workspace_shape_description, "WorkspaceShape"},
        {&WorkspaceType, &workspace_description, "Workspace"},
        {&DotsPackedShapeType, &dots_packed_shape_description, "DotsPackedShape"},
        {&MaxSimPackedShapeType, &maxsim_packed_shape_description, "MaxSimPackedShape"},
        {&AttentionPackedShapeType, &attention_packed_shape_description, "AttentionPackedShape"},
        {&GeospatialPackedShapeType, &geospatial_packed_shape_description, "GeospatialPackedShape"},
    };
    for (size_t i = 0; i != sizeof(records) / sizeof(records[0]); ++i) {
        *records[i].type = PyStructSequence_NewType(records[i].description);
        Py_XINCREF((PyObject *)*records[i].type);
        if (!*records[i].type || PyModule_AddObject(m, records[i].name, (PyObject *)*records[i].type) < 0) {
            Py_XDECREF((PyObject *)*records[i].type);
            Py_XDECREF(m);
            return NULL;
        }
    }

    // Register scalar types (bf16, e4m3, e5m2)
    if (nk_register_scalar_types(m) < 0) {
        Py_XDECREF(m);
        return NULL;
    }

    // Register NumPy custom dtypes (non-fatal if NumPy is not installed).
    if (nk_register_numpy_dtypes(m) < 0) PyErr_Clear();

    return m;
}
