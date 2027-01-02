/**
 *  @file python/each.c
 *  @author Ash Vardanian
 *  @date October 25, 2024
 *  @brief Elementwise operation implementations for NumKong Python bindings.
 *
 *  Implements fma, blend, scale, add, multiply, and trigonometric, sin, cos, atan, element-wise
 *  operations extracted from numkong.c.
 */
#include "each.h"     // `api_fma`
#include "parallel.h" // `nk_parallel_for_tiles`
#include "tensor.h"   // `Tensor`, `Tensor_new`

/** Values a tile of a split elementwise call covers, so a tile is a few L1-sized strips. */
static nk_size_t const each_tile_values_ = 8192;

static nk_status_t each_split_tile_(nk_size_t tile_index, nk_size_t worker_index, void *context) {
    nk_unused_(worker_index);
    each_split_t const *split = (each_split_t const *)context;
    nk_size_t const begin = tile_index * split->tile;
    return split->slice(split, begin, nk_min_of_two(begin + split->tile, split->count));
}

nk_status_t each_split_run(each_split_t const *split, nk_size_t threads) {
    if (threads == 1 || split->count <= split->tile) return split->slice(split, 0, split->count);
    nk_size_t const tiles = nk_size_divide_round_up_(split->count, split->tile);
    return nk_parallel_for_tiles(tiles, threads, each_split_tile_, (void *)split);
}

/** The lowest address @p span touches, and the one past its highest, for strides of either sign.
 *  Addresses compare as integers, since spans may come from unrelated allocations. */
static void each_rows_bounds_(each_rows_span_t span, uintptr_t *low, uintptr_t *high) {
    Py_ssize_t const reach = (Py_ssize_t)(span.rows - 1) * span.stride;
    *low = (uintptr_t)span.data - (uintptr_t)(reach < 0 ? -reach : 0);
    *high = (uintptr_t)span.data + (uintptr_t)(reach < 0 ? 0 : reach) + span.width;
}

int each_rows_overlap(each_rows_span_t first, each_rows_span_t second) {
    if (!first.data || !first.rows || !first.width || !second.data || !second.rows || !second.width) return 0;
    uintptr_t first_low, first_high, second_low, second_high;
    each_rows_bounds_(first, &first_low, &first_high);
    each_rows_bounds_(second, &second_low, &second_high);
    return first_low < second_high && second_low < first_high;
}

int each_rows_shared(each_rows_span_t output, each_rows_span_t const *others, nk_size_t count) {
    if (!output.data || !output.rows || !output.width) return 0;
    if (output.rows > 1 && output.stride < (Py_ssize_t)output.width) return 1;
    for (nk_size_t index = 0; index != count; ++index) {
        each_rows_span_t const other = others[index];
        if (!each_rows_overlap(output, other)) continue;
        if (other.stride != output.stride || other.rows != output.rows) return 1;
        // Rows at neighboring indices stay apart, so rows further apart do too
        Py_ssize_t const offset = (Py_ssize_t)((uintptr_t)other.data - (uintptr_t)output.data);
        if (offset < (Py_ssize_t)output.width - output.stride || offset > output.stride - (Py_ssize_t)other.width)
            return 1;
    }
    return 0;
}

nk_size_t each_rows_tile(nk_size_t row_values) {
    return row_values >= each_tile_values_ ? 1 : each_tile_values_ / (row_values ? row_values : 1);
}

/** Points @p scalar at @p object, a 0-D @p dtype Tensor, as GPU kernels read α and β where the
 *  device reaches and a Python number is not there. */
static int each_device_scalar_(PyObject *object, nk_dtype_t dtype, char const *name,
                               nk_scalar_buffer_t const **scalar) {
    if (!object || !PyObject_TypeCheck(object, TensorType) || ((Tensor *)object)->rank ||
        ((Tensor *)object)->dtype != dtype) {
        PyErr_Format(PyExc_TypeError, "%s on a GPU must be a 0-D '%s' Tensor its device reaches", name,
                     nk_dtype_python_name(dtype));
        return 0;
    }
    *scalar = (nk_scalar_buffer_t const *)((Tensor *)object)->data;
    return 1;
}

/** One N-D elementwise call split along its outermost axis, with up to 4 operands, output last. */
typedef struct {
    each_split_t split;
    nk_kernel_punned_t kernel;
    nk_dtype_t dtype;
    nk_stream_t stream;
    nk_scalar_buffer_t const *alpha;
    nk_scalar_buffer_t const *beta;
    Py_ssize_t const *shape;
    Py_ssize_t const *strides[4];
    nk_byte_t *data[4];
    size_t rank;
    size_t contiguous_tail;
} each_nd_t;

/** The shape and operand pointers of positions [begin, end) of the outermost axis of @p nd. */
static void each_nd_window_(each_nd_t const *nd, nk_size_t begin, nk_size_t end, Py_ssize_t *shape, nk_byte_t **data) {
    for (size_t dimension = 0; dimension < nd->rank; ++dimension) shape[dimension] = nd->shape[dimension];
    for (size_t operand = 0; operand < 4; ++operand) data[operand] = nd->data[operand];
    if (!nd->rank) return;
    shape[0] = (Py_ssize_t)(end - begin);
    for (size_t operand = 0; operand < 4; ++operand)
        if (data[operand]) data[operand] += (Py_ssize_t)begin * nd->strides[operand][0];
}

static nk_status_t each_fma_slice_(each_split_t const *split, nk_size_t begin, nk_size_t end) {
    each_nd_t const *nd = (each_nd_t const *)split;
    Py_ssize_t shape[NUMKONG_TENSOR_MAX_RANK];
    nk_byte_t *data[4];
    each_nd_window_(nd, begin, end, shape, data);
    return each_fma_recursive((nk_each_fma_punned_t)nd->kernel, nd->stream, data[0], data[1], data[2], data[3],
                              nd->alpha, nd->beta, shape, nd->strides[0], nd->strides[1], nd->strides[2],
                              nd->strides[3], nd->rank, nd->contiguous_tail);
}

static nk_status_t each_blend_slice_(each_split_t const *split, nk_size_t begin, nk_size_t end) {
    each_nd_t const *nd = (each_nd_t const *)split;
    Py_ssize_t shape[NUMKONG_TENSOR_MAX_RANK];
    nk_byte_t *data[4];
    each_nd_window_(nd, begin, end, shape, data);
    return each_blend_recursive((nk_each_blend_punned_t)nd->kernel, nd->stream, data[0], data[1], data[2], nd->alpha,
                                nd->beta, shape, nd->strides[0], nd->strides[1], nd->strides[2], nd->rank,
                                nd->contiguous_tail);
}

static nk_status_t each_scale_slice_(each_split_t const *split, nk_size_t begin, nk_size_t end) {
    each_nd_t const *nd = (each_nd_t const *)split;
    Py_ssize_t shape[NUMKONG_TENSOR_MAX_RANK];
    nk_byte_t *data[4];
    each_nd_window_(nd, begin, end, shape, data);
    return each_scale_recursive((nk_each_scale_punned_t)nd->kernel, nd->stream, data[0], data[1], nd->alpha, nd->beta,
                                shape, nd->strides[0], nd->strides[1], nd->rank, nd->contiguous_tail);
}

static nk_status_t each_add_slice_(each_split_t const *split, nk_size_t begin, nk_size_t end) {
    each_nd_t const *nd = (each_nd_t const *)split;
    Py_ssize_t shape[NUMKONG_TENSOR_MAX_RANK];
    nk_byte_t *data[4];
    each_nd_window_(nd, begin, end, shape, data);
    return each_add_recursive((nk_each_add_punned_t)nd->kernel, nd->stream, data[0], data[1], data[2], shape,
                              nd->strides[0], nd->strides[1], nd->strides[2], nd->rank, nd->contiguous_tail);
}

/** Runs @p nd through @p slice on @p threads workers, in tiles of whole outermost positions, or on
 *  one when tiles could share bytes of the output, the last operand. */
static nk_status_t each_nd_run_(each_nd_t *nd, each_slice_t slice, nk_size_t threads) {
    nk_size_t inner = 1;
    for (size_t dimension = 1; dimension < nd->rank; ++dimension) inner *= (nk_size_t)nd->shape[dimension];
    for (size_t dimension = 0; dimension < nd->rank; ++dimension)
        if (!nd->shape[dimension]) return nk_success_k;
    each_rows_span_t spans[4];
    nk_size_t operands = 0;
    for (; operands != 4 && nd->data[operands]; ++operands) {
        // A position spans its signed inner extents plus one value of the dtype
        Py_ssize_t const *strides = nd->strides[operands];
        Py_ssize_t low = 0, high = 0;
        for (size_t dimension = 1; dimension < nd->rank; ++dimension) {
            Py_ssize_t const extent = strides[dimension] * (nd->shape[dimension] - 1);
            if (extent < 0) low += extent;
            else high += extent;
            // A reversed inner axis reads its row from the far end, which these bounds don't order
            if (strides[dimension] < 0) threads = 1;
        }
        nk_size_t const value_width = nk_max_of_two(nk_dtype_bytes_per_value(nd->dtype), (nk_size_t)1);
        spans[operands] = (each_rows_span_t) {nd->data[operands] + low, nd->rank ? (nk_size_t)nd->shape[0] : 1,
                                              (nk_size_t)(high - low) + value_width, nd->rank ? strides[0] : 0};
    }
    if (operands && each_rows_shared(spans[operands - 1], spans, operands - 1)) threads = 1;
    nd->split.slice = slice;
    nd->split.count = nd->rank ? (nk_size_t)nd->shape[0] : 1;
    nd->split.tile = each_rows_tile(inner);
    return each_split_run(&nd->split, threads);
}

static nk_status_t each_unary_slice_(each_split_t const *split, nk_size_t begin, nk_size_t end) {
    each_nd_t const *nd = (each_nd_t const *)split;
    Py_ssize_t shape[NUMKONG_TENSOR_MAX_RANK];
    nk_byte_t *data[4];
    each_nd_window_(nd, begin, end, shape, data);
    return each_unary_recursive((nk_kernel_trig_punned_t)nd->kernel, nd->stream, data[0], data[1], shape,
                                nd->strides[0], nd->strides[1], nd->rank, nd->contiguous_tail);
}

nk_status_t each_unary_run(nk_kernel_trig_punned_t kernel, nk_dtype_t dtype, Py_buffer const *a, nk_byte_t *result,
                           Py_ssize_t const *result_strides, nk_size_t contiguous_tail, nk_stream_or_threads_t stream) {
    each_nd_t nd = {.kernel = (nk_kernel_punned_t)kernel,
                    .dtype = dtype,
                    .stream = stream.handle,
                    .shape = a->shape,
                    .strides = {a->strides, result_strides},
                    .data = {a->buf, result},
                    .rank = (size_t)a->ndim,
                    .contiguous_tail = contiguous_tail};
    return each_nd_run_(&nd, each_unary_slice_, stream.threads);
}

/**
 *  @brief Reject a packed output whose layout the writeback cannot address.
 *
 *  Sub-byte dtypes hold several logical values per byte, so a per-value byte stride does not exist
 *  and only a fully packed destination can be filled. Call before releasing the GIL.
 */
static int validate_cast_writeback_target(Py_buffer const *out_buffer, nk_dtype_t out_dtype) {
    if (nk_dimensions_per_value(out_dtype) <= 1) return 1;
    if (strides_are_c_contiguous(out_dtype, (size_t)out_buffer->ndim, out_buffer->shape, out_buffer->strides)) return 1;
    PyErr_Format(PyExc_ValueError, "out must be C-contiguous for packed dtype '%s'", nk_dtype_python_name(out_dtype));
    return 0;
}

/** Acquire an @c out buffer, packed last axis counted in logical dimensions, like the inputs. */
static int get_out_buffer(PyObject *out_obj, Py_buffer *out_buffer, nk_buffer_backing_t *out_backing, int on_gpu) {
    if (!nk_py_buffer_from_object(out_obj, PyBUF_RECORDS, on_gpu, out_buffer, out_backing)) return 0;
    return nk_buffer_logical_shape(out_buffer, resolve_nk_dtype_in_py_buffer(out_buffer), out_backing);
}

/** The dtype add and multiply convert @p a_dtype and @p b_dtype into, which is @p out_dtype_obj if
 *  given, or unknown with a Python error set. */
static nk_dtype_t each_compute_dtype_(nk_dtype_t a_dtype, nk_dtype_t b_dtype, PyObject *out_dtype_obj) {
    if (a_dtype == nk_dtype_unknown_k || b_dtype == nk_dtype_unknown_k) {
        PyErr_SetString(PyExc_TypeError, "Unsupported input dtype");
        return nk_dtype_unknown_k;
    }
    nk_dtype_t dtype = nk_dtype_promote(a_dtype, b_dtype);
    if (dtype == nk_dtype_unknown_k) {
        PyErr_Format(PyExc_TypeError, "Cannot promote dtypes '%s' and '%s'", nk_dtype_python_name(a_dtype),
                     nk_dtype_python_name(b_dtype));
        return nk_dtype_unknown_k;
    }
    if (out_dtype_obj && out_dtype_obj != Py_None) dtype = nk_py_dtype_from_object(out_dtype_obj);
    // Input shapes count whole bytes, fewer than the values a conversion would write
    if (dtype != nk_dtype_unknown_k && ((a_dtype != dtype && nk_dimensions_per_value(a_dtype) > 1) ||
                                        (b_dtype != dtype && nk_dimensions_per_value(b_dtype) > 1))) {
        PyErr_Format(PyExc_ValueError, "packed operands cannot be converted, got '%s' and '%s' to compute in '%s'",
                     nk_dtype_python_name(a_dtype), nk_dtype_python_name(b_dtype), nk_dtype_python_name(dtype));
        return nk_dtype_unknown_k;
    }
    return dtype;
}

/** Convert the compute-dtype staging buffer into the caller's possibly-strided output. */
static nk_status_t flush_cast_staging(nk_byte_t const *staging, nk_dtype_t compute_dtype, Py_buffer const *out_buffer,
                                      nk_dtype_t out_dtype, nk_capability_t capabilities) {
    return cast_into_strided(staging, compute_dtype, out_buffer->buf, out_dtype, (size_t)out_buffer->ndim,
                             out_buffer->shape, out_buffer->strides, capabilities);
}

/**
 *  @brief Reads @p buffer as rows of a contiguous last axis of @p dtype values, as the row ops do.
 *
 *  Leading axes must be C-contiguous, so one stride walks every row; a vector is one row.
 *  Returns 0 with a Python error set.
 */
static int each_rows_of_(Py_buffer const *buffer, nk_dtype_t dtype, char const *name, nk_size_t *rows,
                         nk_size_t *columns, nk_size_t *stride) {
    int const rank = buffer->ndim;
    if (rank < 1 || rank > NUMKONG_TENSOR_MAX_RANK) {
        PyErr_Format(PyExc_ValueError, "%s has unsupported rank %d", name, rank);
        return 0;
    }
    if (resolve_nk_dtype_in_py_buffer(buffer) != dtype) {
        PyErr_Format(PyExc_TypeError, "%s must be %s", name, nk_dtype_python_name(dtype));
        return 0;
    }
    if ((size_t)buffer->strides[rank - 1] != nk_dtype_bytes_per_value(dtype)) {
        PyErr_Format(PyExc_ValueError, "%s needs a contiguous last axis", name);
        return 0;
    }
    for (int dimension = 0; dimension + 2 < rank; ++dimension)
        if (buffer->strides[dimension] != buffer->shape[dimension + 1] * buffer->strides[dimension + 1]) {
            PyErr_Format(PyExc_ValueError, "%s needs C-contiguous leading axes", name);
            return 0;
        }
    // Strides reach the kernels as byte counts, which are never negative
    for (int dimension = 0; dimension < rank; ++dimension)
        if (buffer->strides[dimension] < 0) {
            PyErr_Format(PyExc_ValueError, "%s needs non-negative strides", name);
            return 0;
        }
    *rows = 1;
    for (int dimension = 0; dimension + 1 < rank; ++dimension) *rows *= (nk_size_t)buffer->shape[dimension];
    *columns = (nk_size_t)buffer->shape[rank - 1];
    *stride = rank >= 2 ? (nk_size_t)buffer->strides[rank - 2] : 0;
    return 1;
}

/** One grouped RMSNorm or RMScast over rows, sliced by rows. */
typedef struct {
    each_split_t split;
    nk_each_rmsnorm_punned_t kernel;
    nk_byte_t const *x;
    nk_f32_t const *gamma;
    nk_byte_t *y;
    nk_size_t groups, columns, x_stride, y_stride;
    nk_f32_t epsilon;
    nk_stream_t stream;
} each_rmsnorm_t;

static nk_status_t each_rmsnorm_slice_(each_split_t const *split, nk_size_t begin, nk_size_t end) {
    each_rmsnorm_t const *call = (each_rmsnorm_t const *)split;
    return call->kernel(call->x + begin * call->x_stride, call->gamma, call->y + begin * call->y_stride, end - begin,
                        call->groups, call->columns, call->x_stride, call->y_stride, call->epsilon, call->stream);
}

/** One fused SwiGLU over rows, sliced by rows; a NULL @c up is plain SiLU. */
typedef struct {
    each_split_t split;
    nk_each_swiglu_punned_t kernel;
    nk_byte_t const *gate;
    nk_byte_t const *up;
    nk_byte_t *y;
    nk_size_t columns, gate_stride, up_stride, y_stride;
    nk_f32_t gate_scale, output_scale;
    nk_stream_t stream;
} each_swiglu_t;

static nk_status_t each_swiglu_slice_(each_split_t const *split, nk_size_t begin, nk_size_t end) {
    each_swiglu_t const *call = (each_swiglu_t const *)split;
    return call->kernel(call->gate + begin * call->gate_stride, call->up ? call->up + begin * call->up_stride : NULL,
                        call->y + begin * call->y_stride, end - begin, call->columns, call->gate_stride,
                        call->up_stride, call->y_stride, call->gate_scale, call->output_scale, call->stream);
}

/**
 *  @brief Resolve the destination of an N-D elementwise op and the longest shared contiguous tail.
 *
 *  All @p input_count operands, at most 3, are assumed same-shape and same-dtype as @p inputs[0].
 *  When @p out_obj is given it is acquired into @p out_buffer, must match that shape and @p dtype,
 *  may be strided, and is written in place, returning a fresh @c None; otherwise a new C-contiguous
 *  Tensor of dtype @p dtype is allocated and returned. Fills @p result_data, @p result_strides, and
 *  @p contiguous_tail, over the inputs alone for the fresh allocation, or over inputs + out for the
 *  in-place case. Returns 1 on success, 0 with a Python error set. The caller always releases @p
 *  out_buffer, safe on the untouched, zeroed buffer of the allocate path.
 */
char const doc_fma[] =                                                                                  //
    "fma($module, a, b, c, /, dtype=None, *, alpha=1, beta=1, out=None, capabilities=None, "            //
    "stream=None)\n--\n\n"                                                                              //
    "Compute alpha × a × b + beta × c element-wise over three tensors of one shape.\n\n"                //
    "Args:\n"                                                                                           //
    "  a (Tensor): First tensor, of any rank.\n"                                                        //
    "  b (Tensor): Second tensor, of the shape of `a`.\n"                                               //
    "  c (Tensor): Third tensor, of the shape of `a`.\n"                                                //
    "  dtype (str or scalar type, optional): Input dtype to read every buffer as, overriding the one\n" //
    "    they report.\n"                                                                                //
    "  alpha (float or Tensor, optional): Scale of the product of `a` and `b`, 1 by default.\n"         //
    "  beta (float or Tensor, optional): Scale of `c`, 1 by default.\n"                                 //
    "  out (Tensor, optional): Output tensor for the result.\n\n"                                       //
    "Returns:\n"                                                                                        //
    "  Tensor: The result if `out` is not provided.\n"                                                  //
    "  None: If `out` is provided.\n\n"                                                                 //
    "On a GPU, `out=` is required and `alpha` and `beta` are 0-D Tensors of the scale\n"                //
    "dtype the device reads.";

PyObject *api_fma(PyObject *self, PyObject *const *args, Py_ssize_t const positional_args_count,
                  PyObject *args_names_tuple) {

    PyObject *return_obj = NULL;

    // This function accepts up to 5 arguments:
    PyObject *a_obj = NULL;     // Required object, positional-only
    PyObject *b_obj = NULL;     // Required object, positional-only
    PyObject *c_obj = NULL;     // Required object, positional-only
    PyObject *dtype_obj = NULL; // Optional object, "dtype" keyword or positional
    PyObject *out_obj = NULL;   // Optional object, "out" keyword-only
    PyObject *alpha_obj = NULL; // Optional object, "alpha" keyword-only
    PyObject *beta_obj = NULL;  // Optional object, "beta" keyword-only

    // Once parsed, the arguments will be stored in these variables:

    nk_dtype_t dtype = nk_dtype_unknown_k;
    nk_capability_t capabilities = nk_cap_cpus_k;
    nk_stream_or_threads_t stream = {NULL, 0};

    Py_buffer a_buffer, b_buffer, c_buffer, out_buffer;
    nk_buffer_backing_t a_backing, b_backing, c_backing, out_backing;
    memset(&a_buffer, 0, sizeof(Py_buffer));
    memset(&b_buffer, 0, sizeof(Py_buffer));
    memset(&c_buffer, 0, sizeof(Py_buffer));
    memset(&out_buffer, 0, sizeof(Py_buffer));

    Py_ssize_t const args_names_count = args_names_tuple ? PyTuple_Size(args_names_tuple) : 0;
    Py_ssize_t const args_count = positional_args_count + args_names_count;
    if (args_count < 3 || args_count > 9) {
        PyErr_Format(PyExc_TypeError, "Function expects 3-9 arguments, got %zd", args_count);
        return NULL;
    }
    if (positional_args_count > 4) {
        PyErr_Format(PyExc_TypeError, "Only first 4 arguments can be positional, received %zd", positional_args_count);
        return NULL;
    }

    // Positional-only arguments (first and second matrix)
    a_obj = args[0];
    b_obj = args[1];
    c_obj = args[2];

    // Positional or keyword arguments (dtype)
    if (positional_args_count == 4) dtype_obj = args[3];

    // The rest of the arguments must be checked in the keyword dictionary:
    for (Py_ssize_t args_names_tuple_progress = 0, args_progress = positional_args_count;
         args_names_tuple_progress < args_names_count; ++args_progress, ++args_names_tuple_progress) {
        PyObject *const key = PyTuple_GetItem(args_names_tuple, args_names_tuple_progress);
        PyObject *const value = args[args_progress];
        if (PyUnicode_CompareWithASCIIString(key, "dtype") == 0 && !dtype_obj) { dtype_obj = value; }
        else if (PyUnicode_CompareWithASCIIString(key, "out") == 0 && !out_obj) { out_obj = value; }
        else if (PyUnicode_CompareWithASCIIString(key, "alpha") == 0 && !alpha_obj) { alpha_obj = value; }
        else if (PyUnicode_CompareWithASCIIString(key, "beta") == 0 && !beta_obj) { beta_obj = value; }
        else if (!parse_dispatch_keyword(key, value, &capabilities, &stream)) return NULL;
    }

    // Convert `dtype_obj` to `dtype`
    if (dtype_obj && dtype_obj != Py_None) {
        dtype = nk_py_dtype_from_object(dtype_obj);
        if (dtype == nk_dtype_unknown_k) return NULL;
    }

    PyObject *const operands[] = {a_obj, b_obj, c_obj, alpha_obj, beta_obj};
    int const on_gpu = dispatch_device(operands, 5, out_obj, "fma", &capabilities, &stream);
    if (on_gpu < 0) return NULL;

    // Acquire the (N-D, possibly strided) input buffers.
    if (!nk_py_buffer_from_object(a_obj, PyBUF_RECORDS_RO, on_gpu, &a_buffer, &a_backing) ||
        !nk_py_buffer_from_object(b_obj, PyBUF_RECORDS_RO, on_gpu, &b_buffer, &b_backing) ||
        !nk_py_buffer_from_object(c_obj, PyBUF_RECORDS_RO, on_gpu, &c_buffer, &c_backing))
        goto cleanup;
    if (a_buffer.ndim > NUMKONG_TENSOR_MAX_RANK) {
        PyErr_Format(PyExc_ValueError, "Tensor rank %d exceeds maximum supported rank %d", a_buffer.ndim,
                     NUMKONG_TENSOR_MAX_RANK);
        goto cleanup;
    }
    if (!buffers_shapes_match(&a_buffer, &b_buffer) || !buffers_shapes_match(&a_buffer, &c_buffer)) goto cleanup;
    if (!check_item_size(dtype, a_buffer.itemsize) || !check_item_size(dtype, b_buffer.itemsize) ||
        !check_item_size(dtype, c_buffer.itemsize))
        goto cleanup;

    // Without a `dtype` override, all operands must share one known dtype; with it, all are reinterpreted.
    if (dtype == nk_dtype_unknown_k) {
        nk_dtype_t a_dtype = resolve_nk_dtype_in_py_buffer(&a_buffer);
        if (a_dtype == nk_dtype_unknown_k || a_dtype != resolve_nk_dtype_in_py_buffer(&b_buffer) ||
            a_dtype != resolve_nk_dtype_in_py_buffer(&c_buffer)) {
            PyErr_SetString(PyExc_TypeError,
                            "Input tensors must have matching, known dtypes, check with `X.__array_interface__`");
            goto cleanup;
        }
        dtype = a_dtype;
    }

    // Convert `alpha_obj` to `alpha_buf` and `beta_obj` to `beta_buf`
    nk_scalar_buffer_t alpha_buf, beta_buf;
    nk_scalar_buffer_t const *alpha = &alpha_buf, *beta = &beta_buf;
    {
        nk_dtype_t scalar_dtype = nk_each_scale_input_dtype(dtype);
        alpha_buf.f64 = 1.0, beta_buf.f64 = 1.0;
        if (on_gpu) {
            if (!each_device_scalar_(alpha_obj, scalar_dtype, "alpha", &alpha)) goto cleanup;
        }
        else if (alpha_obj) {
            if (!nk_py_scalar_buffer_from_object(alpha_obj, scalar_dtype, &alpha_buf)) goto cleanup;
        }
        else nk_unused_(nk_scalar_buffer_cast(&alpha_buf, nk_f64_k, &alpha_buf, scalar_dtype));
        if (on_gpu) {
            if (!each_device_scalar_(beta_obj, scalar_dtype, "beta", &beta)) goto cleanup;
        }
        else if (beta_obj) {
            if (!nk_py_scalar_buffer_from_object(beta_obj, scalar_dtype, &beta_buf)) goto cleanup;
        }
        else nk_unused_(nk_scalar_buffer_cast(&beta_buf, nk_f64_k, &beta_buf, scalar_dtype));
    }

    // Look up the kernel and the capability
    nk_each_fma_punned_t kernel = NULL;
    nk_capability_t capability = nk_cap_serial_k;
    if (!check_status(nk_find_kernel_punned(nk_kernel_each_fma_k, dtype, capabilities, (nk_kernel_punned_t *)&kernel,
                                            &capability)))
        goto cleanup;

    nk_byte_t *result_data = NULL;
    Py_ssize_t result_strides[NUMKONG_TENSOR_MAX_RANK];
    int contiguous_tail = 0;
    Py_buffer const *inputs[] = {&a_buffer, &b_buffer, &c_buffer};
    if (!elementwise_prepare_out(out_obj, &out_buffer, &out_backing, inputs, 3, dtype, //
                                 &result_data, result_strides, &contiguous_tail, &return_obj, on_gpu))
        goto cleanup;

    {
        PyThreadState *gil = PyEval_SaveThread();
        each_nd_t nd = {.kernel = (nk_kernel_punned_t)kernel,
                        .stream = stream.handle,
                        .dtype = dtype,
                        .alpha = alpha,
                        .beta = beta,
                        .shape = a_buffer.shape,
                        .strides = {a_buffer.strides, b_buffer.strides, c_buffer.strides, result_strides},
                        .data = {a_buffer.buf, b_buffer.buf, c_buffer.buf, result_data},
                        .rank = (size_t)a_buffer.ndim,
                        .contiguous_tail = (size_t)contiguous_tail};
        nk_status_t status = each_nd_run_(&nd, each_fma_slice_, stream.threads);
        PyEval_RestoreThread(gil);
        if (!check_status(status)) Py_CLEAR(return_obj);
    }
cleanup:
    PyBuffer_Release(&a_buffer);
    PyBuffer_Release(&b_buffer);
    PyBuffer_Release(&c_buffer);
    PyBuffer_Release(&out_buffer);
    return return_obj;
}

char const doc_blend[] =                                                                                //
    "blend($module, a, b, /, dtype=None, *, alpha=1, beta=1, out=None, capabilities=None, "             //
    "stream=None)\n--\n\n"                                                                              //
    "Compute alpha × a + beta × b element-wise over two tensors of one shape.\n\n"                      //
    "Args:\n"                                                                                           //
    "  a (Tensor): First tensor, of any rank.\n"                                                        //
    "  b (Tensor): Second tensor, of the shape of `a`.\n"                                               //
    "  dtype (str or scalar type, optional): Input dtype to read both buffers as, overriding the one\n" //
    "    they report.\n"                                                                                //
    "  alpha (float or Tensor, optional): Scale of `a`, 1 by default.\n"                                //
    "  beta (float or Tensor, optional): Scale of `b`, 1 by default.\n"                                 //
    "  out (Tensor, optional): Output tensor for the result.\n\n"                                       //
    "Returns:\n"                                                                                        //
    "  Tensor: The result if `out` is not provided.\n"                                                  //
    "  None: If `out` is provided.\n\n"                                                                 //
    "On a GPU, `out=` is required and `alpha` and `beta` are 0-D Tensors of the scale\n"                //
    "dtype the device reads.";

PyObject *api_blend(PyObject *self, PyObject *const *args, Py_ssize_t const positional_args_count,
                    PyObject *args_names_tuple) {

    PyObject *return_obj = NULL;

    // This function accepts up to 5 arguments:
    PyObject *a_obj = NULL;     // Required object, positional-only
    PyObject *b_obj = NULL;     // Required object, positional-only
    PyObject *dtype_obj = NULL; // Optional object, "dtype" keyword or positional
    PyObject *out_obj = NULL;   // Optional object, "out" keyword-only
    PyObject *alpha_obj = NULL; // Optional object, "alpha" keyword-only
    PyObject *beta_obj = NULL;  // Optional object, "beta" keyword-only

    // Once parsed, the arguments will be stored in these variables:

    nk_dtype_t dtype = nk_dtype_unknown_k;
    nk_capability_t capabilities = nk_cap_cpus_k;
    nk_stream_or_threads_t stream = {NULL, 0};

    Py_buffer a_buffer, b_buffer, out_buffer;
    nk_buffer_backing_t a_backing, b_backing, out_backing;
    memset(&a_buffer, 0, sizeof(Py_buffer));
    memset(&b_buffer, 0, sizeof(Py_buffer));
    memset(&out_buffer, 0, sizeof(Py_buffer));

    Py_ssize_t const args_names_count = args_names_tuple ? PyTuple_Size(args_names_tuple) : 0;
    Py_ssize_t const args_count = positional_args_count + args_names_count;
    if (args_count < 2 || args_count > 8) {
        PyErr_Format(PyExc_TypeError, "Function expects 2-8 arguments, got %zd", args_count);
        return NULL;
    }
    if (positional_args_count > 3) {
        PyErr_Format(PyExc_TypeError, "Only first 3 arguments can be positional, received %zd", positional_args_count);
        return NULL;
    }

    // Positional-only arguments (first and second matrix)
    a_obj = args[0];
    b_obj = args[1];

    // Positional or keyword arguments (dtype)
    if (positional_args_count == 3) dtype_obj = args[2];

    // The rest of the arguments must be checked in the keyword dictionary:
    for (Py_ssize_t args_names_tuple_progress = 0, args_progress = positional_args_count;
         args_names_tuple_progress < args_names_count; ++args_progress, ++args_names_tuple_progress) {
        PyObject *const key = PyTuple_GetItem(args_names_tuple, args_names_tuple_progress);
        PyObject *const value = args[args_progress];
        if (PyUnicode_CompareWithASCIIString(key, "dtype") == 0 && !dtype_obj) { dtype_obj = value; }
        else if (PyUnicode_CompareWithASCIIString(key, "out") == 0 && !out_obj) { out_obj = value; }
        else if (PyUnicode_CompareWithASCIIString(key, "alpha") == 0 && !alpha_obj) { alpha_obj = value; }
        else if (PyUnicode_CompareWithASCIIString(key, "beta") == 0 && !beta_obj) { beta_obj = value; }
        else if (!parse_dispatch_keyword(key, value, &capabilities, &stream)) return NULL;
    }

    // Convert `dtype_obj` to `dtype`
    if (dtype_obj && dtype_obj != Py_None) {
        dtype = nk_py_dtype_from_object(dtype_obj);
        if (dtype == nk_dtype_unknown_k) return NULL;
    }

    PyObject *const operands[] = {a_obj, b_obj, alpha_obj, beta_obj};
    int const on_gpu = dispatch_device(operands, 4, out_obj, "blend", &capabilities, &stream);
    if (on_gpu < 0) return NULL;

    // Acquire the (N-D, possibly strided) input buffers.
    if (!nk_py_buffer_from_object(a_obj, PyBUF_RECORDS_RO, on_gpu, &a_buffer, &a_backing) ||
        !nk_py_buffer_from_object(b_obj, PyBUF_RECORDS_RO, on_gpu, &b_buffer, &b_backing))
        goto cleanup;
    if (a_buffer.ndim > NUMKONG_TENSOR_MAX_RANK) {
        PyErr_Format(PyExc_ValueError, "Tensor rank %d exceeds maximum supported rank %d", a_buffer.ndim,
                     NUMKONG_TENSOR_MAX_RANK);
        goto cleanup;
    }
    if (!buffers_shapes_match(&a_buffer, &b_buffer)) goto cleanup;
    if (!check_item_size(dtype, a_buffer.itemsize) || !check_item_size(dtype, b_buffer.itemsize)) goto cleanup;

    // Without a `dtype` override, both operands must share one known dtype; with it, both are reinterpreted.
    if (dtype == nk_dtype_unknown_k) {
        nk_dtype_t a_dtype = resolve_nk_dtype_in_py_buffer(&a_buffer);
        if (a_dtype == nk_dtype_unknown_k || a_dtype != resolve_nk_dtype_in_py_buffer(&b_buffer)) {
            PyErr_SetString(PyExc_TypeError,
                            "Input tensors must have matching, known dtypes, check with `X.__array_interface__`");
            goto cleanup;
        }
        dtype = a_dtype;
    }

    // Convert `alpha_obj` to `alpha_buf` and `beta_obj` to `beta_buf`
    nk_scalar_buffer_t alpha_buf, beta_buf;
    nk_scalar_buffer_t const *alpha = &alpha_buf, *beta = &beta_buf;
    {
        nk_dtype_t scalar_dtype = nk_each_scale_input_dtype(dtype);
        alpha_buf.f64 = 1.0, beta_buf.f64 = 1.0;
        if (on_gpu) {
            if (!each_device_scalar_(alpha_obj, scalar_dtype, "alpha", &alpha)) goto cleanup;
        }
        else if (alpha_obj) {
            if (!nk_py_scalar_buffer_from_object(alpha_obj, scalar_dtype, &alpha_buf)) goto cleanup;
        }
        else nk_unused_(nk_scalar_buffer_cast(&alpha_buf, nk_f64_k, &alpha_buf, scalar_dtype));
        if (on_gpu) {
            if (!each_device_scalar_(beta_obj, scalar_dtype, "beta", &beta)) goto cleanup;
        }
        else if (beta_obj) {
            if (!nk_py_scalar_buffer_from_object(beta_obj, scalar_dtype, &beta_buf)) goto cleanup;
        }
        else nk_unused_(nk_scalar_buffer_cast(&beta_buf, nk_f64_k, &beta_buf, scalar_dtype));
    }

    // Look up the kernel and the capability
    nk_each_blend_punned_t kernel = NULL;
    nk_capability_t capability = nk_cap_serial_k;
    if (!check_status(nk_find_kernel_punned(nk_kernel_each_blend_k, dtype, capabilities, (nk_kernel_punned_t *)&kernel,
                                            &capability)))
        goto cleanup;

    nk_byte_t *result_data = NULL;
    Py_ssize_t result_strides[NUMKONG_TENSOR_MAX_RANK];
    int contiguous_tail = 0;
    Py_buffer const *inputs[] = {&a_buffer, &b_buffer};
    if (!elementwise_prepare_out(out_obj, &out_buffer, &out_backing, inputs, 2, dtype, //
                                 &result_data, result_strides, &contiguous_tail, &return_obj, on_gpu))
        goto cleanup;

    {
        PyThreadState *gil = PyEval_SaveThread();
        each_nd_t nd = {.kernel = (nk_kernel_punned_t)kernel,
                        .stream = stream.handle,
                        .dtype = dtype,
                        .alpha = alpha,
                        .beta = beta,
                        .shape = a_buffer.shape,
                        .strides = {a_buffer.strides, b_buffer.strides, result_strides},
                        .data = {a_buffer.buf, b_buffer.buf, result_data},
                        .rank = (size_t)a_buffer.ndim,
                        .contiguous_tail = (size_t)contiguous_tail};
        nk_status_t const status = each_nd_run_(&nd, each_blend_slice_, stream.threads);
        PyEval_RestoreThread(gil);
        if (!check_status(status)) Py_CLEAR(return_obj);
    }
cleanup:
    PyBuffer_Release(&a_buffer);
    PyBuffer_Release(&b_buffer);
    PyBuffer_Release(&out_buffer);
    return return_obj;
}

char const doc_scale[] =                                                                                     //
    "scale($module, a, /, dtype=None, *, alpha=1, beta=0, out=None, capabilities=None, stream=None)\n--\n\n" //
    "Compute alpha × a + beta element-wise over a tensor of any rank.\n\n"                                   //
    "Args:\n"                                                                                                //
    "  a (Tensor): Input tensor of any rank.\n"                                                              //
    "  dtype (str or scalar type, optional): Input dtype to read `a` as, overriding the one\n"               //
    "    it reports.\n"                                                                                      //
    "  alpha (float or Tensor, optional): Multiplicative scale, 1 by default.\n"                             //
    "  beta (float or Tensor, optional): Additive offset, 0 by default.\n"                                   //
    "  out (Tensor, optional): Output tensor for the result.\n\n"                                            //
    "Returns:\n"                                                                                             //
    "  Tensor: The result if `out` is not provided.\n"                                                       //
    "  None: If `out` is provided.\n\n"                                                                      //
    "On a GPU, `out=` is required and `alpha` and `beta` are 0-D Tensors of the scale\n"                     //
    "dtype the device reads.";

PyObject *api_scale(PyObject *self, PyObject *const *args, Py_ssize_t const positional_args_count,
                    PyObject *args_names_tuple) {
    nk_unused_(self);
    PyObject *return_obj = NULL;

    // This function accepts up to 5 arguments:
    PyObject *a_obj = NULL;     // Required object, positional-only
    PyObject *dtype_obj = NULL; // Optional object, "dtype" keyword or positional
    PyObject *out_obj = NULL;   // Optional object, "out" keyword-only
    PyObject *alpha_obj = NULL; // Optional object, "alpha" keyword-only
    PyObject *beta_obj = NULL;  // Optional object, "beta" keyword-only

    // Once parsed, the arguments will be stored in these variables:

    nk_dtype_t dtype = nk_dtype_unknown_k;
    nk_capability_t capabilities = nk_cap_cpus_k;
    nk_stream_or_threads_t stream = {NULL, 0};

    Py_buffer a_buffer, out_buffer;
    nk_buffer_backing_t a_backing, out_backing;
    memset(&a_buffer, 0, sizeof(Py_buffer));
    memset(&out_buffer, 0, sizeof(Py_buffer));

    Py_ssize_t const args_names_count = args_names_tuple ? PyTuple_Size(args_names_tuple) : 0;
    Py_ssize_t const args_count = positional_args_count + args_names_count;
    if (args_count < 1 || args_count > 7) {
        PyErr_Format(PyExc_TypeError, "Function expects 1-7 arguments, got %zd", args_count);
        return NULL;
    }
    if (positional_args_count > 2) {
        PyErr_Format(PyExc_TypeError, "Only first 2 arguments can be positional, received %zd", positional_args_count);
        return NULL;
    }

    // Positional-only arguments (input vector)
    a_obj = args[0];

    // Positional or keyword arguments (dtype)
    if (positional_args_count == 2) dtype_obj = args[1];

    // The rest of the arguments must be checked in the keyword dictionary:
    for (Py_ssize_t args_names_tuple_progress = 0, args_progress = positional_args_count;
         args_names_tuple_progress < args_names_count; ++args_progress, ++args_names_tuple_progress) {
        PyObject *const key = PyTuple_GetItem(args_names_tuple, args_names_tuple_progress);
        PyObject *const value = args[args_progress];
        if (PyUnicode_CompareWithASCIIString(key, "dtype") == 0 && !dtype_obj) { dtype_obj = value; }
        else if (PyUnicode_CompareWithASCIIString(key, "out") == 0 && !out_obj) { out_obj = value; }
        else if (PyUnicode_CompareWithASCIIString(key, "alpha") == 0 && !alpha_obj) { alpha_obj = value; }
        else if (PyUnicode_CompareWithASCIIString(key, "beta") == 0 && !beta_obj) { beta_obj = value; }
        else if (!parse_dispatch_keyword(key, value, &capabilities, &stream)) return NULL;
    }

    // Convert `dtype_obj` to `dtype`
    if (dtype_obj && dtype_obj != Py_None) {
        dtype = nk_py_dtype_from_object(dtype_obj);
        if (dtype == nk_dtype_unknown_k) return NULL;
    }

    PyObject *const operands[] = {a_obj, alpha_obj, beta_obj};
    int const on_gpu = dispatch_device(operands, 3, out_obj, "scale", &capabilities, &stream);
    if (on_gpu < 0) return NULL;

    // Acquire the (N-D, possibly strided) input buffer.
    if (!nk_py_buffer_from_object(a_obj, PyBUF_RECORDS_RO, on_gpu, &a_buffer, &a_backing)) return NULL;
    if (a_buffer.ndim > NUMKONG_TENSOR_MAX_RANK) {
        PyErr_Format(PyExc_ValueError, "Tensor rank %d exceeds maximum supported rank %d", a_buffer.ndim,
                     NUMKONG_TENSOR_MAX_RANK);
        goto cleanup;
    }

    if (!check_item_size(dtype, a_buffer.itemsize)) goto cleanup;
    if (dtype == nk_dtype_unknown_k) dtype = resolve_nk_dtype_in_py_buffer(&a_buffer);
    if (dtype == nk_dtype_unknown_k) {
        PyErr_SetString(PyExc_TypeError, "Input tensor must have a known dtype, check with `X.__array_interface__`");
        goto cleanup;
    }

    // Convert `alpha_obj` to `alpha_buf` and `beta_obj` to `beta_buf`
    nk_scalar_buffer_t alpha_buf, beta_buf;
    nk_scalar_buffer_t const *alpha = &alpha_buf, *beta = &beta_buf;
    {
        nk_dtype_t scalar_dtype = nk_each_scale_input_dtype(dtype);
        alpha_buf.f64 = 1.0, beta_buf.f64 = -0.0; // Preserve negative zeros unless the caller asks for a `beta`.
        if (on_gpu) {
            if (!each_device_scalar_(alpha_obj, scalar_dtype, "alpha", &alpha)) goto cleanup;
        }
        else if (alpha_obj) {
            if (!nk_py_scalar_buffer_from_object(alpha_obj, scalar_dtype, &alpha_buf)) goto cleanup;
        }
        else nk_unused_(nk_scalar_buffer_cast(&alpha_buf, nk_f64_k, &alpha_buf, scalar_dtype));
        if (on_gpu) {
            if (!each_device_scalar_(beta_obj, scalar_dtype, "beta", &beta)) goto cleanup;
        }
        else if (beta_obj) {
            if (!nk_py_scalar_buffer_from_object(beta_obj, scalar_dtype, &beta_buf)) goto cleanup;
        }
        else nk_unused_(nk_scalar_buffer_cast(&beta_buf, nk_f64_k, &beta_buf, scalar_dtype));
    }

    // Look up the kernel and the capability
    nk_each_scale_punned_t kernel = NULL;
    nk_capability_t capability = nk_cap_serial_k;
    if (!check_status(nk_find_kernel_punned(nk_kernel_each_scale_k, dtype, capabilities, (nk_kernel_punned_t *)&kernel,
                                            &capability)))
        goto cleanup;

    nk_byte_t *result_data = NULL;
    Py_ssize_t result_strides[NUMKONG_TENSOR_MAX_RANK];
    int contiguous_tail = 0;
    Py_buffer const *inputs[] = {&a_buffer};
    if (!elementwise_prepare_out(out_obj, &out_buffer, &out_backing, inputs, 1, dtype, //
                                 &result_data, result_strides, &contiguous_tail, &return_obj, on_gpu))
        goto cleanup;

    {
        PyThreadState *gil = PyEval_SaveThread();
        each_nd_t nd = {.kernel = (nk_kernel_punned_t)kernel,
                        .stream = stream.handle,
                        .dtype = dtype,
                        .alpha = alpha,
                        .beta = beta,
                        .shape = a_buffer.shape,
                        .strides = {a_buffer.strides, result_strides},
                        .data = {a_buffer.buf, result_data},
                        .rank = (size_t)a_buffer.ndim,
                        .contiguous_tail = (size_t)contiguous_tail};
        nk_status_t status = each_nd_run_(&nd, each_scale_slice_, stream.threads);
        PyEval_RestoreThread(gil);
        if (!check_status(status)) Py_CLEAR(return_obj);
    }
cleanup:
    PyBuffer_Release(&a_buffer);
    PyBuffer_Release(&out_buffer);
    return return_obj;
}

char const doc_rmsnorm[] =                                                                                 //
    "rmsnorm($module, x, /, gamma=None, *, out=None, groups=1, epsilon=1e-06, capabilities=None, "         //
    "stream=None)\n--\n\n"                                                                                 //
    "Grouped RMSNorm: y = x * rsqrt(mean(x^2) + epsilon) * gamma.\n\n"                                     //
    "Each row, spanning all axes but the last, holds `groups` independent `columns`-vectors, normalized\n" //
    "separately, where `columns = x.shape[-1] // groups`.\n\n"                                             //
    "Args:\n"                                                                                              //
    "  x (Tensor): Input of dtype float32, bfloat16, or e4m3; last axis contiguous.\n"                     //
    "  gamma (Tensor, optional): Per-column float32 gain of length `columns`; None for unit scale.\n"      //
    "  out (Tensor, optional): Output buffer of the shape and dtype of x; may alias x.\n"                  //
    "  groups (int, optional): Independent sub-vectors per row, 1 by default.\n"                           //
    "  epsilon (float, optional): Variance epsilon, 1e-6 by default.\n\n"                                  //
    "Notes:\n"                                                                                             //
    "  For e4m3, pass epsilon in code units and fold the output scale into gamma.\n\n"                     //
    "Returns:\n"                                                                                           //
    "  Tensor: The result if `out` is not provided.\n"                                                     //
    "  None: If `out` is provided.\n\n"                                                                    //
    "On a GPU, `out=` is required and every operand lives in memory the device reaches.";

PyObject *api_rmsnorm(PyObject *self, PyObject *const *args, Py_ssize_t const positional_args_count,
                      PyObject *args_names_tuple) {
    nk_unused_(self);
    PyObject *return_obj = NULL;
    PyObject *x_obj = NULL, *gamma_obj = NULL, *out_obj = NULL;
    PyObject *groups_obj = NULL, *epsilon_value = NULL;
    nk_capability_t capabilities = nk_cap_cpus_k;
    nk_stream_or_threads_t stream = {NULL, 0};

    Py_buffer x_buffer, gamma_buffer, out_buffer;
    nk_buffer_backing_t x_backing, gamma_backing, out_backing;
    memset(&x_buffer, 0, sizeof(Py_buffer));
    memset(&gamma_buffer, 0, sizeof(Py_buffer));
    memset(&out_buffer, 0, sizeof(Py_buffer));

    Py_ssize_t const args_names_count = args_names_tuple ? PyTuple_Size(args_names_tuple) : 0;
    Py_ssize_t const args_count = positional_args_count + args_names_count;
    if (args_count < 1 || args_count > 7) {
        PyErr_Format(PyExc_TypeError, "Function expects 1-7 arguments, got %zd", args_count);
        return NULL;
    }
    if (positional_args_count > 2) {
        PyErr_Format(PyExc_TypeError, "Only first 2 arguments can be positional, received %zd", positional_args_count);
        return NULL;
    }
    x_obj = args[0];
    if (positional_args_count == 2) gamma_obj = args[1];
    for (Py_ssize_t k = 0, p = positional_args_count; k < args_names_count; ++p, ++k) {
        PyObject *const key = PyTuple_GetItem(args_names_tuple, k);
        PyObject *const value = args[p];
        if (PyUnicode_CompareWithASCIIString(key, "gamma") == 0 && !gamma_obj) gamma_obj = value;
        else if (PyUnicode_CompareWithASCIIString(key, "out") == 0 && !out_obj) out_obj = value;
        else if (PyUnicode_CompareWithASCIIString(key, "groups") == 0 && !groups_obj) groups_obj = value;
        else if (PyUnicode_CompareWithASCIIString(key, "epsilon") == 0 && !epsilon_value) epsilon_value = value;
        else if (!parse_dispatch_keyword(key, value, &capabilities, &stream)) return NULL;
    }

    nk_size_t groups = 1;
    nk_f32_t epsilon = 1e-6f;
    if (groups_obj) {
        long g = PyLong_AsLong(groups_obj);
        if (g <= 0) {
            if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "groups must be positive");
            return NULL;
        }
        groups = (nk_size_t)g;
    }
    if (epsilon_value) {
        double e = PyFloat_AsDouble(epsilon_value);
        if (PyErr_Occurred()) return NULL;
        epsilon = (nk_f32_t)e;
    }
    if (gamma_obj == Py_None) gamma_obj = NULL;
    PyObject *const operands[] = {x_obj, gamma_obj};
    int const on_gpu = dispatch_device(operands, 2, out_obj, "rmsnorm", &capabilities, &stream);
    if (on_gpu < 0) return NULL;

    if (!nk_py_buffer_from_object(x_obj, PyBUF_RECORDS_RO, on_gpu, &x_buffer, &x_backing)) return NULL;
    if (x_buffer.ndim < 1 || x_buffer.ndim > NUMKONG_TENSOR_MAX_RANK) {
        PyErr_Format(PyExc_ValueError, "Tensor rank %d unsupported", x_buffer.ndim);
        goto cleanup;
    }
    nk_dtype_t dtype = resolve_nk_dtype_in_py_buffer(&x_buffer);
    if (dtype != nk_f32_k && dtype != nk_bf16_k && dtype != nk_e4m3_k) {
        PyErr_Format(PyExc_TypeError, "rmsnorm supports f32, bf16, e4m3; got '%s'", nk_dtype_python_name(dtype));
        goto cleanup;
    }
    size_t const elem = nk_dtype_bytes_per_value(dtype);
    nk_size_t rows, width, x_stride, y_stride, out_rows, out_width;
    if (!each_rows_of_(&x_buffer, dtype, "x", &rows, &width, &x_stride)) goto cleanup;
    if (groups == 0 || width % groups != 0) {
        PyErr_Format(PyExc_ValueError, "last axis (%zu) not divisible by groups (%zu)", (size_t)width, (size_t)groups);
        goto cleanup;
    }
    nk_size_t const columns = width / groups;

    nk_f32_t const *gamma_ptr = NULL;
    if (gamma_obj) {
        if (!nk_py_buffer_from_object(gamma_obj, PyBUF_RECORDS_RO, on_gpu, &gamma_buffer, &gamma_backing)) goto cleanup;
        nk_dtype_t gdt = resolve_nk_dtype_in_py_buffer(&gamma_buffer);
        if (gdt != nk_f32_k) {
            PyErr_SetString(PyExc_TypeError, "gamma must be float32");
            goto cleanup;
        }
        nk_size_t glen = gamma_buffer.ndim >= 1 ? (nk_size_t)gamma_buffer.shape[gamma_buffer.ndim - 1] : 0;
        if (glen != columns || (size_t)gamma_buffer.strides[gamma_buffer.ndim - 1] != sizeof(nk_f32_t)) {
            PyErr_Format(PyExc_ValueError, "gamma must be contiguous float32 of length columns=%zu", (size_t)columns);
            goto cleanup;
        }
        gamma_ptr = (nk_f32_t const *)gamma_buffer.buf;
    }

    nk_each_rmsnorm_punned_t kernel = NULL;
    nk_capability_t capability = nk_cap_serial_k;
    if (!check_status(nk_find_kernel_punned(nk_kernel_each_rmsnorm_k, dtype, capabilities,
                                            (nk_kernel_punned_t *)&kernel, &capability)))
        goto cleanup;

    nk_byte_t *result_data = NULL;
    Py_ssize_t result_strides[NUMKONG_TENSOR_MAX_RANK];
    int contiguous_tail = 0;
    Py_buffer const *inputs[] = {&x_buffer};
    if (!elementwise_prepare_out(out_obj, &out_buffer, &out_backing, inputs, 1, dtype, //
                                 &result_data, result_strides, &contiguous_tail, &return_obj, on_gpu))
        goto cleanup;
    y_stride = x_buffer.ndim >= 2 ? (nk_size_t)result_strides[x_buffer.ndim - 2] : 0;
    if (out_obj && out_obj != Py_None && !each_rows_of_(&out_buffer, dtype, "out", &out_rows, &out_width, &y_stride)) {
        Py_CLEAR(return_obj);
        goto cleanup;
    }

    {
        each_rmsnorm_t const call = {.split = {each_rmsnorm_slice_, rows, each_rows_tile(groups * columns)},
                                     .kernel = kernel,
                                     .x = x_buffer.buf,
                                     .gamma = gamma_ptr,
                                     .y = result_data,
                                     .groups = groups,
                                     .columns = columns,
                                     .x_stride = x_stride,
                                     .y_stride = y_stride,
                                     .epsilon = epsilon,
                                     .stream = stream.handle};
        // An output whose rows share bytes with another row keeps the tiles on one thread
        nk_size_t const output_value_bytes = nk_max_of_two((nk_size_t)nk_dtype_bytes_per_value(dtype), (nk_size_t)1);
        each_rows_span_t const input_spans[] = {{call.x, rows, groups * columns * elem, (Py_ssize_t)x_stride},
                                                {(nk_byte_t const *)call.gamma, 1, columns * sizeof(nk_f32_t), 0}};
        each_rows_span_t const output_span = {call.y, rows, groups * columns * output_value_bytes,
                                              (Py_ssize_t)y_stride};
        // Every row reads the whole gain, so no row may write over it
        if (each_rows_overlap(output_span, input_spans[1])) {
            PyErr_SetString(PyExc_ValueError, "out must stay apart from gamma");
            Py_CLEAR(return_obj);
            goto cleanup;
        }
        if (each_rows_shared(output_span, input_spans, 1)) stream.threads = 1;
        PyThreadState *gil = PyEval_SaveThread();
        nk_status_t const status = each_split_run(&call.split, stream.threads);
        PyEval_RestoreThread(gil);
        if (!check_status(status)) Py_CLEAR(return_obj);
    }
cleanup:
    PyBuffer_Release(&x_buffer);
    PyBuffer_Release(&gamma_buffer);
    PyBuffer_Release(&out_buffer);
    return return_obj;
}

char const doc_rmscast[] =                                                                                 //
    "rmscast($module, x, /, gamma=None, *, dtype, out=None, groups=1, epsilon=1e-06, "                     //
    "capabilities=None, stream=None)\n--\n\n"                                                              //
    "Grouped RMSNorm of dot products back into the dtype they multiplied:\n"                               //
    "y = x * rsqrt(mean(x^2) + epsilon) * gamma, rounded like the cast into `dtype`.\n\n"                  //
    "Each row, spanning all axes but the last, holds `groups` independent `columns`-vectors, normalized\n" //
    "separately, where `columns = x.shape[-1] // groups`.\n\n"                                             //
    "Args:\n"                                                                                              //
    "  x (Tensor): Dot products with a contiguous last axis: float32 for bfloat16, float16, e4m3,\n"       //
    "    e5m2, e2m3 and e3m2 outputs, float64 for float32, int32 for int8, uint32 for uint8.\n"            //
    "  gamma (Tensor, optional): Per-column float32 gain of length `columns`; None for unit scale.\n"      //
    "  dtype (str or scalar type): Output dtype, which names the dtype `x` must have:\n"                   //
    "    bfloat16, float16, e4m3, e5m2, e2m3, e3m2, float32, int8 or uint8.\n"                             //
    "  out (Tensor, optional): Output buffer of the shape of x and of `dtype`.\n"                          //
    "  groups (int, optional): Independent sub-vectors per row, 1 by default.\n"                           //
    "  epsilon (float, optional): Variance epsilon, added to the mean square of the raw\n"                 //
    "    input, 1e-6 by default.\n\n"                                                                      //
    "Notes:\n"                                                                                             //
    "  Integer outputs round to nearest even and saturate, with gamma carrying the quantization\n"         //
    "  scale; uint8 suits only non-negative activations.\n\n"                                              //
    "Returns:\n"                                                                                           //
    "  Tensor: The result if `out` is not provided.\n"                                                     //
    "  None: If `out` is provided.\n\n"                                                                    //
    "On a GPU, `out=` is required and every operand lives in memory the device reaches.";

PyObject *api_rmscast(PyObject *self, PyObject *const *args, Py_ssize_t const positional_args_count,
                      PyObject *args_names_tuple) {
    nk_unused_(self);
    PyObject *return_obj = NULL;
    PyObject *x_obj = NULL, *gamma_obj = NULL, *dtype_obj = NULL, *out_obj = NULL;
    PyObject *groups_obj = NULL, *epsilon_value = NULL;
    nk_capability_t capabilities = nk_cap_cpus_k;
    nk_stream_or_threads_t stream = {NULL, 0};

    Py_buffer x_buffer, gamma_buffer, out_buffer;
    nk_buffer_backing_t x_backing, gamma_backing, out_backing;
    memset(&x_buffer, 0, sizeof(Py_buffer));
    memset(&gamma_buffer, 0, sizeof(Py_buffer));
    memset(&out_buffer, 0, sizeof(Py_buffer));

    Py_ssize_t const args_names_count = args_names_tuple ? PyTuple_Size(args_names_tuple) : 0;
    Py_ssize_t const args_count = positional_args_count + args_names_count;
    if (args_count < 2 || args_count > 8) {
        PyErr_Format(PyExc_TypeError, "Function expects 2-8 arguments, got %zd", args_count);
        return NULL;
    }
    if (positional_args_count > 2) {
        PyErr_Format(PyExc_TypeError, "Only first 2 arguments can be positional, received %zd", positional_args_count);
        return NULL;
    }
    x_obj = args[0];
    if (positional_args_count == 2) gamma_obj = args[1];
    for (Py_ssize_t k = 0, p = positional_args_count; k < args_names_count; ++p, ++k) {
        PyObject *const key = PyTuple_GetItem(args_names_tuple, k);
        PyObject *const value = args[p];
        if (PyUnicode_CompareWithASCIIString(key, "gamma") == 0 && !gamma_obj) gamma_obj = value;
        else if (PyUnicode_CompareWithASCIIString(key, "dtype") == 0 && !dtype_obj) dtype_obj = value;
        else if (PyUnicode_CompareWithASCIIString(key, "out") == 0 && !out_obj) out_obj = value;
        else if (PyUnicode_CompareWithASCIIString(key, "groups") == 0 && !groups_obj) groups_obj = value;
        else if (PyUnicode_CompareWithASCIIString(key, "epsilon") == 0 && !epsilon_value) epsilon_value = value;
        else if (!parse_dispatch_keyword(key, value, &capabilities, &stream)) return NULL;
    }
    if (!dtype_obj) {
        PyErr_SetString(PyExc_TypeError, "rmscast requires the output `dtype`");
        return NULL;
    }
    nk_dtype_t const dtype = nk_py_dtype_from_object(dtype_obj);
    if (dtype == nk_dtype_unknown_k) return NULL;
    // Block-scaled kernels take a reference to codes and scales, which no output buffer carries
    if (nk_dtype_is_block_scaled(dtype)) {
        PyErr_Format(PyExc_TypeError, "rmscast into '%s' takes codes and scales", nk_dtype_python_name(dtype));
        return NULL;
    }

    nk_size_t groups = 1;
    nk_f32_t epsilon = 1e-6f;
    if (groups_obj) {
        long g = PyLong_AsLong(groups_obj);
        if (g <= 0) {
            if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "groups must be positive");
            return NULL;
        }
        groups = (nk_size_t)g;
    }
    if (epsilon_value) {
        double e = PyFloat_AsDouble(epsilon_value);
        if (PyErr_Occurred()) return NULL;
        epsilon = (nk_f32_t)e;
    }
    if (gamma_obj == Py_None) gamma_obj = NULL;
    PyObject *const operands[] = {x_obj, gamma_obj};
    int const on_gpu = dispatch_device(operands, 2, out_obj, "rmscast", &capabilities, &stream);
    if (on_gpu < 0) return NULL;

    if (!nk_py_buffer_from_object(x_obj, PyBUF_RECORDS_RO, on_gpu, &x_buffer, &x_backing)) return NULL;
    if (x_buffer.ndim < 1 || x_buffer.ndim > NUMKONG_TENSOR_MAX_RANK) {
        PyErr_Format(PyExc_ValueError, "Tensor rank %d unsupported", x_buffer.ndim);
        goto cleanup;
    }
    nk_dtype_t const input_dtype = resolve_nk_dtype_in_py_buffer(&x_buffer);
    if (input_dtype != nk_dot_output_dtype(dtype)) {
        PyErr_Format(PyExc_TypeError, "rmscast into '%s' reads '%s'; got '%s'", nk_dtype_python_name(dtype),
                     nk_dtype_python_name(nk_dot_output_dtype(dtype)), nk_dtype_python_name(input_dtype));
        goto cleanup;
    }
    size_t const elem = nk_dtype_bytes_per_value(input_dtype);
    nk_size_t rows, width, x_stride, y_stride, out_rows, out_width;
    if (!each_rows_of_(&x_buffer, input_dtype, "x", &rows, &width, &x_stride)) goto cleanup;
    if (width % groups != 0) {
        PyErr_Format(PyExc_ValueError, "last axis (%zu) not divisible by groups (%zu)", (size_t)width, (size_t)groups);
        goto cleanup;
    }
    nk_size_t const columns = width / groups;

    nk_f32_t const *gamma_ptr = NULL;
    if (gamma_obj) {
        if (!nk_py_buffer_from_object(gamma_obj, PyBUF_RECORDS_RO, on_gpu, &gamma_buffer, &gamma_backing)) goto cleanup;
        if (resolve_nk_dtype_in_py_buffer(&gamma_buffer) != nk_f32_k) {
            PyErr_SetString(PyExc_TypeError, "gamma must be float32");
            goto cleanup;
        }
        nk_size_t glen = gamma_buffer.ndim >= 1 ? (nk_size_t)gamma_buffer.shape[gamma_buffer.ndim - 1] : 0;
        if (glen != columns || (size_t)gamma_buffer.strides[gamma_buffer.ndim - 1] != sizeof(nk_f32_t)) {
            PyErr_Format(PyExc_ValueError, "gamma must be contiguous float32 of length columns=%zu", (size_t)columns);
            goto cleanup;
        }
        gamma_ptr = (nk_f32_t const *)gamma_buffer.buf;
    }

    nk_each_rmsnorm_punned_t kernel = NULL;
    nk_capability_t capability = nk_cap_serial_k;
    if (!check_status(nk_find_kernel_punned(nk_kernel_each_rmscast_k, dtype, capabilities,
                                            (nk_kernel_punned_t *)&kernel, &capability)))
        goto cleanup;

    nk_byte_t *result_data = NULL;
    Py_ssize_t result_strides[NUMKONG_TENSOR_MAX_RANK];
    int contiguous_tail = 0;
    Py_buffer const *inputs[] = {&x_buffer};
    if (!elementwise_prepare_out(out_obj, &out_buffer, &out_backing, inputs, 1, dtype, //
                                 &result_data, result_strides, &contiguous_tail, &return_obj, on_gpu))
        goto cleanup;
    y_stride = x_buffer.ndim >= 2 ? (nk_size_t)result_strides[x_buffer.ndim - 2] : 0;
    if (out_obj && out_obj != Py_None && !each_rows_of_(&out_buffer, dtype, "out", &out_rows, &out_width, &y_stride)) {
        Py_CLEAR(return_obj);
        goto cleanup;
    }

    {
        each_rmsnorm_t const call = {.split = {each_rmsnorm_slice_, rows, each_rows_tile(groups * columns)},
                                     .kernel = kernel,
                                     .x = x_buffer.buf,
                                     .gamma = gamma_ptr,
                                     .y = result_data,
                                     .groups = groups,
                                     .columns = columns,
                                     .x_stride = x_stride,
                                     .y_stride = y_stride,
                                     .epsilon = epsilon,
                                     .stream = stream.handle};
        // An output whose rows share bytes with another row keeps the tiles on one thread
        nk_size_t const output_value_bytes = nk_max_of_two((nk_size_t)nk_dtype_bytes_per_value(dtype), (nk_size_t)1);
        each_rows_span_t const input_spans[] = {{call.x, rows, groups * columns * elem, (Py_ssize_t)x_stride},
                                                {(nk_byte_t const *)call.gamma, 1, columns * sizeof(nk_f32_t), 0}};
        each_rows_span_t const output_span = {call.y, rows, groups * columns * output_value_bytes,
                                              (Py_ssize_t)y_stride};
        // Every row reads the whole gain, so no row may write over it
        if (each_rows_overlap(output_span, input_spans[1])) {
            PyErr_SetString(PyExc_ValueError, "out must stay apart from gamma");
            Py_CLEAR(return_obj);
            goto cleanup;
        }
        if (each_rows_shared(output_span, input_spans, 1)) stream.threads = 1;
        PyThreadState *gil = PyEval_SaveThread();
        nk_status_t const status = each_split_run(&call.split, stream.threads);
        PyEval_RestoreThread(gil);
        if (!check_status(status)) Py_CLEAR(return_obj);
    }
cleanup:
    PyBuffer_Release(&x_buffer);
    PyBuffer_Release(&gamma_buffer);
    PyBuffer_Release(&out_buffer);
    return return_obj;
}

char const doc_swiglu[] =                                                                       //
    "swiglu($module, gate, /, up=None, *, out=None, gate_scale=1.0, output_scale=1.0, "         //
    "capabilities=None, stream=None)\n--\n\n"                                                   //
    "Fused SwiGLU: y = silu(gate_scale * gate) * up * output_scale.\n\n"                        //
    "With up=None this reduces to plain SiLU: y = silu(gate_scale * gate) * output_scale.\n\n"  //
    "Args:\n"                                                                                   //
    "  gate (Tensor): Gate input of dtype float32, bfloat16, or e4m3; last axis contiguous.\n"  //
    "  up (Tensor, optional): Up input, same shape/dtype as gate; None for plain SiLU.\n"       //
    "  out (Tensor, optional): Output buffer of the shape and dtype of gate; may alias gate.\n" //
    "  gate_scale (float, optional): Tensor scale of gate, 1.0 by default.\n"                   //
    "  output_scale (float, optional): Multiplier on the result, 1.0 by default.\n\n"           //
    "Returns:\n"                                                                                //
    "  Tensor: The result if `out` is not provided.\n"                                          //
    "  None: If `out` is provided.\n\n"                                                         //
    "On a GPU, `out=` is required and every operand lives in memory the device reaches.";

PyObject *api_swiglu(PyObject *self, PyObject *const *args, Py_ssize_t const positional_args_count,
                     PyObject *args_names_tuple) {
    nk_unused_(self);
    PyObject *return_obj = NULL;
    PyObject *gate_obj = NULL, *up_obj = NULL, *out_obj = NULL, *gate_scale_value = NULL, *output_scale_value = NULL;
    nk_capability_t capabilities = nk_cap_cpus_k;
    nk_stream_or_threads_t stream = {NULL, 0};

    Py_buffer gate_buffer, up_buffer, out_buffer;
    nk_buffer_backing_t gate_backing, up_backing, out_backing;
    memset(&gate_buffer, 0, sizeof(Py_buffer));
    memset(&up_buffer, 0, sizeof(Py_buffer));
    memset(&out_buffer, 0, sizeof(Py_buffer));

    Py_ssize_t const args_names_count = args_names_tuple ? PyTuple_Size(args_names_tuple) : 0;
    Py_ssize_t const args_count = positional_args_count + args_names_count;
    if (args_count < 1 || args_count > 7) {
        PyErr_Format(PyExc_TypeError, "Function expects 1-7 arguments, got %zd", args_count);
        return NULL;
    }
    if (positional_args_count > 2) {
        PyErr_Format(PyExc_TypeError, "Only first 2 arguments can be positional, received %zd", positional_args_count);
        return NULL;
    }
    gate_obj = args[0];
    if (positional_args_count == 2) up_obj = args[1];
    for (Py_ssize_t k = 0, p = positional_args_count; k < args_names_count; ++p, ++k) {
        PyObject *const key = PyTuple_GetItem(args_names_tuple, k);
        PyObject *const value = args[p];
        if (PyUnicode_CompareWithASCIIString(key, "up") == 0 && !up_obj) up_obj = value;
        else if (PyUnicode_CompareWithASCIIString(key, "out") == 0 && !out_obj) out_obj = value;
        else if (PyUnicode_CompareWithASCIIString(key, "gate_scale") == 0 && !gate_scale_value)
            gate_scale_value = value;
        else if (PyUnicode_CompareWithASCIIString(key, "output_scale") == 0 && !output_scale_value)
            output_scale_value = value;
        else if (!parse_dispatch_keyword(key, value, &capabilities, &stream)) return NULL;
    }
    if (up_obj == Py_None) up_obj = NULL;

    nk_f32_t gate_scale = 1.0f, output_scale = 1.0f;
    if (gate_scale_value) {
        double s = PyFloat_AsDouble(gate_scale_value);
        if (PyErr_Occurred()) return NULL;
        gate_scale = (nk_f32_t)s;
    }
    if (output_scale_value) {
        double s = PyFloat_AsDouble(output_scale_value);
        if (PyErr_Occurred()) return NULL;
        output_scale = (nk_f32_t)s;
    }

    PyObject *const operands[] = {gate_obj, up_obj};
    int const on_gpu = dispatch_device(operands, 2, out_obj, "swiglu", &capabilities, &stream);
    if (on_gpu < 0) return NULL;

    if (!nk_py_buffer_from_object(gate_obj, PyBUF_RECORDS_RO, on_gpu, &gate_buffer, &gate_backing)) return NULL;
    if (gate_buffer.ndim < 1 || gate_buffer.ndim > NUMKONG_TENSOR_MAX_RANK) {
        PyErr_Format(PyExc_ValueError, "Tensor rank %d unsupported", gate_buffer.ndim);
        goto cleanup;
    }
    nk_dtype_t dtype = resolve_nk_dtype_in_py_buffer(&gate_buffer);
    if (dtype != nk_f32_k && dtype != nk_bf16_k && dtype != nk_e4m3_k) {
        PyErr_Format(PyExc_TypeError, "swiglu supports f32, bf16, e4m3; got '%s'", nk_dtype_python_name(dtype));
        goto cleanup;
    }
    nk_size_t rows, columns, gate_stride, y_stride, other_rows, other_columns;
    if (!each_rows_of_(&gate_buffer, dtype, "gate", &rows, &columns, &gate_stride)) goto cleanup;

    void const *up_ptr = NUMKONG_NULL;
    nk_size_t up_stride = 0;
    if (up_obj) {
        if (!nk_py_buffer_from_object(up_obj, PyBUF_RECORDS_RO, on_gpu, &up_buffer, &up_backing)) goto cleanup;
        if (!buffers_shapes_match(&gate_buffer, &up_buffer)) goto cleanup;
        if (resolve_nk_dtype_in_py_buffer(&up_buffer) != dtype) {
            PyErr_SetString(PyExc_TypeError, "up dtype must match gate dtype");
            goto cleanup;
        }
        if (!each_rows_of_(&up_buffer, dtype, "up", &other_rows, &other_columns, &up_stride)) goto cleanup;
        up_ptr = up_buffer.buf;
    }

    nk_each_swiglu_punned_t kernel = NULL;
    nk_capability_t capability = nk_cap_serial_k;
    if (!check_status(nk_find_kernel_punned(nk_kernel_each_swiglu_k, dtype, capabilities, (nk_kernel_punned_t *)&kernel,
                                            &capability)))
        goto cleanup;

    nk_byte_t *result_data = NULL;
    Py_ssize_t result_strides[NUMKONG_TENSOR_MAX_RANK];
    int contiguous_tail = 0;
    Py_buffer const *inputs[] = {&gate_buffer};
    if (!elementwise_prepare_out(out_obj, &out_buffer, &out_backing, inputs, 1, dtype, //
                                 &result_data, result_strides, &contiguous_tail, &return_obj, on_gpu))
        goto cleanup;
    y_stride = gate_buffer.ndim >= 2 ? (nk_size_t)result_strides[gate_buffer.ndim - 2] : 0;
    if (out_obj && out_obj != Py_None &&
        !each_rows_of_(&out_buffer, dtype, "out", &other_rows, &other_columns, &y_stride)) {
        Py_CLEAR(return_obj);
        goto cleanup;
    }

    {
        each_swiglu_t const call = {.split = {each_swiglu_slice_, rows, each_rows_tile(columns)},
                                    .kernel = kernel,
                                    .gate = gate_buffer.buf,
                                    .up = up_ptr,
                                    .y = result_data,
                                    .columns = columns,
                                    .gate_stride = gate_stride,
                                    .up_stride = up_stride,
                                    .y_stride = y_stride,
                                    .gate_scale = gate_scale,
                                    .output_scale = output_scale,
                                    .stream = stream.handle};
        // An output whose rows share bytes with another row keeps the tiles on one thread
        nk_size_t const row_bytes = columns * nk_dtype_bytes_per_value(dtype);
        each_rows_span_t const input_spans[] = {{call.gate, rows, row_bytes, (Py_ssize_t)gate_stride},
                                                {call.up, rows, row_bytes, (Py_ssize_t)up_stride}};
        if (each_rows_shared((each_rows_span_t) {call.y, rows, row_bytes, (Py_ssize_t)y_stride}, input_spans, 2))
            stream.threads = 1;
        PyThreadState *gil = PyEval_SaveThread();
        nk_status_t const status = each_split_run(&call.split, stream.threads);
        PyEval_RestoreThread(gil);
        if (!check_status(status)) Py_CLEAR(return_obj);
    }
cleanup:
    PyBuffer_Release(&gate_buffer);
    PyBuffer_Release(&up_buffer);
    PyBuffer_Release(&out_buffer);
    return return_obj;
}

char const doc_add[] =                                                                                   //
    "add($module, a, b, /, *, out=None, a_dtype=None, b_dtype=None, out_dtype=None, capabilities=None, " //
    "stream=None)\n--\n\n"                                                                               //
    "Add two tensors of one shape, or a tensor and a scalar, element-wise.\n\n"                          //
    "Args:\n"                                                                                            //
    "  a (Tensor, float or int): First operand, a tensor or a scalar.\n"                                 //
    "  b (Tensor, float or int): Second operand, a tensor or a scalar.\n"                                //
    "  out (Tensor, optional): Output buffer for the result.\n"                                          //
    "  a_dtype (str or scalar type, optional): Input dtype to read `a` as, overriding the one\n"         //
    "    it reports. Raises TypeError if `a` is a number.\n"                                             //
    "  b_dtype (str or scalar type, optional): Input dtype to read `b` as, overriding the one\n"         //
    "    it reports. Raises TypeError if `b` is a number.\n"                                             //
    "  out_dtype (str or scalar type, optional): Override of the dtype of the result.\n\n"               //
    "Returns:\n"                                                                                         //
    "  Tensor: The result if `out` is not provided.\n"                                                   //
    "  None: If `out` is provided.\n\n"                                                                  //
    "Equivalent to: `a + b`.\n\n"                                                                        //
    "On a GPU, `out=` is required, and both operands are contiguous tensors of the dtype of `out`.";

/** Handle scalar + array addition: result = 1 * array + scalar. */
static PyObject *add_scalar_array(PyObject *array_obj, PyObject *scalar_obj, PyObject *out_obj, nk_dtype_t a_dtype,
                                  PyObject *out_dtype_obj, nk_capability_t capabilities,
                                  nk_stream_or_threads_t stream) {
    PyObject *return_obj = NULL;
    nk_byte_t *a_promoted = NULL;
    nk_byte_t *cast_staging = NULL;
    Py_buffer a_buffer, out_buffer;
    nk_buffer_backing_t a_backing, out_backing;
    memset(&a_buffer, 0, sizeof(Py_buffer));
    memset(&out_buffer, 0, sizeof(Py_buffer));

    if (!nk_py_buffer_from_object(array_obj, PyBUF_RECORDS_RO, 0, &a_buffer, &a_backing)) return NULL;
    if (a_buffer.ndim > NUMKONG_TENSOR_MAX_RANK) {
        PyErr_Format(PyExc_ValueError, "Tensor rank %d exceeds maximum supported rank %d", a_buffer.ndim,
                     NUMKONG_TENSOR_MAX_RANK);
        goto cleanup;
    }
    if (!check_item_size(a_dtype, a_buffer.itemsize)) goto cleanup;
    if (out_obj && !get_out_buffer(out_obj, &out_buffer, &out_backing, 0)) goto cleanup;
    if (out_obj && !buffers_shapes_match(&a_buffer, &out_buffer)) goto cleanup;

    if (a_dtype == nk_dtype_unknown_k) a_dtype = resolve_nk_dtype_in_py_buffer(&a_buffer);
    nk_dtype_t const dtype = each_compute_dtype_(a_dtype, a_dtype, out_dtype_obj);
    if (dtype == nk_dtype_unknown_k) goto cleanup;

    nk_each_scale_punned_t scale_kernel = NULL;
    nk_capability_t capability = nk_cap_serial_k;
    if (!check_status(nk_find_kernel_punned(nk_kernel_each_scale_k, dtype, capabilities,
                                            (nk_kernel_punned_t *)&scale_kernel, &capability)))
        goto cleanup;

    nk_scalar_buffer_t alpha_buf, beta_buf;
    alpha_buf.f64 = 1.0;
    nk_dtype_t scalar_dtype = nk_each_scale_input_dtype(dtype);
    nk_unused_(nk_scalar_buffer_cast(&alpha_buf, nk_f64_k, &alpha_buf, scalar_dtype));
    if (!nk_py_scalar_buffer_from_object(scalar_obj, scalar_dtype, &beta_buf)) goto cleanup;

    size_t const element_size = nk_dtype_bytes_per_value(dtype);
    nk_size_t total_elements = 1;
    for (int dim = 0; dim < a_buffer.ndim; dim++)
        if (!nk_size_mul_checked_(total_elements, (nk_size_t)a_buffer.shape[dim], &total_elements)) {
            PyErr_SetString(PyExc_OverflowError, "tensor element count overflows size_t");
            goto cleanup;
        }

    // The kernel walks strides itself, so only another dtype needs a copy
    Py_buffer input = a_buffer;
    Py_ssize_t promoted_strides[NUMKONG_TENSOR_MAX_RANK];
    if (a_dtype != dtype) {
        a_promoted = ensure_contiguous_buffer(a_buffer.buf, a_dtype, dtype, (size_t)a_buffer.ndim, a_buffer.shape,
                                              a_buffer.strides, total_elements, capabilities);
        if (!a_promoted) goto cleanup;
        compute_contiguous_strides((size_t)a_buffer.ndim, a_buffer.shape, dtype, promoted_strides);
        input.buf = a_promoted, input.itemsize = (Py_ssize_t)element_size, input.strides = promoted_strides;
    }

    nk_byte_t *result_data = NULL;
    Py_ssize_t result_strides[NUMKONG_TENSOR_MAX_RANK];
    nk_dtype_t out_buffer_dtype = nk_dtype_unknown_k;
    Py_buffer const *input_buffers[] = {&input};
    int contiguous_tail = shared_contiguous_tail_dimensions(input_buffers, 1, a_buffer.ndim);

    // nk.add(np.int16([1,2,3]), 5) → returns new Tensor(int16)
    if (!out_obj) {
        Tensor *result_tensor = Tensor_new(dtype, (size_t)a_buffer.ndim, a_buffer.shape);
        if (!result_tensor) goto cleanup;
        return_obj = (PyObject *)result_tensor;
        result_data = result_tensor->data;
        compute_contiguous_strides((size_t)a_buffer.ndim, a_buffer.shape, dtype, result_strides);
    }
    // nk.add(np.int16([1,2,3]), 5, out=np.zeros(3, dtype=np.float64))
    // → kernel computes int16, then casts int16→float64 into output buffer
    else if ((out_buffer_dtype = resolve_nk_dtype_in_py_buffer(&out_buffer)) != nk_dtype_unknown_k &&
             out_buffer_dtype != dtype) {
        if (!validate_cast_writeback_target(&out_buffer, out_buffer_dtype)) goto cleanup;
        cast_staging = PyMem_Malloc(total_elements * element_size + NUMKONG_TENSOR_PADDING_);
        if (!cast_staging) {
            PyErr_NoMemory();
            goto cleanup;
        }
        result_data = cast_staging;
        compute_contiguous_strides((size_t)a_buffer.ndim, a_buffer.shape, dtype, result_strides);
        return_obj = Py_None;
        Py_INCREF(Py_None);
    }
    // nk.add(np.float32([1,2,3]), 5.0, out=np.zeros(3, dtype=np.float32))
    // → kernel writes float32 directly into output buffer; output may be non-contiguous
    else {
        result_data = out_buffer.buf;
        for (int dim = 0; dim < a_buffer.ndim; ++dim) result_strides[dim] = out_buffer.strides[dim];
        Py_buffer const *both_buffers[] = {&input, &out_buffer};
        contiguous_tail = shared_contiguous_tail_dimensions(both_buffers, 2, a_buffer.ndim);
        return_obj = Py_None;
        Py_INCREF(Py_None);
    }

    PyThreadState *gil = PyEval_SaveThread();
    each_nd_t nd = {.kernel = (nk_kernel_punned_t)scale_kernel,
                    .stream = stream.handle,
                    .dtype = dtype,
                    .alpha = &alpha_buf,
                    .beta = &beta_buf,
                    .shape = a_buffer.shape,
                    .strides = {input.strides, result_strides},
                    .data = {input.buf, result_data},
                    .rank = (size_t)a_buffer.ndim,
                    .contiguous_tail = (size_t)contiguous_tail};
    nk_status_t status = each_nd_run_(&nd, each_scale_slice_, stream.threads);
    if (status == nk_success_k && cast_staging)
        status = flush_cast_staging(cast_staging, dtype, &out_buffer, out_buffer_dtype, capabilities);
    PyEval_RestoreThread(gil);
    if (!check_status(status)) Py_CLEAR(return_obj);

cleanup:
    if (cast_staging) PyMem_Free(cast_staging);
    PyMem_Free(a_promoted);
    PyBuffer_Release(&a_buffer);
    PyBuffer_Release(&out_buffer);
    return return_obj;
}

/** Handle array + array addition using sum kernel with dtype promotion. */
static PyObject *add_array_array(PyObject *a_obj, PyObject *b_obj, PyObject *out_obj, nk_dtype_t a_dtype,
                                 nk_dtype_t b_dtype, PyObject *out_dtype_obj, nk_capability_t capabilities,
                                 nk_stream_or_threads_t stream, int on_gpu) {
    PyObject *return_obj = NULL;
    nk_byte_t *a_promoted = NULL;
    nk_byte_t *b_promoted = NULL;
    nk_byte_t *cast_staging = NULL;

    Py_buffer a_buffer, b_buffer, out_buffer;
    nk_buffer_backing_t a_backing, b_backing, out_backing;
    memset(&a_buffer, 0, sizeof(Py_buffer));
    memset(&b_buffer, 0, sizeof(Py_buffer));
    memset(&out_buffer, 0, sizeof(Py_buffer));

    if (!nk_py_buffer_from_object(a_obj, PyBUF_RECORDS_RO, on_gpu, &a_buffer, &a_backing)) return NULL;
    if (a_buffer.ndim > NUMKONG_TENSOR_MAX_RANK) {
        PyErr_Format(PyExc_ValueError, "Tensor rank %d exceeds maximum supported rank %d", a_buffer.ndim,
                     NUMKONG_TENSOR_MAX_RANK);
        goto cleanup;
    }
    if (!nk_py_buffer_from_object(b_obj, PyBUF_RECORDS_RO, on_gpu, &b_buffer, &b_backing)) goto cleanup;
    if (!check_item_size(a_dtype, a_buffer.itemsize) || !check_item_size(b_dtype, b_buffer.itemsize)) goto cleanup;
    if (out_obj && !get_out_buffer(out_obj, &out_buffer, &out_backing, on_gpu)) goto cleanup;

    if (!buffers_shapes_match(&a_buffer, &b_buffer)) goto cleanup;
    if (out_obj && !buffers_shapes_match(&a_buffer, &out_buffer)) goto cleanup;

    if (a_dtype == nk_dtype_unknown_k) a_dtype = resolve_nk_dtype_in_py_buffer(&a_buffer);
    if (b_dtype == nk_dtype_unknown_k) b_dtype = resolve_nk_dtype_in_py_buffer(&b_buffer);
    nk_dtype_t const dtype = each_compute_dtype_(a_dtype, b_dtype, out_dtype_obj);
    if (dtype == nk_dtype_unknown_k) goto cleanup;
    // Promotion, strided gathers and cast outputs stage in host memory a GPU cannot read
    if (on_gpu && (a_dtype != dtype || b_dtype != dtype || resolve_nk_dtype_in_py_buffer(&out_buffer) != dtype ||
                   !strides_are_c_contiguous(dtype, a_buffer.ndim, a_buffer.shape, a_buffer.strides) ||
                   !strides_are_c_contiguous(dtype, b_buffer.ndim, b_buffer.shape, b_buffer.strides))) {
        PyErr_SetString(PyExc_ValueError, "add on a GPU needs contiguous a and b in the dtype of out");
        goto cleanup;
    }

    nk_each_add_punned_t add_kernel = NULL;
    nk_capability_t capability = nk_cap_serial_k;
    if (!check_status(nk_find_kernel_punned(nk_kernel_each_add_k, dtype, capabilities,
                                            (nk_kernel_punned_t *)&add_kernel, &capability)))
        goto cleanup;

    int const rank = a_buffer.ndim;
    nk_size_t total_elements = 1;
    for (int dim = 0; dim < rank; dim++)
        if (!nk_size_mul_checked_(total_elements, (nk_size_t)a_buffer.shape[dim], &total_elements)) {
            PyErr_SetString(PyExc_OverflowError, "tensor element count overflows size_t");
            goto cleanup;
        }

    a_promoted = ensure_contiguous_buffer(a_buffer.buf, a_dtype, dtype, rank, a_buffer.shape, a_buffer.strides,
                                          total_elements, capabilities);
    if (!a_promoted) goto cleanup;
    b_promoted = ensure_contiguous_buffer(b_buffer.buf, b_dtype, dtype, rank, a_buffer.shape, b_buffer.strides,
                                          total_elements, capabilities);
    if (!b_promoted) goto cleanup;

    size_t const element_size = nk_dtype_bytes_per_value(dtype);
    Py_ssize_t promoted_strides[NUMKONG_TENSOR_MAX_RANK];
    compute_contiguous_strides((size_t)rank, a_buffer.shape, dtype, promoted_strides);

    nk_byte_t *result_data = NULL;
    Py_ssize_t result_strides[NUMKONG_TENSOR_MAX_RANK];
    nk_dtype_t out_buffer_dtype = nk_dtype_unknown_k;
    int contiguous_tail = rank;

    // nk.add(np.int16([1,2,3]), np.uint16([4,5,6]))
    // → promotes to int32, returns new Tensor(int32)
    if (!out_obj) {
        Tensor *result_tensor = Tensor_new(dtype, (size_t)rank, a_buffer.shape);
        if (!result_tensor) goto cleanup;
        return_obj = (PyObject *)result_tensor;
        result_data = result_tensor->data;
        memcpy(result_strides, promoted_strides, rank * sizeof(Py_ssize_t));
    }
    // nk.add(np.int16([1,2,3]), np.uint16([4,5,6]), out=np.zeros(3, dtype=np.float64))
    // → kernel computes int32, then casts int32→float64 into output buffer
    else if ((out_buffer_dtype = resolve_nk_dtype_in_py_buffer(&out_buffer)) != nk_dtype_unknown_k &&
             out_buffer_dtype != dtype) {
        if (!validate_cast_writeback_target(&out_buffer, out_buffer_dtype)) goto cleanup;
        cast_staging = PyMem_Malloc(total_elements * element_size + NUMKONG_TENSOR_PADDING_);
        if (!cast_staging) {
            PyErr_NoMemory();
            goto cleanup;
        }
        result_data = cast_staging;
        memcpy(result_strides, promoted_strides, rank * sizeof(Py_ssize_t));
        return_obj = Py_None;
        Py_INCREF(Py_None);
    }
    // nk.add(np.float32([1,2,3]), np.float32([4,5,6]), out=np.zeros(3, dtype=np.float32))
    // → kernel writes float32 directly into output buffer; output may be non-contiguous
    else {
        result_data = out_buffer.buf;
        for (int dim = 0; dim < rank; dim++) result_strides[dim] = out_buffer.strides[dim];
        Py_buffer const *out_buffers[] = {&out_buffer};
        contiguous_tail = shared_contiguous_tail_dimensions(out_buffers, 1, rank);
        return_obj = Py_None;
        Py_INCREF(Py_None);
    }

    PyThreadState *gil = PyEval_SaveThread();
    each_nd_t nd = {.kernel = (nk_kernel_punned_t)add_kernel,
                    .stream = stream.handle,
                    .dtype = dtype,
                    .shape = a_buffer.shape,
                    .strides = {promoted_strides, promoted_strides, result_strides},
                    .data = {a_promoted, b_promoted, result_data},
                    .rank = (size_t)rank,
                    .contiguous_tail = (size_t)contiguous_tail};
    nk_status_t status = each_nd_run_(&nd, each_add_slice_, stream.threads);
    if (status == nk_success_k && cast_staging)
        status = flush_cast_staging(cast_staging, dtype, &out_buffer, out_buffer_dtype, capabilities);
    PyEval_RestoreThread(gil);
    if (!check_status(status)) Py_CLEAR(return_obj);

cleanup:
    if (cast_staging) PyMem_Free(cast_staging);
    if (a_promoted != a_buffer.buf) PyMem_Free(a_promoted);
    if (b_promoted != b_buffer.buf) PyMem_Free(b_promoted);
    PyBuffer_Release(&a_buffer);
    PyBuffer_Release(&b_buffer);
    PyBuffer_Release(&out_buffer);
    return return_obj;
}

PyObject *api_add(PyObject *self, PyObject *const *args, Py_ssize_t const positional_args_count,
                  PyObject *args_names_tuple) {
    nk_unused_(self);

    PyObject *a_obj = NULL, *b_obj = NULL;
    PyObject *out_obj = NULL, *a_dtype_obj = NULL, *b_dtype_obj = NULL, *out_dtype_obj = NULL;
    nk_capability_t capabilities = nk_cap_cpus_k;
    nk_stream_or_threads_t stream = {NULL, 0};

    Py_ssize_t const args_names_count = args_names_tuple ? PyTuple_Size(args_names_tuple) : 0;
    Py_ssize_t const args_count = positional_args_count + args_names_count;
    if (args_count < 2 || args_count > 8) {
        PyErr_Format(PyExc_TypeError, "Function expects 2-8 arguments, got %zd", args_count);
        return NULL;
    }
    if (positional_args_count > 2) {
        PyErr_Format(PyExc_TypeError, "Only first 2 arguments can be positional, received %zd", positional_args_count);
        return NULL;
    }

    a_obj = args[0];
    b_obj = args[1];

    for (Py_ssize_t args_names_tuple_progress = 0, args_progress = positional_args_count;
         args_names_tuple_progress < args_names_count; ++args_progress, ++args_names_tuple_progress) {
        PyObject *const key = PyTuple_GetItem(args_names_tuple, args_names_tuple_progress);
        PyObject *const value = args[args_progress];
        if (PyUnicode_CompareWithASCIIString(key, "out") == 0 && !out_obj) { out_obj = value; }
        else if (PyUnicode_CompareWithASCIIString(key, "a_dtype") == 0 && !a_dtype_obj) { a_dtype_obj = value; }
        else if (PyUnicode_CompareWithASCIIString(key, "b_dtype") == 0 && !b_dtype_obj) { b_dtype_obj = value; }
        else if (PyUnicode_CompareWithASCIIString(key, "out_dtype") == 0 && !out_dtype_obj) { out_dtype_obj = value; }
        else if (!parse_dispatch_keyword(key, value, &capabilities, &stream)) return NULL;
    }
    if (out_obj == Py_None) out_obj = NULL;

    int a_is_scalar = py_object_is_scalar(a_obj);
    int b_is_scalar = py_object_is_scalar(b_obj);

    if (a_is_scalar && b_is_scalar) {
        PyErr_SetString(PyExc_TypeError, "At least one argument must be an array");
        return NULL;
    }

    nk_dtype_t a_dtype = nk_dtype_unknown_k, b_dtype = nk_dtype_unknown_k;
    if (a_dtype_obj && a_dtype_obj != Py_None) {
        a_dtype = nk_py_dtype_from_object(a_dtype_obj);
        if (a_dtype == nk_dtype_unknown_k) return NULL;
    }
    if (b_dtype_obj && b_dtype_obj != Py_None) {
        b_dtype = nk_py_dtype_from_object(b_dtype_obj);
        if (b_dtype == nk_dtype_unknown_k) return NULL;
    }
    if ((a_is_scalar && a_dtype != nk_dtype_unknown_k) || (b_is_scalar && b_dtype != nk_dtype_unknown_k)) {
        PyErr_Format(PyExc_TypeError, "%s_dtype reads the bytes of an array, and a number has none",
                     a_is_scalar ? "a" : "b");
        return NULL;
    }

    // nk.add(5.0, np.float32([1,2,3])) → scalar + array
    if (a_is_scalar || b_is_scalar) {
        if (!check_cpu_dispatch(capabilities, &stream)) return NULL;
        PyObject *array_obj = a_is_scalar ? b_obj : a_obj;
        PyObject *scalar_obj = a_is_scalar ? a_obj : b_obj;
        return add_scalar_array(array_obj, scalar_obj, out_obj, a_is_scalar ? b_dtype : a_dtype, out_dtype_obj,
                                capabilities, stream);
    }

    // nk.add(np.float32([1,2,3]), np.float32([4,5,6])) → array + array
    PyObject *const operands[] = {a_obj, b_obj};
    int const on_gpu = dispatch_device(operands, 2, out_obj, "add", &capabilities, &stream);
    if (on_gpu < 0) return NULL;
    return add_array_array(a_obj, b_obj, out_obj, a_dtype, b_dtype, out_dtype_obj, capabilities, stream, on_gpu);
}

char const doc_multiply[] =                                                                      //
    "multiply($module, a, b, /, *, out=None, a_dtype=None, b_dtype=None, out_dtype=None, "       //
    "capabilities=None, stream=None)\n--\n\n"                                                    //
    "Multiply two tensors of one shape, or a tensor and a scalar, element-wise.\n\n"             //
    "Args:\n"                                                                                    //
    "  a (Tensor, float or int): First operand, a tensor or a scalar.\n"                         //
    "  b (Tensor, float or int): Second operand, a tensor or a scalar.\n"                        //
    "  out (Tensor, optional): Output buffer for the result.\n"                                  //
    "  a_dtype (str or scalar type, optional): Input dtype to read `a` as, overriding the one\n" //
    "    it reports. Raises TypeError if `a` is a number.\n"                                     //
    "  b_dtype (str or scalar type, optional): Input dtype to read `b` as, overriding the one\n" //
    "    it reports. Raises TypeError if `b` is a number.\n"                                     //
    "  out_dtype (str or scalar type, optional): Override of the dtype of the result.\n\n"       //
    "Returns:\n"                                                                                 //
    "  Tensor: The result if `out` is not provided.\n"                                           //
    "  None: If `out` is provided.\n\n"                                                          //
    "Equivalent to: `a * b`.";

/** Handle scalar * array multiplication: result = scalar * array + 0. */
static PyObject *multiply_scalar_array(PyObject *array_obj, PyObject *scalar_obj, PyObject *out_obj, nk_dtype_t a_dtype,
                                       PyObject *out_dtype_obj, nk_capability_t capabilities,
                                       nk_stream_or_threads_t stream) {
    PyObject *return_obj = NULL;
    nk_byte_t *a_promoted = NULL;
    nk_byte_t *cast_staging = NULL;
    Py_buffer a_buffer, out_buffer;
    nk_buffer_backing_t a_backing, out_backing;
    memset(&a_buffer, 0, sizeof(Py_buffer));
    memset(&out_buffer, 0, sizeof(Py_buffer));

    if (!nk_py_buffer_from_object(array_obj, PyBUF_RECORDS_RO, 0, &a_buffer, &a_backing)) return NULL;
    if (a_buffer.ndim > NUMKONG_TENSOR_MAX_RANK) {
        PyErr_Format(PyExc_ValueError, "Tensor rank %d exceeds maximum supported rank %d", a_buffer.ndim,
                     NUMKONG_TENSOR_MAX_RANK);
        goto cleanup;
    }
    if (!check_item_size(a_dtype, a_buffer.itemsize)) goto cleanup;
    if (out_obj && !get_out_buffer(out_obj, &out_buffer, &out_backing, 0)) goto cleanup;
    if (out_obj && !buffers_shapes_match(&a_buffer, &out_buffer)) goto cleanup;

    if (a_dtype == nk_dtype_unknown_k) a_dtype = resolve_nk_dtype_in_py_buffer(&a_buffer);
    nk_dtype_t const dtype = each_compute_dtype_(a_dtype, a_dtype, out_dtype_obj);
    if (dtype == nk_dtype_unknown_k) goto cleanup;

    nk_each_scale_punned_t scale_kernel = NULL;
    nk_capability_t capability = nk_cap_serial_k;
    if (!check_status(nk_find_kernel_punned(nk_kernel_each_scale_k, dtype, capabilities,
                                            (nk_kernel_punned_t *)&scale_kernel, &capability)))
        goto cleanup;

    nk_scalar_buffer_t alpha_buf, beta_buf;
    beta_buf.f64 = -0.0; // Preserve negative-zero products under round-to-nearest.
    nk_dtype_t scalar_dtype = nk_each_scale_input_dtype(dtype);
    if (!nk_py_scalar_buffer_from_object(scalar_obj, scalar_dtype, &alpha_buf)) goto cleanup;
    nk_unused_(nk_scalar_buffer_cast(&beta_buf, nk_f64_k, &beta_buf, scalar_dtype));

    size_t const element_size = nk_dtype_bytes_per_value(dtype);
    nk_size_t total_elements = 1;
    for (int dim = 0; dim < a_buffer.ndim; dim++)
        if (!nk_size_mul_checked_(total_elements, (nk_size_t)a_buffer.shape[dim], &total_elements)) {
            PyErr_SetString(PyExc_OverflowError, "tensor element count overflows size_t");
            goto cleanup;
        }

    // The kernel walks strides itself, so only another dtype needs a copy
    Py_buffer input = a_buffer;
    Py_ssize_t promoted_strides[NUMKONG_TENSOR_MAX_RANK];
    if (a_dtype != dtype) {
        a_promoted = ensure_contiguous_buffer(a_buffer.buf, a_dtype, dtype, (size_t)a_buffer.ndim, a_buffer.shape,
                                              a_buffer.strides, total_elements, capabilities);
        if (!a_promoted) goto cleanup;
        compute_contiguous_strides((size_t)a_buffer.ndim, a_buffer.shape, dtype, promoted_strides);
        input.buf = a_promoted, input.itemsize = (Py_ssize_t)element_size, input.strides = promoted_strides;
    }

    nk_byte_t *result_data = NULL;
    Py_ssize_t result_strides[NUMKONG_TENSOR_MAX_RANK];
    nk_dtype_t out_buffer_dtype = nk_dtype_unknown_k;
    Py_buffer const *input_buffers[] = {&input};
    int contiguous_tail = shared_contiguous_tail_dimensions(input_buffers, 1, a_buffer.ndim);

    // nk.multiply(np.float32([1,2,3]), 5.0) → returns new Tensor(float32)
    if (!out_obj) {
        Tensor *result_tensor = Tensor_new(dtype, (size_t)a_buffer.ndim, a_buffer.shape);
        if (!result_tensor) goto cleanup;
        return_obj = (PyObject *)result_tensor;
        result_data = result_tensor->data;
        compute_contiguous_strides((size_t)a_buffer.ndim, a_buffer.shape, dtype, result_strides);
    }
    // nk.multiply(np.int16([1,2,3]), 5, out=np.zeros(3, dtype=np.float64))
    // → kernel computes int16, then casts int16→float64 into output buffer
    else if ((out_buffer_dtype = resolve_nk_dtype_in_py_buffer(&out_buffer)) != nk_dtype_unknown_k &&
             out_buffer_dtype != dtype) {
        if (!validate_cast_writeback_target(&out_buffer, out_buffer_dtype)) goto cleanup;
        cast_staging = PyMem_Malloc(total_elements * element_size + NUMKONG_TENSOR_PADDING_);
        if (!cast_staging) {
            PyErr_NoMemory();
            goto cleanup;
        }
        result_data = cast_staging;
        compute_contiguous_strides((size_t)a_buffer.ndim, a_buffer.shape, dtype, result_strides);
        return_obj = Py_None;
        Py_INCREF(Py_None);
    }
    // nk.multiply(np.float32([1,2,3]), 5.0, out=np.zeros(3, dtype=np.float32))
    // → kernel writes float32 directly into output buffer; output may be non-contiguous
    else {
        result_data = out_buffer.buf;
        for (int dim = 0; dim < a_buffer.ndim; ++dim) result_strides[dim] = out_buffer.strides[dim];
        Py_buffer const *both_buffers[] = {&input, &out_buffer};
        contiguous_tail = shared_contiguous_tail_dimensions(both_buffers, 2, a_buffer.ndim);
        return_obj = Py_None;
        Py_INCREF(Py_None);
    }

    PyThreadState *gil = PyEval_SaveThread();
    each_nd_t nd = {.kernel = (nk_kernel_punned_t)scale_kernel,
                    .stream = stream.handle,
                    .dtype = dtype,
                    .alpha = &alpha_buf,
                    .beta = &beta_buf,
                    .shape = a_buffer.shape,
                    .strides = {input.strides, result_strides},
                    .data = {input.buf, result_data},
                    .rank = (size_t)a_buffer.ndim,
                    .contiguous_tail = (size_t)contiguous_tail};
    nk_status_t status = each_nd_run_(&nd, each_scale_slice_, stream.threads);
    if (status == nk_success_k && cast_staging)
        status = flush_cast_staging(cast_staging, dtype, &out_buffer, out_buffer_dtype, capabilities);
    PyEval_RestoreThread(gil);
    if (!check_status(status)) Py_CLEAR(return_obj);

cleanup:
    if (cast_staging) PyMem_Free(cast_staging);
    PyMem_Free(a_promoted);
    PyBuffer_Release(&a_buffer);
    PyBuffer_Release(&out_buffer);
    return return_obj;
}

/** Whether @p out_buffer can be zeroed: it is contiguous and overlaps neither operand. */
static int out_zeroes_apart(Py_buffer const *out_buffer, nk_byte_t const *a, nk_byte_t const *b, size_t bytes) {
    nk_byte_t const *out = out_buffer->buf;
    return PyBuffer_IsContiguous(out_buffer, 'C') && (a + bytes <= out || out + bytes <= a) &&
           (b + bytes <= out || out + bytes <= b);
}

/** Handle array * array multiplication using fma kernel with dtype promotion. */
static PyObject *multiply_array_array(PyObject *a_obj, PyObject *b_obj, PyObject *out_obj, nk_dtype_t a_dtype,
                                      nk_dtype_t b_dtype, PyObject *out_dtype_obj, nk_capability_t capabilities,
                                      nk_stream_or_threads_t stream) {
    PyObject *return_obj = NULL;
    nk_byte_t *a_promoted = NULL;
    nk_byte_t *b_promoted = NULL;
    nk_byte_t *cast_staging = NULL;

    Py_buffer a_buffer, b_buffer, out_buffer;
    nk_buffer_backing_t a_backing, b_backing, out_backing;
    memset(&a_buffer, 0, sizeof(Py_buffer));
    memset(&b_buffer, 0, sizeof(Py_buffer));
    memset(&out_buffer, 0, sizeof(Py_buffer));

    if (!nk_py_buffer_from_object(a_obj, PyBUF_RECORDS_RO, 0, &a_buffer, &a_backing)) return NULL;
    if (a_buffer.ndim > NUMKONG_TENSOR_MAX_RANK) {
        PyErr_Format(PyExc_ValueError, "Tensor rank %d exceeds maximum supported rank %d", a_buffer.ndim,
                     NUMKONG_TENSOR_MAX_RANK);
        goto cleanup;
    }
    if (!nk_py_buffer_from_object(b_obj, PyBUF_RECORDS_RO, 0, &b_buffer, &b_backing)) goto cleanup;
    if (!check_item_size(a_dtype, a_buffer.itemsize) || !check_item_size(b_dtype, b_buffer.itemsize)) goto cleanup;
    if (out_obj && !get_out_buffer(out_obj, &out_buffer, &out_backing, 0)) goto cleanup;

    if (!buffers_shapes_match(&a_buffer, &b_buffer)) goto cleanup;
    if (out_obj && !buffers_shapes_match(&a_buffer, &out_buffer)) goto cleanup;

    if (a_dtype == nk_dtype_unknown_k) a_dtype = resolve_nk_dtype_in_py_buffer(&a_buffer);
    if (b_dtype == nk_dtype_unknown_k) b_dtype = resolve_nk_dtype_in_py_buffer(&b_buffer);
    nk_dtype_t const dtype = each_compute_dtype_(a_dtype, b_dtype, out_dtype_obj);
    if (dtype == nk_dtype_unknown_k) goto cleanup;

    nk_each_fma_punned_t fma_kernel = NULL;
    nk_capability_t capability = nk_cap_serial_k;
    if (!check_status(nk_find_kernel_punned(nk_kernel_each_fma_k, dtype, capabilities,
                                            (nk_kernel_punned_t *)&fma_kernel, &capability)))
        goto cleanup;

    nk_scalar_buffer_t alpha_buf, beta_buf;
    alpha_buf.f64 = 1.0, beta_buf.f64 = -0.0; // Preserve negative-zero products under round-to-nearest.
    nk_dtype_t scalar_dtype = nk_each_scale_input_dtype(dtype);
    nk_unused_(nk_scalar_buffer_cast(&alpha_buf, nk_f64_k, &alpha_buf, scalar_dtype));
    nk_unused_(nk_scalar_buffer_cast(&beta_buf, nk_f64_k, &beta_buf, scalar_dtype));

    int const rank = a_buffer.ndim;
    nk_size_t total_elements = 1;
    for (int dim = 0; dim < rank; dim++)
        if (!nk_size_mul_checked_(total_elements, (nk_size_t)a_buffer.shape[dim], &total_elements)) {
            PyErr_SetString(PyExc_OverflowError, "tensor element count overflows size_t");
            goto cleanup;
        }

    a_promoted = ensure_contiguous_buffer(a_buffer.buf, a_dtype, dtype, rank, a_buffer.shape, a_buffer.strides,
                                          total_elements, capabilities);
    if (!a_promoted) goto cleanup;
    b_promoted = ensure_contiguous_buffer(b_buffer.buf, b_dtype, dtype, rank, a_buffer.shape, b_buffer.strides,
                                          total_elements, capabilities);
    if (!b_promoted) goto cleanup;

    size_t const element_size = nk_dtype_bytes_per_value(dtype);
    Py_ssize_t promoted_strides[NUMKONG_TENSOR_MAX_RANK];
    compute_contiguous_strides((size_t)rank, a_buffer.shape, dtype, promoted_strides);

    nk_byte_t *result_data = NULL;
    Py_ssize_t result_strides[NUMKONG_TENSOR_MAX_RANK];
    nk_dtype_t out_buffer_dtype = nk_dtype_unknown_k;
    int contiguous_tail = rank;

    // nk.multiply(np.int16([1,2,3]), np.uint16([4,5,6]))
    // → promotes to int32, returns new Tensor(int32), zero-filled to prevent 0*NaN=NaN
    if (!out_obj) {
        Tensor *result_tensor = Tensor_new(dtype, (size_t)rank, a_buffer.shape);
        if (!result_tensor) goto cleanup;
        memset(result_tensor->data, 0, total_elements * element_size); // prevent 0*NaN=NaN
        return_obj = (PyObject *)result_tensor;
        result_data = result_tensor->data;
        memcpy(result_strides, promoted_strides, rank * sizeof(Py_ssize_t));
    }
    // nk.multiply(np.int16([1,2,3]), np.uint16([4,5,6]), out=np.zeros(3, dtype=np.float64))
    // → kernel computes int32, then casts int32→float64 into output buffer
    else if ((out_buffer_dtype = resolve_nk_dtype_in_py_buffer(&out_buffer)) != nk_dtype_unknown_k &&
             (out_buffer_dtype != dtype ||
              !out_zeroes_apart(&out_buffer, a_promoted, b_promoted, total_elements * element_size))) {
        if (!validate_cast_writeback_target(&out_buffer, out_buffer_dtype)) goto cleanup;
        cast_staging = PyMem_Malloc(total_elements * element_size + NUMKONG_TENSOR_PADDING_);
        if (!cast_staging) {
            PyErr_NoMemory();
            goto cleanup;
        }
        result_data = cast_staging;
        memset(result_data, 0, total_elements * element_size); // prevent 0*NaN=NaN
        memcpy(result_strides, promoted_strides, rank * sizeof(Py_ssize_t));
        return_obj = Py_None;
        Py_INCREF(Py_None);
    }
    // nk.multiply(np.float32([1,2,3]), np.float32([4,5,6]), out=np.zeros(3, dtype=np.float32))
    // → kernel writes float32 directly into output buffer; output may be non-contiguous
    else {
        result_data = out_buffer.buf;
        if (out_buffer_dtype != nk_dtype_unknown_k)
            memset(result_data, 0, total_elements * element_size); // prevent 0*NaN=NaN
        for (int dim = 0; dim < rank; dim++) result_strides[dim] = out_buffer.strides[dim];
        Py_buffer const *out_buffers[] = {&out_buffer};
        contiguous_tail = shared_contiguous_tail_dimensions(out_buffers, 1, rank);
        return_obj = Py_None;
        Py_INCREF(Py_None);
    }

    PyThreadState *gil = PyEval_SaveThread();
    each_nd_t nd = {.kernel = (nk_kernel_punned_t)fma_kernel,
                    .stream = stream.handle,
                    .dtype = dtype,
                    .alpha = &alpha_buf,
                    .beta = &beta_buf,
                    .shape = a_buffer.shape,
                    .strides = {promoted_strides, promoted_strides, result_strides, result_strides},
                    .data = {a_promoted, b_promoted, result_data, result_data},
                    .rank = (size_t)rank,
                    .contiguous_tail = (size_t)contiguous_tail};
    nk_status_t status = each_nd_run_(&nd, each_fma_slice_, stream.threads);
    if (status == nk_success_k && cast_staging)
        status = flush_cast_staging(cast_staging, dtype, &out_buffer, out_buffer_dtype, capabilities);
    PyEval_RestoreThread(gil);
    if (!check_status(status)) Py_CLEAR(return_obj);

cleanup:
    if (cast_staging) PyMem_Free(cast_staging);
    if (a_promoted != a_buffer.buf) PyMem_Free(a_promoted);
    if (b_promoted != b_buffer.buf) PyMem_Free(b_promoted);
    PyBuffer_Release(&a_buffer);
    PyBuffer_Release(&b_buffer);
    PyBuffer_Release(&out_buffer);
    return return_obj;
}

PyObject *api_multiply(PyObject *self, PyObject *const *args, Py_ssize_t const positional_args_count,
                       PyObject *args_names_tuple) {
    nk_unused_(self);

    PyObject *a_obj = NULL, *b_obj = NULL;
    PyObject *out_obj = NULL, *a_dtype_obj = NULL, *b_dtype_obj = NULL, *out_dtype_obj = NULL;
    nk_capability_t capabilities = nk_cap_cpus_k;
    nk_stream_or_threads_t stream = {NULL, 0};

    Py_ssize_t const args_names_count = args_names_tuple ? PyTuple_Size(args_names_tuple) : 0;
    Py_ssize_t const args_count = positional_args_count + args_names_count;
    if (args_count < 2 || args_count > 8) {
        PyErr_Format(PyExc_TypeError, "Function expects 2-8 arguments, got %zd", args_count);
        return NULL;
    }
    if (positional_args_count > 2) {
        PyErr_Format(PyExc_TypeError, "Only first 2 arguments can be positional, received %zd", positional_args_count);
        return NULL;
    }

    a_obj = args[0];
    b_obj = args[1];

    for (Py_ssize_t args_names_tuple_progress = 0, args_progress = positional_args_count;
         args_names_tuple_progress < args_names_count; ++args_progress, ++args_names_tuple_progress) {
        PyObject *const key = PyTuple_GetItem(args_names_tuple, args_names_tuple_progress);
        PyObject *const value = args[args_progress];
        if (PyUnicode_CompareWithASCIIString(key, "out") == 0 && !out_obj) { out_obj = value; }
        else if (PyUnicode_CompareWithASCIIString(key, "a_dtype") == 0 && !a_dtype_obj) { a_dtype_obj = value; }
        else if (PyUnicode_CompareWithASCIIString(key, "b_dtype") == 0 && !b_dtype_obj) { b_dtype_obj = value; }
        else if (PyUnicode_CompareWithASCIIString(key, "out_dtype") == 0 && !out_dtype_obj) { out_dtype_obj = value; }
        else if (!parse_dispatch_keyword(key, value, &capabilities, &stream)) return NULL;
    }
    if (out_obj == Py_None) out_obj = NULL;
    // Its fma zeroes out and reads α and β on the host, so a GPU kernel cannot serve it
    if (!check_cpu_dispatch(capabilities, &stream)) return NULL;

    int a_is_scalar = py_object_is_scalar(a_obj);
    int b_is_scalar = py_object_is_scalar(b_obj);

    if (a_is_scalar && b_is_scalar) {
        PyErr_SetString(PyExc_TypeError, "At least one argument must be an array");
        return NULL;
    }

    nk_dtype_t a_dtype = nk_dtype_unknown_k, b_dtype = nk_dtype_unknown_k;
    if (a_dtype_obj && a_dtype_obj != Py_None) {
        a_dtype = nk_py_dtype_from_object(a_dtype_obj);
        if (a_dtype == nk_dtype_unknown_k) return NULL;
    }
    if (b_dtype_obj && b_dtype_obj != Py_None) {
        b_dtype = nk_py_dtype_from_object(b_dtype_obj);
        if (b_dtype == nk_dtype_unknown_k) return NULL;
    }
    if ((a_is_scalar && a_dtype != nk_dtype_unknown_k) || (b_is_scalar && b_dtype != nk_dtype_unknown_k)) {
        PyErr_Format(PyExc_TypeError, "%s_dtype reads the bytes of an array, and a number has none",
                     a_is_scalar ? "a" : "b");
        return NULL;
    }

    // nk.multiply(5.0, np.float32([1,2,3])) → scalar * array
    if (a_is_scalar || b_is_scalar) {
        PyObject *array_obj = a_is_scalar ? b_obj : a_obj;
        PyObject *scalar_obj = a_is_scalar ? a_obj : b_obj;
        return multiply_scalar_array(array_obj, scalar_obj, out_obj, a_is_scalar ? b_dtype : a_dtype, out_dtype_obj,
                                     capabilities, stream);
    }

    // nk.multiply(np.float32([1,2,3]), np.float32([4,5,6])) → array * array
    return multiply_array_array(a_obj, b_obj, out_obj, a_dtype, b_dtype, out_dtype_obj, capabilities, stream);
}

/** Acquires @p given as an f32 output shaped like @p like, or allocates one, as a new reference. */
static int each_f32_rows_out_(PyObject *given, Py_buffer const *like, char const *name, Py_buffer *view,
                              nk_buffer_backing_t *backing, PyObject **object, nk_byte_t **data, nk_size_t *stride) {
    if (given && given != Py_None) {
        nk_size_t rows, columns;
        if (!nk_py_buffer_from_object(given, PyBUF_RECORDS, 0, view, backing)) return 0;
        if (!buffers_shapes_match(like, view) || !each_rows_of_(view, nk_f32_k, name, &rows, &columns, stride))
            return 0;
        Py_INCREF(given);
        *object = given;
        *data = view->buf;
        return 1;
    }
    Tensor *tensor = Tensor_new(nk_f32_k, (size_t)like->ndim, like->shape);
    if (!tensor) return 0;
    *object = (PyObject *)tensor;
    *data = tensor->data;
    *stride = like->ndim >= 2 ? (nk_size_t)like->shape[like->ndim - 1] * sizeof(nk_f32_t) : 0;
    return 1;
}

/** Acquires @p given as a contiguous f32 vector of @p count values, or allocates one. */
static int each_f32_vector_out_(PyObject *given, nk_size_t count, char const *name, Py_buffer *view,
                                nk_buffer_backing_t *backing, PyObject **object, nk_f32_t **data) {
    if (given && given != Py_None) {
        if (!nk_py_buffer_from_object(given, PyBUF_RECORDS, 0, view, backing)) return 0;
        if (view->ndim != 1 || (nk_size_t)view->shape[0] != count || view->strides[0] != sizeof(nk_f32_t) ||
            resolve_nk_dtype_in_py_buffer(view) != nk_f32_k) {
            PyErr_Format(PyExc_ValueError, "%s must be a contiguous float32 vector of %zu values", name, (size_t)count);
            return 0;
        }
        Py_INCREF(given);
        *object = given;
        *data = (nk_f32_t *)view->buf;
        return 1;
    }
    Py_ssize_t const shape[1] = {(Py_ssize_t)count};
    Tensor *tensor = Tensor_new(nk_f32_k, 1, shape);
    if (!tensor) return 0;
    *object = (PyObject *)tensor;
    *data = (nk_f32_t *)tensor->data;
    return 1;
}

static int each_parse_f32_(PyObject *value, nk_f32_t *result) {
    double const parsed = PyFloat_AsDouble(value);
    if (parsed == -1.0 && PyErr_Occurred()) return 0;
    *result = (nk_f32_t)parsed;
    return 1;
}

/** One SwiGLU gradients call over rows, sliced by rows; a NULL @c up is plain SiLU. */
typedef struct {
    each_split_t split;
    nk_each_swiglu_gradients_punned_t kernel;
    nk_byte_t const *gate;
    nk_byte_t const *up;
    nk_byte_t const *y_gradient;
    nk_byte_t *gate_gradient;
    nk_byte_t *up_gradient;
    nk_size_t columns, gate_stride, up_stride, y_gradient_stride, gate_gradient_stride, up_gradient_stride;
    nk_f32_t gate_scale, output_scale;
    nk_stream_t stream;
} each_swiglu_gradients_t;

static nk_status_t each_swiglu_gradients_slice_(each_split_t const *split, nk_size_t begin, nk_size_t end) {
    each_swiglu_gradients_t const *call = (each_swiglu_gradients_t const *)split;
    return call->kernel(call->gate + begin * call->gate_stride, call->up ? call->up + begin * call->up_stride : NULL,
                        (nk_f32_t const *)(call->y_gradient + begin * call->y_gradient_stride),
                        (nk_f32_t *)(call->gate_gradient + begin * call->gate_gradient_stride),
                        call->up ? (nk_f32_t *)(call->up_gradient + begin * call->up_gradient_stride) : NULL,
                        end - begin, call->columns, call->gate_stride, call->up_stride, call->y_gradient_stride,
                        call->gate_gradient_stride, call->up_gradient_stride, call->gate_scale, call->output_scale,
                        call->stream);
}

char const doc_swiglu_gradients[] =                                                                        //
    "swiglu_gradients($module, gate, up, y_gradient, /, *, gate_gradient=None, up_gradient=None, "         //
    "gate_scale=1.0, output_scale=1.0, capabilities=None, stream=None)\n--\n\n"                            //
    "Gradients of the fused SwiGLU of swiglu(), in float32, recomputed from its inputs.\n\n"               //
    "Args:\n"                                                                                              //
    "  gate (Tensor): The forward's gate of dtype float32, float16 or bfloat16; last axis contiguous.\n"   //
    "  up (Tensor, optional): The forward's up, shaped and typed like gate; None for plain SiLU.\n"        //
    "  y_gradient (Tensor): float32 gradient of the forward's output, shaped like gate.\n"                 //
    "  gate_gradient (Tensor, optional): float32 output shaped like gate, maybe a slice of a wider one.\n" //
    "  up_gradient (Tensor, optional): float32 output shaped like up.\n"                                   //
    "  gate_scale (float, optional): The forward's gate scale, 1.0 by default.\n"                          //
    "  output_scale (float, optional): The forward's output scale, 1.0 by default.\n"                      //
    "  stream (Stream, optional): A Stream.cpu() of threads to share the call, or None for one.\n\n"       //
    "Returns:\n"                                                                                           //
    "  tuple[Tensor, Optional[Tensor]]: The gate and up gradients, the given ones or new ones,\n"          //
    "    with None for up under plain SiLU.";

PyObject *api_swiglu_gradients(PyObject *self, PyObject *const *args, Py_ssize_t const positional_args_count,
                               PyObject *args_names_tuple) {
    nk_unused_(self);
    PyObject *result = NULL, *gate_gradient_object = NULL, *up_gradient_object = NULL;
    PyObject *gate_gradient_given = NULL, *up_gradient_given = NULL;
    nk_capability_t capabilities = nk_cap_cpus_k;
    nk_stream_or_threads_t stream = {NULL, 0};
    nk_f32_t gate_scale = 1.0f, output_scale = 1.0f;
    if (positional_args_count != 3) {
        PyErr_SetString(PyExc_TypeError, "swiglu_gradients() takes gate, up and y_gradient positionally");
        return NULL;
    }
    Py_ssize_t const args_names_count = args_names_tuple ? PyTuple_Size(args_names_tuple) : 0;
    for (Py_ssize_t k = 0; k < args_names_count; ++k) {
        PyObject *const key = PyTuple_GetItem(args_names_tuple, k);
        PyObject *const value = args[positional_args_count + k];
        if (PyUnicode_CompareWithASCIIString(key, "gate_gradient") == 0) gate_gradient_given = value;
        else if (PyUnicode_CompareWithASCIIString(key, "up_gradient") == 0) up_gradient_given = value;
        else if (PyUnicode_CompareWithASCIIString(key, "gate_scale") == 0) {
            if (!each_parse_f32_(value, &gate_scale)) return NULL;
        }
        else if (PyUnicode_CompareWithASCIIString(key, "output_scale") == 0) {
            if (!each_parse_f32_(value, &output_scale)) return NULL;
        }
        else if (!parse_dispatch_keyword(key, value, &capabilities, &stream)) return NULL;
    }
    if (!check_cpu_dispatch(capabilities, &stream)) return NULL;
    PyObject *const up_object = args[1] == Py_None ? NULL : args[1];

    Py_buffer gate_buffer = {0}, up_buffer = {0}, y_gradient_buffer = {0}, gate_gradient_buffer = {0},
              up_gradient_buffer = {0};
    nk_buffer_backing_t gate_backing, up_backing, y_gradient_backing, gate_gradient_backing, up_gradient_backing;
    each_swiglu_gradients_t call = {.gate_scale = gate_scale, .output_scale = output_scale, .stream = stream.handle};
    nk_size_t rows, columns, other_rows, other_columns;
    if (!nk_py_buffer_from_object(args[0], PyBUF_RECORDS_RO, 0, &gate_buffer, &gate_backing)) goto cleanup;
    nk_dtype_t const dtype = resolve_nk_dtype_in_py_buffer(&gate_buffer);
    if (!each_rows_of_(&gate_buffer, dtype, "gate", &rows, &columns, &call.gate_stride)) goto cleanup;
    if (up_object) {
        if (!nk_py_buffer_from_object(up_object, PyBUF_RECORDS_RO, 0, &up_buffer, &up_backing) ||
            !buffers_shapes_match(&gate_buffer, &up_buffer) ||
            !each_rows_of_(&up_buffer, dtype, "up", &other_rows, &other_columns, &call.up_stride))
            goto cleanup;
        call.up = up_buffer.buf;
    }
    if (!nk_py_buffer_from_object(args[2], PyBUF_RECORDS_RO, 0, &y_gradient_buffer, &y_gradient_backing) ||
        !buffers_shapes_match(&gate_buffer, &y_gradient_buffer) ||
        !each_rows_of_(&y_gradient_buffer, nk_f32_k, "y_gradient", &other_rows, &other_columns,
                       &call.y_gradient_stride))
        goto cleanup;
    if (!check_status(nk_find_kernel_punned(nk_kernel_each_swiglu_gradients_k, dtype, capabilities,
                                            (nk_kernel_punned_t *)&call.kernel, &(nk_capability_t) {0})))
        goto cleanup;
    if (!each_f32_rows_out_(gate_gradient_given, &gate_buffer, "gate_gradient", &gate_gradient_buffer,
                            &gate_gradient_backing, &gate_gradient_object, &call.gate_gradient,
                            &call.gate_gradient_stride))
        goto cleanup;
    if (up_object &&
        !each_f32_rows_out_(up_gradient_given, &gate_buffer, "up_gradient", &up_gradient_buffer, &up_gradient_backing,
                            &up_gradient_object, &call.up_gradient, &call.up_gradient_stride))
        goto cleanup;

    call.split = (each_split_t) {each_swiglu_gradients_slice_, rows, each_rows_tile(columns)};
    call.gate = gate_buffer.buf;
    call.y_gradient = y_gradient_buffer.buf;
    call.columns = columns;
    {
        nk_size_t const input_width = columns * nk_dtype_bytes_per_value(dtype), output_width = columns * 4;
        each_rows_span_t const gate_span = {call.gate, rows, input_width, (Py_ssize_t)call.gate_stride},
                               up_span = {call.up, rows, input_width, (Py_ssize_t)call.up_stride},
                               y_gradient_span = {call.y_gradient, rows, output_width,
                                                  (Py_ssize_t)call.y_gradient_stride},
                               gate_gradient_span = {call.gate_gradient, rows, output_width,
                                                     (Py_ssize_t)call.gate_gradient_stride},
                               up_gradient_span = {call.up_gradient, rows, output_width,
                                                   (Py_ssize_t)call.up_gradient_stride};
        each_rows_span_t const gate_others[] = {gate_span, up_span, y_gradient_span, up_gradient_span};
        each_rows_span_t const up_others[] = {gate_span, up_span, y_gradient_span, gate_gradient_span};
        if (each_rows_shared(gate_gradient_span, gate_others, 4) ||
            (call.up_gradient && each_rows_shared(up_gradient_span, up_others, 4)))
            stream.threads = 1;
    }
    {
        PyThreadState *gil = PyEval_SaveThread();
        nk_status_t const status = each_split_run(&call.split, stream.threads);
        PyEval_RestoreThread(gil);
        if (check_status(status))
            result = PyTuple_Pack(2, gate_gradient_object, up_gradient_object ? up_gradient_object : Py_None);
    }
cleanup:
    Py_XDECREF(gate_gradient_object);
    Py_XDECREF(up_gradient_object);
    PyBuffer_Release(&gate_buffer);
    PyBuffer_Release(&up_buffer);
    PyBuffer_Release(&y_gradient_buffer);
    PyBuffer_Release(&gate_gradient_buffer);
    PyBuffer_Release(&up_gradient_buffer);
    return result;
}

/** Bytes of RMSNorm gain partials one call keeps on its stack, small enough for any thread's stack:
 *  tiles past the first run in batches, folded in tile order, within one bound for any batch. */
enum { each_gamma_partials_bytes_k = 16 * 1024 };

/** One RMSNorm gradients call over rows. With @c gamma_gradient, every slice is one tile of
 *  @c split.tile rows: the first writes the gain's gradient, and the batch's tiles from
 *  @c first_partial on write partials into @c gamma_partials, folded in order afterwards. */
typedef struct {
    each_split_t split;
    nk_each_rmsnorm_gradients_punned_t kernel;
    nk_byte_t const *x;
    nk_f32_t const *gamma;
    nk_byte_t const *y_gradient;
    nk_byte_t *x_gradient;
    nk_f32_t *gamma_gradient;
    nk_f32_t *gamma_partials;
    nk_size_t first_tile, first_partial;
    nk_size_t groups, columns, x_stride, y_gradient_stride, x_gradient_stride;
    nk_f32_t epsilon;
    nk_stream_t stream;
} each_rmsnorm_gradients_t;

static nk_status_t each_rmsnorm_gradients_slice_(each_split_t const *split, nk_size_t begin, nk_size_t end) {
    each_rmsnorm_gradients_t const *call = (each_rmsnorm_gradients_t const *)split;
    nk_f32_t *gamma_gradient = call->gamma_gradient;
    if (gamma_gradient && begin)
        gamma_gradient = call->gamma_partials + (begin / split->tile - call->first_partial) * call->columns;
    return call->kernel(call->x + begin * call->x_stride, call->gamma,
                        (nk_f32_t const *)(call->y_gradient + begin * call->y_gradient_stride),
                        (nk_f32_t *)(call->x_gradient + begin * call->x_gradient_stride), gamma_gradient, end - begin,
                        call->groups, call->columns, call->x_stride, call->y_gradient_stride, call->x_gradient_stride,
                        call->epsilon, call->stream);
}

/** One tile of the current batch of an RMSNorm gradients call. */
static nk_status_t each_rmsnorm_gradients_batch_tile_(nk_size_t tile_index, nk_size_t worker_index, void *context) {
    each_rmsnorm_gradients_t const *call = (each_rmsnorm_gradients_t const *)context;
    return each_split_tile_(call->first_tile + tile_index, worker_index, (void *)&call->split);
}

/** Runs @p tiles tiles of @p call, @p batch of them at a time after the first, each batch's
 *  partials folded into the gain's gradient in tile order. */
static nk_status_t each_rmsnorm_gradients_batches_(each_rmsnorm_gradients_t *call, nk_size_t tiles, nk_size_t batch,
                                                   nk_size_t threads, nk_capability_t capabilities) {
    for (nk_size_t first = 0; first < tiles;) {
        nk_size_t const last = nk_min_of_two(tiles, first ? first + batch : 1 + batch);
        call->first_tile = first, call->first_partial = first ? first : 1;
        nk_status_t status = nk_parallel_for_tiles(last - first, threads, each_rmsnorm_gradients_batch_tile_, call);
        for (nk_size_t tile = call->first_partial; status == nk_success_k && call->gamma_gradient && tile < last;
             ++tile)
            status = nk_each_add_f32_best(call->gamma_gradient,
                                          call->gamma_partials + (tile - call->first_partial) * call->columns,
                                          call->columns, call->gamma_gradient, capabilities, NULL);
        if (status != nk_success_k) return status;
        first = last;
    }
    return nk_success_k;
}

/** Whether all @p count values at @p values are finite. */
static int each_f32_all_finite_(nk_f32_t const *values, nk_size_t count) {
    for (nk_size_t index = 0; index != count; ++index)
        if (!(values[index] - values[index] == 0)) return 0;
    return 1;
}

char const doc_rmsnorm_gradients[] =                                                                     //
    "rmsnorm_gradients($module, x, gamma, y_gradient, /, *, out=None, gamma_gradient=None, groups=1, "   //
    "epsilon=1e-06, capabilities=None, stream=None)\n--\n\n"                                             //
    "Gradients of the grouped RMSNorm of rmsnorm(), in float32, recomputed from its input.\n\n"          //
    "Args:\n"                                                                                            //
    "  x (Tensor): The forward's input of dtype float32, float16 or bfloat16; last axis contiguous.\n"   //
    "  gamma (Tensor, optional): The forward's float32 gain of length `columns`; None for unit scale.\n" //
    "  y_gradient (Tensor): float32 gradient of the forward's output, shaped like x.\n"                  //
    "  out (Tensor, optional): float32 gradient of x, shaped like x, such as a slice of a wider one.\n"  //
    "  gamma_gradient (Tensor, optional): float32 vector of `columns` values, overwritten with\n"        //
    "    the sum over all rows.\n"                                                                       //
    "  groups (int, optional): Independent sub-vectors per row, 1 by default.\n"                         //
    "  epsilon (float, optional): The forward's variance epsilon, 1e-6 by default.\n"                    //
    "  stream (Stream, optional): A Stream.cpu() of threads to share the call, or None for one.\n\n"     //
    "Notes:\n"                                                                                           //
    "  The gamma gradient sums partials of 256 rows, within the float32 accumulation bound on any\n"     //
    "  thread count.\n\n"                                                                                //
    "Returns:\n"                                                                                         //
    "  tuple[Tensor, Optional[Tensor]]: The gradients of x and gamma, the given ones or new ones,\n"     //
    "    with None for gamma when gamma is None.";

PyObject *api_rmsnorm_gradients(PyObject *self, PyObject *const *args, Py_ssize_t const positional_args_count,
                                PyObject *args_names_tuple) {
    nk_unused_(self);
    nk_size_t const gamma_tile_rows = 256;
    PyObject *result = NULL, *x_gradient_object = NULL, *gamma_gradient_object = NULL;
    PyObject *x_gradient_given = NULL, *gamma_gradient_given = NULL;
    nk_capability_t capabilities = nk_cap_cpus_k;
    nk_stream_or_threads_t stream = {NULL, 0};
    nk_size_t groups = 1;
    nk_f32_t epsilon = 1e-6f;
    if (positional_args_count != 3) {
        PyErr_SetString(PyExc_TypeError, "rmsnorm_gradients() takes x, gamma and y_gradient positionally");
        return NULL;
    }
    Py_ssize_t const args_names_count = args_names_tuple ? PyTuple_Size(args_names_tuple) : 0;
    for (Py_ssize_t k = 0; k < args_names_count; ++k) {
        PyObject *const key = PyTuple_GetItem(args_names_tuple, k);
        PyObject *const value = args[positional_args_count + k];
        if (PyUnicode_CompareWithASCIIString(key, "out") == 0) x_gradient_given = value;
        else if (PyUnicode_CompareWithASCIIString(key, "gamma_gradient") == 0) gamma_gradient_given = value;
        else if (PyUnicode_CompareWithASCIIString(key, "groups") == 0) {
            if (!parse_count_keyword(value, &groups)) return NULL;
        }
        else if (PyUnicode_CompareWithASCIIString(key, "epsilon") == 0) {
            if (!each_parse_f32_(value, &epsilon)) return NULL;
        }
        else if (!parse_dispatch_keyword(key, value, &capabilities, &stream)) return NULL;
    }
    if (!check_cpu_dispatch(capabilities, &stream)) return NULL;
    PyObject *const gamma_object = args[1] == Py_None ? NULL : args[1];

    Py_buffer x_buffer = {0}, gamma_buffer = {0}, y_gradient_buffer = {0}, x_gradient_buffer = {0},
              gamma_gradient_buffer = {0};
    nk_buffer_backing_t x_backing, gamma_backing, y_gradient_backing, x_gradient_backing, gamma_gradient_backing;
    each_rmsnorm_gradients_t call = {.epsilon = epsilon, .stream = stream.handle};
    nk_size_t rows, width, other_rows, other_columns, gamma_stride;
    if (!nk_py_buffer_from_object(args[0], PyBUF_RECORDS_RO, 0, &x_buffer, &x_backing)) goto cleanup;
    nk_dtype_t const dtype = resolve_nk_dtype_in_py_buffer(&x_buffer);
    if (!each_rows_of_(&x_buffer, dtype, "x", &rows, &width, &call.x_stride)) goto cleanup;
    if (!groups || width % groups) {
        PyErr_Format(PyExc_ValueError, "last axis (%zu) not divisible by groups (%zu)", (size_t)width, (size_t)groups);
        goto cleanup;
    }
    call.groups = groups;
    call.columns = width / groups;
    if (gamma_object) {
        if (!nk_py_buffer_from_object(gamma_object, PyBUF_RECORDS_RO, 0, &gamma_buffer, &gamma_backing) ||
            !each_rows_of_(&gamma_buffer, nk_f32_k, "gamma", &other_rows, &other_columns, &gamma_stride))
            goto cleanup;
        if (other_rows != 1 || other_columns != call.columns) {
            PyErr_Format(PyExc_ValueError, "gamma must hold columns=%zu values", (size_t)call.columns);
            goto cleanup;
        }
        call.gamma = (nk_f32_t const *)gamma_buffer.buf;
    }
    if (!nk_py_buffer_from_object(args[2], PyBUF_RECORDS_RO, 0, &y_gradient_buffer, &y_gradient_backing) ||
        !buffers_shapes_match(&x_buffer, &y_gradient_buffer) ||
        !each_rows_of_(&y_gradient_buffer, nk_f32_k, "y_gradient", &other_rows, &other_columns,
                       &call.y_gradient_stride))
        goto cleanup;
    if (!check_status(nk_find_kernel_punned(nk_kernel_each_rmsnorm_gradients_k, dtype, capabilities,
                                            (nk_kernel_punned_t *)&call.kernel, &(nk_capability_t) {0})))
        goto cleanup;
    if (!each_f32_rows_out_(x_gradient_given, &x_buffer, "out", &x_gradient_buffer, &x_gradient_backing,
                            &x_gradient_object, &call.x_gradient, &call.x_gradient_stride))
        goto cleanup;
    nk_size_t const tile = gamma_object ? gamma_tile_rows : each_rows_tile(width);
    nk_size_t tiles = rows ? nk_size_divide_round_up_(rows, tile) : 1;
    if (gamma_object &&
        !each_f32_vector_out_(gamma_gradient_given, call.columns, "gamma_gradient", &gamma_gradient_buffer,
                              &gamma_gradient_backing, &gamma_gradient_object, &call.gamma_gradient))
        goto cleanup;

    call.split = (each_split_t) {each_rmsnorm_gradients_slice_, rows, tile};
    call.x = x_buffer.buf;
    call.y_gradient = y_gradient_buffer.buf;
    {
        nk_size_t const input_width = width * nk_dtype_bytes_per_value(dtype), output_width = width * 4;
        each_rows_span_t const x_gradient_span = {call.x_gradient, rows, output_width,
                                                  (Py_ssize_t)call.x_gradient_stride};
        each_rows_span_t const inputs[] = {{call.x, rows, input_width, (Py_ssize_t)call.x_stride},
                                           {call.y_gradient, rows, output_width, (Py_ssize_t)call.y_gradient_stride},
                                           {(nk_byte_t const *)call.gamma, 1, call.columns * sizeof(nk_f32_t), 0}};
        each_rows_span_t const gamma_gradient_span = {(nk_byte_t const *)call.gamma_gradient, 1,
                                                      call.columns * sizeof(nk_f32_t), 0};
        // Every row reads the whole gain, and the gain's gradient is zeroed before the first row
        if (each_rows_overlap(x_gradient_span, inputs[2]) || each_rows_overlap(x_gradient_span, gamma_gradient_span)) {
            PyErr_SetString(PyExc_ValueError, "out must stay apart from gamma and gamma_gradient");
            goto cleanup;
        }
        for (nk_size_t index = 0; index != 3; ++index)
            if (each_rows_overlap(gamma_gradient_span, inputs[index])) {
                PyErr_SetString(PyExc_ValueError, "gamma_gradient must stay apart from x, y_gradient and gamma");
                goto cleanup;
            }
        if (each_rows_shared(x_gradient_span, inputs, 2)) stream.threads = 1;
        // An output over x or y_gradient leaves no originals for a retry, so it runs as one tile
        if (call.gamma_gradient && tiles > 1 &&
            (each_rows_overlap(x_gradient_span, inputs[0]) || each_rows_overlap(x_gradient_span, inputs[1])))
            call.split.tile = rows, tiles = 1;
    }
    {
        nk_f32_t stack_partials[each_gamma_partials_bytes_k / sizeof(nk_f32_t)];
        nk_size_t const stack_batch = call.columns ? sizeof(stack_partials) / sizeof(nk_f32_t) / call.columns : tiles;
        nk_size_t batch = call.gamma_gradient ? stack_batch : tiles;
        // Several workers take every partial in one launch; one worker spills only past the stack
        call.gamma_partials = stack_partials;
        if (call.gamma_gradient && tiles > 1 && call.columns && stack_batch < tiles - 1 &&
            (stream.threads > 1 || !stack_batch)) {
            batch = stream.threads > 1 ? tiles - 1 : 1;
            call.gamma_partials = (nk_f32_t *)PyMem_Malloc(batch * call.columns * sizeof(nk_f32_t));
            if (!call.gamma_partials) {
                PyErr_NoMemory();
                goto cleanup;
            }
        }
        PyThreadState *gil = PyEval_SaveThread();
        nk_status_t status = each_rmsnorm_gradients_batches_(&call, tiles, batch, stream.threads, capabilities);
        // An overflow in one tile's gain gradient may cancel across tiles, so one tile retries
        if (status == nk_success_k && call.gamma_gradient && tiles > 1 &&
            !each_f32_all_finite_(call.gamma_gradient, call.columns)) {
            call.split.tile = rows;
            status = each_rmsnorm_gradients_batches_(&call, 1, 1, 1, capabilities);
        }
        PyEval_RestoreThread(gil);
        if (call.gamma_partials != stack_partials) PyMem_Free(call.gamma_partials);
        call.gamma_partials = NULL;
        if (check_status(status))
            result = PyTuple_Pack(2, x_gradient_object, gamma_gradient_object ? gamma_gradient_object : Py_None);
    }
cleanup:
    Py_XDECREF(x_gradient_object);
    Py_XDECREF(gamma_gradient_object);
    PyBuffer_Release(&x_buffer);
    PyBuffer_Release(&gamma_buffer);
    PyBuffer_Release(&y_gradient_buffer);
    PyBuffer_Release(&x_gradient_buffer);
    PyBuffer_Release(&gamma_gradient_buffer);
    return result;
}

/** One softmax cross-entropy call over rows of logits, sliced by rows. */
typedef struct {
    each_split_t split;
    nk_each_crossentropy_punned_t kernel;
    nk_byte_t const *logits;
    nk_u32_t const *targets;
    nk_f32_t *losses;
    nk_f32_t *log_sum_exp;
    nk_byte_t *logits_gradient;
    nk_size_t classes, logits_stride, logits_gradient_stride;
    nk_f32_t gradient_scale;
    nk_stream_t stream;
} each_crossentropy_t;

static nk_status_t each_crossentropy_slice_(each_split_t const *split, nk_size_t begin, nk_size_t end) {
    each_crossentropy_t const *call = (each_crossentropy_t const *)split;
    return call->kernel(
        call->logits + begin * call->logits_stride, call->targets + begin, call->losses ? call->losses + begin : NULL,
        call->log_sum_exp ? call->log_sum_exp + begin : NULL,
        call->logits_gradient ? (nk_f32_t *)(call->logits_gradient + begin * call->logits_gradient_stride) : NULL,
        end - begin, call->classes, call->logits_stride, call->logits_gradient_stride, call->gradient_scale,
        call->stream);
}

/** Both cross-entropy verbs: one streaming pass per row writes the losses, the log-sum-exp and,
 *  with @p gradients, the logits' gradient that @c out then names instead of the losses. */
static PyObject *each_crossentropy_(PyObject *const *args, Py_ssize_t const positional_args_count,
                                    PyObject *args_names_tuple, int gradients) {
    PyObject *result = NULL, *out_object = NULL, *losses_object = NULL, *log_sum_exp_object = NULL;
    PyObject *out_given = NULL, *losses_given = NULL, *log_sum_exp_given = NULL;
    nk_capability_t capabilities = nk_cap_cpus_k;
    nk_stream_or_threads_t stream = {NULL, 0};
    nk_f32_t scale = 1.0f;
    if (positional_args_count != 2) {
        PyErr_SetString(PyExc_TypeError, "cross-entropy takes logits and targets positionally");
        return NULL;
    }
    Py_ssize_t const args_names_count = args_names_tuple ? PyTuple_Size(args_names_tuple) : 0;
    for (Py_ssize_t k = 0; k < args_names_count; ++k) {
        PyObject *const key = PyTuple_GetItem(args_names_tuple, k);
        PyObject *const value = args[positional_args_count + k];
        if (PyUnicode_CompareWithASCIIString(key, "out") == 0) out_given = value;
        else if (PyUnicode_CompareWithASCIIString(key, "log_sum_exp") == 0) log_sum_exp_given = value;
        else if (gradients && PyUnicode_CompareWithASCIIString(key, "losses") == 0) losses_given = value;
        else if (gradients && PyUnicode_CompareWithASCIIString(key, "scale") == 0) {
            if (!each_parse_f32_(value, &scale)) return NULL;
        }
        else if (!parse_dispatch_keyword(key, value, &capabilities, &stream)) return NULL;
    }
    if (!check_cpu_dispatch(capabilities, &stream)) return NULL;
    if (out_given == Py_None) out_given = NULL;
    if (!gradients) losses_given = out_given;

    Py_buffer logits_buffer = {0}, targets_buffer = {0}, out_buffer = {0}, losses_buffer = {0},
              log_sum_exp_buffer = {0};
    nk_buffer_backing_t logits_backing, targets_backing, out_backing, losses_backing, log_sum_exp_backing;
    each_crossentropy_t call = {.gradient_scale = scale, .stream = stream.handle};
    nk_size_t rows;
    if (!nk_py_buffer_from_object(args[0], PyBUF_RECORDS_RO, 0, &logits_buffer, &logits_backing)) goto cleanup;
    nk_dtype_t const dtype = resolve_nk_dtype_in_py_buffer(&logits_buffer);
    if (!each_rows_of_(&logits_buffer, dtype, "logits", &rows, &call.classes, &call.logits_stride)) goto cleanup;
    if (!nk_py_buffer_from_object(args[1], PyBUF_RECORDS_RO, 0, &targets_buffer, &targets_backing)) goto cleanup;
    nk_dtype_t const targets_dtype = resolve_nk_dtype_in_py_buffer(&targets_buffer);
    if ((targets_dtype != nk_u32_k && targets_dtype != nk_i32_k) || targets_buffer.ndim != 1 ||
        (nk_size_t)targets_buffer.shape[0] != rows || targets_buffer.strides[0] != sizeof(nk_u32_t)) {
        PyErr_Format(PyExc_ValueError, "targets must be a contiguous uint32 or int32 vector of %zu rows", (size_t)rows);
        goto cleanup;
    }
    call.targets = (nk_u32_t const *)targets_buffer.buf;
    if (!check_status(nk_find_kernel_punned(nk_kernel_each_crossentropy_k, dtype, capabilities,
                                            (nk_kernel_punned_t *)&call.kernel, &(nk_capability_t) {0})))
        goto cleanup;
    if (gradients && !each_f32_rows_out_(out_given, &logits_buffer, "out", &out_buffer, &out_backing, &out_object,
                                         &call.logits_gradient, &call.logits_gradient_stride))
        goto cleanup;
    if ((losses_given || !gradients) && !each_f32_vector_out_(losses_given, rows, "losses", &losses_buffer,
                                                              &losses_backing, &losses_object, &call.losses))
        goto cleanup;
    if (log_sum_exp_given && !each_f32_vector_out_(log_sum_exp_given, rows, "log_sum_exp", &log_sum_exp_buffer,
                                                   &log_sum_exp_backing, &log_sum_exp_object, &call.log_sum_exp))
        goto cleanup;

    call.split = (each_split_t) {each_crossentropy_slice_, rows, each_rows_tile(call.classes)};
    call.logits = logits_buffer.buf;
    {
        each_rows_span_t const spans[] = {
            {call.logits, rows, call.classes * nk_dtype_bytes_per_value(dtype), (Py_ssize_t)call.logits_stride},
            {(nk_byte_t const *)call.targets, rows, sizeof(nk_u32_t), sizeof(nk_u32_t)},
            {call.logits_gradient, rows, call.classes * sizeof(nk_f32_t), (Py_ssize_t)call.logits_gradient_stride},
            {(nk_byte_t const *)call.losses, rows, sizeof(nk_f32_t), sizeof(nk_f32_t)},
            {(nk_byte_t const *)call.log_sum_exp, rows, sizeof(nk_f32_t), sizeof(nk_f32_t)}};
        for (nk_size_t output = 2; output != 5; ++output) {
            each_rows_span_t others[4];
            for (nk_size_t index = 0, kept = 0; index != 5; ++index)
                if (index != output) others[kept++] = spans[index];
            if (spans[output].data && each_rows_shared(spans[output], others, 4)) stream.threads = 1;
        }
    }
    {
        PyThreadState *gil = PyEval_SaveThread();
        nk_status_t const status = each_split_run(&call.split, stream.threads);
        PyEval_RestoreThread(gil);
        if (check_status(status)) {
            result = out_given ? Py_None : gradients ? out_object : losses_object;
            Py_INCREF(result);
        }
    }
cleanup:
    Py_XDECREF(out_object);
    Py_XDECREF(losses_object);
    Py_XDECREF(log_sum_exp_object);
    PyBuffer_Release(&logits_buffer);
    PyBuffer_Release(&targets_buffer);
    PyBuffer_Release(&out_buffer);
    PyBuffer_Release(&losses_buffer);
    PyBuffer_Release(&log_sum_exp_buffer);
    return result;
}

char const doc_crossentropy[] =                                                                       //
    "crossentropy($module, logits, targets, /, *, out=None, log_sum_exp=None, capabilities=None, "    //
    "stream=None)\n--\n\n"                                                                            //
    "Softmax cross-entropy of each row of logits against its target class, in float32.\n\n"           //
    "Args:\n"                                                                                         //
    "  logits (Tensor): Rows of class logits of dtype float32 or bfloat16; last axis contiguous.\n"   //
    "  targets (Tensor): Contiguous uint32 or int32 target class per row; targets outside the\n"      //
    "    classes, like -100 read as uint32, are ignored with a zero loss.\n"                          //
    "  out (Tensor, optional): Contiguous float32 vector of the losses, one per row.\n"               //
    "  log_sum_exp (Tensor, optional): Contiguous float32 vector receiving each row's log-sum-exp.\n" //
    "  stream (Stream, optional): A Stream.cpu() of threads to share the call, or None for one.\n\n"  //
    "Returns:\n"                                                                                      //
    "  Tensor: The losses if `out` is not provided.\n"                                                //
    "  None: If `out` is provided.";

PyObject *api_crossentropy(PyObject *self, PyObject *const *args, Py_ssize_t const positional_args_count,
                           PyObject *args_names_tuple) {
    nk_unused_(self);
    return each_crossentropy_(args, positional_args_count, args_names_tuple, 0);
}

char const doc_crossentropy_gradients[] =                                                                 //
    "crossentropy_gradients($module, logits, targets, /, *, out=None, losses=None, log_sum_exp=None, "    //
    "scale=1.0, capabilities=None, stream=None)\n--\n\n"                                                  //
    "Gradient of the softmax cross-entropy of crossentropy() for its logits, in float32:\n"               //
    "scale * (softmax(logits) - one_hot(targets)), in the same single pass that finds the losses.\n\n"    //
    "Args:\n"                                                                                             //
    "  logits (Tensor): Rows of class logits of dtype float32 or bfloat16; last axis contiguous.\n"       //
    "  targets (Tensor): Contiguous uint32 or int32 target class per row; rows of ignored targets\n"      //
    "    get a zero gradient.\n"                                                                          //
    "  out (Tensor, optional): float32 gradient shaped like logits; may be float32 logits themselves.\n"  //
    "  losses (Tensor, optional): Contiguous float32 vector receiving each row's loss.\n"                 //
    "  log_sum_exp (Tensor, optional): Contiguous float32 vector receiving each row's log-sum-exp.\n"     //
    "  scale (float, optional): Multiplies every gradient, like 1 / rows for the mean, 1.0 by default.\n" //
    "  stream (Stream, optional): A Stream.cpu() of threads to share the call, or None for one.\n\n"      //
    "Returns:\n"                                                                                          //
    "  Tensor: The gradient if `out` is not provided.\n"                                                  //
    "  None: If `out` is provided.";

PyObject *api_crossentropy_gradients(PyObject *self, PyObject *const *args, Py_ssize_t const positional_args_count,
                                     PyObject *args_names_tuple) {
    nk_unused_(self);
    return each_crossentropy_(args, positional_args_count, args_names_tuple, 1);
}
