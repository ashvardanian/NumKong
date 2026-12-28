/**
 *  @file javascript/numkong.c
 *  @author Ash Vardanian
 *  @date October 18, 2023
 *  @brief JavaScript bindings for NumKong.
 *
 *  @see NodeJS docs: https://nodejs.org/api/n-api.html
 */

#include <stdlib.h> // `malloc`, `free`

#include <node_api.h> // `napi_*` functions — N-API v6+ for BigInt (Node ≥ 10.20)

#include <numkong/numkong.h>     // `nk_*` functions
#include <numkong/cast/serial.h> // `nk_scalar_buffer_*_` helpers, which only header-only builds pull in

#include "parallel.h" // `nk_parallel_for_tiles`, tile sizes

#pragma region Helpers

/** The @c code of an error thrown when no kernel serves the call, in Node's own convention. */
static char const missing_kernel_code[] = "ERR_MISSING_KERNEL";

/** Throws the @c nk_status_name of a failed @p status; returns whether it succeeded. */
static int check_status(napi_env env, nk_status_t status) {
    if (status == nk_success_k) return 1;
    napi_throw_error(env, status == nk_missing_kernel_k ? missing_kernel_code : NULL, nk_status_name(status));
    return 0;
}

/** Reads a dtype argument, the @c nk_dtype_t value the TypeScript @c DType enum carries. */
static nk_dtype_t get_dtype(napi_env env, napi_value value) {
    uint32_t dtype = nk_dtype_unknown_k;
    if (napi_get_value_uint32(env, value, &dtype) != napi_ok) return nk_dtype_unknown_k;
    return (nk_dtype_t)dtype;
}

/** Validates that the N-API TypedArray type is compatible with the claimed dtype. */
static int is_compatible_napi_type(napi_typedarray_type napi_type, nk_dtype_t dtype) {
    switch (dtype) {
    case nk_f64_k: return napi_type == napi_float64_array;
    case nk_f32_k: return napi_type == napi_float32_array;
    case nk_f16_k:
    case nk_bf16_k: return napi_type == napi_uint16_array;
    case nk_e4m3_k:
    case nk_e5m2_k:
    case nk_e2m3_k:
    case nk_e3m2_k:
    case nk_e2m1_k:
    case nk_u8_k:
    case nk_i4_k:
    case nk_u4_k:
    case nk_u1_k: return napi_type == napi_uint8_array;
    case nk_i8_k: return napi_type == napi_int8_array;
    case nk_i16_k: return napi_type == napi_int16_array;
    case nk_u16_k: return napi_type == napi_uint16_array;
    case nk_i32_k: return napi_type == napi_int32_array;
    case nk_u32_k: return napi_type == napi_uint32_array;
    case nk_i64_k: return napi_type == napi_bigint64_array;
    case nk_u64_k: return napi_type == napi_biguint64_array;
    default: return 0;
    }
}

/**
 *  @brief Converts an nk_scalar_buffer_t result to a JavaScript number.
 *  @param[in] env N-API environment.
 *  @param[in] result The scalar buffer containing the result.
 *  @param[in] out_dtype The dtype of the value stored in the buffer.
 *  @return napi_value containing the result as a JavaScript Number, or NULL on error.
 */
static napi_value nk_scalar_buffer_to_js_number(napi_env env, nk_scalar_buffer_t const *result, nk_dtype_t out_dtype) {
    // i64/u64 must return BigInt since they may exceed Number.MAX_SAFE_INTEGER
    if (out_dtype == nk_i64_k) {
        napi_value js_result;
        if (napi_create_bigint_int64(env, result->i64, &js_result) != napi_ok) return NULL;
        return js_result;
    }
    if (out_dtype == nk_u64_k) {
        napi_value js_result;
        if (napi_create_bigint_uint64(env, result->u64, &js_result) != napi_ok) return NULL;
        return js_result;
    }
    nk_f64c_t result_c;
    nk_scalar_buffer_to_f64c_serial_(result, out_dtype, &result_c);
    double result_f64 = result_c.real;
    napi_value js_result;
    if (napi_create_double(env, result_f64, &js_result) != napi_ok) return NULL;
    return js_result;
}

#pragma endregion Helpers

#pragma region Distance API

/** Core distance computation — resolves dtype, dispatches kernel, converts result. */
static napi_value dense(napi_env env, napi_callback_info info, nk_kernel_kind_t kernel_kind, nk_dtype_t dtype) {
    size_t argc = 3;
    napi_value args[3];
    napi_status status;

    // Get callback info and ensure the argument count is correct (2 or 3 args)
    status = napi_get_cb_info(env, info, &argc, args, NULL, NULL);
    if (status != napi_ok || argc < 2 || argc > 3) {
        napi_throw_error(env, NULL, "Expected 2 or 3 arguments: (a, b[, dtype])");
        return NULL;
    }

    // Obtain the typed arrays from the arguments
    void *data_a, *data_b;
    size_t length_a, length_b;
    napi_typedarray_type type_a, type_b;
    napi_status status_a, status_b;
    status_a = napi_get_typedarray_info(env, args[0], &type_a, &length_a, &data_a, NULL, NULL);
    status_b = napi_get_typedarray_info(env, args[1], &type_b, &length_b, &data_b, NULL, NULL);
    if (status_a != napi_ok || status_b != napi_ok || type_a != type_b || length_a != length_b) {
        napi_throw_error(env, NULL, "Both arguments must be typed arrays of matching types and dimensionality");
        return NULL;
    }

    // When dtype is unknown, try to resolve from optional 3rd argument or auto-detect
    if (dtype == nk_dtype_unknown_k) {
        if (argc == 3) {
            dtype = get_dtype(env, args[2]);
            if (dtype == nk_dtype_unknown_k) {
                napi_throw_error(env, NULL, "Unsupported dtype");
                return NULL;
            }
            if (!is_compatible_napi_type(type_a, dtype)) {
                napi_throw_error(env, NULL, "TypedArray type is not compatible with the specified dtype");
                return NULL;
            }
        }
        else {
            // Auto-detect from N-API TypedArray type (backward-compatible 4-type whitelist)
            if (type_a != napi_float64_array && type_a != napi_float32_array && type_a != napi_int8_array &&
                type_a != napi_uint8_array) {
                napi_throw_error( //
                    env, NULL,
                    "Only f64, f32, i8, u8 arrays are auto-detected; " //
                    "pass a DType as 3rd argument for other types");
                return NULL;
            }
            switch (type_a) {
            case napi_float64_array: dtype = nk_f64_k; break;
            case napi_float32_array: dtype = nk_f32_k; break;
            case napi_int8_array: dtype = nk_i8_k; break;
            case napi_uint8_array: dtype = nk_u8_k; break;
            default: break;
            }
        }
    }

    nk_metric_dense_punned_t metric = NULL;
    nk_capability_t capability = nk_cap_serial_k;
    nk_find_kernel_punned(kernel_kind, dtype, nk_cap_cpus_k, (nk_kernel_punned_t *)&metric, &capability);
    if (!metric || !capability) {
        napi_throw_error(env, missing_kernel_code, "Unsupported dtype for given metric");
        return NULL;
    }

    nk_dtype_t out_dtype = nk_kernel_output_dtype(kernel_kind, dtype);
    if (out_dtype == nk_dtype_unknown_k) {
        napi_throw_error(env, NULL, "Unsupported output dtype for given metric/input combination");
        return NULL;
    }

    // Typed-array lengths count storage values; kernels take logical dimensions.
    size_t dimensions = length_a * nk_dimensions_per_value(dtype);

    nk_scalar_buffer_t result;
    if (!check_status(env, metric(data_a, data_b, dimensions, &result, NULL))) return NULL;

    return nk_scalar_buffer_to_js_number(env, &result, out_dtype);
}

/** N-API entry for inner product, dot. */
napi_value api_ip(napi_env env, napi_callback_info info) {
    return dense(env, info, nk_kernel_dot_k, nk_dtype_unknown_k);
}

/** N-API entry for angular distance. */
napi_value api_angular(napi_env env, napi_callback_info info) {
    return dense(env, info, nk_kernel_angular_k, nk_dtype_unknown_k);
}

/** N-API entry for squared Euclidean distance. */
napi_value api_sqeuclidean(napi_env env, napi_callback_info info) {
    return dense(env, info, nk_kernel_sqeuclidean_k, nk_dtype_unknown_k);
}

/** N-API entry for Euclidean distance. */
napi_value api_euclidean(napi_env env, napi_callback_info info) {
    return dense(env, info, nk_kernel_euclidean_k, nk_dtype_unknown_k);
}

/** N-API entry for Kullback-Leibler divergence. */
napi_value api_kld(napi_env env, napi_callback_info info) {
    return dense(env, info, nk_kernel_kld_k, nk_dtype_unknown_k);
}

/** N-API entry for Jensen-Shannon distance. */
napi_value api_jsd(napi_env env, napi_callback_info info) {
    return dense(env, info, nk_kernel_jsd_k, nk_dtype_unknown_k);
}

/** N-API entry for Hamming distance. */
napi_value api_hamming(napi_env env, napi_callback_info info) { return dense(env, info, nk_kernel_hamming_k, nk_u1_k); }

/** N-API entry for Jaccard distance. */
napi_value api_jaccard(napi_env env, napi_callback_info info) { return dense(env, info, nk_kernel_jaccard_k, nk_u1_k); }

#pragma endregion Distance API

#pragma region Capabilities API

/** Device kinds, numbered as the TypeScript @c Device passes them. */
enum { device_cpu_k, device_cuda_k, device_rocm_k, device_metal_k };

/** Reads the @p count leading arguments of a @c Device call: a kind, then an ordinal. */
static int read_device_arguments(napi_env env, napi_callback_info info, size_t count, uint32_t *kind,
                                 uint32_t *ordinal) {
    size_t argc = 2;
    napi_value args[2];
    if (napi_get_cb_info(env, info, &argc, args, NULL, NULL) != napi_ok || argc < count ||
        napi_get_value_uint32(env, args[0], kind) != napi_ok ||
        (count == 2 && napi_get_value_uint32(env, args[1], ordinal) != napi_ok)) {
        napi_throw_error(env, NULL, "Expected a device kind, then an ordinal");
        return 0;
    }
    return 1;
}

/** Returns @p capabilities as a BigInt, or throws when @p status failed. */
static napi_value capabilities_or_throw(napi_env env, nk_status_t status, nk_capability_t capabilities) {
    if (!check_status(env, status)) return NULL;
    napi_value result;
    if (napi_create_bigint_uint64(env, (uint64_t)capabilities, &result) != napi_ok) return NULL;
    return result;
}

/** Counts the devices of a kind: one CPU, or the GPUs its runtime sees, zero without one. */
napi_value api_device_count(napi_env env, napi_callback_info info) {
    uint32_t kind;
    if (!read_device_arguments(env, info, 1, &kind, NULL)) return NULL;
    nk_size_t count = 1;
    nk_status_t status = nk_success_k;
    switch (kind) {
    case device_cpu_k: break;
    case device_cuda_k: status = nk_count_devices_cuda(&count); break;
    case device_rocm_k: status = nk_count_devices_rocm(&count); break;
    case device_metal_k: status = nk_count_devices_metal(&count); break;
    default: check_status(env, nk_missing_gpu_k); return NULL;
    }
    if (status == nk_missing_gpu_k) count = 0;
    else if (!check_status(env, status)) return NULL;
    napi_value result;
    if (napi_create_uint32(env, (uint32_t)count, &result) != napi_ok) return NULL;
    return result;
}

/** The capabilities a device of a kind and ordinal runs, whether or not they were compiled in. */
napi_value api_capabilities_detected(napi_env env, napi_callback_info info) {
    uint32_t kind, ordinal;
    if (!read_device_arguments(env, info, 2, &kind, &ordinal)) return NULL;
    nk_capability_t capabilities = 0;
    nk_status_t status;
    switch (kind) {
    case device_cpu_k: status = nk_capabilities_detected_cpu(&capabilities); break;
    case device_cuda_k: status = nk_capabilities_detected_cuda(ordinal, &capabilities); break;
    case device_rocm_k: status = nk_capabilities_detected_rocm(ordinal, &capabilities); break;
    case device_metal_k: status = nk_capabilities_detected_metal(ordinal, &capabilities); break;
    default: status = nk_missing_gpu_k;
    }
    return capabilities_or_throw(env, status, capabilities);
}

/** The capabilities compiled in, on a GPU only those whose code the device runs, whether or not it
 *  offers them. */
napi_value api_capabilities_compiled(napi_env env, napi_callback_info info) {
    uint32_t kind, ordinal;
    if (!read_device_arguments(env, info, 2, &kind, &ordinal)) return NULL;
    nk_capability_t capabilities = 0;
    nk_status_t status;
    switch (kind) {
    case device_cpu_k: status = nk_capabilities_compiled_cpu(&capabilities); break;
    case device_cuda_k: status = nk_capabilities_compiled_cuda(ordinal, &capabilities); break;
    case device_rocm_k: status = nk_capabilities_compiled_rocm(ordinal, &capabilities); break;
    case device_metal_k: status = nk_capabilities_compiled_metal(ordinal, &capabilities); break;
    default: status = nk_missing_gpu_k;
    }
    return capabilities_or_throw(env, status, capabilities);
}

/** The mask a device's kernel calls run within; on the CPU, what the library settled as it loaded. */
napi_value api_capabilities_enabled(napi_env env, napi_callback_info info) {
    uint32_t kind, ordinal;
    if (!read_device_arguments(env, info, 2, &kind, &ordinal)) return NULL;
    nk_capability_t capabilities = 0;
    nk_status_t status;
    switch (kind) {
    case device_cpu_k: status = nk_capabilities_enabled_cpu(&capabilities); break;
    case device_cuda_k: status = nk_capabilities_enabled_cuda(ordinal, &capabilities); break;
    case device_rocm_k: status = nk_capabilities_enabled_rocm(ordinal, &capabilities); break;
    case device_metal_k: status = nk_capabilities_enabled_metal(ordinal, &capabilities); break;
    default: status = nk_missing_gpu_k;
    }
    return capabilities_or_throw(env, status, capabilities);
}

/** Exports @c Capability, mapping each capability's name to its BigInt bit, and the @c cpus,
 *  @c gpus and @c any groups to theirs. */
static napi_status export_capability_names(napi_env env, napi_value exports) {
    napi_value names, value;
    napi_status status = napi_create_object(env, &names);
    if (status != napi_ok) return status;
    for (unsigned shift = 0; shift != 64; ++shift) {
        nk_capability_t const bit = (nk_capability_t)1 << shift;
        char name[NUMKONG_CAPABILITIES_NAME_CAPACITY];
        if (!nk_capabilities_name(bit, name, sizeof(name))) continue;
        if ((status = napi_create_bigint_uint64(env, (uint64_t)bit, &value)) != napi_ok ||
            (status = napi_set_named_property(env, names, name, value)) != napi_ok)
            return status;
    }
    struct {
        char const *name;
        nk_capability_t mask;
    } const groups[] = {{"cpus", nk_cap_cpus_k}, {"gpus", nk_cap_gpus_k}, {"any", nk_cap_any_k}};
    for (size_t group = 0; group != sizeof(groups) / sizeof(groups[0]); ++group)
        if ((status = napi_create_bigint_uint64(env, (uint64_t)groups[group].mask, &value)) != napi_ok ||
            (status = napi_set_named_property(env, names, groups[group].name, value)) != napi_ok)
            return status;
    return napi_set_named_property(env, exports, "Capability", names);
}

#pragma endregion Capabilities API

#pragma region Cast API

/** Converts a single value from a narrow type to f32. Reads uint32 bits, returns double. */
static napi_value cast_to_f32(napi_env env, napi_callback_info info, nk_dtype_t src_dtype) {
    size_t argc = 1;
    napi_value args[1];
    if (napi_get_cb_info(env, info, &argc, args, NULL, NULL) != napi_ok || argc != 1) {
        napi_throw_error(env, NULL, "Expected 1 argument");
        return NULL;
    }

    uint32_t bits;
    if (napi_get_value_uint32(env, args[0], &bits) != napi_ok) {
        napi_throw_error(env, NULL, "Argument must be a number");
        return NULL;
    }

    nk_f32_t f32_val;
    if (!check_status(env, nk_cast_best(&bits, src_dtype, &f32_val, nk_f32_k, 1, nk_cap_cpus_k, NULL)))
        return NULL;

    napi_value result;
    if (napi_create_double(env, (double)f32_val, &result) != napi_ok) return NULL;
    return result;
}

/** Converts a single f32 value to a narrow type. Reads double, returns uint32 bits. */
static napi_value cast_from_f32(napi_env env, napi_callback_info info, nk_dtype_t dst_dtype) {
    size_t argc = 1;
    napi_value args[1];
    if (napi_get_cb_info(env, info, &argc, args, NULL, NULL) != napi_ok || argc != 1) {
        napi_throw_error(env, NULL, "Expected 1 argument");
        return NULL;
    }

    double f32_dbl;
    if (napi_get_value_double(env, args[0], &f32_dbl) != napi_ok) {
        napi_throw_error(env, NULL, "Argument must be a number");
        return NULL;
    }

    nk_f32_t f32_val = (nk_f32_t)f32_dbl;
    uint32_t bits = 0;
    if (!check_status(env, nk_cast_best(&f32_val, nk_f32_k, &bits, dst_dtype, 1, nk_cap_cpus_k, NULL)))
        return NULL;

    napi_value result;
    if (napi_create_uint32(env, bits, &result) != napi_ok) return NULL;
    return result;
}

/** N-API entry for scalar f16-to-f32 conversion. */
napi_value api_cast_f16_to_f32(napi_env env, napi_callback_info info) { return cast_to_f32(env, info, nk_f16_k); }

/** N-API entry for scalar f32-to-f16 conversion. */
napi_value api_cast_f32_to_f16(napi_env env, napi_callback_info info) { return cast_from_f32(env, info, nk_f16_k); }

/** N-API entry for scalar bf16-to-f32 conversion. */
napi_value api_cast_bf16_to_f32(napi_env env, napi_callback_info info) { return cast_to_f32(env, info, nk_bf16_k); }

/** N-API entry for scalar f32-to-bf16 conversion. */
napi_value api_cast_f32_to_bf16(napi_env env, napi_callback_info info) { return cast_from_f32(env, info, nk_bf16_k); }

/** N-API entry for scalar e4m3-to-f32 conversion. */
napi_value api_cast_e4m3_to_f32(napi_env env, napi_callback_info info) { return cast_to_f32(env, info, nk_e4m3_k); }

/** N-API entry for scalar f32-to-e4m3 conversion. */
napi_value api_cast_f32_to_e4m3(napi_env env, napi_callback_info info) { return cast_from_f32(env, info, nk_e4m3_k); }

/** N-API entry for scalar e5m2-to-f32 conversion. */
napi_value api_cast_e5m2_to_f32(napi_env env, napi_callback_info info) { return cast_to_f32(env, info, nk_e5m2_k); }

/** N-API entry for scalar f32-to-e5m2 conversion. */
napi_value api_cast_f32_to_e5m2(napi_env env, napi_callback_info info) { return cast_from_f32(env, info, nk_e5m2_k); }

/**
 *  @brief Buffer casting function using nk_cast_best.
 *
 *  @code{.ts}
 *  (source: TypedArray, sourceType: DType, destination: TypedArray, destinationType: DType)
 *  @endcode
 *
 *  @param[in] env N-API environment.
 *  @param[in] info Callback info, the 4 positional arguments above.
 *  @return null, modifies the destination buffer in place.
 */
napi_value api_cast(napi_env env, napi_callback_info info) {
    size_t argc = 4;
    napi_value args[4];
    if (napi_get_cb_info(env, info, &argc, args, NULL, NULL) != napi_ok || argc != 4) {
        napi_throw_error(env, NULL, "cast requires 4 arguments: (src, srcType, dst, dstType)");
        return NULL;
    }

    void *src_data, *dst_data;
    size_t src_len, dst_len;
    napi_typedarray_type src_type, dst_type;
    if (napi_get_typedarray_info(env, args[0], &src_type, &src_len, &src_data, NULL, NULL) != napi_ok ||
        napi_get_typedarray_info(env, args[2], &dst_type, &dst_len, &dst_data, NULL, NULL) != napi_ok) {
        napi_throw_error(env, NULL, "cast takes a source and a destination TypedArray");
        return NULL;
    }

    nk_dtype_t src_dtype = get_dtype(env, args[1]);
    nk_dtype_t dst_dtype = get_dtype(env, args[3]);
    if (src_dtype == nk_dtype_unknown_k || dst_dtype == nk_dtype_unknown_k) {
        napi_throw_error(env, NULL, "Unsupported dtype");
        return NULL;
    }

    check_status(env, nk_cast_best(src_data, src_dtype, dst_data, dst_dtype, src_len, nk_cap_cpus_k, NULL));
    return NULL; // Modifies dst_data in place
}

#pragma endregion Cast API

#pragma region Packed API

/** Query packed buffer byte count, dotsPackedSize(columns, depth, dtype) → number. */
static napi_value api_dots_pack_size(napi_env env, napi_callback_info info) {
    size_t argc = 3;
    napi_value args[3];
    uint32_t columns, depth;
    if (napi_get_cb_info(env, info, &argc, args, NULL, NULL) != napi_ok || argc != 3 ||
        napi_get_value_uint32(env, args[0], &columns) != napi_ok ||
        napi_get_value_uint32(env, args[1], &depth) != napi_ok) {
        napi_throw_error(env, NULL, "dotsPackedSize requires 3 arguments: (columns, depth, dtype)");
        return NULL;
    }

    nk_dtype_t dtype = get_dtype(env, args[2]);
    if (dtype == nk_dtype_unknown_k) {
        napi_throw_error(env, NULL, "Unsupported dtype");
        return NULL;
    }

    nk_dots_pack_size_punned_t size_fn = NULL;
    nk_capability_t cap = nk_cap_serial_k;
    nk_find_kernel_punned(nk_kernel_dots_pack_size_k, dtype, nk_cap_cpus_k, (nk_kernel_punned_t *)&size_fn,
                          &cap);
    if (!size_fn) {
        napi_throw_error(env, missing_kernel_code, "dots_pack_size not available for this dtype");
        return NULL;
    }

    nk_workspace_t workspace;
    if (!check_status(env, size_fn((nk_size_t)columns, (nk_size_t)depth, &workspace))) return NULL;

    napi_value result;
    if (napi_create_double(env, (double)workspace.device.fastest_bytes, &result) != napi_ok) return NULL;
    return result;
}

/** Packs matrix B, or with @c nk_kernel_dots_pack_transposed_k its transpose read as depth rows
 *  of columns values, returning a packed ArrayBuffer for dotsPacked, angularsPacked, or
 *  euclideansPacked:
 *  dotsPack(data, columns, depth, stride, dtype) → ArrayBuffer. */
static napi_value api_dots_pack_common(napi_env env, napi_callback_info info, nk_kernel_kind_t pack_kind) {
    size_t argc = 5;
    napi_value args[5];
    void *data;
    size_t data_len;
    napi_typedarray_type arr_type;
    uint32_t columns, depth, stride;
    if (napi_get_cb_info(env, info, &argc, args, NULL, NULL) != napi_ok || argc != 5 ||
        napi_get_typedarray_info(env, args[0], &arr_type, &data_len, &data, NULL, NULL) != napi_ok ||
        napi_get_value_uint32(env, args[1], &columns) != napi_ok ||
        napi_get_value_uint32(env, args[2], &depth) != napi_ok ||
        napi_get_value_uint32(env, args[3], &stride) != napi_ok) {
        napi_throw_error(env, NULL, "Packing requires 5 arguments: (data, columns, depth, stride, dtype)");
        return NULL;
    }

    nk_dtype_t dtype = get_dtype(env, args[4]);
    if (dtype == nk_dtype_unknown_k) {
        napi_throw_error(env, NULL, "Unsupported dtype");
        return NULL;
    }

    // Get packed size
    nk_dots_pack_size_punned_t size_fn = NULL;
    nk_capability_t cap = nk_cap_serial_k;
    nk_find_kernel_punned(nk_kernel_dots_pack_size_k, dtype, nk_cap_cpus_k, (nk_kernel_punned_t *)&size_fn,
                          &cap);
    if (!size_fn) {
        napi_throw_error(env, missing_kernel_code, "dots_pack_size not available for this dtype");
        return NULL;
    }
    nk_workspace_t workspace;
    if (!check_status(env, size_fn((nk_size_t)columns, (nk_size_t)depth, &workspace))) return NULL;

    // Allocate V8-managed ArrayBuffer for packed data
    void *packed_data = NULL;
    napi_value arraybuffer;
    if (napi_create_arraybuffer(env, workspace.device.fastest_bytes, &packed_data, &arraybuffer) != napi_ok) {
        napi_throw_error(env, NULL, "Failed to allocate packed buffer");
        return NULL;
    }

    // Pack
    nk_dots_pack_punned_t pack_fn = NULL;
    cap = nk_cap_serial_k;
    nk_find_kernel_punned(pack_kind, dtype, nk_cap_cpus_k, (nk_kernel_punned_t *)&pack_fn, &cap);
    if (!pack_fn) {
        napi_throw_error(env, missing_kernel_code, "Packing not available for this dtype");
        return NULL;
    }
    if (!check_status(env, pack_fn(data, (nk_size_t)columns, (nk_size_t)depth, (nk_size_t)stride, packed_data,
                                   (nk_size_t)0, (nk_size_t)columns, NULL)))
        return NULL;

    return arraybuffer;
}

/** Reads the sizes back from a pack's header:
 *  dotsPackedShape(packed, dtype) → { columns, depth }, behind @c DotsPackedMatrix.shape. */
static napi_value api_dots_packed_shape(napi_env env, napi_callback_info info) {
    size_t argc = 2;
    napi_value args[2];
    if (napi_get_cb_info(env, info, &argc, args, NULL, NULL) != napi_ok || argc != 2) {
        napi_throw_error(env, NULL, "dotsPackedShape requires 2 arguments: (packed, dtype)");
        return NULL;
    }

    void *packed_data;
    size_t packed_len;
    // Every pack opens with a 64-byte header, as `DotsPackedMatrix` checks, whatever its payload
    if (napi_get_arraybuffer_info(env, args[0], &packed_data, &packed_len) != napi_ok || packed_len < 64) {
        napi_throw_error(env, NULL, "Invalid packed buffer");
        return NULL;
    }

    nk_dtype_t dtype = get_dtype(env, args[1]);
    if (dtype == nk_dtype_unknown_k) {
        napi_throw_error(env, NULL, "Unsupported dtype");
        return NULL;
    }

    nk_dots_packed_shape_punned_t shape_fn = NULL;
    nk_capability_t cap = nk_cap_serial_k;
    nk_find_kernel_punned(nk_kernel_dots_packed_shape_k, dtype, nk_cap_cpus_k, (nk_kernel_punned_t *)&shape_fn, &cap);
    if (!shape_fn) {
        napi_throw_error(env, missing_kernel_code, "dots_packed_shape not available for this dtype");
        return NULL;
    }

    nk_size_t columns = 0, depth = 0;
    if (!check_status(env, shape_fn(packed_data, &columns, &depth, NULL))) return NULL;

    napi_value result, js_columns, js_depth;
    if (napi_create_object(env, &result) != napi_ok ||
        napi_create_double(env, (double)columns, &js_columns) != napi_ok ||
        napi_create_double(env, (double)depth, &js_depth) != napi_ok ||
        napi_set_named_property(env, result, "columns", js_columns) != napi_ok ||
        napi_set_named_property(env, result, "depth", js_depth) != napi_ok)
        return NULL;
    return result;
}

static napi_value api_dots_pack(napi_env env, napi_callback_info info) {
    return api_dots_pack_common(env, info, nk_kernel_dots_pack_k);
}
static napi_value api_dots_pack_transposed(napi_env env, napi_callback_info info) {
    return api_dots_pack_common(env, info, nk_kernel_dots_pack_transposed_k);
}

/**
 *  @brief Shared dispatcher for packed operations, dots, angulars and euclideans.
 *
 *  @code{.ts}
 *  (a: TypedArray, packed: ArrayBuffer, result: TypedArray, rows: number, columns: number,
 *      depth: number, aStride: number, resultStride: number, dtype: DType, threads?: number)
 *  @endcode
 */
static napi_value api_packed_common(napi_env env, napi_callback_info info, nk_kernel_kind_t kernel_kind) {
    size_t argc = 10;
    napi_value args[10];
    if (napi_get_cb_info(env, info, &argc, args, NULL, NULL) != napi_ok || argc < 9 || argc > 10) {
        napi_throw_error(env, NULL, "Packed operation requires 9-10 arguments (last is optional threads)");
        return NULL;
    }

    void *a_data, *result_data;
    size_t a_len, result_len;
    napi_typedarray_type a_type, result_type;
    uint32_t rows, columns, depth, a_stride, result_stride;
    if (napi_get_typedarray_info(env, args[0], &a_type, &a_len, &a_data, NULL, NULL) != napi_ok ||
        napi_get_typedarray_info(env, args[2], &result_type, &result_len, &result_data, NULL, NULL) != napi_ok ||
        napi_get_value_uint32(env, args[3], &rows) != napi_ok ||
        napi_get_value_uint32(env, args[4], &columns) != napi_ok ||
        napi_get_value_uint32(env, args[5], &depth) != napi_ok ||
        napi_get_value_uint32(env, args[6], &a_stride) != napi_ok ||
        napi_get_value_uint32(env, args[7], &result_stride) != napi_ok) {
        napi_throw_error(env, NULL, "Packed operation takes typed arrays a and result, then integer sizes");
        return NULL;
    }

    void *packed_data;
    size_t packed_len;
    // Every pack opens with a 64-byte header, as `DotsPackedMatrix` checks, whatever its payload
    if (napi_get_arraybuffer_info(env, args[1], &packed_data, &packed_len) != napi_ok || packed_len < 64) {
        napi_throw_error(env, NULL, "Invalid packed buffer");
        return NULL;
    }

    nk_dtype_t dtype = get_dtype(env, args[8]);
    if (dtype == nk_dtype_unknown_k) {
        napi_throw_error(env, NULL, "Unsupported dtype");
        return NULL;
    }

    nk_dots_packed_punned_t kernel = NULL;
    nk_capability_t cap = nk_cap_serial_k;
    nk_find_kernel_punned(kernel_kind, dtype, nk_cap_cpus_k, (nk_kernel_punned_t *)&kernel, &cap);
    if (!kernel) {
        napi_throw_error(env, missing_kernel_code, "Packed kernel not available for this dtype");
        return NULL;
    }

    uint32_t threads = 1;
    if (argc == 10 && napi_get_value_uint32(env, args[9], &threads) != napi_ok) {
        napi_throw_error(env, NULL, "threads must be an integer");
        return NULL;
    }

    nk_dots_packed_task_t const task = {.kernel = kernel,
                                        .a = a_data,
                                        .b_packed = packed_data,
                                        .c = result_data,
                                        .rows = rows,
                                        .columns = columns,
                                        .depth = depth,
                                        .a_stride = a_stride,
                                        .c_stride = result_stride};
    check_status(env, nk_parallel_dots_packed(&task, threads));
    return NULL;
}

static napi_value api_dots_packed(napi_env env, napi_callback_info info) {
    return api_packed_common(env, info, nk_kernel_dots_packed_k);
}

/**
 *  @brief Both gradients of C = A × Bᵀ in F32, from A, the pack of B's transpose and C's gradient.
 *
 *  The gradient of A narrows C's gradient into the dtype of A and multiplies it by the transposed
 *  pack, passing no workspace, as dotsPacked does. The gradient of B takes what its kernel asks.
 *
 *  @code{.ts}
 *  (a: TypedArray, packed: ArrayBuffer, cGradient: Float32Array, aGradient: Float32Array,
 *      bGradient: Float32Array, rows: number, columns: number, depth: number, aStride: number,
 *      cGradientStride: number, aGradientStride: number, bGradientStride: number, dtype: DType)
 *  @endcode
 */
static napi_value api_dots_packed_gradients(napi_env env, napi_callback_info info) {
    size_t argc = 13;
    napi_value args[13];
    if (napi_get_cb_info(env, info, &argc, args, NULL, NULL) != napi_ok || argc != 13) {
        napi_throw_error(env, NULL, "dotsPackedGradients requires 13 arguments, in the order numkong.ts passes");
        return NULL;
    }

    void *a_data, *packed_data, *c_gradient_data, *a_gradient_data, *b_gradient_data;
    size_t length;
    napi_typedarray_type array_type;
    uint32_t rows, columns, depth, a_stride, c_gradient_stride, a_gradient_stride, b_gradient_stride;
    if (napi_get_typedarray_info(env, args[0], &array_type, &length, &a_data, NULL, NULL) != napi_ok ||
        napi_get_arraybuffer_info(env, args[1], &packed_data, &length) != napi_ok ||
        napi_get_typedarray_info(env, args[2], &array_type, &length, &c_gradient_data, NULL, NULL) != napi_ok ||
        napi_get_typedarray_info(env, args[3], &array_type, &length, &a_gradient_data, NULL, NULL) != napi_ok ||
        napi_get_typedarray_info(env, args[4], &array_type, &length, &b_gradient_data, NULL, NULL) != napi_ok ||
        napi_get_value_uint32(env, args[5], &rows) != napi_ok ||
        napi_get_value_uint32(env, args[6], &columns) != napi_ok ||
        napi_get_value_uint32(env, args[7], &depth) != napi_ok ||
        napi_get_value_uint32(env, args[8], &a_stride) != napi_ok ||
        napi_get_value_uint32(env, args[9], &c_gradient_stride) != napi_ok ||
        napi_get_value_uint32(env, args[10], &a_gradient_stride) != napi_ok ||
        napi_get_value_uint32(env, args[11], &b_gradient_stride) != napi_ok) {
        napi_throw_error(env, NULL, "dotsPackedGradients takes typed arrays, an ArrayBuffer pack and integer sizes");
        return NULL;
    }

    nk_dtype_t dtype = get_dtype(env, args[12]);
    if (dtype == nk_dtype_unknown_k) {
        napi_throw_error(env, NULL, "Unsupported dtype");
        return NULL;
    }

    nk_dots_packed_punned_t a_kernel = NULL;
    nk_dots_packed_gradients_punned_t b_kernel = NULL;
    nk_dots_packed_gradients_workspace_punned_t b_workspace_kernel = NULL;
    nk_capability_t a_capability = 0, b_capability = 0;
    nk_find_kernel_punned(nk_kernel_dots_packed_k, dtype, nk_cap_cpus_k, (nk_kernel_punned_t *)&a_kernel,
                          &a_capability);
    nk_find_kernel_punned(nk_kernel_dots_packed_gradients_k, dtype, nk_cap_cpus_k, (nk_kernel_punned_t *)&b_kernel,
                          &b_capability);
    nk_find_kernel_punned(nk_kernel_dots_packed_gradients_workspace_k, dtype, b_capability,
                          (nk_kernel_punned_t *)&b_workspace_kernel, &b_capability);
    if (!a_kernel || !b_kernel || !b_workspace_kernel) {
        napi_throw_error(env, missing_kernel_code, "dotsPackedGradients not available for this dtype");
        return NULL;
    }
    nk_workspace_t b_workspace = {0};
    nk_status_t status = b_workspace_kernel(rows, columns, depth, &b_workspace, NULL);
    if (status != nk_success_k) {
        check_status(env, status);
        return NULL;
    }

    nk_size_t const narrowed_stride = (nk_size_t)columns * nk_dtype_bits(dtype) / NUMKONG_BITS_PER_BYTE;
    nk_byte_t *const narrowed = malloc(rows * narrowed_stride + 1);
    nk_byte_t *const b_workspace_allocation =
        b_workspace.device.fastest_bytes ? malloc(b_workspace.device.fastest_bytes + nk_default_alignment_k - 1) : NULL;
    if (!narrowed || (b_workspace.device.fastest_bytes && !b_workspace_allocation)) {
        free(narrowed), free(b_workspace_allocation);
        napi_throw_error(env, NULL, "Failed to allocate the narrowed gradient of C or the workspace of B's");
        return NULL;
    }
    nk_size_t const b_workspace_padding =
        (nk_default_alignment_k - (uintptr_t)b_workspace_allocation % nk_default_alignment_k) % nk_default_alignment_k;
    nk_byte_t *const b_workspace_data = b_workspace_allocation ? b_workspace_allocation + b_workspace_padding : NULL;
    nk_byte_t const *const c_gradient_bytes = c_gradient_data;
    for (nk_size_t row = 0; row < rows && status == nk_success_k; ++row)
        status = nk_cast_best(c_gradient_bytes + row * c_gradient_stride, nk_f32_k, narrowed + row * narrowed_stride,
                              dtype, columns, nk_cap_cpus_k, NULL);
    if (status == nk_success_k)
        status = a_kernel(narrowed, packed_data, a_gradient_data, rows, depth, columns, narrowed_stride,
                          a_gradient_stride, NULL, 0, NULL);
    if (status == nk_success_k)
        status = b_kernel(c_gradient_data, a_data, b_gradient_data, rows, columns, depth, c_gradient_stride, a_stride,
                          b_gradient_stride, b_workspace_data, b_workspace.device.fastest_bytes, NULL);
    free(narrowed), free(b_workspace_allocation);
    check_status(env, status);
    return NULL;
}
static napi_value api_angulars_packed(napi_env env, napi_callback_info info) {
    return api_packed_common(env, info, nk_kernel_angulars_packed_k);
}
static napi_value api_euclideans_packed(napi_env env, napi_callback_info info) {
    return api_packed_common(env, info, nk_kernel_euclideans_packed_k);
}

/**
 *  @brief Shared dispatcher for symmetric operations, dots, angulars and euclideans.
 *
 *  @code{.ts}
 *  (vectors: TypedArray, result: TypedArray, nVectors: number, depth: number,
 *      vectorsStride: number, resultStride: number, rowsBegin: number, rowsEnd: number,
 *      dtype: DType, threads?: number)
 *  @endcode
 */
static napi_value api_symmetric_common(napi_env env, napi_callback_info info, nk_kernel_kind_t kernel_kind) {
    size_t argc = 10;
    napi_value args[10];
    if (napi_get_cb_info(env, info, &argc, args, NULL, NULL) != napi_ok || argc < 9 || argc > 10) {
        napi_throw_error(env, NULL, "Symmetric operation requires 9-10 arguments (last is optional threads)");
        return NULL;
    }

    void *vectors_data, *result_data;
    size_t vectors_len, result_len;
    napi_typedarray_type vectors_type, result_type;
    uint32_t vector_count, depth, vectors_stride, result_stride, rows_begin, rows_end;
    if (napi_get_typedarray_info(env, args[0], &vectors_type, &vectors_len, &vectors_data, NULL, NULL) != napi_ok ||
        napi_get_typedarray_info(env, args[1], &result_type, &result_len, &result_data, NULL, NULL) != napi_ok ||
        napi_get_value_uint32(env, args[2], &vector_count) != napi_ok ||
        napi_get_value_uint32(env, args[3], &depth) != napi_ok ||
        napi_get_value_uint32(env, args[4], &vectors_stride) != napi_ok ||
        napi_get_value_uint32(env, args[5], &result_stride) != napi_ok ||
        napi_get_value_uint32(env, args[6], &rows_begin) != napi_ok ||
        napi_get_value_uint32(env, args[7], &rows_end) != napi_ok) {
        napi_throw_error(env, NULL, "Symmetric operation takes typed arrays vectors and result, then integer sizes");
        return NULL;
    }

    nk_dtype_t dtype = get_dtype(env, args[8]);
    if (dtype == nk_dtype_unknown_k) {
        napi_throw_error(env, NULL, "Unsupported dtype");
        return NULL;
    }

    nk_dots_symmetric_punned_t kernel = NULL;
    nk_capability_t cap = nk_cap_serial_k;
    nk_find_kernel_punned(kernel_kind, dtype, nk_cap_cpus_k, (nk_kernel_punned_t *)&kernel, &cap);
    if (!kernel) {
        napi_throw_error(env, missing_kernel_code, "Symmetric kernel not available for this dtype");
        return NULL;
    }

    uint32_t threads = 1;
    if (argc == 10 && napi_get_value_uint32(env, args[9], &threads) != napi_ok) {
        napi_throw_error(env, NULL, "threads must be an integer");
        return NULL;
    }

    nk_dots_symmetric_task_t const task = {.kernel = kernel,
                                           .vectors = vectors_data,
                                           .vector_count = vector_count,
                                           .depth = depth,
                                           .vectors_stride = vectors_stride,
                                           .result = result_data,
                                           .result_stride = result_stride,
                                           .rows_begin = rows_begin,
                                           .rows_end = rows_end};
    check_status(env, nk_parallel_dots_symmetric(&task, threads));
    return NULL;
}

static napi_value api_dots_symmetric(napi_env env, napi_callback_info info) {
    return api_symmetric_common(env, info, nk_kernel_dots_symmetric_k);
}
static napi_value api_angulars_symmetric(napi_env env, napi_callback_info info) {
    return api_symmetric_common(env, info, nk_kernel_angulars_symmetric_k);
}
static napi_value api_euclideans_symmetric(napi_env env, napi_callback_info info) {
    return api_symmetric_common(env, info, nk_kernel_euclideans_symmetric_k);
}

#pragma endregion Packed API

#pragma region Module Init

/** Registers a C function as a named JavaScript export. */
static napi_status export_function(napi_env env, napi_value exports, char const *name, napi_callback func) {
    napi_value fn;
    napi_status status = napi_create_function(env, name, NAPI_AUTO_LENGTH, func, NULL, &fn);
    if (status != napi_ok) return status;
    return napi_set_named_property(env, exports, name, fn);
}

/** Module initialization — exports all functions, detects CPU capabilities. */
napi_value Init(napi_env env, napi_value exports) {
    if (export_function(env, exports, "dot", api_ip) != napi_ok ||
        export_function(env, exports, "inner", api_ip) != napi_ok ||
        export_function(env, exports, "sqeuclidean", api_sqeuclidean) != napi_ok ||
        export_function(env, exports, "euclidean", api_euclidean) != napi_ok ||
        export_function(env, exports, "angular", api_angular) != napi_ok ||
        export_function(env, exports, "hamming", api_hamming) != napi_ok ||
        export_function(env, exports, "jaccard", api_jaccard) != napi_ok ||
        export_function(env, exports, "kullbackleibler", api_kld) != napi_ok ||
        export_function(env, exports, "jensenshannon", api_jsd) != napi_ok ||
        export_function(env, exports, "deviceCount", api_device_count) != napi_ok ||
        export_function(env, exports, "capabilitiesDetected", api_capabilities_detected) != napi_ok ||
        export_function(env, exports, "capabilitiesCompiled", api_capabilities_compiled) != napi_ok ||
        export_function(env, exports, "capabilitiesEnabled", api_capabilities_enabled) != napi_ok ||
        export_capability_names(env, exports) != napi_ok ||
        export_function(env, exports, "castF16ToF32", api_cast_f16_to_f32) != napi_ok ||
        export_function(env, exports, "castF32ToF16", api_cast_f32_to_f16) != napi_ok ||
        export_function(env, exports, "castBF16ToF32", api_cast_bf16_to_f32) != napi_ok ||
        export_function(env, exports, "castF32ToBF16", api_cast_f32_to_bf16) != napi_ok ||
        export_function(env, exports, "castE4M3ToF32", api_cast_e4m3_to_f32) != napi_ok ||
        export_function(env, exports, "castF32ToE4M3", api_cast_f32_to_e4m3) != napi_ok ||
        export_function(env, exports, "castE5M2ToF32", api_cast_e5m2_to_f32) != napi_ok ||
        export_function(env, exports, "castF32ToE5M2", api_cast_f32_to_e5m2) != napi_ok ||
        export_function(env, exports, "cast", api_cast) != napi_ok ||
        export_function(env, exports, "dotsPackedSize", api_dots_pack_size) != napi_ok ||
        export_function(env, exports, "dotsPack", api_dots_pack) != napi_ok ||
        export_function(env, exports, "dotsPackTransposed", api_dots_pack_transposed) != napi_ok ||
        export_function(env, exports, "dotsPackedShape", api_dots_packed_shape) != napi_ok ||
        export_function(env, exports, "dotsPacked", api_dots_packed) != napi_ok ||
        export_function(env, exports, "dotsPackedGradients", api_dots_packed_gradients) != napi_ok ||
        export_function(env, exports, "angularsPacked", api_angulars_packed) != napi_ok ||
        export_function(env, exports, "euclideansPacked", api_euclideans_packed) != napi_ok ||
        export_function(env, exports, "dotsSymmetric", api_dots_symmetric) != napi_ok ||
        export_function(env, exports, "angularsSymmetric", api_angulars_symmetric) != napi_ok ||
        export_function(env, exports, "euclideansSymmetric", api_euclideans_symmetric) != napi_ok) {
        return NULL;
    }
    return exports;
}

#pragma endregion Module Init

NAPI_MODULE(NODE_GYP_MODULE_NAME, Init)
