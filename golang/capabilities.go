// Devices, their capability bits, and the per-thread SIMD state.
//
// File: golang/capabilities.go
// Author: Ash Vardanian
// Date: October 19, 2023

package numkong

// #include "numkong/numkong.h"
//
// typedef nk_status_t (*cpu_query_t)(nk_capability_t *);
// typedef nk_status_t (*gpu_query_t)(nk_size_t, nk_capability_t *);
// static nk_status_t query_cpu(cpu_query_t query, nk_capability_t *mask) { return query(mask); }
// static nk_status_t query_gpu(gpu_query_t query, nk_size_t ordinal, nk_capability_t *mask) {
//     return query(ordinal, mask);
// }
import "C"
import "runtime"

// Capability is one capability of a CPU or a GPU, or a set of them.
type Capability uint64

// CPU capability bit masks, each capability group ascending by dispatch preference
const (
	CapSerial      Capability = C.nk_cap_serial_k      // Always: Fallback
	CapNEON        Capability = C.nk_cap_neon_k        // 2013: ARM NEON
	CapNEONHalf    Capability = C.nk_cap_neonhalf_k    // 2017: ARM NEON FP16
	CapNEONBFDot   Capability = C.nk_cap_neonbfdot_k   // 2020: ARM NEON BF16
	CapNEONFHM     Capability = C.nk_cap_neonfhm_k     // 2018: ARM NEON FP16 FML
	CapNEONSDot    Capability = C.nk_cap_neonsdot_k    // 2017: ARM NEON i8 dot
	CapNEONFP8     Capability = C.nk_cap_neonfp8_k     // ARM NEON FP8
	CapSVE         Capability = C.nk_cap_sve_k         // 2020: ARM SVE
	CapSVEHalf     Capability = C.nk_cap_svehalf_k     // 2020: ARM SVE FP16
	CapSVESDot     Capability = C.nk_cap_svesdot_k     // 2020: ARM SVE i8 dot
	CapSVEBFDot    Capability = C.nk_cap_svebfdot_k    // 2021: ARM SVE BF16
	CapSVE2        Capability = C.nk_cap_sve2_k        // 2022: ARM SVE2
	CapSME         Capability = C.nk_cap_sme_k         // 2024: ARM SME
	CapSMEF64      Capability = C.nk_cap_smef64_k      // 2024: ARM SME F64
	CapSMEBI32     Capability = C.nk_cap_smebi32_k     // 2025+: ARM SME BI32I32
	CapHaswell     Capability = C.nk_cap_haswell_k     // 2013: Intel AVX2
	CapAlder       Capability = C.nk_cap_alder_k       // 2021: Intel AVX2+VNNI
	CapSierra      Capability = C.nk_cap_sierra_k      // 2024: Intel AVXVNNIINT8
	CapSkylake     Capability = C.nk_cap_skylake_k     // 2017: Intel AVX-512
	CapIceLake     Capability = C.nk_cap_icelake_k     // 2019: Intel AVX-512 VNNI
	CapGenoa       Capability = C.nk_cap_genoa_k       // 2020: AMD AVX-512 BF16
	CapTurin       Capability = C.nk_cap_turin_k       // 2024: AMD Turin AVX-512 CD
	CapSapphire    Capability = C.nk_cap_sapphire_k    // 2023: Intel AVX-512 FP16
	CapDiamond     Capability = C.nk_cap_diamond_k     // 2025+: Intel AVX10.2
	CapSapphireAMX Capability = C.nk_cap_sapphireamx_k // 2023: Intel Sapphire AMX
	CapGraniteAMX  Capability = C.nk_cap_graniteamx_k  // 2024: Intel Granite AMX FP16
	CapDiamondAMX  Capability = C.nk_cap_diamondamx_k  // Intel Diamond Rapids AMX
	CapRVV         Capability = C.nk_cap_rvv_k         // 2023: RISC-V Vector
	CapRVVBF16     Capability = C.nk_cap_rvvbf16_k     // 2023: RISC-V Zvfbfwma
	CapRVVHalf     Capability = C.nk_cap_rvvhalf_k     // 2023: RISC-V Zvfh
	CapRVVBB       Capability = C.nk_cap_rvvbb_k       // RISC-V: Byte-Byte extensions
	CapV128        Capability = C.nk_cap_v128_k        // 2021: WASM SIMD128
	CapV128Relaxed Capability = C.nk_cap_v128relaxed_k // 2022: WASM Relaxed SIMD
	CapPowerVSX    Capability = C.nk_cap_powervsx_k    // Power VSX 128-bit SIMD
	CapLoongsonASX Capability = C.nk_cap_loongsonasx_k // LoongArch LASX 256-bit SIMD
	CapPowerMMA    Capability = C.nk_cap_powermma_k    // 2021: Power ISA 3.1 Matrix-Multiply Assist

	CapCUDA           Capability = C.nk_cap_cuda_k           // Any CUDA device
	CapAmpere         Capability = C.nk_cap_ampere_k         // 2020: NVIDIA SM 8.0
	CapAda            Capability = C.nk_cap_ada_k            // 2022: NVIDIA SM 8.9
	CapHopper         Capability = C.nk_cap_hopper_k         // 2022: NVIDIA SM 9.x
	CapBlackwell      Capability = C.nk_cap_blackwell_k      // 2024: NVIDIA SM 10.x
	CapBlackwellRTX   Capability = C.nk_cap_blackwellrtx_k   // 2025: NVIDIA SM 12.x
	CapBlackwellUltra Capability = C.nk_cap_blackwellultra_k // 2025: NVIDIA SM 10.3
	CapROCm           Capability = C.nk_cap_rocm_k           // Any ROCm device
	CapCDNA3          Capability = C.nk_cap_cdna3_k          // 2023: AMD gfx942
	CapCDNA4          Capability = C.nk_cap_cdna4_k          // 2025: AMD gfx950
	CapCDNA5          Capability = C.nk_cap_cdna5_k          // AMD gfx1250
	CapMetal          Capability = C.nk_cap_metal_k          // Any Metal device
	CapApple9         Capability = C.nk_cap_apple9_k         // 2023: Apple GPU family 9
	CapApple10        Capability = C.nk_cap_apple10_k        // Apple GPU family 10

	CapCPUs Capability = C.nk_cap_cpus_k // Every CPU capability, which every kernel call passes
	CapGPUs Capability = C.nk_cap_gpus_k // Every GPU capability
	CapAny  Capability = ^Capability(0)  // Every capability
)

// DeviceKind is the runtime a device belongs to, as the `nk_<kind>_*` C functions name it.
type DeviceKind int

// Device kinds, one per family of `nk_<kind>_*` C functions.
const (
	DeviceCPU DeviceKind = iota
	DeviceCUDA
	DeviceROCm
	DeviceMetal
)

// Device is one device NumKong can run kernels on: the host CPU, or a GPU by its runtime's own
// ordinal, the one `cudaSetDevice` or `hipSetDevice` takes, or the position in Metal's device list.
type Device struct {
	Kind    DeviceKind
	Ordinal int
}

// CPU returns the host CPU, which every build has.
func CPU() Device { return Device{Kind: DeviceCPU} }

// CountDevices returns how many devices of kind the process sees: one CPU, or the GPUs its runtime
// counts, zero without one.
func CountDevices(kind DeviceKind) (int, error) {
	count := C.nk_size_t(1)
	var status C.nk_status_t = C.nk_success_k
	switch kind {
	case DeviceCPU:
	case DeviceCUDA:
		status = C.nk_count_devices_cuda(&count)
	case DeviceROCm:
		status = C.nk_count_devices_rocm(&count)
	case DeviceMetal:
		status = C.nk_count_devices_metal(&count)
	default:
		return 0, statusError(C.nk_missing_gpu_k)
	}
	if status == C.nk_missing_gpu_k {
		return 0, nil
	}
	return int(count), statusError(status)
}

// NewDevice returns device ordinal of kind, failing past the last one.
func NewDevice(kind DeviceKind, ordinal int) (Device, error) {
	count, err := CountDevices(kind)
	if err == nil && (ordinal < 0 || ordinal >= count) {
		err = statusError(C.nk_missing_gpu_k)
	}
	return Device{Kind: kind, Ordinal: ordinal}, err
}

// query returns the mask that the query of d's kind writes.
func (d Device) query(cpu C.cpu_query_t, cuda, rocm, metal C.gpu_query_t) (Capability, error) {
	var mask C.nk_capability_t
	ordinal := C.nk_size_t(d.Ordinal)
	var status C.nk_status_t = C.nk_missing_gpu_k
	switch d.Kind {
	case DeviceCPU:
		status = C.query_cpu(cpu, &mask)
	case DeviceCUDA:
		status = C.query_gpu(cuda, ordinal, &mask)
	case DeviceROCm:
		status = C.query_gpu(rocm, ordinal, &mask)
	case DeviceMetal:
		status = C.query_gpu(metal, ordinal, &mask)
	}
	return Capability(mask), statusError(status)
}

// CapabilitiesDetected returns the capabilities d runs, whether or not they were compiled in.
func (d Device) CapabilitiesDetected() (Capability, error) {
	return d.query(C.cpu_query_t(C.nk_capabilities_detected_cpu), C.gpu_query_t(C.nk_capabilities_detected_cuda),
		C.gpu_query_t(C.nk_capabilities_detected_rocm), C.gpu_query_t(C.nk_capabilities_detected_metal))
}

// CapabilitiesCompiled returns the capabilities whose kernels were compiled in, on a GPU only
// those whose code d runs, whether or not d offers them.
func (d Device) CapabilitiesCompiled() (Capability, error) {
	return d.query(C.cpu_query_t(C.nk_capabilities_compiled_cpu), C.gpu_query_t(C.nk_capabilities_compiled_cuda),
		C.gpu_query_t(C.nk_capabilities_compiled_rocm), C.gpu_query_t(C.nk_capabilities_compiled_metal))
}

// CapabilitiesEnabled returns the mask d's kernel calls run within: [Device.CapabilitiesDetected]
// and [Device.CapabilitiesCompiled] at once. On the CPU the library settles it as it loads, it
// always has [CapSerial], and every kernel call of this package passes [CapCPUs] clamped to it.
func (d Device) CapabilitiesEnabled() (Capability, error) {
	return d.query(C.cpu_query_t(C.nk_capabilities_enabled_cpu), C.gpu_query_t(C.nk_capabilities_enabled_cuda),
		C.gpu_query_t(C.nk_capabilities_enabled_rocm), C.gpu_query_t(C.nk_capabilities_enabled_metal))
}

// ConfigureThread pins the goroutine to an OS thread, configures its SIMD state for capabilities,
// usually the CPU's [Device.CapabilitiesEnabled], and returns the unlock function. Call it,
// typically via defer, once the SIMD work is done. An error leaves the thread unlocked, and GPUs
// have no thread state to configure.
func (d Device) ConfigureThread(capabilities Capability) (func(), error) {
	if d.Kind != DeviceCPU {
		return func() {}, statusError(C.nk_missing_kernel_k)
	}
	runtime.LockOSThread()
	if err := statusError(C.nk_configure_thread_cpu(C.nk_capability_t(capabilities))); err != nil {
		runtime.UnlockOSThread()
		return func() {}, err
	}
	return runtime.UnlockOSThread, nil
}

// Status is the failed nk_status_t of a call. Match it with [errors.Is] and the constants below.
type Status int32

// The statuses a failed call returns.
const (
	StatusBadAlloc             Status = C.nk_bad_alloc_k              // memory ran out
	StatusUnexpectedDimensions Status = C.nk_unexpected_dimensions_k  // lengths, counts or shapes contradict each other
	StatusMissingGPU           Status = C.nk_missing_gpu_k            // no such GPU of this vendor answers
	StatusDeviceCodeMismatch   Status = C.nk_device_code_mismatch_k   // device code lacks the kernel or failed to run it
	StatusDeviceMemoryMismatch Status = C.nk_device_memory_mismatch_k // the device cannot address an operand
	StatusMissingKernel        Status = C.nk_missing_kernel_k         // no capability in the mask has the kernel
	StatusMisaligned           Status = C.nk_misaligned_k             // an operand breaks the alignment contract
	StatusMissingLibrary       Status = C.nk_missing_library_k        // the build links no library
	StatusUnsupported          Status = C.nk_unsupported_k            // the build leaves out the kernel
)

// Error describes the status, implementing the error interface.
func (s Status) Error() string { return C.GoString(C.nk_status_name(C.nk_status_t(s))) }

// statusError returns a failed status as an error, or nil on success.
func statusError(status C.nk_status_t) error {
	if status == C.nk_success_k {
		return nil
	}
	return Status(status)
}

// Contains reports whether any bit of capability is in c.
func (c Capability) Contains(capability Capability) bool { return c&capability != 0 }

// String names the capabilities in c, comma-separated, like "serial,haswell".
func (c Capability) String() string {
	var names [C.NUMKONG_CAPABILITIES_NAME_CAPACITY]C.char
	length := C.nk_capabilities_name(C.nk_capability_t(c), &names[0], C.NUMKONG_CAPABILITIES_NAME_CAPACITY)
	return C.GoStringN(&names[0], C.int(length))
}
