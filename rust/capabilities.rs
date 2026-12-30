//! Capabilities, the unified memory and streams that take them, and the status each C call returns.
//!
//! The CPU and each GPU report their [`Capabilities`] along two axes that have nothing to do with
//! each other, plus the set dispatch uses:
//!
//! - [`Capabilities::detected_cpu`], [`Capabilities::detected_cuda`]: what the CPU or one GPU can
//!   execute, from CPUID / `getauxval` / HWCAP on the CPU and from the runtime on a GPU
//! - [`Capabilities::compiled_cpu`], [`Capabilities::compiled_cuda`]: what this binary contains,
//!   from the build's probes, and on a GPU only the code that one device runs
//! - [`Capabilities::enabled_cpu`], [`Capabilities::enabled_cuda`]: what dispatch runs within —
//!   both axes at once, which the library settles for the CPU as it loads
//!
//! ROCm and Metal have the same functions. Only these and [`Stream::new`] take a GPU's ordinal:
//! everything else takes the stream, which names the device and carries its mask. Reach for the
//! `enabled` ones unless you specifically mean one of the raw axes. A `detected` mask alone
//! describes the machine and says nothing about whether a kernel was compiled in, so selecting on
//! it claims hardware support for code that may not exist in this build.
//!
//! This module also provides:
//!
//! - [`Capability`]: One capability — NEON, Skylake, Hopper, etc.
//! - [`Stream`]: The queue of one [`Vendor`]'s device, which [`Stream::scope`] joins so verbs can
//!   stay safe, as [`CPUStream`], [`CUDAStream`], [`HIPStream`] or [`MetalStream`]
//! - [`Scope`]: The span of such a body, which the safe `_on` verbs queue on
//! - [`CUDAUnifiedAllocator`]: Memory the host and the device of a stream both address
//! - [`CUDAPinnedAllocator`], [`CUDADeviceAllocator`]: Host memory that device copies without
//!   staging, and memory only it addresses, which [`Scope::memory_copy`] moves between
//! - `HIP` and `Metal` twins of the three, each on streams of its own vendor alone
//! - [`StreamAllocator`]: What a pack lives in, whose stream decides the layout, over the blocks of
//!   a [`BlockAllocator`]
//! - [`Error`]: What every fallible call reports, its [`Status`] numbered as C numbers it
//!
//! File: rust/capabilities.rs
//! Author: Ash Vardanian
//! Date: March 8, 2026

use core::{
    alloc::Layout,
    ffi::{CStr, c_char, c_void},
    fmt,
    marker::PhantomData,
    mem::ManuallyDrop,
    ops::BitOr,
    ptr::NonNull,
};

use crate::tensor::{AllocError, Allocator, Global};

#[allow(non_camel_case_types)]
pub(crate) type nk_capability_t = u64;
#[allow(non_camel_case_types)]
pub(crate) type nk_size_t = usize;
#[allow(non_camel_case_types)]
pub(crate) type nk_status_t = i32;
#[allow(non_camel_case_types)]
pub(crate) type nk_dtype_t = u32;

/// C's `nk_allocator_t`, the callbacks and handle a policy fills.
#[allow(non_camel_case_types)]
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct nk_allocator_t {
    allocate: Option<unsafe extern "C" fn(nk_size_t, *mut c_void, *mut c_void) -> *mut c_void>,
    free: Option<unsafe extern "C" fn(*mut c_void, nk_size_t, *mut c_void, *mut c_void)>,
    handle: *mut c_void,
}

/// C's `nk_allocator_init_unified_best` and its pinned and device twins.
type AllocatorInit = unsafe extern "C" fn(*mut nk_allocator_t, nk_capability_t) -> nk_status_t;

#[link(name = "numkong")]
unsafe extern "C" {
    fn nk_capabilities_detected_cpu(capabilities: *mut nk_capability_t) -> nk_status_t;
    fn nk_capabilities_compiled_cpu(capabilities: *mut nk_capability_t) -> nk_status_t;
    fn nk_capabilities_enabled_cpu(capabilities: *mut nk_capability_t) -> nk_status_t;
    fn nk_configure_thread_cpu(capabilities: nk_capability_t) -> nk_status_t;
    fn nk_count_devices_cuda(count: *mut nk_size_t) -> nk_status_t;
    fn nk_capabilities_detected_cuda(ordinal: nk_size_t, capabilities: *mut nk_capability_t) -> nk_status_t;
    fn nk_capabilities_compiled_cuda(ordinal: nk_size_t, capabilities: *mut nk_capability_t) -> nk_status_t;
    fn nk_capabilities_enabled_cuda(ordinal: nk_size_t, capabilities: *mut nk_capability_t) -> nk_status_t;
    fn nk_count_devices_rocm(count: *mut nk_size_t) -> nk_status_t;
    fn nk_capabilities_detected_rocm(ordinal: nk_size_t, capabilities: *mut nk_capability_t) -> nk_status_t;
    fn nk_capabilities_compiled_rocm(ordinal: nk_size_t, capabilities: *mut nk_capability_t) -> nk_status_t;
    fn nk_capabilities_enabled_rocm(ordinal: nk_size_t, capabilities: *mut nk_capability_t) -> nk_status_t;
    fn nk_count_devices_metal(count: *mut nk_size_t) -> nk_status_t;
    fn nk_capabilities_detected_metal(ordinal: nk_size_t, capabilities: *mut nk_capability_t) -> nk_status_t;
    fn nk_capabilities_compiled_metal(ordinal: nk_size_t, capabilities: *mut nk_capability_t) -> nk_status_t;
    fn nk_capabilities_enabled_metal(ordinal: nk_size_t, capabilities: *mut nk_capability_t) -> nk_status_t;
    fn nk_allocator_init_unified_best(allocator: *mut nk_allocator_t, capabilities: nk_capability_t) -> nk_status_t;
    fn nk_allocator_init_device_best(allocator: *mut nk_allocator_t, capabilities: nk_capability_t) -> nk_status_t;
    fn nk_allocator_init_pinned_best(allocator: *mut nk_allocator_t, capabilities: nk_capability_t) -> nk_status_t;
    fn nk_memory_copy_best(
        target: *mut c_void,
        source: *const c_void,
        bytes: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_stream_synchronize_best(capabilities: nk_capability_t, stream: *mut c_void) -> nk_status_t;
    fn nk_capabilities_name(capabilities: nk_capability_t, buffer: *mut c_char, capacity: nk_size_t) -> nk_size_t;
    fn nk_status_name(status: nk_status_t) -> *const c_char;
}

/// What an [`Error`] reports: C's `nk_status_t`, each variant holding the header's value.
///
/// A negative value means the call wrote nothing. A code the header this crate was built from does
/// not list, like the positive values C reserves for results written with a caveat, reads as
/// [`Status::Unrecognized`], and success is the `Ok` side of [`Result`].
#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Status {
    /// `nk_bad_alloc_k`: the queue could not take more memory, or record another block.
    BadAlloc = -10,
    /// `nk_unexpected_dimensions_k`: operand shapes contradict each other.
    UnexpectedDimensions = -15,
    /// `nk_missing_gpu_k`: no GPU of the vendor this build targets answers.
    MissingGPU = -16,
    /// `nk_device_code_mismatch_k`: the device code lacks the kernel, or it failed to run.
    DeviceCodeMismatch = -17,
    /// `nk_device_memory_mismatch_k`: an operand lies in memory the device cannot address.
    DeviceMemoryMismatch = -18,
    /// `nk_missing_kernel_k`: no capability in the capability mask has this kernel.
    MissingKernel = -19,
    /// `nk_misaligned_k`: an operand or stride breaks the alignment contract.
    Misaligned = -20,
    /// `nk_missing_library_k`: a dispatch point called from a build that links no library.
    MissingLibrary = -22,
    /// `nk_unsupported_k`: the build's `NUMKONG_FAMILIES` or `NUMKONG_DTYPES` leave out
    /// this kernel.
    Unsupported = -23,
    /// A code outside this list, which only a library built from another header returns.
    Unrecognized = i32::MIN,
}

impl Status {
    /// Every variant C defines, which a raw code is matched against.
    const LISTED: [Status; 9] = [
        Status::BadAlloc,
        Status::UnexpectedDimensions,
        Status::MissingGPU,
        Status::DeviceCodeMismatch,
        Status::DeviceMemoryMismatch,
        Status::MissingKernel,
        Status::Misaligned,
        Status::MissingLibrary,
        Status::Unsupported,
    ];

    /// The variant holding `code`, or [`Status::Unrecognized`] for a value C does not list.
    fn from_code(code: nk_status_t) -> Self {
        Self::LISTED.into_iter().find(|&status| status as nk_status_t == code).unwrap_or(Status::Unrecognized)
    }
}

impl fmt::Display for Status {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let description = unsafe { CStr::from_ptr(nk_status_name(*self as nk_status_t)) };
        f.pad(description.to_str().map_err(|_| fmt::Error)?)
    }
}

/// Every failure a NumKong call reports, from shape checks in this crate to a kernel's status.
///
/// Messages are static, so nothing allocates on the failure path.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[non_exhaustive]
pub struct Error {
    /// The failure's identity, shared by every binding of the library.
    pub status: Status,
    /// This crate's detail when it refused the call itself, else empty.
    pub message: &'static str,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.message {
            "" => fmt::Display::fmt(&self.status, f),
            message => write!(f, "{}: {message}", self.status),
        }
    }
}

impl core::error::Error for Error {}

/// The result of every fallible call in this crate.
pub type Result<Value> = core::result::Result<Value, Error>;

/// Reports a call this crate refused before it reached the library.
pub(crate) fn fail(status: Status, message: &'static str) -> Error {
    Error { status, message }
}

/// Reads the `nk_status_t` a C call returns, matching it against [`Status`] rather than
/// transmuting, so a code the header does not list never lands in an enum it isn't a variant of.
pub(crate) trait StatusCode {
    /// `Ok(())` on success, so a method returning `Result` returns the status through `?`.
    fn check(self) -> Result<()>;
}

impl StatusCode for nk_status_t {
    fn check(self) -> Result<()> {
        match self {
            0 => Ok(()),
            code => Err(fail(Status::from_code(code), "")),
        }
    }
}

/// A failure the workers of a parallel loop report, checked once the loop joins.
#[cfg(feature = "parallel")]
#[derive(Default)]
pub(crate) struct WorkerStatus(core::sync::atomic::AtomicI32);

#[cfg(feature = "parallel")]
impl WorkerStatus {
    /// Keeps the status of a kernel call that failed.
    pub(crate) fn record(&self, result: Result<()>) {
        if let Err(Error { status, .. }) = result {
            self.0.store(status as nk_status_t, core::sync::atomic::Ordering::Relaxed);
        }
    }

    /// Keeps a dispatch the pool refused, never spawned or running another one, so nothing ran.
    pub(crate) fn record_dispatch(&self, dispatched: forkunion::Result<()>) {
        if dispatched.is_err() {
            self.0.store(Status::BadAlloc as nk_status_t, core::sync::atomic::Ordering::Relaxed);
        }
    }

    /// `Ok(())` unless a worker recorded a failure.
    pub(crate) fn check(&self) -> Result<()> {
        self.0.load(core::sync::atomic::Ordering::Relaxed).check()
    }
}

/// One capability, numbered like the C `nk_cap_<capability>_k` bits: each capability group in a
/// contiguous run, ascending by dispatch preference, with the GPU vendors' groups above bit 47.
#[repr(u64)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Capability {
    /// Serial fallback capability without SIMD. Always available.
    Serial = 1 << 0,
    /// ARM NEON.
    NEON = 1 << 1,
    /// ARM NEON FP16.
    NEONHalf = 1 << 2,
    /// ARM NEON BF16.
    NEONBFDot = 1 << 3,
    /// ARM NEON FP16 FML.
    NEONFHM = 1 << 4,
    /// ARM NEON i8 dot.
    NEONSDot = 1 << 5,
    /// ARM NEON FP8.
    NEONFP8 = 1 << 6,
    /// ARM SVE.
    SVE = 1 << 7,
    /// ARM SVE FP16.
    SVEHalf = 1 << 8,
    /// ARM SVE i8 dot.
    SVESDot = 1 << 9,
    /// ARM SVE BF16.
    SVEBFDot = 1 << 10,
    /// ARM SVE2.
    SVE2 = 1 << 11,
    /// ARM SME.
    SME = 1 << 12,
    /// ARM SME F64.
    SMEF64 = 1 << 13,
    /// ARM SME BI32I32.
    SMEBI32 = 1 << 14,
    /// Intel AVX2.
    Haswell = 1 << 15,
    /// Intel AVX2+VNNI.
    Alder = 1 << 16,
    /// Intel AVXVNNIINT8.
    Sierra = 1 << 17,
    /// Intel AVX-512.
    Skylake = 1 << 18,
    /// Intel AVX-512 VNNI.
    IceLake = 1 << 19,
    /// AMD AVX-512 BF16.
    Genoa = 1 << 20,
    /// AMD Turin AVX-512 CD.
    Turin = 1 << 21,
    /// Intel AVX-512 FP16.
    Sapphire = 1 << 22,
    /// Intel AVX10.2.
    Diamond = 1 << 23,
    /// Intel Sapphire AMX.
    SapphireAMX = 1 << 24,
    /// Intel Granite AMX FP16.
    GraniteAMX = 1 << 25,
    /// Intel Diamond Rapids AMX.
    DiamondAMX = 1 << 26,
    /// RISC-V Vector.
    RVV = 1 << 27,
    /// RISC-V Zvfbfwma.
    RVVBF16 = 1 << 28,
    /// RISC-V Zvfh.
    RVVHalf = 1 << 29,
    /// RISC-V Zvbb.
    RVVBB = 1 << 30,
    /// WASM SIMD128.
    V128 = 1 << 31,
    /// WASM Relaxed SIMD.
    V128Relaxed = 1 << 32,
    /// Power VSX 128-bit SIMD.
    PowerVSX = 1 << 33,
    /// LoongArch LASX 256-bit SIMD.
    LoongsonASX = 1 << 34,
    /// Power VSX plus the ISA 3.1 Matrix-Multiply Assist, as on POWER10.
    PowerMMA = 1 << 35,
    /// NVIDIA baseline, running on every CUDA device.
    CUDA = 1 << 48,
    /// NVIDIA SM 8.0.
    Ampere = 1 << 49,
    /// NVIDIA SM 8.9.
    Ada = 1 << 50,
    /// NVIDIA SM 9.x.
    Hopper = 1 << 51,
    /// NVIDIA SM 10.x.
    Blackwell = 1 << 52,
    /// NVIDIA SM 12.x.
    BlackwellRTX = 1 << 53,
    /// NVIDIA SM 10.3.
    BlackwellUltra = 1 << 54,
    /// AMD baseline, running on every ROCm device.
    ROCm = 1 << 56,
    /// AMD gfx942.
    CDNA3 = 1 << 57,
    /// AMD gfx950.
    CDNA4 = 1 << 58,
    /// AMD gfx1250.
    CDNA5 = 1 << 59,
    /// Apple baseline, running on every Metal device.
    Metal = 1 << 60,
    /// Apple GPU family 9.
    Apple9 = 1 << 61,
    /// Apple GPU family 10.
    Apple10 = 1 << 62,
}

/// Every [`Capability`], in bit order.
const CAPABILITIES: [Capability; 50] = [
    Capability::Serial,
    Capability::NEON,
    Capability::NEONHalf,
    Capability::NEONBFDot,
    Capability::NEONFHM,
    Capability::NEONSDot,
    Capability::NEONFP8,
    Capability::SVE,
    Capability::SVEHalf,
    Capability::SVESDot,
    Capability::SVEBFDot,
    Capability::SVE2,
    Capability::SME,
    Capability::SMEF64,
    Capability::SMEBI32,
    Capability::Haswell,
    Capability::Alder,
    Capability::Sierra,
    Capability::Skylake,
    Capability::IceLake,
    Capability::Genoa,
    Capability::Turin,
    Capability::Sapphire,
    Capability::Diamond,
    Capability::SapphireAMX,
    Capability::GraniteAMX,
    Capability::DiamondAMX,
    Capability::RVV,
    Capability::RVVBF16,
    Capability::RVVHalf,
    Capability::RVVBB,
    Capability::V128,
    Capability::V128Relaxed,
    Capability::PowerVSX,
    Capability::LoongsonASX,
    Capability::PowerMMA,
    Capability::CUDA,
    Capability::Ampere,
    Capability::Ada,
    Capability::Hopper,
    Capability::Blackwell,
    Capability::BlackwellRTX,
    Capability::BlackwellUltra,
    Capability::ROCm,
    Capability::CDNA3,
    Capability::CDNA4,
    Capability::CDNA5,
    Capability::Metal,
    Capability::Apple9,
    Capability::Apple10,
];

/// A set of capabilities, printed as comma-separated names like `serial,haswell`.
///
/// # Example
/// ```
/// use numkong::{Capabilities, Capability};
///
/// let enabled = Capabilities::enabled_cpu();
/// enabled.configure_thread_cpu()?;
/// println!("dispatching to {enabled}");
/// if enabled.contains(Capability::SapphireAMX) {
///     println!("AMX is enabled");
/// }
/// for ordinal in 0..Capabilities::count_devices_cuda()? {
///     println!("CUDA device {ordinal} runs {}", Capabilities::enabled_cuda(ordinal)?);
/// }
/// # Ok::<(), numkong::Error>(())
/// ```
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Capabilities(nk_capability_t);

impl Capabilities {
    /// Every capability, C's `nk_cap_any_k`.
    pub const ANY: Self = Capabilities(nk_capability_t::MAX);

    /// Every CPU capability, the bits below the first GPU vendor's, C's `nk_cap_cpus_k`. Calls
    /// without a mask of their own pass it, as dispatch clamps it to what this CPU runs.
    pub const CPUS: Self = Capabilities(Capability::CUDA as nk_capability_t - 1);

    /// Every GPU capability, which the CPU never detects or enables, C's `nk_cap_gpus_k`.
    pub const GPUS: Self = Capabilities(
        Capability::CUDA as nk_capability_t
            | Capability::Ampere as nk_capability_t
            | Capability::Ada as nk_capability_t
            | Capability::Hopper as nk_capability_t
            | Capability::Blackwell as nk_capability_t
            | Capability::BlackwellRTX as nk_capability_t
            | Capability::BlackwellUltra as nk_capability_t
            | Capability::ROCm as nk_capability_t
            | Capability::CDNA3 as nk_capability_t
            | Capability::CDNA4 as nk_capability_t
            | Capability::CDNA5 as nk_capability_t
            | Capability::Metal as nk_capability_t
            | Capability::Apple9 as nk_capability_t
            | Capability::Apple10 as nk_capability_t,
    );

    /// The raw `nk_capability_t` mask.
    pub const fn bits(self) -> u64 {
        self.0
    }

    /// Whether `capability` is in this set.
    pub const fn contains(self, capability: Capability) -> bool {
        self.0 & capability as nk_capability_t != 0
    }

    /// This set less `capability`, like `enabled.without(Capability::Skylake)`.
    pub const fn without(self, capability: Capability) -> Self {
        Capabilities(self.0 & !(capability as nk_capability_t))
    }

    /// The capabilities in this set, in bit order.
    pub fn iter(self) -> impl Iterator<Item = Capability> {
        CAPABILITIES.into_iter().filter(move |&capability| self.contains(capability))
    }

    /// Capabilities this CPU supports, whether or not their kernels were compiled in.
    pub fn detected_cpu() -> Self {
        let mut capabilities: nk_capability_t = 0;
        // The CPU producers only read CPUID, HWCAP or the build's probes, and always succeed.
        let _ = unsafe { nk_capabilities_detected_cpu(&mut capabilities) };
        Capabilities(capabilities)
    }

    /// CPU capabilities whose kernels were compiled in, whether or not this CPU supports them.
    pub fn compiled_cpu() -> Self {
        let mut capabilities: nk_capability_t = 0;
        let _ = unsafe { nk_capabilities_compiled_cpu(&mut capabilities) };
        Capabilities(capabilities)
    }

    /// The CPU capabilities every kernel call runs within: [`Capabilities::detected_cpu`] &
    /// [`Capabilities::compiled_cpu`], always with [`Capability::Serial`].
    pub fn enabled_cpu() -> Self {
        let mut capabilities: nk_capability_t = 0;
        let _ = unsafe { nk_capabilities_enabled_cpu(&mut capabilities) };
        Capabilities(capabilities)
    }

    /// Sets up the calling thread for the CPU kernels in this set, usually
    /// [`Capabilities::enabled_cpu`]: AMX tile permission on x86 Linux, fused BF16 dots on Arm.
    /// Call it once per thread before using those kernels; it is idempotent.
    pub fn configure_thread_cpu(self) -> Result<()> {
        unsafe { nk_configure_thread_cpu(self.0) }.check()
    }

    /// How many CUDA devices this process sees, zero without the runtime or without its kernels.
    pub fn count_devices_cuda() -> Result<usize> {
        let mut count: nk_size_t = 0;
        // C reports an empty runtime as `nk_missing_gpu_k`, which for a count means zero.
        match unsafe { nk_count_devices_cuda(&mut count) }.check() {
            Err(Error { status: Status::MissingGPU, .. }) => Ok(0),
            result => result.map(|()| count),
        }
    }

    /// Capabilities CUDA device `ordinal` supports, by the runtime's own numbering, whether or not
    /// their kernels were compiled in.
    pub fn detected_cuda(ordinal: usize) -> Result<Self> {
        let mut capabilities: nk_capability_t = 0;
        unsafe { nk_capabilities_detected_cuda(ordinal, &mut capabilities) }.check()?;
        Ok(Capabilities(capabilities))
    }

    /// CUDA capabilities this binary holds code for that CUDA device `ordinal` runs.
    pub fn compiled_cuda(ordinal: usize) -> Result<Self> {
        let mut capabilities: nk_capability_t = 0;
        unsafe { nk_capabilities_compiled_cuda(ordinal, &mut capabilities) }.check()?;
        Ok(Capabilities(capabilities))
    }

    /// The mask CUDA device `ordinal` dispatches with: [`Capabilities::detected_cuda`] &
    /// [`Capabilities::compiled_cuda`].
    pub fn enabled_cuda(ordinal: usize) -> Result<Self> {
        let mut capabilities: nk_capability_t = 0;
        unsafe { nk_capabilities_enabled_cuda(ordinal, &mut capabilities) }.check()?;
        Ok(Capabilities(capabilities))
    }

    /// [`Capabilities::count_devices_cuda`], for ROCm.
    pub fn count_devices_rocm() -> Result<usize> {
        let mut count: nk_size_t = 0;
        match unsafe { nk_count_devices_rocm(&mut count) }.check() {
            Err(Error { status: Status::MissingGPU, .. }) => Ok(0),
            result => result.map(|()| count),
        }
    }

    /// [`Capabilities::detected_cuda`], for ROCm.
    pub fn detected_rocm(ordinal: usize) -> Result<Self> {
        let mut capabilities: nk_capability_t = 0;
        unsafe { nk_capabilities_detected_rocm(ordinal, &mut capabilities) }.check()?;
        Ok(Capabilities(capabilities))
    }

    /// [`Capabilities::compiled_cuda`], for ROCm.
    pub fn compiled_rocm(ordinal: usize) -> Result<Self> {
        let mut capabilities: nk_capability_t = 0;
        unsafe { nk_capabilities_compiled_rocm(ordinal, &mut capabilities) }.check()?;
        Ok(Capabilities(capabilities))
    }

    /// [`Capabilities::enabled_cuda`], for ROCm.
    pub fn enabled_rocm(ordinal: usize) -> Result<Self> {
        let mut capabilities: nk_capability_t = 0;
        unsafe { nk_capabilities_enabled_rocm(ordinal, &mut capabilities) }.check()?;
        Ok(Capabilities(capabilities))
    }

    /// [`Capabilities::count_devices_cuda`], for Metal, whose devices count in system order.
    pub fn count_devices_metal() -> Result<usize> {
        let mut count: nk_size_t = 0;
        match unsafe { nk_count_devices_metal(&mut count) }.check() {
            Err(Error { status: Status::MissingGPU, .. }) => Ok(0),
            result => result.map(|()| count),
        }
    }

    /// [`Capabilities::detected_cuda`], for Metal.
    pub fn detected_metal(ordinal: usize) -> Result<Self> {
        let mut capabilities: nk_capability_t = 0;
        unsafe { nk_capabilities_detected_metal(ordinal, &mut capabilities) }.check()?;
        Ok(Capabilities(capabilities))
    }

    /// [`Capabilities::compiled_cuda`], for Metal.
    pub fn compiled_metal(ordinal: usize) -> Result<Self> {
        let mut capabilities: nk_capability_t = 0;
        unsafe { nk_capabilities_compiled_metal(ordinal, &mut capabilities) }.check()?;
        Ok(Capabilities(capabilities))
    }

    /// [`Capabilities::enabled_cuda`], for Metal.
    pub fn enabled_metal(ordinal: usize) -> Result<Self> {
        let mut capabilities: nk_capability_t = 0;
        unsafe { nk_capabilities_enabled_metal(ordinal, &mut capabilities) }.check()?;
        Ok(Capabilities(capabilities))
    }
}

/// Sets up the calling thread for the enabled CPU capabilities, as every parallel worker must.
#[cfg(any(test, feature = "parallel"))]
pub(crate) fn configure_cpu_thread() -> Result<()> {
    Capabilities::enabled_cpu().configure_thread_cpu()
}

/// The sizes one block of scratch or pack accepts: `smallest_bytes`, any size from `fastest_bytes`
/// up, and, when `bytes_per_slot` is not 0, every size between them. Allocating `fastest_bytes`
/// runs at full speed.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WorkspaceShape {
    /// The default to allocate; 0 when the call never takes this block.
    pub fastest_bytes: usize,
    /// The least accepted; 0 when a slower path runs without it.
    pub smallest_bytes: usize,
    /// Bytes per additional unit of concurrent work, or 0 for fixed sizes.
    pub bytes_per_slot: usize,
}

/// The scratch or pack a verb sizes, one shape per side of its stream.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Workspace {
    /// Pages the calling thread reads and writes without waiting for the stream.
    pub host: WorkspaceShape,
    /// Memory where the stream computes: host pages on the CPU, device memory on a GPU.
    pub device: WorkspaceShape,
}

mod sealed {
    use super::{Capabilities, Result, c_void, nk_size_t, nk_status_t};

    pub trait Vendor {}

    /// What makes a stream on a vendor's device and reports the mask it dispatches with.
    pub trait Device {
        const ENABLED: fn(usize) -> Result<Capabilities>;
        const INIT: unsafe extern "C" fn(nk_size_t, *mut *mut c_void) -> nk_status_t;
        const FREE: unsafe extern "C" fn(*mut c_void);
    }
}

/// Whose device a [`Stream`] queues on: [`CPU`], or one of the [`GPU`] vendors.
pub trait Vendor: Copy + sealed::Vendor {
    /// The baseline every stream of the vendor carries.
    const CAPABILITY: Capability;
}

/// A [`Vendor`] whose devices have streams and memory of their own.
pub trait GPU: Vendor + sealed::Device {}

/// The host's [`Vendor`], which runs every verb at once.
#[derive(Clone, Copy, Debug)]
pub struct CPU;

impl Vendor for CPU {
    const CAPABILITY: Capability = Capability::Serial;
}

impl sealed::Vendor for CPU {}

#[cfg(any(test, feature = "std"))]
#[cfg_attr(docsrs, doc(cfg(feature = "std")))]
pub use vendors::*;

/// The GPU vendors, whose runtimes need `std`.
#[cfg(any(test, feature = "std"))]
mod vendors {
    use super::*;

    unsafe extern "C" {
        fn nk_stream_init_cuda(ordinal: nk_size_t, stream: *mut *mut c_void) -> nk_status_t;
        fn nk_stream_free_cuda(stream: *mut c_void);
        fn nk_stream_init_rocm(ordinal: nk_size_t, stream: *mut *mut c_void) -> nk_status_t;
        fn nk_stream_free_rocm(stream: *mut c_void);
        fn nk_stream_init_metal(ordinal: nk_size_t, stream: *mut *mut c_void) -> nk_status_t;
        fn nk_stream_free_metal(stream: *mut c_void);
    }

    /// NVIDIA's [`Vendor`].
    #[derive(Clone, Copy, Debug)]
    pub struct CUDA;
    /// AMD's [`Vendor`].
    #[derive(Clone, Copy, Debug)]
    pub struct HIP;
    /// Apple's [`Vendor`].
    #[derive(Clone, Copy, Debug)]
    pub struct Metal;

    /// [`Stream`] on CUDA.
    ///
    /// # Example
    /// ```
    /// use numkong::{Capabilities, CUDAStream};
    ///
    /// // A vendor with no devices fails with `Status::MissingGPU`.
    /// for ordinal in 0..Capabilities::count_devices_cuda()? {
    ///     let stream = CUDAStream::new(ordinal)?;
    ///     stream.synchronize()?;
    /// }
    /// # Ok::<(), numkong::Error>(())
    /// ```
    pub type CUDAStream = Stream<CUDA>;
    /// [`Stream`] on ROCm.
    pub type HIPStream = Stream<HIP>;
    /// [`Stream`] on Metal.
    pub type MetalStream = Stream<Metal>;

    /// [`DeviceAllocator`] on CUDA.
    pub type CUDADeviceAllocator<'stream> = DeviceAllocator<'stream, CUDA>;
    /// [`PinnedAllocator`] on CUDA.
    pub type CUDAPinnedAllocator<'stream> = PinnedAllocator<'stream, CUDA>;
    /// [`UnifiedAllocator`] on CUDA.
    ///
    /// # Example
    /// ```
    /// use numkong::{CUDAStream, CUDAUnifiedAllocator, Tensor};
    ///
    /// let Ok(stream) = CUDAStream::new(0) else { return Ok(()) };
    /// let ones = Tensor::<f32, _>::ones_in(&[4, 4], CUDAUnifiedAllocator::new(&stream)?)?;
    /// assert_eq!(*ones.flat(15_usize)?, 1.0);
    /// # Ok::<(), numkong::Error>(())
    /// ```
    pub type CUDAUnifiedAllocator<'stream> = UnifiedAllocator<'stream, CUDA>;
    /// [`DeviceAllocator`] on ROCm.
    pub type HIPDeviceAllocator<'stream> = DeviceAllocator<'stream, HIP>;
    /// [`PinnedAllocator`] on ROCm.
    pub type HIPPinnedAllocator<'stream> = PinnedAllocator<'stream, HIP>;
    /// [`UnifiedAllocator`] on ROCm.
    pub type HIPUnifiedAllocator<'stream> = UnifiedAllocator<'stream, HIP>;
    /// [`DeviceAllocator`] on Metal.
    pub type MetalDeviceAllocator<'stream> = DeviceAllocator<'stream, Metal>;
    /// [`PinnedAllocator`] on Metal.
    pub type MetalPinnedAllocator<'stream> = PinnedAllocator<'stream, Metal>;
    /// [`UnifiedAllocator`] on Metal.
    pub type MetalUnifiedAllocator<'stream> = UnifiedAllocator<'stream, Metal>;

    impl Vendor for CUDA {
        const CAPABILITY: Capability = Capability::CUDA;
    }

    impl Vendor for HIP {
        const CAPABILITY: Capability = Capability::ROCm;
    }

    impl Vendor for Metal {
        const CAPABILITY: Capability = Capability::Metal;
    }

    impl GPU for CUDA {}
    impl GPU for HIP {}
    impl GPU for Metal {}

    impl sealed::Vendor for CUDA {}
    impl sealed::Vendor for HIP {}
    impl sealed::Vendor for Metal {}

    impl sealed::Device for CUDA {
        const ENABLED: fn(usize) -> Result<Capabilities> = Capabilities::enabled_cuda;
        const INIT: unsafe extern "C" fn(nk_size_t, *mut *mut c_void) -> nk_status_t = nk_stream_init_cuda;
        const FREE: unsafe extern "C" fn(*mut c_void) = nk_stream_free_cuda;
    }

    impl sealed::Device for HIP {
        const ENABLED: fn(usize) -> Result<Capabilities> = Capabilities::enabled_rocm;
        const INIT: unsafe extern "C" fn(nk_size_t, *mut *mut c_void) -> nk_status_t = nk_stream_init_rocm;
        const FREE: unsafe extern "C" fn(*mut c_void) = nk_stream_free_rocm;
    }

    impl sealed::Device for Metal {
        const ENABLED: fn(usize) -> Result<Capabilities> = Capabilities::enabled_metal;
        const INIT: unsafe extern "C" fn(nk_size_t, *mut *mut c_void) -> nk_status_t = nk_stream_init_metal;
        const FREE: unsafe extern "C" fn(*mut c_void) = nk_stream_free_metal;
    }
}

/// A stream of one vendor's device, where verbs and allocators queue work: a `cudaStream_t`, a
/// `hipStream_t` or an `id<MTLCommandQueue>`, and always null on the CPU.
///
/// # Example
/// ```
/// use numkong::CPUStream;
///
/// let cpu = CPUStream::default();
/// assert!(cpu.as_raw().is_null());
/// cpu.synchronize()?;
/// # Ok::<(), numkong::Error>(())
/// ```
#[derive(Debug)]
pub struct Stream<V: Vendor = CPU> {
    capabilities: Capabilities,
    handle: *mut c_void,
    /// Empty when the caller owns the handle.
    free: Option<unsafe extern "C" fn(*mut c_void)>,
    vendor: PhantomData<V>,
}

/// [`Stream`] on the CPU.
pub type CPUStream = Stream<CPU>;
// C calls enter the device the handle names, or the caller's for null (`nk_device_enter_cuda_`).
unsafe impl<V: Vendor> Send for Stream<V> {}
// The CPU's handle is always null, so threads share nothing through it.
unsafe impl Sync for Stream<CPU> {}

impl Default for Stream<CPU> {
    /// The CPU's stream, dispatching with whatever [`Capabilities::enabled_cpu`] holds.
    fn default() -> Self {
        Stream { capabilities: Capabilities::CPUS, handle: core::ptr::null_mut(), free: None, vendor: PhantomData }
    }
}

impl<V: GPU> Stream<V> {
    /// A new stream on device `ordinal` of the vendor, dispatching with the mask enabled there, and
    /// freed on drop.
    ///
    /// Fails with [`Status::MissingGPU`] past the last device or where this build lacks the vendor.
    pub fn new(ordinal: usize) -> Result<Self> {
        let capabilities = V::ENABLED(ordinal)?;
        let mut handle = core::ptr::null_mut();
        unsafe { V::INIT(ordinal, &mut handle) }.check()?;
        Ok(Stream { capabilities, handle, free: Some(V::FREE), vendor: PhantomData })
    }

    /// Borrows `vendor_stream`, a `cudaStream_t`, a `hipStream_t` or an `id<MTLCommandQueue>` the
    /// caller made on device `ordinal` and keeps owning, dispatching with the mask enabled there.
    ///
    /// Fails like [`Stream::new`]. A null `vendor_stream` is the default queue of the thread's
    /// current device, so device `ordinal` must be current wherever the stream is used.
    ///
    /// # Safety
    /// `vendor_stream` must be null or a live stream of the vendor on device `ordinal`, and outlive
    /// the result.
    pub unsafe fn adopt(ordinal: usize, vendor_stream: *mut c_void) -> Result<Self> {
        Ok(Stream { capabilities: V::ENABLED(ordinal)?, handle: vendor_stream, free: None, vendor: PhantomData })
    }
}

impl<V: Vendor> Stream<V> {
    /// Borrows a stream the caller made and keeps owning, wrapped so that dropping it never frees
    /// the handle. A null one is the vendor's default, which on CUDA and ROCm is that of the device
    /// current on the thread that queues on it.
    ///
    /// # Safety
    /// `capabilities` must be of the vendor, `handle` must be null or a live stream of its device,
    /// a `cudaStream_t`, a `hipStream_t` or an `id<MTLCommandQueue>`, null on the CPU, and outlive
    /// the result.
    pub unsafe fn from_raw(capabilities: Capabilities, handle: *mut c_void) -> ManuallyDrop<Self> {
        ManuallyDrop::new(Stream { capabilities, handle, free: None, vendor: PhantomData })
    }

    /// The capabilities every consumer of this stream dispatches with.
    pub fn capabilities(&self) -> Capabilities {
        self.capabilities
    }

    /// The vendor's handle, null for a default stream.
    pub fn as_raw(&self) -> *mut c_void {
        self.handle
    }

    /// Waits for everything queued on this stream, after which whatever its verbs wrote is readable
    /// from the host. The CPU has nothing to wait for.
    pub fn synchronize(&self) -> Result<()> {
        unsafe { nk_stream_synchronize_best(self.capabilities.0, self.handle) }.check()
    }

    /// Runs `body`, whose verbs queue on this stream, then joins the stream, even when `body` fails
    /// or unwinds, and reports the body's failure.
    ///
    /// A verb borrows what it reads and writes for the whole scope, so none of it can be touched
    /// before the join.
    /// A join that fails aborts the process, as the device may still write what the scope borrowed.
    ///
    /// # Example
    /// ```
    /// use numkong::{CPUStream, ShapesPackedMatrix};
    ///
    /// let triangle = [[1.0_f32, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    /// let packs = ShapesPackedMatrix::new(&triangle, &[0, 3])?;
    /// let mut distances = [1.0_f64; 1];
    /// CPUStream::default().scope(|scope| packs.rmsds_packed_into_on(&packs, &mut distances, scope))?;
    /// assert!(distances[0] < 1e-6);
    /// # Ok::<(), numkong::Error>(())
    /// ```
    pub fn scope<'env, Output>(
        &'env self,
        body: impl for<'scope> FnOnce(&'scope Scope<'scope, 'env, V>) -> Result<Output>,
    ) -> Result<Output> {
        let join = JoinOnDrop(self);
        let output = body(&Scope { stream: self, scope: PhantomData });
        drop(join);
        output
    }
}

impl<V: Vendor> Drop for Stream<V> {
    fn drop(&mut self) {
        if let Some(free) = self.free {
            unsafe { free(self.handle) };
        }
    }
}

/// Joins a stream when dropped, at the end of a [`Stream::scope`] or while its body unwinds.
struct JoinOnDrop<'stream, V: Vendor>(&'stream Stream<V>);

impl<V: Vendor> Drop for JoinOnDrop<'_, V> {
    fn drop(&mut self) {
        if self.0.synchronize().is_err() {
            abort_unjoined()
        }
    }
}

/// Aborts even without `std`, as no panic unwinds out of an `extern "C"` function.
extern "C" fn abort_unjoined() -> ! {
    panic!("the device may still write what the scope borrowed")
}

/// The span of a [`Stream::scope`] body, which every `_on` verb takes to queue on that stream.
///
/// A verb borrows what it reads and writes for `'scope`, which ends only once the stream is joined.
pub struct Scope<'scope, 'env: 'scope, V: Vendor = CPU> {
    stream: &'env Stream<V>,
    scope: PhantomData<&'scope mut &'scope ()>,
}

impl<V: Vendor> Scope<'_, '_, V> {
    /// The stream every verb of this scope queues on, whose capabilities it dispatches with.
    pub fn stream(&self) -> &Stream<V> {
        self.stream
    }

    /// Queues a copy of `bytes` from `source` to `target` behind the stream's work, while the CPU
    /// copies at once. Fails with [`Status::DeviceMemoryMismatch`] for a range the device refuses.
    ///
    /// # Safety
    /// Both ranges must be valid for `bytes` and disjoint. Keep both alive and the source
    /// unchanged, and leave the target alone on the host, until the stream is joined.
    pub unsafe fn memory_copy(&self, target: *mut u8, source: *const u8, bytes: usize) -> Result<()> {
        let (capabilities, stream) = (self.stream.capabilities.0, self.stream.handle);
        unsafe { nk_memory_copy_best(target.cast(), source.cast(), bytes, capabilities, stream) }.check()
    }
}

/// One kind of memory of the device of a stream: what the allocators below hand out.
#[derive(Clone, Copy, Debug)]
struct StreamMemory<'stream, V: GPU> {
    stream: &'stream Stream<V>,
    policy: nk_allocator_t,
}

impl<'stream, V: GPU> StreamMemory<'stream, V> {
    fn new(init: AllocatorInit, stream: &'stream Stream<V>) -> Result<Self> {
        let mut policy = nk_allocator_t { allocate: None, free: None, handle: core::ptr::null_mut() };
        unsafe { init(&mut policy, stream.capabilities.0) }.check()?;
        Ok(StreamMemory { stream, policy })
    }

    fn allocate(&self, layout: Layout) -> core::result::Result<NonNull<[u8]>, AllocError> {
        if layout.size() == 0 {
            let dangling = NonNull::new(core::ptr::without_provenance_mut(layout.align())).ok_or(AllocError)?;
            return Ok(NonNull::slice_from_raw_parts(dangling, 0));
        }
        let (allocate, free) = self.policy.allocate.zip(self.policy.free).ok_or(AllocError)?;
        let block = unsafe { allocate(layout.size(), self.policy.handle, self.stream.handle) }.cast::<u8>();
        let block = NonNull::new(block).ok_or(AllocError)?;
        if block.as_ptr().addr() % layout.align() != 0 {
            unsafe { free(block.as_ptr().cast(), layout.size(), self.policy.handle, self.stream.handle) };
            return Err(AllocError);
        }
        Ok(NonNull::slice_from_raw_parts(block, layout.size()))
    }

    /// # Safety
    /// `block` must come from [`StreamMemory::allocate`] with the same `layout`.
    unsafe fn deallocate(&self, block: NonNull<u8>, layout: Layout) {
        if let Some(free) = self.policy.free.filter(|_| layout.size() > 0) {
            unsafe { free(block.as_ptr().cast(), layout.size(), self.policy.handle, self.stream.handle) };
        }
    }
}

/// Memory the host and the device of one stream both address, for the operands and outputs of its
/// verbs: managed memory on CUDA and ROCm, and a shared buffer on Metal.
///
/// Like the other two kinds, it never takes the stream of another vendor:
/// ```compile_fail,E0308
/// use numkong::{GPU, Stream, capabilities::UnifiedAllocator};
///
/// fn mix<V: GPU, Other: GPU>(stream: &Stream<V>) {
///     UnifiedAllocator::<Other>::new(stream).unwrap();
/// }
/// ```
#[derive(Clone, Copy, Debug)]
pub struct UnifiedAllocator<'stream, V: GPU> {
    memory: StreamMemory<'stream, V>,
}

impl<'stream, V: GPU> UnifiedAllocator<'stream, V> {
    /// Allocates on `stream`, or fails with [`Status::MissingGPU`] where this build lacks the
    /// vendor.
    pub fn new(stream: &'stream Stream<V>) -> Result<Self> {
        Ok(Self { memory: StreamMemory::new(nk_allocator_init_unified_best, stream)? })
    }
}

unsafe impl<V: GPU> Allocator for UnifiedAllocator<'_, V> {
    fn allocate(&self, layout: Layout) -> core::result::Result<NonNull<[u8]>, AllocError> {
        self.memory.allocate(layout)
    }

    unsafe fn deallocate(&self, block: NonNull<u8>, layout: Layout) {
        unsafe { self.memory.deallocate(block, layout) }
    }
}

unsafe impl<V: GPU> StreamAllocator for UnifiedAllocator<'_, V> {
    type Vendor = V;

    fn stream(&self) -> &Stream<V> {
        self.memory.stream
    }
}

/// Host memory the device of one stream copies from and to without staging, for the host side of
/// [`Scope::memory_copy`]: page-locked blocks on CUDA and ROCm, and a shared buffer on Metal.
#[derive(Clone, Copy, Debug)]
pub struct PinnedAllocator<'stream, V: GPU> {
    memory: StreamMemory<'stream, V>,
}

impl<'stream, V: GPU> PinnedAllocator<'stream, V> {
    /// Allocates on `stream`, or fails with [`Status::MissingGPU`] where this build lacks the
    /// vendor.
    pub fn new(stream: &'stream Stream<V>) -> Result<Self> {
        Ok(Self { memory: StreamMemory::new(nk_allocator_init_pinned_best, stream)? })
    }
}

unsafe impl<V: GPU> Allocator for PinnedAllocator<'_, V> {
    fn allocate(&self, layout: Layout) -> core::result::Result<NonNull<[u8]>, AllocError> {
        self.memory.allocate(layout)
    }

    unsafe fn deallocate(&self, block: NonNull<u8>, layout: Layout) {
        unsafe { self.memory.deallocate(block, layout) }
    }
}

unsafe impl<V: GPU> StreamAllocator for PinnedAllocator<'_, V> {
    type Vendor = V;

    fn stream(&self) -> &Stream<V> {
        self.memory.stream
    }
}

/// Memory only the device of one stream addresses, for operands its verbs read and write and
/// [`Scope::memory_copy`] fills: device-local blocks on CUDA and ROCm, and a shared buffer on
/// Metal. The host never reads or writes it, so it backs packs as a [`StreamAllocator`], but no
/// host container, as it isn't an [`Allocator`]:
/// ```compile_fail,E0277
/// use numkong::{GPU, Tensor, capabilities::DeviceAllocator};
///
/// fn fill<V: GPU>(memory: DeviceAllocator<'_, V>) {
///     Tensor::<f32, _>::zeros_in(&[4, 4], memory).unwrap();
/// }
/// ```
#[derive(Clone, Copy, Debug)]
pub struct DeviceAllocator<'stream, V: GPU> {
    memory: StreamMemory<'stream, V>,
}

impl<'stream, V: GPU> DeviceAllocator<'stream, V> {
    /// Allocates on `stream`, or fails with [`Status::MissingGPU`] where this build lacks the
    /// vendor, or for a null stream, which every free would make wait for the whole device.
    pub fn new(stream: &'stream Stream<V>) -> Result<Self> {
        if stream.handle.is_null() {
            return Err(fail(Status::MissingGPU, "a null stream names no device"));
        }
        Ok(Self { memory: StreamMemory::new(nk_allocator_init_device_best, stream)? })
    }

    /// A block of `layout` on the device of the stream, refused when it is aligned less strictly
    /// than `layout` asks.
    pub fn allocate(&self, layout: Layout) -> core::result::Result<NonNull<u8>, AllocError> {
        self.memory.allocate(layout).map(NonNull::cast)
    }

    /// Returns a block of [`DeviceAllocator::allocate`].
    ///
    /// # Safety
    /// `block` must come from this allocator with the same `layout`, and the work queued on it must
    /// have ended.
    pub unsafe fn deallocate(&self, block: NonNull<u8>, layout: Layout) {
        unsafe { self.memory.deallocate(block, layout) }
    }
}

unsafe impl<V: GPU> BlockAllocator for DeviceAllocator<'_, V> {
    fn allocate_block(&self, layout: Layout) -> core::result::Result<NonNull<[u8]>, AllocError> {
        self.memory.allocate(layout)
    }

    unsafe fn deallocate_block(&self, block: NonNull<u8>, layout: Layout) {
        unsafe { self.deallocate(block, layout) }
    }

    unsafe fn copy_block(&self, target: NonNull<u8>, source: *const u8, bytes: usize) -> Result<()> {
        self.memory.stream.scope(|scope| unsafe { scope.memory_copy(target.as_ptr(), source, bytes) })
    }
}

unsafe impl<V: GPU> StreamAllocator for DeviceAllocator<'_, V> {
    type Vendor = V;

    fn stream(&self) -> &Stream<V> {
        self.memory.stream
    }
}

/// Blocks a pack can fill: those of any [`Allocator`], or memory only a device addresses, like that
/// of a [`CUDADeviceAllocator`].
///
/// # Safety
/// Blocks must keep the contract of [`Allocator`], but the host may only touch them through
/// [`copy_block`](Self::copy_block).
pub unsafe trait BlockAllocator {
    /// A block of at least `layout`, as [`Allocator::allocate`] hands out.
    fn allocate_block(&self, layout: Layout) -> core::result::Result<NonNull<[u8]>, AllocError>;

    /// Returns a block.
    ///
    /// # Safety
    /// As [`Allocator::deallocate`], once the work queued on `block` has ended.
    unsafe fn deallocate_block(&self, block: NonNull<u8>, layout: Layout);

    /// Copies `bytes` from `source` into a block, and waits for them.
    ///
    /// # Safety
    /// Both ranges must be valid for `bytes` and disjoint.
    unsafe fn copy_block(&self, target: NonNull<u8>, source: *const u8, bytes: usize) -> Result<()>;

    /// Moves a block into a larger one, keeping its bytes.
    ///
    /// # Safety
    /// As [`Allocator::grow`], once the work queued on `block` has ended.
    unsafe fn grow_block(&self, block: NonNull<u8>, old: Layout, new: Layout) -> Result<NonNull<[u8]>> {
        let grown = self.allocate_block(new).map_err(|_| fail(Status::BadAlloc, "no memory for the block"))?;
        if let Err(error) = unsafe { self.copy_block(grown.cast(), block.as_ptr(), old.size()) } {
            unsafe { self.deallocate_block(grown.cast(), new) };
            return Err(error);
        }
        unsafe { self.deallocate_block(block, old) };
        Ok(grown)
    }
}

unsafe impl<Host: Allocator> BlockAllocator for Host {
    fn allocate_block(&self, layout: Layout) -> core::result::Result<NonNull<[u8]>, AllocError> {
        self.allocate(layout)
    }

    unsafe fn deallocate_block(&self, block: NonNull<u8>, layout: Layout) {
        unsafe { self.deallocate(block, layout) }
    }

    unsafe fn copy_block(&self, target: NonNull<u8>, source: *const u8, bytes: usize) -> Result<()> {
        unsafe { target.as_ptr().copy_from_nonoverlapping(source, bytes) };
        Ok(())
    }

    // An arena extends its latest block in place, where a copy into another never could
    unsafe fn grow_block(&self, block: NonNull<u8>, old: Layout, new: Layout) -> Result<NonNull<[u8]>> {
        unsafe { self.grow(block, old, new) }.map_err(|_| fail(Status::BadAlloc, "no memory for the block"))
    }
}

/// Memory of one stream, whose capabilities decide the layout of the packs in it. A verb takes only
/// the packs of its own vendor, those of [`Global`] on the CPU.
///
/// An arena on the heap holds packs once it implements this with [`CPU`] and the stream of
/// [`Global`].
///
/// # Safety
/// The device of [`stream`](Self::stream) must reach every block, and the stream's capabilities
/// must never change.
pub unsafe trait StreamAllocator: BlockAllocator {
    /// Whose kernels read the packs.
    type Vendor: Vendor;

    /// The stream it allocates on.
    fn stream(&self) -> &Stream<Self::Vendor>;
}

unsafe impl StreamAllocator for Global {
    type Vendor = CPU;

    fn stream(&self) -> &Stream<CPU> {
        static CPU: CPUStream =
            Stream { capabilities: Capabilities::CPUS, handle: core::ptr::null_mut(), free: None, vendor: PhantomData };
        &CPU
    }
}

impl From<Capability> for Capabilities {
    fn from(capability: Capability) -> Self {
        Capabilities(capability as nk_capability_t)
    }
}

impl BitOr for Capability {
    type Output = Capabilities;
    fn bitor(self, other: Self) -> Capabilities {
        Capabilities(self as nk_capability_t | other as nk_capability_t)
    }
}

impl BitOr<Capability> for Capabilities {
    type Output = Self;
    fn bitor(self, capability: Capability) -> Self {
        Capabilities(self.0 | capability as nk_capability_t)
    }
}

impl BitOr for Capabilities {
    type Output = Self;
    fn bitor(self, other: Self) -> Self {
        Capabilities(self.0 | other.0)
    }
}

impl fmt::Display for Capabilities {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut buffer = [0u8; 1024]; // NUMKONG_CAPABILITIES_NAME_CAPACITY
        let length = unsafe { nk_capabilities_name(self.0, buffer.as_mut_ptr().cast(), buffer.len()) };
        f.pad(core::str::from_utf8(&buffer[..length]).map_err(|_| fmt::Error)?)
    }
}

impl fmt::Display for Capability {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&Capabilities::from(*self), f)
    }
}

/// Runs a test on unified memory of the first GPU, as its vendor's instance, or skips it.
#[cfg(test)]
pub(crate) fn on_first_gpu(
    cuda: impl FnOnce(CUDAUnifiedAllocator<'_>),
    hip: impl FnOnce(HIPUnifiedAllocator<'_>),
    metal: impl FnOnce(MetalUnifiedAllocator<'_>),
) {
    if let Ok(stream) = CUDAStream::new(0) {
        cuda(UnifiedAllocator::new(&stream).unwrap());
    } else if let Ok(stream) = HIPStream::new(0) {
        hip(UnifiedAllocator::new(&stream).unwrap());
    } else if let Ok(stream) = MetalStream::new(0) {
        metal(UnifiedAllocator::new(&stream).unwrap());
    } else {
        crate::testing::skipped("no GPU");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::status_of;

    #[test]
    fn capability_names_match_the_c_table() {
        let names = [
            "serial",
            "neon",
            "neonhalf",
            "neonbfdot",
            "neonfhm",
            "neonsdot",
            "neonfp8",
            "sve",
            "svehalf",
            "svesdot",
            "svebfdot",
            "sve2",
            "sme",
            "smef64",
            "smebi32",
            "haswell",
            "alder",
            "sierra",
            "skylake",
            "icelake",
            "genoa",
            "turin",
            "sapphire",
            "diamond",
            "sapphireamx",
            "graniteamx",
            "diamondamx",
            "rvv",
            "rvvbf16",
            "rvvhalf",
            "rvvbb",
            "v128",
            "v128relaxed",
            "powervsx",
            "loongsonasx",
            "powermma",
            "cuda",
            "ampere",
            "ada",
            "hopper",
            "blackwell",
            "blackwellrtx",
            "blackwellultra",
            "rocm",
            "cdna3",
            "cdna4",
            "cdna5",
            "metal",
            "apple9",
            "apple10",
        ];
        assert_eq!(Capabilities::ANY.iter().count(), names.len());
        let mut previous = 0;
        for (capability, name) in Capabilities::ANY.iter().zip(names) {
            assert!(capability as u64 > previous && (capability as u64).is_power_of_two());
            assert_eq!(capability.to_string(), name);
            previous = capability as u64;
        }
        let gpus = Capabilities::GPUS.iter().fold(Capabilities::default(), |set, gpu| set | gpu);
        assert_eq!(gpus, Capabilities::GPUS);
        assert_eq!(Capabilities::CPUS.bits() & Capabilities::GPUS.bits(), 0);
    }

    /// One vendor's producers: its count, detected, compiled and enabled queries.
    type Producers = (
        fn() -> Result<usize>,
        fn(usize) -> Result<Capabilities>,
        fn(usize) -> Result<Capabilities>,
        fn(usize) -> Result<Capabilities>,
    );

    const GPU_PRODUCERS: [Producers; 3] = [
        (
            Capabilities::count_devices_cuda,
            Capabilities::detected_cuda,
            Capabilities::compiled_cuda,
            Capabilities::enabled_cuda,
        ),
        (
            Capabilities::count_devices_rocm,
            Capabilities::detected_rocm,
            Capabilities::compiled_rocm,
            Capabilities::enabled_rocm,
        ),
        (
            Capabilities::count_devices_metal,
            Capabilities::detected_metal,
            Capabilities::compiled_metal,
            Capabilities::enabled_metal,
        ),
    ];

    #[test]
    fn producers_report_clamped_capabilities() {
        let enabled = Capabilities::enabled_cpu();
        assert!(enabled.contains(Capability::Serial));
        let detected = Capabilities::detected_cpu();
        assert_eq!(enabled.bits() & !(detected.bits() | Capability::Serial as u64), 0);
        assert_eq!(enabled.bits() & !Capabilities::compiled_cpu().bits(), 0);

        for (count_devices, detected, compiled, enabled) in GPU_PRODUCERS {
            let count = count_devices().unwrap();
            assert!(detected(count).is_err());
            assert!(compiled(count).is_err());
            for ordinal in 0..count {
                let reported = detected(ordinal).unwrap();
                assert_eq!(reported.bits() & Capabilities::CPUS.bits(), 0);
                assert_eq!(enabled(ordinal).unwrap().bits(), reported.bits() & compiled(ordinal).unwrap().bits());
            }
        }
    }

    #[test]
    fn allocators_follow_their_vendor() {
        use crate::tensor::Tensor;

        fn check<V: GPU>(count: Result<usize>) {
            // Null, so the vendor's default stream, which works only with a device
            let gpu = unsafe { Stream::<V>::from_raw(V::CAPABILITY.into(), core::ptr::null_mut()) };
            let present = count.unwrap() != 0;
            let zeros =
                UnifiedAllocator::new(&gpu).and_then(|unified| Tensor::<f32, _>::zeros_in(&[2], unified).map(|_| ()));
            assert_eq!(zeros.is_ok(), present);
            assert_eq!(gpu.synchronize().is_ok(), present);
            // It names no device to free behind
            assert_eq!(status_of(DeviceAllocator::new(&gpu)), Some(Status::MissingGPU));
        }
        check::<CUDA>(Capabilities::count_devices_cuda());
        check::<HIP>(Capabilities::count_devices_rocm());
        check::<Metal>(Capabilities::count_devices_metal());
    }

    /// Bytes queued pinned to device to pinned in one scope on the first GPU's stream come back
    /// once it joins.
    #[test]
    fn copies_round_trip_through_device_memory() {
        fn check<V: GPU>(unified: UnifiedAllocator<'_, V>) {
            let stream = unified.stream();
            let (pinned, on_device) = (PinnedAllocator::new(stream).unwrap(), DeviceAllocator::new(stream).unwrap());
            let mut sent = Vec::new_in(pinned);
            sent.extend((0..4096_u32).map(|i| (i * 131 + 7) as u8));
            let mut received = Vec::new_in(pinned);
            received.resize(sent.len(), 0_u8);
            let layout = Layout::array::<u8>(sent.len()).unwrap();
            let staged = on_device.allocate(layout).unwrap();
            let copied = stream.scope(|scope| unsafe {
                scope.memory_copy(staged.as_ptr(), sent.as_ptr(), layout.size())?;
                scope.memory_copy(received.as_mut_ptr(), staged.as_ptr(), layout.size())
            });
            copied.unwrap();
            unsafe { on_device.deallocate(staged, layout) };
            assert_eq!(received, sent);
        }
        on_first_gpu(check, check, check);
    }

    #[test]
    fn streams_follow_their_vendor() {
        fn check<V: GPU>(count: Result<usize>) {
            let count = count.unwrap();
            assert_eq!(status_of(Stream::<V>::new(count)), Some(Status::MissingGPU));
            let adopted = unsafe { Stream::<V>::adopt(count, core::ptr::null_mut()) };
            assert_eq!(status_of(adopted), Some(Status::MissingGPU));
            let gpu = V::CAPABILITY.into();
            if count == 0 {
                let null = unsafe { Stream::<V>::from_raw(gpu, core::ptr::null_mut()) };
                assert_eq!(status_of(null.synchronize()), Some(Status::MissingGPU));
                return;
            }
            // A borrowed handle outlives its wrapper, which never frees it
            let owner = Stream::<V>::new(0).unwrap();
            {
                let borrowed = unsafe { Stream::<V>::from_raw(gpu, owner.as_raw()) };
                assert_eq!(borrowed.synchronize(), Ok(()));
                let adopted = unsafe { Stream::<V>::adopt(0, owner.as_raw()) }.unwrap();
                assert_eq!(adopted.capabilities(), owner.capabilities());
            }
            assert_eq!(owner.synchronize(), Ok(()));
        }
        assert_eq!(CPUStream::default().scope(|scope| Ok(scope.stream().as_raw().is_null())), Ok(true));
        check::<CUDA>(Capabilities::count_devices_cuda());
        check::<HIP>(Capabilities::count_devices_rocm());
        check::<Metal>(Capabilities::count_devices_metal());
    }

    #[test]
    fn statuses_read_their_c_codes() {
        let (success, missing_kernel): (nk_status_t, nk_status_t) = (0, -19);
        assert_eq!(success.check(), Ok(()));
        assert_eq!(status_of(missing_kernel.check()), Some(Status::MissingKernel));
        assert_eq!(status_of((-23 as nk_status_t).check()), Some(Status::Unsupported));
        // A code the header does not list, like a positive caveat, is a failure named as such.
        let unlisted: [nk_status_t; 2] = [1, -1];
        for code in unlisted {
            assert_eq!(status_of(code.check()), Some(Status::Unrecognized));
        }
        assert_eq!(Status::Unrecognized.to_string(), "an unrecognized status");
        assert_eq!(fail(Status::BadAlloc, "no room").to_string(), format!("{}: no room", Status::BadAlloc));
    }

    /// A stream moved into a spawned thread runs a verb there and is freed there.
    #[test]
    fn streams_run_verbs_on_the_thread_they_move_to() {
        use crate::ShapesPackedMatrix;

        let Ok(stream) = CUDAStream::new(0) else { return crate::testing::skipped("no CUDA device") };
        let worker = std::thread::spawn(move || {
            let triangle = [[1.0_f32, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
            let unified = CUDAUnifiedAllocator::new(&stream)?;
            let packs = ShapesPackedMatrix::new_in(&triangle, &[0, 3], unified)?;
            let mut distances = Vec::new_in(unified);
            distances.resize(1, f64::NAN);
            stream.scope(|scope| packs.rmsds_packed_into_on(&packs, &mut distances, scope))?;
            Ok::<f64, Error>(distances[0])
        });
        assert!(worker.join().unwrap().unwrap() < 1e-6);
    }
}
