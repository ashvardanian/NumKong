//! Build script that compiles the C library through CMake, the one place that probes which ISA
//! capabilities the compiler supports.
//!
//! File: build.rs
//! Author: Ash Vardanian
//! Date: January 27, 2024
use std::{
    env,
    path::{Path, PathBuf},
};

/// The Cargo features that switch a GPU vendor on, each passed to CMake as `all` or as the code
/// the environment names, like `NUMKONG_CUDA_ARCH=120f`, and as empty without it, never left to
/// the host.
const FEATURE_OPTIONS: &[(&str, &str)] =
    &[("CUDA", "NUMKONG_CUDA_ARCH"), ("ROCM", "NUMKONG_ROCM_ARCH"), ("METAL", "NUMKONG_METAL_ARCH")];

fn main() {
    let manifest = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let enabled = |feature: &str| env::var_os(format!("CARGO_FEATURE_{feature}")).is_some();
    let target_env = env::var("CARGO_CFG_TARGET_ENV").unwrap();

    // A directory holding `numkong_static` that CMake already built, like a parent project's
    // build tree or a release, skips the build here. Pass the archive's exact directory.
    println!("cargo:rerun-if-env-changed=NUMKONG_LIBRARY_DIR");
    let library = match env::var_os("NUMKONG_LIBRARY_DIR") {
        Some(directory) => PathBuf::from(directory),
        None => build_library(&manifest, enabled),
    };
    // Watch the archive itself so replacing a prebuilt library relinks the crate.
    let archive_name = if target_env == "msvc" { "numkong_static.lib" } else { "libnumkong_static.a" };
    let archive = library.join(archive_name);
    println!("cargo:rerun-if-changed={}", archive.display());
    // Straight in the directory, or one configuration deeper on the multi-configuration generators.
    println!("cargo:rustc-link-search=native={}", library.display());
    println!("cargo:rustc-link-search=native={}", library.join("Release").display());
    // `rust/*.rs` link `numkong`, which names the archive CMake calls `numkong_static`.
    println!("cargo:rustc-link-lib=static=numkong:numkong_static");
    // The header roots, joined like `PATH`, for a dependent to split with `env::split_paths`.
    let roots = env::join_paths(["c", "include", "cpp"].map(|root| manifest.join(root))).unwrap();
    println!("cargo:include={}", roots.to_string_lossy());
    // The whole tree, so a dependent's CMake adds the checkout Cargo resolved as a subdirectory.
    println!("cargo:source={}", manifest.display());

    if enabled("CUDA") || enabled("ROCM") {
        // The runtimes come from wherever CMake found the toolkits it compiled the units with, and
        // a prebuilt archive without its build tree leaves them to the linker's own search path.
        let cache = std::fs::read_to_string(library.join("CMakeCache.txt")).unwrap_or_default();
        // The directory `levels` above a path CMake cached.
        let search = |key: &str, levels: usize| {
            let cached = cache.lines().find_map(|line| line.strip_prefix(key));
            if let Some(directory) = cached.and_then(|path| Path::new(path).ancestors().nth(levels)) {
                println!("cargo:rustc-link-search=native={}", directory.display());
            }
        };
        if enabled("CUDA") {
            search("CUDA_cudart_LIBRARY:FILEPATH=", 1);
            println!("cargo:rustc-link-lib=cudart");
        }
        if enabled("ROCM") {
            // HIP's package lives in `<rocm>/lib/cmake/hip`, two levels under `libamdhip64`.
            search("hip_DIR:PATH=", 2);
            println!("cargo:rustc-link-lib=amdhip64");
        }
        // The GPU units' host side is C++, reaching its runtime for guarded statics and unwinding.
        if target_env != "msvc" {
            println!("cargo:rustc-link-lib=stdc++");
        }
    }
    if enabled("METAL") {
        println!("cargo:rustc-link-lib=framework=Metal");
        println!("cargo:rustc-link-lib=framework=Foundation");
        if env::var("CARGO_CFG_TARGET_OS").unwrap() == "macos" {
            println!("cargo:rustc-link-lib=framework=IOKit");
            println!("cargo:rustc-link-lib=framework=CoreFoundation");
        }
    }
}

/// Builds `numkong_static` through CMake and returns the directory holding it.
fn build_library(manifest: &Path, enabled: impl Fn(&str) -> bool) -> PathBuf {
    for source in ["CMakeLists.txt", "VERSION", "cmake", "c", "cpp", "include", "probes", "src"] {
        println!("cargo:rerun-if-changed={}", manifest.join(source).display());
    }

    let mut library = cmake::Config::new(manifest);
    library.profile("Release").define("NUMKONG_BUILD_LIBRARIES", "OFF").build_target("numkong_static");
    // Narrow builds are a CMake and C feature, as the SDK reads a left-out kernel as a miss.
    let features = std::fs::read_to_string(manifest.join("cmake/numkong_features.cmake")).unwrap().replace('(', "( ");
    let tokens: Vec<&str> = features.split_whitespace().collect();
    for selection in ["FAMILIES", "DTYPES"] {
        let every: Vec<&str> =
            tokens.windows(3).filter(|w| w[0] == "numkong_member(" && w[1] == selection).map(|w| w[2]).collect();
        library.define(format!("NUMKONG_{selection}"), every.join(";"));
    }
    // The crate reconfigures whenever Cargo reruns this script, so a feature or variable dropped
    // since the last build leaves the cache instead of keeping its old GPU code.
    for (feature, variable) in FEATURE_OPTIONS {
        println!("cargo:rerun-if-env-changed={variable}");
        let codes = env::var(variable).ok();
        let codes = if enabled(feature) { codes.unwrap_or_else(|| "all".into()) } else { String::new() };
        library.define(variable, codes);
    }

    let arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap();
    if arch == "wasm32" || arch == "wasm64" {
        // An engine validates a module whole, so its one SIMD capability is the one the Rust
        // target declares.
        let target_features = env::var("CARGO_CFG_TARGET_FEATURE").unwrap_or_default();
        let declares = |feature: &str| target_features.split(',').any(|declared| declared == feature);
        let capability = match (declares("relaxed-simd"), declares("simd128")) {
            (true, _) => "v128relaxed",
            (false, true) => "v128",
            (false, false) => "serial",
        };
        library.define("NUMKONG_MARCH", capability);
        // The checked-in toolchains name the SDK and its sysroot, which `cmake-rs` cannot, while
        // `unknown` needs no libc at all, so it cross-compiles with the clang `cmake-rs` picks.
        println!("cargo:rerun-if-env-changed=WASI_SDK_PATH");
        println!("cargo:rerun-if-env-changed=EMSDK");
        let target = env::var("TARGET").unwrap();
        let toolchain = match env::var("CARGO_CFG_TARGET_OS").unwrap().as_str() {
            "wasi" if target.ends_with("-threads") => Some("toolchain-wasm32-wasi-threads.cmake"),
            "wasi" => Some("toolchain-wasm32-wasi.cmake"),
            "emscripten" => Some("toolchain-wasm32-emscripten.cmake"),
            "unknown" | "none" => None,
            os => panic!("NumKong has no CMake toolchain for WebAssembly on `{os}`, the target `{target}`"),
        };
        match toolchain {
            Some(file) => library.define("CMAKE_TOOLCHAIN_FILE", manifest.join("cmake").join(file)),
            None => library
                .define("CMAKE_SYSTEM_NAME", "Generic")
                .define("CMAKE_SYSTEM_PROCESSOR", &arch)
                .define("CMAKE_TRY_COMPILE_TARGET_TYPE", "STATIC_LIBRARY"),
        };
    }

    // `build_target` stops short of installing, so the archive sits where the generator left it.
    library.build().join("build")
}
