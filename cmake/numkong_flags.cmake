# Sanitizers, and the warning flags NumKong's own targets take through `numkong_warnings`.

# Sanitizers instrument every target this directory builds, the fetched {fmt} included, but never the probes.
if (NUMKONG_BUILD_SANITIZERS STREQUAL "address" AND MSVC)
    add_compile_options("$<$<COMPILE_LANGUAGE:C,CXX>:/fsanitize=address>")
elseif (NUMKONG_BUILD_SANITIZERS STREQUAL "address")
    add_compile_options("$<$<COMPILE_LANGUAGE:C,CXX>:-fsanitize=address,undefined>")
    add_link_options("$<$<LINK_LANGUAGE:C,CXX>:-fsanitize=address,undefined>")
    # GCC misplaces the ASan frame of functions taking an SVE local's address
    if (CMAKE_C_COMPILER_ID STREQUAL "GNU" AND CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
        add_compile_options(-fno-stack-protector -fno-sanitize-address-use-after-scope)
    endif ()
elseif (NUMKONG_BUILD_SANITIZERS STREQUAL "thread" AND NOT MSVC)
    add_compile_options("$<$<COMPILE_LANGUAGE:C,CXX>:-fsanitize=thread>")
    add_link_options("$<$<LINK_LANGUAGE:C,CXX>:-fsanitize=thread>")
elseif (NOT NUMKONG_BUILD_SANITIZERS STREQUAL "off")
    message(FATAL_ERROR "NUMKONG_BUILD_SANITIZERS is off, address or thread, the last with Clang or GCC, "
                        "not '${NUMKONG_BUILD_SANITIZERS}'"
    )
endif ()

# The WASI SDK's default C++ runtime lacks exceptions, so every C++ unit, fetched ones too, compiles without them.
if (CMAKE_SYSTEM_NAME STREQUAL "WASI")
    add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:-fno-exceptions>")
endif ()

# Warnings apply to NumKong's own targets only, so fetched dependencies build with their own flags. Not for CUDA:
# nvcc hands the host compiler line markers that `-pedantic` flags on every line.
add_library(numkong_warnings INTERFACE)
if (CMAKE_CXX_COMPILER_ID MATCHES "^(GNU|Clang|AppleClang|IntelLLVM)$")
    # CPython's slot tables store functions as `void *`, which POSIX guarantees and ISO C's pedantic mode rejects.
    set(numkong_not_module_ "$<NOT:$<STREQUAL:$<TARGET_PROPERTY:TYPE>,MODULE_LIBRARY>>")
    target_compile_options(
        numkong_warnings
        INTERFACE "$<$<AND:$<COMPILE_LANGUAGE:C,CXX>,${numkong_not_module_}>:-pedantic>"
                  "$<$<COMPILE_LANGUAGE:C,CXX>:-Wundef>"
                  "$<$<AND:$<COMPILE_LANGUAGE:C,CXX>,$<CXX_COMPILER_ID:Clang,AppleClang>>:-Wdocumentation>"
    )
    if (NUMKONG_WERROR)
        target_compile_options(numkong_warnings INTERFACE "$<$<COMPILE_LANGUAGE:C,CXX>:-Werror>")
    endif ()
elseif (MSVC)
    # The conformance switches MSVC leaves off by default, which every other supported compiler behaves as.
    target_compile_options(
        numkong_warnings INTERFACE "$<$<COMPILE_LANGUAGE:C,CXX>:/Zc:preprocessor;/utf-8;/bigobj>"
                                   "$<$<COMPILE_LANGUAGE:CXX>:/permissive-;/Zc:__cplusplus>"
    )
    if (NUMKONG_WERROR)
        target_compile_options(numkong_warnings INTERFACE "$<$<COMPILE_LANGUAGE:C,CXX>:/WX>")
    endif ()
endif ()
# HIP's Clang sits beside any host compiler, so a device unroll it drops fails apart from the host's branch.
if (NUMKONG_WERROR)
    target_compile_options(numkong_warnings INTERFACE "$<$<COMPILE_LANG_AND_ID:HIP,Clang>:-Werror=pass-failed>")
endif ()

if (CMAKE_CXX_COMPILER_ID MATCHES "^(Clang|AppleClang|IntelLLVM)$")
    add_compile_options(-ferror-limit=1 -Wno-tautological-constant-compare)
elseif (CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    add_compile_options(-fmax-errors=1 -Wno-tautological-constant-compare -Wno-psabi)
endif ()

# Release builds name no build paths, in fetched dependencies too, and NVCC hands the map to its host compiler.
set(numkong_path_map_ "$<IF:$<CXX_COMPILER_ID:MSVC>,/pathmap:,-ffile-prefix-map=>${PROJECT_SOURCE_DIR}=.")
add_compile_options(
    "$<$<CONFIG:Release,MinSizeRel>:$<$<COMPILE_LANGUAGE:C,CXX>:${numkong_path_map_}>>"
    "$<$<CONFIG:Release,MinSizeRel>:$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=${numkong_path_map_}>>"
)

# The build type of the `check` preset, which fetched dependencies take too.
set(CMAKE_C_FLAGS_CHECK "-O0 -g0 -DNDEBUG")
set(CMAKE_CXX_FLAGS_CHECK "-O0 -g0 -DNDEBUG")
if (MSVC AND CMAKE_BUILD_TYPE STREQUAL "Check")
    message(FATAL_ERROR "MSVC rejects the Clang levels of the Check build type; name Debug, Release, RelWithDebInfo "
                        "or MinSizeRel"
    )
endif ()
