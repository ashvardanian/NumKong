# NumKong's own checks, behind the settings the shared checks read.
#
# The library is C, CUDA tiers included: every include/numkong `.cuh` is C with `extern "C"` linkage.

settings(
    shared_sha256 = "f590ca3697abbab23f2cf22e1de8acf1c9ad81193a70223f2502cd571730b875",
    project_name = "NumKong",
    project_namespace = "ashvardanian::numkong",
    project_include_prefix = "numkong",
    sibling_projects = ["stringzilla", "usearch", "forkunion", "smashtable", "ucall", "ustore", "uform"],
    abbreviations_refused = ["hi", "lo", "bot", "acc", "accum", "tmp", "temp", "res", "bcast", "ext", "idx", "cnt", "buf", "len", "str", "val", "obj", "elem", "iter"],
    # Words a member access may repeat beyond the shared idioms, such as a symmetric link `rival->rival`.
    self_repeat_words_kept = [],
    # Words no library C or C++ name carries as a whole snake_case word; the Vocabulary table in CONTRIBUTING.md
    # names the word that replaces each.
    identifier_words_refused = [],
    # Hand-over words no name carries in any language, split at camelCase too: say who owns a thing and until when.
    ownership_words_refused = [],
    # Names no library record member carries, trailing underscore stripped: say what it holds and when.
    member_names_refused = [],
    # Names the word lists above let pass: spellings of the languages and libraries called, qualified as `fu::pool_t`
    # or ending in `*` for a prefix.
    identifier_words_exempt = [],
    # Retired spellings an SDK still declares because an interface of its language demands the name, as `indexOf`
    # would be for a JavaScript `Array` subclass; the Shared Vocabulary part of CONTRIBUTING.md names the word for every other.
    sdk_interface_names = [],
    # Patterns that start the names of the third-party APIs the code calls: no vocabulary check judges such a name, nor
    # a member of a value declared with its type.
    third_party_identifier_prefixes = ["__builtin_", "Py_"],
    rustfmt_command = "cargo +stable fmt",
    std_collections_baseline_paths = [],
    # Uppercase non-cache CMake names this project publishes, and the third-party and toolchain inputs it sets.
    cmake_published_variables = [],
    cmake_third_party_variables = ["EMSCRIPTEN_SYSTEM_PROCESSOR", "WASI_SDK_PATH", "LLVM_ROOT", "AARCH64_TOOLCHAIN_PATH", "AARCH64_TRIPLE", "AARCH64_COMPILER_SUFFIX", "AARCH64_SYSROOT", "AARCH64_QEMU_LD_PREFIX", "AARCH64_QEMU_CPU", "LOONGARCH_TOOLCHAIN_PATH", "LOONGARCH_TRIPLE", "LOONGARCH_SYSROOT", "LOONGARCH_QEMU_LD_PREFIX", "LOONGARCH_QEMU_CPU", "PPC_TOOLCHAIN_PATH", "PPC_TRIPLE", "PPC_SYSROOT", "PPC_QEMU_LD_PREFIX", "PPC_QEMU_CPU", "RISCV_TOOLCHAIN_PATH", "RISCV_TRIPLE", "RISCV_COMPILER_SUFFIX", "RISCV_SYSROOT", "RISCV_QEMU_LD_PREFIX", "RISCV_QEMU_CPU", "RISCV_TARGET", "RISCV_MABI", "ARMV7_COMPILER_SUFFIX", "ARMV7_QEMU_CPU", "ARMV7_QEMU_LD_PREFIX", "ARMV7_SYSROOT", "ARMV7_TOOLCHAIN_PATH", "ARMV7_TRIPLE", "LOONGARCH_COMPILER_SUFFIX", "PPC_COMPILER_SUFFIX"],
    codegen_macro_prefix = "nk_define_",
    # Its macro prefix, the headers that alone read the operating-system predefines, and the predefines beyond
    # the operating systems that its identity also answers.
    macro_prefix = "NUMKONG",
    include_root = "include/numkong",
    identity_headers = ["c/numkong/types.h"],
    platform_predefines_refused = [],
    # The helpers that replace `std::min` and `std::max`, which spell no name `<windows.h>` takes as a macro.
    minmax_helpers = "min_of or max_of from types.hpp",
    # The C helper that steps an address forward by bytes, beside its `const_` twin.
    project_advance_bytes = "nk_advance_bytes_",
    # The CUDA and HIP headers written in C, where neither `sqrtf` nor `std::sqrt` exists to choose, and the header
    # that defines `nk::sqrt` and `nk::fma` themselves.
    math_spellings_exempt = ["include/numkong/*.cuh", "cpp/numkong/scalar.hpp"],
    # The one header whose helpers may call the device bit intrinsics, empty where the project has no device code.
    device_bit_helpers_path = "include/numkong/simt.cuh",
    # The libraries this one builds on, as an alternation of their macro prefixes, whose `_ARCH_` flags and GPU
    # generation targets belong to their own builds.
    library_macro_prefixes = [],
    # What a rejected owning container or string gives way to here.
    owning_replacements = "the caller's buffer or allocator",
    # The short namespace alias a harness may declare, beside the full namespace and the include prefix.
    project_namespace_alias = "nk",
    # The test files that are harness and own stdout, as shell patterns.
    stdout_harness_paths = ["test/harness.*", "test/settings.*", "test/main.*", "test/main_*.*"],
    # The directories whose C and C++ sources the three gates and the nesting limit judge.
    gated_source_directories = ["include", "src", "cpp"],
    # The `::types` container headers, as shell patterns, which link nothing but the C ABI; empty without containers.
    types_header_paths = ["include/numkong/*.hpp"],
    # Test and bench units waived to include a private header or source, each explained under CONTRIBUTING's
    # "Private Surface Waivers"; adding one is a decision for review, so it lands with the include it waives.
    private_surface_tests = ["test/parallel.cpp"],
    # The Python test files that are scaffolding, the only ones that may skip from inside a function.
    python_test_scaffolding_paths = ["test/conftest.py", "test/base.py"],
    # The GPU vendors whose `<PREFIX>_ARCH_<VENDOR>_` switches one unit may carry together, empty without GPU code.
    gpu_vendor_switches = ["CUDA", "ROCM", "METAL"],
    # The files whose plain `char` pointers hold text, `*` staying within a directory: dtype, status, capability and
    # kernel names, assertion messages, and the Metal and ROCm runtimes' selectors, shader sources and device names.
    text_char_paths = ["c/numkong/types.h", "c/numkong/capabilities.h", "include/numkong/types.hpp", "include/numkong/metal.h",
                       "include/numkong/*/metal.h", "include/numkong/*/apple*.h", "include/numkong/rocm.cuh"],

    # Generations a kernel name ends in, `serial` among them, that no registration mixes with a `_best` export.
    generation_suffixes = ["serial", "haswell", "skylake", "icelake", "genoa", "sapphire", "sapphireamx", "graniteamx", "diamond", "diamondamx", "turin", "alder", "sierra", "neon", "neonhalf", "neonsdot", "neonbfdot", "neonfhm", "neonfp8", "sve", "svehalf", "svesdot", "svebfdot", "sve2", "sme", "smef64", "smebi32", "rvv", "rvvhalf", "rvvbf16", "rvvbb", "v128", "v128relaxed", "powervsx", "powermma", "loongsonasx", "cuda", "ampere", "ada", "hopper", "blackwell", "blackwellrtx", "blackwellultra", "rocm", "cdna3", "cdna4", "cdna5", "metal", "apple9", "apple10"],
    # The files a `Release: vX.Y.Z` commit must carry the version in, checked site by site by commit-msg.
    release_sites = [
        {"kind": "equals", "path": "VERSION", "text": "{version}"},
        {"kind": "line", "path": "Cargo.toml", "text": "version = \"{version}\""},
        {"kind": "stamped", "path": "pixi.toml", "text": "version = \"{version}\"", "prefix": "version = \""},
        {"kind": "stamped", "path": "mojo/pixi.toml", "text": "version = \"{version}\"", "prefix": "version = \""},
        {"kind": "line", "path": "mojo/numkong/library.mojo", "text": "comptime BINDING_MAJOR = {major}"},
        {"kind": "contains", "path": "mojo/README.md", "text": "tag = \"v{version}\""},
        {"kind": "line", "path": "package.json", "text": "  \"version\": \"{version}\","},
        {"kind": "contains", "path": "package.json", "text": "\"@numkong/darwin-arm64\": \"{version}\"", "label": "package.json:@numkong/darwin-arm64"},
        {"kind": "line", "path": "javascript/@numkong-darwin-arm64/package.json", "text": "  \"version\": \"{version}\","},
        {"kind": "contains", "path": "package.json", "text": "\"@numkong/darwin-x64\": \"{version}\"", "label": "package.json:@numkong/darwin-x64"},
        {"kind": "line", "path": "javascript/@numkong-darwin-x64/package.json", "text": "  \"version\": \"{version}\","},
        {"kind": "contains", "path": "package.json", "text": "\"@numkong/linux-arm64\": \"{version}\"", "label": "package.json:@numkong/linux-arm64"},
        {"kind": "line", "path": "javascript/@numkong-linux-arm64/package.json", "text": "  \"version\": \"{version}\","},
        {"kind": "contains", "path": "package.json", "text": "\"@numkong/linux-x64\": \"{version}\"", "label": "package.json:@numkong/linux-x64"},
        {"kind": "line", "path": "javascript/@numkong-linux-x64/package.json", "text": "  \"version\": \"{version}\","},
        {"kind": "contains", "path": "package.json", "text": "\"@numkong/win32-arm64\": \"{version}\"", "label": "package.json:@numkong/win32-arm64"},
        {"kind": "line", "path": "javascript/@numkong-win32-arm64/package.json", "text": "  \"version\": \"{version}\","},
        {"kind": "contains", "path": "package.json", "text": "\"@numkong/win32-x64\": \"{version}\"", "label": "package.json:@numkong/win32-x64"},
        {"kind": "line", "path": "javascript/@numkong-win32-x64/package.json", "text": "  \"version\": \"{version}\","},
        {"kind": "line", "path": "c/numkong/types.h", "text": "#define NUMKONG_VERSION_MAJOR {major}", "label": "c/numkong/types.h:MAJOR"},
        {"kind": "line", "path": "c/numkong/types.h", "text": "#define NUMKONG_VERSION_MINOR {minor}", "label": "c/numkong/types.h:MINOR"},
        {"kind": "line", "path": "c/numkong/types.h", "text": "#define NUMKONG_VERSION_PATCH {patch}", "label": "c/numkong/types.h:PATCH"},
        {"kind": "contains", "path": "Package.swift", "text": "/releases/download/v{version}\""},
        {"kind": "count", "path": "Package.swift", "pattern": "^let checksum = \"[0-9a-f]{64}\"$", "exclude": "\"0{64}\"", "count": 1, "label": "Package.swift:checksum"},
    ],
    # Paths no check judges: the selftest carries one violation per check by design.
    judging_exempt = [".githooks/selftest", ".githooks/*.star"],
)

# region NumKong Rules

KERNEL_HEADERS = ["include/numkong/*/*.h", "include/numkong/*/*.cuh"]
SIGNATURE_OPENER = r"^\s*(NUMKONG_INLINE|NUMKONG_OUTLINED|NUMKONG_API|NUMKONG_DEVICE|__global__|static\s)"
PUBLIC_KERNEL_GENERATIONS = "serial|haswell|alder|sierra|skylake|icelake|genoa|turin|sapphire|diamond|sapphireamx|graniteamx|diamondamx|neon|neonhalf|neonbfdot|neonfhm|neonsdot|neonfp8|sve|svehalf|svesdot|svebfdot|sve2|sme|smef64|smebi32|rvv|rvvhalf|rvvbf16|rvvbb|v128|v128relaxed|powervsx|loongsonasx|powermma|cuda|ampere|ada|hopper|blackwell|blackwellrtx|blackwellultra|rocm|cdna3|cdna4|cdna5|metal|apple9|apple10"
NAMED_FUNCTION_POINTER = r"\(\*\s*[A-Za-z_][A-Za-z0-9_]*\s*\)\s*\("

def _kernel_header(path, body):
    """An `example()` kernel header: `body` inside the guards its capability's shape opens, unless it opens its own."""
    capability = path.split("/")[-1].rsplit(".", 1)[0]
    families = {"haswell": "X8664", "skylake": "X8664", "diamondamx": "X8664", "neon": "ARM64", "sme": "ARM64", "smef64": "ARM64",
                "sve2": "ARM64", "rvvhalf": "RISCV64", "loongsonasx": "LOONGARCH64"}
    guards = []
    if capability == "serial":
        guards = ["NUMKONG_TARGET_SERIAL"]
    elif capability == "simt":
        guards = ["NUMKONG_ARCH_CUDA_ || NUMKONG_ARCH_ROCM_"]
    elif capability in families:
        guards = ["NUMKONG_ARCH_%s_" % families[capability], "NUMKONG_ARCH_%s_%s_" % (families[capability], capability.upper()),
                  "NUMKONG_TARGET_" + capability.upper()]
    if guards and not re.search("(^|\n)#if NUMKONG_(ARCH|TARGET)_", body):
        body = ("".join(["#if %s\n" % guard for guard in guards]) + "\n" + body.rstrip("\n") + "\n\n" +
                "".join(["#endif // %s\n" % guard for guard in reversed(guards)]))
    return source_file(path, body)

def _split_lines(text):
    """Splits a blob into lines as awk reads it, a final newline closing the last line."""
    if text == None or text == "":
        return []
    lines = text.split("\n")
    if lines[-1] == "":
        lines.pop()
    return lines

def _file_name(c):
    return c.path().split("/")[-1]

def _capability(c):
    """The capability a header is named after: its file name without the extension."""
    name = _file_name(c)
    dot = name.rfind(".")
    return name[:dot] if dot >= 0 else name

def _glob_affix(name, prefix, suffix):
    return len(name) >= len(prefix) + len(suffix) and name.startswith(prefix) and name.endswith(suffix)

def _rename_proof_stem(name, capability):
    """A function's name as the sorted set of its words without `nk`, `serial`, `streaming` or the capability."""
    words = sorted([part for part in name.split("_") if not part in ["", "nk", "serial", "streaming"] and part != capability])
    return "".join(["_" + word for word in words])

def _signatures_new_since_head(c, listing):
    """Keeps the reports `listing(lines, c)` makes of functions HEAD's copy did not report, keyed by their stems.

    `listing` returns `[name, report]` pairs, and reports every signature when `c` is None, as HEAD's listing does.
    """
    reports = listing(c.lines(view = "code"), c)
    if not reports:
        return []
    capability = _capability(c)
    names = "\n".join([pair[0] for pair in listing(c.lines(rev = "head", view = "code"), None)]).rstrip("\n")
    seen = {}
    if names != "":
        for name in names.split("\n"):
            seen[_rename_proof_stem(name, capability)] = True
    return [pair[1].split("\t")[0] for pair in reports if not _rename_proof_stem(pair[0], capability) in seen]

def _signature_name(line):
    """The first called name on a signature line past `__launch_bounds__`, and the rest of the line after its `(`."""
    line = re.sub(r"__launch_bounds__\s*\([^)]*\)", "", line)
    match = re.search(r"[A-Za-z_][A-Za-z0-9_]*\s*\(", line)
    if match == None:
        return None
    return [re.sub(r"\s*\($", "", match.group(0), 1), line[match.end():]]

def _capability_architectures(t):
    """Every capability c/numkong/types.h detects, mapped to the architecture the clause forcing its target off names."""
    text = t.read("index", "c/numkong/types.h")
    if text == None:
        text = t.read("hooks", "c/numkong/types.h")
    architectures = {}
    for line in _split_lines(text):
        match = re.search(r"NUMKONG_TARGET_[A-Z0-9]+ && !\(?NUMKONG_ARCH_[A-Z0-9]+_", line)
        if match == None:
            continue
        names = re.split(r" && !\(?NUMKONG_ARCH_", match.group(0)[15:-1])
        architectures[names[0].lower()] = names[1] if len(names) > 1 else ""
    return architectures

fact("capability_architectures", _capability_architectures)

def _kernel_codegen_macros(t):
    """The `nk_define_*` macros whose stamps define public kernels: a body emitting `NUMKONG_API` or `NUMKONG_PUBLIC`,
    or stamping a macro that does, read from the staged tree."""
    emits = {}
    stamps = {}
    macro = ""
    macro_path = ""
    continued = False
    last_number = 0
    for path in t.files("index", ["c/numkong/*", "include/numkong/*"]):
        text = t.read("index", path)
        if text == None or "\0" in text:
            continue
        lines = _split_lines(text)
        matched = [re.search(r"^#\s*define\s+nk_define_[A-Za-z0-9_]*\(", line) != None or re.search(r"\\\s*$", line) != None
                   for line in lines]
        for index in range(len(lines)):
            if not (matched[index] or (index > 0 and matched[index - 1])):
                continue
            number = index + 1
            text = lines[index]
            define = re.match(r"#\s*define\s+nk_define_[A-Za-z0-9_]*\(", text)
            if define:
                macro = re.sub(r"^#\s*define\s+", "", define.group(0)[:-1], 1)
                macro_path = path
                text = text[define.end():]
            elif not (continued and path == macro_path and number == last_number + 1):
                macro = ""
                continued = False
                continue
            last_number = number
            continued = re.search(r"\\\s*$", text) != None
            if re.search(r"(^|[^A-Za-z0-9_])NUMKONG_(API|PUBLIC)([^A-Za-z0-9_]|$)", text):
                emits[macro] = True
            for stamp in re.finditer(r"nk_define_[A-Za-z0-9_]*\(", text):
                stamps[macro] = stamps.get(macro, "") + " " + stamp.group(0)[:-1]
    for _ in range(len(stamps) + 1):
        changed = False
        for name, callees in stamps.items():
            if not name in emits and any([callee in emits for callee in callees.split()]):
                emits[name] = True
                changed = True
        if not changed:
            break
    return emits

fact("kernel_codegen_macros", _kernel_codegen_macros)

check("full_prefix", exclude = ["CHANGELOG*"], view = "raw", patterns = {"short": r"(^|[^A-Za-z0-9_]|-D)NK_[A-Z0-9]"},
      message = "{path} spells an all-caps name with NK_; write NUMKONG_ in full:")
example(rejects = "full_prefix", path = "include/numkong/probe.h", text = source_file("include/numkong/probe.h", r"""static int probe(void) { return NK_DEBUG + NUMKONG_HEADER_ONLY; }
"""))
example(accepts = "full_prefix", path = "include/numkong/probe.h", text = source_file("include/numkong/probe.h", r"""static int probe(void) { return NUMKONG_HEADER_ONLY + nk_probe_(); }
"""))

def _hit_texts(c, keys, scope = "file"):
    """Each line the keys hit, once, mapped to its text in the check's view."""
    return {hit.line: hit.text for hit in c.hits(keys, scope = scope)}

def _target_closures_absent(c):
    closures = ["%d:%s" % (number, text) for number, text in _hit_texts(c, "closure").items()]
    if not c.added() or not closures:
        return []
    return [c.deny(closures, "%s spells a NUMKONG_TARGET_<NAME>_ name; test NUMKONG_ARCH_<ARCH>_<NAME>_ for a capability's\n" % c.path() +
                             "            building blocks, NUMKONG_ARCH_<VENDOR>_ for a GPU vendor's, and NUMKONG_TARGET_<NAME> for kernels:")]

check("target_closures_absent", _target_closures_absent, exclude = ["CHANGELOG*"], view = "raw", when = "always",
      patterns = {"closure": r"NUMKONG_TARGET_[A-Z0-9]+_([^A-Za-z0-9_]|$)"})
example(rejects = "target_closures_absent", path = "include/numkong/probe.h", text = source_file("include/numkong/probe.h", r"""#if NUMKONG_TARGET_HASWELL_
static int probe(void) { return 1; }
#endif
"""))

def _architecture_flags_read_no_target(c):
    prefix = c.setting("macro_prefix")
    code = c.lines(view = "code")
    raw = c.lines()
    guard = {}
    depth = 0
    readers = []
    index = 0
    for _ in range(len(code)):
        if index >= len(code):
            break
        line = index + 1
        text = code[index]
        raw_line = raw[index]
        index += 1
        for _ in range(len(code)):
            if not (re.search(r"\\\s*$", raw_line) and index < len(code)):
                break
            raw_line = raw[index]
            text = re.sub(r"\\\s*$", " ", text, 1) + " " + code[index]
            index += 1
        if re.match(r"\s*#\s*if", text):
            depth += 1
            guard[depth] = text
            continue
        if re.match(r"\s*#\s*el(if|se)", text):
            guard[depth] = guard.get(depth, "") + " " + text
            continue
        if re.match(r"\s*#\s*endif", text):
            depth -= 1
            continue
        if re.match(r"\s*#\s*define\s+" + prefix + "_ARCH_", text):
            read = re.search(prefix + "_TARGET_", text) != None
            for level in range(1, depth + 1):
                if re.search(prefix + "_TARGET_", guard.get(level, "")):
                    read = True
            if read:
                readers.append("line %d: %s" % (line, text))
    if not readers:
        return []
    return [c.deny(readers, "%s defines a %s_ARCH_ flag from a %s_TARGET_; detect it from the unit's\n" % (c.path(), prefix, prefix) +
                            "            flags or its vendor, and raise a base's flag from the flags built on it:")]

check("architecture_flags_read_no_target", _architecture_flags_read_no_target, paths = ["c/numkong/types.h"])
example(rejects = "architecture_flags_read_no_target", path = "c/numkong/types.h", text = source_file("c/numkong/types.h", r"""#define NUMKONG_ARCH_CUDA_AMPERE_ (NUMKONG_TARGET_AMPERE || NUMKONG_TARGET_HOPPER)
"""))
example(rejects = "architecture_flags_read_no_target", path = "c/numkong/types.h", text = source_file("c/numkong/types.h", r"""#if NUMKONG_TARGET_SKYLAKE
#undef NUMKONG_ARCH_X8664_HASWELL_
#define NUMKONG_ARCH_X8664_HASWELL_ 1
#endif
"""))
example(accepts = "architecture_flags_read_no_target", path = "c/numkong/types.h", text = source_file("c/numkong/types.h", r"""#if NUMKONG_ARCH_X8664_SKYLAKE_
#undef NUMKONG_ARCH_X8664_HASWELL_
#define NUMKONG_ARCH_X8664_HASWELL_ 1
#endif
"""))

def _ceiling_divisions_use_helpers(c):
    ceilings = []
    helper = False
    for number, text in _hit_texts(c, ["helper", "closer", "ceiling", "rounded"]).items():
        if c.has("helper", number):
            helper = not "}" in text
            continue
        if helper:
            if c.has("closer", number):
                helper = False
            continue
        if not c.is_added(number):
            continue
        if c.has("ceiling", number):
            ceilings.append("line %d: %s" % (number, text))
            continue
        rest = text
        for _ in range(len(text)):
            match = re.search(r"\+\s*[0-9]+[uUlL]*\s*\)\s*(/|&\s*~)\s*[0-9]+[uUlL]*", rest)
            if match == None:
                break
            expression = match.group(0)
            rest = rest[match.end():]
            if re.match(r"[A-Za-z0-9_.]", rest):
                continue
            operands = [int(operand) for operand in re.sub(r"[^0-9]+", " ", expression).split()]
            power = operands[0] + 1
            for _ in range(64):
                if not (power > 1 and power % 2 == 0):
                    break
                power = power // 2
            if (("/" in expression and operands[0] + 1 == operands[1] and operands[1] > 1) or
                ("&" in expression and operands[0] == operands[1] and power == 1)):
                ceilings.append("line %d: %s" % (number, text))
                break
    if not ceilings:
        return []
    return [c.deny(ceilings, "%s hand-rolls a ceiling division or alignment rounding; use the divide_round_up or\n" % c.path() +
                             "            round_up_to_multiple helpers (nk_size_*_ in C, nk::* in C++ and Metal):")]

SWIZZLE_SPELLED = r"\^[^;]*\)\s*(<<\s*4|\*\s*16)\b"

def _kernels_swizzle_through_nk_swizzled_offset(c):
    spelled = []
    helper = False
    for number, text in _hit_texts(c, ["helper", "closer", "spelled"]).items():
        if c.has("helper", number):
            helper = not "}" in text
            continue
        if helper:
            if c.has("closer", number):
                helper = False
            continue
        if c.is_added(number) and c.has("spelled", number):
            spelled.append("line %d: %s" % (number, text))
    if not spelled:
        return []
    return [c.deny(spelled, "%s XORs a 16-byte chunk index by hand; place it through an nk_swizzled_offset_xor_ helper\n" % c.path() +
                            "            of include/numkong/simt.cuh, so every tier spells each swizzle one way:")]

check("kernels_swizzle_through_nk_swizzled_offset", _kernels_swizzle_through_nk_swizzled_offset,
      paths = ["include/numkong/*.cuh", "include/numkong/*/*.cuh"], unless = ["helper", "closer"],
      patterns = {"helper": r"^NUMKONG_DEVICE unsigned nk_swizzled_offset_xor_[a-z_]+_simt_\(", "closer": "^}",
                  "spelled": SWIZZLE_SPELLED})
example(rejects = "kernels_swizzle_through_nk_swizzled_offset", path = "include/numkong/probe.cuh", text = source_file("include/numkong/probe.cuh", r"""NUMKONG_DEVICE unsigned nk_probe_offset_(unsigned row, unsigned chunk) { return row * 64 + ((chunk ^ ((row >> 1) & 3)) << 4); }
"""))
example(accepts = "kernels_swizzle_through_nk_swizzled_offset", path = "include/numkong/probe.cuh", text = source_file("include/numkong/probe.cuh", r"""NUMKONG_DEVICE unsigned nk_swizzled_offset_xor_probe_simt_(unsigned row, unsigned byte, unsigned row_bytes) {
    return row * row_bytes + (((byte >> 4) ^ (row & 7)) << 4) + (byte & 15);
}
NUMKONG_DEVICE unsigned nk_probe_offset_(unsigned row, unsigned chunk) { return nk_swizzled_offset_xor_probe_simt_(row, chunk << 4, 128); }
"""))

check("ceiling_divisions_use_helpers", _ceiling_divisions_use_helpers, paths = C_SOURCES, unless = ["helper", "closer"],
      patterns = {"helper": r"^(NUMKONG_CONSTEXPR|constexpr)[^(]*\s(nk_[a-z0-9]+_)?divide_round_up_?\(", "closer": "^}",
                  "ceiling": r"\(([^()]|\([^()]*\))+\+([^()]|\([^()]*\))+-\s*1[uUlL]*\s*\)\s*/",
                  "rounded": r"\+\s*[0-9]+[uUlL]*\s*\)\s*(/|&\s*~)\s*[0-9]+[uUlL]*"})
example(rejects = "ceiling_divisions_use_helpers", path = "include/numkong/probe.h", text = source_file("include/numkong/probe.h", r"""static nk_size_t probe(nk_size_t count) { return (count + 16 - 1) / 16; }
"""))
example(rejects = "ceiling_divisions_use_helpers", path = "include/numkong/probe.cuh", text = source_file("include/numkong/probe.cuh", r"""static nk_u32_t probe(nk_u32_t count, nk_u32_t first) { return (count + (count - first) - 1u) / (count - first); }
"""))
example(accepts = "ceiling_divisions_use_helpers", path = "include/numkong/probe.h", text = source_file("include/numkong/probe.h", r"""/* Spelled `(number + divisor - 1) / divisor` only inside the helper. */
NUMKONG_CONSTEXPR nk_size_t nk_size_divide_round_up_(nk_size_t number, nk_size_t divisor) {
    return (number + divisor - 1) / divisor;
}
static nk_size_t probe(nk_size_t count) { return nk_size_divide_round_up_(count, 16); }
"""))
example(rejects = "ceiling_divisions_use_helpers", path = "include/numkong/probe.metal", text = source_file("include/numkong/probe.metal", r"""uint probe(uint count, uint divisor) { return (count + divisor - 1) / divisor; }
"""))
example(rejects = "ceiling_divisions_use_helpers", path = "include/numkong/probe.metal", text = source_file("include/numkong/probe.metal", r"""uint probe(uint blocks) { return blocks ? (blocks + 15u) / 16u * 16u : 0; }
"""))
example(rejects = "ceiling_divisions_use_helpers", path = "include/numkong/probe.metal", text = source_file("include/numkong/probe.metal", r"""ulong probe(ulong bytes) { return (bytes + 63) & ~63ul; }
"""))
example(accepts = "ceiling_divisions_use_helpers", path = "include/numkong/probe.metal", text = source_file("include/numkong/probe.metal", r"""uint rounded(uint count) { return nk::round_up_to_multiple(count, 16u); }
uint divided(uint count) { return nk::divide_round_up(count, 16u); }
uint offset(uint count) { return (count + 3) / 16; }
float normalized(float count) { return (count + 15) / 16.0f; }
"""))

CPP_SOURCES = ["*.cpp", "*.hpp", "*.cc", "*.cu", "*.cuh", "*.hip", "*.metal"]

def _packed_owners_in_sdk(c):
    code = "\n".join(c.lines(view = "code"))
    if not re.search(r"\b(class|struct)\s+(\w+_packed_matrix|packed_matrix|packed_maxsim|packed_attention|shapes_packed)\b|\bpack(_size)?_type_\s+pack(_size)?\b", code):
        return []
    return [c.deny(None, "%s gives a types header a packed owner or a packing callback. Keep the owner with its verb in cpp/." % c.path())]

check("packed_owners_in_sdk", _packed_owners_in_sdk, paths = ["include/numkong/*.hpp"], when = "always")
example(rejects = "packed_owners_in_sdk", path = "include/numkong/probe.hpp", text = source_file("include/numkong/probe.hpp", r"""template <typename scalar_type_> class dots_packed_matrix {};
"""))
example(rejects = "packed_owners_in_sdk", path = "include/numkong/probe.hpp", text = source_file("include/numkong/probe.hpp", r"""template <typename pack_type_> void make(pack_type_ pack);
"""))
example(accepts = "packed_owners_in_sdk", path = "include/numkong/probe.hpp", text = source_file("include/numkong/probe.hpp", r"""/** A class dots_packed_matrix uses this view. */
struct matrix_view_t {};
"""))

def _sdk_dispatch_boundary(c):
    code = "\n".join(c.lines(view = "code"))
    if not code.strip():
        return []
    if ("namespace ashvardanian::numkong" in code or "#ifndef NUMKONG_" in code) and not re.search(r"#\s*if\s+(defined\(NUMKONG_HEADER_ONLY\)\s*&&\s*)?NUMKONG_HEADER_ONLY\s*#\s*error\b", code):
        return [c.deny(None, "%s must reject NUMKONG_HEADER_ONLY with #error." % c.path())]
    capabilities = "|".join(c.setting("generation_suffixes"))
    calls = re.findall(r"\bnk_\w+_(?:" + capabilities + r")\b", code)
    leaks = [name for name in calls if not re.match(r"nk_(count_devices|capabilities_(detected|enabled|compiled)|stream_(init|free)|allocator_init_(device|pinned|unified))_(cuda|rocm|metal)$", name)]
    if leaks:
        return [c.deny(leaks, "%s selects a kernel capability in the C++ SDK. Call the _best export:" % c.path())]
    depth = 0
    for line in code.splitlines():
        if not depth and not re.search(r"\b(class|struct)\s+\w+_packed_matrix\s*\{", line):
            continue
        if re.search(r"\bnk_\w+_best\b", line):
            return [c.deny(None, "%s dispatches from a pack owner. Select the dtype in a free SDK function." % c.path())]
        depth += line.count("{") - line.count("}")
    return []

check("sdk_dispatch_boundary", _sdk_dispatch_boundary, paths = ["cpp/numkong/*.hpp"], when = "always")
SDK_GUARD = """#if defined(NUMKONG_HEADER_ONLY) && NUMKONG_HEADER_ONLY
#error "Link the C++ SDK"
#endif
"""
example(rejects = "sdk_dispatch_boundary", path = "cpp/numkong/probe.hpp", text = source_file("cpp/numkong/probe.hpp", "namespace ashvardanian::numkong { struct probe_t {}; }\n"))
example(rejects = "sdk_dispatch_boundary", path = "cpp/numkong/probe.hpp", text = source_file("cpp/numkong/probe.hpp", SDK_GUARD + "auto kernel = &nk_dots_packed_f32_haswell;\n"))
example(rejects = "sdk_dispatch_boundary", path = "cpp/numkong/probe.hpp", text = source_file("cpp/numkong/probe.hpp", SDK_GUARD + """template <typename scalar_type_> class dots_packed_matrix {
    void shape() { nk_dots_packed_shape_f32_best(); }
};
"""))
example(accepts = "sdk_dispatch_boundary", path = "cpp/numkong/probe.hpp", text = source_file("cpp/numkong/probe.hpp", SDK_GUARD + """vector<byte_t> storage_;
template <typename scalar_type_> class dots_packed_matrix { void shape() { dots_packed_shape(); } };
auto kernel = &nk_dots_packed_f32_best;
auto mask = nk_cap_haswell_k;
auto devices = &nk_count_devices_cuda;
auto stream = &nk_stream_init_cuda;
auto policy = &nk_allocator_init_device_cuda;
"""))

check("call_chained_subscript", paths = CPP_SOURCES, unless = ["dereferenced"],
      patterns = {"chained": r"[A-Za-z0-9_>]\([^()]*\)\[", "dereferenced": r"\([*&][A-Za-z0-9_]*\)\["},
      message = "{path} subscripts a call result; write matrix[row, column] or results[index],\n" +
                "            never results.data()[index]:")
example(rejects = "call_chained_subscript", path = "include/numkong/probe.hpp", text = source_file("include/numkong/probe.hpp", r"""inline int probe(matrix_t matrix) { return matrix.row(0)[1]; }
"""))
example(accepts = "call_chained_subscript", path = "include/numkong/probe.hpp", text = source_file("include/numkong/probe.hpp", r"""inline int probe(matrix_t matrix, int *owner, int const(*rows)[4]) { return matrix(0, 1) + (*owner)[1] + rows[0][1]; }
"""))

check("binding_call_subscript", paths = BINDING_SOURCES + ["*.md"], exclude = ["test/*", "*test.*", "*_test.go", "python/*.c"], view = "raw",
      patterns = {"chained": r"[A-Za-z0-9_>\]]\(([^()]|\([^()]*\))*\)(\?|\.unwrap\(\))?\[($|[^\]^u]|u[^n])"},
      message = "{path} subscripts a call result; add an accessor taking the position, like distances[row, column],\n" +
                "            or name the result first:")
example(rejects = "binding_call_subscript", path = "python/numkong/probe.py",
        text = source_file("python/numkong/probe.py", "\ndef _nearest(pack, a):\n    return pack.dots(a)[0, 1]\n"))
example(accepts = "binding_call_subscript", path = "python/numkong/probe.py",
        text = source_file("python/numkong/probe.py", "\ndef _nearest(pack, a):\n    products = pack.dots(a)\n    return products[0, 1]\n"))
example(accepts = "binding_call_subscript", path = "README.md",
        text = source_file("README.md", "[Packs](python/README.md)[^1] name their sizes as `packed.shape`.\n"))

check("multi_argument_subscript", paths = ["test/*.hpp", "test/*.cu"],
      patterns = {"subscript": r"[A-Za-z0-9_\]]\[([^\]\[(),]|\([^()]*\)|\[[^\]\[]*\])*,"},
      message = "{path} subscripts with several arguments, which nvcc misreads; call matrix.operator[](row, column):")
example(rejects = "multi_argument_subscript", path = "test/probe.hpp", text = source_file("test/probe.hpp", r"""namespace @project_namespace@::test {
inline void probe(matrix_t scores) { scores[1, 2] = 0; }
} // namespace @project_namespace@::test
"""))
example(rejects = "multi_argument_subscript", path = "test/probe.cu", text = source_file("test/probe.cu", r"""inline void probe(matrix_t logits, int const *targets) { logits[0, (targets[0] + 1) % 3] = 0; }
"""))
example(accepts = "multi_argument_subscript", path = "test/probe.hpp", text = source_file("test/probe.hpp", r"""namespace @project_namespace@::test {
inline int probe(matrix_t scores, int const *row) {
    auto [found, status] = find(row[0], 1);
    auto both = [&, found](int at) { return scores.operator[](row[at], (at + 1) % 3); };
    return both(row[found]);
}
} // namespace @project_namespace@::test
"""))
example(accepts = "multi_argument_subscript", path = "test/probe.cpp", text = source_file("test/probe.cpp", r"""inline void probe(matrix_t scores) { scores[1, 2] = 0; }
"""))

_cast_chain = r"\(\s*([A-Za-z_][A-Za-z0-9_:]*(?:\s*\*)?)\s*\)\s*\(\s*\(\s*([A-Za-z_][A-Za-z0-9_:]*(?:\s*\*)?)\s*\)"

def _repeated_cast_chains(c):
    lines = c.lines(view = "code")
    chains = {}
    order = []
    blocks = [0]
    opened = 0
    for number in range(1, len(lines) + 1):
        segment = ""
        line = lines[number - 1] + "\n"
        for index in range(len(line)):
            character = line[index]
            if character in "{}\n":
                for outer, inner in re.findall(_cast_chain, segment):
                    key = "%d %s %s" % (blocks[-1], outer.replace(" ", ""), inner.replace(" ", ""))
                    if key not in chains:
                        chains[key] = []
                        order.append(key)
                    chains[key].append(number)
                segment = ""
                if character == "{":
                    opened += 1
                    blocks.append(opened)
                elif character == "}" and len(blocks) > 1:
                    blocks.pop()
            else:
                segment += character
    repeated = []
    for key in order:
        numbers = chains[key]
        if len(numbers) > 1 and any([c.is_added(number) for number in numbers]):
            repeated += [number for number in numbers if c.is_added(number) and number not in repeated]
    if repeated:
        return [c.deny(sorted(repeated), "%s repeats one nested cast chain like (T)((U)x * y) within a block; give each value\n" % c.path() +
                       "            one typed variable, or run the vector tail through partial loads, instead:")]
    return []

check("repeated_cast_chains", _repeated_cast_chains,
      paths = within(["c", "include", "cpp"], [".c", ".h", ".cpp", ".hpp", ".cu", ".cuh", ".hip", ".metal"]), when = "always")
example(rejects = "repeated_cast_chains", path = "c/numkong/probe.c", text = source_file("c/numkong/probe.c", r"""void probe(nk_i8_t const *a, nk_i8_t const *b, nk_size_t n, nk_u32_t *dot, nk_u32_t *a2) {
    for (nk_size_t i = 0; i != n; ++i) {
        *dot += (nk_u32_t)((nk_i32_t)a[i] * b[i]);
        *a2 += (nk_u32_t)((nk_i32_t)a[i] * a[i]);
    }
}
"""))
example(accepts = "repeated_cast_chains", path = "c/numkong/probe.c", text = source_file("c/numkong/probe.c", r"""void probe(nk_i8_t const *a, nk_i8_t const *b, nk_size_t n, nk_u32_t *dot, nk_u32_t *a2) {
    for (nk_size_t i = 0; i != n; ++i) {
        nk_i32_t const a_value = a[i], b_value = b[i];
        *dot += (nk_u32_t)(a_value * b_value), *a2 += (nk_u32_t)(a_value * a_value);
    }
}
"""))
example(accepts = "repeated_cast_chains", path = "c/numkong/probe.c", text = source_file("c/numkong/probe.c", r"""nk_u32_t probe(nk_i8_t const *a, nk_i8_t const *b) {
    if (a) { return (nk_u32_t)((nk_i32_t)a[0] * b[0]); }
    else { return (nk_u32_t)((nk_i32_t)a[1] * b[1]); }
}
"""))
example(accepts = "repeated_cast_chains", path = "c/numkong/probe.c",
        head = source_file("c/numkong/probe.c", "void probe(nk_i8_t const *a, nk_u32_t *dot, nk_u32_t *a2) {\n    *dot += (nk_u32_t)((nk_i32_t)a[0] * a[1]);\n    *a2 += (nk_u32_t)((nk_i32_t)a[0] * a[0]);\n}\n"),
        text = source_file("c/numkong/probe.c", "void probe(nk_i8_t const *a, nk_u32_t *dot, nk_u32_t *a2) {\n    *dot += (nk_u32_t)((nk_i32_t)a[0] * a[1]);\n    *a2 += (nk_u32_t)((nk_i32_t)a[0] * a[0]);\n    *dot += 1;\n}\n"))

check("call_value_unwrap", paths = CPP_SOURCES, patterns = {"unwrap": r"\)\.value\b([^(]|$)"},
      message = "{path} unwraps a call result with .value; bind it as auto [value, status] = call(...),\n" +
                "            and check the status:")
example(rejects = "call_value_unwrap", path = "include/numkong/probe.hpp", text = source_file("include/numkong/probe.hpp", r"""inline int probe(text_t text) { return parse(text).value; }
"""))
example(accepts = "call_value_unwrap", path = "include/numkong/probe.hpp", text = source_file("include/numkong/probe.hpp", r"""inline int probe(text_t text) { auto [value, status] = parse(text); static_assert(std::is_same_v<int, int> && std::is_integral<int>::value, "The parsed value stays an int, so callers read it as one"); return value; }
"""))

check("retired_dimension_vocabulary", paths = CPP_SOURCES,
      patterns = {"retired": r"(^|[^A-Za-z0-9_])(value_ref|value_cref|value_copy|sub_byte_ref|sub_byte_ref_t)([^A-Za-z0-9_]|$)|" +
                             r"::elements\(\)|static\s+constexpr\s+unsigned\s+elements\("},
      message = "{path} spells a retired name for one dimension; write dimension_ref, dimension_cref, dimension_copy,\n" +
                "            dimension_proxy or dimensions_per_value(), the words of types.hpp's terminology:")
example(rejects = "retired_dimension_vocabulary", path = "include/numkong/probe.hpp", text = source_file("include/numkong/probe.hpp", r"""template <typename packed_type_>
inline unsigned probe() { return packed_type_::elements(); }
"""))
example(accepts = "retired_dimension_vocabulary", path = "include/numkong/probe.hpp", text = source_file("include/numkong/probe.hpp", r"""template <typename packed_type_>
inline unsigned probe(scaled_view_t view) { return packed_type_::dimensions_per_value() + unsigned(view.elements().size()); }
"""))

check("expected_local_binding", paths = CPP_SOURCES, unless = ["statement"],
      patterns = {"binding": r"^\s*([A-Za-z_]+::)?expected<[^()]*>(\s+const)?\s+[A-Za-z_][A-Za-z0-9_]*\s*(=|\{)\s*[A-Za-z_]",
                  "statement": r"^\s*(return|using|typedef|template)\b"},
      message = "{path} declares an expected<…> local; bind it as auto [value, status] = call(...):")
example(rejects = "expected_local_binding", path = "include/numkong/probe.hpp", text = source_file("include/numkong/probe.hpp", r"""    util::expected<matrix_t> made = matrix_t::make(2, 3);
"""))
example(rejects = "expected_local_binding", path = "include/numkong/probe.hpp", text = source_file("include/numkong/probe.hpp", r"""    expected<refine_report_t> const healed = heal_(shard_plans_);
"""))
example(rejects = "expected_local_binding", path = "include/numkong/probe.hpp", text = source_file("include/numkong/probe.hpp", r"""    sz::expected<text_t> joined {text_t::make("a")};
"""))
example(accepts = "expected_local_binding", path = "include/numkong/probe.hpp", text = source_file("include/numkong/probe.hpp", r"""    auto [matrix, status] = matrix_t::make(2, 3);
"""))
example(accepts = "expected_local_binding", path = "include/numkong/probe.hpp", text = source_file("include/numkong/probe.hpp", r"""expected<index_t> make(config_t const &config) noexcept;
"""))
example(accepts = "expected_local_binding", path = "include/numkong/probe.hpp", text = source_file("include/numkong/probe.hpp", r"""    expected<cursor_t> cursor_init(std::span<key_t const> starts = {}) const noexcept;
"""))
example(accepts = "expected_local_binding", path = "include/numkong/probe.hpp", text = source_file("include/numkong/probe.hpp", r"""    expected<index_t> built {};
    expected<index_t> assigned = {};
"""))
example(accepts = "expected_local_binding", path = "include/numkong/probe.hpp", text = source_file("include/numkong/probe.hpp", r"""    expected<response_t> response {{}, status_t {status_code_t::would_block_k}};
"""))

KERNEL_CALL = r"\bnk_[a-z0-9_]+_(" + PUBLIC_KERNEL_GENERATIONS + r")\s*\("

def _kernels_call_no_public_kernels(c):
    calls = []
    for number, text in _hit_texts(c, "kernel", "added").items():
        if c.has("comment", number) or c.has("define", number):
            continue
        text = re.sub(r"^\s*NUMKONG_API[^(]*\(", "", text, 1)
        text = re.sub(r"(^|[^a-z0-9_])nk_[a-z0-9]+_(init|update|finalize)_[a-z0-9_]+\s*\(", r"\1", text)
        if re.search(KERNEL_CALL, text):
            calls.append("+" + text)
    if not calls:
        return []
    return [c.deny(calls, "%s calls a public kernel from a kernel header;\n" % c.path() +
                          "            call the helper it is built on, or add one named for what it computes:")]

check("kernels_call_no_public_kernels", _kernels_call_no_public_kernels, paths = KERNEL_HEADERS, view = "raw", unless = ["comment", "define"],
      patterns = {"kernel": KERNEL_CALL, "comment": r"^\s*(\*|/\*|//)", "define": r"^\s*#define\s"})
example(rejects = "kernels_call_no_public_kernels", path = "include/numkong/probe/haswell.h", text = _kernel_header("include/numkong/probe/haswell.h", r"""NUMKONG_API int nk_probe_haswell(int value) { return nk_probe_serial(value); }
"""))
example(accepts = "kernels_call_no_public_kernels", path = "include/numkong/probe/haswell.h", text = _kernel_header("include/numkong/probe/haswell.h", r"""NUMKONG_API int nk_probe_haswell(int value) {
    return nk_probe_serial_(value);
}
"""))
example(accepts = "kernels_call_no_public_kernels", path = "include/numkong/probe/haswell.h", text = _kernel_header("include/numkong/probe/haswell.h", r"""NUMKONG_API int nk_probe_haswell(int value) {
    return nk_dot_update_f32x4_serial(value);
}
"""))

RUNTIME_DTYPE = r"(^|[^A-Za-z0-9_])nk_dtype_t\s+(const\s+)?[A-Za-z_][A-Za-z0-9_]*\s*[,)]"

def _isa_kernels_avoid_copy_bytes(c):
    if _capability(c) == "serial":
        return []
    calls = ["+" + text for number, text in _hit_texts(c, "copy", "added").items() if not c.has("comment", number)]
    if not calls:
        return []
    return [c.deny(calls, "%s moves bytes with nk_copy_bytes_ in an ISA kernel;\n" % c.path() +
                          "            ISA kernels use their own masked or partial loads and stores, as the nk_partial_load_* and nk_partial_store_* helpers do:")]

check("isa_kernels_avoid_copy_bytes", _isa_kernels_avoid_copy_bytes, paths = ["include/numkong/*/*.h", "include/numkong/*/*.cuh", "include/numkong/*/*.metal"],
      view = "raw", unless = ["comment"], patterns = {"copy": r"\bnk_copy_bytes_\s*\(", "comment": r"^\s*(\*|/\*|//)"})
example(rejects = "isa_kernels_avoid_copy_bytes", path = "include/numkong/probe/haswell.h", text = _kernel_header("include/numkong/probe/haswell.h", r"""NUMKONG_INLINE void nk_probe_load_haswell_(nk_f32_t const *from, nk_size_t count, nk_b256_vec_t *tail) {
    nk_copy_bytes_(tail, from, count * sizeof(nk_f32_t));
}
"""))
example(accepts = "isa_kernels_avoid_copy_bytes", path = "include/numkong/probe/haswell.h", text = _kernel_header("include/numkong/probe/haswell.h", r"""NUMKONG_INLINE void nk_probe_load_haswell_(nk_f32_t const *from, nk_size_t count, nk_b256_vec_t *tail) {
    nk_partial_load_b32x8_haswell_(from, count, tail);
}
"""))
example(accepts = "isa_kernels_avoid_copy_bytes", path = "include/numkong/probe/serial.h", text = _kernel_header("include/numkong/probe/serial.h", r"""NUMKONG_INLINE void nk_probe_load_serial_(nk_f32_t const *from, nk_size_t count, nk_f32_t *to) {
    nk_copy_bytes_(to, from, count * sizeof(nk_f32_t));
}
"""))

def _runtime_dtype_signatures(lines, c):
    """Lists `[name, report]` per signature carrying a runtime `nk_dtype_t` parameter."""
    reports = []
    in_signature = False
    touched = False
    constexpr = False
    typed_line = 0
    typed_text = ""
    name = ""
    for number, text in enumerate(lines, 1):
        if not in_signature and re.search(SIGNATURE_OPENER, text):
            in_signature = True
            touched = False
            constexpr = False
            typed_line = 0
            name = ""
        if not in_signature:
            continue
        if c != None and c.is_added(number):
            touched = True
        if "NUMKONG_CONSTEXPR" in text:
            constexpr = True
        if name == "":
            found = _signature_name(text)
            if found != None:
                name = found[0]
        if not typed_line and re.search(RUNTIME_DTYPE, text):
            typed_line = number
            typed_text = text
        if re.search("[{;]", text):
            if (touched or c == None) and typed_line and not constexpr and not re.search(r"^nk_cast_[a-z0-9]+$", name):
                reports.append([name, "line %d: %s" % (typed_line, typed_text)])
            in_signature = False
    return reports

def _kernels_take_no_runtime_dtype(c):
    if not c.added() or not c.hit_lines("dtype"):
        return []
    runtime_dtypes = _signatures_new_since_head(c, _runtime_dtype_signatures)
    if not runtime_dtypes:
        return []
    return [c.deny(runtime_dtypes, "%s gives a kernel a runtime nk_dtype_t parameter;\n" % c.path() +
                                   "            kernels take typed function arguments, generated per dtype by a macro:")]

check("kernels_take_no_runtime_dtype", _kernels_take_no_runtime_dtype, paths = KERNEL_HEADERS, when = "always",
      patterns = {"dtype": RUNTIME_DTYPE})
example(rejects = "kernels_take_no_runtime_dtype", path = "include/numkong/probe/haswell.h", text = _kernel_header("include/numkong/probe/haswell.h", r"""NUMKONG_INLINE void nk_probe_haswell_(nk_size_t count,
                                      nk_dtype_t dtype, nk_size_t stride) {
    nk_probe_serial_(count, dtype, stride);
}
"""))
example(accepts = "kernels_take_no_runtime_dtype", path = "include/numkong/probe/haswell.h", text = _kernel_header("include/numkong/probe/haswell.h", r"""NUMKONG_CONSTEXPR nk_size_t nk_probe_size_haswell_(nk_dtype_t dtype) { return dtype == nk_f32_k ? 4 : 2; }

NUMKONG_INLINE void nk_probe_haswell_(nk_size_t count) {
    nk_dtype_t dtype = nk_f32_k;
    nk_probe_serial_(count, nk_probe_size_haswell_(dtype));
}
"""))
LEGACY_HASWELL = r"""NUMKONG_INLINE void nk_probe_haswell_(nk_dtype_t dtype, nk_size_t count) { nk_probe_serial_(dtype, count); }

typedef void (*nk_probe_load_haswell_t_)(void const *source);

NUMKONG_INLINE nk_f32_t nk_probe_scaled_haswell_(nk_f32_t value) {
    nk_f64_t wide = value;
    return (nk_f32_t)wide;
}
"""
example(accepts = "kernels_take_no_runtime_dtype", path = "include/numkong/probe/haswell.h",
        head = _kernel_header("include/numkong/probe/haswell.h", LEGACY_HASWELL),
        text = _kernel_header("include/numkong/probe/haswell.h", LEGACY_HASWELL).replace("#endif // NUMKONG_TARGET_HASWELL\n",
            "NUMKONG_INLINE nk_f32_t nk_probe_scaled_next_haswell_(nk_f32_t value) {\n    return value;\n}\n\n#endif // NUMKONG_TARGET_HASWELL\n"))

def _kernel_pointer_types(t):
    """The `nk_*_t` function pointer types the staged kernel headers declare."""
    pointer_types = {}
    pattern = r"typedef[^;]*\(\*\s*nk_[a-z0-9_]+_t_?\s*\)"
    for found in t.grep("index", pattern, KERNEL_HEADERS):
        for match in re.finditer(pattern, found[2]):
            pointer_types[re.sub(r"\s*\)$", "", re.sub(r".*\(\*\s*", "", match.group(0), 1), 1)] = True
    return pointer_types

fact("kernel_pointer_types", _kernel_pointer_types)

def _kernels_store_no_function_pointers(c):
    stored = []
    struct_depth = 0
    for number, text in enumerate(c.lines(view = "code"), 1):
        if struct_depth == 0 and c.is_added(number) and re.search(r"^\s*typedef[^;]*\(\*", text) and re.search(NAMED_FUNCTION_POINTER, text):
            stored.append("line %d: %s" % (number, text))
            continue
        if struct_depth == 0 and re.search(r"^\s*(typedef\s+)?(struct|union)(\s+[A-Za-z_][A-Za-z0-9_]*)?\s*\{\s*$", text):
            struct_depth = 1
            continue
        if struct_depth > 0:
            struct_depth += text.count("{") - text.count("}")
            if struct_depth <= 0:
                struct_depth = 0
                continue
            if c.is_added(number) and re.search(NAMED_FUNCTION_POINTER, text):
                stored.append("line %d: %s" % (number, text))
    pointer_types = c.fact("kernel_pointer_types")

    def listing(lines, context):
        reports = []
        in_signature = False
        touched = False
        pointer_line = 0
        pointer_text = ""
        name = ""
        opened = False
        for number, text in enumerate(lines, 1):
            if not in_signature and re.search(SIGNATURE_OPENER, text):
                in_signature = True
                touched = False
                pointer_line = 0
                name = ""
                opened = False
            if not in_signature:
                continue
            if context != None and context.is_added(number):
                touched = True
            line = re.sub(r"__launch_bounds__\s*\([^)]*\)", "", text)
            if name == "":
                found = _signature_name(text)
                if found != None:
                    name = found[0]
                    line = found[1]
                    opened = True
            if opened and not pointer_line:
                if re.search(NAMED_FUNCTION_POINTER, line):
                    pointer_line = number
                for _ in range(len(line)):
                    if pointer_line:
                        break
                    match = re.search("nk_[a-z0-9_]+_t_?", line)
                    if match == None:
                        break
                    if match.group(0) in pointer_types:
                        pointer_line = number
                    line = line[match.end():]
                if pointer_line:
                    pointer_text = text
            if re.search("[{;]", text):
                if (touched or context == None) and pointer_line:
                    reports.append([name, "line %d: %s" % (pointer_line, pointer_text)])
                in_signature = False
        return reports

    taken = _signatures_new_since_head(c, listing)
    verdicts = []
    if stored:
        verdicts.append(c.deny(stored, "%s stores a function pointer in a kernel header;\n" % c.path() +
                                       "            write the body per dtype and call its helpers directly:"))
    if taken:
        verdicts.append(c.deny(taken, "%s takes a function pointer in a kernel header;\n" % c.path() +
                                      "            write the body per dtype and call its helpers directly:"))
    return verdicts

check("kernels_store_no_function_pointers", _kernels_store_no_function_pointers, paths = KERNEL_HEADERS)
example(rejects = "kernels_store_no_function_pointers", path = "include/numkong/probe/haswell.h", text = _kernel_header("include/numkong/probe/haswell.h", r"""typedef void (*nk_probe_load_haswell_t_)(void const *source, nk_size_t count);
"""))
example(rejects = "kernels_store_no_function_pointers", path = "include/numkong/probe/haswell.h", text = _kernel_header("include/numkong/probe/haswell.h", r"""typedef struct {
    void (*load)(void const *source, nk_size_t count);
} nk_probe_haswell_t_;
"""))
example(rejects = "kernels_store_no_function_pointers", path = "include/numkong/probe/haswell.h", text = _kernel_header("include/numkong/probe/haswell.h", r"""NUMKONG_INLINE void nk_probe_haswell_(void (*load)(void const *source), void const *source) { load(source); }
"""))

def _helpers_end_in_capability(c):
    capability = _capability(c)
    ending = "_(" + capability + "|##isa_suffix##|##capability##|##vendor##)_((kernel|streaming)_)?$"
    shared = "nk_(" + "|".join([
        "(dots|maxsim|attention)_packed_(shape|validate)",
        "(maxsim|attention)_packed_by",
        "attention_(pack_validate|append_validate|pack_bound|pack_directory|pack_directory_size)",
        "attention_packed_(payload_offsets|key_offsets|key_lengths)",
        "attention_plane_exponent_ue8m0",
        "chamfers_workspace_validate_(f16|f32|f64|##input_type##)",
        "(shapes_points_in_range|rmsds_points_fit)_(u32|u64|##count_type##)",
        "shapes_pack_fits_f16",
        "superposition_shape_valid",
    ]) + ")_"
    named = []
    redundant = []
    for hit in c.hits("definition"):
        match = re.search(r"nk_[a-z0-9_#]+_\s*\(", hit.text)
        name = re.sub(r"\s*\($", "", match.group(0), 1) if match != None else ""
        if _file_name(c) == "serial.h" and re.fullmatch(shared + "(serial_)?", name):
            if name.endswith("_serial_"):
                redundant.append("line %d: %s" % (hit.line, name))
        elif name != "" and not re.search(ending, name):
            named.append([hit.line, name])
    verdicts = []
    if redundant:
        verdicts.append(c.deny(redundant, "%s gives a shared validator or layout helper a redundant _serial_ suffix:" % c.path()))
    if not named:
        return verdicts
    seen = {}
    for line in c.lines(rev = "head"):
        for match in re.finditer(r"\bnk_[a-z0-9_#]+_\(", line):
            seen[match.group(0)[:-1]] = True
    misnamed = ["line %d: %s" % (number, name) for number, name in named if not name in seen]
    if misnamed:
        verdicts.append(c.deny(misnamed, "%s defines a helper whose name does not end in its capability, %s;\n" % (c.path(), capability) +
                                        "            name it nk_<operation>_<dtype>_%s_, a role like kernel_ or streaming_ after it at most:" % capability))
    return verdicts

check("helpers_end_in_capability", _helpers_end_in_capability, paths = KERNEL_HEADERS,
      patterns = {"definition": r"^\s*(static\s+)?(NUMKONG_INLINE|NUMKONG_OUTLINED|NUMKONG_DEVICE|NUMKONG_CONSTEXPR|__global__)"})

example(accepts = "helpers_end_in_capability", path = "include/numkong/probe/serial.h", text = _kernel_header("include/numkong/probe/serial.h", r"""NUMKONG_INLINE int nk_maxsim_packed_by_(void) { return 1; }
NUMKONG_INLINE int nk_alignments_validate_serial_(void) { return 1; }
"""))
example(rejects = "helpers_end_in_capability", path = "include/numkong/probe/serial.h", text = _kernel_header("include/numkong/probe/serial.h", r"""NUMKONG_INLINE int nk_attention_pack_validate_serial_(void) { return 1; }
"""))
example(accepts = "helpers_end_in_capability", path = "include/numkong/probe/simt.cuh", text = _kernel_header("include/numkong/probe/simt.cuh", r"""#define nk_define_shapes_pack_simt_(input_type, vendor) \
    NUMKONG_DEVICE int nk_shapes_warp_sum_##input_type##_##vendor##_(void) { return 1; }
"""))
example(rejects = "helpers_end_in_capability", path = "include/numkong/probe/serial.h", also = ["codegen_macros_make_one_function"],
        text = _kernel_header("include/numkong/probe/serial.h", r"""#define nk_define_shapes_sizes_(input_type, math_type, state_type, count_type) \
    NUMKONG_INLINE int nk_chamfers_workspace_validate_##input_type##_serial_(void) { return 1; }
"""))
example(rejects = "helpers_end_in_capability", path = "include/numkong/probe/sme.h", text = _kernel_header("include/numkong/probe/sme.h", r"""NUMKONG_INLINE int nk_dots_packed_validate_(void) { return 1; }
"""))

MACRO_BACKENDS = "simt|cuda|rocm|metal|blackwell"
ENTRY_MACRO = "nk_define_[a-z0-9_]+_entries_((" + MACRO_BACKENDS + ")_)?"

def _macro_functions(body):
    """Each function a macro body defines, as `[name, header]` with every parenthesized list as one `@`."""
    functions = []
    depth = 0
    start = 0
    for mark in re.finditer("[{};]", body):
        if mark.group(0) == "{":
            if depth == 0:
                header = body[start:mark.start()]
                for _ in range(header.count("(")):
                    header = re.sub(r"\([^()]*\)", "@", header)
                named = re.search(r"[A-Za-z0-9_@>#][\s*&]+([A-Za-z_][A-Za-z0-9_#]*)\s*@[^@=]*$", header)
                if named and not named.group(1) in ["if", "for", "while", "switch", "constexpr"]:
                    functions.append([named.group(1), header])
            depth += 1
        elif mark.group(0) == "}":
            depth -= 1
        if depth == 0:
            start = mark.end()
    return functions

MACRO_DEFINITION = r"^\s*#\s*define\s+nk_define_[a-z0-9_]*\("

def _macro_last_line(lines, first):
    for last in range(first, len(lines)):
        if not re.search(r"\\\s*$", lines[last - 1]):
            return last
    return len(lines)

def _macro_measured(lines, first):
    """What the `nk_define_*` macro at a line makes and pastes, each pasted name counted once."""
    macro = blank(blank(lines[first - 1:_macro_last_line(lines, first)], "comments"), "literals")
    text = " ".join([re.sub(r"\\\s*$", "", line, 1).strip() for line in macro])
    body = re.sub(r"\s*##\s*", "##", text[text.find(")") + 1:])
    parameters = [name.strip() for name in text[text.find("(") + 1:text.find(")")].split(",")]
    made = _macro_functions(body)
    # Metal's shaders have no public functions beside the `kernel` ones their hosts launch by name.
    public = [name for name, header in made if re.search(r"\b(NUMKONG_(API|PUBLIC)|kernel)\b", header)]
    stamped = re.findall(r"\bnk_define_[a-z0-9_]*", body)
    entries = [name for name in stamped if re.fullmatch(ENTRY_MACRO, name)]
    kernels = [name + suffix for name in public for suffix in ["_kernel_", "##_kernel_"]]
    # An entry macro may define only its public functions' kernels, and paste beside them only names that vary by vendor.
    hidden = {name: True for name, header in made if not name in public and not (name in kernels and "__global__" in header)}
    hidden.update({name: True for name in stamped if not name in entries})
    for call in re.finditer(r"([A-Za-z0-9_]*##[A-Za-z0-9_#]*_)\b(\s*\()?", body):
        name = call.group(1)
        varying = [part for part in name.split("##") if part in parameters and part != "vendor"]
        if (call.group(2) or name.endswith("_kernel_")) and varying and not name in public + kernels:
            hidden[name] = True
    functions = len(made) + len(stamped)
    return {
        "name": re.search("nk_define_[a-z0-9_]*", text).group(0),
        "vendor": "vendor" in parameters,
        "hidden_names": ", ".join(hidden.keys()),
        "hidden": len(hidden),
        "functions": functions,
        "mixed": min(len(public) + len(entries), functions - len(public) - len(entries)),
        "pasted": len({name: True for name in re.findall("[A-Za-z0-9_]*##[A-Za-z0-9_#]*", body)}),
    }

UNWRITTEN_MACRO = {"hidden": 0, "functions": 1, "mixed": 0, "pasted": 0}

# The macros renamed to the grammar, old name first, so each keeps what it made at HEAD.
MACROS_RENAMED = {
    "nk_define_cond_swap_": "nk_define_alignments_swaps_",
    "nk_define_conditional_negating_swap_": "nk_define_alignments_swaps_",
    "nk_define_sum_two_products_": "nk_define_alignments_sum_two_products_",
    "nk_define_jacobi_": "nk_define_alignments_jacobi_",
    "nk_define_quaternion_to_mat3x3_": "nk_define_alignments_quaternion_to_mat3x3_",
    "nk_define_qr_givens_quaternion_": "nk_define_alignments_qr_givens_quaternion_",
    "nk_define_sort_singular_values_": "nk_define_alignments_sort_singular_values_",
    "nk_define_qr_orthogonal_factor_": "nk_define_alignments_qr_orthogonal_factor_",
    "nk_define_svd3x3_": "nk_define_alignments_svd3x3_",
    "nk_define_det3x3_": "nk_define_alignments_det3x3_",
    "nk_define_attention_packed_simt_": "nk_define_attention_packed_entries_simt_",
    "nk_define_attention_tma_blackwell_": "nk_define_attention_tma_entries_blackwell_",
    "nk_define_mahalanobis_": "nk_define_curved_mahalanobis_entries_",
    "nk_define_dot_serial_": "nk_define_dot_entries_",
    "nk_define_vdot_complex_": "nk_define_dot_vdot_complex_",
    "nk_define_lane_sumsq_metal_": "nk_define_dots_sumsq_lane_metal_",
    "nk_define_cross_pack_rows_metal_": "nk_define_dots_pack_rows_metal_",
    "nk_define_cross_tile_metal_": "nk_define_dots_tile_metal_",
    "nk_define_each_sum_": "nk_define_each_add_entries_",
    "nk_define_each_sum_simt_": "nk_define_each_add_entries_simt_",
    "nk_define_each_sum_saturating_simt_": "nk_define_each_add_saturating_entries_simt_",
    "nk_define_each_scale_simt_": "nk_define_each_scale_entries_simt_",
    "nk_define_each_blend_simt_": "nk_define_each_blend_entries_simt_",
    "nk_define_each_fma_simt_": "nk_define_each_fma_entries_simt_",
    "nk_define_each_complex_simt_": "nk_define_each_complex_entries_simt_",
    "nk_define_each_rmscast_block_scaled_": "nk_define_each_rmscast_block_scaled_entries_",
    "nk_define_each_rmscast_block_scaled_kernel_simt_": "nk_define_each_rmscast_block_scaled_entries_simt_",
    "nk_define_reduce_minmax_simt_": "nk_define_reduce_minmax_entries_simt_",
    "nk_define_shapes_": "nk_define_shapes_entries_",
    "nk_define_sparse_intersect_helpers_": "nk_define_sparse_intersect_",
    "nk_define_sparse_intersect_": "nk_define_sparse_intersect_entries_",
    "nk_define_sparse_dot_helpers_": "nk_define_sparse_dot_",
    "nk_define_sparse_dot_": "nk_define_sparse_dot_entries_",
    "nk_define_sqeuclidean_": "nk_define_spatial_sqeuclidean_",
    "nk_define_sqeuclidean_serial_": "nk_define_spatial_sqeuclidean_entries_",
    "nk_define_euclidean_": "nk_define_spatial_euclidean_entries_",
}

def _macros_in_head(t):
    """The most each `nk_define_*` macro makes and pastes at HEAD, by its name there and by the name it took since,
    where macros merged into one add up."""
    macros = {}
    for path, first, _ in t.grep("head", MACRO_DEFINITION, ["include/*"]):
        macro = _macro_measured(_split_lines(t.read("head", path)), first)
        most = macros.get(macro["name"], UNWRITTEN_MACRO)
        macros[macro["name"]] = {measure: max(most[measure], macro[measure]) for measure in UNWRITTEN_MACRO}
    renamed = {}
    for old, new in MACROS_RENAMED.items():
        merged = renamed.get(new, {measure: 0 for measure in UNWRITTEN_MACRO})
        renamed[new] = {measure: merged[measure] + macros.get(old, UNWRITTEN_MACRO)[measure] for measure in UNWRITTEN_MACRO}
    for new, merged in renamed.items():
        most = macros.get(new, UNWRITTEN_MACRO)
        macros[new] = {measure: max(most[measure], merged[measure]) for measure in UNWRITTEN_MACRO}
    return macros

fact("macros_in_head", _macros_in_head)

def _macro_faults(macro, generator, allowed):
    """How a macro breaks its rule by more than `allowed`, the measures of its definition at HEAD."""
    if re.fullmatch(ENTRY_MACRO, macro["name"]):
        return ["makes or pastes private functions: " + macro["hidden_names"]] if macro["hidden"] > allowed["hidden"] else []
    faults = ["mixes private and public functions"] if macro["mixed"] and not allowed["mixed"] else []
    if not generator and macro["pasted"] > allowed["pasted"]:
        faults.append("pastes %d names with ##" % macro["pasted"])
    if not generator and macro["functions"] > allowed["functions"]:
        faults.append("makes %d functions" % macro["functions"])
    return faults

def _codegen_macros_make_one_function(c):
    if not c.added() or not c.hit_lines("define"):
        return []
    hidden = []
    for first in c.hit_lines("define"):
        if not any([c.is_added(number) for number in range(first, _macro_last_line(c.lines(), first) + 1)]):
            continue
        macro = _macro_measured(c.lines(), first)
        generator = macro["vendor"] and c.path().endswith("/simt.cuh")
        faults = _macro_faults(macro, generator, UNWRITTEN_MACRO)
        if faults:
            faults = _macro_faults(macro, generator, c.fact("macros_in_head").get(macro["name"], UNWRITTEN_MACRO))
        hidden.extend(["line %d: %s %s" % (first, macro["name"], fault) for fault in faults])
    if not hidden:
        return []
    return [c.deny(hidden, "%s defines a macro that hides which functions it makes, or more than it did at HEAD;\n" % c.path() +
                           "            a private macro takes its one function's full name first, then every function it calls,\n" +
                           "            and only a macro that says entries pastes names,\n" +
                           "            of public functions, of each one's __global__ kernel, and of helpers that vary only by `vendor`,\n" +
                           "            or a generator over `vendor` in a simt.cuh, which never mixes private and public ones:")]

check("codegen_macros_make_one_function", _codegen_macros_make_one_function, paths = within(["include"], C_SOURCES),
      when = "always", patterns = {"define": MACRO_DEFINITION})

ANY_MACRO_NAME = {"codegen_macro_prefix": ""}
example(accepts = "codegen_macros_make_one_function", path = "include/numkong/probe/serial.h", settings = ANY_MACRO_NAME,
        text = _kernel_header("include/numkong/probe/serial.h", r"""#define nk_define_probe_(probe_fn, input_type, load_fn) \
    NUMKONG_INLINE int probe_fn(input_type const *values, int count) { \
        /* Loads '{' too */ \
        for (int i = 0; i < count; ++i) { load_fn(values + i, "{"); } \
        return count; \
    }
"""))
example(accepts = "codegen_macros_make_one_function", path = "include/numkong/probe/serial.h", settings = ANY_MACRO_NAME,
        text = _kernel_header("include/numkong/probe/serial.h", r"""#define nk_define_probe_entries_(dtype, isa, probe_fn) \
    NUMKONG_API int nk_probe_##dtype##_##isa(nk_##dtype##_t const *values, int count) { return probe_fn(values, count); } \
    NUMKONG_API int nk_probe_size_##dtype##_##isa(int count) { return count * sizeof(nk_##dtype##_t); }
"""))
example(rejects = "codegen_macros_make_one_function", path = "include/numkong/probe/serial.h", settings = ANY_MACRO_NAME,
        text = _kernel_header("include/numkong/probe/serial.h", r"""#define nk_define_probe_(dtype) \
    NUMKONG_INLINE int nk_probe_##dtype##_serial_(void) { return 1; }
"""))
example(rejects = "codegen_macros_make_one_function", path = "include/numkong/probe/serial.h", settings = ANY_MACRO_NAME,
        text = _kernel_header("include/numkong/probe/serial.h", r"""#define nk_define_probe_(probe_fn, dtype) \
    NUMKONG_INLINE int probe_fn(nk_##dtype##_t const *values) { return values != 0; }
"""))
example(rejects = "codegen_macros_make_one_function", path = "include/numkong/probe/simt.cuh", settings = ANY_MACRO_NAME,
        text = _kernel_header("include/numkong/probe/simt.cuh", r"""#define nk_define_probe_(probe_fn, kernel_fn) \
    NUMKONG_DEVICE int probe_fn(void) { return 1; } \
    /* Launches one probe, \
       on every thread. */ \
    static __global__ void __launch_bounds__(nk_probe_threads_k, 1) kernel_fn(void) { probe_fn(); }
"""))
example(rejects = "codegen_macros_make_one_function", path = "include/numkong/probe/serial.h", settings = ANY_MACRO_NAME,
        text = _kernel_header("include/numkong/probe/serial.h", r"""#define nk_define_probe_entries_(dtype) \
    NUMKONG_INLINE int nk_probe_##dtype##_serial_(void) { return 1; } \
    NUMKONG_API int nk_probe_##dtype##_serial(void) { return nk_probe_##dtype##_serial_(); }
"""))
example(accepts = "codegen_macros_make_one_function", path = "include/numkong/probe/simt.cuh", settings = ANY_MACRO_NAME,
        text = _kernel_header("include/numkong/probe/simt.cuh", r"""#define nk_define_probe_simt_(math_type, vendor) \
    NUMKONG_DEVICE void nk_probe_wait_##math_type##_##vendor##_(void) { nk_warp_sync_##vendor##_(); } \
    NUMKONG_DEVICE void nk_probe_##math_type##_##vendor##_(void) { nk_probe_wait_##math_type##_##vendor##_(); }
"""))
example(rejects = "codegen_macros_make_one_function", path = "include/numkong/probe/simt.cuh", settings = ANY_MACRO_NAME,
        also = ["codegen_macros_follow_the_grammar"],
        text = _kernel_header("include/numkong/probe/simt.cuh", r"""#define nk_define_probe_simt_(vendor) \
    NUMKONG_DEVICE void nk_probe_wait_##vendor##_(void) { nk_warp_sync_##vendor##_(); } \
    NUMKONG_API void nk_probe_##vendor(void) { nk_probe_launch_##vendor##_(); }
"""))
example(accepts = "codegen_macros_make_one_function", path = "include/numkong/probe/cuda.cuh", settings = ANY_MACRO_NAME,
        text = _kernel_header("include/numkong/probe/cuda.cuh", r"""#if NUMKONG_ARCH_CUDA_

#define nk_define_probe_entries_cuda_(dtype, capability, vendor, tile_fn) \
    static __global__ void __launch_bounds__(nk_probe_threads_k, 1) nk_probe_packed_##dtype##_##capability##_kernel_(int rows) { tile_fn(rows); } \
    NUMKONG_API int nk_probe_packed_##dtype##_##capability(int rows) { \
        return nk_probe_launch_##vendor##_((void const *)nk_probe_packed_##dtype##_##capability##_kernel_, rows); \
    } \
    nk_define_probe_sizes_entries_(dtype, capability)

#endif // NUMKONG_ARCH_CUDA_
"""))
example(rejects = "codegen_macros_make_one_function", path = "include/numkong/probe/cuda.cuh", settings = ANY_MACRO_NAME,
        text = _kernel_header("include/numkong/probe/cuda.cuh", r"""#if NUMKONG_ARCH_CUDA_

#define nk_define_probe_entries_cuda_(dtype, capability, vendor) \
    NUMKONG_API int nk_probe_packed_##dtype##_##capability(int rows) { return nk_probe_launch_##capability##_(rows); }

#endif // NUMKONG_ARCH_CUDA_
"""))
example(rejects = "codegen_macros_make_one_function", path = "include/numkong/probe/cuda.cuh", settings = ANY_MACRO_NAME,
        text = _kernel_header("include/numkong/probe/cuda.cuh", r"""#if NUMKONG_ARCH_CUDA_

#define nk_define_probe_entries_cuda_(dtype, capability, join_fn) \
    static __global__ void __launch_bounds__(nk_probe_threads_k, 1) nk_probe_join_##dtype##_##capability##_kernel_(int rows) { join_fn(rows); } \
    NUMKONG_API int nk_probe_packed_##dtype##_##capability(int rows) { return rows; }

#endif // NUMKONG_ARCH_CUDA_
"""))
PASTING_MACRO = r"""#define nk_define_probe_(dtype) \
    NUMKONG_INLINE int nk_probe_##dtype##_serial_(void) { return 1; }

"""
example(accepts = "codegen_macros_make_one_function", path = "include/numkong/probe/serial.h", settings = ANY_MACRO_NAME,
        head = _kernel_header("include/numkong/probe/serial.h", PASTING_MACRO),
        text = _kernel_header("include/numkong/probe/serial.h", PASTING_MACRO + "NUMKONG_INLINE int nk_probe_next_serial_(void) { return 2; }\n"))

UNREAD_PARAMETER_MACRO = r"""#define nk_define_probe_entries_(dtype, unread) \
    NUMKONG_INLINE int nk_probe_##dtype##_serial_(void) { return 1; } \
    NUMKONG_API int nk_probe_##dtype##_serial(void) { return nk_probe_##dtype##_serial_(); }
"""
example(accepts = "codegen_macros_make_one_function", path = "include/numkong/probe/serial.h", settings = ANY_MACRO_NAME,
        head = {"include/numkong/moved/serial.h": _kernel_header("include/numkong/moved/serial.h", UNREAD_PARAMETER_MACRO)},
        text = _kernel_header("include/numkong/probe/serial.h", UNREAD_PARAMETER_MACRO.replace(", unread", "")))
example(rejects = "codegen_macros_make_one_function", path = "include/numkong/probe/serial.h", settings = ANY_MACRO_NAME,
        head = _kernel_header("include/numkong/probe/serial.h", UNREAD_PARAMETER_MACRO),
        text = _kernel_header("include/numkong/probe/serial.h", UNREAD_PARAMETER_MACRO.replace("{ return 1; }", "{ return nk_probe_step_##dtype##_serial_(); }")))

SWAP_MACROS = r"""#define nk_define_cond_swap_(type) \
    NUMKONG_INLINE void nk_##type##_cond_swap_serial_(nk_##type##_t *a, nk_##type##_t *b) { *a = *b; }
#define nk_define_conditional_negating_swap_(type) \
    NUMKONG_INLINE void nk_##type##_conditional_negating_swap_serial_(nk_##type##_t *a, nk_##type##_t *b) { *a = -*b; }
"""
MERGED_SWAPS = r"""#define nk_define_alignments_swaps_(type) \
    NUMKONG_INLINE void nk_##type##_cond_swap_serial_(nk_##type##_t *a, nk_##type##_t *b) { *a = *b; } \
    NUMKONG_INLINE void nk_##type##_conditional_negating_swap_serial_(nk_##type##_t *a, nk_##type##_t *b) { *a = -*b; }
"""
example(accepts = "codegen_macros_make_one_function", path = "include/numkong/probe/serial.h", settings = ANY_MACRO_NAME,
        head = _kernel_header("include/numkong/probe/serial.h", SWAP_MACROS),
        text = _kernel_header("include/numkong/probe/serial.h", MERGED_SWAPS))
example(rejects = "codegen_macros_make_one_function", path = "include/numkong/probe/serial.h", settings = ANY_MACRO_NAME,
        head = _kernel_header("include/numkong/probe/serial.h", SWAP_MACROS),
        text = _kernel_header("include/numkong/probe/serial.h", MERGED_SWAPS.rstrip("\n") + " \\\n" +
            "    NUMKONG_INLINE void nk_##type##_rotate_serial_(nk_##type##_t *a, nk_##type##_t *b) { *a = *b; }\n"))

def _codegen_macros_follow_the_grammar(c):
    if not c.added():
        return []
    code = c.lines(view = "code")
    misnamed = []
    for first in c.hit_lines("define"):
        last = _macro_last_line(c.lines(), first)
        if not any([c.is_added(number) for number in range(first, last + 1)]):
            continue
        text = " ".join(code[first - 1:last])
        name = re.search("nk_define_[a-z0-9_]*", text).group(0)
        exported = re.search(r"\bNUMKONG_(API|PUBLIC)\b|\bnk_define_[a-z0-9_]*_entries_", text[text.find(")") + 1:]) != None
        if re.search("_(" + MACRO_BACKENDS + ")_[a-z0-9]", name):
            misnamed.append("line %d: %s names its backend before its last word" % (first, name))
        elif "_entries_" in name and not re.fullmatch(ENTRY_MACRO, name):
            misnamed.append("line %d: %s follows entries with a word that is no backend" % (first, name))
        elif exported and not "_entries_" in name:
            misnamed.append("line %d: %s makes a public function without saying entries" % (first, name))
    if not misnamed:
        return []
    return [c.deny(misnamed, "%s names a macro outside nk_define_<family>[_<role>][_<variant>][_entries][_<backend>]_;\n" % c.path() +
                             "            the backend, one of simt, cuda, rocm, metal and blackwell, comes last, and only it follows entries:")]

check("codegen_macros_follow_the_grammar", _codegen_macros_follow_the_grammar, paths = within(["include"], C_SOURCES),
      when = "always", patterns = {"define": MACRO_DEFINITION})
example(rejects = "codegen_macros_follow_the_grammar", path = "include/numkong/probe/serial.h", settings = ANY_MACRO_NAME,
        text = _kernel_header("include/numkong/probe/serial.h", r"""#define nk_define_probe_(probe_fn) \
    NUMKONG_API int probe_fn(int value) { return value; }
"""))
example(rejects = "codegen_macros_follow_the_grammar", path = "include/numkong/probe/simt.cuh", settings = ANY_MACRO_NAME,
        text = _kernel_header("include/numkong/probe/simt.cuh", r"""#define nk_define_probe_simt_tile_(tile_fn) \
    NUMKONG_DEVICE int tile_fn(void) { return 1; }
"""))
example(rejects = "codegen_macros_follow_the_grammar", path = "include/numkong/probe/serial.h", settings = ANY_MACRO_NAME,
        text = _kernel_header("include/numkong/probe/serial.h", r"""#define nk_define_probe_entries_tma_(probe_fn) \
    NUMKONG_API int probe_fn(int value) { return value; }
"""))
example(rejects = "codegen_macros_follow_the_grammar", path = "include/numkong/probe/simt.cuh", settings = ANY_MACRO_NAME,
        text = _kernel_header("include/numkong/probe/simt.cuh", r"""#define nk_define_probe_tma_blackwell_(dtype) nk_define_probe_entries_simt_(dtype, blackwell)
"""))
example(accepts = "codegen_macros_follow_the_grammar", path = "include/numkong/probe/simt.cuh", settings = ANY_MACRO_NAME,
        text = _kernel_header("include/numkong/probe/simt.cuh", r"""#define nk_define_probe_tma_entries_blackwell_(dtype) nk_define_probe_entries_simt_(dtype, blackwell)
#define nk_define_probe_tile_block_scaled_simt_(tile_fn) \
    NUMKONG_DEVICE int tile_fn(void) { return 1; }
"""))
example(accepts = "codegen_macros_follow_the_grammar", path = "include/numkong/probe/metal.metal", settings = ANY_MACRO_NAME,
        text = source_file("include/numkong/probe/metal.metal", r"""#define nk_define_probe_tile_metal_(tile_fn) \
    kernel void tile_fn(device float *values) { values[0] = 1; }
"""))

def _names_in_head(t):
    """Every `nk_*` name of HEAD's C sources, so a check judges only the names a change introduces."""
    names = {}
    for path in t.files("head", within(["c", "include", "src"], C_SOURCES)):
        for name in re.findall(r"\bnk_[a-z0-9_]+", t.read("head", path) or ""):
            names[name] = True
    return names

fact("names_in_head", _names_in_head)

def _names_introduced(c, names):
    """Each name of the `[line, name]` pairs that HEAD never spells, as evidence at its first line."""
    first = {}
    for line, name in names:
        if not name in first and not name in c.fact("names_in_head"):
            first[name] = "line %d: %s" % (line, name)
    return list(first.values())

HELPER_DTYPE_WORD = "(b?fp?[0-9]+|[iub][0-9]+|u?e[0-9]m[0-9]|nvfp4|mxint8|mxfp[0-9](e[0-9]m[0-9])?)(c|x|m[1248]|(x[0-9]+)+)?"

def _role_follows_dtype(name, suffixes):
    """Whether a helper names its role after its dtype; one that opens with a dtype has no family, and a conversion no role."""
    words = name[:-1].split("_")[1:]
    dtypes = [index for index, word in enumerate(words) if re.fullmatch(HELPER_DTYPE_WORD, word)]
    if not dtypes or dtypes[0] == 0:
        return False
    following = [word for word in words[dtypes[0] + 1:] if not re.fullmatch(HELPER_DTYPE_WORD, word)]
    if any([word in ["to", "as", "from", "through"] for word in following]):
        return False
    return any([not word in suffixes for word in following])

def _helpers_name_role_before_dtype(c):
    suffixes = c.setting("generation_suffixes") + ["simt", "kernel", "streaming", "t"]
    names = [[hit.line, hit.text[hit.start:hit.end]] for hit in c.hits("helper")]
    reversed_names = _names_introduced(c, [pair for pair in names if _role_follows_dtype(pair[1], suffixes)])
    if not reversed_names:
        return []
    return [c.deny(reversed_names, "%s names a helper's dtype before its role;\n" % c.path() +
                                   "            name it nk_<family>_<role>_<dtype>_<capability>_, like nk_dots_tile_bf16_haswell_:")]

check("helpers_name_role_before_dtype", _helpers_name_role_before_dtype, paths = within(["c", "include", "src"], C_SOURCES),
      patterns = {"helper": r"\bnk_[a-z0-9_]+_\b"})
example(rejects = "helpers_name_role_before_dtype", path = "include/numkong/probe/haswell.h", text = _kernel_header("include/numkong/probe/haswell.h", r"""NUMKONG_INLINE int nk_probe_bf16x16_update_haswell_(void) { return 1; }
"""))
example(rejects = "helpers_name_role_before_dtype", path = "include/numkong/probe/haswell.h", text = _kernel_header("include/numkong/probe/haswell.h", r"""nk_define_probe_(nk_probe_mxfp4_tile_haswell_, nk_u16_t)
"""))
example(accepts = "helpers_name_role_before_dtype", path = "include/numkong/probe/haswell.h", text = _kernel_header("include/numkong/probe/haswell.h", r"""NUMKONG_INLINE int nk_probe_update_bf16x16_haswell_(void) { return 1; }
NUMKONG_INLINE int nk_probe_measure_f32x8x2_haswell_(void) { return 1; }
NUMKONG_INLINE int nk_probe_f32x4_from_relative_haswell_(void) { return 1; }
NUMKONG_INLINE int nk_partial_load_b16x16_haswell_(void) { return 1; }
NUMKONG_INLINE int nk_fp8x32_to_u8x32_comparable_haswell_(void) { return 1; }
NUMKONG_INLINE int nk_f16_as_u16_haswell_(void) { return 1; }
NUMKONG_INLINE int nk_u32_ctz_haswell_(void) { return 1; }
"""))
example(accepts = "helpers_name_role_before_dtype", path = "include/numkong/probe/haswell.h",
        head = {"include/numkong/probe/skylake.h": "NUMKONG_INLINE int nk_probe_f32_row_haswell_(void) { return 1; }\n"},
        text = _kernel_header("include/numkong/probe/haswell.h", r"""NUMKONG_INLINE int nk_probe_f32_row_haswell_(void) { return 1; }
"""))

def _helpers_use_listed_roles(c):
    names = [[hit.line, hit.text[hit.start:hit.end]] for hit in c.hits("role")]
    names = [pair for pair in names if not re.search("^nk_cross_|alloc|_shared_aligned_", pair[1])]
    family = [[hit.line, hit.text[hit.start:hit.end]] for hit in c.hits("family", scope = "file")]
    # A file still holding HEAD's `nk_cross_` names waits for its own rename, so a change may add one beside them.
    if not any([name in c.fact("names_in_head") for line, name in family]):
        names.extend([pair for pair in family if c.is_added(pair[0])])
    retired = _names_introduced(c, names)
    if not retired:
        return []
    return [c.deny(retired, "%s introduces a name with a retired word;\n" % c.path() +
                            "            a matrix kernel's roles are pack, tile, packed, symmetric, sumsq and recompute, and its family is its folder:")]

check("helpers_use_listed_roles", _helpers_use_listed_roles, paths = within(["c", "include", "src"], C_SOURCES), exclude = ["*.hpp"],
      patterns = {"family": r"\bnk_(define_)?cross_[a-z0-9_]*",
                  "role": r"\bnk_[a-z0-9_]*_(aligned|offdiagonal|scaled_exact|redo|recount|rescan)_([a-z0-9_]*_)?\b"})
example(rejects = "helpers_use_listed_roles", path = "include/numkong/probe/haswell.h", text = _kernel_header("include/numkong/probe/haswell.h", r"""NUMKONG_INLINE int nk_dots_packed_aligned_bf16_haswell_(void) { return 1; }
"""))
example(rejects = "helpers_use_listed_roles", path = "include/numkong/probe/haswell.h", text = _kernel_header("include/numkong/probe/haswell.h", r"""NUMKONG_INLINE int nk_cross_tile_bf16_haswell_(void) { return 1; }
"""))
CROSS_TILE = "NUMKONG_INLINE int nk_cross_tile_bf16_haswell_(void) { return 1; }\n"
example(accepts = "helpers_use_listed_roles", path = "include/numkong/probe/haswell.h",
        head = _kernel_header("include/numkong/probe/haswell.h", CROSS_TILE),
        text = _kernel_header("include/numkong/probe/haswell.h", CROSS_TILE + "NUMKONG_INLINE int nk_cross_norm_bf16_haswell_(void) { return 1; }\n"))
example(rejects = "helpers_use_listed_roles", path = "include/numkong/probe/haswell.h",
        head = _kernel_header("include/numkong/probe/haswell.h", CROSS_TILE),
        text = _kernel_header("include/numkong/probe/haswell.h", CROSS_TILE.replace("nk_cross_tile_", "nk_cross_norm_")))
example(accepts = "helpers_use_listed_roles", path = "include/numkong/probe/haswell.h", text = _kernel_header("include/numkong/probe/haswell.h", r"""NUMKONG_INLINE nk_status_t nk_aligned_allocate_haswell_(void) { return nk_misaligned_k; }
NUMKONG_INLINE int nk_dots_recompute_mxfp4_haswell_(nk_u32_unaligned_t const *values) { return values != 0; }
"""))

SDK_SOURCES = ["c/*", "cpp/*", "python/*", "rust/*", "golang/*", "swift/*", "javascript/*", "mojo/*",
               "include/numkong/*.hpp"]

def _sdk_names_use_shared_words(c):
    demanded = c.setting("sdk_interface_names")
    retired = [hit for hit in c.hits(["retired", "native"])
               if not re.search("[A-Za-z0-9_]+", hit.text[hit.start:hit.end]).group(0) in demanded]
    denials = []
    if retired:
        denials.append(c.deny(retired, "%s spells a name with a word every SDK retired; `r` marks the reversed form, a set of bytes\n" % c.path() +
                                       "            is a byteset or a not_byteset, and code points are counted by utf8_count, in each language's casing:"))
    if c.path().endswith(".swift") and c.hits("prefixed"):
        denials.append(c.deny(c.hits("prefixed"), "%s prefixes a public type with the library's name; callers tell it from a standard type\n" % c.path() +
                                                  "            by the module, as NumKong.Error and Swift.Error:"))
    borrowed = [] if c.path().endswith(".rs") else c.hits("newed")
    borrowed += [] if c.path().endswith((".hpp", ".cpp")) else c.hits("made")
    if borrowed:
        denials.append(c.deny(borrowed, "%s names a constructor with another language's word; an SDK makes a thing the way it already does, with make\n" % c.path() +
                                        "            in C++, new and new_in in Rust, the type in Python, init in Swift, from in JavaScript, New<Type> in Go and __init__ in Mojo:"))
    return denials

# The `native` words are also spelled by the languages' own libraries, so a call through a receiver passes.
check("sdk_names_use_shared_words", _sdk_names_use_shared_words, paths = SDK_SOURCES, exclude = ["*.md"],
      patterns = {"retired": r"[A-Za-z0-9_]*(find_(first|last)_of|(first|last)_not_of|[Ff]ind(First|Last)Of|([Ff]irst|[Ll]ast)NotOf|" +
                             r"[Cc]ountRunes|(find_all|split)_(other_)?characters)[A-Za-z0-9_]*",
                  "native": r"(^|[^A-Za-z0-9_.#:])[A-Za-z0-9_]*([Ii]ndexOf|LastIndex|IndexAny|IndexByte|find(First|Last))[A-Za-z0-9_]*(\s*\(|<)",
                  "prefixed": r"^\s*public\s+(final\s+)?(struct|class|enum|protocol|actor|typealias)\s+NumKong[A-Za-z0-9_]",
                  "newed": r"(^|[^A-Za-z0-9_:.])(new_in|newIn)\s*\(|(^|[^A-Za-z0-9_])(def|func|function|static)\s+(\([^)]*\)\s*)?new\s*[(<]",
                  "made": r"(^|[^A-Za-z0-9_])(def|func|fn|function|static)\s+(\([^)]*\)\s*)?[Mm]ake\s*[(<]|" +
                          r"(^|\s)(public|private|protected|internal)\s[^;=(]*\s[Mm]ake\s*\("})
example(rejects = "sdk_names_use_shared_words", path = "c/numkong/probe.h", text = source_file("c/numkong/probe.h", r"""/** Probes the last byte of a set. */
NUMKONG_API nk_status_t nk_find_last_of_serial(nk_cptr_t haystack, nk_size_t haystack_length);
"""))
example(rejects = "sdk_names_use_shared_words", path = "include/numkong/probe.hpp", text = source_file("include/numkong/probe.hpp", r"""template <typename haystack_type_> auto rsplit_other_characters(haystack_type_ &&haystack) noexcept;
"""))
example(rejects = "sdk_names_use_shared_words", path = "golang/probe.go", text = source_file("golang/probe.go", r"""package numkong

// LastIndexAny returns the last byte of the set.
func LastIndexAny(str string, byteset string) int64 { return -1 }
"""))
example(rejects = "sdk_names_use_shared_words", path = "javascript/probe.ts", text = source_file("javascript/probe.ts", r"""export function findLastOf(haystack: Uint8Array, byteset: Uint8Array): bigint {
  return -1n;
}
"""))
example(rejects = "sdk_names_use_shared_words", path = "swift/Probe.swift", text = source_file("swift/Probe.swift", r"""extension String {
    public func findFirst(substring needle: String) -> Index? { return nil }
    public var runes: Int { return self.utf8.countRunes() }
}
"""))
example(rejects = "sdk_names_use_shared_words", path = "swift/Probe.swift", text = source_file("swift/Probe.swift", r"""public struct NumKongError {}
"""))
example(accepts = "sdk_names_use_shared_words", path = "swift/Probe.swift", text = source_file("swift/Probe.swift", r"""public struct Error: Swift.Error {}
extension String {
    public func rfindByteset(_ byteset: String) -> Index? { return nil }
}
"""))
example(accepts = "sdk_names_use_shared_words", path = "golang/probe_test.go", text = source_file("golang/probe_test.go", r"""package numkong

// TestRFindByteset compares RFindByteset against strings.LastIndexAny, see https://pkg.go.dev/strings#LastIndexAny.
func TestRFindByteset(t *testing.T) {
	if int(RFindByteset("abc", "c")) != strings.LastIndexAny("abc", "c") {
		t.Fail()
	}
}
"""))
example(accepts = "sdk_names_use_shared_words", path = "javascript/probe.ts", text = source_file("javascript/probe.ts", r"""export function rfindByteset(haystack: Uint8Array, kinds: string[], kind: string): number {
  return kinds.indexOf(kind) + haystack.findLastIndex((byte) => byte === 0);
}
"""))
example(rejects = "sdk_names_use_shared_words", path = "swift/Probe.swift", text = source_file("swift/Probe.swift", r"""extension Probe {
    public static func make(_ text: String) -> Probe { return Probe() }
}
"""))
example(rejects = "sdk_names_use_shared_words", path = "javascript/probe.ts", text = source_file("javascript/probe.ts", r"""export class Probe {
  static newIn(allocator: Allocator): Probe {
    return new Probe(allocator);
  }
}
"""))
example(accepts = "sdk_names_use_shared_words", path = "rust/probe.rs", text = source_file("rust/probe.rs", r"""impl<A: Allocator> Probe<A> {
    pub fn new_in(allocator: A) -> Self {
        Self { bytes: Vec::new_in(allocator) }
    }
}
"""))
example(accepts = "sdk_names_use_shared_words", path = "include/numkong/probe.hpp", text = source_file("include/numkong/probe.hpp", r"""struct probe_t {
    static expected<probe_t> make(string_view_t text) noexcept;
};
"""))
example(accepts = "sdk_names_use_shared_words", path = "golang/probe.go", text = source_file("golang/probe.go", r"""package numkong

// NewProbe makes a probe over eight bytes.
func NewProbe() *Probe { return &Probe{bytes: make([]byte, 8)} }
"""))
example(accepts = "sdk_names_use_shared_words", path = "javascript/probe.ts", settings = {"sdk_interface_names": ["indexOf"]},
        text = source_file("javascript/probe.ts", "export class Probe extends Array<number> {\n  indexOf(item: number): number {\n    return -1;\n  }\n}\n"))
example(rejects = "sdk_names_use_shared_words", path = "javascript/probe.ts",
        text = source_file("javascript/probe.ts", "export class Probe extends Array<number> {\n  indexOf(item: number): number {\n    return -1;\n  }\n}\n"))

C_FUNCTION = r"^(NUMKONG_[A-Z_]+|static|inline)\s[^(=;]*[^A-Za-z0-9_]nk_[a-z0-9_]+\s*\("

def _c_function_name(declaration):
    return re.search(r"(nk_[a-z0-9_]+)\s*\($", re.search(C_FUNCTION, declaration).group(0)).group(1)

def _c_functions(t):
    """Where the C headers first declare each function, as `name: [path, line]`."""
    declared = {}
    for path, number, line in t.grep("proposed", C_FUNCTION, ["c/*.h"]):
        name = _c_function_name(line)
        if not name in declared:
            declared[name] = [path, number]
    return declared

fact("c_functions", _c_functions)

def _parameter_types(c, name):
    """The types a C function takes, its capabilities aside, which a dispatch point adds to its kernels' arguments,
    or nothing for a declaration this cannot read."""
    path, number = c.fact("c_functions")[name]
    declaration = " ".join((c.read("proposed", path) or "").split("\n")[number - 1:number + 15])
    listed = re.search(name + r"\s*\((([^()]|\([^()]*\))*)\)", declaration)
    if listed == None:
        return []
    types = [re.sub(r"\s*[A-Za-z_][A-Za-z0-9_]*$", "", " ".join(parameter.split()), 1) for parameter in listed.group(1).split(",")]
    return [kind for kind in types if kind != "nk_capability_t"]

def _base_names_have_one_signature(c):
    declared = c.fact("c_functions")
    clashes = {}
    for hit in c.hits("function"):
        base = re.sub("_(best|serial)$", "", _c_function_name(hit.text), 1)
        twin = base + ("_serial" if base + "_serial" in declared else "_best")
        if not (base in declared and twin in declared) or base in clashes:
            continue
        own, kernels = _parameter_types(c, base), _parameter_types(c, twin)
        if own and kernels and own != kernels:
            clashes[base] = "line %d: %s beside %s" % (hit.line, base, twin)
    if not clashes:
        return []
    return [c.deny(list(clashes.values()), "%s declares a function that shares its base name with a kernel family and takes other arguments;\n" % c.path() +
                                           "            a name without a capability suffix is that family's dispatch point, so name the helper for what it does:")]

check("base_names_have_one_signature", _base_names_have_one_signature, paths = ["c/*.h"], patterns = {"function": C_FUNCTION})
PROBE_FAMILY = r"""/** Probes a set, picking the kernel by @p capabilities. */
NUMKONG_API nk_status_t nk_probe_best(nk_cptr_t haystack, nk_size_t haystack_length, nk_byteset_t const *set,
                                          nk_capability_t capabilities, nk_stream_t stream);

/** @copydoc nk_probe_best */
NUMKONG_API nk_status_t nk_probe_serial(nk_cptr_t haystack, nk_size_t haystack_length, nk_byteset_t const *set,
                                            nk_stream_t stream);

"""
example(rejects = "base_names_have_one_signature", path = "c/numkong/probe.h", text = source_file("c/numkong/probe.h", PROBE_FAMILY + r"""/** Probes the bytes of a string. */
NUMKONG_INLINE nk_cptr_t nk_probe(nk_cptr_t haystack, nk_size_t haystack_length, nk_cptr_t needle,
                                      nk_size_t needle_length) {
    return haystack + haystack_length + needle_length - (needle != haystack);
}
"""))
example(accepts = "base_names_have_one_signature", path = "c/numkong/probe.h", text = source_file("c/numkong/probe.h", PROBE_FAMILY + r"""/** Probes a set, picking the kernel by the stream. */
NUMKONG_API nk_status_t nk_probe(nk_cptr_t haystack, nk_size_t haystack_length, nk_byteset_t const *set,
                                     nk_stream_t stream);

/** Probes the bytes of a string. */
NUMKONG_INLINE nk_cptr_t nk_probe_bytes(nk_cptr_t haystack, nk_size_t haystack_length, nk_cptr_t needle,
                                            nk_size_t needle_length) {
    return haystack + haystack_length + needle_length - (needle != haystack);
}
"""))

HARNESS_SOURCES = within(["test", "bench"], C_SOURCES)
CAPABILITY_UNIT = r"\.(cu|hip)$|(/cross_[^/]*|_metal)\.cpp$"
EXTERN_DECLARATION = r'(^|[^A-Za-z0-9_])extern\s+[^"\s]'
NAMESPACE_VARIABLE = r"^[A-Za-z_][A-Za-z0-9_:<>,*& \[\]]*[ *&][A-Za-z_][A-Za-z0-9_]*\s*(\[[^\]]*\]\s*)*(=|;|\{)"
NAMESPACE_OPENER = r'(inline\s+)?namespace(\s+[A-Za-z_][A-Za-z0-9_:]*)?\s*\{\s*$|extern\s*"\s*"\s*\{\s*$'

def _has_external_linkage(line):
    """Whether a line at namespace scope declares a variable other units can name: no constant, and nothing `static`."""
    declared = re.match(NAMESPACE_VARIABLE, line)
    if declared == None:
        return False
    typed = re.sub(r"[A-Za-z_][A-Za-z0-9_]*\s*(\[[^\]]*\]\s*)*(=|;|\{)$", "", declared.group(0), 1)
    internal = r"(^|[^A-Za-z0-9_])(static|inline|constexpr|using|typedef|template|concept|struct|class|union|enum|namespace|friend|extern|operator|typename|return)([^A-Za-z0-9_]|$)"
    return not re.search(internal, typed) and not re.search(r"(^|[^A-Za-z0-9_])const([^A-Za-z0-9_]|$)", typed[typed.rfind("*") + 1:])

def _lines_in_named_namespaces(lines, wanted):
    """The wanted lines at namespace scope outside every unnamed namespace, told by counting braces."""
    kept = []
    depth = 0
    opened = []
    for index, line in enumerate(lines):
        if re.match(NAMESPACE_OPENER, line):
            opened.append([depth, re.match(r"namespace\s*\{", line) != None])
        elif (index + 1) in wanted and depth == len(opened) and not any([unnamed for _, unnamed in opened]):
            kept.append(index + 1)
        depth += line.count("{") - line.count("}")
        opened = [scope for scope in opened if scope[0] < depth]
    return kept

def _harness_adds_no_externs(c):
    suspects = [hit.line for hit in c.hits("extern")]
    if re.search(CAPABILITY_UNIT, c.path()):
        suspects += [hit.line for hit in c.hits("variable") if _has_external_linkage(hit.text)]
    if not suspects:
        return []
    code = blank(c.lines(view = "code"), "literals")
    variables = {line: True for line in suspects if _has_external_linkage(code[line - 1])}
    added = [line for line in suspects if re.search(EXTERN_DECLARATION, code[line - 1])] + _lines_in_named_namespaces(code, variables)
    if not added:
        return []
    return [c.deny(sorted(added), "%s adds an external symbol to the harness; name a kernel directly where it is called, and keep a\n" % c.path() +
                                  "            constant `static`, `constexpr` or in an unnamed namespace:")]

# The runners own the state of a run, and a header defining a variable fails to link once two units include it.
check("harness_adds_no_externs", _harness_adds_no_externs, paths = HARNESS_SOURCES, exclude = ["test/main_*.*", "bench/main.*"],
      patterns = {"extern": EXTERN_DECLARATION, "variable": NAMESPACE_VARIABLE})
example(rejects = "harness_adds_no_externs", path = "bench/probe.hpp", text = source_file("bench/probe.hpp", r"""namespace ashvardanian::numkong::bench {
extern nk_kernel_find_t const probe_find;
} // namespace ashvardanian::numkong::bench
"""))
example(rejects = "harness_adds_no_externs", path = "bench/cross_serial.cpp", text = source_file("bench/cross_serial.cpp", r"""namespace ashvardanian::numkong::bench {
std::size_t probes_made = 0;
} // namespace ashvardanian::numkong::bench
"""))
example(rejects = "harness_adds_no_externs", path = "test/cross_serial.cpp", text = source_file("test/cross_serial.cpp", r"""namespace ashvardanian::numkong::test {
char const *probe_names[] = {"first", "second"};
} // namespace ashvardanian::numkong::test
"""))
example(accepts = "harness_adds_no_externs", path = "bench/cross_serial.cpp", text = source_file("bench/cross_serial.cpp", r"""extern "C" void openblas_set_num_threads(int) __attribute__((weak));
namespace ashvardanian::numkong::bench {
static constexpr std::size_t probe_rounds_k = 4;
char const *const probe_name = "extern int probes_made;";
namespace {
std::size_t probes_made = 0;
} // namespace
template <nk_kernel_find_t find_> std::size_t probe(std::size_t count) {
    std::size_t made = count;
    return made + probes_made;
}
std::size_t probe_serial(std::size_t count) { return probe<nk_find_serial>(count); }
} // namespace ashvardanian::numkong::bench
"""))
example(accepts = "harness_adds_no_externs", path = "bench/main.cpp", text = source_file("bench/main.cpp", r"""extern std::size_t probes_made;
"""))

NARROW_DTYPE_WORD = "(bf16|f16|e5m2|e4m3|e3m2|e2m3|e2m1|i8|i4|u8|u4|u1)(c|x[0-9]+|m[1248])?"
KERNEL_DTYPE_WORD = "(f64|f32|f16|bf16|e5m2|e4m3|e3m2|e2m3|e2m1|i64|i32|i16|i8|i4|u64|u32|u16|u8|u4|u1)(c|x[0-9]+|m[1248])?"
BLOCK_SCALED_WORD = "(scaled|nvfp4|mxfp[0-9]*|mxint8|ue8m0|ue4m3)"
F64_HINT = r"f64|double|_pd|m(128|256|512)d|float64|__d|vf[a-z0-9]*_d|vec_double"
F64_SPELLINGS = "|".join([
    r"(^|[^A-Za-z0-9_])(double|nk_f64c?_t|nk_vf64x[0-9]+_t|__m(128|256|512)d|float64x[1-4](x[2-4])?_t|svfloat64(x[2-4])?_t|vfloat64m[1248f]*_t|f64x2)([^A-Za-z0-9_]|$)",
    r"(^|[^A-Za-z0-9_])_mm[0-9]*_[a-z0-9_]+_pd([^A-Za-z0-9_]|$)|cvt(ps|ph|epi32)_pd",
    r"(^|[^A-Za-z0-9_])(v[a-z0-9]+(_[a-z0-9]+)*_f64|sv[a-z0-9]+(_[a-z0-9]+)*_f64(_[mxz])?)([^A-Za-z0-9]|$)",
    r"__riscv_[a-z0-9_]*f64m?[0-9]*|wasm_f64x2_[a-z0-9_]+",
    r"__d(add|sub|mul|div|fma)_r[nzud]|__(double2|ll2double)[a-z_]*",
    r"__l(a)?sx_x?vf[a-z0-9]*(_[a-z0-9]+)*_d(_[a-z0-9]+)*([^A-Za-z0-9_]|$)|(^|[^A-Za-z0-9_])vec_double[a-z]*",
])
F64_HELPER = r"(^|[^A-Za-z0-9_])nk_([a-z0-9_]*_)?f64(c|x[0-9]+|m[1248])?_[a-z0-9_]*"

def _names_f64(name):
    return re.search("(^|_)f64(c|x[0-9]+|m[1248])?(_|$)", name) != None

def _first_dtype_narrow(name):
    """Whether the first dtype word of a name is narrower than F32, None when it has none."""
    for word in name.split("_"):
        if re.fullmatch(KERNEL_DTYPE_WORD, word):
            return re.fullmatch(NARROW_DTYPE_WORD, word) != None
    return None

def _is_narrow_name(name):
    if any([re.fullmatch(BLOCK_SCALED_WORD, word) != None for word in name.split("_")]):
        return True
    return not _names_f64(name) and _first_dtype_narrow(name) == True

def _is_unreached_name(name):
    """Names a narrow kernel may reach without judging them: F64 ones, `nk_cast_*`, and casts naming no narrow dtype.

    A cast names its source, the first dtype word, and its destination, the first dtype word after a later `to`.
    """
    if _names_f64(name) or name.startswith("nk_cast_"):
        return True
    if not "_to_" in name:
        return False
    ends = []
    past_to = False
    for word in name.split("_"):
        if word == "to" and ends:
            past_to = True
        elif re.fullmatch(KERNEL_DTYPE_WORD, word) and (not ends or (past_to and len(ends) == 1)):
            ends.append(word)
    return ends != [] and not any([re.fullmatch(NARROW_DTYPE_WORD, end) for end in ends])

def _is_f64(text):
    if re.search(F64_HINT, text) == None:
        return False
    text = re.sub(r"sizeof\s*\(\s*nk_f64_t\s*\)", "sizeof()", text)
    if re.search(F64_SPELLINGS, text):
        return True
    return any([not match.group(0).endswith("_k") for match in re.finditer(F64_HELPER, text)])

def _call_name(header):
    header = re.sub(r"__attribute__\s*\(\([^)]*\)\)|__launch_bounds__\s*\([^)]*\)|__declspec\s*\([^)]*\)", " ", header)
    match = re.search(r"[A-Za-z_][A-Za-z0-9_]*\s*\(", header)
    return re.sub(r"\s*\($", "", match.group(0), 1) if match else ""

def _balance(text):
    return text.count("(") - text.count(")")

def _stamp_arguments(text):
    """The trimmed top-level arguments of the first call in `text`."""
    text = re.sub(r"^[^(]*\(", "", text, 1)
    arguments = []
    start = 0
    end = len(text)
    depth = 0
    for mark in re.finditer(r"[(),]", text):
        if mark.group(0) == "(":
            depth += 1
        elif mark.group(0) == ")":
            if depth == 0:
                end = mark.start()
                break
            depth -= 1
        elif depth == 0:
            arguments.append(text[start:mark.start()].strip())
            start = mark.end()
    arguments.append(text[start:end].strip())
    return arguments

def _pasted(lines, values):
    """Macro lines with each parameter, a whole identifier, replaced by its argument and their `##` pastes joined."""
    text = "\n".join(lines)
    if values:
        pieces = []
        start = 0
        for word in re.finditer(r"\b(" + "|".join(values) + r")\b", text):
            pieces.append(text[start:word.start()] + values[word.group(0)])
            start = word.end()
        text = "".join(pieces) + text[start:]
    if "##" in text:
        text = re.sub(r"[ \t\r\f\v]*##[ \t\r\f\v]*", "", text)
    return text.split("\n") if lines else []

def _narrow_units_open(units, kind, path, line):
    units["kind"].append(kind)
    units["path"].append(path)
    units["line"].append(line)
    units["wide"].append([])
    units["references"].append({})
    units["defined"].append({})
    units["narrow"].append(False)
    units["narrowing"].append(False)
    return len(units["kind"]) - 1

def _narrow_units_note(units, unit, notes, path):
    """Records the names a unit's `[text, line]` notes reference, and the lines among them that use F64."""
    joined = "\n".join([note[0] for note in notes])
    for name in re.findall("nk_[a-z0-9_]+", joined):
        units["references"][unit][name] = True
    if re.search(F64_HINT, joined):
        units["wide"][unit].extend([[path, note[1]] for note in notes if _is_f64(note[0])])

def _narrow_units_define(units, unit, name):
    if name == "" or name in units["defined"][unit]:
        return
    units["defined"][unit][name] = True
    units["definers"].setdefault(name, []).append(unit)
    if _is_narrow_name(name):
        units["narrow"][unit] = True

def _narrow_units_close_record(units, unit, text):
    """Defines the name a record's closing line declares after its last brace."""
    name = re.match(r"\s*[A-Za-z_][A-Za-z0-9_]*", text[text.rfind("}") + 1:])
    if name:
        _narrow_units_define(units, unit, name.group(0).strip())

def _narrow_kernel_f64_lines(t):
    """Maps each kernel header to its F64 lines in narrow kernels, as `{path: {line: True}}`.

    A unit is a brace-bounded body or one expansion of an `nk_define_*` stamp; a unit is narrow when it defines a
    narrow name or a stamp passes it a narrow type, and so is every unit defining a name a narrow one references.
    """
    units = {"kind": [], "path": [], "line": [], "wide": [], "references": [], "defined": [], "narrow": [], "narrowing": [],
             "definers": {}}
    macro_path = {}
    macro_parameters = {}
    macro_body = {}
    stamps = []
    for path in t.files("proposed", KERNEL_HEADERS):
        text = t.read("proposed", path)
        if text == None or "\0" in text:
            continue
        unit = -1
        pending = []
        depth = 0
        in_macro = 0
        macro = ""
        header = ""
        stamp_text = ""
        stamp_name = ""
        stamp_start = 0
        branch_depth = 0
        skipped_from = 0
        directive_continues = False
        for index, line in enumerate(blank(blank(_split_lines(text), "comments"), "literals")):
            number = index + 1
            if in_macro:
                continues = re.search(r"\\\s*$", line) != None
                line = re.sub(r"\\\s*$", "", line, 1)
                if in_macro == 2:
                    if not ")" in line:
                        macro_parameters[macro] += line
                        if not continues:
                            in_macro = 0
                        continue
                    macro_parameters[macro] += line[:line.find(")")]
                    line = line[line.find(")") + 1:]
                    in_macro = 1
                macro_body[macro].append([line, number])
                if not continues:
                    in_macro = 0
                continue
            if directive_continues or ("#" in line and re.match(r"\s*#", line)):
                define = None if directive_continues else re.match(r"\s*#\s*define\s+nk_define_[a-z0-9_]*\(", line)
                if define:
                    macro = re.sub(r"^.*define\s+", "", define.group(0)[:-1], 1)
                    rest = line[define.end():]
                    continues = re.search(r"\\\s*$", rest) != None
                    rest = re.sub(r"\\\s*$", "", rest, 1)
                    macro_path[macro] = path
                    macro_body[macro] = []
                    if not ")" in rest:
                        macro_parameters[macro] = rest
                        in_macro = 2 if continues else 0
                        continue
                    macro_parameters[macro] = rest[:rest.find(")")]
                    macro_body[macro].append([rest[rest.find(")") + 1:], number])
                    in_macro = 1 if continues else 0
                    continue
                if not directive_continues:
                    if re.match(r"\s*#\s*if", line):
                        branch_depth += 1
                    elif re.match(r"\s*#\s*(else|elif)", line) and not skipped_from:
                        skipped_from = branch_depth
                    elif re.match(r"\s*#\s*endif", line):
                        if skipped_from == branch_depth:
                            skipped_from = 0
                        branch_depth -= 1
                directive_continues = re.search(r"\\\s*$", line) != None
                continue
            if unit >= 0:
                pending.append([line, number])
                if skipped_from:
                    continue
                depth += line.count("{") - line.count("}")
                if depth > 0:
                    continue
                _narrow_units_note(units, unit, pending, path)
                if units["kind"][unit] == "record":
                    _narrow_units_close_record(units, unit, line)
                unit = -1
                header = ""
                continue
            if stamp_text != "":
                stamp_text += " " + line
                if _balance(stamp_text) <= 0:
                    stamps.append([stamp_name, stamp_text, -1, path, stamp_start, path, stamp_start, 0])
                    stamp_text = ""
                continue
            if skipped_from:
                continue
            stamp = re.match(r"\s*nk_define_[a-z0-9_]*\(", line)
            if stamp:
                stamp_name = stamp.group(0)[:-1].lstrip()
                stamp_start = number
                stamp_text = line
                if _balance(stamp_text) <= 0:
                    stamps.append([stamp_name, stamp_text, -1, path, stamp_start, path, stamp_start, 0])
                    stamp_text = ""
                continue
            start = 0
            for mark in re.finditer("[{};]", line):
                if mark.group(0) != "{":
                    header = ""
                    start = mark.end()
                    continue
                header += line[start:mark.start()]
                start = mark.end()
                if re.search(r"(^|[^A-Za-z0-9_])(namespace|extern)([^A-Za-z0-9_]|$)", header) and not "(" in header:
                    header = ""
                    continue
                if re.search(r"(^|[^A-Za-z0-9_])(struct|union|enum)([^A-Za-z0-9_]|$)", header) and not re.search(r"\)[\sA-Za-z&]*$", header):
                    unit = _narrow_units_open(units, "record", path, 0)
                    tag = re.search(r"(struct|union|enum)\s+[A-Za-z_][A-Za-z0-9_]*", header)
                    _narrow_units_define(units, unit, re.sub(r"^(struct|union|enum)\s+", "", tag.group(0), 1) if tag else "")
                elif ")" in header and not "=" in re.sub(r"^.*\)", "", header, 1):
                    unit = _narrow_units_open(units, "function", path, 0)
                    _narrow_units_define(units, unit, _call_name(header))
                else:
                    unit = _narrow_units_open(units, "other", path, 0)
                rest = line[mark.end():]
                pending = [[rest, number]]
                depth = 1 + rest.count("{") - rest.count("}")
                if depth <= 0:
                    _narrow_units_note(units, unit, pending, path)
                    if units["kind"][unit] == "record":
                        _narrow_units_close_record(units, unit, rest)
                    unit = -1
                header = ""
                start = -1
                break
            if start >= 0:
                header += line[start:]
            header += " "
        if unit >= 0:
            _narrow_units_note(units, unit, pending, path)
    offenders = {}
    for step in range(1 << 30):
        if step >= len(stamps):
            break
        macro, text, parent, report_path, stamp_line, argument_path, argument_line, level = stamps[step]
        arguments = _stamp_arguments(text)
        narrowed = any([re.fullmatch(NARROW_DTYPE_WORD + "|" + BLOCK_SCALED_WORD, re.sub("_t$", "", re.sub("^nk_", "", argument, 1), 1)) != None
                        for argument in arguments])
        if narrowed and any([argument in ["f64", "nk_f64_t", "double"] for argument in arguments]):
            offenders.setdefault(argument_path, {})[argument_line] = True
        if not macro in macro_body or level > 8:
            continue
        unit = _narrow_units_open(units, "stamp", report_path, stamp_line)
        units["narrowing"][unit] = narrowed or (parent >= 0 and units["narrowing"][parent])
        if units["narrowing"][unit]:
            units["narrow"][unit] = True
        values = {}
        for position, word in enumerate(macro_parameters[macro].split(",")):
            word = word.strip()
            value = arguments[position] if position < len(arguments) else ""
            if word == "...":
                word = "__VA_ARGS__"
                value = ", ".join(arguments[position:])
            if word != "":
                values[word] = value
        expansion = _pasted([entry[0] for entry in macro_body[macro]], values)
        _narrow_units_note(units, unit, [[expanded, entry[1]] for expanded, entry in zip(expansion, macro_body[macro])], macro_path[macro])
        for index, expanded in enumerate(expansion):
            number = macro_body[macro][index][1]
            if re.match(r"\s*(NUMKONG_[A-Z_]+|__global__|static)\s[^=;]*\(", expanded):
                _narrow_units_define(units, unit, _call_name(expanded))
            typed = ("}" in expanded or "typedef" in expanded) and re.search(r"(typedef\s+(struct|union)\s+|\}\s*)nk_[a-z0-9_]+_t", expanded)
            if typed:
                _narrow_units_define(units, unit, re.sub(r"^.*[\s}]", "", typed.group(0), 1))
            nested = "nk_define_" in expanded and re.search(r"nk_define_[a-z0-9_]*\(", expanded)
            if nested and not re.search(r"#\s*define", expanded):
                joined = expanded[nested.start():]
                for follow in range(index + 1, len(expansion)):
                    if _balance(joined) <= 0:
                        break
                    joined += " " + expansion[follow]
                stamps.append([nested.group(0)[:-1], joined, unit, report_path, stamp_line, macro_path[macro], number, level + 1])
    narrow = units["narrow"]
    queue = [unit for unit in range(len(narrow)) if narrow[unit]]
    reached = {}
    for step in range(len(narrow) + 1):
        if step >= len(queue):
            break
        for name in units["references"][queue[step]]:
            if name in reached:
                continue
            reached[name] = True
            if _is_unreached_name(name):
                continue
            for other in units["definers"].get(name, []):
                if not narrow[other]:
                    narrow[other] = True
                    queue.append(other)
    for unit in range(len(narrow)):
        if not narrow[unit] or not units["wide"][unit]:
            continue
        for path, number in units["wide"][unit]:
            offenders.setdefault(path, {})[number] = True
        if units["kind"][unit] == "stamp":
            offenders.setdefault(units["path"][unit], {})[units["line"][unit]] = True
    return offenders

fact("narrow_kernel_f64_lines", _narrow_kernel_f64_lines)

def _narrow_kernels_avoid_f64(c):
    # Whole-file mode judges every line; the fact reports only lines of these shapes, so none means nothing to compute.
    judged = lambda number: not c.ranges() or c.is_added(number)
    shaped = c.hit_lines(["hint", "continued"]) + [number + 1 for number in c.hit_lines("continued")]
    if not c.added() or not [number for number in shaped if judged(number)]:
        return []
    raw = c.lines()
    wide = ["line %d: %s" % (number, raw[number - 1]) for number in sorted(c.fact("narrow_kernel_f64_lines").get(c.path(), {}))
            if judged(number)]
    if not wide:
        return []
    return [c.deny(wide, "%s uses F64 in a kernel for types narrower than F32, or in a helper, struct or stamp it reaches;\n" % c.path() +
                         "            such kernels compute in F32 or exact integers, F64 belongs to F32 and F64 inputs and to test oracles:")]

check("narrow_kernels_avoid_f64", _narrow_kernels_avoid_f64, paths = KERNEL_HEADERS, when = "always",
      patterns = {"hint": F64_HINT + "|nk_define_", "continued": r"\\\s*$"})
example(rejects = "narrow_kernels_avoid_f64", path = "include/numkong/probe/haswell.h", text = _kernel_header("include/numkong/probe/haswell.h", r"""NUMKONG_INLINE nk_f32_t nk_probe_scaled_haswell_(nk_f32_t value) {
    nk_f64_t wide = value;
    return (nk_f32_t)wide;
}
"""))
example(rejects = "narrow_kernels_avoid_f64", path = "include/numkong/probe/haswell.h", text = _kernel_header("include/numkong/probe/haswell.h", r"""NUMKONG_INLINE nk_f32_t nk_probe_bf16_haswell_(nk_bf16_t const *values) {
    __m256d sum_f64x4 = _mm256_setzero_pd();
    return values ? 0 : 1;
}
"""))
example(rejects = "narrow_kernels_avoid_f64", path = "include/numkong/probe/haswell.h", text = _kernel_header("include/numkong/probe/haswell.h", r"""NUMKONG_INLINE nk_f32_t nk_probe_e4m3_haswell_(nk_e4m3_t const *values) {
    return (nk_f32_t)nk_probe_sum_f64x2_haswell_(values);
}
"""))
example(rejects = "narrow_kernels_avoid_f64", path = "include/numkong/probe/rvvhalf.h", text = _kernel_header("include/numkong/probe/rvvhalf.h", r"""NUMKONG_INLINE void nk_probe_f16_rvvhalf_(nk_size_t vector_length) {
    vfloat64m4_t sum_f64m4 = __riscv_vfmv_v_f_f64m4(0, vector_length);
}
"""))
example(rejects = "narrow_kernels_avoid_f64", path = "include/numkong/probe/simt.cuh", text = _kernel_header("include/numkong/probe/simt.cuh", r"""NUMKONG_DEVICE nk_f32_t nk_probe_f16_simt_(nk_f32_t value) { return (nk_f32_t)__dmul_rn(value, value); }
"""))
example(rejects = "narrow_kernels_avoid_f64", path = "include/numkong/probe/serial.h", text = _kernel_header("include/numkong/probe/serial.h", r"""nk_define_each_rmsnorm_(rmscast, i32, i8, nk_f64_t, nk_assign_from_to_, nk_f32_to_i8_serial_)
"""))
example(rejects = "narrow_kernels_avoid_f64", path = "include/numkong/probe/serial.h", text = _kernel_header("include/numkong/probe/serial.h", r"""NUMKONG_INLINE nk_f32_t nk_probe_step_f32_serial_(void) {
    nk_f64_t wide = 1;
    return (nk_f32_t)wide;
}

#define nk_define_dot_entries_(probe_fn, result_type, step_fn) \
    NUMKONG_API void probe_fn(result_type *result) { *result = step_fn(); }

nk_define_dot_entries_(nk_probe_f16_serial, nk_f32_t, nk_probe_step_f32_serial_)
"""))
example(rejects = "narrow_kernels_avoid_f64", path = "include/numkong/probe/serial.h", text = _kernel_header("include/numkong/probe/serial.h", r"""NUMKONG_INLINE void nk_f32_to_i8_serial_(nk_f32_t const *from, nk_i8_t *to) {
    nk_f64_t const clamped = *from > 127.0f ? 127.0 : (nk_f64_t)*from;
    *to = (nk_i8_t)clamped;
}

NUMKONG_INLINE void nk_probe_i8_serial_(nk_f32_t const *from, nk_i8_t *to) { nk_f32_to_i8_serial_(from, to); }
"""))
example(accepts = "narrow_kernels_avoid_f64", path = "include/numkong/probe/serial.h", text = _kernel_header("include/numkong/probe/serial.h", r"""NUMKONG_INLINE nk_f64_t nk_probe_exact_serial_(nk_f32_t value) {
    nk_f64_t wide = value;
    return wide;
}

NUMKONG_INLINE nk_f64_t nk_probe_f64_serial_(nk_f64_t value) { return value; }

NUMKONG_INLINE nk_size_t nk_probe_i8_serial_(nk_i8_t const *from) {
    // Sizes an F64 buffer without computing in it
    return sizeof(nk_f64_t) + (nk_size_t)*from;
}

NUMKONG_INLINE void nk_f64_to_i8_serial_(nk_f64_t const *from, nk_i8_t *to) { *to = (nk_i8_t)*from; }

NUMKONG_INLINE nk_f32_t nk_probe_scaled_serial_(nk_f32_t value) {
    nk_f32_t narrow = value;
    return narrow;
}
"""))

def _kernel_documented_at_declaration(c):
    documented = [hit.line for hit in c.hits("api") if c.is_added(hit.line - 1) and c.has("closer", hit.line - 1)]
    if not documented:
        return []
    return [c.deny(documented, "%s documents a public kernel definition;\n" % c.path() +
                               "            move the docblock to its declaration in c/numkong/<family>.h and @copydoc it:")]

check("kernel_documented_at_declaration", _kernel_documented_at_declaration, paths = KERNEL_HEADERS, view = "raw",
      patterns = {"api": "^NUMKONG_API ", "closer": r"\*/\s*$"}, unless = ["closer"])
example(rejects = "kernel_documented_at_declaration", path = "include/numkong/probe/haswell.h", text = _kernel_header("include/numkong/probe/haswell.h", r"""/** Documented here. */
NUMKONG_API void nk_probe_haswell(void) {}
"""))

REGISTER_DTYPES = "(f16|f32|f64|bf16|i4|i8|i16|i32|i64|u1|u4|u8|u16|u32|u64)"
REGISTER_MASK_TYPE = r"(__mmask[0-9]+|svbool_t|vbool[0-9]+_t)"
REGISTER_VECTOR_TYPE = (r"(__m(128|256|512)[id]?|__m512bh|v128_t|(float|int|uint|bfloat|poly)[0-9]+x[0-9]+(x[234])?_t|" +
                        r"sv(float|int|uint|bfloat)[0-9]*_t|v(float|int|uint|bfloat)[0-9]+m[1248](x[234])?_t|nk_v[a-z0-9]+_t|" +
                        r"nk_b(32|64|128|256|512)_vec_t)")

def _register_grammar(name):
    """The register naming convention of an ISA header, by its file name, or "" for none."""
    fixed = ["haswell.h", "skylake.h", "icelake.h", "genoa.h", "sapphire.h", "sapphireamx.h", "graniteamx.h", "alder.h",
             "sierra.h", "turin.h", "v128.h", "v128relaxed.h", "loongsonasx.h", "powervsx.h", "powermma.h"]
    if name in fixed or _glob_affix(name, "diamond", ".h") or _glob_affix(name, "neon", ".h"):
        return "fixed"
    if _glob_affix(name, "sve", ".h") or _glob_affix(name, "sme", ".h"):
        return "sve"
    if _glob_affix(name, "rvv", ".h"):
        return "rvv"
    return ""

def _register_name_valid(name, grammar, is_mask):
    if is_mask:
        if grammar == "fixed":
            return re.search("_m(8|16|32|64)$", name) != None
        if grammar == "sve":
            return re.search("_b(8|16|32|64)x$", name) != None
        return re.search("_b(1|2|4|8|16|32|64)$", name) != None
    if grammar == "fixed":
        return (re.search("_(f16|f32|f64|bf16|e2m3|e3m2|e4m3|e5m2|i4|i8|i16|i32|i64|u1|u4|u8|u16|u32|u64)x[0-9]+(x[234])?$", name) != None or
                re.search("_b(8|16|32|64)x[0-9]+$", name) != None)
    if grammar == "sve":
        return re.search("_" + REGISTER_DTYPES + "x$", name) != None
    return re.search("_" + REGISTER_DTYPES + "m[1248](x[234])?$", name) != None

def _parentheses(text):
    """How many more parentheses a line opens than it closes, outside string literals."""
    text = re.sub(r'"(\\.|[^"\\])*"', "", text)
    return text.count("(") - text.count(")")

def _misnamed_declarators(number, text, register_type, is_mask, multiple, grammar):
    """Reports each declarator after a register type whose name breaks the grammar; `multiple` walks a comma list."""
    reports = []
    for _ in range(len(text) + 1):
        if text == "":
            break
        text = re.sub(r"^\s*(const\s+)?[*\s]*", "", text, 1)
        name = re.sub(r"[^A-Za-z0-9_].*", "", text, 1)
        rest = text[len(name):]
        if re.match(r"\s*(\(|##)", rest):
            return reports
        exempt = re.search("(_vec|_tail|_tile)$", name) != None or name == "state"
        if name != "" and not exempt and not _register_name_valid(name, grammar, is_mask):
            reports.append("line %d: %s %s" % (number, register_type, name))
        if not multiple:
            return reports
        depth = 0
        following = ""
        for position in range(len(rest)):
            character = rest[position]
            if character in "([{":
                depth += 1
            elif character in "])}":
                if not depth:
                    return reports
                depth -= 1
            elif not depth and character == ";":
                return reports
            elif not depth and character == ",":
                following = rest[position + 1:]
                break
        text = following
    return reports

def _register_names_carry_dtype_and_width(c):
    grammar = _register_grammar(_file_name(c))
    if grammar == "":
        return []
    exempt = {}
    for number, line in enumerate(c.lines(), 1):
        if "nk-nolint: naming" in line:
            exempt[number] = True
    misnamed = []
    depth = 0
    for number, text in enumerate(c.lines(view = "code"), 1):
        previous_depth = depth
        depth += _parentheses(text)
        if not c.is_added(number) or number in exempt:
            continue
        for token in re.split(r"\s+", text):
            is_mask = re.fullmatch(REGISTER_MASK_TYPE, token) != None
            if not is_mask and re.fullmatch(REGISTER_VECTOR_TYPE, token) == None:
                continue
            match = re.search(r"(^|\s)" + token + r"(\s|$)", text)
            position = match.start()
            if re.match(r"\s", text[position:]):
                position += 1
            prefix = text[:position]
            declaration = previous_depth + _parentheses(prefix) == 0 and re.match(r"\s*((static|const)\s+)*$", prefix) != None
            if token.startswith("nk_b") and not declaration:
                continue
            misnamed.extend(_misnamed_declarators(number, text[position + len(token):], token, is_mask, declaration, grammar))
            break
    if not misnamed:
        return []
    return [c.deny(misnamed, "%s names a SIMD register against the %s convention,\n" % (c.path(), grammar) +
                             "            <role>_<dtype>x<lanes>, _<dtype>x or _<dtype>m<lmul>, with masks per ISA;\n" +
                             "            rename it, or grandfather one line with a trailing `// nk-nolint: naming`:")]

check("register_names_carry_dtype_and_width", _register_names_carry_dtype_and_width, paths = KERNEL_HEADERS,
      patterns = {"register": r"(^|\s)(" + REGISTER_MASK_TYPE + "|" + REGISTER_VECTOR_TYPE + r")(\s|$)"})
example(rejects = "register_names_carry_dtype_and_width", path = "include/numkong/probe/haswell.h", text = _kernel_header("include/numkong/probe/haswell.h", r"""NUMKONG_API void nk_probe_haswell(void) {
    __m256 sum = _mm256_setzero_ps();
}
"""))
example(accepts = "register_names_carry_dtype_and_width", path = "include/numkong/probe/haswell.h", text = _kernel_header("include/numkong/probe/haswell.h", r"""NUMKONG_API void nk_probe_haswell(void) {
    __m256 sum_f32x8 = _mm256_setzero_ps();
    __m256 legacy = _mm256_setzero_ps(); // nk-nolint: naming
    /* __m256 commented_out = 0; */
}
"""))
example(rejects = "register_names_carry_dtype_and_width", path = "include/numkong/probe/skylake.h", text = _kernel_header("include/numkong/probe/skylake.h", r"""typedef struct probe_t {
    nk_b512_vec_t low, high;
} probe_t;
"""))
example(rejects = "register_names_carry_dtype_and_width", path = "include/numkong/probe/skylake.h", text = _kernel_header("include/numkong/probe/skylake.h", r"""typedef struct probe_t {
    __m512 low_f32x16, high;
} probe_t;
"""))
example(accepts = "register_names_carry_dtype_and_width", path = "include/numkong/probe/skylake.h", text = _kernel_header("include/numkong/probe/skylake.h", r"""typedef struct probe_t {
    __m512 low_f32x16, high_f32x16;
    nk_b512_vec_t input_vec, output_vec;
} probe_t;
NUMKONG_INLINE void probe(nk_b512_vec_t a,
                          nk_b512_vec_t b, __m512 *maximum_f32x16, __m512 scale_f32x16,
                          nk_b512_vec_t *destination, nk_size_t count) {
    __m512 sum_f32x16 = _mm512_add_ps(a.zmm_ps, b.zmm_ps), zero_f32x16 = _mm512_setzero_ps();
}
NUMKONG_INLINE void convert(__m512i input_i32x16, __m512 *low_f32x16, __m512 *high_f32x16) {
    __m512 sum_f32x16 = _mm512_castsi512_ps(input_i32x16);
}
NUMKONG_INLINE void masked(__mmask16 columns_m16, __m256i *a_bf16x16,
                          __m256i *b_bf16x16) {}
"""))

check("predicated_loads_avoid_serial", patterns = {"load": "nk_partial_load_[A-Za-z0-9_]+_serial_"},
      paths = ["include/numkong/*/" + name for name in ["sve*.h", "sme*.h", "rvv*.h", "sapphire*.h", "diamond*.h", "skylake.h",
                                                         "icelake.h", "genoa.h", "graniteamx.h", "turin.h"]],
      message = "{path} uses a serial partial loader in a predicated backend; use its masked or vector-length-controlled load:")
example(accepts = "predicated_loads_avoid_serial", path = "include/numkong/probe/skylake.h", text = _kernel_header("include/numkong/probe/skylake.h", r"""NUMKONG_INLINE void probe(void const *src, nk_b128_vec_t *dst, nk_size_t n) {
    nk_partial_load_b8x16_skylake_(src, dst, n);
}
"""))
example(rejects = "predicated_loads_avoid_serial", path = "include/numkong/probe/skylake.h", text = _kernel_header("include/numkong/probe/skylake.h", r"""NUMKONG_INLINE void probe(void const *src, void *dst, nk_size_t n) {
    nk_partial_load_b8x16_serial_(src, dst, n);
}
"""))
example(rejects = "predicated_loads_avoid_serial", path = "include/numkong/probe/diamondamx.h", text = _kernel_header("include/numkong/probe/diamondamx.h", r"""NUMKONG_INLINE void probe(void const *src, void *dst, nk_size_t n) {
    nk_partial_load_b8x16_serial_(src, dst, n);
}
"""))
example(rejects = "predicated_loads_avoid_serial", path = "include/numkong/probe/sve2.h", text = _kernel_header("include/numkong/probe/sve2.h", r"""NUMKONG_INLINE void probe(void const *src, void *dst, nk_size_t n) {
    nk_partial_load_b8x16_serial_(src, dst, n);
}
"""))
example(rejects = "predicated_loads_avoid_serial", path = "include/numkong/probe/smef64.h", text = _kernel_header("include/numkong/probe/smef64.h", r"""NUMKONG_INLINE void probe(void const *src, void *dst, nk_size_t n) {
    nk_partial_load_b8x16_serial_(src, dst, n);
}
"""))
example(rejects = "predicated_loads_avoid_serial", path = "include/numkong/probe/rvvhalf.h", text = _kernel_header("include/numkong/probe/rvvhalf.h", r"""NUMKONG_INLINE void probe(void const *src, void *dst, nk_size_t n) {
    nk_partial_load_b8x16_serial_(src, dst, n);
}
"""))
example(accepts = "predicated_loads_avoid_serial", path = "include/numkong/probe/neon.h", text = _kernel_header("include/numkong/probe/neon.h", r"""NUMKONG_INLINE void probe(void const *src, nk_b128_vec_t *dst, nk_size_t n) {
    nk_partial_load_b8x16_serial_(src, dst, n);
}
"""))
example(accepts = "predicated_loads_avoid_serial", path = "include/numkong/probe/haswell.h", text = _kernel_header("include/numkong/probe/haswell.h", r"""NUMKONG_INLINE void probe(void const *src, nk_b128_vec_t *dst, nk_size_t n) {
    nk_partial_load_b8x16_serial_(src, dst, n);
}
"""))
PROSE_IN_SKYLAKE = r"""NUMKONG_INLINE void probe(void) {
    /* Kept as prose. */
}
"""
example(accepts = "predicated_loads_avoid_serial", path = "include/numkong/probe/skylake.h",
        head = _kernel_header("include/numkong/probe/skylake.h", PROSE_IN_SKYLAKE),
        text = _kernel_header("include/numkong/probe/skylake.h", PROSE_IN_SKYLAKE).replace("Kept as prose.", "nk_partial_load_b8x16_serial_(src, dst, n);"))

check("vector_casts_use_portable_helpers", paths = KERNEL_HEADERS, exclude = ["include/numkong/*/loongsonasx.h"],
      patterns = {"cast": r"\(__m(64|128|256|512)(i|d|h|bh)?\)\s*[A-Za-z_(]"},
      message = "{path} casts an x86 vector in C style, which MSVC rejects;\n" +
                "            convert with nk_m512bh_from_m512i_ and its siblings in types.h, or a _mm*_cast* intrinsic:")
example(rejects = "vector_casts_use_portable_helpers", path = "include/numkong/probe/skylake.h", text = _kernel_header("include/numkong/probe/skylake.h", r"""NUMKONG_INLINE __m512 probe(__m512 sum_f32x16, __m512i values_bf16x32) {
    return _mm512_dpbf16_ps(sum_f32x16, (__m512bh)values_bf16x32, (__m512bh)values_bf16x32);
}
"""))
example(rejects = "vector_casts_use_portable_helpers", path = "include/numkong/probe/diamondamx.h", text = _kernel_header("include/numkong/probe/diamondamx.h", r"""NUMKONG_INLINE void probe(nk_f32_t *row) {
    _mm512_storeu_ps(row, (__m512)_tile_movrow(0, 0));
}
"""))
example(accepts = "vector_casts_use_portable_helpers", path = "include/numkong/probe/skylake.h", text = _kernel_header("include/numkong/probe/skylake.h", r"""NUMKONG_INLINE __m512 probe(__m512 sum_f32x16, nk_bf16_t const *values) {
    __m512i const values_bf16x32 = _mm512_loadu_si512((__m512i const *)values);
    return _mm512_dpbf16_ps(sum_f32x16, nk_m512bh_from_m512i_(values_bf16x32), nk_m512bh_from_m512i_(values_bf16x32));
}
"""))
example(accepts = "vector_casts_use_portable_helpers", path = "include/numkong/probe/loongsonasx.h", text = _kernel_header("include/numkong/probe/loongsonasx.h", r"""NUMKONG_INLINE __m256 probe(__m256 sum_f32x8) {
    return (__m256)__lasx_xvpermi_q((__m256i)sum_f32x8, (__m256i)sum_f32x8, 0x11);
}
"""))

check("sme_kernels_avoid_neon", paths = ["include/numkong/*/sme*.h"],
      patterns = {"neon": r"_neon_?\(|(^|[^A-Za-z0-9_])v[a-z0-9_]+_[suf](8|16|32|64)\(|(^|[^A-Za-z0-9_])(b?float|u?int|poly)(8|16|32|64)x[0-9]+(x[0-9]+)?_t|nk_b(64|128)_vec_t"},
      message = "{path} uses NEON in an SME backend;\n" +
                "            streaming kernels stay in predicated SVE, including their tails and finishing passes:")
example(rejects = "sme_kernels_avoid_neon", path = "include/numkong/probe/sme.h", text = _kernel_header("include/numkong/probe/sme.h", r"""NUMKONG_INLINE void probe(nk_f32_t const *dots, nk_f32_t norm, nk_f32_t const *norms, nk_f32_t *out) {
    nk_angular_through_f32_from_dot_neon_(dots, norm, norms, out);
}
"""))
example(rejects = "sme_kernels_avoid_neon", path = "include/numkong/probe/smef64.h", text = _kernel_header("include/numkong/probe/smef64.h", r"""NUMKONG_INLINE nk_f64_t probe(nk_f64_t value) {
    return vget_lane_f64(vsqrt_f64(vdup_n_f64(value)), 0);
}
"""))
example(accepts = "sme_kernels_avoid_neon", path = "include/numkong/probe/sme.h", text = _kernel_header("include/numkong/probe/sme.h", r"""NUMKONG_INLINE svuint16x2_t probe(nk_u16_t const *data) NUMKONG_STREAMING_ {
    svbool_t const predicate_b16x = svptrue_b16();
    return svcreate2_u16(svld1_u16(predicate_b16x, data), svld1_u16(predicate_b16x, data + svcnth()));
}
"""))

def _directive_condition(text):
    text = re.sub(r"^\s*#\s*[a-z]+\s*", "", text, 1)
    return re.sub(" $", "", re.sub(r"\s+", " ", text), 1)

def _capability_guards_shaped(c):
    prefix = c.setting("macro_prefix")
    capability = _capability(c)
    upper = capability.upper()
    shape = ""
    opening = []
    inner = ""
    if capability == "serial":
        shape = "serial"
        inner = prefix + "_TARGET_SERIAL"
    elif capability in ["simt", "kernels"]:
        shape = "portable"
    else:
        architecture = c.fact("capability_architectures").get(capability, "")
        if architecture == "":
            return [c.deny([c.path()], "%s is named after no capability c/%s/types.h detects:" % (c.path(), c.setting("include_root").removeprefix("include/")))]
        inner = prefix + "_TARGET_" + upper
        if architecture == upper:
            shape = "floor"
            opening = [prefix + "_ARCH_" + upper + "_"]
        else:
            shape = "gpu" if architecture in ["CUDA", "ROCM"] else "capability"
            opening = [prefix + "_ARCH_" + architecture + "_", prefix + "_ARCH_" + architecture + "_" + upper + "_"]
    layout = "opens #if " + ", then #if ".join(opening) + " right after its include guard" if opening else "opens no guard"
    if inner != "":
        layout += ", with its public kernels in #if " + inner
    kernel_macros = c.fact("kernel_codegen_macros") if inner != "" else {}
    code = c.lines(view = "code")
    raw = c.lines()
    reports = []
    kind = {}
    guard = {}
    group = {}
    pushed = {}
    popped = {}
    depth = 0
    outer_depth = 0
    stage = 0
    opened = 0
    open_alive = 0
    groups = 0
    inner_open = 0
    inner_code = 0
    inner_raw = ""
    inner_count = 0
    targets_seen = 0
    push_open = 0
    push_in_inner = 0
    code_since_push = 0
    pushes = 0
    extern_open = 0
    outside_reported = False
    after_reported = False
    index = 0
    for _ in range(len(code)):
        if index >= len(code):
            break
        line = index + 1
        text = code[index]
        raw_line = raw[index]
        index += 1
        for _ in range(len(code)):
            if not ("\\" in text and re.search(r"^\s*#.*\\\s*$", text) and index < len(code)):
                break
            text = re.sub(r"\\\s*$", " ", text, 1) + code[index]
            index += 1
        if text.strip(" \t\n\r\f\v") == "":
            continue
        directive = ""
        match = "#" in text and re.match(r"\s*#\s*[a-z]+", text)
        if match:
            directive = re.sub(r"[\s#]", "", match.group(0))
        platform = (directive in ["if", "ifdef", "ifndef", "elif"] and re.search(prefix + "_(ARCH|TARGET)_", text) != None and
                    re.search(prefix + "_ARCH_(BIG_ENDIAN|64BIT)_", text) == None)
        if stage == 0 and directive == "ifndef" and not platform:
            depth += 1
            kind[depth] = "include"
            outer_depth = depth
            stage = 1
            continue
        if stage == 0 and directive == "pragma" and "once" in text:
            stage = 2
            continue
        if stage == 1 and directive == "define":
            stage = 2
            continue
        stage = 2
        if directive == "if" and opened < len(opening) and depth == outer_depth + opened and _directive_condition(text) == opening[opened]:
            depth += 1
            kind[depth] = "open"
            guard[depth] = opening[opened]
            opened += 1
            open_alive += 1
            groups += 1
            group[depth] = groups
            continue
        if directive in ["if", "ifdef", "ifndef"]:
            depth += 1
            guard[depth] = _directive_condition(text)
            kind[depth] = "plain"
            groups += 1
            group[depth] = groups
            if not platform:
                continue
            if opening:
                directly_inside = open_alive == len(opening) and kind.get(depth - 1, "") == "open"
            else:
                directly_inside = open_alive == 0 and kind.get(depth - 1, "") in ["", "include"]
            if directive == "if" and inner != "" and guard[depth] == inner and directly_inside:
                kind[depth] = "inner"
                inner_open = 1
                targets_seen = 1
                inner_code = 0
                inner_raw = raw_line
                inner_count += 1
                if inner_count > 1 and shape != "serial":
                    reports.append("line %d: repeats #if %s; group the helpers ahead of one block of kernels" % (line, inner))
                if shape != "serial" and push_open and not push_in_inner and not code_since_push:
                    reports.append("line %d: pushes its pragma over no building block; a header of kernels only pushes it first inside #if %s" % (line, inner))
                continue
            if shape == "portable" and guard[depth] == prefix + "_ARCH_CUDA_ || " + prefix + "_ARCH_ROCM_":
                continue
            workaround = (re.search(prefix + "_TARGET_", guard[depth]) == None and
                          re.search(r"defined\((__GNUC__|__clang__|_MSC_VER)\)", guard[depth]) != None)
            if shape == "serial" and workaround:
                continue
            reports.append("line %d: tests %s, which its shape does not allow" % (line, guard[depth]))
            continue
        if directive in ["elif", "else"]:
            if platform:
                reports.append("line %d: tests %s, which its shape does not allow" % (line, _directive_condition(text)))
            elif kind.get(depth, "") in ["open", "inner"]:
                reports.append("line %d: branches its guard %s with #%s" % (line, guard.get(depth, ""), directive))
            continue
        if directive == "endif":
            if kind.get(depth, "") in ["open", "inner"]:
                found = re.match(r"[^/]*//\s*", raw_line)
                comment = raw_line[found.end():] if found else ""
                comment = re.sub(" $", "", re.sub(r"\s+", " ", comment), 1)
                closing = guard.get(depth, "")
                if not (comment == closing or (comment.endswith(" ...") and closing.startswith(comment[:-3]))):
                    reports.append("line %d: closes %s without naming it in a // comment" % (line, closing))
                if kind[depth] == "open":
                    open_alive -= 1
                else:
                    inner_open = 0
            kind[depth] = ""
            depth -= 1
            continue
        if shape != "serial" and directive == "pragma" and re.search(r"attribute\s+push|GCC\s+push_options", text):
            key = str(group.get(depth, ""))
            already = pushed.get(key, 0)
            pushed[key] = already + 1
            if not already:
                push_open = 1
                push_in_inner = inner_open
                code_since_push = 0
                pushes += 1
                if inner_open and inner_code:
                    reports.append("line %d: pushes its pragma after code in #if %s; a header of kernels only pushes it first" % (line, inner))
                if inner_open and not "//" in inner_raw:
                    reports.append("line %d: opens #if %s over its pragma without the one-line comment saying why" % (line, inner))
        if shape != "serial" and directive == "pragma" and re.search(r"attribute\s+pop|GCC\s+pop_options", text):
            key = str(group.get(depth, ""))
            already = popped.get(key, 0)
            popped[key] = already + 1
            if not already:
                if push_in_inner != inner_open:
                    reports.append("line %d: pops its pragma on the other side of #endif %s from its push" % (line, inner))
                push_open = 0
        if directive == "" and "extern" in text and re.match(r'\s*extern\s+"C"\s*\{', text):
            extern_open = 1
            if open_alive < len(opening):
                reports.append("line %d: opens extern \"C\" outside its guards, which enclose it" % line)
            if targets_seen:
                reports.append("line %d: opens extern \"C\" in or after #if %s, which it encloses" % (line, inner))
            if pushes:
                reports.append("line %d: opens extern \"C\" after its pragma push, which it encloses" % line)
            continue
        if directive == "" and extern_open and re.match(r"\s*}\s*$", text) and "extern \"C\"" in raw_line:
            extern_open = 0
            if inner_open or push_open:
                reports.append("line %d: closes extern \"C\" before #endif %s and its pragma pop, which it encloses" % (line, inner))
            if open_alive < len(opening):
                reports.append("line %d: closes extern \"C\" outside its guards, which enclose it" % line)
            continue
        if directive == "":
            code_since_push = 1
            if inner_open:
                inner_code = 1
        if open_alive < len(opening) and directive != "include" and not outside_reported:
            reports.append("line %d: sits outside its guards, which open right after the include guard and hold everything" % line)
            outside_reported = True
        if shape == "gpu" and targets_seen and not inner_open and directive == "" and not re.match(r"\s*}\s*$", text) and not after_reported:
            reports.append("line %d: follows the kernels; building blocks sit above the first #if %s_TARGET_ region" % (line, prefix))
            after_reported = True
        if inner != "" and not inner_open and (text.startswith(prefix) or "_define_" in text):
            stamped = re.match(r"[a-z]+_define_[A-Za-z0-9_]*\(", text)
            if re.match("(" + prefix + "_API|" + prefix + r"_PUBLIC)\s", text) or (stamped and stamped.group(0)[:-1] in kernel_macros):
                reports.append("line %d: defines a public kernel outside #if %s" % (line, inner))
    if opened < len(opening):
        reports.append("line %d: never opens #if %s" % (len(code), opening[opened]))
    if not reports:
        return []
    return [c.deny(reports, "%s breaks the guards of a %s capability header, which %s;\n" % (c.path(), shape, layout) +
                            "            extern \"C\" encloses the pragma, which encloses the building blocks and the target region or opens\n" +
                            "            first inside it; no other condition tests %s_ARCH_ or %s_TARGET_, and each\n" % (prefix, prefix) +
                            "            guard's #endif names it:")]

check("capability_guards_shaped", _capability_guards_shaped, paths = KERNEL_HEADERS)
example(accepts = "capability_guards_shaped", path = "include/numkong/probe/haswell.h", text = _kernel_header("include/numkong/probe/haswell.h", r"""#if NUMKONG_ARCH_X8664_
#if NUMKONG_ARCH_X8664_HASWELL_

#include "numkong/types.h"

NUMKONG_INLINE int nk_probe_haswell_(int value) { return value; }

#if NUMKONG_TARGET_HASWELL
NUMKONG_API int nk_probe_haswell(int value) { return nk_probe_haswell_(value); }
#endif // NUMKONG_TARGET_HASWELL

#endif // NUMKONG_ARCH_X8664_HASWELL_
#endif // NUMKONG_ARCH_X8664_
"""))
example(accepts = "capability_guards_shaped", path = "include/numkong/probe/powermma.h", text = _kernel_header("include/numkong/probe/powermma.h", r"""#if NUMKONG_ARCH_PPC64_
#if NUMKONG_ARCH_PPC64_POWERMMA_

#include "numkong/types.h"

#if NUMKONG_TARGET_POWERMMA
NUMKONG_API int nk_probe_powermma(int value) { return value; }
#endif // NUMKONG_TARGET_POWERMMA

#endif // NUMKONG_ARCH_PPC64_POWERMMA_
#endif // NUMKONG_ARCH_PPC64_
"""))
example(accepts = "capability_guards_shaped", path = "include/numkong/probe/cuda.cuh", text = _kernel_header("include/numkong/probe/cuda.cuh", r"""#if NUMKONG_ARCH_CUDA_

#include "numkong/types.h"

#if NUMKONG_TARGET_CUDA
NUMKONG_API int nk_probe_cuda(int value) { return value; }
#endif // NUMKONG_TARGET_CUDA

#endif // NUMKONG_ARCH_CUDA_
"""))
example(accepts = "capability_guards_shaped", path = "include/numkong/probe/cuda.cuh", text = _kernel_header("include/numkong/probe/cuda.cuh", r"""#if NUMKONG_ARCH_CUDA_

#define nk_define_dot_entries_(probe_fn) \
    NUMKONG_API int probe_fn(int value) { return value; }

#if NUMKONG_TARGET_CUDA
nk_define_dot_entries_(nk_probe_f32_cuda)
#endif // NUMKONG_TARGET_CUDA

#endif // NUMKONG_ARCH_CUDA_
"""))
example(accepts = "capability_guards_shaped", path = "include/numkong/probe/haswell.h", text = _kernel_header("include/numkong/probe/haswell.h", r"""#if NUMKONG_ARCH_X8664_
#if NUMKONG_ARCH_X8664_HASWELL_

#define nk_define_dot_(probe_fn) \
    NUMKONG_INLINE int probe_fn(int value) { return value; }

nk_define_dot_(nk_probe_f32_haswell_)

#endif // NUMKONG_ARCH_X8664_HASWELL_
#endif // NUMKONG_ARCH_X8664_
"""))
example(rejects = "capability_guards_shaped", path = "include/numkong/probe/haswell.h", text = _kernel_header("include/numkong/probe/haswell.h", r"""#if NUMKONG_ARCH_X8664_
#if NUMKONG_ARCH_X8664_HASWELL_

#define nk_define_dot_entries_(probe_fn) \
    NUMKONG_API int probe_fn(int value) { return value; }

nk_define_dot_entries_(nk_probe_f32_haswell)

#endif // NUMKONG_ARCH_X8664_HASWELL_
#endif // NUMKONG_ARCH_X8664_
"""))
example(accepts = "capability_guards_shaped", path = "include/numkong/probe/serial.h", text = _kernel_header("include/numkong/probe/serial.h", r"""#if defined(__GNUC__) && !defined(__clang__) && NUMKONG_ARCH_ARM64_
#pragma GCC push_options
#pragma GCC target("arch=armv8-a")
#endif

#if NUMKONG_TARGET_SERIAL
NUMKONG_API int nk_probe_serial(int value) { return value; }
#endif // NUMKONG_TARGET_SERIAL
"""))
example(rejects = "capability_guards_shaped", path = "include/numkong/probe/serial.h", text = _kernel_header("include/numkong/probe/serial.h", r"""#if NUMKONG_ARCH_ARM64_
static int nk_probe_arm64_(int value) { return value; }
#endif
"""))
example(accepts = "capability_guards_shaped", path = "include/numkong/probe/ampere.cuh", text = _kernel_header("include/numkong/probe/ampere.cuh", r"""#if NUMKONG_ARCH_CUDA_
#if NUMKONG_ARCH_CUDA_AMPERE_

#if defined(__cplusplus)
extern "C" {
#endif

NUMKONG_DEVICE int nk_probe_ampere_(int value) { return value; }

#if NUMKONG_TARGET_AMPERE
static __global__ void __launch_bounds__(nk_probe_threads_ampere_k, 1) nk_probe_ampere_kernel_(int *value) {
    *value = nk_probe_ampere_(*value);
}
#endif // NUMKONG_TARGET_AMPERE

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_CUDA_AMPERE_
#endif // NUMKONG_ARCH_CUDA_
"""))
example(accepts = "capability_guards_shaped", path = "include/numkong/probe/haswell.h", text = _kernel_header("include/numkong/probe/haswell.h", r"""#if NUMKONG_ARCH_X8664_
#if NUMKONG_ARCH_X8664_HASWELL_

#if defined(__cplusplus)
extern "C" {
#endif

#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("avx2"))), apply_to = function)
#endif

NUMKONG_INLINE int nk_probe_haswell_(int value) { return value; }

#if NUMKONG_TARGET_HASWELL
NUMKONG_INLINE int nk_probe_twice_haswell_(int value) { return nk_probe_haswell_(value) * 2; }
#endif // NUMKONG_TARGET_HASWELL

#if defined(__clang__)
#pragma clang attribute pop
#endif

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_X8664_HASWELL_
#endif // NUMKONG_ARCH_X8664_
"""))
example(accepts = "capability_guards_shaped", path = "include/numkong/probe/haswell.h", text = _kernel_header("include/numkong/probe/haswell.h", r"""#if NUMKONG_ARCH_X8664_
#if NUMKONG_ARCH_X8664_HASWELL_

#if defined(__cplusplus)
extern "C" {
#endif

#if NUMKONG_TARGET_HASWELL // Kernels only: an empty pragma region would fail under -Werror
#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("avx2"))), apply_to = function)
#endif

NUMKONG_INLINE int nk_probe_haswell_(int value) { return value; }

#if defined(__clang__)
#pragma clang attribute pop
#endif
#endif // NUMKONG_TARGET_HASWELL

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_X8664_HASWELL_
#endif // NUMKONG_ARCH_X8664_
"""))
example(rejects = "capability_guards_shaped", path = "include/numkong/probe/haswell.h", text = _kernel_header("include/numkong/probe/haswell.h", r"""#if NUMKONG_ARCH_X8664_
#if NUMKONG_ARCH_X8664_HASWELL_

#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("avx2"))), apply_to = function)
#endif

#if defined(__cplusplus)
extern "C" {
#endif

NUMKONG_INLINE int nk_probe_haswell_(int value) { return value; }

#if NUMKONG_TARGET_HASWELL
NUMKONG_INLINE int nk_probe_twice_haswell_(int value) { return nk_probe_haswell_(value) * 2; }
#endif // NUMKONG_TARGET_HASWELL

#if defined(__cplusplus)
} // extern "C"
#endif

#if defined(__clang__)
#pragma clang attribute pop
#endif

#endif // NUMKONG_ARCH_X8664_HASWELL_
#endif // NUMKONG_ARCH_X8664_
"""))
example(rejects = "capability_guards_shaped", path = "include/numkong/probe/haswell.h", text = _kernel_header("include/numkong/probe/haswell.h", r"""#if NUMKONG_ARCH_X8664_
#if NUMKONG_ARCH_X8664_HASWELL_

#if defined(__cplusplus)
extern "C" {
#endif

#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("avx2"))), apply_to = function)
#endif

#if NUMKONG_TARGET_HASWELL
NUMKONG_INLINE int nk_probe_haswell_(int value) { return value; }
#endif // NUMKONG_TARGET_HASWELL

#if defined(__clang__)
#pragma clang attribute pop
#endif

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_X8664_HASWELL_
#endif // NUMKONG_ARCH_X8664_
"""))
example(rejects = "capability_guards_shaped", path = "include/numkong/probe/haswell.h", text = _kernel_header("include/numkong/probe/haswell.h", r"""#if defined(__cplusplus)
extern "C" {
#endif

#if NUMKONG_ARCH_X8664_
#if NUMKONG_ARCH_X8664_HASWELL_

#if NUMKONG_TARGET_HASWELL
NUMKONG_INLINE int nk_probe_haswell_(int value) { return value; }
#endif // NUMKONG_TARGET_HASWELL

#endif // NUMKONG_ARCH_X8664_HASWELL_
#endif // NUMKONG_ARCH_X8664_

#if defined(__cplusplus)
} // extern "C"
#endif
"""))
example(rejects = "capability_guards_shaped", path = "include/numkong/probe/haswell.h", text = _kernel_header("include/numkong/probe/haswell.h", r"""#if NUMKONG_ARCH_X8664_
#include "numkong/types.h"
#endif // NUMKONG_ARCH_X8664_
"""))
example(rejects = "capability_guards_shaped", path = "include/numkong/probe/haswell.h", text = _kernel_header("include/numkong/probe/haswell.h", r"""#if NUMKONG_ARCH_X8664_
#if NUMKONG_ARCH_X8664_HASWELL_
NUMKONG_API int nk_probe_haswell(int value) { return value; }
#endif // NUMKONG_ARCH_X8664_HASWELL_
#endif // NUMKONG_ARCH_X8664_
"""))
example(rejects = "capability_guards_shaped", path = "include/numkong/probe/skylake.h", text = _kernel_header("include/numkong/probe/skylake.h", r"""#if NUMKONG_ARCH_X8664_
#if NUMKONG_ARCH_X8664_HASWELL_
NUMKONG_INLINE int nk_probe_skylake_(int value) { return value; }
#endif // NUMKONG_ARCH_X8664_HASWELL_
#endif // NUMKONG_ARCH_X8664_
"""))
example(rejects = "capability_guards_shaped", path = "include/numkong/probe/hopper.cuh", text = _kernel_header("include/numkong/probe/hopper.cuh", r"""#if NUMKONG_ARCH_CUDA_
#if NUMKONG_ARCH_CUDA_HOPPER_
#if NUMKONG_TARGET_HOPPER
#if NUMKONG_TARGET_BLACKWELL
NUMKONG_INLINE int nk_probe_hopper_(int value) { return value; }
#endif // NUMKONG_TARGET_BLACKWELL
#endif // NUMKONG_TARGET_HOPPER
#endif // NUMKONG_ARCH_CUDA_HOPPER_
#endif // NUMKONG_ARCH_CUDA_
"""))
example(rejects = "capability_guards_shaped", path = "include/numkong/probe/haswell.h", text = _kernel_header("include/numkong/probe/haswell.h", r"""#if NUMKONG_ARCH_ARM64_
#if NUMKONG_ARCH_ARM64_HASWELL_
#if NUMKONG_TARGET_HASWELL
NUMKONG_INLINE int nk_probe_haswell_(int value) { return value; }
#endif // NUMKONG_TARGET_HASWELL
#endif // NUMKONG_ARCH_ARM64_HASWELL_
#endif // NUMKONG_ARCH_ARM64_
"""))
example(rejects = "capability_guards_shaped", path = "include/numkong/probe/ampere.cuh", text = _kernel_header("include/numkong/probe/ampere.cuh", r"""#if NUMKONG_ARCH_CUDA_
#if NUMKONG_ARCH_CUDA_AMPERE_

#if NUMKONG_TARGET_AMPERE || NUMKONG_TARGET_HOPPER
static __global__ void __launch_bounds__(nk_probe_threads_ampere_k, 1) nk_probe_ampere_kernel_(int *value) {}
#endif // NUMKONG_TARGET_AMPERE || NUMKONG_TARGET_HOPPER

#endif // NUMKONG_ARCH_CUDA_AMPERE_
#endif // NUMKONG_ARCH_CUDA_
"""))
example(rejects = "capability_guards_shaped", path = "include/numkong/probe/ampere.cuh", text = _kernel_header("include/numkong/probe/ampere.cuh", r"""#if NUMKONG_ARCH_CUDA_
#if NUMKONG_ARCH_CUDA_AMPERE_

#if NUMKONG_TARGET_HOPPER
static __global__ void __launch_bounds__(nk_probe_threads_ampere_k, 1) nk_probe_ampere_kernel_(int *value) {}
#endif // NUMKONG_TARGET_HOPPER

#endif // NUMKONG_ARCH_CUDA_AMPERE_
#endif // NUMKONG_ARCH_CUDA_
"""))
example(rejects = "capability_guards_shaped", path = "include/numkong/probe/cdna3.cuh", text = _kernel_header("include/numkong/probe/cdna3.cuh", r"""#if NUMKONG_ARCH_ROCM_
#if NUMKONG_ARCH_ROCM_CDNA3_

#if NUMKONG_TARGET_CDNA3
static __global__ void __launch_bounds__(nk_probe_threads_cdna3_k, 1) nk_probe_cdna3_kernel_(int *value) {}
#endif // NUMKONG_TARGET_CDNA3

NUMKONG_DEVICE int nk_probe_cdna3_(int value) { return value; }

#endif // NUMKONG_ARCH_ROCM_CDNA3_
#endif // NUMKONG_ARCH_ROCM_
"""))
example(rejects = "capability_guards_shaped", path = "include/numkong/probe/rocm.cuh", text = _kernel_header("include/numkong/probe/rocm.cuh", r"""#if NUMKONG_ARCH_ROCM_
#if NUMKONG_TARGET_ROCM
static __global__ void __launch_bounds__(nk_probe_threads_rocm_k, 1) nk_probe_rocm_kernel_(int *value) {}
#endif // NUMKONG_TARGET_CUDA
#endif
"""))
example(rejects = "capability_guards_shaped", path = "include/numkong/probe/simt.cuh", text = _kernel_header("include/numkong/probe/simt.cuh", r"""#if NUMKONG_ARCH_CUDA_ || NUMKONG_ARCH_ROCM_
#if NUMKONG_TARGET_CUDA
NUMKONG_INLINE int nk_probe_simt_(int value) { return value; }
#endif // NUMKONG_TARGET_CUDA
#endif // NUMKONG_ARCH_CUDA_ || NUMKONG_ARCH_ROCM_
"""))

RUNTIME_DECLARATION = r'^(extern\s+"C"\s+)?(NUMKONG_[A-Z_]+|static|inline)\s[^(=;]*[^A-Za-z0-9_]nk_[a-z0-9_]+\s*\('

def _dispatch_masks_list_their_kernels(c):
    """Each capability list names exactly the tiers its kernel array compiles, as dispatch indexes the
    array by counting the list's bits."""
    raw = c.lines()
    arrays = {}
    current = ""
    collecting = False
    entries = ""
    reports = []
    for index in range(len(raw)):
        text = raw[index]
        opened = re.search(r"static nk_kernel_punned_t const [a-z0-9_]+\[\] = \{", text)
        if opened != None:
            current = re.sub(r"^.*const ([a-z0-9_]+)\[\].*$", r"\1", text)
            arrays[current] = ["serial"] if current == "cpu" else []
            continue
        if current != "":
            if re.search(r"#if NUMKONG_TARGET_[A-Z0-9]+", text) != None:
                arrays[current].append(re.sub(r"^.*#if NUMKONG_TARGET_([A-Z0-9]+).*$", r"\1", text).lower())
            if re.match(r"\s*\};", text) != None:
                current = ""
            continue
        if re.search(r"lists\[nk_capability_groups_k\] = \{", text) != None:
            collecting = True
            entries = ""
            continue
        if not collecting:
            continue
        if re.match(r"\s*\};", text) == None:
            entries += " " + text
            continue
        collecting = False
        for entry in re.findall(r"\{[^{}]*\}", entries):
            name = re.sub(r"^.*[^a-z0-9_]([a-z0-9_]+)\s*\}$", r"\1", entry)
            listed = sorted([re.sub(r"^nk_cap_([a-z0-9]+)_k$", r"\1", bit) for bit in re.findall(r"nk_cap_[a-z0-9]+_k", entry)])
            compiled = sorted(arrays.get(name, []))
            if listed != compiled:
                reports.append("line %d: %s lists %s for kernels %s" % (index + 1, name, listed, compiled))
        arrays = {}
    if not reports:
        return []
    return [c.deny(reports, "%s lists capabilities that differ from the tiers its kernel array compiles; dispatch picks a\n" % c.path() +
                            "            kernel by counting the list's bits, so every listed bit needs its #if NUMKONG_TARGET_ entry:")]

check("dispatch_masks_list_their_kernels", _dispatch_masks_list_their_kernels, paths = ["src/dispatch/*.c"], when = "always")
example(rejects = "dispatch_masks_list_their_kernels", path = "src/dispatch/probe.c", text = source_file("src/dispatch/probe.c", r"""static nk_capability_kernels_t const *nk_probe_capabilities(void) {
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        (nk_kernel_punned_t)&nk_probe_serial,
#if NUMKONG_TARGET_NEON
        (nk_kernel_punned_t)&nk_probe_neon,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k, cpu},
    };
    return lists;
}
"""))
example(accepts = "dispatch_masks_list_their_kernels", path = "src/dispatch/probe.c", text = source_file("src/dispatch/probe.c", r"""static nk_capability_kernels_t const *nk_probe_capabilities(void) {
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        (nk_kernel_punned_t)&nk_probe_serial,
#if NUMKONG_TARGET_NEON
        (nk_kernel_punned_t)&nk_probe_neon,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON, cpu},
    };
    return lists;
}
"""))

def _runtime_guards_match_declarations(c):
    gpu_capabilities = "|".join([name for name, architecture in c.fact("capability_architectures").items()
                                 if architecture in ["CUDA", "ROCM", "METAL"]])
    misguarded = []
    guard = {}
    guard_line = {}
    depth = 0
    for number, text in _hit_texts(c, ["if", "elif", "endif", "declaration"]).items():
        if c.has("if", number):
            depth += 1
            guard[depth] = text
            guard_line[depth] = number
            continue
        if c.has("elif", number):
            guard[depth] = text
            guard_line[depth] = number
            continue
        if c.has("endif", number):
            depth -= 1
            continue
        if depth <= 0:
            continue
        match = re.match(RUNTIME_DECLARATION, text)
        if not (c.is_added(number) or c.is_added(guard_line.get(depth, 0))):
            continue
        name = re.sub(r".*[^a-z0-9_]", "", re.sub(r"\s*\($", "", match.group(0), 1), 1)
        service = re.search("allocator|memory_|stream_|event|count_devices|capabilities_(detected|compiled|enabled)", name) != None
        if service and re.search("NUMKONG_TARGET_(CUDA|ROCM|METAL)([^A-Za-z0-9_]|$)", guard.get(depth, "")):
            misguarded.append("line %d: service %s under %s" % (number, name, guard[depth]))
        elif not service and re.search("_(" + gpu_capabilities + ")$", name) and re.search("NUMKONG_ARCH_(CUDA|ROCM|METAL)_", guard.get(depth, "")):
            misguarded.append("line %d: kernel %s under %s" % (number, name, guard[depth]))
    if not misguarded:
        return []
    return [c.deny(misguarded, "%s guards a declaration by the wrong family; runtime services sit under NUMKONG_ARCH_<VENDOR>_,\n" % c.path() +
                               "            kernel declarations and dispatch entries under NUMKONG_TARGET_<CAPABILITY>:")]

check("runtime_guards_match_declarations", _runtime_guards_match_declarations,
      paths = ["c/numkong/*.h", "include/numkong/*.h", "include/numkong/*.cuh", "src/*.c", "src/dispatch/*.c"], exclude = KERNEL_HEADERS,
      patterns = {"if": r"^\s*#\s*if", "elif": r"^\s*#\s*elif", "endif": r"^\s*#\s*endif", "declaration": RUNTIME_DECLARATION},
      unless = ["endif"])
example(rejects = "runtime_guards_match_declarations", path = "c/numkong/probe.h", text = source_file("c/numkong/probe.h", r"""#if NUMKONG_TARGET_CUDA
NUMKONG_API int nk_probe_stream_init_cuda(void **stream);
#endif
"""))
example(rejects = "runtime_guards_match_declarations", path = "c/numkong/probe.h", text = source_file("c/numkong/probe.h", r"""#if NUMKONG_ARCH_CUDA_
NUMKONG_API int nk_probe_f32_hopper(int value);
#endif
"""))
example(accepts = "runtime_guards_match_declarations", path = "c/numkong/probe.h", text = source_file("c/numkong/probe.h", r"""#if NUMKONG_ARCH_CUDA_
NUMKONG_API int nk_probe_stream_init_cuda(void **stream);
#endif

#if NUMKONG_TARGET_HOPPER
NUMKONG_API int nk_probe_f32_hopper(int value);
#endif
"""))
example(accepts = "runtime_guards_match_declarations", path = "c/numkong/probe.h", text = source_file("c/numkong/probe.h", r"""#if NUMKONG_TARGET_HOPPER // never NUMKONG_TARGET_CUDA here
NUMKONG_API int nk_probe_stream_init_cuda(void **stream);
#endif
"""))

def _backend_includes_no_dispatch_umbrella(c):
    umbrellas = ["%d:%s" % (number, text) for number, text in _hit_texts(c, "umbrella").items() if not c.has("kept", number)]
    if not c.added() or not umbrellas:
        return []
    return [c.deny(umbrellas, "%s includes a dispatch umbrella;\n" % c.path() +
                              "            include the sibling <family>/<isa>.h and call its kernel instead:")]

check("backend_includes_no_dispatch_umbrella", _backend_includes_no_dispatch_umbrella, paths = KERNEL_HEADERS,
      exclude = ["include/numkong/*/serial.h"], view = "raw", when = "always",
      patterns = {"umbrella": r'^#include "numkong/[A-Za-z0-9_]+\.h"', "kept": r'"numkong/(types|metal)\.h"'})
example(rejects = "backend_includes_no_dispatch_umbrella", path = "include/numkong/probe/haswell.h", text = _kernel_header("include/numkong/probe/haswell.h", r"""#include "numkong/dot.h"
"""))
example(accepts = "backend_includes_no_dispatch_umbrella", path = "include/numkong/probe/haswell.h", text = _kernel_header("include/numkong/probe/haswell.h", r"""#include "numkong/types.h"
#include "numkong/dot/haswell.h"
"""))

def _tiers_skip_own_family_header(c):
    prefix = c.setting("project_include_prefix")
    own = "^\\s*#\\s*include\\s*[<\"]" + prefix + "/" + c.path().split("/")[2] + "\\.h[>\"]"
    included = ["line %d: %s" % (hit.line, hit.text.rstrip()) for hit in c.hits("include") if re.search(own, hit.text)]
    if not included:
        return []
    return [c.deny(included, "%s includes its family's public header;\n" % c.path() +
                             "            shared constants and types belong in c/%s/types.h:" % prefix)]

check("tiers_skip_own_family_header", _tiers_skip_own_family_header, paths = KERNEL_HEADERS, patterns = {"include": INCLUDE_LINE})
example(rejects = "tiers_skip_own_family_header", path = "include/@project_include_prefix@/probe/serial.h", text = source_file("include/@project_include_prefix@/probe/serial.h", r"""#include "@project_include_prefix@/probe.h"
"""))
example(accepts = "tiers_skip_own_family_header", path = "include/@project_include_prefix@/probe/serial.h", text = source_file("include/@project_include_prefix@/probe/serial.h", r"""#include "@project_include_prefix@/other.h"
"""))

def _guarded_lines(c, continue_directives_only, skip_defines):
    """Walks the code lines joined across raw backslash continuations, as `[line, text, guards]` outside directives.

    `guards` lists the open conditions, `#else` negating its `#if`; `continue_directives_only` joins only directives.
    """
    code = c.lines(view = "code")
    raw = c.lines()
    walked = []
    guard = {}
    depth = 0
    index = 0
    for _ in range(len(code)):
        if index >= len(code):
            break
        line = index + 1
        text = code[index]
        raw_line = raw[index]
        index += 1
        for _ in range(len(code)):
            if not ((not continue_directives_only or re.match(r"\s*#", text)) and re.search(r"\\\s*$", raw_line) and index < len(code)):
                break
            raw_line = raw[index]
            text = re.sub(r"\\\s*$", " ", text, 1) + " " + code[index]
            index += 1
        if skip_defines and re.match(r"\s*#\s*define", text):
            continue
        if re.match(r"\s*#\s*if", text):
            depth += 1
            guard[depth] = re.sub(r"^\s*#\s*if(n?def)?\s*", "", text, 1)
            continue
        if re.match(r"\s*#\s*elif", text):
            guard[depth] = re.sub(r"^\s*#\s*elif\s*", "", text, 1)
            continue
        if re.match(r"\s*#\s*else", text):
            guard[depth] = "!(" + guard.get(depth, "") + ")"
            continue
        if re.match(r"\s*#\s*endif", text):
            depth -= 1
            continue
        if re.match(r"\s*#", text):
            continue
        walked.append([line, text, [guard.get(level, "") for level in range(1, depth + 1)]])
    return walked

def _gpu_kernels_under_their_own_target(c):
    if not c.added() or not c.hit_lines("gpu"):
        return []
    prefix = c.setting("macro_prefix")
    own = ""
    if c.path().startswith(c.setting("include_root") + "/") and "/" in c.path()[len(c.setting("include_root")) + 1:]:
        own = prefix + "_TARGET_" + _capability(c).upper()
    misplaced = []
    for walked in _guarded_lines(c, False, True):
        text = walked[1]
        if not (re.search(r"(^|[^A-Za-z0-9_])__global__([^A-Za-z0-9_]|$)", text) or
                (re.search(r"(^|[^A-Za-z0-9_])(__device__|__constant__)([^A-Za-z0-9_]|$)", text) and
                 not re.search("__(force|no)inline__", text) and re.search(r"^[^(]*(\[|=)", text))):
            continue
        targets = 0
        target = ""
        for condition in walked[2]:
            if not re.search(prefix + "_TARGET_", condition):
                continue
            targets += 1
            target = re.sub(" $", "", re.sub(r"\s+", " ", condition), 1)
        if own != "":
            wrong = not targets
        else:
            wrong = targets > 1 or (targets > 0 and not re.search("^" + prefix + "_TARGET_[A-Z0-9]+$", target))
        if wrong:
            misplaced.append("line %d: under %s: %s" % (walked[0], target if targets else "no target", text))
    if not misplaced:
        return []
    return [c.deny(misplaced, "%s defines a GPU kernel or table outside its own #if %s;\n" % (c.path(), own if own else prefix + "_TARGET_<CAPABILITY>") +
                              "            each generation file wraps the shared device bodies in its own kernels and tables, under its target alone:")]

check("gpu_kernels_under_their_own_target", _gpu_kernels_under_their_own_target,
      paths = ["include/numkong/*.cuh", "include/numkong/*/*.cuh"], when = "always", patterns = {"gpu": "__global__|__device__|__constant__"})
example(rejects = "gpu_kernels_under_their_own_target", path = "include/numkong/probe/simt.cuh", text = _kernel_header("include/numkong/probe/simt.cuh", r"""#if NUMKONG_ARCH_CUDA_ || NUMKONG_ARCH_ROCM_
static __global__ void __launch_bounds__(nk_probe_threads_simt_k, 1) nk_probe_simt_kernel_(int *value) {}
#endif // NUMKONG_ARCH_CUDA_ || NUMKONG_ARCH_ROCM_
"""))
example(rejects = "gpu_kernels_under_their_own_target", path = "include/numkong/cuda.cuh", text = source_file("include/numkong/cuda.cuh", r"""#if NUMKONG_TARGET_CUDA || NUMKONG_TARGET_AMPERE
static __global__ void __launch_bounds__(nk_probe_threads_cuda_k, 1) nk_probe_cuda_kernel_(int *value) {}
#endif // NUMKONG_TARGET_CUDA || NUMKONG_TARGET_AMPERE
"""))
example(rejects = "gpu_kernels_under_their_own_target", path = "include/numkong/cuda.cuh", text = source_file("include/numkong/cuda.cuh", r"""#if NUMKONG_TARGET_CUDA
#if NUMKONG_TARGET_AMPERE
static __device__ int nk_probe_table_cuda_[4] = {1, 2, 3, 4};
#endif // NUMKONG_TARGET_AMPERE
#endif // NUMKONG_TARGET_CUDA
"""))
example(accepts = "gpu_kernels_under_their_own_target", path = "include/numkong/cuda.cuh", text = source_file("include/numkong/cuda.cuh", r"""#if NUMKONG_TARGET_CUDA
static __device__ int nk_probe_table_cuda_[4] = {1, 2, 3, 4};
static __global__ void __launch_bounds__(nk_probe_threads_cuda_k, 1) nk_probe_cuda_kernel_(int *value) {}
#endif // NUMKONG_TARGET_CUDA
"""))

def _gpu_targets_hold_launches_only(c):
    if not c.added() or not c.hit_lines("device"):
        return []
    misplaced = []
    for walked in _guarded_lines(c, True, False):
        if re.match(r"\s*NUMKONG_DEVICE\s", walked[1]) and any(["NUMKONG_TARGET_" in condition for condition in walked[2]]):
            misplaced.append("line %d: building block inside a target: %s" % (walked[0], walked[1]))
    if not misplaced:
        return []
    return [c.deny(misplaced, "%s puts a GPU kernel outside every #if NUMKONG_TARGET_ region or a building block inside one;\n" % c.path() +
                              "            kernels, the tables only they read and their launchers go under the targets that launch them,\n" +
                              "            NUMKONG_DEVICE helpers at the vendor's scope above:")]

check("gpu_targets_hold_launches_only", _gpu_targets_hold_launches_only, paths = ["include/numkong/*/*.cuh"], when = "always",
      patterns = {"device": r"^\s*NUMKONG_DEVICE\s"})
example(rejects = "gpu_targets_hold_launches_only", path = "include/numkong/probe/ampere.cuh", text = _kernel_header("include/numkong/probe/ampere.cuh", r"""#if NUMKONG_ARCH_CUDA_
#if NUMKONG_ARCH_CUDA_AMPERE_

#if NUMKONG_TARGET_AMPERE
NUMKONG_DEVICE int nk_probe_ampere_(int value) { return value; }
#endif // NUMKONG_TARGET_AMPERE

#endif // NUMKONG_ARCH_CUDA_AMPERE_
#endif // NUMKONG_ARCH_CUDA_
"""))

check("cuda_headers_stay_c", paths = ["include/numkong/*.cuh", "include/numkong/*/*.cuh"], unless = ["extern"],
      patterns = {"construct": r"(^|[^A-Za-z0-9_])(template\s*<|class\s+[A-Za-z_]|namespace\s|auto\s+[A-Za-z_*&]|nullptr|new\s+[A-Za-z_]|delete\s|std::|constexpr\s|noexcept|public:|private:|protected:|operator\s*[^(])|<<<",
                  "extern": r'extern\s+"C"'},
      message = "{path} adds C++, but include/numkong .cuh tiers are C with `extern \"C\"` linkage;\n" +
                "            write C, and launch with cudaLaunchKernel and an explicit dim3 instead of <<< >>>:")
example(rejects = "cuda_headers_stay_c", path = "include/numkong/probe.cuh", text = source_file("include/numkong/probe.cuh", r"""template <typename type_> struct probe;
"""))
example(accepts = "cuda_headers_stay_c", path = "include/numkong/probe.cuh", text = source_file("include/numkong/probe.cuh", r"""/* No template <typename> or std:: here, and no nullptr either. */
extern "C" void nk_probe_cuda(void);
"""))

check("gpu_runtime_through_helpers", paths = ["include/numkong/*/*.cuh", "include/numkong/*/metal.h"], unless = ["waiver"],
      patterns = {"runtime": r"(^|[^A-Za-z0-9_])(cuda|hip)(Malloc\w*|Free\w*|HostAlloc|HostMalloc|StreamSynchronize|DeviceSynchronize|EventSynchronize|Memcpy|MemcpyToSymbol\w*)\s*\(|\bwaitUntilCompleted\b",
                  "waiver": r"nk-nolint: runtime"},
      message = "{path} allocates, waits or copies through the runtime directly; call the helpers in\n" +
                "            include/numkong/cuda.cuh, rocm.cuh or metal.h, which keep these out of execution:")
example(rejects = "gpu_runtime_through_helpers", path = "include/numkong/probe/cuda.cuh", text = _kernel_header("include/numkong/probe/cuda.cuh", r"""#if NUMKONG_ARCH_CUDA_
#if NUMKONG_TARGET_CUDA
NUMKONG_API void nk_probe_cuda(void *stream) { cudaStreamSynchronize((cudaStream_t)stream); }
#endif // NUMKONG_TARGET_CUDA
#endif // NUMKONG_ARCH_CUDA_
"""))
example(accepts = "gpu_runtime_through_helpers", path = "include/numkong/probe/cuda.cuh", text = _kernel_header("include/numkong/probe/cuda.cuh", r"""#if NUMKONG_ARCH_CUDA_
#if NUMKONG_TARGET_CUDA
NUMKONG_API void nk_probe_cuda(void *stream) { cudaMemcpyAsync(0, 0, 0, cudaMemcpyDeviceToDevice, (cudaStream_t)stream); }
#endif // NUMKONG_TARGET_CUDA
#endif // NUMKONG_ARCH_CUDA_
"""))

check("launches_report_status", paths = ["src/*.cu", "src/*.hip"], patterns = {"launch": "<<<"},
      message = "{path} launches with <<< >>>, which loses the launch status; call the vendor's launch API:")
example(rejects = "launches_report_status", path = "src/capabilities/probe.cu", text = source_file("src/capabilities/probe.cu", r"""void probe(void) { nk_probe_simt_kernel_<<<1, 32>>>(); }
"""))
example(accepts = "launches_report_status", path = "src/capabilities/probe.cu", text = source_file("src/capabilities/probe.cu", r"""/* Never <<< >>>, which drops the status. */
void probe(void) { cudaLaunchKernel(kernel, grid, block, arguments, 0, stream); }
"""))

GLOBAL_KERNEL = r"(^|[^A-Za-z0-9_])__global__([^A-Za-z0-9_]|$)"

def _kernels_bounded_by_named_widths(c):
    if not c.added() or not c.hit_lines("global"):
        return []
    unbounded = []
    start = 0
    touched = False
    declaration = ""
    for number, text in enumerate(c.lines(view = "code"), 1):
        if c.has("global", number):
            start = number
            touched = False
            declaration = ""
        if not start:
            continue
        touched = touched or c.is_added(number)
        declaration += " " + text
        if not re.search("[{;]", text):
            continue
        declaration = re.sub(r"[\s\\]+", " ", declaration)
        if touched and not re.search(r"__launch_bounds__\( *[a-z][a-z0-9_#]*_k *(, *([a-z][a-z0-9_#]*_k|[0-9]+) *)?\)", declaration):
            unbounded.append("%d:%s" % (start, declaration[:160]))
        start = 0
    if not unbounded:
        return []
    return [c.deny(unbounded, "%s declares a kernel without a named launch width; write\n" % c.path() +
                              "            `static __global__ void __launch_bounds__(<family>_threads_<tier>_k)`, the constant its launch passes:")]

check("kernels_bounded_by_named_widths", _kernels_bounded_by_named_widths,
      paths = ["include/numkong/*.cuh", "include/numkong/*/*.cuh", "src/*.cu", "src/*.hip"], when = "always",
      patterns = {"global": GLOBAL_KERNEL})
example(rejects = "kernels_bounded_by_named_widths", path = "include/numkong/probe.cuh", text = source_file("include/numkong/probe.cuh", r"""static __global__ void nk_probe_cuda_kernel_(nk_size_t count) {}
"""))
example(rejects = "kernels_bounded_by_named_widths", path = "include/numkong/probe.cuh", text = source_file("include/numkong/probe.cuh", r"""static __global__ void __launch_bounds__(256) nk_probe_cuda_kernel_(nk_size_t count) {}
"""))
example(rejects = "kernels_bounded_by_named_widths", path = "include/numkong/probe.cuh", text = source_file("include/numkong/probe.cuh", r"""static __global__ void __launch_bounds__(nk_probe_warps_k * 32) nk_probe_cuda_kernel_(nk_size_t count) {}
"""))
example(accepts = "kernels_bounded_by_named_widths", path = "include/numkong/probe.cuh", text = source_file("include/numkong/probe.cuh", r"""/* Every __global__ here declares its width. */
static __global__ void __launch_bounds__(nk_probe_threads_cuda_k) nk_probe_cuda_kernel_(nk_size_t count) {}
static __global__ void __launch_bounds__(nk_probe_threads_cuda_k, nk_probe_blocks_cuda_k)
    nk_probe_resident_cuda_kernel_(nk_size_t count) {}
static __global__ void __launch_bounds__(nk_probe_threads_cuda_k, 1) nk_probe_single_cuda_kernel_(void) {}
static __global__
__launch_bounds__(nk_probe_threads_cuda_k,
                  nk_probe_blocks_cuda_k) void nk_probe_wrapped_cuda_kernel_(nk_size_t count) {}
"""))

check("cpython_format_shortcuts_absent", paths = ["python/*.c", "python/*.h"],
      patterns = {"shortcut": r"\b(Py_BuildValue|PyArg_Parse[A-Za-z]*|PyArg_UnpackTuple|PyObject_CallFunction|PyObject_CallMethod)\s*\("},
      message = "{path} calls a format-string shortcut of the CPython API; parse METH_FASTCALL arguments by hand,\n" +
                "            build tuples with PyTuple_Pack and PyLong_From*, and call with PyObject_CallOneArg:")
example(rejects = "cpython_format_shortcuts_absent", path = "python/probe.c", text = source_file("python/probe.c", r"""static PyObject *probe(PyObject *type, Py_ssize_t width) { return PyObject_CallFunction(type, "n", width); }
"""))
example(accepts = "cpython_format_shortcuts_absent", path = "python/probe.c", text = source_file("python/probe.c", r"""/* Built by hand rather than with Py_BuildValue("(nn)", ...). */
static PyObject *probe(PyObject *type, PyObject *width) { return PyObject_CallFunctionObjArgs(type, width, NULL); }
"""))

def _vendor_tested_only_in_kernels(c):
    towers = []
    if c.path().endswith("/simt.cuh"):
        towers = ["%d:%s" % (number, text) for number, text in _hit_texts(c, "tower", "added").items()]
    denials = []
    if towers:
        denials = [c.deny(towers, "%s includes a vendor's header; share code through a generator each vendor expands:" % c.path())]
    tests = ["%d:%s" % (number, text) for number, text in _hit_texts(c, "vendor", "added").items()]
    if not tests:
        return denials
    if c.path().startswith("test/") or c.path().startswith("bench/"):
        return denials + [c.deny(tests, "%s tests the GPU compiler in harness code; use NUMKONG_ARCH_CUDA_ or NUMKONG_ARCH_ROCM_:" % c.path())]
    return denials + [c.deny(tests, "%s tests the GPU compiler; open with NUMKONG_ARCH_CUDA_ or NUMKONG_ARCH_ROCM_:" % c.path())]

check("vendor_tested_only_in_kernels", _vendor_tested_only_in_kernels,
      paths = ["c/numkong/*.h", "include/numkong/*.h", "include/numkong/*/*.h", "include/numkong/*.cuh",
               "include/numkong/*/*.cuh", "src/*.c", "src/*.h", "src/*.cu", "src/*.hip",
               "test/*.h", "test/*.hpp", "test/*.cpp", "test/*.cu", "test/*.cuh", "test/*.hip",
               "bench/*.h", "bench/*.hpp", "bench/*.cpp", "bench/*.cu", "bench/*.cuh", "bench/*.hip"],
      exclude = ["c/numkong/types.h"], patterns = {"vendor": "__CUDACC__|__HIPCC__|__HIP__|__HIP_DEVICE_COMPILE__",
                                                 "tower": r"^\s*#\s*include\s*\"numkong/([a-z0-9_]+/)?(cuda|rocm)\.cuh\""})
example(rejects = "vendor_tested_only_in_kernels", path = "include/numkong/probe/cuda.cuh", text = source_file("include/numkong/probe/cuda.cuh", r"""#if NUMKONG_ARCH_CUDA_
#if defined(__HIP__)
void probe(void) { hipGetLastError(); }
#endif
#endif // NUMKONG_ARCH_CUDA_
"""))
example(rejects = "vendor_tested_only_in_kernels", path = "include/numkong/rocm.cuh", text = source_file("include/numkong/rocm.cuh", r"""#if NUMKONG_ARCH_ROCM_
#if NUMKONG_TARGET_ROCM && defined(__HIP__)
void probe(void) { hipFree(0); }
#endif // NUMKONG_TARGET_ROCM && defined(__HIP__)
#endif // NUMKONG_ARCH_ROCM_
"""))
example(rejects = "vendor_tested_only_in_kernels", path = "include/numkong/probe/simt.cuh", text = source_file("include/numkong/probe/simt.cuh", r"""#if defined(__HIP__)
void probe(void) { __builtin_amdgcn_s_barrier(); }
#endif
"""))
example(rejects = "vendor_tested_only_in_kernels", path = "include/numkong/probe/simt.cuh", text = source_file("include/numkong/probe/simt.cuh", r"""#include "numkong/probe/rocm.cuh"
"""))
example(accepts = "vendor_tested_only_in_kernels", path = "include/numkong/probe/blackwell.cuh", text = source_file("include/numkong/probe/blackwell.cuh", r"""#if NUMKONG_ARCH_CUDA_
#if NUMKONG_ARCH_CUDA_BLACKWELL_
#if NUMKONG_TARGET_BLACKWELL
void probe(void) { __nanosleep(64); }
#endif // NUMKONG_TARGET_BLACKWELL
#endif // NUMKONG_ARCH_CUDA_BLACKWELL_
#endif // NUMKONG_ARCH_CUDA_
"""))
example(rejects = "vendor_tested_only_in_kernels", path = "bench/probe.cpp", text = source_file("bench/probe.cpp", r"""#if defined(__CUDACC__)
int probe();
#endif
"""))
example(rejects = "vendor_tested_only_in_kernels", path = "test/probe.cpp", text = source_file("test/probe.cpp", r"""#if defined(__HIPCC__) || defined(__HIP__)
int probe();
#endif
"""))
example(rejects = "vendor_tested_only_in_kernels", path = "bench/cuda.cuh", text = source_file("bench/cuda.cuh", r"""namespace @project_namespace@::bench {
#if defined(__CUDACC__)
int probe();
#endif
}
"""))
example(accepts = "vendor_tested_only_in_kernels", path = "bench/probe.cpp", text = source_file("bench/probe.cpp", r"""#if NUMKONG_ARCH_CUDA_ || NUMKONG_ARCH_ROCM_
int probe();
#endif
"""))

def _harness_scenarios(c):
    lines = c.lines(view = "code")
    choices = []
    scenario = False
    for number in c.hit_lines(["declaration", "scenario", "choice"]):
        if c.has("declaration", number):
            scenario = c.has("scenario", number)
        if not scenario or not c.has("choice", number):
            continue
        statement = lines[number - 1]
        if not re.search(r"\b(is_same_v|same_as|dtype\(\))", c.lines(view = "prose")[number - 1]):
            continue
        last = number
        for index in range(number, len(lines)):
            if ")" in statement or ">" in statement or ";" in statement:
                break
            statement += " " + lines[index]
            last += 1
        if any([c.is_added(i) for i in range(number, last + 1)]) and re.search(_concrete_choice, statement):
            choices.append(number)
    if choices:
        return [c.deny(choices, "%s selects a concrete backend or dtype in a shared scenario. Use a capability, a result trait such as\n" % c.path() +
                       "            scalar_t::max_exponent() >= f64_t::max_exponent(), or a separate fixture; never a bare exponent:")]
    return []

_harness_type = r"(host_backend_t|cuda_backend_t|rocm_backend_t|metal_backend_t|(nk::|nk_)?(bf16c?|f(16|32|64)c?|[iu][0-9]+(x[0-9]+)?|u?e[0-9]m[0-9](x2)?|nvfp4|mxint8|mxfp[0-9](e[0-9]m[0-9])?)_t)"
_concrete_choice = r"(is_same_v|same_as)\s*<\s*((typename\s+)?[a-zA-Z_0-9:]+\s*,\s*)?" + _harness_type + r"\s*[,>]|\bdtype\(\)\s*[!=]=\s*nk_\w+_k\b"
check("harness_scenarios", _harness_scenarios, paths = within(["test"], [".hpp", ".cpp", ".cu", ".hip"]),
      when = "always", patterns = {
          "scenario": r"^(static\s+|inline\s+)*(error_stats_t|void|bool|case_result_t)\s+(test|check)_[a-z0-9_]+\(",
          "declaration": r"^[a-zA-Z_}]",
          "choice": r"\b(is_same_v|same_as)\b|\bdtype\(\)\s*[!=]=",
      })

def _scenario(body):
    return source_file("test/probe.cpp", "void test_probe() {\n" + body + "\n}\n")

example(rejects = "harness_scenarios", path = "test/probe.cpp", text = _scenario("    if constexpr (std::is_same_v<backend_type_, host_backend_t>) run();"))
example(rejects = "harness_scenarios", path = "test/probe.cpp",
        head = _scenario("    if constexpr (std::is_same_v<scalar_t,\n                                 gradient_t>) run();"),
        text = _scenario("    if constexpr (std::is_same_v<scalar_t,\n                                 f32_t>) run();"))
example(accepts = "harness_scenarios", path = "test/probe.cpp", text = _scenario("    if constexpr (std::is_same_v<scalar_t, gradient_t>) run();"))
example(accepts = "harness_scenarios", path = "test/probe.cpp", text = source_file("test/probe.cpp", "void run_probe_cases() { bind<host_backend_t, f32_t>(); }\n"))
example(rejects = "harness_scenarios", path = "test/probe.cpp", text = _scenario("    if constexpr (scalar_type_::dtype() == nk_bf16_k) run();"))
example(accepts = "harness_scenarios", path = "test/probe.cpp", text = _scenario("    if constexpr (std::numeric_limits<scalar_t>::has_quiet_NaN) run();"))

example(rejects = "harness_scenarios", path = "test/probe.cpp", text = _scenario("    if constexpr (std::same_as<typename scalar_type_::gradient_t, f32_t>) run();"))
example(accepts = "harness_scenarios", path = "test/probe.cpp", text = source_file("test/probe.cpp", r"""void test_probe() {}
void test_other();
void run_probe_cases() {
    if constexpr (std::is_same_v<scalar_t, f32_t>) bind();
}
"""))
example(accepts = "harness_scenarios", path = "test/probe.cpp", text = _scenario("    compare(\"std::is_same_v<scalar_t, f32_t>\");"))

def _registration_paths_unmixed(c):
    if not c.added() or not c.hit_lines("opener"):
        return []
    prefix = c.setting("project_namespace_alias")
    generations = "|".join(c.setting("generation_suffixes"))
    mixed = []
    collecting = False
    text = ""
    start = 0
    touched = False
    for number, line in enumerate(c.lines(view = "code"), 1):
        if not collecting and c.has("opener", number):
            collecting = True
            text = ""
            start = number
            touched = False
        if not collecting:
            continue
        text += " " + line
        if c.is_added(number):
            touched = True
        if not ";" in line:
            continue
        collecting = False
        if (touched and re.search("(^|[^A-Za-z0-9_])" + prefix + "_[a-z0-9_]+_best([^A-Za-z0-9_]|$)", text) and
            re.search("(^|[^A-Za-z0-9_])" + prefix + "_[a-z0-9_]+_(" + generations + ")([^A-Za-z0-9_]|$)", text)):
            mixed.append("line %d: %s" % (start, text[:160]))
    if not mixed:
        return []
    return [c.deny(mixed, "%s mixes a dispatch export with a generation kernel in one registration; test each through its own:" % c.path())]

check("registration_paths_unmixed", _registration_paths_unmixed, paths = within(["test", "bench"], [".c", ".h", ".cpp", ".hpp", ".cu", ".cuh", ".hip"]),
      when = "always", patterns = {"opener": r"run_(kernel|test)_case\(|_backend_t const [A-Za-z_0-9]* *\{"})
example(rejects = "registration_paths_unmixed", path = "test/probe.cpp", text = source_file("test/probe.cpp", r"""void run_probe_cases() {
    run_kernel_case("nk_dot_f32_best", test_dot_f32, haswell, cpu_best<nk_dot_f32_best>,
                    nk_dot_f32_haswell);
}
"""))
example(accepts = "registration_paths_unmixed", path = "test/probe.cpp", text = source_file("test/probe.cpp", r"""void run_probe_cases() {
    run_kernel_case("nk_dot_f32_serial", test_dot_f32, serial, nk_dot_f32_serial);
    run_kernel_case("test_dot_f32(cpu_best<nk_dot_f32_best>)", test_dot_f32, serial, cpu_best<nk_dot_f32_best>);
}
"""))

CHAR_POINTER = r"(^|[^A-Za-z0-9_])char(\s+const)?\s*\*"
SIGNED_CHAR_POINTER = r"(^|[^A-Za-z0-9_])(un)?signed\s+char(\s+const)?\s*\*"
# A string literal a pointer is bound to or returns, on its line or the next, makes it text in any file.
STRING_BINDING = r"(=|return)\s*R?\""

def _kernels_address_bytes_as_nk_byte_t(c):
    text = "(" + "|".join([glob.replace(".", r"\.").replace("*", "[^/]*") for glob in c.setting("text_char_paths")]) + ")"
    signed = re.fullmatch(text, c.path()) != None
    # A whole-file run judges every line; the code view hits every line the literal-blanked one does.
    candidates = [number for number in c.hit_lines("signed" if signed else "char") if not c.ranges() or c.is_added(number)]
    if not c.added() or not candidates:
        return []
    pointer = SIGNED_CHAR_POINTER if signed else CHAR_POINTER
    code = blank(c.lines(view = "code"), "literals")
    raw = c.lines()
    return [c.deny(["+" + raw[number - 1]],
                   "%s:%d addresses bytes through a char pointer; spell byte pointers nk_byte_t (nk_u8_t is for integer data, char only for text)\n" % (c.path(), number) +
                   "            before: char const *row = (char const *)a + i * stride_bytes;\n" +
                   "            after:  nk_byte_t const *row = (nk_byte_t const *)a + i * stride_bytes;")
            for number in candidates if re.search(pointer, code[number - 1]) and
            not re.search(STRING_BINDING, " ".join(code[number - 1:number + 1]))]

check("kernels_address_bytes_as_nk_byte_t", _kernels_address_bytes_as_nk_byte_t, when = "always",
      paths = within(["c/numkong", "include/numkong"], [".c", ".h", ".cpp", ".hpp", ".cu", ".cuh"]),
      patterns = {"char": CHAR_POINTER, "signed": SIGNED_CHAR_POINTER})
example(rejects = "kernels_address_bytes_as_nk_byte_t", path = "include/numkong/probe/serial.h", text = _kernel_header("include/numkong/probe/serial.h", r"""NUMKONG_INLINE nk_f32_t nk_probe_row_serial_(void const *a, nk_size_t i, nk_size_t stride_bytes) {
    char const *row = (char const *)a + i * stride_bytes;
    return *(nk_f32_t const *)row;
}
"""))
example(rejects = "kernels_address_bytes_as_nk_byte_t", path = "include/numkong/probe/serial.h", text = _kernel_header("include/numkong/probe/serial.h", r"""NUMKONG_INLINE nk_f32_t *nk_probe_row_serial_(nk_f32_t *c, nk_size_t i, nk_size_t stride_bytes) {
    return (nk_f32_t *)nk_advance_bytes_((char *)c, i * stride_bytes);
}
"""))
example(rejects = "kernels_address_bytes_as_nk_byte_t", path = "c/numkong/types.h", text = source_file("c/numkong/types.h", r"""NUMKONG_INLINE void nk_probe_clear_(unsigned char *scratch, nk_size_t count) {
    for (nk_size_t index = 0; index != count; ++index) scratch[index] = 0;
}
"""))
example(accepts = "kernels_address_bytes_as_nk_byte_t", path = "include/numkong/probe/serial.h", text = _kernel_header("include/numkong/probe/serial.h", r"""typedef unsigned char nk_byte_t;

NUMKONG_INLINE nk_f32_t nk_probe_row_serial_(void const *a, nk_size_t i, nk_size_t stride_bytes) {
    nk_byte_t const *row = (nk_byte_t const *)a + i * stride_bytes;
    return *(nk_f32_t const *)row;
}
"""))
example(accepts = "kernels_address_bytes_as_nk_byte_t", path = "c/numkong/types.h", text = source_file("c/numkong/types.h", r"""NUMKONG_CONSTEXPR char const *nk_probe_name_(nk_status_t status) { return status ? "failed" : "succeeded"; }
"""))
example(accepts = "kernels_address_bytes_as_nk_byte_t", path = "include/numkong/probe/serial.h", text = _kernel_header("include/numkong/probe/serial.h", r"""NUMKONG_INLINE void nk_probe_row_serial_(void) {
    nk_probe_note_serial_("(char const *)row"); // Once spelled (char *)row.
}
"""))
CHAR_ROW = r"""NUMKONG_INLINE nk_f32_t nk_probe_row_serial_(void const *a, nk_size_t i, nk_size_t stride_bytes) {
    char const *row = (char const *)a + i * stride_bytes;
    return *(nk_f32_t const *)row;
}
"""
example(accepts = "kernels_address_bytes_as_nk_byte_t", path = "include/numkong/probe/serial.h",
        head = _kernel_header("include/numkong/probe/serial.h", CHAR_ROW),
        text = _kernel_header("include/numkong/probe/serial.h", CHAR_ROW).replace("#endif // NUMKONG_TARGET_SERIAL\n",
            "NUMKONG_INLINE nk_f32_t nk_probe_next_serial_(nk_f32_t value) { return value; }\n\n#endif // NUMKONG_TARGET_SERIAL\n"))

example(rejects = "codegen_macros_are_approved", path = "include/numkong/probe/serial.h", text = _kernel_header("include/numkong/probe/serial.h", r"""#define nk_define_probe_unapproved_(probe_fn) \
    NUMKONG_INLINE void probe_fn(void) {}
"""))
example(accepts = "codegen_macros_are_approved", path = "include/numkong/probe/serial.h", text = _kernel_header("include/numkong/probe/serial.h", r"""#define nk_define_dot_(probe_fn) \
    NUMKONG_INLINE void probe_fn(void) {}
"""))
example(rejects = "template_parameter_names", path = "include/numkong/probe.metal", text = source_file("include/numkong/probe.metal", r"""template <typename stage_t, uint dtype>
struct probe {};
"""))
example(rejects = "template_parameter_names", path = "include/numkong/probe.hpp", text = source_file("include/numkong/probe.hpp", r"""template <typename value_type_,
          unsigned width>
struct probe {};
"""))
example(accepts = "template_parameter_names", path = "include/numkong/probe.metal", text = source_file("include/numkong/probe.metal", r"""template <typename stage_type_, uint dtype_>
struct probe {
    using stage_t = stage_type_;
    static constexpr uint dtype = dtype_;
};
"""))
example(rejects = "test_bodies_quiet", path = "test/probe.cpp", text = source_file("test/probe.cpp", r"""void test_probe() { fmt::println("probe passed"); }
"""))
example(rejects = "test_bodies_quiet", path = "test/probe.cpp", text = source_file("test/probe.cpp", r"""void test_probe() { std::cout << "probe passed\n"; }
"""))
example(accepts = "test_bodies_quiet", path = "test/probe.cpp", text = source_file("test/probe.cpp", r"""/* A passing body never calls printf() or fmt::println(). */
void test_probe() { fmt::println(stderr, "probe failed"); }
"""))
example(accepts = "test_bodies_quiet", path = "test/main_cpu.cpp", text = source_file("test/main_cpu.cpp", r"""void print_summary() { fmt::println("All tests passed."); }
"""))
def _release_files(version, stale = None):
    """Every version site a release stamps at one version, with `stale` as `[path, old, new]` editing one site."""
    major, minor, patch = version.split("-")[0].split(".")
    platforms = ["darwin-arm64", "darwin-x64", "linux-arm64", "linux-x64", "win32-arm64", "win32-x64"]
    files = {
        "VERSION": version + "\n",
        "Cargo.toml": "[package]\nname = \"numkong\"\nversion = \"%s\"\n" % version,
        "pixi.toml": "[workspace]\nversion = \"%s\"\n\n[package]\nversion = \"%s\"\n" % (version, version),
        "mojo/pixi.toml": "[package]\nversion = \"%s\"\n" % version,
        "mojo/numkong/library.mojo": "comptime BINDING_MAJOR = %s\n" % major,
        "mojo/README.md": "tag = \"v%s\"\n" % version,
        "package.json": ("{\n  \"name\": \"numkong\",\n  \"version\": \"%s\",\n  \"optionalDependencies\": {\n" % version +
                         "".join(["    \"@numkong/%s\": \"%s\",\n" % (platform, version) for platform in platforms]) + "  }\n}\n"),
        "c/numkong/types.h": "#define NUMKONG_VERSION_MAJOR %s\n#define NUMKONG_VERSION_MINOR %s\n#define NUMKONG_VERSION_PATCH %s\n" % (major, minor, patch),
        "Package.swift": ("let release = \"https://github.com/ashvardanian/NumKong/releases/download/v%s\"\n" % version +
                          "let checksum = \"%s\"\n" % ("a" * 64)),
    }
    for platform in platforms:
        files["javascript/@numkong-%s/package.json" % platform] = "{\n  \"name\": \"@numkong/%s\",\n  \"version\": \"%s\",\n}\n" % (platform, version)
    if stale:
        files[stale[0]] = files[stale[0]].replace(stale[1], stale[2])
    return files

example(accepts = "message_release", files = _release_files("8.1.0-rc.9"), message = "Release: v8.1.0-rc.9\n")
example(rejects = "message_release", files = _release_files("8.1.0-rc.9", ["javascript/@numkong-win32-x64/package.json", "8.1.0-rc.9", "8.1.0-rc.8"]), message = "Release: v8.1.0-rc.9\n")
example(rejects = "message_release", files = _release_files("8.1.0", ["c/numkong/types.h", "MINOR 1", "MINOR 0"]), message = "Release: v8.1.0\n")
example(rejects = "message_release", files = _release_files("8.1.0", ["Package.swift", "a" * 64, "0" * 64]), message = "Release: v8.1.0\n")
example(rejects = "message_subject", files = _release_files("8.1.0"), message = "Make: Bump the version\n")

check("statuses_checked_in_release", paths = ["include/*.hpp", "cpp/*.hpp"], view = "code",
      patterns = {"asserted": r"\b\w*assert_?\(\s*(succeeded\(|status\s*==)"},
      message = "{path} checks a status only in debug builds, so a release answers wrongly; return it or stop:")
example(rejects = "statuses_checked_in_release", path = "cpp/@project_include_prefix@/probe.hpp", text = source_file("cpp/@project_include_prefix@/probe.hpp", r"""inline void probe(int status) { probe_assert_(status == 0); }
"""))

check("statuses_never_discarded", paths = ["src/*.c"], view = "code",
      patterns = {"discarded": r"\bnk_unused_\(\s*nk_\w+\("},
      message = "{path} discards the status of a call; report it, or chain it behind the earlier one:")
example(rejects = "statuses_never_discarded", path = "src/probe.c", text = source_file("src/probe.c", r"""void probe(void) { nk_unused_(nk_probe_compiled(0)); }
"""))
example(accepts = "statuses_never_discarded", path = "src/probe.c", text = source_file("src/probe.c", r"""void probe(int value) { nk_unused_(value); }
"""))

check("kernel_lookups_checked", paths = ["python/*.c", "javascript/*.c"], view = "code",
      patterns = {"dropped": r"^\s*nk_find_kernel_punned\(.*(,|[^)]\);)\s*$"},
      message = "{path} drops the status of a kernel lookup; pass it to `check_status`:")
example(rejects = "kernel_lookups_checked", path = "python/probe.c", text = source_file("python/probe.c", r"""static void probe(void) {
    nk_find_kernel_punned(kind, dtype, capabilities, &kernel, &capability);
}
"""))
example(accepts = "kernel_lookups_checked", path = "python/probe.c", text = source_file("python/probe.c", r"""static int probe(void) {
    return check_status(
        nk_find_kernel_punned(kind, dtype, capabilities, &kernel, &capability));
}
"""))

# endregion NumKong Rules
