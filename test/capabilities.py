#!/usr/bin/env python3
"""Test capability reporting and narrowing: nk.{cpu,cuda,rocm,metal}_capabilities_{detected,compiled,enabled}.

Capabilities are reported along two independent axes — `detected` (what this CPU can execute)
and `compiled` (what the ISA probes baked into this build) — plus `enabled` (what dispatch uses,
their intersection, which one call can narrow by `capabilities=`).

Conflating the axes is a silent performance cliff rather than a build error, which is how
SIMD-free wheels once shipped with every check green: `detected` is true of the machine no
matter what was compiled in.

Run: python -m pytest test/capabilities.py

File: test/capabilities.py
Author: Ash Vardanian
Date: July 16, 2026
"""

import ast
import inspect
import platform
import re
import sys
from array import array
from collections.abc import Callable
from pathlib import Path

import pytest
from base import GPU, GPU_VENDOR, SETTINGS, open_stream, requires_cuda_or_rocm, requires_gpu, requires_second_gpu

import numkong as nk


BASELINE_BY_MACHINE: dict[tuple[str, ...], nk.Capability] = {
    ("x86_64", "amd64", "x64"): nk.Capability.HASWELL,
    ("arm64", "aarch64"): nk.Capability.NEON,
}
"""The ISA every supported toolchain emits for a given 64-bit architecture. A machine that detects
one of these but did not compile it in has a broken probe, not a slow CPU.
"""


def baseline_for_this_machine() -> nk.Capability | None:
    """The ISA this machine is expected to carry, or None where none is guaranteed."""
    if not sys.maxsize > 2**32:
        return None  # 32-bit targets (i686, armv7) have no guaranteed baseline
    machine = platform.machine().lower()
    for names, baseline in BASELINE_BY_MACHINE.items():
        if machine in names:
            return baseline
    return None


def test_capability_names_match_the_c_table():
    """`Capability` has one member per CPU capability, in bit order, and none for the GPU capabilities.

    A name missing or moved here means the names drifted from the `nk_cap_*_k` bits.
    """
    # fmt: off
    expected = [
        "serial",
        "neon", "neonhalf", "neonbfdot", "neonfhm", "neonsdot", "neonfp8",
        "sve", "svehalf", "svesdot", "svebfdot", "sve2", "sme", "smef64", "smebi32",
        "haswell", "alder", "sierra", "skylake", "icelake", "genoa", "turin", "sapphire", "diamond",
        "sapphireamx", "graniteamx", "diamondamx",
        "rvv", "rvvbf16", "rvvhalf", "rvvbb",
        "v128", "v128relaxed", "powervsx", "loongsonasx", "powermma",
    ]
    # fmt: on
    assert list(nk.Capability.__members__) == [name.upper() for name in expected], "members follow the bit order"


def test_masks_past_this_cpu_are_clamped():
    """A call asking for every capability runs only what this CPU detects and this build compiled.

    Without the clamp in the library's lookup, an ISA that was compiled in but that this CPU lacks
    would point dispatch at instructions the hardware refuses to execute.
    """
    detected, compiled = nk.capabilities_detected_cpu, nk.capabilities_compiled_cpu
    a, b = array("f", [0.25] * 64), array("f", [0.5] * 64)
    assert nk.dot(a, b, capabilities=detected | compiled) == pytest.approx(8.0)
    assert nk.capabilities_enabled_cpu == detected & compiled
    assert nk.Capability.SERIAL in detected & compiled, "the serial fallback is always both detected and compiled in"


BASELINE = baseline_for_this_machine()
"""The ISA this machine is expected to carry, or None where none is guaranteed."""


@pytest.mark.skipif(not SETTINGS.expect_simd, reason="needs NUMKONG_EXPECT_SIMD=1")
@pytest.mark.skipif(BASELINE is None, reason="needs a 64-bit x86 or Arm machine")
@pytest.mark.skipif(
    BASELINE is not None and BASELINE not in nk.capabilities_detected_cpu,
    reason=f"needs a CPU with {BASELINE.name if BASELINE else 'a SIMD baseline'}",
)
def test_compiled_covers_the_baseline_this_machine_detects():
    """A build whose ISA probes failed is scalar, and only `compiled` can see it.

    Skips where there is no SIMD to expect, so genuinely serial targets stay green: a 32-bit
    or exotic arch, or a CPU too old for the baseline. Set `NUMKONG_EXPECT_SIMD=0` to skip a
    deliberately scalar build on a SIMD-capable machine.
    """
    assert BASELINE in nk.capabilities_compiled_cpu, (
        f"this CPU reports {BASELINE.name} but no {BASELINE.name} kernels were compiled in — "
        f"the ISA probes failed at build time and this build is scalar"
    )


@pytest.mark.parametrize("vendor", ["cuda", "rocm", "metal"])
def test_gpu_producers_refuse_an_ordinal_they_do_not_see(vendor: str):
    """Each vendor reports the devices it counts, and raises ValueError past them, or for any in a build without it.

    A GPU it counts synchronizes its default stream, and one it does not refuses to.
    """
    count = getattr(nk, f"count_devices_{vendor}")()
    detected = getattr(nk, f"capabilities_detected_{vendor}")
    enabled = getattr(nk, f"capabilities_enabled_{vendor}")
    compiled = getattr(nk, f"capabilities_compiled_{vendor}")
    for ordinal in (-1, count):
        with pytest.raises(ValueError, match="no device"):
            enabled(ordinal)
        with pytest.raises(ValueError, match="no device"):
            compiled(ordinal)
    if count:
        assert enabled(count - 1) == detected(count - 1) & compiled(count - 1)
        nk.stream_synchronize(enabled(count - 1))
    else:
        with pytest.raises(RuntimeError):
            nk.stream_synchronize(1 << {"cuda": 48, "rocm": 56, "metal": 60}[vendor])


def test_synchronize_on_the_cpu_returns():
    """The CPU has nothing queued, so its synchronization returns at once, and a stream must be a `Stream`."""
    nk.stream_synchronize(nk.capabilities_enabled_cpu)
    nk.stream_synchronize(nk.capabilities_enabled_cpu, stream=None)
    assert nk.stream_synchronize(stream=None, capabilities=nk.capabilities_enabled_cpu) is None
    for handle in ("not a stream", 0):
        with pytest.raises(TypeError):
            nk.stream_synchronize(nk.capabilities_enabled_cpu, stream=handle)


def test_cpu_streams_refuse_a_gpu_mask():
    """A CPU stream, even of one thread, serves CPU calls alone, and never falls back to a GPU's default stream."""
    rows, stream, gpu = nk.ones((4, 8), dtype="f32"), nk.Stream.cpu(1), 1 << 48
    nk.stream_synchronize(nk.capabilities_enabled_cpu, stream=stream)
    assert rows.copy(stream=stream).shape == nk.empty((4, 8), stream=stream).shape
    for refused, arguments in (
        (nk.stream_synchronize, (gpu,)),
        (nk.dots_symmetric, (rows,)),
        (nk.DotsPackedMatrix, (rows,)),
        (nk.dots_symmetric_workspace, (rows,)),
        (nk.alignment_workspace, (4, 8, "float32")),
        (nk.empty, ((4, 8),)),
        (rows.copy, ()),
        (nk.sum, (rows,)),
    ):
        mask = {} if refused is nk.stream_synchronize else {"capabilities": gpu}
        with pytest.raises(BufferError):
            refused(*arguments, stream=stream, **mask)


@requires_gpu
def test_cpu_streams_refuse_gpu_data():
    """Operands on a GPU name the device of their call, so a CPU stream of one thread raises there too."""
    device = {"capabilities": GPU, "memory": nk.MemoryKind.DEVICE, "stream": open_stream()}
    source = nk.ones((4, 8), dtype="f32").copy(**device)
    out = nk.empty((4, 4), dtype="f64", **device)
    for refused in (
        lambda **keywords: nk.dots_symmetric(source, out=out, **keywords),
        lambda **keywords: nk.dots_symmetric_workspace(source, **keywords),
        lambda **keywords: source.copy(**keywords),
    ):
        with pytest.raises(BufferError):
            refused(stream=nk.Stream.cpu(1))


@requires_gpu
def test_gpu_streams_refuse_cpu_data():
    """Operands on the CPU name the device of their call, so a GPU stream raises instead of being ignored."""
    rows, stream = nk.ones((4, 8), dtype="f32"), open_stream()
    for refused in (nk.dots_symmetric, nk.DotsPackedMatrix, nk.sum, nk.dots_symmetric_workspace, nk.Tensor.copy):
        with pytest.raises(BufferError):
            refused(rows, stream=stream)


def test_capabilities_keyword_narrows_one_call():
    """`capabilities=` picks the capabilities of one call and leaves every other call alone.

    The keyword keeps no serial fallback, so a mask of no capability finds no kernel.
    """
    a, b = array("f", [0.25] * 64), array("f", [0.5] * 64)
    assert nk.dot(a, b, capabilities=nk.Capability.SERIAL) == pytest.approx(8.0)
    assert nk.dot(a, b) == pytest.approx(8.0)
    with pytest.raises(nk.MissingKernelError):
        nk.dot(a, b, capabilities=nk.Capability(0))
    with pytest.raises(TypeError):
        nk.dot(a, b, stream=1)


@pytest.mark.skipif(
    not nk.capabilities_enabled_cpu & (nk.Capability.HASWELL | nk.Capability.NEONSDOT),
    reason="serial kernels may pack here",
)
def test_packs_refuse_a_mask_of_another_pack_kernel():
    """Packing and the verbs over packs take the masks that select this process's own pack kernel alone."""
    enabled, serial = nk.capabilities_enabled_cpu, nk.Capability.SERIAL
    vectors = memoryview(array("f", [float(i % 7) for i in range(8 * 64)])).cast("B").cast("f", [8, 64])
    keys = nk.Tensor(vectors).cast("bf16")
    offsets = array("I", [0, 3, 8])
    packed, transposed = nk.DotsPackedMatrix(keys), nk.DotsPackedMatrix.transposed(keys)
    maxsim, kv = nk.MaxSimPackedMatrix(keys), nk.AttentionPackedMatrix(keys, keys, key_offsets=offsets, depth=32)
    assert (packed.shape, maxsim.shape, kv.shape) == ((8, 64), (8, 64), (2, 32, 2))
    a, c_gradient = nk.zeros((2, 64), dtype="bf16"), nk.zeros((2, 8))
    calls = [
        lambda mask: nk.DotsPackedMatrix(keys, capabilities=mask),
        lambda mask: nk.DotsPackedMatrix.transposed(keys, capabilities=mask),
        lambda mask: nk.dots_packed(keys, packed, capabilities=mask),
        lambda mask: nk.dots_packed_gradients(a, transposed, c_gradient, capabilities=mask),
        lambda mask: nk.MaxSimPackedMatrix(keys, capabilities=mask),
        lambda mask: nk.maxsim_packed(maxsim, maxsim, capabilities=mask),
        lambda mask: nk.AttentionPackedMatrix(keys, keys, key_offsets=offsets, depth=32, capabilities=mask),
        lambda mask: nk.attention_packed(
            keys, kv, query_offsets=offsets, key_value_head_count=2, depth=32, capabilities=mask
        ),
    ]
    for call in calls:
        call(enabled)
        with pytest.raises(nk.MissingKernelError):
            call(serial)
    with pytest.raises(nk.MissingKernelError):
        nk.dots_packed(keys, packed, capabilities=nk.Capability(0))


def test_gpu_bits_of_the_mask_pick_the_device():
    """The GPU bits of `capabilities=` pick the device a verb with GPU kernels runs on, which needs an `out=` there.

    No verb allocates, so a Metal mask over a host matrix refuses rather than quietly running on the CPU.
    A verb without GPU kernels refuses the mask, whichever CPU bits come with it.
    """
    rows = nk.ones((4, 16), dtype="f32")
    metal = 1 << 60
    with pytest.raises(ValueError):
        nk.DotsPackedMatrix(rows, capabilities=metal)
    with pytest.raises(ValueError):
        nk.dots_symmetric(rows, capabilities=metal)
    with pytest.raises(ValueError, match="out="):
        nk.scale(rows, capabilities=metal)
    with pytest.raises(ValueError, match="out="):
        rows.cast("f16", capabilities=metal)
    with pytest.raises(ValueError, match="out="):
        nk.cast(rows, "f16", capabilities=metal)
    with pytest.raises(ValueError, match="out="):
        rows.moments(capabilities=metal)
    with pytest.raises(ValueError, match="out="):
        nk.alignment(rows, capabilities=metal)
    with pytest.raises(ValueError, match="contiguous a and b"):
        nk.add(rows, rows.cast("f16"), out=rows, capabilities=metal)
    with pytest.raises(ValueError, match="contiguous a and b"):
        nk.add(rows[:, ::2], rows[:, ::2], out=nk.zeros((4, 8), dtype="f32"), capabilities=metal)
    row, mask = rows[0], nk.capabilities_enabled_cpu | metal
    vectors, offsets = nk.ones((4, 3), dtype="f32"), array("I", [0, 4])
    for refused in (
        lambda: nk.add(rows, 1.0, out=rows, capabilities=metal),
        lambda: nk.multiply(rows, rows, out=rows, capabilities=metal),
        lambda: nk.cdist(rows, rows, "dot", capabilities=mask),
        lambda: nk.dot(row, row, capabilities=mask),
        lambda: nk.sin(row, capabilities=mask),
        lambda: nk.MaxSimPackedMatrix(rows, capabilities=mask),
        lambda: nk.ShapesPackedMatrix(vectors, offsets, capabilities=mask),
        lambda: rows.argmax(capabilities=mask),
    ):
        with pytest.raises(BufferError):
            refused()


@pytest.mark.parametrize("pack", ["haversines", "vincentys", "shapes"])
def test_packs_copied_under_an_empty_mask_free_what_they_allocated(pack: str):
    """`copy(0)` takes memory from no GPU, and the copy outlives its source and frees that memory the way it came."""
    degrees, points, offsets = nk.ones((4,), dtype="f64"), nk.ones((4, 3), dtype="f64"), array("I", [0, 4])
    source = {
        "haversines": lambda: nk.HaversinesPackedMatrix(degrees, degrees),
        "vincentys": lambda: nk.VincentysPackedMatrix(degrees, degrees),
        "shapes": lambda: nk.ShapesPackedMatrix(points, offsets),
    }[pack]()
    score = {"haversines": nk.haversines_packed, "vincentys": nk.vincentys_packed, "shapes": nk.rmsds_packed}[pack]
    expected, copy = score(source, source), source.copy(0)
    del source
    assert score(copy, copy) == expected


@pytest.mark.parametrize("vendor", ["cuda", "rocm", "metal"])
def test_adopting_a_stream_takes_a_device_and_a_handle(vendor: str):
    """`Stream.adopt_*` refuses a device its vendor does not have and anything but an integer handle."""
    adopt = getattr(nk.Stream, f"adopt_{vendor}")
    with pytest.raises(ValueError, match="no device"):
        adopt(getattr(nk, f"count_devices_{vendor}")(), 0)
    with pytest.raises(TypeError):
        adopt(0)
    with pytest.raises(TypeError):
        adopt(0, "not a handle")


@requires_cuda_or_rocm
def test_an_adopted_stream_serves_like_an_owned_one():
    """The device's default stream, PyTorch's own, queues the same casts as one of the library's, and
    no function of the CPU alone takes it."""
    source, results = nk.ones((4, 8), dtype="f32", capabilities=GPU), []
    for stream in (open_stream(), getattr(nk.Stream, f"adopt_{GPU_VENDOR}")(0, 0)):
        results.append(nk.empty((4, 8), dtype="f16", capabilities=GPU, stream=stream))
        source.cast("f16", out=results[-1], capabilities=GPU, stream=stream)
        nk.stream_synchronize(GPU, stream=stream)
        heap = nk.ones((4, 3), dtype="f32")
        refusals = ((heap[0].copy, ()), (nk.sin, (heap[0],)), (nk.ShapesPackedMatrix, (heap, array("I", [0, 4]))))
        for refused, arguments in refusals:
            with pytest.raises(BufferError):
                refused(*arguments, stream=stream)
    assert bytes(memoryview(results[0])) == bytes(memoryview(results[1]))


def test_copies_round_trip_through_device_memory():
    """Bytes copied pinned to device to pinned are back as each copy returns, and their sources free to go."""
    capabilities = GPU or nk.capabilities_enabled_cpu
    stream = open_stream()
    source = array("B", ((index * 131 + 7) % 256 for index in range(4096)))
    pinned = nk.Tensor(source).copy(capabilities=capabilities, stream=stream)
    staged = nk.Tensor(source).copy(capabilities=capabilities, memory=nk.MemoryKind.DEVICE, stream=stream)
    received = nk.empty((4096,), dtype="u8", capabilities=capabilities, stream=stream)
    assert staged.copy(out=received, stream=stream) is received
    assert bytes(memoryview(received)) == source.tobytes(), "a pinned target is ready at once"
    columns = received.reshape(64, 64).T.copy(stream=stream)
    assert bytes(memoryview(columns)) == b"".join(source[start::64].tobytes() for start in range(64)), "strides wait"
    head = nk.zeros((61,), dtype="u8")
    assert pinned[3:64].copy(out=head, stream=stream) is head
    assert bytes(memoryview(head)) == source[3:64].tobytes(), "a copy into the heap is done at once"
    with pytest.raises(TypeError):
        nk.Stream()
    with pytest.raises(ValueError, match="no device"):
        nk.Stream.cuda(nk.count_devices_cuda())


@requires_cuda_or_rocm
def test_host_memory_of_a_vendor_passes_beside_its_device_memory():
    """Verbs take pinned and unified operands beside device ones, in any position, and refuse heap ones there."""
    stream, host = open_stream(), nk.ones((4, 8), dtype="f32")
    pinned, device, unified = (
        host.copy(capabilities=GPU, memory=kind, stream=stream)
        for kind in (nk.MemoryKind.PINNED, nk.MemoryKind.DEVICE, nk.MemoryKind.UNIFIED)
    )
    capacity = nk.DotsPackedMatrix.pack_size(4, 8, "float32", capabilities=GPU)
    storage = nk.empty((capacity,), dtype="u8", capabilities=GPU, stream=stream)
    products = nk.empty((4, 4), dtype="f64", capabilities=GPU, stream=stream)
    packed = nk.DotsPackedMatrix(device, out=storage, stream=stream)
    for rows in (pinned[:, :], device, unified):
        nk.dots_packed(rows, packed, out=products, capabilities=GPU, stream=stream)
        nk.stream_synchronize(GPU, stream=stream)
        assert float(products[3, 3]) == 8
    nk.add(pinned, device, out=unified, stream=stream)
    degrees = nk.zeros((4,), dtype="f64").copy(capabilities=GPU, memory=nk.MemoryKind.DEVICE, stream=stream)
    nk.HaversinesPackedMatrix(degrees, nk.zeros((4,), dtype="f64", capabilities=GPU), stream=stream)
    nk.stream_synchronize(GPU, stream=stream)
    assert float(unified[3, 7]) == 2
    for mixed in (lambda: nk.dots_packed(host, packed, out=device), lambda: nk.add(device, host, out=pinned)):
        with pytest.raises(ValueError, match="one device"):
            mixed()


def test_copy_takes_one_memory_kind_beside_capabilities():
    """`memory=` is a `MemoryKind` beside `capabilities`, and CUDA or ROCm device memory stays off the host."""
    tensor, cpu = nk.zeros((4,), dtype="u8"), nk.capabilities_enabled_cpu
    for memory in (*nk.MemoryKind, None):
        assert bytes(memoryview(tensor.copy(capabilities=cpu, memory=memory))) == bytes(4), "the CPU copies to its heap"
    for not_a_kind in ("pinned", 0):
        with pytest.raises(TypeError, match="MemoryKind"):
            tensor.copy(capabilities=cpu, memory=not_a_kind)
    with pytest.raises(TypeError, match="only with `capabilities`"):
        tensor.copy(memory=nk.MemoryKind.PINNED)
    if GPU_VENDOR in ("cuda", "rocm"):
        with pytest.raises(BufferError):
            memoryview(tensor.copy(capabilities=GPU, memory=nk.MemoryKind.DEVICE, stream=open_stream()))


@requires_cuda_or_rocm
@pytest.mark.parametrize("ordinal", [0, pytest.param(1, marks=requires_second_gpu)])
def test_device_memory_names_its_gpu(ordinal):
    """DLPack reads the GPU of a block off its `Stream`, which it can't do without, and the CPU for pinned memory."""
    capabilities = getattr(nk, f"capabilities_enabled_{GPU_VENDOR}")(ordinal)
    placed = {"capabilities": capabilities, "stream": open_stream(ordinal)}
    gpu = nk.empty((4,), memory=nk.MemoryKind.DEVICE, **placed).__dlpack_device__()
    assert gpu == ({"cuda": 2, "rocm": 10}[GPU_VENDOR], ordinal)
    assert nk.empty((4,), memory=nk.MemoryKind.PINNED, **placed).__dlpack_device__() == (1, 0)
    with pytest.raises(ValueError, match="needs stream="):
        nk.empty((4,), capabilities=capabilities, memory=nk.MemoryKind.DEVICE)


@requires_cuda_or_rocm
def test_block_scaled_casts_refuse_device_memory():
    """The CPU decodes and transcodes codes and scales, so it raises for the ones only a GPU reaches."""
    scaled = nk.ones((2, 32), dtype="f32").cast("mxfp4")
    staged = scaled.copy(capabilities=GPU, memory=nk.MemoryKind.DEVICE, stream=open_stream())
    for target in ("float32", "nvfp4"):
        with pytest.raises(BufferError, match="host code cannot read"):
            staged.cast(target)


def test_constructors_take_the_memory_of_copies():
    """`empty` serves any `MemoryKind`, but the CPU fills the others, so they refuse CUDA and ROCm device memory."""
    capabilities, sevens = GPU or nk.capabilities_enabled_cpu, bytes([7]) * 4
    stream = open_stream()
    for memory in (nk.MemoryKind.PINNED, nk.MemoryKind.UNIFIED, None):
        placed = {"dtype": "uint8", "capabilities": capabilities, "memory": memory, "stream": stream}
        assert bytes(memoryview(nk.zeros((4,), **placed))) == bytes(4)
        assert bytes(memoryview(nk.ones((4,), **placed))) == bytes([1]) * 4
        assert bytes(memoryview(nk.full((4,), 7, **placed))) == sevens
    device = {"dtype": "uint8", "capabilities": capabilities, "memory": nk.MemoryKind.DEVICE, "stream": stream}
    source, received = (nk.full((4,), value, dtype="u8", capabilities=capabilities) for value in (7, 0))
    staged = source.copy(out=nk.empty((4,), **device), stream=stream)
    staged.copy(out=received, stream=stream)
    nk.stream_synchronize(capabilities, stream=stream)
    assert bytes(memoryview(received)) == sevens, "device memory from `empty` holds what was copied in"
    if GPU_VENDOR in ("cuda", "rocm"):
        for fill in (nk.zeros, nk.ones, lambda shape, **placed: nk.full(shape, 7, **placed)):
            with pytest.raises(BufferError, match="copy"):
                fill((4,), **device)
    for misplaced in (
        {"memory": nk.MemoryKind.DEVICE},
        {"stream": open_stream()} if GPU else {"memory": nk.MemoryKind.PINNED},
    ):
        with pytest.raises(TypeError, match="only with `capabilities`"):
            nk.empty((4,), **misplaced)


def public_declarations(body: list[ast.stmt]) -> dict[str, list[ast.stmt]]:
    """What each public name of a stub's module or class body declares, one entry for every overload."""
    declarations: dict[str, list[ast.stmt]] = {}
    for node in body:
        if isinstance(node, ast.ClassDef | ast.FunctionDef):
            declarations.setdefault(node.name, []).append(node)
        elif isinstance(node, ast.Assign | ast.AnnAssign):
            target = node.targets[0] if isinstance(node, ast.Assign) else node.target
            declarations.setdefault(ast.unparse(target), []).append(node)
    return {name: nodes for name, nodes in declarations.items() if name[0].isalpha()}


def stub_signature(function: ast.FunctionDef) -> inspect.Signature:
    """The signature of one overload without what it binds, spelling out `capabilities` and `stream`."""
    arguments = ast.unparse(function.args).replace("**dispatch: Unpack[_Dispatch]", "capabilities=None, stream=None")
    if not function.args.kwonlyargs and not function.args.vararg:
        arguments = arguments.replace("capabilities=None, stream=None", "*, capabilities=None, stream=None")
    namespace = dict(vars(nk))
    exec(f"from __future__ import annotations\ndef function({arguments}): ...", namespace)
    signature = inspect.signature(namespace["function"])
    return signature.replace(
        parameters=[each for each in signature.parameters.values() if each.name not in ("self", "cls")]
    )


STUB = ast.parse(Path(nk.__file__).with_name("__init__.pyi").read_text(encoding="utf-8"))
"""The stub installed beside the module under test."""

STUB_CLASSES = {
    name: nodes[0].body for name, nodes in public_declarations(STUB.body).items() if isinstance(nodes[0], ast.ClassDef)
}
STUB_CALLABLES = {
    name: [stub_signature(node) for node in nodes]
    for name, nodes in [
        *public_declarations(STUB.body).items(),
        *(
            (name, [node for node in body if getattr(node, "name", "") == "__new__"])
            for name, body in STUB_CLASSES.items()
        ),
        *(
            (f"{name}.{key}", nodes)
            for name, body in STUB_CLASSES.items()
            for key, nodes in public_declarations(body).items()
        ),
    ]
    if nodes and isinstance(nodes[0], ast.FunctionDef) and "property" not in map(ast.unparse, nodes[0].decorator_list)
}
"""The signatures of every function, constructor and method of the stub, one for every overload."""

STUB_KEYWORDS = sorted(
    {name for overloads in STUB_CALLABLES.values() for each in overloads for name in each.parameters}
)
"""Every name an argument of the module has."""


def stub_samples() -> dict[str, object]:
    """One argument for every annotation that names its key, the more specific keys first."""
    matrix, points, offsets = nk.ones((4, 32), dtype="f32"), nk.ones((4, 3), dtype="f32"), array("I", [0, 4])
    degrees, tokens = nk.ones((4,), dtype="f64"), nk.ones((4, 2, 16), dtype="bf16")
    return {
        "BlockScaledTensor": matrix.cast("mxfp4"),
        "Tensor": matrix,
        "DotsPackedMatrix": nk.DotsPackedMatrix(matrix),
        "MaxSimPackedMatrix": nk.MaxSimPackedMatrix(matrix),
        "AttentionPackedMatrix": nk.AttentionPackedMatrix(tokens, tokens, key_offsets=offsets),
        "ShapesPackedMatrix": nk.ShapesPackedMatrix(points, offsets),
        "HaversinesPackedMatrix": nk.HaversinesPackedMatrix(degrees, degrees),
        "VincentysPackedMatrix": nk.VincentysPackedMatrix(degrees, degrees),
        "Capability": nk.capabilities_enabled_cpu,
        "Stream": nk.Stream.cpu(1),
        "Generator": nk.Generator(137),
        "bool": True,
        "MetricName": "dot",
        "BlockScaledDType": "mxfp4",
        "DType": "f32",
        "TypeName": "f32",
        "Literal": "f32",
        "int": 1,
        "float": 1.0,
        "Any": matrix,
    }


def stub_callable(name: str, samples: dict[str, object]) -> Callable:
    """The function or constructor of `name`, or its method bound to a sample or, where none can be made, its class."""
    owner, _, method = name.rpartition(".")
    return getattr(samples.get(owner, getattr(nk, owner)), method) if owner else getattr(nk, name)


@pytest.mark.parametrize("name", ["numkong", *STUB_CLASSES])
def test_stub_declares_the_names_the_module_has(name: str):
    """The stub and the module, or one of its classes, list the same public names, neither more nor fewer."""
    owner, body = (nk, STUB.body) if name == "numkong" else (getattr(nk, name), STUB_CLASSES[name])
    # CPython counts the fields of its named tuples in these
    counts = {"n_fields", "n_sequence_fields", "n_unnamed_fields"}
    assert {public for public in vars(owner) if public[0].isalpha()} - counts == set(public_declarations(body))


@pytest.mark.parametrize("name", STUB_CALLABLES)
def test_docstrings_open_with_a_signature_of_the_stub(name: str):
    """`inspect.signature` reads from the C docstring the names, order, kinds and defaults of one overload."""
    parameters = [
        [each.replace(annotation=each.empty) for each in signature.parameters.values()]
        for signature in STUB_CALLABLES[name]
    ]
    assert list(inspect.signature(stub_callable(name, stub_samples())).parameters.values()) in parameters


@pytest.mark.parametrize("name", STUB_CALLABLES)
def test_parsers_take_the_arguments_the_stub_declares(name: str):
    """A parser takes the declared keywords, no other the module knows, and no positional argument beyond them."""
    samples = stub_samples()
    function = stub_callable(name, samples)
    overloads = [list(signature.parameters.values()) for signature in STUB_CALLABLES[name]]
    parameters = max(overloads, key=lambda overload: sum(each.kind <= each.POSITIONAL_OR_KEYWORD for each in overload))

    def given(*kinds, required: bool) -> dict[str, object]:
        return {
            each.name: next(sample for key, sample in samples.items() if key in each.annotation)
            for each in parameters
            if each.kind in kinds and (each.default is each.empty or not required)
        }

    def refusal(*arguments, **keywords) -> str:
        try:
            function(*arguments, **keywords)
        except Exception as error:
            return f"{type(error).__name__}: {error}"
        return ""

    unnamed, named, keyword_only = (
        inspect.Parameter.POSITIONAL_ONLY,
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
        inspect.Parameter.KEYWORD_ONLY,
    )
    arguments, required = given(unnamed, required=False).values(), given(named, keyword_only, required=True)
    unknown = refusal(*arguments, **required, undeclared=None)
    assert unknown.startswith("TypeError")
    declared = {each.name for overload in overloads for each in overload if each.kind in (named, keyword_only)}
    for keyword in STUB_KEYWORDS:
        answer = refusal(*arguments, **(required | {keyword: None}))
        if keyword in declared:
            assert answer != unknown.replace("undeclared", keyword), keyword
        else:
            assert answer.startswith("TypeError"), keyword

    if all(each.kind != each.VAR_POSITIONAL for each in parameters):
        arguments, required = given(unnamed, named, required=False).values(), given(keyword_only, required=True)
        excess = refusal(*arguments, None, **required)
        assert excess.startswith("TypeError")
        # Only the count differs when the declared arguments alone are too many already
        assert re.sub(r"\d+", "", refusal(*arguments, **required)) != re.sub(r"\d+", "", excess)
