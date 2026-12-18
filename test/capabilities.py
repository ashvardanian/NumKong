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

import platform
import sys
from array import array

import pytest
from base import SETTINGS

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
    detected, compiled = nk.capabilities_detected_cpu(), nk.capabilities_compiled_cpu()
    a, b = array("f", [0.25] * 64), array("f", [0.5] * 64)
    assert nk.dot(a, b, capabilities=detected | compiled) == pytest.approx(8.0)
    assert nk.capabilities_enabled_cpu() == detected & compiled
    assert nk.Capability.SERIAL in detected & compiled, "the serial fallback is always both detected and compiled in"


BASELINE = baseline_for_this_machine()
"""The ISA this machine is expected to carry, or None where none is guaranteed."""


@pytest.mark.skipif(not SETTINGS.expect_simd, reason="needs NUMKONG_EXPECT_SIMD=1")
@pytest.mark.skipif(BASELINE is None, reason="needs a 64-bit x86 or Arm machine")
@pytest.mark.skipif(
    BASELINE is not None and BASELINE not in nk.capabilities_detected_cpu(),
    reason=f"needs a CPU with {BASELINE.name if BASELINE else 'a SIMD baseline'}",
)
def test_compiled_covers_the_baseline_this_machine_detects():
    """A build whose ISA probes failed is scalar, and only `compiled` can see it.

    Skips where there is no SIMD to expect, so genuinely serial targets stay green: a 32-bit
    or exotic arch, or a CPU too old for the baseline. Set `NUMKONG_EXPECT_SIMD=0` to skip a
    deliberately scalar build on a SIMD-capable machine.
    """
    assert BASELINE in nk.capabilities_compiled_cpu(), (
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
        nk.synchronize(enabled(count - 1))
    else:
        with pytest.raises(RuntimeError):
            nk.synchronize(1 << {"cuda": 48, "rocm": 56, "metal": 60}[vendor])


def test_synchronize_on_the_cpu_returns():
    """The CPU has nothing queued, so its synchronization returns at once, and a stream must be a pointer."""
    nk.synchronize(nk.capabilities_enabled_cpu())
    nk.synchronize(nk.capabilities_enabled_cpu(), stream=None)
    with pytest.raises(TypeError):
        nk.synchronize(nk.capabilities_enabled_cpu(), stream="not a pointer")


def test_capabilities_keyword_narrows_one_call():
    """`capabilities=` picks the capabilities of one call and leaves every other call alone.

    The keyword keeps no serial fallback, so a mask of no capability finds no kernel.
    """
    a, b = array("f", [0.25] * 64), array("f", [0.5] * 64)
    enabled = nk.capabilities_enabled_cpu()
    assert nk.dot(a, b, capabilities=nk.Capability.SERIAL) == pytest.approx(8.0)
    assert nk.dot(a, b) == pytest.approx(8.0)
    assert nk.capabilities_enabled_cpu() == enabled
    with pytest.raises(nk.MissingKernelError):
        nk.dot(a, b, capabilities=nk.Capability(0))
    with pytest.raises(TypeError):
        nk.dot(a, b, stream="not a pointer")


def test_cpu_shape_reads_across_capabilities_but_scoring_requires_the_packing_capability():
    """Read serial packs through the default CPU capabilities, then reject incompatible layouts at compute time."""
    vectors = memoryview(array("f", [float(i % 7) for i in range(8 * 64)])).cast("B").cast("f", [8, 64])
    packed = nk.dots_pack(vectors)
    expected = nk.dots_packed(vectors, packed)
    serial_packed = nk.dots_pack(vectors, capabilities=nk.Capability.SERIAL)
    assert serial_packed.shape == vectors.shape
    assert nk.dots_packed(vectors, serial_packed, capabilities=nk.Capability.SERIAL) == expected
    if serial_packed.nbytes != packed.nbytes:
        with pytest.raises(ValueError, match="packed by another capability"):
            nk.dots_packed(vectors, serial_packed)
    serial_maxsim = nk.maxsim_pack(vectors, capabilities=nk.Capability.SERIAL)
    assert serial_maxsim.shape == vectors.shape
    if serial_maxsim.nbytes != nk.maxsim_pack(vectors).nbytes:
        with pytest.raises(ValueError, match="packed by another capability"):
            nk.maxsim_packed(serial_maxsim, serial_maxsim)

    keys = nk.Tensor(vectors).astype("bfloat16")
    kv = nk.attention_pack(keys, keys, key_offsets=array("I", [0, 3, 8]), depth=32, capabilities=nk.Capability.SERIAL)
    assert kv.shape == (2, 32, 2)


def test_gpu_bits_of_the_mask_pick_the_device():
    """The GPU bits of `capabilities=` pick the device a verb with GPU kernels runs on, which needs an `out=` there.

    No verb allocates, so a Metal mask over a host matrix refuses rather than quietly running on the CPU.
    A verb that would stage through host memory refuses the mask too, while one without GPU kernels keeps its CPU bits.
    """
    rows = nk.ones((4, 16), dtype="float32")
    metal = 1 << 60
    with pytest.raises(ValueError):
        nk.dots_pack(rows, capabilities=metal)
    with pytest.raises(ValueError):
        nk.dots_symmetric(rows, capabilities=metal)
    with pytest.raises(ValueError, match="out="):
        nk.scale(rows, capabilities=metal)
    with pytest.raises(ValueError, match="out="):
        rows.astype("float16", capabilities=metal)
    with pytest.raises(ValueError, match="out="):
        nk.astype(rows, "float16", capabilities=metal)
    with pytest.raises(ValueError, match="out="):
        rows.moments(capabilities=metal)
    with pytest.raises(ValueError, match="out="):
        nk.alignment(rows, capabilities=metal)
    with pytest.raises(ValueError, match="contiguous a and b"):
        nk.add(rows, rows.astype("float16"), out=rows, capabilities=metal)
    with pytest.raises(ValueError, match="contiguous a and b"):
        nk.add(rows[:, ::2], rows[:, ::2], out=nk.zeros((4, 8), dtype="float32"), capabilities=metal)
    with pytest.raises(ValueError, match="CPU only"):
        nk.add(rows, 1.0, out=rows, capabilities=metal)
    with pytest.raises(ValueError, match="CPU only"):
        nk.multiply(rows, rows, out=rows, capabilities=metal)
    assert nk.cdist(rows, rows, "dot", capabilities=nk.capabilities_enabled_cpu() | metal)[0, 0] == 16
