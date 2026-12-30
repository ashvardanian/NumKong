// Capability names, checked against the C name table, and the mask kernels are called with.
//
// File: golang/capabilities_test.go
// Author: Ash Vardanian
// Date: September 26, 2026

package numkong_test

import (
	"errors"
	"testing"

	numkong "github.com/ashvardanian/NumKong/golang"
)

func TestCapabilityNames(t *testing.T) {
	for capability, expected := range map[numkong.Capability]string{
		numkong.CapSerial:         "serial",
		numkong.CapNEON:           "neon",
		numkong.CapNEONHalf:       "neonhalf",
		numkong.CapNEONBFDot:      "neonbfdot",
		numkong.CapNEONFHM:        "neonfhm",
		numkong.CapNEONSDot:       "neonsdot",
		numkong.CapNEONFP8:        "neonfp8",
		numkong.CapSVE:            "sve",
		numkong.CapSVEHalf:        "svehalf",
		numkong.CapSVESDot:        "svesdot",
		numkong.CapSVEBFDot:       "svebfdot",
		numkong.CapSVE2:           "sve2",
		numkong.CapSME:            "sme",
		numkong.CapSMEF64:         "smef64",
		numkong.CapSMEBI32:        "smebi32",
		numkong.CapHaswell:        "haswell",
		numkong.CapAlder:          "alder",
		numkong.CapSierra:         "sierra",
		numkong.CapSkylake:        "skylake",
		numkong.CapIceLake:        "icelake",
		numkong.CapGenoa:          "genoa",
		numkong.CapTurin:          "turin",
		numkong.CapSapphire:       "sapphire",
		numkong.CapDiamond:        "diamond",
		numkong.CapSapphireAMX:    "sapphireamx",
		numkong.CapGraniteAMX:     "graniteamx",
		numkong.CapDiamondAMX:     "diamondamx",
		numkong.CapRVV:            "rvv",
		numkong.CapRVVBF16:        "rvvbf16",
		numkong.CapRVVHalf:        "rvvhalf",
		numkong.CapRVVBB:          "rvvbb",
		numkong.CapV128:           "v128",
		numkong.CapV128Relaxed:    "v128relaxed",
		numkong.CapPowerVSX:       "powervsx",
		numkong.CapLoongsonASX:    "loongsonasx",
		numkong.CapPowerMMA:       "powermma",
		numkong.CapCUDA:           "cuda",
		numkong.CapAmpere:         "ampere",
		numkong.CapAda:            "ada",
		numkong.CapHopper:         "hopper",
		numkong.CapBlackwell:      "blackwell",
		numkong.CapBlackwellRTX:   "blackwellrtx",
		numkong.CapBlackwellUltra: "blackwellultra",
		numkong.CapROCm:           "rocm",
		numkong.CapCDNA3:          "cdna3",
		numkong.CapCDNA4:          "cdna4",
		numkong.CapCDNA5:          "cdna5",
		numkong.CapMetal:          "metal",
		numkong.CapApple9:         "apple9",
		numkong.CapApple10:        "apple10",
	} {
		if got := capability.String(); got != expected {
			t.Errorf("Capability(%#x).String(): expected %q, got %q", uint64(capability), expected, got)
		}
	}
}

func TestCapabilitiesEnabled(t *testing.T) {
	cpu := numkong.CPU()
	enabled, err := cpu.CapabilitiesEnabled()
	if err != nil {
		t.Fatal(err)
	}
	detected, _ := cpu.CapabilitiesDetected()
	compiled, _ := cpu.CapabilitiesCompiled()
	if !enabled.Contains(numkong.CapSerial) || enabled != detected&compiled {
		t.Fatalf("CapabilitiesEnabled() = %v, expected serial plus detected and compiled capabilities", enabled)
	}
	if got, err := numkong.DotF32([]numkong.F32{1, 2, 3}, []numkong.F32{4, 5, 6}); err != nil || got != 32 {
		t.Errorf("DotF32 on the enabled capabilities: expected 32, got %v", got)
	}
}

func TestDevices(t *testing.T) {
	if numkong.CapCPUs&numkong.CapGPUs != 0 || numkong.CapCPUs|numkong.CapGPUs|numkong.CapAny != numkong.CapAny {
		t.Errorf("CapCPUs %v and CapGPUs %v overlap or escape CapAny", numkong.CapCPUs, numkong.CapGPUs)
	}
	if count, err := numkong.CountDevices(numkong.DeviceCPU); count != 1 || err != nil {
		t.Errorf("CountDevices(DeviceCPU) = %d, %v, expected one CPU", count, err)
	}
	if count, err := numkong.CountDevices(numkong.DeviceMetal + 1); err == nil {
		t.Errorf("CountDevices of an unknown kind = %d, expected an error", count)
	}
	if _, err := (numkong.Device{Kind: numkong.DeviceCUDA}).ConfigureThread(numkong.CapAny); !errors.Is(err, numkong.StatusMissingKernel) {
		t.Errorf("a CUDA device configured a CPU thread: %v, expected StatusMissingKernel", err)
	}
	unknown := numkong.Device{Kind: numkong.DeviceMetal + 1}
	if _, err := unknown.CapabilitiesCompiled(); !errors.Is(err, numkong.StatusMissingGPU) {
		t.Errorf("CapabilitiesCompiled of an unknown kind: %v, expected StatusMissingGPU", err)
	}
	if _, err := numkong.DotF32([]numkong.F32{1}, []numkong.F32{1, 2}); !errors.Is(err, numkong.StatusUnexpectedDimensions) {
		t.Errorf("DotF32 of mismatched slices: %v, expected StatusUnexpectedDimensions", err)
	}
	for _, kind := range []numkong.DeviceKind{numkong.DeviceCPU, numkong.DeviceCUDA, numkong.DeviceROCm, numkong.DeviceMetal} {
		count, err := numkong.CountDevices(kind)
		if err != nil {
			t.Errorf("CountDevices(%d) = %v, expected zero without a device", kind, err)
		}
		if _, err := numkong.NewDevice(kind, count); err == nil {
			t.Errorf("NewDevice(%d, %d) made a device past the last one", kind, count)
		}
		if count == 0 || kind == numkong.DeviceCPU {
			continue
		}
		gpu, err := numkong.NewDevice(kind, 0)
		if err != nil {
			t.Errorf("NewDevice(%d, 0) = %v", kind, err)
			continue
		}
		compiled, err := gpu.CapabilitiesCompiled()
		if err != nil || compiled&numkong.CapCPUs != 0 {
			t.Errorf("NewDevice(%d, 0).CapabilitiesCompiled() = %v, %v", kind, compiled, err)
		}
	}
}
