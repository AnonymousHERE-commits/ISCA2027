"""Values stated in the SPLICE-V manuscript, with their source and kind.

Source: "SPLICE-V: A Representation-Guided Architecture for Graph-Wavelet Object Detection on
Versal" (12 pages, anonymous submission under review), PDF SHA-256 below.

Every value carries the manuscript's own provenance label, because the vehicle experiment
must keep them apart:

=======  ==========================================================================
kind     meaning (manuscript Sec. 4 and Table 3)
=======  ==========================================================================
doc      documented device constant (AMD documentation)
board    reported as executed on a VE2302 board (runs M5/M6)
model    the manuscript's analytical / operating-point model
gpu      measured on the NVIDIA T4 with TensorRT FP16 (run M6)
ref      integer-reference evaluation with deployed arithmetic (run M4)
fp32     FP32 checkpoint evaluation
design   a design parameter of the detector or the architecture
=======  ==========================================================================

The HIL treats every number here as a *hypothesis or input*, never as its own measurement:
the HIL's board results come only from the board service's evidence.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List

PAPER = {
    "title": "SPLICE-V: A Representation-Guided Architecture for Graph-Wavelet Object Detection on Versal",
    "venue": "anonymous submission under review",
    "pages": 12,
    "pdf_sha256": "1ad69f880b982a27ab2bf7f97ab85385bc703ef7cad57afeb391068ccb7816bc",
    "implementation": "the anonymous artifact repository named in the manuscript (checkout via SPLICEV_REPO)",
}


@dataclass(frozen=True)
class MValue:
    key: str
    value: object
    unit: str
    kind: str
    ref: str
    note: str = ""


VALUES: List[MValue] = [
    # device (Sec. 1, Sec. 3, Table 5)
    MValue("aie_tiles", 34, "tiles", "doc", "Sec. 3", "AIE-ML, 17 x 2 array"),
    MValue("aie_clock", 1.0, "GHz", "doc", "Sec. 3"),
    MValue("aie_tile_memory", (64, 16), "KiB data/program", "doc", "Sec. 3, Table 5"),
    MValue("aie_tile_io", 8, "B/cycle intake and output", "doc", "Sec. 3, Table 5"),
    MValue("memory_tiles", 8.913, "MB (17 x 512 KiB)", "doc", "Sec. 3"),
    MValue("dsp58", 464, "slices", "doc", "Sec. 1, Sec. 3"),
    MValue("xram", 4, "MiB accelerator RAM", "doc", "Sec. 3"),
    MValue("pl_clock", 300, "MHz", "design", "Sec. 3, Table 5"),
    MValue("plio", "6 to PL + 2 to AIE, 4 weight streams + 1 control, 64-bit at 400 MHz", "", "design", "Fig. 3(a), Sec. 3"),
    MValue("ps_cores", 2, "Cortex-A72", "doc", "Sec. 1"),
    MValue("weight_supply", (12.8, 8.0), "B/cycle PLIO / NoC", "doc", "Table 5"),
    # detector (Sec. 2)
    MValue("input", (640, 640, 1), "H, W, batch", "design", "Table 3 caption"),
    MValue("cells_p3_p4_p5", (6400, 1600, 400), "cells", "design", "Sec. 2"),
    MValue("channels", (64, 48, 16), "total / shared / protected", "design", "Sec. 2"),
    MValue("walk_steps", (4, 8, 12), "steps at P3-P5", "design", "Sec. 2"),
    MValue("anchors", (1600, 256), "P4 cells / P3 reserves", "design", "Sec. 2"),
    MValue("fragment_cap", 256, "fragments", "design", "Sec. 2, Sec. 3"),
    MValue("row_cap", 128, "candidates per row", "design", "Sec. 3"),
    MValue("partners_sources", (3, 8), "K_max / M_s", "design", "Sec. 2, Def. 1"),
    MValue("linkage_budget", 48000, "cycles (0.160 ms)", "design", "Sec. 3"),
    MValue("head_channels", (128, 256, 512), "C_l", "design", "Eq. (6)"),
    MValue("fragment_quotient", "floor((2 S_f + W_f) / (2 W_f)), translation-equivariant", "", "design", "Eq. (1)"),
    # frame boundary (Sec. 3, Fig. 3(b))
    MValue("boundary_traffic", (535, 478, 57), "KB/frame total / AIE->PL / PL->AIE", "design", "Sec. 3, Fig. 3(b)"),
    MValue("cell_tensor_traffic", 3.20, "MB/frame avoided", "design", "Fig. 3(b)"),
    MValue("resident_state", 7.445, "MB", "design", "Sec. 3, Table 9"),
    # timing (Table 3, Sec. 3)
    MValue("latency_cap_e", 2.532, "ms", "board", "Table 3", "SPLICE-V split readout (e), capped frame"),
    MValue("latency_p50_e", (2.516, 2.511), "ms CrowdHuman / COCO", "board", "Table 3"),
    MValue("latency_p99_e", (2.532, 2.520), "ms CrowdHuman / COCO", "board", "Table 3"),
    MValue("knee_e", 400.2, "frames/s", "board", "Table 3"),
    MValue("latency_cap_native_int8", 2.515, "ms", "board", "Table 3", "YOLO26-S int8, same array"),
    MValue("knee_native_int8", 402.9, "frames/s", "board", "Table 3"),
    MValue("latency_cap_L0", 3.365, "ms", "board", "Table 3", "conventional mapping, readout (a)"),
    MValue("latency_cap_matched_heads", 2.828, "ms", "board", "Table 3", "(a'), interleaved knee 401.3"),
    MValue("latency_cap_splice_b_t4", 2.95, "ms", "gpu", "Table 3"),
    MValue("latency_cap_yolo26s_t4", 2.50, "ms", "gpu", "Table 3"),
    MValue("array_service_A", 2.499, "ms", "model", "Sec. 3, Table 8"),
    MValue("decode_tail_J3", 0.0325, "ms", "model", "Sec. 3"),
    MValue("joins_J1_J2", (0.185, 0.357), "ms", "model", "Sec. 3"),
    MValue("envelope_two_unit_delays", 2.632, "ms", "model", "Sec. 3"),
    MValue("unit_boundary_tu", 0.05, "ms", "design", "Sec. 3"),
    MValue("operating_point_deploy", (2.92, 48.9), "ms CrowdHuman median, mJ/frame at nine cameras",
           "model", "Abstract, Sec. 4", "deployment threshold s = 0.858"),
    MValue("nine_camera_completion", 22.5, "ms into the 33.3 ms period", "board", "Sec. 4"),
    MValue("nine_camera_aie_service", 0.675, "of the period", "board", "Table 9"),
    # energy (Table 3, Table 5, Sec. 4)
    MValue("energy_dynamic_e", 21.09, "mJ/frame", "board", "Table 3, Sec. 4"),
    MValue("energy_dynamic_native", 20.45, "mJ/frame", "board", "Sec. 4"),
    MValue("energy_30fps_e", 254.43, "mJ/frame (one camera)", "board", "Table 3"),
    MValue("energy_270fps_e", 47.02, "mJ/frame (nine cameras)", "board", "Table 3"),
    MValue("idle_power", (2.0, 1.6, 3.4), "W array / PL / rest (7.0 W)", "board", "Table 5, Fig. 5(d)"),
    MValue("dynamic_power", (8.0, 1.5, 0.6), "W array / DDR / RAM", "board", "Table 5"),
    MValue("energy_model", "E(R) = 1000 P_idle / R + E_dyn  [mJ, R in frames/s]", "", "model", "Sec. 4"),
    MValue("power_protocol", "per-rail power, five interleaved runs per condition, 60 s after 30 s warm-up", "",
           "board", "Sec. 4 (M5)"),
    # quality (Table 7)
    MValue("quality_yolo26s_fp32", (47.6, 44.2, 62.3), "AP / MR-2 / heavy MR-2", "fp32", "Table 7"),
    MValue("quality_splice_e_fp32", (49.6, 36.7, 51.1), "AP / MR-2 / heavy MR-2", "fp32", "Table 7"),
    MValue("quality_splice_e_gate_ref", (49.44, 36.91, 51.6), "AP / MR-2 / heavy MR-2", "ref", "Table 7"),
    MValue("quality_yolo26s_ref", (47.5, 44.3, 62.4), "AP / MR-2 / heavy MR-2", "ref", "Table 7"),
    # PL and resources (Table 2, Table 9)
    MValue("pl_selected", "0 dot, 64 lanes, 104 DSP58; T_X 0.332 ms; J2 0.357 ms; 0.487 mJ", "", "model", "Table 2"),
    MValue("resources", "DSP58 104/464, LUT <=66k/150k, FF <=94k/300k, BRAM36 <=108/155, URAM <=46/155", "",
           "board", "Table 9 (M3)"),
    # experimental platform and statistics (Sec. 4)
    MValue("board", "Tria VE2302 SOM, Vitis 2025.2", "", "board", "Sec. 4 (M5)"),
    MValue("statistics", "five seeds, one-sided Student bounds (4 df), Holm family at 0.05", "", "design", "Sec. 4"),
    MValue("target_regime", "one to nine 30-frame/s cameras sharing one SoC", "", "design", "Sec. 1"),
]

BY_KEY: Dict[str, MValue] = {v.key: v for v in VALUES}


def get(key: str) -> object:
    return BY_KEY[key].value


def table(kind: str = "") -> List[Dict[str, object]]:
    return [asdict(v) for v in VALUES if not kind or v.kind == kind]
