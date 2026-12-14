"""Ingress, device and energy budgets of the vehicle setting (arithmetic only).

The manuscript's device boundary starts at *preprocessed input in DDR*; a vehicle bench must
first move camera frames there.  These budgets show where the bench, rather than the
accelerator, sets the limit:

* raw payload of a W x H x 3 frame stream and its serialisation time on a link;
* device utilisation and the camera count supported at the array period A;
* energy per frame from the manuscript's model E(R) = 1000 P_idle / R + E_dyn at R = 30 N.

Inputs default to the manuscript's stated values (``manuscript``); every function takes them
as arguments so the HIL's own measurements can replace them.
"""
from __future__ import annotations

from typing import Dict, List, Sequence

from . import manuscript as M

FRAME_W, FRAME_H, BYTES_PER_PIXEL = 640, 640, 3


def frame_bytes(w: int = FRAME_W, h: int = FRAME_H, bpp: int = BYTES_PER_PIXEL) -> int:
    return w * h * bpp


def payload_mbps(cameras: int, fps: float = 30.0, w: int = FRAME_W, h: int = FRAME_H, bpp: int = BYTES_PER_PIXEL) -> float:
    return cameras * fps * frame_bytes(w, h, bpp) * 8 / 1e6


def serialisation_ms(link_gbps: float, w: int = FRAME_W, h: int = FRAME_H, bpp: int = BYTES_PER_PIXEL) -> float:
    return frame_bytes(w, h, bpp) * 8 / (link_gbps * 1e9) * 1e3


def ingress_table(cameras: Sequence[int] = (1, 3, 9), links_gbps: Sequence[float] = (1.0, 2.5, 10.0),
                  fps: float = 30.0) -> List[Dict[str, float]]:
    rows = []
    for n in cameras:
        mbps = payload_mbps(n, fps)
        row = {"cameras": n, "payload_mbps": mbps}
        for g in links_gbps:
            row[f"util_{g:g}G"] = mbps / (g * 1e3)
            row[f"serialise_ms_{g:g}G"] = serialisation_ms(g)
        rows.append(row)
    return rows


def device_table(cameras: Sequence[int] = range(1, 14), service_ms: float = None, fps: float = 30.0) -> List[Dict[str, float]]:
    A = M.get("array_service_A") if service_ms is None else service_ms
    period = 1000.0 / fps
    return [{"cameras": n, "utilisation": n * A / period, "last_completion_aligned_ms": n * A,
             "fits_period": n * A <= period} for n in cameras]


def max_cameras(service_ms: float = None, fps: float = 30.0) -> int:
    A = M.get("array_service_A") if service_ms is None else service_ms
    return int((1000.0 / fps) // A)


def energy_mj(rate_fps: float, p_idle_w: float = None, e_dyn_mj: float = None) -> float:
    p = sum(M.get("idle_power")) if p_idle_w is None else p_idle_w
    e = M.get("energy_dynamic_e") if e_dyn_mj is None else e_dyn_mj
    return 1000.0 * p / rate_fps + e


def energy_table(cameras: Sequence[int] = range(1, 10), fps: float = 30.0, p_idle_w: float = None,
                 e_dyn_mj: float = None) -> List[Dict[str, float]]:
    rows = []
    for n in cameras:
        r = n * fps
        e = energy_mj(r, p_idle_w, e_dyn_mj)
        idle = e - (M.get("energy_dynamic_e") if e_dyn_mj is None else e_dyn_mj)
        rows.append({"cameras": n, "rate_fps": r, "mJ_per_frame": e, "idle_share": idle / e})
    return rows


def latency_budget(link_gbps: float = 1.0, service_ms: float = None, preprocess_ms: float = 0.0,
                   host_ms: float = 0.5, render_ms: float = 0.0) -> Dict[str, Dict[str, float]]:
    """Single-camera capture-to-result budgets: deployment-equivalent vs. HIL bench."""
    dev = M.get("latency_cap_e") if service_ms is None else service_ms
    deploy = {"preprocess_ms": preprocess_ms, "device_ms": dev, "host_ms": host_ms}
    hil = {"render_ms": render_ms, "uplink_ms": serialisation_ms(link_gbps), "preprocess_ms": preprocess_ms,
           "device_ms": dev, "downlink_ms": 0.05, "host_ms": host_ms}
    return {"deployment": dict(deploy, total_ms=sum(deploy.values())), "hil": dict(hil, total_ms=sum(hil.values()))}


def markdown() -> str:
    lines = ["## Ingress (raw RGB8 640x640 at 30 frames/s per camera)", "",
             "| cameras | payload Mb/s | util 1G | util 2.5G | util 10G | serialise ms/frame (1G / 2.5G / 10G) |",
             "|---|---|---|---|---|---|"]
    for r in ingress_table():
        lines.append(f"| {r['cameras']} | {r['payload_mbps']:.3f} | {r['util_1G']:.3f} | {r['util_2.5G']:.3f} | "
                     f"{r['util_10G']:.3f} | {r['serialise_ms_1G']:.4f} / {r['serialise_ms_2.5G']:.4f} / "
                     f"{r['serialise_ms_10G']:.4f} |")
    lines += ["", "## Device (array service A per frame)", "", "| cameras | utilisation | aligned completion ms | fits |",
              "|---|---|---|---|"]
    for r in device_table(range(1, 14)):
        lines.append(f"| {r['cameras']} | {r['utilisation']:.3f} | {r['last_completion_aligned_ms']:.3f} | "
                     f"{'yes' if r['fits_period'] else 'no'} |")
    lines += ["", "## Energy per frame, E(R) = 1000 P_idle / R + E_dyn", "", "| cameras | R (fr/s) | mJ/frame | idle share |",
              "|---|---|---|---|"]
    for r in energy_table():
        lines.append(f"| {r['cameras']} | {r['rate_fps']:.0f} | {r['mJ_per_frame']:.2f} | {r['idle_share']:.3f} |")
    b = latency_budget()
    lines += ["", "## Single-camera capture-to-result budget (ms)", "", "| path | components | total |", "|---|---|---|"]
    for k, v in b.items():
        comp = ", ".join(f"{a} {x:.3f}" for a, x in v.items() if a != "total_ms")
        lines.append(f"| {k} | {comp} | {v['total_ms']:.3f} |")
    return "\n".join(lines) + "\n"
