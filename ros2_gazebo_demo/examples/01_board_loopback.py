"""01 - Where the milliseconds go: one frame through the board service.

Starts the board service in this process with the mock runner (colour blobs; the device interval
is *emulated* by sleeping the manuscript's A = 2.499 ms), sends 640x640 RGB frames over TCP on
the loopback, and splits every response into the stages the protocol timestamps:

    host send -> board receive -> queue -> preprocess -> device -> postprocess -> reply

The device interval is the manuscript's measurement boundary; everything else is what a vehicle
adds around it.  The 1 GbE line is *computed* (payload serialisation), not measured.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict

import numpy as np

import _common  # noqa: F401  (import path)
from splicev_hil import plotting as P
from splicev_hil.backends.remote import RemoteBackend
from splicev_hil.board.runners import MockRunner
from splicev_hil.board.server import BoardServer
from splicev_hil.results import FrameRequest, Status
from splicev_hil.sim.kinematic import ONE_GBE_RGB640_MS

A_MS = 2.499
STAGES = (  # label, start field, end field
    ("host send", "t_send_start_ns", "t_send_done_ns"),
    ("board receive", "t_recv_start_ns", "t_recv_done_ns"),
    ("queue", "t_recv_done_ns", "t_queue_done_ns"),
    ("preprocess", "t_queue_done_ns", "t_pre_done_ns"),
    ("device (emulated A)", "t_dev_start_ns", "t_dev_done_ns"),
    ("postprocess", "t_dev_done_ns", "t_post_done_ns"),
    ("reply", "t_post_done_ns", "t_result_ns"),
)


def collect(n: int, rate_hz: float = 30.0) -> np.ndarray:
    """Per-frame stage boundaries (ms after the host starts sending), warm-up excluded."""
    srv = BoardServer(MockRunner(service_ms=A_MS), host="127.0.0.1", port=0)
    srv.start()
    be = RemoteBackend("127.0.0.1", srv.port, clock_probe_hz=0)
    img = np.full((640, 640, 3), 90, np.uint8)
    img[260:420, 300:350] = (230, 20, 20)
    rows = []
    try:
        for i in range(n + 5):
            t0 = time.monotonic()
            res = be.infer(FrameRequest(i + 1, 0, int(i * 1e9 / rate_hz), img, "rgb8"), timeout_s=5.0)
            if res.status is Status.OK and i >= 5:
                t = res.times
                base = t["t_send_start_ns"]
                rows.append([(t[a] - base) / 1e6 for _, a, _ in STAGES] + [(t[b] - base) / 1e6 for _, _, b in STAGES])
            time.sleep(max(0.0, 1.0 / rate_hz - (time.monotonic() - t0)))
    finally:
        be.close()
        srv.stop()
    return np.asarray(rows)


def main(out: Path, quick: bool = False) -> Dict[str, Any]:
    rows = collect(25 if quick else 150)
    k = len(STAGES)
    starts, ends = rows[:, :k], rows[:, k:]
    dur = ends - starts
    total = ends[:, -1]
    device = dur[:, 4]
    med_start, med_dur = np.median(starts, axis=0), np.median(dur, axis=0)

    plt = P.use()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.0, 3.9), gridspec_kw={"width_ratios": [1.35, 1.0]})
    # (a) waterfall of the median frame
    colors = [P.SERIES[0], P.SERIES[0], P.MUTED, P.SERIES[2], P.SERIES[1], P.SERIES[2], P.SERIES[0]]
    for i, ((name, _, _), s, d, c) in enumerate(zip(STAGES, med_start, med_dur, colors)):
        y = k - 1 - i
        a1.barh(y, max(d, 0.004), left=s, height=0.62, color=c, edgecolor=P.SURFACE, linewidth=1.0)
        P.label_end(a1, s + max(d, 0.004), y, f"{name}  {d:.3f} ms", dx=5)
    from matplotlib.patches import Patch
    a1.legend(handles=[Patch(color=P.SERIES[0], label="transport"), Patch(color=P.MUTED, label="waiting"),
                       Patch(color=P.SERIES[2], label="board CPU"), Patch(color=P.SERIES[1], label="device")],
              loc="upper right", ncol=2)
    a1.set_yticks([])
    a1.set_xlabel("time since the host starts sending (ms), median frame")
    a1.set_title("The device interval is one stage of the response")
    a1.set_xlim(0, float(med_start[-1] + med_dur[-1]) * 1.75)
    a1.grid(axis="y", visible=False)
    # (b) distributions over frames
    for vals, name, c, y, side in ((device, "device interval", P.SERIES[1], 0.32, "right"),
                                   (total, "end-to-end (loopback)", P.SERIES[0], 0.62, "left")):
        xs = np.sort(vals)
        ys = np.arange(1, xs.size + 1) / xs.size
        a2.step(xs, ys, where="post", color=c, label=name)
        xq = float(np.quantile(vals, y))
        P.label_end(a2, xq, y, f"{name}\np50 {np.median(vals):.2f} ms", dx=-7 if side == "right" else 7, ha=side)
    gbe = A_MS + ONE_GBE_RGB640_MS
    a2.axvline(A_MS, color=P.INK2, lw=0.9, ls=(0, (3, 3)))
    P.label_end(a2, A_MS, 0.06, "A = 2.499 ms\n(manuscript)", dx=-4, ha="right", va="bottom")
    a2.axvline(gbe, color=P.INK2, lw=0.9, ls=(0, (1, 2)))
    P.label_end(a2, gbe, 0.94, f"+ 1 GbE payload\n{ONE_GBE_RGB640_MS:.2f} ms (computed)", dx=-4, ha="right", va="top")
    a2.set_xlim(0, gbe * 1.12)
    a2.set_ylim(0, 1.02)
    a2.set_xlabel("ms")
    a2.set_ylabel("share of frames")
    a2.set_title("Over frames: emulated device vs end-to-end")
    a2.legend(loc="lower right")
    table = (["frame"] + [f"{n} start ms" for n, _, _ in STAGES] + [f"{n} ms" for n, _, _ in STAGES],
             [[i] + list(starts[i]) + list(dur[i]) for i in range(len(rows))])
    P.save(fig, out / "01_board_loopback.png", table)
    return {"frames": int(len(rows)), "device_p50_ms": float(np.median(device)),
            "end_to_end_p50_ms": float(np.median(total)), "overhead_p50_ms": float(np.median(total - device)),
            "one_gbe_payload_ms": ONE_GBE_RGB640_MS}


if __name__ == "__main__":
    _common.run(main, __doc__)
