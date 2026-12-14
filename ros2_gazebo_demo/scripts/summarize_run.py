#!/usr/bin/env python3
"""Compact summary of one run directory (what was recorded, and whether it is consistent).

    python3 scripts/summarize_run.py runs/<experiment>/<run_id>

Prints the manifest essentials, line counts per stream, frame statuses and latencies,
truth coverage (frames with a paired box for each instance), the ego's travel, control modes,
and events.  Useful for CI logs and for a first look before ``splicev-hil evaluate``.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path


def jsonl(p: Path):
    if not p.exists():
        return []
    out = []
    for line in p.read_text().splitlines():
        line = line.strip()
        if line:
            out.append(json.loads(line))
    return out


def pct(xs, q):
    if not xs:
        return None
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(q / 100.0 * (len(xs) - 1))))]


def main(run_dir: str) -> int:
    d = Path(run_dir)
    man = json.loads((d / "run_manifest.json").read_text()) if (d / "run_manifest.json").exists() else {}
    print(f"run {man.get('run_id')}  scenario {man.get('scenario_id')}  mode {man.get('mode')}  "
          f"latency {man.get('latency_mode')}  comparator {man.get('comparator', {}).get('name')}")
    streams = {s: jsonl(d / f"{s}.jsonl") for s in ("frames", "truth", "ego", "pedestrians", "control", "events")}
    print("lines:", {k: len(v) for k, v in streams.items()})

    frames = streams["frames"]
    st = Counter(f["result"]["status"] for f in frames)
    print("frame status:", dict(st))
    lat = []
    ndet = []
    for f in frames:
        t = f["result"].get("times", {})
        if t.get("t_callback_ns") and t.get("t_result_ns"):
            lat.append((t["t_result_ns"] - t["t_callback_ns"]) * 1e-6)
        if f["result"]["status"] == "OK":
            ndet.append(len(f["result"].get("detections", [])))
    if lat:
        print(f"host callback->result ms: p50 {pct(lat, 50):.2f} p99 {pct(lat, 99):.2f} max {max(lat):.2f}")
    if ndet:
        print(f"detections per OK frame: mean {sum(ndet) / len(ndet):.2f} max {max(ndet)}; "
              f"frames with >=1 detection {sum(1 for n in ndet if n)}")

    truth = streams["truth"]
    fstamps = {(f["camera_id"], f["stamp_sim_ns"]) for f in frames}
    tstamps = {(t["camera_id"], t["stamp_sim_ns"]) for t in truth}
    if fstamps or tstamps:
        print(f"stamps: frames {len(fstamps)}, truth {len(tstamps)}, identical {len(fstamps & tstamps)}")
    errs = Counter(f["result"].get("error", "")[:60] for f in frames if f["result"]["status"] != "OK")
    if errs:
        print("non-OK reasons:", dict(errs.most_common(3)))
    inst = Counter()
    vis = Counter()
    for t in truth:
        for b in t.get("boxes", []):
            inst[b["instance"]] += 1
            if b.get("visible") is not None:
                vis[b["instance"]] += 1
    print("truth frames:", len(truth), " per instance (full / visible):",
          {k: (inst[k], vis[k]) for k in sorted(inst)})

    ego = streams["ego"]
    if ego:
        e0, e1 = ego[0], ego[-1]
        vmax = max(e["v"] for e in ego)
        print(f"ego: x {e0['x']:.2f} -> {e1['x']:.2f} m over {(e1['t_ns'] - e0['t_ns']) * 1e-9:.2f} s, "
              f"v_max {vmax:.2f} m/s, v_end {e1['v']:.2f} m/s")
    peds = streams["pedestrians"]
    if peds:
        by = {}
        for p in peds:
            by.setdefault(p["name"], []).append(p)
        for name, ps in sorted(by.items()):
            moved = ((ps[-1]["x"] - ps[0]["x"]) ** 2 + (ps[-1]["y"] - ps[0]["y"]) ** 2) ** 0.5
            print(f"pedestrian {name}: {len(ps)} poses, moved {moved:.2f} m, end ({ps[-1]['x']:.2f}, {ps[-1]['y']:.2f})")
    ctl = streams["control"]
    if ctl:
        modes = Counter(c["mode"] for c in ctl)
        first_brake = next((c for c in ctl if c["mode"] == "BRAKE"), None)
        print("control modes:", dict(modes), " first BRAKE at",
              None if first_brake is None else f"{first_brake['t_ns'] * 1e-9:.3f} s ({first_brake['reason']})")
    for e in streams["events"][:20]:
        print("event:", json.dumps(e)[:200])
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(2)
    sys.exit(main(sys.argv[1]))
