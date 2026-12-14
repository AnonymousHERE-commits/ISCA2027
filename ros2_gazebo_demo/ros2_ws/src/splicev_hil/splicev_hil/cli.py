"""``splicev-hil``: command line of the SPLICE-V hardware-in-the-loop experiment.

Board side (VE2302 processing system, or any host for bring-up)
    serve            run the board inference service
Workstation
    smoke            in-process service + client loop on synthetic frames (no hardware)
    probe            identity, statistics, clock offset and optional power window of a service
    replay-bench     send frames at a fixed rate to a service; latency, drops, energy (network replay)
    splicev-slice    the SPLICE-V G07 toy slice on reference / emulated / board, P1 boundaries
    budget           ingress / device / energy budget tables
    load             multi-camera queueing model (phases, admission order, ingress link)
    scenarios        generate Gazebo worlds + bridge configs + truth from an experiment file
    kinematic        ROS-free closed-loop study (scenarios x comparators) -> run directories
    evaluate         metrics.json + report.md for run directories
    compare          paired comparison of evaluated runs against a baseline comparator
    backend-check    before a run: does a remote backend's board service answer?
    weights          check, fetch, add or inspect model weights (inspect: the format, a trial on
                     Gazebo frames and the backend file that runs it)
"""
from __future__ import annotations

import argparse
import glob
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np


def load_config(path: str) -> Dict[str, Any]:
    text = Path(path).read_text()
    if path.endswith((".yaml", ".yml")):
        try:
            import yaml  # type: ignore
        except ImportError:
            raise SystemExit("reading YAML needs PyYAML (pip install pyyaml); JSON files work without it")
        return yaml.safe_load(text)
    return json.loads(text)


def _print(obj: Any) -> None:
    print(json.dumps(obj, indent=2, default=str))


# --------------------------------------------------------------------------- board side

def cmd_serve(a: argparse.Namespace) -> int:
    from .board.frame_api import NotReadyError
    from .board.power import PowerSampler
    from .board.preprocess import InputSpec
    from .board.server import BoardServer
    profile = load_config(a.board_profile) if a.board_profile else {}
    svc = profile.get("service", {})
    worker_cpus = svc.get("worker_cpus")
    if a.runner == "mock":
        from .board.runners import MockRunner
        runner = MockRunner(InputSpec(), service_ms=a.mock_service_ms, jitter_ms=a.mock_jitter_ms)
    elif a.runner == "yolo26":
        from .board.yolo26 import Yolo26Runner
        if not a.release:
            print("board service not started: --runner yolo26 needs --release <release dir>", file=sys.stderr)
            return 2
        try:
            runner = Yolo26Runner(a.release, _yolo26_options(a))
        except NotReadyError as exc:
            print(f"board service not started: {exc}", file=sys.stderr)
            return 2
        if a.engine == "ort":     # ONNX Runtime spreads over both cores; the profile's pinning is for XRT waits
            worker_cpus = None
    else:
        from .board.splicev_adapter import SpliceVCheckout, SpliceVFrameRunner
        try:
            runner = SpliceVFrameRunner(SpliceVCheckout(a.splicev_repo), a.release, a.graph_mode, a.timeout_ms,
                                        require_deployable=not a.allow_nondeployable, native=(a.runner == "splicev-native"))
        except NotReadyError as exc:
            print(f"board service not started: {exc}", file=sys.stderr)
            return 2
    power = PowerSampler.from_file(a.rail_map, a.power_rate_hz) if a.rail_map else None
    prio = {int(k): int(v) for k, v in (svc.get("priorities") or {}).items()}
    srv = BoardServer(runner, a.host, a.port, a.policy or svc.get("policy", "fifo"), prio,
                      a.max_queue_ms if a.max_queue_ms is not None else svc.get("max_queue_ms", 0.0), power,
                      a.io_cpus if a.io_cpus is not None else svc.get("io_cpus"),
                      a.worker_cpus if a.worker_cpus is not None else worker_cpus,
                      a.fifo_priority if a.fifo_priority is not None else svc.get("worker_fifo_priority"),
                      a.log, profile.get("board"), warmup=a.warmup)
    import signal

    def _on_sigterm(signum: int, _frame: Any) -> None:
        # e.g. the board's login manager ending the SSH session the service was started from
        logging.getLogger("splicev_hil.board").warning("board service: SIGTERM received (pid %d), stopping",
                                                       os.getpid())
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, _on_sigterm)
    srv.serve_forever()
    logging.getLogger("splicev_hil.board").info("board service stopped")
    return 0


def _yolo26_options(a: argparse.Namespace):
    from .board.yolo26 import Yolo26Options
    classes = [int(c) for c in a.classes.split(",")] if getattr(a, "classes", None) else None
    return Yolo26Options(engine=a.engine, variant=a.variant or "", threads=a.threads, conf=a.conf, iou=a.iou,
                         max_det=a.max_det, classes=classes, snapshot=a.snapshot, network_name=a.network_name,
                         verify=not a.no_verify)


def cmd_yolo26_check(a: argparse.Namespace) -> int:
    from .board.frame_api import NotReadyError
    from .board.yolo26 import self_check
    try:
        rep = self_check(a.release, _yolo26_options(a), repeats=a.repeats)
    except NotReadyError as exc:
        print(f"not ready: {exc}", file=sys.stderr)
        return 2
    if a.out:
        Path(a.out).write_text(json.dumps(rep, indent=2, default=str))
    _print({k: rep[k] for k in ("ok", "strict", "release", "matched", "unmatched", "max_score_diff",
                                "max_box_diff_px", "engine_ms")} | {"where": rep["identity"]["where"],
                                                                    "engine": rep["identity"]["engine"]})
    return 0 if rep["ok"] in (True, None) else 1


def _add_yolo26_args(s: argparse.ArgumentParser) -> None:
    s.add_argument("--release", help="YOLO26 release directory (scripts/versal.py export), or SPLICE-V release.json")
    s.add_argument("--engine", choices=["ort", "vart", "ort-vitisai"], default="ort",
                   help="yolo26: ort = ONNX Runtime on the A72 cores; vart / ort-vitisai = the AIE-ML NPU")
    s.add_argument("--variant", choices=["end2end", "raw"], help="yolo26: which exported head (default: the release's)")
    s.add_argument("--threads", type=int, default=0, help="yolo26 ort: intra-op threads (0 = one per core)")
    s.add_argument("--conf", type=float, default=0.25, help="yolo26: score threshold")
    s.add_argument("--iou", type=float, default=0.7, help="yolo26 raw head: NMS IoU")
    s.add_argument("--max-det", type=int, default=300)
    s.add_argument("--classes", help="yolo26: comma-separated COCO class ids to keep (default: all)")
    s.add_argument("--snapshot", help="yolo26 vart: NPU snapshot directory (default: the release's)")
    s.add_argument("--network-name", help="yolo26 vart: network name inside the snapshot")
    s.add_argument("--no-verify", action="store_true", help="yolo26: skip the SHA-256 check of the release files")


# --------------------------------------------------------------------------- workstation

def _synthetic_frames(n: int, size: int = 640, seed: int = 0) -> List[np.ndarray]:
    rng = np.random.default_rng(seed)
    out = []
    for k in range(n):
        img = np.full((size, size, 3), (90, 110, 120), dtype=np.uint8)
        for _ in range(int(rng.integers(0, 4))):
            x, y = int(rng.integers(0, size - 60)), int(rng.integers(0, size - 140))
            img[y:y + int(rng.integers(40, 140)), x:x + int(rng.integers(16, 60))] = (220, 20, 20)
        out.append(img)
    return out


def cmd_smoke(a: argparse.Namespace) -> int:
    from .backends.remote import RemoteBackend
    from .board.runners import MockRunner
    from .board.server import BoardServer
    from .results import FrameRequest, Status
    srv = BoardServer(MockRunner(service_ms=a.service_ms), "127.0.0.1", 0)
    srv.start()
    be = RemoteBackend("127.0.0.1", srv.port, clock_probe_hz=20)
    try:
        frames = _synthetic_frames(a.frames)
        lat, ok = [], 0
        for i, img in enumerate(frames, start=1):
            res = be.infer(FrameRequest(i, 0, i * 33_333_333, img, "rgb8", time.monotonic_ns()), timeout_s=5)
            ok += res.status is Status.OK
            if res.host_latency_ms() is not None:
                lat.append(res.host_latency_ms())
        est = be.wait_clock(4, 5)
        _print({"frames": a.frames, "ok": ok, "host_latency_ms_p50": float(np.median(lat)) if lat else None,
                "server": be.server_identity.get("runner"), "clock": None if est is None else est.to_dict(),
                "server_stats": be.probe({"kind": "stats"}).get("stats")})
        return 0 if ok == a.frames else 1
    finally:
        be.close()
        srv.stop()


def cmd_probe(a: argparse.Namespace) -> int:
    from .backends.remote import RemoteBackend
    be = RemoteBackend(a.host, a.port, clock_probe_hz=20, reconnect=False)
    try:
        est = be.wait_clock(a.clock_samples, 10)
        out = {"identity": be.server_identity, "clock": None if est is None else est.to_dict(),
               "stats": be.probe({"kind": "stats"}).get("stats")}
        if a.hwmon:
            out["hwmon"] = be.probe({"kind": "hwmon"}).get("hwmon")
        if a.power_seconds:
            be.probe({"kind": "power_start"})
            time.sleep(a.power_seconds)
            out["power"] = be.probe({"kind": "power_stop"})
        _print(out)
        return 0
    finally:
        be.close()


def cmd_backend_check(a: argparse.Namespace) -> int:
    """Before a run: a remote backend's board service must answer, or the run gets no detections."""
    path = Path(os.path.expanduser(a.config))
    root = os.environ.get("SPLICEV_HIL_ROOT")
    if not path.exists() and not path.is_absolute() and root and (Path(root) / path).exists():
        path = Path(root) / path
    if not path.exists():
        print(f"no backend file {a.config}", file=sys.stderr)
        return 2
    cfg = load_config(str(path)) or {}
    if cfg.get("type") != "remote":
        print(f"backend {path.name}: {cfg.get('type')} (on this computer)")
        return 0
    from .backends.remote import RemoteBackend
    host, port = str(cfg.get("host")), int(cfg.get("port", 9900))
    target = cfg.get("ssh_target") or f"<user>@{host}"
    try:
        be = RemoteBackend(host, port, connect_timeout_s=a.timeout, reconnect=False, clock_probe_hz=0)
    except Exception as exc:  # noqa: BLE001 - refused, unreachable, timed out, or not a board service
        print(f"no board service at {host}:{port} ({exc}); a run now would get no detections.\n"
              f"  start it:  python3 scripts/versal.py start {target}\n"
              f"  its log:   python3 scripts/versal.py logs {target}", file=sys.stderr)
        return 3
    try:
        from .backends.remote import release_mismatch
        ident = be.server_identity
        runner = ident.get("runner") or {}
        release = (runner.get("release") or {}).get("release")
        print(f"board service at {host}:{port}: {ident.get('kind')}/{ident.get('model_version')}"
              f"{' ' + release if release else ''} on {ident.get('host')}"
              f"{' (' + runner['where'] + ')' if runner.get('where') else ''}")
        why = release_mismatch(cfg.get("release"), ident, target)
        if why:
            print(why, file=sys.stderr)
            return 3
        return 0
    finally:
        be.close()


def _load_frames(src: Optional[str], n: int) -> List[np.ndarray]:
    if not src:
        return _synthetic_frames(n)
    files = sorted(glob.glob(str(Path(src) / "*.npy")))
    if files:
        return [np.load(f) for f in files[:n]]
    try:
        import cv2  # type: ignore
    except ImportError:
        raise SystemExit("reading image files needs OpenCV; provide .npy frames instead")
    imgs = []
    for f in sorted(glob.glob(str(Path(src) / "*.png")) + glob.glob(str(Path(src) / "*.jpg")))[:n]:
        imgs.append(np.ascontiguousarray(cv2.imread(f, cv2.IMREAD_COLOR)[..., ::-1]))
    return imgs


def cmd_replay_bench(a: argparse.Namespace) -> int:
    """Network replay (Phase 4): fixed-rate offered load per camera, measured end to end."""
    from .backends.remote import RemoteBackend
    from .evaluation.timing import stats
    from .pipeline import PerceptionPipeline
    from .recording import RunRecorder, new_run_id
    from .results import FrameRequest
    frames = _load_frames(a.frames_dir, a.frames)
    be = RemoteBackend(a.host, a.port, result_timeout_s=a.timeout_ms / 1e3, frame_crc=a.frame_crc,
                       max_queue_ms=a.board_max_queue_ms, clock_probe_hz=5)
    rid = new_run_id("replay")
    rec = RunRecorder(str(Path(a.out) / rid))
    est0 = be.wait_clock(8, 10)
    rec.manifest(run_id=rid, mode="network-replay", clock="host", rate_hz=a.rate, cameras=a.cameras,
                 phase=a.phase, comparator={"name": a.name, "identity": be.identity()},
                 clock_offset=None if est0 is None else est0.to_dict())
    results = []

    def on_result(res, req):
        results.append(res)
        rec.write("frames", {"camera_id": res.camera_id, "frame_id": res.frame_id, "stamp_sim_ns": res.stamp_sim_ns,
                             "t_resolved_sim_ns": None, "result": res.to_dict()})

    pipe = PerceptionPipeline(be, on_result, a.max_in_flight, a.policy, None, a.timeout_ms / 1e3)
    power = None
    if a.power:
        time.sleep(a.warmup_s)
        be.probe({"kind": "power_start"})
    period = 1.0 / a.rate
    t0 = time.monotonic()
    k = 0
    fid = 0
    while k < a.periods:
        base = t0 + k * period
        for cam in range(a.cameras):
            target = base + (cam * period / a.cameras if a.phase == "staggered" else 0.0)
            delay = target - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            fid += 1
            img = frames[fid % len(frames)]
            pipe.submit(FrameRequest(fid, cam, int(target * 1e9), img, "rgb8", time.monotonic_ns()))
        k += 1
    time.sleep(max(0.5, 3 * a.timeout_ms / 1e3))
    if a.power:
        power = be.probe({"kind": "power_stop"})
    pipe.close()
    est = be.clock_estimate()
    lat = [r.host_latency_ms() for r in results if r.host_latency_ms() is not None and r.status.name == "OK"]
    dev = [r.device_service_ms() for r in results if r.device_service_ms() is not None]
    resp = [r.board_response_ms() for r in results if r.board_response_ms() is not None]
    summary = {"run_dir": str(rec.dir), "offered": len(results), "status": pipe.counts(),
               "host_callback_result_ms": stats(lat), "device_service_ms": stats(dev), "board_response_ms": stats(resp),
               "clock": None if est is None else est.to_dict(), "power": power,
               "server_stats": be.probe({"kind": "stats"}).get("stats")}
    rec.write_json("summary_replay.json", summary)
    rec.close()
    be.close()
    _print(summary)
    return 0


def cmd_splicev_slice(a: argparse.Namespace) -> int:
    from .board.splicev_adapter import SliceProbe, SpliceVCheckout
    probe = SliceProbe(SpliceVCheckout(a.splicev_repo), a.backend, a.release, a.xclbin, a.graph_mode, a.timeout_ms)
    try:
        rep = probe.run(a.seeds)
    finally:
        probe.close()
    if a.out:
        Path(a.out).write_text(json.dumps(rep, indent=2, default=str) + "\n")
    _print({k: rep[k] for k in ("kind", "backend", "pass", "elapsed_s", "provenance", "checkout")})
    return 0 if rep["pass"] else 1


def cmd_budget(a: argparse.Namespace) -> int:
    from .budget import markdown
    print(markdown())
    return 0


def cmd_load(a: argparse.Namespace) -> int:
    from .sim.load import simulate_camera_load
    rows = []
    for n in a.cameras:
        r = simulate_camera_load(n, service_ms=a.service_ms, phase=a.phase, policy=a.policy, periods=a.periods,
                                 uplink_ms=a.uplink_ms)
        s = r.summary()
        worst = max((v["p99_ms"] or 0.0) for v in s["per_camera"].values())
        drops = sum(v["dropped_ingress"] + v["dropped_device"] for v in s["per_camera"].values())
        rows.append({"cameras": n, "device_util": round(s["device_utilisation"], 4),
                     "link_util": round(s["link_utilisation"], 4), "worst_p99_ms": round(worst, 3),
                     "front_p99_ms": s["per_camera"][0]["p99_ms"], "drops": drops,
                     "aligned_last_completion_ms": s["last_completion_in_period_ms"]})
    if getattr(a, "markdown", False):
        print("| cameras | device util. | link util. | front camera p99 ms | worst camera p99 ms | drops | "
              "last completion in period ms |")
        print("|---|---|---|---|---|---|---|")
        for r in rows:
            last = r["aligned_last_completion_ms"]
            print(f"| {r['cameras']} | {r['device_util']:.3f} | {r['link_util']:.3f} | {r['front_p99_ms']:.3f} | "
                  f"{r['worst_p99_ms']:.3f} | {r['drops']} | {'-' if last is None or last != last else f'{last:.3f}'} |")
        return 0
    _print(rows)
    return 0


def cmd_scenarios(a: argparse.Namespace) -> int:
    from .scenarios import generate, write_bundle, write_index
    cfg = load_config(a.experiment)
    sc = cfg["scenarios"]
    specs = generate(sc["family"], sc.get("grid", {}), sc.get("seeds", [0]))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for s in specs:
        write_bundle(s, str(out), markers=not a.no_markers)
    write_index(specs, str(out))
    print(f"{len(specs)} scenarios -> {out}")
    return 0


def cmd_kinematic(a: argparse.Namespace) -> int:
    from .evaluation.report import compare, compare_markdown, evaluate_run
    from .scenarios import generate
    from .sim import Comparator, run_episode
    cfg = load_config(a.experiment)
    sc = cfg["scenarios"]
    specs = generate(sc["family"], sc.get("grid", {}), sc.get("seeds", [0]))
    comps = [Comparator.of(c["name"], c.get("profile", "perfect"), c.get("timing", "ideal"))
             for c in cfg["kinematic"]["comparators"]]
    out = Path(a.out)
    metrics = []
    for i, spec in enumerate(specs):
        for comp in comps:
            s = run_episode(spec, comp, str(out), seed=spec.seed)
            metrics.append(evaluate_run(s["run_dir"], cfg.get("evaluation")))
        print(f"[{i + 1}/{len(specs)}] {spec.scenario_id} done", file=sys.stderr)
    base = cfg["kinematic"].get("baseline", comps[0].name)
    c = compare(metrics, base, n_boot=a.boot)
    (out / "comparison.json").write_text(json.dumps(c, indent=2, default=str) + "\n")
    (out / "comparison.md").write_text(compare_markdown(c))
    print(compare_markdown(c))
    return 0


def cmd_evaluate(a: argparse.Namespace) -> int:
    from .evaluation.report import evaluate_run
    cfg = load_config(a.config) if a.config else None
    for d in a.runs:
        m = evaluate_run(d, cfg)
        p = m["events"].get("primary", {})
        print(f"{d}: first_reliable {p.get('first_reliable_s')} min_sep {p.get('min_separation_m')} "
              f"coverage {m['timing'].get('coverage')}")
    return 0


def cmd_compare(a: argparse.Namespace) -> int:
    from .evaluation.report import compare, compare_markdown, evaluate_run
    metrics = []
    for d in a.runs:
        p = Path(d) / "metrics.json"
        metrics.append(json.loads(p.read_text()) if p.exists() else evaluate_run(d))
    c = compare(metrics, a.baseline, n_boot=a.boot)
    if a.out:
        Path(a.out).write_text(compare_markdown(c))
    print(compare_markdown(c))
    return 0


def cmd_campaign(a: argparse.Namespace) -> int:
    from .evaluation.campaign import report
    from .theory import BrakingModel
    cfg = load_config(a.config) if a.config else None
    if cfg and "evaluation" in cfg:         # an experiment file: use its evaluation settings
        cfg = cfg["evaluation"]
    r = report(a.paths, cfg, out=a.out or (a.paths[0] if len(a.paths) == 1 else None),
               braking=BrakingModel(a_max=a.a_max, jerk=a.jerk, tau=a.tau, control_hz=a.control_hz),
               pooled_metrics=not a.no_pooled, cached=a.cached)
    from .evaluation.campaign import cells_markdown, comparators_markdown, stages_markdown, strata_markdown
    if r["comparators"]:
        print(comparators_markdown(r["comparators"]))
        print()
        for extra in (stages_markdown(r["comparators"]), strata_markdown(r["comparators"])):
            if extra:
                print(extra)
                print()
    print(cells_markdown(r["cells"]))
    return 0


def cmd_weights(a: argparse.Namespace) -> int:
    from . import weights as W
    if a.action == "inspect":
        if not a.file:
            print("weights inspect needs the file", file=sys.stderr)
            return 2
        from .weights_inspect import inspect, render
        root = W.repo_root()
        if root is None:
            print("run this inside the repository (or set SPLICEV_HIL_ROOT)", file=sys.stderr)
            return 2
        rep = inspect(a.file, root, splicev_repo=a.splicev_repo, frames=a.frames, write=not a.no_write,
                      device=a.device)
        print(render(rep))
        return 0 if rep.get("ok") else 1
    if a.action == "add":
        if not a.file or not a.name:
            print("weights add needs the file and --name", file=sys.stderr)
            return 2
        e = W.add(a.file, a.name, a.source, a.license, a.notes or "")
        print(f"{e['name']}: {e['file']}  {e['bytes']} bytes  sha256 {e['sha256']}")
        return 0
    if a.action == "fetch":
        for r in W.fetch([a.name] if a.name else None):
            print(f"{r['status']:18s} {r['name']:16s} {r['file']}")
        a.quick = False
    rows = W.check_all(content=not a.quick)
    if not rows:
        print("no weights listed (weights/manifest.json)")
        return 1
    if a.name:                  # fetch/check of one entry answers for that entry only
        rows = [r for r in rows if r["name"] == a.name]
        if not rows:
            print(f"no entry named {a.name} in weights/manifest.json", file=sys.stderr)
            return 1
    for r in rows:
        print(f"{r['status']:8s} {r['name']:16s} {r['file']}  {r['bytes']} bytes")
    if any(r["status"] == "pointer" for r in rows):
        print(f"pointer: listed and tracked, content not pulled -- {W.PULL_HINT}")
    bad = [r for r in rows if r["status"] in ("missing", "mismatch") or (r["status"] == "pointer" and not a.allow_pointers)]
    return 1 if bad else 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="splicev-hil", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-v", "--verbose", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("serve", help="board inference service")
    s.add_argument("--runner", choices=["mock", "yolo26", "splicev", "splicev-native"], default="mock")
    s.add_argument("--host", default="0.0.0.0")
    s.add_argument("--port", type=int, default=9900)
    s.add_argument("--policy", choices=["fifo", "round_robin", "priority"])
    s.add_argument("--max-queue-ms", type=float)
    s.add_argument("--board-profile", help="configs/boards/<board>.yaml")
    s.add_argument("--rail-map", help="JSON rail map for power windows")
    s.add_argument("--power-rate-hz", type=float, default=1000.0)
    s.add_argument("--io-cpus", type=int, nargs="*")
    s.add_argument("--worker-cpus", type=int, nargs="*")
    s.add_argument("--fifo-priority", type=int)
    s.add_argument("--log", help="JSONL log of every frame (board clock)")
    s.add_argument("--warmup", type=int, default=3)
    s.add_argument("--mock-service-ms", type=float, default=0.0, help="emulated device interval of the mock")
    s.add_argument("--mock-jitter-ms", type=float, default=0.0)
    s.add_argument("--splicev-repo", help="SPLICE-V implementation (default: $SPLICEV_REPO, else the artifact repository this folder sits in)")
    _add_yolo26_args(s)
    s.add_argument("--graph-mode", default="auto")
    s.add_argument("--timeout-ms", type=int, default=1000)
    s.add_argument("--allow-nondeployable", action="store_true", help="bring-up only: accept a non-deployable manifest")
    s.set_defaults(fn=cmd_serve)

    s = sub.add_parser("yolo26-check", help="board: run a YOLO26 release's parity frames, compare, time")
    _add_yolo26_args(s)
    s.add_argument("--repeats", type=int, default=3, help="timed passes over the parity frames")
    s.add_argument("--out", help="write the full report (JSON)")
    s.set_defaults(fn=cmd_yolo26_check)

    s = sub.add_parser("smoke", help="in-process loopback with the mock runner")
    s.add_argument("--frames", type=int, default=20)
    s.add_argument("--service-ms", type=float, default=2.5)
    s.set_defaults(fn=cmd_smoke)

    s = sub.add_parser("backend-check", help="before a run: does the backend of this file answer? (exit 3: no)")
    s.add_argument("config", help="configs/backends/*.yaml")
    s.add_argument("--timeout", type=float, default=5.0, help="seconds for the board to answer")
    s.set_defaults(fn=cmd_backend_check)

    s = sub.add_parser("probe", help="query a running service")
    s.add_argument("--host", required=True)
    s.add_argument("--port", type=int, default=9900)
    s.add_argument("--clock-samples", type=int, default=16)
    s.add_argument("--hwmon", action="store_true")
    s.add_argument("--power-seconds", type=float, default=0.0)
    s.set_defaults(fn=cmd_probe)

    s = sub.add_parser("replay-bench", help="fixed-rate network replay against a service")
    s.add_argument("--host", required=True)
    s.add_argument("--port", type=int, default=9900)
    s.add_argument("--name", default="board")
    s.add_argument("--frames-dir", help="directory of .npy (RGB uint8) or image frames; synthetic if absent")
    s.add_argument("--frames", type=int, default=64)
    s.add_argument("--rate", type=float, default=30.0, help="frames/s per camera")
    s.add_argument("--cameras", type=int, default=1)
    s.add_argument("--phase", choices=["aligned", "staggered"], default="aligned")
    s.add_argument("--periods", type=int, default=300)
    s.add_argument("--policy", choices=["fifo", "round_robin", "priority"], default="fifo")
    s.add_argument("--max-in-flight", type=int, default=1)
    s.add_argument("--timeout-ms", type=float, default=500.0)
    s.add_argument("--board-max-queue-ms", type=int, default=0)
    s.add_argument("--frame-crc", action="store_true")
    s.add_argument("--power", action="store_true", help="bracket the run with a power window")
    s.add_argument("--warmup-s", type=float, default=30.0)
    s.add_argument("--out", default="runs")
    s.set_defaults(fn=cmd_replay_bench)

    s = sub.add_parser("splicev-slice", help="SPLICE-V toy slice conformance (P1 boundaries)")
    s.add_argument("--splicev-repo")
    s.add_argument("--backend", choices=["reference", "emulated", "board"], default="reference")
    s.add_argument("--release")
    s.add_argument("--xclbin")
    s.add_argument("--graph-mode")
    s.add_argument("--timeout-ms", type=int, default=5000)
    s.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    s.add_argument("--out")
    s.set_defaults(fn=cmd_splicev_slice)

    s = sub.add_parser("budget", help="ingress, device and energy budget tables")
    s.set_defaults(fn=cmd_budget)

    s = sub.add_parser("load", help="multi-camera queueing model")
    s.add_argument("--cameras", type=int, nargs="+", default=[1, 3, 6, 9])
    s.add_argument("--service-ms", type=float, default=2.499)
    s.add_argument("--phase", choices=["aligned", "staggered"], default="aligned")
    s.add_argument("--policy", choices=["fifo", "priority"], default="fifo")
    s.add_argument("--uplink-ms", type=float, default=0.0)
    s.add_argument("--periods", type=int, default=300)
    s.add_argument("--markdown", action="store_true", help="print a Markdown table")
    s.set_defaults(fn=cmd_load)

    s = sub.add_parser("scenarios", help="generate Gazebo scenario bundles")
    s.add_argument("experiment", help="configs/experiments/<file>.yaml")
    s.add_argument("--out", default="generated_worlds")
    s.add_argument("--no-markers", action="store_true", help="omit the PerceptionMarkers system")
    s.set_defaults(fn=cmd_scenarios)

    s = sub.add_parser("kinematic", help="ROS-free closed-loop study")
    s.add_argument("experiment")
    s.add_argument("--out", default="runs/kinematic")
    s.add_argument("--boot", type=int, default=10000)
    s.set_defaults(fn=cmd_kinematic)

    s = sub.add_parser("evaluate", help="evaluate run directories")
    s.add_argument("runs", nargs="+")
    s.add_argument("--config", help="evaluation settings (target, thresholds, k-of-n)")
    s.set_defaults(fn=cmd_evaluate)

    s = sub.add_parser("weights", help="the repository's model weights: check them, add one to the manifest, or "
                                       "inspect one (its format, a trial on Gazebo frames, the backend file to run it)")
    s.add_argument("action", choices=["check", "fetch", "add", "inspect"])
    s.add_argument("file", nargs="?", help="add, inspect: the file, placed under weights/")
    s.add_argument("--splicev-repo", help="inspect: the SPLICE-V checkout whose detector/splice_det reads the "
                                          "checkpoint (default: $SPLICEV_REPO, else the artifact repository this folder sits in)")
    s.add_argument("--frames", type=int, default=4, help="inspect: Gazebo sample frames to run (0: all 16)")
    s.add_argument("--device", help="inspect: cuda:0, cpu (default: the GPU when there is one)")
    s.add_argument("--no-write", action="store_true", help="inspect: do not write the backend file")
    s.add_argument("--name", help="add: entry name (e.g. splice-coco-e-s0); fetch, check: only this entry")
    s.add_argument("--source", default="", help="add: where the file comes from")
    s.add_argument("--license", default="", help="add: its licence")
    s.add_argument("--notes", help="add: free text (training run, dataset, ...)")
    s.add_argument("--quick", action="store_true", help="check: sizes only, no hashing")
    s.add_argument("--allow-pointers", action="store_true", help="check: LFS pointers (not pulled) are fine")
    s.set_defaults(fn=cmd_weights)

    s = sub.add_parser("campaign", help="decision chain of every run, link by link, beside the theory")
    s.add_argument("paths", nargs="+", help="run directories, or directories holding runs")
    s.add_argument("--config", help="evaluation settings, or the experiment file (its 'evaluation' block)")
    s.add_argument("--out", help="where campaign.md/.csv/.json go (default: the single path given)")
    s.add_argument("--a-max", type=float, default=8.0, help="theory: controller deceleration cap (m/s^2)")
    s.add_argument("--jerk", type=float, default=30.0, help="theory: controller jerk (m/s^3)")
    s.add_argument("--tau", type=float, default=0.15, help="theory: speed-loop lag of the vehicle (s)")
    s.add_argument("--control-hz", type=float, default=50.0, help="theory: controller rate")
    s.add_argument("--no-pooled", action="store_true", help="skip pooled detection/latency (faster)")
    s.add_argument("--cached", action="store_true", help="use each run's metrics.json instead of evaluating it afresh")
    s.set_defaults(fn=cmd_campaign)

    s = sub.add_parser("compare", help="paired comparison against a baseline comparator")
    s.add_argument("runs", nargs="+")
    s.add_argument("--baseline", required=True)
    s.add_argument("--boot", type=int, default=10000)
    s.add_argument("--out")
    s.set_defaults(fn=cmd_compare)
    return ap


def main(argv: Optional[List[str]] = None) -> int:
    a = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if a.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    return int(a.fn(a) or 0)


if __name__ == "__main__":
    sys.exit(main())
