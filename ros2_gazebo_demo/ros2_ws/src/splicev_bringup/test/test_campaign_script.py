"""The campaign runner's plan and launch commands (no ROS needed)."""
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[4]
spec = importlib.util.spec_from_file_location("run_experiment", ROOT / "scripts" / "run_experiment.py")
rx = importlib.util.module_from_spec(spec)
sys.modules["run_experiment"] = rx          # dataclasses resolve annotations through sys.modules
spec.loader.exec_module(rx)

CFG = {"comparators": [{"name": "a", "backend": "configs/backends/mock.yaml"},
                       {"name": "b", "backend": "configs/backends/oracle_perfect.yaml"}],
       "timing_modes": ["lockstep-deployment", "realtime"]}


def test_plan_pairs_every_comparator_with_every_scenario(tmp_path):
    dirs = [tmp_path / "s1", tmp_path / "s2"]
    eps = rx.plan(CFG, dirs, str(tmp_path / "runs"))
    assert len(eps) == 2 * 2 * 2
    assert {e.run_id for e in eps} == {f"{c}__{t}__{s}" for c in "ab" for t in CFG["timing_modes"] for s in ("s1", "s2")}
    assert len(rx.plan(CFG, dirs, "r", only=["b"], timings=["realtime"])) == 2
    assert len(rx.plan(CFG, dirs, "r", limit=3)) == 3
    with pytest.raises(ValueError):
        rx.plan(CFG, dirs, "r", timings=["fast"])


def test_command_maps_timing_modes(tmp_path):
    ep = rx.Episode("b", "configs/backends/oracle_perfect.yaml", "lockstep-measured", str(tmp_path / "s1"), "s1",
                    str(tmp_path / "runs"))
    cmd = rx.command(ep)
    assert cmd[:4] == ["ros2", "launch", "splicev_bringup", "experiment.launch.py"]
    kv = dict(x.split(":=", 1) for x in cmd[4:])
    assert kv["mode"] == "lockstep" and kv["latency_mode"] == "measured" and kv["enable_motion"] == "true"
    assert kv["run_id"] == "b__lockstep-measured__s1" and kv["gui"] == "false" and kv["headless_rendering"] == "true"
    assert "gz_partition" not in kv
    kv = dict(x.split(":=", 1) for x in rx.command(ep, partition="splicev_7_1")[4:])
    assert kv["gz_partition"] == "splicev_7_1"


def test_done_requires_final_manifest(tmp_path):
    ep = rx.Episode("a", "x", "realtime", "s", "sid", str(tmp_path))
    assert not rx.done(ep)
    ep.run_dir.mkdir(parents=True)
    (ep.run_dir / "run_manifest.json").write_text(json.dumps({"run_id": ep.run_id}))
    assert not rx.done(ep)
    (ep.run_dir / "run_manifest.json").write_text(json.dumps({"run_id": ep.run_id, "counts": {"frames": 3}}))
    assert rx.done(ep)


def test_dry_run_on_the_smoke_experiment(tmp_path, capsys):
    rc = rx.main([str(ROOT / "configs" / "experiments" / "phase2_smoke.yaml"), "--worlds", str(tmp_path / "w"),
                  "--runs", str(tmp_path / "r"), "--dry-run", "--timing", "realtime"])
    out = capsys.readouterr().out.strip().splitlines()
    assert rc == 0 and len(out) == 2 and all(line.startswith("ros2 launch splicev_bringup") for line in out)
