"""The crowd showcase: its episodes' commands (dry run) and the contact sheet of recorded runs."""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "ros2_ws" / "src" / "splicev_hil"))


def test_dry_run_lists_one_episode_per_world():
    env = dict(os.environ, SPLICEV_DRY_RUN="1")
    r = subprocess.run([str(ROOT / "scripts" / "showcase.sh"), "configs/backends/oracle_perfect.yaml",
                        "crowd_night", "crossing_demo", "--", "mode:=lockstep"], capture_output=True, text=True,
                       env=env, timeout=60)
    assert r.returncode == 0, r.stderr
    cmds = [line for line in r.stdout.splitlines() if "run_sim.sh" in line]
    assert len(cmds) == 2
    for w, c in zip(("crowd_night", "crossing_demo"), cmds):
        assert f"worlds/examples/{w}" in c and f"run_id:={w}" in c
        assert "snapshot_topics:=/splicev/overlay" in c and c.endswith("mode:=lockstep")
        assert "configs/backends/oracle_perfect.yaml" in c
    r = subprocess.run([str(ROOT / "scripts" / "showcase.sh")], capture_output=True, text=True, env=env, timeout=60)
    assert r.stdout.count("run_sim.sh") == 4 and "ultralytics_dpub.yaml" in r.stdout


def test_contact_sheet_of_recorded_runs(tmp_path):
    pytest.importorskip("matplotlib")
    Image = pytest.importorskip("PIL.Image")
    import contact_sheet
    from splicev_hil.scenarios.families import crowd_crossing
    from splicev_hil.sim.kinematic import Comparator, run_episode
    spec = crowd_crossing({"group": 2, "counter": 1, "walkers": 0, "standing": 0, "jitter": False}, 0)
    runs = tmp_path / "showcase"
    for name in ("a", "b"):
        d = Path(run_episode(spec, Comparator.of(name, "perfect", "ideal"), str(runs), run_id=name)["run_dir"])
        t0 = json.loads((d / "ego.jsonl").read_text().splitlines()[0])["t_ns"]
        with (d / "snapshots.jsonl").open("w") as fh:
            for k in range(30):     # stand-ins for the recorder's overlay JPEGs
                stamp = int(t0 + k * 5e8)
                f = d / "snapshots" / "splicev_overlay" / f"{stamp:015d}.jpg"
                f.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(np.full((64, 64, 3), 40 + 6 * k, np.uint8)).save(f)
                fh.write(json.dumps({"topic": "/splicev/overlay", "stamp_sim_ns": stamp,
                                     "file": str(f.relative_to(d))}) + "\n")
    out = tmp_path / "sheet.jpg"
    assert contact_sheet.main([str(runs), "--out", str(out), "--cols", "4"]) == 0
    assert out.stat().st_size > 5_000
    md = out.with_suffix(".md").read_text()
    assert md.count("# Run") == 2
    assert contact_sheet.main([str(tmp_path / "nothing")]) == 1
