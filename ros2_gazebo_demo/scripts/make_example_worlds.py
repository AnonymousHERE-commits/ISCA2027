#!/usr/bin/env python3
"""Regenerate the example scenario bundles shipped in ros2_ws/src/splicev_gazebo/worlds/examples.

The examples are ordinary generator output (``splicev_hil.scenarios``); the test suite checks
that the shipped files equal a fresh generation, so they never drift from the generator.

    python3 scripts/make_example_worlds.py [--check]
    python3 scripts/make_example_worlds.py --demo-out demo/worlds   # + presentation (chase) camera

The demo variants add a camera behind the ego (``/ego/chase/image``) used only for figures and
animations; perception never sees it and the scenario ids are unchanged.
"""
from __future__ import annotations

import argparse
import filecmp
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ros2_ws" / "src" / "splicev_hil"))

from splicev_hil.scenarios import FAMILIES, write_bundle  # noqa: E402

OUT = ROOT / "ros2_ws" / "src" / "splicev_gazebo" / "worlds" / "examples"

# name -> (family, factors, seed, what it shows)
EXAMPLES = {
    "smoke": ("smoke", {}, 0, "plumbing: red primitive pedestrians for the mock detector, 10 km/h"),
    "crossing_nominal": ("occluded_crossing", {"ego_speed_kmh": 50, "ttc_s": 2.0, "overlap": "none",
                                               "lighting": "noon"}, 0,
                         "pedestrian steps out from behind a parked van, 50 km/h, TTC 2.0 s, noon"),
    "crossing_critical": ("occluded_crossing", {"ego_speed_kmh": 40, "ttc_s": 1.4, "overlap": "heavy",
                                                "lighting": "dusk"}, 0,
                          "critical case: 40 km/h, TTC 1.4 s, second pedestrian heavily overlapping, dusk"),
    "crossing_demo": ("occluded_crossing", {"ego_speed_kmh": 40, "ttc_s": 1.6, "overlap": "heavy",
                                            "lighting": "noon"}, 0,
                      "demonstration case: 40 km/h, TTC 1.6 s, two overlapping pedestrians, noon"),
    "multicam_9": ("multicam", {"cameras": 9, "triggered": True, "ttc_s": 1.6}, 0,
                   "nine triggered cameras on one vehicle (Phase 6 timing, realtime mode)"),
    "crowd_crossing": ("crowd_crossing", {}, 0,
                       "a group of 4 steps out from behind a parked row while 2 cross the other way, "
                       "walkers on both sidewalks, 3 people at a stop; 30 km/h, TTC 2.0 s, noon"),
    "crowd_intertwined": ("crowd_crossing", {"group": 6, "counter": 4, "walkers": 6, "standing": 4, "parked": 4}, 1,
                          "6 + 4 pedestrians crossing in opposite directions in interleaved lanes 0.6 m apart, "
                          "6 walkers, 4 at the stop; 30 km/h, TTC 2.0 s, noon"),
    "crowd_dusk_dense": ("crowd_crossing", {"ego_speed_kmh": 40.0, "ttc_s": 1.8, "group": 8, "counter": 6,
                                            "walkers": 6, "standing": 5, "parked": 4, "far_parked": 3,
                                            "lighting": "dusk"}, 0,
                         "the densest crossing: 8 + 6 pedestrians, 6 walkers, 5 at the stop; 40 km/h, "
                         "TTC 1.8 s, dusk"),
    "crowd_night": ("crowd_crossing", {"group": 5, "counter": 3, "spacing": "loose", "lighting": "night"}, 0,
                    "5 + 3 pedestrians in lanes 1 m apart under street lights; 30 km/h, TTC 2.0 s, night"),
}


def generate(out: Path, chase_camera: bool = False) -> dict:
    index = {}
    for name, (family, factors, seed, what) in EXAMPLES.items():
        spec = FAMILIES[family](factors, seed)
        d = write_bundle(spec, str(out), chase_camera=chase_camera)
        target = out / name
        if target.exists():
            for f in target.iterdir():
                f.unlink()
            target.rmdir()
        d.rename(target)
        index[name] = {"scenario_id": spec.scenario_id, "family": family, "factors": spec.factors, "seed": seed,
                       "description": what}
    (out / "index.json").write_text(json.dumps(index, indent=2, sort_keys=True) + "\n")
    return index


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="compare with the shipped files instead of writing")
    ap.add_argument("--demo-out", help="write the presentation-camera variants to this directory instead")
    a = ap.parse_args()
    if a.demo_out:
        out = Path(a.demo_out)
        out.mkdir(parents=True, exist_ok=True)
        for k, v in generate(out, chase_camera=True).items():
            print(f"{k:20s} {v['scenario_id']}  (with chase camera)")
        return 0
    if not a.check:
        OUT.mkdir(parents=True, exist_ok=True)
        idx = generate(OUT)
        for k, v in idx.items():
            print(f"{k:20s} {v['scenario_id']}  {v['description']}")
        return 0
    with tempfile.TemporaryDirectory() as tmp:
        generate(Path(tmp))
        cmp = filecmp.dircmp(tmp, OUT)
        bad = []

        def walk(c, rel=""):
            bad.extend(rel + x for x in c.left_only + c.right_only + c.diff_files)
            for sub, sc in c.subdirs.items():
                walk(sc, rel + sub + "/")

        walk(cmp)
        # dircmp compares shallowly by stat; confirm byte equality of every file
        for f in Path(tmp).rglob("*"):
            if f.is_file():
                g = OUT / f.relative_to(tmp)
                if not g.exists() or g.read_bytes() != f.read_bytes():
                    bad.append(str(f.relative_to(tmp)))
        if bad:
            print("out of date:", sorted(set(bad)))
            return 1
    print("examples up to date")
    return 0


if __name__ == "__main__":
    sys.exit(main())
