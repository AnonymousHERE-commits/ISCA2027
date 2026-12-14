"""Scenario grids -> Gazebo worlds, ROS bridge configuration, labels and truth.

``write_bundle`` produces, per scenario, the files every other component reads::

    <out>/<scenario_id>/world.sdf       Gazebo Harmonic world (Ogre2)
    <out>/<scenario_id>/scenario.json   the frozen ScenarioSpec (+ id)
    <out>/<scenario_id>/bridge.yaml     ros_gz_bridge configuration for the scenario's topics
    <out>/<scenario_id>/labels.json     Label-system id -> instance, class, role
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, List

from .families import FAMILIES, generate
from .sdf import bridge_yaml, world_sdf
from .spec import ScenarioSpec


def write_bundle(spec: ScenarioSpec, out_dir: str, markers: bool = True, chase_camera: bool = False) -> Path:
    """Write one bundle.  ``chase_camera`` adds the presentation camera (demos, figures)."""
    d = Path(out_dir) / spec.scenario_id
    d.mkdir(parents=True, exist_ok=True)
    (d / "world.sdf").write_text(world_sdf(spec, markers=markers, chase_camera=chase_camera))
    doc = spec.to_dict()
    doc["scenario_id"] = spec.scenario_id
    (d / "scenario.json").write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n")
    (d / "bridge.yaml").write_text(bridge_yaml(spec, chase_camera))
    (d / "labels.json").write_text(json.dumps({str(k): v for k, v in spec.labels().items()}, indent=2) + "\n")
    return d


def write_index(specs: Iterable[ScenarioSpec], out_dir: str) -> Path:
    rows: List[dict] = [{"scenario_id": s.scenario_id, "family": s.family, "seed": s.seed, "factors": s.factors}
                        for s in specs]
    p = Path(out_dir) / "index.json"
    p.write_text(json.dumps(rows, indent=2, sort_keys=True) + "\n")
    return p


def load_spec(path: str) -> ScenarioSpec:
    d = json.loads(Path(path).read_text())
    d.pop("scenario_id", None)
    return ScenarioSpec.from_dict(d)


__all__ = ["FAMILIES", "generate", "write_bundle", "write_index", "load_spec", "world_sdf", "bridge_yaml", "ScenarioSpec"]
