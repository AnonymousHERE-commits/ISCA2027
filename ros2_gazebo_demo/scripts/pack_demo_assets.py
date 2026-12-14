#!/usr/bin/env python3
"""Collect the outputs of the demo workflow into one directory (pushed by CI to a temporary
branch and imported from there into docs/ and examples/data/).

    python3 scripts/pack_demo_assets.py <demo_dir> <out_dir>

<demo_dir>/runs/<run_id>/   recorded runs (JSONL streams, snapshots/)
<demo_dir>/shots/*.png      Gazebo GUI screenshots (converted to JPEG)
<demo_dir>/worlds/          the demo bundles (scenario.json kept)
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path


def main(src: str, dst: str) -> int:
    s, d = Path(src), Path(dst)
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    runs = []
    for run in sorted((s / "runs").glob("*")):
        if not (run / "run_manifest.json").exists():
            continue
        shutil.copytree(run, d / "runs" / run.name)
        runs.append(run.name)
    shots = []
    for png in sorted((s / "shots").glob("*.png")):
        out = d / "shots" / (png.stem + ".jpg")
        out.parent.mkdir(parents=True, exist_ok=True)
        try:
            from PIL import Image  # type: ignore
            Image.open(png).convert("RGB").save(out, quality=88)
        except ImportError:
            import cv2  # type: ignore
            cv2.imwrite(str(out), cv2.imread(str(png)), [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        shots.append(out.name)
    for sc in sorted((s / "worlds").glob("*/scenario.json")):
        t = d / "worlds" / sc.parent.name / "scenario.json"
        t.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(sc, t)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    size = sum(f.stat().st_size for f in d.rglob("*") if f.is_file())
    manifest = {"created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "source_commit": commit,
                "workflow_run": os.environ.get("GITHUB_RUN_ID"), "runs": runs, "gui_screenshots": shots,
                "bytes": size}
    (d / "assets_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(__doc__)
        sys.exit(2)
    sys.exit(main(sys.argv[1], sys.argv[2]))
