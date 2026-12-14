"""Shared set-up of the examples: import path, output folders and the command line.

Every example is a script with ``main(out_dir, quick) -> dict``: it writes its figures (PNG plus
the CSV of the plotted values) to ``out_dir`` and returns the numbers it reports.  ``--quick``
uses fewer samples; the smoke tests run every example that way.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Callable, Dict

ROOT = Path(__file__).resolve().parents[1]
_PKG = ROOT / "ros2_ws" / "src" / "splicev_hil"
if str(_PKG) not in sys.path:
    sys.path.insert(0, str(_PKG))

FIGURES = ROOT / "docs" / "figures" / "examples"
DATA = ROOT / "examples" / "data"
FRAME_PERIOD = 1.0 / 30.0
TICK = 0.02


def run(main: Callable[[Path, bool], Dict[str, Any]], doc: str) -> None:
    ap = argparse.ArgumentParser(description=(doc or "").strip().splitlines()[0])
    ap.add_argument("--out", default=str(FIGURES), help=f"output folder (default {FIGURES.relative_to(ROOT)})")
    ap.add_argument("--quick", action="store_true", help="fewer samples (the smoke test)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    summary = main(out, a.quick)
    width = max((len(k) for k in summary), default=0)
    for k, v in summary.items():
        if isinstance(v, float):
            v = f"{v:.4g}"
        print(f"{k:<{width}}  {v}")
