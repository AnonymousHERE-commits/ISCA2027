"""One visual system for the repository's figures (matplotlib, static PNG).

* categorical colours in a fixed, validated order (CVD-safe adjacent pairs; at most three
  series where every pair is compared, e.g. scatter) -- a series keeps its colour in every
  figure: :data:`ROLE` maps the repository's recurring entities to slots;
* sequential magnitude in one hue (blue ramp), regimes and states in the reserved status
  colours, always with a text label;
* hairline grid, quiet axes, text in ink colours (never in a series colour), a legend for two
  or more series plus direct labels on the lines that matter;
* every figure is written with the table of the values it plots (CSV), the accessible view.

matplotlib is imported lazily, so importing this module costs nothing on the board.
"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence, Tuple

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
BASELINE = "#c3c2b7"
NEUTRAL = "#f0efec"

SERIES = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948")
SEQ = ("#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7", "#3987e5", "#2a78d6", "#256abf",
       "#1c5cab", "#184f95", "#104281", "#0d366b")
STATUS = {"good": "#0ca30c", "warning": "#fab219", "serious": "#ec835a", "critical": "#d03b3b"}
REGIME = {"slack": STATUS["good"], "critical": STATUS["warning"], "infeasible": STATUS["critical"]}

# recurring entities keep their colour across figures
ROLE = {
    "reference": SERIES[0],     # YOLO26-S / native / baseline
    "splicev": SERIES[1],       # SPLICE-V / test design
    "perfect": SERIES[2],       # perfect detector / oracle / bound
    "other": SERIES[3],
    "ego": SERIES[0],
    "pedestrian": SERIES[1],
    "occluder": "#b9b8b0",
}


def use() -> Any:
    """Apply the style; returns ``matplotlib.pyplot``."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "font.family": "sans-serif", "font.size": 9.5, "axes.titlesize": 10.5, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "axes.titlepad": 8, "axes.labelsize": 9.5, "axes.labelcolor": INK2,
        "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2,
        "ytick.labelcolor": INK2, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
        "axes.edgecolor": BASELINE, "axes.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "grid.linestyle": "-", "axes.axisbelow": True,
        "lines.linewidth": 1.5, "lines.markersize": 5.0, "lines.solid_capstyle": "round",
        "legend.frameon": False, "legend.fontsize": 8.5, "legend.labelcolor": INK2, "legend.handlelength": 1.6,
        "axes.prop_cycle": matplotlib.cycler(color=list(SERIES)), "image.cmap": "viridis",
        "figure.constrained_layout.use": True, "savefig.dpi": 150,
    })
    return plt


def new(width: float = 7.2, height: float = 3.8, nrows: int = 1, ncols: int = 1, **kw) -> Tuple[Any, Any]:
    plt = use()
    return plt.subplots(nrows, ncols, figsize=(width, height), **kw)


def seq_cmap(name: str = "splicev_seq") -> Any:
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list(name, list(SEQ))


def label_end(ax, x: float, y: float, text: str, dx: float = 4.0, dy: float = 0.0, color: str = INK2,
              ha: str = "left", va: str = "center", **kw) -> Any:
    """Direct label next to a point (offset in points), in ink -- never in the series colour."""
    return ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points", color=color, ha=ha, va=va,
                       fontsize=kw.pop("fontsize", 8.5), **kw)


def note(ax, text: str, loc: str = "upper right", color: str = MUTED) -> Any:
    xy = {"upper right": (0.99, 0.98, "right", "top"), "upper left": (0.01, 0.98, "left", "top"),
          "lower right": (0.99, 0.02, "right", "bottom"), "lower left": (0.01, 0.02, "left", "bottom")}[loc]
    return ax.text(xy[0], xy[1], text, transform=ax.transAxes, ha=xy[2], va=xy[3], fontsize=8, color=color)


def status_tag(ax, x: float, y: float, regime: str, text: Optional[str] = None, **kw) -> Any:
    """A state label: coloured dot + text in ink (the colour never carries the meaning alone)."""
    ax.plot([x], [y], "o", color=REGIME.get(regime, STATUS.get(regime, MUTED)), ms=6, zorder=5, clip_on=False)
    return label_end(ax, x, y, text or regime, dx=6, **kw)


def save(fig, path: Path, table: Optional[Tuple[Sequence[str], Iterable[Sequence[Any]]]] = None) -> Path:
    """Write the PNG (and, if given, its data table as CSV next to it); closes the figure."""
    import matplotlib.pyplot as plt
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    if table is not None:
        write_table(path.with_suffix(".csv"), *table)
    return path


def write_table(path: Path, header: Sequence[str], rows: Iterable[Sequence[Any]]) -> Path:
    path = Path(path)
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(list(header))
        for r in rows:
            w.writerow([f"{v:.6g}" if isinstance(v, float) else v for v in r])
    return path
