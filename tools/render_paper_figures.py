#!/usr/bin/env python3
"""Render manuscript-derived figures from paper/metrics.json.

Run from any directory: python tools/render_paper_figures.py
Requires matplotlib and numpy. Produces SVG and PNG together; no external data,
network connection, detector checkpoint or hardware is needed. These figures
transcribe the cited manuscript and do not represent new measurements.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = json.loads((ROOT / "paper" / "metrics.json").read_text())
OUT = ROOT / "docs" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

NAVY = "#18324d"
TEAL = "#007f82"
BLUE = "#437ab6"
PURPLE = "#7a64a2"
ORANGE = "#cb8644"
GRAY = "#8c9bab"
INK = "#243849"
GRID = "#e6edf2"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "text.color": INK,
    "axes.labelcolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "axes.titleweight": "bold",
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.spines.left": False,
    "axes.spines.bottom": False,
    "svg.fonttype": "none",
    "svg.hashsalt": "splice-v-paper-figures-v1",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
})


def save(fig, name: str) -> None:
    """Keep output paths stable and omit volatile creation timestamps."""
    fig.savefig(OUT / f"{name}.svg", metadata={"Date": None})
    svg_path = OUT / f"{name}.svg"
    svg_path.write_text("\n".join(line.rstrip() for line in svg_path.read_text().splitlines()) + "\n")
    fig.savefig(OUT / f"{name}.png", dpi=170,
                metadata={"Software": "SPLICE-V manuscript figure renderer"})
    plt.close(fig)


def header(fig, title: str, subtitle: str) -> None:
    fig.text(.055, .965, title, size=21, weight="bold", color=NAVY,
             va="top")
    fig.text(.055, .912, subtitle, size=10.8, color=INK, va="top")


def horizontal_grid(ax) -> None:
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=GRID, linewidth=.9)
    ax.tick_params(axis="both", length=0)


def performance() -> None:
    """Same-array nominal comparison; accuracy and timing retain their domains."""
    rows = {r["id"]: r for r in DATA["performance"]}
    order = ["native", "L0", "matched", "split"]
    labels = ["Native YOLO26-S", "Conventional L0", "Matched heads (a′)",
              "SPLICE-V (e)"]
    colors = [GRAY, PURPLE, BLUE, TEAL]
    specs = [
        ("coco_ap", "COCO AP · higher is better", "AP points", 55, ".2f"),
        ("crowdhuman_mr_minus_2", "CrowdHuman MR⁻² · lower is better", "Miss rate", 52, ".2f"),
        ("cap_ms", "Isolated capped-frame latency · lower is better", "Milliseconds", 3.9, ".3f"),
        ("energy_270fps_mj", "Energy at 270 frames/s · lower is better", "mJ / frame", 58, ".2f"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    header(fig, "Accuracy, latency and energy on the same array",
           "640 × 640 input · batch one · 34 AIE-ML tiles · nominal operating point (s = 1)")
    fig.subplots_adjust(left=.18, right=.96, top=.82, bottom=.17,
                        wspace=.75, hspace=.55)
    y = np.arange(len(order))
    for ax, (key, title, xlabel, limit, fmt) in zip(axes.flat, specs):
        values = [rows[k][key] for k in order]
        ax.barh(y, values, height=.58, color=colors)
        ax.set_yticks(y, labels)
        ax.invert_yaxis()
        ax.set_xlim(0, limit)
        ax.set_title(title, loc="left", pad=14, fontsize=12)
        ax.set_xlabel(xlabel, labelpad=7)
        horizontal_grid(ax)
        for yy, val in zip(y, values):
            ax.text(val + .018 * limit, yy, format(val, fmt), va="center",
                    size=11, weight="bold")
    fig.text(.055, .095,
             "Source: manuscript Table 3 (p. 9). Quality: integer-reference evaluation (M4). "
             "Timing: author-reported board results (M5/M6).",
             size=10)
    fig.text(.055, .068,
             "Energy uses the paper’s operating-point accounting. The separate modeled "
             "deployment threshold (s = 0.858) is not plotted.", size=10)
    fig.text(.055, .041,
             "Execution boundary: preprocessed DDR input → decoded DDR candidates; "
             "ROS 2 transport and Gazebo rendering are outside this boundary.", size=10)
    save(fig, "paper-performance")


def resources() -> None:
    selected = ["DSP58 allocation", "LUT", "FF", "BRAM36", "URAM",
                "Total memory tiles", "Program per AIE worker"]
    rows = {r["label"]: r for r in DATA["resources"]}
    labels = ["DSP58 slices", "LUTs", "Flip-flops", "BRAM36 blocks",
              "UltraRAM blocks", "Memory-tile capacity", "AIE worker program"]
    counts = ["104 / 464", "≤ 66k / 150k", "≤ 94k / 300k", "≤ 108 / 155",
              "≤ 46 / 155", "7.445 / 8.913 MB", "15.6 / 16 KiB"]
    fig, ax = plt.subplots(figsize=(12.5, 7.8))
    header(fig, "Resource and memory budgets",
           "Published allocations and upper bounds against the capacities stated in the manuscript")
    fig.subplots_adjust(left=.24, right=.97, top=.81, bottom=.18)
    for i, key in enumerate(selected):
        r = rows[key]
        upper = r["value_is_upper_bound"]
        ax.barh(i, r["fraction_percent"], height=.58,
                color=BLUE if upper else TEAL, edgecolor="white",
                hatch="///" if upper else None, linewidth=.7)
        ax.text(103, i, counts[i], va="center", size=11,
                weight="bold")
    ax.set_xlim(0, 139)
    ax.set_xticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_yticks(range(len(labels)), labels)
    ax.invert_yaxis()
    ax.axvline(100, color=GRAY, linewidth=1, linestyle=(0, (4, 4)))
    ax.set_xlabel("Fraction of stated capacity", labelpad=10)
    horizontal_grid(ax)
    fig.text(.055, .105, "Source: manuscript Table 9 (p. 11), validated by M1/M3 as reported in the paper.", size=10)
    fig.text(.055, .075, "Hatched bars are upper-bound budgets (≤), not exact measured utilization counts.", size=10)
    fig.text(.055, .045, "Memory units follow the manuscript: decimal MB for memory tiles; KiB for each worker’s program.", size=10)
    save(fig, "paper-resources")


def boundary() -> None:
    c = DATA["communication"]
    fig, ax = plt.subplots(figsize=(12.5, 6.7))
    header(fig, "Compact fragment state reduces boundary traffic",
           "Per-frame architecture accounting at the AIE ↔ programmable-logic boundary")
    fig.subplots_adjust(left=.23, right=.95, top=.70, bottom=.25)
    ax.barh(0, c["cell_tensor_mb_per_frame"], color=GRAY, height=.5)
    ax.barh(1, c["aie_to_pl_kb_per_frame"] / 1000, color=TEAL, height=.5)
    ax.barh(1, c["pl_to_aie_kb_per_frame"] / 1000,
            left=c["aie_to_pl_kb_per_frame"] / 1000, color=ORANGE, height=.5)
    ax.set_yticks([0, 1], ["Cell-tensor boundary", "Fragment-state boundary"])
    ax.set_ylim(1.65, -.65)
    ax.set_xlim(0, 3.7)
    ax.set_xlabel("Transferred MB per frame (decimal)", labelpad=11)
    horizontal_grid(ax)
    ax.text(3.25, 0, "3.20 MB", va="center", weight="bold", size=12)
    ax.text(.60, 1, "0.535 MB", va="center", weight="bold", size=12, color=TEAL)
    fig.text(.055, .795, f"{c['traffic_reduction_percent_derived']:.1f}% less traffic", size=21,
             weight="bold", color=TEAL)
    fig.text(.48, .800, f"{c['traffic_ratio_derived']:.2f}× traffic ratio", size=18,
             weight="bold", color=NAVY)
    fig.legend(handles=[Patch(facecolor=TEAL, label="AIE → PL: 478 KB"),
                        Patch(facecolor=ORANGE, label="PL → AIE: 57 KB")],
               loc="lower left", bbox_to_anchor=(.23, .132), ncol=2,
               frameon=False, fontsize=11)
    fig.text(.055, .083, "Source: manuscript Figure 3(b) (p. 4) and Section 3 (p. 6). Ratios are calculated from the printed volumes.", size=10)
    fig.text(.055, .048, "Cell detail remains on AIE; memberships, compact fragment state and metadata cross the boundary. These are not ROS 2 network rates.", size=10)
    save(fig, "paper-communication")


def service() -> None:
    rows = DATA["operator_ledger_10_groups"]
    labels = [r["label"] for r in rows]
    labels = ["Walks (int16)" if x == "Walks (int16)" else x for x in labels]
    times = [r["model_ms"] for r in rows]
    colors = [TEAL, BLUE, PURPLE, "#6c98b9", "#82aba8", ORANGE,
              "#9e8eae", "#9cabb9", "#5a6c7b", "#acb778"]
    fig, (ax, flow) = plt.subplots(1, 2, figsize=(14, 8.3),
                                  gridspec_kw={"width_ratios": [1.8, 1]})
    header(fig, "Where the capped array time goes",
           "Manuscript work ledger · analytical time from work, peak rate and M2-calibrated kernel efficiency")
    fig.subplots_adjust(left=.22, right=.97, top=.82, bottom=.19, wspace=.29)
    y = np.arange(len(rows))
    ax.barh(y, times, height=.62, color=colors)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 2.52)
    ax.set_xlabel("Array service (ms)", labelpad=9)
    horizontal_grid(ax)
    for yy, val in zip(y, times):
        ax.text(val + .035, yy, f"{val:.5f}", va="center", size=10)
    flow.axis("off")
    for yy, title, val, detail in [
        (.85, "Array service", "2.49906 ms", "Sum of printed Table 8 entries"),
        (.59, "+ decode tail", "0.03250 ms", "J₃ in the schedule (Eq. 9)"),
        (.32, "Capped frame", "≈ 2.532 ms", "Preprocessed input → decoded candidates"),
    ]:
        flow.text(.03, yy, title, size=12, color=NAVY, weight="bold")
        flow.text(.03, yy-.085, val, size=25, color=TEAL, weight="bold")
        flow.text(.03, yy-.145, detail, size=9.5)
    flow.text(.03, .06, "PL joins fit under useful AIE work.\nTheir full durations are not added again.",
              size=10.5, linespacing=1.5)
    fig.text(.055, .108, "Source: manuscript Table 8 (p. 11) and Equation 9 (p. 7). These are model-ledger contributions, not a new measured trace.", size=10)
    fig.text(.055, .078, "Membership includes its two-pass extension; barriers combine 163 regular and four extra units. Ten groups preserve the full ledger.", size=10)
    fig.text(.055, .048, "Table 8 reports A = 2.499 ms after rounding. Printed entries sum to 2.49906 ms; adding the 0.0325-ms decode tail gives 2.53156 ms.", size=10)
    save(fig, "paper-service")


def main() -> None:
    performance()
    resources()
    boundary()
    service()
    for path in sorted(OUT.glob("paper-*")):
        print(path.relative_to(ROOT))


if __name__ == "__main__":
    main()
