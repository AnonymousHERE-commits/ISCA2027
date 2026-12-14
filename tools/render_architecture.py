#!/usr/bin/env python3
"""Render the repository's explanatory architecture diagrams.

The figures summarize Sections 2--3 and Figures 1 and 3 of the supplied
SPLICE-V manuscript. They contain no newly measured performance data.
SVG generation uses only the Python standard library. Pass --png to also
render PNG copies with optional CairoSVG or Inkscape.

Usage:
    python3 tools/render_architecture.py
    python3 tools/render_architecture.py --png
"""

from __future__ import annotations

import argparse
from html import escape
from pathlib import Path
import shutil
import subprocess


NAVY = "#17324D"
TEAL = "#007F83"
ORANGE = "#C96E20"
INK = "#243C52"
MUTED = "#586F82"
LINE = "#CBDAE5"
TEAL_BG = "#ECF8F6"
ORANGE_BG = "#FFF5E9"
BLUE_BG = "#EDF3FA"
GRAY_BG = "#F5F8FB"


class SVG:
    def __init__(self, width: int, height: int, title: str, description: str):
        self.width, self.height = width, height
        self.parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
            f'viewBox="0 0 {width} {height}" role="img" aria-labelledby="title desc">',
            f'<title id="title">{escape(title)}</title>',
            f'<desc id="desc">{escape(description)}</desc>',
            '<defs>',
            f'<marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" '
            f'markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
            f'<path d="M 0 0 L 10 5 L 0 10 Z" fill="{MUTED}"/></marker>',
            f'<marker id="arrow-teal" viewBox="0 0 10 10" refX="9" refY="5" '
            f'markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
            f'<path d="M 0 0 L 10 5 L 0 10 Z" fill="{TEAL}"/></marker>',
            '</defs>',
            f'<rect width="{width}" height="{height}" fill="white"/>',
        ]

    def rect(self, x, y, w, h, fill="white", stroke=LINE, radius=14, sw=1.5, dashed=False):
        dash = ' stroke-dasharray="7 5"' if dashed else ''
        self.parts.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{radius}" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{dash}/>'
        )

    def text(self, x, y, value, size=18, fill=INK, weight=400, anchor="start"):
        self.parts.append(
            f'<text x="{x}" y="{y}" font-family="DejaVu Sans, Arial, sans-serif" '
            f'font-size="{size}" font-weight="{weight}" fill="{fill}" '
            f'text-anchor="{anchor}">{escape(value)}</text>'
        )

    def lines(self, x, y, values, size=18, fill=INK, gap=27, weight=400, anchor="start"):
        for i, value in enumerate(values):
            self.text(x, y + i * gap, value, size, fill, weight, anchor)

    def path(self, points, color=MUTED, width=2.4, arrow=True, dashed=False):
        commands = "M " + " L ".join(f"{x} {y}" for x, y in points)
        marker = (' marker-end="url(#arrow-teal)"' if color == TEAL
                  else ' marker-end="url(#arrow)"') if arrow else ''
        dash = ' stroke-dasharray="7 5"' if dashed else ''
        self.parts.append(
            f'<path d="{commands}" fill="none" stroke="{color}" stroke-width="{width}" '
            f'stroke-linejoin="round"{marker}{dash}/>'
        )

    def node(self, x, y, w, h, title, lines, fill=BLUE_BG, accent=TEAL,
             title_size=20, body_size=17):
        self.rect(x, y, w, h, fill=fill, stroke=accent)
        self.text(x + 20, y + 31, title, size=title_size, fill=accent, weight=700)
        self.lines(x + 20, y + 58, lines, size=body_size, gap=25)

    def heading(self, title, subtitle, tag):
        self.text(42, 40, tag.upper(), size=14, fill=TEAL, weight=700)
        self.text(42, 87, title, size=35, fill=NAVY, weight=700)
        self.text(42, 121, subtitle, size=19, fill=MUTED)

    def footer(self, text):
        self.path([(42, self.height - 51), (self.width - 42, self.height - 51)],
                  color=LINE, width=1.2, arrow=False)
        self.text(42, self.height - 24, text, size=14, fill=MUTED)

    def save(self, path: Path):
        path.write_text("\n".join(self.parts + ['</svg>']) + "\n", encoding="utf-8")


def architecture(path: Path):
    s = SVG(1400, 1110, "SPLICE-V heterogeneous architecture",
            "The paper architecture places regular dense and wavelet operations on AIE, "
            "irregular linkage and inference on PL, and orchestration on PS. Compact "
            "fragment state crosses the boundary while cell detail remains local. The "
            "forecast enters the neck once and the late residual reaches only the class head.")
    s.heading("SPLICE-V architecture", "Keep cell detail local; exchange compact fragment state.",
              "Representation-guided hardware partition")
    s.rect(42, 154, 1316, 89, fill=GRAY_BG)
    s.text(65, 185, "PS  /  Python + XRT", size=20, fill=NAVY, weight=700)
    s.text(365, 185, "Load and configure  ·  Submit frames  ·  Collect counters", size=19)
    s.text(365, 217, "Orchestration sits outside the deterministic frame path.", size=17, fill=MUTED)

    s.rect(42, 271, 463, 423, fill=TEAL_BG, stroke=TEAL)
    s.text(64, 305, "AIE-ML  /  shared C++ workers", size=22, fill=TEAL, weight=700)
    s.text(64, 334, "Persistent graph; descriptor-selected operators", size=16, fill=MUTED)
    s.node(62, 358, 423, 88, "Backbone, ownership and wavelets",
           ["Convolution, graph walks and four bands"], fill="white", title_size=18)
    s.path([(273, 446), (273, 465)], color=TEAL)
    s.node(62, 469, 423, 88, "Fragment means + retained detail",
           ["Restriction, descriptors; local int16 detail"], fill="white", title_size=18)
    s.path([(273, 557), (273, 576)], color=TEAL)
    s.node(62, 580, 423, 88, "Forecast, transport and reconstruction",
           ["Matrix products, synthesis and heads"], fill="white", title_size=17)

    s.rect(895, 271, 463, 423, fill=ORANGE_BG, stroke=ORANGE)
    s.text(917, 305, "PL  /  Vitis HLS C++ engines", size=22, fill=ORANGE, weight=700)
    s.text(917, 334, "Bounded irregular work and decision semantics", size=16, fill=MUTED)
    s.node(915, 358, 423, 88, "Certified parallel linkage",
           ["Anchor reserve, membership and tie order"], fill="white", accent=ORANGE, title_size=18)
    s.path([(1126, 446), (1126, 465)])
    s.node(915, 469, 423, 88, "Shared admissibility mask",
           ["One candidate set for forecast and exchange"], fill="white", accent=ORANGE, title_size=18)
    s.path([(1126, 557), (1126, 576)])
    s.node(915, 580, 423, 88, "Posterior + screened trust",
           ["Block floating arithmetic; residual certificate"], fill="white", accent=ORANGE, title_size=18)

    s.text(700, 303, "COMPACT BOUNDARY", size=16, fill=NAVY, weight=700, anchor="middle")
    s.text(700, 380, "AIE → PL", size=19, fill=TEAL, weight=700, anchor="middle")
    s.lines(700, 411, ["Anchor cues, fragment means,", "descriptors and pair state"],
            size=16, fill=INK, anchor="middle", gap=25)
    s.path([(515, 456), (883, 456)], color=TEAL, width=3)
    s.text(700, 507, "PL → AIE", size=19, fill=ORANGE, weight=700, anchor="middle")
    s.lines(700, 538, ["Memberships, shared mask,", "source and trust state"],
            size=16, fill=INK, anchor="middle", gap=25)
    s.path([(885, 582), (517, 582)], width=3)
    s.rect(541, 617, 318, 52, fill=GRAY_BG, stroke=LINE)
    s.text(700, 649, "Cell detail stays on AIE", size=17, fill=NAVY, weight=700, anchor="middle")

    s.text(42, 746, "CONSUMER-SPECIFIC READOUT", size=16, fill=NAVY, weight=700)
    s.text(42, 777, "The early forecast releases regular work while the fragment exchange completes.",
           size=18, fill=MUTED)
    s.node(42, 858, 280, 108, "Early forecast + synthesis",
           ["Forecast enters the neck once", "Centered wavelet correction"], title_size=17, body_size=16)
    s.path([(322, 912), (388, 912)], color=TEAL)
    s.node(393, 858, 290, 108, "Bottom-up features X″",
           ["Freeze the integer detail D̂", "before the late correction"], title_size=18, body_size=16)
    s.node(850, 829, 508, 87, "Class head  /  cls(X″ + M r O)",
           ["Receives the exact late residual r"], title_size=20)
    s.node(850, 944, 508, 87, "Box head  /  box(D̂)",
           ["Consumes frozen detail; late residual cannot change boxes"], title_size=20, body_size=16)
    s.path([(683, 897), (755, 897), (755, 872), (846, 872)], color=TEAL)
    s.path([(683, 932), (725, 932), (725, 987), (846, 987)], color=TEAL)
    s.rect(944, 756, 414, 46, fill=BLUE_BG, stroke=TEAL)
    s.text(1151, 786, "r = completed ΔH − forecast ΔĤ", size=17, fill=TEAL, weight=700, anchor="middle")
    s.path([(1151, 802), (1151, 825)], color=TEAL)
    s.footer("Source: manuscript Sections 2–3, Equations (1), (5), (6) and Figures 1, 3. Diagram summarizes the paper architecture.")
    s.save(path)


def demonstration(path: Path):
    s = SVG(1400, 870, "ROS 2 and Gazebo demonstration dataflow",
            "Conceptual dataflow of the supplied demonstration: Gazebo renders a simulated "
            "scene, ROS 2 sends camera images to a Versal-board inference service, and returned "
            "detections are associated with their source frames and shown in the overlay. "
            "The diagram does not specify the internal board execution route.")
    s.heading("ROS 2 + Gazebo demonstration", "A frame-associated perception loop between the simulated scene and the Versal board.",
              "Recorded integration / conceptual dataflow")
    s.rect(42, 171, 633, 441, fill=BLUE_BG, stroke=NAVY)
    s.text(65, 208, "HOST  /  ROS 2 + Gazebo", size=23, fill=NAVY, weight=700)
    s.rect(829, 171, 529, 441, fill=TEAL_BG, stroke=TEAL)
    s.text(852, 208, "VERSAL AI BOARD", size=23, fill=TEAL, weight=700)

    s.node(64, 247, 251, 108, "Gazebo scene",
           ["Simulated environment", "Ogre2 camera rendering"], title_size=19, body_size=16)
    s.node(374, 247, 276, 108, "ROS 2 camera input",
           ["/ego/front/image", "Image + capture header"], title_size=19, body_size=16)
    s.path([(315, 300), (369, 300)])
    s.node(850, 247, 486, 108, "Board inference service",
           ["Receive frame → run detector", "Return boxes, classes and confidence scores"], title_size=21, body_size=17)
    s.path([(650, 300), (846, 300)], color=TEAL, width=3)
    s.lines(750, 264, ["Frame", "+ identity"], size=16, fill=TEAL, anchor="middle", gap=21)

    s.node(850, 458, 486, 108, "Detection response",
           ["Associate each result with its camera frame", "Preserve the returned route / timing metadata"], title_size=21, body_size=17)
    s.path([(1093, 355), (1093, 452)], color=TEAL)
    s.text(1112, 409, "Inference result", size=17, fill=TEAL)
    s.node(374, 458, 276, 108, "Detection overlay",
           ["/splicev/overlay", "Boxes on the camera view"], title_size=19, body_size=16)
    s.node(64, 458, 251, 108, "Scene + camera view",
           ["Moving simulated world", "Visible returned detections"], title_size=18, body_size=16)
    s.path([(850, 511), (655, 511)], color=TEAL, width=3)
    s.lines(750, 474, ["Detections", "+ frame ID"], size=16, fill=TEAL, anchor="middle", gap=21)
    s.path([(374, 511), (320, 511)])
    s.path([(512, 355), (512, 451)], dashed=True)
    s.text(532, 410, "Match frame", size=15, fill=MUTED)
    s.path([(189, 355), (189, 452)])
    s.text(208, 410, "Scene state", size=15, fill=MUTED)

    s.rect(42, 647, 1316, 145, fill=GRAY_BG)
    s.text(65, 681, "FRAME ASSOCIATION", size=16, fill=NAVY, weight=700)
    s.text(65, 719, "Capture time  ·  Frame identity  ·  Camera geometry  ·  Detection response", size=23, fill=TEAL, weight=700)
    s.lines(65, 752, ["The recorded scene and overlay illustrate the integration. The captured status labels are retained in the media;",
                     "deployment details and the distinction between demonstration timings and paper benchmarks are documented separately."],
            size=16, fill=MUTED, gap=24)
    s.footer("Source: supplied ROS 2/Gazebo recording and author-provided board context. Internal board routing is not specified by this schematic.")
    s.save(path)


def representation(path: Path):
    s = SVG(1400, 1120, "SPLICE-V representation and split readout",
            "Real-valued fragment decomposition H equals R X and D equals X minus M H. "
            "A fragment-constant correction changes the mean while leaving the retained "
            "detail unchanged. The deployed integer quotient provides exact reconstruction "
            "before requantization. After the bottom-up neck, the late residual changes only "
            "class features while boxes consume frozen integer detail.")
    s.heading("Fragment exchange, local detail", "The representation defines what moves, what stays local and when each consumer can run.",
              "Representation / integer contract / readout")
    s.rect(42, 157, 1316, 63, fill=TEAL_BG, stroke=TEAL)
    s.text(65, 197, "REAL-VALUED DECOMPOSITION", size=17, fill=TEAL, weight=700)
    s.text(635, 199, "X = M H + D     ·     H = R X     ·     R M = I", size=25, fill=NAVY, weight=700)

    s.node(42, 279, 278, 114, "Cell features X",
           ["Dense per-cell representation", "M: hard fragment membership"], title_size=20, body_size=16)
    s.node(431, 279, 388, 114, "Restrict to fragment means",
           ["H = R X", "R: normalized eligibility weights"], title_size=20, body_size=17)
    s.node(932, 279, 426, 114, "Exchange compact fragment state",
           ["Compute the shared correction ΔH", "No need to transport the retained D"], title_size=18, body_size=17)
    s.path([(320, 336), (425, 336)], color=TEAL)
    s.path([(819, 336), (926, 336)], color=TEAL)
    s.rect(399, 425, 959, 192, fill=GRAY_BG, stroke=LINE)
    s.text(421, 456, "LOCAL CELL DETAIL", size=15, fill=NAVY, weight=700)
    s.node(431, 478, 388, 112, "Retain detail D = X − M H",
           ["R D = 0 over the reals", "No fragment-constant component"], title_size=20, body_size=17)
    s.node(932, 478, 404, 112, "Synthesize the updated features",
           ["Xnew = M(H + ΔH) + D", "         = X + M ΔH"], title_size=18, body_size=19)
    s.path([(181, 393), (181, 534), (425, 534)], color=TEAL)
    s.path([(625, 393), (625, 471)], color=TEAL)
    s.path([(1145, 393), (1145, 471)], color=TEAL)
    s.path([(819, 534), (926, 534)], color=TEAL)
    s.text(860, 522, "D", size=19, fill=TEAL, weight=700)

    s.rect(42, 649, 1316, 151, fill=ORANGE_BG, stroke=ORANGE)
    s.text(65, 683, "DEPLOYED INTEGER QUOTIENT", size=16, fill=ORANGE, weight=700)
    s.text(65, 724, "Ĥf = floor((2 Sf + Wf) / (2 Wf))", size=25, fill=NAVY, weight=700)
    s.text(697, 724, "D̂ = X − M Ĥ     ·     X = M Ĥ + D̂", size=25, fill=NAVY, weight=700)
    s.lines(65, 759, ["Sf = sum of weighted integer features; Wf = sum of positive weights. Detail stays int16 until head requantization.",
                     "Exact before requantization; integer shifts preserve D̂ at fixed membership, weights and scale, with no overflow."],
            size=17, fill=INK, gap=26)

    s.text(42, 843, "AFTER THE BOTTOM-UP NECK: SPLIT THE CONSUMERS", size=16, fill=NAVY, weight=700)
    s.node(42, 891, 362, 113, "Final features X″",
           ["Compute and freeze integer detail D̂", "from these final features"], title_size=21, body_size=17)
    s.node(584, 868, 337, 77, "Class head",
           ["cls(X″ + M r O)"], title_size=20, body_size=20)
    s.node(584, 974, 337, 77, "Box head",
           ["box(D̂)"], title_size=20, body_size=20)
    s.path([(404, 925), (490, 925), (490, 907), (578, 907)], color=TEAL)
    s.path([(404, 972), (461, 972), (461, 1013), (578, 1013)], color=TEAL)
    s.node(1020, 868, 338, 77, "Late residual",
           ["r = ΔH − forecast ΔĤ"], title_size=20, body_size=19)
    s.path([(1020, 907), (927, 907)], color=TEAL)
    s.lines(1020, 991, ["The residual enters only the class path.",
                        "Box inputs remain fixed, including", "when class addition saturates."], size=17, fill=MUTED, gap=25)
    s.footer("Source: manuscript Section 2, Equations (1), (5), (6). Top panel states the real identity; the integer and head rules are shown explicitly.")
    s.save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).resolve().parents[1] / "docs" / "figures")
    parser.add_argument("--png", action="store_true", help="also render PNG using CairoSVG or Inkscape")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    figures = [("architecture-overview", architecture),
               ("ros2-gazebo-pipeline", demonstration),
               ("representation-flow", representation)]
    for name, function in figures:
        svg_path = args.output / (name + ".svg")
        function(svg_path)
        if args.png:
            try:
                import cairosvg
            except ImportError:
                inkscape = shutil.which("inkscape")
                if not inkscape:
                    raise SystemExit("PNG rendering requires optional CairoSVG or Inkscape")
                subprocess.run([inkscape, str(svg_path), "--export-type=png",
                                "--export-filename=" + str(args.output / (name + ".png"))], check=True)
            else:
                cairosvg.svg2png(url=str(svg_path), write_to=str(args.output / (name + ".png")))
        print(svg_path.relative_to(args.output.parent))


if __name__ == "__main__":
    main()
