#!/usr/bin/env python3
"""Generate docs/figures/architecture.svg (the README's system diagram).

    python3 docs/figures/make_architecture.py
"""
from pathlib import Path
from xml.sax.saxutils import escape

W, H = 1200, 560
FONT = "font-family='Helvetica, Arial, sans-serif'"

GROUPS = [
    # x, y, w, h, title, fill, stroke
    (20, 50, 330, 420, "Gazebo Harmonic server  ·  Ogre2", "#eef4fb", "#4a78b0"),
    (440, 50, 320, 420, "ROS 2 Jazzy  ·  workstation", "#f1f7ef", "#4f8a4a"),
    (850, 50, 330, 200, "detector backends  ·  workstation", "#fbf5ec", "#b07a2a"),
    (850, 270, 330, 200, "Versal VE2302  ·  board service", "#f7eef7", "#8a4f8a"),
]

BOXES = {
    # key: (x, y, w, h, title, subtitle)
    "world": (36, 90, 298, 54, "generated world.sdf", "paused until the driver starts it"),
    "cam": (36, 156, 298, 54, "RGB camera 640×640 @ 30 Hz", "→ /ego/front/image  (+ bbox truth)"),
    "ped": (36, 222, 298, 54, "splicev::PedestrianScript", "→ /splicev/truth/pedestrians"),
    "wd": (36, 288, 298, 54, "splicev::CommandWatchdog", "← /ego/cmd_vel  · timeout stop"),
    "ack": (36, 354, 298, 46, "Ackermann + OdometryPublisher", "→ /ego/odometry_gt"),
    "mk": (36, 410, 298, 46, "splicev::PerceptionMarkers", "← /splicev/hazards_gz"),
    "per": (456, 90, 288, 54, "perception node", "admission · one result per frame"),
    "ctl": (456, 175, 288, 54, "controller node", "tracker · hazards · braking law"),
    "rec": (456, 260, 288, 54, "recorder", "frames · truth · ego · control · events"),
    "epi": (456, 345, 288, 54, "episode driver", "→ /world/splicev/control"),
    "gui": (456, 414, 288, 42, "Gazebo GUI: 3-D view + overlay", ""),
    "sw": (866, 90, 298, 54, "Dpub YOLO26-S · DFP32 SPLICE (GPU)", "mock · oracle (labelled)"),
    "rem": (866, 175, 298, 54, "remote client", "SVH1 over TCP · clock offset"),
    "srv": (866, 310, 298, 54, "SVH1 server (PS, Python)", "admission · board-clock timing · power"),
    "dev": (866, 390, 298, 54, "runner → AIE-ML array + PL", "mock | splicev (H) | splicev-native"),
}

# from, to, label, channel x for elbow routing between columns (None: straight)
ARROWS = [
    ("cam", "per", "", 360),
    ("ped", "rec", "", 372),
    ("ack", "ctl", "", 384),
    ("ctl", "wd", "", 396),
    ("ctl", "mk", "", 408),
    ("epi", "world", "", 420),
    ("per", "sw", "", 790),
    ("per", "rem", "", 810),
    ("rem", "srv", "FRAME / RESULT", None),
    ("srv", "dev", "", None),
    ("per", "ctl", "results_json", None),
]


def side(b, which):
    x, y, w, h = BOXES[b][:4]
    return {"l": (x, y + h / 2), "r": (x + w, y + h / 2), "t": (x + w / 2, y), "b": (x + w / 2, y + h)}[which]


def path(a, b, channel):
    if channel is None:
        if BOXES[a][1] < BOXES[b][1]:
            return [side(a, "b"), side(b, "t")]
        return [side(a, "t"), side(b, "b")]
    if BOXES[a][0] < BOXES[b][0]:
        (x1, y1), (x2, y2) = side(a, "r"), side(b, "l")
    else:
        (x1, y1), (x2, y2) = side(a, "l"), side(b, "r")
    return [(x1, y1), (channel, y1), (channel, y2), (x2, y2)]


def main():
    out = [f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {W} {H}' width='{W}' height='{H}'>",
           "<defs><marker id='a' viewBox='0 0 10 10' refX='9' refY='5' markerWidth='7' markerHeight='7' "
           "orient='auto-start-reverse'><path d='M0,0 L10,5 L0,10 z' fill='#444'/></marker></defs>",
           f"<rect width='{W}' height='{H}' fill='white'/>",
           f"<text x='{W / 2}' y='30' text-anchor='middle' {FONT} font-size='19' font-weight='bold' fill='#222'>"
           "SPLICE-V in the perception loop of a simulated vehicle</text>"]
    for x, y, w, h, title, fill, stroke in GROUPS:
        out.append(f"<rect x='{x}' y='{y}' width='{w}' height='{h}' rx='12' fill='{fill}' stroke='{stroke}' "
                   "stroke-width='1.6'/>")
        out.append(f"<text x='{x + 14}' y='{y + 24}' {FONT} font-size='13.5' font-weight='bold' fill='{stroke}'>"
                   f"{escape(title)}</text>")
    for a, b, label, channel in ARROWS:
        pts = path(a, b, channel)
        d = " ".join(f"{'M' if i == 0 else 'L'}{x:.1f},{y:.1f}" for i, (x, y) in enumerate(pts))
        out.append(f"<path d='{d}' fill='none' stroke='#444' stroke-width='1.4' marker-end='url(#a)'/>")
        if label:
            (x1, y1), (x2, y2) = pts[0], pts[-1]
            out.append(f"<text x='{x1 + 8:.1f}' y='{(y1 + y2) / 2 - 5:.1f}' {FONT} font-size='10.5' "
                       f"fill='#333'>{escape(label)}</text>")
    for x, y, w, h, title, sub in BOXES.values():
        out.append(f"<rect x='{x}' y='{y}' width='{w}' height='{h}' rx='7' fill='white' stroke='#777' "
                   "stroke-width='1.1'/>")
        ty = y + (20 if sub else h / 2 + 5)
        out.append(f"<text x='{x + w / 2}' y='{ty}' text-anchor='middle' {FONT} font-size='13' fill='#111'>"
                   f"{escape(title)}</text>")
        if sub:
            out.append(f"<text x='{x + w / 2}' y='{y + 39}' text-anchor='middle' {FONT} font-size='11' "
                       f"fill='#555'>{escape(sub)}</text>")
    out.append(f"<text x='20' y='{H - 62}' {FONT} font-size='12' fill='#333'>Truth (bbox cameras, "
               "pedestrian poses) reaches only the recorder and the labelled oracle. Lockstep: the world advances "
               "only when every</text>")
    out.append(f"<text x='20' y='{H - 44}' {FONT} font-size='12' fill='#333'>captured frame is resolved and the "
               "controller has ticked; latency is re-applied on the simulation clock (deployment: board response, "
               "no Ethernet).</text>")
    out.append(f"<text x='20' y='{H - 20}' {FONT} font-size='11' fill='#777'>generated by "
               "docs/figures/make_architecture.py</text>")
    out.append("</svg>")
    p = Path(__file__).with_name("architecture.svg")
    p.write_text("\n".join(out) + "\n")
    print(p)


if __name__ == "__main__":
    main()
