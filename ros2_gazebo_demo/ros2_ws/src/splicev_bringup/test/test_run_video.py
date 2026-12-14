"""scripts/run_video.py: recorded overlay frames laid out on the simulation clock."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "scripts"))


def fake_run(tmp_path: Path, stamps_s, value_of=lambda i: 40 * i):
    cv2 = pytest.importorskip("cv2")
    run = tmp_path / "crowd_crossing"
    (run / "snapshots" / "splicev_overlay").mkdir(parents=True)
    rows = []
    for i, t in enumerate(stamps_s):
        ns = int(round(t * 1e9))
        f = Path("snapshots") / "splicev_overlay" / f"{ns}.jpg"
        cv2.imwrite(str(run / f), np.full((64, 96, 3), value_of(i), np.uint8))
        rows.append({"topic": "/splicev/overlay", "stamp_sim_ns": ns, "file": str(f)})
    rows.append({"topic": "/ego/front/image", "stamp_sim_ns": 0, "file": "x.jpg"})     # another topic: ignored
    (run / "snapshots.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return run


def test_frames_hold_until_the_next_one_on_the_simulation_clock(tmp_path):
    import run_video
    import cv2
    # a paced board: answers at 0, 0.1, 0.2 s, then a slow one at 1.0 s
    run = fake_run(tmp_path, [0.0, 0.1, 0.2, 1.0])
    out = tmp_path / "v.mp4"
    n, span = run_video.write_video(run, out, fps=10.0)
    assert span == pytest.approx(1.0) and n == 11                   # 0.0, 0.1, ..., 1.0 s
    cap = cv2.VideoCapture(str(out))
    got = []
    while True:
        ok, img = cap.read()
        if not ok:
            break
        got.append(int(round(img.mean())))
    assert len(got) == 11
    # 0 for the first frame, 40 at 0.1 s, 80 from 0.2 s until the 1.0 s frame (120)
    assert got[0] < 10 and abs(got[1] - 40) < 10 and all(abs(g - 80) < 10 for g in got[2:10]) and abs(got[10] - 120) < 10


def test_every_run_of_a_showcase_folder(tmp_path, capsys):
    import run_video
    fake_run(tmp_path, [0.0, 0.5])
    assert run_video.main([str(tmp_path)]) == 0
    assert (tmp_path / "crowd_crossing" / "overlay.mp4").exists()
    assert "over 0.5 s of simulated time" in capsys.readouterr().out
    assert run_video.main([str(tmp_path / "nothing")]) == 1
