import os
import sys
from pathlib import Path

import numpy as np
import pytest

PKG = Path(__file__).resolve().parents[1]
if str(PKG) not in sys.path:
    sys.path.insert(0, str(PKG))


def red_frame(boxes, size=(640, 640), background=(90, 110, 120)):
    """A synthetic RGB frame with saturated red rectangles at the given boxes."""
    h, w = size
    img = np.empty((h, w, 3), dtype=np.uint8)
    img[:] = background
    for x0, y0, x1, y1 in boxes:
        img[y0:y1, x0:x1] = (220, 20, 20)
    return img


@pytest.fixture
def splicev_repo():
    """SPLICEV_REPO, else the implementation that comes with this checkout (the artifact
    repository the demonstration folder sits in)."""
    from splicev_hil.implementation import shipped
    path = os.environ.get("SPLICEV_REPO") or str(shipped(Path(__file__).resolve().parents[4]))
    if not Path(path, "ps", "splicev_ps").exists():
        pytest.skip("no SPLICE-V implementation (SPLICEV_REPO, or the artifact around this folder)")
    return path
