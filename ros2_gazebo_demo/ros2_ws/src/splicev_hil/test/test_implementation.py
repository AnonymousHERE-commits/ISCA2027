"""Where the SPLICE-V implementation is found: ``$SPLICEV_REPO``; the copy a checkout ships in
``versal/splicev``; or the artifact repository the demonstration folder sits in."""
from pathlib import Path

from splicev_hil import implementation as I


def _impl(path: Path) -> Path:
    for sub in ("reference/splicev_ref", "detector/splice_det", "ps/splicev_ps", "generated/py"):
        (path / sub).mkdir(parents=True, exist_ok=True)
    return path


def _demo(root: Path) -> Path:
    (root / "configs" / "backends").mkdir(parents=True)
    (root / "ros2_ws").mkdir()
    return root


def test_the_artifact_around_the_demonstration_folder(tmp_path, monkeypatch):
    monkeypatch.delenv("SPLICEV_REPO", raising=False)
    art = _impl(tmp_path / "artifact")
    demo = _demo(art / "ros2_gazebo_demo")
    assert I.shipped(demo) == art
    assert I.find(demo) == art.resolve()
    assert I.locate(None, demo) == art.resolve()
    assert I.locate("..", demo) == art.resolve()               # relative: from the demonstration folder


def test_a_shipped_copy_comes_first_and_the_variable_before_both(tmp_path, monkeypatch):
    monkeypatch.delenv("SPLICEV_REPO", raising=False)
    art = _impl(tmp_path / "artifact")
    demo = _demo(art / "demo")
    inner = _impl(demo / "versal" / "splicev")
    assert I.find(demo) == inner.resolve()
    other = _impl(tmp_path / "other")
    monkeypatch.setenv("SPLICEV_REPO", str(other))
    assert I.find(demo) == other.resolve()


def test_nothing_around(tmp_path, monkeypatch):
    monkeypatch.delenv("SPLICEV_REPO", raising=False)
    demo = _demo(tmp_path / "alone")
    assert I.find(demo) is None
    assert I.shipped(demo) == demo / "versal" / "splicev"
