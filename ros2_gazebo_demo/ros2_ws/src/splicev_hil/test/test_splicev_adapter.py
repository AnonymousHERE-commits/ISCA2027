"""Integration with a SPLICE-V implementation checkout (skipped without SPLICEV_REPO)."""
import pytest

from splicev_hil.board.frame_api import NotReadyError
from splicev_hil.board.splicev_adapter import SliceProbe, SpliceVCheckout, SpliceVFrameRunner


def test_missing_checkout_is_not_ready(monkeypatch, tmp_path):
    from splicev_hil.board import splicev_adapter
    monkeypatch.delenv("SPLICEV_REPO", raising=False)
    monkeypatch.setattr(splicev_adapter, "DEFAULT_REPO", tmp_path / "absent")
    with pytest.raises(NotReadyError):
        SpliceVCheckout()
    with pytest.raises(NotReadyError, match="not a SPLICE-V checkout"):
        SpliceVCheckout(str(tmp_path))


def test_default_checkout_is_the_shipped_implementation(monkeypatch):
    from pathlib import Path
    from splicev_hil.board import splicev_adapter
    monkeypatch.delenv("SPLICEV_REPO", raising=False)
    if not splicev_adapter.DEFAULT_REPO.is_dir():
        pytest.skip("no implementation around this tree (the board copy carries only splicev_hil)")
    co = SpliceVCheckout()
    assert co.path == splicev_adapter.DEFAULT_REPO.resolve()
    demo_root = Path(splicev_adapter.__file__).resolve().parents[5]
    assert co.path in ((demo_root / "versal" / "splicev").resolve(), demo_root.parent.resolve())


@pytest.mark.splicev_repo
def test_checkout_identity(splicev_repo):
    co = SpliceVCheckout(splicev_repo)
    ident = co.identity()
    assert ident["manifest_sha256"] and len(ident["manifest_sha256"]) == 64
    assert ident["commit"] is None or len(ident["commit"]) == 40


@pytest.mark.splicev_repo
@pytest.mark.parametrize("backend", ["reference", "emulated"])
def test_slice_probe_conforms_at_six_boundaries(splicev_repo, backend):
    probe = SliceProbe(SpliceVCheckout(splicev_repo), backend=backend)
    rep = probe.run(seeds=(0, 1))
    probe.close()
    assert rep["pass"], rep
    assert rep["provenance"] == "S"
    assert set(rep["frames"][0]["boundaries"]) == {"ids", "mask", "sources", "dV", "logits", "candidates"}


@pytest.mark.splicev_repo
def test_frame_runner_refuses_without_full_frame_runtime(splicev_repo, tmp_path):
    rel = tmp_path / "release.json"
    rel.write_text("{}")
    co = SpliceVCheckout(splicev_repo)
    try:
        import splicev_ps.frame  # noqa: F401  (a future checkout may provide it)
        pytest.skip("this checkout provides splicev_ps.frame")
    except ImportError:
        pass
    with pytest.raises(NotReadyError, match="G10"):
        SpliceVFrameRunner(co, str(rel))
