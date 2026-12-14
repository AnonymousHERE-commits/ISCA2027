"""The showcase's post-processing (contact sheet, video) runs under the system Python with the
system matplotlib and OpenCV; a venv's site-packages on PYTHONPATH (exported for a detector that
runs on this computer) would bring that venv's numpy 2 and break both.  They leave it out."""
import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[4]


@pytest.mark.parametrize("script", ["contact_sheet", "run_video"])
def test_venv_packages_left_out(script, tmp_path, monkeypatch):
    venv = tmp_path / "venvs" / "splicev"
    sp = venv / "lib" / "python3.12" / "site-packages"
    sp.mkdir(parents=True)
    (venv / "pyvenv.cfg").write_text("home = /usr/bin\n")
    spec = importlib.util.spec_from_file_location(f"_{script}", ROOT / "scripts" / f"{script}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    other = tmp_path / "plain"
    other.mkdir()
    monkeypatch.setattr(sys, "path", [str(sp), str(other), *sys.path])
    monkeypatch.setattr(sys, "base_prefix", sys.prefix)        # the system interpreter
    m.without_foreign_venvs()
    assert str(sp) not in sys.path and str(other) in sys.path
    monkeypatch.setattr(sys, "path", [str(sp)])
    monkeypatch.setattr(sys, "base_prefix", sys.prefix + "-base")   # run from inside a venv: kept
    m.without_foreign_venvs()
    assert sys.path == [str(sp)]
