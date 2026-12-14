"""The SPLICE backend takes its checkpoint from weights/<family>/ like the YOLO26 backend: a path
relative to the repository root (or with ~), checked against the manifest, recorded in the
run's identity.  torch and the implementation's splice_det are stand-ins."""
import sys
import types

import pytest

from splicev_hil import weights as W


def _setup(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    (root / "configs" / "backends").mkdir(parents=True)
    (root / "ros2_ws").mkdir()
    (root / "weights" / "splice").mkdir(parents=True)
    monkeypatch.setenv("SPLICEV_HIL_ROOT", str(root))
    impl = tmp_path / "splicev"
    pkg = impl / "detector" / "splice_det"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("")
    (pkg / "engine.py").write_text(
        "LOADED = []\n"
        "BASES = []\n"
        "class _M:\n"
        "    def eval(self):\n"
        "        return self\n"
        "def load_model(path, device, link_workers=0, imgsz=640, weights=None):\n"
        "    LOADED.append(path)\n"
        "    BASES.append(weights)\n"
        "    return _M(), {'nc': 80, 'epoch': 3}\n")
    (root / "weights" / "yolo26").mkdir(parents=True)
    (root / "weights" / "yolo26" / "yolo26s.pt").write_bytes(b"y" * 3000)
    torch = types.ModuleType("torch")
    torch.device = lambda d: types.SimpleNamespace(type=str(d).split(":")[0], name=str(d))
    torch.__version__ = "stand-in"
    torch.load = lambda p, map_location=None, weights_only=None: {"weights": "/cluster/run7/pretrained/yolo26s.pt"}
    torch.cuda = types.SimpleNamespace(is_available=lambda: False)
    monkeypatch.setitem(sys.modules, "torch", torch)
    for m in ("splice_det", "splice_det.engine"):
        monkeypatch.delitem(sys.modules, m, raising=False)
    monkeypatch.chdir(tmp_path)                       # not the repository root
    return root, impl


def test_checkpoint_from_the_weights_folder(tmp_path, monkeypatch):
    root, impl = _setup(tmp_path, monkeypatch)
    f = root / "weights" / "splice" / "splice-e.pt"
    f.write_bytes(b"w" * 4096)
    W.add("weights/splice/splice-e.pt", "splice-e", "unit test", "proprietary")
    from splicev_hil.backends.splice_torch import SpliceTorchBackend
    b = SpliceTorchBackend(str(impl), "weights/splice/splice-e.pt", device="cpu")
    from splice_det import engine
    assert engine.LOADED == [str(f.resolve())]
    # the checkpoint names its base model on the cluster; here the file of that name in weights/yolo26
    assert engine.BASES == [str((root / "weights" / "yolo26" / "yolo26s.pt").resolve())]
    assert b.base_weights == "weights/yolo26/yolo26s.pt"
    ident = b.identity()
    assert ident["checkpoint"] == "weights/splice/splice-e.pt"
    assert ident["weights_name"] == "splice-e" and ident["weights_in_manifest"] is True
    assert ident["weights_sha256"] == W.sha256(f)


def test_changed_bytes_and_lfs_pointer_stop(tmp_path, monkeypatch):
    root, impl = _setup(tmp_path, monkeypatch)
    f = root / "weights" / "splice" / "splice-e.pt"
    f.write_bytes(b"w" * 4096)
    W.add("weights/splice/splice-e.pt", "splice-e", "unit test", "proprietary")
    from splicev_hil.backends.splice_torch import SpliceTorchBackend
    f.write_bytes(b"other" * 1000)
    with pytest.raises(RuntimeError, match="SHA-256"):
        SpliceTorchBackend(str(impl), "weights/splice/splice-e.pt", device="cpu")
    f.write_bytes(b"version https://git-lfs.github.com/spec/v1\noid sha256:" + b"0" * 64 + b"\nsize 4096\n")
    with pytest.raises(RuntimeError, match="LFS pointer"):
        SpliceTorchBackend(str(impl), "weights/splice/splice-e.pt", device="cpu")
    with pytest.raises(RuntimeError, match="checkpoint not found"):
        SpliceTorchBackend(str(impl), "weights/splice/absent.pt", device="cpu")


def test_home_relative_checkpoint(tmp_path, monkeypatch):
    root, impl = _setup(tmp_path, monkeypatch)
    home = tmp_path / "home"
    (home / "ck").mkdir(parents=True)
    (home / "ck" / "trained.pt").write_bytes(b"t" * 2048)
    monkeypatch.setenv("HOME", str(home))
    from splicev_hil.backends.splice_torch import SpliceTorchBackend
    b = SpliceTorchBackend(str(impl), "~/ck/trained.pt", device="cpu")
    assert b.identity()["weights_in_manifest"] is False


def test_auto_device_and_explicit_base(tmp_path, monkeypatch):
    root, impl = _setup(tmp_path, monkeypatch)
    f = root / "weights" / "splice" / "splice-e.pt"
    f.write_bytes(b"w" * 4096)
    other = root / "weights" / "yolo26" / "yolo26m.pt"
    other.write_bytes(b"m" * 3000)
    from splicev_hil.backends.splice_torch import SpliceTorchBackend
    b = SpliceTorchBackend(str(impl), "weights/splice/splice-e.pt", device="auto",
                           base_weights="weights/yolo26/yolo26m.pt")
    from splice_det import engine
    assert b.device.type == "cpu"                       # no CUDA in the stand-in
    assert engine.BASES[-1] == str(other.resolve())


def test_repository_relative_implementation(tmp_path, monkeypatch):
    root, impl = _setup(tmp_path, monkeypatch)
    import shutil
    (root / "versal").mkdir()
    shutil.move(str(impl), str(root / "versal" / "splicev"))
    f = root / "weights" / "splice" / "splice-e.pt"
    f.write_bytes(b"w" * 4096)
    from splicev_hil.backends.splice_torch import SpliceTorchBackend
    b = SpliceTorchBackend("versal/splicev", "weights/splice/splice-e.pt", device="cpu")   # cwd is elsewhere
    assert b.identity()["splicev_repo"] == str((root / "versal" / "splicev").resolve())
