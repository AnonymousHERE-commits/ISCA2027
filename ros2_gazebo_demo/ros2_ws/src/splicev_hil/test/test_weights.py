"""The repository's weights: the manifest matches what git tracks (content or LFS pointer), and
backends refuse pointers and wrong bytes before loading anything."""
import hashlib
import json
from pathlib import Path

import pytest

from splicev_hil import weights as W

ROOT = Path(__file__).resolve().parents[4]


def _pointer(path: Path, data: bytes) -> None:
    path.write_text("version https://git-lfs.github.com/spec/v1\n"
                    f"oid sha256:{hashlib.sha256(data).hexdigest()}\nsize {len(data)}\n")


def test_manifest_lists_the_tracked_yolo26_files():
    man = json.loads((ROOT / "weights" / "manifest.json").read_text())
    names = {e["name"] for e in man["files"]}
    assert {"yolo26n", "yolo26s", "yolo26m", "yolo26l", "yolo26x"} <= names
    for e in man["files"]:
        assert len(e["sha256"]) == 64 and e["bytes"] > 0 and e["source"] and e["license"]
    rows = W.check_all(ROOT)
    # with content: "ok"; tracked without content (CI): "pointer", whose oid must match;
    # not committed yet: "missing" (weights fetch downloads it)
    assert all(r["status"] in ("ok", "pointer", "missing") for r in rows), rows


def test_lfs_pointer_is_recognised_and_refused(tmp_path):
    data = b"\x00weights" * 100
    ptr = tmp_path / "m.pt"
    _pointer(ptr, data)
    assert W.lfs_pointer(ptr) == {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}
    with pytest.raises(RuntimeError, match="Git LFS pointer"):
        W.verify(ptr)
    real = tmp_path / "r.pt"
    real.write_bytes(data)
    assert W.lfs_pointer(real) is None
    info = W.verify(real, hashlib.sha256(data).hexdigest())
    assert info["weights_sha256"] == hashlib.sha256(data).hexdigest() and info["weights_bytes"] == len(data)
    with pytest.raises(RuntimeError, match="differs"):
        W.verify(real, "0" * 64)
    with pytest.raises(FileNotFoundError):
        W.verify(tmp_path / "absent.pt")


def test_resolve_and_add(tmp_path, monkeypatch):
    (tmp_path / "configs" / "backends").mkdir(parents=True)
    (tmp_path / "ros2_ws").mkdir()
    (tmp_path / "weights" / "splice").mkdir(parents=True)
    monkeypatch.setenv("SPLICEV_HIL_ROOT", str(tmp_path))
    f = tmp_path / "weights" / "splice" / "a.pt"
    f.write_bytes(b"abc" * 1000)
    assert W.resolve("yolo26s.pt") == "yolo26s.pt"                      # bare names stay
    assert W.resolve("weights/splice/a.pt") == str(f.resolve())
    e = W.add("weights/splice/a.pt", "splice-a", "unit test", "proprietary", notes="toy")
    assert e["file"] == "weights/splice/a.pt" and e["sha256"] == hashlib.sha256(f.read_bytes()).hexdigest()
    assert W.entry_for(f)["name"] == "splice-a"
    assert W.verify(f)["weights_name"] == "splice-a"                    # manifest hash applied
    f.write_bytes(b"changed")
    with pytest.raises(RuntimeError, match="differs"):
        W.verify(f)
    assert [r["status"] for r in W.check_all()] == ["mismatch"]
    with pytest.raises(ValueError):                                     # only files under weights/
        W.add(str(tmp_path / "configs" / "x.pt"), "x", "", "")


def test_ultralytics_backend_refuses_a_pointer_before_loading(tmp_path):
    from splicev_hil.backends.ultralytics_yolo import UltralyticsBackend
    ptr = tmp_path / "yolo26s.pt"
    _pointer(ptr, b"x")
    with pytest.raises(RuntimeError, match="Git LFS pointer"):
        UltralyticsBackend(weights=str(ptr))


def test_weights_cli(tmp_path, monkeypatch, capsys):
    from splicev_hil.cli import main
    (tmp_path / "configs" / "backends").mkdir(parents=True)
    (tmp_path / "ros2_ws").mkdir()
    (tmp_path / "weights" / "w").mkdir(parents=True)
    monkeypatch.setenv("SPLICEV_HIL_ROOT", str(tmp_path))
    real, ptr = tmp_path / "weights" / "w" / "a.pt", tmp_path / "weights" / "w" / "b.pt"
    real.write_bytes(b"a" * 4096)
    ptr.write_bytes(b"b" * 4096)
    assert main(["weights", "add", "weights/w/a.pt", "--name", "a", "--license", "test"]) == 0
    assert main(["weights", "add", "weights/w/b.pt", "--name", "b", "--license", "test"]) == 0
    _pointer(ptr, b"b" * 4096)                                  # b: tracked, content not pulled
    assert main(["weights", "check"]) == 1
    assert main(["weights", "check", "--allow-pointers"]) == 0
    out = capsys.readouterr().out
    assert "ok       a" in out and "pointer  b" in out
    assert main(["weights", "check", "--name", "a"]) == 0         # one entry answers for itself only
    assert "b.pt" not in capsys.readouterr().out
    assert main(["weights", "check", "--name", "b"]) == 1
    assert main(["weights", "check", "--name", "nope"]) == 1
    real.unlink()                                                # a: missing
    assert main(["weights", "check", "--allow-pointers"]) == 1
    assert main(["weights", "add"]) == 2                         # add needs the file and --name


def test_fetch_downloads_checks_and_refuses_wrong_bytes(tmp_path, monkeypatch):
    (tmp_path / "configs" / "backends").mkdir(parents=True)
    (tmp_path / "ros2_ws").mkdir()
    src = tmp_path / "src"
    src.mkdir()
    good = src / "m.pt"
    good.write_bytes(b"model" * 2000)
    monkeypatch.setenv("SPLICEV_HIL_ROOT", str(tmp_path))
    man = {"files": [
        {"name": "m", "file": "weights/x/m.pt", "sha256": hashlib.sha256(good.read_bytes()).hexdigest(),
         "bytes": good.stat().st_size, "source": good.as_uri(), "license": "test"},
        {"name": "own", "file": "weights/x/own.pt", "sha256": "0" * 64, "bytes": 1,
         "source": "trained here", "license": "test"}]}
    (tmp_path / "weights").mkdir()
    (tmp_path / "weights" / "manifest.json").write_text(json.dumps(man))
    rows = {r["name"]: r["status"] for r in W.fetch(log=lambda *_: None)}
    assert rows == {"m": "downloaded", "own": "no download source"}
    assert (tmp_path / "weights" / "x" / "m.pt").read_bytes() == good.read_bytes()
    assert {r["name"]: r["status"] for r in W.fetch(log=lambda *_: None)}["m"] == "present"
    good.write_bytes(b"tampered")                                         # the source changed
    (tmp_path / "weights" / "x" / "m.pt").unlink()
    with pytest.raises(RuntimeError, match="expected"):
        W.fetch(["m"], log=lambda *_: None)
    assert not (tmp_path / "weights" / "x" / "m.pt").exists()
    assert not (tmp_path / "weights" / "x" / "m.pt.part").exists()


def test_ultralytics_backend_loads_the_repository_file_and_records_its_hash(tmp_path, monkeypatch):
    import sys
    import types
    (tmp_path / "configs" / "backends").mkdir(parents=True)
    (tmp_path / "ros2_ws").mkdir()
    (tmp_path / "weights" / "yolo26").mkdir(parents=True)
    f = tmp_path / "weights" / "yolo26" / "yolo26s.pt"
    f.write_bytes(b"checkpoint" * 500)
    monkeypatch.setenv("SPLICEV_HIL_ROOT", str(tmp_path))
    W.add("weights/yolo26/yolo26s.pt", "yolo26s", "test", "AGPL-3.0")
    loaded = []

    class YOLO:                                    # stands in for ultralytics.YOLO
        names = {0: "person"}

        def __init__(self, path):
            loaded.append(path)
            self.ckpt_path = path if "/" in path else str(f)   # a bare name: "downloaded" to f

    monkeypatch.setitem(sys.modules, "ultralytics", types.SimpleNamespace(YOLO=YOLO, __version__="test"))
    from splicev_hil.backends.ultralytics_yolo import UltralyticsBackend
    b = UltralyticsBackend(weights="weights/yolo26/yolo26s.pt")
    assert loaded == [str(f.resolve())]
    ident = b.identity()
    assert ident["weights_sha256"] == hashlib.sha256(f.read_bytes()).hexdigest() and ident["weights_name"] == "yolo26s"
    b2 = UltralyticsBackend(weights="yolo26s.pt")  # bare name: checked after Ultralytics resolves it
    assert loaded[-1] == "yolo26s.pt" and b2.identity()["weights_name"] == "yolo26s"
    f.write_bytes(b"other bytes")
    with pytest.raises(RuntimeError, match="differs"):
        UltralyticsBackend(weights="weights/yolo26/yolo26s.pt")
    assert len(loaded) == 2                        # refused before loading
