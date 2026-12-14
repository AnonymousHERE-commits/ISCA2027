"""Model weights (``weights/``, downloaded from their published source) and their manifest.

``weights/manifest.json`` lists every file with its SHA-256, size, source and licence.  A
backend that loads weights resolves the configured path against the demonstration folder,
refuses a Git LFS pointer (a checkout that keeps weights in LFS without pulling them) and checks
the SHA-256 against the manifest, so the run manifest records exactly which weights produced a
run (``weights_sha256``)::

    python3 -m splicev_hil weights check     # every listed file present, pulled and matching
    python3 -m splicev_hil weights fetch     # download listed files that are missing, from their source
    python3 -m splicev_hil weights add weights/splice/<file>.pt --name ... --source ... --license ...
"""
from __future__ import annotations

import hashlib
import json
import os
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Optional

LFS_MAGIC = b"version https://git-lfs.github.com/spec/v1"
MANIFEST = Path("weights") / "manifest.json"
PULL_HINT = ("run `python3 -m splicev_hil weights fetch` to download them from their source "
             "(or `git lfs pull` in a checkout that keeps them in Git LFS)")


def repo_root(start: Optional[str] = None) -> Optional[Path]:
    """``$SPLICEV_HIL_ROOT``, else the first directory holding ``configs/backends`` and
    ``ros2_ws`` above the working directory (or ``start``), else above this file."""
    env = os.environ.get("SPLICEV_HIL_ROOT")
    if env and (Path(env) / "configs").is_dir():
        return Path(env).resolve()
    for here in (Path(start or os.getcwd()).resolve(), Path(os.path.realpath(__file__))):
        for parent in (here, *here.parents):
            if (parent / "configs" / "backends").is_dir() and (parent / "ros2_ws").is_dir():
                return parent
    return None


def resolve(path: str, root: Optional[Path] = None) -> str:
    """A path with a directory part, relative to the repository root (``~`` expanded); a bare
    file name is returned unchanged, for the library to resolve (e.g. Ultralytics asset names)."""
    p = Path(os.path.expanduser(path))
    if p.is_absolute() or len(p.parts) == 1:
        return str(p)
    root = root or repo_root()
    if root is not None and (root / p).exists():
        return str((root / p).resolve())
    if p.exists():
        return str(p.resolve())
    if root is None:
        raise FileNotFoundError(f"cannot resolve {path!r}: set SPLICEV_HIL_ROOT to the repository root")
    return str((root / p).resolve())


def lfs_pointer(path) -> Optional[Dict[str, Any]]:
    """The Git LFS pointer stored in ``path`` (``sha256``, ``bytes``), or None for real content."""
    p = Path(path)
    try:
        if p.stat().st_size > 1024:
            return None
        text = p.read_bytes()
    except OSError:
        return None
    if not text.startswith(LFS_MAGIC):
        return None
    out: Dict[str, Any] = {}
    for line in text.decode(errors="replace").splitlines():
        key, _, val = line.partition(" ")
        if key == "oid" and val.startswith("sha256:"):
            out["sha256"] = val.split(":", 1)[1]
        elif key == "size":
            out["bytes"] = int(val)
    return out


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_manifest(root: Optional[Path] = None) -> Dict[str, Any]:
    root = root or repo_root()
    f = (root / MANIFEST) if root else None
    if f is None or not f.exists():
        return {"files": []}
    return json.loads(f.read_text())


def entry_for(path, root: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    """The manifest entry of a file: by repository-relative path, else by file name."""
    root = root or repo_root()
    files = load_manifest(root)["files"]
    p = Path(path).resolve()
    if root is not None:
        try:
            rel = p.relative_to(root.resolve()).as_posix()
            for e in files:
                if e["file"] == rel:
                    return e
        except ValueError:
            pass
    named = [e for e in files if Path(e["file"]).name == p.name]
    return named[0] if len(named) == 1 else None


def verify(path, expected_sha256: Optional[str] = None, root: Optional[Path] = None) -> Dict[str, Any]:
    """Check one weights file: present, pulled (not an LFS pointer), SHA-256 as expected (the
    given value, else the manifest's).  Returns what a run manifest records; raises otherwise."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"weights {path} not found: {PULL_HINT}")
    if lfs_pointer(p) is not None:
        raise RuntimeError(f"{path} is a Git LFS pointer, not the weights: {PULL_HINT}")
    digest = sha256(p)
    entry = entry_for(p, root)
    want = expected_sha256 or (entry or {}).get("sha256")
    if want and want != digest:
        raise RuntimeError(f"{path}: SHA-256 {digest} differs from the expected {want}")
    return {"weights_path": str(p.resolve()), "weights_sha256": digest, "weights_bytes": p.stat().st_size,
            "weights_name": (entry or {}).get("name"), "weights_in_manifest": entry is not None}


def check_all(root: Optional[Path] = None, content: bool = True) -> List[Dict[str, Any]]:
    """Every manifest file: ``ok``, ``pointer`` (not pulled; its oid must still match),
    ``missing`` or ``mismatch``.  ``content=False`` skips hashing pulled files."""
    root = root or repo_root()
    rows = []
    for e in load_manifest(root)["files"]:
        f = root / e["file"]
        row = {"name": e["name"], "file": e["file"], "bytes": e.get("bytes")}
        if not f.exists():
            row["status"] = "missing"
        else:
            ptr = lfs_pointer(f)
            if ptr is not None:
                row["status"] = "pointer" if ptr.get("sha256") == e["sha256"] and ptr.get("bytes") == e.get("bytes") \
                    else "mismatch"
            elif not content:
                row["status"] = "ok" if f.stat().st_size == e.get("bytes") else "mismatch"
            else:
                row["status"] = "ok" if sha256(f) == e["sha256"] else "mismatch"
        rows.append(row)
    return rows


def add(path: str, name: str, source: str, license: str, notes: str = "", root: Optional[Path] = None
        ) -> Dict[str, Any]:
    """Record a file placed under ``weights/`` in the manifest (replacing an entry of that name)."""
    root = root or repo_root()
    if root is None:
        raise FileNotFoundError("repository root not found")
    p = Path(resolve(path, root))
    rel = p.resolve().relative_to((root / "weights").resolve())   # must live under weights/
    if lfs_pointer(p) is not None:
        raise RuntimeError(f"{path} is an LFS pointer; add the real file")
    entry = {"name": name, "file": f"weights/{rel.as_posix()}", "sha256": sha256(p), "bytes": p.stat().st_size,
             "source": source, "license": license, "added": date.today().isoformat()}
    if notes:
        entry["notes"] = notes
    man = load_manifest(root)
    man["files"] = [e for e in man["files"] if e["name"] != name] + [entry]
    (root / MANIFEST).parent.mkdir(parents=True, exist_ok=True)
    (root / MANIFEST).write_text(json.dumps(man, indent=2) + "\n")
    return entry


def fetch(names: Optional[List[str]] = None, root: Optional[Path] = None, force: bool = False,
          log=print) -> List[Dict[str, Any]]:
    """Download every listed file that is missing or only an LFS pointer from its ``source``
    (an https or file URL) and keep it only if its size and SHA-256 match the manifest."""
    import shutil
    import urllib.request
    root = root or repo_root()
    if root is None:
        raise FileNotFoundError("repository root not found")
    out = []
    for e in load_manifest(root)["files"]:
        if names and e["name"] not in names:
            continue
        f = root / e["file"]
        if not force and f.is_file() and lfs_pointer(f) is None and f.stat().st_size == e.get("bytes") \
                and sha256(f) == e["sha256"]:
            out.append({"name": e["name"], "file": e["file"], "status": "present"})
            continue
        url = e.get("source", "")
        if not url.startswith(("https://", "file://")):
            out.append({"name": e["name"], "file": e["file"], "status": "no download source"})
            continue
        f.parent.mkdir(parents=True, exist_ok=True)
        part = f.with_name(f.name + ".part")
        log(f"downloading {e['name']} ({e.get('bytes', 0) / 1e6:.1f} MB) from {url}")
        with urllib.request.urlopen(url, timeout=60) as r, open(part, "wb") as fh:
            shutil.copyfileobj(r, fh, 1 << 20)
        got, size = sha256(part), part.stat().st_size
        if got != e["sha256"] or size != e.get("bytes"):
            part.unlink()
            raise RuntimeError(f"{e['name']}: downloaded {size} bytes with SHA-256 {got}, "
                               f"expected {e.get('bytes')} bytes with {e['sha256']}")
        os.replace(part, f)
        out.append({"name": e["name"], "file": e["file"], "status": "downloaded"})
    return out
