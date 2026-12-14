"""Where the SPLICE-V implementation is: the detector (``detector/splice_det``), the integer
reference (``reference/splicev_ref``), the generated constants (``generated/py``) and the PS
runtime (``ps/splicev_ps``).

``$SPLICEV_REPO`` when it is set.  Otherwise the implementation that comes with this checkout:
``versal/splicev`` when the checkout ships a copy there, else the repository this one sits in,
when this is the ROS 2 / Gazebo demonstration folder of the SPLICE-V artifact
(``<artifact>/ros2_gazebo_demo``).
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

ENV = "SPLICEV_REPO"


def _checkout_root() -> Path:
    from .weights import repo_root
    return repo_root() or Path(__file__).resolve().parents[4]


def is_implementation(path) -> bool:
    p = Path(os.path.expanduser(str(path)))
    return (p / "reference" / "splicev_ref").is_dir() and (p / "detector" / "splice_det").is_dir()


def shipped(root: Optional[Path] = None) -> Path:
    """The implementation that comes with the checkout at ``root`` (no environment variable):
    ``versal/splicev``, else the enclosing artifact repository; ``versal/splicev`` when neither
    is there."""
    root = Path(root) if root is not None else _checkout_root()
    inner = root / "versal" / "splicev"
    if is_implementation(inner) or not is_implementation(root.parent):
        return inner
    return root.parent


def find(root: Optional[Path] = None) -> Optional[Path]:
    """``$SPLICEV_REPO``, else :func:`shipped` when it holds the implementation, else None."""
    env = os.environ.get(ENV)
    if env:
        return Path(os.path.expanduser(env)).resolve()
    p = shipped(root)
    return p.resolve() if is_implementation(p) else None


def locate(value: Optional[str] = None, root: Optional[Path] = None) -> Optional[Path]:
    """The implementation a setting names: an absolute path or one starting with ``~``; a
    relative path from the checkout's root; nothing: :func:`find`."""
    if not value:
        return find(root)
    p = Path(os.path.expanduser(str(value)))
    if not p.is_absolute():
        p = (Path(root) if root is not None else _checkout_root()) / p
    return p.resolve()
