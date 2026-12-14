#!/usr/bin/env python3
"""Check that every relative link and image in the repository's Markdown resolves.

    python3 scripts/check_docs.py

Inline links ``[text](target)``, images ``![alt](target)`` and HTML ``src``/``href``
attributes are checked; web links (``http``, ``https``, ``mailto``) are skipped; an anchor
(``file.md#section``) is checked against the target's headings (GitHub's slug rules).
Exits non-zero with a list of broken references.
"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path
from typing import Iterable, List, Set, Tuple

ROOT = Path(__file__).resolve().parents[1]
LINK = re.compile(r"!?\[[^\]]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
HTML = re.compile(r"""(?:src|href)=["']([^"']+)["']""")
FENCE = re.compile(r"^(```|~~~)")


def markdown_files() -> List[Path]:
    try:
        out = subprocess.run(["git", "ls-files", "*.md", "**/*.md"], cwd=ROOT, capture_output=True, text=True,
                             check=True).stdout.split()
        files = [ROOT / f for f in out]
    except (OSError, subprocess.CalledProcessError):
        files = list(ROOT.rglob("*.md"))
    extra = [p for p in ROOT.rglob("*.md") if ".git" not in p.parts and "build" not in p.parts
             and "install" not in p.parts]
    return sorted({p for p in files + extra if p.is_file()})


def slug(heading: str) -> str:
    s = heading.strip().lower()
    s = re.sub(r"[`*_~]", "", s)
    s = re.sub(r"<[^>]+>", "", s)
    s = re.sub(r"[^\w\- ]", "", s, flags=re.UNICODE)
    return s.replace(" ", "-")


def anchors(md: Path) -> Set[str]:
    out, seen, fenced = set(), {}, False
    for line in md.read_text(errors="replace").splitlines():
        if FENCE.match(line.strip()):
            fenced = not fenced
            continue
        if not fenced and line.startswith("#"):
            base = slug(line.lstrip("#"))
            n = seen.get(base, 0)
            out.add(base if n == 0 else f"{base}-{n}")
            seen[base] = n + 1
    return out


def references(md: Path) -> Iterable[Tuple[int, str]]:
    fenced = False
    for i, line in enumerate(md.read_text(errors="replace").splitlines(), 1):
        if FENCE.match(line.strip()):
            fenced = not fenced
            continue
        if fenced:
            continue
        line = re.sub(r"`[^`]*`", "", line)       # inline code is not a link
        for m in LINK.finditer(line):
            yield i, m.group(1)
        for m in HTML.finditer(line):
            yield i, m.group(1)


def main() -> int:
    broken = []
    files = markdown_files()
    for md in files:
        for line, target in references(md):
            if re.match(r"^(https?:|mailto:|#$)", target):
                continue
            path, _, frag = target.partition("#")
            dest = md if not path else (md.parent / path).resolve()
            if not dest.exists():
                broken.append(f"{md.relative_to(ROOT)}:{line}: {target} (missing)")
                continue
            if frag and dest.suffix == ".md" and frag not in anchors(dest):
                broken.append(f"{md.relative_to(ROOT)}:{line}: {target} (no heading '#{frag}')")
    if broken:
        print("\n".join(broken))
        print(f"{len(broken)} broken reference(s) in {len(files)} Markdown files")
        return 1
    print(f"all references resolve in {len(files)} Markdown files")
    return 0


if __name__ == "__main__":
    sys.exit(main())
