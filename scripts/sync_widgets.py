"""Copy the widget modules into the documentation site.

``make sync`` runs this script and ``scripts/sync_packages.py``.  The targets
``docs``, ``serve``, ``test-py`` and ``test-web`` run ``sync`` first.

mkdocs serves only ``docs/``, so the application page loads the widgets
from a copy in ``docs/app/widgets/``.  ``widgets/`` holds the source.  A
test makes sure that the copy is current.

    python scripts/sync_widgets.py
"""
from __future__ import annotations

import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def expected_files(source: Path) -> dict:
    """Return each file of the copy, by its path relative to the copy, with
    its source.  The copy does not hold the tests."""
    return {p.relative_to(source): p for p in sorted(source.rglob("*"))
            if p.is_file() and not p.name.endswith(".test.js")}


def copy_widgets(source: Path, target: Path) -> list:
    """Make ``target`` a copy of ``source`` without the tests, and return
    the paths written."""
    want = expected_files(source)
    if target.exists():
        for p in sorted(target.rglob("*"), reverse=True):
            rel = p.relative_to(target)
            if p.is_file() and rel not in want:
                p.unlink()
            elif p.is_dir() and not any(p.iterdir()):
                p.rmdir()
    written = []
    for rel, src in want.items():
        dst = target / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        written.append(dst)
    return written


if __name__ == "__main__":
    paths = copy_widgets(ROOT / "widgets", ROOT / "docs" / "app" / "widgets")
    print(f"copied {len(paths)} files to docs/app/widgets")
