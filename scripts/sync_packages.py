"""Copy the JavaScript packages into the documentation site.

``make sync`` runs this script and ``scripts/sync_widgets.py``.  The targets
``docs``, ``serve``, ``test-py`` and ``test-web`` run ``sync`` first.

mkdocs serves only ``docs/``, so the application page loads the packages
from a copy in ``docs/app/lib/<package>/``, by the names that its import map
gives them.  ``packages/`` holds the source.  A test makes sure that the copy
is current.

    python scripts/sync_packages.py
"""
from __future__ import annotations

import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

#: The folders of a package that the page does not load.
_LEFT_OUT = {"test", "conformance", "node_modules"}


def expected_files(source: Path) -> dict:
    """Return each file of the copy of the packages in ``source``, by its
    path relative to the copy, with its source: each package's modules and
    README, without its tests and fixtures."""
    want = {}
    for package in sorted(p for p in source.iterdir() if p.is_dir()):
        for p in sorted(package.rglob("*")):
            rel = p.relative_to(source)
            if not p.is_file() or _LEFT_OUT & set(rel.parts[1:-1]):
                continue
            if p.suffix == ".js" or p.name == "README.md":
                want[rel] = p
    return want


def copy_packages(source: Path, target: Path) -> list:
    """Make ``target`` a copy of the packages in ``source``, and return the
    paths written.  A file of ``target`` that the copy does not hold is
    removed."""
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


def main() -> None:
    written = copy_packages(ROOT / "packages", ROOT / "docs" / "app" / "lib")
    print(f"copied {len(written)} files to docs/app/lib")


if __name__ == "__main__":
    main()
