"""The studies in ``studies/`` agree with the inventory in ``studies/README.md``.

Each study has a README and an inventory block in the index.  Every piece the
inventory marks shipped is in the repository, every tracked file of a study
belongs to a listed piece, and a run that is listed as generated is not
tracked.  See docs/studies.md.
"""
from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
STUDIES = ROOT / "studies"
#: An inventory block: a fence of the language ``inventory`` whose title is the
#: study, which both GitHub and the site render as a code block.
_BLOCK = re.compile(r'```inventory title="([^"]+)"\n(.*?)```', re.S)


def _inventories() -> dict:
    """For each study, its pieces as {path: status}."""
    text = (STUDIES / "README.md").read_text(encoding="utf-8")
    out = {}
    for study, body in _BLOCK.findall(text):
        pieces = {}
        for line in body.strip().splitlines():
            path, status = line.split(None, 1)
            pieces[path] = status.strip()
        out[study] = pieces
    return out


def _tracked() -> list:
    """The tracked files under studies/, by their path from it."""
    out = subprocess.run(["git", "-C", str(ROOT), "ls-files", "studies"],
                         capture_output=True, text=True, check=True).stdout
    return [Path(p).relative_to("studies") for p in out.splitlines()]


def _study_dirs() -> list:
    return sorted({p.parts[0] for p in _tracked() if len(p.parts) > 1})


def test_every_status_is_shipped_or_generated_with_a_command():
    for study, pieces in _inventories().items():
        for path, status in pieces.items():
            assert status == "shipped" or re.match(r"generated: \S", status), (
                f"{study}/{path}: {status!r}")


@pytest.mark.parametrize("study", _study_dirs())
def test_every_study_has_a_readme_and_an_inventory(study):
    assert (STUDIES / study / "README.md").is_file()
    assert study in _inventories(), f"studies/README.md has no inventory of {study}"


@pytest.mark.parametrize("study", sorted(_inventories()))
def test_every_shipped_piece_is_tracked(study):
    tracked = {p for p in _tracked() if p.parts[0] == study}
    for path, status in _inventories()[study].items():
        if status != "shipped":
            continue
        piece = Path(study, path.rstrip("/"))
        assert any(p == piece or piece in p.parents for p in tracked), (
            f"studies/{piece} is listed as shipped and is not tracked")


@pytest.mark.parametrize("study", _study_dirs())
def test_every_tracked_file_belongs_to_a_listed_piece(study):
    pieces = [Path(study, p.rstrip("/")) for p, s in
              _inventories().get(study, {}).items() if s == "shipped"]
    for p in _tracked():
        if p.parts[0] != study or p.name == "README.md" and len(p.parts) == 2:
            continue
        assert any(p == q or q in p.parents for q in pieces), (
            f"studies/{p} is tracked and no shipped piece of the inventory holds it")


def _readmes() -> list:
    """Every README under studies/, by its path from it."""
    return sorted(p.relative_to(STUDIES) for p in STUDIES.rglob("README.md")
                  if "results_" not in str(p))


@pytest.mark.parametrize("readme", _readmes(), ids=str)
def test_every_readme_is_a_docs_page(readme):
    """docs/studies/ mirrors studies/, and each page includes its README."""
    page = ROOT / "docs" / "studies" / readme
    assert page.is_file(), f"docs/studies/{readme} is missing"
    assert page.read_text().strip() == f'--8<-- "studies/{readme.as_posix()}"'


@pytest.mark.parametrize("readme", _readmes(), ids=str)
def test_a_readme_links_only_within_studies(readme):
    """A relative link that leaves studies/ resolves on GitHub and not on the
    site, where the page sits under docs/studies/."""
    text = (STUDIES / readme).read_text(encoding="utf-8")
    for target in re.findall(r"\]\((?!https?://|#)([^)#]+)", text):
        resolved = (STUDIES / readme).parent.joinpath(target).resolve()
        assert resolved.is_relative_to(STUDIES), f"{readme}: {target}"
        assert resolved.exists(), f"{readme}: {target}"


@pytest.mark.parametrize("study", sorted(_inventories()))
def test_a_generated_run_is_not_tracked(study):
    tracked = {p for p in _tracked() if p.parts[0] == study}
    for path, status in _inventories()[study].items():
        if status.startswith("generated") and "<" not in path:
            piece = Path(study, path.rstrip("/"))
            assert not any(p == piece or piece in p.parents for p in tracked), (
                f"studies/{piece} is listed as generated and is tracked")
