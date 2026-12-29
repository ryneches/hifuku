"""The studies in ``studies/`` agree with the inventory in ``studies/README.md``.

Each study has a README and an inventory block in the index.  Every piece the
inventory marks shipped is in the repository, every tracked file of a study
belongs to a listed piece, and a run that is listed as generated is not
tracked.  The tracked files of a study are not larger than the size limit.
Each README is a page of the site, and its links resolve there and on
GitHub.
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
#: The largest size of the tracked files of one study, in bytes.  Git keeps
#: every version of a tracked file, so shipped data make each clone larger.
#: The largest study, benchmark-classes, holds about 18.5 MB.  A study with
#: more data ships its driver, which downloads the data and makes its runs.
STUDY_MAX_BYTES = 20_000_000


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
def test_a_study_is_not_larger_than_the_size_limit(study):
    """The tracked files of a study hold at most STUDY_MAX_BYTES."""
    size = sum((STUDIES / p).stat().st_size for p in _tracked()
               if p.parts[0] == study and (STUDIES / p).is_file())
    assert size <= STUDY_MAX_BYTES, (
        f"studies/{study} tracks {size:,} bytes, more than the limit of "
        f"{STUDY_MAX_BYTES:,}; ship the driver and download the data instead")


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


def _config_url(key: str) -> str:
    """A URL setting of mkdocs.yml, with a closing slash."""
    text = (ROOT / "mkdocs.yml").read_text(encoding="utf-8")
    return re.search(rf"^{key}:\s*(\S+)", text, re.M).group(1).rstrip("/") + "/"


def _slug(heading: str) -> str:
    """The anchor that Python-Markdown gives a heading."""
    text = re.sub(r"[^\w\s-]", "", heading.strip().lower())
    return re.sub(r"[-\s]+", "-", text).strip("-")


def _site_page(path: str) -> Path:
    """The docs source of a site path such as ``theory/halt/``."""
    stem = path.strip("/")
    for candidate in (f"{stem}.md", f"{stem}/index.md", f"{stem}/README.md"):
        if (ROOT / "docs" / candidate).is_file():
            return ROOT / "docs" / candidate
    return ROOT / "docs" / "index.md" if not stem else None


def _object_exists(dotted: str) -> bool:
    """Whether a dotted name is a module or an attribute of one."""
    import importlib
    parts = dotted.split(".")
    for cut in range(len(parts), 0, -1):
        try:
            obj = importlib.import_module(".".join(parts[:cut]))
        except ImportError:
            continue
        for name in parts[cut:]:
            if not hasattr(obj, name):
                return False
            obj = getattr(obj, name)
        return True
    return False


@pytest.mark.parametrize("readme", _readmes(), ids=str)
def test_a_readme_links_to_the_site_and_the_repository_resolve(readme):
    """A README links to the site and to GitHub by absolute URL, so that a
    link works both on GitHub and on the site.  Each such link names a page,
    a heading, an API object or a path that exists.  A GitHub link shows a
    folder (tree), shows a file (blob), or downloads a file (raw)."""
    site, repo = _config_url("site_url"), _config_url("repo_url")
    text = (STUDIES / readme).read_text(encoding="utf-8")
    for url in re.findall(r"\]\((https?://[^)\s]+)\)", text):
        if url.startswith(site):
            path, _, anchor = url[len(site):].partition("#")
            page = _site_page(path)
            assert page is not None, f"{readme}: no page for {url}"
            if anchor.startswith("hifuku"):
                assert _object_exists(anchor), f"{readme}: {anchor} does not exist"
                assert path.startswith("api/"), f"{readme}: {url} is not an API page"
            elif anchor:
                headings = re.findall(r"^#+\s+(.+)$", page.read_text(encoding="utf-8"), re.M)
                assert anchor in {_slug(h) for h in headings}, f"{readme}: no heading {url}"
        elif url.startswith(repo):
            kind, _, path = url[len(repo):].partition("/main/")
            assert kind in ("tree", "blob", "raw"), f"{readme}: {url}"
            assert (ROOT / path).exists(), f"{readme}: {path} does not exist"


@pytest.mark.parametrize("readme", _readmes(), ids=str)
def test_a_readme_names_its_folder_on_github(readme):
    folder = readme.parent.as_posix()
    target = "studies" if folder == "." else f"studies/{folder}"
    text = (STUDIES / readme).read_text(encoding="utf-8")
    assert f"{_config_url('repo_url')}tree/main/{target})" in text, readme


@pytest.mark.parametrize("study", sorted(_inventories()))
def test_a_generated_run_is_not_tracked(study):
    tracked = {p for p in _tracked() if p.parts[0] == study}
    for path, status in _inventories()[study].items():
        if status.startswith("generated") and "<" not in path:
            piece = Path(study, path.rstrip("/"))
            assert not any(p == piece or piece in p.parents for p in tracked), (
                f"studies/{piece} is listed as generated and is tracked")
