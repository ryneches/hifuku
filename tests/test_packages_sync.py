"""The JavaScript packages: the page's copy, and the names the page loads them by."""
import importlib.util
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _sync():
    spec = importlib.util.spec_from_file_location(
        "hifuku_sync_packages", ROOT / "scripts" / "sync_packages.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_page_copy_of_the_packages_is_current():
    target = ROOT / "docs" / "app" / "lib"
    want = _sync().expected_files(ROOT / "packages")
    have = {p.relative_to(target) for p in target.rglob("*") if p.is_file()} if target.exists() else set()
    assert have == set(want), "run python scripts/sync_packages.py"
    for rel, src in want.items():
        assert (target / rel).read_bytes() == src.read_bytes(), \
            f"{rel} differs; run python scripts/sync_packages.py"


def test_a_copy_leaves_out_tests_and_fixtures_and_removes_stale_files(tmp_path):
    src, dst = tmp_path / "p", tmp_path / "d"
    for rel, text in {"a/a.js": "x", "a/README.md": "r", "a/package.json": "{}",
                      "a/test/a.test.js": "t", "a/conformance/a.json": "{}"}.items():
        (src / rel).parent.mkdir(parents=True, exist_ok=True)
        (src / rel).write_text(text)
    (dst / "old").mkdir(parents=True)
    (dst / "old" / "gone.js").write_text("y")
    _sync().copy_packages(src, dst)
    files = sorted(p.relative_to(dst).as_posix() for p in dst.rglob("*") if p.is_file())
    assert files == ["a/README.md", "a/a.js"]
    assert not (dst / "old").exists()


def test_each_page_that_loads_the_application_maps_every_package():
    """The import map of each page that loads the application's modules
    names every package, at its copy."""
    packages = sorted(json.loads((p / "package.json").read_text())["name"]
                      for p in (ROOT / "packages").iterdir() if (p / "package.json").exists())
    for page in ("app.md", "benchmarks/browser.md"):
        text = (ROOT / "docs" / page).read_text()
        found = re.search(r'<script type="importmap">\s*(\{.*?\})\s*</script>', text, re.S)
        assert found, f"{page} has no import map"
        imports = json.loads(found[1])["imports"]
        for name in packages:
            assert imports.get(f"{name}/", "").endswith(f"app/lib/{name.split('/')[1]}/"), (page, name)
