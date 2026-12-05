"""The widget modules: the page's copy and the modules that a notebook loads."""
import importlib.util
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _sync():
    spec = importlib.util.spec_from_file_location(
        "hifuku_sync_widgets", ROOT / "scripts" / "sync_widgets.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_page_copy_of_the_widgets_is_current():
    target = ROOT / "docs" / "app" / "widgets"
    want = _sync().expected_files(ROOT / "widgets")
    have = {p.relative_to(target) for p in target.rglob("*") if p.is_file()}
    assert have == set(want), "run python scripts/sync_widgets.py"
    for rel, src in want.items():
        assert (target / rel).read_bytes() == src.read_bytes(), \
            f"{rel} differs; run python scripts/sync_widgets.py"


def test_a_copy_leaves_out_tests_and_removes_stale_files(tmp_path):
    src, dst = tmp_path / "w", tmp_path / "d"
    (src / "a").mkdir(parents=True)
    (src / "a" / "a.js").write_text("x")
    (src / "a" / "a.test.js").write_text("t")
    (dst / "old").mkdir(parents=True)
    (dst / "old" / "gone.js").write_text("y")
    _sync().copy_widgets(src, dst)
    files = sorted(p.relative_to(dst).as_posix() for p in dst.rglob("*") if p.is_file())
    assert files == ["a/a.js"]
    assert not (dst / "old").exists()


def test_the_wheel_holds_each_widget_file_and_no_test():
    import tomllib
    config = tomllib.loads((ROOT / "pyproject.toml").read_text())
    included = config["tool"]["hatch"]["build"]["targets"]["wheel"]["force-include"]
    want = {f"widgets/{rel.as_posix()}": f"hifuku/widgets/static/{rel.as_posix()}"
            for rel in _sync().expected_files(ROOT / "widgets")}
    assert included == want, "list the files of widgets/ in [tool.hatch.build.targets.wheel.force-include]"


def test_each_notebook_module_has_no_imports():
    from hifuku.widgets._modules import module_source
    for name in ("simplex", "trace", "tree"):
        text = module_source(name)
        assert not [line for line in text.splitlines() if line.startswith("import ")], name


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_the_joined_trace_module_loads(tmp_path):
    from hifuku.widgets._modules import module_source
    path = tmp_path / "trace.mjs"
    path.write_text(module_source("trace"))
    code = (f"const m = await import({str(path)!r}); "
            "if (typeof m.default.render !== 'function') process.exit(1);")
    result = subprocess.run(["node", "--input-type=module", "-e", code],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
