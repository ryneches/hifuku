"""The hash that keys the CI cache of the browser export (scripts/export_key.py)."""
import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

VERSION_FILE = "__version__ = version = {!r}\n"


@pytest.fixture(scope="module")
def export_key():
    spec = importlib.util.spec_from_file_location(
        "hifuku_export_key", ROOT / "scripts" / "export_key.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_the_release_is_the_leading_numbers_of_the_version(export_key):
    # The same cases as releaseOf in docs/app/backend.js (web/test/probe.test.js).
    assert export_key.release_of("0.29.1.dev3+g1a2b3c4.d20261211") == "0.29.1"
    assert export_key.release_of("0.29.0") == "0.29.0"


def test_the_key_follows_the_release_and_not_the_commit(export_key, tmp_path, monkeypatch):
    # hatch-vcs writes the commit into src/hifuku/_version.py, so each commit
    # gives the file new bytes.  The export embeds only the release part.
    monkeypatch.chdir(tmp_path)
    version = Path("src/hifuku/_version.py")
    version.parent.mkdir(parents=True)
    source = Path("src/hifuku/module.py")
    source.write_text("x = 1\n")

    def key(text):
        version.write_text(VERSION_FILE.format(text))
        return export_key.export_key([str(source), str(version)])

    assert key("0.30.1.dev152+g3c0eed06f") == key("0.30.1.dev3+g1a2b3c4")
    assert key("0.30.1.dev3+g1a2b3c4") != key("0.30.2")
    before = key("0.30.2")
    source.write_text("x = 2\n")
    assert key("0.30.2") != before
