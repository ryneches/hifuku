"""The conformance fixtures of @hifuku/phylo are the ones the references write now."""
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _writer():
    spec = importlib.util.spec_from_file_location(
        "hifuku_phylo_conformance", ROOT / "scripts" / "phylo_conformance.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_WRITER = _writer()


def test_the_package_holds_every_fixture_and_no_other():
    have = {p.name for p in _WRITER.TARGET.glob("*.json")}
    assert have == set(_WRITER.FIXTURES), "run python scripts/phylo_conformance.py"


@pytest.mark.parametrize("name", sorted(_WRITER.FIXTURES))
def test_a_fixture_is_current(name):
    assert (_WRITER.TARGET / name).read_text() == _WRITER.text_of(name), \
        f"{name} differs; run python scripts/phylo_conformance.py"
