"""The framework: the charts, and everything needed to build them.

A framework is what two surveys must share before their coordinates can be
compared. These tests fix the two properties that makes possible: the recipe
survives a round trip through a text file, and building it twice from one recipe
gives one digest.
"""
import pytest

from hifuku.framework import Framework, FrameworkSpec


def test_the_spec_round_trips_through_toml(tmp_path):
    spec = FrameworkSpec(
        alignments={"gA": "a.faa", "gB": "b.faa", "gC": "c.faa"},
        charts=[("gA", "gB", "gC")],
        model="lg", w=0.5, min_occupancy=0.0)
    path = tmp_path / "framework.toml"
    spec.to_toml(path)
    back = FrameworkSpec.from_toml(path)
    assert back == spec


def test_a_chart_naming_an_unknown_alignment_raises():
    """The typo is reported where it was written."""
    with pytest.raises(ValueError, match="gZ"):
        FrameworkSpec(alignments={"gA": "a.faa"},
                      charts=[("gA", "gA", "gZ")],
                      model="lg", w=0.5, min_occupancy=0.0)


def test_a_label_that_cannot_name_a_group_raises():
    """An alignment label names an HDF5 group, so a slash in one would make a
    subgroup rather than a gene."""
    with pytest.raises(ValueError, match="ar/PF00410"):
        FrameworkSpec(alignments={"ar/PF00410": "a.faa"}, charts=[],
                      model="lg", w=0.5, min_occupancy=0.0)


def test_building_twice_from_one_spec_gives_one_digest(synthetic_spec):
    """A framework is a function of its inputs, or it cannot be a key."""
    first = Framework.build(synthetic_spec)
    second = Framework.build(synthetic_spec)
    assert first.digest() == second.digest()


def test_a_different_metric_weight_is_a_different_framework(synthetic_spec):
    other = FrameworkSpec(**{**synthetic_spec.__dict__, "w": 0.25})
    assert Framework.build(synthetic_spec).digest() != \
        Framework.build(other).digest()
