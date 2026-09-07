"""Fixtures shared across the survey framework tests.

The alignments here are tiny and synthetic. They exist so that a framework can
be built in well under a second, which is what lets the tests that check
digests, file layout and merging run on every commit.
"""
import pytest

from hifuku.framework import FrameworkSpec


@pytest.fixture
def synthetic_spec(tmp_path):
    """Three four-taxon alignments and one chart over them.

    The three differ in where the conserved block ends, so their trees differ
    and the chart they span is not degenerate.
    """
    rows = {
        "gA": ["EEEEFFFFPP", "EEEEFFFFPW", "EEEEFFFFWW", "EEEEFFWWWW"],
        "gB": ["EEFFFFPPPP", "EEFFFFPPWW", "EEFFFFWWWW", "EEFFWWWWWW"],
        "gC": ["EFFFFPPPPP", "EFFFFPPWWW", "EFFFFWWWWW", "EFFWWWWWWW"],
    }
    paths = {}
    for label, seqs in rows.items():
        p = tmp_path / f"{label}.faa"
        p.write_text("".join(f">t{i}\n{s}\n" for i, s in enumerate(seqs)))
        paths[label] = str(p)
    return FrameworkSpec(alignments=paths, charts=[("gA", "gB", "gC")],
                         model="lg", w=0.5, min_occupancy=0.0)
