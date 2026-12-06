"""Where the inputs of test fixtures live.

The tests read their inputs from ``datasets/fixtures/``, apart from the example
data distributed with hifuku.  A fixture input may be changed, or broken on
purpose, without changing an example.  ``tests/conftest.py`` reads its paths
from here; a test module that names its own path names one of these folders.
"""
from pathlib import Path

FIXTURES = Path(__file__).resolve().parents[1] / "datasets" / "fixtures"

#: Three eight-taxon DNA alignments simulated on related trees, and the trees.
SYNTHETIC_2D = FIXTURES / "synthetic_2d"

#: Ten Nucleocytoviricota marker protein alignments.
NCLDV_MARKERS = FIXTURES / "ncldv_markers"

#: Records of older schemas, which the current code cannot make.
OLD_SCHEMA = FIXTURES / "old_schema"
