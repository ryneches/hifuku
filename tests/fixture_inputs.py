"""Where the inputs of test fixtures live.

The tests read their inputs from a named run of the study ``test-fixtures``
(``studies/test-fixtures/``), apart from the example data distributed with
hifuku.  A fixture input may be changed, or broken on purpose, without changing
an example.  Every test reads its paths from here, so the run is named once.
"""
from pathlib import Path

FIXTURES = (Path(__file__).resolve().parents[1] / "studies" / "test-fixtures"
            / "results_fixtures" / "20261206T123506Z")

#: Three eight-taxon DNA alignments simulated on related trees, and the trees.
SYNTHETIC_2D = FIXTURES / "synthetic_2d"

#: Ten Nucleocytoviricota marker protein alignments.
NCLDV_MARKERS = FIXTURES / "ncldv_markers"

#: Records of older schemas, which the current code cannot make.
OLD_SCHEMA = FIXTURES / "old_schema"

#: A shipped branch-score survey of the move-mix study, eight records of one
#: gene.  The pins of the record measure and of the extension factor read it.
STORED_BRANCH_SCORE_SURVEY = (Path(__file__).resolve().parents[1] / "studies" / "move-mix"
                              / "results_survey" / "20261217T065140Z" / "geneB__m0-s0.h5")
