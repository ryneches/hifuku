# Synthetic three-gene inputs for tests

Inputs of test fixtures, not example data. The files began as copies of
the synthetic genes of the study `synthetic-2d` (eight taxa, 250 sites, JC; written by
`python scripts/generate_test_dataset.py`, seed 42). The tests read these
copies, so a file here may be changed, or broken on purpose to exercise a code
path, without changing the example.

- `geneA.fasta`, `geneB.fasta`, `geneC.fasta`: the three alignments.
- `base.nwk`, `gene*_src.nwk`: the trees they were simulated on.
