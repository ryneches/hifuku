# Algebra verification scripts

SymPy scripts that verify the mathematical derivations used in the code and the
documentation. Each script tests one concept from the literature before that concept is
committed to source or prose, per the `CLAUDE.md` rule "Literature and mathematical
reasoning".

Naming: `<bibtex-key>[-<bibtex-key>...]-<concept>.py`. The keys identify the source
paper or papers in `references/refs.bib`; the concept is a short label. For example,
`shepard1968-weight.py` verifies the compact-support interpolation weight from
Shepard 1968, and `kuhner1994-robinson1981-normalized-weight.py` verifies the
normalized branch-score metric that combines the clade branch score with the
Robinson-Foulds count.

Each script runs directly with Python and either asserts its results or prints the exact
symbolic forms, so a reader can confirm the derivation without rerunning the original
analysis.
