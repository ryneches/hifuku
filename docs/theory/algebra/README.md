# Algebra verification scripts

SymPy scripts that verify the mathematical derivations used in the code and the
documentation. Each script tests one concept from the literature before that concept is
committed to source or prose, per the `CLAUDE.md` rule "Literature and mathematical
reasoning".

Naming: `<bibtex-key>[-<bibtex-key>...]-<concept>.py`. The keys identify the source
paper or papers in `references/refs.bib`; the concept is a short label. For example,
`berger1989amr-mesh.py` verifies mesh-refinement algebra from Berger and Colella 1989,
and `vacondio2013splitmerge-moments.py` would verify the moment conservation of a
particle split or merge.

Each script runs directly with Python and either asserts its results or prints the exact
symbolic forms, so a reader can confirm the derivation without rerunning the original
analysis.
