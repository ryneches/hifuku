# Three-gene illumination demo

Three simulated genes on twelve taxa, for the illumination notebook
(`notebooks/illumination.py`), which does not run at present.

## Pieces

- `results_trees/20260730T063953Z`: the base tree and the three trees the
  genes were simulated on, written by `notebooks/alisim.py` (seed 42; the
  base tree after 0, 2 and 4 nearest-neighbor interchanges). They were
  added in commit `67bd0bb`, whose time names the run.
- The alignments, 500 sites under JC, which `notebooks/alisim.py` simulates
  with IQ-TREE AliSim when they are missing, with the IQ-TREE logs and the
  reconstructed trees. They are generated, not shipped.

The study has no driver: the notebook is its only script, and it writes the
alignments into the folder of the shipped trees, against the rule that a
step writes a new run. That is to change when the illumination notebook is
repaired.
