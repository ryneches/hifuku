# real_smoke — provenance

- `example.phy` — 17 taxa × 1998 bp nucleotide alignment.
- `example.nex` — companion partition definition (3 charsets, mixed HKY/GTR+G).

Source: the example dataset bundled with the IQ-TREE 2 distribution
(`iqtree/iqtree2`, `example/`). It is included here as a **real-data smoke test**
(real gaps, ambiguity codes, and site-pattern structure that simulated data may not
stress). It is not a ground-truth fixture — there is no known "true" tree.

Citation (real data → cite, per project rules): attribute to the IQ-TREE 2
distribution, key `minh2020iqtree2` in `references/refs.bib`.

The partition file makes this also usable as a stand-in for the
shared-taxon / multi-locus case: the three charsets are three "genes" over the same
17 taxa.
