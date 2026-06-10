# Hifuku — Checkpoint

phase: 2 — CPU likelihood oracle (COMPLETE)

done:
  - 353b554  _version.py removed from git tracking (fix hatch-vcs)
  - src/hifuku/taxa.py — TaxonTable (global taxon namespace), AlignmentIndex
    (local↔global mapping, build_mask)
  - src/hifuku/alignment.py — load_alignment: FASTA/PHYLIP → Alignment
    (seq_type, patterns uint8, weights int32, site-pattern compression)
    DNA 4-bit encoding (Ref: ayres2019beagle3); AA 0-based 20-state encoding.
  - src/hifuku/tree_io.py — HifukuTree (quarimo array layout, D-006),
    read_tree, Newick parser (iterative/stack-based, Ref: quarimo),
    Newick writer (explicit-stack, no recursion limit),
    restrict (degree-2 collapse, edge length summation)
  - src/hifuku/substitution.py — JC69 and GTR eigendecomposition (scipy.eigh
    via symmetrisation), EigenDecomp.p_t(t) → float64 transition matrix.
    Rate normalisation (mean rate = 1). Ref: felsenstein1981pruning,
    tavare1986gtr, fourment2025torchtree.
  - src/hifuku/pruning.py — log_likelihood(tree, alignment, model):
    Felsenstein peeling recursion. Traversal: tips 0…n_leaves-1, internals
    n_nodes-2…n_leaves (reversed pre-order = post-order, D-007), root last.
    float32 partials, per-node per-pattern rescaling (Ref: ayres2019beagle3),
    float64 log-scale accumulation.
  - tests/test_phase1.py — 56 tests covering TaxonTable, AlignmentIndex,
    tree parsing, polytomy binarisation, Newick round-trip, restriction
    correctness, DNA/AA alignment loading, pattern compression
  - tests/test_phase2.py — 34 tests: JC69/GTR shape/normalisation/detailed-
    balance, P(t) vs scipy.linalg.expm, tip partial LUT, log_likelihood
    validated against closed-form (2-taxon) and expm reference (3/4-taxon
    balanced and caterpillar), long-branch rescaling, weights, error paths.
  - 96/96 tests pass (6 phase0 + 56 phase1 + 34 phase2)
  - D-006, D-007 recorded in DECISIONS.md
  - tag: v0.1.0  (Phase 1)

pending:
  Phase 3 — numba.cuda GPU likelihood kernel
  1. Port pruning.log_likelihood to a numba.cuda kernel
  2. float32 partials in GPU global memory; float64 host reduction
  3. Per-node rescaling on GPU (D-004, D-007)
  4. Tests: GPU output == CPU oracle to atol 1e-4

next_action: Begin Phase 3 — GPU likelihood kernel. Read CONSTRAINTS.md and
             CHECKPOINT.md first. Query prior_art/beagle-lib for GPU kernel
             buffer layout (calcPartialsPartials, KernelLauncher) and
             prior_art/quarimo for numba.cuda patterns.

invariants_touched:
  D-006: quarimo array layout as HifukuTree design pattern
  D-007: Felsenstein traversal order for quarimo layout

known_issues: none

last_tag: v0.1.0
