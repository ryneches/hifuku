# Hifuku — Checkpoint

phase: 1 — Data model, I/O, global namespace (COMPLETE)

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
  - tests/test_phase1.py — 56 tests covering TaxonTable, AlignmentIndex,
    tree parsing, polytomy binarisation, Newick round-trip, restriction
    correctness, DNA/AA alignment loading, pattern compression
  - 62/62 tests pass (6 phase0 + 56 phase1)
  - D-006 recorded in DECISIONS.md
  - tag: v0.1.0

pending:
  Phase 2 — CPU likelihood oracle (pruning algorithm)
  1. JC69/GTR rate matrix, eigendecomposition, transition probability matrix
  2. Felsenstein pruning recursion (CPU, numpy) on HifukuTree + Alignment
  3. Per-site log-likelihood accumulation (float64 host)
  4. Tests: known likelihood on small tree, numerics vs reference

next_action: Begin Phase 2 — CPU likelihood oracle. Read CONSTRAINTS.md and
             CHECKPOINT.md first. Query prior_art/torchtree and prior_art/beagle-lib
             for the pruning recursion and Felsenstein algorithm design.

invariants_touched:
  D-006: quarimo array layout as HifukuTree design pattern

known_issues: none

last_tag: v0.1.0
