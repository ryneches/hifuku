# Hifuku — Checkpoint

phase: 0 — Scaffolding & day-zero GPU proof (COMPLETE)

done:
  - ac8ef1d  Phase 0 initial commit: scaffold, CONSTRAINTS.md, DECISIONS.md,
             README.md, pyproject.toml, src/hifuku/__init__.py,
             src/hifuku/_cuda_probe.py, tests/test_phase0.py, all datasets,
             references/refs.bib, scripts/
  - Confirmed: GB10 sm_121 (Blackwell sm_12x), numba.cuda.is_available()==True
  - Confirmed: hatch-vcs __version__ == "0.0.1" after reinstall post-tag
  - Confirmed: prior_art/ graphify-indexed per-repo; query syntax verified (D-002)
  - Confirmed: refs.bib clean (20 keys, no UNRESOLVED)
  - 6/6 tests pass (test_phase0.py)

pending:
  Phase 1 — Data model, I/O, global namespace
  1. Global taxon table; per-alignment local↔global index map + presence mask
  2. Alignment loader (FASTA/PHYLIP) → integer-encoded site patterns with weights
  3. Tree I/O via DendroPy: read/write Newick, prune, enforce unrooted/binary
  4. Tests: minimal_4taxon, polytomy, real_smoke round-trips; restriction
     correctness; pattern-collapse correctness; mask correctness
  5. Commit + tag v0.1.0; verify __version__

next_action: Begin Phase 1, step 1 — define TaxonNamespace and AlignmentIndex
             (src/hifuku/taxa.py). Read CONSTRAINTS.md and this file first, then
             query prior_art/DendroPy for the TaxonNamespace API before implementing
             the global taxon table.

invariants_touched:
  D-001: repo root is /home/russell/Projects/hifuku/
  D-002: graphify query: cd prior_art/{name}/ && graphify query "<question>"
  D-003: numba.cuda is the GPU backend
  D-004: float32 partials + host float64 accumulation
  D-005: prior_art/ excluded from git

known_issues: none

last_tag: v0.0.1  (commit ac8ef1d)
