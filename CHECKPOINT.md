# Hifuku — Checkpoint

phase: 0 — Scaffolding & day-zero GPU proof (IN PROGRESS)

done:
  - CONSTRAINTS.md written and matches HIFUKU_AGENT_PROMPT.md §2
  - DECISIONS.md created (append-only log)
  - Directory structure created: src/hifuku/, tests/
  - refs.bib verified clean (no UNRESOLVED entries), 20 keys
  - prior_art/ confirmed graphify-indexed (per-repo graphify-out/ dirs)

pending:
  - Write pyproject.toml (hatchling + hatch-vcs)
  - Write src/hifuku/__init__.py
  - Run trial graphify query; record syntax in DECISIONS.md (D-002 drafted, needs live confirmation)
  - Write day-zero numba-cuda vector-add kernel (src/hifuku/_cuda_probe.py)
  - Write tests/test_phase0.py (version test + GPU test)
  - First commit; tag v0.0.1; verify __version__
  - Update CHECKPOINT.md to phase-complete state

next_action: write pyproject.toml

invariants_touched:
  - Repo root confirmed as /home/russell/Projects/hifuku/ (D-001)
  - graphify query syntax recorded (D-002)
  - numba.cuda chosen as GPU backend (D-003)
  - float32 partials + host float64 confirmed (D-004)

known_issues: none

last_tag: none yet
