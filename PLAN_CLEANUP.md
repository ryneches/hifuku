# PLAN: Repository Cleanup

Status: ACTIVE. Opened 2026-08-05 after the MAP-Elites + normalized-metric line
merged to main. This plan supersedes `METADYNAMICS_REMOVAL.md`, which becomes
section 3 below.

The repository carries three generations of survey engine. Only the third is
current. Documentation, the CLI, notebooks, and plan files still point at the
first two. This plan removes the dead generations, retargets the surviving
surface (docs, CLI, notebooks) at the current engine, and files historically
meaningful artifacts in an untracked attic.

Do the work on one branch off main, one section per commit, with the full test
suite green between sections. Never delete on main directly.

---

## 0. Principle: the untracked attic

Some removed code and documents have reference value even after they leave the
build. Git history already preserves them, but spelunking history is slow. Keep
a convenience copy instead.

- Create an untracked folder `attic/` at the repo root. Add `attic/` to
  `.gitignore`.
- Add `attic/MANIFEST.md`. One row per filed item. Record, very briefly: what
  the thing is, when and why it was created, and when and why it was removed.
- File a thing in the attic when it has historical or reference value (a
  completed plan, a whole engine's source, a design note). Delete outright when
  it is pure rubble with no reference value (a stray editor swap file).
- The attic is a local aid, not a backup. The authoritative record of a removed
  file is still git history.

Manifest row format:

```
- <path in attic> | <one line: what it is> | created <when/why> | removed <when/why>
```

---

## 1. Survey summary (graphify, 2026-08-05)

Graph: 3015 nodes, 6779 edges, 172 communities over 200 files. Outputs in
`graphify-out/` (untracked). The graph separates the codebase into three engine
generations plus shared foundations.

Shared foundations (KEEP): `taxa`, `tree_io`, `nj`, `alignment`, `substitution`,
`moves`, `pruning`, `constants`, and the `metric/` package.

Generation 1, 1D field metadynamics (DEAD): `field`, `embedding`, `reweighting`,
`metadynamics`, `convergence`, `diagnostics`, `gpu_metadynamics`, `anchor_tree`.
Reached only through `field.py` and the CLI `run` command.

Generation 2, 2D metadynamics surface (SUPERSEDED, still wired to the CLI and
docs): `surface`, `gpu_surface`, `kernel_particle`, `interest`, `modes`,
`convergence2d`, `analysis2d` (partly). This is the engine `METADYNAMICS_REMOVAL.md`
describes.

Generation 3, elite archive / MAP-Elites (CURRENT): `archive`, `gpu_walk`,
`gpu_archive`, `anchor_triangle`, `metric/`. Scaffolding-clean. Has no CLI
command yet.

God nodes confirm the split: `KernelParticleSurface` (80 edges) and `run_chains`
(60 edges) are generation-2 and generation-1 hubs still bridging many
communities, which is why removal touches wide surface area.

---

## 2. Remove the 1D field metadynamics engine (generation 1)

This engine has no path from the current engine. It is reachable only from
`field.py` and the CLI `run` command.

Modules to remove: `field.py`, `embedding.py`, `reweighting.py`,
`metadynamics.py`, `convergence.py`, `diagnostics.py`, `gpu_metadynamics.py`.

Verify-then-decide (shared dependencies):
- `anchor_tree.py` is imported by `chain_tree.py` (used by the current archive
  engine) as well as by `field.py` and `gpu_metadynamics.py`. Confirm whether
  `chain_tree` still calls into `anchor_tree`. If yes, keep `anchor_tree`; if the
  import is stale, remove it.
- `gpu_metadynamics.py` is imported by `__init__.py` and by `gpu_surface.py`
  (generation 2) for `_recompute_p_mat_device`. `gpu_walk.py` already vendored
  its own copy of that primitive, so the archive engine does not need it.
  `gpu_surface` leaves in section 3, so after that, only `__init__.py` keeps
  `gpu_metadynamics` alive; drop that import.
- `gpu_pruning.py` has no importer anywhere. Confirm and remove it as an orphan.

Also remove: the CLI `run` subcommand (`_cmd_run` and its parser), the
`field_explorer.py` notebook, and every test that targets these modules
(`test_convergence.py`, the generation-1 parts of `test_gpu_metadynamics.py`,
and any `test_field`/`test_embedding`/`test_reweighting`/`test_metadynamics`).

File in the attic: the removed generation-1 source, because it is the reference
implementation of the well-tempered-metadynamics-on-trees idea.

Gate: full suite green after removal.

---

## 3. Remove the 2D metadynamics surface engine (generation 2)

Folds in `METADYNAMICS_REMOVAL.md`. The elite-archive survey replaces this
engine. It is still wired to the CLI and to the docs, so removal is coupled with
sections 4 and 5.

Modules to remove: `surface.py`, `gpu_surface.py`, `kernel_particle.py`,
`interest.py`, `modes.py`, `convergence2d.py`. Check `analysis2d.py`: keep the
parts the archive engine uses (elevation/rendering) and drop the parts that only
serve the metadynamics surface.

Undo the normalized-metric wiring that was added to this engine for chart
consistency (recorded in `METADYNAMICS_REMOVAL.md`):
- `gpu_surface.py`: the `metric_w/metric_c_ref/metric_r_ref` parameters, the
  `shared_counts_device`/`normalized_s_sq_device` calls at the four `s_i^2`
  sites, the root-merged `A_c` change, and the metric import.
- `surface.py`: the metric-scalar extraction and the scalars at both kstep
  launches, and the `_run_probe`/`_run_surface_cpu` switch to `triangle.tree_metric`.

Keep the shared device helpers `shared_counts_device`, `normalized_s_sq_device`,
`ref_contains_device` in `metric/device.py`; the archive engine uses them.

Also remove: the CLI `surface`, `inspect-surface`, and `postprocess`
subcommands; the `surface_demo.py` and `surface_demo_v2.py` notebooks; the
generation-2 tests (`test_gpu_surface.py`, `test_surface.py`,
`test_save_surface.py`, `test_map_sanity.py`, `test_convergence2d`), and the
generation-2 smoke-test path in `test_smoke_realdata.py`.

File in the attic: the removed generation-2 source and `METADYNAMICS_REMOVAL.md`.

Gate: full suite green after removal.

---

## 4. Retarget the CLI at the current engine  (DONE, D-075)

Done: the `survey` and `inspect` commands and the survey HDF5 format are built
(see PLAN_SURVEY_IO.md and D-075).  The old-engine commands were already removed
in sections 2 and 3.

The CLI exposes only the two removed engines. The archive engine has no command.

- Add an `archive` (or renamed `survey`) subcommand that drives
  `run_archive`/`run_archive_gpu` and writes the archive output, mirroring the
  chart setup already in `_cmd_surface` (NJ anchors -> `AnchorTriangle.from_anchors`).
- Remove `_cmd_run`, `_cmd_surface`, `_cmd_inspect_surface`, `_cmd_postprocess`
  and their parsers as sections 2 and 3 remove their engines.
- Keep and adapt `_cmd_inspect` if the archive output reuses the HDF5 inspection.

Gate: the new command runs end to end on the synthetic dataset; full suite green.

---

## 5. Documentation cleanup

The docs describe the old engines and reference deleted symbols. After sections
2 and 3, the docs build will break on missing `mkdocstrings` targets.

- Remove the API doc pages for deleted modules: `docs/api/{field,embedding,
  metadynamics,reweighting,interest,modes,kernel_particle,gpu_pruning,
  convergence,surface,...}.md`. Add pages for the current engine
  (`archive`, `gpu_walk`, `anchor_triangle`, `metric`) if the API docs are kept.
- Fix `mkdocs.yml` nav: it still lists the deprecated 1D-field pages
  (`Embedding`, `Metadynamics`, `Field Assembly`) and the generation-2 pages.
- Fix `docs/theory/index.md`: its `mkdocstrings` links point at
  `hifuku.embedding.*`, `hifuku.metadynamics.BiasGrid`, `hifuku.field.run_field`,
  `hifuku.reweighting.*`. Repoint or remove.
- Fix `docs/api/index.md` and `docs/index.md`: both document the old field/2D
  pipeline and omit the archive engine.
- Decide on `hifuku_visualization_design_digest.md`: a stray root-level design
  note that diverges from the shipped single-triplet three-anchor pipeline.
  Attic it if it still informs future visualization work, else delete.

Gate: the docs build (`mkdocs build`) succeeds with no missing references.

---

## 6. Plans and status documents

- `PLAN_2D_CV.md` (Phase 7, complete), `PLAN_CARTOGRAPHY.md` (Phase 8, complete),
  and `PLAN_UNROOTED.md` (complete): attic them. They are the design record of
  finished phases.
- `PLAN_MAP_ELITES.md`: mark the survey portion complete; keep only if open
  follow-on work remains, else attic.
- `PLAN_CLEANUP.md` (this file): attic it when the cleanup finishes.
- Keep the living ledgers `CHECKPOINT.md`, `DECISIONS.md`, `CHANGELOG.md`,
  `CONSTRAINTS.md`, and `CLAUDE.md`. Add a decision-log entry recording the
  three-generation removal.
- Review the other root docs (`SCALEABLE_SPEC.md`, `PREP_README.md`,
  `VALIDATION.md`, `PROVENANCE.md`, `HIFUKU_AGENT_PROMPT.md`, `README.md`) for
  references to the removed engines; update or attic each.

---

## 7. Tangent and out-of-scope files

- `NUMBA_BUG_REPORT.md` and `numba_cuda_max_min_regression.py`: an upstream numba
  regression (two-arg max/min under `@cuda.jit`, numba issue 10753), unrelated to
  the project. File the report upstream, then move both to the attic.
- `.env.lock.swp`: a stray editor swap file. Delete outright (no reference value).
- `graphify-out/`: already gitignored; leave as is.

---

## 8. Scaffolding sweep of the surviving code

The current-engine modules checked clean (no phase or step IDs, no "replacing X"
comments). After sections 2 and 3 remove the old engines, sweep the code that
remains for any lingering construction scaffolding in comments, docstrings, and
filenames, per the `CLAUDE.md` naming rule. Fix any found.

---

## 9. Notebooks

- `field_explorer.py`: remove with generation 1 (section 2).
- `surface_demo.py`, `surface_demo_v2.py`: remove with generation 2 (section 3).
- `alisim_chart.py`: update the old `validate_anchors` call to
  `AnchorTriangle.from_anchors`; keep (it demos the current chart).
- `elites.py`: current; already on the new API.
- `hifuku_validation.py` vs `hifuku_validation_v2.py`: confirm v1 is superseded
  by v2; attic v1.
- `phylome205_batch.py`: confirm which engine it drives; update or attic.

---

## 10. Sequencing

1. Section 0: create the attic and `.gitignore` entry.
2. Section 2: remove generation 1. Gate: green suite.
3. Section 3: remove generation 2. Gate: green suite.
4. Section 4: retarget the CLI. Gate: new command runs; green suite.
5. Section 5: docs. Gate: docs build succeeds.
6. Sections 6, 7, 9: plans, tangents, notebooks.
7. Section 8: scaffolding sweep of survivors. Gate: green suite.
8. Merge to main with a merge commit; record the removal in `DECISIONS.md`.
