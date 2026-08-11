# PLAN_SURVEY_IO.md: survey round-trip, schema v2

Status: design (2026-08-12). Side quest supporting PLAN_ORDINATION.md section 4.

## 1. Why

The current `survey_io` cannot store the ordination collection:

- **It conflates surveyed-gene with anchor.** `save_survey` writes `genes/{i}`
  from `anchors[i]`, assuming the surveyed genes are exactly the three anchors.
  The ordination design surveys genes on charts they are not vertices of.
- **It is single-chart on write** (`n_charts = 1` hardcoded), while the
  collection has four charts.
- **The call is loose:** a dozen keyword arguments in, a structure with private
  attributes out. The pieces of a survey do not travel together.

## 2. What

One multi-chart HDF5 file (schema v2) and one bundled `Survey` object with three
plain, predictable methods. No hidden idempotency: `run` always runs, `save`
always writes, `load` always reads. Idempotency is the caller's job (a notebook
`if path.exists()` idiom). Per-survey batch resume is deferred (see the
`project-survey-batch-resume` memory).

v2 replaces v1 outright: migrate the single caller, drop the v1 reader and writer.

## 3. Object model and API

```python
plan = SurveyPlan(
    sequence_alignments={label: path, ...},          # the input pool
    charts=[ChartSpec(anchors=(a, b, c), genes=[...]), ...],
    model="LG", cell=0.02, n_iters=1_000_000, seed=0, w=0.5,
)

survey = Survey.run(plan)      # build namespace + NJ trees + triangles, run every (chart, gene)
survey.save(path)              # write the v2 file
survey = Survey.load(path)     # read it back, identical content

survey.frame()                 # tidy (gene, chart, i, j, lam1, lam2, logL, z)
survey.cloud()                 # union of elite trees with (gene, chart) provenance
survey.archive(gene, chart)    # one EliteArchive
```

- **`sequence_alignments`** is the pool of inputs, keyed by label. The name is
  deliberately not "markers": inputs are not always marker genes.
- **`ChartSpec.anchors`** are three labels into the pool; **`ChartSpec.genes`** is
  any subset of pool labels, independent of the anchors. This is the decoupling.
- **`Survey.run`** builds one shared `TaxonTable` from all alignments, an NJ tree
  per alignment, an `AnchorTriangle` per chart, then calls `run_archive_gpu` for
  every (chart, gene) pair. It returns the in-memory `Survey`.

## 4. Schema v2 (HDF5)

- root attrs: `schema_version = 2`, `field_type = "survey"`, `created`,
  `description`, and the run defaults `model`, `cell`, `n_iters`, `seed`,
  `metric_w`.
- `namespace/taxa`: the shared leaf labels.
- `sequence_alignments/{i}`: `label`, `nj_newick`, `alignment_path`,
  `alignment_sha256`.
- `charts/{c}`: `anchor_alignment_indices` (3 refs into the pool), `P` (triangle),
  `metric_w/c_ref/r_ref`, `cell`, `origin`, `Q`, and the `dist`/`qual` anchor
  geometry.
- `charts/{c}/surveys/{s}`: `alignment_index` (the surveyed gene, any pool
  member), then `niche_ij`, `logL`, `z`, `tree` (gzip), `history`, and the run
  metadata `converged`, `halt_iter`, `device`, `model`, `n_iters`, `seed`.
- `provenance`: run environment and input SHA-256 table.

## 5. Testing (TDD)

- **Round trip.** Run a tiny two-chart plan (small `n_iters`), save, load, and
  assert the loaded archives, niche keys, `logL`, `z`, and `frame()` match the
  in-memory survey exactly.
- **Decoupling.** A plan where a gene is surveyed on a chart it is not a vertex of
  must save and load with the surveyed gene and the three anchors kept distinct.
- **Multi-chart.** Two charts with different gene subsets load as two `Chart`s
  with the right per-chart genes.
- **v1 removal.** Update the single caller; confirm the suite is green with the v1
  reader and writer gone.

## 6. Scope

- No batch resume, no per-survey hashing, no partial-file merge. Those are a later
  project.
- The library methods have no environment side effects beyond reading the given
  alignments and writing the given path.
