# Design: survey CLI and HDF5 schema

Date: 2026-08-06. Implements PLAN_CLEANUP.md section 4.

The elite-archive survey engine (`run_archive`, `run_archive_gpu` -> `EliteArchive`)
has no command-line entry point and no on-disk format. The earlier surface engine
had both; its HDF5 schema (v8) is filed in the attic as reference. This design
gives the survey engine a `survey` command, an `inspect` command, and a fresh
HDF5 schema, with a Python read/write API.

Two priorities guide the design: present the data in a way that communicates the
science (genes, a chart over tree space, per-gene maps of best trees), not the
engineering; and make downstream analysis convenient.

## Scope

- One `survey` run takes exactly three alignments, builds one chart, surveys each
  gene on it, and writes one file. Three genes are the minimum to make a chart.
- The schema is tiered so future work (more than three genes, more than one chart)
  fits without a schema break.
- The file is self-contained: it stores every niche's elite tree, so any elite is
  a real tree that can be exported or re-scored offline.

## The `survey` command

```
hifuku survey  GENE_A.fa  GENE_B.fa  GENE_C.fa  OUTPUT.h5  [options]

  --model {jc69,gtr,lg,wag,auto}   substitution model (default: auto by sequence type)
  --device {cpu,cuda}              default: cuda if available, else cpu
  --w FLOAT                        topology weight in [0, 1] (default 0.0)
  --seed N                         RNG seed (default 0)
  --n-iters N                      survey budget in variations (default ARCHIVE_N_ITERS)
  --logl-margin FLOAT              log-likelihood domain gate in nats (default 100)
  --cell FLOAT                     niche side in barycentric units (default ARCHIVE_CELL)
  --relabel {stems,gene-N}         gene labels (default: file stems)
  --author NAME                    provenance author (default: system username)
  --description TEXT               free-form note about the run (markdown recommended)
```

Exactly three alignments are required; any other count is a clear error (the chart
needs three anchors). Flow:

1. Load the three alignments into one shared `TaxonTable` (the global namespace).
2. Build one `nj_tree` per gene; these are the three anchors r1, r2, r3.
3. `AnchorTriangle.from_anchors(r1, r2, r3, w=--w)`: the chart and its owned metric.
4. Survey each gene's tree space with `run_archive_gpu` (or `run_archive` on
   `--device cpu`) on the shared chart, seeded with that gene's NJ tree.
5. Write the three archives, the chart, the namespace, and provenance to OUTPUT.h5.

## HDF5 schema (`field_type="survey"`, `schema_version=1`)

A fresh schema; the v8 surface schema is not reused. Three tiers keep genes, the
anchor set, and charts independent, so a chart references gene indices and future
files can carry more genes and more charts.

```
/                       schema_version=1, field_type="survey",
                        metric="normalized_branch_score", seed, n_genes, n_charts,
                        created (ISO-8601 UTC), description
/namespace/  taxa       str (n_taxa,)               global taxon labels; index = global id
/genes/{i}/             label, alignment_path, alignment_sha256
             nj_newick  str                          the gene's NJ anchor tree (newick)
/anchor_graph/          anchor_gene_indices (n_anchor,)   [now (3,); future: the global anchor set]
             dist       float64 (n_anchor, n_anchor) pairwise metric distances
             qual       float64 (n_anchor, n_anchor) pairwise B_frac quality
/charts/{c}/            anchor_gene_indices (3,), metric_w, c_ref, r_ref, cell, origin, Q
             P          float64 (3, 2)               anchor positions P1, P2, P3 in the chart plane
   genes/{k}/           gene_index, n_filled, best_logL, converged, halt_iter,
                        device, model, n_iters, seed
             niche_ij   int32   (n_elite, 2)         niche integer coordinates
             logL       float64 (n_elite,)           elite log-likelihood
             z          float64 (n_elite,)           out-of-plane residual
             tree       vlen-str (n_elite,)          elite newick, gzip-compressed
             history    float64 (n_batch, 5)         (iter, n_filled, best_logL, coverage, precision)
/provenance/            author, hostname, os, python_version, numba_version,
                        cuda_version, hifuku_version, git_sha, timestamp, argv
             inputs     str (n_genes, 2)             per-input (path, sha256) manifest
```

Notes:

- The metric (`w`, `c_ref`, `r_ref`) is a chart attribute, because the chart owns
  its metric.
- Now: three genes and one chart, so `/charts/0/genes/{0,1,2}` hold the three
  archives on the shared chart. Future: more `/genes/{i}` and more `/charts/{c}`.
- `description` is a root attribute (a note about the whole survey). `inspect`
  prints it first.
- The per-input SHA-256 lives on `/genes/{i}` as `alignment_sha256` (its scientific
  home) and is consolidated in `/provenance/inputs`.

## Provenance

The `/provenance` group records the run environment for reproducibility:

- `author`: `--author`, else `getpass.getuser()`.
- `hostname`: `socket.gethostname()`.
- `os`: `platform.platform()` (OS, release, architecture).
- `python_version`: `platform.python_version()`.
- `numba_version`: `numba.__version__`.
- `cuda_version`: the numba.cuda runtime version and device name, or `"cpu"` when
  `--device cpu`.
- `hifuku_version`: the package version.
- `git_sha`: repository HEAD, or `"unknown"` outside a checkout.
- `timestamp`: ISO-8601 UTC.
- `argv`: the full command line.
- `inputs`: an (path, sha256) row per input alignment.

## Load API

`load_survey` reconstructs the science objects and hands back the archive's
existing accessors, so analysis code reads in scientific terms.

```python
survey = load_survey("out.h5")           # -> Survey
survey.description                         # the free-form note
survey.provenance                          # dict: author, host, versions, git, date
survey.genes                               # [GeneInfo(label, nj_tree, alignment_path, sha256), ...]
survey.frame()                             # one tidy dataframe across all charts and genes:
                                           #   gene, chart, i, j, lam1, lam2, logL, z
for chart in survey.charts:                # [Chart, ...]
    chart.triangle                         # reconstructed AnchorTriangle (anchors + metric)
    arch = chart.archive("geneA")          # reconstructed EliteArchive
    arch.surface(); arch.points(); arch.frame()
    arch.locate(my_ml_tree)                # place a new tree on the loaded chart
    t = arch.tree_at((i, j))               # parse one elite's newick on demand
```

Reconstruction:

- Rebuild the `TaxonTable` from `/namespace`.
- Rebuild the `AnchorTriangle` from the chart's `P`, `dist`, `qual`, the three NJ
  anchor trees, and the metric `w/c_ref/r_ref`.
- Rebuild one `EliteArchive` per (chart, gene) from `cell`, `origin`, `niche_ij`,
  `logL`, `z`.

The map (niche, logL, z) loads eagerly, so `frame` and `surface` are instant even
at tens of thousands of niches. Elite trees parse lazily from their stored newick
on demand (`tree_at`, or a `trees()` generator), so loading a large survey is fast
and a tree is parsed only when touched. The loaded archive keeps the stored newick
array; an elite's `tree` is materialized on first access, so the elites map carries
`logL` and `z` immediately and a `HifukuTree` only when that niche is touched.

`Survey`, `Chart`, and `GeneInfo` are small read-only containers. The heavy
accessors live on `EliteArchive`, which already exists.

## The `inspect` command

`hifuku inspect OUTPUT.h5` prints a science-first summary:

- the `description` note;
- provenance: author, host, os/python/numba/cuda versions, git SHA, date;
- namespace size (n_taxa);
- per gene: label, alignment path, taxa present, alignment SHA-256;
- per chart: anchor genes, triangle quality Q, metric (w, c_ref, r_ref), anchor
  B_frac pairs;
- per (chart, gene) archive: n_filled, best_logL, converged, halt_iter.

## Module layout

- `src/hifuku/survey_io.py`: `save_survey`, `load_survey`, and the `Survey`,
  `Chart`, `GeneInfo` containers. HDF5 read and write in one module.
- `src/hifuku/cli.py`: the `survey` and `inspect` sub-commands on the existing
  skeleton, plus the shared substitution-model and device resolution helpers.
- `EliteArchive` gains `tree_at` (and a `trees` generator) for lazy tree access.

## Testing

- Round-trip: build a small archive, `save_survey`, `load_survey`, and assert the
  niches, logL, z, and elite trees match, and that the reconstructed
  `AnchorTriangle` and metric are equal.
- Lazy trees: a loaded survey exposes `frame`/`surface` without parsing every
  newick; `tree_at` returns a tree whose log-likelihood matches the stored elite.
- CLI: `survey` on the synthetic three-gene dataset writes a file that `inspect`
  reads and that `load_survey` reconstructs; a non-three alignment count exits with
  a clear error.
- Provenance: the written attributes are present and well-formed.

## Future work (out of scope)

- More than three genes and more than one chart: the tiered schema already
  supports it; the `survey` command and the anchor-graph global frame (MDS) come
  later.
- Deeper `inspect` diagnostics: convergence detail, landscape-structure statistics
  (modality, ruggedness, basin counts), cross-gene chart comparison.
