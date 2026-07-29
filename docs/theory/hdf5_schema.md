# HDF5 Surface Schema (v8)

This note documents the on-disk format of a finished two-dimensional survey. The
method that produces it, the anchor-triangle chart, the elevation from the
measured log-likelihood, the coverage bias, and the map-fidelity gate, is
developed in the [theory overview](index.md#9-the-two-dimensional-chart). Here the
subject is the file: the groups, datasets, and attributes that
[`save_surface`][hifuku.surface.save_surface] writes and
[`load_surface`][hifuku.surface.load_surface] reads.

## Scope of one file

A single file records one survey over a shared taxon namespace. It holds the
three anchor trees and their pairwise geometry, and one set of walker samples and
bias snapshots per gene, grouped under a triplet. The layout is multi-triplet
from the start. The current pipeline always writes one triplet that covers all
three genes, with `gene_indices = [0, 1, 2]`.

The root records the schema version and the field type. A reader must check both.
Files with `field_type="2d"` and `schema_version=8` are read by
[`load_surface`][hifuku.surface.load_surface]. The one-dimensional format
(`field_type="1d"`) is a separate schema read by `load_field`, and the two are
not interchangeable.

## Layout

```
/  attrs: schema_version=8, field_type="2d", metric, seed, n_genes, n_triplets

/namespace/
    taxon_names                         (n_taxa,)  UTF-8, the shared namespace

/genes/{i}/  attrs: gene_label, alignment_path, alignment_sha256
    nj_tree                             scalar UTF-8 Newick, restricted to namespace

/anchor_graph/
    anchor_distances                    (n_genes, n_genes)  pairwise CBS distance
    metric_quality                      (n_genes, n_genes)  pairwise B_frac
    global_positions                    (n_genes, 2)        anchor chart positions
    laman_edges                         (3, 2)              rigid anchor-graph edges

/triplets/{j}/  attrs: gene_indices (3,)
    genes/{k}/samples/
        lambda1, lambda2                (n_samples,)  chart coordinates
        z_residual                      (n_samples,)  out-of-plane residual
        v_now                           (n_samples,)  bias at the sample
        logL                            (n_samples,)  measured elevation
        accepted                        (n_samples,)  MH accept flag
        chain_id                        (n_samples,)  walker index
    genes/{k}/bias_rounds/  attrs: h, n_chains, n_rounds, steps_per_round,
                                    kT, delta_T, seed
        positions                       (n_rounds+1, N_max, 2)  gzip
        weights                         (n_rounds+1, N_max)     gzip
    genes/{k}/convergence/  attrs: converged, halt_round
        interior_trace                  (n_rounds,)  per-round interior Pearson
        footprint_trace                 (n_rounds,)  per-round footprint Jaccard

/provenance/  attrs: library version, host, timestamp, and run metadata
```

## Group-by-group

### Root attributes

`schema_version` is 8 and `field_type` is `"2d"`. `metric` names the tree-distance
metric that produced the anchor distances, currently `"cbs"` for the clade branch
score. `seed` is the master RNG seed. `n_genes` and `n_triplets` size the
`/genes` and `/triplets` groups.

### `/namespace`

`taxon_names` is the shared taxon namespace. Every gene tree, anchor tree, and
sample refers to taxa by their index in this list, so surfaces from different
genes are directly comparable.

### `/genes/{i}`

One group per gene. The attributes record the human-readable label, the source
alignment path, and the SHA-256 of the alignment file for provenance. A gene
whose source file was not available stores an empty SHA-256 string. `nj_tree` is
the neighbor-joining anchor tree, restricted to the shared namespace and
serialized as Newick.

### `/anchor_graph`

The fixed geometry of the chart. `anchor_distances` and `metric_quality` are the
pairwise CBS distances and their B_frac saturation scores. `global_positions`
holds the anchor positions \( P_1, P_2, P_3 \) in the chart plane, stacked
row-wise. `laman_edges` lists the edges of the rigid anchor graph.

### `/triplets/{j}/genes/{k}/samples`

The walker record for one gene. Each dataset is one row per recorded MCMC step.
`lambda1` and `lambda2` are the chart coordinates; `z_residual` is the
out-of-plane residual used offline for the planar-fidelity diagnostic; `v_now` is
the bias value at the sample, used only for reweighting diagnostics; `logL` is the
measured elevation; `accepted` is the Metropolis accept flag; `chain_id` is the
walker index.

### `/triplets/{j}/genes/{k}/bias_rounds`

The stored coverage-mesh snapshots. `positions` and `weights` give the kernel
particle centers and amplitudes at the end of each round, with the round-zero
state included, so the array length is `n_rounds + 1`. The attributes record the
kernel support radius `h` and the run parameters (`n_chains`, `n_rounds`,
`steps_per_round`, `kT`, `delta_T`, `seed`). Both arrays are gzip-compressed.

### `/triplets/{j}/genes/{k}/convergence`

The map-fidelity trace. `interior_trace` and `footprint_trace` are the per-round
count-weighted Pearson and weighted Jaccard values. The attributes record whether
the run converged and the round at which it halted.

### `/provenance`

Run metadata: the library version, the host, the timestamp, and other fields that
identify how the file was produced.

## Reading a file

[`load_surface`][hifuku.surface.load_surface] returns one
[`LikelihoodSurface`][hifuku.surface.LikelihoodSurface] per gene and a metadata
dictionary. The offline analysis functions in `analysis2d` operate on those
objects: [`elevation_map`][hifuku.analysis2d.elevation_map] and
[`z_fidelity_map`][hifuku.analysis2d.z_fidelity_map] draw the map and its
planar-fidelity diagnostic, [`bias_frames`][hifuku.analysis2d.bias_frames]
replays the coverage mesh over rounds, and
[`reweighted_coverage`][hifuku.analysis2d.reweighted_coverage] gives the
bias-removed coverage density. All four read from the datasets above.

The writer and reader are documented on the
[Surface Assembly](../api/surface.md) API page:
[`save_surface`][hifuku.surface.save_surface] and
[`load_surface`][hifuku.surface.load_surface].
