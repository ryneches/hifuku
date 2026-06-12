# Agent task — build the Hifuku validation notebook

Build a single **marimo** notebook, `notebooks/hifuku_validation.py`, that works through
three method-validation questions about Hifuku, generating its own simulated data with
IQ-TREE's AliSim so the whole thing is one reproducible narrative. Aim for **clarity,
not cleverness**: concise code, concise prose, minimal dependencies, math only where it
earns its place, and just enough of marimo's reactivity to wire config → data → analysis.

You have, in this repo: `references/refs.bib`, the Hifuku source, the docs, and the
prior-art codebases indexed by **graphify**. Use them. Do not grep prior art or dump
whole files — query graphify for the specific symbol or concept and pull the minimum.

---

## Deliverable and acceptance gate

- One file: `notebooks/hifuku_validation.py` (marimo app).
- The AliSim datasets it generates, under `notebooks/data/` (git-ignore the large `.fa`;
  commit the small `.treefile`/`.model`/`MANIFEST` so the narrative is reproducible).
- **Acceptance test (run it yourself before declaring done):**
  ```
  MPLBACKEND=Agg marimo export html notebooks/hifuku_validation.py -o /tmp/v.html
  ```
  Must exit 0 with **no failed cells**. This is non-negotiable; a notebook that doesn't
  execute top-to-bottom is not done. Run it once with the data already generated and
  once from a clean `notebooks/data/` to confirm the bash data-gen cells work.

---

## Four sections

### 0 · Background (prose + the existing small example)
Three short sub-parts:
- **(a) What Hifuku does and why.** It maps the *likelihood field* of one alignment over
  tree space (where mass sits, not the best tree), via multiple-walker well-tempered
  metadynamics along a radial collective variable, to later compare genes' evolution.
  State the load-bearing design choices: restriction-invariant + label-aware embedding,
  topology/branch-length separability, unrooted trees, global taxon namespace, fixed
  model.
- **(b) How it's implemented.** Masked leaf-pair distance vectors (patristic +
  topological blocks) over the global namespace; CV = masked distance to a reference
  tree; Felsenstein pruning for likelihood; metadynamics bias + Tiwary–Parrinello
  reweighting; HDF5 output.
- **(c) How to read results.** Use the **existing `prot.h5`** run as the worked example:
  load it, plot `F(s)`, and explain that it is a *free energy* `F(s) = −ln P(s)`, not a
  likelihood — the minimum is the most probable shell (likelihood × density-of-states),
  not the ML tree; `ΔF` nats ⇒ `e^ΔF`× probability; a single anchor's radial coordinate
  is angularly blind. (On `prot.h5` the well minimum is near `s≈0.55` and the reference
  tree sits ~24 nats up the wall — a good sanity check that your loader/plot are right.)

Cite when you invoke a concept (see "Citations" below): pruning → `felsenstein1981pruning`;
metadynamics → `laio2002metadynamics`, `barducci2008welltempered`; reweighting →
`tiwary2015reweighting`; multiple-walker → `raiteri2006multiwalker`; tree-space geometry →
`billera2001bhv`.

### 1 · Question 1 — Is the embedding distance behaving as designed?
Build a small **independent reference embedder** (masked patristic + topological pairwise
distances, via DendroPy → `sukumaran2010dendropy`) so these tests also cross-check
Hifuku's own embedding (query graphify for Hifuku's embedding function and assert the two
agree on a shared tree). Then four checks:
- **Restriction-invariance** — prune a taxon, assert shared-pair coordinates unchanged.
  Expect ~1e-16. This is the criterion-1 guarantee; a nonzero result is a bug.
- **Label injectivity** — relabeling moves the vector; distinct labeled topologies don't
  collide.
- **Separability + monotonicity** — a topology-only sweep (embedding distance vs
  Robinson–Foulds, `robinson1981rf`) and a branch-length-only sweep (scale branches,
  topology fixed): the topological block must stay ~0 under pure length change while the
  patristic block grows.
- **Metric character** — measure the triangle-inequality violation rate (the masked
  distance is not a true metric; quantify the correction you'll owe before any GP/MDS).

**AliSim data for Q1:** one tiny nucleotide alignment (6–8 taxa, `GTR+G`) so you can also
optionally enumerate all topologies (`(2n−5)!!`; 6 taxa = 105) and bin exact likelihoods
as ground truth.

### 2 · Question 2 — Is the embedding fit for purpose?
- **CV sufficiency (anisotropy)** — within-shell `logL` spread vs `s` (computable from
  `prot.h5`). Constant-on-shells ⇒ the radial CV suffices; growing spread ⇒ add an axis.
- **Embedding–likelihood alignment** — do trees close in the embedding have similar
  `logL`? (k-NN |Δ logL| vs neighbour distance; want a positive, roughly Lipschitz
  relation — the precondition for the CV to be a usable coordinate.)
- **Decisive test: parallel vs non-parallel genes** — the inter-gene separation must be
  computed from the **full embedding** between the two genes' sample clouds (the
  pushforward estimator), **never the scalar `s`**. Parallel ⇒ small separation,
  non-parallel ⇒ large. If the method can't separate cases constructed to differ, stop.

**AliSim data for Q2:** a `multigene_overlap` set in a global namespace `T01..T15`:
geneA on `T01..T10`, geneB on `T06..T15` (shared `T06..T10`); a **parallel** scenario
(both genes simulated on the same global tree, restricted) and a **non-parallel** one
(geneB on a different topology). Adapt the AliSim invocations from the repo's
`make_test_data.sh`. Cite the simulator → `lytrong2022alisim`, IQ-TREE →
`minh2020iqtree2`.

### 3 · Question 3 — Can it measure joint likelihoods across genes, *and do so in practice*?
Two halves: capability, then practicality.
- **Effective dimension (run this first)** — PCA scree + TwoNN intrinsic dimension on the
  sample embeddings. On `prot.h5` this is ~5 inside a 21-dim ambient. The curse of
  dimensionality is governed by *this* number, not the ambient: if it stays low, reach is
  far less fatal than the ambient suggests, and a landmark frame of ~(eff-dim + 1) anchors
  captures it.
- **Radial dilution** — nearest-neighbour spacing within shells vs `s`. (Tree space is
  bounded, so on tiny systems this saturates rather than exploding.)
- **Angular blindness** — show two trees at near-equal `s` from the anchor can be far
  apart in the full embedding ⇒ the radial `s` is for exploration only; the joint metric
  needs full-embedding distances or a multi-anchor frame.
- **Multi-anchor frame** — maxmin landmarks → distance-to-anchors coordinate; PCoA on the
  landmark matrix, reporting negative eigenvalues (the non-metricity → pseudo-Euclidean;
  note Cailliez/Lingoes shift). Frame fixes *comparison*, not *reach*.
- **Practicality** — a small **size ladder** (e.g. 10 / 25 / 50 / 100 taxa via AliSim):
  measure and plot wall-clock per likelihood evaluation and effective dimension vs size,
  so the reader can see how cost and the reach problem scale. Keep runs short; this is a
  trend, not a benchmark.

**AliSim data for Q3:** the size ladder above, plus optionally a planted two-mode set
(two equal-radius, different-direction high-likelihood topologies) for a reach probe.

---

## Data generation — bash inside marimo, reproducible

marimo has no `!` shell magic, so make each "bash invocation" a small Python cell that
shells out and shows the command + result:
```python
@app.cell
def _(mo, subprocess, Path):
    cmd = ["iqtree2", "--alisim", str(out), "-t", str(tree), "-m", MODEL,
           "--length", "1000", "-seed", "1", "-af", "fasta", "--out-format", "fasta", "-redo"]
    done = Path(str(out) + ".fa").exists()
    log = "cached" if done else subprocess.run(cmd, capture_output=True, text=True).stderr[-400:]
    mo.md(f"```\n{' '.join(cmd)}\n```\n{log}")
    return
```
Rules: fixed seeds; **idempotent** (skip if output exists) so re-running the notebook is
cheap; every dataset writes a one-line provenance into `notebooks/data/MANIFEST`; compute
reference log-likelihoods on true trees with `-te <tree> -blfix -wsl` (verify these flags
against the installed IQ-TREE `--help`). Reference IQ-TREE/AliSim with citations.

---

## marimo mechanics — read this, it's where small models break

- A cell is a function; cells share state by **variable name**; **every non-underscore
  global must be defined in exactly one cell.** Do not re-`return` a variable you only
  consumed.
- **Underscore-prefix every cell-local name, including loop and unpacking targets.**
  `for _ in range(n): _i, _j = ...` — a bare `i, j = ...` leaks to the graph and collides
  across cells. This is the single most common failure; check for it before exporting.
- A cell renders its **last expression**. Put `mo.md(...)` last for prose; for a figure,
  end the cell with the figure object (or a tiny separate display cell holding just
  `fig`). Set `MPLBACKEND=Agg`-safe code; don't call `plt.show()`.
- Keep reactivity simple: a config cell at top (paths, seeds), then data, then analysis.
  At most one or two `mo.ui` controls if they genuinely help (e.g. shell count); "clear,
  not fancy" means resist adding widgets.

## DendroPy / numpy practical notes (verified)

- Random trees: `treesim.pure_kingman_tree(taxon_namespace=tns, rng=random.Random(seed))`
  — DendroPy wants a stdlib `random.Random`, **not** a numpy Generator (it calls
  `.expovariate`).
- Restriction: `tree.retain_taxa_with_labels(labels, suppress_unifurcations=True)`.
- Patristic matrix: `tree.phylogenetic_distance_matrix().patristic_distance(a, b)`; for the
  topological block, clone and set every edge length to 1.0 first.
- RF distance: `dendropy.calculate.treecompare.symmetric_difference(t1, t2)` (shared
  namespace). Use `np.nan_to_num` before KD-trees; compare embeddings over co-observed
  (finite) coordinates only.

## `prot.h5` schema (the Background example)

Root attrs: `n_global, n_pairs, n_samples, n_walkers, ref_tree_path, alignment_path, seed`.
Datasets: `samples/{s, embeddings (n×21), logL, weights, accepted, bias}`,
`free_energy/{centers, values}`, `bias_grid/{centers, values}`, `namespace/*`.

## Formatting tables

Use Great Tables (https://posit-dev.github.io/great-tables/) for structuring, formatting
and formatting tables.

---

## Citations — link primary sources from refs.bib

When the prose first invokes a concept, link its primary source as
`[Author Year](https://doi.org/<DOI>)`, taking the DOI from `references/refs.bib`. **Never
invent a DOI**; if a key is missing, stop and ask. Concept → key map: pruning
`felsenstein1981pruning`; GTR/rates `tavare1986gtr`,`yang1994gamma`; IQ-TREE
`minh2020iqtree2`; ModelFinder `kalyaanamoorthy2017modelfinder`; AliSim `lytrong2022alisim`;
likelihood libs `flouri2015pll`,`ayres2019beagle3`,`kobert2017siterepeats`; metadynamics
`laio2002metadynamics`/`barducci2008welltempered`; multiple-walker `raiteri2006multiwalker`;
reweighting `tiwary2015reweighting`; PLUMED `tribello2014plumed2`; tree space
`billera2001bhv`; RF `robinson1981rf`; DendroPy `sukumaran2010dendropy`; WHAM/MBAR
`kumar1992wham`/`shirts2008mbar`; nested sampling `skilling2006nested`; torchtree
cross-check `fourment2025torchtree`.

## Working discipline

Use a to-do list, one item per cell/experiment. Query graphify for Hifuku and prior-art
APIs rather than guessing or grepping. Commit incrementally (notebook + manifest); if the
context grows large, write a one-paragraph progress note and the next step into the commit
message and continue from there. When derived from prior art, cite per the repo's rules
(short key in docstring, author in comment, full entry already in refs.bib). Deps:
`marimo numpy scipy matplotlib h5py dendropy` plus IQ-TREE ≥ 2.2 on PATH.

Treat notebook section as implementation phases. After each section is complete, checkpoint,
commit code, and stop to ask the human to check the results. Reset the to-do list when
resuming.

End state: a notebook that exports cleanly, generates its own AliSim data, answers the
three questions with figures and short cited prose, and reads as a single clear narrative.
