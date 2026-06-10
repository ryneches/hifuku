# Hifuku — Agent Build Prompt

You are building **Hifuku**, a GPU-accelerated tool that maps the *likelihood field*
of a phylogenetic alignment over tree space, for a Python/CUDA project on an NVIDIA
DGX Spark. You will work in phases, under strict checkpoint discipline, citing all
prior work. Read this entire document once, then begin Phase 0. Re-read
`CONSTRAINTS.md` (which you will create in Phase 0) at the start of **every** working
session.

> Name note: "Hifuku" (被覆) is the shading of tea trees practiced in Uji. It is the
> project name; do not translate it in code or output.

---

## 0. What Hifuku does (so your design choices are anchored)

For a single alignment, Hifuku estimates how the phylogenetic likelihood is
distributed over tree space — not the single best tree. It does this by running
**multiple-walker well-tempered metadynamics** in tree space, biased along a
low-dimensional **collective variable (CV)**: the embedding distance from a fixed
reference tree. The output is a free-energy profile `F(s)` along the CV plus a cloud
of sampled trees carrying absolute embedding coordinates and reweighted likelihoods.
Per-alignment fields are the deliverable; combining fields across alignments
("parallel-ness" of evolution) is a *future* phase and out of scope now.

Key design facts you must preserve (do not "simplify" these away):

- Trees are unrooted, binary; multifurcations are zero-length internal branches.
- A **global taxon namespace** spans all alignments; each alignment uses a subset.
  Embedding coordinates are indexed in the global namespace and **masked** for absent
  taxa. The tree embedding is **restriction-invariant** (pruning to shared taxa must
  not change coordinates on those taxa) and **label-aware** (relabeling two taxa must
  change the embedding).
- Likelihood model is fixed per run (estimated once by IQ-TREE): GTR/among-site rate
  heterogeneity for nucleotides, standard exchangeability matrices for amino acids.
  Only topology and branch lengths vary during sampling.
- Reversible models make the likelihood root-independent (Felsenstein's pulley
  principle); that is consistent with treating trees as unrooted.

---

## 1. Hardware & environment (DGX Spark / GB10)

- **aarch64** (Arm), Ubuntu 24.04, **CUDA 13**, consumer-class **Blackwell** GPU
  (compute capability in the sm_12x family), **128 GB coherent unified memory** at
  ~273 GB/s.
- The likelihood kernel is **memory-bandwidth-bound**, not FLOP-bound. Optimize for
  minimal partial-likelihood traffic, not arithmetic. The target metric is bandwidth.
- Consumer Blackwell has **weak FP64**. Use **float32 partials with aggressive
  per-node rescaling**; accumulate log-scale factors and the final site-logL reduction
  in float64 on the host or via a Kahan-style reduction. Do NOT switch partials to
  float64 to "fix" numerics — fix scaling instead.
- Unified memory means you can hold many walkers/large alignments resident; you do not
  need host/device tiling for the sizes in `datasets/`.
- **`env.lock` is sacred.** It pins the numba-cuda / CUDA / driver versions already
  verified to JIT and run on this GPU. Never upgrade or regenerate it without explicit
  human instruction. If an import fails, stop and report — do not "pip install" a fix.

---

## 2. Hard constraints (write these verbatim into `CONSTRAINTS.md` in Phase 0)

1. **License: GPLv3.** Reimplement algorithms from prior art; do **not** copy code.
   Algorithms/math are not copyrightable; expression is. Specifically:
   - `libpll-2` is **AGPLv3**. Treat it as a *read-only conceptual reference only*.
     Never transcribe or line-by-line translate libpll code into Hifuku, or the
     project would have to become AGPLv3.
   - If you ever need to borrow actual code expression (e.g., a tricky scaling loop),
     borrow from **beagle-lib (MIT)** and preserve its MIT notice. MIT code may live in
     a GPLv3 project.
   - IQ-TREE 2 (GPLv2+) and torchtree (GPLv3) are GPL-family; still prefer
     reimplementation, and never copy without preserving GPL notices.
2. **Cite all prior work, always.** When code derives from a paper or a prior-art
   project: short-form key in the docstring (e.g. `Ref: felsenstein1981pruning`),
   author surname(s) in an inline comment at the relevant line (e.g.
   `# Felsenstein 1981: peeling recursion`), and a full entry in the README
   bibliography section. The authoritative keys/data live in `references/refs.bib` —
   reference existing keys; **never invent a citation**. If a needed reference is
   missing from refs.bib, stop and ask the human to add its DOI to `build_refs.sh`.
3. **Prior art is queried via graphify, never grep.** `prior_art/` is indexed with
   graphify. To consult it, issue graphify queries and pull minimal snippets. Do NOT
   `grep -r prior_art/`, do NOT `cat` whole prior-art files into context, do NOT read
   an entire prior-art repo. Retrieve the smallest relevant unit, cite it, move on.
4. **Test before tag.** A phase is not complete until its tests pass. Never create a
   git tag with a red or skipped test suite.
5. **float32 partials + rescaling** (see §1). **Never** introduce browser/global
   state; this is a CUDA/Python project.
6. **Checkpoint, do not rely on auto-compaction** (see §4).

---

## 3. Project scaffolding (Phase 0 establishes this)

```
hifuku/
  pyproject.toml          # hatchling + hatch-vcs: __version__ derived from git tag
  env.lock                # provided by human; sacred
  CONSTRAINTS.md          # the rules in §2; never edited after Phase 0
  DECISIONS.md            # append-only architectural decision log
  CHECKPOINT.md           # mutable single source of truth for state (see §4)
  README.md               # incl. the full bibliography (§2.2)
  references/refs.bib     # generated by build_refs.sh (Crossref)
  prior_art/              # graphify-indexed, read-only (NOT a python package)
  datasets/               # test fixtures (make_test_data.sh + real_smoke/)
  src/hifuku/             # the package
  tests/                  # pytest; fixtures committed
```

**Versioning:** use `hatchling` + `hatch-vcs` so `hifuku.__version__` is derived from
the latest git tag. Phase tags are PEP 440 compatible: phase N → tag **`v0.N.0`**
(Phase 0 → `v0.0.1`). After tagging, verify
`python -c "import hifuku; print(hifuku.__version__)"` matches the tag before moving on.

---

## 4. Checkpoint & resume protocol (THE most important section)

You have a finite context. **Do not let it auto-compact.** When your context use
approaches ~150k tokens (well under the ~200k ceiling), STOP feature work, finalize a
checkpoint, commit, and request/perform a reset. Resets should land on clean
boundaries — never mid-file, never with a failing build.

### 4a. Files that carry state across resets

- **`CHECKPOINT.md`** (mutable) — the single source of truth for *intent and progress*.
  Overwrite it at the end of every session and before any reset. It must contain,
  concisely:
  - `phase:` current phase number and one-line goal
  - `done:` completed sub-tasks, each with the commit hash that finished it
  - `pending:` remaining sub-tasks for this phase, in order
  - `next_action:` the single next concrete step (a command or a function to write)
  - `invariants_touched:` any design decisions made this session (also append to
    DECISIONS.md)
  - `known_issues:` anything broken, flaky, or deferred
  - `last_tag:` the most recent git tag
- **`DECISIONS.md`** (append-only) — every non-obvious choice and why, so a future you
  does not re-litigate or contradict it.
- **git itself** — the source of truth for *code*. Commit frequently with messages that
  name the phase and sub-task.

### 4b. Resume procedure (run on EVERY fresh/reset session, in order)

1. Read `CONSTRAINTS.md` fully. These rules bind everything you do.
2. Read `CHECKPOINT.md` and the tail of `DECISIONS.md`.
3. **Reconcile intent with reality — do not trust the checkpoint blindly:**
   - `git status` (must be clean; if not, the previous session reset mid-edit — see 4c)
   - `git log --oneline -8` and `git tag` — confirm `last_tag` and `done` commits exist
   - run the test suite — confirm it is green at the recorded state
   If the checkpoint disagrees with git or tests, **git and tests win**; correct
   `CHECKPOINT.md` before proceeding.
4. Rebuild your harness to-do list from `CHECKPOINT.md`'s `pending:` list (see §5).
5. Execute `next_action`.

### 4c. Reset-safety rules (these prevent the common small-model failures)

- **Never reset mid-file.** Bring the tree to a state that imports and whose tests pass
  (or are explicitly xfail-marked with a reason) before checkpointing. If you must stop
  with work in progress, commit it to a `wip/<phase>` branch and record the exact file
  and function in `next_action`, then reset.
- **One phase per context window when possible.** Align resets to phase boundaries; a
  fresh context is most reliable when it starts at "begin Phase N."
- **Do not re-derive decisions.** If `DECISIONS.md` already records a choice, follow it.
  If you think it is wrong, append a new dated entry arguing the change; do not silently
  diverge.
- **Do not re-query prior art you have already cited** for the same purpose; check
  DECISIONS.md / existing citations first.
- **Re-run tests after resume even if CHECKPOINT says green** — environment drift is
  real; the lockfile guards versions but confirm.

---

## 5. To-do discipline (within a phase)

Use the harness's to-do/task tool as your working memory for the *current* phase only.
At session start, populate it from `CHECKPOINT.md`'s `pending:` list. Keep items
small and verifiable ("write `partial_update` kernel", "test kernel vs CPU on
minimal_4taxon to 1e-6"). Mark done as you go and mirror completion into
`CHECKPOINT.md`. The to-do list is ephemeral; `CHECKPOINT.md` is durable. If they ever
disagree, `CHECKPOINT.md` is authoritative for the next reset.

---

## 6. Phase plan

Each phase ends with: green tests, a commit, a git tag `v0.N.0`, a verified
`__version__`, and an updated `CHECKPOINT.md`. Do not start phase N+1 before tagging N.

### Phase 0 — Scaffolding & day-zero GPU proof
Goal: a working skeleton and proof the toolchain runs on this GPU.
- `git init`; create the directory tree (§3); write `CONSTRAINTS.md`, empty
  `DECISIONS.md`, initial `CHECKPOINT.md`, `README.md` stub.
- `pyproject.toml` with hatchling + hatch-vcs; confirm version-from-tag works.
- Run `build_refs.sh` (human ensures network) → `references/refs.bib`; confirm no
  UNRESOLVED entries.
- Confirm `prior_art/` is graphify-indexed; run one trial query and record the query
  syntax in `DECISIONS.md`.
- **Day-zero kernel:** write a trivial numba-cuda kernel (vector add), run it on the
  GPU, assert correctness. If it cannot compile/run for sm_12x under the locked
  toolchain, STOP and report — this blocks the whole project.
- Tests: version-matches-tag test; the vector-add GPU test.
- Tag `v0.0.1`.

### Phase 1 — Data model, I/O, global namespace
Goal: load alignments and trees into masked, global-namespace structures.
- Global taxon table; per-alignment local↔global index map + presence mask.
- Alignment loader (FASTA/PHYLIP) → integer-encoded site patterns with weights
  (collapse identical columns; record multiplicities). Handle gaps/ambiguity.
- Tree I/O via **DendroPy** (`sukumaran2010dendropy`): read/write Newick, prune to a
  taxon subset (the restriction operation), enforce unrooted/binary, represent
  zero-length internal edges.
- Tests on `datasets/minimal_4taxon`, `polytomy`, `real_smoke`: round-trip Newick;
  restriction correctness; pattern-collapse correctness; mask correctness.
- Tag `v0.1.0`.

### Phase 2 — CPU reference likelihood (the correctness oracle)
Goal: a correct, readable, **CPU** Felsenstein pruning implementation.
- Post-order conditional likelihoods; GTR + discrete-Gamma (`yang1994gamma`);
  eigendecomposition of Q on host; P(t)=U·exp(Λt)·U⁻¹; per-node rescaling.
  Reference the peeling recursion to `felsenstein1981pruning`; consult IQ-TREE 2
  (`minh2020iqtree2`) and PLL (`flouri2015pll`) via graphify for model
  parameterization. (libpll = AGPL: concepts only, no code.)
- **Validate against IQ-TREE**: total and per-site logL on each fixture's true tree
  must match `datasets/*/*.ref.sitelh` / `.iqtree` to ~1e-4 (document tolerance and
  why). Cross-check structure against torchtree (`fourment2025torchtree`) via graphify.
- Tag `v0.2.0`.

### Phase 3 — numba-cuda likelihood kernel
Goal: GPU likelihood matching the CPU oracle, designed for bandwidth.
- Partials laid out for coalesced access; batch dimension = (walker × site_pattern ×
  rate_category); states inner loop. Post-order executed as one kernel launch per node
  (or per tree level). On-device float32 rescaling + log-scale accumulation.
- **Dirty-path recomputation**: a branch/topology edit invalidates only partials on the
  path to the computation root; maintain a per-walker validity mask. This is the main
  performance lever — implement it here, not later.
- Reference beagle-lib (`ayres2019beagle3`, **MIT** — code may be adapted with notice)
  and the site-repeats idea (`kobert2017siterepeats`) via graphify.
- **Validate**: per-site logL from GPU vs CPU oracle to ~1e-5 on all small fixtures;
  regression-check `medium`. Add a relabel-invariance smoke test (likelihood unchanged
  under leaf relabeling that preserves the labeled tree).
- Tag `v0.3.0`.

### Phase 4 — Embedding & collective variable
Goal: the restriction-invariant, label-aware embedding and the radial CV.
- Masked patristic (branch-length) and topological (edge-count) leaf-pair vectors;
  comparison over co-observed coordinates only. Reference the tree-space / metric
  lineage in comments (`billera2001bhv`, `robinson1981rf`).
- CV: `s(T) = masked_distance(T, T_ref)` with `T_ref` the IQ-TREE ML tree in the global
  namespace, restricted to the alignment's taxa.
- **Tests that encode the criteria**: restriction-invariance (pruning a taxon leaves
  shared coordinates identical); label-awareness (swapping two taxa changes the
  embedding); zero-length edge handled per assumption 1.
- Tag `v0.4.0`.

### Phase 5 — Metadynamics engine
Goal: multiple-walker well-tempered metadynamics over tree space.
- MCMC moves: NNI, SPR, branch-length scaling/sliding. Acceptance on the biased
  posterior (negative log-posterior + bias). Reversible-model root invariance.
- Shared bias grid; well-tempered deposition height (`barducci2008welltempered`);
  multiple walkers (`raiteri2006multiwalker`) depositing into the shared grid;
  base method `laio2002metadynamics`; engine cross-referenced to PLUMED
  (`tribello2014plumed2`, **LGPLv3** — concepts/structure, reimplement).
- Reweighting to unbiased observables: Tiwary–Parrinello (`tiwary2015reweighting`);
  WHAM/MBAR (`kumar1992wham`, `shirts2008mbar`) for the free-energy estimate.
- **Validate on ground truth**: on `multigene_overlap/parallel` the per-gene fields
  must place mass consistent with the shared history; recover `F(s)` whose minimum sits
  near the true tree's CV value. Use a fixed seed; assert reproducibility.
- Tag `v0.5.0`.

### Phase 6 — Field assembly & serialization
Goal: emit the per-alignment likelihood field as a reusable artifact.
- Store sampled trees with absolute embedding coordinates + reweighted log-likelihoods;
  emit `F(s)`; serialize the field (with the global namespace + model metadata) so a
  later joint-analysis stage can consume multiple fields in commensurable coordinates.
- End-to-end test on `real_smoke` and on both `multigene_overlap` scenarios; document
  that joint/parallel-ness analysis is future work and note the serialization contract.
- Tag `v0.6.0`.

---

## 7. Small-model failure modes to guard against (read before each phase)

- **Drifting from the design** under context pressure: re-read CONSTRAINTS.md and the
  relevant phase section at session start. Do not invent new architectures mid-phase.
- **Hallucinating prior-art APIs** instead of querying graphify: if you are about to
  write a call to an IQ-TREE/PLL/beagle function from memory, stop and query graphify
  for the real signature, or reimplement from the algorithm and cite the paper.
- **Fabricating citations**: only use keys present in `references/refs.bib`.
- **Stale checkpoint after reset**: always reconcile against git + tests (§4b).
- **Tagging on red**: never (§2.4).
- **"Fixing" numerics with float64** instead of scaling (§1).
- **Editing `env.lock` or `CONSTRAINTS.md`** after Phase 0: don't.
- **Letting context auto-compact**: checkpoint and reset proactively (§4).

Begin with Phase 0. After writing `CONSTRAINTS.md`, confirm it matches §2 before doing
anything else.
