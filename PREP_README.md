# Hifuku — project preparation

This bundle is the *setup* layer for the Hifuku project. Do these steps on the DGX
Spark, then hand `HIFUKU_AGENT_PROMPT.md` to the coding agent.

## Contents

- `HIFUKU_AGENT_PROMPT.md` — the build prompt for the coding agent.
- `build_refs.sh` — generates `references/refs.bib` from the Crossref REST API
  (BibTeX content negotiation). Self-validating: it exits non-zero and lists any DOI
  Crossref could not resolve.
- `make_test_data.sh` — generates ground-truth fixtures with IQ-TREE AliSim and
  records reference log-likelihoods on the true trees.
- `datasets/real_smoke/` — a real alignment already fetched (IQ-TREE bundled example),
  with provenance/citation note.

## Order of operations

1. **Create the repo skeleton** and move this bundle in:
   ```
   hifuku/
     HIFUKU_AGENT_PROMPT.md
     build_refs.sh  make_test_data.sh
     references/    prior_art/    datasets/real_smoke/
   ```
2. **Generate `env.lock` from the verified system state** (you said the CUDA / Python /
   numba-cuda stack is already tested). Make it read-only; the agent treats it as
   sacred.
3. **Build the bibliography:** `HIFUKU_CROSSREF_MAILTO=you@uji.example ./build_refs.sh`
   Fix any DOIs it reports as UNRESOLVED (the two metadynamics-method entries are
   marked VERIFY) and re-run until clean.
4. **Build fixtures:** `IQTREE=iqtree2 ./make_test_data.sh datasets`
   (needs an aarch64 IQ-TREE ≥ 2.2.0 on PATH; build from source if no Arm release).
5. **Stage prior art** under `prior_art/` and **index it with graphify** (see below).
6. **Hand the agent `HIFUKU_AGENT_PROMPT.md`.**

## Prior art to stage (read-only, pin commits)

| dir | repo | license | role |
|-----|------|---------|------|
| `iqtree2/`    | iqtree/iqtree2        | GPLv2-or-later | model parameterization blueprint |
| `libpll-2/`   | xflouris/libpll-2     | **AGPLv3**     | pruning concepts — **reference only, never copy** |
| `beagle-lib/` | beagle-dev/beagle-lib | **MIT**        | GPU kernel structure — code may be adapted w/ notice |
| `torchtree/`  | 4ment/torchtree       | GPLv3          | readable Python likelihood; correctness cross-check |
| `plumed2/`    | plumed/plumed2        | LGPLv3         | well-tempered metadynamics + reweighting |
| `dendropy/`   | jeetsukumaran/DendroPy| BSD-3          | tree I/O, restriction, patristic distances |

Pin each to a specific tag/commit and record it (e.g. `prior_art/PINNED.md`). Strip
build artifacts before indexing so graphify sees source. The agent must query these
via graphify only — never grep or whole-file reads.

## Licensing verdict (you asked me to sanity-check GPLv3)

**GPLv3 is correct**, with one caveat you flagged correctly to watch:

- IQ-TREE 2 is GPL **v2-or-later**, so it is usable under GPLv3. torchtree is GPLv3,
  PLUMED is LGPLv3 — all GPL-compatible. beagle-lib (MIT) and DendroPy (BSD) are
  permissive and freely combinable.
- **`libpll-2` is AGPLv3** — the one genuine wrinkle. AGPL and GPLv3 *can* be combined,
  but incorporating actual AGPL code would drag the project to AGPLv3 (with its
  network-use clause). Since the plan is to **reimplement** the likelihood from the
  algorithm (Felsenstein 1981 — math, not copyrightable) and merely *read* libpll as a
  reference, GPLv3 holds. The rule baked into the agent prompt: concepts from libpll,
  never code; if you must borrow real code expression, take it from MIT-licensed
  beagle-lib and keep the notice.
- I am not a lawyer; this is engineering guidance, not legal advice.

## A few things to confirm on the box

- numba-cuda actually JITs and runs for the GB10's sm_12x compute capability under your
  locked toolchain (the agent's Phase 0 proves this, but verify once yourself first —
  it is the single biggest project risk).
- An aarch64 IQ-TREE build exists/compiles, since both `make_test_data.sh` and the
  agent's Phase 2 validation depend on it.
