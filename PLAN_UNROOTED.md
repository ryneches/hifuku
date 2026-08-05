# PLAN: unrooted tree metric

## Problem

Hifuku stores each tree as a rooted binary tree (`2n - 1` nodes) but the root
carries no meaning: there is no outgroup and no monophyly input, so the trees are
unrooted. The metric does not respect this. `split_embedding.py` identifies a
split by the FNV-64 hash of the leaf set of the clade below a node, so:

- A clade and its complement, which are the same unrooted split, get different
  keys. Robinson-Foulds counts a single NNI on the root edge as 2 clade changes
  instead of 1 split change, and CBS matches clades, not splits.
- The virtual root sits on an internal edge and splits its length `a + b` into
  two edges. `A` counts `a^2 + b^2` instead of `(a + b)^2`, which under-weights
  the root-adjacent edge.

Both make the distance root-dependent: `CBS(t, reroot(t)) != 0`, which breaks the
identity-of-indiscernibles axiom. The module docstring rationalizes this as "all
chains share the same virtual root," but the NJ anchor trees each carry their own
root, so anchor and chain clades are compared across mismatched rootings. The
error therefore reaches the anchor triangle and the whole chart.

## Fix (approach A): bipartition hashing + root-edge merge

Key a split by its bipartition, not its clade, and merge the root edge:

1. Replace the FNV-of-set hash with an XOR hash: `clade_xor = XOR` of a per-leaf
   64-bit value over the leaves below a node. The split key is
   `canonical(clade_xor, full_xor ^ clade_xor)`, where `full_xor` is the XOR over
   all leaves. A clade and its complement then share a key. This is O(1) from
   `clade_xor`, and `clade_xor` is incremental (`parent = left ^ right`), which
   suits the device path.
2. Merge each tree's two root-child edges into one split of length `a + b`. Every
   other split maps to one edge, so only the root-adjacent split needs the merge.
   `A`, `B`, `C` then range over unrooted splits.

Both facets are required. Fixing only the hash leaves the length term
root-dependent.

## Refactor: a metric bundle

The metric is spread across two files and mixed with chart geometry. Gather it
into one package so later work has a single, contained surface:

    src/hifuku/metric/
        __init__.py       TreeMetric protocol, CBSMetric, public exports
        splits.py         bipartition identity: split_key (host), SplitRef,
                          build_split_ref, init_ref_len_by_node, host lookup
        branch_score.py   CBS/generalized scalars: A, B, C, shared/RF,
                          cv_from_scalars, the distance-and-quality helper
        device.py         device split key and the incremental update helpers
                          (update_A/B/scale/nni) used by the walk kernel

`anchor_triangle.py` keeps only the chart geometry (embed, triangle quality,
validate, barycentric, gdop) and imports `TreeMetric` and `CBSMetric` from the
bundle. `split_embedding.py` is retired into the bundle.

## Phases (each ends on a green gate)

0. **Make the bug concrete.** Add a reroot utility and a root-invariance gate:
   two rootings of one unrooted tree must give distance 0 and RF 0. The gate is
   `xfail(strict)` until phase 2, then flips to a plain pass. Add a SymPy check of
   the unrooted `A/B/C` and the root-edge merge.
1. **Bundle move, no behavior change.** Create `metric/`, move the code in, leave
   the clade hashing as is. Full suite stays green. This isolates the refactor
   from the fix.
2. **Host fix.** XOR bipartition key and the root-edge merge in `metric/splits.py`
   and `metric/branch_score.py`. The invariance gate flips to pass. RF is 2 for
   one NNI. CPU suite green.
3. **Device fix and parity.** Mirror the bipartition key and the root-edge
   maintenance in `metric/device.py` and the move kernels. Restore CPU/GPU parity.
   `compute-sanitizer` clean.
4. **Re-baseline.** Recompute the anchor triangle, the chart, and every test that
   encodes a distance. Then rebase the parked generalized-CBS (`alpha^2 * RF`)
   work onto the corrected split layer.

## Risks

- Every distance value changes, so anchor geometry, the chart, committed survey
  artifacts, and distance-bearing tests all shift (phase 4).
- XOR hashing has a small collision probability; per-leaf values must mix well.
- The device root-edge merge complicates the incremental `A`/`B` at the root; it
  is the hardest step (phase 3).
