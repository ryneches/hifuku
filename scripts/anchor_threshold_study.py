"""The measurements behind B_FRAC_THRESHOLD and SATURATED_PAIR_WARN_FRAC.

Two constants say when a reading should be refused or distrusted. Neither can be
set from the literature, so both are set from data, and this is the measurement.
Run it against a set of alignments to check the values still suit, or to set them
for a different kind of data.

**B_FRAC_THRESHOLD** refuses an anchor pair the metric cannot read. Saturation
there means the metric has lost the power to tell two pairs apart: the distance
has reached its ceiling and further divergence does not move it. Whether a given
B_frac means that is testable, by comparing it against the distance the metric
returns for the same pair. A pair near the floor whose distance sits mid-range
is not saturated, and a floor that refuses it is refusing a distant pair rather
than an unreadable one.

The branch term is 1 - B/sqrt(AC). By the arithmetic-geometric mean inequality
sqrt(AC) <= (A+C)/2, so B/sqrt(AC) >= 2B/(A+C) = B_frac, and B_frac is a lower
bound on the cosine. A pair at B_frac = f therefore has a branch term of at most
1 - f, whatever else is true of it.

**SATURATED_PAIR_WARN_FRAC** says when capped distances stop neighbor joining
from seeing an additive matrix. The four-point condition asks the two largest of
a quartet's three pairing sums to agree. A capped pair carries a constant rather
than a distance, so one cap in a quartet moves a sum off the data, and two caps
in one quartet make two sums agree because the constant equals itself. The
second is what the constant is set from, and the count below shows both: how
often a quartet touching a cap breaks the condition, and how often such a
quartet holds two or more caps and therefore cannot break it.

A high cap rate makes quartets look more additive rather than less, which is the
counterintuitive reading this measurement exists to expose.

Usage
-----
    python scripts/anchor_threshold_study.py

Ref: kuhner1994branch (the branch score and B_frac), saitou1987nj (additivity
and the four-point condition). The algebra behind the warning fraction is in
docs/theory/algebra/saitou1987nj-capped-pair-additivity.py.
"""
from pathlib import Path

import numpy as np

import hifuku.metric  # noqa: F401
from hifuku.alignment import load_alignment
from hifuku.constants import B_FRAC_THRESHOLD, METRIC_W, _SATURATED_DIST
from hifuku.metric.branch_score import BranchScoreMetric, _shared_parts
from hifuku.nj import nj_tree
from hifuku.taxa import TaxonTable

MARKERS = ("pATPase-polinto", "rnapol1", "tf2s", "capsid", "dnapol", "vltf3",
           "primase", "rnapol2")
_M = Path("studies/ncldv-markers/results_alignments/20260807T095843Z")

tt = TaxonTable()
trees = {n: nj_tree(load_alignment(str(_M / f"{n}.faa"), tt), tt)
         for n in MARKERS}
metric = BranchScoreMetric()

rows = []
for i, a in enumerate(MARKERS):
    for b in MARKERS[i + 1:]:
        d, bf = metric(trees[a], trees[b])
        if not np.isfinite(d):
            continue
        A, B, C, rf, n_shared = _shared_parts(trees[a], trees[b])
        cosine = B / np.sqrt(A * C)
        rf_frac = rf / (2.0 * n_shared - 6.0)
        rows.append((f"{a}/{b}", bf, cosine, d, rf_frac, n_shared))

rows.sort(key=lambda r: r[1])
print(f"metric weight w = {METRIC_W}; a pair is rejected below "
      f"B_frac = {B_FRAC_THRESHOLD}")
print()
print(f"{'pair':38s} {'B_frac':>7s} {'cosine':>7s} {'d':>6s} "
      f"{'RF frac':>8s} {'shared':>7s}")
print("-" * 82)
for name, bf, cos, d, rff, ns in rows:
    mark = "  <- rejected" if bf < B_FRAC_THRESHOLD else ""
    print(f"{name:38s} {bf:7.3f} {cos:7.3f} {d:6.3f} {rff:8.3f} "
          f"{ns:7d}{mark}")

bf = np.array([r[1] for r in rows])
d = np.array([r[3] for r in rows])
print()
print(f"  distance range overall          {d.min():.3f} to {d.max():.3f}")
below = d[bf < B_FRAC_THRESHOLD]
above = d[bf >= B_FRAC_THRESHOLD]
if below.size:
    print(f"  distance among rejected pairs   {below.min():.3f} to "
          f"{below.max():.3f}")
print(f"  distance among accepted pairs   {above.min():.3f} to {above.max():.3f}")
print()
print("  A saturated pair would sit at the ceiling d = 1.0 and stay there.")
print("  Spearman rank correlation of B_frac against d: "
      f"{np.corrcoef(np.argsort(np.argsort(bf)), np.argsort(np.argsort(d)))[0, 1]:+.3f}")

# What a capped pair does to additivity, which is what neighbor joining needs.
print()
print(f"Capped sequence distances against the four-point condition "
      f"(cap = {_SATURATED_DIST})")
from hifuku.nj import corrected_distances  # noqa: E402

for name in ("primase", "pATPase-polinto"):
    aln = load_alignment(str(_M / f"{name}.faa"), TaxonTable())
    D, _stats = corrected_distances(aln)
    n = D.shape[0]
    capped = D >= _SATURATED_DIST
    rng = np.random.default_rng(0)
    viol_with, viol_without, seen_with, seen_without = 0, 0, 0, 0
    for _ in range(20000):
        q = rng.choice(n, size=4, replace=False)
        i, j, k, l = q
        sums = sorted([D[i, j] + D[k, l], D[i, k] + D[j, l], D[i, l] + D[j, k]])
        # Additivity asks the two largest of the three sums to be equal.
        rel = (sums[2] - sums[1]) / max(sums[2], 1e-12)
        touched = capped[np.ix_(q, q)].any()
        if touched:
            seen_with += 1
            viol_with += rel > 0.05
        else:
            seen_without += 1
            viol_without += rel > 0.05
    print(f"  {name:20s} quartets touching a capped pair: "
          f"{viol_with}/{seen_with} break additivity by >5%")
    print(f"  {'':20s} quartets touching none:          "
          f"{viol_without}/{seen_without}")
