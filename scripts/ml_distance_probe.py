"""Compare a maximum-likelihood pairwise distance against the analytic one.

Hifuku builds its neighbor-joining trees from an analytic single-parameter
correction, Jukes-Cantor for DNA and Kimura 1983 for protein. Both read one
number from a pair, the fraction of columns at which the two differ, and both
stop inverting once that fraction passes a threshold the formula fixes. Past it
the pair is capped, and the cap is not a distance.

A likelihood reads more. For two sequences separated by one branch of length t,
reversibility makes the site likelihood pi_x P_xy(t), so

    log L(t) = sum_ij N_ij log P_ij(t)  +  sum_ij N_ij log pi_i,

with N the matrix of weighted counts of ordered residue pairs over the columns
where both sequences carry a residue. The second term does not depend on t, so
the estimate maximizes the first. That reads which residues differ rather than
how many, and a column of conservative substitutions carries different evidence
from a column of unrelated ones.

This script asks whether that buys usable range on a given alignment: how many
pairs the analytic correction caps, how many the likelihood still separates, and
whether the two agree where both can read.

Usage
-----
    python scripts/ml_distance_probe.py ALIGNMENT [--pairs N] [--model lg]

What to be careful of
---------------------
A pair with no overlapping column has nothing to estimate from. Its count matrix
is all zeros, every t scores identically, and an unguarded argmax returns
whichever grid point came first. That reads as a confident short distance and is
the opposite of the truth. Such pairs are excluded here and counted separately,
because mistaking them for rescued pairs turns an absence of data into an
apparent result.

Saturation does not disappear under a likelihood. As t grows P(t) approaches the
stationary frequencies and the curve flattens, so a pair carrying no signal has
its maximum at the end of the grid. Those are reported as at the ceiling rather
than as a distance.

Ref: felsenstein1981 (the pruning likelihood this specializes to two taxa),
kimura1983 and jukes1969 (the analytic corrections it is compared against).
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from hifuku.alignment import load_alignment
from hifuku.constants import _SATURATED_DIST
from hifuku.nj import _AA_AMBIG_CODE, _DNA_UNAMBIG, corrected_distances
from hifuku.substitution import jc69, jtt, lg, wag
from hifuku.taxa import TaxonTable

_MODELS = {"lg": lg, "wag": wag, "jtt": jtt, "jc69": jc69}


def _unambiguous(patterns, seq_type):
    if seq_type == "DNA":
        return np.isin(patterns, list(_DNA_UNAMBIG))
    return patterns < _AA_AMBIG_CODE


def count_matrices(alignment, pairs):
    """``(n_pairs, S*S)`` weighted counts of ordered residue pairs, and overlap.

    A pair with no comparable column gets a row of zeros, which the caller must
    exclude rather than hand to an argmax.
    """
    patterns = alignment.patterns
    weights = alignment.weights.astype(np.float64)
    unambig = _unambiguous(patterns, alignment.seq_type)
    n_states = 4 if alignment.seq_type == "DNA" else 20
    codes = patterns.astype(np.int64)
    if alignment.seq_type == "DNA":
        # 1,2,4,8 -> 0,1,2,3, so a pair indexes a 4x4 matrix.
        lookup = np.full(16, -1, dtype=np.int64)
        for slot, bit in enumerate((1, 2, 4, 8)):
            lookup[bit] = slot
        codes = lookup[np.clip(codes, 0, 15)]

    out = np.zeros((len(pairs), n_states * n_states))
    overlap = np.zeros(len(pairs))
    for k, (i, j) in enumerate(pairs):
        comp = unambig[i] & unambig[j]
        overlap[k] = weights[comp].sum()
        if overlap[k] == 0.0:
            continue
        idx = codes[i][comp] * n_states + codes[j][comp]
        out[k] = np.bincount(idx, weights=weights[comp],
                             minlength=n_states * n_states)
    return out, overlap


def ml_distances(counts, model, t_grid):
    """Grid-maximized branch length per row of ``counts``.

    One matmul scores every pair at every t, which is what makes this usable at
    the scale a distance matrix needs.
    """
    log_p = np.empty((len(t_grid), model.n_states ** 2))
    for g, t in enumerate(t_grid):
        log_p[g] = np.log(np.maximum(model.p_t(float(t)), 1e-300)).ravel()
    best = (counts @ log_p.T).argmax(axis=1)
    return t_grid[best], best == len(t_grid) - 1


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("alignment", type=Path)
    parser.add_argument("--pairs", type=int, default=4000,
                        help="how many taxon pairs to sample")
    parser.add_argument("--model", default="lg", choices=sorted(_MODELS))
    parser.add_argument("--t-max", type=float, default=40.0,
                        help="grid ceiling; a pair reaching it has no signal")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    model = _MODELS[args.model]()
    aln = load_alignment(str(args.alignment), TaxonTable())
    n = aln.patterns.shape[0]
    print(f"{args.alignment.name}: {n} taxa, {aln.patterns.shape[1]} patterns, "
          f"model {args.model}")

    rng = np.random.default_rng(args.seed)
    ii = rng.integers(0, n, args.pairs)
    jj = rng.integers(0, n, args.pairs)
    pairs = [(a, b) for a, b in zip(ii, jj) if a != b]

    t0 = time.perf_counter()
    counts, overlap = count_matrices(aln, pairs)
    t_counts = time.perf_counter() - t0

    t_grid = np.concatenate([np.linspace(0.01, 3.0, 220),
                             np.geomspace(3.0, args.t_max, 120)])
    t0 = time.perf_counter()
    d_ml, at_ceiling = ml_distances(counts, model, t_grid)
    t_solve = time.perf_counter() - t0

    # A pair with no comparable column has nothing to estimate from, so its
    # entry is not a distance under either method.
    has_data = overlap > 0.0
    d_analytic, _stats = corrected_distances(aln)          # once, not per pair
    d_kim = np.array([d_analytic[i, j] for i, j in pairs])
    capped = d_kim >= _SATURATED_DIST

    print(f"\n{len(pairs)} pairs sampled in {t_counts:.2f}s, "
          f"solved in {t_solve:.3f}s")
    print(f"  no comparable column      {(~has_data).mean():6.1%}  "
          f"(no distance is defined for these under either method)")
    print(f"  comparable sites, median  "
          f"{np.median(overlap[has_data]) if has_data.any() else 0:.0f}")

    live = has_data & ~at_ceiling
    print(f"\namong the {has_data.sum()} pairs with data")
    print(f"  analytic correction caps  {capped[has_data].mean():6.1%}")
    print(f"  likelihood at the ceiling {at_ceiling[has_data].mean():6.1%}")

    both = has_data & ~capped & ~at_ceiling
    if both.sum() > 10:
        r = np.corrcoef(d_kim[both], d_ml[both])[0, 1]
        print(f"  where both read, {both.sum()} pairs, correlation {r:.3f}")

    rescued = has_data & capped & ~at_ceiling
    print(f"\n  pairs the correction caps that the likelihood separates: "
          f"{rescued.sum()}")
    if rescued.sum():
        print(f"    their likelihood distances span {d_ml[rescued].min():.2f} "
              f"to {d_ml[rescued].max():.2f}")
    if live.sum():
        print(f"  likelihood range over pairs with data: "
              f"{d_ml[live].min():.2f} to {d_ml[live].max():.2f}")


if __name__ == "__main__":
    main()
