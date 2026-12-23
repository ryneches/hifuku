"""Explore threshold measured against the region each gene's elites fill.

W = the larger of the 5-95 percentile ranges of lambda_1 and lambda_2 over the
gene's elites.  D = W / 16.  Explore share of each move type at that D, and the
bounded mix that reaches explore 0.1, then the cell size h (as a fraction of W)
that gives refine 0.6.
"""
import json, itertools, numpy as np
from runs import ELITE_EXTENT
o = json.load(open(ELITE_EXTENT))
KINDS = ['nni', 'spr', 'slide', 'scale']
BOUNDS = {'nni': (0.10, 0.50), 'spr': (0.05, 0.50), 'slide': (0.20, 0.60), 'scale': (0.05, 0.10)}
FRAC = 16
step = 0.05
vals = {k: np.round(np.arange(lo, hi + 1e-9, step), 2) for k, (lo, hi) in BOUNDS.items()}
MIXES = [dict(zip(KINDS, w)) for w in itertools.product(*(vals[k] for k in KINDS)) if abs(sum(w) - 1) < 1e-9]
rng = np.random.default_rng(0)

def refine(dl, h, reps=20):
    off = rng.random((reps, len(dl), 2))
    return (np.floor(off + dl[None] / h) == 0).all(-1).mean()

print(f"{'gene':16s} {'n':>5s} {'W(5-95)':>8s} {'range':>6s} {'D':>7s}  explore NNI/SPR at D  | mix NNI/SPR/slide/scale -> explore | h/W for refine .6")
for ch in o['charts']:
    for g, r in ch['genes'].items():
        lam = np.array(r['lam'])
        W = max(np.percentile(lam[:, j], 95) - np.percentile(lam[:, j], 5) for j in (0, 1))
        rng_full = max(lam[:, j].max() - lam[:, j].min() for j in (0, 1))
        D = W / FRAC
        dl = {k: np.array([[m['dl1'], m['dl2']] for m in r['moves'] if m['kind'] == k]) for k in KINDS}
        E = {k: (np.abs(dl[k]).max(-1) >= D).mean() if len(dl[k]) else 0.0 for k in KINDS}
        best = min(MIXES, key=lambda w: abs(sum(w[k] * E[k] for k in KINDS) - 0.1))
        ex = sum(best[k] * E[k] for k in KINDS)
        # cell side as a fraction of W, searched on powers of two, for refine closest to 0.6
        hs = [W / 2 ** i for i in range(2, 10)]
        R = [sum(best[k] * (refine(dl[k], h) if len(dl[k]) else 1.0) for k in KINDS) for h in hs]
        i = int(np.argmin(np.abs(np.array(R) - 0.6)))
        print(f"{g:16s} {len(lam):5d} {W:8.3f} {rng_full:6.3f} {D:7.4f}  {E['nni']:.2f} / {E['spr']:.2f}"
              f"            | {best['nni']:.2f}/{best['spr']:.2f}/{best['slide']:.2f}/{best['scale']:.2f} -> {ex:.2f}"
              f" | W/{2 ** (i + 2)} (h={hs[i]:.4f}) refine {R[i]:.2f}")
