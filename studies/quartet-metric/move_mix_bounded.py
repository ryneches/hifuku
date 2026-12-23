"""Refine/mix/explore in chart units, and bounded static move mixes that reach a target.

refine  : the move ends in its start cell
mix     : it leaves the cell, and its chart displacement is below D
explore : its chart displacement is D or more
Displacement is the Chebyshev norm of (dl1, dl2) in barycentric units.
"""
import json, itertools, sys, numpy as np
from runs import MOVE_STEPS
o = json.load(open(MOVE_STEPS))
rng = np.random.default_rng(0)
KINDS = ['nni', 'spr', 'slide', 'scale']
BOUNDS = {'nni': (0.10, 0.50), 'spr': (0.05, 0.50), 'slide': (0.20, 0.60), 'scale': (0.05, 0.10)}
DEFAULT = {'nni': .25, 'spr': .10, 'slide': .60, 'scale': .05}
TARGET = np.array([0.6, 0.3, 0.1])
D = float(sys.argv[1]) if len(sys.argv) > 1 else 1/16
H = [1/32, 1/64, 1/128, 1/256]

def classes(dl, h, reps=20):
    off = rng.random((reps, len(dl), 2))
    same = (np.floor(off + dl[None] / h) == 0).all(-1)
    far = np.broadcast_to(np.abs(dl).max(-1)[None] >= D, same.shape)
    return np.array([same.mean(), (~same & ~far).mean(), far.mean()])

step = 0.05
vals = {k: np.round(np.arange(lo, hi + 1e-9, step), 2) for k, (lo, hi) in BOUNDS.items()}
mixes = [dict(zip(KINDS, w)) for w in itertools.product(*(vals[k] for k in KINDS)) if abs(sum(w) - 1) < 1e-9]
print(f"D = 1/{round(1/D)}; bounds {BOUNDS}; {len(mixes)} admissible mixes")
for ch in o['charts']:
    mv = ch['moves']
    print(f"\n## {ch['label']} m={ch['m']}")
    for h in H:
        F = {}
        for k in KINDS:
            dl = np.array([[r['dl1'], r['dl2']] for r in mv if r['kind'] == k])
            F[k] = classes(dl, h) if len(dl) else np.array([1., 0, 0])
        mix = lambda w: sum(w[k] * F[k] for k in KINDS)
        best = min(mixes, key=lambda w: np.abs(mix(w) - TARGET).max())
        t, d = mix(best), mix(DEFAULT)
        per = ' '.join(f"{k}:{F[k][0]:.2f}/{F[k][1]:.2f}/{F[k][2]:.2f}" for k in ('nni', 'spr', 'slide'))
        print(f"  h=1/{round(1/h):<4d} {per}")
        print(f"     default -> {d[0]:.2f}/{d[1]:.2f}/{d[2]:.2f}   best "
              + ' '.join(f"{k} {best[k]:.2f}" for k in KINDS)
              + f" -> {t[0]:.2f}/{t[1]:.2f}/{t[2]:.2f} (max err {np.abs(t - TARGET).max():.2f})")
