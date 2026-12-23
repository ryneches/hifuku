"""Refine/mix/explore profiles of radius-limited SPR and of NNI by predicted step.

NCLDV: units of each gene's elite extent W (from the elite_extent run);
D = W/16, h = W/32.  GTDB: anchor-triangle units (no elites); D = 1/16, h = 1/64.

An operator menu (SPR at each radius, NNI in quintiles of predicted step,
slide and scale from the elite_extent run) is fitted to the target 0.6/0.3/0.1
by a linear program that minimizes the largest error, with the type bounds of
move_mix_bounded.py.
"""
import json, numpy as np
from scipy.optimize import linprog
from runs import ELITE_EXTENT, MOVE_STEPS, RADIUS_SPR_NNI
K = json.load(open(RADIUS_SPR_NNI))
J = json.load(open(ELITE_EXTENT))
rng = np.random.default_rng(0)
TARGET = np.array([0.6, 0.3, 0.1])
BOUNDS = {'nni': (0.10, 0.50), 'spr': (0.05, 0.50), 'slide': (0.20, 0.60), 'scale': (0.05, 0.10)}
NQ = 5


def profile(dl, h, D, reps=20):
    if len(dl) == 0:
        return np.array([np.nan] * 3)
    off = rng.random((reps, len(dl), 2))
    same = (np.floor(off + dl[None] / h) == 0).all(-1)
    far = np.broadcast_to(np.abs(dl).max(-1)[None] >= D, same.shape)
    return np.array([same.mean(), (~same & ~far).mean(), far.mean()])


def arr(recs):
    return np.array([[r['dl1'], r['dl2']] for r in recs]).reshape(-1, 2)


def menu(recs, slide_dl, h, D):
    ops = {}
    for r in sorted(set(x['radius'] for x in recs if x['kind'] == 'spr')):
        ops[('spr', f"r={r if r < 1000 else 'all'}")] = profile(arr([x for x in recs if x['kind'] == 'spr' and x['radius'] == r]), h, D)
    nn = [x for x in recs if x['kind'] == 'nni']
    pred = np.array([x['pred'] for x in nn])
    edges = np.quantile(pred, np.linspace(0, 1, NQ + 1))
    for q in range(NQ):
        sel = [x for x, p in zip(nn, pred) if edges[q] <= p <= edges[q + 1]]
        ops[('nni', f"q{q + 1}")] = profile(arr(sel), h, D)
    ops[('slide', '')] = profile(slide_dl, h, D) if len(slide_dl) else np.array([1., 0, 0])
    ops[('scale', '')] = np.array([1., 0, 0])
    return ops, nn, pred


def fit(ops):
    keys = list(ops)
    n = len(keys)
    C = np.array([ops[k] for k in keys])          # n x 3
    # variables: w (n), t ; minimize t ; |C^T w - T| <= t
    c = np.r_[np.zeros(n), 1.0]
    A, b = [], []
    for j in range(3):
        A.append(np.r_[C[:, j], -1.0]); b.append(TARGET[j])
        A.append(np.r_[-C[:, j], -1.0]); b.append(-TARGET[j])
    for typ, (lo, hi) in BOUNDS.items():
        row = np.r_[[1.0 if k[0] == typ else 0.0 for k in keys], 0.0]
        A.append(row); b.append(hi)
        A.append(-row); b.append(-lo)
    res = linprog(c, A_ub=A, b_ub=b, A_eq=[np.r_[np.ones(n), 0.0]], b_eq=[1.0],
                  bounds=[(0, None)] * (n + 1))
    w = res.x[:n]
    return {k: w[i] for i, k in enumerate(keys) if w[i] > 1e-3}, C.T @ w


def show(name, recs, slide_dl, h, D):
    ops, nn, pred = menu(recs, slide_dl, h, D)
    act = np.abs(arr(nn)).max(-1)
    ok = act > 0
    r = np.corrcoef(np.log(pred[ok]), np.log(act[ok]))[0, 1]
    print(f"\n## {name}  (h={h:.4f}, D={D:.4f}; log NNI step vs log predicted: r={r:.2f})")
    print("   " + "  ".join(f"{k[0]}{(' ' + k[1]) if k[1] else ''}: {v[0]:.2f}/{v[1]:.2f}/{v[2]:.2f}" for k, v in ops.items() if k[0] in ('spr', 'nni')))
    w, t = fit(ops)
    print("   fit: " + ", ".join(f"{k[0]}{(' ' + k[1]) if k[1] else ''} {v:.2f}" for k, v in w.items())
          + f"  -> {t[0]:.2f}/{t[1]:.2f}/{t[2]:.2f}")


jW = {}
for ch in J['charts']:
    for g, r in ch['genes'].items():
        lam = np.array(r['lam'])
        jW[g] = (max(np.percentile(lam[:, j], 95) - np.percentile(lam[:, j], 5) for j in (0, 1)),
                 arr([x for x in r['moves'] if x['kind'] == 'slide']))
for g, recs in K['ncldv'].items():
    W, sl = jW[g]
    show(f"ncldv {g} W={W:.2f}", recs, sl, W / 32, W / 16)
G = json.load(open(MOVE_STEPS))
gslide = {c['m']: arr([x for x in c['moves'] if x['kind'] == 'slide']) for c in G['charts'] if c['label'].startswith('gtdb')}
for m, recs in K['gtdb'].items():
    show(f"gtdb m={m} (triangle units)", recs, gslide[int(m)], 1 / 64, 1 / 16)
