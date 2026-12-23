"""Realized split of the class-targeted rule.

Rule (weights): slide 0.20 and scale 0.05 (refine, by their floors),
nni_refine 0.35, nni_mix 0.30, explore 0.10 as spr_all (A) or as half
nni_explore and half spr_all (B).  Also a calibrated rule (C): the weights
that a linear program picks over these operators for 0.6/0.3/0.1, within
the type bounds.
"""
import json, numpy as np
from scipy.optimize import linprog
import sys
from runs import CLASS_TARGETED, ELITE_EXTENT, MOVE_STEPS
L = json.load(open(sys.argv[1] if len(sys.argv) > 1 else CLASS_TARGETED))
J = json.load(open(ELITE_EXTENT))
G = json.load(open(MOVE_STEPS))
rng = np.random.default_rng(0)
T = np.array([.6, .3, .1])
OPS = ['nni_refine', 'nni_mix', 'nni_explore', 'spr_all', 'slide', 'scale']
TYPE = {'nni_refine': 'nni', 'nni_mix': 'nni', 'nni_explore': 'nni', 'spr_all': 'spr', 'slide': 'slide', 'scale': 'scale'}
BOUNDS = {'nni': (0.10, 0.70), 'spr': (0.05, 0.50), 'slide': (0.20, 0.60), 'scale': (0.05, 0.10)}
RULES = {
    'A': {'slide': .20, 'scale': .05, 'nni_refine': .35, 'nni_mix': .30, 'spr_all': .10},
    'B': {'slide': .20, 'scale': .05, 'nni_refine': .35, 'nni_mix': .30, 'nni_explore': .05, 'spr_all': .05},
}


def profile(dl, h, D, reps=20):
    dl = np.asarray(dl, float).reshape(-1, 2)
    off = rng.random((reps, len(dl), 2))
    same = (np.floor(off + dl[None] / h) == 0).all(-1)
    far = np.broadcast_to(np.abs(dl).max(-1)[None] >= D, same.shape)
    return np.array([same.mean(), (~same & ~far).mean(), far.mean()])


def slides():
    out = {}
    for ch in J['charts']:
        for g, r in ch['genes'].items():
            out[g] = [[x['dl1'], x['dl2']] for x in r['moves'] if x['kind'] == 'slide']
    for c in G['charts']:
        if c['label'].startswith('gtdb m=') and c['m'] in (200, 800):
            out[f"gtdb{c['m']}"] = [[x['dl1'], x['dl2']] for x in c['moves'] if x['kind'] == 'slide']
    return out


def calibrated(P):
    n = len(OPS)
    C = np.array([P[o] for o in OPS])
    A, b = [], []
    for j in range(3):
        A.append(np.r_[C[:, j], -1]); b.append(T[j])
        A.append(np.r_[-C[:, j], -1]); b.append(-T[j])
    for typ, (lo, hi) in BOUNDS.items():
        row = np.r_[[1.0 if TYPE[o] == typ else 0.0 for o in OPS], 0]
        A.append(row); b.append(hi); A.append(-row); b.append(-lo)
    r = linprog(np.r_[np.zeros(n), 1], A_ub=A, b_ub=b, A_eq=[np.r_[np.ones(n), 0]], b_eq=[1], bounds=[(0, None)] * (n + 1))
    return dict(zip(OPS, r.x[:n])), C.T @ r.x[:n]


SL = slides()
labels = []
for r in L:
    if r['label'] not in labels:
        labels.append(r['label'])
print("label            bands(<h,[h,D),>=D)  profiles refine/mix/explore: nni_refine | nni_mix | nni_explore | spr_all")
for lab in labels:
    recs = [r for r in L if r['label'] == lab]
    h, D = recs[0]['h'], recs[0]['D']
    P = {}
    for op in OPS[:4]:
        P[op] = profile([x[:2] for r in recs for x in r['ops'][op]], h, D)
    P['slide'] = profile(SL[lab], h, D) if SL.get(lab) else np.array([1., 0, 0])
    P['scale'] = np.array([1., 0, 0])
    hit = {op: np.mean([x[3] for r in recs for x in r['ops'][op]]) for op in OPS[:3]}
    xs = [x for r in recs for op in OPS[:3] for x in r['ops'][op] if x[2] and x[2] > 0 and max(abs(x[0]), abs(x[1])) > 0]
    lp = np.log([x[2] for x in xs]); la = np.log([max(abs(x[0]), abs(x[1])) for x in xs])
    print(f"{lab:16s} predictor: log-log r = {np.corrcoef(lp, la)[0, 1]:.2f}, sd of log(actual/pred) = {np.std(la - lp):.2f}")
    bc = np.sum([r['band_counts'] for r in recs], 0) / len(recs)
    print(f"{lab:16s} {bc[0]:5.1f}/{bc[1]:5.1f}/{bc[2]:5.1f}   "
          + " | ".join(f"{P[o][0]:.2f}/{P[o][1]:.2f}/{P[o][2]:.2f}" + (f" (in band {hit[o]:.2f})" if o in hit else "") for o in OPS[:4]))
    line = []
    for name, w in RULES.items():
        t = sum(v * P[o] for o, v in w.items())
        line.append(f"{name}: {t[0]:.2f}/{t[1]:.2f}/{t[2]:.2f}")
    w, t = calibrated(P)
    line.append("C: " + ", ".join(f"{o} {v:.2f}" for o, v in w.items() if v > 1e-3) + f" -> {t[0]:.2f}/{t[1]:.2f}/{t[2]:.2f}")
    print("                 " + "   ".join(line))
