"""Per-move refine/mix/explore fractions and the move mixes that reach a target."""
import json, itertools, numpy as np
from runs import MOVE_STEPS
o = json.load(open(MOVE_STEPS))
rng = np.random.default_rng(0)
KINDS = ['nni', 'spr', 'slide', 'scale']
H = [1/16, 1/32, 1/64, 1/128]

def classes(dl, h, reps=20):
    off = rng.random((reps, len(dl), 2))
    cheb = np.abs(np.floor(off + dl[None] / h)).max(-1)
    return np.array([(cheb == 0).mean(), ((cheb >= 1) & (cheb <= 3)).mean(), (cheb > 3).mean()])

TARGET = np.array([0.6, 0.3, 0.1])
grid = [w for w in itertools.product(np.arange(0, 1.0001, 0.05), repeat=3) if sum(w) <= 1.0001]
for ch in o['charts']:
    mv = ch['moves']
    print(f"\n## {ch['label']} m={ch['m']}")
    for h in H:
        F = {}
        for k in KINDS:
            dl = np.array([[r['dl1'], r['dl2']] for r in mv if r['kind'] == k])
            F[k] = classes(dl, h) if len(dl) else np.array([1., 0, 0])
        row = '  '.join(f"{k}:{F[k][0]:.2f}/{F[k][1]:.2f}/{F[k][2]:.2f}" for k in KINDS)
        best = None
        for wn, ws, wl in grid:
            wc = 1 - wn - ws - wl
            tot = wn * F['nni'] + ws * F['spr'] + wl * F['slide'] + wc * F['scale']
            err = np.abs(tot - TARGET).max()
            if best is None or err < best[0]:
                best = (err, (wn, ws, wl, wc), tot)
        e, w, t = best
        print(f"  h=1/{int(1/h):<4d} {row}")
        print(f"           closest mix to {TARGET}: nni {w[0]:.2f} spr {w[1]:.2f} slide {w[2]:.2f} scale {w[3]:.2f}"
              f" -> {t[0]:.2f}/{t[1]:.2f}/{t[2]:.2f} (max err {e:.2f})")
