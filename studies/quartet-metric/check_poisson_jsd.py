import sys
import mpmath as mp
import numpy as np
import evaluate as ev

mp.mp.dps = 30


def exact(x1, x2):
    x1, x2 = mp.mpf(x1), mp.mpf(x2)
    hi = max(x1, x2)
    total = mp.mpf(0)
    for k in range(int(hi + 15 * mp.sqrt(hi) + 40)):
        p = mp.e ** (-x1 + k * mp.log(x1) - mp.loggamma(k + 1)) if x1 > 0 else (1 if k == 0 else 0)
        q = mp.e ** (-x2 + k * mp.log(x2) - mp.loggamma(k + 1)) if x2 > 0 else (1 if k == 0 else 0)
        m = (p + q) / 2
        for v in (p, q):
            if v > 0:
                total += v * mp.log(v / m) / 2
    return float(total / mp.log(2))


worst = 0.0
for x1, x2 in [(0, 0), (0, 2), (0.5, 3), (5, 8), (29, 31), (30, 31), (30, 45), (100, 101),
               (100, 120), (200, 230), (400, 410), (45, 400), (1000, 1010), (2, 2.0001)]:
    a = ev._poisson_jsd_bits(float(x1), float(x2), ev._DELTAS, ev._NORMAL_JSD)
    b = exact(x1, x2)
    worst = max(worst, abs(a - b))
    print(f"{x1:>7} {x2:>7}  kernel {a:.6f}  exact {b:.6f}  diff {a - b:+.2e}")
print("worst", worst)
