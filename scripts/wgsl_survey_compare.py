"""Compare CPU, CUDA and WGSL surveys of one budget.

Each engine runs a survey of gene A on the chart of the three synthetic genes,
with the default move mix, one seed and one budget.  The script reports the
measures the notebooks read: the niches filled, the best log-likelihood, the
elite range, the landscape rows, the proposals and improvements of the move
tally, and the mean time per checkpoint.

With slides and scales in the mix, the device engines draw one generator
stream but part at the first slide or scale, whose lengths agree only within
their bounds; the host engine draws from another generator.  So the surveys
are compared by these measures, not tree by tree.  ``tests/test_wgsl_survey.py``
compares a survey without length moves tree by tree.

Usage
-----
    python scripts/wgsl_survey_compare.py
    python scripts/wgsl_survey_compare.py --budget 20000 --cell 0.02 --seeds 0 1 2

Reading the result
------------------
A CUDA checkpoint time is device time; a CPU or WGSL time is host time, which
holds the WGSL engine's submission and wait.  Engines that are not present are
left out.
"""
from __future__ import annotations

import argparse
import pathlib
import time
import warnings

import numpy as np

from hifuku.alignment import load_alignment
from hifuku.anchor_triangle import AnchorTriangle
from hifuku.backend import RunContext
from hifuku.constants import MOVE_COUNTERS
from hifuku.driver import run_survey
from hifuku.nj import nj_tree
from hifuku.params import ArchiveParams
from hifuku.substitution import jc69
from hifuku.taxa import TaxonTable

_SYNTH = pathlib.Path(__file__).resolve().parents[1] / "datasets" / "synthetic_2d"


def _context():
    tt = TaxonTable()
    alns = {g: load_alignment(str(_SYNTH / f"gene{g}.fasta"), tt) for g in "ABC"}
    r1, r2, r3 = (nj_tree(alns[g], tt) for g in "ABC")
    return RunContext(anchors=(r1, r2, r3), alignment=alns["A"], model=jc69(),
                      start_trees=[r1], triangle=AnchorTriangle.from_anchors(r1, r2, r3),
                      taxon_table=tt)


def _engines():
    from hifuku.cpu_backend import CpuBackend
    engines = {"cpu": CpuBackend}
    try:
        from numba import cuda
        if cuda.is_available():
            from hifuku.gpu_backend import CudaBackend
            engines["cuda"] = CudaBackend
    except Exception:  # noqa: BLE001 - no CUDA of any kind
        pass
    try:
        from hifuku.wgsl.backend import WgslBackend
        from hifuku.wgsl.device import default_device
        default_device()
        engines["wgsl"] = WgslBackend
    except Exception:  # noqa: BLE001 - no WebGPU device
        pass
    return engines


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--budget", type=int, default=8192)
    parser.add_argument("--cell", type=float, default=0.02)
    parser.add_argument("--walkers", type=int, default=64)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    args = parser.parse_args()

    ctx = _context()
    proposals = MOVE_COUNTERS.index("proposals")
    improved = MOVE_COUNTERS.index("improved")
    print(f"# gene A, synthetic chart; budget {args.budget}, cell {args.cell}, "
          f"{args.walkers} walkers x {args.steps} steps")
    print(f"{'engine':>6} {'seed':>4} {'niches':>7} {'best':>11} {'range':>8} "
          f"{'rows':>5} {'proposals':>10} {'improved':>9} {'s/checkpoint':>13}")
    for name, make in _engines().items():
        for seed in args.seeds:
            params = ArchiveParams(cell=args.cell, n_iters=args.budget, seed=seed,
                                   n_walkers=args.walkers, walk_steps=args.steps,
                                   checkpoint_every=args.walkers * args.steps * 4,
                                   logl_margin=30.0, force_full_run=True)
            start = time.perf_counter()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                result = run_survey(make(), ctx, params, monitor=False)
            elapsed = time.perf_counter() - start
            arch = result.archive
            fits = np.array([arch.elites[k].logL for k in arch.keys])
            tally = (result.moves.sum(axis=(0, 1)) if result.moves is not None
                     else np.zeros(len(MOVE_COUNTERS), np.int64))
            seconds = (np.mean(result.checkpoint_seconds) if result.checkpoint_seconds
                       else elapsed)
            print(f"{name:>6} {seed:4d} {arch.n_filled:7d} {fits.max():11.3f} "
                  f"{fits.max() - fits.min():8.3f} {len(result.landscape):5d} "
                  f"{int(tally[proposals]):10d} {int(tally[improved]):9d} "
                  f"{seconds:13.4f}")


if __name__ == "__main__":
    main()
