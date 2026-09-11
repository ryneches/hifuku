#!/usr/bin/env python
"""Measure how far one tree move carries a tree across the chart.

The niche side is set so that one nearest-neighbor interchange covers about one
cell.  That is derived in docs/theory/algebra/kuhner1994-robinson1981-cell-
resonance.py, and this measures whether it holds, by applying moves to each
marker's seed tree and reading where the chart puts the result.

Two quantities per marker and move type.

The step, in units of that marker's own cell.  The derivation targets one for
the interchange and says the branch moves are smaller by about the taxon count.
It says nothing about the prune-regraft.

The fraction of moves the metric cannot see.  The metric compares two trees over
the taxa they share, so an interchange acting on a split that vanishes under
that restriction changes no distance and moves the tree nowhere on the chart.
The move still changes the tree.  Such moves are a direction the chart does not
resolve, so a cell holds a set of trees rather than one, and the more of them a
marker has the more trees each of its cells collapses together.

Both readings are per marker and depend on where its seed tree sits, so this
reports them beside the taxon overlap that drives the second.

Usage:
    scripts/move_step_sizes.py                # every marker, 400 moves each
    scripts/move_step_sizes.py --samples 100  # quicker and coarser
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

#: A displacement below this many cells is read as no displacement.  The chart
#: position is solved numerically, so a move the metric cannot see still returns
#: a coordinate that differs in its last bits.
_STILL = 1e-6


def measure(survey_run, task, samples: int, seed: int = 12345) -> dict:
    """Step sizes and metric-insensitive fractions for one marker."""
    from hifuku.anchor_triangle import resonant_cell
    from hifuku.archive import _set_global_leaf_indices, locate_tree
    from hifuku.moves import nni_move, spr_move

    ctx = survey_run.context(task)
    tree = ctx.start_trees[0]
    cell = float(resonant_cell(ctx.triangle, tree, ctx.taxon_table))
    origin = locate_tree(tree, ctx.taxon_table, ctx.triangle)

    own = set(tree.leaf_labels)
    overlaps = [len(own & set(a.leaf_labels)) / len(own) for a in ctx.anchors]

    record = {"gene": task.gene, "cell": cell, "taxa": len(own),
              "residual": float(origin[2]),
              "overlap_best": max(overlaps), "overlap_worst": min(overlaps)}

    for name, move in (("nni", nni_move), ("spr", spr_move)):
        rng = np.random.default_rng(seed)
        in_plane, out_of_plane = [], []
        for _ in range(samples):
            child, _ = move(tree, ctx.taxon_table, rng)
            if child is None:
                continue
            _set_global_leaf_indices(child, ctx.taxon_table)
            where = locate_tree(child, ctx.taxon_table, ctx.triangle)
            in_plane.append(float(np.hypot(where[0] - origin[0],
                                           where[1] - origin[1])) / cell)
            out_of_plane.append(abs(float(where[2] - origin[2])) / cell)
        steps = np.array(in_plane)
        moved = steps[steps > _STILL]
        record[name] = {
            "n": int(steps.size),
            "insensitive": float((steps <= _STILL).mean()),
            "step_median": float(np.median(moved)) if moved.size else 0.0,
            "step_q1": float(np.percentile(moved, 25)) if moved.size else 0.0,
            "step_q3": float(np.percentile(moved, 75)) if moved.size else 0.0,
            "effective": float(steps.mean()),
            "out_of_plane_median": float(np.median(out_of_plane)),
        }
    return record


def main(argv=None) -> int:
    import move_mix_sweep as sweep

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--samples", type=int, default=400,
                        help="moves of each type to apply (default 400)")
    parser.add_argument("--device", default="cpu",
                        help="engine to build the run on (default cpu; no "
                             "likelihood is evaluated here)")
    parser.add_argument("--out", type=Path,
                        default=sweep.OUT_DIR / "step_sizes.json")
    args = parser.parse_args(argv)

    survey_run = sweep.prepare(device=args.device)
    records = []
    print(f"{'marker':<11s}{'cell':>10s}{'NNI step':>10s}{'blind':>7s}"
          f"{'SPR step':>10s}{'blind':>7s}{'overlap':>9s}")
    for task in survey_run.tasks:
        record = measure(survey_run, task, args.samples)
        records.append(record)
        print(f"{record['gene']:<11s}{record['cell']:10.3e}"
              f"{record['nni']['step_median']:10.2f}"
              f"{record['nni']['insensitive']:7.2f}"
              f"{record['spr']['step_median']:10.1f}"
              f"{record['spr']['insensitive']:7.2f}"
              f"{record['overlap_best']:9.3f}", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(records, indent=1))
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
