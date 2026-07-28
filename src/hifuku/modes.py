"""Move-mode controller for the interest-state exploration kernel.

The controller maps a walker interest state to one of four move modes and
supplies the mode proposal and the mode acceptance rule.  The walkers are a
coverage process, so the acceptance rules need not be reversible.

- Basin: low elevation.  Large proposals and more topology moves cover ground,
  with a mild preference for low out-of-plane residual z.
- Ramble: mid elevation.  A tempered acceptance (beta below 1 on the
  log-likelihood term) lets the walker spread across elevation.
- Extremum: high elevation.  Small proposals and standard biased acceptance
  refine a peak.
- Teleport: after a stagnation count, a large scramble resets the walker.

The elevation-quantile thresholds are soft.  The banding coefficient scales how
often the elevation band chooses the mode, so a cold run with no elevation
structure explores freely in Basin mode.
"""

from __future__ import annotations

import enum
import math

from hifuku.constants import (
    INTEREST_LOWZ_WEIGHT,
    INTEREST_STAGNATION_PATIENCE,
    MODE_BASIN_STEP_SCALE,
    MODE_BASIN_TOPO_PROB,
    MODE_BRANCH_SLIDE_FRAC,
    MODE_EXTREMUM_STEP_SCALE,
    MODE_EXTREMUM_TOPO_PROB,
    MODE_QUANTILE_BASIN,
    MODE_QUANTILE_EXTREMUM,
    MODE_RAMBLE_BETA,
    MODE_RAMBLE_TOPO_PROB,
    MODE_TELEPORT_MOVES,
    MODE_TOPO_SPR_FRAC,
)


class Mode(enum.IntEnum):
    BASIN = 0
    RAMBLE = 1
    EXTREMUM = 2
    TELEPORT = 3


# Per-mode (topology-move probability, branch-scale multiplier).
_MODE_PARAMS = {
    Mode.BASIN: (MODE_BASIN_TOPO_PROB, MODE_BASIN_STEP_SCALE),
    Mode.RAMBLE: (MODE_RAMBLE_TOPO_PROB, 1.0),
    Mode.EXTREMUM: (MODE_EXTREMUM_TOPO_PROB, MODE_EXTREMUM_STEP_SCALE),
}


def select_mode(state, bands, rng) -> Mode:
    """Map a walker interest state to a move mode.

    A stagnation count at or above the patience forces Teleport.  Otherwise the
    elevation quantile chooses Basin, Ramble, or Extremum, softened by the band
    coefficient: with probability 1 - coefficient the walker stays in Basin.
    """
    if state.stagnation >= INTEREST_STAGNATION_PATIENCE:
        return Mode.TELEPORT
    if float(rng.random()) >= bands.coefficient:
        return Mode.BASIN
    q = state.elevation_quantile
    if q < MODE_QUANTILE_BASIN:
        return Mode.BASIN
    if q < MODE_QUANTILE_EXTREMUM:
        return Mode.RAMBLE
    return Mode.EXTREMUM


def propose(mode, tree, taxon_table, rng, sigma_slide, scale_width):
    """Propose a move for the mode.  Returns (new_tree, log_hastings_ratio)."""
    from hifuku.moves import (
        branch_scale_move,
        branch_slide_move,
        nni_move,
        spr_move,
    )

    if mode == Mode.TELEPORT:
        return _scramble(tree, taxon_table, rng, spr_move)
    topo_prob, scale_mult = _MODE_PARAMS[mode]
    if float(rng.random()) < topo_prob:
        if float(rng.random()) < MODE_TOPO_SPR_FRAC:
            return spr_move(tree, taxon_table, rng)
        return nni_move(tree, taxon_table, rng)
    if float(rng.random()) < MODE_BRANCH_SLIDE_FRAC:
        return branch_slide_move(tree, taxon_table, rng, sigma=sigma_slide * scale_mult)
    return branch_scale_move(tree, taxon_table, rng, width=scale_width * scale_mult)


def _scramble(tree, taxon_table, rng, spr_move):
    """A large reset: a chain of random topology moves.

    Phase C3 replaces this with a heavy-tailed jump.
    """
    cur = tree
    for _ in range(MODE_TELEPORT_MOVES):
        nxt, lhr = spr_move(cur, taxon_table, rng)
        if nxt is not None and math.isfinite(lhr):
            cur = nxt
    return cur, 0.0


def log_alpha(
    mode, logL_new, logL_curr, V_new, V_curr, z_new, z_curr, log_hr, delta_T
) -> float:
    """The mode acceptance exponent.  Teleport returns +inf (unconditional)."""
    if mode == Mode.TELEPORT:
        return math.inf
    bias = (V_new - V_curr) / delta_T
    if mode == Mode.RAMBLE:
        return MODE_RAMBLE_BETA * (logL_new - logL_curr) - bias + log_hr
    base = (logL_new - logL_curr) - bias + log_hr
    if mode == Mode.BASIN:
        return base - INTEREST_LOWZ_WEIGHT * (z_new - z_curr)
    return base  # EXTREMUM
