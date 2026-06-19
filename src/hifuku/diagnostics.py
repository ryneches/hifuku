"""
Structured diagnostic output for Hifuku runs.

Writes to stderr so progress messages do not contaminate stdout pipelines.
ANSI color thresholds encode domain knowledge about acceptable parameter ranges:
  green  = within the expected healthy range
  yellow = marginal; not wrong but worth watching
  red    = outside the acceptable range; likely indicates a problem

Call set_verbose(False) to suppress all output.
"""

import os
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Verbosity

_VERBOSE: bool = True


def set_verbose(v: bool) -> None:
    global _VERBOSE
    _VERBOSE = v


# ---------------------------------------------------------------------------
# ANSI color support

_G = "\033[92m"   # bright green
_Y = "\033[93m"   # bright yellow
_R = "\033[91m"   # bright red
_X = "\033[0m"    # reset


def _detect_color() -> bool:
    if os.environ.get("NO_COLOR"):
        return False
    if os.environ.get("FORCE_COLOR"):
        return True
    try:
        from IPython import get_ipython  # noqa: PLC0415
        if get_ipython() is not None:
            return True
    except ImportError:
        pass
    return hasattr(sys.stderr, "isatty") and bool(sys.stderr.isatty())


_COLOR: bool = _detect_color()


def _green(s: str) -> str:
    return f"{_G}{s}{_X}" if _COLOR else s


def _yellow(s: str) -> str:
    return f"{_Y}{s}{_X}" if _COLOR else s


def _red(s: str) -> str:
    return f"{_R}{s}{_X}" if _COLOR else s


# ---------------------------------------------------------------------------
# Per-metric coloring functions
#
# Each function returns a formatted string with ANSI color applied.
# Thresholds are derived from the well-tempered metadynamics literature and
# empirical experience with the Hifuku run parameters.

def _c_sigma_logL(v: float) -> str:
    """Probe-measured per-step logL standard deviation (nats).

    < 1.0: landscape nearly flat -- probe may underestimate rugosity.
    > 150: very rough -- beta_warmup will likely hit the floor.
    """
    s = f"{v:.1f}"
    if v < 1.0 or v > 150.0:
        return _yellow(s)
    return _green(s)


def _c_beta_warmup(v: float, floor: float) -> str:
    """Derived warmup beta (0-1).

    At the floor: landscape too rough to determine beta analytically.
    At 1.0: landscape flat enough that full-beta warmup is safe.
    0.15-0.85: probe produced a meaningful intermediate beta estimate.
    """
    s = f"{v:.3f}"
    if abs(v - floor) < 1e-6:
        return _yellow(f"{s} [floor]")
    if abs(v - 1.0) < 1e-6:
        return _yellow(f"{s} [flat]")
    if 0.15 <= v <= 0.85:
        return _green(s)
    return _yellow(s)


def _c_n_warmup(n: int, n_rounds: int) -> str:
    """Number of warmup (zero-deposit) rounds derived from the probe.

    0-1: trivially short -- landscape may be flat.
    > n_rounds//5: warmup consuming more than 20% of the run budget.
    > n_rounds//3: warmup dominating the run -- no budget for production.
    """
    s = str(n)
    if n <= 1:
        return _yellow(s)
    if n > n_rounds // 3:
        return _red(s)
    if n > n_rounds // 5:
        return _yellow(s)
    return _green(s)


def _c_std_s(v: float, sigma_G: float) -> str:
    """Standard deviation of chain CV positions across the M walkers.

    < sigma_G: all chains within one deposition kernel width -- tightly clustered.
    sigma_G to 3*sigma_G: some spread but limited exploration.
    > 3*sigma_G: chains well-distributed across CV space.
    """
    s = f"{v:.3f}"
    if v < sigma_G:
        return _red(s)
    if v < 3.0 * sigma_G:
        return _yellow(s)
    return _green(s)


def _c_gamma(gamma: float, gamma_mode: str) -> str:
    """Well-tempered bias factor gamma.

    auto (probe-inferred): always green with [auto] tag.
    manual: green in [5, 500]; yellow outside that range.
    """
    s = f"{gamma:.1f}"
    tag = " [auto]" if gamma_mode == "auto" else ""
    if gamma_mode == "auto":
        return _green(f"{s}{tag}")
    if 5.0 <= gamma <= 500.0:
        return _green(f"{s}{tag}")
    return _yellow(f"{s}{tag}")


def _c_delta_mean_s(v: float) -> str:
    """Signed per-round change in mean chain position (warmup phase).

    Positive: chains drifting outward from the reference -- healthy dispersion.
    Near zero: chains not moving in CV space -- may be stuck.
    Negative: chains contracting toward the reference.
    """
    s = f"{v:+.4f}"
    if v > 1e-4:
        return _green(s)
    if v < -1e-4:
        return _yellow(s)
    return s  # near zero -- neutral, no color


def _c_delta_vmax(dv: float, kT: float) -> str:
    """Change in peak bias (nats) over the last checkpoint window.

    < 0.1*kT: effectively no bias growth -- near-freeze condition.
    < 1.0*kT: slow growth -- may indicate partial freeze or very flat landscape.
    > 1.0*kT: healthy bias accumulation.

    All lights will be yellow/red in early rounds (the engine is just starting).
    """
    s = f"{dv:.2f}" if abs(dv) < 10.0 else f"{dv:.1f}"
    if dv < 0.1 * kT:
        return _red(s)
    if dv < 1.0 * kT:
        return _yellow(s)
    return _green(s)


def _c_acc(v: float) -> str:
    """Aggregate step acceptance rate (fraction 0-1).

    Optimal MH rate for high-dimensional random walks is ~23.4% (Roberts 1997).
    < 10% or > 55%: proposals badly miscalibrated.
    10-15% or 40-55%: marginal; Robbins-Monro adaptor should correct.
    15-40%: within the acceptable band.
    """
    pct = v * 100.0
    s = f"{pct:.0f}%"
    if pct < 10.0 or pct > 55.0:
        return _red(s)
    if pct < 15.0 or pct > 40.0:
        return _yellow(s)
    return _green(s)


# ---------------------------------------------------------------------------
# Internal emit

def _emit(msg: str) -> None:
    if _VERBOSE:
        print(f"[hifuku] {msg}", file=sys.stderr, flush=True)


# ---------------------------------------------------------------------------
# Public phase functions

def log_startup(
    alignment_path: str,
    n_taxa: int,
    n_sites: int,
    n_patterns: int,
    ref_tree_path: str,
    n_leaves: int,
    n_nodes: int,
    gpu_name: str,
    cuda_driver: str,
    M: int,
    K: int,
    n_rounds: "int | str",
    record_mode: str,
) -> None:
    """Emit one-time run description: data, hardware, and parameters."""
    if isinstance(n_rounds, int):
        total_str = f"{M * K * n_rounds:,} steps"
    else:
        total_str = "auto-halt"
    _emit(
        f"Alignment:  {Path(alignment_path).name}"
        f"  ({n_taxa} taxa · {n_sites} sites · {n_patterns} patterns)"
    )
    _emit(
        f"Ref tree:   {Path(ref_tree_path).name}"
        f"  ({n_leaves} leaves · {n_nodes} nodes)"
    )
    _emit(f"GPU:        {gpu_name}  (driver {cuda_driver})")
    _emit(
        f"Run:        M={M}  K={K}  n_rounds={n_rounds}"
        f"  record={record_mode}  ({total_str})"
    )


def log_probe(
    sigma_logL: float,
    delta_s_mean: float,
    beta_warmup: float,
    n_warmup: int,
    n_ramp: int,
    n_rounds: int,
    beta_floor: float,
    gamma_used: float = 5.0,
    delta_T_used: float = 4.0,
    gamma_mode: str = "manual",
) -> None:
    """Emit probe results: landscape rugosity, derived warmup schedule, and inferred gamma."""
    prod = n_rounds - n_warmup - n_ramp
    _emit(
        f"Probe:      σ_logL={_c_sigma_logL(sigma_logL)}"
        f"  δs={delta_s_mean:.4f}"
        f"  →  β_warmup={_c_beta_warmup(beta_warmup, beta_floor)}"
        f"  warmup={_c_n_warmup(n_warmup, n_rounds)}r"
        f"  ramp={n_ramp}r"
        f"  prod={prod}r"
        f"  γ={_c_gamma(gamma_used, gamma_mode)}"
    )


def log_warmup(
    rnd: int,
    n_rounds: int,
    mean_s: float,
    std_s: float,
    delta_mean_s_per_round: float,
    sigma_G: float,
) -> None:
    """Emit warmup-phase checkpoint: chain dispersion in CV space."""
    w = len(str(n_rounds))
    _emit(
        f"Warmup  {rnd:{w}}/{n_rounds}"
        f"  s={mean_s:.3f}±{_c_std_s(std_s, sigma_G)}"
        f"  Δs/r={_c_delta_mean_s(delta_mean_s_per_round)}"
    )


def log_run(
    rnd: int,
    n_rounds: int,
    mean_s: float,
    std_s: float,
    delta_vmax: float,
    acc_rate: float,
    kT: float,
    sigma_G: float,
) -> None:
    """Emit production-phase checkpoint: dispersion, bias growth, acceptance."""
    w = len(str(n_rounds))
    _emit(
        f"Run     {rnd:{w}}/{n_rounds}"
        f"  s={mean_s:.3f}±{_c_std_s(std_s, sigma_G)}"
        f"  ΔV={_c_delta_vmax(delta_vmax, kT)}"
        f"  acc={_c_acc(acc_rate)}"
    )


def log_done(
    n_rounds: int,
    s_min_obs: float,
    s_max_obs: float,
    vmax: float,
) -> None:
    """Emit final run summary."""
    w = len(str(n_rounds))
    _emit(
        f"Done    {n_rounds:{w}}/{n_rounds}"
        f"  s=[{s_min_obs:.3f},{s_max_obs:.3f}]"
        f"  Vmax={vmax:.1f} nat"
    )


def log_convergence_gate(
    round_1indexed: int,
    n_rounds_sched: "int | str",
    gate_stats: dict,
    halt: bool,
) -> None:
    """Emit convergence gate trigger notification.

    Parameters
    ----------
    round_1indexed  : 1-indexed absolute round number where the gate fired.
    n_rounds_sched  : configured n_rounds target (int or 'auto').
    gate_stats      : dict returned by ConvergenceGate.stats().
    halt            : True when the run will halt here (n_rounds='auto').
    """
    df   = gate_stats.get("df_max_final", float("nan"))
    mode = "HALT" if halt else "INFO"
    tag  = _green(f"[GATE {mode}]") if halt else f"[GATE {mode}]"
    _emit(
        f"{tag}  convergence gate at round {round_1indexed}/{n_rounds_sched}"
        f"  ΔF_max={df:.3f} nat"
    )
