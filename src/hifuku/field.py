"""
Likelihood field assembly and HDF5 serialization.

A LikelihoodField is the per-alignment deliverable of a Hifuku run: sampled
trees represented as global-namespace embedding coordinates, their
Tiwary-Parrinello reweighted log-likelihoods, and the estimated free-energy
profile F(s). The HDF5 serialization preserves the global taxon namespace so
that fields from different alignments (genes) can be loaded and compared in
commensurable coordinates.

Commensurability contract
-------------------------
Two LikelihoodField objects are commensurable iff their `taxon_names` lists are
identical (same order, same taxa). Downstream joint analysis must verify this
before mixing embedding coordinates across fields.

Serialization format: HDF5 schema v6
--------------------------------------
/
├── attrs: schema_version=6, M, K, n_rounds, record_mode, warmup_mode, gamma_mode,
│          convergence_triggered, trigger_round,
│          seed, alignment_path, ref_tree_path, n_global, n_pairs, n_samples
├── namespace/
│   ├── taxon_names   (variable-length UTF-8 strings)
│   └── alignment_labels (variable-length UTF-8 strings)
├── samples/
│   ├── s             (n_samples,) float64
│   ├── logL          (n_samples,) float64
│   ├── weights       (n_samples,) float64
│   ├── bias          (n_samples,) float64
│   ├── accepted      (n_samples,) bool
│   ├── chain_id      (n_samples,) int32  [v2+; -1 for CPU runs]
│   ├── embedding_coords  (n_acc, n_pairs) float64    [TREES/FULL; patristic component]
│   ├── embedding_topo    (n_acc, n_pairs) float64    [TREES/FULL; topological component]
│   ├── accepted_trees   (n_acc, n_nodes, 4) float32  [TREES+; cols: parent, lc, rc, edge_len]
│   ├── accepted_indices (n_acc,) int64              [TREES+; step indices of saved trees]
│   ├── leaf_names    (n_leaves,) UTF-8 string        [TREES+; for embedding reconstruction]
│   ├── proposed_trees   (n_total, n_nodes, 4) float32 [FULL; one per step]
│   └── rng_states    (n_total, 2) uint64             [FULL; xorshift128+ state before each step]
├── provenance/       [v2+]
│   ├── created_at    str
│   ├── hostname, username, hifuku_version, python_version,
│   │   cuda_driver_version, gpu_name, platform  str
│   ├── run_notes, run_label, experiment_id  [optional] str
│   └── warmup_probe/ [v3; present only when warmup_mode="adaptive"]
│       └── attrs: sigma_logL, delta_s_mean, beta_warmup, n_warmup, n_ramp
├── free_energy/
│   ├── centers       (n_fe_bins,) float64
│   └── values        (n_fe_bins,) float64
└── bias_grid/
    ├── centers       (n_bias_bins,) float64
    └── values        (n_bias_bins,) float64

Schema v1/v2 files are loaded with backward-compatible defaults for new fields.

- Ref: laio2002metadynamics (original metadynamics algorithm).
- Ref: barducci2008welltempered (well-tempered variant, gamma bias factor).
- Ref: tiwary2015reweighting (Tiwary-Parrinello reweighting).
"""
from __future__ import annotations

import datetime
import getpass
import math
import platform
import socket
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Optional, Union

import h5py
import numpy as np

from hifuku.alignment import load_alignment
from hifuku.constants import (
    DEFAULT_S_MAX, DEFAULT_N_BIAS_BINS, DEFAULT_SIGMA_G, DEFAULT_KBT,
    DEFAULT_GAMMA, DEFAULT_SIGMA_SLIDE, DEFAULT_SCALE_WIDTH, DEFAULT_FE_N_BINS,
)
from hifuku.embedding import embed
from hifuku.metadynamics import BiasGrid, Trajectory
from hifuku.reweighting import free_energy_profile, tiwary_weights
from hifuku.substitution import EigenDecomp
from hifuku.taxa import TaxonTable
from hifuku.tree_io import HifukuTree, read_tree


# ---------------------------------------------------------------------------
# Data container

@dataclass
class LikelihoodField:
    """
    Per-alignment likelihood field: the primary Hifuku output artifact.

    Attributes
    ----------
    taxon_names : list[str]
        Global taxon namespace in registration order.
    alignment_labels : list[str]
        Taxa present in this alignment (subset of taxon_names).
    embedding_coords : np.ndarray or None
        float64 (n_accepted, n_pairs) or None (SCALARS mode).
        Patristic (branch-length) component of the tree embedding for each
        thinned accepted tree; see TreeEmbedding.coords.  Indexed in the
        global taxon-pair namespace with NaN for absent pairs.
    embedding_topo : np.ndarray or None
        float64 (n_accepted, n_pairs) or None (SCALARS mode).
        Topological (edge-count) component of the tree embedding for each
        thinned accepted tree; see TreeEmbedding.topo.  Same shape and NaN
        pattern as embedding_coords.  Together, embedding_coords and
        embedding_topo constitute the complete two-component TreeEmbedding
        for each accepted tree.
    logL : np.ndarray
        float64 (n_samples,). Raw Felsenstein log-likelihoods.
    weights : np.ndarray
        float64 (n_samples,). Tiwary-Parrinello reweighting factors.
    s_history : np.ndarray
        float64 (n_samples,). CV values.
    bias_history : np.ndarray
        float64 (n_samples,). V_bias(s_i) before deposition at step i.
    accepted : np.ndarray
        bool (n_samples,). Whether each step was accepted.
    fe_centers, fe_values : np.ndarray
        Free-energy profile.
    bias_grid_centers, bias_grid_values : np.ndarray
        Final bias grid state.
    alignment_path, ref_tree_path : str
        Provenance paths.
    M : int
        Number of chains (n_walkers for CPU path).
    K : int
        Steps per round (1 for CPU path).
    n_rounds : int
        Number of rounds (n_steps for CPU path).
    seed : int
        Global RNG seed.
    chain_id : np.ndarray or None
        int32 (n_samples,). Which chain produced each sample; -1 for CPU runs.
    schema_version : int
        HDF5 schema version this field was loaded from or written as.
    provenance : dict or None
        Run provenance metadata.
    record_mode : str
        One of SCALARS, TREES, FULL.
    accepted_trees : np.ndarray or None
        float32 (n_accepted, n_nodes, 4). Flat-packed accepted trees, thinned.
        Columns: parent, left_child, right_child, edge_len.  TREES/FULL only.
    accepted_indices : np.ndarray or None
        int64 (n_accepted,). Flat step index (into the n_samples array) of
        each saved tree.  TREES/FULL only.
    leaf_names : list[str] or None
        Leaf node labels (names[0..n_leaves-1]) needed to reconstruct
        tree embeddings via compute_tree_embeddings().  TREES/FULL only.
    proposed_trees : np.ndarray or None
        float32 (n_samples, n_nodes, 4). Proposed tree at every step.
        FULL only; column layout same as accepted_trees.
    rng_states : np.ndarray or None
        uint64 (n_samples, 2). Per-step xorshift128+ RNG state before each
        step. GPU FULL only; CPU path stores zeros.
    """
    taxon_names: list
    alignment_labels: list
    embedding_coords: Optional[np.ndarray]
    embedding_topo: Optional[np.ndarray]
    logL: np.ndarray
    weights: np.ndarray
    s_history: np.ndarray
    bias_history: np.ndarray
    accepted: np.ndarray
    fe_centers: np.ndarray
    fe_values: np.ndarray
    bias_grid_centers: np.ndarray
    bias_grid_values: np.ndarray
    alignment_path: str
    ref_tree_path: str
    M: int
    K: int
    n_rounds: int
    seed: int
    # v2 additions with defaults for backward compatibility
    chain_id: Optional[np.ndarray] = None
    schema_version: int = 2
    provenance: Optional[dict] = None
    record_mode: str = "SCALARS"
    # TREES/FULL extras
    accepted_trees: Optional[np.ndarray] = None
    accepted_indices: Optional[np.ndarray] = None
    leaf_names: Optional[list] = None
    proposed_trees: Optional[np.ndarray] = None
    rng_states: Optional[np.ndarray] = None
    # v3 additions with defaults for backward compatibility
    warmup_mode: str = "none"
    warmup_probe_stats: Optional[dict] = None
    # v4 additions with defaults for backward compatibility
    gamma_mode: str = "manual"
    # v5 additions with defaults for backward compatibility
    convergence_triggered: bool = False
    trigger_round: int = -1

    # Legacy aliases
    @property
    def n_walkers(self) -> int:
        return self.M

    @property
    def n_steps(self) -> int:
        return self.n_rounds

    @property
    def n_global(self) -> int:
        return len(self.taxon_names)

    @property
    def n_pairs(self) -> int:
        n = self.n_global
        return n * (n - 1) // 2

    @property
    def n_samples(self) -> int:
        return len(self.s_history)

    def is_commensurable_with(self, other: "LikelihoodField") -> bool:
        return self.taxon_names == other.taxon_names

    def compute_tree_embeddings(
        self, taxon_table: TaxonTable
    ) -> "tuple[np.ndarray, np.ndarray]":
        """
        Recompute both embedding components from stored accepted_trees.

        Requires record_mode='TREES' or 'FULL'.

        Returns
        -------
        (coords, topo) : each float64 (n_accepted, n_pairs) with NaN for
            absent pairs, matching TreeEmbedding.coords and .topo.
        """
        if self.accepted_trees is None:
            raise RuntimeError(
                "No accepted_trees stored; re-run with record_mode='TREES' or 'FULL'."
            )
        if self.leaf_names is None:
            raise RuntimeError(
                "leaf_names not stored; this field was produced by an older hifuku version."
            )
        return _embeddings_from_flat_trees(
            self.accepted_trees, self.leaf_names, taxon_table
        )


# ---------------------------------------------------------------------------
# Embedding reconstruction helper

def _embeddings_from_flat_trees(
    accepted_trees: np.ndarray,
    leaf_names: list,
    taxon_table: TaxonTable,
) -> "tuple[np.ndarray, np.ndarray]":
    """
    Reconstruct both embedding components from flat-packed tree arrays.

    Parameters
    ----------
    accepted_trees : float32 (n_acc, n_nodes, 4) — parent/lc/rc/edge_len
    leaf_names     : list[str] of length n_leaves
    taxon_table    : global TaxonTable

    Returns
    -------
    (coords, topo) : each float64 (n_acc, n_pairs) with NaN for absent pairs.
        coords — patristic (branch-length) component (TreeEmbedding.coords)
        topo   — topological (edge-count) component  (TreeEmbedding.topo)
    """
    n_acc, n_nodes, _ = accepted_trees.shape
    n_leaves = len(leaf_names)
    n_global = taxon_table.n_taxa
    n_p = n_global * (n_global - 1) // 2
    names_full = list(leaf_names) + [""] * (n_nodes - n_leaves)

    glidx = np.full(n_nodes, -1, dtype=np.int32)
    for i, lbl in enumerate(leaf_names):
        glidx[i] = taxon_table.index_of(lbl)

    coords_out = np.full((n_acc, n_p), np.nan, dtype=np.float64)
    topo_out = np.full((n_acc, n_p), np.nan, dtype=np.float64)
    for i in range(n_acc):
        arr = accepted_trees[i]
        tree = HifukuTree(
            parent=arr[:, 0].astype(np.int32),
            left_child=arr[:, 1].astype(np.int32),
            right_child=arr[:, 2].astype(np.int32),
            edge_len=arr[:, 3].astype(np.float64),
            names=names_full,
            n_nodes=n_nodes,
            n_leaves=n_leaves,
            root=n_nodes - 1,
            global_leaf_indices=glidx.copy(),
        )
        emb = embed(tree, taxon_table)
        coords_out[i] = emb.coords
        topo_out[i] = emb.topo
    return coords_out, topo_out


def _flat_pack_tree(tree: HifukuTree) -> np.ndarray:
    """Pack a HifukuTree into float32 (n_nodes, 4): parent/lc/rc/edge_len."""
    arr = np.empty((tree.n_nodes, 4), dtype=np.float32)
    arr[:, 0] = tree.parent.astype(np.float32)
    arr[:, 1] = tree.left_child.astype(np.float32)
    arr[:, 2] = tree.right_child.astype(np.float32)
    arr[:, 3] = tree.edge_len.astype(np.float32)
    return arr


# ---------------------------------------------------------------------------
# Provenance helpers

def _collect_provenance() -> dict:
    """Collect run-time provenance metadata using stdlib only."""
    try:
        from hifuku._version import __version__ as hifuku_ver
    except Exception:
        hifuku_ver = "unknown"

    cuda_driver = "cpu-only"
    gpu_name = "cpu-only"
    try:
        from numba import cuda
        if cuda.is_available():
            ctx = cuda.current_context()
            gpu_name = ctx.device.name.decode() if isinstance(ctx.device.name, bytes) else str(ctx.device.name)
            cuda_driver = str(cuda.runtime.get_version())
    except Exception:
        pass

    return {
        "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "hostname": socket.gethostname(),
        "username": getpass.getuser(),
        "hifuku_version": hifuku_ver,
        "python_version": sys.version,
        "cuda_driver_version": cuda_driver,
        "gpu_name": gpu_name,
        "platform": platform.platform(),
    }


# ---------------------------------------------------------------------------
# Run

def run_field(
    alignment_path: Union[str, Path],
    ref_tree_path: Union[str, Path],
    model: EigenDecomp,
    *,
    taxon_table: TaxonTable | None = None,
    # Chain / round parameters (new names)
    M: int | None = None,
    K: int = 1,
    n_rounds: int | None = None,
    # Legacy parameter names (CPU path; ignored if M/n_rounds given)
    n_walkers: int = 2,
    n_steps: int = 500,
    seed: int = 0,
    device: Literal["cpu", "cuda"] = "cpu",
    record_mode: Literal["SCALARS", "TREES", "FULL"] = "SCALARS",
    # Bias grid
    s_max: "float | str" = "auto",
    n_bias_bins: int = DEFAULT_N_BIAS_BINS,
    sigma: float = DEFAULT_SIGMA_G,
    w: float = 1.0,
    gamma: "Union[float, str]" = DEFAULT_GAMMA,
    kT: float = DEFAULT_KBT,
    # Move parameters
    move_probs: tuple = (0.35, 0.25, 0.25, 0.15),
    scale_width: float = DEFAULT_SCALE_WIDTH,
    slide_sigma: float = DEFAULT_SIGMA_SLIDE,
    # Output
    fe_n_bins: int = DEFAULT_FE_N_BINS,
    # GPU-path extras
    sigma_G: float | None = None,
    beta: "float | np.ndarray" = 1.0,
    deposit_scale: "float | np.ndarray" = 1.0,
    warmup: str = "none",
) -> LikelihoodField:
    """
    Run well-tempered metadynamics and return a LikelihoodField.

    Parameters
    ----------
    alignment_path : path to a FASTA alignment
    ref_tree_path  : path to the IQ-TREE ML Newick tree (reference for CV)
    model          : EigenDecomp substitution model
    taxon_table    : shared global TaxonTable; created fresh if None
    M              : number of chains (GPU path; aliases n_walkers for CPU)
    K              : steps per round (GPU path only; 1 for CPU path)
    n_rounds       : total rounds (GPU path; aliases n_steps for CPU)
    n_walkers      : legacy alias for M (CPU path default)
    n_steps        : legacy alias for n_rounds (CPU path default)
    seed           : global RNG seed
    device         : 'cpu' (default) or 'cuda'
    record_mode    : 'SCALARS' (default), 'TREES', or 'FULL'
    s_max          : upper CV bound for the bias grid.  'auto' (default)
                     derives it from the warmup exploration range when
                     warmup='adaptive'; required as a float for all other cases
    n_bias_bins    : bias grid resolution
    sigma          : Gaussian deposition width (CPU path)
    sigma_G        : Gaussian deposition width (GPU path; defaults to sigma)
    w              : initial Gaussian height
    gamma          : well-tempered bias factor (>1)
    kT             : temperature in logL units
    sigma_G        : Gaussian deposition width (GPU path; defaults to sigma)
    move_probs     : (NNI, branch_scale, branch_slide, SPR) probability weights
    scale_width    : branch_scale Uniform half-width
    slide_sigma    : branch_slide Normal std
    fe_n_bins      : free-energy histogram resolution

    Returns
    -------
    LikelihoodField with n_samples = M * n_rounds * K samples.
    """
    alignment_path = str(Path(alignment_path).resolve())
    ref_tree_path = str(Path(ref_tree_path).resolve())

    _M = M if M is not None else n_walkers
    _n_rounds = n_rounds if n_rounds is not None else n_steps

    if taxon_table is None:
        taxon_table = TaxonTable()

    ref_tree = read_tree(ref_tree_path, taxon_table)
    aln = load_alignment(alignment_path, taxon_table)

    if aln.seq_type == "DNA" and model.n_states != 4:
        raise ValueError(f"Alignment is DNA but model has {model.n_states} states.")
    if aln.seq_type == "AA" and model.n_states != 20:
        raise ValueError(f"Alignment is protein but model has {model.n_states} states.")

    alignment_labels = list(aln.index.labels)

    _sigma_G = sigma_G if sigma_G is not None else sigma
    # When gamma='auto', delta_T is inferred inside run_chains from the probe;
    # pass DEFAULT_DELTA_T as a probe-phase placeholder (V≈0 during probe so
    # the exact value does not affect acceptance).
    from hifuku.constants import DEFAULT_DELTA_T
    if isinstance(gamma, str) and gamma == "auto":
        _delta_T = DEFAULT_DELTA_T
    else:
        _delta_T = kT * (float(gamma) - 1.0)

    if s_max == "auto" and device != "cuda":
        raise ValueError("s_max='auto' requires device='cuda' with warmup='adaptive'")

    if device == "cuda":
        return _run_field_gpu(
            alignment_path, ref_tree_path, model,
            taxon_table, ref_tree, aln, alignment_labels,
            _M, K, _n_rounds, seed, record_mode,
            s_max, n_bias_bins, _sigma_G, _delta_T, kT,
            scale_width, slide_sigma, fe_n_bins,
            beta, deposit_scale, warmup, gamma,
        )
    else:
        return _run_field_cpu(
            alignment_path, ref_tree_path, model,
            taxon_table, ref_tree, aln, alignment_labels,
            _M, _n_rounds, seed, record_mode,
            s_max, n_bias_bins, sigma, w, gamma, kT,
            move_probs, scale_width, slide_sigma, fe_n_bins,
        )


def _run_field_cpu(
    alignment_path, ref_tree_path, model,
    taxon_table, ref_tree, aln, alignment_labels,
    n_walkers, n_steps, seed, record_mode,
    s_max, n_bias_bins, sigma, w, gamma, kT,
    move_probs, scale_width, slide_sigma, fe_n_bins,
) -> LikelihoodField:
    """CPU-path metadynamics loop (permanent device='cpu' implementation)."""
    from hifuku.moves import (
        branch_scale_move, branch_slide_move, nni_move, spr_move,
    )
    from hifuku.embedding import collective_variable
    from hifuku.pruning import log_likelihood as _cpu_ll

    n_global = taxon_table.n_taxa
    n_pairs = n_global * (n_global - 1) // 2

    thinning_t = 1 if n_global <= 50 else 10

    ref_emb = embed(ref_tree, taxon_table)

    bias = BiasGrid(
        s_min=0.0, s_max=s_max, n_bins=n_bias_bins,
        sigma=sigma, w=w, gamma=gamma, kT=kT,
    )

    _probs = np.asarray(move_probs, dtype=np.float64)
    _probs /= _probs.sum()

    walker_rngs = [
        np.random.default_rng(c)
        for c in np.random.SeedSequence(seed).spawn(n_walkers)
    ]

    walker_trees = [read_tree(ref_tree_path, taxon_table) for _ in range(n_walkers)]
    walker_logLs = [float(_cpu_ll(t, aln, model)) for t in walker_trees]
    walker_ss = [float(collective_variable(t, ref_emb, taxon_table)) for t in walker_trees]

    all_move_fns = [nni_move, branch_scale_move, branch_slide_move, spr_move]

    n_total = n_walkers * n_steps
    logL_arr = np.empty(n_total, dtype=np.float64)
    s_arr = np.empty(n_total, dtype=np.float64)
    bias_arr = np.empty(n_total, dtype=np.float64)
    acc_arr = np.empty(n_total, dtype=bool)
    chain_id_arr = np.full(n_total, -1, dtype=np.int32)

    # TREES/FULL recording buffers
    walker_accept_cnt = [0] * n_walkers
    trees_list: list = []
    indices_list: list = []
    prop_trees_list: list = []   # FULL only
    rng_states_list: list = []   # FULL only (stores zeros; CPU RNG state is opaque)

    leaf_names_out = list(ref_tree.names[:ref_tree.n_leaves])

    dT = bias.delta_T
    idx = 0

    for step_r in range(n_steps):
        bc = bias.centers
        bv = bias.values

        for wi, (tree, logL_curr, s_curr, w_rng) in enumerate(
            zip(walker_trees, walker_logLs, walker_ss, walker_rngs)
        ):
            flat_idx = step_r * n_walkers + wi

            # FULL: capture RNG state before step (NumPy state opaque; store zeros)
            if record_mode == "FULL":
                rng_states_list.append(np.zeros(2, dtype=np.uint64))

            move_idx = int(w_rng.choice(len(all_move_fns), p=_probs))
            move_fn = all_move_fns[move_idx]

            if move_fn is branch_scale_move:
                new_tree, log_hr = move_fn(tree, taxon_table, w_rng, width=scale_width)
            elif move_fn is branch_slide_move:
                new_tree, log_hr = move_fn(tree, taxon_table, w_rng, sigma=slide_sigma)
            else:
                new_tree, log_hr = move_fn(tree, taxon_table, w_rng)

            # FULL: capture proposed tree (before MH decision)
            if record_mode == "FULL":
                proposed = new_tree if new_tree is not None else walker_trees[wi]
                prop_trees_list.append(_flat_pack_tree(proposed))

            accepted = False
            if new_tree is not None and log_hr != -math.inf:
                logL_new = float(_cpu_ll(new_tree, aln, model))
                s_new = float(collective_variable(new_tree, ref_emb, taxon_table))
                V_curr = float(np.interp(s_curr, bc, bv))
                V_new = float(np.interp(s_new, bc, bv))
                log_alpha = (logL_new - logL_curr) - (V_new - V_curr) / dT + log_hr
                if math.log(float(w_rng.random()) + 1e-300) < log_alpha:
                    walker_trees[wi] = new_tree
                    walker_logLs[wi] = logL_new
                    walker_ss[wi] = s_new
                    accepted = True

            logL_arr[idx] = walker_logLs[wi]
            s_arr[idx] = walker_ss[wi]
            bias_arr[idx] = float(np.interp(walker_ss[wi], bc, bv))
            acc_arr[idx] = accepted

            # TREES/FULL: save accepted tree with per-chain thinning
            if record_mode in ("TREES", "FULL") and accepted:
                walker_accept_cnt[wi] += 1
                if walker_accept_cnt[wi] % thinning_t == 0:
                    trees_list.append(_flat_pack_tree(walker_trees[wi]))
                    indices_list.append(flat_idx)

            bias.deposit(walker_ss[wi])
            idx += 1

    combined_traj = Trajectory(
        s_history=s_arr,
        logL_history=logL_arr,
        bias_history=bias_arr,
        accepted=acc_arr,
    )
    wts = tiwary_weights(combined_traj, kT=kT, delta_T=dT)
    fe_centers, fe_values = free_energy_profile(
        combined_traj, bias, n_bins=fe_n_bins, kT=kT, s_min=0.0, s_max=s_max,
    )

    # Assemble TREES/FULL extras
    if record_mode in ("TREES", "FULL") and trees_list:
        accepted_trees = np.stack(trees_list)         # (n_acc, n_nodes, 4)
        accepted_indices = np.array(indices_list, dtype=np.int64)
        emb_coords, emb_topo = _embeddings_from_flat_trees(
            accepted_trees, leaf_names_out, taxon_table
        )
    else:
        accepted_trees = None
        accepted_indices = None
        emb_coords = None
        emb_topo = None

    if record_mode == "FULL":
        proposed_trees = np.stack(prop_trees_list) if prop_trees_list else None
        rng_states = np.stack(rng_states_list) if rng_states_list else None
    else:
        proposed_trees = None
        rng_states = None

    return LikelihoodField(
        taxon_names=taxon_table.labels,
        alignment_labels=alignment_labels,
        embedding_coords=emb_coords,
        embedding_topo=emb_topo,
        logL=logL_arr,
        weights=wts,
        s_history=s_arr,
        bias_history=bias_arr,
        accepted=acc_arr,
        fe_centers=fe_centers,
        fe_values=fe_values,
        bias_grid_centers=bias.centers,
        bias_grid_values=bias.values,
        alignment_path=alignment_path,
        ref_tree_path=ref_tree_path,
        M=n_walkers,
        K=1,
        n_rounds=n_steps,
        seed=seed,
        chain_id=chain_id_arr,
        schema_version=6,
        provenance=_collect_provenance(),
        record_mode=record_mode,
        accepted_trees=accepted_trees,
        accepted_indices=accepted_indices,
        leaf_names=leaf_names_out if record_mode in ("TREES", "FULL") else None,
        proposed_trees=proposed_trees,
        rng_states=rng_states,
    )


def _run_field_gpu(
    alignment_path, ref_tree_path, model,
    taxon_table, ref_tree, aln, alignment_labels,
    M, K, n_rounds, seed, record_mode,
    s_max, n_bias_bins, sigma_G, delta_T, kT,  # s_max may be None
    scale_width, slide_sigma, fe_n_bins,
    beta, deposit_scale, warmup="none", gamma=None,
) -> LikelihoodField:
    """GPU-path metadynamics loop using the three-kernel run_chains()."""
    from hifuku.anchor_tree import AnchorTree
    from hifuku.chain_tree import init_chain_trees
    from hifuku.diagnostics import log_startup
    from hifuku.gpu_metadynamics import run_chains

    n_global = taxon_table.n_taxa
    n_pairs = n_global * (n_global - 1) // 2

    anchor = AnchorTree(ref_tree)
    trees = [read_tree(ref_tree_path, taxon_table) for _ in range(M)]
    ct = init_chain_trees(
        trees, anchor, global_seed=seed,
        alignment=aln, model=model,
    )

    _prov = _collect_provenance()
    log_startup(
        alignment_path=alignment_path,
        n_taxa=len(alignment_labels),
        n_sites=aln.n_sites,
        n_patterns=len(aln.weights),
        ref_tree_path=ref_tree_path,
        n_leaves=ct.n_leaves,
        n_nodes=ct.n_nodes,
        gpu_name=_prov.get("gpu_name", "unknown"),
        cuda_driver=_prov.get("cuda_driver_version", "unknown"),
        M=M,
        K=K,
        n_rounds=n_rounds,
        record_mode=record_mode,
    )

    result = run_chains(
        ct, anchor, model,
        n_rounds=n_rounds,
        K=K,
        n_bins=n_bias_bins,
        s_min=0.0,
        s_max=s_max,
        sigma_G=sigma_G,
        delta_T=delta_T,
        kB_T=kT,
        sigma_slide=slide_sigma,
        scale_width=scale_width,
        weights=aln.weights.astype(np.float64),
        record_mode=record_mode,
        beta=beta,
        deposit_scale=deposit_scale,
        warmup=warmup,
        gamma=gamma,
    )

    # Use the finalized s_max (may differ from the argument when s_max=None was passed).
    s_max = float(result["s_max"])

    _n_actual_rounds = result["traj_s"].shape[1]

    traj_s = result["traj_s"].reshape(-1)
    traj_logL = result["traj_log_L"].reshape(-1)
    traj_bias = result["traj_bias"].reshape(-1)

    chain_id_arr = np.repeat(np.arange(M, dtype=np.int32), _n_actual_rounds * K)

    flat_logL = result["traj_log_L"].reshape(M, -1)
    flat_acc = np.zeros((M, _n_actual_rounds * K), dtype=bool)
    flat_acc[:, 0] = False
    flat_acc[:, 1:] = np.abs(np.diff(flat_logL, axis=1)) > 1e-10
    acc_arr = flat_acc.reshape(-1)

    # Gate stats
    _gate_triggered = bool(result.get("gate_triggered", False))
    _trigger_round = int(result.get("gate_trigger_round", -1))

    # Assemble TREES/FULL extras from run_chains result
    accepted_trees = result.get("accepted_trees")      # None for SCALARS
    accepted_indices = result.get("accepted_indices")  # None for SCALARS
    proposed_trees = result.get("proposed_trees")      # None for SCALARS/TREES
    rng_states = result.get("rng_states")              # None for SCALARS/TREES

    # Extract actual delta_T and gamma used (may differ from input when gamma='auto').
    _actual_delta_T = float(result.get("delta_T_used", delta_T))
    _actual_gamma = float(result.get("gamma_used", 1.0 + delta_T / kT))
    _gamma_mode = str(result.get("gamma_mode", "manual"))

    # Extract scalar probe stats (drop large arrays; not needed for analysis)
    _raw_probe = result.get("probe_stats")
    warmup_probe_stats = None
    if _raw_probe is not None:
        _int_keys = ("n_warmup", "n_ramp")
        _str_keys = ("gamma_mode",)
        warmup_probe_stats = {}
        for k in ("sigma_logL", "delta_s_mean", "max_s_warmup", "beta_warmup",
                  "n_warmup", "n_ramp", "gamma_used", "delta_T_used"):
            if k in _raw_probe:
                warmup_probe_stats[k] = (
                    int(_raw_probe[k]) if k in _int_keys else float(_raw_probe[k])
                )
        for k in _str_keys:
            if k in _raw_probe:
                warmup_probe_stats[k] = str(_raw_probe[k])

    leaf_names_out = list(ref_tree.names[:ref_tree.n_leaves])

    # Compute embeddings for TREES/FULL
    if accepted_trees is not None and len(accepted_trees) > 0:
        emb_coords, emb_topo = _embeddings_from_flat_trees(
            accepted_trees, leaf_names_out, taxon_table
        )
    else:
        emb_coords = None
        emb_topo = None

    bias_grid_centers = (
        np.linspace(0.0, s_max, n_bias_bins, endpoint=False)
        + 0.5 * s_max / n_bias_bins
    )
    bias_grid_values = result["bias_grid"]

    combined_traj = Trajectory(
        s_history=traj_s,
        logL_history=traj_logL,
        bias_history=traj_bias,
        accepted=acc_arr,
    )
    bias_obj = BiasGrid(
        s_min=0.0, s_max=s_max, n_bins=n_bias_bins,
        sigma=sigma_G, w=1.0, gamma=_actual_gamma, kT=kT,
    )
    bias_obj._values[:] = bias_grid_values
    wts = tiwary_weights(combined_traj, kT=kT, delta_T=_actual_delta_T)
    fe_centers, fe_values = free_energy_profile(
        combined_traj, bias_obj, n_bins=fe_n_bins, kT=kT,
        s_min=0.0, s_max=float(combined_traj.s_history.max()) * 1.05,
    )

    return LikelihoodField(
        taxon_names=taxon_table.labels,
        alignment_labels=alignment_labels,
        embedding_coords=emb_coords,
        embedding_topo=emb_topo,
        logL=traj_logL,
        weights=wts,
        s_history=traj_s,
        bias_history=traj_bias,
        accepted=acc_arr,
        fe_centers=fe_centers,
        fe_values=fe_values,
        bias_grid_centers=bias_grid_centers,
        bias_grid_values=bias_grid_values,
        alignment_path=alignment_path,
        ref_tree_path=ref_tree_path,
        M=M,
        K=K,
        n_rounds=_n_actual_rounds,
        seed=seed,
        chain_id=chain_id_arr,
        schema_version=6,
        provenance=_prov,
        record_mode=record_mode,
        accepted_trees=accepted_trees,
        accepted_indices=accepted_indices,
        leaf_names=leaf_names_out if record_mode in ("TREES", "FULL") else None,
        proposed_trees=proposed_trees,
        rng_states=rng_states,
        warmup_mode=warmup,
        warmup_probe_stats=warmup_probe_stats,
        gamma_mode=_gamma_mode,
        convergence_triggered=_gate_triggered,
        trigger_round=_trigger_round,
    )


# ---------------------------------------------------------------------------
# HDF5 serialization

_STR_DTYPE = h5py.string_dtype(encoding="utf-8")


def save_field(
    field: LikelihoodField,
    path: Union[str, Path],
    *,
    run_notes: str | None = None,
    run_label: str | None = None,
    experiment_id: str | None = None,
) -> None:
    """Serialize a LikelihoodField to an HDF5 file (schema v6)."""
    path = Path(path)
    with h5py.File(path, "w") as f:
        # Root attributes (v5)
        f.attrs["schema_version"] = 6
        f.attrs["alignment_path"] = field.alignment_path
        f.attrs["ref_tree_path"] = field.ref_tree_path
        f.attrs["M"] = field.M
        f.attrs["K"] = field.K
        f.attrs["n_rounds"] = field.n_rounds
        f.attrs["seed"] = field.seed
        f.attrs["record_mode"] = field.record_mode
        f.attrs["warmup_mode"] = field.warmup_mode
        f.attrs["gamma_mode"] = field.gamma_mode
        f.attrs["convergence_triggered"] = int(field.convergence_triggered)
        f.attrs["trigger_round"] = field.trigger_round
        f.attrs["n_global"] = field.n_global
        f.attrs["n_pairs"] = field.n_pairs
        f.attrs["n_samples"] = field.n_samples

        # Namespace
        ns = f.create_group("namespace")
        ns.create_dataset(
            "taxon_names",
            data=np.array(field.taxon_names, dtype=object),
            dtype=_STR_DTYPE,
        )
        ns.create_dataset(
            "alignment_labels",
            data=np.array(field.alignment_labels, dtype=object),
            dtype=_STR_DTYPE,
        )

        # Sample arrays
        s = f.create_group("samples")
        if field.embedding_coords is not None:
            s.create_dataset("embedding_coords", data=field.embedding_coords,
                             compression="gzip", compression_opts=4)
        if field.embedding_topo is not None:
            s.create_dataset("embedding_topo", data=field.embedding_topo,
                             compression="gzip", compression_opts=4)
        s.create_dataset("logL", data=field.logL)
        s.create_dataset("weights", data=field.weights)
        s.create_dataset("s", data=field.s_history)
        s.create_dataset("bias", data=field.bias_history)
        s.create_dataset("accepted", data=field.accepted)
        if field.chain_id is not None:
            s.create_dataset("chain_id", data=field.chain_id)

        # TREES/FULL extras
        if field.accepted_trees is not None:
            s.create_dataset(
                "accepted_trees", data=field.accepted_trees,
                compression="gzip", compression_opts=4,
            )
        if field.accepted_indices is not None:
            s.create_dataset("accepted_indices", data=field.accepted_indices)
        if field.leaf_names is not None:
            s.create_dataset(
                "leaf_names",
                data=np.array(field.leaf_names, dtype=object),
                dtype=_STR_DTYPE,
            )
        if field.proposed_trees is not None:
            s.create_dataset(
                "proposed_trees", data=field.proposed_trees,
                compression="gzip", compression_opts=4,
            )
        if field.rng_states is not None:
            s.create_dataset("rng_states", data=field.rng_states)

        # Provenance (v3)
        prov_data = field.provenance or _collect_provenance()
        if run_notes is not None:
            prov_data = dict(prov_data, run_notes=run_notes)
        if run_label is not None:
            prov_data = dict(prov_data, run_label=run_label)
        if experiment_id is not None:
            prov_data = dict(prov_data, experiment_id=experiment_id)
        pv = f.create_group("provenance")
        for k, v in prov_data.items():
            pv.attrs[k] = str(v)
        if field.warmup_probe_stats is not None:
            wp = pv.create_group("warmup_probe")
            for k, v in field.warmup_probe_stats.items():
                wp.attrs[k] = v

        # Free-energy profile
        fe = f.create_group("free_energy")
        fe.create_dataset("centers", data=field.fe_centers)
        fe.create_dataset("values", data=field.fe_values)

        # Final bias grid
        bg = f.create_group("bias_grid")
        bg.create_dataset("centers", data=field.bias_grid_centers)
        bg.create_dataset("values", data=field.bias_grid_values)


def load_field(path: Union[str, Path]) -> LikelihoodField:
    """
    Load a LikelihoodField from an HDF5 file written by save_field().

    Handles both schema v1 (no schema_version attr) and v2.
    Embedding components are stored when present (TREES/FULL mode); call
    compute_tree_embeddings(taxon_table) to recompute them if needed.
    """
    path = Path(path)
    with h5py.File(path, "r") as f:
        schema_v = int(f.attrs.get("schema_version", 1))

        taxon_names = [s.decode("utf-8") if isinstance(s, bytes) else s
                       for s in f["namespace/taxon_names"][:]]
        alignment_labels = [s.decode("utf-8") if isinstance(s, bytes) else s
                            for s in f["namespace/alignment_labels"][:]]

        if schema_v >= 2:
            M = int(f.attrs["M"])
            K = int(f.attrs["K"])
            n_rounds = int(f.attrs["n_rounds"])
            record_mode = str(f.attrs.get("record_mode", "SCALARS"))
        else:
            M = int(f.attrs.get("n_walkers", 1))
            K = 1
            n_rounds = int(f.attrs.get("n_steps", 0))
            record_mode = "SCALARS"

        chain_id = None
        if "samples/chain_id" in f:
            chain_id = f["samples/chain_id"][:]

        warmup_mode = str(f.attrs.get("warmup_mode", "none"))
        gamma_mode = str(f.attrs.get("gamma_mode", "manual"))
        convergence_triggered = bool(int(f.attrs.get("convergence_triggered", 0)))
        trigger_round = int(f.attrs.get("trigger_round", -1))

        provenance = None
        if "provenance" in f:
            provenance = dict(f["provenance"].attrs)

        warmup_probe_stats = None
        if "provenance/warmup_probe" in f:
            warmup_probe_stats = dict(f["provenance/warmup_probe"].attrs)

        # TREES/FULL extras
        accepted_trees = (
            f["samples/accepted_trees"][:] if "samples/accepted_trees" in f else None
        )
        accepted_indices = (
            f["samples/accepted_indices"][:] if "samples/accepted_indices" in f else None
        )
        leaf_names = None
        if "samples/leaf_names" in f:
            leaf_names = [
                s.decode("utf-8") if isinstance(s, bytes) else s
                for s in f["samples/leaf_names"][:]
            ]
        proposed_trees = (
            f["samples/proposed_trees"][:] if "samples/proposed_trees" in f else None
        )
        rng_states = (
            f["samples/rng_states"][:] if "samples/rng_states" in f else None
        )

        # Load both embedding components.  Files written before v6 stored only
        # the patristic component under the key "embeddings"; map that to
        # embedding_coords and leave embedding_topo as None for those files.
        embedding_coords = None
        embedding_topo = None
        if "samples/embedding_coords" in f:
            embedding_coords = f["samples/embedding_coords"][:]
        elif "samples/embeddings" in f:
            embedding_coords = f["samples/embeddings"][:]
        if "samples/embedding_topo" in f:
            embedding_topo = f["samples/embedding_topo"][:]

        return LikelihoodField(
            taxon_names=list(taxon_names),
            alignment_labels=list(alignment_labels),
            embedding_coords=embedding_coords,
            embedding_topo=embedding_topo,
            logL=f["samples/logL"][:],
            weights=f["samples/weights"][:],
            s_history=f["samples/s"][:],
            bias_history=f["samples/bias"][:],
            accepted=f["samples/accepted"][:],
            fe_centers=f["free_energy/centers"][:],
            fe_values=f["free_energy/values"][:],
            bias_grid_centers=f["bias_grid/centers"][:],
            bias_grid_values=f["bias_grid/values"][:],
            alignment_path=str(f.attrs["alignment_path"]),
            ref_tree_path=str(f.attrs["ref_tree_path"]),
            M=M,
            K=K,
            n_rounds=n_rounds,
            seed=int(f.attrs.get("seed", 0)),
            chain_id=chain_id,
            schema_version=schema_v,
            provenance=provenance,
            record_mode=record_mode,
            accepted_trees=accepted_trees,
            accepted_indices=accepted_indices,
            leaf_names=leaf_names,
            proposed_trees=proposed_trees,
            rng_states=rng_states,
            warmup_mode=warmup_mode,
            warmup_probe_stats=warmup_probe_stats,
            gamma_mode=gamma_mode,
            convergence_triggered=convergence_triggered,
            trigger_round=trigger_round,
        )
