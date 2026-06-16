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

Serialization format: HDF5 schema v2
--------------------------------------
/
├── attrs: schema_version=2, M, K, n_rounds, record_mode, seed,
│          alignment_path, ref_tree_path, n_global, n_pairs, n_samples
├── namespace/
│   ├── taxon_names   (variable-length UTF-8 strings)
│   └── alignment_labels (variable-length UTF-8 strings)
├── samples/
│   ├── s             (n_samples,) float64
│   ├── logL          (n_samples,) float64
│   ├── weights       (n_samples,) float64
│   ├── bias          (n_samples,) float64
│   ├── accepted      (n_samples,) bool
│   ├── chain_id      (n_samples,) int32  [NEW v2; -1 for CPU runs]
│   └── embeddings    (n_samples, n_pairs) float64 [NaN for absent taxa]
├── provenance/       [NEW v2]
│   ├── created_at    str — ISO 8601 UTC timestamp
│   ├── hostname      str
│   ├── username      str
│   ├── hifuku_version  str
│   ├── python_version  str
│   ├── cuda_driver_version  str
│   ├── gpu_name      str
│   └── platform      str
├── free_energy/
│   ├── centers       (n_fe_bins,) float64
│   └── values        (n_fe_bins,) float64
└── bias_grid/
    ├── centers       (n_bias_bins,) float64
    └── values        (n_bias_bins,) float64

Schema v1 files (no schema_version attr) are loaded with backward-compatible
defaults for new fields.

- Ref: laio2002metadynamics (original metadynamics algorithm).
- Ref: barducci2008welltempered (well-tempered variant, gamma bias factor).
- Ref: tiwary2015reweighting (Tiwary-Parrinello reweighting).
"""
from __future__ import annotations

import datetime
import getpass
import hashlib
import json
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
    embeddings : np.ndarray
        float64 (n_samples, n_pairs). NaN where a taxon is absent from the tree.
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
    chain_id : np.ndarray | None
        int32 (n_samples,). Which chain produced each sample; -1 for CPU runs.
    schema_version : int
        HDF5 schema version (2).
    provenance : dict | None
        Run provenance metadata.
    record_mode : str
        One of SCALARS, TREES, FULL.
    """
    taxon_names: list[str]
    alignment_labels: list[str]
    embeddings: np.ndarray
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

    # Legacy aliases — filled from M/K/n_rounds for backward compat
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
    s_max: float = 5.0,
    n_bias_bins: int = 100,
    sigma: float = 0.2,
    w: float = 1.0,
    gamma: float = 5.0,
    kT: float = 1.0,
    # Move parameters
    move_probs: tuple[float, ...] = (0.35, 0.25, 0.25, 0.15),
    scale_width: float = 0.3,
    slide_sigma: float = 0.05,
    # Output
    fe_n_bins: int = 50,
    # GPU-path extras
    sigma_G: float | None = None,
    delta_T: float | None = None,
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
    s_max          : upper CV bound for the bias grid
    n_bias_bins    : bias grid resolution
    sigma          : Gaussian deposition width (CPU path)
    sigma_G        : Gaussian deposition width (GPU path; defaults to sigma)
    w              : initial Gaussian height
    gamma          : well-tempered bias factor (>1)
    kT             : temperature in logL units
    delta_T        : well-tempering temperature shift (GPU path; defaults to kT*(gamma-1))
    move_probs     : (NNI, branch_scale, branch_slide, SPR) probability weights
    scale_width    : branch_scale Uniform half-width
    slide_sigma    : branch_slide Normal std
    fe_n_bins      : free-energy histogram resolution

    Returns
    -------
    LikelihoodField with n_samples = M * n_rounds * K samples.
    """
    if record_mode not in ("SCALARS",):
        raise NotImplementedError(
            f"record_mode={record_mode!r}: only 'SCALARS' is implemented. "
            "'TREES' and 'FULL' are reserved in the HDF5 schema v2 but "
            "their implementation is deferred (see SCALEABLE_SPEC.md)."
        )

    alignment_path = str(Path(alignment_path).resolve())
    ref_tree_path = str(Path(ref_tree_path).resolve())

    # Resolve M / n_rounds from legacy or new names
    _M = M if M is not None else n_walkers
    _n_rounds = n_rounds if n_rounds is not None else n_steps

    if taxon_table is None:
        taxon_table = TaxonTable()

    ref_tree = read_tree(ref_tree_path, taxon_table)
    aln = load_alignment(alignment_path, taxon_table)

    if aln.seq_type == "DNA" and model.n_states != 4:
        raise ValueError(
            f"Alignment is DNA but model has {model.n_states} states."
        )
    if aln.seq_type == "AA" and model.n_states != 20:
        raise ValueError(
            f"Alignment is protein but model has {model.n_states} states."
        )

    alignment_labels = list(aln.index.labels)
    n_global = taxon_table.n_taxa
    n_pairs = n_global * (n_global - 1) // 2

    _sigma_G = sigma_G if sigma_G is not None else sigma
    _delta_T = delta_T if delta_T is not None else kT * (gamma - 1.0)

    if device == "cuda":
        return _run_field_gpu(
            alignment_path, ref_tree_path, model,
            taxon_table, ref_tree, aln, alignment_labels,
            _M, K, _n_rounds, seed, record_mode,
            s_max, n_bias_bins, _sigma_G, _delta_T, kT,
            scale_width, slide_sigma, fe_n_bins,
        )
    else:
        return _run_field_cpu(
            alignment_path, ref_tree_path, model,
            taxon_table, ref_tree, aln, alignment_labels,
            _M, _n_rounds, seed,
            s_max, n_bias_bins, sigma, w, gamma, kT,
            move_probs, scale_width, slide_sigma, fe_n_bins,
        )


def _run_field_cpu(
    alignment_path, ref_tree_path, model,
    taxon_table, ref_tree, aln, alignment_labels,
    n_walkers, n_steps, seed,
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

    # Current walker state: tree, logL, s, embedding
    walker_trees = [read_tree(ref_tree_path, taxon_table) for _ in range(n_walkers)]
    walker_logLs = [float(_cpu_ll(t, aln, model)) for t in walker_trees]
    walker_ss = [float(collective_variable(t, ref_emb, taxon_table)) for t in walker_trees]

    all_move_fns = [nni_move, branch_scale_move, branch_slide_move, spr_move]

    n_total = n_walkers * n_steps
    emb_arr = np.full((n_total, n_pairs), np.nan, dtype=np.float64)
    logL_arr = np.empty(n_total, dtype=np.float64)
    s_arr = np.empty(n_total, dtype=np.float64)
    bias_arr = np.empty(n_total, dtype=np.float64)
    acc_arr = np.empty(n_total, dtype=bool)
    chain_id_arr = np.empty(n_total, dtype=np.int32)

    dT = bias.delta_T
    idx = 0

    for _ in range(n_steps):
        bc = bias.centers
        bv = bias.values

        for wi, (tree, logL_curr, s_curr, w_rng) in enumerate(
            zip(walker_trees, walker_logLs, walker_ss, walker_rngs)
        ):
            # Pick move
            move_idx = int(w_rng.choice(len(all_move_fns), p=_probs))
            move_fn = all_move_fns[move_idx]

            if move_fn is branch_scale_move:
                new_tree, log_hr = move_fn(tree, taxon_table, w_rng, width=scale_width)
            elif move_fn is branch_slide_move:
                new_tree, log_hr = move_fn(tree, taxon_table, w_rng, sigma=slide_sigma)
            else:
                new_tree, log_hr = move_fn(tree, taxon_table, w_rng)

            accepted = False
            if new_tree is not None and log_hr != -math.inf:
                logL_new = float(_cpu_ll(new_tree, aln, model))
                s_new = float(collective_variable(new_tree, ref_emb, taxon_table))
                V_curr = float(np.interp(s_curr, bc, bv))
                V_new = float(np.interp(s_new, bc, bv))
                log_alpha = (logL_new - logL_curr) + (V_new - V_curr) / dT + log_hr
                if math.log(float(w_rng.random()) + 1e-300) < log_alpha:
                    walker_trees[wi] = new_tree
                    walker_logLs[wi] = logL_new
                    walker_ss[wi] = s_new
                    accepted = True

            cur_emb = embed(walker_trees[wi], taxon_table)
            emb_arr[idx] = cur_emb.coords
            logL_arr[idx] = walker_logLs[wi]
            s_arr[idx] = walker_ss[wi]
            bias_arr[idx] = float(np.interp(walker_ss[wi], bc, bv))
            acc_arr[idx] = accepted
            chain_id_arr[idx] = np.int32(-1)  # CPU path: no chain ID
            bias.deposit(walker_ss[wi])
            idx += 1

    combined_traj = Trajectory(
        s_history=s_arr,
        logL_history=logL_arr,
        bias_history=bias_arr,
        accepted=acc_arr,
    )
    wts = tiwary_weights(combined_traj, kT=kT)
    fe_centers, fe_values = free_energy_profile(
        combined_traj, bias, n_bins=fe_n_bins, kT=kT, s_min=0.0, s_max=s_max,
    )

    return LikelihoodField(
        taxon_names=taxon_table.labels,
        alignment_labels=alignment_labels,
        embeddings=emb_arr,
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
        schema_version=2,
        provenance=_collect_provenance(),
        record_mode="SCALARS",
    )


def _run_field_gpu(
    alignment_path, ref_tree_path, model,
    taxon_table, ref_tree, aln, alignment_labels,
    M, K, n_rounds, seed, record_mode,
    s_max, n_bias_bins, sigma_G, delta_T, kT,
    scale_width, slide_sigma, fe_n_bins,
) -> LikelihoodField:
    """GPU-path metadynamics loop using the three-kernel run_chains()."""
    from hifuku.anchor_tree import AnchorTree
    from hifuku.chain_tree import init_chain_trees
    from hifuku.gpu_metadynamics import run_chains

    n_global = taxon_table.n_taxa
    n_pairs = n_global * (n_global - 1) // 2

    anchor = AnchorTree(ref_tree)
    trees = [read_tree(ref_tree_path, taxon_table) for _ in range(M)]
    ct = init_chain_trees(
        trees, anchor, global_seed=seed,
        alignment=aln, model=model,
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
    )

    # Flatten trajectories: (M, n_rounds, K) -> (M * n_rounds * K,)
    traj_s = result["traj_s"].reshape(-1)           # (n_total,)
    traj_logL = result["traj_log_L"].reshape(-1)
    traj_bias = result["traj_bias"].reshape(-1)
    n_total = len(traj_s)

    # chain_id: traj shape is (M, n_rounds, K); C-order reshape → each chain
    # occupies a contiguous block of n_rounds*K samples.
    chain_id_arr = np.repeat(np.arange(M, dtype=np.int32), n_rounds * K)

    # Accept array: a step was accepted iff log_L changed (approximate)
    # For RECORD_SCALARS we don't have exact accepted flags; use logL change
    acc_arr = np.zeros(n_total, dtype=bool)
    # Reshape to (M, n_rounds*K) for diff
    flat_logL = result["traj_log_L"].reshape(M, -1)
    flat_acc = np.zeros((M, n_rounds * K), dtype=bool)
    flat_acc[:, 0] = False  # first step always treated as not a change
    flat_acc[:, 1:] = np.abs(np.diff(flat_logL, axis=1)) > 1e-10
    acc_arr = flat_acc.reshape(-1)

    # Embeddings: not computed in RECORD_SCALARS; fill with NaN
    emb_arr = np.full((n_total, n_pairs), np.nan, dtype=np.float64)

    # Reweighting and free energy
    bias_grid_centers = np.linspace(0.0, s_max, n_bias_bins, endpoint=False) + 0.5 * s_max / n_bias_bins
    bias_grid_values = result["bias_grid"]

    combined_traj = Trajectory(
        s_history=traj_s,
        logL_history=traj_logL,
        bias_history=traj_bias,
        accepted=acc_arr,
    )
    bias_obj = BiasGrid(
        s_min=0.0, s_max=s_max, n_bins=n_bias_bins,
        sigma=sigma_G, w=1.0, gamma=1.0 + delta_T / kT, kT=kT,
    )
    bias_obj._values[:] = bias_grid_values
    wts = tiwary_weights(combined_traj, kT=kT)
    fe_centers, fe_values = free_energy_profile(
        combined_traj, bias_obj, n_bins=fe_n_bins, kT=kT, s_min=0.0, s_max=s_max,
    )

    return LikelihoodField(
        taxon_names=taxon_table.labels,
        alignment_labels=alignment_labels,
        embeddings=emb_arr,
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
        n_rounds=n_rounds,
        seed=seed,
        chain_id=chain_id_arr,
        schema_version=2,
        provenance=_collect_provenance(),
        record_mode=record_mode,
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
    """
    Serialize a LikelihoodField to an HDF5 file (schema v2).

    Two fields are commensurable iff their /namespace/taxon_names datasets
    are identical.  Load with load_field().
    """
    path = Path(path)
    with h5py.File(path, "w") as f:
        # Root attributes (v2)
        f.attrs["schema_version"] = 2
        f.attrs["alignment_path"] = field.alignment_path
        f.attrs["ref_tree_path"] = field.ref_tree_path
        f.attrs["M"] = field.M
        f.attrs["K"] = field.K
        f.attrs["n_rounds"] = field.n_rounds
        f.attrs["seed"] = field.seed
        f.attrs["record_mode"] = field.record_mode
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
        s.create_dataset("embeddings", data=field.embeddings,
                         compression="gzip", compression_opts=4)
        s.create_dataset("logL", data=field.logL)
        s.create_dataset("weights", data=field.weights)
        s.create_dataset("s", data=field.s_history)
        s.create_dataset("bias", data=field.bias_history)
        s.create_dataset("accepted", data=field.accepted)
        if field.chain_id is not None:
            s.create_dataset("chain_id", data=field.chain_id)

        # Provenance (v2)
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
    """
    path = Path(path)
    with h5py.File(path, "r") as f:
        schema_v = int(f.attrs.get("schema_version", 1))

        taxon_names = [s.decode("utf-8") if isinstance(s, bytes) else s
                       for s in f["namespace/taxon_names"][:]]
        alignment_labels = [s.decode("utf-8") if isinstance(s, bytes) else s
                            for s in f["namespace/alignment_labels"][:]]

        # v1 compatibility: n_walkers/n_steps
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

        provenance = None
        if "provenance" in f:
            provenance = dict(f["provenance"].attrs)

        return LikelihoodField(
            taxon_names=list(taxon_names),
            alignment_labels=list(alignment_labels),
            embeddings=f["samples/embeddings"][:],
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
        )
