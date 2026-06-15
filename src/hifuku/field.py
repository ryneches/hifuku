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

Serialization format: HDF5 (h5py)
----------------------------------
/
├── attrs: alignment_path, ref_tree_path, n_walkers, n_steps, seed
├── namespace/
│   ├── taxon_names   (variable-length UTF-8 strings)
│   └── alignment_labels (variable-length UTF-8 strings)
├── samples/
│   ├── embeddings    (n_samples, n_pairs) float64
│   ├── logL          (n_samples,) float64
│   ├── weights       (n_samples,) float64
│   ├── s             (n_samples,) float64
│   ├── bias          (n_samples,) float64
│   └── accepted      (n_samples,) bool
├── free_energy/
│   ├── centers       (n_fe_bins,) float64
│   └── values        (n_fe_bins,) float64
└── bias_grid/
    ├── centers       (n_bias_bins,) float64
    └── values        (n_bias_bins,) float64

Joint / parallel-ness analysis (future work)
---------------------------------------------
Loading and comparing F(s) profiles across genes, or computing the overlap of
embedding point clouds - is out of scope for this module. The serialization contract
is designed to support it: commensurable namespaces + NaN-masked patristic
coordinate vectors are the required interface.

- Ref: laio2002metadynamics (original metadynamics algorithm).
- Ref: barducci2008welltempered (well-tempered variant, γ bias factor).
- Ref: tiwary2015reweighting (Tiwary-Parrinello reweighting).
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Union

import h5py
import numpy as np

from hifuku.alignment import load_alignment
from hifuku.embedding import TreeEmbedding, embed, masked_distance  # embed kept for ref_emb construction
from hifuku.metadynamics import (
    BiasGrid,
    Walker,
    _propose_only as _mpropose_only,
    _propose_step as _mpropose_step,
)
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
        Global taxon namespace in registration order (length ``n_global``).
    alignment_labels : list[str]
        Taxa present in this alignment (subset of *taxon_names*).
    embeddings : np.ndarray
        float64, shape (n_samples, n_pairs). Patristic distance coordinates
        in the global namespace; NaN where either taxon is absent from the
        sampled tree.
    logL : np.ndarray
        float64, shape (n_samples,). Raw Felsenstein log-likelihoods.
    weights : np.ndarray
        float64, shape (n_samples,). Tiwary-Parrinello normalized reweighting
        factors; use for unbiased expectation values.
    s_history : np.ndarray
        float64, shape (n_samples,). CV values (distance from ref embedding).
    bias_history : np.ndarray
        float64, shape (n_samples,). ``V_bias(s_i, t_i)`` evaluated before
        deposition at step ``i``; required for exact Tiwary-Parrinello weights.
    accepted : np.ndarray
        bool, shape (n_samples,). Whether each MCMC step was accepted.
    fe_centers : np.ndarray
        float64, shape (n_fe_bins,). CV bin centers for the F(s) profile.
    fe_values : np.ndarray
        float64, shape (n_fe_bins,). ``F(s) = -kT·log ρ(s)``, shifted so
        ``min = 0``; NaN for empty bins.
    bias_grid_centers : np.ndarray
        float64, shape (n_bias_bins,). Final BiasGrid grid points.
    bias_grid_values : np.ndarray
        float64, shape (n_bias_bins,). Final ``V_bias`` values on the grid.
    alignment_path : str
        Provenance: path to the input alignment file.
    ref_tree_path : str
        Provenance: path to the reference (ML) tree file.
    n_walkers : int
        Number of walkers used in the run.
    n_steps : int
        Number of metadynamics rounds.
    seed : int
        RNG seed used for reproducibility.

    Notes
    -----
    - Ref: laio2002metadynamics (original metadynamics algorithm).
    - Ref: barducci2008welltempered (well-tempered variant).
    - Ref: tiwary2015reweighting (Tiwary-Parrinello reweighting).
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
    n_walkers: int
    n_steps: int
    seed: int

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
        """Return True iff both fields share the same global taxon namespace."""
        return self.taxon_names == other.taxon_names


# ---------------------------------------------------------------------------
# Run

def run_field(
    alignment_path: Union[str, Path],
    ref_tree_path: Union[str, Path],
    model: EigenDecomp,
    *,
    taxon_table: TaxonTable | None = None,
    n_walkers: int = 2,
    n_steps: int = 500,
    seed: int = 0,
    s_max: float = 5.0,
    n_bias_bins: int = 100,
    sigma: float = 0.2,
    w: float = 1.0,
    gamma: float = 5.0,
    kT: float = 1.0,
    move_probs: tuple[float, ...] = (0.35, 0.25, 0.25, 0.15),
    scale_width: float = 0.3,
    slide_sigma: float = 0.05,
    fe_n_bins: int = 50,
) -> LikelihoodField:
    """
    Run well-tempered metadynamics on one alignment and return a LikelihoodField.

    Each of the n_steps rounds, all n_walkers step sequentially under the shared
    bias, depositing into the shared BiasGrid. Embeddings are captured at every
    step (post accept/reject) to populate the field's coordinate array.

    Parameters
    ----------
    alignment_path : path to a FASTA alignment
    ref_tree_path  : path to the IQ-TREE ML Newick tree (reference for CV)
    model          : EigenDecomp substitution model (jc69/gtr for DNA, lg/wag/jtt for protein)
    taxon_table    : shared global TaxonTable; created fresh if None.
                     For multi-gene commensurability, pass a SINGLE shared
                     TaxonTable pre-populated with all reference trees
                     (``read_tree(ref_tree_path, shared_tt)`` for each gene)
                     before calling run_field on any gene. The field stores
                     the namespace snapshot at the time of the call; if geneB
                     adds taxa after geneA has run, the two fields will have
                     different taxon_names and not be commensurable.
    n_walkers      : number of walkers sharing the bias grid
    n_steps        : rounds of moves (each walker steps once per round)
    seed           : RNG seed for reproducibility
    s_max          : upper bound for the bias grid (CV range [0, s_max])
    n_bias_bins    : BiasGrid resolution
    sigma          : Gaussian deposition width (CV units)
    w              : initial Gaussian height (logL units)
    gamma          : well-tempered bias factor (> 1)
    kT             : temperature in logL units
    move_probs     : (NNI, branch_scale, branch_slide, SPR) weights
    scale_width    : branch_scale_move Uniform half-width
    slide_sigma    : branch_slide_move Normal std
    fe_n_bins      : free-energy profile histogram resolution

    Returns
    -------
    LikelihoodField with n_samples = n_walkers * n_steps samples.

    Notes
    -----
    - Ref: laio2002metadynamics (original metadynamics algorithm).
    - Ref: barducci2008welltempered (well-tempered variant).
    - Ref: raiteri2006multiwalker (multi-walker bias accumulation).
    """
    alignment_path = str(Path(alignment_path).resolve())
    ref_tree_path = str(Path(ref_tree_path).resolve())

    if taxon_table is None:
        taxon_table = TaxonTable()

    ref_tree = read_tree(ref_tree_path, taxon_table)
    aln = load_alignment(alignment_path, taxon_table)

    if aln.seq_type == "DNA" and model.n_states != 4:
        raise ValueError(
            f"Alignment is DNA but model has {model.n_states} states."
            " Use --model jc69 or --model gtr."
        )
    if aln.seq_type == "AA" and model.n_states != 20:
        raise ValueError(
            f"Alignment is a protein alignment but model has {model.n_states} states."
            " Use --model lg, --model wag, or --model jtt."
        )

    alignment_labels = list(aln.index.labels)

    n_global = taxon_table.n_taxa
    n_pairs = n_global * (n_global - 1) // 2

    ref_emb = embed(ref_tree, taxon_table)

    bias = BiasGrid(
        s_min=0.0, s_max=s_max, n_bins=n_bias_bins,
        sigma=sigma, w=w, gamma=gamma, kT=kT,
    )

    _probs = np.asarray(move_probs, dtype=np.float64)
    _probs /= _probs.sum()

    # Per-walker RNGs derived reproducibly from seed (one child per walker)
    walker_rngs = [
        np.random.default_rng(c)
        for c in np.random.SeedSequence(seed).spawn(n_walkers)
    ]

    # Initialise all walkers at the reference tree (read_tree re-registers
    # the same taxa, which is idempotent on the shared TaxonTable)
    walkers: list[Walker] = []
    for _ in range(n_walkers):
        w_tree = read_tree(ref_tree_path, taxon_table)
        walkers.append(Walker(
            tree=w_tree, taxon_table=taxon_table,
            alignment=aln, model=model, ref_emb=ref_emb,
        ))

    # Arrays for all samples: n_walkers × n_steps total
    n_total = n_walkers * n_steps
    emb_arr = np.full((n_total, n_pairs), np.nan, dtype=np.float64)
    logL_arr = np.empty(n_total, dtype=np.float64)
    s_arr = np.empty(n_total, dtype=np.float64)
    bias_arr = np.empty(n_total, dtype=np.float64)
    acc_arr = np.empty(n_total, dtype=bool)

    # --- Set up GPU batched evaluator if CUDA is available ---
    _batch_eval = None
    try:
        from hifuku.gpu_pruning import BatchedGPUEvaluator
        _batch_eval = BatchedGPUEvaluator(aln, model, walkers[0].tree, n_walkers)
    except Exception:
        pass  # fall through to per-walker CPU path

    idx = 0
    for _ in range(n_steps):
        bc = bias.centers
        bv = bias.values
        dT = bias.delta_T

        if _batch_eval is not None:
            # --- Batched GPU path ---
            # Phase 1: Propose (sequential; GIL-bound Python, fast)
            proposals = [
                _mpropose_only(walker, w_rng, _probs, scale_width, slide_sigma)
                for walker, w_rng in zip(walkers, walker_rngs)
            ]
            # Phase 2: Batch-evaluate all proposed trees in one kernel
            eval_trees = [
                p[0] if p[0] is not None else walkers[wi].tree
                for wi, p in enumerate(proposals)
            ]
            logL_new_arr = _batch_eval(eval_trees, model)

            # Phase 3: Accept/reject, deposit, record
            for wi, (walker, w_rng) in enumerate(zip(walkers, walker_rngs)):
                new_tree, log_hr, s_new = proposals[wi]
                logL_new = float(logL_new_arr[wi])

                if log_hr == -math.inf:
                    V_before = float(np.interp(walker.s, bc, bv))
                    accepted = False
                else:
                    V_curr = float(np.interp(walker.s, bc, bv))
                    V_new  = float(np.interp(s_new,   bc, bv))
                    log_alpha = (logL_new - walker.logL) + (V_new - V_curr) / dT + log_hr
                    if math.log(float(w_rng.random()) + 1e-300) < log_alpha:
                        walker.tree  = new_tree
                        walker.logL  = logL_new
                        walker.s     = s_new
                        accepted = True
                    else:
                        accepted = False
                    V_before = float(np.interp(walker.s, bc, bv))

                emb_arr[idx] = walker.embed_coords()
                logL_arr[idx] = walker.logL
                s_arr[idx]    = walker.s
                bias_arr[idx] = V_before
                acc_arr[idx]  = accepted
                bias.deposit(walker.s)
                idx += 1

        else:
            # --- Sequential CPU fallback ---
            for walker, w_rng in zip(walkers, walker_rngs):
                acc, s_i, ll_i, vb_i = _mpropose_step(
                    walker, bc, bv, dT, w_rng, _probs, scale_width, slide_sigma,
                )
                emb_arr[idx] = walker.embed_coords()
                logL_arr[idx] = ll_i
                s_arr[idx]    = s_i
                bias_arr[idx] = vb_i
                acc_arr[idx]  = acc
                bias.deposit(walker.s)
                idx += 1

    # Reweighting and free-energy profile
    from hifuku.metadynamics import Trajectory
    combined_traj = Trajectory(
        s_history=s_arr,
        logL_history=logL_arr,
        bias_history=bias_arr,
        accepted=acc_arr,
    )
    wts = tiwary_weights(combined_traj, kT=kT)
    fe_centers, fe_values = free_energy_profile(
        combined_traj, bias, n_bins=fe_n_bins, kT=kT, s_min=0.0, s_max=s_max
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
        n_walkers=n_walkers,
        n_steps=n_steps,
        seed=seed,
    )


# ---------------------------------------------------------------------------
# HDF5 serialization

_STR_DTYPE = h5py.string_dtype(encoding="utf-8")


def save_field(field: LikelihoodField, path: Union[str, Path]) -> None:
    """
    Serialize a LikelihoodField to an HDF5 file.

    The file is self-describing: taxon namespace, alignment labels, all
    sample arrays, free-energy profile, and bias grid state are stored with
    provenance attributes. Load with load_field().

    Serialization contract: two fields are commensurable iff their
    /namespace/taxon_names datasets are identical.
    """
    path = Path(path)
    with h5py.File(path, "w") as f:
        # Top-level provenance attributes
        f.attrs["alignment_path"] = field.alignment_path
        f.attrs["ref_tree_path"] = field.ref_tree_path
        f.attrs["n_walkers"] = field.n_walkers
        f.attrs["n_steps"] = field.n_steps
        f.attrs["seed"] = field.seed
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

    The returned field has identical arrays to the saved one. Taxon names are
    decoded as Python str objects. NaN values in the embeddings array are
    preserved.
    """
    path = Path(path)
    with h5py.File(path, "r") as f:
        taxon_names = [s.decode("utf-8") if isinstance(s, bytes) else s
                       for s in f["namespace/taxon_names"][:]]
        alignment_labels = [s.decode("utf-8") if isinstance(s, bytes) else s
                            for s in f["namespace/alignment_labels"][:]]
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
            n_walkers=int(f.attrs["n_walkers"]),
            n_steps=int(f.attrs["n_steps"]),
            seed=int(f.attrs["seed"]),
        )
