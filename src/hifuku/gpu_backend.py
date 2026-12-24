"""The CUDA backend for the elite-archive survey.

This module adapts the kernels of :mod:`hifuku.gpu_walk` to the
:class:`~hifuku.backend.Backend` protocol, so the shared driver runs the device
engine and the host engine through one loop and one halt rule.  The survey
bookkeeping that every device engine shares is in
:class:`~hifuku.device_backend.DeviceBackend`; this module supplies the CUDA
allocations, launches and reads.

One pass launches ``n_walkers`` blocks.  Each block walks ``walk_steps`` moves
from an assigned niche and writes one candidate per move.  A batched place then
merges every candidate.  ``submit_batch`` queues a whole checkpoint of passes on
the default stream and returns, which lets the driver hand the next chunk to the
device before it calls the monitor.

The archive statistics are device scalars.  ``read_stats`` copies four small
values and the move tally, so a checkpoint costs one synchronize and a few
hundred bytes.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numba import cuda

from hifuku.backend import Capabilities, RunContext
from hifuku.chain_tree import (
    fit_archive_capacity,
    fit_walker_count,
    init_chain_trees_2d,
    require_supported_leaf_count,
    walker_wave,
)
from hifuku.constants import (
    _N_THREADS as _CUDA_BLOCK_SIZE,
    ARCHIVE_WALK_K,
    ARCHIVE_WALK_M,
)
from hifuku.device_backend import DeviceBackend, DeviceHandle
from hifuku.gpu_archive import (
    min_occupied_fitness,
    new_device_archive,
    occupied_slots,
    place_candidates,
    saturated,
    tally_moves,
)
from hifuku.params import AUTO, GpuParams

_GPU_DEFAULTS = {
    # Sized to the device and the gene by ``CudaBackend.fit``.  A walker holds
    # the Felsenstein partials twice, so what one costs runs from tens of
    # megabytes on a short alignment to half a gigabyte on a wide one over a few
    # thousand taxa, and no single count suits every gene in a batch.  The fit
    # never exceeds ARCHIVE_WALK_M, so a gene that fits keeps the tuned shape.
    "n_walkers": AUTO,
    "walk_steps": ARCHIVE_WALK_K,
    # Follows the walker count, to hold the passes per checkpoint where the
    # tuned pair put them: 4096 variations over 512 walkers is eight passes.
    "checkpoint_every": AUTO,
}


def _unified_memory() -> bool:
    """True when the device shares its memory with the host.

    An integrated device reads archive state without a transfer, so a ``trees``
    monitor is close to free.  A discrete device copies, and the driver gives
    one warning.

    The sharing also runs the other way, which is what sizing a run reads it
    for.  On an integrated part a host array is drawn from the memory the device
    allocates out of: measured on an NVIDIA GB10, a 4 GiB numpy array lowers the
    free memory ``get_memory_info`` reports by 4.02 GiB.  So the buffers the
    chain initializer stages on the host are not free there, and
    ``fit_walker_count`` subtracts them before it divides what is left among the
    walkers.
    """
    try:
        return bool(cuda.get_current_device().INTEGRATED)
    except Exception:
        return False


def _device_identity() -> str:
    """The device, for the walker probe's cache: its name, compute
    capability and multiprocessor count, and the driver version."""
    dev = cuda.get_current_device()
    name = dev.name.decode() if isinstance(dev.name, bytes) else str(dev.name)
    driver = ".".join(map(str, cuda.cudadrv.driver.driver.get_version()))
    return (f"{name} / sm {dev.compute_capability[0]}.{dev.compute_capability[1]} / "
            f"{dev.MULTIPROCESSOR_COUNT} multiprocessors / driver {driver}")


@dataclass(kw_only=True)
class CudaHandle(DeviceHandle):
    """The device allocations of one CUDA survey."""

    chains: Any
    archive_dev: dict
    device_arrays: dict
    walk_kernel: Any
    candidates: dict


#: Slots one readback copies at a time.  Large enough that the per-transfer
#: cost stops showing, small enough that the block is a few tens of megabytes
#: at survey scale and does not double the archive on the host.
_READBACK_SLOTS = 256


def _each_state(d_state, flats, block: int = _READBACK_SLOTS):
    """Yield ``(flat, row)`` of the archive state, in blocks.

    The state array holds one flat tree per occupied niche, and a survey reads
    every one of them back when it finishes.  Copying the array whole would cost
    the run its own size again, and on a device that shares the host's memory
    that comes out of the pool the survey has already filled.  Copying one row
    at a time instead pays a transfer for each, which over an archive of
    thousands is most of what the readback costs.

    So it copies a block at a time.  The slots of an archive are handed out in
    order and read back in order, so a block of them is a contiguous range and
    one copy serves it.  A scattered block falls back to a copy per row rather
    than dragging in the span between.

    A row is a view into the block that holds it, so a caller that keeps one
    keeps the block.  Both readers here unpack it into new arrays at once.
    """
    flats = np.asarray(flats, dtype=np.int64)
    for start in range(0, flats.size, block):
        chunk = flats[start:start + block]
        lo, hi = int(chunk[0]), int(chunk[-1]) + 1
        if hi - lo > 4 * chunk.size:
            for flat in chunk:            # scattered; the span is not worth it
                yield int(flat), d_state[int(flat)].copy_to_host()
            continue
        rows = d_state[lo:hi].copy_to_host()
        for flat in chunk:
            yield int(flat), rows[int(flat) - lo]


class CudaBackend(DeviceBackend):
    """Run the survey on a CUDA device through the shared driver."""

    def __init__(self, gpu_params: GpuParams | None = None):
        super().__init__(gpu_params)
        self.caps = Capabilities(name="numba-cuda",
                                 unified_memory=_unified_memory(),
                                 defaults=dict(_GPU_DEFAULTS),
                                 can_read_trees=True,
                                 # The pool stores each fitness as float32, the
                                 # packed state holds float32 branch lengths,
                                 # and the residual and the chart coordinates
                                 # are read from those lengths.
                                 precision={"logL": "float32", "z": "float32",
                                            "lam": "float32", "edge_len": "float32"},
                                 # The same host generator and the same
                                 # xoroshiro128+ word pair per walker.
                                 resumes_from=("wgsl",))
        from hifuku.timing import CudaWork
        #: Adds up how long the device worked.  ``_launch`` wraps its launches
        #: in this and nothing else, so the total is the device's own rather
        #: than the host's wait for it.  A clock given this timer reports device
        #: time per survey.
        self.device_work = CudaWork()

    # -- setup ------------------------------------------------------------

    def fit(self, ctx: RunContext, params):
        """Size the run to this device and to this gene.

        What a survey allocates has two parts.  The niche allocation is fixed:
        it holds one flat tree state per niche whatever the walker count, and at
        the default cell and extent over a few thousand taxa it reaches several
        gibibytes.  The walkers are the variable part, and one of them carries
        the Felsenstein partials twice, so its cost runs with the taxon count
        and with the alignment width.

        Across nine markers of one gene family the alignment width can span more
        than a decade, which puts the same walker count anywhere from a tenth of
        the device to several times it.  A batch therefore cannot state one
        count that suits every gene in it, and this measures each one instead.

        Memory, the waves and ``ARCHIVE_WALK_M`` give a bound
        (:func:`fit_walker_count`).  The walker probe
        (:mod:`hifuku.walker_probe`) then times passes at counts up to the
        bound, and the fit keeps the smallest count near the best throughput.
        Throughput can fall below the bound: on an NVIDIA GB10 it fell to a
        third once the walkers' partials passed about 20 GiB.

        A count that a layer stated is not measured.  It goes to ``prepare``,
        which refuses it if the device cannot hold it, so a caller who named a
        shape is told rather than quietly given another.
        """
        if not params.needs_fitting:
            return params
        if params.n_walkers != AUTO:
            # Only the cadence is left to settle, from the stated count.
            return params.fitted(params.n_walkers)
        if not ctx.start_trees:
            raise ValueError("a survey needs at least one start tree to seed")

        from hifuku.walk_state import device_grid

        free_bytes, _total = cuda.current_context().get_memory_info()
        _n_off, n_side, _grid_lo, _sink = device_grid(
            params.cell, params.origin, self._extent(ctx, params.origin))
        n_niche = n_side * n_side + 1

        # The walkers take at most DEVICE_WALKER_MEMORY_SHARE of the memory
        # left after the fixed costs, and the elite pool is fitted to the rest.
        walkers = fit_walker_count(
            free_bytes,
            ctx.start_trees[0].n_leaves,
            int(ctx.alignment.patterns.shape[1]),
            int(ctx.model.n_states),
            n_niche=n_niche,
            walk_steps=params.walk_steps,
            ceiling=ARCHIVE_WALK_M,
            unified=self.caps.unified_memory,
            wave=self._walker_wave())
        from hifuku.walker_probe import gene_shape, probe
        walkers = probe(self, ctx, params, walkers, engine="cuda",
                        device=_device_identity(), shape=gene_shape(ctx, params))
        return params.fitted(walkers)

    def release(self, handle: CudaHandle) -> None:
        """Drop the survey's device arrays and free them now, rather than
        when Numba's deallocation queue next fills."""
        handle.archive_dev.clear()
        handle.device_arrays.clear()
        handle.candidates.clear()
        handle.chains = None
        handle.walk_kernel = None
        import gc
        gc.collect()
        cuda.current_context().deallocations.clear()

    @staticmethod
    def _walker_wave() -> int:
        """Walkers this device holds resident at once.

        One walker is one block, and throughput rises with the walker count only
        until every walker is resident, so the count a survey is fitted to is
        rounded to this.  The figure comes from the multiprocessor count and the
        register file, both read off the device here, against the block size and
        the register count the walk kernel is pinned to.
        """
        device = cuda.get_current_device()
        return walker_wave(device.MULTIPROCESSOR_COUNT,
                           device.MAX_REGISTERS_PER_MULTIPROCESSOR,
                           device.MAX_THREADS_PER_MULTI_PROCESSOR)

    def _allocate(self, ctx: RunContext, params, common: dict,
                  n_restored: int) -> CudaHandle:
        """Allocate the chains, the device archive and the buffers.

        This compiles the walk kernel for the model's state count.  It runs no
        survey work.
        """
        from hifuku.anchor_triangle import trilateration_arrays
        from hifuku.gpu_walk import _walk_kernel_for, chart_metric
        from hifuku.walk_state import state_dim

        r1, r2, r3 = common["anchors"]
        canon_seeds = common["canon_seeds"]
        n_off, n_side, grid_lo, sink = common["grid"]
        model, triangle = ctx.model, ctx.triangle
        M, K = params.n_walkers, params.walk_steps

        # The niche allocation and the candidate buffers are counted alongside
        # the walkers, so this check and the fit in ``fit`` agree about what
        # this run costs.  A shape that reaches here unfitted was stated by the
        # caller, and a stated shape that does not fit is refused rather than
        # lowered.
        free_bytes, _total = cuda.current_context().get_memory_info()
        require_supported_leaf_count(
            common["n_leaves"], free_bytes, M,
            int(ctx.alignment.patterns.shape[1]), int(model.n_states),
            n_niche=n_side * n_side + 1, walk_steps=K,
            unified=self.caps.unified_memory)

        # Every walker is overwritten from the archive at the head of each pass,
        # so these starting trees fix the array shapes rather than the search.
        start = [canon_seeds[i % len(canon_seeds)] for i in range(M)]
        chains = init_chain_trees_2d(
            start,
            anchor_ref1=r1, anchor_ref2=r2, anchor_ref3=r3,
            global_seed=params.seed, alignment=ctx.alignment, model=model,
        )

        sdim = state_dim(chains.n_nodes)

        # The anchor table of a quartet chart goes to the device with the
        # chart data.  The walkers are placed with the anchor distances on
        # the placement taxa of the gene.
        chart = chart_metric(triangle, canon_seeds[0], ctx.taxon_table, M,
                             placement=common["placement"], cell=params.cell)
        A_inv, Mbary_inv, rhs_off, P3_arr = trilateration_arrays(chart.triangle)
        device_arrays = {
            "model_U": cuda.to_device(model.U.astype(np.float64)),
            "model_eigvals": cuda.to_device(model.eigvals.astype(np.float64)),
            "model_inv_sqrt_pi": cuda.to_device(model.inv_sqrt_pi.astype(np.float64)),
            "model_sqrt_pi": cuda.to_device(model.sqrt_pi.astype(np.float64)),
            "freqs": cuda.to_device(model.freqs.astype(np.float64)),
            "weights": cuda.to_device(ctx.alignment.weights.astype(np.float64)),
            "A_inv": cuda.to_device(A_inv),
            "Mbary_inv": cuda.to_device(Mbary_inv),
            "rhs_off": cuda.to_device(rhs_off),
            "P3": cuda.to_device(P3_arr),
            "metric_w": np.float64(chart.metric_w),
            "quartet": chart.quartet.args(),
        }

        n_cand = M * K
        candidates = {
            "niche": cuda.device_array(n_cand, dtype=np.int32),
            "fit": cuda.device_array(n_cand, dtype=np.float32),
            "place": cuda.device_array((n_cand, 3), dtype=np.float64),
            "state": cuda.device_array((n_cand, sdim), dtype=np.float32),
            # Where placement resolves each candidate's cell to a pool slot.
            "slot": cuda.device_array(n_cand, dtype=np.int32),
            # The fields the move tally reads.  The walk writes the move type,
            # the validity flag and the parent fitness; placement writes the
            # outcome and the fixed-point gain.
            "move": cuda.device_array(n_cand, dtype=np.int32),
            "flag": cuda.device_array(n_cand, dtype=np.int32),
            "parent_fit": cuda.device_array(n_cand, dtype=np.float32),
            "outcome": cuda.device_array(n_cand, dtype=np.int32),
            "gain": cuda.device_array(n_cand, dtype=np.int64),
        }

        # The grid says which cells are occupied and costs four bytes a cell.
        # The pool holds the trees, so it is what a large archive costs, and it
        # is sized to what this run can reach: one niche for each seed, one for
        # each elite a resume restores, and one for each variation the budget
        # makes, since a variation writes one candidate and a candidate occupies
        # at most one niche that was empty.  A leg's budget can be far smaller
        # than what the legs before it found, so the restored elites are counted
        # on their own.  The grid and what the walkers leave bound it from above.
        n_niche = n_side * n_side + 1
        capacity = fit_archive_capacity(
            free_bytes, common["n_leaves"],
            int(ctx.alignment.patterns.shape[1]), int(model.n_states),
            n_walkers=M, n_niche=n_niche, walk_steps=K,
            n_reachable=(params.variation_budget + len(canon_seeds)
                         + n_restored),
            unified=self.caps.unified_memory)

        return CudaHandle(
            **common, chains=chains,
            archive_dev=new_device_archive(n_niche, capacity, sdim),
            device_arrays=device_arrays,
            walk_kernel=_walk_kernel_for(model.n_states, chart.is_quartet),
            candidates=candidates,
        )

    # -- the engine -------------------------------------------------------

    def _place(self, handle: CudaHandle, niches, fits, states, places) -> None:
        place_candidates(
            handle.archive_dev,
            cuda.to_device(niches), cuda.to_device(fits),
            cuda.to_device(states), cuda.to_device(places),
            cuda.device_array(len(niches), dtype=np.int32), handle.grid[3],
        )

    def _launch(self, handle: CudaHandle, slots, parent_niches,
                logl_floor: float, top_band: float) -> None:
        """Queue one walk, one placement and one move tally per pass."""
        params = handle.params
        M, K = params.n_walkers, params.walk_steps
        d_assigns = cuda.to_device(slots)
        d_parent_niche = cuda.to_device(parent_niches)

        ct = handle.chains
        da = handle.device_arrays
        cand = handle.candidates
        n_off, n_side, _grid_lo, sink = handle.grid
        from hifuku.walk_state import EMPTY_FITNESS, bin_frame
        bin_origin, bin_offset = bin_frame(params.origin, n_off)

        # The timer wraps the launches and nothing else.  An event takes its
        # timestamp when the device reaches it, so including host work here
        # would measure the device sitting idle between launches.
        with self.device_work:
            for bi in range(slots.shape[0]):
                handle.walk_kernel[M, _CUDA_BLOCK_SIZE](
                    d_assigns[bi], handle.archive_dev["state"],
                    handle.archive_dev["fitness"],
                    ct.parent, ct.left_child, ct.right_child, ct.edge_len,
                    ct.node_order, ct.node_order_pos, ct.subtree_leaf_cnt,
                    ct.rng_state,
                    ct.d_ref_hashes_1, ct.d_ref_lengths_1,
                    ct.d_ref_hashes_2, ct.d_ref_lengths_2,
                    ct.d_ref_hashes_3, ct.d_ref_lengths_3,
                    ct.d_leaf_value_1, ct.d_leaf_value_2, ct.d_leaf_value_3,
                    ct.partials, ct.P_mat, ct.scratch, ct.scratch_log_scale,
                    ct.leaf_global_idx, ct.clade_value, ct.run_len,
                    ct.graft_below, ct.dfs_nd, ct.dfs_ph, ct.canon_of,
                    da["model_U"], da["model_eigvals"], da["model_inv_sqrt_pi"],
                    da["model_sqrt_pi"], da["freqs"], da["weights"],
                    da["A_inv"], da["Mbary_inv"], da["rhs_off"], da["P3"],
                    np.float64(ct.C1), np.float64(ct.C2), np.float64(ct.C3),
                    da["metric_w"],
                    cand["niche"], cand["fit"], cand["place"], cand["state"],
                    cand["move"], cand["flag"], cand["parent_fit"],
                    np.int32(K), np.int32(ct.n_leaves), np.int32(ct.n_nodes),
                    np.int32(ct.n_internal), np.int32(ct.n_patterns),
                    np.int32(ct.n_ref1), np.int32(ct.n_ref2),
                    np.int32(ct.n_ref3),
                    np.int32(ct.n_shared1), np.int32(ct.n_shared2),
                    np.int32(ct.n_shared3),
                    np.float64(params.sigma_slide),
                    np.float64(params.scale_width),
                    *(np.float64(t) for t in params.move_thresholds),
                    np.float64(bin_origin), np.int32(bin_offset),
                    np.float64(params.cell), np.int32(n_side),
                    np.int32(sink), np.float32(EMPTY_FITNESS),
                    np.float64(logl_floor),
                    *da["quartet"],
                )
                place_candidates(handle.archive_dev, cand["niche"],
                                 cand["fit"], cand["state"], cand["place"],
                                 cand["slot"], sink,
                                 cand_outcome=cand["outcome"],
                                 cand_gain=cand["gain"])
                n_cand = cand["move"].size
                tally_moves[(n_cand + _CUDA_BLOCK_SIZE - 1)
                            // _CUDA_BLOCK_SIZE, _CUDA_BLOCK_SIZE](
                    cand["move"], cand["flag"], cand["outcome"], cand["gain"],
                    cand["parent_fit"], cand["niche"], d_parent_niche[bi],
                    np.int32(K), np.int32(n_side),
                    np.float64(handle.last_best), np.float64(top_band),
                    handle.archive_dev["stat_moves"])

    def sync(self) -> None:
        """Wait for the queued passes to finish."""
        cuda.synchronize()

    def _n_slots(self, handle: CudaHandle) -> int:
        return occupied_slots(handle.archive_dev)

    def _read_pool(self, handle: CudaHandle, name: str, lo: int, hi: int):
        return handle.archive_dev[name][lo:hi].copy_to_host()

    def _each_state(self, handle: CudaHandle, slots):
        return _each_state(handle.archive_dev["state"], slots)

    def _counters(self, handle: CudaHandle) -> tuple:
        dev = handle.archive_dev
        return (float(dev["stat_gain"].copy_to_host()[0]),
                float(dev["stat_best"].copy_to_host()[0]),
                dev["stat_moves"].copy_to_host())

    def _set_counters(self, handle: CudaHandle, gain: float, moves) -> None:
        dev = handle.archive_dev
        dev["stat_gain"].copy_to_device(np.array([gain], dtype=np.float64))
        if moves is not None:
            tally = dev["stat_moves"]
            tally.copy_to_device(
                np.array(moves, dtype=np.int64).reshape(tally.shape))

    def _min_occupied(self, handle: CudaHandle) -> float:
        return min_occupied_fitness(handle.archive_dev)

    def _dropped(self, handle: CudaHandle) -> int:
        return saturated(handle.archive_dev)

    def _capacity(self, handle: CudaHandle) -> int:
        return handle.archive_dev["capacity"]

    def _walker_rng(self, handle: CudaHandle) -> np.ndarray:
        device = handle.chains.rng_state.copy_to_host()
        return np.stack([device["s0"], device["s1"]], axis=1)

    def _set_walker_rng(self, handle: CudaHandle, words) -> None:
        d_state = handle.chains.rng_state
        live = np.empty(d_state.shape, dtype=d_state.dtype)
        live["s0"] = words[:, 0]
        live["s1"] = words[:, 1]
        d_state.copy_to_device(live)
