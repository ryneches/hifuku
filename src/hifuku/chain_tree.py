"""
Mutable flat-packed chain trees for the GPU-resident tree-space survey.

Each of M chains holds its own tree topology and branch-score scalars as parallel
arrays indexed [chain, node]. Device functions (NNI, branch_slide, branch_scale,
SPR) mutate these arrays in-place from thread 0 of the walk kernel.

Design notes
------------
- Branch-score scalars: A = sum(l_v^2) and B = sum(l_v * r_v), where r_v is
  the anchor's length for the split at v (looked up from
  d_ref_hashes/d_ref_lengths at init; updated on topology changes).  With C the
  anchor's squared length, the length term of the metric is 1 - B / sqrt(A C).
  Ref: hifuku.metric, kuhner1994branch.
- Incremental updates: branch_slide O(1), branch_scale O(1), NNI O(n) DFS,
  SPR O(n^2) full recompute.
- node_order[m, i, :] = [node, lc, rc] in post-order.  Rebuilt by DFS after NNI
  (to handle the case where the changed node is internal) and SPR.
- node_order_pos[m, v] = i such that node_order[m, i, 0] == v; O(1) lookup.
- Per-walker scratch arrays in device global memory for the tree walks,
  sized with the tree rather than at compile time.

The state also carries partials, P_mat, log_scale, log_L, and scratch arrays.
The walk kernel runs a full Felsenstein into scratch each step.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numba
import numpy as np
from numba import cuda
from numba.cuda.random import (
    create_xoroshiro128p_states,
    xoroshiro128p_next,
)

from hifuku.alignment import Alignment
from hifuku.pruning import _tip_partials_dna, _tip_partials_aa
from hifuku.constants import (
    _BOX_MULLER_U_FLOOR,
    _UNIT_FLOAT32_SCALE,
    _MIN_SPLIT_EDGE,
    _RESCALE_THRESHOLD,
    _SITE_L_FLOOR,
    _N_THREADS,
    _WALK_MAX_REGISTERS,
    ARCHIVE_WALK_M,
    DEVICE_MEMORY_HEADROOM,
    DEVICE_POOL_RESERVE_FRACTION,
    DEVICE_WALK_WAVES,
)
from hifuku.substitution import EigenDecomp
from hifuku.tree_io import HifukuTree


# ---------------------------------------------------------------------------
# Split identity, on the device.
#
# An edge cuts the taxa in two, and that bipartition is what a tree is compared
# by.  A chain names its own splits, as ``HifukuTree`` does on the host, and
# these mirror the host functions of the same name in ``tree_io``: the host and
# the device key the same splits, so a change to one is a change to both.  The
# metric reads these values against a reference table; it does not decide what
# they are.

@cuda.jit(device=True)
def leaf_value_device(g: numba.int32) -> numba.uint64:
    """Split value of one global leaf index; matches ``tree_io.leaf_value``.

    The SplitMix64 finalizer.  Taxon indices are small and consecutive, and one
    round of arithmetic over such an index leaves the results in a narrow band,
    where clades built from them collide.
    """
    z = numba.uint64(g) + numba.uint64(0x9E3779B97F4A7C15)
    z = (z ^ (z >> numba.uint64(30))) * numba.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> numba.uint64(27))) * numba.uint64(0x94D049BB133111EB)
    return z ^ (z >> numba.uint64(31))


@cuda.jit(device=True)
def combine_leaf_values_device(accumulated: numba.uint64,
                               value: numba.uint64) -> numba.uint64:
    """Add one leaf's value into a clade's; matches ``combine_leaf_values``.

    Addition modulo 2**64 rather than exclusive-or.  Exclusive-or is addition
    without carry and so is linear over GF(2), which lets two distinct clades
    reach the same value.  Zero is the identity either way, which is what lets a
    leaf outside a shared taxon set contribute nothing.

    Ref: clarke2003incremental (Corollary 1 for the exclusive-or construction
         and the collisions it admits; Corollary 2 for the additive one).
    """
    return accumulated + value


@cuda.jit(device=True)
def complement_value_device(full: numba.uint64,
                            part: numba.uint64) -> numba.uint64:
    """The value of the taxa a clade leaves out; matches ``complement_value``."""
    return full - part


@cuda.jit(device=True)
def fill_clade_value_device(m, node_order, n_leaves, n_nodes, leaf_global_idx,
                            clade_value):
    """Fill ``clade_value[m, v]`` for every node of chain ``m``.

    The entry of a node combines the per-leaf values below it.  A leaf holds its
    own value, and an internal node combines the two below it, so one post-order
    pass fills the tree.  ``node_order`` lists the internal nodes with each
    child before its parent and the root last, which is that order.

    The cost is linear in the node count.  Reading the same quantity by
    descending each subtree costs the subtree size, which over a whole tree is
    the square of the taxon count.

    The root covers every leaf, so ``clade_value[m, n_nodes - 1]`` is the whole
    taxon set, the value a split key needs to name a bipartition.

    Thread 0 only.
    """
    for i in range(n_leaves):
        clade_value[m, i] = leaf_value_device(numba.int32(leaf_global_idx[i]))
    for i in range(node_order.shape[1]):
        v = numba.int32(node_order[m, i, 0])
        lc = numba.int32(node_order[m, i, 1])
        rc = numba.int32(node_order[m, i, 2])
        clade_value[m, v] = combine_leaf_values_device(clade_value[m, lc],
                                                       clade_value[m, rc])


@cuda.jit(device=True)
def masked_sweep_device(m, node_order, edge_len, leaf_value, n_leaves,
                        clade_value, run_len):
    """Fill the masked clade value and the run length of chain ``m``.  Thread 0.

    ``leaf_value`` holds a leaf's split value, or zero for a leaf outside the
    taxa a reference shares with the tree.  Zero is the identity of the
    combining rule, so ``clade_value[m, v]`` comes out equal to the value below
    the matching node of the restricted tree.  That is what lets one tree be
    read against three references that each share a different subset of its
    taxa, without building three subtrees.

    Restriction removes a node of degree two and adds its length to the
    survivor, so several edges of the whole tree carry one split of the
    restricted tree.  Those edges are exactly a run of nodes whose masked value
    does not change: a node continues the run of the one child whose value
    matches its own, and the other child holds none of the shared taxa.
    ``run_len[m, v]`` is the total length from the foot of the run up to ``v``,
    so the node that heads a run carries the restricted split's whole length.

    One post-order pass fills both.  ``node_order`` lists the internal nodes
    with each child before its parent and the root last, which is that order.

    Ref: kuhner1994branch (the split-length vector a branch score compares).
    """
    for i in range(n_leaves):
        clade_value[m, i] = leaf_value[i]
        run_len[m, i] = edge_len[m, i]
    for i in range(node_order.shape[1]):
        v = numba.int32(node_order[m, i, 0])
        lc = numba.int32(node_order[m, i, 1])
        rc = numba.int32(node_order[m, i, 2])
        x_l = clade_value[m, lc]
        x_r = clade_value[m, rc]
        x = combine_leaf_values_device(x_l, x_r)
        clade_value[m, v] = x
        run = numba.float32(0.0)
        if x_l != numba.uint64(0) and x_l == x:
            run = run_len[m, lc]
        elif x_r != numba.uint64(0) and x_r == x:
            run = run_len[m, rc]
        run_len[m, v] = edge_len[m, v] + run


# ---------------------------------------------------------------------------
# Host-side helpers (used only during initialization)

def chain_bytes_per_walker(n_leaves: int, n_patterns: int, n_states: int) -> int:
    """Device memory one walker needs for a tree of this size.

    The Felsenstein partials dominate. A walker holds them twice, once for the
    tree it carries and once as scratch for the tree it proposes, and each copy
    holds one float32 per node, state and pattern. The transition matrices add
    one float32 per node and state pair. The per-node index and scratch arrays
    are small beside those.
    """
    n_nodes = 2 * n_leaves - 1
    partials = 2 * n_nodes * n_states * n_patterns * 4
    p_mat = n_nodes * n_states * n_states * 4
    per_node = n_nodes * 64          # index, reference-length and scratch rows
    return partials + p_mat + per_node


def state_dim(n_nodes: int) -> int:
    """Length of the flat float32 state vector for a tree with ``n_nodes`` nodes.

    The vector holds the parent, both children and the edge length of every
    node. It is the form a tree takes in an archive niche and in a candidate
    buffer, so it also fixes what those cost.
    """
    return 4 * n_nodes


def archive_slot_bytes(n_leaves: int) -> int:
    """Device memory one occupied niche or one candidate takes.

    A slot of the elite pool holds the flat tree state and the scalars beside
    it: the fitness and the niche it belongs to at four bytes each, and the
    packed reduction scratch and the out-of-plane residual at eight bytes each.
    A candidate holds the same state with its niche index, fitness, residual and
    resolved slot, which come to 20 bytes. One figure serves both, and it is
    the larger one.

    This is the cost of a niche that something is in. What an empty cell of the
    grid costs is :func:`index_bytes`, which is smaller by four orders of
    magnitude, and the difference between the two is what decides how fine the
    grid can be.
    """
    return 4 * state_dim(2 * n_leaves - 1) + 24


def resident_blocks_per_sm(regs_per_sm: int, threads_per_sm: int,
                           block_size: int = _N_THREADS,
                           regs_per_thread: int = _WALK_MAX_REGISTERS) -> int:
    """Walk-kernel blocks one multiprocessor holds at once.

    A multiprocessor runs a block only when it has registers and thread slots
    for all of it, so two limits apply and the smaller one binds. The walk
    kernel is compiled with its register count pinned, which is what makes this
    arithmetic rather than a measurement: the pinned count and the block size
    are known before any kernel is compiled, so a survey can be sized before it
    allocates anything.

    On an NVIDIA GB10 the registers bind. 65536 registers a multiprocessor over
    128 registers a thread and 128 threads a block give four blocks, against the
    twelve the 1536 thread slots would allow.
    """
    by_registers = regs_per_sm // max(1, regs_per_thread * block_size)
    by_threads = threads_per_sm // max(1, block_size)
    return max(1, min(by_registers, by_threads))


def walker_wave(sm_count: int, regs_per_sm: int, threads_per_sm: int,
                block_size: int = _N_THREADS,
                regs_per_thread: int = _WALK_MAX_REGISTERS) -> int:
    """Walkers the device holds resident at once.

    One walker is one block, so this is the multiprocessor count times the
    blocks one multiprocessor holds. It is the quantum of walk throughput: the
    walkers of one wave run concurrently, and a walker beyond the wave waits for
    a place, which costs a second wave however few walkers are in it.

    Measured on an NVIDIA GB10, whose wave is 192, over the archaeal RNA
    polymerase markers: 192 walkers take 1.086 s a pass and 193 take 1.339 s,
    a fifth more time for a two-hundredth more work. Within a wave the cost is
    far from proportional, 48 walkers taking 0.595 s against 1.100 s for 192,
    so a partial wave is worth filling and is never worth crossing.
    """
    return max(1, int(sm_count)) * resident_blocks_per_sm(
        regs_per_sm, threads_per_sm, block_size, regs_per_thread)


def round_down_to_wave(n_walkers: int, wave: int) -> int:
    """*n_walkers* rounded down to a whole number of waves.

    A count below one wave is returned unchanged. Every one of those walkers is
    resident, so there is no second wave to avoid and the largest count the
    memory allows is the fastest one the device can run.
    """
    if wave <= 0 or n_walkers < wave:
        return int(n_walkers)
    return (int(n_walkers) // wave) * wave


#: Bytes one cell of the grid index takes: an int32 slot id, or -1 when empty.
_INDEX_BYTES_PER_CELL = 4


def index_bytes(n_cells: int) -> int:
    """Device memory the grid index takes for this many cells.

    The grid says which cells are occupied and where each one's elite lives. It
    holds a slot id and not a tree, so a cell costs four bytes whatever the
    taxon count, and refining the grid costs the index alone.

    This is the whole reason a survey can be run at a cell fine enough to
    explore. One nearest-neighbor interchange moves a tree by ``w / (2 d h
    (m - 3))`` in chart coordinates, which falls as one over the taxon count, so
    the cell has to follow it down. A cell that stored a tree would cost 64.9 KB
    over a few thousand taxa and put that refinement out of reach.
    """
    return int(n_cells) * _INDEX_BYTES_PER_CELL


def init_staging_bytes(n_leaves: int, n_patterns: int, n_states: int) -> int:
    """Host memory the initializer holds while it fills the device arrays.

    :func:`init_chain_trees_2d` writes the partials to the device one walker at
    a time. What it holds on the host is one walker's partials, one zeroed
    buffer it fills the proposal scratch from, the tip partials both are built
    over, and one transition-matrix set. The figure does not grow with the
    walker count, which is what lets a survey be sized to the device.

    On a device that shares the host's memory this is drawn from the same pool
    as the device arrays. On a discrete card it is not.
    """
    n_nodes = 2 * n_leaves - 1
    one_copy = n_nodes * n_states * n_patterns * 4
    tips = n_leaves * n_states * n_patterns * 4
    p_mat = n_nodes * n_states * n_states * 4
    return 2 * one_copy + tips + p_mat


def device_bytes_needed(n_leaves: int, n_patterns: int, n_states: int,
                        n_walkers: int, walk_steps: int, n_niche: int,
                        capacity: int, *, unified: bool = False) -> int:
    """Device memory a survey of this shape allocates.

    Four costs, of different kinds.

    The grid index follows the cell count and nothing else: four bytes a cell,
    whatever the taxon count and whatever the survey finds.

    The elite pool follows ``capacity``, the occupied niches the archive can
    hold. This is where the trees live, so it is the large term, and it is
    bounded by a count rather than by the size of the grid.

    Seeding the archive builds a second chain set over the seed trees, which is
    one more walker alive beside the rest.

    The walkers are the variable cost, each carrying its Felsenstein partials
    and ``walk_steps`` candidate slots. ``unified`` adds what the initializer
    holds on the host, which counts against the same pool on a device that
    shares the host's memory. See :func:`init_staging_bytes`.

    The total is the named allocations and nothing else. Measured against a run
    on an NVIDIA GB10 it is 2% below what the device actually gives out, which
    ``DEVICE_MEMORY_HEADROOM`` covers along with the CUDA context and the
    allocator's own rounding.
    """
    slot = archive_slot_bytes(n_leaves)
    one_walker = chain_bytes_per_walker(n_leaves, n_patterns, n_states)
    per_walker = one_walker + walk_steps * slot
    staging = (init_staging_bytes(n_leaves, n_patterns, n_states)
               if unified else 0)
    return (index_bytes(n_niche) + int(capacity) * slot
            + one_walker + n_walkers * per_walker + staging)


def pool_reserve_slots(
        n_reachable: int, n_niche: int,
        fraction: float = DEVICE_POOL_RESERVE_FRACTION) -> int:
    """Elite slots to hold back for the pool before the walkers are fitted.

    A fraction of what the run could reach, and never more than the grid holds
    or the run can occupy. The fraction is below one because a survey finds
    fewer elites than it makes variations, by a margin that widens as it runs.
    See ``DEVICE_POOL_RESERVE_FRACTION``.

    This is a floor. A gene whose walkers are cheap still ends with a pool sized
    to what :func:`fit_archive_capacity` finds room for, which is larger.
    """
    if n_reachable <= 0:
        return 0
    return max(1, min(int(n_niche), int(n_reachable),
                      int(n_reachable * fraction)))


def fit_archive_capacity(free_bytes: int, n_leaves: int, n_patterns: int,
                         n_states: int, *, n_walkers: int, n_niche: int,
                         walk_steps: int = 1, unified: bool = False,
                         n_reachable: int = 0,
                         headroom: float = DEVICE_MEMORY_HEADROOM) -> int:
    """Occupied niches the archive can hold once everything else is placed.

    Three bounds apply, and the smallest one is the answer.

    ``n_reachable`` is how many niches this run could occupy at the very most:
    one for each seed, and one for each variation it is budgeted to make, since
    a variation writes one candidate and a candidate occupies at most one niche
    that was empty. It is a bound on the survey rather than on the machine, and
    at survey scale it is the one that binds. Elite counts grow very nearly in
    proportion to the variations made, measured over the archaeal RNA polymerase
    markers as an exponent of 0.94 and 0.98 on the variation count, so a pool
    sized to the grid instead would be allocated some four orders of magnitude
    larger than anything the run can fill. A ``n_reachable`` of zero leaves this
    bound out, which is what a caller that does not know the budget passes.

    ``n_niche`` is the grid: a survey cannot occupy more niches than there are
    cells.

    What memory allows is the third. The walkers are sized before this, because
    a survey with no walkers finds nothing to store, so what is left after them,
    the grid index and the staging is what the pool may take.

    Raises
    ------
    ValueError
        If nothing is left for even one elite, naming the costs that consumed
        the budget so a caller can see which one to lower.
    """
    budget = int(free_bytes * headroom)
    spent = device_bytes_needed(n_leaves, n_patterns, n_states, n_walkers,
                                walk_steps, n_niche, 0, unified=unified)
    slot = archive_slot_bytes(n_leaves)
    room = budget - spent

    if room < slot:
        raise ValueError(
            f"this run leaves no capacity for the elite archive on a device "
            f"with {free_bytes / 2**30:.1f} GiB free. Over {n_leaves} taxa at "
            f"{n_patterns} patterns, {n_walkers} walkers and a grid of "
            f"{n_niche} cells already need {spent / 2**30:.1f} GiB against a "
            f"budget of {budget / 2**30:.1f} GiB, and one elite needs a "
            f"further {slot / 2**20:.1f} MiB. Lower n_walkers, raise cell to "
            f"shrink the grid, or use fewer taxa.")

    wanted = n_niche if n_reachable <= 0 else min(n_niche, n_reachable)
    return int(max(1, min(wanted, room // slot)))


def max_supported_leaf_count(free_bytes: int, n_walkers: int, n_patterns: int,
                             n_states: int,
                             headroom: float = DEVICE_MEMORY_HEADROOM,
                             *, n_niche: int = 0, walk_steps: int = 1,
                             unified: bool = False) -> int:
    """Largest leaf count that fits in *free_bytes* of device memory.

    The cost of a run grows with the leaf count, so this inverts
    :func:`device_bytes_needed`. ``n_niche`` at its default of zero leaves the
    archive out and counts the walkers alone, which answers the question a
    caller asks when it wants the taxon count a walker budget admits.
    """
    budget = int(free_bytes * headroom)
    lo, hi = 4, 1 << 22
    while lo < hi:
        mid = (lo + hi + 1) // 2
        # The pool is sized after the walkers, so it is left out here.
        need = device_bytes_needed(mid, n_patterns, n_states, n_walkers,
                                   walk_steps, n_niche, 0, unified=unified)
        if need <= budget:
            lo = mid
        else:
            hi = mid - 1
    return lo


def require_supported_leaf_count(n_leaves: int, free_bytes: int, n_walkers: int,
                                 n_patterns: int, n_states: int,
                                 *, n_niche: int = 0, walk_steps: int = 1,
                                 unified: bool = False) -> None:
    """
    Check that the device holds this many walkers over a tree of this size.

    The limit is the memory of the device the survey runs on. Nothing in the
    kernels fixes a leaf count, because every per-walker buffer is allocated
    with the tree.

    This is the path a caller reaches by naming a walker count. A caller that
    leaves the count to the device calls :func:`fit_walker_count` instead, which
    answers with a count rather than a refusal.

    Parameters
    ----------
    n_leaves : int
        Leaf count of the tree the caller wants to survey.
    free_bytes : int
        Free device memory at the time of the call.
    n_walkers, n_patterns, n_states : int
        Shape of the run, which sets what one walker costs.
    n_niche, walk_steps : int
        Niches in the device allocation and moves each walker makes per pass.
        Zero niches counts the walkers alone.
    unified : bool
        True when the device shares the host's memory, so that what the
        initializer stages on the host counts against the same pool.

    Raises
    ------
    ValueError
        If the run does not fit, with the leaf count and the walker count that
        would.
    """
    need = device_bytes_needed(n_leaves, n_patterns, n_states, n_walkers,
                               walk_steps, n_niche, 0, unified=unified)
    budget = int(free_bytes * DEVICE_MEMORY_HEADROOM)
    if need <= budget:
        return
    fits = max_supported_leaf_count(free_bytes, n_walkers, n_patterns, n_states,
                                    n_niche=n_niche, walk_steps=walk_steps,
                                    unified=unified)
    one_walker = chain_bytes_per_walker(n_leaves, n_patterns, n_states)
    fixed = index_bytes(n_niche) + one_walker
    if unified:
        fixed += init_staging_bytes(n_leaves, n_patterns, n_states)
    per = one_walker + walk_steps * archive_slot_bytes(n_leaves)
    walkers_that_fit = max(1, (budget - fixed) // max(1, per))
    raise ValueError(
        f"this run needs {need / 2**30:.1f} GiB of device memory and the device "
        f"has {free_bytes / 2**30:.1f} GiB free. The run is {n_walkers} walkers "
        f"over {n_leaves} taxa at {n_patterns} patterns. This device holds "
        f"{fits} taxa at that walker count, or {walkers_that_fit} walkers at "
        f"this taxon count. Lower n_walkers, use fewer taxa, or run the survey "
        f"on the host engine with device='cpu'.")


def fit_walker_count(free_bytes: int, n_leaves: int, n_patterns: int,
                     n_states: int, *, n_niche: int, walk_steps: int = 1,
                     ceiling: int = ARCHIVE_WALK_M,
                     headroom: float = DEVICE_MEMORY_HEADROOM,
                     unified: bool = False, wave: int = 0,
                     waves: int = DEVICE_WALK_WAVES,
                     reserve_bytes: int = 0) -> int:
    """Walkers this device holds for a gene of this shape.

    The costs that no walker count reduces are subtracted first: the niche
    allocation, on a device that shares the host's memory what the initializer
    stages there, and ``reserve_bytes``, the room the elite pool is to be left.
    What remains divides by the cost of one walker.

    The reserve is what keeps a gene from starving its own output. Walkers and
    elites come from one pool of memory, and a gene whose walkers are expensive
    will take all of it and leave the survey nowhere to put what it finds. See
    ``DEVICE_POOL_RESERVE_FRACTION`` for the part of a budget this is set from
    and the measurements behind it.

    Two limits then apply to what memory allows, and the smaller one binds.

    The first is the wave. Walk throughput rises with the walker count only
    until the device is holding every walker at once, and a walker past that
    point waits for a place and drags a second wave behind it. A count is
    therefore capped at ``waves`` whole waves and rounded down to a wave, so no
    run pays for a wave it has almost nothing to put in. See :func:`walker_wave`
    for the measurements and :func:`round_down_to_wave` for the rounding, which leaves
    a count below one wave alone. A ``wave`` of zero turns this off, which is
    what a caller that does not know the device passes.

    The second is ``ceiling``, a stated count that no measurement raises. A
    device with room for more still runs it, so a gene that already fits keeps
    the shape it has run at and its results stay comparable with earlier
    surveys. The fit only ever scales down.

    Memory left over after both limits is not spent on walkers. It is left
    unallocated, which shortens the allocation the run makes before its first
    pass and leaves the elite pool the room it is bounded to need.

    Parameters
    ----------
    free_bytes : int
        Free device memory at the time of the call.
    n_leaves, n_patterns, n_states : int
        Shape of the gene under survey.
    n_niche : int
        Niches in the device allocation, from the cell size and the extent.
    walk_steps : int
        Moves each walker makes per pass. Each move holds a candidate slot.
    ceiling : int
        Largest count to return.
    headroom : float
        Fraction of free memory the run may allocate.
    unified : bool
        True when the device shares the host's memory.
    wave : int
        Walkers the device holds resident at once, from :func:`walker_wave`.
        Zero leaves the count unquantized.
    waves : int
        Whole waves to aim for when ``wave`` is given.
    reserve_bytes : int
        Room to leave the elite pool. Zero fits the walkers to everything the
        budget holds, which is what a caller that does not know the pool's size
        passes.

    Raises
    ------
    ValueError
        If the device holds neither the niche allocation nor one walker beside
        it, naming both costs so that a caller can see which one to lower.
    """
    budget = int(free_bytes * headroom)
    slot = archive_slot_bytes(n_leaves)
    staging = (init_staging_bytes(n_leaves, n_patterns, n_states)
               if unified else 0)
    one_walker = chain_bytes_per_walker(n_leaves, n_patterns, n_states)
    # The grid index, the host staging, and the chain set that seeding builds
    # over the seed trees: none of the three falls as walkers are dropped.  The
    # pool's reserve is held out below rather than here, because it is the one
    # cost that gives way when the alternative is a run with no walkers.
    fixed = index_bytes(n_niche) + staging + one_walker
    per_walker = one_walker + walk_steps * slot

    if fixed + per_walker > budget:
        shared = (" The device shares the host's memory, so the buffers the "
                  f"initializer stages there, {staging / 2**30:.1f} GiB, come "
                  "out of the same pool." if unified else "")
        raise ValueError(
            f"this run does not fit on a device with "
            f"{free_bytes / 2**30:.1f} GiB free, at any walker count. Over "
            f"{n_leaves} taxa at {n_patterns} patterns the fixed costs need "
            f"{fixed / 2**30:.1f} GiB and one walker needs a further "
            f"{per_walker / 2**30:.1f} GiB, against a budget of "
            f"{budget / 2**30:.1f} GiB.{shared} Raise cell or lower extent to "
            f"shrink the grid index, use fewer taxa, or run the survey on the "
            f"host engine with device='cpu'.")

    # The reserve yields to the run.  A device that cannot hold the reserve and
    # a walker beside it keeps the walker, because a survey that cannot walk
    # finds nothing to keep room for.  The refusal above has already ruled out
    # the case where not even one walker fits.
    reserve = max(0, int(reserve_bytes))
    if fixed + reserve + per_walker > budget:
        reserve = budget - fixed - per_walker

    # The ceiling applies before the rounding, so that what the rounding sees is
    # the count this run may actually reach and the answer stays a whole number
    # of waves.  Rounding first and then capping would give back a count that is
    # neither the ceiling's nor a wave's.
    affordable = min(ceiling, (budget - fixed - reserve) // per_walker)
    if wave > 0:
        affordable = round_down_to_wave(
            min(affordable, wave * max(1, waves)), wave)
    return max(1, affordable)


def _patristic(parent: np.ndarray, edge_len: np.ndarray, i: int, j: int) -> float:
    """Patristic distance between leaves i and j via parent-path walk."""
    anc: dict[int, float] = {}
    k, d = i, 0.0
    while k != -1:
        anc[k] = d
        el = float(edge_len[k])
        d += el if math.isfinite(el) else 0.0
        k = int(parent[k])
    k, d = j, 0.0
    while k not in anc:
        el = float(edge_len[k])
        d += el if math.isfinite(el) else 0.0
        k = int(parent[k])
    return anc[k] + d


def _build_node_order(tree: HifukuTree) -> tuple[np.ndarray, np.ndarray]:
    """
    Build node_order (n_internal, 3) int32 and node_order_pos (n_nodes,) int32.

    node_order[i] = [node, lc, rc] in post-order (non-root internals first,
    root last).
    """
    n = tree.n_nodes
    n_internal = n - tree.n_leaves
    order = np.empty((n_internal, 3), dtype=np.int32)
    pos = np.full(n, -1, dtype=np.int32)

    for idx, k in enumerate(tree.node_order):
        order[idx, 0] = k
        order[idx, 1] = int(tree.left_child[k])
        order[idx, 2] = int(tree.right_child[k])
        pos[k] = idx
    # Root
    r = tree.root
    idx = len(tree.node_order)
    order[idx, 0] = r
    order[idx, 1] = int(tree.left_child[r])
    order[idx, 2] = int(tree.right_child[r])
    pos[r] = idx
    return order, pos


def _build_subtree_leaf_cnt(tree: HifukuTree) -> np.ndarray:
    """subtree_leaf_cnt[v] = number of leaves in subtree(v), int32 (n_nodes,)."""
    n = tree.n_nodes
    lcnt = np.zeros(n, dtype=np.int32)
    for k in range(tree.n_leaves):
        lcnt[k] = 1
    for k in range(n - 2, tree.n_leaves - 1, -1):
        lc = int(tree.left_child[k])
        rc = int(tree.right_child[k])
        lcnt[k] = lcnt[lc] + lcnt[rc]
    r = tree.root
    lc = int(tree.left_child[r])
    rc = int(tree.right_child[r])
    lcnt[r] = lcnt[lc] + lcnt[rc]
    return lcnt


# ---------------------------------------------------------------------------
# Felsenstein initialization helpers (host-side, used only during init)


def _build_P_mat_chain(
    edge_len: np.ndarray,
    n_nodes: int,
    model: EigenDecomp,
) -> np.ndarray:
    """
    Build float32 (n_nodes, n_states, n_states) P matrices from per-node edge lengths.

    Root node (index n_nodes-1) has no parent edge; its row is left as zeros.
    Mirrors gpu_pruning._build_P_mat_batch but accepts a flat edge_len array.
    """
    n_branches = n_nodes - 1
    t_arr = edge_len[:n_branches].astype(np.float64)
    exp_lt = np.exp(model.eigvals[np.newaxis, :] * t_arr[:, np.newaxis])
    M = np.einsum("ij,bj,kj->bik", model.U, exp_lt, model.U)
    P_all = (
        model.inv_sqrt_pi[np.newaxis, :, np.newaxis]
        * M
        * model.sqrt_pi[np.newaxis, np.newaxis, :]
    )
    P_mat = np.zeros((n_nodes, model.n_states, model.n_states), dtype=np.float32)
    # Clamped as p_t() clamps: the reconstruction can round an entry whose exact
    # value is zero below it, and a negative probability becomes NaN at log().
    P_mat[:n_branches] = np.maximum(P_all, 0.0).astype(np.float32)
    return P_mat


def _init_partials(
    tip_partials: np.ndarray,  # float32 (n_leaves, n_states, n_patterns)
    P_mat: np.ndarray,         # float32 (n_nodes, n_states, n_states)
    node_order: np.ndarray,    # int32 (n_internal, 3) — includes root as last row
    freqs: np.ndarray,         # float64 (n_states,)
    weights: np.ndarray,       # float64 (n_patterns,)
) -> tuple[np.ndarray, np.ndarray, float]:
    """
    Full Felsenstein pass to initialize internal partials.

    Returns (partials, log_scale, log_L) where:
      partials  float32 (n_nodes, n_states, n_patterns) — tip rows filled from tip_partials;
                internal rows computed by post-order traversal; root partial stored.
      log_scale float64 (n_patterns,) — cumulative per-pattern log-scale.
      log_L     float (scalar)        — weighted log-likelihood.
    """
    n_nodes = P_mat.shape[0]
    n_leaves, n_states, n_patterns = tip_partials.shape
    n_internal = node_order.shape[0]
    threshold = np.float32(_RESCALE_THRESHOLD)

    partials = np.zeros((n_nodes, n_states, n_patterns), dtype=np.float32)
    partials[:n_leaves] = tip_partials
    log_scale = np.zeros(n_patterns, dtype=np.float64)

    for i in range(n_internal - 1):  # non-root internals
        k, lc, rc = int(node_order[i, 0]), int(node_order[i, 1]), int(node_order[i, 2])
        pk = (P_mat[lc] @ partials[lc]) * (P_mat[rc] @ partials[rc])
        scale = pk.max(axis=0)
        nonzero = scale > threshold
        if nonzero.any():
            safe = np.where(nonzero, scale, np.float32(1.0))
            pk /= safe[np.newaxis, :]
            log_scale += np.where(nonzero, np.log(safe.astype(np.float64)), 0.0)
        partials[k] = pk

    # Root — store partial and compute log_L
    k, lc, rc = int(node_order[-1, 0]), int(node_order[-1, 1]), int(node_order[-1, 2])
    root_pk = (P_mat[lc] @ partials[lc]) * (P_mat[rc] @ partials[rc])
    partials[k] = root_pk
    site_L = freqs.astype(np.float32) @ root_pk  # (n_patterns,)
    site_logL = np.log(np.maximum(site_L.astype(np.float64), _SITE_L_FLOOR)) + log_scale
    log_L = float(np.dot(weights.astype(np.float64), site_logL))

    return partials, log_scale, log_L


# ---------------------------------------------------------------------------
# RNG device functions
#
# The generator is xoroshiro128+ from numba.cuda.random, which advances the
# state in place: a draw reads and writes ``states[m]`` rather than carrying
# the pair of words through the call.  create_xoroshiro128p_states seeds walker
# m with the state of walker m-1 advanced 2**64 steps, so the walkers hold
# disjoint stretches of one sequence and no two of them repeat each other's
# draws.  Ref: blackman2021scrambled.
#
# The conversion to float32 is written here rather than taken from
# xoroshiro128p_uniform_float32, which converts through float64 and then
# narrows, and returns exactly 1.0 for a draw at or above 2**64 - 2**39, about
# one in 3.4e7.  Taking the top 24 bits, the width of a float32 significand,
# gives a largest value of (2**24 - 1) * 2**-24, the largest float32 below one,
# so the half-open range holds for every draw.  The high bits are also the ones
# to take from an additive scrambler, whose low bits are weak.
# Ref: goualard2022drawing, blackman2021scrambled.

@cuda.jit(device=True)
def _uniform_float(states, m):
    """Draw a float32 uniform in [0, 1) and advance walker ``m``."""
    r = xoroshiro128p_next(states, m)
    return numba.float32(r >> numba.uint64(40)) * numba.float32(_UNIT_FLOAT32_SCALE)


@cuda.jit(device=True)
def _normal_float(states, m):
    """Draw a float32 Normal(0, 1) by Box-Muller and advance walker ``m``."""
    u1 = _uniform_float(states, m)
    u2 = _uniform_float(states, m)
    if u1 < numba.float32(_BOX_MULLER_U_FLOOR):
        u1 = numba.float32(_BOX_MULLER_U_FLOOR)
    r = math.sqrt(-2.0 * math.log(numba.float64(u1)))
    return numba.float32(r) * numba.float32(math.cos(2.0 * math.pi * numba.float64(u2)))


# ---------------------------------------------------------------------------
# NNI device function


# ---------------------------------------------------------------------------
# Branch slide device function


# ---------------------------------------------------------------------------
# Branch scale device function


# ---------------------------------------------------------------------------
# DFS post-order node_order rebuild

@cuda.jit(device=True)
def _rebuild_node_order_dfs_device(
    m: numba.int32,
    left_child,      # int32 (M, n_nodes)
    right_child,     # int32 (M, n_nodes)
    node_order,      # int32 (M, n_internal, 3)
    node_order_pos,  # int32 (M, n_nodes)
    n_leaves: numba.int32,
    n_nodes: numba.int32,
    nd_stack,               # int32 (M, n_nodes) scratch
    ph_stack,               # int32 (M, n_nodes) scratch
) -> None:
    """
    Rebuild node_order and node_order_pos for chain m by iterative DFS post-order.
    Thread 0 only. Required after an accepted SPR because SPR breaks the quarimo
    index property (parent_index > child_index) by repurposing prune_par's slot.

    The two stacks are scratch of shape ``(M, n_nodes)``, one row per walker.
    A binary tree pushes each node once to descend and once to emit, so the
    stack never holds more entries than the tree holds nodes. Sizing the rows
    with the tree lets the walk take a tree of any size the device can store.
    """
    root = numba.int32(n_nodes - 1)
    nd_stack[m, 0] = root
    ph_stack[m, 0] = numba.int32(0)
    sp = numba.int32(1)
    row = numba.int32(0)

    while sp > numba.int32(0):
        sp -= numba.int32(1)
        nd = nd_stack[m, sp]
        ph = ph_stack[m, sp]
        if ph == numba.int32(1):
            node_order[m, row, 0] = nd
            node_order[m, row, 1] = left_child[m, nd]
            node_order[m, row, 2] = right_child[m, nd]
            node_order_pos[m, nd] = row
            row += numba.int32(1)
        else:
            # Push self back as ready-to-emit, then children (right before left
            # so that left is popped first, giving left-first post-order).
            nd_stack[m, sp] = nd
            ph_stack[m, sp] = numba.int32(1)
            sp += numba.int32(1)
            rc_nd = right_child[m, nd]
            lc_nd = left_child[m, nd]
            if rc_nd >= n_leaves:
                nd_stack[m, sp] = rc_nd
                ph_stack[m, sp] = numba.int32(0)
                sp += numba.int32(1)
            if lc_nd >= n_leaves:
                nd_stack[m, sp] = lc_nd
                ph_stack[m, sp] = numba.int32(0)
                sp += numba.int32(1)


# ---------------------------------------------------------------------------
# SPR device function


# ---------------------------------------------------------------------------
# 2D three-anchor device functions
#
# These parallel the 1D functions above but maintain B1, B2, B3 (float32,
# one per anchor) instead of a single B (float64).  The fused traversal
# computes each node's clade hash once and looks it up in all three tables.

@cuda.jit(device=True)
def nni_device_2d(
    m: numba.int32,
    u: numba.int32,
    swap_left: numba.boolean,
    parent,                 # int32  (M, n_nodes)
    left_child,             # int32  (M, n_nodes)
    right_child,            # int32  (M, n_nodes)
    edge_len,               # float32 (M, n_nodes)
    node_order,             # int32  (M, n_internal, 3)
    node_order_pos,         # int32  (M, n_nodes)
    subtree_leaf_cnt,       # int32  (M, n_nodes)
    n_leaves: numba.int32,
    dfs_nd,                 # int32   (M, n_nodes) scratch
    dfs_ph,                 # int32   (M, n_nodes) scratch
) -> numba.float64:
    """
    Apply a nearest-neighbor interchange to chain m.  Thread 0 only.
    Returns log_hastings = 0.0.

    The move restructures the tree at node u and rebuilds the traversal order
    and the leaf counts, which every later pass reads.  It writes no branch
    length: the two subtrees change places and keep the edges above them.

    The branch-score scalars are read from the tree by
    ``metric.device.branch_score_parts_device`` after the move.
    """
    p = parent[m, u]
    lc_u = left_child[m, u]
    rc_u = right_child[m, u]
    A_node = lc_u if swap_left else rc_u

    lc_p = left_child[m, p]
    C_node = right_child[m, p] if lc_p == u else lc_p

    parent[m, A_node] = p
    parent[m, C_node] = u
    if left_child[m, p] == C_node:
        left_child[m, p] = A_node
    else:
        right_child[m, p] = A_node
    if swap_left:
        left_child[m, u] = C_node
    else:
        right_child[m, u] = C_node

    n_nodes_2d = numba.int32(2 * n_leaves - 1)
    _rebuild_node_order_dfs_device(
        m, left_child, right_child, node_order, node_order_pos,
        n_leaves, n_nodes_2d, dfs_nd, dfs_ph,
    )

    n_internal = n_leaves - numba.int32(1)
    for kk in range(n_leaves):
        subtree_leaf_cnt[m, kk] = numba.int32(1)
    for ii in range(n_internal):
        nd = numba.int32(node_order[m, ii, 0])
        lc = numba.int32(node_order[m, ii, 1])
        rc = numba.int32(node_order[m, ii, 2])
        subtree_leaf_cnt[m, nd] = subtree_leaf_cnt[m, lc] + subtree_leaf_cnt[m, rc]

    return numba.float64(0.0)


@cuda.jit(device=True)
def branch_slide_device_2d(
    m: numba.int32,
    k: numba.int32,
    delta: numba.float32,
    edge_len,               # float32 (M, n_nodes)
) -> numba.float64:
    """
    Add delta to the edge above node k, reflecting at 0.  Thread 0 only.
    Returns log_hastings = 0.0 (symmetric proposal).

    The branch-score scalars are read from the tree by
    ``metric.device.branch_score_parts_device`` after the move, so the move
    writes the length and nothing else.
    """
    new_len = numba.float64(edge_len[m, k]) + numba.float64(delta)
    if new_len < numba.float64(0.0):
        new_len = -new_len
    edge_len[m, k] = numba.float32(new_len)
    return numba.float64(0.0)


@cuda.jit(device=True)
def branch_scale_device_2d(
    m: numba.int32,
    c: numba.float64,
    log_hr: numba.float64,
    edge_len,               # float32 (M, n_nodes)
    n_nodes: numba.int32,
) -> numba.float64:
    """
    Multiply all finite edge lengths by c.  Thread 0 only.
    Returns log_hastings = log_hr.

    The branch-score scalars are read from the tree by
    ``metric.device.branch_score_parts_device`` after the move, so the move
    writes the lengths and nothing else.
    """
    c32 = numba.float32(c)
    for k in range(n_nodes):
        el = edge_len[m, k]
        if el > numba.float32(0.0):
            edge_len[m, k] = el * c32
    return log_hr


@cuda.jit(device=True)
def _is_below_device(m, node, ancestor, parent) -> bool:
    """True when ``node`` lies in the subtree rooted at ``ancestor``."""
    k = parent[m, node]
    while k != numba.int32(-1):
        if k == ancestor:
            return True
        k = parent[m, k]
    return False


@cuda.jit(device=True)
def _prunable_device(m, v, parent, subtree_leaf_cnt, n_leaves) -> bool:
    """True when ``v`` names an edge this representation can detach.

    The rule is the host's: the node needs a parent, which excludes the root,
    and its subtree must leave at least two leaves behind.  What remains has to
    hold a graft edge, and a single leaf holds none.

    A child of the root satisfies this, and detaching one leaves the root with
    a single child.  ``spr_device_2d`` handles that by promoting the sibling
    into the root slot, so the two engines offer the same prune edges.
    """
    p = parent[m, v]
    if p == numba.int32(-1):
        return False
    return subtree_leaf_cnt[m, v] <= n_leaves - numba.int32(2)


@cuda.jit(device=True)
def _select_prune_device(m, u, parent, subtree_leaf_cnt, n_leaves,
                         n_nodes) -> numba.int32:
    """Return the ``u``-th prunable node, drawn uniformly.  -1 when none is.

    Two passes: one to count, one to reach the chosen index.  Selecting among
    the valid nodes is what makes the draw uniform over them.  Drawing a node
    index and rejecting an invalid one instead weights each prune by the number
    of grafts it admits, which favors a small pruned subtree.

    The scan runs in ascending node index, so that is the order an index names.
    The host scans its edges in DFS pre-order, so one draw names a different
    edge on each engine.  Only the distribution has to agree.
    """
    n_valid = numba.int32(0)
    for v in range(n_nodes):
        if _prunable_device(m, numba.int32(v), parent, subtree_leaf_cnt, n_leaves):
            n_valid += numba.int32(1)
    if n_valid == numba.int32(0):
        return numba.int32(-1)
    target = numba.int32(numba.float32(n_valid) * u)
    if target >= n_valid:
        target = n_valid - numba.int32(1)
    seen = numba.int32(0)
    for v in range(n_nodes):
        if _prunable_device(m, numba.int32(v), parent, subtree_leaf_cnt, n_leaves):
            if seen == target:
                return numba.int32(v)
            seen += numba.int32(1)
    return numba.int32(-1)


@cuda.jit(device=True)
def _mark_pruned_subtree_device(m, prune_node, node_order, left_child,
                                right_child, n_nodes, below) -> None:
    """Set ``below[m, v]`` to 1 for each node inside the subtree of *prune_node*.

    A node lies inside that subtree when its parent is *prune_node* or when its
    parent lies inside it.  Reading ``node_order`` backward gives the internal
    nodes with each parent before its children, so one pass carries the answer
    from the root down to every node.  ``prune_node`` itself holds 0, because
    the test asks which nodes it holds rather than whether it holds itself.

    The cost is the node count.  Testing each node on its own by walking up to
    the root costs the depth of the tree, which over every node is the node
    count times the depth.

    ``below`` is scratch of shape ``(M, n_nodes)``, one row per walker.
    Thread 0 only.
    """
    for v in range(n_nodes):
        below[m, v] = numba.int32(0)
    for i in range(node_order.shape[1] - 1, -1, -1):
        v = numba.int32(node_order[m, i, 0])
        lc = numba.int32(node_order[m, i, 1])
        rc = numba.int32(node_order[m, i, 2])
        if v == prune_node or below[m, v] == numba.int32(1):
            flag = numba.int32(1)
        else:
            flag = numba.int32(0)
        below[m, lc] = flag
        below[m, rc] = flag


@cuda.jit(device=True)
def _select_graft_marked_device(m, u, prune_node, parent, below,
                                n_nodes) -> numba.int32:
    """Return the ``u``-th graft edge, reading a marked pruned subtree.

    The edges this accepts are those of :func:`_select_graft_device`, and the
    scan runs in the same ascending node order, so one draw names the same
    edge.  ``below`` comes from :func:`_mark_pruned_subtree_device`.
    """
    prune_par = parent[m, prune_node]
    prune_par_is_root = parent[m, prune_par] == numba.int32(-1)
    n_valid = numba.int32(0)
    for g in range(n_nodes):
        gi = numba.int32(g)
        if parent[m, gi] == numba.int32(-1):
            continue
        if gi == prune_node or gi == prune_par:
            continue
        if prune_par_is_root and parent[m, gi] == prune_par:
            continue
        if below[m, gi] == numba.int32(1):
            continue
        n_valid += numba.int32(1)
    if n_valid == numba.int32(0):
        return numba.int32(-1)
    target = numba.int32(numba.float32(n_valid) * u)
    if target >= n_valid:
        target = n_valid - numba.int32(1)
    seen = numba.int32(0)
    for g in range(n_nodes):
        gi = numba.int32(g)
        if parent[m, gi] == numba.int32(-1):
            continue
        if gi == prune_node or gi == prune_par:
            continue
        if prune_par_is_root and parent[m, gi] == prune_par:
            continue
        if below[m, gi] == numba.int32(1):
            continue
        if seen == target:
            return gi
        seen += numba.int32(1)
    return numba.int32(-1)


@cuda.jit(device=True)
def _select_graft_device(m, u, prune_node, parent, n_nodes) -> numba.int32:
    """Return the ``u``-th graft edge of the tree left after the prune.

    An edge is available when its child is not the root, is neither the pruned
    node nor its parent, and does not lie inside the pruned subtree.  These are
    the conditions ``spr_device_2d`` tests, so every selection it returns is one
    that move accepts.

    Pruning a child of the root is the one case that needs more.  The sibling
    is promoted to root, and a root has no edge above it, so the sibling is not
    a graft target.  The host reaches the same set, because it collects graft
    edges from the promoted survivor and no edge names the survivor.
    """
    prune_par = parent[m, prune_node]
    prune_par_is_root = parent[m, prune_par] == numba.int32(-1)
    n_valid = numba.int32(0)
    for g in range(n_nodes):
        gi = numba.int32(g)
        if parent[m, gi] == numba.int32(-1):
            continue
        if gi == prune_node or gi == prune_par:
            continue
        if prune_par_is_root and parent[m, gi] == prune_par:
            continue
        if _is_below_device(m, gi, prune_node, parent):
            continue
        n_valid += numba.int32(1)
    if n_valid == numba.int32(0):
        return numba.int32(-1)
    target = numba.int32(numba.float32(n_valid) * u)
    if target >= n_valid:
        target = n_valid - numba.int32(1)
    seen = numba.int32(0)
    for g in range(n_nodes):
        gi = numba.int32(g)
        if parent[m, gi] == numba.int32(-1):
            continue
        if gi == prune_node or gi == prune_par:
            continue
        if prune_par_is_root and parent[m, gi] == prune_par:
            continue
        if _is_below_device(m, gi, prune_node, parent):
            continue
        if seen == target:
            return gi
        seen += numba.int32(1)
    return numba.int32(-1)


@cuda.jit(device=True)
def spr_device_2d(
    m: numba.int32,
    prune_node: numba.int32,
    graft_child: numba.int32,
    parent,                 # int32  (M, n_nodes)
    left_child,             # int32  (M, n_nodes)
    right_child,            # int32  (M, n_nodes)
    edge_len,               # float32 (M, n_nodes)
    node_order,             # int32  (M, n_internal, 3)
    node_order_pos,         # int32  (M, n_nodes)
    subtree_leaf_cnt,       # int32  (M, n_nodes)
    n_leaves: numba.int32,
    n_nodes: numba.int32,
    dfs_nd,                 # int32   (M, n_nodes) scratch
    dfs_ph,                 # int32   (M, n_nodes) scratch
    changed,                # int32   (3,) out, block-local
) -> numba.float64:
    """
    Detach the subtree at ``prune_node`` and graft it onto the edge above
    ``graft_child``.  Thread 0 only.  Returns log_hastings = 0.0.

    The move rewrites the topology, sets the four branch lengths the graft
    changes, and rebuilds the traversal order and the leaf counts.  A pair it
    will not apply leaves the tree untouched and returns negative infinity.

    The branch-score scalars are read from the tree by
    ``metric.device.branch_score_parts_device`` after the move.

    ``changed`` reports the nodes whose parent edge holds a new length: the
    former sibling of the pruned subtree, the graft point, and the node the
    graft edge splits into.  A transition matrix depends only on the length of
    the edge above its node, so every other matrix stays correct and the caller
    rebuilds these three rather than all of them.  A refused move reports -1 in
    every slot, matching the tree it leaves untouched.  Unlike the other arrays
    here, ``changed`` holds one entry per slot rather than one per chain,
    because a block works one chain at a time.
    """
    changed[0] = numba.int32(-1)
    changed[1] = numba.int32(-1)
    changed[2] = numba.int32(-1)
    prune_par = parent[m, prune_node]
    if prune_par == numba.int32(-1):
        return numba.float64(-math.inf)
    prune_gpar = parent[m, prune_par]
    if parent[m, graft_child] == numba.int32(-1):
        return numba.float64(-math.inf)
    if graft_child == prune_node:
        return numba.float64(-math.inf)
    if graft_child == prune_par:
        return numba.float64(-math.inf)
    k = parent[m, graft_child]
    while k != numba.int32(-1):
        if k == prune_node:
            return numba.float64(-math.inf)
        k = parent[m, k]

    if left_child[m, prune_par] == prune_node:
        prune_sib = right_child[m, prune_par]
    else:
        prune_sib = left_child[m, prune_par]

    prune_par_is_root = prune_gpar == numba.int32(-1)
    if prune_par_is_root:
        # Detaching leaves the root holding one child, so the sibling is
        # promoted.  It needs two leaves of its own to hold a graft edge, and
        # it has no edge above it once it is the root.
        if prune_sib < n_leaves:
            return numba.float64(-math.inf)
        if graft_child == prune_sib:
            return numba.float64(-math.inf)

    e_pp = numba.float64(edge_len[m, prune_par])
    e_ps = numba.float64(edge_len[m, prune_sib])
    graft_par = parent[m, graft_child]
    e_gc = numba.float64(edge_len[m, graft_child])

    if prune_par_is_root:
        # The root keeps its slot, which every loop over non-root nodes
        # depends on, so the sibling is moved into it and the slot the
        # sibling leaves becomes the node the graft edge splits into.
        sib_l = left_child[m, prune_sib]
        sib_r = right_child[m, prune_sib]
        left_child[m, prune_par] = sib_l
        right_child[m, prune_par] = sib_r
        parent[m, sib_l] = prune_par
        parent[m, sib_r] = prune_par
        edge_len[m, prune_par] = numba.float32(0.0)
        new_node = prune_sib
        if graft_par == prune_sib:
            actual_graft_par = prune_par
        else:
            actual_graft_par = graft_par
        e_gc_split = e_gc
    else:
        if left_child[m, prune_gpar] == prune_par:
            left_child[m, prune_gpar] = prune_sib
        else:
            right_child[m, prune_gpar] = prune_sib
        parent[m, prune_sib] = prune_gpar
        edge_len[m, prune_sib] = numba.float32(e_pp + e_ps)
        new_node = prune_par
        if graft_par == prune_par:
            actual_graft_par = prune_gpar
        else:
            actual_graft_par = graft_par
        if graft_child == prune_sib:
            e_gc_split = e_pp + e_ps
        else:
            e_gc_split = e_gc

    half = e_gc_split * numba.float64(0.5)
    if half < numba.float64(_MIN_SPLIT_EDGE):
        half = numba.float64(_MIN_SPLIT_EDGE)
    edge_len[m, graft_child] = numba.float32(half)
    edge_len[m, new_node] = numba.float32(half)
    left_child[m, new_node] = graft_child
    right_child[m, new_node] = prune_node
    parent[m, new_node] = actual_graft_par
    parent[m, graft_child] = new_node
    parent[m, prune_node] = new_node
    if left_child[m, actual_graft_par] == graft_child:
        left_child[m, actual_graft_par] = new_node
    else:
        right_child[m, actual_graft_par] = new_node

    # The three edges that now hold a new length.  On the branch that promotes
    # the sibling into the root slot, the sibling becomes ``new_node`` and the
    # first two entries name the same node, which rebuilds it once either way.
    changed[0] = numba.int32(prune_sib)
    changed[1] = numba.int32(graft_child)
    changed[2] = numba.int32(new_node)

    _rebuild_node_order_dfs_device(
        m, left_child, right_child, node_order, node_order_pos, n_leaves, n_nodes,
        dfs_nd, dfs_ph,
    )

    n_internal = numba.int32(n_nodes - n_leaves)
    for kk in range(n_leaves):
        subtree_leaf_cnt[m, kk] = numba.int32(1)
    for ii in range(n_internal):
        nd = numba.int32(node_order[m, ii, 0])
        lc = numba.int32(node_order[m, ii, 1])
        rc = numba.int32(node_order[m, ii, 2])
        subtree_leaf_cnt[m, nd] = subtree_leaf_cnt[m, lc] + subtree_leaf_cnt[m, rc]

    return numba.float64(0.0)


# ---------------------------------------------------------------------------
# ChainTrees2D dataclass

@dataclass
class ChainTrees2D:
    """
    GPU-resident state for M independent chain trees with three anchors.

    Holds three anchor distances per chain (A, B1, B2, B3, and per-anchor ref tables).
    B1, B2, B3 are stored as separate contiguous float32 arrays so that a
    round where all M chains update Bk is stride-1 coalesced.  A remains
    float64 and is anchor-independent.

    Attributes
    ----------
    M            : int
    n_nodes      : int
    n_leaves     : int
    n_internal   : int
    n_pairs      : int — n_leaves*(n_leaves-1)//2
    C1, C2, C3  : float — sum(ref_lengths_k^2), constant branch-score terms per anchor,
                   each read from anchor k restricted to the taxa it shares
                   with the walking trees
    n_ref1,
    n_ref2,
    n_ref3       : int — length of anchor k's reference table, 2 s_k - 3 for
                   s_k shared taxa.  The three differ whenever the anchors
                   cover different taxa.
    n_shared1,
    n_shared2,
    n_shared3    : int — s_k, the count of taxa the walking trees share with
                   anchor k.  The distance against anchor k is read on those
                   taxa alone, so its Robinson-Foulds maximum is 2 s_k - 6.

    Device arrays (topology)
    ------------------------
    parent, left_child, right_child : int32  (M, n_nodes)
    edge_len                        : float32 (M, n_nodes)
    node_order                      : int32  (M, n_internal, 3)
    node_order_pos                  : int32  (M, n_nodes)
    subtree_leaf_cnt                : int32  (M, n_nodes)

    Device arrays (branch-score embedding)
    --------------------------------------
    d_ref_hashes_k     : uint64  (n_ref_k,) — sorted split hashes for anchor k
    d_ref_lengths_k    : float32 (n_ref_k,) — ref branch lengths for anchor k
    d_leaf_value_k     : uint64  (n_leaves,) — the walking tree's per-leaf split
                         value, zero at a leaf anchor k does not carry
    leaf_global_idx    : int32   (n_leaves,)

    The reference tables are per anchor and fixed for a run.  Anchor k's table
    is built from anchor k restricted to the taxa it shares with the walking
    trees, and ``d_leaf_value_k`` masks the walking tree to the same set.  The
    two together let one walking tree be read against three anchors that each
    cover a different subset of its taxa, without building three subtrees.

    The branch-score scalars are not held:
    ``metric.device.masked_parts_device`` reads them off the tree in the sweep
    that counts shared splits.

    Device arrays (Felsenstein — None if not initialized)
    -------------------------------------------------------
    partials, P_mat, log_scale, log_L, scratch, scratch_log_scale,
    proposal_log_L, save_parent, save_lc, save_rc, save_edge_len,
    save_P_mat_row
    """
    M: int
    n_nodes: int
    n_leaves: int
    n_internal: int
    n_pairs: int
    C1: float
    C2: float
    C3: float
    n_ref1: int
    n_ref2: int
    n_ref3: int
    n_shared1: int
    n_shared2: int
    n_shared3: int

    parent: object
    left_child: object
    right_child: object
    edge_len: object
    node_order: object
    node_order_pos: object
    subtree_leaf_cnt: object

    d_ref_hashes_1: object      # uint64  (n_ref1,)
    d_ref_lengths_1: object     # float32 (n_ref1,)
    d_ref_hashes_2: object
    d_ref_lengths_2: object
    d_ref_hashes_3: object
    d_ref_lengths_3: object

    # The walking tree's per-leaf split value, masked to the taxa each anchor
    # carries.  Zero is the identity of the combining rule, so a leaf the anchor
    # lacks adds nothing to any clade above it.
    d_leaf_value_1: object      # uint64  (n_leaves,)
    d_leaf_value_2: object
    d_leaf_value_3: object

    rng_state: object           # xoroshiro128p_dtype (M,)
    leaf_global_idx: object     # int32   (n_leaves,)
    # Scratch for the post-order clade sweep, one row per walker.  The sweep
    # fills it, and the split keys of that chain read it.  One anchor's sweep
    # is read out before the next overwrites it, so the three share one buffer.
    clade_value: object         # uint64  (M, n_nodes)
    # Scratch for the same sweep, holding the total length from the foot of a
    # run of masked-equal nodes up to each node.  Restriction merges those edges
    # into one split, and the node heading a run carries the whole length.
    run_len: object             # float32 (M, n_nodes)
    # Scratch marking the subtree a prune-regraft detached, one row per walker.
    # The graft selection reads it to skip the edges inside that subtree.
    graft_below: object         # int32   (M, n_nodes)
    # Two stacks for the post-order rebuild, one row per walker.  A binary tree
    # never stacks more entries than it holds nodes.
    dfs_nd: object              # int32   (M, n_nodes)
    dfs_ph: object              # int32   (M, n_nodes)
    # The canonical index of each node, one row per walker, which the kernel
    # writes a candidate under.  A leaf keeps its index, so the leaf entries
    # are the identity and never change.  An internal node takes its position
    # in the post-order, which the kernel reads from ``node_order`` each step.
    canon_of: object            # int32   (M, n_nodes)

    n_states: int = 0
    n_patterns: int = 0
    partials: object = None
    P_mat: object = None
    log_scale: object = None
    log_L: object = None
    scratch: object = None
    scratch_log_scale: object = None
    proposal_log_L: object = None
    save_parent: object = None
    save_lc: object = None
    save_rc: object = None
    save_edge_len: object = None
    save_P_mat_row: object = None


def _anchor_reference(walk: HifukuTree, anchor: HifukuTree):
    """Anchor ``anchor`` prepared for the walking trees ``walk`` stands for.

    Returns ``(split_ref, leaf_value, n_shared)``.  ``split_ref`` is the
    reference table of the anchor restricted to the taxa the two share, so its
    keys are the keys the restricted walking tree makes.  ``leaf_value`` is the
    walking tree's per-leaf split value with a zero at every leaf the anchor
    does not carry, which restricts the walking tree to the same set without
    building a subtree.  ``n_shared`` is the size of that set.

    A walker only ever changes its topology and its branch lengths, never which
    taxa it holds, so all three are fixed for a run.

    Two trees over one taxon set read the same splits with no restriction, and
    the distance between them is exact rather than estimated over a subset, so
    the floor below has nothing to guard against and does not apply.  This is
    the case ``branch_score._shared_parts`` returns early on, and the two
    engines have to agree about which pairs they refuse.

    Raises when the two cover different taxa and share too few for a distance
    to be defined.  ``require_measurable_anchors`` holds that condition for both
    engines, and a backend calls it as it prepares, so this raise guards a
    caller that builds chains directly rather than reporting a survey's fault.

    Ref: kuhner1994branch (the branch score over a shared taxon set).
    """
    # Imported here rather than at module scope.  The metric package reads the
    # split values this module defines, so ``metric.device`` imports from here
    # and the dependency runs one way.  A module-scope import back into the
    # package closes that loop: importing ``hifuku.chain_tree`` first would run
    # ``hifuku.metric.__init__``, which imports ``metric.device``, which asks a
    # half-built ``chain_tree`` for values it has yet to define.  Nothing here
    # is needed until a survey is prepared, which is long after import.
    from hifuku.metric.branch_score import require_measurable_anchors
    from hifuku.metric.splits import build_split_ref

    require_measurable_anchors(walk, (anchor,))
    walk_set = set(walk.leaf_labels)
    anchor_set = set(anchor.leaf_labels)
    shared = sorted(walk_set & anchor_set)
    if walk_set == anchor_set:
        return (build_split_ref(anchor),
                walk.masked_leaf_values(shared),
                len(shared))
    return (build_split_ref(anchor.restrict(shared)),
            walk.masked_leaf_values(shared),
            len(shared))


def init_chain_trees_2d(
    trees: list[HifukuTree],
    anchor_ref1: HifukuTree,
    anchor_ref2: HifukuTree,
    anchor_ref3: HifukuTree,
    global_seed: int = 0,
    alignment: Alignment | None = None,
    model: EigenDecomp | None = None,
) -> ChainTrees2D:
    """
    Initialize M chain trees against three anchor trees.

    All trees (chains and anchors) must share the same global taxon namespace
    (identical leaf labels and global_leaf_indices).  The chain starting trees
    need not share a topology with any anchor.

    Parameters
    ----------
    trees       : M HifukuTree objects (chain starting states; same leaf set)
    anchor_ref1,
    anchor_ref2,
    anchor_ref3 : Three HifukuTree reference (anchor) trees.
    global_seed : reproducible RNG seed.
    alignment   : optional Alignment for Felsenstein initialization.
    model       : optional EigenDecomp for Felsenstein initialization.
    """
    M = len(trees)
    tree0 = trees[0]
    n_nodes = tree0.n_nodes
    n_leaves = tree0.n_leaves
    n_internal = n_nodes - n_leaves
    n_pairs = n_leaves * (n_leaves - 1) // 2

    # Each anchor is read on the taxa it shares with the walking trees, which is
    # a different set for each of the three.  The anchor keeps its own leaf
    # order: it is not a walking tree, and its only use here is the reference
    # table, which keys on global taxon indices.
    split_ref1, leafval1, n_shared1 = _anchor_reference(tree0, anchor_ref1)
    split_ref2, leafval2, n_shared2 = _anchor_reference(tree0, anchor_ref2)
    split_ref3, leafval3, n_shared3 = _anchor_reference(tree0, anchor_ref3)
    n_ref1 = len(split_ref1.ref_hashes)  # merged: one per unrooted split
    n_ref2 = len(split_ref2.ref_hashes)
    n_ref3 = len(split_ref3.ref_hashes)

    h_parent = np.empty((M, n_nodes), dtype=np.int32)
    h_lc = np.empty((M, n_nodes), dtype=np.int32)
    h_rc = np.empty((M, n_nodes), dtype=np.int32)
    h_edge_len = np.empty((M, n_nodes), dtype=np.float32)
    h_node_order = np.empty((M, n_internal, 3), dtype=np.int32)
    h_node_order_pos = np.empty((M, n_nodes), dtype=np.int32)
    h_lcnt = np.empty((M, n_nodes), dtype=np.int32)

    for m, tree in enumerate(trees):
        h_parent[m] = tree.parent.astype(np.int32)
        h_lc[m] = tree.left_child.astype(np.int32)
        h_rc[m] = tree.right_child.astype(np.int32)
        h_edge_len[m] = np.where(
            np.isfinite(tree.edge_len),
            tree.edge_len.astype(np.float32),
            np.float32(0.0),
        )
        h_node_order[m], h_node_order_pos[m] = _build_node_order(tree)
        h_lcnt[m] = _build_subtree_leaf_cnt(tree)

    # One state per walker, each 2**64 steps ahead of the last, so the walkers
    # cannot draw into one another however long the survey runs.
    d_rng = create_xoroshiro128p_states(M, seed=global_seed)

    fels_kwargs: dict = dict(
        n_states=0, n_patterns=0,
        partials=None, P_mat=None, log_scale=None, log_L=None,
        scratch=None, scratch_log_scale=None, proposal_log_L=None,
        save_parent=None, save_lc=None, save_rc=None,
        save_edge_len=None, save_P_mat_row=None,
    )

    if alignment is not None and model is not None:
        n_states = model.n_states
        n_patterns = int(alignment.patterns.shape[1])

        aln_row = {lbl: j for j, lbl in enumerate(alignment.index.labels)}
        if alignment.seq_type == "DNA":
            raw_tip = _tip_partials_dna(alignment.patterns)
        else:
            raw_tip = _tip_partials_aa(alignment.patterns)
        tip_partials = np.zeros((n_leaves, n_states, n_patterns), dtype=np.float32)
        for i in range(n_leaves):
            tip_partials[i] = raw_tip[aln_row[tree0.names[i]]]

        # The partials are the largest thing a survey allocates: one float32
        # per node, state and pattern, and a walker holds them twice.  They are
        # written to the device a walker at a time rather than assembled for
        # every walker on the host and copied afterward, because the assembled
        # form is a second copy of the whole population.  On a device that
        # shares the host's memory that copy comes from the same pool as the
        # device arrays, so a survey sized to what the device holds would run
        # out of memory before it finished starting.  What the host holds here
        # is one walker's worth, whatever M is.
        #
        # Walkers are grouped by the tree they start from.  ``prepare`` seeds M
        # walkers by repeating a short list of seed trees, usually one, and
        # walkers that start from the same tree have the same partials, the
        # same transition matrices and the same likelihood.  Grouping computes
        # each distinct seed once instead of once per walker.
        d_partials = cuda.device_array((M, n_nodes, n_states, n_patterns),
                                       dtype=np.float32)
        d_P_mat = cuda.device_array((M, n_nodes, n_states, n_states),
                                    dtype=np.float32)
        d_scratch = cuda.device_array((M, n_nodes, n_states, n_patterns),
                                      dtype=np.float32)
        h_log_scale = np.empty((M, n_patterns), dtype=np.float64)
        h_log_L = np.empty(M, dtype=np.float64)

        # The walk writes a full Felsenstein into the proposal scratch before it
        # reads any of it, but it starts empty so that a partially written pass
        # cannot be read as a stale one.  One zeroed walker fills every slot.
        empty_walker = np.zeros((n_nodes, n_states, n_patterns),
                                dtype=np.float32)
        weights = alignment.weights.astype(np.float64)

        by_seed: dict[int, list[int]] = {}
        for m, tree in enumerate(trees):
            by_seed.setdefault(id(tree), []).append(m)

        for slots in by_seed.values():
            first = slots[0]
            P_mat_m = _build_P_mat_chain(h_edge_len[first], n_nodes, model)
            partials_m, log_scale_m, log_L_m = _init_partials(
                tip_partials, P_mat_m, h_node_order[first],
                model.freqs, weights,
            )
            for m in slots:
                d_partials[m].copy_to_device(partials_m)
                d_P_mat[m].copy_to_device(P_mat_m)
                d_scratch[m].copy_to_device(empty_walker)
                h_log_scale[m] = log_scale_m
                h_log_L[m] = log_L_m

        h_scratch_log_scale = np.zeros((M, n_patterns), dtype=np.float64)
        h_proposal_log_L = np.zeros(M, dtype=np.float64)
        h_save_parent = np.empty((M, n_nodes), dtype=np.int32)
        h_save_lc = np.empty((M, n_nodes), dtype=np.int32)
        h_save_rc = np.empty((M, n_nodes), dtype=np.int32)
        h_save_edge_len = np.empty((M, n_nodes), dtype=np.float32)
        h_save_P_mat_row = np.zeros((M, n_states, n_states), dtype=np.float32)

        fels_kwargs = dict(
            n_states=n_states,
            n_patterns=n_patterns,
            partials=d_partials,
            P_mat=d_P_mat,
            log_scale=cuda.to_device(h_log_scale),
            log_L=cuda.to_device(h_log_L),
            scratch=d_scratch,
            scratch_log_scale=cuda.to_device(h_scratch_log_scale),
            proposal_log_L=cuda.to_device(h_proposal_log_L),
            save_parent=cuda.to_device(h_save_parent),
            save_lc=cuda.to_device(h_save_lc),
            save_rc=cuda.to_device(h_save_rc),
            save_edge_len=cuda.to_device(h_save_edge_len),
            save_P_mat_row=cuda.to_device(h_save_P_mat_row),
        )

    glidx = tree0.global_leaf_indices[:n_leaves].astype(np.int32)

    return ChainTrees2D(
        M=M,
        n_nodes=n_nodes,
        n_leaves=n_leaves,
        n_internal=n_internal,
        n_pairs=n_pairs,
        C1=split_ref1.C,
        C2=split_ref2.C,
        C3=split_ref3.C,
        n_ref1=n_ref1,
        n_ref2=n_ref2,
        n_ref3=n_ref3,
        n_shared1=n_shared1,
        n_shared2=n_shared2,
        n_shared3=n_shared3,
        parent=cuda.to_device(h_parent),
        left_child=cuda.to_device(h_lc),
        right_child=cuda.to_device(h_rc),
        edge_len=cuda.to_device(h_edge_len),
        node_order=cuda.to_device(h_node_order),
        node_order_pos=cuda.to_device(h_node_order_pos),
        subtree_leaf_cnt=cuda.to_device(h_lcnt),
        d_ref_hashes_1=cuda.to_device(split_ref1.ref_hashes),
        d_ref_lengths_1=cuda.to_device(split_ref1.ref_lengths),
        d_ref_hashes_2=cuda.to_device(split_ref2.ref_hashes),
        d_ref_lengths_2=cuda.to_device(split_ref2.ref_lengths),
        d_ref_hashes_3=cuda.to_device(split_ref3.ref_hashes),
        d_ref_lengths_3=cuda.to_device(split_ref3.ref_lengths),
        d_leaf_value_1=cuda.to_device(leafval1),
        d_leaf_value_2=cuda.to_device(leafval2),
        d_leaf_value_3=cuda.to_device(leafval3),
        rng_state=d_rng,
        leaf_global_idx=cuda.to_device(glidx),
        clade_value=cuda.to_device(np.zeros((M, n_nodes), dtype=np.uint64)),
        run_len=cuda.to_device(np.zeros((M, n_nodes), dtype=np.float32)),
        graft_below=cuda.to_device(np.zeros((M, n_nodes), dtype=np.int32)),
        dfs_nd=cuda.to_device(np.zeros((M, n_nodes), dtype=np.int32)),
        dfs_ph=cuda.to_device(np.zeros((M, n_nodes), dtype=np.int32)),
        canon_of=cuda.to_device(
            np.tile(np.arange(n_nodes, dtype=np.int32), (M, 1))),
        **fels_kwargs,
    )
