"""Each walker's post-order, computed on a WebGPU device as the CUDA walk computes it."""
import numpy as np
import pytest

from hifuku.walk_state import canonical_flat, flatten_host
from hifuku.synthetic_trees import random_newick
from hifuku.taxa import TaxonTable
from hifuku.tree_io import read_tree
from tests.wgsl_support import needs_device

pytestmark = needs_device

try:
    from numba import cuda
    _CUDA = cuda.is_available()
except Exception:  # noqa: BLE001 - any failure to load CUDA means no CUDA
    _CUDA = False


def _states(n_taxa, count, seed=0):
    """Flat canonical states of ``count`` random trees of ``n_taxa`` taxa."""
    rows = []
    for k in range(count):
        tree = read_tree(random_newick(n_taxa, seed + k), TaxonTable(), from_string=True)
        flat = flatten_host(tree.parent, tree.left_child, tree.right_child, tree.edge_len,
                            tree.n_nodes)
        rows.append(canonical_flat(flat, tree.n_nodes, tree.n_leaves))
    return np.stack(rows)


def _shuffled(states, n_leaves, seed=0):
    """The states with internal nodes renumbered at random, the root kept last."""
    rng = np.random.default_rng(seed)
    n_nodes = states.shape[1] // 4
    out = np.empty_like(states)
    for row, state in enumerate(states):
        new_of = np.arange(n_nodes)
        new_of[n_leaves:n_nodes - 1] = rng.permutation(np.arange(n_leaves, n_nodes - 1))
        links = np.rint(state[:3 * n_nodes]).astype(np.int64).reshape(3, n_nodes)
        for block in range(3):
            out[row, block * n_nodes + new_of] = np.where(
                links[block] >= 0, new_of[np.maximum(links[block], 0)], -1)
        out[row, 3 * n_nodes + new_of] = state[3 * n_nodes:]
    return out


def _host_orders(states, n_leaves):
    """A transcription of the CUDA engine's iterative depth-first search."""
    n_nodes = states.shape[1] // 4
    orders = np.empty((len(states), n_leaves - 1, 3), dtype=np.int32)
    for m, state in enumerate(states):
        left = np.rint(state[n_nodes:2 * n_nodes]).astype(np.int32)
        right = np.rint(state[2 * n_nodes:3 * n_nodes]).astype(np.int32)
        stack, row = [(n_nodes - 1, 0)], 0
        while stack:
            node, phase = stack.pop()
            if phase == 1:
                orders[m, row] = (node, left[node], right[node])
                row += 1
            else:
                stack.append((node, 1))
                for child in (right[node], left[node]):
                    if child >= n_leaves:
                        stack.append((child, 0))
    return orders


if _CUDA:
    from hifuku.chain_tree import _rebuild_node_order_dfs_device

    @cuda.jit
    def _order_kernel(left, right, node_order, node_order_pos, n_leaves, n_nodes, nd, ph):
        m = cuda.grid(1)
        if m < left.shape[0]:
            _rebuild_node_order_dfs_device(m, left, right, node_order, node_order_pos,
                                           n_leaves, n_nodes, nd, ph)


def _cuda_orders(states, n_leaves):
    M, n_nodes = len(states), states.shape[1] // 4
    left = np.rint(states[:, n_nodes:2 * n_nodes]).astype(np.int32)
    right = np.rint(states[:, 2 * n_nodes:3 * n_nodes]).astype(np.int32)
    d_order = cuda.device_array((M, n_leaves - 1, 3), dtype=np.int32)
    _order_kernel[-(-M // 64), 64](cuda.to_device(left), cuda.to_device(right), d_order,
                                   cuda.device_array((M, n_nodes), dtype=np.int32),
                                   np.int32(n_leaves), np.int32(n_nodes),
                                   cuda.device_array((M, n_nodes), dtype=np.int32),
                                   cuda.device_array((M, n_nodes), dtype=np.int32))
    return d_order.copy_to_host()


@pytest.mark.parametrize("n_taxa", [4, 5, 32, 300])
def test_orders_match_the_host_search(n_taxa):
    from hifuku.wgsl.walker import walker_orders
    states = _shuffled(_states(n_taxa, 20), n_taxa)
    assert np.array_equal(walker_orders(states, n_taxa), _host_orders(states, n_taxa))


@pytest.mark.skipif(not _CUDA, reason="needs a CUDA device")
@pytest.mark.parametrize("n_taxa", [
    # test_orders_match_the_host_search checks 300 taxa on every machine.
    4, 32, pytest.param(300, marks=pytest.mark.engines_agree)])
def test_orders_match_cuda_after_relabeling(n_taxa):
    from hifuku.wgsl.walker import walker_orders
    states = _shuffled(_states(n_taxa, 20, seed=7), n_taxa, seed=3)
    assert np.array_equal(walker_orders(states, n_taxa), _cuda_orders(states, n_taxa))


def test_walkers_beyond_one_binding_are_split(monkeypatch):
    # The states and the stacks of two walkers fill the binding, so 40
    # walkers take 20 dispatches.
    import hifuku.wgsl.walker as walker
    from hifuku.wgsl.device import profiling
    states = _states(16, 40)
    n_nodes = states.shape[1] // 4
    monkeypatch.setattr(walker, "storage_limit", lambda: 2 * 16 * n_nodes)
    with profiling() as records:
        orders = walker.walker_orders(states, 16)
    assert sum(r.name == "walker orders" for r in records) == 20
    assert np.array_equal(orders, _host_orders(states, 16))


def test_a_walker_beyond_one_binding_is_refused(monkeypatch):
    import hifuku.wgsl.walker as walker
    states = _states(16, 2)
    monkeypatch.setattr(walker, "storage_limit", lambda: 64)
    with pytest.raises(ValueError, match="storage limit"):
        walker.walker_orders(states, 16)


def test_walkers_beyond_one_dispatch_are_all_ordered(monkeypatch):
    import hifuku.wgsl.walker as walker
    monkeypatch.setattr(walker, "workgroup_limit", lambda: 1)
    states = _states(16, 150)
    assert np.array_equal(walker.walker_orders(states, 16), _host_orders(states, 16))
