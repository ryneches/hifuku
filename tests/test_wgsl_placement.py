"""Each walker read against the anchors and placed on the chart, on a WebGPU device."""
import numpy as np
import pytest

from hifuku.archive import _set_global_leaf_indices
from hifuku.constants import UNIT_ROUNDOFF
from hifuku.gpu_walk import _canon_leaf_names, _relabel_to, canonical_flat, flatten_host
from hifuku.precision import _gamma
from hifuku.synthetic_trees import ordered_random_newick
from hifuku.taxa import TaxonTable
from hifuku.tree_io import read_tree
from tests.wgsl_support import needs_device

pytestmark = needs_device

try:
    from numba import cuda
    _CUDA = cuda.is_available()
except Exception:  # noqa: BLE001 - any failure to load CUDA means no CUDA
    _CUDA = False

#: The fraction of the walkers' taxa each kind of anchor carries.  A distance
#: needs at least 35 shared taxa, so the walkers carry 160 where a quarter
#: is read.
SUBSETS = {"all": 1.0, "half": 0.5, "quarter": 0.25, "all_but_three": None}


def _anchor(labels, table, rng, subset):
    if subset == "all_but_three":
        chosen = list(rng.permutation(labels)[:-3])
    else:
        chosen = list(rng.permutation(labels)[:max(8, int(SUBSETS[subset] * len(labels)))])
    return read_tree(ordered_random_newick(sorted(chosen), rng), table, from_string=True)


def _case(n_taxa, n_walkers, subset, seed=0, zero_length=False):
    """Walker states, the canonical walker trees, three anchors and the table."""
    rng = np.random.default_rng(seed)
    table = TaxonTable()
    labels = [f"t{i}" for i in range(n_taxa)]
    trees = [read_tree(ordered_random_newick(labels, rng), table, from_string=True)
             for _ in range(n_walkers)]
    anchors = [_anchor(labels, table, rng, subset) for _ in range(3)]
    if zero_length:
        a = anchors[0]
        a.edge_len[a.n_leaves] = 0.0          # an internal edge of length zero
    for t in trees + anchors:
        _set_global_leaf_indices(t, table)
    canon = _canon_leaf_names(trees[0], table)
    ctrees = [_relabel_to(t, canon, table) for t in trees]
    for t in ctrees:
        _set_global_leaf_indices(t, table)
        # Every engine reads the walker's float32 lengths, as the flat state
        # holds them; the host reads the tree, so it gets the same values.
        t.edge_len[:] = t.edge_len.astype(np.float32).astype(np.float64)
    states = np.stack([canonical_flat(flatten_host(t.parent, t.left_child, t.right_child,
                                                   t.edge_len, t.n_nodes),
                                      t.n_nodes, t.n_leaves) for t in ctrees])
    return states, ctrees, anchors, table


def _cuda_parts(states, chart, k):
    """A, B, shared and split counts of each walker against anchor k, by the CUDA engine."""
    from hifuku.metric.device import masked_parts_device
    from hifuku.wgsl.walker import walker_orders

    @cuda.jit
    def parts(order, parent, left, right, edge_len, leaf_value, clade, run, keys, lengths,
              n_ref, n_leaves, n_nodes, out_ab, out_counts):
        m = cuda.grid(1)
        if m < parent.shape[0]:
            a, b, shared, n_split = masked_parts_device(
                m, order, parent, left, right, edge_len, leaf_value, clade, run,
                keys, lengths, n_ref, n_leaves, n_nodes)
            out_ab[m, 0] = a
            out_ab[m, 1] = b
            out_counts[m, 0] = shared
            out_counts[m, 1] = n_split

    M, n_nodes = states.shape[0], states.shape[1] // 4
    n_leaves = (n_nodes + 1) // 2
    links = np.rint(states[:, :3 * n_nodes]).astype(np.int32)
    anchor = chart.anchors[k]
    out_ab = cuda.device_array((M, 2), dtype=np.float64)
    out_counts = cuda.device_array((M, 2), dtype=np.int32)
    parts[-(-M // 64), 64](
        cuda.to_device(walker_orders(states, n_leaves)),
        cuda.to_device(links[:, :n_nodes].copy()), cuda.to_device(links[:, n_nodes:2 * n_nodes].copy()),
        cuda.to_device(links[:, 2 * n_nodes:].copy()),
        cuda.to_device(states[:, 3 * n_nodes:].copy()), cuda.to_device(anchor.leaf_value),
        cuda.device_array((M, n_nodes), dtype=np.uint64),
        cuda.device_array((M, n_nodes), dtype=np.float32),
        cuda.to_device(anchor.keys), cuda.to_device(anchor.lengths), np.int32(len(anchor.keys)),
        np.int32(n_leaves), np.int32(n_nodes), out_ab, out_counts)
    return out_ab.copy_to_host(), out_counts.copy_to_host()


def _ff(pair):
    return float(pair[0]) + float(pair[1])


@pytest.mark.skipif(not _CUDA, reason="needs a CUDA device")
@pytest.mark.parametrize("subset", list(SUBSETS))
def test_parts_agree_with_the_cuda_engine(subset):
    # The runs are the same float32 sums on both devices, so only the sums of
    # A and B differ: float64 on CUDA (gamma_(n+2)(v)), float-float here
    # (gamma_n(u_f)), each on a sum of nonnegative terms.
    from hifuku.wgsl.placement import anchor_parts, chart_data
    states, ctrees, anchors, table = _case(160, 24, subset, seed=3)
    chart = chart_data(ctrees[0], anchors)
    got = anchor_parts(states, chart)
    v, uf = UNIT_ROUNDOFF["float64"], UNIT_ROUNDOFF["float-float"]
    for k in range(3):
        ab, counts = _cuda_parts(states, chart, k)
        assert np.array_equal(got.shared[:, k], counts[:, 0])
        assert np.array_equal(got.n_split[:, k], counts[:, 1])
        for m in range(len(states)):
            n = int(counts[m, 1])
            tolerance = _gamma(n + 2, v) + _gamma(n, uf)
            for got_pair, want in ((got.A[m, k], ab[m, 0]), (got.B[m, k], ab[m, 1])):
                assert abs(_ff(got_pair) - want) <= tolerance * want + 1e-300, (m, k)


@pytest.mark.parametrize("subset", list(SUBSETS))
def test_parts_agree_with_the_host(subset):
    # The host adds the runs in float64; a float32 run of r lengths is within
    # gamma_(r-1)(u), which enters A twice and B once.
    from hifuku.metric.branch_score import _shared_parts
    from hifuku.precision import _anchor_reading
    from hifuku.wgsl.placement import anchor_parts, chart_data
    states, ctrees, anchors, table = _case(160, 6, subset, seed=5)
    got = anchor_parts(states, chart_data(ctrees[0], anchors))
    u, uf = UNIT_ROUNDOFF["float32"], UNIT_ROUNDOFF["float-float"]
    v = UNIT_ROUNDOFF["float64"]
    for m, tree in enumerate(ctrees):
        for k, anchor in enumerate(anchors):
            A, B, _C, rf, n_shared = _shared_parts(tree, anchor)
            assert int(got.shared[m, k]) == (2 * (2 * n_shared - 3) - rf) // 2
            reading = _anchor_reading(tree, anchor, 0.5)
            g = _gamma(reading["run"] - 1, u)
            n = reading["terms"]
            host = _gamma(reading["run"], v) * 2 + 2.1 * v
            assert abs(_ff(got.A[m, k]) - A) <= ((1 + g) ** 2 * (1 + _gamma(n, uf)) - 1 + 2 * host) * A
            assert abs(_ff(got.B[m, k]) - B) <= (((1 + g) * (1 + u) * (1 + _gamma(n, uf)) - 1)
                                                 + 2 * host) * B + 1e-300


def test_a_shared_split_of_zero_reference_length_counts(tmp_path):
    from hifuku.metric.branch_score import _shared_parts
    from hifuku.wgsl.placement import anchor_parts, chart_data
    states, ctrees, anchors, table = _case(32, 4, "all", seed=7, zero_length=True)
    got = anchor_parts(states, chart_data(ctrees[0], anchors))
    for m, tree in enumerate(ctrees):
        _A, _B, _C, rf, n_shared = _shared_parts(tree, anchors[0])
        assert int(got.shared[m, 0]) == (2 * (2 * n_shared - 3) - rf) // 2


def test_an_anchor_reads_itself_as_identical():
    # A walker that is an anchor shares every split with it, and B equals A.
    from hifuku.wgsl.placement import anchor_parts, chart_data
    states, ctrees, anchors, table = _case(40, 3, "all", seed=9)
    canon = _canon_leaf_names(ctrees[0], table)
    same = _relabel_to(anchors[1], canon, table)
    _set_global_leaf_indices(same, table)
    row = canonical_flat(flatten_host(same.parent, same.left_child, same.right_child,
                                      same.edge_len, same.n_nodes), same.n_nodes, same.n_leaves)
    got = anchor_parts(np.vstack([states, row]), chart_data(ctrees[0], anchors))
    assert int(got.shared[-1, 1]) == int(got.n_split[-1, 1])
    assert _ff(got.B[-1, 1]) == pytest.approx(_ff(got.A[-1, 1]), rel=1e-12)
