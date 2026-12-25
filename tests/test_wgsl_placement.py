"""Each walker read against the anchors and placed on the chart, on a WebGPU device."""
import numpy as np
import pytest

from hifuku.archive import _set_global_leaf_indices
from hifuku.constants import UNIT_ROUNDOFF
from hifuku.walk_state import canon_leaf_names, canonical_flat, flatten_host, relabel_to
from hifuku.precision.bounds import _gamma
from hifuku.synthetic_trees import ordered_random_newick
from hifuku.taxa import TaxonTable
from hifuku.tree_io import read_tree
from tests.wgsl_support import needs_device

pytestmark = [needs_device, pytest.mark.usefixtures("each_arithmetic")]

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
        # An internal edge below a non-root node keeps its own split, so its
        # length reaches the anchor's table; a root-child edge would merge
        # with its sibling's.
        a = anchors[0]
        v = next(node for node in range(a.n_leaves, a.n_nodes)
                 if a.parent[node] >= 0 and a.parent[node] != a.root)
        a.edge_len[v] = 0.0
    for t in trees + anchors:
        _set_global_leaf_indices(t, table)
    canon = canon_leaf_names(trees[0], table)
    ctrees = [relabel_to(t, canon, table) for t in trees]
    for t in ctrees:
        _set_global_leaf_indices(t, table)
        # Every engine reads the walker's float32 lengths, as the flat state
        # holds them; the host reads the tree, so it gets the same values.
        t.edge_len[:] = t.edge_len.astype(np.float32).astype(np.float64)
    states = np.stack([canonical_flat(flatten_host(t.parent, t.left_child, t.right_child,
                                                   t.edge_len, t.n_nodes),
                                      t.n_nodes, t.n_leaves) for t in ctrees])
    return states, ctrees, anchors, table


if _CUDA:
    from hifuku.metric.device import masked_parts_device

    @cuda.jit
    def _parts_kernel(order, parent, left, right, edge_len, leaf_value, clade, run, keys,
                      lengths, n_ref, n_leaves, n_nodes, out_ab, out_counts):
        m = cuda.grid(1)
        if m < parent.shape[0]:
            a, b, shared, n_split = masked_parts_device(
                m, order, parent, left, right, edge_len, leaf_value, clade, run,
                keys, lengths, n_ref, n_leaves, n_nodes)
            out_ab[m, 0] = a
            out_ab[m, 1] = b
            out_counts[m, 0] = shared
            out_counts[m, 1] = n_split


def _cuda_parts(states, chart, k):
    """A, B, shared and split counts of each walker against anchor k, by the CUDA engine."""
    from hifuku.wgsl.walker import walker_orders

    M, n_nodes = states.shape[0], states.shape[1] // 4
    n_leaves = (n_nodes + 1) // 2
    links = np.rint(states[:, :3 * n_nodes]).astype(np.int32)
    anchor = chart.anchors[k]
    out_ab = cuda.device_array((M, 2), dtype=np.float64)
    out_counts = cuda.device_array((M, 2), dtype=np.int32)
    _parts_kernel[-(-M // 64), 64](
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
@pytest.mark.parametrize("subset", [
    # test_parts_agree_with_the_host checks each subset on every machine.
    s if s == "all_but_three" else pytest.param(s, marks=pytest.mark.engines_agree)
    for s in SUBSETS])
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
    from hifuku.precision.bounds import _anchor_reading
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
    states, ctrees, anchors, table = _case(40, 4, "all", seed=7, zero_length=True)
    chart = chart_data(ctrees[0], anchors)
    assert np.any(chart.anchors[0].lengths == 0.0)
    got = anchor_parts(states, chart)
    u, uf = UNIT_ROUNDOFF["float32"], UNIT_ROUNDOFF["float-float"]
    for m, tree in enumerate(ctrees):
        _A, B, _C, rf, n_shared = _shared_parts(tree, anchors[0])
        assert int(got.shared[m, 0]) == (2 * (2 * n_shared - 3) - rf) // 2
        # The zero-length split adds nothing to B; the rest agrees within the
        # float32 lengths of the anchor and the float-float sum.
        n = int(got.n_split[m, 0])
        assert abs(_ff(got.B[m, 0]) - B) <= ((1 + u) * (1 + _gamma(n, uf)) - 1) * B + 1e-300


def _chart_walkers(three_gene_anchors, n_random=8, seed=11):
    """The anchors, scaled copies of them, and random trees, on the chart's taxa."""
    s = three_gene_anchors
    rng = np.random.default_rng(seed)
    labels = list(s["r1"].leaf_labels)
    trees = [s["r1"], s["r2"], s["r3"]]
    for anchor, factor in ((s["r1"], 0.9), (s["r2"], 1.2), (s["r3"], 1.05)):
        # A relabeling onto its own leaf order is a copy of the tree.
        copy = relabel_to(anchor, list(anchor.names[:anchor.n_leaves]), s["tt"])
        copy.edge_len[:] = copy.edge_len * factor
        trees.append(copy)
    trees += [read_tree(ordered_random_newick(labels, rng), s["tt"], from_string=True)
              for _ in range(n_random)]
    for t in trees:
        _set_global_leaf_indices(t, s["tt"])
    canon = canon_leaf_names(trees[0], s["tt"])
    ctrees = [relabel_to(t, canon, s["tt"]) for t in trees]
    for t in ctrees:
        _set_global_leaf_indices(t, s["tt"])
        t.edge_len[:] = t.edge_len.astype(np.float32).astype(np.float64)
    states = np.stack([canonical_flat(flatten_host(t.parent, t.left_child, t.right_child,
                                                   t.edge_len, t.n_nodes),
                                      t.n_nodes, t.n_leaves) for t in ctrees])
    return states, ctrees


def _placement(three_gene_anchors, states, ctrees):
    from hifuku.wgsl.placement import chart_data, walker_placement
    s = three_gene_anchors
    chart = chart_data(ctrees[0], (s["r1"], s["r2"], s["r3"]), s["triangle"])
    return walker_placement(states, chart)


def test_z_agrees_with_the_host(three_gene_anchors):
    from hifuku.precision import z_squared_tolerance
    s = three_gene_anchors
    states, ctrees = _chart_walkers(s)
    got = _placement(s, states, ctrees)
    assert np.all(np.isfinite(got.z)) and np.all(got.z >= 0)
    for tree, z in zip(ctrees, got.z):
        z2, bound = z_squared_tolerance(tree, s["triangle"], s["tt"], "float-float", "float64")
        assert abs(z * z - z2) <= bound, (z * z, z2, bound)


def test_coordinates_agree_with_the_host(three_gene_anchors):
    from hifuku.precision import lambda_tolerance
    s = three_gene_anchors
    states, ctrees = _chart_walkers(s)
    got = _placement(s, states, ctrees)
    for k, tree in enumerate(ctrees):
        lam, bound = lambda_tolerance(tree, s["triangle"], s["tt"], "float-float", "float64")
        assert abs(got.lambda1[k] - lam[0]) <= bound and abs(got.lambda2[k] - lam[1]) <= bound


def test_an_anchor_places_at_its_vertex(three_gene_anchors):
    # The cosine against the anchor itself cancels to one: the distance is
    # within its bound of zero and z is zero or tiny, never NaN.
    from hifuku.precision import lambda_tolerance
    s = three_gene_anchors
    states, ctrees = _chart_walkers(s, n_random=0)
    got = _placement(s, states[:3], ctrees[:3])
    vertices = [(1.0, 0.0), (0.0, 1.0), (0.0, 0.0)]
    for k, tree in enumerate(ctrees[:3]):
        _lam, bound = lambda_tolerance(tree, s["triangle"], s["tt"], "float-float", "float64")
        assert np.isfinite(got.z[k])
        assert abs(got.lambda1[k] - vertices[k][0]) <= 2 * bound + 1e-12
        assert abs(got.lambda2[k] - vertices[k][1]) <= 2 * bound + 1e-12
        assert got.s2[k, k] <= 2 * bound + 1e-12


@pytest.mark.skipif(not _CUDA, reason="needs a CUDA device")
def test_niches_agree_with_the_cuda_engine(three_gene_anchors):
    # A niche may differ only where the two engines' points straddle a cell
    # edge, which needs the host's point within either engine's bound of it.
    from hifuku.constants import ARCHIVE_CELL
    from hifuku.gpu_walk import evaluate_gpu
    from hifuku.precision import lambda_tolerance
    from hifuku.substitution import jc69
    s = three_gene_anchors
    states, ctrees = _chart_walkers(s, n_random=16)
    got = _placement(s, states, ctrees)
    _fit, want = evaluate_gpu(ctrees, s["r1"], s["r2"], s["r3"], s["alns"]["A"], jc69(),
                              s["triangle"], s["tt"])
    for k, tree in enumerate(ctrees):
        if np.array_equal(got.niche[k], want[k]):
            continue
        lam, ff = lambda_tolerance(tree, s["triangle"], s["tt"], "float-float", "float64")
        _lam, f32 = lambda_tolerance(tree, s["triangle"], s["tt"], "float32", "float64")
        for axis in range(2):
            if got.niche[k][axis] != want[k][axis]:
                edge = max(got.niche[k][axis], want[k][axis]) * ARCHIVE_CELL
                assert abs(lam[axis] - edge) <= max(ff, f32), (k, axis, lam, edge)


def test_the_float_float_arithmetic_adds_only_its_own_rounding(three_gene_anchors):
    # Given the device's own A, B and squared distances, the host's float64
    # formulas differ from the device only by the arithmetic: with exact
    # inputs, items 3 and 5 of the residual derivation bound the squared
    # distance, and the running bounds of items 6 to 8, with no input error,
    # bound the coordinates and z.  The shared float32 rounding of the
    # inputs, which sets the bounds against the exact values, cancels here.
    import math
    from hifuku.anchor_triangle import barycentric_from_squared
    from hifuku.precision import ff_rsqrt_error
    from hifuku.precision.bounds import _FF_SPLIT_ERROR, _lambda_error, _residual_squared_error
    from hifuku.wgsl.placement import anchor_parts, chart_data, walker_placement
    s = three_gene_anchors
    states, ctrees = _chart_walkers(s, n_random=16)
    chart = chart_data(ctrees[0], (s["r1"], s["r2"], s["r3"]), s["triangle"])
    parts = anchor_parts(states, chart)
    got = walker_placement(states, chart)
    w = chart.chart["w"]
    uf, v, ds, rho = (UNIT_ROUNDOFF["float-float"], UNIT_ROUNDOFF["float64"],
                      _FF_SPLIT_ERROR, ff_rsqrt_error())
    # rsqrt(A), rsqrt(C) with C split, and two products: the cosine's factor.
    rho_cos = (1 + rho) ** 2 * (1 + uf) ** 2 * (1 + ds) - 1
    theta = (1 + v) * (1 + ds) * (1 + uf) ** 2 - 1
    zero = [0.0, 0.0, 0.0]
    for k in range(len(states)):
        for j, anchor in enumerate(chart.anchors):
            A, B = _ff(parts.A[k, j]), _ff(parts.B[k, j])
            cosine = min(1.0, B / math.sqrt(A * anchor.C)) if A * anchor.C > 0 else 0.0
            rf = 2 * (2 * anchor.n_shared - 3) - 2 * int(parts.shared[k, j])
            rf_max = 2 * anchor.n_shared - 6
            t = rf / rf_max if rf_max > 0 else 0.0
            host = max(0.0, (1 - w) * (1 - cosine) + w * t)
            d_length = cosine * rho_cos + uf * (1 - cosine + cosine * rho_cos)
            bound = ((1 - w) * d_length + theta * ((1 - w) * (1 - cosine + d_length) + w * t)
                     + 4 * v * (host + 1))
            assert abs(got.s2[k, j] - host) <= bound, (k, j, got.s2[k, j], host, bound)
        readings = [{"s2": float(x)} for x in got.s2[k]]
        lam, z = barycentric_from_squared(*got.s2[k], s["triangle"])
        lam_bound = sum(_lambda_error(readings, s["triangle"], zero, zero, kind)
                        for kind in ("float-float", "float64"))
        assert abs(got.lambda1[k] - lam[0]) <= lam_bound
        assert abs(got.lambda2[k] - lam[1]) <= lam_bound
        z_bound = sum(_residual_squared_error(readings, s["triangle"], zero, zero, kind)
                      for kind in ("float-float", "float64"))
        assert abs(got.z[k] ** 2 - z * z) <= z_bound


def test_walkers_beyond_one_dispatch_are_all_placed(three_gene_anchors, monkeypatch):
    import hifuku.wgsl.placement as placement
    s = three_gene_anchors
    states, ctrees = _chart_walkers(s, n_random=4)
    whole = _placement(s, states, ctrees)
    monkeypatch.setattr(placement, "workgroup_limit", lambda: 2)
    parts = _placement(s, states, ctrees)
    assert np.array_equal(parts.niche, whole.niche) and np.array_equal(parts.z, whole.z)


def test_scratch_handoffs_are_ordered_for_storage_memory():
    # Invocation 0 writes the sweep into the storage scratch, and every
    # invocation reads it after the barrier; the next anchor's sweep then
    # overwrites it.  workgroupBarrier orders workgroup memory only
    # (w3c2026wgsl, section 14.5), so each hand-off needs storageBarrier too.
    # No test device reorders the writes, so the source is checked.
    from importlib.resources import files
    text = (files("hifuku.wgsl") / "placement.wgsl").read_text(encoding="utf-8")
    body = text[text.index("fn read_anchor"):text.index("fn read_pair")]
    after_sweep = body[body.index("sweep(w, k)"):body.index("let t = table(k);")]
    assert "storageBarrier();" in after_sweep
    tail = body[body.rindex("out[row + 7u]"):]
    assert "storageBarrier();" in tail


def test_an_anchor_reads_itself_as_identical():
    # A walker that is an anchor shares every split with it, and B equals A.
    from hifuku.wgsl.placement import anchor_parts, chart_data
    states, ctrees, anchors, table = _case(40, 3, "all", seed=9)
    canon = canon_leaf_names(ctrees[0], table)
    same = relabel_to(anchors[1], canon, table)
    _set_global_leaf_indices(same, table)
    row = canonical_flat(flatten_host(same.parent, same.left_child, same.right_child,
                                      same.edge_len, same.n_nodes), same.n_nodes, same.n_leaves)
    got = anchor_parts(np.vstack([states, row]), chart_data(ctrees[0], anchors))
    assert int(got.shared[-1, 1]) == int(got.n_split[-1, 1])
    assert _ff(got.B[-1, 1]) == pytest.approx(_ff(got.A[-1, 1]), rel=1e-12)
