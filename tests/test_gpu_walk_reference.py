"""The CUDA walk kernel run from given trees and generator states."""
import numpy as np
import pytest

from hifuku.params import ArchiveParams
from hifuku.synthetic_trees import ordered_random_newick
from hifuku.tree_io import read_tree

try:
    from numba import cuda
    _CUDA = cuda.is_available()
except Exception:  # noqa: BLE001 - any failure to load CUDA means no CUDA
    _CUDA = False

pytestmark = pytest.mark.skipif(not _CUDA, reason="needs a CUDA device")


def _params(**mix):
    base = {"p_move_spr": 0.0, "p_move_nni": 0.0, "p_move_slide": 0.0, "p_move_scale": 0.0}
    base.update(mix)
    return ArchiveParams(**base)


def _walkers(three_gene_anchors, n_walkers, seed=0):
    s = three_gene_anchors
    rng = np.random.default_rng(seed)
    labels = list(s["r1"].leaf_labels)
    return [read_tree(ordered_random_newick(labels, rng), s["tt"], from_string=True)
            for _ in range(n_walkers)]


def _walk(three_gene_anchors, trees, rng_states, K, params):
    from hifuku.gpu_walk import walk_gpu
    from hifuku.substitution import jc69
    s = three_gene_anchors
    return walk_gpu(trees, rng_states, K, s["r1"], s["r2"], s["r3"], s["alns"]["A"], jc69(),
                    s["triangle"], s["tt"], params)


def test_an_spr_walk_changes_the_topology_at_every_step(three_gene_anchors):
    from hifuku.wgsl.xoroshiro import initial_states
    trees = _walkers(three_gene_anchors, 6)
    result = _walk(three_gene_anchors, trees, initial_states(6, 3), 4, _params(p_move_spr=1.0))
    n_nodes = result.parents.shape[1] // 4
    assert result.state.shape == (6, 4, 4 * n_nodes)
    assert np.all(result.move == 0)
    links = lambda rows: np.rint(rows[..., :3 * n_nodes]).astype(np.int64)
    before = np.concatenate([links(result.parents)[:, None], links(result.state)[:, :-1]], axis=1)
    changed = np.any(links(result.state) != before, axis=2)
    assert changed.mean() > 0.9           # a refused SPR leaves its step unchanged


def test_the_fitness_of_each_candidate_is_its_evaluation(three_gene_anchors):
    from hifuku.gpu_walk import evaluate_gpu
    from hifuku.walk_state import canon_leaf_names, tree_from_state
    from hifuku.substitution import jc69
    from hifuku.wgsl.xoroshiro import initial_states
    s = three_gene_anchors
    trees = _walkers(three_gene_anchors, 4, seed=1)
    result = _walk(three_gene_anchors, trees, initial_states(4, 5), 3,
                   _params(p_move_spr=0.5, p_move_nni=0.5))
    n_nodes = result.parents.shape[1] // 4
    names = canon_leaf_names(trees[0], s["tt"])
    candidates = [tree_from_state(row, names, n_nodes, (n_nodes + 1) // 2, s["tt"])
                  for row in result.state.reshape(-1, 4 * n_nodes)]
    fitness, _ij = evaluate_gpu(candidates, s["r1"], s["r2"], s["r3"], s["alns"]["A"],
                                jc69(), s["triangle"], s["tt"])
    assert np.array_equal(fitness, result.fitness.ravel())


def test_the_generator_advances_by_the_words_the_moves_draw(three_gene_anchors):
    # A prune-regraft draws three words (the move, the prune, the graft) and
    # an interchange three (the move, the node, the side).
    from hifuku.wgsl.xoroshiro import initial_states, next_word
    trees = _walkers(three_gene_anchors, 5, seed=2)
    start = initial_states(5, 11)
    K = 6
    result = _walk(three_gene_anchors, trees, start, K, _params(p_move_spr=0.5, p_move_nni=0.5))
    for m in range(5):
        state = [int(start[m, 0]), int(start[m, 1])]
        for _ in range(3 * K):
            next_word(state)
        assert [int(x) for x in result.rng_states[m]] == state
