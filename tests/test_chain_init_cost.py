"""What initializing the chains costs, and what it must not cost.

A walker's Felsenstein partials are the largest thing a survey allocates: one
float32 per node, state and pattern, held twice. Over a few thousand taxa and a
wide alignment that is a quarter of a gibibyte for one walker, so how the
initializer gets those partials onto the device decides how large a problem the
machine can hold.

Building them for every walker on the host first and copying afterward doubles
the requirement for as long as initialization runs. On a device that shares the
host's memory, which is what an integrated part does, that transient is drawn
from the same pool as the device arrays, and a survey sized against the steady
state runs out of memory before it reaches it.

So the initializer fills the device arrays one walker at a time, and the host
buffers it holds do not grow with the walker count. These tests pin that, and
pin that the partials it writes are still the ones a host Felsenstein pass
computes.

CUDA required; skipped otherwise.
"""
from __future__ import annotations

import numpy as np
import pytest

try:
    from numba import cuda
    _CUDA = cuda.is_available()
except Exception:
    _CUDA = False

pytestmark = pytest.mark.skipif(not _CUDA, reason="CUDA required")

from hifuku.alignment import load_alignment
from hifuku.substitution import jc69
from hifuku.taxa import TaxonTable
from hifuku.tree_io import read_tree

NWK_SEED = "(((A:0.1,B:0.2):0.3,(C:0.4,D:0.5):0.6):0.7,(E:0.11,F:0.12):0.13)"
NWK_OTHER = "(((A:0.3,C:0.2):0.1,(B:0.5,D:0.4):0.2):0.3,(E:0.21,F:0.22):0.23)"
NWK_A2 = "(((A:0.2,C:0.1):0.3,(B:0.5,D:0.4):0.6):0.7,(E:0.21,F:0.22):0.13)"
NWK_A3 = "(((A:0.3,E:0.1):0.3,(B:0.5,F:0.4):0.6):0.7,(C:0.31,D:0.32):0.13)"

_SEQS = {
    "A": "ACGTACGTACGTAAGG",
    "B": "ACGTACGTACGTAAGC",
    "C": "ACGTACGTTCGTAAGG",
    "D": "ACGAACGTACGTTAGG",
    "E": "TCGTACGTACGTAAGG",
    "F": "ACGTACGTACGTTAGT",
}


@pytest.fixture
def setup(tmp_path):
    path = tmp_path / "aln.fasta"
    path.write_text("".join(f">{k}\n{v}\n" for k, v in _SEQS.items()))
    tt = TaxonTable()
    aln = load_alignment(str(path), tt)
    return {
        "aln": aln,
        "model": jc69(),
        "seed": read_tree(NWK_SEED, tt, from_string=True),
        "other": read_tree(NWK_OTHER, tt, from_string=True),
        "anchors": (read_tree(NWK_SEED, tt, from_string=True),
                    read_tree(NWK_A2, tt, from_string=True),
                    read_tree(NWK_A3, tt, from_string=True)),
    }


def _chains(setup, trees):
    from hifuku.chain_tree import init_chain_trees_2d
    a1, a2, a3 = setup["anchors"]
    return init_chain_trees_2d(trees, a1, a2, a3, global_seed=11,
                               alignment=setup["aln"], model=setup["model"])


def _count_init_partials(monkeypatch):
    """Count the host Felsenstein passes the initializer runs."""
    from hifuku import chain_tree
    calls = []
    real = chain_tree._init_partials

    def spy(*args, **kw):
        calls.append(1)
        return real(*args, **kw)

    monkeypatch.setattr(chain_tree, "_init_partials", spy)
    return calls


class TestTheHostCostDoesNotFollowTheWalkerCount:

    def test_identical_seeds_are_evaluated_once(self, setup, monkeypatch):
        """Every walker starts from the same tree, so its partials are one tree's.

        ``prepare`` seeds M walkers by repeating the seed trees, so at one seed
        tree the initializer would otherwise run the same Felsenstein pass M
        times and keep M copies of its result.
        """
        calls = _count_init_partials(monkeypatch)
        _chains(setup, [setup["seed"]] * 16)
        assert len(calls) == 1

    def test_the_pass_count_follows_the_distinct_seeds(self, setup, monkeypatch):
        calls = _count_init_partials(monkeypatch)
        _chains(setup, [setup["seed"], setup["other"]] * 8)
        assert len(calls) == 2

    def test_a_larger_walker_count_costs_no_more_passes(self, setup,
                                                        monkeypatch):
        small = _count_init_partials(monkeypatch)
        _chains(setup, [setup["seed"]] * 4)
        n_small = len(small)
        large = _count_init_partials(monkeypatch)
        _chains(setup, [setup["seed"]] * 64)
        assert len(large) == n_small


class TestEveryWalkerGetsTheRightPartials:
    """Filling the device one walker at a time must change nothing it holds."""

    def test_walkers_sharing_a_seed_hold_the_same_partials(self, setup):
        ct = _chains(setup, [setup["seed"]] * 5)
        partials = ct.partials.copy_to_host()
        for m in range(1, 5):
            assert np.array_equal(partials[m], partials[0])

    def test_walkers_with_different_seeds_hold_their_own(self, setup):
        ct = _chains(setup, [setup["seed"], setup["other"]])
        partials = ct.partials.copy_to_host()
        assert not np.array_equal(partials[0], partials[1])

    def test_the_partials_are_what_a_host_pass_computes(self, setup):
        """The device holds the reference result, not merely a consistent one."""
        from hifuku.chain_tree import (_build_P_mat_chain, _build_node_order,
                                       _init_partials)
        from hifuku.pruning import _tip_partials_dna

        ct = _chains(setup, [setup["seed"]] * 3)
        tree = setup["seed"]
        aln, model = setup["aln"], setup["model"]

        row = {lbl: j for j, lbl in enumerate(aln.index.labels)}
        raw = _tip_partials_dna(aln.patterns)
        tips = np.zeros((tree.n_leaves, model.n_states,
                         aln.patterns.shape[1]), dtype=np.float32)
        for i in range(tree.n_leaves):
            tips[i] = raw[row[tree.names[i]]]

        edge = np.where(np.isfinite(tree.edge_len),
                        tree.edge_len.astype(np.float32), np.float32(0.0))
        node_order, _pos = _build_node_order(tree)
        P_mat = _build_P_mat_chain(edge, tree.n_nodes, model)
        want, want_scale, want_logL = _init_partials(
            tips, P_mat, node_order, model.freqs,
            aln.weights.astype(np.float64))

        assert np.array_equal(ct.partials.copy_to_host()[0], want)
        assert np.array_equal(ct.log_scale.copy_to_host()[0], want_scale)
        assert ct.log_L.copy_to_host()[0] == pytest.approx(want_logL)

    def test_the_p_matrices_are_written_for_every_walker(self, setup):
        ct = _chains(setup, [setup["seed"]] * 4)
        p_mat = ct.P_mat.copy_to_host()
        assert np.isfinite(p_mat).all()
        for m in range(1, 4):
            assert np.array_equal(p_mat[m], p_mat[0])

    def test_the_proposal_scratch_starts_empty(self, setup):
        """The walk writes a full Felsenstein into it, but it begins zeroed."""
        ct = _chains(setup, [setup["seed"]] * 3)
        assert not ct.scratch.copy_to_host().any()
        assert not ct.scratch_log_scale.copy_to_host().any()
