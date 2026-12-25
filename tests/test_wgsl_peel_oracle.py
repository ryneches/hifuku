"""The peel kernel equals the oracle kernel bit for bit.

The oracle, ``tests/wgsl_reference/walker_peel_reference.wgsl``, reads each
child partial from storage once per parent state; the package's peel reads each
child's partials once per node.  Both kernels run on the same device, from the
same post-orders and matrices, so any difference is a difference in the
arithmetic, not in the device.

The equality holds per device.  WGSL lets a compiler fuse and reassociate
floating-point operations, so the kernels agree where the compiler treats their
common sequence of operations alike; these tests check that on each device
they run on.  They compare the fitness, the product and its exponent, and the
partials each kernel leaves in storage.
"""
from pathlib import Path

import numpy as np
import pytest

from tests.test_wgsl_pmat import ALL_MODELS
from tests.test_wgsl_walker_likelihood import _case, _walkers, model_size_walkers
from tests.wgsl_support import needs_device

pytestmark = [needs_device, pytest.mark.usefixtures("each_arithmetic")]

_ORACLE = Path(__file__).parent / "wgsl_reference" / "walker_peel_reference.wgsl"


def _prepared(states, leaf_rows, alignment, model, oracle, arithmetic):
    """The peel's inputs as ``walker_fitness`` prepares them, its matrices, and
    the source of the peel or of the oracle.  One dispatch only: the cases
    here are small, and a larger one is refused rather than split."""
    from hifuku.wgsl import walker
    from hifuku.wgsl.pmat import transition_matrices_ff
    states = np.ascontiguousarray(states, dtype=np.float32)
    setup = walker._peel_setup(states, leaf_rows, alignment, model, arithmetic)
    assert states.shape[0] <= setup.most, "the oracle helpers run one dispatch"
    pmat = transition_matrices_ff(model, setup.lengths.ravel(), arithmetic)
    source = setup.source
    if oracle:
        # The oracle forms the product and the fitness itself, in float-float,
        # so it takes the float-float library in front of the peel's constants.
        source = (walker.fitness_source(arithmetic)
                  + walker._peel_header(setup.n_leaves, setup.n_nodes, setup.n_patterns,
                                        model.n_states)
                  + _ORACLE.read_text(encoding="utf-8"))
    return setup, pmat, source


def reference_result(states, leaf_rows, alignment, model, arithmetic=None):
    """The oracle kernel's WalkerResult for the inputs of ``walker_fitness``."""
    from hifuku.wgsl import walker
    from hifuku.wgsl.device import run_kernel
    from hifuku.wgsl.likelihood import choose_arithmetic
    arithmetic = arithmetic or choose_arithmetic()
    setup, pmat, source = _prepared(states, leaf_rows, alignment, model, True, arithmetic)
    M = setup.orders.shape[0]
    raw = run_kernel(source, [setup.inputs.words, setup.orders.ravel(), pmat.ravel()],
                     walker._OUT.itemsize * M, M, arithmetic,
                     scratch=(setup.per_partials * M,), name="oracle peel")
    out = np.frombuffer(raw, dtype=walker._OUT)
    return walker.WalkerResult(out["fitness"].copy(),
                               np.stack([out["hi"], out["lo"]], axis=1),
                               out["exponent"].copy())


def peel_partials(states, leaf_rows, alignment, model, oracle: bool, arithmetic=None):
    """The partials that the peel, or the oracle, leaves in its storage buffer.

    ``run_kernel`` does not read a scratch buffer back, so this runs the peel
    on resident buffers and reads the partials after it.
    """
    from hifuku.wgsl import walker
    from hifuku.wgsl.likelihood import choose_arithmetic
    from hifuku.wgsl.resident import Resident, Step
    arithmetic = arithmetic or choose_arithmetic()
    setup, pmat, source = _prepared(states, leaf_rows, alignment, model, oracle, arithmetic)
    M = setup.orders.shape[0]
    count = M * setup.per_partials // 4
    r = Resident()
    try:
        r.alloc("out", np.uint32, (M * walker._OUT.itemsize // 4,))
        r.alloc("partials", np.float32, (count,))
        given = (setup.inputs.words, setup.orders.ravel(), pmat.ravel())
        if oracle:
            bindings, groups = (*given, "out", "partials"), M
        else:
            # One row of site values per walker, one workgroup per walker and
            # block of patterns; a peel state of zeros peels every node.
            from hifuku.wgsl.walker import SITE_BYTES, peel_blocks
            r.alloc("sites", np.uint32, (M * setup.n_patterns * SITE_BYTES // 4,))
            r.alloc("state", np.int32, (M * setup.per_state // 4,))
            bindings = (*given, "sites", "partials", "state")
            groups = r.grid(M * peel_blocks(setup.n_patterns))
        r.run([Step(source, groups, bindings, name="peel",
                    arithmetic=arithmetic if oracle else None)])
        return r.read("partials", 0, count)
    finally:
        r.release()


def _same_bits(a, b):
    return np.array_equal(np.ascontiguousarray(a).view(np.uint8),
                          np.ascontiguousarray(b).view(np.uint8))


def _assert_same(got, want):
    assert _same_bits(got.fitness, want.fitness)
    assert _same_bits(got.product, want.product)
    assert np.array_equal(got.exponent, want.exponent)


@pytest.mark.parametrize(("name", "n_taxa", "n_walkers"),
                         model_size_walkers([4, 32, 128], walkers=12, deep_walkers=4))
def test_the_peel_equals_the_oracle_bit_for_bit(tmp_path, name, n_taxa, n_walkers):
    from hifuku.wgsl.walker import walker_fitness
    trees, aln, model, table = _case(tmp_path, name, n_taxa, 300, n_walkers, seed=n_taxa + 1)
    _ctrees, states, rows = _walkers(trees, aln, model, table)
    got = walker_fitness(states, rows, aln, model)
    assert len(got.fitness) == n_walkers
    _assert_same(got, reference_result(states, rows, aln, model))


@pytest.mark.parametrize("n_patterns", [1, 63, 64, 65, 300])
def test_the_peel_equals_the_oracle_at_the_edges_of_its_blocks(tmp_path, n_patterns):
    # The peel takes WORKGROUP (64) patterns per workgroup.  Column i spells i
    # in base 4 over the 8 taxa, so the columns are distinct, and a copy of
    # column 0 gives one pattern a weight of 2.
    from hifuku.wgsl import walker
    from hifuku.wgsl.likelihood import choose_arithmetic
    columns = ["".join("ACGT"[(i >> (2 * t)) & 3] for t in range(8))
               for i in range(n_patterns)] + ["AAAAAAAA"]
    trees, aln, model, table = _case(tmp_path, "jc69", 8, n_patterns + 1, 5,
                                     seed=n_patterns, columns=columns)
    _ctrees, states, rows = _walkers(trees, aln, model, table)
    setup = walker._peel_setup(np.ascontiguousarray(states, dtype=np.float32), rows, aln,
                               model, choose_arithmetic())
    assert setup.n_patterns == n_patterns
    _assert_same(walker.walker_fitness(states, rows, aln, model),
                 reference_result(states, rows, aln, model))
    assert _same_bits(peel_partials(states, rows, aln, model, oracle=False),
                      peel_partials(states, rows, aln, model, oracle=True))


@pytest.mark.parametrize("name", [
    # test_the_peel_equals_the_oracle_at_the_edges_of_its_blocks compares the
    # jc69 partials at five pattern counts.
    pytest.param("jc69", marks=pytest.mark.wgsl_full), "lg"])
def test_the_stored_partials_equal_the_oracle_bit_for_bit(tmp_path, name):
    trees, aln, model, table = _case(tmp_path, name, 32, 200, 6, seed=7)
    _ctrees, states, rows = _walkers(trees, aln, model, table)
    assert _same_bits(peel_partials(states, rows, aln, model, oracle=False),
                      peel_partials(states, rows, aln, model, oracle=True))


def test_a_site_of_likelihood_zero_takes_the_oracle_floor(tmp_path):
    # As in test_wgsl_walker_likelihood: two leaves joined by edges of length
    # zero see the identity matrix, so the column in which they differ has site
    # likelihood zero, and the long edges of the other pair give their node a
    # nonzero scale exponent that the floor must carry.
    from hifuku.alignment import load_alignment
    from hifuku.taxa import TaxonTable
    from hifuku.tree_io import read_tree
    from hifuku.wgsl.walker import walker_fitness
    table = TaxonTable()
    tree = read_tree("((t0:0,t1:0):0.1,(t2:3,t3:3):0.1);", table, from_string=True)
    fasta = tmp_path / "zero.fasta"
    fasta.write_text(">t0\nAC\n>t1\nGC\n>t2\nAC\n>t3\nAC\n")
    aln = load_alignment(str(fasta), table)
    model = ALL_MODELS["jc69"]()
    _ctrees, states, rows = _walkers([tree], aln, model, table)
    _assert_same(walker_fitness(states, rows, aln, model),
                 reference_result(states, rows, aln, model))
