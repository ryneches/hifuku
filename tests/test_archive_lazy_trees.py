import numpy as np
from hifuku.archive import Elite, EliteArchive
from hifuku.taxa import TaxonTable
from hifuku.tree_io import read_tree


def _tt_and_newick():
    tt = TaxonTable()
    nwk = "((A:0.1,B:0.1):0.05,(C:0.1,D:0.1):0.05);"
    read_tree(nwk, tt, from_string=True)   # registers A,B,C,D
    return tt, nwk


def test_tree_at_materializes_from_source():
    tt, nwk = _tt_and_newick()
    arch = EliteArchive(taxon_table=tt, tree_source={(0, 0): nwk})
    arch.elites[(0, 0)] = Elite(logL=-10.0, tree=None, z=0.0)
    arch.keys.append((0, 0))
    t = arch.tree_at((0, 0))
    assert t.n_leaves == 4
    assert t.global_leaf_indices is not None
    # cached: same object on second call
    assert arch.tree_at((0, 0)) is t
    assert arch.elites[(0, 0)].tree is t


def test_tree_at_returns_live_tree_when_present():
    tt, nwk = _tt_and_newick()
    live = read_tree(nwk, tt, from_string=True)
    arch = EliteArchive(taxon_table=tt)
    arch.elites[(1, 2)] = Elite(logL=-5.0, tree=live, z=0.1)
    arch.keys.append((1, 2))
    assert arch.tree_at((1, 2)) is live


def test_trees_generator_yields_all():
    tt, nwk = _tt_and_newick()
    arch = EliteArchive(taxon_table=tt, tree_source={(0, 0): nwk, (0, 1): nwk})
    arch.elites[(0, 0)] = Elite(-1.0, None, 0.0)
    arch.elites[(0, 1)] = Elite(-2.0, None, 0.0)
    arch.keys.extend([(0, 0), (0, 1)])
    got = dict(arch.trees())
    assert set(got) == {(0, 0), (0, 1)}
    assert all(t.n_leaves == 4 for t in got.values())
