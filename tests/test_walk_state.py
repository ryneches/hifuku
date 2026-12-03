"""The host side of a device walk: the flat tree state and the niche grid.

Every engine packs its trees and lays out its niches through
``hifuku.walk_state``, so that module must load where CUDA does not.
"""
import subprocess
import sys

import numpy as np

from hifuku.walk_state import device_grid, flatten_host, state_dim, tree_from_state


def test_the_module_loads_without_cuda():
    """Importing ``hifuku.walk_state`` loads no CUDA module.

    The import runs in a fresh interpreter, because this test process may have
    loaded ``numba.cuda`` already for another test.
    """
    probe = ("import sys, hifuku.walk_state; "
             "print('numba.cuda' in sys.modules)")
    out = subprocess.run([sys.executable, "-c", probe], capture_output=True,
                         text=True, check=True, env={"NUMBA_DISABLE_CUDA": "1",
                                                     "PATH": ""})
    assert out.stdout.strip() == "False"


def test_a_flat_state_unpacks_to_the_tree_it_packed():
    """``tree_from_state`` inverts ``flatten_host`` on a three-leaf tree."""
    from hifuku.taxa import TaxonTable

    table = TaxonTable()
    names = ["a", "b", "c"]
    for name in names:
        table.require(name)
    # Leaves 0-2, internal node 3, root 4.
    parent = np.array([3, 3, 4, 4, -1])
    left = np.array([-1, -1, -1, 0, 3])
    right = np.array([-1, -1, -1, 1, 2])
    edge = np.array([0.1, 0.2, 0.3, 0.4, 0.0])
    state = flatten_host(parent, left, right, edge, 5)
    assert state.shape == (state_dim(5),)
    tree = tree_from_state(state, names, 5, 3, table)
    assert list(tree.parent) == list(parent)
    assert list(tree.left_child) == list(left)
    assert list(tree.right_child) == list(right)
    np.testing.assert_array_equal(tree.edge_len[:4],
                                  edge[:4].astype(np.float32))
    assert list(tree.names[:3]) == names


def test_every_engine_reads_one_empty_fitness():
    """The pool's empty marker has one definition, and an empty slot reads as
    unoccupied to the shared bookkeeping."""
    from hifuku import device_backend, walk_state

    assert device_backend.EMPTY_FITNESS is walk_state.EMPTY_FITNESS
    assert walk_state.EMPTY_FITNESS.dtype == np.float32
    assert walk_state.EMPTY_FITNESS < device_backend._OCCUPIED < -1.0e20


def test_the_cuda_archive_uses_the_shared_empty_fitness():
    import pytest
    pytest.importorskip("numba.cuda")
    from hifuku import gpu_archive, walk_state

    assert gpu_archive.EMPTY_FITNESS is walk_state.EMPTY_FITNESS


def test_the_grid_centers_the_origin_niche():
    """The niche that holds the origin maps to the center of the allocation."""
    n_off, n_side, grid_lo, sink = device_grid(0.25, 1.0, 2.0)
    assert (n_off, n_side, sink) == (8, 16, 256)
    assert grid_lo == 1.0 - 8 * 0.25
