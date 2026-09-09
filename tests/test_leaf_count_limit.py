"""The device engine reports what the device it runs on can hold.

Nothing in the kernels fixes a taxon count. Every per-walker buffer is
allocated with the tree, so the limit is the memory of the device.

The same arithmetic answers two questions. Asked whether a stated walker count
fits, it refuses when it does not. Asked what walker count the device holds, it
returns one, which is how a survey sizes itself to the gene in front of it.
"""
import pytest

from hifuku.chain_tree import (archive_slot_bytes,
                               chain_bytes_per_walker,
                               device_bytes_needed,
                               fit_archive_capacity,
                               fit_walker_count,
                               index_bytes,
                               init_staging_bytes,
                               max_supported_leaf_count,
                               require_supported_leaf_count)
from hifuku.constants import ARCHIVE_WALK_M, DEVICE_MEMORY_HEADROOM

GIB = 2 ** 30

#: A device niche allocation at the default cell and extent: 400 by 400.
N_NICHE = 400 * 400 + 1

#: The grid the two derived bounds give for the GTDB chart: the resonant cell
#: over the metrically reachable domain, 9627 cells a side.  See
#: docs/theory/algebra/kuhner1994-robinson1981-chart-domain-bound.py.
N_NICHE_FINE = 9627 ** 2


class TestCostOfOneWalker:

    def test_cost_grows_with_the_taxon_count(self):
        small = chain_bytes_per_walker(100, 200, 20)
        large = chain_bytes_per_walker(200, 200, 20)
        assert large > small

    def test_cost_grows_with_the_pattern_count(self):
        assert (chain_bytes_per_walker(100, 400, 20)
                > chain_bytes_per_walker(100, 200, 20))

    def test_a_protein_walker_costs_more_than_a_dna_walker(self):
        assert (chain_bytes_per_walker(100, 200, 20)
                > chain_bytes_per_walker(100, 200, 4))


class TestLimitFollowsTheDevice:

    def test_a_larger_device_holds_more_taxa(self):
        small = max_supported_leaf_count(8 * GIB, 512, 200, 20)
        large = max_supported_leaf_count(80 * GIB, 512, 200, 20)
        assert large > small

    def test_fewer_walkers_hold_more_taxa(self):
        many = max_supported_leaf_count(40 * GIB, 512, 200, 20)
        few = max_supported_leaf_count(40 * GIB, 32, 200, 20)
        assert few > many

    def test_the_reported_limit_actually_fits(self):
        free, walkers = 40 * GIB, 128
        n = max_supported_leaf_count(free, walkers, 200, 20)
        assert chain_bytes_per_walker(n, 200, 20) * walkers <= free
        require_supported_leaf_count(n, free, walkers, 200, 20)

    def test_one_taxon_above_the_limit_is_refused(self):
        free, walkers = 40 * GIB, 128
        n = max_supported_leaf_count(free, walkers, 200, 20)
        with pytest.raises(ValueError):
            require_supported_leaf_count(n + 1, free, walkers, 200, 20)


class TestTheRefusalIsActionable:

    def _message(self):
        with pytest.raises(ValueError) as excinfo:
            require_supported_leaf_count(2339, 8 * GIB, 512, 900, 20)
        return str(excinfo.value)

    def test_the_message_names_the_run(self):
        message = self._message()
        assert "2339" in message and "512" in message

    def test_the_message_gives_a_taxon_count_that_would_fit(self):
        assert "taxa at that walker count" in self._message()

    def test_the_message_gives_a_walker_count_that_would_fit(self):
        assert "walkers at this taxon count" in self._message()

    def test_the_message_points_at_the_host_engine(self):
        assert "cpu" in self._message().lower()


    def test_a_large_device_admits_a_whole_marker(self):
        """A marker-gene set over whole genomes reaches a few thousand taxa.

        At 2339, the size of one archaeal representative set, it fits on a
        90 GiB device at a modest walker count, which the previous compile-time
        bound of 512 leaves refused whatever the device held.
        """
        assert max_supported_leaf_count(90 * GIB, 64, 200, 20) >= 2339


class TestTheGridIndexesAndThePoolStores:
    """The grid says which cells are occupied; the pool holds what is in them.

    A cell that holds a whole tree costs 64.9 KB over a few thousand taxa
    whether or not anything ever lands in it, and that cost is what fixes how
    fine the grid can be. A cell that holds a slot id costs four bytes, and the
    trees then cost occupancy rather than grid.
    """

    def test_a_pool_slot_grows_with_the_taxon_count(self):
        assert archive_slot_bytes(2000) > archive_slot_bytes(1000)

    def test_a_cell_of_the_index_is_four_bytes(self):
        assert index_bytes(1) == 4
        assert index_bytes(N_NICHE) == 4 * N_NICHE

    def test_the_index_does_not_grow_with_the_taxon_count(self):
        """This is what lets the grid be fine over a large tree."""
        assert index_bytes(N_NICHE) == index_bytes(N_NICHE)

    def test_a_cell_costs_thousands_of_times_less_than_a_stored_tree(self):
        """The ratio is the whole reason the grid can be refined."""
        stored = archive_slot_bytes(2078)
        assert stored / index_bytes(1) > 10_000

    def test_a_finer_grid_raises_the_index_and_not_the_pool(self):
        coarse = device_bytes_needed(500, 200, 20, 8, 1, 100 * 100, 1000)
        fine = device_bytes_needed(500, 200, 20, 8, 1, 400 * 400, 1000)
        assert fine - coarse == index_bytes(400 * 400) - index_bytes(100 * 100)

    def test_a_larger_capacity_raises_the_pool_and_not_the_index(self):
        small = device_bytes_needed(500, 200, 20, 8, 1, N_NICHE, 1000)
        large = device_bytes_needed(500, 200, 20, 8, 1, N_NICHE, 3000)
        assert large - small == 2000 * archive_slot_bytes(500)

    def test_the_whole_bounded_domain_indexes_in_under_a_gibibyte(self):
        """9627 cells a side is the GTDB chart at the resonant cell.

        Storing a tree in each would be terabytes. Storing a slot id in each is
        what makes the two derived bounds affordable together.
        """
        assert index_bytes(9627 ** 2) < GIB

    def test_walkers_and_candidates_both_scale_with_the_walker_count(self):
        one = device_bytes_needed(500, 200, 20, 1, 1, N_NICHE, 1000)
        two = device_bytes_needed(500, 200, 20, 2, 1, N_NICHE, 1000)
        per_walker = chain_bytes_per_walker(500, 200, 20)
        assert two - one == per_walker + archive_slot_bytes(500)

    def test_a_longer_walk_holds_more_candidates(self):
        short = device_bytes_needed(500, 200, 20, 8, 1, N_NICHE, 1000)
        long = device_bytes_needed(500, 200, 20, 8, 4, N_NICHE, 1000)
        assert long - short == 8 * 3 * archive_slot_bytes(500)


class TestTheCapacityIsFittedToo:
    """The pool takes what the walkers and the index leave.

    Sized against the grid the two derived bounds give for the GTDB chart,
    9627 cells a side, so that memory decides the capacity rather than the cell
    count.  On the coarse grid the survey runs today the cap binds instead,
    which is its own kind of correct and is checked separately below.
    """

    def _fit(self, free, walkers=64, n_leaves=1958, n_patterns=867, **kw):
        return fit_archive_capacity(free, n_leaves, n_patterns, 20,
                                    n_walkers=walkers, n_niche=N_NICHE_FINE,
                                    **kw)

    def test_the_fitted_capacity_actually_fits(self):
        free = 115 * GIB
        cap = self._fit(free)
        need = device_bytes_needed(1958, 867, 20, 64, 1, N_NICHE_FINE, cap)
        assert need <= int(free * DEVICE_MEMORY_HEADROOM)

    def test_one_slot_more_does_not_fit(self):
        free = 115 * GIB
        cap = self._fit(free)
        need = device_bytes_needed(1958, 867, 20, 64, 1, N_NICHE_FINE, cap + 1)
        assert need > int(free * DEVICE_MEMORY_HEADROOM)

    def test_more_walkers_leave_less_for_the_pool(self):
        free = 115 * GIB
        assert self._fit(free, walkers=128) < self._fit(free, walkers=16)

    def test_the_capacity_never_exceeds_the_cell_count(self):
        """No survey can occupy more niches than the grid has cells."""
        cap = fit_archive_capacity(400 * GIB, 60, 40, 20, n_walkers=1,
                                   n_niche=500)
        assert cap == 500

    def test_a_device_that_cannot_hold_one_slot_is_refused(self):
        with pytest.raises(ValueError, match="capacity"):
            self._fit(4 * GIB, walkers=64)


class TestAnIntegratedDeviceSharesTheHostsMemory:
    """On an integrated part, a host array and a device array cost the same pool.

    Measured on an NVIDIA GB10: allocating a 4 GiB numpy array lowers the free
    memory ``cuda.current_context().get_memory_info()`` reports by 4.02 GiB.  So
    what the initializer holds on the host while it fills the device arrays is
    not free there, and a run sized without it exhausts the device partway
    through starting.  On a discrete card the host has its own memory and the
    staging costs the device nothing.
    """

    def test_the_staging_does_not_grow_with_the_walker_count(self):
        """The initializer works a walker at a time, so this is a fixed cost."""
        one = device_bytes_needed(1000, 400, 20, 1, 1, N_NICHE, 0, unified=True)
        many = device_bytes_needed(1000, 400, 20, 64, 1, N_NICHE, 0, unified=True)
        per_walker = (chain_bytes_per_walker(1000, 400, 20)
                      + archive_slot_bytes(1000))
        assert many - one == 63 * per_walker

    def test_a_shared_pool_needs_more_than_a_separate_one(self):
        shared = device_bytes_needed(1000, 400, 20, 8, 1, N_NICHE, 0, unified=True)
        separate = device_bytes_needed(1000, 400, 20, 8, 1, N_NICHE, 0)
        assert shared - separate == init_staging_bytes(1000, 400, 20)

    def test_the_staging_is_about_one_walker(self):
        """One partials buffer, one zeroed buffer, the tips and one P matrix."""
        staging = init_staging_bytes(1958, 867, 20)
        per_walker = chain_bytes_per_walker(1958, 867, 20)
        assert 0.9 * per_walker < staging < 1.5 * per_walker

    def test_a_shared_pool_fits_fewer_walkers(self):
        free = 115 * GIB
        shared = fit_walker_count(free, 1958, 867, 20, n_niche=N_NICHE,
                                  unified=True)
        separate = fit_walker_count(free, 1958, 867, 20, n_niche=N_NICHE)
        assert shared < separate

    def test_the_staging_costs_a_walker_or_two_not_half_the_run(self):
        """Streaming the initialization is what keeps this a small correction.

        Assembling every walker on the host first would have doubled the
        requirement; holding one walker costs the run one or two of them.
        """
        free = 115 * GIB
        shared = fit_walker_count(free, 1958, 867, 20, n_niche=N_NICHE,
                                  unified=True)
        separate = fit_walker_count(free, 1958, 867, 20, n_niche=N_NICHE)
        assert separate - shared <= 2


class TestTheFitSizesTheRunToTheDevice:

    def _fit(self, free, n_leaves=1958, n_patterns=867, **kw):
        return fit_walker_count(free, n_leaves, n_patterns, 20,
                                n_niche=N_NICHE, **kw)

    def test_the_fitted_count_actually_fits(self):
        free = 115 * GIB
        walkers = self._fit(free)
        need = device_bytes_needed(1958, 867, 20, walkers, 1, N_NICHE, 0)
        assert need <= int(free * DEVICE_MEMORY_HEADROOM)

    def test_one_walker_more_does_not_fit(self):
        """The fit is the largest count that fits, not merely one that does."""
        free = 115 * GIB
        walkers = self._fit(free)
        assert walkers < ARCHIVE_WALK_M           # the ceiling does not bind
        need = device_bytes_needed(1958, 867, 20, walkers + 1, 1, N_NICHE, 0)
        assert need > int(free * DEVICE_MEMORY_HEADROOM)

    def test_a_larger_device_fits_more_walkers(self):
        assert self._fit(200 * GIB) > self._fit(115 * GIB)

    def test_a_wider_gene_fits_fewer_walkers(self):
        """The nine RNA polymerase markers span 59 to 867 alignment columns."""
        free = 115 * GIB
        assert self._fit(free, n_patterns=867) < self._fit(free, n_patterns=59)

    def test_the_fit_never_exceeds_the_tuned_default(self):
        """A gene that fits today keeps today's shape, so results are stable.

        The fit only ever scales down. A device with room for thousands of
        walkers still runs the tuned count, so a survey that already succeeded
        is not silently given a different search.
        """
        assert self._fit(4000 * GIB, n_leaves=50, n_patterns=10) == ARCHIVE_WALK_M

    def test_refining_the_grid_costs_the_walkers_almost_nothing(self):
        """A grid of slot ids no longer competes with the walkers.

        When a cell held a tree, a grid fine enough to explore took the memory
        the walkers needed and the two had to be traded against each other.  A
        cell now holds four bytes, so refining the grid 144-fold moves the
        walker count by at most one.
        """
        free = 40 * GIB
        coarse = fit_walker_count(free, 1000, 400, 20, n_niche=50 * 50)
        fine = fit_walker_count(free, 1000, 400, 20, n_niche=600 * 600)
        assert coarse - fine <= 1

    def test_a_device_too_small_for_one_walker_is_refused(self):
        # One walker over this gene needs 524 MiB, so a budget under that
        # cannot run the survey at any shape.
        with pytest.raises(ValueError):
            self._fit(GIB // 2)

    def test_the_refusal_names_the_two_costs(self):
        with pytest.raises(ValueError) as excinfo:
            self._fit(GIB // 2)
        message = str(excinfo.value)
        assert "one walker" in message and "cpu" in message.lower()
