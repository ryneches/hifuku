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
                               fit_walker_count,
                               init_staging_bytes,
                               max_supported_leaf_count,
                               require_supported_leaf_count)
from hifuku.constants import ARCHIVE_WALK_M, DEVICE_MEMORY_HEADROOM

GIB = 2 ** 30

#: A device niche allocation at the default cell and extent: 400 by 400.
N_NICHE = 400 * 400 + 1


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


class TestTheArchiveIsCounted:
    """The niche allocation is a fixed cost that no walker count reduces.

    It holds one flat tree state per niche, so it grows with the taxon count and
    with the fineness of the grid. At the default cell and extent over a few
    thousand taxa it reaches several gibibytes, which is large enough that a
    sizing rule that leaves it out can pass a run the device cannot hold.
    """

    def test_a_slot_grows_with_the_taxon_count(self):
        assert archive_slot_bytes(2000) > archive_slot_bytes(1000)

    def test_the_allocation_is_gibibytes_at_marker_scale(self):
        """2339 taxa on a 400 by 400 grid: a cost worth subtracting."""
        assert device_bytes_needed(2339, 200, 20, 0, 1, N_NICHE) > 8 * GIB

    def test_a_finer_grid_costs_more(self):
        coarse = device_bytes_needed(500, 200, 20, 8, 1, 100 * 100)
        fine = device_bytes_needed(500, 200, 20, 8, 1, 400 * 400)
        assert fine > coarse

    def test_walkers_and_candidates_both_scale_with_the_walker_count(self):
        one = device_bytes_needed(500, 200, 20, 1, 1, N_NICHE)
        two = device_bytes_needed(500, 200, 20, 2, 1, N_NICHE)
        per_walker = chain_bytes_per_walker(500, 200, 20)
        assert two - one == per_walker + archive_slot_bytes(500)

    def test_a_longer_walk_holds_more_candidates(self):
        short = device_bytes_needed(500, 200, 20, 8, 1, N_NICHE)
        long = device_bytes_needed(500, 200, 20, 8, 4, N_NICHE)
        assert long - short == 8 * 3 * archive_slot_bytes(500)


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
        one = device_bytes_needed(1000, 400, 20, 1, 1, N_NICHE, unified=True)
        many = device_bytes_needed(1000, 400, 20, 64, 1, N_NICHE, unified=True)
        per_walker = (chain_bytes_per_walker(1000, 400, 20)
                      + archive_slot_bytes(1000))
        assert many - one == 63 * per_walker

    def test_a_shared_pool_needs_more_than_a_separate_one(self):
        shared = device_bytes_needed(1000, 400, 20, 8, 1, N_NICHE, unified=True)
        separate = device_bytes_needed(1000, 400, 20, 8, 1, N_NICHE)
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
        need = device_bytes_needed(1958, 867, 20, walkers, 1, N_NICHE)
        assert need <= int(free * DEVICE_MEMORY_HEADROOM)

    def test_one_walker_more_does_not_fit(self):
        """The fit is the largest count that fits, not merely one that does."""
        free = 115 * GIB
        walkers = self._fit(free)
        assert walkers < ARCHIVE_WALK_M           # the ceiling does not bind
        need = device_bytes_needed(1958, 867, 20, walkers + 1, 1, N_NICHE)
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

    def test_the_archive_is_subtracted_before_the_walkers(self):
        """A grid fine enough to crowd the walkers leaves room for fewer."""
        free = 40 * GIB
        coarse = fit_walker_count(free, 1000, 400, 20, n_niche=50 * 50)
        fine = fit_walker_count(free, 1000, 400, 20, n_niche=600 * 600)
        assert fine < coarse

    def test_a_device_too_small_for_one_walker_is_refused(self):
        with pytest.raises(ValueError):
            self._fit(4 * GIB)

    def test_a_device_the_archive_alone_fills_is_refused(self):
        """The walkers are not the only thing that can fail to fit."""
        with pytest.raises(ValueError) as excinfo:
            fit_walker_count(2 * GIB, 2339, 200, 20, n_niche=N_NICHE)
        assert "niche allocation" in str(excinfo.value)

    def test_the_refusal_names_the_two_costs(self):
        with pytest.raises(ValueError) as excinfo:
            self._fit(4 * GIB)
        message = str(excinfo.value)
        assert "one walker" in message and "cpu" in message.lower()
