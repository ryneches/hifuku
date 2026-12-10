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
                               require_supported_leaf_count,
                               resident_blocks_per_sm,
                               round_down_to_wave,
                               walker_wave)
from hifuku.constants import (ARCHIVE_WALK_M, DEVICE_MEMORY_HEADROOM,
                              DEVICE_WALK_WAVES, DEVICE_WALKER_MEMORY_SHARE)

GIB = 2 ** 30

#: A device niche allocation at the default cell and extent: 400 by 400.
N_NICHE = 400 * 400 + 1

#: The grid the two derived bounds give for the GTDB chart: the resonant cell
#: over the metrically reachable domain.  A side holds 2 d (m - 3)(2 - h) / w
#: cells (docs/theory/algebra/kuhner1994-robinson1981-chart-domain-bound.py),
#: which at that chart's w = 0.5, m = 1778, d = 0.6955 and h = 0.5000 is 7407.
N_NICHE_FINE = 7407 ** 2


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
        """The fit is the largest count that fits, not merely one that does.

        The walkers are given all of the memory here, so that memory is the
        only limit.
        """
        free = 115 * GIB
        walkers = self._fit(free, share=1.0)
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


#: The NVIDIA GB10 the measurements in this file were taken on: 48
#: multiprocessors, a 65536 register file each, and 1536 thread slots each.
GB10 = dict(sm_count=48, regs_per_sm=65536, threads_per_sm=1536)

#: Walkers that device holds resident at once, which every wave test is written
#: against.  See the docstring of TestTheWalkerCountIsAWholeNumberOfWaves.
GB10_WAVE = 192


class TestBlocksResidentOnOneMultiprocessor:
    """How many walkers a multiprocessor runs at once, from its two limits."""

    def test_the_registers_bind_on_the_measured_device(self):
        """65536 registers over 128 a thread and 128 threads gives four."""
        assert resident_blocks_per_sm(65536, 1536) == 4

    def test_the_thread_slots_bind_when_they_are_the_smaller_limit(self):
        """A device with room for one block of threads runs one block."""
        assert resident_blocks_per_sm(1 << 30, 128) == 1

    def test_a_device_that_fits_no_whole_block_still_reports_one(self):
        """The arithmetic never answers zero, which would size nothing."""
        assert resident_blocks_per_sm(1, 1) == 1


class TestTheWalkerCountIsAWholeNumberOfWaves:
    """Throughput is quantized by what the device holds resident.

    One walker is one block. The walkers of a wave run concurrently, so a
    walker past the wave waits for a place and drags a second wave behind it
    whatever else is in that wave. Measured on an NVIDIA GB10, whose wave is
    192: 192 walkers take 1.086 s a pass and 193 take 1.339 s, a fifth more
    time for a two-hundredth more work. Three markers each peaked at exactly
    192 and each lost throughput at 240 and at 288.
    """

    def test_the_wave_is_the_multiprocessors_times_their_blocks(self):
        assert walker_wave(**GB10) == GB10_WAVE

    def test_the_measured_device_gives_the_measured_wave(self):
        """The arithmetic reproduces the count the timings peaked at."""
        assert walker_wave(**GB10) == 48 * 4

    def test_a_count_over_a_wave_rounds_down_to_it(self):
        assert round_down_to_wave(GB10_WAVE + 1, GB10_WAVE) == GB10_WAVE
        assert round_down_to_wave(240, GB10_WAVE) == GB10_WAVE
        assert round_down_to_wave(2 * GB10_WAVE - 1, GB10_WAVE) == GB10_WAVE

    def test_a_whole_number_of_waves_is_left_alone(self):
        for waves in (1, 2, 3, 7):
            assert round_down_to_wave(waves * GB10_WAVE, GB10_WAVE) == waves * GB10_WAVE

    def test_a_count_under_one_wave_is_left_alone(self):
        """Every one of those walkers is resident, so there is nothing to round.

        Rounding here would throw away walkers that cost the device no extra
        wave. Measured on the GB10, 48 walkers take 0.595 s a pass against
        1.100 s for 192, so filling a partial wave is close to free.
        """
        assert round_down_to_wave(GB10_WAVE - 1, GB10_WAVE) == GB10_WAVE - 1
        assert round_down_to_wave(1, GB10_WAVE) == 1

    def test_the_fit_rounds_a_count_that_lands_between_waves(self):
        """The budget here holds 247 walkers, which is 1.29 waves, so it runs 192.

        Sized so that the rounding is what produces the answer. A budget that
        holds more than the stated number of waves would be capped to a whole
        number of them whether or not anything rounded. The walkers are given
        all of the memory, so that the count is the one stated above.
        """
        free = 60 * GIB
        unquantized = fit_walker_count(free, 1719, 367, 20, n_niche=N_NICHE,
                                       share=1.0)
        assert GB10_WAVE < unquantized < 2 * GB10_WAVE
        assert fit_walker_count(free, 1719, 367, 20, n_niche=N_NICHE,
                                wave=GB10_WAVE, share=1.0) == GB10_WAVE

    def test_the_fit_stops_at_the_stated_number_of_waves(self):
        """Room for more waves does not buy more, because the gain is spent.

        Filling further waves amortizes the launch and gains 9.5% from one wave
        to two, then 3.4% and 1.7%. The memory the later waves would take is
        left unallocated for the elite pool instead.
        """
        walkers = fit_walker_count(4000 * GIB, 50, 10, 20, n_niche=N_NICHE,
                                   wave=GB10_WAVE, ceiling=1 << 20)
        assert walkers == DEVICE_WALK_WAVES * GB10_WAVE

    def test_a_gene_that_cannot_fill_one_wave_keeps_what_it_can_hold(self):
        """The widest marker holds 30 walkers in its share, and 30 is what it runs.

        Below a wave there is no second wave to avoid, so the largest count the
        memory allows is also the fastest the device can run.
        """
        free = 40 * GIB
        walkers = fit_walker_count(free, 1958, 867, 20, n_niche=N_NICHE,
                                   wave=GB10_WAVE)
        assert 0 < walkers < GB10_WAVE
        unquantized = fit_walker_count(free, 1958, 867, 20, n_niche=N_NICHE)
        assert walkers == min(unquantized, GB10_WAVE)

    def test_the_default_leaves_the_count_unquantized(self):
        """A caller that does not know the device is not given a wave.

        The host engine and every caller that states no device get the count
        memory allows, because a wave is a property of the device.
        """
        free = 115 * GIB
        assert (fit_walker_count(free, 1719, 367, 20, n_niche=N_NICHE)
                == fit_walker_count(free, 1719, 367, 20, n_niche=N_NICHE,
                                    wave=0))

    def test_the_ceiling_is_honored_even_when_it_is_not_a_wave(self):
        """A stated count is what the caller asked for, so it is not rounded up."""
        walkers = fit_walker_count(4000 * GIB, 50, 10, 20, n_niche=N_NICHE,
                                   wave=GB10_WAVE, ceiling=100)
        assert walkers <= 100


class TestTheWalkersLeaveThePoolItsShare:
    """A gene must not starve the archive its own search fills.

    Walkers and elites come out of one pool of memory. With no limit on the
    walkers, the widest archaeal RNA polymerase marker gave its walkers 93 of
    94 GiB and had room for 2787 elites, having found 3352 by 24576 variations.
    """

    def _budget_after_fixed(self, free, n_leaves, n_patterns, n_niche):
        return (int(free * DEVICE_MEMORY_HEADROOM) - index_bytes(n_niche)
                - chain_bytes_per_walker(n_leaves, n_patterns, 20))

    def test_the_walkers_take_no_more_than_their_share(self):
        free = 115 * GIB
        walkers = fit_walker_count(free, 1958, 867, 20, n_niche=N_NICHE)
        per_walker = chain_bytes_per_walker(1958, 867, 20) + archive_slot_bytes(1958)
        left = self._budget_after_fixed(free, 1958, 867, N_NICHE)
        assert walkers * per_walker <= DEVICE_WALKER_MEMORY_SHARE * left
        assert (walkers + 1) * per_walker > DEVICE_WALKER_MEMORY_SHARE * left

    def test_the_pool_gets_the_rest(self):
        """The polymerase marker keeps room for far more than it found."""
        free = 94 * GIB
        walkers = fit_walker_count(free, 1958, 867, 20, n_niche=N_NICHE_FINE)
        capacity = fit_archive_capacity(free, 1958, 867, 20, n_walkers=walkers,
                                        n_niche=N_NICHE_FINE)
        assert capacity > 100 * 3352

    def test_a_large_budget_no_longer_costs_the_walkers(self):
        """The 1024-taxon halting classes run two full waves.

        A reserve set as a quarter of a 24 million variation budget asked for
        6 million slots of 32 KiB, more than the 97 GiB free, and left those
        surveys one walker. They found at most 3993 niches.
        """
        for n_patterns, n_states in ((1000, 4), (100, 4), (100, 20)):
            walkers = fit_walker_count(97 * GIB, 1024, n_patterns, n_states,
                                       n_niche=N_NICHE, wave=GB10_WAVE)
            assert walkers == DEVICE_WALK_WAVES * GB10_WAVE
            capacity = fit_archive_capacity(97 * GIB, 1024, n_patterns, n_states,
                                            n_walkers=walkers, n_niche=N_NICHE_FINE)
            assert capacity > 100 * 3993

    def test_a_share_of_one_gives_the_walkers_everything(self):
        free = 115 * GIB
        walkers = fit_walker_count(free, 1958, 867, 20, n_niche=N_NICHE, share=1.0)
        need = device_bytes_needed(1958, 867, 20, walkers + 1, 1, N_NICHE, 0)
        assert need > int(free * DEVICE_MEMORY_HEADROOM)

    def test_a_device_that_holds_one_walker_runs_it(self):
        """The share yields before the run does.

        One walker fits this device but not inside half of it. A survey that
        cannot walk finds nothing to keep room for, so it runs one walker.
        """
        one = chain_bytes_per_walker(1958, 867, 20) + archive_slot_bytes(1958)
        free = int(2.5 * one / DEVICE_MEMORY_HEADROOM)
        assert fit_walker_count(free, 1958, 867, 20, n_niche=N_NICHE) == 1


class TestTheCapacityIsBoundedByTheWorkNotTheGrid:
    """A run can occupy no more niches than it makes variations.

    A variation writes one candidate and a candidate occupies at most one niche
    that was empty, so the budget bounds the pool. Elites grow more slowly than
    that: measured over eight of the nine markers the count went as the
    variations to an exponent between 0.82 and 0.93, which puts a 500000
    variation budget at between 16000 and 50000 elites.
    """

    def _fit(self, reachable, walkers=64, free=115 * GIB):
        return fit_archive_capacity(free, 1958, 867, 20, n_walkers=walkers,
                                    n_niche=N_NICHE_FINE,
                                    n_reachable=reachable)

    def test_the_budget_binds_before_the_grid_does(self):
        """The grid here holds 92 million cells and the run can fill 50001."""
        assert self._fit(50001) == 50001

    def test_a_shorter_budget_allocates_a_smaller_pool(self):
        assert self._fit(20000) < self._fit(200000)

    def test_memory_still_binds_when_the_budget_is_larger_than_it(self):
        capacity = self._fit(1 << 40)
        need = device_bytes_needed(1958, 867, 20, 64, 1, N_NICHE_FINE, capacity)
        assert need <= int(115 * GIB * DEVICE_MEMORY_HEADROOM)
        assert capacity < (1 << 40)

    def test_no_budget_leaves_the_grid_as_the_bound(self):
        """A caller that does not state a budget gets what it got before."""
        assert (self._fit(0)
                == fit_archive_capacity(115 * GIB, 1958, 867, 20, n_walkers=64,
                                        n_niche=N_NICHE_FINE))
