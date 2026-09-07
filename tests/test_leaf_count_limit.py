"""The device engine reports what the device it runs on can hold.

Nothing in the kernels fixes a taxon count. Every per-walker buffer is
allocated with the tree, so the limit is the memory of the device.
"""
import pytest

from hifuku.chain_tree import (chain_bytes_per_walker,
                               max_supported_leaf_count,
                               require_supported_leaf_count)

GIB = 2 ** 30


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
