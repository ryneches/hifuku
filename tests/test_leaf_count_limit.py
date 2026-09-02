"""The device engine reports a taxon count it cannot hold.

The device kernels size their per-thread buffers at compile time, from
``_MAX_LEAVES``. A tree with more leaves than that overruns the clade-hash
walk, which then reads a part of the tree and returns a branch score for a
tree that was never there. The survey must stop instead.
"""
import pytest

from hifuku.chain_tree import require_supported_leaf_count
from hifuku.constants import _MAX_LEAVES


class TestRequireSupportedLeafCount:

    def test_accepts_the_largest_supported_count(self):
        require_supported_leaf_count(_MAX_LEAVES)

    def test_accepts_a_small_count(self):
        require_supported_leaf_count(4)

    def test_rejects_one_over_the_limit(self):
        with pytest.raises(ValueError):
            require_supported_leaf_count(_MAX_LEAVES + 1)

    def test_message_names_both_counts(self):
        with pytest.raises(ValueError) as excinfo:
            require_supported_leaf_count(2339)
        message = str(excinfo.value)
        assert "2339" in message
        assert str(_MAX_LEAVES) in message

    def test_message_points_at_the_host_engine(self):
        """A caller over the limit needs to know the host engine still works."""
        with pytest.raises(ValueError) as excinfo:
            require_supported_leaf_count(_MAX_LEAVES + 1)
        assert "cpu" in str(excinfo.value).lower()
