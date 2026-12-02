"""The taxon table maps a label to an index in constant time.

Registration happens once per taxon per alignment, so a survey over a hundred
markers calls it a few hundred thousand times. A lookup that scans the table
makes the total cost grow with the square of the taxon count.
"""
import time

import pytest

from hifuku.taxa import AlignmentIndex, TaxonTable


class TestLookupCost:

    def test_twenty_thousand_taxa_register_quickly(self):
        """A map registers 20000 taxa in about 6 ms.

        A scan of the table takes about 6 s for the same work, because the cost
        of one lookup then grows with the table. The bound of 1 s sits about
        150x above the map and about 6x below the scan, so the result holds on
        a loaded machine and still reports a scan.

        The registration runs on this thread, so the test reads this thread's
        processor time, which time spent preempted by the host does not add to.
        """
        table = TaxonTable()
        start = time.thread_time()
        for i in range(20_000):
            table.require(f"T{i}")
        elapsed = time.thread_time() - start
        assert table.n_taxa == 20_000
        assert elapsed < 1.0, f"registering 20000 taxa took {elapsed:.2f}s"


class TestRegistration:

    def test_require_assigns_indices_in_order(self):
        table = TaxonTable()
        assert [table.require(x) for x in ("c", "a", "b")] == [0, 1, 2]

    def test_require_is_idempotent(self):
        table = TaxonTable()
        first = table.require("a")
        assert table.require("a") == first
        assert table.n_taxa == 1

    def test_index_of_finds_a_registered_label(self):
        table = TaxonTable()
        table.require("a")
        assert table.index_of("a") == 0

    def test_index_of_raises_for_an_absent_label(self):
        table = TaxonTable()
        with pytest.raises(KeyError):
            table.index_of("missing")

    def test_label_of_reverses_require(self):
        table = TaxonTable()
        for x in ("c", "a", "b"):
            table.require(x)
        assert [table.label_of(i) for i in range(3)] == ["c", "a", "b"]

    def test_labels_follow_registration_order(self):
        table = TaxonTable()
        for x in ("c", "a", "b"):
            table.require(x)
        assert table.labels == ["c", "a", "b"]

    def test_contains_reports_membership(self):
        table = TaxonTable()
        table.require("a")
        assert "a" in table
        assert "b" not in table

    def test_len_counts_the_taxa(self):
        table = TaxonTable()
        for x in ("a", "b"):
            table.require(x)
        assert len(table) == 2 == table.n_taxa


class TestAlignmentIndexStillWorks:
    """AlignmentIndex builds on the table, so it keeps its behavior."""

    def test_local_to_global_follows_the_table(self):
        table = TaxonTable()
        table.require("z")
        index = AlignmentIndex(table, ["a", "z", "b"])
        assert list(index.local_to_global) == [1, 0, 2]

    def test_duplicate_labels_raise(self):
        table = TaxonTable()
        with pytest.raises(ValueError):
            AlignmentIndex(table, ["a", "a"])
