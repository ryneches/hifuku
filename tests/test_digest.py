"""The digests that decide whether two pieces of work are commensurable.

Each test here fixes one property a digest must have for the survey file to be
able to hold work from more than one run. What a digest covers is as much a
decision as what it leaves out, and both are asserted.
"""
import dataclasses

import numpy as np

from hifuku.digest import canonical_digest, framework_digest, task_digest
from hifuku.params import ArchiveParams


def test_parts_cannot_be_confused_by_concatenation():
    """Length prefixes keep two splittings of one stream apart.

    Without them, ("ab", "c") and ("a", "bc") hash alike, and two frameworks
    differing only in where one label ends would agree.
    """
    assert canonical_digest(b"ab", b"c") != canonical_digest(b"a", b"bc")


def test_it_is_stable_across_calls():
    assert canonical_digest(b"x", b"y") == canonical_digest(b"x", b"y")


def test_the_framework_digest_follows_the_taxon_order():
    """An ordering of the namespace is a coordinate system, so it is hashed.

    A taxon's position is its global index, the index fixes the leaf order every
    tree is numbered in, and a walk picks a node by drawing an index.  Two
    namespaces holding one set in two orders send an otherwise identical survey
    to two different places, so they are two frameworks.
    """
    args = dict(alignments=[("a", "0" * 64, "(x:1,y:1);")],
                charts=[(("a", "a", "a"), np.zeros((3, 2)),
                         np.zeros((3, 3)), np.ones((3, 3)))],
                model="lg", metric_w=0.5)
    first = framework_digest(taxa=["x", "y", "z"], **args)
    second = framework_digest(taxa=["z", "x", "y"], **args)
    assert first != second


def test_one_taxon_order_is_one_framework():
    """The order is what is hashed, so repeating it agrees."""
    args = dict(alignments=[("a", "0" * 64, "(x:1,y:1);")],
                charts=[(("a", "a", "a"), np.zeros((3, 2)),
                         np.zeros((3, 3)), np.ones((3, 3)))],
                model="lg", metric_w=0.5)
    assert framework_digest(taxa=["x", "y", "z"], **args) == \
        framework_digest(taxa=["x", "y", "z"], **args)


def test_the_framework_digest_follows_a_branch_length():
    """It covers what the framework produced, so a moved tree is a new frame."""
    args = dict(taxa=["x", "y"],
                charts=[(("a", "a", "a"), np.zeros((3, 2)),
                         np.zeros((3, 3)), np.ones((3, 3)))],
                model="lg", metric_w=0.5)
    first = framework_digest(alignments=[("a", "0" * 64, "(x:1,y:1);")], **args)
    second = framework_digest(alignments=[("a", "0" * 64, "(x:1,y:2);")], **args)
    assert first != second


def test_the_framework_digest_follows_the_chart_order():
    """A chart is referred to by position, so the order is part of the identity.

    Two frameworks holding one set of charts in two orders are not
    interchangeable: a batch that says chart 0 means a different chart in each.
    Sorting the charts here would let a run made against one be appended to the
    other and have every survey read against the wrong chart.
    """
    args = dict(taxa=["x", "y"],
                alignments=[("a", "0" * 64, "(x:1,y:1);"),
                            ("b", "1" * 64, "(x:1,y:2);")],
                model="lg", metric_w=0.5)
    first = (("a", "b", "a"), np.zeros((3, 2)), np.zeros((3, 3)),
             np.ones((3, 3)))
    second = (("b", "a", "b"), np.zeros((3, 2)), np.zeros((3, 3)),
              np.ones((3, 3)))
    assert framework_digest(charts=[first, second], **args) != \
        framework_digest(charts=[second, first], **args)


def test_the_framework_digest_ignores_the_alignment_order():
    """The pool is a set: nothing refers to a position in it."""
    args = dict(taxa=["x", "y"],
                charts=[(("a", "a", "a"), np.zeros((3, 2)),
                         np.zeros((3, 3)), np.ones((3, 3)))],
                model="lg", metric_w=0.5)
    one = [("a", "0" * 64, "(x:1,y:1);"), ("b", "1" * 64, "(x:1,y:2);")]
    assert framework_digest(alignments=one, **args) == \
        framework_digest(alignments=one[::-1], **args)


def _task(**overrides):
    return task_digest(
        framework_digest="f" * 64,
        anchors=[("a", "0" * 64), ("b", "1" * 64), ("c", "2" * 64)],
        gene=("a", "0" * 64), model="lg", metric_w=0.5,
        params=ArchiveParams(**overrides))


def test_the_task_digest_ignores_the_device_tuning():
    """A host run and a device run of one batch asked the same question.

    The backends resolve these three fields to different values, so digesting
    them would make "same task, different result" unreachable, and that case is
    the reason two digests exist.
    """
    assert _task(n_walkers=1, walk_steps=1, checkpoint_every=4096) == \
        _task(n_walkers=512, walk_steps=8, checkpoint_every=65536)


def test_the_task_digest_follows_the_niche_size():
    """A sketch run and a deep run share a framework and ask different
    questions, so the framework digest agrees and the task digest does not."""
    assert _task(cell=0.02) != _task(cell=0.05)


def test_every_archive_parameter_is_classified():
    """A field added without a decision would silently leave the digest.

    The metadata is the decision, and this fails until it is made.
    """
    unclassified = [f.name for f in dataclasses.fields(ArchiveParams)
                    if "digested" not in f.metadata]
    assert unclassified == []
