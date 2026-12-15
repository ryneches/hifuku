"""The digests that decide whether two pieces of work are commensurable.

Each test here fixes one property a digest must have for the survey file to be
able to hold work from more than one run. What a digest covers is as much a
decision as what it leaves out, and both are asserted.
"""
import dataclasses

import numpy as np
import pytest

from hifuku.digest import (canonical_digest, framework_digest, inputs_digest,
                           record_seal, run_digest, state_digest, task_digest)
from hifuku.params import DIGESTED_FIELDS, ArchiveParams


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
        params=ArchiveParams(**overrides), digested=DIGESTED_FIELDS)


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


# ---------------------------------------------------------------------------
# The digests of a sealed record
#
# A record is a link in a chain: seal = H(parent seal, inputs, end state).  Each
# of the three has to change when any one of its parts changes, or a record
# could claim that part falsely and keep its seal.

def _snapshot(**overrides):
    parts = dict(engine="cpu", host_rng='{"state": 1}', device_rng=None,
                 keys=np.array([[0, 0], [0, 1]]), variations=200,
                 cp_new=(1, 1), cp_gain=(0.5, 0.25), gain=0.75)
    parts.update(overrides)
    return parts


def _state(**overrides):
    parts = dict(result_digest="r" * 64, z=np.array([0.1, 0.2]),
                 lam=np.array([[0.31, 0.42], [0.55, np.nan]]),
                 history=np.array([[0.0, 1, -5.0, np.nan, np.nan],
                                   [100.0, 2, -4.0, 0.5, 0.1]]),
                 snapshot=_snapshot())
    parts.update(overrides)
    return state_digest(**parts)


@pytest.mark.parametrize("change", [
    dict(result_digest="s" * 64),
    dict(z=np.array([0.1, 0.3])),
    dict(lam=np.array([[0.31, 0.43], [0.55, np.nan]])),
    dict(history=np.array([[0.0, 1, -5.0, np.nan, np.nan],
                           [100.0, 3, -4.0, 0.5, 0.1]])),
    dict(history=np.array([[0.0, 1, -5.0, np.nan, np.nan]])),
    dict(snapshot=None),
    dict(snapshot=_snapshot(engine="numba-cuda")),
    dict(snapshot=_snapshot(host_rng='{"state": 2}')),
    dict(snapshot=_snapshot(device_rng=np.zeros((2, 2), dtype=np.uint64))),
    dict(snapshot=_snapshot(keys=np.array([[0, 1], [0, 0]]))),
    dict(snapshot=_snapshot(variations=201)),
    dict(snapshot=_snapshot(cp_new=(1, 2))),
    dict(snapshot=_snapshot(cp_gain=(0.5, 0.26))),
    dict(snapshot=_snapshot(gain=0.76)),
], ids=lambda change: next(iter(change)))
def test_the_state_digest_follows_every_part_of_the_end_state(change):
    assert _state(**change) != _state()


def test_the_state_digest_reads_a_nan_by_its_bits():
    """A NaN never equals itself, and the digest still has to repeat."""
    assert _state() == _state()
    zeroed = np.array([[0.0, 1, -5.0, 0.0, 0.0], [100.0, 2, -4.0, 0.5, 0.1]])
    assert _state(history=zeroed) != _state()


def test_the_qd_rows_enter_the_state_only_when_given():
    """A record with no QD-score rows hashes as the parts it holds give."""
    rows = np.array([[-5.0, 1.0, -5.0], [-8.0, 2.0, -5.0]])
    assert _state(qd=None) == _state()
    assert _state(qd=rows) != _state()
    changed = rows.copy()
    changed[1, 0] = -8.5
    assert _state(qd=changed) != _state(qd=rows)


def test_the_key_order_is_part_of_the_state():
    """A pass draws an index into the key list, so the order is state."""
    flipped = _snapshot(keys=np.array([[0, 1], [0, 0]]))
    assert _state(snapshot=flipped) != _state()


def _inputs(**overrides):
    parts = dict(task_digest="t" * 64,
                 params={"n_iters": 100, "p_move_nni": 0.25},
                 gpu_params={}, engine="cpu", start_state="")
    parts.update(overrides)
    return inputs_digest(**parts)


@pytest.mark.parametrize("change", [
    dict(task_digest="u" * 64),
    dict(params={"n_iters": 101, "p_move_nni": 0.25}),
    dict(params={"n_iters": 100, "p_move_nni": 0.26}),
    dict(gpu_params={"extent": "auto"}),
    dict(engine="numba-cuda"),
    dict(start_state="s" * 64),
], ids=lambda change: next(iter(change)))
def test_the_inputs_digest_follows_every_input(change):
    assert _inputs(**change) != _inputs()


def test_the_inputs_digest_ignores_the_order_parameters_are_named_in():
    assert _inputs(params={"p_move_nni": 0.25, "n_iters": 100}) == _inputs()


@pytest.mark.parametrize("change", [
    dict(parent_seal="p" * 64),
    dict(inputs_digest="j" * 64),
    dict(state_digest="k" * 64),
    dict(facts={"n_iters": 101}),
], ids=lambda change: next(iter(change)))
def test_the_seal_follows_the_parent_the_inputs_the_state_and_the_facts(
        change):
    base = dict(parent_seal="", inputs_digest="i" * 64, state_digest="s" * 64,
                facts={"n_iters": 100})
    assert record_seal(**{**base, **change}) != record_seal(**base)


def test_the_run_id_follows_the_seals_of_its_records():
    base = dict(framework_digest="f" * 64, provenance={"host": "h"})
    one = run_digest(seals=["a" * 64, "b" * 64], **base)
    assert run_digest(seals=["b" * 64, "a" * 64], **base) == one
    assert run_digest(seals=["a" * 64, "c" * 64], **base) != one


def test_a_fresh_task_digest_does_not_name_a_parent_seal():
    """An ab initio task keeps the digest it had before records were sealed."""
    assert _task() == task_digest(
        framework_digest="f" * 64,
        anchors=[("a", "0" * 64), ("b", "1" * 64), ("c", "2" * 64)],
        gene=("a", "0" * 64), model="lg", metric_w=0.5,
        params=ArchiveParams(), digested=DIGESTED_FIELDS, parent_seal="")


def test_a_task_digest_follows_the_parent_seal():
    kw = dict(framework_digest="f" * 64,
              anchors=[("a", "0" * 64), ("b", "1" * 64), ("c", "2" * 64)],
              gene=("a", "0" * 64), model="lg", metric_w=0.5,
              params=ArchiveParams(), digested=DIGESTED_FIELDS,
              parent="run")
    assert task_digest(parent_seal="p" * 64, **kw) != \
        task_digest(parent_seal="q" * 64, **kw)
