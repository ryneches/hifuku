"""Digests that decide whether two pieces of work are commensurable.

A digest here answers one question: do these two things define the same
coordinate system, or describe the same unit of work?  It is a comparison key
rather than a security measure, and SHA-256 is used because it is standard, fast
enough, and nobody has to wonder whether it is good enough.

Every digest runs over a length-prefixed stream.  Writing the length of each
part before the part means no two splittings of one stream can be confused:
without it, a framework whose labels are "ab" and "c" would agree with one whose
labels are "a" and "bc".  Every digest also mixes in ``DIGEST_SCHEME``, so that
changing what a digest covers changes every digest rather than leaving old and
new quietly incomparable.

There are eight.  :func:`framework_digest` says whether two surveys share a
coordinate system, :func:`task_digest` says whether two surveys asked the same
question, :func:`result_digest` says whether they got the same answer,
:func:`run_digest` identifies one run, and :func:`cloud_digest` says which
points an embedding was built over.

The other three seal a survey record as one link of a chain.
:func:`state_digest` covers the whole state a survey ended in, which is
everything a continuation reads.  :func:`inputs_digest` covers what the engine
was given, the state it started from included.  :func:`record_seal` joins the
seal of the parent record, the inputs and the end state.  A child record names
the seal of its parent, so a change anywhere upstream changes what the child
names.  A seal shows that a record is unchanged since it was made and which
state it started from.  It does not show that the end state follows from the
inputs.  Only a replay of the survey shows that.
"""
from __future__ import annotations

import hashlib
import json
import math

import numpy as np

from hifuku.constants import DIGEST_SCHEME


def canonical_digest(*parts: bytes) -> str:
    """SHA-256 over the parts, each prefixed by its length."""
    h = hashlib.sha256()
    h.update(DIGEST_SCHEME.encode("utf-8"))
    h.update(b"\0")
    for part in parts:
        h.update(len(part).to_bytes(8, "little"))
        h.update(part)
    return h.hexdigest()


def _f8(array) -> bytes:
    """A float array as little-endian float64 bytes, C order."""
    return np.ascontiguousarray(array, dtype="<f8").tobytes()


def _array(array, dtype: str) -> list:
    """An array as its shape and its bytes in ``dtype``, as two digest parts.

    The shape is a part of its own, so that one sequence of values in two
    shapes gives two digests.
    """
    a = np.ascontiguousarray(array, dtype=dtype)
    return ["x".join(str(n) for n in a.shape).encode("utf-8"), a.tobytes()]


def _json(value) -> bytes:
    """A mapping as JSON with sorted keys and no spaces."""
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode(
        "utf-8")


def _quartet_parts(metric: str, quartet) -> list:
    """The digest parts of the tree metric, empty for the branch score.

    The branch score adds nothing, so a digest made before the quartet metric
    existed is the digest it is now.  For the quartet metric the parts are the
    sample size, the salt, the scaled length ``x*``, the scale constant ``k``
    and the weight of the rate term, in that order.

    Raises
    ------
    ValueError
        ``metric`` is not a known metric, or it is ``"quartet"`` and ``quartet``
        is not a tuple of five values.
    """
    if metric == "branch_score":
        return []
    if metric != "quartet":
        raise ValueError(f"unknown tree metric {metric!r}")
    if quartet is None or len(quartet) != 5:
        raise ValueError("the quartet metric needs its parameters: "
                         "(n, salt, x_star, k, rho)")
    n, salt, x_star, k, rho = quartet
    for name, value in (("x_star", x_star), ("k", k), ("rho", rho)):
        if not math.isfinite(value):
            raise ValueError(f"the quartet parameter {name} must be finite, "
                             f"not {value}")
    return [b"quartet", str(int(n)).encode("utf-8"),
            str(int(salt)).encode("utf-8"), _f8([x_star, k, rho])]


def framework_digest(*, taxa, alignments, charts, model, metric_w,
                     metric: str = "branch_score", quartet=None) -> str:
    """What the framework produced, hashed.

    Covers the taxon set, each alignment's identity and tree, each chart's
    anchors and geometry, and the settings that fix the coordinates.  It does
    not cover how the trees were built, because the trees themselves are here:
    two frameworks agree when their coordinates agree, whatever route reached
    them.

    ``taxa`` is hashed in the order it is given, and that order is part of the
    framework.  It fixes each taxon's global index, the index fixes the leaf
    order every tree is numbered in, and a walk picks a node by drawing an
    index, so two frameworks that number one namespace two ways send a survey
    to two different places.

    This used to hash the namespace as a set, on the reasoning that a taxon's
    global index only matches one tree's splits against another's and so cannot
    move a distance.  That is true of the metric and false of the search, and
    hashing it as a set reported two coordinate systems as one.

    The alignments are hashed sorted by label, which is a different case and
    stays: the pool is a set and nothing refers to a position in it.

    The charts are hashed in the order they are given, and are not sorted.  A
    chart is referred to by position, from a batch that says ``chart = 0`` and
    from every stored niche, so two frameworks holding one set of charts in two
    orders are not interchangeable.  Sorting them here would let a run made
    against one be appended to the other, pass this check, and have every survey
    read against the wrong chart.

    The niche size and origin are absent.  They decide how a run bins the plane
    the charts define, not where that plane is, so a coarse run and a fine run
    inside one framework agree here and differ in their task digests.

    Parameters
    ----------
    taxa : iterable of str
        The namespace, in the order that fixes each taxon's global index.
    alignments : iterable of tuple
        ``(label, sha256, newick)`` for each alignment.
    charts : iterable of tuple
        ``(anchors, P, dist, qual)`` for each chart, in the framework's own
        chart order, with ``anchors`` a triple of labels in the order the chart
        was built with, since that order fixes which corner is which, and ``P``
        the ``(3, 2)`` corner coordinates.
    model : str
        Substitution model label.
    metric_w : float
        Topology weight of the branch-score metric.
    metric : str
        ``"branch_score"`` or ``"quartet"``.
    quartet : tuple or None
        ``(n, salt, x_star, k, rho)`` of the quartet metric.  Required when
        ``metric`` is ``"quartet"``, and not read otherwise.
    """
    parts = [b"taxa", "\0".join(taxa).encode("utf-8"), b"alignments"]
    for label, sha256, newick in sorted(alignments):
        parts += [label.encode("utf-8"), sha256.encode("utf-8"),
                  newick.encode("utf-8")]
    parts.append(b"charts")
    for position, (anchors, P, dist, qual) in enumerate(charts):
        parts.append(f"{position}\0{chr(0).join(anchors)}".encode("utf-8"))
        parts += [_f8(P), _f8(dist), _f8(qual)]
    parts += [b"settings", model.encode("utf-8"), _f8([metric_w])]
    parts += _quartet_parts(metric, quartet)
    return canonical_digest(*parts)


#: What the parent field holds for an illumination that started from nothing.
AB_INITIO = "ab initio"


def task_digest(*, framework_digest: str, anchors, gene, model, metric_w,
                params, digested, parent: str = AB_INITIO,
                parent_seal: str = "", metric: str = "branch_score",
                quartet=None) -> str:
    """One gene on one chart, under one set of run parameters, hashed.

    The framework digest is the first part, so a task means nothing outside the
    framework it was made in and two tasks from different frameworks can never
    collide.

    Of the archive parameters, only the names in ``digested`` enter.  Three
    that are not are the ones the backends set for themselves: a host run and a
    device run of one batch ask one question, and recording the machine here
    would make that pair look like two questions.  The other two, the budget
    and the halt's tau, set how long the survey runs, which the record holds
    as outcomes.  The parameters that decide what a survey is looking for,
    the niche size and origin among them, all enter.

    Parameters
    ----------
    framework_digest : str
        The digest of the framework this task runs in.
    anchors : iterable of tuple
        ``(label, sha256)`` for each of the chart's three anchors.
    gene : tuple
        ``(label, sha256)`` of the surveyed alignment.
    model : str
        Substitution model label.
    metric_w : float
        Topology weight of the tree metric.
    params : ArchiveParams
        The run parameters as the caller asked for them.
    digested : tuple of str
        The digested field names,
        :data:`hifuku.params.DIGESTED_FIELDS`.
    parent : str
        The run that holds the illumination this one continues, or
        ``AB_INITIO`` when it starts from nothing.
    parent_seal : str
        The seal of that illumination's record, empty for ``AB_INITIO``.  See
        :func:`record_seal`.

        Both enter the hash, because continuing from a given state is a
        different question than starting fresh, whatever the parameters say, and
        continuing from a different state is a different question again.  They
        enter here and not in :func:`result_digest`, which stays a hash of what
        a survey found: two illuminations that land on the same elites are the
        same finding however each of them got there, and that is what makes a
        duplicate recognizable.
    metric : str
        ``"branch_score"`` or ``"quartet"``.
    quartet : tuple or None
        ``(n, salt, x_star, k, rho)`` of the quartet metric, required for it.
        Left out of the payload for the branch score, so that a branch-score
        task keeps the digest it had before the quartet metric existed.
    """
    payload = {
        "anchors": [[label, sha] for label, sha in anchors],
        "gene": [gene[0], gene[1]],
        "model": model,
        "w": float(metric_w),
        "params": {name: getattr(params, name) for name in digested},
    }
    # Left out when there is no parent, so that an ab initio task keeps the
    # digest it had before illuminations could be continued at all.
    if parent != AB_INITIO or parent_seal:
        payload["parent"] = [parent, parent_seal]
    if _quartet_parts(metric, quartet):
        n, salt, x_star, k, rho = quartet
        payload["quartet"] = {"n": int(n), "salt": int(salt),
                              "x_star": float(x_star), "k": float(k),
                              "rho": float(rho)}
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return canonical_digest(b"task", framework_digest.encode("utf-8"),
                            blob.encode("utf-8"))


def result_digest(*, niche_ij, newicks, logL) -> str:
    """What one survey produced, hashed.

    Two runs of one task that landed on the same elites give one digest, so a
    true duplicate is recognizable as such.  The log-likelihoods enter as their
    exact bits, because two runs that agree on every niche and differ in the
    last place did not do the same thing.

    Parameters
    ----------
    niche_ij : iterable of pair of int
        The filled niches.
    newicks : iterable of str
        The elite tree of each niche, in the order ``niche_ij`` gives.
    logL : iterable of float
        The log-likelihood of each elite, in the same order.
    """
    rows = sorted(zip((tuple(int(v) for v in ij) for ij in niche_ij),
                      newicks, (float(v) for v in logL)))
    parts = []
    for (i, j), newick, value in rows:
        parts += [f"{i},{j}".encode("utf-8"), newick.encode("utf-8"),
                  _f8([value])]
    return canonical_digest(b"result", *parts)


def cloud_digest(*, run_ids, identities) -> str:
    """Which points a cloud holds.

    A point is identified by its run, gene, chart and niche.  The run is part of
    the identity because two runs of one gene can fill one niche with different
    trees, and without it a cloud of n points would carry the same digest as one
    that quietly dropped a duplicate.

    A cloud names its runs, so this digest is stable for as long as those runs
    are in the file and unchanged.  Adding a further run makes a wider cloud
    possible and leaves this one alone.

    Parameters
    ----------
    run_ids : iterable of str
        The runs the cloud spans.
    identities : iterable of tuple
        ``(run_id, gene, chart, i, j)`` for every point.
    """
    parts = [b"runs", "\0".join(sorted(run_ids)).encode("utf-8"), b"points"]
    for run, gene, chart, i, j in sorted(identities):
        parts.append(f"{run}\0{gene}\0{chart}\0{i}\0{j}".encode("utf-8"))
    return canonical_digest(*parts)


def run_digest(*, framework_digest: str, seals, provenance: dict) -> str:
    """What identifies one run: its framework, its records, and who ran it.

    Two runs of one batch on one host at different times differ, because the
    provenance carries the time.  That is deliberate: they are two runs and the
    file keeps both.

    The seals of the records enter, so a run id changes when anything a record
    holds changes, its results included.

    Parameters
    ----------
    framework_digest : str
        The digest of the framework the run happened in.
    seals : iterable of str
        The seal of every record the run holds.  See :func:`record_seal`.
    provenance : dict
        The run's environment record, with string values.
    """
    return canonical_digest(b"run", framework_digest.encode("utf-8"),
                            "\0".join(sorted(seals)).encode("utf-8"),
                            _json(provenance))


def state_digest(*, result_digest: str, z, lam, history, snapshot, landscape=None,
                 moves=None, qd=None) -> str:
    """The whole state a survey ended in, hashed.

    A continuation reads all of this, so all of it enters.  Two surveys that
    agree here continue the same way, and a child record that started from this
    digest started from this state and no other.

    Parameters
    ----------
    result_digest : str
        The digest of the elites.  See :func:`result_digest`.
    z : iterable of float
        The residual of each elite, in the order of the sorted niches.
    lam : array of float, shape (n, 2)
        The chart coordinates of each elite, in the same order.  A place that
        is not known is NaN, which enters by its bits.
    history : numpy.ndarray
        The history rows.  A NaN enters by its bits, so the digest repeats.
    snapshot : mapping or None
        What a continuation needs beside the archive, or None for an engine
        that keeps no random state.  The keys are ``engine``, ``host_rng`` (the
        host generator state as JSON with sorted keys), ``device_rng`` (the
        per-walker states, or None), ``keys`` (the parent list, in its order),
        ``variations``, ``cp_new``, ``cp_gain`` and ``gain``.  An optional key
        ``moves_total`` holds the cumulative move tally.  When it is absent
        or None, it does not enter.
    landscape : numpy.ndarray, optional
        The landscape row of each checkpoint.  A NaN enters by its bits.
        Usually there is one row per history row.  A record that continues a
        record with no landscape holds fewer rows, for its own checkpoints
        only.
    moves : numpy.ndarray, optional
        The move tally of each checkpoint, one block per landscape row.
    qd : numpy.ndarray, optional
        The sum, the count and the running minimum of the elite
        log-likelihoods at each checkpoint, one ``(S, N, m)`` row per
        checkpoint.  See :mod:`hifuku.halt`.  It enters only when given.

    Give ``landscape`` and ``moves`` together, or give neither.  A record of
    schema 11 gives neither, and a record of schema 12 or earlier gives no
    ``qd``.  Each part that is not given does not enter the digest.

    Raises
    ------
    ValueError
        Only one of ``landscape`` and ``moves`` is given.
    """
    if (landscape is None) != (moves is None):
        raise ValueError(
            "a state digest covers the landscape and the move tally together, "
            "or neither; one of them was given without the other")
    parts = [b"state", result_digest.encode("utf-8"), *_array(z, "<f8"),
             b"lam", *_array(np.asarray(lam, dtype=np.float64).reshape(-1, 2), "<f8"),
             *_array(history, "<f8")]
    if landscape is not None:
        parts += [b"landscape", *_array(landscape, "<f8"),
                  b"moves", *_array(moves, "<i8")]
    if qd is not None:
        parts += [b"qd", *_array(qd, "<f8")]
    if snapshot is None:
        parts.append(b"no snapshot")
    else:
        device = snapshot["device_rng"]
        parts += [b"snapshot", str(snapshot["engine"]).encode("utf-8"),
                  str(snapshot["host_rng"]).encode("utf-8"),
                  *(_array(device, "<u8") if device is not None
                    else [b"no device state"]),
                  *_array(snapshot["keys"], "<i8"),
                  str(int(snapshot["variations"])).encode("utf-8"),
                  *_array(np.asarray(snapshot["cp_new"], dtype=np.int64),
                          "<i8"),
                  *_array(snapshot["cp_gain"], "<f8"),
                  _f8([snapshot["gain"]])]
        if snapshot.get("moves_total") is not None:
            parts += [b"moves_total",
                      *_array(snapshot["moves_total"], "<i8")]
    return canonical_digest(*parts)


def inputs_digest(*, task_digest: str, params: dict, gpu_params: dict,
                  engine: str, start_state: str) -> str:
    """What an engine was given for one survey, hashed.

    Parameters
    ----------
    task_digest : str
        The question.  See :func:`task_digest`.  It names the parent.
    params : dict
        Every archive parameter the engine executed with, after the engine
        settled the niche side and its shape.  This includes the budget of
        this survey, which is not the total of a chain.
    gpu_params : dict
        The device parameters the engine executed with, empty on the host.
    engine : str
        The name of the engine.
    start_state : str
        The :func:`state_digest` of the state the engine resumed, or empty when
        it seeded.  The engine reports this, not the caller.
    """
    return canonical_digest(b"inputs", task_digest.encode("utf-8"),
                            _json(params), _json(gpu_params),
                            engine.encode("utf-8"),
                            start_state.encode("utf-8"))


def record_seal(*, parent_seal: str, inputs_digest: str, state_digest: str,
                facts: dict) -> str:
    """One link of a chain: the parent's seal, the inputs, the end state, and
    what the record states about itself.

    A record that started from nothing has an empty parent seal.  A child
    names the seal of its parent, so a change to any record upstream changes
    the seal the child names, and the child no longer matches it.

    ``facts`` holds every value the record states that is not in the inputs or
    the end state: the budget, the seed and the shape as the index shows them,
    the halt, the grid, the precision, the device, and the times.  They enter
    as JSON with sorted keys.
    """
    return canonical_digest(b"seal", parent_seal.encode("utf-8"),
                            inputs_digest.encode("utf-8"),
                            state_digest.encode("utf-8"), _json(facts))
