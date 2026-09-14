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

There are five.  :func:`framework_digest` says whether two surveys share a
coordinate system, :func:`task_digest` says whether two surveys asked the same
question, :func:`result_digest` says whether they got the same answer,
:func:`run_digest` identifies one run, and :func:`cloud_digest` says which
points an embedding was built over.
"""
from __future__ import annotations

import hashlib
import json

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


def framework_digest(*, taxa, alignments, charts, model, metric_w) -> str:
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
        Topology weight of the tree metric.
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
    return canonical_digest(*parts)


#: What the parent field holds for an illumination that started from nothing.
AB_INITIO = "ab initio"


def task_digest(*, framework_digest: str, anchors, gene, model, metric_w,
                params, parent: str = AB_INITIO,
                parent_result: str = "") -> str:
    """One gene on one chart, under one set of run parameters, hashed.

    The framework digest is the first part, so a task means nothing outside the
    framework it was made in and two tasks from different frameworks can never
    collide.

    Of the archive parameters, only those marked ``digested`` enter.  The three
    that are not are the ones the backends set for themselves: a host run and a
    device run of one batch ask one question, and recording the machine here
    would make that pair look like two questions.  The parameters that decide
    what a survey is looking for, the niche size and origin among them, all
    enter.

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
    parent : str
        The run that holds the illumination this one continues, or
        ``AB_INITIO`` when it starts from nothing.
    parent_result : str
        The ``result_digest`` of that illumination, empty for ``AB_INITIO``.

        Both enter the hash, because continuing from a given archive is a
        different question than starting fresh, whatever the parameters say, and
        continuing from a different archive is a different question again.  They
        enter here and not in :func:`result_digest`, which stays a hash of what
        a survey found: two illuminations that land on the same elites are the
        same finding however each of them got there, and that is what makes a
        duplicate recognizable.
    """
    from hifuku.params import digested_fields

    payload = {
        "anchors": [[label, sha] for label, sha in anchors],
        "gene": [gene[0], gene[1]],
        "model": model,
        "w": float(metric_w),
        "params": {name: getattr(params, name)
                   for name in digested_fields(type(params))},
    }
    # Left out when there is no parent, so that an ab initio task keeps the
    # digest it had before illuminations could be continued at all.
    if parent != AB_INITIO or parent_result:
        payload["parent"] = [parent, parent_result]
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


def run_digest(*, framework_digest: str, task_digests, provenance: dict) -> str:
    """What identifies one run: its framework, its work, and who ran it.

    Two runs of one batch on one host at different times differ, because the
    provenance carries the time.  That is deliberate: they are two runs and the
    file keeps both.

    Parameters
    ----------
    framework_digest : str
        The digest of the framework the run happened in.
    task_digests : iterable of str
        The digest of every task the run executed.
    provenance : dict
        The run's environment record, whose values must be JSON-serializable.
    """
    blob = json.dumps(provenance, sort_keys=True, separators=(",", ":"))
    return canonical_digest(b"run", framework_digest.encode("utf-8"),
                            "\0".join(sorted(task_digests)).encode("utf-8"),
                            blob.encode("utf-8"))
