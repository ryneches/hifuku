"""Seal a survey record, and check a seal against what the record holds.

A sealed record is one link of a chain.  Its seal joins four things: the seal
of the record it continues, the digest of its inputs, the digest of the state
it ended in, and every other value the record states about itself (see
:func:`record_facts`).  The inputs include the digest of the state the engine
started from, which the engine reports.  A continuation names the seal of its
parent, so the start of every record is fixed by a hash of the record before
it, back to a record that started from nothing.

Every digest here is recomputed from what the record holds, never read from
it.  A record whose stored digests do not match what it holds has been changed
since it was sealed, or was never sealed by this library.  A seal shows that.
A seal does not show that the end state follows from the inputs.  A replay of
the survey shows that.  See :mod:`hifuku.replay`.
"""
from __future__ import annotations

import dataclasses
import json

import numpy as np

from hifuku.digest import (AB_INITIO, inputs_digest, record_seal,
                           result_digest, state_digest, task_digest)
from hifuku.params import AUTO, DIGESTED_FIELDS, ArchiveParams


class ProvenanceError(ValueError):
    """A record or a run does not match its own digests."""


def plain(value):
    """A value made of JSON types only.

    A parameter set holds numpy scalars when an engine computed a value, and
    JSON refuses a numpy integer.  A float keeps its value exactly.
    """
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def params_dict(params) -> dict:
    """Every field of a parameter set, as plain values."""
    if params is None:
        return {}
    return plain(dataclasses.asdict(params))


def archive_digest(archive) -> str:
    """The result digest of an archive: its niches, trees and log-likelihoods."""
    keys = sorted(archive.keys)
    return result_digest(niche_ij=keys,
                         newicks=[archive.newick_at(k) for k in keys],
                         logL=[archive.elites[k].logL for k in keys])


def snapshot_parts(snapshot):
    """The parts of a snapshot that the state digest reads, or None.

    The host generator state is JSON with sorted keys, which is how the file
    stores it, so a snapshot and the same snapshot read back give one digest.
    """
    if snapshot is None:
        return None
    device = snapshot.rng.get("device")
    moves_total = getattr(snapshot, "moves_total", None)
    return {
        "moves_total": None if moves_total is None else np.asarray(
            moves_total, dtype=np.int64),
        "engine": str(snapshot.rng.get("engine", "")),
        "host_rng": json.dumps(snapshot.rng.get("host", {}), sort_keys=True),
        "device_rng": None if device is None else np.asarray(device),
        "keys": np.asarray(snapshot.keys),
        "variations": int(snapshot.variations),
        "cp_new": tuple(int(v) for v in snapshot.cp_new),
        "cp_gain": tuple(float(v) for v in snapshot.cp_gain),
        "gain": float(getattr(snapshot, "gain", 0.0)),
    }


def archive_state(archive, history, snapshot, landscape=None,
                  moves=None, qd=None) -> str:
    """The state digest of an archive (with each elite's residual and chart
    coordinates), its history, its snapshot, its landscape, its move tally
    and its QD-score rows.

    A record of schema 11 gives no landscape and no tally, and a record of
    schema 12 or earlier gives no QD-score rows.  Each part that is not given
    does not enter, so the digest is the one the record was sealed with.
    """
    keys = sorted(archive.keys)
    unknown = (np.nan, np.nan)
    return state_digest(
        result_digest=archive_digest(archive),
        z=np.asarray([archive.elites[k].z for k in keys], dtype=np.float64),
        lam=np.asarray([archive.elites[k].lam or unknown for k in keys],
                       dtype=np.float64).reshape(-1, 2),
        history=np.asarray(history, dtype=np.float64),
        snapshot=snapshot_parts(snapshot),
        landscape=None if landscape is None else np.asarray(
            landscape, dtype=np.float64),
        moves=None if moves is None else np.asarray(moves, dtype=np.int64),
        qd=None if qd is None else np.asarray(qd, dtype=np.float64))


def record_state(record) -> str:
    """The state digest of what a record holds."""
    return archive_state(record.archive, record.history, record.snapshot,
                         landscape=record.landscape, moves=record.moves,
                         qd=getattr(record, "qd", None))


def record_task_digest(record, framework, framework_digest=None) -> str:
    """The task digest that the record's framework, gene and asked parameters give.

    See :meth:`~hifuku.params.ArchiveParams.from_record`.
    """
    chart = framework.charts[record.chart]
    return task_digest(
        framework_digest=framework_digest or framework.digest(),
        anchors=[(a, framework.alignment(a).alignment_sha256)
                 for a in chart.anchors],
        gene=(record.gene, framework.alignment(record.gene).alignment_sha256),
        model=framework.model, metric_w=framework.metric_w,
        metric=framework.metric, quartet=framework.quartet_digest_parts(),
        params=ArchiveParams.from_record(record.task_params),
        digested=DIGESTED_FIELDS,
        parent=record.parent, parent_seal=record.parent_seal)


def _lineage_problems(record) -> list:
    """Problems with where the record says it started."""
    fresh = (record.parent == AB_INITIO, record.parent_seal == "",
             record.start_state == "")
    if all(fresh) or not any(fresh):
        return []
    return [f"the record says its parent is {record.parent!r} with seal "
            f"{record.parent_seal[:12]!r}, and the engine started from state "
            f"{record.start_state[:12]!r}.  An ab initio record has no parent, "
            f"no parent seal and no start state, and a continuation has all "
            f"three"]


def _params_problems(record) -> list:
    """Asked parameters that the engine did not execute.

    The names compared are :data:`~hifuku.params.DIGESTED_FIELDS`.
    """
    out = []
    for name in DIGESTED_FIELDS:
        asked = record.task_params.get(name)
        ran = record.params.get(name)
        if name == "cell" and asked == AUTO and isinstance(ran, (int, float)):
            continue
        if asked != ran:
            out.append(f"the task asked for {name}={asked!r} and the engine "
                       f"executed {name}={ran!r}")
    return out


def record_facts(record) -> dict:
    """Every value the record states that the inputs and the end state do not hold.

    These are what the index shows and what a reader compares records on, so
    each one is sealed.  A change to any of them changes the seal.

    ``checkpoint_seconds`` enters only when the record holds it.  A record
    from a file written before records held it keeps the seal it had.
    """
    facts = {
        "gene": record.gene, "chart": int(record.chart),
        "model": record.model, "device": record.device,
        "n_iters": int(record.n_iters), "seed": int(record.seed),
        "n_walkers": int(record.n_walkers),
        "checkpoint_every": int(record.checkpoint_every),
        "halted": bool(record.halted),
        "halt_iter": int(record.halt_iter),
        "cell": float(record.archive.cell),
        "origin": float(record.archive.origin),
        "capacity": int(getattr(record.archive, "capacity", 0)),
        "n_dropped": int(getattr(record.archive, "n_dropped", 0)),
        "precision": dict(record.precision),
        "wall_seconds": float(record.wall_seconds),
        "cpu_seconds": float(record.cpu_seconds),
        "device_seconds": float(record.device_seconds),
    }
    if record.checkpoint_seconds is not None:
        facts["checkpoint_seconds"] = [float(v)
                                       for v in record.checkpoint_seconds]
    # Only a quartet survey states its sample, so a branch-score record keeps
    # the seal it had before the quartet metric.
    quartet_n = int(getattr(record, "quartet_n", 0) or 0)
    if quartet_n:
        facts["quartet_n"] = quartet_n
    return plain(facts)


def _stated_problems(record) -> list:
    """Stated values that the executed parameters contradict."""
    out = []
    for name in ("n_iters", "seed", "n_walkers", "checkpoint_every"):
        if int(getattr(record, name)) != record.params.get(name):
            out.append(f"the record states {name}={getattr(record, name)!r} "
                       f"and the engine executed "
                       f"{name}={record.params.get(name)!r}")
    if float(record.archive.cell) != record.params.get("cell"):
        out.append(f"the archive has cell {float(record.archive.cell)!r} and "
                   f"the engine executed cell={record.params.get('cell')!r}")
    return out


def _inputs_of(record, task) -> str:
    return inputs_digest(task_digest=task, params=record.params,
                         gpu_params=record.gpu_params, engine=record.engine,
                         start_state=record.start_state)


def _seal_of(record, task, state) -> str:
    return record_seal(parent_seal=record.parent_seal,
                       inputs_digest=_inputs_of(record, task),
                       state_digest=state, facts=record_facts(record))


def seal_record(record, framework, framework_digest=None) -> str:
    """Compute every digest of a record from what it holds, and seal it.

    Raises
    ------
    ProvenanceError
        The record does not say consistently where it started, its parameters
        are not the ones its task asked for, or its task digest is not the one
        its framework, gene and asked parameters give.
    """
    problems = (_lineage_problems(record) + _params_problems(record)
                + _stated_problems(record))
    task = record_task_digest(record, framework, framework_digest)
    if record.task_digest != task:
        problems.append(
            f"the record names task {record.task_digest[:12]!r}, and its "
            f"framework, gene, asked parameters and parent give {task[:12]!r}")
    if problems:
        raise ProvenanceError(
            f"the record of {record.gene!r} on chart {record.chart} cannot be "
            "sealed: " + "; ".join(problems))
    record.result_digest = archive_digest(record.archive)
    record.state_digest = record_state(record)
    record.seal = _seal_of(record, task, record.state_digest)
    return record.seal


def record_problems(record, framework, framework_digest=None) -> list:
    """Every way a record fails to match its own seal.

    Returns
    -------
    list of str
        Empty when the seal holds.  A record with no seal gives one problem,
        which says so.
    """
    where = f"the record of {record.gene!r} on chart {record.chart}"
    if not record.seal:
        return [f"{where} is not sealed, so nothing it claims is bound to "
                f"anything"]
    problems = (_lineage_problems(record) + _params_problems(record)
                + _stated_problems(record))
    try:
        task = record_task_digest(record, framework, framework_digest)
    except (TypeError, ValueError) as exc:
        return [f"{where}: its asked parameters are not a parameter set: "
                f"{exc}"] + [f"{where}: {p}" for p in problems]
    if record.task_digest != task:
        problems.append(f"its task digest does not match its framework, gene, "
                        f"asked parameters and parent")
    result = archive_digest(record.archive)
    if record.result_digest != result:
        problems.append("its result digest does not match its elites")
    try:
        state = record_state(record)
    except ValueError as exc:
        return [f"{where}: {exc}"] + [f"{where}: {p}" for p in problems]
    if record.state_digest != state:
        problems.append("its state digest does not match its end state")
    if record.seal != _seal_of(record, task, state):
        problems.append("its seal does not match its parent, its inputs, its "
                        "end state and what it states")
    return [f"{where}: {p}" for p in problems]
