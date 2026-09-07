"""Combining survey files that share a framework.

Work done at different times, on different machines, ends up in different files.
This puts it back together, and the framework digest is what says the pieces
belong together at all: two files whose frameworks disagree describe different
coordinates, and stacking them would produce a cloud whose points cannot be
compared.

Nothing is deduplicated.  Two runs of one gene are two answers to one question,
or two questions, and choosing between them is a research question rather than
something to automate away.  :func:`duplicate_report` sorts them into the three
cases and the reader decides.

The merged file copies the runs into itself.  A survey is read by people working
across institutions, on storage that moves, gets partially copied, gets restored
from a backup that missed a directory, and is handed to a colleague as one file
over a link that expires.  A file that is whole survives all of that; a file
that points at its neighbors survives none of it, and fails silently, producing
a missing key or a truncated cloud rather than an error a reader can act on.
Provenance that depends on the directory layout being intact is not provenance.

A merged file over a large pool runs to tens of gigabytes, since it holds one
tree per filled niche per gene per run.  That is the cost of the property and it
is the right trade: storage is cheap and a survey that cannot be trusted after
being moved is worthless.  ``link`` writes external links instead,
for a working set on one machine where the sources are known to stay put.  It is
opt-in and the merged file records that it was made that way, so a later reader
is not misled by a file that looks whole.
"""
from __future__ import annotations

import datetime
import os
from pathlib import Path

import h5py
import numpy as np

from hifuku.framework import Framework, explain_mismatch
from hifuku.survey_io import (
    _FIELD_TYPE, _INDEX_DTYPE, _SCHEMA_VERSION, _provenance, _s)


def check_frameworks(paths) -> Framework:
    """The one framework these files share, or a refusal that says why.

    Compares each file's framework against the first.  A difference stops the
    merge and reports what the two recorded environments disagree on, because a
    pair of hex strings is not something a reader can act on.
    """
    paths = [Path(p) for p in paths]
    if not paths:
        raise ValueError("no files were given to merge")
    with h5py.File(paths[0], "r") as f:
        first = Framework.read(f["framework"])
    for path in paths[1:]:
        with h5py.File(path, "r") as f:
            other = Framework.read(f["framework"])
        if other.digest() != first.digest():
            raise ValueError(
                f"{paths[0]} and {path} cannot be merged.\n"
                + explain_mismatch(first, other))
    return first


def duplicate_report(index) -> str:
    """What was surveyed more than once, sorted into the three cases.

    A gene surveyed twice falls into one of three readings, and the two digests
    decide which:

    ==============  ================  ====================================
    ``task_digest`` ``result_digest`` reading
    ==============  ================  ====================================
    same            same              a deterministic re-run
    same            different         one question, two answers
    different       any               different questions; both belong
    ==============  ================  ====================================

    The middle case is the one worth a researcher's attention, which is why this
    reports rather than resolves.  Each row carries the niche count, the best
    log-likelihood, the engine and the cost, so a reader can judge without
    opening a payload.
    """
    groups: dict = {}
    for row in index:
        groups.setdefault((int(row["chart"]), _s(row["gene"])), []).append(row)
    repeated = {key: rows for key, rows in groups.items() if len(rows) > 1}
    if not repeated:
        return "no gene was surveyed twice in this file"

    lines = []
    for (chart, gene), rows in sorted(repeated.items()):
        by_task: dict = {}
        for row in rows:
            by_task.setdefault(_s(row["task_digest"]), []).append(row)
        lines.append(f"chart {chart}, gene {gene}: "
                     f"{_plural(len(rows), 'survey')}")
        if len(by_task) > 1:
            lines.append(f"  different questions "
                         f"({_plural(len(by_task), 'task')}); both belong")
        for task, task_rows in sorted(by_task.items()):
            by_result: dict = {}
            for row in task_rows:
                by_result.setdefault(_s(row["result_digest"]), []).append(row)
            lines.append(f"  task {task[:12]}: "
                         f"{_plural(len(task_rows), 'survey')}, "
                         f"{_plural(len(by_result), 'distinct result')}")
            # A task can hold both readings at once: two runs that agree and a
            # third that does not.  Each is named where it applies, rather than
            # one verdict standing for the whole group.
            if len(by_result) > 1:
                lines.append("    same task, different result: "
                             "nondeterminism, or a different engine")
            for result, result_rows in sorted(by_result.items()):
                if len(result_rows) > 1:
                    lines.append(
                        f"    result {result[:12]}: same task, same result, "
                        "a deterministic re-run")
            lines.append(f"    {'run':<22} {'result':<14} {'n_filled':>8} "
                         f"{'best_logL':>12} {'cell':>7} {'device':>7} "
                         f"{'wall_seconds':>12}")
            ordered = sorted(task_rows,
                             key=lambda r: (_s(r["result_digest"]),
                                            -float(r["best_logL"])))
            for row in ordered:
                lines.append(
                    f"    {_s(row['label'])[:22]:<22} "
                    f"{_s(row['result_digest'])[:12]:<14} "
                    f"{int(row['n_filled']):>8} "
                    f"{float(row['best_logL']):>12.2f} "
                    f"{float(row['cell']):>7g} {_s(row['device']):>7} "
                    f"{float(row['wall_seconds']):>12.2f}")
    return "\n".join(lines)


def _plural(n: int, noun: str) -> str:
    """``n`` with its noun, made plural when it needs to be."""
    return f"{n} {noun}" if n == 1 else f"{n} {noun}s"


def _copy_named(src, dst, kind, path, seen, *, link=False, out_parent=None):
    """Copy every child of one group across, refusing a name that is taken.

    ``seen`` maps a name to the file it came from, so a collision names both.
    """
    if kind not in src:
        return
    for name in src[kind]:
        if name in seen:
            raise ValueError(
                f"{seen[name]} and {path} both hold a {kind[:-1]} named "
                f"{name!r}. A name that means two things is worse than a "
                "refusal: rename one of them and merge again")
        seen[name] = path
        if link:
            dst[name] = h5py.ExternalLink(
                os.path.relpath(path, out_parent), f"/{kind}/{name}")
        else:
            src.copy(src[f"{kind}/{name}"], dst, name=name)


def merge(paths, out, *, link: bool = False, label: str | None = None) -> None:
    """Combine survey files that share a framework into one.

    Parameters
    ----------
    paths : iterable of path
        The files to merge.  Their frameworks must agree.
    out : path
        The file to write.
    link : bool, optional
        Write external links to the runs instead of copying them.  The result
        is not self-contained: it reads only while every source stays where it
        is.  The merged file records that it was made this way.
    label : str, optional
        A description for the merged file.
    """
    paths = [Path(p) for p in paths]
    out = Path(out)
    framework = check_frameworks(paths)

    with h5py.File(out, "w") as dst:
        dst.attrs["schema_version"] = _SCHEMA_VERSION
        dst.attrs["field_type"] = _FIELD_TYPE
        dst.attrs["metric"] = "normalized_branch_score"
        dst.attrs["self_contained"] = not link
        dst.attrs["created"] = datetime.datetime.now(
            datetime.timezone.utc).isoformat()
        dst.attrs["description"] = label or ""

        prov = dst.create_group("provenance")
        for key, value in _provenance("cpu", None).items():
            prov.attrs[key] = value
        prov.attrs["merged_from"] = np.array([str(p) for p in paths],
                                             dtype=object)

        framework.write(dst.create_group("framework"))
        runs = dst.create_group("runs")
        clouds = dst.create_group("clouds")
        ordinations = dst.create_group("ordinations")

        seen_runs: dict = {}
        seen_clouds: dict = {}
        seen_ordinations: dict = {}
        rows = []
        for path in paths:
            with h5py.File(path, "r") as src:
                _copy_named(src, runs, "runs", path, seen_runs, link=link,
                            out_parent=out.parent)
                # A cloud and an embedding are small next to a run, so they are
                # copied whether or not the runs were linked: the point of
                # linking is to not duplicate the trees.
                _copy_named(src, clouds, "clouds", path, seen_clouds)
                for name in src.get("ordinations", {}):
                    stored = src[f"ordinations/{name}"]
                    o_label = _s(stored.attrs["label"])
                    if o_label in seen_ordinations:
                        raise ValueError(
                            f"{seen_ordinations[o_label]} and {path} both hold "
                            f"an ordination named {o_label!r}. A name that "
                            "means two things is worse than a refusal: rename "
                            "one of them and merge again")
                    seen_ordinations[o_label] = path
                    src.copy(stored, ordinations,
                             name=str(len(seen_ordinations) - 1))
                if "index" in src:
                    rows.append(src["index"][()])

        # The index comes from the sources rather than from the copied runs, so
        # a merge of many gigabytes never materializes an archive to describe
        # it.
        table = (np.concatenate(rows) if rows
                 else np.empty(0, dtype=_INDEX_DTYPE))
        dst.create_dataset("index", data=table, dtype=_INDEX_DTYPE)
