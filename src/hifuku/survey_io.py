"""Read and write elite-archive survey files (HDF5) and their container.

A survey file holds one framework and the work done inside it.  The framework is
the coordinate system: the taxon namespace, the alignments with their trees, and
the charts.  A run is one batch of work, with the provenance of the process that
produced it, and a file holds any number of runs.

The file is filled in over time rather than written once.  It may hold a
framework and no runs, which is a coordinate system nobody has surveyed in yet
rather than a damaged file, and a run is appended in place without rewriting
what is already there.  That is what lets one framework be built once, copied to
several machines, surveyed on each, and merged back.

Every run is kept.  Two runs of one gene are two answers to one question, or two
questions, and :meth:`Survey.index` is the table that tells them apart.  Nothing
here chooses between them, because that choice is a research question.
"""
from __future__ import annotations

import datetime
import getpass
import platform
import socket
import subprocess
import sys
import json
from dataclasses import dataclass, field
from pathlib import Path

import h5py
import numpy as np
import polars as pl

from hifuku.batch import SurveyTask
from hifuku.constants import CLOUD_LABEL_MAX_CHARS, TREE_COMPRESSION_LEVEL
from hifuku.digest import AB_INITIO, cloud_digest, result_digest, run_digest
from hifuku.provenance import as_str as _s
from hifuku.provenance import git_sha as _git_sha
from hifuku.framework import (
    Framework, _sha256, check_label, explain_mismatch)

#: The version :meth:`Survey.save` writes and the only version
#: :meth:`Survey.load` reads.  Each record also states its own version,
#: because appending a run stamps the file and leaves the records it already
#: held as they were.  A file stamped 17 can therefore hold an earlier record,
#: and that record is refused as well.
#:
#: A record of version 17 holds its landscape, its move tally, the seconds of
#: each checkpoint, its QD-score rows, its parameters, its digests and its
#: seal.  Its device niches bin against the origin, and under the QD-score
#: rule it halts only when the growth exponent is at or below ``qd_tau`` at a
#: checkpoint and at its half checkpoint.  It states whether the survey halted
#: as ``halted`` and asks for a halt with the parameter ``halt``.  Version 15
#: named these ``converged`` and ``converge``.  Each elite has its chart
#: coordinates, ``lam``, where placement put it within its niche, and its seal
#: covers them; version 16 had none.  A record of a quartet survey also holds
#: ``quartet_n``, the size of the quartet sample that placed its gene, and its
#: seal covers it.  A branch-score record does not hold it, so the attribute
#: needs no new version: a record without it reads as zero, and a quartet
#: record without it fails the check on load.
_SCHEMA_VERSION = 17

#: The last commit of hifuku that reads each earlier version, as
#: ``(first version, last version, commit)``.  A refusal names the commit, so
#: an earlier file stays readable by a checkout.
_LAST_COMMIT_FOR_EARLIER_VERSIONS = (
    (6, 14, "08b855182747c2f49ebfedcafec2506851bdf78f"),
    (15, 15, "f2eb532eb71952eacd560d54f12e13d30a4497e5"),
    (16, 16, "731c50c9c2baeb36de580d18595e329d59ad7b54"),
)
_FIELD_TYPE = "survey"
_STR_DTYPE = h5py.string_dtype(encoding="utf-8")

#: One row per survey across every run.  A researcher reads this in one call and
#: sorts or filters it without opening a payload, which is what makes two runs of
#: one gene easy to see and to tell apart.
#:
#: The columns, in order, with the type each carries in a dataframe.  One
#: declaration serves both forms the index takes: the dataframe a caller reads
#: and the compound dataset the file stores.  The two cannot drift apart,
#: because :data:`_INDEX_DTYPE` is derived from this rather than written beside
#: it.
_INDEX_SCHEMA = {
    "run": pl.Utf8,
    "label": pl.Utf8,
    "chart": pl.Int32,
    "chart_label": pl.Utf8,
    "gene": pl.Utf8,
    "task_digest": pl.Utf8,
    "result_digest": pl.Utf8,
    "seal": pl.Utf8,
    "parent": pl.Utf8,
    "n_filled": pl.Int64,
    "best_logL": pl.Float64,
    "halted": pl.Boolean,
    "halt_iter": pl.Int64,
    "n_iters": pl.Int64,
    "seed": pl.Int64,
    "n_walkers": pl.Int64,
    "checkpoint_every": pl.Int64,
    "capacity": pl.Int64,
    "n_dropped": pl.Int64,
    "cell": pl.Float64,
    "origin": pl.Float64,
    "device": pl.Utf8,
    "wall_seconds": pl.Float64,
}

#: How a dataframe column is stored in the file.  Text becomes a variable-length
#: string so that a label of any length fits, and a digest becomes fixed-width
#: bytes because every one of them is 64 characters.
def _is_digest(name: str) -> bool:
    """True for an index column that holds a 64-character digest."""
    return name.endswith("_digest") or name == "seal"


_H5_OF_POLARS = {
    pl.Utf8: _STR_DTYPE,
    pl.Int32: "<i4",
    pl.Int64: "<i8",
    pl.Float64: "<f8",
    pl.Boolean: "?",
}

_INDEX_DTYPE = np.dtype([
    (name, "S64" if _is_digest(name) else _H5_OF_POLARS[kind])
    for name, kind in _INDEX_SCHEMA.items()
])



def _git_dirty() -> str:
    """``"true"`` when a tracked file differs from the commit, else ``"false"``.

    ``git_sha`` names a commit, and code that differs from it did the work.
    ``"unknown"`` when this is not a git checkout.
    """
    try:
        out = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            capture_output=True, text=True, cwd=Path(__file__).parent)
        if out.returncode != 0:
            return "unknown"
        return "true" if out.stdout.strip() else "false"
    except Exception:
        return "unknown"


def _entry_point() -> tuple:
    """The script that started this process, and the SHA-256 of its text.

    A script outside the package, and outside version control, can decide
    what a run does.  Its digest records which text it was.  The digest is
    empty when the entry point is not a file.
    """
    entry = sys.argv[0] if sys.argv else ""
    try:
        return entry, _sha256(entry) if Path(entry).is_file() else ""
    except OSError:
        return entry, ""


def _provenance(device: str, author: str | None) -> dict:
    """Run-environment metadata for the ``/provenance`` group."""
    try:
        from hifuku._version import __version__ as hv
    except Exception:
        hv = "unknown"
    import numba
    entry, entry_sha = _entry_point()
    cuda_version = "cpu"
    # A WebGPU run names the adapter that did the work, and no CUDA device.
    extra = {}
    if device == "wgsl":
        cuda_version = "none"
        try:
            import wgpu
            from hifuku.wgsl.device import adapter_summary
            extra["wgsl_adapter"] = f"{adapter_summary()}; wgpu {wgpu.__version__}"
        except Exception:
            extra["wgsl_adapter"] = "unknown"
    elif device != "cpu":
        try:
            from numba import cuda
            ctx = cuda.current_context()
            name = ctx.device.name
            name = name.decode() if isinstance(name, bytes) else str(name)
            cuda_version = f"{cuda.runtime.get_version()} ({name})"
        except Exception:
            cuda_version = "unknown"
    return {
        "author": author or getpass.getuser(),
        "hostname": socket.gethostname(),
        "os": platform.platform(),
        "python_version": platform.python_version(),
        "numba_version": numba.__version__,
        "cuda_version": cuda_version,
        "hifuku_version": hv,
        "git_sha": _git_sha(),
        "git_dirty": _git_dirty(),
        "entry_point": entry,
        "entry_sha256": entry_sha,
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "argv": " ".join(sys.argv),
        **extra,
    }


def _resolve_backend(device, gpu_params=None):
    """Map a device name to its backend.

    ``"cuda"`` and ``"gpu"`` select the CUDA backend; ``"wgsl"`` selects the
    WebGPU backend, which needs the extra ``hifuku[wgsl]``; ``"cpu"`` selects
    the host backend.  An unknown name raises, so a typo never falls through to
    the host engine without notice.  A device parameter on a host run raises for
    the same reason: a setting that does nothing is worse than an error.
    """
    from hifuku.params import GpuParams
    if device in ("cuda", "gpu"):
        from hifuku.gpu_backend import CudaBackend
        return CudaBackend(GpuParams.resolve(gpu_params or {}))
    if device == "wgsl":
        from hifuku.wgsl.backend import WgslBackend
        return WgslBackend(GpuParams.resolve(gpu_params or {}))
    if device == "cpu":
        from hifuku.cpu_backend import CpuBackend
        if gpu_params:
            raise ValueError(
                f"gpu_params {sorted(gpu_params)} were given for a cpu run; "
                "they would have no effect")
        return CpuBackend()
    raise ValueError(f"unknown device {device!r}; use 'cuda'/'gpu', 'wgsl' or 'cpu'")


@dataclass(frozen=True)
class BrokenLink:
    """One illumination whose ancestry no longer holds.

    ``reason`` is ``"changed"`` when the parent's seal or end state is not the
    one this recorded, ``"missing"`` when the parent is not in the file,
    ``"unsealed"`` when this illumination has no seal, and ``"ancestor"`` when
    this illumination's own link is sound but something above it is not.  See
    :meth:`Survey.check_lineage`.
    """

    run: str
    chart: int
    gene: str
    reason: str
    parent: str


@dataclass
class CloudPoint:
    """One elite tree in the survey cloud, with its provenance.

    ``run_id`` is part of the provenance because one gene may have been surveyed
    by more than one run, and the niche alone does not say which tree this is.
    """

    tree: object                    # HifukuTree (materialized)
    gene: str
    chart: int
    key: tuple
    logL: float
    z: float
    run_id: str = ""


@dataclass(frozen=True)
class Cloud:
    """A named set of runs, and the points they hold.

    Once one file holds two runs of a gene, "the cloud" names nothing: a point
    is a gene, a chart and a niche, and two runs supply that identity with
    different trees.  A cloud fixes which runs are meant, so an embedding built
    over it keeps describing the same points after the file grows.

    Attributes
    ----------
    label : str
        A name, unique within a survey, which also names the group in the file.
    run_ids : tuple of str
        The runs this cloud spans.
    identity : tuple of tuple
        ``(run_id, gene, chart, i, j)`` for every point, in cloud order.  The
        run is part of the identity because two runs of one gene fill the same
        niches, and without it a cloud would carry the same digest as one that
        dropped a duplicate.
    cloud_digest : str
        Over the runs and the point identities: which points are here.
    content_digest : str
        Over the result digest of every survey the cloud spans: what is in them.
        Kept apart from ``cloud_digest`` so that a reader of a refusal can tell
        a cloud that lost a run from one whose trees moved.
    created : str
        UTC timestamp.
    """

    label: str
    run_ids: tuple
    identity: tuple
    cloud_digest: str
    content_digest: str
    created: str

    @property
    def n_points(self) -> int:
        return len(self.identity)


@dataclass(frozen=True)
class Ordination:
    """One stored embedding of a cloud, with its provenance.

    ``X[i]`` belongs to ``survey.points(cloud)[i]``.  That correspondence is by
    position alone, so the record names the cloud it was built over and carries
    that cloud's digests.  :meth:`Survey.ordination_matrix` checks them, which
    turns a survey whose runs have moved into a raised error rather than a
    figure with the labels shuffled.

    The check is at the point of use rather than at load.  A file whose runs
    were split off elsewhere still opens and still reports what it holds, so a
    reader can see what an old embedding covered.

    Attributes
    ----------
    label : str
        Name the caller gave this embedding, unique within a survey.
    method : str
        How it was produced, for example ``"tsne"`` or ``"mds"``.
    params : dict
        Whatever the method was given: a seed, a perplexity, and so on.
    X : numpy.ndarray
        ``(n, dim)`` coordinates.
    faithfulness : Faithfulness or None
        The score of this embedding, when one was measured.
    created : str
        UTC timestamp.
    n_points : int
        Rows of ``X``, and points in the cloud it came from.
    cloud : str
        The label of that cloud.
    cloud_digest, content_digest : str
        The cloud's digests as they stood when the embedding was made.
    """

    label: str
    method: str
    params: dict
    X: np.ndarray
    faithfulness: object
    created: str
    n_points: int
    cloud: str
    cloud_digest: str
    content_digest: str


@dataclass
class SurveyRecord:
    """One gene surveyed on one chart: the elite archive and its metadata.

    ``gene`` is the surveyed alignment's label, independent of the chart anchors:
    a gene may be surveyed on a chart it is not a vertex of.

    The two digests are what let a reader tell duplicates apart.  ``task_digest``
    says what was asked and ``result_digest`` says what came back, so two records
    of one gene fall into one of three cases: the same question and the same
    answer, which is a deterministic re-run; the same question and a different
    answer, which is nondeterminism or a different engine; or two questions,
    which both belong.

    ``cell`` and ``origin`` are read from the archive rather than stored beside
    it, so the record cannot disagree with the grid its niches are on.

    ``n_walkers`` and ``checkpoint_every`` are the shape the engine ran this
    gene at, which is not always the shape the batch named: an engine that sizes
    itself to the device gives a wide alignment fewer walkers than a narrow one,
    so two genes of one run may differ.  Neither is part of the task digest,
    because neither changes what the survey asked.  Zero means a file written
    before the shape was recorded.
    """

    gene: str
    archive: object                 # EliteArchive
    chart: int = 0
    task_digest: str = ""
    result_digest: str = ""
    history: np.ndarray = field(default_factory=lambda: np.zeros((0, 5)))
    #: One landscape row per history row.  See :mod:`hifuku.landscape`.  These
    #: rows match the last ``len(landscape)`` history rows.  A stored record
    #: holds them, and a record without them is not written.
    landscape: np.ndarray = None
    #: The move tally of each checkpoint, one block per landscape row.  See
    #: :attr:`hifuku.driver.ArchiveResult.moves`.  A stored record holds it.
    moves: np.ndarray = None
    #: The QD-score rows: one ``(S, N, m)`` row per checkpoint, float64.  See
    #: :attr:`hifuku.driver.ArchiveResult.qd`.  A stored record holds them.
    qd: np.ndarray = None
    #: The seconds each checkpoint of this record took.  See
    #: :attr:`hifuku.driver.ArchiveResult.checkpoint_seconds`.  This is a
    #: sealed fact and not part of the state, so a replay does not compare it.
    #: A stored record holds them.
    checkpoint_seconds: tuple = None
    halted: bool = False
    halt_iter: int = -1
    model: str = ""
    n_iters: int = 0
    seed: int = 0
    n_walkers: int = 0
    checkpoint_every: int = 0
    device: str = "cpu"
    #: Elapsed seconds this gene took.
    wall_seconds: float = 0.0
    #: Seconds this gene held a processor, user and system together.  Read
    #: against ``wall_seconds``: a gene that holds a processor for as long as it
    #: runs is held up by the host, and a gene whose processor time falls well
    #: below its elapsed time waits on something else.
    cpu_seconds: float = 0.0
    #: Seconds between the first and last device call.  Zero when the engine
    #: does not measure device time: the host engine, and the WebGPU engine,
    #: whose device work the host waits for, so that it is in ``wall_seconds``.
    #: ``engine`` says which.
    device_seconds: float = 0.0
    #: The run holding the illumination this one continues, or ``AB_INITIO``.
    #: It has no default.  A record says where it started, because a default
    #: here would let a record that continued another one say that it started
    #: from nothing.  Both this and ``parent_seal`` enter ``task_digest``, so a
    #: continued illumination is a different question from a fresh one and
    #: says which.
    parent: str = None
    #: The ``seal`` of the record this one continues, empty for ab initio.
    parent_seal: str = ""
    #: What a further run needs to carry this illumination on: the engine's
    #: random state and the driver's bookkeeping.  The archive it walks from is
    #: the record's own, so this holds only what the archive does not.  None
    #: when the illumination was not written with it.  See
    #: :class:`~hifuku.driver.RunSnapshot`.
    snapshot: object = None
    #: The precision of each stored quantity, by name: the narrowest float type
    #: in the arithmetic that produced it, storage included.  It is copied from
    #: the engine's ``Capabilities.precision``.  It is empty for a record from a
    #: file that did not record it, and a comparison refuses such a record.
    precision: dict = field(default_factory=dict)
    #: Every archive parameter as the batch asked for it, before an engine
    #: resolved anything.  The task digest is computed from these, so a reader
    #: can compute it again.
    task_params: dict = field(default_factory=dict)
    #: Every archive parameter the engine executed with, after it settled the
    #: niche side and its shape.  ``n_iters`` here is the budget of this
    #: record, not the total of a chain of records.
    params: dict = field(default_factory=dict)
    #: The device parameters the engine executed with, empty on the host.
    gpu_params: dict = field(default_factory=dict)
    #: The name of the engine that ran the survey.
    engine: str = ""
    #: The state digest of the snapshot the engine resumed, or empty when it
    #: seeded.  It comes from the engine.  See :func:`hifuku.seal.archive_state`.
    start_state: str = ""
    #: The state digest of the state the survey ended in.
    state_digest: str = ""
    #: The seal: the parent's seal, the inputs and the end state, hashed.
    #: Empty for a record that was never sealed.  See :mod:`hifuku.seal`.
    seal: str = ""
    #: N_g, the size of the quartet sample that placed the gene on the chart
    #: (:func:`~hifuku.anchor_triangle.quartet_sample_size`).  Zero for the
    #: branch score.  The seal covers it, and :meth:`Survey.load` computes it
    #: again and refuses a record whose value is different.
    quartet_n: int = 0
    #: The schema the record was written in.
    schema_version: int = _SCHEMA_VERSION

    def __post_init__(self):
        if self.parent is None:
            raise TypeError(
                f"the record of {self.gene!r} does not say where it started. "
                f"Give parent=AB_INITIO for a survey that seeded, or the run it "
                f"continues")

    @property
    def sealed(self) -> bool:
        """True when the record carries a seal.  See :mod:`hifuku.seal`."""
        return bool(self.seal)

    @property
    def cell(self) -> float:
        """Niche side of the grid this survey filled."""
        return float(self.archive.cell)

    @property
    def origin(self) -> float:
        """Grid origin of the archive this survey filled."""
        return float(self.archive.origin)

    @property
    def n_dropped(self) -> int:
        """Niches the archive had no room for.

        Read from the archive rather than stored beside it, on the same grounds
        as ``cell``: the record cannot then disagree with what it holds.
        """
        return int(getattr(self.archive, "n_dropped", 0))

    @property
    def capacity(self) -> int:
        """Niches the archive had room for, or zero if nobody recorded one."""
        return int(getattr(self.archive, "capacity", 0))

    @property
    def saturated(self) -> bool:
        """True when the archive filled and dropped what it could not hold."""
        return self.n_dropped > 0

    def stamp_result(self) -> str:
        """Record what this survey produced, and return the digest.

        Called once the archive is final.  Two runs of one task that landed on
        the same elites get one digest, which is what makes a true duplicate
        recognizable as such.
        """
        arch = self.archive
        keys = sorted(arch.keys)
        self.result_digest = result_digest(
            niche_ij=keys,
            newicks=[arch.newick_at(k) for k in keys],
            logL=[arch.elites[k].logL for k in keys])
        return self.result_digest


@dataclass
class Run:
    """One batch of work done inside one framework.

    A run carries the provenance of the process that produced it, including the
    digest of the framework it ran in, so that a run separated from its file
    still says which coordinate system it belongs to.

    ``run_id`` is a digest over the framework, the work and the provenance.  Two
    runs of one batch on one host at different times differ, because the
    provenance carries the time.  That is deliberate: they are two runs and the
    file keeps both.
    """

    label: str = ""
    surveys: list = field(default_factory=list)     # list[SurveyRecord]
    provenance: dict = field(default_factory=dict)
    timing: dict = field(default_factory=dict)
    run_id: str = ""

    def __post_init__(self):
        # Records are held in one canonical order, the order a file lists them
        # in, so that a run and the same run reloaded agree row for row.  The
        # order work happened to be executed in is not that order and is not
        # recorded anywhere.
        self.surveys = sorted(self.surveys, key=lambda r: (r.chart, r.gene))
        for record in self.surveys:
            if not record.result_digest:
                record.stamp_result()
        # A file stores each value as text, so the run id is computed over
        # text.  A value of another type would give an id that no reader can
        # compute again.
        self.provenance = {str(k): str(v) for k, v in self.provenance.items()}
        if not self.run_id:
            self.run_id = self.expected_id()

    def expected_id(self) -> str:
        """The run id that the framework, the seals and the provenance give."""
        return run_digest(framework_digest=self.framework_digest,
                          seals=[r.seal for r in self.surveys],
                          provenance=self.provenance)

    @property
    def framework_digest(self) -> str:
        """The framework this run happened in."""
        return str(self.provenance.get("framework_digest", ""))

    @property
    def group_name(self) -> str:
        """What this run is called in the file.

        The label makes ``h5ls`` readable and the digest makes two runs of one
        batch on one host distinct.
        """
        return f"{self.label or 'run'}-{self.run_id[:12]}"

    def record(self, gene: str, chart: int = 0) -> SurveyRecord:
        """The record for one gene on one chart of this run."""
        for r in self.surveys:
            if r.gene == gene and r.chart == chart:
                return r
        raise KeyError(
            f"this run holds no survey of {gene!r} on chart {chart}; it holds "
            f"{[(r.chart, r.gene) for r in self.surveys]}")


class Survey:
    """One framework and the work done inside it.

    Construct one directly, or with :meth:`run`.  A survey may hold no runs at
    all, which is a coordinate system nobody has surveyed in yet.

    ``save`` and ``load`` are a plain, predictable round trip, and
    :meth:`append_run` adds one run to a file already on disk without rewriting
    what is there.  None of the three holds resume or caching logic; that lives
    in the caller.
    """

    def __init__(self, framework, runs=None, *, label="", description="",
                 clouds=None, ordinations=None, provenance=None,
                 fidelity=None):
        self.framework = framework
        # Runs are held in one canonical order, the order a file lists them in,
        # so that a survey and the same survey reloaded agree row for row.  A
        # caller may build a survey in any order and gets the same table.
        self.runs = sorted(runs or [], key=lambda r: r.group_name)
        #: What this project is called.  Left unset, :meth:`save` takes the
        #: output file's stem, so a file is named after itself rather than
        #: carrying nothing.  A run that is given no label of its own falls
        #: back to this.
        self.label = label
        self.description = description
        #: The named run sets embeddings are built over.  A cloud is made when
        #: one is first asked for, so a survey nobody has embedded holds none.
        self.clouds = list(clouds or [])             # list[Cloud]
        self.ordinations = list(ordinations or [])   # list[Ordination]
        #: How this file itself came to be, as distinct from how a run did.
        self.provenance = dict(provenance or {})
        #: The chart fidelity of each record, keyed by ``(run_id, chart,
        #: gene)``.  The run id and not the group name, because the group name
        #: holds the label, which :meth:`save` can still set.  See
        #: :meth:`measure_fidelity`.  A measurement is derived from its record
        #: and is outside the seal, so a file that holds none is complete.
        self.fidelity = dict(fidelity or {})   # {(str, int, str): ChartFidelity}
        #: N_g of each quartet record as computed again from its inputs,
        #: keyed by ``(framework digest, chart, gene, cell)``.  The checks of
        #: :meth:`verify`, :meth:`save` and :meth:`append_run` read it, so each
        #: value is computed once for each survey object.
        self._quartet_sizes = {}

    # -- the framework, reached through the survey --------------------------

    @property
    def taxon_table(self):
        return self.framework.taxon_table

    @property
    def alignments(self) -> list:
        """The alignment pool, as :class:`~hifuku.framework.AlignmentInfo`."""
        return self.framework.alignments

    @property
    def charts(self) -> list:
        """The framework's charts, each an anchor triple and its triangle."""
        return self.framework.charts

    @property
    def metric_w(self) -> float:
        return self.framework.metric_w

    def alignment(self, label):
        """AlignmentInfo for a pool label."""
        return self.framework.alignment(label)

    # -- lineage ------------------------------------------------------------

    def check_lineage(self) -> list:
        """Every illumination whose ancestry no longer holds, and why.

        An illumination that continues another records the run it came from and
        the digest of what that run produced.  The digest is what the parent
        found, so a parent that has since been changed no longer matches what
        its child recorded, and the child is continuing from an archive that is
        not in the file any more.

        Four faults, told apart because they need different answers.  A link is
        ``"changed"`` when the parent is present and its seal or its end state
        is not the one the child started from, or ``"missing"`` when the parent
        is not in the file at all.  A continuation with no seal is
        ``"unsealed"``, because it names a parent and nothing binds it to one.
        Everything further down is ``"ancestor"``: its own link still matches,
        and it is untrustworthy because something above it is not.  That
        distinction is what sends a reader to where a problem started rather
        than to the whole chain at once.

        This compares the links only.  Whether each record still matches its
        own seal is :meth:`verify`.

        Returns
        -------
        list of BrokenLink
            Empty when the file's ancestry holds.  An illumination that began
            from nothing has no ancestry to check and never appears.
        """
        # Index every illumination by the run that holds it, so a parent can be
        # found without scanning.  A run holds one illumination per chart and
        # gene, which is what makes the parent link need no more than a run.
        by_run = {run.run_id: {(rec.chart, rec.gene): rec for rec in run.surveys}
                  for run in self.runs}
        label_of = {run.run_id: run.label for run in self.runs}

        def local_fault(rec):
            if not rec.sealed:
                return "unsealed"
            parent = by_run.get(rec.parent, {}).get((rec.chart, rec.gene))
            if parent is None:
                return "missing"
            if (parent.seal != rec.parent_seal
                    or parent.state_digest != rec.start_state):
                return "changed"
            return None

        continuations = [(run, rec) for run in self.runs for rec in run.surveys
                         if rec.parent != AB_INITIO]
        reasons = {}
        for run, rec in continuations:
            fault = local_fault(rec)
            if fault is not None:
                reasons[(run.run_id, rec.chart, rec.gene)] = fault
        # The runs are listed by name, which is not the order they were made
        # in, so a fault is carried down the chains until nothing changes.
        spreading = True
        while spreading:
            spreading = False
            for run, rec in continuations:
                here = (run.run_id, rec.chart, rec.gene)
                if here not in reasons and \
                        (rec.parent, rec.chart, rec.gene) in reasons:
                    reasons[here] = "ancestor"
                    spreading = True
        return [BrokenLink(run=run.label, chart=rec.chart, gene=rec.gene,
                           reason=reasons[(run.run_id, rec.chart, rec.gene)],
                           parent=label_of.get(rec.parent, rec.parent))
                for run, rec in continuations
                if (run.run_id, rec.chart, rec.gene) in reasons]

    def verify(self) -> list:
        """Every way this survey fails to match its own digests, as text.

        Each record is checked against its seal, each run against its id, and
        each link against its parent.  A record with no seal is listed, because
        nothing it claims is bound to anything.

        This shows that nothing changed after it was sealed, and which state
        each record started from.  It does not show that an end state follows
        from its inputs.  See :func:`hifuku.replay.replay_record` for that.

        For each record of a quartet survey, the method also computes N_g
        again from the gene, its tree, the anchors, the cell and the cap
        (:func:`_quartet_sample_problems`), and lists a record whose stored
        ``quartet_n`` is different.  This takes about 0.03 s for each chart
        and gene on the NVIDIA GB10.  The survey keeps each value, so a
        second check of the same survey object does not compute it again.

        Returns
        -------
        list of str
            Empty when every record is sealed and every digest holds.
        """
        problems = _digest_problems(self.runs, self.framework,
                                    self._quartet_sizes)
        problems += [f"run {b.run}: the record of {b.gene!r} on chart "
                     f"{b.chart} has a broken link to {b.parent}: {b.reason}"
                     for b in self.check_lineage() if b.reason != "unsealed"]
        return problems

    # -- the runs -----------------------------------------------------------

    def run_by_id(self, run_id: str):
        """The run with this id."""
        for run in self.runs:
            if run.run_id == run_id:
                return run
        raise KeyError(
            f"this survey holds no run {run_id!r}; it holds "
            f"{[r.run_id for r in self.runs]}")

    def run_by_label(self, label: str):
        """Return the run carrying this label.

        A label is set by whoever ran the batch, so two runs can carry the same
        one: two people working on two machines may pick the same word, and
        merging their files brings both into view.  A run id cannot collide,
        because it is a digest over the framework, the work and the provenance,
        so :meth:`run_by_id` is the way to name one of an ambiguous pair.

        Parameters
        ----------
        label : str
            A run label.

        Raises
        ------
        KeyError
            No run carries this label.
        ValueError
            More than one run carries it.  The message lists them by group
            name, which ends in the run id, so the call can be repeated with
            :meth:`run_by_id`.
        """
        found = [r for r in self.runs if r.label == label]
        if not found:
            raise KeyError(
                f"this survey holds no run labelled {label!r}; it holds "
                f"{[r.label for r in self.runs]}")
        if len(found) > 1:
            raise ValueError(
                f"{len(found)} runs are labelled {label!r}: "
                f"{[r.group_name for r in found]}; name one by its id")
        return found[0]

    def records(self) -> list:
        """Every ``(run, record)`` pair, in run order then survey order."""
        return [(run, rec) for run in self.runs for rec in run.surveys]

    @property
    def started(self) -> str:
        """When the earliest run began, or the empty string if none did."""
        stamps = [str(r.timing.get("started", "")) for r in self.runs]
        stamps = [s for s in stamps if s]
        return min(stamps) if stamps else ""

    @property
    def finished(self) -> str:
        """When the latest run ended, or the empty string if none did."""
        stamps = [str(r.timing.get("finished", "")) for r in self.runs]
        stamps = [s for s in stamps if s]
        return max(stamps) if stamps else ""

    @property
    def timing(self) -> dict:
        """What the runs cost together, keyed ``<step>/<clock>``.

        A file holding several runs adds their spans, because the runs happened
        one after another from the file's point of view even when they happened
        on different machines.  Read one run's own ``timing`` to compare
        machines.
        """
        total: dict = {}
        for run in self.runs:
            for key, value in run.timing.items():
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    total[key] = total.get(key, 0.0) + float(value)
        return total

    @property
    def wall_seconds(self) -> float:
        """Elapsed seconds the runs took, preparation included."""
        return float(self.timing.get("total/wall", 0.0))

    @property
    def cpu_seconds(self) -> float:
        """Processor seconds the runs held, user and system together.

        Read against :attr:`wall_seconds`.  A run holding a processor for as
        long as it ran is limited by the host.
        """
        return float(self.timing.get("total/cpu", 0.0))

    @property
    def device_seconds(self) -> float:
        """Seconds spent inside the device engine.  Zero when the engine does
        not measure device time: the host engine and the WebGPU engine."""
        return float(self.timing.get("total/device", 0.0))

    def variations_per_second(self) -> float:
        """Variations the surveys made for each elapsed second of surveying.

        This counts the surveying alone.  Building the charts is left out, so
        the rate compares one engine against another rather than one whole
        command against another.
        """
        records = [rec for _run, rec in self.records()]
        seconds = sum(rec.wall_seconds for rec in records)
        # A survey that halted made halt_iter variations.  One that ran to its
        # budget never set a halt, and made the whole budget.
        variations = sum(rec.halt_iter if rec.halt_iter > 0 else rec.n_iters
                         for rec in records)
        return (variations / seconds) if seconds > 0.0 else 0.0

    def timing_report(self) -> str:
        """The recorded steps as a table, longest first, for a person to read.

        The framework's steps are named apart from the runs', because building
        the charts is paid once and surveying is paid per batch.  Adding the two
        would hide that.
        """
        timing = {f"framework/{k}": v
                  for k, v in self.framework.timing.items()}
        timing.update(self.timing)
        steps = sorted(
            {k.rsplit("/", 1)[0] for k in timing if k.endswith("/wall")},
            key=lambda s: -float(timing.get(f"{s}/wall", 0.0)))
        if not steps:
            return "this survey carries no timing"
        width = max(len(s) for s in steps)
        lines = [f"{'step':>{width}}  {'wall s':>9} {'cpu s':>9} {'device s':>9}"]
        for step in steps:
            lines.append(
                f"{step:>{width}}  {timing.get(f'{step}/wall', 0.0):9.2f} "
                f"{timing.get(f'{step}/cpu', 0.0):9.2f} "
                f"{timing.get(f'{step}/device', 0.0):9.2f}")
        return "\n".join(lines)

    @property
    def n_taxa(self):
        return len(self.taxon_table)

    @classmethod
    def run(cls, batch, framework, *, device="gpu", backend=None,
            description="", monitor=False) -> "Survey":
        """Run every gene of ``batch`` in ``framework`` and return the Survey.

        This is :class:`SurveyRun` with the loop written out.  Call
        ``SurveyRun`` directly to watch a run, to skip finished work, or to send
        a task to another host.
        """
        run = SurveyRun.prepare(batch, framework, device=device,
                                backend=backend)
        for task in run.tasks:
            run.execute(task, monitor=monitor)
        return cls(framework=framework, runs=[run.finish()],
                   description=description)

    @property
    def metric(self):
        """The cloud-wide tree metric of this survey.

        Built from the NJ tree of every alignment in the pool, so analysis over
        the whole cloud uses one normalization.  This is the metric that the
        framework stores: a ``BranchScoreMetric`` with the framework's weight
        ``w``, or a ``QuartetMetric``.  A chart holds the same metric, so a
        reading under this one is a reading under the chart's.
        """
        return self.framework.tree_metric()

    def archive(self, gene, chart=0, run=None):
        """EliteArchive for a surveyed gene on a chart.

        ``run`` picks between two runs that both surveyed this gene.  Without
        it, a gene surveyed twice raises rather than returning whichever came
        first: choosing between two runs is the reader's question, and the error
        names both so it can be answered.
        """
        found = [(r, rec) for r, rec in self.records()
                 if rec.gene == gene and rec.chart == chart
                 and (run is None or r.run_id == run or r.label == run)]
        if not found:
            raise KeyError(
                f"no survey of {gene!r} on chart {chart}"
                + (f" in run {run!r}" if run is not None else ""))
        if len(found) > 1:
            raise ValueError(
                f"{len(found)} runs surveyed {gene!r} on chart {chart}: "
                f"{[r.group_name for r, _ in found]}; name one with run=")
        return found[0][1].archive

    def frame(self) -> pl.DataFrame:
        """Every elite niche across every run, one row each.

        Columns: ``run``, ``label``, ``gene``, ``chart``, ``chart_label``,
        ``i``, ``j``, ``lam1``, ``lam2``, ``logL`` and ``z``.  ``lam1`` and
        ``lam2`` are the elite's chart coordinates, where placement put it
        within its niche (``Elite.lam``), or the niche's center for an elite
        whose place is not known.  Where
        :meth:`index` has a row per survey, this has a row per niche, so it is
        the table to reach for when the question is about where the elites sit
        rather than about which surveys are here.

        The run is a column because two runs of one gene fill the same niches
        with different trees, and a table without it would stack them silently.

        Call ``.to_pandas()`` on the result for callers who want that form.
        """
        labels = self.framework.chart_labels
        rows = []
        for run, rec in self.records():
            arch = rec.archive
            for key in arch.keys:
                elite = arch.elites[key]
                lam1, lam2 = elite.lam or arch.niche_center(key)
                rows.append((run.run_id, run.label, rec.gene, rec.chart,
                             labels[rec.chart], key[0], key[1],
                             lam1, lam2, elite.logL, elite.z))
        return pl.DataFrame(rows, orient="row", schema={
            "run": pl.Utf8, "label": pl.Utf8, "gene": pl.Utf8,
            "chart": pl.Int32, "chart_label": pl.Utf8,
            "i": pl.Int64, "j": pl.Int64,
            "lam1": pl.Float64, "lam2": pl.Float64,
            "logL": pl.Float64, "z": pl.Float64,
        })

    def cloud(self, run_ids=None, *, label=None) -> Cloud:
        """The stored cloud spanning these runs, made and kept if there is none.

        Called bare it means every run in this survey as it stands.  It is a
        fetcher first and a factory second: a cloud spanning exactly this run
        set is returned rather than duplicated, so a notebook cell that reruns
        does not fill the file with copies of one cloud.

        There is no reserved label and no special case for "everything".  A
        cloud given no label is named after the runs it spans, so a reader sees
        which work an embedding covers without opening anything.

        Parameters
        ----------
        run_ids : iterable of str, optional
            The runs to span.  Defaults to every run in this survey.
        label : str, optional
            A name for a cloud that has to be created.  Ignored when one is
            already stored for this run set, since a stored cloud keeps the
            name it was given.
        """
        wanted = tuple(r.run_id for r in self.runs) if run_ids is None \
            else tuple(run_ids)
        for run_id in wanted:
            self.run_by_id(run_id)
        for stored in self.clouds:
            if set(stored.run_ids) == set(wanted):
                return stored

        identity = tuple(self._identities(wanted))
        digest = cloud_digest(run_ids=wanted, identities=identity)
        if label is not None:
            check_label(label, "cloud")
        else:
            label = self._derived_cloud_label(wanted, digest)
        cloud = Cloud(
            label=label, run_ids=wanted, identity=identity,
            cloud_digest=digest,
            content_digest=self._content_digest(wanted),
            created=datetime.datetime.now(datetime.timezone.utc).isoformat())
        if any(c.label == cloud.label for c in self.clouds):
            raise ValueError(
                f"this survey already holds a cloud labelled {cloud.label!r} "
                "spanning other runs; give this one a different label")
        self.clouds.append(cloud)
        return cloud

    def _derived_cloud_label(self, run_ids, digest: str) -> str:
        """Name a cloud after the runs it spans.

        Up to three run labels joined, and a count for the rest, so that a name
        stays short over a file holding many runs.  Run labels can themselves be
        long, and three of those joined reads as one long name rather than as
        three, so past ``CLOUD_LABEL_MAX_CHARS`` the count is what a person can
        use and the name becomes one.

        A name already taken by another cloud falls back to the digest, which
        cannot collide.
        """
        labels = [self.run_by_id(r).label or "run" for r in run_ids]
        name = "+".join(labels[:3])
        if len(labels) > 3:
            name += f"+{len(labels) - 3}more"
        if not name or len(name) > CLOUD_LABEL_MAX_CHARS:
            name = f"{len(labels)}-runs-{digest[:8]}"
        if any(c.label == name for c in self.clouds):
            return f"{name}-{digest[:12]}"
        return name

    def _records_of(self, run_ids) -> list:
        """Every ``(run, record)`` of the named runs, in cloud order."""
        wanted = set(run_ids)
        return [(run, rec) for run, rec in self.records()
                if run.run_id in wanted]

    def _identities(self, run_ids) -> list:
        """The ``(run, gene, chart, i, j)`` of every point of these runs."""
        return [(run.run_id, rec.gene, rec.chart, int(key[0]), int(key[1]))
                for run, rec in self._records_of(run_ids)
                for key in rec.archive.keys]

    def _content_digest(self, run_ids) -> str:
        """A digest over what the named runs found, rather than where."""
        from hifuku.digest import canonical_digest
        return canonical_digest(b"content", *sorted(
            rec.result_digest.encode("utf-8")
            for _run, rec in self._records_of(run_ids)))

    def points(self, cloud: "Cloud | None" = None) -> list:
        """The elite trees of a cloud, in the cloud's order.

        Returns a list of :class:`CloudPoint`.  An embedding's rows line up with
        this list and with nothing else.  Without a cloud, the whole survey is
        meant, which materializes the default cloud.

        The order comes from the cloud's own stored identity rather than from
        walking the runs again.  A cloud is written once and read back many
        times, and the two walks would have to agree on the order of the runs
        forever for the rows of an embedding to keep meaning what they meant.
        Reading the order the cloud recorded makes that agreement unnecessary.
        """
        cloud = cloud if cloud is not None else self.cloud()
        archives = {(run.run_id, rec.chart, rec.gene): rec.archive
                    for run, rec in self._records_of(cloud.run_ids)}
        pts = []
        for run_id, gene, chart, i, j in cloud.identity:
            try:
                arch = archives[(run_id, chart, gene)]
                elite = arch.elites[(i, j)]
            except KeyError:
                raise ValueError(
                    f"the cloud {cloud.label!r} names a point this survey does "
                    f"not hold: {gene!r} on chart {chart} at niche ({i}, {j}) "
                    f"of run {run_id[:12]}") from None
            pts.append(CloudPoint(tree=arch.tree_at((i, j)), gene=gene,
                                  chart=chart, key=(i, j), logL=elite.logL,
                                  z=elite.z, run_id=run_id))
        return pts

    def measure_fidelity(self, runs=None, *, progress=None, **kwargs) -> list:
        """Measure the chart fidelity of every record that lacks it.

        A record lacks it when no measurement is held for it, or when the held
        measurement was made of other elites, which its result digest shows.
        See :mod:`hifuku.fidelity` for the measures and their cost.

        Parameters
        ----------
        runs : iterable of Run, optional
            The runs to measure.  Default: every run of the survey.
        progress : callable, optional
            Called after each record is measured, with the arguments
            ``(run, record, done, total)``: the record, the number of
            records measured so far, and the number that this call
            measures.
        **kwargs
            Passed to :func:`hifuku.fidelity.measure_record`.

        Returns
        -------
        list of ((Run, SurveyRecord), ChartFidelity)
            The measurements made by this call, in run order then survey
            order.
        """
        from hifuku.fidelity import measure_record

        todo = [(run, rec) for run in (self.runs if runs is None else runs)
                for rec in run.surveys if self.fidelity_of(run, rec) is None]
        made = []
        for run, rec in todo:
            measured = measure_record(rec, self.metric, self.framework, **kwargs)
            self.fidelity[(run.run_id, rec.chart, rec.gene)] = measured
            made.append(((run, rec), measured))
            if progress is not None:
                progress(run, rec, len(made), len(todo))
        return made

    def fidelity_of(self, run, rec):
        """The chart fidelity held for one record, or None.

        None also when the held measurement was made of other elites than the
        record now holds.
        """
        held = self.fidelity.get((run.run_id, rec.chart, rec.gene))
        if held is None or held.result_digest != rec.result_digest:
            return None
        return held

    def ordination(self, label: str):
        """The stored embedding with this label."""
        for o in self.ordinations:
            if o.label == label:
                return o
        raise KeyError(
            f"no ordination labelled {label!r}; this survey holds "
            f"{[o.label for o in self.ordinations]}")

    def add_ordination(self, X, *, label: str, method: str, cloud=None,
                       params=None, faithfulness=None):
        """Keep an embedding of one cloud.

        The embedding names the cloud it was built over and records that
        cloud's digests, so a later reader can tell whether the runs it
        describes are still here and still hold what they held.

        Parameters
        ----------
        X : numpy.ndarray
            ``(n, dim)`` coordinates, one row per point in cloud order.
        label : str
            A name, unique within this survey.
        method : str
            How the embedding was produced.
        cloud : Cloud, optional
            The cloud the rows belong to.  Defaults to the whole survey, which
            materializes the default cloud.
        params : dict, optional
            What the method was given.
        faithfulness : Faithfulness, optional
            The score of this embedding.

        Returns
        -------
        Ordination
        """
        cloud = cloud if cloud is not None else self.cloud()
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2 or X.shape[0] != cloud.n_points:
            raise ValueError(
                f"the embedding has {X.shape[0]} rows and the cloud "
                f"{cloud.label!r} holds {cloud.n_points} points; they line up "
                "by position")
        if any(o.label == label for o in self.ordinations):
            raise ValueError(f"this survey already holds an ordination "
                             f"labelled {label!r}")
        record = Ordination(
            label=label, method=method, params=dict(params or {}), X=X,
            faithfulness=faithfulness,
            created=datetime.datetime.now(datetime.timezone.utc).isoformat(),
            n_points=cloud.n_points, cloud=cloud.label,
            cloud_digest=cloud.cloud_digest,
            content_digest=cloud.content_digest)
        self.ordinations.append(record)
        return record

    def cloud_by_label(self, label: str) -> Cloud:
        """The stored cloud with this label."""
        for cloud in self.clouds:
            if cloud.label == label:
                return cloud
        raise KeyError(
            f"no cloud labelled {label!r}; this survey holds "
            f"{[c.label for c in self.clouds]}")

    def ordination_matrix(self, label: str) -> np.ndarray:
        """The coordinates of a stored embedding, checked against its cloud.

        An embedding describes the points of one cloud, and the cloud names its
        runs.  Adding a run to the file therefore leaves this valid: the points
        it describes are still here and still hold what they held.  A run that
        has gone, or one whose surveys now hold other trees, is the case this
        refuses, because the rows would then be read against points they do not
        describe.
        """
        record = self.ordination(label)
        try:
            cloud = self.cloud_by_label(record.cloud)
        except KeyError:
            raise ValueError(
                f"the ordination {label!r} was built over the cloud "
                f"{record.cloud!r}, which this survey does not hold") from None

        missing = [r for r in cloud.run_ids
                   if not any(run.run_id == r for run in self.runs)]
        if missing:
            raise ValueError(
                f"the ordination {label!r} was built over {len(cloud.run_ids)} "
                f"runs, and {len(missing)} of them are not in this survey: "
                f"{missing}; its rows describe points that are no longer here")

        now = cloud_digest(run_ids=cloud.run_ids,
                           identities=self._identities(cloud.run_ids))
        if now != cloud.cloud_digest:
            raise ValueError(
                f"the ordination {label!r} was built over a cloud digesting to "
                f"{cloud.cloud_digest[:12]}, and those runs now digest to "
                f"{now[:12]}; the points have moved under it")
        content = self._content_digest(cloud.run_ids)
        if content != cloud.content_digest:
            raise ValueError(
                f"the ordination {label!r} was built over surveys whose results "
                f"digested to {cloud.content_digest[:12]}, and they now digest "
                f"to {content[:12]}; the niches are the same and the trees in "
                "them are not")
        return record.X

    def save(self, path, *, device="cpu", author=None) -> None:
        """Write the whole survey to a new HDF5 file.

        A file that exists is refused.  A survey file holds run data, and run
        data is never overwritten.  Use :meth:`append_run` to add one run to a
        file that already holds this framework.

        Every record must be sealed and must match its seal, and every run must
        match its id.  The quartet sample of each quartet record must be the
        one that its inputs give, as for :meth:`verify`.  A survey read with
        ``verify=False`` that does not match is therefore refused here.

        A survey with no label of its own takes the output file's stem, and any
        run with no label takes the survey's.  Naming happens here because this
        is the first point at which the file has a name to borrow.

        Raises
        ------
        FileExistsError
            ``path`` exists.
        ProvenanceError
            A record is not sealed, or a record or a run does not match its
            digests.
        """
        if Path(path).exists():
            raise FileExistsError(
                f"{path} exists.  A survey file is never overwritten; write to "
                f"a new path, or add a run with append_run")
        _refuse_unverified(self.runs, self.framework,
                           sizes=self._quartet_sizes)
        self.label = self.label or Path(path).stem
        for run in self.runs:
            run.label = run.label or self.label
        with h5py.File(path, "w-") as f:
            f.attrs["schema_version"] = _SCHEMA_VERSION
            f.attrs["field_type"] = _FIELD_TYPE
            f.attrs["metric"] = "normalized_branch_score"
            f.attrs["self_contained"] = True
            f.attrs["label"] = self.label
            f.attrs["created"] = datetime.datetime.now(
                datetime.timezone.utc).isoformat()
            f.attrs["description"] = self.description

            prov = f.create_group("provenance")
            for key, val in (self.provenance
                             or _provenance(device, author)).items():
                prov.attrs[key] = val

            self.framework.write(f.create_group("framework"))

            runs = f.create_group("runs")
            for run in self.runs:
                _write_run(runs, run)
            _write_index(f, self.runs, self.framework)
            _write_clouds(f, self.clouds)
            _write_ordinations(f, self.ordinations)
            _write_fidelity(f, self, self.runs)

    def append_run(self, path, run) -> None:
        """Add one run to a file that already holds this framework.

        The framework in the file is authoritative.  A run made in another
        framework is refused, with the diagnosis rather than the two digests,
        because that is the check the framework digest exists to make.

        Nothing already in the file is read or rewritten, except the index,
        which is a table computed from the runs.  A project file grown over
        months stays cheap to add a gene to.

        Every record of the run must be sealed and must match its seal, and the
        run must match its id.  The quartet sample of each quartet record must
        be the one that its inputs give, as for :meth:`verify`.
        """
        with h5py.File(path, "r") as f:
            stored = _s(f["framework"].attrs["digest"])
            if run.framework_digest != stored:
                raise ValueError(
                    "this run was made in a different framework:\n"
                    + explain_mismatch(Framework.read(f["framework"]),
                                       self.framework))
        _refuse_unverified([run], self.framework, sizes=self._quartet_sizes)
        with h5py.File(path, "r+") as f:
            runs = f["runs"]
            if run.group_name in runs:
                raise ValueError(
                    f"{path} already holds a run named {run.group_name!r}; a "
                    "run identifies itself by its framework, its work and its "
                    "provenance, so this is the same run twice")
            run.label = run.label or self.label or Path(path).stem
            _write_run(runs, run)
            self.runs = sorted(self.runs + [run], key=lambda r: r.group_name)
            del f["index"]
            _write_index(f, self.runs, self.framework)
            _write_fidelity(f, self, [run])
            # The index is rewritten whole in the current layout, and the run
            # just added records what an older one did not, so the file is
            # stamped for what it now holds rather than for how it began.
            f.attrs["schema_version"] = _SCHEMA_VERSION

    def index(self) -> pl.DataFrame:
        """One row per survey across every run.

        Columns: ``run``, ``label``, ``chart``, ``chart_label``, ``gene``, both
        digests, ``seal``, ``parent``, ``n_filled``, ``best_logL``,
        ``halted``, ``halt_iter``,
        ``n_iters``, ``seed``, ``n_walkers``, ``checkpoint_every``,
        ``capacity``, ``n_dropped``, ``cell``, ``origin``, ``device`` and
        ``wall_seconds``.

        ``n_dropped`` above zero marks a survey whose archive filled: it holds
        the region it covered and lost the rest, so it is not comparable with a
        run of the same gene that had room.  ``capacity`` is the room it had.

        ``parent`` is ``AB_INITIO`` for a survey that started from nothing, and
        otherwise the run it continues.

        This is how a reader tells two runs of one gene apart without opening a
        payload.  ``label`` and ``chart_label`` are the names a person selects
        by, and ``run`` and ``chart`` are the identities those names point at.
        ``cell`` is here so that a coarse sketch is recognizable at a glance
        beside a fine survey of the same gene.  ``n_walkers`` is the shape the
        engine ran each gene at, which on a device that sizes itself is a
        property of the gene and the machine rather than of the batch.

        >>> index = survey.index()
        >>> index.filter(pl.col("label") == "pass1").sort("best_logL")
        """
        return _index_of(self.runs, self.framework)

    @classmethod
    def load(cls, path, *, verify=True) -> "Survey":
        """Reconstruct a Survey from a file (the inverse of :meth:`save`).

        A file holding a framework and no runs loads to a survey with no runs.
        That is a coordinate system nobody has surveyed in yet, which is a
        normal state of a project file rather than an error.

        Every record is checked against its seal and every run against its
        id.  For each record of a quartet survey, N_g is computed again and
        compared with the stored ``quartet_n``, as for :meth:`verify`.  This
        takes about 0.03 s for each chart and gene on the NVIDIA GB10, and
        the survey keeps the values for later checks.

        Parameters
        ----------
        verify : bool
            False reads a file whose digests do not match, so that it can be
            examined.  A survey read so cannot be saved unless it matches.

        Raises
        ------
        ValueError
            The file, or a record in it, is of a version other than
            ``_SCHEMA_VERSION``.  The message names the last commit that
            reads it.
        ProvenanceError
            A record or a run does not match its digests, or a quartet record
            states a quartet sample that its inputs do not give.
        """
        with h5py.File(path, "r") as f:
            _refuse_version(int(f.attrs.get("schema_version", 0)), str(path))
            label = _s(f.attrs.get("label", ""))
            description = _s(f.attrs.get("description", ""))
            provenance = {k: _s(v) for k, v in f["provenance"].attrs.items()}
            framework = Framework.read(f["framework"])
            runs = [_read_run(f["runs"][name], framework)
                    for name in sorted(f["runs"])]
            clouds = _read_clouds(f)
            fidelity = _read_fidelity(f)

        survey = cls(framework=framework, runs=runs, label=label,
                     description=description, clouds=clouds,
                     provenance=provenance, fidelity=fidelity)
        survey.ordinations = _read_ordinations(path)
        if verify:
            _refuse_unverified(survey.runs, framework, where=str(path),
                               sizes=survey._quartet_sizes)
        return survey


class SurveyRun:
    """One batch of work, run inside a framework somebody else built.

    :meth:`prepare` resolves the backend and the parameters and enumerates the
    work; it does not read alignments, build trees or embed triangles, because
    the framework already holds all three.  That is what lets a framework be
    built once and surveyed by many batches, on one machine or several.

        framework = Framework.build(FrameworkSpec.from_toml("markers.toml"))
        batch     = Batch.from_toml("pass1.toml")
        run       = SurveyRun.prepare(batch, framework, device="cuda")
        for task in run.tasks:
            run.execute(task)
        Survey(framework, [run.finish()]).save("markers.h5")
    """

    def __init__(self, batch, framework, device, backend, params, tasks,
                 clock=None, resume=None, data_dirs=()):
        from hifuku.timing import RunClock
        #: What each gene of this run cost.  :meth:`execute` adds one span per
        #: gene.  Building the charts is the framework's cost, not the run's.
        self.clock = clock if clock is not None else RunClock(device=device)
        self._started = datetime.datetime.now(
            datetime.timezone.utc).isoformat()
        self.batch = batch
        self.framework = framework
        self.device = device
        self.backend = backend
        self.params = params
        self.tasks = tasks
        self._records = {}                  # (chart, gene) -> SurveyRecord
        self._alignments = {}               # gene -> Alignment, read on demand
        #: Folders to search for an alignment that the framework does not hold
        #: and that is not at its recorded path.
        self.data_dirs = tuple(data_dirs)
        #: gene -> the path the batch's framework names for it, which is where
        #: the user says the alignment is now.
        self._batch_paths = _batch_paths(batch)
        #: (chart, gene) -> (RunSnapshot, the parent's state digest) for each
        #: task that continues one.
        self._resume = dict(resume or {})
        #: Every archive parameter as the batch asked for it.  The task digests
        #: were computed from these.
        from hifuku.params import ArchiveParams
        self.asked = ArchiveParams.resolve(batch.params if batch else {})
        self._framework_digest = None

    @classmethod
    def prepare(cls, batch, framework, *, device="gpu", backend=None,
                survey=None, data_dirs=()) -> "SurveyRun":
        """Resolve the engine and the parameters, and enumerate the work.

        ``backend`` defaults to the host or device backend that ``device``
        names.  Inject one to run the orchestration against another engine.

        The parameters the survey executes with are resolved against the
        backend's capability defaults, so each engine runs with the walker count
        and checkpoint cadence it wants.  The task digests come from the batch
        and never see those defaults, so one batch keeps one identity wherever
        it runs.

        ``survey`` is the project file that a work unit's ``resume`` names a run
        in.  A batch that continues nothing does not need it.  The illuminations
        to continue are read here, because what a task asks for includes where
        it starts and that is hashed before any of it runs.

        ``data_dirs`` names folders to search for an alignment that the
        framework does not hold and that is not at its recorded path; see
        :func:`~hifuku.framework.alignment_source`.
        """
        from hifuku.params import ArchiveParams, GpuParams
        from hifuku.timing import RunClock

        if backend is None:
            backend = _resolve_backend(device, batch.gpu_params)
        elif batch.gpu_params:
            GpuParams.resolve(batch.gpu_params)

        # The engine wraps its own device work in a timer, and the clock reads
        # it.  An engine without one reports no device time, which is right for
        # the host engine.
        clock = RunClock(device=device,
                         device_work=getattr(backend, "device_work", None)
                         or RunClock().device_work)
        tasks = batch.tasks(framework, survey=survey)
        params = ArchiveParams.resolve(backend.caps.defaults, batch.params)
        # The batch resolved which record each task continues, as a run and a
        # seal.  The state to continue from is in the same records, so it is
        # collected here rather than read again at execution.  It is checked
        # against the parent's state digest before any work: a snapshot that
        # was changed after the parent was sealed is not the parent's state.
        from hifuku.seal import ProvenanceError, record_state
        resume = {}
        for task in tasks:
            if not task.continues:
                continue
            run = survey.run_by_id(task.parent)
            rec = next(r for r in run.surveys
                       if r.chart == task.chart and r.gene == task.gene)
            held = record_state(rec)
            if held != rec.state_digest or rec.seal != task.parent_seal:
                raise ProvenanceError(
                    f"the record of {task.gene!r} on chart {task.chart} in run "
                    f"{run.group_name} no longer holds the state it was sealed "
                    f"with, so it cannot be continued")
            resume[(task.chart, task.gene)] = (rec.snapshot, rec.state_digest)
        return cls(batch, framework, device, backend, params, tasks,
                   clock=clock, resume=resume, data_dirs=data_dirs)

    def alignment(self, gene: str):
        """The compressed alignment for one gene, read once and kept.

        The bytes come from :func:`~hifuku.framework.alignment_source`: those
        the framework holds, or a file found by the recorded digest, first at
        the recorded path, then where the batch names it, then in the data
        folders of this run.  The digest is checked, because a different
        alignment would put a survey on coordinates that do not describe it.
        """
        if gene not in self._alignments:
            from hifuku.alignment import alignment_from_text
            from hifuku.framework import alignment_source
            info = self.framework.alignment(gene)
            named = self._batch_paths.get(gene)
            data = alignment_source(info, paths=[named] if named else [],
                                    data_dirs=self.data_dirs)
            self._alignments[gene] = alignment_from_text(
                data.decode(), self.framework.taxon_table)
        return self._alignments[gene]

    def context(self, task: SurveyTask):
        """The :class:`~hifuku.backend.RunContext` for one work unit."""
        from hifuku.backend import RunContext
        from hifuku.framework import chart_label
        chart = self.framework.charts[task.chart]
        r = [self.framework.alignment(a).nj_tree for a in chart.anchors]
        return RunContext(anchors=(r[0], r[1], r[2]),
                          alignment=self.alignment(task.gene),
                          model=self._model(),
                          start_trees=[self.framework.alignment(
                              task.gene).nj_tree],
                          triangle=chart.triangle,
                          taxon_table=self.framework.taxon_table,
                          chart_label=chart.label
                          or chart_label(chart.anchors))

    def _model(self):
        """The substitution model object the framework's label names.

        The framework records a label, because the model object does not
        serialize.  A label reads ``"lg"`` or ``"lg (auto)"``, where the
        parenthetical records that the model was chosen from the sequence type
        rather than named, and the key is the first word either way.  The
        sequence type is not consulted here: the choice was made when the
        framework was built and is not made again.
        """
        from hifuku.cli import _resolve_model
        model, _label = _resolve_model(self.framework.model.split()[0], None)
        return model

    def execute(self, task: SurveyTask, *, monitor=False) -> SurveyRecord:
        """Survey one gene on one chart and keep the record.

        ``monitor`` reaches :func:`~hifuku.driver.run_survey`, which calls it at
        every checkpoint.  A monitor that names ``task`` receives this task.
        """
        from hifuku.driver import run_survey
        from hifuku.seal import ProvenanceError, params_dict, seal_record

        resume, parent_state = self._resume.get((task.chart, task.gene),
                                                (None, ""))
        with self.clock.span(f"survey/{task.chart}/{task.gene}") as span:
            result = run_survey(self.backend, self.context(task), self.params,
                                monitor=monitor, task=task, resume=resume)
        # The start state comes from the engine.  A task that continues a
        # record must have started from that record's end state, and a task
        # that starts from nothing must have seeded.
        if result.start_state != parent_state:
            raise ProvenanceError(
                f"the survey of {task.gene!r} on chart {task.chart} started "
                f"from state {result.start_state[:12]!r}, and its task names "
                f"parent {task.parent!r} whose end state is "
                f"{parent_state[:12]!r}")
        # The shape comes from the result rather than from ``self.params``,
        # because an engine that sizes itself to the device settles the walker
        # count and the cadence per gene.  The record says what ran.
        shape = result.params if result.params is not None else self.params
        record = SurveyRecord(
            gene=task.gene, archive=result.archive, chart=task.chart,
            task_digest=task.digest, history=result.history,
            landscape=result.landscape, moves=result.moves, qd=result.qd,
            checkpoint_seconds=tuple(result.checkpoint_seconds),
            halted=result.halted, halt_iter=result.halt_iter,
            model=self.framework.model, n_iters=int(shape.n_iters),
            seed=int(shape.seed), n_walkers=int(shape.n_walkers),
            checkpoint_every=int(shape.checkpoint_every), device=self.device,
            wall_seconds=span.wall, cpu_seconds=span.cpu,
            device_seconds=span.device,
            parent=task.parent, parent_seal=task.parent_seal,
            snapshot=result.snapshot,
            precision=dict(self.backend.caps.precision),
            quartet_n=int(result.quartet_n),
            task_params=params_dict(self.asked), params=params_dict(shape),
            gpu_params=params_dict(getattr(self.backend, "gpu_params", None)),
            engine=str(self.backend.caps.name),
            start_state=result.start_state)
        if self._framework_digest is None:
            self._framework_digest = self.framework.digest()
        seal_record(record, self.framework, self._framework_digest)
        self._records[(task.chart, task.gene)] = record
        return record

    def record(self, chart: int, gene: str):
        """Return the record of the task that surveyed ``gene`` on ``chart``,
        or None before that task runs."""
        return self._records.get((chart, gene))

    def finish(self, *, author=None) -> Run:
        """Assemble the executed records into a :class:`Run`.

        A task that no call executed is left out, so a run holds what was done
        rather than what was asked.
        """
        from hifuku.framework import _device_arch

        records = [self._records[(t.chart, t.gene)] for t in self.tasks
                   if (t.chart, t.gene) in self._records]
        # The architecture is the run's own, not the framework's.  A framework
        # built on a workstation and surveyed on a cluster node records both,
        # which is what a later mismatch report reads.
        provenance = dict(_provenance(self.device, author),
                          framework_digest=self.framework.digest(),
                          device=self.device, device_arch=_device_arch(self.device))
        return Run(label=self.batch.label, surveys=records,
                   provenance=provenance, timing=self.timing())

    def timing(self) -> dict:
        """What this run cost, keyed ``<step>/<clock>``.

        One span per gene, and a ``total`` that adds them.  The genes do not
        overlap, so adding them is meaningful.

        Building the charts is not here.  It is the framework's cost, paid once
        however many batches run inside it, and
        :attr:`~hifuku.framework.Framework.timing` carries it.  Adding it to
        each run would count one neighbor-joining pass once per batch.
        """
        out = {name: float(value) if not name.endswith("/count") else int(value)
               for name, value in self.clock.as_attrs(prefix="").items()}
        out = {name.lstrip("/"): value for name, value in out.items()}
        survey = self.clock.total("survey/")
        for label in ("survey", "total"):
            out[f"{label}/wall"] = float(survey.wall)
            out[f"{label}/cpu"] = float(survey.cpu)
            out[f"{label}/device"] = float(survey.device)
        out["started"] = self._started
        out["finished"] = datetime.datetime.now(
            datetime.timezone.utc).isoformat()
        return out


def _batch_paths(batch) -> dict:
    """gene -> the alignment path that a batch's framework names, or nothing
    when the batch names no framework that can be read."""
    if batch is None:
        return {}
    try:
        spec = batch.resolve_framework()
    except (OSError, ValueError, KeyError, TypeError):
        return {}
    return {label: str(path) for label, path in spec.alignments.items()}


def _digest_problems(runs, framework, sizes: dict | None = None) -> list:
    """Every run that does not match its id and record that does not match its seal.

    ``sizes`` is the store of :func:`_quartet_sample_problems`.  A caller
    that checks the same survey again gives the same store.
    """
    from hifuku.seal import record_problems

    digest = framework.digest()
    problems = []
    sizes = {} if sizes is None else sizes
    for run in runs:
        if run.run_id != run.expected_id():
            problems.append(f"run {run.group_name}: its id does not match its "
                            f"framework, its seals and its provenance")
        for rec in run.surveys:
            problems += [f"run {run.group_name}: {p}"
                         for p in _missing_problems(rec)
                         + record_problems(rec, framework, digest)
                         + _quartet_sample_problems(rec, framework, sizes,
                                                    digest)]
    return problems


def _quartet_sample_problems(rec, framework, sizes: dict,
                             digest: str | None = None) -> list:
    """A record whose quartet sample is not the one its inputs give.

    The function computes N_g again
    (:func:`~hifuku.anchor_triangle.quartet_sample_size`) from the gene, its
    neighbor-joining tree, the anchors and the metric of the chart, the cell
    of the record and the cap, which is the sample size of the metric.  A
    record of the branch score must state zero.  ``sizes`` keeps each value
    by framework digest, chart, gene and cell, so that each value is
    computed once.  ``digest`` is the framework digest, computed here when
    it is not given.
    """
    from hifuku.anchor_triangle import PlacementFloorError, quartet_sample_size
    from hifuku.metric import QuartetMetric

    where = f"the record of {rec.gene!r} on chart {rec.chart}"
    triangle = framework.charts[rec.chart].triangle
    metric = triangle.tree_metric
    if not isinstance(metric, QuartetMetric):
        if rec.quartet_n:
            return [f"{where} states a quartet sample of {rec.quartet_n} "
                    f"quartets, and its chart does not use the quartet metric"]
        return []
    if digest is None:
        digest = framework.digest()
    key = (digest, rec.chart, rec.gene, float(rec.cell))
    if key not in sizes:
        try:
            sizes[key] = quartet_sample_size(
                rec.cell, triangle, framework.alignment(rec.gene).nj_tree,
                framework.taxon_table, warn=False)
        except PlacementFloorError as exc:
            sizes[key] = exc
    found = sizes[key]
    if isinstance(found, PlacementFloorError):
        return [f"{where} cannot be placed on its chart: {found}"]
    if not rec.quartet_n:
        return [f"{where} does not state its quartet sample, and its gene, "
                f"its tree, the anchors, the scale constant, the cell "
                f"{float(rec.cell):.6g} and the cap {int(metric.n)} give "
                f"N = {int(found)}"]
    if int(rec.quartet_n) != int(found):
        return [f"{where} states a quartet sample of N = {rec.quartet_n} "
                f"quartets, and its gene, its tree, the anchors, the scale "
                f"constant, the cell {float(rec.cell):.6g} and the cap "
                f"{int(metric.n)} give N = {int(found)}"]
    return []


#: What a record holds of each checkpoint besides its history.
_CHECKPOINT_RECORD = ("landscape", "moves", "checkpoint_seconds", "qd")


def _missing_problems(rec) -> list:
    """A record that lacks part of its checkpoint record.

    A record of ``_SCHEMA_VERSION`` holds its landscape, its move tally, the
    seconds of each checkpoint and its QD-score rows, and its seal covers
    them.
    """
    missing = [name for name in _CHECKPOINT_RECORD
               if getattr(rec, name) is None]
    if not missing:
        return []
    return [f"the record of {rec.gene!r} on chart {rec.chart} lacks "
            f"{', '.join(missing)}"]


def _refuse_version(version: int, where: str) -> None:
    """Raise ``ValueError`` for a file or record of an earlier version."""
    if version != _SCHEMA_VERSION:
        message = (f"{where} is of schema version {version}, and this build "
                   f"reads version {_SCHEMA_VERSION} only.")
        for first, last, commit in _LAST_COMMIT_FOR_EARLIER_VERSIONS:
            if first <= version <= last:
                span = (f"version {first}" if first == last
                        else f"versions {first} to {last}")
                message += (f"  Commit {commit[:12]} of hifuku is the last that "
                            f"reads {span}.  Check it out to read this file.")
        raise ValueError(message)


def _refuse_unverified(runs, framework, *, where="", sizes=None) -> None:
    """Raise ``ProvenanceError`` for any problem :func:`_digest_problems` finds.

    ``sizes`` is the store of N_g values that :func:`_digest_problems` takes.
    """
    from hifuku.seal import ProvenanceError

    problems = _digest_problems(runs, framework, sizes)
    if problems:
        raise ProvenanceError(
            (f"{where}: " if where else "")
            + f"{len(problems)} digest check(s) failed:\n  "
            + "\n  ".join(problems))


def _write_run(runs, run) -> None:
    """Write one run as a group under ``/runs``.

    The elite trees are compressed.  A newick is highly repetitive text and
    compresses by roughly ten to one, which at a few thousand taxa and a few
    thousand niches a gene decides whether the file fits on a workstation.
    """
    g = runs.create_group(run.group_name)
    g.attrs["run_id"] = run.run_id
    g.attrs["label"] = run.label
    for key, val in run.provenance.items():
        g.attrs[key] = val
    for key, val in run.timing.items():
        g.attrs[f"timing/{key}"] = val

    for rec in run.surveys:
        arch = rec.archive
        keys = list(arch.keys)
        s = g.create_group(f"surveys/{rec.chart}-{rec.gene}")
        s.attrs["chart"] = int(rec.chart)
        s.attrs["gene"] = rec.gene
        s.attrs["task_digest"] = rec.task_digest
        s.attrs["result_digest"] = rec.result_digest
        s.attrs["cell"] = rec.cell
        s.attrs["origin"] = rec.origin
        s.attrs["n_filled"] = arch.n_filled
        s.attrs["best_logL"] = arch.best_logL()
        s.attrs["halted"] = int(rec.halted)
        s.attrs["halt_iter"] = int(rec.halt_iter)
        s.attrs["device"] = rec.device
        s.attrs["model"] = rec.model
        s.attrs["n_iters"] = int(rec.n_iters)
        s.attrs["seed"] = int(rec.seed)
        s.attrs["n_walkers"] = int(rec.n_walkers)
        s.attrs["checkpoint_every"] = int(rec.checkpoint_every)
        s.attrs["capacity"] = int(rec.capacity)
        s.attrs["n_dropped"] = int(rec.n_dropped)
        s.attrs["wall_seconds"] = float(rec.wall_seconds)
        s.attrs["cpu_seconds"] = float(rec.cpu_seconds)
        s.attrs["device_seconds"] = float(rec.device_seconds)
        s.attrs["parent"] = rec.parent
        s.attrs["parent_seal"] = rec.parent_seal
        s.attrs["task_params"] = json.dumps(rec.task_params, sort_keys=True)
        s.attrs["params"] = json.dumps(rec.params, sort_keys=True)
        s.attrs["gpu_params"] = json.dumps(rec.gpu_params, sort_keys=True)
        s.attrs["engine"] = rec.engine
        s.attrs["start_state"] = rec.start_state
        s.attrs["state_digest"] = rec.state_digest
        s.attrs["seal"] = rec.seal
        # Only a quartet survey states its sample, so a branch-score record
        # keeps the attributes it had before the quartet metric.
        if rec.quartet_n:
            s.attrs["quartet_n"] = int(rec.quartet_n)
        for quantity, kind in rec.precision.items():
            s.attrs[f"precision/{quantity}"] = kind
        s.create_dataset("niche_ij",
                         data=np.array(keys, dtype=np.int32).reshape(-1, 2))
        s.create_dataset("logL", data=np.array(
            [arch.elites[k].logL for k in keys], dtype=np.float64))
        s.create_dataset("z", data=np.array(
            [arch.elites[k].z for k in keys], dtype=np.float64))
        # Each elite's chart coordinates, NaN where its place is not known.
        s.create_dataset("lam", data=np.array(
            [arch.elites[k].lam or (np.nan, np.nan) for k in keys],
            dtype=np.float64).reshape(-1, 2))
        s.create_dataset("tree", data=np.array(
            [arch.newick_at(k) for k in keys], dtype=object),
            dtype=_STR_DTYPE, compression="gzip",
            compression_opts=TREE_COMPRESSION_LEVEL)
        s.create_dataset("history", data=rec.history.astype(np.float64))
        missing = _missing_problems(rec)
        if missing:
            raise ValueError(f"{missing[0]}, and its seal covers them, so it "
                             f"cannot be written without them")
        s.attrs["schema_version"] = _SCHEMA_VERSION
        s.create_dataset("qd", data=np.asarray(rec.qd, dtype=np.float64))
        s.create_dataset("landscape",
                         data=np.asarray(rec.landscape, dtype=np.float64))
        s.create_dataset("moves", data=np.asarray(rec.moves, dtype=np.int64))
        s.create_dataset("checkpoint_seconds", data=np.asarray(
            rec.checkpoint_seconds, dtype=np.float64))
        if rec.snapshot is not None:
            _write_snapshot(s.create_group("snapshot"), rec.snapshot)


def _write_snapshot(g, snapshot) -> None:
    """What a further run needs to carry this illumination on.

    The archive is not repeated: it is the record's own trees, and a resume
    rebuilds the snapshot around them.  What is left is the engine's random
    state and the driver's bookkeeping, a few kilobytes against an archive of
    megabytes, which is why every illumination is written with it.

    The host generator's state holds integers wider than HDF5 carries, so it is
    written as JSON.  The device states are one pair of 64-bit words per walker
    and are written as an array.
    """
    import json

    g.attrs["variations"] = int(snapshot.variations)
    g.attrs["gain"] = float(snapshot.gain)
    # The engine that wrote it.  A survey continues on an engine that restores
    # that engine's random state, and this is what a resume checks.
    g.attrs["engine"] = str(snapshot.rng.get("engine", ""))
    g.attrs["host_rng"] = json.dumps(snapshot.rng.get("host", {}),
                                     sort_keys=True)
    device = snapshot.rng.get("device")
    if device is not None:
        g.create_dataset("device_rng", data=np.asarray(device, dtype=np.uint64))
    g.create_dataset("keys", data=np.asarray(snapshot.keys))
    g.create_dataset("cp_new", data=np.asarray(snapshot.cp_new,
                                               dtype=np.int64))
    g.create_dataset("cp_gain", data=np.asarray(snapshot.cp_gain,
                                                dtype=np.float64))
    moves_total = getattr(snapshot, "moves_total", None)
    if moves_total is not None:
        g.create_dataset("moves_total",
                         data=np.asarray(moves_total, dtype=np.int64))


def _read_snapshot(g, archive, history, shape, landscape=None, moves=None,
                   qd=None):
    """Rebuild a snapshot around an archive already read from the file.

    The archive and the history are the record's own and are not stored twice:
    a snapshot holds only what the record does not, which is the engine's
    random state and the driver's counters.  The history matters because a
    continued illumination extends the rows of the one it continues rather than
    starting a second set.

    ``shape`` carries the walker count and cadence the illumination ran at,
    which a continuation inherits rather than fitting again.  It is read off the
    record's own attributes.

    ``landscape``, ``moves`` and ``qd`` are the record's own as well, and a
    continuation extends them.  The cumulative tally is read from the group.
    """
    import json

    from hifuku.driver import RunSnapshot

    rng = {"host": json.loads(_s(g.attrs["host_rng"])),
           "engine": _s(g.attrs["engine"])}
    if "device_rng" in g:
        rng["device"] = np.asarray(g["device_rng"])
    return RunSnapshot(
        archive=archive, rng=rng, keys=np.asarray(g["keys"]),
        variations=int(g.attrs["variations"]),
        cp_new=tuple(int(v) for v in np.asarray(g["cp_new"])),
        cp_gain=tuple(float(v) for v in np.asarray(g["cp_gain"])),
        gain=float(g.attrs["gain"]),
        history=np.asarray(history), params=shape,
        landscape=landscape, moves=moves, qd=qd,
        moves_total=np.asarray(g["moves_total"]),
    )


@dataclass(frozen=True)
class _Shape:
    """The two engine-set parameters a continued illumination inherits."""

    n_walkers: int
    checkpoint_every: int


def _checkpoint_record(s) -> tuple:
    """The landscape, the move tally, the checkpoint seconds and the QD-score
    rows of one record.

    The cumulative tally of its snapshot is checked here too.

    Raises
    ------
    ValueError
        The record lacks one of them.  Its seal covers them, so it cannot be
        read without them.
    """
    names = ["landscape", "moves", "checkpoint_seconds", "qd"]
    if "snapshot" in s:
        names.append("snapshot/moves_total")
    missing = [name for name in names if name not in s]
    if missing:
        raise ValueError(
            f"the record {s.name} has no {', '.join(missing)} dataset.  A "
            f"record of version {_SCHEMA_VERSION} holds its landscape, its "
            f"move tally, the seconds of each checkpoint and its QD-score "
            f"rows, and its seal covers them, so it cannot be read without "
            f"them")
    return (s["landscape"][:], s["moves"][:],
            tuple(float(v) for v in s["checkpoint_seconds"][:]), s["qd"][:])


def _read_run(g, framework) -> Run:
    """Read one run group, with its archives laid on the framework's charts.

    Raises
    ------
    ValueError
        A record states a version other than ``_SCHEMA_VERSION``.  Appending
        a run leaves the records a file already held as they were, so a file
        of this version can hold one.
    """
    from hifuku.archive import Elite, EliteArchive
    from hifuku.tree_io import reference_leaf_order

    provenance = {k: _s(v) for k, v in g.attrs.items()
                  if k not in ("run_id", "label") and not k.startswith("timing/")}
    timing = {k[len("timing/"):]: (v.item() if hasattr(v, "item") else v)
              for k, v in g.attrs.items() if k.startswith("timing/")}

    surveys = []
    # Sorted on the chart and the gene rather than on the group name, which is
    # text: "10-gA" sorts before "2-gA" and would put chart 10 first.  Run
    # orders its records the same way, so the two agree.
    names = sorted(g["surveys"],
                   key=lambda n: (int(g["surveys"][n].attrs["chart"]),
                                  _s(g["surveys"][n].attrs["gene"])))
    for name in names:
        s = g["surveys"][name]
        # A record written at version 11 or before states no version.
        _refuse_version(int(s.attrs.get("schema_version", 11)),
                        f"the record {s.name}")
        chart = int(s.attrs["chart"])
        gene = _s(s.attrs["gene"])
        tri = framework.charts[chart].triangle
        niche = s["niche_ij"][:]
        logL = s["logL"][:]
        z = s["z"][:]
        lam = s["lam"][:]
        newick = s["tree"][:]
        source = {}
        arch = EliteArchive(cell=float(s.attrs["cell"]),
                            origin=float(s.attrs["origin"]), anchors=tri,
                            taxon_table=framework.taxon_table,
                            metric=tri.tree_metric, tree_source=source,
                            # Newick records names and not indices, so a tree
                            # read back has to be renumbered into the order the
                            # survey wrote it in.  Without this an archive means
                            # one thing in the engine that made it and another
                            # after a round trip.
                            leaf_order=reference_leaf_order(
                                framework.alignment(gene).nj_tree),
                            n_dropped=int(s.attrs["n_dropped"]),
                            capacity=int(s.attrs["capacity"]))
        for row in range(niche.shape[0]):
            key = (int(niche[row, 0]), int(niche[row, 1]))
            place = None if np.isnan(lam[row]).any() else (float(lam[row, 0]), float(lam[row, 1]))
            arch.elites[key] = Elite(float(logL[row]), None, float(z[row]), lam=place)
            arch.keys.append(key)
            source[key] = _s(newick[row])
        landscape, moves, seconds, qd = _checkpoint_record(s)
        surveys.append(SurveyRecord(
            gene=gene, archive=arch, chart=chart,
            task_digest=_s(s.attrs["task_digest"]),
            result_digest=_s(s.attrs["result_digest"]),
            history=s["history"][:],
            landscape=landscape, moves=moves, qd=qd,
            checkpoint_seconds=seconds,
            halted=bool(s.attrs["halted"]),
            halt_iter=int(s.attrs["halt_iter"]),
            model=_s(s.attrs["model"]),
            n_iters=int(s.attrs["n_iters"]),
            seed=int(s.attrs["seed"]),
            n_walkers=int(s.attrs["n_walkers"]),
            checkpoint_every=int(s.attrs["checkpoint_every"]),
            device=_s(s.attrs["device"]),
            wall_seconds=float(s.attrs["wall_seconds"]),
            cpu_seconds=float(s.attrs["cpu_seconds"]),
            device_seconds=float(s.attrs["device_seconds"]),
            parent=_s(s.attrs["parent"]),
            parent_seal=_s(s.attrs["parent_seal"]),
            task_params=json.loads(_s(s.attrs["task_params"])),
            params=json.loads(_s(s.attrs["params"])),
            gpu_params=json.loads(_s(s.attrs["gpu_params"])),
            engine=_s(s.attrs["engine"]),
            start_state=_s(s.attrs["start_state"]),
            state_digest=_s(s.attrs["state_digest"]),
            seal=_s(s.attrs["seal"]),
            quartet_n=int(s.attrs.get("quartet_n", 0)),
            schema_version=_SCHEMA_VERSION,
            precision={name[len("precision/"):]: _s(value)
                       for name, value in s.attrs.items()
                       if name.startswith("precision/")},
            snapshot=(_read_snapshot(
                s["snapshot"], arch, s["history"][:],
                _Shape(n_walkers=int(s.attrs["n_walkers"]),
                       checkpoint_every=int(s.attrs["checkpoint_every"])),
                landscape=landscape, moves=moves, qd=qd)
                if "snapshot" in s else None)))

    return Run(label=_s(g.attrs["label"]), surveys=surveys,
               provenance=provenance, timing=timing,
               run_id=_s(g.attrs["run_id"]))


def _index_of(runs, framework) -> pl.DataFrame:
    """The index table for a list of runs.

    The chart label comes from the framework rather than from the record, so
    that renaming a chart renames it everywhere at once and no stored row can
    disagree with the framework about what a chart is called.
    """
    labels = framework.chart_labels
    rows = []
    for run in runs:
        for rec in run.surveys:
            arch = rec.archive
            rows.append((run.run_id, run.label, rec.chart,
                         labels[rec.chart], rec.gene,
                         rec.task_digest, rec.result_digest,
                         rec.seal, rec.parent, arch.n_filled, arch.best_logL(), rec.halted,
                         rec.halt_iter, rec.n_iters, rec.seed,
                         rec.n_walkers, rec.checkpoint_every,
                         rec.capacity, rec.n_dropped, rec.cell,
                         rec.origin, rec.device, rec.wall_seconds))
    return pl.DataFrame(rows, schema=_INDEX_SCHEMA, orient="row")


def _index_array(frame: pl.DataFrame) -> np.ndarray:
    """One index table as the compound array the file stores.

    The stored form is plain HDF5 rather than a dataframe on disk, so a reader
    with h5py and nothing else can still open the table.
    """
    out = np.empty(frame.height, dtype=_INDEX_DTYPE)
    for name in _INDEX_SCHEMA:
        column = frame[name].to_numpy()
        out[name] = (column.astype("S64") if _is_digest(name)
                     else column)
    return out


def _index_frame(array: np.ndarray) -> pl.DataFrame:
    """One stored index table as a dataframe, the inverse of :func:`_index_array`."""
    columns = {}
    for name, kind in _INDEX_SCHEMA.items():
        values = array[name]
        if kind == pl.Utf8:
            values = [_s(v) for v in values]
        columns[name] = pl.Series(name, values, dtype=kind)
    return pl.DataFrame(columns)


def _write_index(f, runs, framework) -> None:
    """Write ``/index``, one row per survey across every run."""
    f.create_dataset("index", data=_index_array(_index_of(runs, framework)),
                     dtype=_INDEX_DTYPE)


_IDENTITY_DTYPE = np.dtype([
    ("run", _STR_DTYPE),
    ("gene", _STR_DTYPE),
    ("chart", "<i4"),
    ("i", "<i8"),
    ("j", "<i8"),
])


def _write_clouds(f, clouds) -> None:
    """Write the named run sets, each under its own label.

    The point identities are stored, not only their digest.  A reader who wants
    to know which points an old embedding covered should be able to read them
    rather than reconstruct them from a hash.
    """
    group = f.create_group("clouds")
    for cloud in clouds:
        g = group.create_group(cloud.label)
        g.attrs["label"] = cloud.label
        g.attrs["created"] = cloud.created
        g.attrs["cloud_digest"] = cloud.cloud_digest
        g.attrs["content_digest"] = cloud.content_digest
        g.attrs["n_points"] = int(cloud.n_points)
        g.create_dataset("run_ids",
                         data=np.array(list(cloud.run_ids), dtype=object),
                         dtype=_STR_DTYPE)
        g.create_dataset("identity",
                         data=np.array(list(cloud.identity),
                                       dtype=_IDENTITY_DTYPE),
                         dtype=_IDENTITY_DTYPE)


def _read_clouds(f) -> list:
    """Read the stored clouds, in the order they were labelled."""
    if "clouds" not in f:
        return []
    out = []
    for label in sorted(f["clouds"]):
        g = f["clouds"][label]
        rows = g["identity"][()]
        out.append(Cloud(
            label=_s(g.attrs["label"]),
            run_ids=tuple(_s(r) for r in g["run_ids"][()]),
            identity=tuple((_s(r["run"]), _s(r["gene"]), int(r["chart"]),
                            int(r["i"]), int(r["j"])) for r in rows),
            cloud_digest=_s(g.attrs["cloud_digest"]),
            content_digest=_s(g.attrs["content_digest"]),
            created=_s(g.attrs["created"])))
    return out


def _write_ordinations(f, ordinations) -> None:
    """Write the stored embeddings."""
    group = f.create_group("ordinations")
    for i, o in enumerate(ordinations):
        g = group.create_group(str(i))
        g.attrs["label"] = o.label
        g.attrs["method"] = o.method
        g.attrs["created"] = o.created
        g.attrs["n_points"] = int(o.n_points)
        g.attrs["cloud"] = o.cloud
        g.attrs["cloud_digest"] = o.cloud_digest
        g.attrs["content_digest"] = o.content_digest
        g.attrs["params"] = json.dumps(o.params, sort_keys=True)
        g.create_dataset("X", data=np.asarray(o.X, dtype=np.float64))
        if o.faithfulness is not None:
            fg = g.create_group("faithfulness")
            fg.attrs["k"] = int(o.faithfulness.k)
            fg.attrs["trustworthiness"] = float(o.faithfulness.trustworthiness)
            fg.attrs["continuity"] = float(o.faithfulness.continuity)
            fg.attrs["ideal_rank"] = float(o.faithfulness.ideal_rank)
            fg.attrs["false_neighbor_rate"] = float(
                o.faithfulness.false_neighbor_rate)
            fg.create_dataset("neighbor_rank", data=np.asarray(
                o.faithfulness.neighbor_rank, dtype=np.float64))


def _read_ordinations(path) -> list:
    """Read the stored embeddings.

    Nothing is checked here.  An embedding describes the points of one named
    cloud, and whether those points are still present is a question about the
    survey rather than about the file, so
    :meth:`Survey.ordination_matrix` asks it at the point of use.  Refusing at
    load would stop a reader opening a file to see what an old embedding
    covered.
    """
    from hifuku.ordination import Faithfulness

    out = []
    with h5py.File(path, "r") as f:
        if "ordinations" not in f:
            return out
        group = f["ordinations"]
        for key in sorted(group, key=int):
            g = group[key]
            label = _s(g.attrs["label"])
            stored_points = int(g.attrs["n_points"])
            stored_digest = _s(g.attrs["cloud_digest"])

            scored = None
            if "faithfulness" in g:
                fg = g["faithfulness"]
                scored = Faithfulness(
                    k=int(fg.attrs["k"]),
                    trustworthiness=float(fg.attrs["trustworthiness"]),
                    continuity=float(fg.attrs["continuity"]),
                    neighbor_rank=fg["neighbor_rank"][:],
                    ideal_rank=float(fg.attrs["ideal_rank"]),
                    false_neighbor_rate=float(fg.attrs["false_neighbor_rate"]),
                )
            out.append(Ordination(
                label=label,
                method=_s(g.attrs["method"]),
                params=json.loads(_s(g.attrs["params"])),
                X=g["X"][:],
                faithfulness=scored,
                created=_s(g.attrs["created"]),
                n_points=stored_points,
                cloud=_s(g.attrs["cloud"]),
                cloud_digest=stored_digest,
                content_digest=_s(g.attrs["content_digest"]),
            ))
    return out


#: The fields of a ChartFidelity, as attributes of its group.
_FIDELITY_FIELDS = ("n", "k", "rows", "trustworthiness", "continuity",
                    "trustworthiness_se", "continuity_se",
                    "squared_distance_kept", "z_median", "z_p90",
                    "cell_pairs", "cell_median", "cell_p90", "distance_median")


def _write_fidelity(f, survey, runs) -> None:
    """Write the chart fidelity held for the records of ``runs``.

    One group for each record, at ``chart_fidelity/<run>/<chart>-<gene>``,
    named as the record is under ``runs/``, and the run group holds the run
    id.  A measurement of other elites than the record now holds is not
    written.  The group is optional: a file without it is complete, and a
    reader that does not know it ignores it.
    """
    root = f.require_group("chart_fidelity")
    for run in runs:
        for rec in run.surveys:
            held = survey.fidelity_of(run, rec)
            if held is None:
                continue
            run_group = root.require_group(run.group_name)
            run_group.attrs["run_id"] = run.run_id
            g = run_group.create_group(f"{rec.chart}-{rec.gene}")
            for name in _FIDELITY_FIELDS:
                g.attrs[name] = getattr(held, name)
            g.attrs["result_digest"] = held.result_digest


def _read_fidelity(f) -> dict:
    """Read the chart fidelity of a file, keyed as :attr:`Survey.fidelity`.

    The chart and the gene come from the record group the measurement is
    stored beside, as they are written.  A field that a group does not hold
    takes the default of :class:`~hifuku.fidelity.ChartFidelity`.
    """
    from hifuku.fidelity import ChartFidelity

    out = {}
    if "chart_fidelity" not in f:
        return out
    for run_group in f["chart_fidelity"].values():
        run_id = _s(run_group.attrs["run_id"])
        for name, g in run_group.items():
            chart, gene = name.split("-", 1)
            values = {key: g.attrs[key].item() for key in _FIDELITY_FIELDS if key in g.attrs}
            out[(run_id, int(chart), gene)] = ChartFidelity(
                **values, result_digest=_s(g.attrs["result_digest"]))
    return out
