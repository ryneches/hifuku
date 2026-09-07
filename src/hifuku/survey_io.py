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
import hashlib
import platform
import socket
import subprocess
import sys
import json
from dataclasses import dataclass, field, fields
from pathlib import Path

import h5py
import numpy as np

from hifuku.batch import SurveyTask
from hifuku.constants import MIN_TAXON_OCCUPANCY, TREE_COMPRESSION_LEVEL
from hifuku.digest import cloud_digest, result_digest, run_digest
from hifuku.framework import (
    AlignmentInfo, Framework, _sha256, explain_mismatch, toml_value)

#: The only version :meth:`Survey.load` reads.  Versions 2 to 5 held one run
#: under a chart and had no way to say which framework it belonged to, so a file
#: written under them cannot be read as a framework and a set of runs.
_SCHEMA_VERSION = 6
_FIELD_TYPE = "survey"
_STR_DTYPE = h5py.string_dtype(encoding="utf-8")

#: One row per survey across every run.  A researcher reads this in one call and
#: sorts or filters it without opening a payload, which is what makes two runs of
#: one gene easy to see and to tell apart.
_INDEX_DTYPE = np.dtype([
    ("run", _STR_DTYPE),
    ("label", _STR_DTYPE),
    ("chart", "<i4"),
    ("gene", _STR_DTYPE),
    ("task_digest", "S64"),
    ("result_digest", "S64"),
    ("n_filled", "<i8"),
    ("best_logL", "<f8"),
    ("converged", "?"),
    ("halt_iter", "<i8"),
    ("n_iters", "<i8"),
    ("seed", "<i8"),
    ("cell", "<f8"),
    ("origin", "<f8"),
    ("device", _STR_DTYPE),
    ("wall_seconds", "<f8"),
])


def _git_sha() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True,
            cwd=Path(__file__).parent,
        )
        return out.stdout.strip() if out.returncode == 0 else "unknown"
    except Exception:
        return "unknown"


def _provenance(device: str, author: str | None) -> dict:
    """Run-environment metadata for the ``/provenance`` group."""
    try:
        from hifuku._version import __version__ as hv
    except Exception:
        hv = "unknown"
    import numba
    cuda_version = "cpu"
    if device != "cpu":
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
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "argv": " ".join(sys.argv),
    }


def _s(x) -> str:
    """Convert bytes to string; pass through str."""
    return x.decode("utf-8") if isinstance(x, (bytes, bytearray)) else str(x)


def _resolve_backend(device, gpu_params=None):
    """Map a device name to its backend.

    ``"cuda"`` and ``"gpu"`` select the device backend; ``"cpu"`` selects the
    host backend.  An unknown name raises, so a typo never falls through to the
    host engine without notice.  A device parameter on a host run raises for the
    same reason: a setting that does nothing is worse than an error.
    """
    from hifuku.params import GpuParams
    if device in ("cuda", "gpu"):
        from hifuku.gpu_backend import CudaBackend
        return CudaBackend(GpuParams.resolve(gpu_params or {}))
    if device == "cpu":
        from hifuku.cpu_backend import CpuBackend
        if gpu_params:
            raise ValueError(
                f"gpu_params {sorted(gpu_params)} were given for a cpu run; "
                "they would have no effect")
        return CpuBackend()
    raise ValueError(f"unknown device {device!r}; use 'cuda'/'gpu' or 'cpu'")


@dataclass
class ChartSpec:
    """One chart to survey: three anchor labels and the genes to drop onto it.

    ``genes`` may include labels that are not among ``anchors``: a gene can be
    surveyed on a chart it is not a vertex of.
    """

    anchors: tuple
    genes: list

    def __post_init__(self):
        self.anchors = tuple(self.anchors)
        self.genes = list(self.genes)
        if len(self.anchors) != 3:
            raise ValueError(
                f"a chart needs three anchors, got {len(self.anchors)}: "
                f"{list(self.anchors)}")
        if len(set(self.anchors)) != 3:
            raise ValueError(
                f"a chart needs three distinct anchors, got {list(self.anchors)}")


@dataclass
class SurveyPlan:
    """A declarative survey: the alignment pool, the charts, and the parameters.

    The plan is the same object as the plan file.  :meth:`from_toml` and
    :meth:`to_toml` round-trip it, so a run is reproducible and shareable as one
    small text file.

    The plan validates its own labels at construction.  Every anchor and every
    gene must name an entry of ``sequence_alignments``, and a chart must name
    three distinct anchors, so a typo raises where the user wrote it.

    Attributes
    ----------
    sequence_alignments : dict
        Label to alignment path.  The ``[alignments]`` table of the plan file.
    charts : list[ChartSpec]
        The charts to survey.
    model : str
        Substitution model name, or ``"auto"``.
    w : float
        Topology weight of the tree metric, in [0, 1].
    min_occupancy : float
        The fraction of a gene's alignment a taxon must carry to enter that
        gene's tree.  A taxon carrying nothing is left out whatever this says.
        Raise it when a gene warns that its distances are capped, which usually
        means some taxa overlap the rest on too little of the alignment.
    description : str
        Free text stored with the survey.
    params : dict
        Overrides for :class:`~hifuku.params.ArchiveParams`, keyed by field
        name.  A field that no layer names keeps its default.
    gpu_params : dict
        Overrides for :class:`~hifuku.params.GpuParams`.  A device value on a
        host run raises, so a setting cannot be quietly ignored.
    """

    sequence_alignments: dict          # label -> alignment path
    charts: list                       # list[ChartSpec]
    model: str = "LG"
    w: float = 0.5
    min_occupancy: float = MIN_TAXON_OCCUPANCY
    description: str = ""
    params: dict = field(default_factory=dict)
    gpu_params: dict = field(default_factory=dict)

    def __post_init__(self):
        from hifuku.params import ArchiveParams, GpuParams
        self.charts = [c if isinstance(c, ChartSpec) else ChartSpec(**c)
                       for c in self.charts]
        known = set(self.sequence_alignments)
        for i, chart in enumerate(self.charts):
            for label in chart.anchors:
                if label not in known:
                    raise ValueError(
                        f"chart {i} names anchor {label!r}, which is not in "
                        f"alignments; known labels are {sorted(known)}")
            for label in chart.genes:
                if label not in known:
                    raise ValueError(
                        f"chart {i} names gene {label!r}, which is not in "
                        f"alignments; known labels are {sorted(known)}")
        # Reject an unknown parameter name here, where the user wrote it.
        ArchiveParams.resolve(self.params)
        GpuParams.resolve(self.gpu_params)

    @classmethod
    def from_toml(cls, path) -> "SurveyPlan":
        """Read a plan file.

        The file holds ``description``, ``model`` and ``w`` at the top level, an
        ``[alignments]`` table of label to path, optional ``[params]`` and
        ``[gpu]`` tables, and one ``[[charts]]`` table per chart.
        """
        import tomllib
        with open(path, "rb") as fh:
            raw = tomllib.load(fh)
        return cls(
            sequence_alignments=dict(raw.get("alignments", {})),
            charts=[ChartSpec(anchors=tuple(c["anchors"]), genes=list(c["genes"]))
                    for c in raw.get("charts", [])],
            model=raw.get("model", "LG"),
            w=float(raw.get("w", 0.5)),
            min_occupancy=float(raw.get("min_occupancy",
                                        MIN_TAXON_OCCUPANCY)),
            description=raw.get("description", ""),
            params=dict(raw.get("params", {})),
            gpu_params=dict(raw.get("gpu", {})),
        )

    def to_toml(self, path) -> None:
        """Write the plan file that :meth:`from_toml` reads."""
        fmt = toml_value

        lines = [f"description = {json.dumps(self.description)}",
                 f"model = {json.dumps(self.model)}",
                 f"w = {self.w!r}",
                 f"min_occupancy = {self.min_occupancy!r}", ""]
        if self.params:
            lines.append("[params]")
            lines += [f"{k} = {fmt(v)}" for k, v in sorted(self.params.items())]
            lines.append("")
        if self.gpu_params:
            lines.append("[gpu]")
            lines += [f"{k} = {fmt(v)}" for k, v in sorted(self.gpu_params.items())]
            lines.append("")
        lines.append("[alignments]")
        lines += [f"{k} = {json.dumps(str(v))}"
                  for k, v in self.sequence_alignments.items()]
        for chart in self.charts:
            lines += ["", "[[charts]]",
                      f"anchors = {json.dumps(list(chart.anchors))}",
                      f"genes   = {json.dumps(list(chart.genes))}"]
        Path(path).write_text("\n".join(lines) + "\n")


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
class Ordination:
    """One stored embedding of a survey's cloud, with its provenance.

    ``X[i]`` belongs to ``survey.cloud()[i]``.  That correspondence is by
    position alone, so the record carries ``n_points`` and ``cloud_digest``,
    a digest of the ``(gene, chart, i, j)`` identity of every point.
    :meth:`Survey.load` checks both, which turns a survey that gained a chart
    into a raised error rather than a figure with the labels shuffled.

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
    cloud_digest : str
        SHA-256 over the identities of those points.
    """

    label: str
    method: str
    params: dict
    X: np.ndarray
    faithfulness: object
    created: str
    n_points: int
    cloud_digest: str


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
    """

    gene: str
    archive: object                 # EliteArchive
    chart: int = 0
    task_digest: str = ""
    result_digest: str = ""
    history: np.ndarray = field(default_factory=lambda: np.zeros((0, 5)))
    converged: bool = False
    halt_iter: int = -1
    model: str = ""
    n_iters: int = 0
    seed: int = 0
    device: str = "cpu"
    #: Elapsed seconds this gene took.
    wall_seconds: float = 0.0
    #: Seconds this gene held a processor, user and system together.  Read
    #: against ``wall_seconds``: a gene that holds a processor for as long as it
    #: runs is held up by the host, and a gene whose processor time falls well
    #: below its elapsed time waits on something else.
    cpu_seconds: float = 0.0
    #: Seconds between the first and last device call, and zero on a host run.
    device_seconds: float = 0.0

    @property
    def cell(self) -> float:
        """Niche side of the grid this survey filled."""
        return float(self.archive.cell)

    @property
    def origin(self) -> float:
        """Grid origin of the archive this survey filled."""
        return float(self.archive.origin)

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
            newicks=[arch.tree_at(k).as_newick() for k in keys],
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
        for record in self.surveys:
            if not record.result_digest:
                record.stamp_result()
        if not self.run_id:
            self.run_id = run_digest(
                framework_digest=self.framework_digest,
                task_digests=[r.task_digest for r in self.surveys],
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

    def __init__(self, framework, runs=None, *, description="",
                 ordinations=None, provenance=None):
        self.framework = framework
        self.runs = list(runs or [])                 # list[Run]
        self.description = description
        self.ordinations = list(ordinations or [])   # list[Ordination]
        #: How this file itself came to be, as distinct from how a run did.
        self.provenance = dict(provenance or {})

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

    # -- the runs -----------------------------------------------------------

    def run_by_id(self, run_id: str):
        """The run with this id."""
        for run in self.runs:
            if run.run_id == run_id:
                return run
        raise KeyError(
            f"this survey holds no run {run_id!r}; it holds "
            f"{[r.run_id for r in self.runs]}")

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
        """Seconds spent inside the device engine, and zero on a host run."""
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
        """The recorded steps as a table, longest first, for a person to read."""
        timing = self.timing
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
        the whole cloud uses one normalization.  A chart carries its own
        ``CBSMetric``, whose weight ``w`` comes from
        that chart alone, so this is not the metric of any one chart.
        """
        from hifuku.anchor_triangle import CBSMetric
        return CBSMetric(w=self.metric_w)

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

    def frame(self, backend="pandas"):
        """Tidy frame of every elite niche across every run.

        Columns: ``run, gene, chart, i, j, lam1, lam2, logL, z``.  The run is a
        column because two runs of one gene fill the same niches with different
        trees, and a frame without it would silently stack them.
        """
        rows = []
        for run, rec in self.records():
            arch = rec.archive
            for key in arch.keys:
                lam1, lam2 = arch.niche_center(key)
                elite = arch.elites[key]
                rows.append((run.run_id, rec.gene, rec.chart, key[0], key[1],
                             lam1, lam2, elite.logL, elite.z))
        cols = ["run", "gene", "chart", "i", "j", "lam1", "lam2", "logL", "z"]
        if backend == "polars":
            import polars as pl
            return pl.DataFrame(rows, schema=cols, orient="row")
        import pandas as pd
        return pd.DataFrame(rows, columns=cols)

    def cloud(self):
        """Union of every elite tree across every run, each with its provenance.

        Returns a list of :class:`CloudPoint`.
        """
        pts = []
        for run, rec in self.records():
            arch = rec.archive
            for key in arch.keys:
                elite = arch.elites[key]
                pts.append(CloudPoint(tree=arch.tree_at(key), gene=rec.gene,
                                      chart=rec.chart, key=key,
                                      logL=elite.logL, z=elite.z,
                                      run_id=run.run_id))
        return pts

    def cloud_identity(self) -> list:
        """The ``(run, gene, chart, i, j)`` of every cloud point, in cloud order.

        This is what an embedding's rows line up with.  :meth:`cloud` builds the
        points in the same order, runs then surveys then niches, so the two
        agree by construction.

        The run is part of the identity.  Two runs of one gene fill the same
        niches with different trees, so without it a cloud of n points would
        carry the same identity as one that dropped a duplicate.
        """
        return [(run.run_id, rec.gene, rec.chart, int(key[0]), int(key[1]))
                for run, rec in self.records()
                for key in rec.archive.keys]

    def cloud_digest(self) -> str:
        """A digest over the runs this survey holds and the points in them.

        Two runs of one batch that filled the same niches give one digest,
        because the digest covers which niches were filled and not what landed
        in them.  Adding a chart or a run changes it, which is the case that
        would otherwise misalign a stored embedding.
        """
        return cloud_digest(run_ids=[r.run_id for r in self.runs],
                            identities=self.cloud_identity())

    def ordination(self, label: str):
        """The stored embedding with this label."""
        for o in self.ordinations:
            if o.label == label:
                return o
        raise KeyError(
            f"no ordination labelled {label!r}; this survey holds "
            f"{[o.label for o in self.ordinations]}")

    def add_ordination(self, X, *, label: str, method: str, params=None,
                       faithfulness=None):
        """Keep an embedding of this survey's cloud.

        Fills in the point count and the cloud digest, so a later load can tell
        whether the survey still matches the embedding.

        Parameters
        ----------
        X : numpy.ndarray
            ``(n, dim)`` coordinates, one row per cloud point in cloud order.
        label : str
            A name, unique within this survey.
        method : str
            How the embedding was produced.
        params : dict, optional
            What the method was given.
        faithfulness : Faithfulness, optional
            The score of this embedding.

        Returns
        -------
        Ordination
        """
        X = np.asarray(X, dtype=np.float64)
        n = len(self.cloud_identity())
        if X.ndim != 2 or X.shape[0] != n:
            raise ValueError(
                f"the embedding has {X.shape[0]} rows and the cloud holds {n} "
                "points; they line up by position")
        if any(o.label == label for o in self.ordinations):
            raise ValueError(f"this survey already holds an ordination "
                             f"labelled {label!r}")
        record = Ordination(
            label=label, method=method, params=dict(params or {}), X=X,
            faithfulness=faithfulness,
            created=datetime.datetime.now(datetime.timezone.utc).isoformat(),
            n_points=n, cloud_digest=self.cloud_digest())
        self.ordinations.append(record)
        return record

    def save(self, path, *, device="cpu", author=None) -> None:
        """Write the whole survey to an HDF5 file, replacing what is there.

        Use :meth:`append_run` to add one run to a file that already holds this
        framework.  This rewrites every payload, which at GTDB scale is tens of
        gigabytes, so the cheap path is asked for by name rather than guessed
        at.
        """
        with h5py.File(path, "w") as f:
            f.attrs["schema_version"] = _SCHEMA_VERSION
            f.attrs["field_type"] = _FIELD_TYPE
            f.attrs["metric"] = "normalized_branch_score"
            f.attrs["self_contained"] = True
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
            _write_index(f, self.runs)
            _write_ordinations(f, self.ordinations)

    def append_run(self, path, run) -> None:
        """Add one run to a file that already holds this framework.

        The framework in the file is authoritative.  A run made in another
        framework is refused, with the diagnosis rather than the two digests,
        because that is the check the framework digest exists to make.

        Nothing already in the file is read or rewritten.  A project file grown
        over months stays cheap to add a gene to.
        """
        with h5py.File(path, "a") as f:
            stored = _s(f["framework"].attrs["digest"])
            if run.framework_digest != stored:
                raise ValueError(
                    "this run was made in a different framework:\n"
                    + explain_mismatch(Framework.read(f["framework"]),
                                       self.framework))
            runs = f["runs"]
            if run.group_name in runs:
                raise ValueError(
                    f"{path} already holds a run named {run.group_name!r}; a "
                    "run identifies itself by its framework, its work and its "
                    "provenance, so this is the same run twice")
            _write_run(runs, run)
            self.runs.append(run)
            del f["index"]
            _write_index(f, self.runs)

    def index(self) -> np.ndarray:
        """One row per survey across every run, as a structured array.

        Columns: run, label, chart, gene, both digests, ``n_filled``,
        ``best_logL``, ``converged``, ``halt_iter``, ``n_iters``, ``seed``,
        ``cell``, ``origin``, ``device`` and ``wall_seconds``.

        This is how a reader tells two runs of one gene apart without opening a
        payload.  ``cell`` is here so that a coarse sketch is recognizable at a
        glance beside a fine survey of the same gene.
        """
        return _index_of(self.runs)

    @classmethod
    def load(cls, path) -> "Survey":
        """Reconstruct a Survey from a file (the inverse of :meth:`save`).

        A file holding a framework and no runs loads to a survey with no runs.
        That is a coordinate system nobody has surveyed in yet, which is a
        normal state of a project file rather than an error.
        """
        with h5py.File(path, "r") as f:
            version = int(f.attrs.get("schema_version", 0))
            if version != _SCHEMA_VERSION:
                raise ValueError(
                    f"unsupported schema_version {version} in {path}; this "
                    f"build reads version {_SCHEMA_VERSION}. Versions 2 to 5 "
                    "held one run under a chart and recorded no framework, so "
                    "a file written under them has to be surveyed again")
            description = _s(f.attrs.get("description", ""))
            provenance = {k: _s(v) for k, v in f["provenance"].attrs.items()}
            framework = Framework.read(f["framework"])
            runs = [_read_run(f["runs"][name], framework)
                    for name in sorted(f["runs"])]

        survey = cls(framework=framework, runs=runs, description=description,
                     provenance=provenance)
        survey.ordinations = _read_ordinations(path, survey)
        return survey


class SurveyRun:
    """One prepared survey: the shared context, the work units, and the results.

    :meth:`prepare` builds the namespace, the NJ tree of every alignment and the
    ``AnchorTriangle`` of every chart before any survey runs, so a bad triangle
    on the fourth chart raises in seconds.

    ``prepare`` is a function of the plan.  A worker on another host rebuilds
    the same context from the same paths, which ``AlignmentInfo`` records with a
    SHA-256 digest.

        plan = SurveyPlan.from_toml("ncldv.toml")
        run  = SurveyRun.prepare(plan, device="cuda")
        for task in run.tasks:
            run.execute(task)
        run.survey().save("ncldv.h5")
    """

    def __init__(self, plan, device, backend, taxon_table, alignments,
                 alns, njs, model, model_label, triangles, params, clock=None):
        from hifuku.timing import RunClock
        #: What each step of the run cost.  :meth:`prepare` fills the spans that
        #: build the charts, and :meth:`execute` adds one span per gene.
        self.clock = clock if clock is not None else RunClock(device=device)
        self._started = datetime.datetime.now(
            datetime.timezone.utc).isoformat()
        self.plan = plan
        self.device = device
        self.backend = backend
        self.taxon_table = taxon_table
        self.alignments = alignments        # list[AlignmentInfo]
        self.params = params
        self._alns = alns
        self._njs = njs
        self._model = model
        self._model_label = model_label
        self._triangles = triangles         # list[AnchorTriangle], one per chart
        self._records = {}                  # (chart, gene) -> SurveyRecord
        self.tasks = [SurveyTask(chart=ci, gene=gene,
                                 digest=self._digest(ci, gene))
                      for ci, spec in enumerate(plan.charts)
                      for gene in spec.genes]

    @classmethod
    def prepare(cls, plan, *, device="gpu", backend=None) -> "SurveyRun":
        """Build the shared context and validate every chart.

        ``backend`` defaults to the host or device backend that ``device``
        names.  Inject one to run the orchestration against another engine.
        """
        from hifuku.alignment import load_alignment, peek_seq_type
        from hifuku.anchor_triangle import AnchorTriangle
        from hifuku.cli import _resolve_model
        from hifuku.nj import nj_tree, tree_distances
        from hifuku.params import ArchiveParams, GpuParams
        from hifuku.taxa import TaxonTable

        if backend is None:
            backend = _resolve_backend(device, plan.gpu_params)
        elif plan.gpu_params:
            GpuParams.resolve(plan.gpu_params)

        from hifuku.timing import RunClock

        # The three steps that build the charts scale differently, so each one
        # gets its own span.  Neighbor joining costs the cube of the taxon count
        # and takes over on a large namespace, where reading the alignments and
        # embedding the triangles do not.
        # The engine wraps its own device work in a timer, and the clock reads
        # it.  An engine without one reports no device time, which is right for
        # the host engine.
        clock = RunClock(device=device,
                         device_work=getattr(backend, "device_work", None)
                         or RunClock().device_work)
        tt = TaxonTable()
        labels = list(plan.sequence_alignments)
        paths = {l: plan.sequence_alignments[l] for l in labels}

        with clock.span("prepare/alignments"):
            alns = {l: load_alignment(str(paths[l]), tt) for l in labels}
            model, model_label = _resolve_model(
                plan.model, peek_seq_type(str(paths[labels[0]])))

        with clock.span("prepare/trees"):
            # The correction reports what it capped, and the survey records it.
            # ``corrected_distances`` is the one place the matrix is built, so
            # these statistics describe the matrix the tree came from.
            occ = plan.min_occupancy
            corrections = {l: tree_distances(alns[l], min_occupancy=occ)[2]
                           for l in labels}
            njs = {l: nj_tree(alns[l], tt, label=l, min_occupancy=occ)
                   for l in labels}

        with clock.span("prepare/digests"):
            alignments = [AlignmentInfo(l, njs[l], str(paths[l]),
                                        _sha256(paths[l]), corrections[l])
                          for l in labels]

        # Every triangle before any survey, so a bad chart reports at once.
        with clock.span("prepare/charts"):
            triangles = []
            for ci, spec in enumerate(plan.charts):
                r = [njs[a] for a in spec.anchors]
                try:
                    triangles.append(
                        AnchorTriangle.from_anchors(r[0], r[1], r[2], w=plan.w))
                except ValueError as exc:
                    raise ValueError(
                        f"chart {ci} with anchors {list(spec.anchors)} is not a "
                        f"usable chart:\n  {exc}") from exc

        params = ArchiveParams.resolve(backend.caps.defaults, plan.params)
        return cls(plan, device, backend, tt, alignments, alns, njs, model,
                   model_label, triangles, params, clock=clock)

    def _digest(self, chart: int, gene: str) -> str:
        """SHA-256 over everything that decides the result of one work unit."""
        spec = self.plan.charts[chart]
        by_label = {a.label: a for a in self.alignments}
        payload = {
            "anchors": [[a, by_label[a].alignment_sha256] for a in spec.anchors],
            "gene": [gene, by_label[gene].alignment_sha256],
            "model": self._model_label,
            "w": self.plan.w,
            "params": {k: getattr(self.params, k) for k in
                       sorted(f.name for f in fields(self.params))},
        }
        blob = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def context(self, task: SurveyTask):
        """The :class:`~hifuku.backend.RunContext` for one work unit."""
        from hifuku.backend import RunContext
        spec = self.plan.charts[task.chart]
        r = [self._njs[a] for a in spec.anchors]
        return RunContext(anchors=(r[0], r[1], r[2]),
                          alignment=self._alns[task.gene], model=self._model,
                          start_trees=[self._njs[task.gene]],
                          triangle=self._triangles[task.chart],
                          taxon_table=self.taxon_table)

    def execute(self, task: SurveyTask, *, monitor=False) -> SurveyRecord:
        """Survey one gene on one chart and keep the record.

        ``monitor`` reaches :func:`~hifuku.driver.run_survey`, which calls it at
        every checkpoint.  A monitor that names ``task`` receives this task.
        """
        from hifuku.driver import run_survey
        with self.clock.span(f"survey/{task.chart}/{task.gene}") as span:
            result = run_survey(self.backend, self.context(task), self.params,
                                monitor=monitor, task=task)
        record = SurveyRecord(
            gene=task.gene, archive=result.archive, history=result.history,
            converged=result.converged, halt_iter=result.halt_iter,
            model=self._model_label, n_iters=self.params.n_iters,
            seed=self.params.seed, device=self.device,
            wall_seconds=span.wall, cpu_seconds=span.cpu,
            device_seconds=span.device)
        self._records[(task.chart, task.gene)] = record
        return record

    def survey(self, *, description="") -> Survey:
        """Assemble the executed records into a :class:`Survey`.

        A chart holds the genes that ran on it, in the order the plan names
        them.  A gene that no call executed is left out.
        """
        charts = []
        for ci, spec in enumerate(self.plan.charts):
            surveys = [self._records[(ci, g)] for g in spec.genes
                       if (ci, g) in self._records]
            charts.append(Chart(triangle=self._triangles[ci],
                                anchors=spec.anchors, surveys=surveys))
        return Survey(taxon_table=self.taxon_table, alignments=self.alignments,
                      charts=charts,
                      description=description or self.plan.description,
                      metric_w=self.plan.w, timing=self.timing())

    def timing(self) -> dict:
        """What the run cost, keyed ``<step>/<clock>``.

        Every span the clock gathered is here, and a ``total`` that adds the
        top-level steps.  Preparation and surveying do not overlap, so adding
        them is meaningful.
        """
        out = {name: float(value) if not name.endswith("/count") else int(value)
               for name, value in self.clock.as_attrs(prefix="").items()}
        out = {name.lstrip("/"): value for name, value in out.items()}
        prepare = self.clock.total("prepare/")
        survey = self.clock.total("survey/")
        for label, span in (("prepare", prepare), ("survey", survey)):
            out[f"{label}/wall"] = float(span.wall)
            out[f"{label}/cpu"] = float(span.cpu)
            out[f"{label}/device"] = float(span.device)
        out["total/wall"] = float(prepare.wall + survey.wall)
        out["total/cpu"] = float(prepare.cpu + survey.cpu)
        out["total/device"] = float(prepare.device + survey.device)
        out["started"] = self._started
        out["finished"] = datetime.datetime.now(
            datetime.timezone.utc).isoformat()
        return out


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
        s.attrs["converged"] = int(rec.converged)
        s.attrs["halt_iter"] = int(rec.halt_iter)
        s.attrs["device"] = rec.device
        s.attrs["model"] = rec.model
        s.attrs["n_iters"] = int(rec.n_iters)
        s.attrs["seed"] = int(rec.seed)
        s.attrs["wall_seconds"] = float(rec.wall_seconds)
        s.attrs["cpu_seconds"] = float(rec.cpu_seconds)
        s.attrs["device_seconds"] = float(rec.device_seconds)
        s.create_dataset("niche_ij",
                         data=np.array(keys, dtype=np.int32).reshape(-1, 2))
        s.create_dataset("logL", data=np.array(
            [arch.elites[k].logL for k in keys], dtype=np.float64))
        s.create_dataset("z", data=np.array(
            [arch.elites[k].z for k in keys], dtype=np.float64))
        s.create_dataset("tree", data=np.array(
            [arch.tree_at(k).as_newick() for k in keys], dtype=object),
            dtype=_STR_DTYPE, compression="gzip",
            compression_opts=TREE_COMPRESSION_LEVEL)
        s.create_dataset("history", data=rec.history.astype(np.float64))


def _read_run(g, framework) -> Run:
    """Read one run group, with its archives laid on the framework's charts."""
    from hifuku.archive import Elite, EliteArchive

    provenance = {k: _s(v) for k, v in g.attrs.items()
                  if k not in ("run_id", "label") and not k.startswith("timing/")}
    timing = {k[len("timing/"):]: (v.item() if hasattr(v, "item") else v)
              for k, v in g.attrs.items() if k.startswith("timing/")}

    surveys = []
    for name in sorted(g["surveys"]):
        s = g["surveys"][name]
        chart = int(s.attrs["chart"])
        tri = framework.charts[chart].triangle
        niche = s["niche_ij"][:]
        logL = s["logL"][:]
        z = s["z"][:]
        newick = s["tree"][:]
        source = {}
        arch = EliteArchive(cell=float(s.attrs["cell"]),
                            origin=float(s.attrs["origin"]), anchors=tri,
                            taxon_table=framework.taxon_table,
                            metric=tri.tree_metric, tree_source=source)
        for row in range(niche.shape[0]):
            key = (int(niche[row, 0]), int(niche[row, 1]))
            arch.elites[key] = Elite(float(logL[row]), None, float(z[row]))
            arch.keys.append(key)
            source[key] = _s(newick[row])
        surveys.append(SurveyRecord(
            gene=_s(s.attrs["gene"]), archive=arch, chart=chart,
            task_digest=_s(s.attrs["task_digest"]),
            result_digest=_s(s.attrs["result_digest"]),
            history=s["history"][:],
            converged=bool(s.attrs["converged"]),
            halt_iter=int(s.attrs["halt_iter"]),
            model=_s(s.attrs["model"]),
            n_iters=int(s.attrs["n_iters"]),
            seed=int(s.attrs["seed"]),
            device=_s(s.attrs["device"]),
            wall_seconds=float(s.attrs["wall_seconds"]),
            cpu_seconds=float(s.attrs["cpu_seconds"]),
            device_seconds=float(s.attrs["device_seconds"])))

    return Run(label=_s(g.attrs["label"]), surveys=surveys,
               provenance=provenance, timing=timing,
               run_id=_s(g.attrs["run_id"]))


def _index_of(runs) -> np.ndarray:
    """The index table for a list of runs."""
    rows = []
    for run in runs:
        for rec in run.surveys:
            arch = rec.archive
            rows.append((run.run_id, run.label, rec.chart, rec.gene,
                         rec.task_digest.encode(), rec.result_digest.encode(),
                         arch.n_filled, arch.best_logL(), rec.converged,
                         rec.halt_iter, rec.n_iters, rec.seed, rec.cell,
                         rec.origin, rec.device, rec.wall_seconds))
    return np.array(rows, dtype=_INDEX_DTYPE)


def _write_index(f, runs) -> None:
    """Write ``/index``, one row per survey across every run."""
    f.create_dataset("index", data=_index_of(runs), dtype=_INDEX_DTYPE)


def _write_ordinations(f, ordinations) -> None:
    """Write the stored embeddings."""
    group = f.create_group("ordinations")
    for i, o in enumerate(ordinations):
        g = group.create_group(str(i))
        g.attrs["label"] = o.label
        g.attrs["method"] = o.method
        g.attrs["created"] = o.created
        g.attrs["n_points"] = int(o.n_points)
        g.attrs["cloud_digest"] = o.cloud_digest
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


def _read_ordinations(path, survey) -> list:
    """Read the stored embeddings and check they still fit the cloud.

    Each embedding records how many points it had and a digest of their
    identities, and a mismatch raises: a survey that gained a chart would
    otherwise return an embedding whose rows belong to different trees.
    """
    from hifuku.ordination import Faithfulness

    out = []
    with h5py.File(path, "r") as f:
        if "ordinations" not in f:
            return out
        group = f["ordinations"]
        digest = survey.cloud_digest()
        n_points = len(survey.cloud_identity())
        for key in sorted(group, key=int):
            g = group[key]
            label = _s(g.attrs["label"])
            stored_points = int(g.attrs["n_points"])
            stored_digest = _s(g.attrs["cloud_digest"])
            if stored_points != n_points or stored_digest != digest:
                raise ValueError(
                    f"the ordination {label!r} in {path} was built against a "
                    f"cloud of {stored_points} points with digest "
                    f"{stored_digest[:12]}, and this survey holds {n_points} "
                    f"points with digest {digest[:12]}; its rows would not line "
                    "up with the cloud")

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
                cloud_digest=stored_digest,
            ))
    return out
