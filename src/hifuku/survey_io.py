"""Read and write elite-archive survey files (HDF5) and their container.

A survey bundles one shared taxon namespace, a pool of sequence alignments (each
with its NJ tree), and a set of charts.  Each chart is an anchor triangle plus the
per-gene elite archives surveyed on it.  A surveyed gene is independent of the
chart's anchors: a gene may be surveyed on a chart it is not a vertex of.

The file is self-contained (schema v2): namespace, alignment pool, the charts and
their surveys with every niche's elite tree, and provenance.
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

from hifuku.constants import MIN_TAXON_OCCUPANCY

_SCHEMA_VERSION = 5
#: Versions :meth:`Survey.load` reads.  A v2 file holds no ordinations, and the
#: notebooks read cached v2 files, so refusing them would break that work.  A v3
#: file holds no distance-correction statistics, and an alignment read from one
#: carries ``correction = None`` rather than a count of nothing, so that a
#: reader can tell an unrecorded run from one that capped no pairs.
_READABLE_SCHEMA_VERSIONS = (2, 3, 4, 5)
_FIELD_TYPE = "survey"
_STR_DTYPE = h5py.string_dtype(encoding="utf-8")


def _sha256(path) -> str:
    """SHA-256 hex digest of a file's bytes."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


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
        def fmt(value):
            if isinstance(value, bool):
                return "true" if value else "false"
            if isinstance(value, str):
                return json.dumps(value)
            if value is None:
                raise ValueError(
                    "a plan file cannot store None; omit the key instead")
            return repr(value)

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


@dataclass(frozen=True)
class SurveyTask:
    """One gene surveyed on one chart: the unit of work.

    The task holds a chart index, a gene label and a digest.  Every field is a
    string or an integer, so the task round-trips through JSON and travels to
    another host as data.

    ``digest`` covers the anchor labels, the gene, its alignment SHA-256, the
    model, the metric weight and every run parameter.  Two runs that would
    produce the same result therefore carry the same key, and a caller resumes
    with ``if task.key() in done: continue``.
    """

    chart: int
    gene: str
    digest: str

    def key(self) -> str:
        """The content digest of this unit of work."""
        return self.digest

    def as_dict(self) -> dict:
        """A plain mapping, ready for JSON."""
        return {"chart": self.chart, "gene": self.gene, "digest": self.digest}


@dataclass
class CloudPoint:
    """One elite tree in the survey cloud, with its provenance."""

    tree: object                    # HifukuTree (materialized)
    gene: str
    chart: int
    key: tuple
    logL: float
    z: float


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
class AlignmentInfo:
    """One member of a survey's alignment pool: a label, its NJ tree, the
    alignment file it came from, and what the distance correction did.

    ``correction`` is a :class:`~hifuku.nj.DistanceCorrectionStats`, or None for
    a record read from a file written before the statistics were kept.  A pair
    the correction could not invert was capped, and the capped value is neither
    that pair's distance nor an additive estimate of it, so the count and the
    distances it sits among are what a reader needs to judge the tree.
    """

    label: str
    nj_tree: object                 # HifukuTree
    alignment_path: str = ""
    alignment_sha256: str = ""
    correction: object = None       # DistanceCorrectionStats | None


@dataclass
class SurveyRecord:
    """One gene surveyed on one chart: the elite archive and the run's metadata.

    ``gene`` is the surveyed alignment's label, independent of the chart anchors.
    """

    gene: str
    archive: object                 # EliteArchive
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


class Chart:
    """One chart: its ``AnchorTriangle``, the three anchor labels, and the surveys
    (one per surveyed gene) run on it."""

    def __init__(self, triangle, anchors, surveys):
        self.triangle = triangle
        self.anchors = tuple(anchors)          # three alignment labels
        self.surveys = list(surveys)           # list[SurveyRecord]
        self._by_gene = {r.gene: r for r in self.surveys}

    @property
    def genes(self):
        """Surveyed gene labels, in survey order."""
        return [r.gene for r in self.surveys]

    def archive(self, gene):
        """EliteArchive for a surveyed gene by label."""
        return self._by_gene[gene].archive

    def record(self, gene):
        """SurveyRecord for a surveyed gene by label."""
        return self._by_gene[gene]


class Survey:
    """A survey: a shared taxon namespace, an alignment pool, and charts.

    Construct one directly, or with :meth:`run`.  ``save`` and ``load`` are a
    plain, predictable round trip; they always do the same thing and hold no
    resume or caching logic (that lives in the caller).
    """

    def __init__(self, taxon_table, alignments, charts, *, description="",
                 metric_w=0.5, provenance=None, ordinations=None, timing=None):
        self.taxon_table = taxon_table
        self.alignments = list(alignments)     # list[AlignmentInfo], the pool
        self.charts = list(charts)             # list[Chart]
        self.description = description
        self.metric_w = metric_w
        self.provenance = provenance or {}
        self.ordinations = list(ordinations or [])   # list[Ordination]
        #: What each step of the run cost, keyed ``<step>/<clock>``.  A survey
        #: written before the run carried a clock holds an empty mapping, so a
        #: reader gets zero rather than an error.
        self.timing = dict(timing or {})
        self._by_label = {a.label: a for a in self.alignments}

    @property
    def started(self) -> str:
        """When the run began, or the empty string on a survey without timing."""
        return str(self.timing.get("started", ""))

    @property
    def finished(self) -> str:
        """When the run ended, or the empty string on a survey without timing."""
        return str(self.timing.get("finished", ""))

    @property
    def wall_seconds(self) -> float:
        """Elapsed seconds the whole run took, preparation included."""
        return float(self.timing.get("total/wall", 0.0))

    @property
    def cpu_seconds(self) -> float:
        """Processor seconds the whole run held, user and system together.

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
        records = [rec for chart in self.charts for rec in chart.surveys]
        seconds = sum(rec.wall_seconds for rec in records)
        # A survey that halted made halt_iter variations.  One that ran to its
        # budget never set a halt, and made the whole budget.
        variations = sum(rec.halt_iter if rec.halt_iter > 0 else rec.n_iters
                         for rec in records)
        return (variations / seconds) if seconds > 0.0 else 0.0

    def timing_report(self) -> str:
        """The recorded steps as a table, longest first, for a person to read."""
        steps = sorted(
            {k.rsplit("/", 1)[0] for k in self.timing if k.endswith("/wall")},
            key=lambda s: -float(self.timing.get(f"{s}/wall", 0.0)))
        if not steps:
            return "this survey carries no timing"
        width = max(len(s) for s in steps)
        lines = [f"{'step':>{width}}  {'wall s':>9} {'cpu s':>9} {'device s':>9}"]
        for step in steps:
            lines.append(
                f"{step:>{width}}  {self.timing.get(f'{step}/wall', 0.0):9.2f} "
                f"{self.timing.get(f'{step}/cpu', 0.0):9.2f} "
                f"{self.timing.get(f'{step}/device', 0.0):9.2f}")
        return "\n".join(lines)

    @property
    def n_taxa(self):
        return len(self.taxon_table)

    @classmethod
    def run(cls, plan, *, device="gpu", backend=None, description="",
            monitor=False) -> "Survey":
        """Run every (chart, gene) survey in ``plan`` and return the Survey.

        This is :class:`SurveyRun` with the loop written out.  Call
        ``SurveyRun`` directly to watch a run, to skip finished work, or to send
        a task to another host.
        """
        run = SurveyRun.prepare(plan, device=device, backend=backend)
        for task in run.tasks:
            run.execute(task, monitor=monitor)
        return run.survey(description=description)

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

    def alignment(self, label):
        """AlignmentInfo for a pool label."""
        return self._by_label[label]

    def archive(self, gene, chart=0):
        """EliteArchive for a surveyed gene on a chart (index or Chart)."""
        c = chart if isinstance(chart, Chart) else self.charts[chart]
        return c.archive(gene)

    def frame(self, backend="pandas"):
        """Tidy frame of every elite niche across all charts and surveys.

        Columns: ``gene, chart, i, j, lam1, lam2, logL, z``.
        """
        rows = []
        for ci, chart in enumerate(self.charts):
            for rec in chart.surveys:
                arch = rec.archive
                for key in arch.keys:
                    lam1, lam2 = arch.niche_center(key)
                    elite = arch.elites[key]
                    rows.append((rec.gene, ci, key[0], key[1],
                                 lam1, lam2, elite.logL, elite.z))
        cols = ["gene", "chart", "i", "j", "lam1", "lam2", "logL", "z"]
        if backend == "polars":
            import polars as pl
            return pl.DataFrame(rows, schema=cols, orient="row")
        import pandas as pd
        return pd.DataFrame(rows, columns=cols)

    def cloud(self):
        """Union of every elite tree across all charts, each with ``(gene, chart)``
        provenance.  Returns a list of :class:`CloudPoint`."""
        pts = []
        for ci, chart in enumerate(self.charts):
            for rec in chart.surveys:
                arch = rec.archive
                for key in arch.keys:
                    elite = arch.elites[key]
                    pts.append(CloudPoint(tree=arch.tree_at(key), gene=rec.gene,
                                          chart=ci, key=key,
                                          logL=elite.logL, z=elite.z))
        return pts

    def cloud_identity(self) -> list:
        """The ``(gene, chart, i, j)`` of every cloud point, in cloud order.

        This is what an embedding's rows line up with.  :meth:`cloud` builds the
        points in the same order, charts then surveys then niches, so the two
        agree by construction.
        """
        return [(rec.gene, ci, int(key[0]), int(key[1]))
                for ci, chart in enumerate(self.charts)
                for rec in chart.surveys
                for key in rec.archive.keys]

    def cloud_digest(self) -> str:
        """SHA-256 over :meth:`cloud_identity`.

        Two runs of one plan give one digest, because the digest covers which
        niches were filled and not what landed in them.  Adding a chart changes
        it, which is the case that would otherwise misalign a stored embedding.
        """
        blob = json.dumps(self.cloud_identity(), separators=(",", ":"))
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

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
        """Write the survey to a schema-v2 HDF5 file."""
        from hifuku.anchor_triangle import triangle_quality

        label_to_idx = {a.label: i for i, a in enumerate(self.alignments)}
        with h5py.File(path, "w") as f:
            f.attrs["schema_version"] = _SCHEMA_VERSION
            f.attrs["field_type"] = _FIELD_TYPE
            f.attrs["metric"] = "normalized_branch_score"
            f.attrs["metric_w"] = float(self.metric_w)
            f.attrs["n_alignments"] = len(self.alignments)
            f.attrs["n_charts"] = len(self.charts)
            f.attrs["created"] = datetime.datetime.now(
                datetime.timezone.utc).isoformat()
            f.attrs["description"] = self.description

            f.create_dataset("namespace/taxa",
                             data=np.array(self.taxon_table.labels, dtype=object),
                             dtype=_STR_DTYPE)

            for i, a in enumerate(self.alignments):
                g = f.create_group(f"sequence_alignments/{i}")
                g.attrs["label"] = a.label
                g.attrs["alignment_path"] = str(a.alignment_path or "")
                g.attrs["alignment_sha256"] = a.alignment_sha256 or ""
                g.create_dataset("nj_newick", data=a.nj_tree.as_newick(),
                                 dtype=_STR_DTYPE)
                # What the distance correction did before neighbor joining ran.
                # A capped pair is neither its own distance nor an additive
                # estimate of it, so the count, the pairs, and the distances the
                # cap sits among are recorded for a reader to judge.
                s = a.correction
                if s is not None:
                    k = g.create_group("distance_correction")
                    k.attrs["model"] = s.model
                    k.attrs["p_saturating"] = float(s.p_saturating)
                    k.attrs["n_taxa"] = int(s.n_taxa)
                    k.attrs["n_taxa_dropped"] = int(s.n_taxa_dropped)
                    k.attrs["n_pairs"] = int(s.n_pairs)
                    k.attrs["n_saturated"] = int(s.n_saturated)
                    k.attrs["cap"] = float(s.cap)
                    k.attrs["d_median"] = float(s.d_median)
                    k.attrs["d_p95"] = float(s.d_p95)
                    k.attrs["d_max"] = float(s.d_max)
                    k.create_dataset(
                        "saturated_pairs",
                        data=np.asarray(s.saturated_pairs, dtype=np.int32)
                        .reshape(-1, 2))

            for ci, chart in enumerate(self.charts):
                tri = chart.triangle
                m = tri.tree_metric
                c = f.create_group(f"charts/{ci}")
                c.attrs["anchor_alignment_indices"] = np.array(
                    [label_to_idx[l] for l in chart.anchors], dtype=np.int32)
                c.attrs["metric_w"] = float(m.w)
                arch0 = chart.surveys[0].archive
                c.attrs["cell"] = float(arch0.cell)
                c.attrs["origin"] = float(arch0.origin)
                Q, _, _ = triangle_quality(tri.P1, tri.P2, tri.P3)
                c.attrs["Q"] = float(Q)
                c.create_dataset("P", data=np.stack(
                    [tri.P1, tri.P2, tri.P3]).astype(np.float64))
                c.create_dataset("dist", data=tri.dist.astype(np.float64))
                c.create_dataset("qual", data=tri.qual.astype(np.float64))

                for si, rec in enumerate(chart.surveys):
                    arch = rec.archive
                    keys = list(arch.keys)
                    s = c.create_group(f"surveys/{si}")
                    s.attrs["alignment_index"] = label_to_idx[rec.gene]
                    s.attrs["gene"] = rec.gene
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
                    niche = np.array(keys, dtype=np.int32).reshape(-1, 2)
                    logL = np.array([arch.elites[k].logL for k in keys],
                                    dtype=np.float64)
                    z = np.array([arch.elites[k].z for k in keys],
                                 dtype=np.float64)
                    newick = np.array([arch.tree_at(k).as_newick() for k in keys],
                                      dtype=object)
                    s.create_dataset("niche_ij", data=niche)
                    s.create_dataset("logL", data=logL)
                    s.create_dataset("z", data=z)
                    s.create_dataset("tree", data=newick, dtype=_STR_DTYPE,
                                     compression="gzip")
                    s.create_dataset("history",
                                     data=rec.history.astype(np.float64))

            group = f.create_group("ordinations")
            for oi, o in enumerate(self.ordinations):
                g = group.create_group(str(oi))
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

            prov = f.create_group("provenance")
            for key, val in _provenance(device, author).items():
                prov.attrs[key] = val

            # What the run cost, one attribute per step and clock.  A survey
            # assembled before the run carried a clock writes nothing here, and
            # a reader of such a file gets zero rather than an error.
            timing = f.create_group("timing")
            for key, val in self.timing.items():
                timing.attrs[key] = val

    @classmethod
    def load(cls, path) -> "Survey":
        """Reconstruct a Survey from a schema-v2 file (inverse of :meth:`save`)."""
        from hifuku.taxa import TaxonTable
        from hifuku.tree_io import read_tree
        from hifuku.anchor_triangle import AnchorTriangle, CBSMetric
        from hifuku.archive import Elite, EliteArchive, _set_global_leaf_indices

        with h5py.File(path, "r") as f:
            version = int(f.attrs.get("schema_version", 0))
            if version not in _READABLE_SCHEMA_VERSIONS:
                raise ValueError(
                    f"unsupported schema_version {version} in {path}; this "
                    f"build reads {list(_READABLE_SCHEMA_VERSIONS)}")
            description = _s(f.attrs.get("description", ""))
            metric_w = float(f.attrs["metric_w"])
            provenance = {k: _s(v) for k, v in f["provenance"].attrs.items()}

            tt = TaxonTable()
            for label in f["namespace/taxa"][:]:
                tt.require(_s(label))

            alignments = []
            for i in range(int(f.attrs["n_alignments"])):
                g = f[f"sequence_alignments/{i}"]
                nj = read_tree(_s(g["nj_newick"][()]), tt, from_string=True)
                _set_global_leaf_indices(nj, tt)
                # Absent from a file written before version 4, where None
                # distinguishes a run that did not record this from one that
                # capped no pairs.
                corr = None
                if "distance_correction" in g:
                    from hifuku.nj import DistanceCorrectionStats
                    k = g["distance_correction"]
                    corr = DistanceCorrectionStats(
                        model=_s(k.attrs["model"]),
                        p_saturating=float(k.attrs["p_saturating"]),
                        n_taxa=int(k.attrs["n_taxa"]),
                        # Absent before version 5, where no taxon
                        # was dropped because none were filtered.
                        n_taxa_dropped=int(
                            k.attrs.get("n_taxa_dropped", 0)),
                        n_pairs=int(k.attrs["n_pairs"]),
                        n_saturated=int(k.attrs["n_saturated"]),
                        saturated_pairs=np.asarray(k["saturated_pairs"][()],
                                                   dtype=np.int32)
                        .reshape(-1, 2),
                        cap=float(k.attrs["cap"]),
                        d_median=float(k.attrs["d_median"]),
                        d_p95=float(k.attrs["d_p95"]),
                        d_max=float(k.attrs["d_max"]))
                alignments.append(AlignmentInfo(
                    _s(g.attrs["label"]), nj,
                    _s(g.attrs["alignment_path"]),
                    _s(g.attrs["alignment_sha256"]),
                    corr))

            charts = []
            for ci in range(int(f.attrs["n_charts"])):
                c = f[f"charts/{ci}"]
                aidx = np.asarray(c.attrs["anchor_alignment_indices"])
                anchors = tuple(alignments[int(j)].label for j in aidx)
                r = [alignments[int(j)].nj_tree for j in aidx]
                metric = CBSMetric(w=float(c.attrs["metric_w"]))
                P = c["P"][:]
                tri = AnchorTriangle(P1=P[0], P2=P[1], P3=P[2],
                                     r1=r[0], r2=r[1], r3=r[2],
                                     dist=c["dist"][:], qual=c["qual"][:],
                                     metric=metric)
                cell = float(c.attrs["cell"])
                origin = float(c.attrs["origin"])
                surveys = []
                sgroup = c["surveys"]
                for si in range(len(sgroup)):
                    s = sgroup[str(si)]
                    niche = s["niche_ij"][:]
                    logL = s["logL"][:]
                    z = s["z"][:]
                    newick = s["tree"][:]
                    src = {}
                    arch = EliteArchive(cell=cell, origin=origin, anchors=tri,
                                        taxon_table=tt, metric=metric,
                                        tree_source=src)
                    for row in range(niche.shape[0]):
                        key = (int(niche[row, 0]), int(niche[row, 1]))
                        arch.elites[key] = Elite(float(logL[row]), None,
                                                 float(z[row]))
                        arch.keys.append(key)
                        src[key] = _s(newick[row])
                    surveys.append(SurveyRecord(
                        gene=_s(s.attrs["gene"]), archive=arch,
                        history=s["history"][:],
                        converged=bool(s.attrs["converged"]),
                        halt_iter=int(s.attrs["halt_iter"]),
                        model=_s(s.attrs["model"]),
                        n_iters=int(s.attrs["n_iters"]),
                        seed=int(s.attrs["seed"]),
                        device=_s(s.attrs["device"]),
                        wall_seconds=float(s.attrs.get("wall_seconds", 0.0)),
                        cpu_seconds=float(s.attrs.get("cpu_seconds", 0.0)),
                        device_seconds=float(
                            s.attrs.get("device_seconds", 0.0))))
                charts.append(Chart(triangle=tri, anchors=anchors,
                                    surveys=surveys))

        timing = {}
        with h5py.File(path, "r") as f:
            if "timing" in f:
                timing = {k: (f["timing"].attrs[k].item()
                              if hasattr(f["timing"].attrs[k], "item")
                              else f["timing"].attrs[k])
                          for k in f["timing"].attrs}
        survey = cls(taxon_table=tt, alignments=alignments, charts=charts,
                     description=description, metric_w=metric_w,
                     provenance=provenance, timing=timing)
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


def _read_ordinations(path, survey) -> list:
    """Read the stored embeddings and check they still fit the cloud.

    A v2 file holds no ordinations and returns an empty list.  A v3 file records
    how many points each embedding had and a digest of their identities, and a
    mismatch raises: a survey that gained a chart would otherwise return an
    embedding whose rows belong to different trees.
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
