"""The coordinate system a survey runs inside.

A framework is the set of charts together with everything needed to build them:
the taxon namespace, each alignment with its neighbor-joining tree, each chart's
anchors and geometry, and the settings that fix the coordinates.  Two surveys
built on one framework project into one coordinate system, and
:meth:`Framework.digest` is the key that makes that claim checkable.

The split between this module and a batch of work falls on one question: does
this define a coordinate system, or is it a number produced inside one?  The
substitution model, the metric weight and the occupancy floor decide where the
charts are, so they live here.  The niche size and origin decide how one run
bins the plane those charts define, so they belong to the run.  That is what
lets a short sketch and a deep survey share a framework and meet in one file.

:class:`FrameworkSpec` is the recipe and :class:`Framework` is what building it
produces.  The recipe is small enough to write by hand and to keep beside the
data; the built form costs one neighbor-joining pass per alignment, which runs
to minutes once a pool holds a few thousand taxa, so a batch is handed the built
form rather than rebuilding it.
"""
from __future__ import annotations

import datetime
import getpass
import hashlib
import json
import math
import platform
import socket
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import h5py
import numpy as np

from hifuku.constants import (DEFAULT_METRIC, DIGEST_SCHEME,
                              MIN_TAXON_OCCUPANCY, QUARTET_N, QUARTET_RHO,
                              QUARTET_SALT)
from hifuku.digest import framework_digest
from hifuku.precision.metric import QUARTET_X_STAR
from hifuku.provenance import as_str as _s
from hifuku.provenance import git_sha as _git_sha

_STR_DTYPE = h5py.string_dtype(encoding="utf-8")

#: Provenance fields a mismatch report reads, in the order it names them.  Each
#: is a plausible cause of two frameworks disagreeing on the numbers, ordered by
#: how often it is the one that did.
_MISMATCH_KEYS = ("hifuku_version", "git_sha", "host", "device_arch",
                  "numba_version", "cuda_version", "python_version")


def _sha256(path) -> str:
    """SHA-256 hex digest of a file's bytes."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def toml_value(value) -> str:
    """One TOML scalar, ready to write.

    ``None`` raises rather than being written, because TOML has no null and a
    key omitted is what a reader of these files expects instead.
    """
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        return json.dumps(value)
    if value is None:
        raise ValueError(
            "a TOML file cannot store None; omit the key instead")
    return repr(value)



def search_toml_lines(result) -> list:
    """The ``[search]`` table of a framework whose anchors a search chose.

    A framework is a coordinate system, and which genes anchor it is a fact
    about the framework.  How those genes were picked out of the gene set is a
    fact about the picking, so it is written as its own table rather than as
    part of the recipe.  ``FrameworkSpec`` reads only the tables it models and
    ignores this one, and a framework rewritten from a spec does not carry it:
    the record belongs to the file the search wrote.

    An exhaustive search gets no quantile and no confidence.  Those say how the
    best of a sample ranks among the pools that were not drawn, and an
    exhaustive search drew them all, so a confidence beside it would invite a
    reader to discount a result that needs no discounting.

    Parameters
    ----------
    result : SearchResult
        What :func:`~hifuku.framework_search.search_frameworks` returned.

    Returns
    -------
    list[str]
        Lines to append to :meth:`FrameworkSpec.as_toml_lines`.
    """
    lines = ["", "[search]",
             f"seed = {toml_value(int(result.seed))}",
             f"draws = {toml_value(int(result.draws))}",
             f"exhaustive = {toml_value(bool(result.exhaustive))}"]
    if not result.exhaustive:
        lines += [f"quantile = {toml_value(float(result.quantile))}",
                  f"confidence = {toml_value(float(result.confidence))}"]
    lines += [f"discarded = {toml_value(int(result.discarded))}",
              f"score = {toml_value(float(result.score))}",
              f"heuristic_won = {toml_value(bool(result.heuristic_won))}"]
    # A pool that was discarded has no score, and a key left out is how these
    # files say that.
    if math.isfinite(result.heuristic_score):
        lines.append(
            f"heuristic_score = {toml_value(float(result.heuristic_score))}")
    lines.append(f"loose_frame = {toml_value(bool(result.loose_frame))}")
    return lines


def _device_arch(device: str | None = None) -> str:
    """What the host can compute on, as one string.

    On a machine with a usable device this is the compute capability, because
    that is the thing that decides which kernels run and how they round.  On a
    host without one it is the platform machine string.  For a run on
    ``device="wgsl"`` it is the WebGPU adapter that did the work.  A framework
    records it so that two frameworks which disagree can say whether the
    machines did.
    """
    if device == "wgsl":
        try:
            from hifuku.wgsl.device import adapter_summary
            return adapter_summary()
        except Exception:
            return "unknown"
    try:
        from numba import cuda
        if cuda.is_available():
            major, minor = cuda.get_current_device().compute_capability
            return f"sm_{major}{minor}"
    except Exception:
        pass
    return platform.machine()


def check_label(label: str, kind: str) -> str:
    """A label that can name a group in the survey file, or a refusal.

    Every label in a survey is a name a person reads and a name HDF5 stores, so
    the same two rules apply to all of them: it must not be empty, and it must
    not contain a slash, which would make a subgroup rather than a name.
    """
    if not label:
        raise ValueError(f"a {kind} needs a label; pass one or leave it unset "
                         "so that one is derived")
    if "/" in label:
        raise ValueError(
            f"the {kind} label {label!r} contains a slash, and a label names a "
            "group in the survey file; rename it or pass an explicit label")
    return label


def chart_label(anchors) -> str:
    """The name a chart carries when its caller gives it none.

    Three anchors joined, which is what a reader recognizes a chart by and what
    they would have written themselves.  It is a name and nothing more: the
    framework digest does not cover it, so renaming a chart leaves the
    coordinates it defines unchanged.
    """
    return "+".join(anchors)


def _timing_attrs(clock) -> dict:
    """What each step cost, keyed ``<step>/<clock>``, with a total.

    The four steps scale differently: neighbor joining costs the cube of the
    taxon count and takes over on a large namespace, where reading the
    alignments and embedding the triangles do not.  Recording them separately is
    what lets a reader say where the minutes went rather than only how many
    there were.  The steps do not overlap, so the total is their sum.
    """
    out = {name.lstrip("/"): (int(value) if name.endswith("/count")
                              else float(value))
           for name, value in clock.as_attrs(prefix="").items()}
    total = clock.total("prepare/")
    out["total/wall"] = float(total.wall)
    out["total/cpu"] = float(total.cpu)
    out["total/device"] = float(total.device)
    return out


def _framework_provenance() -> dict:
    """Where and when this framework was built.

    A digest says that two frameworks differ and nothing about why.  This is
    what :func:`explain_mismatch` reads to answer that, so every field here is a
    plausible cause of a difference in the numbers.
    """
    try:
        from hifuku._version import __version__ as hv
    except Exception:
        hv = "unknown"
    import numba
    cuda_version = "none"
    try:
        from numba import cuda
        if cuda.is_available():
            cuda_version = str(cuda.runtime.get_version())
    except Exception:
        cuda_version = "unknown"
    return {
        "built": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "author": getpass.getuser(),
        "host": socket.gethostname(),
        "os": platform.platform(),
        "python_version": platform.python_version(),
        "numba_version": numba.__version__,
        "cuda_version": cuda_version,
        "device_arch": _device_arch(),
        "hifuku_version": hv,
        "git_sha": _git_sha(),
    }


@dataclass
class AlignmentInfo:
    """One member of a framework's alignment pool: a label, its NJ tree, the
    alignment file it came from, and what the distance correction did.

    ``alignment_path`` is where the file was when the framework was built, and
    ``alignment_sha256`` is the digest of its bytes, which identifies the
    alignment wherever the file is now.  ``source`` holds those bytes.  A
    framework built here, or read from a survey file that holds them, has
    them.  A framework read from a survey file written before survey files held
    them has ``None``, and :func:`alignment_source` finds the file by its
    digest.

    ``correction`` is a :class:`~hifuku.nj.DistanceCorrectionStats`.  A pair the
    correction could not invert was capped, and the capped value is neither that
    pair's distance nor an additive estimate of it, so the count and the
    distances it sits among are what a reader needs to judge the tree.
    """

    label: str
    nj_tree: object                 # HifukuTree
    alignment_path: str = ""
    alignment_sha256: str = ""
    correction: object = None       # DistanceCorrectionStats | None
    source: bytes | None = None


#: The environment variable that names folders to search for an alignment by
#: its digest, separated as in ``PATH``.
DATA_PATH_VARIABLE = "HIFUKU_DATA"


def alignment_source(info: AlignmentInfo, *, paths=(), data_dirs=()) -> bytes:
    """The bytes of one alignment of a framework, checked against its digest.

    The bytes come from the first of these that holds them:

    1. ``info.source``, the bytes a survey file holds.
    2. The file at ``info.alignment_path``, then at each of ``paths``.
    3. A file in one of ``data_dirs``, or of the folders that the environment
       variable ``HIFUKU_DATA`` names, searched with their subfolders: first
       the files with the recorded file name, then the files with its
       extension.

    Every candidate must digest to ``info.alignment_sha256``, so a file that
    has moved is found and a file that has changed is not taken.

    Raises
    ------
    ValueError
        The held bytes do not match the digest, or no candidate does.  The
        message names the digest, each path tried, and the environment
        variable.
    """
    import os

    want = info.alignment_sha256
    if info.source is not None:
        if want and hashlib.sha256(info.source).hexdigest() != want:
            raise ValueError(
                f"the alignment held for {info.label!r} does not match its "
                f"recorded digest {want[:12]}; the survey file is damaged")
        return info.source
    tried = []
    for path in (info.alignment_path, *paths):
        if not path:
            continue
        p = Path(path)
        if not p.is_file():
            tried.append(f"{p} (missing)")
            continue
        data = p.read_bytes()
        if not want or hashlib.sha256(data).hexdigest() == want:
            return data
        tried.append(f"{p} (different content)")
    folders = [Path(d) for d in data_dirs]
    folders += [Path(d) for d in os.environ.get(DATA_PATH_VARIABLE, "").split(os.pathsep)
                if d]
    found = _find_by_digest(want, Path(info.alignment_path).name, folders) if want else None
    if found is not None:
        return found.read_bytes()
    searched = ", ".join(str(d) for d in folders) or "none"
    raise ValueError(
        f"the alignment {info.label!r} (SHA-256 {want[:12]}) is not held in "
        f"this survey file, and no file with that digest was found. Tried: "
        f"{'; '.join(tried) or 'no path'}. Folders searched: {searched}. Name "
        f"the folder that holds it with the environment variable "
        f"{DATA_PATH_VARIABLE} or with --data")


def _find_by_digest(want: str, name: str, folders) -> Path | None:
    """The first file under ``folders`` whose bytes digest to ``want``: files
    called ``name`` first, then files with its extension."""
    suffix = Path(name).suffix
    patterns = [name] + ([f"*{suffix}"] if suffix else [])
    seen = set()
    for pattern in patterns:
        for folder in folders:
            if not folder.is_dir():
                continue
            for p in sorted(folder.rglob(pattern)):
                if p in seen or not p.is_file():
                    continue
                seen.add(p)
                if _sha256(p) == want:
                    return p
    return None


@dataclass
class FrameworkChart:
    """One chart: three anchor labels and the triangle they embed.

    The anchor order is kept as the chart was built with, because that order
    fixes which corner of the triangle is which.

    ``label`` is what a reader selects the chart by.  Unset, it is the three
    anchors joined.  It names the chart and nothing else: a chart is identified
    within a framework by its position, which is what a batch and every stored
    niche refer to, so renaming one moves nothing.
    """

    anchors: tuple
    triangle: object                # AnchorTriangle
    label: str = ""

    def __post_init__(self):
        self.anchors = tuple(self.anchors)
        self.label = check_label(self.label or chart_label(self.anchors),
                                 "chart")


@dataclass(frozen=True)
class FrameworkSpec:
    """The recipe for a framework: which alignments, which charts, what settings.

    The spec validates its own labels at construction, so a typo raises where
    the user wrote it rather than after several minutes of neighbor joining.

    Attributes
    ----------
    alignments : dict
        Label to alignment path.  A label names an HDF5 group in the survey
        file, so it may not contain a slash.
    charts : list of tuple
        Each chart as three distinct anchor labels, in the order that fixes
        which corner is which.
    chart_labels : list of str
        A name per chart, in the same order.  Shorter than ``charts``, or
        holding an empty string, means the rest are derived from the anchors,
        so a caller who wants to name one chart need not name them all.  After
        construction this is always as long as ``charts`` and every entry is
        filled.
    model : str
        Substitution model name, or ``"auto"``.
    w : float
        Topology weight of the tree metric, in [0, 1].
    min_occupancy : float
        The fraction of a gene's alignment a taxon must carry to enter that
        gene's tree.  A taxon carrying nothing is left out whatever this says.
    metric : str
        The tree metric, ``"branch_score"`` or ``"quartet"``.  ``w`` applies
        to the branch score only.
    quartet_rho, quartet_n, quartet_salt
        The rate weight, the sample size and the salt of the sample seed of
        the quartet metric.  They are read only when ``metric`` is
        ``"quartet"``.
    quartet_k : float or None
        The scale constant k_F of the quartet metric.  The chart search
        computes it from the anchor tree of every gene with
        ``QuartetMetric.from_anchors`` and puts it here, so that
        ``Framework.build`` uses the same value and does not compute it
        again.  None makes ``Framework.build`` compute it.
    """

    alignments: dict
    charts: list
    model: str = "LG"
    w: float = 0.5
    min_occupancy: float = MIN_TAXON_OCCUPANCY
    chart_labels: list = field(default_factory=list)
    metric: str = DEFAULT_METRIC
    quartet_rho: float = QUARTET_RHO
    quartet_n: int = QUARTET_N
    quartet_salt: int = QUARTET_SALT
    quartet_k: float | None = None

    def __post_init__(self):
        if self.metric not in ("branch_score", "quartet"):
            raise ValueError(f"unknown tree metric {self.metric!r}; use "
                             f"'branch_score' or 'quartet'")
        k = self.quartet_k
        if k is not None and not (math.isfinite(k) and k > 0.0):
            raise ValueError(f"the quartet scale constant must be finite and "
                             f"greater than zero, and this one is {k!r}")
        object.__setattr__(self, "alignments", dict(self.alignments))
        object.__setattr__(self, "charts",
                           [tuple(c) for c in self.charts])
        given = list(self.chart_labels)
        given += [""] * (len(self.charts) - len(given))
        resolved = [check_label(given[i] or chart_label(anchors), "chart")
                    for i, anchors in enumerate(self.charts)]
        if len(set(resolved)) != len(resolved):
            raise ValueError(
                f"two charts share the label {sorted(resolved)}; a label picks "
                "one chart out of a framework, so it has to name one")
        object.__setattr__(self, "chart_labels", resolved)
        for label in self.alignments:
            if "/" in label:
                raise ValueError(
                    f"the alignment label {label!r} contains a slash, and a "
                    "label names a group in the survey file; rename it or pass "
                    "an explicit label")
        known = set(self.alignments)
        for i, anchors in enumerate(self.charts):
            if len(anchors) != 3:
                raise ValueError(
                    f"chart {i} needs three anchors, got {len(anchors)}: "
                    f"{list(anchors)}")
            if len(set(anchors)) != 3:
                raise ValueError(
                    f"chart {i} needs three distinct anchors, got "
                    f"{list(anchors)}")
            for label in anchors:
                if label not in known:
                    raise ValueError(
                        f"chart {i} names anchor {label!r}, which is not in "
                        f"alignments; known labels are {sorted(known)}")

    @classmethod
    def from_toml(cls, path) -> "FrameworkSpec":
        """Read a framework file.

        The file holds a ``[framework]`` table of settings, an ``[alignments]``
        table of label to path, and one ``[[charts]]`` table per chart holding
        ``anchors`` and an optional ``label``.
        """
        import tomllib
        with open(path, "rb") as fh:
            raw = tomllib.load(fh)
        return cls.from_mapping(raw)

    @classmethod
    def from_mapping(cls, raw: dict) -> "FrameworkSpec":
        """Build a spec from an already-parsed mapping.

        A batch file may carry a framework inline, so the mapping and the file
        are read by one function and the two forms cannot drift apart.
        """
        settings = dict(raw.get("framework", {}))
        charts = list(raw.get("charts", []))
        return cls(
            alignments=dict(raw.get("alignments", {})),
            charts=[tuple(c["anchors"]) for c in charts],
            chart_labels=[c.get("label", "") for c in charts],
            model=settings.get("model", "LG"),
            w=float(settings.get("w", 0.5)),
            min_occupancy=float(settings.get("min_occupancy",
                                             MIN_TAXON_OCCUPANCY)),
            metric=settings.get("metric", "branch_score"),
            quartet_rho=float(settings.get("quartet_rho", QUARTET_RHO)),
            quartet_n=int(settings.get("quartet_n", QUARTET_N)),
            quartet_salt=int(settings.get("quartet_salt", str(QUARTET_SALT))),
            quartet_k=(float(settings["quartet_k"]) if "quartet_k" in settings
                       else None),
        )

    def to_toml(self, path, *, extra_lines=None) -> None:
        """Write the framework file that :meth:`from_toml` reads.

        Parameters
        ----------
        path : str or pathlib.Path
            Where to write the file.
        extra_lines : list[str], optional
            Lines to append after the framework, such as the ``[search]`` table
            :func:`search_toml_lines` builds. They are written here so that one
            routine writes every framework file, whatever tables it carries.
        """
        lines = self.as_toml_lines() + list(extra_lines or [])
        Path(path).write_text("\n".join(lines) + "\n")

    def as_toml_lines(self) -> list:
        """The framework file as lines, for writing alone or inside a batch."""
        lines = ["[framework]",
                 f"model = {toml_value(self.model)}",
                 f"w = {toml_value(self.w)}",
                 f"min_occupancy = {toml_value(self.min_occupancy)}"]
        # A branch-score spec writes no metric line, so its file is the same
        # as a file written before the metric choice existed.
        if self.metric == "quartet":
            lines += [f"metric = {toml_value(self.metric)}",
                      f"quartet_rho = {toml_value(float(self.quartet_rho))}",
                      f"quartet_n = {toml_value(int(self.quartet_n))}",
                      # The salt has 64 bits, so it is written as text.
                      f"quartet_salt = "
                      f"{toml_value(str(int(self.quartet_salt)))}"]
            # repr gives the shortest text that reads back to the same
            # float, so the value round-trips bit for bit.
            if self.quartet_k is not None:
                lines.append(f"quartet_k = {toml_value(float(self.quartet_k))}")
        lines += ["", "[alignments]"]
        lines += [f"{label} = {toml_value(str(path))}"
                  for label, path in self.alignments.items()]
        for anchors, label in zip(self.charts, self.chart_labels):
            lines += ["", "[[charts]]",
                      f"anchors = {json.dumps(list(anchors))}"]
            # A derived label is not written back.  Writing it would freeze a
            # name that follows the anchors, so a chart whose anchors changed
            # would keep a label describing the ones it no longer has.
            if label != chart_label(anchors):
                lines.append(f"label = {toml_value(label)}")
        return lines


@dataclass
class Framework:
    """The built coordinate system: the trees, the charts, and their provenance.

    Construct one with :meth:`build` from a :class:`FrameworkSpec`.  Everything
    a coordinate depends on is decided once, when the framework is built, so
    that a batch run against it later cannot move the frame under its own
    results.
    """

    taxon_table: object                     # TaxonTable
    alignments: list                        # list[AlignmentInfo]
    charts: list                            # list[FrameworkChart]
    model: str = ""
    metric_w: float = 0.5
    min_occupancy: float = MIN_TAXON_OCCUPANCY
    provenance: dict = field(default_factory=dict)
    #: What building this framework cost, keyed ``<step>/<clock>``.  Neighbor
    #: joining is the expensive step and it is paid once however many batches
    #: run inside the framework, so its cost belongs here rather than in any one
    #: run.  A framework read from a file written without it holds an empty
    #: mapping, so a reader gets zero rather than an error.
    timing: dict = field(default_factory=dict)
    #: The tree metric of the framework: ``"branch_score"`` or ``"quartet"``.
    #: A framework written before the choice existed is a branch-score one.
    metric: str = "branch_score"
    #: The quartet metric's scale constant for this framework.  It is required
    #: when ``metric`` is ``"quartet"`` and not read otherwise.  Chart search
    #: computes it from the anchor trees.
    quartet_k: float | None = None
    #: The quartet sample size, the salt of its seed, and the weight of the
    #: rate term.  They are read only when ``metric`` is ``"quartet"``.
    quartet_n: int = QUARTET_N
    quartet_salt: int = QUARTET_SALT
    quartet_rho: float = QUARTET_RHO
    #: The scaled length x* that the quartet distance was built with.  It is
    #: stored so that a file made under another x* is refused by name on read.
    quartet_x_star: float = QUARTET_X_STAR

    def __post_init__(self):
        self._by_label = {a.label: a for a in self.alignments}
        self.check_metric()

    def check_metric(self) -> None:
        """Refuse a metric choice that cannot define a distance.

        Raises
        ------
        ValueError
            The metric is not ``"branch_score"`` or ``"quartet"``, or it is
            ``"quartet"`` and ``quartet_k`` is not a finite positive number.
        """
        if self.metric == "branch_score":
            return
        if self.metric != "quartet":
            raise ValueError(f"unknown tree metric {self.metric!r}; use "
                             f"'branch_score' or 'quartet'")
        k = self.quartet_k
        if k is None or not (math.isfinite(k) and k > 0.0):
            raise ValueError(
                f"a framework with the quartet metric needs a scale constant "
                f"that is finite and greater than zero, and this one has "
                f"{k!r}")
        n = self.quartet_n
        if isinstance(n, bool) or int(n) != n or n < 1:
            raise ValueError(f"the quartet sample size must be an integer of "
                             f"at least 1, and this one is {n!r}")
        rho = self.quartet_rho
        if not (math.isfinite(rho) and 0.0 <= rho <= 1.0):
            raise ValueError(f"the quartet rate weight must be in [0, 1], and "
                             f"this one is {rho!r}")
        if not math.isfinite(self.quartet_x_star):
            raise ValueError(f"the quartet scaled length must be finite, and "
                             f"this one is {self.quartet_x_star!r}")

    def tree_metric(self):
        """The tree metric object of this framework.

        Returns
        -------
        BranchScoreMetric or QuartetMetric
            A branch-score metric with weight ``metric_w``, or a quartet metric
            with the stored scale constant, rate weight, sample size and salt.
        """
        from hifuku.metric import BranchScoreMetric, QuartetMetric

        self.check_metric()
        if self.metric == "quartet":
            return QuartetMetric(k=float(self.quartet_k),
                                 rho=float(self.quartet_rho),
                                 n=int(self.quartet_n),
                                 salt=int(self.quartet_salt))
        return BranchScoreMetric(w=self.metric_w)

    def quartet_digest_parts(self):
        """The tuple that the digests take for the quartet metric, or None."""
        if self.metric != "quartet":
            return None
        return (self.quartet_n, self.quartet_salt, self.quartet_x_star,
                self.quartet_k, self.quartet_rho)

    @classmethod
    def build(cls, spec: "FrameworkSpec", *, clock=None) -> "Framework":
        """Read the alignments, build the trees, and embed the charts.

        The three steps scale differently, so each takes its own span on the
        clock.  Neighbor joining costs the cube of the taxon count and takes
        over on a large namespace, where reading the alignments and embedding
        the triangles do not.

        Every triangle is embedded before the framework returns, so a chart that
        will not embed reports in seconds rather than after a survey has run.

        The function reads the alignments in the sorted order of their labels,
        whatever the order of ``spec.alignments``.  That order gives each taxon
        its global index.  Under the quartet metric, each quartet sample is a
        function of the sorted global indices of its taxa, so the scale
        constant k_F and every quartet distance depend on this numbering.  A
        caller that computes k_F before the build (the chart search) must read
        the alignments in the same sorted order.  When ``spec.quartet_k`` is
        set, the function uses it.  Otherwise it computes k_F from the anchor
        tree of every gene.
        """
        from hifuku.alignment import load_alignment, peek_seq_type
        from hifuku.anchor_triangle import AnchorTriangle
        from hifuku.cli import _resolve_model
        from hifuku.nj import nj_tree, tree_distances
        from hifuku.taxa import TaxonTable
        from hifuku.timing import RunClock

        clock = clock if clock is not None else RunClock()
        tt = TaxonTable()
        labels = sorted(spec.alignments)
        paths = {label: str(spec.alignments[label]) for label in labels}

        with clock.span("prepare/alignments"):
            alns = {label: load_alignment(paths[label], tt) for label in labels}
            _model, model_label = _resolve_model(
                spec.model, peek_seq_type(paths[labels[0]]))

        with clock.span("prepare/trees"):
            # The correction reports what it capped, and the framework records
            # it.  ``tree_distances`` is the one place the matrix is built, so
            # these statistics describe the matrix the tree came from.
            occ = spec.min_occupancy
            corrections = {label: tree_distances(alns[label],
                                                 min_occupancy=occ)[2]
                           for label in labels}
            trees = {label: nj_tree(alns[label], tt, label=label,
                                    min_occupancy=occ)
                     for label in labels}

        with clock.span("prepare/digests"):
            # The bytes are read once, and the digest is of the bytes the
            # framework holds, so the two cannot disagree.
            sources = {label: Path(paths[label]).read_bytes() for label in labels}
            infos = [AlignmentInfo(label, trees[label], paths[label],
                                   hashlib.sha256(sources[label]).hexdigest(),
                                   corrections[label], source=sources[label])
                     for label in labels]

        quartet = {}
        tree_metric = None
        if spec.metric == "quartet":
            # The scale constant comes from the anchor tree of every gene,
            # each on its own sample.  The chart search computes it before it
            # measures a pair and puts it in the spec, so it is computed here
            # only for a spec that does not carry it.
            from hifuku.metric import QuartetMetric
            if spec.quartet_k is not None:
                tree_metric = QuartetMetric(
                    k=float(spec.quartet_k), rho=float(spec.quartet_rho),
                    n=int(spec.quartet_n), salt=int(spec.quartet_salt))
            else:
                with clock.span("prepare/scale"):
                    tree_metric = QuartetMetric.from_anchors(
                        [trees[label] for label in labels], labels=labels,
                        rho=float(spec.quartet_rho), n=int(spec.quartet_n),
                        salt=int(spec.quartet_salt))
            quartet = dict(metric="quartet", quartet_k=tree_metric.k,
                           quartet_rho=tree_metric.rho,
                           quartet_n=tree_metric.n,
                           quartet_salt=tree_metric.salt)

        with clock.span("prepare/charts"):
            charts = []
            for i, anchors in enumerate(spec.charts):
                r = [trees[a] for a in anchors]
                try:
                    triangle = AnchorTriangle.from_anchors(
                        r[0], r[1], r[2], w=spec.w, metric=tree_metric)
                except ValueError as exc:
                    raise ValueError(
                        f"chart {i} with anchors {list(anchors)} is not a "
                        f"usable chart:\n  {exc}") from exc
                charts.append(FrameworkChart(anchors=anchors,
                                             triangle=triangle,
                                             label=spec.chart_labels[i]))

        return cls(taxon_table=tt, alignments=infos, charts=charts,
                   model=model_label, metric_w=spec.w,
                   min_occupancy=spec.min_occupancy,
                   provenance=_framework_provenance(),
                   timing=_timing_attrs(clock), **quartet)

    def digest(self) -> str:
        """The key two frameworks are compared on.

        Covers what the framework produced rather than what went into it: the
        taxon set, the trees, the chart geometry, the model and the metric
        weight.  The niche size and origin are not here, because they belong to
        a run and two runs at different resolutions share these coordinates.
        """
        return framework_digest(
            taxa=list(self.taxon_table.labels),
            alignments=[(a.label, a.alignment_sha256, a.nj_tree.as_newick())
                        for a in self.alignments],
            charts=[(c.anchors,
                     np.stack([c.triangle.P1, c.triangle.P2, c.triangle.P3]),
                     c.triangle.dist, c.triangle.qual)
                    for c in self.charts],
            model=self.model, metric_w=self.metric_w, metric=self.metric,
            quartet=self.quartet_digest_parts())

    def write(self, group) -> None:
        """Write this framework into one HDF5 group.

        The digest is stored beside the parts it covers, so a reader can check
        what it was handed against what it was told.  Each alignment gets a
        group named for it, because ``framework/alignments/PF00410`` is what a
        reader wants to type.
        """
        from hifuku.anchor_triangle import triangle_quality

        self.check_metric()
        group.attrs["digest"] = self.digest()
        group.attrs["digest_scheme"] = DIGEST_SCHEME
        group.attrs["model"] = self.model
        group.attrs["metric_w"] = float(self.metric_w)
        if self.metric == "quartet":
            group.attrs["metric"] = "quartet"
            group.attrs["quartet_k"] = float(self.quartet_k)
            group.attrs["quartet_n"] = int(self.quartet_n)
            # The salt has 64 bits, so it is stored as text.
            group.attrs["quartet_salt"] = str(int(self.quartet_salt))
            group.attrs["quartet_rho"] = float(self.quartet_rho)
            group.attrs["quartet_x_star"] = float(self.quartet_x_star)
        group.attrs["min_occupancy"] = float(self.min_occupancy)
        for key, value in self.provenance.items():
            group.attrs[key] = value
        # What the build cost.  This is not digested: two frameworks that define
        # the same coordinates are the same framework however long each took.
        for key, value in self.timing.items():
            group.attrs[f"timing/{key}"] = value

        # In the table's own order, not sorted.  A taxon's position here is its
        # global index, the index fixes the leaf order every tree is numbered
        # in, and a walk picks a node by drawing an index.  Sorting on the way
        # out renumbered every taxon, so a framework read back from a file
        # numbered its trees differently from the one that wrote it and sent an
        # otherwise identical survey somewhere else.
        group.create_dataset(
            "namespace/taxa",
            data=np.array(self.taxon_table.labels, dtype=object),
            dtype=_STR_DTYPE)

        for info in self.alignments:
            g = group.create_group(f"alignments/{info.label}")
            g.attrs["label"] = info.label
            g.attrs["path"] = str(info.alignment_path or "")
            g.attrs["sha256"] = info.alignment_sha256 or ""
            g.create_dataset("nj_newick", data=info.nj_tree.as_newick(),
                             dtype=_STR_DTYPE)
            # The bytes of the alignment file, so that the survey needs no file
            # outside this one.  They digest to the sha256 attribute.
            if info.source is not None:
                g.create_dataset("source",
                                 data=np.frombuffer(info.source, dtype=np.uint8),
                                 compression="gzip", compression_opts=6)
            # What the distance correction did before neighbor joining ran.  A
            # capped pair is neither its own distance nor an additive estimate
            # of it, so the count, the pairs, and the distances the cap sits
            # among are recorded for a reader to judge.
            stats = info.correction
            if stats is not None:
                k = g.create_group("distance_correction")
                k.attrs["model"] = stats.model
                k.attrs["p_saturating"] = float(stats.p_saturating)
                k.attrs["n_taxa"] = int(stats.n_taxa)
                k.attrs["n_taxa_dropped"] = int(stats.n_taxa_dropped)
                k.attrs["n_pairs"] = int(stats.n_pairs)
                k.attrs["n_saturated"] = int(stats.n_saturated)
                k.attrs["cap"] = float(stats.cap)
                k.attrs["d_median"] = float(stats.d_median)
                k.attrs["d_p95"] = float(stats.d_p95)
                k.attrs["d_max"] = float(stats.d_max)
                k.create_dataset(
                    "saturated_pairs",
                    data=np.asarray(stats.saturated_pairs,
                                    dtype=np.int32).reshape(-1, 2))

        for i, chart in enumerate(self.charts):
            tri = chart.triangle
            c = group.create_group(f"charts/{i}")
            c.attrs["anchors"] = np.array(list(chart.anchors), dtype=object)
            # A name, not an identity.  The group stays numbered because a
            # chart is referred to by position from a batch and from every
            # stored niche, and a name a reader may change cannot be that.
            c.attrs["label"] = chart.label
            Q, _lam_min, _lam_max = triangle_quality(tri.P1, tri.P2, tri.P3)
            c.attrs["Q"] = float(Q)
            c.create_dataset("P", data=np.stack(
                [tri.P1, tri.P2, tri.P3]).astype(np.float64))
            c.create_dataset("dist", data=tri.dist.astype(np.float64))
            c.create_dataset("qual", data=tri.qual.astype(np.float64))

    @classmethod
    def read(cls, group) -> "Framework":
        """Rebuild a framework from one HDF5 group.

        The digest is recomputed from what was read and checked against the
        stored one.  A file truncated in transit, or edited by hand, is refused
        here rather than becoming a framework that later runs are checked
        against.

        A file written under an older digest scheme is read and not refused.
        Its digest covers what a digest covered then, so it cannot match one
        computed now, and refusing it would make a change to the scheme destroy
        the files written before it.  Such a framework carries no identity a
        later run can be checked against, so the reader is warned and told what
        that costs.  See ``DIGEST_SCHEME``.
        """
        from hifuku.anchor_triangle import AnchorTriangle
        from hifuku.archive import _set_global_leaf_indices
        from hifuku.metric import BranchScoreMetric, QuartetMetric
        from hifuku.nj import DistanceCorrectionStats
        from hifuku.taxa import TaxonTable
        from hifuku.tree_io import read_tree

        metric_w = float(group.attrs["metric_w"])
        metric = _s(group.attrs.get("metric", "branch_score"))
        quartet = {}
        tree_metric = BranchScoreMetric(w=metric_w)
        if metric == "quartet":
            quartet = dict(
                quartet_k=float(group.attrs["quartet_k"]),
                quartet_n=int(group.attrs["quartet_n"]),
                quartet_salt=int(_s(group.attrs["quartet_salt"])),
                quartet_rho=float(group.attrs["quartet_rho"]),
                quartet_x_star=float(group.attrs["quartet_x_star"]))
            if quartet["quartet_x_star"] != QUARTET_X_STAR:
                raise ValueError(
                    f"this framework was built with the quartet scaled length "
                    f"x* = {quartet['quartet_x_star']!r}, and this version of "
                    f"the code uses x* = {QUARTET_X_STAR!r}; the distances "
                    f"would differ, so the file was built with a different "
                    f"scale constant and is not read")
            tree_metric = QuartetMetric(
                k=quartet["quartet_k"], rho=quartet["quartet_rho"],
                n=quartet["quartet_n"], salt=quartet["quartet_salt"])
        provenance = {k: _s(v) for k, v in group.attrs.items()
                      if k not in ("digest", "digest_scheme", "model",
                                   "metric_w", "min_occupancy", "metric",
                                   "quartet_k", "quartet_n", "quartet_salt",
                                   "quartet_rho", "quartet_x_star")
                      and not k.startswith("timing/")}
        timing = {k[len("timing/"):]: (v.item() if hasattr(v, "item") else v)
                  for k, v in group.attrs.items() if k.startswith("timing/")}

        tt = TaxonTable()
        for label in group["namespace/taxa"][:]:
            tt.require(_s(label))

        alignments = []
        for label in sorted(group["alignments"]):
            g = group[f"alignments/{label}"]
            tree = read_tree(_s(g["nj_newick"][()]), tt, from_string=True)
            _set_global_leaf_indices(tree, tt)
            correction = None
            if "distance_correction" in g:
                k = g["distance_correction"]
                correction = DistanceCorrectionStats(
                    model=_s(k.attrs["model"]),
                    p_saturating=float(k.attrs["p_saturating"]),
                    n_taxa=int(k.attrs["n_taxa"]),
                    n_taxa_dropped=int(k.attrs["n_taxa_dropped"]),
                    n_pairs=int(k.attrs["n_pairs"]),
                    n_saturated=int(k.attrs["n_saturated"]),
                    saturated_pairs=np.asarray(k["saturated_pairs"][()],
                                               dtype=np.int32).reshape(-1, 2),
                    cap=float(k.attrs["cap"]),
                    d_median=float(k.attrs["d_median"]),
                    d_p95=float(k.attrs["d_p95"]),
                    d_max=float(k.attrs["d_max"]))
            alignments.append(AlignmentInfo(
                _s(g.attrs["label"]), tree, _s(g.attrs["path"]),
                _s(g.attrs["sha256"]), correction,
                source=bytes(g["source"][()]) if "source" in g else None))

        by_label = {a.label: a.nj_tree for a in alignments}
        # The file holds the anchor distances of each chart from the chart
        # search, each on the taxa that its anchor pair shares, with the
        # framework's metric.  Under the quartet metric, the anchor distances
        # that place a gene are measured on the placement taxa of that gene
        # and are not stored: see anchors_on_placement_taxa.
        charts = []
        for key in sorted(group["charts"], key=int):
            c = group[f"charts/{key}"]
            anchors = tuple(_s(a) for a in c.attrs["anchors"])
            P = c["P"][:]
            charts.append(FrameworkChart(
                anchors=anchors,
                label=_s(c.attrs["label"]) if "label" in c.attrs else "",
                triangle=AnchorTriangle(
                    P1=P[0], P2=P[1], P3=P[2],
                    r1=by_label[anchors[0]], r2=by_label[anchors[1]],
                    r3=by_label[anchors[2]],
                    dist=c["dist"][:], qual=c["qual"][:],
                    metric=tree_metric)))

        framework = cls(taxon_table=tt, alignments=alignments, charts=charts,
                        model=_s(group.attrs["model"]), metric_w=metric_w,
                        min_occupancy=float(group.attrs["min_occupancy"]),
                        provenance=provenance, timing=timing, metric=metric,
                        **quartet)
        scheme = _s(group.attrs.get("digest_scheme", ""))
        stored = _s(group.attrs["digest"])
        if scheme != DIGEST_SCHEME:
            # Written under different digest rules, so its digest reads what a
            # digest read then and cannot match what one reads now.  The
            # coordinates themselves are whatever the file says they are, so the
            # framework is returned and the reader is told what it cannot do
            # with it.
            warnings.warn(
                f"this framework was written under digest scheme "
                f"{scheme or 'none'} and this is {DIGEST_SCHEME}, so its "
                f"recorded digest {stored[:12]} cannot be checked.  What the "
                f"file holds is readable and its coordinates are unchanged.  "
                f"What it cannot do is identify itself to a framework built "
                f"now, so a new run will not append to it and an illumination "
                f"in it cannot be continued.  Build the framework again to do "
                f"either.",
                RuntimeWarning, stacklevel=2)
        elif framework.digest() != stored:
            raise ValueError(
                f"this framework does not match its own digest: it records "
                f"{stored[:12]} and what was read digests to "
                f"{framework.digest()[:12]}; the file has been edited or "
                "damaged, and nothing can be checked against it")
        return framework

    def check_spec(self, spec: "FrameworkSpec") -> None:
        """Raise unless this framework is what ``spec`` asks for.

        Appending to a project file uses the framework the file already holds,
        which saves rebuilding every tree.  That saving is only safe if the
        batch was asking for those coordinates, so this compares the inputs a
        framework is built from: the alignment files and their contents, the
        chart anchors and their order, the substitution model, the metric
        weight, the occupancy floor, the tree metric and, for the quartet
        metric, its rate weight, sample size and salt.

        Every one of those is recorded, so the check costs a file digest per
        alignment rather than a neighbor-joining pass.

        A spec names each alignment by the path it had when the spec was
        written.  A file at that path must be the recorded alignment.  A path
        with no file there is not checked: the alignment has moved, and the
        framework holds it or finds it by its digest.

        Raises
        ------
        ValueError
            The spec asks for different coordinates.  The message names the
            first thing that differs.
        """
        from hifuku.cli import _resolve_model
        from hifuku.alignment import _read_character_matrix

        labels = sorted(spec.alignments)
        if labels != sorted(self.labels):
            raise ValueError(
                f"this framework pools {sorted(self.labels)} and the batch "
                f"asks for {labels}")
        for label in labels:
            path = str(spec.alignments[label])
            if not Path(path).is_file():
                continue
            found = _sha256(path)
            recorded = self.alignment(label).alignment_sha256
            if recorded and found != recorded:
                raise ValueError(
                    f"the alignment for {label!r} at {path} is not the one "
                    f"this framework was built from: it records "
                    f"{recorded[:12]} and the file digests to {found[:12]}")

        anchors = [tuple(c.anchors) for c in self.charts]
        if [tuple(c) for c in spec.charts] != anchors:
            raise ValueError(
                f"this framework holds the charts {anchors} and the batch "
                f"asks for {[tuple(c) for c in spec.charts]}; a chart is "
                "referred to by position, so the order has to agree too")

        # DNA or protein, read from the alignment this framework holds or
        # finds, which the loop above has checked against any file the spec
        # names.
        first = self.alignment(labels[0])
        text = alignment_source(first, paths=[str(spec.alignments[labels[0]])])
        seq_type = _read_character_matrix(None, "fasta", data=text.decode())[1]
        _model, model_label = _resolve_model(spec.model, seq_type)
        checks = [("model", self.model, model_label),
                  ("metric weight", self.metric_w, spec.w),
                  ("occupancy floor", self.min_occupancy, spec.min_occupancy),
                  ("tree metric", self.metric, spec.metric)]
        if self.metric == spec.metric == "quartet":
            checks += [("quartet rate weight", self.quartet_rho,
                        spec.quartet_rho),
                       ("quartet sample size", self.quartet_n, spec.quartet_n),
                       ("quartet sample salt", self.quartet_salt,
                        spec.quartet_salt)]
            if spec.quartet_k is not None:
                checks.append(("quartet scale constant", self.quartet_k,
                               spec.quartet_k))
        for name, mine, theirs in checks:
            if mine != theirs:
                raise ValueError(
                    f"this framework was built with {name} {mine!r} and the "
                    f"batch asks for {theirs!r}")

    def alignment(self, label: str) -> "AlignmentInfo":
        """The pool entry with this label."""
        try:
            return self._by_label[label]
        except KeyError:
            raise KeyError(
                f"this framework holds no alignment labelled {label!r}; it "
                f"holds {sorted(self._by_label)}") from None

    @property
    def labels(self) -> list:
        """The alignment labels, in the order the framework stores them."""
        return [a.label for a in self.alignments]

    @property
    def chart_labels(self) -> list:
        """The chart labels, in chart order."""
        return [c.label for c in self.charts]

    def chart(self, key) -> "FrameworkChart":
        """Return one chart, given either its label or its position.

        A chart can be named two ways.  Its position is the integer a batch
        file writes as ``chart = 0``, and it is stored with every surveyed
        niche.  Its label is the text a person reads, ``capsid+tf2s+vltf3`` by
        default, and a caller may set it to anything.

        Both are accepted here so that analysis code can select by the name a
        reader knows, while stored data keeps referring to the position.  The
        position is used for storage because a label may be changed and a
        stored reference must not move when it is.

        Parameters
        ----------
        key : int or str
            A position in ``charts``, or a chart label.

        Raises
        ------
        KeyError
            No chart carries this label.
        IndexError
            This position is past the end of ``charts``.
        """
        return self.charts[self.chart_index(key)]

    def anchors_on_placement_taxa(self, chart, gene: str, *, n: int):
        """Return the anchor distances of one chart on the placement taxa of
        one gene.

        The framework stores the anchor distances of each chart from the
        chart search, each measured on the taxa that its anchor pair shares.
        Under the quartet metric, a gene is placed with the three anchor
        distances measured again on its placement taxa, the taxa that the
        gene shares with all three anchors, on a sample of ``n`` quartets.
        These distances depend only on the taxa and the sample size, so they
        are computed here and are not stored.  Under the branch score, the
        function returns the chart from the chart search.

        Parameters
        ----------
        chart : int or str
            A position in ``charts``, or a chart label.
        gene : str
            An alignment label.
        n : int
            The size of the sample.  A survey places the gene on a sample of
            N_g quartets, which its record states as ``quartet_n``.  Give
            that value to get the anchor distances of the survey.  N_g is
            not the cap
            ``quartet_n`` of the framework, so the argument has no default.
            Under the branch score, the function does not use it.

        Returns
        -------
        AnchorTriangle

        Raises
        ------
        PlacementFloorError
            The gene shares fewer than ``QUARTET_MIN_TAXA`` taxa with the
            three anchors.  The message names the gene, the chart and the
            count.
        """
        from hifuku.anchor_triangle import anchors_on_placement_taxa

        found = self.chart(chart)
        return anchors_on_placement_taxa(found.triangle,
                                         self.alignment(gene).nj_tree,
                                         gene_label=gene,
                                         chart_label=found.label
                                         or chart_label(found.anchors), n=n)

    def chart_index(self, key) -> int:
        """Return the position of a chart, given its label or its position.

        A batch and a survey record refer to a chart by position, so code that
        takes a label from a user converts it here before storing anything.
        """
        if isinstance(key, (int, np.integer)):
            return int(key)
        for i, chart in enumerate(self.charts):
            if chart.label == key:
                return i
        raise KeyError(
            f"this framework holds no chart labelled {key!r}; it holds "
            f"{self.chart_labels}")

    @property
    def n_taxa(self) -> int:
        return len(self.taxon_table)

    @property
    def wall_seconds(self) -> float:
        """Elapsed seconds this framework took to build.

        Paid once, however many batches then run inside it.  A framework read
        from a file that recorded no timing reports zero.
        """
        return float(self.timing.get("total/wall", 0.0))

    @property
    def cpu_seconds(self) -> float:
        """Processor seconds the build held, user and system together."""
        return float(self.timing.get("total/cpu", 0.0))

    def timing_report(self) -> str:
        """What the build cost, step by step, longest first."""
        steps = sorted(
            {k.rsplit("/", 1)[0] for k in self.timing if k.endswith("/wall")},
            key=lambda s: -float(self.timing.get(f"{s}/wall", 0.0)))
        if not steps:
            return "this framework carries no timing"
        width = max(len(s) for s in steps)
        lines = [f"{'step':>{width}}  {'wall s':>9} {'cpu s':>9}"]
        for step in steps:
            lines.append(
                f"{step:>{width}}  {self.timing.get(f'{step}/wall', 0.0):9.2f} "
                f"{self.timing.get(f'{step}/cpu', 0.0):9.2f}")
        return "\n".join(lines)


def explain_mismatch(a: "Framework", b: "Framework") -> str:
    """Why two frameworks that should agree do not.

    A digest says that two frameworks differ and nothing about why.  The
    provenance of each says where it was built, and a difference there is
    usually the cause: a package version that moved the numerics, a different
    host, a different device architecture.  This names those before it reports
    the digests, because the digests are the part a reader can do nothing with.

    Two frameworks built in one environment differ because their inputs differ,
    and the report says so rather than listing nothing.
    """
    lines = []
    for key in _MISMATCH_KEYS:
        first, second = a.provenance.get(key), b.provenance.get(key)
        if first != second:
            lines.append(f"  {key}: {first} against {second}")
    metric_lines = []
    if a.metric != b.metric:
        metric_lines.append(f"  tree metric: {a.metric} against {b.metric}")
    if a.metric == b.metric == "quartet":
        for name in ("quartet_k", "quartet_n", "quartet_salt", "quartet_rho",
                     "quartet_x_star"):
            first, second = getattr(a, name), getattr(b, name)
            if first != second:
                metric_lines.append(f"  {name}: {first!r} against {second!r}")
    head = (f"these frameworks define different coordinates: "
            f"{a.digest()[:12]} against {b.digest()[:12]}")
    if metric_lines:
        head += "\nThe tree metrics differ:\n" + "\n".join(metric_lines)
    if not lines:
        return (head + "\nThe two were built in the same environment, so the "
                "difference is in the inputs: an alignment, a chart, or a "
                "setting that fixes the coordinates.")
    return (head + "\nThey were built in different environments, which is the "
            "likely cause:\n" + "\n".join(lines))
