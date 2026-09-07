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
data; the built form costs one neighbor-joining pass per alignment, which is
minutes at GTDB scale, so a batch is handed the built form rather than rebuilding
it.
"""
from __future__ import annotations

import datetime
import getpass
import hashlib
import json
import platform
import socket
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from hifuku.constants import MIN_TAXON_OCCUPANCY
from hifuku.digest import framework_digest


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


def _git_sha() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True,
            cwd=Path(__file__).parent,
        )
        return out.stdout.strip() if out.returncode == 0 else "unknown"
    except Exception:
        return "unknown"


def _device_arch() -> str:
    """What the host can compute on, as one string.

    On a machine with a usable device this is the compute capability, because
    that is the thing that decides which kernels run and how they round.  On a
    host without one it is the platform machine string.  A framework records it
    so that two frameworks which disagree can say whether the machines did.
    """
    try:
        from numba import cuda
        if cuda.is_available():
            major, minor = cuda.get_current_device().compute_capability
            return f"sm_{major}{minor}"
    except Exception:
        pass
    return platform.machine()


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


@dataclass
class FrameworkChart:
    """One chart: three anchor labels and the triangle they embed.

    The anchor order is kept as the chart was built with, because that order
    fixes which corner of the triangle is which.
    """

    anchors: tuple
    triangle: object                # AnchorTriangle

    def __post_init__(self):
        self.anchors = tuple(self.anchors)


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
    model : str
        Substitution model name, or ``"auto"``.
    w : float
        Topology weight of the tree metric, in [0, 1].
    min_occupancy : float
        The fraction of a gene's alignment a taxon must carry to enter that
        gene's tree.  A taxon carrying nothing is left out whatever this says.
    """

    alignments: dict
    charts: list
    model: str = "LG"
    w: float = 0.5
    min_occupancy: float = MIN_TAXON_OCCUPANCY

    def __post_init__(self):
        object.__setattr__(self, "alignments", dict(self.alignments))
        object.__setattr__(self, "charts",
                           [tuple(c) for c in self.charts])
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
        ``anchors``.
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
        return cls(
            alignments=dict(raw.get("alignments", {})),
            charts=[tuple(c["anchors"]) for c in raw.get("charts", [])],
            model=settings.get("model", "LG"),
            w=float(settings.get("w", 0.5)),
            min_occupancy=float(settings.get("min_occupancy",
                                             MIN_TAXON_OCCUPANCY)),
        )

    def to_toml(self, path) -> None:
        """Write the framework file that :meth:`from_toml` reads."""
        Path(path).write_text("\n".join(self.as_toml_lines()) + "\n")

    def as_toml_lines(self) -> list:
        """The framework file as lines, for writing alone or inside a batch."""
        lines = ["[framework]",
                 f"model = {toml_value(self.model)}",
                 f"w = {toml_value(self.w)}",
                 f"min_occupancy = {toml_value(self.min_occupancy)}",
                 "",
                 "[alignments]"]
        lines += [f"{label} = {toml_value(str(path))}"
                  for label, path in self.alignments.items()]
        for anchors in self.charts:
            lines += ["", "[[charts]]",
                      f"anchors = {json.dumps(list(anchors))}"]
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

    def __post_init__(self):
        self._by_label = {a.label: a for a in self.alignments}

    @classmethod
    def build(cls, spec: "FrameworkSpec", *, clock=None) -> "Framework":
        """Read the alignments, build the trees, and embed the charts.

        The three steps scale differently, so each takes its own span on the
        clock.  Neighbor joining costs the cube of the taxon count and takes
        over on a large namespace, where reading the alignments and embedding
        the triangles do not.

        Every triangle is embedded before the framework returns, so a chart that
        will not embed reports in seconds rather than after a survey has run.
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
            infos = [AlignmentInfo(label, trees[label], paths[label],
                                   _sha256(paths[label]), corrections[label])
                     for label in labels]

        with clock.span("prepare/charts"):
            charts = []
            for i, anchors in enumerate(spec.charts):
                r = [trees[a] for a in anchors]
                try:
                    triangle = AnchorTriangle.from_anchors(
                        r[0], r[1], r[2], w=spec.w)
                except ValueError as exc:
                    raise ValueError(
                        f"chart {i} with anchors {list(anchors)} is not a "
                        f"usable chart:\n  {exc}") from exc
                charts.append(FrameworkChart(anchors=anchors,
                                             triangle=triangle))

        return cls(taxon_table=tt, alignments=infos, charts=charts,
                   model=model_label, metric_w=spec.w,
                   min_occupancy=spec.min_occupancy,
                   provenance=_framework_provenance())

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
            model=self.model, metric_w=self.metric_w)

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
    def n_taxa(self) -> int:
        return len(self.taxon_table)
