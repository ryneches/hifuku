"""A batch of work, and the units it breaks into.

A batch says which genes to survey on which charts, with which run parameters,
inside one framework.  It is the half of a survey that is not a coordinate
system: the framework decides where the charts are, and the batch decides what
is looked for and how hard.

The two are separate files, or one file with the framework written inline, and
one parser reads both.  A batch that names a framework by path can be run beside
other batches on the same coordinates, which is what lets a short sketch and a
deep survey meet in one file.

A gene need not anchor the chart it is surveyed on.  That is why ``anchors`` and
``genes``, which the older plan file wrote in one stanza, were never the same
list.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from hifuku.digest import task_digest
from hifuku.framework import FrameworkSpec, toml_value


@dataclass(frozen=True)
class SurveyTask:
    """One gene surveyed on one chart: the unit of work.

    The task holds a chart index, a gene label and a digest.  Every field is a
    string or an integer, so the task round-trips through JSON and travels to
    another host as data.

    ``digest`` covers the framework, the chart's anchors and their alignment
    digests, the gene and its digest, the model, the metric weight, and the run
    parameters that decide what the survey is looking for.  It leaves out the
    parameters each backend sets for itself, so one batch keeps one identity
    wherever it runs.  A caller resumes with
    ``if task.key() in done: continue``.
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
class WorkSpec:
    """The genes to survey on one chart of the framework."""

    chart: int
    genes: list

    def __post_init__(self):
        self.chart = int(self.chart)
        self.genes = list(self.genes)


@dataclass
class Batch:
    """Work to do inside one framework.

    Attributes
    ----------
    framework : FrameworkSpec or str
        The coordinate system, written inline or named by path.  A path is
        resolved relative to the batch file it was read from.
    label : str
        A name for the run this batch produces, which the survey file uses to
        make its group readable.
    work : list of WorkSpec
        Which genes go on which chart.
    params : dict
        Overrides for :class:`~hifuku.params.ArchiveParams`, ``cell`` and
        ``origin`` among them.  Two batches in one framework may set them
        differently: they decide how a run bins the plane the charts define,
        not where that plane is.
    gpu_params : dict
        Overrides for :class:`~hifuku.params.GpuParams`.
    """

    framework: object                          # FrameworkSpec | str
    label: str = ""
    work: list = field(default_factory=list)
    params: dict = field(default_factory=dict)
    gpu_params: dict = field(default_factory=dict)
    #: Where this batch was read from, so a framework path resolves against it.
    source: object = None                      # Path | None

    def __post_init__(self):
        from hifuku.params import ArchiveParams, GpuParams
        self.work = [w if isinstance(w, WorkSpec) else WorkSpec(**w)
                     for w in self.work]
        self.params = dict(self.params)
        self.gpu_params = dict(self.gpu_params)
        # Reject an unknown parameter name here, where the user wrote it.
        ArchiveParams.resolve(self.params)
        GpuParams.resolve(self.gpu_params)

    def resolve_framework(self) -> FrameworkSpec:
        """The framework this batch runs in, read from its file if named."""
        if isinstance(self.framework, FrameworkSpec):
            return self.framework
        path = Path(self.framework)
        if self.source is not None and not path.is_absolute():
            path = Path(self.source).parent / path
        return FrameworkSpec.from_toml(path)

    def validate(self, framework=None) -> None:
        """Check that every work unit names a chart and genes that exist.

        ``framework`` is a :class:`~hifuku.framework.FrameworkSpec` or a built
        :class:`~hifuku.framework.Framework`, and defaults to the spec this
        batch names.  Reading the spec is cheap and building it is not, so a
        caller that has already built one passes it rather than paying twice.
        """
        spec = framework if framework is not None else self.resolve_framework()
        known = (set(spec.alignments) if isinstance(spec, FrameworkSpec)
                 else set(spec.labels))
        self._check_work(len(spec.charts), known)

    def _check_work(self, n_charts: int, known: set) -> None:
        """The chart and gene check, against a count and a set of labels."""
        for unit in self.work:
            if not 0 <= unit.chart < n_charts:
                raise ValueError(
                    f"this batch surveys chart {unit.chart}, and its framework "
                    f"holds {n_charts} charts")
            for gene in unit.genes:
                if gene not in known:
                    raise ValueError(
                        f"this batch surveys gene {gene!r} on chart "
                        f"{unit.chart}, which is not in the framework's "
                        f"alignments; known labels are {sorted(known)}")

    def tasks(self, framework) -> list:
        """One work unit per gene per chart, each keyed to this framework.

        The parameters are resolved without any backend's capability defaults,
        so a task digest records the question and not the machine.  The backend
        still resolves the parameters the survey executes with, and that
        resolution does not reach this key.
        """
        from hifuku.params import ArchiveParams

        self.validate(framework)
        params = ArchiveParams.resolve(self.params)
        digest = framework.digest()
        out = []
        for unit in self.work:
            anchors = [(label, framework.alignment(label).alignment_sha256)
                       for label in framework.charts[unit.chart].anchors]
            for gene in unit.genes:
                out.append(SurveyTask(
                    chart=unit.chart, gene=gene,
                    digest=task_digest(
                        framework_digest=digest, anchors=anchors,
                        gene=(gene,
                              framework.alignment(gene).alignment_sha256),
                        model=framework.model, metric_w=framework.metric_w,
                        params=params)))
        return out

    @classmethod
    def from_toml(cls, path) -> "Batch":
        """Read a batch file.

        The file holds ``label``, either a ``framework`` path or an inline
        framework, one ``[[work]]`` table per chart, and optional ``[params]``
        and ``[gpu]`` tables.
        """
        import tomllib
        path = Path(path)
        with open(path, "rb") as fh:
            raw = tomllib.load(fh)

        if any("genes" in chart for chart in raw.get("charts", [])):
            raise ValueError(
                f"{path} looks like a plan file: its charts carry genes beside "
                "anchors, which is how the framework and the batch were "
                "written together before they were separated. Rebuild it with "
                "'hifuku charts', which now writes a framework file and a "
                "batch file")

        named = raw.get("framework")
        framework = named if isinstance(named, str) \
            else FrameworkSpec.from_mapping(raw)
        return cls(
            framework=framework,
            label=raw.get("label", path.stem),
            work=[WorkSpec(chart=int(w["chart"]), genes=list(w["genes"]))
                  for w in raw.get("work", [])],
            params=dict(raw.get("params", {})),
            gpu_params=dict(raw.get("gpu", {})),
            source=path,
        )

    def to_toml(self, path) -> None:
        """Write the batch file that :meth:`from_toml` reads."""
        lines = [f"label = {toml_value(self.label)}"]
        if isinstance(self.framework, FrameworkSpec):
            inline = self.framework.as_toml_lines()
        else:
            lines.append(f"framework = {toml_value(str(self.framework))}")
            inline = []
        for unit in self.work:
            lines += ["", "[[work]]",
                      f"chart = {unit.chart}",
                      f"genes = {json.dumps(list(unit.genes))}"]
        for table, values in (("params", self.params), ("gpu", self.gpu_params)):
            if values:
                lines += ["", f"[{table}]"]
                lines += [f"{k} = {toml_value(v)}"
                          for k, v in sorted(values.items())]
        if inline:
            lines += [""] + inline
        Path(path).write_text("\n".join(lines) + "\n")
