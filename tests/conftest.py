"""Fixtures shared across the survey framework tests.

The alignments here are tiny and synthetic. They exist so that a framework can
be built in well under a second, which is what lets the tests that check
digests, file layout and merging run on every commit.

The runs are built by hand rather than surveyed. The container has to be
readable before anything can fill it, and two runs of one gene, which is the
case worth testing, are expensive to produce for real.

A record built here is sealed as the library seals one, with a real task
digest, because a file refuses a record that is not sealed.  Its archive is
made up, so a replay of it would not reproduce it.  The tests that replay
survey for real.
"""
import dataclasses
import hashlib
from pathlib import Path

import numpy as np
import pytest

from hifuku.archive import Elite, EliteArchive
from hifuku.constants import LANDSCAPE_WIDTH, MOVE_COUNTERS
from hifuku.digest import AB_INITIO
from hifuku.framework import Framework, FrameworkSpec
from hifuku.params import ArchiveParams
from hifuku.seal import params_dict, record_task_digest, seal_record
from hifuku.survey_io import Run, Survey, SurveyRecord


#: The opt-in groups.  A test marked with a group name skips unless pytest runs
#: with --optional naming that group (or "all").  Each name is also a marker in
#: pyproject.toml.
OPTIONAL_GROUPS: dict[str, str] = {
    "milestone": "tests written to reach a construction milestone, which no "
                 "longer exercise a likely failure",
    "export_full": "the full browser export written and checked from Python, "
                   "and the NCLDV quartet build against the exported example",
    "platform_pins": "digits pinned on one platform, libm or device",
    "quartet_full": "full-size quartet surveys and builds on the NCLDV markers "
                    "(Python and web)",
    "bench": "wall-clock and speed-ratio assertions, the smoke-size "
             "scripts/bench.py survey level, and the browser 2 s GPU task "
             "bound on hardware",
    "docs_full": "the documented quick starts at their documented budgets",
    "nested": "tests implied by a default sibling on the same or a larger "
              "input, or by the same check in a cheaper form",
    "survey_statistics": "statistical properties of whole real surveys (halt "
                         "calibration, coherence, CPU against GPU in "
                         "distribution)",
    "arithmetic_variants": "each_arithmetic items in a float-float variant "
                           "other than the one production chooses",
    "wgsl_full": "the full parametrized products of the WGSL kernel tests and "
                 "the 20-state incremental walk",
    "engines_agree": "CUDA against WGSL or host comparisons beyond one "
                     "representative per component (CUDA machines only)",
    "scale_full": "the largest taxon counts of scale tests whose default "
                  "cases reach the same branch",
}


def pytest_addoption(parser):
    parser.addoption(
        "--datasets", action="store_true", default=False,
        help="also run the tests of the example data distributed with hifuku "
             "(the stored synthetic and NCLDV surveys): that the files are "
             "intact, and that this commit reads and writes them")
    parser.addoption(
        "--optional", action="store", default="", metavar="GROUPS",
        help="also run the optional test groups named here, separated by "
             "commas, or 'all'.  Groups: "
             + "; ".join(f"{n} ({d})" for n, d in OPTIONAL_GROUPS.items()))


def pytest_configure(config):
    """Refuse an unknown group name before any test is collected, and limit
    the CPU threads of the process that runs the tests."""
    _optional_groups(config)
    _limit_threads(config)


def _limit_threads(config) -> None:
    """Run the tests of each process on one CPU thread.

    Each xdist worker runs on one thread, because the workers share the CPUs
    and more threads only compete for them.  A serial run also runs on one
    thread, unless HIFUKU_THREADS sets the count.  The xdist controller runs
    no tests and keeps its count.
    """
    import os

    from hifuku import set_threads
    from hifuku.constants import THREADS_VARIABLE
    worker = hasattr(config, "workerinput")
    serial = not worker and not config.getoption("numprocesses", None)
    if worker or (serial and not os.environ.get(THREADS_VARIABLE, "").strip()):
        set_threads(1)


def _optional_groups(config) -> set[str]:
    """The groups that ``--optional`` names, or every group for ``all``."""
    named = {n.strip() for n in config.getoption("--optional").split(",") if n.strip()}
    unknown = sorted(named - set(OPTIONAL_GROUPS) - {"all"})
    if unknown:
        listing = "\n".join(f"  {n}: {d}" for n, d in OPTIONAL_GROUPS.items())
        raise pytest.UsageError(
            f"unknown optional group {', '.join(unknown)}; the groups are:\n{listing}")
    if "all" in named:
        return set(OPTIONAL_GROUPS)
    return named


@pytest.fixture(autouse=True, scope="session")
def _walker_probe_cache(tmp_path_factory):
    """Keep the walker probe's cache in a folder of the test session, so the
    tests never read or write the cache of the user who runs them."""
    import os

    from hifuku.walker_probe import CACHE_VARIABLE
    before = os.environ.get(CACHE_VARIABLE)
    os.environ[CACHE_VARIABLE] = str(tmp_path_factory.mktemp("walker-probe-cache"))
    yield
    if before is None:
        os.environ.pop(CACHE_VARIABLE, None)
    else:
        os.environ[CACHE_VARIABLE] = before


def pytest_report_header(config):
    from tests.wgsl_support import device_report
    return device_report()


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(config, items):
    """Skip the tests of the example data unless pytest runs with --datasets,
    and the tests of an optional group unless it runs with --optional naming
    the group.  Then queue the tests longest first.

    The example data are surveys distributed with hifuku, not part of it, and
    they take more than a few minutes to make again.  A test marked with a
    group and with ``datasets`` needs both options.

    The order comes from the recorded durations in ``tests/durations.json``
    (see ``tests/scheduling.py``).  This hook runs after the others, so that
    deselection with ``-k`` or ``-m`` and the fixture grouping of pytest do not
    change the order after it is set.  The tests that this hook skips come
    last, except the items of arithmetic_variants, which keep their place.
    """
    on = _optional_groups(config)
    _mark_arithmetic_variants(items)
    skip_data = None
    if not config.getoption("--datasets"):
        skip_data = pytest.mark.skip(
            reason="a test of the example data; run pytest --datasets")
    skipped = set()
    for position, item in enumerate(items):
        if skip_data is not None and item.get_closest_marker("datasets") is not None:
            item.add_marker(skip_data)
            skipped.add(position)
        for group in OPTIONAL_GROUPS:
            if group not in on and item.get_closest_marker(group) is not None:
                item.add_marker(pytest.mark.skip(
                    reason=f"an optional test of the group {group}; "
                           f"run pytest --optional={group}"))
                if group != "arithmetic_variants":
                    skipped.add(position)
    # A test that this hook skips takes no time, so it goes to the back of
    # the queue and does not start a worker.  The arithmetic_variants marks
    # are the exception: each xdist worker sets them from its own device
    # self-tests, and xdist stops the session when two workers collect
    # different orders, so these marks do not move an item.
    from tests.scheduling import longest_first, read_durations
    workers = getattr(config, "workerinput", {}).get("workercount", 1)
    order = longest_first([item.nodeid for item in items], read_durations(), workers,
                          last=skipped)
    items[:] = [items[i] for i in order]


def _mark_arithmetic_variants(items) -> None:
    """Put each item of the fixture ``each_arithmetic`` whose variant is not
    the one production chooses on this device in the group
    arithmetic_variants.

    The choice comes from ``choose_arithmetic()``, the function production
    calls.  When the device has no usable variant, or no device is present,
    no item is marked: the WGSL tests then skip for that reason.
    """
    variants = [(item, item.callspec.params["each_arithmetic"]) for item in items
                if "each_arithmetic" in getattr(getattr(item, "callspec", None),
                                                "params", {})]
    if not variants:
        return
    try:
        from hifuku.wgsl.likelihood import choose_arithmetic
        chosen = choose_arithmetic()
    except Exception:  # noqa: BLE001 - wgpu and the device raise many types
        return
    for item, arithmetic in variants:
        if arithmetic != chosen:
            item.add_marker(pytest.mark.arithmetic_variants)


def four_taxon_spec(folder: Path) -> FrameworkSpec:
    """Three four-taxon alignments, written into ``folder``, and one chart over
    them.

    The three differ in where the conserved block ends, so their trees differ
    and the chart they span is not degenerate.
    """
    rows = {
        "gA": ["EEEEFFFFPP", "EEEEFFFFPW", "EEEEFFFFWW", "EEEEFFWWWW"],
        "gB": ["EEFFFFPPPP", "EEFFFFPPWW", "EEFFFFWWWW", "EEFFWWWWWW"],
        "gC": ["EFFFFPPPPP", "EFFFFPPWWW", "EFFFFWWWWW", "EFFWWWWWWW"],
    }
    paths = {}
    for label, seqs in rows.items():
        p = folder / f"{label}.faa"
        p.write_text("".join(f">t{i}\n{s}\n" for i, s in enumerate(seqs)))
        paths[label] = str(p)
    return FrameworkSpec(alignments=paths, charts=[("gA", "gB", "gC")],
                         model="lg", w=0.5, min_occupancy=0.0)


@pytest.fixture
def schema11_record():
    """A survey file of schema 11, which this build refuses.

    The current code cannot write schema 11, so the fixture gives the stored
    file ``old_schema/schema11_record.h5`` of the test fixtures
    (``tests/fixture_inputs.py``).  To make it again,
    check out commit 80ab8b8, the last build that writes schema 11, and run,
    from the repository root with the package installed from that checkout::

        from pathlib import Path
        from hifuku.batch import Batch, WorkSpec
        from hifuku.framework import Framework, FrameworkSpec
        from hifuku.survey_io import Survey, SurveyRun

        rows = {"gA": ["EEEEFFFFPP", "EEEEFFFFPW", "EEEEFFFFWW", "EEEEFFWWWW"],
                "gB": ["EEFFFFPPPP", "EEFFFFPPWW", "EEFFFFWWWW", "EEFFWWWWWW"],
                "gC": ["EFFFFPPPPP", "EFFFFPPWWW", "EFFFFWWWWW", "EFFWWWWWWW"]}
        paths = {}
        for label, seqs in rows.items():
            p = Path(f"{label}.faa")
            p.write_text("".join(f">t{i}\\n{s}\\n" for i, s in enumerate(seqs)))
            paths[label] = str(p)
        spec = FrameworkSpec(alignments=paths, charts=[("gA", "gB", "gC")],
                             model="lg", w=0.5, min_occupancy=0.0)
        framework = Framework.build(spec)
        batch = Batch(framework=spec, label="one",
                      work=[WorkSpec(chart=0, genes=["gA"])],
                      params=dict(cell=0.05, seed=0, force_full_run=True,
                                  logl_margin=50.0, n_iters=1000))
        run = SurveyRun.prepare(batch, framework, device="cpu")
        run.execute(run.tasks[0], monitor=False)
        Survey(framework=framework, runs=[run.finish()]).save("schema11_record.h5")

    Commit 08b855182747 is the last build that reads schema 11, which the
    refusal names.
    """
    from tests.fixture_inputs import OLD_SCHEMA
    return OLD_SCHEMA / "schema11_record.h5"


@pytest.fixture
def synthetic_spec(tmp_path):
    """The four-taxon spec of :func:`four_taxon_spec`, in the test's folder."""
    return four_taxon_spec(tmp_path)


from tests.fixture_inputs import SYNTHETIC_2D as _SYNTH_2D  # noqa: E402


@pytest.fixture(scope="module")
def three_gene_anchors():
    """The three synthetic genes, their neighbor-joining anchors and their chart."""
    from hifuku.alignment import load_alignment
    from hifuku.anchor_triangle import AnchorTriangle
    from hifuku.nj import nj_tree
    from hifuku.taxa import TaxonTable

    tt = TaxonTable()
    alns = {g: load_alignment(str(_SYNTH_2D / f"gene{g}.fasta"), tt)
            for g in ("A", "B", "C")}
    r1, r2, r3 = (nj_tree(alns[g], tt) for g in ("A", "B", "C"))
    triangle = AnchorTriangle.from_anchors(r1, r2, r3)
    return {"tt": tt, "alns": alns, "r1": r1, "r2": r2, "r3": r3,
            "triangle": triangle}


@pytest.fixture
def jc_model():
    """The JC69 model."""
    from hifuku.substitution import jc69
    return jc69()


@pytest.fixture
def gtr_custom():
    """GTR with unequal exchange rates and unequal state frequencies."""
    from tests.likelihood_cases import custom_gtr
    return custom_gtr()


@pytest.fixture
def ctx(three_gene_anchors):
    """A run context for gene A on the chart of the three synthetic genes."""
    from hifuku.backend import RunContext
    from hifuku.substitution import jc69

    s = three_gene_anchors
    return RunContext(anchors=(s["r1"], s["r2"], s["r3"]),
                      alignment=s["alns"]["A"], model=jc69(),
                      start_trees=[s["r1"]], triangle=s["triangle"],
                      taxon_table=s["tt"])


def make_archive(framework, tree, cell=0.02, keys=((0, 0),), logL=-100.0):
    tri = framework.charts[0].triangle
    arch = EliteArchive(cell=cell, origin=0.0, anchors=tri,
                        taxon_table=framework.taxon_table,
                        metric=tri.tree_metric)
    for offset, key in enumerate(keys):
        arch.place(key, Elite(logL=logL - offset, tree=tree, z=0.05))
    return arch


def seed_of(task: str) -> int:
    """The seed a task label stands for.

    One label is one question and two labels are two, as with the literal
    digests these labels once were.
    """
    return int(hashlib.sha256(task.encode("utf-8")).hexdigest()[:8], 16)


def make_record(framework, gene, *, cell=0.02, logL=-100.0, keys=((0, 0),),
                task="a" * 64, n_walkers=1, checkpoint_every=500,
                n_dropped=0, capacity=0, parent_run=None, precision=None):
    """A sealed record of ``gene``, from nothing or continuing ``parent_run``."""
    archive = make_archive(framework, framework.alignment(gene).nj_tree,
                           cell=cell, keys=keys, logL=logL)
    archive.n_dropped = n_dropped
    archive.capacity = capacity
    asked = ArchiveParams.resolve({"cell": cell, "seed": seed_of(task),
                                   "n_iters": 100})
    ran = dataclasses.replace(asked, n_walkers=n_walkers,
                              checkpoint_every=checkpoint_every)
    parent = None
    if parent_run is not None:
        parent = next(r for r in parent_run.surveys if r.gene == gene)
    record = SurveyRecord(
        gene=gene, archive=archive,
        chart=0, history=np.zeros((2, 5)),
        landscape=np.zeros((2, LANDSCAPE_WIDTH)),
        moves=np.zeros((2, 4, len(MOVE_COUNTERS)), dtype=np.int64),
        qd=np.array([[logL, 1.0, logL]] * 2),
        checkpoint_seconds=(1.0,), halted=True,
        halt_iter=1, model="lg", n_iters=100, seed=asked.seed, device="cpu",
        n_walkers=n_walkers, checkpoint_every=checkpoint_every,
        wall_seconds=1.0, cpu_seconds=1.0,
        parent=AB_INITIO if parent is None else parent_run.run_id,
        parent_seal="" if parent is None else parent.seal,
        start_state="" if parent is None else parent.state_digest,
        task_params=params_dict(asked), params=params_dict(ran),
        engine="cpu", precision=dict(precision or {}))
    record.task_digest = record_task_digest(record, framework)
    seal_record(record, framework)
    return record


def make_run(framework, label, records, when="2026-01-01T00:00:00+00:00"):
    return Run(label=label, surveys=records,
               provenance={"framework_digest": framework.digest(),
                           "host": "testhost", "started": when},
               timing={"total/wall": 2.0, "total/cpu": 2.0,
                       "started": when, "finished": when})


@pytest.fixture
def framework(synthetic_spec):
    return Framework.build(synthetic_spec)


@pytest.fixture
def two_run_survey(framework):
    """Two runs, each surveying two genes, and gA surveyed by both."""
    first = make_run(framework, "first",
                     [make_record(framework, "gA", task="a" * 64),
                      make_record(framework, "gB", task="b" * 64)])
    second = make_run(framework, "second",
                      [make_record(framework, "gA", task="a" * 64, logL=-90.0),
                       make_record(framework, "gC", task="c" * 64)],
                      when="2026-02-02T00:00:00+00:00")
    return Survey(framework=framework, runs=[first, second],
                  description="# note")


@pytest.fixture
def three_run_survey(two_run_survey, extra_run):
    two_run_survey.runs.append(extra_run)
    return two_run_survey


@pytest.fixture
def extra_run(framework):
    return make_run(framework, "third",
                    [make_record(framework, "gB", task="d" * 64)],
                    when="2026-03-03T00:00:00+00:00")


@pytest.fixture
def foreign_run(synthetic_spec):
    other = Framework.build(
        FrameworkSpec(**{**synthetic_spec.__dict__, "w": 0.25}))
    return make_run(other, "elsewhere", [make_record(other, "gA")])


def _arithmetic_params():
    from hifuku.wgsl.arithmetic import ARITHMETICS
    return [pytest.param(a, id=str(a)) for a in ARITHMETICS]


@pytest.fixture(params=_arithmetic_params())
def each_arithmetic(request, monkeypatch):
    """Run the test once for each float-float variant this device supports.

    By default only the variant that production chooses runs; the items of
    the other variants are in the group arithmetic_variants (see
    ``_mark_arithmetic_variants``).  The fixture pins the process's choice,
    so that every call of ``choose_arithmetic()`` in the test, in the test's
    helpers and in the production code it calls, returns this variant.  A
    variant the device does not support is skipped, with the reason.
    """
    from hifuku.wgsl import likelihood
    from tests.wgsl_support import skip_unsupported
    skip_unsupported(request.param)
    monkeypatch.setitem(likelihood._CHOSEN, "choice", request.param)
    return request.param
