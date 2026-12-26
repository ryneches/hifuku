"""The pieces of the browser export: limits, the recorder, and the files."""
import dataclasses
import hashlib
import importlib.util
import json
import re
from pathlib import Path

import numpy as np
import pytest

from tests.scheduling import shared_object
from tests.wgsl_support import device_reason

ROOT = Path(__file__).resolve().parents[1]

pytestmark = pytest.mark.skipif(device_reason() is not None,
                                reason=device_reason() or "")


def test_limited_caps_every_limit_and_restores_them():
    from hifuku.wgsl import device
    before = (device.storage_limit(), device.buffer_limit(), device.workgroup_limit())
    with device.limited(storage=1024, buffer=2048, workgroups=7):
        assert device.storage_limit() == min(1024, before[0])
        assert device.buffer_limit() == min(2048, before[1])
        assert device.workgroup_limit() == min(7, before[2])
    assert (device.storage_limit(), device.buffer_limit(),
            device.workgroup_limit()) == before


def test_grid_splits_at_the_limited_workgroup_count():
    from hifuku.wgsl import device
    from hifuku.wgsl.resident import Resident
    r = Resident()
    with device.limited(workgroups=10):
        assert r.grid(25) == (10, 3)


def test_recording_logs_allocations_writes_and_runs_in_words():
    from hifuku.wgsl.resident import Resident, recording
    r = Resident()
    with recording() as log:
        r.alloc("a", np.uint32, (8,), fill=3)
        r.alloc("b", np.int64, (3,))
        r.write("b", np.array([5, -1], np.int64), 1)
    kinds = [op[0] for op in log]
    assert kinds == ["alloc", "run", "alloc", "write"]
    assert log[0] == ("alloc", "a", 8)
    assert log[2] == ("alloc", "b", 6)
    name, offset, words = log[3][1:]
    assert (name, offset) == ("b", 2)
    assert words.dtype == np.uint32 and words.size == 4
    code, groups, bindings, needs_runtime, step = log[1][1][0]
    assert bindings[0] == "a" and step == "fill" and not needs_runtime
    r.release()


def test_nothing_is_logged_outside_recording():
    from hifuku.wgsl.resident import Resident, recording
    r = Resident()
    with recording() as log:
        pass
    r.alloc("c", np.uint32, (4,))
    assert log == []
    r.release()


def _exporter():
    spec = importlib.util.spec_from_file_location(
        "hifuku_web_export", ROOT / "scripts" / "web_export.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_export_embeds_only_the_release_part_of_the_version(monkeypatch):
    # The CI cache of the export is keyed on the release part alone
    # (scripts/export_key.py), so the export must not hold the commit.
    import hifuku.walker_probe
    monkeypatch.setattr(hifuku.walker_probe, "_version", lambda: "0.30.1.dev152+g3c0eed06f")
    assert _exporter()._release() == "0.30.1"


def _words(b64: str) -> np.ndarray:
    import base64
    return np.frombuffer(base64.b64decode(b64), dtype="<u4")


@pytest.fixture(scope="module")
def synthetic_task():
    """Gene A of the synthetic example, prepared and recorded as the export
    prepares it."""
    from hifuku.batch import WorkSpec
    from hifuku.survey_io import SurveyRun
    from hifuku.wgsl.arithmetic import ARITHMETICS
    web = _exporter()
    framework, _spec, batch = web.framework_for("synthetic_2d", "branch_score")
    batch.work = [WorkSpec(chart=0, genes=list(framework.labels))]
    batch.params = {**batch.params, "seed": web.SEED}
    run = SurveyRun.prepare(batch, framework, device="wgsl")
    task = [t for t in run.tasks if t.chart == 0][0]
    record, _roles, handle, _backend = web.prepare_task(run, task, ARITHMETICS[0])
    handle.archive.resident.release()
    return record


def test_the_device_inputs_are_the_data_the_setup_writes(synthetic_task):
    """Each data write of the recorded setup is a device input, computed apart
    from the recording: the browser builds the setup from these inputs."""
    from hifuku.wgsl.xoroshiro import initial_states
    record = synthetic_task
    inputs = record["inputs"]
    written = {}
    for op in record["setup"]:
        if op["op"] == "write":
            written.setdefault(op["name"], []).append((op["offset"], _words(op["data"])))
    for buffer, key in (("walk_peel_inputs", "peel_inputs"),
                        ("walk_place_data", "place_data"), ("walk_model", "model")):
        (offset, words), = written[buffer]
        assert offset == 0 and np.array_equal(words, _words(inputs[key])), buffer
    (offset, rng), = written["walk_rng"]
    want = initial_states(record["M"], inputs["rng_seed"]).view(np.uint32).ravel()
    assert offset == 0 and np.array_equal(rng, want)
    # The start tree goes into every walker, and the walk's stages score it.
    (offset, states), = written["walk_states"]
    start = _words(inputs["start_state"])
    assert offset == 0 and np.array_equal(states, np.tile(start, record["M"]))
    assert "cand_state" not in written and "cand" not in written
    assert {k: inputs["sizes"][k] for k in ("n_leaves", "n_nodes", "K")} == {
        "n_leaves": record["n_leaves"], "n_nodes": record["n_nodes"], "K": record["K"]}


def test_the_walk_buffers_and_the_requested_parameters_size_the_setup(synthetic_task):
    """Each walk buffer is its words per walker times the walker count, and
    the requested parameters, fitted to the walker count, are the task's."""
    from hifuku.params import ArchiveParams
    from hifuku.seal import params_dict
    record = synthetic_task
    allocs = {op["name"]: op["words"] for op in record["setup"] if op["op"] == "alloc"}
    buffers = record["inputs"]["walk_buffers"]
    assert [name for name, _ in buffers] == [n for n in allocs if n.startswith("walk_")
                                            and n in dict(buffers)]
    for name, words in buffers:
        assert allocs[name] == record["M"] * words, name
    # The run asks for the niche side as "auto", and the driver settles it
    # before the fit, as the page does.
    requested = ArchiveParams.from_record(record["inputs"]["requested"])
    assert requested.needs_a_cell
    requested = requested.with_cell(record["params"]["cell"])
    assert params_dict(requested.fitted(record["M"])) == record["params"]
    # The fit's rule, under the limits of the export, gives the walker count.
    from hifuku.constants import ARCHIVE_WALK_M, WEBGPU_DEFAULT_LIMITS
    walkers = min(ARCHIVE_WALK_M, WEBGPU_DEFAULT_LIMITS["workgroups"],
                  WEBGPU_DEFAULT_LIMITS["storage"] // max(record["inputs"]["walker_bytes"]))
    assert walkers == record["M"]


def test_a_kernel_template_holds_all_that_depends_on_the_walker_count():
    """One task prepared at two walker counts gives the same template for
    every kernel, and each template, filled with the source's own literals,
    gives back the source: so the browser makes the kernels for any walker
    count."""
    import dataclasses
    from hifuku.batch import WorkSpec
    from hifuku.survey_io import SurveyRun
    from hifuku.wgsl.arithmetic import ARITHMETICS
    web = _exporter()
    framework, _spec, batch = web.framework_for("synthetic_2d", "branch_score")
    batch.work = [WorkSpec(chart=0, genes=list(framework.labels))]
    run = SurveyRun.prepare(batch, framework, device="wgsl")
    task = [t for t in run.tasks if t.chart == 0][0]
    made = {}
    for walkers in (512, 96):
        run.params = dataclasses.replace(run.params, n_walkers=walkers)
        record, roles, handle, _ = web.prepare_task(run, task, ARITHMETICS[0])
        layout = web.layout_values(handle.archive)
        handle.archive.resident.release()
        made[walkers] = (record["M"], roles, layout)
    (m1, roles1, layout1), (m2, roles2, layout2) = made[512], made[96]
    assert (m1, m2) == (512, 96) and layout1 != layout2
    assert roles1.keys() == roles2.keys()
    for role in roles1:
        template = web.kernel_template(role, roles1[role])
        assert web.kernel_template(role, roles2[role]) == template, role
        for source in (roles1[role], roles2[role]):
            assert web.fill_template(template, web.template_values(role, source)) == source, role


def test_every_task_and_run_gives_one_template_of_each_kernel():
    """Tasks of two sizes and two models, with another move mix and scale
    width, give the same template of every kernel: the placeholders hold
    every constant that a task or a run sets."""
    import dataclasses
    from hifuku.batch import WorkSpec
    from hifuku.survey_io import SurveyRun
    from hifuku.wgsl.arithmetic import ARITHMETICS
    web = _exporter()
    templates, sources = {}, 0
    for dataset, changes in (("synthetic_2d", {}),
                             ("synthetic_2d", {"p_move_spr": 0.3, "p_move_nni": 0.3,
                                               "p_move_slide": 0.3, "p_move_scale": 0.1,
                                               "scale_width": 3.0, "sigma_slide": 0.05})):
        framework, _spec, batch = web.framework_for(dataset, "branch_score")
        batch.work = [WorkSpec(chart=0, genes=list(framework.labels)[:2])]
        run = SurveyRun.prepare(batch, framework, device="wgsl")
        run.params = dataclasses.replace(run.params, **changes)
        for task in [t for t in run.tasks if t.chart == 0]:
            _record, roles, handle, _ = web.prepare_task(run, task, ARITHMETICS[0])
            handle.archive.resident.release()
            for role, code in roles.items():
                template = web.kernel_template(role, code)
                assert templates.setdefault(role, template) == template, role
                sources += 1
    assert sources > len(templates)


def _quartet_task():
    from hifuku.batch import WorkSpec
    from hifuku.survey_io import SurveyRun
    from hifuku.wgsl.arithmetic import ARITHMETICS
    web = _exporter()
    dataset = web.QUARTET_FRAMEWORKS["ncldv_markers_quartet"]
    framework, _spec, batch = web.framework_for(dataset, "quartet")
    batch.work = [WorkSpec(chart=0, genes=[web.QUARTET_GENE])]
    batch.params = {**batch.params, "seed": web.SEED}
    run = SurveyRun.prepare(batch, framework, device="wgsl")
    task = [t for t in run.tasks if t.chart == 0][0]
    record, roles, handle, _backend = web.prepare_task(run, task, ARITHMETICS[0])
    handle.archive.resident.release()
    return {"framework": framework, "run": run, "task": task,
            "record": record, "roles": roles, "placement": handle.placement}


@pytest.fixture
def quartet_task(tmp_path_factory):
    """The quartet example's task of QUARTET_GENE, prepared and recorded as
    the export prepares it, with its framework, run and roles, and the export
    script as ``web``.

    The task is prepared once per suite run; each test gets its own copy.  A
    module does not pickle, so each test loads the export script again."""
    task = shared_object(tmp_path_factory, "test_web_export-quartet_task", _quartet_task)
    return {"web": _exporter(), **task}


def test_a_quartet_task_writes_the_tables_of_its_placement(quartet_task):
    """The setup of a quartet task writes the quartet tables of the placement
    of the gene, allocates the column buffer for N_g quartets, and runs the
    column and quartet placement kernels."""
    from hifuku.wgsl import placement as wp
    s = quartet_task
    record, placement = s["record"], s["placement"]
    assert record["quartet_n"] == placement.n
    assert len(placement.triangle.tree_metric.sample) == placement.n
    inputs = record["inputs"]
    buffers = dict(inputs["walk_buffers"])
    assert buffers["walk_quartet_cols"] == wp.column_words(placement.n)
    assert "walk_place_scratch" not in buffers
    written = {op["name"]: _words(op["data"]) for op in record["setup"] if op["op"] == "write"}
    assert np.array_equal(written["walk_place_data"], _words(inputs["place_data"]))
    leaves = record["canon"]
    assert len(leaves) == record["n_leaves"]
    roles = {step["role"] for op in record["setup"] if op["op"] == "run" for step in op["steps"]}
    assert {"stage.columns", "stage.quartet_placement"} <= roles
    assert "stage.placement" not in roles


def test_the_quartet_kernel_templates_give_back_their_sources(quartet_task):
    """Each kernel of a quartet task, its two quartet kernels included, gives
    a template that, filled with the source's own literals, gives back the
    source."""
    web, roles = quartet_task["web"], quartet_task["roles"]
    assert {"stage.columns", "stage.quartet_placement"} <= set(roles)
    for role, source in roles.items():
        template = web.kernel_template(role, source)
        assert web.fill_template(template, web.template_values(role, source)) == source, role


def test_the_quartet_framework_file_round_trips_the_metric_and_the_survey_sample(quartet_task):
    """The quartet fields of the framework file give back the constants of
    the framework, the salt as an exact integer included, and N_g of the
    gene is the sample size that a survey of the gene stores."""
    import dataclasses
    import warnings
    from hifuku.cpu_backend import CpuBackend
    from hifuku.driver import run_survey
    s = quartet_task
    web, framework, record = s["web"], s["framework"], s["record"]
    fields = json.loads(json.dumps(web.quartet_fields(framework, [record])))
    q = fields["quartet"]
    assert fields["metric"] == "quartet"
    assert int(q["salt"]) == framework.quartet_salt
    assert (q["k"], q["n"], q["rho"], q["x_star"]) == (
        framework.quartet_k, framework.quartet_n, framework.quartet_rho,
        framework.quartet_x_star)
    assert fields["quartet_n"] == {web.QUARTET_GENE: record["quartet_n"]}
    params = dataclasses.replace(s["run"].params, n_iters=2, checkpoint_every=1,
                                 n_walkers=1, walk_steps=1, halt=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = run_survey(CpuBackend(), s["run"].context(s["task"]), params, monitor=False)
    assert result.quartet_n == fields["quartet_n"][web.QUARTET_GENE]


def test_the_pair_kernel_is_a_template_of_the_sample_size_and_its_constants_are_exported(quartet_task):
    from hifuku.constants import QUARTET_PAIR_SUBMIT, QUARTET_PAIR_THREADS
    from hifuku.wgsl.pairs import pairs_source
    web, framework = quartet_task["web"], quartet_task["framework"]
    metric = quartet_task["placement"].triangle.tree_metric
    source = pairs_source(metric, 777)
    template = web.kernel_template(web.PAIR_ROLE, source)
    assert "{N_QUARTETS}" in template and "777u" not in template
    # The scale constant is the framework's, so the page sets it.
    assert "{K_SCALE}" in template
    k_scale = re.search(r"const K_SCALE: f32 = (.+);", source)[1]
    assert web.fill_template(template, {"N_QUARTETS": "777u", "K_SCALE": k_scale}) == source
    # The template is that of any sample size and any scale constant.
    assert web.kernel_template(web.PAIR_ROLE, pairs_source(metric, 5)) == template
    other = dataclasses.replace(metric, k=2.0 * metric.k)
    assert web.kernel_template(web.PAIR_ROLE, pairs_source(other, 5)) == template
    fields = json.loads(json.dumps(web.quartet_fields(framework, [quartet_task["record"]])))
    assert fields["quartet"]["pair_threads"] == QUARTET_PAIR_THREADS
    assert fields["quartet"]["pair_submit"] == QUARTET_PAIR_SUBMIT


def test_a_quartet_task_exports_the_pair_kernel_beside_its_own(quartet_task):
    web = quartet_task["web"]
    exported = web.exported_roles(quartet_task["roles"], quartet_task["placement"])
    assert set(exported) - set(quartet_task["roles"]) == {web.PAIR_ROLE}
    assert all(exported[r] == c for r, c in quartet_task["roles"].items())
    assert web.exported_roles(quartet_task["roles"], None) == quartet_task["roles"]


@pytest.fixture
def short_quartet_survey(quartet_task):
    """A survey of QUARTET_GENE on the CPU backend, short enough for a fast
    test, as ``(archive, quartet_n)``."""
    import dataclasses
    import warnings
    from hifuku.cpu_backend import CpuBackend
    from hifuku.driver import run_survey
    s = quartet_task
    params = dataclasses.replace(s["run"].params, n_iters=300, checkpoint_every=10,
                                 n_walkers=4, walk_steps=2, halt=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = run_survey(CpuBackend(), s["run"].context(s["task"]), params, monitor=False)
    return result.archive, int(result.quartet_n)


def test_the_fixtures_of_a_survey_hold_the_subset_the_tree_and_the_places(
        quartet_task, short_quartet_survey, monkeypatch):
    web, framework = quartet_task["web"], quartet_task["framework"]
    archive, quartet_n = short_quartet_survey
    n = len(archive.elites)
    assert n >= 4
    monkeypatch.setattr(web, "_PAIR_FIXTURE_SIZES", (4,))
    monkeypatch.setattr(web, "_PAIR_FIXTURE_MIN_ELITES", 4)
    made = web._gene_fixtures(framework, web.QUARTET_GENE, archive, quartet_n)
    assert not isinstance(made, str), made
    pairs, layers = json.loads(json.dumps(made))
    sub = pairs["subset"]
    assert pairs["n_elites"] == n and sub["size"] == len(sub["indices"]) == 4
    assert sub["indices"] == [sub["offset"] + sub["stride"] * k for k in range(4)]
    keys = list(archive.elites)
    assert pairs["keys"] == [list(keys[k]) for k in sub["indices"]]
    assert len(pairs["squared"]) == len(pairs["bound"]) == 6
    assert pairs["no_near_tie"] is True and len(pairs["edges"]) == 3
    # The digests of the host columns of the chosen elites, and their s.
    from hifuku.metric import QuartetSample
    from hifuku.tree_io import read_tree
    from hifuku.wgsl.pairs import pair_columns
    trees = [read_tree(t, framework.taxon_table, from_string=True) for t in pairs["newick"]]
    metric = framework.charts[0].triangle.tree_metric
    sample = QuartetSample(pairs["taxa_global"], n=metric.n, salt=metric.salt)
    top, central, s = pair_columns(metric, trees, sample)
    assert pairs["columns"] == {"top_sha256": hashlib.sha256(top.tobytes()).hexdigest(),
                                "central_sha256": hashlib.sha256(central.tobytes()).hexdigest(),
                                "s": s.tolist()}
    assert layers["gene"] == web.QUARTET_GENE and layers["cases"]
    assert layers["missing"]["removed"] in layers["placement_taxa"]
    # Each case's place is what locate_tree gives for its tree, on the anchor
    # distances on the placement taxa of the gene.
    from hifuku.archive import locate_tree
    placed = framework.anchors_on_placement_taxa(0, web.QUARTET_GENE, n=quartet_n)
    for case in layers["cases"]:
        tree = read_tree(case["newick"], framework.taxon_table, from_string=True)
        lam1, lam2, z = locate_tree(tree, framework.taxon_table, placed)
        assert case["lam"] == pytest.approx([lam1, lam2], abs=1e-9)
        assert case["z"] == pytest.approx(z, abs=1e-9)
    # A survey with fewer elites than the fixture's floor names its reason.
    monkeypatch.setattr(web, "_PAIR_FIXTURE_MIN_ELITES", n + 1)
    assert web._gene_fixtures(framework, web.QUARTET_GENE, archive, quartet_n) == f"{n} elites"


def test_a_near_tie_in_the_minimum_spanning_tree_is_found():
    """Three points on a line, at squared distances 1 from the first to the
    second and 1 + gap from the first to the third.  The two edges compete
    at the first step of Prim's algorithm, so the tree is unambiguous only
    when the gap exceeds the sum of their bounds."""
    web = _exporter()

    def matrix(gap):
        return np.array([[0.0, 1.0, 1.0 + gap], [1.0, 0.0, 4.0], [1.0 + gap, 4.0, 0.0]])

    def bounds(b):
        return np.full((3, 3), b)

    assert web.mst_has_no_near_tie(matrix(0.5), bounds(0.1))
    assert not web.mst_has_no_near_tie(matrix(0.5), bounds(0.25))
    assert not web.mst_has_no_near_tie(matrix(0.0), bounds(0.0))
    assert web.mst_has_no_near_tie(matrix(1e-9), bounds(0.0))
    assert web.mst_has_no_near_tie(np.zeros((2, 2)), bounds(0.1))


def test_the_near_tie_check_runs_at_every_step_of_prim():
    """The first step is clear, and the competing edges meet at the second
    step only, from the points that joined."""
    web = _exporter()
    D = np.array([[0.0, 1.0, 9.0, 9.0],
                  [1.0, 0.0, 4.0, 4.05],
                  [9.0, 4.0, 0.0, 9.0],
                  [9.0, 4.05, 9.0, 0.0]])
    assert web.mst_has_no_near_tie(D, np.full((4, 4), 0.01))
    assert not web.mst_has_no_near_tie(D, np.full((4, 4), 0.03))


def test_a_subset_without_a_near_tie_is_taken_from_points_that_have_one():
    """Sixty points on a line, spaced by 1 in d^2, with a bound of 0.7 on each
    pair: every neighboring pair is a near-tie of the next, so the whole set
    fails.  Every third point is 3 apart and passes."""
    web = _exporter()
    t = np.arange(60.0)
    squared = np.abs(t[:, None] - t[None, :])
    bound = np.full_like(squared, 0.7)
    assert not web.mst_has_no_near_tie(squared, bound)
    subset = web._subset_without_near_tie(squared, bound)
    chosen = subset["indices"]
    assert subset["size"] == len(chosen) and subset["size"] in web._PAIR_FIXTURE_SIZES
    assert list(chosen) == list(range(subset["offset"],
                                      subset["offset"] + subset["stride"] * subset["size"],
                                      subset["stride"]))
    assert web.mst_has_no_near_tie(squared[np.ix_(chosen, chosen)],
                                   bound[np.ix_(chosen, chosen)])
    assert web._subset_without_near_tie(squared, np.full_like(squared, 1e3)) is None


def test_a_subset_may_need_a_nonzero_offset():
    """Points 0 and 1 of the line are 1e-3 apart, so each subset that holds
    point 0 has a near-tie at the first Prim step; the subsets of offset 1
    are clear."""
    web = _exporter()
    t = np.arange(40.0) * 10.0
    t[1] = t[0] + 1e-3
    t[2] = t[0] + 2e-3
    squared = np.abs(t[:, None] - t[None, :])
    bound = np.full_like(squared, 0.5)
    subset = web._subset_without_near_tie(squared, bound)
    assert subset is not None and subset["offset"] > 0
    assert 0 not in subset["indices"]


def test_kernels_of_another_metric_join_the_kernel_files():
    """A role that the kernel files lack is added, and a role that they hold
    with another template is refused."""
    web = _exporter()
    kernels = {"v": {"templates": {"stage.peel": "a"}, "sources": {"a": "peel"}}}
    web.add_kernels(kernels, {"v": {"templates": {"stage.peel": "a", "stage.columns": "b"},
                                    "sources": {"a": "peel", "b": "columns"}}}, "q")
    assert kernels["v"]["templates"] == {"stage.peel": "a", "stage.columns": "b"}
    assert kernels["v"]["sources"]["b"] == "columns"
    with pytest.raises(RuntimeError, match="stage.peel"):
        web.add_kernels(kernels, {"v": {"templates": {"stage.peel": "c"},
                                        "sources": {"c": "other"}}}, "q")


def test_the_export_writes_each_example_as_its_alignment_files(tmp_path):
    """The manifest names each example and lists its files, and each file is
    a copy of the study's alignment file, byte for byte.  A file that an
    earlier export left in the folder of the examples is removed."""
    web = _exporter()
    stale = tmp_path / "examples" / "synthetic_2d" / "framework.json"
    stale.parent.mkdir(parents=True)
    stale.write_text("{}")
    web.write_examples(tmp_path)
    manifest = json.loads((tmp_path / "examples" / "index.json").read_text())
    assert manifest["schema"] == 1
    assert set(manifest["examples"]) == set(web.DATASETS) == set(web.EXAMPLE_NAMES)
    for key, example in manifest["examples"].items():
        folder, pattern, _model = web.DATASETS[key]
        study = {p.name: p for p in folder.glob(pattern)}
        assert example["name"] == web.EXAMPLE_NAMES[key]
        assert example["files"] == sorted(study, key=lambda n: (Path(n).stem, n))
        written = {p.name for p in (tmp_path / "examples" / key).iterdir()}
        assert written == set(study), key
        for name, path in study.items():
            assert (tmp_path / "examples" / key / name).read_bytes() == path.read_bytes(), name
    assert not list((tmp_path / "examples").rglob("framework.json"))


#: The files that the application page and its tests read.  The export is
#: not in the repository: CI writes it before it builds the site and before
#: it runs the JavaScript tests, so it is always made from the code at hand.
_PAGE_FILES = {"probe.json", "profile.json", "bench.json", "examples/index.json",
               "kernels-fast-fma.json", "kernels-fast-split.json", "kernels-int-split.json",
               "defaults.json"}
#: The frameworks that Python builds from the example alignments, which the
#: JavaScript tests read.
_FRAMEWORK_FIXTURES = {"synthetic_2d.json", "ncldv_markers.json", "ncldv_markers_quartet.json"}
_FIXTURES = {"landscape.json", "wendland.json", "halt.json",
             "pass.json", "pass_m96.json", "newick.json", "survey.json", "setup.json",
             "params.json", "host_math.json", "archives.json", "quartet.json",
             "quartet_pairs.json", "quartet_layers.json", "quartet_build.json"}


# -- the quartet framework build ---------------------------------------------------

def _quartet_pool():
    """Four related trees on 40 taxa: one random tree, and three copies with
    their edge lengths moved by random factors.  One copy lacks five taxa, so
    that its pairs have other shared taxa than the rest."""
    import copy
    from hifuku.taxa import TaxonTable
    from tests.test_quartet_metric import make_tree
    rng = np.random.default_rng(11)
    table = TaxonTable()
    base = make_tree(40, rng, table, zero_fraction=0.0)
    trees = [base]
    for _ in range(3):
        tree = copy.deepcopy(base)
        tree.edge_len = base.edge_len * rng.lognormal(0.0, 0.4, size=base.edge_len.shape)
        trees.append(tree)
    kept = [t for t in trees[3].leaf_labels][5:]
    trees[3] = trees[3].restrict(kept)
    from hifuku.archive import _set_global_leaf_indices
    for tree in trees:
        _set_global_leaf_indices(tree, table)
    return trees, ["g0", "g1", "g2", "g3"], table


_BUILD_FIELDS = {
    "pairs": {"pair", "labels", "taxa_global", "n", "dist", "qual", "baseline", "floor",
              "passes", "dist_bound", "qual_bound", "floor_bound", "groups", "groups_digest"},
    "triples": {"triples", "Q", "chosen", "anchors", "genes", "misfit", "misfit_bound",
                "unplaced"},
    "margins": {"pair_gate", "triple_quality", "assignment", "selection_tolerance",
                "selection_order", "sample_size"},
}


def test_the_quartet_build_record_holds_the_build_and_its_bounds():
    import warnings
    from hifuku.charts import LooseAnchorFrameWarning, chart_table
    from hifuku.metric import QuartetMetric
    trees, labels, table = _quartet_pool()
    record = _exporter().quartet_build_record(trees, labels, table)
    assert {"labels", "taxa", "k", "pairs", "triples", "quartet_n", "margins"} <= set(record)
    assert record["labels"] == labels and record["taxa"] == list(table.labels)
    assert {"value", "k_bound", "anchors"} <= set(record["k"])
    assert all({"s", "c_bar", "s_bound", "c_bar_bound"} <= set(a)
               for a in record["k"]["anchors"].values())
    assert len(record["pairs"]) == 6
    for pair in record["pairs"]:
        assert _BUILD_FIELDS["pairs"] <= set(pair)
        assert pair["dist_bound"] > 0 and pair["qual_bound"] > 0 and pair["floor_bound"] > 0
    # The pairs of the copy that lacks five taxa share 35 taxa, the others 40.
    assert sorted(len(p["taxa_global"]) for p in record["pairs"]) == [35, 35, 35, 40, 40, 40]
    assert _BUILD_FIELDS["triples"] <= set(record["triples"])
    assert _BUILD_FIELDS["margins"] == set(record["margins"])
    for kind in ("pair_gate", "triple_quality", "assignment"):
        m = record["margins"][kind]
        assert m["margin"] > m["bound"] > 0, kind
    # The chosen rows are those of the chart search.
    metric = QuartetMetric.from_anchors(trees, labels=labels)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", LooseAnchorFrameWarning)
        rows = chart_table(trees, labels, metric).select()
    assert record["triples"]["chosen"] == rows.tolist()
    assert record["k"]["value"] == metric.k
    placed = [g for genes in record["triples"]["genes"] for g in genes]
    assert sorted(placed) == labels and record["triples"]["unplaced"] == []
    assert set(record["quartet_n"]) == set(labels)
    for gene, sizes in record["quartet_n"].items():
        assert sizes["n"] == min(max(sizes["cell_n"], sizes["floor_n"]),
                                 metric.n), gene


def test_a_pair_quality_within_its_bound_of_its_floor_is_refused(monkeypatch):
    import hifuku.charts as charts
    trees, labels, table = _quartet_pool()
    assess = charts.anchor_assessments

    def near_tie(anchor_trees, metric):
        # The floor of the first pair one unit in the last place below its
        # quality: the pair passes, by less than the bounds.
        D, B, F = assess(anchor_trees, metric)
        F = F.copy()
        F[0, 1] = F[1, 0] = np.nextafter(B[0, 1], -np.inf)
        return D, B, F

    monkeypatch.setattr(charts, "anchor_assessments", near_tie)
    web = _exporter()
    with pytest.raises(web.MarginError, match="the pair gate: .* the pair g0 and g1"):
        web.quartet_build_record(trees, labels, table)


@pytest.mark.slow
@pytest.mark.export_full
def test_the_quartet_build_of_the_example_is_the_exported_framework():
    """The quartet framework build of the NCLDV example gives the charts,
    the genes, k and N_g of the exported framework.

    This test is in the group export_full.  The build logic is checked on 40
    synthetic taxa by test_the_quartet_build_record_holds_the_build_and_its_bounds."""
    web = _exporter()
    dataset = web.QUARTET_FRAMEWORKS["ncldv_markers_quartet"]
    record = web.quartet_build_fixture(dataset)
    framework, spec, batch = web.framework_for(dataset, "quartet")
    assert [tuple(a) for a in record["triples"]["anchors"]] == [tuple(c) for c in spec.charts]
    assert record["triples"]["genes"] == [list(w.genes) for w in batch.work]
    assert record["triples"]["unplaced"] == []
    assert record["k"]["value"] == framework.quartet_k
    # N_g of each gene on its chart; the genes of chart 0 have it in the
    # framework file too.
    for gene in batch.work[0].genes:
        assert record["quartet_n"][gene]["chart"] == record["triples"]["chosen"][0]
    for kind, m in record["margins"].items():
        assert m["margin"] > 0, kind
        if m["bound"] is not None:
            assert m["margin"] > m["bound"], kind
    for kind in ("pair_gate", "triple_quality", "assignment"):
        assert record["margins"][kind]["bound"] is not None, kind


@pytest.mark.slow
@pytest.mark.export_full
def test_the_export_writes_every_file_the_page_and_its_tests_read(tmp_path):
    """The export writes each file that the page and its tests read, and the
    files hold what the page expects.

    This test is in the group export_full.  The web job of CI writes the
    export with ``make export`` and then runs the JavaScript tests, which read
    each exported file.  The other tests of this file check the functions of
    the export on the synthetic example and on one quartet task."""
    from hifuku.constants import WEBGPU_DEFAULT_LIMITS
    from hifuku.wgsl.device import buffer_limit, storage_limit, workgroup_limit
    own = {"storage": storage_limit(), "buffer": buffer_limit(),
           "workgroups": workgroup_limit()}
    short = {k: v for k, v in own.items() if v < WEBGPU_DEFAULT_LIMITS[k]}
    if short:
        pytest.skip(f"this device's limits {short} are below the WebGPU defaults "
                    f"that the export is sized to")
    app, fixtures = tmp_path / "app", tmp_path / "fixtures"
    _exporter().main(["--app", str(app), "--fixtures", str(fixtures)])
    written = {p.relative_to(app).as_posix() for p in app.rglob("*.json")}
    assert _PAGE_FILES <= written, sorted(_PAGE_FILES - written)
    # One kernel file for each variant serves every dataset, a reader's own
    # included.
    assert not [n for n in written if n.startswith("examples/") and "kernels-" in n]
    assert {p.name for p in fixtures.glob("*.json")} == _FIXTURES
    assert {p.name for p in (fixtures / "frameworks").glob("*.json")} == _FRAMEWORK_FIXTURES
    # Each kernel source matches the digest it is stored under; the page
    # refuses a source that does not.
    for path in app.rglob("kernels-*.json"):
        data = json.loads(path.read_text())
        wrong = [d for d, source in data["sources"].items()
                 if hashlib.sha256(source.encode()).hexdigest() != d]
        assert not wrong, f"{path.name}: {len(wrong)} sources do not match their digests"
        # The page makes each kernel from its template, so only templates
        # are exported.
        assert set(data) == {"schema", "variant", "templates", "sources"}, path.name
    # The page makes every framework and task from the alignment files of an
    # example, as from a reader's files: the page data holds no framework.
    # The frameworks that Python built from the same files, with their
    # tasks, setups and seeds, are fixtures of the page's tests only.
    assert not list(app.rglob("framework.json"))
    for path in (fixtures / "frameworks").glob("*.json"):
        framework = json.loads(path.read_text())
        assert "tasks" not in framework, path
        assert not {"anchors", "anchor_trees", "taxa"} & set(framework), path
        assert "vertices" not in framework["chart"], path
        assert set(framework["chart"]["anchors"]) <= set(framework["alignments"]), path
        assert all(text.lstrip().startswith(">") for text in framework["alignments"].values()), path
        assert framework["requested"]["cell"] == "auto", path
    setup = json.loads((fixtures / "setup.json").read_text())
    for dataset, genes in setup.items():
        for gene, made in genes.items():
            assert made["task"]["gene"] == gene, (dataset, gene)
            assert not {"M", "params", "per_checkpoint", "n_checkpoints", "grid"} & set(made["task"])
    # The quartet framework names its metric, holds N_g of every gene, and
    # its fixture holds the setup and the triangle of every gene.
    example = json.loads((fixtures / "frameworks" / "ncldv_markers_quartet.json").read_text())
    quartet = json.loads((fixtures / "quartet.json").read_text())
    assert example["metric"] == "quartet"
    assert set(example["quartet_n"]) == set(example["alignments"])
    for gene, made in quartet["setup"]["ncldv_markers_quartet"].items():
        assert made["task"]["quartet_n"] == example["quartet_n"][gene] == made["triangle"]["n"]
    # Every kernel file holds the pair kernel, and the framework file holds
    # its constants.
    for path in app.glob("kernels-*.json"):
        assert "pairs.quartet" in json.loads(path.read_text())["templates"], path.name
    assert example["quartet"]["pair_threads"] > 0 and example["quartet"]["pair_submit"] > 0
    # The constants of the quartet framework build reach the page, and the
    # fixture of that build holds every margin within its bound.
    from hifuku.constants import (QUARTET_FLOOR_BINS, QUARTET_QUALITY_DELTA,
                                  QUARTET_SECOND_ORDER_TOLERANCE)
    defaults = json.loads((app / "defaults.json").read_text())["constants"]
    assert defaults["quartet_floor_bins"] == QUARTET_FLOOR_BINS
    assert defaults["quartet_quality_delta"] == QUARTET_QUALITY_DELTA
    assert defaults["quartet_second_order_tolerance"] == QUARTET_SECOND_ORDER_TOLERANCE
    build = json.loads((fixtures / "quartet_build.json").read_text())
    assert build["triples"]["anchors"] and set(build["quartet_n"]) == set(example["alignments"])
    assert all(m["bound"] is None or m["margin"] > m["bound"] for m in build["margins"].values())
    for gene in example["chart"]["genes"]:
        assert build["quartet_n"][gene]["n"] == example["quartet_n"][gene], gene
    # The pair fixture: the distances of every pair of the elites, a bound for
    # each, the tree, and the check that it has no near-tie, which the check
    # repeats here from the stored values.
    pairs = json.loads((fixtures / "quartet_pairs.json").read_text())
    n = len(pairs["newick"])
    assert n >= 6 and len(pairs["squared"]) == len(pairs["bound"]) == n * (n - 1) // 2
    assert pairs["no_near_tie"] is True and np.isfinite(pairs["extension"])
    assert len(pairs["edges"]) == n - 1 and np.array(pairs["x"]).shape == (n, 2)
    assert np.array(pairs["sample"]).shape[1] == 4
    assert set(pairs["sample"][0]) <= set(pairs["taxa_global"])
    web = _exporter()
    assert web.mst_has_no_near_tie(web._square_matrix(pairs["squared"], n),
                                   web._square_matrix(pairs["bound"], n))
    from hifuku.fidelity import minimum_spanning_tree_of_distances
    assert np.array_equal(
        minimum_spanning_tree_of_distances(
            np.sqrt(web._square_matrix(pairs["squared"], n))), pairs["edges"])
    # The layers fixture: places of a few elites and one tree that cannot be
    # placed.
    layers = json.loads((fixtures / "quartet_layers.json").read_text())
    assert layers["gene"] == pairs["gene"] and layers["cases"]
    assert all(len(c["lam"]) == 2 and c["newick"] for c in layers["cases"])
    assert layers["missing"]["removed"] in layers["placement_taxa"]
    assert layers["missing"]["error"]
    sub = pairs["subset"]
    assert pairs["n_elites"] >= n == sub["size"] == len(sub["indices"])
    assert sub["indices"] == [sub["offset"] + sub["stride"] * k for k in range(n)]
    assert isinstance(pairs["skipped"], dict)
    # The places are those that Python's locate_tree gives, on the anchor
    # distances on the placement taxa of the gene.
    from hifuku.archive import locate_tree
    from hifuku.tree_io import read_tree
    framework = web.framework_for("ncldv_markers", "quartet")[0]
    placed = framework.anchors_on_placement_taxa(0, layers["gene"], n=layers["quartet_n"])
    for case in layers["cases"]:
        tree = read_tree(case["newick"], framework.taxon_table, from_string=True)
        lam1, lam2, z = locate_tree(tree, framework.taxon_table, placed)
        assert case["lam"] == pytest.approx([lam1, lam2], abs=1e-9)
        assert case["z"] == pytest.approx(z, abs=1e-9)
    # The branch-score frameworks do not name a metric, as before the quartet
    # metric.
    for dataset in ("synthetic_2d", "ncldv_markers"):
        assert "metric" not in json.loads(
            (fixtures / "frameworks" / f"{dataset}.json").read_text())
