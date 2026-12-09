"""The benchmark summary page, built from the recorded runs."""
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "docs" / "benchmarks" / "runs"


@pytest.fixture(scope="module")
def report():
    spec = importlib.util.spec_from_file_location(
        "hifuku_bench_report", ROOT / "scripts" / "bench_report.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _record(machine, engine, level, workload, metric, value, **params):
    return {"schema": 1, "run": machine["run"], "time": "2026-12-04T00:00:00Z",
            "machine": machine, "level": level, "workload": workload,
            "engine": engine, "params": {"size": "small", **params},
            "metric": metric, "unit": "s", "values": [value, value],
            "warmup": [], "status": "ok", "timing": "wall"}


def _machine(run, gpu, cpu="Some CPU"):
    return {"run": run, "host": f"host-{run}", "os": "Linux-x", "cpu": cpu, "cpus": 8,
            "memory_bytes": 2**34, "python": "3.13.0", "commit": "abcdef0123",
            "dirty": False, "adapter": {"device": gpu, "backend": "Vulkan",
                                         "type": "IntegratedGPU"},
            "cuda": None}


def _write(path, records):
    path.write_text("".join(json.dumps(r) + "\n" for r in records))


def _surveys(machine, cpu_seconds, wgsl_seconds):
    return [_record(machine, engine, "survey", "survey", "seconds_per_variation", s,
                    dataset="random", taxa=64, patterns=200)
            for engine, s in (("cpu", cpu_seconds), ("wgsl", wgsl_seconds))]


def test_a_class_curve_reads_beside_a_count_of_variations(report, tmp_path):
    """A class record holds the variations at each checkpoint as a list,
    ``checkpoint_variations``; an app survey holds its total as ``variations``.
    One name for each, so that the runs read into one table."""
    bench = report._bench()
    if not (bench.CLASSES / "dna-16taxa-100sites").exists():
        pytest.skip("the benchmark classes are not present")
    runs = tmp_path / "runs"
    runs.mkdir()
    bench.main(["run", "--workload", "classes", "--engine", "cpu",
                "--classes", "dna-16taxa-100sites", "--horizon", "1000",
                "--out", str(runs / "classes.jsonl")])
    machine = _machine("b", "GPU B")
    _write(runs / "app.jsonl", [_record(machine, "wgsl", "survey", "app_survey",
                                        "seconds_per_variation", 1e-4, variations=6144)])
    curve = json.loads((runs / "classes.jsonl").read_text().splitlines()[0])["params"]
    assert curve["checkpoint_variations"] == [500, 1000] and "variations" not in curve
    table = report.load_runs(runs)
    assert table.height > 0


def test_app_surveys_of_other_walker_counts_are_kept_apart(report, tmp_path):
    """A device that holds fewer walkers runs a different survey, so its
    rows are not pooled with those of the full walker count."""
    machine = _machine("a", "GPU A")
    records = [_record(machine, "wgsl", "survey", "app_survey",
                       "illumination_seconds_per_variation", s, walkers=w, limits="adapter")
               for s, w in ((1e-5, 512), (4e-5, 128))]
    _write(tmp_path / "a.jsonl", records)
    table = report.app_survey(report.load_runs(tmp_path))
    rows = {r["walkers"]: r["illumination_seconds_per_variation"]
            for r in table.iter_rows(named=True)}
    assert rows == {512: pytest.approx(1e-5), 128: pytest.approx(4e-5)}


def test_a_gpu_gain_is_against_the_cpu_of_its_own_machine(report, tmp_path):
    _write(tmp_path / "a.jsonl", _surveys(_machine("a", "GPU A"), 1e-3, 1e-4))
    _write(tmp_path / "b.jsonl", _surveys(_machine("b", "GPU B"), 4e-3, 1e-4))
    table = report.survey_rates(report.load_runs(tmp_path))
    gain = {(r["machine"], r["engine"]): r["gain_over_cpu"]
            for r in table.iter_rows(named=True)}
    assert gain[("GPU A", "wgsl")] == pytest.approx(10.0)
    assert gain[("GPU B", "wgsl")] == pytest.approx(40.0)
    assert gain[("GPU A", "cpu")] == pytest.approx(1.0)


def _phased(machine, engine, whole, illumination, setup):
    """The survey records of a run that times the phases of its surveys."""
    return [_record(machine, engine, "survey", "survey", metric, value,
                    dataset="random", taxa=64, patterns=200)
            for metric, value in (("seconds_per_variation", whole),
                                  ("illumination_seconds_per_variation", illumination),
                                  ("setup_seconds", setup))]


def test_the_illumination_rate_and_the_setup_are_reported_apart(report, tmp_path):
    m = _machine("a", "GPU A")
    _write(tmp_path / "a.jsonl", _phased(m, "cpu", 2e-3, 1e-3, 4.0)
           + _phased(m, "wgsl", 4e-4, 1e-4, 3.5))
    table = report.survey_rates(report.load_runs(tmp_path))
    row = {r["engine"]: r for r in table.iter_rows(named=True)}
    assert row["wgsl"]["illumination_seconds_per_variation"] == pytest.approx(1e-4)
    assert row["wgsl"]["setup_seconds"] == pytest.approx(3.5)
    # The illumination gain compares illumination with illumination; the
    # whole-survey gain compares whole surveys, setup included.
    assert row["wgsl"]["illumination_gain_over_cpu"] == pytest.approx(10.0)
    assert row["wgsl"]["gain_over_cpu"] == pytest.approx(5.0)


def test_a_run_that_did_not_time_its_phases_has_no_illumination_rate(report, tmp_path):
    _write(tmp_path / "a.jsonl", _surveys(_machine("a", "GPU A"), 1e-3, 1e-4))
    table = report.survey_rates(report.load_runs(tmp_path))
    assert table["illumination_seconds_per_variation"].null_count() == table.height
    page = report.render(report.load_runs(tmp_path), figures=[])
    assert "not measured" in page


def test_runs_of_different_sizes_stay_apart(report, tmp_path):
    small = _surveys(_machine("a", "GPU A"), 1e-3, 1e-4)
    medium = [{**r, "params": {**r["params"], "size": "medium"}}
              for r in _surveys(_machine("b", "GPU A"), 1e-2, 1e-3)]
    _write(tmp_path / "a.jsonl", small)
    _write(tmp_path / "b.jsonl", medium)
    table = report.survey_rates(report.load_runs(tmp_path))
    assert set(table["size"]) == {"small", "medium"}
    assert table.height == 4


def test_a_machine_is_named_by_its_hardware_not_its_host(report, tmp_path):
    _write(tmp_path / "a.jsonl", _surveys(_machine("a", "Apple M4 Pro"), 1e-3, 1e-4))
    page = report.render(report.load_runs(tmp_path), figures=[])
    assert "Apple M4 Pro" in page
    assert "host-a" not in page


def test_the_committed_page_is_what_the_recorded_runs_give(report):
    """Adding a run means running the script; a page left behind fails here."""
    page = report.render(report.load_runs(RUNS), figures=report.FIGURES)
    committed = (ROOT / "docs" / "benchmarks" / "summary.md").read_text()
    assert committed == page, ("docs/benchmarks/summary.md is out of date; "
                               "run python scripts/bench_report.py")


def _profiled(machine, fma="fused", rules_worst=0.5):
    behavior = {"rounding_add": "nearest-even", "rounding_multiply": "nearest-even",
                "fma_expression": fma, "fma_function": fma, "fma_from_memory": fma,
                "subnormal_load": "kept", "subnormal_add": "kept",
                "subnormal_multiply": "kept", "subnormal_ldexp": "kept",
                "frexp_subnormal": "exact", "signed_zero": "kept",
                "reassociation": "not observed"}
    rules = {name: {"violations": 0, "worst": rules_worst}
             for name in ("add", "divide", "exp", "log", "cos", "inverse_sqrt", "sqrt")}
    return {**machine, "profile": {
        "schema": 1, "info": {"description": "Driver 1.2.3"}, "features": [], "limits": {},
        "behavior": behavior, "rules": rules,
        "summary": {"rounding": "nearest-even", "fma": fma, "subnormals": "kept",
                    "rules_met": True},
        "variants": {"fast-fma": "supported", "fast-split": "supported",
                     "int-split": "supported"}, "chosen": "fast-fma"}}


def test_the_platforms_page_shows_each_profile_and_never_the_host(report, tmp_path):
    _write(tmp_path / "a.jsonl", _surveys(_profiled(_machine("a", "GPU A"), "mixed"), 1, 1))
    _write(tmp_path / "b.jsonl", _surveys(_machine("b", "GPU B"), 1, 1))
    page = report.render_platforms(tmp_path)
    row_a = next(line for line in page.splitlines() if line.startswith("| GPU A"))
    assert "mixed" in row_a and "fast-fma" in row_a and "all met" in row_a
    row_b = next(line for line in page.splitlines() if line.startswith("| GPU B"))
    assert "not recorded" in row_b
    assert "host-a" not in page and "host-b" not in page


def test_a_browser_run_is_named_by_what_its_runner_entered(report, tmp_path):
    machine = {**_machine("c", None), "runtime": "browser", "os": "Android 15", "cpu": None,
               "browser": {"name": "Chrome", "version": "143"},
               "adapter": {"device": "", "vendor": "qualcomm", "architecture": "adreno-7xx"},
               "user": {"device": "Phone X", "gpu": "Adreno 750"}}
    _write(tmp_path / "c.jsonl", _surveys(_profiled(machine), 1, 1))
    page = report.render_platforms(tmp_path)
    assert "| Adreno 750 (Phone X) | Android 15 | Chrome 143 |" in page


def test_the_committed_platforms_page_is_what_the_recorded_runs_give(report):
    page = report.render_platforms(RUNS)
    committed = (ROOT / "docs" / "benchmarks" / "platforms.md").read_text()
    assert committed == page, ("docs/benchmarks/platforms.md is out of date; "
                               "run python scripts/bench_report.py")


def test_a_packed_run_is_read_as_a_json_lines_run_is(report, tmp_path):
    records = _surveys(_profiled(_machine("a", "GPU A"), "fused"), 1, 1)
    bench = report._bench()
    (tmp_path / "a.json").write_text(json.dumps(bench.pack(records)))
    page = report.render_platforms(tmp_path)
    assert "| GPU A" in page and "fused" in page
    assert report.load_runs(tmp_path).height == 4
