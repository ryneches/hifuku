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


def test_a_gpu_gain_is_against_the_cpu_of_its_own_machine(report, tmp_path):
    _write(tmp_path / "a.jsonl", _surveys(_machine("a", "GPU A"), 1e-3, 1e-4))
    _write(tmp_path / "b.jsonl", _surveys(_machine("b", "GPU B"), 4e-3, 1e-4))
    table = report.survey_rates(report.load_runs(tmp_path))
    gain = {(r["machine"], r["engine"]): r["gain_over_cpu"]
            for r in table.iter_rows(named=True)}
    assert gain[("GPU A", "wgsl")] == pytest.approx(10.0)
    assert gain[("GPU B", "wgsl")] == pytest.approx(40.0)
    assert gain[("GPU A", "cpu")] == pytest.approx(1.0)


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
