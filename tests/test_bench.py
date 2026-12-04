"""The benchmark script runs anywhere and writes one record format.

The script lives in ``scripts/``, outside the package, so it is loaded from
its path.  Its workloads run here at the smallest sizes, so that the script
cannot fall out of step with the engines it times.
"""
import importlib.util
import json
import pathlib

import pytest

_SCRIPT = pathlib.Path(__file__).parent.parent / "scripts" / "bench.py"
_FIELDS = {"schema", "run", "time", "machine", "level", "workload", "engine",
           "params", "metric", "unit", "values", "warmup", "status", "timing"}


@pytest.fixture(scope="module")
def bench():
    import sys
    spec = importlib.util.spec_from_file_location("hifuku_bench_script", _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    # A dataclass looks its module up while the class is built.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _lines(path):
    return [json.loads(line) for line in pathlib.Path(path).read_text().splitlines()]


def test_every_line_of_a_run_is_a_record(bench, tmp_path):
    out = tmp_path / "run.jsonl"
    bench.main(["run", "--level", "calibration", "--size", "smoke",
                "--repeats", "2", "--out", str(out)])
    lines = _lines(out)
    assert lines
    for line in lines:
        assert _FIELDS <= set(line), sorted(_FIELDS - set(line))
        assert line["schema"] == bench.SCHEMA
        assert line["status"] in ("ok", "skipped", "error")
        if line["status"] == "ok":
            assert len(line["values"]) == 2 and len(line["warmup"]) >= 1
            assert all(v > 0 for v in line["values"])
        else:
            assert line["reason"]
    assert len({line["run"] for line in lines}) == 1
    host = lines[0]["machine"]["host"]
    assert host and all(line["machine"]["host"] == host for line in lines)


def test_an_engine_that_is_not_present_gives_skipped_lines(bench, tmp_path,
                                                           monkeypatch):
    real = bench.engines_present
    monkeypatch.setattr(bench, "engines_present",
                        lambda: {**real(), "cuda": "no CUDA device (test)"})
    out = tmp_path / "run.jsonl"
    bench.main(["run", "--level", "calibration", "--size", "smoke",
                "--repeats", "1", "--out", str(out)])
    cuda = [line for line in _lines(out) if line["engine"] == "cuda"]
    assert cuda and all(line["status"] == "skipped" for line in cuda)
    assert all("test" in line["reason"] for line in cuda)


def test_an_error_in_one_workload_is_recorded_and_the_run_goes_on(bench, tmp_path,
                                                                  monkeypatch):
    def broken(engine, size, repeats):
        raise RuntimeError("broken on purpose")
    monkeypatch.setitem(bench.WORKLOADS, ("calibration", "submission"),
                        bench.Workload("calibration", "submission", ("wgsl", "cuda"),
                                       broken))
    out = tmp_path / "run.jsonl"
    bench.main(["run", "--level", "calibration", "--size", "smoke",
                "--repeats", "1", "--out", str(out)])
    lines = _lines(out)
    errors = [line for line in lines if line["workload"] == "submission"
              and line["status"] == "error"]
    assert errors and "broken on purpose" in errors[0]["reason"]
    assert any(line["status"] == "ok" for line in lines
               if line["workload"] != "submission")


@pytest.mark.parametrize("level", ["kernel", "engine", "survey"])
def test_every_workload_of_a_level_runs_at_the_smallest_size(bench, tmp_path, level):
    out = tmp_path / "run.jsonl"
    bench.main(["run", "--level", level, "--size", "smoke", "--repeats", "1",
                "--out", str(out)])
    lines = _lines(out)
    names = {w.name for (lv, _n), w in bench.WORKLOADS.items() if lv == level}
    assert {line["workload"] for line in lines} == names
    errors = [(line["workload"], line["engine"], line["reason"]) for line in lines
              if line["status"] == "error"]
    assert not errors, errors


def test_a_wgsl_time_holds_no_probe_kernel(bench, tmp_path, monkeypatch):
    """The first WGSL call in a process runs probe kernels to choose the
    arithmetic.  The run chooses it first, and a timing holds only its own
    kernels."""
    from tests.wgsl_support import device_reason
    if device_reason() is not None:
        pytest.skip(device_reason())
    import hifuku.wgsl.likelihood as likelihood
    from hifuku.wgsl.device import profiling
    monkeypatch.setattr(likelihood, "_CHOSEN", {})
    out = tmp_path / "run.jsonl"
    with profiling() as records:
        bench.main(["run", "--workload", "transition_matrices", "--engine", "wgsl",
                    "--size", "smoke", "--repeats", "2", "--out", str(out)])
    assert any(r.name != "transition matrices" for r in records)     # the probes ran
    rebuilds = [r.run_s for r in records if r.name == "transition matrices"]
    timed = [v for line in _lines(out) for v in line["warmup"] + line["values"]]
    assert sorted(timed) == sorted(rebuilds)


def test_runs_concatenate_into_one_table(bench, tmp_path):
    paths = []
    for k in range(2):
        out = tmp_path / f"run{k}.jsonl"
        bench.main(["run", "--level", "calibration", "--workload", "submission",
                    "--size", "smoke", "--repeats", "3", "--out", str(out)])
        paths.append(out)
    table = bench.load(paths)
    lines = [line for p in paths for line in _lines(p)]
    assert table.height == sum(len(line["values"]) for line in lines
                               if line["status"] == "ok")
    assert table["run"].n_unique() == 2
    assert {"machine_host", "workload", "engine", "metric", "value"} <= set(table.columns)
