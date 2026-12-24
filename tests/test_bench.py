"""The benchmark script runs anywhere and writes one record format.

The script lives in ``scripts/``, outside the package, so it is loaded from
its path.  Its workloads run here at the smallest sizes, so that the script
cannot fall out of step with the engines it times.
"""
import importlib.util
import json
import pathlib

import pytest

from tests.wgsl_support import needs_device

_SCRIPT = pathlib.Path(__file__).parent.parent / "scripts" / "bench.py"
#: The problem classes: the run of the benchmark-classes study that bench.py reads.
_CLASSES = (pathlib.Path(__file__).resolve().parents[1] / "studies" / "benchmark-classes"
            / "results_classes" / "20261209T064731Z")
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


@pytest.mark.parametrize("level", [
    "kernel", "engine",
    # The survey level runs every survey workload on every engine present.
    # test_the_checkpoint_time_says_what_it_holds runs the survey workload by
    # default.
    pytest.param("survey", marks=pytest.mark.bench)])
def test_every_workload_of_a_level_runs_at_the_smallest_size(bench, tmp_path, level):
    out = tmp_path / "run.jsonl"
    # The problem classes, at their smallest: one class, a short horizon and
    # short caps.
    bench.main(["run", "--level", level, "--size", "smoke", "--repeats", "1",
                "--classes", "dna-16taxa-100sites", "--horizon", "1000",
                "--class-cap", "5", "--cpu-class-cap", "5", "--cpu-run-cap", "10",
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
    lines = _lines(out)
    timed = [v for line in lines if line["metric"] == "seconds"
             for v in line["warmup"] + line["values"]]
    # Each compile record runs the rebuild once more, untimed.
    compiles = sum(1 for line in lines if line["metric"] == "compile_seconds")
    assert set(timed) <= set(rebuilds)
    assert len(rebuilds) == len(timed) + compiles


def _run(bench, tmp_path, *args):
    out = tmp_path / "run.jsonl"
    bench.main(["run", "--size", "smoke", "--repeats", "2", "--out", str(out), *args])
    return _lines(out)


def test_a_calibration_time_is_device_work_not_the_submission(bench, tmp_path):
    """Each submission of a calibration runs enough dispatches to take at least
    the target time, so the submission's cost is a small part of it."""
    lines = _run(bench, tmp_path, "--level", "calibration",
                 "--workload", "copy_bandwidth", "fma_throughput")
    timed = [line for line in lines if line["status"] == "ok"
             and line["metric"] == "seconds"]
    assert timed
    for line in timed:
        p = line["params"]
        assert p["dispatches"] >= 1
        for value in line["values"]:
            assert value * p["dispatches"] >= 0.5 * p["target_seconds"], (line["engine"], p)


def test_a_calibration_slowed_throughout_is_corrected_by_the_repeats(bench):
    """Another process on the same device can slow both runs of a count.  The
    timed repeats then show a submission far shorter than the target, and the
    count doubles again until they do not."""
    per_dispatch, target = 1e-4, 1e-3
    slow = iter([0.5, 0.5, 0.5])          # the compile run, then a slowed pair

    def timer(call, repeats, warmup=0):
        out = []
        for _ in range(warmup + repeats):
            n = call()
            out.append(next(slow, None) or n * per_dispatch)
        return out[:warmup], out[warmup:]

    n, _warm, values = bench._amortized(lambda k: k, timer, target, 3)
    assert all(v * n >= 0.5 * target for v in values)


def test_one_slow_reading_does_not_set_the_dispatch_count(bench):
    """A preempted host can make one reading slow.  The count of dispatches
    must not stop doubling on it, or the timed repeats fall short of the
    target and measure the submission again."""
    per_dispatch, target = 1e-4, 1e-3
    readings = iter([0.5, 0.5])                   # the compile run, then an outlier

    def timer(call, repeats, warmup=0):
        out = []
        for _ in range(warmup + repeats):
            n = call()
            out.append(next(readings, None) or n * per_dispatch)
        return out[:warmup], out[warmup:]

    n, _warm, values = bench._amortized(lambda k: k, timer, target, 3)
    assert n * per_dispatch >= target
    assert all(v * n >= 0.5 * target for v in values)


def test_both_engines_copy_with_a_kernel_within_one_binding(bench, tmp_path):
    lines = _run(bench, tmp_path, "--workload", "copy_bandwidth")
    copies = [line for line in lines if line["status"] == "ok"]
    assert copies and all(line["params"]["method"] == "kernel" for line in copies)
    for line in copies:
        if line["engine"] == "wgsl":
            limit = line["machine"]["adapter"]["max_binding_bytes"]
            assert line["params"]["bytes_moved"] <= 2 * limit


def test_the_wgsl_evaluation_counts_the_post_order_once(bench):
    record = type("R", (), {})

    def r(name, s):
        x = record()
        x.name, x.run_s = name, s
        return x
    records = [r("walker orders", 1.0), r("transition matrices", 2.0),
               r("walker peel", 4.0), r("walker product", 32.0), r("walker orders", 8.0),
               r("walker placement", 16.0)]
    assert bench._evaluation_seconds(records) == 1.0 + 2.0 + 4.0 + 32.0 + 16.0


@needs_device
def test_the_fitness_workload_times_every_kernel_of_walker_fitness(bench, tmp_path):
    from hifuku.wgsl.device import profiling
    from hifuku.wgsl.walker import walker_fitness
    from tests.test_wgsl_walker_likelihood import _case, _walkers
    trees, aln, model, table = _case(tmp_path, "gtr", 8, 100, 2, seed=3)
    _ctrees, states, rows = _walkers(trees, aln, model, table)
    # The first call can also run the probe that chooses the arithmetic, as
    # the benchmark's warm-up call does.
    walker_fitness(states, rows, aln, model)
    with profiling() as records:
        walker_fitness(states, rows, aln, model)
    assert {r.name for r in records} == set(bench._FITNESS_KERNELS.values())


def test_each_cuda_pool_placement_meets_a_fresh_batch(bench, tmp_path, monkeypatch):
    from tests.test_backend import _CUDA
    if not _CUDA:
        pytest.skip("needs a CUDA device")
    import hifuku.gpu_archive as ga
    seen = []
    real = ga.place_candidates
    monkeypatch.setattr(ga, "place_candidates",
                        lambda dev, niche, *a, **k: seen.append(
                            niche.copy_to_host().tobytes()) or real(dev, niche, *a, **k))
    _run(bench, tmp_path, "--workload", "pool_placement", "--engine", "cuda")
    assert len(seen) >= 3 and len(set(seen)) == len(seen)


def test_the_wgsl_tally_uploads_its_fields_before_the_timing(bench, tmp_path, monkeypatch):
    from tests.wgsl_support import device_reason
    if device_reason() is not None:
        pytest.skip(device_reason())
    from hifuku.wgsl.archive import WgslArchive
    writes = []
    real = WgslArchive.write_tally_fields
    monkeypatch.setattr(WgslArchive, "write_tally_fields",
                        lambda self, *a: writes.append(1) or real(self, *a))
    _run(bench, tmp_path, "--workload", "move_tally", "--engine", "wgsl")
    assert len(writes) == 1


def test_the_checkpoint_time_says_what_it_holds(bench, tmp_path):
    lines = _run(bench, tmp_path, "--workload", "survey")
    timing = {line["engine"]: line["timing"] for line in lines
              if line["metric"] == "seconds_per_checkpoint"}
    want = {"cpu": "wall", "cuda": "events", "wgsl": "wall"}
    assert {e: want[e] for e in timing} == timing


def test_a_wgsl_pass_reports_its_longest_dispatch(bench, tmp_path):
    from tests.wgsl_support import device_reason
    if device_reason() is not None:
        pytest.skip(device_reason())
    lines = _run(bench, tmp_path, "--workload", "walk_pass", "--engine", "wgsl")
    longest = [line for line in lines if line["metric"] == "longest_dispatch"]
    assert len(longest) == 1
    assert longest[0]["params"]["stage"] and all(v > 0 for v in longest[0]["values"])


def test_a_failed_arithmetic_probe_skips_the_wgsl_engine(bench, tmp_path, monkeypatch):
    import hifuku.wgsl.likelihood as likelihood

    def broken(*a, **k):
        raise RuntimeError("no variant passed its self-test")
    monkeypatch.setattr(likelihood, "choose_arithmetic", broken)
    # The process keeps the support of each variant once it is measured.  A
    # measurement made with the broken probe must not outlive this test.
    monkeypatch.setattr(likelihood, "_CHOSEN", {})
    lines = _run(bench, tmp_path, "--workload", "submission")
    wgsl = [line for line in lines if line["engine"] == "wgsl"]
    assert wgsl and all(line["status"] == "skipped" for line in wgsl)
    assert "self-test" in wgsl[0]["reason"]


def test_the_fingerprint_names_the_tree_and_the_cpu(bench):
    import platform
    import shutil
    m = bench.machine()
    assert {"commit", "dirty", "hifuku_installed", "wgpu"} <= set(m)
    assert m["dirty"] in (True, False, None)
    if shutil.which("lscpu"):
        # On ARM Linux, /proc/cpuinfo names no model; lscpu does.
        assert m["cpu"] != platform.machine()


@needs_device
def test_the_machine_holds_the_device_profile(bench):
    m = bench.machine()
    assert m["runtime"] == "python"
    profile = m["profile"]
    assert profile["summary"]["fma"] in ("fused", "unfused", "mixed")
    assert set(profile["variants"]) == {"fast-fma", "fast-split", "int-split"}
    assert profile["chosen"] in profile["variants"]
    json.dumps(profile)


def test_a_machine_without_webgpu_has_no_profile(bench, monkeypatch):
    monkeypatch.setattr(bench, "_adapter", lambda: None)
    assert bench._profile() is None


def test_an_unknown_workload_name_is_refused(bench, tmp_path):
    with pytest.raises(SystemExit):
        bench.main(["run", "--workload", "no_such_workload", "--out",
                    str(tmp_path / "x.jsonl")])


def test_a_machine_without_webgpu_skips_the_wgsl_engine(bench, tmp_path, monkeypatch):
    monkeypatch.setattr(bench, "_adapter", lambda: None)
    lines = _run(bench, tmp_path, "--workload", "submission")
    wgsl = [line for line in lines if line["engine"] == "wgsl"]
    assert wgsl and all(line["status"] == "skipped" for line in wgsl)


def test_the_survey_records_its_seeds_and_its_datasets(bench, tmp_path):
    lines = _run(bench, tmp_path, "--workload", "survey", "--engine", "cpu")
    ok = [line for line in lines if line["status"] == "ok"]
    assert {line["params"]["dataset"] for line in ok} == {"random", "synthetic_2d"}
    for line in ok:
        assert line["params"]["warmup_seed"] == 0
        assert line["params"]["seeds"] == [1, 2]
    metrics = {line["metric"] for line in ok}
    assert {"proposals", "landscape_rows"} <= metrics
    # The illumination rate and the setup time are recorded apart from the
    # whole survey, and they add up to no more than it.
    assert {"illumination_seconds_per_variation", "setup_seconds"} <= metrics
    for dataset in ("random", "synthetic_2d"):
        by = {line["metric"]: line for line in ok if line["params"]["dataset"] == dataset}
        budget = by["seconds_per_variation"]["params"]["budget"]
        for k, whole in enumerate(by["seconds_per_variation"]["values"]):
            parts = (by["illumination_seconds_per_variation"]["values"][k] * budget
                     + by["setup_seconds"]["values"][k])
            assert parts <= whole * budget


def test_a_cpu_survey_runs_one_checkpoint_on_two_timed_seeds(bench, tmp_path):
    """The CPU engine's rate per variation holds to about 1% from checkpoint
    to checkpoint and from seed to seed, so a full budget and five seeds buy
    no precision for the hour they cost at the larger sizes."""
    lines = _run(bench, tmp_path, "--workload", "survey", "--engine", "cpu",
                 "--repeats", "4")
    ok = [line for line in lines if line["status"] == "ok"]
    walkers, steps = ok[0]["params"]["walkers"], ok[0]["params"]["steps"]
    for line in ok:
        assert line["params"]["budget"] == walkers * steps * 4
        assert line["params"]["checkpoint_every"] == walkers * steps * 4
        assert line["params"]["seeds"] == [1, 2]
        assert len(line["values"]) == 2


@pytest.mark.parametrize("engine", ["cuda", "wgsl"])
def test_a_gpu_survey_runs_the_whole_budget_on_every_seed(bench, engine):
    assert bench._survey_plan(engine, 65536, 4096, 5) == (65536, 5)
    assert bench._survey_plan("cpu", 65536, 4096, 5) == (4096, 2)
    assert bench._survey_plan("cpu", 256, 4096, 1) == (256, 1)


def test_the_compile_and_upload_times_are_recorded(bench, tmp_path):
    from tests.wgsl_support import device_reason
    if device_reason() is not None:
        pytest.skip(device_reason())
    lines = _run(bench, tmp_path, "--workload", "transition_matrices", "draws",
                 "pool_placement", "--engine", "wgsl")
    by = {(line["workload"], line["metric"]) for line in lines if line["status"] == "ok"}
    assert ("transition_matrices", "compile_seconds") in by
    assert ("draws", "compile_seconds") in by
    assert ("pool_placement", "upload_seconds") in by
    counts = {line["params"]["matrices"] for line in lines
              if line["workload"] == "transition_matrices" and line["status"] == "ok"}
    assert 3 in counts and len(counts) >= 2


def test_load_can_keep_the_skipped_and_failed_measurements(bench, tmp_path, monkeypatch):
    real = bench.engines_present
    monkeypatch.setattr(bench, "engines_present",
                        lambda: {**real(), "cuda": "no CUDA device (test)"})
    out = tmp_path / "run.jsonl"
    bench.main(["run", "--workload", "submission", "--size", "smoke", "--repeats", "1",
                "--out", str(out)])
    kept = bench.load([out], keep_missing=True)
    skipped = kept.filter(kept["status"] == "skipped")
    assert skipped.height >= 1 and skipped["value"].null_count() == skipped.height
    assert "cuda" in skipped["engine"].to_list()
    assert bench.load([out]).filter(bench.load([out])["engine"] == "cuda").height == 0


def test_the_gpu_search_is_announced_and_its_result_named(bench, tmp_path, capsys):
    """The Vulkan loader asks every installed driver to open a device, and a
    driver for hardware that is not there can print an error.  The run says
    so before the search and names what it found after it, so that such a
    message reads in context."""
    _run(bench, tmp_path, "--workload", "submission")
    err = capsys.readouterr().err
    before = err.index("Looking for GPU engines")
    after = err.index("Engines:")
    assert before < after
    for engine in ("cpu", "cuda", "wgsl"):
        assert engine in err[after:].splitlines()[0]


def test_a_run_stops_when_the_package_is_not_from_the_checkout(bench, tmp_path,
                                                                monkeypatch, capsys):
    # Each record names the commit of the checkout.  A package imported from
    # another place (an installed copy) runs code that the commit does not hold.
    monkeypatch.setattr(bench, "_CHECKOUT", tmp_path)
    out = tmp_path / "run.jsonl"
    with pytest.raises(SystemExit):
        bench.main(["run", "--level", "calibration", "--workload", "submission",
                    "--size", "smoke", "--repeats", "3", "--out", str(out)])
    err = capsys.readouterr().err
    assert str(tmp_path / "src") in err
    assert not out.exists()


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


def _records(run="r1", n=3):
    machine = {"host": "h", "runtime": "python"}
    return [{"schema": 1, "run": run, "time": f"2026-12-08T10:0{k}:00+00:00",
             "machine": machine, "level": "calibration", "workload": "submission",
             "engine": "wgsl", "params": {"size": "small"}, "metric": "seconds",
             "unit": "s", "values": [0.1 * k], "warmup": [], "timing": "host",
             "status": "ok"} for k in range(n)]


def test_a_packed_run_holds_the_machine_once_and_unpacks_to_its_records(bench):
    records = _records()
    packed = bench.pack(records)
    assert packed["format"] == bench.PACKED
    assert all("machine" not in m for m in packed["measurements"])
    assert bench.unpack(json.loads(json.dumps(packed))) == records
    with pytest.raises(ValueError, match="more than one run"):
        bench.pack(records + _records(run="r2", n=1))


def test_a_run_is_packed_when_it_ends(bench, tmp_path):
    out = tmp_path / "run.json"
    bench.main(["run", "--size", "smoke", "--repeats", "2", "--workload", "submission",
                "--engine", "cpu", "wgsl", "--out", str(out)])
    document = json.loads(out.read_text())
    assert document["format"] == bench.PACKED
    assert not (tmp_path / "run.jsonl").exists()
    assert {r["workload"] for r in bench.read_records(out)} == {"submission"}


def test_load_reads_packed_and_json_lines_runs_alike(bench, tmp_path):
    records = _records()
    (tmp_path / "a.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    (tmp_path / "b.json").write_text(json.dumps(bench.pack(records)))
    a = bench.load([tmp_path / "a.jsonl"])
    b = bench.load([tmp_path / "b.json"])
    assert a.equals(b)
    assert [p.name for p in bench.run_files(tmp_path)] == ["a.jsonl", "b.json"]


def test_a_run_is_found_in_an_issue_body_however_it_was_pasted(bench):
    packed = bench.pack(_records())
    text = json.dumps(packed)
    fenced = f"### Device\n\nPhone\n\n### Records\n\n```json\n{text}\n```\n\n### Notes\n\n_No response_"
    assert bench.submission_from_text(fenced)[0] == packed
    assert bench.submission_from_text(f"### Records\n\n{text}\n")[0] == packed
    url = "https://github.com/user-attachments/files/123/bench-provner.json"
    assert bench.submission_from_text(f"### Files\n\n[bench-provner.json]({url})") == (None, [url])


def test_an_issue_is_imported_into_the_runs(bench, tmp_path):
    packed = bench.pack(_records())
    path = bench.import_issue(7, folder=tmp_path,
                              body=lambda n, repo: f"```json\n{json.dumps(packed)}\n```")
    assert path.name == "bench-h-20261208T100000Z.json"
    assert bench.read_records(path) == bench.unpack(packed)
    with pytest.raises(FileExistsError):
        bench.import_issue(7, folder=tmp_path,
                           body=lambda n, repo: f"```json\n{json.dumps(packed)}\n```")
    # An attached JSON Lines file is packed as it is written.
    lines = "".join(json.dumps(r) + "\n" for r in _records(run="r3"))
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    other = bench.import_issue(8, folder=elsewhere,
                               body=lambda n, repo: "https://github.com/u/f/run.jsonl",
                               download=lambda url: lines)
    assert json.loads(other.read_text())["run"] == "r3"
    with pytest.raises(ValueError, match="holds no benchmark run"):
        bench.import_issue(9, folder=tmp_path, body=lambda n, repo: "nothing here")


def test_the_fma_check_passes_the_loop_as_written_and_nothing_less(bench, monkeypatch):
    import numpy as np
    n = 4096
    full = bench.fma_expected(np.arange(n))
    assert bench.fma_check_reason(full, 64, 64) is None
    # A loop one iteration short, as a compiler that cut it would give.
    monkeypatch.setattr(bench, "_FMA_LOOP", bench._FMA_LOOP - 1)
    short = bench.fma_expected(np.arange(n))
    monkeypatch.undo()
    assert "did not run the loop" in bench.fma_check_reason(short)
    assert "some dispatches did not run" in bench.fma_check_reason(full, 64, 63)


@needs_device
def test_a_wgsl_fma_loop_cut_short_is_an_error_not_a_throughput(bench, tmp_path, monkeypatch):
    copy, fma, empty = bench._wgsl_kernels()
    assert "k < 1024u" in fma
    monkeypatch.setattr(bench, "_wgsl_kernels",
                        lambda: (copy, fma.replace("k < 1024u", "k < 1000u"), empty))
    lines = _run(bench, tmp_path, "--workload", "fma_throughput", "--engine", "wgsl")
    assert [line["status"] for line in lines] == ["error"]
    assert "did not run the loop" in lines[0]["reason"]


def test_a_plain_run_runs_the_problem_classes_only(bench):
    assert [w.name for w in bench._select(None, None)] == ["classes"]
    assert {w.name for w in bench._select(["calibration"], None)} >= {"copy_bandwidth"}


def test_the_classes_run_smallest_first_and_a_prefix_chooses_them(bench, tmp_path):
    for name in ("protein-16taxa-100sites", "dna-64taxa-100sites", "dna-16taxa-1000sites",
                 "dna-16taxa-100sites", "notes"):
        (tmp_path / name).mkdir()
    names = [c[0] for c in bench.problem_classes(tmp_path)]
    assert names == ["dna-16taxa-100sites", "dna-64taxa-100sites", "protein-16taxa-100sites",
                     "dna-16taxa-1000sites"]
    assert [c[0] for c in bench.problem_classes(tmp_path, ["dna-16"])] == [
        "dna-16taxa-100sites", "dna-16taxa-1000sites"]


def test_the_guard_scales_the_largest_class_measured(bench):
    done = [{"data": "dna", "taxa": 16, "sites": 100, "rate": 1e-3, "checkpoint_every": 500},
            {"data": "dna", "taxa": 64, "sites": 100, "rate": 2e-3, "checkpoint_every": 500}]
    assert bench.predicted_first_checkpoint(done, "protein", 16, 100) is None
    # From the 64-taxon class: 2 ms, times 4 for the taxa, times 500.
    assert bench.predicted_first_checkpoint(done, "dna", 256, 100) == pytest.approx(4.0)


def test_the_warm_rate_leaves_out_the_first_checkpoint(bench):
    curve = [(500, 3.0), (1000, 3.5), (1500, 4.0), (2000, 4.5)]
    assert bench.warm_rate(curve) == pytest.approx(1e-3)
    assert bench.warm_rate(curve[:2]) is None


_SMALLEST = "dna-16taxa-100sites"


def test_the_script_reads_the_classes_this_test_names(bench):
    assert bench.CLASSES == _CLASSES and (_CLASSES / _SMALLEST).is_dir()


@pytest.mark.skipif(not (_CLASSES / _SMALLEST).exists(),
                    reason="the benchmark classes are not present")
def test_a_class_survey_reaches_its_horizon_in_whole_checkpoints(bench):
    ctx = bench.class_context(_SMALLEST)
    result = bench.class_survey("cpu", ctx, horizon=1200, cap=60.0)
    v, t = zip(*result["curve"])
    assert v[0] == result["checkpoint_every"] == 500
    assert v[-1] == 1500 and result["outcome"] == "horizon"
    assert all(b > a for a, b in zip(t, t[1:])) and t[0] > result["setup"]


@pytest.mark.skipif(not (_CLASSES / _SMALLEST).exists(),
                    reason="the benchmark classes are not present")
def test_a_class_that_does_not_fit_is_recorded_and_the_run_goes_on(bench, tmp_path, monkeypatch):
    monkeypatch.setattr(bench, "_wgsl_fits", lambda ctx: "too large for this test")
    monkeypatch.setattr(bench, "engines_present",
                        lambda: {"cpu": True, "cuda": "absent", "wgsl": True})
    out = tmp_path / "run.jsonl"
    bench.main(["run", "--workload", "classes", "--engine", "wgsl", "--classes", _SMALLEST,
                "dna-64taxa-100sites", "--out", str(out)])
    lines = _lines(out)
    assert [line["status"] for line in lines] == ["skipped", "skipped"]
    assert all(line["params"]["outcome"] == "does not fit" for line in lines)


@pytest.mark.bench
@pytest.mark.skipif(not (_CLASSES / _SMALLEST).exists(),
                    reason="the benchmark classes are not present")
def test_the_first_class_of_each_data_type_is_not_timed_with_the_compile(bench, tmp_path):
    """The CUDA engine compiles its kernels at the first survey of each state
    count, about 4 s on an NVIDIA GB10.  Inside a class, that time would make
    the early rate look about a thousand times too slow, and the class would
    stop far short of its horizon and its cap.  A fresh process, so that no
    earlier test has compiled the kernels."""
    import subprocess
    import sys
    from tests.test_likelihood_gpu import _cuda_available
    if not _cuda_available():
        pytest.skip("CUDA not available")
    out = tmp_path / "run.jsonl"
    subprocess.run([sys.executable, str(_SCRIPT), "run", "--workload", "classes",
                    "--engine", "cuda", "--classes", _SMALLEST, "protein-16taxa-100sites",
                    "--out", str(out)], check=True, capture_output=True)
    lines = _lines(out)
    assert [line["params"]["class"] for line in lines] == [_SMALLEST, "protein-16taxa-100sites"]
    assert [line["params"]["outcome"] for line in lines] == ["horizon", "horizon"]


@pytest.fixture
def one_class(tmp_path):
    """The smallest benchmark class, copied into a folder of its own."""
    import shutil
    source = _CLASSES / _SMALLEST
    if not source.exists():
        pytest.skip("the benchmark classes are not present")
    folder = tmp_path / "classes"
    shutil.copytree(source, folder / _SMALLEST)
    return folder


def test_a_halting_survey_stops_at_its_cap_and_is_not_run_twice(bench, one_class, tmp_path):
    out, work = tmp_path / "run", tmp_path / "work"
    args = ((), [0], "cpu", 0.1, 1500, 1.0, 0.001, False, one_class)
    assert bench.halting(*args, out=out, work=work) == 1
    result = json.loads(bench.halting_result_path(_SMALLEST, 0.1, 0, out).read_text())
    assert result["halted"] is False and result["stopped_by"] == "max_variations"
    assert result["variations"] == 1500 and result["checkpoint_every"] == 500
    assert result["variations_to_halt"] is None and result["history"]
    # The QD-score rows, one per checkpoint, so beta can be read afterwards.
    assert result["schema"] == 2 and len(result["qd"]) >= 3
    assert all(len(row) == 3 for row in result["qd"])
    assert not list(work.rglob("*.pkl"))
    assert bench.halting(*args, out=out, work=work) == 0


def test_a_halting_run_keeps_its_work_in_its_own_folder(bench, one_class, tmp_path):
    out = tmp_path / "run"
    assert bench.halting((), [0], "cpu", 0.1, 1000, 1.0, 0.001, False, one_class,
                         out=out) == 1
    assert (out / _SMALLEST / "tau0.1-seed0.json").exists()
    assert (out / "work").is_dir() and not list((out / "work").rglob("*.pkl"))


def test_a_halting_survey_runs_on_the_cuda_engine(bench, one_class, tmp_path):
    """The CUDA engine's fit reads the cell, which the data settles first."""
    from tests.test_likelihood_gpu import _cuda_available
    if not _cuda_available():
        pytest.skip("CUDA not available")
    result = bench.halting_survey(_SMALLEST, "cuda", 0, 0.1, 6144, 1.0, 0.001, one_class,
                                  tmp_path / "work", say=lambda text: None)
    assert result["engine"] == "cuda" and result["stopped_by"] == "max_variations"
    assert result["variations"] >= 6144 and result["niches"] > 0


def test_a_stopped_halting_survey_carries_on_from_its_last_segment(bench, one_class, tmp_path):
    work = tmp_path / "work"
    said = []

    def stop_after_two(text):
        said.append(text)
        if text.startswith("segment 2"):
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        bench.halting_survey(_SMALLEST, "cpu", 0, 0.1, 2500, 1.0, 0.001, one_class, work,
                             say=stop_after_two)
    assert bench.halting_work_path(_SMALLEST, 0.1, 0, work).exists()
    said.clear()
    result = bench.halting_survey(_SMALLEST, "cpu", 0, 0.1, 2500, 1.0, 0.001, one_class,
                                  work, say=said.append)
    assert said[0].startswith("carrying on from")
    assert result["variations"] == 2500 and len(result["segments"]) >= 3


def test_a_halting_survey_of_other_settings_is_not_carried_on(bench, one_class, tmp_path):
    import pickle
    work = tmp_path / "work"
    path = bench.halting_work_path(_SMALLEST, 0.1, 0, work)
    path.parent.mkdir(parents=True)
    path.write_bytes(pickle.dumps({"settings": {"engine": "elsewhere"}}))
    with pytest.raises(ValueError, match="remove it"):
        bench.halting_survey(_SMALLEST, "cpu", 0, 0.1, 1500, 1.0, 0.001, one_class, work,
                             say=lambda text: None)
