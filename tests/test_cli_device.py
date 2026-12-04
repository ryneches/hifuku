"""How the command line chooses an engine from ``--device``."""
import types

import pytest

from hifuku import cli


def _cuda(monkeypatch, present: bool):
    from numba import cuda
    monkeypatch.setattr(cuda, "is_available", lambda: present)


def _adapter(monkeypatch, kind: str, name: str = "Apple M4 Pro"):
    """A WebGPU adapter of the given kind: "IntegratedGPU", "CPU", or "none"."""
    pytest.importorskip("wgpu")
    import hifuku.wgsl.device as device
    if kind == "none":
        def missing():
            raise RuntimeError("wgpu found no adapter other than OpenGL")
        monkeypatch.setattr(device, "default_device", missing)
        return
    fake = types.SimpleNamespace(adapter=types.SimpleNamespace(
        info={"adapter_type": kind, "device": name, "backend_type": "Metal"}))
    monkeypatch.setattr(device, "default_device", lambda: fake)


@pytest.mark.parametrize("command", ["survey", "run"])
def test_the_default_device_is_auto(command):
    args = cli.build_parser().parse_args([command, "a.fasta", "out.h5"])
    assert args.device == "auto"


def test_auto_takes_cuda_when_it_is_there(monkeypatch):
    _cuda(monkeypatch, True)
    assert cli._resolve_device("auto") == "cuda"


def _reads_as_normal(text: str) -> bool:
    """A message of a normal run names what it uses, and nothing it lacks."""
    lowered = text.lower()
    return not any(word in lowered for word in ("warning", "error", "unavailable",
                                                "not available", "fall"))


def test_auto_takes_a_webgpu_gpu_when_cuda_is_not_there(monkeypatch, capsys):
    _cuda(monkeypatch, False)
    _adapter(monkeypatch, "IntegratedGPU")
    assert cli._resolve_device("auto") == "wgsl"
    err = capsys.readouterr().err
    assert "WGSL engine" in err and "Apple M4 Pro" in err
    assert _reads_as_normal(err)


@pytest.mark.parametrize("kind", ["CPU", "none"])
def test_auto_takes_the_cpu_without_cuda_or_a_webgpu_gpu(monkeypatch, capsys, kind):
    """A software adapter runs the kernels on the CPU, more slowly than the
    CPU engine, so auto does not choose it."""
    _cuda(monkeypatch, False)
    _adapter(monkeypatch, kind)
    assert cli._resolve_device("auto") == "cpu"
    err = capsys.readouterr().err
    assert "CPU engine" in err and "hifuku info" in err
    assert _reads_as_normal(err)


def test_auto_names_the_cuda_device(monkeypatch, capsys):
    _cuda(monkeypatch, True)
    assert cli._resolve_device("auto") == "cuda"
    err = capsys.readouterr().err
    assert "CUDA engine" in err and _reads_as_normal(err)


def test_auto_takes_the_cpu_when_wgpu_is_not_installed(monkeypatch):
    from hifuku import system
    _cuda(monkeypatch, False)
    monkeypatch.setattr(system, "_wgpu_installed", lambda: False)
    assert cli._resolve_device("auto") == "cpu"


def test_an_explicit_cuda_falls_back_to_the_cpu_only(monkeypatch, capsys):
    """The user asked for CUDA and gets the CPU, so this one is a warning."""
    _cuda(monkeypatch, False)
    _adapter(monkeypatch, "IntegratedGPU")
    assert cli._resolve_device("cuda") == "cpu"
    err = capsys.readouterr().err
    assert err.startswith("warning:") and "hifuku info" in err


def test_a_library_warning_prints_as_one_plain_line(monkeypatch, capsys):
    """Python's default format shows a file path and a line of source under
    the message, which reads as a crash."""
    import warnings

    def warns(args):
        warnings.warn("the survey has not settled", RuntimeWarning, stacklevel=2)
    monkeypatch.setattr(cli, "_cmd_info", warns)
    cli.main(["info"])
    err = capsys.readouterr().err
    assert err == "warning: the survey has not settled\n"


def test_wgsl_without_wgpu_names_the_install(monkeypatch, capsys):
    from hifuku import system
    monkeypatch.setattr(system, "_wgpu_installed", lambda: False)
    with pytest.raises(SystemExit) as stop:
        cli._resolve_device("wgsl")
    assert stop.value.code == 1
    assert "hifuku[wgsl]" in capsys.readouterr().err
