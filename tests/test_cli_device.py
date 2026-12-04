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


def test_auto_takes_a_webgpu_gpu_when_cuda_is_not_there(monkeypatch, capsys):
    _cuda(monkeypatch, False)
    _adapter(monkeypatch, "IntegratedGPU")
    assert cli._resolve_device("auto") == "wgsl"
    assert "Apple M4 Pro" in capsys.readouterr().err


@pytest.mark.parametrize("kind", ["CPU", "none"])
def test_auto_takes_the_cpu_without_cuda_or_a_webgpu_gpu(monkeypatch, kind):
    """A software adapter runs the kernels on the CPU, more slowly than the
    CPU engine, so auto does not choose it."""
    _cuda(monkeypatch, False)
    _adapter(monkeypatch, kind)
    assert cli._resolve_device("auto") == "cpu"


def test_auto_takes_the_cpu_when_wgpu_is_not_installed(monkeypatch):
    _cuda(monkeypatch, False)
    monkeypatch.setattr(cli, "_wgpu_installed", lambda: False)
    assert cli._resolve_device("auto") == "cpu"


def test_an_explicit_cuda_falls_back_to_the_cpu_only(monkeypatch, capsys):
    _cuda(monkeypatch, False)
    _adapter(monkeypatch, "IntegratedGPU")
    assert cli._resolve_device("cuda") == "cpu"
    assert "CUDA unavailable" in capsys.readouterr().err


def test_wgsl_without_wgpu_names_the_install(monkeypatch, capsys):
    monkeypatch.setattr(cli, "_wgpu_installed", lambda: False)
    with pytest.raises(SystemExit) as stop:
        cli._resolve_device("wgsl")
    assert stop.value.code == 1
    assert "hifuku[wgsl]" in capsys.readouterr().err
