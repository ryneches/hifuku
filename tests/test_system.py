"""What the machine offers Hifuku, and the ``hifuku info`` report of it."""
import types

import pytest

from hifuku import cli, system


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


def test_the_cpu_engine_is_always_usable():
    status = system.cpu_status()
    assert status.usable and status.name == "cpu"


def test_cuda_without_a_device_is_not_usable_and_says_why(monkeypatch):
    _cuda(monkeypatch, False)
    status = system.cuda_status()
    assert not status.usable
    assert "NVIDIA" in status.note


def test_wgsl_without_wgpu_names_the_install(monkeypatch):
    monkeypatch.setattr(system, "_wgpu_installed", lambda: False)
    status = system.wgsl_status()
    assert not status.usable
    assert "hifuku[wgsl]" in status.note


def test_wgsl_on_a_hardware_adapter_names_the_gpu(monkeypatch):
    _adapter(monkeypatch, "IntegratedGPU")
    status = system.wgsl_status()
    assert status.usable and not status.software
    assert "Apple M4 Pro" in status.note and "Metal" in status.note


def test_a_software_adapter_is_usable_but_marked(monkeypatch):
    _adapter(monkeypatch, "CPU", name="llvmpipe")
    status = system.wgsl_status()
    assert status.usable and status.software


@pytest.mark.parametrize("cuda, wgsl, expected", [
    (True, "IntegratedGPU", "cuda"),
    (False, "IntegratedGPU", "wgsl"),
    (False, "CPU", "cpu"),
    (False, "none", "cpu"),
])
def test_auto_prefers_cuda_then_a_webgpu_gpu_then_the_cpu(monkeypatch, cuda, wgsl,
                                                          expected):
    _cuda(monkeypatch, cuda)
    _adapter(monkeypatch, wgsl)
    assert system.auto_engine().name == expected


def test_info_lists_every_engine_and_the_default(monkeypatch, capsys):
    _cuda(monkeypatch, False)
    _adapter(monkeypatch, "IntegratedGPU")
    cli.main(["info"])
    out = capsys.readouterr().out
    for line in ("hifuku ", "Python ", "cpu ", "cuda ", "wgsl ", "numpy ", "h5py "):
        assert line in out
    assert "Apple M4 Pro" in out
    assert "--device auto" in out and "wgsl engine" in out


def test_info_reads_as_a_report_not_an_error(monkeypatch, capsys):
    """An engine that is not there is a normal state of a machine."""
    _cuda(monkeypatch, False)
    _adapter(monkeypatch, "none")
    cli.main(["info"])
    captured = capsys.readouterr()
    text = (captured.out + captured.err).lower()
    assert "error" not in text and "warning" not in text
    assert captured.err == ""
