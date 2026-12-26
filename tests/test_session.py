import pytest

from kokoro_onnx import session

GPU = ["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"]
CPU = ["AzureExecutionProvider", "CPUExecutionProvider"]


@pytest.fixture
def environment(monkeypatch):
    def configure(available, installed=(), provider=None):
        monkeypatch.setattr(session.rt, "get_available_providers", lambda: available)
        monkeypatch.setattr(session, "_installed", lambda name: name in installed)
        monkeypatch.delenv("ONNX_PROVIDER", raising=False)
        if provider:
            monkeypatch.setenv("ONNX_PROVIDER", provider)

    return configure


def test_plain_install_runs_on_cpu(environment):
    environment(CPU)
    assert session.resolve_providers() == ["CPUExecutionProvider"]


def test_gpu_install_skips_tensorrt(environment):
    environment(GPU, installed=["onnxruntime-gpu"])
    assert session.resolve_providers() == GPU[1:]


def test_environment_variable_wins(environment):
    environment(GPU, installed=["onnxruntime-gpu"], provider=GPU[0])
    assert session.resolve_providers() == [GPU[0]]


def test_gpu_package_shadowed_by_the_plain_one_is_reported(environment, caplog):
    environment(CPU, installed=["onnxruntime-gpu"])
    session.resolve_providers()
    assert "pip uninstall -y onnxruntime onnxruntime-gpu" in caplog.text
