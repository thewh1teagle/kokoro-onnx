from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from kokoro_onnx import tokenizer
from kokoro_onnx.config import EspeakConfig
from kokoro_onnx.tokenizer import Tokenizer


def test_line_breaks_separate_words():
    phonemize = Tokenizer().phonemize
    assert phonemize("Hello world\nsecond line") == phonemize("Hello world second line")


def test_concurrent_calls_agree():
    phonemize = Tokenizer().phonemize
    texts = [f"This is sentence number {i}." for i in range(8)] * 4
    with ThreadPoolExecutor(4) as pool:
        assert list(pool.map(phonemize, texts)) == [phonemize(text) for text in texts]


def test_the_given_config_is_left_alone():
    config = EspeakConfig()
    Tokenizer(config)
    assert config == EspeakConfig()


@pytest.mark.parametrize("lib_path", [None, "missing-library"])
def test_system_espeak_uses_its_own_data(monkeypatch, lib_path):
    """Without the bundled library, or with one that fails to load."""

    def load(path):
        if path != "system-espeak":
            raise OSError(path)

    if lib_path is None:
        monkeypatch.setattr(tokenizer, "espeakng_loader", None)
    monkeypatch.delenv("PHONEMIZER_ESPEAK_LIBRARY", raising=False)
    monkeypatch.setattr(tokenizer.ctypes.cdll, "LoadLibrary", load, raising=False)
    monkeypatch.setattr(
        tokenizer.ctypes.util, "find_library", lambda name: "system-espeak"
    )
    resolved = tokenizer._resolve_espeak(EspeakConfig(lib_path=lib_path))
    assert resolved == ("system-espeak", None)


@pytest.mark.parametrize("use_env", [False, True])
@pytest.mark.parametrize(
    "lib_path, data_path, expected_data",
    [
        ("custom-espeak", None, None),
        ("custom-espeak", "custom-data", "custom-data"),
        ("bundled-espeak", None, "bundled-data"),
        ("bundled-espeak", "custom-data", "custom-data"),
    ],
)
def test_explicit_espeak_data(monkeypatch, use_env, lib_path, data_path, expected_data):
    monkeypatch.setattr(tokenizer.ctypes.cdll, "LoadLibrary", lambda path: None)
    loader = SimpleNamespace(
        get_library_path=lambda: "bundled-espeak",
        get_data_path=lambda: "bundled-data",
    )
    monkeypatch.setattr(tokenizer, "espeakng_loader", loader)
    config = EspeakConfig(data_path=data_path)
    if use_env:
        monkeypatch.setenv("PHONEMIZER_ESPEAK_LIBRARY", lib_path)
    else:
        monkeypatch.delenv("PHONEMIZER_ESPEAK_LIBRARY", raising=False)
        config.lib_path = lib_path

    assert tokenizer._resolve_espeak(config) == (lib_path, expected_data)
