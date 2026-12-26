import pytest

from kokoro_onnx.chunker import pause_after


@pytest.mark.parametrize(
    ("phonemes", "expected"),
    [
        ("hello.", 0.25),
        ("hello,", 0.1),
        ("hello", 0.0),
        ("hello.”", 0.25),
        ('hello!"', 0.25),
        ("hello?)", 0.25),
        ("hello,”", 0.1),
        ("hello ”", 0.0),
        ("”", 0.0),
        ("", 0.0),
    ],
)
def test_pause_after_a_batch(phonemes, expected):
    assert pause_after(phonemes, 0.25, 0.1) == expected
