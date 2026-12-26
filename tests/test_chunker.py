import pytest

from kokoro_onnx.chunker import split_phonemes


@pytest.mark.parametrize(
    "text", ["wɜːd " * 400, "a" * 1200, "a" * 510, "one, two. three? " * 90, "short"]
)
@pytest.mark.parametrize("limit", [40, 510])
def test_batches_are_bounded_and_lose_nothing(text, limit):
    batches = split_phonemes(text, limit)
    assert all(0 < len(batch) <= limit for batch in batches)
    assert "".join(batches).replace(" ", "") == text.replace(" ", "")


def test_sentence_ends_are_preferred():
    assert split_phonemes("one two. three four.", 12) == ["one two.", "three four."]


def test_blank_text_has_no_batches():
    assert split_phonemes("  ") == []
