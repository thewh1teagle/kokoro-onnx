import pytest

from kokoro_onnx.chunker import pause_after, split_phonemes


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


@pytest.mark.parametrize("end", [".", ".”", '."', ".)", "?”)", "…”"])
def test_closing_marks_stay_with_their_sentence(end):
    text = f"one two{end} three four five."
    assert split_phonemes(text, 18) == [f"one two{end}", "three four five."]
    assert pause_after(f"one two{end}", 0.25, 0.1) == 0.25


@pytest.mark.parametrize(
    ("text", "pause"), [("one,”", 0.1), ("one,", 0.1), ("one”", 0), ("”", 0), ("", 0)]
)
def test_pause_follows_the_mark(text, pause):
    assert pause_after(text, 0.25, 0.1) == pause


def test_an_opening_quote_starts_the_next_batch():
    assert split_phonemes('one two. "three four."', 14) == ["one two.", '"three four."']
