import numpy as np
import pytest

from kokoro_onnx.pauses import insert
from kokoro_onnx.sliding import Timing

SAMPLE_RATE = 24000


def speech_with_gap(start: float, end: float) -> np.ndarray:
    audio = np.ones(SAMPLE_RATE, dtype=np.float32)
    audio[int(start * SAMPLE_RATE) : int(end * SAMPLE_RATE)] = 0
    return audio


def test_gap_between_speech_is_topped_up():
    audio = speech_with_gap(0.4, 0.5)
    timings = [Timing(".", 0.4, 0.5), Timing("a", 0.5, 1.0)]

    padded, moved = insert(audio, timings, SAMPLE_RATE, 0.5, 0.1)

    assert len(padded) == len(audio) + int(0.4 * SAMPLE_RATE)
    assert moved[1].start == pytest.approx(0.9)


@pytest.mark.parametrize("marks", [".", "?!", '."'])
def test_marks_after_the_last_spoken_phoneme_add_no_pause(marks):
    audio = speech_with_gap(0.8, 1.0)
    timings = [Timing("a", 0.0, 0.8)]
    timings += [Timing(mark, 0.8, 0.9) for mark in marks]

    padded, moved = insert(audio, timings, SAMPLE_RATE, 0.5, 0.1)

    assert len(padded) == len(audio)
    assert moved == timings


@pytest.mark.parametrize("marks", [".", "?!", "...", "!!!", ',"'])
def test_marks_sharing_a_gap_pad_it_once(marks):
    audio = speech_with_gap(0.4, 0.5)
    timings = [Timing("a", 0.0, 0.4)]
    timings += [Timing(m, 0.4 + i / 50, 0.42 + i / 50) for i, m in enumerate(marks)]
    timings.append(Timing("b", 0.5, 1.0))

    padded, moved = insert(audio, timings, SAMPLE_RATE, 0.5, 0.5)

    assert len(padded) == len(audio) + int(0.4 * SAMPLE_RATE)
    assert moved[-1].start == pytest.approx(0.9)


@pytest.mark.parametrize("closure", [0.24, 0.3])
def test_quiet_frames_in_the_next_word_are_not_padded(closure):
    audio = speech_with_gap(closure, 0.35)
    timings = [
        Timing("a", 0.0, 0.15),
        Timing(".", 0.15, 0.175),
        Timing(" ", 0.175, 0.2),
        Timing("a", 0.2, closure),
        Timing("t", closure, 0.4),
        Timing("i", 0.4, 1.0),
    ]

    padded, moved = insert(audio, timings, SAMPLE_RATE, 0.25, 0.1)

    np.testing.assert_array_equal(padded, audio)
    assert moved == timings


def test_no_fallback_to_a_closure_in_the_previous_word():
    audio = speech_with_gap(0.37, 0.4)
    audio[int(0.59 * SAMPLE_RATE) : int(0.62 * SAMPLE_RATE)] = 0
    timings = [
        Timing("t", 0.0, 0.43),
        Timing("a", 0.43, 0.47),
        Timing(",", 0.47, 0.5),
        Timing("s", 0.5, 1.0),
    ]

    padded, moved = insert(audio, timings, SAMPLE_RATE, 0.25, 0.1)

    np.testing.assert_array_equal(padded, audio)
    assert moved == timings


def test_gap_just_before_the_mark_ends_is_topped_up():
    audio = speech_with_gap(0.38, 0.48)
    timings = [Timing("a", 0.48, 0.49), Timing(".", 0.49, 0.5), Timing("b", 0.5, 1.0)]

    padded, moved = insert(audio, timings, SAMPLE_RATE, 0.25, 0.1)

    assert len(padded) == len(audio) + int(0.15 * SAMPLE_RATE)
    assert moved[-1].start == pytest.approx(0.65)


@pytest.mark.parametrize("start", [0.5, 0.55])
def test_gap_after_an_early_onset_is_topped_up_in_silence(start):
    audio = speech_with_gap(start, start + 0.03)
    timings = [
        Timing("n", 0.3, 0.4),
        Timing(".", 0.4, 0.45),
        Timing(" ", 0.45, 0.5),
        Timing("s", 0.5, 0.58),
        Timing("k", 0.58, 0.65),
    ]

    padded, moved = insert(audio, timings, SAMPLE_RATE, 0.25, 0.1)

    expected = np.ones(len(audio) + int(0.22 * SAMPLE_RATE), dtype=audio.dtype)
    left = int(start * SAMPLE_RATE)
    expected[left : left + int(0.25 * SAMPLE_RATE)] = 0
    np.testing.assert_array_equal(padded, expected)
    assert moved[3].start == pytest.approx(0.72)
