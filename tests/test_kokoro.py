import asyncio

import numpy as np
import pytest

from kokoro_onnx import SAMPLE_RATE

LONG_TEXT = "Hello there, this is a sentence. " * 40


def collect(kokoro, text, **options):
    async def run():
        return [a async for a, _ in kokoro.create_stream(text, "af_test", **options)]

    return asyncio.run(run())


@pytest.mark.parametrize("continuous", [False, True])
def test_long_text_stays_within_the_model_context(make_kokoro, continuous):
    kokoro = make_kokoro()
    audio, sample_rate = kokoro.create(
        "hello there " * 300, "af_test", continuous=continuous
    )
    assert sample_rate == SAMPLE_RATE
    assert len(audio)
    assert len(kokoro.sess.feeds) > 1
    assert all(feed["input_ids"].shape[1] <= 512 for feed in kokoro.sess.feeds)


def test_style_row_follows_the_token_count(make_kokoro):
    kokoro = make_kokoro()
    voice = np.arange(510, dtype=np.float32)[:, None, None].repeat(256, axis=2)
    kokoro.create("abc", voice, is_phonemes=True)
    assert kokoro.sess.feeds[0]["style"][0, 0] == 2


@pytest.mark.parametrize(
    "declared, dtype, expected",
    [("tensor(float)", np.float32, 1.5), ("tensor(int32)", np.int32, 2)],
)
def test_speed_uses_the_type_the_model_declares(make_kokoro, declared, dtype, expected):
    kokoro = make_kokoro(speed_type=declared)
    kokoro.create("abc", "af_test", speed=1.5, is_phonemes=True)
    speed = kokoro.sess.feeds[0]["speed"]
    assert speed.dtype == dtype
    assert speed.tolist() == [expected]


def test_timings_cover_every_phoneme_in_order(make_kokoro):
    phonemes = "həlˈoʊ wˈɜːld. " * 60
    audio, sample_rate, timings = make_kokoro().create_timed(
        phonemes, "af_test", is_phonemes=True
    )
    starts = [timing.start for timing in timings]
    assert "".join(t.phoneme for t in timings).replace(" ", "") == phonemes.replace(
        " ", ""
    )
    assert starts == sorted(starts)
    assert timings[-1].end <= len(audio) / sample_rate + 1e-6


def test_stream_raises_inference_errors(make_kokoro):
    kokoro = make_kokoro()

    def fail(*_):
        raise RuntimeError("inference failed")

    kokoro.sess.run = fail
    with pytest.raises(RuntimeError, match="inference failed"):
        collect(kokoro, "Hello")


def test_create_skips_unknown_symbol_beyond_model_limit(make_kokoro):
    kokoro = make_kokoro()
    sentence = "a" * 509 + "."
    audio, _ = kokoro.create(sentence + " 🎉", "af_test", is_phonemes=True)
    assert len(audio)
    assert len(kokoro.sess.feeds) == 1
