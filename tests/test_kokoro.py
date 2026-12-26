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


@pytest.mark.parametrize("continuous", [False, True])
@pytest.mark.parametrize("phonemes", ["", "☃☃"])
def test_nothing_to_say_is_a_clear_error(make_kokoro, phonemes, continuous):
    with pytest.raises(ValueError, match="phonemes"):
        make_kokoro().create(
            phonemes, "af_test", is_phonemes=True, continuous=continuous
        )


def test_unknown_phonemes_are_reported(make_kokoro, caplog):
    make_kokoro().create("a☃b", "af_test", is_phonemes=True)
    assert "☃" in caplog.text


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


@pytest.mark.parametrize("timed", [False, True])
def test_stream_produces_the_audio_of_create(make_kokoro, timed):
    kokoro = make_kokoro(timed=timed)
    audio, _ = kokoro.create(LONG_TEXT, "af_test")
    chunks = collect(kokoro, LONG_TEXT)
    assert len(chunks) > 1
    np.testing.assert_array_equal(np.concatenate(chunks), audio)


def test_smaller_batches_shorten_the_first_chunk(make_kokoro):
    kokoro = make_kokoro()
    text = "Hello there, this is one. And this is another one."
    whole = collect(kokoro, text)
    split = collect(kokoro, text, max_phoneme_length=40)
    assert len(whole) == 1
    assert len(split) == 2
    assert len(split[0]) < len(whole[0])


@pytest.mark.parametrize("length", [0, 511])
def test_batch_size_is_validated(make_kokoro, length):
    with pytest.raises(ValueError, match="max_phoneme_length"):
        collect(make_kokoro(), "Hello", max_phoneme_length=length)


def test_stream_raises_inference_errors(make_kokoro):
    kokoro = make_kokoro()

    def fail(*_):
        raise RuntimeError("inference failed")

    kokoro.sess.run = fail
    with pytest.raises(RuntimeError, match="inference failed"):
        collect(kokoro, "Hello")
