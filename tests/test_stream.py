import asyncio

import numpy as np
import pytest


def collect(kokoro, text, **options):
    async def run():
        return [a async for a, _ in kokoro.create_stream(text, "af_test", **options)]

    return asyncio.run(run())


@pytest.mark.parametrize("timed", [False, True])
def test_stream_produces_the_audio_of_create(make_kokoro, timed):
    kokoro = make_kokoro(timed=timed)
    text = "Hello there, this is a sentence. " * 40
    audio, _ = kokoro.create(text, "af_test")
    chunks = collect(kokoro, text)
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


def test_stream_skips_unknown_symbol_after_full_sentence(make_kokoro):
    kokoro = make_kokoro()
    sentence = "hɛloʊ."
    chunks = collect(
        kokoro, sentence + " 🎉", is_phonemes=True, max_phoneme_length=len(sentence)
    )
    assert len(chunks) == 1
    assert len(chunks[0])
