import pytest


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


def test_session_created_from_bytes_has_no_path(make_kokoro):
    audio, _ = make_kokoro(model_path=None).create("abc", "af_test", is_phonemes=True)
    assert len(audio)
