import numpy as np
import pytest

from kokoro_onnx.sliding import synthesize


@pytest.mark.parametrize("first_samples, boundary", [(600, 900), (200, 999)])
def test_continuous_join_keeps_both_phonemes(first_samples, boundary):
    def run(tokens):
        frames = np.ones(len(tokens) + 2, dtype=np.int64)
        samples = 600 if tokens[0] == 1 else first_samples
        return np.ones(len(frames) * samples, dtype=np.float32), frames

    audio, edges = synthesize(
        run, [1, 2, 3, 4], sample_rate=24000, keep=2, context=0, lookahead=0
    )
    assert edges.tolist() == [0, 600, boundary, len(audio) - first_samples, len(audio)]
