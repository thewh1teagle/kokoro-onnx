from types import SimpleNamespace

import numpy as np
import pytest

from kokoro_onnx import Kokoro

FRAMES_PER_TOKEN = 4
SAMPLES_PER_FRAME = 600


class FakeSession:
    """A model without weights: every token becomes a fixed stretch of tone."""

    def __init__(self, timed=True, speed_type="tensor(float)", model_path=None):
        self._model_path = model_path
        self.timed = timed
        self.speed_type = speed_type
        self.feeds = []

    def get_inputs(self):
        types = {
            "input_ids": "tensor(int64)",
            "style": "tensor(float)",
            "speed": self.speed_type,
        }
        return [SimpleNamespace(name=n, type=t) for n, t in types.items()]

    def get_outputs(self):
        names = ["waveform", "duration"] if self.timed else ["waveform"]
        return [SimpleNamespace(name=name) for name in names]

    def get_modelmeta(self):
        return SimpleNamespace(custom_metadata_map={})

    def run(self, _, inputs):
        self.feeds.append(inputs)
        tokens = inputs["input_ids"].shape[1]
        samples = np.arange(tokens * FRAMES_PER_TOKEN * SAMPLES_PER_FRAME)
        audio = np.sin(samples * 0.1).astype(np.float32)
        return [audio, np.full(tokens, FRAMES_PER_TOKEN)][: 1 + self.timed]


@pytest.fixture
def make_kokoro(tmp_path):
    model = tmp_path / "model.onnx"
    model.touch()
    voices = tmp_path / "voices.npz"
    np.savez(voices, af_test=np.zeros((510, 1, 256), dtype=np.float32))

    def make(**options):
        options.setdefault("model_path", str(model))
        return Kokoro.from_session(FakeSession(**options), str(voices))

    return make
