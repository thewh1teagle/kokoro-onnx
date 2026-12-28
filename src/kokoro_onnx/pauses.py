"""
Silence at sentence and clause boundaries, placed with the model's timings.

The model leaves its own gap after a full stop, but not always a long one:
around 0.1s between the lines of a dialogue, which runs them together. Knowing
when every phoneme is spoken, the gap after a mark can be topped up to what the
text asks for, wherever the mark falls.
"""

import numpy as np
from numpy.typing import NDArray

from .chunker import pause_after
from .sliding import Timing

# A frame this far below the loudest frame counts as part of a pause. Measuring
# against the loudest sample instead reads speech as near silence and pads gaps
# that were already long enough.
_QUIET_DB = -40
_FRAME = 0.01
# The model usually renders the gap a mark causes just before the mark's own
# timing ends, sometimes just after, so the pause is looked for on both sides
_REACH = 0.15
# After sounds like "n", the next onset can precede the actual gap by 50 ms.
_ONSET_SLACK = 0.05


def _quiet_frames(audio: NDArray[np.float32], frame: int) -> NDArray[np.bool_]:
    """Which frames of the audio are quiet enough to be part of a pause."""
    usable = len(audio) // frame * frame
    loudness = np.sqrt((audio[:usable].reshape(-1, frame) ** 2).mean(1))
    return loudness <= float(loudness.max()) * 10 ** (_QUIET_DB / 20)


def _run_around(
    quiet: NDArray[np.bool_], at: int, reach: int, previous: int, stop: int
) -> tuple[int, int]:
    """Find the nearest quiet frame in bounds, then measure its entire run."""
    # Allow one frame of rounding at the previous onset.
    first = max(0, at - reach, previous - 1)
    stop = min(len(quiet), at + reach + 1, stop)
    inside = next(
        (
            index
            for index in sorted(range(first, stop), key=lambda i: abs(i - at))
            if quiet[index]
        ),
        None,
    )
    if inside is None:
        return at, 0

    start = inside
    while start > 0 and quiet[start - 1]:
        start -= 1
    end = inside
    while end + 1 < len(quiet) and quiet[end + 1]:
        end += 1
    return start, end - start + 1


def insert(
    audio: NDArray[np.float32],
    timings: list[Timing],
    sample_rate: int,
    sentence: float,
    clause: float,
) -> tuple[NDArray[np.float32], list[Timing]]:
    """Lengthen the pause after every mark, and move later timings along."""
    if not timings or not (sentence or clause):
        return audio, timings

    frame = max(1, int(_FRAME * sample_rate))
    quiet = _quiet_frames(audio, frame)
    reach = int(_REACH / _FRAME)
    slack = int(_ONSET_SLACK / _FRAME)

    parts: list[NDArray[np.float32]] = []
    moved: list[Timing] = []
    cut, shift = 0, 0.0
    # Marks written together, like "?!" or "...", share one gap. It is topped up
    # to the longest pause any of them asks for, not once per mark
    gap, added = -1, 0.0
    spoken = (t for t in timings if t.phoneme.isalpha())
    previous, following = 0, next(spoken, None)

    for timing in timings:
        moved.append(Timing(timing.phoneme, timing.start + shift, timing.end + shift))

        if following is None:
            continue
        if timing.phoneme.isalpha():
            previous = int(timing.start * sample_rate) // frame
            following = next(spoken, None)
            continue

        target = pause_after(timing.phoneme, sentence, clause)
        if not target:
            continue

        at = int(timing.end * sample_rate) // frame
        # Don't mistake a closure later in the next word for a pause.
        onset = int(following.start * sample_rate) // frame
        stop = min(int(following.end * sample_rate) // frame, onset + slack + 1)
        start, length = _run_around(quiet, at, reach, previous, stop)
        if start != gap:
            gap, added = start, 0.0
        missing = target - length * _FRAME - added

        # Splice inside the silence the model left. Cutting into sound to force
        # a gap is audible, and a mark the model ran straight through is a mark
        # it did not mean to stop on
        if not length or missing <= 0:
            continue

        middle = (start + length // 2) * frame
        parts += [
            audio[cut:middle],
            np.zeros(int(missing * sample_rate), dtype=audio.dtype),
        ]
        cut = middle
        shift += missing
        added += missing

    if not parts:
        return audio, timings

    parts.append(audio[cut:])
    return np.concatenate(parts), moved
