import ctypes
import ctypes.util
import os
import platform
import re
import sys
import threading

import phonemizer
from phonemizer.backend.espeak.wrapper import EspeakWrapper

from .config import DEFAULT_VOCAB, MAX_PHONEME_LENGTH, EspeakConfig
from .log import log

try:
    import espeakng_loader
except ImportError:  # packaged without it, to use the system's espeak-ng
    espeakng_loader = None

# espeak-ng holds process-global state, so concurrent phonemization returns
# corrupted phonemes. Inference stays outside this lock and runs concurrently.
_espeak_lock = threading.Lock()


def _resolve_espeak(config: EspeakConfig) -> tuple[str, str | None]:
    """Find an espeak-ng library that loads, and the data directory it needs.

    PHONEMIZER_ESPEAK_LIBRARY wins, then the config, then the bundled library,
    and the one installed on the system is the last resort.
    """
    lib_path = os.getenv("PHONEMIZER_ESPEAK_LIBRARY") or config.lib_path
    data_path = config.data_path
    if espeakng_loader:
        lib_path = lib_path or espeakng_loader.get_library_path()
        data_path = data_path or espeakng_loader.get_data_path()

    if lib_path:
        try:
            ctypes.cdll.LoadLibrary(str(lib_path))
            return str(lib_path), data_path
        except OSError as error:
            log.error(f"Failed to load espeak shared library: {error}")
            log.warning("Falling back to system wide espeak-ng library")

    error_info = (
        "Failed to load espeak-ng from fallback. Please install espeak-ng system wide.\n"
        "\tSee https://github.com/espeak-ng/espeak-ng/blob/master/docs/guide.md\n"
        "\tNote: you can specify shared library path using PHONEMIZER_ESPEAK_LIBRARY environment variable.\n"
        f"Environment:\n\t{platform.platform()} ({platform.release()}) | {sys.version}"
    )
    lib_path = ctypes.util.find_library("espeak-ng") or ctypes.util.find_library(
        "espeak"
    )
    if not lib_path:
        raise RuntimeError(error_info)
    try:
        ctypes.cdll.LoadLibrary(lib_path)
    except OSError as error:
        raise RuntimeError(f"{error}: {error_info}") from error
    # The bundled data belongs to the bundled library, the system one has its own
    return lib_path, config.data_path


class Tokenizer:
    def __init__(
        self, espeak_config: EspeakConfig | None = None, vocab: dict | None = None
    ):
        self.vocab = vocab or DEFAULT_VOCAB

        lib_path, data_path = _resolve_espeak(espeak_config or EspeakConfig())
        with _espeak_lock:
            EspeakWrapper.set_data_path(data_path)
            EspeakWrapper.set_library(lib_path)

    # espeak-ng reads "$260 million" as "dollar two hundred sixty million",
    # putting the currency before the amount. Spell the amount out in words
    # order instead: "260 million dollars".
    _DOLLAR_AMOUNT = re.compile(
        r"\$(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d+))?"
        r"(?:\s+(thousand|million|billion|trillion))?(?![\d%])",
        re.IGNORECASE,
    )

    @staticmethod
    def _spell_dollars(match: re.Match) -> str:
        whole, fraction, scale = match.groups()
        if scale:
            amount = whole if fraction is None else f"{whole}.{fraction}"
            return f"{amount} {scale.lower()} dollars"
        dollars = int(whole.replace(",", ""))
        cents = 0
        if fraction is not None:
            if len(fraction) > 2:
                return match.group(0)
            cents = int(fraction.ljust(2, "0"))
        parts = []
        if dollars or not cents:
            parts.append(f"{whole} dollar" + ("" if dollars == 1 else "s"))
        if cents:
            parts.append(f"{cents} cent" + ("" if cents == 1 else "s"))
        return " and ".join(parts)

    @staticmethod
    def normalize_text(text) -> str:
        return Tokenizer._DOLLAR_AMOUNT.sub(
            Tokenizer._spell_dollars, text.strip()
        )

    def tokenize(self, phonemes, limit: int | None = MAX_PHONEME_LENGTH):
        """Map phonemes to token ids, dropping anything outside the vocabulary."""
        if limit is not None and len(phonemes) > limit:
            raise ValueError(f"text is too long, must be less than {limit} phonemes")
        return [i for i in map(self.vocab.get, phonemes) if i is not None]

    def known(self, phonemes: str) -> str:
        """The phonemes that survive tokenization, aligned one to one with it."""
        return "".join(p for p in phonemes if p in self.vocab)

    def phonemize(self, text, lang="en-us", norm=True) -> str:
        """
        Convert text to phonemes with espeak-ng.

        lang is an espeak-ng language code, such as 'en-us', 'en-gb' or 'fr-fr'.
        """
        if norm:
            text = Tokenizer.normalize_text(text)

        with _espeak_lock:
            phonemes = phonemizer.phonemize(
                text, lang, preserve_punctuation=True, with_stress=True
            )
        phonemes = "".join(filter(lambda p: p in self.vocab, phonemes))
        return phonemes.strip()
