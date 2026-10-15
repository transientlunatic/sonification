"""
Audio effects
=============
An AudioEffect transforms normalised float32 audio data and returns modified
data of the same dtype.  Effects are applied *after* the strain data has been
whitened, bandpassed, and normalised — i.e. they operate on the ready-to-save
audio signal.

Each effect produces an additional output file whose name is the base filename
with ``-{effect.name_suffix}`` appended before the ``.wav`` extension.

Implement the AudioEffect ABC to add custom effects::

    class MyEffect(AudioEffect):
        @property
        def name_suffix(self) -> str:
            return "my-effect"

        def apply(self, data: np.ndarray, sample_rate: int) -> np.ndarray:
            ...
            return modified_data

Built-in effects:

    PitchShift(n_steps)     Shift pitch by n semitones (default: +12 / one octave).
    TimeStretch(rate)       Stretch or compress duration (rate < 1 slows down).
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class AudioEffect(ABC):
    """Base class for audio post-processing effects."""

    @property
    @abstractmethod
    def name_suffix(self) -> str:
        """Suffix appended to the output filename, e.g. ``"transpose"``."""

    @abstractmethod
    def apply(self, data: np.ndarray, sample_rate: int) -> np.ndarray:
        """
        Apply the effect.

        Parameters
        ----------
        data:
            Normalised audio samples as float32 in the range [-1, 1].
        sample_rate:
            Sample rate of *data* in Hz.

        Returns
        -------
        np.ndarray
            Modified audio samples, same dtype as input.
        """


class PitchShift(AudioEffect):
    """
    Shift pitch by a fixed number of semitones without changing duration.

    Parameters
    ----------
    n_steps:
        Number of semitones to shift.  Positive values shift up, negative
        shift down.  Twelve semitones = one octave.  Default: +12.
    """

    def __init__(self, n_steps: float = 12.0) -> None:
        self.n_steps = n_steps

    @property
    def name_suffix(self) -> str:
        return "transpose"

    def apply(self, data: np.ndarray, sample_rate: int) -> np.ndarray:
        import librosa

        return librosa.effects.pitch_shift(
            data.astype(np.float32), sr=sample_rate, n_steps=self.n_steps
        )


class TimeStretch(AudioEffect):
    """
    Stretch or compress audio in time without changing pitch.

    Parameters
    ----------
    rate:
        Stretch factor.  Values less than 1 slow the audio down; values
        greater than 1 speed it up.  Default: 0.5 (half speed).
    """

    def __init__(self, rate: float = 0.5) -> None:
        self.rate = rate

    @property
    def name_suffix(self) -> str:
        return "stretched"

    def apply(self, data: np.ndarray, sample_rate: int) -> np.ndarray:
        import librosa

        return librosa.effects.time_stretch(data.astype(np.float32), rate=self.rate)
