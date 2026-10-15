import numpy as np
import pytest

pytest.importorskip("librosa")

from sonification.effects import AudioEffect, PitchShift, TimeStretch

SR = 4096


@pytest.fixture
def tone():
    t = np.arange(SR) / SR
    return np.sin(2 * np.pi * 220 * t).astype(np.float32)


def test_suffixes():
    assert PitchShift().name_suffix == "transpose"
    assert TimeStretch().name_suffix == "stretched"


def test_pitch_shift_preserves_length_and_dtype(tone):
    out = PitchShift(12).apply(tone, SR)
    assert out.shape == tone.shape
    assert out.dtype == np.float32


def test_time_stretch_changes_duration(tone):
    out = TimeStretch(0.5).apply(tone, SR)
    assert abs(len(out) - 2 * len(tone)) < 0.05 * len(tone)


def test_abstract_base_cannot_be_instantiated():
    with pytest.raises(TypeError):
        AudioEffect()
