import numpy as np
import pytest
from scipy.io import wavfile

from sonification.catalog import EventParameters
from sonification.core import Event, _apply_effects, _normalise, _write_wav
from sonification.effects import AudioEffect


class _Catalog:
    def __init__(self, detectors):
        self.params = EventParameters(name="GW1", gps=0.0, detectors=detectors)

    def get_event(self, name):
        return self.params

    def list_events(self):
        return [self.params.name]


class _Double(AudioEffect):
    name_suffix = "double"

    def apply(self, data, sample_rate):
        return data * 0.5


def test_normalise_scales_to_unit_peak():
    out = _normalise(np.array([0.0, 2.0, -4.0]))
    assert out.dtype == np.float32
    assert np.max(np.abs(out)) == pytest.approx(1.0)


def test_normalise_all_zero_is_safe():
    assert not np.any(_normalise(np.zeros(8)))


def test_write_wav_is_int16(tmp_path):
    path = tmp_path / "a.wav"
    _write_wav(np.sin(np.linspace(0, 10, 100)), str(path), 4096)
    rate, data = wavfile.read(path)
    assert rate == 4096
    assert data.dtype == np.int16


def test_apply_effects_names_files(tmp_path):
    base = str(tmp_path / "GW1-H1-sonified.wav")
    written = _apply_effects(np.ones(10, dtype=np.float32), 4096, base, [_Double()])
    assert written == [str(tmp_path / "GW1-H1-sonified-double.wav")]


@pytest.mark.parametrize(
    "detectors,expected",
    [(["V1", "L1"], "L1"), (["V1", "L1", "H1"], "H1"), (["K1"], "K1")],
)
def test_detector_preference(detectors, expected):
    cat = _Catalog(detectors)
    ev = Event("GW1", catalog=cat)
    ev._resolve_detector(cat.params)
    assert ev.detector == expected


def test_unavailable_detector_raises():
    cat = _Catalog(["H1"])
    ev = Event("GW1", detector="V1", catalog=cat)
    with pytest.raises(RuntimeError):
        ev._resolve_detector(cat.params)


def test_skip_existing_makes_no_network_request(tmp_path):
    for name in ("GW1-H1-sonified.wav", "GW1-H1-sonified-double.wav"):
        (tmp_path / name).write_bytes(b"")
    ev = Event("GW1", detector="H1", catalog=_Catalog(["H1"]))

    def boom(*a, **k):
        raise AssertionError("network access attempted")

    ev._fetch_data = boom
    out = ev.sonify(str(tmp_path), effects=[_Double()], skip_existing=True)
    assert len(out) == 2


def test_waveform_from_event_defers_param_lookup():
    from sonification.core import Waveform

    class Boom(EventParameters):
        @property
        def mass1(self):
            raise AssertionError("parameters read too early")

        @mass1.setter
        def mass1(self, v):
            pass

    wf = Waveform.from_event(Boom(name="GW1", gps=0.0, detectors=["H1"]))
    assert wf.params["mass1"] == 2.0  # still default; not yet resolved


def test_waveform_resolves_event_params_on_generate():
    from sonification.core import Waveform

    ep = EventParameters(name="GW1", gps=0.0, detectors=["H1"], mass1=36.0, spin1z=0.3)
    wf = Waveform.from_event(ep)
    wf._resolve_event_params()
    assert wf.params["mass1"] == 36.0
    assert wf.params["spin1z"] == 0.3
    assert wf.params["mass2"] == 3.0  # default retained
