"""
Core sonification classes
=========================
Event
    Downloads open GW strain data from GWOSC, whitens and bandpasses it,
    then writes one or more WAV files.

Waveform
    Generates a numerical-relativity template waveform via PyCBC and writes
    one or more WAV files.

Both classes accept a list of AudioEffect objects.  The base (unmodified)
audio is always written first, then each effect produces an additional file
with its ``name_suffix`` appended.

Output filenames follow the convention::

    {event_name}-{detector}-sonified[{-suffix}].wav
    {event_name}-{detector}-waveform[{-suffix}].wav
"""

from __future__ import annotations

import os
from typing import Optional

import numpy as np
from scipy.io import wavfile

from .catalog import CatalogProvider, EventParameters, GWOSCCatalog
from .effects import AudioEffect


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _normalise(data: np.ndarray) -> np.ndarray:
    """Return float32 array scaled to [-1, 1]."""
    data = np.asarray(data, dtype=np.float32)
    maxabs = float(np.max(np.abs(data)))
    if maxabs > 0 and np.isfinite(maxabs):
        data = data / maxabs
    return data


def _write_wav(data: np.ndarray, path: str, sample_rate: int) -> None:
    """Normalise, convert to int16, write WAV, print confirmation."""
    pcm = np.int16(np.clip(_normalise(data), -1.0, 1.0) * 32767)
    wavfile.write(path, sample_rate, pcm)
    print(f"  wrote {path}")


def _apply_effects(
    data: np.ndarray,
    sample_rate: int,
    base_path: str,
    effects: list[AudioEffect],
) -> list[str]:
    """Apply each effect and write its output file.  Returns list of paths."""
    written = []
    for effect in effects:
        stem, ext = os.path.splitext(base_path)
        path = f"{stem}-{effect.name_suffix}{ext}"
        effected = effect.apply(data, sample_rate)
        _write_wav(effected, path, sample_rate)
        written.append(path)
    return written


# ---------------------------------------------------------------------------
# Event
# ---------------------------------------------------------------------------

class Event:
    """
    Sonification of a gravitational-wave event from open detector strain data.

    Parameters
    ----------
    name:
        GWOSC event name, e.g. ``"GW150914"`` or ``"GW190521_030229"``.
    detector:
        Detector to use (``"H1"``, ``"L1"``, or ``"V1"``).  If ``None`` the
        best available detector is chosen automatically (preference: H1 > L1 > V1).
    catalog:
        A :class:`~sonification.catalog.CatalogProvider` used to look up the
        event GPS time and available detectors.  Defaults to
        :class:`~sonification.catalog.GWOSCCatalog`.
    """

    def __init__(
        self,
        name: str,
        detector: Optional[str] = None,
        catalog: Optional[CatalogProvider] = None,
    ) -> None:
        self.name = name
        self.detector = detector
        self.catalog: CatalogProvider = catalog or GWOSCCatalog()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _resolve_detector(self, params: EventParameters) -> None:
        """Set self.detector from catalog data if not already specified."""
        if self.detector is not None:
            if self.detector not in params.detectors:
                raise RuntimeError(
                    f"Detector {self.detector!r} not available for {self.name}. "
                    f"Available: {params.detectors}"
                )
            return

        for preferred in ("H1", "L1", "V1"):
            if preferred in params.detectors:
                self.detector = preferred
                return

        if params.detectors:
            self.detector = params.detectors[0]
            return

        raise RuntimeError(f"No detectors found for {self.name}")

    def _fetch_data(self, duration: int, sample_rate: int):
        """Download raw strain data.  Returns a gwpy TimeSeries."""
        from gwpy.timeseries import TimeSeries

        params = self.catalog.get_event(self.name)
        self._resolve_detector(params)
        self._t0 = params.gps

        return TimeSeries.fetch_open_data(
            self.detector,
            self._t0 - duration / 2,
            self._t0 + duration / 2,
            sample_rate=sample_rate,
            cache=True,
        )

    def _process(
        self,
        raw,
        *,
        band_low: float,
        band_high: float,
        fftlength: float,
        overlap: float,
        duration: int,
    ):
        """Detrend, taper, whiten, bandpass, crop.  Returns a gwpy TimeSeries."""
        tapered = raw.detrend().taper()
        white = tapered.whiten(fftlength=fftlength, overlap=overlap)
        bp = white.bandpass(band_low, band_high)
        return bp.crop(self._t0 - (duration - 2), self._t0 + 2)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def sonify(
        self,
        output_dir: str = ".",
        effects: Optional[list[AudioEffect]] = None,
        *,
        duration: int = 32,
        band_low: float = 30.0,
        band_high: float = 400.0,
        fftlength: float = 4.0,
        overlap: float = 2.0,
        sample_rate: int = 4096,
        skip_existing: bool = False,
    ) -> list[str]:
        """
        Download, process, and write audio for this event.

        A base WAV file is always written.  For each entry in *effects* an
        additional file is written with the effect's ``name_suffix`` appended.

        Parameters
        ----------
        output_dir:
            Directory in which to write WAV files.
        effects:
            List of :class:`~sonification.effects.AudioEffect` instances to
            apply.  Each produces an extra output file.
        duration:
            Duration of output audio in seconds.
        band_low / band_high:
            Bandpass filter edges in Hz.
        fftlength / overlap:
            FFT window and overlap for the whitening step, in seconds.
        sample_rate:
            Audio sample rate in Hz.
        skip_existing:
            If ``True``, skip generation when all expected output files already
            exist on disk.

        Returns
        -------
        list[str]
            Paths of files written (or skipped).
        """
        effects = effects or []
        os.makedirs(output_dir, exist_ok=True)

        # We need to know the detector to build the filename.  Resolve it
        # before fetching data so skip_existing works without a network call.
        if self.detector is None:
            params = self.catalog.get_event(self.name)
            self._resolve_detector(params)

        base = os.path.join(output_dir, f"{self.name}-{self.detector}-sonified.wav")
        expected = [base] + [
            f"{os.path.splitext(base)[0]}-{e.name_suffix}.wav" for e in effects
        ]
        if skip_existing and all(os.path.exists(p) for p in expected):
            print(f"  skipping {self.name} (all files present)")
            return expected

        raw = self._fetch_data(duration + 4, sample_rate)
        processed = self._process(
            raw,
            band_low=band_low,
            band_high=band_high,
            fftlength=fftlength,
            overlap=overlap,
            duration=duration,
        )

        # Recompute base now detector is definitely set
        base = os.path.join(output_dir, f"{self.name}-{self.detector}-sonified.wav")
        data = _normalise(processed.value)

        _write_wav(data, base, sample_rate)
        written = [base] + _apply_effects(data, sample_rate, base, effects)
        return written


# ---------------------------------------------------------------------------
# Waveform
# ---------------------------------------------------------------------------

_WAVEFORM_DEFAULTS: dict = {
    "approximant": "IMRPhenomXPHM",
    "mass1": 2.0,
    "mass2": 3.0,
    "spin1z": 0.0,
    "spin2z": 0.0,
    "inclination": 0.0,
    "coa_phase": 0.0,
    "distance": 400.0,
    "f_lower": 20.0,
}


class Waveform:
    """
    Sonification of a gravitational-wave template waveform via PyCBC.

    Parameters
    ----------
    params:
        Physical parameters that override the defaults.  Recognised keys:
        ``approximant``, ``mass1``, ``mass2``, ``spin1z``, ``spin2z``,
        ``inclination``, ``coa_phase``, ``distance``, ``f_lower``.
    band_low:
        If provided, ``f_lower`` is set to ``max(20, band_low)``.

    Requires the optional ``pycbc`` dependency (``pip install gw-sonification[waveform]``).
    """

    def __init__(
        self,
        params: dict,
        band_low: Optional[float] = None,
    ) -> None:
        self.params = dict(_WAVEFORM_DEFAULTS)
        if band_low is not None:
            self.params["f_lower"] = max(20.0, float(band_low))
        self.params.update(params)

    @classmethod
    def from_event(
        cls,
        event_params: EventParameters,
        **kwargs,
    ) -> "Waveform":
        """
        Construct a Waveform from a catalog :class:`~sonification.catalog.EventParameters`.

        Any extra keyword arguments are forwarded to the constructor.
        """
        wf = cls({}, **kwargs)
        # Resolved lazily in _generate(), so catalogs with expensive
        # parameter lookups are not queried when output is skipped.
        wf._event_params = event_params
        return wf

    def _resolve_event_params(self) -> None:
        ep = getattr(self, "_event_params", None)
        if ep is None:
            return
        self._event_params = None
        for key in ("mass1", "mass2", "spin1z", "spin2z"):
            value = getattr(ep, key)
            if value is not None:
                self.params[key] = value

    def _generate(self, sample_rate: int = 4096) -> tuple[np.ndarray, int]:
        """Generate the time-domain plus-polarisation waveform."""
        self._resolve_event_params()
        try:
            from pycbc import waveform as pcw
        except ImportError as exc:
            raise ImportError(
                "pycbc is required for waveform generation. "
                "Install it with: pip install gw-sonification[waveform]"
            ) from exc

        hp, _ = pcw.get_td_waveform(
            approximant=self.params["approximant"],
            mass1=self.params["mass1"],
            mass2=self.params["mass2"],
            spin1z=self.params["spin1z"],
            spin2z=self.params["spin2z"],
            inclination=self.params["inclination"],
            coa_phase=self.params["coa_phase"],
            distance=self.params["distance"],
            delta_t=1.0 / sample_rate,
            f_lower=self.params["f_lower"],
        )
        return np.array(hp, dtype=np.float32), int(1.0 / float(hp.delta_t))

    def sonify(
        self,
        event_name: str,
        detector: str,
        output_dir: str = ".",
        effects: Optional[list[AudioEffect]] = None,
        *,
        duration: int = 4,
        sample_rate: int = 4096,
        skip_existing: bool = False,
    ) -> list[str]:
        """
        Generate and write a waveform template audio file.

        Parameters
        ----------
        event_name:
            Used to construct the output filename.
        detector:
            Used to construct the output filename.
        output_dir:
            Directory in which to write WAV files.
        effects:
            Audio effects to apply (each produces an extra file).
        duration:
            Length of audio to extract around the merger, in seconds.
        sample_rate:
            Audio sample rate in Hz.
        skip_existing:
            Skip if all expected output files already exist.

        Returns
        -------
        list[str]
            Paths of files written (or skipped).
        """
        effects = effects or []
        os.makedirs(output_dir, exist_ok=True)

        base = os.path.join(output_dir, f"{event_name}-{detector}-waveform.wav")
        expected = [base] + [
            f"{os.path.splitext(base)[0]}-{e.name_suffix}.wav" for e in effects
        ]
        if skip_existing and all(os.path.exists(p) for p in expected):
            print(f"  skipping {event_name} waveform (all files present)")
            return expected

        hp, sr = self._generate(sample_rate)

        # Extract a window around the merger
        merger = int(np.argmax(np.abs(hp)))
        target_len = duration * sample_rate
        end = merger + 2 * sample_rate
        start = max(0, end - target_len)
        data = _normalise(hp[start:end])

        _write_wav(data, base, sample_rate)
        written = [base] + _apply_effects(data, sample_rate, base, effects)
        return written
