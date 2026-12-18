"""
gw-sonification
===============
Audio sonifications of gravitational-wave events.

Quick start::

    from sonification import Event, Waveform
    from sonification.effects import PitchShift

    ev = Event("GW150914")
    ev.sonify(output_dir="./audio", effects=[PitchShift(12)])

Or via the CLI::

    sonify event GW150914 --all-variants --output-dir ./audio
"""

from .catalog import CatalogProvider, EventParameters, GWOSCCatalog, GWResultsCatalog, JSONCatalog
from .core import Event, Waveform
from .effects import AudioEffect, PitchShift, TimeStretch

__all__ = [
    "Event",
    "Waveform",
    "CatalogProvider",
    "EventParameters",
    "GWOSCCatalog",
    "JSONCatalog",
    "GWResultsCatalog",
    "AudioEffect",
    "PitchShift",
    "TimeStretch",
]
