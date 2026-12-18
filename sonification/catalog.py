"""
Catalog providers
=================
A CatalogProvider answers two questions:
  - What events exist?
  - What are the parameters for a given event?

Implement the CatalogProvider ABC to plug in a new data source.
Built-in providers:

    GWOSCCatalog   Live queries to the GWOSC API (default).
    JSONCatalog    Reads a local JSON file in the GWTC catalog format.
    GWResultsCatalog
                   Event list and GPS times from the bundled ``gwresults``
                   registry; masses/spins are fetched lazily from posterior
                   files.  Requires ``pip install gw-sonification[gwresults]``.
"""

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class EventParameters:
    """Physical and observational parameters for a gravitational-wave event."""

    name: str
    gps: float
    detectors: list[str]
    mass1: Optional[float] = None        # source-frame, solar masses
    mass2: Optional[float] = None
    spin1z: Optional[float] = None
    spin2z: Optional[float] = None
    extra: dict = field(default_factory=dict)


class CatalogProvider(ABC):
    """Abstract base class for gravitational-wave event catalogs."""

    @abstractmethod
    def get_event(self, name: str) -> EventParameters:
        """Return parameters for a single event by name."""

    @abstractmethod
    def list_events(self) -> list[str]:
        """Return a sorted list of all known event names."""


class GWOSCCatalog(CatalogProvider):
    """
    Live catalog provider backed by the GWOSC API.

    Requires an internet connection. Event parameters available here are
    limited to GPS time and detector list; mass/spin parameters are only
    available through a richer source such as JSONCatalog.
    """

    def get_event(self, name: str) -> EventParameters:
        from gwosc.datasets import event_detectors, event_gps

        return EventParameters(
            name=name,
            gps=float(event_gps(name)),
            detectors=list(event_detectors(name)),
        )

    def list_events(self) -> list[str]:
        from gwosc import datasets

        return sorted(datasets.find_datasets(type="event"))


class JSONCatalog(CatalogProvider):
    """
    Catalog provider that reads a local JSON file.

    Supports the GWTC JSON format produced by the LVK, where the top-level
    structure is either a list of event objects or a dict keyed by event name.
    Each entry may have a ``properties`` sub-dict containing median posteriors.

    Example usage::

        cat = JSONCatalog("gwtc4-all.json")
        params = cat.get_event("GW150914")
    """

    def __init__(self, path: str | Path) -> None:
        with open(path) as fh:
            data = json.load(fh)

        # Normalise to a dict keyed by event name
        if isinstance(data, list):
            self._events: dict = {e["name"]: e for e in data}
        else:
            self._events = data

    def get_event(self, name: str) -> EventParameters:
        if name not in self._events:
            raise KeyError(f"Event {name!r} not found in catalog")

        entry = self._events[name]
        props = entry.get("properties", entry)

        def median(key: str) -> Optional[float]:
            val = props.get(key)
            if val is None:
                return None
            if isinstance(val, (int, float)):
                return float(val)
            return val.get("median")

        return EventParameters(
            name=name,
            gps=float(entry.get("gps") or props.get("gps") or 0),
            detectors=list(entry.get("detectors", [])),
            mass1=median("mass_1_source"),
            mass2=median("mass_2_source"),
            spin1z=median("spin_1z"),
            spin2z=median("spin_2z"),
            extra={k: v for k, v in props.items() if k not in
                   {"mass_1_source", "mass_2_source", "spin_1z", "spin_2z"}},
        )

    def list_events(self) -> list[str]:
        return sorted(self._events.keys())


class _LazyEventParameters(EventParameters):
    """
    EventParameters whose mass/spin fields are computed on first access.

    ``loader`` is a zero-argument callable returning a dict with any of the
    keys ``mass1``, ``mass2``, ``spin1z``, ``spin2z``.  It is called at most
    once, and only if one of those attributes is actually read — so code paths
    that never need them (e.g. ``--skip-existing``) trigger no downloads.
    """

    _LAZY = ("mass1", "mass2", "spin1z", "spin2z")

    def __init__(self, name, gps, detectors, loader) -> None:
        self._loader = loader
        self._lazy_values: Optional[dict] = None
        super().__init__(name=name, gps=gps, detectors=detectors)

    def _values(self) -> dict:
        if self._lazy_values is None:
            self._lazy_values = dict(self._loader())
        return self._lazy_values


def _lazy_property(key: str) -> property:
    def getter(self):
        return self._values().get(key)

    def setter(self, value):  # assigned None by the dataclass __init__; ignore
        pass

    return property(getter, setter)


for _key in _LazyEventParameters._LAZY:
    setattr(_LazyEventParameters, _key, _lazy_property(_key))


_FULL_NAME_RE = re.compile(r"^(?P<short>GW\d{6})_\d{6}$")


class GWResultsCatalog(CatalogProvider):
    """
    Catalog provider backed by the `gwresults <https://pypi.org/project/gwresults/>`_
    package.

    * ``list_events()`` and GPS times come from gwresults' bundled event
      registry, so listing works offline.
    * Detectors come from the GWOSC API.
    * Source-frame masses and aligned spins (posterior medians) are *lazy*:
      the posterior file is only downloaded (and cached by gwresults) when
      those values are first read, i.e. when a waveform is actually generated.

    Event names follow GWOSC convention: the short date-only form
    (``GW150914``) where it is unambiguous, otherwise the full form
    (``GW190521_030229``).  Either form is accepted by :meth:`get_event`.

    Parameters
    ----------
    catalogue:
        Restrict :meth:`list_events` to one catalogue, e.g. ``"GWTC-4.1"``.
    """

    def __init__(self, catalogue: Optional[str] = None) -> None:
        self.catalogue = catalogue

    @staticmethod
    def _registry():
        try:
            from gwresults import registry
        except ImportError as exc:
            raise ImportError(
                "gwresults is required for GWResultsCatalog. "
                "Install it with: pip install gw-sonification[gwresults]"
            ) from exc
        return registry

    def _public_name(self, full: str, all_names: list[str]) -> str:
        m = _FULL_NAME_RE.match(full)
        if not m:
            return full
        short = m.group("short")
        n_same_date = sum(1 for n in all_names if n.startswith(f"{short}_"))
        return short if n_same_date == 1 else full

    def list_events(self) -> list[str]:
        registry = self._registry()
        everything = registry.list_events()
        selected = registry.list_events(self.catalogue) if self.catalogue else everything
        return sorted({self._public_name(n, everything) for n in selected})

    def get_event(self, name: str) -> EventParameters:
        from gwosc.datasets import event_detectors

        registry = self._registry()
        try:
            entry = registry.lookup(name)
        except KeyError as exc:  # RegistryError subclasses KeyError
            raise KeyError(f"Event {name!r} not found in gwresults registry") from exc

        return _LazyEventParameters(
            name=name,
            gps=float(entry["gps_time"]),
            detectors=list(event_detectors(name)),
            loader=lambda: self._load_posterior_medians(name),
        )

    @staticmethod
    def _load_posterior_medians(name: str) -> dict:
        import numpy as np
        from gwresults import io, posterior

        path = posterior.get(name)
        analyses = io.list_analyses(path)
        # Prefer the mixed-waveform analysis if the file has one.
        analysis = next((a for a in analyses if "mixed" in a.lower()), None)

        fields = {
            "mass1": "mass_1_source",
            "mass2": "mass_2_source",
            "spin1z": "spin_1z",
            "spin2z": "spin_2z",
        }
        out: dict = {}
        with io.open_posterior_samples(path, analysis) as samples:
            available = samples.dtype.names or ()
            for key, column in fields.items():
                if column in available:
                    out[key] = float(np.median(samples[column][:]))
        return out
