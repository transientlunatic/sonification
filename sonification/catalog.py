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
"""

from __future__ import annotations

import json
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
