import json
import sys
import types

import pytest

from sonification.catalog import GWResultsCatalog, JSONCatalog


@pytest.fixture
def catalog_file(tmp_path):
    data = {
        "GW150914": {
            "gps": 1126259462.4,
            "detectors": ["H1", "L1"],
            "properties": {
                "mass_1_source": {"median": 35.6},
                "mass_2_source": {"median": 30.6},
                "spin_1z": 0.1,
            },
        },
        "GW170817": {"gps": 1187008882.4, "detectors": ["H1", "L1", "V1"]},
    }
    path = tmp_path / "cat.json"
    path.write_text(json.dumps(data))
    return path


def test_list_events_sorted(catalog_file):
    assert JSONCatalog(catalog_file).list_events() == ["GW150914", "GW170817"]


def test_get_event_parameters(catalog_file):
    p = JSONCatalog(catalog_file).get_event("GW150914")
    assert p.gps == pytest.approx(1126259462.4)
    assert p.detectors == ["H1", "L1"]
    assert p.mass1 == 35.6
    assert p.mass2 == 30.6
    assert p.spin1z == 0.1
    assert p.spin2z is None


def test_list_format(tmp_path):
    path = tmp_path / "list.json"
    path.write_text(json.dumps([{"name": "GW1", "gps": 1.0, "detectors": ["L1"]}]))
    assert JSONCatalog(path).get_event("GW1").detectors == ["L1"]


def test_unknown_event(catalog_file):
    with pytest.raises(KeyError):
        JSONCatalog(catalog_file).get_event("GW000000")


# --- GWResultsCatalog ------------------------------------------------------


@pytest.fixture
def fake_gwresults(monkeypatch):
    entries = {
        "GW150914_095045": {"gps_time": 1126259462.0, "catalogue": "GWTC-2.1"},
        "GW190521_030229": {"gps_time": 1242442967.4, "catalogue": "GWTC-2.1"},
        "GW190521_074359": {"gps_time": 1242459857.5, "catalogue": "GWTC-2.1"},
        "GW230529_181500": {"gps_time": 1369419318.7, "catalogue": "GWTC-4.1"},
    }

    class RegistryError(KeyError):
        pass

    def lookup(name):
        for full, e in entries.items():
            if name == full or full.startswith(name + "_"):
                return e
        raise RegistryError(name)

    def list_events(catalogue=None):
        return sorted(n for n, e in entries.items() if catalogue in (None, e["catalogue"]))

    registry = types.SimpleNamespace(lookup=lookup, list_events=list_events)
    calls = {"get": 0}

    def get(name):
        calls["get"] += 1
        return "/fake/path.h5"

    class _Samples(dict):
        dtype = types.SimpleNamespace(names=("mass_1_source", "mass_2_source", "spin_1z"))

    import contextlib

    @contextlib.contextmanager
    def open_posterior_samples(path, analysis=None):
        import numpy as np

        yield _Samples(
            mass_1_source=np.array([30.0, 36.0, 40.0]),
            mass_2_source=np.array([20.0, 29.0, 31.0]),
            spin_1z=np.array([0.1, 0.2, 0.9]),
        )

    pkg = types.ModuleType("gwresults")
    pkg.registry = registry
    pkg.posterior = types.SimpleNamespace(get=get)
    pkg.io = types.SimpleNamespace(
        list_analyses=lambda p: ["C01:IMRPhenomXPHM", "C01:Mixed"],
        open_posterior_samples=open_posterior_samples,
    )
    monkeypatch.setitem(sys.modules, "gwresults", pkg)
    monkeypatch.setitem(sys.modules, "gwresults.registry", registry)
    monkeypatch.setitem(sys.modules, "gwresults.posterior", pkg.posterior)
    monkeypatch.setitem(sys.modules, "gwresults.io", pkg.io)

    gwosc_datasets = types.ModuleType("gwosc.datasets")
    gwosc_datasets.event_detectors = lambda name: ["H1", "L1"]
    monkeypatch.setitem(sys.modules, "gwosc", types.ModuleType("gwosc"))
    monkeypatch.setitem(sys.modules, "gwosc.datasets", gwosc_datasets)
    return calls


def test_gwresults_event_names_follow_gwosc_convention(fake_gwresults):
    names = GWResultsCatalog().list_events()
    # unique date -> short; ambiguous date -> full
    assert names == ["GW150914", "GW190521_030229", "GW190521_074359", "GW230529"]


def test_gwresults_catalogue_filter(fake_gwresults):
    assert GWResultsCatalog("GWTC-4.1").list_events() == ["GW230529"]


def test_gwresults_params_are_lazy(fake_gwresults):
    p = GWResultsCatalog().get_event("GW150914")
    assert p.gps == pytest.approx(1126259462.0)
    assert p.detectors == ["H1", "L1"]
    assert fake_gwresults["get"] == 0  # nothing downloaded yet

    assert p.mass1 == 36.0
    assert p.mass2 == 29.0
    assert p.spin1z == 0.2
    assert p.spin2z is None  # column absent from file
    assert fake_gwresults["get"] == 1  # loaded once


def test_gwresults_unknown_event(fake_gwresults):
    with pytest.raises(KeyError):
        GWResultsCatalog().get_event("GW000000")
