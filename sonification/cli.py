"""
Command-line interface
======================
Entry point: ``sonify``

Commands
--------
sonify event NAME       Sonify a single event (downloads data from GWOSC).
sonify batch            Batch-process events from a catalog file.
sonify status [DIR]     Report which events have complete file sets.

Examples
--------
# Single event, all standard variants, into the current directory
sonify event GW150914 --all-variants

# Single event, specific detector, custom pitch shift
sonify event GW190521_030229 --detector L1 --pitch-shift 7

# Batch from a local GWTC JSON catalog, skip already-generated files
sonify batch --catalog gwtc4-all.json --output-dir ./audio --skip-existing

# Check what's complete in a directory
sonify status ./audio
"""

from __future__ import annotations

import os
import re
import sys
from collections import defaultdict
from typing import Optional

import click

from .catalog import CatalogProvider, GWOSCCatalog, GWResultsCatalog, JSONCatalog
from .core import Event, Waveform
from .effects import AudioEffect, PitchShift


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_catalog(catalog_path: Optional[str]) -> CatalogProvider:
    if catalog_path is None or catalog_path.lower() == "gwosc":
        return GWOSCCatalog()
    if catalog_path.lower() == "gwresults":
        return GWResultsCatalog()
    if catalog_path.lower().startswith("gwresults:"):
        return GWResultsCatalog(catalogue=catalog_path.split(":", 1)[1])
    return JSONCatalog(catalog_path)


def _build_effects(pitch_shift: Optional[float], all_variants: bool) -> list[AudioEffect]:
    if all_variants:
        return [PitchShift(12.0)]
    if pitch_shift is not None:
        return [PitchShift(pitch_shift)]
    return []


def _sonify_one(
    name: str,
    *,
    catalog: CatalogProvider,
    detector: Optional[str],
    output_dir: str,
    effects: list[AudioEffect],
    skip_existing: bool,
    waveform: bool,
) -> None:
    ev = Event(name, detector=detector, catalog=catalog)
    ev.sonify(output_dir=output_dir, effects=effects, skip_existing=skip_existing)

    if waveform:
        try:
            params = catalog.get_event(name)
            wf = Waveform.from_event(params)
            wf.sonify(
                name,
                ev.detector,
                output_dir=output_dir,
                effects=effects,
                skip_existing=skip_existing,
            )
        except ImportError:
            click.echo(
                "  warning: pycbc not installed — skipping waveform template.\n"
                "  Install it with: pip install gw-sonification[waveform]",
                err=True,
            )
        except Exception as exc:
            click.echo(f"  warning: waveform generation failed: {exc}", err=True)


# ---------------------------------------------------------------------------
# CLI group
# ---------------------------------------------------------------------------

@click.group()
def cli() -> None:
    """Gravitational-wave sonification tools."""


# ---------------------------------------------------------------------------
# sonify event
# ---------------------------------------------------------------------------

@cli.command("event")
@click.argument("name")
@click.option(
    "--detector", "-d", default=None,
    help="Detector to use: H1, L1, or V1.  Auto-selected (H1 > L1 > V1) if omitted.",
)
@click.option(
    "--output-dir", "-o", default=".", show_default=True,
    help="Directory for output WAV files.",
)
@click.option(
    "--catalog", default=None, metavar="PATH|gwosc",
    help="Catalog source: path to a GWTC JSON file, 'gwosc' for the live API "
         "(default), or 'gwresults[:CATALOGUE]' to use the gwresults registry.",
)
@click.option(
    "--all-variants", is_flag=True, default=False,
    help="Generate all standard variants: base + pitch-shifted (+12 semitones).",
)
@click.option(
    "--pitch-shift", type=float, default=None, metavar="SEMITONES",
    help="Add a pitch-shifted variant.  Implies --all-variants is not needed.",
)
@click.option(
    "--no-waveform", is_flag=True, default=False,
    help="Skip generation of the waveform template audio.",
)
@click.option(
    "--skip-existing", is_flag=True, default=False,
    help="Skip files that already exist on disk.",
)
def event_cmd(
    name: str,
    detector: Optional[str],
    output_dir: str,
    catalog: Optional[str],
    all_variants: bool,
    pitch_shift: Optional[float],
    no_waveform: bool,
    skip_existing: bool,
) -> None:
    """Sonify a single gravitational-wave event.

    NAME is the GWOSC event identifier, e.g. GW150914 or GW190521_030229.
    """
    os.makedirs(output_dir, exist_ok=True)
    cat = _make_catalog(catalog)
    effects = _build_effects(pitch_shift, all_variants)

    click.echo(f"Sonifying {name}…")
    try:
        _sonify_one(
            name,
            catalog=cat,
            detector=detector,
            output_dir=output_dir,
            effects=effects,
            skip_existing=skip_existing,
            waveform=not no_waveform,
        )
    except Exception as exc:
        click.echo(f"Error: {exc}", err=True)
        sys.exit(1)


# ---------------------------------------------------------------------------
# sonify batch
# ---------------------------------------------------------------------------

@cli.command("batch")
@click.option(
    "--catalog", required=True, metavar="PATH|gwosc",
    help="Catalog source: path to a GWTC JSON file, 'gwosc', or 'gwresults[:CATALOGUE]'.",
)
@click.option(
    "--output-dir", "-o", default=".", show_default=True,
    help="Directory for output WAV files.",
)
@click.option(
    "--all-variants/--no-all-variants", default=True, show_default=True,
    help="Generate base + pitch-shifted variants for every event.",
)
@click.option(
    "--no-waveform", is_flag=True, default=False,
    help="Skip waveform template generation.",
)
@click.option(
    "--skip-existing/--no-skip-existing", default=True, show_default=True,
    help="Skip events whose output files already exist.",
)
@click.option(
    "--event", "-e", "events", multiple=True, metavar="NAME",
    help="Only process these events (repeatable).  Default: all events in catalog.",
)
def batch_cmd(
    catalog: str,
    output_dir: str,
    all_variants: bool,
    no_waveform: bool,
    skip_existing: bool,
    events: tuple[str, ...],
) -> None:
    """Batch-sonify events from a catalog.

    By default processes every event in the catalog, skipping files that
    already exist.  Use --event / -e to restrict to specific events.
    """
    os.makedirs(output_dir, exist_ok=True)
    cat = _make_catalog(catalog)
    effects = _build_effects(None, all_variants)

    all_names = cat.list_events()
    if events:
        requested = set(events)
        all_names = [n for n in all_names if n in requested]
        missing = requested - set(all_names)
        if missing:
            click.echo(f"Warning: events not found in catalog: {sorted(missing)}", err=True)

    click.echo(f"Processing {len(all_names)} events → {output_dir}")

    failed: list[tuple[str, str]] = []
    for i, name in enumerate(all_names, 1):
        click.echo(f"\n[{i}/{len(all_names)}] {name}")
        try:
            _sonify_one(
                name,
                catalog=cat,
                detector=None,
                output_dir=output_dir,
                effects=effects,
                skip_existing=skip_existing,
                waveform=not no_waveform,
            )
        except Exception as exc:
            click.echo(f"  ERROR: {exc}", err=True)
            failed.append((name, str(exc)))

    click.echo(f"\n{'─' * 50}")
    click.echo(f"Done.  {len(all_names) - len(failed)} succeeded, {len(failed)} failed.")
    if failed:
        click.echo("Failed events:")
        for name, err in failed:
            click.echo(f"  {name}: {err}")


# ---------------------------------------------------------------------------
# sonify status
# ---------------------------------------------------------------------------

_STANDARD_TYPES = {"sonified", "sonified-transpose", "waveform", "waveform-transpose"}

_FILE_RE = re.compile(
    r"^(?P<event>GW\S+?)-(?P<det>H1|L1|V1)-(?P<ftype>.+)\.wav$"
)


@cli.command("status")
@click.argument("directory", default=".", required=False)
@click.option(
    "--show-complete", is_flag=True, default=False,
    help="Also list events that have all four standard files.",
)
def status_cmd(directory: str, show_complete: bool) -> None:
    """Report which events have complete sonification file sets.

    DIRECTORY defaults to the current directory.
    """
    try:
        wav_files = [f for f in os.listdir(directory) if f.endswith(".wav")]
    except FileNotFoundError:
        click.echo(f"Directory not found: {directory}", err=True)
        sys.exit(1)

    events: dict[str, set[str]] = defaultdict(set)
    for fname in wav_files:
        m = _FILE_RE.match(fname)
        if m:
            events[m.group("event")].add(m.group("ftype"))

    complete = sorted(e for e, t in events.items() if _STANDARD_TYPES <= t)
    partial = sorted(
        (e, t) for e, t in events.items() if t and not _STANDARD_TYPES <= t
    )

    if show_complete:
        click.echo(f"Complete ({len(complete)} events):")
        for name in complete:
            click.echo(f"  {name}")
    else:
        click.echo(f"Complete: {len(complete)} events (use --show-complete to list)")

    click.echo(f"\nPartial ({len(partial)} events):")
    for name, types in partial:
        missing = sorted(_STANDARD_TYPES - types)
        click.echo(f"  {name}  missing: {', '.join(missing)}")

    click.echo(
        f"\nTotal WAV files in {directory!r}: {len(wav_files)}"
        f"  ({len(complete)} complete, {len(partial)} partial)"
    )
