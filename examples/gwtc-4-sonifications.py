"""
GWTC-4 batch sonification script
=================================
Generates all four standard audio variants for every event in a local GWTC-4
catalog JSON file:

    {event}-{detector}-sonified.wav
    {event}-{detector}-sonified-transpose.wav
    {event}-{detector}-waveform.wav
    {event}-{detector}-waveform-transpose.wav

Usage
-----
    python gwtc-4-sonifications.py [--catalog PATH] [--output-dir DIR] [--skip-existing]

Or equivalently via the CLI entry-point installed with the package:

    sonify batch --catalog gwtc4-all.json --output-dir . --all-variants --skip-existing
"""

import argparse
import sys

from sonification import Event, Waveform
from sonification.catalog import JSONCatalog, GWOSCCatalog
from sonification.effects import PitchShift

CATALOG_DEFAULT = "/home/daniel/repositories/personal/catalog-plotter/gwtc4-all.json"
OUTPUT_DEFAULT = "."


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--catalog", default=CATALOG_DEFAULT, help="Path to GWTC catalog JSON (default: %(default)s)")
    parser.add_argument("--output-dir", default=OUTPUT_DEFAULT, help="Output directory (default: %(default)s)")
    parser.add_argument("--skip-existing", action="store_true", default=True, help="Skip events whose files already exist")
    parser.add_argument("--gwosc", action="store_true", help="Use live GWOSC catalog instead of a local JSON file")
    args = parser.parse_args()

    catalog = GWOSCCatalog() if args.gwosc else JSONCatalog(args.catalog)
    effects = [PitchShift(12.0)]
    events = catalog.list_events()
    print(f"Got {len(events)} events from catalog")

    failed = []
    for i, name in enumerate(events, 1):
        print(f"\n[{i}/{len(events)}] {name}")
        try:
            ev = Event(name, catalog=catalog)
            ev.sonify(
                output_dir=args.output_dir,
                effects=effects,
                skip_existing=args.skip_existing,
            )

            event_params = catalog.get_event(name)
            wf = Waveform.from_event(event_params)
            wf.sonify(
                name,
                ev.detector,
                output_dir=args.output_dir,
                effects=effects,
                skip_existing=args.skip_existing,
            )
        except Exception as exc:
            print(f"  ERROR: {exc}", file=sys.stderr)
            failed.append((name, str(exc)))

    print(f"\nDone. {len(events) - len(failed)} succeeded, {len(failed)} failed.")
    if failed:
        print("Failed:")
        for name, err in failed:
            print(f"  {name}: {err}")


if __name__ == "__main__":
    main()
