# gw-sonification

Python package that converts gravitational-wave detector strain data into audible WAV files, for outreach purposes. Downloads open data from GWOSC, applies signal processing, and writes audio files.

## Installation

```bash
pip install -e .                      # strain data only
pip install -e ".[waveform]"          # + pycbc for NR waveform templates
pip install -e ".[waveform,dev]"      # + pytest and ruff
```

## Running

```bash
sonify event GW150914 --all-variants
sonify batch --catalog gwtc4-all.json --output-dir ./audio --skip-existing
sonify status ./audio
```

## Package structure

- `sonification/core.py` — `Event` (strain data) and `Waveform` (NR template) classes; main processing logic
- `sonification/catalog.py` — `CatalogProvider` ABC with `GWOSCCatalog` (live API) and `JSONCatalog` (local file) implementations
- `sonification/effects.py` — `AudioEffect` ABC with `PitchShift` and `TimeStretch`; each effect produces a separate output file
- `sonification/cli.py` — Click CLI with `event`, `batch`, and `status` commands

## Output file naming

`{event_name}-{detector}-{type}[-{effect}].wav`

Examples: `GW150914-H1-sonified.wav`, `GW150914-H1-waveform-transpose.wav`

"Complete" set per event = 4 files: `sonified`, `sonified-transpose`, `waveform`, `waveform-transpose`.

## Processing pipelines

**Strain (Event):** download 36s from GWOSC → detrend + Tukey taper → whiten (4s FFT, 2s overlap) → bandpass 30–400 Hz → crop 32s centred 2s after merger → normalise → 16-bit PCM WAV.

**Waveform template:** generate via PyCBC `IMRPhenomXPHM` → extract 4s around peak → normalise → 16-bit PCM WAV.

Effects are applied after the main pipeline; each writes an additional file.

## Key conventions

- Detector preference order when not specified: H1 > L1 > V1
- `--skip-existing` checks for all expected output files before any network requests
- Batch processing catches per-event errors and continues
- `examples/gwtc-4-sonifications.py` is a usage example, not part of the package
- The Flutter app lives in a separate repo (`../sonification-app`)

## Dev

```bash
ruff check .
pytest
```
