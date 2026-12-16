# Reservoir Time Machine

Reservoir Time Machine compares two processed 3D seismic vintages in an offline HTML website. Open [index.html](src/reservoir_time_machine/web/index.html) directly in a browser to explore the synthetic demonstration.

## Open your own 4D seismic pair

```bash
python -m pip install -e '.[seismic,ml]'
cp config/survey-pair.example.json config/survey-pair.local.json
# Edit the paths and, if necessary, the trace header settings in the local JSON.
reservoir-time-machine inspect-pair config/survey-pair.local.json
reservoir-time-machine export-html config/survey-pair.local.json --output outputs/survey.rtm.html
```

Double-click the exported HTML. It contains the selected survey amplitudes and runs offline. Keep restricted survey exports in authorized storage. Use the [input guide](docs/survey-pair-input.md) for SEG-Y headers, NumPy arrays, a public Sleipner example, and full-volume batch processing.

| View | What you can inspect |
| --- | --- |
| **Comparison** | Baseline, monitor, signed difference, NRMS, and animated inline, crossline, or time/depth slices |
| **3D sections** | Three orthogonal seismic slices with a rotatable viewpoint |
| **Coverage & QC** | Finite-pair coverage, sample axis, input headers, and downloadable QC metadata |
| **Screening** | Robust amplitude flags and an optional bounded classical model result |

Trace-key matching establishes correspondence. Establish physical registration and repeatability before interpreting changes in a reservoir.

## Original competition submission

This project began with APGCE GeoHackathon 2026 Challenge 3, comparing the Angsi 1995 baseline and 2006 monitor. The original results, limitations, well workflows and decision-support scope are described in the [scientific and product acceptance document](docs/rtm-product-contract.md). The competition interface source is archived under `legacy/`. The repository contains only source and manufactured test fixtures.

## Verify

```bash
python -m pip install -e '.[test,seismic,ml]'
PYTHONPATH=src python -m pytest tests/test_survey_pair_input.py
python scripts/check_public_docs.py
```
