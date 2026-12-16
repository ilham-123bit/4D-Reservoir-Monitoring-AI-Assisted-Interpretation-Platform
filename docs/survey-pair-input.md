# Bring your own 4D seismic surveys

A 4D seismic dataset consists of 3D surveys of the same area acquired at different dates. Reservoir Time Machine compares an earlier **baseline** with one later **monitor** per run. Use processed, post-stack amplitude cubes, with one seismic trace per inline/crossline bin per survey. For three or more vintages, run a separate configuration for each monitor against the same baseline.

## Connect a pair

```bash
python -m pip install -e '.[seismic,ml]'
cp config/survey-pair.example.json config/survey-pair.local.json
# Edit the local JSON and point the two paths at the extracted survey files.
reservoir-time-machine inspect-pair config/survey-pair.local.json
reservoir-time-machine export-html config/survey-pair.local.json --output outputs/my-4d-survey.rtm.html
```

Paths are absolute or relative to the JSON file. The example resolves to `data/baseline.sgy` and `data/monitor.sgy` at the repository root. Keep local configuration and survey files outside version control. Open the exported HTML in a browser. It runs offline and includes baseline and monitor amplitudes, signed difference, NRMS, animated sections, an orthogonal 3D slice view, amplitude screening, and coverage QC. The exported page contains the selected seismic amplitudes. Keep it local if the data licence restricts sharing. The repository's unpopulated [index.html](../src/reservoir_time_machine/web/index.html) opens a labelled synthetic demonstration without installing Python.

Pass `--screen-sample 50` to attach the existing classical model result for sample index 50 in the selected crop. The export includes model status and candidate coordinates when there is adequate reference support.

## SEG-Y input

| Input detail | Contract |
| --- | --- |
| Files | Extracted SEG-Y, commonly `.sgy` or `.segy`, one processed 3D amplitude cube per file |
| Byte order | `endian` is `big` by default. Set `little` separately for either file when needed. |
| Binary header | Fixed-size samples and 240-byte trace headers. Sample interval starts at file byte 3217, sample count at 3221, and sample encoding at 3225. IBM float32 (1) and IEEE float32 (5) are supported along with integer codes 2, 3 and 8. |
| Geometry | Inline starts at trace byte 189 and crossline at 193. Override `inline_byte` and `crossline_byte` independently for each file using the **1-based start positions of signed 4-byte words**. Verify nonstandard layouts against the provider's text header or documentation. |
| Trace sampling | For two-way time, the binary interval is in microseconds and converted to ms. The recording delay starts at trace byte 109, with the time scalar at byte 215 when populated. Populated trace count and interval fields at 115 and 117 must agree with the binary header. A depth export requires explicit interval and origin in metres or feet. |
| Pairing | Unique inline/crossline IDs in both surveys. File order can differ. Unmatched bins and non-finite paired samples appear as missing. Use `"allow_zero_ids": true` only for a verified zero-based survey grid. |
| Provenance | Optional `expected_sha256` per file to verify the supplier digest. Record-boundary checks alone cannot verify dataset completeness. |

Both vintages need the same sample interval and aligned sample origins. Different sample counts and origins separated by a whole number of samples are cropped to their common physical range. Regrid and cross-equalize before import if bin centres, CRS, timing, phase, polarity or amplitude scales differ. Re-export pre-stack gathers, 2D lines, variable-length traces or unsupported SEG-Y layouts as compatible 3D cubes before use. Matching IDs alone cannot establish physical registration.

## NumPy input

For exports from other formats, provide one floating-point `.npy` cube per survey in `(inline, crossline, sample)` order. Specify `format: "npy"`, `path`, `inline_ids`, `crossline_ids`, `sample_interval` and `sample_origin` on each survey. The ID lists describe the actual array order and their lengths must match the first two dimensions. Store missing data as NaN. NumPy IDs identify stored grid cells, so use the finite-pair QC metric for coverage when a cube contains NaN traces. Set top-level `sample_domain` and `units` to `two_way_time` and `ms`, or `depth` and `m` or `ft`. A SEG-Y and a normalized NumPy cube can also be paired.

## Large surveys and batch analysis

The HTML export is limited to about two million grid voxels. Choose a crop for browser exploration. Optional top-level `inline_range` and `crossline_range` are half-open ranges of header IDs. `sample_range` is a half-open index range inside the common sample axis. For example, `[0, 150]` selects the first 150 common samples. For full-volume processing, remove selection ranges and use the batch command below.

```bash
reservoir-time-machine pair-attributes config/survey-pair.local.json \
  --output outputs/my-4d-attributes --scratch-dir ./data --window-samples 9
```

The batch engine uses temporary float32 cubes on disk (about 8 bytes per grid voxel for the pair) and writes chunked 3D attributes, a completion record, source SHA-256 digests, grid IDs and sample-axis metadata. Run on Linux or another platform supporting the existing POSIX file locks.

## Public example and interpretation

[CO₂ DataShare's Sleipner 4D dataset](https://co2datashare.org/dataset/sleipner-4d-seismic-dataset) offers 1994 baseline and later monitor vintages. For a first comparison, consider `94p10` and `10p10`, both listed with 2010 processing. Read the provider's licence and check the extracted files with `inspect-pair` before running. Sleipner measures CO₂ storage response.

Geological conclusions require independent reservoir evidence. Angsi-specific well ties, development hypotheses and Gemma workflows are documented as part of the original competition submission.

[SEG-Y revision 1 specification](https://seg.org/wp-content/uploads/2025/11/seg_y_rev1.pdf)
