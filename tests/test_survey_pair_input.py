"""Public-mode import regression tests using manufactured traces only."""

import base64
import json
import re
from pathlib import Path
import struct
import subprocess
import sys

import numpy as np
import pytest

from reservoir_time_machine.data_ingest.survey_pair import PairConfig, open_survey_pair


def _config(tmp_path, baseline, monitor, **settings):
    config = tmp_path / "survey-pair.local.json"
    config.write_text(json.dumps({"name": "Independent test pair", "baseline": baseline,
                                  "monitor": monitor, **settings}))
    return config


def _write_segy(path, keys, traces, *, endian, fmt, origin, inline_byte=189, crossline_byte=193, dt=2000):
    segyio = pytest.importorskip("segyio")
    spec = segyio.spec()
    spec.samples = np.arange(len(traces[0])) * (dt / 1000)
    spec.tracecount = len(keys)
    spec.endian = endian
    spec.format = fmt
    with segyio.create(str(path), spec) as file:
        file.bin.update({segyio.BinField.Interval: dt, segyio.BinField.Samples: len(traces[0])})
        for idx, (key, trace) in enumerate(zip(keys, traces)):
            file.header[idx] = {189: int(key[0]), 193: int(key[1]), 109: origin,
                                115: len(trace), 117: dt}
            file.trace[idx] = np.asarray(trace, dtype=np.float32)
    if (inline_byte, crossline_byte) != (189, 193):
        # These words are deliberately not predefined geometry fields.
        with path.open("r+b") as stream:
            for idx, key in enumerate(keys):
                for byte, value in zip((inline_byte, crossline_byte), key):
                    stream.seek(3600 + idx * (240 + len(traces[0]) * 4) + byte - 1)
                    stream.write(struct.pack(("<" if endian == "little" else ">") + "i", value))


def test_segy_pair_pairs_reordered_traces_and_aligns_common_time_axis(tmp_path):
    _write_segy(tmp_path / "early.sgy", [(10, 20), (10, 24), (12, 20)],
                [[0, 1, 2, 3], [20, 21, 22, 23], [10, 11, 12, 13]], endian="big", fmt=1, origin=0)
    _write_segy(tmp_path / "late.sgy", [(12, 20), (10, 28), (10, 20)],
                [[12, 13, 14], [30, 31, 32], [2, 3, 4]], endian="little", fmt=5, origin=2,
                inline_byte=221, crossline_byte=225)
    path = _config(tmp_path, {"path": "early.sgy"},
                   {"path": "late.sgy", "endian": "little", "inline_byte": 221, "crossline_byte": 225})
    with open_survey_pair(PairConfig.read(path)) as pair:
        baseline, monitor, missing = pair.read()
        assert pair.report["sample_origin"] == 2
        assert pair.report["sample_interval"] == 2
        assert pair.report["trace_key_coverage"]["baseline_only_key_count"] == 1
        assert pair.report["trace_key_coverage"]["monitor_only_key_count"] == 1
        np.testing.assert_array_equal(pair.crossline_ids, [20, 24, 28])
        np.testing.assert_allclose(baseline[:, 0], [[1, 2, 3], [11, 12, 13]])
        np.testing.assert_allclose(monitor[:, 0] - baseline[:, 0], 1)
        assert missing[:, 1:].all()
        assert np.isnan(baseline[:, 1:]).all()


@pytest.mark.parametrize("failure", ["duplicate", "different interval", "partial trace"])
def test_segy_pair_rejects_incompatible_input(tmp_path, failure):
    keys = [(1, 2), (1, 3)]
    args = {"endian": "big", "fmt": 5, "origin": 0}
    _write_segy(tmp_path / "early.sgy", keys, [[1, 2], [3, 4]], **args)
    monitor = tmp_path / "late.sgy"
    _write_segy(monitor, keys[:1] * 2 if failure == "duplicate" else keys, [[1, 2], [3, 4]],
                **args, dt=4000 if failure == "different interval" else 2000)
    if failure == "partial trace":
        monitor.write_bytes(monitor.read_bytes()[:-1])
    path = _config(tmp_path, {"path": "early.sgy"}, {"path": "late.sgy"})
    pattern = {"duplicate": "Duplicate keys", "different interval": "Sample intervals differ",
               "partial trace": "within a fixed-length trace record"}[failure]
    with pytest.raises(ValueError, match=pattern), open_survey_pair(PairConfig.read(path)):
        pytest.fail("Incompatible input was accepted.")


def _numpy_pair(tmp_path):
    early = np.arange(2 * 2 * 5, dtype=np.float32).reshape(2, 2, 5)
    late = early + 3
    late[0, 0] = np.nan
    np.save(tmp_path / "early.npy", early)
    np.save(tmp_path / "late.npy", late[::-1])
    numbers = {"format": "npy", "crossline_ids": [10, 20], "sample_interval": 2, "sample_origin": 0}
    return _config(tmp_path, {**numbers, "path": "early.npy", "inline_ids": [0, 2]},
                   {**numbers, "path": "late.npy", "inline_ids": [2, 0]},
                   allow_zero_ids=True, sample_range=[1, 4])


def test_numpy_pair_cli_and_attribute_outputs(tmp_path):
    path = _numpy_pair(tmp_path)
    cli = [sys.executable, "-m", "reservoir_time_machine.cli"]
    inspection = subprocess.run([*cli, "inspect-pair", str(path)], capture_output=True, check=True, text=True)
    assert json.loads(inspection.stdout)["shape"] == [2, 2, 3]
    output = tmp_path / "attributes"
    cmd = [*cli, "pair-attributes", str(path), "--output", str(output), "--scratch-dir", str(tmp_path),
           "--window-samples", "3"]
    run = subprocess.run(cmd, capture_output=True, check=True, text=True)
    directory = Path(json.loads(run.stdout)["run_directory"])
    manifest = json.loads((directory / "manifest.json").read_text())
    details = manifest["configuration"]["source_identity_details"]
    assert details["inline_ids"] == [0, 2]
    assert details["sample_origin"] == 2
    assert len(details["baseline"]["sha256"]) == 64
    signed = np.load(directory / "signed_difference.npy")
    assert np.isnan(signed[0, 0]).all()
    np.testing.assert_allclose(signed[1], 3)
    retry = subprocess.run(cmd, capture_output=True, check=True, text=True)
    assert json.loads(retry.stdout)["cache_hit"]


def test_export_html_embeds_cube_with_safe_labels_and_screening(tmp_path):
    config = _numpy_pair(tmp_path)
    manifest = json.loads(config.read_text())
    manifest["name"] = "</script><script>bad()</script>"
    config.write_text(json.dumps(manifest))
    output = tmp_path / "independent-pair.rtm.html"
    cmd = [sys.executable, "-m", "reservoir_time_machine.cli", "export-html", str(config),
           "--output", str(output), "--screen-sample", "1"]
    result = subprocess.run(cmd, capture_output=True, check=True, text=True)
    assert json.loads(result.stdout)["shape"] == [2, 2, 3]
    page = output.read_text()
    assert manifest["name"] not in page
    payload = json.loads(re.search(
        r'<script id="survey-payload" type="application/json">(.*?)</script>', page
    ).group(1))
    assert payload["report"]["name"] == manifest["name"]
    assert payload["report"]["sample_origin"] == 2
    assert payload["report"]["selected_bins_with_finite_pairs"] == 3
    b = np.frombuffer(base64.b64decode(payload["baseline"]), dtype="<f4").reshape(2, 2, 3)
    m = np.frombuffer(base64.b64decode(payload["monitor"]), dtype="<f4").reshape(2, 2, 3)
    assert np.isnan(b[0, 0]).all()
    np.testing.assert_allclose((m - b)[1, 0], 3)
    assert payload["screening"]["sample"] == 1
    assert payload["screening"]["quality"]["eligible_cells"] == 3
    assert subprocess.run(cmd, capture_output=True).returncode != 0
