"""Read-only import for a pair of processed 3D surveys on a common bin grid."""

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
import json
import math
import mmap
from pathlib import Path
from typing import Callable
import shutil

import numpy as np

from ..data.validation import inspect_segy_integrity
from ..processing.provenance import sha256_file
from .trace_matching import match_trace_key_sequences


@dataclass(frozen=True)
class SurveyInput:
    path: Path
    format: str
    label: str
    endian: str
    inline_byte: int
    crossline_byte: int
    inline_ids: tuple[int, ...]
    crossline_ids: tuple[int, ...]
    sample_interval: float | None
    sample_origin: float | None
    expected_sha256: str | None

    @classmethod
    def from_config(cls, raw, root, role, domain):
        if not isinstance(raw, dict):
            raise ValueError(f"{role} must be a survey object.")
        allowed = {"path", "format", "label", "endian", "inline_byte", "crossline_byte",
                   "inline_ids", "crossline_ids", "sample_interval", "sample_origin", "expected_sha256"}
        if raw.keys() - allowed:
            raise ValueError(f"Unknown {role} settings: {sorted(raw.keys() - allowed)}")
        path = raw.get("path")
        label = raw.get("label", role.title())
        if not isinstance(path, str) or not path.strip() or not isinstance(label, str) or not label.strip():
            raise ValueError(f"{role} requires a non-empty path and label.")
        fmt = raw.get("format", "segy")
        if fmt not in ("segy", "npy"):
            raise ValueError(f"{role} format must be segy or npy.")
        endian = raw.get("endian", "big")
        if endian not in ("big", "little"):
            raise ValueError(f"{role} endian must be big or little.")
        il_byte, xl_byte = raw.get("inline_byte", 189), raw.get("crossline_byte", 193)
        if any(type(v) is not int or not 1 <= v <= 237 for v in (il_byte, xl_byte)) or abs(il_byte - xl_byte) < 4:
            raise ValueError(f"{role} inline/crossline bytes must identify distinct 4-byte words.")

        def ids(key):
            values = raw.get(key, [])
            if (not isinstance(values, list) or any(type(v) is not int or not -(2**63) <= v < 2**63 for v in values)
                    or len(values) != len(set(values))):
                raise ValueError(f"{role} {key} must be a list of unique integer IDs.")
            return tuple(values)

        inline_ids, crossline_ids = ids("inline_ids"), ids("crossline_ids")
        interval, origin = raw.get("sample_interval"), raw.get("sample_origin")
        for value in (interval, origin):
            if value is not None and (type(value) not in (int, float) or not math.isfinite(value)):
                raise ValueError(f"{role} sample interval and origin must be finite numbers.")
        if interval is not None and interval <= 0:
            raise ValueError(f"{role} sample_interval must be positive.")
        if fmt == "npy" and (not inline_ids or not crossline_ids):
            raise ValueError(f"{role} NumPy input requires inline_ids and crossline_ids in array order.")
        if fmt == "segy" and (inline_ids or crossline_ids):
            raise ValueError(f"{role} SEG-Y input reads IDs from trace headers.")
        if (fmt == "npy" or domain == "depth") and (interval is None or origin is None):
            raise ValueError(f"{role} requires sample_interval and sample_origin for NumPy or depth inputs.")
        checksum = raw.get("expected_sha256")
        if checksum is not None and (not isinstance(checksum, str) or len(checksum) != 64 or
                                     any(c not in "0123456789abcdefABCDEF" for c in checksum)):
            raise ValueError(f"{role} expected_sha256 must be a 64-digit hexadecimal digest.")
        return cls((root / Path(path).expanduser()).resolve(), fmt, label, endian, il_byte, xl_byte,
                   inline_ids, crossline_ids, interval, origin, checksum)


@dataclass(frozen=True)
class PairConfig:
    name: str
    baseline: SurveyInput
    monitor: SurveyInput
    sample_domain: str
    units: str
    allow_zero_ids: bool
    inline_range: tuple[int, int] | None
    crossline_range: tuple[int, int] | None
    sample_range: tuple[int, int] | None

    @classmethod
    def read(cls, path):
        path = Path(path).expanduser().resolve()
        raw = json.loads(path.read_text(encoding="utf-8"))
        fields = {"name", "baseline", "monitor", "sample_domain", "units", "allow_zero_ids",
                  "inline_range", "crossline_range", "sample_range"}
        if not isinstance(raw, dict) or raw.keys() - fields:
            raise ValueError("Invalid survey pair configuration. See config/survey-pair.example.json.")
        name = raw.get("name", "Survey pair")
        domain = raw.get("sample_domain", "two_way_time")
        units = raw.get("units", "ms" if domain == "two_way_time" else "m")
        if (domain, units) not in (("two_way_time", "ms"), ("depth", "m"), ("depth", "ft")):
            raise ValueError("Use two_way_time with ms or depth with m or ft.")
        allow_zero = raw.get("allow_zero_ids", False)
        if type(allow_zero) is not bool or not isinstance(name, str) or not name.strip():
            raise ValueError("name must be text and allow_zero_ids must be Boolean.")
        baseline = SurveyInput.from_config(raw.get("baseline"), path.parent, "baseline", domain)
        monitor = SurveyInput.from_config(raw.get("monitor"), path.parent, "monitor", domain)
        if baseline.path.samefile(monitor.path):
            raise ValueError("Baseline and monitor must be separate survey files.")

        def bounds(key):
            value = raw.get(key)
            if value is None:
                return None
            if (not isinstance(value, list) or len(value) != 2 or any(type(v) is not int for v in value)
                    or value[0] >= value[1] or (key == "sample_range" and value[0] < 0)):
                raise ValueError(f"{key} must be an increasing half-open integer range [start, stop).")
            return tuple(value)

        return cls(name, baseline, monitor, domain, units, allow_zero,
                   bounds("inline_range"), bounds("crossline_range"), bounds("sample_range"))

    def file_signatures(self):
        signatures = []
        for survey in (self.baseline, self.monitor):
            info = survey.path.stat()
            signatures.append((info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns))
        return tuple(signatures)


@dataclass
class OpenSurvey:
    keys: np.ndarray
    samples: int
    interval: float
    origin: float
    trace: Callable[[int], np.ndarray]
    source: dict


def _open_survey(stack, survey, domain, hash_sources):
    if survey.format == "npy":
        data = np.load(survey.path, mmap_mode="r", allow_pickle=False)
        if isinstance(data, np.lib.npyio.NpzFile):
            data.close()
            raise ValueError(f"{survey.label}: provide an uncompressed .npy array.")
        if (data.ndim != 3 or data.dtype.kind != "f" or data.shape[2] < 1
                or data.shape[:2] != (len(survey.inline_ids), len(survey.crossline_ids))):
            raise ValueError(f"{survey.label}: expected a floating-point NPY cube (inline, crossline, sample).")
        grid = np.indices(data.shape[:2]).reshape(2, -1)
        keys = np.column_stack((np.asarray(survey.inline_ids)[grid[0]], np.asarray(survey.crossline_ids)[grid[1]]))
        source = {"format": "npy", "stored_grid_cells": len(keys)}
        if hash_sources or survey.expected_sha256:
            source["sha256"] = sha256_file(survey.path)
            if survey.expected_sha256 and source["sha256"] != survey.expected_sha256.lower():
                raise ValueError(f"{survey.label}: source SHA-256 differs from expected_sha256.")
        source["expected_sha256_verified"] = survey.expected_sha256 is not None
        return OpenSurvey(keys, data.shape[2], survey.sample_interval, survey.sample_origin,
                          lambda index: data[divmod(index, data.shape[1])], source)

    try:
        import segyio
    except ImportError as exc:
        raise RuntimeError("Install the SEG-Y dependency with pip install -e '.[seismic]'.") from exc
    integrity = inspect_segy_integrity(
        survey.path, endian=survey.endian, expected_sha256=survey.expected_sha256,
        compute_sha256=hash_sources, allow_undeclared_fixed_length=True,
    )
    # Open exports often ship without an authoritative complete trace count.
    failures = [item.explanation for item in integrity.findings
                if item.check_id != "total_trace_count" and (item.blocking or item.status == "fail")]
    if failures:
        raise ValueError(f"{survey.label}: " + " ".join(failures))
    source = integrity.metadata
    count = source["complete_trace_records"]
    samples = source["binary_samples_per_trace"]
    if source["sample_format_code"] not in {1, 2, 3, 5, 8}:
        raise ValueError(f"{survey.label}: unsupported SEG-Y sample encoding. Re-export as IEEE float32 (code 5).")
    if count == 0:
        raise ValueError(f"{survey.label}: SEG-Y contains no traces.")
    cube = stack.enter_context(segyio.open(str(survey.path), "r", ignore_geometry=True, endian=survey.endian))
    if cube.tracecount != count or len(cube.samples) != samples or int(cube.format) != source["sample_format_code"]:
        raise ValueError(f"{survey.label}: SEG-Y reader and record scan disagree about the file layout.")
    # Read configured 32-bit words directly, including vendor locations unknown to segyio.
    with survey.path.open("rb") as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as raw:
        dtype = ">i4" if survey.endian == "big" else "<i4"
        keys = np.empty((count, 2), dtype=np.int32)
        for column, byte in enumerate((survey.inline_byte, survey.crossline_byte)):
            keys[:, column] = np.ndarray(
                (count,), dtype=dtype, buffer=raw, offset=source["first_trace_offset_bytes"] + byte - 1,
                strides=(source["fixed_trace_record_bytes"],),
            )
    for field, expected in ((segyio.TraceField.TRACE_SAMPLE_COUNT, samples),
                            (segyio.TraceField.TRACE_SAMPLE_INTERVAL, source["binary_sample_interval_us"])):
        values = cube.attributes(field)[:]
        if np.any((values != 0) & (values != expected)):
            raise ValueError(f"{survey.label}: trace header byte {field} disagrees with the fixed binary sample grid.")
    if domain == "two_way_time":
        header_interval = source["binary_sample_interval_us"] / 1000
        if survey.sample_interval is not None and not math.isclose(survey.sample_interval, header_interval):
            raise ValueError(f"{survey.label}: sample_interval disagrees with the binary header.")
        delays = cube.attributes(segyio.TraceField.DelayRecordingTime)[:].astype(float)
        scalars = cube.attributes(215)[:].astype(float)
        positive, negative = scalars > 0, scalars < 0
        delays[positive] *= scalars[positive]
        delays[negative] /= -scalars[negative]
        if np.any(delays != delays[0]):
            raise ValueError(f"{survey.label}: variable recording delays need a common sample grid before import.")
        if survey.sample_origin is not None and not math.isclose(survey.sample_origin, float(delays[0])):
            raise ValueError(f"{survey.label}: sample_origin disagrees with trace recording delay.")
        interval, origin = header_interval, float(delays[0])
    else:
        interval, origin = survey.sample_interval, survey.sample_origin
    source = {**source, "format": "segy", "inline_byte": survey.inline_byte,
              "crossline_byte": survey.crossline_byte, "expected_sha256_verified": survey.expected_sha256 is not None}
    return OpenSurvey(keys, samples, interval, origin, cube.trace.__getitem__, source)


@dataclass
class SurveyPair:
    config: PairConfig
    baseline: OpenSurvey
    monitor: OpenSurvey
    inline_ids: np.ndarray
    crossline_ids: np.ndarray
    common_keys: np.ndarray
    baseline_indices: np.ndarray
    monitor_indices: np.ndarray
    offsets: tuple[int, int]
    shape: tuple[int, int, int]
    report: dict

    def read(self, *, max_memory_bytes=512 * 1024**2, scratch=None):
        """Materialize only the selected overlap, with NaNs outside useful paired coverage."""
        needed = math.prod(self.shape) * 8 + math.prod(self.shape[:2])
        if scratch is None:
            if needed > max_memory_bytes:
                raise MemoryError(f"Selected cubes need {needed / 1024**2:,.0f} MiB before plotting. "
                                  "Set inline_range, crossline_range and/or sample_range in the pair config.")
            before = np.empty(self.shape, dtype=np.float32)
            after = np.empty_like(before)
        else:
            if shutil.disk_usage(scratch).free < needed + 1024**2:
                raise OSError(f"Paired cubes need {needed / 1024**2:,.0f} MiB of scratch space.")
            before, after = (np.lib.format.open_memmap(Path(scratch) / f"{role}.npy", mode="w+",
                                                      dtype=np.float32, shape=self.shape)
                             for role in ("baseline", "monitor"))
        before.fill(np.nan)
        after.fill(np.nan)
        missing = np.ones(self.shape[:2], dtype=bool)
        rows = np.searchsorted(self.inline_ids, self.common_keys[:, 0])
        cols = np.searchsorted(self.crossline_ids, self.common_keys[:, 1])
        b0, m0 = self.offsets
        length = self.shape[2]
        for i, j, bi, mi in zip(rows, cols, self.baseline_indices, self.monitor_indices):
            b = np.asarray(self.baseline.trace(int(bi))[b0:b0 + length], dtype=np.float32)
            m = np.asarray(self.monitor.trace(int(mi))[m0:m0 + length], dtype=np.float32)
            valid = np.isfinite(b) & np.isfinite(m)
            if valid.any():
                before[i, j, :] = np.where(valid, b, np.nan)
                after[i, j, :] = np.where(valid, m, np.nan)
                missing[i, j] = False
        self.report["selected_bins_with_finite_pairs"] = int((~missing).sum())
        if missing.all():
            raise ValueError("Selected overlap contains no finite paired samples.")
        return before, after, missing


@contextmanager
def open_survey_pair(config, *, hash_sources=False):
    signatures = config.file_signatures()
    with ExitStack() as stack:
        baseline = _open_survey(stack, config.baseline, config.sample_domain, hash_sources)
        monitor = _open_survey(stack, config.monitor, config.sample_domain, hash_sources)
        for survey in (baseline, monitor):
            if survey.source["format"] == "segy" and np.any(np.all(survey.keys == 0, axis=0)):
                raise ValueError("A SEG-Y geometry word is zero throughout. Verify the inline and crossline header bytes.")
        match = match_trace_key_sequences(baseline.keys, monitor.keys, allow_zero_ids=config.allow_zero_ids)
        if not match.can_pair_common_coverage:
            reasons = " ".join(f.explanation for f in match.report.findings if f.blocking)
            raise ValueError("Cannot pair baseline and monitor trace keys. " + reasons)

        if not math.isclose(baseline.interval, monitor.interval, rel_tol=1e-9):
            raise ValueError("Sample intervals differ. Resample both surveys onto the same physical sample grid.")
        shift = (monitor.origin - baseline.origin) / baseline.interval
        offset = round(shift)
        if not math.isclose(shift, offset, rel_tol=0, abs_tol=1e-6):
            raise ValueError("Sample origins differ by a fractional sample. Align and re-export the surveys.")
        first, last = max(0, offset), min(baseline.samples, offset + monitor.samples)
        if last <= first:
            raise ValueError("Baseline and monitor have no common sample-axis coverage.")
        start, stop = config.sample_range or (0, last - first)
        if stop > last - first:
            raise ValueError(f"sample_range is outside the common axis of {last - first} samples.")

        def selected(keys):
            keep = np.ones(len(keys), dtype=bool)
            for column, bounds in enumerate((config.inline_range, config.crossline_range)):
                if bounds is not None:
                    keep &= (keys[:, column] >= bounds[0]) & (keys[:, column] < bounds[1])
            return keep

        keep = selected(match.common_keys)
        keys = match.common_keys[keep]
        if not len(keys):
            raise ValueError("Spatial selection contains no common inline/crossline keys.")
        all_keys = np.concatenate((baseline.keys[selected(baseline.keys)], monitor.keys[selected(monitor.keys)]))
        inline_ids, crossline_ids = np.unique(all_keys[:, 0]), np.unique(all_keys[:, 1])
        shape = (len(inline_ids), len(crossline_ids), stop - start)
        report = {
            "name": config.name, "shape": list(shape), "array_order": ["inline", "crossline", "sample"],
            "baseline": {**baseline.source, "label": config.baseline.label, "samples": baseline.samples,
                         "sample_origin": baseline.origin},
            "monitor": {**monitor.source, "label": config.monitor.label, "samples": monitor.samples,
                        "sample_origin": monitor.origin},
            "trace_key_coverage": match.report.metadata,
            "selected_common_bins": len(keys), "selected_grid_bins": shape[0] * shape[1],
            "selection": {"inline_range": config.inline_range, "crossline_range": config.crossline_range,
                          "sample_range": [start, stop]},
            "sample_domain": config.sample_domain, "sample_units": config.units,
            "sample_interval": baseline.interval,
            "sample_origin": baseline.origin + (first + start) * baseline.interval,
            "source_sample_start_indices": [first + start, first + start - offset],
            "physical_registration_verified": False,
        }
        yield SurveyPair(config, baseline, monitor, inline_ids, crossline_ids, keys,
                         match.common_baseline_indices[keep], match.common_monitor_indices[keep],
                         (first + start, first + start - offset), shape, report)
        if config.file_signatures() != signatures:
            raise ValueError("A source file changed while it was being read. Retry with stable, read-only inputs.")
