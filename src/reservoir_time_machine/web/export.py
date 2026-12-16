"""Package an authorized survey crop with the standalone HTML viewer."""

import base64
from importlib.resources import files
import json
from pathlib import Path

import numpy as np

from ..data_ingest.survey_pair import open_survey_pair

MAX_PAIRED_BYTES = 16 * 1024**2
PAYLOAD_MARKER = '<script id="survey-payload" type="application/json">null</script>'


def _encode(values, dtype):
    return base64.b64encode(np.asarray(values, dtype=dtype, order="C").tobytes()).decode("ascii")


def export_html(config, output, *, screen_sample=None):
    """Write one local HTML file with paired amplitudes and optional classical screening."""
    with open_survey_pair(config) as pair:
        try:
            baseline, monitor, missing = pair.read(max_memory_bytes=MAX_PAIRED_BYTES)
        except MemoryError as exc:
            raise MemoryError(
                "The browser export is limited to about two million grid voxels. "
                "Crop the survey with inline_range, crossline_range or sample_range. "
                "Use pair-attributes for the full volume."
            ) from exc
    report = {**pair.report}
    for role in ("baseline", "monitor"):
        report[role] = {key: value for key, value in report[role].items() if key != "path"}
    payload = {
        "version": 1, "synthetic": False, "report": report,
        "inlineIds": pair.inline_ids.tolist(), "crosslineIds": pair.crossline_ids.tolist(),
        "baseline": _encode(baseline, "<f4"), "monitor": _encode(monitor, "<f4"),
        "missing": _encode(missing, "u1"),
    }
    if screen_sample is not None:
        from ..analysis.preliminary import PreliminaryConfig, run_preliminary

        ni, nx, ns = baseline.shape
        if not 0 <= screen_sample < ns:
            raise ValueError(f"screen-sample must be in [0, {ns - 1}] for this crop.")
        i0, x0 = max(0, (ni - 128) // 2), max(0, (nx - 128) // 2)
        bounds = (i0, min(i0 + 128, ni), x0, min(x0 + 128, nx))
        window = min(9, ns)
        result = run_preliminary(
            baseline, monitor, missing, dataset_id=config.name, sample=screen_sample,
            bounds=bounds, config=PreliminaryConfig(window=window),
        )
        payload["screening"] = {
            "sample": screen_sample, "window": window, "bounds": bounds,
            "quality": result["quality"], "modelStatus": result["model_status"],
            "components": result["findings"], "runId": result["run_id"],
            "labels": _encode(result["labels"], "<i4"), "valid": _encode(result["valid"], "u1"),
        }

    template = files("reservoir_time_machine.web").joinpath("index.html").read_text(encoding="utf-8")
    if template.count(PAYLOAD_MARKER) != 1:
        raise RuntimeError("The HTML viewer has an invalid survey payload marker.")
    data = json.dumps(payload, allow_nan=False, separators=(",", ":"))
    # A survey label is input text and must not terminate a script data block.
    data = data.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    page = template.replace(PAYLOAD_MARKER, PAYLOAD_MARKER.replace(">null<", ">" + data + "<"))
    path = Path(output).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(page)
    return {"output": str(path), "shape": report["shape"], "paired_bins": report["selected_bins_with_finite_pairs"]}
