"""Dataset-neutral seismic pairing and screening dashboard."""

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from ..analysis.preliminary import PreliminaryConfig, run_preliminary
from ..attributes.difference import calculate_sample_attributes
from ..data_ingest.survey_pair import PairConfig, open_survey_pair


@st.cache_resource(max_entries=1, show_spinner="Reading the selected baseline and monitor traces…")
def _load(config, signatures):
    with open_survey_pair(config) as pair:
        baseline, monitor, missing = pair.read()
    if config.file_signatures() != signatures:
        raise ValueError("A source file changed after the request started. Reload the survey pair.")
    return baseline, monitor, missing, pair.inline_ids, pair.crossline_ids, pair.report


def _limit(*planes):
    values = np.concatenate([np.abs(plane[np.isfinite(plane)]) for plane in planes])
    return max(float(np.percentile(values, 99)) if values.size else 0, 1e-12)


def _heatmap(values, x, y, title, x_label, y_label, limits, *, color="RdBu", reverse_y=False):
    figure = go.Figure(go.Heatmap(z=values, x=x, y=y, colorscale=color, zmin=limits[0],
                                 zmax=limits[1], connectgaps=False, hoverongaps=False))
    figure.update_layout(title=title, xaxis_title=x_label, yaxis_title=y_label, height=410)
    if reverse_y:
        figure.update_yaxes(autorange="reversed")
    st.plotly_chart(figure, width="stretch")


def _pick(label, values):
    if len(values) == 1:
        st.caption(f"{label} {values[0]}")
        return 0
    return st.slider(label, min_value=0, max_value=len(values) - 1, value=len(values) // 2)



def _render_screening(config, baseline, monitor, missing, ils, xls, sample, window):
    with st.expander("Screen for unusual change"):
        ci = _pick("Screening centre inline index", ils) if len(ils) > 128 else len(ils) // 2
        cx = _pick("Screening centre crossline index", xls) if len(xls) > 128 else len(xls) // 2
        i0 = max(0, min(ci - 64, len(ils) - 128))
        x0 = max(0, min(cx - 64, len(xls) - 128))
        i1, x1 = min(i0 + 128, len(ils)), min(x0 + 128, len(xls))
        st.caption(f"Inline IDs {ils[i0]} to {ils[i1 - 1]} · Crossline IDs {xls[x0]} to {xls[x1 - 1]}")
        if not st.button("Run anomaly screening"):
            return
        with st.spinner("Fitting exploratory models to this survey tile…"):
            result = run_preliminary(
                baseline, monitor, missing, dataset_id=config.name, sample=sample,
                bounds=(i0, i1, x0, x1), config=PreliminaryConfig(window=window),
            )
        labels = result["labels"]
        candidate = np.where(result["valid"], (labels > 0).astype(float), np.nan)
        _heatmap(candidate, xls[x0:x1], ils[i0:i1],
                 f"Screened regions ({len(result['findings'])})", "Crossline ID", "Inline ID", (0, 1),
                 color="Viridis")
        st.caption("The screen combines robust amplitude statistics and available classical models. "
                   "Flags indicate unusual seismic response within this tile. Check processing and "
                   "repeatability before attributing the response to reservoir change.")
        methods = {"mahalanobis": "Mahalanobis distance", "pca": "PCA reconstruction",
                   "isolation_forest": "Isolation forest", "gmm": "Gaussian mixture"}
        st.dataframe([
            {"Method": label, "Status": result["model_status"][key]["status"],
             "Details": result["model_status"][key].get("reason", "")}
            for key, label in methods.items()
        ], hide_index=True)

def render_survey_pair(config_path):
    st.title("Reservoir Time Machine")
    try:
        config = PairConfig.read(config_path)
        baseline, monitor, missing, ils, xls, report = _load(config, config.file_signatures())
    except (ValueError, RuntimeError, OSError, MemoryError, OverflowError) as exc:
        st.error(f"Survey pair could not be loaded. {exc}")
        return
    st.subheader(config.name)
    st.warning("Pairing uses common inline/crossline IDs. Verify bin centres, CRS, datum, and "
               "phase, polarity and amplitude repeatability before interpreting reservoir change.")
    coverage = report["trace_key_coverage"]
    cards = st.columns(4)
    cards[0].metric("Common source bins", f"{coverage['shared_trace_count']:,}")
    cards[1].metric("Baseline-only source bins", f"{coverage['baseline_only_key_count']:,}")
    cards[2].metric("Monitor-only source bins", f"{coverage['monitor_only_key_count']:,}")
    cards[3].metric("Selected bins with paired samples", f"{report['selected_bins_with_finite_pairs']:,}")
    maps, qc = st.tabs(("Seismic comparison", "Input & coverage QC"))
    times = report["sample_origin"] + np.arange(baseline.shape[2]) * report["sample_interval"]
    domain = "Two-way time" if config.sample_domain == "two_way_time" else "Depth"
    sample_label = f"{domain} ({config.units})"
    # Each plotted bin is an actual sample. Downsampling never averages across gaps.
    i_step, x_step, t_step = (max(1, (n + 359) // 360) for n in baseline.shape)
    with maps:
        orientation = st.radio("View", (f"{domain} slice", "Inline section", "Crossline section"), horizontal=True)
        nrms = None
        if orientation == "Inline section":
            index = _pick("Inline index", ils)
            st.caption(f"Inline ID {ils[index]}")
            before = baseline[index, ::x_step, ::t_step].T
            after = monitor[index, ::x_step, ::t_step].T
            x, y, x_label, y_label = xls[::x_step], times[::t_step], "Crossline ID", sample_label
        elif orientation == "Crossline section":
            index = _pick("Crossline index", xls)
            st.caption(f"Crossline ID {xls[index]}")
            before = baseline[::i_step, index, ::t_step].T
            after = monitor[::i_step, index, ::t_step].T
            x, y, x_label, y_label = ils[::i_step], times[::t_step], "Inline ID", sample_label
        else:
            index = _pick("Sample index", times)
            st.caption(f"{sample_label} {times[index]:g}")
            window = st.number_input("NRMS window (samples)", min_value=1,
                                     max_value=min(31, baseline.shape[2]), value=min(9, baseline.shape[2]), step=1)
            b = baseline[::i_step, ::x_step, :]
            m = monitor[::i_step, ::x_step, :]
            attrs = calculate_sample_attributes(b, m, index, window_samples=window)
            before, after = b[:, :, index], m[:, :, index]
            available = min(baseline.shape[2], index + (window + 1) // 2) - max(0, index - window // 2)
            nrms = np.where(np.isfinite(before) & np.isfinite(after)
                            & (attrs.rms_baseline + attrs.rms_monitor > 1e-8)
                            & (attrs.paired_sample_count >= np.ceil(available * 0.8)), attrs.nrms, np.nan)
            x, y, x_label, y_label = xls[::x_step], ils[::i_step], "Crossline ID", "Inline ID"
        difference = after.astype(float) - before
        amplitude_limit, difference_limit = _limit(before, after), _limit(difference)
        columns = st.columns(3)
        for column, plane, label, limit in zip(
            columns, (before, after, difference),
            (config.baseline.label, config.monitor.label, "Monitor − baseline"),
            (amplitude_limit, amplitude_limit, difference_limit),
        ):
            with column:
                _heatmap(plane, x, y, label, x_label, y_label, (-limit, limit),
                         reverse_y=nrms is None)
        if nrms is not None:
            _heatmap(nrms, x, y, "Local NRMS (%)", x_label, y_label, (0, 200), color="Viridis")
            st.caption("NRMS uses finite paired samples. The display masks low-energy windows and windows "
                       "with fewer than 80% of the available samples.")
            _render_screening(config, baseline, monitor, missing, ils, xls, index, window)
        if max(i_step, x_step, t_step) > 1:
            st.caption("Large views display regularly spaced source samples.")
    with qc:
        _heatmap((~missing[::i_step, ::x_step]).astype(int), xls[::x_step], ils[::i_step],
                 "Selected coverage (1 = finite paired samples)", "Crossline ID", "Inline ID",
                 (0, 1), color="Blues")
        with st.expander("Input headers and sample grid"):
            st.json(report)
