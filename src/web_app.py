"""Local web interface for importing and analyzing Red Pitaya recordings."""

import math
from datetime import datetime
from pathlib import Path
from threading import Lock
from typing import Any

import numpy as np
import pandas as pd
import plotly
from flask import Flask, Response, jsonify, render_template, request, send_file
from requests.exceptions import RequestException

from src.converter import convert_bin_to_csv
from src.leak_detection import (
    DEFAULT_COHERENCE_THRESHOLD,
    DEFAULT_FREQUENCY_THRESHOLD_HZ,
    DEFAULT_HARMONIC_BANDWIDTH_HZ,
    DEFAULT_SENSOR_SPACING_M,
    DEFAULT_WAVE_SPEED_M_PER_S,
    MAX_ANALYSIS_FREQUENCY_HZ,
    MIN_ANALYSIS_FREQUENCY_HZ,
    WELCH_OVERLAP,
    WELCH_SEGMENT_LENGTH,
    analyze_leak,
)
from src.loader import load_redpitaya_csv
from src.recordings import find_csv_recordings
from src.test_logging import append_test_run, create_session, find_all_sessions
from src.transfer import download_recording, find_latest_recording
from src.validation import validate_recording


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RECORDING_LOG_DIR = ROOT / "recording_logs"
CLIENT_DIR = ROOT / "client"
LISTING_URL = "http://rp-f05437.local/streaming_manager/upload/"
DEFAULT_SAMPLING_RATE_HZ = 20_000.0
MAX_SIGNAL_POINTS = 4_000

app = Flask(
    __name__,
    template_folder=str(ROOT / "templates"),
    static_folder=str(ROOT / "static"),
)

_history_lock = Lock()
_web_session_id: str | None = None
_web_session_path: Path | None = None
_web_run_id = 0


def _recording_id(path: Path) -> str:
    return path.resolve().relative_to(ROOT.resolve()).as_posix()


def _resolve_recording(recording_id: str) -> Path:
    for path in find_csv_recordings(ROOT):
        if _recording_id(path) == recording_id:
            return path
    raise FileNotFoundError(f"Recording not found: {recording_id}")


def _parse_number(
    payload: dict[str, Any],
    key: str,
    label: str,
    default: float,
    minimum: float,
    maximum: float,
) -> float:
    value = payload.get(key, default)
    if isinstance(value, bool):
        raise ValueError(f"{label} must be a number.")
    try:
        parsed = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{label} must be a number.") from error
    if not math.isfinite(parsed) or not minimum <= parsed <= maximum:
        raise ValueError(f"{label} must be between {minimum:g} and {maximum:g}.")
    return parsed


def _append_analysis_to_history(
    recording_id: str,
    sampling_rate_hz: float,
    sensor_spacing_m: float,
    frequency_threshold_hz: float,
    harmonic_bandwidth_hz: float,
    reference_distance_m: float | None,
    result: Any,
    sample_count: int,
) -> dict[str, Any]:
    global _web_session_id, _web_session_path, _web_run_id

    with _history_lock:
        if _web_session_id is None or _web_session_path is None:
            _web_session_id, _web_session_path = create_session(
                ROOT, {"session_objective": "Local web demonstration"}
            )

        next_run_id = _web_run_id + 1
        duration_s = (sample_count - 1) / sampling_rate_hz
        run_data = {
            "session_objective": "Local web demonstration",
            "session_notes": "",
            "recording": recording_id,
            "sampling_rate_hz": sampling_rate_hz,
            "channels": "channel_1, channel_2",
            "time_window_start_s": 0.0,
            "time_window_end_s": duration_s,
            "wave_speed_m_per_s": DEFAULT_WAVE_SPEED_M_PER_S,
            "sensor_spacing_m": sensor_spacing_m,
            "welch_segments": "",
            "welch_overlap": WELCH_OVERLAP,
            "coherence_threshold": DEFAULT_COHERENCE_THRESHOLD,
            "frequency_threshold_hz": frequency_threshold_hz,
            "harmonic_bandwidth_hz": harmonic_bandwidth_hz,
            "reference_distance_m": (
                "" if reference_distance_m is None else reference_distance_m
            ),
            "estimated_distance_m": result.leak_distance_m,
            "peak_lag_s": result.peak_lag_s,
            "segment_length": result.segment_length,
            "run_notes": "",
        }
        append_test_run(
            _web_session_path,
            _web_session_id,
            next_run_id,
            run_data,
        )
        _web_run_id = next_run_id
        return {
            "session_id": _web_session_id,
            "run_id": next_run_id,
        }


def _history_rows() -> list[dict[str, Any]]:
    rows = []
    for path in find_all_sessions(ROOT):
        frame = pd.read_csv(path)
        for row in frame.to_dict(orient="records"):
            normalized = {}
            for key, value in row.items():
                if value is None or pd.isna(value):
                    normalized[key] = None
                elif isinstance(value, np.generic):
                    normalized[key] = value.item()
                else:
                    normalized[key] = value
            normalized["history_file"] = path.name
            rows.append(normalized)
    rows.sort(key=lambda row: row.get("timestamp") or "", reverse=True)
    return rows


@app.get("/")
def home():
    return render_template("index.html")


@app.get("/vendor/plotly.min.js")
def plotly_bundle():
    bundle_path = (
        Path(plotly.__file__).resolve().parent
        / "package_data"
        / "plotly.min.js"
    )
    if not bundle_path.is_file():
        return jsonify(error="The installed Plotly JavaScript bundle is missing."), 500
    return send_file(bundle_path, mimetype="application/javascript")


@app.get("/api/settings")
def get_settings():
    return jsonify(
        sampling_rate_hz=DEFAULT_SAMPLING_RATE_HZ,
        sensor_spacing_m=DEFAULT_SENSOR_SPACING_M,
        frequency_threshold_hz=DEFAULT_FREQUENCY_THRESHOLD_HZ,
        harmonic_bandwidth_hz=DEFAULT_HARMONIC_BANDWIDTH_HZ,
        wave_speed_m_per_s=DEFAULT_WAVE_SPEED_M_PER_S,
        coherence_threshold=DEFAULT_COHERENCE_THRESHOLD,
        welch_segment_length=WELCH_SEGMENT_LENGTH,
        welch_overlap=WELCH_OVERLAP,
        min_analysis_frequency_hz=MIN_ANALYSIS_FREQUENCY_HZ,
        max_analysis_frequency_hz=MAX_ANALYSIS_FREQUENCY_HZ,
    )


@app.get("/api/recordings")
def get_recordings():
    recordings = []
    for path in find_csv_recordings(ROOT):
        modified = datetime.fromtimestamp(path.stat().st_mtime).astimezone()
        recordings.append(
            {
                "id": _recording_id(path),
                "name": path.name,
                "folder": path.parent.name,
                "modified": modified.isoformat(timespec="seconds"),
            }
        )
    return jsonify(recordings=recordings)


@app.get("/api/recording")
def get_recording():
    recording_id = request.args.get("id", "")
    if not recording_id:
        return jsonify(error="Select a recording first."), 400
    try:
        path = _resolve_recording(recording_id)
        data = load_redpitaya_csv(path)
        sampling_rate_hz = _parse_number(
            {
                "sampling_rate_hz": request.args.get(
                    "sampling_rate_hz", str(DEFAULT_SAMPLING_RATE_HZ)
                )
            },
            "sampling_rate_hz",
            "Sampling rate",
            DEFAULT_SAMPLING_RATE_HZ,
            1.0,
            10_000_000.0,
        )
    except FileNotFoundError as error:
        return jsonify(error=str(error)), 404
    except (OSError, ValueError) as error:
        return jsonify(error=str(error)), 400

    stride = max(1, math.ceil(len(data) / MAX_SIGNAL_POINTS))
    preview = data.iloc[::stride]
    return jsonify(
        id=recording_id,
        name=path.name,
        folder=path.parent.name,
        sample_count=len(data),
        duration_s=(len(data) - 1) / sampling_rate_hz,
        channel_1_min=float(data["channel_1"].min()),
        channel_1_max=float(data["channel_1"].max()),
        channel_2_min=float(data["channel_2"].min()),
        channel_2_max=float(data["channel_2"].max()),
        time_s=((preview["sample_index"].to_numpy() - 1) / sampling_rate_hz).tolist(),
        channel_1=preview["channel_1"].tolist(),
        channel_2=preview["channel_2"].tolist(),
    )


@app.post("/api/import/latest")
def import_latest():
    try:
        bin_url = find_latest_recording(LISTING_URL)
        downloaded = download_recording(
            bin_url,
            DATA_DIR,
            RECORDING_LOG_DIR,
        )
        bin_path = downloaded[0]
        csv_path = convert_bin_to_csv(bin_path, CLIENT_DIR)
        report = validate_recording(
            bin_path=bin_path,
            csv_path=csv_path,
            sampling_rate_hz=DEFAULT_SAMPLING_RATE_HZ,
            recording_log_dir=RECORDING_LOG_DIR,
        )
        data = load_redpitaya_csv(csv_path)
    except RequestException as error:
        return jsonify(error=f"Could not reach the Red Pitaya: {error}"), 502
    except (OSError, RuntimeError, ValueError) as error:
        return jsonify(error=str(error)), 500

    return (
        jsonify(
            recording_id=_recording_id(csv_path),
            name=csv_path.name,
            sample_count=len(data),
            duration_s=(len(data) - 1) / DEFAULT_SAMPLING_RATE_HZ,
            warnings=report["warnings"],
        ),
        201,
    )


@app.post("/api/analyze")
def analyze_recording():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify(error="Analysis settings must be sent as a JSON object."), 400

    recording_id = payload.get("recording_id")
    if not isinstance(recording_id, str) or not recording_id:
        return jsonify(error="Select a recording before analyzing."), 400

    try:
        path = _resolve_recording(recording_id)
        data = load_redpitaya_csv(path)
        sampling_rate_hz = _parse_number(
            payload,
            "sampling_rate_hz",
            "Sampling rate",
            DEFAULT_SAMPLING_RATE_HZ,
            1.0,
            10_000_000.0,
        )
        sensor_spacing_m = _parse_number(
            payload,
            "sensor_spacing_m",
            "Sensor spacing",
            DEFAULT_SENSOR_SPACING_M,
            0.001,
            10.0,
        )
        frequency_threshold_hz = _parse_number(
            payload,
            "frequency_threshold_hz",
            "Minimum analysis frequency",
            DEFAULT_FREQUENCY_THRESHOLD_HZ,
            0.0,
            min(500.0, sampling_rate_hz / 2),
        )
        harmonic_bandwidth_hz = _parse_number(
            payload,
            "harmonic_bandwidth_hz",
            "60 Hz notch bandwidth",
            DEFAULT_HARMONIC_BANDWIDTH_HZ,
            0.0,
            15.0,
        )
        reference_value = payload.get("reference_distance_m")
        if reference_value in (None, ""):
            reference_distance_m = None
        else:
            reference_distance_m = _parse_number(
                payload,
                "reference_distance_m",
                "Expected location from channel 1",
                0.0,
                0.0,
                sensor_spacing_m,
            )

        result = analyze_leak(
            channel_1=data["channel_1"].to_numpy(),
            channel_2=data["channel_2"].to_numpy(),
            sampling_rate_hz=sampling_rate_hz,
            sensor_spacing_m=sensor_spacing_m,
            harmonic_bandwidth_hz=harmonic_bandwidth_hz,
            frequency_threshold_hz=frequency_threshold_hz,
        )
        history = _append_analysis_to_history(
            recording_id,
            sampling_rate_hz,
            sensor_spacing_m,
            frequency_threshold_hz,
            harmonic_bandwidth_hz,
            reference_distance_m,
            result,
            len(data),
        )
    except FileNotFoundError as error:
        return jsonify(error=str(error)), 404
    except (OSError, ValueError) as error:
        return jsonify(error=str(error)), 400

    return jsonify(
        recording_id=recording_id,
        recording_name=path.name,
        sample_count=len(data),
        duration_s=(len(data) - 1) / sampling_rate_hz,
        settings={
            "sampling_rate_hz": sampling_rate_hz,
            "sensor_spacing_m": sensor_spacing_m,
            "frequency_threshold_hz": frequency_threshold_hz,
            "harmonic_bandwidth_hz": harmonic_bandwidth_hz,
        },
        fixed_settings={
            "wave_speed_m_per_s": DEFAULT_WAVE_SPEED_M_PER_S,
            "coherence_threshold": DEFAULT_COHERENCE_THRESHOLD,
            "welch_segment_length": result.segment_length,
            "welch_overlap": WELCH_OVERLAP,
            "min_analysis_frequency_hz": MIN_ANALYSIS_FREQUENCY_HZ,
        },
        reference_distance_m=reference_distance_m,
        estimated_distance_m=result.leak_distance_m,
        estimated_distance_from_channel_2_m=(
            sensor_spacing_m - result.leak_distance_m
        ),
        peak_lag_s=result.peak_lag_s,
        frequency_hz=result.frequency_hz.tolist(),
        cross_spectrum_magnitude=np.abs(result.cross_spectrum).tolist(),
        coherence=result.coherence.tolist(),
        leak_band=result.leak_band.tolist(),
        lag_ms=(result.lag_s * 1000).tolist(),
        correlation=result.correlation.tolist(),
        envelope=result.envelope.tolist(),
        history=history,
    )


@app.get("/api/history")
def get_history():
    try:
        return jsonify(runs=_history_rows())
    except (OSError, pd.errors.ParserError, ValueError) as error:
        return jsonify(error=f"Could not read run history: {error}"), 500


@app.get("/api/history.csv")
def export_history():
    try:
        files = find_all_sessions(ROOT)
        frames = [pd.read_csv(path) for path in files if path.stat().st_size > 0]
    except (OSError, pd.errors.ParserError, ValueError) as error:
        return jsonify(error=f"Could not export run history: {error}"), 500

    if frames:
        export_frame = pd.concat(frames, ignore_index=True, sort=False)
    else:
        export_frame = pd.DataFrame()
    csv_content = export_frame.to_csv(index=False)
    return Response(
        csv_content,
        mimetype="text/csv",
        headers={
            "Content-Disposition": 'attachment; filename="leak-analysis-history.csv"'
        },
    )
