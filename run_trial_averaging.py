"""Leak-location trial that averages the lag plots of several time segments.

Instead of finding one peak from the whole recording (as run_trial.py does),
this script:

1. splits the recording into N equal-length segments in time,
2. runs the normal analysis on each segment up to the lag plot (envelope),
3. averages the segment correlations point-by-point (coherent averaging),
4. takes the envelope of the averaged correlation and picks its peak,
5. also lists every peak above a threshold (fraction of the highest peak).

Outputs match run_trial.py (terminal report + append to trial_results.txt),
plus an interactive plot saved to trial_plots/ showing every segment's lag plot,
the average correlation, its envelope, and the identified peaks.
"""

import argparse
import webbrowser
from datetime import date
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from scipy.signal import find_peaks, hilbert

from run_trial import (
    DEFAULT_SAMPLING_RATE_HZ,
    RESULTS_LOG_PATH,
    _read_float,
    select_csv_recording,
)
from src.leak_detection import (
    DEFAULT_COHERENCE_THRESHOLD,
    DEFAULT_FREQUENCY_THRESHOLD_HZ,
    DEFAULT_HARMONIC_BANDWIDTH_HZ,
    DEFAULT_SENSOR_SPACING_M,
    DEFAULT_WAVE_SPEED_M_PER_S,
    TAU_OFFSET_S,
    WELCH_OVERLAP,
    WELCH_SEGMENT_LENGTH,
    analyze_leak,
    apply_powerline_harmonic_filter,
)
from src.loader import load_redpitaya_csv


PLOTS_DIRECTORY = Path(__file__).resolve().parent / "trial_plots"


def split_into_segments(
    channel_1: np.ndarray, channel_2: np.ndarray, number_of_segments: int
) -> tuple[list[tuple[np.ndarray, np.ndarray]], int, int]:
    """Split both channels into equal-length consecutive time segments.

    Equal lengths guarantee every segment produces a lag axis of the same size,
    so the lag plots can be averaged point-by-point. Leftover samples that do
    not fill a whole segment are dropped from the end.

    Returns (segments, samples_per_segment, dropped_samples).
    """
    if number_of_segments < 1:
        raise ValueError("Number of segments must be at least 1.")

    samples_per_segment = len(channel_1) // number_of_segments
    if samples_per_segment < 2:
        raise ValueError(
            f"{number_of_segments} segments leaves fewer than 2 samples per "
            f"segment ({len(channel_1):,} samples in the recording)."
        )

    segments = [
        (
            channel_1[i * samples_per_segment : (i + 1) * samples_per_segment],
            channel_2[i * samples_per_segment : (i + 1) * samples_per_segment],
        )
        for i in range(number_of_segments)
    ]
    dropped = len(channel_1) - samples_per_segment * number_of_segments
    return segments, samples_per_segment, dropped


def build_figure(
    lag_ms: np.ndarray,
    segment_correlations: list[np.ndarray],
    average_correlation: np.ndarray,
    average_envelope: np.ndarray,
    peak_raw_lag_ms: float,
    peak_value: float,
    found_lag_ms: np.ndarray,
    found_values: np.ndarray,
    peak_lag_ms: float,
    leak_distance_m: float,
) -> go.Figure:
    """Overlay segment correlations, their average, its envelope, and the peaks."""
    figure = go.Figure()

    for index, correlation in enumerate(segment_correlations, start=1):
        figure.add_trace(
            go.Scatter(
                x=lag_ms,
                y=correlation,
                mode="lines",
                name=f"Segment {index}",
                line={"width": 1},
                opacity=0.35,
            )
        )

    figure.add_trace(
        go.Scatter(
            x=lag_ms,
            y=average_correlation,
            mode="lines",
            name="Average correlation",
            line={"width": 2, "color": "black"},
        )
    )

    figure.add_trace(
        go.Scatter(
            x=lag_ms,
            y=average_envelope,
            mode="lines",
            name="Envelope of average",
            line={"width": 3, "color": "orange"},
        )
    )

    figure.add_trace(
        go.Scatter(
            x=found_lag_ms,
            y=found_values,
            mode="markers",
            name="Peaks above threshold",
            marker={"size": 9, "color": "green", "symbol": "circle-open"},
        )
    )

    # The marker sits on the averaged envelope at the raw lag where the maximum
    # occurs. The reported delay additionally includes the fixed tau offset.
    figure.add_trace(
        go.Scatter(
            x=[peak_raw_lag_ms],
            y=[peak_value],
            mode="markers+text",
            name="Identified peak",
            marker={"size": 12, "color": "red", "symbol": "x"},
            text=[f"{peak_lag_ms:.3f} ms → {leak_distance_m:.3f} m"],
            textposition="top center",
        )
    )

    figure.update_layout(
        title="Segment correlations, their average, and the identified peaks",
        xaxis_title="Lag (ms)",
        yaxis_title="Correlation",
        height=600,
    )
    return figure


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Split a converted Red Pitaya CSV into time segments, average their "
            "lag plots, and locate the leak from the averaged peak."
        )
    )
    parser.add_argument(
        "recording",
        nargs="?",
        help="Path to a converted CSV. If omitted, select from recent recordings.",
    )
    parser.add_argument(
        "--segments",
        type=int,
        help="Number of equal time segments to split the recording into (default: prompt, then 5).",
    )
    parser.add_argument("--sampling-rate", type=float, help="Sampling rate in Hz.")
    parser.add_argument(
        "--sensor-spacing", type=float, help="Distance between sensors in metres."
    )
    parser.add_argument(
        "--frequency-threshold", type=float, help="Minimum analysis frequency in Hz."
    )
    parser.add_argument(
        "--harmonic-bandwidth",
        type=float,
        help="60 Hz harmonic notch bandwidth in Hz.",
    )
    parser.add_argument(
        "--peak-threshold",
        type=float,
        default=0.5,
        help="Report every peak at least this fraction of the highest peak (0-1, default 0.5).",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Save the plot but do not open it in a browser.",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if not 0 < args.peak_threshold <= 1:
        parser.error("Peak threshold must be greater than 0 and at most 1.")

    try:
        recording_path = (
            Path(args.recording).expanduser()
            if args.recording
            else select_csv_recording(Path(__file__).resolve().parent)
        )

        print("==========================================================")
        print("INPUTS")
        print("==========================================================")

        if args.segments is None:
            entered = input("Number of segments [5]: ").strip()
            number_of_segments = 5 if not entered else int(entered)
        else:
            number_of_segments = args.segments

        sampling_rate_hz = _read_float(
            "Sampling rate (Hz)",
            args.sampling_rate,
            DEFAULT_SAMPLING_RATE_HZ,
            1.0,
            10_000_000.0,
        )
        sensor_spacing_m = _read_float(
            "Sensor spacing (m)",
            args.sensor_spacing,
            DEFAULT_SENSOR_SPACING_M,
            0.001,
            10.0,
        )
        frequency_threshold_hz = _read_float(
            "Minimum analysis frequency (Hz)",
            args.frequency_threshold,
            min(DEFAULT_FREQUENCY_THRESHOLD_HZ, sampling_rate_hz / 2),
            0.0,
            min(500.0, sampling_rate_hz / 2),
        )
        harmonic_bandwidth_hz = _read_float(
            "60 Hz harmonic notch bandwidth (Hz)",
            args.harmonic_bandwidth,
            DEFAULT_HARMONIC_BANDWIDTH_HZ,
            0.0,
            15.0,
        )

        data = load_redpitaya_csv(recording_path)
        channel_1 = data["channel_1"].to_numpy()
        channel_2 = data["channel_2"].to_numpy()

        # Notch-filter the full recording once (as run_trial does), so the
        # filter keeps its full frequency resolution, then analyse the
        # segments with the notch disabled to avoid filtering twice.
        channel_1 = apply_powerline_harmonic_filter(
            channel_1, sampling_rate_hz, harmonic_bandwidth_hz
        )
        channel_2 = apply_powerline_harmonic_filter(
            channel_2, sampling_rate_hz, harmonic_bandwidth_hz
        )

        segments, samples_per_segment, dropped_samples = split_into_segments(
            channel_1, channel_2, number_of_segments
        )

        # Run the normal analysis on every segment. Each result already holds
        # the lag axis and the envelope ("lag plot") that run_trial would peak-pick.
        segment_results = [
            analyze_leak(
                channel_1=segment_1,
                channel_2=segment_2,
                sampling_rate_hz=sampling_rate_hz,
                sensor_spacing_m=sensor_spacing_m,
                harmonic_bandwidth_hz=0.0,
                frequency_threshold_hz=frequency_threshold_hz,
            )
            for segment_1, segment_2 in segments
        ]
    except (OSError, ValueError) as error:
        parser.error(str(error))

    # All segments have the same length, so their lag axes are identical.
    lag_s = segment_results[0].lag_s
    segment_correlations = [result.correlation for result in segment_results]
    average_correlation = np.mean(segment_correlations, axis=0)
    average_envelope = np.abs(hilbert(average_correlation))

    # Peak of the averaged envelope, with the same tau offset and distance
    # equation that analyze_leak uses.
    peak_index = int(np.argmax(average_envelope))
    peak_lag_s = float(lag_s[peak_index]) + TAU_OFFSET_S
    leak_distance_m = (
        sensor_spacing_m - DEFAULT_WAVE_SPEED_M_PER_S * peak_lag_s
    ) / 2

    # Every local peak of the averaged envelope above the threshold, tallest first.
    found_indices, _ = find_peaks(
        average_envelope, height=args.peak_threshold * average_envelope.max()
    )
    found_indices = found_indices[np.argsort(average_envelope[found_indices])[::-1]]
    found_lags_s = lag_s[found_indices] + TAU_OFFSET_S
    found_distances_m = (
        sensor_spacing_m - DEFAULT_WAVE_SPEED_M_PER_S * found_lags_s
    ) / 2
    found_heights = average_envelope[found_indices]

    peak_lines = [
        (
            f"  {rank}. delay {lag * 1000:.3f} ms, "
            f"height {height / average_envelope.max():.0%} of max, "
            f"distance from channel 1 {distance:.3f} m"
            + ("" if 0 <= distance <= sensor_spacing_m else " (outside sensor span)")
        )
        for rank, (lag, height, distance) in enumerate(
            zip(found_lags_s, found_heights, found_distances_m), start=1
        )
    ]

    duration_s = (len(data) - 1) / sampling_rate_hz
    segment_duration_s = samples_per_segment / sampling_rate_hz

    per_segment_lines = [
        (
            f"  Segment {index}: peak delay {result.peak_lag_s * 1000:.3f} ms, "
            f"distance from channel 1 {result.leak_distance_m:.3f} m"
        )
        for index, result in enumerate(segment_results, start=1)
    ]

    report = "\n".join(
        [
            f"Date: {date.today().isoformat()}",
            "",
            "PARAMETERS",
            f"Recording: {recording_path}",
            "Method: segment-averaged correlation (coherent), envelope peak",
            f"Segments: {number_of_segments} x {samples_per_segment:,} samples "
            f"({segment_duration_s:.4f} s each, {dropped_samples:,} trailing "
            "samples dropped)",
            f"Samples per channel: {len(data):,}",
            f"Duration: {duration_s:.4f} s",
            f"Sampling rate: {sampling_rate_hz:g} Hz",
            f"Wave speed: {DEFAULT_WAVE_SPEED_M_PER_S:g} m/s (fixed)",
            f"Coherence threshold: {DEFAULT_COHERENCE_THRESHOLD:g} (fixed)",
            (
                f"Welch segment length: {segment_results[0].segment_length:,} samples "
                f"({WELCH_SEGMENT_LENGTH:,} maximum), "
                f"overlap: {WELCH_OVERLAP:.0%}"
            ),
            f"Sensor spacing: {sensor_spacing_m:g} m",
            f"Minimum analysis frequency: {frequency_threshold_hz:g} Hz",
            f"Harmonic notch bandwidth: {harmonic_bandwidth_hz:g} Hz",
            "",
            "RESULTS",
            f"Peak time delay: {peak_lag_s * 1000:.3f} ms",
            (
                "Estimated leak distance from channel 1: "
                f"{leak_distance_m:.3f} m"
            ),
            (
                "Estimated leak distance from channel 2: "
                f"{sensor_spacing_m - leak_distance_m:.3f} m"
            ),
            "",
            f"ALL PEAKS AT OR ABOVE {args.peak_threshold:.0%} OF MAX",
            *peak_lines,
            "",
            "PER-SEGMENT PEAKS (for comparison; not used for the result)",
            *per_segment_lines,
        ]
    )
    print(f"\n{report}")

    try:
        with RESULTS_LOG_PATH.open("a", encoding="utf-8") as log_file:
            log_file.write(f"{report}\n\n")
    except OSError as error:
        parser.error(f"Could not append results to {RESULTS_LOG_PATH}: {error}")

    figure = build_figure(
        lag_ms=lag_s * 1000,
        segment_correlations=segment_correlations,
        average_correlation=average_correlation,
        average_envelope=average_envelope,
        peak_raw_lag_ms=float(lag_s[peak_index]) * 1000,
        peak_value=float(average_envelope[peak_index]),
        found_lag_ms=(found_lags_s - TAU_OFFSET_S) * 1000,
        found_values=found_heights,
        peak_lag_ms=peak_lag_s * 1000,
        leak_distance_m=leak_distance_m,
    )
    try:
        PLOTS_DIRECTORY.mkdir(exist_ok=True)
        plot_path = PLOTS_DIRECTORY / (
            f"{recording_path.stem}_{number_of_segments}segments.html"
        )
        figure.write_html(plot_path)
    except OSError as error:
        parser.error(f"Could not save plot: {error}")

    print(f"Plot saved to: {plot_path}")
    if not args.no_show:
        webbrowser.open(plot_path.as_uri())


if __name__ == "__main__":
    main()