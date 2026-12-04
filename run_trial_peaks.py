"""Run leak-location analysis from the terminal without opening the dashboard.

Same as run_trial.py, plus an optional --peak-threshold that also reports the
delay and distance of every envelope peak at or above that fraction of the
highest peak. Without the option the output is identical to run_trial.py.
"""

import argparse
import math
from datetime import date
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks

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
)
from src.loader import load_redpitaya_csv


DEFAULT_SAMPLING_RATE_HZ = 20_000.0
RESULTS_LOG_PATH = Path(__file__).resolve().parent / "trial_results.txt"


def find_csv_recordings(root: Path) -> list[Path]:
    """Find CSV recordings in data and top-level Test* folders, newest first."""
    search_directories = [root / "data"]
    search_directories.extend(
        path
        for path in root.iterdir()
        if path.is_dir() and path.name.startswith("Test")
    )

    recordings = {
        path.resolve()
        for directory in search_directories
        if directory.is_dir()
        for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() == ".csv"
    }

    return sorted(
        recordings,
        key=lambda path: (path.stat().st_mtime, path.name),
        reverse=True,
    )


def select_csv_recording(root: Path) -> Path:
    recordings = find_csv_recordings(root)
    if not recordings:
        entered = input("No CSV recordings found. Enter a CSV path: ").strip()
        if not entered:
            raise ValueError("A path to a converted CSV is required.")
        return Path(entered).expanduser()

    print("Available CSV recordings (most recent first):")
    for index, recording in enumerate(recordings, start=1):
        try:
            display_path = recording.relative_to(root)
        except ValueError:
            display_path = recording
        print(f"  {index}. {display_path}")

    selection = input("Select a CSV [1]: ").strip()
    try:
        selected_index = 1 if not selection else int(selection)
    except ValueError as error:
        raise ValueError("Enter a CSV number from the list.") from error
    if not 1 <= selected_index <= len(recordings):
        raise ValueError(f"Choose a number between 1 and {len(recordings)}.")
    return recordings[selected_index - 1]


def _read_float(
    label: str,
    value: float | None,
    default: float,
    minimum: float,
    maximum: float,
) -> float:
    """Prompt for a parameter if needed and validate it against dashboard limits."""
    if value is None:
        entered = input(f"{label} [{default:g}]: ").strip()
        value = default if not entered else float(entered)

    if not math.isfinite(value) or not minimum <= value <= maximum:
        raise ValueError(f"{label} must be between {minimum:g} and {maximum:g}.")
    return value


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run leak-location analysis on a converted Red Pitaya CSV without plots."
    )
    parser.add_argument(
        "recording",
        nargs="?",
        help="Path to a converted CSV. If omitted, select from recent recordings.",
    )
    parser.add_argument(
        "--sampling-rate",
        type=float,
        help="Sampling rate in Hz (default: prompt, then 20000).",
    )
    parser.add_argument(
        "--sensor-spacing",
        type=float,
        help="Distance between sensors in metres (default: prompt, then 4).",
    )
    parser.add_argument(
        "--frequency-threshold",
        type=float,
        help="Minimum analysis frequency in Hz (default: prompt, then 75).",
    )
    parser.add_argument(
        "--harmonic-bandwidth",
        type=float,
        help="60 Hz harmonic notch bandwidth in Hz (default: prompt, then 0).",
    )
    parser.add_argument(
        "--peak-threshold",
        type=float,
        help=(
            "Also report every peak at least this fraction (0-1) of the "
            "highest peak. Omit to report only the highest peak."
        ),
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.peak_threshold is not None and not 0 < args.peak_threshold <= 1:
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

        result = analyze_leak(
            channel_1=data["channel_1"].to_numpy(),
            channel_2=data["channel_2"].to_numpy(),
            sampling_rate_hz=sampling_rate_hz,
            sensor_spacing_m=sensor_spacing_m,
            harmonic_bandwidth_hz=harmonic_bandwidth_hz,
            frequency_threshold_hz=frequency_threshold_hz,
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))

    duration_s = (len(data) - 1) / sampling_rate_hz

    peak_report_lines: list[str] = []
    if args.peak_threshold is not None:
        # Every local peak of the envelope above the threshold, tallest first.
        max_height = result.envelope.max()
        found_indices, _ = find_peaks(
            result.envelope, height=args.peak_threshold * max_height
        )
        found_indices = found_indices[
            np.argsort(result.envelope[found_indices])[::-1]
        ]
        # Same tau offset and distance equation that analyze_leak uses.
        found_lags_s = result.lag_s[found_indices] + TAU_OFFSET_S
        found_distances_m = (
            sensor_spacing_m - DEFAULT_WAVE_SPEED_M_PER_S * found_lags_s
        ) / 2
        peak_report_lines = [
            "",
            f"ALL PEAKS AT OR ABOVE {args.peak_threshold:.0%} OF MAX",
            *(
                f"  {rank}. delay {lag * 1000:.3f} ms, "
                f"height {result.envelope[index] / max_height:.0%} of max, "
                f"distance from channel 1 {distance:.3f} m"
                + (
                    ""
                    if 0 <= distance <= sensor_spacing_m
                    else " (outside sensor span)"
                )
                for rank, (index, lag, distance) in enumerate(
                    zip(found_indices, found_lags_s, found_distances_m),
                    start=1,
                )
            ),
        ]

    report = "\n".join(
        [
            f"Date: {date.today().isoformat()}",
            "",
            "PARAMETERS",
            f"Recording: {recording_path}",
            f"Samples per channel: {len(data):,}",
            f"Duration: {duration_s:.4f} s",
            f"Sampling rate: {sampling_rate_hz:g} Hz",
            f"Wave speed: {DEFAULT_WAVE_SPEED_M_PER_S:g} m/s (fixed)",
            f"Coherence threshold: {DEFAULT_COHERENCE_THRESHOLD:g} (fixed)",
            (
                f"Welch segment length: {result.segment_length:,} samples "
                f"({WELCH_SEGMENT_LENGTH:,} maximum), "
                f"overlap: {WELCH_OVERLAP:.0%}"
            ),
            f"Sensor spacing: {sensor_spacing_m:g} m",
            f"Minimum analysis frequency: {frequency_threshold_hz:g} Hz",
            f"Harmonic notch bandwidth: {harmonic_bandwidth_hz:g} Hz",
            "",
            "RESULTS",
            f"Peak time delay: {result.peak_lag_s * 1000:.3f} ms",
            (
                "Estimated leak distance from channel 1: "
                f"{result.leak_distance_m:.3f} m"
            ),
            (
                "Estimated leak distance from channel 2: "
                f"{sensor_spacing_m - result.leak_distance_m:.3f} m"
            ),
            *peak_report_lines,
        ]
    )
    print(f"\n{report}")

    try:
        with RESULTS_LOG_PATH.open("a", encoding="utf-8") as log_file:
            log_file.write(f"{report}\n\n")
    except OSError as error:
        parser.error(f"Could not append results to {RESULTS_LOG_PATH}: {error}")


if __name__ == "__main__":
    main()