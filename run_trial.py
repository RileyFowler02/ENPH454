"""Run leak-location analysis from the terminal without opening the dashboard."""

import argparse
import math
from datetime import date
from pathlib import Path

from src.leak_detection import (
    C_FAST_M_PER_S,
    C_SLOW_M_PER_S,
    SUB_BANDS_HZ,
    DEFAULT_COHERENCE_THRESHOLD,
    DEFAULT_FREQUENCY_THRESHOLD_HZ,
    DEFAULT_HARMONIC_BANDWIDTH_HZ,
    DEFAULT_SENSOR_SPACING_M,
    DEFAULT_WAVE_SPEED_M_PER_S,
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
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = _build_parser()
    args = parser.parse_args(argv)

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
            (
                "Two-wave estimate from channel 1: "
                f"{result.two_wave_distance_m:.3f} m "
                f"(agreement score {result.two_wave_score:.2f} / 2; "
                f"c_slow {C_SLOW_M_PER_S:g}, c_fast {C_FAST_M_PER_S:g} m/s)"
            ),
            "Sub-band delays: " + ", ".join(
                f"{low:g}-{high:g} Hz {lag * 1000:+.3f} ms"
                for (low, high), lag in zip(SUB_BANDS_HZ, result.sub_band_lags_s)
            ),
            (
                f"Second/first peak ratio: {result.peak_ratio:.2f}; "
                f"outside peak dominates: {result.outside_peak_dominates}; "
                f"at window edge: {result.at_window_edge}"
            ),
            f"RESULT RELIABLE: {'NO' if result.unreliable else 'yes'}",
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
