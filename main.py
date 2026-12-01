"""Launch the local demo app, or run the retained one-shot workflow."""

from threading import Timer
import webbrowser
from pathlib import Path
import argparse
import subprocess
import sys

from src.transfer import find_latest_recording, download_recording
from src.converter import convert_bin_to_csv
from src.loader import load_redpitaya_csv, add_time_axis
from src.validation import validate_recording


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RECORDING_LOG_DIR = ROOT / "recording_logs"
CLIENT_DIR = ROOT / "client"
LISTING_URL = "http://rp-f05437.local/streaming_manager/upload/"
DEFAULT_SAMPLING_RATE_HZ = 20_000


def parse_arguments(argv=None):
    parser = argparse.ArgumentParser(
        description="Run the local leak-analysis web app."
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Web server address (default: 127.0.0.1, local computer only).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Web server port (default: 8000).",
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Start the web app without opening a browser window.",
    )
    parser.add_argument(
        "--legacy-workflow",
        action="store_true",
        help="Run the previous one-shot download/conversion workflow instead.",
    )
    parser.add_argument(
        "--url",
        help="Direct URL to a specific .bin file. If omitted, the listing page is searched.",
    )
    # Let users override the sampling rate used for time calculations.
    parser.add_argument(
        "--sampling-rate",
        type=float,
        default=DEFAULT_SAMPLING_RATE_HZ,
        help=f"Sampling rate in Hz (default: {DEFAULT_SAMPLING_RATE_HZ}).",
    )
    # Offer a mode for command-line processing without launching Streamlit.
    parser.add_argument(
        "--no-dashboard",
        action="store_true",
        help="With --legacy-workflow, process without opening Streamlit.",
    )
    return parser.parse_args(argv)


def run_legacy_workflow(args):
    """Keep the original download, conversion, validation, and dashboard flow."""

    print("\n=== 1. Locate recording ===")
    if args.url:
        bin_url = args.url
    else:
        print(f"Checking Red Pitaya listing: {LISTING_URL}")
        bin_url = find_latest_recording(LISTING_URL)

    print(f"Selected recording: {bin_url}")

    print("\n=== 2. Download recording files ===")
    downloaded = download_recording(bin_url, DATA_DIR, RECORDING_LOG_DIR)
    bin_path = downloaded[0]

    print("\n=== 3. Convert BIN to CSV ===")
    csv_path = convert_bin_to_csv(bin_path, CLIENT_DIR)

    print("\n=== 4. Load and validate data ===")
    data = load_redpitaya_csv(csv_path)
    data = add_time_axis(data, args.sampling_rate)

    report = validate_recording(
        bin_path=bin_path,
        csv_path=csv_path,
        sampling_rate_hz=args.sampling_rate,
        recording_log_dir=RECORDING_LOG_DIR,
    )

    print(f"Samples per channel: {len(data):,}")
    print(f"Duration: {data['time_s'].iloc[-1]:.4f} seconds")
    print(
        f"Channel 1 range: {data['channel_1'].min():.6f} V "
        f"to {data['channel_1'].max():.6f} V"
    )
    print(
        f"Channel 2 range: {data['channel_2'].min():.6f} V "
        f"to {data['channel_2'].max():.6f} V"
    )

    if report["segment_lost_samples"] is not None:
        print(f"Segment-log lost samples: {report['segment_lost_samples']:,}")

    if report["warnings"]:
        print("\nValidation warnings:")
        for warning in report["warnings"]:
            print(f"  WARNING: {warning}")
    else:
        print("Validation checks completed without reported loss warnings.")

    print("\n=== 5. Open dashboard ===")
    if args.no_dashboard:
        print("Dashboard skipped (--no-dashboard).")
        return

    dashboard_path = ROOT / "src" / "dashboard.py"
    command = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(dashboard_path),
    ]

    print("Starting Streamlit. Use Ctrl+C in this terminal to stop it.")
    subprocess.run(command, cwd=str(ROOT), check=False)


def main(argv=None):
    args = parse_arguments(argv)
    if args.legacy_workflow:
        run_legacy_workflow(args)
        return
    if args.url or args.no_dashboard or args.sampling_rate != DEFAULT_SAMPLING_RATE_HZ:
        run_legacy_workflow(args)
        return

    from src.web_app import app

    browser_host = "127.0.0.1" if args.host in {"0.0.0.0", "::"} else args.host
    address = f"http://{browser_host}:{args.port}"
    print(f"Starting the local leak-analysis app at {address}")
    print("Press Ctrl+C in this terminal to stop the app.")
    if not args.no_browser:
        Timer(1.0, webbrowser.open, args=(address,)).start()
    app.run(
        host=args.host,
        port=args.port,
        threaded=True,
        use_reloader=False,
    )


if __name__ == "__main__":
    main()
