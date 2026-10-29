import csv
from datetime import datetime
from pathlib import Path
import socket

import numpy as np

RP_IP = "rp-f05437.local"
STREAM_PORT = 8900
BUFFER_SIZE = 4096
SAMPLE_RATE_HZ = 20_000
DATA_DIR = Path(__file__).resolve().parent / "data"

# VERIFY against the stream-server documentation or a known CSV capture.
# This assumes headerless, little-endian, interleaved signed 16-bit samples:
# Channel 1, Channel 2, Channel 1, Channel 2, ...
SAMPLE_DTYPE = np.dtype("<i2")
CHANNEL_COUNT = 2
CSV_COLUMNS = ("sample_index", "time_s", "channel_1_raw", "channel_2_raw")


def decode_complete_pairs(pending: bytearray) -> np.ndarray:
    pair_size = SAMPLE_DTYPE.itemsize * CHANNEL_COUNT
    complete_size = len(pending) - (len(pending) % pair_size)
    if complete_size == 0:
        return np.empty((0, CHANNEL_COUNT), dtype=SAMPLE_DTYPE)

    complete_bytes = bytes(pending[:complete_size])
    del pending[:complete_size]
    return np.frombuffer(complete_bytes, dtype=SAMPLE_DTYPE).reshape(
        -1, CHANNEL_COUNT
    )


def receive_data() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output_path = DATA_DIR / f"redpitaya_{timestamp}.csv"
    pending = bytearray()
    sample_count = 0

    print(f"Connecting to {RP_IP}:{STREAM_PORT}...")
    try:
        with socket.create_connection((RP_IP, STREAM_PORT)) as client_socket:
            print("Connected. Saving samples; press Ctrl+C to stop.")
            with output_path.open("w", newline="", encoding="utf-8") as csv_file:
                writer = csv.writer(csv_file)
                writer.writerow(CSV_COLUMNS)
                csv_file.flush()

                while True:
                    raw_bytes = client_socket.recv(BUFFER_SIZE)
                    if not raw_bytes:
                        break

                    pending.extend(raw_bytes)
                    channel_pairs = decode_complete_pairs(pending)
                    for channel_1, channel_2 in channel_pairs:
                        sample_index = sample_count
                        writer.writerow(
                            (
                                sample_index,
                                sample_index / SAMPLE_RATE_HZ,
                                int(channel_1),
                                int(channel_2),
                            )
                        )
                        sample_count += 1
                    csv_file.flush()

    except KeyboardInterrupt:
        print("Stopping capture.")

    if pending:
        print(
            f"Warning: discarded {len(pending)} trailing byte(s) that did not "
            "complete a two-channel sample pair."
        )
    print(f"Saved {sample_count} sample pairs to {output_path}")


if __name__ == "__main__":
    receive_data()
