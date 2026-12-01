from contextlib import redirect_stdout
from io import StringIO
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from src.transfer import download_recording
from src.validation import validate_recording
from run_trial import select_csv_recording
from src.recordings import find_csv_recordings


class _DownloadResponse:
    def raise_for_status(self):
        pass

    def iter_content(self, chunk_size):
        yield b"recording contents"

    def close(self):
        pass


class _DownloadSession:
    def __enter__(self):
        return self

    def __exit__(self, exception_type, exception, traceback):
        return False

    def get(self, url, stream, timeout):
        return _DownloadResponse()


class TestRecordingPaths(unittest.TestCase):
    def test_download_places_companion_logs_in_separate_directory(self):
        filename = "data_file_2026-10-29_20-43-01.bin"
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            data_dir = root / "data"
            log_dir = root / "recording_logs"
            with patch("src.transfer.requests.Session", return_value=_DownloadSession()):
                downloaded = download_recording(
                    f"https://example.test/{filename}",
                    data_dir,
                    log_dir,
                )

        self.assertEqual(downloaded[0].parent, data_dir)
        self.assertEqual(downloaded[1].parent, log_dir)
        self.assertEqual(downloaded[2].parent, log_dir)
        self.assertEqual(downloaded[1].name, filename + ".log")
        self.assertEqual(downloaded[2].name, filename + ".log.lost")

    def test_validation_reads_companion_logs_from_the_separate_directory(self):
        filename = "data_file_2026-10-29_20-43-01.bin"
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            data_dir = root / "data"
            log_dir = root / "recording_logs"
            data_dir.mkdir()
            log_dir.mkdir()
            bin_path = data_dir / filename
            csv_path = data_dir / f"{Path(filename).stem}.csv"
            bin_path.write_bytes(b"binary")
            csv_path.write_text("sample data", encoding="utf-8")
            (log_dir / f"{filename}.log").write_text(
                "\n".join(
                    [
                        "Lost data during transfer by UDP network: 0",
                        "Lost data due to file write buffer overflow: 0",
                        "Loss of data due to lack of memory: 0",
                    ]
                ),
                encoding="utf-8",
            )
            (log_dir / f"{filename}.log.lost").write_text(
                "Get: 1 (0)",
                encoding="utf-8",
            )

            report = validate_recording(
                bin_path=bin_path,
                csv_path=csv_path,
                sampling_rate_hz=20_000,
                recording_log_dir=log_dir,
            )

        self.assertEqual(report["warnings"], [])
        self.assertEqual(report["segment_lost_samples"], 0)

    def test_csv_picker_orders_most_recent_file_first(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            data_dir = root / "data"
            test_dir = root / "Test3NormalLeak"
            data_dir.mkdir()
            test_dir.mkdir()
            older = data_dir / "data_file_2026-10-29_19-52-59.csv"
            newer = test_dir / "data_file_2026-10-29_20-05-11.csv"
            older.touch()
            newer.touch()
            os.utime(older, (1000, 1000))
            os.utime(newer, (2000, 2000))

            recordings = find_csv_recordings(root)
            with patch("builtins.input", return_value=""), redirect_stdout(
                StringIO()
            ):
                selected = select_csv_recording(root)

        self.assertEqual(recordings, [newer.resolve(), older.resolve()])
        self.assertEqual(selected, newer.resolve())


if __name__ == "__main__":
    unittest.main()
