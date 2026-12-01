"""Discover CSV recordings available to the terminal runner and web app."""

from pathlib import Path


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
