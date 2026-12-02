from __future__ import annotations

"""Remove generated caches and OS metadata from the release tree."""

import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CACHE_DIRECTORY_NAMES = {
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
}
STRAY_FILE_NAMES = {".DS_Store", "Thumbs.db"}
STRAY_SUFFIXES = {".pyc", ".pyo"}


def is_within_root(path: Path) -> bool:
    try:
        path.resolve().relative_to(ROOT.resolve())
        return True
    except ValueError:
        return False


def main() -> None:
    directories = sorted(
        (
            path
            for path in ROOT.rglob("*")
            if path.is_dir() and path.name in CACHE_DIRECTORY_NAMES
        ),
        key=lambda path: len(path.parts),
        reverse=True,
    )
    files = [
        path
        for path in ROOT.rglob("*")
        if path.is_file()
        and (path.name in STRAY_FILE_NAMES or path.suffix.lower() in STRAY_SUFFIXES)
    ]
    for path in files:
        if not is_within_root(path):
            raise RuntimeError(f"Refusing to delete outside release root: {path}")
        path.unlink()
    for path in directories:
        if not is_within_root(path) or path.name not in CACHE_DIRECTORY_NAMES:
            raise RuntimeError(f"Refusing to delete unexpected directory: {path}")
        shutil.rmtree(path)
    print({"removed_directories": len(directories), "removed_files": len(files)})


if __name__ == "__main__":
    main()
