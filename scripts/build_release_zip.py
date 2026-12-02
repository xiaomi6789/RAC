from __future__ import annotations

"""Build a deterministic RAC supplement ZIP with portable member names."""

import argparse
import hashlib
import zipfile
from pathlib import Path, PurePosixPath


EXCLUDED_DIRECTORY_NAMES = {
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
}
EXCLUDED_FILE_NAMES = {".DS_Store", "Thumbs.db"}
EXCLUDED_SUFFIXES = {".pyc", ".pyo"}
FIXED_TIMESTAMP = (2026, 7, 26, 0, 0, 0)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def release_files(root: Path) -> list[Path]:
    files: list[Path] = []
    for path in root.rglob("*"):
        relative = path.relative_to(root)
        if any(part in EXCLUDED_DIRECTORY_NAMES for part in relative.parts):
            continue
        if path.is_symlink():
            raise RuntimeError(f"Symlinks are not permitted in the release: {relative}")
        if path.is_file():
            if path.name in EXCLUDED_FILE_NAMES or path.suffix.lower() in EXCLUDED_SUFFIXES:
                continue
            files.append(path)
    return sorted(files, key=lambda path: path.relative_to(root).as_posix())


def validate_member(name: str, expected_root: str) -> None:
    if "\\" in name:
        raise RuntimeError(f"ZIP member contains a backslash: {name!r}")
    member = PurePosixPath(name)
    if member.is_absolute() or ".." in member.parts:
        raise RuntimeError(f"ZIP member is absolute or traverses upward: {name!r}")
    if not member.parts or member.parts[0] != expected_root:
        raise RuntimeError(f"ZIP member lacks the expected root directory: {name!r}")
    if ":" in member.parts[0]:
        raise RuntimeError(f"ZIP member contains a drive prefix: {name!r}")


def build_zip(root: Path, output: Path) -> None:
    root = root.resolve(strict=True)
    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    files = release_files(root)
    if not files:
        raise RuntimeError(f"No release files found under {root}")

    with zipfile.ZipFile(
        output,
        mode="w",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=9,
        allowZip64=True,
        strict_timestamps=False,
    ) as archive:
        for path in files:
            relative = path.relative_to(root)
            member_name = (PurePosixPath(root.name) / PurePosixPath(relative.as_posix())).as_posix()
            validate_member(member_name, root.name)
            info = zipfile.ZipInfo(member_name, date_time=FIXED_TIMESTAMP)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            info.create_system = 3
            archive.writestr(info, path.read_bytes(), compresslevel=9)

    with zipfile.ZipFile(output, mode="r") as archive:
        names = archive.namelist()
        if len(names) != len(files) or len(names) != len(set(names)):
            raise RuntimeError("ZIP member count or uniqueness check failed")
        for name in names:
            validate_member(name, root.name)
        bad = archive.testzip()
        if bad is not None:
            raise RuntimeError(f"ZIP CRC test failed for {bad}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Release directory to archive.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output ZIP; defaults to a sibling named after the release root.",
    )
    args = parser.parse_args()
    output = args.output or args.root.parent / f"{args.root.name}.zip"
    build_zip(args.root, output)
    print(
        {
            "zip": str(output.resolve()),
            "bytes": output.stat().st_size,
            "sha256": sha256(output),
        }
    )


if __name__ == "__main__":
    main()
