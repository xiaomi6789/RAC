from __future__ import annotations

"""Regenerate checkpoint and release SHA-256 manifests."""

import hashlib
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT_NAMES = (
    "rac_lsui_test400.pth",
    "rac_uieb_test90.pth",
    "rac_random_init_seed20260627.pth",
)
EXCLUDED_DIRECTORY_NAMES = {
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
}
EXCLUDED_FILE_NAMES = {
    "RELEASE_SHA256.txt",
    ".DS_Store",
    "Thumbs.db",
}
EXCLUDED_SUFFIXES = {".pyc", ".pyo"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_checkpoint_manifest() -> None:
    lines = [
        f"{sha256(ROOT / 'checkpoints' / name)}  checkpoints/{name}"
        for name in CHECKPOINT_NAMES
    ]
    (ROOT / "CHECKSUMS_SHA256.txt").write_text(
        "\n".join(lines) + "\n",
        encoding="ascii",
    )


def write_release_manifest() -> None:
    files: list[Path] = []
    for path in ROOT.rglob("*"):
        relative = path.relative_to(ROOT)
        if any(part in EXCLUDED_DIRECTORY_NAMES for part in relative.parts):
            continue
        if not path.is_file():
            continue
        if path.name in EXCLUDED_FILE_NAMES or path.suffix.lower() in EXCLUDED_SUFFIXES:
            continue
        files.append(path)
    lines = [
        f"{sha256(path)}  {path.relative_to(ROOT).as_posix()}"
        for path in sorted(files, key=lambda item: item.relative_to(ROOT).as_posix())
    ]
    (ROOT / "RELEASE_SHA256.txt").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    write_checkpoint_manifest()
    write_release_manifest()
    print(
        {
            "checkpoint_manifest": str(ROOT / "CHECKSUMS_SHA256.txt"),
            "release_manifest": str(ROOT / "RELEASE_SHA256.txt"),
        }
    )


if __name__ == "__main__":
    main()
