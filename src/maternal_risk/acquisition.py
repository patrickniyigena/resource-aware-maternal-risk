"""Download pinned source files and verify their publisher checksums."""

import hashlib
import json
import logging
from pathlib import Path
from typing import TypedDict

import requests

from maternal_risk.data import ROOT

LOGGER = logging.getLogger(__name__)


class FileChecksum(TypedDict):
    """Expected byte count and digests for an immutable source file."""

    bytes: int
    sha256: str
    source_checksum: str


def verify_file(path: Path, entry: FileChecksum) -> bool:
    """Verify a file against both recorded and publisher checksums.

    Args:
        path: Local source file to read.
        entry: Expected size, SHA-256, and algorithm-prefixed source digest.

    Returns:
        True when all checks match.

    Raises:
        OSError: If the file cannot be read.
        ValueError: If a size/digest differs or a digest format is invalid.
    """
    blob = path.read_bytes()
    algorithm, expected = entry["source_checksum"].split(":", 1)
    checks = (
        len(blob) == entry["bytes"],
        hashlib.sha256(blob).hexdigest() == entry["sha256"],
        hashlib.new(algorithm, blob).hexdigest() == expected,
    )
    if not all(checks):
        raise ValueError(f"Checksum/size mismatch: {path}")
    return True


def acquire(root: Path = ROOT) -> None:
    """Download or verify each file pinned in data/manifest.json.

    Existing files are never overwritten. Downloads are verified before
    being moved into place; partial files are removed after failure.

    Args:
        root: Repository root containing the trusted project manifest.

    Raises:
        OSError: If the manifest or destination cannot be read/written.
        ValueError: If JSON or file verification fails.
        requests.RequestException: If the remote request fails.
    """
    manifest = json.loads(
        (root / "data/manifest.json").read_text(encoding="utf-8")
    )
    for entry in manifest["files"]:
        path = root / entry["path"]
        if path.exists():
            verify_file(path, entry)
            LOGGER.info("Verified existing %s", entry["path"])
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".part")
        try:
            with requests.get(entry["url"], timeout=(20, 120)) as response:
                response.raise_for_status()
                temporary.write_bytes(response.content)
            verify_file(temporary, entry)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
        LOGGER.info("Downloaded and verified %s", entry["path"])
