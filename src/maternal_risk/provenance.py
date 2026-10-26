"""Portable fingerprints for Git-controlled text, not raw data files."""

import hashlib
from pathlib import Path


def text_sha256(path: Path) -> str:
    """Hash repository text with CRLF normalized to LF.

    Args:
        path: Code, configuration, or aggregate JSON text file.

    Returns:
        SHA-256 of the text bytes with portable line endings. Raw source
        files and prepared CSV artifacts must use byte-exact hashes instead.
    """
    return hashlib.sha256(
        path.read_bytes().replace(b"\r\n", b"\n")
    ).hexdigest()
