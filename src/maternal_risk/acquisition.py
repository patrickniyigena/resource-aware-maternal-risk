"""Checksum-verified downloads pinned by data/manifest.json."""
import hashlib
import json
from pathlib import Path
import requests
from .data import ROOT

def verify_file(path, entry):
    blob = Path(path).read_bytes()
    algorithm, expected = entry["source_checksum"].split(":", 1)
    if len(blob) != entry["bytes"] or hashlib.sha256(blob).hexdigest() != entry["sha256"] or hashlib.new(algorithm, blob).hexdigest() != expected:
        raise ValueError(f"Checksum/size mismatch: {path}")
    return True

def acquire(root=ROOT):
    root = Path(root)
    manifest = json.loads((root / "data/manifest.json").read_text(encoding="utf-8"))
    for entry in manifest["files"]:
        path = root / entry["path"]
        if path.exists():
            verify_file(path, entry)
            print(f"Verified existing {entry['path']}")
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        response = requests.get(entry["url"], timeout=(20, 120))
        response.raise_for_status()
        temporary = path.with_suffix(path.suffix + ".part")
        try:
            temporary.write_bytes(response.content)
            verify_file(temporary, entry)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
        print(f"Downloaded and verified {entry['path']}")
