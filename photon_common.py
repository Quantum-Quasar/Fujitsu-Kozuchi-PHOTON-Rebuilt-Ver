"""Zero-dependency shared constants and hashing utilities for PHOTON."""
import hashlib
import os
from pathlib import Path

PORTABLE = "photon-hiergen-portable-v1"
DEFAULT_WORKER = (
    Path(__file__).resolve().parent
    / ".build"
    / ("photon-core.exe" if os.name == "nt" else "photon-core")
)


def digest(path):
    """Compute the lowercase SHA-256 hex digest of a file using stdlib file_digest."""
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()
