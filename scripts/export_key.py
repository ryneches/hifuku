"""Print a SHA-256 hash of the files that the browser export reads.

``make export-key`` gives this script the files of ``EXPORT_INPUTS`` in the
Makefile.  The CI workflows key their cache of the export on the hash, so the
cache follows the same files as the stamp that ``make export`` checks.  The
hash covers the path and the bytes of each file, in sorted path order, so it
does not depend on the order of the arguments or on file times.

    python scripts/export_key.py FILE...
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path


def export_key(paths: list[str]) -> str:
    """Return the hex SHA-256 of each path and its bytes, in sorted order."""
    digest = hashlib.sha256()
    for path in sorted(set(paths)):
        digest.update(path.encode() + b"\0")
        digest.update(hashlib.sha256(Path(path).read_bytes()).digest())
    return digest.hexdigest()


if __name__ == "__main__":
    print(export_key(sys.argv[1:]))
