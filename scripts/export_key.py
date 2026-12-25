"""Print a SHA-256 hash of the files that the browser export reads.

``make export-key`` gives this script the files of ``EXPORT_INPUTS`` in the
Makefile.  The CI workflows key their cache of the export on the hash, so the
cache follows the same files as the stamp that ``make export`` checks.  The
hash covers the path and the bytes of each file, in sorted path order, so it
does not depend on the order of the arguments or on file times.

One file is an exception: ``src/hifuku/_version.py``.  hatch-vcs writes the
commit into the version (for example ``0.30.1.dev152+g3c0eed06f``), so the
bytes of this file change at each commit.  The export embeds only the release
part of the version (``0.30.1``), and the hash covers only that part.

    python scripts/export_key.py FILE...
"""
from __future__ import annotations

import hashlib
import re
import runpy
import sys
from pathlib import Path

#: The file that hatch-vcs writes, with the commit in the version.
VERSION_FILE = "src/hifuku/_version.py"


def release_of(version: str) -> str:
    """Return the release part of a version: ``0.29.1`` of ``0.29.1.dev3+g1a2b3c4``.

    The rule is the same as ``releaseOf`` in docs/app/backend.js.
    """
    match = re.match(r"\d+(\.\d+)*", version)
    return match.group(0) if match else version


def _content(path: str) -> bytes:
    if Path(path).as_posix().endswith(VERSION_FILE):
        return release_of(str(runpy.run_path(path)["__version__"])).encode()
    return Path(path).read_bytes()


def export_key(paths: list[str]) -> str:
    """Return the hex SHA-256 of each path and its content, in sorted order.

    The content of the version file is the release part of its version.
    """
    digest = hashlib.sha256()
    for path in sorted(set(paths)):
        digest.update(path.encode() + b"\0")
        digest.update(hashlib.sha256(_content(path)).digest())
    return digest.hexdigest()


if __name__ == "__main__":
    print(export_key(sys.argv[1:]))
