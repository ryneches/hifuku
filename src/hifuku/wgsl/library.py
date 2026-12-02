"""WGSL source files of the survey engine, assembled with their dependencies."""
from __future__ import annotations

from importlib.resources import files

# Each file and the files whose functions it calls.
_DEPENDS = {"u64": (), "xoroshiro": ("u64",), "splits": ("u64",),
            "split_search": ("splits",)}


def library(*names: str) -> str:
    """Return the WGSL source of ``names`` and their dependencies, each once.

    A dependency comes before every file that uses it.

    Raises
    ------
    KeyError
        If a name is not a file this module knows.
    """
    ordered: list[str] = []

    def visit(name):
        if name in ordered:
            return
        for dependency in _DEPENDS[name]:
            visit(dependency)
        ordered.append(name)

    for name in names:
        visit(name)
    return "\n".join((files("hifuku.wgsl") / f"{name}.wgsl").read_text(encoding="utf-8")
                     for name in ordered)
