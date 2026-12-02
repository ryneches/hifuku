"""Many typed arrays in one storage buffer.

A browser allows 8 storage buffers for each shader stage by default, and the
survey kernels read far more arrays than that.  :func:`pack` lays the arrays
one after another in one buffer of 32-bit words, each from a multiple of 4
words, and records where each starts.  :func:`wgsl_offsets` gives the starts
as WGSL constants, and a kernel reads an element with a bitcast:
``bitcast<f32>(data[IN_LENGTHS + i])``, or ``vec2<u32>(data[IN_KEYS + 2u * i],
data[IN_KEYS + 2u * i + 1u])`` for a 64-bit key, low word first.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")

# The 32-bit words of one element of each type a packed buffer holds.
_WORDS = {np.dtype(np.float32): 1, np.dtype(np.int32): 1,
          np.dtype(np.uint32): 1, np.dtype(np.uint64): 2}
# Each array starts on a multiple of this many words, 16 bytes.
_ALIGN = 4


@dataclass(frozen=True)
class Slot:
    """Where one array starts in a packed buffer, in 32-bit words, and its type."""

    offset: int
    dtype: np.dtype
    shape: tuple


@dataclass(frozen=True)
class Packed:
    """The words of a packed buffer and the slot of each array in it."""

    words: np.ndarray
    layout: dict


def pack(arrays: dict) -> Packed:
    """Lay ``arrays`` one after another in one buffer of 32-bit words.

    Each array starts on a multiple of 4 words.  A uint64 element takes two
    words, the low word first.  A name becomes part of a WGSL constant, so it
    must be an identifier, and two names may not differ only in case.

    Raises
    ------
    ValueError
        If an array's type is not float32, int32, uint32 or uint64, if a name
        is not an identifier, or if two names give the same constant.
    """
    seen = {}
    for name in arrays:
        if not _IDENTIFIER.match(name):
            raise ValueError(f"array name {name!r} is not an identifier, so it cannot "
                             f"name a WGSL constant.")
        if name.upper() in seen:
            raise ValueError(f"array names {seen[name.upper()]!r} and {name!r} give the "
                             f"same constant.")
        seen[name.upper()] = name
    layout, parts, offset = {}, [], 0
    for name, array in arrays.items():
        shape = np.shape(array)            # np.ascontiguousarray makes 0-d 1-d
        array = np.ascontiguousarray(array)
        if array.dtype not in _WORDS:
            raise ValueError(f"array {name!r} is {array.dtype}; a packed buffer holds "
                             f"float32, int32, uint32 and uint64.")
        words = array.view(np.uint32).ravel() if array.size else np.zeros(0, np.uint32)
        layout[name] = Slot(offset, array.dtype, shape)
        padded = -(-words.size // _ALIGN) * _ALIGN
        parts.append(np.concatenate([words, np.zeros(padded - words.size, np.uint32)]))
        offset += padded
    words = np.concatenate(parts) if parts else np.zeros(0, np.uint32)
    if words.size == 0:
        words = np.zeros(_ALIGN, np.uint32)        # a binding may not be empty
    return Packed(words, layout)


def unpack(packed: Packed, name: str) -> np.ndarray:
    """Return array ``name`` from a packed buffer, as :func:`pack` received it."""
    slot = packed.layout[name]
    count = int(np.prod(slot.shape, dtype=np.int64)) * _WORDS[slot.dtype]
    words = packed.words[slot.offset:slot.offset + count]
    return words.view(slot.dtype).reshape(slot.shape).copy()


def wgsl_offsets(packed: Packed, prefix: str) -> str:
    """Return the start of each array as a WGSL constant, in words."""
    return "".join(f"const {prefix}_{name.upper()}: u32 = {slot.offset}u;\n"
                   for name, slot in packed.layout.items())
