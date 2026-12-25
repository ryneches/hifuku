"""xoroshiro128+, as the CUDA engine draws it, on the host in Python integers.

The CUDA engine advances one xoroshiro128+ generator per walker with Numba's
``xoroshiro128p_next``, and seeds them with Numba's
``create_xoroshiro128p_states``: SplitMix64 of the seed gives both words of
walker 0, and each later walker is the one before it advanced 2^64 steps by
the jump polynomial.  This module repeats that in Python integers, so that the
WGSL engine can seed its walkers on a host without CUDA, and so that tests can
check the WGSL kernels word for word.

Ref: blackman2021scrambled (xoroshiro128+, its jump polynomial).
"""
from __future__ import annotations

import operator

import numpy as np

from hifuku.precision.formats import UNIT_FLOAT32_SCALE

_MASK = (1 << 64) - 1
# The jump polynomial that advances a state 2^64 steps, as Numba holds it.
_JUMP = (0xBEAC0467EBA5FACB, 0xD86B048B86AA9922)
_UNIT = np.float32(UNIT_FLOAT32_SCALE)


def _rotl(x: int, k: int) -> int:
    return ((x << k) | (x >> (64 - k))) & _MASK


def next_word(state: list) -> int:
    """Return the next 64-bit word and advance ``state``, a list ``[s0, s1]``."""
    s0, s1 = state
    result = (s0 + s1) & _MASK
    s1 ^= s0
    state[0] = _rotl(s0, 55) ^ s1 ^ ((s1 << 14) & _MASK)
    state[1] = _rotl(s1, 36)
    return result


def jump(state: list) -> None:
    """Advance ``state`` by 2^64 steps."""
    s0 = s1 = 0
    for word in _JUMP:
        for bit in range(64):
            if word & (1 << bit):
                s0 ^= state[0]
                s1 ^= state[1]
            next_word(state)
    state[0], state[1] = s0, s1


def _splitmix64(seed: int) -> int:
    z = (seed + 0x9E3779B97F4A7C15) & _MASK
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK
    return z ^ (z >> 31)


def initial_states(n: int, seed: int) -> np.ndarray:
    """Return the states of ``n`` walkers, as Numba seeds them, uint64 ``(n, 2)``.

    Column 0 is ``s0`` and column 1 is ``s1``, the layout in which the CUDA
    engine saves its states in a checkpoint.  The seed wraps to 64 bits.

    Numba's own CPU seeding does the work when its CUDA module imports, which
    needs no GPU.  Otherwise :func:`initial_states_reference` does, in Python
    integers, several hundred times more slowly.
    """
    word = operator.index(seed) & _MASK
    try:
        from numba.cuda.random import init_xoroshiro128p_states_cpu, xoroshiro128p_dtype
    except Exception:
        return initial_states_reference(n, word)
    states = np.empty(n, dtype=xoroshiro128p_dtype)
    # Numba takes the seed as a signed 64-bit integer and converts it back.
    init_xoroshiro128p_states_cpu(states, word - (1 << 64) if word >> 63 else word, 0)
    return np.stack([states["s0"], states["s1"]], axis=1)


def initial_states_reference(n: int, seed: int) -> np.ndarray:
    """The states of :func:`initial_states`, computed in Python integers."""
    out = np.empty((n, 2), dtype=np.uint64)
    # A NumPy integer seed becomes a Python int first, so that the wrap to 64
    # bits neither overflows a fixed-width type nor warns.
    z = _splitmix64(operator.index(seed) & _MASK)
    state = [z, z]
    for m in range(n):
        if m:
            jump(state)
        out[m] = state
    return out


def uniform_float32(word: int) -> np.float32:
    """The uniform in [0, 1) that the CUDA engine draws from one word.

    The top 24 bits times 2^-24.  Both steps are exact in float32.
    """
    return np.float32(word >> 40) * _UNIT
