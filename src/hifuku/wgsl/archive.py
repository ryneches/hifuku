"""The elite pool of a survey on a WebGPU device.

:class:`WgslArchive` keeps a survey's elite pool, its candidate buffers and
its counters on the device, and gives the operations of
:mod:`hifuku.gpu_archive`: place a batch of candidates, tally their moves, and
read the slot count, the dropped cells, the smallest elite and the counters.
From the same candidates it gives the same pool, outcomes, tally, best and
smallest fitness as the CUDA pool.  Its gain counter is the exact sum of the
fixed-point gains.  It equals the CUDA float64 counter when both start at
zero, :func:`hifuku.precision.gain_is_exact` holds for every improvement and
the sum of the absolute gains stays below ``2^33``.  Elsewhere it is within
:func:`hifuku.precision.gain_error` of it.

WGSL has 32-bit atomics only and a browser allows 8 storage buffers to a
kernel, so the scalars of a candidate and of a slot are packed into one buffer
each, and each 64-bit counter is a pair of words.  A residual is stored as a
float-float pair, as the WGSL placement gives it.

This module needs the extra ``hifuku[wgsl]``.
"""
from __future__ import annotations

import math
import re
from functools import lru_cache
from importlib.resources import files

import numpy as np

from hifuku.constants import GAIN_FIXED_BITS, MOVE_COUNTERS, WGSL_WORKGROUP_SIZE
from hifuku.walk_state import EMPTY_FITNESS
from hifuku.wgsl.arithmetic import Arithmetic, wgsl_source
from hifuku.wgsl.library import atomic_i64_source, library, wgsl_f32
from hifuku.wgsl.resident import Resident, Step

#: The move types of the walk: prune-regraft, interchange, slide and scale.
N_MOVE_TYPES = 4
_EMPTY_CELL = -1
#: A candidate whose fitness is at or below this was rejected by the gate.
_GATE = float(np.float32(-1.0e29))
# Words of the per-candidate fields, in units of the candidate count.
# A place is three float-float pairs in the order placement writes them,
# lambda1, lambda2, z: six words.
_CAND_FIELDS = (("C_NICHE", 1), ("C_FIT", 1), ("C_PLACE", 6), ("C_SLOT", 1),
                ("C_OUTCOME", 1), ("C_GAIN", 2), ("C_MOVE", 1), ("C_FLAG", 1),
                ("C_PARENT_FIT", 1))
_POOL_FIELDS = (("P_FIT", 1), ("P_NICHE", 1), ("P_PLACE", 6))


def _place_words(places) -> np.ndarray:
    """The words of float64 places ``(z, lambda1, lambda2)``, one row each, as
    the device stores them: float-float pairs in the order lambda1, lambda2,
    z."""
    ordered = np.asarray(places, dtype=np.float64)[:, [1, 2, 0]]
    hi = ordered.astype(np.float32)
    lo = (ordered - hi.astype(np.float64)).astype(np.float32)
    return np.stack([hi, lo], axis=2).reshape(-1).view(np.uint32)


def _places_of(words) -> np.ndarray:
    """Float64 places ``(z, lambda1, lambda2)``, one row each, from the
    device's words (``_place_words``)."""
    pairs = np.asarray(words).view(np.float32).reshape(-1, 3, 2).astype(np.float64)
    ordered = pairs[:, :, 0] + pairs[:, :, 1]
    return ordered[:, [2, 0, 1]]
# The scalar words of the stats buffer, then the 64-bit counters as pairs.
_S_SLOTS, _S_DROPPED, _S_BEST, _S_MIN = 0, 1, 2, 3
_GAIN_PAIR, _MOVES_PAIR = 2, 3

# The buffers of each kernel, in binding order, with their access.
_KERNELS = {
    "claim": (("cand", "read"), ("slot_map", "atomic_i32"), ("pool", "read_write"),
              ("stats", "atomic"), ("params", "read")),
    "resolve": (("cand", "read_write"), ("slot_map", "atomic_i32"), ("params", "read")),
    "seed_winners": (("cand", "read"), ("pool", "read"), ("winners", "atomic"),
                     ("params", "read")),
    "best_fitness": (("cand", "read"), ("winners", "atomic"), ("params", "read")),
    "best_index": (("cand", "read"), ("pool", "read"), ("winners", "atomic"),
                   ("params", "read")),
    "write_winners": (("cand", "read_write"), ("pool", "read_write"),
                      ("winners", "atomic"), ("stats", "atomic"), ("params", "read")),
    "copy_states": (("cand", "read"), ("cand_state", "read"),
                    ("pool_state", "read_write"), ("winners", "atomic"),
                    ("params", "read")),
    "tally_moves": (("cand", "read"), ("stats", "atomic"), ("parent_niche", "read"),
                    ("params", "read")),
    "smallest_elite": (("pool", "read"), ("stats", "atomic"), ("params", "read")),
}
_ELEMENT = {"cand": "u32", "pool": "u32", "cand_state": "f32", "pool_state": "f32",
            "params": "u32", "parent_niche": "i32"}
_PLACEMENT = ("claim", "resolve", "seed_winners", "best_fitness", "best_index",
              "write_winners", "copy_states")


@lru_cache(maxsize=None)
def _sections() -> dict:
    text = (files("hifuku.wgsl") / "archive.wgsl").read_text(encoding="utf-8")
    parts = re.split(r"^// @section (\w+)\n", text, flags=re.M)
    return dict(zip(parts[1::2], parts[2::2]))


def _declaration(binding: int, name: str, access: str) -> str:
    if access == "atomic":
        kind, mode = "array<atomic<u32>>", "read_write"
    elif access == "atomic_i32":
        kind, mode = "array<atomic<i32>>", "read_write"
    else:
        kind, mode = f"array<{_ELEMENT[name]}>", access
    return f"@group(0) @binding({binding}) var<storage, {mode}> {name}: {kind};\n"


def _layout(fields, count):
    offsets, at = {}, 0
    for name, words in fields:
        offsets[name] = at
        at += words * count
    return offsets, at


def parent_threshold(best: float, top_band: float) -> np.float32:
    """The float32 form of the test ``parent >= best - top_band``.

    The CUDA tally makes the test in float64.  For a float32 parent fitness
    it holds exactly when the parent is at or above the smallest float32 at
    or above ``best - top_band``, which this returns.  With no finite band,
    every parent passes, and this returns ``-inf``.  A threshold of zero is
    returned as ``-0``, so that the device, which compares ordered words in
    which ``-0`` lies below ``+0``, passes a parent of either zero, as the
    float comparison does.
    """
    if not math.isfinite(top_band):
        return np.float32(-np.inf)
    exact = float(best) - float(top_band)
    t = np.float32(exact)
    if float(t) < exact:
        t = np.nextafter(t, np.float32(np.inf))
    if t == 0:
        t = np.float32(-0.0)
    return t


def _unordered(word: int) -> float:
    """The float32 that ``ordered_u32`` maps to ``word``."""
    bits = word ^ (0x80000000 if word >> 31 else 0xFFFFFFFF)
    return float(np.array(bits, dtype=np.uint32).view(np.float32))


def _same_length(n: int, **arrays) -> None:
    """Refuse a field of a batch whose length is not the batch's.  A short
    field would leave the previous batch's values in the buffer."""
    for name, array in arrays.items():
        if len(array) != n:
            raise ValueError(f"the {name.replace('_', ' ')} array holds "
                             f"{len(array)} values, and the batch holds {n}")


def _i64(words: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(words, dtype=np.uint32).view(np.int64)


class WgslArchive:
    """An elite pool and its candidate buffers on the WebGPU device.

    ``n_niche`` cells index ``capacity`` pool slots, each of which holds a
    flat tree state of ``state_dim`` float32 values.  A batch holds at most
    ``n_cand`` candidates.
    """

    def __init__(self, n_niche: int, capacity: int, state_dim: int, n_cand: int,
                 arithmetic: Arithmetic | None = None):
        if arithmetic is None:
            from hifuku.wgsl.likelihood import choose_arithmetic
            arithmetic = choose_arithmetic()
        self.arithmetic = arithmetic
        self.n_niche, self.capacity = int(n_niche), int(capacity)
        self.state_dim, self.n_cand = int(state_dim), int(n_cand)
        self._cand, cand_words = _layout(_CAND_FIELDS, self.n_cand)
        self._pool, pool_words = _layout(_POOL_FIELDS, self.capacity)
        self._count = 0
        self._check_sizes(cand_words, pool_words)
        self.resident = r = Resident()
        try:
            r.alloc("cand", np.uint32, (cand_words,))
            r.alloc("cand_state", np.float32, (self.n_cand * self.state_dim,))
            r.alloc("pool", np.uint32, (pool_words,))
            r.write("pool", np.full(self.capacity, EMPTY_FITNESS,
                                    np.float32).view(np.uint32), self._pool["P_FIT"])
            r.write("pool", np.full(self.capacity, -1, np.int32).view(np.uint32),
                    self._pool["P_NICHE"])
            r.alloc("pool_state", np.float32, (self.capacity * self.state_dim,))
            r.alloc("slot_map", np.int32, (self.n_niche,), fill=_EMPTY_CELL)
            r.alloc("winners", np.uint32, (2 * self.capacity,))
            n_stats = 2 * (_MOVES_PAIR + N_MOVE_TYPES * len(MOVE_COUNTERS))
            r.alloc("stats", np.uint32, (n_stats,))
        except BaseException:
            # A device that ran out of memory partway gets back what it gave.
            r.release()
            raise
        self._sources = {name: self._source(name) for name in _KERNELS}

    def _check_sizes(self, cand_words: int, pool_words: int) -> None:
        """Refuse a pool whose buffers one binding cannot hold.

        A device would refuse such a binding only at the first placement.  The
        CUDA pool sizes its capacity from free memory, so a capacity carried
        over from it can pass this limit, which a browser sets at 128 MiB.
        """
        from hifuku.wgsl.device import buffer_limit, storage_limit

        limit = min(storage_limit(), buffer_limit())
        sizes = {
            f"the tree states of a capacity of {self.capacity} slots":
                4 * self.capacity * self.state_dim,
            f"the tree states of a batch of {self.n_cand} candidates":
                4 * self.n_cand * self.state_dim,
            f"the {self.n_niche} cells of the niche index": 4 * self.n_niche,
            "the candidate fields": 4 * cand_words,
            "the slot fields": 4 * pool_words,
        }
        for what, nbytes in sizes.items():
            if nbytes > limit:
                raise ValueError(
                    f"{what} need {nbytes} bytes, and one storage binding on "
                    f"this device holds {limit}.  Lower the capacity or the "
                    f"batch, or coarsen the cell.")

    def _source(self, name: str) -> str:
        consts = {**self._cand, **self._pool,
                  "W_FIT": 0, "W_INDEX": self.capacity, "CAP": self.capacity,
                  "SDIM": self.state_dim, "WORKGROUP": WGSL_WORKGROUP_SIZE,
                  "S_SLOTS": _S_SLOTS, "S_DROPPED": _S_DROPPED, "S_BEST": _S_BEST,
                  "S_MIN": _S_MIN, "GAIN_PAIR": _GAIN_PAIR,
                  "MOVES_PAIR": _MOVES_PAIR, "N_COUNTERS": len(MOVE_COUNTERS)}
        header = "".join(f"const {k}: u32 = {v}u;\n" for k, v in consts.items())
        header += (f"const GATE: f32 = {wgsl_f32(_GATE)};\n"
                   f"const GAIN_SCALE: f32 = {wgsl_f32(2.0 ** GAIN_FIXED_BITS)};\n"
                   f"const EMPTY_CELL: i32 = {_EMPTY_CELL};\n"
                   f"const NO_ROOM: i32 = -2;\n")
        buffers = _KERNELS[name]
        decls = "".join(_declaration(i, b, a) for i, (b, a) in enumerate(buffers))
        uses_ff = name == "write_winners"
        prelude = "ff_prelude();\n    " if uses_ff else ""
        parts = [wgsl_source(self.arithmetic)] if uses_ff else []
        parts += [library("u64", "counters"), header, decls]
        if any(b == "stats" for b, _ in buffers):
            parts.append(atomic_i64_source("stats"))
        if any(b == "cand" for b, _ in buffers):
            parts.append(_sections()["common"])
        else:
            parts.append(_sections()["common"].split("fn cand_fit")[0])
        parts.append(_sections()["gate"])
        parts.append(_sections()[name])
        parts.append(f"""
@compute @workgroup_size({WGSL_WORKGROUP_SIZE})
fn main(@builtin(global_invocation_id) id: vec3<u32>,
        @builtin(num_workgroups) groups: vec3<u32>) {{
    {prelude}{name}(invocation(id, groups));
}}
""")
        return "\n".join(parts)

    def _step(self, name: str, invocations: int, params, extra=()):
        groups = self.resident.grid(max(1, -(-invocations // WGSL_WORKGROUP_SIZE)))
        names = [b for b, _ in _KERNELS[name]]
        bindings = []
        for b in names:
            if b == "params":
                bindings.append(np.asarray(params, dtype=np.uint32))
            elif b == "parent_niche":
                bindings.append(np.asarray(extra, dtype=np.int32))
            else:
                bindings.append(b)
        arithmetic = self.arithmetic if name == "write_winners" else None
        return Step(self._sources[name], groups, tuple(bindings), name=name,
                    arithmetic=arithmetic)

    # -- placement ----------------------------------------------------------

    def write_candidates(self, niches, fits, states, places) -> None:
        """Copy a batch of candidates into the candidate buffers.

        ``places`` are float64 rows ``(z, lambda1, lambda2)``, stored as
        float-float pairs (``_place_words``).
        """
        niches = np.asarray(niches, dtype=np.int32)
        n = niches.size
        if n > self.n_cand:
            raise ValueError(f"a batch of {n} candidates exceeds the buffer of "
                             f"{self.n_cand}")
        fits = np.asarray(fits, np.float32)
        states = np.asarray(states, np.float32)
        places = np.asarray(places, dtype=np.float64)
        if places.ndim != 2 or places.shape[1] != 3:
            raise ValueError(f"the places have shape {places.shape}; each candidate "
                             f"needs one row (z, lambda1, lambda2)")
        _same_length(n, fitness=fits, place=places)
        if states.shape != (n, self.state_dim):
            raise ValueError(f"the states have shape {states.shape}, and a batch "
                             f"of {n} needs ({n}, {self.state_dim})")
        r, c = self.resident, self._cand
        r.write("cand", niches.view(np.uint32), c["C_NICHE"])
        r.write("cand", fits.view(np.uint32), c["C_FIT"])
        r.write("cand", _place_words(places), c["C_PLACE"])
        r.write("cand_state", states.reshape(-1))
        self._count = n

    def place(self, sink: int) -> None:
        """Merge the candidates in the buffers into the pool, in one submission."""
        self.resident.run(self.placement_steps(sink))

    def placement_steps(self, sink: int, count: int | None = None) -> list:
        """The dispatches that merge the candidates in the buffers into the pool,
        for a submission of the caller's.

        ``count`` is the number of candidates in the buffers, when a walk on
        the device wrote them; it then becomes the batch that
        :meth:`outcomes` and :meth:`tally_step` read.
        """
        if count is not None:
            if count > self.n_cand:
                raise ValueError(f"a batch of {count} candidates exceeds the buffer "
                                 f"of {self.n_cand}")
            self._count = int(count)
        params = (self._count, np.int32(sink).view(np.uint32))
        return [self._step(name, self._count * (WGSL_WORKGROUP_SIZE
                                                if name == "copy_states" else 1), params)
                for name in _PLACEMENT]

    def place_candidates(self, niches, fits, states, places, sink: int) -> None:
        """Copy a batch into the candidate buffers and place it."""
        self.write_candidates(niches, fits, states, places)
        self.place(sink)

    def outcomes(self) -> tuple:
        """``(outcome, gain)`` of each candidate of the last batch: int32 codes
        (0 nothing, 1 new niche, 2 improved) and int64 fixed-point gains."""
        r, c, n = self.resident, self._cand, self._count
        outcome = r.read("cand", c["C_OUTCOME"], c["C_OUTCOME"] + n).view(np.int32)
        gain = _i64(r.read("cand", c["C_GAIN"], c["C_GAIN"] + 2 * n))
        return outcome, gain

    def tally_moves(self, moves, flags, parent_fits, parent_niche, walk_steps: int,
                    n_side: int, best: float, top_band: float) -> None:
        """Add the last batch's outcomes to the move tally.

        ``moves``, ``flags`` and ``parent_fits`` belong to the candidates of
        the last batch; candidate ``i`` belongs to walker ``i // walk_steps``,
        whose parent niche is ``parent_niche[walker]``.
        """
        if self._count == 0:
            _same_length(0, move=moves, flag=flags, parent_fitness=parent_fits)
            return
        self.write_tally_fields(moves, flags, parent_fits)
        self.resident.run([self.tally_step(parent_niche, walk_steps, n_side, best,
                                           top_band)])

    def write_tally_fields(self, moves, flags, parent_fits) -> None:
        """Copy the move, flag and parent fitness of the last batch's candidates
        into the candidate buffer.  A walk on the device writes them itself."""
        r, c, n = self.resident, self._cand, self._count
        _same_length(n, move=moves, flag=flags, parent_fitness=parent_fits)
        r.write("cand", np.asarray(moves, np.int32).view(np.uint32), c["C_MOVE"])
        r.write("cand", np.asarray(flags, np.int32).view(np.uint32), c["C_FLAG"])
        r.write("cand", np.asarray(parent_fits, np.float32).view(np.uint32),
                c["C_PARENT_FIT"])

    def tally_step(self, parent_niche, walk_steps: int, n_side: int, best: float,
                   top_band: float) -> Step:
        """The dispatch that adds the last batch's outcomes to the move tally,
        for a submission of the caller's."""
        n = self._count
        if -(-n // walk_steps) > len(parent_niche):
            raise ValueError(f"{n} candidates of {walk_steps} steps need "
                             f"{-(-n // walk_steps)} parent niches, and "
                             f"{len(parent_niche)} were given")
        t = parent_threshold(best, top_band)
        every = 1 if np.isneginf(t) else 0
        bits = 0 if every else int(np.array(t, np.float32).view(np.uint32))
        params = (n, walk_steps, n_side, every, bits)
        return self._step("tally_moves", n, params, extra=parent_niche)

    # -- reads --------------------------------------------------------------

    def occupied_slots(self) -> int:
        """How many slots hold a claimed cell.  The count is clamped to the
        capacity, because a claim draws its slot before it learns there is
        no room."""
        return min(int(self.resident.read("stats", _S_SLOTS, _S_SLOTS + 1)[0]),
                   self.capacity)

    def saturated(self) -> int:
        """Cells the pool had no room for."""
        return int(self.resident.read("stats", _S_DROPPED, _S_DROPPED + 1)[0])

    def read(self, name: str, lo: int, hi: int) -> np.ndarray:
        """Slots ``[lo, hi)`` of ``"niche"`` (int32), ``"fitness"`` (float32)
        or ``"place"`` (float64 rows ``(z, lambda1, lambda2)``, from their
        float-float pairs)."""
        r, p = self.resident, self._pool
        if name == "niche":
            return r.read("pool", p["P_NICHE"] + lo, p["P_NICHE"] + hi).view(np.int32)
        if name == "fitness":
            return r.read("pool", p["P_FIT"] + lo, p["P_FIT"] + hi).view(np.float32)
        if name == "place":
            return _places_of(r.read("pool", p["P_PLACE"] + 6 * lo, p["P_PLACE"] + 6 * hi))
        raise KeyError(f"the pool has no field {name!r}")

    def read_state(self, slot: int) -> np.ndarray:
        return self.read_states(slot, slot + 1)[0]

    def read_states(self, lo: int, hi: int) -> np.ndarray:
        """The flat tree states of slots ``[lo, hi)``, one row each."""
        d = self.state_dim
        return self.resident.read("pool_state", lo * d, hi * d).reshape(-1, d)

    def min_occupied_fitness(self) -> float:
        """The smallest elite fitness, or ``1e30`` when no slot holds one."""
        n = self.occupied_slots()
        self.resident.write("stats", np.array([0xFFFFFFFF], np.uint32), _S_MIN)
        if n:
            self.resident.run([self._step("smallest_elite", n, (n,))])
        word = int(self.resident.read("stats", _S_MIN, _S_MIN + 1)[0])
        return 1.0e30 if word == 0xFFFFFFFF else _unordered(word)

    def counters(self) -> tuple:
        """``(gain, best, moves)``: the gain counter in log-likelihood, the best
        fitness placed (``-1e30`` before any), and the int64 move tally."""
        words = self.resident.read("stats", 0, 2 * (_MOVES_PAIR + N_MOVE_TYPES
                                                     * len(MOVE_COUNTERS)))
        pairs = _i64(words)
        gain = float(pairs[_GAIN_PAIR]) * 2.0 ** -GAIN_FIXED_BITS
        best_word = int(words[_S_BEST])
        best = -1.0e30 if best_word == 0 else _unordered(best_word)
        moves = pairs[_MOVES_PAIR:].reshape(N_MOVE_TYPES, len(MOVE_COUNTERS)).copy()
        return gain, best, moves

    def set_counters(self, gain: float, moves=None) -> None:
        """Set the gain counter, and the move tally unless ``moves`` is None.

        The counter holds whole units of ``2^-GAIN_FIXED_BITS``, so ``gain``
        is rounded to the nearest unit.  A gain saved by this pool is already
        whole, and restores exactly.  A float64 gain saved by the CUDA pool
        may not be, and then the two counters no longer start from the same
        value, which the equality of :func:`hifuku.precision.gain_is_exact`
        assumes.
        """
        fixed = np.array([round(gain * 2.0 ** GAIN_FIXED_BITS)], np.int64)
        self.resident.write("stats", fixed.view(np.uint32), 2 * _GAIN_PAIR)
        if moves is not None:
            tally = np.asarray(moves, np.int64).reshape(-1)
            if tally.size != N_MOVE_TYPES * len(MOVE_COUNTERS):
                raise ValueError(f"a move tally holds {N_MOVE_TYPES} x "
                                 f"{len(MOVE_COUNTERS)} counters, and {tally.size} "
                                 f"were given")
            self.resident.write("stats", tally.view(np.uint32), 2 * _MOVES_PAIR)
