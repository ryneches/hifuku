"""A survey pass of walkers on a WebGPU device, in one submission.

:class:`WgslWalk` keeps each walker's tree, generator and working buffers on
the device, beside the elite pool of a :class:`~hifuku.wgsl.archive.WgslArchive`.
One pass loads each walker's parent from the pool, walks ``K`` steps, writes
every step's candidate into the pool's candidate buffers, and places and
tallies them, in one submission and without a read by the host.

A step is a sequence of dispatches of the stage kernels that the separate
functions of this package run and test against the CUDA walk: the move
(:mod:`hifuku.wgsl.moves`), the post-order (:func:`~hifuku.wgsl.walker.walker_orders`),
the transition matrices (:mod:`hifuku.wgsl.pmat`), the peel, which writes each
pattern's site value, and the product of the site values, which gives the
fitness (:func:`~hifuku.wgsl.walker.walker_fitness`), and the placement
(:mod:`hifuku.wgsl.placement`).  The kernels of ``walk.wgsl`` join them: they
load the parents, carry a moved tree back into its walker, gather the edge
lengths, and write the candidates in the CUDA walk's canonical form and with
its flags.  The first step of a pass rebuilds every transition matrix and peels
every node.  A later step rebuilds only the matrices whose edge length changed,
and peels only the internal nodes whose children, child matrices or child
partials changed, keeping the partials of the rest from the step before.  The
candidates are the same, bit for bit, as when every step does everything.

On a chart with the quartet metric, a column dispatch (``quartet.wgsl``) runs
before the placement at every step.  It reads the quartet columns of every
walker on the whole sample of the gene, so it does not depend on the nodes
that the incremental peel skips.

This module needs the extra ``hifuku[wgsl]``.
"""
from __future__ import annotations

import re
from functools import lru_cache
from importlib.resources import files

import numpy as np

from hifuku.constants import WGSL_QUARTET_COLUMN_GROUPS, WGSL_WORKGROUP_SIZE
from hifuku.walk_state import EMPTY_FITNESS
from hifuku.wgsl.archive import WgslArchive, _places_of, parent_threshold
from hifuku.wgsl.arithmetic import Arithmetic
from hifuku.wgsl.library import library
from hifuku.wgsl.placement import OUT_NICHE as _PLACE_NICHE
from hifuku.wgsl.placement import OUT_LAMBDA1 as _PLACE_LAMBDA1
from hifuku.wgsl.placement import OUT_LAMBDA2, OUT_Z
from hifuku.wgsl.resident import Step
from hifuku.wgsl.walker import _OUT as _PEEL_RECORD

# The walk copies a candidate's place as the six words that start at
# lambda1, so placement must write lambda1, lambda2 and z in that order.
if (OUT_LAMBDA2, OUT_Z) != (_PLACE_LAMBDA1 + 2, _PLACE_LAMBDA1 + 4):
    raise ImportError("placement no longer writes lambda1, lambda2 and z as consecutive pairs")

#: The words of the peel's output per walker, and where its fields lie.
_PEEL_STRIDE = _PEEL_RECORD.itemsize // 4
_PEEL_FLAG = _PEEL_RECORD.fields["flag"][1] // 4
_PEEL_FITNESS = _PEEL_RECORD.fields["fitness"][1] // 4

# The buffers of each joining kernel: WGSL name, element type and access, in
# binding order.  "host" marks an array the host binds for one submission.
_KERNELS = {
    "load_parents": (("slots", "i32", "host"), ("pool", "u32", "read"),
                     ("pool_state", "f32", "read"), ("states", "f32", "read_write"),
                     ("parent_fit", "f32", "read_write"), ("params", "u32", "host")),
    "commit": (("moves_out", "u32", "read"), ("states", "f32", "read_write"),
               ("rng", "u32", "read_write"), ("params", "u32", "host")),
    "lengths": (("states", "f32", "read"), ("edge_lengths", "f32", "read_write"),
                ("params", "u32", "host")),
    "rebuild_flags": (("edge_lengths", "f32", "read"), ("prev_lengths", "f32", "read_write"),
                      ("rebuild", "u32", "read_write"), ("peel_state", "i32", "read_write"),
                      ("params", "u32", "host")),
    "dirty": (("orders", "i32", "read"), ("states", "f32", "read"),
              ("prev_children", "i32", "read_write"), ("rebuild", "u32", "read"),
              ("peel_state", "atomic<i32>", "read_write"), ("params", "u32", "host")),
    "canon": (("orders", "i32", "read"), ("canon_of", "i32", "read_write"),
              ("params", "u32", "host")),
    "write_state": (("states", "f32", "read"), ("canon_of", "i32", "read"),
                    ("cand_state", "f32", "read_write"), ("params", "u32", "host")),
    "write_scalars": (("place_out", "u32", "read"), ("peel_out", "u32", "read"),
                      ("moves_out", "u32", "read"), ("parent_fit", "f32", "read"),
                      ("cand", "u32", "read_write"), ("params", "u32", "host")),
}
# The resident buffer behind each WGSL name.  The pool's own buffers keep
# their names; the walker's carry the prefix "walk_".
_POOL_BUFFERS = ("pool", "pool_state", "cand", "cand_state")


def walker_buffers(n_leaves: int, n_nodes: int, n_states: int, n_patterns: int,
                   n_quartets: int = 0) -> dict:
    """The walk's buffers, in the order they are made, as
    ``{name: (dtype, elements per walker)}``.  Every walk buffer holds the
    same number of elements for each walker.

    With ``n_quartets`` above zero, the walk places its walkers with the
    quartet metric on a sample of that many quartets.  The quartet column
    buffer then replaces the scratch of the branch-score placement."""
    from hifuku.wgsl import moves, placement, walker
    L, N, S = n_leaves, n_nodes, n_states
    if n_quartets > 0:
        place_scratch = ("walk_quartet_cols", (np.uint32, placement.column_words(n_quartets)))
    else:
        place_scratch = ("walk_place_scratch", (np.uint32, 3 * N))
    return {
        "walk_states": (np.float32, 4 * N),
        "walk_rng": (np.uint32, 4),
        "walk_parent_fit": (np.float32, 1),
        "walk_moves_out": (np.uint32, moves._out_words(L, 1)),
        "walk_moves_scratch": (np.int32, moves._scratch_words(L)),
        "walk_orders": (np.int32, (L - 1) * 3),
        "walk_stacks": (np.int32, 2 * N),
        "walk_edge_lengths": (np.float32, N),
        "walk_pmat": (np.float32, N * S * S),
        "walk_partials": (np.float32, max(L - 2, 1) * S * n_patterns),
        "walk_peel_out": (np.uint32, _PEEL_STRIDE),
        "walk_place_out": (np.uint32, placement._OUT_STRIDE),
        place_scratch[0]: place_scratch[1],
        "walk_canon_of": (np.int32, N),
        "walk_prev_lengths": (np.float32, N),
        "walk_prev_children": (np.int32, 2 * N),
        "walk_rebuild": (np.uint32, N),
        "walk_peel_state": (np.int32, walker.peel_state_words(L, n_patterns)),
        # The site values of a step, one row per walker.
        "walk_sites": (np.uint32, n_patterns * walker.SITE_BYTES // 4),
    }


def _resident_name(name: str) -> str:
    return name if name in _POOL_BUFFERS else f"walk_{name}"


@lru_cache(maxsize=None)
def _sections() -> dict:
    text = (files("hifuku.wgsl") / "walk.wgsl").read_text(encoding="utf-8")
    parts = re.split(r"^// @section (\w+)\n", text, flags=re.M)
    return dict(zip(parts[1::2], parts[2::2]))


class WgslWalk:
    """Walkers on the WebGPU device, beside the elite pool ``archive``.

    ``walk_tree`` gives the shared leaf order of every walker, with its global
    taxon indices set, as :class:`~hifuku.device_backend.DeviceBackend`
    prepares the seeds.  ``anchors`` are the chart's three anchor trees and
    ``triangle`` its chart; ``cell``, ``origin`` and ``extent`` lay out the
    niche grid, as the pool's.  ``params`` gives the move mix and step sizes.
    The pool's candidate buffer must hold ``n_walkers * walk_steps``
    candidates.  ``incremental=False`` rebuilds every matrix and peels every
    node at every step, as the reference that the incremental walk must equal
    bit for bit.

    For a chart with the quartet metric, ``placement`` is the
    :class:`~hifuku.cpu_backend.QuartetPlacement` of the gene, and its
    triangle places the walkers.  At each step a column dispatch reads the
    quartet columns of every walker on the whole sample, after the
    traversal kernel has written the post-order of the moved tree, and the
    placement dispatch reduces them (:mod:`hifuku.wgsl.placement`).

    Raises
    ------
    ValueError
        If the pool is too small for a pass or holds states of another tree
        size, if the walkers exceed one dispatch dimension, if a walker
        buffer passes the storage limit of one binding, or, for a quartet
        chart, if ``placement`` is None or the post-order rows of the tree
        do not fit the workgroup memory.
    """

    def __init__(self, archive: WgslArchive, walk_tree, anchors, triangle, alignment,
                 model, params, n_walkers: int, walk_steps: int, cell: float,
                 origin: float, extent: float, arithmetic: Arithmetic | None = None,
                 incremental: bool = True, placement=None):
        from hifuku.pruning import _leaf_rows
        from hifuku.wgsl import moves, pmat, walker
        from hifuku.wgsl import placement as place_kernels
        from hifuku.wgsl.device import storage_limit, workgroup_limit

        self.M, self.K = int(n_walkers), int(walk_steps)
        self.incremental = bool(incremental)
        if self.M < 1 or self.K < 1:
            raise ValueError(f"a walk needs at least one walker and one step; it was "
                             f"given {self.M} walkers and {self.K} steps")
        # The walker buffers live beside the pool's under fixed names, so a
        # second walk would replace the first one's.
        if getattr(archive, "walk", None) is not None:
            raise ValueError("this pool already has a walk; a pool holds the "
                             "buffers of one walk")
        self.archive = archive
        self.resident = r = archive.resident
        self.arithmetic = arithmetic = arithmetic or archive.arithmetic
        L = self.n_leaves = walk_tree.n_leaves
        N = self.n_nodes = walk_tree.n_nodes
        S = model.n_states
        if archive.state_dim != 4 * N:
            raise ValueError(f"the pool holds states of {archive.state_dim} words, and "
                             f"a tree of {N} nodes needs {4 * N}")
        if archive.n_cand < self.M * self.K:
            raise ValueError(f"the pool's candidate buffer holds {archive.n_cand}, and a "
                             f"pass of {self.M} walkers and {self.K} steps writes "
                             f"{self.M * self.K}")
        if self.M > workgroup_limit():
            raise ValueError(f"{self.M} walkers need more workgroups than one dispatch "
                             f"dimension holds ({workgroup_limit()})")

        chart = place_kernels.chart_data(walk_tree, anchors, triangle, cell, origin,
                                         extent, placement=placement)
        self.sink = int(chart.chart["sink"])
        self.n_side = int(chart.chart["n_side"])
        self.n_quartets = 0 if chart.quartet is None else chart.quartet.n
        if self.n_quartets:
            place_kernels.require_column_fit(L)
        tables = place_kernels._tables(chart)
        codes = alignment.patterns[_leaf_rows(walk_tree, alignment, model)]
        n_patterns = codes.shape[1]
        peel_inputs = walker._inputs(codes, alignment.weights, model.freqs)
        model_words = pmat._model_buffer(model)
        self._move_stride = moves._out_words(L, 1)
        place_stride = place_kernels._OUT_STRIDE

        sizes = {name: (dtype, self.M * count) for name, (dtype, count)
                 in walker_buffers(L, N, S, n_patterns, self.n_quartets).items()}
        limit = storage_limit()
        for name, (dtype, count) in sizes.items():
            if count * np.dtype(dtype).itemsize > limit:
                raise ValueError(f"{name[5:].replace('_', ' ')} of {self.M} walkers "
                                 f"need {count * np.dtype(dtype).itemsize} bytes, and "
                                 f"one storage binding holds {limit}.  Lower n_walkers.")
        for name, (dtype, count) in sizes.items():
            r.alloc(name, dtype, (count,))
        for name, words in (("walk_peel_inputs", peel_inputs.words),
                            ("walk_place_data", tables.words),
                            ("walk_model", model_words.words)):
            r.alloc(name, np.uint32, (words.size,))
            r.write(name, words)

        self._stage = {
            "moves": moves.moves_source(L, 1, params, arithmetic),
            "orders": walker.traversal_source(L, N),
            "matrices": pmat.kernel_source(model, model_words, arithmetic,
                                           masked=self.incremental),
            "peel": walker.peel_source(L, N, n_patterns, S),
            "product": walker.product_source(L, n_patterns, S, arithmetic),
            "placement": place_kernels.placement_source(chart, tables, L, arithmetic),
        }
        if self.n_quartets:
            self._stage["columns"] = place_kernels.columns_source(chart, tables, L, self.M)
        # The peel runs one workgroup per walker and block of patterns.
        self._peel_blocks = walker.peel_blocks(n_patterns)
        consts = {"N_LEAVES": L, "N_NODES": N, "N4": 4 * N,
                  "PEEL_BLOCK": walker.peel_state_words(L, n_patterns),
                  "WORKGROUP": WGSL_WORKGROUP_SIZE,
                  "P_FIT": archive._pool["P_FIT"],
                  "MOVE_STRIDE": self._move_stride, "MOVE_TAIL": 4 * N + 8,
                  "PLACE_STRIDE": place_stride, "PLACE_LAMBDA1": _PLACE_LAMBDA1,
                  "PLACE_NICHE": _PLACE_NICHE, "PEEL_STRIDE": _PEEL_STRIDE,
                  "PEEL_FLAG": _PEEL_FLAG, "PEEL_FITNESS": _PEEL_FITNESS,
                  "EMPTY_BITS": int(np.array(EMPTY_FITNESS).view(np.uint32)),
                  **{k: v for k, v in archive._cand.items()}}
        header = "".join(f"const {k}: u32 = {v}u;\n" for k, v in consts.items())
        header += f"const SINK: i32 = {self.sink}i;\n"
        self._glue = {name: self._glue_source(name, header) for name in _KERNELS}
        archive.walk = self

    @staticmethod
    def _glue_source(name: str, header: str) -> str:
        decls = "".join(
            f"@group(0) @binding({i}) var<storage, "
            f"{'read' if access in ('host', 'read') else 'read_write'}> "
            f"{buffer}: array<{kind}>;\n"
            for i, (buffer, kind, access) in enumerate(_KERNELS[name]))
        return "\n".join([
            library("counters"), header, decls, _sections()["common"], _sections()[name],
            f"""
@compute @workgroup_size({WGSL_WORKGROUP_SIZE})
fn main(@builtin(global_invocation_id) id: vec3<u32>,
        @builtin(num_workgroups) groups: vec3<u32>) {{
    {name}(invocation(id, groups));
}}
"""])

    def _glue_step(self, name: str, invocations: int, params, host=()) -> Step:
        groups = self.resident.grid(max(1, -(-invocations // WGSL_WORKGROUP_SIZE)))
        bindings = []
        for buffer, _kind, access in _KERNELS[name]:
            if buffer == "params":
                bindings.append(np.asarray(params, dtype=np.uint32))
            elif access == "host":
                bindings.append(np.asarray(host, dtype=np.int32))
            else:
                bindings.append(_resident_name(buffer))
        return Step(self._glue[name], groups, tuple(bindings), name=name)

    # -- generator ----------------------------------------------------------

    def set_rng(self, words) -> None:
        """Set each walker's xoroshiro128+ state, uint64 ``(M, 2)``, s0 then s1."""
        words = np.asarray(words, dtype=np.uint64)
        if words.shape != (self.M, 2):
            raise ValueError(f"the generator states have shape {words.shape}, and "
                             f"{self.M} walkers need ({self.M}, 2)")
        self.resident.write("walk_rng", np.ascontiguousarray(words).view(np.uint32))

    def rng(self) -> np.ndarray:
        """Each walker's generator state, uint64 ``(M, 2)``, s0 then s1."""
        return self.resident.read("walk_rng", 0, 4 * self.M).view(np.uint64).reshape(-1, 2)

    # -- the pass -----------------------------------------------------------

    def _walk_steps(self, k: int, floor_on: int, floor_bits: int) -> list:
        M, N = self.M, self.n_nodes
        per_walker = -(-M // WGSL_WORKGROUP_SIZE)
        return [
            Step(self._stage["moves"], per_walker,
                 ("walk_states", "walk_rng", "walk_moves_out", "walk_moves_scratch"),
                 name="moves", arithmetic=self.arithmetic),
            self._glue_step("commit", M * 4 * N, (M,)),
            *self._score_steps(k == 0, M, self.K, k, floor_on, floor_bits),
        ]

    def _score_steps(self, first: bool, count: int, stride: int, row: int,
                     floor_on: int, floor_bits: int) -> list:
        """The dispatches from the walkers' states to candidates.

        The stages score and place every walker.  Walker ``m`` below ``count``
        then writes its candidate to row ``m * stride + row``.  ``first`` is
        true for the first step after the states changed other than by a
        move, and then every matrix is rebuilt and every node peeled.
        """
        M, N, L = self.M, self.n_nodes, self.n_leaves
        a = self.arithmetic
        per_walker = -(-M // WGSL_WORKGROUP_SIZE)
        params = (M,)
        blocks = self.resident.grid(M * self._peel_blocks)
        matrices = ("walk_model", "walk_edge_lengths", "walk_pmat")
        # The incremental walk finds the matrices to rebuild and the nodes to
        # peel by comparison with the step before (walk.wgsl, sections
        # rebuild_flags and dirty); the first step of a pass rebuilds and
        # peels everything.
        flags = []
        if self.incremental:
            flag = (M, 1 if first else 0)
            flags = [self._glue_step("rebuild_flags", M * N, flag),
                     self._glue_step("dirty", M * (L - 1), flag)]
            matrices += ("walk_rebuild",)
        if self.n_quartets:
            # The column dispatch reads every column of the whole sample at
            # each step, from the post-order that the traversal kernel wrote
            # for the tree after the move.
            placement = [
                Step(self._stage["columns"],
                     self.resident.grid(M * WGSL_QUARTET_COLUMN_GROUPS),
                     ("walk_place_data", "walk_states", "walk_orders", "walk_quartet_cols"),
                     name="quartet columns"),
                Step(self._stage["placement"], M,
                     ("walk_place_data", "walk_quartet_cols", "walk_place_out"),
                     name="placement", arithmetic=a)]
        else:
            placement = [
                Step(self._stage["placement"], M,
                     ("walk_place_data", "walk_states", "walk_orders", "walk_place_out",
                      "walk_place_scratch"), name="placement", arithmetic=a)]
        return [
            Step(self._stage["orders"], per_walker,
                 ("walk_states", "walk_orders", "walk_stacks"), name="orders"),
            self._glue_step("lengths", M * N, params),
            *flags,
            Step(self._stage["matrices"], self.resident.grid(M * N), matrices,
                 name="matrices", arithmetic=a),
            Step(self._stage["peel"], blocks,
                 ("walk_peel_inputs", "walk_orders", "walk_pmat", "walk_sites",
                  "walk_partials", "walk_peel_state"), name="peel"),
            Step(self._stage["product"], M,
                 ("walk_peel_inputs", "walk_sites", "walk_peel_out"),
                 name="product", arithmetic=a),
            *placement,
            self._glue_step("canon", M * N, (count,)),
            self._glue_step("write_state", M * N, (count, stride, row)),
            self._glue_step("write_scalars", M, (count, stride, row, floor_on, floor_bits)),
        ]

    def place_trees(self, states) -> None:
        """Score the trees ``states`` with the walk's kernels and place them in
        the pool, with no move.

        ``states`` is float32 ``(n, 4 n_nodes)``, one canonical flat row for
        each tree.  The fitness, the niche and the residual of each tree come
        from the same stages as those of a candidate of a pass.  The trees go
        through the walkers in groups of at most M.  Each walker of a group
        holds one tree of the group, in turn, so that every walker holds a
        tree.  Tree ``i`` is candidate ``i``, and one placement merges all of
        them into the pool.  The walkers' generators do not change.
        """
        N4 = 4 * self.n_nodes
        rows = np.asarray(states, dtype=np.float32).reshape(-1, N4)
        n = rows.shape[0]
        if n < 1:
            raise ValueError("there are no trees to place")
        if n > self.archive.n_cand:
            raise ValueError(f"{n} trees exceed the pool's candidate buffer of "
                             f"{self.archive.n_cand}")
        for lo in range(0, n, self.M):
            group = rows[lo:lo + self.M]
            self.resident.write("walk_states",
                                group[np.arange(self.M) % group.shape[0]])
            # The states changed without a move, so the stages start again
            # from the full rebuild.  Each group is run before the next one
            # writes the walkers' states.
            self.resident.run(self._score_steps(True, group.shape[0], 1, lo, 0, 0))
        self.resident.run(self.archive.placement_steps(self.sink, n))

    def pass_steps(self, slots, parent_niches, logl_floor: float, best: float,
                   top_band: float, claimed: int | None = None) -> list:
        """The dispatches of one pass, for one submission.

        Walker ``m`` starts from pool slot ``slots[m]``, whose niche is
        ``parent_niches[m]``.  A candidate below ``logl_floor`` is flagged and
        carries ``EMPTY_FITNESS``; ``-inf`` applies no floor.  ``best`` and
        ``top_band`` set the near-summit count of the move tally, as in
        :meth:`WgslArchive.tally_step`.  ``claimed`` is the pool's count of
        claimed slots, which a caller that runs many passes reads once; when
        it is None, it is read from the device.
        """
        slots = np.asarray(slots, dtype=np.int32)
        if slots.shape != (self.M,) or len(parent_niches) != self.M:
            raise ValueError(f"a pass of {self.M} walkers needs {self.M} slots and "
                             f"{self.M} parent niches")
        # A slot past the claimed ones holds a tree of zeros, which the walk
        # would read as a parent and place with an impossible fitness.  The
        # count is one word of the device.
        if claimed is None:
            claimed = self.archive.occupied_slots()
        outside = (slots < 0) | (slots >= claimed)
        if outside.any():
            m = int(np.flatnonzero(outside)[0])
            raise ValueError(f"walker {m} names pool slot {int(slots[m])}, and the "
                             f"pool has claimed slots 0 to {claimed - 1}")
        floor_on = 0 if np.isneginf(logl_floor) else 1
        floor_bits = (0 if not floor_on
                      else int(np.array(parent_threshold(logl_floor, 0.0)).view(np.uint32)))
        steps = [self._glue_step("load_parents", self.M * 4 * self.n_nodes, (self.M,),
                                 host=slots)]
        for k in range(self.K):
            steps += self._walk_steps(k, floor_on, floor_bits)
        steps += self.archive.placement_steps(self.sink, self.M * self.K)
        steps.append(self.archive.tally_step(parent_niches, self.K, self.n_side, best,
                                             top_band))
        return steps

    def run_pass(self, slots, parent_niches, logl_floor: float = float("-inf"),
                 best: float = float("-inf"), top_band: float = float("inf")) -> None:
        """Run one pass in one submission; see :meth:`pass_steps`."""
        self.resident.run(self.pass_steps(slots, parent_niches, logl_floor, best,
                                          top_band))

    def candidates(self) -> dict:
        """The last pass's candidates, as the walk wrote them, for a test or a reader.

        ``state`` is float32 ``(M, K, 4 n_nodes)`` in canonical form;
        ``niche``, ``fitness``, ``move``, ``flag`` and ``parent_fitness`` are
        ``(M, K)``; ``z`` is float64 ``(M, K)`` and ``lam`` float64
        ``(M, K, 2)``, from their float-float pairs.
        The fitness of a flagged candidate is ``EMPTY_FITNESS``, as the walk
        writes it for the pool.
        """
        r, c, n = self.resident, self.archive._cand, self.M * self.K
        shape = (self.M, self.K)

        def field(name, dtype, words=1):
            return r.read("cand", c[name], c[name] + words * n).view(dtype)

        places = _places_of(field("C_PLACE", np.uint32, 6))
        return {
            "state": r.read("cand_state", 0, n * 4 * self.n_nodes).reshape(
                self.M, self.K, 4 * self.n_nodes),
            "niche": field("C_NICHE", np.int32).reshape(shape),
            "fitness": field("C_FIT", np.float32).reshape(shape),
            "z": places[:, 0].reshape(shape),
            "lam": places[:, 1:].reshape(self.M, self.K, 2),
            "move": field("C_MOVE", np.int32).reshape(shape),
            "flag": field("C_FLAG", np.int32).reshape(shape),
            "parent_fitness": field("C_PARENT_FIT", np.float32).reshape(shape),
        }
