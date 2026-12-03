"""A walker's tree on a WebGPU device: its post-order, likelihood and fitness.

A walker's state is the archive's flat row (:func:`hifuku.gpu_walk.flatten_host`):
float32 parent, left child, right child and edge length of each node, with -1
for none, and the root at node ``n_nodes - 1``.  The kernels here compute from
it what the CUDA walk kernel computes after every move, each as its own
kernel so that each can be timed and replaced.
"""
from __future__ import annotations

from importlib.resources import files

import numpy as np

from hifuku.constants import WGSL_WORKGROUP_SIZE
from hifuku.wgsl.device import run_kernel, workgroup_limit


def traversal_source(n_leaves: int, n_nodes: int) -> str:
    """Return the WGSL source of the traversal kernel for one tree size."""
    header = (f"const N_NODES: u32 = {n_nodes}u;\n"
              f"const N_LEAVES: u32 = {n_leaves}u;\n"
              f"const WORKGROUP: u32 = {WGSL_WORKGROUP_SIZE}u;\n")
    return header + (files("hifuku.wgsl") / "traversal.wgsl").read_text(encoding="utf-8")


def walker_orders(states: np.ndarray, n_leaves: int) -> np.ndarray:
    """Return each walker's post-order, computed on the device.

    ``states`` is float32 ``(M, 4 n_nodes)``.  The result is int32
    ``(M, n_leaves - 1, 3)``: rows ``(node, left, right)``, non-root internal
    nodes first and the root last, in the order of the CUDA walk's
    depth-first search.
    """
    states = np.ascontiguousarray(states, dtype=np.float32)
    M, n_nodes = states.shape[0], states.shape[1] // 4
    source = traversal_source(n_leaves, n_nodes)
    rows = (n_leaves - 1) * 3
    pieces = []
    # One invocation per walker, and one dispatch holds at most
    # workgroup_limit() groups of WGSL_WORKGROUP_SIZE invocations.
    most = workgroup_limit() * WGSL_WORKGROUP_SIZE
    for first in range(0, M, most):
        part = states[first:first + most]
        raw = run_kernel(source, [part], 4 * rows * len(part),
                         -(-len(part) // WGSL_WORKGROUP_SIZE),
                         scratch=(8 * n_nodes * len(part),), name="walker orders")
        pieces.append(np.frombuffer(raw, dtype=np.int32))
    return np.concatenate(pieces).reshape(M, n_leaves - 1, 3)
