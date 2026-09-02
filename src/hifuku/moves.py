"""
Tree moves for the elite-archive tree-space survey.

Each move returns (new_tree, log_hastings_ratio) where:
  new_tree           : HifukuTree with node_order set in DFS post-order
  log_hastings_ratio : log q(T'→T) - log q(T→T'); added to log_alpha in MH

Available moves:
  nni_move         : Nearest-neighbor interchange (symmetric, log_hastings=0)
  spr_move         : Subtree prune-regraft (exact Hastings ratio)
  branch_scale_move: Scale all branches by exp(U), U~Uniform (Jacobian ratio)
  branch_slide_move: Additive perturbation of one branch (symmetric)
  levy_jump_move   : Heavy-tailed teleport, a Levy-distributed count of SPR moves

- Ref: minh2020iqtree2 (NNI/SPR framework).
- Ref: viswanathan1999levy (Levy-flight random search).
"""
from __future__ import annotations

import math
from copy import deepcopy
from dataclasses import dataclass, field

import numpy as np

from hifuku.constants import (
    INTEREST_LEVY_MAX_MOVES, INTEREST_LEVY_MU, _LEVY_U_FLOOR,
)
from hifuku.taxa import TaxonTable
from hifuku.tree_io import HifukuTree


# ---------------------------------------------------------------------------
# Mutable recursive node (used only inside spr_move)

@dataclass
class _N:
    """Mutable recursive tree node for SPR manipulation."""
    nid: int
    name: str
    edge_len: float
    children: list["_N"] = field(default_factory=list, compare=False, repr=False)

    @property
    def is_leaf(self) -> bool:
        return not self.children

    def leaf_count(self) -> int:
        """The number of leaves below this node.

        The walk keeps its own stack, so it holds for a tree of any depth.
        """
        total = 0
        stack: list["_N"] = [self]
        while stack:
            node = stack.pop()
            if not node.children:
                total += 1
            else:
                stack.extend(node.children)
        return total


def _copy_tree(root: _N) -> _N:
    """Copy an _N tree into new nodes.

    The walk keeps its own stack and makes each node after its children, so it
    holds for a tree of any depth.
    """
    made: dict[int, _N] = {}
    stack: list[tuple[_N, bool]] = [(root, False)]
    while stack:
        node, ready = stack.pop()
        if not node.children:
            made[id(node)] = _N(nid=node.nid, name=node.name,
                                edge_len=node.edge_len)
            continue
        if ready:
            made[id(node)] = _N(nid=node.nid, name=node.name,
                                edge_len=node.edge_len,
                                children=[made[id(c)] for c in node.children])
        else:
            stack.append((node, True))
            for child in node.children:
                stack.append((child, False))
    return made[id(root)]


def _from_tree(tree: HifukuTree) -> _N:
    """Build the mutable _N tree from a HifukuTree.

    The walk keeps its own stack and makes each node after its children, so it
    holds for a tree of any depth.
    """
    root = tree.root
    made: dict[int, _N] = {}
    stack: list[tuple[int, bool]] = [(root, False)]
    while stack:
        k, ready = stack.pop()
        lc = int(tree.left_child[k])
        if lc == -1:
            made[k] = _N(nid=k, name=tree.names[k],
                         edge_len=float(tree.edge_len[k]))
            continue
        rc = int(tree.right_child[k])
        if ready:
            el = float("nan") if k == root else float(tree.edge_len[k])
            made[k] = _N(nid=k, name="", edge_len=el,
                         children=[made[lc], made[rc]])
        else:
            stack.append((k, True))
            stack.append((lc, False))
            stack.append((rc, False))
    return made[root]


def _all_edges(node: _N) -> list[tuple[_N, _N]]:
    """All (parent, child) pairs in DFS pre-order; root has no parent edge."""
    result: list[tuple[_N, _N]] = []
    stack: list[tuple[_N | None, _N]] = [(None, node)]
    while stack:
        par, n = stack.pop()
        if par is not None:
            result.append((par, n))
        for c in reversed(n.children):
            stack.append((n, c))
    return result


def _find_parent(root: _N, target_nid: int) -> _N | None:
    """Return the parent node of the node with target_nid in root's tree."""
    for par, child in _all_edges(root):
        if child.nid == target_nid:
            return par
    return None


def _n_valid_prune(root: _N, total_leaves: int) -> int:
    """Count valid SPR pruning edges (pruned subtree ≤ total_leaves-2 leaves)."""
    return sum(
        1 for _, c in _all_edges(root)
        if c.leaf_count() <= total_leaves - 2
    )


def _n_to_tree(root_n: "_N", taxon_table: TaxonTable) -> HifukuTree:
    """Convert an _N recursive tree to HifukuTree with quarimo ordering."""
    n_leaves = root_n.leaf_count()
    n_nodes = 2 * n_leaves - 1

    parent = np.full(n_nodes, -1, dtype=np.int32)
    lc_arr = np.full(n_nodes, -1, dtype=np.int32)
    rc_arr = np.full(n_nodes, -1, dtype=np.int32)
    el_arr = np.full(n_nodes, math.nan, dtype=np.float64)
    names: list[str] = [""] * n_nodes

    leaf_ctr = 0
    int_ctr = n_leaves
    node_idx: dict[int, int] = {}  # id(n) → array index

    stack: list[tuple[object, bool]] = [(root_n, False)]
    while stack:
        nd, ready = stack.pop()
        if nd.is_leaf:
            idx = leaf_ctr
            leaf_ctr += 1
            names[idx] = nd.name
            el_arr[idx] = nd.edge_len
            node_idx[id(nd)] = idx
        elif ready:
            idx = (n_nodes - 1) if nd is root_n else int_ctr
            if nd is not root_n:
                int_ctr += 1
            names[idx] = nd.name
            el_arr[idx] = nd.edge_len
            node_idx[id(nd)] = idx
            lc = node_idx[id(nd.children[0])]
            rc = node_idx[id(nd.children[1])]
            lc_arr[idx] = lc
            rc_arr[idx] = rc
            parent[lc] = idx
            parent[rc] = idx
        else:
            stack.append((nd, True))
            for child in reversed(nd.children):
                stack.append((child, False))

    el_arr[n_nodes - 1] = math.nan

    glidx = np.full(n_nodes, -1, dtype=np.int32)
    for i in range(n_leaves):
        lbl = names[i]
        if lbl in taxon_table:
            glidx[i] = taxon_table.index_of(lbl)

    tree = HifukuTree(
        parent=parent, left_child=lc_arr, right_child=rc_arr,
        edge_len=el_arr, names=names, n_nodes=n_nodes, n_leaves=n_leaves,
        root=n_nodes - 1,
    )
    tree.node_order = tree.compute_node_order()
    tree.global_leaf_indices = glidx
    return tree


# ---------------------------------------------------------------------------
# NNI move

def nni_move(
    tree: HifukuTree,
    taxon_table: TaxonTable,
    rng: np.random.Generator,
) -> tuple[HifukuTree, float]:
    """
    Nearest-neighbor interchange (NNI).

    For a randomly chosen internal non-root node ``u``, swaps one of
    ``u``'s children with ``u``'s sibling across the edge connecting ``u``
    to its parent.

    For a binary tree with n leaves there are always n-2 valid NNI edges
    and 2 variants each, giving 2(n-2) moves regardless of topology. The
    proposal is therefore symmetric and ``log_hastings_ratio = 0``.

    Parameters
    ----------
    tree : HifukuTree
    taxon_table : TaxonTable
    rng : np.random.Generator

    Returns
    -------
    new_tree : HifukuTree
    log_hastings_ratio : float
        Always 0.0; ``-inf`` when n < 3 (no valid NNI edges).

    Notes
    -----
    - Ref: minh2020iqtree2 (doNNI, NNIMove struct).
    """
    # All internal non-root nodes are valid: parent index >= n_leaves for all.
    # (Root index = n_nodes-1 >= n_leaves always.)
    candidates = list(range(tree.n_leaves, tree.n_nodes - 1))
    if not candidates:
        return tree, -math.inf

    u = int(rng.choice(candidates))
    p = int(tree.parent[u])

    # Sibling of u under p
    lc_p = int(tree.left_child[p])
    s = int(tree.right_child[p]) if lc_p == u else lc_p

    # Pick which child of u to swap with s
    a = int(tree.left_child[u])
    b = int(tree.right_child[u])
    swap_child = a if bool(rng.integers(0, 2)) else b

    new_parent = tree.parent.copy()
    new_lc = tree.left_child.copy()
    new_rc = tree.right_child.copy()

    # Reparent: swap_child → p, s → u
    new_parent[swap_child] = p
    new_parent[s] = u

    # Update p's child pointer (s → swap_child)
    if int(tree.left_child[p]) == s:
        new_lc[p] = swap_child
    else:
        new_rc[p] = swap_child

    # Update u's child pointer (swap_child → s)
    if int(tree.left_child[u]) == swap_child:
        new_lc[u] = s
    else:
        new_rc[u] = s

    tmp = HifukuTree(
        parent=new_parent, left_child=new_lc, right_child=new_rc,
        edge_len=tree.edge_len.copy(), names=list(tree.names),
        n_nodes=tree.n_nodes, n_leaves=tree.n_leaves, root=tree.root,
    )
    tmp.node_order = tmp.compute_node_order()
    if tree.global_leaf_indices is not None:
        tmp.global_leaf_indices = tree.global_leaf_indices.copy()
    return tmp, 0.0


# ---------------------------------------------------------------------------
# SPR move

def spr_move(
    tree: HifukuTree,
    taxon_table: TaxonTable,
    rng: np.random.Generator,
) -> tuple[HifukuTree, float]:
    """
    Subtree prune-regraft (SPR).

    Detaches a random subtree and reattaches it at a random edge in the
    remaining tree, splitting that edge evenly.

    The proposal: (1) pick a prune edge uniformly from ``n_valid_prune(T)``
    valid edges (pruned subtree has ≤ n-2 leaves); (2) pick a graft edge
    uniformly from the remaining tree. The graft count
    ``n_graft = 2*(n - leaf_count(prune)) - 2`` cancels in the Hastings ratio:

    .. code-block:: text

        log_hastings = log(n_valid_prune(T)) - log(n_valid_prune(T'))

    Parameters
    ----------
    tree : HifukuTree
    taxon_table : TaxonTable
    rng : np.random.Generator

    Returns
    -------
    new_tree : HifukuTree
    log_hastings_ratio : float
        Exact Hastings ratio as above; ``-inf`` when n < 4.

    Notes
    -----
    - Ref: minh2020iqtree2 (SPR framework).
    """
    total_leaves = tree.n_leaves
    root_n = _from_tree(tree)

    all_e = _all_edges(root_n)
    valid_prune = [(p, c) for p, c in all_e if c.leaf_count() <= total_leaves - 2]
    if not valid_prune:
        return tree, -math.inf

    n_fwd_prune = len(valid_prune)

    # Deep copy for mutation
    root_copy = _copy_tree(root_n)
    all_e_copy = _all_edges(root_copy)
    valid_copy = [(p, c) for p, c in all_e_copy if c.leaf_count() <= total_leaves - 2]

    prune_index = int(rng.integers(0, n_fwd_prune))
    prune_par, prune_node = valid_copy[prune_index]

    # Detach prune_node from its parent
    prune_par.children = [c for c in prune_par.children if c.nid != prune_node.nid]

    # Collapse prune_par if degree-1 after detachment
    if len(prune_par.children) == 1:
        survivor = prune_par.children[0]
        if prune_par.nid == root_copy.nid:
            root_copy = survivor
            root_copy.edge_len = float("nan")
        else:
            gpar = _find_parent(root_copy, prune_par.nid)
            if gpar is not None:
                survivor.edge_len = prune_par.edge_len + survivor.edge_len
                gpar.children = [
                    survivor if c.nid == prune_par.nid else c
                    for c in gpar.children
                ]

    # Collect graft edges in remaining tree and pick one
    graft_edges = _all_edges(root_copy)
    if not graft_edges:
        return tree, -math.inf

    gi = int(rng.integers(0, len(graft_edges)))
    graft_par, graft_child = graft_edges[gi]

    # Insert prune_node by splitting graft edge
    old_len = graft_child.edge_len
    half = old_len / 2.0 if math.isfinite(old_len) and old_len > 0.0 else 0.0
    new_node = _N(nid=-1, name="", edge_len=half,
                  children=[graft_child, prune_node])
    graft_child.edge_len = half
    graft_par.children = [
        new_node if c.nid == graft_child.nid else c
        for c in graft_par.children
    ]

    # Hastings ratio: only n_valid_prune differs between forward and reverse
    n_bwd_prune = _n_valid_prune(root_copy, total_leaves)
    log_hastings = math.log(n_fwd_prune) - math.log(max(1, n_bwd_prune))

    return _n_to_tree(root_copy, taxon_table), log_hastings


# ---------------------------------------------------------------------------
# Branch-length moves

def branch_scale_move(
    tree: HifukuTree,
    taxon_table: TaxonTable,
    rng: np.random.Generator,
    width: float = 0.5,
) -> tuple[HifukuTree, float]:
    """
    Global branch-length scaling.

    Multiplies all finite edge lengths by ``exp(U)``,
    ``U ~ Uniform(-width/2, width/2)``. The Jacobian of the transformation
    ``t → t·exp(U)`` for each of ``n_branches`` independent branches gives
    ``log_hastings_ratio = n_branches · U``.

    Parameters
    ----------
    tree : HifukuTree
    taxon_table : TaxonTable
    rng : np.random.Generator
    width : float
        Half-width of the uniform proposal window (default 0.5).

    Returns
    -------
    new_tree : HifukuTree
    log_hastings_ratio : float
        ``n_branches * U`` (Jacobian term).
    """
    finite_mask = np.isfinite(tree.edge_len)
    n_branches = int(finite_mask.sum())
    if n_branches == 0:
        return tree, 0.0

    U = float(rng.uniform(-width / 2.0, width / 2.0))
    factor = math.exp(U)

    new_el = np.where(finite_mask, tree.edge_len * factor, tree.edge_len)

    tmp = HifukuTree(
        parent=tree.parent.copy(), left_child=tree.left_child.copy(),
        right_child=tree.right_child.copy(), edge_len=new_el,
        names=list(tree.names), n_nodes=tree.n_nodes,
        n_leaves=tree.n_leaves, root=tree.root,
        node_order=tree.node_order.copy() if tree.node_order is not None else None,
    )
    if tree.global_leaf_indices is not None:
        tmp.global_leaf_indices = tree.global_leaf_indices.copy()
    return tmp, float(n_branches * U)


def branch_slide_move(
    tree: HifukuTree,
    taxon_table: TaxonTable,
    rng: np.random.Generator,
    sigma: float = 0.05,
) -> tuple[HifukuTree, float]:
    """
    Single-branch additive slide.

    Adds a ``Normal(0, sigma)`` perturbation to one randomly chosen branch
    length, reflecting at zero to maintain positivity. The folded-normal
    proposal is symmetric, so ``log_hastings_ratio = 0``.

    Parameters
    ----------
    tree : HifukuTree
    taxon_table : TaxonTable
    rng : np.random.Generator
    sigma : float
        Standard deviation of the Normal proposal (default 0.05).

    Returns
    -------
    new_tree : HifukuTree
    log_hastings_ratio : float
        Always 0.0.

    Notes
    -----
    - Ref: minh2020iqtree2 (single-branch optimization context).
    """
    eligible = [k for k in range(tree.n_nodes) if math.isfinite(float(tree.edge_len[k]))]
    if not eligible:
        return tree, 0.0

    k = int(rng.choice(eligible))
    delta = float(rng.normal(0.0, sigma))
    new_len = abs(float(tree.edge_len[k]) + delta)

    new_el = tree.edge_len.copy()
    new_el[k] = new_len

    tmp = HifukuTree(
        parent=tree.parent.copy(), left_child=tree.left_child.copy(),
        right_child=tree.right_child.copy(), edge_len=new_el,
        names=list(tree.names), n_nodes=tree.n_nodes,
        n_leaves=tree.n_leaves, root=tree.root,
        node_order=tree.node_order.copy() if tree.node_order is not None else None,
    )
    if tree.global_leaf_indices is not None:
        tmp.global_leaf_indices = tree.global_leaf_indices.copy()
    return tmp, 0.0


# ---------------------------------------------------------------------------
# Levy heavy-tailed teleport

def _levy_length(rng: np.random.Generator, mu: float, max_moves: int) -> int:
    """Draw a Levy flight length as an integer move count in [1, max_moves].

    The length l follows P(l) ~ l^(-mu) for l >= 1.  Inverse-transform sampling
    gives l = V^(-1/(mu - 1)) with V ~ Uniform(0, 1).  The count is round(l),
    clamped to the cap.  Verified in docs/theory/algebra/viswanathan1999levy-flight-length.py.
    """
    v = min(max(float(rng.random()), _LEVY_U_FLOOR), 1.0)
    length = v ** (-1.0 / (mu - 1.0))
    return max(1, min(int(round(length)), int(max_moves)))


def levy_jump_move(
    tree: HifukuTree,
    taxon_table: TaxonTable,
    rng: np.random.Generator,
    mu: float = INTEREST_LEVY_MU,
    max_moves: int = INTEREST_LEVY_MAX_MOVES,
) -> tuple[HifukuTree, float]:
    """A heavy-tailed teleport: apply a Levy-distributed number of SPR moves.

    The jump length follows the Levy flight-length distribution P(l) ~ l^(-mu)
    of viswanathan1999levy.  The move count is round(l), capped at ``max_moves``.
    Most jumps are short.  Rare long jumps reach distant topologies, which gives
    ergodic coverage and reconnaissance of low-likelihood wastelands.  The caller
    accepts the jump unconditionally, so the returned log-Hastings ratio is 0.
    """
    n = _levy_length(rng, mu, max_moves)
    cur = tree
    for _ in range(n):
        nxt, log_hr = spr_move(cur, taxon_table, rng)
        if nxt is not None and math.isfinite(log_hr):
            cur = nxt
    return cur, 0.0
