"""
Tree I/O: iterative Newick parser, array-based tree representation, and
restriction (pruning to a taxon subset).

Data layout (quarimo design pattern, Ref: quarimo)
---------------------------------------------------
Nodes are numbered 0 … n_nodes-1:
  0 … n_leaves-1       leaf nodes, in DFS left-first order
  n_leaves … n_nodes-2 internal nodes (non-root)
  n_nodes-1            root (seed node for unrooted trees)

Per-node arrays (all length n_nodes):
  parent      int32   parent index; -1 for root
  left_child  int32   left child;   -1 for leaves
  right_child int32   right child;  -1 for leaves
  edge_len    float64 edge from node to parent; NaN for root

Multifurcation convention: a k-ary node (k>2) is binarized with
zero-length internal edges; had_multifurcations is set True.

- Ref: quarimo (iterative parser pattern and array layout).
- Ref: minh2020iqtree2 (zero-length branch convention for polytomies).
- Ref: sukumaran2010dendropy (taxon restriction semantics).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

import numpy as np

from hifuku.taxa import TaxonTable


# ---------------------------------------------------------------------------
# Public tree structure

@dataclass
class HifukuTree:
    """
    Unrooted binary phylogenetic tree, stored as parallel numpy arrays.

    Node indices follow the quarimo layout:

    - Leaves occupy indices ``0`` to ``n_leaves - 1``, in left-first DFS
      order.
    - Non-root internal nodes occupy indices ``n_leaves`` to ``n_nodes - 2``.
    - The root occupies index ``n_nodes - 1``.

    Parsing binarizes every multifurcation. Each k-ary node (k > 2) becomes
    a chain of binary nodes, joined by zero-length edges.

    Attributes
    ----------
    parent : np.ndarray
        int32, shape (n_nodes,). Parent index of each node. The root has -1.
    left_child : np.ndarray
        int32, shape (n_nodes,). Left child index. Leaf nodes have -1.
    right_child : np.ndarray
        int32, shape (n_nodes,). Right child index. Leaf nodes have -1.
    edge_len : np.ndarray
        float64, shape (n_nodes,). Length of the edge from the node to its
        parent. The root has NaN, because it has no parent edge.
    names : list[str]
        Length n_nodes, one entry per node. Leaf entries hold the taxon
        label. Internal entries hold the empty string. This length equals
        n_nodes, not n_leaves. To get the taxon count, use n_leaves,
        n_taxa, or leaf_labels, not len(names).
    n_nodes : int
        Total number of nodes: leaves, plus internal nodes, plus the root.
    n_leaves : int
        Number of leaf (tip) nodes. This is the taxon count.
    root : int
        Index of the root node. This index always equals n_nodes - 1.
    had_multifurcations : bool
        True if the input Newick string had a polytomy. Parsing binarizes
        every polytomy, so this flag is the only record that one existed.
    global_leaf_indices : np.ndarray or None
        int32, shape (n_nodes,). For leaf nodes 0 to n_leaves - 1, the
        global TaxonTable index of that leaf's taxon. Internal nodes and
        the root hold -1. ``read_tree`` sets this field, and ``restrict``
        carries it forward. Globally consistent CBS clade hashes need this
        field.

    Notes
    -----
    - Ref: quarimo (array layout and iterative parser pattern).
    - Ref: minh2020iqtree2 (zero-length branch convention for polytomies).
    """

    parent: np.ndarray
    left_child: np.ndarray
    right_child: np.ndarray
    edge_len: np.ndarray

    names: list[str]
    n_nodes: int
    n_leaves: int
    root: int
    had_multifurcations: bool = False
    global_leaf_indices: Optional[np.ndarray] = None
    node_order: Optional[np.ndarray] = None
    """int32, shape (n_nodes - n_leaves - 1,). Holds the non-root internal
    nodes in DFS post-order, with each child listed before its parent. The
    Felsenstein peeling traversal uses this order."""

    def compute_node_order(self) -> np.ndarray:
        """
        Compute the non-root internal nodes in DFS post-order.

        This method lists each child before its parent. It walks the tree
        using the left_child and right_child pointers, so the result is
        correct for any node index assignment.

        Returns
        -------
        np.ndarray
            int32, shape (n_nodes - n_leaves - 1,). Non-root internal nodes
            in DFS post-order.
        """
        result: list[int] = []
        stack: list[tuple[int, bool]] = [(self.root, False)]
        while stack:
            nd, ready = stack.pop()
            if ready:
                if nd != self.root:
                    result.append(nd)
            else:
                lc = int(self.left_child[nd])
                rc = int(self.right_child[nd])
                stack.append((nd, True))
                if rc >= self.n_leaves:
                    stack.append((rc, False))
                if lc >= self.n_leaves:
                    stack.append((lc, False))
        return np.array(result, dtype=np.int32)

    @property
    def leaf_labels(self) -> list[str]:
        """Taxon labels for the leaf nodes, in index order 0 to n_leaves - 1."""
        return [self.names[i] for i in range(self.n_leaves)]

    @property
    def n_taxa(self) -> int:
        """Number of taxa in the tree. This equals n_leaves."""
        return self.n_leaves

    def as_newick(self) -> str:
        """Serialize the tree to a Newick string, with a trailing semicolon."""
        return _arrays_to_newick(self) + ";"

    def write_newick(self, path: Union[str, Path]) -> None:
        """Write the tree to *path* as a UTF-8 Newick file."""
        Path(path).write_text(self.as_newick() + "\n", encoding="utf-8")

    def restrict(self, labels: list[str]) -> "HifukuTree":
        """
        Return a new HifukuTree pruned to the taxa in *labels*.

        Pruning can leave degree-2 internal nodes. This method removes each
        one and adds its edge length to the surviving child's edge.

        Parameters
        ----------
        labels : list[str]
            Taxon labels to keep. Every label must already be a leaf label
            in this tree.

        Returns
        -------
        HifukuTree
            A new, independent tree that contains only the given taxa.

        Raises
        ------
        ValueError
            If a label in *labels* is not a leaf label in this tree.

        Notes
        -----
        - Ref: sukumaran2010dendropy (restriction semantics).
        """
        keep = set(labels)
        missing = keep - set(self.leaf_labels)
        if missing:
            raise ValueError(f"Labels not in tree: {sorted(missing)}")
        new_tree = _restrict_to_arrays(self, keep)
        if self.global_leaf_indices is not None:
            label_to_global = {
                self.names[i]: int(self.global_leaf_indices[i])
                for i in range(self.n_leaves)
            }
            glidx = np.full(new_tree.n_nodes, -1, dtype=np.int32)
            for i in range(new_tree.n_leaves):
                glidx[i] = label_to_global[new_tree.names[i]]
            new_tree.global_leaf_indices = glidx
        return new_tree

    def __repr__(self) -> str:
        return f"HifukuTree(n_taxa={self.n_leaves}, n_nodes={self.n_nodes})"


# ---------------------------------------------------------------------------
# Public I/O

def read_tree(
    source: Union[str, Path],
    taxon_table: TaxonTable,
    *,
    from_string: bool = False,
) -> HifukuTree:
    """
    Parse a Newick tree and register its leaf taxa into *taxon_table*.

    Parameters
    ----------
    source : str or Path
        Path to a Newick file, or a Newick string when *from_string* is True.
    taxon_table : TaxonTable
        Shared global TaxonTable; leaf taxa are registered (added if absent).
    from_string : bool
        If True, treat *source* as a Newick string rather than a file path.

    Returns
    -------
    HifukuTree
        Parsed tree with node_order set in DFS post-order.
    """
    if from_string:
        newick = str(source).strip().rstrip(";")
    else:
        newick = Path(source).read_text(encoding="utf-8").strip().rstrip(";")

    tree = _parse_newick(newick)
    for lbl in tree.leaf_labels:
        taxon_table.require(lbl)
    glidx = np.full(tree.n_nodes, -1, dtype=np.int32)
    for i in range(tree.n_leaves):
        glidx[i] = taxon_table.index_of(tree.names[i])
    tree.global_leaf_indices = glidx
    return tree


# ---------------------------------------------------------------------------
# Tokeniser

_TOKEN_RE = re.compile(
    r"('(?:[^']|'')*')"      # single-quoted label; may hold any char, '' escapes '
    r"|"
    r"(\(|\)|,|;)"           # structural characters
    r"|"
    r"([^(),;:\[\]]+)"       # unquoted label / support value (whitespace kept here)
    r"|"
    r":[+-]?[\d]*\.?[\d]+(?:[eE][+-]?\d+)?"   # :length, including scientific notation
    r"|"
    r"\[[^\]]*\]"            # NHX / BEAST comment - dropped silently
)

_COLON = ":"


def _tokenise(s: str) -> list[tuple[str, str]]:
    tokens: list[tuple[str, str]] = []
    for m in _TOKEN_RE.finditer(s):
        raw = m.group()
        if raw.startswith("["):
            continue
        if raw.startswith("'"):
            # Quoted label: strip the delimiters and unescape a doubled '' to '.
            # The content is literal, so an underscore stays an underscore.  Tools
            # such as DendroPy quote any label that contains an underscore.
            tokens.append(("L", raw[1:-1].replace("''", "'")))
        elif raw.startswith(":"):
            tokens.append((_COLON, raw[1:].strip()))
        elif raw in ("(", ")", ",", ";"):
            tokens.append((raw, raw))
        else:
            tokens.append(("L", raw.strip()))
    return tokens


# Characters that force a label to be single-quoted on output: the structural
# characters, the comment brackets, the quote itself, and any whitespace.
_QUOTE_CHARS = frozenset("()[],:;'") | frozenset(" \t\n\r")


def _quote_label(name: str) -> str:
    """Return *name* as a Newick label, single-quoted when it holds a character
    the reader would misparse.  A single quote is escaped by doubling it, so the
    result round-trips through ``read_tree``."""
    if name and any(c in _QUOTE_CHARS for c in name):
        return "'" + name.replace("'", "''") + "'"
    return name


# ---------------------------------------------------------------------------
# NBuf: mutable scratch node for parsing

class _NBuf:
    __slots__ = ("name", "edge_len", "children")

    def __init__(self) -> None:
        self.name: str = ""
        self.edge_len: float = float("nan")
        self.children: list[_NBuf] = []


# ---------------------------------------------------------------------------
# Iterative Newick parser (Ref: quarimo)

def _parse_to_nbuf(newick: str) -> _NBuf:
    """
    Iterative stack-based Newick parser.
    Returns the root _NBuf node.

    Ref: quarimo (iterative parser pattern).
    """
    tokens = _tokenise(newick)
    root = _NBuf()
    stack: list[_NBuf] = []
    current = root

    for kind, val in tokens:
        if kind == "(":
            stack.append(current)
            child = _NBuf()
            current.children.append(child)
            current = child
        elif kind == ")":
            if stack:
                current = stack.pop()
        elif kind == ",":
            if stack:
                sibling = _NBuf()
                stack[-1].children.append(sibling)
                current = sibling
        elif kind == _COLON:
            current.edge_len = float(val)
        elif kind == "L":
            current.name = val

    return root


def _resolve_multifurcations_iterative(root: _NBuf) -> bool:
    """
    Binarize all polytomies using an explicit stack (no Python recursion).
    Returns True if any polytomy was found.

    Ref: minh2020iqtree2 (zero-length branch convention).
    Ref: quarimo (had_multifurcations flag).
    """
    had_poly = False
    stack: list[_NBuf] = [root]
    while stack:
        node = stack.pop()
        while len(node.children) > 2:
            had_poly = True
            right = node.children.pop()
            second = node.children.pop()
            new_int = _NBuf()
            new_int.edge_len = 0.0
            new_int.children = [second, right]
            node.children.append(new_int)
        stack.extend(node.children)
    return had_poly


def _nbuf_to_arrays(root: _NBuf) -> HifukuTree:
    """
    Convert a binarized _NBuf tree to flat parallel arrays.

    Leaves 0 … n_leaves-1 in DFS left-first order.
    Internal non-root nodes n_leaves … n_nodes-2.
    Root at n_nodes-1.

    Ref: quarimo (leaves-first array layout).
    """
    leaves: list[_NBuf] = []
    internals: list[_NBuf] = []
    stack: list[_NBuf] = [root]
    while stack:
        n = stack.pop()
        if not n.children:
            leaves.append(n)
        elif n is not root:
            internals.append(n)
        # Push right first so left is processed first in the DFS
        for c in reversed(n.children):
            stack.append(c)

    ordered = leaves + internals + [root]
    n_nodes = len(ordered)
    n_leaves = len(leaves)
    idx: dict[int, int] = {id(n): i for i, n in enumerate(ordered)}

    parent = np.full(n_nodes, -1, dtype=np.int32)
    left_child = np.full(n_nodes, -1, dtype=np.int32)
    right_child = np.full(n_nodes, -1, dtype=np.int32)
    edge_len = np.full(n_nodes, math.nan)
    names: list[str] = [""] * n_nodes

    for n in ordered:
        i = idx[id(n)]
        names[i] = n.name.strip()
        edge_len[i] = n.edge_len
        if n.children:
            lc = idx[id(n.children[0])]
            rc = idx[id(n.children[1])]
            left_child[i] = lc
            right_child[i] = rc
            parent[lc] = i
            parent[rc] = i

    edge_len[n_nodes - 1] = math.nan  # root has no parent edge

    tree = HifukuTree(
        parent=parent,
        left_child=left_child,
        right_child=right_child,
        edge_len=edge_len,
        names=names,
        n_nodes=n_nodes,
        n_leaves=n_leaves,
        root=n_nodes - 1,
    )
    tree.node_order = tree.compute_node_order()
    return tree


def _parse_newick(newick: str) -> HifukuTree:
    root_buf = _parse_to_nbuf(newick.strip().rstrip(";"))
    had_poly = _resolve_multifurcations_iterative(root_buf)
    tree = _nbuf_to_arrays(root_buf)
    tree.had_multifurcations = had_poly
    return tree


# ---------------------------------------------------------------------------
# Newick writer (iterative, avoids Python recursion limits)

def _arrays_to_newick(tree: HifukuTree) -> str:
    """
    Serialize a HifukuTree to a Newick string (no trailing semicolon).

    Uses an explicit stack with a state counter so Python's recursion
    limit is not a constraint.
    """
    result: list[str] = []
    # stack entries: (node_idx, n_children_emitted)
    stack: list[tuple[int, int]] = [(tree.root, 0)]

    while stack:
        node, emitted = stack[-1]
        lc = int(tree.left_child[node])
        is_leaf = (lc == -1)

        if is_leaf:
            stack.pop()
            name = _quote_label(tree.names[node])
            el = tree.edge_len[node]
            result.append(f"{name}:{el:.10g}" if math.isfinite(el) else name)

        elif emitted == 0:
            result.append("(")
            stack[-1] = (node, 1)
            stack.append((lc, 0))

        elif emitted == 1:
            result.append(",")
            stack[-1] = (node, 2)
            stack.append((int(tree.right_child[node]), 0))

        else:
            stack.pop()
            result.append(")")
            name = _quote_label(tree.names[node])
            el = tree.edge_len[node]
            if name:
                result.append(name)
            if math.isfinite(el):
                result.append(f":{el:.10g}")

    return "".join(result)


# ---------------------------------------------------------------------------
# Restriction

def _restrict_to_arrays(tree: HifukuTree, keep: set[str]) -> HifukuTree:
    """
    Build the subtree that spans only the taxa in *keep*.

    The walk keeps its own stack and writes the node arrays directly, so it
    holds for a tree of any depth and keeps every edge length exact.

    Pruning leaves some internal nodes with one child. This function removes
    each one and adds its edge length to the surviving child.

    Ref: sukumaran2010dendropy (restriction semantics).
    Ref: minh2020iqtree2 (edge lengths add when a node collapses).
    """
    n_leaves = tree.n_leaves
    lc_in, rc_in = tree.left_child, tree.right_child
    el_in = tree.edge_len

    # Pass 1: kept[v] is the number of kept leaves below v. Post-order stack.
    kept = np.zeros(tree.n_nodes, dtype=np.int64)
    stack: list[tuple[int, bool]] = [(tree.root, False)]
    while stack:
        v, ready = stack.pop()
        if v < n_leaves:
            kept[v] = 1 if tree.names[v] in keep else 0
            continue
        if ready:
            kept[v] = kept[lc_in[v]] + kept[rc_in[v]]
        else:
            stack.append((v, True))
            stack.append((int(lc_in[v]), False))
            stack.append((int(rc_in[v]), False))

    if kept[tree.root] == 0:
        raise ValueError("Restriction produced an empty tree")
    if kept[tree.root] < 2:
        raise ValueError(
            f"Restriction kept {int(kept[tree.root])} taxon; a tree needs 2 or more")

    def _edge(v: int) -> float:
        e = float(el_in[v])
        return e if math.isfinite(e) else 0.0

    def _resolve(v: int) -> tuple[int, float]:
        """Descend past each one-child node. Return the node and the summed edge."""
        total = _edge(v)
        while v >= n_leaves:
            lc, rc = int(lc_in[v]), int(rc_in[v])
            l_ok, r_ok = kept[lc] > 0, kept[rc] > 0
            if l_ok and r_ok:
                break
            v = lc if l_ok else rc
            total += _edge(v)
        return v, total

    # Pass 2: the children of each surviving branch point, by old node index.
    root_l, root_r = int(lc_in[tree.root]), int(rc_in[tree.root])
    sides = [s for s in (root_l, root_r) if kept[s] > 0]
    if len(sides) == 1:
        # One side of the root is gone, so the root goes with it. The edge to
        # the absent root has no meaning, so this drops it.
        new_root, _drop = _resolve(sides[0])
    else:
        new_root = tree.root

    children: dict[int, tuple[int, float, int, float]] = {}
    stack2: list[int] = [new_root]
    while stack2:
        v = stack2.pop()
        if v < n_leaves:
            continue
        cl, el = _resolve(int(lc_in[v]))
        cr, er = _resolve(int(rc_in[v]))
        children[v] = (cl, el, cr, er)
        stack2.append(cl)
        stack2.append(cr)

    # Pass 3: quarimo order. Leaves first in left-first DFS order, then the
    # other internal nodes in that same order, then the root.
    leaves: list[int] = []
    internals: list[int] = []
    stack3: list[int] = [new_root]
    while stack3:
        v = stack3.pop()
        if v not in children:
            leaves.append(v)
            continue
        if v != new_root:
            internals.append(v)
        cl, _el, cr, _er = children[v]
        stack3.append(cr)
        stack3.append(cl)

    ordered = leaves + internals + [new_root]
    n_nodes = len(ordered)
    idx = {v: i for i, v in enumerate(ordered)}

    parent = np.full(n_nodes, -1, dtype=np.int32)
    left_child = np.full(n_nodes, -1, dtype=np.int32)
    right_child = np.full(n_nodes, -1, dtype=np.int32)
    edge_len = np.full(n_nodes, math.nan)
    names: list[str] = [""] * n_nodes

    for v in ordered:
        i = idx[v]
        names[i] = tree.names[v].strip()
        if v in children:
            cl, el, cr, er = children[v]
            left_child[i] = idx[cl]
            right_child[i] = idx[cr]
            parent[idx[cl]] = i
            parent[idx[cr]] = i
            edge_len[idx[cl]] = el
            edge_len[idx[cr]] = er

    edge_len[n_nodes - 1] = math.nan  # the root has no parent edge

    out = HifukuTree(
        parent=parent,
        left_child=left_child,
        right_child=right_child,
        edge_len=edge_len,
        names=names,
        n_nodes=n_nodes,
        n_leaves=len(leaves),
        root=n_nodes - 1,
    )
    out.node_order = out.compute_node_order()
    return out


def restrict_to_common(trees) -> list[HifukuTree]:
    """
    Cut a group of trees down to the taxa that all of them hold.

    A split key covers the whole taxon set of the tree that holds it, so two
    trees key the same bipartition differently when their taxon sets differ.
    The trees this function returns all hold one taxon set, so their keys agree
    and the branch score reads the agreement between them.

    Give this function every tree that one comparison uses, and give it them
    together. A chart compares a gene against three anchors, so the chart
    passes all four trees in one call. All four then sit in one space, which is
    what the barycentric solve needs.

    Parameters
    ----------
    trees : sequence of HifukuTree
        Two or more trees over one global taxon namespace.

    Returns
    -------
    list of HifukuTree
        One tree per input, in the order given. A tree that already holds the
        common taxon set passes through unchanged.

    Raises
    ------
    ValueError
        If fewer than two trees are given, or if the common taxon set holds
        fewer than two taxa.

    Notes
    -----
    - Ref: kuhner1994branch (branch score over shared splits).
    """
    trees = list(trees)
    if len(trees) < 2:
        raise ValueError(f"need 2 or more trees to compare, got {len(trees)}")

    common = set(trees[0].leaf_labels)
    for tree in trees[1:]:
        common &= set(tree.leaf_labels)
    if len(common) < 2:
        raise ValueError(
            f"the trees share {len(common)} taxa; a comparison needs 2 or more")

    keep = sorted(common)
    return [tree if set(tree.leaf_labels) == common else tree.restrict(keep)
            for tree in trees]
