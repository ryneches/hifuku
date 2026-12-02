"""Random rooted binary trees, as newick strings, for tests and benchmarks.

Two generators build a tree by repeated joins of two subtrees:

- :func:`random_newick` joins two subtrees chosen at random from the pool.
  The leaves are ``t0`` to ``t{n-1}``, and the seed fixes the tree.
- :func:`ordered_random_newick` joins two adjacent subtrees, so the leaves
  keep the order of the labels.  The caller passes the random generator, so
  several trees can come from one stream.

The trees are not drawn from a model of evolution.  They give varied shapes
and branch lengths on which two computations of the same quantity can be
compared.
"""
from __future__ import annotations

import numpy as np


def _length(rng, lengths) -> str:
    if np.isscalar(lengths):
        return f"{float(lengths):.6g}"
    return f"{rng.uniform(*lengths):.6g}"


def random_newick(n_leaves: int, seed: int, lengths=(0.01, 0.9)) -> str:
    """Return a random rooted binary tree with leaves ``t0`` to ``t{n-1}``.

    Each join takes two subtrees chosen at random from the pool.  ``lengths``
    is a range ``(low, high)`` from which each branch length is drawn
    uniformly, or one number for every branch.  A single number draws no
    lengths, so the random stream goes to the joins alone.

    Raises
    ------
    ValueError
        If ``n_leaves`` is below two.
    """
    if n_leaves < 2:
        raise ValueError(f"a tree needs at least two leaves, not {n_leaves}")
    rng = np.random.default_rng(seed)
    pool = [f"t{i}:{_length(rng, lengths)}" for i in range(n_leaves)]
    while len(pool) > 1:
        i, j = (int(x) for x in rng.choice(len(pool), 2, replace=False))
        a, b = pool[max(i, j)], pool[min(i, j)]
        for k in sorted((i, j), reverse=True):
            pool.pop(k)
        pool.append(f"({a},{b}):{_length(rng, lengths)}")
    return pool[0].rsplit(":", 1)[0] + ";"


def ordered_random_newick(labels, rng, lengths=(0.05, 0.5)) -> str:
    """Return a random rooted binary tree whose leaves keep the order of ``labels``.

    Each join takes two adjacent subtrees, at a random position.  Each branch
    length is drawn uniformly from ``lengths``, a range ``(low, high)``.
    ``rng`` is a NumPy random generator, which the caller can share between
    trees.

    Raises
    ------
    ValueError
        If there are fewer than two labels.
    """
    if len(labels) < 2:
        raise ValueError(f"a tree needs at least two leaves, not {len(labels)}")
    nodes = [f"{x}:{_length(rng, lengths)}" for x in labels]
    while len(nodes) > 1:
        i = rng.integers(0, len(nodes) - 1)
        a, b = nodes.pop(i), nodes.pop(i)
        nodes.insert(i, f"({a},{b}):{_length(rng, lengths)}")
    return nodes[0].rsplit(":", 1)[0] + ";"
