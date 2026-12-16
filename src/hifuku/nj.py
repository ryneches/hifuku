"""
Neighbor-joining anchor tree computation.

Computes a corrected pairwise distance matrix from a compressed alignment, then
joins neighbors to produce a HifukuTree restricted to the global taxon
namespace.

Distance corrections
--------------------
DNA: Jukes-Cantor (1969) single-parameter correction applied to the observed
    p-distance (fraction of differing unambiguous sites):

        d = -(3/4) * ln(1 - (4/3) * p)

    Saturates when p >= 3/4; those pairs are capped at _SATURATED_DIST.
    Ref: jukes1969.

Protein: Kimura (1983) single-parameter correction:

        d = -ln(1 - p - 0.2 * p^2)

    Saturates when 1 - p - 0.2*p^2 <= 0; those pairs are capped.
    Ref: kimura1983.

Both corrections are analytic single-parameter formulas appropriate for NJ
anchor seeds, which need only reliable relative distances, not a model-based
ML pairwise distance.

Both take the logarithm correctly rounded (``hifuku.correctly_rounded.log``),
not with ``math.log``, whose last bit depends on the platform's library.  A
one-bit change in a distance can break a near tie between two joins, and so
change the tree, the chart and every survey on it.  A correctly rounded
logarithm gives the same distances on every platform and in the browser.
Ref: ziv1991fast.

Negative branch lengths (an artifact of the NJ algorithm on non-tree-metric
input) are clamped to zero before the tree is returned.

``_neighbor_join`` builds the tree.  It is a function of the labels and the
distance matrix alone, so two runs on one alignment give one tree.  The anchor
trees fix the chart, and a chart that moves between runs makes two surveys
impossible to compare.

Ref: saitou1987nj (neighbor-joining algorithm).
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from hifuku.constants import (
    MIN_TAXON_OCCUPANCY,
    SATURATED_PAIR_WARN_FRAC,
    _SATURATED_DIST,
)
from hifuku.correctly_rounded import log as _log
from hifuku.taxa import TaxonTable
from hifuku.tree_io import HifukuTree, read_tree

#: The observed proportion of differences at which the Kimura (1983)
#: correction stops inverting, the positive root of 1 - p - p**2/5.
_KIMURA_P_SATURATING: float = (3.0 * math.sqrt(5.0) - 5.0) / 2.0


class SaturatedDistanceWarning(UserWarning):
    """A pair of sequences is too divergent for the correction to invert.

    Both corrections take a logarithm of a term that falls to zero as the
    observed difference grows.  Past that point the correction has no value to
    return, and the pair is capped at ``_SATURATED_DIST``.  The capped distance
    is finite and neighbor joining proceeds, but it is a floor on that pair's
    divergence rather than a measurement of it.

    Raised only when the capped pairs are numerous enough that the tree should
    not be trusted, which is when a quartet commonly holds two of them.  Two
    capped pairs in a quartet carry the same constant, so two of the three
    four-point sums agree because the constant equals itself, and the condition
    neighbor joining relies on is met without consulting the sequences.
    ``SATURATED_PAIR_WARN_FRAC`` fixes where that begins.

    Below that fraction the capped pairs are recorded rather than announced:
    ``DistanceCorrectionStats`` carries them, and a survey writes them to its
    file, so a reader judges the tree from the record.  A handful of capped
    pairs is a property of divergent data rather than a fault in the run.

    This is saturation of the sequence distance, and it says nothing about
    whether the tree metric has lost resolution.  The metric reports that
    separately as ``B_frac``, the fraction of split length two trees hold in
    common.  A gene whose alignment carries saturated pairs can still give a
    tree the metric reads with room to spare, and the two are quoted
    separately.
    """

if TYPE_CHECKING:
    from hifuku.alignment import Alignment


# Large finite distance substituted when the correction formula saturates.

# DNA: 4-bit state encoding (concept from libpll-2 9be0d0a, src/maps.c,
# pll_map_nt; see alignment.py).
# A=1, C=2, G=4, T=8. Unambiguous iff exactly one bit is set.
_DNA_UNAMBIG: frozenset[int] = frozenset({1, 2, 4, 8})

# AA: 0-based 20-state encoding. Codes 0..19 are unambiguous; 20 = gap/X.
_AA_AMBIG_CODE: int = 20


# ---------------------------------------------------------------------------
# Pairwise p-distance

def _p_distances(alignment: "Alignment") -> np.ndarray:
    """
    Return the n_local x n_local matrix of observed p-distances.

    Each entry p[i,j] = n_diff / n_comparable, where n_comparable counts sites
    at which both taxa carry an unambiguous state (not gap, not ambiguity code).
    Pairs with no comparable sites receive p = 0.75 (DNA) or 1.0 (AA), placing
    them in the saturated regime of the downstream correction formula.
    """
    patterns = alignment.patterns          # (n_local, n_patterns), uint8
    weights = alignment.weights.astype(np.float64)  # (n_patterns,)
    n = patterns.shape[0]

    if alignment.seq_type == "DNA":
        # Unambiguous: exactly one bit set out of {A=1, C=2, G=4, T=8}.
        unambig = (
            (patterns == 1) | (patterns == 2) |
            (patterns == 4) | (patterns == 8)
        )  # (n_local, n_patterns), bool
        sat_p = 0.75
    else:
        # AA: codes 0..19 unambiguous; 20 = gap/X/ambiguous.
        unambig = (patterns < _AA_AMBIG_CODE)  # (n_local, n_patterns), bool
        sat_p = 1.0

    # Both counts this needs are matrix products, so the whole matrix is two
    # of them rather than a loop over the pairs.  A pair contributes to
    # ``n_comp`` at a column where both carry a state, and to ``n_same`` where
    # both carry the same one, so
    #
    #     n_comp = (U * w) U^T,    n_same = sum_s (A_s * w) A_s^T,
    #
    # with ``U`` the indicator of an unambiguous state and ``A_s`` the indicator
    # of state ``s``.  Stacking the ``A_s`` along the column axis makes the sum
    # over states one product as well.  The differing count is the difference of
    # the two, which avoids comparing the sequences pair by pair.
    unambig_w = unambig * weights
    n_comp = unambig_w @ unambig.T.astype(np.float64)

    n_states = 4 if alignment.seq_type == "DNA" else 20
    if alignment.seq_type == "DNA":
        # 1, 2, 4, 8 are the unambiguous codes; map them onto 0..3.
        code = np.full(patterns.shape, -1, dtype=np.int64)
        for slot, bit in enumerate((1, 2, 4, 8)):
            code[patterns == bit] = slot
    else:
        code = np.where(unambig, patterns.astype(np.int64), -1)

    n_patterns = patterns.shape[1]
    onehot = np.zeros((n, n_patterns * n_states), dtype=np.float64)
    rows, cols = np.nonzero(unambig)
    onehot[rows, cols * n_states + code[rows, cols]] = 1.0
    n_same = (onehot * np.repeat(weights, n_states)) @ onehot.T

    with np.errstate(invalid="ignore", divide="ignore"):
        p_dist = (n_comp - n_same) / n_comp
    # A pair with no comparable column has nothing to divide.  It takes the
    # value that puts it in the saturated regime of the correction, which is
    # where a pair with nothing in common belongs.
    p_dist[n_comp == 0.0] = sat_p
    np.fill_diagonal(p_dist, 0.0)
    # The product is symmetric in exact arithmetic and can differ in the last
    # bit, and the join reads the matrix as symmetric.
    p_dist = (p_dist + p_dist.T) / 2.0
    return p_dist


# ---------------------------------------------------------------------------
# Distance corrections

def _jc69_correct(p_dist: np.ndarray) -> tuple[np.ndarray, list]:
    """
    Apply the Jukes-Cantor (1969) DNA distance correction.

    Returns the matrix and the list of pairs the correction could not invert,
    which the caller records and judges.  A correction reports what it did and
    decides nothing.

    d = -(3/4) * ln(1 - (4/3) * p)

    Pairs with p >= 3/4 are capped at _SATURATED_DIST with a warning.
    Ref: jukes1969.
    """
    n = p_dist.shape[0]
    d = np.zeros((n, n), dtype=np.float64)
    sat: list[tuple[int, int]] = []

    for i in range(n):
        for j in range(i + 1, n):
            p = p_dist[i, j]
            if p >= 0.75:
                d[i, j] = d[j, i] = _SATURATED_DIST
                sat.append((i, j))
            else:
                v = -(3.0 / 4.0) * _log(1.0 - (4.0 / 3.0) * p)
                d[i, j] = d[j, i] = v

    return d, sat


def _kimura83_correct(p_dist: np.ndarray) -> tuple[np.ndarray, list]:
    """
    Apply the Kimura (1983) protein distance correction.

    Returns the matrix and the list of pairs the correction could not invert,
    which the caller records and judges.  A correction reports what it did and
    decides nothing.

    d = -ln(1 - p - 0.2 * p^2)

    Pairs where 1 - p - 0.2*p^2 <= 0 are capped at _SATURATED_DIST.
    Ref: kimura1983.
    """
    n = p_dist.shape[0]
    d = np.zeros((n, n), dtype=np.float64)
    sat: list[tuple[int, int]] = []

    for i in range(n):
        for j in range(i + 1, n):
            p = p_dist[i, j]
            arg = 1.0 - p - 0.2 * p * p
            if arg <= 0.0:
                d[i, j] = d[j, i] = _SATURATED_DIST
                sat.append((i, j))
            else:
                d[i, j] = d[j, i] = -_log(arg)

    return d, sat


@dataclass(frozen=True)
class DistanceCorrectionStats:
    """What the distance correction did to one alignment.

    Neighbor joining recovers a topology from an additive matrix
    (saitou1987nj), and the correction is what restores additivity to an
    observed proportion of differences.  A pair the correction cannot invert is
    capped, and the capped value is neither that pair's distance nor an additive
    estimate of it.  How many pairs that happened to, and how far the cap sits
    above the distances it sits among, are what a reader needs to judge the tree
    that came out.

    Attributes
    ----------
    model : str
        The correction applied, ``"jukes_cantor_1969"`` or ``"kimura_1983"``.
    p_saturating : float
        The observed proportion of differences at which the correction stops
        inverting.  3/4 for Jukes-Cantor, ``(3 sqrt(5) - 5) / 2`` for Kimura.
    n_taxa, n_pairs : int
        The size of the matrix and the count of pairs in its upper triangle.
    n_taxa_dropped : int
        Taxa of the alignment the matrix leaves out, for holding no residue or
        for falling below the occupancy floor.  See ``tree_distances``.
    n_saturated : int
        Pairs capped at ``_SATURATED_DIST``.
    saturated_pairs : np.ndarray
        ``(n_saturated, 2)`` int32 local taxon indices, in upper-triangle order.
    cap : float
        The value a capped pair received.
    d_median, d_p95, d_max : float
        The corrected distances the correction could invert.  The cap is read
        against these: a cap far above ``d_max`` puts a capped pair outside the
        range of everything measured, and a cap close to it does not.
    """

    model: str
    p_saturating: float
    n_taxa: int
    n_taxa_dropped: int
    n_pairs: int
    n_saturated: int
    saturated_pairs: np.ndarray
    cap: float
    d_median: float
    d_p95: float
    d_max: float

    @property
    def saturated_fraction(self) -> float:
        """Capped pairs over all pairs."""
        return self.n_saturated / self.n_pairs if self.n_pairs else 0.0

    @property
    def quartets_with_two_caps(self) -> float:
        """The share of quartets holding two or more capped pairs.

        A quartet holds six pairs, so with the capped pairs spread evenly this
        is ``1 - (1-f)^6 - 6 f (1-f)^5``.  Two caps in one quartet carry the
        same constant, so two of the three four-point sums agree because the
        constant equals itself and the condition reports additivity without
        consulting the sequences.

        Ref: saitou1987nj (the four-point condition).
        """
        f = self.saturated_fraction
        return 1.0 - (1.0 - f) ** 6 - 6.0 * f * (1.0 - f) ** 5


def taxon_occupancy(alignment: "Alignment") -> np.ndarray:
    """The fraction of alignment sites at which each taxon carries a residue.

    A set of alignments is often taxon-matched: one alignment per gene, each
    holding a row for every taxon in the study, so that the set can be
    concatenated and analyzed as one partitioned matrix.  A taxon that lacks a
    gene is then an all-gap row in that gene's alignment.  That is a correct
    alignment and the right shape for a concatenated species tree, where the
    other partitions place the taxon.

    A per-gene tree is a different use, and there the row cannot be placed at
    all: nothing in it can be compared with anything, so every distance from it
    is capped and it enters the tree wherever the cap puts it.

    An all-gap row is the extreme of a continuous problem. A taxon whose gene is
    truncated or fragmentary carries some sites, and how few is too few to place
    it reliably is a matter of degree. This reports the degree and leaves the
    threshold to the caller.

    Returns
    -------
    np.ndarray
        float64, shape ``(n_local,)``, in [0, 1], indexed by local taxon
        position. Sites are counted with their pattern weights.

    See Also
    --------
    tree_distances : applies ``MIN_TAXON_OCCUPANCY`` and drops the rest.

    Notes
    -----
    trimAl removes a sequence on a related but distinct reading. Its residue
    overlap score asks, for each residue, what fraction of the other sequences
    hold the same element type at that column, counting a gap that meets other
    gaps as agreement; its sequence overlap score is the percentage of a
    sequence's residues passing that, and a sequence below ``-seqoverlap`` is
    removed. The worked example deploys ``-resoverlap 0.75`` with
    ``-seqoverlap 75``. That score measures how well a sequence agrees with the
    others, which is what an alignment trimmer wants. Occupancy measures how
    much of the sequence there is to compare, which is what decides whether a
    distance from it can be estimated.

    Ref: capella2009trimal (section 1.2.5, 1.2.6 and 1.3.6 of the supplement).
    """
    patterns = alignment.patterns
    weights = alignment.weights.astype(np.float64)
    if alignment.seq_type == "DNA":
        unambig = np.isin(patterns, list(_DNA_UNAMBIG))
    else:
        unambig = patterns < _AA_AMBIG_CODE
    total = weights.sum()
    if total <= 0.0:
        return np.zeros(patterns.shape[0], dtype=np.float64)
    return (unambig * weights).sum(axis=1) / total


def tree_distances(alignment: "Alignment",
                   min_occupancy: float = MIN_TAXON_OCCUPANCY):
    """The matrix neighbor joining should use, its labels, and the statistics.

    Two things decide which taxa the matrix covers.  A taxon carrying no residue
    is always dropped, whatever ``min_occupancy`` says, because nothing in it
    can be compared and every distance from it would be capped.  Beyond that,
    ``min_occupancy`` is an inclusive floor on the fraction of sites a taxon
    holds, and its default of zero asks for nothing further.

    Raising it trades taxa for reliability, and where that trade falls is a
    property of the alignment.  A marker-gene set drawn from whole genomes is
    usually close to bimodal, with a taxon either absent or nearly complete, so
    any floor from nothing up to most of the sites keeps the same taxa; a
    fragmentary alignment has no such plateau and gives up most of its taxa for
    the same gain.  ``MIN_TAXON_OCCUPANCY`` records both readings.

    ``nj_tree`` builds its tree from this, and a caller recording what the
    correction did records the same numbers, so the record describes the matrix
    the tree came from rather than one nobody used.

    Returns
    -------
    (np.ndarray, list[str], DistanceCorrectionStats)
        The matrix, the labels it is indexed by, and what the correction did to
        it.  ``stats.n_taxa_dropped`` says how many taxa were left out.
    """
    occupancy = taxon_occupancy(alignment)
    rows = np.flatnonzero((occupancy > 0.0) & (occupancy >= min_occupancy))
    labels = [alignment.index.labels[int(i)] for i in rows]
    d_corr, stats = corrected_distances(alignment, rows=rows)
    return d_corr, labels, stats


def corrected_distances(
    alignment: "Alignment",
    rows: np.ndarray | None = None,
) -> tuple[np.ndarray, DistanceCorrectionStats]:
    """The corrected pairwise distance matrix, and what the correction did.

    ``rows`` selects local taxa, and the matrix is over those in the order
    given.  Passing None reads every taxon of the alignment, including any that
    carries no residue; ``tree_distances`` is the entry point that drops those.

    The model follows the sequence type: Jukes-Cantor (1969) for DNA and
    Kimura (1983) for protein.  Both turn an observed proportion of differing
    sites into an additive distance, and both stop inverting once that
    proportion passes a threshold the formula fixes.

    This is the one place the distances are built, so ``nj_tree`` and a caller
    recording the statistics read the same numbers.

    Ref: jukes1969, kimura1983 (the corrections), saitou1987nj (what neighbor
    joining asks of the matrix).
    """
    p_dist = _p_distances(alignment)
    n_all = p_dist.shape[0]
    if rows is not None:
        rows = np.asarray(rows, dtype=np.int64)
        p_dist = p_dist[np.ix_(rows, rows)]
    if alignment.seq_type == "DNA":
        d_corr, sat = _jc69_correct(p_dist)
        model, p_sat = "jukes_cantor_1969", 0.75
    else:
        d_corr, sat = _kimura83_correct(p_dist)
        model, p_sat = "kimura_1983", _KIMURA_P_SATURATING

    n = d_corr.shape[0]
    upper = np.triu_indices(n, 1)
    vals = d_corr[upper]
    invertible = vals[vals < _SATURATED_DIST]
    if invertible.size == 0:
        median = p95 = dmax = float("nan")
    else:
        median = float(np.median(invertible))
        p95 = float(np.percentile(invertible, 95))
        dmax = float(invertible.max())

    stats = DistanceCorrectionStats(
        model=model,
        p_saturating=float(p_sat),
        n_taxa=int(n),
        n_taxa_dropped=int(n_all - n),
        n_pairs=int(n * (n - 1) // 2),
        n_saturated=len(sat),
        saturated_pairs=np.array(sat, dtype=np.int32).reshape(-1, 2),
        cap=float(_SATURATED_DIST),
        d_median=median,
        d_p95=p95,
        d_max=dmax,
    )
    return d_corr, stats


# ---------------------------------------------------------------------------
# Neighbor joining

def _fmt(x: float) -> str:
    """Format a branch length so that a parse returns the same float."""
    return repr(float(x))


def _neighbor_join(labels: list[str], dist_matrix: np.ndarray) -> str:
    """Build a neighbor-joining tree and return it as a newick string.

    The result is a function of ``labels`` and ``dist_matrix`` alone.  Repeated
    calls give the same string, and a permutation of the input order gives the
    same string, because every choice below breaks ties on the label and every
    sum runs over a fixed order.  Determinism is a requirement, not a
    convenience: the anchor trees fix the chart, and a chart that moves between
    runs makes two surveys incomparable.

    The algorithm is the standard one.  With ``m`` active units and row sums
    ``r_i = sum_k D_ik``, join the pair that minimizes

        Q_ij = (m - 2) D_ij - r_i - r_j

    which is the pair that minimizes the total length of the resulting tree.
    The new node ``u`` gets

        L_iu = D_ij / 2 + (r_i - r_j) / (2 (m - 2)),  L_ju = D_ij - L_iu

    and the matrix reduces by ``D_uk = (D_ik + D_jk - D_ij) / 2``, which is the
    distance from ``u`` to ``k``.  Three units remain at the end and fix one
    unrooted tree.

    Ref: saitou1987nj.  Each identity is verified in
    ``docs/theory/algebra/saitou1987nj-neighbor-joining.py``.

    Parameters
    ----------
    labels : list[str]
        Taxon labels, one per row of ``dist_matrix``.
    dist_matrix : numpy.ndarray
        Square symmetric matrix of pairwise distances.

    Returns
    -------
    str
        Newick string with a bifurcating root.  The root sits at the middle of
        one edge of the unrooted tree, so the two root edges are the two halves
        of one split.
    """
    m = len(labels)
    if m < 3:
        raise ValueError(f"neighbor joining needs at least 3 taxa, got {m}")

    # The rows go into label order before anything is summed.  Every sum below
    # then runs over one fixed order whatever order the caller passed, which is
    # what makes the result a function of the labels and the distances alone.
    order = sorted(range(m), key=lambda k: labels[k])
    labels = [labels[k] for k in order]
    D = np.array(dist_matrix, dtype=np.float64, copy=True)[np.ix_(order, order)]
    return _newick_from_joins(labels, D)


def _newick_from_joins(labels: list[str], D: np.ndarray) -> str:
    """Assemble the newick from the compiled search over ``D``.

    ``labels`` is in canonical order and ``D`` matches it.  The search reports
    which units it joined and what branch length each took; this turns that into
    the string, which keeps the text handling out of the compiled code.
    """
    from hifuku.nj_core import nj_joins

    m = len(labels)
    key_rank = np.arange(m, dtype=np.int64)
    joins_i, joins_j, len_i, len_j, tail_units, tail_len, tail_keys = nj_joins(
        D, key_rank)

    # Unit 0..m-1 are the leaves; a join makes the next unit above those.
    frag: dict[int, str] = {u: labels[u] for u in range(m)}
    key: dict[int, str] = {u: labels[u] for u in range(m)}
    next_unit = m
    for a, b, la, lb in zip(joins_i, joins_j, len_i, len_j):
        a, b = int(a), int(b)
        left, right = (a, la), (b, lb)
        if key[b] < key[a]:
            left, right = right, left
        frag[next_unit] = (f"({frag[left[0]]}:{_fmt(left[1])},"
                           f"{frag[right[0]]}:{_fmt(right[1])})")
        key[next_unit] = min(key[a], key[b])
        next_unit += 1

    # Three units remain around one internal node.  Root at the middle of the
    # edge to the last of them in key order, which keeps the tree binary and
    # puts the root on a fixed edge.
    units = [int(u) for u in tail_units]
    a, b, c = sorted(range(3), key=lambda k: key[units[k]])
    half = tail_len[c] / 2.0
    inner = (f"({frag[units[a]]}:{_fmt(tail_len[a])},"
             f"{frag[units[b]]}:{_fmt(tail_len[b])})")
    return f"({inner}:{_fmt(half)},{frag[units[c]]}:{_fmt(half)});"


def _neighbor_join_reference(labels: list[str], dist_matrix: np.ndarray) -> str:
    """The join, written plainly, as the reference the compiled search matches.

    Kept because the compiled search reads nothing like the algorithm it runs:
    it holds the matrix at full size, maintains the row sums, and reuses slots.
    This is what those optimizations are checked against.
    """
    m = len(labels)
    if m < 3:
        raise ValueError(f"neighbor joining needs at least 3 taxa, got {m}")

    D = np.array(dist_matrix, dtype=np.float64, copy=True)
    # Each active unit carries its newick fragment and its canonical key.  The
    # key is the smallest label in the subtree, which orders children and breaks
    # ties without reference to the input order.
    frag = list(labels)
    key = list(labels)

    while len(frag) > 3:
        n = len(frag)
        # Sum each row from the smallest distance upward.  Sorting first makes
        # the sum a function of the multiset of distances, so a permutation of
        # the input gives the identical float, and adding small terms first
        # keeps the rounding error low.
        r = np.sort(D, axis=1).sum(axis=1)
        Q = (n - 2) * D - r[:, None] - r[None, :]
        # Search the strict upper triangle so a pair is considered once.  The
        # tie break is the first pair in canonical key order.  Ranking every
        # pair by key costs more than the join, and all but the least Q is
        # thrown away, so this ranks only the pairs that hold the least Q.
        col = np.arange(n)
        Q_upper = np.where(col[:, None] < col[None, :], Q, np.inf)
        rows, cols = np.nonzero(Q_upper == Q_upper.min())
        if len(rows) == 1:
            i, j = int(rows[0]), int(cols[0])
        else:
            i, j = min(((int(a), int(b)) for a, b in zip(rows, cols)),
                       key=lambda pair: (key[pair[0]], key[pair[1]]))

        d_ij = D[i, j]
        L_iu = d_ij / 2.0 + (r[i] - r[j]) / (2.0 * (n - 2))
        L_ju = d_ij - L_iu

        left, right = (i, L_iu), (j, L_ju)
        if key[j] < key[i]:
            left, right = right, left
        new_frag = (f"({frag[left[0]]}:{_fmt(left[1])},"
                    f"{frag[right[0]]}:{_fmt(right[1])})")
        new_key = min(key[i], key[j])

        # Distances from the new node to every remaining unit.
        d_u = (D[i, :] + D[j, :] - d_ij) / 2.0
        keep = [k for k in range(n) if k not in (i, j)]
        D_next = np.empty((len(keep) + 1, len(keep) + 1), dtype=np.float64)
        D_next[:-1, :-1] = D[np.ix_(keep, keep)]
        D_next[-1, :-1] = d_u[keep]
        D_next[:-1, -1] = d_u[keep]
        D_next[-1, -1] = 0.0

        D = D_next
        frag = [frag[k] for k in keep] + [new_frag]
        key = [key[k] for k in keep] + [new_key]

    # Three units remain around one internal node.  Their branch lengths to that
    # node follow from the three pairwise distances.
    lengths = [
        (D[0, 1] + D[0, 2] - D[1, 2]) / 2.0,
        (D[0, 1] + D[1, 2] - D[0, 2]) / 2.0,
        (D[0, 2] + D[1, 2] - D[0, 1]) / 2.0,
    ]
    a, b, c = sorted(range(3), key=lambda k: key[k])
    # Root at the middle of the edge to the last unit in key order.  The other
    # two stay joined under the internal node, which keeps the tree binary and
    # puts the root on a fixed edge.
    half = lengths[c] / 2.0
    inner = (f"({frag[a]}:{_fmt(lengths[a])},{frag[b]}:{_fmt(lengths[b])})")
    return f"({inner}:{_fmt(half)},{frag[c]}:{_fmt(half)});"


# ---------------------------------------------------------------------------
# Public API

def nj_tree(alignment: "Alignment", taxon_table: TaxonTable,
            label: str = "",
            min_occupancy: float = MIN_TAXON_OCCUPANCY) -> HifukuTree:
    """
    Compute a neighbor-joining anchor tree from a compressed alignment.

    The NJ algorithm runs on all of the alignment's local taxa. The returned
    HifukuTree is restricted to the taxa currently in *taxon_table*, so the
    caller controls the effective namespace by pre-populating *taxon_table*.

    Negative branch lengths produced by the NJ algorithm (a known artifact
    on non-tree-metric distance matrices) are clamped to zero.

    Parameters
    ----------
    alignment :
        Compressed alignment (DNA or AA) produced by ``load_alignment``.
    taxon_table :
        Shared global TaxonTable.  Leaf taxa from the NJ tree that are in
        this table are kept; the rest are pruned.  Any kept taxa not already
        in the table are registered via ``require``.
    label :
        The gene this alignment holds, named in the warning the distance
        correction may raise.  A caller building several trees at once passes
        it so that a reader can tell which gene the warning is about.
    min_occupancy :
        The fraction of the alignment's sites a taxon must carry to be placed.
        A taxon carrying nothing is dropped whatever this says.  Raise it for a
        fragmentary alignment, where taxa that carry a little of the gene leave
        pairs the correction cannot read; see ``tree_distances`` for what the
        trade costs and ``MIN_TAXON_OCCUPANCY`` for the default.

    Returns
    -------
    HifukuTree
        NJ tree restricted to *taxon_table*, with ``global_leaf_indices`` set.

    Notes
    -----
    Distance model (per seq_type):

    - ``'DNA'``: Jukes-Cantor 1969 correction, d = -(3/4) ln(1-(4/3)p).
      Ref: jukes1969.
    - ``'AA'``: Kimura 1983 correction, d = -ln(1-p-0.2p^2).
      Ref: kimura1983.

    Saturated pairs are capped at a large finite distance; see _SATURATED_DIST.

    Neighbor-joining: Ref: saitou1987nj.
    """
    # The matrix, and the taxa it covers.  A taxon carrying no residue is left
    # out: nothing in it can be compared, so every distance from it would be
    # capped and it would enter the tree wherever the cap put it.
    d_corr, labels, stats = tree_distances(alignment,
                                           min_occupancy=min_occupancy)
    if len(labels) < 3:
        n_all = len(alignment.index.labels)
        raise ValueError(
            f"Alignment has {n_all} taxa, of which {len(labels)} carry enough "
            f"of the gene to be placed; NJ requires at least 3."
        )

    if stats.saturated_fraction > SATURATED_PAIR_WARN_FRAC:
        if math.isnan(stats.d_median):
            against = "and no pair was near enough for it to invert at all"
        else:
            against = (f"against a median of {stats.d_median:.2f} over the "
                       f"pairs it could invert")
        who = f"{label}: " if label else ""
        # Point at the lever.  A capped pair usually means the two sequences
        # overlap on too little of the alignment rather than that they are
        # genuinely that far apart, and asking for more of the gene removes
        # those pairs by removing the taxa that cannot supply them.
        held = (f"at min_occupancy {min_occupancy:g}"
                if min_occupancy > 0.0 else
                "with only the taxa carrying nothing left out")
        warnings.warn(
            f"{who}{stats.model}: {stats.n_saturated} of {stats.n_pairs} pairs "
            f"({stats.saturated_fraction:.1%}) are too divergent for the "
            f"correction to invert and are capped at {stats.cap}, {against}. "
            f"About {stats.quartets_with_two_caps:.0%} of quartets then hold "
            f"two capped pairs, which carry the same value, so the four-point "
            f"condition neighbor joining relies on is met by that value rather "
            f"than by the sequences. Read this tree as one whose topology is "
            f"not supported by the data on that fraction of its quartets. "
            f"This tree keeps {stats.n_taxa} taxa {held} and leaves out "
            f"{stats.n_taxa_dropped}. A pair is usually capped for overlapping "
            f"on too little of the alignment rather than for being that far "
            f"apart, so raising min_occupancy, which asks each taxon to carry "
            f"more of the gene, is what removes these pairs; it trades taxa for "
            f"that, and how many depends on the alignment.",
            SaturatedDistanceWarning,
            stacklevel=2,
        )

    # Run neighbor joining and parse the newick into a temporary local
    # TaxonTable, so that pruned taxa never reach the global namespace.
    newick = _neighbor_join(list(labels), d_corr)
    local_tt = TaxonTable()
    tree = read_tree(newick, local_tt, from_string=True)

    # Clamp negative branch lengths (NJ artifact on non-tree-metric input).
    neg_mask = tree.edge_len < 0.0
    if np.any(neg_mask):
        tree.edge_len[neg_mask] = 0.0

    # Restrict to the labels currently in the caller's taxon_table (the
    # shared global namespace).  Using a local_tt above avoids accidentally
    # registering pruned taxa into the global namespace.
    ns_set = set(taxon_table.labels)
    keep = [lbl for lbl in tree.leaf_labels if lbl in ns_set]
    if len(keep) < 3:
        raise ValueError(
            f"Fewer than 3 NJ tree taxa are in the global namespace "
            f"({len(keep)} kept from {tree.n_leaves} in the tree)."
        )
    result = tree if len(keep) == tree.n_leaves else tree.restrict(keep)

    # Register kept taxa into the global namespace and set global_leaf_indices.
    for lbl in result.leaf_labels:
        taxon_table.require(lbl)
    glidx = np.full(result.n_nodes, -1, dtype=np.int32)
    for i in range(result.n_leaves):
        glidx[i] = taxon_table.index_of(result.names[i])
    result.global_leaf_indices = glidx

    return result
