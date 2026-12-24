"""Choose a pool of anchors by scoring a random sample of the candidates.

A chart is a coordinate system built on three anchor trees, and a gene is
charted on anchors it need not be one of.  A gene set of a few hundred genes
therefore does not want a few hundred anchors: it wants a few dozen, and the
question is which.

The pools of k anchors out of n genes number C(n, k), which no exhaustive
search can score.  This module scores a random sample of them instead and
reports what the sample earns: the best of m draws is a top-q pool with
probability 1 - (1 - q)^m, so the draws that earn a confidence c are
log(1 - c) / log(1 - q), whatever C(n, k) is.

The claim is about rank.  How much worse a top-q pool is than the best pool
depends on how the scores spread over the candidates, which the argument does
not fix, so nothing here reports a distance from the best.  A pool chosen to
spread over the gene set is scored alongside the sample, which is what tells a
reader whether sampling found anything the heuristic would not have.

Ref: bergstra2012random, for the practice.  The identities are verified in
``docs/theory/algebra/bergstra2012random-sample-confidence.py``.
"""
from __future__ import annotations

import itertools
import math
import warnings
from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from hifuku.anchor_triangle import anchor_assessments
from hifuku.charts import (LooseAnchorFrameWarning, PlacementFloorWarning,
                           UnplacedGeneError, assign_genes, farthest_point_pool,
                           framework_score, pool_table,
                           warn_placement_refusals)
from hifuku.constants import (QUARTET_MIN_TAXA, SEARCH_CONFIDENCE,
                              SEARCH_MAX_DISCARDS, SEARCH_QUANTILE)
from hifuku.metric import QuartetMetric


def draws_for_confidence(quantile: float = SEARCH_QUANTILE,
                         confidence: float = SEARCH_CONFIDENCE) -> int:
    """How many pools to draw to earn a confidence about the best of them.

    Parameters
    ----------
    quantile : float
        The fraction of all pools the best draw is to fall in, in (0, 1).
    confidence : float
        The probability of that, in (0, 1).  This is the confidence asked for;
        what a search earns depends on the draws it took, and
        :class:`SearchResult` reports that.

    Returns
    -------
    int
        ``ceil(log(1 - confidence) / log(1 - quantile))``, which does not
        depend on how many pools there are.
    """
    if not 0.0 < quantile < 1.0:
        raise ValueError(f"quantile must be in (0, 1), got {quantile}")
    if not 0.0 < confidence < 1.0:
        raise ValueError(f"confidence must be in (0, 1), got {confidence}")
    return int(math.ceil(math.log1p(-confidence) / math.log1p(-quantile)))


@dataclass(frozen=True)
class SearchResult:
    """The framework a search chose, and what the search was.

    Attributes
    ----------
    pool : numpy.ndarray
        The chosen anchors, as indices into the gene set given to the search.
    chosen : numpy.ndarray
        The chosen charts, as row indices into the pool's own triples.
    anchors : list[tuple[str, str, str]]
        Those charts as anchor labels, ready for a ``FrameworkSpec``.
    genes : list[list[str]]
        The genes assigned to each chart, in the same order.
    score : float
        The chosen framework's score, from :func:`~hifuku.charts.framework_score`.
    seed, draws, quantile : int or float
        What the search was, enough to run it again.
    confidence : float
        The probability that the chosen pool ranks in the best ``quantile`` of
        all the pools.  It is what ``draws`` earns, which is not always what the
        caller asked for: a caller who sets ``draws`` below what the confidence
        needs gets the confidence those draws support.  An exhaustive search
        scored every pool, so this is 1.
    discarded : int
        Pools thrown away because they made no usable chart or left a gene on
        none of theirs.
    exhaustive : bool
        True when the search scored every pool rather than a sample, which
        happens when the draws asked for reach the number of pools.  Such a
        search found the best pool, and its confidence is 1.
    heuristic_score : float
        The score of the pool chosen to spread over the gene set.
    heuristic_won : bool
        True when that pool scored at least as well as every draw.
    loose_frame : bool
        True when the chosen charts leave part of the anchor set free to turn.
        Recorded rather than refused, because the charts are still charts.
    scored : list
        Every pool scored and its score, as ``(tuple_of_indices, score)``, in
        the order drawn.
    table : ChartTable or None
        The chosen pool's own table, so a caller need not measure it again.
    """

    pool: np.ndarray
    chosen: np.ndarray
    anchors: list
    genes: list
    score: float
    seed: int
    draws: int
    quantile: float
    confidence: float
    discarded: int
    exhaustive: bool
    heuristic_score: float
    heuristic_won: bool
    loose_frame: bool
    scored: list = field(default_factory=list)
    table: object = None


def _score_pool(indices, trees, labels, D, B, metric, genes, gene_trees,
                tol, q_min, b_frac_min, floor=None, cache=None):
    """Score one candidate pool, or report why it is not a candidate.

    Returns ``(score, chosen, anchors, genes, loose)``, or raises ValueError
    when the pool makes no usable chart or leaves a gene on none of its charts.
    The placement floor warnings of a pool are not issued here: the search
    issues them for the chosen pool only.
    """
    table = pool_table(indices, trees, labels, D, B, metric,
                       genes=genes, gene_trees=gene_trees, floor=floor,
                       cache=cache)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", LooseAnchorFrameWarning)
        chosen = table.select(tol=tol, q_min=q_min, b_frac_min=b_frac_min)
    # Scoring the set and placing the genes read the same misfits, and
    # measuring one is what embeds a chart, so they are measured once.
    measured = table.misfit(chosen)
    score = framework_score(table, chosen, measured=measured)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", PlacementFloorWarning)
        anchors, placed = assign_genes(table, chosen, measured=measured)
    return (score, chosen, anchors, placed, not table.frame_holds(chosen),
            table)


def search_frameworks(trees, labels, metric, k: int, *, genes=None,
                      gene_trees=None, draws: int | None = None,
                      quantile: float = SEARCH_QUANTILE,
                      confidence: float = SEARCH_CONFIDENCE,
                      seed: int = 0,
                      tol: float = 0.01, q_min: float | None = None,
                      b_frac_min: float | None = None) -> SearchResult:
    """Search for a pool of ``k`` anchors that charts these genes well.

    The gene trees and the whole distance graph are measured once, and each
    candidate pool reads the submatrix its anchors span, so a pool has no
    distance of its own to measure.

    The pools are scored one after another.  They are independent, so they
    could be scored apart, but the work inside one is already NumPy over small
    matrices and the arithmetic that dominates it is the weighted majorization,
    which is a sequence of steps rather than a batch.

    Parameters
    ----------
    trees : sequence of HifukuTree
        Every gene tree, on one namespace with ``global_leaf_indices`` set.
    labels : sequence of str
        One label per tree.
    metric : TreeMetric
        The metric the charts will use.  For the quartet metric, give the
        metric of the framework, with k from the anchor tree of every gene
        (``QuartetMetric.from_anchors``).  Each pair is measured on the sample
        of the taxa that it shares, and passes the gate when its quality is
        above its quality floor.
    k : int
        How many anchors the pool holds.
    genes, gene_trees : optional
        The genes to chart.  Defaults to every tree given, which is the usual
        case: a framework is for the whole gene set.
    draws : int, optional
        How many pools to score.  Defaults to what ``quantile`` and
        ``confidence`` ask for.  When it reaches the number of pools, every
        pool is scored and the search is exhaustive.  Fewer than the default
        earns a lower confidence, and the result reports the lower one.
    quantile, confidence : float, optional
        The rank to claim for the chosen pool and the probability of the claim.
        Together they fix the default draw count.
    seed : int
        Fixes the draws, so a search repeats.
    tol, q_min, b_frac_min : optional
        Passed to :meth:`~hifuku.charts.ChartTable.select`.

    Returns
    -------
    SearchResult
    """
    trees = list(trees)
    labels = list(labels)
    n = len(trees)
    if len(labels) != n:
        raise ValueError(
            f"{n} trees and {len(labels)} labels; they must match")
    if k < 3:
        raise ValueError(f"a chart needs three anchors, and k is {k}")
    if k > n:
        raise ValueError(f"cannot draw {k} anchors out of {n} genes")

    # The quantile and the confidence are read whether or not the draw count
    # was worked out from them, because both are written down as the claim.
    if not 0.0 < quantile < 1.0:
        raise ValueError(f"quantile must be in (0, 1), got {quantile}")
    if not 0.0 < confidence < 1.0:
        raise ValueError(f"confidence must be in (0, 1), got {confidence}")
    if draws is not None and int(draws) < 1:
        raise ValueError(f"a search needs at least one pool, and draws is "
                         f"{draws}")

    if genes is None:
        genes, gene_trees = list(labels), list(trees)
    elif gene_trees is None:
        index = dict(zip(labels, trees))
        gene_trees = [index[g] for g in genes]

    if isinstance(metric, QuartetMetric):
        # A gene with fewer taxa than the placement floor can be placed on no
        # chart, so no pool can chart it.
        short = [(g, int(t.n_leaves)) for g, t in zip(genes, gene_trees)
                 if t.n_leaves < QUARTET_MIN_TAXA]
        if short:
            names = ", ".join(f"{g!r} ({count} taxa)" for g, count in short)
            raise ValueError(
                f"these genes have fewer than the {QUARTET_MIN_TAXA} taxa that "
                f"the quartet distance needs to place a gene on a chart, so "
                f"no anchor pool can chart them: {names}")

    # The genes that the discarded pools left on no chart, counted so that a
    # search with no usable pool can name them.
    unplaced = Counter()

    def discard(exc):
        if isinstance(exc, UnplacedGeneError):
            unplaced[exc.gene] += 1

    def unplaced_note():
        if not unplaced:
            return ""
        names = ", ".join(f"{g!r} ({count})"
                          for g, count in unplaced.most_common())
        return (f".  The genes left on no chart, with the number of pools "
                f"that left each: {names}")

    total = math.comb(n, k)
    wanted = draws_for_confidence(quantile, confidence) if draws is None \
        else int(draws)
    exhaustive = wanted >= total
    D, B, F = anchor_assessments(trees, metric)

    heuristic = tuple(sorted(int(i) for i in farthest_point_pool(D, k)))

    # A chart is the same chart in every pool that holds its three anchors,
    # so the pools share one store of misfits, and each gene is measured on
    # each chart once in the whole search.
    cache = {}

    def score(pool):
        return _score_pool(pool, trees, labels, D, B, metric, genes,
                           gene_trees, tol, q_min, b_frac_min, floor=F,
                           cache=cache)

    # A pool the rest of the pipeline cannot use is not a pool the search
    # looked at, so it is replaced rather than counted.  Drawing and scoring
    # therefore go together: whether a pool can be used is only known once it
    # has been scored.
    results, discarded = [], 0
    if exhaustive:
        for pool in itertools.combinations(range(n), k):
            pool = tuple(pool)
            if pool == heuristic:
                continue
            try:
                results.append((pool, score(pool)))
            except ValueError as exc:
                discarded += 1
                discard(exc)
    else:
        rng = np.random.default_rng(seed)
        seen = set()
        allowed = SEARCH_MAX_DISCARDS * wanted
        while len(results) < wanted and len(seen) < total:
            pick = tuple(sorted(int(i) for i in
                                rng.choice(n, size=k, replace=False)))
            if pick in seen:
                continue
            seen.add(pick)
            try:
                results.append((pick, score(pick)))
            except ValueError as exc:
                discarded += 1
                discard(exc)
                if discarded > allowed:
                    raise ValueError(
                        f"no usable anchor pool after {discarded} of "
                        f"{len(seen)} drawn were discarded, because none made "
                        f"a usable chart or each left a gene on none of its "
                        f"charts{unplaced_note()}") from None

    drawn = list(results)
    # The claim rests on the pools in the sample.  A draw that was discarded is
    # not one of them, and neither is the pool chosen to spread over the gene
    # set, which is not drawn at random.  An exhaustive search scored every
    # pool and is certain.
    earned = 1.0 if exhaustive else 1.0 - (1.0 - quantile) ** len(drawn)

    # The pool chosen to spread over the gene set is scored beside the sample,
    # so the draws have something to beat.  It is not drawn, so it is not part
    # of the claim and it is not counted among the draws.
    by_heuristic = None
    try:
        by_heuristic = score(heuristic)
    except ValueError as exc:
        discarded += 1
        discard(exc)

    scored = drawn + ([(heuristic, by_heuristic)] if by_heuristic else [])
    if not scored:
        raise ValueError(
            f"every one of the {discarded} pools tried was discarded, "
            f"because none made a usable chart that charts every gene; the "
            f"gene set may share too few taxa across its genes, or the "
            f"quality thresholds may be too high{unplaced_note()}")

    if drawn:
        best_pool, best = min(drawn, key=lambda pair: pair[1][0])
    else:
        best_pool, best = heuristic, by_heuristic
    heuristic_score = float(by_heuristic[0]) if by_heuristic else float("inf")
    if by_heuristic is not None and heuristic_score <= best[0]:
        best_pool, best = heuristic, by_heuristic

    score_value, chosen, anchors, placed, loose, table = best
    warn_placement_refusals(table, chosen)
    return SearchResult(
        pool=np.array(best_pool, dtype=int), chosen=chosen, anchors=anchors,
        genes=placed, score=float(score_value), seed=seed,
        draws=len(drawn), quantile=quantile, confidence=earned,
        discarded=discarded, exhaustive=exhaustive,
        heuristic_score=heuristic_score,
        # A sample of no pools is not something the spreading pool beat.
        heuristic_won=bool(drawn) and by_heuristic is not None
        and heuristic_score <= min(out[0] for _c, out in drawn),
        loose_frame=bool(loose),
        scored=[(c, float(out[0])) for c, out in scored],
        table=table)
