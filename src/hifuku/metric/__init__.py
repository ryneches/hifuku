"""Tree-distance metric bundle: reference matching, branch-score scalars, and
the ``TreeMetric`` contract with its ``BranchScoreMetric`` implementation.

The 2D chart consumes a ``TreeMetric``; the reference tables, the A/B/C scalars
and the device helpers that compare two trees live in this package.

Split identity does not.  A tree names its own splits, so the key, the value
algebra behind it, and the split-length map are methods and module functions of
``HifukuTree`` in ``hifuku.tree_io``, and the device functions that mirror them
belong to the device tree in ``hifuku.chain_tree``.  This package reads those
keys against an anchor's table; it does not decide what they are.
"""
from hifuku.metric.splits import (
    SplitRef,
    build_split_ref,
    clade_hash,
    compute_shared,
    init_ref_len_by_node,
)
from hifuku.metric.branch_score import (
    BranchScoreMetric,
    TreeMetric,
    _branch_score_dist_quality,
    compute_A,
    compute_B,
    cv_from_scalars,
    pair_is_measurable,
    require_branch_score_metric,
    require_measurable_anchors,
)
from hifuku.metric.quartet import QuartetMetric, QuartetSample
from hifuku.metric.device import (
    branch_score_parts_device,
    masked_parts_device,
    masked_parts_strided_device,
    normalized_s_sq_device,
    lookup_ref_len_device,
    ref_contains_device,
    ref_index_device,
    restricted_root_children_device,
)

__all__ = [
    "SplitRef",
    "require_branch_score_metric",
    "build_split_ref",
    "clade_hash",
    "compute_shared",
    "init_ref_len_by_node",
    "BranchScoreMetric",
    "TreeMetric",
    "_branch_score_dist_quality",
    "compute_A",
    "compute_B",
    "cv_from_scalars",
    "pair_is_measurable",
    "require_measurable_anchors",
    "QuartetMetric",
    "QuartetSample",
    "branch_score_parts_device",
    "masked_parts_device",
    "masked_parts_strided_device",
    "normalized_s_sq_device",
    "lookup_ref_len_device",
    "ref_contains_device",
    "ref_index_device",
    "restricted_root_children_device",
]
