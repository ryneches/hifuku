"""Tree-distance metric bundle: split identity, branch-score scalars, and the
``TreeMetric`` contract with its ``CBSMetric`` implementation.

The 2D chart consumes a ``TreeMetric``; everything the metric needs (split
hashing, reference tables, the A/B/C scalars, and the device update helpers)
lives in this package.
"""
from hifuku.metric.splits import (
    SplitRef,
    build_split_ref,
    clade_hash,
    compute_shared,
    init_ref_len_by_node,
    split_lengths,
)
from hifuku.metric.branch_score import (
    CBSMetric,
    TreeMetric,
    _cbs_dist_quality,
    compute_normalizers,
    compute_A,
    compute_B,
    cv_from_scalars,
)
from hifuku.metric.device import (
    clade_hash_device,
    fill_clade_xor_device,
    shared_counts_sweep_device,
    normalized_s_sq_device,
    snap_cbs_device,
    shared_counts_device,
    split_key_device,
    lookup_ref_len_device,
    ref_contains_device,
    update_A_branch_device,
    update_B_branch_device,
    update_nni_b3_device,
    update_nni_b_device,
    update_scale_device,
)

__all__ = [
    "SplitRef",
    "build_split_ref",
    "clade_hash",
    "compute_shared",
    "init_ref_len_by_node",
    "split_lengths",
    "CBSMetric",
    "TreeMetric",
    "_cbs_dist_quality",
    "compute_normalizers",
    "compute_A",
    "compute_B",
    "cv_from_scalars",
    "clade_hash_device",
    "fill_clade_xor_device",
    "shared_counts_sweep_device",
    "normalized_s_sq_device",
    "snap_cbs_device",
    "shared_counts_device",
    "split_key_device",
    "lookup_ref_len_device",
    "ref_contains_device",
    "update_A_branch_device",
    "update_B_branch_device",
    "update_nni_b3_device",
    "update_nni_b_device",
    "update_scale_device",
]
