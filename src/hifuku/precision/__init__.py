"""The precision of a stored quantity, and the precision two quantities share.

The device and the host compute some quantities at different precisions.  A
survey record carries the precision of each quantity it stores, copied from the
``Capabilities.precision`` of its engine.  Two quantities are compared at the
coarser of their two precisions, because neither engine can resolve a
difference that the coarser precision cannot resolve.

A precision that was not recorded is refused.  A guessed precision gives a
guessed tolerance, and a file written before precision was recorded cannot say
what its engine did at the time.

:mod:`hifuku.precision.bounds` holds the rounding-error bounds of hifuku's
computations, which this package exports.  The package needs numpy and the
standard library only, so that a test reads a tolerance without the GPU
dependencies.
"""
from hifuku.precision.bounds import (
    addition_error,
    anchor_snap,
    chart_quality_error,
    coarser,
    coordinate_distance_error,
    ff_expm1_error,
    ff_rsqrt_error,
    fitness_log_error,
    form_difference,
    gain_error,
    gain_is_exact,
    gram_squared_distance_error,
    lambda_tolerance,
    model_transition_error,
    neighborhood_measure_error,
    normal_draw_error,
    order_statistic_error,
    product_reading_error,
    pruning_log_error,
    quartet_distance_error,
    quartet_floor_error,
    quartet_lambda_error,
    quartet_mean_central_length_error,
    quartet_mean_total_length_error,
    quartet_misfit_error,
    quartet_quality_error,
    quartet_reduction_depth,
    quartet_scale_constant_error,
    quartet_squared_distance_error,
    ratio_error,
    root_error,
    scale_factor_band,
    scale_squarings,
    snapped_cosine,
    split_coordinate_error,
    spread_error,
    transition_matrix_error,
    tree_length_error,
    walker_fitness_error,
    walker_product_log_error,
    weighted_product_log_error,
    z_squared_tolerance,
)

__all__ = [
    "addition_error",
    "anchor_snap",
    "chart_quality_error",
    "coarser",
    "coordinate_distance_error",
    "ff_expm1_error",
    "ff_rsqrt_error",
    "fitness_log_error",
    "form_difference",
    "gain_error",
    "gain_is_exact",
    "gram_squared_distance_error",
    "lambda_tolerance",
    "model_transition_error",
    "neighborhood_measure_error",
    "normal_draw_error",
    "order_statistic_error",
    "product_reading_error",
    "pruning_log_error",
    "quartet_distance_error",
    "quartet_floor_error",
    "quartet_lambda_error",
    "quartet_mean_central_length_error",
    "quartet_mean_total_length_error",
    "quartet_misfit_error",
    "quartet_quality_error",
    "quartet_reduction_depth",
    "quartet_scale_constant_error",
    "quartet_squared_distance_error",
    "ratio_error",
    "root_error",
    "scale_factor_band",
    "scale_squarings",
    "snapped_cosine",
    "split_coordinate_error",
    "spread_error",
    "transition_matrix_error",
    "tree_length_error",
    "walker_fitness_error",
    "walker_product_log_error",
    "weighted_product_log_error",
    "z_squared_tolerance",
]
