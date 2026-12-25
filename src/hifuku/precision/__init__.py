"""The precision of a stored quantity, and the precision two quantities share.

The device and the host compute some quantities at different precisions.  A
survey record carries the precision of each quantity it stores, copied from the
``Capabilities.precision`` of its engine.  Two quantities are compared at the
coarser of their two precisions, because neither engine can resolve a
difference that the coarser precision cannot resolve.

A precision that was not recorded is refused.  A guessed precision gives a
guessed tolerance, and a file written before precision was recorded cannot say
what its engine did at the time.

The package holds the fixed facts that the tolerances follow from, and the
bounds themselves.  This package exports the public names of each submodule:

- :mod:`hifuku.precision.formats` - the facts of the float32 and float64
  formats, read from :func:`numpy.finfo`.
- :mod:`hifuku.precision.model` - the error rates of hifuku's own arithmetic,
  computed from a unit roundoff by closed forms, and the WGSL accuracy figures
  that the specification states.
- :mod:`hifuku.precision.assumptions` - the platform properties that the bounds
  take as given, each with its basis and the check that measures it.
- :mod:`hifuku.precision.metric` - the mathematical constants of the tree
  metrics, computed from their derivations.
- :mod:`hifuku.precision.bounds` - the rounding-error bounds of hifuku's
  computations.

The values that someone can reasonably change are in :mod:`hifuku.constants`.
The package needs no GPU package, so that a test reads a tolerance on a
machine without the GPU dependencies.
"""
from hifuku.precision.assumptions import (
    ASSUMPTIONS,
    HOST_HYPOT_ERROR,
    HOST_LIBM_ERROR,
    HOST_TRIG_ERROR,
    Assumption,
)
from hifuku.precision.formats import (
    FLOAT32_MIN_EXPONENT,
    FLOAT32_MIN_NORMAL,
    FLOAT32_PRECISION,
    FLOAT32_UNIT_ROUNDOFF,
    FLOAT64_MIN_NORMAL,
    FLOAT64_UNIT_ROUNDOFF,
    FLOAT_TYPES,
    UNIT_FLOAT32_SCALE,
    WGSL_EXPONENT_TRANSFER_LIMIT,
)
from hifuku.precision.metric import QUARTET_X_STAR
from hifuku.precision.model import (
    ARITHMETIC_ERROR,
    COMPENSATED_SUM_LIMIT,
    COMPENSATED_SUM_TERM,
    FF_ADD_RELATIVE_ERROR,
    FF_MUL_RELATIVE_ERROR,
    FF_SPLIT_ERROR,
    FF_TWO_PROD_MIN,
    FF_TWO_SUM_MIN,
    QUARTET_PAIR_SIZE_LIMIT,
    UNIT_ROUNDOFF,
    WGSL_F32_ABSOLUTE_ERROR,
    WGSL_F32_ULP_ERROR,
)
from hifuku.precision.bounds import (
    addition_error,
    anchor_reading,
    anchor_snap,
    barycentric_arithmetic_error,
    chart_quality_error,
    coarser,
    coordinate_distance_error,
    engine_total_difference_error,
    ff_expm1_error,
    ff_rsqrt_error,
    ff_rsqrt_start_error,
    fitness_log_error,
    form_difference,
    gain_error,
    gain_is_exact,
    gamma_bound,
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
    sum_difference_error,
    transition_matrix_error,
    tree_length_error,
    walker_fitness_error,
    walker_product_log_error,
    weighted_product_log_error,
    z_squared_tolerance,
)

__all__ = [
    "ARITHMETIC_ERROR",
    "ASSUMPTIONS",
    "Assumption",
    "COMPENSATED_SUM_LIMIT",
    "COMPENSATED_SUM_TERM",
    "FF_ADD_RELATIVE_ERROR",
    "FF_MUL_RELATIVE_ERROR",
    "FF_SPLIT_ERROR",
    "FF_TWO_PROD_MIN",
    "FF_TWO_SUM_MIN",
    "FLOAT32_MIN_EXPONENT",
    "FLOAT32_MIN_NORMAL",
    "FLOAT32_PRECISION",
    "FLOAT32_UNIT_ROUNDOFF",
    "FLOAT64_MIN_NORMAL",
    "FLOAT64_UNIT_ROUNDOFF",
    "FLOAT_TYPES",
    "HOST_HYPOT_ERROR",
    "HOST_LIBM_ERROR",
    "HOST_TRIG_ERROR",
    "QUARTET_PAIR_SIZE_LIMIT",
    "QUARTET_X_STAR",
    "UNIT_FLOAT32_SCALE",
    "UNIT_ROUNDOFF",
    "WGSL_EXPONENT_TRANSFER_LIMIT",
    "WGSL_F32_ABSOLUTE_ERROR",
    "WGSL_F32_ULP_ERROR",
    "addition_error",
    "anchor_reading",
    "anchor_snap",
    "barycentric_arithmetic_error",
    "chart_quality_error",
    "coarser",
    "coordinate_distance_error",
    "engine_total_difference_error",
    "ff_expm1_error",
    "ff_rsqrt_error",
    "ff_rsqrt_start_error",
    "fitness_log_error",
    "form_difference",
    "gain_error",
    "gain_is_exact",
    "gamma_bound",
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
    "sum_difference_error",
    "transition_matrix_error",
    "tree_length_error",
    "walker_fitness_error",
    "walker_product_log_error",
    "weighted_product_log_error",
    "z_squared_tolerance",
]
