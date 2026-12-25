# Precision and Rounding Bounds

`hifuku.precision` holds the fixed facts that hifuku's tolerances follow from,
and the rounding-error bounds themselves. A test compares two readings of a
quantity within the sum of their bounds. Each bound names the derivation in
`docs/theory/algebra/` that it comes from.

The package has five submodules, and the package exports the public names of
each:

- `hifuku.precision.formats` - the facts of the float32 and float64 formats,
  read from `numpy.finfo`.
- `hifuku.precision.model` - the error rates of hifuku's own arithmetic,
  computed from a unit roundoff by closed forms, and the WGSL accuracy figures
  that the specification states.
- `hifuku.precision.assumptions` - the platform properties that the bounds take
  as given, each with its basis and the test that measures it.
- `hifuku.precision.metric` - the mathematical constants of the tree metrics,
  computed from their derivations.
- `hifuku.precision.bounds` - the rounding-error bounds.

The values that someone can reasonably change are in `hifuku.constants`. The
package needs no GPU package, so a test can read a tolerance on a machine
without the GPU dependencies.

The bounds of the WGSL kernels are on the page [WGSL Kernels](wgsl.md).

## Platform assumptions

::: hifuku.precision.assumptions
    options:
      show_if_no_docstring: true

## Formats and constants

::: hifuku.precision.metric
    options:
      show_if_no_docstring: true

::: hifuku.precision.formats
    options:
      show_if_no_docstring: true

## General bounds

::: hifuku.precision.gamma_bound

::: hifuku.precision.sum_difference_error

::: hifuku.precision.engine_total_difference_error

::: hifuku.precision.barycentric_arithmetic_error

::: hifuku.precision.anchor_reading

::: hifuku.precision.ff_rsqrt_start_error

## First-order bounds of the quartet reference

The pure Python reference of the quartet distance computes in float64. These
functions bound its rounding error to first order in the unit roundoff, and
the differences between it and the closed forms or the compiled kernels that
the tests compare it with. Their derivations are in
`docs/theory/algebra/higham2002accuracy-quartet-reference-bounds.py` and the
scripts that each function names.

::: hifuku.precision.quartet_path_sum_error

::: hifuku.precision.quartet_path_sum_difference_error

::: hifuku.precision.quartet_restriction_error

::: hifuku.precision.quartet_scaled_length_error

::: hifuku.precision.quartet_rescaled_length_error

::: hifuku.precision.QuartetDistributionError

::: hifuku.precision.quartet_distribution_error

::: hifuku.precision.quartet_distribution_difference_error

::: hifuku.precision.quartet_jsd_error

::: hifuku.precision.quartet_entropy_form_error

::: hifuku.precision.quartet_uniform_divergence_bound

::: hifuku.precision.quartet_resolved_divergence_error

::: hifuku.precision.quartet_uniform_divergence_error

::: hifuku.precision.quartet_rate_term_error

::: hifuku.precision.quartet_rate_definition_form_error

::: hifuku.precision.quartet_rate_sech_form_error

::: hifuku.precision.quartet_rate_mixture_error

::: hifuku.precision.quartet_ratio_error

::: hifuku.precision.quartet_geometric_mean_error

::: hifuku.precision.quartet_scale_constant_exact_sums_error

::: hifuku.precision.quartet_scale_constant_exact_columns_error

::: hifuku.precision.quartet_scale_constant_rescaled_error

::: hifuku.precision.quartet_scale_constant_difference_error

::: hifuku.precision.quartet_baseline_difference_error

::: hifuku.precision.quartet_floor_difference_error
