# WGSL Kernels

The WGSL engine runs its kernels through wgpu, on Metal, Vulkan or Direct3D
12. WGSL has no 64-bit float, so the kernels carry the quantities that need
more than float32 precision as float-float values: the unevaluated sum of two
float32 values.

Float-float arithmetic rests on two error-free transformations, TwoSum and
TwoProduct, which return a rounded result and its exact error. The WGSL
specification lets a compiler reassociate floating-point operations, and a
compiler that does so can remove the error. Each transformation therefore
comes in more than one form, and a variant of the library names one form of
each. `ARITHMETICS` lists the variants a host tries, fastest first.

The WGSL specification also lets a device flush subnormal values to zero, and
it does not specify a rounding mode. The error-free transformations are
therefore exact on stated domains, `FF_TWO_SUM_MIN` and `FF_TWO_PROD_MIN` in
`hifuku.constants`, and on a device that rounds to nearest, which
`rounds_to_nearest` checks.

`hifuku.wgsl.arithmetic` needs only the standard library.
`hifuku.wgsl.device` and `hifuku.wgsl.likelihood` need the extra
`hifuku[wgsl]`.

## The likelihood kernels

`hifuku.wgsl.likelihood` computes the log-likelihood of a tree in two kernels.
The pruning kernel runs one invocation per site pattern. It keeps the partial
likelihoods in float32 and scales them by powers of two, which is exact, so the
exponent is an integer. It returns the scaled site likelihood and the exponent
of each pattern, and the host takes the float64 log, as the CPU engine does.
The product kernel raises each site likelihood to the weight of its pattern and
multiplies the results in float-float. The host takes one float64 log per
workgroup.

At first use, `choose_arithmetic` runs the product kernel in each variant on a
fixed input. It keeps the fastest variant whose total lies within the derived
error bound of the host's float64 sum of the same values.

The tolerances between the engines come from `pruning_log_error` and
`weighted_product_log_error` in `hifuku.precision`. Their derivations are in
`docs/theory/algebra/`.

## The float-float library and the device

::: hifuku.wgsl.arithmetic.Arithmetic

::: hifuku.wgsl.arithmetic.ARITHMETICS

::: hifuku.wgsl.arithmetic.wgsl_source

::: hifuku.wgsl.device.default_device

::: hifuku.wgsl.device.choose_adapter

::: hifuku.wgsl.device.run_kernel

::: hifuku.wgsl.device.rounds_to_nearest

::: hifuku.wgsl.device.fused_fma

::: hifuku.wgsl.device.adapter_summary

::: hifuku.wgsl.device.storage_limit

## The likelihood functions

::: hifuku.wgsl.likelihood.pattern_log_likelihoods

::: hifuku.wgsl.likelihood.log_likelihood

::: hifuku.wgsl.likelihood.site_values

::: hifuku.wgsl.likelihood.choose_arithmetic

::: hifuku.wgsl.likelihood.self_test

::: hifuku.precision.pruning_log_error

::: hifuku.precision.weighted_product_log_error
