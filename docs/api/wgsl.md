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
`hifuku.wgsl.device` needs the extra `hifuku[wgsl]`.

::: hifuku.wgsl.arithmetic.Arithmetic

::: hifuku.wgsl.arithmetic.ARITHMETICS

::: hifuku.wgsl.arithmetic.wgsl_source

::: hifuku.wgsl.device.default_device

::: hifuku.wgsl.device.choose_adapter

::: hifuku.wgsl.device.run_kernel

::: hifuku.wgsl.device.rounds_to_nearest

::: hifuku.wgsl.device.fused_fma

::: hifuku.wgsl.device.adapter_summary
