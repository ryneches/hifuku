# Tested platforms

`scripts/bench_report.py` builds this page from the runs in
`docs/benchmarks/runs/`, so do not edit it by hand. Each run records the
profile of its WebGPU device (`hifuku.wgsl.profile`): what the device does
where the WGSL specification leaves it a choice, how it meets the accuracy
rules the specification fixes, and which float-float variants it supports.
`python scripts/bench.py profile` prints the profile of the machine it runs
on, and the [browser benchmark](browser.md) records the same profile for a
browser and its GPU. A run made before the profile was recorded shows
"not recorded".

## Platforms

| Platform | OS | Runtime | Backend | Driver | Rounding | fma | Subnormals | Signed zero | Reassociation | Rules | Variant |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Intel Iris Xe Graphics (TGL GT2) | Linux 7.3.5 (x86_64) | wgpu 0.33.0 | Vulkan | Mesa 26.0.3-1ubuntu1 | not recorded |  |  |  |  |  |  |
| Intel Iris Xe Graphics (TGL GT2) | Linux 7.3.5 (x86_64) | wgpu 0.33.0 | Vulkan | Mesa 26.0.3-1ubuntu1 | nearest-even | mixed | mixed | kept | reassociated | all met | fast-split |
| Intel Iris Xe Graphics (TGL GT2) (Framework 13 11th Gen Intel(R) Core(TM) i7-1165G7 @ 2.80GHz) | Linux | Firefox 161.0 | Vulkan (inferred) |  | nearest-even | mixed | mixed | kept | reassociated | all met | fast-split |
| NVIDIA GB10 | Linux 7.0.0 (aarch64) | wgpu 0.33.0 | Vulkan | 580.178.04 | not recorded |  |  |  |  |  |  |
| NVIDIA GB10 | Linux 7.0.0 (aarch64) | wgpu 0.33.0 | Vulkan | 580.196.07 | nearest-even | fused | mixed | kept | reassociated | all met | fast-fma |
| NVIDIA GeForce RTX 4080 | Linux 7.3.6 (x86_64) | wgpu 0.33.0 | Vulkan | 620.73.04 | not recorded |  |  |  |  |  |  |
| NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition | Linux 7.0.12 (x86_64) | wgpu 0.33.0 | Vulkan | 580.167.08 | not recorded |  |  |  |  |  |  |

## Accuracy of bounded functions

The worst error of each function on the profile's inputs, as a fraction of what the specification allows.

| Platform | Runtime | divide | exp | log | cos | inverse_sqrt | sqrt |
|---|---|---|---|---|---|---|---|
| Intel Iris Xe Graphics (TGL GT2) | wgpu 0.33.0 | 0.6 | 0.52 | 0.4 | 0.062 | 0.42 | 0.15 |
| Intel Iris Xe Graphics (TGL GT2) (Framework 13 11th Gen Intel(R) Core(TM) i7-1165G7 @ 2.80GHz) | Firefox 161.0 | 0.6 | 0.52 | 0.4 | 0.062 | 0.42 | 0.15 |
| NVIDIA GB10 | wgpu 0.33.0 | 0.61 | 0.51 | 0.74 | 0.00071 | 0.6 | 0.18 |

## Columns

- **Rounding**: the rounding mode of f32 addition. WGSL does not specify one
  (section 15.7.2), and every float-float variant needs `nearest-even` or
  `nearest-away`.
- **fma**: whether `fma(x, y, z)` rounds once. WGSL lets it round twice
  ("Inherited from x * y + z"), and a compiler may fuse in one kernel and not
  in another, so the profile tries three settings: the expression written
  out, inside a function as the `fma` TwoProduct has it, and with the
  product's rounding read from memory, where the compiler cannot cancel it.
  `mixed` means the settings disagree. Production uses the `fma`
  TwoProduct only where `hifuku.wgsl.device.fused_fma` finds fusion and the
  self-test passes; the Variant column shows the outcome.
- **Subnormals**: whether subnormal values survive a load, an addition, a
  multiplication and `ldexp`. WGSL lets a device flush them to zero.
  `mixed` means some survive and some do not.
- **Reassociation**: whether the compiler regrouped `(x + y) - x` as `y` in
  FastTwoSum written without the float-float library's opaque zero.
  WGSL allows it (section 15.7.5); the library's TwoSum forms are immune.
- **Rules**: whether every accuracy rule of the profile held, and the worst
  error of each function with an error bound, as a fraction of what the
  specification allows. A value above 1 is outside the specification.
- **Variant**: the float-float variant that production chooses.

## Possible differences on untested platforms

The profile records each of these rather than assuming it, because the
specification allows each to differ, and the devices tested so far are few.

- **Rounding mode.** The GPUs tested so far round f32 addition and
  multiplication to nearest, ties to even. A device that rounds another way
  cannot run the float-float arithmetic, and is refused.
- **fma fusion.** Hardware with a fused multiply-add may still return an
  unfused result when the compiler splits `fma` or cancels its terms. Metal
  compiles with fast math unless the WebGPU implementation turns it off, and
  Direct3D's HLSL `mad` may be fused or not, so Apple and Windows platforms
  can differ from Linux on the same GPU family.
- **Subnormal values.** Whether f32 subnormal values are kept depends on the
  driver's floating-point controls (for Vulkan, `shaderDenormPreserveFloat32`
  and `shaderDenormFlushToZeroFloat32`), so it can differ between drivers for
  one GPU, and between a load and an arithmetic result on one driver. Mobile
  GPUs may flush where desktop GPUs keep them.
- **Reassociation and contraction.** Shader compilers that optimize
  floating-point expressions aggressively, such as Metal's with fast math or
  a mobile driver's, may regroup more than the compilers tested here.
- **Accuracy of built-in functions.** `exp`, `log`, `cos`, `inverseSqrt` and
  division are approximations whose error differs between vendors, and
  software adapters (SwiftShader, WARP, llvmpipe) differ again.
- **Limits and features.** Phones and browsers often grant only the WebGPU
  default limits, and may lack `timestamp-query`, `shader-f16` or subgroups.
  Subgroup sizes differ by vendor, from 4 to 128.
- **Sustained speed.** Phones run the app's surveys very quickly, with no
  visible effect on other GPU work, and the surveys are too short to warm
  them. A problem much larger than these could slow a phone as it warms, so
  a long run of a large survey may not match a short one.
