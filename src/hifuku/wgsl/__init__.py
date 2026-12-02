"""WGSL kernels, run through wgpu on Metal, Vulkan or Direct3D 12.

The kernels serve GPUs without CUDA, and the tests that compare their results
with the CPU and CUDA engines.  ``hifuku.wgsl.arithmetic`` assembles the WGSL
source and needs only the standard library.  ``hifuku.wgsl.device`` runs the
kernels and needs the extra ``hifuku[wgsl]``.
"""
