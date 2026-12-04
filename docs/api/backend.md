# Backend Protocol

A backend starts the kernels of one device and reads its archive. The driver is
written once against this protocol, so a backend that meets it runs correctly.

Two rules make the protocol work. `submit_batch` returns without waiting, which
lets the driver queue the next chunk before it calls the monitor. A backend
draws its own parent niches, because the host engine draws a fresh parent at
every step and the device engine draws one per walker per pass.

The pattern follows BEAGLE, which solves the same problem in the same field.
Ref: ayres2019beagle3.

::: hifuku.backend.Backend

::: hifuku.backend.Capabilities

::: hifuku.backend.Stats

::: hifuku.backend.RunContext

::: hifuku.cpu_backend.CpuBackend

## Device engines

A device engine keeps the walkers, the elite pool and the survey counters on
the device. `DeviceBackend` holds the host bookkeeping that every device engine
shares, and implements the protocol from a small set of engine methods. An
engine subclasses it, extends `DeviceHandle` with its own allocations, and
supplies those methods.

The pool is a list of slots, and the slots are claimed in order. The driver
draws parents by niche, because a niche is a function of the run parameters and
a slot is not. `DeviceBackend` turns each drawn niche into its slot before it
calls the engine.

::: hifuku.device_backend
    options:
      members: false
      show_root_heading: false

::: hifuku.device_backend.DeviceBackend

::: hifuku.device_backend.DeviceHandle

::: hifuku.gpu_backend.CudaBackend

::: hifuku.wgsl.backend.WgslBackend

The CUDA and WebGPU engines hold the same random state: the host generator
that draws parents, and one xoroshiro128+ word pair per walker. Each names the
other in `Capabilities.resumes_from`, so a snapshot that either one writes
continues on the other. A host snapshot does not continue on a device, and a
device snapshot does not continue on the host.

## Walk state

`hifuku.walk_state` packs a tree into the flat row that a walker and a pool
slot hold, and lays out the niche grid. It loads no CUDA module, so every
engine uses it.

::: hifuku.walk_state
