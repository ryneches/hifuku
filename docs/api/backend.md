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

::: hifuku.gpu_backend.CudaBackend
