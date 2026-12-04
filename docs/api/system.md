# Machine and Engines

`hifuku.system` tells which of the three engines can run on the machine, and
on what device. `hifuku info` prints the same information. An engine that
cannot run is a normal state of a machine, so each function returns a status
and none raises.

::: hifuku.system.EngineStatus

::: hifuku.system.cpu_status

::: hifuku.system.cuda_status

::: hifuku.system.wgsl_status

::: hifuku.system.auto_engine

::: hifuku.system.report

::: hifuku.system.cpu_model

::: hifuku.system.memory_bytes
