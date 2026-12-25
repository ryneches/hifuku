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

## CPU threads

Hifuku uses CPU threads in two libraries: the BLAS library of NumPy and SciPy,
and Numba. Each library starts one thread for each CPU that the process can
run on. Three controls set a lower limit for both libraries:

| Control | Scope |
|---|---|
| `--threads N` | the option of each `hifuku` command, for that command |
| `HIFUKU_THREADS=N` | the environment variable, applied when `hifuku` is imported |
| `hifuku.set_threads(N)` | the Python call, for BLAS in the process and for Numba in the calling thread |

`--threads` overrides `HIFUKU_THREADS`. Without a limit, hifuku does not change
the thread counts of the libraries. The Numba limit applies only to the thread
that sets it, and a new thread starts with the full Numba thread pool. hifuku
runs its Numba work on the main thread, where the three controls set the
limit. If you run hifuku work on another thread, call `hifuku.set_threads` in
that thread.

### Run under a scheduler

1. Give one job one task and the number of CPUs it needs, for example
   `#SBATCH --cpus-per-task=4` in Slurm.
2. Run hifuku in the job as usual: `hifuku run genes/*.fasta survey.h5`.
3. If many hifuku processes share the CPUs of one job, give each one
   `--threads 1`, or set `HIFUKU_THREADS=1` for the job.

The default limit is the CPU affinity of the process. Slurm, and the
`taskset` command, set the affinity to the CPUs of the job. Thus one process
in a job uses the CPUs of the job and not all the CPUs of the node. When many
processes share these CPUs, each library in each process still starts one
thread for each CPU. The threads then compete for the CPUs, and the run is
much slower. In one measurement, four concurrent copies of a short quartet
survey ran on the same 4 CPUs. Each copy took more than 5 minutes without a
limit, and 19.5 s with `HIFUKU_THREADS=1`.

::: hifuku.threads.set_threads

::: hifuku.threads.get_threads

::: hifuku.threads.available_cpus
