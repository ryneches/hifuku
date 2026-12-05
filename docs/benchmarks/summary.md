# Benchmark summary

`scripts/bench_report.py` builds this page from the runs in `docs/benchmarks/runs/`, so do not edit it by hand. To add a run, copy its file into that folder and run `python scripts/bench_report.py`. Each value is the median of the timed repeats of one run. Runs of different sizes measure different work, so compare values only within one size. [Benchmarks](index.md) describes the workloads and the records.

## Recorded runs

| Machine | GPU engines | Size | CPU | Cores | Memory | OS | Python | Commit | Run |
|---|---|---|---|---|---|---|---|---|---|
| Intel Iris Xe Graphics (TGL GT2) | WGSL on Vulkan | medium | 11th Gen Intel Core i7-1165G7 @ 2.80GHz | 8 | 61 GiB | Linux 7.3.5 (x86_64) | 3.12.11 | `d4fb18e` | [`bench-provner-20261205T161559Z.jsonl`](runs/bench-provner-20261205T161559Z.jsonl) |
| NVIDIA GB10 | CUDA; WGSL on Vulkan | medium | Cortex-X925 + Cortex-A725 | 20 | 122 GiB | Linux 7.0.0 (aarch64) | 3.13.12 | `8c33c58` | [`bench-stumpy-20261205T153701Z.jsonl`](runs/bench-stumpy-20261205T153701Z.jsonl) |

## Device calibration

Copy bandwidth and float32 fma throughput are measured with as many dispatches in one submission as take the calibration target time. One submission is the time of a submission that does nothing.

| Machine | Size | Engine | Copy bandwidth (GB/s) | fma throughput (GFLOP/s) | One submission (ms) |
|---|---|---|---|---|---|
| Intel Iris Xe Graphics (TGL GT2) | medium | WGSL | 36.2 | 429 | 0.339 |
| NVIDIA GB10 | medium | CUDA | 232 | 16,108 | 0.0154 |
| NVIDIA GB10 | medium | WGSL | 224 | 26,925 | 1.24 |

## Survey speed

A survey has a setup (the engine's preparation and the log-likelihood of each walker's start tree), an illumination (the checkpoints) and a finish. The illumination is the work that grows with the survey, so its time per variation is the rate of a long survey. The setup is a fixed cost, which dominates a short survey such as these. The whole survey is the time of the call divided by its variations, setup included. Each gain is how many times faster an engine is than the CPU engine of the same machine, at the same size, on the same dataset. The random dataset has the taxa and sites of the size; the synthetic dataset is the eight-taxon genes of `datasets/synthetic_2d`. Runs recorded before the driver timed the phases of a survey have the whole-survey time only: their illumination and setup are not measured.

| Machine | Size | Dataset | Engine | Illumination per variation (ms) | Gain (illumination) | Setup (s) | Whole survey per variation (ms) | Gain (whole survey) |
|---|---|---|---|---|---|---|---|---|
| Intel Iris Xe Graphics (TGL GT2) | medium | random | CPU | 21.5 | 1 | 5.18 | 22.8 | 1 |
| Intel Iris Xe Graphics (TGL GT2) | medium | random | WGSL | 0.616 | 34.9 | 5.74 | 0.969 | 23.5 |
| NVIDIA GB10 | medium | random | CPU | 12.3 | 1 | 2.97 | 13 | 1 |
| NVIDIA GB10 | medium | random | CUDA | 0.068 | 180 | 4.97 | 0.375 | 34.6 |
| NVIDIA GB10 | medium | random | WGSL | 0.118 | 104 | 3.17 | 0.311 | 41.7 |
| Intel Iris Xe Graphics (TGL GT2) | medium | synthetic_2d | CPU | 0.398 | 1 | 0.000758 | 0.398 | 1 |
| Intel Iris Xe Graphics (TGL GT2) | medium | synthetic_2d | WGSL | 0.0158 | 25.2 | 0.0152 | 0.0179 | 22.3 |
| NVIDIA GB10 | medium | synthetic_2d | CPU | 0.179 | 1 | 0.000366 | 0.179 | 1 |
| NVIDIA GB10 | medium | synthetic_2d | CUDA | 0.000948 | 189 | 0.0551 | 0.00461 | 38.8 |
| NVIDIA GB10 | medium | synthetic_2d | WGSL | 0.00539 | 33.2 | 0.00675 | 0.0062 | 28.9 |

## Figures

![Time per variation of the illumination of surveys of the random dataset, by machine and engine, on a logarithmic scale. A hatched bar is the whole survey, setup included, for a run that did not time the phases of its surveys.](figures/survey-rates.png)

*Time per variation of the illumination of surveys of the random dataset, by machine and engine, on a logarithmic scale. A hatched bar is the whole survey, setup included, for a run that did not time the phases of its surveys.* [PDF](figures/survey-rates.pdf)

![Time per variation of the illumination of WGSL surveys of the random dataset against the copy bandwidth of the same device, by size. A hollow mark is the whole survey, setup included.](figures/survey-against-bandwidth.png)

*Time per variation of the illumination of WGSL surveys of the random dataset against the copy bandwidth of the same device, by size. A hollow mark is the whole survey, setup included.* [PDF](figures/survey-against-bandwidth.pdf)
