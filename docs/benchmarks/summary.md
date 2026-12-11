# Benchmark summary

`scripts/bench_report.py` builds this page from the runs in `docs/benchmarks/runs/`, so do not edit it by hand. To add a run, copy its file into that folder and run `python scripts/bench_report.py`. Each value is the median of the timed repeats of one run. Runs of different sizes measure different work, so compare values only within one size. [Benchmarks](index.md) describes the workloads and the records.

## Recorded runs

| Machine | GPU engines | Size | CPU | Cores | Memory | OS | Python | Commit | Run |
|---|---|---|---|---|---|---|---|---|---|
| Intel Iris Xe Graphics (TGL GT2) | WGSL on Vulkan | small | 11th Gen Intel Core i7-1165G7 @ 2.80GHz | 8 | 61 GiB | Linux 7.3.5 (x86_64) | 3.12.11 | `3127c6f` | [`bench-provner-20261208T093345Z.json`](runs/bench-provner-20261208T093345Z.json) |
| Intel Iris Xe Graphics (TGL GT2) in Firefox | WGSL on Vulkan (inferred) | small |  | 8 |  | Linux | Firefox | `00b3387` | [`bench-browser-20261208T100330Z.json`](runs/bench-browser-20261208T100330Z.json) |
| Intel Iris Xe Graphics (TGL GT2) | WGSL on Vulkan | medium | 11th Gen Intel Core i7-1165G7 @ 2.80GHz | 8 | 61 GiB | Linux 7.3.5 (x86_64) | 3.12.11 | `d4fb18e` | [`bench-provner-20261205T161559Z.jsonl`](runs/bench-provner-20261205T161559Z.jsonl) |
| NVIDIA GB10 | CUDA; WGSL on Vulkan | medium | Cortex-X925 + Cortex-A725 | 20 | 122 GiB | Linux 7.0.0 (aarch64) | 3.13.12 | `8c33c58` | [`bench-stumpy-20261205T153701Z.jsonl`](runs/bench-stumpy-20261205T153701Z.jsonl) |
| NVIDIA GB10 | CUDA; WGSL on Vulkan | medium | Cortex-X925 + Cortex-A725 | 20 | 122 GiB | Linux 7.0.0 (aarch64) | 3.13.12 | `645fc0b` | [`bench-stumpy-20261209T075906Z.json`](runs/bench-stumpy-20261209T075906Z.json) |
| NVIDIA GeForce RTX 4080 | CUDA; WGSL on Vulkan | medium | AMD Ryzen 9 5900XT 16-Core Processor | 32 | 63 GiB | Linux 7.3.6 (x86_64) | 3.15.2 | `2467fd9` | [`bench-yavanna-20261206T185150Z.jsonl`](runs/bench-yavanna-20261206T185150Z.jsonl) |
| NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition | CUDA; WGSL on Vulkan | medium | AMD EPYC 9535 64-Core Processor | 128 | 2267 GiB | Linux 7.0.12 (x86_64) | 3.15.2 | `2467fd9` | [`bench-hive-dc-7-6-54-20261206T190334Z.jsonl`](runs/bench-hive-dc-7-6-54-20261206T190334Z.jsonl) |

## Device calibration

Copy bandwidth and float32 fma throughput are measured with as many dispatches in one submission as take the calibration target time. One submission is the time of a submission that does nothing.

| Machine | Size | Engine | Copy bandwidth (GB/s) | fma throughput (GFLOP/s) | One submission (ms) |
|---|---|---|---|---|---|
| Intel Iris Xe Graphics (TGL GT2) | small | WGSL | 30.4 | 493 | 0.115 |
| Intel Iris Xe Graphics (TGL GT2) in Firefox | small | WGSL | 38 | 609 | 100 |
| Intel Iris Xe Graphics (TGL GT2) | medium | WGSL | 36.2 | 429 | 0.339 |
| NVIDIA GB10 | medium | CUDA | 232 | 16,108 | 0.0154 |
| NVIDIA GB10 | medium | WGSL | 224 | 26,925 | 1.24 |
| NVIDIA GeForce RTX 4080 | medium | CUDA | 578 | 15,382 | 0.0266 |
| NVIDIA GeForce RTX 4080 | medium | WGSL | 570 | 12,272 | 0.109 |
| NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition | medium | CUDA | 1,477 | 58,057 | 0.0178 |
| NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition | medium | WGSL | 904 | 91,271 | 0.0389 |

## Survey speed

A survey has a setup (the engine's preparation and the log-likelihood of each walker's start tree), an illumination (the checkpoints) and a finish. The illumination is the work that grows with the survey, so its time per variation is the rate of a long survey. The setup is a fixed cost, which dominates a short survey such as these. The whole survey is the time of the call divided by its variations, setup included. Each gain is how many times faster an engine is than the CPU engine of the same machine, at the same size, on the same dataset. The random dataset has the taxa and sites of the size; the synthetic dataset is the eight-taxon genes of the study `synthetic-2d`. Runs recorded before the driver timed the phases of a survey have the whole-survey time only: their illumination and setup are not measured.

| Machine | Size | Dataset | Engine | Illumination per variation (ms) | Gain (illumination) | Setup (s) | Whole survey per variation (ms) | Gain (whole survey) |
|---|---|---|---|---|---|---|---|---|
| Intel Iris Xe Graphics (TGL GT2) | small | random | CPU | 2.18 | 1 | 0.136 | 2.31 | 1 |
| Intel Iris Xe Graphics (TGL GT2) | small | random | WGSL | 0.0923 | 23.6 | 0.162 | 0.13 | 17.7 |
| Intel Iris Xe Graphics (TGL GT2) | small | synthetic_2d | CPU | 0.384 | 1 | 0.000755 | 0.384 | 1 |
| Intel Iris Xe Graphics (TGL GT2) | small | synthetic_2d | WGSL | 0.0437 | 8.77 | 0.0131 | 0.0483 | 7.95 |
| Intel Iris Xe Graphics (TGL GT2) | medium | random | CPU | 21.5 | 1 | 5.18 | 22.8 | 1 |
| Intel Iris Xe Graphics (TGL GT2) | medium | random | WGSL | 0.616 | 34.9 | 5.74 | 0.969 | 23.5 |
| NVIDIA GB10 | medium | random | CPU | 12.2 | 1 | 2.97 | 12.9 | 1 |
| NVIDIA GB10 | medium | random | CUDA | 0.0616 | 198 | 4.92 | 0.365 | 35.4 |
| NVIDIA GB10 | medium | random | WGSL | 0.0802 | 152 | 3.17 | 0.293 | 44.1 |
| NVIDIA GeForce RTX 4080 | medium | random | CPU | 19.7 | 1 | 4.9 | 20.9 | 1 |
| NVIDIA GeForce RTX 4080 | medium | random | CUDA | 0.0223 | 882 | 7.86 | 0.503 | 41.5 |
| NVIDIA GeForce RTX 4080 | medium | random | WGSL | 0.0433 | 454 | 5.09 | 0.353 | 59 |
| NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition | medium | random | CPU | 13.2 | 1 | 3.21 | 14 | 1 |
| NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition | medium | random | CUDA | 0.0188 | 703 | 5.11 | 0.331 | 42.3 |
| NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition | medium | random | WGSL | 0.0307 | 432 | 3.34 | 0.235 | 59.6 |
| Intel Iris Xe Graphics (TGL GT2) | medium | synthetic_2d | CPU | 0.398 | 1 | 0.000758 | 0.398 | 1 |
| Intel Iris Xe Graphics (TGL GT2) | medium | synthetic_2d | WGSL | 0.0158 | 25.2 | 0.0152 | 0.0179 | 22.3 |
| NVIDIA GB10 | medium | synthetic_2d | CPU | 0.177 | 1 | 0.000369 | 0.177 | 1 |
| NVIDIA GB10 | medium | synthetic_2d | CUDA | 0.00087 | 204 | 0.0552 | 0.00456 | 38.9 |
| NVIDIA GB10 | medium | synthetic_2d | WGSL | 0.00542 | 32.7 | 0.00749 | 0.00621 | 28.6 |
| NVIDIA GeForce RTX 4080 | medium | synthetic_2d | CPU | 0.373 | 1 | 0.000704 | 0.373 | 1 |
| NVIDIA GeForce RTX 4080 | medium | synthetic_2d | CUDA | 0.00101 | 370 | 0.107 | 0.00794 | 47 |
| NVIDIA GeForce RTX 4080 | medium | synthetic_2d | WGSL | 0.00494 | 75.6 | 0.00662 | 0.00573 | 65.1 |
| NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition | medium | synthetic_2d | CPU | 0.218 | 1 | 0.000483 | 0.218 | 1 |
| NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition | medium | synthetic_2d | CUDA | 0.000688 | 317 | 0.0711 | 0.0053 | 41.2 |
| NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition | medium | synthetic_2d | WGSL | 0.00317 | 68.9 | 0.0169 | 0.00444 | 49.1 |

## App survey

The survey that [the app](../app.md) runs, gene B of the synthetic example, timed natively by `bench.py`'s `app_survey` workload and in a browser by the [browser benchmark](browser.md). It runs with the walker count that the device's walker probe chooses, at most 512: the smallest count within 90% of the best throughput the device holds. Rows with the same walker count are the same survey, so they compare phones, browsers and native runs directly; a device that chooses another count runs a different survey, and its row stands apart. Runs that did not record the walker count leave it blank. In a browser, the illumination is the time of the survey after its setup.

| Machine | Runtime | Walkers | Illumination per variation (µs) | Setup (s) | Whole survey per variation (µs) | Niches |
|---|---|---|---|---|---|---|
| Intel Iris Xe Graphics (TGL GT2) | native |  | 16.8 | 0.0177 | 17.1 | 40 |
| Intel Iris Xe Graphics (TGL GT2) in Firefox | browser |  | 469 | 0.2 | 472 | 40 |

## Figures

![Time per variation of the illumination of surveys of the random dataset, by machine and engine, on a logarithmic scale. A hatched bar is the whole survey, setup included, for a run that did not time the phases of its surveys.](figures/survey-rates.svg)

*Time per variation of the illumination of surveys of the random dataset, by machine and engine, on a logarithmic scale. A hatched bar is the whole survey, setup included, for a run that did not time the phases of its surveys.* [PDF](figures/survey-rates.pdf)

![Time per variation of the illumination of WGSL surveys of the random dataset against the copy bandwidth of the same device, by size. A hollow mark is the whole survey, setup included.](figures/survey-against-bandwidth.svg)

*Time per variation of the illumination of WGSL surveys of the random dataset against the copy bandwidth of the same device, by size. A hollow mark is the whole survey, setup included.* [PDF](figures/survey-against-bandwidth.pdf)
