# Benchmark summary

`scripts/bench_report.py` builds this page from the runs in `docs/benchmarks/runs/`, so do not edit it by hand. To add a run, copy its file into that folder and run `python scripts/bench_report.py`. Each value is the median of the timed repeats of one run. Runs of different sizes measure different work, so compare values only within one size. [Benchmarks](index.md) describes the workloads and the records.

## Recorded runs

| Machine | GPU engines | Size | CPU | Cores | Memory | OS | Python | Commit | Run |
|---|---|---|---|---|---|---|---|---|---|
| Apple M2 Pro | WGSL on Metal | small | Apple M2 Pro | 12 | 16 GiB | macOS 26.6.2 (arm64) | 3.15.2 | `5155983` | [`bench-zaideMacBook-Pro.local-20261204T074308Z.jsonl`](runs/bench-zaideMacBook-Pro.local-20261204T074308Z.jsonl) |
| NVIDIA GB10 | CUDA; WGSL on Vulkan | small | Cortex-X925 + Cortex-A725 | 20 | 122 GiB | Linux 7.0.0 (aarch64) | 3.13.12 | `fbe4d61` | [`bench-stumpy-20261204T070421Z.jsonl`](runs/bench-stumpy-20261204T070421Z.jsonl) |
| Apple M4 Pro | WGSL on Metal | medium | Apple M4 Pro | 12 | 24 GiB | macOS 27.2.1 (arm64) | 3.15.2 | `f19409e` | [`bench-LixuandeMac-mini.local-20261204T081120Z.jsonl`](runs/bench-LixuandeMac-mini.local-20261204T081120Z.jsonl) |
| Intel Iris Xe Graphics (TGL GT2) | WGSL on Vulkan | medium | 11th Gen Intel Core i7-1165G7 @ 2.80GHz | 8 | 61 GiB | Linux 7.3.5 (x86_64) | 3.12.11 | `ddc70c3` | [`bench-provner-20261204T141145Z.jsonl`](runs/bench-provner-20261204T141145Z.jsonl) |
| NVIDIA GeForce RTX 4080 | CUDA; WGSL on Vulkan | medium | AMD Ryzen 9 5900XT 16-Core Processor | 32 | 63 GiB | Linux 7.3.6 (x86_64) | 3.15.2 | `6acbd3c` | [`bench-yavanna-20261205T082031Z.jsonl`](runs/bench-yavanna-20261205T082031Z.jsonl) |
| NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition | CUDA; WGSL on Vulkan | medium | AMD EPYC 9575F 64-Core Processor | 64 | 755 GiB | Linux 7.0.12 (x86_64) | 3.15.2 | `6acbd3c` | [`bench-hive-as-11-2-34-20261205T085009Z.jsonl`](runs/bench-hive-as-11-2-34-20261205T085009Z.jsonl) |

## Device calibration

Copy bandwidth and float32 fma throughput are measured with as many dispatches in one submission as take the calibration target time. One submission is the time of a submission that does nothing.

| Machine | Size | Engine | Copy bandwidth (GB/s) | fma throughput (GFLOP/s) | One submission (ms) |
|---|---|---|---|---|---|
| Apple M2 Pro | small | WGSL | 195 | 939 | 1.3 |
| NVIDIA GB10 | small | CUDA | 231 | 14,560 | 0.0148 |
| NVIDIA GB10 | small | WGSL | 198 | 22,778 | 0.676 |
| Apple M4 Pro | medium | WGSL | 228 | 1,419 | 1.35 |
| Intel Iris Xe Graphics (TGL GT2) | medium | WGSL | 31.1 | 498 | 0.392 |
| NVIDIA GeForce RTX 4080 | medium | CUDA | 603 | 16,016 | 0.0281 |
| NVIDIA GeForce RTX 4080 | medium | WGSL | 581 | 12,701 | 0.0967 |
| NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition | medium | CUDA | 1,490 | 55,214 | 0.0167 |
| NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition | medium | WGSL | 901 | 91,435 | 0.0378 |

## Survey speed

The time per variation of whole surveys, and how many times faster each engine is than the CPU engine of the same machine, at the same size, on the same dataset. The random dataset has the taxa and sites of the size; the synthetic dataset is the eight-taxon genes of `datasets/synthetic_2d`.

| Machine | Size | Dataset | Engine | Time per variation (ms) | Gain over the CPU engine |
|---|---|---|---|---|---|
| Apple M2 Pro | small | random | CPU | 1.37 | 1 |
| Apple M2 Pro | small | random | WGSL | 0.117 | 11.7 |
| NVIDIA GB10 | small | random | CPU | 1.19 | 1 |
| NVIDIA GB10 | small | random | CUDA | 0.0411 | 28.9 |
| NVIDIA GB10 | small | random | WGSL | 0.07 | 17 |
| Apple M2 Pro | small | synthetic_2d | CPU | 0.205 | 1 |
| Apple M2 Pro | small | synthetic_2d | WGSL | 0.0583 | 3.52 |
| NVIDIA GB10 | small | synthetic_2d | CPU | 0.177 | 1 |
| NVIDIA GB10 | small | synthetic_2d | CUDA | 0.00714 | 24.7 |
| NVIDIA GB10 | small | synthetic_2d | WGSL | 0.0273 | 6.47 |
| Apple M4 Pro | medium | random | CPU | 10.6 | 1 |
| Apple M4 Pro | medium | random | WGSL | 0.397 | 26.6 |
| Intel Iris Xe Graphics (TGL GT2) | medium | random | CPU | 30.3 | 1 |
| Intel Iris Xe Graphics (TGL GT2) | medium | random | WGSL | 1.1 | 27.6 |
| NVIDIA GeForce RTX 4080 | medium | random | CPU | 20.2 | 1 |
| NVIDIA GeForce RTX 4080 | medium | random | CUDA | 0.505 | 40.1 |
| NVIDIA GeForce RTX 4080 | medium | random | WGSL | 0.379 | 53.4 |
| NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition | medium | random | CPU | 12.9 | 1 |
| NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition | medium | random | CUDA | 0.306 | 42.2 |
| NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition | medium | random | WGSL | 0.282 | 45.8 |
| Apple M4 Pro | medium | synthetic_2d | CPU | 0.158 | 1 |
| Apple M4 Pro | medium | synthetic_2d | WGSL | 0.0188 | 8.43 |
| Intel Iris Xe Graphics (TGL GT2) | medium | synthetic_2d | CPU | 0.568 | 1 |
| Intel Iris Xe Graphics (TGL GT2) | medium | synthetic_2d | WGSL | 0.0266 | 21.3 |
| NVIDIA GeForce RTX 4080 | medium | synthetic_2d | CPU | 0.363 | 1 |
| NVIDIA GeForce RTX 4080 | medium | synthetic_2d | CUDA | 0.00783 | 46.4 |
| NVIDIA GeForce RTX 4080 | medium | synthetic_2d | WGSL | 0.00514 | 70.7 |
| NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition | medium | synthetic_2d | CPU | 0.205 | 1 |
| NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition | medium | synthetic_2d | CUDA | 0.00498 | 41.3 |
| NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition | medium | synthetic_2d | WGSL | 0.00407 | 50.5 |

## Figures

![Time per variation of surveys of the random dataset, by machine and engine, on a logarithmic scale.](figures/survey-rates.png)

*Time per variation of surveys of the random dataset, by machine and engine, on a logarithmic scale.* [PDF](figures/survey-rates.pdf)

![Time per variation of WGSL surveys of the random dataset against the copy bandwidth of the same device, by size.](figures/survey-against-bandwidth.png)

*Time per variation of WGSL surveys of the random dataset against the copy bandwidth of the same device, by size.* [PDF](figures/survey-against-bandwidth.pdf)
