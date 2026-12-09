# Benchmark problem classes

Simulated alignments of the problem classes of the benchmark: each class is
a data type, a number of taxa and an alignment length in sites. They were
made by `scripts/generate_benchmark_classes.py`, with IQ-TREE version 3.0.1 for Linux x86 64-bit built Jul  9 2025.

Each class has a folder of its own, which holds:

- `base.nwk`: a random tree, with a pure-birth topology and branch lengths
  drawn from an exponential distribution, scaled so that two taxa are on
  average 0.5 (DNA) or 1.75 (protein) substitutions per site apart,
  whatever the number of taxa;
- `anchorB.nwk` and `anchorC.nwk`: the base tree after nearest-neighbor
  interchanges on 10% and 20% of its internal edges, with more where needed
  so that the three trees differ;
- `alignment.fasta` (DNA) or `alignment.faa` (protein): the alignment
  simulated down `base.nwk` with IQ-TREE AliSim, under JC or LG, with no
  rate variation across sites and no gaps.

The three trees are the anchors of a survey's chart, and the alignment is
the gene it surveys. Real alignments differ from these: they have gaps, rate
variation and missing data, and their trees are not random.

A class's `halting/` folder, where present, holds the results of
`python scripts/bench.py halting`: surveys of the class run until the
QD-score rule halts them, one file per tau and seed
(`tau0.1-seed0.json`). Each records how many variations the survey needed
to halt (or the cap it reached instead), its survey time, the engine and
device it ran on, the commit, and the survey's history at every checkpoint.

Base seed 20261209; each class's seed is the base seed plus its index.

Command: `python scripts/generate_benchmark_classes.py`

| Folder | Data | Taxa | Sites | Model | Seed |
|---|---|---|---|---|---|
| `dna-16taxa-100sites/` | DNA | 16 | 100 | JC | 20261209 |
| `dna-64taxa-100sites/` | DNA | 64 | 100 | JC | 20261210 |
| `protein-16taxa-100sites/` | protein | 16 | 100 | LG | 20261211 |
| `dna-16taxa-1000sites/` | DNA | 16 | 1000 | JC | 20261212 |
| `dna-256taxa-100sites/` | DNA | 256 | 100 | JC | 20261213 |
| `protein-64taxa-100sites/` | protein | 64 | 100 | LG | 20261214 |
| `dna-64taxa-1000sites/` | DNA | 64 | 1000 | JC | 20261215 |
| `protein-16taxa-1000sites/` | protein | 16 | 1000 | LG | 20261216 |
| `dna-1024taxa-100sites/` | DNA | 1024 | 100 | JC | 20261217 |
| `protein-256taxa-100sites/` | protein | 256 | 100 | LG | 20261218 |
| `dna-16taxa-10000sites/` | DNA | 16 | 10000 | JC | 20261219 |
| `dna-256taxa-1000sites/` | DNA | 256 | 1000 | JC | 20261220 |
| `protein-64taxa-1000sites/` | protein | 64 | 1000 | LG | 20261221 |
| `protein-1024taxa-100sites/` | protein | 1024 | 100 | LG | 20261222 |
| `dna-64taxa-10000sites/` | DNA | 64 | 10000 | JC | 20261223 |
| `protein-16taxa-10000sites/` | protein | 16 | 10000 | LG | 20261224 |
| `dna-1024taxa-1000sites/` | DNA | 1024 | 1000 | JC | 20261225 |
| `protein-256taxa-1000sites/` | protein | 256 | 1000 | LG | 20261226 |
| `dna-256taxa-10000sites/` | DNA | 256 | 10000 | JC | 20261227 |
| `protein-64taxa-10000sites/` | protein | 64 | 10000 | LG | 20261228 |
| `protein-1024taxa-1000sites/` | protein | 1024 | 1000 | LG | 20261229 |
| `dna-1024taxa-10000sites/` | DNA | 1024 | 10000 | JC | 20261230 |
