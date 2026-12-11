# GTDB archaeal RNA polymerase

The nine archaeal RNA polymerase markers of GTDB release 202, over about
2300 representative genomes, surveyed on one chart anchored by the three
largest subunits. The other six ride that chart. The study is also a check
that the command line composes: it writes a framework, builds it into a
project file, and surveys a batch into that file.

## Steps

`build.sh` runs one step, the survey, into a new folder,
`results_survey/<UTC time>/`, which holds the staged alignments, the
framework (`rnapol.toml`), the batch (`rnapol-batch.toml`), the project file
(`GTDB-archaea.h5`), the log (`rnapol.log`) and the commit of the checkout
(`code.txt`). The alignments are a named run of `gtdb-archaea`, given as
`GTDB_RUN`. The header of `build.sh` gives the walker counts, the cells and
the throughput measured on an NVIDIA GB10.

```
GTDB_RUN=<time> studies/gtdb-rnapol/build.sh [N_ITERS]
```

The step needs a CUDA device. At 500,000 variations a gene, the nine take
about 1.5 hours on the GB10.
