# Move mix

How the share of topological moves in a survey changes what the survey
finds and when it halts. Each gene is surveyed under several move mixes,
with several seeds each, in segments; the theory overview's figures of the
halting rule, `notebooks/halt_rule.py` and `notebooks/move_mix_explore.py`
read the results.

## Steps

`build.sh` runs one step, the survey, into a new folder,
`results_survey/<UTC time>/`. The folder holds a project file for each
survey (`<gene>__m<mix>-s<seed>.h5`), the framework and batch files, a copy of
the driver, the settings of each launch and resume (`launch.env`), the commit
of each (`code.txt`) and the log. A survey runs in segments of a set budget
until it halts or reaches the cap, then continues for a set number of
segments with the halt off. `--resume <run>` adds to a run; `resume.py`
checks what a project file already holds. The header of `build.sh`
describes every setting.

The inputs are a named run of another study: for `DATASET=synthetic`, the
genes of `synthetic-2d` (`SYNTHETIC_RUN` in `build.sh`); for
`DATASET=ncldv`, the core alignments of the *Nucleocytoviricota* markers.

```
QD_TAU=0.1 POST_SEGMENTS=3 studies/move-mix/build.sh
DATASET=ncldv SEEDS="0 1 2 3 4" QD_TAU=0.1 studies/move-mix/build.sh
```

The survey step needs a CUDA device unless `DEVICE` names another engine.

## Manifest of the synthetic run

`tests/test_example_data.py` checks the shipped run against this manifest,
with `pytest --datasets -m datasets`: the folder holds exactly the files
listed, and each file holds exactly the runs and the gene listed.

The block names the folder by its path from the root of the repository. Each
line gives a file, the gene it surveys, and the segments of its runs:
`L1-L<k>` are the runs labeled `<file stem>-L1` to `<file stem>-L<k>`, the
last of which halted, and `P1` to `P3` are the runs labeled `<file stem>-P1`
to `<file stem>-P3`, the segments run after the halt with the halt off.

The run was made with `QD_TAU=0.1` and `POST_SEGMENTS=3`, on an NVIDIA GB10,
before it moved to this study: its copy of the driver is `move_mix.sh`, as
the script was named then, and its framework names the alignments by their
former paths. Each survey file holds its alignments, so the files read and
replay as they are. The run cannot be resumed: the driver compares a run's
`framework.toml` with the one its settings make, and the paths differ.

```manifest-segments studies/move-mix/results_survey/20261211T065635Z
geneB__m0-s0.h5  geneB  L1-L5 P1 P2 P3
geneB__m0-s1.h5  geneB  L1-L3 P1 P2 P3
geneB__m0-s2.h5  geneB  L1-L6 P1 P2 P3
geneB__m1-s0.h5  geneB  L1-L3 P1 P2 P3
geneB__m1-s1.h5  geneB  L1-L2 P1 P2 P3
geneB__m1-s2.h5  geneB  L1-L5 P1 P2 P3
geneB__m2-s0.h5  geneB  L1-L3 P1 P2 P3
geneB__m2-s1.h5  geneB  L1-L2 P1 P2 P3
geneB__m2-s2.h5  geneB  L1-L6 P1 P2 P3
```
