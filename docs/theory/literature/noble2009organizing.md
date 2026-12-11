# Review: A Quick Guide to Organizing Computational Biology Projects

!!! info "Citation"
    - **Noble, W. S. (2009).** A quick guide to organizing computational biology projects. *PLoS Computational Biology*, **5**(7), e1000424.
    - [:material-lock-open-variant: DOI](https://doi.org/10.1371/journal.pcbi.1000424)
    - Bibliography key `noble2009organizing`.

## Abstract

The paper has no abstract. It is an education article of five pages, which
describes "one good strategy for carrying out computational experiments"
(p. 1): how to organize files and directories and how to record what was
done. It does not address how to form hypotheses or design experiments.

---

## The two principles

The "core guiding principle" (p. 1): "Someone unfamiliar with your project
should be able to look at your computer files and understand in detail what
you did and why." That person can be a reader who wants to reproduce the
work, a collaborator, a later student or an advisor, but "most commonly,
however, that 'someone' is you" (p. 1).

The second principle is "a version of Murphy's Law: Everything you do, you
will probably have to do over again" (p. 1). A flaw in the preparation of
the data, new data or a wider parameterization means that an experiment is
done again, and that is easy only if the first one was organized and
documented.

## Files and directories

Noble keeps all the files of one project under one root directory, apart
from scripts used in several projects (p. 1). The top level is logical: a
`data` directory for fixed data sets, a `results` directory for the
experiments run on them, a `doc` directory with one subdirectory for each
manuscript, and `src` and `bin` for code (p. 1, Figure 1). The level below is
chronological, with directories named `<year>-<month>-<day>` so that they
sort, optionally with a word or two of topic. Below that, the layout is
logical again, and the driver script of the experiment makes it (pp. 1-2).

He organizes `data` and `results` by date and not by name, because "the
logical structure of your final set of experiments may look drastically
different from the form you initially designed" (p. 1), and names given in
advance become hard to interpret. With this approach, "the distinction
between data and results may not be useful" (p. 2): a single top-level
`experiments` directory of dated subdirectories can replace both.

Each data directory has a README that says "who downloaded the data files
from what URL on what date" (Figure 1 caption). For data from public
repositories, the URL, the version number and the download date are the
minimum record (p. 4).

## The lab notebook

A chronologically organized lab notebook resides at the root of the results
directory (p. 2). Its entries are dated and verbose, with links to or images
of the results, and record what was done, what was observed, the conclusions
and the ideas for future work. When an experiment fails, the entry records
how the failure was recognized, before the next experiment begins.

## Carrying out one experiment

"Record every operation that you perform" (p. 3), either as a README of every
command line, or as a driver script, which Noble calls `runall`. The notebook
holds the prose description, and the driver holds "all the gory details".
His rules for the driver (p. 3):

1. Record every operation.
2. Comment generously, so that the script can be understood from its
   comments alone.
3. Do not edit intermediate files by hand.
4. Store every file and directory name in the driver, and pass them to the
   scripts it calls.
5. Use relative paths within the project, so that the script works in
   another copy of it.
6. Make the script restartable: run a step only if its output does not
   exist.

A long experiment gets a second script, `summarize`, which the last line of
`runall` calls and which can read a partly completed experiment (p. 3).

## Errors

Noble gives three rules (p. 3). Write code that detects errors: check the
parameters and the input, and read standard formats with library functions.
When an error occurs, abort, with a message to standard error and a
non-zero exit status, and check the return code of every command and
function. Create each output file under a temporary name and rename it when
it is complete, which makes a script restartable and keeps a partial result
from being mistaken for a full one.

## Scripts and programs

Scripts fall into four kinds (pp. 3-4): the driver script of an experiment;
single-use scripts, kept beside the driver that calls them; project-specific
scripts used by several experiments, kept in a directory below the project
root; and multi-project scripts. Every script, however simple, has "a
fairly detailed usage statement that makes it clear what the inputs and
outputs are and what options are available" (p. 4).

## Version control

Version control gives a backup, a history that can recover the state of a
project at the time of an old experiment, and a way to collaborate (p. 4).
It holds only the files edited by hand. Generated files, "whether they are
compiled programs or the results of a computational experiment, do not
belong under version control", because they are large and change each time
an experiment is redone; the exception is "relatively small data files that
will not change through the experiment" (p. 4).

## Scope

Noble describes his practice as "more descriptive than prescriptive"
(p. 4). The directory layout is one way to meet the principles, and the
paper does not address pipelines in which the output of one procedure is
the input of another, beyond the remark that the distinction between data
and results then loses its use (p. 2).

## Relevance to Hifuku

Hifuku adopts the two principles and the practices, and organizes its data
as studies (`studies/`, described in [Studies](../../studies/README.md)).
A study is a pipeline of steps or a downloader. Its driver holds every path
and is restartable, and each step writes a new dated results folder inside
the study, which later steps or other studies read by name. There is no
separate data directory: every piece of data is the result of a step, as
Noble's remark on dated experiments suggests. Results are kept out of
version control, except small runs that the documentation and the tests
read, which `studies/README.md` lists. Hifuku's survey files meet the
recording practices on their own: each record is sealed with its
parameters, its parent and the commit it ran from.

## In-document navigation

| Section | Page | Content |
|---|---|---|
| Principles | 1 | The two principles |
| File and Directory Organization | 1-2, Fig. 1 | Logical, chronological, logical; README in each data directory |
| The Lab Notebook | 2 | Dated entries of what was done, seen and concluded |
| Carrying Out a Single Experiment | 3 | The driver script, its six rules, `summarize` |
| Handling and Preventing Errors | 3 | Detect, abort, write then rename |
| Command Lines versus Scripts versus Programs | 3-4 | Four kinds of script; usage statements |
| The Value of Version Control | 4 | What belongs under version control |
| Conclusion | 4-5 | Public data sets: URL, version, date |
