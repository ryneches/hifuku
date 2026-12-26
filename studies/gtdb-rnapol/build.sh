#!/usr/bin/env bash
#
# Survey the archaeal RNA polymerase markers through the command line.
#
# Nine markers over the 2339 GTDB archaeal representatives, on one chart
# anchored by the three largest subunits.  The other six ride that chart: a gene
# does not have to anchor the chart it is surveyed on.
#
# This runs the whole command-line path rather than the Python API, so it is
# also a check that the three commands compose: write a framework, build it into
# a project file, then survey a batch into that file.
#
# Sizing.  Each gene is surveyed at the walker count the device holds for it.
# A walker carries the Felsenstein partials twice, so one costs 44 MiB on the
# narrowest marker here and 524 MiB on the widest.  No single count suits the
# whole batch, and the engine measures free memory before each gene instead of
# taking one.
#
# The count is a whole number of waves.  One walker is one block, and a wave is
# the walkers the device holds resident at once, which on an NVIDIA GB10 is 48
# multiprocessors times four blocks, or 192.  A walker past a wave waits for a
# place and brings a whole second wave with it, so a fitted count is rounded
# down to a wave and capped at two of them.  With 118 GiB free, six riders and
# the narrowest anchor run two waves.  TIGR03670 affords one wave, and TIGR02390
# affords 177 walkers, which is under a wave and is left unrounded because every
# one of those walkers is already resident.  The count follows the memory free
# at the time, so the two widest markers move between runs.
#
# Throughput at the cell the metric asks for, measured as the slope of wall time
# against the variations actually run, with the halt turned off.  Two budgets a
# gene, about 9000 and about 34000 variations, so the wall time separates into a
# setup cost and a rate.  The patterns column is the distinct site patterns,
# which is what one Felsenstein pass walks.  Only TIGR03670 differs from its raw
# width, at 597 against 599.
#
#     marker     patterns  taxa  walkers      cell  variations a second
#     TIGR02390       867  1958      177  5.08e-04                  347
#     TIGR03670       597  1957      192  4.04e-04                  461
#     TIGR02389       367  1719      384  4.58e-04                  831
#     TIGR00448       179  2139      384  3.69e-04                  954
#     PF03874         123  1596      384  4.13e-04                 1694
#     PF01000         112  2147      384  3.36e-04                 1281
#     PF13656          75  2061      384  3.39e-04                 1430
#     PF01191          73  2050      384  3.24e-04                 1402
#     PF01194          59  2078      384  3.32e-04                 1379
#
# Every gene gets its own cell.  It is the step one nearest-neighbor interchange
# makes across this chart for this gene, so it falls as the taxon count rises.
# The nine ride one chart and so share one extent, 2.733, which puts their grids
# between 10750 and 16858 cells a side.
#
# The rate does not follow the pattern count alone.  The markers cover different
# numbers of genomes, and a variation costs one Felsenstein pass over the whole
# tree, so the taxon count weighs as much as the width.  PF03874 is the fastest
# of the nine on 123 patterns because it carries the fewest taxa.  Setup runs
# from 2.7 seconds on PF01194 to 12.7 on TIGR02390, and covers reading the
# alignment, building the chains and allocating the archive.
#
# At about 34000 variations the nine filled between 228 and 546 niches each.
# The same markers at a cell of 0.02 filled between 2 and 23 over a budget of
# 500000, so the chart now resolves the trees a survey finds rather than
# collecting them into a handful of cells.
#
# At 500000 variations a gene the nine total about 1.5 hours.  The halt is
# left on, so a gene that saturates earlier stops earlier and the whole run
# comes in under that.
#
# The alignments are a named run of the study gtdb-archaea, given as
# GTDB_RUN.  Each survey is a new run folder, results_survey/<UTC time>/ in
# this study, which holds the staged alignments, the framework and the batch,
# the survey file, the log and the commit of the checkout (code.txt).  Every
# hifuku command imports hifuku from this checkout's src/.
#
# Usage:
#     GTDB_RUN=<time> studies/gtdb-rnapol/build.sh [N_ITERS]
#
# Follow it with:
#     tail -f studies/gtdb-rnapol/results_survey/<time>/rnapol.log
#
set -euo pipefail

STUDY="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$STUDY/../.." && pwd)"
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
: "${GTDB_RUN:?give the run of studies/gtdb-archaea/results_download/ as GTDB_RUN}"
AR="$ROOT/studies/gtdb-archaea/results_download/$GTDB_RUN/ar"
[ -d "$AR" ] || { echo "error: no alignments in $AR" >&2; exit 1; }
# The inputs of the survey (the staged alignments, the framework and the
# batch), the survey file and the log all go in the run folder.
OUT="$STUDY/results_survey/$(date -u +%Y%m%dT%H%M%SZ)"
WORK="$OUT"

PROJECT="GTDB-archaea"
RUN_LABEL="RNApol"
N_ITERS="${1:-500000}"
# The niche side is taken from the chart and the gene: a cell wider than the
# step one topological move makes is a cell the survey cannot leave, and that
# step falls as one over the taxon count.  A number here would pin it and, at
# this taxon count, pin it about fifty times too coarse.
CELL='"auto"'
SEED=0
MODEL=lg

# The three widest subunits anchor the chart.  A' and B are the two catalytic
# subunits and carry the most signal, and a wide anchor gives the metric the
# most sites to measure a distance over.
ANCHORS=(TIGR02390 TIGR03670 TIGR02389)
RIDERS=(TIGR00448 PF03874 PF01000 PF13656 PF01191 PF01194)
MARKERS=("${ANCHORS[@]}" "${RIDERS[@]}")

FRAMEWORK="$WORK/rnapol.toml"
BATCH="$WORK/rnapol-batch.toml"
PROJECT_FILE="$OUT/$PROJECT.h5"
LOG="$OUT/rnapol.log"

[ -e "$OUT" ] && { echo "error: $OUT exists; runs are never overwritten" >&2; exit 1; }
mkdir -p "$OUT"
: > "$LOG"
{
    echo "commit $(git -C "$ROOT" rev-parse HEAD)"
    echo "tracked changes:"
    git -C "$ROOT" status --porcelain --untracked-files=no
    echo "alignments studies/gtdb-archaea/results_download/$GTDB_RUN"
} > "$OUT/code.txt"

echo "log:     $LOG"
echo "project: $PROJECT_FILE"
echo

{
    echo "=== $(date -Is) surveying ${#MARKERS[@]} RNA polymerase markers"
    echo "    project   $PROJECT"
    echo "    run       $RUN_LABEL"
    echo "    n_iters   $N_ITERS a gene, cell $CELL, model $MODEL"
    echo

    # The alignment files are named ar122_r202_reps_<marker>.<version>.faa, and
    # a label comes from the file stem, so they are staged under short names.
    # Nothing is copied: a survey records each alignment's own digest, and a
    # symlink digests as the file it points at.
    for marker in "${MARKERS[@]}"; do
        src=$(ls "$AR"/ar122_r202_reps_"$marker"*.faa | head -1)
        ln -sf "$src" "$WORK/$marker.faa"
    done
    echo "staged ${#MARKERS[@]} alignments under $WORK"

    anchors_csv=$(IFS=, ; echo "${ANCHORS[*]}")
    hifuku framework write "$WORK"/*.faa \
        --out "$FRAMEWORK" \
        --model "$MODEL" \
        --metric branch_score \
        --chart "$anchors_csv" \
        --chart-label rnapol-core

    hifuku framework build "$FRAMEWORK" \
        --out "$PROJECT_FILE" \
        --project "$PROJECT" \
        --description "Archaeal RNA polymerase subunits over the GTDB r202 \
representative set, on one chart anchored by the three largest subunits."

    # Every marker is surveyed, the three anchors included: an anchor defines
    # the chart and is still a gene with a likelihood landscape of its own.
    genes=$(printf '"%s", ' "${MARKERS[@]}"); genes="[${genes%, }]"
    cat > "$BATCH" <<EOF
framework = "$(basename "$FRAMEWORK")"
label = "$RUN_LABEL"

[[work]]
chart = 0
genes = $genes

[params]
n_iters = $N_ITERS
cell = $CELL
seed = $SEED
EOF
    echo "wrote $BATCH"
    echo

    started=$SECONDS
    hifuku survey "$BATCH" "$PROJECT_FILE" \
        --label "$RUN_LABEL" \
        --device cuda \
        --progress

    echo
    echo "=== $(date -Is) done in $(( (SECONDS - started) / 60 )) min"
    hifuku inspect "$PROJECT_FILE"
} >> "$LOG" 2>&1

echo "finished; see $LOG"
