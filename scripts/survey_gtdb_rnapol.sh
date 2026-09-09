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
# taking one.  On an NVIDIA GB10 with 118 GiB free the three anchors ran at 163,
# 237 and 441 walkers and the six riders at the tuned 512.  The count follows
# the memory that is free at the time, so it moves a little between runs.
#
# Throughput.  The table below was measured with the niche side pinned at 0.02,
# which is about fifty times coarser than this chart and these genes ask for. At
# the width the metric asks for, a survey fills tens of times more niches and
# allocates a grid index of about a gigabyte a gene, so both the rate and the
# per-gene setup are different and these figures no longer size a run. Two
# single points, each over 20000 variations and including setup: PF01194 took 60
# seconds against 18, and TIGR02389 85 against 32. Those are not slopes and
# should not be extrapolated; the table wants measuring again.
#
# Throughput at cell 0.02, measured as the slope of wall time against the
# variations actually run, with the halt turned off:
#
#     marker      columns  taxa  walkers  variations a second
#     TIGR02390       867  1958      163                  326
#     TIGR03670       599  1957      237                  417
#     TIGR02389       367  1719      441                  787
#     TIGR00448       179  2139      512                  973
#     PF03874         123  1596      512                 1714
#     PF01000         112  2147      512                 1300
#     PF13656          75  2061      512                 1420
#     PF01191          73  2050      512                 1418
#     PF01194          59  2078      512                 1447
#
# The rate does not follow the column count alone.  The markers cover different
# numbers of genomes, and a variation costs one Felsenstein pass over the whole
# tree, so the taxon count weighs as much as the width.  PF03874 is the fastest
# of the nine on 123 columns because it carries the fewest taxa.  Reading the
# alignment and building the chains costs a further 5 to 10 seconds a gene.
#
# At 500000 variations a gene the nine total about 1.6 hours.  A full run of
# PF01194 at that budget took 353 seconds against 351 predicted from the slope.
# Convergence is left on, so a gene that saturates earlier stops earlier and the
# whole run comes in under that.
#
# Usage:
#     scripts/survey_gtdb_rnapol.sh [N_ITERS]
#
# Follow it with:
#     tail -f datasets/gtdb/rnapol/rnapol.log
#
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
AR="$ROOT/datasets/gtdb/ar"
WORK="$ROOT/datasets/gtdb/rnapol"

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
PROJECT_FILE="$WORK/$PROJECT.h5"
LOG="$WORK/rnapol.log"

mkdir -p "$WORK"
: > "$LOG"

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
