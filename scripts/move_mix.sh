#!/usr/bin/env bash
# Survey genes under several move mixes.  Each gene, mix and seed is one
# replicate survey, run in segments by checkpoint and restart.
#
# Every segment is one run in the project file of its survey, made with the
# hifuku command line, so every segment is sealed and every restart names the
# segment it continues.  Each survey has a project file of its own,
# <gene>__m<mix>-s<seed>.h5, because each segment loads and verifies the whole
# file it is appended to, and a file shared by every survey would make that
# cost grow with the whole run.  A run is labeled
# <gene>__m<mix>-s<seed>-L<segment>.  Every segment has the same budget,
# SEGMENT_ITERS variations rounded up to whole checkpoints, so every segment
# asks for about the same wall time.  A survey stops when it halts or after
# MAX_SEGMENTS segments, whichever comes first.
#
# POST_SEGMENTS continues every survey, after it stops, with that many more
# segments of the same budget, with the halt turned off.  They are labeled
# <gene>__m<mix>-s<seed>-P<k>, apart from the L segments, and each restarts
# from the one before it.  They show whether the landscape the survey reported
# when it stopped had settled, which tests a halt rule against what the survey
# would have found had it run on.  A survey that stopped at the cap gets them
# too.
#
# The walker count and the checkpoint cadence are pinned, the same for every
# mix and every segment of a gene.  Left to the engine, the cadence of a device
# survey is capped by the budget of its first segment and inherited by every
# later segment, and on the device the cadence sets how soon a new niche can
# be drawn as a parent.  Pinning keeps the segment schedule out of the walk.
# WALKERS is one count for every gene, or one per gene as
# "gene=count gene=count".
#
# WALKERS=auto makes a probe instead: one segment of PROBE_ITERS variations per
# survey, with the walker count and the cadence left to the engine, so the
# shape it fits and what a segment costs can be read from the project file.
# A probe has no post-stop segments.
#
# Each invocation writes a new directory and never writes into an existing
# one.  The directory holds the project files, the framework and batch files, a
# copy of this script, the commit it ran from, and the log.
#
# Usage:
#   scripts/move_mix.sh
#   DATASET=ncldv WALKERS=auto MIX_INDEXES=1 SEEDS=0 scripts/move_mix.sh
#   DATASET=ncldv SEEDS=0 POST_SEGMENTS=6 scripts/move_mix.sh
#   DATASET=ncldv SEEDS="0 1 2 3 4" QD_TAU=0.1 scripts/move_mix.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATASET="${DATASET:-synthetic}"
WALKERS="${WALKERS:-384}"
WALK_STEPS="${WALK_STEPS:-1}"
PASSES_PER_CHECKPOINT="${PASSES_PER_CHECKPOINT:-8}"
MAX_SEGMENTS="${MAX_SEGMENTS:-24}"   # the cap: a survey that has not halted stops here
POST_SEGMENTS="${POST_SEGMENTS:-6}"  # segments run past the stop, with the halt off
PROBE_ITERS="${PROBE_ITERS:-100000}"
QD_TAU="${QD_TAU:-0.25}"  # the growth exponent at which the QD-score rule halts
SEEDS="${SEEDS:-0 1 2}"
MIX_INDEXES="${MIX_INDEXES:-0 1 2}"
DEVICE="${DEVICE:-cuda}"
OUT="${OUT:-$ROOT/datasets/move-mix/explore-$(date -u +%Y%m%dT%H%M%SZ)}"

# One mix per line: prune-regraft, interchange, branch slide, branch scale.
# Each line sums to 1 in whole thousandths.
MIXES=(
  "0.043 0.107 0.800 0.050"
  "0.100 0.250 0.600 0.050"
  "0.186 0.464 0.300 0.050"
)

case "$DATASET" in
  synthetic)
    DATA="$ROOT/datasets/synthetic_2d"
    GENES="${GENES:-geneB}"
    # The synthetic surveys halt at about 0.1 to 0.4 million variations.
    SEGMENT_ITERS="${SEGMENT_ITERS:-50000}"
    FRAMEWORK="[framework]
model = \"jc69\"
w = 0.5
min_occupancy = 0.0

[alignments]
geneA = \"$DATA/geneA.fasta\"
geneB = \"$DATA/geneB.fasta\"
geneC = \"$DATA/geneC.fasta\"

[[charts]]
anchors = [\"geneA\", \"geneB\", \"geneC\"]
label = \"synthetic\""
    ;;
  ncldv)
    # The chart anchored by capsid-polinto, tf2s and vltf3.  capsid-polinto
    # and vltf3 are surveyed as anchor genes, primase and rnapol2 as genes
    # that anchor no side of the chart.
    DATA="$ROOT/notebooks/data/ncldv_markers/core"
    GENES="${GENES:-capsid-polinto vltf3 primase rnapol2}"
    # The NCLDV surveys halted at about 1.4 to 5.7 million variations under
    # the rate rule.
    SEGMENT_ITERS="${SEGMENT_ITERS:-1000000}"
    FRAMEWORK="[framework]
model = \"lg\"
w = 0.5

[alignments]
capsid-polinto = \"$DATA/capsid-polinto.faa\"
tf2s = \"$DATA/tf2s.faa\"
vltf3 = \"$DATA/vltf3.faa\"
primase = \"$DATA/primase.faa\"
rnapol2 = \"$DATA/rnapol2.faa\"

[[charts]]
anchors = [\"capsid-polinto\", \"tf2s\", \"vltf3\"]
label = \"capsid-polinto+tf2s+vltf3\""
    ;;
  *)
    echo "error: DATASET is synthetic or ncldv, not $DATASET" >&2
    exit 1
    ;;
esac

# The walker count of a gene: from "gene=count ..." when given per gene,
# otherwise the one value for every gene.
walkers_for() {
  local gene="$1" pair
  if [[ "$WALKERS" != *=* ]]; then
    echo "$WALKERS"
    return
  fi
  for pair in $WALKERS; do
    if [[ "${pair%%=*}" == "$gene" ]]; then
      echo "${pair#*=}"
      return
    fi
  done
  echo "error: WALKERS names no count for $gene" >&2
  exit 1
}

if [[ "$WALKERS" == "auto" ]]; then
  MAX_SEGMENTS=1
  POST_SEGMENTS=0
fi

if [[ -e "$OUT" ]]; then
  echo "error: $OUT exists; run data is never written over" >&2
  exit 1
fi
mkdir -p "$OUT/batches"
exec > >(tee -a "$OUT/run.log") 2>&1

# What ran: this script's text and the commit of the code it called.
cp "${BASH_SOURCE[0]}" "$OUT/move_mix.sh"
{
  echo "commit $(git -C "$ROOT" rev-parse HEAD)"
  echo "tracked changes:"
  git -C "$ROOT" status --porcelain --untracked-files=no
} > "$OUT/code.txt"

echo "$FRAMEWORK" > "$OUT/framework.toml"

# Prints True when the survey of the named run, in the named file, halted.
converged() {
  python - "$1" "$2" <<'PY'
import sys
from hifuku.survey_io import Survey
run = Survey.load(sys.argv[1]).run_by_label(sys.argv[2])
print(run.surveys[0].converged)
PY
}

# Writes the batch file of one segment.  Arguments: label, the label of the
# segment it restarts from (empty for the first), variations, and
# force_full_run (true or false).
write_batch() {
  local label="$1" previous="$2" n_iters="$3" force="$4"
  {
    echo 'framework = "../framework.toml"'
    echo "label = \"$label\""
    echo
    echo '[[work]]'
    echo 'chart = 0'
    echo "genes = [\"$gene\"]"
    if [[ -n "$previous" ]]; then
      echo "resume = \"$previous\""
    fi
    echo
    echo '[params]'
    echo 'cell = "auto"'
    echo "n_iters = $n_iters"
    if [[ "$walkers" == "auto" ]]; then
      echo 'n_walkers = "auto"'
      echo 'checkpoint_every = "auto"'
    else
      echo "n_walkers = $walkers"
      echo "checkpoint_every = $checkpoint"
    fi
    echo "walk_steps = $WALK_STEPS"
    echo "seed = $seed"
    echo "p_move_spr = $spr"
    echo "p_move_nni = $nni"
    echo "p_move_slide = $slide"
    echo "p_move_scale = $scale"
    echo "qd_tau = $QD_TAU"
    echo "force_full_run = $force"
  } > "$OUT/batches/$label.toml"
}

for gene in $GENES; do
  walkers="$(walkers_for "$gene")"
  if [[ "$walkers" == "auto" ]]; then
    checkpoint="auto"
    segment_iters="$PROBE_ITERS"
  else
    checkpoint=$((PASSES_PER_CHECKPOINT * walkers * WALK_STEPS))
    # The segment budget in whole checkpoints, so that segment ends fall on
    # checkpoints.
    segment_iters=$(( (SEGMENT_ITERS + checkpoint - 1) / checkpoint * checkpoint ))
  fi
  for i in $MIX_INDEXES; do
    read -r spr nni slide scale <<< "${MIXES[$i]}"
    for seed in $SEEDS; do
      project="$OUT/${gene}__m$i-s$seed.h5"
      hifuku framework build "$OUT/framework.toml" --out "$project"
      previous=""
      halted=""
      for ((segment = 1; segment <= MAX_SEGMENTS; segment++)); do
        label="${gene}__m$i-s$seed-L$segment"
        write_batch "$label" "$previous" "$segment_iters" false
        echo "== $label: mix $i ($spr $nni $slide $scale), seed $seed, segment $segment, $segment_iters variations"
        hifuku survey "$OUT/batches/$label.toml" "$project" --device "$DEVICE"
        previous="$label"
        if [[ "$(converged "$project" "$label")" == "True" ]]; then
          echo "== $label halted"
          halted="$label"
          break
        fi
      done

      if [[ -z "$halted" ]]; then
        echo "== $previous reached the cap of $MAX_SEGMENTS segments without a halt"
      fi

      # Continue the survey past its stop, at the halt or at the cap, with
      # POST_SEGMENTS more segments of the same budget and the halt off.
      for ((post = 1; post <= POST_SEGMENTS; post++)); do
        label="${gene}__m$i-s$seed-P$post"
        write_batch "$label" "$previous" "$segment_iters" true
        echo "== $label: post-stop segment $post of $POST_SEGMENTS, $segment_iters variations, halt off"
        hifuku survey "$OUT/batches/$label.toml" "$project" --device "$DEVICE"
        previous="$label"
      done
    done
  done
done

for project in "$OUT"/*.h5; do
  hifuku verify "$project"
done
