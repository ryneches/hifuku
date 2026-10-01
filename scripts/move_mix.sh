#!/usr/bin/env bash
# DRAFT: a first version of the run script, written to find out what the
# script must do.  Not yet a measurement instrument.
#
# Survey one gene under several move mixes, each as a chain of legs.
#
# Every leg is one run in a single project file, made with the hifuku
# command line, so every leg is sealed and every continuation names the leg it
# resumes.  Each leg is twice as long as the one before, starting at
# FIRST_LEG checkpoints, so the archives stored at leg ends are evenly spaced
# on a logarithmic axis.  A chain stops when its survey converges or after
# MAX_LEGS legs.
#
# The walker count and the checkpoint cadence are pinned, the same for every
# mix and every leg.  Left to the engine, the cadence of a device survey is
# capped by the budget of its first leg and inherited by every later leg, and
# on the device the cadence sets how soon a new niche can be drawn as a
# parent.  Pinning keeps the leg schedule out of the walk.
#
# Each invocation writes a new directory and never writes into an existing
# one.  The directory holds the project file, the framework and batch files, a
# copy of this script, the commit it ran from, and the log.
#
# Usage:
#   scripts/move_mix.sh
#   FIRST_LEG=2 MAX_LEGS=10 SEEDS="0 1 2" DEVICE=cuda scripts/move_mix.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA="${DATA:-$ROOT/datasets/synthetic_2d}"
GENE="${GENE:-geneB}"
WALKERS="${WALKERS:-384}"
WALK_STEPS="${WALK_STEPS:-1}"
PASSES_PER_CHECKPOINT="${PASSES_PER_CHECKPOINT:-8}"
CHECKPOINT=$((PASSES_PER_CHECKPOINT * WALKERS * WALK_STEPS))
FIRST_LEG="${FIRST_LEG:-2}"     # checkpoints in the first leg; each next doubles
MAX_LEGS="${MAX_LEGS:-10}"
SEEDS="${SEEDS:-0 1 2}"
DEVICE="${DEVICE:-cuda}"
OUT="${OUT:-$ROOT/datasets/move-mix/explore-$(date -u +%Y%m%dT%H%M%SZ)}"

# One mix per line: prune-regraft, interchange, branch slide, branch scale.
# Each line sums to 1 in whole thousandths.
MIXES=(
  "0.043 0.107 0.800 0.050"
  "0.100 0.250 0.600 0.050"
  "0.186 0.464 0.300 0.050"
)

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

PROJECT="$OUT/project.h5"
cat > "$OUT/framework.toml" <<EOF
[framework]
model = "jc69"
w = 0.5
min_occupancy = 0.0

[alignments]
geneA = "$DATA/geneA.fasta"
geneB = "$DATA/geneB.fasta"
geneC = "$DATA/geneC.fasta"

[[charts]]
anchors = ["geneA", "geneB", "geneC"]
label = "synthetic"
EOF
hifuku framework build "$OUT/framework.toml" --out "$PROJECT"

# Prints True when the survey of the named run converged.
converged() {
  python - "$PROJECT" "$1" <<'PY'
import sys
from hifuku.survey_io import Survey
run = Survey.load(sys.argv[1]).run_by_label(sys.argv[2])
print(run.surveys[0].converged)
PY
}

for i in "${!MIXES[@]}"; do
  read -r spr nni slide scale <<< "${MIXES[$i]}"
  for seed in $SEEDS; do
    previous=""
    for ((leg = 1; leg <= MAX_LEGS; leg++)); do
      label="m$i-s$seed-L$leg"
      batch="$OUT/batches/$label.toml"
      n_iters=$((FIRST_LEG * (1 << (leg - 1)) * CHECKPOINT))
      {
        echo 'framework = "../framework.toml"'
        echo "label = \"$label\""
        echo
        echo '[[work]]'
        echo 'chart = 0'
        echo "genes = [\"$GENE\"]"
        if [[ -n "$previous" ]]; then
          echo "resume = \"$previous\""
        fi
        echo
        echo '[params]'
        echo 'cell = "auto"'
        echo "n_iters = $n_iters"
        echo "n_walkers = $WALKERS"
        echo "walk_steps = $WALK_STEPS"
        echo "checkpoint_every = $CHECKPOINT"
        echo "seed = $seed"
        echo "p_move_spr = $spr"
        echo "p_move_nni = $nni"
        echo "p_move_slide = $slide"
        echo "p_move_scale = $scale"
      } > "$batch"
      echo "== $label: mix $i ($spr $nni $slide $scale), seed $seed, leg $leg, $n_iters variations"
      hifuku survey "$batch" "$PROJECT" --device "$DEVICE"
      previous="$label"
      if [[ "$(converged "$label")" == "True" ]]; then
        echo "== $label converged"
        break
      fi
    done
  done
done

hifuku verify "$PROJECT"
