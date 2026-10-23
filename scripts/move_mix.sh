#!/usr/bin/env bash
# DRAFT: a first version of the run script, written to find out what the
# script must do.  Not yet a measurement instrument.
#
# Survey genes under several move mixes, each gene, mix and seed as a chain of
# legs.
#
# Every leg is one run in the project file of its chain, made with the hifuku
# command line, so every leg is sealed and every continuation names the leg it
# resumes.  Each chain has a project file of its own, <gene>__m<mix>-s<seed>.h5,
# because each leg loads and verifies the whole file it is appended to, and a
# file shared by every chain would make that cost grow with the whole run.  A
# run is labelled <gene>__m<mix>-s<seed>-L<leg>.  Each leg is twice
# as long as the one before, starting at FIRST_LEG checkpoints, so the archives
# stored at leg ends are evenly spaced on a logarithmic axis.  A chain stops
# when its survey converges or after MAX_LEGS legs.
#
# The walker count and the checkpoint cadence are pinned, the same for every
# mix and every leg of a gene.  Left to the engine, the cadence of a device
# survey is capped by the budget of its first leg and inherited by every later
# leg, and on the device the cadence sets how soon a new niche can be drawn as
# a parent.  Pinning keeps the leg schedule out of the walk.  WALKERS is one
# count for every gene, or one per gene as "gene=count gene=count".
#
# WALKERS=auto makes a probe instead: one leg of PROBE_ITERS variations per
# chain, with the walker count and the cadence left to the engine, so the
# shape it fits and what a leg costs can be read from the project file.
#
# Each invocation writes a new directory and never writes into an existing
# one.  The directory holds the project files, the framework and batch files, a
# copy of this script, the commit it ran from, and the log.
#
# Usage:
#   scripts/move_mix.sh
#   DATASET=ncldv WALKERS=auto MIX_INDEXES=1 SEEDS=0 scripts/move_mix.sh
#   DATASET=ncldv WALKERS="capsid-polinto=512 vltf3=512 primase=256 rnapol2=256" \
#       SEEDS="0 1" scripts/move_mix.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATASET="${DATASET:-synthetic}"
WALKERS="${WALKERS:-384}"
WALK_STEPS="${WALK_STEPS:-1}"
PASSES_PER_CHECKPOINT="${PASSES_PER_CHECKPOINT:-8}"
FIRST_LEG="${FIRST_LEG:-2}"     # checkpoints in the first leg; each next doubles
MAX_LEGS="${MAX_LEGS:-10}"
PROBE_ITERS="${PROBE_ITERS:-100000}"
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
    # Chart 0 of the NCLDV chart set.  capsid-polinto and vltf3 anchor it;
    # primase and rnapol2 ride it.
    DATA="$ROOT/notebooks/data/ncldv_markers/core"
    GENES="${GENES:-capsid-polinto vltf3 primase rnapol2}"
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
  MAX_LEGS=1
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

# Prints True when the survey of the named run, in the named file, converged.
converged() {
  python - "$1" "$2" <<'PY'
import sys
from hifuku.survey_io import Survey
run = Survey.load(sys.argv[1]).run_by_label(sys.argv[2])
print(run.surveys[0].converged)
PY
}

for gene in $GENES; do
  walkers="$(walkers_for "$gene")"
  if [[ "$walkers" == "auto" ]]; then
    checkpoint="auto"
  else
    checkpoint=$((PASSES_PER_CHECKPOINT * walkers * WALK_STEPS))
  fi
  for i in $MIX_INDEXES; do
    read -r spr nni slide scale <<< "${MIXES[$i]}"
    for seed in $SEEDS; do
      project="$OUT/${gene}__m$i-s$seed.h5"
      hifuku framework build "$OUT/framework.toml" --out "$project"
      previous=""
      for ((leg = 1; leg <= MAX_LEGS; leg++)); do
        label="${gene}__m$i-s$seed-L$leg"
        batch="$OUT/batches/$label.toml"
        if [[ "$walkers" == "auto" ]]; then
          n_iters="$PROBE_ITERS"
        else
          n_iters=$((FIRST_LEG * (1 << (leg - 1)) * checkpoint))
        fi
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
        } > "$batch"
        echo "== $label: mix $i ($spr $nni $slide $scale), seed $seed, leg $leg, $n_iters variations"
        hifuku survey "$batch" "$project" --device "$DEVICE"
        previous="$label"
        if [[ "$(converged "$project" "$label")" == "True" ]]; then
          echo "== $label converged"
          break
        fi
      done
    done
  done
done

for project in "$OUT"/*.h5; do
  hifuku verify "$project"
done
