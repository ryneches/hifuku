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
# The script guards against lost data and wasted work.  It never replaces or
# deletes a file, and it never runs a segment that a project file already
# holds.  Provenance and reproducibility are hifuku's: every record is sealed,
# and its seal states the parameters, the parent and the code it ran with.
#
# A new launch writes a new directory.  The directory holds the project
# files, the framework and batch files, a copy of this script, the settings of
# each launch and resume (launch.env), the commit each ran from, and the log.
#
# --resume DIR adds to a launch, to finish it or to extend it.  It writes into
# DIR only.  Its settings are the ones last recorded in DIR/launch.env, and a
# setting given now overrides the recorded one, so a resume can, for example,
# add mixes or seeds.  Each project file already in DIR is checked by
# resume.py, beside this script: its digests and seals, its framework against
# DIR/framework.toml, and every segment it holds against the segment this
# script would run, with the same parameters and continuing the same segment
# before it.  A segment the file holds is skipped; the first one it lacks runs,
# continuing the last one present.  A survey that the settings cannot continue,
# or a damaged file, stops the script with the reason, and nothing already
# written is changed.  Each launch and resume that runs anything appends its
# settings to launch.env, and its commit to code.txt, under its time stamp,
# so the two files record every invocation that added to the directory.
#
# --dry-run makes and runs nothing.  It prints, for each survey, the segments
# present and where the work would start.
#
# Usage:
#   studies/move-mix/build.sh
#   DATASET=ncldv WALKERS=auto MIX_INDEXES=1 SEEDS=0 studies/move-mix/build.sh
#   DATASET=ncldv SEEDS=0 POST_SEGMENTS=6 studies/move-mix/build.sh
#   DATASET=ncldv SEEDS="0 1 2 3 4" QD_TAU=0.1 studies/move-mix/build.sh
#   MIX_INDEXES="0 1 2 3 4" studies/move-mix/build.sh --resume studies/move-mix/results_survey/<time>
#   studies/move-mix/build.sh --resume studies/move-mix/results_survey/<time> --dry-run
#
# Every hifuku command imports hifuku from this checkout's src/, whatever is
# installed, so the code that runs is the commit that code.txt records.
set -euo pipefail

RESUME=""
DRY_RUN=false
while [[ $# -gt 0 ]]; do
  case "$1" in
    --resume) RESUME="${2:?--resume needs a directory}"; shift 2 ;;
    --dry-run) DRY_RUN=true; shift ;;
    *) echo "error: unknown argument $1" >&2; exit 1 ;;
  esac
done

# The settings of a launch.  launch.env records them, and a resume reads them
# back before the defaults below apply.
CONFIG_VARS=(DATASET GENES WALKERS WALK_STEPS PASSES_PER_CHECKPOINT MAX_SEGMENTS
             POST_SEGMENTS PROBE_ITERS QD_TAU SEEDS MIX_INDEXES DEVICE
             SEGMENT_ITERS)
if [[ -n "$RESUME" ]]; then
  if [[ ! -d "$RESUME" ]]; then
    echo "error: --resume $RESUME is not a directory" >&2
    exit 1
  fi
  RESUME="$(cd "$RESUME" && pwd)"
  if [[ -f "$RESUME/launch.env" ]]; then
    # The file holds one block of settings per invocation.  A later block
    # supersedes an earlier one, and a setting given now supersedes both.
    declare -A RECORDED=()
    while IFS='=' read -r key value; do
      [[ -z "$key" || "$key" == \#* ]] && continue
      [[ " ${CONFIG_VARS[*]} " == *" $key "* ]] || continue
      RECORDED["$key"]="$value"
    done < "$RESUME/launch.env"
    for key in "${!RECORDED[@]}"; do
      if [[ -n "${!key+x}" ]]; then
        [[ "${!key}" != "${RECORDED[$key]}" ]] \
          && echo "note: $key=${!key}, given now, replaces $key=${RECORDED[$key]}" >&2
      else
        printf -v "$key" '%s' "${RECORDED[$key]}"
      fi
    done
  else
    echo "note: $RESUME has no launch.env; using the settings given now" >&2
  fi
fi

STUDY="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$STUDY/../.." && pwd)"
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
# A survey file written before survey files held their alignments finds each
# one by its digest.  A resumed launch may name paths the inputs have left, so
# the studies of this repository are searched too.
export HIFUKU_DATA="$ROOT/studies${HIFUKU_DATA:+:$HIFUKU_DATA}"
# The inputs: named runs of other studies.  The synthetic genes of
# synthetic-2d, and the marker alignments of ncldv-markers restricted to the
# taxa all ten share.
SYNTHETIC_RUN="$ROOT/studies/synthetic-2d/results_alignments/20261211T083210Z"
NCLDV_RUN="$ROOT/studies/ncldv-markers/results_core/20261211T084338Z"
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
if [[ -n "$RESUME" ]]; then
  OUT="$RESUME"
else
  OUT="${OUT:-$STUDY/results_survey/$(date -u +%Y%m%dT%H%M%SZ)}"
fi

# One mix per line: prune-regraft, interchange, branch slide, branch scale.
# Each line sums to 1 in whole thousandths.  The mixes differ in their
# topological share, prune-regraft and interchange together: 15%, 35% and 65%
# for mixes 0 to 2, then 5% and 1% for mixes 3 and 4.  Every mix keeps branch
# scale at 0.050 and splits its topological share 2:5 between prune-regraft
# and interchange, to the nearest thousandth.  Branch slide takes the rest.
MIXES=(
  "0.043 0.107 0.800 0.050"
  "0.100 0.250 0.600 0.050"
  "0.186 0.464 0.300 0.050"
  "0.014 0.036 0.900 0.050"
  "0.003 0.007 0.940 0.050"
)

case "$DATASET" in
  synthetic)
    DATA="$SYNTHETIC_RUN"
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
    DATA="$NCLDV_RUN"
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

if [[ -z "$RESUME" && -e "$OUT" ]]; then
  echo "error: $OUT exists; give --resume $OUT to add to it" >&2
  exit 1
fi
if [[ -n "$RESUME" && -f "$OUT/framework.toml" ]] \
   && [[ "$(cat "$OUT/framework.toml")" != "$FRAMEWORK" ]]; then
  echo "error: $OUT/framework.toml is not the framework these settings make" >&2
  exit 1
fi

STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
if ! $DRY_RUN; then
  mkdir -p "$OUT/batches"
  exec > >(tee -a "$OUT/run.log") 2>&1
  [[ -n "$RESUME" ]] && echo "== resumed $STAMP"

  # What ran: this script's text and the commit of the code it called.  A
  # resume adds to the record and keeps the first launch's copy of the script.
  # The record is written once, just before the invocation's first piece of
  # work, so an invocation that runs nothing, or stops before it runs
  # anything, leaves no record.
  RECORDED_INVOCATION=false
  record_invocation() {
    $RECORDED_INVOCATION && return 0
    RECORDED_INVOCATION=true
    if [[ -e "$OUT/build.sh" ]]; then
      cmp -s "${BASH_SOURCE[0]}" "$OUT/build.sh" \
        || cp "${BASH_SOURCE[0]}" "$OUT/build.resumed-$STAMP.sh"
    else
      cp "${BASH_SOURCE[0]}" "$OUT/build.sh"
    fi
    {
      [[ -n "$RESUME" ]] && echo "resumed $STAMP"
      echo "commit $(git -C "$ROOT" rev-parse HEAD)"
      echo "tracked changes:"
      git -C "$ROOT" status --porcelain --untracked-files=no
    } >> "$OUT/code.txt"
    {
      if [[ -n "$RESUME" ]]; then echo "# resumed $STAMP"; else echo "# launched $STAMP"; fi
      for key in "${CONFIG_VARS[@]}"; do
        echo "$key=${!key}"
      done
    } >> "$OUT/launch.env"
  }
  [[ -f "$OUT/framework.toml" ]] || echo "$FRAMEWORK" > "$OUT/framework.toml"
fi

# Prints True when the survey of the named run, in the named file, halted.
run_halted() {
  python - "$1" "$2" <<'PY'
import sys
from hifuku.survey_io import Survey
run = Survey.load(sys.argv[1]).run_by_label(sys.argv[2])
print(run.surveys[0].halted)
PY
}

# Writes the batch file of one segment.  Arguments: label, the label of the
# segment it restarts from (empty for the first), variations, and
# force_full_run (true or false).  A batch file already there, left by the
# launch a resume continues, must be the one this call would write.
write_batch() {
  local label="$1" previous="$2" n_iters="$3" force="$4"
  local target="$OUT/batches/$label.toml"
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
  } > "$target.new"
  if [[ -e "$target" ]]; then
    if ! cmp -s "$target" "$target.new"; then
      rm "$target.new"
      echo "error: $target differs from the batch this launch would write" >&2
      exit 1
    fi
    rm "$target.new"
  else
    mv "$target.new" "$target"
  fi
}

# Records the segments an existing project file holds, as checked by
# resume.py: DONE maps each label to True or False, whether it halted.
# Stops the script on any mismatch or damage.
declare -A DONE=()
read_project() {
  local project="$1" line label stopped
  local -a params=(
    "n_iters=$segment_iters" "walk_steps=$WALK_STEPS" "seed=$seed"
    "p_move_spr=$spr" "p_move_nni=$nni" "p_move_slide=$slide"
    "p_move_scale=$scale" "qd_tau=$QD_TAU"
    "n_walkers=$walkers" "checkpoint_every=$checkpoint")
  local report
  if ! report="$(python "$STUDY/resume.py" "$project" \
      "$OUT/framework.toml" "$gene" "$MAX_SEGMENTS" "$POST_SEGMENTS" \
      "${params[@]}")"; then
    exit 1
  fi
  while read -r label stopped; do
    [[ -n "$label" ]] && DONE["$label"]="$stopped"
  done <<< "$report"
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
      stem="${gene}__m$i-s$seed"
      DONE=()
      if [[ -e "$project" ]]; then
        read_project "$project"
        echo "== $stem: ${#DONE[@]} segments present"
      elif $DRY_RUN; then
        echo "== $stem: no project file; would build the framework and run from L1"
        continue
      else
        record_invocation
        hifuku framework build "$OUT/framework.toml" --out "$project"
      fi

      # run_segment LABEL PREVIOUS FORCE DESCRIPTION: skip a segment the file
      # holds, or run it.  A dry run stops at the first segment it would run,
      # because what follows depends on whether that segment halts.
      previous=""
      pending=false
      run_segment() {
        local label="$1" prev="$2" force="$3" what="$4"
        if [[ -n "${DONE[$label]+x}" ]]; then
          return 0
        fi
        if $DRY_RUN; then
          if [[ "$force" == true ]]; then
            echo "== $stem: would run $label, continuing ${prev:-ab initio}," \
                 "then the rest of the $POST_SEGMENTS post-stop segments"
          else
            echo "== $stem: would run $label, continuing ${prev:-ab initio}," \
                 "then on to the halt or the cap and the post-stop segments"
          fi
          pending=true
          return 0
        fi
        record_invocation
        write_batch "$label" "$prev" "$segment_iters" "$force"
        echo "== $label: $what"
        hifuku survey "$OUT/batches/$label.toml" "$project" --device "$DEVICE"
      }

      halted=""
      for ((segment = 1; segment <= MAX_SEGMENTS; segment++)); do
        label="$stem-L$segment"
        run_segment "$label" "$previous" false \
          "mix $i ($spr $nni $slide $scale), seed $seed, segment $segment, $segment_iters variations"
        $pending && break
        previous="$label"
        stop="${DONE[$label]:-$(run_halted "$project" "$label")}"
        if [[ "$stop" == "True" ]]; then
          [[ -n "${DONE[$label]+x}" ]] || echo "== $label halted"
          halted="$label"
          break
        fi
      done
      $pending && continue

      if [[ -z "$halted" && -z "${DONE[$stem-P1]+x}" ]]; then
        echo "== $previous reached the cap of $MAX_SEGMENTS segments without a halt"
      fi

      # Continue the survey past its stop, at the halt or at the cap, with
      # POST_SEGMENTS more segments of the same budget and the halt off.
      for ((post = 1; post <= POST_SEGMENTS; post++)); do
        label="$stem-P$post"
        run_segment "$label" "$previous" true \
          "post-stop segment $post of $POST_SEGMENTS, $segment_iters variations, halt off"
        $pending && break
        previous="$label"
      done
      if ! $pending && $DRY_RUN; then
        echo "== $stem: complete"
      fi
    done
  done
done

$DRY_RUN && exit 0

for project in "$OUT"/*.h5; do
  hifuku verify "$project"
done
