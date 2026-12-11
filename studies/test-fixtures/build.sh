#!/usr/bin/env bash
# Generate ground-truth phylogenetic test fixtures for Hifuku
# using IQ-TREE 2's AliSim simulator, then compute reference per-site and total
# log-likelihoods on the EXACT generating tree+model so unit tests can assert
# against known numbers (not just self-consistency).
#
# Requires IQ-TREE >= 2.2.0 on PATH (AliSim is built in). On the DGX Spark this is
# aarch64: build IQ-TREE from source if no ARM release is published.
#
# Each fixture directory gets:
#   <name>.fa            simulated alignment
#   <name>.true.treefile generating tree (with branch lengths)
#   <name>.true.model    generating model string
#   <name>.sitelh        reference per-site log-likelihoods (from -wsl)
#   <name>.iqtree        IQ-TREE log incl. total logL on the fixed true tree
#   MANIFEST             exact commands + seed + iqtree version (reproducibility)
#
# All fixtures use a fixed SEED so regeneration is deterministic.  Each run is
# a new folder, results_fixtures/<UTC time>/ in this study, with the commit of
# the checkout (code.txt).  The study README says which fixtures of the
# shipped run this script makes, and where the others come from.
#
# Usage:
#   studies/test-fixtures/build.sh

set -euo pipefail

IQTREE="${IQTREE:-iqtree3}"
SEED="${SEED:-20240601}"
STUDY="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$STUDY/../.." && pwd)"
ROOT="$STUDY/results_fixtures/$(date -u +%Y%m%dT%H%M%SZ)"
[ -e "$ROOT" ] && { echo "error: $ROOT exists; runs are never overwritten" >&2; exit 1; }
mkdir -p "$ROOT"
{
  echo "commit $(git -C "$REPO" rev-parse HEAD)"
  echo "tracked changes:"
  git -C "$REPO" status --porcelain --untracked-files=no
} > "$ROOT/code.txt"

VER="$("$IQTREE" --version 2>/dev/null | head -1 || echo 'iqtree-not-found')"
echo "Using: $VER (seed=$SEED)"

# Helper: given an alignment, a true tree and a model, compute reference logL with
# topology AND branch lengths AND model parameters held fixed, dumping site lh.
# NOTE: verify these flags against your IQ-TREE version's `--help`:
#   -te  : user tree, topology fixed   |  -blfix : fix branch lengths
#   -wsl : write site log-likelihoods  |  --no-ml-tree avoids any search
ref_loglik () {
  local aln=$1 tree=$2 model=$3 pre=$4
  "$IQTREE" -s "$aln" -te "$tree" -m "$model" -blfix -wsl \
            -pre "$pre" -seed "$SEED" -nt 1 -redo >/dev/null
}

# Helper: simulate one alignment on a GIVEN newick tree + model of GIVEN length.
sim () {
  local prefix=$1 tree=$2 model=$3 len=$4
  "$IQTREE" --alisim "$prefix" -t "$tree" -m "$model" --length "$len" \
            -seed "$SEED" -af fasta --out-format fasta -redo >/dev/null
}

# ---------------------------------------------------------------------------
# 1) minimal_4taxon: single quartet; the smallest exact unit test.
# ---------------------------------------------------------------------------
d="$ROOT/minimal_4taxon"; mkdir -p "$d"
echo "((A:0.10,B:0.12):0.08,(C:0.15,D:0.09):0.07);" > "$d/min.true.treefile"
M_NT='GTR{1.0,2.5,1.2,0.8,3.0}+F{0.3,0.2,0.2,0.3}+G4{0.6}'
echo "$M_NT" > "$d/min.true.model"
sim "$d/min" "$d/min.true.treefile" "$M_NT" 1000
ref_loglik "$d/min.fa" "$d/min.true.treefile" "$M_NT" "$d/min.ref"

# ---------------------------------------------------------------------------
# 2) polytomy: a zero-length internal branch (multifurcation per assumption 1).
#    The (C,D,E) clade collapses: the C/D split sits on a 0.0-length edge.
# ---------------------------------------------------------------------------
d="$ROOT/polytomy"; mkdir -p "$d"
echo "((A:0.10,B:0.12):0.09,((C:0.11,D:0.10):0.0,E:0.13):0.08);" > "$d/poly.true.treefile"
echo "$M_NT" > "$d/poly.true.model"
sim "$d/poly" "$d/poly.true.treefile" "$M_NT" 1500
ref_loglik "$d/poly.fa" "$d/poly.true.treefile" "$M_NT" "$d/poly.ref"

# ---------------------------------------------------------------------------
# 3) protein: 20-state path (LG+G). Forces the kernel to be state-count general.
# ---------------------------------------------------------------------------
d="$ROOT/protein"; mkdir -p "$d"
echo "(((P1:0.2,P2:0.25):0.1,(P3:0.18,P4:0.22):0.12):0.15,(P5:0.3,P6:0.28):0.1,P7:0.27);" > "$d/prot.true.treefile"
M_AA='LG+G4{0.8}'
echo "$M_AA" > "$d/prot.true.model"
sim "$d/prot" "$d/prot.true.treefile" "$M_AA" 800
ref_loglik "$d/prot.fa" "$d/prot.true.treefile" "$M_AA" "$d/prot.ref"

# ---------------------------------------------------------------------------
# 4) medium: ~100 taxa, a few thousand sites, for GPU saturation / bandwidth
#    profiling (NOT a correctness oracle; logL still recorded for regression).
# ---------------------------------------------------------------------------
d="$ROOT/medium"; mkdir -p "$d"
"$IQTREE" --alisim "$d/medium" -t "RANDOM{bd{0.1/0.05}/100}" -m "$M_NT" \
          --length 4000 -seed "$SEED" -af fasta --out-format fasta -redo >/dev/null
# AliSim writes the random tree it used to <prefix>.treefile; reuse it as truth.
cp "$d/medium.treefile" "$d/medium.true.treefile" 2>/dev/null || true
echo "$M_NT" > "$d/medium.true.model"
ref_loglik "$d/medium.fa" "$d/medium.true.treefile" "$M_NT" "$d/medium.ref"

# ---------------------------------------------------------------------------
# Manifest
# ---------------------------------------------------------------------------
cat > "$ROOT/MANIFEST" <<EOF
Hifuku test fixtures: generated $(date -u +%Y-%m-%dT%H:%M:%SZ)
IQ-TREE: $VER
Seed: $SEED
Nucleotide model: $M_NT
Protein model:    $M_AA
EOF

echo "Done. Fixtures under $ROOT/. Reference logL in each *.ref.iqtree / *.ref.sitelh."
