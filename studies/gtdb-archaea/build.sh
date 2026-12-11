#!/usr/bin/env bash
#
# Fetch the GTDB archaeal marker gene alignments.
#
# The surveys in this repository run on the archaeal marker gene alignments of
# GTDB release 202, which are not committed here.  This downloads all 122 of
# them and stages the subset a survey is pointed at.
#
# Source:
#     https://data.gtdb.ecogenomic.org/releases/release202/202.0/
#
# Three files are read.  The marker information table names all 122 archaeal
# markers and describes each one.  The marker gene archive holds one aligned
# amino acid file per marker, over the species representative genomes.  The
# taxonomy assigns a lineage to every genome, which the surveys do not need but
# which a reader almost always wants beside them.
#
# All 122 markers are extracted.  The staged subset is the RNA polymerase set,
# which is every marker whose description in GTDB's own table names an RNA
# polymerase.  That is nine of the 122, and it is a rule this script applies
# rather than a list it carries:
#
#     TIGR02390  RNA_pol_rpoA1   DNA-directed RNA polymerase subunit A'
#     TIGR03670  rpoB_arch       DNA-directed RNA polymerase subunit B
#     TIGR02389  RNA_pol_rpoA2   DNA-directed RNA polymerase, subunit A''
#     TIGR00448  rpoE            DNA-directed RNA polymerase
#     PF03874    RNA_pol_Rpb4    RNA polymerase Rpb4
#     PF01000    RNA_pol_A_bac   RNA polymerase Rpb3/RpoA insert domain
#     PF13656    RNA_pol_L_2     RNA polymerase Rpb3/Rpb11 dimerisation domain
#     PF01191    RNA_pol_Rpb5_C  RNA polymerase Rpb5, C-terminal domain
#     PF01194    RNA_pol_N       RNA polymerases N / 8 kDa subunit
#
# They are the subunits of one enzyme, which is what makes them a useful set to
# survey together: a chart anchored by three of them is a coordinate system the
# other six can be read against, and disagreement between them is disagreement
# about one shared history rather than between unrelated genes.  The other 113
# markers are extracted and left alone, so a survey of a different set needs no
# second download.
#
# Each download is a new run folder, results_download/<UTC time>/ in this
# study, which records the source and the time of the download (source.txt)
# and the commit of the checkout (code.txt).  The download is about 26 MB.
# Given the name of an earlier run, the script carries it on instead: a file
# already present is skipped, and an interrupted download resumes.
#
# Usage:
#     studies/gtdb-archaea/build.sh [RUN]
set -euo pipefail

BASE="https://data.gtdb.ecogenomic.org/releases/release202/202.0"
STUDY="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$STUDY/../.." && pwd)"
if [ $# -gt 0 ]; then
    DEST="$STUDY/results_download/$1"
    [ -d "$DEST" ] || { echo "error: no run $DEST to carry on" >&2; exit 1; }
else
    DEST="$STUDY/results_download/$(date -u +%Y%m%dT%H%M%SZ)"
fi

MARKER_INFO="ar122_marker_info_r202.tsv"
MARKER_MSA="ar122_msa_marker_genes_reps_r202.tar.gz"
TAXONOMY="ar122_taxonomy_r202.tsv"

mkdir -p "$DEST/ar" "$DEST/rnapol"
{
    echo "source $BASE"
    echo "downloaded $(date -u +%Y-%m-%dT%H:%M:%SZ)"
} >> "$DEST/source.txt"
{
    echo "commit $(git -C "$ROOT" rev-parse HEAD)"
    echo "tracked changes:"
    git -C "$ROOT" status --porcelain --untracked-files=no
} >> "$DEST/code.txt"

# --retry covers a dropped connection, and -C - resumes a partial file rather
# than starting the 26 MB again.
fetch() {
    local url="$1" out="$2"
    if [ -s "$out" ]; then
        echo "have    $(basename "$out")"
        return
    fi
    echo "fetch   $(basename "$out")"
    curl -fL --retry 3 --retry-delay 2 -C - --progress-bar "$url" -o "$out"
}

echo "source: $BASE"
echo "dest:   $DEST"
echo

fetch "$BASE/auxillary_files/$MARKER_INFO" "$DEST/$MARKER_INFO"
fetch "$BASE/$TAXONOMY" "$DEST/$TAXONOMY"
fetch "$BASE/genomic_files_reps/$MARKER_MSA" "$DEST/$MARKER_MSA"
echo

n_in_archive=$(tar -tzf "$DEST/$MARKER_MSA" | grep -c '\.faa$')
n_present=$(find "$DEST/ar" -name 'ar122_r202_reps_*.faa' | wc -l)
if [ "$n_present" -eq "$n_in_archive" ]; then
    echo "have    $n_present marker alignments in $DEST/ar"
else
    echo "extracting $n_in_archive marker alignments into $DEST/ar"
    tar -xzf "$DEST/$MARKER_MSA" -C "$DEST/ar"
fi
echo

# The selection rule, applied to GTDB's table rather than written out here.  The
# first column is prefixed with the database the marker comes from, so it is cut
# back to the accession the alignment files are named by.
MARKERS=$(awk -F'\t' 'NR > 1 && tolower($3) ~ /rna polymerase/ {
              sub(/^(PFAM|TIGR)_/, "", $1); print $1 }' "$DEST/$MARKER_INFO")
n_markers=$(echo "$MARKERS" | grep -c . || true)

# The survey reads a label from the file stem, so the alignments are staged
# under short names.  A Pfam accession carries the version it was built from,
# and the label drops it, because the surveys, the batch files and the charts
# all name the gene without it.  Nothing is copied: a survey records each
# alignment's own digest, and a symlink digests as the file it points at.
echo "staging $n_markers RNA polymerase markers into $DEST/rnapol"
for marker in $MARKERS; do
    label="${marker%.*[0-9]}"
    src=$(ls "$DEST/ar/ar122_r202_reps_${marker}"*.faa | head -1)
    ln -sf "$src" "$DEST/rnapol/$label.faa"
done

echo
echo "    a row is present for every representative genome, and one that does"
echo "    not carry the marker is all gaps, so these are rows and not taxa"
for marker in $MARKERS; do
    label="${marker%.*[0-9]}"
    n_row=$(grep -c '^>' "$DEST/rnapol/$label.faa")
    width=$(awk '/^>/ {if (seen) exit; seen=1; next} {n += length($0)} END {print n}' \
            "$DEST/rnapol/$label.faa")
    printf '    %-12s %5d rows  %5d columns\n' "$label" "$n_row" "$width"
done

echo
echo "run $(basename "$DEST"); survey it with"
echo "    GTDB_RUN=$(basename "$DEST") studies/gtdb-rnapol/build.sh"
