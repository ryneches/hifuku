# GTDB bacterial marker alignments, one species per family

**Files:** [`studies/gtdb-bacteria/`](https://github.com/ryneches/hifuku/tree/main/studies/gtdb-bacteria)
on GitHub.

The 120 bacterial marker gene alignments of GTDB release 202, with one
representative genome from each of the 2,927 bacterial families. The
download is about 690 MB, and the alignments of one genome per family hold
109 MB, so the study ships no data: `build.py` downloads the release and
makes the alignments.

## Source

Release 202 of GTDB (27 April 2021) puts 254,090 bacterial genomes in
45,555 species clusters, 149 phyla, 368 classes, 1,195 orders and 2,927
families. The study reads three of its files:

- the marker table (`bac120_markers_info_r202.tsv`), which names the 120
  bacterial markers and describes each one;
- the taxonomy (`bac120_taxonomy_r202.tsv`), which gives the lineage of
  every genome;
- the archive of marker alignments
  (`bac120_msa_marker_genes_reps_r202.tar.gz`, 654 MB), which holds one
  amino acid alignment for each marker over the representative genome of
  each species.

Each alignment of the archive has a row for each of the 45,555
representative genomes. A genome that does not carry the marker has a row
of gaps. The labels are the accessions of the taxonomy
(`GB_GCA_000024525.1`), unlike the labels of the archaeal alignments, which
the [archaeal study](../gtdb-archaea/README.md) reads.

## One species per family

A chart search cannot use 45,555 taxa in each gene. One genome per family
keeps every phylum, and gives a number of taxa near that of the archaeal
markers, which have 2,339 species. In each family, the families step takes
the genome with residues in the most markers. If two genomes have residues
in the same number of markers, it takes the genome with more residues, and
then the genome whose accession sorts first. The rule chooses for coverage
of the markers. It does not prefer type material or a genome of higher
quality by other measures.

The table gives the measurements of the families run
`20261229T191257Z`, made with the driver of this study.

| Measurement | Value |
| - | -: |
| Families, and so taxa | 2,927 |
| Families with one species, where the rule has no choice | 1,014 |
| Phyla among the taxa | 149 |
| Markers in which the median taxon has residues | 111 of 120 |
| Taxa with residues in all 120 markers | 297 |
| Taxa with residues in fewer than 60 markers | 13 |
| Taxa in a marker: least, median, most | 1,896, 2,688, 2,836 |
| Columns in a marker: median | 296 |
| Pairs of markers | 7,140 |
| Taxa that a pair of markers shares: median (median absolute deviation) | 2,402 (185) |
| Pairs that share fewer than 35 taxa | 0 |

The markers with the fewest taxa are PF02576 (DUF150, 1,896 taxa),
TIGR00186 (rRNA_methyl_3, 1,940) and TIGR02273 (16S_RimM, 1,975).

For each marker, the step writes only the taxa with a residue in it, and
only the columns with a residue in at least one of those taxa. In this
release, no column is all gaps after the choice, so each marker keeps all
of its columns. The step changes no residue and no label. Every alignment
loads in Hifuku as an amino acid alignment.

## Steps

`build.py` runs two steps. Each writes a new folder,
`results_<step>/<UTC time>/`, with the settings, the commit of the checkout
and the log.

1. **download**: downloads the marker table, the taxonomy and the archive
   from `https://data.gtdb.ecogenomic.org/releases/release202/202.0/`,
   about 690 MB in all, and checks each file against the MD5 that the
   `MD5SUM` file of the release gives. The run keeps the files, and records
   the source, the checksums and the time (`source.txt`).
2. **families**: reads the files of a named download run and writes:
   - `alignments/<marker>.faa`, one alignment for each of the 120 markers,
     named by the marker without the version of a Pfam accession, as the
     archaeal study names them;
   - `taxa.tsv`, with the accession, the markers, the residues, the number
     of species in the family and the lineage of each taxon;
   - `markers.tsv`, with the name, the description, the taxa and the
     columns of each marker;
   - `summary.tsv`, with the taxa of the markers, and the taxa that each
     pair of markers shares, with the pairs below the taxon floor of each
     metric. The settings record the floors.

   The run keeps a copy of the `source.txt` of the download run. On the
   NVIDIA GB10, the step takes about 20 s.

```
python studies/gtdb-bacteria/build.py download
python studies/gtdb-bacteria/build.py families --download <time>
```

<div class="admonition info" markdown>
<p class="admonition-title">Sources</p>

- Parks, D. H., Chuvochina, M., Rinke, C., Mussig, A. J., Chaumeil, P.-A., & Hugenholtz, P. (2022). GTDB: an ongoing census of bacterial and archaeal diversity through a phylogenetically consistent, rank normalized and complete genome-based taxonomy. *Nucleic Acids Research*, **50**(D1), D785-D794. Release R06-RS202: 254,090 bacterial genomes in 45,555 species clusters, and the 120 bacterial marker genes of its reference tree.
- [:material-lock-open-variant: DOI](https://doi.org/10.1093/nar/gkab776) · [:material-database-outline: GTDB release 202](https://data.gtdb.ecogenomic.org/releases/release202/202.0/)
</div>
