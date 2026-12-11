# GTDB archaeal marker alignments

**Files:** [`studies/gtdb-archaea/`](https://github.com/ryneches/hifuku/tree/main/studies/gtdb-archaea)
on GitHub.

The 122 archaeal marker gene alignments of GTDB release 202, over the
species representative genomes, with the marker table and the taxonomy.
They are too large to ship; `build.sh` downloads them.

## Steps

`build.sh` runs one step, a download, into a new folder,
`results_download/<UTC time>/`:

- from `https://data.gtdb.ecogenomic.org/releases/release202/202.0/`, the
  marker table (`ar122_marker_info_r202.tsv`), the taxonomy
  (`ar122_taxonomy_r202.tsv`) and the marker alignment archive, about 26 MB;
- `ar/`: the 122 alignments, extracted;
- `rnapol/`: links to the nine RNA polymerase markers, under short names,
  chosen by the rule that their description in GTDB's table names an RNA
  polymerase;
- `source.txt`, the URL and the time of each download, and `code.txt`, the
  commit of the checkout.

```
studies/gtdb-archaea/build.sh          # a new download
studies/gtdb-archaea/build.sh <time>   # carry on an interrupted one
```

The genome metadata table of the release (`ar122_metadata_r202.tsv`) is not
downloaded.

<div class="admonition info" markdown>
<p class="admonition-title">Sources</p>

- Parks, D. H., Chuvochina, M., Rinke, C., Mussig, A. J., Chaumeil, P.-A., & Hugenholtz, P. (2022). GTDB: an ongoing census of bacterial and archaeal diversity through a phylogenetically consistent, rank normalized and complete genome-based taxonomy. *Nucleic Acids Research*, **50**(D1), D785-D794. Release R06-RS202: 4316 archaeal genomes in 2339 species clusters, and the 122 archaeal marker genes of its reference tree.
- [:material-lock-open-variant: DOI](https://doi.org/10.1093/nar/gkab776) · [:material-database-outline: GTDB release 202](https://data.gtdb.ecogenomic.org/releases/release202/202.0/)
</div>
