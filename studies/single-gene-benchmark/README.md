# Single-gene alignments of a phylogenomic benchmark

**Files:** [`studies/single-gene-benchmark/`](https://github.com/ryneches/hifuku/tree/main/studies/single-gene-benchmark)
on GitHub.

Five data sets of per-gene alignments, 4,771 genes in all, from the
benchmark of fast maximum likelihood programs of Zhou et al. (2018): yeasts,
a clade of flowering plants, insects, birds and annelids. Four are amino
acid alignments and the birds are nucleotide alignments. The deposit states
no license, so the alignments are not shipped: `build.py` downloads the
deposit and extracts the five data sets. One run is shipped, the screen
(`results_screen/20261229T191745Z`), which holds measurements of the
alignments and no sequence.

## Source

Zhou et al. (2018) compared four programs on 19 phylogenomic data sets from
14 studies. They deposited the alignment of every gene of every data set on
figshare, "Single-gene alignments" (Xiaofan Zhou, 6 October 2017,
<https://doi.org/10.6084/m9.figshare.5477749>), described as "Alignments
used for single-gene tree inference." The deposit is one archive,
`single-gene_alignments.tar.bz2` (821,570,348 bytes), with one folder for
each data set and one FASTA file for each gene. Table 2 of the paper names
each data set for the first four letters of the first author of its source
study, then A for amino acids or D for DNA, then a number.

The license field of the figshare record is empty, so the terms on which the
files may be copied are not known. The study therefore keeps the alignments
out of the repository. The download step gets the archive from figshare and
checks it against the size and the MD5 that figshare states.

## The data sets

The study takes five of the 19 data sets, one for each of five lineages that
the other studies of this repository do not cover. The other 14 are not
extracted. The table gives the measurements of the shipped screen run
(`summary.tsv`). A pair of genes is counted against the floor of the
branch score metric when the genes share fewer than 35 taxa; no pair falls
below the floor of the quartet metric, 25 taxa, except in ShenA9 (50 pairs)
and StruA5 (972 pairs).

| Data set | Lineage | Sequence | Genes | Taxa | Median taxa per gene | Median columns | Pairs of genes | Pairs sharing fewer than 35 taxa | Source study |
| - | - | - | -: | -: | -: | -: | -: | -: | - |
| ShenA9 | Saccharomycotina yeasts | amino acid | 1,233 | 96 | 89 | 400 | 759,528 | 996 | Shen et al. (2016) |
| YangA8 | Caryophyllales | amino acid | 1,122 | 95 | 87 | 396 | 628,881 | 0 | Yang et al. (2015) |
| MisoA2 | insects | amino acid | 1,478 | 144 | 134 | 339 | 1,091,503 | 1 | Misof et al. (2014) |
| PrumD6 | birds | nucleotide | 259 | 200 | 200 | 1,636 | 33,411 | 0 | Prum et al. (2015) |
| StruA5 | annelids | amino acid | 679 | 100 | 52 | 223 | 230,181 | 24,809 | Struck et al. (2015) |

The numbers of genes and of taxa agree with Table 2 of Zhou et al. In each
data set, the distinct labels of all the genes together are exactly as many
as the taxa of Table 2, so no taxon has two labels. The labels of four data
sets are species names, and those of PrumD6 also carry a sample code and the
family (`I0231_1774_Tinamidae_Tinamus_major`). YangA8 labels its taxa with
four-letter sample codes (`CBJR`), and the deposit has no key to them.

The study does not trim the alignments. They are the alignments from which
Zhou et al. inferred their single-gene trees, and they differ in how much of
each is gaps: the median share of gaps in a gene is about 1% in ShenA9 and
PrumD6, 13% in YangA8, 18% in StruA5 and 23% in MisoA2. StruA5 is the
sparse one: its median gene carries 52 of the 100 taxa, and one pair of
genes in nine shares fewer than 35 taxa.

Every alignment loads in Hifuku with the type that its extension gives.

## Steps

`build.py` runs three steps. Each writes a new folder,
`results_<step>/<UTC time>/`, with the settings, the commit of the checkout
and the log.

1. **download**: downloads the archive from figshare, about 822 MB, checks
   its size and its MD5 (`eadf3c01df853827e7c931020c7eeac0`), and keeps it.
   The run records the source, the checksum and the time of the download
   (`source.txt`).
2. **extract**: reads the archive of a named download run, and writes each
   alignment of the five data sets to a folder for its data set, about
   274 MB in all, without a change to its contents. It names each file for
   its gene: it removes the suffix that the data set adds to each file name,
   and adds `.faa` for amino acids or `.fna` for nucleotides. The run keeps
   a copy of the `source.txt` of the download run.
3. **screen**: measures every alignment of a named extract run, and writes
   `genes.tsv`, with the taxa, the columns and the share of gaps of each
   gene, and `summary.tsv`, with one row for each data set. The summary
   also gives, over all the pairs of genes of a data set, the median and the
   median absolute deviation of the taxa that a pair shares, and the pairs
   below the taxon floor of each metric. The settings record the floors.

```
python studies/single-gene-benchmark/build.py download
python studies/single-gene-benchmark/build.py extract --download <time>
python studies/single-gene-benchmark/build.py screen --extract <time>
```

| Data set | Suffix removed | Extension |
| - | - | - |
| ShenA9 | `.domain.aa.aln.trimmed.fasta` | `.faa` |
| YangA8 | `.aln-cln` | `.faa` |
| MisoA2 | `.aln` | `.faa` |
| PrumD6 | `.fasta` | `.fna` |
| StruA5 | `.aln` | `.faa` |

The archive is compressed in more than one bzip2 stream. The streaming
reader of Python's `tarfile` stops at the end of the first stream, so the
extract step reads the archive through `bz2.BZ2File`, which reads every
stream.

The shipped screen run reads the extract run `20261229T191616Z`, which reads
the download run `20261229T184233Z`. Neither is shipped. A new download run
gets the same archive, because the step checks it against its MD5, and a new
extract run writes the same files.

<div class="admonition info" markdown>
<p class="admonition-title">Sources</p>

- Zhou, X., Shen, X.-X., Hittinger, C. T., & Rokas, A. (2018). Evaluating fast maximum likelihood-based phylogenetic programs using empirical phylogenomic data sets. *Molecular Biology and Evolution*, **35**(2), 486-503. The benchmark of 19 data sets, the deposit of their single-gene alignments, and Table 2, which names each data set and gives its genes and taxa.
- [:material-lock-open-variant: DOI](https://doi.org/10.1093/molbev/msx302) · [:material-database-outline: figshare](https://doi.org/10.6084/m9.figshare.5477749)
- Shen, X.-X., Zhou, X., Kominek, J., Kurtzman, C. P., Hittinger, C. T., & Rokas, A. (2016). Reconstructing the backbone of the Saccharomycotina yeast phylogeny using genome-scale data. *G3 Genes|Genomes|Genetics*, **6**(12), 3927-3939. The source study of ShenA9.
- [:material-lock-open-variant: DOI](https://doi.org/10.1534/g3.116.034744)
- Yang, Y., Moore, M. J., Brockington, S. F., Soltis, D. E., Wong, G. K.-S., Carpenter, E. J., Zhang, Y., Chen, L., Yan, Z., Xie, Y., Sage, R. F., Covshoff, S., Hibberd, J. M., Nelson, M. N., & Smith, S. A. (2015). Dissecting molecular evolution in the highly diverse plant clade Caryophyllales using transcriptome sequencing. *Molecular Biology and Evolution*, **32**(8), 2001-2014. The source study of YangA8.
- [:material-lock-open-variant: DOI](https://doi.org/10.1093/molbev/msv081)
- Misof, B., Liu, S., Meusemann, K., Peters, R. S., Donath, A., Mayer, C., Frandsen, P. B., Ware, J., Flouri, T., Beutel, R. G., Niehuis, O., Petersen, M., Izquierdo-Carrasco, F., Wappler, T., Rust, J., Aberer, A. J., Aspöck, U., Aspöck, H., Bartel, D., ... Zhou, X. (2014). Phylogenomics resolves the timing and pattern of insect evolution. *Science*, **346**(6210), 763-767. The source study of MisoA2.
- [:material-lock: DOI](https://doi.org/10.1126/science.1257570)
- Prum, R. O., Berv, J. S., Dornburg, A., Field, D. J., Townsend, J. P., Lemmon, E. M., & Lemmon, A. R. (2015). A comprehensive phylogeny of birds (Aves) using targeted next-generation DNA sequencing. *Nature*, **526**(7574), 569-573. The source study of PrumD6.
- [:material-lock: DOI](https://doi.org/10.1038/nature15697)
- Struck, T. H., Golombek, A., Weigert, A., Franke, F. A., Westheide, W., Purschke, G., Bleidorn, C., & Halanych, K. M. (2015). The evolution of annelids reveals two adaptive routes to the interstitial realm. *Current Biology*, **25**(15), 1993-1999. The source study of StruA5.
- [:material-lock-open-variant: DOI](https://doi.org/10.1016/j.cub.2015.06.007)
</div>
