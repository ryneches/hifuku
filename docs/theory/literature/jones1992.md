# Review: The Rapid Generation of Mutation Data Matrices from Protein Sequences

!!! info "Citation"
    - **Jones, D. T., Taylor, W. R., & Thornton, J. M. (1992).** The rapid generation of mutation data matrices from protein sequences. *Bioinformatics (Computer Applications in the Biosciences)*, **8**(3), 275–282.
    - [:material-lock: DOI](https://doi.org/10.1093/bioinformatics/8.3.275)

## Abstract

> An efficient means for generating mutation data matrices from large numbers of
> protein sequences is presented here. By means of an approximate peptide-based
> sequence comparison algorithm, the set sequences are clustered at the 85%
> identity level. The closest relating pairs of sequences are aligned, and observed
> amino acid exchanges tallied in a matrix. The raw mutation frequency matrix is
> processed in a similar way to that described by Dayhoff et al. (1978), and so the
> resulting matrices may be easily used in current sequence analysis applications,
> in place of the standard mutation data matrices, which have not been updated for
> 13 years. The method is fast enough to process the entire SWISS-PROT databank in
> 20 h on a Sun SPARCstation 1, and is fast enough to generate a matrix from a
> specific family or class of proteins in minutes. Differences observed between our
> 250 PAM mutation data matrix and the matrix calculated by Dayhoff et al. are
> briefly discussed.

---

The paper updates the Dayhoff mutation data matrix with a faster way to count.
Sequences are clustered at 85% identity, the closest pairs are aligned, and every
observed amino acid exchange, an accepted point mutation, is tallied. The raw
count matrix is symmetric by construction, because an aligned pair does not say
which residue changed into which. It is then processed as Dayhoff et al. did. The
published 250 PAM matrix rests on 59,190 accepted point mutations in 16,130
protein sequences.

This is a counting method. It does not fit a substitution model to the data, and
Whelan and Goldman (2001) name it among the methods whose assumptions can bias the
estimate.

## Relevance to Hifuku

JTT is one of Hifuku's built-in protein models, `hifuku.substitution.jtt`,
built by the same eigendecomposition as WAG ([Whelan & Goldman 2001](whelan2001.md))
and LG ([Le & Gascuel 2008](le2008.md)); only the exchangeabilities and the
stationary frequencies differ.
