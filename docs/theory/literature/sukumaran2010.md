# Review: DendroPy: A Python Library for Phylogenetic Computing

!!! info "Citation"
    - **Sukumaran, J., & Holder, M. T. (2010).** DendroPy: a Python library for phylogenetic computing. *Bioinformatics*, **26**(12), 1569–1571.
    - [:material-lock-open-variant: DOI](https://doi.org/10.1093/bioinformatics/btq228)

## Abstract

> DendroPy is a Python library providing classes and utilities for reading,
> writing, and manipulating phylogenetic trees and character matrices in a range
> of formats including Newick, NEXUS, NeXML, and PHYLIP. The library is designed
> for rapid development of phylogenetic analysis pipelines in Python.

---

DendroPy is the standard Python library for working with phylogenetic data in
scripts and pipelines. It provides:

- Tree objects with full manipulation (rerooting, pruning, grafting, ladderizing)
- Character matrix objects (DNA, RNA, protein, standard) with taxon namespace management
- File I/O in Newick, NEXUS, NeXML, PHYLIP, and other formats
- Pairwise tree distance metrics including RF distance and symmetric-difference metrics
- Coalescent simulation and tree comparisons

Hifuku uses DendroPy at several points. The alignment I/O layer reads alignments
via `DnaCharacterMatrix` and `ProteinCharacterMatrix`, which handle taxon
namespace registration: every taxon in the alignment is given a persistent
integer index in a shared `TaxonNamespace`, ensuring that the same species name
maps to the same index across different alignments and trees. This is essential
for the multi-gene framework, where fields from different genes must be
comparable across a shared taxon table.

DendroPy's tree restriction semantics (removing taxa and collapsing degree-2
internal nodes) are used when pruning a full tree to a taxon subset for
gene-specific likelihood computation. The restriction operation is guaranteed to
preserve all inter-leaf patristic distances for the retained leaves, which is
the restriction-invariance property described in
[Section 1.1](../index.md#11-patristic-distance) of the theory document.

DendroPy's Newick and NEXUS parsers are also used for reading IQ-TREE 2 output
trees and for writing trees during diagnostic output.
