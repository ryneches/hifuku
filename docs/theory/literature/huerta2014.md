# Review: PhylomeDB v4: Zooming into the Plurality of Evolutionary Histories of a Genome

!!! info "Citation"
    - **Huerta-Cepas, J., Capella-Gutiérrez, S., Pryszcz, L. P., Marcet-Houben, M., & Gabaldón, T. (2014).** PhylomeDB v4: zooming into the plurality of evolutionary histories of a genome. *Nucleic Acids Research*, **42**(D1), D897–D902.
    - [:material-lock-open-variant: DOI](https://doi.org/10.1093/nar/gkt1177)

## Abstract

> PhylomeDB v4 substantially expands the collection of genome-wide phylomes,
> adds support for browsing multiple evolutionary histories per gene family,
> and introduces improved orthology and paralogy predictions based on the
> expanded tree collection. The database now covers over 700,000 trees from
> more than 100 phylomes.

---

PhylomeDB v4 is a major expansion of the PhylomeDB resource (see
[:material-note-text-outline: PhylomeDB v3](huerta2011.md)), doubling the number
of phylomes and introducing new tools for comparing and summarizing the
plurality of evolutionary histories inferred for gene families. The title's
"plurality of evolutionary histories" refers to the fact that different genes
in a genome tell different stories about organismal history due to horizontal
gene transfer, gene duplication, and lineage sorting; PhylomeDB v4 makes it
possible to browse all of these histories together.

Key additions in v4 include an improved web interface with phylogenetic tree
visualization, programmatic REST API access, and integration of multiple
reference phylomes allowing cross-phylome comparisons. The database also
includes per-tree model selection information (the substitution model that
was selected during inference), which is directly useful for reproducing the
likelihood landscape under the correct model.

Hifuku uses PhylomeDB v4 (alongside v3) as a source of empirical datasets.
The expanded coverage provides a broader range of taxonomic groups and gene
families, useful for testing Hifuku's behavior across diverse evolutionary
contexts: deep versus shallow divergences, fast versus slow-evolving protein
families, and trees with varying degrees of bootstrap support (indicating
whether the likelihood landscape is unimodal or multimodal near the
maximum-likelihood tree).
