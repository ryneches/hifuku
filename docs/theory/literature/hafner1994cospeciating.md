# Review: Disparate Rates of Molecular Evolution in Cospeciating Hosts and Parasites

!!! info "Citation"
    - **Hafner, M. S., Sudman, P. D., Villablanca, F. X., Spradling, T. A., Demastes, J. W. & Nadler, S. A. (1994).** Disparate rates of molecular evolution in cospeciating hosts and parasites. *Science*, **265**(5175), 1087–1090.
    - [:material-lock: DOI](https://doi.org/10.1126/science.8066445)

## Abstract

> DNA sequences for the gene encoding mitochondrial cytochrome oxidase I in a group
> of rodents (pocket gophers) and their ectoparasites (chewing lice) provide
> evidence for cospeciation and reveal different rates of molecular evolution in
> the hosts and their parasites. The overall rate of nucleotide substitution (both
> silent and replacement changes) is approximately three times higher in lice, and
> the rate of synonymous substitution (based on analysis of fourfold degenerate
> sites) is approximately an order of magnitude greater in lice. The difference in
> synonymous substitution rate between lice and gophers correlates with a
> difference of similar magnitude in generation times.

---

Where the 1988 study used allozymes, this one uses DNA sequence (mitochondrial
COI) for the same pocket-gopher and chewing-louse system, and it separates two
questions. The first is topological: multiple methods (parsimony, maximum
likelihood, Fitch-Margoliash, and neighbor-joining) recover congruent host and
parasite trees, and Mantel tests confirm the genetic distances are correlated,
so the cospeciation signal holds under sequence data and under several inference
models.

The second question is about rate. Once the trees are aligned, the branch lengths
are not: louse branches are consistently longer. The overall substitution rate is
about threefold higher in lice, and at fourfold-degenerate (silent) sites the
rate is about elevenfold higher. The authors trace this to generation time,
roughly one year in gophers against about forty days in lice, consistent with a
generation-time effect under the neutral theory once the rate is expressed per
generation. Congruent topology and disparate branch length coexist.

## Relevance to Hifuku

The finding that motivates Hifuku is that two lineages can share a branching
history yet evolve at very different rates, so their trees agree in topology while
disagreeing in branch length. Hifuku's branch-score metric is built to see exactly this
split: the Robinson-Foulds term measures topological agreement and the
normalized branch score measures branch-length agreement, and the weight \( w \) tunes
between them ([The Branch-Score Metric](../branch-score-metric.md)). Surveying several genes
on one shared chart lets a reader see where gene maps coincide in topology but
separate in branch length, the sequence-level analogue of the host-parasite
comparison here. See
[Hafner & Nadler 1988](hafner1988coevolution.md) and
[Demastes et al. 2012](demastes2012cophylogeny.md) for the same assemblage.
