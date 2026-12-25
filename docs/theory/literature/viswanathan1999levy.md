# Optimizing the success of random searches

!!! info "Citation"
    - **Viswanathan, G. M., Buldyrev, S. V., Havlin, S., da Luz, M. G. E., Raposo, E. P. & Stanley, H. E. (1999).** Optimizing the success of random searches. *Nature*.
    - [:material-lock: DOI](https://doi.org/10.1038/44831)

## Abstract

The letter's opening paragraph, which serves as its abstract (reference numbers
omitted):

> We address the general question of what is the best statistical strategy to
> adapt in order to search efficiently for randomly located objects ('target
> sites'). It is often assumed in foraging theory that the flight lengths of a
> forager have a characteristic scale: from this assumption gaussian, Rayleigh and
> other classical distributions with well-defined variances have arisen. However,
> such theories cannot explain the long-tailed power-law distributions of flight
> lengths or flight times that are observed experimentally. Here we study how the
> search efficiency depends on the probability distribution of flight lengths
> taken by a forager that can detect target sites only in its limited vicinity. We
> show that, when the target sites are sparse and can be visited any number of
> times, an inverse square power-law distribution of flight lengths, corresponding
> to Lévy flight motion, is an optimal strategy. We test the theory by analysing
> experimental foraging data on selected insect, mammal and bird species, and find
> that they are consistent with the predicted inverse square power-law
> distributions.

## Relevance to Hifuku

The survey varies a tree by subtree prune and regraft, nearest-neighbor
interchange, branch slide and branch scale. It has no heavy-tailed relocation.
This paper is the reference for one. Viswanathan et al. (1999) show that, when
targets are sparse and can be revisited, a searcher maximizes its search
efficiency with flight lengths drawn from \( P(l) \sim l^{-\mu} \) at
\( \mu = 2 \). A relocation built on this result would apply
\( \mathrm{round}(l) \) prune-regraft moves for each drawn length \( l \), which
gives many short relocations and a few long ones.
