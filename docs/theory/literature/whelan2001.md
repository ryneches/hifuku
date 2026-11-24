# Review: A General Empirical Model of Protein Evolution Derived from Multiple Protein Families Using a Maximum-Likelihood Approach

!!! info "Citation"
    - **Whelan, S., & Goldman, N. (2001).** A general empirical model of protein evolution derived from multiple protein families using a maximum-likelihood approach. *Molecular Biology and Evolution*, **18**(5), 691–699.
    - [:material-lock: DOI](https://doi.org/10.1093/oxfordjournals.molbev.a003851)

## Abstract

> Phylogenetic inference from amino acid sequence data uses mainly empirical models
> of amino acid replacement and is therefore dependent on those models. Two of the
> more widely used models, the Dayhoff and JTT models, are estimated using similar
> methods that can utilize large numbers of sequences from many unrelated protein
> families but are somewhat unsatisfactory because they rely on assumptions that
> may lead to systematic error and discard a large amount of the information within
> the sequences. The alternative method of maximum-likelihood estimation may
> utilize the information in the sequence data more efficiently and suffers from no
> systematic error, but it has previously been applicable to relatively few
> sequences related by a single phylogenetic tree. Here, we combine the best
> attributes of these two methods using an approximate maximum-likelihood method.
> We implemented this approach to estimate a new model of amino acid replacement
> from a database of globular protein sequences comprising 3,905 amino acid
> sequences split into 182 protein families. While the new model has an overall
> structure similar to those of other commonly used models, there are significant
> differences. The new model outperforms the Dayhoff and JTT models with respect to
> maximum-likelihood values for a large majority of the protein families in our
> database. This suggests that it provides a better overall fit to the evolutionary
> process in globular proteins and may lead to more accurate phylogenetic tree
> estimates.

---

The counting methods behind the Dayhoff and JTT matrices use many sequences from
many families, but rest on assumptions that can bias the result and discard much
of the information in the sequences. Maximum-likelihood estimation uses the
information fully, but had been practical only for a few sequences related by one
tree. WAG joins the two with an approximate maximum-likelihood method, estimated
from 3,905 sequences in 182 families of globular proteins. On most of those
families it gives a higher likelihood than the Dayhoff and JTT matrices.

## Relevance to Hifuku

WAG is one of Hifuku's built-in protein models, `hifuku.substitution.wag`,
built by the same eigendecomposition as LG ([Le & Gascuel 2008](le2008.md)) and
JTT ([Jones et al. 1992](jones1992.md)). Le and Gascuel later refined the same
estimation approach with a larger database and among-site rate variation.
