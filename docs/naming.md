# Naming and terminology

Hifuku draws on two fields: phylogenetics, and metadynamics with numerical methods. The
two fields use different terms for related ideas. This page fixes the vocabulary. Write
for a biologist first, and add a short note for the reader from the other field where the
terms differ.

Two rules hold in code and documentation:

1. Use one name for one thing.
2. Do not call a bias-derived quantity a likelihood or a free energy. The likelihood is
   the alignment log-likelihood of a tree. The bias is a separate quantity that guides
   sampling.

## Three quantities

Hifuku computes a likelihood landscape for a gene and renders it over a shared 2D chart.
Three quantities do three separate jobs.

| Quantity | Definition | Role |
| - | - | - |
| log-likelihood | log P(alignment given the tree and model) | rendered as the elevation of the map |
| exploration bias V | the deposited metadynamics bias | selects which trees to sample |
| the map | log-likelihood over the 2D chart | the rendered result |

The log-likelihood is the scientific result. The bias selects samples. The map takes its
elevation from the log-likelihood, not from the bias.

## Term map

| Use this | Not this | Note for the reader from the other field |
| - | - | - |
| log-likelihood, elevation | free energy | in physics the elevation is minus an energy, and larger is better here |
| exploration bias, coverage, deposit history | likelihood, free energy | in metadynamics this is the deposited bias V, used only to select samples |
| chart coordinate | collective variable | in metadynamics the CV that Hifuku samples and biases along |
| walker | posterior chain | in phylogenetics a walker resembles an MCMC chain but does not target a posterior |
| split | clade | trees are unrooted, so a branch is a split |
| metric saturation | substitution saturation | loss of tree-distance resolution, distinct from sequence saturation |

## Notes for the reader from another field

### From metadynamics

In a molecular system you reconstruct the free energy from the deposited bias, and that
reconstruction is the result. Hifuku does not do this. It evaluates the exact
log-likelihood of any tree directly, so it never reconstructs the landscape from the
bias. The bias only selects samples. Every elevation on the map is a directly computed
log-likelihood, and the bias-derived quantities are diagnostics of sampling coverage.

### From phylogenetic MCMC

Hifuku does not estimate a posterior distribution. The walkers sample for coverage, not
from a target density. Hifuku therefore does not maintain detailed balance, and it uses
goal-directed moves such as long jumps and restarts. Such moves would be incorrect in a
posterior sampler such as MrBayes or BEAST. They are correct here because the elevations
are exact log-likelihoods, computed for each sampled tree.

## Ambiguous terms

- **kernel**: the word is overloaded. State which one you mean: a CUDA kernel (a device
  function), the SPH smoothing kernel (the bias-surface basis W), or a KDE kernel (a
  density estimate).
- **chart, not space**: the anchor plane is a local Euclidean chart of non-Euclidean tree
  space (CAT(0), or BHV), not the space itself.
- **kT**: the log-likelihood scale, not a physical temperature. Metadynamics here is an
  enhanced-sampling method, not a thermodynamic system.
- **likelihood threshold**: the threshold that bounds the rendered region and serves as a
  convergence reference is a parameter, not a bound on sampling. The walkers still visit
  low-likelihood regions.
