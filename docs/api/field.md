# Field Assembly

The `LikelihoodField` is the primary per-alignment output artifact: sampled
trees in global-namespace embedding coordinates, with reweighted likelihoods
and a free-energy profile, serialized to HDF5.

!!! note "Commensurability contract"
    For multi-gene joint analysis, pre-register all reference trees into a
    shared `TaxonTable` **before** calling `run_field` on any gene. See
    [`run_field`][hifuku.field.run_field] for details.

::: hifuku.field.LikelihoodField

::: hifuku.field.run_field

::: hifuku.field.save_field

::: hifuku.field.load_field
