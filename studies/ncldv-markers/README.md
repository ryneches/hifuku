# *Nucleocytoviricota* marker alignments

**Files:** [`studies/ncldv-markers/`](https://github.com/ryneches/hifuku/tree/main/studies/ncldv-markers)
on GitHub.

The ten marker protein alignments of Guglielmini et al. (2019), and the same
alignments restricted to the 49 taxa that all ten share: the inputs of the
*Nucleocytoviricota* surveys, of the browser application's *Nucleocytoviricota*
example, and of the chart selection notebook.

## Source

The alignments are the authors' deposit on Zenodo, "Additional data"
(Guglielmini, Woo, Krupovic, Forterre and Gaia, 14 August 2019,
<https://doi.org/10.5281/zenodo.3368642>, CC BY 4.0), the supplement to the
preprint of the paper (<https://doi.org/10.1101/455816>). The archive holds
the protein alignments before and after trimming, the trees of the paper's
figures, and the list of core genes. The ten alignments here are the
trimmed ones, `Alignments/Post-trimming/*.faa`: eight of the core genes
(`capsid`, `dnapol`, `primase`, `vltf3`, `tf2s`, `pATPase`, `rnapol1`,
`rnapol2`) and two that also hold the Polinton-encoded homologs
(`capsid-polinto`, `pATPase-polinto`).

## Steps

`build.py` runs two steps. Each writes a new folder,
`results_<step>/<UTC time>/`, with the settings, the commit of the checkout
and the log.

1. **alignments**: downloads the Zenodo archive, checks it against the MD5
   that the record states (`fa701a2f8cb34c4233ebf40fbe824226`), and
   extracts the ten trimmed alignments. The run records the source, the
   checksum and the time of the download (`source.txt`).
2. **core**: every alignment of a named alignments run, restricted to the
   taxa that all ten share, in sorted order, each sequence on one line. No
   Polinton is among the 49 shared taxa, so `capsid-polinto` holds the same
   proteins as `capsid`, and `pATPase-polinto` as `pATPase`.

```
python studies/ncldv-markers/build.py alignments
python studies/ncldv-markers/build.py core --alignments 20260807T095843Z
```

## The shipped runs

`results_alignments/20260807T095843Z` holds the alignments as the authors
sent them to the project, before the study had a driver; they were added in
commit `6a75044`, whose time names the run. All ten are byte for byte the
trimmed alignments of the Zenodo archive, as a run of the alignments step
on 11 December 2026 showed. `results_core/20261211T084338Z` is the core
step's run of them.

<div class="admonition info" markdown>
<p class="admonition-title">Sources</p>

- Guglielmini, J., Woo, A. C., Krupovic, M., Forterre, P., & Gaia, M. (2019). Diversification of giant and large eukaryotic dsDNA viruses predated the origin of modern eukaryotes. *Proceedings of the National Academy of Sciences*, **116**(39), 19585-19592. The marker genes and their alignments.
- [:material-lock-open-variant: DOI](https://doi.org/10.1073/pnas.1912006116) · [:material-database-outline: Zenodo](https://doi.org/10.5281/zenodo.3368642)
- [:material-note-text-outline: Guglielmini et al. 2019](https://ryneches.github.io/hifuku/theory/literature/guglielmini2019/)
- [:material-code-tags: `load_alignment`](https://ryneches.github.io/hifuku/api/alignment/#hifuku.alignment.load_alignment)
</div>
