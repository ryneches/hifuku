# *Nucleocytoviricota* marker alignments

The ten marker protein alignments of Guglielmini et al. (2019), and the same
alignments restricted to the 49 taxa that all ten share: the inputs of the
*Nucleocytoviricota* surveys, of the browser application's *Nucleocytoviricota*
example, and of the chart selection notebook.

## Pieces

- `results_alignments/20260807T095843Z`: the source. Eight alignments of
  the core genes (`capsid`, `dnapol`, `primase`, `vltf3`, `tf2s`, `pATPase`,
  `rnapol1`, `rnapol2`) and two that also hold the Polinton-encoded homologs
  (`capsid-polinto`, `pATPase-polinto`), from Guglielmini et al. (2019).
  The repository does not record the URL they were downloaded from or the
  date; they were added in commit `6a75044`, whose time names the run. No
  script makes them.
- **core**, the one step of `build.py`: every alignment restricted to the
  taxa that all ten share, in sorted order, each sequence on one line. The
  run folder, `results_core/<UTC time>/`, holds the ten alignments, the
  settings, the commit and the log. No Polinton is among the shared taxa,
  so `capsid-polinto` holds the same proteins as `capsid`, and
  `pATPase-polinto` as `pATPase`.

```
python studies/ncldv-markers/build.py core --alignments 20260807T095843Z
```

Ref: guglielmini2019ncldv
