# ISME 2026 poster: source and figure provenance

This directory holds everything needed to build the poster as it was
presented: `isme20.tex`, the three figures in `figures/`, the university seal
and the QR code. `figures/` also holds one later version of the key map,
described below. `isme20.pdf` is the poster as built on 2026-08-16 (XeTeX,
xdvipdfmx 20220710), at commit `c201f5f`.

## Building the poster

```
cd docs/posters/isme2026
xelatex isme20.tex
```

On 2026-11-27 this build was checked against `isme20.pdf`: the eight embedded
images are identical pixel for pixel, the extracted text is identical, and the
rendered page is identical at 30 dpi.

The figures here are copies of the versions the poster embeds. They are not
links to `notebooks/figures/`, because the notebooks have since rewritten
those files with later versions.

## The figures

| File | SHA-256 | Committed at | Written by | Data read |
|---|---|---|---|---|
| `fig1_illumination.png` | `27516d486347f126…` | `070c00c` | `notebooks/illumination.py` | `illumination_demo.h5` |
| `keymap.png` | `1e22ae78392acddb…` | `070c00c` | `notebooks/ordination.py` | `ncldv_ordination.h5` |
| `fig2_ordination.png` | `d533cb2f46cf8896…` | `94432b9` | `notebooks/ordination.py` | `ncldv_ordination.h5` |

Full digests:

```
27516d486347f126254f77008630b9a847d5d71d9a3f30fb1c798e939d335884  figures/fig1_illumination.png
1e22ae78392acddb449d99cb2e50958a0bafd7f15573d703dd641edef47cb24b  figures/keymap.png
d533cb2f46cf88963df2608a8d950b575dd412ee1176b5da8a77837e08fd738a  figures/fig2_ordination.png
```

The data files were written to `notebooks/data/ncldv_markers/core/`, which git
does not track.

- `illumination_demo.h5` is one survey on the chart (capsid, tf2s, vltf3) of
  the genes capsid, rnapol1 and primase: LG model, cell 0.03, 1,000,000
  variations, seed 0, metric weight 0.5. The notebook `illumination.py` writes
  it when the file is absent.
- `ncldv_ordination.h5` is ten surveys on four charts, written by
  `scripts/survey_ncldv_ordination.py`: LG model, cell 0.02, 2,500,000
  variations, seed 0, metric weight 0.5. The script at `94432b9` is the same
  as at `fbe469a`, which made the file before the poster figures were drawn.
- Both read the ten *Nucleocytoviricota* marker alignments of Guglielmini et
  al. (2019),
  `notebooks/data/ncldv_markers/core/*.faa`.

## Regenerating the figures

The data files that the figures were drawn from no longer exist. Later builds
overwrote `illumination_demo.h5` on 2026-08-29 and `ncldv_ordination.h5` on
2026-09-07, and no copy of the earlier files is known. The files now on disk
were made by later code and will not give these figures. To regenerate the
figures, regenerate the data at the poster's commit:

1. Check out commit `94432b9` (2026-08-14, `v0.20.1-18-g94432b9`) in a separate
   worktree, and install the environment from its `env.lock`.
   `illumination.py` at this commit is the same as at `070c00c`, and the
   keymap cell of `ordination.py` is unchanged, so this one commit makes all
   three figures.
2. In that worktree, make sure that neither data file exists in
   `notebooks/data/ncldv_markers/core/`. Copy in the ten `.faa` alignments.
   Their SHA-256 digests, as recorded by the surveys of 2026-08-28 to
   2026-09-07, are:

   ```
   a357aaa0909cfb15…  capsid.faa
   d0cc126ad49aae61…  capsid-polinto.faa
   f9a13c008b2a54c8…  dnapol.faa
   977a70a0576bf720…  pATPase.faa
   2d0f203a4af73ddb…  pATPase-polinto.faa
   1b377fb3c5aa02f6…  primase.faa
   91c8d33bcc2426ed…  rnapol1.faa
   dee9242d4020dd70…  rnapol2.faa
   5d98693f46f67fe6…  tf2s.faa
   ffaf927da5288f6f…  vltf3.faa
   ```

   No record states the digests of the alignments on 2026-08-14. The files
   came from the same source, and the digests above are unchanged from
   2026-08-28 on.
3. Run `python scripts/survey_ncldv_ordination.py` to write
   `ncldv_ordination.h5`. It needs a CUDA device.
4. Run `notebooks/illumination.py`. It surveys `illumination_demo.h5` and
   writes `notebooks/figures/fig1_illumination.png`.
5. Run `notebooks/ordination.py`. It writes `notebooks/figures/keymap.png` and
   `notebooks/figures/fig2_ordination.png`.
6. Compare the SHA-256 digests of the three figures with the table above.

## A later version of the key map

`figures/poster-ncldv-tsne-map.png` is not in the poster. It is the key map as
`notebooks/ordination.py` wrote it at commit `d8bd0c2` (2026-09-05), and the
theory overview showed it from 2026-11-27 to 2026-12-01. It is kept here
because no current notebook makes it.

```
4dd0556d865978c28cfd2aead443d0de130b1fac680379cf638bf9f2c1a61b10  figures/poster-ncldv-tsne-map.png
```

To regenerate it, follow the steps above at commit `d8bd0c2` and not at
`94432b9`, and skip step 4. At `d8bd0c2`, `scripts/survey_ncldv_ordination.py`
is the same as at `6c6ba2a` (2026-08-28), the last change before that date.
The notebook writes the image to `notebooks/figures/keymap.png`. No record
gives the date of the survey that the notebook read on 2026-09-05, so a
regeneration from this commit is the closest known method, and a match of the
digest above shows that it is exact.

The surveys of 2026-08 ran on an NVIDIA GB10 (sm_121, CUDA 13). Whether a
survey at this commit gives identical elites on another device or driver is
not verified, so the figures may differ in detail. A match of the digests in
step 6 shows that the regeneration is exact.
