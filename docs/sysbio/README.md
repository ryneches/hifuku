# Manuscript for Systematic Biology

| File | Contents |
|---|---|
| `manuscript.tex` | the manuscript, on the journal's class |
| `refs.bib` | link to `references/refs.bib`; change it only through `scripts/build_refs.sh` |
| `figures/` | figure files while drafting |
| `sysbio.cls`, `sysbio.bst` | the journal's class and bibliography style, unmodified |
| `template/` | the journal's template package, for reference |
| `GUIDELINES.md` | the journal's requirements, with the points on which its pages disagree |
| `WORKPLAN.md` | the stages of the work and the decisions they need |
| `STATUS.md` | progress, decisions taken, and the next task |
| `REVIEWING.md` | how a review is done and written |
| `reviews/` | review files, and the snapshot of the text each one read |

## Building

```
cd docs/sysbio
make          # manuscript.pdf
make words    # approximate word count of the main text
make clean
```

The build needs pdflatex and BibTeX (TeX Live). The folder is excluded from
the documentation site (`exclude_docs` in `mkdocs.yml`).
