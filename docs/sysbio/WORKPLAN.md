# Work plan for the Systematic Biology manuscript

The author writes; Claude reviews on request (`REVIEWING.md`) and keeps
`STATUS.md` current. The stages below are in the recommended order. Each
stage ends with a review, and the next stage starts when the review has no
open "must fix" finding.

## Stage 0: decisions before writing

These decisions shape every later stage. Record each answer here with its
date.

1. **Article type.** Options:
   - Regular article on the method: the likelihood landscape mapped by a
     quality-diversity (MAP-Elites) survey on a chart fixed by three anchor
     trees, with applications to real data. No length or figure limit, so the
     theory, the quartet metric and the stopping rule fit.
   - Software for Systematics and Evolution: Hifuku and the browser page.
     3,000-4,000 words and at most 4 figures or tables; the theory would be
     cited, not presented. Needs a 2-year support commitment.
   - Two papers: the method as a regular article, and later a software
     article or a Points of View piece on the quartet metric.

   Recommendation: a regular article on the method. The new contribution is
   the map, which a software article has no room to argue for. The quartet
   metric then enters the Methods as the distance that fixes the chart.
2. **Central claim.** One sentence that the whole paper supports. Every
   paragraph is reviewed against it.
3. **Scope.** What is in and what is out: the quartet metric, the
   branch-score metric, the stopping rules, multi-gene frameworks and
   ordination, the browser page, GPU performance.
4. **Data sets for the results.** Candidates in `studies/`: `ncldv-markers`,
   `ncldv-ordination`, `gtdb-archaea`, `gtdb-rnapol`, `chart-fidelity`,
   `synthetic-2d`, `schematic-toy`. Choose the smallest set that supports the
   central claim.
5. **Authors and affiliations**, and the corresponding author.
6. **Version control of the draft.** Whether `docs/sysbio/` is committed to
   the public repository while in draft. The journal allows preprints, so
   this is a choice, not a rule. The folder is already excluded from the
   documentation site.

## Stage 1: argument outline

- A paragraph that states the central claim, the gap it fills and the
  evidence.
- For each section, the claims it makes, in order, and for each claim its
  evidence: a study, a figure or a derivation.
- A list of figures and tables, with the claim each one supports. No figure
  limit applies to a regular article; the journal still returns papers that
  are longer than necessary.

The outline can live as comments in `manuscript.tex` or in a separate file
here. Review the outline before drafting prose: an argument is cheaper to
fix as an outline.

## Stage 2: the frozen revision and the results data

The results must come from one revision of the code, which becomes the
Zenodo deposit. Study regeneration is on hold until code changes settle, and
some stored survey files are in schema 15, which the current build cannot
read.

1. Choose the revision to freeze (a release tag).
2. Regenerate the surveys of the chosen data sets at that revision.
3. Re-run the notebooks and study scripts that make the paper's figures.
4. Record the revision with each figure (the `studies/` README convention).

## Stage 3: figures and tables

Draw or redraw each figure to the journal's rules (`GUIDELINES.md`):
sans-serif type, single-column or double-column width, units on axes, no box
around a plot, lines of at least 0.5 pt, legible in grayscale if printed
without color, one file per figure, and alt text. The theory-page figures
(`docs/theory/figures/`) are drawn for the web; check each one against these
rules before reusing it.

## Stage 4: Materials and Methods

Draft from `docs/theory/`, but as an argument, not as documentation: keep
what a reader needs to reproduce and judge the method, and cite the
documentation for the rest. Methods first, because it fixes the terms that
the rest of the paper uses.

## Stage 5: Results

One subsection for each claim in the outline, each with its figure or table.

## Stage 6: Introduction and Discussion

The introduction states the problem in the reader's terms, the gap and the
claim. The Discussion takes up the limits as a group, the relation to other
tree-space methods, and what the map does not show (it is a description,
not a confidence set).

## Stage 7: abstract, title, keywords, running head

Written last, from the finished text. Running head at most 50 characters;
four to eight keywords.

## Stage 8: back matter and deposits

- Funding, in the journal's form.
- Acknowledgments, with the disclosure of AI use required by the OUP policy
  (writing help, code, figures). The cover letter repeats it.
- Data in Dryad (reviewer URL), code in Zenodo (the frozen revision),
  alignments and trees in TreeBASE.
- Data Availability Statement with the links.

## Stage 9: before submission

- Ask the editorial office whether the two-column PDF of the unmodified
  template is acceptable at first submission (see the conflicts in
  `GUIDELINES.md`).
- A full review against every check, and a read of the PDF from start to
  finish.
- Bibliography fixes, made through `scripts/build_refs.sh`. A test with the
  journal style (`\nocite{*}`, 2026-12-28) found:
  - `little1961queuing`: HTML tags and a raw λ in the title (LaTeX error);
  - `shewchuk1997adaptive`, `steele2014fast`: `&amp;` in a field (LaTeX
    error);
  - `fuglede2004jensenshannon`, `w3c2026wgsl`: no year;
  - month names given as undefined macros (`July`, `Sept`, `June`): warnings
    only, the style does not print months.
- Journal abbreviations in the reference list, and full page ranges.
- The title page as a separate Word file.
- The cover letter.
- A submission bundle: the PDF now; at acceptance, the .tex, the .bib, the
  class and style files and the figures in one folder, figures beside the
  .tex file.
