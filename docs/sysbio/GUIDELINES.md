# Systematic Biology: author requirements

Digest of the journal's instructions, read on 2026-12-28 from two pages:

- Manuscript Preparation Guidelines:
  https://academic.oup.com/sysbio/pages/Manuscript_Preparation_Guidelines
- General Instructions:
  https://academic.oup.com/sysbio/pages/General_Instructions

The two pages disagree on several points; see "Conflicts between the two
pages" below. The General Instructions page is the longer and more recent of
the two. Parts of it were read from an extracted summary, not verbatim, and are
marked "(unverified)". Read the pages again before submission.

## Article types

| Type | Length | Figures and tables | Notes |
|---|---|---|---|
| Research (regular) article | "Limit the manuscript to the length necessary to convey the work"; no number stated | no limit stated | Theoretical or empirical work on the principles or methods of systematics |
| Software for Systematics and Evolution | 12-14 manuscript pages or 3,000-4,000 words (General); 4 printed pages, under 12 double-spaced pages (Preparation) | at most 4 | Open source, free for non-commercial use, supported for at least 2 years after publication; benchmarks on real data; working sample data |
| Points of View | 25-30 manuscript pages or 5,000-7,000 words (General) | at most 4 | Abstract required |
| Spotlight | 25-30 pages or 5,000-7,000 words | at most 4 | Empirical system |
| Invited review, book review | by invitation | | |

A manuscript longer than necessary can be returned unreviewed.

## Structure

- Order: title, authors and abstract; text (Introduction without a heading,
  Materials and Methods, Results, Discussion, optional Conclusions); Funding;
  Acknowledgments; Data Availability Statement; References; Appendices.
- Title page: running head (at most 50 characters, capitals), title (important
  words capitalized), authors on one line with superscript numbers, addresses in
  italics, corresponding author with name, address, telephone and email. The
  Preparation page asks for the title page as a separate Word file when the
  manuscript is in LaTeX, because the template has none; the same block also
  appears in the manuscript.
- Abstract: concise, most interesting findings, avoid abbreviations and
  citations. No word limit stated. Four to eight keywords after it.
- Headings: level 1 in capitals and small capitals; level 2 capitalized,
  italic; level 3 indented, italic, first word capitalized, ends with a period
  and an em dash and runs into the text (`\subsubsection{Heading.---}` in the
  template). The em dash here is the journal's typography, not prose.
- Paragraphs have at least two sentences. No footnotes except in tables.
- Funding: "This work was supported by ..."; full agency names separated by
  semicolons; grant numbers in parentheses; "to [initials]" for a personal
  grant.
- Data Availability Statement: required; one or two sentences with an active
  link.
- Conflict of interest: declared in the submission form; a statement in the
  manuscript is optional.

## Formatting

- Continuous line numbers and consecutive page numbers (the class turns on
  line numbers).
- 12-point common font, about 1-inch margins, ragged right, no hyphenation at
  line ends.
- Double spacing; see conflicts.
- Scientific names in full at first mention; genus and species in italics; "et
  al." not italic. Ma for an age, Myr for a duration.
- English per the CSE Manual (7th ed.). Inclusive language per C4DISC and APA
  guidance.
- Equations: not addressed. The template manual asks for amsmath markup and no
  manual spacing.

## Citations and references

- In text: Jones (1970); (Jones 1970); (Jones 1970; Smith 1976, 1978), in
  chronological order. `\cite` gives the first form and `\citep` the second.
- Reference list: every author named (no "et al."), no dash for a repeated
  author, full page ranges, journal names abbreviated (ANSI, BIOSIS). Every
  cited work is listed and every listed work cited.
- Preprints (bioRxiv and similar) may be cited. "In press" needs a year and a
  source. Unpublished material needs the editor's permission.
- Datasets: Force 11 principles; author, year, title, repository, identifier;
  the entry starts with "[dataset]".

## Figures and tables

- Embedded after first mention, numbered in order of mention. "Figure 1" in a
  sentence, "(Fig. 1a)" in parentheses. Panel labels "a)" at the upper left.
- Define every acronym and symbol in the first figure caption and the first
  table caption that uses it, even if the text defines it.
- Sans-serif type (Helvetica, Arial), as large as possible; every axis labeled
  with units; no box around a graph; lines about 1 pt, at least 0.5 pt;
  single-column or double-column width.
- Resolution: vector preferred; bitmaps 600 ppi, 300 ppi accepted in some
  cases. Final files: TIFF, EPS or JPG, figure number in the file name
  (General); the Preparation page also lists PDF.
- Color online is free. Color in print costs $600 per figure. A figure printed
  in grayscale must read in grayscale, and its caption must not name colors.
- Alt text for every figure in the main article, under the caption, prefixed
  "Alt text:" (unverified). The template has `\alttext{}` for this.
- Tables: a one-sentence title above the table; units given; only horizontal
  rules; notes marked with superscript lowercase letters.
- Template rules: one image file per figure (no subfigures); image files beside
  the .tex file, not in a subfolder.

## Data, code and software

- All datasets in Dryad (free for the journal's authors); all scripts and code
  in Zenodo. Reviewers get the Dryad reviewer URL; the DOI replaces it at
  acceptance. README files explain the deposit.
- Alignments, input files and trees in TreeBASE (both pages ask for this).
  Sequence data in GenBank or EMBL, with accession numbers.
- Phylogenetic data in a standard format (nexus, per the Preparation page).
- Software papers: a working link at submission; open repository such as
  GitHub.

## Policies

- AI use must be disclosed under the OUP policy, in the cover letter and in
  the Methods or Acknowledgments. AI tools cannot be authors. The policy covers
  writing, images, code, data processing and translation:
  https://academic.oup.com/pages/for-authors/journals/preparing-and-submitting-your-manuscript/ai-principles-for-oxford-journals/policy-on-ai-use-and-disclosure-for-oxford-journals-authors
- Preprints allowed; after publication, update the preprint with the
  citation and DOI.
- Open access optional (CC BY or CC BY-NC); fee about $1,800 (Preparation
  page). Page charges $50 per page, waived for members of the Society of
  Systematic Biologists.
- Submission through ScholarOne: https://mc.manuscriptcentral.com/systbiol
- First submission: Word or PDF. A LaTeX manuscript is submitted as a PDF; the
  LaTeX files (.tex, .bib, .cls, .bst, figures) and a PDF are requested at
  acceptance.
- Revisions answer each comment in the "Response to Decision Letter" field and
  in an uploaded file, in the reviewers' order.
- Proofs are returned within 2 business days.

## Conflicts between the two pages

| Point | Manuscript Preparation | General Instructions |
|---|---|---|
| Line spacing | double; "1.5 spacing is not acceptable" | double; 1.5 "also acceptable" |
| Software article length | 4 printed pages | 12-14 manuscript pages or 3,000-4,000 words |
| Reference list title | Literature Cited | References |
| Figure captions | on a separate page after the references | in the text, not in the image file |
| Data statement | "Supplementary Material" with a Dryad link | Data Availability Statement |
| Software repository | SourceForge or Google Code | GitHub and similar |

The template (version 1.1) also conflicts with both pages: it sets the text
in two columns, single spaced, which its manual calls a layout "optimized for
peer review". Ask the editorial office whether a PDF from the unmodified
template is acceptable at first submission, or whether it must be double
spaced in one column.

## Template package

`template/` holds the journal's package as downloaded on 2026-12-28 from the
General Instructions page ("LaTeX files for authors", sysbio-latex-template.zip,
version 1.1, October 2024): `sample.tex`, `sample.pdf`, `user-manual.pdf` and
the sample `references.bib`. `sysbio.cls` and `sysbio.bst` beside the
manuscript are unmodified copies:

```
8280520db75aa2dd6f93bcc7562d86ef6fcf12e948567621e938a32df0056c89  sysbio.cls
f41ca8e86ceef73d346450a6f783c250fa4dad2a7f7b945650e418b51b284e54  sysbio.bst
```

The Preparation page links an older package (systematic-biology.zip, class
dated 2018) and separate packages for Points of View and Software articles;
the 2024 package covers all three types through class options (`POV`, `SSE`).
Template support: LaTeXSupport@straive.com.
