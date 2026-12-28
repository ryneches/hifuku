# Review procedure for the manuscript

Russell writes the manuscript. Claude reviews it on request and does not
edit `manuscript.tex`. A review points out weaknesses, proposes clearer or
shorter wording, records progress in `STATUS.md`, and recommends the next
task. Any rewritten wording is a proposal for the author to take, change or
reject.

## Starting a review

Ask for a review in a Claude Code session in this repository, for example
"review the Methods" or "review everything since the last review". The
project skill `sysbio-review` (in `.claude/skills/`) loads this procedure.
Without a named scope, the review covers what changed since the last review.

## Steps of a review

1. Read `STATUS.md`, `WORKPLAN.md` and the most recent file in `reviews/`.
   Note which findings were open.
2. Find what changed: compare `manuscript.tex` with the snapshot that the last
   review saved in `reviews/snapshots/`. Also note the git commit and whether
   the file has uncommitted changes.
3. Build with `make`. Record LaTeX errors, undefined citations and undefined
   references.
4. Read the text in scope against the checks below.
5. Mark each finding of the last review as resolved, open or withdrawn, with a
   short reason.
6. Write the review to `reviews/YYYY-MM-DD-<scope>.md` in the format below,
   and copy `manuscript.tex` to `reviews/snapshots/YYYY-MM-DD-<scope>.tex`.
7. Update `STATUS.md`: the state of each section, the count of open findings
   and the recommended next task.
8. In the session, give the three most important findings and the next task.
   The review file holds the rest.

## Checks

Each finding names one check.

1. **Thesis.** Each paragraph does a job for the paper's central claim (see
   `WORKPLAN.md`). Name the job of each paragraph: motivation, gap,
   definition, mechanism or claim, limits, or reference. A paragraph with no
   job, or with two, is a finding.
2. **Point first.** The first sentence of a paragraph states its point. Read
   only the first sentences of a section: the argument should survive.
3. **Compactness.** Restatements, roadmaps, and sentences that do no job.
   Propose the cut or the shorter wording, quoting the original.
4. **Claims and evidence.** Every number traces to a study, a figure or a
   derivation in this repository, at a stated revision. A claim that the
   results do not support, or that goes further than the theory pages and
   derivations, is a finding. A measured number never appears in a
   derivation, and a derivation never cites a measurement as confirmation.
5. **Citations.** Every cited key exists in `refs.bib`. When a claim needs a
   source, the review names the paper with a guessed DOI marked as a guess,
   and the author adds it through `scripts/build_refs.sh`. The review never
   adds a key or edits a bibliography file.
6. **Reader.** The reader is a systematist or evolutionary biologist, not a
   computer scientist. A term is defined before use. A stretch of more than a
   page with no connection to the reader's field (for example incomplete
   lineage sorting, bootstrap support, a principal component plot) is a
   finding. Ideas from other fields enter only where they help that reader
   follow the argument.
7. **Journal rules.** The rules in `GUIDELINES.md`: headings, citation forms,
   "Fig. 1a", symbols defined in the first caption, units on axes, paragraphs
   of at least two sentences, no footnotes, keywords, running head length,
   back-matter order, the AI disclosure.
8. **Project style.** American spelling. No em dashes in prose. No buzzwords,
   and no metaphor that is not standard in phylogenetics or numerical
   methods. Headings name their subject and ask no question. Taxon names
   without a claim about which is preferred. No "post-hoc".

## Format of a review file

```
# Review: <scope>, <date>

Revision: <commit>, <clean | uncommitted changes>
Build: <ok | errors>; undefined citations: <keys or none>
Previous review: <file>

## Findings of the previous review
- P1 <resolved | open | withdrawn>: <reason>

## Findings
### F1 <must fix | should fix | consider> - <check> - <location>
> <quoted text>

<the problem, in one or two sentences>

Proposal: <wording or action>

## Next task
<one task, and the reason it comes next>
```

A location is a section and the first words of the paragraph, plus the line
number in the built PDF. Line numbers alone shift between drafts.

Severity:

- **must fix**: an error of fact, a claim without support, a broken journal
  rule, or a gap in the argument.
- **should fix**: unclear or longer than it needs to be; a reader is likely to
  stumble.
- **consider**: a choice of wording or order that the author may prefer
  either way.

A review reports at most about fifteen findings, ranked by severity. When
there are more, it reports the most serious and says how many it left out.
