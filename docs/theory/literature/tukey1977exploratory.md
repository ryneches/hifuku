# Review: Exploratory Data Analysis

!!! info "Citation"
    - **Tukey, J. W. (1977).** *Exploratory Data Analysis*. Addison-Wesley, Reading, MA.

!!! note "Scope of this review"
    The book has 21 chapters of techniques for work by hand.
    This review covers only the parts that bear on Hifuku: the preface,
    Section 1A, and the sections that the book's alphabetical index leads to
    under coordinates, level traces, residuals, maps of residuals, and three
    variables at once. Page numbers are the book's own. The copy read is a
    scan without a text layer, so every quotation was checked against the
    page image.

## The principle

The preface opens with the principle the book is built on, set in bold: "It is
important to understand what you CAN DO before you learn to measure how WELL
you seem to have DONE it" (p. v). The book is "about looking at data to see
what it seems to say", and "its concern is with appearance, not with
confirmation". Two aims run through it: to simplify a description, and to
describe one layer deeper, usually by looking at what a description leaves
over, the residuals. "To be able to say that we looked one layer deeper, and
found nothing, is a definite step forward" (p. v).

On pictures, the preface asks that they force their messages on the reader.
Pictures that show what we already know are "security blankets", and "the
greatest value of a picture is when it *forces* us to notice what we never
expected to see" (p. vi). Its summary list includes "regard every description
(always incomplete!) as something to be lifted off and looked under (mainly by
using residuals)".

The preface does not set exploration against confirmation. "We can no longer
get along without confirmatory data analysis. But we need not start with it"
(p. vii). And: "Today, exploratory and confirmatory can--and should--proceed
side by side" (p. vii).

Section 1A gives the same division in other terms. Exploratory data analysis
is "detective work", confirmatory analysis is "judicial or quasi-judicial in
character", and "unless the detective finds the clues, judge or jury has
nothing to consider" (pp. 1–3). A boxed statement closes the argument:
"Exploratory data analysis can never be the whole story, but nothing else can
serve as the foundation stone--as the first step" (p. 3).

## Sections the index leads to

- **Coordinates as families of level traces (Section 14A, pp. 467–470).** Any
  coordinate is described by its level traces, the lines or curves on which it
  is constant. Distances from two fixed points are coordinates too, with
  circles as level traces. Exhibit 1 draws them for distances from New York
  and Los Angeles, where two points of the United States can share both
  distances, and for distances from Sept Iles, Quebec, and Vancouver, where,
  "so long as we know we are staying in the U.S.", they cannot. Tukey
  concludes that "we can be quite free with what we use for a coordinate".
- **What a smooth summary misses (Section 9D, pp. 319–321).** Most governors'
  salaries in 1969 were multiples of 5,000 dollars. A smooth summary of
  salaries "must--because it is smooth--fail to show us this lumpiness". This
  "is an essential characteristic of any smooth schematic picture, whether we
  like it or not. We just need to know that it happens."
- **Residuals on a map (Section 5E, pp. 148–154).** After the ratio of births
  to deaths in each state is fitted against median age, the residuals are
  written on a map of the United States, where "adjacent states are clearly
  more often similar than are distant ones". A residual can carry structure in
  space that a plot against the fitted variable does not show.
- **Three variables at once (Section 9E, pp. 321–329).** One variable is sliced,
  and the other two are delineated within each slice. For triples of values,
  "500 usually gives a useful 'three-way'" (p. 327).
- **Coded residuals in a two-way plot (Section 11E, pp. 382–387).** Residuals
  are coded by a standard set of seven symbols, cut at the hinges and at one
  and two hinge-spreads beyond them, and placed on the plot of the fit.
  Anscombe (1973) credits Tukey's coded plots of two-way tables, in the
  preliminary edition of this book, for the idea of his triple scatterplot.
- **Plotting for looking (Section 5A, pp. 126–131).** Graphs are "means for
  looking at the data, not stores of quantitative information", so the
  rulings should recede and the axes carry few ticks and numbers: "There
  cannot be too much emphasis on our need to see behavior" (p. 128).
- **Postscript (Section 21C, p. 665).** "The scatter is still our best way to
  recognize the utterly unanticipated--the smooth or middle is a better way to
  recognize the more or less anticipated."

## Relevance to Hifuku

The theory overview quotes the preface to state why Hifuku draws tree space at
all, and it keeps the preface's division of labor. A Hifuku map is
exploratory. It shows where the reasonably likely trees of a gene lie and how
they are arranged, and the overview says that it is not a confidence set and
does not test which trees the data reject.

Section 14A is the nearest the book comes to Hifuku's chart. Hifuku places a
tree by its distances to three anchor trees, so its coordinates are distances
from fixed points, as in Tukey's maps. Tukey shows that two such distances can
leave two candidate points, and that a good choice of base points removes the
ambiguity within a known region. Hifuku uses three anchors and barycentric
coordinates, and reports the residual distance from the plane of the anchors.
Section 9D applies to Hifuku's interpolated surface: a smooth surface over the
elites cannot show structure finer than its support radius, so the archive's
elites are kept and can be drawn as they are. The map of residuals in
Section 5E and the coded symbols of Section 11E are the form of a map that
codes a third value at each point of two coordinates, which is the form of a
Hifuku map of log-likelihood over the chart. See the
[theory overview](../index.md).
