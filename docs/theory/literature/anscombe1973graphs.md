# Review: Graphs in Statistical Analysis

!!! info "Citation"
    - **Anscombe, F. J. (1973).** Graphs in statistical analysis. *The American Statistician*, **27**(1), 17–21.
    - [:material-lock: DOI](https://doi.org/10.1080/00031305.1973.10478966)

## Abstract

> Graphs are essential to good statistical analysis. Ordinary scatterplots and
> "triple" scatterplots are discussed in relation to regression analysis.

---

The paper is a short argument that statistical analysis needs graphs as much as
calculations, made through regression. It is best known for four small data
sets that give one regression summary and look nothing alike.

## The argument

Section 1 names three notions that "few of us escape being indoctrinated with":
that "numerical calculations are exact, but graphs are rough"; that "for any
particular kind of statistical data there is just one set of calculations
constituting a correct statistical analysis"; and that "performing intricate
calculations is virtuous, whereas actually looking at the data is cheating"
(p. 17). Against them: "A computer should make *both* calculations *and*
graphs. Both sorts of output should be studied; each will contribute to
understanding." Most calculations rest on assumptions about the data, and
graphs show whether those assumptions hold and, if not, in what way they fail.

Section 2 lists what a scatterplot can show before any regression: a line, a
smooth curve, no relation, or a line with a few points far from it. It
recommends plotting the residuals against the fitted values, on the same scale,
and lists what to look for there: outliers, curvature, variability that changes
with the fitted value, and skew. It also notes that an observation with an
outlying predictor value can determine the fitted relation, even when all the
residuals look well behaved (p. 18).

## The four data sets

Section 3 gives four fictitious data sets of eleven points each (p. 19). Each
gives the same output from a standard regression program: the same means of
x and y (9.0 and 7.5), the same fitted line, y = 3 + 0.5x, the same sums of
squares, the same standard error of the slope, 0.118, and the same multiple
correlation, R² = 0.667. Their scatterplots differ entirely. The first is what
the summary suggests. The second is a smooth curve with little scatter. In the
third, all points but one lie on a different straight line, and the one point
is far from it. In the fourth, all the information about the slope comes from
one observation: "if that observation were deleted the slope could not be
estimated". The paper concludes that the regression calculation "ought to be
accompanied by a warning that one observation has played a critical role".

A real example follows: a regression of per-capita school expenditure in the
fifty states and the District of Columbia, in which Alaska's predictor values
lie far from the others and contribute heavily to the fit. The paper does not
drop Alaska. It recommends reporting the relation with every state included and
stating what changes when Alaska is left out (p. 20).

## Triple scatterplots

With two predictors, the paper proposes the *triple scatterplot*: a scatterplot
of two variables in which each point is marked by a symbol that indicates the
value of the third, by a digit, a letter, or symbols "whose physical appearance
(size and blackness) indicates magnitude" (p. 20). It credits the idea to
Tukey's treatment of two-way tables. With many predictors, "the likelihood that
we fool ourselves by *only* carrying out ordinary regression calculations is
much greater" (p. 21).

## Relevance to Hifuku

The theory overview uses the four data sets to make the case for looking at
tree space: a support value, like a regression summary, measures something real
and can still hide the structure of the data, as one regression summary hides
four different scatterplots.

The triple scatterplot is the form of Hifuku's map. The two coordinates are a
tree's position on the chart, and the third variable, the log-likelihood of the
best tree in each niche, is coded by color. The paper's warning about one
influential observation also has a counterpart: a map is drawn from one elite
per niche, and a single elite far from the chart plane, or far below the best
tree, can draw the eye or shape a smoothed surface out of proportion. Hifuku
reports the out-of-plane residual of every elite and keeps the elites
themselves, so that a reader can check what a feature of the map rests on. See
the [theory overview](../index.md).
