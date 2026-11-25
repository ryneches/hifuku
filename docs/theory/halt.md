# The QD-score halt

A survey must stop when its archive is settled enough to report. It must also
tell the user what more effort would buy when its budget ends first. Hifuku
decides both from one quantity, the growth of the archive's QD-score. This page
gives the rule, the reason for each of its parts, and the sources it rests on.
The [theory overview](index.md#22-the-halt) states the rule in brief.

## 1. The QD-score of a survey

Pugh, Soros and Stanley (2016) measure a quality-diversity run by its
**QD-score**, the sum over all niches of the best performance found in each.
An empty niche contributes zero. In their account, all parts of the behavior
space are equally important, so each niche enters the sum with the same weight.
The sum rewards both kinds of progress: a new niche adds its term, and a better
elite raises the term of its niche.

The sum has a meaning only when zero is a value that no filled niche falls
below. A log-likelihood is negative and has no natural zero, so Hifuku measures
each elite above an offset. The offset is the lowest elite log-likelihood that
the survey has held up to the checkpoint. At every checkpoint the driver
records three numbers from the exact elites of the archive:

- $S$, the sum of all elite log-likelihoods, summed with `math.fsum`, so that
  the value does not depend on the order of the elites or on the engine;
- $N$, the number of elites;
- $m$, the lowest elite log-likelihood of this checkpoint and of every earlier
  checkpoint, a running minimum.

The QD-score of checkpoint $j$, read with the offset of a later checkpoint
$i \geq j$, is

$$
Q_j = S_j - N_j\, m_i .
$$

Because $m_i$ is a running minimum, it is at or below every elite of checkpoint
$j$, so every term of the sum is zero or more. Two checkpoints are always
compared with one offset, the offset of the later one. The whole archive
counts, including elites that are now below the log-likelihood gate floor.

## 2. The growth exponent

Let a checkpoint be at $v$ variations. Its **half checkpoint** $h$ is the
strictly earlier checkpoint whose variation count $v_h$ is nearest $v/2$. The
**growth exponent** at the checkpoint is

$$
\beta(v) = \frac{\log_2 \left( Q_v / Q_h \right)}{\log_2 \left( v / v_h \right)} .
$$

It is the exponent of the power law $Q \propto v^{\beta}$ through the two
checkpoints, so that $Q_v / Q_h = (v / v_h)^{\beta}$. A doubling of effort
multiplies the QD-score by $2^{\beta}$. The exponent is undecided when no
earlier checkpoint exists, when $v_h$ is zero, or when $Q_h$ or $Q_v$ is not
positive.

The growth exponent is a finite-difference form of the elasticity
$d \ln Q / d \ln v$. Soberón and Llorente (1993) propose a related halt for a
species list $S(t)$: stop when the per-capita rate of increase
$dS / (S\, dt)$ falls below a threshold $k$. Their $k$ has units of inverse
time, so its value depends on the unit of effort. The elasticity has no unit.
A change of the unit of effort, for example from variations to passes,
multiplies $v$ and $v_h$ by one factor and does not change $\beta$. A change
of the scale of $Q$ also leaves $\beta$ unchanged. Thus one threshold has the
same meaning for every gene, cell size and gate margin.

## 3. A rate, not a predicted end point

A halt rule can test a rate, or it can predict the end point of the curve and
stop when the survey is near it. Hifuku tests a rate, for three reasons from
the literature on discovery curves.

1. Dalal and Mallows (1988) write that, from a cumulative discovery record,
   "estimation of the tail of a distribution with a reasonable degree of
   precision is not possible". Their optimal stopping rule for software testing
   is therefore stated in the rate of new finds, and it does not need the total.
2. Soberón and Llorente (1993) fit three accumulation functions to four field
   data sets. The three fit almost equally well in the observed range, but they
   extrapolate to very different totals. The data alone cannot choose among
   them.
3. Colwell and Coddington (1994) find that "the most useful information, in
   practical terms, is often likely to be a prediction of the increase in
   richness expected for a given level of additional sampling effort", and not
   the total.

!!! figure "Fitted functions do not predict the end of a survey"

    ![The predicted over the observed QD-score at the end of the record, for each accumulation function fitted up to the halt](figures/halt-predictive-check.png){ loading=lazy }

    Each of the three accumulation functions of Section 6 is fitted to the
    QD-scores of one NCLDV survey up to its halt, and compared with the
    QD-score that the survey reached at the end of its record. A ratio above 1
    is an over-prediction. (a) Fitted at the halt for $\tau = 0.25$. (b) Fitted
    at the halt for $\tau = 0.1$, closer to the end of the record. The two
    saturating functions under-predict and the logarithmic function
    over-predicts: the three fit the same data and disagree when they
    extrapolate.

    [:material-file-pdf-box: PDF](figures/halt-predictive-check.pdf) · [:material-notebook-outline: `notebooks/halt_rule.py`](https://github.com/ryneches/hifuku/blob/main/notebooks/halt_rule.py)

The growth exponent is such a prediction: it gives the gain from one more
doubling of effort. It does not estimate a plateau, and the rule does not need
a plateau to exist. The logarithmic accumulation function has no asymptote,
but its growth exponent still falls to zero (Section 6).

## 4. The rule

At a checkpoint at $v$ variations, with the offset $m(v)$ of that checkpoint,
the survey halts when all three conditions hold:

1. $\beta(v) \leq \tau$, where $\tau$ is the parameter `qd_tau`;
2. $\beta(v_h) \leq \tau$, where $v_h$ is the half checkpoint of $v$, with
   both QD-scores of that reading taken under the same offset $m(v)$;
3. $v \geq 2^{g}\, v_1$, where $v_1$ is the variation count of the first
   checkpoint after zero and $g$ is `HALT_QD_GUARD_DOUBLINGS`.

The second condition makes the low reading persist across two consecutive
doublings. The growth of a QD-score can stall for one doubling and then
resume: a single reading at or below $\tau$ does not show that growth has
slowed, and a rule that halted on one would halt on a stall. When the growth
exponent falls smoothly, the second condition delays the halt by one doubling.

!!! figure "The rule on 60 surveys of four NCLDV core genes"

    ![The QD-score and its growth exponent at every checkpoint of the NCLDV surveys, one row per gene](figures/halt-qd-growth.png){ loading=lazy }

    The QD-score $Q$ (left) and its growth exponent $\beta$ (right) at every
    checkpoint, one row per gene and one line per survey, colored by the share
    of topological moves. Both axes of $Q$ are logarithmic, so the slope of a
    curve is $\beta$. The surveys ran with $\tau = 0.1$. Circles mark their
    halts, and crosses mark surveys that reached the budget cap first. Open
    diamonds mark the checkpoint at which $\tau = 0.25$ would have halted the
    same survey. $\beta$ is drawn from the guard on. Faint lines are segments
    that each survey ran past its stop with the halt turned off. Data:
    `datasets/move-mix/explore-20261124T041851Z`.

    [:material-file-pdf-box: PDF](figures/halt-qd-growth.pdf) · [:material-notebook-outline: `notebooks/halt_rule.py`](https://github.com/ryneches/hifuku/blob/main/notebooks/halt_rule.py)

The driver tests the rule at every checkpoint, so a survey can halt at any
checkpoint and not only at a doubling. An undecided growth exponent, at $v$ or
at $v_h$, does not halt. The rule is also undecided while the archive holds no
elite. The rule is active when `converge` is set and `force_full_run` is not.

A survey that resumes a record continues its QD-score rows, and $v_1$ is the
first checkpoint of the first run of the illumination.

The default $\tau$ is `HALT_QD_TAU` $= 0.25$. At this value a survey halts when
a doubling of effort adds $2^{0.25} - 1 \approx 19\%$ or less to its
QD-score. The value is a choice of precision. A smaller $\tau$ gives a more
settled archive at the cost of more variations. The parameter must lie between
0 and 1, exclusive. Each of the three accumulation functions of Section 6 has a
growth exponent that falls from 1 toward 0, so $\beta = \tau$ has exactly one
solution for each of them in that interval.

!!! figure "The cost of a smaller τ"

    ![Variations, niche share and later gain at the halt, for six values of tau](figures/halt-tau-sweep.png){ loading=lazy }

    The halt of each NCLDV survey at six values of $\tau$, found exactly from
    its recorded QD-scores. Left: the variations at the halt. Middle: the
    niches filled at the halt, as a share of the niches in the survey's final
    archive. Right: the best log-likelihood that the survey gained after the
    halt. A smaller $\tau$ costs more variations and leaves less to gain. Open
    points are surveys that did not reach the halt within their record.

    [:material-file-pdf-box: PDF](figures/halt-tau-sweep.pdf) · [:material-notebook-outline: `notebooks/halt_rule.py`](https://github.com/ryneches/hifuku/blob/main/notebooks/halt_rule.py)

## 5. The guard

The second condition is the guard. The default $g = 2$, so the rule judges no
checkpoint in the first two doublings of a run. The first judged checkpoint is
at four times the variations of the first checkpoint, and its half checkpoint
is near two times.

The growth exponent is an estimate from two checkpoints. A stopping rule that
reads an estimate from the data can stop on a chance low value early in the
run, when few checkpoints exist. Every stopping rule in the sequential
literature has a guard against this. Chow and Robbins (1965) add a term
$n^{-1}$ to the variance estimate of their fixed-width rule. Thus the estimate
cannot be zero at a small sample size. Their Remark 2 allows a fixed minimum
sample size in its place. Dalal and Mallows (1988) "require a minimal time on
test" so that their rule cannot stop before its asymptotic form holds. The
guard of the QD-score rule is a minimum run of the same kind. It is stated in
doublings of effort, so it has no unit.

The automatic checkpoint cadence keeps room for the guard. Under the QD-score
rule, the driver caps the cadence at `n_iters` divided by
`HALT_QD_MIN_CHECKPOINTS` $= 8$. The budget then holds the guard and several
checkpoints after it. A budget with too few checkpoints to pass the guard gives
a `RuntimeWarning` before the survey starts.

## 6. When the budget ends first

A survey whose budget ends before the rule halts stops with
`converged = False`. The driver then issues a `RuntimeWarning`. The warning
gives $\beta$ at the last checkpoint, $\tau$, the variations spent, and three
projections of the total variations at which the survey would halt.

Each projection comes from one of the three accumulation functions of Soberón
and Llorente (1993). Colwell and Coddington (1994) discuss the first two for
species accumulation curves as well. The driver fits each function to the
survey's own history of $(v, Q)$, with the offset of the last checkpoint, by
least squares on $\ln Q$ (`scipy.optimize.curve_fit`). The fit uses only
checkpoints with $v > 0$ and $Q > 0$, and it needs at least three of them. Of
these, it uses the checkpoints at or past the guard. When fewer than three
are past the guard, it uses all of them. The growth exponent of each function,
and the variations at which it equals $\tau$, are:

| Model | $Q(v)$ | $\beta(v)$ | Variations at $\beta = \tau$ |
| - | - | - | - |
| negative exponential | $a\,(1 - e^{-bv})$ | $x / (e^{x} - 1)$, $x = bv$ | solve $x/(e^{x} - 1) = \tau$; then $v = x/b$ |
| Clench (Michaelis-Menten) | $a v / (1 + bv)$ | $1 / (1 + bv)$ | $v = (1/\tau - 1)/b$ |
| logarithmic | $\ln(1 + zav) / z$ | $u / \left((1 + u) \ln(1 + u)\right)$, $u = zav$ | solve for $u$; then $v = u/(za)$ |

The growth exponent of each function falls monotonically
(`docs/theory/algebra/soberon1993accumulation-growth-exponent.py`). Once
$\beta(v) \leq \tau$, the reading one doubling on is at or below $\tau$ as well,
so the rule of Section 4 halts one doubling after $\beta$ reaches $\tau$. The
projected total of each model is therefore twice the variations in the table.

A model whose fit fails, or whose fitted parameters are not finite and
positive, is left out. A fitted model can put $\beta = \tau$ at or below the
variations spent while the measured $\beta$ is still above $\tau$, or project a
halt within the variations spent. Such a model does not describe the growth of
this survey. The warning names it in a separate clause and gives no total for
it. When no model gives a total above the variations spent, the warning says
that no fitted model can project the cost.

The warning prints each count to two significant figures. It rounds the count
first and then selects the unit. A count of $10^{12}$ or more is in scientific
notation. An example of the text, with example numbers:

> The QD-score is still growing (beta = 0.41 per doubling at 4.2 million
> variations); the landscape has not settled to tau = 0.25. Projected total
> variations to the halt: about 17 million (negative exponential), about
> 34 million (Clench (Michaelis-Menten)), about 260 million (logarithmic). The
> models disagree by design; read them as a range, not an estimate.

The three projections are a range and not an estimate. Soberón and Llorente
show that such functions fit an observed range equally well and disagree when
extrapolated. Their birth-process derivation also does not carry over to a
QD-score, which grows when filled niches improve as well as when new niches
fill. The functions serve here as empirical curves of three shapes, and the
shapes differ in their tails. The negative exponential approaches its
asymptote exponentially, the Clench function approaches its asymptote as
$1/v$, and the logarithmic function has no asymptote.

The projections answer one question: whether the task is feasible at these
parameters. They are not results of the survey.

The projections were tested on the NCLDV surveys at $\tau = 0.25$. Each
survey was cut short at budgets below its halt, and the projections of the
warning at each budget were compared with the actual halt. On these surveys:

- The logarithmic projection was within a factor of 10 of the halt for 90% or
  more of the budgets from about 50 variations per filled niche. It erred
  slightly high from about 1/64 of the halt on.
- The Clench and negative-exponential projections erred low at almost every
  stage. They reached the same reliability only from about 400 and about 800
  variations per filled niche.

Thus the halt usually lies between the two saturating projections and the
logarithmic one. A budget taken from the logarithmic projection usually
reaches the halt, and the other two projections are lower bounds. These
thresholds are measurements on one set of surveys, made in
`notebooks/halt_rule.py`, and not properties of the rule.

!!! figure "How far the projections can be trusted"

    ![The projected over the actual halt, against the budget as a fraction of the actual halt, for each accumulation function](figures/halt-warning-estimates.png){ loading=lazy }

    The projected halt over the actual halt, against the budget as a fraction
    of the actual halt, one line per NCLDV survey and function, at
    $\tau = 0.25$. The gray band is a factor of 10 on either side of the actual
    halt. Above the line at 1 a projection is pessimistic: it asks for more
    variations than the halt needed. Below the line it is optimistic, and a
    budget taken from it stops short of the halt. The dashed line is a naive
    guess of twice the budget. Faint points are projections that the warning
    does not show.

    [:material-file-pdf-box: PDF](figures/halt-warning-estimates.pdf) · [:material-notebook-outline: `notebooks/halt_rule.py`](https://github.com/ryneches/hifuku/blob/main/notebooks/halt_rule.py)

## 7. Restarts and the record

The rows $(S, N, m)$ of every checkpoint form an array of the survey record.
The state digest seals the array, and a replay compares it. A resumed survey
continues the array of the record it resumes, so it decides its halt from the
same rows as an unbroken survey. The growth exponent is derived
from the rows and is not stored. `hifuku.analysis.qd_history` reads the
QD-score and the growth exponent of a survey from a file.

## 8. The rate rule

The parameter `halt_rule` selects the rule. `"qd_score"` is the default.
`"rate"` selects the rate rule, which tests two trailing-window rates over
`rate_window` checkpoints:

- the **coverage rate**, the new niches per checkpoint as a fraction of the
  filled count;
- the **precision rate**, the mean elite gain per niche per checkpoint as a
  fraction of the elite log-likelihood range.

The survey halts when the coverage rate is at or below `rate_coverage_eps` and
the precision rate is at or below `rate_precision_eps`. The two rates follow
the coverage and precision measures of Mouret and Clune (2015). A parameter of
the rule not in use must keep its default value, or the parameters are refused
at validation.

!!! figure "The rate rule and the QD-score rule on the same surveys"

    ![The rate-rule halt against the QD-score halt, and the niche share at each halt](figures/halt-rate-rule.png){ loading=lazy }

    (a) The variations at which the rate rule, at its default thresholds, would
    have halted each NCLDV survey, against the QD-score halt at $\tau = 0.25$
    (open) and $\tau = 0.1$ (filled). Every checkpoint records both rates, so
    both halts are found from the record. (b) The niches filled at each halt,
    as a share of the final archive. The rate rule halts most surveys within a
    narrow range of variations whatever the gene, and leaves more of the
    archive unfilled than either value of $\tau$.

    [:material-file-pdf-box: PDF](figures/halt-rate-rule.pdf) · [:material-notebook-outline: `notebooks/halt_rule.py`](https://github.com/ryneches/hifuku/blob/main/notebooks/halt_rule.py)

!!! info "Sources"
    - Pugh, J. K., Soros, L. B., & Stanley, K. O. (2016). Quality diversity: A new frontier for evolutionary computation. *Frontiers in Robotics and AI*, **3**, 40. Section 1 (all parts of the behavior space equally important); the QD-score.
    - [:material-lock-open-variant: DOI](https://doi.org/10.3389/frobt.2016.00040)
    - Soberón M., J., & Llorente B., J. (1993). The use of species accumulation functions for the prediction of species richness. *Conservation Biology*, **7**(3), 480-488. Table 1 (the three functions); the halt on the per-capita rate $dS/(S\,dt)$.
    - [:material-lock-open-variant: DOI](https://doi.org/10.1046/j.1523-1739.1993.07030480.x)
    - Colwell, R. K., & Coddington, J. A. (1994). Estimating terrestrial biodiversity through extrapolation. *Philosophical Transactions of the Royal Society of London B*, **345**, 101-118. Section 4 (extrapolation of accumulation curves).
    - [:material-lock-open-variant: DOI](https://doi.org/10.1098/rstb.1994.0091)
    - Dalal, S. R., & Mallows, C. L. (1988). When should one stop testing software? *Journal of the American Statistical Association*, **83**(403), 872-879. The introduction (the tail cannot be estimated); the minimal time on test.
    - [:material-lock: DOI](https://doi.org/10.1080/01621459.1988.10478676)
    - Chow, Y. S., & Robbins, H. (1965). On the asymptotic theory of fixed-width sequential confidence intervals for the mean. *The Annals of Mathematical Statistics*, **36**(2), 457-462. Equation (2) (the added term); Remark 2 (a fixed minimum sample size).
    - [:material-lock-open-variant: DOI](https://doi.org/10.1214/aoms/1177700156)
    - Mouret, J.-B., & Clune, J. (2015). Illuminating search spaces by mapping elites. *arXiv:1504.04909*. Section 5 (precision, coverage).
    - [:material-lock-open-variant: DOI](https://doi.org/10.48550/arXiv.1504.04909)
    - [:material-note-text-outline: Pugh et al. 2016](literature/pugh2016quality.md) · [:material-note-text-outline: Soberón & Llorente 1993](literature/soberon1993accumulation.md) · [:material-note-text-outline: Colwell & Coddington 1994](literature/colwell1994extrapolation.md) · [:material-note-text-outline: Dalal & Mallows 1988](literature/dalal1988testing.md) · [:material-note-text-outline: Chow & Robbins 1965](literature/chow1965asymptotic.md) · [:material-note-text-outline: Mouret & Clune 2015](literature/mouret2015mapelites.md)
    - The growth exponent of each accumulation function, its fall from 1 toward 0, and the Clench projection in closed form are verified in `docs/theory/algebra/soberon1993accumulation-growth-exponent.py`.
    - [:material-code-tags: `hifuku.halt`][hifuku.halt] · [:material-code-tags: `qd_halts`][hifuku.halt.qd_halts] · [:material-code-tags: `budget_message`][hifuku.halt.budget_message] · [:material-code-tags: `run_survey`][hifuku.driver.run_survey] · [:material-code-tags: `qd_history`][hifuku.analysis.qd_history]
