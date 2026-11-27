# Review: The Use of Species Accumulation Functions for the Prediction of Species Richness

!!! info "Citation"
    - **Soberón M., J. & Llorente B., J. (1993).** The use of species accumulation functions for the prediction of species richness. *Conservation Biology* 7(3):480–488.
    - [:material-lock-open-variant: DOI](https://doi.org/10.1046/j.1523-1739.1993.07030480.x)

## Abstract

> We develop a stochastic theory of the accumulation of new species in
> faunistic or floristic inventories. Differential equations for the expected
> list size and its variance as a function of the time spent collecting are
> presented and solved for particular cases. These particular cases correspond
> to different models of how the probability of adding a new species changes
> with time, the size of the list, the complexity of the area sampled, and
> other parameters. Examples using field data from butterflies and mammals are
> discussed, and it is argued that the equations relating sampling effort with
> size of the list may be useful for conservation purposes because they should
> lend formality to comparisons among lists and because they may have
> predictive power by extrapolating the asymptotic size of the lists. The
> suitability of different models to a variety of field situations is also
> discussed.

---

A species list grows as collecting continues, ever more slowly, toward a
ceiling. The authors give that growth a stochastic foundation and derive from
it the accumulation functions in use, so that the choice among them becomes a
choice among stated assumptions.

## The model

The list is a pure birth process. In a short interval $\Delta t$, a list of
$j$ species gains one species with probability $\lambda(j,t)\,\Delta t$, the
*collecting function*, and otherwise stays the same. From the forward
equations of the process, the expected list size $S(t)$ and its variance
follow from two moment equations, and each assumption about $\lambda$ gives
one accumulation function. Three cases are solved (their Table 1).

1. **Linear dependence on list size**, $\lambda = a - bj$: the chance of a new
   species falls in proportion to the list. Then
   $S(t) = (a/b)(1 - e^{-bt})$, the negative exponential, with asymptote
   $a/b$ and variance $S(t)\,e^{-bt}$.
2. **Exponential dependence**, $\lambda = a e^{-bj}$, with Poisson-distributed
   list sizes: the chance of a new species falls but never reaches zero. Then
   $S(t) = (1/z)\ln(1 + zat)$, the logarithmic function, which has no
   asymptote.
3. **Clench's equation**, $S(t) = at/(1 + bt)$, the Michaelis–Menten form,
   with asymptote $a/b$. Its collecting function grows with the time already
   spent, which the authors read as the collector gaining experience.

For the negative exponential, the paper gives two planning quantities: the
time to reach a share $q$ of the asymptote, $t_q = -\ln(1-q)/b$, and the time
until the per-capita rate of increase $dS/(S\,dt)$ falls below a threshold
$k$, $t_k = \ln(1 + b/k)/b$. Because the asymptote is reached only in infinite
time, the authors suggest the second as the more useful question.

## Equal fits that extrapolate to different totals

The three functions are fitted by nonlinear least squares to four field data
sets: butterflies at Pakitza (Peru) and in the Sierra de Atoyac (Mexico), bats
at Chajul (Mexico), and butterflies at Powdermill (Pennsylvania). On every
data set the three fit almost equally well ($r^2$ from 0.92 to 0.99), but
they extrapolate to very different totals: at Pakitza, the asymptote is 890
species under Clench's equation and 611 under the negative exponential. The
authors conclude that the best model cannot be chosen from the data alone,
and that the choice must rest on which collecting function suits the taxon
and the area. For the Pakitza data, fitted to the first 200 person-hours and
extrapolated to 565, the logarithmic model predicts 839 and Clench's 737,
against 979 observed. They also note that the negative exponential can place
its asymptote below the last data point when the curve rises quickly.

The authors are explicit about the statistics. The residuals of every fit are
systematic, and successive points of an accumulation curve are not
independent, which strictly invalidates the regression inference. They offer
the method as a way to make an informal practice explicit, not as a source of
confidence intervals.

## Relevance to Hifuku

A survey's QD-score grows with variations as a species list grows with
effort, and the same three functions are natural candidates to describe it.
The birth-process derivation does not carry over, because the QD-score is not
a count: it also grows as filled niches improve. So the functions serve here
as empirical accumulation curves, not as mechanistic models. The paper's
central result is the warning that matters: functions that fit the observed
range equally well disagree when extrapolated, so a plateau estimate is only
as good as the model behind it, and a model is better judged by how it
predicts points it was not fitted to. Its $t_k$, a halt when the per-capita
rate of increase falls below a threshold, is a precedent for a halt on
relative growth. Hifuku's growth exponent, the elasticity
$d\ln Q/d\ln v$, has the advantage that it carries no unit of effort, so one
threshold means the same for every data set.
