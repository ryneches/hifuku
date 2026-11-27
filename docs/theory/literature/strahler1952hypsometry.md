# Review: Hypsometric (Area-Altitude) Analysis of Erosional Topography

!!! info "Citation"
    - **Strahler, A. N. (1952).** Hypsometric (area-altitude) analysis of erosional topography. *Geological Society of America Bulletin*, **63**(11), 1117–1142.
    - [:material-lock: DOI](https://doi.org/10.1130/0016-7606(1952)63[1117:HAAOET]2.0.CO;2)

## Abstract

> The percentage hypsometric curve (area-altitude curve) relates horizontal
> cross-sectional area of a drainage basin to relative elevation above basin
> mouth. By use of dimensionless parameters, curves can be described and
> compared irrespective of true scale. Curves show distinctive differences both
> in sinuosity of form and in proportionate area below the curve, here termed
> the hypsometric integral.

---

Strahler summarizes a surface by one curve: how much of its area lies above
each elevation. The curve discards position on the map and keeps the
distribution of area with height. Strahler uses it to compare the form of
drainage basins and to classify their stage of erosional development.

## The absolute curve

The simplest form plots elevation on the ordinate against the area that lies
above the contour of that elevation on the abscissa. Each point gives the total
horizontal area of the land above one plane. The curve is cumulative, and it
falls monotonically from the summit to the base. Strahler notes that the
absolute curve was already in use in regional studies, for example to show
extensive flat summits or terraces.

He rejects the absolute curve for his own purpose: "use of absolute units is
unsatisfactory because areas of different size and relief cannot be compared,
and the slope of the curve depends on the arbitrary selection of scales."

## The percentage curve and its integral

To compare basins of any size and relief, Strahler takes two ratios
(Figures 1 and 2):

$$ x = \frac{a}{A}, \qquad y = \frac{h}{H}, $$

where \( a \) is the area above a contour, \( A \) the area of the whole basin,
\( h \) the height of the contour above the basin mouth and \( H \) the height
of the summit above the mouth. Every percentage curve starts at
\( (0, 1) \) and ends at \( (1, 0) \). He credits the use of area-altitude data
for hydrology to Langbein (1947).

The area under the curve is the **hypsometric integral**. If the land is a
stack of horizontal slabs, each of area \( a \) and thickness \( dh \), the
volume below the surface is \( V = \int a\, dh \), and dividing by the volume
\( HA \) of the reference solid gives

$$ \frac{V}{HA} = \int_0^1 x \, dy . $$

The integral is the fraction of the reference solid that the surface still
holds.

## A model curve

Most natural curves are S-shaped, concave above and convex below. Strahler
fits them with a two-parameter family, developed with J. L. Lubkin:

$$ y = \left[ \frac{d - x}{x} \cdot \frac{a}{d - a} \right]^z , $$

with \( r = a/d \) controlling the sinuosity and \( z \) the position of the
curve. The inflection point is at
\( R_i = (1 + z - 2r) / 2(1 - r) \). Curves are fitted by inspection, by
matching the integral and the slope at the inflection point.

## Slope of the curve, stages of erosion, and small samples

**The slope of the curve is not the slope of the ground.** A steep segment of
the curve marks a band of elevation that holds little area, not a steep
hillside. The two agree only when every contour has the same length. Strahler
relates them through the relative contour length,
\( (l/L)\tan\theta = \kappa \tan\alpha \) (Equation VI).

**The curve classifies stages, with tentative boundaries.** Strahler names an
inequilibrium (youthful) stage, with integrals above about 60%, an equilibrium
(mature) stage, and a transitory monadnock phase, with integrals below about
35%, where a few high remnants stand above a lowered surface. He calls the two
percentages tentative.

**The comparisons rest on small samples, and the author says so.** Each area is
represented by six basins, and the mean integrals are compared by \( t \) tests.
Differences of 5 to 6% are not significant, and differences of 8% or more are.
Strahler adds that "any two consecutive members of the series might readily
reverse their order if another set of samples was taken."

**The selection was not randomized.** The basins were chosen as representative
of each area before any analysis. Strahler states that none was discarded or
added afterward, and that he had no expected result in mind.

## Use in Hifuku

An elite archive is a surface over the chart. Each niche is one cell of a
regular lattice in barycentric coordinates, and the map to Cartesian chart
coordinates is affine, so every niche covers the same area of the chart. The
elevation of a niche is the log-likelihood of its elite. The absolute
hypsometric curve of an archive is then the number of filled niches whose elite
has a log-likelihood of at least \( L \), against \( L \).

- **The absolute curve, not the percentage curve.** Strahler normalizes area
  and relief so that basins of different size and height can be compared. The
  surveys of one gene share one chart and one likelihood scale, and the
  differences between them are differences in the number of niches and in the
  log-likelihood they reach. Normalization would remove both. The reason
  Strahler gives for the percentage curve is the reason to keep absolute units
  here.
- **An archive has no fixed base.** A drainage basin has a mouth and a summit
  that are physical points. The lowest elite of an archive is set by where the
  survey stopped extending the archive, which is the least informative part of
  the surface. An integral or a ratio scaled by the range from the lowest elite
  inherits that arbitrariness.
- **A matched comparison needs a common outline.** Strahler compares basins
  that are each bounded by their own divide. To compare the elevation of
  archives directly, the curve can be restricted to the niches that every
  survey fills, so that every curve describes the same region of the chart.
- **The slope of the curve is an area per unit of log-likelihood.** As
  Strahler shows for ground slope, a steep part of the curve does not mean a
  steep part of the archive surface on the chart. It means that few niches have
  elites in that band of log-likelihood.
- **Small samples, again.** Strahler compares six basins per area and warns
  that adjacent ranks could reverse. A gene surveyed with five replicates per
  mix is in the same position.
