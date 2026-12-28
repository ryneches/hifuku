#!/usr/bin/env bash
# build_refs.sh - generate references/refs.bib for the Hifuku project.
#
# This script is run by `make refs`.
#
# Pulls BibTeX from the Crossref REST API using the /works/{doi}/transform/
# application/x-bibtex endpoint (DOI content negotiation).
#
# REQUIRED: set HIFUKU_CROSSREF_MAILTO to your email address. Without it,
# Crossref places you in the anonymous "experimental" pool which rate-limits
# aggressively and may return errors for all requests.
#
#   HIFUKU_CROSSREF_MAILTO=you@example.org ./build_refs.sh
#
# If all entries fail: check the mailto is set, then run the diagnostic:
#   curl -sL -D - -A "test" \
#     "https://api.crossref.org/works/10.1093/molbev/msaa015/transform/application/x-bibtex"
# and inspect the HTTP status and body.

set -euo pipefail

OUT="${1:-references/refs.bib}"
MAILTO="${HIFUKU_CROSSREF_MAILTO:-}"
if [ -z "$MAILTO" ]; then
  echo "WARNING: HIFUKU_CROSSREF_MAILTO is not set." >&2
  echo "  Crossref may rate-limit or reject unauthenticated requests." >&2
  echo "  Set it to your email: export HIFUKU_CROSSREF_MAILTO=you@example.org" >&2
  echo "" >&2
fi
UA="Hifuku-refs/1.0 (https://github.com/yourorg/hifuku${MAILTO:+; mailto:$MAILTO})"

mkdir -p "$(dirname "$OUT")"

KEYS=(
  felsenstein1981pruning
  minh2020iqtree2
  kalyaanamoorthy2017modelfinder
  flouri2015pll
  kobert2017siterepeats
  ayres2019beagle3
  lytrong2022alisim
  sukumaran2010dendropy
  fourment2025torchtree
  laio2002metadynamics
  barducci2008welltempered
  raiteri2006multiwalker
  tiwary2015reweighting
  tribello2014plumed2
  yang1994gamma
  billera2001bhv
  robinson1981rf
  skilling2006nested
  kumar1992wham
  shirts2008mbar
  le2008lg
  whelan2001wag
  jones1992jtt
  huerta2011phylomedb
  huerta2014phylomedb
  roberts1997scaling
  atchade2005adaptive
  hafner1988coevolution
  hafner1994cospeciating
  demastes2012cophylogeny
  #kuhner1994branch
  #saitou1987nj
  monaghan1992sph
  wendland1995rbf
  berger1989amr
  vacondio2013splitmerge
  shepard1968
  wales1997basinhopping
  wang2001wanglandau
  viswanathan1999levy
  marinari1992tempering
  berg1992multicanonical
  #lourenco2003ils
  huang2011movingmesh
  shahriari2016bayesopt
  guglielmini2019ncldv
  hillis2005treespace
  jombart2017treespace
  gower1966pcoa
  venna2001neighborhood
  facco2017twonn
  deleeuw2009smacof
  kishino1989logl
  shimodaira1999logl
  shimodaira2002au-test
  lecuyer2007testu01
  goualard2022drawing
  blackman2021scrambled
  laman1970rigidity
  jacobs1997pebble
  felsenstein1985bootstrap
  clarke2003incremental
  amenta2003linear-time
  bloom1970space-time
  cruesoe2015khmer
  mohamadi2016nthash
  capella2009trimal
  ashkiani2018slabhash
  junger2020warpcore
  alcantara2009cuckoo
  higham2002accuracy
  chow1965asymptotic
  glynn1992asymptotic
  dalal1988testing
  strahler1952hypsometry
  pugh2016quality
  colwell1994extrapolation
  soberon1993accumulation
  chatzilygeroudis2021qd
  whidden2015treespace
  huang2016treescaper
  #amenta2002visualizing
  anscombe1973graphs
  kobak2019tsne
  belkina2019tsne
  wattenberg2016tsne
  policar2024opentsne
  dekker1971floating
  joldes2017tight
  muller2022formalization
  figueroa1995double
  fortune1996static
  shewchuk1997adaptive
  ogita2005accurate
  rutishauser1966jacobi
  demmel1992jacobi
  #golub2013matrix
  vanloan1977sensitivity
  estabrook1985comparison
  lin1991divergence
  endres2003metric
  sand2014tqdist
  zhou2020quartet
  fuglede2004jensenshannon
  hellinger1909begrundung
  horvitz1952generalization
  efraimidis2006weighted
  rosen1997sampling
  fontaine2023covariance
  fontaine2020covarience
  nordmoen2018dynamic
  #samuelsen2018multi
  vassiliades2018directional
  beyer2002evolution
  stamatakis2014raxml
  nguyen2015iqtree
  stamatakis2006raxml
  stamatakis2005raxml
  higham2008functions
  little1961queuing
  hong2009analytical
  #lim2022accelerated
  cantupaz2000efficient
  williams2009roofline
  noble2009organizing
  parks2022gtdb
  stjohn2017shape
  smith2022robust
  ziv1991fast
  steel1994maximum
  urheim2014characterizing
  smith2020information
  floyd1962shortest
  warshall1962theorem
  steele2014fast
  hoeffding1951combinatorial
  hubert1976quadratic
  isserlis1918formula
  allman2010identifying
  #pamilo1988relationships
  garba2018probabalistic
  garba2021information
  sayyari2016fast
  kendall2016mapping
  wootters1981statistical
)

declare -A DOI=(
  [felsenstein1981pruning]="10.1007/BF01734359"
  [minh2020iqtree2]="10.1093/molbev/msaa015"
  [kalyaanamoorthy2017modelfinder]="10.1038/nmeth.4285"
  [flouri2015pll]="10.1093/sysbio/syu084"
  [kobert2017siterepeats]="10.1093/sysbio/syw075"
  [ayres2019beagle3]="10.1093/sysbio/syz020"
  [lytrong2022alisim]="10.1093/molbev/msac092"
  [sukumaran2010dendropy]="10.1093/bioinformatics/btq228"
  [fourment2025torchtree]="10.1093/sysbio/syaf047"
  [laio2002metadynamics]="10.1073/pnas.202427399"
  [barducci2008welltempered]="10.1103/PhysRevLett.100.020603"
  [raiteri2006multiwalker]="10.1021/jp054359r"
  [tiwary2015reweighting]="10.1021/jp504920s"
  [tribello2014plumed2]="10.1016/j.cpc.2013.09.018"
  [yang1994gamma]="10.1007/BF00160154"
  [billera2001bhv]="10.1006/aama.2001.0759"
  [robinson1981rf]="10.1016/0025-5564(81)90043-2"
  [skilling2006nested]="10.1214/06-BA127"
  [kumar1992wham]="10.1002/jcc.540130812"
  [shirts2008mbar]="10.1063/1.2978177"
  [le2008lg]="10.1093/molbev/msn067"
  [whelan2001wag]="10.1093/oxfordjournals.molbev.a003851"
  [jones1992jtt]="10.1093/bioinformatics/8.3.275"
  [huerta2011phylomedb]="10.1093/nar/gkq1109"
  [huerta2014phylomedb]="10.1093/nar/gkt1177"
  [roberts1997scaling]="10.1214/aoap/1034625254"
  [atchade2005adaptive]="10.3150/bj/1130077595"
  [hafner1988coevolution]="10.1038/332258a0"
  [hafner1994cospeciating]="10.1126/science.8066445"
  [demastes2012cophylogeny]="10.1645/ge-2904.1"
  [kuhner1994branch]="10.1093/oxfordjournals.molbev.a040126"
  [saitou1987nj]="10.1093/oxfordjournals.molbev.a040454"
  [monaghan1992sph]="10.1146/annurev.aa.30.090192.002551"
  [wendland1995rbf]="10.1007/BF02123482"
  [berger1989amr]="10.1016/0021-9991(89)90035-1"
  [vacondio2013splitmerge]="10.1016/j.cma.2012.12.014"
  [shepard1968]="10.1145/800186.810616"
  [wales1997basinhopping]="10.1021/jp970984n"
  [wang2001wanglandau]="10.1103/PhysRevLett.86.2050"
  [viswanathan1999levy]="10.1038/44831"
  [marinari1992tempering]="10.1209/0295-5075/19/6/002"
  [berg1992multicanonical]="10.1103/PhysRevLett.68.9"
  [lourenco2003ils]="10.1007/0-306-48056-5_11"
  [huang2011movingmesh]="10.1007/978-1-4419-7916-2"
  [shahriari2016bayesopt]="10.1109/JPROC.2015.2494218"
  [guglielmini2019ncldv]="10.1073/pnas.1912006116"
  [hillis2005treespace]="10.1080/10635150590946961"
  [jombart2017treespace]="10.1111/1755-0998.12676"
  [gower1966pcoa]="10.1093/biomet/53.3-4.325"
  [venna2001neighborhood]="10.1007/3-540-44668-0_68"
  [facco2017twonn]="10.1038/s41598-017-11873-y"
  [deleeuw2009smacof]="10.18637/jss.v031.i03"
  [kishino1989logl]="10.1007/BF02100115"
  [shimodaira1999logl]="10.1093/oxfordjournals.molbev.a026201"
  [shimodaira2002au-test]="10.1080/10635150290069913"
  [lecuyer2007testu01]="10.1145/1268776.1268777"
  [goualard2022drawing]="10.1145/3503512"
  [blackman2021scrambled]="10.1145/3460772"
  [laman1970rigidity]="10.1007/BF01534980"
  [jacobs1997pebble]="10.1006/jcph.1997.5809"
  [felsenstein1985bootstrap]="10.1111/j.1558-5646.1985.tb00420.x"
  [clarke2003incremental]="10.1007/978-3-540-40061-5_12"
  [amenta2003linear-time]="10.1007/978-3-540-39763-2_17"
  [bloom1970space-time]="10.1145/362686.362692"
  [cruesoe2015khmer]="10.12688/f1000research.6924.1"
  [mohamadi2016nthash]="10.1093/bioinformatics/btw397"
  [capella2009trimal]="10.1093/bioinformatics/btp348"
  [ashkiani2018slabhash]="10.1109/IPDPS.2018.00052"
  [junger2020warpcore]="10.1109/HiPC50609.2020.00015"
  [alcantara2009cuckoo]="10.1145/1661412.1618500"
  [higham2002accuracy]="10.1137/1.9780898718027"
  [chow1965asymptotic]="10.1214/aoms/1177700156"
  [glynn1992asymptotic]="10.1214/aoap/1177005777"
  [dalal1988testing]="10.2307/2289319"
  [strahler1952hypsometry]="10.1130/0016-7606(1952)63[1117:HAAOET]2.0.CO;2"
  [pugh2016quality]="10.3389/frobt.2016.00040"
  [colwell1994extrapolation]="10.1098/rstb.1994.0091"
  [soberon1993accumulation]="10.1046/j.1523-1739.1993.07030480.x"
  [chatzilygeroudis2021qd]="10.1007/978-3-030-66515-9_4"
  [whidden2015treespace]="10.1093/sysbio/syv006"
  [huang2016treescaper]="10.1093/molbev/msw196"
  [amenta2002visualizing]="10.1109/INFVIS.2002.1173150"
  [anscombe1973graphs]="10.2307/2682899"
  [kobak2019tsne]="10.1038/s41467-019-13056-x"
  [belkina2019tsne]="10.1038/s41467-019-13055-y"
  [wattenberg2016tsne]="10.23915/distill.00002"
  [policar2024opentsne]="10.18637/jss.v109.i03"
  [dekker1971floating]="10.1007/BF01397083"
  [joldes2017tight]="10.1145/3121432"
  [muller2022formalization]="10.1145/3484514"
  [figueroa1995double]="10.1145/221332.221334"
  [fortune1996static]="10.1145/231731.231735"
  [shewchuk1997adaptive]="10.1007/PL00009321"
  [ogita2005accurate]="10.1137/030601818"
  [rutishauser1966jacobi]="10.1007/BF02165223"
  [demmel1992jacobi]="10.1137/0613074"
  [golub2013matrix]="10.56021/9781421407944"
  [vanloan1977sensitivity]="10.1137/0714065"
  [estabrook1985comparison]="10.2307/2413326"
  [lin1991divergence]="10.1109/18.61115"
  [endres2003metric]="10.1109/tit.2003.813506"
  [sand2014tqdist]="10.1093/bioinformatics/btu157"
  [zhou2020quartet]="10.1093/sysbio/syz058"
  [fuglede2004jensenshannon]="10.1109/ISIT.2004.1365067"
  [hellinger1909begrundung]="10.1515/crll.1909.136.210"
  [horvitz1952generalization]="10.1080/01621459.1952.10483446"
  [efraimidis2006weighted]="10.1016/j.ipl.2005.11.003"
  [rosen1997sampling]="10.1016/S0378-3758(96)00186-3"
  [fontaine2023covariance]="10.1145/3583131.3590389"
  [fontaine2020covarience]="10.1145/3377930.3390232"
  [nordmoen2018dynamic]="10.1162/isal_a_00110"
  #[samuelsen2018multi]="10.48550/arXiv.1803.05174"
  [vassiliades2018directional]="10.1145/3205455.3205602"
  [beyer2002evolution]="10.1023/A:1015059928466"
  [stamatakis2014raxml]="10.1093/bioinformatics/btu033"
  [nguyen2015iqtree]="10.1093/molbev/msu300"
  [stamatakis2006raxml]="10.1093/bioinformatics/btl446"
  [stamatakis2005raxml]="10.1093/bioinformatics/bti191"
  [higham2008functions]="10.1137/1.9780898717778"
  [little1961queuing]="10.1287/opre.9.3.383"
  [hong2009analytical]="10.1145/1555754.1555775"
  #[lim2022accelerated]="10.48550/arXiv.2202.01258"
  [cantupaz2000efficient]="10.1007/978-1-4615-4369-5_9"
  [williams2009roofline]="10.1145/1498765.1498785"
  [noble2009organizing]="10.1371/journal.pcbi.1000424"
  [parks2022gtdb]="10.1093/nar/gkab776"
  [stjohn2017shape]="10.1093/sysbio/syw025"
  [smith2022robust]="10.1093/sysbio/syab100"
  [ziv1991fast]="10.1145/114697.116813"
  [steel1994maximum]="10.1093/sysbio/43.4.560"
  [urheim2014characterizing]="10.1007/s11538-016-0174-0"
  [smith2020information]="10.1093/bioinformatics/btaa614"
  [floyd1962shortest]="10.1145/367766.368168"
  [warshall1962theorem]="10.1145/321105.321107"
  [steele2014fast]="10.1145/2660193.2660195"
  [hoeffding1951combinatorial]="10.1214/aoms/1177729545"
  [hubert1976quadratic]="10.1111/j.2044-8317.1976.tb00714.x"
  [isserlis1918formula]="10.1093/biomet/12.1-2.134"
  [allman2010identifying]="10.1007/s00285-010-0355-7"
  #[pamilo1988relationships]="10.1093/oxfordjournals.molbev.a040517"
  [garba2018probabalistic]="10.1093/sysbio/syx080"
  [garba2021information]="10.1007/s00285-021-01553-x"
  [sayyari2016fast]="10.1093/molbev/msw079"
  [kendall2016mapping]="10.1093/molbev/msw124"
  [wootters1981statistical]="10.1103/PhysRevD.23.357"
)

TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
FAILED=()

{
  echo "% refs.bib - machine-generated by build_refs.sh from the Crossref REST API."
  echo "% Generated: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "% DO NOT edit entries by hand; edit the DOI map in build_refs.sh and regenerate."
  echo "% Manual entries below the generated block are maintained by hand."
  echo ""
} > "$OUT"

for key in "${KEYS[@]}"; do
  doi="${DOI[$key]}"
  # Percent-encode parentheses in DOIs (e.g. robinson1981rf); curl handles
  # them in quoted strings, but explicit encoding is safer across curl versions.
  encoded_doi="${doi//(/%28}"; encoded_doi="${encoded_doi//)/%29}"
  url="https://api.crossref.org/works/${encoded_doi}/transform/application/x-bibtex"
  [ -n "$MAILTO" ] && url="${url}?mailto=${MAILTO}"

  printf "fetch  %-30s  <-  %s\n" "$key" "$doi"

  # Capture HTTP status separately; do NOT use -f so we can inspect error bodies.
  curl_exit=0
  http_status=$(curl -sL -g -A "$UA" \
    -o "$TMP/e.bib" \
    -w "%{http_code}" \
    "$url" 2>"$TMP/e.err") || curl_exit=$?

  if [ "$curl_exit" -ne 0 ]; then
    echo "  !! curl error (exit $curl_exit): $(cat "$TMP/e.err" 2>/dev/null | head -1)"
    FAILED+=("$key ($doi) - curl exit $curl_exit")
  elif [ "$http_status" -ne 200 ]; then
    body_preview=$(head -c 120 "$TMP/e.bib" | tr '\n' ' ')
    echo "  !! HTTP $http_status - $body_preview"
    FAILED+=("$key ($doi) - HTTP $http_status")
  elif ! head -1 "$TMP/e.bib" | grep -q '@'; then
    body_preview=$(head -c 120 "$TMP/e.bib" | tr '\n' ' ')
    echo "  !! HTTP 200 but response is not BibTeX: $body_preview"
    FAILED+=("$key ($doi) - not BibTeX")
  else
    # Normalize cite key to Hifuku convention.
    # Crossref emits a leading space before @article{...}; strip it, then
    # replace the generated cite key with our canonical $key.
    sed 's/^[[:space:]]*//' "$TMP/e.bib" \
      | sed -E "0,/^(@[A-Za-z]+\{)[^,]*,/s//\1${key},/" >> "$OUT"
    echo "" >> "$OUT"
    echo "  ok (HTTP $http_status)"
  fi
done

# Hand-maintained entry: these books don't resolve neatly via CrossRef.
cat >> "$OUT" <<'EOF'
@incollection{tavare1986gtr,
  author    = {Tavar\'e, Simon},
  title     = {Some Probabilistic and Statistical Problems in the Analysis of {DNA} Sequences},
  booktitle = {Some Mathematical Questions in Biology---{DNA} Sequence Analysis},
  series    = {Lectures on Mathematics in the Life Sciences},
  volume    = {17},
  pages     = {57--86},
  publisher = {American Mathematical Society},
  year      = {1986},
  url       = {https://dn760002.eu.archive.org/0/items/someprobabilisticandstatisticalproblemsintheanalysisofdnasequences/Some%20Probabilistic%20and%20Statistical%20Problems%20in%20the%20Analysis%20of%20DNA%20Sequences.pdf}
}

@incollection{jukes1969,
  author    = {Jukes, Thomas H. and Cantor, Charles R.},
  title     = {Evolution of Protein Molecules},
  editor     = {Munro, H. N.},
  booktitle = {Mammalian Protein Metabolism},
  volume     = {3},
  pages      = {21--132},
  publisher  = {Academic Press},
  address    = {New York},
  year       = {1969},
  doi        = {10.1016/B978-1-4832-3211-9.50009-7}
}

@book{kimura1983,
  author    = {Kimura, Motoo},
  title     = {The Neutral Theory of Molecular Evolution},
  year      = {1983},
  publisher = {Cambridge University Press},
  address   = {Cambridge},
  doi        = {10.1017/CBO9780511623486}
}

@book{wahba1990,
  author    = {Wahba, Grace},
  title     = {Spline Models for Observational Data},
  year      = {1990},
  publisher = {Society for Industrial and Applied Mathematics},
  address   = {Philadelphia, PA},
  series    = {CBMS-NSF Regional Conference Series in Applied Mathematics},
  volume    = {59},
  isbn      = {9780898712445},
  doi       = {10.1137/1.9781611970128}
}

@incollection{duchon1977,
  author    = {Duchon, Jean},
  title     = {Splines Minimizing Rotation-Invariant Semi-Norms in Sobolev Spaces},
  booktitle = {Constructive Theory of Functions of Several Variables},
  editor    = {Schempp, Walter and Zeller, Karl},
  series    = {Lecture Notes in Mathematics},
  volume    = {571},
  pages     = {85--100},
  publisher = {Springer},
  address   = {Berlin, Heidelberg},
  year      = {1977},
  doi       = {10.1007/BFb0086566},
  isbn      = {978-3-540-08250-7}
}

@incollection{spilker1996gdop,
  author    = {Spilker, Jr., James J.},
  title     = {Satellite Constellation and Geometric Dilution of Precision},
  booktitle = {Global Positioning System: Theory and Applications, Volume {I}},
  editor    = {Parkinson, Bradford W. and Spilker, Jr., James J. and Axelrad, Penina and Enge, Per},
  series    = {Progress in Astronautics and Aeronautics},
  volume    = {163},
  pages     = {177--208},
  publisher = {American Institute of Aeronautics and Astronautics},
  address   = {Washington, DC},
  year      = {1996},
  doi       = {10.2514/5.9781600866388.0177.0208}
}

@article{mouret2015mapelites,
  title     = {Illuminating search spaces by mapping elites},
  author    = {Mouret, Jean-Baptiste and Clune, Jeff},
  journal   = {arXiv preprint arXiv:1504.04909},
  doi       = {10.48550/arXiv.1504.04909},
  year      = {2015}
}

@article{van2008visualizing,
  title={Visualizing data using t-SNE},
  author={Van der Maaten, Laurens and Hinton, Geoffrey},
  journal={Journal of Machine Learning Research},
  volume={9},
  number={11},
  year={2008}
}

@book{tukey1977exploratory,
  title={Exploratory data analysis},
  author={Tukey, John Wilder},
  year={1977},
  publisher={Addison-wesley, Reading, MA}
}

# CrossRef errata

@article{kuhner1994branch,
  title={A simulation comparison of phylogeny algorithms under equal and unequal evolutionary rates.},
  author={Kuhner, Mary K and Felsenstein, Joseph},
  journal={Molecular biology and evolution},
  volume={11},
  number={3},
  pages={459--468},
  year={1994}
}

@article{saitou1987nj,
  title={The neighbor-joining method: a new method for reconstructing phylogenetic trees.},
  author={Saitou, Naruya and Nei, Masatoshi},
  journal={Molecular biology and evolution},
  volume={4},
  number={4},
  pages={406--425},
  year={1987}
}

@incollection{lourenco2003ils,
  title={Iterated local search},
  author={Louren{\c{c}}o, Helena R and Martin, Olivier C and St{\"u}tzle, Thomas},
  booktitle={Handbook of metaheuristics},
  pages={320--353},
  year={2003},
  publisher={Springer}
}

@inproceedings{amenta2002visualizing,
  title={Case study: Visualizing sets of evolutionary trees},
  author={Amenta, Nina and Klingner, Jeff},
  booktitle={IEEE Symposium on Information Visualization, 2002. INFOVIS 2002.},
  pages={71--74},
  year={2002},
  organization={IEEE}
}

@book{knuth1997seminumerical,
  title={The art of computer programming: Seminumerical algorithms, volume 2},
  author={Knuth, Donald E},
  year={1997},
  publisher={Addison-Wesley Professional}
}

@misc{w3c2026wgsl,
  title        = {{WebGPU Shading Language}},
  author       = {Baker, Alan and Derin, Mehmet Oguz and Neto, David},
  howpublished = {W3C Candidate Recommendation Draft},
  url          = {https://www.w3.org/TR/WGSL/},
  note         = {Version CRD-WGSL-20261128, sections on floating-point evaluation and accuracy of built-in functions}
}

@misc{ecma2026,
  title        = {{ECMAScript 2026 Language Specification}},
  author       = {{Ecma International}},
  howpublished = {Standard ECMA-262, 17th edition},
  year         = {2026},
  url          = {https://262.ecma-international.org/17.0/},
  note         = {Sections 6.1.6.1 (Number arithmetic in IEEE 754-2019 binary64, round ties to even), 21.3.2.17 (Math.fround) and 21.3.2.33 (Math.sqrt)}
}

@book{golub2013matrix,
  author = {Golub, Gene H. and Van Loan, Charles F.},
  title = {Matrix Computations - 4th Edition},
  publisher = {Johns Hopkins University Press},
  year = {2013},
  doi = {10.1137/1.9781421407944},
  address = {Philadelphia, PA},
  edition   = {},
  URL = {https://epubs.siam.org/doi/abs/10.1137/1.9781421407944},
  eprint = {https://epubs.siam.org/doi/pdf/10.1137/1.9781421407944}
}

@phdthesis{volkov2016latency,
  author = {Volkov, Vasily},
  title  = {Understanding Latency Hiding on {GPUs}},
  school = {University of California, Berkeley},
  year   = {2016},
  month  = aug,
  note   = {Technical Report UCB/EECS-2016-143},
  url    = {https://www2.eecs.berkeley.edu/Pubs/TechRpts/2016/EECS-2016-143.html}
}

@article{lim2022accelerated,
  title={Accelerated quality-diversity through massive parallelism},
  author={Lim, Bryan and Allard, Maxime and Grillotti, Luca and Cully, Antoine},
  journal={arXiv preprint arXiv:2202.01258},
  year={2022}
}

@phdthesis{cantupaz1999designing,
  author = {Cant{\'u}-Paz, Erick},
  title  = {Designing Efficient and Accurate Parallel Genetic Algorithms},
  school = {University of Illinois at Urbana-Champaign},
  year   = {1999},
  month  = jul,
  note   = {IlliGAL Report No. 99017. Published in revised form as
            \emph{Efficient and Accurate Parallel Genetic Algorithms},
            Kluwer, 2001}
}

@article{bergstra2012random,
  title={Random search for hyper-parameter optimization.},
  author={Bergstra, James and Bengio, Yoshua},
  journal={Journal of machine learning research},
  volume={13},
  number={2},
  year={2012}
}

@article{samuelsen2018multi,
  title={Multi-objective analysis of MAP-elites performance},
  author={Samuelsen, Eivind and Glette, Kyrre},
  journal={arXiv preprint arXiv:1803.05174},
  year={2018}
}

@manual{glibc_manual,
  author       = {{Free Software Foundation}},
  title        = {The GNU C Library Reference Manual},
  organization = {GNU Project},
  edition      = {2.44},
  year         = {2026},
  url          = {https://sourceware.org/glibc/manual/},
  note         = {GNU C Library documentation}
}

@manual{cuda_math_accuracy,
  author       = {{NVIDIA Corporation}},
  title        = {CUDA C++ Programming Guide},
  organization = {NVIDIA Corporation},
  edition      = {13.5},
  year         = {2026},
  chapter      = {5.6: Floating-Point Computation},
  url          = {https://docs.nvidia.com/cuda/archive/13.5.0/cuda-programming-guide/05-appendices/mathematical-functions.html},
  note         = {See the mathematical functions accuracy tables, particularly Table 65, Single-Precision Only Floating-Point Intrinsic Functions}
}

@article{hajek1960limiting,
  author  = {Hájek, Jaroslav},
  title   = {Limiting Distributions in Simple Random
             Sampling from a Finite Population},
  journal = {Publications of the Mathematical Institute
             of the Hungarian Academy of Sciences},
  volume  = {5},
  number  = {3},
  pages   = {361--374},
  year    = {1960},
  url     = {https://real.mtak.hu/200979/1/cut_MATKUTINT_5_3_1960_pp361_-_374.pdf}
}

@article{pamilo1988relationships,
  title={Relationships between gene trees and species trees.},
  author={Pamilo, Pekka and Nei, Masatoshi},
  journal={Molecular biology and evolution},
  volume={5},
  number={5},
  pages={568--583},
  year={1988}
}
EOF

echo ""
total=$(grep -c '^@' "$OUT" 2>/dev/null || echo 0)
echo "Wrote $OUT ($total entries, plus hand-maintained entries)."

if [ "${#FAILED[@]}" -gt 0 ]; then
  echo ""
  echo "UNRESOLVED (${#FAILED[@]} entries):" >&2
  for f in "${FAILED[@]}"; do echo "  $f" >&2; done
  echo "" >&2
  echo "Diagnostic: run this for the first failed DOI and inspect the output:" >&2
  echo "  curl -sL -D - -A \"test; mailto:you@example.org\" \\" >&2
  echo "    \"https://api.crossref.org/works/${DOI[${FAILED[0]%% *}]}/transform/application/x-bibtex\"" >&2
  exit 3
fi
