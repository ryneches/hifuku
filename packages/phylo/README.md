# @hifuku/phylo

Phylogenetic utilities for JavaScript that give the same results as
Hifuku's Python reference, bit for bit where the arithmetic allows it. Each
function names the Python function that it matches, and the tests compare
it with fixtures that the reference wrote.

The package is plain ES modules with no build step. Its one dependency is
`@hifuku/exact`. Import each module by its file:

```js
import { treeOf } from "@hifuku/phylo/tree.js";
```

## Modules

| Module | Exports | Reference |
| --- | --- | --- |
| `tree.js` | `Tree`, `treeOf`, `relabelTo`, `canonicalPermutation` | `hifuku.tree_io.HifukuTree`, `walk_state.relabel_to`, `tree_io._canonical_permutation` |
| `splits.js` | `leafValue`, `restrictedSplits` | `tree_io.leaf_value`, `metric.splits.build_split_ref` of `HifukuTree.restrict` |
| `models.js` | `Model`, `symmetricMatrix`, `buildModel`, `MODELS`, `resolveModel`, `frameworkModel`, `pamlLowerToUpper` | `hifuku.substitution` (`_symmetric_matrix`, `_build_model`, `jc69`, `lg`, `wag`, `jtt`), `cli._resolve_model` |
| `newick.js` | `readNewick`, `writeNewick`, `quoteLabel`, `splitNewick`, `readNewickSet` | `hifuku.tree_io.read_tree`, `HifukuTree.as_newick` and `_quote_label`; the trees of a file of several, in either common style |
| `fasta.js` | `readFasta` | DendroPy 5's `FastaReader` |
| `alignment.js` | `readAlignment`, `compressPatterns`, `DNA_SYMBOLS`, `AA_SYMBOLS` | `hifuku.alignment.load_alignment` |
| `text.js` | `pyStrip`, `PY_SPACE` | Python's `str.strip` and `str.isspace` |
| `distance.js` | `taxonOccupancy`, `pDistances`, `correctedDistances`, `treeDistances` | `hifuku.nj` (Jukes-Cantor, Kimura) |
| `nj.js` | `neighborJoin`, `njTree`, `pyCompare` | `hifuku.nj._neighbor_join`, `nj_core.nj_joins`, `nj.nj_tree` |
| `metric.js` | `branchScore`, `sharedTaxa`, `splitArrays`, `maskedSplitArrays` | `hifuku.metric.branch_score.BranchScoreMetric` |
| `quartet.js` | `sampleRows`, `sampleSeed`, `cloudSample`, `placementTaxa`, `quartetColumns`, `pairColumns`, `scaledLengths`, `meanTotalLength`, `treeTerms`, `termsDistance`, `rateTerm`, `quartetDistance`, `distanceMatrix`, `anchorTable`, `anchorDistances` | `hifuku.metric.quartet` (`quartet_columns`, `QuartetMetric`), `hifuku.metric.quartet_reference.sample`, `hifuku.ordination.cloud_sample`, `hifuku.wgsl.pairs.pair_columns` |
| `treespace.js` | `splitCoordinates`, `minimumSpanningTree`, `mstExtension` | `hifuku.ordination.split_coordinates`, `hifuku.fidelity.minimum_spanning_tree` and `mst_extension` |

`tree.js` also has `restrictTree`, as `HifukuTree.restrict`.

`splitCoordinates` reads only trees that hold the same taxa. It gives each
tree a point whose Euclidean distance to another is their branch-score
distance. A row's norm adds its lengths in another order than Python, so a
coordinate can differ from Python's in its last bits. With `w = 1` every
distance is a multiple of one value, so a minimum spanning tree can have
exact ties, and the two languages can choose different trees of the same
length.

`quartet.js` gives the quartet sample of a taxon set and the quartet
columns of a tree bit for bit: the sample is a function of integers, and
the columns add the edge lengths in the order of Python's parent walk. A
salt is a `BigInt`. A distance uses `Math.exp`, `Math.log` and
`Math.log1p`, which ECMA-262 lets approximate, so the tests accept a
distance within the float64 bound of two readings
(`hifuku.precision.quartet_distance_error`).

A tree's interchange form is its record: `n_leaves`, `n_nodes`, `names`,
`parent`, `left_child`, `right_child` and `edge_len`, with `null` for the
root's length. `treeOf` reads it.

`readAlignment` reads a FASTA text as `load_alignment` reads a file that
holds it: lines end at LF, CRLF or CR.

`njTree` builds the tree that `nj_tree` builds, bit for bit, with the
sign of a zero length included. The distance corrections take the
correctly rounded logarithm of `@hifuku/exact/log.js`, as `hifuku.nj`
does. Labels are ordered by code point, as Python orders strings.

## Conformance fixtures

The folder `conformance/` holds the inputs and the outputs of the Python
reference, with the versions of Python and numpy that computed them. The
script `scripts/phylo_conformance.py` of the Hifuku repository writes them,
and a test of that repository makes sure that they are current. The Newick
and FASTA fixtures hold texts at the edges of each format (comments, quotes,
polytomies, unusual lengths, line endings, ambiguity codes, letter case,
Unicode whitespace) and random texts.

## License

BSD 3-Clause, as Hifuku.
