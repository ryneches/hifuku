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
| `models.js` | `Model`, `symmetricMatrix`, `buildModel` | `hifuku.substitution._symmetric_matrix`, `_build_model` |

A tree's interchange form is its record: `n_leaves`, `n_nodes`, `names`,
`parent`, `left_child`, `right_child` and `edge_len`, with `null` for the
root's length. `treeOf` reads it.

FASTA, alignments, site patterns, Newick, distances and neighbor joining
follow.

## License

BSD 3-Clause, as Hifuku.
