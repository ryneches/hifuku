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

The modules arrive in phases 3 and 4 of `PLAN_JS_PACKAGES.md` in the
repository: trees as arrays, split keys, restriction to a taxon set,
reversible substitution models, and then FASTA, alignments, site patterns,
Newick, distances and neighbor joining.

## License

BSD 3-Clause, as Hifuku.
