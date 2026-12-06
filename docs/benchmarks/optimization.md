# Optimization history

This page records the changes made to make Hifuku's engines faster, kernel
by kernel, with the ideas that were tried and rejected. Each entry links to
its commits and gives the measured result.

Hifuku explores the space of phylogenetic trees with many walkers in
parallel. A walker proposes a change to its tree, and the engine computes
the log-likelihood of the new tree by Felsenstein's pruning algorithm. The
pruning algorithm works up the tree from the leaves. At each internal node
it combines the partial likelihoods ("partials") of the two children
through the transition matrices of their edges. This is the *peel*. Each
column of the alignment with a distinct pattern of states is a *pattern*,
and the work of the peel grows with the number of nodes, patterns and
states (4 for DNA, 20 for protein). A *pass* runs a number of steps (here 4)
of every walker on the device.

Unless an entry says otherwise, the times come from one measurement session
on an NVIDIA GB10 (Vulkan for the WGSL engine), taken at the merge commit of
each change. A case such as "256 × 512, 4 states" means 256 walkers of
512 taxa, with 500 patterns and 4 states. Times measured in one session
compare with each other. Times from different sessions can differ by a few
percent.

## WGSL engine

The WGSL engine runs in WebGPU, both in Python (through `wgpu`) and in the
browser. A WGSL kernel cannot set a limit on its registers, and a browser
allows at most 8 storage buffers per kernel. Both facts shaped the choices
below.

### Peel (`walker_peel.wgsl`)

- **2026-12-06, accepted:** read each child's partials once per node
  ([ff1a836](https://github.com/ryneches/hifuku/commit/ff1a836),
  [a741544](https://github.com/ryneches/hifuku/commit/a741544),
  [9ed66f3](https://github.com/ryneches/hifuku/commit/9ed66f3)).
  The peel read a child's partials from storage once for each state of the
  parent. It now reads them once into private arrays and reuses them, so
  the number of reads no longer grows with the square of the state count. A
  pass at 256 × 128, 20 states went from 857 ms to 441 ms (1.94×), and at
  256 × 512, 4 states from 175 ms to 144 ms (1.21×).
- **2026-12-06, accepted:** peel only the nodes above a change
  ([05d0432](https://github.com/ryneches/hifuku/commit/05d0432)).
  A step after the first keeps the partials of every node whose subtree did
  not change, and peels only the path from a change to the root. Together
  with the selective matrix rebuild below, a pass at 256 × 512, 4 states
  went from 144 ms to 130 ms (1.10×). The gain is small because one
  changed branch length near the root still forces most of the tree to be
  peeled again.
- **2026-12-06, rejected:** form the product of the site likelihoods in a
  separate kernel
  ([561f491](https://github.com/ryneches/hifuku/commit/561f491), not
  merged). The aim was to make room for a cheaper float32 product. The
  product kernel took about 0.6 ms of a 541 ms pass, but the peel without
  the product became slower (87 ms to 116 ms per step at 20 states). The
  compiler built a slower peel, and the arithmetic was not the cause.
- **2026-12-06, rejected:** compute the product of the site likelihoods in
  float32, and refine it in float-float only near a decision. The product
  above took less than 1% of a pass, so the filter could save less than
  that. It was not built.
  References: [:material-note-text-outline: Fortune & Van Wyk 1996](../theory/literature/fortune1996static.md)
  (the static filter and its cost model) ·
  [:material-note-text-outline: Joldes et al. 2017](../theory/literature/joldes2017tight.md)
  (the float-float product that the filter would replace).
- **2026-12-07, accepted:** peel each block of 64 patterns of a walker in
  its own workgroup
  ([06285c2](https://github.com/ryneches/hifuku/commit/06285c2),
  [81fb273](https://github.com/ryneches/hifuku/commit/81fb273),
  [f2c4803](https://github.com/ryneches/hifuku/commit/f2c4803)).
  One workgroup peeled one walker, so a dispatch lasted as long as its
  slowest walker. Each workgroup now peels one block of patterns and writes
  the site likelihoods, and a separate kernel forms the product
  (`walker_product.wgsl`) in the same order as before, so the results are
  the same bit for bit. A pass at 256 × 128, 20 states went from 428 ms to
  128 ms (3.34×), and at 256 × 512, 4 states from 130 ms to 67 ms (1.95×).
  References: [:material-note-text-outline: Ayres et al. 2019](../theory/literature/ayres2019.md)
  (p. 1053: the site pattern as the unit of GPU parallelism within a node).

### Transition matrices (`pmat.wgsl`)

- **2026-12-06, accepted:** rebuild only the matrices of the edges that
  changed ([98f6bd0](https://github.com/ryneches/hifuku/commit/98f6bd0)).
  A step compares each branch length with its value at the step before, and
  rebuilds a matrix only when the length changed. The result is counted
  with the incremental peel above.
- **2026-12-06, rejected:** compute the matrices in float32 and refine
  them in float-float only where a result is close to a decision. A
  refinement of a matrix would force the nodes above it to be peeled again,
  which costs more than the float-float matrices it saves. It was not built.
  References: [:material-note-text-outline: Shewchuk 1997](../theory/literature/shewchuk1997adaptive.md)
  (an approximation and its corrections, T₀, T₁, ...) ·
  [:material-note-text-outline: Ogita et al. 2005](../theory/literature/ogita2005accurate.md)
  (Dot2: a float32 dot product and a separate error term) ·
  [:material-note-text-outline: Fortune & Van Wyk 1996](../theory/literature/fortune1996static.md)
  (the cost of a filter).

### Change detection (`walk.wgsl`, kernels `rebuild_flags` and `dirty`)

These kernels find, at each step, the matrices to rebuild and the nodes to
peel.

- **2026-12-06, accepted:** one invocation per walker
  ([05d0432](https://github.com/ryneches/hifuku/commit/05d0432)). The first
  form compared every branch length and walked the post-order of the tree
  in series, which took about 2.9 ms per step at 256 × 512.
- **2026-12-07, accepted:** compare the branch lengths with one invocation
  per node ([4b0be4f](https://github.com/ryneches/hifuku/commit/4b0be4f)).
  A new kernel, `rebuild_flags`, does the comparison in parallel. A pass at
  256 × 512, 4 states went from 67 ms to 64 ms (1.04×).
- **2026-12-07, rejected:** do the comparison inside the kernel that
  computes the branch lengths, to save a dispatch. That kernel also runs in
  the walk that rebuilds every matrix, which keeps no history of the
  lengths. It was not built.
- **2026-12-07, accepted:** find the nodes to peel in parallel
  ([9409a07](https://github.com/ryneches/hifuku/commit/9409a07),
  [00c9ed2](https://github.com/ryneches/hifuku/commit/00c9ed2),
  [4ca33eb](https://github.com/ryneches/hifuku/commit/4ca33eb)).
  A node must be peeled when any node in its subtree changed. Each changed
  node now marks itself and its ancestors with atomic operations, and stops
  at an ancestor that another invocation has already marked. The kernel
  went from about 2.5 ms to 0.2 ms per step, and a pass at 256 × 512,
  4 states from 64 ms to 61 ms (1.06×).

### Result

| case (one pass of 4 steps) | before | after | speedup |
|---|---|---|---|
| 256 × 512, 4 states | 175 ms | 61 ms | 2.88× |
| 256 × 128, 20 states | 857 ms | 127 ms | 6.77× |
| 64 × 64, 20 states | 169 ms | 29 ms | 5.87× |
| `bench.py` `walk_pass`, medium | 118 ms | 44 ms | 2.68× |
| `bench.py` `survey`, medium, 512 taxa (per checkpoint) | 0.477 s | 0.173 s | 2.76× |

The search results of the survey (best log-likelihood, number of niches,
number of improvements) were the same before and after, on each of four
seeds.

## CUDA engine

### Survey walk (`gpu_walk.py`)

- **2026-12-06, accepted:** rescale the partials by a power of two
  ([ca6d9ce](https://github.com/ryneches/hifuku/commit/ca6d9ce),
  [740066c](https://github.com/ryneches/hifuku/commit/740066c)).
  To keep the partials in the range of float32, the peel scales each node's
  partials by their largest value and adds the log of that value to a
  running sum. The kernel multiplied by the float32 reciprocal of that
  value and took its float64 log at every node. It now scales by the nearest power of two, which is exact,
  and adds the integer exponents, with one multiplication by ln 2 for each
  pattern. A pass at 256 × 512, 4 states went from 71 ms to 58 ms (1.23×).
  The last bits of the CUDA fitness changed, so the surveys recorded before
  this change do not replay bit for bit.
  References: [:material-note-text-outline: Higham 2002](../theory/literature/higham2002.md)
  (equation 2.1: a product by a power of the base changes only the
  exponent, so it is exact while the exponent stays in range).
  Derivations: [`felsenstein1981-per-node-rescaling.py`](../theory/algebra/felsenstein1981-per-node-rescaling.py)
  (the site log-likelihood is the same for any positive scale factor, so a
  power of two can replace the largest value) ·
  [`higham2002accuracy-felsenstein1981-pruning-rounding.py`](../theory/algebra/higham2002accuracy-felsenstein1981-pruning-rounding.py)
  (the error bound of the peel, which counts no rounding for a scale by a
  power of two, so the bound does not grow).

### Stand-alone likelihood (`gpu_pruning.py`)

- **2026-12-07, accepted:** rescale the partials by a power of two
  ([6e9ccec](https://github.com/ryneches/hifuku/commit/6e9ccec),
  [178e36a](https://github.com/ryneches/hifuku/commit/178e36a)).
  The same change as in the survey walk. One kernel launch at 512 taxa,
  2000 patterns and 20 states went from 13.4 ms to 10.8 ms (1.24×), and at
  4 states from 1.25 ms to 0.79 ms.
  References: [:material-note-text-outline: Higham 2002](../theory/literature/higham2002.md)
  (equation 2.1).
  Derivations: [`felsenstein1981-per-node-rescaling.py`](../theory/algebra/felsenstein1981-per-node-rescaling.py) ·
  [`higham2002accuracy-felsenstein1981-pruning-rounding.py`](../theory/algebra/higham2002accuracy-felsenstein1981-pruning-rounding.py)
  (step 6: the kernels sum the exponents as integers, which the float64
  rounding count covers).

### Result

| case | before | after | speedup |
|---|---|---|---|
| `bench.py` `walk_pass`, medium | 71 ms | 58 ms | 1.23× |
| `bench.py` `survey`, medium, 512 taxa (per checkpoint) | 0.277 s | 0.227 s | 1.22× |
| stand-alone kernel, 512 taxa, 2000 patterns, 20 states | 13.4 ms | 10.8 ms | 1.24× |

## CPU engine

No changes to the CPU engine are recorded here yet.
