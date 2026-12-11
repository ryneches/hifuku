#!/usr/bin/env python
"""Simulate the problem classes of the benchmark.

A problem class is a data type (DNA or protein), a number of taxa and an
alignment length in sites.  For each class this script writes, in its own
folder under ``datasets/benchmark/``:

  base.nwk                 a random tree: a pure-birth topology, with branch
                           lengths drawn from an exponential distribution and
                           scaled so that the mean distance between two taxa
                           is MEAN_DISTANCE[data] substitutions per site,
                           whatever the number of taxa
  anchorB.nwk, anchorC.nwk the base tree after nearest-neighbor interchanges
                           on 10% and 20% of its internal edges (at least one),
                           with more interchanges until the three trees differ
  alignment.fasta (DNA) or alignment.faa (protein)
                           the alignment simulated down base.nwk with IQ-TREE
                           AliSim, under JC (DNA) or LG (protein), with no rate
                           variation across sites

The three trees are the anchors of the survey's chart, and the alignment is
the gene it surveys.  Every class has its own seed, SEED plus its index, so a
class can be made again alone.  The folder's README.md records the classes,
the seeds, the command and the IQ-TREE version.

Requirements: dendropy and an IQ-TREE binary (``iqtree3`` by default, or
``--iqtree``).  The benchmark reads the files this script wrote; it never
runs the script itself.

    python scripts/generate_benchmark_classes.py
"""
from __future__ import annotations

import argparse
import importlib.util
import math
import random
import subprocess
import sys
from pathlib import Path

import dendropy
from dendropy.simulate import treesim

ROOT = Path(__file__).resolve().parents[1]
#: The values of each dimension of a class.
DATA = ("dna", "protein")
TAXA = (16, 64, 256, 1024)
SITES = (100, 1000, 10000)
#: Protein classes of this many sites are made only up to this many taxa.
PROTEIN_LONG = (10000, 64)
#: The mean distance between two taxa of a base tree, in substitutions per
#: site, for each data type.  Scaling to it keeps the divergence of a class
#: the same whatever its number of taxa; with a fixed mean branch length, the
#: distances grow with the tree and DNA saturates.  Protein: the
#: neighbor-joining trees of the core NCLDV markers have mean distances of
#: 1.6 to 2.8.  DNA: 0.5, enough to carry signal at every size without
#: saturating; no DNA dataset of Hifuku calibrates it.
MEAN_DISTANCE = {"dna": 0.5, "protein": 1.75}
#: The fractions of a base tree's internal edges interchanged for anchors B
#: and C.
ANCHOR_NNI = (0.10, 0.20)
SEED = 20261209
_MODEL = {"dna": ("JC", "DNA", "fasta"), "protein": ("LG", "AA", "faa")}


def _nni_perturb():
    """``nni_perturb`` of scripts/generate_test_dataset.py, which made the
    anchors of the synthetic-2d study the same way."""
    spec = importlib.util.spec_from_file_location(
        "hifuku_generate_test_dataset", ROOT / "scripts" / "generate_test_dataset.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.nni_perturb


def classes() -> list:
    """Every class as ``(data, taxa, sites)``, smallest first."""
    out = [(d, t, s) for d in DATA for t in TAXA for s in SITES
           if not (d == "protein" and s >= PROTEIN_LONG[0] and t > PROTEIN_LONG[1])]
    return sorted(out, key=lambda c: (c[1] * c[2] * (5 if c[0] == "protein" else 1), c))


def class_name(data: str, taxa: int, sites: int) -> str:
    return f"{data}-{taxa}taxa-{sites}sites"


def mean_distance(tree: dendropy.Tree) -> float:
    """The mean path length between two leaves of ``tree``.

    Each edge lies on the paths of (leaves below) times (leaves elsewhere)
    pairs, so the sum over edges needs no distance matrix.
    """
    n = len(tree.leaf_nodes())
    total = 0.0
    for node in tree.postorder_node_iter():
        if node.parent_node is not None and node.edge.length:
            below = len(node.leaf_nodes())
            total += node.edge.length * below * (n - below)
    return total / (n * (n - 1) / 2)


def base_tree(data: str, taxa: int, seed: int) -> str:
    """A pure-birth topology with exponential branch lengths, scaled to the
    mean distance of ``data``, as Newick."""
    rng = random.Random(seed)
    names = dendropy.TaxonNamespace([f"t{i:04d}" for i in range(1, taxa + 1)])
    tree = treesim.birth_death_tree(birth_rate=1.0, death_rate=0.0, num_extant_tips=taxa,
                                    taxon_namespace=names, rng=rng)
    for edge in tree.preorder_edge_iter():
        if edge.tail_node is not None:
            edge.length = rng.expovariate(1.0)
    scale = MEAN_DISTANCE[data] / mean_distance(tree)
    for edge in tree.preorder_edge_iter():
        if edge.length is not None:
            edge.length *= scale
    return tree.as_string(schema="newick", suppress_rooting=True).strip()


def _distinct(*newicks: str) -> bool:
    """True when no two of the trees have the same topology."""
    from dendropy.calculate import treecompare
    names = dendropy.TaxonNamespace()
    trees = [dendropy.Tree.get(data=t, schema="newick", taxon_namespace=names)
             for t in newicks]
    for t in trees:
        t.encode_bipartitions()
    return all(treecompare.symmetric_difference(a, b) > 0
               for i, a in enumerate(trees) for b in trees[i + 1:])


def make(folder: Path, data: str, taxa: int, sites: int, seed: int, iqtree: str) -> None:
    nni_perturb = _nni_perturb()
    folder.mkdir(parents=True, exist_ok=True)
    base = base_tree(data, taxa, seed)
    (folder / "base.nwk").write_text(base + "\n")
    internal = max(taxa - 3, 1)
    moves = [max(1, math.ceil(fraction * internal)) for fraction in ANCHOR_NNI]
    # Interchanges can undo one another; one more interchange each, with the
    # next seeds, until the three trees differ.
    for extra in range(100):
        anchors = [nni_perturb(base, m + extra, seed + 1 + k + 2 * extra, 1.0)
                   for k, m in enumerate(moves)]
        if _distinct(base, *anchors):
            break
    else:
        raise RuntimeError(f"{folder.name}: the anchors stayed equal to the base tree")
    for name, tree in zip(("anchorB", "anchorC"), anchors):
        (folder / f"{name}.nwk").write_text(tree + "\n")
    model, seqtype, suffix = _MODEL[data]
    prefix = folder / "alignment"
    result = subprocess.run(
        [iqtree, "--alisim", str(prefix), "-m", model, "-t", str(folder / "base.nwk"),
         "--length", str(sites), "--seqtype", seqtype, "-af", "fasta",
         "--seed", str(seed), "-redo"], capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"AliSim failed for {folder.name}:\n{result.stderr}")
    prefix.with_suffix(".fa").rename(folder / f"alignment.{suffix}")
    # AliSim leaves its log beside the alignment and beside the tree; the logs
    # hold the time of the run, so a second run would not match the first.
    for leftover in [*folder.glob("alignment.*"), *folder.glob("*.nwk.log")]:
        if leftover.suffix not in (".fasta", ".faa"):
            leftover.unlink()


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=ROOT / "datasets" / "benchmark")
    parser.add_argument("--iqtree", default="iqtree3")
    args = parser.parse_args(argv)
    version = subprocess.run([args.iqtree, "--version"], capture_output=True,
                             text=True).stdout.splitlines()[0].strip()
    rows = []
    for index, (data, taxa, sites) in enumerate(classes()):
        name = class_name(data, taxa, sites)
        seed = SEED + index
        make(args.out / name, data, taxa, sites, seed, args.iqtree)
        label = "DNA" if data == "dna" else "protein"
        rows.append(f"| `{name}/` | {label} | {taxa} | {sites} | {_MODEL[data][0]} | {seed} |")
        print(f"{name}: seed {seed}", flush=True)
    (args.out / "README.md").write_text(README.format(
        n=len(rows), dna=MEAN_DISTANCE["dna"], protein=MEAN_DISTANCE["protein"],
        b=int(ANCHOR_NNI[0] * 100), c=int(ANCHOR_NNI[1] * 100),
        seed=SEED, version=version, table="\n".join(rows)))
    print(f"wrote {len(rows)} classes and README.md to {args.out}")


README = """\
# Benchmark problem classes

Simulated alignments of the problem classes of the benchmark: each class is
a data type, a number of taxa and an alignment length in sites. They were
made by `scripts/generate_benchmark_classes.py`, with {version}.

Each class has a folder of its own, which holds:

- `base.nwk`: a random tree, with a pure-birth topology and branch lengths
  drawn from an exponential distribution, scaled so that two taxa are on
  average {dna} (DNA) or {protein} (protein) substitutions per site apart,
  whatever the number of taxa;
- `anchorB.nwk` and `anchorC.nwk`: the base tree after nearest-neighbor
  interchanges on {b}% and {c}% of its internal edges, with more where needed
  so that the three trees differ;
- `alignment.fasta` (DNA) or `alignment.faa` (protein): the alignment
  simulated down `base.nwk` with IQ-TREE AliSim, under JC or LG, with no
  rate variation across sites and no gaps.

The three trees are the anchors of a survey's chart, and the alignment is
the gene it surveys. Real alignments differ from these: they have gaps, rate
variation and missing data, and their trees are not random.

A class's `halting/` folder, where present, holds the results of
`python scripts/bench.py halting`: surveys of the class run until the
QD-score rule halts them, one file per tau and seed
(`tau0.25-seed0.json`). Each records how many variations the survey needed
to halt (or the cap it reached instead), its survey time, the engine and
device it ran on, the commit, its walker count and checkpoint interval, and
the survey's history at every checkpoint. Results of schema 2 and later also
hold the QD-score rows, from which the growth exponent at every checkpoint,
and the halt at any tau, can be read.

A class's `batch-effort-scale.jsonl.gz`, where present, holds the results of
`python scripts/batch_effort_scale.py run`: surveys of the class at stated
walker counts, with no halt, all to the same number of variations. Each line
is one survey. It records the walker count, the seed, the checkpoint
interval, the survey time, and at every checkpoint the variations, the niche
count and the QD-score row. `python scripts/batch_effort_scale.py analyze`
compares the curves at different walker counts.

The runs of 11 December 2026 in `dna-16taxa-1000sites/`,
`dna-256taxa-100sites/` and `dna-1024taxa-100sites/` do not record their
device or commit. They ran on the CUDA engine on an NVIDIA GB10, from commit
`3339a73` with the script of commit `c5c7359`. Later runs record both.

Base seed {seed}; each class's seed is the base seed plus its index.

Command: `python scripts/generate_benchmark_classes.py`

| Folder | Data | Taxa | Sites | Model | Seed |
|---|---|---|---|---|---|
{table}
"""


if __name__ == "__main__":
    main()
